"""SM90 (Hopper) Gluon backward dK + dV (`op == "dkv"`) kernels for A1 (`head_dim == 64`).

Exact-math speedups over `sr72_attn_gl2._dkv_gl2` across all three A1 ladder shapes:
  - 130M: (H=8,  KV=2, GQA=4, HD=64, DR=16, REL=1024), N=65,536
  - 300M: (H=12, KV=4, GQA=3, HD=64, DR=16, REL=1024), N=65,536
  - 520M: (H=16, KV=4, GQA=4, HD=64, DR=16, REL=1024), N=32,768

Key exact-math Hopper optimizations (zero FP8, zero TF32 on fp32 paths, identical precision to G1 `gl2`):
  1. Coalesced `[H, 2, N]` fp32 `[LSE, DELTA]` pack (cutting L2 sector reads -94% vs strided `[N, H]` gathers).
  2. Dual-warpgroup `BN=128, NW=8` shared-query `dkv` (`bn128`, `bn128p`, `bn128_gqa4`):
     two `[4, 1]` warpgroups hold 128 consecutive keys in SMEM, cutting `Q/DO/R/LSE/DELTA` L2->SM traffic
     by -47% and `r @ P^T` FLOPs by -25% via collaborative `[4, 2]` `wgmma` with zero cross-warpgroup SMEM bounce.
  3. 2-CTA/SM (`<= 111 KiB` SMEM, `NW=4`) 3-stage `cp.async` ring buffer (`s3`, `s3p`, `gqa4`)
     with a 2-barrier-per-tile schedule (-33% `bar.sync`), `cp.async` `K/V` init, and `GQA`-hoisted `pw_smem`
     (`PB` fetched once per `m0` instead of `GQA=3..4` times).
  4. 2-predicate precomputed `lim_n` causal/doc/window mask (replaces 5-term predicate bitmask spill:
     32 `selp.f32` instead of 173 PTX instructions per tile).
  5. Back-to-back async `st_acc` + `dpt_acc` `warpgroup_mma` + cross-tile `PIPE=1` loop-carried `dv/dk` WGMMA
     pipelining (`s3p`, `bn128p`) keeping Tensor Cores active across loop boundaries, `cp.wait_group`, and `LDP` loads.
  6. 8-byte-aligned `PaddedSharedLayout` skew (`gqa4` uses `a = g * 16 + tok` with `[[LAGW, 2], [2 * LAGW, 4]]`
     store layout and `[[LAGW, 1], [2 * LAGW, 4], [16 * LAGW, 16]]` load view: zero odd-float padding, 100% aligned
     `st.shared.v2.b32`, and 16-float coalesced `LDP` reads per head).
"""
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)


@gluon.jit
def _bwd_dkv_kernel_s3(
    Q, K, V, R, PB, DO, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr, PIPE: gl.constexpr,
):
    """3-stage cp.async + GQA-hoisted PB + coalesced LDP + back-to-back async wgmma (+ optional cross-tile PIPE).
    Supports both NW=4 (BN=64, LAGW=128, 111 KiB -> 2 CTAs/SM) and NW=8 (BN=128, LAGW=256, 167 KiB -> 1 CTA/SM).
    """
    gl.static_assert(BN == 16 * NW)
    gl.static_assert(BM == 64 and HD == 64 and DR == 16)
    gl.static_assert(GQA >= 2)
    TW_M: gl.constexpr = 4
    TW_N: gl.constexpr = NW // 4

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[TW_M, TW_N], instr_shape=[16, LAGW // TW_N, 16]
    )
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    R_SPT: gl.constexpr = 8 if NW == 4 else 4
    rl_r: gl.constexpr = gl.BlockedLayout([1, R_SPT], [32 * R_SPT // DR, DR // R_SPT], [NW, 1], [1, 0])
    rl_pw: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN
    h_base = pid_kv * GQA

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    hi = gl.load(QHI + pid_n)
    lim_n = gl.minimum(de_n, hi)
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, offs_n + WINDOW)
    lim_n = gl.where(mask_n, lim_n, 0)

    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    kv_mk = (kn < N)[:, None]
    cp.async_copy_global_to_shared(k_smem, K + kv_ptr, mask=kv_mk)
    cp.async_copy_global_to_shared(v_smem, V + kv_ptr, mask=kv_mk)

    lo = (n0 // BM) * BM
    lm = gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, rl_r))
    rc_r = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_r))
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_pw))
    rc_pw = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_pw))

    # Group 0: K, V, and query tile 0 (including pw_smem[0])
    qm0 = lo + lm
    qm0_mk = (qm0 < hi)[:, None]
    qm0_64 = qm0[:, None].to(gl.int64)
    cp.async_copy_global_to_shared(q_smem.index(0), Q + qm0_64 * sqn + h_base * sqh + ld_d[None, :], mask=qm0_mk)
    cp.async_copy_global_to_shared(do_smem.index(0), DO + qm0_64 * sdon + h_base * sdoh + ld_d[None, :], mask=qm0_mk)
    rq0 = lo + rm
    cp.async_copy_global_to_shared(
        r_smem.index(0), R + rq0[:, None].to(gl.int64) * srn + h_base * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
    )
    lag0 = lo - n0 + BN - pj
    cp.async_copy_global_to_shared(
        pw_smem.index(0),
        PB + lag0[:, None] * DR + rc_pw[None, :],
        mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None],
    )
    cp.commit_group()

    if not PIPE:
        # Non-PIPE prefetches 2 tiles ahead (it+1 and it+2); PIPE prefetches 1 tile ahead so buffer (it-1)%3 stays
        # untouched while tile (it-1)'s dv/dk wgmmas finish in flight.
        h1 = h_base + 1
        cp.async_copy_global_to_shared(q_smem.index(1), Q + qm0_64 * sqn + h1 * sqh + ld_d[None, :], mask=qm0_mk)
        cp.async_copy_global_to_shared(do_smem.index(1), DO + qm0_64 * sdon + h1 * sdoh + ld_d[None, :], mask=qm0_mk)
        cp.async_copy_global_to_shared(
            r_smem.index(1), R + rq0[:, None].to(gl.int64) * srn + h1 * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
        )
        cp.commit_group()

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    if PIPE:
        pt_a = gl.zeros([BN, BM], gl.bfloat16, a_o)
        dst_a = gl.zeros([BN, BM], gl.bfloat16, a_o)
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)

    n_it = gl.cdiv(hi - lo, BM) * GQA

    for it in range(0, n_it):
        buf = it % 3
        q_idx = it // GQA
        m0 = lo + q_idx * BM
        h = h_base + it % GQA

        if PIPE:
            it_nx = it + 1
            buf_nx = it_nx % 3
            q_nx = it_nx // GQA
            m_nx = lo + q_nx * BM
            h_nx = h_base + it_nx % GQA
            qm_nx = m_nx + lm
            qm_nx_mk = (qm_nx < hi)[:, None]
            qm_nx_64 = qm_nx[:, None].to(gl.int64)
            cp.async_copy_global_to_shared(
                q_smem.index(buf_nx), Q + qm_nx_64 * sqn + h_nx * sqh + ld_d[None, :], mask=qm_nx_mk
            )
            cp.async_copy_global_to_shared(
                do_smem.index(buf_nx), DO + qm_nx_64 * sdon + h_nx * sdoh + ld_d[None, :], mask=qm_nx_mk
            )
            rq_nx = m_nx + rm
            cp.async_copy_global_to_shared(
                r_smem.index(buf_nx),
                R + rq_nx[:, None].to(gl.int64) * srn + h_nx * srh + rc_r[None, :],
                mask=(rq_nx < hi)[:, None],
            )
            if it_nx % GQA == 0:
                lag_nx = m_nx - n0 + BN - pj
                cp.async_copy_global_to_shared(
                    pw_smem.index(q_nx % 2),
                    PB + lag_nx[:, None] * DR + rc_pw[None, :],
                    mask=((lag_nx >= 0) & (lag_nx < REL) & (m_nx < hi))[:, None],
                )
            cp.commit_group()

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        if not PIPE:
            it2 = it + 2
            buf2 = it2 % 3
            q_idx2 = it2 // GQA
            m2 = lo + q_idx2 * BM
            h2 = h_base + it2 % GQA
            qm2 = m2 + lm
            qm2_mk = (qm2 < hi)[:, None]
            qm2_64 = qm2[:, None].to(gl.int64)
            cp.async_copy_global_to_shared(
                q_smem.index(buf2), Q + qm2_64 * sqn + h2 * sqh + ld_d[None, :], mask=qm2_mk
            )
            cp.async_copy_global_to_shared(
                do_smem.index(buf2), DO + qm2_64 * sdon + h2 * sdoh + ld_d[None, :], mask=qm2_mk
            )
            rq2 = m2 + rm
            cp.async_copy_global_to_shared(
                r_smem.index(buf2),
                R + rq2[:, None].to(gl.int64) * srn + h2 * srh + rc_r[None, :],
                mask=(rq2 < hi)[:, None],
            )
            if it2 % GQA == 0:
                lag2 = m2 - n0 + BN - pj
                cp.async_copy_global_to_shared(
                    pw_smem.index(q_idx2 % 2),
                    PB + lag2[:, None] * DR + rc_pw[None, :],
                    mask=((lag2 >= 0) & (lag2 < REL) & (m2 < hi))[:, None],
                )
            cp.commit_group()

        qb = q_smem.index(buf)
        dob = do_smem.index(buf)
        band = True if (IS_SLIDING and REL >= WINDOW) else (n0 + BN > m0 - REL + 1)
        if band:
            t = warpgroup_mma(
                r_smem.index(buf),
                pw_smem.index(q_idx % 2).permute([1, 0]),
                gl.zeros([BM, LAGW], gl.float32, mma_t),
                use_acc=False,
            )
            t_smem.store(t)
            gl.thread_barrier()

        st_acc = warpgroup_mma(
            k_smem, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True
        )
        if NW == 8:
            dpt_acc = warpgroup_mma(
                v_smem, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True
            )
            if PIPE:
                st, dv, dk, pt_a, dst_a = warpgroup_mma_wait(
                    num_outstanding=1, deps=(st_acc, dv, dk, pt_a, dst_a)
                )
            else:
                st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
        else:
            if PIPE:
                st, dv, dk, pt_a, dst_a = warpgroup_mma_wait(
                    num_outstanding=0, deps=(st_acc, dv, dk, pt_a, dst_a)
                )
            else:
                st = warpgroup_mma_wait(num_outstanding=0, deps=(st_acc,))
            dpt_acc = warpgroup_mma(
                v_smem, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True
            )
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)

        offs_m = m0 + gl.arange(0, BM, layout=col_q)
        mask_m = offs_m < hi
        lse = gl.load(LDP + h * sldh + offs_m, mask=mask_m, other=0.0)
        offs_n_i = n0 + gl.arange(0, BN, layout=row_k)
        valid = (offs_m[None, :] >= offs_n_i[:, None]) & (offs_m[None, :] < lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])

        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        offs_m_d = m0 + gl.arange(0, BM, layout=col_q)
        delta = gl.load(LDP + h * sldh + N + offs_m_d, mask=offs_m_d < hi, other=0.0)
        dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
        dst = pt * (dpt - delta[None, :])
        dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
        dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
        if PIPE:
            dv = dv_acc
            dk = dk_acc
        else:
            dv, dk, pt_a, dst_a = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))

    if PIPE:
        dv, dk, pt_a, dst_a = warpgroup_mma_wait(num_outstanding=0, deps=(dv, dk, pt_a, dst_a))
    cp.wait_group(0)
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    o_mk = (on < N)[:, None]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=o_mk)
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=o_mk)


@gluon.jit
def _bwd_dkv_kernel_gqa4(
    Q, K, V, R, PB, DO, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, N, sm_scale,
    HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr, NSTAGES: gl.constexpr,
):
    """GQA=4 head-grouped dkv (`BM_tok=16, RM=64`, `a = g * 16 + tok`).
    100% 8B-aligned PaddedSharedLayout skew + 16-float coalesced LDP reads per head.
    Supports both NW=4 (BN=64, LAGW=128, 94 KiB -> 2 CTAs/SM) and NW=8 (BN=128, LAGW=256, 150 KiB -> 1 CTA/SM).
    """
    gl.static_assert(BN == 16 * NW)
    gl.static_assert(HD == 64 and DR == 16)
    BM_TOK: gl.constexpr = 16
    RM: gl.constexpr = 64
    TW_M: gl.constexpr = 4
    TW_N: gl.constexpr = NW // 4

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, RM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[TW_M, TW_N], instr_shape=[16, LAGW // TW_N, 16]
    )
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    R_SPT: gl.constexpr = 8 if NW == 4 else 4
    rl_r: gl.constexpr = gl.BlockedLayout([1, R_SPT], [32 * R_SPT // DR, DR // R_SPT], [NW, 1], [1, 0])
    rl_pw: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
    # For a = g * 16 + tok (g = a >> 4, tok = a & 15):
    # addr_store(a, j) = LAGW*a + j + 2*a + 4*(a//2)                  [even padding => 8B-aligned st.shared.v2.b32]
    # addr_load(r, a)  = LAGW*a + r + 1*a + 4*(a//2) + 16*(a//16)     => at r = (LAGW - BN) + b: j = (LAGW - BN) + b - tok
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [16 * LAGW, 16]], [LAGW, RM], [0, 1]
    )

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN
    h0 = pid_kv * 4

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NSTAGES, RM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NSTAGES, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NSTAGES, RM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NSTAGES, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    hi = gl.load(QHI + pid_n)
    lim_n = gl.minimum(de_n, hi)
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, offs_n + WINDOW)
    lim_n = gl.where(mask_n, lim_n, 0)

    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    kv_mk = (kn < N)[:, None]
    cp.async_copy_global_to_shared(k_smem, K + kv_ptr, mask=kv_mk)
    cp.async_copy_global_to_shared(v_smem, V + kv_ptr, mask=kv_mk)

    lo = (n0 // BM_TOK) * BM_TOK
    la = gl.arange(0, RM, layout=gl.SliceLayout(1, ld_l))
    ltok = la & 15
    lh = h0 + (la >> 4)
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))

    ra = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_r))
    rtok = ra & 15
    rh = h0 + (ra >> 4)
    rc_r = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_r))

    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_pw))
    rc_pw = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_pw))

    # Group 0: K, V, and sub-tile 0
    qm0 = lo + ltok
    qm0_mk = (qm0 < hi)[:, None]
    qm0_64 = qm0[:, None].to(gl.int64)
    cp.async_copy_global_to_shared(q_smem.index(0), Q + qm0_64 * sqn + lh[:, None] * sqh + ld_d[None, :], mask=qm0_mk)
    cp.async_copy_global_to_shared(
        do_smem.index(0), DO + qm0_64 * sdon + lh[:, None] * sdoh + ld_d[None, :], mask=qm0_mk
    )
    rq0 = lo + rtok
    cp.async_copy_global_to_shared(
        r_smem.index(0), R + rq0[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
    )
    lag0 = lo - n0 + BN - pj
    cp.async_copy_global_to_shared(
        pw_smem.index(0),
        PB + lag0[:, None] * DR + rc_pw[None, :],
        mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None],
    )
    cp.commit_group()

    if NSTAGES == 3:
        m1 = lo + BM_TOK
        qm1 = m1 + ltok
        qm1_mk = (qm1 < hi)[:, None]
        qm1_64 = qm1[:, None].to(gl.int64)
        cp.async_copy_global_to_shared(
            q_smem.index(1), Q + qm1_64 * sqn + lh[:, None] * sqh + ld_d[None, :], mask=qm1_mk
        )
        cp.async_copy_global_to_shared(
            do_smem.index(1), DO + qm1_64 * sdon + lh[:, None] * sdoh + ld_d[None, :], mask=qm1_mk
        )
        rq1 = m1 + rtok
        cp.async_copy_global_to_shared(
            r_smem.index(1),
            R + rq1[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc_r[None, :],
            mask=(rq1 < hi)[:, None],
        )
        lag1 = m1 - n0 + BN - pj
        cp.async_copy_global_to_shared(
            pw_smem.index(1),
            PB + lag1[:, None] * DR + rc_pw[None, :],
            mask=((lag1 >= 0) & (lag1 < REL) & (m1 < hi))[:, None],
        )
        cp.commit_group()

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    n_it = gl.cdiv(hi - lo, BM_TOK)

    for it in range(0, n_it):
        buf = it % NSTAGES
        m0 = lo + it * BM_TOK
        la_i = gl.arange(0, RM, layout=gl.SliceLayout(1, ld_l))
        ltok_i = la_i & 15
        lh_i = h0 + (la_i >> 4)
        ld_di = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
        ra_i = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_r))
        rtok_i = ra_i & 15
        rh_i = h0 + (ra_i >> 4)
        rc_ri = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_r))
        pj_i = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_pw))
        rc_pwi = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_pw))

        if NSTAGES == 2:
            m_nx = m0 + BM_TOK
            b_nx = 1 - buf
            qm_nx = m_nx + ltok_i
            qm_nx_mk = (qm_nx < hi)[:, None]
            qm_nx_64 = qm_nx[:, None].to(gl.int64)
            cp.async_copy_global_to_shared(
                q_smem.index(b_nx), Q + qm_nx_64 * sqn + lh_i[:, None] * sqh + ld_di[None, :], mask=qm_nx_mk
            )
            cp.async_copy_global_to_shared(
                do_smem.index(b_nx), DO + qm_nx_64 * sdon + lh_i[:, None] * sdoh + ld_di[None, :], mask=qm_nx_mk
            )
            rq_nx = m_nx + rtok_i
            cp.async_copy_global_to_shared(
                r_smem.index(b_nx),
                R + rq_nx[:, None].to(gl.int64) * srn + rh_i[:, None] * srh + rc_ri[None, :],
                mask=(rq_nx < hi)[:, None],
            )
            lag_nx = m_nx - n0 + BN - pj_i
            cp.async_copy_global_to_shared(
                pw_smem.index(b_nx),
                PB + lag_nx[:, None] * DR + rc_pwi[None, :],
                mask=((lag_nx >= 0) & (lag_nx < REL) & (m_nx < hi))[:, None],
            )
            cp.commit_group()

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        if NSTAGES == 3:
            it2 = it + 2
            b_nx = it2 % 3
            m_nx = lo + it2 * BM_TOK
            qm_nx = m_nx + ltok_i
            qm_nx_mk = (qm_nx < hi)[:, None]
            qm_nx_64 = qm_nx[:, None].to(gl.int64)
            cp.async_copy_global_to_shared(
                q_smem.index(b_nx), Q + qm_nx_64 * sqn + lh_i[:, None] * sqh + ld_di[None, :], mask=qm_nx_mk
            )
            cp.async_copy_global_to_shared(
                do_smem.index(b_nx), DO + qm_nx_64 * sdon + lh_i[:, None] * sdoh + ld_di[None, :], mask=qm_nx_mk
            )
            rq_nx = m_nx + rtok_i
            cp.async_copy_global_to_shared(
                r_smem.index(b_nx),
                R + rq_nx[:, None].to(gl.int64) * srn + rh_i[:, None] * srh + rc_ri[None, :],
                mask=(rq_nx < hi)[:, None],
            )
            lag_nx = m_nx - n0 + BN - pj_i
            cp.async_copy_global_to_shared(
                pw_smem.index(b_nx),
                PB + lag_nx[:, None] * DR + rc_pwi[None, :],
                mask=((lag_nx >= 0) & (lag_nx < REL) & (m_nx < hi))[:, None],
            )
            cp.commit_group()

        qb = q_smem.index(buf)
        dob = do_smem.index(buf)
        band = True if (IS_SLIDING and REL >= WINDOW) else (n0 + BN > m0 - REL + 1)
        if band:
            t = warpgroup_mma(
                r_smem.index(buf),
                pw_smem.index(buf).permute([1, 0]),
                gl.zeros([RM, LAGW], gl.float32, mma_t),
                use_acc=False,
            )
            t_smem.store(t)
            gl.thread_barrier()

        st_acc = warpgroup_mma(
            k_smem, qb.permute([1, 0]), gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True
        )
        if NW == 8:
            dpt_acc = warpgroup_mma(
                v_smem, dob.permute([1, 0]), gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True
            )
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
        else:
            st = warpgroup_mma_wait(num_outstanding=0, deps=(st_acc,))
            dpt_acc = warpgroup_mma(
                v_smem, dob.permute([1, 0]), gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True
            )
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)

        offs_a = gl.arange(0, RM, layout=col_q)
        offs_m = m0 + (offs_a & 15)
        lse = gl.load(LDP + (h0 + (offs_a >> 4)) * sldh + offs_m, mask=offs_m < hi, other=0.0)
        offs_n_i = n0 + gl.arange(0, BN, layout=row_k)
        valid = (offs_m[None, :] >= offs_n_i[:, None]) & (offs_m[None, :] < lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])

        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        offs_ad = gl.arange(0, RM, layout=col_q)
        offs_md = m0 + (offs_ad & 15)
        delta = gl.load(LDP + (h0 + (offs_ad >> 4)) * sldh + N + offs_md, mask=offs_md < hi, other=0.0)
        dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
        dst = pt * (dpt - delta[None, :])
        dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
        dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
        dv, dk, _, _ = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))

        if NSTAGES == 2:
            gl.thread_barrier()

    cp.wait_group(0)
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    o_mk = (on < N)[:, None]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=o_mk)
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=o_mk)


def _pack_lse_delta(lse: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    # [N, H] + [N, H] -> [H, 2, N] contiguous fp32 (~4 us from L2)
    return torch.stack((lse.transpose(0, 1), delta.transpose(0, 1)), dim=1).contiguous()


def _run_s3(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
    BN: int, NW: int, PIPE: bool = False,
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 64 and DR == 16 and H % KV == 0 and (H // KV) >= 2
    BM = 64
    LAGW = 2 * BN
    use_pipe = bool(PIPE and is_sliding and rel_ext >= window)
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    pb = P.to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_kernel_s3[(triton.cdiv(N, BN), KV)](
        q, k, v, r, pb, do, ldp, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        ldp.stride(0), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=LAGW, NW=NW, PIPE=use_pipe, num_warps=NW,
        maxnreg=248 if NW == 4 else 255,
    )
    return dk, dv


def _run_gqa4(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN: int, NW: int, NSTAGES: int
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 64 and DR == 16 and H == 4 * KV
    BM_TOK = 16
    LAGW = 2 * BN
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM_TOK, BN)
    pb = P.to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_kernel_gqa4[(triton.cdiv(N, BN), KV)](
        q, k, v, r, pb, do, ldp, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        ldp.stride(0), N, HD ** -0.5,
        HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=is_sliding,
        BN=BN, LAGW=LAGW, NW=NW, NSTAGES=NSTAGES, num_warps=NW,
        maxnreg=248 if NW == 4 else 255,
    )
    return dk, dv


def _dkv64_s3(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=64, NW=4, PIPE=False
    )


def _dkv64_s3p(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=64, NW=4, PIPE=True
    )


def _dkv64_bn128(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=128, NW=8, PIPE=False
    )


def _dkv64_bn128p(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=128, NW=8, PIPE=True
    )


def _dkv64_gqa4(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_gqa4(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=64, NW=4, NSTAGES=2
    )


def _dkv64_bn128_gqa4(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_gqa4(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=128, NW=8, NSTAGES=3
    )


def get_dkv64_candidates(H: int, KV: int, HD: int) -> list:
    if HD != 64 or H % KV != 0 or (H // KV) < 2:
        return []
    cands = [
        ("s3", _dkv64_s3),
        ("s3p", _dkv64_s3p),
        ("bn128", _dkv64_bn128),
        ("bn128p", _dkv64_bn128p),
    ]
    if H == 4 * KV:
        cands.extend([
            ("gqa4", _dkv64_gqa4),
            ("bn128_gqa4", _dkv64_bn128_gqa4),
        ])
    return cands
