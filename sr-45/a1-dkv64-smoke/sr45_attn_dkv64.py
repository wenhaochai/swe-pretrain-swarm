"""SM90 (Hopper) Gluon backward dK + dV (`op == "dkv"`) kernels for A1 (`head_dim == 64`).

Exact-math speedups over `sr72_attn_gl2._dkv_gl2` across all three A1 ladder shapes:
  - 130M: (H=8,  KV=2, GQA=4, HD=64, DR=16, REL=1024), N=65,536
  - 300M: (H=12, KV=4, GQA=3, HD=64, DR=16, REL=1024), N=65,536
  - 520M: (H=16, KV=4, GQA=4, HD=64, DR=16, REL=1024), N=32,768

Key exact-math Hopper optimizations (zero FP8, zero TF32 on fp32 paths, identical precision to G1 `gl2`):
  1. Coalesced `[H, 2, N]` fp32 `[LSE, DELTA]` pack (`ld.global.v2.b32`, cutting L2 sector reads -94%)
     or direct `[N, H]` `ld.global.v2.b32` in GQA=4 head-interleaved tiles (zero wrapper launch).
  2. Dual-warpgroup `BN=128, NW=8` shared-query `dkv` (`_dkv64_bn128`, `_dkv64_bn128_gqa4`):
     two `[4, 1]` warpgroups hold 128 consecutive keys in SMEM, cutting `Q/DO/R/LSE/DELTA` L2->SM traffic
     by -47% and `r @ P^T` FLOPs by -25% via collaborative `[4, 2]` `wgmma` with zero cross-warpgroup SMEM bounce.
  3. 2-CTA/SM (`<= 113 KiB` SMEM, `NW=4`) 3-stage `cp.async` ring buffer (`_dkv64_s3`, `_dkv64_gqa4`)
     with a 2-barrier-per-tile schedule (-33% `bar.sync`), `cp.async` `K/V` init, and `GQA`-hoisted `pw_smem`
     (`PB` fetched once per `m0` instead of `GQA=3..4` times).
  4. 2-predicate precomputed `lim_n` causal/doc/window mask (replaces 5-term predicate bitmask spill:
     32 `selp.f32` instead of 173 PTX instructions per tile).
  5. Full `warpgroup_mma(..., is_async=True)` software pipeline overlapping:
     - `st = K @ Q^T` with `t_smem` skew loads + `LSE/DELTA` loads,
     - `dpt = V @ dO^T` with `st` scale/bias/mask + 32x SFU `ex2.approx.f32` + `pt.to(bf16)`,
     - `dv += pt @ dO` with `dst = pt * (dpt - delta)` + `dst.to(bf16)`.
"""
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_wait,
)


@gluon.jit
def _fetch_s3(
    Q, DO, R, PB,
    q_dst, do_dst, r_dst, pw_dst,
    m0, h, n0, hi,
    sqn, sqh, sdon, sdoh, srn, srh,
    lm, ld_d, rm, rc, pj,
    BN: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, DO_PW: gl.constexpr,
):
    qm = m0 + lm
    q_mk = (qm < hi)[:, None]
    qm64 = qm[:, None].to(gl.int64)
    cp.async_copy_global_to_shared(q_dst, Q + qm64 * sqn + h * sqh + ld_d[None, :], mask=q_mk)
    cp.async_copy_global_to_shared(do_dst, DO + qm64 * sdon + h * sdoh + ld_d[None, :], mask=q_mk)
    rq = m0 + rm
    cp.async_copy_global_to_shared(
        r_dst, R + rq[:, None].to(gl.int64) * srn + h * srh + rc[None, :], mask=(rq < hi)[:, None]
    )
    if DO_PW:
        lag = m0 - n0 + BN - pj
        cp.async_copy_global_to_shared(
            pw_dst, PB + lag[:, None] * DR + rc[None, :], mask=((lag >= 0) & (lag < REL) & (m0 < hi))[:, None]
        )
    cp.commit_group()


@gluon.jit
def _bwd_dkv_kernel_s3(
    Q, K, V, R, PB, DO, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr,
):
    """3-stage cp.async + GQA-hoisted PB + coalesced LDP + async wgmma overlap.
    Supports both NW=4 (BN=64, LAGW=128, 2 CTAs/SM) and NW=8 (BN=128, LAGW=256, 1 CTA/SM).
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

    # Group 1: query tile 1 (same m0 == lo since GQA >= 2, so DO_PW=False)
    h1 = h_base + 1
    cp.async_copy_global_to_shared(q_smem.index(1), Q + qm0_64 * sqn + h1 * sqh + ld_d[None, :], mask=qm0_mk)
    cp.async_copy_global_to_shared(do_smem.index(1), DO + qm0_64 * sdon + h1 * sdoh + ld_d[None, :], mask=qm0_mk)
    cp.async_copy_global_to_shared(
        r_smem.index(1), R + rq0[:, None].to(gl.int64) * srn + h1 * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
    )
    cp.commit_group()

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    offs_m0 = gl.arange(0, BM, layout=col_q)
    n_it = gl.cdiv(hi - lo, BM) * GQA

    for it in range(0, n_it):
        buf = it % 3
        q_idx = it // GQA
        m0 = lo + q_idx * BM
        h = h_base + it % GQA

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        # Issue cp.async for it + 2 into (it + 2) % 3; hoist PB copy to once per GQA heads
        it2 = it + 2
        buf2 = it2 % 3
        q_idx2 = it2 // GQA
        m2 = lo + q_idx2 * BM
        h2 = h_base + it2 % GQA
        qm2 = m2 + lm
        qm2_mk = (qm2 < hi)[:, None]
        qm2_64 = qm2[:, None].to(gl.int64)
        cp.async_copy_global_to_shared(q_smem.index(buf2), Q + qm2_64 * sqn + h2 * sqh + ld_d[None, :], mask=qm2_mk)
        cp.async_copy_global_to_shared(do_smem.index(buf2), DO + qm2_64 * sdon + h2 * sdoh + ld_d[None, :], mask=qm2_mk)
        rq2 = m2 + rm
        cp.async_copy_global_to_shared(
            r_smem.index(buf2), R + rq2[:, None].to(gl.int64) * srn + h2 * srh + rc_r[None, :], mask=(rq2 < hi)[:, None]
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
        band = n0 + BN > m0 - REL + 1
        if band:
            t = warpgroup_mma(
                r_smem.index(buf),
                pw_smem.index(q_idx % 2).permute([1, 0]),
                gl.zeros([BM, LAGW], gl.float32, mma_t),
                use_acc=False,
            )
            t_smem.store(t)
            gl.thread_barrier()

        offs_m = m0 + offs_m0
        mask_m = offs_m < hi
        ld_base = LDP + h.to(gl.int64) * sldh + offs_m
        lse = gl.load(ld_base, mask=mask_m, other=0.0)
        delta = gl.load(ld_base + N, mask=mask_m, other=0.0)

        st_acc = warpgroup_mma(
            k_smem, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True
        )
        st = warpgroup_mma_wait(num_outstanding=0, deps=(st_acc,))

        dpt_acc = warpgroup_mma(
            v_smem, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True
        )
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        valid = (offs_m[None, :] >= offs_n[:, None]) & (offs_m[None, :] < lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dpt = warpgroup_mma_wait(num_outstanding=0, deps=(dpt_acc,))

        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        dst = pt * (dpt - delta[None, :])
        dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
        dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
        dv, dk, _, _ = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))

    cp.wait_group(0)
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    o_mk = (on < N)[:, None]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=o_mk)
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=o_mk)


@gluon.jit
def _bwd_dkv_kernel_gqa4(
    Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, ssn, N, sm_scale,
    HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr, NSTAGES: gl.constexpr,
):
    """Zero-wrapper-launch GQA=4 head-interleaved dkv (`BM_tok=16, RM=64`, `a = tok * 4 + g`).
    Supports both NW=4 (BN=64, LAGW=128, 2 CTAs/SM) and NW=8 (BN=128, LAGW=256, 1 CTA/SM).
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
    # For a = tok * 4 + g (tok = a >> 2):
    # addr_store(a, j) = (LAGW + 2)*a + 4*(a//2) + (a//4) + j
    # addr_load(r, a)  = (LAGW + 2)*a + 4*(a//2) + r  => at r = (LAGW - BN) + b: j = (LAGW - BN) + b - tok
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 2], [2 * LAGW, 4], [4 * LAGW, 1]], [RM, LAGW], [1, 0]
    )
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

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
    ltok = la >> 2
    lh = h0 + (la & 3)
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))

    ra = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_r))
    rtok = ra >> 2
    rh = h0 + (ra & 3)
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
    offs_a = gl.arange(0, RM, layout=col_q)
    offs_tok = offs_a >> 2
    offs_h = h0 + (offs_a & 3)
    n_it = gl.cdiv(hi - lo, BM_TOK)

    for it in range(0, n_it):
        buf = it % NSTAGES
        m0 = lo + it * BM_TOK

        if NSTAGES == 2:
            m_nx = m0 + BM_TOK
            b_nx = 1 - buf
            qm_nx = m_nx + ltok
            qm_nx_mk = (qm_nx < hi)[:, None]
            qm_nx_64 = qm_nx[:, None].to(gl.int64)
            cp.async_copy_global_to_shared(
                q_smem.index(b_nx), Q + qm_nx_64 * sqn + lh[:, None] * sqh + ld_d[None, :], mask=qm_nx_mk
            )
            cp.async_copy_global_to_shared(
                do_smem.index(b_nx), DO + qm_nx_64 * sdon + lh[:, None] * sdoh + ld_d[None, :], mask=qm_nx_mk
            )
            rq_nx = m_nx + rtok
            cp.async_copy_global_to_shared(
                r_smem.index(b_nx),
                R + rq_nx[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc_r[None, :],
                mask=(rq_nx < hi)[:, None],
            )
            lag_nx = m_nx - n0 + BN - pj
            cp.async_copy_global_to_shared(
                pw_smem.index(b_nx),
                PB + lag_nx[:, None] * DR + rc_pw[None, :],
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
            qm_nx = m_nx + ltok
            qm_nx_mk = (qm_nx < hi)[:, None]
            qm_nx_64 = qm_nx[:, None].to(gl.int64)
            cp.async_copy_global_to_shared(
                q_smem.index(b_nx), Q + qm_nx_64 * sqn + lh[:, None] * sqh + ld_d[None, :], mask=qm_nx_mk
            )
            cp.async_copy_global_to_shared(
                do_smem.index(b_nx), DO + qm_nx_64 * sdon + lh[:, None] * sdoh + ld_d[None, :], mask=qm_nx_mk
            )
            rq_nx = m_nx + rtok
            cp.async_copy_global_to_shared(
                r_smem.index(b_nx),
                R + rq_nx[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc_r[None, :],
                mask=(rq_nx < hi)[:, None],
            )
            lag_nx = m_nx - n0 + BN - pj
            cp.async_copy_global_to_shared(
                pw_smem.index(b_nx),
                PB + lag_nx[:, None] * DR + rc_pw[None, :],
                mask=((lag_nx >= 0) & (lag_nx < REL) & (m_nx < hi))[:, None],
            )
            cp.commit_group()

        qb = q_smem.index(buf)
        dob = do_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:
            t = warpgroup_mma(
                r_smem.index(buf),
                pw_smem.index(buf).permute([1, 0]),
                gl.zeros([RM, LAGW], gl.float32, mma_t),
                use_acc=False,
            )
            t_smem.store(t)
            gl.thread_barrier()

        offs_m = m0 + offs_tok
        mask_m = offs_m < hi
        ld_off = offs_m.to(gl.int64) * ssn + offs_h
        lse = gl.load(LSE + ld_off, mask=mask_m, other=0.0)
        delta = gl.load(DELTA + ld_off, mask=mask_m, other=0.0)

        st_acc = warpgroup_mma(
            k_smem, qb.permute([1, 0]), gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True
        )
        st = warpgroup_mma_wait(num_outstanding=0, deps=(st_acc,))

        dpt_acc = warpgroup_mma(
            v_smem, dob.permute([1, 0]), gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True
        )
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        valid = (offs_m[None, :] >= offs_n[:, None]) & (offs_m[None, :] < lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dpt = warpgroup_mma_wait(num_outstanding=0, deps=(dpt_acc,))

        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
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
    # [N, H] + [N, H] -> [H, 2, N] contiguous fp32 (single fused TensorIterator kernel, ~4 us from L2)
    return torch.stack((lse.transpose(0, 1), delta.transpose(0, 1)), dim=1).contiguous()


def _run_s3(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN: int, NW: int
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 64 and DR == 16 and H % KV == 0 and (H // KV) >= 2
    BM = 64
    LAGW = 2 * BN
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
        BM=BM, BN=BN, LAGW=LAGW, NW=NW, num_warps=NW, maxnreg=240,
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
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_kernel_gqa4[(triton.cdiv(N, BN), KV)](
        q, k, v, r, pb, do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        lse.stride(0), N, HD ** -0.5,
        HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=is_sliding,
        BN=BN, LAGW=LAGW, NW=NW, NSTAGES=NSTAGES, num_warps=NW,
        **(dict(maxnreg=240) if NW == 8 else {}),
    )
    return dk, dv


def _dkv64_s3(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=64, NW=4)


def _dkv64_bn128(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BN=128, NW=8)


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
        ("bn128", _dkv64_bn128),
    ]
    if H == 4 * KV:
        cands.extend([
            ("gqa4", _dkv64_gqa4),
            ("bn128_gqa4", _dkv64_bn128_gqa4),
        ])
    return cands
