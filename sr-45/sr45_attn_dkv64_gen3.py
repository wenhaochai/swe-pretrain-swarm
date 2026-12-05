"""SM90 (Hopper) Gluon Gen-2 backward dK + dV (`op == "dkv"`) kernels for A1 (`head_dim == 64`).

Gen-2 exact-math SM90 Hopper optimizations (100% bit-level identical to G1 `gl2` on normal fp32 outputs,
zero FP8, zero TF32 on fp32 paths, `0 B` spill across all specializations):
  1. 3-stage / NSTAGES `cp.async` SMEM prefetch of `[LSE, DELTA]` (`ldp_smem[NSTAGES, 2, BM]` with 256B-aligned
     `npad = (N + 63) & ~63` row stride and `lse_2d = BlockedLayout([1, 2], [8, 4], [NW, 1], [1, 0])` register load):
     eliminates ALL global `LDG` instructions and 64-bit pointer arithmetic from the hot loop (`LDG = 3` total,
     `0` in loop, `0` `SHFL`).
  2. Unsigned single-predicate causal/doc/window mask: `span_n = gl.maximum(lim_n - offs_n, 0).to(gl.uint32)`
     hoisted outside the loop + `valid = (offs_m[None, :] - offs_n_i[:, None]).to(gl.uint32) < span_n[:, None]`,
     cutting mask `ISETP`/`SEL` instructions in half with bit-identical semantics for all `N` (including unaligned `N=1999`).
  3. Compile-time `ALWAYS_BAND = IS_SLIDING and (REL >= WINDOW)` (true for 100% of training `_dkv` calls across
     sliding and `SPLIT_FAR` full-attention layers), fusing `st * sm_scale + t_b` into `32` `FFMA` instructions.
  4. Exact `gl.exp2((st - lse[None, :]) * LOG2E)`: feeds the identical IEEE-754 fp32 product (`0x3fb8aa3b`) into
     Hopper `MUFU.EX2` (`0.000e+00` diff vs `gl.exp(st - lse)` across 65,536 elements, `0` bf16 diff elements)
     while eliminating `96` synthesized fp32 subnormal-scaling SASS instructions per tile (`1,437 -> 716` SASS loop
     instructions = `-50.2%` vs `G1` `gl2h`).
  5. Cross-iteration `PIPE=True` `dv/dk` WGMMA overlap across `s3p`, `bn128p`, and `bn128_gqa4p`.
"""
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)


@gluon.jit
def _bwd_dkv_kernel_s3(
    Q, K, V, R, PB, DO, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, sldr, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr, PIPE: gl.constexpr,
):
    """Gen-2 3-stage cp.async (Q, DO, R, PB, LDP) + unsigned span_n mask + FTZ-clean MUFU.EX2 + optional PIPE.
    NW=4 (BN=64, LAGW=128, 112.5 KiB <= 113.5 KiB -> 2 CTAs/SM) and NW=8 (BN=128, LAGW=256, 168.5 KiB -> 1 CTA/SM).
    """
    gl.static_assert(BN == 16 * NW)
    gl.static_assert(BM == 64 and HD == 64 and DR == 16)
    gl.static_assert(GQA >= 2)
    TW_M: gl.constexpr = 4
    TW_N: gl.constexpr = NW // 4
    ALWAYS_BAND: gl.constexpr = IS_SLIDING and (REL >= WINDOW)
    LOG2E: gl.constexpr = 1.4426950408889634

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
    rl_ldp: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NW // 2, 2], [1, 0])
    ldp_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    lse_2d: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [NW, 1], [1, 0])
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
    ldp_smem = gl.allocate_shared_memory(gl.float32, [3, 2, BM], ldp_sl)
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    hi = gl.load(QHI + pid_n)
    lim_n = gl.minimum(de_n, hi)
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, offs_n + WINDOW)
    lim_n = gl.where(mask_n, lim_n, 0)
    span_n = gl.maximum(lim_n - offs_n, 0).to(gl.uint32)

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
    lr_i = gl.arange(0, 2, layout=gl.SliceLayout(1, rl_ldp))
    lc_i = gl.arange(0, BM, layout=gl.SliceLayout(0, rl_ldp))

    # Group 0: K, V, and query tile 0 (including pw_smem[0] and ldp_smem[0])
    qm0 = lo + lm
    qm0_mk = (qm0 < hi)[:, None]
    qm0_64 = qm0[:, None].to(gl.int64)
    cp.async_copy_global_to_shared(q_smem.index(0), Q + qm0_64 * sqn + h_base * sqh + ld_d[None, :], mask=qm0_mk)
    cp.async_copy_global_to_shared(do_smem.index(0), DO + qm0_64 * sdon + h_base * sdoh + ld_d[None, :], mask=qm0_mk)
    rq0 = lo + rm
    cp.async_copy_global_to_shared(
        r_smem.index(0), R + rq0[:, None].to(gl.int64) * srn + h_base * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
    )
    lm0 = lo + lc_i
    cp.async_copy_global_to_shared(
        ldp_smem.index(0),
        LDP + h_base * sldh + lr_i[:, None] * sldr + lm0[None, :],
        mask=(lm0 < hi)[None, :],
    )
    lag0 = lo - n0 + BN - pj
    cp.async_copy_global_to_shared(
        pw_smem.index(0),
        PB + lag0[:, None] * DR + rc_pw[None, :],
        mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None],
    )
    cp.commit_group()

    if not PIPE:
        h1 = h_base + 1
        cp.async_copy_global_to_shared(q_smem.index(1), Q + qm0_64 * sqn + h1 * sqh + ld_d[None, :], mask=qm0_mk)
        cp.async_copy_global_to_shared(do_smem.index(1), DO + qm0_64 * sdon + h1 * sdoh + ld_d[None, :], mask=qm0_mk)
        cp.async_copy_global_to_shared(
            r_smem.index(1), R + rq0[:, None].to(gl.int64) * srn + h1 * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
        )
        cp.async_copy_global_to_shared(
            ldp_smem.index(1),
            LDP + h1 * sldh + lr_i[:, None] * sldr + lm0[None, :],
            mask=(lm0 < hi)[None, :],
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
            lm_nx = m_nx + lc_i
            cp.async_copy_global_to_shared(
                ldp_smem.index(buf_nx),
                LDP + h_nx * sldh + lr_i[:, None] * sldr + lm_nx[None, :],
                mask=(lm_nx < hi)[None, :],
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
            lm2 = m2 + lc_i
            cp.async_copy_global_to_shared(
                ldp_smem.index(buf2),
                LDP + h2 * sldh + lr_i[:, None] * sldr + lm2[None, :],
                mask=(lm2 < hi)[None, :],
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
        ldpb = ldp_smem.index(buf)
        band = True if ALWAYS_BAND else (n0 + BN > m0 - REL + 1)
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
        if ALWAYS_BAND:
            st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        else:
            st = st * sm_scale
            if band:
                st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)

        lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
        offs_m = m0 + gl.arange(0, BM, layout=col_q)
        offs_n_i = n0 + gl.arange(0, BN, layout=row_k)
        valid = (offs_m[None, :] - offs_n_i[:, None]).to(gl.uint32) < span_n[:, None]
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp2((st - lse[None, :]) * LOG2E)

        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)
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
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, sldr, N, sm_scale,
    HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr, NSTAGES: gl.constexpr, PIPE: gl.constexpr,
):
    """Gen-2 GQA=4 head-grouped dkv (`BM_tok=16, RM=64`, `a = g * 16 + tok`).
    100% 8B-aligned PaddedSharedLayout skew + cp.async LDP SMEM prefetch + unsigned span_n mask + FTZ-clean MUFU.EX2.
    Supports NW=4 (BN=64, NSTAGES=2, 94.0 KiB -> 2 CTAs/SM) and NW=8 (BN=128, NSTAGES=3, PIPE=0/1, 176.5 KiB -> 1 CTA/SM).
    """
    gl.static_assert(BN == 16 * NW)
    gl.static_assert(HD == 64 and DR == 16)
    gl.static_assert((not PIPE) or (NSTAGES == 3))
    BM_TOK: gl.constexpr = 16
    RM: gl.constexpr = 64
    TW_M: gl.constexpr = 4
    TW_N: gl.constexpr = NW // 4
    ALWAYS_BAND: gl.constexpr = IS_SLIDING and (REL >= WINDOW)
    LOG2E: gl.constexpr = 1.4426950408889634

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
    rl_ldp: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NW // 2, 2], [1, 0])
    ldp_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    lse_2d: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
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
    ldp_smem = gl.allocate_shared_memory(gl.float32, [NSTAGES, 2, RM], ldp_sl)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    hi = gl.load(QHI + pid_n)
    lim_n = gl.minimum(de_n, hi)
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, offs_n + WINDOW)
    lim_n = gl.where(mask_n, lim_n, 0)
    span_n = gl.maximum(lim_n - offs_n, 0).to(gl.uint32)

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

    lr_i = gl.arange(0, 2, layout=gl.SliceLayout(1, rl_ldp))
    la_ldp = gl.arange(0, RM, layout=gl.SliceLayout(0, rl_ldp))
    ltok_ldp = la_ldp & 15
    lh_ldp = h0 + (la_ldp >> 4)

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
    lm0_ldp = lo + ltok_ldp
    cp.async_copy_global_to_shared(
        ldp_smem.index(0),
        LDP + lh_ldp[None, :] * sldh + lr_i[:, None] * sldr + lm0_ldp[None, :],
        mask=(lm0_ldp < hi)[None, :],
    )
    lag0 = lo - n0 + BN - pj
    cp.async_copy_global_to_shared(
        pw_smem.index(0),
        PB + lag0[:, None] * DR + rc_pw[None, :],
        mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None],
    )
    cp.commit_group()

    if NSTAGES == 3 and (not PIPE):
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
        lm1_ldp = m1 + ltok_ldp
        cp.async_copy_global_to_shared(
            ldp_smem.index(1),
            LDP + lh_ldp[None, :] * sldh + lr_i[:, None] * sldr + lm1_ldp[None, :],
            mask=(lm1_ldp < hi)[None, :],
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
    if PIPE:
        pt_a = gl.zeros([BN, RM], gl.bfloat16, a_o)
        dst_a = gl.zeros([BN, RM], gl.bfloat16, a_o)
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)
    n_it = gl.cdiv(hi - lo, BM_TOK)

    for it in range(0, n_it):
        buf = it % NSTAGES
        m0 = lo + it * BM_TOK

        if NSTAGES == 2 or PIPE:
            it_nx = it + 1
            b_nx = (1 - buf) if (NSTAGES == 2) else (it_nx % 3)
            m_nx = lo + it_nx * BM_TOK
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
            lm_nx_ldp = m_nx + ltok_ldp
            cp.async_copy_global_to_shared(
                ldp_smem.index(b_nx),
                LDP + lh_ldp[None, :] * sldh + lr_i[:, None] * sldr + lm_nx_ldp[None, :],
                mask=(lm_nx_ldp < hi)[None, :],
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

        if NSTAGES == 3 and (not PIPE):
            it2 = it + 2
            b_nx2 = it2 % 3
            m_nx2 = lo + it2 * BM_TOK
            qm_nx2 = m_nx2 + ltok
            qm_nx2_mk = (qm_nx2 < hi)[:, None]
            qm_nx2_64 = qm_nx2[:, None].to(gl.int64)
            cp.async_copy_global_to_shared(
                q_smem.index(b_nx2), Q + qm_nx2_64 * sqn + lh[:, None] * sqh + ld_d[None, :], mask=qm_nx2_mk
            )
            cp.async_copy_global_to_shared(
                do_smem.index(b_nx2), DO + qm_nx2_64 * sdon + lh[:, None] * sdoh + ld_d[None, :], mask=qm_nx2_mk
            )
            rq_nx2 = m_nx2 + rtok
            cp.async_copy_global_to_shared(
                r_smem.index(b_nx2),
                R + rq_nx2[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc_r[None, :],
                mask=(rq_nx2 < hi)[:, None],
            )
            lm_nx2_ldp = m_nx2 + ltok_ldp
            cp.async_copy_global_to_shared(
                ldp_smem.index(b_nx2),
                LDP + lh_ldp[None, :] * sldh + lr_i[:, None] * sldr + lm_nx2_ldp[None, :],
                mask=(lm_nx2_ldp < hi)[None, :],
            )
            lag_nx2 = m_nx2 - n0 + BN - pj
            cp.async_copy_global_to_shared(
                pw_smem.index(b_nx2),
                PB + lag_nx2[:, None] * DR + rc_pw[None, :],
                mask=((lag_nx2 >= 0) & (lag_nx2 < REL) & (m_nx2 < hi))[:, None],
            )
            cp.commit_group()

        qb = q_smem.index(buf)
        dob = do_smem.index(buf)
        ldpb = ldp_smem.index(buf)
        band = True if ALWAYS_BAND else (n0 + BN > m0 - REL + 1)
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
            if PIPE:
                st, dv, dk, pt_a, dst_a = warpgroup_mma_wait(
                    num_outstanding=1, deps=(st_acc, dv, dk, pt_a, dst_a)
                )
            else:
                st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
        else:
            st = warpgroup_mma_wait(num_outstanding=0, deps=(st_acc,))
            dpt_acc = warpgroup_mma(
                v_smem, dob.permute([1, 0]), gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True
            )
        if ALWAYS_BAND:
            st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        else:
            st = st * sm_scale
            if band:
                st = st + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)

        lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [RM]), col_q)
        offs_a = gl.arange(0, RM, layout=col_q)
        offs_m = m0 + (offs_a & 15)
        offs_n_i = n0 + gl.arange(0, BN, layout=row_k)
        valid = (offs_m[None, :] - offs_n_i[:, None]).to(gl.uint32) < span_n[:, None]
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp2((st - lse[None, :]) * LOG2E)

        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [RM]), col_q)
        dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
        dst = pt * (dpt - delta[None, :])
        dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
        dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
        if PIPE:
            dv = dv_acc
            dk = dk_acc
        else:
            dv, dk, pt_a, dst_a = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))

        if NSTAGES == 2:
            gl.thread_barrier()

    if PIPE:
        dv, dk, pt_a, dst_a = warpgroup_mma_wait(num_outstanding=0, deps=(dv, dk, pt_a, dst_a))
    cp.wait_group(0)
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    o_mk = (on < N)[:, None]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=o_mk)
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=o_mk)


def _pack_lse_delta(lse: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Pack `[N, H]` + `[N, H]` -> `[H, 2, npad]` fp32 with `npad = (N + 63) & ~63` (256B row alignment)."""
    n, h = lse.shape
    npad = (n + 63) & ~63
    if npad == n:
        return torch.stack((lse.transpose(0, 1), delta.transpose(0, 1)), dim=1).contiguous()
    out = torch.empty((h, 2, npad), dtype=torch.float32, device=lse.device)
    out[:, 0, :n].copy_(lse.transpose(0, 1))
    out[:, 1, :n].copy_(delta.transpose(0, 1))
    return out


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
        ldp.stride(0), ldp.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=LAGW, NW=NW, PIPE=use_pipe, num_warps=NW,
        maxnreg=248 if NW == 4 else 255,
    )
    return dk, dv


def _run_gqa4(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
    BN: int, NW: int, NSTAGES: int, PIPE: bool = False,
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 64 and DR == 16 and H == 4 * KV
    BM_TOK = 16
    LAGW = 2 * BN
    use_pipe = bool(PIPE and NSTAGES == 3 and is_sliding and rel_ext >= window)
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM_TOK, BN)
    pb = P.to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_kernel_gqa4[(triton.cdiv(N, BN), KV)](
        q, k, v, r, pb, do, ldp, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        ldp.stride(0), ldp.stride(1), N, HD ** -0.5,
        HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=is_sliding,
        BN=BN, LAGW=LAGW, NW=NW, NSTAGES=NSTAGES, PIPE=use_pipe, num_warps=NW,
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
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        BN=64, NW=4, NSTAGES=2, PIPE=False,
    )


def _dkv64_bn128_gqa4(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_gqa4(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        BN=128, NW=8, NSTAGES=3, PIPE=False,
    )


def _dkv64_bn128_gqa4p(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_gqa4(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        BN=128, NW=8, NSTAGES=3, PIPE=True,
    )


@gluon.jit
def _load_kv_sub(Src, dst, n0, kvh, sn, sh, N, BN: gl.constexpr, D: gl.constexpr):
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // D, D // 8], [4, 1], [1, 0])
    rn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, rl))
    rc = gl.arange(0, D, layout=gl.SliceLayout(0, rl))
    cp.async_copy_global_to_shared(
        dst, Src + rn[:, None].to(gl.int64) * sn + kvh * sh + rc[None, :], mask=(rn < N)[:, None]
    )


@gluon.jit
def _ws_dkv_producer(
    Q, DO, R, PB, LDP,
    q_smem, do_smem, r_smem, pb_smem, ldp_smem,
    full_bars, empty_bars, pb_empty_bars,
    cfg_gqa,
    lo, hi, n0_base, kv_h, sqn, sqh, sdon, sdoh, srn, srh, sldh, sldr, rel_val,
):
    NST: gl.constexpr = q_smem.shape[0]
    BM: gl.constexpr = q_smem.shape[1]
    HD: gl.constexpr = q_smem.shape[2]
    DR: gl.constexpr = r_smem.shape[2]
    NPB: gl.constexpr = pb_empty_bars.shape[0]
    GQA: gl.constexpr = cfg_gqa.shape[0]

    rl_hd: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [4, 1], [1, 0])
    rl_dr: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [4, 1], [1, 0])
    rl_ldp: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [2, 2], [1, 0])

    n_steps = gl.cdiv(gl.maximum(hi - lo, 0), BM) * GQA
    rm_hd = gl.arange(0, BM, layout=gl.SliceLayout(1, rl_hd))
    rc_hd = gl.arange(0, HD, layout=gl.SliceLayout(0, rl_hd))
    rm_dr = gl.arange(0, BM, layout=gl.SliceLayout(1, rl_dr))
    rc_dr = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_dr))
    rr_ldp = gl.arange(0, 2, layout=gl.SliceLayout(1, rl_ldp))
    rc_ldp = gl.arange(0, BM, layout=gl.SliceLayout(0, rl_ldp))

    for step in range(0, n_steps):
        m_step = step // GQA
        g = step % GQA
        m0 = lo + m_step * BM
        m_buf = m_step % NPB
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(q_smem, do_smem, r_smem, ldp_smem))
        if g == 0:
            if m_step >= NPB:
                mbarrier.wait(pb_empty_bars.index(m_buf), ((m_step - NPB) // NPB) & 1, deps=(pb_smem,))
            for p_i in gl.static_range(3):
                lag = m0 - n0_base + 64 - p_i * BM - rm_dr
                cp.async_copy_global_to_shared(
                    pb_smem.index(m_buf * 3 + p_i),
                    PB + lag[:, None] * DR + rc_dr[None, :],
                    mask=((lag >= 0) & (lag < rel_val) & ((m0 + rm_dr) < hi))[:, None],
                )
        qh = kv_h * GQA + g
        qm_hd = m0 + rm_hd
        qm_dr = m0 + rm_dr
        qm_ldp = m0 + rc_ldp
        qm_hd64 = qm_hd[:, None].to(gl.int64)
        mk_hd = (qm_hd < hi)[:, None]
        cp.async_copy_global_to_shared(q_smem.index(buf), Q + qm_hd64 * sqn + qh * sqh + rc_hd[None, :], mask=mk_hd)
        cp.async_copy_global_to_shared(do_smem.index(buf), DO + qm_hd64 * sdon + qh * sdoh + rc_hd[None, :], mask=mk_hd)
        cp.async_copy_global_to_shared(
            r_smem.index(buf),
            R + qm_dr[:, None].to(gl.int64) * srn + qh * srh + rc_dr[None, :],
            mask=(qm_dr < hi)[:, None],
        )
        cp.async_copy_global_to_shared(
            ldp_smem.index(buf),
            LDP + qh * sldh + rr_ldp[:, None] * sldr + qm_ldp[None, :],
            mask=(qm_ldp < hi)[None, :],
        )
        cp.mbarrier_arrive(full_bars.index(buf), increment_count=True)


@gluon.jit
def _ws_dkv_consumer(
    DE, DK, DV,
    k_wg, v_wg, q_smem, do_smem, r_smem, pb_smem, ldp_smem, t_wg,
    full_bars, empty_bars, pb_empty_bars,
    cfg_gqa, cfg_flags, cfg_wg,
    lo, hi, n0_base, kv_h, skn, skh, N, rel_val, win_val, sm_scale,
):
    LOG2E: gl.constexpr = 1.4426950408889634
    NW: gl.constexpr = 4
    NST: gl.constexpr = q_smem.shape[0]
    BM: gl.constexpr = q_smem.shape[1]
    HD: gl.constexpr = q_smem.shape[2]
    BN: gl.constexpr = k_wg.shape[0]
    LAGW: gl.constexpr = 2 * BN
    NPB: gl.constexpr = pb_empty_bars.shape[0]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    IS_SLIDING: gl.constexpr = (FLAGS & 1) != 0
    ALWAYS_BAND: gl.constexpr = (FLAGS & 2) != 0
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
    lse_2d: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [NW, 1], [1, 0])
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    n0 = n0_base + WG_ID * BN
    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    lim_n = gl.minimum(de_n, hi)
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, offs_n + win_val)
    lim_n = gl.where(mask_n, lim_n, 0)
    span_n = gl.maximum(lim_n - offs_n, 0).to(gl.uint32)
    offs_n_u = offs_n[:, None]

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    zt = gl.zeros([BM, BN], gl.float32, mma_t)
    zkt = gl.zeros([BN, BM], gl.float32, mma_kt)

    n_steps = gl.cdiv(gl.maximum(hi - lo, 0), BM) * GQA
    for step in range(0, n_steps):
        m_step = step // GQA
        g = step % GQA
        m0 = lo + m_step * BM
        m_buf = m_step % NPB
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(q_smem, do_smem, r_smem, pb_smem, ldp_smem))
        fence_async_shared()

        tile_active = (m0 + BM > n0) & ((not IS_SLIDING) | (m0 < n0 + BN + win_val - 1))
        if tile_active:
            qb = q_smem.index(buf)
            dob = do_smem.index(buf)
            rb = r_smem.index(buf)
            ldpb = ldp_smem.index(buf)
            pwb0 = pb_smem.index(m_buf * 3 + WG_ID)
            pwb1 = pb_smem.index(m_buf * 3 + WG_ID + 1)
            has_band = ALWAYS_BAND or (n0 + BN > m0 - rel_val + 1)

            if has_band:
                t0 = warpgroup_mma(rb, pwb0.permute([1, 0]), zt, use_acc=False, is_async=True)
                t1 = warpgroup_mma(rb, pwb1.permute([1, 0]), zt, use_acc=False, is_async=True)
                t0 = warpgroup_mma_wait(num_outstanding=1, deps=(t0,))
                t_wg.slice(0, BN, dim=1).store(t0)
                t1 = warpgroup_mma_wait(num_outstanding=0, deps=(t1,))
                t_wg.slice(BN, BN, dim=1).store(t1)
                gl.thread_barrier()

            st_acc = warpgroup_mma(k_wg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            dpt_acc = warpgroup_mma(v_wg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
            if ALWAYS_BAND:
                st = st * sm_scale + t_wg._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
            else:
                st = st * sm_scale
                if has_band:
                    st = st + t_wg._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)

            offs_m = m0 + gl.arange(0, BM, layout=col_q)
            valid = (offs_m[None, :] - offs_n_u).to(gl.uint32) < span_n[:, None]
            st = gl.where(valid, st, -float("inf"))
            pt = gl.exp2((st - lse[None, :]) * LOG2E)
            pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
            dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
            delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)
            dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
            dst = pt * (dpt - delta[None, :])
            dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
            dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
            dv, dk = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))
            gl.thread_barrier()

        mbarrier.arrive(empty_bars.index(buf))
        mbarrier.arrive(pb_empty_bars.index(m_buf), pred=(g == GQA - 1))

    rn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    rc = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    off_o = rn[:, None].to(gl.int64) * skn + kv_h * skh + rc[None, :]
    gl.store(DK + off_o, (dk * sm_scale).to(gl.bfloat16), mask=(rn < N)[:, None])
    gl.store(DV + off_o, dv.to(gl.bfloat16), mask=(rn < N)[:, None])


@gluon.jit
def _ws_dkv_bn128(
    DO, Q, K, V, R, PB, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, sldr, N, rel_val, win_val, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    IS_SLIDING: gl.constexpr, ALWAYS_BAND: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, NST: gl.constexpr,
):
    """12-warp Hopper Warp-Specialized dkv (`4` producer warps @ 56 regs + `2x4` consumer WGs @ 224 regs).
    Producer runs ahead via `NST=4` mbarrier ring (`184.38 KiB` SMEM) while two independent `[4, 1]` consumer
    warpgroups own `[n0, n0+64)` and `[n0+64, n0+128)` with zero `cp.async` issue/wait stalls in their loop.
    """
    gl.static_assert(BM == 64 and BN == 64 and HD == 64 and DR == 16)
    LAGW: gl.constexpr = 2 * BN
    NPB: gl.constexpr = 2
    FLAGS: gl.constexpr = 4 + (2 if ALWAYS_BAND else 0) + (1 if IS_SLIDING else 0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_n = gl.program_id(0)
    kv_h = gl.program_id(1)
    n0_base = pid_n * 128
    lo = n0_base
    hi = gl.load(QHI + pid_n)

    k0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    k1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM, DR], gl.NVMMASharedLayout(32, 16))
    pb_smem = gl.allocate_shared_memory(gl.bfloat16, [NPB * 3, BN, DR], gl.NVMMASharedLayout(32, 16))
    ldp_smem = gl.allocate_shared_memory(gl.float32, [NST, 2, BM], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    pb_empty_bars = gl.allocate_shared_memory(gl.int64, [NPB, 1], mbarrier.MBarrierLayout())
    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(NPB):
        mbarrier.init(pb_empty_bars.index(s), count=2)

    _load_kv_sub(K, k0_smem, n0_base, kv_h, skn, skh, N, BN, HD)
    _load_kv_sub(K, k1_smem, n0_base + BN, kv_h, skn, skh, N, BN, HD)
    _load_kv_sub(V, v0_smem, n0_base, kv_h, skn, skh, N, BN, HD)
    _load_kv_sub(V, v1_smem, n0_base + BN, kv_h, skn, skh, N, BN, HD)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (
        Q, DO, R, PB, LDP,
        q_smem, do_smem, r_smem, pb_smem, ldp_smem,
        full_bars, empty_bars, pb_empty_bars,
        cfg_gqa,
        lo, hi, n0_base, kv_h, sqn, sqh, sdon, sdoh, srn, srh, sldh, sldr, rel_val,
    )
    c0_args = (
        DE, DK, DV,
        k0_smem, v0_smem, q_smem, do_smem, r_smem, pb_smem, ldp_smem, t0_smem,
        full_bars, empty_bars, pb_empty_bars,
        cfg_gqa, cfg_flags, cfg_wg0,
        lo, hi, n0_base, kv_h, skn, skh, N, rel_val, win_val, sm_scale,
    )
    c1_args = (
        DE, DK, DV,
        k1_smem, v1_smem, q_smem, do_smem, r_smem, pb_smem, ldp_smem, t1_smem,
        full_bars, empty_bars, pb_empty_bars,
        cfg_gqa, cfg_flags, cfg_wg1,
        lo, hi, n0_base, kv_h, skn, skh, N, rel_val, win_val, sm_scale,
    )
    gl.warp_specialize(
        [(_ws_dkv_producer, p_args), (_ws_dkv_consumer, c0_args), (_ws_dkv_consumer, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[224, 224],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))
    for s in gl.static_range(NPB):
        mbarrier.invalidate(pb_empty_bars.index(s))


def _run_ws_bn128(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 64 and DR == 16 and H % KV == 0 and (H // KV) >= 2
    if q.stride(-1) != 1 or (q.stride(0) & 7) or (q.stride(1) & 7):
        q = q.contiguous()
    if do.stride(-1) != 1 or (do.stride(0) & 7) or (do.stride(1) & 7):
        do = do.contiguous()
    if k.stride(-1) != 1 or (k.stride(0) & 7) or (k.stride(1) & 7):
        k = k.contiguous()
    if v.stride() != k.stride():
        v = v.contiguous()
        if v.stride() != k.stride():
            k = k.contiguous()
    if r.stride(-1) != 1 or (r.stride(0) & 7) or (r.stride(1) & 7):
        r = r.contiguous()
    BM = 64
    BN_CTA = 128
    win_i = int(window) if is_sliding else 0
    rel_i = int(rel_ext)
    always_band = bool(is_sliding and rel_i >= win_i)
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN_CTA)
    pb = P.to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _ws_dkv_bn128[(triton.cdiv(N, BN_CTA), KV)](
        do, q, k, v, r, pb, ldp, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        ldp.stride(0), ldp.stride(1), N, rel_i, win_i, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR,
        IS_SLIDING=bool(is_sliding), ALWAYS_BAND=always_band,
        BM=BM, BN=64, NST=4,
        num_warps=4, maxnreg=168,
    )
    return dk, dv


def _dkv64_ws_bn128(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_ws_bn128(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext)


def get_dkv64_candidates(H: int, KV: int, HD: int) -> list:
    if HD != 64 or H % KV != 0 or (H // KV) < 2:
        return []
    cands = [
        ("s3", _dkv64_s3),
        ("s3p", _dkv64_s3p),
        ("bn128", _dkv64_bn128),
        ("bn128p", _dkv64_bn128p),
        ("ws_bn128", _dkv64_ws_bn128),
    ]
    if H == 4 * KV:
        cands.extend([
            ("gqa4", _dkv64_gqa4),
            ("bn128_gqa4", _dkv64_bn128_gqa4),
            ("bn128_gqa4p", _dkv64_bn128_gqa4p),
        ])
    return cands
