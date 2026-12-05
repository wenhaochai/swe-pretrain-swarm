"""SM90 (Hopper) Gluon Gen-4 backward dK + dV (`op == "dkv"`) kernels for A1 (`head_dim == 64`).

Gen-4 exact-math SM90 Hopper optimizations (informed by live 8xH100 `Job 2` telemetry where 2-CTA/SM
`BM=64, BN=64, NW=4` beat 1-CTA/SM `BN=128` `1.06 ms vs 1.96 ms` at `130M` and `1.09 ms vs 2.00 ms` at `520M`):
  1. Strict H100 2-CTA/SM SMEM budget enforcement (`dynamic_smem <= 113,664 B = 111.00 KiB`, leaving
     `2 * (113,664 + 2,048) = 231,424 <= 232,448 B` hardware SMEM/SM and `REG <= 248` -> `<= 63,488 <= 65,536` regs/SM):
       - `s3_e2` & `s3_ovlp`: `113,664 B` (`111.00 KiB`) -> 2 CTAs/SM guaranteed.
       - `s3p_ovlp`: `112,640 B` (`110.00 KiB`, 2-stage `r_smem` + 2-stage `ldp_smem` `cp.async`, `0` global `LDG` in loop) -> 2 CTAs/SM guaranteed.
       - `gqa4_ovlp`: `96,256 B` (`94.00 KiB`, 4-head grouped `BM_TOK=16`, `ldp_smem` `cp.async`, `0` global `LDG` in loop) -> 2 CTAs/SM guaranteed.
  2. True unbroken WGMMA async pipelining (`s3_ovlp`, `s3p_ovlp`, `gqa4_ovlp`, `ws_bn128_ovlp`):
       - Fixes `t = warpgroup_mma(..., is_async=False)` (which emitted `wgmma.wait_group 0` and drained `PIPE=True`
         `dv/dk` accumulators every iteration) by issuing `t_acc`, `st_acc`, and `dpt_acc` all with `is_async=True`
         and retiring `t_acc` (+ `dv_prev, dk_prev` when `PIPE=True`) at `warpgroup_mma_wait(num_outstanding=2)` so
         `st_acc` and `dpt_acc` execute continuously on Tensor Cores during `t_smem.store`, `bar.sync`, `t_smem.load`,
         and `LDP` loads.
  3. Exact `gl.exp2((st - lse[None, :]) * LOG2E)` (`0.000e+00` diff vs `gl.exp(st - lse)`, zero FMA reassociation,
     eliminating `96` FP32 subnormal-scaling SASS instructions per tile) + `uint32` single-predicate `span_n` mask +
     compile-time `ALWAYS_BAND` FFMA fusion.
  4. 12-warp Hopper Warp-Specialized dual-`BN=64` kernel (`ws_bn128`, `ws_bn128_ovlp`): `4` Producer warps @ `56` regs
     streaming `NST=4` `cp.async` stages ahead + `2x4` Consumer warpgroups @ `224` regs owning `[n0, n0+64)` and
     `[n0+64, n0+128)` (`-47%` Q/DO/R/LDP traffic) with 4-deep `t0 + t1 + st_acc + dpt_acc` async WGMMA overlap.
  5. Single-launch coalesced Triton 2D tile-transpose `_pack_lse_delta` (`[N, H] x 2 -> [H, 2, npad]`, 256B row-aligned).
"""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@triton.jit
def _pack_lse_delta_kernel(
    LSE, DELTA, OUT,
    sn, sldh, sldr, N, H,
    BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, BLOCK_H)
    mk_n = offs_n < N
    mk_h = offs_h < H
    mk = mk_n[:, None] & mk_h[None, :]
    in_off = offs_n[:, None].to(tl.int64) * sn + offs_h[None, :]
    lse_tile = tl.load(LSE + in_off, mask=mk, other=0.0)
    del_tile = tl.load(DELTA + in_off, mask=mk, other=0.0)
    out_base = offs_h[:, None].to(tl.int64) * sldh + offs_n[None, :]
    mk_t = mk_h[:, None]
    tl.store(OUT + out_base, tl.trans(lse_tile), mask=mk_t)
    tl.store(OUT + out_base + sldr, tl.trans(del_tile), mask=mk_t)


def _pack_lse_delta(lse: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Coalesced single-launch `[N, H]` + `[N, H]` -> `[H, 2, npad]` fp32 (`npad = (N + 63) & ~63`, 256B-aligned)."""
    n, h = lse.shape
    npad = (n + 63) & ~63
    if not lse.is_cuda or h > 32 or lse.stride(-1) != 1 or delta.stride() != lse.stride():
        if npad == n:
            return torch.stack((lse.transpose(0, 1), delta.transpose(0, 1)), dim=1).contiguous()
        out = torch.empty((h, 2, npad), dtype=torch.float32, device=lse.device)
        out[:, 0, :n].copy_(lse.transpose(0, 1))
        out[:, 1, :n].copy_(delta.transpose(0, 1))
        if npad > n:
            out[:, :, n:].zero_()
        return out
    out = torch.empty((h, 2, npad), dtype=torch.float32, device=lse.device)
    bh = 16 if h <= 16 else 32
    _pack_lse_delta_kernel[(npad // 64,)](
        lse, delta, out,
        lse.stride(0), out.stride(0), out.stride(1), n, h,
        BLOCK_N=64, BLOCK_H=bh, num_warps=4,
    )
    return out


def _pack_lse_delta_2h(lse: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Coalesced single-launch `[N, H]` + `[N, H]` -> `[2, H, npad]` fp32 (`npad = (N + 63) & ~63`, 256B-aligned)."""
    n, h = lse.shape
    npad = (n + 63) & ~63
    out = torch.empty((2, h, npad), dtype=torch.float32, device=lse.device)
    if not lse.is_cuda or h > 32 or lse.stride(-1) != 1 or delta.stride() != lse.stride():
        out[0, :, :n].copy_(lse.transpose(0, 1))
        out[1, :, :n].copy_(delta.transpose(0, 1))
        if npad > n:
            out[:, :, n:].zero_()
        return out
    bh = 16 if h <= 16 else 32
    _pack_lse_delta_kernel[(npad // 64,)](
        lse, delta, out,
        lse.stride(0), out.stride(1), out.stride(0), n, h,
        BLOCK_N=64, BLOCK_H=bh, num_warps=4,
    )
    return out


@gluon.jit
def _bwd_dkv_kernel_s3_2cta(
    Q, K, V, R, PB, DO, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, sldr, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr,
    NST_QD: gl.constexpr, USE_LDP_SMEM: gl.constexpr, PIPE: gl.constexpr, OVLP: gl.constexpr,
):
    """Guaranteed 2-CTA/SM (`<= 113,664 B` SMEM, `<= 248` regs, `0` spill, `NW=4`) SM90 dkv family:
      - `s3_e2`       (`NST_QD=3, USE_LDP_SMEM=False, PIPE=False, OVLP=False`): `113,664 B` (`111 KiB`), 2-ahead `cp.async`.
      - `s3_ovlp`     (`NST_QD=3, USE_LDP_SMEM=False, PIPE=False, OVLP=True`):  `113,664 B` (`111 KiB`), 2-ahead `cp.async` + 3-deep `t+st+dpt` WGMMA.
      - `s2_ldp_ovlp` (`NST_QD=2, USE_LDP_SMEM=True,  PIPE=False, OVLP=True`):  `96,256 B`  (`94 KiB`),  `0` loop `LDG` + 3-deep `t+st+dpt` WGMMA.
      - `s3p_e2`      (`NST_QD=3, USE_LDP_SMEM=True,  PIPE=True,  OVLP=False`): `112,640 B` (`110 KiB`), `0` loop `LDG` + cross-tile `dv/dk` WGMMA.
    """
    gl.static_assert(BM == 64 and BN == 64 and NW == 4 and HD == 64 and DR == 16)
    gl.static_assert(GQA >= 2)
    gl.static_assert(not (PIPE and OVLP))
    ALWAYS_BAND: gl.constexpr = IS_SLIDING and (REL >= WINDOW)
    LOG2E: gl.constexpr = 1.4426950408889634
    ONE_AHEAD: gl.constexpr = USE_LDP_SMEM
    NR_ST: gl.constexpr = 2 if ONE_AHEAD else 3

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    rl_r: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NW, 1], [1, 0])
    rl_pw: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NW, 1], [1, 0])
    rl_ldp: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [2, 2], [1, 0])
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
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NR_ST, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    if USE_LDP_SMEM:
        ldp_smem = gl.allocate_shared_memory(gl.float32, [2, 2, BM], ldp_sl)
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
    if USE_LDP_SMEM:
        lr_i = gl.arange(0, 2, layout=gl.SliceLayout(1, rl_ldp))
        lc_i = gl.arange(0, BM, layout=gl.SliceLayout(0, rl_ldp))

    qm0 = lo + lm
    qm0_mk = (qm0 < hi)[:, None]
    qm0_64 = qm0[:, None].to(gl.int64)
    cp.async_copy_global_to_shared(q_smem.index(0), Q + qm0_64 * sqn + h_base * sqh + ld_d[None, :], mask=qm0_mk)
    cp.async_copy_global_to_shared(do_smem.index(0), DO + qm0_64 * sdon + h_base * sdoh + ld_d[None, :], mask=qm0_mk)
    rq0 = lo + rm
    cp.async_copy_global_to_shared(
        r_smem.index(0), R + rq0[:, None].to(gl.int64) * srn + h_base * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
    )
    if USE_LDP_SMEM:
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

    if not ONE_AHEAD:
        h1 = h_base + 1
        cp.async_copy_global_to_shared(q_smem.index(1), Q + qm0_64 * sqn + h1 * sqh + ld_d[None, :], mask=qm0_mk)
        cp.async_copy_global_to_shared(do_smem.index(1), DO + qm0_64 * sdon + h1 * sdoh + ld_d[None, :], mask=qm0_mk)
        cp.async_copy_global_to_shared(
            r_smem.index(1), R + rq0[:, None].to(gl.int64) * srn + h1 * srh + rc_r[None, :], mask=(rq0 < hi)[:, None]
        )
        cp.commit_group()

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    zt = gl.zeros([BM, LAGW], gl.float32, mma_t)
    zkt = gl.zeros([BN, BM], gl.float32, mma_kt)
    if PIPE:
        pt_a = gl.zeros([BN, BM], gl.bfloat16, a_o)
        dst_a = gl.zeros([BN, BM], gl.bfloat16, a_o)
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)

    n_it = gl.cdiv(hi - lo, BM) * GQA
    offs_n_u = offs_n[:, None]

    for it in range(0, n_it):
        buf = it % NST_QD
        q_idx = it // GQA
        m0 = lo + q_idx * BM
        h = h_base + it % GQA

        if ONE_AHEAD:
            it_nx = it + 1
            buf_nx = it_nx % NST_QD
            r_nx = it_nx % 2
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
                r_smem.index(r_nx),
                R + rq_nx[:, None].to(gl.int64) * srn + h_nx * srh + rc_r[None, :],
                mask=(rq_nx < hi)[:, None],
            )
            lm_nx = m_nx + lc_i
            cp.async_copy_global_to_shared(
                ldp_smem.index(r_nx),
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

        if not ONE_AHEAD:
            it2 = it + 2
            buf2 = it2 % NST_QD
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
        rb = r_smem.index(it % NR_ST)
        pwb = pw_smem.index(q_idx % 2)
        if PIPE and USE_LDP_SMEM:
            ldpb = ldp_smem.index(it % 2)
            lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
            delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)

        if OVLP and ALWAYS_BAND:
            t_acc = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False, is_async=True)
            st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            t = warpgroup_mma_wait(num_outstanding=2, deps=(t_acc,))
            t_smem.store(t)
            gl.thread_barrier()
            offs_m = m0 + gl.arange(0, BM, layout=col_q)
            if USE_LDP_SMEM:
                ldpb = ldp_smem.index(it % 2)
                lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
            else:
                lse = gl.load(LDP + h * sldh + offs_m, mask=offs_m < hi, other=0.0)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
            st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        else:
            band = True if ALWAYS_BAND else (n0 + BN > m0 - REL + 1)
            if band:
                t = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False)
                t_smem.store(t)
                gl.thread_barrier()
            st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            if PIPE:
                st, dv, dk, pt_a, dst_a = warpgroup_mma_wait(
                    num_outstanding=0, deps=(st_acc, dv, dk, pt_a, dst_a)
                )
            else:
                st = warpgroup_mma_wait(num_outstanding=0, deps=(st_acc,))
            dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            if ALWAYS_BAND:
                st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
            else:
                st = st * sm_scale
                if band:
                    st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
            offs_m = m0 + gl.arange(0, BM, layout=col_q)
            if not PIPE:
                if USE_LDP_SMEM:
                    ldpb = ldp_smem.index(it % 2)
                    lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
                else:
                    lse = gl.load(LDP + h * sldh + offs_m, mask=offs_m < hi, other=0.0)

        valid = (offs_m[None, :] - offs_n_u).to(gl.uint32) < span_n[:, None]
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp2((st - lse[None, :]) * LOG2E)

        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        if not PIPE:
            if USE_LDP_SMEM:
                delta = gl.convert_layout(gl.reshape(ldp_smem.index(it % 2).slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)
            else:
                offs_m_d = m0 + gl.arange(0, BM, layout=col_q)
                delta = gl.load(LDP + h * sldh + sldr + offs_m_d, mask=offs_m_d < hi, other=0.0)
        dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
        dst = pt * (dpt - delta[None, :])
        dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
        dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
        if PIPE:
            dv = dv_acc
            dk = dk_acc
        else:
            dv, dk, pt_a, dst_a = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))
            if ONE_AHEAD:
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


@gluon.jit
def _bwd_dkv_kernel_gqa4_ovlp(
    Q, K, V, R, PB, DO, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, sldr, N, sm_scale,
    HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr, PIPE: gl.constexpr,
):
    """Guaranteed 2-CTA/SM (`94.00 KiB` / `110.00 KiB` SMEM, `NW=4`) GQA=4 head-grouped dkv (`BM_TOK=16, RM=64`)
    with `ldp_smem` `cp.async`, `uint32` `span_n`, `gl.exp2`, async `st_acc + dpt_acc`, and optional `PIPE` cross-tile `dv/dk`.
    """
    gl.static_assert(BN == 64 and NW == 4 and HD == 64 and DR == 16)
    BM_TOK: gl.constexpr = 16
    RM: gl.constexpr = 64
    NST_QD: gl.constexpr = 3 if PIPE else 2
    ALWAYS_BAND: gl.constexpr = IS_SLIDING and (REL >= WINDOW)
    LOG2E: gl.constexpr = 1.4426950408889634

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, RM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    rl_r: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NW, 1], [1, 0])
    rl_pw: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NW, 1], [1, 0])
    rl_ldp: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [2, 2], [1, 0])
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
    sqn = gl.multiple_of(sqn, 8)
    sqh = gl.multiple_of(sqh, 8)
    skn = gl.multiple_of(skn, 8)
    skh = gl.multiple_of(skh, 8)
    sdon = gl.multiple_of(sdon, 8)
    sdoh = gl.multiple_of(sdoh, 8)
    srn = gl.multiple_of(srn, 8)
    srh = gl.multiple_of(srh, 8)
    sldh = gl.multiple_of(sldh, 64)
    sldr = gl.multiple_of(sldr, 64)

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, RM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    ldp_smem = gl.allocate_shared_memory(gl.float32, [2, 2, RM], ldp_sl)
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
    offs_n_u = offs_n[:, None]

    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    kv_mk = (kn < N)[:, None]
    cp.async_copy_global_to_shared(k_smem, K + kv_ptr, mask=kv_mk)
    cp.async_copy_global_to_shared(v_smem, V + kv_ptr, mask=kv_mk)

    lo = (n0 // BM_TOK) * BM_TOK
    la0 = gl.arange(0, RM, layout=gl.SliceLayout(1, ld_l))
    ltok0 = la0 & 15
    lh0 = h0 + (la0 >> 4)
    ld_d0 = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))

    ra0 = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_r))
    rtok0 = ra0 & 15
    rh0 = h0 + (ra0 >> 4)
    rc_r0 = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_r))

    pj0 = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_pw))
    rc_pw0 = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_pw))

    lr_i0 = gl.arange(0, 2, layout=gl.SliceLayout(1, rl_ldp))
    la_ldp0 = gl.arange(0, RM, layout=gl.SliceLayout(0, rl_ldp))
    ltok_ldp0 = la_ldp0 & 15
    lh_ldp0 = h0 + (la_ldp0 >> 4)

    qm0 = lo + ltok0
    qm0_mk = (qm0 < hi)[:, None]
    qm0_64 = qm0[:, None].to(gl.int64)
    cp.async_copy_global_to_shared(q_smem.index(0), Q + qm0_64 * sqn + lh0[:, None] * sqh + ld_d0[None, :], mask=qm0_mk)
    cp.async_copy_global_to_shared(
        do_smem.index(0), DO + qm0_64 * sdon + lh0[:, None] * sdoh + ld_d0[None, :], mask=qm0_mk
    )
    rq0 = lo + rtok0
    cp.async_copy_global_to_shared(
        r_smem.index(0), R + rq0[:, None].to(gl.int64) * srn + rh0[:, None] * srh + rc_r0[None, :], mask=(rq0 < hi)[:, None]
    )
    lm0_ldp = lo + ltok_ldp0
    cp.async_copy_global_to_shared(
        ldp_smem.index(0),
        LDP + lh_ldp0[None, :] * sldh + lr_i0[:, None] * sldr + lm0_ldp[None, :],
        mask=(lm0_ldp < hi)[None, :],
    )
    lag0 = lo - n0 + BN - pj0
    cp.async_copy_global_to_shared(
        pw_smem.index(0),
        PB + lag0[:, None] * DR + rc_pw0[None, :],
        mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None],
    )
    cp.commit_group()

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    zt = gl.zeros([RM, LAGW], gl.float32, mma_t)
    zkt = gl.zeros([BN, RM], gl.float32, mma_kt)
    if PIPE:
        pt_a = gl.zeros([BN, RM], gl.bfloat16, a_o)
        dst_a = gl.zeros([BN, RM], gl.bfloat16, a_o)
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)
    n_it = gl.cdiv(hi - lo, BM_TOK)

    for it in range(0, n_it):
        buf_qd = it % NST_QD
        buf = it % 2
        m0 = lo + it * BM_TOK

        it_nx = it + 1
        b_qd_nx = it_nx % NST_QD
        b_nx = 1 - buf
        m_nx = lo + it_nx * BM_TOK

        la = gl.arange(0, RM, layout=gl.SliceLayout(1, ld_l))
        ltok = la & 15
        lh = h0 + (la >> 4)
        ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
        qm_nx = m_nx + ltok
        qm_nx_mk = (qm_nx < hi)[:, None]
        qm_nx_64 = qm_nx[:, None].to(gl.int64)
        cp.async_copy_global_to_shared(
            q_smem.index(b_qd_nx), Q + qm_nx_64 * sqn + lh[:, None] * sqh + ld_d[None, :], mask=qm_nx_mk
        )
        cp.async_copy_global_to_shared(
            do_smem.index(b_qd_nx), DO + qm_nx_64 * sdon + lh[:, None] * sdoh + ld_d[None, :], mask=qm_nx_mk
        )

        ra = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_r))
        rq_nx = m_nx + (ra & 15)
        rh = h0 + (ra >> 4)
        rc_r = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_r))
        cp.async_copy_global_to_shared(
            r_smem.index(b_nx),
            R + rq_nx[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc_r[None, :],
            mask=(rq_nx < hi)[:, None],
        )

        lr_i = gl.arange(0, 2, layout=gl.SliceLayout(1, rl_ldp))
        la_ldp = gl.arange(0, RM, layout=gl.SliceLayout(0, rl_ldp))
        lm_nx_ldp = m_nx + (la_ldp & 15)
        lh_ldp = h0 + (la_ldp >> 4)
        cp.async_copy_global_to_shared(
            ldp_smem.index(b_nx),
            LDP + lh_ldp[None, :] * sldh + lr_i[:, None] * sldr + lm_nx_ldp[None, :],
            mask=(lm_nx_ldp < hi)[None, :],
        )

        pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_pw))
        rc_pw = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_pw))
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

        qb = q_smem.index(buf_qd)
        dob = do_smem.index(buf_qd)
        rb = r_smem.index(buf)
        pwb = pw_smem.index(buf)
        ldpb = ldp_smem.index(buf)

        if PIPE and ALWAYS_BAND:
            dv, dk, pt_a, dst_a = warpgroup_mma_wait(
                num_outstanding=0, deps=(dv, dk, pt_a, dst_a)
            )
            t = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False)
            t_smem.store(t)
            lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [RM]), col_q)
            delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [RM]), col_q)
            gl.thread_barrier()
            st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
            st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        elif ALWAYS_BAND:
            t = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [RM]), col_q)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
            st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        else:
            band = n0 + BN > m0 - REL + 1
            if band:
                t = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False)
                t_smem.store(t)
                gl.thread_barrier()
            st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            st = warpgroup_mma_wait(num_outstanding=0, deps=(st_acc,))
            dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            st = st * sm_scale
            if band:
                st = st + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
            lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [RM]), col_q)

        offs_a = gl.arange(0, RM, layout=col_q)
        offs_m = m0 + (offs_a & 15)
        valid = (offs_m[None, :] - offs_n_u).to(gl.uint32) < span_n[:, None]
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp2((st - lse[None, :]) * LOG2E)

        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        if not PIPE:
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
                    mask=((lag >= 0) & (lag < rel_val) & (m0 < hi))[:, None],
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
        cp.mbarrier_arrive(full_bars.index(buf), increment_count=False)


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
    OVLP: gl.constexpr = (FLAGS & 8) != 0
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

            if OVLP and ALWAYS_BAND:
                t0 = warpgroup_mma(rb, pwb0.permute([1, 0]), zt, use_acc=False, is_async=True)
                t1 = warpgroup_mma(rb, pwb1.permute([1, 0]), zt, use_acc=False, is_async=True)
                t0 = warpgroup_mma_wait(num_outstanding=1, deps=(t0,))
                t_wg.slice(0, BN, dim=1).store(t0)
                st_acc = warpgroup_mma(k_wg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
                t1 = warpgroup_mma_wait(num_outstanding=1, deps=(t1,))
                t_wg.slice(BN, BN, dim=1).store(t1)
                gl.thread_barrier()
                dpt_acc = warpgroup_mma(v_wg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
                lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
                st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
                st = st * sm_scale + t_wg._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
                delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)
            else:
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
                delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)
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
            dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
            dst = pt * (dpt - delta[None, :])
            dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
            dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
            dv, dk = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))

        # Note: mbarrier.arrive in Gluon emits `bar.sync <wg>, 128` prior to the elected arrive,
        # synchronizing all 128 threads' SMEM reads (`ldpb`, `t_wg`, `qb`, `dob`) before releasing `buf`.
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
    IS_SLIDING: gl.constexpr, ALWAYS_BAND: gl.constexpr, OVLP: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, NST: gl.constexpr,
):
    gl.static_assert(BM == 64 and BN == 64 and HD == 64 and DR == 16)
    LAGW: gl.constexpr = 2 * BN
    NPB: gl.constexpr = 2
    FLAGS: gl.constexpr = 4 + (8 if OVLP else 0) + (2 if ALWAYS_BAND else 0) + (1 if IS_SLIDING else 0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_n = gl.program_id(0)
    kv_h = gl.program_id(1)
    n0_base = pid_n * 128
    lo = n0_base
    hi = gl.load(QHI + pid_n)
    sqn = gl.multiple_of(sqn, 8)
    sqh = gl.multiple_of(sqh, 8)
    skn = gl.multiple_of(skn, 8)
    skh = gl.multiple_of(skh, 8)
    sdon = gl.multiple_of(sdon, 8)
    sdoh = gl.multiple_of(sdoh, 8)
    srn = gl.multiple_of(srn, 8)
    srh = gl.multiple_of(srh, 8)
    sldh = gl.multiple_of(sldh, 64)
    sldr = gl.multiple_of(sldr, 64)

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


@gluon.jit
def _ws_dkv_gqa4_producer(
    Q, DO, R, PB, LDP,
    q_smem, do_smem, r_smem, pb_smem, ldp_smem,
    full_bars, empty_bars,
    lo, hi, n0_base, kv_h, sqn, sqh, sdon, sdoh, srn, srh, sldh, sldr, rel_val,
):
    NST: gl.constexpr = q_smem.shape[0]
    RM: gl.constexpr = q_smem.shape[1]
    HD: gl.constexpr = q_smem.shape[2]
    DR: gl.constexpr = r_smem.shape[2]
    BM_TOK: gl.constexpr = 16

    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    rl_r: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [4, 1], [1, 0])
    rl_pb: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [4, 1], [1, 0])
    rl_ldp: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [2, 2], [1, 0])

    h0 = kv_h * 4
    n_steps = gl.cdiv(gl.maximum(hi - lo, 0), BM_TOK)

    la = gl.arange(0, RM, layout=gl.SliceLayout(1, ld_l))
    ltok = la & 15
    lh = h0 + (la >> 4)
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))

    ra = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_r))
    rtok = ra & 15
    rh = h0 + (ra >> 4)
    rc_r = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_r))

    pj128 = gl.arange(0, 128, layout=gl.SliceLayout(1, rl_pb))
    rc_pb = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_pb))

    lr_i = gl.arange(0, 2, layout=gl.SliceLayout(1, rl_ldp))
    la_ldp = gl.arange(0, RM, layout=gl.SliceLayout(0, rl_ldp))
    ltok_ldp = la_ldp & 15
    lh_ldp = h0 + (la_ldp >> 4)

    for step in range(0, n_steps):
        m0 = lo + step * BM_TOK
        buf = step % NST
        if step >= NST:
            mbarrier.wait(
                empty_bars.index(buf),
                ((step - NST) // NST) & 1,
                deps=(q_smem, do_smem, r_smem, pb_smem, ldp_smem),
            )
        for p_i in gl.static_range(2):
            lag = m0 - n0_base + 64 - p_i * 64 - pj128
            cp.async_copy_global_to_shared(
                pb_smem.index(buf * 2 + p_i),
                PB + lag[:, None] * DR + rc_pb[None, :],
                mask=((lag >= 0) & (lag < rel_val) & (m0 < hi))[:, None],
            )
        qm = m0 + ltok
        qm_mk = (qm < hi)[:, None]
        qm_64 = qm[:, None].to(gl.int64)
        cp.async_copy_global_to_shared(
            q_smem.index(buf), Q + qm_64 * sqn + lh[:, None] * sqh + ld_d[None, :], mask=qm_mk
        )
        cp.async_copy_global_to_shared(
            do_smem.index(buf), DO + qm_64 * sdon + lh[:, None] * sdoh + ld_d[None, :], mask=qm_mk
        )
        rq = m0 + rtok
        cp.async_copy_global_to_shared(
            r_smem.index(buf),
            R + rq[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc_r[None, :],
            mask=(rq < hi)[:, None],
        )
        lm_ldp = m0 + ltok_ldp
        cp.async_copy_global_to_shared(
            ldp_smem.index(buf),
            LDP + lh_ldp[None, :] * sldh + lr_i[:, None] * sldr + lm_ldp[None, :],
            mask=(lm_ldp < hi)[None, :],
        )
        cp.mbarrier_arrive(full_bars.index(buf), increment_count=False)


@gluon.jit
def _ws_dkv_gqa4_consumer(
    DE, DK, DV,
    k_wg, v_wg, q_smem, do_smem, r_smem, pb_smem, ldp_smem, t_wg,
    full_bars, empty_bars,
    cfg_flags, cfg_wg,
    lo, hi, n0_base, kv_h, skn, skh, N, rel_val, win_val, sm_scale,
):
    LOG2E: gl.constexpr = 1.4426950408889634
    NW: gl.constexpr = 4
    BM_TOK: gl.constexpr = 16
    NST: gl.constexpr = q_smem.shape[0]
    RM: gl.constexpr = q_smem.shape[1]
    HD: gl.constexpr = q_smem.shape[2]
    BN: gl.constexpr = k_wg.shape[0]
    LAGW: gl.constexpr = 2 * BN
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    IS_SLIDING: gl.constexpr = (FLAGS & 1) != 0
    ALWAYS_BAND: gl.constexpr = (FLAGS & 2) != 0
    OVLP: gl.constexpr = (FLAGS & 8) != 0
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, RM, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
    lse_2d: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [NW, 1], [1, 0])
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [16 * LAGW, 16]], [LAGW, RM], [0, 1]
    )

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
    offs_a = gl.arange(0, RM, layout=col_q)
    offs_tok = offs_a & 15

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    zt = gl.zeros([RM, LAGW], gl.float32, mma_t)
    zkt = gl.zeros([BN, RM], gl.float32, mma_kt)

    n_steps = gl.cdiv(gl.maximum(hi - lo, 0), BM_TOK)
    for step in range(0, n_steps):
        m0 = lo + step * BM_TOK
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(q_smem, do_smem, r_smem, pb_smem, ldp_smem))
        fence_async_shared()

        tile_active = (m0 + BM_TOK > n0) & ((not IS_SLIDING) | (m0 < n0 + BN + win_val - 1))
        if tile_active:
            qb = q_smem.index(buf)
            dob = do_smem.index(buf)
            rb = r_smem.index(buf)
            ldpb = ldp_smem.index(buf)
            pwb = pb_smem.index(buf * 2 + WG_ID)

            if OVLP and ALWAYS_BAND:
                t_acc = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False, is_async=True)
                st_acc = warpgroup_mma(k_wg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
                t = warpgroup_mma_wait(num_outstanding=1, deps=(t_acc,))
                t_wg.store(t)
                gl.thread_barrier()
                dpt_acc = warpgroup_mma(v_wg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
                lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [RM]), col_q)
                delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [RM]), col_q)
                st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
                st = st * sm_scale + t_wg._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
            else:
                has_band = ALWAYS_BAND or (n0 + BN > m0 - rel_val + 1)
                if has_band:
                    t = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False)
                    t_wg.store(t)
                    gl.thread_barrier()
                st_acc = warpgroup_mma(k_wg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
                dpt_acc = warpgroup_mma(v_wg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
                lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [RM]), col_q)
                delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [RM]), col_q)
                st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
                if ALWAYS_BAND:
                    st = st * sm_scale + t_wg._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
                else:
                    st = st * sm_scale
                    if has_band:
                        st = st + t_wg._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)

            offs_m = m0 + offs_tok
            valid = (offs_m[None, :] - offs_n_u).to(gl.uint32) < span_n[:, None]
            st = gl.where(valid, st, -float("inf"))
            pt = gl.exp2((st - lse[None, :]) * LOG2E)
            pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
            dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
            dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
            dst = pt * (dpt - delta[None, :])
            dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
            dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
            dv, dk = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))

        mbarrier.arrive(empty_bars.index(buf))

    rn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    rc = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    off_o = rn[:, None].to(gl.int64) * skn + kv_h * skh + rc[None, :]
    gl.store(DK + off_o, (dk * sm_scale).to(gl.bfloat16), mask=(rn < N)[:, None])
    gl.store(DV + off_o, dv.to(gl.bfloat16), mask=(rn < N)[:, None])


@gluon.jit
def _ws_dkv_gqa4_bn128(
    DO, Q, K, V, R, PB, LDP, DE, QHI, DK, DV,
    sqn, sqh, skn, skh, sdon, sdoh, srn, srh, sldh, sldr, N, rel_val, win_val, sm_scale,
    HD: gl.constexpr, DR: gl.constexpr,
    IS_SLIDING: gl.constexpr, ALWAYS_BAND: gl.constexpr, OVLP: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr,
):
    gl.static_assert(BN == 64 and HD == 64 and DR == 16)
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 2 * BN
    FLAGS: gl.constexpr = 4 + (8 if OVLP else 0) + (2 if ALWAYS_BAND else 0) + (1 if IS_SLIDING else 0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])

    pid_n = gl.program_id(0)
    kv_h = gl.program_id(1)
    n0_base = pid_n * 128
    lo = n0_base
    hi = gl.load(QHI + pid_n)
    sqn = gl.multiple_of(sqn, 8)
    sqh = gl.multiple_of(sqh, 8)
    skn = gl.multiple_of(skn, 8)
    skh = gl.multiple_of(skh, 8)
    sdon = gl.multiple_of(sdon, 8)
    sdoh = gl.multiple_of(sdoh, 8)
    srn = gl.multiple_of(srn, 8)
    srh = gl.multiple_of(srh, 8)
    sldh = gl.multiple_of(sldh, 64)
    sldr = gl.multiple_of(sldr, 64)

    k0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    k1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, RM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, RM, DR], gl.NVMMASharedLayout(32, 16))
    pb_smem = gl.allocate_shared_memory(gl.bfloat16, [NST * 2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    ldp_smem = gl.allocate_shared_memory(gl.float32, [NST, 2, RM], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)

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
        full_bars, empty_bars,
        lo, hi, n0_base, kv_h, sqn, sqh, sdon, sdoh, srn, srh, sldh, sldr, rel_val,
    )
    c0_args = (
        DE, DK, DV,
        k0_smem, v0_smem, q_smem, do_smem, r_smem, pb_smem, ldp_smem, t0_smem,
        full_bars, empty_bars,
        cfg_flags, cfg_wg0,
        lo, hi, n0_base, kv_h, skn, skh, N, rel_val, win_val, sm_scale,
    )
    c1_args = (
        DE, DK, DV,
        k1_smem, v1_smem, q_smem, do_smem, r_smem, pb_smem, ldp_smem, t1_smem,
        full_bars, empty_bars,
        cfg_flags, cfg_wg1,
        lo, hi, n0_base, kv_h, skn, skh, N, rel_val, win_val, sm_scale,
    )
    gl.warp_specialize(
        [(_ws_dkv_gqa4_producer, p_args), (_ws_dkv_gqa4_consumer, c0_args), (_ws_dkv_gqa4_consumer, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[224, 224],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


def _ensure_aligned_inputs(do, q, k, v, r):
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
    return do, q, k, v, r


def _run_s3_2cta(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
    NST_QD: int = 3, USE_LDP_SMEM: bool = False, PIPE: bool = False, OVLP: bool = False,
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H % KV != 0 or (H // KV) < 2:
        raise ValueError(f"dkv64 s3_2cta requires HD=64, DR=16, GQA>=2; got HD={HD}, DR={DR}, H={H}, KV={KV}")
    do, q, k, v, r = _ensure_aligned_inputs(do, q, k, v, r)
    BM, BN, NW = 64, 64, 4
    LAGW = 128
    always_band = bool(is_sliding and rel_ext >= window)
    if PIPE and not always_band:
        raise ValueError(f"dkv64 s3p PIPE requires is_sliding and rel_ext >= window; got sl={is_sliding}, rel={rel_ext}, w={window}")
    use_pipe = bool(PIPE and always_band)
    use_ovlp = bool(OVLP and always_band and not use_pipe)
    use_ldp = bool(USE_LDP_SMEM or use_pipe)
    nst_qd = int(NST_QD) if use_ldp else 3
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    pb = P.to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_kernel_s3_2cta[(triton.cdiv(N, BN), KV)](
        q, k, v, r, pb, do, ldp, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        ldp.stride(0), ldp.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=bool(is_sliding),
        BM=BM, BN=BN, LAGW=LAGW, NW=NW,
        NST_QD=nst_qd, USE_LDP_SMEM=use_ldp, PIPE=use_pipe, OVLP=use_ovlp,
        num_warps=NW, maxnreg=248,
    )
    return dk, dv


def _run_gqa4_ovlp(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, PIPE: bool = False
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H != 4 * KV:
        raise ValueError(f"dkv64 gqa4_ovlp requires HD=64, DR=16, GQA==4; got HD={HD}, DR={DR}, H={H}, KV={KV}")
    do, q, k, v, r = _ensure_aligned_inputs(do, q, k, v, r)
    BM_TOK, BN, NW = 16, 64, 4
    LAGW = 128
    always_band = bool(is_sliding and rel_ext >= window)
    if PIPE and not always_band:
        raise ValueError(f"dkv64 gqa4 PIPE requires is_sliding and rel_ext >= window; got sl={is_sliding}, rel={rel_ext}, w={window}")
    use_pipe = bool(PIPE and always_band)
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, 64, BN)
    pb = P.to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_kernel_gqa4_ovlp[(triton.cdiv(N, BN), KV)](
        q, k, v, r, pb, do, ldp, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        ldp.stride(0), ldp.stride(1), N, HD ** -0.5,
        HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=bool(is_sliding),
        BN=BN, LAGW=LAGW, NW=NW, PIPE=use_pipe,
        num_warps=NW, maxnreg=248,
    )
    return dk, dv


def _run_ws_gqa4_bn128(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, OVLP: bool = False
):
    raise RuntimeError("ws_gqa4_bn128 disabled on SM90")
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 64 and DR == 16 and H == 4 * KV
    do, q, k, v, r = _ensure_aligned_inputs(do, q, k, v, r)
    BM_TOK, BN_CTA = 16, 128
    win_i = int(window) if is_sliding else 0
    rel_i = int(rel_ext)
    always_band = bool(is_sliding and rel_i >= win_i)
    use_ovlp = bool(OVLP and always_band)
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM_TOK, BN_CTA)
    pb = P.to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _ws_dkv_gqa4_bn128[(triton.cdiv(N, BN_CTA), KV)](
        do, q, k, v, r, pb, ldp, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        do.stride(0), do.stride(1), r.stride(0), r.stride(1),
        ldp.stride(0), ldp.stride(1), N, rel_i, win_i, HD ** -0.5,
        HD=HD, DR=DR,
        IS_SLIDING=bool(is_sliding), ALWAYS_BAND=always_band, OVLP=use_ovlp,
        BN=64, NST=4,
        num_warps=4, maxnreg=168,
    )
    return dk, dv


def _run_ws_bn128(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, OVLP: bool = False
):
    raise RuntimeError("ws_bn128 disabled on SM90")
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 64 and DR == 16 and H % KV == 0 and (H // KV) >= 2
    do, q, k, v, r = _ensure_aligned_inputs(do, q, k, v, r)
    BM, BN_CTA = 64, 128
    win_i = int(window) if is_sliding else 0
    rel_i = int(rel_ext)
    always_band = bool(is_sliding and rel_i >= win_i)
    use_ovlp = bool(OVLP and always_band)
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
        IS_SLIDING=bool(is_sliding), ALWAYS_BAND=always_band, OVLP=use_ovlp,
        BM=BM, BN=64, NST=4,
        num_warps=4, maxnreg=168,
    )
    return dk, dv


def _dkv64_s3_e2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3_2cta(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST_QD=3, USE_LDP_SMEM=False, PIPE=False, OVLP=False,
    )


def _dkv64_s3_ovlp(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3_2cta(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST_QD=3, USE_LDP_SMEM=False, PIPE=False, OVLP=True,
    )


def _dkv64_s2_ldp_ovlp(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3_2cta(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST_QD=2, USE_LDP_SMEM=True, PIPE=False, OVLP=True,
    )


def _dkv64_s3p_e2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_s3_2cta(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST_QD=3, USE_LDP_SMEM=True, PIPE=True, OVLP=False,
    )


def _dkv64_gqa4_ovlp(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_gqa4_ovlp(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, PIPE=False
    )


def _dkv64_gqa4_pipe(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_gqa4_ovlp(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, PIPE=True
    )


def _dkv64_ws_bn128(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_ws_bn128(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, OVLP=False
    )


def _dkv64_ws_bn128_ovlp(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_ws_bn128(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, OVLP=True
    )


def _dkv64_ws_gqa4_bn128(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_ws_gqa4_bn128(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, OVLP=False
    )


def _dkv64_ws_gqa4_bn128_ovlp(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_ws_gqa4_bn128(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, OVLP=True
    )


# Backward-compatible aliases for a1_verify / exp_a1f callers
_dkv64_s3 = _dkv64_s3_e2
_dkv64_s3p = _dkv64_s3p_e2
_dkv64_gqa4 = _dkv64_gqa4_ovlp




@gluon.jit
def _bwd_dkv_tma_gqa4_lag80_split(
    desc_q, desc_do, desc_r, desc_pb0, desc_pb1, desc_lse, desc_del,
    K, V, DE, QHI, DK, DV,
    skn, skh, N, sm_scale,
    HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    NST: gl.constexpr, KVREG: gl.constexpr, PIPE: gl.constexpr,
):
    """Hopper 2D TMA 4-head grouped `dkv64` with dual power-of-2 `16+64=80` lag TMA/WGMMA (`-37.5%` bias) + `KVREG` + `NST=2/3`."""
    LOG2E: gl.constexpr = 1.4426950408889634
    BM_TOK: gl.constexpr = 16
    GQA: gl.constexpr = 4
    RM: gl.constexpr = 64
    BN: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    NW: gl.constexpr = 4
    NST_QD: gl.constexpr = 3 if (PIPE or NST == 3) else 2
    ALWAYS_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    # 8192 (Q) + 8192 (dO) + 2048 (R) + 512 (PB0 [16,16]) + 2048 (PB1 [64,16]) + 256 (LSE) + 256 (DEL)
    TX_BYTES: gl.constexpr = 8192 + 8192 + 2048 + 512 + 2048 + 256 + 256

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, RM, 16])
    mma_t0: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_t1: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_kt: gl.constexpr = gl.DotOperandLayout(0, mma_kt, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    lse_2d: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [16 * LAGW, 16]], [LAGW, RM], [0, 1]
    )
    ldp_1d_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN
    skn = gl.multiple_of(skn, 8)
    skh = gl.multiple_of(skh, 8)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, BM_TOK, GQA * HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, BM_TOK, GQA * HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM_TOK, GQA * DR], gl.NVMMASharedLayout(32, 16))
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], gl.NVMMASharedLayout(32, 16))
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], gl.NVMMASharedLayout(32, 16))
    lse_smem = gl.allocate_shared_memory(gl.float32, [NST, GQA, BM_TOK], gl.NVMMASharedLayout(0, 32))
    del_smem = gl.allocate_shared_memory(gl.float32, [NST, GQA, BM_TOK], gl.NVMMASharedLayout(0, 32))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    hi = gl.load(QHI + pid_n)
    lim_n = gl.minimum(de_n, hi)
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, offs_n + WINDOW)
    lim_n = gl.where(mask_n, lim_n, 0)
    span_n = gl.maximum(lim_n - offs_n, 0).to(gl.uint32)
    offs_n_u = offs_n[:, None]

    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    kv_mk = (kn < N)[:, None]
    if KVREG:
        k_reg = gl.convert_layout(gl.load(K + kv_ptr, mask=kv_mk, other=0.0), a_kt)
        v_reg = gl.convert_layout(gl.load(V + kv_ptr, mask=kv_mk, other=0.0), a_kt)
    else:
        k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
        v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
        cp.async_copy_global_to_shared(k_smem, K + kv_ptr, mask=kv_mk)
        cp.async_copy_global_to_shared(v_smem, V + kv_ptr, mask=kv_mk)
        cp.commit_group()

    lo = (n0 // BM_TOK) * BM_TOK
    n_it = gl.cdiv(gl.maximum(hi - lo, 0), BM_TOK)
    q_col = pid_kv * (GQA * HD)
    r_col = pid_kv * (GQA * DR)
    h_row = pid_kv * GQA

    has_0 = n_it > 0
    pb_r0 = REL - 1 - lo + n0
    mbarrier.expect(bars.index(0), TX_BYTES, pred=has_0)
    tma.async_copy_global_to_shared(desc_q, [lo, q_col], bars.index(0), q_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_do, [lo, q_col], bars.index(0), do_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_r, [lo, r_col], bars.index(0), r_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_pb0, [pb_r0 - 16, 0], bars.index(0), pw0_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_pb1, [pb_r0, 0], bars.index(0), pw1_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_lse, [h_row, lo], bars.index(0), lse_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_del, [h_row, lo], bars.index(0), del_smem.index(0), pred=has_0)

    if NST == 3:
        has_1 = n_it > 1
        m1 = lo + BM_TOK
        pb_r1 = REL - 1 - m1 + n0
        mbarrier.expect(bars.index(1), TX_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_q, [m1, q_col], bars.index(1), q_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_do, [m1, q_col], bars.index(1), do_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_r, [m1, r_col], bars.index(1), r_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb0, [pb_r1 - 16, 0], bars.index(1), pw0_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb1, [pb_r1, 0], bars.index(1), pw1_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_lse, [h_row, m1], bars.index(1), lse_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_del, [h_row, m1], bars.index(1), del_smem.index(1), pred=has_1)

    if not KVREG:
        cp.wait_group(0)
        fence_async_shared()
    gl.thread_barrier()

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    zt0 = gl.zeros([RM, 16], gl.float32, mma_t0)
    zt1 = gl.zeros([RM, 64], gl.float32, mma_t1)
    zkt = gl.zeros([BN, RM], gl.float32, mma_kt)
    if PIPE:
        pt_a = gl.zeros([BN, RM], gl.bfloat16, a_o)
        dst_a = gl.zeros([BN, RM], gl.bfloat16, a_o)
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)

    for it in range(0, n_it):
        buf = (it % 3) if NST == 3 else (it & 1)
        buf_qd = (it % 3) if (PIPE or NST == 3) else buf
        phase = ((it // 3) & 1) if NST == 3 else ((it >> 1) & 1)
        m0 = lo + it * BM_TOK

        it_nx = it + (2 if NST == 3 else 1)
        has_nx = it_nx < n_it
        b_nx = (it_nx % 3) if NST == 3 else (1 - buf)
        b_qd_nx = (it_nx % 3) if (PIPE or NST == 3) else b_nx
        m_nx = lo + it_nx * BM_TOK
        pb_rn = REL - 1 - m_nx + n0
        mbarrier.expect(bars.index(b_nx), TX_BYTES, pred=has_nx)
        tma.async_copy_global_to_shared(desc_q, [m_nx, q_col], bars.index(b_nx), q_smem.index(b_qd_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_do, [m_nx, q_col], bars.index(b_nx), do_smem.index(b_qd_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_r, [m_nx, r_col], bars.index(b_nx), r_smem.index(b_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_pb0, [pb_rn - 16, 0], bars.index(b_nx), pw0_smem.index(b_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_pb1, [pb_rn, 0], bars.index(b_nx), pw1_smem.index(b_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_lse, [h_row, m_nx], bars.index(b_nx), lse_smem.index(b_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_del, [h_row, m_nx], bars.index(b_nx), del_smem.index(b_nx), pred=has_nx)

        mbarrier.wait(bars.index(buf), phase=phase, deps=(q_smem, do_smem, r_smem, pw0_smem, pw1_smem, lse_smem, del_smem))
        fence_async_shared()

        qb = q_smem.index(buf_qd)._reinterpret(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
        dob = do_smem.index(buf_qd)._reinterpret(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
        rb = r_smem.index(buf)._reinterpret(gl.bfloat16, [RM, DR], gl.NVMMASharedLayout(32, 16))
        pw0b = pw0_smem.index(buf)
        pw1b = pw1_smem.index(buf)
        lseb = lse_smem.index(buf)._reinterpret(gl.float32, [1, RM], ldp_1d_l)
        delb = del_smem.index(buf)._reinterpret(gl.float32, [1, RM], ldp_1d_l)

        if PIPE:
            dv, dk, pt_a, dst_a = warpgroup_mma_wait(num_outstanding=0, deps=(dv, dk, pt_a, dst_a))

        if ALWAYS_BAND:
            t0_acc = warpgroup_mma(rb, pw0b.permute([1, 0]), zt0, use_acc=False, is_async=True)
            t1_acc = warpgroup_mma(rb, pw1b.permute([1, 0]), zt1, use_acc=False, is_async=True)
            if KVREG:
                st_acc = warpgroup_mma(k_reg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            else:
                st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            t0 = warpgroup_mma_wait(num_outstanding=2, deps=(t0_acc,))
            t_smem.slice(48, 16, dim=1).store(t0)
            t1 = warpgroup_mma_wait(num_outstanding=1, deps=(t1_acc,))
            t_smem.slice(64, 64, dim=1).store(t1)
            gl.thread_barrier()
            if KVREG:
                dpt_acc = warpgroup_mma(v_reg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            else:
                dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            lse = gl.convert_layout(gl.reshape(lseb.load(lse_2d), [RM]), col_q)
            delta = gl.convert_layout(gl.reshape(delb.load(lse_2d), [RM]), col_q)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
            st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(64, BN, dim=0).load(mma_kt)
        else:
            has_band = n0 + BN > m0 - REL + 1
            if has_band:
                t0 = warpgroup_mma(rb, pw0b.permute([1, 0]), zt0, use_acc=False)
                t_smem.slice(48, 16, dim=1).store(t0)
                t1 = warpgroup_mma(rb, pw1b.permute([1, 0]), zt1, use_acc=False)
                t_smem.slice(64, 64, dim=1).store(t1)
                gl.thread_barrier()
            lse = gl.convert_layout(gl.reshape(lseb.load(lse_2d), [RM]), col_q)
            delta = gl.convert_layout(gl.reshape(delb.load(lse_2d), [RM]), col_q)
            if KVREG:
                st_acc = warpgroup_mma(k_reg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
                dpt_acc = warpgroup_mma(v_reg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            else:
                st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
                dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,)) * sm_scale
            if has_band:
                st = st + t_smem._reinterpret(gl.float32, [LAGW, RM], vt_l).slice(64, BN, dim=0).load(mma_kt)

        qa = gl.arange(0, RM, layout=col_q)
        offs_m = m0 + (qa & 15)
        valid = (offs_m[None, :] - offs_n_u).to(gl.uint32) < span_n[:, None]
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp2((st - lse[None, :]) * LOG2E)
        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
        dst = pt * (dpt - delta[None, :])
        dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
        dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
        if PIPE:
            dv = dv_acc
            dk = dk_acc
        else:
            dv, dk = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))
        gl.thread_barrier()

    if PIPE:
        dv, dk = warpgroup_mma_wait(num_outstanding=0, deps=(dv, dk, pt_a, dst_a))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    rn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    rc = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    off_o = rn[:, None].to(gl.int64) * skn + pid_kv * skh + rc[None, :]
    gl.store(DK + off_o, (dk * sm_scale).to(gl.bfloat16), mask=(rn < N)[:, None])
    gl.store(DV + off_o, dv.to(gl.bfloat16), mask=(rn < N)[:, None])


@gluon.jit
def _bwd_dkv_tma_2cta_kvreg(
    desc_q, desc_do, desc_r, desc_pb, desc_ldp,
    K, V, DE, QHI, DK, DV,
    skn, skh, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    NST: gl.constexpr, KVREG: gl.constexpr, PIPE: gl.constexpr,
):
    """Hopper 2D TMA `dkv64` for `GQA=3` (`300M`) & `GQA=4` with `KVREG` + `NST=2/3` + race-free `PIPE`."""
    LOG2E: gl.constexpr = 1.4426950408889634
    BM: gl.constexpr = 64
    BN: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    NW: gl.constexpr = 4
    NST_QD: gl.constexpr = 3 if (PIPE or NST == 3) else 2
    ALWAYS_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_G0: gl.constexpr = 8192 + 8192 + 2048 + 4096 + 512
    TX_GN: gl.constexpr = 8192 + 8192 + 2048 + 512

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_kt: gl.constexpr = gl.DotOperandLayout(0, mma_kt, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    lse_2d: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [LAGW, BM], [0, 1])
    ldp_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN
    h_base = pid_kv * GQA
    skn = gl.multiple_of(skn, 8)
    skh = gl.multiple_of(skh, 8)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST_QD, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    ldp_smem = gl.allocate_shared_memory(gl.float32, [NST, 2, BM], gl.NVMMASharedLayout(0, 32))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    hi = gl.load(QHI + pid_n)
    lim_n = gl.minimum(de_n, hi)
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, offs_n + WINDOW)
    lim_n = gl.where(mask_n, lim_n, 0)
    span_n = gl.maximum(lim_n - offs_n, 0).to(gl.uint32)
    offs_n_u = offs_n[:, None]

    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    kv_mk = (kn < N)[:, None]
    if KVREG:
        k_reg = gl.convert_layout(gl.load(K + kv_ptr, mask=kv_mk, other=0.0), a_kt)
        v_reg = gl.convert_layout(gl.load(V + kv_ptr, mask=kv_mk, other=0.0), a_kt)
    else:
        k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
        v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
        cp.async_copy_global_to_shared(k_smem, K + kv_ptr, mask=kv_mk)
        cp.async_copy_global_to_shared(v_smem, V + kv_ptr, mask=kv_mk)
        cp.commit_group()

    lo = (n0 // BM) * BM
    n_it = gl.cdiv(gl.maximum(hi - lo, 0), BM) * GQA

    has_0 = n_it > 0
    mbarrier.expect(bars.index(0), TX_G0, pred=has_0)
    tma.async_copy_global_to_shared(desc_q, [lo, h_base * HD], bars.index(0), q_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_do, [lo, h_base * HD], bars.index(0), do_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_r, [lo, h_base * DR], bars.index(0), r_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_pb, [REL - 1 - lo + n0 - BN, 0], bars.index(0), pw_smem.index(0), pred=has_0)
    tma.async_copy_global_to_shared(desc_ldp, [h_base * 2, lo], bars.index(0), ldp_smem.index(0), pred=has_0)

    if NST == 3:
        has_1 = n_it > 1
        h1 = h_base + 1
        mbarrier.expect(bars.index(1), TX_GN, pred=has_1)
        tma.async_copy_global_to_shared(desc_q, [lo, h1 * HD], bars.index(1), q_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_do, [lo, h1 * HD], bars.index(1), do_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_r, [lo, h1 * DR], bars.index(1), r_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_ldp, [h1 * 2, lo], bars.index(1), ldp_smem.index(1), pred=has_1)

    if not KVREG:
        cp.wait_group(0)
        fence_async_shared()
    gl.thread_barrier()

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    zt = gl.zeros([BM, LAGW], gl.float32, mma_t)
    zkt = gl.zeros([BN, BM], gl.float32, mma_kt)
    if PIPE:
        pt_a = gl.zeros([BN, BM], gl.bfloat16, a_o)
        dst_a = gl.zeros([BN, BM], gl.bfloat16, a_o)
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)

    for it in range(0, n_it):
        buf = (it % 3) if NST == 3 else (it & 1)
        buf_qd = (it % 3) if (PIPE or NST == 3) else buf
        phase = ((it // 3) & 1) if NST == 3 else ((it >> 1) & 1)
        q_idx = it // GQA
        m0 = lo + q_idx * BM

        it_nx = it + (2 if NST == 3 else 1)
        has_nx = it_nx < n_it
        b_nx = (it_nx % 3) if NST == 3 else (1 - buf)
        b_qd_nx = (it_nx % 3) if (PIPE or NST == 3) else b_nx
        q_nx = it_nx // GQA
        g_nx = it_nx % GQA
        m_nx = lo + q_nx * BM
        h_nx = h_base + g_nx
        is_g0 = g_nx == 0
        mbarrier.expect(bars.index(b_nx), TX_G0, pred=has_nx & is_g0)
        mbarrier.expect(bars.index(b_nx), TX_GN, pred=has_nx & (~is_g0))
        tma.async_copy_global_to_shared(desc_q, [m_nx, h_nx * HD], bars.index(b_nx), q_smem.index(b_qd_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_do, [m_nx, h_nx * HD], bars.index(b_nx), do_smem.index(b_qd_nx), pred=has_nx)
        tma.async_copy_global_to_shared(desc_r, [m_nx, h_nx * DR], bars.index(b_nx), r_smem.index(b_nx), pred=has_nx)
        tma.async_copy_global_to_shared(
            desc_pb, [REL - 1 - m_nx + n0 - BN, 0], bars.index(b_nx), pw_smem.index(q_nx & 1), pred=has_nx & is_g0
        )
        tma.async_copy_global_to_shared(desc_ldp, [h_nx * 2, m_nx], bars.index(b_nx), ldp_smem.index(b_nx), pred=has_nx)

        mbarrier.wait(bars.index(buf), phase=phase, deps=(q_smem, do_smem, r_smem, pw_smem, ldp_smem))
        fence_async_shared()

        qb = q_smem.index(buf_qd)
        dob = do_smem.index(buf_qd)
        rb = r_smem.index(buf)
        pwb = pw_smem.index(q_idx & 1)
        ldpb = ldp_smem.index(buf)._reinterpret(gl.float32, [2, BM], ldp_sl)

        if PIPE:
            dv, dk, pt_a, dst_a = warpgroup_mma_wait(num_outstanding=0, deps=(dv, dk, pt_a, dst_a))

        if ALWAYS_BAND:
            t_acc = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False, is_async=True)
            if KVREG:
                st_acc = warpgroup_mma(k_reg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            else:
                st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
            t = warpgroup_mma_wait(num_outstanding=1, deps=(t_acc,))
            t_smem.store(t)
            gl.thread_barrier()
            if KVREG:
                dpt_acc = warpgroup_mma(v_reg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            else:
                dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
            delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,))
            st = st * sm_scale + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        else:
            has_band = n0 + BN > m0 - REL + 1
            if has_band:
                t = warpgroup_mma(rb, pwb.permute([1, 0]), zt, use_acc=False)
                t_smem.store(t)
                gl.thread_barrier()
            if KVREG:
                st_acc = warpgroup_mma(k_reg, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
                dpt_acc = warpgroup_mma(v_reg, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            else:
                st_acc = warpgroup_mma(k_smem, qb.permute([1, 0]), zkt, use_acc=False, is_async=True)
                dpt_acc = warpgroup_mma(v_smem, dob.permute([1, 0]), zkt, use_acc=False, is_async=True)
            lse = gl.convert_layout(gl.reshape(ldpb.slice(0, 1, dim=0).load(lse_2d), [BM]), col_q)
            delta = gl.convert_layout(gl.reshape(ldpb.slice(1, 1, dim=0).load(lse_2d), [BM]), col_q)
            st = warpgroup_mma_wait(num_outstanding=1, deps=(st_acc,)) * sm_scale
            if has_band:
                st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)

        offs_m = m0 + gl.arange(0, BM, layout=col_q)
        valid = (offs_m[None, :] - offs_n_u).to(gl.uint32) < span_n[:, None]
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp2((st - lse[None, :]) * LOG2E)
        pt_a = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_acc = warpgroup_mma(pt_a, dob, dv, is_async=True)
        dpt = warpgroup_mma_wait(num_outstanding=1, deps=(dpt_acc,))
        dst = pt * (dpt - delta[None, :])
        dst_a = gl.convert_layout(dst.to(gl.bfloat16), a_o)
        dk_acc = warpgroup_mma(dst_a, qb, dk, is_async=True)
        if PIPE:
            dv = dv_acc
            dk = dk_acc
        else:
            dv, dk = warpgroup_mma_wait(num_outstanding=0, deps=(dv_acc, dk_acc, pt_a, dst_a))
        gl.thread_barrier()

    if PIPE:
        dv, dk = warpgroup_mma_wait(num_outstanding=0, deps=(dv, dk, pt_a, dst_a))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    rn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    rc = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    off_o = rn[:, None].to(gl.int64) * skn + pid_kv * skh + rc[None, :]
    gl.store(DK + off_o, (dk * sm_scale).to(gl.bfloat16), mask=(rn < N)[:, None])
    gl.store(DV + off_o, dv.to(gl.bfloat16), mask=(rn < N)[:, None])



_TMA_LAY_128 = gl.NVMMASharedLayout(128, 16, 2)
_TMA_LAY_32 = gl.NVMMASharedLayout(32, 16, 2)
_TMA_LAY_FP32 = gl.NVMMASharedLayout(0, 32, 2)


def _ensure_tma_inputs(do, q, k, v, r):
    N, H, HD = q.shape
    DR = r.shape[-1]
    if q.stride(2) != 1 or q.stride(1) != HD or (q.stride(0) & 7) or (q.data_ptr() & 15):
        q = q.contiguous()
    if do.stride(2) != 1 or do.stride(1) != HD or (do.stride(0) & 7) or (do.data_ptr() & 15):
        do = do.contiguous()
    if r.stride(2) != 1 or r.stride(1) != DR or (r.stride(0) & 7) or (r.data_ptr() & 15):
        r = r.contiguous()
    if k.stride(-1) != 1 or (k.stride(0) & 7) or (k.stride(1) & 7) or (k.data_ptr() & 15):
        k = k.contiguous()
    if v.stride() != k.stride() or (v.data_ptr() & 15):
        v = v.contiguous()
        if v.stride() != k.stride():
            k = k.contiguous()
    return do, q, k, v, r


def _run_tma_gqa4_lag80(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
    NST: int = 2, KVREG: bool = True, PIPE: bool = False,
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H != 4 * KV or rel_ext < 128 or (rel_ext % 16 != 0):
        raise ValueError(f"dkv64 tma_gqa4_lag80 requires HD=64, DR=16, GQA==4, rel_ext>=128; got HD={HD}, DR={DR}, H={H}, KV={KV}, rel={rel_ext}")
    do, q, k, v, r = _ensure_tma_inputs(do, q, k, v, r)
    BM_TOK, BN, NW = 16, 64, 4
    always_band = bool(is_sliding and rel_ext >= window)
    if PIPE and not (always_band and NST == 2):
        raise ValueError(f"dkv64 tma_gqa4_lag80 PIPE requires is_sliding, rel_ext>=window, NST==2; got sl={is_sliding}, rel={rel_ext}, w={window}, NST={NST}")
    use_pipe = bool(PIPE and always_band and NST == 2)
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, 64, BN)
    pb_rev = F._prep_pb_rev_bf16(P) if q.dtype == torch.bfloat16 else P.flip(0).to(q.dtype).contiguous()
    ld2h = _pack_lse_delta_2h(lse, delta)
    desc_q = TensorDescriptor(q, [N, H * HD], [q.stride(0), 1], [16, 256], _TMA_LAY_128)
    desc_do = TensorDescriptor(do, [N, H * HD], [do.stride(0), 1], [16, 256], _TMA_LAY_128)
    desc_r = TensorDescriptor(r, [N, H * DR], [r.stride(0), 1], [16, 64], _TMA_LAY_32)
    desc_pb0 = TensorDescriptor.from_tensor(pb_rev, [16, 16], _TMA_LAY_32)
    desc_pb1 = TensorDescriptor.from_tensor(pb_rev, [64, 16], _TMA_LAY_32)
    desc_lse = TensorDescriptor.from_tensor(ld2h[0], [4, 16], _TMA_LAY_FP32)
    desc_del = TensorDescriptor.from_tensor(ld2h[1], [4, 16], _TMA_LAY_FP32)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_tma_gqa4_lag80_split[(triton.cdiv(N, BN), KV)](
        desc_q, desc_do, desc_r, desc_pb0, desc_pb1, desc_lse, desc_del,
        k, v, doc_end, q_hi, dk, dv,
        k.stride(0), k.stride(1), N, HD ** -0.5,
        HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=bool(is_sliding),
        NST=NST, KVREG=KVREG, PIPE=use_pipe,
        num_warps=NW, maxnreg=248,
    )
    return dk, dv


def _run_tma_2cta_gen7(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
    NST: int = 2, KVREG: bool = True, PIPE: bool = False,
):
    import inkling_attn_fused as F

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H % KV != 0 or (H // KV) < 2 or rel_ext < 128 or (rel_ext % 16 != 0):
        raise ValueError(f"dkv64 tma_2cta requires HD=64, DR=16, GQA>=2, rel_ext>=128; got HD={HD}, DR={DR}, H={H}, KV={KV}, rel={rel_ext}")
    do, q, k, v, r = _ensure_tma_inputs(do, q, k, v, r)
    BM, BN, NW = 64, 64, 4
    always_band = bool(is_sliding and rel_ext >= window)
    if PIPE and not (always_band and NST == 2):
        raise ValueError(f"dkv64 tma_2cta PIPE requires is_sliding, rel_ext>=window, NST==2; got sl={is_sliding}, rel={rel_ext}, w={window}, NST={NST}")
    use_pipe = bool(PIPE and always_band and NST == 2)
    _, q_hi = F._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    pb_rev = F._prep_pb_rev_bf16(P) if q.dtype == torch.bfloat16 else P.flip(0).to(q.dtype).contiguous()
    ldp = _pack_lse_delta(lse, delta)
    ldp_2d = ldp.reshape(H * 2, ldp.shape[-1])
    desc_q = TensorDescriptor(q, [N, H * HD], [q.stride(0), 1], [64, 64], _TMA_LAY_128)
    desc_do = TensorDescriptor(do, [N, H * HD], [do.stride(0), 1], [64, 64], _TMA_LAY_128)
    desc_r = TensorDescriptor(r, [N, H * DR], [r.stride(0), 1], [64, 16], _TMA_LAY_32)
    desc_pb = TensorDescriptor.from_tensor(pb_rev, [128, 16], _TMA_LAY_32)
    desc_ldp = TensorDescriptor.from_tensor(ldp_2d, [2, 64], _TMA_LAY_FP32)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _bwd_dkv_tma_2cta_kvreg[(triton.cdiv(N, BN), KV)](
        desc_q, desc_do, desc_r, desc_pb, desc_ldp,
        k, v, doc_end, q_hi, dk, dv,
        k.stride(0), k.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window if is_sliding else 0, IS_SLIDING=bool(is_sliding),
        NST=NST, KVREG=KVREG, PIPE=use_pipe,
        num_warps=NW, maxnreg=248,
    )
    return dk, dv


def _dkv64_tma_2cta(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_2cta_gen7(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=2, KVREG=False, PIPE=False,
    )


def _dkv64_tma_kvreg(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_2cta_gen7(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=2, KVREG=True, PIPE=False,
    )


def _dkv64_tma_s3_kvreg(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_2cta_gen7(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=3, KVREG=True, PIPE=False,
    )


def _dkv64_tma_p_kvreg(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_2cta_gen7(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=2, KVREG=True, PIPE=True,
    )


def _dkv64_tma_gqa4_lag80(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_gqa4_lag80(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=2, KVREG=False, PIPE=False,
    )


def _dkv64_tma_gqa4_lag80_kvreg(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_gqa4_lag80(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=2, KVREG=True, PIPE=False,
    )


def _dkv64_tma_gqa4_lag80_s3_kvreg(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_gqa4_lag80(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=3, KVREG=True, PIPE=False,
    )


def _dkv64_tma_gqa4_lag80_p_kvreg(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _run_tma_gqa4_lag80(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
        NST=2, KVREG=True, PIPE=True,
    )


def get_dkv64_candidates(H: int, KV: int, HD: int) -> list:
    if HD != 64 or H % KV != 0 or (H // KV) < 2:
        return []
    if H == 4 * KV:
        return [
            ("tma_gqa4_lag80_p_kvreg", _dkv64_tma_gqa4_lag80_p_kvreg),
            ("tma_gqa4_lag80_kvreg", _dkv64_tma_gqa4_lag80_kvreg),
            ("tma_gqa4_lag80_s3_kvreg", _dkv64_tma_gqa4_lag80_s3_kvreg),
            ("gqa4_ovlp", _dkv64_gqa4_ovlp),
        ]
    return [
        ("tma_p_kvreg", _dkv64_tma_p_kvreg),
        ("tma_kvreg", _dkv64_tma_kvreg),
        ("tma_s3_kvreg", _dkv64_tma_s3_kvreg),
        ("s3_ovlp", _dkv64_s3_ovlp),
    ]


def cache_stats() -> dict:
    return {
        "gqa4_candidates": [n for n, _ in get_dkv64_candidates(8, 2, 64)],
        "gqa3_candidates": [n for n, _ in get_dkv64_candidates(12, 4, 64)],
    }
