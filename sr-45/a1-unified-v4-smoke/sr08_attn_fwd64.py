"""sr-08 [KERNEL][A1] Part C (v13): Hopper (sm_90a) Gluon Zero-Spill Persistent Serpentine WS Full-SS + 2D-Grid WS P128 NST=6 + 2-CTA BM=32 P128 + 3-CTA BM=16 lag80 Packed-GQA 2D-TMA forward kernels for HD == 64.

Exact same math and precision as `_band_fwd_gl2` / `_band_fwd_v3`:
- Same `BM = 64, BN = 64, LAGW = 128` tile geometry and online-softmax accumulation order as `_fwd_kernel_gl2`.
- Shares `K`, `V`, and `PB` (`rel_proj` lag window) across query heads in the same GQA group (`-75.0%` KV/PB HBM &
  async traffic at `130M`/`520M` `GQA=4`; `-66.7%` to `-82%` at `300M` `GQA=3`).
- Hopper architectural upgrades:
  1. `USE_EXP2`: replaces `gl.exp(qk - m_ij[:, None])` with `gl.exp2((qk - m_ij[:, None]) * LOG2E)` (`ex2.approx.ftz.f32`).
  2. Zero-copy 3D Hopper TMA (`cp.async.bulk.tensor.3d...mbarrier::complete_tx::bytes` + `CU_TENSOR_MAP_L2_PROMOTION_L2_128B`)
     directly on natural `[N, KV, 64]` `K` and `V` (`block_shape=[64, 1, 64]`), zero SASS register spills (`STL=0, LDL=0`):
     - `_ws_fwd_gqa4_tma_xpipe` (`12` warps, `NST=5`, `206.36 KiB` SMEM, `STL=0, LDL=0`) for `130M` & `520M` (`GQA=4`),
     - `_ws_fwd_gqa3_3wg_tma_xpipe` (`16` warps = `1` TMA producer + `3` 1-head `xpipe` consumers, `NST=4`, `209.37 KiB`, `STL=0, LDL=0`) for `300M` (`GQA=3`),
     - `_ws_fwd_gqa3_pair_tma_s192` (`12` warps, `2` M-tiles x `3` Q heads = `6x` KV reuse, `NST=4`, `222.34 KiB`) for `300M` (`GQA=3`),
     - `_fwd_2cta_hp2_tma_xpipe` (`2 CTAs/SM`, `NW=4`, `NST=2`, `93.14 KiB <= 113.00 KiB`, `STL=0, LDL=0`) for even `GQA`.
- Supports `need_lse=False` (`WRITE_LSE=False`) under `torch.inference_mode()` when `far is None`.
"""
import os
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
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from sr72_attn_gl import acc_unpaired


@gluon.jit
def _load_2d_smem(PTR, dst, m0, h_idx, sn, sh, N, R_ROWS: gl.constexpr, C_COLS: gl.constexpr, NW: gl.constexpr):
    ly: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // C_COLS, C_COLS // 8], [NW, 1], [1, 0])
    rm = m0 + gl.arange(0, R_ROWS, layout=gl.SliceLayout(1, ly))
    rc = gl.arange(0, C_COLS, layout=gl.SliceLayout(0, ly))
    cp.async_copy_global_to_shared(
        dst, PTR + (rm[:, None] * sn + h_idx * sh + rc[None, :]), mask=(rm < N)[:, None]
    )


@gluon.jit
def _compute_qk_rm(
    q_desc, r_desc, kb, pwb, t_smem, lo_m, hi_m, n0, sm_scale, has_bias, need_mask,
    RM: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr,
    USE_FMA: gl.constexpr,
):
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = (
        gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
        if RM == BM
        else gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0])
    )
    if has_bias:
        if RM == 16 * NW:
            t = warpgroup_mma(r_desc, pwb.permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
        else:
            t0 = warpgroup_mma(
                r_desc, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False
            )
            t_smem.slice(0, BN, dim=1).store(t0)
            t1 = warpgroup_mma(
                r_desc, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False
            )
            t_smem.slice(BN, BN, dim=1).store(t1)
        gl.thread_barrier()
        qk_tok = warpgroup_mma(
            q_desc, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        bias = gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
        if USE_FMA:
            qk = gl.fma(qk, sm_scale, bias)
        else:
            qk = qk * sm_scale + bias
    else:
        qk = warpgroup_mma(q_desc, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
    if need_mask:
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        valid = (offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
    return qk


@gluon.jit
def _softmax_prep(qk, acc, m_i, l_i, HD: gl.constexpr, NW: gl.constexpr, USE_EXP2: gl.constexpr):
    LOG2E: gl.constexpr = 1.4426950408889634
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
    if USE_EXP2:
        alpha = gl.exp2((m_i - m_ij) * LOG2E)
        p = gl.exp2((qk - m_ij[:, None]) * LOG2E)
    else:
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
    l_i = l_i * alpha + gl.sum(p, 1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
    return p_bf16, acc, m_ij, l_i


@gluon.jit
def _fwd_nw8_2pass(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HP: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(BM == 64)
    gl.static_assert(NW == 8)
    gl.static_assert(HP == 3 or HP == 4)
    RM: gl.constexpr = 2 * BM
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_hg = gl.program_id(1)
    h_base = pid_hg * HP
    kvh = h_base // GQA
    m0 = pid_m * BM

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qm = m0 + qa % BM
    qh_sub = qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    q_mask0 = (qm < N)[:, None]
    cp.async_copy_global_to_shared(
        q_smem.index(0), Q + (qm[:, None] * sqn + (h_base + qh_sub)[:, None] * sqh + qd[None, :]), mask=q_mask0
    )
    if HP == 4:
        cp.async_copy_global_to_shared(
            q_smem.index(1), Q + (qm[:, None] * sqn + (h_base + 2 + qh_sub)[:, None] * sqh + qd[None, :]), mask=q_mask0
        )
    else:
        q_mask1 = ((qm < N) & (qh_sub == 0))[:, None]
        cp.async_copy_global_to_shared(
            q_smem.index(1), Q + (qm[:, None] * sqn + (h_base + 2) * sqh + qd[None, :]), mask=q_mask1
        )

    ra = gl.arange(0, RM, layout=gl.SliceLayout(1, rl))
    rm = m0 + ra % BM
    rh_sub = ra // BM
    rd = gl.arange(0, DR, layout=gl.SliceLayout(0, rl))
    r_mask0 = (rm < N)[:, None]
    cp.async_copy_global_to_shared(
        r_smem.index(0), R + (rm[:, None] * srn + (h_base + rh_sub)[:, None] * srh + rd[None, :]), mask=r_mask0
    )
    if HP == 4:
        cp.async_copy_global_to_shared(
            r_smem.index(1), R + (rm[:, None] * srn + (h_base + 2 + rh_sub)[:, None] * srh + rd[None, :]), mask=r_mask0
        )
    else:
        r_mask1 = ((rm < N) & (rh_sub == 0))[:, None]
        cp.async_copy_global_to_shared(
            r_smem.index(1), R + (rm[:, None] * srn + (h_base + 2) * srh + rd[None, :]), mask=r_mask1
        )

    sa = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + sa % BM
    sh_sub = sa // BM
    mask_m0 = offs_m < N
    mask_m1 = (offs_m < N) & (sh_sub == 0) if HP == 3 else mask_m0
    ds_m = gl.load(DS + offs_m, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m0 = gl.where(mask_m0, offs_m, -1)
    hi_m1 = gl.where(mask_m1, offs_m, -1) if HP == 3 else hi_m0
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m * ssn + (h_base + sh_sub)), mask=mask_m0, other=0.0).to(gl.float32)
    s1_col = (h_base + 2) if HP == 3 else (h_base + 2 + sh_sub)
    m1_i = gl.load(SINK + (offs_m * ssn + s1_col), mask=mask_m1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kv_col = kvh * skh

    for s in gl.static_range(NST - 1):
        ns = lo + s * BN
        kn = ns + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(s), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(s), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - ns + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(
            pw_smem.index(s), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (ns < hi))[:, None]
        )
        cp.commit_group()

    for n0 in range(lo, hi, BN):
        step_idx = (n0 - lo) // BN
        buf = step_idx % NST
        nn = n0 + (NST - 1) * BN
        nxt = (step_idx + NST - 1) % NST
        kn = nn + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - nn + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(
            pw_smem.index(nxt), PB + (lag[:, None] * DR + pc[None, :]),
            mask=((lag >= 0) & (lag < REL) & (nn < hi))[:, None],
        )
        cp.commit_group()
        cp.wait_group(NST - 1)
        fence_async_shared()
        gl.thread_barrier()

        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        has_bias = n0 + BN > m0 - REL + 1
        need_mask0 = (n0 < lo_max) | (n0 > hi_lim)
        need_mask1 = True if HP == 3 else need_mask0

        qk0 = _compute_qk_rm(
            q_smem.index(0), r_smem.index(0), kb, pwb, t_smem, lo_m, hi_m0,
            n0, sm_scale, has_bias, need_mask0, RM, BM, BN, LAGW, NW, USE_EXP2,
        )
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        gl.thread_barrier()

        qk1 = _compute_qk_rm(
            q_smem.index(1), r_smem.index(1), kb, pwb, t_smem, lo_m, hi_m1,
            n0, sm_scale, has_bias, need_mask1, RM, BM, BN, LAGW, NW, USE_EXP2,
        )
        acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
        acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(acc0_tok, p0_bf16, acc1_tok, p1_bf16))
        gl.thread_barrier()

    cp.wait_group(0)
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    oh_sub = oa // BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om_mask0 = (om < N)[:, None]
    out0 = acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]
    gl.store(
        OUT + (om[:, None] * sqn + (h_base + oh_sub)[:, None] * sqh + od[None, :]), out0.to(gl.bfloat16), mask=om_mask0
    )
    out1 = acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]
    if HP == 4:
        gl.store(
            OUT + (om[:, None] * sqn + (h_base + 2 + oh_sub)[:, None] * sqh + od[None, :]),
            out1.to(gl.bfloat16), mask=om_mask0,
        )
    else:
        om_mask1 = ((om < N) & (oh_sub == 0))[:, None]
        gl.store(OUT + (om[:, None] * sqn + (h_base + 2) * sqh + od[None, :]), out1.to(gl.bfloat16), mask=om_mask1)

    if WRITE_LSE:
        gl.store(LSE + (offs_m * H + (h_base + sh_sub)), m0_i + gl.log(l0_i), mask=mask_m0)
        if HP == 4:
            gl.store(LSE + (offs_m * H + (h_base + 2 + sh_sub)), m1_i + gl.log(l1_i), mask=mask_m0)
        else:
            gl.store(LSE + (offs_m * H + (h_base + 2)), m1_i + gl.log(l1_i), mask=mask_m1)


@gluon.jit
def _fwd_nw4_hp2(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(BM == 64)
    gl.static_assert(NW == 4)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_hg = gl.program_id(1)
    h_base = pid_hg * 2
    kvh = h_base // GQA
    m0 = pid_m * BM

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    for h in gl.static_range(2):
        _load_2d_smem(Q, q_smem.index(h), m0, h_base + h, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(h), m0, h_base + h, srn, srh, N, BM, DR, NW)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    s_off = offs_m * ssn + h_base
    m0_i = gl.load(SINK + s_off, mask=mask_m, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (s_off + 1), mask=mask_m, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kv_col = kvh * skh

    for s in gl.static_range(NST - 1):
        ns = lo + s * BN
        kn = ns + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(s), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(s), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - ns + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(
            pw_smem.index(s), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (ns < hi))[:, None]
        )
        cp.commit_group()

    for n0 in range(lo, hi, BN):
        step_idx = (n0 - lo) // BN
        buf = step_idx % NST
        nn = n0 + (NST - 1) * BN
        nxt = (step_idx + NST - 1) % NST
        kn = nn + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - nn + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(
            pw_smem.index(nxt), PB + (lag[:, None] * DR + pc[None, :]),
            mask=((lag >= 0) & (lag < REL) & (nn < hi))[:, None],
        )
        cp.commit_group()
        cp.wait_group(NST - 1)
        fence_async_shared()
        gl.thread_barrier()

        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        has_bias = n0 + BN > m0 - REL + 1
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        qk0 = _compute_qk_rm(
            q_smem.index(0), r_smem.index(0), kb, pwb, t_smem, lo_m, hi_m,
            n0, sm_scale, has_bias, need_mask, BM, BM, BN, LAGW, NW, USE_EXP2,
        )
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        gl.thread_barrier()

        qk1 = _compute_qk_rm(
            q_smem.index(1), r_smem.index(1), kb, pwb, t_smem, lo_m, hi_m,
            n0, sm_scale, has_bias, need_mask, BM, BM, BN, LAGW, NW, USE_EXP2,
        )
        acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
        acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(acc0_tok, p0_bf16, acc1_tok, p1_bf16))
        gl.thread_barrier()

    cp.wait_group(0)
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_off = om[:, None] * sqn + od[None, :]
    om_mask = (om < N)[:, None]
    out0 = acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]
    gl.store(OUT + (o_off + h_base * sqh), out0.to(gl.bfloat16), mask=om_mask)
    out1 = acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]
    gl.store(OUT + (o_off + (h_base + 1) * sqh), out1.to(gl.bfloat16), mask=om_mask)

    if WRITE_LSE:
        l_off = offs_m * H + h_base
        gl.store(LSE + l_off, m0_i + gl.log(l0_i), mask=mask_m)
        gl.store(LSE + (l_off + 1), m1_i + gl.log(l1_i), mask=mask_m)


@gluon.jit
def _head_pass_lowreg(
    q_desc, r_desc, kb, vb, pwb, t_smem,
    acc, m_i, l_i, lo_m, hi_m,
    n0, sm_scale, inv_scale, has_bias, need_mask,
    BM: gl.constexpr, BN: gl.constexpr, HD: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, FUSE_SCALE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    LOG2E: gl.constexpr = 1.4426950408889634
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    if FUSE_SCALE:
        acc_s = gl.zeros([BM, BN], gl.float32, mma_s)
        if has_bias:
            t0 = warpgroup_mma(
                r_desc, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False
            )
            t_smem.slice(0, BN, dim=1).store(t0)
            t1 = warpgroup_mma(
                r_desc, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False
            )
            t_smem.slice(BN, BN, dim=1).store(t1)
            gl.thread_barrier()
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            acc_s = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True) * inv_scale
        qk = warpgroup_mma(q_desc, kb.permute([1, 0]), acc_s, use_acc=has_bias) * sm_scale
    else:
        qk = _compute_qk_rm(
            q_desc, r_desc, kb, pwb, t_smem, lo_m, hi_m, n0, sm_scale, has_bias, False, BM, BM, BN, LAGW, NW, USE_EXP2
        )

    if need_mask:
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        valid = (offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
    if USE_EXP2:
        alpha = gl.exp2((m_i - m_ij) * LOG2E)
        p = gl.exp2((qk - m_ij[:, None]) * LOG2E)
    else:
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
    l_i = l_i * alpha + gl.sum(p, 1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
    acc = warpgroup_mma(p_bf16, vb, acc)
    return acc, m_ij, l_i


@gluon.jit
def _fwd_nw4_multi(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, inv_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, HP: gl.constexpr, NST: gl.constexpr,
    FUSE_SCALE: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(BM == 64)
    gl.static_assert(NW == 4)
    gl.static_assert(HP == 1 or HP == 3)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_hg = gl.program_id(1)
    h_base = pid_hg * HP
    kvh = h_base // GQA
    m0 = pid_m * BM

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [HP, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [HP, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    for h in gl.static_range(HP):
        _load_2d_smem(Q, q_smem.index(h), m0, h_base + h, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(h), m0, h_base + h, srn, srh, N, BM, DR, NW)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    s_off = offs_m * ssn + h_base
    m0_i = gl.load(SINK + s_off, mask=mask_m, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (s_off + 1), mask=mask_m, other=0.0).to(gl.float32) if HP >= 3 else m0_i
    m2_i = gl.load(SINK + (s_off + 2), mask=mask_m, other=0.0).to(gl.float32) if HP >= 3 else m0_i
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    l2_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kv_col = kvh * skh

    for s in gl.static_range(NST - 1):
        ns = lo + s * BN
        kn = ns + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(s), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(s), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - ns + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(
            pw_smem.index(s), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (ns < hi))[:, None]
        )
        cp.commit_group()

    for n0 in range(lo, hi, BN):
        step_idx = (n0 - lo) // BN
        buf = step_idx % NST
        nn = n0 + (NST - 1) * BN
        nxt = (step_idx + NST - 1) % NST
        kn = nn + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - nn + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(
            pw_smem.index(nxt), PB + (lag[:, None] * DR + pc[None, :]),
            mask=((lag >= 0) & (lag < REL) & (nn < hi))[:, None],
        )
        cp.commit_group()
        cp.wait_group(NST - 1)
        fence_async_shared()
        gl.thread_barrier()

        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        has_bias = n0 + BN > m0 - REL + 1
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        acc0, m0_i, l0_i = _head_pass_lowreg(
            q_smem.index(0), r_smem.index(0), kb, vb, pwb, t_smem, acc0, m0_i, l0_i, lo_m, hi_m,
            n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, FUSE_SCALE, USE_EXP2,
        )
        if HP >= 3:
            gl.thread_barrier()
            acc1, m1_i, l1_i = _head_pass_lowreg(
                q_smem.index(1), r_smem.index(1), kb, vb, pwb, t_smem, acc1, m1_i, l1_i, lo_m, hi_m,
                n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, FUSE_SCALE, USE_EXP2,
            )
            gl.thread_barrier()
            acc2, m2_i, l2_i = _head_pass_lowreg(
                q_smem.index(2), r_smem.index(2), kb, vb, pwb, t_smem, acc2, m2_i, l2_i, lo_m, hi_m,
                n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, FUSE_SCALE, USE_EXP2,
            )
        gl.thread_barrier()

    cp.wait_group(0)
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_off = om[:, None] * sqn + od[None, :]
    om_mask = (om < N)[:, None]
    out0 = acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]
    gl.store(OUT + (o_off + h_base * sqh), out0.to(gl.bfloat16), mask=om_mask)
    if HP >= 3:
        out1 = acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]
        gl.store(OUT + (o_off + (h_base + 1) * sqh), out1.to(gl.bfloat16), mask=om_mask)
        out2 = acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]
        gl.store(OUT + (o_off + (h_base + 2) * sqh), out2.to(gl.bfloat16), mask=om_mask)

    if WRITE_LSE:
        l_off = offs_m * H + h_base
        gl.store(LSE + l_off, m0_i + gl.log(l0_i), mask=mask_m)
        if HP >= 3:
            gl.store(LSE + (l_off + 1), m1_i + gl.log(l1_i), mask=mask_m)
            gl.store(LSE + (l_off + 2), m2_i + gl.log(l2_i), mask=mask_m)


# ==============================================================================
# 12-Warp Hopper Warp-Specialized Ping-Pong Kernels (`gl.warp_specialize`)
# ==============================================================================


@gluon.jit
def _ws_producer_gqa4(
    K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel,
    lo, hi, skn, skh,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    DR: gl.constexpr = pw_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [4, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [4, 1], [1, 0])

    m0 = gl.program_id(0) * BN
    kv_col = gl.program_id(1) * skh
    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        mask_n = (kn < hi)[:, None]
        cp.async_copy_global_to_shared(k_smem.index(buf), K + off_kv, mask=mask_n)
        cp.async_copy_global_to_shared(v_smem.index(buf), V + off_kv, mask=mask_n)
        lag = m0 - n0 + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(
            pw_smem.index(buf), PB + (lag[:, None] * DR + pc[None, :]),
            mask=((lag >= 0) & (lag < REL) & (n0 < hi))[:, None],
        )
        cp.mbarrier_arrive(full_bars.index(buf), increment_count=False)


@gluon.jit
def _ws_consumer_gqa4(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars, cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    H: gl.constexpr = cfg_h.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 2) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)

    m0 = gl.program_id(0) * BM
    h_sub = gl.program_id(1) * 4 + 2 * WG_ID
    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    sink_base = offs_m * ssn + h_sub
    m0_i = gl.load(SINK + sink_base, mask=mask_m, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        has_bias = n0 + BN > m0 - REL + 1
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        qk0 = _compute_qk_rm(
            q_wg.index(0), r_wg.index(0), kb, pwb, t_wg, lo_m, hi_m,
            n0, sm_scale, has_bias, need_mask, BM, BM, BN, LAGW, NW, USE_EXP2,
        )
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        acc0 = warpgroup_mma(p0_bf16, vb, acc0)
        if has_bias:
            gl.thread_barrier()
        qk1 = _compute_qk_rm(
            q_wg.index(1), r_wg.index(1), kb, pwb, t_wg, lo_m, hi_m,
            n0, sm_scale, has_bias, need_mask, BM, BM, BN, LAGW, NW, USE_EXP2,
        )
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc1 = warpgroup_mma(p1_bf16, vb, acc1)
        gl.thread_barrier()
        mbarrier.arrive(empty_bars.index(buf))

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h_sub * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        lse_base = offs_m * H + h_sub
        gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_m)
        gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_m)


@gluon.jit
def _ws_fwd_gqa4(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(GQA == 4)
    gl.static_assert(BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + (2 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * 4
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(2):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m0, h_base + 2 + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m0, h_base + 2 + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, skn, skh)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, ssn, N, sm_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_gqa4, p_args), (_ws_consumer_gqa4, c0_args), (_ws_consumer_gqa4, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[232, 232],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _scale_q_smem_slot(smem_slot, scale, ROWS: gl.constexpr, COLS: gl.constexpr, NW: gl.constexpr):
    lay: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // COLS, COLS // 8], [NW, 1], [1, 0])
    q_val = smem_slot.load(lay).to(gl.float32)
    smem_slot.store((q_val * scale).to(gl.bfloat16))


@gluon.jit
def _swizzle_hp2(GQA: gl.constexpr):
    pid0 = gl.program_id(0)
    pid1 = gl.program_id(1)
    num_m = gl.num_programs(0)
    pairs_per_kv: gl.constexpr = GQA // 2
    lin = pid1 * num_m + pid0
    kv_span = num_m * pairs_per_kv
    kvh = lin // kv_span
    rem = lin % kv_span
    pid_m = rem // pairs_per_kv
    pair_idx = rem % pairs_per_kv
    h_sub = kvh * GQA + pair_idx * 2
    return pid_m, h_sub, kvh


@gluon.jit
def _ws_consumer_gqa4_pipe(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars, cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    H: gl.constexpr = cfg_h.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 2) != 0
    PV0_EARLY: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    SM_SCALE: gl.constexpr = 0.125

    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    _scale_q_smem_slot(q_wg.index(0), SM_SCALE, BM, HD, NW)
    _scale_q_smem_slot(q_wg.index(1), SM_SCALE, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0 = gl.program_id(0) * BM
    h_sub = gl.program_id(1) * 4 + 2 * WG_ID
    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    sink_base = offs_m * ssn + h_sub
    m0_i = gl.load(SINK + sink_base, mask=mask_m, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        if ALL_BAND:
            t0 = warpgroup_mma(r_wg.index(0), pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_wg.store(t0)
            gl.thread_barrier()
            view0 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            acc_s0 = gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), acc_s0, use_acc=True, is_async=True)
            t1_tok = warpgroup_mma(r_wg.index(1), pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False, is_async=True)
            qk0, t1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1_tok))
            t_wg.store(t1)
            gl.thread_barrier()
            view1 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            acc_s1 = gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        else:
            has_bias = n0 + BN > m0 - REL + 1
            acc_s1 = gl.zeros([BM, BN], gl.float32, mma_s)
            if has_bias:
                t0a = warpgroup_mma(r_wg.index(0), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(t0a)
                t0b = warpgroup_mma(r_wg.index(0), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t0b)
                gl.thread_barrier()
                view0 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s0 = gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                qk0 = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), acc_s0, use_acc=True)
                gl.thread_barrier()
                t1a = warpgroup_mma(r_wg.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(t1a)
                t1b = warpgroup_mma(r_wg.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                view1 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s1 = gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)

        if need_mask:
            om_m = m0 + gl.arange(0, BM, layout=row_s)
            hi_m = gl.where(om_m < N, om_m, -1)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk0, -float("inf"))

        use_acc1 = True if ALL_BAND else (n0 + BN > m0 - REL + 1)
        qk1_tok = warpgroup_mma(q_wg.index(1), kb.permute([1, 0]), acc_s1, use_acc=use_acc1, is_async=True)
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        if PV0_EARLY:
            acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
        else:
            qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))

        if need_mask:
            om_m1 = m0 + gl.arange(0, BM, layout=row_s)
            hi_m1 = gl.where(om_m1 < N, om_m1, -1)
            offs_n1 = n0 + gl.arange(0, BN, layout=col_s)
            qk1 = gl.where((offs_n1[None, :] >= lo_m[:, None]) & (offs_n1[None, :] <= hi_m1[:, None]), qk1, -float("inf"))

        if not PV0_EARLY:
            acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
        acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(acc0_tok, p0_bf16, acc1_tok, p1_bf16))
        gl.thread_barrier()
        mbarrier.arrive(empty_bars.index(buf))

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h_sub * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0 + gl.arange(0, BM, layout=row_s)
        mask_ml = offs_ml < N
        lse_base = offs_ml * H + h_sub
        gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)


@gluon.jit
def _ws_fwd_gqa4_pipe(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr, PV0_EARLY: gl.constexpr,
):
    gl.static_assert(GQA == 4 and HD == 64)
    gl.static_assert(BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = (
        16
        + (1 if WRITE_LSE else 0)
        + (2 if USE_EXP2 else 0)
        + (4 if PV0_EARLY else 0)
        + (8 if IS_SLIDING else 0)
    )
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * 4
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(2):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m0, h_base + 2 + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m0, h_base + 2 + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, skn, skh)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, ssn, N, sm_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_gqa4, p_args), (_ws_consumer_gqa4_pipe, c0_args), (_ws_consumer_gqa4_pipe, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[232, 232],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _ws_consumer_gqa4_xpipe(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars,
    cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    H: gl.constexpr = cfg_h.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 2) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    _scale_q_smem_slot(q_wg.index(0), 0.125, BM, HD, NW)
    _scale_q_smem_slot(q_wg.index(1), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0 = gl.program_id(0) * BM
    h_sub = gl.program_id(1) * 4 + 2 * WG_ID
    offs_m0 = m0 + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    sink_base = offs_m0 * ssn + h_sub
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    if ALL_BAND:
        if n_steps > 0:
            mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            t0a_i = warpgroup_mma(r_wg.index(0), pw_smem.index(0).slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_wg.slice(0, BN, dim=1).store(t0a_i)
            t0b_i = warpgroup_mma(r_wg.index(0), pw_smem.index(0).slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_wg.slice(BN, BN, dim=1).store(t0b_i)
            gl.thread_barrier()
            v0_i = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            acc_s0 = gl.convert_layout(v0_i.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            for step in range(0, n_steps - 1):
                n0 = lo + step * BN
                buf = step % NST
                kb = k_smem.index(buf)
                vb = v_smem.index(buf)
                pwb = pw_smem.index(buf)
                need_mask = (n0 < lo_max) | (n0 > hi_lim)

                qk0_tok = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), acc_s0, use_acc=True, is_async=True)
                t1a_tok = warpgroup_mma(r_wg.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
                t_wg.slice(0, BN, dim=1).store(t1a)
                if need_mask:
                    om0 = m0 + gl.arange(0, BM, layout=row_s)
                    on0 = n0 + gl.arange(0, BN, layout=col_s)
                    qk0 = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk0, -float("inf"))
                p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

                t1b_tok = warpgroup_mma(r_wg.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
                t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
                t_wg.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                v1 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                qk1_tok = warpgroup_mma(q_wg.index(1), kb.permute([1, 0]), acc_s1, use_acc=True, is_async=True)
                acc0, _, qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16, qk1_tok))
                if need_mask:
                    om1 = m0 + gl.arange(0, BM, layout=row_s)
                    on1 = n0 + gl.arange(0, BN, layout=col_s)
                    qk1 = gl.where((on1[None, :] >= lo_m[:, None]) & (on1[None, :] <= gl.where(om1 < N, om1, -1)[:, None]), qk1, -float("inf"))
                p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pwb_n = pw_smem.index(next_buf)
                t0a_n_tok = warpgroup_mma(r_wg.index(0), pwb_n.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                t0a_n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_n_tok,))
                t_wg.slice(0, BN, dim=1).store(t0a_n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                t0b_n = warpgroup_mma(r_wg.index(0), pwb_n.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t0b_n)
                gl.thread_barrier()
                v0_n = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s0 = gl.convert_layout(v0_n.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                mbarrier.arrive(empty_bars.index(buf))

            last_step = n_steps - 1
            n0_l = lo + last_step * BN
            buf_l = last_step % NST
            kb_l = k_smem.index(buf_l)
            vb_l = v_smem.index(buf_l)
            pwb_l = pw_smem.index(buf_l)
            need_mask_l = (n0_l < lo_max) | (n0_l > hi_lim)

            qk0_tok_l = warpgroup_mma(q_wg.index(0), kb_l.permute([1, 0]), acc_s0, use_acc=True, is_async=True)
            t1a_tok_l = warpgroup_mma(r_wg.index(1), pwb_l.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0_l, t1a_l = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok_l, t1a_tok_l))
            t_wg.slice(0, BN, dim=1).store(t1a_l)
            if need_mask_l:
                om0_l = m0 + gl.arange(0, BM, layout=row_s)
                on0_l = n0_l + gl.arange(0, BN, layout=col_s)
                qk0_l = gl.where((on0_l[None, :] >= lo_m[:, None]) & (on0_l[None, :] <= gl.where(om0_l < N, om0_l, -1)[:, None]), qk0_l, -float("inf"))
            p0_l, acc0, m0_i, l0_i = _softmax_prep(qk0_l, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

            t1b_tok_l = warpgroup_mma(r_wg.index(1), pwb_l.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok_l = warpgroup_mma(p0_l, vb_l, acc0, is_async=True)
            t1b_l = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok_l,))
            t_wg.slice(BN, BN, dim=1).store(t1b_l)
            gl.thread_barrier()
            v1_l = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            acc_s1_l = gl.convert_layout(v1_l.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            qk1_tok_l = warpgroup_mma(q_wg.index(1), kb_l.permute([1, 0]), acc_s1_l, use_acc=True, is_async=True)
            acc0, _, qk1_l = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok_l, p0_l, qk1_tok_l))
            if need_mask_l:
                om1_l = m0 + gl.arange(0, BM, layout=row_s)
                on1_l = n0_l + gl.arange(0, BN, layout=col_s)
                qk1_l = gl.where((on1_l[None, :] >= lo_m[:, None]) & (on1_l[None, :] <= gl.where(om1_l < N, om1_l, -1)[:, None]), qk1_l, -float("inf"))
            p1_l, acc1, m1_i, l1_i = _softmax_prep(qk1_l, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1 = warpgroup_mma(p1_l, vb_l, acc1)
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf_l))
    else:
        for step in range(0, n_steps):
            n0 = lo + step * BN
            buf = step % NST
            mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            kb = k_smem.index(buf)
            vb = v_smem.index(buf)
            pwb = pw_smem.index(buf)
            has_bias = n0 + BN > m0 - REL + 1
            need_mask = (n0 < lo_max) | (n0 > hi_lim)
            acc_s1 = gl.zeros([BM, BN], gl.float32, mma_s)
            if has_bias:
                t0a = warpgroup_mma(r_wg.index(0), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(t0a)
                t0b = warpgroup_mma(r_wg.index(0), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t0b)
                gl.thread_barrier()
                view0 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s0_fb = gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                qk0 = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), acc_s0_fb, use_acc=True)
                gl.thread_barrier()
                t1a = warpgroup_mma(r_wg.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(t1a)
                t1b = warpgroup_mma(r_wg.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                view1 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s1 = gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            if need_mask:
                om_m = m0 + gl.arange(0, BM, layout=row_s)
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= gl.where(om_m < N, om_m, -1)[:, None]), qk0, -float("inf"))
            qk1_tok = warpgroup_mma(q_wg.index(1), kb.permute([1, 0]), acc_s1, use_acc=has_bias, is_async=True)
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if need_mask:
                om_m1 = m0 + gl.arange(0, BM, layout=row_s)
                offs_n1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((offs_n1[None, :] >= lo_m[:, None]) & (offs_n1[None, :] <= gl.where(om_m1 < N, om_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16, pv1_tok, p1_bf16))
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h_sub * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0 + gl.arange(0, BM, layout=row_s)
        mask_ml = offs_ml < N
        lse_base = offs_ml * H + h_sub
        gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)


@gluon.jit
def _ws_fwd_gqa4_xpipe(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    """12-warp Hopper WS cross-step superpipelined GQA=4 kernel (206.36 KiB SMEM, 0 B spill, worker_num_regs=240)."""
    gl.static_assert(GQA == 4 and HD == 64)
    gl.static_assert(BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + (2 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * 4
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(2):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m0, h_base + 2 + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m0, h_base + 2 + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, skn, skh)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, ssn, N, sm_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_gqa4, p_args), (_ws_consumer_gqa4_xpipe, c0_args), (_ws_consumer_gqa4_xpipe, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _ws_head_pass_lowreg(
    q_desc, r_desc, kb, vb, pwb, t_smem,
    acc, m_i, l_i, lo_m, m0, N,
    n0, sm_scale, inv_scale, has_bias, need_mask,
    BM: gl.constexpr, BN: gl.constexpr, HD: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr,
    SCALE_EIGHTH: gl.constexpr, USE_EXP2: gl.constexpr,
):
    LOG2E: gl.constexpr = 1.4426950408889634
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    s_mul = 0.125 if SCALE_EIGHTH else sm_scale
    i_mul = 8.0 if SCALE_EIGHTH else inv_scale

    acc_s = gl.zeros([BM, BN], gl.float32, mma_s)
    if has_bias:
        t0 = warpgroup_mma(
            r_desc, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False
        )
        t_smem.slice(0, BN, dim=1).store(t0)
        t1 = warpgroup_mma(
            r_desc, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False
        )
        t_smem.slice(BN, BN, dim=1).store(t1)
        gl.thread_barrier()
        view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        acc_s = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True) * i_mul
    qk = warpgroup_mma(q_desc, kb.permute([1, 0]), acc_s, use_acc=has_bias) * s_mul
    if need_mask:
        offs_m = m0 + gl.arange(0, BM, layout=row_s)
        hi_m = gl.where(offs_m < N, offs_m, -1)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        valid = (offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
    if USE_EXP2:
        alpha = gl.exp2((m_i - m_ij) * LOG2E)
        p = gl.exp2((qk - m_ij[:, None]) * LOG2E)
    else:
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
    l_i = l_i * alpha + gl.sum(p, 1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
    acc = warpgroup_mma(p_bf16, vb, acc)
    return acc, m_ij, l_i


@gluon.jit
def _ws_producer_pair_gqa3(
    K, V, PB, k_smem, v_smem, pw0_smem, pw1_smem, full_bars, empty_bars, cfg_rel, cfg_k,
    lo, hi, skn, skh,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw0_smem.shape[1]
    DR: gl.constexpr = pw0_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    KV_H: gl.constexpr = cfg_k.shape[0]
    K_CONTIG: gl.constexpr = (KV_H & 1) != 0
    KV_HEADS: gl.constexpr = KV_H >> 1
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [4, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [4, 1], [1, 0])

    skn_eff = (KV_HEADS * HD) if K_CONTIG else skn
    skh_eff = HD if K_CONTIG else skh
    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw0_smem, pw1_smem))
        kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn_eff + gl.program_id(1) * skh_eff + kd[None, :]
        mask_n = (kn < hi)[:, None]
        cp.async_copy_global_to_shared(k_smem.index(buf), K + off_kv, mask=mask_n)
        cp.async_copy_global_to_shared(v_smem.index(buf), V + off_kv, mask=mask_n)
        m0_base = (2 * gl.program_id(0)) * BN
        pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        lag0 = m0_base - n0 + BN - pj
        pm0 = (lag0 >= 0) & (lag0 < REL) & (n0 < hi)
        cp.async_copy_global_to_shared(pw0_smem.index(buf), PB + (lag0[:, None] * DR + pc[None, :]), mask=pm0[:, None])
        lag1 = lag0 + BN
        pm1 = (lag1 >= 0) & (lag1 < REL) & (n0 < hi)
        cp.async_copy_global_to_shared(pw1_smem.index(buf), PB + (lag1[:, None] * DR + pc[None, :]), mask=pm1[:, None])
        cp.mbarrier_arrive(full_bars.index(buf), increment_count=False)


@gluon.jit
def _ws_consumer_pair_gqa3(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars, cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo_all, hi_all, lo_wg, sqn, sqh, ssn, N, sm_scale, inv_scale,
):
    NW: gl.constexpr = 4
    GQA: gl.constexpr = q_wg.shape[0]
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    H: gl.constexpr = cfg_h.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    Q_CONTIG: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 16) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)

    m0_init = (2 * gl.program_id(0) + WG_ID) * BM
    h_init = gl.program_id(1) * GQA
    offs_m0 = m0_init + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0_init + BM <= N, m0_init - BN, -BN - 1)
    hi_wg = gl.where(m0_init < N, gl.minimum(N, m0_init + BM), -1)

    sink_base = offs_m0 * ssn + h_init
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    m2_i = gl.load(SINK + (sink_base + 2), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    l2_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi_all - lo_all, BN)
    for step in range(0, n_steps):
        n0 = lo_all + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        if (n0 >= lo_wg) & (n0 < hi_wg):
            m0_cur = (2 * gl.program_id(0) + WG_ID) * BM
            kb = k_smem.index(buf)
            vb = v_smem.index(buf)
            pwb = pw_smem.index(buf)
            has_bias = n0 + BN > m0_cur - REL + 1
            need_mask = (n0 < lo_max) | (n0 > hi_lim)

            acc0, m0_i, l0_i = _ws_head_pass_lowreg(
                q_wg.index(0), r_wg.index(0), kb, vb, pwb, t_wg, acc0, m0_i, l0_i, lo_m, m0_cur, N,
                n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            if has_bias:
                gl.thread_barrier()
            acc1, m1_i, l1_i = _ws_head_pass_lowreg(
                q_wg.index(1), r_wg.index(1), kb, vb, pwb, t_wg, acc1, m1_i, l1_i, lo_m, m0_cur, N,
                n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            if has_bias:
                gl.thread_barrier()
            acc2, m2_i, l2_i = _ws_head_pass_lowreg(
                q_wg.index(2), r_wg.index(2), kb, vb, pwb, t_wg, acc2, m2_i, l2_i, lo_m, m0_cur, N,
                n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            gl.thread_barrier()
        mbarrier.arrive(empty_bars.index(buf))

    m0_end = (2 * gl.program_id(0) + WG_ID) * BM
    if m0_end < N:
        h_end = gl.program_id(1) * GQA
        om = m0_end + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
        od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
        o_mask = (om < N)[:, None]
        sqn_eff = (H * HD) if Q_CONTIG else sqn
        sqh_eff = HD if Q_CONTIG else sqh
        out_base = om[:, None] * sqn_eff + h_end * sqh_eff + od[None, :]
        gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + sqh_eff), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + 2 * sqh_eff), (acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        if WRITE_LSE:
            offs_ml = m0_end + gl.arange(0, BM, layout=row_s)
            mask_ml = offs_ml < N
            lse_base = offs_ml * H + h_end
            gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 2), m2_i + gl.log(l2_i), mask=mask_ml)


@gluon.jit
def _ws_fwd_gqa3_pair(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, inv_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, SCALE_EIGHTH: gl.constexpr, Q_CONTIG: gl.constexpr,
    K_CONTIG: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(GQA == 3)
    gl.static_assert(BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = (
        32
        + (1 if WRITE_LSE else 0)
        + (2 if SCALE_EIGHTH else 0)
        + (4 if Q_CONTIG else 0)
        + (8 if IS_SLIDING else 0)
        + (16 if USE_EXP2 else 0)
    )
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_pair = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * GQA
    p0 = 2 * pid_pair
    p1 = p0 + 1
    m0 = p0 * BM
    m1 = p1 * BM
    n_tiles = gl.cdiv(N, BM)
    lo0 = gl.load(KVLO + p0)
    lo1 = gl.load(KVLO + gl.minimum(p1, n_tiles - 1))
    lo_all = gl.where(m1 < N, gl.minimum(lo0, lo1), lo0)
    hi_all = gl.where(m1 < N, gl.minimum(N, m1 + BM), gl.minimum(N, m0 + BM))

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_k = gl.allocate_shared_memory(gl.int64, [((H // GQA) << 1) | (1 if K_CONTIG else 0), 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(3):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m1, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m1, h_base + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K, V, PB, k_smem, v_smem, pw0_smem, pw1_smem, full_bars, empty_bars, cfg_rel, cfg_k, lo_all, hi_all, skn, skh)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw0_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo_all, hi_all, lo0, sqn, sqh, ssn, N, sm_scale, inv_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw1_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo_all, hi_all, lo1, sqn, sqh, ssn, N, sm_scale, inv_scale)
    gl.warp_specialize(
        [(_ws_producer_pair_gqa3, p_args), (_ws_consumer_pair_gqa3, c0_args), (_ws_consumer_pair_gqa3, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _ws_head_pass_s192_1ptr(
    q_desc, r_desc, kb, vb, pwb, t_smem,
    acc, m_i, l_i, lo_m, m0, N,
    n0, sm_scale, inv_scale, has_bias, need_mask,
    PW_OFF: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, HD: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr,
    SCALE_EIGHTH: gl.constexpr, USE_EXP2: gl.constexpr,
):
    LOG2E: gl.constexpr = 1.4426950408889634
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    acc_s = gl.zeros([BM, BN], gl.float32, mma_s)
    if has_bias:
        t0 = warpgroup_mma(
            r_desc, pwb.slice(PW_OFF * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False
        )
        t_smem.slice(0, BN, dim=1).store(t0)
        t1 = warpgroup_mma(
            r_desc, pwb.slice((PW_OFF + 1) * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False
        )
        t_smem.slice(BN, BN, dim=1).store(t1)
        gl.thread_barrier()
        view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        raw_s = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        acc_s = raw_s if SCALE_EIGHTH else (raw_s * inv_scale)
    qk_raw = warpgroup_mma(q_desc, kb.permute([1, 0]), acc_s, use_acc=has_bias)
    qk = qk_raw if SCALE_EIGHTH else (qk_raw * sm_scale)
    if need_mask:
        offs_m = m0 + gl.arange(0, BM, layout=row_s)
        hi_m = gl.where(offs_m < N, offs_m, -1)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        valid = (offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
    if USE_EXP2:
        alpha = gl.exp2((m_i - m_ij) * LOG2E)
        p = gl.exp2((qk - m_ij[:, None]) * LOG2E)
    else:
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
    l_i = l_i * alpha + gl.sum(p, 1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
    acc = warpgroup_mma(p_bf16, vb, acc)
    return acc, m_ij, l_i


@gluon.jit
def _ws_producer_pair_gqa3_s192(
    K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, cfg_k,
    lo, hi, skn, skh,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    DR: gl.constexpr = pw_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    KV_H: gl.constexpr = cfg_k.shape[0]
    K_CONTIG: gl.constexpr = (KV_H & 1) != 0
    KV_HEADS: gl.constexpr = KV_H >> 1
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [4, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [4, 1], [1, 0])

    skn_eff = (KV_HEADS * HD) if K_CONTIG else skn
    skh_eff = HD if K_CONTIG else skh
    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn_eff + gl.program_id(1) * skh_eff + kd[None, :]
        mask_n = (kn < hi)[:, None]
        cp.async_copy_global_to_shared(k_smem.index(buf), K + off_kv, mask=mask_n)
        cp.async_copy_global_to_shared(v_smem.index(buf), V + off_kv, mask=mask_n)
        m0_base = (2 * gl.program_id(0)) * BN
        pj64 = gl.arange(0, BN, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        pwb = pw_smem.index(buf)
        lag2 = m0_base - n0 - pj64
        pb_ptr2 = PB + (lag2[:, None] * DR + pc[None, :])
        pm0 = (lag2 + 2 * BN >= 0) & (lag2 + 2 * BN < REL) & (n0 < hi)
        cp.async_copy_global_to_shared(pwb.slice(0, BN, dim=0), pb_ptr2 + (2 * BN * DR), mask=pm0[:, None])
        pm1 = (lag2 + BN >= 0) & (lag2 + BN < REL) & (n0 < hi)
        cp.async_copy_global_to_shared(pwb.slice(BN, BN, dim=0), pb_ptr2 + (BN * DR), mask=pm1[:, None])
        pm2 = (lag2 >= 0) & (lag2 < REL) & (n0 < hi)
        cp.async_copy_global_to_shared(pwb.slice(2 * BN, BN, dim=0), pb_ptr2, mask=pm2[:, None])
        cp.mbarrier_arrive(full_bars.index(buf), increment_count=False)


@gluon.jit
def _ws_consumer_pair_gqa3_s192(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars, cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo_all, hi_all, lo_wg, sqn, sqh, ssn, N, sm_scale, inv_scale,
):
    NW: gl.constexpr = 4
    GQA: gl.constexpr = q_wg.shape[0]
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = 128
    H: gl.constexpr = cfg_h.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    Q_CONTIG: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 16) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    PW_OFF: gl.constexpr = 1 if WG_ID == 0 else 0

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)

    if SCALE_EIGHTH:
        for s in gl.static_range(3):
            _scale_q_smem_slot(q_wg.index(s), 0.125, BM, HD, NW)
        gl.thread_barrier()
        fence_async_shared()

    m0_init = (2 * gl.program_id(0) + WG_ID) * BM
    h_init = gl.program_id(1) * GQA
    offs_m0 = m0_init + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0_init + BM <= N, m0_init - BN, -BN - 1)
    hi_wg = gl.where(m0_init < N, gl.minimum(N, m0_init + BM), -1)

    sink_base = offs_m0 * ssn + h_init
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    m2_i = gl.load(SINK + (sink_base + 2), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    l2_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi_all - lo_all, BN)
    for step in range(0, n_steps):
        n0 = lo_all + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        if (n0 >= lo_wg) & (n0 < hi_wg):
            m0_cur = (2 * gl.program_id(0) + WG_ID) * BM
            kb = k_smem.index(buf)
            vb = v_smem.index(buf)
            pwb = pw_smem.index(buf)
            has_bias = n0 + BN > m0_cur - REL + 1
            need_mask = (n0 < lo_max) | (n0 > hi_lim)

            acc0, m0_i, l0_i = _ws_head_pass_s192_1ptr(
                q_wg.index(0), r_wg.index(0), kb, vb, pwb, t_wg, acc0, m0_i, l0_i, lo_m, m0_cur, N,
                n0, sm_scale, inv_scale, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            if has_bias:
                gl.thread_barrier()
            acc1, m1_i, l1_i = _ws_head_pass_s192_1ptr(
                q_wg.index(1), r_wg.index(1), kb, vb, pwb, t_wg, acc1, m1_i, l1_i, lo_m, m0_cur, N,
                n0, sm_scale, inv_scale, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            if has_bias:
                gl.thread_barrier()
            acc2, m2_i, l2_i = _ws_head_pass_s192_1ptr(
                q_wg.index(2), r_wg.index(2), kb, vb, pwb, t_wg, acc2, m2_i, l2_i, lo_m, m0_cur, N,
                n0, sm_scale, inv_scale, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            gl.thread_barrier()
        mbarrier.arrive(empty_bars.index(buf))

    m0_end = (2 * gl.program_id(0) + WG_ID) * BM
    if m0_end < N:
        h_end = gl.program_id(1) * GQA
        om = m0_end + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
        od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
        o_mask = (om < N)[:, None]
        sqn_eff = (H * HD) if Q_CONTIG else sqn
        sqh_eff = HD if Q_CONTIG else sqh
        out_base = om[:, None] * sqn_eff + h_end * sqh_eff + od[None, :]
        gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + sqh_eff), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + 2 * sqh_eff), (acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        if WRITE_LSE:
            offs_ml = m0_end + gl.arange(0, BM, layout=row_s)
            mask_ml = offs_ml < N
            lse_base = offs_ml * H + h_end
            gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 2), m2_i + gl.log(l2_i), mask=mask_ml)


@gluon.jit
def _ws_fwd_gqa3_pair_s192(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, inv_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, SCALE_EIGHTH: gl.constexpr, Q_CONTIG: gl.constexpr,
    K_CONTIG: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(GQA == 3)
    gl.static_assert(BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = (
        32
        + (1 if WRITE_LSE else 0)
        + (2 if SCALE_EIGHTH else 0)
        + (4 if Q_CONTIG else 0)
        + (8 if IS_SLIDING else 0)
        + (16 if USE_EXP2 else 0)
    )
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_pair = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * GQA
    p0 = 2 * pid_pair
    p1 = p0 + 1
    m0 = p0 * BM
    m1 = p1 * BM
    n_tiles = gl.cdiv(N, BM)
    lo0 = gl.load(KVLO + p0)
    lo1 = gl.load(KVLO + gl.minimum(p1, n_tiles - 1))
    lo_all = gl.where(m1 < N, gl.minimum(lo0, lo1), lo0)
    hi_all = gl.where(m1 < N, gl.minimum(N, m1 + BM), gl.minimum(N, m0 + BM))

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 256, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_k = gl.allocate_shared_memory(gl.int64, [((H // GQA) << 1) | (1 if K_CONTIG else 0), 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(3):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m1, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m1, h_base + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, cfg_k, lo_all, hi_all, skn, skh)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo_all, hi_all, lo0, sqn, sqh, ssn, N, sm_scale, inv_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo_all, hi_all, lo1, sqn, sqh, ssn, N, sm_scale, inv_scale)
    gl.warp_specialize(
        [(_ws_producer_pair_gqa3_s192, p_args), (_ws_consumer_pair_gqa3_s192, c0_args), (_ws_consumer_pair_gqa3_s192, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _gqa3_mask_softmax(
    qk, acc, m_i, l_i, lo_m, m0, n0, need_mask,
    BM: gl.constexpr, BN: gl.constexpr, HD: gl.constexpr, NW: gl.constexpr, USE_EXP2: gl.constexpr,
):
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    if need_mask:
        om = m0 + gl.arange(0, BM, layout=row_s)
        on = n0 + gl.arange(0, BN, layout=col_s)
        qk = gl.where((on[None, :] >= lo_m[:, None]) & (on[None, :] <= om[:, None]), qk, -float("inf"))
    return _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)


@gluon.jit
def _ws_consumer_pair_gqa3_s192_ovlp(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars, cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo_all, hi_all, lo_wg, sqn, sqh, ssn, N, sm_scale, inv_scale,
):
    NW: gl.constexpr = 4
    GQA: gl.constexpr = q_wg.shape[0]
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = 128
    H: gl.constexpr = cfg_h.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    Q_CONTIG: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 16) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    PW_OFF: gl.constexpr = 1 if WG_ID == 0 else 0
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL) and SCALE_EIGHTH

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    if SCALE_EIGHTH:
        for s in gl.static_range(3):
            _scale_q_smem_slot(q_wg.index(s), 0.125, BM, HD, NW)
        gl.thread_barrier()
        fence_async_shared()

    m0_init = (2 * gl.program_id(0) + WG_ID) * BM
    h_init = gl.program_id(1) * GQA
    offs_m0 = m0_init + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=1073741824)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0_init + BM <= N, m0_init - BN, -BN - 1)
    hi_wg = gl.where(m0_init < N, gl.minimum(N, m0_init + BM), -1)

    sink_base = offs_m0 * ssn + h_init
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    m2_i = gl.load(SINK + (sink_base + 2), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    l2_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi_all - lo_all, BN)
    for step in range(0, n_steps):
        n0 = lo_all + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        if (n0 >= lo_wg) & (n0 < hi_wg):
            m0_cur = (2 * gl.program_id(0) + WG_ID) * BM
            kb = k_smem.index(buf)
            vb = v_smem.index(buf)
            pwb = pw_smem.index(buf)
            need_mask = (n0 < lo_max) | (n0 > hi_lim)

            if ALL_BAND:
                t0a = warpgroup_mma(r_wg.index(0), pwb.slice(PW_OFF * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(t0a)
                t0b = warpgroup_mma(r_wg.index(0), pwb.slice((PW_OFF + 1) * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t0b)
                gl.thread_barrier()
                v0 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()

                qk0_tok = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
                t1a_tok = warpgroup_mma(r_wg.index(1), pwb.slice(PW_OFF * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
                t_wg.slice(0, BN, dim=1).store(t1a)
                p0_bf16, acc0, m0_i, l0_i = _gqa3_mask_softmax(qk0, acc0, m0_i, l0_i, lo_m, m0_cur, n0, need_mask, BM, BN, HD, NW, USE_EXP2)

                t1b_tok = warpgroup_mma(r_wg.index(1), pwb.slice((PW_OFF + 1) * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
                t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
                t_wg.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))
                v1 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()

                qk1_tok = warpgroup_mma(q_wg.index(1), kb.permute([1, 0]), as1, use_acc=True, is_async=True)
                t2a_tok = warpgroup_mma(r_wg.index(2), pwb.slice(PW_OFF * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk1, t2a = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok, t2a_tok))
                t_wg.slice(0, BN, dim=1).store(t2a)
                p1_bf16, acc1, m1_i, l1_i = _gqa3_mask_softmax(qk1, acc1, m1_i, l1_i, lo_m, m0_cur, n0, need_mask, BM, BN, HD, NW, USE_EXP2)

                t2b_tok = warpgroup_mma(r_wg.index(2), pwb.slice((PW_OFF + 1) * BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                t2b = warpgroup_mma_wait(num_outstanding=1, deps=(t2b_tok,))
                t_wg.slice(BN, BN, dim=1).store(t2b)
                gl.thread_barrier()
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                v2 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as2 = gl.convert_layout(v2.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)

                qk2 = warpgroup_mma(q_wg.index(2), kb.permute([1, 0]), as2, use_acc=True)
                p2_bf16, acc2, m2_i, l2_i = _gqa3_mask_softmax(qk2, acc2, m2_i, l2_i, lo_m, m0_cur, n0, need_mask, BM, BN, HD, NW, USE_EXP2)
                acc2 = warpgroup_mma(p2_bf16, vb, acc2)
                gl.thread_barrier()
            else:
                has_bias = n0 + BN > m0_cur - REL + 1
                acc0, m0_i, l0_i = _ws_head_pass_s192_1ptr(
                    q_wg.index(0), r_wg.index(0), kb, vb, pwb, t_wg, acc0, m0_i, l0_i, lo_m, m0_cur, N,
                    n0, sm_scale, inv_scale, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
                )
                if has_bias:
                    gl.thread_barrier()
                acc1, m1_i, l1_i = _ws_head_pass_s192_1ptr(
                    q_wg.index(1), r_wg.index(1), kb, vb, pwb, t_wg, acc1, m1_i, l1_i, lo_m, m0_cur, N,
                    n0, sm_scale, inv_scale, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
                )
                if has_bias:
                    gl.thread_barrier()
                acc2, m2_i, l2_i = _ws_head_pass_s192_1ptr(
                    q_wg.index(2), r_wg.index(2), kb, vb, pwb, t_wg, acc2, m2_i, l2_i, lo_m, m0_cur, N,
                    n0, sm_scale, inv_scale, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
                )
                gl.thread_barrier()
        mbarrier.arrive(empty_bars.index(buf))

    m0_end = (2 * gl.program_id(0) + WG_ID) * BM
    if m0_end < N:
        h_end = gl.program_id(1) * GQA
        om = m0_end + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
        od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
        o_mask = (om < N)[:, None]
        sqn_eff = (H * HD) if Q_CONTIG else sqn
        sqh_eff = HD if Q_CONTIG else sqh
        out_base = om[:, None] * sqn_eff + h_end * sqh_eff + od[None, :]
        gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + sqh_eff), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + 2 * sqh_eff), (acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        if WRITE_LSE:
            offs_ml = m0_end + gl.arange(0, BM, layout=row_s)
            mask_ml = offs_ml < N
            lse_base = offs_ml * H + h_end
            gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 2), m2_i + gl.log(l2_i), mask=mask_ml)


@gluon.jit
def _ws_fwd_gqa3_pair_s192_ovlp(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, inv_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, SCALE_EIGHTH: gl.constexpr, Q_CONTIG: gl.constexpr,
    K_CONTIG: gl.constexpr, USE_EXP2: gl.constexpr,
):
    """12-warp Hopper WS GQA=3 pair s192 kernel with overlapped qk||t_a and pv||t_b (222.34 KiB SMEM)."""
    gl.static_assert(GQA == 3)
    gl.static_assert(BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = (
        32
        + (1 if WRITE_LSE else 0)
        + (2 if SCALE_EIGHTH else 0)
        + (4 if Q_CONTIG else 0)
        + (8 if IS_SLIDING else 0)
        + (16 if USE_EXP2 else 0)
    )
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_pair = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * GQA
    p0 = 2 * pid_pair
    p1 = p0 + 1
    m0 = p0 * BM
    m1 = p1 * BM
    n_tiles = gl.cdiv(N, BM)
    lo0 = gl.load(KVLO + p0)
    lo1 = gl.load(KVLO + gl.minimum(p1, n_tiles - 1))
    lo_all = gl.where(m1 < N, gl.minimum(lo0, lo1), lo0)
    hi_all = gl.where(m1 < N, gl.minimum(N, m1 + BM), gl.minimum(N, m0 + BM))

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 256, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_k = gl.allocate_shared_memory(gl.int64, [((H // GQA) << 1) | (1 if K_CONTIG else 0), 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(3):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m1, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m1, h_base + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, cfg_k, lo_all, hi_all, skn, skh)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo_all, hi_all, lo0, sqn, sqh, ssn, N, sm_scale, inv_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo_all, hi_all, lo1, sqn, sqh, ssn, N, sm_scale, inv_scale)
    gl.warp_specialize(
        [(_ws_producer_pair_gqa3_s192, p_args), (_ws_consumer_pair_gqa3_s192_ovlp, c0_args), (_ws_consumer_pair_gqa3_s192_ovlp, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _swizzle_gqa(GQA: gl.constexpr):
    pid0 = gl.program_id(0)
    pid1 = gl.program_id(1)
    num_m = gl.num_programs(0)
    lin = pid1 * num_m + pid0
    kv_span = num_m * GQA
    kvh = lin // kv_span
    rem = lin % kv_span
    pid_m = rem // GQA
    pid_h = kvh * GQA + (rem % GQA)
    return pid_m, pid_h, kvh


@gluon.jit
def _fwd_nw4_3cta_168_ab(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    LOG2E: gl.constexpr = 1.4426950408889634
    SM_SCALE: gl.constexpr = 0.125
    INV_SCALE: gl.constexpr = 8.0
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m, pid_h, kvh = _swizzle_gqa(GQA)
    m0 = pid_m * BM

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    _load_2d_smem(Q, q_smem, m0, pid_h, sqn, sqh, N, BM, HD, NW)
    _load_2d_smem(R, r_smem, m0, pid_h, srn, srh, N, BM, DR, NW)

    offs_m0 = m0 + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m_i = gl.load(SINK + (offs_m0 * ssn + pid_h), mask=mask_m0, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)

    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kv_col = kvh * skh

    kn0 = lo + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd0 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    cp.async_copy_global_to_shared(kv_smem.index(0), K + (kn0[:, None] * skn + kv_col + kd0[None, :]), mask=(kn0 < hi)[:, None])
    lag0 = m0 - lo + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pc0 = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    cp.async_copy_global_to_shared(pw_smem, PB + (lag0[:, None] * DR + pc0[None, :]), mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None])
    cp.commit_group()

    cp.async_copy_global_to_shared(kv_smem.index(1), V + (kn0[:, None] * skn + kv_col + kd0[None, :]), mask=(kn0 < hi)[:, None])
    cp.commit_group()

    for n0 in range(lo, hi, BN):
        step_idx = (n0 - lo) // BN
        k_slot = (2 * step_idx) % 3
        v_slot = (2 * step_idx + 1) % 3
        k_next = (2 * step_idx + 2) % 3
        nn = n0 + BN

        knn = nn + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        cp.async_copy_global_to_shared(kv_smem.index(k_next), K + (knn[:, None] * skn + kv_col + kd[None, :]), mask=(knn < hi)[:, None])
        cp.commit_group()

        cp.wait_group(2)
        fence_async_shared()
        gl.thread_barrier()

        need_mask = (n0 < lo_max) | (n0 > hi_lim)
        if ALL_BAND:
            t0 = warpgroup_mma(r_smem, pw_smem.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(0, BN, dim=1).store(t0)
            t1 = warpgroup_mma(r_smem, pw_smem.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(BN, BN, dim=1).store(t1)
            gl.thread_barrier()
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            acc_s = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True) * INV_SCALE
            qk = warpgroup_mma(q_smem, kv_smem.index(k_slot).permute([1, 0]), acc_s, use_acc=True) * SM_SCALE
        else:
            has_bias = n0 + BN > m0 - REL + 1
            acc_s = gl.zeros([BM, BN], gl.float32, mma_s)
            if has_bias:
                t0 = warpgroup_mma(r_smem, pw_smem.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(0, BN, dim=1).store(t0)
                t1 = warpgroup_mma(r_smem, pw_smem.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t1)
                gl.thread_barrier()
                view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True) * INV_SCALE
            qk = warpgroup_mma(q_smem, kv_smem.index(k_slot).permute([1, 0]), acc_s, use_acc=has_bias) * SM_SCALE

        if need_mask:
            om_m = m0 + gl.arange(0, BM, layout=row_s)
            hi_m = gl.where(om_m < N, om_m, -1)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))

        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp2((m_i - m_ij) * LOG2E)
        p = gl.exp2((qk - m_ij[:, None]) * LOG2E)
        l_i = l_i * alpha + gl.sum(p, 1)
        m_i = m_ij
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
        gl.thread_barrier()

        knn2 = (n0 + BN) + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd2 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        cp.async_copy_global_to_shared(kv_smem.index(k_slot), V + (knn2[:, None] * skn + kv_col + kd2[None, :]), mask=(knn2 < hi)[:, None])
        lagn = m0 - (n0 + BN) + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(pw_smem, PB + (lagn[:, None] * DR + pc[None, :]), mask=((lagn >= 0) & (lagn < REL) & ((n0 + BN) < hi))[:, None])
        cp.commit_group()

        cp.wait_group(2)
        fence_async_shared()
        gl.thread_barrier()

        acc = warpgroup_mma(p_bf16, kv_smem.index(v_slot), acc)
        gl.thread_barrier()

    cp.wait_group(0)
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    out = acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]
    gl.store(OUT + (om[:, None] * sqn + pid_h * sqh + od[None, :]), out.to(gl.bfloat16), mask=(om < N)[:, None])
    if WRITE_LSE:
        offs_ml = m0 + gl.arange(0, BM, layout=row_s)
        gl.store(LSE + (offs_ml * H + pid_h), m_i + gl.log(l_i), mask=offs_ml < N)


@gluon.jit
def _fwd_nw8_2pass_pipe_v3(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HP: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    RM: gl.constexpr = 2 * BM
    SM_SCALE: gl.constexpr = 0.125
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_hg = gl.program_id(1)
    h_base = pid_hg * HP
    kvh = h_base // GQA
    m0 = pid_m * BM

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qm = m0 + qa % BM
    qh_sub = qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    q_mask0 = (qm < N)[:, None]
    cp.async_copy_global_to_shared(q_smem.index(0), Q + (qm[:, None] * sqn + (h_base + qh_sub)[:, None] * sqh + qd[None, :]), mask=q_mask0)
    if HP == 4:
        cp.async_copy_global_to_shared(q_smem.index(1), Q + (qm[:, None] * sqn + (h_base + 2 + qh_sub)[:, None] * sqh + qd[None, :]), mask=q_mask0)
    else:
        cp.async_copy_global_to_shared(q_smem.index(1), Q + (qm[:, None] * sqn + (h_base + 2) * sqh + qd[None, :]), mask=((qm < N) & (qh_sub == 0))[:, None])

    ra = gl.arange(0, RM, layout=gl.SliceLayout(1, rl))
    rm = m0 + ra % BM
    rh_sub = ra // BM
    rd = gl.arange(0, DR, layout=gl.SliceLayout(0, rl))
    r_mask0 = (rm < N)[:, None]
    cp.async_copy_global_to_shared(r_smem.index(0), R + (rm[:, None] * srn + (h_base + rh_sub)[:, None] * srh + rd[None, :]), mask=r_mask0)
    if HP == 4:
        cp.async_copy_global_to_shared(r_smem.index(1), R + (rm[:, None] * srn + (h_base + 2 + rh_sub)[:, None] * srh + rd[None, :]), mask=r_mask0)
    else:
        cp.async_copy_global_to_shared(r_smem.index(1), R + (rm[:, None] * srn + (h_base + 2) * srh + rd[None, :]), mask=((rm < N) & (rh_sub == 0))[:, None])

    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q_smem.index(0), SM_SCALE, RM, HD, NW)
    _scale_q_smem_slot(q_smem.index(1), SM_SCALE, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    sa_init = gl.arange(0, RM, layout=row_s)
    offs_m_init = m0 + sa_init % BM
    sh_sub_init = sa_init // BM
    mask_m0_init = offs_m_init < N
    mask_m1_init = (offs_m_init < N) & (sh_sub_init == 0) if HP == 3 else mask_m0_init
    ds_m = gl.load(DS + offs_m_init, mask=mask_m0_init, other=N)
    lo_m = gl.maximum(ds_m, offs_m_init - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m_init * ssn + (h_base + sh_sub_init)), mask=mask_m0_init, other=0.0).to(gl.float32)
    s1_col = (h_base + 2) if HP == 3 else (h_base + 2 + sh_sub_init)
    m1_i = gl.load(SINK + (offs_m_init * ssn + s1_col), mask=mask_m1_init, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kv_col = kvh * skh

    for s in gl.static_range(NST - 1):
        ns = lo + s * BN
        kn = ns + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(s), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(s), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - ns + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(pw_smem.index(s), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (ns < hi))[:, None])
        cp.commit_group()

    for n0 in range(lo, hi, BN):
        step_idx = (n0 - lo) // BN
        buf = step_idx % NST
        nn = n0 + (NST - 1) * BN
        nxt = (step_idx + NST - 1) % NST
        kn = nn + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        off_kv = kn[:, None] * skn + kv_col + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=(kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=(kn < hi)[:, None])
        lag = m0 - nn + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        cp.async_copy_global_to_shared(pw_smem.index(nxt), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (nn < hi))[:, None])
        cp.commit_group()
        cp.wait_group(NST - 1)
        fence_async_shared()
        gl.thread_barrier()

        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        if ALL_BAND:
            t0 = warpgroup_mma(r_smem.index(0), pwb.permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t0)
            gl.thread_barrier()
            view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            bias0 = gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), bias0, use_acc=True, is_async=True)
            t1_tok = warpgroup_mma(r_smem.index(1), pwb.permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t), use_acc=False, is_async=True)
            qk0, t1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1_tok))
            t_smem.store(t1)
            gl.thread_barrier()
            view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            bias1 = gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            has_bias = n0 + BN > m0 - REL + 1
            bias1 = gl.zeros([RM, BN], gl.float32, mma_s)
            if has_bias:
                t0 = warpgroup_mma(r_smem.index(0), pwb.permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t), use_acc=False)
                t_smem.store(t0)
                gl.thread_barrier()
                view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias0 = gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), bias0, use_acc=True, is_async=True)
                t1_tok = warpgroup_mma(r_smem.index(1), pwb.permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t), use_acc=False, is_async=True)
                qk0, t1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1_tok))
                t_smem.store(t1)
                gl.thread_barrier()
                view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias1 = gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)

        if need_mask:
            sa_m = gl.arange(0, RM, layout=row_s)
            om_m = m0 + sa_m % BM
            hi_m0 = gl.where(om_m < N, om_m, -1)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            valid = (offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m0[:, None])
            qk0 = gl.where(valid, qk0, -float("inf"))

        use_acc1 = True if ALL_BAND else (n0 + BN > m0 - REL + 1)
        qk1_tok = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), bias1, use_acc=use_acc1, is_async=True)
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))

        if need_mask:
            sa_m1 = gl.arange(0, RM, layout=row_s)
            om_m1 = m0 + sa_m1 % BM
            m1_valid = (om_m1 < N) & ((sa_m1 // BM) == 0) if HP == 3 else (om_m1 < N)
            hi_m1 = gl.where(m1_valid, om_m1, -1)
            offs_n1 = n0 + gl.arange(0, BN, layout=col_s)
            valid1 = (offs_n1[None, :] >= lo_m[:, None]) & (offs_n1[None, :] <= hi_m1[:, None])
            qk1 = gl.where(valid1, qk1, -float("inf"))

        acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
        acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(acc0_tok, p0_bf16, acc1_tok, p1_bf16))
        gl.thread_barrier()

    cp.wait_group(0)
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    oh_sub = oa // BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om_mask0 = (om < N)[:, None]
    out0 = acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]
    gl.store(OUT + (om[:, None] * sqn + (h_base + oh_sub)[:, None] * sqh + od[None, :]), out0.to(gl.bfloat16), mask=om_mask0)
    out1 = acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]
    if HP == 4:
        gl.store(OUT + (om[:, None] * sqn + (h_base + 2 + oh_sub)[:, None] * sqh + od[None, :]), out1.to(gl.bfloat16), mask=om_mask0)
    else:
        gl.store(OUT + (om[:, None] * sqn + (h_base + 2) * sqh + od[None, :]), out1.to(gl.bfloat16), mask=((om < N) & (oh_sub == 0))[:, None])
    if WRITE_LSE:
        sa_e = gl.arange(0, RM, layout=row_s)
        offs_me = m0 + sa_e % BM
        sh_sube = sa_e // BM
        mask_me0 = offs_me < N
        gl.store(LSE + (offs_me * H + (h_base + sh_sube)), m0_i + gl.log(l0_i), mask=mask_me0)
        if HP == 4:
            gl.store(LSE + (offs_me * H + (h_base + 2 + sh_sube)), m1_i + gl.log(l1_i), mask=mask_me0)
        else:
            gl.store(LSE + (offs_me * H + (h_base + 2)), m1_i + gl.log(l1_i), mask=(offs_me < N) & (sh_sube == 0))


@gluon.jit
def _fwd_2cta_hp2_qscale(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr, PV0_EARLY: gl.constexpr,
):
    """2-CTA/SM (NW=4, 93.02 KiB SMEM <= 111 KiB, 0 B spill) HP=2 superpipelined Hopper kernel for GQA % 2 == 0."""
    NW: gl.constexpr = 4
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m, h_sub, kvh = _swizzle_hp2(GQA)
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    for s in gl.static_range(2):
        _load_2d_smem(Q, q_smem.index(s), m0, h_sub + s, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(s), m0, h_sub + s, srn, srh, N, BM, DR, NW)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    for s in gl.static_range(2):
        _scale_q_smem_slot(q_smem.index(s), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_m0 = m0 + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    sink_base = offs_m0 * ssn + h_sub
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    kv_col = kvh * skh
    kn0 = lo + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd0 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    m_init = (kn0 < hi)[:, None]
    cp.async_copy_global_to_shared(k_smem.index(0), K + (kn0[:, None] * skn + kv_col + kd0[None, :]), mask=m_init)
    cp.async_copy_global_to_shared(v_smem.index(0), V + (kn0[:, None] * skn + kv_col + kd0[None, :]), mask=m_init)
    pj0 = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pc0 = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    lag0 = m0 - lo + BN - pj0
    pm0 = (lag0 >= 0) & (lag0 < REL) & (lo < hi)
    cp.async_copy_global_to_shared(pw_smem.index(0), PB + (lag0[:, None] * DR + pc0[None, :]), mask=pm0[:, None])
    cp.commit_group()

    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        cur = step & 1
        nxt = 1 - cur
        n_next = n0 + BN

        kn = n_next + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        m_nxt = (kn < hi)[:, None]
        cp.async_copy_global_to_shared(k_smem.index(nxt), K + (kn[:, None] * skn + kv_col + kd[None, :]), mask=m_nxt)
        cp.async_copy_global_to_shared(v_smem.index(nxt), V + (kn[:, None] * skn + kv_col + kd[None, :]), mask=m_nxt)
        pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        lag_n = m0 - n_next + BN - pj
        pm_n = (lag_n >= 0) & (lag_n < REL) & (n_next < hi)
        cp.async_copy_global_to_shared(pw_smem.index(nxt), PB + (lag_n[:, None] * DR + pc[None, :]), mask=pm_n[:, None])
        cp.commit_group()

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        kb = k_smem.index(cur)
        vb = v_smem.index(cur)
        pwb = pw_smem.index(cur)
        has_bias = True if ALL_BAND else (n0 + BN > m0 - REL + 1)
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        if ALL_BAND:
            t0 = warpgroup_mma(r_smem.index(0), pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t0)
            gl.thread_barrier()
            v0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1_tok = warpgroup_mma(r_smem.index(1), pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False, is_async=True)
            qk0, t1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1_tok))
            t_smem.store(t1)
            gl.thread_barrier()
            v1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        else:
            as1 = gl.zeros([BM, BN], gl.float32, mma_s)
            if has_bias:
                t0 = warpgroup_mma(r_smem.index(0), pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
                t_smem.store(t0)
                gl.thread_barrier()
                v0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
                t1_tok = warpgroup_mma(r_smem.index(1), pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False, is_async=True)
                qk0, t1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1_tok))
                t_smem.store(t1)
                gl.thread_barrier()
                v1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)

        if need_mask:
            om0 = m0 + gl.arange(0, BM, layout=row_s)
            on0 = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk0, -float("inf"))

        qk1_tok = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), as1, use_acc=has_bias, is_async=True)
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        if PV0_EARLY:
            acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
        else:
            qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))

        if need_mask:
            om1 = m0 + gl.arange(0, BM, layout=row_s)
            on1 = n0 + gl.arange(0, BN, layout=col_s)
            qk1 = gl.where((on1[None, :] >= lo_m[:, None]) & (on1[None, :] <= gl.where(om1 < N, om1, -1)[:, None]), qk1, -float("inf"))

        if not PV0_EARLY:
            acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
        acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(acc0_tok, p0_bf16, acc1_tok, p1_bf16))
        gl.thread_barrier()

    cp.wait_group(0)
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h_sub * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0 + gl.arange(0, BM, layout=row_s)
        mask_ml = offs_ml < N
        lse_base = offs_ml * H + h_sub
        gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)


@gluon.jit
def _head_pass_2cta_gqa3_qs(
    q_h, r_h, kb, vb, pwb, t_smem, acc, m_i, l_i, lo_m, m0, N,
    n0, has_bias, need_mask,
    BM: gl.constexpr, BN: gl.constexpr, HD: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, USE_EXP2: gl.constexpr,
):
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    acc_s = gl.zeros([BM, BN], gl.float32, mma_s)
    if has_bias:
        t0 = warpgroup_mma(r_h, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(0, BN, dim=1).store(t0)
        t1 = warpgroup_mma(r_h, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(BN, BN, dim=1).store(t1)
        gl.thread_barrier()
        v0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        acc_s = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
    qk = warpgroup_mma(q_h, kb.permute([1, 0]), acc_s, use_acc=has_bias)

    if need_mask:
        om0 = m0 + gl.arange(0, BM, layout=row_s)
        on0 = n0 + gl.arange(0, BN, layout=col_s)
        qk = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk, -float("inf"))

    p_bf16, acc, m_i, l_i = _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
    acc = warpgroup_mma(p_bf16, vb, acc)
    return acc, m_i, l_i


@gluon.jit
def _fwd_2cta_gqa3_qscale(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    Q_CONTIG: gl.constexpr, K_CONTIG: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    """2-CTA/SM (NW=4, 103.02 KiB SMEM <= 111 KiB, 0 B spill) GQA=3 Hopper kernel for 300M."""
    NW: gl.constexpr = 4
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * 3
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    for s in gl.static_range(3):
        _load_2d_smem(Q, q_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, NW)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    for s in gl.static_range(3):
        _scale_q_smem_slot(q_smem.index(s), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_m0 = m0 + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    sink_base = offs_m0 * ssn + h_base
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    m2_i = gl.load(SINK + (sink_base + 2), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    l2_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    skn_init = ((H // GQA) * HD) if K_CONTIG else skn
    skh_init = HD if K_CONTIG else skh
    kn0 = lo + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd0 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    off_kv0 = kn0[:, None] * skn_init + pid_kv * skh_init + kd0[None, :]
    m_init = (kn0 < hi)[:, None]
    cp.async_copy_global_to_shared(k_smem.index(0), K + off_kv0, mask=m_init)
    cp.async_copy_global_to_shared(v_smem.index(0), V + off_kv0, mask=m_init)
    pj0 = gl.arange(0, BN, layout=gl.SliceLayout(1, pl))
    pc0 = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    lag0 = m0 - lo - pj0
    pb0 = PB + (lag0[:, None] * DR + pc0[None, :])
    cp.async_copy_global_to_shared(pw_smem.index(0).slice(0, BN, dim=0), pb0 + (BN * DR), mask=((lag0 + BN >= 0) & (lag0 + BN < REL) & (lo < hi))[:, None])
    cp.async_copy_global_to_shared(pw_smem.index(0).slice(BN, BN, dim=0), pb0, mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None])
    cp.commit_group()

    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        cur = step & 1
        nxt = 1 - cur
        n_next = n0 + BN
        m0_cur = gl.program_id(0) * BM

        kn = n_next + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        m_nxt = (kn < hi)[:, None]
        skn_eff = ((H // GQA) * HD) if K_CONTIG else skn
        skh_eff = HD if K_CONTIG else skh
        off_kv = kn[:, None] * skn_eff + gl.program_id(1) * skh_eff + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=m_nxt)
        cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=m_nxt)
        pj = gl.arange(0, BN, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        lag_lo = m0_cur - n_next - pj
        pb_lo = PB + (lag_lo[:, None] * DR + pc[None, :])
        pm_hi = (lag_lo + BN >= 0) & (lag_lo + BN < REL) & (n_next < hi)
        cp.async_copy_global_to_shared(pw_smem.index(nxt).slice(0, BN, dim=0), pb_lo + (BN * DR), mask=pm_hi[:, None])
        pm_lo = (lag_lo >= 0) & (lag_lo < REL) & (n_next < hi)
        cp.async_copy_global_to_shared(pw_smem.index(nxt).slice(BN, BN, dim=0), pb_lo, mask=pm_lo[:, None])
        cp.commit_group()

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        kb = k_smem.index(cur)
        vb = v_smem.index(cur)
        pwb = pw_smem.index(cur)
        has_bias = n0 + BN > m0_cur - REL + 1
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        acc0, m0_i, l0_i = _head_pass_2cta_gqa3_qs(q_smem.index(0), r_smem.index(0), kb, vb, pwb, t_smem, acc0, m0_i, l0_i, lo_m, m0_cur, N, n0, has_bias, need_mask, BM, BN, HD, LAGW, NW, USE_EXP2)
        if has_bias:
            gl.thread_barrier()
        acc1, m1_i, l1_i = _head_pass_2cta_gqa3_qs(q_smem.index(1), r_smem.index(1), kb, vb, pwb, t_smem, acc1, m1_i, l1_i, lo_m, m0_cur, N, n0, has_bias, need_mask, BM, BN, HD, LAGW, NW, USE_EXP2)
        if has_bias:
            gl.thread_barrier()
        acc2, m2_i, l2_i = _head_pass_2cta_gqa3_qs(q_smem.index(2), r_smem.index(2), kb, vb, pwb, t_smem, acc2, m2_i, l2_i, lo_m, m0_cur, N, n0, has_bias, need_mask, BM, BN, HD, LAGW, NW, USE_EXP2)
        gl.thread_barrier()

    cp.wait_group(0)
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    sqn_eff = (H * HD) if Q_CONTIG else sqn
    sqh_eff = HD if Q_CONTIG else sqh
    out_base = om[:, None] * sqn_eff + h_base * sqh_eff + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh_eff), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + 2 * sqh_eff), (acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0 + gl.arange(0, BM, layout=row_s)
        mask_ml = offs_ml < N
        lse_base = offs_ml * H + h_base
        gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 2), m2_i + gl.log(l2_i), mask=mask_ml)


@gluon.jit
def _fwd_nw8_2pass_xpipe(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HP: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    NW: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    """NW=8 RM=128 2-pass cross-step superpipelined Hopper kernel for HP=3 (300M) and HP=4 (130M/520M), 0 B spill."""
    gl.static_assert(BM == 64 and BN == 64 and NW == 8 and NST >= 3)
    gl.static_assert(HP == 3 or HP == 4)
    RM: gl.constexpr = 2 * BM
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_hg = gl.program_id(1)
    h_base = pid_hg * HP
    kvh = h_base // GQA
    m0 = pid_m * BM

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qm = m0 + qa % BM
    qh_sub = qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    q_mask0 = (qm < N)[:, None]
    cp.async_copy_global_to_shared(q_smem.index(0), Q + (qm[:, None] * sqn + (h_base + qh_sub)[:, None] * sqh + qd[None, :]), mask=q_mask0)
    if HP == 4:
        cp.async_copy_global_to_shared(q_smem.index(1), Q + (qm[:, None] * sqn + (h_base + 2 + qh_sub)[:, None] * sqh + qd[None, :]), mask=q_mask0)
    else:
        cp.async_copy_global_to_shared(q_smem.index(1), Q + (qm[:, None] * sqn + (h_base + 2) * sqh + qd[None, :]), mask=((qm < N) & (qh_sub == 0))[:, None])

    ra = gl.arange(0, RM, layout=gl.SliceLayout(1, rl))
    rm = m0 + ra % BM
    rh_sub = ra // BM
    rd = gl.arange(0, DR, layout=gl.SliceLayout(0, rl))
    r_mask0 = (rm < N)[:, None]
    cp.async_copy_global_to_shared(r_smem.index(0), R + (rm[:, None] * srn + (h_base + rh_sub)[:, None] * srh + rd[None, :]), mask=r_mask0)
    if HP == 4:
        cp.async_copy_global_to_shared(r_smem.index(1), R + (rm[:, None] * srn + (h_base + 2 + rh_sub)[:, None] * srh + rd[None, :]), mask=r_mask0)
    else:
        cp.async_copy_global_to_shared(r_smem.index(1), R + (rm[:, None] * srn + (h_base + 2) * srh + rd[None, :]), mask=((rm < N) & (rh_sub == 0))[:, None])

    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q_smem.index(0), 0.125, RM, HD, NW)
    _scale_q_smem_slot(q_smem.index(1), 0.125, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    sa_init = gl.arange(0, RM, layout=row_s)
    offs_m_init = m0 + sa_init % BM
    sh_sub_init = sa_init // BM
    mask_m0_init = offs_m_init < N
    mask_m1_init = (offs_m_init < N) & (sh_sub_init == 0) if HP == 3 else mask_m0_init
    ds_m = gl.load(DS + offs_m_init, mask=mask_m0_init, other=N)
    lo_m = gl.maximum(ds_m, offs_m_init - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m_init * ssn + (h_base + sh_sub_init)), mask=mask_m0_init, other=0.0).to(gl.float32)
    s1_col = (h_base + 2) if HP == 3 else (h_base + 2 + sh_sub_init)
    m1_i = gl.load(SINK + (offs_m_init * ssn + s1_col), mask=mask_m1_init, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kv_col = kvh * skh
    n_steps = gl.cdiv(hi - lo, BN)

    if ALL_BAND:
        if n_steps > 0:
            for s in gl.static_range(NST - 1):
                ns = lo + s * BN
                kn = ns + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
                kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
                off_kv = kn[:, None] * skn + kv_col + kd[None, :]
                cp.async_copy_global_to_shared(k_smem.index(s), K + off_kv, mask=(kn < hi)[:, None])
                cp.async_copy_global_to_shared(v_smem.index(s), V + off_kv, mask=(kn < hi)[:, None])
                lag = m0 - ns + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
                pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
                cp.async_copy_global_to_shared(pw_smem.index(s), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (ns < hi))[:, None])
                cp.commit_group()

            cp.wait_group(NST - 2)
            fence_async_shared()
            gl.thread_barrier()

            t0a_i = warpgroup_mma(r_smem.index(0), pw_smem.index(0).slice(0, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(0, BN, dim=1).store(t0a_i)
            t0b_i = warpgroup_mma(r_smem.index(0), pw_smem.index(0).slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(BN, BN, dim=1).store(t0b_i)
            gl.thread_barrier()
            v0_i = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            bias0 = gl.convert_layout(v0_i.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            for step in range(0, n_steps - 1):
                n0 = lo + step * BN
                buf = step % NST
                nn = n0 + (NST - 1) * BN
                nxt = (step + NST - 1) % NST
                kn = nn + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
                kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
                off_kv = kn[:, None] * skn + kv_col + kd[None, :]
                cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=(kn < hi)[:, None])
                cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=(kn < hi)[:, None])
                lag = m0 - nn + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
                pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
                cp.async_copy_global_to_shared(pw_smem.index(nxt), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (nn < hi))[:, None])
                cp.commit_group()

                kb = k_smem.index(buf)
                vb = v_smem.index(buf)
                pwb = pw_smem.index(buf)
                need_mask = (n0 < lo_max) | (n0 > hi_lim)

                qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), bias0, use_acc=True, is_async=True)
                t1a_tok = warpgroup_mma(r_smem.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
                t_smem.slice(0, BN, dim=1).store(t1a)
                if need_mask:
                    sa_m = gl.arange(0, RM, layout=row_s)
                    om_m = m0 + sa_m % BM
                    on0 = n0 + gl.arange(0, BN, layout=col_s)
                    qk0 = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(om_m < N, om_m, -1)[:, None]), qk0, -float("inf"))
                p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

                t1b_tok = warpgroup_mma(r_smem.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
                t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
                t_smem.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                qk1_tok = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), bias1, use_acc=True, is_async=True)
                acc0, _, qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16, qk1_tok))
                if need_mask:
                    sa_m1 = gl.arange(0, RM, layout=row_s)
                    om_m1 = m0 + sa_m1 % BM
                    m1_valid = (om_m1 < N) & ((sa_m1 // BM) == 0) if HP == 3 else (om_m1 < N)
                    on1 = n0 + gl.arange(0, BN, layout=col_s)
                    qk1 = gl.where((on1[None, :] >= lo_m[:, None]) & (on1[None, :] <= gl.where(m1_valid, om_m1, -1)[:, None]), qk1, -float("inf"))
                p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

                cp.wait_group(NST - 2)
                fence_async_shared()
                gl.thread_barrier()
                pwb_n = pw_smem.index((step + 1) % NST)
                t0a_n_tok = warpgroup_mma(r_smem.index(0), pwb_n.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                t0a_n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_n_tok,))
                t_smem.slice(0, BN, dim=1).store(t0a_n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                t0b_n = warpgroup_mma(r_smem.index(0), pwb_n.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t0b_n)
                gl.thread_barrier()
                v0_n = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias0 = gl.convert_layout(v0_n.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()

            last_step = n_steps - 1
            n0_l = lo + last_step * BN
            buf_l = last_step % NST
            kb_l = k_smem.index(buf_l)
            vb_l = v_smem.index(buf_l)
            pwb_l = pw_smem.index(buf_l)
            need_mask_l = (n0_l < lo_max) | (n0_l > hi_lim)

            qk0_tok_l = warpgroup_mma(q_smem.index(0), kb_l.permute([1, 0]), bias0, use_acc=True, is_async=True)
            t1a_tok_l = warpgroup_mma(r_smem.index(1), pwb_l.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0_l, t1a_l = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok_l, t1a_tok_l))
            t_smem.slice(0, BN, dim=1).store(t1a_l)
            if need_mask_l:
                sa_ml = gl.arange(0, RM, layout=row_s)
                om_ml = m0 + sa_ml % BM
                on0_l = n0_l + gl.arange(0, BN, layout=col_s)
                qk0_l = gl.where((on0_l[None, :] >= lo_m[:, None]) & (on0_l[None, :] <= gl.where(om_ml < N, om_ml, -1)[:, None]), qk0_l, -float("inf"))
            p0_l, acc0, m0_i, l0_i = _softmax_prep(qk0_l, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

            t1b_tok_l = warpgroup_mma(r_smem.index(1), pwb_l.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok_l = warpgroup_mma(p0_l, vb_l, acc0, is_async=True)
            t1b_l = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok_l,))
            t_smem.slice(BN, BN, dim=1).store(t1b_l)
            gl.thread_barrier()
            v1_l = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            bias1_l = gl.convert_layout(v1_l.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            qk1_tok_l = warpgroup_mma(q_smem.index(1), kb_l.permute([1, 0]), bias1_l, use_acc=True, is_async=True)
            acc0, _, qk1_l = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok_l, p0_l, qk1_tok_l))
            if need_mask_l:
                sa_m1l = gl.arange(0, RM, layout=row_s)
                om_m1l = m0 + sa_m1l % BM
                m1_valid_l = (om_m1l < N) & ((sa_m1l // BM) == 0) if HP == 3 else (om_m1l < N)
                on1_l = n0_l + gl.arange(0, BN, layout=col_s)
                qk1_l = gl.where((on1_l[None, :] >= lo_m[:, None]) & (on1_l[None, :] <= gl.where(m1_valid_l, om_m1l, -1)[:, None]), qk1_l, -float("inf"))
            p1_l, acc1, m1_i, l1_i = _softmax_prep(qk1_l, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1 = warpgroup_mma(p1_l, vb_l, acc1)
            cp.wait_group(0)
    else:
        for s in gl.static_range(NST - 1):
            ns = lo + s * BN
            kn = ns + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
            kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
            off_kv = kn[:, None] * skn + kv_col + kd[None, :]
            cp.async_copy_global_to_shared(k_smem.index(s), K + off_kv, mask=(kn < hi)[:, None])
            cp.async_copy_global_to_shared(v_smem.index(s), V + off_kv, mask=(kn < hi)[:, None])
            lag = m0 - ns + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
            pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
            cp.async_copy_global_to_shared(pw_smem.index(s), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (ns < hi))[:, None])
            cp.commit_group()

        for step in range(0, n_steps):
            n0 = lo + step * BN
            buf = step % NST
            nn = n0 + (NST - 1) * BN
            nxt = (step + NST - 1) % NST
            kn = nn + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
            kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
            off_kv = kn[:, None] * skn + kv_col + kd[None, :]
            cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=(kn < hi)[:, None])
            cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=(kn < hi)[:, None])
            lag = m0 - nn + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
            pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
            cp.async_copy_global_to_shared(pw_smem.index(nxt), PB + (lag[:, None] * DR + pc[None, :]), mask=((lag >= 0) & (lag < REL) & (nn < hi))[:, None])
            cp.commit_group()
            cp.wait_group(NST - 1)
            fence_async_shared()
            gl.thread_barrier()

            kb = k_smem.index(buf)
            vb = v_smem.index(buf)
            pwb = pw_smem.index(buf)
            has_bias = n0 + BN > m0 - REL + 1
            need_mask = (n0 < lo_max) | (n0 > hi_lim)
            bias1 = gl.zeros([RM, BN], gl.float32, mma_s)
            if has_bias:
                t0a = warpgroup_mma(r_smem.index(0), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(0, BN, dim=1).store(t0a)
                t0b = warpgroup_mma(r_smem.index(0), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t0b)
                gl.thread_barrier()
                view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias0_fb = gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), bias0_fb, use_acc=True, is_async=True)
                t1a_tok = warpgroup_mma(r_smem.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
                t_smem.slice(0, BN, dim=1).store(t1a)
                t1b = warpgroup_mma(r_smem.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias1 = gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)

            if need_mask:
                sa_m = gl.arange(0, RM, layout=row_s)
                om_m = m0 + sa_m % BM
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= gl.where(om_m < N, om_m, -1)[:, None]), qk0, -float("inf"))

            qk1_tok = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), bias1, use_acc=has_bias, is_async=True)
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if need_mask:
                sa_m1 = gl.arange(0, RM, layout=row_s)
                om_m1 = m0 + sa_m1 % BM
                m1_valid = (om_m1 < N) & ((sa_m1 // BM) == 0) if HP == 3 else (om_m1 < N)
                offs_n1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((offs_n1[None, :] >= lo_m[:, None]) & (offs_n1[None, :] <= gl.where(m1_valid, om_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(acc0_tok, p0_bf16, acc1_tok, p1_bf16))
            gl.thread_barrier()
        cp.wait_group(0)

    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    oh_sub = oa // BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om_mask0 = (om < N)[:, None]
    out0 = acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]
    gl.store(OUT + (om[:, None] * sqn + (h_base + oh_sub)[:, None] * sqh + od[None, :]), out0.to(gl.bfloat16), mask=om_mask0)
    out1 = acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]
    if HP == 4:
        gl.store(OUT + (om[:, None] * sqn + (h_base + 2 + oh_sub)[:, None] * sqh + od[None, :]), out1.to(gl.bfloat16), mask=om_mask0)
    else:
        gl.store(OUT + (om[:, None] * sqn + (h_base + 2) * sqh + od[None, :]), out1.to(gl.bfloat16), mask=((om < N) & (oh_sub == 0))[:, None])
    if WRITE_LSE:
        sa_e = gl.arange(0, RM, layout=row_s)
        offs_me = m0 + sa_e % BM
        sh_sube = sa_e // BM
        mask_me0 = offs_me < N
        gl.store(LSE + (offs_me * H + (h_base + sh_sube)), m0_i + gl.log(l0_i), mask=mask_me0)
        if HP == 4:
            gl.store(LSE + (offs_me * H + (h_base + 2 + sh_sube)), m1_i + gl.log(l1_i), mask=mask_me0)
        else:
            gl.store(LSE + (offs_me * H + (h_base + 2)), m1_i + gl.log(l1_i), mask=(offs_me < N) & (sh_sube == 0))


@gluon.jit
def _fwd_2cta_hp2_xpipe(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    """2-CTA/SM (NW=4, 93.02 KiB SMEM <= 113 KiB, 232 regs, 0 B spill) cross-step superpipelined HP=2 kernel."""
    NW: gl.constexpr = 4
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m, h_sub, kvh = _swizzle_hp2(GQA)
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    for s in gl.static_range(2):
        _load_2d_smem(Q, q_smem.index(s), m0, h_sub + s, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(s), m0, h_sub + s, srn, srh, N, BM, DR, NW)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    for s in gl.static_range(2):
        _scale_q_smem_slot(q_smem.index(s), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_m0 = m0 + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    sink_base = offs_m0 * ssn + h_sub
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    kv_col = kvh * skh
    n_steps = gl.cdiv(hi - lo, BN)
    if ALL_BAND:
        if n_steps > 0:
            kn0 = lo + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
            kd0 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
            m_init = (kn0 < hi)[:, None]
            cp.async_copy_global_to_shared(k_smem.index(0), K + (kn0[:, None] * skn + kv_col + kd0[None, :]), mask=m_init)
            cp.async_copy_global_to_shared(v_smem.index(0), V + (kn0[:, None] * skn + kv_col + kd0[None, :]), mask=m_init)
            pj0 = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
            pc0 = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
            lag0 = m0 - lo + BN - pj0
            pm0 = (lag0 >= 0) & (lag0 < REL) & (lo < hi)
            cp.async_copy_global_to_shared(pw_smem.index(0), PB + (lag0[:, None] * DR + pc0[None, :]), mask=pm0[:, None])
            cp.commit_group()
            cp.wait_group(0)
            fence_async_shared()
            gl.thread_barrier()

            t0a_i = warpgroup_mma(r_smem.index(0), pw_smem.index(0).slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(0, BN, dim=1).store(t0a_i)
            t0b_i = warpgroup_mma(r_smem.index(0), pw_smem.index(0).slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(BN, BN, dim=1).store(t0b_i)
            gl.thread_barrier()
            v0_i = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0_i.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            for step in range(0, n_steps - 1):
                n0 = lo + step * BN
                cur = step & 1
                nxt = 1 - cur
                n_next = n0 + BN
                kb = k_smem.index(cur)
                vb = v_smem.index(cur)
                pwb = pw_smem.index(cur)
                need_mask = (n0 < lo_max) | (n0 > hi_lim)

                kn = n_next + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
                kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
                m_nxt = (kn < hi)[:, None]
                cp.async_copy_global_to_shared(k_smem.index(nxt), K + (kn[:, None] * skn + kv_col + kd[None, :]), mask=m_nxt)
                cp.async_copy_global_to_shared(v_smem.index(nxt), V + (kn[:, None] * skn + kv_col + kd[None, :]), mask=m_nxt)
                pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
                pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
                lag_n = m0 - n_next + BN - pj
                pm_n = (lag_n >= 0) & (lag_n < REL) & (n_next < hi)
                cp.async_copy_global_to_shared(pw_smem.index(nxt), PB + (lag_n[:, None] * DR + pc[None, :]), mask=pm_n[:, None])
                cp.commit_group()

                qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
                t1a_tok = warpgroup_mma(r_smem.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
                t_smem.slice(0, BN, dim=1).store(t1a)
                if need_mask:
                    om0 = m0 + gl.arange(0, BM, layout=row_s)
                    on0 = n0 + gl.arange(0, BN, layout=col_s)
                    qk0 = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk0, -float("inf"))
                p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

                t1b_tok = warpgroup_mma(r_smem.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
                t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
                t_smem.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                v1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                qk1_tok = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), as1, use_acc=True, is_async=True)
                acc0, _, qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16, qk1_tok))
                if need_mask:
                    om1 = m0 + gl.arange(0, BM, layout=row_s)
                    on1 = n0 + gl.arange(0, BN, layout=col_s)
                    qk1 = gl.where((on1[None, :] >= lo_m[:, None]) & (on1[None, :] <= gl.where(om1 < N, om1, -1)[:, None]), qk1, -float("inf"))
                p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

                cp.wait_group(0)
                fence_async_shared()
                gl.thread_barrier()
                pwb_n = pw_smem.index(nxt)
                t0a_n_tok = warpgroup_mma(r_smem.index(0), pwb_n.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                t0a_n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_n_tok,))
                t_smem.slice(0, BN, dim=1).store(t0a_n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                t0b_n = warpgroup_mma(r_smem.index(0), pwb_n.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t0b_n)
                gl.thread_barrier()
                v0_n = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0 = gl.convert_layout(v0_n.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()

            last_step = n_steps - 1
            n0_l = lo + last_step * BN
            cur_l = last_step & 1
            kb_l = k_smem.index(cur_l)
            vb_l = v_smem.index(cur_l)
            pwb_l = pw_smem.index(cur_l)
            need_mask_l = (n0_l < lo_max) | (n0_l > hi_lim)

            qk0_tok_l = warpgroup_mma(q_smem.index(0), kb_l.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1a_tok_l = warpgroup_mma(r_smem.index(1), pwb_l.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0_l, t1a_l = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok_l, t1a_tok_l))
            t_smem.slice(0, BN, dim=1).store(t1a_l)
            if need_mask_l:
                om0_l = m0 + gl.arange(0, BM, layout=row_s)
                on0_l = n0_l + gl.arange(0, BN, layout=col_s)
                qk0_l = gl.where((on0_l[None, :] >= lo_m[:, None]) & (on0_l[None, :] <= gl.where(om0_l < N, om0_l, -1)[:, None]), qk0_l, -float("inf"))
            p0_l, acc0, m0_i, l0_i = _softmax_prep(qk0_l, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

            t1b_tok_l = warpgroup_mma(r_smem.index(1), pwb_l.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok_l = warpgroup_mma(p0_l, vb_l, acc0, is_async=True)
            t1b_l = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok_l,))
            t_smem.slice(BN, BN, dim=1).store(t1b_l)
            gl.thread_barrier()
            v1_l = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1_l = gl.convert_layout(v1_l.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            qk1_tok_l = warpgroup_mma(q_smem.index(1), kb_l.permute([1, 0]), as1_l, use_acc=True, is_async=True)
            acc0, _, qk1_l = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok_l, p0_l, qk1_tok_l))
            if need_mask_l:
                om1_l = m0 + gl.arange(0, BM, layout=row_s)
                on1_l = n0_l + gl.arange(0, BN, layout=col_s)
                qk1_l = gl.where((on1_l[None, :] >= lo_m[:, None]) & (on1_l[None, :] <= gl.where(om1_l < N, om1_l, -1)[:, None]), qk1_l, -float("inf"))
            p1_l, acc1, m1_i, l1_i = _softmax_prep(qk1_l, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1 = warpgroup_mma(p1_l, vb_l, acc1)
            gl.thread_barrier()
    else:
        kn0_f = lo + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd0_f = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        m_init_f = (kn0_f < hi)[:, None]
        cp.async_copy_global_to_shared(k_smem.index(0), K + (kn0_f[:, None] * skn + kv_col + kd0_f[None, :]), mask=m_init_f)
        cp.async_copy_global_to_shared(v_smem.index(0), V + (kn0_f[:, None] * skn + kv_col + kd0_f[None, :]), mask=m_init_f)
        pj0_f = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc0_f = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        lag0_f = m0 - lo + BN - pj0_f
        pm0_f = (lag0_f >= 0) & (lag0_f < REL) & (lo < hi)
        cp.async_copy_global_to_shared(pw_smem.index(0), PB + (lag0_f[:, None] * DR + pc0_f[None, :]), mask=pm0_f[:, None])
        cp.commit_group()

        for step in range(0, n_steps):
            n0 = lo + step * BN
            cur = step & 1
            nxt = 1 - cur
            n_next = n0 + BN

            kn_f = n_next + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
            kd_f = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
            m_nxt_f = (kn_f < hi)[:, None]
            cp.async_copy_global_to_shared(k_smem.index(nxt), K + (kn_f[:, None] * skn + kv_col + kd_f[None, :]), mask=m_nxt_f)
            cp.async_copy_global_to_shared(v_smem.index(nxt), V + (kn_f[:, None] * skn + kv_col + kd_f[None, :]), mask=m_nxt_f)
            pj_f = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
            pc_f = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
            lag_nf = m0 - n_next + BN - pj_f
            pm_nf = (lag_nf >= 0) & (lag_nf < REL) & (n_next < hi)
            cp.async_copy_global_to_shared(pw_smem.index(nxt), PB + (lag_nf[:, None] * DR + pc_f[None, :]), mask=pm_nf[:, None])
            cp.commit_group()

            cp.wait_group(1)
            fence_async_shared()
            gl.thread_barrier()

            kb = k_smem.index(cur)
            vb = v_smem.index(cur)
            pwb = pw_smem.index(cur)
            has_bias = n0 + BN > m0 - REL + 1
            need_mask = (n0 < lo_max) | (n0 > hi_lim)
            as1_f = gl.zeros([BM, BN], gl.float32, mma_s)
            if has_bias:
                t0a_f = warpgroup_mma(r_smem.index(0), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(0, BN, dim=1).store(t0a_f)
                t0b_f = warpgroup_mma(r_smem.index(0), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t0b_f)
                gl.thread_barrier()
                v0_f = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0_f = gl.convert_layout(v0_f.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()
                qk0_tok_f = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0_f, use_acc=True, is_async=True)
                t1a_tok_f = warpgroup_mma(r_smem.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk0, t1a_f = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok_f, t1a_tok_f))
                t_smem.slice(0, BN, dim=1).store(t1a_f)
                t1b_f = warpgroup_mma(r_smem.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t1b_f)
                gl.thread_barrier()
                v1_f = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as1_f = gl.convert_layout(v1_f.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)

            if need_mask:
                om0_f = m0 + gl.arange(0, BM, layout=row_s)
                on0_f = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0_f[None, :] >= lo_m[:, None]) & (on0_f[None, :] <= gl.where(om0_f < N, om0_f, -1)[:, None]), qk0, -float("inf"))

            qk1_tok_f = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), as1_f, use_acc=has_bias, is_async=True)
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            acc0_tok_f = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok_f,))
            if need_mask:
                om1_f = m0 + gl.arange(0, BM, layout=row_s)
                on1_f = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1_f[None, :] >= lo_m[:, None]) & (on1_f[None, :] <= gl.where(om1_f < N, om1_f, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1_tok_f = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(acc0_tok_f, p0_bf16, acc1_tok_f, p1_bf16))
            gl.thread_barrier()
        cp.wait_group(0)

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h_sub * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0 + gl.arange(0, BM, layout=row_s)
        mask_ml = offs_ml < N
        lse_base = offs_ml * H + h_sub
        gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)


@gluon.jit
def _fwd_2cta_gqa3_ovlp(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
    Q_CONTIG: gl.constexpr, K_CONTIG: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    """2-CTA/SM (NW=4, 103.02 KiB SMEM <= 113 KiB) GQA=3 Hopper kernel with overlapped qk||t_a and pv||t_b."""
    NW: gl.constexpr = 4
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    m0_init = gl.program_id(0) * BM
    h_init = gl.program_id(1) * 3
    lo = gl.load(KVLO + gl.program_id(0))
    hi = gl.minimum(N, m0_init + BM)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    for s in gl.static_range(3):
        _load_2d_smem(Q, q_smem.index(s), m0_init, h_init + s, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(s), m0_init, h_init + s, srn, srh, N, BM, DR, NW)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    for s in gl.static_range(3):
        _scale_q_smem_slot(q_smem.index(s), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_m0 = m0_init + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m = gl.load(DS + offs_m0, mask=mask_m0, other=1073741824)
    lo_m = gl.maximum(ds_m, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0_init + BM <= N, m0_init - BN, -BN - 1)

    sink_base = offs_m0 * ssn + h_init
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    m2_i = gl.load(SINK + (sink_base + 2), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    l2_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    skn_init = ((H // GQA) * HD) if K_CONTIG else skn
    skh_init = HD if K_CONTIG else skh
    kn0 = lo + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd0 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    off_kv0 = kn0[:, None] * skn_init + gl.program_id(1) * skh_init + kd0[None, :]
    m_init = (kn0 < hi)[:, None]
    cp.async_copy_global_to_shared(k_smem.index(0), K + off_kv0, mask=m_init)
    cp.async_copy_global_to_shared(v_smem.index(0), V + off_kv0, mask=m_init)
    pj0 = gl.arange(0, BN, layout=gl.SliceLayout(1, pl))
    pc0 = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    lag0 = m0_init - lo - pj0
    pb0 = PB + (lag0[:, None] * DR + pc0[None, :])
    cp.async_copy_global_to_shared(pw_smem.index(0).slice(0, BN, dim=0), pb0 + (BN * DR), mask=((lag0 + BN >= 0) & (lag0 + BN < REL) & (lo < hi))[:, None])
    cp.async_copy_global_to_shared(pw_smem.index(0).slice(BN, BN, dim=0), pb0, mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None])
    cp.commit_group()

    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        cur = step & 1
        nxt = 1 - cur
        n_next = n0 + BN
        m0_cur = gl.program_id(0) * BM

        kn = n_next + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        m_nxt = (kn < hi)[:, None]
        skn_eff = ((H // GQA) * HD) if K_CONTIG else skn
        skh_eff = HD if K_CONTIG else skh
        off_kv = kn[:, None] * skn_eff + gl.program_id(1) * skh_eff + kd[None, :]
        cp.async_copy_global_to_shared(k_smem.index(nxt), K + off_kv, mask=m_nxt)
        cp.async_copy_global_to_shared(v_smem.index(nxt), V + off_kv, mask=m_nxt)
        pj = gl.arange(0, BN, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
        lag_lo = m0_cur - n_next - pj
        pb_lo = PB + (lag_lo[:, None] * DR + pc[None, :])
        cp.async_copy_global_to_shared(pw_smem.index(nxt).slice(0, BN, dim=0), pb_lo + (BN * DR), mask=((lag_lo + BN >= 0) & (lag_lo + BN < REL) & (n_next < hi))[:, None])
        cp.async_copy_global_to_shared(pw_smem.index(nxt).slice(BN, BN, dim=0), pb_lo, mask=((lag_lo >= 0) & (lag_lo < REL) & (n_next < hi))[:, None])
        cp.commit_group()

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        kb = k_smem.index(cur)
        vb = v_smem.index(cur)
        pwb = pw_smem.index(cur)
        need_mask = (n0 < lo_max) | (n0 > hi_lim)

        if ALL_BAND:
            t0a = warpgroup_mma(r_smem.index(0), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(0, BN, dim=1).store(t0a)
            t0b = warpgroup_mma(r_smem.index(0), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(BN, BN, dim=1).store(t0b)
            gl.thread_barrier()
            v0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1a_tok = warpgroup_mma(r_smem.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
            t_smem.slice(0, BN, dim=1).store(t1a)
            p0_bf16, acc0, m0_i, l0_i = _gqa3_mask_softmax(qk0, acc0, m0_i, l0_i, lo_m, m0_cur, n0, need_mask, BM, BN, HD, NW, USE_EXP2)

            t1b_tok = warpgroup_mma(r_smem.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
            t_smem.slice(BN, BN, dim=1).store(t1b)
            gl.thread_barrier()
            acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))
            v1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk1_tok = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), as1, use_acc=True, is_async=True)
            t2a_tok = warpgroup_mma(r_smem.index(2), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk1, t2a = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok, t2a_tok))
            t_smem.slice(0, BN, dim=1).store(t2a)
            p1_bf16, acc1, m1_i, l1_i = _gqa3_mask_softmax(qk1, acc1, m1_i, l1_i, lo_m, m0_cur, n0, need_mask, BM, BN, HD, NW, USE_EXP2)

            t2b_tok = warpgroup_mma(r_smem.index(2), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            t2b = warpgroup_mma_wait(num_outstanding=1, deps=(t2b_tok,))
            t_smem.slice(BN, BN, dim=1).store(t2b)
            gl.thread_barrier()
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            v2 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as2 = gl.convert_layout(v2.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)

            qk2 = warpgroup_mma(q_smem.index(2), kb.permute([1, 0]), as2, use_acc=True)
            p2_bf16, acc2, m2_i, l2_i = _gqa3_mask_softmax(qk2, acc2, m2_i, l2_i, lo_m, m0_cur, n0, need_mask, BM, BN, HD, NW, USE_EXP2)
            acc2 = warpgroup_mma(p2_bf16, vb, acc2)
            gl.thread_barrier()
        else:
            has_bias = n0 + BN > m0_cur - REL + 1
            acc0, m0_i, l0_i = _head_pass_2cta_gqa3_qs(q_smem.index(0), r_smem.index(0), kb, vb, pwb, t_smem, acc0, m0_i, l0_i, lo_m, m0_cur, N, n0, has_bias, need_mask, BM, BN, HD, LAGW, NW, USE_EXP2)
            if has_bias:
                gl.thread_barrier()
            acc1, m1_i, l1_i = _head_pass_2cta_gqa3_qs(q_smem.index(1), r_smem.index(1), kb, vb, pwb, t_smem, acc1, m1_i, l1_i, lo_m, m0_cur, N, n0, has_bias, need_mask, BM, BN, HD, LAGW, NW, USE_EXP2)
            if has_bias:
                gl.thread_barrier()
            acc2, m2_i, l2_i = _head_pass_2cta_gqa3_qs(q_smem.index(2), r_smem.index(2), kb, vb, pwb, t_smem, acc2, m2_i, l2_i, lo_m, m0_cur, N, n0, has_bias, need_mask, BM, BN, HD, LAGW, NW, USE_EXP2)
            gl.thread_barrier()

    cp.wait_group(0)
    m0_end = gl.program_id(0) * BM
    h_end = gl.program_id(1) * 3
    om = m0_end + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    sqn_eff = (H * HD) if Q_CONTIG else sqn
    sqh_eff = HD if Q_CONTIG else sqh
    out_base = om[:, None] * sqn_eff + h_end * sqh_eff + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh_eff), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + 2 * sqh_eff), (acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0_end + gl.arange(0, BM, layout=row_s)
        mask_ml = offs_ml < N
        lse_base = offs_ml * H + h_end
        gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)
        gl.store(LSE + (lse_base + 2), m2_i + gl.log(l2_i), mask=mask_ml)


@gluon.jit
def _ws_consumer_1h_xpipe(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg,
    full_bars, empty_bars,
    cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, ssn, N,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_wg.shape[0]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    H: gl.constexpr = cfg_h.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 2) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    _scale_q_smem_slot(q_wg, 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0_p = gl.program_id(0) * BM
    h_idx_p = gl.program_id(1) * 3 + WG_ID
    offs_m0 = m0_p + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m0 = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m0 = gl.maximum(ds_m0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m0
    lo_max = gl.max(lo_m0, 0)
    hi_lim = gl.where(m0_p + BM <= N, m0_p - BN, -BN - 1)

    m_i = gl.load(SINK + (offs_m0 * ssn + h_idx_p), mask=mask_m0, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    if ALL_BAND and n_steps > 0:
        mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        ta_i = warpgroup_mma(r_wg, pw_smem.index(0).slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_wg.slice(0, BN, dim=1).store(ta_i)
        tb_i = warpgroup_mma(r_wg, pw_smem.index(0).slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_wg.slice(BN, BN, dim=1).store(tb_i)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        need_mask = (n0 < lo_max) | (n0 > hi_lim)
        if ALL_BAND:
            v_cur = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            acc_s = gl.convert_layout(v_cur.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk = warpgroup_mma(q_wg, kb.permute([1, 0]), acc_s, use_acc=True)
            if need_mask:
                m0_m = gl.program_id(0) * BM
                om0 = m0_m + gl.arange(0, BM, layout=row_s)
                dsm = gl.load(DS + om0, mask=(om0 < N), other=N)
                lom = gl.maximum(dsm, om0 - (WINDOW - 1))
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on0[None, :] >= lom[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pwb_n = pw_smem.index(next_buf)
                ta_n_tok = warpgroup_mma(r_wg, pwb_n.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv_tok = warpgroup_mma(p_bf16, vb, acc, is_async=True)
                ta_n = warpgroup_mma_wait(num_outstanding=1, deps=(ta_n_tok,))
                t_wg.slice(0, BN, dim=1).store(ta_n)
                acc, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok, p_bf16))
                tb_n = warpgroup_mma(r_wg, pwb_n.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(tb_n)
                gl.thread_barrier()
            else:
                acc = warpgroup_mma(p_bf16, vb, acc)
                gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))
        else:
            mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            pwb = pw_smem.index(buf)
            m0_g = gl.program_id(0) * BM
            has_bias = n0 + BN > m0_g - REL + 1
            if has_bias:
                ta = warpgroup_mma(r_wg, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(ta)
                tb = warpgroup_mma(r_wg, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(tb)
                gl.thread_barrier()
                vw = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s_fb = gl.convert_layout(vw.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                qk = warpgroup_mma(q_wg, kb.permute([1, 0]), acc_s_fb, use_acc=True)
                gl.thread_barrier()
            else:
                qk = warpgroup_mma(q_wg, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            if need_mask:
                om_f = m0_g + gl.arange(0, BM, layout=row_s)
                dsm_f = gl.load(DS + om_f, mask=(om_f < N), other=N)
                lom_f = gl.maximum(dsm_f, om_f - (WINDOW - 1)) if IS_SLIDING else dsm_f
                on_f = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on_f[None, :] >= lom_f[:, None]) & (on_f[None, :] <= gl.where(om_f < N, om_f, -1)[:, None]), qk, -float("inf"))
            p_f, acc, m_i, l_i = _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
            acc = warpgroup_mma(p_f, vb, acc)
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    m0_e = gl.program_id(0) * BM
    h_idx_e = gl.program_id(1) * 3 + WG_ID
    om = m0_e + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    gl.store(OUT + (om[:, None] * sqn + h_idx_e * sqh + od[None, :]), (acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0_e + gl.arange(0, BM, layout=row_s)
        gl.store(LSE + (offs_ml * H + h_idx_e), m_i + gl.log(l_i), mask=(offs_ml < N))


@gluon.jit
def _ws_fwd_gqa3_3wg_xpipe(
    Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(GQA == 3 and HD == 64)
    gl.static_assert(BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + (2 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * 3
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    q2_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    r2_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t2_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    cfg_wg2 = gl.allocate_shared_memory(gl.int64, [3, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=128)
        mbarrier.init(empty_bars.index(s), count=3)
    _load_2d_smem(Q, q0_smem, m0, h_base + 0, sqn, sqh, N, BM, HD, 4)
    _load_2d_smem(Q, q1_smem, m0, h_base + 1, sqn, sqh, N, BM, HD, 4)
    _load_2d_smem(Q, q2_smem, m0, h_base + 2, sqn, sqh, N, BM, HD, 4)
    _load_2d_smem(R, r0_smem, m0, h_base + 0, srn, srh, N, BM, DR, 4)
    _load_2d_smem(R, r1_smem, m0, h_base + 1, srn, srh, N, BM, DR, 4)
    _load_2d_smem(R, r2_smem, m0, h_base + 2, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, skn, skh)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, ssn, N)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, ssn, N)
    c2_args = (SINK, DS, OUT, LSE, q2_smem, r2_smem, k_smem, v_smem, pw_smem, t2_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg2, lo, hi, sqn, sqh, ssn, N)
    gl.warp_specialize(
        [(_ws_producer_gqa4, p_args),
         (_ws_consumer_1h_xpipe, c0_args),
         (_ws_consumer_1h_xpipe, c1_args),
         (_ws_consumer_1h_xpipe, c2_args)],
        worker_num_warps=[4, 4, 4],
        worker_num_regs=[160, 160, 160],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


def can_run_fwd64(q, k, r) -> bool:
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H % KV != 0:
        return False
    max_s = max(q.stride(0), k.stride(0), r.stride(0), H)
    return (N + 256) * max_s < (1 << 30)


def launch_nw8_2pass(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    hp: int, need_lse: bool = True, use_exp2: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = 64, 64, 8, 3
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_nw8_2pass[(triton.cdiv(N, BM), H // hp)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HP=hp, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_nw4_hp2(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = 64, 64, 4, 2
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_nw4_hp2[(triton.cdiv(N, BM), H // 2)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_nw4_multi(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    hp: int, nst: int, fuse_scale: bool, need_lse: bool = True, use_exp2: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    sm_scale = HD ** -0.5
    inv_scale = HD ** 0.5
    _fwd_nw4_multi[(triton.cdiv(N, BM), H // hp)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, sm_scale, inv_scale,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, HP=hp, NST=nst,
        FUSE_SCALE=fuse_scale, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_ws_gqa4(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if H // KV != 4 or rel_ext < 64 or rel_ext % 64 != 0 or (is_sliding and (window < 64 or window % 64 != 0)):
        raise ValueError("ws_gqa4 preconditions not met")
    BM, BN, NST = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa4[(triton.cdiv(N, BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


def launch_ws_gqa4_pipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, pv0_early: bool = True, nst: int = 5,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or H // KV != 4 or rel_ext < 64 or rel_ext % 64 != 0 or (is_sliding and (window < 64 or window % 64 != 0)):
        raise ValueError("ws_gqa4_pipe preconditions not met")
    BM, BN, NST = 64, 64, nst
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa4_pipe[(triton.cdiv(N, BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, PV0_EARLY=pv0_early, num_warps=4,
    )
    return out, lse


def launch_ws_gqa3_pair(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if H // KV != 3 or rel_ext < 64 or rel_ext % 64 != 0 or (is_sliding and (window < 64 or window % 64 != 0)):
        raise ValueError("ws_gqa3_pair preconditions not met")
    BM, BN, NST = 64, 64, 3
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    sm_scale = HD ** -0.5
    inv_scale = HD ** 0.5
    q_contig = (q.stride(1) == HD) and (q.stride(0) == H * HD)
    k_contig = (k.stride(1) == HD) and (k.stride(0) == KV * HD) and (v.stride(1) == HD) and (v.stride(0) == KV * HD)
    _ws_fwd_gqa3_pair[(triton.cdiv(N, 2 * BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, sm_scale, inv_scale,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST,
        WRITE_LSE=need_lse, SCALE_EIGHTH=(HD == 64), Q_CONTIG=q_contig, K_CONTIG=k_contig, USE_EXP2=use_exp2,
        num_warps=4,
    )
    return out, lse


def launch_ws_gqa3_pair_s192(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if H // KV != 3 or rel_ext < 64 or rel_ext % 64 != 0 or (is_sliding and (window < 64 or window % 64 != 0)):
        raise ValueError("ws_gqa3_pair_s192 preconditions not met")
    BM, BN, NST = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    sm_scale = HD ** -0.5
    inv_scale = HD ** 0.5
    q_contig = (q.stride(1) == HD) and (q.stride(0) == H * HD)
    k_contig = (k.stride(1) == HD) and (k.stride(0) == KV * HD) and (v.stride(1) == HD) and (v.stride(0) == KV * HD)
    _ws_fwd_gqa3_pair_s192[(triton.cdiv(N, 2 * BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, sm_scale, inv_scale,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST,
        WRITE_LSE=need_lse, SCALE_EIGHTH=(HD == 64), Q_CONTIG=q_contig, K_CONTIG=k_contig, USE_EXP2=use_exp2,
        num_warps=4,
    )
    return out, lse




def launch_nw8_2pass_pipe_v3(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    hp: int, need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = 64, 64, 8, 3
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_nw8_2pass_pipe_v3[(triton.cdiv(N, BM), H // hp)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HP=hp, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_nw4_3cta(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_nw4_3cta_168_ab[(triton.cdiv(N, BM), H)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


_SR08_PICK = {}


def _time_ms(fn, reps: int = 25) -> float:
    fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) / reps


def _rel_err(a: torch.Tensor, b: torch.Tensor):
    af, bf = a.float(), b.float()
    rms = ((af - bf).norm() / bf.norm().clamp_min(1e-12)).item()
    mx = ((af - bf).abs().max() / bf.abs().max().clamp_min(1e-12)).item()
    return rms, mx


def launch_2cta_hp2_qscale(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, pv0_early: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_2cta_hp2_qscale[(triton.cdiv(N, BM), H // 2)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, WRITE_LSE=need_lse, USE_EXP2=use_exp2, PV0_EARLY=pv0_early, num_warps=NW,
    )
    return out, lse


def launch_2cta_gqa3_qscale(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    q_contig = (q.stride(1) == HD) and (q.stride(0) == H * HD)
    k_contig = (k.stride(1) == HD) and (k.stride(0) == KV * HD) and (v.stride(1) == HD) and (v.stride(0) == KV * HD)
    _fwd_2cta_gqa3_qscale[(triton.cdiv(N, BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, Q_CONTIG=q_contig, K_CONTIG=k_contig,
        WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_ws_gqa4_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 5,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or H // KV != 4 or rel_ext < 64 or rel_ext % 64 != 0 or (is_sliding and (window < 64 or window % 64 != 0)):
        raise ValueError("ws_gqa4_xpipe preconditions not met")
    BM, BN, NST = 64, 64, nst
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa4_xpipe[(triton.cdiv(N, BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


def launch_ws_gqa3_3wg_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 4,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or H // KV != 3 or rel_ext < 64 or rel_ext % 64 != 0 or (is_sliding and (window < 64 or window % 64 != 0)):
        raise ValueError("ws_gqa3_3wg_xpipe preconditions not met")
    BM, BN, NST = 64, 64, nst
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa3_3wg_xpipe[(triton.cdiv(N, BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


def launch_ws_gqa3_pair_s192_ovlp(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if H // KV != 3 or rel_ext < 64 or rel_ext % 64 != 0 or (is_sliding and (window < 64 or window % 64 != 0)):
        raise ValueError("ws_gqa3_pair_s192_ovlp preconditions not met")
    BM, BN, NST = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    sm_scale = HD ** -0.5
    inv_scale = HD ** 0.5
    q_contig = (q.stride(1) == HD) and (q.stride(0) == H * HD)
    k_contig = (k.stride(1) == HD) and (k.stride(0) == KV * HD) and (v.stride(1) == HD) and (v.stride(0) == KV * HD)
    _ws_fwd_gqa3_pair_s192_ovlp[(triton.cdiv(N, 2 * BM), KV)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, sm_scale, inv_scale,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST,
        WRITE_LSE=need_lse, SCALE_EIGHTH=(HD == 64), Q_CONTIG=q_contig, K_CONTIG=k_contig, USE_EXP2=use_exp2,
        num_warps=4,
    )
    return out, lse


def launch_nw8_2pass_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    hp: int, need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = 64, 64, 8, 3
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_nw8_2pass_xpipe[(triton.cdiv(N, BM), H // hp)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HP=hp, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_2cta_hp2_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_2cta_hp2_xpipe[(triton.cdiv(N, BM), H // 2)](
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_2cta_gqa3_ovlp(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True,
):
    raise ValueError("2cta_gqa3_ovlp disabled due to local-memory spills on SM90a")


# ==============================================================================
# v7: 100% Pure Async-Proxy 2D Hopper TMA on [N, KV * 64] K/V + reversed PB
# ==============================================================================
_TMA_KV2D_LAYOUT = gl.NVMMASharedLayout(128, 16)
_TMA_PW_LAYOUT = gl.NVMMASharedLayout(32, 16)
_SR08_SYNTH_OK = {}


def can_use_tma_kv(
    k: torch.Tensor, v: torch.Tensor, rel_ext: int = 1024, min_rel: int = 128, dr: int = 16
) -> bool:
    """Verify CUDA driver 2D cuTensorMapEncodeTiled alignment & stride invariants on [N, KV, 64] + [REL, 16]."""
    if os.environ.get("SR08_TMA", "1") != "1":
        return False
    if not k.is_cuda or not v.is_cuda:
        return False
    if dr != 16 or rel_ext < min_rel or (rel_ext % 64) != 0 or rel_ext >= (1 << 30):
        return False
    if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
        return False
    n_tok, kv_h, hd = k.shape
    if n_tok < 64 or kv_h <= 0 or hd != 64 or (n_tok * kv_h * hd) >= (1 << 30):
        return False
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if (k.data_ptr() % 16) != 0 or (v.data_ptr() % 16) != 0:
        return False
    ks0, ks1, ks2 = k.stride()
    vs0, vs1, vs2 = v.stride()
    if ks2 != 1 or vs2 != 1 or ks1 != hd or vs1 != hd:
        return False
    if ks0 < kv_h * hd or (ks0 % 8) != 0 or vs0 < kv_h * hd or (vs0 % 8) != 0:
        return False
    return True


def _make_kvp_tma_descs(k: torch.Tensor, v: torch.Tensor, pb: torch.Tensor, pw_rows: int = 128, pb_is_rev: bool = False):
    n_tok, kv_h, hd = k.shape
    rel_ext, dr = pb.shape
    pb_rev = pb if pb_is_rev else pb.flip(0).contiguous()
    return (
        TensorDescriptor(k, [n_tok, kv_h * hd], [k.stride(0), 1], [64, 64], _TMA_KV2D_LAYOUT),
        TensorDescriptor(v, [n_tok, kv_h * hd], [v.stride(0), 1], [64, 64], _TMA_KV2D_LAYOUT),
        TensorDescriptor(pb_rev, [rel_ext, dr], [dr, 1], [pw_rows, 16], _TMA_PW_LAYOUT),
    )


@triton.jit
def _cast_flip_pb_bf16_k(P_ptr, Out_ptr, sp0, sp1, REL: tl.constexpr, DR: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    offs_r = pid * BR + tl.arange(0, BR)
    offs_d = tl.arange(0, DR)
    mask = offs_r < REL
    src_r = REL - 1 - offs_r
    vals = tl.load(P_ptr + src_r[:, None] * sp0 + offs_d[None, :] * sp1, mask=mask[:, None], other=0.0)
    tl.store(Out_ptr + offs_r[:, None] * DR + offs_d[None, :], vals.to(tl.bfloat16), mask=mask[:, None])


_IAF_MOD = None


def _prep_pb_rev_bf16(P: torch.Tensor) -> torch.Tensor:
    """Fused 1-pass cast+reverse `P [REL, DR]` (fp32 or bf16) -> contiguous `pb_rev [REL, DR]` (bf16)."""
    if _IAF_MOD is not None and hasattr(_IAF_MOD, "_prep_pb_rev_bf16"):
        return _IAF_MOD._prep_pb_rev_bf16(P)
    if P.ndim != 2 or P.numel() == 0:
        return P.flip(0).to(torch.bfloat16).contiguous()
    rel_ext, dr = P.shape
    if (not P.is_cuda) or dr != 16 or rel_ext <= 0:
        return P.flip(0).to(torch.bfloat16).contiguous()
    out = torch.empty((rel_ext, dr), dtype=torch.bfloat16, device=P.device)
    br = 256
    _cast_flip_pb_bf16_k[(triton.cdiv(rel_ext, br),)](
        P, out, P.stride(0), P.stride(1), REL=rel_ext, DR=dr, BR=br, num_warps=4, num_stages=1,
    )
    return out


@gluon.jit
def _ws_producer_kv_tma(
    K_DESC, V_DESC, P_DESC, k_smem, v_smem, pw_smem, full_bars, empty_bars,
    cfg_rel, lo, hi, m0, kv_col,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64)
    LAGW: gl.constexpr = pw_smem.shape[1]
    DR: gl.constexpr = pw_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)

    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        bar = full_bars.index(buf)
        mbarrier.expect(bar, KVP_BYTES)
        tma.async_copy_global_to_shared(K_DESC, [n0, kv_col], bar, k_smem.index(buf))
        tma.async_copy_global_to_shared(V_DESC, [n0, kv_col], bar, v_smem.index(buf))
        tma.async_copy_global_to_shared(P_DESC, [REL - 1 - (m0 - n0 + BN), 0], bar, pw_smem.index(buf))


@gluon.jit
def _ws_consumer_gqa4_tma_xpipe(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars,
    cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64)
    LAGW: gl.constexpr = pw_smem.shape[1]
    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = 4
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    q_fac = 0.125 if SCALE_EIGHTH else sm_scale
    _scale_q_smem_slot(q_wg.index(0), q_fac, BM, HD, NW)
    _scale_q_smem_slot(q_wg.index(1), q_fac, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0 = gl.program_id(0) * BM
    h_sub = gl.program_id(1) * GQA + WG_ID * 2
    offs_m0 = m0 + gl.arange(0, BM, layout=row_s)
    ds_m0 = gl.load(DS + offs_m0, mask=(offs_m0 < N), other=N)
    lo_m = gl.maximum(ds_m0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m0
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + h_sub), mask=(offs_m0 < N), other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m0 * ssn + h_sub + 1), mask=(offs_m0 < N), other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    if ALL_BAND and n_steps > 0:
        mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        pwb0 = pw_smem.index(0)
        t0a_i = warpgroup_mma(r_wg.index(0), pwb0.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_wg.slice(0, BN, dim=1).store(t0a_i)
        t0b_i = warpgroup_mma(r_wg.index(0), pwb0.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_wg.slice(BN, BN, dim=1).store(t0b_i)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        if ALL_BAND:
            v0 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1a_tok = warpgroup_mma(r_wg.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
            t_wg.slice(0, BN, dim=1).store(t1a)
            if (n0 < lo_max) | (n0 > hi_lim):
                om0 = m0 + gl.arange(0, BM, layout=row_s)
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk0, -float("inf"))
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

            t1b_tok = warpgroup_mma(r_wg.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
            t_wg.slice(BN, BN, dim=1).store(t1b)
            gl.thread_barrier()
            v1 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

            qk1 = warpgroup_mma(q_wg.index(1), kb.permute([1, 0]), as1, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                om1 = m0 + gl.arange(0, BM, layout=row_s)
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m[:, None]) & (on1[None, :] <= gl.where(om1 < N, om1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pw_next = pw_smem.index(next_buf)
                t0a_n_tok = warpgroup_mma(r_wg.index(0), pw_next.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                t0a_n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_n_tok,))
                t_wg.slice(0, BN, dim=1).store(t0a_n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                t0b_n = warpgroup_mma(r_wg.index(0), pw_next.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t0b_n)
                gl.thread_barrier()
            else:
                acc1 = warpgroup_mma(p1_bf16, vb, acc1)
                gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))
        else:
            mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            has_bias = n0 + BN > m0 - REL + 1
            need_mask = (n0 < lo_max) | (n0 > hi_lim)
            acc_s1 = gl.zeros([BM, BN], gl.float32, mma_s)
            if has_bias:
                t0a = warpgroup_mma(r_wg.index(0), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(t0a)
                t0b = warpgroup_mma(r_wg.index(0), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t0b)
                gl.thread_barrier()
                view0 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s0_fb = gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                qk0 = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), acc_s0_fb, use_acc=True)
                gl.thread_barrier()
                t1a = warpgroup_mma(r_wg.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(t1a)
                t1b = warpgroup_mma(r_wg.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(t1b)
                gl.thread_barrier()
                view1 = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s1 = gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q_wg.index(0), kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            if need_mask:
                om_m = m0 + gl.arange(0, BM, layout=row_s)
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= gl.where(om_m < N, om_m, -1)[:, None]), qk0, -float("inf"))
            qk1_tok = warpgroup_mma(q_wg.index(1), kb.permute([1, 0]), acc_s1, use_acc=has_bias, is_async=True)
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if need_mask:
                om_m1 = m0 + gl.arange(0, BM, layout=row_s)
                offs_n1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((offs_n1[None, :] >= lo_m[:, None]) & (offs_n1[None, :] <= gl.where(om_m1 < N, om_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16, pv1_tok, p1_bf16))
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h_sub * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        offs_ml = m0 + gl.arange(0, BM, layout=row_s)
        mask_ml = offs_ml < N
        gl.store(LSE + (offs_ml * H + h_sub), m0_i + gl.log(l0_i), mask=mask_ml)
        gl.store(LSE + (offs_ml * H + h_sub + 1), m1_i + gl.log(l1_i), mask=mask_ml)


@gluon.jit
def _ws_fwd_gqa4_tma_xpipe(
    Q, K_DESC, V_DESC, P_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(GQA == 4 and HD == 64 and BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + 2 + (4 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM
    h_base = pid_kv * GQA
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(2):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m0, h_base + 2 + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m0, h_base + 2 + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P_DESC, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, pid_kv * HD)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, ssn, N, sm_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_kv_tma, p_args),
         (_ws_consumer_gqa4_tma_xpipe, c0_args),
         (_ws_consumer_gqa4_tma_xpipe, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _ws_consumer_gqa3_1h_tma_xpipe(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars,
    cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_wg.shape[0]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64)
    LAGW: gl.constexpr = pw_smem.shape[1]
    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = 3
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    q_fac = 0.125 if SCALE_EIGHTH else sm_scale
    _scale_q_smem_slot(q_wg, q_fac, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0_p = gl.program_id(0) * BM
    h_p = gl.program_id(1) * GQA + WG_ID
    offs_m0 = m0_p + gl.arange(0, BM, layout=row_s)
    ds_m0 = gl.load(DS + offs_m0, mask=(offs_m0 < N), other=N)
    lo_max = gl.max(gl.maximum(ds_m0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m0, 0)
    hi_lim = gl.where(m0_p + BM <= N, m0_p - BN, -BN - 1)

    m_i = gl.load(SINK + (offs_m0 * ssn + h_p), mask=(offs_m0 < N), other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    if ALL_BAND and n_steps > 0:
        mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        pwb0 = pw_smem.index(0)
        ta0 = warpgroup_mma(r_wg, pwb0.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_wg.slice(0, BN, dim=1).store(ta0)
        tb0 = warpgroup_mma(r_wg, pwb0.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_wg.slice(BN, BN, dim=1).store(tb0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        if ALL_BAND:
            vw = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as_m = gl.convert_layout(vw.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk = warpgroup_mma(q_wg, kb.permute([1, 0]), as_m, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                m0_c = gl.program_id(0) * BM
                om = m0_c + gl.arange(0, BM, layout=row_s)
                dm = gl.load(DS + om, mask=(om < N), other=N)
                lm = gl.maximum(dm, om - (WINDOW - 1))
                on = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on[None, :] >= lm[:, None]) & (on[None, :] <= gl.where(om < N, om, -1)[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pw_next = pw_smem.index(next_buf)
                tan_tok = warpgroup_mma(r_wg, pw_next.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv_tok = warpgroup_mma(p_bf16, vb, acc, is_async=True)
                tan = warpgroup_mma_wait(num_outstanding=1, deps=(tan_tok,))
                t_wg.slice(0, BN, dim=1).store(tan)
                acc, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok, p_bf16))
                tbn = warpgroup_mma(r_wg, pw_next.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(tbn)
                gl.thread_barrier()
            else:
                acc = warpgroup_mma(p_bf16, vb, acc)
                gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))
        else:
            mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            m0_g = gl.program_id(0) * BM
            if n0 + BN > m0_g - REL + 1:
                ta = warpgroup_mma(r_wg, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(0, BN, dim=1).store(ta)
                tb = warpgroup_mma(r_wg, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_wg.slice(BN, BN, dim=1).store(tb)
                gl.thread_barrier()
                vw_f = t_wg._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as_f = gl.convert_layout(vw_f.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                qk = warpgroup_mma(q_wg, kb.permute([1, 0]), as_f, use_acc=True)
                gl.thread_barrier()
            else:
                qk = warpgroup_mma(q_wg, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            if (n0 < lo_max) | (n0 > hi_lim):
                om_f = m0_g + gl.arange(0, BM, layout=row_s)
                dm_f = gl.load(DS + om_f, mask=(om_f < N), other=N)
                lm_f = gl.maximum(dm_f, om_f - (WINDOW - 1)) if IS_SLIDING else dm_f
                on_f = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on_f[None, :] >= lm_f[:, None]) & (on_f[None, :] <= gl.where(om_f < N, om_f, -1)[:, None]), qk, -float("inf"))
            p_f, acc, m_i, l_i = _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
            acc = warpgroup_mma(p_f, vb, acc)
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    m0_e = gl.program_id(0) * BM
    h_e = gl.program_id(1) * GQA + WG_ID
    om_e = m0_e + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od_e = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + (om_e[:, None] * sqn + h_e * sqh + od_e[None, :]), (acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=(om_e < N)[:, None])
    if WRITE_LSE:
        offs_ml = m0_e + gl.arange(0, BM, layout=row_s)
        gl.store(LSE + (offs_ml * H + h_e), m_i + gl.log(l_i), mask=(offs_ml < N))


@gluon.jit
def _ws_fwd_gqa3_3wg_tma_xpipe(
    Q, K_DESC, V_DESC, P_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    gl.static_assert(GQA == 3 and HD == 64 and BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + 2 + (4 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM
    h_base = pid_kv * 3
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    q2_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    r2_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t2_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    cfg_wg2 = gl.allocate_shared_memory(gl.int64, [3, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=3)
    _load_2d_smem(Q, q0_smem, m0, h_base + 0, sqn, sqh, N, BM, HD, 4)
    _load_2d_smem(Q, q1_smem, m0, h_base + 1, sqn, sqh, N, BM, HD, 4)
    _load_2d_smem(Q, q2_smem, m0, h_base + 2, sqn, sqh, N, BM, HD, 4)
    _load_2d_smem(R, r0_smem, m0, h_base + 0, srn, srh, N, BM, DR, 4)
    _load_2d_smem(R, r1_smem, m0, h_base + 1, srn, srh, N, BM, DR, 4)
    _load_2d_smem(R, r2_smem, m0, h_base + 2, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P_DESC, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, pid_kv * HD)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, ssn, N, sm_scale)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, ssn, N, sm_scale)
    c2_args = (SINK, DS, OUT, LSE, q2_smem, r2_smem, k_smem, v_smem, pw_smem, t2_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg2, lo, hi, sqn, sqh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_kv_tma, p_args),
         (_ws_consumer_gqa3_1h_tma_xpipe, c0_args),
         (_ws_consumer_gqa3_1h_tma_xpipe, c1_args),
         (_ws_consumer_gqa3_1h_tma_xpipe, c2_args)],
        worker_num_warps=[4, 4, 4],
        worker_num_regs=[160, 160, 160],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _ws_producer_pair_s256_tma(
    K_DESC, V_DESC, P_DESC, k_smem, v_smem, pw_smem, full_bars, empty_bars,
    cfg_rel, lo_all, hi_all, m0, kv_col,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    PW_ROWS: gl.constexpr = pw_smem.shape[1]
    gl.static_assert(BN == 64 and HD == 64 and PW_ROWS == 256)
    DR: gl.constexpr = pw_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + PW_ROWS * DR)

    n_steps = gl.cdiv(hi_all - lo_all, BN)
    for step in range(0, n_steps):
        n0 = lo_all + step * BN
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        bar = full_bars.index(buf)
        mbarrier.expect(bar, KVP_BYTES)
        tma.async_copy_global_to_shared(K_DESC, [n0, kv_col], bar, k_smem.index(buf))
        tma.async_copy_global_to_shared(V_DESC, [n0, kv_col], bar, v_smem.index(buf))
        tma.async_copy_global_to_shared(P_DESC, [REL - 1 - (m0 - n0 + 2 * BN), 0], bar, pw_smem.index(buf))


@gluon.jit
def _ws_consumer_pair_s256_tma(
    SINK, DS, OUT, LSE,
    q_wg, r_wg, k_smem, v_smem, pw_smem, t_wg, full_bars, empty_bars,
    cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo_all, hi_all, lo_wg, sqn, sqh, ssn, N,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_wg.shape[1]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64)
    LAGW: gl.constexpr = 128
    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = 3
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    Q_CONTIG: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 16) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    PW_OFF: gl.constexpr = 1 if WG_ID == 0 else 0

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)

    if SCALE_EIGHTH:
        for s in gl.static_range(3):
            _scale_q_smem_slot(q_wg.index(s), 0.125, BM, HD, NW)
        gl.thread_barrier()
        fence_async_shared()

    m0_init = (2 * gl.program_id(0) + WG_ID) * BM
    h_init = gl.program_id(1) * GQA
    offs_m0 = m0_init + gl.arange(0, BM, layout=row_s)
    mask_m0 = offs_m0 < N
    ds_m0 = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    lo_m = gl.maximum(ds_m0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m0
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0_init + BM <= N, m0_init - BN, -BN - 1)
    hi_wg = gl.where(m0_init < N, gl.minimum(N, m0_init + BM), -1)

    sink_base = offs_m0 * ssn + h_init
    m0_i = gl.load(SINK + sink_base, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (sink_base + 1), mask=mask_m0, other=0.0).to(gl.float32)
    m2_i = gl.load(SINK + (sink_base + 2), mask=mask_m0, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    l2_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi_all - lo_all, BN)
    for step in range(0, n_steps):
        n0 = lo_all + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        if (n0 >= lo_wg) & (n0 < hi_wg):
            m0_cur = (2 * gl.program_id(0) + WG_ID) * BM
            kb = k_smem.index(buf)
            vb = v_smem.index(buf)
            pwb = pw_smem.index(buf)
            has_bias = n0 + BN > m0_cur - REL + 1
            need_mask = (n0 < lo_max) | (n0 > hi_lim)

            acc0, m0_i, l0_i = _ws_head_pass_s192_1ptr(
                q_wg.index(0), r_wg.index(0), kb, vb, pwb, t_wg, acc0, m0_i, l0_i, lo_m, m0_cur, N,
                n0, 0.125, 8.0, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            if has_bias:
                gl.thread_barrier()
            acc1, m1_i, l1_i = _ws_head_pass_s192_1ptr(
                q_wg.index(1), r_wg.index(1), kb, vb, pwb, t_wg, acc1, m1_i, l1_i, lo_m, m0_cur, N,
                n0, 0.125, 8.0, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            if has_bias:
                gl.thread_barrier()
            acc2, m2_i, l2_i = _ws_head_pass_s192_1ptr(
                q_wg.index(2), r_wg.index(2), kb, vb, pwb, t_wg, acc2, m2_i, l2_i, lo_m, m0_cur, N,
                n0, 0.125, 8.0, has_bias, need_mask, PW_OFF, BM, BN, HD, LAGW, NW, SCALE_EIGHTH, USE_EXP2,
            )
            gl.thread_barrier()
        mbarrier.arrive(empty_bars.index(buf))

    m0_end = (2 * gl.program_id(0) + WG_ID) * BM
    if m0_end < N:
        h_end = gl.program_id(1) * GQA
        om = m0_end + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
        od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
        o_mask = (om < N)[:, None]
        sqn_eff = (H * HD) if Q_CONTIG else sqn
        sqh_eff = HD if Q_CONTIG else sqh
        out_base = om[:, None] * sqn_eff + h_end * sqh_eff + od[None, :]
        gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + sqh_eff), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        gl.store(OUT + (out_base + 2 * sqh_eff), (acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
        if WRITE_LSE:
            offs_ml = m0_end + gl.arange(0, BM, layout=row_s)
            mask_ml = offs_ml < N
            lse_base = offs_ml * H + h_end
            gl.store(LSE + lse_base, m0_i + gl.log(l0_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 1), m1_i + gl.log(l1_i), mask=mask_ml)
            gl.store(LSE + (lse_base + 2), m2_i + gl.log(l2_i), mask=mask_ml)


@gluon.jit
def _ws_fwd_gqa3_pair_tma_s192(
    Q, K_DESC, V_DESC, P_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale, inv_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, SCALE_EIGHTH: gl.constexpr, Q_CONTIG: gl.constexpr,
    USE_EXP2: gl.constexpr,
):
    gl.static_assert(GQA == 3 and HD == 64 and BM == 64 and BN == 64)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    FLAGS: gl.constexpr = 32 + (1 if WRITE_LSE else 0) + (2 if SCALE_EIGHTH else 0) + (4 if Q_CONTIG else 0) + (8 if IS_SLIDING else 0) + (16 if USE_EXP2 else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_pair = gl.program_id(0)
    pid_kv = gl.program_id(1)
    h_base = pid_kv * GQA
    p0 = 2 * pid_pair
    p1 = p0 + 1
    m0 = p0 * BM
    m1 = p1 * BM
    n_tiles = gl.cdiv(N, BM)
    lo0 = gl.load(KVLO + p0)
    lo1 = gl.load(KVLO + gl.minimum(p1, n_tiles - 1))
    lo_all = gl.where(m1 < N, gl.minimum(lo0, lo1), lo0)
    hi_all = gl.where(m1 < N, gl.minimum(N, m1 + BM), gl.minimum(N, m0 + BM))

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r0_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    r1_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 256, DR], P_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    for s in gl.static_range(3):
        _load_2d_smem(Q, q0_smem.index(s), m0, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r0_smem.index(s), m0, h_base + s, srn, srh, N, BM, DR, 4)
        _load_2d_smem(Q, q1_smem.index(s), m1, h_base + s, sqn, sqh, N, BM, HD, 4)
        _load_2d_smem(R, r1_smem.index(s), m1, h_base + s, srn, srh, N, BM, DR, 4)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P_DESC, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo_all, hi_all, m0, pid_kv * HD)
    c0_args = (SINK, DS, OUT, LSE, q0_smem, r0_smem, k_smem, v_smem, pw_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo_all, hi_all, lo0, sqn, sqh, ssn, N)
    c1_args = (SINK, DS, OUT, LSE, q1_smem, r1_smem, k_smem, v_smem, pw_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo_all, hi_all, lo1, sqn, sqh, ssn, N)
    gl.warp_specialize(
        [(_ws_producer_pair_s256_tma, p_args),
         (_ws_consumer_pair_s256_tma, c0_args),
         (_ws_consumer_pair_s256_tma, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _issue_kv_pw_tma_nkh(
    K_DESC, V_DESC, P_DESC, k_slot, v_slot, pw_slot, bar, kv_col, m0, n_pos,
    REL: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
):
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)
    mbarrier.expect(bar, KVP_BYTES)
    tma.async_copy_global_to_shared(K_DESC, [n_pos, kv_col], bar, k_slot)
    tma.async_copy_global_to_shared(V_DESC, [n_pos, kv_col], bar, v_slot)
    tma.async_copy_global_to_shared(P_DESC, [REL - 1 - (m0 - n_pos + BN), 0], bar, pw_slot)


@gluon.jit
def _hp2_tma_head_step(
    q_slot, r_slot, kb, vb, pwb, t_smem, DS, acc, m_i, l_i,
    m0, N, n0, has_bias, need_mask,
    IS_SLIDING: gl.constexpr, WINDOW: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, HD: gl.constexpr, LAGW: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    if has_bias:
        ta = warpgroup_mma(r_slot, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(0, BN, dim=1).store(ta)
        tb = warpgroup_mma(r_slot, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(BN, BN, dim=1).store(tb)
        gl.thread_barrier()
        vw = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as_m = gl.convert_layout(vw.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        qk = warpgroup_mma(q_slot, kb.permute([1, 0]), as_m, use_acc=True)
        gl.thread_barrier()
    else:
        qk = warpgroup_mma(q_slot, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
    if need_mask:
        om = m0 + gl.arange(0, BM, layout=row_s)
        ds = gl.load(DS + om, mask=(om < N), other=N)
        lm = gl.maximum(ds, om - (WINDOW - 1)) if IS_SLIDING else ds
        on = n0 + gl.arange(0, BN, layout=col_s)
        qk = gl.where((on[None, :] >= lm[:, None]) & (on[None, :] <= gl.where(om < N, om, -1)[:, None]), qk, -float("inf"))
    p_bf16, acc, m_i, l_i = _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
    acc = warpgroup_mma(p_bf16, vb, acc)
    return acc, m_i, l_i


@gluon.jit
def _fwd_2cta_hp2_tma_xpipe(
    Q, K_DESC, V_DESC, P_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    gl.static_assert(GQA % 2 == 0 and HD == 64 and BM == 64 and BN == 64)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    GROUP_M: gl.constexpr = 8
    raw_a = gl.program_id(0)
    raw_b = gl.program_id(1)
    num_m = gl.num_programs(0)
    gid = raw_a // GROUP_M
    first_m = gid * GROUP_M
    gsz = gl.minimum(num_m - first_m, GROUP_M)
    lin = raw_b * gsz + (raw_a - first_m)
    pid_m = first_m + (lin % gsz)
    pid_hp = lin // gsz
    pid_kv = pid_hp // (GQA // 2)

    m0 = pid_m * BM
    h0 = pid_hp * 2
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    for h_i in gl.static_range(2):
        _load_2d_smem(Q, q_smem.index(h_i), m0, h0 + h_i, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(h_i), m0, h0 + h_i, srn, srh, N, BM, DR, NW)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q_smem.index(0), 0.125, BM, HD, NW)
    _scale_q_smem_slot(q_smem.index(1), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_max = gl.max(gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m * ssn + h0), mask=mask_m, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m * ssn + h0 + 1), mask=mask_m, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    kv_col = pid_kv * HD
    for s in gl.static_range(NST):
        if s < n_steps:
            _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(s), v_smem.index(s), pw_smem.index(s), bars.index(s), kv_col, m0, lo + s * BN, REL, BN, LAGW, HD, DR)

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        pwb0 = pw_smem.index(0)
        t0a_i = warpgroup_mma(r_smem.index(0), pwb0.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(0, BN, dim=1).store(t0a_i)
        t0b_i = warpgroup_mma(r_smem.index(0), pwb0.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(BN, BN, dim=1).store(t0b_i)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        if ALL_BAND:
            v0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1a_tok = warpgroup_mma(r_smem.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
            t_smem.slice(0, BN, dim=1).store(t1a)
            if (n0 < lo_max) | (n0 > hi_lim):
                om0 = m0 + gl.arange(0, BM, layout=row_s)
                dm0 = gl.load(DS + om0, mask=(om0 < N), other=N)
                lm0 = gl.maximum(dm0, om0 - (WINDOW - 1))
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0[None, :] >= lm0[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk0, -float("inf"))
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

            t1b_tok = warpgroup_mma(r_smem.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
            t_smem.slice(BN, BN, dim=1).store(t1b)
            gl.thread_barrier()
            v1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

            qk1 = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), as1, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                om1 = m0 + gl.arange(0, BM, layout=row_s)
                dm1 = gl.load(DS + om1, mask=(om1 < N), other=N)
                lm1 = gl.maximum(dm1, om1 - (WINDOW - 1))
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lm1[:, None]) & (on1[None, :] <= gl.where(om1 < N, om1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pw_next = pw_smem.index(next_buf)
                t0a_n_tok = warpgroup_mma(r_smem.index(0), pw_next.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                t0a_n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_n_tok,))
                t_smem.slice(0, BN, dim=1).store(t0a_n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                t0b_n = warpgroup_mma(r_smem.index(0), pw_next.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t0b_n)
                gl.thread_barrier()
            else:
                acc1 = warpgroup_mma(p1_bf16, vb, acc1)
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            has_b = n0 + BN > m0 - REL + 1
            need_m = (n0 < lo_max) | (n0 > hi_lim)
            acc0, m0_i, l0_i = _hp2_tma_head_step(q_smem.index(0), r_smem.index(0), kb, vb, pwb, t_smem, DS, acc0, m0_i, l0_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)
            acc1, m1_i, l1_i = _hp2_tma_head_step(q_smem.index(1), r_smem.index(1), kb, vb, pwb, t_smem, DS, acc1, m1_i, l1_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)

        gl.thread_barrier()
        next_pf = step + NST
        if next_pf < n_steps:
            _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(buf), v_smem.index(buf), pw_smem.index(buf), bars.index(buf), kv_col, m0, lo + next_pf * BN, REL, BN, LAGW, HD, DR)

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h0 * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        om_l = m0 + gl.arange(0, BM, layout=row_s)
        mk_l = om_l < N
        gl.store(LSE + (om_l * H + h0), m0_i + gl.log(l0_i), mask=mk_l)
        gl.store(LSE + (om_l * H + h0 + 1), m1_i + gl.log(l1_i), mask=mk_l)


def launch_ws_gqa4_tma_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 5, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or H // KV != 4
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("ws_gqa4_tma_xpipe preconditions not met")
    BM, BN, NST = 64, 64, nst
    k_desc, v_desc, p_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa4_tma_xpipe[(triton.cdiv(N, BM), KV)](
        q, k_desc, v_desc, p_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


def launch_ws_gqa3_3wg_tma_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 4, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or H // KV != 3
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("ws_gqa3_3wg_tma_xpipe preconditions not met")
    BM, BN, NST = 64, 64, nst
    k_desc, v_desc, p_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa3_3wg_tma_xpipe[(triton.cdiv(N, BM), KV)](
        q, k_desc, v_desc, p_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


def launch_ws_gqa3_pair_tma_s192(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 4, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=256, dr=DR)
        or HD != 64
        or H // KV != 3
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("ws_gqa3_pair_tma_s192 preconditions not met")
    BM, BN, NST = 64, 64, nst
    k_desc, v_desc, p_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=256, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    sm_scale = HD ** -0.5
    inv_scale = HD ** 0.5
    q_contig = (q.stride(1) == HD) and (q.stride(0) == H * HD)
    _ws_fwd_gqa3_pair_tma_s192[(triton.cdiv(N, 2 * BM), KV)](
        q, k_desc, v_desc, p_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, sm_scale, inv_scale,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST,
        WRITE_LSE=need_lse, SCALE_EIGHTH=(HD == 64), Q_CONTIG=q_contig, USE_EXP2=use_exp2,
        num_warps=4,
    )
    return out, lse


def launch_2cta_hp2_tma_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 2, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or (H // KV) % 2 != 0
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("2cta_hp2_tma_xpipe preconditions not met")
    BM, BN, NW, NST = 64, 64, 4, nst
    k_desc, v_desc, p_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_2cta_hp2_tma_xpipe[(triton.cdiv(N, BM), H // 2)](
        q, k_desc, v_desc, p_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


# ==============================================================================
# v8: High-Occupancy 2-CTAs/SM NST=3 (HP=2), Zero-Spill 2-CTAs/SM GQA=3 TMA,
#     and 3-CTAs/SM (73.14 KiB, <=168 regs) Universal RS-WGMMA TMA Forward
# ==============================================================================
@gluon.jit
def _load_r_reg(
    R, m0, h_idx, srn, srh, N,
    BM: gl.constexpr, DR: gl.constexpr, NW: gl.constexpr, mma_s: gl.constexpr,
):
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, rl))
    rd = gl.arange(0, DR, layout=gl.SliceLayout(0, rl))
    r_blk = gl.load(R + (rm[:, None] * srn + h_idx * srh + rd[None, :]), mask=(rm < N)[:, None], other=0.0)
    dot_r: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_s, k_width=2)
    return gl.convert_layout(r_blk, dot_r)


@gluon.jit
def _fwd_2cta_hp2_tma_nst3(
    Q, K_DESC, V_DESC, P_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    gl.static_assert(GQA % 2 == 0 and HD == 64 and BM == 64 and BN == 64)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    GROUP_M: gl.constexpr = 8
    raw_a = gl.program_id(0)
    raw_b = gl.program_id(1)
    num_m = gl.num_programs(0)
    gid = raw_a // GROUP_M
    first_m = gid * GROUP_M
    gsz = gl.minimum(num_m - first_m, GROUP_M)
    lin = raw_b * gsz + (raw_a - first_m)
    pid_m = first_m + (lin % gsz)
    pid_hp = lin // gsz
    pid_kv = pid_hp // (GQA // 2)

    m0 = pid_m * BM
    h0 = pid_hp * 2
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    for h_i in gl.static_range(2):
        _load_2d_smem(Q, q_smem.index(h_i), m0, h0 + h_i, sqn, sqh, N, BM, HD, NW)
    cp.commit_group()
    r0_reg = _load_r_reg(R, m0, h0, srn, srh, N, BM, DR, NW, mma_s)
    r1_reg = _load_r_reg(R, m0, h0 + 1, srn, srh, N, BM, DR, NW, mma_s)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q_smem.index(0), 0.125, BM, HD, NW)
    _scale_q_smem_slot(q_smem.index(1), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_max = gl.max(gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m * ssn + h0), mask=mask_m, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m * ssn + h0 + 1), mask=mask_m, other=0.0).to(gl.float32)
    l0_i = gl.full([BM], 1.0, gl.float32, row_s)
    l1_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    kv_col = pid_kv * HD
    for s in gl.static_range(NST):
        if s < n_steps:
            _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(s), v_smem.index(s), pw_smem.index(s), bars.index(s), kv_col, m0, lo + s * BN, REL, BN, LAGW, HD, DR)

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        pwb0 = pw_smem.index(0)
        t0a_i = warpgroup_mma(r0_reg, pwb0.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(0, BN, dim=1).store(t0a_i)
        t0b_i = warpgroup_mma(r0_reg, pwb0.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(BN, BN, dim=1).store(t0b_i)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        if ALL_BAND:
            v0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1a_tok = warpgroup_mma(r1_reg, pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0, t1a = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok, t1a_tok))
            t_smem.slice(0, BN, dim=1).store(t1a)
            if (n0 < lo_max) | (n0 > hi_lim):
                om0 = m0 + gl.arange(0, BM, layout=row_s)
                dm0 = gl.load(DS + om0, mask=(om0 < N), other=N)
                lm0 = gl.maximum(dm0, om0 - (WINDOW - 1))
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0[None, :] >= lm0[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk0, -float("inf"))
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

            t1b_tok = warpgroup_mma(r1_reg, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            t1b = warpgroup_mma_wait(num_outstanding=1, deps=(t1b_tok,))
            t_smem.slice(BN, BN, dim=1).store(t1b)
            gl.thread_barrier()
            v1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

            qk1 = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), as1, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                om1 = m0 + gl.arange(0, BM, layout=row_s)
                dm1 = gl.load(DS + om1, mask=(om1 < N), other=N)
                lm1 = gl.maximum(dm1, om1 - (WINDOW - 1))
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lm1[:, None]) & (on1[None, :] <= gl.where(om1 < N, om1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pw_next = pw_smem.index(next_buf)
                t0a_n_tok = warpgroup_mma(r0_reg, pw_next.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                t0a_n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_n_tok,))
                t_smem.slice(0, BN, dim=1).store(t0a_n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                gl.thread_barrier()
                next_pf = step + NST
                if next_pf < n_steps:
                    _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(buf), v_smem.index(buf), pw_smem.index(buf), bars.index(buf), kv_col, m0, lo + next_pf * BN, REL, BN, LAGW, HD, DR)
                t0b_n = warpgroup_mma(r0_reg, pw_next.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t0b_n)
                gl.thread_barrier()
            else:
                acc1 = warpgroup_mma(p1_bf16, vb, acc1)
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            has_b = n0 + BN > m0 - REL + 1
            need_m = (n0 < lo_max) | (n0 > hi_lim)
            acc0, m0_i, l0_i = _hp2_tma_head_step(q_smem.index(0), r0_reg, kb, vb, pwb, t_smem, DS, acc0, m0_i, l0_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)
            acc1, m1_i, l1_i = _hp2_tma_head_step(q_smem.index(1), r1_reg, kb, vb, pwb, t_smem, DS, acc1, m1_i, l1_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)
            gl.thread_barrier()
            next_pf = step + NST
            if next_pf < n_steps:
                _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(buf), v_smem.index(buf), pw_smem.index(buf), bars.index(buf), kv_col, m0, lo + next_pf * BN, REL, BN, LAGW, HD, DR)

    gl.thread_barrier()
    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h0 * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        om_l = m0 + gl.arange(0, BM, layout=row_s)
        mk_l = om_l < N
        gl.store(LSE + (om_l * H + h0), m0_i + gl.log(l0_i), mask=mk_l)
        gl.store(LSE + (om_l * H + h0 + 1), m1_i + gl.log(l1_i), mask=mk_l)


@gluon.jit
def _fwd_2cta_gqa3_tma_xpipe(
    Q, K_DESC, V_DESC, P_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    gl.static_assert(GQA == 3 and HD == 64 and BM == 64 and BN == 64)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    ml_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    ml_r: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [NW, 1], [0, 1])

    GROUP_M: gl.constexpr = 8
    raw_a = gl.program_id(0)
    raw_b = gl.program_id(1)
    num_m = gl.num_programs(0)
    gid = raw_a // GROUP_M
    first_m = gid * GROUP_M
    gsz = gl.minimum(num_m - first_m, GROUP_M)
    lin = raw_b * gsz + (raw_a - first_m)
    pid_m = first_m + (lin % gsz)
    pid_kv = lin // gsz

    m0 = pid_m * BM
    h0 = pid_kv * 3
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    ml_smem = gl.allocate_shared_memory(gl.float32, [6, BM, 1], ml_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    for h_i in gl.static_range(3):
        _load_2d_smem(Q, q_smem.index(h_i), m0, h0 + h_i, sqn, sqh, N, BM, HD, NW)
        _load_2d_smem(R, r_smem.index(h_i), m0, h0 + h_i, srn, srh, N, BM, DR, NW)
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    for h_i in gl.static_range(3):
        _scale_q_smem_slot(q_smem.index(h_i), 0.125, BM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_max = gl.max(gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    for h_i in gl.static_range(3):
        mi_init = gl.load(SINK + (offs_m * ssn + h0 + h_i), mask=mask_m, other=0.0).to(gl.float32)
        ml_smem.index(2 * h_i).store(gl.convert_layout(mi_init[:, None], ml_r))
        ml_smem.index(2 * h_i + 1).store(gl.full([BM, 1], 1.0, gl.float32, ml_r))
    gl.thread_barrier()
    acc0 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([BM, HD], gl.float32, mma_o)
    acc2 = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    kv_col = pid_kv * HD
    for s in gl.static_range(NST):
        if s < n_steps:
            _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(s), v_smem.index(s), pw_smem.index(s), bars.index(s), kv_col, m0, lo + s * BN, REL, BN, LAGW, HD, DR)

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        pwb0 = pw_smem.index(0)
        t0a_i = warpgroup_mma(r_smem.index(0), pwb0.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(0, BN, dim=1).store(t0a_i)
        t0b_i = warpgroup_mma(r_smem.index(0), pwb0.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(BN, BN, dim=1).store(t0b_i)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        if ALL_BAND:
            v0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk0 = warpgroup_mma(q_smem.index(0), kb.permute([1, 0]), as0, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                om0 = m0 + gl.arange(0, BM, layout=row_s)
                dm0 = gl.load(DS + om0, mask=(om0 < N), other=N)
                lm0 = gl.maximum(dm0, om0 - (WINDOW - 1))
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0[None, :] >= lm0[:, None]) & (on0[None, :] <= gl.where(om0 < N, om0, -1)[:, None]), qk0, -float("inf"))
            m0_i = gl.convert_layout(ml_smem.index(0).load(ml_r).reshape([BM]), row_s)
            l0_i = gl.convert_layout(ml_smem.index(1).load(ml_r).reshape([BM]), row_s)
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            ml_smem.index(0).store(gl.convert_layout(m0_i[:, None], ml_r))
            ml_smem.index(1).store(gl.convert_layout(l0_i[:, None], ml_r))

            t1a_tok = warpgroup_mma(r_smem.index(1), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            t1a = warpgroup_mma_wait(num_outstanding=1, deps=(t1a_tok,))
            t_smem.slice(0, BN, dim=1).store(t1a)
            acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))
            t1b = warpgroup_mma(r_smem.index(1), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(BN, BN, dim=1).store(t1b)
            gl.thread_barrier()
            v1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk1 = warpgroup_mma(q_smem.index(1), kb.permute([1, 0]), as1, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                om1 = m0 + gl.arange(0, BM, layout=row_s)
                dm1 = gl.load(DS + om1, mask=(om1 < N), other=N)
                lm1 = gl.maximum(dm1, om1 - (WINDOW - 1))
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lm1[:, None]) & (on1[None, :] <= gl.where(om1 < N, om1, -1)[:, None]), qk1, -float("inf"))
            m1_i = gl.convert_layout(ml_smem.index(2).load(ml_r).reshape([BM]), row_s)
            l1_i = gl.convert_layout(ml_smem.index(3).load(ml_r).reshape([BM]), row_s)
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            ml_smem.index(2).store(gl.convert_layout(m1_i[:, None], ml_r))
            ml_smem.index(3).store(gl.convert_layout(l1_i[:, None], ml_r))

            t2a_tok = warpgroup_mma(r_smem.index(2), pwb.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            t2a = warpgroup_mma_wait(num_outstanding=1, deps=(t2a_tok,))
            t_smem.slice(0, BN, dim=1).store(t2a)
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            t2b = warpgroup_mma(r_smem.index(2), pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            t_smem.slice(BN, BN, dim=1).store(t2b)
            gl.thread_barrier()
            v2 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as2 = gl.convert_layout(v2.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk2 = warpgroup_mma(q_smem.index(2), kb.permute([1, 0]), as2, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                om2 = m0 + gl.arange(0, BM, layout=row_s)
                dm2 = gl.load(DS + om2, mask=(om2 < N), other=N)
                lm2 = gl.maximum(dm2, om2 - (WINDOW - 1))
                on2 = n0 + gl.arange(0, BN, layout=col_s)
                qk2 = gl.where((on2[None, :] >= lm2[:, None]) & (on2[None, :] <= gl.where(om2 < N, om2, -1)[:, None]), qk2, -float("inf"))
            m2_i = gl.convert_layout(ml_smem.index(4).load(ml_r).reshape([BM]), row_s)
            l2_i = gl.convert_layout(ml_smem.index(5).load(ml_r).reshape([BM]), row_s)
            p2_bf16, acc2, m2_i, l2_i = _softmax_prep(qk2, acc2, m2_i, l2_i, HD, NW, USE_EXP2)
            ml_smem.index(4).store(gl.convert_layout(m2_i[:, None], ml_r))
            ml_smem.index(5).store(gl.convert_layout(l2_i[:, None], ml_r))

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pw_next = pw_smem.index(next_buf)
                t0a_n_tok = warpgroup_mma(r_smem.index(0), pw_next.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv2_tok = warpgroup_mma(p2_bf16, vb, acc2, is_async=True)
                t0a_n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_n_tok,))
                t_smem.slice(0, BN, dim=1).store(t0a_n)
                acc2, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv2_tok, p2_bf16))
                gl.thread_barrier()
                next_pf = step + NST
                if next_pf < n_steps:
                    _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(buf), v_smem.index(buf), pw_smem.index(buf), bars.index(buf), kv_col, m0, lo + next_pf * BN, REL, BN, LAGW, HD, DR)
                t0b_n = warpgroup_mma(r_smem.index(0), pw_next.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(t0b_n)
                gl.thread_barrier()
            else:
                acc2 = warpgroup_mma(p2_bf16, vb, acc2)
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            has_b = n0 + BN > m0 - REL + 1
            need_m = (n0 < lo_max) | (n0 > hi_lim)
            m0_i = gl.convert_layout(ml_smem.index(0).load(ml_r).reshape([BM]), row_s)
            l0_i = gl.convert_layout(ml_smem.index(1).load(ml_r).reshape([BM]), row_s)
            acc0, m0_i, l0_i = _hp2_tma_head_step(q_smem.index(0), r_smem.index(0), kb, vb, pwb, t_smem, DS, acc0, m0_i, l0_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)
            ml_smem.index(0).store(gl.convert_layout(m0_i[:, None], ml_r))
            ml_smem.index(1).store(gl.convert_layout(l0_i[:, None], ml_r))
            m1_i = gl.convert_layout(ml_smem.index(2).load(ml_r).reshape([BM]), row_s)
            l1_i = gl.convert_layout(ml_smem.index(3).load(ml_r).reshape([BM]), row_s)
            acc1, m1_i, l1_i = _hp2_tma_head_step(q_smem.index(1), r_smem.index(1), kb, vb, pwb, t_smem, DS, acc1, m1_i, l1_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)
            ml_smem.index(2).store(gl.convert_layout(m1_i[:, None], ml_r))
            ml_smem.index(3).store(gl.convert_layout(l1_i[:, None], ml_r))
            m2_i = gl.convert_layout(ml_smem.index(4).load(ml_r).reshape([BM]), row_s)
            l2_i = gl.convert_layout(ml_smem.index(5).load(ml_r).reshape([BM]), row_s)
            acc2, m2_i, l2_i = _hp2_tma_head_step(q_smem.index(2), r_smem.index(2), kb, vb, pwb, t_smem, DS, acc2, m2_i, l2_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)
            ml_smem.index(4).store(gl.convert_layout(m2_i[:, None], ml_r))
            ml_smem.index(5).store(gl.convert_layout(l2_i[:, None], ml_r))
            gl.thread_barrier()
            next_pf = step + NST
            if next_pf < n_steps:
                _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(buf), v_smem.index(buf), pw_smem.index(buf), bars.index(buf), kv_col, m0, lo + next_pf * BN, REL, BN, LAGW, HD, DR)

    gl.thread_barrier()
    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))
    m0_i = gl.convert_layout(ml_smem.index(0).load(ml_r).reshape([BM]), row_s)
    l0_i = gl.convert_layout(ml_smem.index(1).load(ml_r).reshape([BM]), row_s)
    m1_i = gl.convert_layout(ml_smem.index(2).load(ml_r).reshape([BM]), row_s)
    l1_i = gl.convert_layout(ml_smem.index(3).load(ml_r).reshape([BM]), row_s)
    m2_i = gl.convert_layout(ml_smem.index(4).load(ml_r).reshape([BM]), row_s)
    l2_i = gl.convert_layout(ml_smem.index(5).load(ml_r).reshape([BM]), row_s)

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = (om < N)[:, None]
    out_base = om[:, None] * sqn + h0 * sqh + od[None, :]
    gl.store(OUT + out_base, (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + sqh), (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    gl.store(OUT + (out_base + 2 * sqh), (acc2 / gl.convert_layout(l2_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=o_mask)
    if WRITE_LSE:
        om_l = m0 + gl.arange(0, BM, layout=row_s)
        mk_l = om_l < N
        gl.store(LSE + (om_l * H + h0), m0_i + gl.log(l0_i), mask=mk_l)
        gl.store(LSE + (om_l * H + h0 + 1), m1_i + gl.log(l1_i), mask=mk_l)
        gl.store(LSE + (om_l * H + h0 + 2), m2_i + gl.log(l2_i), mask=mk_l)


@gluon.jit
def _fwd_3cta_hp1_tma_xpipe(
    Q, K_DESC, V_DESC, P_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    gl.static_assert(HD == 64 and BM == 64 and BN == 64)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    GROUP_M: gl.constexpr = 8
    raw_a = gl.program_id(0)
    raw_b = gl.program_id(1)
    num_m = gl.num_programs(0)
    gid = raw_a // GROUP_M
    first_m = gid * GROUP_M
    gsz = gl.minimum(num_m - first_m, GROUP_M)
    lin = raw_b * gsz + (raw_a - first_m)
    pid_m = first_m + (lin % gsz)
    pid_h = lin // gsz
    pid_kv = pid_h // GQA

    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    # Load Q and R into RS-WGMMA register layout BEFORE allocating persistent SMEM
    # so convert_layout's 8 KiB scratch overlays t_smem (total SMEM = 73.14 KiB <= 75.00 KiB = 3 CTAs/SM!).
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, ql))
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    q_blk = (gl.load(Q + (qm[:, None] * sqn + pid_h * sqh + qd[None, :]), mask=(qm < N)[:, None], other=0.0).to(gl.float32) * 0.125).to(gl.bfloat16)
    q_reg = gl.convert_layout(q_blk, gl.DotOperandLayout(operand_index=0, parent=mma_s, k_width=2))
    r_reg = _load_r_reg(R, m0, pid_h, srn, srh, N, BM, DR, NW, mma_s)
    gl.thread_barrier()

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_max = gl.max(gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    m_i = gl.load(SINK + (offs_m * ssn + pid_h), mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(hi - lo, BN)
    kv_col = pid_kv * HD
    for s in gl.static_range(NST):
        if s < n_steps:
            _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(s), v_smem.index(s), pw_smem.index(s), bars.index(s), kv_col, m0, lo + s * BN, REL, BN, LAGW, HD, DR)

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        pwb0 = pw_smem.index(0)
        ta0 = warpgroup_mma(r_reg, pwb0.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(0, BN, dim=1).store(ta0)
        tb0 = warpgroup_mma(r_reg, pwb0.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        t_smem.slice(BN, BN, dim=1).store(tb0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        if ALL_BAND:
            vw = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as_m = gl.convert_layout(vw.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()
            qk = warpgroup_mma(q_reg, kb.permute([1, 0]), as_m, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                om = m0 + gl.arange(0, BM, layout=row_s)
                dm = gl.load(DS + om, mask=(om < N), other=N)
                lm = gl.maximum(dm, om - (WINDOW - 1))
                on = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on[None, :] >= lm[:, None]) & (on[None, :] <= gl.where(om < N, om, -1)[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep(qk, acc, m_i, l_i, HD, NW, USE_EXP2)

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
                fence_async_shared()
                pw_next = pw_smem.index(next_buf)
                ta_n_tok = warpgroup_mma(r_reg, pw_next.slice(0, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                pv_tok = warpgroup_mma(p_bf16, vb, acc, is_async=True)
                ta_n = warpgroup_mma_wait(num_outstanding=1, deps=(ta_n_tok,))
                t_smem.slice(0, BN, dim=1).store(ta_n)
                acc, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok, p_bf16))
                gl.thread_barrier()
                next_pf = step + NST
                if next_pf < n_steps:
                    _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(buf), v_smem.index(buf), pw_smem.index(buf), bars.index(buf), kv_col, m0, lo + next_pf * BN, REL, BN, LAGW, HD, DR)
                tb_n = warpgroup_mma(r_reg, pw_next.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
                t_smem.slice(BN, BN, dim=1).store(tb_n)
                gl.thread_barrier()
            else:
                acc = warpgroup_mma(p_bf16, vb, acc)
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            fence_async_shared()
            has_b = n0 + BN > m0 - REL + 1
            need_m = (n0 < lo_max) | (n0 > hi_lim)
            acc, m_i, l_i = _hp2_tma_head_step(q_reg, r_reg, kb, vb, pwb, t_smem, DS, acc, m_i, l_i, m0, N, n0, has_b, need_m, IS_SLIDING, WINDOW, BM, BN, HD, LAGW, USE_EXP2)
            gl.thread_barrier()
            next_pf = step + NST
            if next_pf < n_steps:
                _issue_kv_pw_tma_nkh(K_DESC, V_DESC, P_DESC, k_smem.index(buf), v_smem.index(buf), pw_smem.index(buf), bars.index(buf), kv_col, m0, lo + next_pf * BN, REL, BN, LAGW, HD, DR)

    gl.thread_barrier()
    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + (om[:, None] * sqn + pid_h * sqh + od[None, :]), (acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16), mask=(om < N)[:, None])
    if WRITE_LSE:
        om_l = m0 + gl.arange(0, BM, layout=row_s)
        gl.store(LSE + (om_l * H + pid_h), m_i + gl.log(l_i), mask=(om_l < N))


def launch_2cta_hp2_tma_nst3(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 3, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or (H // KV) % 2 != 0
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("2cta_hp2_tma_nst3 preconditions not met")
    BM, BN, NW, NST = 64, 64, 4, nst
    k_desc, v_desc, p_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_2cta_hp2_tma_nst3[(triton.cdiv(N, BM), H // 2)](
        q, k_desc, v_desc, p_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_2cta_gqa3_tma_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 2, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or (H // KV) != 3
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("2cta_gqa3_tma_xpipe preconditions not met")
    BM, BN, NW, NST = 64, 64, 4, nst
    k_desc, v_desc, p_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_2cta_gqa3_tma_xpipe[(triton.cdiv(N, BM), KV)](
        q, k_desc, v_desc, p_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


def launch_3cta_hp1_tma_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 2, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("3cta_hp1_tma_xpipe preconditions not met")
    BM, BN, NW, NST = 64, 64, 4, nst
    k_desc, v_desc, p_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_3cta_hp1_tma_xpipe[(triton.cdiv(N, BM), H)](
        q, k_desc, v_desc, p_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


# ==============================================================================
# v9: Packed-GQA Power-of-2 Sub-Tile (BM_SUB=16 x 4 heads -> M=64) + lag80=16+64
#     2D Hopper TMA + FFMA Softmax (3 CTAs/SM BM=16 + 2 CTAs/SM BM=32 NST=3)
# ==============================================================================
def _make_kvp_lag80_tma_descs(k: torch.Tensor, v: torch.Tensor, pb: torch.Tensor, pb_is_rev: bool = False):
    n_tok, kv_h, hd = k.shape
    rel_ext, dr = pb.shape
    pb_rev = pb if pb_is_rev else pb.flip(0).contiguous()
    return (
        TensorDescriptor(k, [n_tok, kv_h * hd], [k.stride(0), 1], [64, 64], _TMA_KV2D_LAYOUT),
        TensorDescriptor(v, [n_tok, kv_h * hd], [v.stride(0), 1], [64, 64], _TMA_KV2D_LAYOUT),
        TensorDescriptor(pb_rev, [rel_ext, dr], [dr, 1], [16, 16], _TMA_PW_LAYOUT),
        TensorDescriptor(pb_rev, [rel_ext, dr], [dr, 1], [64, 16], _TMA_PW_LAYOUT),
    )


@gluon.jit
def _softmax_prep_fma(qk, acc, m_i, l_i, HD: gl.constexpr, NW: gl.constexpr, USE_EXP2: gl.constexpr):
    LOG2E: gl.constexpr = 1.4426950408889634
    NEG_LOG2E: gl.constexpr = -1.4426950408889634
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
    all_neg_inf = m_ij == -float("inf")
    if USE_EXP2:
        alpha = gl.where(all_neg_inf, 1.0, gl.exp2((m_i - m_ij) * LOG2E))
        neg_m_l2 = gl.where(all_neg_inf, 0.0, m_ij * NEG_LOG2E)
        p = gl.exp2(gl.fma(qk, LOG2E, neg_m_l2[:, None]))
    else:
        alpha = gl.where(all_neg_inf, 1.0, gl.exp(m_i - m_ij))
        p = gl.where(all_neg_inf[:, None], 0.0, gl.exp(qk - m_ij[:, None]))
    l_i = gl.fma(l_i, alpha, gl.sum(p, 1))
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
    return p_bf16, acc, m_ij, l_i


@gluon.jit
def _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, q_fac, GQA: gl.constexpr, HD: gl.constexpr, NW: gl.constexpr):
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    dot_q: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    qr = gl.arange(0, 64, layout=gl.SliceLayout(1, ql))
    qm = m0 + (qr % 16)
    qh = qr // 16
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    q_blk = gl.load(
        Q + (qm[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
        mask=((qm < N) & (qh < GQA))[:, None],
        other=0.0,
    )
    return gl.convert_layout((q_blk.to(gl.float32) * q_fac).to(gl.bfloat16), dot_q)


@gluon.jit
def _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA: gl.constexpr, DR: gl.constexpr, NW: gl.constexpr):
    mma64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    dot_r64: gl.constexpr = gl.DotOperandLayout(0, mma64, 2)
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    rr = gl.arange(0, 64, layout=gl.SliceLayout(1, rl))
    rm = m0 + (rr % 16)
    rh = rr // 16
    rd = gl.arange(0, DR, layout=gl.SliceLayout(0, rl))
    r_blk = gl.load(
        R + (rm[:, None] * srn + (h_base + rh)[:, None] * srh + rd[None, :]),
        mask=((rm < N) & (rh < GQA))[:, None],
        other=0.0,
    )
    return gl.convert_layout(r_blk, dot_r64)


@gluon.jit
def _fwd_3cta_gqa_bm16_lag80(
    Q, K_DESC, V_DESC, P16_DESC, P64_DESC, R, SINK, DS, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_TOK: gl.constexpr = 16
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BN == 64 and NST == 2)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + 80 * DR)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_TOK * LAGW, BM_TOK]], [RM, LAGW], [1, 0]
    )

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM_TOK
    h_base = pid_kv * GQA
    kv_col = pid_kv * HD

    q_reg = _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, sm_scale, GQA, HD, NW)
    r64 = _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA, DR, NW)
    r16 = gl.convert_layout(r64, dot_r16, assert_trivial=True)
    gl.thread_barrier()

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p16_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], P16_DESC.layout)
    p64_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], P64_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    gl.thread_barrier()

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + (offs_r % BM_TOK)
    offs_h = offs_r // BM_TOK
    mask_tok = offs_m < N
    mask_row = mask_tok & (offs_h < GQA)
    ds_m = gl.load(DS + offs_m, mask=mask_tok, other=1073741824)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_min = gl.min(gl.where(mask_tok, lo_m, 1073741824), 0)
    lo = gl.where(m0 < N, (lo_min // BN) * BN, 0)
    hi = gl.minimum(N, m0 + BM_TOK)
    lo_max = gl.max(gl.where(mask_tok, lo_m, 0), 0)
    hi_lim = gl.where(m0 + BM_TOK <= N, m0 - BN, -BN - 1)

    m_i = gl.load(SINK + (offs_m * ssn + (h_base + offs_h)), mask=mask_row, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for s in gl.static_range(NST):
        if s < n_steps:
            ns = lo + s * BN
            b_init = bars.index(s)
            mbarrier.expect(b_init, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
            tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
            pr0 = REL - 1 - (m0 - ns + BM_TOK)
            tma.async_copy_global_to_shared(P16_DESC, [pr0, 0], b_init, p16_smem.index(s))
            tma.async_copy_global_to_shared(P64_DESC, [pr0 + 16, 0], b_init, p64_smem.index(s))

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, p16_smem, p64_smem))
        fence_async_shared()
        ta0 = warpgroup_mma(r16, p16_smem.index(0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r64, p64_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        if ALL_BAND:
            v0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk = warpgroup_mma(q_reg, kb.permute([1, 0]), as0, use_acc=True)
            if (n0 < lo_max) | (n0 > hi_lim):
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(mask_tok, offs_m, -1)[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep_fma(qk, acc, m_i, l_i, HD, NW, USE_EXP2)

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
                fence_async_shared()
                ta_tok = warpgroup_mma(r16, p16_smem.index(next_buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                tb_tok = warpgroup_mma(r64, p64_smem.index(next_buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                pv_tok = warpgroup_mma(p_bf16, vb, acc, is_async=True)
                c16_n = warpgroup_mma_wait(num_outstanding=2, deps=(ta_tok,))
                t_smem.slice(48, 16, dim=1).store(c16_n)
                c64_n = warpgroup_mma_wait(num_outstanding=1, deps=(tb_tok,))
                t_smem.slice(64, 64, dim=1).store(c64_n)
                acc, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok, p_bf16))
                gl.thread_barrier()
            else:
                acc = warpgroup_mma(p_bf16, vb, acc)
                gl.thread_barrier()
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
            fence_async_shared()
            has_bias = n0 + BN > m0 - REL + 1
            if has_bias:
                ta_fb = warpgroup_mma(r16, p16_smem.index(buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                tb_fb = warpgroup_mma(r64, p64_smem.index(buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                c16_fb, c64_fb = warpgroup_mma_wait(num_outstanding=0, deps=(ta_fb, tb_fb))
                t_smem.slice(48, 16, dim=1).store(c16_fb)
                t_smem.slice(64, 64, dim=1).store(c64_fb)
                gl.thread_barrier()
                vb_view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as_fb = gl.convert_layout(vb_view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                qk = warpgroup_mma(q_reg, kb.permute([1, 0]), as_fb, use_acc=True)
            else:
                qk = warpgroup_mma(q_reg, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
            if (n0 < lo_max) | (n0 > hi_lim):
                on_fb = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on_fb[None, :] >= lo_m[:, None]) & (on_fb[None, :] <= gl.where(mask_tok, offs_m, -1)[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep_fma(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
            acc = warpgroup_mma(p_bf16, vb, acc)
            gl.thread_barrier()

        pf_step = step + NST
        if pf_step < n_steps:
            npf = lo + pf_step * BN
            b_pf = bars.index(buf)
            mbarrier.expect(b_pf, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
            tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
            pr_pf = REL - 1 - (m0 - npf + BM_TOK)
            tma.async_copy_global_to_shared(P16_DESC, [pr_pf, 0], b_pf, p16_smem.index(buf))
            tma.async_copy_global_to_shared(P64_DESC, [pr_pf + 16, 0], b_pf, p64_smem.index(buf))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + (orow % BM_TOK)
    oh = orow // BM_TOK
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = ((om < N) & (oh < GQA))[:, None]
    gl.store(
        OUT + (om[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=o_mask,
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m * H + (h_base + offs_h)), m_i + gl.log(l_i), mask=mask_row)


@gluon.jit
def _fwd_2cta_gqa_bm32_lag80_nst3(
    Q, K_DESC, V_DESC, P16_DESC, P64_DESC, R, SINK, DS, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_TOK: gl.constexpr = 32
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BN == 64 and NST == 3)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    # Telescoping PB window: pr1 + 16 == pr0, so p64_1[0:16] == p16_0 (only 16 + 64 + 64 = 144 PB rows per tile!)
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + 144 * DR)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM_TOK
    m1 = m0 + BM_SUB
    h_base = pid_kv * GQA
    kv_col = pid_kv * HD

    q0_reg = _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, sm_scale, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)
    gl.thread_barrier()

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p16_1 = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], P16_DESC.layout)
    p64_0 = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], P64_DESC.layout)
    p64_1 = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], P64_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    qm1 = m1 + (qr % BM_SUB)
    cp.async_copy_global_to_shared(
        q1_smem,
        Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
        mask=((qm1 < N) & (qh < GQA))[:, None],
    )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q1_smem, sm_scale, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m0 + (offs_r % BM_SUB)
    offs_m1 = m1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_min0 = gl.min(gl.where(mt0, lo_m0, 1073741824), 0)
    lo_min1 = gl.min(gl.where(mt1, lo_m1, 1073741824), 0)
    lo = gl.where(m0 < N, (gl.minimum(lo_min0, lo_min1) // BN) * BN, 0)
    hi = gl.minimum(N, m0 + BM_TOK)
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m0 + BM_SUB <= N, m0 - BN, -BN - 1)
    hi_lim1 = gl.where(m1 + BM_SUB <= N, m1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for s in gl.static_range(NST):
        if s < n_steps:
            ns = lo + s * BN
            b_init = bars.index(s)
            mbarrier.expect(b_init, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
            tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
            pr0 = REL - 1 - (m0 - ns + BM_SUB)
            tma.async_copy_global_to_shared(P16_DESC, [pr0 - 16, 0], b_init, p16_1.index(s))
            tma.async_copy_global_to_shared(P64_DESC, [pr0, 0], b_init, p64_1.index(s))
            tma.async_copy_global_to_shared(P64_DESC, [pr0 + 16, 0], b_init, p64_0.index(s))

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, p16_1, p64_0, p64_1))
        fence_async_shared()
        ta0 = warpgroup_mma(r0_16, p64_1.index(0).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, p64_0.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        if ALL_BAND:
            v0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1a_tok = warpgroup_mma(r1_16, p16_1.index(buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t1b_tok = warpgroup_mma(r1_64, p64_1.index(buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
            if (n0 < lo_max0) | (n0 > hi_lim0):
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=0, deps=(t1a_tok, t1b_tok))
            t_smem.slice(48, 16, dim=1).store(c16_1)
            t_smem.slice(64, 64, dim=1).store(c64_1)
            gl.thread_barrier()

            v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk1_tok = warpgroup_mma(q1_smem, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p16_1, p64_0, p64_1))
                fence_async_shared()
                t0a_tok = warpgroup_mma(r0_16, p64_1.index(next_buf).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                t0b_tok = warpgroup_mma(r0_64, p64_0.index(next_buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                c16_0n = warpgroup_mma_wait(num_outstanding=2, deps=(t0a_tok,))
                t_smem.slice(48, 16, dim=1).store(c16_0n)
                c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0b_tok,))
                t_smem.slice(64, 64, dim=1).store(c64_0n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                gl.thread_barrier()
            else:
                acc1 = warpgroup_mma(p1_bf16, vb, acc1)
                gl.thread_barrier()
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, p16_1, p64_0, p64_1))
            fence_async_shared()
            has_bias = n0 + BN > m0 - REL + 1
            acc_s1 = gl.zeros([RM, BN], gl.float32, mma_s)
            if has_bias:
                t0a_fb = warpgroup_mma(r0_16, p64_1.index(buf).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                t0b_fb = warpgroup_mma(r0_64, p64_0.index(buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                c16_0f, c64_0f = warpgroup_mma_wait(num_outstanding=0, deps=(t0a_fb, t0b_fb))
                t_smem.slice(48, 16, dim=1).store(c16_0f)
                t_smem.slice(64, 64, dim=1).store(c64_0f)
                gl.thread_barrier()
                v0_fb = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0_fb = gl.convert_layout(v0_fb.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                qk0 = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0_fb, use_acc=True)
                gl.thread_barrier()
                t1a_fb = warpgroup_mma(r1_16, p16_1.index(buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                t1b_fb = warpgroup_mma(r1_64, p64_1.index(buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                c16_1f, c64_1f = warpgroup_mma_wait(num_outstanding=0, deps=(t1a_fb, t1b_fb))
                t_smem.slice(48, 16, dim=1).store(c16_1f)
                t_smem.slice(64, 64, dim=1).store(c64_1f)
                gl.thread_barrier()
                v1_fb = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s1 = gl.convert_layout(v1_fb.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q0_reg, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
            if (n0 < lo_max0) | (n0 > hi_lim0):
                on0_fb = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0_fb[None, :] >= lo_m0[:, None]) & (on0_fb[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
            qk1_tok = warpgroup_mma(q1_smem, kb.permute([1, 0]), acc_s1, use_acc=has_bias, is_async=True)
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1_fb = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1_fb[None, :] >= lo_m1[:, None]) & (on1_fb[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16, pv1_tok, p1_bf16))
            gl.thread_barrier()

        pf_step = step + NST
        if pf_step < n_steps:
            npf = lo + pf_step * BN
            b_pf = bars.index(buf)
            mbarrier.expect(b_pf, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
            tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
            pr0_pf = REL - 1 - (m0 - npf + BM_SUB)
            tma.async_copy_global_to_shared(P16_DESC, [pr0_pf - 16, 0], b_pf, p16_1.index(buf))
            tma.async_copy_global_to_shared(P64_DESC, [pr0_pf, 0], b_pf, p64_1.index(buf))
            tma.async_copy_global_to_shared(P64_DESC, [pr0_pf + 16, 0], b_pf, p64_0.index(buf))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m0 + (orow % BM_SUB)
    om1 = m1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


def launch_3cta_gqa_bm16_tma_lag80(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 2, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or gqa not in (3, 4)
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("3cta_gqa_bm16_tma_lag80 preconditions not met")
    BN, NW, NST = 64, 4, nst
    k_desc, v_desc, p16_desc, p64_desc = _make_kvp_lag80_tma_descs(k, v, pb, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_3cta_gqa_bm16_lag80[(triton.cdiv(N, 16), KV)](
        q, k_desc, v_desc, p16_desc, p64_desc, r, sinks_f, doc_start, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BN=BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW, maxnreg=168,
    )
    return out, lse


def launch_2cta_gqa_bm32_tma_lag80(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 3, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or gqa not in (3, 4)
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("2cta_gqa_bm32_tma_lag80 preconditions not met")
    BN, NW, NST = 64, 4, nst
    k_desc, v_desc, p16_desc, p64_desc = _make_kvp_lag80_tma_descs(k, v, pb, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_2cta_gqa_bm32_lag80_nst3[(triton.cdiv(N, 32), KV)](
        q, k_desc, v_desc, p16_desc, p64_desc, r, sinks_f, doc_start, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BN=BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


# ==============================================================================
# v10: Warp-Specialized Packed-GQA BM=64 + Cross-WG Telescoping lag80 2D TMA
#      (2 Consumer WGs + 1 Dedicated TMA Producer WG = 384 threads, NST=5,
#       universal GQA in {4, 3}: 16x KV reuse at GQA=4, 12x KV reuse at GQA=3,
#       worker_num_regs=[240, 240], 220.59 KiB <= 227.00 KiB SMEM, STL=0, LDL=0)
# ==============================================================================
@gluon.jit
def _ws_producer_gqa_bm64_lag80_tma(
    K_DESC, V_DESC, P16_DESC, P64_DESC,
    k_smem, v_smem, p16_smem, p64_smem, full_bars, empty_bars,
    cfg_rel, lo, hi, m0, kv_col,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    DR: gl.constexpr = p16_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and DR == 16)
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + 272 * DR)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
        bar = full_bars.index(buf)
        mbarrier.expect(bar, KVP_BYTES)
        tma.async_copy_global_to_shared(K_DESC, [n0, kv_col], bar, k_smem.index(buf))
        tma.async_copy_global_to_shared(V_DESC, [n0, kv_col], bar, v_smem.index(buf))
        p_base = REL - 1 - (m0 - n0 + BN)
        tma.async_copy_global_to_shared(P16_DESC, [p_base, 0], bar, p16_smem.index(buf))
        b4 = buf * 4
        tma.async_copy_global_to_shared(P64_DESC, [p_base + 16, 0], bar, p64_smem.index(b4))
        tma.async_copy_global_to_shared(P64_DESC, [p_base + 32, 0], bar, p64_smem.index(b4 + 1))
        tma.async_copy_global_to_shared(P64_DESC, [p_base + 48, 0], bar, p64_smem.index(b4 + 2))
        tma.async_copy_global_to_shared(P64_DESC, [p_base + 64, 0], bar, p64_smem.index(b4 + 3))


@gluon.jit
def _ws_consumer_gqa_bm64_tma_lag80(
    Q, R, SINK, DS, OUT, LSE,
    q1_wg, k_smem, v_smem, p16_smem, p64_smem, t_smem, full_bars, empty_bars,
    cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_CWG: gl.constexpr = 32
    BM_TOK: gl.constexpr = 64
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    DR: gl.constexpr = p16_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and DR == 16 and NST >= 2)

    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    gl.static_assert(GQA == 4 or GQA == 3)
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    IDX_S1: gl.constexpr = 0 if WG_ID == 1 else 2
    IDX_S0: gl.constexpr = 1 if WG_ID == 1 else 3

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    q_fac = 0.125 if SCALE_EIGHTH else sm_scale
    _scale_q_smem_slot(q1_wg, q_fac, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0 = gl.program_id(0) * BM_TOK
    m_s0 = m0 + WG_ID * BM_CWG
    m_s1 = m_s0 + BM_SUB
    h_base = gl.program_id(1) * GQA

    q0_reg = _load_packed_q_reg(Q, m_s0, h_base, sqn, sqh, N, q_fac, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m_s0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m_s1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m_s0 + (offs_r % BM_SUB)
    offs_m1 = m_s1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m_s0 + BM_SUB <= N, m_s0 - BN, -BN - 1)
    hi_lim1 = gl.where(m_s1 + BM_SUB <= N, m_s1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    if n_steps > 0:
        mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, p16_smem, p64_smem))
        fence_async_shared()
        ta0 = warpgroup_mma(r0_16, p64_smem.index(IDX_S1).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, p64_smem.index(IDX_S0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        b4 = buf * 4
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        p16_s1 = p16_smem.index(buf) if WG_ID == 1 else p64_smem.index(b4 + 1).slice(0, 16, dim=0)
        v0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as0 = gl.convert_layout(v0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
        t1a_tok = warpgroup_mma(r1_16, p16_s1.permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        t1b_tok = warpgroup_mma(r1_64, p64_smem.index(b4 + IDX_S1).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
        if (n0 < lo_max0) | (n0 > hi_lim0):
            on0 = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=0, deps=(t1a_tok, t1b_tok))
        t_smem.slice(48, 16, dim=1).store(c16_1)
        t_smem.slice(64, 64, dim=1).store(c64_1)
        gl.thread_barrier()

        v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk1_tok = warpgroup_mma(q1_wg, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
        pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
        if (n0 < lo_max1) | (n0 > hi_lim1):
            on1 = n0 + gl.arange(0, BN, layout=col_s)
            qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

        if step + 1 < n_steps:
            next_step = step + 1
            next_buf = next_step % NST
            nb4 = next_buf * 4
            mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
            fence_async_shared()
            t0a_tok = warpgroup_mma(r0_16, p64_smem.index(nb4 + IDX_S1).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t0b_tok = warpgroup_mma(r0_64, p64_smem.index(nb4 + IDX_S0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            c16_0n = warpgroup_mma_wait(num_outstanding=2, deps=(t0a_tok,))
            t_smem.slice(48, 16, dim=1).store(c16_0n)
            c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0b_tok,))
            t_smem.slice(64, 64, dim=1).store(c64_0n)
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))
        else:
            acc1 = warpgroup_mma(p1_bf16, vb, acc1)
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m_s0 + (orow % BM_SUB)
    om1 = m_s1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


@gluon.jit
def _ws_fwd_gqa_bm64_tma_lag80(
    Q, K_DESC, V_DESC, P16_DESC, P64_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BM == 64 and BN == 64 and DR == 16 and NST >= 2)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + 2 + (4 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM
    h_base = pid_kv * GQA
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p16_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], P16_DESC.layout)
    p64_smem = gl.allocate_shared_memory(gl.bfloat16, [4 * NST, 64, DR], P64_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    for s in gl.static_range(2):
        qm1 = (m0 + s * 32 + BM_SUB) + (qr % BM_SUB)
        cp.async_copy_global_to_shared(
            q1_smem.index(s),
            Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
            mask=((qm1 < N) & (qh < GQA))[:, None],
        )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P16_DESC, P64_DESC, k_smem, v_smem, p16_smem, p64_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, pid_kv * HD)
    c0_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(0), k_smem, v_smem, p16_smem, p64_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    c1_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(1), k_smem, v_smem, p16_smem, p64_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_gqa_bm64_lag80_tma, p_args),
         (_ws_consumer_gqa_bm64_tma_lag80, c0_args),
         (_ws_consumer_gqa_bm64_tma_lag80, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


def launch_ws_gqa_bm64_tma_lag80(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 5, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or gqa not in (3, 4)
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("ws_gqa_bm64_tma_lag80 preconditions not met")
    BM, BN, NST = 64, 64, nst
    k_desc, v_desc, p16_desc, p64_desc = _make_kvp_lag80_tma_descs(k, v, pb, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa_bm64_tma_lag80[(triton.cdiv(N, BM), KV)](
        q, k_desc, v_desc, p16_desc, p64_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


# ==============================================================================
# v11: Continuous Tensor-Core Pipeline (cpipe) WS BM=64 NST=5 + 2-CTA BM=32 NST=3
#      (pv0 || STS+LDS(as1), mbarrier.wait || qk1, pv1 || STS+LDS(as0))
# ==============================================================================
@gluon.jit
def _ws_consumer_gqa_bm64_tma_lag80_cpipe(
    Q, R, SINK, DS, OUT, LSE,
    q1_wg, k_smem, v_smem, p16_smem, p64_smem, t_smem, full_bars, empty_bars,
    cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_CWG: gl.constexpr = 32
    BM_TOK: gl.constexpr = 64
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    DR: gl.constexpr = p16_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and DR == 16 and NST >= 2)

    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    gl.static_assert(GQA == 4 or GQA == 3)
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    IDX_S1: gl.constexpr = 0 if WG_ID == 1 else 2
    IDX_S0: gl.constexpr = 1 if WG_ID == 1 else 3

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    q_fac = 0.125 if SCALE_EIGHTH else sm_scale
    _scale_q_smem_slot(q1_wg, q_fac, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0 = gl.program_id(0) * BM_TOK
    m_s0 = m0 + WG_ID * BM_CWG
    m_s1 = m_s0 + BM_SUB
    h_base = gl.program_id(1) * GQA

    q0_reg = _load_packed_q_reg(Q, m_s0, h_base, sqn, sqh, N, q_fac, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m_s0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m_s1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m_s0 + (offs_r % BM_SUB)
    offs_m1 = m_s1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m_s0 + BM_SUB <= N, m_s0 - BN, -BN - 1)
    hi_lim1 = gl.where(m_s1 + BM_SUB <= N, m_s1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)
    as0 = gl.zeros([RM, BN], gl.float32, mma_s)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    if n_steps > 0:
        mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, p16_smem, p64_smem))
        fence_async_shared()
        ta0 = warpgroup_mma(r0_16, p64_smem.index(IDX_S1).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, p64_smem.index(IDX_S0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()
        v0_init = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as0 = gl.convert_layout(v0_init.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        b4 = buf * 4
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        p16_s1 = p16_smem.index(buf) if WG_ID == 1 else p64_smem.index(b4 + 1).slice(0, 16, dim=0)

        qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
        t1a_tok = warpgroup_mma(r1_16, p16_s1.permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        t1b_tok = warpgroup_mma(r1_64, p64_smem.index(b4 + IDX_S1).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
        if (n0 < lo_max0) | (n0 > hi_lim0):
            on0 = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

        pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=1, deps=(t1a_tok, t1b_tok))
        t_smem.slice(48, 16, dim=1).store(c16_1)
        t_smem.slice(64, 64, dim=1).store(c64_1)
        gl.thread_barrier()
        v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk1_tok = warpgroup_mma(q1_wg, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
        acc0, _ = warpgroup_mma_wait(num_outstanding=1, deps=(pv0_tok, p0_bf16))

        if step + 1 < n_steps:
            next_step = step + 1
            next_buf = next_step % NST
            nb4 = next_buf * 4
            mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
            fence_async_shared()
            t0a_tok = warpgroup_mma(r0_16, p64_smem.index(nb4 + IDX_S1).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t0b_tok = warpgroup_mma(r0_64, p64_smem.index(nb4 + IDX_S0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=2, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            c16_0n, c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_tok, t0b_tok))
            t_smem.slice(48, 16, dim=1).store(c16_0n)
            t_smem.slice(64, 64, dim=1).store(c64_0n)
            gl.thread_barrier()
            v0_n = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0_n.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))
        else:
            qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1 = warpgroup_mma(p1_bf16, vb, acc1)
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m_s0 + (orow % BM_SUB)
    om1 = m_s1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


@gluon.jit
def _ws_fwd_gqa_bm64_tma_lag80_cpipe(
    Q, K_DESC, V_DESC, P16_DESC, P64_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BM == 64 and BN == 64 and DR == 16 and NST >= 2)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + 2 + (4 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM
    h_base = pid_kv * GQA
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p16_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], P16_DESC.layout)
    p64_smem = gl.allocate_shared_memory(gl.bfloat16, [4 * NST, 64, DR], P64_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    for s in gl.static_range(2):
        qm1 = (m0 + s * 32 + BM_SUB) + (qr % BM_SUB)
        cp.async_copy_global_to_shared(
            q1_smem.index(s),
            Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
            mask=((qm1 < N) & (qh < GQA))[:, None],
        )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P16_DESC, P64_DESC, k_smem, v_smem, p16_smem, p64_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, pid_kv * HD)
    c0_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(0), k_smem, v_smem, p16_smem, p64_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    c1_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(1), k_smem, v_smem, p16_smem, p64_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_gqa_bm64_lag80_tma, p_args),
         (_ws_consumer_gqa_bm64_tma_lag80_cpipe, c0_args),
         (_ws_consumer_gqa_bm64_tma_lag80_cpipe, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


def launch_ws_gqa_bm64_tma_lag80_cpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 5, pb_is_rev: bool = False,
):
    raise ValueError("ws_gqa_bm64_tma_lag80_cpipe disabled due to local-memory spills on SM90a; use launch_ws_gqa_bm64_tma_p128_xpipe")


@gluon.jit
def _fwd_2cta_gqa_bm32_lag80_nst3_cpipe(
    Q, K_DESC, V_DESC, P16_DESC, P64_DESC, R, SINK, DS, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_TOK: gl.constexpr = 32
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BN == 64 and NST == 3)
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + 144 * DR)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM_TOK
    m1 = m0 + BM_SUB
    h_base = pid_kv * GQA
    kv_col = pid_kv * HD

    q0_reg = _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, sm_scale, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)
    gl.thread_barrier()

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p16_1 = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], P16_DESC.layout)
    p64_0 = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], P64_DESC.layout)
    p64_1 = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], P64_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    qm1 = m1 + (qr % BM_SUB)
    cp.async_copy_global_to_shared(
        q1_smem,
        Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
        mask=((qm1 < N) & (qh < GQA))[:, None],
    )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q1_smem, sm_scale, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m0 + (offs_r % BM_SUB)
    offs_m1 = m1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_min0 = gl.min(gl.where(mt0, lo_m0, 1073741824), 0)
    lo_min1 = gl.min(gl.where(mt1, lo_m1, 1073741824), 0)
    lo = gl.where(m0 < N, (gl.minimum(lo_min0, lo_min1) // BN) * BN, 0)
    hi = gl.minimum(N, m0 + BM_TOK)
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m0 + BM_SUB <= N, m0 - BN, -BN - 1)
    hi_lim1 = gl.where(m1 + BM_SUB <= N, m1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)
    as0 = gl.zeros([RM, BN], gl.float32, mma_s)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for s in gl.static_range(NST):
        if s < n_steps:
            ns = lo + s * BN
            b_init = bars.index(s)
            mbarrier.expect(b_init, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
            tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
            pr0 = REL - 1 - (m0 - ns + BM_SUB)
            tma.async_copy_global_to_shared(P16_DESC, [pr0 - 16, 0], b_init, p16_1.index(s))
            tma.async_copy_global_to_shared(P64_DESC, [pr0, 0], b_init, p64_1.index(s))
            tma.async_copy_global_to_shared(P64_DESC, [pr0 + 16, 0], b_init, p64_0.index(s))

    if n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, p16_1, p64_0, p64_1))
        fence_async_shared()
        ta0 = warpgroup_mma(r0_16, p64_1.index(0).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, p64_0.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()
        v0_init = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as0 = gl.convert_layout(v0_init.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)

        qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
        t1a_tok = warpgroup_mma(r1_16, p16_1.index(buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        t1b_tok = warpgroup_mma(r1_64, p64_1.index(buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
        if (n0 < lo_max0) | (n0 > hi_lim0):
            on0 = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

        pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=1, deps=(t1a_tok, t1b_tok))
        t_smem.slice(48, 16, dim=1).store(c16_1)
        t_smem.slice(64, 64, dim=1).store(c64_1)
        gl.thread_barrier()
        v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk1_tok = warpgroup_mma(q1_smem, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
        acc0, _ = warpgroup_mma_wait(num_outstanding=1, deps=(pv0_tok, p0_bf16))

        if step + 1 < n_steps:
            next_step = step + 1
            next_buf = next_step % NST
            mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p16_1, p64_0, p64_1))
            fence_async_shared()
            t0a_tok = warpgroup_mma(r0_16, p64_1.index(next_buf).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t0b_tok = warpgroup_mma(r0_64, p64_0.index(next_buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=2, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            c16_0n, c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_tok, t0b_tok))
            t_smem.slice(48, 16, dim=1).store(c16_0n)
            t_smem.slice(64, 64, dim=1).store(c64_0n)
            gl.thread_barrier()
            v0_n = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0_n.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            gl.thread_barrier()
        else:
            qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1 = warpgroup_mma(p1_bf16, vb, acc1)
            gl.thread_barrier()

        pf_step = step + NST
        if pf_step < n_steps:
            npf = lo + pf_step * BN
            b_pf = bars.index(buf)
            mbarrier.expect(b_pf, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
            tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
            pr0_pf = REL - 1 - (m0 - npf + BM_SUB)
            tma.async_copy_global_to_shared(P16_DESC, [pr0_pf - 16, 0], b_pf, p16_1.index(buf))
            tma.async_copy_global_to_shared(P64_DESC, [pr0_pf, 0], b_pf, p64_1.index(buf))
            tma.async_copy_global_to_shared(P64_DESC, [pr0_pf + 16, 0], b_pf, p64_0.index(buf))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m0 + (orow % BM_SUB)
    om1 = m1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


def launch_2cta_gqa_bm32_tma_lag80_cpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 3, pb_is_rev: bool = False,
):
    raise ValueError("2cta_gqa_bm32_tma_lag80_cpipe disabled due to local-memory spills on SM90a; use launch_2cta_gqa_bm32_tma_p128_xpipe")


# ==============================================================================
# v12: Single-P128_DESC 2D TMA (`_p64_sub` Reinterpret) + NST=6 WS Ring Buffer
#      + 2-CTA BM=32 P128 NST=3 cpipe + 3-CTA BM=16 lag80 cpipe (`maxnreg=168`)
# ==============================================================================
@gluon.jit
def _p64_sub(pb_slot, OFF: gl.constexpr):
    p_lay: gl.constexpr = gl.NVMMASharedLayout(32, 16)
    return pb_slot.slice(OFF, 16, dim=0)._reinterpret(gl.bfloat16, [64, 16], p_lay).permute([1, 0])


@gluon.jit
def _ws_producer_gqa_bm64_p128_tma(
    K_DESC, V_DESC, P128_DESC,
    k_smem, v_smem, p128_smem, full_bars, empty_bars,
    cfg_rel, lo, hi, m0, kv_col,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = p128_smem.shape[1]
    DR: gl.constexpr = p128_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and LAGW == 128 and DR == 16)
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, p128_smem))
        bar = full_bars.index(buf)
        mbarrier.expect(bar, KVP_BYTES)
        tma.async_copy_global_to_shared(K_DESC, [n0, kv_col], bar, k_smem.index(buf))
        tma.async_copy_global_to_shared(V_DESC, [n0, kv_col], bar, v_smem.index(buf))
        tma.async_copy_global_to_shared(P128_DESC, [REL - 1 - (m0 - n0 + BN), 0], bar, p128_smem.index(buf))


@gluon.jit
def _ws_consumer_gqa_bm64_tma_p128_cpipe(
    Q, R, SINK, DS, OUT, LSE,
    q1_wg, k_smem, v_smem, p128_smem, t_smem, full_bars, empty_bars,
    cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_CWG: gl.constexpr = 32
    BM_TOK: gl.constexpr = 64
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    DR: gl.constexpr = p128_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and DR == 16 and NST >= 2)

    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    gl.static_assert(GQA == 4 or GQA == 3)
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    OFF_P16_0: gl.constexpr = 16 if WG_ID == 1 else 48
    OFF_P64_0: gl.constexpr = 32 if WG_ID == 1 else 64
    OFF_P16_1: gl.constexpr = 0 if WG_ID == 1 else 32
    OFF_P64_1: gl.constexpr = 16 if WG_ID == 1 else 48

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    q_fac = 0.125 if SCALE_EIGHTH else sm_scale
    _scale_q_smem_slot(q1_wg, q_fac, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0 = gl.program_id(0) * BM_TOK
    m_s0 = m0 + WG_ID * BM_CWG
    m_s1 = m_s0 + BM_SUB
    h_base = gl.program_id(1) * GQA

    q0_reg = _load_packed_q_reg(Q, m_s0, h_base, sqn, sqh, N, q_fac, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m_s0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m_s1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m_s0 + (offs_r % BM_SUB)
    offs_m1 = m_s1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m_s0 + BM_SUB <= N, m_s0 - BN, -BN - 1)
    hi_lim1 = gl.where(m_s1 + BM_SUB <= N, m_s1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)
    as0 = gl.zeros([RM, BN], gl.float32, mma_s)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    if n_steps > 0:
        mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, p128_smem))
        fence_async_shared()
        pb0 = p128_smem.index(0)
        ta0 = warpgroup_mma(r0_16, pb0.slice(OFF_P16_0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, _p64_sub(pb0, OFF_P64_0), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()
        v0_init = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as0 = gl.convert_layout(v0_init.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pb = p128_smem.index(buf)

        qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
        t1a_tok = warpgroup_mma(r1_16, pb.slice(OFF_P16_1, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        t1b_tok = warpgroup_mma(r1_64, _p64_sub(pb, OFF_P64_1), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
        if (n0 < lo_max0) | (n0 > hi_lim0):
            on0 = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

        pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=1, deps=(t1a_tok, t1b_tok))
        t_smem.slice(48, 16, dim=1).store(c16_1)
        t_smem.slice(64, 64, dim=1).store(c64_1)
        gl.thread_barrier()
        v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk1_tok = warpgroup_mma(q1_wg, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
        acc0, _ = warpgroup_mma_wait(num_outstanding=1, deps=(pv0_tok, p0_bf16))

        if step + 1 < n_steps:
            next_step = step + 1
            next_buf = next_step % NST
            mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p128_smem))
            fence_async_shared()
            pb_n = p128_smem.index(next_buf)
            t0a_tok = warpgroup_mma(r0_16, pb_n.slice(OFF_P16_0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t0b_tok = warpgroup_mma(r0_64, _p64_sub(pb_n, OFF_P64_0), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=2, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            c16_0n, c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_tok, t0b_tok))
            t_smem.slice(48, 16, dim=1).store(c16_0n)
            t_smem.slice(64, 64, dim=1).store(c64_0n)
            gl.thread_barrier()
            v0_n = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0_n.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))
        else:
            qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1 = warpgroup_mma(p1_bf16, vb, acc1)
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m_s0 + (orow % BM_SUB)
    om1 = m_s1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


@gluon.jit
def _ws_fwd_gqa_bm64_tma_p128_cpipe(
    Q, K_DESC, V_DESC, P128_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BM == 64 and BN == 64 and DR == 16 and NST >= 2)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + 2 + (4 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM
    h_base = pid_kv * GQA
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p128_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P128_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    for s in gl.static_range(2):
        qm1 = (m0 + s * 32 + BM_SUB) + (qr % BM_SUB)
        cp.async_copy_global_to_shared(
            q1_smem.index(s),
            Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
            mask=((qm1 < N) & (qh < GQA))[:, None],
        )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P128_DESC, k_smem, v_smem, p128_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, pid_kv * HD)
    c0_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(0), k_smem, v_smem, p128_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    c1_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(1), k_smem, v_smem, p128_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_gqa_bm64_p128_tma, p_args),
         (_ws_consumer_gqa_bm64_tma_p128_cpipe, c0_args),
         (_ws_consumer_gqa_bm64_tma_p128_cpipe, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


def launch_ws_gqa_bm64_tma_p128_cpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 6, pb_is_rev: bool = False,
):
    raise ValueError("ws_gqa_bm64_tma_p128_cpipe disabled due to local-memory spills on SM90a; use launch_ws_gqa_bm64_tma_p128_xpipe")


@gluon.jit
def _fwd_2cta_gqa_bm32_p128_nst3_cpipe(
    Q, K_DESC, V_DESC, P128_DESC, R, SINK, DS, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_TOK: gl.constexpr = 32
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BN == 64 and NST == 3)
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM_TOK
    m1 = m0 + BM_SUB
    h_base = pid_kv * GQA
    kv_col = pid_kv * HD

    q0_reg = _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, sm_scale, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)
    gl.thread_barrier()

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p128_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P128_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    qm1 = m1 + (qr % BM_SUB)
    cp.async_copy_global_to_shared(
        q1_smem,
        Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
        mask=((qm1 < N) & (qh < GQA))[:, None],
    )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q1_smem, sm_scale, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m0 + (offs_r % BM_SUB)
    offs_m1 = m1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_min0 = gl.min(gl.where(mt0, lo_m0, 1073741824), 0)
    lo_min1 = gl.min(gl.where(mt1, lo_m1, 1073741824), 0)
    lo = gl.where(m0 < N, (gl.minimum(lo_min0, lo_min1) // BN) * BN, 0)
    hi = gl.minimum(N, m0 + BM_TOK)
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m0 + BM_SUB <= N, m0 - BN, -BN - 1)
    hi_lim1 = gl.where(m1 + BM_SUB <= N, m1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)
    as0 = gl.zeros([RM, BN], gl.float32, mma_s)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for s in gl.static_range(NST):
        if s < n_steps:
            ns = lo + s * BN
            b_init = bars.index(s)
            mbarrier.expect(b_init, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
            tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
            tma.async_copy_global_to_shared(P128_DESC, [REL - 1 - (m0 - ns + BM_TOK), 0], b_init, p128_smem.index(s))

    if n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, p128_smem))
        fence_async_shared()
        pb0 = p128_smem.index(0)
        ta0 = warpgroup_mma(r0_16, pb0.slice(16, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, _p64_sub(pb0, 32), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()
        v0_init = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as0 = gl.convert_layout(v0_init.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pb = p128_smem.index(buf)

        qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
        t1a_tok = warpgroup_mma(r1_16, pb.slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        t1b_tok = warpgroup_mma(r1_64, _p64_sub(pb, 16), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
        if (n0 < lo_max0) | (n0 > hi_lim0):
            on0 = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)

        pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=1, deps=(t1a_tok, t1b_tok))
        t_smem.slice(48, 16, dim=1).store(c16_1)
        t_smem.slice(64, 64, dim=1).store(c64_1)
        gl.thread_barrier()
        v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk1_tok = warpgroup_mma(q1_smem, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
        acc0, _ = warpgroup_mma_wait(num_outstanding=1, deps=(pv0_tok, p0_bf16))

        if step + 1 < n_steps:
            next_step = step + 1
            next_buf = next_step % NST
            mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p128_smem))
            fence_async_shared()
            pb_n = p128_smem.index(next_buf)
            t0a_tok = warpgroup_mma(r0_16, pb_n.slice(16, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t0b_tok = warpgroup_mma(r0_64, _p64_sub(pb_n, 32), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=2, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)

            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            c16_0n, c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0a_tok, t0b_tok))
            t_smem.slice(48, 16, dim=1).store(c16_0n)
            t_smem.slice(64, 64, dim=1).store(c64_0n)
            gl.thread_barrier()
            v0_n = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0_n.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            gl.thread_barrier()
        else:
            qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc1 = warpgroup_mma(p1_bf16, vb, acc1)
            gl.thread_barrier()

        pf_step = step + NST
        if pf_step < n_steps:
            npf = lo + pf_step * BN
            b_pf = bars.index(buf)
            mbarrier.expect(b_pf, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
            tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
            tma.async_copy_global_to_shared(P128_DESC, [REL - 1 - (m0 - npf + BM_TOK), 0], b_pf, p128_smem.index(buf))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m0 + (orow % BM_SUB)
    om1 = m1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


def launch_2cta_gqa_bm32_tma_p128_cpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 3, pb_is_rev: bool = False,
):
    raise ValueError("2cta_gqa_bm32_tma_p128_cpipe disabled due to local-memory spills on SM90a; use launch_2cta_gqa_bm32_tma_p128_xpipe")


@gluon.jit
def _fwd_3cta_gqa_bm16_lag80_cpipe(
    Q, K_DESC, V_DESC, P16_DESC, P64_DESC, R, SINK, DS, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_TOK: gl.constexpr = 16
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BN == 64 and NST == 2)
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + 80 * DR)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_TOK * LAGW, BM_TOK]], [RM, LAGW], [1, 0]
    )

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM_TOK
    h_base = pid_kv * GQA
    kv_col = pid_kv * HD

    q_reg = _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, sm_scale, GQA, HD, NW)
    r64 = _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA, DR, NW)
    r16 = gl.convert_layout(r64, dot_r16, assert_trivial=True)
    gl.thread_barrier()

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p16_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], P16_DESC.layout)
    p64_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], P64_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    gl.thread_barrier()

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + (offs_r % BM_TOK)
    offs_h = offs_r // BM_TOK
    mask_tok = offs_m < N
    mask_row = mask_tok & (offs_h < GQA)
    ds_m = gl.load(DS + offs_m, mask=mask_tok, other=1073741824)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_min = gl.min(gl.where(mask_tok, lo_m, 1073741824), 0)
    lo = gl.where(m0 < N, (lo_min // BN) * BN, 0)
    hi = gl.minimum(N, m0 + BM_TOK)
    lo_max = gl.max(gl.where(mask_tok, lo_m, 0), 0)
    hi_lim = gl.where(m0 + BM_TOK <= N, m0 - BN, -BN - 1)

    m_i = gl.load(SINK + (offs_m * ssn + (h_base + offs_h)), mask=mask_row, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    as0 = gl.zeros([RM, BN], gl.float32, mma_s)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for s in gl.static_range(NST):
        if s < n_steps:
            ns = lo + s * BN
            b_init = bars.index(s)
            mbarrier.expect(b_init, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
            tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
            pr0 = REL - 1 - (m0 - ns + BM_TOK)
            tma.async_copy_global_to_shared(P16_DESC, [pr0, 0], b_init, p16_smem.index(s))
            tma.async_copy_global_to_shared(P64_DESC, [pr0 + 16, 0], b_init, p64_smem.index(s))

    if n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, p16_smem, p64_smem))
        fence_async_shared()
        ta0 = warpgroup_mma(r16, p16_smem.index(0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r64, p64_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()
        v0_init = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as0 = gl.convert_layout(v0_init.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        qk_tok = warpgroup_mma(q_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)

        if step + 1 < n_steps:
            next_step = step + 1
            next_buf = next_step % NST
            mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
            fence_async_shared()
            ta_tok = warpgroup_mma(r16, p16_smem.index(next_buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            tb_tok = warpgroup_mma(r64, p64_smem.index(next_buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            qk = warpgroup_mma_wait(num_outstanding=2, deps=(qk_tok,))
            if (n0 < lo_max) | (n0 > hi_lim):
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(mask_tok, offs_m, -1)[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep_fma(qk, acc, m_i, l_i, HD, NW, USE_EXP2)

            pv_tok = warpgroup_mma(p_bf16, vb, acc, is_async=True)
            c16_n, c64_n = warpgroup_mma_wait(num_outstanding=1, deps=(ta_tok, tb_tok))
            t_smem.slice(48, 16, dim=1).store(c16_n)
            t_smem.slice(64, 64, dim=1).store(c64_n)
            gl.thread_barrier()
            v0_n = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0_n.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            acc, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok, p_bf16))
            gl.thread_barrier()
        else:
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
            if (n0 < lo_max) | (n0 > hi_lim):
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= gl.where(mask_tok, offs_m, -1)[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep_fma(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
            acc = warpgroup_mma(p_bf16, vb, acc)
            gl.thread_barrier()

        pf_step = step + NST
        if pf_step < n_steps:
            npf = lo + pf_step * BN
            b_pf = bars.index(buf)
            mbarrier.expect(b_pf, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
            tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
            pr_pf = REL - 1 - (m0 - npf + BM_TOK)
            tma.async_copy_global_to_shared(P16_DESC, [pr_pf, 0], b_pf, p16_smem.index(buf))
            tma.async_copy_global_to_shared(P64_DESC, [pr_pf + 16, 0], b_pf, p64_smem.index(buf))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + (orow % BM_TOK)
    oh = orow // BM_TOK
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_mask = ((om < N) & (oh < GQA))[:, None]
    gl.store(
        OUT + (om[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=o_mask,
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m * H + (h_base + offs_h)), m_i + gl.log(l_i), mask=mask_row)


def launch_3cta_gqa_bm16_tma_lag80_cpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 2, pb_is_rev: bool = False,
):
    raise ValueError("3cta_gqa_bm16_tma_lag80_cpipe disabled due to local-memory spills on SM90a; use launch_3cta_gqa_bm16_tma_lag80_xpipe")


# ==============================================================================
# v13: 100%-Zero-Spill (STL=0, LDL=0) 4-Regime Hopper Frontier:
#   1. Persistent 132-CTA Serpentine Cross-Work-Tile WS BM=64 P128 NST=6 Full-SS xpipe
#   2. Non-Persistent 2D-Grid WS BM=64 P128 NST=6 xpipe
#   3. 2-CTA BM=32 P128 NST=3 xpipe (ALL_BAND fast-skip)
#   4. 3-CTA BM=16 Single-P80_DESC NST=2 xpipe (`maxnreg=168`, ALL_BAND fast-skip)
# ==============================================================================
_NUM_SMS_CACHE: dict[int, int] = {}


def _get_num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        raise ValueError("CUDA device required for persistent WS kernel")
    idx = device.index if device.index is not None else 0
    n_sms = _NUM_SMS_CACHE.get(idx)
    if n_sms is None:
        n_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _NUM_SMS_CACHE[idx] = n_sms
    return n_sms


@gluon.jit
def _store_packed_q_smem(q_slot, Q, m_base, h_base, sqn, sqh, N, q_fac, GQA: gl.constexpr, HD: gl.constexpr, NW: gl.constexpr):
    BM_SUB: gl.constexpr = 16
    RM: gl.constexpr = 64
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    qm = m_base + (qr % BM_SUB)
    qv = gl.load(
        Q + (qm[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
        mask=((qm < N) & (qh < GQA))[:, None],
        other=0.0,
    )
    q_slot.store((qv.to(gl.float32) * q_fac).to(gl.bfloat16))


@gluon.jit
def _store_packed_r_smem(r_slot, R, m_base, h_base, srn, srh, N, GQA: gl.constexpr, DR: gl.constexpr, NW: gl.constexpr):
    BM_SUB: gl.constexpr = 16
    RM: gl.constexpr = 64
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    rr = gl.arange(0, RM, layout=gl.SliceLayout(1, rl))
    rh = rr // BM_SUB
    rd = gl.arange(0, DR, layout=gl.SliceLayout(0, rl))
    rm = m_base + (rr % BM_SUB)
    rv = gl.load(
        R + (rm[:, None] * srn + (h_base + rh)[:, None] * srh + rd[None, :]),
        mask=((rm < N) & (rh < GQA))[:, None],
        other=0.0,
    )
    r_slot.store(rv)


@gluon.jit
def _ws_pers_producer_gqa_bm64_p128_tma(
    K_DESC, V_DESC, P128_DESC, KVLO,
    k_smem, v_smem, p128_smem, full_bars, empty_bars,
    cfg_rel, cfg_kv, N,
):
    BM_TOK: gl.constexpr = 64
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = p128_smem.shape[1]
    DR: gl.constexpr = p128_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and LAGW == 128 and DR == 16 and NST >= 2)
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    KV: gl.constexpr = cfg_kv.shape[0]
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)

    pid_sm = gl.program_id(0)
    num_grid = gl.num_programs(0)
    num_m = gl.cdiv(N, BM_TOK)
    total_tiles = num_m * KV
    num_waves = gl.cdiv(total_tiles, num_grid)
    gstep = 0

    for wave in range(0, num_waves):
        lane = gl.where((wave & 1) != 0, num_grid - 1 - pid_sm, pid_sm)
        tile_idx = wave * num_grid + lane
        if tile_idx < total_tiles:
            pid_kv = tile_idx // num_m
            pid_m = tile_idx - pid_kv * num_m
            m0 = pid_m * BM_TOK
            kv_col = pid_kv * HD
            lo = gl.load(KVLO + pid_m)
            hi = gl.minimum(N, m0 + BM_TOK)
            n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
            for step in range(0, n_steps):
                g = gstep + step
                buf = g % NST
                if g >= NST:
                    mbarrier.wait(empty_bars.index(buf), ((g - NST) // NST) & 1, deps=(k_smem, v_smem, p128_smem))
                ns = lo + step * BN
                bar = full_bars.index(buf)
                mbarrier.expect(bar, KVP_BYTES)
                tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], bar, k_smem.index(buf))
                tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], bar, v_smem.index(buf))
                tma.async_copy_global_to_shared(P128_DESC, [REL - 1 - (m0 - ns + BN), 0], bar, p128_smem.index(buf))
            gstep += n_steps


@gluon.jit
def _ws_pers_consumer_gqa_bm64_tma_p128_xpipe(
    Q, R, SINK, DS, KVLO, OUT, LSE,
    q0_wg, q1_wg, r0_wg, r1_wg, k_smem, v_smem, p128_smem, t_smem, full_bars, empty_bars,
    cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_CWG: gl.constexpr = 32
    BM_TOK: gl.constexpr = 64
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    DR: gl.constexpr = p128_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and DR == 16 and NST >= 2)

    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    KV: gl.constexpr = H // GQA
    gl.static_assert(GQA == 4 or GQA == 3)
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    OFF_P16_0: gl.constexpr = 16 if WG_ID == 1 else 48
    OFF_P64_0: gl.constexpr = 32 if WG_ID == 1 else 64
    OFF_P16_1: gl.constexpr = 0 if WG_ID == 1 else 32
    OFF_P64_1: gl.constexpr = 16 if WG_ID == 1 else 48

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    pid_sm = gl.program_id(0)
    num_grid = gl.num_programs(0)
    num_m = gl.cdiv(N, BM_TOK)
    total_tiles = num_m * KV
    num_waves = gl.cdiv(total_tiles, num_grid)
    gstep = 0

    for wave in range(0, num_waves):
        lane = gl.where((wave & 1) != 0, num_grid - 1 - pid_sm, pid_sm)
        tile_idx = wave * num_grid + lane
        if tile_idx < total_tiles:
            pid_kv = tile_idx // num_m
            pid_m = tile_idx - pid_kv * num_m
            m0 = pid_m * BM_TOK
            m_s0 = m0 + WG_ID * BM_CWG
            m_s1 = m_s0 + BM_SUB
            h_base = pid_kv * GQA
            lo = gl.load(KVLO + pid_m)
            hi = gl.minimum(N, m0 + BM_TOK)
            q_fac = 0.125 if SCALE_EIGHTH else sm_scale

            gl.thread_barrier()
            _store_packed_q_smem(q0_wg, Q, m_s0, h_base, sqn, sqh, N, q_fac, GQA, HD, NW)
            _store_packed_q_smem(q1_wg, Q, m_s1, h_base, sqn, sqh, N, q_fac, GQA, HD, NW)
            _store_packed_r_smem(r0_wg, R, m_s0, h_base, srn, srh, N, GQA, DR, NW)
            _store_packed_r_smem(r1_wg, R, m_s1, h_base, srn, srh, N, GQA, DR, NW)
            gl.thread_barrier()
            fence_async_shared()

            offs_r = gl.arange(0, RM, layout=row_s)
            offs_h = offs_r // BM_SUB
            offs_m0 = m_s0 + (offs_r % BM_SUB)
            offs_m1 = m_s1 + (offs_r % BM_SUB)
            mt0 = offs_m0 < N
            mt1 = offs_m1 < N
            ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
            ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
            lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
            lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
            lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
            lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
            hi_lim0 = gl.where(m_s0 + BM_SUB <= N, m_s0 - BN, -BN - 1)
            hi_lim1 = gl.where(m_s1 + BM_SUB <= N, m_s1 - BN, -BN - 1)

            m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mt0 & (offs_h < GQA), other=0.0).to(gl.float32)
            m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mt1 & (offs_h < GQA), other=0.0).to(gl.float32)
            hi_m0 = gl.where(mt0, offs_m0, -1)
            hi_m1 = gl.where(mt1, offs_m1, -1)
            l0_i = gl.full([RM], 1.0, gl.float32, row_s)
            l1_i = gl.full([RM], 1.0, gl.float32, row_s)
            acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
            acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

            n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
            if n_steps > 0:
                buf0 = gstep % NST
                mbarrier.wait(full_bars.index(buf0), (gstep // NST) & 1, deps=(k_smem, v_smem, p128_smem))
                fence_async_shared()
                pb0 = p128_smem.index(buf0)
                ta0 = warpgroup_mma(r0_wg, pb0.slice(OFF_P16_0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                tb0 = warpgroup_mma(r0_wg, _p64_sub(pb0, OFF_P64_0), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                c16_0 = warpgroup_mma_wait(num_outstanding=1, deps=(ta0,))
                t_smem.slice(48, 16, dim=1).store(c16_0)
                c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(tb0,))
                t_smem.slice(64, 64, dim=1).store(c64_0)
                gl.thread_barrier()

            for step in range(0, n_steps):
                g = gstep + step
                n0 = lo + step * BN
                buf = g % NST
                kb = k_smem.index(buf)
                vb = v_smem.index(buf)
                pb = p128_smem.index(buf)
                v0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0 = gl.convert_layout(v0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()

                qk0_tok = warpgroup_mma(q0_wg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
                t1a_tok = warpgroup_mma(r1_wg, pb.slice(OFF_P16_1, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                t1b_tok = warpgroup_mma(r1_wg, _p64_sub(pb, OFF_P64_1), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
                if (n0 < lo_max0) | (n0 > hi_lim0):
                    on0 = n0 + gl.arange(0, BN, layout=col_s)
                    qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= hi_m0[:, None]), qk0, -float("inf"))
                p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
                c16_1 = warpgroup_mma_wait(num_outstanding=1, deps=(t1a_tok,))
                t_smem.slice(48, 16, dim=1).store(c16_1)
                c64_1 = warpgroup_mma_wait(num_outstanding=0, deps=(t1b_tok,))
                t_smem.slice(64, 64, dim=1).store(c64_1)
                gl.thread_barrier()

                v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                gl.thread_barrier()

                qk1_tok = warpgroup_mma(q1_wg, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
                pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
                qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
                if (n0 < lo_max1) | (n0 > hi_lim1):
                    on1 = n0 + gl.arange(0, BN, layout=col_s)
                    qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= hi_m1[:, None]), qk1, -float("inf"))
                p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
                acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

                if step + 1 < n_steps:
                    ng = g + 1
                    next_buf = ng % NST
                    mbarrier.wait(full_bars.index(next_buf), (ng // NST) & 1, deps=(k_smem, v_smem, p128_smem))
                    fence_async_shared()
                    pb_n = p128_smem.index(next_buf)
                    t0a_tok = warpgroup_mma(r0_wg, pb_n.slice(OFF_P16_0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                    t0b_tok = warpgroup_mma(r0_wg, _p64_sub(pb_n, OFF_P64_0), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                    pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                    c16_0n = warpgroup_mma_wait(num_outstanding=2, deps=(t0a_tok,))
                    t_smem.slice(48, 16, dim=1).store(c16_0n)
                    c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0b_tok,))
                    t_smem.slice(64, 64, dim=1).store(c64_0n)
                    acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                    gl.thread_barrier()
                    mbarrier.arrive(empty_bars.index(buf))
                else:
                    acc1 = warpgroup_mma(p1_bf16, vb, acc1)
                    gl.thread_barrier()
                    mbarrier.arrive(empty_bars.index(buf))

            gstep += n_steps
            orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
            oh = orow // BM_SUB
            od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
            om0 = m_s0 + (orow % BM_SUB)
            om1 = m_s1 + (orow % BM_SUB)
            gl.store(
                OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
                (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
                mask=((om0 < N) & (oh < GQA))[:, None],
            )
            gl.store(
                OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
                (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
                mask=((om1 < N) & (oh < GQA))[:, None],
            )
            if WRITE_LSE:
                er = gl.arange(0, RM, layout=row_s)
                eh = er // BM_SUB
                em0 = m_s0 + (er % BM_SUB)
                em1 = m_s1 + (er % BM_SUB)
                gl.store(LSE + (em0 * H + (h_base + eh)), m0_i + gl.log(l0_i), mask=(em0 < N) & (eh < GQA))
                gl.store(LSE + (em1 * H + (h_base + eh)), m1_i + gl.log(l1_i), mask=(em1 < N) & (eh < GQA))


@gluon.jit
def _ws_pers_fwd_gqa_bm64_tma_p128_xpipe(
    Q, K_DESC, V_DESC, P128_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    KV: gl.constexpr = H // GQA
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BM == 64 and BN == 64 and DR == 16 and NST >= 2)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    r_lay: gl.constexpr = gl.NVMMASharedLayout(32, 16)
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + 2 + (4 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [4, RM, HD], K_DESC.layout)
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [4, RM, DR], r_lay)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p128_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P128_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_kv = gl.allocate_shared_memory(gl.int64, [KV, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P128_DESC, KVLO, k_smem, v_smem, p128_smem, full_bars, empty_bars, cfg_rel, cfg_kv, N)
    c0_args = (Q, R, SINK, DS, KVLO, OUT, LSE, q_smem.index(0), q_smem.index(1), r_smem.index(0), r_smem.index(1), k_smem, v_smem, p128_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg0, sqn, sqh, srn, srh, ssn, N, sm_scale)
    c1_args = (Q, R, SINK, DS, KVLO, OUT, LSE, q_smem.index(2), q_smem.index(3), r_smem.index(2), r_smem.index(3), k_smem, v_smem, p128_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg1, sqn, sqh, srn, srh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_pers_producer_gqa_bm64_p128_tma, p_args),
         (_ws_pers_consumer_gqa_bm64_tma_p128_xpipe, c0_args),
         (_ws_pers_consumer_gqa_bm64_tma_p128_xpipe, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


def launch_ws_pers_gqa_bm64_tma_p128_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 6, pb_is_rev: bool = False, max_ctas: int = 0,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or gqa not in (3, 4)
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("ws_pers_gqa_bm64_tma_p128_xpipe preconditions not met")
    BM, BN, NST = 64, 64, nst
    total_tiles = triton.cdiv(N, BM) * KV
    cap_ctas = max_ctas if max_ctas > 0 else _get_num_sms(q.device)
    grid_ctas = max(1, min(total_tiles, cap_ctas))
    k_desc, v_desc, p128_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_pers_fwd_gqa_bm64_tma_p128_xpipe[(grid_ctas,)](
        q, k_desc, v_desc, p128_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


@gluon.jit
def _ws_consumer_gqa_bm64_tma_p128_xpipe(
    Q, R, SINK, DS, OUT, LSE,
    q1_wg, k_smem, v_smem, p128_smem, t_smem, full_bars, empty_bars,
    cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg,
    lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_CWG: gl.constexpr = 32
    BM_TOK: gl.constexpr = 64
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    DR: gl.constexpr = p128_smem.shape[2]
    gl.static_assert(BN == 64 and HD == 64 and DR == 16 and NST >= 2)

    H: gl.constexpr = cfg_h.shape[0]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    gl.static_assert(GQA == 4 or GQA == 3)
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    SCALE_EIGHTH: gl.constexpr = (FLAGS & 2) != 0
    USE_EXP2: gl.constexpr = (FLAGS & 4) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 8) != 0
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    OFF_P16_0: gl.constexpr = 16 if WG_ID == 1 else 48
    OFF_P64_0: gl.constexpr = 32 if WG_ID == 1 else 64
    OFF_P16_1: gl.constexpr = 0 if WG_ID == 1 else 32
    OFF_P64_1: gl.constexpr = 16 if WG_ID == 1 else 48

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    q_fac = 0.125 if SCALE_EIGHTH else sm_scale
    _scale_q_smem_slot(q1_wg, q_fac, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    m0 = gl.program_id(0) * BM_TOK
    m_s0 = m0 + WG_ID * BM_CWG
    m_s1 = m_s0 + BM_SUB
    h_base = gl.program_id(1) * GQA

    q0_reg = _load_packed_q_reg(Q, m_s0, h_base, sqn, sqh, N, q_fac, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m_s0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m_s1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m_s0 + (offs_r % BM_SUB)
    offs_m1 = m_s1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m_s0 + BM_SUB <= N, m_s0 - BN, -BN - 1)
    hi_lim1 = gl.where(m_s1 + BM_SUB <= N, m_s1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    if n_steps > 0:
        mbarrier.wait(full_bars.index(0), 0, deps=(k_smem, v_smem, p128_smem))
        fence_async_shared()
        pb0 = p128_smem.index(0)
        ta0 = warpgroup_mma(r0_16, pb0.slice(OFF_P16_0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, _p64_sub(pb0, OFF_P64_0), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pb = p128_smem.index(buf)
        v0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as0 = gl.convert_layout(v0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
        t1a_tok = warpgroup_mma(r1_16, pb.slice(OFF_P16_1, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        t1b_tok = warpgroup_mma(r1_64, _p64_sub(pb, OFF_P64_1), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
        if (n0 < lo_max0) | (n0 > hi_lim0):
            on0 = n0 + gl.arange(0, BN, layout=col_s)
            qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
        c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=0, deps=(t1a_tok, t1b_tok))
        t_smem.slice(48, 16, dim=1).store(c16_1)
        t_smem.slice(64, 64, dim=1).store(c64_1)
        gl.thread_barrier()

        v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
        as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        gl.thread_barrier()

        qk1_tok = warpgroup_mma(q1_wg, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
        pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
        if (n0 < lo_max1) | (n0 > hi_lim1):
            on1 = n0 + gl.arange(0, BN, layout=col_s)
            qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
        acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

        if step + 1 < n_steps:
            next_step = step + 1
            next_buf = next_step % NST
            mbarrier.wait(full_bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p128_smem))
            fence_async_shared()
            pb_n = p128_smem.index(next_buf)
            t0a_tok = warpgroup_mma(r0_16, pb_n.slice(OFF_P16_0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t0b_tok = warpgroup_mma(r0_64, _p64_sub(pb_n, OFF_P64_0), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            c16_0n = warpgroup_mma_wait(num_outstanding=2, deps=(t0a_tok,))
            t_smem.slice(48, 16, dim=1).store(c16_0n)
            c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0b_tok,))
            t_smem.slice(64, 64, dim=1).store(c64_0n)
            acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))
        else:
            acc1 = warpgroup_mma(p1_bf16, vb, acc1)
            gl.thread_barrier()
            mbarrier.arrive(empty_bars.index(buf))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m_s0 + (orow % BM_SUB)
    om1 = m_s1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


@gluon.jit
def _ws_fwd_gqa_bm64_tma_p128_xpipe(
    Q, K_DESC, V_DESC, P128_DESC, R, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, NST: gl.constexpr,
    WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BM == 64 and BN == 64 and DR == 16 and NST >= 2)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    FLAGS: gl.constexpr = 16 + (1 if WRITE_LSE else 0) + 2 + (4 if USE_EXP2 else 0) + (8 if IS_SLIDING else 0)
    WIN_TAG: gl.constexpr = (WINDOW // 64) if WINDOW > 0 else 1

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM
    h_base = pid_kv * GQA
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p128_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P128_DESC.layout)
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_h = gl.allocate_shared_memory(gl.int64, [H, 1], mbarrier.MBarrierLayout())
    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    for s in gl.static_range(2):
        qm1 = (m0 + s * 32 + BM_SUB) + (qr % BM_SUB)
        cp.async_copy_global_to_shared(
            q1_smem.index(s),
            Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
            mask=((qm1 < N) & (qh < GQA))[:, None],
        )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (K_DESC, V_DESC, P128_DESC, k_smem, v_smem, p128_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, pid_kv * HD)
    c0_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(0), k_smem, v_smem, p128_smem, t0_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg0, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    c1_args = (Q, R, SINK, DS, OUT, LSE, q1_smem.index(1), k_smem, v_smem, p128_smem, t1_smem, full_bars, empty_bars,
               cfg_h, cfg_gqa, cfg_flags, cfg_rel, cfg_win, cfg_wg1, lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale)
    gl.warp_specialize(
        [(_ws_producer_gqa_bm64_p128_tma, p_args),
         (_ws_consumer_gqa_bm64_tma_p128_xpipe, c0_args),
         (_ws_consumer_gqa_bm64_tma_p128_xpipe, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


def launch_ws_gqa_bm64_tma_p128_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 6, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or gqa not in (3, 4)
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("ws_gqa_bm64_tma_p128_xpipe preconditions not met")
    BM, BN, NST = 64, 64, nst
    k_desc, v_desc, p128_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _ws_fwd_gqa_bm64_tma_p128_xpipe[(triton.cdiv(N, BM), KV)](
        q, k_desc, v_desc, p128_desc, r, sinks_f, doc_start, kv_lo, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=4,
    )
    return out, lse


launch_ws_gqa_bm64_tma_p128 = launch_ws_gqa_bm64_tma_p128_xpipe


@gluon.jit
def _fwd_2cta_gqa_bm32_p128_nst3_xpipe(
    Q, K_DESC, V_DESC, P128_DESC, R, SINK, DS, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_SUB: gl.constexpr = 16
    BM_TOK: gl.constexpr = 32
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BN == 64 and NST == 3)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_SUB * LAGW, BM_SUB]], [RM, LAGW], [1, 0]
    )

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM_TOK
    m1 = m0 + BM_SUB
    h_base = pid_kv * GQA
    kv_col = pid_kv * HD

    q0_reg = _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, sm_scale, GQA, HD, NW)
    r0_64 = _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA, DR, NW)
    r1_64 = _load_packed_r_reg(R, m1, h_base, srn, srh, N, GQA, DR, NW)
    r0_16 = gl.convert_layout(r0_64, dot_r16, assert_trivial=True)
    r1_16 = gl.convert_layout(r1_64, dot_r16, assert_trivial=True)
    gl.thread_barrier()

    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], K_DESC.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p128_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], P128_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    qr = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
    qh = qr // BM_SUB
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
    qm1 = m1 + (qr % BM_SUB)
    cp.async_copy_global_to_shared(
        q1_smem,
        Q + (qm1[:, None] * sqn + (h_base + qh)[:, None] * sqh + qd[None, :]),
        mask=((qm1 < N) & (qh < GQA))[:, None],
    )
    cp.commit_group()
    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    _scale_q_smem_slot(q1_smem, sm_scale, RM, HD, NW)
    gl.thread_barrier()
    fence_async_shared()

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_h = offs_r // BM_SUB
    offs_m0 = m0 + (offs_r % BM_SUB)
    offs_m1 = m1 + (offs_r % BM_SUB)
    mt0 = offs_m0 < N
    mt1 = offs_m1 < N
    mr0 = mt0 & (offs_h < GQA)
    mr1 = mt1 & (offs_h < GQA)
    ds0 = gl.load(DS + offs_m0, mask=mt0, other=1073741824)
    ds1 = gl.load(DS + offs_m1, mask=mt1, other=1073741824)
    lo_m0 = gl.maximum(ds0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds0
    lo_m1 = gl.maximum(ds1, offs_m1 - (WINDOW - 1)) if IS_SLIDING else ds1
    lo_min0 = gl.min(gl.where(mt0, lo_m0, 1073741824), 0)
    lo_min1 = gl.min(gl.where(mt1, lo_m1, 1073741824), 0)
    lo = gl.where(m0 < N, (gl.minimum(lo_min0, lo_min1) // BN) * BN, 0)
    hi = gl.minimum(N, m0 + BM_TOK)
    lo_max0 = gl.max(gl.where(mt0, lo_m0, 0), 0)
    lo_max1 = gl.max(gl.where(mt1, lo_m1, 0), 0)
    hi_lim0 = gl.where(m0 + BM_SUB <= N, m0 - BN, -BN - 1)
    hi_lim1 = gl.where(m1 + BM_SUB <= N, m1 - BN, -BN - 1)

    m0_i = gl.load(SINK + (offs_m0 * ssn + (h_base + offs_h)), mask=mr0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + (offs_m1 * ssn + (h_base + offs_h)), mask=mr1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for s in gl.static_range(NST):
        if s < n_steps:
            ns = lo + s * BN
            b_init = bars.index(s)
            mbarrier.expect(b_init, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
            tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
            tma.async_copy_global_to_shared(P128_DESC, [REL - 1 - (m0 - ns + BM_TOK), 0], b_init, p128_smem.index(s))

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, p128_smem))
        fence_async_shared()
        pb0 = p128_smem.index(0)
        ta0 = warpgroup_mma(r0_16, pb0.slice(16, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r0_64, _p64_sub(pb0, 32), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0, c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(ta0, tb0))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pb = p128_smem.index(buf)
        if ALL_BAND:
            v0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk0_tok = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            t1a_tok = warpgroup_mma(r1_16, pb.slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
            t1b_tok = warpgroup_mma(r1_64, _p64_sub(pb, 16), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0 = warpgroup_mma_wait(num_outstanding=2, deps=(qk0_tok,))
            if (n0 < lo_max0) | (n0 > hi_lim0):
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0[None, :] >= lo_m0[:, None]) & (on0[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            c16_1, c64_1 = warpgroup_mma_wait(num_outstanding=0, deps=(t1a_tok, t1b_tok))
            t_smem.slice(48, 16, dim=1).store(c16_1)
            t_smem.slice(64, 64, dim=1).store(c64_1)
            gl.thread_barrier()

            v1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as1 = gl.convert_layout(v1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk1_tok = warpgroup_mma(q1_smem, kb.permute([1, 0]), as1, use_acc=True, is_async=True)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1 = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1[None, :] >= lo_m1[:, None]) & (on1[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            acc0, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16))

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p128_smem))
                fence_async_shared()
                pb_n = p128_smem.index(next_buf)
                t0a_tok = warpgroup_mma(r0_16, pb_n.slice(16, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                t0b_tok = warpgroup_mma(r0_64, _p64_sub(pb_n, 32), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
                c16_0n = warpgroup_mma_wait(num_outstanding=2, deps=(t0a_tok,))
                t_smem.slice(48, 16, dim=1).store(c16_0n)
                c64_0n = warpgroup_mma_wait(num_outstanding=1, deps=(t0b_tok,))
                t_smem.slice(64, 64, dim=1).store(c64_0n)
                acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_tok, p1_bf16))
                gl.thread_barrier()
            else:
                acc1 = warpgroup_mma(p1_bf16, vb, acc1)
                gl.thread_barrier()
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, p128_smem))
            fence_async_shared()
            has_bias = n0 + BN > m0 - REL + 1
            acc_s1 = gl.zeros([RM, BN], gl.float32, mma_s)
            if has_bias:
                t0a_fb = warpgroup_mma(r0_16, pb.slice(16, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                t0b_fb = warpgroup_mma(r0_64, _p64_sub(pb, 32), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                c16_0f, c64_0f = warpgroup_mma_wait(num_outstanding=0, deps=(t0a_fb, t0b_fb))
                t_smem.slice(48, 16, dim=1).store(c16_0f)
                t_smem.slice(64, 64, dim=1).store(c64_0f)
                gl.thread_barrier()
                v0_fb = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0_fb = gl.convert_layout(v0_fb.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                qk0 = warpgroup_mma(q0_reg, kb.permute([1, 0]), as0_fb, use_acc=True)
                gl.thread_barrier()
                t1a_fb = warpgroup_mma(r1_16, pb.slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                t1b_fb = warpgroup_mma(r1_64, _p64_sub(pb, 16), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                c16_1f, c64_1f = warpgroup_mma_wait(num_outstanding=0, deps=(t1a_fb, t1b_fb))
                t_smem.slice(48, 16, dim=1).store(c16_1f)
                t_smem.slice(64, 64, dim=1).store(c64_1f)
                gl.thread_barrier()
                v1_fb = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                acc_s1 = gl.convert_layout(v1_fb.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            else:
                qk0 = warpgroup_mma(q0_reg, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
            if (n0 < lo_max0) | (n0 > hi_lim0):
                on0_fb = n0 + gl.arange(0, BN, layout=col_s)
                qk0 = gl.where((on0_fb[None, :] >= lo_m0[:, None]) & (on0_fb[None, :] <= gl.where(mt0, offs_m0, -1)[:, None]), qk0, -float("inf"))
            qk1_tok = warpgroup_mma(q1_smem, kb.permute([1, 0]), acc_s1, use_acc=has_bias, is_async=True)
            p0_bf16, acc0, m0_i, l0_i = _softmax_prep_fma(qk0, acc0, m0_i, l0_i, HD, NW, USE_EXP2)
            pv0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if (n0 < lo_max1) | (n0 > hi_lim1):
                on1_fb = n0 + gl.arange(0, BN, layout=col_s)
                qk1 = gl.where((on1_fb[None, :] >= lo_m1[:, None]) & (on1_fb[None, :] <= gl.where(mt1, offs_m1, -1)[:, None]), qk1, -float("inf"))
            p1_bf16, acc1, m1_i, l1_i = _softmax_prep_fma(qk1, acc1, m1_i, l1_i, HD, NW, USE_EXP2)
            pv1_tok = warpgroup_mma(p1_bf16, vb, acc1, is_async=True)
            acc0, _, acc1, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv0_tok, p0_bf16, pv1_tok, p1_bf16))
            gl.thread_barrier()

        pf_step = step + NST
        if pf_step < n_steps:
            npf = lo + pf_step * BN
            b_pf = bars.index(buf)
            mbarrier.expect(b_pf, KVP_BYTES)
            tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
            tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
            tma.async_copy_global_to_shared(P128_DESC, [REL - 1 - (m0 - npf + BM_TOK), 0], b_pf, p128_smem.index(buf))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    oh = orow // BM_SUB
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    om0 = m0 + (orow % BM_SUB)
    om1 = m1 + (orow % BM_SUB)
    gl.store(
        OUT + (om0[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om0 < N) & (oh < GQA))[:, None],
    )
    gl.store(
        OUT + (om1[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc1 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om1 < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m0 * H + (h_base + offs_h)), m0_i + gl.log(l0_i), mask=mr0)
        gl.store(LSE + (offs_m1 * H + (h_base + offs_h)), m1_i + gl.log(l1_i), mask=mr1)


def launch_2cta_gqa_bm32_tma_p128_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 3, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or gqa not in (3, 4)
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("2cta_gqa_bm32_tma_p128_xpipe preconditions not met")
    BN, NW, NST = 64, 4, nst
    k_desc, v_desc, p128_desc = _make_kvp_tma_descs(k, v, pb, pw_rows=128, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_2cta_gqa_bm32_p128_nst3_xpipe[(triton.cdiv(N, 32), KV)](
        q, k_desc, v_desc, p128_desc, r, sinks_f, doc_start, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BN=BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW,
    )
    return out, lse


launch_2cta_gqa_bm32_tma_p128 = launch_2cta_gqa_bm32_tma_p128_xpipe


@gluon.jit
def _fwd_3cta_gqa_bm16_lag80_nst2_xpipe(
    Q, K_DESC, V_DESC, P16_DESC, P64_DESC, R, SINK, DS, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    H: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr,
    REL: gl.constexpr, WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr,
    BN: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr, USE_EXP2: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM_TOK: gl.constexpr = 16
    RM: gl.constexpr = 64
    LAGW: gl.constexpr = 128
    gl.static_assert((GQA == 4 or GQA == 3) and HD == 64 and BN == 64 and NST == 2)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KV_BYTES: gl.constexpr = 2 * 2 * BN * HD
    KVP_BYTES: gl.constexpr = 2 * (2 * BN * HD + 80 * DR)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    dot_r16: gl.constexpr = gl.DotOperandLayout(0, mma16, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM_TOK * LAGW, BM_TOK]], [RM, LAGW], [1, 0]
    )

    pid_m = gl.program_id(0)
    pid_kv = gl.program_id(1)
    m0 = pid_m * BM_TOK
    h_base = pid_kv * GQA
    kv_col = pid_kv * HD

    q_reg = _load_packed_q_reg(Q, m0, h_base, sqn, sqh, N, sm_scale, GQA, HD, NW)
    r64 = _load_packed_r_reg(R, m0, h_base, srn, srh, N, GQA, DR, NW)
    r16 = gl.convert_layout(r64, dot_r16, assert_trivial=True)
    gl.thread_barrier()

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], K_DESC.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], V_DESC.layout)
    p16_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 16, DR], P16_DESC.layout)
    p64_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], P64_DESC.layout)
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars.index(s), count=1)
    fence_async_shared()
    gl.thread_barrier()

    offs_r = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + (offs_r % BM_TOK)
    offs_h = offs_r // BM_TOK
    mask_tok = offs_m < N
    mask_row = mask_tok & (offs_h < GQA)
    ds_m = gl.load(DS + offs_m, mask=mask_tok, other=1073741824)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    lo_min = gl.min(gl.where(mask_tok, lo_m, 1073741824), 0)
    lo = gl.where(m0 < N, (lo_min // BN) * BN, 0)
    hi = gl.minimum(N, m0 + BM_TOK)
    lo_max = gl.max(gl.where(mask_tok, lo_m, 0), 0)
    hi_lim = gl.where(m0 + BM_TOK <= N, m0 - BN, -BN - 1)
    hi_m = gl.where(mask_tok, offs_m, -1)

    m_i = gl.load(SINK + (offs_m * ssn + (h_base + offs_h)), mask=mask_row, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)

    n_steps = gl.cdiv(gl.maximum(0, hi - lo), BN)
    for s in gl.static_range(NST):
        if s < n_steps:
            ns = lo + s * BN
            b_init = bars.index(s)
            if ALL_BAND:
                pr0 = REL - 1 - (m0 - ns + BM_TOK)
                mbarrier.expect(b_init, KVP_BYTES)
                tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
                tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
                tma.async_copy_global_to_shared(P16_DESC, [pr0, 0], b_init, p16_smem.index(s))
                tma.async_copy_global_to_shared(P64_DESC, [pr0 + 16, 0], b_init, p64_smem.index(s))
            else:
                if (ns + BN) > (m0 - REL + 1):
                    pr0 = REL - 1 - (m0 - ns + BM_TOK)
                    mbarrier.expect(b_init, KVP_BYTES)
                    tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
                    tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))
                    tma.async_copy_global_to_shared(P16_DESC, [pr0, 0], b_init, p16_smem.index(s))
                    tma.async_copy_global_to_shared(P64_DESC, [pr0 + 16, 0], b_init, p64_smem.index(s))
                else:
                    mbarrier.expect(b_init, KV_BYTES)
                    tma.async_copy_global_to_shared(K_DESC, [ns, kv_col], b_init, k_smem.index(s))
                    tma.async_copy_global_to_shared(V_DESC, [ns, kv_col], b_init, v_smem.index(s))

    if ALL_BAND and n_steps > 0:
        mbarrier.wait(bars.index(0), 0, deps=(k_smem, v_smem, p16_smem, p64_smem))
        fence_async_shared()
        ta0 = warpgroup_mma(r16, p16_smem.index(0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
        tb0 = warpgroup_mma(r64, p64_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
        c16_0 = warpgroup_mma_wait(num_outstanding=1, deps=(ta0,))
        t_smem.slice(48, 16, dim=1).store(c16_0)
        c64_0 = warpgroup_mma_wait(num_outstanding=0, deps=(tb0,))
        t_smem.slice(64, 64, dim=1).store(c64_0)
        gl.thread_barrier()

    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        if ALL_BAND:
            v0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            as0 = gl.convert_layout(v0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            gl.thread_barrier()

            qk_tok = warpgroup_mma(q_reg, kb.permute([1, 0]), as0, use_acc=True, is_async=True)
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
            if (n0 < lo_max) | (n0 > hi_lim):
                on0 = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on0[None, :] >= lo_m[:, None]) & (on0[None, :] <= hi_m[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep_fma(qk, acc, m_i, l_i, HD, NW, USE_EXP2)

            if step + 1 < n_steps:
                next_step = step + 1
                next_buf = next_step % NST
                mbarrier.wait(bars.index(next_buf), (next_step // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
                fence_async_shared()
                ta_n = warpgroup_mma(r16, p16_smem.index(next_buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                tb_n = warpgroup_mma(r64, p64_smem.index(next_buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                pv_tok = warpgroup_mma(p_bf16, vb, acc, is_async=True)
                c16_n = warpgroup_mma_wait(num_outstanding=2, deps=(ta_n,))
                t_smem.slice(48, 16, dim=1).store(c16_n)
                c64_n = warpgroup_mma_wait(num_outstanding=1, deps=(tb_n,))
                t_smem.slice(64, 64, dim=1).store(c64_n)
                acc, _ = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok, p_bf16))
                gl.thread_barrier()
            else:
                acc = warpgroup_mma(p_bf16, vb, acc)
                gl.thread_barrier()
        else:
            mbarrier.wait(bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, p16_smem, p64_smem))
            fence_async_shared()
            has_bias = n0 + BN > m0 - REL + 1
            if has_bias:
                ta_fb = warpgroup_mma(r16, p16_smem.index(buf).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma16), use_acc=False, is_async=True)
                tb_fb = warpgroup_mma(r64, p64_smem.index(buf).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_s), use_acc=False, is_async=True)
                c16_fb = warpgroup_mma_wait(num_outstanding=1, deps=(ta_fb,))
                t_smem.slice(48, 16, dim=1).store(c16_fb)
                c64_fb = warpgroup_mma_wait(num_outstanding=0, deps=(tb_fb,))
                t_smem.slice(64, 64, dim=1).store(c64_fb)
                gl.thread_barrier()
                v0_fb = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                as0_fb = gl.convert_layout(v0_fb.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                qk = warpgroup_mma(q_reg, kb.permute([1, 0]), as0_fb, use_acc=True)
                gl.thread_barrier()
            else:
                qk = warpgroup_mma(q_reg, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
            if (n0 < lo_max) | (n0 > hi_lim):
                on_fb = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((on_fb[None, :] >= lo_m[:, None]) & (on_fb[None, :] <= hi_m[:, None]), qk, -float("inf"))
            p_bf16, acc, m_i, l_i = _softmax_prep_fma(qk, acc, m_i, l_i, HD, NW, USE_EXP2)
            acc = warpgroup_mma(p_bf16, vb, acc)
            gl.thread_barrier()

        pf_step = step + NST
        if pf_step < n_steps:
            npf = lo + pf_step * BN
            b_pf = bars.index(buf)
            if ALL_BAND:
                prf = REL - 1 - (m0 - npf + BM_TOK)
                mbarrier.expect(b_pf, KVP_BYTES)
                tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
                tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
                tma.async_copy_global_to_shared(P16_DESC, [prf, 0], b_pf, p16_smem.index(buf))
                tma.async_copy_global_to_shared(P64_DESC, [prf + 16, 0], b_pf, p64_smem.index(buf))
            else:
                if (npf + BN) > (m0 - REL + 1):
                    prf = REL - 1 - (m0 - npf + BM_TOK)
                    mbarrier.expect(b_pf, KVP_BYTES)
                    tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
                    tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))
                    tma.async_copy_global_to_shared(P16_DESC, [prf, 0], b_pf, p16_smem.index(buf))
                    tma.async_copy_global_to_shared(P64_DESC, [prf + 16, 0], b_pf, p64_smem.index(buf))
                else:
                    mbarrier.expect(b_pf, KV_BYTES)
                    tma.async_copy_global_to_shared(K_DESC, [npf, kv_col], b_pf, k_smem.index(buf))
                    tma.async_copy_global_to_shared(V_DESC, [npf, kv_col], b_pf, v_smem.index(buf))

    for s in gl.static_range(NST):
        mbarrier.invalidate(bars.index(s))

    orow = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + (orow % BM_TOK)
    oh = orow // BM_TOK
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(
        OUT + (om[:, None] * sqn + (h_base + oh)[:, None] * sqh + od[None, :]),
        (acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]).to(gl.bfloat16),
        mask=((om < N) & (oh < GQA))[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + (offs_m * H + (h_base + offs_h)), m_i + gl.log(l_i), mask=mask_row)


def launch_3cta_gqa_bm16_tma_lag80_xpipe(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    need_lse: bool = True, use_exp2: bool = True, nst: int = 2, pb_is_rev: bool = False,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    if (
        not can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
        or HD != 64
        or gqa not in (3, 4)
        or rel_ext % 64 != 0
        or (is_sliding and (window < 64 or window % 64 != 0))
    ):
        raise ValueError("3cta_gqa_bm16_tma_lag80_xpipe preconditions not met")
    BN, NW, NST = 64, 4, nst
    k_desc, v_desc, p16_desc, p64_desc = _make_kvp_lag80_tma_descs(k, v, pb, pb_is_rev=pb_is_rev)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device) if need_lse else None
    lse_arg = lse if need_lse else sinks_f
    _fwd_3cta_gqa_bm16_lag80_nst2_xpipe[(triton.cdiv(N, 16), KV)](
        q, k_desc, v_desc, p16_desc, p64_desc, r, sinks_f, doc_start, out, lse_arg,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        H=H, GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BN=BN, NST=NST, WRITE_LSE=need_lse, USE_EXP2=use_exp2, num_warps=NW, maxnreg=168,
    )
    return out, lse


def _make_cand(name: str, fn, rev_fn=None, pers_fn=None):
    fn.__name__ = name
    if rev_fn is not None:
        rev_fn.__name__ = name
        fn._sr08_rev_fn = rev_fn
    if pers_fn is not None:
        pers_fn.__name__ = name
        fn._sr08_pers_fn = pers_fn
    return (name, fn)


def get_variant_runners(
    gqa: int,
    include_ws: bool | None = None,
    include_exp2: bool | None = None,
    include_tma: bool | None = None,
    bench_all: bool = False,
):
    """Return ordered `(name, runner)` list valid for `gqa = H // KV` (100% zero-spill active set when `bench_all=False`)."""
    if include_ws is None:
        include_ws = os.environ.get("SR08_WS", "1") == "1"
    if include_exp2 is None:
        include_exp2 = os.environ.get("SR08_EXP2", "1") == "1"
    if include_tma is None:
        include_tma = os.environ.get("SR08_TMA", "1") == "1"

    cands = []
    if gqa == 4:
        if include_ws and include_exp2 and include_tma:
            cands.append(_make_cand(
                "sr08_ws_pers_gqa_bm64_tma_p128_nst6_xpipe",
                lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_pers_gqa_bm64_tma_p128_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_pers_gqa_bm64_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_pers_gqa_bm64_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True, max_ctas=17),
            ))
            cands.append(_make_cand(
                "sr08_ws_gqa_bm64_tma_p128_nst6_xpipe",
                lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True),
            ))
            cands.append(_make_cand(
                "sr08_ws_gqa4_tma_xpipe",
                lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa4_tma_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa4_tma_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5, pb_is_rev=True),
            ))
            if bench_all:
                cands.append(_make_cand(
                    "sr08_ws_gqa_bm64_tma_p128_nst6_cpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_ws_gqa_bm64_tma_lag80_cpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_ws_gqa_bm64_tma_lag80",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5, pb_is_rev=True),
                ))
        if include_exp2:
            if include_tma:
                cands.append(_make_cand(
                    "sr08_2cta_gqa_bm32_tma_p128_xpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_3cta_gqa_bm16_tma_lag80_xpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_2cta_hp2_tma_nst3",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_nst3(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_nst3(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                ))
                if bench_all:
                    cands.append(_make_cand(
                        "sr08_2cta_gqa_bm32_tma_p128_cpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_2cta_gqa_bm32_tma_lag80_cpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_3cta_gqa_bm16_tma_lag80_cpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_2cta_gqa_bm32_tma_lag80",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_3cta_gqa_bm16_tma_lag80",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_2cta_hp2_tma_xpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                    ))
            cands.append(_make_cand("sr08_2cta_hp2_xpipe", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_2cta_hp2_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True)))
            if bench_all:
                cands.append(_make_cand("sr08_2cta_hp2_qs_pv1", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                        launch_2cta_hp2_qscale(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, pv0_early=True)))
            cands.append(_make_cand("sr08_w8_gqa4_xpipe", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_nw8_2pass_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=4, need_lse=nl, use_exp2=True)))
        else:
            cands.append(_make_cand("sr08_w8_gqa4", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_nw8_2pass(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=4, need_lse=nl, use_exp2=False)))
    elif gqa % 2 == 0:
        if include_exp2:
            if include_tma:
                cands.append(_make_cand(
                    "sr08_2cta_hp2_tma_nst3",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_nst3(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_nst3(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                ))
                if bench_all:
                    cands.append(_make_cand(
                        "sr08_2cta_hp2_tma_xpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_hp2_tma_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                    ))
            cands.append(_make_cand("sr08_2cta_hp2_xpipe", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_2cta_hp2_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True)))
            if bench_all:
                cands.append(_make_cand("sr08_2cta_hp2_qs_pv1", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                        launch_2cta_hp2_qscale(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, pv0_early=True)))
        else:
            cands.append(_make_cand("sr08_w4_hp2", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_nw4_hp2(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=False)))
    if gqa == 3:
        if include_ws and include_exp2 and include_tma:
            cands.append(_make_cand(
                "sr08_ws_pers_gqa_bm64_tma_p128_nst6_xpipe",
                lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_pers_gqa_bm64_tma_p128_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_pers_gqa_bm64_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_pers_gqa_bm64_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True, max_ctas=17),
            ))
            cands.append(_make_cand(
                "sr08_ws_gqa_bm64_tma_p128_nst6_xpipe",
                lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True),
            ))
            cands.append(_make_cand(
                "sr08_ws_gqa3_3wg_tma_xpipe",
                lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa3_3wg_tma_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=4),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa3_3wg_tma_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=4, pb_is_rev=True),
            ))
            if bench_all:
                cands.append(_make_cand(
                    "sr08_ws_gqa_bm64_tma_p128_nst6_cpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_p128_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=6, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_ws_gqa_bm64_tma_lag80_cpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_ws_gqa_bm64_tma_lag80",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa_bm64_tma_lag80(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=5, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_ws_gqa3p_tma_s192",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_ws_gqa3_pair_tma_s192(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=4),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_ws_gqa3_pair_tma_s192(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=4, pb_is_rev=True),
                ))
        if include_exp2:
            if include_tma:
                cands.append(_make_cand(
                    "sr08_2cta_gqa_bm32_tma_p128_xpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                ))
                cands.append(_make_cand(
                    "sr08_3cta_gqa_bm16_tma_lag80_xpipe",
                    lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                    lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                ))
                if bench_all:
                    cands.append(_make_cand(
                        "sr08_2cta_gqa_bm32_tma_p128_cpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_p128_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_2cta_gqa_bm32_tma_lag80_cpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_3cta_gqa_bm16_tma_lag80_cpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_cpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80_cpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_2cta_gqa_bm32_tma_lag80",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa_bm32_tma_lag80(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=3, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_3cta_gqa_bm16_tma_lag80",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_3cta_gqa_bm16_tma_lag80(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                    ))
                    cands.append(_make_cand(
                        "sr08_2cta_gqa3_tma_xpipe",
                        lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa3_tma_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                        lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_2cta_gqa3_tma_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
                    ))
        if bench_all:
            if not include_tma:
                pass
            cands.append(_make_cand("sr08_2cta_gqa3_qs", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_2cta_gqa3_qscale(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True)))
            cands.append(_make_cand("sr08_w8_gqa3_xpipe", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_nw8_2pass_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=3, need_lse=nl, use_exp2=True)))
        elif include_exp2:
            cands.append(_make_cand("sr08_w8_gqa3_xpipe", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_nw8_2pass_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=3, need_lse=nl, use_exp2=True)))
        else:
            cands.append(_make_cand("sr08_w8_gqa3", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_nw8_2pass(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=3, need_lse=nl, use_exp2=False)))
            cands.append(_make_cand("sr08_w4_gqa3", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                    launch_nw4_multi(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=3, nst=2, fuse_scale=True, need_lse=nl, use_exp2=False)))
    if include_exp2:
        if include_tma and (bench_all or gqa not in (3, 4)):
            cands.append(_make_cand(
                "sr08_3cta_hp1_tma_xpipe",
                lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl: launch_3cta_hp1_tma_xpipe(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2),
                lambda q, k, v, r, pbr, sf, ds, kl, sl, w, re, nl: launch_3cta_hp1_tma_xpipe(q, k, v, r, pbr, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True, nst=2, pb_is_rev=True),
            ))
        cands.append(_make_cand("sr08_w4_3cta_e2", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                launch_nw4_3cta(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl, use_exp2=True)))
    else:
        cands.append(_make_cand("sr08_w4_hp1", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                                launch_nw4_multi(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=1, nst=3, fuse_scale=False, need_lse=nl, use_exp2=False)))
    return cands


def _verify_candidate_synth(
    vname: str,
    fn,
    device: torch.device,
    h: int,
    kv: int,
    hd: int,
    dr: int,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    block_bounds_fn,
) -> bool:
    """One-time synthetic odd-N (1573 = 25 tiles > 4*NST) multi-doc scaled-bias ring-wraparound + multi-wave serpentine + nolse + det check."""
    skey = (device.index if device.index is not None else 0, h, kv, hd, dr, bool(is_sliding), int(window), int(rel_ext), vname)
    cached = _SR08_SYNTH_OK.get(skey)
    if cached is not None:
        return cached
    ok = False
    try:
        n_s = 1573
        gen = torch.Generator(device=device).manual_seed(9008 + h * 17 + int(is_sliding))
        q_s = torch.randn((n_s, h, hd), generator=gen, device=device, dtype=torch.bfloat16)
        k_s = torch.randn((n_s, kv, hd), generator=gen, device=device, dtype=torch.bfloat16)
        v_s = torch.randn((n_s, kv, hd), generator=gen, device=device, dtype=torch.bfloat16)
        r_s = torch.randn((n_s, h, dr), generator=gen, device=device, dtype=torch.bfloat16)
        p_raw = torch.randn((rel_ext, dr), generator=gen, device=device, dtype=torch.float32) * 0.6
        pb_s = p_raw.to(torch.bfloat16).contiguous()
        sinks_s = torch.randn((n_s, h), generator=gen, device=device, dtype=torch.float32)
        ds_s = torch.empty(n_s, dtype=torch.int32, device=device)
        de_s = torch.empty(n_s, dtype=torch.int32, device=device)
        for a, b in ((0, 317), (317, 941), (941, 1300), (1300, n_s)):
            ds_s[a:b] = a
            de_s[a:b] = b
        if block_bounds_fn is not None:
            kv_lo_s, _ = block_bounds_fn(ds_s, de_s, n_s, is_sliding, window, 64, 64)
        else:
            q_tiles = (n_s + 63) // 64
            pad = q_tiles * 64 - n_s
            ds_p = torch.nn.functional.pad(ds_s, (0, pad), value=n_s) if pad else ds_s
            q_idx = torch.arange(q_tiles * 64, device=device, dtype=torch.int32)
            lo_tok = torch.maximum(ds_p, q_idx - (window - 1)) if is_sliding else ds_p
            kv_lo_s = (lo_tok.view(q_tiles, 64).min(dim=-1).values // 64) * 64
        o_ref, l_ref = launch_nw4_multi(
            q_s, k_s, v_s, r_s, pb_s, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext,
            hp=1, nst=3, fuse_scale=False, need_lse=True, use_exp2=False,
        )
        o_c, l_c = fn(q_s, k_s, v_s, r_s, pb_s, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext, True)
        ro, mo = _rel_err(o_c, o_ref)
        rl, ml = _rel_err(l_c, l_ref)
        if ro <= 5e-3 and mo <= 3e-2 and rl <= 5e-3 and ml <= 3e-2:
            o_nl, l_nl = fn(q_s, k_s, v_s, r_s, pb_s, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext, False)
            if l_nl is None and torch.equal(o_nl, o_c):
                det_ok = True
                for _ in range(16):
                    o_r, l_r = fn(q_s, k_s, v_s, r_s, pb_s, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext, True)
                    if not torch.equal(o_r, o_c) or not torch.equal(l_r, l_c):
                        det_ok = False
                        break
                rev_fn = getattr(fn, "_sr08_rev_fn", None)
                pbr_s = _prep_pb_rev_bf16(p_raw) if rev_fn is not None else None
                if det_ok and rev_fn is not None:
                    o_rv, l_rv = rev_fn(q_s, k_s, v_s, r_s, pbr_s, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext, True)
                    o_rv_nl, l_rv_nl = rev_fn(q_s, k_s, v_s, r_s, pbr_s, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext, False)
                    if not (torch.equal(o_rv, o_c) and torch.equal(l_rv, l_c) and l_rv_nl is None and torch.equal(o_rv_nl, o_c)):
                        fn._sr08_rev_fn = None
                pers_fn = getattr(fn, "_sr08_pers_fn", None)
                if det_ok and pers_fn is not None:
                    pbr_p = pbr_s if pbr_s is not None else _prep_pb_rev_bf16(p_raw)
                    o_ps, l_ps = pers_fn(q_s, k_s, v_s, r_s, pbr_p, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext, True)
                    o_ps_nl, l_ps_nl = pers_fn(q_s, k_s, v_s, r_s, pbr_p, sinks_s, ds_s, kv_lo_s, is_sliding, window, rel_ext, False)
                    if not (torch.equal(o_ps, o_c) and torch.equal(l_ps, l_c) and l_ps_nl is None and torch.equal(o_ps_nl, o_c)):
                        det_ok = False
                ok = det_ok
    except Exception:
        ok = False
    _SR08_SYNTH_OK[skey] = ok
    return ok


def _default_block_bounds_bm64(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int):
    if _IAF_MOD is not None and hasattr(_IAF_MOD, "_block_bounds"):
        return _IAF_MOD._block_bounds(doc_start, doc_end, N, is_sliding, window, 64, 64)
    q_tiles = (N + 63) // 64
    pad = q_tiles * 64 - N
    ds_p = torch.nn.functional.pad(doc_start, (0, pad), value=N) if pad else doc_start
    q_idx = torch.arange(q_tiles * 64, device=doc_start.device, dtype=torch.int32)
    lo_tok = torch.maximum(ds_p, q_idx - (window - 1)) if is_sliding else ds_p
    kv_lo = (lo_tok.view(q_tiles, 64).min(dim=-1).values // 64) * 64
    return kv_lo, None


def band_fwd_a1(
    q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
    block_bounds_fn=None, need_lse: bool = True,
):
    """Unified 11-arg (+ optional `block_bounds_fn`, `need_lse`) A1 forward entrypoint."""
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if block_bounds_fn is not None:
        kv_lo, _ = block_bounds_fn(doc_start, doc_end, N, is_sliding, window, 64, 64)
    else:
        kv_lo, _ = _default_block_bounds_bm64(doc_start, doc_end, N, is_sliding, window)

    tma_ok = can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR)
    n_bucket = 1 if N < 16384 else 2
    key = (n_bucket, bool(is_sliding), int(window), int(rel_ext), H, KV, HD, tma_ok)
    runner = _SR08_PICK.get(key)
    if N >= 512 and runner is not None:
        rev_fn = getattr(runner, "_sr08_rev_fn", None)
        if rev_fn is not None:
            pb_rev = _prep_pb_rev_bf16(P)
            return rev_fn(q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse)
        pb = P if P.dtype == torch.bfloat16 and P.is_contiguous() else P.to(torch.bfloat16).contiguous()
        return runner(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse)

    pb = P if P.dtype == torch.bfloat16 and P.is_contiguous() else P.to(torch.bfloat16).contiguous()
    capturing = q.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    # Fast-path tiny N (< 512, e.g. stateless_probe_init x_warm N <= 33) or cold CUDA-Graph stream capture
    # directly to deterministic zero-spill single-WG non-WS without host synchronize() / .equal() or caching a 1-tile pick.
    if N < 512 or (runner is None and capturing):
        gqa = H // KV
        use_exp2 = os.environ.get("SR08_EXP2", "1") == "1"
        if use_exp2 and (gqa % 2 == 0) and (rel_ext % 64 == 0) and ((not is_sliding) or (window >= 64 and window % 64 == 0)):
            return launch_2cta_hp2_xpipe(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse=need_lse, use_exp2=True)
        if use_exp2 and (gqa == 3) and (rel_ext % 64 == 0) and ((not is_sliding) or (window >= 64 and window % 64 == 0)):
            return launch_nw8_2pass_xpipe(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, hp=3, need_lse=need_lse, use_exp2=True)
        if use_exp2:
            return launch_nw4_3cta(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse=need_lse, use_exp2=True)
        return launch_nw4_multi(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, hp=1, nst=3, fuse_scale=False, need_lse=need_lse, use_exp2=False)

    if runner is None:
        cands = get_variant_runners(H // KV, include_tma=(None if tma_ok else False))
        pb_rev = _prep_pb_rev_bf16(P) if tma_ok else None
        if len(cands) == 1:
            runner = cands[0][1]
        else:
            det_reps = max(0, int(os.environ.get("SR08_DET_REPS", "32")))
            with torch.no_grad():
                ref_fn = cands[-1][1]  # sr08_w4_3cta_e2 / sr08_w4_hp1
                o_ref, l_ref = ref_fn(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                timed = []
                for vname, fn in cands:
                    try:
                        if not _verify_candidate_synth(vname, fn, q.device, H, KV, HD, DR, is_sliding, window, rel_ext, block_bounds_fn):
                            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                                print(f"[sr08 a1_fwd] reject {vname}: synth_1573 check failed", flush=True)
                            continue
                        o_c, l_c = fn(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                        ro, mo = _rel_err(o_c, o_ref)
                        rl, ml = _rel_err(l_c, l_ref)
                        if max(ro, rl) > 1e-2 or max(mo, ml) > 5e-2:
                            continue
                        o_nl, l_nl = fn(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, False)
                        if l_nl is not None or not torch.equal(o_nl, o_c):
                            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                                print(f"[sr08 a1_fwd] reject {vname}: nolse mismatch", flush=True)
                            continue
                        rev_fn = getattr(fn, "_sr08_rev_fn", None)
                        if rev_fn is not None and pb_rev is not None:
                            o_rv, l_rv = rev_fn(q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                            o_rv_nl, l_rv_nl = rev_fn(q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, False)
                            if not (torch.equal(o_rv, o_c) and torch.equal(l_rv, l_c) and l_rv_nl is None and torch.equal(o_rv_nl, o_c)):
                                fn._sr08_rev_fn = None
                                rev_fn = None
                        det_bad = 0
                        for _ in range(det_reps):
                            if rev_fn is not None and pb_rev is not None:
                                o_r, l_r = rev_fn(q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                            else:
                                o_r, l_r = fn(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                            if not torch.equal(o_r, o_c) or not torch.equal(l_r, l_c):
                                det_bad += 1
                                break
                        if det_bad > 0:
                            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                                print(f"[sr08 a1_fwd] reject {vname}: non-deterministic ({det_bad}/{det_reps})", flush=True)
                            continue
                        if rev_fn is not None and pb_rev is not None:
                            ms = _time_ms(
                                lambda rf=rev_fn, pbr=pb_rev: rf(q, k, v, r, pbr, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                            )
                        else:
                            ms = _time_ms(
                                lambda f=fn: f(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                            )
                        timed.append((ms, vname, fn))
                    except Exception as exc:
                        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                            print(f"[sr08 a1_fwd] skip {vname}: {type(exc).__name__}: {exc}", flush=True)
                timed.sort(key=lambda x: x[0])
                runner = timed[0][2] if timed else ref_fn
                if torch.distributed.is_available() and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
                    tag = "slide" if is_sliding else "full"
                    detail = " ".join(f"{n}={m:.3f}ms" for m, n, _ in timed)
                    win_name = timed[0][1] if timed else cands[-1][0]
                    print(f"[sr08 a1_fwd] {tag}/{window} N={N} H={H}/{KV} det={det_reps}: -> {win_name} ({detail})", flush=True)
        _SR08_PICK[key] = runner
    rev_fn = getattr(runner, "_sr08_rev_fn", None)
    if rev_fn is not None:
        pb_rev = _prep_pb_rev_bf16(P)
        return rev_fn(q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse)
    return runner(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse)


# ==============================================================================
# Unified A1 Direct-Candidate Export Contract (`sr-45/a1-unified` 0-edit drop-in)
# ==============================================================================
def _get_iaf_mod():
    global _IAF_MOD
    if _IAF_MOD is None:
        import inkling_attn_fused as _m
        _IAF_MOD = _m
    return _IAF_MOD


def _check_a1_fwd_precond(q, k, r, is_sliding: bool, window: int, rel_ext: int, require_aligned64: bool = True):
    if not can_run_fwd64(q, k, r):
        raise ValueError("sr08_attn_fwd64 preconditions not met")
    if require_aligned64:
        if rel_ext < 64 or (rel_ext % 64) != 0:
            raise ValueError(f"sr08_attn_fwd64 requires rel_ext>=64 and %64==0, got {rel_ext}")
        if is_sliding and (window < 64 or (window % 64) != 0):
            raise ValueError(f"sr08_attn_fwd64 requires sliding window>=64 and %64==0, got {window}")


def _prep_a1_fwd(
    q, k, r, P, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int,
    rev_pb: bool, require_aligned64: bool = True,
):
    _check_a1_fwd_precond(q, k, r, is_sliding, window, rel_ext, require_aligned64=require_aligned64)
    kv_lo, _ = _get_iaf_mod()._block_bounds(doc_start, doc_end, q.shape[0], is_sliding, window, 64, 64)
    pb = _prep_pb_rev_bf16(P) if rev_pb else (P if P.dtype == torch.bfloat16 and P.is_contiguous() else P.to(torch.bfloat16).contiguous())
    return kv_lo, pb


def _a1_fwd_ws_pers_gqa_bm64_tma_p128_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_ws_pers_gqa_bm64_tma_p128_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=6, pb_is_rev=True,
    )


def _a1_fwd_ws_gqa_bm64_tma_p128_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_ws_gqa_bm64_tma_p128_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=6, pb_is_rev=True,
    )


def _a1_fwd_ws_gqa4_tma_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_ws_gqa4_tma_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=5, pb_is_rev=True,
    )


def _a1_fwd_ws_gqa3_3wg_tma_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_ws_gqa3_3wg_tma_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=4, pb_is_rev=True,
    )


def _a1_fwd_ws_gqa_bm64_tma_lag80(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_ws_gqa_bm64_tma_lag80(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=5, pb_is_rev=True,
    )


def _a1_fwd_2cta_gqa_bm32_tma_p128_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_2cta_gqa_bm32_tma_p128_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=3, pb_is_rev=True,
    )


def _a1_fwd_3cta_gqa_bm16_tma_lag80_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_3cta_gqa_bm16_tma_lag80_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=2, pb_is_rev=True,
    )


def _a1_fwd_2cta_gqa_bm32_tma_lag80(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_2cta_gqa_bm32_tma_lag80(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=3, pb_is_rev=True,
    )


def _a1_fwd_3cta_gqa_bm16_tma_lag80(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_3cta_gqa_bm16_tma_lag80(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=2, pb_is_rev=True,
    )


def _a1_fwd_2cta_hp2_tma_nst3(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_2cta_hp2_tma_nst3(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=3, pb_is_rev=True,
    )


def _a1_fwd_2cta_gqa3_tma_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_2cta_gqa3_tma_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=2, pb_is_rev=True,
    )


def _a1_fwd_3cta_hp1_tma_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb_rev = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=True)
    return launch_3cta_hp1_tma_xpipe(
        q, k, v, r, pb_rev, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        need_lse=need_lse, use_exp2=True, nst=2, pb_is_rev=True,
    )


def _a1_fwd_2cta_hp2_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False)
    if (q.shape[1] // k.shape[1]) % 2 != 0:
        raise ValueError("2cta_hp2_xpipe requires even GQA")
    return launch_2cta_hp2_xpipe(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse=need_lse, use_exp2=True)


def _a1_fwd_w8_gqa4_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False)
    if (q.shape[1] // k.shape[1]) != 4:
        raise ValueError("w8_gqa4_xpipe requires GQA==4")
    return launch_nw8_2pass_xpipe(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, hp=4, need_lse=need_lse, use_exp2=True)


def _a1_fwd_w8_gqa3_xpipe(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False)
    if (q.shape[1] // k.shape[1]) != 3:
        raise ValueError("w8_gqa3_xpipe requires GQA==3")
    return launch_nw8_2pass_xpipe(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, hp=3, need_lse=need_lse, use_exp2=True)


def _a1_fwd_w4_3cta_e2(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False, require_aligned64=False)
    return launch_nw4_3cta(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse=need_lse, use_exp2=True)


def _a1_fwd_w8_gqa4_exp(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False)
    if (q.shape[1] // k.shape[1]) != 4:
        raise ValueError("w8_gqa4_exp requires GQA==4")
    return launch_nw8_2pass(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, hp=4, need_lse=need_lse, use_exp2=False)


def _a1_fwd_w8_gqa3_exp(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False)
    if (q.shape[1] // k.shape[1]) != 3:
        raise ValueError("w8_gqa3_exp requires GQA==3")
    return launch_nw8_2pass(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, hp=3, need_lse=need_lse, use_exp2=False)


def _a1_fwd_w4_hp2_exp(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False)
    if (q.shape[1] // k.shape[1]) % 2 != 0:
        raise ValueError("w4_hp2_exp requires even GQA")
    return launch_nw4_hp2(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse=need_lse, use_exp2=False)


def _a1_fwd_w4_hp1_exp(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    kv_lo, pb = _prep_a1_fwd(q, k, r, P, doc_start, doc_end, is_sliding, window, rel_ext, rev_pb=False, require_aligned64=False)
    return launch_nw4_multi(
        q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
        hp=1, nst=3, fuse_scale=False, need_lse=need_lse, use_exp2=False,
    )


_a1_fwd_w4_hp1 = _a1_fwd_w4_hp1_exp
_a1_fwd_2cta_gqa_bm32_tma_p128 = _a1_fwd_2cta_gqa_bm32_tma_p128_xpipe
_a1_fwd_ws_gqa_bm64_tma_p128 = _a1_fwd_ws_gqa_bm64_tma_p128_xpipe


for _fn_direct in (
    _a1_fwd_ws_pers_gqa_bm64_tma_p128_xpipe,
    _a1_fwd_ws_gqa_bm64_tma_p128_xpipe,
    _a1_fwd_ws_gqa4_tma_xpipe,
    _a1_fwd_ws_gqa3_3wg_tma_xpipe,
    _a1_fwd_ws_gqa_bm64_tma_lag80,
    _a1_fwd_2cta_gqa_bm32_tma_p128_xpipe,
    _a1_fwd_3cta_gqa_bm16_tma_lag80_xpipe,
    _a1_fwd_2cta_gqa_bm32_tma_lag80,
    _a1_fwd_3cta_gqa_bm16_tma_lag80,
    _a1_fwd_2cta_hp2_tma_nst3,
    _a1_fwd_2cta_gqa3_tma_xpipe,
    _a1_fwd_3cta_hp1_tma_xpipe,
    _a1_fwd_2cta_hp2_xpipe,
    _a1_fwd_w8_gqa4_xpipe,
    _a1_fwd_w8_gqa3_xpipe,
    _a1_fwd_w4_3cta_e2,
    _a1_fwd_w8_gqa4_exp,
    _a1_fwd_w8_gqa3_exp,
    _a1_fwd_w4_hp2_exp,
    _a1_fwd_w4_hp1_exp,
):
    _fn_direct._accepts_need_lse = True
    _fn_direct._supports_skip_lse = True


_DIRECT_MAP = {
    "sr08_ws_pers_gqa_bm64_tma_p128_nst6_xpipe": _a1_fwd_ws_pers_gqa_bm64_tma_p128_xpipe,
    "sr08_ws_gqa_bm64_tma_p128_nst6_xpipe": _a1_fwd_ws_gqa_bm64_tma_p128_xpipe,
    "sr08_ws_gqa4_tma_xpipe": _a1_fwd_ws_gqa4_tma_xpipe,
    "sr08_ws_gqa3_3wg_tma_xpipe": _a1_fwd_ws_gqa3_3wg_tma_xpipe,
    "sr08_ws_gqa_bm64_tma_lag80": _a1_fwd_ws_gqa_bm64_tma_lag80,
    "sr08_2cta_gqa_bm32_tma_p128_xpipe": _a1_fwd_2cta_gqa_bm32_tma_p128_xpipe,
    "sr08_3cta_gqa_bm16_tma_lag80_xpipe": _a1_fwd_3cta_gqa_bm16_tma_lag80_xpipe,
    "sr08_2cta_gqa_bm32_tma_lag80": _a1_fwd_2cta_gqa_bm32_tma_lag80,
    "sr08_3cta_gqa_bm16_tma_lag80": _a1_fwd_3cta_gqa_bm16_tma_lag80,
    "sr08_2cta_hp2_tma_nst3": _a1_fwd_2cta_hp2_tma_nst3,
    "sr08_2cta_gqa3_tma_xpipe": _a1_fwd_2cta_gqa3_tma_xpipe,
    "sr08_3cta_hp1_tma_xpipe": _a1_fwd_3cta_hp1_tma_xpipe,
    "sr08_2cta_hp2_xpipe": _a1_fwd_2cta_hp2_xpipe,
    "sr08_w8_gqa4_xpipe": _a1_fwd_w8_gqa4_xpipe,
    "sr08_w8_gqa3_xpipe": _a1_fwd_w8_gqa3_xpipe,
    "sr08_w4_3cta_e2": _a1_fwd_w4_3cta_e2,
    "sr08_w8_gqa4": _a1_fwd_w8_gqa4_exp,
    "sr08_w8_gqa3": _a1_fwd_w8_gqa3_exp,
    "sr08_w4_hp2": _a1_fwd_w4_hp2_exp,
    "sr08_w4_hp1": _a1_fwd_w4_hp1_exp,
}


def get_fwd64_candidates(q, k, v, r, is_sliding: bool, window: int, rel_ext: int):
    """Return `(name, direct_fn)` candidates for `inkling_attn_fused._gl_check('fwd', ...)` (`sr-45/a1-unified` contract)."""
    if not can_run_fwd64(q, k, r):
        return []
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    use_exp2 = os.environ.get("SR08_EXP2", "1") == "1"
    aligned64 = (rel_ext >= 64) and (rel_ext % 64 == 0) and ((not is_sliding) or (window >= 64 and window % 64 == 0))
    tma_ok = can_use_tma_kv(k, v, rel_ext=rel_ext, min_rel=128, dr=DR) and aligned64
    capturing = q.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if N < 512 or capturing:
        cands_sm = []
        if use_exp2 and aligned64:
            if tma_ok and (not capturing):
                if gqa in (3, 4):
                    cands_sm.append(("sr08_2cta_gqa_bm32_tma_p128_xpipe", _a1_fwd_2cta_gqa_bm32_tma_p128_xpipe))
                    cands_sm.append(("sr08_3cta_gqa_bm16_tma_lag80_xpipe", _a1_fwd_3cta_gqa_bm16_tma_lag80_xpipe))
                if gqa % 2 == 0:
                    cands_sm.append(("sr08_2cta_hp2_tma_nst3", _a1_fwd_2cta_hp2_tma_nst3))
                if gqa == 3:
                    cands_sm.append(("sr08_2cta_gqa3_tma_xpipe", _a1_fwd_2cta_gqa3_tma_xpipe))
                cands_sm.append(("sr08_3cta_hp1_tma_xpipe", _a1_fwd_3cta_hp1_tma_xpipe))
            if gqa % 2 == 0:
                cands_sm.append(("sr08_2cta_hp2_xpipe", _a1_fwd_2cta_hp2_xpipe))
            elif gqa == 3:
                cands_sm.append(("sr08_w8_gqa3_xpipe", _a1_fwd_w8_gqa3_xpipe))
        if use_exp2:
            cands_sm.append(("sr08_w4_3cta_e2", _a1_fwd_w4_3cta_e2))
        cands_sm.append(("sr08_w4_hp1", _a1_fwd_w4_hp1_exp))
        return cands_sm

    raw = get_variant_runners(gqa, include_tma=(None if tma_ok else False))
    out = []
    for vname, raw_fn in raw:
        dfn = _DIRECT_MAP.get(vname)
        if dfn is None:
            continue
        if vname not in ("sr08_w4_3cta_e2", "sr08_w4_hp1") and not aligned64:
            continue
        if q.is_cuda and torch.cuda.is_available() and vname not in ("sr08_w4_3cta_e2", "sr08_w4_hp1"):
            if not _verify_candidate_synth(vname, raw_fn, q.device, H, KV, HD, DR, is_sliding, window, rel_ext, None):
                continue
        out.append((vname, dfn))
    return out


def cache_stats():
    return {
        "pick_entries": len(_SR08_PICK),
        "synth_ok_entries": len(_SR08_SYNTH_OK),
        "synth_passed": sum(1 for v in _SR08_SYNTH_OK.values() if v),
    }

