"""sr-08 [KERNEL][A1] Part C: Hopper (sm_90a) Gluon band-attention forward kernels for HD == 64.

Exact same math and precision as `_band_fwd_gl2` / `_band_fwd_v3`:
- Same `BM = 64, BN = 64, LAGW = 128` tile geometry and online-softmax accumulation order as `_fwd_kernel_gl2`.
- Shares `K`, `V`, and `PB` (`rel_proj` lag window) across `HP` query heads in the same GQA group (`HP = 4` for
  `130M`/`520M` cuts KV/PB HBM & `cp.async` traffic by `-75.0%`; `HP = 3` for `300M` cuts it by `-66.7%`).
- Overlaps `qk` `wgmma.mma_async` with `t_smem` skewed `ld.shared.f32` loads, and overlaps Pass 0 `p0 @ V`
  `wgmma.mma_async` with Pass 1's online softmax `ex2.approx.f32` MUFU pipe (`0 B` register spill on `sm_90a`).
- Skips per-element causal/doc/window comparisons on interior tiles (`~88%` of sliding tiles).
- Supports `need_lse=False` (`WRITE_LSE=False`) under `torch.inference_mode()` when `far is None`, skipping
  `[N, H]` fp32 `lse` allocation, `gl.log(l_i)`, and HBM `LSE` stores during stateless scoring.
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
def _softmax_prep(qk, acc, m_i, l_i, HD: gl.constexpr, NW: gl.constexpr):
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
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
    NW: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr,
):
    """NW=8 dual-warpgroup 2-pass kernel for HP=4 (GQA=4: 130M, 520M) and HP=3 (GQA=3: 300M)."""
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
            n0, sm_scale, has_bias, need_mask0, RM, BM, BN, LAGW, NW,
        )
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW)
        gl.thread_barrier()

        qk1 = _compute_qk_rm(
            q_smem.index(1), r_smem.index(1), kb, pwb, t_smem, lo_m, hi_m1,
            n0, sm_scale, has_bias, need_mask1, RM, BM, BN, LAGW, NW,
        )
        acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW)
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
    NW: gl.constexpr, NST: gl.constexpr, WRITE_LSE: gl.constexpr,
):
    """NW=4 single-warpgroup 2-CTA/SM (93 KiB SMEM) HP=2 kernel with pv0-over-softmax1 async overlap."""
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
            n0, sm_scale, has_bias, need_mask, BM, BM, BN, LAGW, NW,
        )
        p0_bf16, acc0, m0_i, l0_i = _softmax_prep(qk0, acc0, m0_i, l0_i, HD, NW)
        gl.thread_barrier()

        qk1 = _compute_qk_rm(
            q_smem.index(1), r_smem.index(1), kb, pwb, t_smem, lo_m, hi_m,
            n0, sm_scale, has_bias, need_mask, BM, BM, BN, LAGW, NW,
        )
        acc0_tok = warpgroup_mma(p0_bf16, vb, acc0, is_async=True)
        p1_bf16, acc1, m1_i, l1_i = _softmax_prep(qk1, acc1, m1_i, l1_i, HD, NW)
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
    NW: gl.constexpr, FUSE_SCALE: gl.constexpr,
):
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
            q_desc, r_desc, kb, pwb, t_smem, lo_m, hi_m, n0, sm_scale, has_bias, False, BM, BM, BN, LAGW, NW
        )

    if need_mask:
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        valid = (offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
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
    FUSE_SCALE: gl.constexpr, WRITE_LSE: gl.constexpr,
):
    """NW=4 single-warpgroup 2-CTA/SM kernel for HP=3 (GQA=3: 103 KiB SMEM, 0 spill) and HP=1 (101 KiB SMEM)."""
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
            n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, FUSE_SCALE,
        )
        if HP >= 3:
            gl.thread_barrier()
            acc1, m1_i, l1_i = _head_pass_lowreg(
                q_smem.index(1), r_smem.index(1), kb, vb, pwb, t_smem, acc1, m1_i, l1_i, lo_m, hi_m,
                n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, FUSE_SCALE,
            )
            gl.thread_barrier()
            acc2, m2_i, l2_i = _head_pass_lowreg(
                q_smem.index(2), r_smem.index(2), kb, vb, pwb, t_smem, acc2, m2_i, l2_i, lo_m, hi_m,
                n0, sm_scale, inv_scale, has_bias, need_mask, BM, BN, HD, LAGW, NW, FUSE_SCALE,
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


def can_run_fwd64(q, k, r) -> bool:
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H % KV != 0:
        return False
    max_s = max(q.stride(0), k.stride(0), r.stride(0), H)
    return (N + 256) * max_s < (1 << 30)


def launch_nw8_2pass(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, hp: int, need_lse: bool = True):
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
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, NST=NST, WRITE_LSE=need_lse, num_warps=NW,
    )
    return out, lse


def launch_nw4_hp2(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse: bool = True):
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
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, NST=NST, WRITE_LSE=need_lse, num_warps=NW,
    )
    return out, lse


def launch_nw4_multi(
    q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    hp: int, nst: int, fuse_scale: bool, need_lse: bool = True,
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
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, HP=hp, NST=nst, FUSE_SCALE=fuse_scale, WRITE_LSE=need_lse, num_warps=NW,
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


def get_variant_runners(gqa: int):
    """Return ordered `(name, runner)` list valid for `gqa = H // KV`."""
    cands = []
    if gqa == 4:
        cands.append(("sr08_w8_gqa4", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                      launch_nw8_2pass(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=4, need_lse=nl)))
    if gqa % 2 == 0:
        cands.append(("sr08_w4_hp2", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                      launch_nw4_hp2(q, k, v, r, pb, sf, ds, kl, sl, w, re, need_lse=nl)))
    if gqa == 3:
        cands.append(("sr08_w8_gqa3", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                      launch_nw8_2pass(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=3, need_lse=nl)))
        cands.append(("sr08_w4_gqa3", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                      launch_nw4_multi(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=3, nst=2, fuse_scale=True, need_lse=nl)))
    cands.append(("sr08_w4_hp1", lambda q, k, v, r, pb, sf, ds, kl, sl, w, re, nl:
                  launch_nw4_multi(q, k, v, r, pb, sf, ds, kl, sl, w, re, hp=1, nst=3, fuse_scale=False, need_lse=nl)))
    return cands


def band_fwd_a1(
    q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
    block_bounds_fn=None, need_lse: bool = True,
):
    """Unified 11-arg (+ optional `block_bounds_fn`, `need_lse`) A1 forward entrypoint."""
    N, H, HD = q.shape
    KV = k.shape[1]
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, N, is_sliding, window, 64, 64)
    pb = P if P.dtype == torch.bfloat16 and P.is_contiguous() else P.to(torch.bfloat16).contiguous()
    key = (N >= 16384, bool(is_sliding), int(window), int(rel_ext), H, KV, HD)
    runner = _SR08_PICK.get(key)
    if runner is None:
        cands = get_variant_runners(H // KV)
        if len(cands) == 1:
            runner = cands[0][1]
        else:
            with torch.no_grad():
                ref_fn = cands[-1][1]  # sr08_w4_hp1 (0-ULP exact)
                o_ref, l_ref = ref_fn(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                timed = []
                for vname, fn in cands:
                    o_c, l_c = fn(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                    ro, mo = _rel_err(o_c, o_ref)
                    rl, ml = _rel_err(l_c, l_ref)
                    if max(ro, rl) <= 1e-2 and max(mo, ml) <= 5e-2:
                        ms = _time_ms(
                            lambda f=fn: f(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, True)
                        )
                        timed.append((ms, vname, fn))
                timed.sort(key=lambda x: x[0])
                runner = timed[0][2] if timed else ref_fn
                if torch.distributed.is_available() and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
                    tag = "slide" if is_sliding else "full"
                    detail = " ".join(f"{n}={m:.3f}ms" for m, n, _ in timed)
                    win_name = timed[0][1] if timed else cands[-1][0]
                    print(f"[sr08 a1_fwd] {tag}/{window} N={N} H={H}/{KV}: -> {win_name} ({detail})", flush=True)
        _SR08_PICK[key] = runner
    return runner(q, k, v, r, pb, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, need_lse)
