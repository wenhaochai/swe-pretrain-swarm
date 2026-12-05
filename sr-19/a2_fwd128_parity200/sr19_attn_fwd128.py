"""sr-19 Area A2 (Part C): zero-spill SM90 Hopper Gluon forward band kernels for head_dim=128 (1.2B).

Exact-math, exact-precision (`fp32` online softmax `m_i, l_i, acc`, `fp32` `t_smem`, `bf16` operand rounding matching
`_band_fwd_v3` / `_band_fwd_gl2h_tf`, `torch.inference_mode()` safe) forward band-attention kernels (`op == "fwd"`,
`HD == 128` only; `HD == 64`, `dq`, `dkv`, and `_far_*` are untouched):

  1. `_fwd_sr19_tf_fast`          (`NW=4, BM=64, HP=1, BN=64`, 105.00 KiB -> 2 CTAs/SM, 0 B spill, cp.async)
  2. `_fwd_sr19_tma_fast`         (`NW=4, BM=64, HP=1, BN=64`, 105.02 KiB -> 2 CTAs/SM, 0 B spill, Hopper 2D TMA)
  3. `_fwd_sr19_gqa4_bm16_w4`     (`NW=4, BM=16, HP=4, BN=64`, 105.00 KiB -> 2 CTAs/SM, 0 B spill, GQA-4 cp.async)
  4. `_fwd_sr19_tma_gqa4_bm16_w4` (`NW=4, BM=16, HP=4, BN=64`, 105.02 KiB -> 2 CTAs/SM, 0 B spill, GQA-4 2D TMA)
  5. `_fwd_sr19_gqa4_bm32_w8`     (`NW=8, BM=32, HP=4, BN=64`, 138.00 KiB -> 1 CTA/SM,  0 B spill, -51.5% KV cp.async)
  6. `_fwd_sr19_tma_gqa4_bm32_w8` (`NW=8, BM=32, HP=4, BN=64`, 138.02 KiB -> 1 CTA/SM,  0 B spill, -51.5% KV 2D TMA)

Key SM90 optimizations (all exact-math):
  - GQA-4 intra-CTA query-head packing (`HP = GQA = 4` for `BM=16` at 2 CTAs/SM and `BM=32` at 8 warps/CTA) sharing a
    single SMEM `K`, `V`, and `PB` copy across all 4 query heads (`-51.5%` global->SMEM `K/V/PB` tile traffic at `BM=32`,
    and 2x-4x finer document-boundary pruning via `kv_lo` on packed multi-session streams).
  - L2-aware GQA-4 CTA swizzle (`_swizzle_gqa`) for `HP=1` (`BM=64`), co-scheduling `(pid_m, h = 4*kvh + 0..3)` in the
    same SM wave (shrinking active L2 KV working set from 48 MB to ~2.6 MB at `N=32K-65K`).
  - Hopper hardware 2D TMA (`TensorDescriptor` + rank-2 `MBarrierLayout`) for `K`, `V`, and `PB_rev = P.flip(0)`,
    eliminating ~2,304 per-CTA `cp.async` LSU + address-generation instructions.
  - Compile-time `ALL_BAND = IS_SLIDING and (WINDOW <= REL)` branch elimination + fused `qk * sm_scale + bias` FMA,
    async `qk` WGMMA overlapping mask ALU (`offs_n / dist / valid`), async `pv` WGMMA, and `2`-reciprocal (`inv_l`)
    epilogue instead of `64` per-element `div.full.f32`.
"""
from __future__ import annotations

import torch
import triton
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
from sr72_attn_gl2 import _kv_fetch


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
def _fwd_sr19_tf_fast(Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
                      sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                      GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
                      IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
                      NW: gl.constexpr):
    gl.static_assert(BM == 16 * NW)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_s: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m, pid_h, kvh = _swizzle_gqa(GQA)
    m0 = pid_m * BM

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_s))
    q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + pid_h * sqh +
                gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :], mask=(qm < N)[:, None], other=0.0)
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_t))
    r = gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh +
                gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    _kv_fetch(K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0), lo, m0, hi, skn, kv_off, kn, pj, pc, BN,
              DR, REL)
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) & 1
        _kv_fetch(K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf), n0 + BN, m0, hi,
                  skn, kv_off, kn, pj, pc, BN, DR, REL)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        if ALL_BAND:
            t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                              use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band = n0 + BN > m0 - REL + 1
            if band:
                t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                                  use_acc=False)
                t_smem.store(t)
                gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        pv_tok = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc, is_async=True)
        m_i = m_ij
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
        gl.thread_barrier()
    cp.wait_group(0)
    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _fwd_sr19_tma_fast(Q, desc_k, desc_v, R, desc_pb, SINK, DS, KVLO, OUT, LSE,
                       sqn, sqh, srn, srh, ssn, N, sm_scale,
                       GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
                       IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
                       NW: gl.constexpr):
    gl.static_assert(BM == 16 * NW)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_BYTES: gl.constexpr = (2 * BN * HD + LAGW * DR) * 2
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_s: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m, pid_h, kvh = _swizzle_gqa(GQA)
    m0 = pid_m * BM
    kv_col = kvh * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars.index(0), count=1)
    mbarrier.init(bars.index(1), count=1)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_s))
    q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + pid_h * sqh +
                gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :], mask=(qm < N)[:, None], other=0.0)
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_t))
    r = gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh +
                gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    has_first = lo < hi
    mbarrier.expect(bars.index(0), TX_BYTES, pred=has_first)
    tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars.index(0), k_smem.index(0), pred=has_first)
    tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars.index(0), v_smem.index(0), pred=has_first)
    tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + lo - BN, 0], bars.index(0), pw_smem.index(0), pred=has_first)

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        nn = n0 + BN
        has_next = nn < hi
        nbuf = 1 - buf
        mbarrier.expect(bars.index(nbuf), TX_BYTES, pred=has_next)
        tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars.index(nbuf), k_smem.index(nbuf), pred=has_next)
        tma.async_copy_global_to_shared(desc_v, [nn, kv_col], bars.index(nbuf), v_smem.index(nbuf), pred=has_next)
        tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + nn - BN, 0], bars.index(nbuf), pw_smem.index(nbuf), pred=has_next)
        mbarrier.wait(bars.index(buf), phase=phase)
        if ALL_BAND:
            t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                              use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band = n0 + BN > m0 - REL + 1
            if band:
                t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                                  use_acc=False)
                t_smem.store(t)
                gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        pv_tok = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc, is_async=True)
        m_i = m_ij
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
        gl.thread_barrier()
    mbarrier.invalidate(bars.index(0))
    mbarrier.invalidate(bars.index(1))
    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _fwd_sr19_gqa4_packed(Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
                          sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                          GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
                          IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
                          HP: gl.constexpr, NW: gl.constexpr):
    RM: gl.constexpr = HP * BM
    gl.static_assert(RM == 16 * NW)
    gl.static_assert(HP == GQA)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_s: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]],
                                                                 [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM
    h0 = kvh * HP

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, a_s))
    qm = m0 + qa % BM
    q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + (h0 + qa // BM)[:, None] * sqh +
                gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :], mask=(qm < N)[:, None], other=0.0)
    ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
    rm = m0 + ta % BM
    r = gl.load(R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
                gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    _kv_fetch(K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0), lo, m0, hi, skn, kv_off, kn, pj, pc, BN,
              DR, REL)
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) & 1
        _kv_fetch(K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf), n0 + BN, m0, hi,
                  skn, kv_off, kn, pj, pc, BN, DR, REL)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        if ALL_BAND:
            t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                              use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band = n0 + BN > m0 - REL + 1
            if band:
                t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                                  use_acc=False)
                t_smem.store(t)
                gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        pv_tok = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc, is_async=True)
        m_i = m_ij
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
        gl.thread_barrier()
    cp.wait_group(0)
    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _fwd_sr19_tma_gqa4_packed(Q, desc_k, desc_v, R, desc_pb, SINK, DS, KVLO, OUT, LSE,
                              sqn, sqh, srn, srh, ssn, N, sm_scale,
                              GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
                              IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
                              HP: gl.constexpr, NW: gl.constexpr):
    RM: gl.constexpr = HP * BM
    gl.static_assert(RM == 16 * NW)
    gl.static_assert(HP == GQA)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_BYTES: gl.constexpr = (2 * BN * HD + LAGW * DR) * 2
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_s: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]],
                                                                 [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM
    h0 = kvh * HP
    kv_col = kvh * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars.index(0), count=1)
    mbarrier.init(bars.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, a_s))
    qm = m0 + qa % BM
    q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + (h0 + qa // BM)[:, None] * sqh +
                gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :], mask=(qm < N)[:, None], other=0.0)
    ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
    rm = m0 + ta % BM
    r = gl.load(R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
                gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    has_first = lo < hi
    mbarrier.expect(bars.index(0), TX_BYTES, pred=has_first)
    tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars.index(0), k_smem.index(0), pred=has_first)
    tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars.index(0), v_smem.index(0), pred=has_first)
    tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + lo - BN, 0], bars.index(0), pw_smem.index(0), pred=has_first)

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        nn = n0 + BN
        has_next = nn < hi
        nbuf = 1 - buf
        mbarrier.expect(bars.index(nbuf), TX_BYTES, pred=has_next)
        tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars.index(nbuf), k_smem.index(nbuf), pred=has_next)
        tma.async_copy_global_to_shared(desc_v, [nn, kv_col], bars.index(nbuf), v_smem.index(nbuf), pred=has_next)
        tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + nn - BN, 0], bars.index(nbuf), pw_smem.index(nbuf), pred=has_next)
        mbarrier.wait(bars.index(buf), phase=phase)
        if ALL_BAND:
            t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                              use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band = n0 + BN > m0 - REL + 1
            if band:
                t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                                  use_acc=False)
                t_smem.store(t)
                gl.thread_barrier()
            qk_tok = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                   use_acc=False, is_async=True)
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        pv_tok = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc, is_async=True)
        m_i = m_ij
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
        gl.thread_barrier()
    mbarrier.invalidate(bars.index(0))
    mbarrier.invalidate(bars.index(1))
    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


def _tma_descs(k: torch.Tensor, v: torch.Tensor, P: torch.Tensor, BN: int, rel_ext: int):
    N, KV, HD = k.shape
    DR = P.shape[-1]
    if k.stride(1) != HD or k.stride(2) != 1 or (k.stride(0) * 2) % 16 != 0:
        k = k.contiguous()
    if v.stride(1) != HD or v.stride(2) != 1 or (v.stride(0) * 2) % 16 != 0:
        v = v.contiguous()
    p_slice = P if P.shape[0] == rel_ext else P[:rel_ext]
    pb_rev = p_slice.flip(0).to(torch.bfloat16).contiguous()
    desc_k = TensorDescriptor(k, [N, KV * HD], [k.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_v = TensorDescriptor(v, [N, KV * HD], [v.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_pb = TensorDescriptor(pb_rev, [rel_ext, DR], [DR, 1], [2 * BN, DR], gl.NVMMASharedLayout(32, 16))
    return desc_k, desc_v, desc_pb


def launch_tf_fast(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_sr19_tf_fast[(triton.cdiv(N, BM), H)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW)
    return out, lse


def launch_tma_fast(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    desc_k, desc_v, desc_pb = _tma_descs(k, v, P, BN, rel_ext)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_fast[(triton.cdiv(N, BM), H)](
        q, desc_k, desc_v, r, desc_pb, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW)
    return out, lse


def launch_gqa4_packed(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, BM: int, NW: int):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    BN = 64
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_sr19_gqa4_packed[(triton.cdiv(N, BM), KV)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW, num_warps=NW)
    return out, lse


def launch_tma_gqa4_packed(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, BM: int, NW: int):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    BN = 64
    desc_k, desc_v, desc_pb = _tma_descs(k, v, P, BN, rel_ext)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_gqa4_packed[(triton.cdiv(N, BM), KV)](
        q, desc_k, desc_v, r, desc_pb, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW, num_warps=NW)
    return out, lse


@gluon.jit
def _fwd_sr19_tma_ss_pipe_w4(desc_q, desc_k, desc_v, R, desc_pb, SINK, DS, KVLO, OUT, LSE,
                             sqn, sqh, srn, srh, ssn, N, sm_scale,
                             GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                             WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                             LAGW: gl.constexpr, NW: gl.constexpr):
    """FA3-overlapped Hopper SS-WGMMA + 3-slot kv_smem ring + 2D TMA (`BM=64, HP=1, NW=4`, 105.04 KiB -> 2 CTAs/SM,
    223 regs, 0 B spill): overlaps `Q @ K_{s+1}^T` on Tensor Cores with all 34x `MUFU.EX2` (`softmax(qk_s)`)."""
    gl.static_assert(BM == 16 * NW)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    Q_BYTES: gl.constexpr = BM * HD * 2
    KP_BYTES: gl.constexpr = (BN * HD + LAGW * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m, pid_h, kvh = _swizzle_gqa(GQA)
    m0 = pid_m * BM
    q_col = pid_h * HD
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    bar_q = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bar_q, count=1)
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    if lo < hi:
        mbarrier.expect(bar_q, Q_BYTES)
        tma.async_copy_global_to_shared(desc_q, [m0, q_col], bar_q, q_smem)

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), kv_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + lo - BN, 0], bars_kp.index(0), pw_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), kv_smem.index(1))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), kv_smem.index(2), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + lo, 0], bars_kp.index(1), pw_smem.index(1), pred=has_1)

        rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_t))
        r = gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh +
                    gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)

        mbarrier.wait(bar_q, phase=0)
        mbarrier.wait(bars_kp.index(0), phase=0)

        if ALL_BAND:
            t0 = warpgroup_mma(r, pw_smem.index(0).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                               use_acc=False, is_async=True)
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            t0_v = warpgroup_mma_wait(num_outstanding=1, deps=(t0,))
            t_smem.store(t0_v)
            gl.thread_barrier()
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,))
            view0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band0 = lo + BN > m0 - REL + 1
            if band0:
                t0_v = warpgroup_mma(r, pw_smem.index(0).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                                     use_acc=False)
                t_smem.store(t0_v)
                gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
            if band0:
                view0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid0, qk, -float("inf"))
        gl.thread_barrier()

        for n0 in range(lo, hi - BN, BN):
            s = (n0 - lo) // BN
            n1 = n0 + BN
            slot_v1 = (2 * s) % 3
            slot_vs = (2 * s + 1) % 3
            slot_k1 = (2 * s + 2) % 3
            vb_s = s & 1
            vb_1 = 1 - vb_s
            v_phase_s = (s >> 1) & 1
            kpb_1 = (s + 1) & 1
            kp_phase_1 = ((s + 1) >> 1) & 1

            mbarrier.expect(bars_v.index(vb_1), V_BYTES)
            tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(vb_1), kv_smem.index(slot_v1))

            mbarrier.wait(bars_kp.index(kpb_1), phase=kp_phase_1)
            if ALL_BAND:
                t1 = warpgroup_mma(r, pw_smem.index(kpb_1).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                                   use_acc=False)
                t_smem.store(t1)
            else:
                if n1 + BN > m0 - REL + 1:
                    t1 = warpgroup_mma(r, pw_smem.index(kpb_1).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                                       use_acc=False)
                    t_smem.store(t1)

            qk1_tok = warpgroup_mma(q_smem, kv_smem.index(slot_k1).permute([1, 0]),
                                    gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            m_ij = gl.maximum(m_i, gl.max(qk, 1))
            alpha = gl.exp(m_i - m_ij)
            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
            m_i = m_ij

            mbarrier.wait(bars_v.index(vb_s), phase=v_phase_s)
            pv_tok = warpgroup_mma(p_bf16, kv_smem.index(slot_vs), acc, is_async=True)

            offs_n1 = n1 + gl.arange(0, BN, layout=col_s)
            dist1 = offs_m[:, None] - offs_n1[None, :]
            valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
            gl.thread_barrier()
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if ALL_BAND:
                view1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk1 = qk1 * sm_scale + gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s,
                                                         assert_trivial=True)
            else:
                qk1 = qk1 * sm_scale
                if n1 + BN > m0 - REL + 1:
                    view1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    qk1 = qk1 + gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            qk = gl.where(valid1, qk1, -float("inf"))

            acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
            gl.thread_barrier()

            n2 = n0 + 2 * BN
            has_2 = n2 < hi
            kpb_2 = s & 1
            mbarrier.expect(bars_kp.index(kpb_2), KP_BYTES, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(kpb_2), kv_smem.index(slot_vs),
                                            pred=has_2)
            tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + n2 - BN, 0], bars_kp.index(kpb_2),
                                            pw_smem.index(kpb_2), pred=has_2)

        s_last = (hi - 1 - lo) // BN
        slot_vlast = (2 * s_last + 1) % 3
        vb_last = s_last & 1
        v_phase_last = (s_last >> 1) & 1

        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
        m_i = m_ij

        mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
        pv_last = warpgroup_mma(p_bf16, kv_smem.index(slot_vlast), acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
        gl.thread_barrier()

    mbarrier.invalidate(bar_q)
    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _fwd_sr19_tma_ss_pipe_gqa4_w4(Q, desc_k, desc_v, R, desc_pb, SINK, DS, KVLO, OUT, LSE,
                                  sqn, sqh, srn, srh, ssn, N, sm_scale,
                                  GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                                  WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                                  LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr):
    """FA3-overlapped Hopper SS-WGMMA + GQA-4 packed (`BM=16, HP=4, NW=4`, 105.03 KiB -> 2 CTAs/SM, 223 regs, 0 B spill):
    shares single SMEM K/V/PB across all 4 GQA heads via 3-slot `kv_smem` ring + 2D TMA."""
    RM: gl.constexpr = HP * BM
    gl.static_assert(RM == 16 * NW)
    gl.static_assert(HP == GQA)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KP_BYTES: gl.constexpr = (BN * HD + LAGW * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]],
                                                                 [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM
    h0 = kvh * HP
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    if lo < hi:
        qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
        qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
        qm = m0 + qa % BM
        qh = h0 + qa // BM
        cp.async_copy_global_to_shared(
            q_smem, Q + qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :], mask=(qm < N)[:, None]
        )
        cp.commit_group()

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), kv_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + lo - BN, 0], bars_kp.index(0), pw_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), kv_smem.index(1))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), kv_smem.index(2), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + lo, 0], bars_kp.index(1), pw_smem.index(1), pred=has_1)

        ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
        rm = m0 + ta % BM
        r = gl.load(R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
                    gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)

        cp.wait_group(0)
        gl.thread_barrier()
        fence_async_shared()
        mbarrier.wait(bars_kp.index(0), phase=0)

        if ALL_BAND:
            t0 = warpgroup_mma(r, pw_smem.index(0).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                               use_acc=False, is_async=True)
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            t0_v = warpgroup_mma_wait(num_outstanding=1, deps=(t0,))
            t_smem.store(t0_v)
            gl.thread_barrier()
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,))
            view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band0 = lo + BN > m0 - REL + 1
            if band0:
                t0_v = warpgroup_mma(r, pw_smem.index(0).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                                     use_acc=False)
                t_smem.store(t0_v)
                gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
            if band0:
                view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid0, qk, -float("inf"))
        gl.thread_barrier()

        for n0 in range(lo, hi - BN, BN):
            s = (n0 - lo) // BN
            n1 = n0 + BN
            slot_v1 = (2 * s) % 3
            slot_vs = (2 * s + 1) % 3
            slot_k1 = (2 * s + 2) % 3
            vb_s = s & 1
            vb_1 = 1 - vb_s
            v_phase_s = (s >> 1) & 1
            kpb_1 = (s + 1) & 1
            kp_phase_1 = ((s + 1) >> 1) & 1

            mbarrier.expect(bars_v.index(vb_1), V_BYTES)
            tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(vb_1), kv_smem.index(slot_v1))

            mbarrier.wait(bars_kp.index(kpb_1), phase=kp_phase_1)
            if ALL_BAND:
                t1 = warpgroup_mma(r, pw_smem.index(kpb_1).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                                   use_acc=False)
                t_smem.store(t1)
            else:
                if n1 + BN > m0 - REL + 1:
                    t1 = warpgroup_mma(r, pw_smem.index(kpb_1).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                                       use_acc=False)
                    t_smem.store(t1)

            qk1_tok = warpgroup_mma(q_smem, kv_smem.index(slot_k1).permute([1, 0]),
                                    gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            m_ij = gl.maximum(m_i, gl.max(qk, 1))
            alpha = gl.exp(m_i - m_ij)
            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
            m_i = m_ij

            mbarrier.wait(bars_v.index(vb_s), phase=v_phase_s)
            pv_tok = warpgroup_mma(p_bf16, kv_smem.index(slot_vs), acc, is_async=True)

            offs_n1 = n1 + gl.arange(0, BN, layout=col_s)
            dist1 = offs_m[:, None] - offs_n1[None, :]
            valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
            gl.thread_barrier()
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if ALL_BAND:
                view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk1 = qk1 * sm_scale + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s,
                                                         assert_trivial=True)
            else:
                qk1 = qk1 * sm_scale
                if n1 + BN > m0 - REL + 1:
                    view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    qk1 = qk1 + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            qk = gl.where(valid1, qk1, -float("inf"))

            acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
            gl.thread_barrier()

            n2 = n0 + 2 * BN
            has_2 = n2 < hi
            kpb_2 = s & 1
            mbarrier.expect(bars_kp.index(kpb_2), KP_BYTES, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(kpb_2), kv_smem.index(slot_vs),
                                            pred=has_2)
            tma.async_copy_global_to_shared(desc_pb, [REL - 1 - m0 + n2 - BN, 0], bars_kp.index(kpb_2),
                                            pw_smem.index(kpb_2), pred=has_2)

        s_last = (hi - 1 - lo) // BN
        slot_vlast = (2 * s_last + 1) % 3
        vb_last = s_last & 1
        v_phase_last = (s_last >> 1) & 1

        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
        m_i = m_ij

        mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
        pv_last = warpgroup_mma(p_bf16, kv_smem.index(slot_vlast), acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
        gl.thread_barrier()

    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


def _tma_q_desc(q: torch.Tensor, BM: int):
    N, H, HD = q.shape
    if q.stride(1) != HD or q.stride(2) != 1 or (q.stride(0) * 2) % 16 != 0:
        q = q.contiguous()
    return TensorDescriptor(q, [N, H * HD], [q.stride(0), 1], [BM, HD], gl.NVMMASharedLayout(128, 16))


def launch_tma_ss_pipe_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    desc_q = _tma_q_desc(q, BM)
    desc_k, desc_v, desc_pb = _tma_descs(k, v, P, BN, rel_ext)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_ss_pipe_w4[(triton.cdiv(N, BM), H)](
        desc_q, desc_k, desc_v, r, desc_pb, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW)
    return out, lse


def launch_tma_ss_pipe_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    NW, BN = 4, 64
    BM = (16 * NW) // HP
    desc_k, desc_v, desc_pb = _tma_descs(k, v, P, BN, rel_ext)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_ss_pipe_gqa4_w4[(triton.cdiv(N, BM), KV)](
        q, desc_k, desc_v, r, desc_pb, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW, num_warps=NW)
    return out, lse


def _check_sr19_fwd(q, k, r, rel_ext: int, is_sliding: bool, window: int, allowed_gqa=None, name: str = "sr19_fwd") -> int:
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0 or rel_ext < 64 or (rel_ext % 16) != 0 or (is_sliding and window < 1):
        raise ValueError(
            f"{name} unsupported shape: HD={HD}, DR={DR}, H={H}, KV={KV}, rel_ext={rel_ext}, win={window}"
        )
    hp = H // KV
    if allowed_gqa is not None and hp not in allowed_gqa:
        raise ValueError(f"{name} requires GQA in {allowed_gqa}, got GQA={hp}")
    return hp


# Plug-in entrypoints for `sr19_a2_fwd.py` (`register_a2_candidate("fwd", ...)`) and ladder `gd_a2`:
# Each entrypoint validates its exact native `(HD, DR, REL, GQA)` domain and raises `ValueError` instead of silently
# delegating to another kernel so `_gl_check` falls back visibly on unsupported shapes.
def launch_fwd_sr19_tf_fast(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                            block_bounds_fn, need_lse: bool = True):
    _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, None, "launch_fwd_sr19_tf_fast")
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 64, 64)
    return launch_tf_fast(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext)


def launch_fwd_sr19_tma_fast(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                             block_bounds_fn, need_lse: bool = True):
    _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, None, "launch_fwd_sr19_tma_fast")
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 64, 64)
    return launch_tma_fast(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext)


def launch_fwd_sr19_gqa4_bm16_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                 block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_gqa4_bm16_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_gqa4_packed(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, bm, 4)


def launch_fwd_sr19_tma_gqa4_bm16_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                     block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_gqa4_bm16_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_gqa4_packed(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, bm, 4)


def launch_fwd_sr19_gqa4_bm32_w8(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                 block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_gqa4_bm32_w8")
    bm = 128 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_gqa4_packed(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, bm, 8)


def launch_fwd_sr19_tma_gqa4_bm32_w8(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                     block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_gqa4_bm32_w8")
    bm = 128 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_gqa4_packed(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext, bm, 8)


def launch_fwd_sr19_tma_ss_pipe_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                   block_bounds_fn, need_lse: bool = True):
    _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, None, "launch_fwd_sr19_tma_ss_pipe_w4")
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 64, 64)
    return launch_tma_ss_pipe_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext)


def launch_fwd_sr19_tma_ss_pipe_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                        block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_ss_pipe_gqa4_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_pipe_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext)


@gluon.jit
def _fwd_sr19_tma_ss_pipe_thalf_w4(desc_q, desc_k, desc_v, R, desc_pb_half, SINK, DS, KVLO, OUT, LSE,
                                   sqn, sqh, srn, srh, ssn, N, sm_scale,
                                   GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                                   WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr,
                                   BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr,
                                   OVERLAP_EXP: gl.constexpr = False, WRITE_LSE: gl.constexpr = True):
    """Wave-3 Hopper SS-WGMMA + 3-slot kv_smem ring + 2D TMA (`BM=64, HP=1, NW=4`, 105.04 KiB -> 2 CTAs/SM, 0 B spill):
    splits `R @ PB^T` into two 32-reg `[64, 64]` halves so `thi` overlaps `qk1` asynchronously and hoists `m_ij + alpha`
    under `pv_tok` to eliminate inter-iteration Tensor Core bubbles across arbitrary `GQA >= 1`."""
    gl.static_assert(BM == 64 and BN == 64 and LAGW == 128 and NW == 4)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    Q_BYTES: gl.constexpr = BM * HD * 2
    KP_BYTES: gl.constexpr = (BN * HD + LAGW * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t64, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m, pid_h, kvh = _swizzle_gqa(GQA)
    m0 = pid_m * BM
    q_col = pid_h * HD
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))
    pw_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    bar_q = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bar_q, count=1)
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    if lo < hi:
        mbarrier.expect(bar_q, Q_BYTES)
        tma.async_copy_global_to_shared(desc_q, [m0, q_col], bar_q, q_smem)

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), kv_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_half, [REL - 1 - m0 + lo - BM, 0], bars_kp.index(0), pw_lo_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_half, [REL - 1 - m0 + lo, 0], bars_kp.index(0), pw_hi_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), kv_smem.index(1))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), kv_smem.index(2), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_half, [REL - 1 - m0 + lo + BN - BM, 0], bars_kp.index(1),
                                        pw_lo_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_half, [REL - 1 - m0 + lo + BN, 0], bars_kp.index(1),
                                        pw_hi_smem.index(1), pred=has_1)

        rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_t))
        r = gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh +
                    gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)

        mbarrier.wait(bar_q, phase=0)
        mbarrier.wait(bars_kp.index(0), phase=0)

        if ALL_BAND:
            tlo0 = warpgroup_mma(r, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([BM, 64], gl.float32, mma_t64),
                                 use_acc=False)
            t_smem.slice(0, 64, dim=1).store(tlo0)
            thi0_tok = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([BM, 64], gl.float32, mma_t64),
                                     use_acc=False, is_async=True)
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            thi0 = warpgroup_mma_wait(num_outstanding=1, deps=(thi0_tok,))
            t_smem.slice(64, 64, dim=1).store(thi0)
            gl.thread_barrier()
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,))
            view0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band0 = lo + BN > m0 - REL + 1
            if band0:
                tlo0 = warpgroup_mma(r, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([BM, 64], gl.float32, mma_t64),
                                     use_acc=False)
                t_smem.slice(0, 64, dim=1).store(tlo0)
                thi0 = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([BM, 64], gl.float32, mma_t64),
                                     use_acc=False)
                t_smem.slice(64, 64, dim=1).store(thi0)
                gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
            if band0:
                view0 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view0.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid0, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        gl.thread_barrier()

        for n0 in range(lo, hi - BN, BN):
            s = (n0 - lo) // BN
            n1 = n0 + BN
            slot_v1 = (2 * s) % 3
            slot_vs = (2 * s + 1) % 3
            slot_k1 = (2 * s + 2) % 3
            vb_s = s & 1
            vb_1 = 1 - vb_s
            v_phase_s = (s >> 1) & 1
            kpb_1 = (s + 1) & 1
            kp_phase_1 = ((s + 1) >> 1) & 1

            mbarrier.expect(bars_v.index(vb_1), V_BYTES)
            tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(vb_1), kv_smem.index(slot_v1))

            mbarrier.wait(bars_kp.index(kpb_1), phase=kp_phase_1)
            if ALL_BAND:
                tlo1 = warpgroup_mma(r, pw_lo_smem.index(kpb_1).permute([1, 0]),
                                     gl.zeros([BM, 64], gl.float32, mma_t64), use_acc=False)
                t_smem.slice(0, 64, dim=1).store(tlo1)
                thi1_tok = warpgroup_mma(r, pw_hi_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([BM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                qk1_tok = warpgroup_mma(q_smem, kv_smem.index(slot_k1).permute([1, 0]),
                                        gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                if not OVERLAP_EXP:
                    thi1 = warpgroup_mma_wait(num_outstanding=1, deps=(thi1_tok,))
                    t_smem.slice(64, 64, dim=1).store(thi1)
            else:
                if n1 + BN > m0 - REL + 1:
                    tlo1 = warpgroup_mma(r, pw_lo_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([BM, 64], gl.float32, mma_t64), use_acc=False)
                    t_smem.slice(0, 64, dim=1).store(tlo1)
                    thi1 = warpgroup_mma(r, pw_hi_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([BM, 64], gl.float32, mma_t64), use_acc=False)
                    t_smem.slice(64, 64, dim=1).store(thi1)
                qk1_tok = warpgroup_mma(q_smem, kv_smem.index(slot_k1).permute([1, 0]),
                                        gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
            m_i = m_ij

            mbarrier.wait(bars_v.index(vb_s), phase=v_phase_s)
            pv_tok = warpgroup_mma(p_bf16, kv_smem.index(slot_vs), acc, is_async=True)

            if ALL_BAND and OVERLAP_EXP:
                thi1 = warpgroup_mma_wait(num_outstanding=2, deps=(thi1_tok,))
                t_smem.slice(64, 64, dim=1).store(thi1)

            offs_n1 = n1 + gl.arange(0, BN, layout=col_s)
            dist1 = offs_m[:, None] - offs_n1[None, :]
            valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
            gl.thread_barrier()
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if ALL_BAND:
                view1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk1 = qk1 * sm_scale + gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s,
                                                         assert_trivial=True)
            else:
                qk1 = qk1 * sm_scale
                if n1 + BN > m0 - REL + 1:
                    view1 = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    qk1 = qk1 + gl.convert_layout(view1.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            qk = gl.where(valid1, qk1, -float("inf"))
            m_ij = gl.maximum(m_i, gl.max(qk, 1))
            alpha = gl.exp(m_i - m_ij)

            acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
            gl.thread_barrier()

            n2 = n0 + 2 * BN
            has_2 = n2 < hi
            kpb_2 = s & 1
            mbarrier.expect(bars_kp.index(kpb_2), KP_BYTES, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(kpb_2), kv_smem.index(slot_vs),
                                            pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_half, [REL - 1 - m0 + n2 - BM, 0], bars_kp.index(kpb_2),
                                            pw_lo_smem.index(kpb_2), pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_half, [REL - 1 - m0 + n2, 0], bars_kp.index(kpb_2),
                                            pw_hi_smem.index(kpb_2), pred=has_2)

        s_last = (hi - 1 - lo) // BN
        slot_vlast = (2 * s_last + 1) % 3
        vb_last = s_last & 1
        v_phase_last = (s_last >> 1) & 1

        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
        m_i = m_ij

        mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
        pv_last = warpgroup_mma(p_bf16, kv_smem.index(slot_vlast), acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
        gl.thread_barrier()

    mbarrier.invalidate(bar_q)
    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    if WRITE_LSE:
        gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _fwd_sr19_tma_ss_pipe_lag80_gqa4_w4(Q, desc_k, desc_v, R, desc_pb_lo, desc_pb_hi, SINK, DS, KVLO, OUT, LSE,
                                        sqn, sqh, srn, srh, ssn, N, sm_scale,
                                        GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                                        WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr,
                                        BN: gl.constexpr, LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
                                        OVERLAP_EXP: gl.constexpr = False, LO_LAGS: gl.constexpr = 16,
                                        WRITE_LSE: gl.constexpr = True):
    """Wave-3/Wave-5 Hopper SS-WGMMA + GQA-2/4/8 (`HP=GQA, BM=64//HP <= 32, NW=4`, 102-103 KiB -> 2 CTAs/SM, 0 B spill):
    prunes dead lag columns `0..(64-LO_LAGS-1)` via exact `(LO_LAGS + 64)`-lag skewed-slice stores (`80` lags at GQA=4/8,
    `96` lags at GQA=2), overlaps async `thi1 + tlo1 + qk1` (+ SFU `exp` when `OVERLAP_EXP=True`), and hoists `m_ij + alpha`
    under `pv_tok`."""
    RM: gl.constexpr = HP * BM
    LO_COL: gl.constexpr = 64 - LO_LAGS
    gl.static_assert(RM == 16 * NW)
    gl.static_assert(HP == GQA)
    gl.static_assert(BM <= 32 and BM <= LO_LAGS and BN == 64 and LAGW == 128)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KP_BYTES: gl.constexpr = (BN * HD + (LO_LAGS + 64) * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    mma_t16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LO_LAGS, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t64, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]],
                                                                 [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM
    h0 = kvh * HP
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LO_LAGS, DR], gl.NVMMASharedLayout(32, 16))
    pw_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    if lo < hi:
        qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
        qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
        qm = m0 + qa % BM
        qh = h0 + qa // BM
        cp.async_copy_global_to_shared(
            q_smem, Q + qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :], mask=(qm < N)[:, None]
        )
        cp.commit_group()

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), kv_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo - LO_LAGS, 0], bars_kp.index(0), pw_lo_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo, 0], bars_kp.index(0), pw_hi_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), kv_smem.index(1))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), kv_smem.index(2), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo + BN - LO_LAGS, 0], bars_kp.index(1),
                                        pw_lo_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo + BN, 0], bars_kp.index(1),
                                        pw_hi_smem.index(1), pred=has_1)

        ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
        rm = m0 + ta % BM
        r = gl.load(R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
                    gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
        r16 = gl.convert_layout(r, gl.DotOperandLayout(0, mma_t16, 2), assert_trivial=True)

        cp.wait_group(0)
        gl.thread_barrier()
        fence_async_shared()
        mbarrier.wait(bars_kp.index(0), phase=0)

        if ALL_BAND:
            thi0_tok = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64),
                                     use_acc=False, is_async=True)
            tlo0_tok = warpgroup_mma(r16, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_t16),
                                     use_acc=False, is_async=True)
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            thi0 = warpgroup_mma_wait(num_outstanding=2, deps=(thi0_tok,))
            t_smem.slice(64, 64, dim=1).store(thi0)
            tlo0 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo0_tok,))
            t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo0)
            gl.thread_barrier()
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,))
            view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band0 = lo + BN > m0 - REL + 1
            if band0:
                thi0 = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64),
                                     use_acc=False)
                t_smem.slice(64, 64, dim=1).store(thi0)
                tlo0 = warpgroup_mma(r16, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_t16),
                                     use_acc=False)
                t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo0)
                gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem, kv_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
            if band0:
                view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid0, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        gl.thread_barrier()

        for n0 in range(lo, hi - BN, BN):
            s = (n0 - lo) // BN
            n1 = n0 + BN
            slot_v1 = (2 * s) % 3
            slot_vs = (2 * s + 1) % 3
            slot_k1 = (2 * s + 2) % 3
            vb_s = s & 1
            vb_1 = 1 - vb_s
            v_phase_s = (s >> 1) & 1
            kpb_1 = (s + 1) & 1
            kp_phase_1 = ((s + 1) >> 1) & 1

            mbarrier.expect(bars_v.index(vb_1), V_BYTES)
            tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(vb_1), kv_smem.index(slot_v1))

            mbarrier.wait(bars_kp.index(kpb_1), phase=kp_phase_1)
            if ALL_BAND:
                thi1_tok = warpgroup_mma(r, pw_hi_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                tlo1_tok = warpgroup_mma(r16, pw_lo_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([RM, LO_LAGS], gl.float32, mma_t16), use_acc=False, is_async=True)
                qk1_tok = warpgroup_mma(q_smem, kv_smem.index(slot_k1).permute([1, 0]),
                                        gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                if not OVERLAP_EXP:
                    thi1 = warpgroup_mma_wait(num_outstanding=2, deps=(thi1_tok,))
                    t_smem.slice(64, 64, dim=1).store(thi1)
                    tlo1 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo1_tok,))
                    t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo1)
            else:
                if n1 + BN > m0 - REL + 1:
                    thi1 = warpgroup_mma(r, pw_hi_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False)
                    t_smem.slice(64, 64, dim=1).store(thi1)
                    tlo1 = warpgroup_mma(r16, pw_lo_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([RM, LO_LAGS], gl.float32, mma_t16), use_acc=False)
                    t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo1)
                qk1_tok = warpgroup_mma(q_smem, kv_smem.index(slot_k1).permute([1, 0]),
                                        gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
            m_i = m_ij

            mbarrier.wait(bars_v.index(vb_s), phase=v_phase_s)
            pv_tok = warpgroup_mma(p_bf16, kv_smem.index(slot_vs), acc, is_async=True)

            if ALL_BAND and OVERLAP_EXP:
                thi1 = warpgroup_mma_wait(num_outstanding=3, deps=(thi1_tok,))
                t_smem.slice(64, 64, dim=1).store(thi1)
                tlo1 = warpgroup_mma_wait(num_outstanding=2, deps=(tlo1_tok,))
                t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo1)

            offs_n1 = n1 + gl.arange(0, BN, layout=col_s)
            dist1 = offs_m[:, None] - offs_n1[None, :]
            valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
            gl.thread_barrier()
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if ALL_BAND:
                view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk1 = qk1 * sm_scale + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s,
                                                         assert_trivial=True)
            else:
                qk1 = qk1 * sm_scale
                if n1 + BN > m0 - REL + 1:
                    view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    qk1 = qk1 + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            qk = gl.where(valid1, qk1, -float("inf"))
            m_ij = gl.maximum(m_i, gl.max(qk, 1))
            alpha = gl.exp(m_i - m_ij)

            acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
            gl.thread_barrier()

            n2 = n0 + 2 * BN
            has_2 = n2 < hi
            kpb_2 = s & 1
            mbarrier.expect(bars_kp.index(kpb_2), KP_BYTES, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(kpb_2), kv_smem.index(slot_vs),
                                            pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + n2 - LO_LAGS, 0], bars_kp.index(kpb_2),
                                            pw_lo_smem.index(kpb_2), pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + n2, 0], bars_kp.index(kpb_2),
                                            pw_hi_smem.index(kpb_2), pred=has_2)

        s_last = (hi - 1 - lo) // BN
        slot_vlast = (2 * s_last + 1) % 3
        vb_last = s_last & 1
        v_phase_last = (s_last >> 1) & 1

        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
        m_i = m_ij

        mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
        pv_last = warpgroup_mma(p_bf16, kv_smem.index(slot_vlast), acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
        gl.thread_barrier()

    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    if WRITE_LSE:
        gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


def _tma_descs_split(k: torch.Tensor, v: torch.Tensor, P: torch.Tensor, BN: int, rel_ext: int, lo_rows: int):
    N, KV, HD = k.shape
    DR = P.shape[-1]
    if k.stride(1) != HD or k.stride(2) != 1 or (k.stride(0) * 2) % 16 != 0:
        k = k.contiguous()
    if v.stride(1) != HD or v.stride(2) != 1 or (v.stride(0) * 2) % 16 != 0:
        v = v.contiguous()
    p_slice = P if P.shape[0] == rel_ext else P[:rel_ext]
    pb_rev = p_slice.to(torch.bfloat16).flip(0).contiguous()
    desc_k = TensorDescriptor(k, [N, KV * HD], [k.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_v = TensorDescriptor(v, [N, KV * HD], [v.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_pb_lo = TensorDescriptor(pb_rev, [rel_ext, DR], [DR, 1], [lo_rows, DR], gl.NVMMASharedLayout(32, 16))
    desc_pb_hi = TensorDescriptor(pb_rev, [rel_ext, DR], [DR, 1], [64, DR], gl.NVMMASharedLayout(32, 16))
    return desc_k, desc_v, desc_pb_lo, desc_pb_hi


def launch_tma_ss_pipe_thalf_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                overlap_exp: bool = False, need_lse: bool = True):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    desc_q = _tma_q_desc(q, BM)
    _, desc_v, _, desc_pb_half = _tma_descs_split(k, v, P, BN, rel_ext, 64)
    if k.stride(1) != HD or k.stride(2) != 1 or (k.stride(0) * 2) % 16 != 0:
        k = k.contiguous()
    desc_k = TensorDescriptor(k, [N, KV * HD], [k.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    out = torch.empty_like(q)
    lse = torch.empty((N, H) if need_lse else (1,), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_ss_pipe_thalf_w4[(triton.cdiv(N, BM), H)](
        desc_q, desc_k, desc_v, r, desc_pb_half, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, OVERLAP_EXP=overlap_exp, WRITE_LSE=need_lse, num_warps=NW)
    return out, lse


def launch_tma_ss_pipe_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                     overlap_exp: bool = False, need_lse: bool = True):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    NW, BN = 4, 64
    BM = (16 * NW) // HP
    lo_lags = max(16, BM)
    desc_k, desc_v, desc_pb_lo, desc_pb_hi = _tma_descs_split(k, v, P, BN, rel_ext, lo_lags)
    out = torch.empty_like(q)
    lse = torch.empty((N, H) if need_lse else (1,), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_ss_pipe_lag80_gqa4_w4[(triton.cdiv(N, BM), KV)](
        q, desc_k, desc_v, r, desc_pb_lo, desc_pb_hi, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW, OVERLAP_EXP=overlap_exp, LO_LAGS=lo_lags, WRITE_LSE=need_lse, num_warps=NW)
    return out, lse


def launch_fwd_sr19_tma_ss_pipe_thalf_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                         block_bounds_fn, need_lse: bool = True):
    _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, None, "launch_fwd_sr19_tma_ss_pipe_thalf_w4")
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 64, 64)
    return launch_tma_ss_pipe_thalf_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                       False, need_lse=need_lse)


def launch_fwd_sr19_tma_ss_pipe_thalf_ov_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                            block_bounds_fn, need_lse: bool = True):
    _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, None, "launch_fwd_sr19_tma_ss_pipe_thalf_ov_w4")
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 64, 64)
    return launch_tma_ss_pipe_thalf_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                       True, need_lse=need_lse)


def launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                              block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_pipe_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                            overlap_exp=False, need_lse=need_lse)


@gluon.jit
def _fwd_sr19_tma_ss_pipe_lag_gqa_w8(Q, desc_k, desc_v, R, desc_pb_lo, desc_pb_hi, SINK, DS, KVLO, OUT, LSE,
                                     sqn, sqh, srn, srh, ssn, N, sm_scale,
                                     GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                                     WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr,
                                     BN: gl.constexpr, LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr):
    """Wave-4 Hopper 2-Warpgroup (`NW=8, RM=128, HP=GQA in {2,4,8}, BM=128//HP`) SS-WGMMA + 2-stage K + 2-stage V TMA:
    - Shares a single `k_smem[2, 64, 128]` + `v_smem[2, 64, 128]` across both warpgroups (`128` query rows/CTA),
      cutting global/L2 -> SMEM K & V TMA traffic by `-50%` (`4.56 GB -> 2.28 GB` at `N=32K`) at matched `8 warps/SM`.
    - Prefetches both `K+PB` (`t = s+3`) and `V` (`t = s+2`) 1.5 full iterations ahead with zero slot coupling.
    - Prunes dead lag columns `0 .. (64 - BM - 1)` via `LO_LAGS = BM` (`96` lags = `-25%` at `GQA=4`, `80` lags = `-37.5%`
      at `GQA=8`), overlaps async `thi + tlo + qk1` (or split `tlo + async thi/qk1` at `BM=64`), and hoists `m_ij + alpha`
      under `pv_tok`."""
    RM: gl.constexpr = HP * BM
    LO_LAGS: gl.constexpr = BM
    LO_COL: gl.constexpr = 64 - BM
    gl.static_assert(NW == 8 and RM == 128)
    gl.static_assert(HP == GQA)
    gl.static_assert((BM == 16 or BM == 32 or BM == 64) and BN == 64 and LAGW == 128)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KP_BYTES: gl.constexpr = (BN * HD + (LO_LAGS + 64) * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    mma_tlo: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LO_LAGS, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t64, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]],
                                                                 [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM
    h0 = kvh * HP
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LO_LAGS, DR], gl.NVMMASharedLayout(32, 16))
    pw_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)
    gl.thread_barrier()

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    if lo < hi:
        qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
        qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
        qm = m0 + qa % BM
        qh = h0 + qa // BM
        cp.async_copy_global_to_shared(
            q_smem, Q + qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :], mask=(qm < N)[:, None]
        )
        cp.commit_group()

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), k_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo - LO_LAGS, 0], bars_kp.index(0), pw_lo_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo, 0], bars_kp.index(0), pw_hi_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem.index(0))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), k_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo + BN - LO_LAGS, 0], bars_kp.index(1),
                                        pw_lo_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo + BN, 0], bars_kp.index(1),
                                        pw_hi_smem.index(1), pred=has_1)

        mbarrier.expect(bars_v.index(1), V_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_v, [lo + BN, kv_col], bars_v.index(1), v_smem.index(1), pred=has_1)

        ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
        rm = m0 + ta % BM
        r = gl.load(R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
                    gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
        rlo = gl.convert_layout(r, gl.DotOperandLayout(0, mma_tlo, 2), assert_trivial=True)

        cp.wait_group(0)
        gl.thread_barrier()
        fence_async_shared()
        mbarrier.wait(bars_kp.index(0), phase=0)

        if ALL_BAND:
            if LO_LAGS < 64:
                thi0_tok = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64),
                                         use_acc=False, is_async=True)
                tlo0_tok = warpgroup_mma(rlo, pw_lo_smem.index(0).permute([1, 0]),
                                         gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False, is_async=True)
                qk0_tok = warpgroup_mma(q_smem, k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                        use_acc=False, is_async=True)
                offs_n0 = lo + gl.arange(0, BN, layout=col_s)
                dist0 = offs_m[:, None] - offs_n0[None, :]
                valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
                thi0 = warpgroup_mma_wait(num_outstanding=2, deps=(thi0_tok,))
                t_smem.slice(64, 64, dim=1).store(thi0)
                tlo0 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo0_tok,))
                t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo0)
            else:
                tlo0 = warpgroup_mma(rlo, pw_lo_smem.index(0).permute([1, 0]),
                                     gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False)
                t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo0)
                thi0_tok = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64),
                                         use_acc=False, is_async=True)
                qk0_tok = warpgroup_mma(q_smem, k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                        use_acc=False, is_async=True)
                offs_n0 = lo + gl.arange(0, BN, layout=col_s)
                dist0 = offs_m[:, None] - offs_n0[None, :]
                valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
                thi0 = warpgroup_mma_wait(num_outstanding=1, deps=(thi0_tok,))
                t_smem.slice(64, 64, dim=1).store(thi0)
            gl.thread_barrier()
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,))
            view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band0 = lo + BN > m0 - REL + 1
            if band0:
                thi0 = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64),
                                     use_acc=False)
                t_smem.slice(64, 64, dim=1).store(thi0)
                tlo0 = warpgroup_mma(rlo, pw_lo_smem.index(0).permute([1, 0]),
                                     gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False)
                t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo0)
                gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem, k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s),
                                    use_acc=False, is_async=True)
            offs_n0 = lo + gl.arange(0, BN, layout=col_s)
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
            if band0:
                view0 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        qk = gl.where(valid0, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        gl.thread_barrier()

        has_2_init = (lo + 2 * BN) < hi
        mbarrier.expect(bars_kp.index(0), KP_BYTES, pred=has_2_init)
        tma.async_copy_global_to_shared(desc_k, [lo + 2 * BN, kv_col], bars_kp.index(0), k_smem.index(0), pred=has_2_init)
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo + 2 * BN - LO_LAGS, 0], bars_kp.index(0),
                                        pw_lo_smem.index(0), pred=has_2_init)
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo + 2 * BN, 0], bars_kp.index(0),
                                        pw_hi_smem.index(0), pred=has_2_init)

        for n0 in range(lo, hi - BN, BN):
            s = (n0 - lo) // BN
            n1 = n0 + BN
            vb_s = s & 1
            v_phase_s = (s >> 1) & 1
            kpb_1 = (s + 1) & 1
            kp_phase_1 = ((s + 1) >> 1) & 1

            mbarrier.wait(bars_kp.index(kpb_1), phase=kp_phase_1)
            if ALL_BAND:
                if LO_LAGS < 64:
                    thi1_tok = warpgroup_mma(r, pw_hi_smem.index(kpb_1).permute([1, 0]),
                                             gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                    tlo1_tok = warpgroup_mma(rlo, pw_lo_smem.index(kpb_1).permute([1, 0]),
                                             gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False, is_async=True)
                    qk1_tok = warpgroup_mma(q_smem, k_smem.index(kpb_1).permute([1, 0]),
                                            gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                    thi1 = warpgroup_mma_wait(num_outstanding=2, deps=(thi1_tok,))
                    t_smem.slice(64, 64, dim=1).store(thi1)
                    tlo1 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo1_tok,))
                    t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo1)
                else:
                    tlo1 = warpgroup_mma(rlo, pw_lo_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False)
                    t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo1)
                    thi1_tok = warpgroup_mma(r, pw_hi_smem.index(kpb_1).permute([1, 0]),
                                             gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                    qk1_tok = warpgroup_mma(q_smem, k_smem.index(kpb_1).permute([1, 0]),
                                            gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                    thi1 = warpgroup_mma_wait(num_outstanding=1, deps=(thi1_tok,))
                    t_smem.slice(64, 64, dim=1).store(thi1)
            else:
                if n1 + BN > m0 - REL + 1:
                    thi1 = warpgroup_mma(r, pw_hi_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False)
                    t_smem.slice(64, 64, dim=1).store(thi1)
                    tlo1 = warpgroup_mma(rlo, pw_lo_smem.index(kpb_1).permute([1, 0]),
                                         gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False)
                    t_smem.slice(LO_COL, LO_LAGS, dim=1).store(tlo1)
                qk1_tok = warpgroup_mma(q_smem, k_smem.index(kpb_1).permute([1, 0]),
                                        gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
            m_i = m_ij

            mbarrier.wait(bars_v.index(vb_s), phase=v_phase_s)
            pv_tok = warpgroup_mma(p_bf16, v_smem.index(vb_s), acc, is_async=True)

            offs_n1 = n1 + gl.arange(0, BN, layout=col_s)
            dist1 = offs_m[:, None] - offs_n1[None, :]
            valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
            gl.thread_barrier()
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if ALL_BAND:
                view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk1 = qk1 * sm_scale + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s,
                                                         assert_trivial=True)
            else:
                qk1 = qk1 * sm_scale
                if n1 + BN > m0 - REL + 1:
                    view1 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    qk1 = qk1 + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
            qk = gl.where(valid1, qk1, -float("inf"))
            m_ij = gl.maximum(m_i, gl.max(qk, 1))
            alpha = gl.exp(m_i - m_ij)

            acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
            gl.thread_barrier()

            n2 = n0 + 2 * BN
            has_2 = n2 < hi
            mbarrier.expect(bars_v.index(vb_s), V_BYTES, pred=has_2)
            tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(vb_s), v_smem.index(vb_s), pred=has_2)

            n3 = n0 + 3 * BN
            has_3 = n3 < hi
            mbarrier.expect(bars_kp.index(kpb_1), KP_BYTES, pred=has_3)
            tma.async_copy_global_to_shared(desc_k, [n3, kv_col], bars_kp.index(kpb_1), k_smem.index(kpb_1), pred=has_3)
            tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + n3 - LO_LAGS, 0], bars_kp.index(kpb_1),
                                            pw_lo_smem.index(kpb_1), pred=has_3)
            tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + n3, 0], bars_kp.index(kpb_1),
                                            pw_hi_smem.index(kpb_1), pred=has_3)

        s_last = (hi - 1 - lo) // BN
        vb_last = s_last & 1
        v_phase_last = (s_last >> 1) & 1

        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
        m_i = m_ij

        mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
        pv_last = warpgroup_mma(p_bf16, v_smem.index(vb_last), acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
        gl.thread_barrier()

    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


def launch_tma_ss_pipe_lag_gqa_w8(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    NW, BN = 8, 64
    BM = (16 * NW) // HP
    desc_k, desc_v, desc_pb_lo, desc_pb_hi = _tma_descs_split(k, v, P, BN, rel_ext, BM)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_ss_pipe_lag_gqa_w8[(triton.cdiv(N, BM), KV)](
        q, desc_k, desc_v, r, desc_pb_lo, desc_pb_hi, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW, num_warps=NW)
    return out, lse


def launch_fwd_sr19_tma_ss_pipe_lag_gqa_w8(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                           block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_ss_pipe_lag_gqa_w8")
    bm = 128 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_pipe_lag_gqa_w8(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext)


@gluon.jit
def _merge_bias_80(b_hi, b_lo16, m_loc, RM: gl.constexpr, mma_s: gl.constexpr):
    """Zero-`shfl` merge of `[RM, 64]` upper lag slice (`cols 64..127`) with `[RM, 16]` lower lag slice (`cols 48..63`)
    on chunk `0` (`cols 0..15`, `c16 < m_loc`)."""
    h01, h23 = b_hi.reshape([RM, 2, 32]).permute([0, 2, 1]).split()
    h0, h1 = h01.reshape([RM, 2, 16]).permute([0, 2, 1]).split()
    c16 = gl.arange(0, 16, layout=gl.SliceLayout(0, h0.type.layout))
    ml16 = gl.convert_layout(m_loc, gl.SliceLayout(1, h0.type.layout), assert_trivial=True)
    h0 = gl.where(c16[None, :] < ml16[:, None], gl.convert_layout(b_lo16, h0.type.layout, assert_trivial=True), h0)
    h01_new = gl.convert_layout(gl.join(h0, h1).permute([0, 2, 1]).reshape([RM, 32]), h23.type.layout, assert_trivial=True)
    return gl.convert_layout(gl.join(h01_new, h23).permute([0, 2, 1]).reshape([RM, 64]), mma_s, assert_trivial=True)


@gluon.jit
def _fwd_sr19_tma_ss_pipe4_lag80_gqa4_w4(
    Q, desc_k, desc_v, R, desc_pb_lo, desc_pb_hi, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr,
    BN: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr, OVERLAP_EXP: gl.constexpr,
    WRITE_LSE: gl.constexpr = True,
):
    """Wave-5 Hopper Decoupled 4-Slot (`k_smem[2, 64, 128]` + `v_smem[2, 64, 128]`) SS-WGMMA + GQA-4/8 (`NW=4`,
    `111.03 KiB <= 112.50 KiB -> 2 CTAs/SM`, `235-254` regs, `0 B` spill):
    - Replaces `[64, 128] fp32` `t_smem` (`33.0 KiB`) with compact `thi_smem[64, 64] + tlo_smem[64, 32]` (`26.0 KiB`)
      + zero-SHFL `_merge_bias_80`, freeing `16.0 KiB` for a dedicated 4th KV SMEM buffer (`k_smem[2] + v_smem[2]`).
    - Eliminates the `0`-cycle `K[s+2] + PB[s+2]` TMA stall in `kv_smem[3]` by issuing `K[s+2] + PB[s+2]` a full
      iteration ahead at the top of iteration `s`."""
    RM: gl.constexpr = HP * BM
    gl.static_assert(RM == 16 * NW and NW == 4)
    gl.static_assert(HP == GQA and BM <= 16 and BN == 64)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KP_BYTES: gl.constexpr = (BN * HD + (16 + 64) * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    mma_t16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t64, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)

    st_hi: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, 2], [128, 4]], [RM, 64], [1, 0])
    vw_hi: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, 1], [128, 4], [BM * 64, BM]], [RM, 64], [1, 0])
    st_lo: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[32, 2], [64, 4]], [RM, 32], [1, 0])
    vw_lo: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[32, 1], [64, 4], [BM * 32, BM]], [RM, 32], [1, 0])

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM
    h0 = kvh * HP
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 16, DR], gl.NVMMASharedLayout(32, 16))
    pw_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))
    thi_smem = gl.allocate_shared_memory(gl.float32, [RM, 64], st_hi)
    tlo_smem = gl.allocate_shared_memory(gl.float32, [RM, 32], st_lo)

    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    m_loc = ra % BM
    offs_m = m0 + m_loc
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)
    col_idx = gl.arange(0, BN, layout=col_s)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    if lo < hi:
        qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
        qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
        qm = m0 + qa % BM
        qh = h0 + qa // BM
        cp.async_copy_global_to_shared(
            q_smem, Q + qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :], mask=(qm < N)[:, None]
        )
        cp.commit_group()

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), k_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo - 16, 0], bars_kp.index(0), pw_lo_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo, 0], bars_kp.index(0), pw_hi_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem.index(0))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), k_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo + BN - 16, 0], bars_kp.index(1), pw_lo_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo + BN, 0], bars_kp.index(1), pw_hi_smem.index(1), pred=has_1)

        ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
        rm = m0 + ta % BM
        r = gl.load(
            R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
            gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :],
            mask=(rm < N)[:, None], other=0.0,
        )
        r16 = gl.convert_layout(r, gl.DotOperandLayout(0, mma_t16, 2), assert_trivial=True)

        cp.wait_group(0)
        gl.thread_barrier()
        fence_async_shared()
        mbarrier.wait(bars_kp.index(0), phase=0)

        if ALL_BAND:
            thi0_tok = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
            tlo0_tok = warpgroup_mma(r16, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False, is_async=True)
            qk0_tok = warpgroup_mma(q_smem, k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            offs_n0 = lo + col_idx
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            thi0 = warpgroup_mma_wait(num_outstanding=2, deps=(thi0_tok,))
            thi_smem.store(thi0)
            tlo0 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo0_tok,))
            tlo_smem.slice(0, 16, dim=1).store(tlo0)
            gl.thread_barrier()
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,))
            b_hi0 = gl.convert_layout(thi_smem._reinterpret(gl.float32, [RM, 64], vw_hi).load(acc_unpaired(RM, 64, NW)), mma_s, assert_trivial=True)
            b_lo0_16 = gl.convert_layout(tlo_smem._reinterpret(gl.float32, [RM, 32], vw_lo).slice(16, 16, dim=1).load(acc_unpaired(RM, 16, NW)), mma_t16, assert_trivial=True)
            qk = qk * sm_scale + _merge_bias_80(b_hi0, b_lo0_16, m_loc, RM, mma_s)
        else:
            band0 = lo + BN > m0 - REL + 1
            if band0:
                thi0 = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False)
                thi_smem.store(thi0)
                tlo0 = warpgroup_mma(r16, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False)
                tlo_smem.slice(0, 16, dim=1).store(tlo0)
                gl.thread_barrier()
            qk0_tok = warpgroup_mma(q_smem, k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            offs_n0 = lo + col_idx
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
            if band0:
                b_hi0 = gl.convert_layout(thi_smem._reinterpret(gl.float32, [RM, 64], vw_hi).load(acc_unpaired(RM, 64, NW)), mma_s, assert_trivial=True)
                b_lo0_16 = gl.convert_layout(tlo_smem._reinterpret(gl.float32, [RM, 32], vw_lo).slice(16, 16, dim=1).load(acc_unpaired(RM, 16, NW)), mma_t16, assert_trivial=True)
                qk = qk + _merge_bias_80(b_hi0, b_lo0_16, m_loc, RM, mma_s)
        qk = gl.where(valid0, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        gl.thread_barrier()

        for n0 in range(lo, hi - BN, BN):
            s = (n0 - lo) // BN
            n1 = n0 + BN
            n2 = n0 + 2 * BN
            s_cur = s & 1
            s_nxt = 1 - s_cur
            v_phase_s = (s >> 1) & 1
            kp_phase_1 = ((s + 1) >> 1) & 1
            has_2 = n2 < hi

            mbarrier.expect(bars_v.index(s_nxt), V_BYTES)
            tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(s_nxt), v_smem.index(s_nxt))

            mbarrier.expect(bars_kp.index(s_cur), KP_BYTES, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(s_cur), k_smem.index(s_cur), pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + n2 - 16, 0], bars_kp.index(s_cur), pw_lo_smem.index(s_cur), pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + n2, 0], bars_kp.index(s_cur), pw_hi_smem.index(s_cur), pred=has_2)

            mbarrier.wait(bars_kp.index(s_nxt), phase=kp_phase_1)
            if ALL_BAND:
                thi1_tok = warpgroup_mma(r, pw_hi_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                tlo1_tok = warpgroup_mma(r16, pw_lo_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False, is_async=True)
                qk1_tok = warpgroup_mma(q_smem, k_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                if not OVERLAP_EXP:
                    thi1 = warpgroup_mma_wait(num_outstanding=2, deps=(thi1_tok,))
                    thi_smem.store(thi1)
                    tlo1 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo1_tok,))
                    tlo_smem.slice(0, 16, dim=1).store(tlo1)
            else:
                if n1 + BN > m0 - REL + 1:
                    thi1 = warpgroup_mma(r, pw_hi_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False)
                    thi_smem.store(thi1)
                    tlo1 = warpgroup_mma(r16, pw_lo_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False)
                    tlo_smem.slice(0, 16, dim=1).store(tlo1)
                qk1_tok = warpgroup_mma(q_smem, k_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
            m_i = m_ij

            mbarrier.wait(bars_v.index(s_cur), phase=v_phase_s)
            pv_tok = warpgroup_mma(p_bf16, v_smem.index(s_cur), acc, is_async=True)

            if ALL_BAND and OVERLAP_EXP:
                thi1 = warpgroup_mma_wait(num_outstanding=3, deps=(thi1_tok,))
                thi_smem.store(thi1)
                tlo1 = warpgroup_mma_wait(num_outstanding=2, deps=(tlo1_tok,))
                tlo_smem.slice(0, 16, dim=1).store(tlo1)

            offs_n1 = n1 + col_idx
            dist1 = offs_m[:, None] - offs_n1[None, :]
            valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
            gl.thread_barrier()
            qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,))
            if ALL_BAND:
                b_hi1 = gl.convert_layout(thi_smem._reinterpret(gl.float32, [RM, 64], vw_hi).load(acc_unpaired(RM, 64, NW)), mma_s, assert_trivial=True)
                b_lo1_16 = gl.convert_layout(tlo_smem._reinterpret(gl.float32, [RM, 32], vw_lo).slice(16, 16, dim=1).load(acc_unpaired(RM, 16, NW)), mma_t16, assert_trivial=True)
                qk1 = qk1 * sm_scale + _merge_bias_80(b_hi1, b_lo1_16, m_loc, RM, mma_s)
            else:
                qk1 = qk1 * sm_scale
                if n1 + BN > m0 - REL + 1:
                    b_hi1 = gl.convert_layout(thi_smem._reinterpret(gl.float32, [RM, 64], vw_hi).load(acc_unpaired(RM, 64, NW)), mma_s, assert_trivial=True)
                    b_lo1_16 = gl.convert_layout(tlo_smem._reinterpret(gl.float32, [RM, 32], vw_lo).slice(16, 16, dim=1).load(acc_unpaired(RM, 16, NW)), mma_t16, assert_trivial=True)
                    qk1 = qk1 + _merge_bias_80(b_hi1, b_lo1_16, m_loc, RM, mma_s)
            qk = gl.where(valid1, qk1, -float("inf"))
            m_ij = gl.maximum(m_i, gl.max(qk, 1))
            alpha = gl.exp(m_i - m_ij)

            acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
            gl.thread_barrier()

        s_last = (hi - 1 - lo) // BN
        vb_last = s_last & 1
        v_phase_last = (s_last >> 1) & 1

        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
        m_i = m_ij

        mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
        pv_last = warpgroup_mma(p_bf16, v_smem.index(vb_last), acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
        gl.thread_barrier()

    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(
        OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :],
        out.to(gl.bfloat16), mask=(om < N)[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


def launch_tma_ss_pipe4_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                      overlap_exp: bool = False, need_lse: bool = True):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    NW, BN = 4, 64
    BM = (16 * NW) // HP
    desc_k, desc_v, desc_pb_lo, desc_pb_hi = _tma_descs_split(k, v, P, BN, rel_ext, 16)
    out = torch.empty_like(q)
    lse = torch.empty((N, H) if need_lse else (1,), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_ss_pipe4_lag80_gqa4_w4[(triton.cdiv(N, BM), KV)](
        q, desc_k, desc_v, r, desc_pb_lo, desc_pb_hi, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        HP=HP, NW=NW, OVERLAP_EXP=overlap_exp, WRITE_LSE=need_lse, num_warps=NW)
    return out, lse


def launch_fwd_sr19_tma_ss_pipe_ov_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                                 block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_ss_pipe_ov_lag80_gqa4_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_pipe_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                            overlap_exp=True, need_lse=need_lse)


def launch_fwd_sr19_tma_ss_pipe4_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                               block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (4, 8), "launch_fwd_sr19_tma_ss_pipe4_lag80_gqa4_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_pipe4_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                             overlap_exp=False, need_lse=need_lse)


def launch_fwd_sr19_tma_ss_pipe4_ov_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                                  block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (4, 8), "launch_fwd_sr19_tma_ss_pipe4_ov_lag80_gqa4_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_pipe4_lag80_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                             overlap_exp=True, need_lse=need_lse)


# ------------------------------------------------------------------ Wave-6: Hopper 12-Warp `gl.warp_specialize`
# (`1` TMA Producer WG [40 regs] + `2` Consumer WGs [232 regs each], 384 threads/CTA, 209.47-212.47 KiB <= 227.00 KiB,
# 0 B spill, 4 disjoint hardware barriers):
#   - Cuts global/L2 -> SMEM `K+V` TMA traffic by `-50%` (`4.28 GB -> 2.18 GB` at `N=32K`) by sharing 3-stage
#     `k_smem[3, 64, 128]` + `v_smem[3, 64, 128]` across two independent 4-warp consumer warpgroups (`WG0`: `[m0, m0+BM)`,
#     `WG1`: `[m0+BM, m0+2*BM)`).
#   - Uses exact 3-phase contiguous step split (`[0, step_start) + [step_start, step_end) + [step_end, n_steps)`) from
#     BN-aligned `KVLO_WG`, eliminating per-tile `if active:` branches and cross-warp `gl.min` scratch SMEM.
#   - Supports both synchronous-PV (`PIPE_PV=False`) and 4-deep cross-iteration async-PV (`PIPE_PV=True`: `PV[s] +
#     thi[s+1] + tlo[s+1] + QK[s+1]` concurrently in flight on the Tensor Core).


@gluon.jit
def _ws12_producer(
    desc_k, desc_v, desc_pb_lo, desc_pb_hi,
    k_smem, v_smem, pw0_lo_smem, pw0_hi_smem, pw1_lo_smem, pw1_hi_smem,
    bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty,
    cfg_bm,
    m0, lo, hi, kv_col, rel_rt,
):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LO_WG: gl.constexpr = pw0_lo_smem.shape[1]
    DR: gl.constexpr = pw0_hi_smem.shape[2]
    BM: gl.constexpr = cfg_bm.shape[0]
    KP_BYTES: gl.constexpr = (BN * HD + 2 * (LO_WG + 64) * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    m1 = m0 + BM
    n_steps = gl.where(lo < hi, gl.cdiv(hi - lo, BN), 0)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        slot = step % NST
        if step >= NST:
            empty_phase = ((step - NST) // NST) & 1
            mbarrier.wait(
                bars_kp_empty.index(slot), phase=empty_phase,
                deps=(k_smem, pw0_lo_smem, pw0_hi_smem, pw1_lo_smem, pw1_hi_smem),
            )
        mbarrier.expect(bars_kp_full.index(slot), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [n0, kv_col], bars_kp_full.index(slot), k_smem.index(slot))
        tma.async_copy_global_to_shared(
            desc_pb_lo, [rel_rt - 1 - m0 + n0 - LO_WG, 0], bars_kp_full.index(slot), pw0_lo_smem.index(slot)
        )
        tma.async_copy_global_to_shared(
            desc_pb_hi, [rel_rt - 1 - m0 + n0, 0], bars_kp_full.index(slot), pw0_hi_smem.index(slot)
        )
        tma.async_copy_global_to_shared(
            desc_pb_lo, [rel_rt - 1 - m1 + n0 - LO_WG, 0], bars_kp_full.index(slot), pw1_lo_smem.index(slot)
        )
        tma.async_copy_global_to_shared(
            desc_pb_hi, [rel_rt - 1 - m1 + n0, 0], bars_kp_full.index(slot), pw1_hi_smem.index(slot)
        )

        if step >= NST:
            empty_phase = ((step - NST) // NST) & 1
            mbarrier.wait(bars_v_empty.index(slot), phase=empty_phase, deps=(v_smem,))
        mbarrier.expect(bars_v_full.index(slot), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [n0, kv_col], bars_v_full.index(slot), v_smem.index(slot))


@gluon.jit
def _ws12_drain_range(
    s_beg, s_end, k_smem, v_smem, pw_lo_smem, pw_hi_smem,
    bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty,
    NST: gl.constexpr,
):
    for step in range(s_beg, s_end):
        slot = step % NST
        phase = (step // NST) & 1
        mbarrier.wait(bars_kp_full.index(slot), phase=phase, deps=(k_smem, pw_lo_smem, pw_hi_smem))
        gl.thread_barrier()
        mbarrier.arrive(bars_kp_empty.index(slot))
        mbarrier.wait(bars_v_full.index(slot), phase=phase, deps=(v_smem,))
        gl.thread_barrier()
        mbarrier.arrive(bars_v_empty.index(slot))


@gluon.jit
def _ws12_consumer(
    Q, R, SINK, DS, OUT, LSE,
    q_wg, k_smem, v_smem, pw_lo_smem, pw_hi_smem, t_wg,
    bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty,
    cfg_bm, cfg_flags, cfg_wg,
    m0, h0, lo, hi, lo_wg, sqn, sqh, srn, srh, ssn, N, sm_scale, rel_rt, win_rt,
):
    NW: gl.constexpr = 4
    RM: gl.constexpr = q_wg.shape[0]
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LO_WG: gl.constexpr = pw_lo_smem.shape[1]
    DR: gl.constexpr = pw_hi_smem.shape[2]
    LAGW: gl.constexpr = t_wg.shape[1]
    BM: gl.constexpr = cfg_bm.shape[0]
    LO_COL: gl.constexpr = 64 - LO_WG
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    WRITE_LSE: gl.constexpr = (FLAGS & 1) != 0
    IS_SLIDING: gl.constexpr = (FLAGS & 2) != 0
    ALL_BAND: gl.constexpr = (FLAGS & 4) != 0
    PIPE_PV: gl.constexpr = (FLAGS & 8) != 0

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    mma_tlo: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LO_WG, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t64, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )

    m_wg = m0 + WG_ID * BM
    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m_wg + ra % BM
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, win_rt - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)

    n_steps = gl.where(lo < hi, gl.cdiv(hi - lo, BN), 0)
    if n_steps > 0:
        hi_wg = gl.minimum(N, m_wg + BM)
        has_work = (m_wg < N) & (lo_wg < hi_wg)
        step_start = gl.where(has_work, (lo_wg - lo) // BN, n_steps)
        step_end = gl.where(has_work, gl.cdiv(hi_wg - lo, BN), n_steps)

        _ws12_drain_range(
            0, step_start, k_smem, v_smem, pw_lo_smem, pw_hi_smem,
            bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty, NST,
        )

        if step_start < step_end:
            qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
            qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
            qm = m_wg + qa % BM
            qh = h0 + qa // BM
            cp.async_copy_global_to_shared(
                q_wg, Q + qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :], mask=(qm < N)[:, None]
            )
            cp.commit_group()

            ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
            rm = m_wg + ta % BM
            r = gl.load(
                R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
                gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :],
                mask=(rm < N)[:, None], other=0.0,
            )
            rlo = gl.convert_layout(r, gl.DotOperandLayout(0, mma_tlo, 2), assert_trivial=True)
            col_idx = gl.arange(0, BN, layout=col_s)

            cp.wait_group(0)
            fence_async_shared()
            gl.thread_barrier()

            if PIPE_PV:
                slot0 = step_start % NST
                phase0 = (step_start // NST) & 1
                n0_init = lo + step_start * BN
                mbarrier.wait(bars_kp_full.index(slot0), phase=phase0, deps=(k_smem, pw_lo_smem, pw_hi_smem))
                if ALL_BAND:
                    thi0_tok = warpgroup_mma(
                        r, pw_hi_smem.index(slot0).permute([1, 0]),
                        gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True,
                    )
                    tlo0_tok = warpgroup_mma(
                        rlo, pw_lo_smem.index(slot0).permute([1, 0]),
                        gl.zeros([RM, LO_WG], gl.float32, mma_tlo), use_acc=False, is_async=True,
                    )
                    qk0_tok = warpgroup_mma(
                        q_wg, k_smem.index(slot0).permute([1, 0]),
                        gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True,
                    )
                    offs_n0 = n0_init + col_idx
                    dist0 = offs_m[:, None] - offs_n0[None, :]
                    valid0 = (offs_n0 < hi_wg)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
                    thi0 = warpgroup_mma_wait(num_outstanding=2, deps=(thi0_tok,))
                    t_wg.slice(64, 64, dim=1).store(thi0)
                    tlo0 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo0_tok,))
                    t_wg.slice(LO_COL, LO_WG, dim=1).store(tlo0)
                    qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,))
                    gl.thread_barrier()
                    mbarrier.arrive(bars_kp_empty.index(slot0))
                    view0 = t_wg._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    qk = qk * sm_scale + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                else:
                    band0 = n0_init + BN > m_wg - rel_rt + 1
                    if band0:
                        thi0 = warpgroup_mma(
                            r, pw_hi_smem.index(slot0).permute([1, 0]),
                            gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False,
                        )
                        t_wg.slice(64, 64, dim=1).store(thi0)
                        tlo0 = warpgroup_mma(
                            rlo, pw_lo_smem.index(slot0).permute([1, 0]),
                            gl.zeros([RM, LO_WG], gl.float32, mma_tlo), use_acc=False,
                        )
                        t_wg.slice(LO_COL, LO_WG, dim=1).store(tlo0)
                        gl.thread_barrier()
                    qk0_tok = warpgroup_mma(
                        q_wg, k_smem.index(slot0).permute([1, 0]),
                        gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True,
                    )
                    offs_n0 = n0_init + col_idx
                    dist0 = offs_m[:, None] - offs_n0[None, :]
                    valid0 = (offs_n0 < hi_wg)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
                    qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
                    gl.thread_barrier()
                    mbarrier.arrive(bars_kp_empty.index(slot0))
                    if band0:
                        view0 = t_wg._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                        qk = qk + gl.convert_layout(view0.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

                qk = gl.where(valid0, qk, -float("inf"))
                m_ij = gl.maximum(m_i, gl.max(qk, 1))
                alpha = gl.exp(m_i - m_ij)

                for step in range(step_start, step_end - 1):
                    slot = step % NST
                    phase = (step // NST) & 1
                    step1 = step + 1
                    n1 = lo + step1 * BN
                    slot1 = step1 % NST
                    phase1 = (step1 // NST) & 1

                    p = gl.exp(qk - m_ij[:, None])
                    l_i = l_i * alpha + gl.sum(p, 1)
                    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
                    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                    m_i = m_ij

                    mbarrier.wait(bars_v_full.index(slot), phase=phase, deps=(v_smem,))
                    pv_tok = warpgroup_mma(p_bf16, v_smem.index(slot), acc, is_async=True)

                    if ALL_BAND:
                        mbarrier.wait(bars_kp_full.index(slot1), phase=phase1, deps=(k_smem, pw_lo_smem, pw_hi_smem))
                        thi1_tok = warpgroup_mma(
                            r, pw_hi_smem.index(slot1).permute([1, 0]),
                            gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True,
                        )
                        tlo1_tok = warpgroup_mma(
                            rlo, pw_lo_smem.index(slot1).permute([1, 0]),
                            gl.zeros([RM, LO_WG], gl.float32, mma_tlo), use_acc=False, is_async=True,
                        )
                        qk1_tok = warpgroup_mma(
                            q_wg, k_smem.index(slot1).permute([1, 0]),
                            gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True,
                        )
                        offs_n1 = n1 + col_idx
                        dist1 = offs_m[:, None] - offs_n1[None, :]
                        valid1 = (offs_n1 < hi_wg)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
                        acc = warpgroup_mma_wait(num_outstanding=3, deps=(pv_tok,))
                        gl.thread_barrier()
                        mbarrier.arrive(bars_v_empty.index(slot))
                        thi1 = warpgroup_mma_wait(num_outstanding=2, deps=(thi1_tok,))
                        t_wg.slice(64, 64, dim=1).store(thi1)
                        tlo1 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo1_tok,))
                        t_wg.slice(LO_COL, LO_WG, dim=1).store(tlo1)
                        qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,))
                        gl.thread_barrier()
                        mbarrier.arrive(bars_kp_empty.index(slot1))
                        view1 = t_wg._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                        qk1 = qk1 * sm_scale + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                    else:
                        offs_n1 = n1 + col_idx
                        dist1 = offs_m[:, None] - offs_n1[None, :]
                        valid1 = (offs_n1 < hi_wg)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
                        acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
                        gl.thread_barrier()
                        mbarrier.arrive(bars_v_empty.index(slot))
                        mbarrier.wait(bars_kp_full.index(slot1), phase=phase1, deps=(k_smem, pw_lo_smem, pw_hi_smem))
                        band1 = n1 + BN > m_wg - rel_rt + 1
                        if band1:
                            thi1 = warpgroup_mma(
                                r, pw_hi_smem.index(slot1).permute([1, 0]),
                                gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False,
                            )
                            t_wg.slice(64, 64, dim=1).store(thi1)
                            tlo1 = warpgroup_mma(
                                rlo, pw_lo_smem.index(slot1).permute([1, 0]),
                                gl.zeros([RM, LO_WG], gl.float32, mma_tlo), use_acc=False,
                            )
                            t_wg.slice(LO_COL, LO_WG, dim=1).store(tlo1)
                            gl.thread_barrier()
                        qk1_tok = warpgroup_mma(
                            q_wg, k_smem.index(slot1).permute([1, 0]),
                            gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True,
                        )
                        qk1 = warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,)) * sm_scale
                        gl.thread_barrier()
                        mbarrier.arrive(bars_kp_empty.index(slot1))
                        if band1:
                            view1 = t_wg._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                            qk1 = qk1 + gl.convert_layout(view1.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

                    qk = gl.where(valid1, qk1, -float("inf"))
                    m_ij = gl.maximum(m_i, gl.max(qk, 1))
                    alpha = gl.exp(m_i - m_ij)

                step_last = step_end - 1
                slot_last = step_last % NST
                phase_last = (step_last // NST) & 1
                p = gl.exp(qk - m_ij[:, None])
                l_i = l_i * alpha + gl.sum(p, 1)
                acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
                p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                m_i = m_ij
                mbarrier.wait(bars_v_full.index(slot_last), phase=phase_last, deps=(v_smem,))
                acc = warpgroup_mma(p_bf16, v_smem.index(slot_last), acc)
                gl.thread_barrier()
                mbarrier.arrive(bars_v_empty.index(slot_last))
            else:
                for step in range(step_start, step_end):
                    n0 = lo + step * BN
                    slot = step % NST
                    phase = (step // NST) & 1
                    mbarrier.wait(bars_kp_full.index(slot), phase=phase, deps=(k_smem, pw_lo_smem, pw_hi_smem))
                    if ALL_BAND:
                        thi_tok = warpgroup_mma(
                            r, pw_hi_smem.index(slot).permute([1, 0]),
                            gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True,
                        )
                        tlo_tok = warpgroup_mma(
                            rlo, pw_lo_smem.index(slot).permute([1, 0]),
                            gl.zeros([RM, LO_WG], gl.float32, mma_tlo), use_acc=False, is_async=True,
                        )
                        qk_tok = warpgroup_mma(
                            q_wg, k_smem.index(slot).permute([1, 0]),
                            gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True,
                        )
                        offs_n = n0 + col_idx
                        dist = offs_m[:, None] - offs_n[None, :]
                        valid = (offs_n < hi_wg)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
                        thi = warpgroup_mma_wait(num_outstanding=2, deps=(thi_tok,))
                        t_wg.slice(64, 64, dim=1).store(thi)
                        tlo = warpgroup_mma_wait(num_outstanding=1, deps=(tlo_tok,))
                        t_wg.slice(LO_COL, LO_WG, dim=1).store(tlo)
                        qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,))
                        gl.thread_barrier()
                        mbarrier.arrive(bars_kp_empty.index(slot))
                        view = t_wg._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                        qk = qk * sm_scale + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
                    else:
                        band = n0 + BN > m_wg - rel_rt + 1
                        if band:
                            thi = warpgroup_mma(
                                r, pw_hi_smem.index(slot).permute([1, 0]),
                                gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False,
                            )
                            t_wg.slice(64, 64, dim=1).store(thi)
                            tlo = warpgroup_mma(
                                rlo, pw_lo_smem.index(slot).permute([1, 0]),
                                gl.zeros([RM, LO_WG], gl.float32, mma_tlo), use_acc=False,
                            )
                            t_wg.slice(LO_COL, LO_WG, dim=1).store(tlo)
                            gl.thread_barrier()
                        qk_tok = warpgroup_mma(
                            q_wg, k_smem.index(slot).permute([1, 0]),
                            gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True,
                        )
                        offs_n = n0 + col_idx
                        dist = offs_m[:, None] - offs_n[None, :]
                        valid = (offs_n < hi_wg)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
                        qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
                        gl.thread_barrier()
                        mbarrier.arrive(bars_kp_empty.index(slot))
                        if band:
                            view = t_wg._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                            qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

                    qk = gl.where(valid, qk, -float("inf"))
                    m_ij = gl.maximum(m_i, gl.max(qk, 1))
                    alpha = gl.exp(m_i - m_ij)
                    p = gl.exp(qk - m_ij[:, None])
                    l_i = l_i * alpha + gl.sum(p, 1)
                    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
                    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                    m_i = m_ij

                    mbarrier.wait(bars_v_full.index(slot), phase=phase, deps=(v_smem,))
                    acc = warpgroup_mma(p_bf16, v_smem.index(slot), acc)
                    gl.thread_barrier()
                    mbarrier.arrive(bars_v_empty.index(slot))

        _ws12_drain_range(
            step_end, n_steps, k_smem, v_smem, pw_lo_smem, pw_hi_smem,
            bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty, NST,
        )

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m_wg + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(
        OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :],
        out.to(gl.bfloat16), mask=(om < N)[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _fwd_sr19_ws12_lag96_gqa4(
    Q, desc_k, desc_v, R, desc_pb_lo, desc_pb_hi, SINK, DS, KVLO_WG, OUT, LSE,
    sqn, sqh, srn, srh, ssn, nb_wg, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr,
    BN: gl.constexpr, LAGW: gl.constexpr, HP: gl.constexpr, LO_WG: gl.constexpr,
    NST: gl.constexpr, WRITE_LSE: gl.constexpr, PIPE_PV: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    BM_CTA: gl.constexpr = 2 * BM
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    gl.static_assert(RM == 64 and HP == GQA and BN == 64 and LAGW == 128 and LO_WG <= 32)
    FLAGS: gl.constexpr = (
        16
        + (1 if WRITE_LSE else 0)
        + (2 if IS_SLIDING else 0)
        + (4 if ALL_BAND else 0)
        + (8 if PIPE_PV else 0)
    )
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM_CTA
    h0 = kvh * HP
    kv_col = kvh * HD
    hi_ceil_bn = gl.cdiv(N, BN) * BN
    lo_wg0 = gl.load(KVLO_WG + 2 * pid_m)
    lo_wg1 = gl.load(KVLO_WG + 2 * pid_m + 1, mask=(2 * pid_m + 1 < nb_wg), other=hi_ceil_bn)
    lo = gl.minimum(lo_wg0, lo_wg1)
    hi = gl.minimum(N, m0 + BM_CTA)
    rel_rt = gl.full([], REL, gl.int32)
    win_rt = gl.full([], WINDOW, gl.int32)

    q0_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    q1_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw0_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LO_WG, DR], gl.NVMMASharedLayout(32, 16))
    pw0_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], gl.NVMMASharedLayout(32, 16))
    pw1_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LO_WG, DR], gl.NVMMASharedLayout(32, 16))
    pw1_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, 64, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    bars_kp_full = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    bars_kp_empty = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    bars_v_full = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    bars_v_empty = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    cfg_bm = gl.allocate_shared_memory(gl.int64, [BM, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(bars_kp_full.index(s), count=1)
        mbarrier.init(bars_kp_empty.index(s), count=2)
        mbarrier.init(bars_v_full.index(s), count=1)
        mbarrier.init(bars_v_empty.index(s), count=2)
    fence_async_shared()
    gl.thread_barrier()

    p_args = (
        desc_k, desc_v, desc_pb_lo, desc_pb_hi,
        k_smem, v_smem, pw0_lo_smem, pw0_hi_smem, pw1_lo_smem, pw1_hi_smem,
        bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty,
        cfg_bm,
        m0, lo, hi, kv_col, rel_rt,
    )
    c0_args = (
        Q, R, SINK, DS, OUT, LSE,
        q0_smem, k_smem, v_smem, pw0_lo_smem, pw0_hi_smem, t0_smem,
        bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty,
        cfg_bm, cfg_flags, cfg_wg0,
        m0, h0, lo, hi, lo_wg0, sqn, sqh, srn, srh, ssn, N, sm_scale, rel_rt, win_rt,
    )
    c1_args = (
        Q, R, SINK, DS, OUT, LSE,
        q1_smem, k_smem, v_smem, pw1_lo_smem, pw1_hi_smem, t1_smem,
        bars_kp_full, bars_kp_empty, bars_v_full, bars_v_empty,
        cfg_bm, cfg_flags, cfg_wg1,
        m0, h0, lo, hi, lo_wg1, sqn, sqh, srn, srh, ssn, N, sm_scale, rel_rt, win_rt,
    )
    gl.warp_specialize(
        [(_ws12_producer, p_args), (_ws12_consumer, c0_args), (_ws12_consumer, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[232, 232],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(bars_kp_full.index(s))
        mbarrier.invalidate(bars_kp_empty.index(s))
        mbarrier.invalidate(bars_v_full.index(s))
        mbarrier.invalidate(bars_v_empty.index(s))


def launch_ws12_lag96_gqa4(q, k, v, r, P, sinks_f, doc_start, kv_lo_wg, is_sliding, window, rel_ext,
                           pipe_pv: bool = False, need_lse: bool = True):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    BN, NST = 64, 3
    BM = 64 // HP
    BM_CTA = 2 * BM
    lo_wg = max(16, BM)
    desc_k, desc_v, desc_pb_lo, desc_pb_hi = _tma_descs_split(k, v, P, BN, rel_ext, lo_wg)
    out = torch.empty_like(q)
    lse = torch.empty((N, H) if need_lse else (1,), dtype=torch.float32, device=q.device)
    _fwd_sr19_ws12_lag96_gqa4[(triton.cdiv(N, BM_CTA), KV)](
        q, desc_k, desc_v, r, desc_pb_lo, desc_pb_hi, sinks_f, doc_start, kv_lo_wg, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        kv_lo_wg.shape[0], N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, LO_WG=lo_wg, NST=NST, WRITE_LSE=need_lse, PIPE_PV=pipe_pv, num_warps=4)
    return out, lse


def launch_fwd_sr19_ws12_lag96_gqa4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                    block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_ws12_lag96_gqa4")
    bm = 64 // hp
    kv_lo_wg, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_ws12_lag96_gqa4(q, k, v, r, P, sinks_f, doc_start, kv_lo_wg, is_sliding, window, rel_ext,
                                  pipe_pv=False, need_lse=need_lse)


def launch_fwd_sr19_ws12_pipe_lag96_gqa4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                         block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_ws12_pipe_lag96_gqa4")
    bm = 64 // hp
    kv_lo_wg, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_ws12_lag96_gqa4(q, k, v, r, P, sinks_f, doc_start, kv_lo_wg, is_sliding, window, rel_ext,
                                  pipe_pv=True, need_lse=need_lse)


@gluon.jit
def _qshfl_split_64_to_8s(x, RM: gl.constexpr):
    h03, h47 = x.reshape([RM, 2, 32]).permute([0, 2, 1]).split()
    h01, h23 = h03.reshape([RM, 2, 16]).permute([0, 2, 1]).split()
    h45, h67 = h47.reshape([RM, 2, 16]).permute([0, 2, 1]).split()
    h0, h1 = h01.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    h2, h3 = h23.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    h4, h5 = h45.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    h6, h7 = h67.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    return h0, h1, h2, h3, h4, h5, h6, h7


@gluon.jit
def _qshfl_join_8s_to_64(b0, b1, b2, b3, b4, b5, b6, b7, RM: gl.constexpr, mma_s: gl.constexpr):
    L8: gl.constexpr = b0.type.layout
    j01 = gl.join(b0, gl.convert_layout(b1, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    j23 = gl.join(gl.convert_layout(b2, L8, assert_trivial=True), gl.convert_layout(b3, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    j45 = gl.join(gl.convert_layout(b4, L8, assert_trivial=True), gl.convert_layout(b5, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    j67 = gl.join(gl.convert_layout(b6, L8, assert_trivial=True), gl.convert_layout(b7, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    L16: gl.constexpr = j01.type.layout
    j03 = gl.join(j01, gl.convert_layout(j23, L16, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 32])
    j47 = gl.join(gl.convert_layout(j45, L16, assert_trivial=True), gl.convert_layout(j67, L16, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 32])
    L32: gl.constexpr = j03.type.layout
    return gl.convert_layout(
        gl.join(j03, gl.convert_layout(j47, L32, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 64]),
        mma_s,
        assert_trivial=True,
    )


@gluon.jit
def _qshfl_bias(thi_in, tlo, m_loc, col_idx, RM: gl.constexpr, BM: gl.constexpr, LO_LAGS: gl.constexpr, mma_s: gl.constexpr):
    """Register-only 4-lane warp-quad shuffle relative position bias (`0 B` SMEM, `0` STS/LDS, `0` barriers).
    Exploits `NVMMADistributedLayout([3, 0], [4, 1], [16, N, 16])` invariance: within each 4-lane warp quad,
    `m_rem = m_loc & 7 == quad_id` is uniform across all 4 lanes and identical on `row0` and `row1 = row0 + 8`."""
    thi = gl.convert_layout(thi_in, mma_s, assert_trivial=True)
    h0, h1, h2, h3, h4, h5, h6, h7 = _qshfl_split_64_to_8s(thi, RM)
    if LO_LAGS == 16:
        l0, l1 = tlo.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
        s1 = _qshfl_join_8s_to_64(l1, h0, h1, h2, h3, h4, h5, h6, RM, mma_s)
        if BM == 8:
            curr_m = thi
            prev_m = s1
        else:
            s2 = _qshfl_join_8s_to_64(l0, l1, h0, h1, h2, h3, h4, h5, RM, mma_s)
            m_lt8 = (m_loc < 8)[:, None]
            curr_m = gl.where(m_lt8, thi, s1)
            prev_m = gl.where(m_lt8, s1, s2)
    else:
        l01, l23 = tlo.reshape([RM, 2, 16]).permute([0, 2, 1]).split()
        l0, l1 = l01.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
        l2, l3 = l23.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
        s1 = _qshfl_join_8s_to_64(l3, h0, h1, h2, h3, h4, h5, h6, RM, mma_s)
        s2 = _qshfl_join_8s_to_64(l2, l3, h0, h1, h2, h3, h4, h5, RM, mma_s)
        s3 = _qshfl_join_8s_to_64(l1, l2, l3, h0, h1, h2, h3, h4, RM, mma_s)
        s4 = _qshfl_join_8s_to_64(l0, l1, l2, l3, h0, h1, h2, h3, RM, mma_s)
        m_lt8 = (m_loc < 8)[:, None]
        m_lt16 = (m_loc < 16)[:, None]
        m_lt24 = (m_loc < 24)[:, None]
        curr_m = gl.where(m_lt16, gl.where(m_lt8, thi, s1), gl.where(m_lt24, s2, s3))
        prev_m = gl.where(m_lt16, gl.where(m_lt8, s1, s2), gl.where(m_lt24, s3, s4))

    keep_curr = ((col_idx & 7)[None, :] + (m_loc & 7)[:, None]) < 8
    mixed = gl.where(keep_curr, curr_m, prev_m)

    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 %tw, %qb, %qid, %ln, %sh0, %sh1, %se, %so;
            .reg .b32 %a0, %a1, %a2, %a3;
            .reg .pred %po;
            mov.u32 %tw, %laneid;
            and.b32 %qb, %tw, 28;
            bfe.u32 %qid, %tw, 2, 3;
            and.b32 %ln, %tw, 3;
            and.b32 %sh0, %qid, 1;
            setp.ne.u32 %po, %sh0, 0;
            add.u32 %sh1, %qid, 1;
            shr.u32 %sh1, %sh1, 1;
            shr.u32 %sh0, %qid, 1;
            sub.u32 %se, %ln, %sh1;
            and.b32 %se, %se, 3;
            or.b32 %se, %qb, %se;
            sub.u32 %so, %ln, %sh0;
            and.b32 %so, %so, 3;
            or.b32 %so, %qb, %so;
            selp.b32 %a0, $5, $4, %po;
            selp.b32 %a1, $4, $5, %po;
            selp.b32 %a2, $7, $6, %po;
            selp.b32 %a3, $6, $7, %po;
            shfl.sync.idx.b32 $0, %a0, %se, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 $1, %a1, %so, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 $2, %a2, %se, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 $3, %a3, %so, 0x1f, 0xffffffff;
        }
        """,
        constraints="=r,=r,=r,=r,r,r,r,r",
        args=[mixed],
        dtype=gl.float32,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _fwd_sr19_tma_ss_qshfl_gqa_w4(
    Q, desc_k, desc_v, R, desc_pb_lo, desc_pb_hi, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr,
    BN: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr, LO_LAGS: gl.constexpr,
    MASK_SPLIT: gl.constexpr, PIPE_PV: gl.constexpr, WRITE_LSE: gl.constexpr = True,
):
    """Wave-7 Hopper 2-CTA/SM (`86.03 KiB` SMEM at GQA=4/8, `88.03 KiB` at GQA=2, `NW=4`, `0 B` spill)
    Decoupled 4-Slot KV TMA + Register-Only Quad-Shuffle Relative Bias (`_qshfl_bias`) + Unmasked Interior
    Fast Path (`MASK_SPLIT`) + Continuous Loop-Carried `pv_tok` Zero-Drain Pipeline (`PIPE_PV`)."""
    RM: gl.constexpr = HP * BM
    gl.static_assert(RM == 16 * NW and NW == 4)
    gl.static_assert(HP == GQA and (BM == 8 or BM == 16 or BM == 32) and BN == 64)
    gl.static_assert((LO_LAGS == 16 and BM <= 16) or (LO_LAGS == 32 and BM == 32))
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    KP_BYTES: gl.constexpr = (BN * HD + (LO_LAGS + 64) * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    mma_tlo: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LO_LAGS, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t64, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)

    pid_m = gl.program_id(0)
    kvh = gl.program_id(1)
    m0 = pid_m * BM
    h0 = kvh * HP
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LO_LAGS, DR], gl.NVMMASharedLayout(32, 16))
    pw_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))

    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    m_loc = ra & (BM - 1)
    offs_m = m0 + m_loc
    head_m = h0 + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    if MASK_SPLIT:
        lo_row = ds_m
        if IS_SLIDING:
            lo_row = gl.maximum(lo_row, offs_m - (WINDOW - 1))
        lo_row = gl.where(mask_m, lo_row, N + 1)
        hi_row = gl.where(mask_m, offs_m, -1)
        max_lo = gl.max(lo_row, 0)
        full_last = m0 + 1 - BN
    else:
        lim_m = offs_m - ds_m
        if IS_SLIDING:
            lim_m = gl.minimum(lim_m, WINDOW - 1)
        lim_m = gl.where(mask_m, lim_m, -1)
    col_idx = gl.arange(0, BN, layout=col_s)

    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    if lo < hi:
        qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
        qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
        qm = m0 + (qa & (BM - 1))
        qh = h0 + qa // BM
        cp.async_copy_global_to_shared(
            q_smem, Q + qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :], mask=(qm < N)[:, None]
        )
        cp.commit_group()

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), k_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo - LO_LAGS, 0], bars_kp.index(0), pw_lo_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo, 0], bars_kp.index(0), pw_hi_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem.index(0))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), k_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + lo + BN - LO_LAGS, 0], bars_kp.index(1), pw_lo_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo + BN, 0], bars_kp.index(1), pw_hi_smem.index(1), pred=has_1)

        ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
        rm = m0 + (ta & (BM - 1))
        r = gl.load(
            R + rm[:, None].to(gl.int64) * srn + (h0 + ta // BM)[:, None] * srh +
            gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :],
            mask=(rm < N)[:, None], other=0.0,
        )
        rlo = gl.convert_layout(r, gl.DotOperandLayout(0, mma_tlo, 2), assert_trivial=True)

        cp.wait_group(0)
        gl.thread_barrier()
        fence_async_shared()
        mbarrier.wait(bars_kp.index(0), phase=0)

        if ALL_BAND:
            thi0_tok = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
            tlo0_tok = warpgroup_mma(rlo, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False, is_async=True)
            qk0_tok = warpgroup_mma(q_smem, k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            thi0 = warpgroup_mma_wait(num_outstanding=2, deps=(thi0_tok,))
            tlo0 = warpgroup_mma_wait(num_outstanding=1, deps=(tlo0_tok,))
            bias0 = _qshfl_bias(thi0, tlo0, m_loc, col_idx, RM, BM, LO_LAGS, mma_s)
            qk0_raw = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale + bias0
        else:
            qk0_tok = warpgroup_mma(q_smem, k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            qk0_raw = warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale
            if lo + BN > m0 - REL + 1:
                thi0 = warpgroup_mma(r, pw_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False)
                tlo0 = warpgroup_mma(rlo, pw_lo_smem.index(0).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False)
                qk0_raw = qk0_raw + _qshfl_bias(thi0, tlo0, m_loc, col_idx, RM, BM, LO_LAGS, mma_s)

        if MASK_SPLIT:
            if (lo >= max_lo) & (lo <= full_last):
                qk = qk0_raw
            else:
                offs_n0 = lo + col_idx
                valid0 = (offs_n0[None, :] >= lo_row[:, None]) & (offs_n0[None, :] <= hi_row[:, None])
                qk = gl.where(valid0, qk0_raw, -float("inf"))
        else:
            offs_n0 = lo + col_idx
            dist0 = offs_m[:, None] - offs_n0[None, :]
            valid0 = (offs_n0 < hi)[None, :] & (dist0 >= 0) & (dist0 <= lim_m[:, None])
            qk = gl.where(valid0, qk0_raw, -float("inf"))

        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        gl.thread_barrier()

        if ALL_BAND and PIPE_PV:
            if has_1:
                n1_0 = lo + BN
                n2_0 = lo + 2 * BN
                has_2_0 = n2_0 < hi

                mbarrier.expect(bars_v.index(1), V_BYTES)
                tma.async_copy_global_to_shared(desc_v, [n1_0, kv_col], bars_v.index(1), v_smem.index(1))

                mbarrier.expect(bars_kp.index(0), KP_BYTES, pred=has_2_0)
                tma.async_copy_global_to_shared(desc_k, [n2_0, kv_col], bars_kp.index(0), k_smem.index(0), pred=has_2_0)
                tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + n2_0 - LO_LAGS, 0], bars_kp.index(0), pw_lo_smem.index(0), pred=has_2_0)
                tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + n2_0, 0], bars_kp.index(0), pw_hi_smem.index(0), pred=has_2_0)

                mbarrier.wait(bars_kp.index(1), phase=0)
                thi1_tok = warpgroup_mma(r, pw_hi_smem.index(1).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                tlo1_tok = warpgroup_mma(rlo, pw_lo_smem.index(1).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False, is_async=True)
                qk1_tok = warpgroup_mma(q_smem, k_smem.index(1).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

                p = gl.exp(qk - m_ij[:, None])
                l_i = l_i * alpha + gl.sum(p, 1)
                p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                m_i = m_ij

                mbarrier.wait(bars_v.index(0), phase=0)
                pv_tok = warpgroup_mma(p_bf16, v_smem.index(0), acc, is_async=True)

                thi1 = warpgroup_mma_wait(num_outstanding=3, deps=(thi1_tok,))
                tlo1 = warpgroup_mma_wait(num_outstanding=2, deps=(tlo1_tok,))
                bias1 = _qshfl_bias(thi1, tlo1, m_loc, col_idx, RM, BM, LO_LAGS, mma_s)
                qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,)) * sm_scale + bias1
                if MASK_SPLIT:
                    if (n1_0 >= max_lo) & (n1_0 <= full_last):
                        qk = qk1
                    else:
                        offs_n1 = n1_0 + col_idx
                        valid1 = (offs_n1[None, :] >= lo_row[:, None]) & (offs_n1[None, :] <= hi_row[:, None])
                        qk = gl.where(valid1, qk1, -float("inf"))
                else:
                    offs_n1 = n1_0 + col_idx
                    dist1 = offs_m[:, None] - offs_n1[None, :]
                    valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
                    qk = gl.where(valid1, qk1, -float("inf"))
                m_ij = gl.maximum(m_i, gl.max(qk, 1))
                alpha = gl.exp(m_i - m_ij)

                for n0 in range(lo + BN, hi - BN, BN):
                    s = (n0 - lo) // BN
                    n1 = n0 + BN
                    n2 = n0 + 2 * BN
                    s_cur = s & 1
                    s_nxt = 1 - s_cur
                    v_phase_s = (s >> 1) & 1
                    kp_phase_1 = ((s + 1) >> 1) & 1
                    has_2 = n2 < hi

                    mbarrier.wait(bars_kp.index(s_nxt), phase=kp_phase_1)
                    thi1_tok = warpgroup_mma(r, pw_hi_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                    tlo1_tok = warpgroup_mma(rlo, pw_lo_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False, is_async=True)
                    qk1_tok = warpgroup_mma(q_smem, k_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

                    p = gl.exp(qk - m_ij[:, None])
                    l_i = l_i * alpha + gl.sum(p, 1)
                    p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                    m_i = m_ij

                    acc = warpgroup_mma_wait(num_outstanding=3, deps=(pv_tok,))
                    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]

                    mbarrier.wait(bars_v.index(s_cur), phase=v_phase_s)
                    pv_tok = warpgroup_mma(p_bf16, v_smem.index(s_cur), acc, is_async=True)

                    gl.thread_barrier()
                    mbarrier.expect(bars_v.index(s_nxt), V_BYTES)
                    tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(s_nxt), v_smem.index(s_nxt))

                    mbarrier.expect(bars_kp.index(s_cur), KP_BYTES, pred=has_2)
                    tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(s_cur), k_smem.index(s_cur), pred=has_2)
                    tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + n2 - LO_LAGS, 0], bars_kp.index(s_cur), pw_lo_smem.index(s_cur), pred=has_2)
                    tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + n2, 0], bars_kp.index(s_cur), pw_hi_smem.index(s_cur), pred=has_2)

                    thi1 = warpgroup_mma_wait(num_outstanding=3, deps=(thi1_tok,))
                    tlo1 = warpgroup_mma_wait(num_outstanding=2, deps=(tlo1_tok,))
                    bias1 = _qshfl_bias(thi1, tlo1, m_loc, col_idx, RM, BM, LO_LAGS, mma_s)
                    qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,)) * sm_scale + bias1
                    if MASK_SPLIT:
                        if (n1 >= max_lo) & (n1 <= full_last):
                            qk = qk1
                        else:
                            offs_n1 = n1 + col_idx
                            valid1 = (offs_n1[None, :] >= lo_row[:, None]) & (offs_n1[None, :] <= hi_row[:, None])
                            qk = gl.where(valid1, qk1, -float("inf"))
                    else:
                        offs_n1 = n1 + col_idx
                        dist1 = offs_m[:, None] - offs_n1[None, :]
                        valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
                        qk = gl.where(valid1, qk1, -float("inf"))
                    m_ij = gl.maximum(m_i, gl.max(qk, 1))
                    alpha = gl.exp(m_i - m_ij)

                s_last = (hi - 1 - lo) // BN
                vb_last = s_last & 1
                v_phase_last = (s_last >> 1) & 1

                p = gl.exp(qk - m_ij[:, None])
                l_i = l_i * alpha + gl.sum(p, 1)
                p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                m_i = m_ij

                acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
                acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]

                mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
                pv_last = warpgroup_mma(p_bf16, v_smem.index(vb_last), acc, is_async=True)
                acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
                gl.thread_barrier()
            else:
                p = gl.exp(qk - m_ij[:, None])
                l_i = l_i * alpha + gl.sum(p, 1)
                p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                m_i = m_ij
                mbarrier.wait(bars_v.index(0), phase=0)
                pv_last = warpgroup_mma(p_bf16, v_smem.index(0), acc, is_async=True)
                acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
                gl.thread_barrier()
        else:
            for n0 in range(lo, hi - BN, BN):
                s = (n0 - lo) // BN
                n1 = n0 + BN
                n2 = n0 + 2 * BN
                s_cur = s & 1
                s_nxt = 1 - s_cur
                v_phase_s = (s >> 1) & 1
                kp_phase_1 = ((s + 1) >> 1) & 1
                has_2 = n2 < hi

                mbarrier.expect(bars_v.index(s_nxt), V_BYTES)
                tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(s_nxt), v_smem.index(s_nxt))

                mbarrier.expect(bars_kp.index(s_cur), KP_BYTES, pred=has_2)
                tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(s_cur), k_smem.index(s_cur), pred=has_2)
                tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m0 + n2 - LO_LAGS, 0], bars_kp.index(s_cur), pw_lo_smem.index(s_cur), pred=has_2)
                tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + n2, 0], bars_kp.index(s_cur), pw_hi_smem.index(s_cur), pred=has_2)

                mbarrier.wait(bars_kp.index(s_nxt), phase=kp_phase_1)
                if ALL_BAND:
                    thi1_tok = warpgroup_mma(r, pw_hi_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
                    tlo1_tok = warpgroup_mma(rlo, pw_lo_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False, is_async=True)
                    qk1_tok = warpgroup_mma(q_smem, k_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                else:
                    qk1_tok = warpgroup_mma(q_smem, k_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

                p = gl.exp(qk - m_ij[:, None])
                l_i = l_i * alpha + gl.sum(p, 1)
                acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
                p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
                m_i = m_ij

                mbarrier.wait(bars_v.index(s_cur), phase=v_phase_s)
                pv_tok = warpgroup_mma(p_bf16, v_smem.index(s_cur), acc, is_async=True)

                if ALL_BAND:
                    thi1 = warpgroup_mma_wait(num_outstanding=3, deps=(thi1_tok,))
                    tlo1 = warpgroup_mma_wait(num_outstanding=2, deps=(tlo1_tok,))
                    bias1 = _qshfl_bias(thi1, tlo1, m_loc, col_idx, RM, BM, LO_LAGS, mma_s)
                    qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,)) * sm_scale + bias1
                else:
                    qk1 = warpgroup_mma_wait(num_outstanding=1, deps=(qk1_tok,)) * sm_scale
                    if n1 + BN > m0 - REL + 1:
                        thi1 = warpgroup_mma(r, pw_hi_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False)
                        tlo1 = warpgroup_mma(rlo, pw_lo_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, LO_LAGS], gl.float32, mma_tlo), use_acc=False)
                        qk1 = qk1 + _qshfl_bias(thi1, tlo1, m_loc, col_idx, RM, BM, LO_LAGS, mma_s)

                if MASK_SPLIT:
                    if (n1 >= max_lo) & (n1 <= full_last):
                        qk = qk1
                    else:
                        offs_n1 = n1 + col_idx
                        valid1 = (offs_n1[None, :] >= lo_row[:, None]) & (offs_n1[None, :] <= hi_row[:, None])
                        qk = gl.where(valid1, qk1, -float("inf"))
                else:
                    offs_n1 = n1 + col_idx
                    dist1 = offs_m[:, None] - offs_n1[None, :]
                    valid1 = (offs_n1 < hi)[None, :] & (dist1 >= 0) & (dist1 <= lim_m[:, None])
                    qk = gl.where(valid1, qk1, -float("inf"))

                m_ij = gl.maximum(m_i, gl.max(qk, 1))
                alpha = gl.exp(m_i - m_ij)

                acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_tok,))
                gl.thread_barrier()

            s_last = (hi - 1 - lo) // BN
            vb_last = s_last & 1
            v_phase_last = (s_last >> 1) & 1

            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            p_bf16 = gl.convert_layout(p.to(gl.bfloat16), a_o)
            m_i = m_ij

            mbarrier.wait(bars_v.index(vb_last), phase=v_phase_last)
            pv_last = warpgroup_mma(p_bf16, v_smem.index(vb_last), acc, is_async=True)
            acc = warpgroup_mma_wait(num_outstanding=0, deps=(pv_last,))
            gl.thread_barrier()

    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    inv_l = 1.0 / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))
    out = acc * inv_l[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + (oa & (BM - 1))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(
        OUT + om[:, None].to(gl.int64) * sqn + (h0 + oa // BM)[:, None] * sqh + od[None, :],
        out.to(gl.bfloat16), mask=(om < N)[:, None],
    )
    if WRITE_LSE:
        gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


def launch_tma_ss_qshfl_gqa_w4(
    q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    mask_split: bool = False, pipe_pv: bool = False, need_lse: bool = True,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    NW, BN = 4, 64
    BM = (16 * NW) // HP
    lo_lags = 32 if BM == 32 else 16
    desc_k, desc_v, desc_pb_lo, desc_pb_hi = _tma_descs_split(k, v, P, BN, rel_ext, lo_lags)
    out = torch.empty_like(q)
    lse = torch.empty((N, H) if need_lse else (1,), dtype=torch.float32, device=q.device)
    _fwd_sr19_tma_ss_qshfl_gqa_w4[(triton.cdiv(N, BM), KV)](
        q, desc_k, desc_v, r, desc_pb_lo, desc_pb_hi, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        HP=HP, NW=NW, LO_LAGS=lo_lags, MASK_SPLIT=mask_split, PIPE_PV=pipe_pv, WRITE_LSE=need_lse,
        num_warps=NW,
    )
    return out, lse


def launch_fwd_sr19_tma_ss_qshfl_gqa_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                        block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_ss_qshfl_gqa_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_qshfl_gqa_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                      mask_split=False, pipe_pv=False, need_lse=need_lse)


def launch_fwd_sr19_tma_ss_qshfl_msplit_gqa_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                               block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_ss_qshfl_msplit_gqa_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_qshfl_gqa_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                      mask_split=True, pipe_pv=False, need_lse=need_lse)


def launch_fwd_sr19_tma_ss_qshfl_pcont_gqa_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                              block_bounds_fn, need_lse: bool = True):
    hp = _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (2, 4, 8), "launch_fwd_sr19_tma_ss_qshfl_pcont_gqa_w4")
    bm = 64 // hp
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, bm, 64)
    return launch_tma_ss_qshfl_gqa_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                      mask_split=True, pipe_pv=True, need_lse=need_lse)


# ---------------------------------------------------------------------------
# Wave-8: 2-CTA/SM (`NW=4`, `109.03 KiB <= 113.50 KiB`, `0` loop spills)
# 2-Pass Intra-CTA Query M-Tile Sharing (`BM=16 x 2 = 32` rows x `HP=4` heads)
# Cuts `K + V` L2->SMEM TMA traffic by `-50%` and CTA count by `-50%` while
# keeping 2 CTAs/SM occupancy and overlapping `Q@K^T` WGMMA with quad-shuffle bias.
# ---------------------------------------------------------------------------

@gluon.jit
def _qshfl_c8_one(b_a, b_b, b_c, m_lt8_8, keep8, L8: gl.constexpr):
    a = gl.convert_layout(b_a, L8, assert_trivial=True)
    b = gl.convert_layout(b_b, L8, assert_trivial=True)
    c = gl.convert_layout(b_c, L8, assert_trivial=True)
    mx = gl.where(keep8, gl.where(m_lt8_8, a, b), gl.where(m_lt8_8, b, c))
    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 %tw, %qb, %qid, %ln, %sh0, %sh1, %se, %so;
            .reg .b32 %a0, %a1, %a2, %a3;
            .reg .pred %po;
            mov.u32 %tw, %laneid;
            and.b32 %qb, %tw, 28;
            bfe.u32 %qid, %tw, 2, 3;
            and.b32 %ln, %tw, 3;
            and.b32 %sh0, %qid, 1;
            setp.ne.u32 %po, %sh0, 0;
            add.u32 %sh1, %qid, 1;
            shr.u32 %sh1, %sh1, 1;
            shr.u32 %sh0, %qid, 1;
            sub.u32 %se, %ln, %sh1;
            and.b32 %se, %se, 3;
            or.b32 %se, %qb, %se;
            sub.u32 %so, %ln, %sh0;
            and.b32 %so, %so, 3;
            or.b32 %so, %qb, %so;
            selp.b32 %a0, $5, $4, %po;
            selp.b32 %a1, $4, $5, %po;
            selp.b32 %a2, $7, $6, %po;
            selp.b32 %a3, $6, $7, %po;
            shfl.sync.idx.b32 $0, %a0, %se, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 $1, %a1, %so, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 $2, %a2, %se, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 $3, %a3, %so, 0x1f, 0xffffffff;
        }
        """,
        constraints="=r,=r,=r,=r,r,r,r,r",
        args=[mx],
        dtype=gl.float32,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _qshfl_bias_bm16_lowreg(thi_in, tlo, RM: gl.constexpr, mma_s: gl.constexpr):
    thi = gl.convert_layout(thi_in, mma_s, assert_trivial=True)
    h0, h1, h2, h3, h4, h5, h6, h7 = _qshfl_split_64_to_8s(thi, RM)
    l0, l1 = tlo.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    L8: gl.constexpr = h0.type.layout
    r8 = gl.arange(0, RM, layout=gl.SliceLayout(1, L8))
    c8 = gl.arange(0, 8, layout=gl.SliceLayout(0, L8))
    m_lt8_8 = ((r8 & 15) < 8)[:, None]
    keep8 = (c8[None, :] + (r8 & 7)[:, None]) < 8
    o0 = _qshfl_c8_one(h0, l1, l0, m_lt8_8, keep8, L8)
    o1 = _qshfl_c8_one(h1, h0, l1, m_lt8_8, keep8, L8)
    o2 = _qshfl_c8_one(h2, h1, h0, m_lt8_8, keep8, L8)
    o3 = _qshfl_c8_one(h3, h2, h1, m_lt8_8, keep8, L8)
    o4 = _qshfl_c8_one(h4, h3, h2, m_lt8_8, keep8, L8)
    o5 = _qshfl_c8_one(h5, h4, h3, m_lt8_8, keep8, L8)
    o6 = _qshfl_c8_one(h6, h5, h4, m_lt8_8, keep8, L8)
    o7 = _qshfl_c8_one(h7, h6, h5, m_lt8_8, keep8, L8)
    return _qshfl_join_8s_to_64(o0, o1, o2, o3, o4, o5, o6, o7, RM, mma_s)


@gluon.jit
def _fwd_sr19_qshfl_2pass_gqa4_w4(
    Q, desc_k, desc_v, R, desc_pb_lo, desc_pb_hi, SINK, DS, KVLO, OUT, LSE,
    sqn, sqh, srn, srh, ssn, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr,
    BN: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
    MODE: gl.constexpr = 2,
    WRITE_LSE: gl.constexpr = True,
):
    RM: gl.constexpr = HP * BM
    gl.static_assert(RM == 16 * NW and NW == 4 and BM == 16 and BN == 64)
    KP_BYTES: gl.constexpr = (BN * HD + (2 * 64 + 16) * DR) * 2
    V_BYTES: gl.constexpr = BN * HD * 2

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    mma_t16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 16, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)

    pid_m2 = gl.program_id(0)
    kvh = gl.program_id(1)
    p0_idx = 2 * pid_m2
    p1_idx = p0_idx + 1
    m0 = p0_idx * BM
    m1 = m0 + BM
    h0 = kvh * HP
    kv_col = kvh * HD

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, DR], gl.NVMMASharedLayout(32, 16))
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw0_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))
    pw1_hi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 64, DR], gl.NVMMASharedLayout(32, 16))
    pw1_lo_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 16, DR], gl.NVMMASharedLayout(32, 16))

    bars_kp = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_kp.index(0), count=1)
    mbarrier.init(bars_kp.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    m_loc = ra % BM
    head_m = h0 + ra // BM

    offs_m0 = m0 + m_loc
    offs_m1 = m1 + m_loc
    mask_m0 = offs_m0 < N
    mask_m1 = offs_m1 < N

    ds_m0 = gl.load(DS + offs_m0, mask=mask_m0, other=N)
    ds_m1 = gl.load(DS + offs_m1, mask=mask_m1, other=N)
    if IS_SLIDING:
        ds_m0 = gl.maximum(ds_m0, offs_m0 - (WINDOW - 1))
        ds_m1 = gl.maximum(ds_m1, offs_m1 - (WINDOW - 1))
    lo_m0 = gl.where(mask_m0, ds_m0, N)
    lo_m1 = gl.where(mask_m1, ds_m1, N)
    hi_m0 = gl.where(mask_m0, offs_m0, -1)
    hi_m1 = gl.where(mask_m1, offs_m1, -1)

    m0_i = gl.load(SINK + offs_m0.to(gl.int64) * ssn + head_m, mask=mask_m0, other=0.0).to(gl.float32)
    m1_i = gl.load(SINK + offs_m1.to(gl.int64) * ssn + head_m, mask=mask_m1, other=0.0).to(gl.float32)
    l0_i = gl.full([RM], 1.0, gl.float32, row_s)
    l1_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc0 = gl.zeros([RM, HD], gl.float32, mma_o)
    acc1 = gl.zeros([RM, HD], gl.float32, mma_o)

    n_blocks = gl.cdiv(N, BM)
    lo0 = gl.load(KVLO + p0_idx)
    lo1 = gl.load(KVLO + p1_idx, mask=(p1_idx < n_blocks), other=N)
    lo = gl.minimum(lo0, lo1)
    hi = gl.minimum(N, m1 + BM)

    if lo < hi:
        qa = gl.arange(0, RM, layout=gl.SliceLayout(1, ql))
        qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ql))
        qm_loc = qa % BM
        qh = h0 + qa // BM
        cp.async_copy_global_to_shared(
            q_smem.index(0),
            Q + (m0 + qm_loc)[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :],
            mask=((m0 + qm_loc) < N)[:, None],
        )
        cp.async_copy_global_to_shared(
            q_smem.index(1),
            Q + (m1 + qm_loc)[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :],
            mask=((m1 + qm_loc) < N)[:, None],
        )

        rla = gl.arange(0, RM, layout=gl.SliceLayout(1, rl))
        rld = gl.arange(0, DR, layout=gl.SliceLayout(0, rl))
        rm_loc = rla % BM
        rh = h0 + rla // BM
        cp.async_copy_global_to_shared(
            r_smem.index(0),
            R + (m0 + rm_loc)[:, None].to(gl.int64) * srn + rh[:, None] * srh + rld[None, :],
            mask=((m0 + rm_loc) < N)[:, None],
        )
        cp.async_copy_global_to_shared(
            r_smem.index(1),
            R + (m1 + rm_loc)[:, None].to(gl.int64) * srn + rh[:, None] * srh + rld[None, :],
            mask=((m1 + rm_loc) < N)[:, None],
        )
        cp.commit_group()

        mbarrier.expect(bars_kp.index(0), KP_BYTES)
        tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_kp.index(0), k_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo, 0], bars_kp.index(0), pw0_hi_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m1 + lo, 0], bars_kp.index(0), pw1_hi_smem.index(0))
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m1 + lo - 16, 0], bars_kp.index(0), pw1_lo_smem.index(0))

        mbarrier.expect(bars_v.index(0), V_BYTES)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem.index(0))

        has_1 = (lo + BN) < hi
        mbarrier.expect(bars_kp.index(1), KP_BYTES, pred=has_1)
        tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_kp.index(1), k_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + lo + BN, 0], bars_kp.index(1), pw0_hi_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m1 + lo + BN, 0], bars_kp.index(1), pw1_hi_smem.index(1), pred=has_1)
        tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m1 + lo + BN - 16, 0], bars_kp.index(1), pw1_lo_smem.index(1), pred=has_1)

        cp.wait_group(0)
        gl.thread_barrier()
        fence_async_shared()

        # Prologue: Pass 0 on Tile 0 -> p0_bf16 ready (16 regs)
        mbarrier.wait(bars_kp.index(0), phase=0)
        thi0 = warpgroup_mma(r_smem.index(0), pw0_hi_smem.index(0).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False)
        tlo0 = warpgroup_mma(r_smem.index(0), pw1_hi_smem.index(0).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False)
        qk0_tok = warpgroup_mma(q_smem.index(0), k_smem.index(0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
        bias0 = _qshfl_bias_bm16_lowreg(thi0, tlo0, RM, mma_s)
        offs_n0 = lo + gl.arange(0, BN, layout=col_s)
        valid0_0 = (offs_n0[None, :] >= lo_m0[:, None]) & (offs_n0[None, :] <= hi_m0[:, None])
        qk0 = gl.where(valid0_0, warpgroup_mma_wait(num_outstanding=0, deps=(qk0_tok,)) * sm_scale + bias0, -float("inf"))
        m0_ij = gl.maximum(m0_i, gl.max(qk0, 1))
        alpha0 = gl.exp(m0_i - m0_ij)
        p0 = gl.exp(qk0 - m0_ij[:, None])
        l0_i = l0_i * alpha0 + gl.sum(p0, 1)
        acc0 = acc0 * gl.convert_layout(alpha0, gl.SliceLayout(1, mma_o))[:, None]
        p0_bf16 = gl.convert_layout(p0.to(gl.bfloat16), a_o)
        m0_i = m0_ij

        for n0 in range(lo, hi - BN, BN):
            s = (n0 - lo) // BN
            n1 = n0 + BN
            n2 = n0 + 2 * BN
            s_cur = s & 1
            s_nxt = 1 - s_cur
            v_phase_s = (s >> 1) & 1
            kp_phase_1 = ((s + 1) >> 1) & 1
            has_2 = n2 < hi

            mbarrier.expect(bars_v.index(s_nxt), V_BYTES)
            tma.async_copy_global_to_shared(desc_v, [n1, kv_col], bars_v.index(s_nxt), v_smem.index(s_nxt))

            # Half A: Pass 0 P@V[s] + Pass 1 bias/QK[s]
            mbarrier.wait(bars_v.index(s_cur), phase=v_phase_s)
            pv0_tok = warpgroup_mma(p0_bf16, v_smem.index(s_cur), acc0, is_async=True)
            thi1_tok = warpgroup_mma(r_smem.index(1), pw1_hi_smem.index(s_cur).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
            tlo1_tok = warpgroup_mma(r_smem.index(1), pw1_lo_smem.index(s_cur).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False, is_async=True)
            acc0 = warpgroup_mma_wait(num_outstanding=2, deps=(pv0_tok,))
            thi1 = warpgroup_mma_wait(num_outstanding=1, deps=(thi1_tok,))
            tlo1 = warpgroup_mma_wait(num_outstanding=0, deps=(tlo1_tok,))

            if MODE == 2:
                qk1_tok = warpgroup_mma(q_smem.index(1), k_smem.index(s_cur).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                bias1 = _qshfl_bias_bm16_lowreg(thi1, tlo1, RM, mma_s)
            else:
                bias1 = _qshfl_bias_bm16_lowreg(thi1, tlo1, RM, mma_s)
                qk1_tok = warpgroup_mma(q_smem.index(1), k_smem.index(s_cur).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            offs_ns = n0 + gl.arange(0, BN, layout=col_s)
            valid1_s = (offs_ns[None, :] >= lo_m1[:, None]) & (offs_ns[None, :] <= hi_m1[:, None])
            qk1 = gl.where(valid1_s, warpgroup_mma_wait(num_outstanding=0, deps=(qk1_tok,)) * sm_scale + bias1, -float("inf"))

            gl.thread_barrier()
            mbarrier.expect(bars_kp.index(s_cur), KP_BYTES, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_kp.index(s_cur), k_smem.index(s_cur), pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m0 + n2, 0], bars_kp.index(s_cur), pw0_hi_smem.index(s_cur), pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_hi, [REL - 1 - m1 + n2, 0], bars_kp.index(s_cur), pw1_hi_smem.index(s_cur), pred=has_2)
            tma.async_copy_global_to_shared(desc_pb_lo, [REL - 1 - m1 + n2 - 16, 0], bars_kp.index(s_cur), pw1_lo_smem.index(s_cur), pred=has_2)

            mbarrier.wait(bars_kp.index(s_nxt), phase=kp_phase_1)

            m1_ij = gl.maximum(m1_i, gl.max(qk1, 1))
            alpha1 = gl.exp(m1_i - m1_ij)
            p1 = gl.exp(qk1 - m1_ij[:, None])
            l1_i = l1_i * alpha1 + gl.sum(p1, 1)
            acc1 = acc1 * gl.convert_layout(alpha1, gl.SliceLayout(1, mma_o))[:, None]
            p1_bf16 = gl.convert_layout(p1.to(gl.bfloat16), a_o)
            m1_i = m1_ij

            # Half B: Pass 1 P@V[s] + Pass 0 bias/QK[s+1]
            pv1_tok = warpgroup_mma(p1_bf16, v_smem.index(s_cur), acc1, is_async=True)
            thi0_ntok = warpgroup_mma(r_smem.index(0), pw0_hi_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
            tlo0_ntok = warpgroup_mma(r_smem.index(0), pw1_hi_smem.index(s_nxt).slice(0, 16, dim=0).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False, is_async=True)
            acc1 = warpgroup_mma_wait(num_outstanding=2, deps=(pv1_tok,))
            thi0_n = warpgroup_mma_wait(num_outstanding=1, deps=(thi0_ntok,))
            tlo0_n = warpgroup_mma_wait(num_outstanding=0, deps=(tlo0_ntok,))

            if MODE == 2:
                qk0_ntok = warpgroup_mma(q_smem.index(0), k_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                bias0_n = _qshfl_bias_bm16_lowreg(thi0_n, tlo0_n, RM, mma_s)
            else:
                bias0_n = _qshfl_bias_bm16_lowreg(thi0_n, tlo0_n, RM, mma_s)
                qk0_ntok = warpgroup_mma(q_smem.index(0), k_smem.index(s_nxt).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            offs_n1 = n1 + gl.arange(0, BN, layout=col_s)
            valid0_1 = (offs_n1[None, :] >= lo_m0[:, None]) & (offs_n1[None, :] <= hi_m0[:, None])
            qk0 = gl.where(valid0_1, warpgroup_mma_wait(num_outstanding=0, deps=(qk0_ntok,)) * sm_scale + bias0_n, -float("inf"))

            m0_ij = gl.maximum(m0_i, gl.max(qk0, 1))
            alpha0 = gl.exp(m0_i - m0_ij)
            p0 = gl.exp(qk0 - m0_ij[:, None])
            l0_i = l0_i * alpha0 + gl.sum(p0, 1)
            acc0 = acc0 * gl.convert_layout(alpha0, gl.SliceLayout(1, mma_o))[:, None]
            p0_bf16 = gl.convert_layout(p0.to(gl.bfloat16), a_o)
            m0_i = m0_ij
            gl.thread_barrier()

        # Epilogue drain on last tile s_last
        s_last = (hi - 1 - lo) // BN
        b_last = s_last & 1
        v_phase_last = (s_last >> 1) & 1
        n_last = lo + s_last * BN

        mbarrier.wait(bars_v.index(b_last), phase=v_phase_last)
        pv0_ltok = warpgroup_mma(p0_bf16, v_smem.index(b_last), acc0, is_async=True)
        thi1_ltok = warpgroup_mma(r_smem.index(1), pw1_hi_smem.index(b_last).permute([1, 0]), gl.zeros([RM, 64], gl.float32, mma_t64), use_acc=False, is_async=True)
        tlo1_ltok = warpgroup_mma(r_smem.index(1), pw1_lo_smem.index(b_last).permute([1, 0]), gl.zeros([RM, 16], gl.float32, mma_t16), use_acc=False, is_async=True)
        acc0 = warpgroup_mma_wait(num_outstanding=2, deps=(pv0_ltok,))
        thi1_l = warpgroup_mma_wait(num_outstanding=1, deps=(thi1_ltok,))
        tlo1_l = warpgroup_mma_wait(num_outstanding=0, deps=(tlo1_ltok,))

        qk1_ltok = warpgroup_mma(q_smem.index(1), k_smem.index(b_last).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
        bias1_l = _qshfl_bias_bm16_lowreg(thi1_l, tlo1_l, RM, mma_s)
        offs_nl = n_last + gl.arange(0, BN, layout=col_s)
        valid1_l = (offs_nl[None, :] >= lo_m1[:, None]) & (offs_nl[None, :] <= hi_m1[:, None])
        qk1_l = gl.where(valid1_l, warpgroup_mma_wait(num_outstanding=0, deps=(qk1_ltok,)) * sm_scale + bias1_l, -float("inf"))

        m1_ij = gl.maximum(m1_i, gl.max(qk1_l, 1))
        alpha1 = gl.exp(m1_i - m1_ij)
        p1 = gl.exp(qk1_l - m1_ij[:, None])
        l1_i = l1_i * alpha1 + gl.sum(p1, 1)
        acc1 = acc1 * gl.convert_layout(alpha1, gl.SliceLayout(1, mma_o))[:, None]
        p1_bf16 = gl.convert_layout(p1.to(gl.bfloat16), a_o)
        m1_i = m1_ij
        pv1_ltok = warpgroup_mma(p1_bf16, v_smem.index(b_last), acc1, is_async=True)
        acc1 = warpgroup_mma_wait(num_outstanding=0, deps=(pv1_ltok,))
        gl.thread_barrier()

    mbarrier.invalidate(bars_kp.index(0))
    mbarrier.invalidate(bars_kp.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))

    ep_m0 = gl.inline_asm_elementwise(
        asm="mov.b32 $0, $1;",
        constraints="=r,r",
        args=[gl.full([1], m0, gl.int32, gl.BlockedLayout([1], [32], [NW], [0]))],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    ).sum(0)
    ep_m1 = ep_m0 + BM

    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om_loc = oa % BM
    oh = h0 + oa // BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))

    inv_l0 = 1.0 / gl.convert_layout(l0_i, gl.SliceLayout(1, mma_o))
    out0 = acc0 * inv_l0[:, None]
    gl.store(
        OUT + (ep_m0 + om_loc)[:, None].to(gl.int64) * sqn + oh[:, None] * sqh + od[None, :],
        out0.to(gl.bfloat16),
        mask=((ep_m0 + om_loc) < N)[:, None],
    )

    inv_l1 = 1.0 / gl.convert_layout(l1_i, gl.SliceLayout(1, mma_o))
    out1 = acc1 * inv_l1[:, None]
    gl.store(
        OUT + (ep_m1 + om_loc)[:, None].to(gl.int64) * sqn + oh[:, None] * sqh + od[None, :],
        out1.to(gl.bfloat16),
        mask=((ep_m1 + om_loc) < N)[:, None],
    )

    if WRITE_LSE:
        era = gl.arange(0, RM, layout=row_s)
        em_loc = era % BM
        eh = h0 + era // BM
        gl.store(LSE + (ep_m0 + em_loc).to(gl.int64) * ssn + eh, m0_i + gl.log(l0_i), mask=((ep_m0 + em_loc) < N))
        gl.store(LSE + (ep_m1 + em_loc).to(gl.int64) * ssn + eh, m1_i + gl.log(l1_i), mask=((ep_m1 + em_loc) < N))


def launch_qshfl_2pass_gqa4_w4(
    q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
    mode: int = 2, need_lse: bool = True,
):
    N, H, HD = q.shape
    if N == 0:
        return torch.empty_like(q), torch.empty((0, H) if need_lse else (1,), dtype=torch.float32, device=q.device)
    KV, DR = k.shape[1], r.shape[-1]
    HP = H // KV
    NW, BM, BN = 4, 16, 64
    desc_k, desc_v, desc_pb_lo, desc_pb_hi = _tma_descs_split(k, v, P, BN, rel_ext, 16)
    out = torch.empty_like(q)
    lse = torch.empty((N, H) if need_lse else (1,), dtype=torch.float32, device=q.device)
    n_blocks = triton.cdiv(N, BM)
    n_cta_m = triton.cdiv(n_blocks, 2)
    _fwd_sr19_qshfl_2pass_gqa4_w4[(n_cta_m, KV)](
        q, desc_k, desc_v, r, desc_pb_lo, desc_pb_hi, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=HP, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        HP=HP, NW=NW, MODE=mode, WRITE_LSE=need_lse,
        num_warps=NW,
    )
    return out, lse


def launch_fwd_sr19_qshfl_2pass_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                        block_bounds_fn, need_lse: bool = True):
    _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (4,), "launch_fwd_sr19_qshfl_2pass_gqa4_w4")
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 16, 64)
    return launch_qshfl_2pass_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                      mode=0, need_lse=need_lse)


def launch_fwd_sr19_qshfl_2pass_ov_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
                                           block_bounds_fn, need_lse: bool = True):
    _check_sr19_fwd(q, k, r, rel_ext, is_sliding, window, (4,), "launch_fwd_sr19_qshfl_2pass_ov_gqa4_w4")
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 16, 64)
    return launch_qshfl_2pass_gqa4_w4(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext,
                                      mode=2, need_lse=need_lse)


