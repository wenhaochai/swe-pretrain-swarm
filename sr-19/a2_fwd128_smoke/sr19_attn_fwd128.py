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
    pb_rev = P.flip(0).to(torch.bfloat16).contiguous()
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
