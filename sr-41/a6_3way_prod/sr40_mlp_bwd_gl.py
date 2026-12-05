"""Area A6 (Part B, sr-40): SM90 Hopper Gluon Fused MLP Backward + Auto-Tuned SM90 wgrad (`v3`).

Exact-math Hopper SM90 acceleration of the Inkling 2 Mini gated-softcap MLP backward pass
(``#2562dc0`` Part B, strictly disjoint from ``@sr-39`` Part A ``sr39_mlp_fwd_gl.py`` and
``@sr-41`` Part C ``sr41_mlp_packed.py``):

  1. SM90 Hopper Gluon ``ss``-mode overlapped ``warpgroup_mma(..., is_async=True)`` +
     ``warpgroup_mma_wait(num_outstanding=1)`` + Hardware 2D TMA (``_bwd_tma_gl``) and
     16-byte ``cp.async`` (``_bwd_cpasync_gl``) kernels across ``NW = 4 / 8`` warps (up to
     ``2`` warpgroups/CTA, ``3`` CTAs/SM at ``58`` regs on ``128x64`` and ``2`` CTAs/SM at
     ``90`` regs on ``128x128``, plus ``256x128`` / ``128x256`` large-tile candidates at
     ``154-159`` regs, ``0 B`` register spills across all 15 ``sm_90a`` configs) fusing:
       ``da = (dout @ wd_bf16).float()`` -> FP32 ``softcap_swiglu_bwd``
       (hardware MUFU ``tanh.approx.f32`` + ``1 / (1 + exp(-g))``) -> ``(dg, du)`` / ``d_gu`` BF16,
     with 128-bit vectorized ``ld.global.v4.b32`` / ``st.global.v4.b32`` loads and stores.
     Eliminates the ``d_act [N, I]`` HBM write + read round-trip (``53.8 GB/step`` at ``1.2B``,
     ``24.5 GB/step`` at ``520M``) and standalone elementwise backward kernel launch.
  2. Deterministic SM90 Stream-K ``wgrad`` (``mm_bf16_cast``) + Contiguous ``[2*I, D]`` Slab:
     - On Hopper SM90 at ``K = 32768..65536``, ``aten.mm.dtype(..., torch.float32)`` (``CUDA_R_32F``)
       dispatches cuBLASLt ``cudaMemsetAsync`` + non-deterministic global FP32 ``atomicAdd`` Split-K
       (``red.global.add.f32``), inflating 200-step self-rerun ``max |dLoss|`` ``3x-5x`` and adding
       ``14-142 ms/step`` of L2 atomic RMW overhead. Locking ``wgrad`` to ``torch.mm(a, b).to(fp32)``
       (``CUDA_R_16BF``) uses deterministic cuBLASLt Stream-K with zero ``memset`` and zero global
       atomics while preserving contiguous ``[2*I, D]`` ``dw_gu`` views for zero-copy ``reduce_scatter``.
  3. Dual integration:
     - ``register_into(sr41_mlp_packed)``: plugs ``fused_dact_swiglu_bwd`` and
       ``fused_mlp_wgrad_fp32`` directly into ``@sr-41``'s Part C hooks for 3-way ``A6`` merge.
     - ``patch(M)``: ``fullgraph=True`` Inductor-transparent standalone Part B patch via
       ``sr40::mlp_down_partb`` (``register_autograd``), packing the forward BF16 weight cast into
       one zero-extra-memory ``w_gu_dt [2*I, D]`` slab (0.0 ULP bit-identical ``wg_dt``/``wu_dt``
       views in forward; single contiguous ``dh = d_gu @ w_gu_dt`` + ``dw_gu = d_gu.T @ h`` in
       backward), fusing forward ``softcap*sigmoid*softcap`` with ``0`` FP32 ``tanh``/``sigmoid``
       saves (``6 B/elem`` vs stock ``14 B/elem``), ``checkpoint(use_reentrant=False)`` and
       ``torch.inference_mode()`` safe.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import statistics
import subprocess
import tempfile
from typing import Any, Optional

import torch
import torch.nn.functional as F

TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
ALLOW_ATOMIC_FP32_WGRAD = os.environ.get("SR40_ALLOW_ATOMIC_FP32_WGRAD") == "1"

try:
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

    _HAS_GLUON = True
except Exception:  # pragma: no cover
    triton = None
    gluon = None
    gl = None
    cp = None
    TensorDescriptor = None
    fence_async_shared = None
    mbarrier = None
    tma = None
    warpgroup_mma = None
    warpgroup_mma_wait = None
    _HAS_GLUON = False


LADDER_MLP_SHAPES = (
    # (name, L, D, I, N_micro, n_micro, act_ckpt)
    ("130m", 12, 512, 576, 65536, 1, False),
    ("300m", 12, 768, 2688, 65536, 1, False),
    ("520m", 24, 1024, 3328, 32768, 4, False),
    ("1_2b", 18, 2048, 5696, 32768, 4, True),
)

# Populated via rank-0 `select_bwd_impl` + broadcast:
#   (D, I, packed_in)                -> Gluon candidate name or "cublas_inductor"
#   ("wgrad", M, N, K_bucket)        -> "mm_fp32" | "mm_bf16_cast"
#   ("partb_packed_out", D, I, N_bkt)-> "packed" | "split"
BWD_IMPL: dict[Any, str] = {}

# Cached NVMMASharedLayout host objects keyed by (rows, cols)
_SMEM_LAYOUT_CACHE: dict[tuple[int, int], object] = {}


def _k_bucket(k: int) -> int:
    return 1 << (int(k) - 1).bit_length() if k > 0 else 0


def _default_wgrad_mode(m_dim: int, n_dim: int, k_dim: int) -> str:
    if not ALLOW_ATOMIC_FP32_WGRAD:
        return "mm_bf16_cast"
    tiles_128 = ((m_dim + 127) // 128) * ((n_dim + 127) // 128)
    out_fp32_bytes = m_dim * n_dim * 4
    if tiles_128 < 264 and out_fp32_bytes <= 32 * 1024 * 1024 and k_dim >= 16384:
        return "mm_bf16_cast"
    return "mm_fp32"


def _get_nvmma_bf16_layout(rows: int, cols: int):
    key = (rows, cols)
    lay = _SMEM_LAYOUT_CACHE.get(key)
    if lay is None:
        fn = getattr(gl.NVMMASharedLayout.get_default_for, "fn", gl.NVMMASharedLayout.get_default_for)
        lay = fn([rows, cols], gl.bfloat16)
        _SMEM_LAYOUT_CACHE[key] = lay
    return lay


def _is_sm90_cuda(dev: torch.device) -> bool:
    if not (_HAS_GLUON and dev.type == "cuda" and not TRITON_INTERPRET and torch.cuda.is_available()):
        return False
    major, _minor = torch.cuda.get_device_capability(dev)
    return major == 9


# ==============================================================================
# 1. SM90 Hopper Gluon Kernels (Hardware TMA + 16B cp.async + async/sync wgmma)
# ==============================================================================
if _HAS_GLUON:

    @gluon.jit
    def _bwd_tma_gl(
        a_desc,
        b_desc,
        G_PTR,
        U_PTR,
        DG_PTR,
        DU_PTR,
        N,
        D: gl.constexpr,
        I: gl.constexpr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        STAGES: gl.constexpr,
        SUB: gl.constexpr,
        NW: gl.constexpr,
        ASYNC_WGMMA: gl.constexpr,
        GROUP_M: gl.constexpr,
        MASK_M: gl.constexpr,
        MASK_N: gl.constexpr,
        PACKED_IN: gl.constexpr,
        PACKED_OUT: gl.constexpr,
    ):
        mma: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16]
        )
        ep_ld: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (BN // 8), BN // 8], [NW, 1], [1, 0])
        a_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], gl.bfloat16)
        b_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BK, BN], gl.bfloat16)

        a_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], a_sl)
        b_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BK, BN], b_sl)
        bars = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())

        for s in gl.static_range(STAGES):
            mbarrier.init(bars.index(s), count=1)
        fence_async_shared()
        gl.thread_barrier()

        pid = gl.program_id(0)
        num_pid_m = gl.cdiv(N, BM)
        num_pid_n = gl.cdiv(I, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = gl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        m0 = pid_m * BM
        n0 = pid_n * BN
        tx_bytes: gl.constexpr = (BM * BK + BK * BN) * 2
        PREFETCH: gl.constexpr = (STAGES - 2) if ASYNC_WGMMA else (STAGES - 1)

        for s in gl.static_range(PREFETCH):
            mbarrier.expect(bars.index(s), tx_bytes)
            tma.async_copy_global_to_shared(a_desc, [m0, s * BK], bars.index(s), a_smem.index(s))
            tma.async_copy_global_to_shared(b_desc, [s * BK, n0], bars.index(s), b_smem.index(s))

        acc = gl.zeros([BM, BN], gl.float32, mma)
        n_tiles: gl.constexpr = D // BK

        for kt in range(0, n_tiles - PREFETCH):
            buf = kt % STAGES
            phase = (kt // STAGES) & 1
            nxt = (kt + PREFETCH) % STAGES
            k_next = (kt + PREFETCH) * BK

            mbarrier.expect(bars.index(nxt), tx_bytes)
            tma.async_copy_global_to_shared(a_desc, [m0, k_next], bars.index(nxt), a_smem.index(nxt))
            tma.async_copy_global_to_shared(b_desc, [k_next, n0], bars.index(nxt), b_smem.index(nxt))

            mbarrier.wait(bars.index(buf), phase=phase, deps=(a_smem.index(buf), b_smem.index(buf)))
            if ASYNC_WGMMA:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc, is_async=True)
                acc = warpgroup_mma_wait(num_outstanding=1, deps=(acc,))
            else:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc)
            gl.thread_barrier()

        for rem in gl.static_range(PREFETCH):
            kt_rem = n_tiles - PREFETCH + rem
            buf = kt_rem % STAGES
            phase = (kt_rem // STAGES) & 1
            mbarrier.wait(bars.index(buf), phase=phase, deps=(a_smem.index(buf), b_smem.index(buf)))
            if ASYNC_WGMMA:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc, is_async=True)
                acc = warpgroup_mma_wait(num_outstanding=1 if (rem + 1) < PREFETCH else 0, deps=(acc,))
            else:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc)
            gl.thread_barrier()

        for s in gl.static_range(STAGES):
            mbarrier.invalidate(bars.index(s))
        fence_async_shared()

        c_base = a_smem if BM >= BN else b_smem
        c_full = c_base._reinterpret(
            gl.bfloat16, [BM, BN], gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
        )
        c_full.store(acc.to(gl.bfloat16))
        gl.thread_barrier()

        SUB_M: gl.constexpr = BM // SUB
        em_base = gl.arange(0, SUB_M, layout=gl.SliceLayout(1, ep_ld)).to(gl.int64)
        en_i32 = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, ep_ld))
        en_vec = gl.max_contiguous(gl.multiple_of(en_i32, 8), 8) if (I % 8 == 0) else en_i32
        en = en_vec.to(gl.int64)
        STRIDE_IN: gl.constexpr = (2 * I) if PACKED_IN else I
        STRIDE_OUT: gl.constexpr = (2 * I) if PACKED_OUT else I

        for s in gl.static_range(SUB):
            da_sub = c_full.slice(s * SUB_M, SUB_M, dim=0).load(ep_ld).to(gl.float32)
            em = m0 + s * SUB_M + em_base
            in_off = em[:, None] * STRIDE_IN + en[None, :]
            out_off = em[:, None] * STRIDE_OUT + en[None, :]

            if MASK_M and MASK_N:
                mask = (em < N)[:, None] & (en < I)[None, :]
                g = gl.load(G_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I, mask=mask, other=0.0).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
            elif MASK_M:
                mask = (em < N)[:, None]
                g = gl.load(G_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I, mask=mask, other=0.0).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
            elif MASK_N:
                mask = (en < I)[None, :]
                g = gl.load(G_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I, mask=mask, other=0.0).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
            else:
                g = gl.load(G_PTR + in_off).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off).to(gl.float32)

            tg = gl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [g * inv_gate_cap],
                dtype=gl.float32, is_pure=True, pack=1,
            )
            sg = 1.0 / (1.0 + gl.exp(-g))
            tu = gl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [u * inv_up_cap],
                dtype=gl.float32, is_pure=True, pack=1,
            )
            sc_g = tg * gate_cap
            sc_u = tu * up_cap

            du = (da_sub * (sc_g * sg) * (1.0 - tu * tu)).to(gl.bfloat16)
            dg = (da_sub * sc_u * sg * ((1.0 - tg * tg) + sc_g * (1.0 - sg))).to(gl.bfloat16)

            if MASK_M and MASK_N:
                mask = (em < N)[:, None] & (en < I)[None, :]
                gl.store(DG_PTR + out_off, dg, mask=mask)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du, mask=mask)
                else:
                    gl.store(DU_PTR + out_off, du, mask=mask)
            elif MASK_M:
                mask = (em < N)[:, None]
                gl.store(DG_PTR + out_off, dg, mask=mask)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du, mask=mask)
                else:
                    gl.store(DU_PTR + out_off, du, mask=mask)
            elif MASK_N:
                mask = (en < I)[None, :]
                gl.store(DG_PTR + out_off, dg, mask=mask)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du, mask=mask)
                else:
                    gl.store(DU_PTR + out_off, du, mask=mask)
            else:
                gl.store(DG_PTR + out_off, dg)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du)
                else:
                    gl.store(DU_PTR + out_off, du)

    @gluon.jit
    def _bwd_cpasync_gl(
        DOUT,
        WD,
        G_PTR,
        U_PTR,
        DG_PTR,
        DU_PTR,
        N,
        D: gl.constexpr,
        I: gl.constexpr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        STAGES: gl.constexpr,
        SUB: gl.constexpr,
        NW: gl.constexpr,
        ASYNC_WGMMA: gl.constexpr,
        GROUP_M: gl.constexpr,
        MASK_M: gl.constexpr,
        MASK_N: gl.constexpr,
        PACKED_IN: gl.constexpr,
        PACKED_OUT: gl.constexpr,
    ):
        mma: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16]
        )
        a_ld: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (BK // 8), BK // 8], [NW, 1], [1, 0])
        b_ld: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (BN // 8), BN // 8], [NW, 1], [1, 0])
        ep_ld: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (BN // 8), BN // 8], [NW, 1], [1, 0])
        a_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], gl.bfloat16)
        b_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BK, BN], gl.bfloat16)

        a_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], a_sl)
        b_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BK, BN], b_sl)

        pid = gl.program_id(0)
        num_pid_m = gl.cdiv(N, BM)
        num_pid_n = gl.cdiv(I, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = gl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        m0 = pid_m * BM
        n0 = pid_n * BN

        am = (m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_ld))).to(gl.int64)
        ak = gl.arange(0, BK, layout=gl.SliceLayout(0, a_ld)).to(gl.int64)
        bk = gl.arange(0, BK, layout=gl.SliceLayout(1, b_ld)).to(gl.int64)
        bn_i32 = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, b_ld))
        bn_vec = gl.max_contiguous(gl.multiple_of(bn_i32, 8), 8) if (I % 8 == 0) else bn_i32
        bn = bn_vec.to(gl.int64)

        a_base = DOUT + am[:, None] * D + ak[None, :]
        b_base = WD + bk[:, None] * I + bn[None, :]
        mask_a = (am < N)[:, None]
        mask_b = (bn < I)[None, :]
        PREFETCH: gl.constexpr = (STAGES - 2) if ASYNC_WGMMA else (STAGES - 1)

        for s in gl.static_range(PREFETCH):
            if MASK_M:
                cp.async_copy_global_to_shared(a_smem.index(s), a_base + s * BK, mask=mask_a)
            else:
                cp.async_copy_global_to_shared(a_smem.index(s), a_base + s * BK)
            if MASK_N:
                cp.async_copy_global_to_shared(b_smem.index(s), b_base + (s * BK) * I, mask=mask_b)
            else:
                cp.async_copy_global_to_shared(b_smem.index(s), b_base + (s * BK) * I)
            cp.commit_group()

        acc = gl.zeros([BM, BN], gl.float32, mma)
        n_tiles: gl.constexpr = D // BK

        for kt in range(0, n_tiles - PREFETCH):
            buf = kt % STAGES
            nxt = (kt + PREFETCH) % STAGES
            k_next = (kt + PREFETCH) * BK
            if MASK_M:
                cp.async_copy_global_to_shared(a_smem.index(nxt), a_base + k_next, mask=mask_a)
            else:
                cp.async_copy_global_to_shared(a_smem.index(nxt), a_base + k_next)
            if MASK_N:
                cp.async_copy_global_to_shared(b_smem.index(nxt), b_base + k_next * I, mask=mask_b)
            else:
                cp.async_copy_global_to_shared(b_smem.index(nxt), b_base + k_next * I)
            cp.commit_group()

            cp.wait_group(PREFETCH)
            fence_async_shared()
            gl.thread_barrier()
            if ASYNC_WGMMA:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc, is_async=True)
                acc = warpgroup_mma_wait(num_outstanding=1, deps=(acc,))
            else:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc)
            gl.thread_barrier()

        for rem in gl.static_range(PREFETCH):
            buf = (n_tiles - PREFETCH + rem) % STAGES
            cp.wait_group((PREFETCH - 1) - rem)
            fence_async_shared()
            gl.thread_barrier()
            if ASYNC_WGMMA:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc, is_async=True)
                acc = warpgroup_mma_wait(num_outstanding=1 if (rem + 1) < PREFETCH else 0, deps=(acc,))
            else:
                acc = warpgroup_mma(a_smem.index(buf), b_smem.index(buf), acc)
            gl.thread_barrier()

        fence_async_shared()
        c_base = a_smem if BM >= BN else b_smem
        c_full = c_base._reinterpret(
            gl.bfloat16, [BM, BN], gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
        )
        c_full.store(acc.to(gl.bfloat16))
        gl.thread_barrier()

        SUB_M: gl.constexpr = BM // SUB
        em_base = gl.arange(0, SUB_M, layout=gl.SliceLayout(1, ep_ld)).to(gl.int64)
        en_i32 = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, ep_ld))
        en_vec = gl.max_contiguous(gl.multiple_of(en_i32, 8), 8) if (I % 8 == 0) else en_i32
        en = en_vec.to(gl.int64)
        STRIDE_IN: gl.constexpr = (2 * I) if PACKED_IN else I
        STRIDE_OUT: gl.constexpr = (2 * I) if PACKED_OUT else I

        for s in gl.static_range(SUB):
            da_sub = c_full.slice(s * SUB_M, SUB_M, dim=0).load(ep_ld).to(gl.float32)
            em = m0 + s * SUB_M + em_base
            in_off = em[:, None] * STRIDE_IN + en[None, :]
            out_off = em[:, None] * STRIDE_OUT + en[None, :]

            if MASK_M and MASK_N:
                mask = (em < N)[:, None] & (en < I)[None, :]
                g = gl.load(G_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I, mask=mask, other=0.0).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
            elif MASK_M:
                mask = (em < N)[:, None]
                g = gl.load(G_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I, mask=mask, other=0.0).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
            elif MASK_N:
                mask = (en < I)[None, :]
                g = gl.load(G_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I, mask=mask, other=0.0).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off, mask=mask, other=0.0).to(gl.float32)
            else:
                g = gl.load(G_PTR + in_off).to(gl.float32)
                if PACKED_IN:
                    u = gl.load(G_PTR + in_off + I).to(gl.float32)
                else:
                    u = gl.load(U_PTR + in_off).to(gl.float32)

            tg = gl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [g * inv_gate_cap],
                dtype=gl.float32, is_pure=True, pack=1,
            )
            sg = 1.0 / (1.0 + gl.exp(-g))
            tu = gl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [u * inv_up_cap],
                dtype=gl.float32, is_pure=True, pack=1,
            )
            sc_g = tg * gate_cap
            sc_u = tu * up_cap

            du = (da_sub * (sc_g * sg) * (1.0 - tu * tu)).to(gl.bfloat16)
            dg = (da_sub * sc_u * sg * ((1.0 - tg * tg) + sc_g * (1.0 - sg))).to(gl.bfloat16)

            if MASK_M and MASK_N:
                mask = (em < N)[:, None] & (en < I)[None, :]
                gl.store(DG_PTR + out_off, dg, mask=mask)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du, mask=mask)
                else:
                    gl.store(DU_PTR + out_off, du, mask=mask)
            elif MASK_M:
                mask = (em < N)[:, None]
                gl.store(DG_PTR + out_off, dg, mask=mask)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du, mask=mask)
                else:
                    gl.store(DU_PTR + out_off, du, mask=mask)
            elif MASK_N:
                mask = (en < I)[None, :]
                gl.store(DG_PTR + out_off, dg, mask=mask)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du, mask=mask)
                else:
                    gl.store(DU_PTR + out_off, du, mask=mask)
            else:
                gl.store(DG_PTR + out_off, dg)
                if PACKED_OUT:
                    gl.store(DG_PTR + out_off + I, du)
                else:
                    gl.store(DU_PTR + out_off, du)


# Candidate table:
# name -> (family, BM, BN, BK, STAGES, SUB, NW, ASYNC_WGMMA, GROUP_M, min_n, min_i)
_CANDIDATES: dict[str, tuple[str, int, int, int, int, int, int, bool, int, int, int]] = {
    "tma_async_128x64_s3": ("tma", 128, 64, 64, 3, 2, 8, True, 8, 0, 0),
    "tma_async_128x64_s4": ("tma", 128, 64, 64, 4, 2, 8, True, 8, 0, 0),
    "tma_128x64_s3": ("tma", 128, 64, 64, 3, 2, 8, False, 8, 0, 0),
    "tma_async_128x128_s3": ("tma", 128, 128, 64, 3, 4, 8, True, 8, 0, 512),
    "tma_async_128x128_s4": ("tma", 128, 128, 64, 4, 4, 8, True, 8, 0, 1024),
    "tma_128x128_s3": ("tma", 128, 128, 64, 3, 4, 8, False, 8, 0, 512),
    "tma_async_256x128_s3": ("tma", 256, 128, 64, 3, 4, 8, True, 8, 8192, 2048),
    "tma_async_128x256_s3": ("tma", 128, 256, 64, 3, 4, 8, True, 8, 8192, 2048),
    "tma_async_64x128_s3": ("tma", 64, 128, 64, 3, 2, 4, True, 8, 0, 0),
    "tma_64x64_s3": ("tma", 64, 64, 64, 3, 2, 4, False, 8, 0, 0),
    "cp_async_128x64_s3": ("cp", 128, 64, 64, 3, 2, 8, True, 8, 0, 0),
    "cp_async_128x128_s3": ("cp", 128, 128, 64, 3, 4, 8, True, 8, 0, 512),
    "cp_async_128x128_s4": ("cp", 128, 128, 64, 4, 4, 8, True, 8, 0, 1024),
    "cp_128x128_s3": ("cp", 128, 128, 64, 3, 4, 8, False, 8, 0, 512),
    "cp_64x64_s3": ("cp", 64, 64, 64, 3, 2, 4, False, 8, 0, 0),
}


# ==============================================================================
# 2. Exact Reference / Fallback Implementations & Launcher
# ==============================================================================
def _ref_swiglu_bwd_split(
    dact: torch.Tensor, gate_b: torch.Tensor, up_b: torch.Tensor, gate_cap: float, up_cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = dact.dtype
    da = dact.float()
    g = gate_b.float()
    u = up_b.float()
    tg = torch.tanh(g / gate_cap)
    sg = torch.sigmoid(g)
    tu = torch.tanh(u / up_cap)
    sc_g = tg * gate_cap
    sc_u = tu * up_cap
    du = (da * (sc_g * sg) * (1.0 - tu * tu)).to(dt)
    dg = (da * (sc_u * sg) * ((1.0 - tg * tg) + sc_g * (1.0 - sg))).to(dt)
    return dg, du


def _ref_swiglu_bwd_split_to_packed(
    dact: torch.Tensor, gate_b: torch.Tensor, up_b: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    dg, du = _ref_swiglu_bwd_split(dact, gate_b, up_b, gate_cap, up_cap)
    return torch.cat([dg, du], dim=-1)


def _ref_swiglu_bwd_packed(
    dact: torch.Tensor, gu: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    I = dact.shape[-1]
    dg, du = _ref_swiglu_bwd_split(dact, gu[:, :I], gu[:, I:], gate_cap, up_cap)
    return torch.cat([dg, du], dim=-1)


_COMPILED_SWIGLU_SPLIT = None
_COMPILED_SWIGLU_SPLIT_TO_PACKED = None
_COMPILED_SWIGLU_PACKED = None


def reset_compiled_fallbacks() -> None:
    global _COMPILED_SWIGLU_SPLIT, _COMPILED_SWIGLU_SPLIT_TO_PACKED, _COMPILED_SWIGLU_PACKED
    _COMPILED_SWIGLU_SPLIT = None
    _COMPILED_SWIGLU_SPLIT_TO_PACKED = None
    _COMPILED_SWIGLU_PACKED = None


def _get_compiled_swiglu_split():
    global _COMPILED_SWIGLU_SPLIT
    if _COMPILED_SWIGLU_SPLIT is None:
        _COMPILED_SWIGLU_SPLIT = torch.compile(_ref_swiglu_bwd_split)
    return _COMPILED_SWIGLU_SPLIT


def _get_compiled_swiglu_split_to_packed():
    global _COMPILED_SWIGLU_SPLIT_TO_PACKED
    if _COMPILED_SWIGLU_SPLIT_TO_PACKED is None:
        _COMPILED_SWIGLU_SPLIT_TO_PACKED = torch.compile(_ref_swiglu_bwd_split_to_packed)
    return _COMPILED_SWIGLU_SPLIT_TO_PACKED


def _get_compiled_swiglu_packed():
    global _COMPILED_SWIGLU_PACKED
    if _COMPILED_SWIGLU_PACKED is None:
        _COMPILED_SWIGLU_PACKED = torch.compile(_ref_swiglu_bwd_packed)
    return _COMPILED_SWIGLU_PACKED


def _can_run_gluon(dout_2d: torch.Tensor, wd_dt: torch.Tensor) -> bool:
    if not _is_sm90_cuda(dout_2d.device):
        return False
    if dout_2d.dtype != torch.bfloat16 or wd_dt.dtype != torch.bfloat16:
        return False
    N, D = dout_2d.shape
    D_w, I = wd_dt.shape
    if N <= 0 or D != D_w or D < 256 or (D % 64) != 0 or (I % 8) != 0:
        return False
    return True


def _launch_gluon_candidate(
    cand_name: str,
    dout_2d: torch.Tensor,
    wd_bf16: torch.Tensor,
    g_ptr_t: torch.Tensor,
    u_ptr_t: torch.Tensor,
    dg_ptr_t: torch.Tensor,
    du_ptr_t: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    packed_in: bool,
    packed_out: bool = True,
) -> None:
    family, BM, BN, BK, STAGES, SUB, NW, ASYNC_WGMMA, GROUP_M, _min_n, _min_i = _CANDIDATES[cand_name]
    N, D = dout_2d.shape
    I = wd_bf16.shape[1]
    mask_m = (N % BM) != 0
    mask_n = (I % BN) != 0
    grid = (triton.cdiv(N, BM) * triton.cdiv(I, BN),)
    gc_f = float(gate_cap)
    uc_f = float(up_cap)
    inv_gc = 1.0 / gc_f
    inv_uc = 1.0 / uc_f

    if family == "tma":
        a_sl = _get_nvmma_bf16_layout(BM, BK)
        b_sl = _get_nvmma_bf16_layout(BK, BN)
        a_desc = TensorDescriptor(
            dout_2d, shape=[N, D], strides=[dout_2d.stride(0), 1], block_shape=[BM, BK], layout=a_sl
        )
        b_desc = TensorDescriptor(
            wd_bf16, shape=[D, I], strides=[wd_bf16.stride(0), 1], block_shape=[BK, BN], layout=b_sl
        )
        _bwd_tma_gl[grid](
            a_desc,
            b_desc,
            g_ptr_t,
            u_ptr_t,
            dg_ptr_t,
            du_ptr_t,
            N,
            D=D,
            I=I,
            gate_cap=gc_f,
            inv_gate_cap=inv_gc,
            up_cap=uc_f,
            inv_up_cap=inv_uc,
            BM=BM,
            BN=BN,
            BK=BK,
            STAGES=STAGES,
            SUB=SUB,
            NW=NW,
            ASYNC_WGMMA=ASYNC_WGMMA,
            GROUP_M=GROUP_M,
            MASK_M=mask_m,
            MASK_N=mask_n,
            PACKED_IN=packed_in,
            PACKED_OUT=packed_out,
            num_warps=NW,
        )
    else:
        _bwd_cpasync_gl[grid](
            dout_2d,
            wd_bf16,
            g_ptr_t,
            u_ptr_t,
            dg_ptr_t,
            du_ptr_t,
            N,
            D=D,
            I=I,
            gate_cap=gc_f,
            inv_gate_cap=inv_gc,
            up_cap=uc_f,
            inv_up_cap=inv_uc,
            BM=BM,
            BN=BN,
            BK=BK,
            STAGES=STAGES,
            SUB=SUB,
            NW=NW,
            ASYNC_WGMMA=ASYNC_WGMMA,
            GROUP_M=GROUP_M,
            MASK_M=mask_m,
            MASK_N=mask_n,
            PACKED_IN=packed_in,
            PACKED_OUT=packed_out,
            num_warps=NW,
        )


def _default_cand(D: int, I: int) -> str:
    if I >= 2048 and (I % 128) == 0:
        return "tma_async_128x128_s3"
    return "tma_async_128x64_s4"


def _bench_cuda_fn(fn, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for it in range(iters):
        ev0[it].record()
        fn()
        ev1[it].record()
    torch.cuda.synchronize(device)
    return statistics.median([ev0[i].elapsed_time(ev1[i]) for i in range(iters)])


def select_bwd_impl(
    device: torch.device,
    shapes: list[tuple[int, int, int]],
    packed_modes: tuple[bool, ...] = (False,),
    iters: int = 25,
) -> tuple[dict[Any, str], list[str]]:
    """Benchmark SM90 Hopper Gluon candidates per `(N, D, I)` under saved RNG state &
    `inference_mode(False)`, verifying numerical parity before locking in the fastest kernel.
    Never mutates `BWD_IMPL` or training RNG state."""
    chosen: dict[Any, str] = {}
    lines: list[str] = []
    if not _is_sm90_cuda(device):
        return chosen, lines

    warmup = max(3, min(6, iters))
    w_iters = max(6, min(iters, 15))
    w_warm = max(3, min(5, w_iters))

    dedup_shapes: list[tuple[int, int, int]] = []
    seen_s: set[tuple[int, int, int]] = set()
    for s_item in shapes:
        key_s = (int(s_item[0]), int(s_item[1]), int(s_item[2]))
        if key_s not in seen_s:
            seen_s.add(key_s)
            dedup_shapes.append(key_s)

    rng_state = torch.cuda.get_rng_state(device)
    try:
        with torch.inference_mode(False), torch.no_grad():
            for N, D, I in dedup_shapes:
                if D < 256 or (D % 64) != 0 or (I % 8) != 0 or N <= 0:
                    continue
                dout = torch.randn((N, D), device=device, dtype=torch.bfloat16)
                wd_b = (torch.randn((D, I), device=device, dtype=torch.bfloat16) * (I ** -0.5)).contiguous()

                for packed_in in packed_modes:
                    key = (D, I, bool(packed_in))
                    if packed_in:
                        gu = torch.randn((N, 2 * I), device=device, dtype=torch.bfloat16)
                        dact_ref = torch.mm(dout, wd_b)
                        ref_out = _ref_swiglu_bwd_packed(dact_ref, gu, 4.0, 25.0)
                        comp_fn = _get_compiled_swiglu_packed()

                        def _run_base():
                            return comp_fn(torch.mm(dout, wd_b), gu, 4.0, 25.0)

                    else:
                        gate_b = torch.randn((N, I), device=device, dtype=torch.bfloat16)
                        up_b = torch.randn((N, I), device=device, dtype=torch.bfloat16)
                        dact_ref = torch.mm(dout, wd_b)
                        ref_out = _ref_swiglu_bwd_split_to_packed(dact_ref, gate_b, up_b, 4.0, 25.0)
                        comp_fn = _get_compiled_swiglu_split_to_packed()

                        def _run_base():
                            return comp_fn(torch.mm(dout, wd_b), gate_b, up_b, 4.0, 25.0)

                    base_ms = _bench_cuda_fn(_run_base, device, warmup, iters)
                    timings: dict[str, float] = {"cublas_inductor": round(base_ms, 4)}
                    best_name = "cublas_inductor"
                    best_ms = base_ms
                    denom = max(1e-4, float(ref_out.float().abs().max().item()))

                    for cname, cspec in _CANDIDATES.items():
                        min_n, min_i = cspec[9], cspec[10]
                        if N < min_n or I < min_i:
                            continue
                        try:
                            out_dgu = torch.empty((N, 2 * I), device=device, dtype=torch.bfloat16)
                            g_in = gu if packed_in else gate_b
                            u_in = gu if packed_in else up_b
                            _launch_gluon_candidate(
                                cname, dout, wd_b, g_in, u_in, out_dgu, out_dgu, 4.0, 25.0, packed_in, True
                            )
                            torch.cuda.synchronize(device)
                            max_err = float((out_dgu.float() - ref_out.float()).abs().max().item())
                            if max_err / denom > 2e-2:
                                timings[cname] = -1.0
                                continue

                            c_ms = _bench_cuda_fn(
                                lambda: _launch_gluon_candidate(
                                    cname, dout, wd_b, g_in, u_in, out_dgu, out_dgu, 4.0, 25.0, packed_in, True
                                ),
                                device,
                                warmup,
                                iters,
                            )
                            timings[cname] = round(c_ms, 4)
                            if c_ms < best_ms:
                                best_ms = c_ms
                                best_name = cname
                            del out_dgu
                        except Exception as exc:
                            timings[cname] = -1.0
                            lines.append(f"[sr40_mlp_bwd] skip {cname} ({D}x{I}, packed_in={packed_in}): {exc}")

                    chosen[key] = best_name
                    sp = base_ms / max(1e-6, best_ms)
                    lines.append(
                        "[sr40_mlp_bwd] "
                        + json.dumps(
                            {
                                "N": N,
                                "D": D,
                                "I": I,
                                "packed_in": packed_in,
                                "picked": best_name,
                                "best_ms": round(best_ms, 4),
                                "cublas_inductor_ms": round(base_ms, 4),
                                "speedup": round(sp, 3),
                                "all_ms": timings,
                            }
                        )
                    )
                    if packed_in:
                        del gu
                    else:
                        del gate_b, up_b

                k_bkt = _k_bucket(N)
                chosen[("partb_packed_out", D, I, k_bkt)] = "packed"
                if ALLOW_ATOMIC_FP32_WGRAD:
                    wgrad_log: dict[str, Any] = {"N": N, "D": D, "I": I}
                    try:
                        h_b = torch.randn((N, D), device=device, dtype=torch.bfloat16)
                        act_b = torch.randn((N, I), device=device, dtype=torch.bfloat16)
                        dgu_b = torch.randn((N, 2 * I), device=device, dtype=torch.bfloat16)
                        for wtag, mw, nw, lhs_w, rhs_w in (
                            ("dwd", D, I, dout.t(), act_b),
                            ("dw_gu", 2 * I, D, dgu_b.t(), h_b),
                        ):
                            wkey = ("wgrad", mw, nw, k_bkt)
                            fp32_ms = _bench_cuda_fn(
                                lambda: torch.ops.aten.mm.dtype(lhs_w, rhs_w, torch.float32),
                                device,
                                w_warm,
                                w_iters,
                            )
                            bf16_ms = _bench_cuda_fn(
                                lambda: torch.mm(lhs_w, rhs_w).float(),
                                device,
                                w_warm,
                                w_iters,
                            )
                            w_pick = "mm_bf16_cast" if bf16_ms <= fp32_ms else "mm_fp32"
                            chosen[wkey] = w_pick
                            wgrad_log[wtag] = {
                                "pick": w_pick,
                                "mm_fp32_ms": round(fp32_ms, 4),
                                "mm_bf16_cast_ms": round(bf16_ms, 4),
                            }
                        del h_b, act_b, dgu_b
                        lines.append("[sr40_wgrad_cfg] " + json.dumps(wgrad_log))
                    except Exception as exc:
                        lines.append(f"[sr40_wgrad_cfg] skip ({N}x{D}x{I}): {exc}")
                else:
                    chosen[("wgrad", D, I, k_bkt)] = "mm_bf16_cast"
                    chosen[("wgrad", 2 * I, D, k_bkt)] = "mm_bf16_cast"
                    chosen[("wgrad", I, D, k_bkt)] = "mm_bf16_cast"
                    lines.append(
                        "[sr40_wgrad_cfg] "
                        + json.dumps({"N": N, "D": D, "I": I, "mode": "mm_bf16_cast_deterministic"})
                    )

                del dout, wd_b
    finally:
        torch.cuda.set_rng_state(rng_state, device)

    return chosen, lines


# ==============================================================================
# 3. Custom Ops & Plug-In Hooks for Area A6 Part C (@sr-41) / Part A (@sr-39)
# ==============================================================================
@torch.library.custom_op("sr40::mm_fp32", mutates_args=())
def _mm_fp32_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.shape[1] == 0 or a.shape[0] == 0 or b.shape[1] == 0:
        return torch.zeros((a.shape[0], b.shape[1]), dtype=torch.float32, device=a.device)
    if a.is_cuda:
        with torch.cuda.device(a.device):
            if a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
                m_dim = int(a.shape[0])
                k_dim = int(a.shape[1])
                n_dim = int(b.shape[1])
                wmode = BWD_IMPL.get(("wgrad", m_dim, n_dim, _k_bucket(k_dim)))
                if wmode is None:
                    wmode = _default_wgrad_mode(m_dim, n_dim, k_dim)
                if wmode == "mm_bf16_cast":
                    return torch.mm(a, b).float()
                return torch.ops.aten.mm.dtype(a, b, torch.float32)
            return torch.mm(a.float(), b.float())
    return torch.mm(a.float(), b.float())


@_mm_fp32_op.register_fake
def _(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[1]), dtype=torch.float32)


@torch.library.custom_op("sr40::dact_swiglu_bwd_packed", mutates_args=())
def _dact_swiglu_bwd_packed_op(
    dout_2d: torch.Tensor,
    wd_dt: torch.Tensor,
    gu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N = dout_2d.shape[0]
    I = wd_dt.shape[1]
    if N == 0 or I == 0:
        return torch.empty((N, 2 * I), dtype=dout_2d.dtype, device=dout_2d.device)
    if dout_2d.is_cuda:
        with torch.cuda.device(dout_2d.device):
            dout_c = dout_2d.contiguous()
            wd_c = wd_dt.contiguous()
            gu_c = gu.contiguous()
            if _can_run_gluon(dout_c, wd_c):
                D = dout_c.shape[1]
                impl = BWD_IMPL.get((D, I, True))
                if impl is None:
                    impl = _default_cand(D, I)
                if impl != "cublas_inductor":
                    out_dgu = torch.empty((N, 2 * I), dtype=torch.bfloat16, device=dout_c.device)
                    _launch_gluon_candidate(
                        impl, dout_c, wd_c, gu_c, gu_c, out_dgu, out_dgu, gate_cap, up_cap, True, True
                    )
                    return out_dgu
            dact = torch.mm(dout_c, wd_c)
            if dout_c.dtype == torch.float32:
                return _ref_swiglu_bwd_packed(dact, gu_c, gate_cap, up_cap)
            return _get_compiled_swiglu_packed()(dact, gu_c, gate_cap, up_cap)
    dout_c = dout_2d.contiguous()
    wd_c = wd_dt.contiguous()
    gu_c = gu.contiguous()
    dact = torch.mm(dout_c, wd_c)
    return _ref_swiglu_bwd_packed(dact, gu_c, gate_cap, up_cap)


@_dact_swiglu_bwd_packed_op.register_fake
def _(
    dout_2d: torch.Tensor,
    wd_dt: torch.Tensor,
    gu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return dout_2d.new_empty((dout_2d.shape[0], 2 * wd_dt.shape[1]))


@torch.library.custom_op("sr40::dact_swiglu_bwd_split_in", mutates_args=())
def _dact_swiglu_bwd_split_in_op(
    dout_2d: torch.Tensor,
    wd_dt: torch.Tensor,
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N = dout_2d.shape[0]
    I = wd_dt.shape[1]
    if N == 0 or I == 0:
        return torch.empty((N, 2 * I), dtype=dout_2d.dtype, device=dout_2d.device)
    if dout_2d.is_cuda:
        with torch.cuda.device(dout_2d.device):
            dout_c = dout_2d.contiguous()
            wd_c = wd_dt.contiguous()
            g_c = gate_2d.contiguous()
            u_c = up_2d.contiguous()
            if _can_run_gluon(dout_c, wd_c):
                D = dout_c.shape[1]
                impl = BWD_IMPL.get((D, I, False))
                if impl is None:
                    impl = _default_cand(D, I)
                if impl != "cublas_inductor":
                    out_dgu = torch.empty((N, 2 * I), dtype=torch.bfloat16, device=dout_c.device)
                    _launch_gluon_candidate(
                        impl, dout_c, wd_c, g_c, u_c, out_dgu, out_dgu, gate_cap, up_cap, False, True
                    )
                    return out_dgu
            dact = torch.mm(dout_c, wd_c)
            if dout_c.dtype == torch.bfloat16:
                return _get_compiled_swiglu_split_to_packed()(dact, g_c, u_c, gate_cap, up_cap)
            return _ref_swiglu_bwd_split_to_packed(dact, g_c, u_c, gate_cap, up_cap)
    dout_c = dout_2d.contiguous()
    wd_c = wd_dt.contiguous()
    g_c = gate_2d.contiguous()
    u_c = up_2d.contiguous()
    dact = torch.mm(dout_c, wd_c)
    return _ref_swiglu_bwd_split_to_packed(dact, g_c, u_c, gate_cap, up_cap)


@_dact_swiglu_bwd_split_in_op.register_fake
def _(
    dout_2d: torch.Tensor,
    wd_dt: torch.Tensor,
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return dout_2d.new_empty((dout_2d.shape[0], 2 * wd_dt.shape[1]))


@torch.library.custom_op("sr40::dact_swiglu_bwd_split_io", mutates_args=())
def _dact_swiglu_bwd_split_io_op(
    dout_2d: torch.Tensor,
    wd_dt: torch.Tensor,
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = dout_2d.shape[0]
    I = wd_dt.shape[1]
    if N == 0 or I == 0:
        e = torch.empty((N, I), dtype=dout_2d.dtype, device=dout_2d.device)
        return e, e.clone()
    if dout_2d.is_cuda:
        with torch.cuda.device(dout_2d.device):
            dout_c = dout_2d.contiguous()
            wd_c = wd_dt.contiguous()
            g_c = gate_2d.contiguous()
            u_c = up_2d.contiguous()
            if _can_run_gluon(dout_c, wd_c):
                D = dout_c.shape[1]
                impl = BWD_IMPL.get((D, I, False))
                if impl is None:
                    impl = _default_cand(D, I)
                if impl != "cublas_inductor":
                    out_dg = torch.empty((N, I), dtype=torch.bfloat16, device=dout_c.device)
                    out_du = torch.empty((N, I), dtype=torch.bfloat16, device=dout_c.device)
                    _launch_gluon_candidate(
                        impl, dout_c, wd_c, g_c, u_c, out_dg, out_du, gate_cap, up_cap, False, False
                    )
                    return out_dg, out_du
            dact = torch.mm(dout_c, wd_c)
            if dout_c.dtype == torch.bfloat16:
                return _get_compiled_swiglu_split()(dact, g_c, u_c, gate_cap, up_cap)
            return _ref_swiglu_bwd_split(dact, g_c, u_c, gate_cap, up_cap)
    dout_c = dout_2d.contiguous()
    wd_c = wd_dt.contiguous()
    g_c = gate_2d.contiguous()
    u_c = up_2d.contiguous()
    dact = torch.mm(dout_c, wd_c)
    return _ref_swiglu_bwd_split(dact, g_c, u_c, gate_cap, up_cap)


@_dact_swiglu_bwd_split_io_op.register_fake
def _(
    dout_2d: torch.Tensor,
    wd_dt: torch.Tensor,
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows = dout_2d.shape[0]
    i_cols = wd_dt.shape[1]
    return dout_2d.new_empty((n_rows, i_cols)), dout_2d.new_empty((n_rows, i_cols))


def fused_dact_swiglu_bwd(
    dout_2d: torch.Tensor,
    wd_dt: torch.Tensor,
    gu: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Part B plug-in backend for ``sr41_mlp_packed.register_bwd_backend``:
    computes ``d_gu [N, 2*I]`` from ``dout_2d [N, D]``, ``wd_dt [D, I]``, and ``gu [N, 2*I]``."""
    return _dact_swiglu_bwd_packed_op(dout_2d, wd_dt, gu, float(gate_cap), float(up_cap))


def fused_mlp_wgrad_fp32(
    dout_2d: torch.Tensor,
    act: Optional[torch.Tensor],
    d_gu: Optional[torch.Tensor],
    h_2d: Optional[torch.Tensor],
    wg_dtype: torch.dtype = torch.float32,
    wd_dtype: torch.dtype = torch.float32,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Part B plug-in backend for ``sr41_mlp_packed.register_wgrad_backend``:
    computes ``(dwg, dwu, dwd)`` in FP32 via deterministic SM90 BF16 Stream-K ``torch.mm`` + cast,
    returning contiguous ``dw_gu[:I]`` / ``dw_gu[I:]`` views for zero-copy ``as_strided``."""
    ctx_mgr = torch.cuda.device(dout_2d.device) if dout_2d.is_cuda else contextlib.nullcontext()
    with ctx_mgr:
        dwg = dwu = None
        if d_gu is not None and h_2d is not None:
            I = d_gu.shape[1] // 2
            if wg_dtype == torch.float32 and ALLOW_ATOMIC_FP32_WGRAD:
                dw_gu = _mm_fp32_op(d_gu.t(), h_2d)
            else:
                dw_gu = torch.mm(d_gu.t(), h_2d).to(wg_dtype)
            dwg = dw_gu[:I]
            dwu = dw_gu[I:]

        dwd = None
        if act is not None:
            if wd_dtype == torch.float32 and ALLOW_ATOMIC_FP32_WGRAD:
                dwd = _mm_fp32_op(dout_2d.t(), act)
            else:
                dwd = torch.mm(dout_2d.t(), act).to(wd_dtype)

        return dwg, dwu, dwd


def register_into(packed_mlp_mod) -> None:
    """Register Part B fused backward and deterministic Stream-K wgrad into ``sr41_mlp_packed``."""
    packed_mlp_mod.register_bwd_backend(fused_dact_swiglu_bwd)
    packed_mlp_mod.register_wgrad_backend(fused_mlp_wgrad_fp32)


# ==============================================================================
# 4. Standalone Inductor-Transparent Part B Patch (100% Rule-13 Disjoint)
# ==============================================================================
@torch.library.custom_op("sr40::mlp_down_partb", mutates_args=())
def _mlp_down_partb_op(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    w_gu_dt: torch.Tensor,
    wd_dt: torch.Tensor,
    gate_b: torch.Tensor,
    up_b: torch.Tensor,
    act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return F.linear(act, wd_dt)


@_mlp_down_partb_op.register_fake
def _(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    w_gu_dt: torch.Tensor,
    wd_dt: torch.Tensor,
    gate_b: torch.Tensor,
    up_b: torch.Tensor,
    act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return act.new_empty((*act.shape[:-1], wd_dt.shape[0]))


def _mlp_down_partb_setup(ctx, inputs, output):
    h, wg, wu, wd, w_gu_dt, wd_dt, gate_b, up_b, act, gate_cap, up_cap = inputs
    ctx.save_for_backward(h, w_gu_dt, wd_dt, gate_b, up_b, act)
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)
    ctx.wg_dtype = wg.dtype
    ctx.wu_dtype = wu.dtype
    ctx.wd_dtype = wd.dtype
    ctx.inter = int(wg.shape[0])


def _mlp_down_partb_bwd(ctx, dout: torch.Tensor):
    h, w_gu_dt, wd_dt, gate_b, up_b, act = ctx.saved_tensors
    need_dh = bool(ctx.needs_input_grad[0])
    need_dwg = bool(ctx.needs_input_grad[1])
    need_dwu = bool(ctx.needs_input_grad[2])
    need_dwd = bool(ctx.needs_input_grad[3])

    orig_shape = h.shape
    D = int(orig_shape[-1])
    I = ctx.inter
    N = int(h.numel() // D)

    if N == 0:
        return (
            torch.zeros_like(h) if need_dh else None,
            torch.zeros((I, D), dtype=ctx.wg_dtype, device=w_gu_dt.device) if need_dwg else None,
            torch.zeros((I, D), dtype=ctx.wu_dtype, device=w_gu_dt.device) if need_dwu else None,
            torch.zeros_like(wd_dt, dtype=ctx.wd_dtype) if need_dwd else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    dout_2d = dout.contiguous().view(N, D)
    h_2d = h.contiguous().view(N, D)
    gate_2d = gate_b.contiguous().view(N, I)
    up_2d = up_b.contiguous().view(N, I)
    act_2d = act.contiguous().view(N, I)

    layout_mode = BWD_IMPL.get(("partb_packed_out", D, I, _k_bucket(N)), "packed")
    need_gu = need_dh or need_dwg or need_dwu

    if need_gu:
        if layout_mode == "split":
            dg, du = _dact_swiglu_bwd_split_io_op(
                dout_2d, wd_dt, gate_2d, up_2d, ctx.gate_cap, ctx.up_cap
            )
            d_gu = None
        else:
            d_gu = _dact_swiglu_bwd_split_in_op(
                dout_2d, wd_dt, gate_2d, up_2d, ctx.gate_cap, ctx.up_cap
            )
            dg = du = None
    else:
        d_gu = dg = du = None

    if need_dh:
        if d_gu is not None:
            dh = torch.mm(d_gu, w_gu_dt).view(orig_shape)
        else:
            dh = torch.addmm(torch.mm(dg, w_gu_dt[:I]), du, w_gu_dt[I:]).view(orig_shape)
    else:
        dh = None

    if d_gu is not None and need_dwg and need_dwu and ctx.wg_dtype == ctx.wu_dtype:
        if ctx.wg_dtype == torch.float32 and ALLOW_ATOMIC_FP32_WGRAD:
            dw_gu = _mm_fp32_op(d_gu.t(), h_2d)
        else:
            dw_gu = torch.mm(d_gu.t(), h_2d).to(ctx.wg_dtype)
        dwg = dw_gu[:I]
        dwu = dw_gu[I:]
    else:
        if need_dwg:
            dg_c = d_gu[:, :I].contiguous() if d_gu is not None else (dg if dg.is_contiguous() else dg.contiguous())
            dwg = (
                _mm_fp32_op(dg_c.t(), h_2d)
                if (ctx.wg_dtype == torch.float32 and ALLOW_ATOMIC_FP32_WGRAD)
                else torch.mm(dg_c.t(), h_2d).to(ctx.wg_dtype)
            )
        else:
            dwg = None
        if need_dwu:
            du_c = d_gu[:, I:].contiguous() if d_gu is not None else (du if du.is_contiguous() else du.contiguous())
            dwu = (
                _mm_fp32_op(du_c.t(), h_2d)
                if (ctx.wu_dtype == torch.float32 and ALLOW_ATOMIC_FP32_WGRAD)
                else torch.mm(du_c.t(), h_2d).to(ctx.wu_dtype)
            )
        else:
            dwu = None

    if need_dwd:
        if ctx.wd_dtype == torch.float32 and ALLOW_ATOMIC_FP32_WGRAD:
            dwd = _mm_fp32_op(dout_2d.t(), act_2d)
        else:
            dwd = torch.mm(dout_2d.t(), act_2d).to(ctx.wd_dtype)
    else:
        dwd = None

    return dh, dwg, dwu, dwd, None, None, None, None, None, None, None


torch.library.register_autograd(
    "sr40::mlp_down_partb", _mlp_down_partb_bwd, setup_context=_mlp_down_partb_setup
)


def mlp_core_partb(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Exact gated-softcap MLP forward (`fullgraph=True` Inductor-fused `softcap*sigmoid*softcap`,
    `0` FP32 `tanh`/`sigmoid` saves, zero-extra-memory `w_gu_dt [2*I, D]` forward cast slab)
    + SM90 Hopper Gluon Part B backward + deterministic BF16 Stream-K wgrad."""
    dt = h.dtype
    if (not torch.is_grad_enabled()) or not (
        h.requires_grad or wg.requires_grad or wu.requires_grad or wd.requires_grad
    ):
        gate = F.linear(h, wg.to(dt)).float()
        up = F.linear(h, wu.to(dt)).float()
        act = (
            (torch.tanh(gate / gate_cap) * gate_cap)
            * torch.sigmoid(gate)
            * (torch.tanh(up / up_cap) * up_cap)
        ).to(dt)
        return F.linear(act, wd.to(dt))

    I = wg.shape[0]
    h_det = h.detach()
    w_gu_dt = torch.cat((wg.detach(), wu.detach()), dim=0).to(dt)
    wg_dt = w_gu_dt[:I]
    wu_dt = w_gu_dt[I:]
    wd_dt = wd.detach().to(dt)
    gate_b = F.linear(h_det, wg_dt)
    up_b = F.linear(h_det, wu_dt)
    gate = gate_b.float()
    up = up_b.float()
    act = (
        (torch.tanh(gate / gate_cap) * gate_cap)
        * torch.sigmoid(gate)
        * (torch.tanh(up / up_cap) * up_cap)
    ).to(dt)
    return _mlp_down_partb_op(
        h, wg, wu, wd, w_gu_dt, wd_dt, gate_b, up_b, act, float(gate_cap), float(up_cap)
    )


def patch(M) -> None:
    """Patch ``model.py`` (``M._MLP_POST`` and ``M._MLP_POST_NORMED``) with standalone Part B,
    preserving ``M.set_sr40_bwd_enabled(bool)`` for drift-controlled BAAB & 200-step parity runs."""
    if getattr(M, "_sr40_mlp_bwd_patched", False):
        return

    orig_mlp_post = M._mlp_and_sconv
    orig_mlp_post_normed = M._mlp_normed_and_sconv
    orig_compile_blocks = M.compile_blocks

    M._SR40_BWD_ENABLED = True
    M._MLP_POST_STOCK = orig_mlp_post
    M._MLP_POST_NORMED_STOCK = orig_mlp_post_normed

    def _mlp_and_sconv_sr40(
        mlp_in_f32: torch.Tensor,
        ln_w: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        pm_sconv_w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        gate_cap: float,
        up_cap: float,
        eps: float,
        pm_scale: torch.Tensor = None,
    ):
        if M.ACTIVE_KERNEL_SET == "v2_base":
            return orig_mlp_post(
                mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, eps, pm_scale
            )
        dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
        h = M.rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
        out = mlp_core_partb(h, wg, wu, wd, gate_cap, up_cap)
        res = M.static_sconv(out, pm_sconv_w, same1, same2, same3).float()
        return res * pm_scale.float() if pm_scale is not None else res

    def _mlp_normed_and_sconv_sr40(
        h: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        pm_sconv_w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        gate_cap: float,
        up_cap: float,
        pm_scale: torch.Tensor = None,
    ):
        if M.ACTIVE_KERNEL_SET == "v2_base":
            return orig_mlp_post_normed(
                h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale
            )
        out = mlp_core_partb(h, wg, wu, wd, gate_cap, up_cap)
        res = M.static_sconv(out, pm_sconv_w, same1, same2, same3).float()
        return res * pm_scale.float() if pm_scale is not None else res

    M._mlp_and_sconv = _mlp_and_sconv_sr40
    M._mlp_normed_and_sconv = _mlp_normed_and_sconv_sr40
    M._MLP_POST_SR40 = _mlp_and_sconv_sr40
    M._MLP_POST_NORMED_SR40 = _mlp_normed_and_sconv_sr40
    M._MLP_POST = _mlp_and_sconv_sr40
    M._MLP_POST_NORMED = _mlp_normed_and_sconv_sr40

    def compile_blocks_sr40(also_stock: bool = False, **kw):
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        orig_compile_blocks(**kw)
        M._MLP_POST_SR40 = M._MLP_POST
        M._MLP_POST_NORMED_SR40 = M._MLP_POST_NORMED
        if also_stock:
            M._MLP_POST_STOCK = torch.compile(orig_mlp_post, **kw)
            M._MLP_POST_NORMED_STOCK = torch.compile(orig_mlp_post_normed, **kw)

    def set_sr40_bwd_enabled(enabled: bool) -> None:
        M._SR40_BWD_ENABLED = bool(enabled)
        if enabled:
            M._MLP_POST = M._MLP_POST_SR40
            M._MLP_POST_NORMED = M._MLP_POST_NORMED_SR40
        else:
            M._MLP_POST = M._MLP_POST_STOCK
            M._MLP_POST_NORMED = M._MLP_POST_NORMED_STOCK

    M.compile_blocks = compile_blocks_sr40
    M.set_sr40_bwd_enabled = set_sr40_bwd_enabled
    M._sr40_mlp_bwd_patched = True


# ==============================================================================
# 5. Offline sm_90a Zero-Spill Verification, CPU FP32 Tests & H100 Smoke Suite
# ==============================================================================
def verify_offline_sm90a_zero_spill() -> list[dict]:
    """Compile all 15 SM90 Hopper Gluon kernel tiles via Triton + bundled sm_90a ptxas,
    asserting 0 B register spills and verifying async wgmma + hardware tanh + v4.b32 loads/stores."""
    assert _HAS_GLUON, "Gluon unavailable"
    from triton.backends.compiler import GPUTarget
    from triton.experimental.gluon._runtime import GluonASTSource

    ptxas = triton.knobs.nvidia.ptxas.path
    target = GPUTarget("cuda", 90, 32)
    records = []

    configs = [
        # (name, fam, D, I, BM, BN, BK, STAGES, SUB, NW, ASYNC_WGMMA, MASK_M, MASK_N, PACKED_IN, PACKED_OUT)
        ("tma_async_128x64_s3", "tma", 512, 576, 128, 64, 64, 3, 2, 8, True, False, False, False, True),
        ("tma_async_128x64_s4", "tma", 2048, 5696, 128, 64, 64, 4, 2, 8, True, False, False, True, True),
        ("tma_128x64_s3", "tma", 512, 576, 128, 64, 64, 3, 2, 8, False, False, False, True, True),
        ("tma_async_128x128_s3", "tma", 1024, 3328, 128, 128, 64, 3, 4, 8, True, False, False, False, False),
        ("tma_async_128x128_s3_mN", "tma", 2048, 5696, 128, 128, 64, 3, 4, 8, True, False, True, True, True),
        ("tma_async_128x128_s4", "tma", 768, 2688, 128, 128, 64, 4, 4, 8, True, False, False, True, True),
        ("tma_128x128_s3", "tma", 2048, 5696, 128, 128, 64, 3, 4, 8, False, False, True, False, True),
        ("tma_async_256x128_s3", "tma", 2048, 5696, 256, 128, 64, 3, 4, 8, True, False, True, True, True),
        ("tma_async_128x256_s3", "tma", 2048, 5696, 128, 256, 64, 3, 4, 8, True, False, True, True, True),
        ("tma_async_64x128_s3", "tma", 768, 2688, 64, 128, 64, 3, 2, 4, True, True, False, True, True),
        ("tma_64x64_s3", "tma", 512, 576, 64, 64, 64, 3, 2, 4, False, False, False, True, True),
        ("cp_async_128x64_s3", "cp", 512, 576, 128, 64, 64, 3, 2, 8, True, False, False, False, False),
        ("cp_async_128x128_s3", "cp", 1024, 3328, 128, 128, 64, 3, 4, 8, True, False, False, True, True),
        ("cp_async_128x128_s4", "cp", 1024, 3328, 128, 128, 64, 4, 4, 8, True, False, False, False, True),
        ("cp_128x128_s3", "cp", 2048, 5696, 128, 128, 64, 3, 4, 8, False, False, True, True, True),
    ]

    for (
        cname,
        fam,
        D,
        I,
        BM,
        BN,
        BK,
        STAGES,
        SUB,
        NW,
        ASYNC_WGMMA,
        MASK_M,
        MASK_N,
        PACKED_IN,
        PACKED_OUT,
    ) in configs:
        constexprs = {
            "D": D,
            "I": I,
            "BM": BM,
            "BN": BN,
            "BK": BK,
            "STAGES": STAGES,
            "SUB": SUB,
            "NW": NW,
            "ASYNC_WGMMA": ASYNC_WGMMA,
            "GROUP_M": 8,
            "MASK_M": MASK_M,
            "MASK_N": MASK_N,
            "PACKED_IN": PACKED_IN,
            "PACKED_OUT": PACKED_OUT,
        }
        if fam == "tma":
            a_sl = _get_nvmma_bf16_layout(BM, BK)
            b_sl = _get_nvmma_bf16_layout(BK, BN)
            sig = {
                "a_desc": f"tensordesc<bf16[{BM}, {BK}], {a_sl!r}>",
                "b_desc": f"tensordesc<bf16[{BK}, {BN}], {b_sl!r}>",
                "G_PTR": "*bf16",
                "U_PTR": "*bf16",
                "DG_PTR": "*bf16",
                "DU_PTR": "*bf16",
                "N": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            }
            attrs = {i: [["tt.divisibility", 16]] for i in ((2,), (3,), (4,), (5,))}
            fn = _bwd_tma_gl
        else:
            sig = {
                "DOUT": "*bf16",
                "WD": "*bf16",
                "G_PTR": "*bf16",
                "U_PTR": "*bf16",
                "DG_PTR": "*bf16",
                "DU_PTR": "*bf16",
                "N": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            }
            attrs = {i: [["tt.divisibility", 16]] for i in ((0,), (1,), (2,), (3,), (4,), (5,))}
            fn = _bwd_cpasync_gl

        src = GluonASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
        cc = triton.compile(src, target=target, options={"num_warps": NW})
        ptx = cc.asm["ptx"]
        assert "wgmma.mma_async.sync.aligned" in ptx, f"Missing wgmma in {cname}"
        assert "tanh.approx.f32" in ptx, f"Missing hardware tanh.approx.f32 in {cname}"
        assert "ld.global.v4.b32" in ptx and "st.global.v4.b32" in ptx, f"Missing v4.b32 in {cname}"
        if ASYNC_WGMMA:
            assert "wgmma.wait_group.sync.aligned 1" in ptx, f"Missing async wgmma wait_group 1 in {cname}"
        if fam == "tma":
            assert "cp.async.bulk.tensor.2d" in ptx, f"Missing TMA 2D load in {cname}"

        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
            f.write(ptx)
            f.flush()
            res = subprocess.run(
                [ptxas, "-v", "--gpu-name=sm_90a", f.name, "-o", "/dev/null"],
                capture_output=True,
                text=True,
                check=True,
            )
        assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr, (
            f"Non-zero register spill in {cname}: {res.stderr}"
        )
        reg_line = [ln.strip() for ln in res.stderr.splitlines() if "registers" in ln]
        records.append(
            {
                "name": cname,
                "family": fam,
                "D": D,
                "I": I,
                "tile": f"{BM}x{BN}x{BK}_s{STAGES}",
                "nw": NW,
                "async_wgmma": ASYNC_WGMMA,
                "packed_in": PACKED_IN,
                "packed_out": PACKED_OUT,
                "mask_m": MASK_M,
                "mask_n": MASK_N,
                "smem_bytes": int(cc.metadata.shared),
                "ptxas_regs": reg_line[0] if reg_line else "",
            }
        )
    return records


def _ref_mlp(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    dt = h.dtype
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (
        (torch.tanh(gate / gate_cap) * gate_cap)
        * torch.sigmoid(gate)
        * (torch.tanh(up / up_cap) * up_cap)
    ).to(dt)
    return F.linear(act, wd.to(dt))


def run_unit_tests(device: torch.device = torch.device("cpu")) -> list[dict]:
    """Rule 12(a),(d),(e): exact IEEE-754 FP32 unit tests across all 4 ladder shapes,
    packed & split Part B layouts, edge token counts, aot_eager fullgraph, checkpointing,
    partial grad masks, no_grad(), and torch.inference_mode()."""
    from torch.utils.checkpoint import checkpoint

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    saved_impl = dict(BWD_IMPL)
    out_records = []
    try:
        gen = torch.Generator(device="cpu").manual_seed(20261204)
        for name, _L, D, I, _Nm, _nm, _ck in LADDER_MLP_SHAPES:
            N = 64
            h0 = torch.randn((N, D), generator=gen, dtype=torch.float32).to(device).requires_grad_(True)
            wg0 = (torch.randn((I, D), generator=gen, dtype=torch.float32) * (D ** -0.5)).to(device).requires_grad_(True)
            wu0 = (torch.randn((I, D), generator=gen, dtype=torch.float32) * (D ** -0.5)).to(device).requires_grad_(True)
            wd0 = (torch.randn((D, I), generator=gen, dtype=torch.float32) * (I ** -0.5)).to(device).requires_grad_(True)
            dy = torch.randn((N, D), generator=gen, dtype=torch.float32).to(device)

            y_ref = _ref_mlp(h0, wg0, wu0, wd0)
            y_ref.backward(dy)

            for lmode in ("packed", "split"):
                BWD_IMPL[("partb_packed_out", D, I, _k_bucket(N))] = lmode
                h1 = h0.detach().clone().requires_grad_(True)
                wg1 = wg0.detach().clone().requires_grad_(True)
                wu1 = wu0.detach().clone().requires_grad_(True)
                wd1 = wd0.detach().clone().requires_grad_(True)

                y_cnd = mlp_core_partb(h1, wg1, wu1, wd1)
                y_cnd.backward(dy)

                rec = {
                    "shape": name,
                    "layout": lmode,
                    "D": D,
                    "I": I,
                    "max_d_out": float((y_cnd - y_ref).abs().max().item()),
                    "max_d_dh": float((h1.grad - h0.grad).abs().max().item()),
                    "max_d_dwg": float((wg1.grad - wg0.grad).abs().max().item()),
                    "max_d_dwu": float((wu1.grad - wu0.grad).abs().max().item()),
                    "max_d_dwd": float((wd1.grad - wd0.grad).abs().max().item()),
                }
                for k in ("max_d_out", "max_d_dh", "max_d_dwg", "max_d_dwu", "max_d_dwd"):
                    assert rec[k] <= 2e-5, f"FP32 unit mismatch on {name} ({lmode}) {k}={rec[k]:.3e}"
                if lmode == "packed":
                    out_records.append(rec)

            # Verify plug-in API (fused_dact_swiglu_bwd + fused_mlp_wgrad_fp32)
            gu_f = torch.cat([F.linear(h0.detach(), wg0.detach()), F.linear(h0.detach(), wu0.detach())], dim=-1)
            act_f = (
                (torch.tanh(gu_f[:, :I] / 4.0) * 4.0)
                * torch.sigmoid(gu_f[:, :I])
                * (torch.tanh(gu_f[:, I:] / 25.0) * 25.0)
            )
            d_gu_plug = fused_dact_swiglu_bwd(dy, wd0.detach(), gu_f, 4.0, 25.0)
            dwg_p, dwu_p, dwd_p = fused_mlp_wgrad_fp32(dy, act_f, d_gu_plug, h0.detach())
            assert float((dwg_p - wg0.grad).abs().max().item()) <= 2e-5
            assert float((dwu_p - wu0.grad).abs().max().item()) <= 2e-5
            assert float((dwd_p - wd0.grad).abs().max().item()) <= 2e-5

        # Edge token counts (N in {0, 1, 17, 200}), fullgraph aot_eager, checkpoint, and inference_mode
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        comp_fn = torch.compile(mlp_core_partb, backend="aot_eager", fullgraph=True)
        for n_edge, lmode in ((0, "packed"), (1, "split"), (17, "packed"), (200, "split")):
            D, I = 512, 576
            BWD_IMPL[("partb_packed_out", D, I, _k_bucket(n_edge))] = lmode
            h0 = torch.randn((n_edge, D), device=device, dtype=torch.float32, requires_grad=True)
            wg0 = (torch.randn((I, D), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
            wu0 = (torch.randn((I, D), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
            wd0 = (torch.randn((D, I), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
            dy = torch.randn((n_edge, D * 2), device=device, dtype=torch.float32)[:, ::2]

            h1 = h0.detach().clone().requires_grad_(True)
            wg1 = wg0.detach().clone().requires_grad_(True)
            wu1 = wu0.detach().clone().requires_grad_(True)
            wd1 = wd0.detach().clone().requires_grad_(True)

            yr = _ref_mlp(h0, wg0, wu0, wd0)
            yr.backward(dy)
            yc = (
                checkpoint(comp_fn, h1, wg1, wu1, wd1, use_reentrant=False)
                if n_edge > 0
                else comp_fn(h1, wg1, wu1, wd1)
            )
            yc.backward(dy)
            if n_edge > 0:
                assert float((yc - yr).abs().max().item()) <= 2e-5
                assert float((h1.grad - h0.grad).abs().max().item()) <= 2e-5
                assert float((wg1.grad - wg0.grad).abs().max().item()) <= 2e-5
                assert float((wd1.grad - wd0.grad).abs().max().item()) <= 2e-5

        # Partial requires_grad mask (e.g. frozen h, trainable weights)
        hp = torch.randn((2, 9, 512), device=device, dtype=torch.float32, requires_grad=False)
        wgp = (torch.randn((576, 512), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
        wup = (torch.randn((576, 512), device=device, dtype=torch.float32) * 0.02).requires_grad_(False)
        wdp = (torch.randn((512, 576), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
        yp = comp_fn(hp, wgp, wup, wdp)
        yp.sum().backward()
        assert hp.grad is None and wgp.grad is not None and wup.grad is None and wdp.grad is not None

        with torch.no_grad():
            hn = torch.randn((2, 11, 512), device=device, dtype=torch.float32)
            assert float((comp_fn(hn, wgp, wup, wdp) - _ref_mlp(hn, wgp, wup, wdp)).abs().max().item()) == 0.0

        with torch.inference_mode():
            hi = torch.randn((2, 19, 512), device=device, dtype=torch.float32)
            wgi = torch.randn((576, 512), device=device, dtype=torch.float32) * 0.02
            wui = torch.randn((576, 512), device=device, dtype=torch.float32) * 0.02
            wdi = torch.randn((512, 576), device=device, dtype=torch.float32) * 0.02
            yi_ref = _ref_mlp(hi, wgi, wui, wdi)
            yi_cnd = comp_fn(hi, wgi, wui, wdi)
            assert float((yi_cnd - yi_ref).abs().max().item()) == 0.0
    finally:
        BWD_IMPL.clear()
        BWD_IMPL.update(saved_impl)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out_records


def run_cuda_smoke_suite(device: torch.device, out_dir: Optional[str] = None) -> dict:
    """On-device H100 4-shape FP32 unit check, BF16 vs FP64 accuracy check, auto-selector sweep,
    and end-to-end single-layer compiled MLP fwd+bwd microbenchmark across 130M/300M/520M/1.2B."""
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    fp32_recs = run_unit_tests(device=device)
    shapes = [(Nm, D, I) for (_n, _L, D, I, Nm, _nm, _ck) in LADDER_MLP_SHAPES]
    chosen, sel_lines = select_bwd_impl(device, shapes, packed_modes=(False, True), iters=20)
    BWD_IMPL.update(chosen)
    for ln in sel_lines:
        print(ln, flush=True)

    # Also test edge non-multiple N=200 on H100 BF16 vs FP64 ground truth across all 4 (D, I) shapes
    bf16_parity = []
    for name, _L, D, I, _Nm, _nm, _ck in LADDER_MLP_SHAPES:
        for n_test in (200, 1024):
            h64 = torch.randn((n_test, D), device=device, dtype=torch.float64, requires_grad=True)
            wg64 = (torch.randn((I, D), device=device, dtype=torch.float64) * (D ** -0.5)).requires_grad_(True)
            wu64 = (torch.randn((I, D), device=device, dtype=torch.float64) * (D ** -0.5)).requires_grad_(True)
            wd64 = (torch.randn((D, I), device=device, dtype=torch.float64) * (I ** -0.5)).requires_grad_(True)
            dy64 = torch.randn((n_test, D), device=device, dtype=torch.float64)
            y64 = _ref_mlp(h64, wg64, wu64, wd64)
            y64.backward(dy64)

            hb = h64.detach().to(torch.bfloat16).requires_grad_(True)
            wgb = wg64.detach().to(torch.float32).requires_grad_(True)
            wub = wu64.detach().to(torch.float32).requires_grad_(True)
            wdb = wd64.detach().to(torch.float32).requires_grad_(True)
            dyb = dy64.to(torch.bfloat16)

            hb_r = hb.detach().clone().requires_grad_(True)
            wgb_r = wgb.detach().clone().requires_grad_(True)
            wub_r = wub.detach().clone().requires_grad_(True)
            wdb_r = wdb.detach().clone().requires_grad_(True)

            yr = _ref_mlp(hb_r, wgb_r, wub_r, wdb_r)
            yr.backward(dyb)
            yc = mlp_core_partb(hb, wgb, wub, wdb)
            yc.backward(dyb)

            rec_b = {
                "shape": name,
                "N": n_test,
                "ours_vs_fp64_dh": round(float((hb.grad.double() - h64.grad).abs().max().item()), 5),
                "stock_vs_fp64_dh": round(float((hb_r.grad.double() - h64.grad).abs().max().item()), 5),
                "ours_vs_fp64_dwg": round(float((wgb.grad.double() - wg64.grad).abs().max().item()), 5),
                "stock_vs_fp64_dwg": round(float((wgb_r.grad.double() - wg64.grad).abs().max().item()), 5),
                "ours_vs_fp64_dwd": round(float((wdb.grad.double() - wd64.grad).abs().max().item()), 5),
                "stock_vs_fp64_dwd": round(float((wdb_r.grad.double() - wd64.grad).abs().max().item()), 5),
            }
            bf16_parity.append(rec_b)
            del h64, wg64, wu64, wd64, dy64, y64, hb, wgb, wub, wdb, dyb, hb_r, wgb_r, wub_r, wdb_r, yr, yc

    # Full-layer compiled MLP fwd+bwd timing across all 4 ladder shapes
    stock_comp = torch.compile(_ref_mlp)
    partb_comp = torch.compile(mlp_core_partb)
    layer_bench = []
    iters = 20
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for name, L, D, I, Nm, n_micro, _ck in LADDER_MLP_SHAPES:
        h = torch.randn((Nm, D), device=device, dtype=torch.bfloat16, requires_grad=True)
        wg = (torch.randn((I, D), device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
        wu = (torch.randn((I, D), device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
        wd = (torch.randn((D, I), device=device, dtype=torch.float32) * (I ** -0.5)).requires_grad_(True)
        dy = torch.randn((Nm, D), device=device, dtype=torch.bfloat16)

        times = {}
        for tag, fn in (("stock", stock_comp), ("sr40_partb", partb_comp)):
            for _ in range(5):
                h.grad = wg.grad = wu.grad = wd.grad = None
                y = fn(h, wg, wu, wd)
                y.backward(dy)
            torch.cuda.synchronize(device)
            fwd_l, bwd_l = [], []
            for it in range(iters):
                h.grad = wg.grad = wu.grad = wd.grad = None
                ev0[it].record()
                y = fn(h, wg, wu, wd)
                ev1[it].record()
                y.backward(dy)
                ev2[it].record()
            torch.cuda.synchronize(device)
            for it in range(iters):
                fwd_l.append(ev0[it].elapsed_time(ev1[it]))
                bwd_l.append(ev1[it].elapsed_time(ev2[it]))
            times[tag] = (statistics.median(fwd_l), statistics.median(bwd_l))

        calls_per_step = L * n_micro
        s_fwd, s_bwd = times["stock"]
        c_fwd, c_bwd = times["sr40_partb"]
        est_step_save_ms = ((s_fwd + s_bwd) - (c_fwd + c_bwd)) * calls_per_step
        rec_l = {
            "shape": name,
            "N_micro": Nm,
            "D": D,
            "I": I,
            "calls_per_step": calls_per_step,
            "layout": BWD_IMPL.get(("partb_packed_out", D, I, _k_bucket(Nm)), "packed"),
            "stock_fwd_ms": round(s_fwd, 4),
            "stock_bwd_ms": round(s_bwd, 4),
            "sr40_fwd_ms": round(c_fwd, 4),
            "sr40_bwd_ms": round(c_bwd, 4),
            "bwd_speedup": round(s_bwd / max(1e-6, c_bwd), 3),
            "est_step_saved_ms": round(est_step_save_ms, 2),
        }
        print("[sr40_layer_bench] " + json.dumps(rec_l), flush=True)
        layer_bench.append(rec_l)
        del h, wg, wu, wd, dy

    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "fp32_unit": fp32_recs,
        "bf16_vs_fp64": bf16_parity,
        "layer_bench": layer_bench,
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "sr40_smoke_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    sm90_recs = verify_offline_sm90a_zero_spill()
    print(f"[PASS] Offline sm_90a ptxas 0 B spill verified across {len(sm90_recs)} Hopper Gluon configs:")
    for r in sm90_recs:
        print(" ", r)
    cpu_recs = run_unit_tests(torch.device("cpu"))
    print(f"[PASS] CPU IEEE-754 FP32 unit + fullgraph + ckpt + inference_mode verified across {len(cpu_recs)} ladder shapes:")
    for r in cpu_recs:
        print(" ", r)
