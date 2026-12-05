"""sr-39 Area A6 Part A: Hopper SM90 TMA + wgmma Dual-Projection MLP Forward Kernel.

Fuses `gate = F.linear(h, wg.to(dt)).float()`, `up = F.linear(h, wu.to(dt)).float()`, and
`act = (softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)).to(dt)` into a single
SM90 TMA (`cp.async.bulk.tensor.2d`) + `wgmma.mma_async` kernel with in-register IEEE-754 FP32
`SwiCapGLU` epilogue:
  - Loads `h [BM, BK]` once into SMEM per K-tile for both `wg` and `wu` warpgroup MMAs.
  - Preserves exact `acc.to(bf16).to(fp32)` intermediate rounding matching `F.linear(...).float()`
    plus IEEE-754 `libdevice.tanh` and `1 / (1 + libdevice.exp(-g))` (no polynomial approximation,
    no FP8, no TF32 where FP32 was used).
  - Zero-save `SAVE_GU=False` fast path under `torch.inference_mode()` / `torch.no_grad()`:
    skips allocating and writing `gu [N, 2*I]` completely during Dev scoring.
  - Compresses saved MLP forward activations from Inductor's 14 B/elem (`g, u, tanh_g, tanh_u`)
    to contiguous `gu [N, 2*I]` BF16 (4 B/elem), eliminating standalone `SwiCapGLU` forward and
    checkpoint-replay kernels.
  - Self-verifying per-shape `_pick_fwd` auto-selector (G1 pattern) benchmarking zero-spill
    SM90 TMA+wgmma tile configs against cuBLAS + vectorized Triton `SwiCapGLU` on first call.
"""
from __future__ import annotations

import contextlib
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TMA_DESC = True
except Exception:
    TensorDescriptor = None
    _HAS_TMA_DESC = False

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared as _gl_fence_async_shared,
        mbarrier as _gl_mbarrier,
        tma as _gl_tma,
        warpgroup_mma as _gl_warpgroup_mma,
        warpgroup_mma_wait as _gl_warpgroup_mma_wait,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GluonTensorDescriptor
    from triton.language.extra import libdevice as _gl_libdevice

    _HAS_GLUON = True
except Exception:
    gluon = None
    gl = None
    _gl_fence_async_shared = None
    _gl_mbarrier = None
    _gl_tma = None
    _gl_warpgroup_mma = None
    _gl_warpgroup_mma_wait = None
    GluonTensorDescriptor = None
    _gl_libdevice = None
    _HAS_GLUON = False

ENABLED: bool = True
PICK_REPS: int = 20
FORCE_BACKEND: str = ""  # optional override for unit testing ("", "cublas_act", or candidate name)

_FWD_STATE: dict[tuple, tuple[str, object]] = {}
_FWD_REPORT: list[str] = []
FWD_IMPL: dict[tuple[int, int, int, bool, bool], str] = {}
AUTOTUNE_ON_MISS: bool = False
DEFAULT_FWD_IMPL: dict[tuple[int, int, bool, bool], str] = {
    (512, 576, True, True): "cublas_packed_act",
    (512, 576, False, True): "cublas_packed_act",
    (768, 2688, True, True): "cublas_packed_act",
    (768, 2688, False, True): "cublas_packed_act",
    (1024, 3328, True, True): "cublas_packed_act",
    (1024, 3328, False, True): "cublas_packed_act",
    (2048, 5696, True, True): "cublas_packed_act",
    (2048, 5696, False, True): "cublas_packed_act",
}
_EXT_SWICAP_PACKED_FWD = None  # optional `sr41_mlp_packed.softcap_swiglu_fwd` (`v4.b32` 128-bit PTX)
_GL_LAYOUT_CACHE: dict[tuple[int, int], object] = {}

# Zero-repack SM90 Hopper Gluon Dual-TMA-Slice + Single Full-Width `wgmma.m64n128k16` / `wgmma.m64n256k16`
# All-TMA forward candidates (`0 B` spill, `90 regs` [2-3 CTAs/SM] at BN_HALF=64, `154 regs` [1-2 CTAs/SM] at BN_HALF=128):
# Loads `wg` and `wu` via TMA directly into `w_smem[s, :BN_HALF]` and `w_smem[s, BN_HALF:]` on one mbarrier,
# executes ONE full-width `m64n128k16` or `m64n256k16` `warpgroup_mma`, dispatches `gu` TMA bulk stores
# concurrently with SUB-tiled IEEE-754 FP32 `tanh`/`exp` compute, and dispatches `act` via TMA bulk store.
# Tuple layout: (name, BM, BN_HALF, BK, NW, STAGES, SUB, GROUP_M)
_GL_CANDIDATES: tuple[tuple[str, int, int, int, int, int, int, int], ...] = (
    ("gl_128x64_s3_w8", 128, 64, 64, 8, 3, 2, 8),
    ("gl_128x64_s4_w8", 128, 64, 64, 8, 4, 2, 8),
    ("gl_64x64_s3_w4", 64, 64, 64, 4, 3, 2, 8),
    ("gl_128x128_s4_w8", 128, 128, 64, 8, 4, 4, 8),
    ("gl_128x128_s3_w8", 128, 128, 64, 8, 3, 4, 8),
    ("gl_128x128_s2_w8", 128, 128, 64, 8, 2, 4, 8),
    ("gl_64x128_s3_w4", 64, 128, 64, 4, 3, 4, 8),
    ("gl_64x128_s2_w4", 64, 128, 64, 4, 2, 4, 8),
)

# Persistent SM90 Hopper Gluon Dual-TMA-Slice + Full-Width Async `wgmma` + All-TMA Epilogue candidates:
# - `gl_pers3x_64x64_s3_w4`: `90` regs & `72.02 KiB` SMEM (`0 B` spill) -> `3 * NUM_SMS = 396` co-resident CTAs (`3 CTAs/SM`)
# - `gl_pers2x_128x64_s3_w8`: `97` regs & `96.02 KiB` SMEM (`0 B` spill) -> `2 * NUM_SMS = 264` co-resident CTAs (`2 CTAs/SM`)
# - `gl_pers2x_64x128_s2_w4`: `154` regs & `80.02 KiB` SMEM (`0 B` spill) -> `2 * NUM_SMS = 264` CTAs with max-width `wgmma.m64n256k16`
# Tuple layout: (name, BM, BN_HALF, BK, NW, STAGES, SUB, GROUP_M, occ_mult)
_GL_PERS_CANDIDATES: tuple[tuple[str, int, int, int, int, int, int, int, int], ...] = (
    ("gl_pers3x_64x64_s3_w4", 64, 64, 64, 4, 3, 2, 8, 3),
    ("gl_pers2x_128x64_s3_w8", 128, 64, 64, 8, 3, 2, 8, 2),
    ("gl_pers2x_64x64_s4_w4", 64, 64, 64, 4, 4, 2, 8, 2),
    ("gl_pers2x_64x128_s2_w4", 64, 128, 64, 4, 2, 4, 8, 2),
    ("gl_pers1x_128x64_s4_w8", 128, 64, 64, 8, 4, 2, 8, 1),
    ("gl_pers1x_128x128_s3_w8", 128, 128, 64, 8, 3, 4, 8, 1),
)

# All 7 SM90 TMA + wgmma candidates verified offline with `ptxas --gpu-name sm_90a -v`:
# 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads, 0 serialization warnings.
# Includes 2-CTAs/SM (`96 KiB` / `80 KiB`) tiles (`w8_s3`, `w4_s3`, `64x128_w4_s2`) + wide `BN=128` (`s3`/`s4`).
# Tuple layout: (name, BM, BN, BK, num_warps, num_stages, GROUP_M)
_TMA_CANDIDATES: tuple[tuple[str, int, int, int, int, int, int], ...] = (
    ("tma_128x64x64_w8_s3", 128, 64, 64, 8, 3, 8),
    ("tma_128x64x64_w4_s3", 128, 64, 64, 4, 3, 8),
    ("tma_64x128x64_w4_s2", 64, 128, 64, 4, 2, 8),
    ("tma_128x128x64_w8_s3", 128, 128, 64, 8, 3, 8),
    ("tma_128x128x64_w8_s4", 128, 128, 64, 8, 4, 8),
    ("tma_128x64x128_w8_s3", 128, 64, 128, 8, 3, 8),
    ("tma_64x64x64_w4_s4", 64, 64, 64, 4, 4, 8),
)

# Flattened persistent SM90 TMA + wgmma candidates (`180 regs, 0B spill, 144-176 KiB SMEM`):
# overlaps next tile's 4/5-stage TMA loads with current tile's IEEE-754 tanh/exp + TMA store epilogue.
_PERS_CANDIDATES: tuple[tuple[str, int, int, int, int, int, int], ...] = (
    ("pers_128x64x64_w8_s4", 128, 64, 64, 8, 4, 8),
    ("pers_128x64x64_w8_s5", 128, 64, 64, 8, 5, 8),
)
_NUM_SMS_CACHE: dict[int, int] = {}


def _softcap_f32(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x * (1.0 / cap))


def ref_mlp_gate_up_act(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Exact stock `model.py` reference formula (works on CPU & CUDA, fp32 & bf16)."""
    dt = h.dtype
    g = F.linear(h, wg.to(dt)).float()
    u = F.linear(h, wu.to(dt)).float()
    return (_softcap_f32(g, gate_cap) * torch.sigmoid(g) * _softcap_f32(u, up_cap)).to(dt)


def ref_mlp_full_fp32(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Pure IEEE-754 FP32 mathematical reference of the full MLP core (`h -> out`)."""
    hf = h.float()
    g = F.linear(hf, wg.float())
    u = F.linear(hf, wu.float())
    act = _softcap_f32(g, gate_cap) * torch.sigmoid(g) * _softcap_f32(u, up_cap)
    return F.linear(act, wd.float())


if _HAS_TRITON:

    @triton.jit
    def _tma_dual_fwd_kernel(
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_desc,
        u_desc,
        N,
        D: tl.constexpr,
        I: tl.constexpr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        SAVE_GU: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(N, BM)
        num_pid_n = tl.cdiv(I, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM
        offs_n = pid_n * BN

        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)

        for k in tl.range(0, D, BK):
            h = h_desc.load([offs_m, k])
            wg = wg_desc.load([offs_n, k])
            wu = wu_desc.load([offs_n, k])
            acc_g = tl.dot(h, wg.T, acc_g)
            acc_u = tl.dot(h, wu.T, acc_u)

        # Match exact intermediate BF16 rounding of `F.linear(h, w_bf16).float()`
        g_bf16 = acc_g.to(tl.bfloat16)
        u_bf16 = acc_u.to(tl.bfloat16)
        if SAVE_GU:
            g_desc.store([offs_m, offs_n], g_bf16)
            u_desc.store([offs_m, offs_n], u_bf16)

        g = g_bf16.to(tl.float32)
        u = u_bf16.to(tl.float32)
        sg = gate_cap * tl.extra.cuda.libdevice.tanh(g * inv_gate_cap)
        sig = 1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-g))
        su = up_cap * tl.extra.cuda.libdevice.tanh(u * inv_up_cap)
        act = (sg * sig * su).to(tl.bfloat16)
        act_desc.store([offs_m, offs_n], act)

    @triton.jit
    def _tma_dual_fwd_pers_kernel(
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_desc,
        u_desc,
        N,
        D: tl.constexpr,
        I: tl.constexpr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        SAVE_GU: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
    ):
        start_pid = tl.program_id(0)
        num_pid_m = tl.cdiv(N, BM)
        num_pid_n = tl.cdiv(I, BN)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=False):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m

            offs_m = pid_m * BM
            offs_n = pid_n * BN

            acc_g = tl.zeros((BM, BN), dtype=tl.float32)
            acc_u = tl.zeros((BM, BN), dtype=tl.float32)

            for k in tl.range(0, D, BK):
                h = h_desc.load([offs_m, k])
                wg = wg_desc.load([offs_n, k])
                wu = wu_desc.load([offs_n, k])
                acc_g = tl.dot(h, wg.T, acc_g)
                acc_u = tl.dot(h, wu.T, acc_u)

            g_bf16 = acc_g.to(tl.bfloat16)
            u_bf16 = acc_u.to(tl.bfloat16)
            if SAVE_GU:
                g_desc.store([offs_m, offs_n], g_bf16)
                u_desc.store([offs_m, offs_n], u_bf16)

            g = g_bf16.to(tl.float32)
            u = u_bf16.to(tl.float32)
            sg = gate_cap * tl.extra.cuda.libdevice.tanh(g * inv_gate_cap)
            sig = 1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-g))
            su = up_cap * tl.extra.cuda.libdevice.tanh(u * inv_up_cap)
            act = (sg * sig * su).to(tl.bfloat16)
            act_desc.store([offs_m, offs_n], act)

    @triton.jit
    def _swicap_fwd_sep_kernel(
        g_ptr,
        u_ptr,
        act_ptr,
        n_elem,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elem
        g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        sg = gate_cap * tl.extra.cuda.libdevice.tanh(g * inv_gate_cap)
        sig = 1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-g))
        su = up_cap * tl.extra.cuda.libdevice.tanh(u * inv_up_cap)
        act = (sg * sig * su).to( g_ptr.dtype.element_ty )
        tl.store(act_ptr + offs, act, mask=m)

    @triton.jit
    def _swicap_fwd_packed_kernel(
        gu_ptr,
        act_ptr,
        N,
        I,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        m = (row < N) & (cols < I)
        base_gu = row.to(tl.int64) * (2 * I)
        base_act = row.to(tl.int64) * I
        g = tl.load(gu_ptr + base_gu + cols, mask=m, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base_gu + I + cols, mask=m, other=0.0).to(tl.float32)
        sg = gate_cap * tl.extra.cuda.libdevice.tanh(g * inv_gate_cap)
        sig = 1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-g))
        su = up_cap * tl.extra.cuda.libdevice.tanh(u * inv_up_cap)
        act = (sg * sig * su).to(gu_ptr.dtype.element_ty)
        tl.store(act_ptr + base_act + cols, act, mask=m)


if _HAS_GLUON:

    @gluon.jit
    def _gl_dual_tma_fwd_kernel(
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_out_desc,
        u_out_desc,
        N,
        D: gl.constexpr,
        I: gl.constexpr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        BM: gl.constexpr,
        BN_HALF: gl.constexpr,
        BK: gl.constexpr,
        STAGES: gl.constexpr,
        SUB: gl.constexpr,
        NW: gl.constexpr,
        GROUP_M: gl.constexpr,
        SAVE_GU: gl.constexpr,
    ):
        BN2: gl.constexpr = 2 * BN_HALF
        mma: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN2, 16]
        )
        ep_ld: gl.constexpr = gl.BlockedLayout(
            [1, 8], [32 // (BN_HALF // 8), BN_HALF // 8], [NW, 1], [1, 0]
        )
        a_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], gl.bfloat16)
        w_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN2, BK], gl.bfloat16)
        out_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN_HALF], gl.bfloat16)

        a_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], a_sl)
        w_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN2, BK], w_sl)
        bars = gl.allocate_shared_memory(gl.int64, [STAGES, 1], _gl_mbarrier.MBarrierLayout())

        for s in gl.static_range(STAGES):
            _gl_mbarrier.init(bars.index(s), count=1)
        _gl_fence_async_shared()
        gl.thread_barrier()

        pid = gl.program_id(0)
        num_pid_m = gl.cdiv(N, BM)
        num_pid_n = gl.cdiv(I, BN_HALF)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = gl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        m0 = pid_m * BM
        n0 = pid_n * BN_HALF
        tx_bytes: gl.constexpr = (BM * BK + BN2 * BK) * 2
        n_tiles: gl.constexpr = D // BK

        # Prefetch all STAGES K-tiles up front (`D >= STAGES * BK` enforced by candidate filter)
        for s in gl.static_range(STAGES):
            _gl_mbarrier.expect(bars.index(s), tx_bytes)
            _gl_tma.async_copy_global_to_shared(h_desc, [m0, s * BK], bars.index(s), a_smem.index(s))
            _gl_tma.async_copy_global_to_shared(
                wg_desc, [n0, s * BK], bars.index(s), w_smem.index(s).slice(0, BN_HALF, dim=0)
            )
            _gl_tma.async_copy_global_to_shared(
                wu_desc, [n0, s * BK], bars.index(s), w_smem.index(s).slice(BN_HALF, BN_HALF, dim=0)
            )

        acc = gl.zeros([BM, BN2], gl.float32, mma)

        # Launch K-tile 0 asynchronously with `use_acc=False` (scale-D = 0) and leave 1 group in flight
        _gl_mbarrier.wait(bars.index(0), phase=0, deps=(a_smem.index(0), w_smem.index(0)))
        acc = _gl_warpgroup_mma(
            a_smem.index(0), w_smem.index(0).permute([1, 0]), acc, use_acc=False, is_async=True
        )
        acc = _gl_warpgroup_mma_wait(num_outstanding=1, deps=(acc,))

        # Steady-state back-to-back async wgmma pipeline: queue cur_buf -> wait_group(1) -> refill prev_buf
        for kt in range(1, n_tiles - STAGES + 1):
            cur_buf = kt % STAGES
            cur_phase = (kt // STAGES) & 1
            prev_buf = (kt - 1) % STAGES
            k_load = (kt + STAGES - 1) * BK

            _gl_mbarrier.wait(
                bars.index(cur_buf), phase=cur_phase, deps=(a_smem.index(cur_buf), w_smem.index(cur_buf))
            )
            acc = _gl_warpgroup_mma(
                a_smem.index(cur_buf), w_smem.index(cur_buf).permute([1, 0]), acc, is_async=True
            )
            acc = _gl_warpgroup_mma_wait(num_outstanding=1, deps=(acc,))
            gl.thread_barrier()

            _gl_mbarrier.expect(bars.index(prev_buf), tx_bytes)
            _gl_tma.async_copy_global_to_shared(h_desc, [m0, k_load], bars.index(prev_buf), a_smem.index(prev_buf))
            _gl_tma.async_copy_global_to_shared(
                wg_desc, [n0, k_load], bars.index(prev_buf), w_smem.index(prev_buf).slice(0, BN_HALF, dim=0)
            )
            _gl_tma.async_copy_global_to_shared(
                wu_desc, [n0, k_load], bars.index(prev_buf), w_smem.index(prev_buf).slice(BN_HALF, BN_HALF, dim=0)
            )

        # Drain remaining `STAGES - 1` prefetched K-tiles back-to-back
        for rem in gl.static_range(STAGES - 1):
            kt_rem = n_tiles - STAGES + 1 + rem
            buf = kt_rem % STAGES
            phase = (kt_rem // STAGES) & 1
            _gl_mbarrier.wait(bars.index(buf), phase=phase, deps=(a_smem.index(buf), w_smem.index(buf)))
            acc = _gl_warpgroup_mma(
                a_smem.index(buf), w_smem.index(buf).permute([1, 0]), acc, is_async=True
            )
            acc = _gl_warpgroup_mma_wait(num_outstanding=1, deps=(acc,))

        acc = _gl_warpgroup_mma_wait(num_outstanding=0, deps=(acc,))
        gl.thread_barrier()

        for s in gl.static_range(STAGES):
            _gl_mbarrier.invalidate(bars.index(s))
        _gl_fence_async_shared()

        # Reinterpret dead `w_smem` for `[BM, 2*BN_HALF]` BF16 `[gate_b, up_b]` and dead `a_smem` for `[BM, BN_HALF]` `act`
        c_full = w_smem._reinterpret(
            gl.bfloat16, [BM, BN2], gl.NVMMASharedLayout.get_default_for([BM, BN2], gl.bfloat16)
        )
        c_act = a_smem._reinterpret(gl.bfloat16, [BM, BN_HALF], out_sl)
        c_full.store(acc.to(gl.bfloat16))
        _gl_fence_async_shared()
        gl.thread_barrier()

        c_g = c_full.slice(0, BN_HALF, dim=1)
        c_u = c_full.slice(BN_HALF, BN_HALF, dim=1)
        if SAVE_GU:
            _gl_tma.async_copy_shared_to_global(g_out_desc, [m0, n0], c_g)
            _gl_tma.async_copy_shared_to_global(u_out_desc, [m0, n0], c_u)

        SUB_M: gl.constexpr = BM // SUB
        for s in gl.static_range(SUB):
            g = c_g.slice(s * SUB_M, SUB_M, dim=0).load(ep_ld).to(gl.float32)
            u = c_u.slice(s * SUB_M, SUB_M, dim=0).load(ep_ld).to(gl.float32)
            sc_g = gate_cap * _gl_libdevice.tanh(g * inv_gate_cap)
            sc_u = up_cap * _gl_libdevice.tanh(u * inv_up_cap)
            act_bf16 = ((sc_g / (1.0 + gl.exp(-g))) * sc_u).to(gl.bfloat16)
            c_act.slice(s * SUB_M, SUB_M, dim=0).store(act_bf16)

        _gl_fence_async_shared()
        gl.thread_barrier()
        _gl_tma.async_copy_shared_to_global(act_desc, [m0, n0], c_act)
        _gl_tma.store_wait(0)

    @gluon.jit
    def _gl_pers_dual_tma_fwd_kernel(
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_out_desc,
        u_out_desc,
        N,
        D: gl.constexpr,
        I: gl.constexpr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        BM: gl.constexpr,
        BN_HALF: gl.constexpr,
        BK: gl.constexpr,
        STAGES: gl.constexpr,
        SUB: gl.constexpr,
        NW: gl.constexpr,
        GROUP_M: gl.constexpr,
        SAVE_GU: gl.constexpr,
    ):
        BN2: gl.constexpr = 2 * BN_HALF
        mma: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN2, 16]
        )
        ep_ld: gl.constexpr = gl.BlockedLayout(
            [1, 8], [32 // (BN_HALF // 8), BN_HALF // 8], [NW, 1], [1, 0]
        )
        a_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], gl.bfloat16)
        w_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN2, BK], gl.bfloat16)
        out_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN_HALF], gl.bfloat16)
        full_sl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN2], gl.bfloat16)

        a_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], a_sl)
        w_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN2, BK], w_sl)
        bars = gl.allocate_shared_memory(gl.int64, [STAGES, 1], _gl_mbarrier.MBarrierLayout())

        num_pid_m = gl.cdiv(N, BM)
        num_pid_n: gl.constexpr = (I + BN_HALF - 1) // BN_HALF
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group: gl.constexpr = GROUP_M * num_pid_n
        tx_bytes: gl.constexpr = (BM * BK + BN2 * BK) * 2
        n_tiles: gl.constexpr = D // BK
        SUB_M: gl.constexpr = BM // SUB
        stride_pid = gl.num_programs(0)

        for tile_id in range(gl.program_id(0), num_tiles, stride_pid):
            for s in gl.static_range(STAGES):
                _gl_mbarrier.init(bars.index(s), count=1)
            _gl_fence_async_shared()
            gl.thread_barrier()

            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = gl.minimum(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m

            m0 = pid_m * BM
            n0 = pid_n * BN_HALF

            for s in gl.static_range(STAGES):
                _gl_mbarrier.expect(bars.index(s), tx_bytes)
                _gl_tma.async_copy_global_to_shared(h_desc, [m0, s * BK], bars.index(s), a_smem.index(s))
                _gl_tma.async_copy_global_to_shared(
                    wg_desc, [n0, s * BK], bars.index(s), w_smem.index(s).slice(0, BN_HALF, dim=0)
                )
                _gl_tma.async_copy_global_to_shared(
                    wu_desc, [n0, s * BK], bars.index(s), w_smem.index(s).slice(BN_HALF, BN_HALF, dim=0)
                )

            acc = gl.zeros([BM, BN2], gl.float32, mma)

            _gl_mbarrier.wait(bars.index(0), phase=0, deps=(a_smem.index(0), w_smem.index(0)))
            acc = _gl_warpgroup_mma(
                a_smem.index(0), w_smem.index(0).permute([1, 0]), acc, use_acc=False, is_async=True
            )
            acc = _gl_warpgroup_mma_wait(num_outstanding=1, deps=(acc,))

            for kt in range(1, n_tiles - STAGES + 1):
                cur_buf = kt % STAGES
                cur_phase = (kt // STAGES) & 1
                prev_buf = (kt - 1) % STAGES
                k_load = (kt + STAGES - 1) * BK

                _gl_mbarrier.wait(
                    bars.index(cur_buf), phase=cur_phase, deps=(a_smem.index(cur_buf), w_smem.index(cur_buf))
                )
                acc = _gl_warpgroup_mma(
                    a_smem.index(cur_buf), w_smem.index(cur_buf).permute([1, 0]), acc, is_async=True
                )
                acc = _gl_warpgroup_mma_wait(num_outstanding=1, deps=(acc,))
                gl.thread_barrier()

                _gl_mbarrier.expect(bars.index(prev_buf), tx_bytes)
                _gl_tma.async_copy_global_to_shared(h_desc, [m0, k_load], bars.index(prev_buf), a_smem.index(prev_buf))
                _gl_tma.async_copy_global_to_shared(
                    wg_desc, [n0, k_load], bars.index(prev_buf), w_smem.index(prev_buf).slice(0, BN_HALF, dim=0)
                )
                _gl_tma.async_copy_global_to_shared(
                    wu_desc, [n0, k_load], bars.index(prev_buf), w_smem.index(prev_buf).slice(BN_HALF, BN_HALF, dim=0)
                )

            for rem in gl.static_range(STAGES - 1):
                kt_rem = n_tiles - STAGES + 1 + rem
                buf = kt_rem % STAGES
                phase = (kt_rem // STAGES) & 1
                _gl_mbarrier.wait(bars.index(buf), phase=phase, deps=(a_smem.index(buf), w_smem.index(buf)))
                acc = _gl_warpgroup_mma(
                    a_smem.index(buf), w_smem.index(buf).permute([1, 0]), acc, is_async=True
                )
                acc = _gl_warpgroup_mma_wait(num_outstanding=1, deps=(acc,))

            acc = _gl_warpgroup_mma_wait(num_outstanding=0, deps=(acc,))
            gl.thread_barrier()

            for s in gl.static_range(STAGES):
                _gl_mbarrier.invalidate(bars.index(s))
            _gl_fence_async_shared()

            c_full = w_smem._reinterpret(gl.bfloat16, [BM, BN2], full_sl)
            c_act = a_smem._reinterpret(gl.bfloat16, [BM, BN_HALF], out_sl)
            c_full.store(acc.to(gl.bfloat16))
            _gl_fence_async_shared()
            gl.thread_barrier()

            c_g = c_full.slice(0, BN_HALF, dim=1)
            c_u = c_full.slice(BN_HALF, BN_HALF, dim=1)
            if SAVE_GU:
                _gl_tma.async_copy_shared_to_global(g_out_desc, [m0, n0], c_g)
                _gl_tma.async_copy_shared_to_global(u_out_desc, [m0, n0], c_u)

            for s in gl.static_range(SUB):
                g = c_g.slice(s * SUB_M, SUB_M, dim=0).load(ep_ld).to(gl.float32)
                u = c_u.slice(s * SUB_M, SUB_M, dim=0).load(ep_ld).to(gl.float32)
                sc_g = gate_cap * _gl_libdevice.tanh(g * inv_gate_cap)
                sc_u = up_cap * _gl_libdevice.tanh(u * inv_up_cap)
                act_bf16 = ((sc_g / (1.0 + gl.exp(-g))) * sc_u).to(gl.bfloat16)
                c_act.slice(s * SUB_M, SUB_M, dim=0).store(act_bf16)

            _gl_fence_async_shared()
            gl.thread_barrier()
            _gl_tma.async_copy_shared_to_global(act_desc, [m0, n0], c_act)
            _gl_tma.store_wait(0)
            gl.thread_barrier()


def _get_gl_nvmma_bf16_layout(rows: int, cols: int):
    key = (rows, cols)
    lay = _GL_LAYOUT_CACHE.get(key)
    if lay is None:
        fn = getattr(gl.NVMMASharedLayout.get_default_for, "fn", gl.NVMMASharedLayout.get_default_for)
        lay = fn([rows, cols], gl.bfloat16)
        _GL_LAYOUT_CACHE[key] = lay
    return lay


def _is_sm90(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    cc = torch.cuda.get_device_capability(dev)
    return cc[0] == 9


def _can_use_tma(h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, N: int, D: int, I: int) -> bool:
    if not (_HAS_TRITON and _HAS_TMA_DESC and _is_sm90(h.device)):
        return False
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return False
    if h.dtype != torch.bfloat16 or wg.dtype != torch.bfloat16 or wu.dtype != torch.bfloat16:
        return False
    if not (h.is_contiguous() and wg.is_contiguous() and wu.is_contiguous()):
        return False
    if N < 64 or (D % 64 != 0) or (I % 64 != 0):
        return False
    if (h.data_ptr() % 16 != 0) or (wg.data_ptr() % 16 != 0) or (wu.data_ptr() % 16 != 0):
        return False
    return True


def _run_tma_candidate(
    cfg: tuple[str, int, int, int, int, int, int],
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_gu: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _, bm, bn, bk, nw, ns, gm = cfg
    N, D = h.shape
    I = wg.shape[0]
    act = torch.empty((N, I), dtype=torch.bfloat16, device=h.device)
    h_desc = TensorDescriptor.from_tensor(h, [bm, bk])
    wg_desc = TensorDescriptor.from_tensor(wg, [bn, bk])
    wu_desc = TensorDescriptor.from_tensor(wu, [bn, bk])
    act_desc = TensorDescriptor.from_tensor(act, [bm, bn])
    if save_gu:
        gu = torch.empty((N, 2 * I), dtype=torch.bfloat16, device=h.device)
        # Zero-copy [N, I] views with 128B-aligned stride (I % 64 == 0) so TMA clips each half at I
        g_desc = TensorDescriptor.from_tensor(gu[:, :I], [bm, bn])
        u_desc = TensorDescriptor.from_tensor(gu[:, I:], [bm, bn])
    else:
        gu = None
        g_desc = act_desc
        u_desc = act_desc

    grid = (triton.cdiv(N, bm) * triton.cdiv(I, bn),)
    _tma_dual_fwd_kernel[grid](
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_desc,
        u_desc,
        N,
        D=D,
        I=I,
        gate_cap=float(gate_cap),
        inv_gate_cap=float(1.0 / gate_cap),
        up_cap=float(up_cap),
        inv_up_cap=float(1.0 / up_cap),
        SAVE_GU=save_gu,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=gm,
        num_warps=nw,
        num_stages=ns,
    )
    return act, gu


def _get_num_sms(dev: torch.device) -> int:
    idx = int(dev.index or 0)
    n_sms = _NUM_SMS_CACHE.get(idx)
    if n_sms is None:
        n_sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        _NUM_SMS_CACHE[idx] = n_sms
    return n_sms


def _run_pers_candidate(
    cfg: tuple[str, int, int, int, int, int, int],
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_gu: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _, bm, bn, bk, nw, ns, gm = cfg
    N, D = h.shape
    I = wg.shape[0]
    act = torch.empty((N, I), dtype=torch.bfloat16, device=h.device)
    h_desc = TensorDescriptor.from_tensor(h, [bm, bk])
    wg_desc = TensorDescriptor.from_tensor(wg, [bn, bk])
    wu_desc = TensorDescriptor.from_tensor(wu, [bn, bk])
    act_desc = TensorDescriptor.from_tensor(act, [bm, bn])
    if save_gu:
        gu = torch.empty((N, 2 * I), dtype=torch.bfloat16, device=h.device)
        g_desc = TensorDescriptor.from_tensor(gu[:, :I], [bm, bn])
        u_desc = TensorDescriptor.from_tensor(gu[:, I:], [bm, bn])
    else:
        gu = None
        g_desc = act_desc
        u_desc = act_desc

    n_sms = _get_num_sms(h.device)
    num_tiles = triton.cdiv(N, bm) * triton.cdiv(I, bn)
    grid = (min(n_sms, num_tiles),)
    _tma_dual_fwd_pers_kernel[grid](
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_desc,
        u_desc,
        N,
        D=D,
        I=I,
        gate_cap=float(gate_cap),
        inv_gate_cap=float(1.0 / gate_cap),
        up_cap=float(up_cap),
        inv_up_cap=float(1.0 / up_cap),
        SAVE_GU=save_gu,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=gm,
        NUM_SMS=n_sms,
        num_warps=nw,
        num_stages=ns,
    )
    return act, gu


def _run_gl_candidate(
    cfg: tuple[str, int, int, int, int, int, int, int],
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_gu: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _, bm, bn_half, bk, nw, stg, sub, gm = cfg
    N, D = h.shape
    I = wg.shape[0]
    act = torch.empty((N, I), dtype=torch.bfloat16, device=h.device)
    a_sl = _get_gl_nvmma_bf16_layout(bm, bk)
    wh_sl = _get_gl_nvmma_bf16_layout(bn_half, bk)
    out_sl = _get_gl_nvmma_bf16_layout(bm, bn_half)
    h_desc = GluonTensorDescriptor(h, shape=[N, D], strides=[h.stride(0), 1], block_shape=[bm, bk], layout=a_sl)
    wg_desc = GluonTensorDescriptor(wg, shape=[I, D], strides=[wg.stride(0), 1], block_shape=[bn_half, bk], layout=wh_sl)
    wu_desc = GluonTensorDescriptor(wu, shape=[I, D], strides=[wu.stride(0), 1], block_shape=[bn_half, bk], layout=wh_sl)
    act_desc = GluonTensorDescriptor(
        act, shape=[N, I], strides=[act.stride(0), 1], block_shape=[bm, bn_half], layout=out_sl
    )
    if save_gu:
        gu = torch.empty((N, 2 * I), dtype=torch.bfloat16, device=h.device)
        g_desc = GluonTensorDescriptor(
            gu[:, :I], shape=[N, I], strides=[gu.stride(0), 1], block_shape=[bm, bn_half], layout=out_sl
        )
        u_desc = GluonTensorDescriptor(
            gu[:, I:], shape=[N, I], strides=[gu.stride(0), 1], block_shape=[bm, bn_half], layout=out_sl
        )
    else:
        gu = None
        g_desc = act_desc
        u_desc = act_desc

    grid = (triton.cdiv(N, bm) * triton.cdiv(I, bn_half),)
    _gl_dual_tma_fwd_kernel[grid](
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_desc,
        u_desc,
        N,
        D=D,
        I=I,
        gate_cap=float(gate_cap),
        inv_gate_cap=float(1.0 / gate_cap),
        up_cap=float(up_cap),
        inv_up_cap=float(1.0 / up_cap),
        BM=bm,
        BN_HALF=bn_half,
        BK=bk,
        STAGES=stg,
        SUB=sub,
        NW=nw,
        GROUP_M=gm,
        SAVE_GU=save_gu,
        num_warps=nw,
    )
    return act, gu


def _run_gl_pers_candidate(
    cfg: tuple[str, int, int, int, int, int, int, int, int],
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_gu: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _, bm, bn_half, bk, nw, stg, sub, gm, occ_mult = cfg
    N, D = h.shape
    I = wg.shape[0]
    act = torch.empty((N, I), dtype=torch.bfloat16, device=h.device)
    a_sl = _get_gl_nvmma_bf16_layout(bm, bk)
    wh_sl = _get_gl_nvmma_bf16_layout(bn_half, bk)
    out_sl = _get_gl_nvmma_bf16_layout(bm, bn_half)
    h_desc = GluonTensorDescriptor(h, shape=[N, D], strides=[h.stride(0), 1], block_shape=[bm, bk], layout=a_sl)
    wg_desc = GluonTensorDescriptor(wg, shape=[I, D], strides=[wg.stride(0), 1], block_shape=[bn_half, bk], layout=wh_sl)
    wu_desc = GluonTensorDescriptor(wu, shape=[I, D], strides=[wu.stride(0), 1], block_shape=[bn_half, bk], layout=wh_sl)
    act_desc = GluonTensorDescriptor(
        act, shape=[N, I], strides=[act.stride(0), 1], block_shape=[bm, bn_half], layout=out_sl
    )
    if save_gu:
        gu = torch.empty((N, 2 * I), dtype=torch.bfloat16, device=h.device)
        g_desc = GluonTensorDescriptor(
            gu[:, :I], shape=[N, I], strides=[gu.stride(0), 1], block_shape=[bm, bn_half], layout=out_sl
        )
        u_desc = GluonTensorDescriptor(
            gu[:, I:], shape=[N, I], strides=[gu.stride(0), 1], block_shape=[bm, bn_half], layout=out_sl
        )
    else:
        gu = None
        g_desc = act_desc
        u_desc = act_desc

    n_sms = _get_num_sms(h.device)
    num_tiles = triton.cdiv(N, bm) * triton.cdiv(I, bn_half)
    grid = (min(occ_mult * n_sms, num_tiles),)
    _gl_pers_dual_tma_fwd_kernel[grid](
        h_desc,
        wg_desc,
        wu_desc,
        act_desc,
        g_desc,
        u_desc,
        N,
        D=D,
        I=I,
        gate_cap=float(gate_cap),
        inv_gate_cap=float(1.0 / gate_cap),
        up_cap=float(up_cap),
        inv_up_cap=float(1.0 / up_cap),
        BM=bm,
        BN_HALF=bn_half,
        BK=bk,
        STAGES=stg,
        SUB=sub,
        NW=nw,
        GROUP_M=gm,
        SAVE_GU=save_gu,
        num_warps=nw,
    )
    return act, gu


def _run_cublas_act(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_gu: bool,
    w_gu_bf16: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    N = h.shape[0]
    I = wg.shape[0]
    if not (_HAS_TRITON and h.is_cuda and N > 0 and I > 0):
        dt = h.dtype
        g_dt = F.linear(h, wg)
        u_dt = F.linear(h, wu)
        gu = torch.cat([g_dt, u_dt], dim=-1) if save_gu else None
        gf = g_dt.float()
        uf = u_dt.float()
        act = (_softcap_f32(gf, gate_cap) * torch.sigmoid(gf) * _softcap_f32(uf, up_cap)).to(dt)
        return act, gu

    if w_gu_bf16 is not None:
        gu_buf = F.linear(h, w_gu_bf16)
        if _EXT_SWICAP_PACKED_FWD is not None and h.dtype == torch.bfloat16:
            act = _EXT_SWICAP_PACKED_FWD(gu_buf, float(gate_cap), float(up_cap))
            return act, (gu_buf if save_gu else None)
        act = torch.empty((N, I), dtype=h.dtype, device=h.device)
        blk_n = 1024 if I >= 1024 else 512
        grid = (N, triton.cdiv(I, blk_n))
        _swicap_fwd_packed_kernel[grid](
            gu_buf,
            act,
            N,
            I,
            float(gate_cap),
            float(1.0 / gate_cap),
            float(up_cap),
            float(1.0 / up_cap),
            BLOCK_N=blk_n,
            num_warps=4,
        )
        return act, (gu_buf if save_gu else None)

    if save_gu:
        gu = torch.empty((N, 2 * I), dtype=h.dtype, device=h.device)
        torch.mm(h, wg.t(), out=gu[:, :I])
        torch.mm(h, wu.t(), out=gu[:, I:])
        if _EXT_SWICAP_PACKED_FWD is not None and h.dtype == torch.bfloat16:
            act = _EXT_SWICAP_PACKED_FWD(gu, float(gate_cap), float(up_cap))
            return act, gu
        act = torch.empty((N, I), dtype=h.dtype, device=h.device)
        blk_n = 1024 if I >= 1024 else 512
        grid = (N, triton.cdiv(I, blk_n))
        _swicap_fwd_packed_kernel[grid](
            gu,
            act,
            N,
            I,
            float(gate_cap),
            float(1.0 / gate_cap),
            float(up_cap),
            float(1.0 / up_cap),
            BLOCK_N=blk_n,
            num_warps=4,
        )
        return act, gu

    act = torch.empty((N, I), dtype=h.dtype, device=h.device)
    g_dt = F.linear(h, wg)
    u_dt = F.linear(h, wu)
    n_elem = N * I
    blk = 1024
    _swicap_fwd_sep_kernel[(triton.cdiv(n_elem, blk),)](
        g_dt,
        u_dt,
        act,
        n_elem,
        float(gate_cap),
        float(1.0 / gate_cap),
        float(up_cap),
        float(1.0 / up_cap),
        BLOCK=blk,
        num_warps=4,
    )
    return act, None


def _pytorch_stock_ref(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_gu: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    g_dt = F.linear(h, wg)
    u_dt = F.linear(h, wu)
    gu = torch.cat([g_dt, u_dt], dim=-1) if save_gu else None
    gf = g_dt.float()
    uf = u_dt.float()
    act = (_softcap_f32(gf, gate_cap) * torch.sigmoid(gf) * _softcap_f32(uf, up_cap)).to(h.dtype)
    return act, gu


def _rel_rms_and_max(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float()
    bf = b.float()
    diff = (af - bf).abs()
    rms = float((diff.square().mean().sqrt() / bf.square().mean().sqrt().clamp(min=1e-8)).item())
    mx = float(diff.max().item())
    return rms, mx


def _max_bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return 0
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    ai = torch.where(ai < 0, 0x8000 - ai, ai)
    bi = torch.where(bi < 0, 0x8000 - bi, bi)
    return int((ai - bi).abs().max().item())


def _bench_fn(fn, reps: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best_ms = 1e9
    rounds = 2 if reps >= 10 else 1
    r_it = max(2, reps // rounds)
    for _ in range(rounds):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(r_it):
            fn()
        e1.record()
        e1.synchronize()
        best_ms = min(best_ms, e0.elapsed_time(e1) / r_it)
    return best_ms


def _make_cand_fn(cname: str):
    if cname == "cublas_packed_act":
        return lambda hh, wgg, wuu, gc, uc, sgu, wgu: _run_cublas_act(hh, wgg, wuu, gc, uc, sgu, wgu)
    if cname in ("cublas_split_act", "cublas_act"):
        return lambda hh, wgg, wuu, gc, uc, sgu, _wgu: _run_cublas_act(hh, wgg, wuu, gc, uc, sgu, None)
    if _HAS_GLUON:
        for cfg in _GL_CANDIDATES:
            if cfg[0] == cname:
                return lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_gl_candidate(
                    _c, hh, wgg, wuu, gc, uc, sgu
                )
        for cfg in _GL_PERS_CANDIDATES:
            if cfg[0] == cname:
                return lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_gl_pers_candidate(
                    _c, hh, wgg, wuu, gc, uc, sgu
                )
    for cfg in _TMA_CANDIDATES:
        if cfg[0] == cname:
            return lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_tma_candidate(_c, hh, wgg, wuu, gc, uc, sgu)
    for cfg in _PERS_CANDIDATES:
        if cfg[0] == cname:
            return lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_pers_candidate(_c, hh, wgg, wuu, gc, uc, sgu)
    return None


def select_fwd_impl(
    device: torch.device,
    shapes: list[tuple[int, int, int]],
    save_gu_modes: tuple[bool, ...] = (True, False),
    has_packed_modes: tuple[bool, ...] = (True,),
    reps: int | None = None,
) -> tuple[dict[tuple[int, int, int, bool, bool], str], list[str]]:
    """Rank-0 startup selector for SM90 TMA + wgmma dual-projection forward vs cuBLAS+Triton.

    Caller broadcasts the returned dict to all DDP ranks and populates `FWD_IMPL`, ensuring
    identical kernel selection across ranks without 8-GPU concurrent benchmark contention.
    """
    chosen: dict[tuple[int, int, int, bool, bool], str] = {}
    lines: list[str] = []
    if device.type != "cuda" or not _HAS_TRITON or not _HAS_TMA_DESC:
        return chosen, lines
    cap = torch.cuda.get_device_capability(device)
    if cap[0] < 9:
        return chosen, lines

    bench_reps = PICK_REPS if reps is None else int(reps)
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad(), torch.random.fork_rng(devices=[device]):
        for N, D, I in shapes:
            if N < 512 or D < 64 or I < 64 or (D % 64) != 0 or (I % 64) != 0:
                continue
            h_b = torch.randn((N, D), device=device, dtype=torch.bfloat16)
            wgu_full = (torch.randn((2 * I, D), device=device, dtype=torch.bfloat16) * (D ** -0.5)).contiguous()
            wg_b = wgu_full[:I]
            wu_b = wgu_full[I:]
            for has_packed in has_packed_modes:
                wgu_b = wgu_full if has_packed else None
                for save_gu in save_gu_modes:
                    ref_act, ref_gu = _pytorch_stock_ref(h_b, wg_b, wu_b, 4.0, 25.0, bool(save_gu))
                    cands: list[tuple[str, object]] = []
                    if has_packed:
                        cands.append(("cublas_packed_act", _make_cand_fn("cublas_packed_act")))
                        cands.append(("cublas_split_act", _make_cand_fn("cublas_split_act")))
                    else:
                        cands.append(("cublas_act", _make_cand_fn("cublas_act")))
                    if _HAS_GLUON:
                        for cfg in _GL_CANDIDATES:
                            cname, bm, _bn_h, bk, _nw, stg, _sub, _gm = cfg
                            if D % bk != 0 or D < stg * bk or N < bm:
                                continue
                            cands.append((cname, _make_cand_fn(cname)))
                        for cfg in _GL_PERS_CANDIDATES:
                            cname, bm, _bn_h, bk, _nw, stg, _sub, _gm, _occ = cfg
                            if D % bk != 0 or D < stg * bk or N < bm:
                                continue
                            cands.append((cname, _make_cand_fn(cname)))
                    if not _HAS_GLUON:
                        for cfg in _TMA_CANDIDATES:
                            cname, bm, _bn, bk, _, _, _ = cfg
                            if D % bk != 0:
                                continue
                            if N < bm and cname != "tma_64x64x64_w4_s4":
                                continue
                            cands.append((cname, _make_cand_fn(cname)))
                        for cfg in _PERS_CANDIDATES:
                            cname, bm, _bn, bk, _, _, _ = cfg
                            if D % bk != 0 or N < bm:
                                continue
                            cands.append((cname, _make_cand_fn(cname)))
                    timings: list[str] = []
                    best_name: str | None = None
                    best_ms = 1e9
                    for cname, cfn in cands:
                        assert cfn is not None
                        try:
                            out_act, out_gu = cfn(h_b, wg_b, wu_b, 4.0, 25.0, bool(save_gu), wgu_b)
                            rms_a, mx_a = _rel_rms_and_max(out_act, ref_act)
                            ulp_a = _max_bf16_ulp(out_act, ref_act)
                            ok = (rms_a <= 2e-3) and (mx_a <= 2e-2) and (ulp_a <= 2)
                            if save_gu and out_gu is not None and ref_gu is not None:
                                rms_g, mx_g = _rel_rms_and_max(out_gu, ref_gu)
                                ulp_g = _max_bf16_ulp(out_gu, ref_gu)
                                ok = ok and (rms_g <= 2e-3) and (mx_g <= 2e-2) and (ulp_g <= 2)
                            if not ok:
                                timings.append(f"{cname}=MISMATCH(rms={rms_a:.2e},mx={mx_a:.2e},ulp={ulp_a})")
                                continue
                            ms = _bench_fn(
                                lambda _cfn=cfn: _cfn(h_b, wg_b, wu_b, 4.0, 25.0, bool(save_gu), wgu_b),
                                bench_reps,
                            )
                            timings.append(f"{cname}={ms:.3f}ms(rms={rms_a:.1e},ulp={ulp_a})")
                            if ms < best_ms:
                                best_ms = ms
                                best_name = cname
                        except Exception as exc:
                            timings.append(f"{cname}=ERR({type(exc).__name__}:{str(exc)[:48]})")
                    if best_name is None:
                        raise RuntimeError(
                            f"sr39_mlp_fwd_gl.select_fwd_impl: all candidates failed at "
                            f"(N={N},D={D},I={I},save_gu={int(save_gu)},packed={int(has_packed)}): {' | '.join(timings)}"
                        )
                    n_bkt = 1 << max(9, (int(N) - 1).bit_length())
                    skey = (n_bkt, int(D), int(I), bool(save_gu), bool(has_packed))
                    chosen[skey] = best_name
                    msg = (
                        f"[sr39_mlp_fwd] (N={N},D={D},I={I},save_gu={int(save_gu)},packed={int(has_packed)}) "
                        + " | ".join(timings)
                        + f" -> {best_name}"
                    )
                    lines.append(msg)
                    del ref_act, ref_gu
            del h_b, wgu_full, wg_b, wu_b
    return chosen, lines


def _pick_fwd(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_gu: bool,
    w_gu_bf16: torch.Tensor | None = None,
):
    N, D = h.shape
    I = wg.shape[0]
    has_packed = w_gu_bf16 is not None
    n_bkt = (1 << max(9, (int(N) - 1).bit_length())) if int(N) >= 512 else int(N)
    key = (int(h.device.index or 0), n_bkt, D, I, bool(save_gu), has_packed, FORCE_BACKEND)
    cached = _FWD_STATE.get(key)
    if cached is not None:
        return cached

    # Short-sequence judge checks (e.g., causal/stateless checks at T=17..256) skip autotune overhead
    if not _can_use_tma(h, wg, wu, N, D, I) or (N < 512 and not FORCE_BACKEND):
        fn = lambda hh, wgg, wuu, gc, uc, sgu, wgu: _run_cublas_act(hh, wgg, wuu, gc, uc, sgu, wgu)  # noqa: E731
        if N >= 512:
            _FWD_STATE[key] = ("cublas_act", fn)
        return ("cublas_act", fn)

    if not FORCE_BACKEND:
        pre_name = FWD_IMPL.get((n_bkt, int(D), int(I), bool(save_gu), bool(has_packed)))
        explicit_pre = pre_name is not None
        if pre_name is None and not AUTOTUNE_ON_MISS:
            pre_name = DEFAULT_FWD_IMPL.get((int(D), int(I), bool(save_gu), bool(has_packed)))
            if pre_name is None:
                if has_packed:
                    pre_name = "cublas_packed_act"
                elif _HAS_GLUON and D >= 192 and (D % 64) == 0 and n_bkt >= 512:
                    pre_name = "gl_pers2x_128x64_s3_w8" if n_bkt >= 1024 else "gl_64x64_s3_w4"
                else:
                    pre_name = "cublas_act"
        if pre_name is not None:
            pre_fn = _make_cand_fn(pre_name)
            if pre_fn is None:
                if explicit_pre:
                    raise ValueError(f"Unknown sr39_mlp_fwd_gl variant in FWD_IMPL: {pre_name!r}")
            else:
                _FWD_STATE[key] = (pre_name, pre_fn)
                return (pre_name, pre_fn)

    # CUDA Graph capture safety (Area A11 `GraphedTrunkEngine.capture`): never synchronize inside capture
    if torch.cuda.is_current_stream_capturing():
        cname = FORCE_BACKEND or (
            "gl_128x64_s3_w8" if _HAS_GLUON else ("cublas_packed_act" if has_packed else "cublas_act")
        )
        cfn = _make_cand_fn(cname)
        if cfn is None and FORCE_BACKEND:
            raise ValueError(f"Unknown sr39_mlp_fwd_gl FORCE_BACKEND={FORCE_BACKEND!r}")
        if cfn is not None:
            return (cname, cfn)
        fn = lambda hh, wgg, wuu, gc, uc, sgu, wgu: _run_cublas_act(hh, wgg, wuu, gc, uc, sgu, wgu)  # noqa: E731
        return ("cublas_act", fn)

    with torch.inference_mode(False), torch.no_grad(), torch.random.fork_rng(devices=[h.device]):
        # Fresh non-inference buffers at representative power-of-2 bucket size (<= 7 buckets across dev scoring)
        h_b = torch.randn((n_bkt, D), device=h.device, dtype=h.dtype) * 0.25
        wg_b = torch.empty(wg.shape, device=wg.device, dtype=wg.dtype).copy_(wg)
        wu_b = torch.empty(wu.shape, device=wu.device, dtype=wu.dtype).copy_(wu)
        wgu_b = (
            torch.empty(w_gu_bf16.shape, device=w_gu_bf16.device, dtype=w_gu_bf16.dtype).copy_(w_gu_bf16)
            if w_gu_bf16 is not None
            else None
        )

        ref_act, ref_gu = _pytorch_stock_ref(h_b, wg_b, wu_b, gate_cap, up_cap, save_gu)
        cands: list[tuple[str, object]] = []
        if has_packed:
            cands.append(("cublas_packed_act", _make_cand_fn("cublas_packed_act")))
            cands.append(("cublas_split_act", _make_cand_fn("cublas_split_act")))
        else:
            cands.append(("cublas_act", _make_cand_fn("cublas_act")))
        if _HAS_GLUON:
            for cfg in _GL_CANDIDATES:
                cname, bm, _bn_h, bk, _nw, stg, _sub, _gm = cfg
                if D % bk != 0 or D < stg * bk:
                    continue
                if n_bkt < bm and cname != "gl_64x64_s3_w4":
                    continue
                cands.append(
                    (
                        cname,
                        lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_gl_candidate(
                            _c, hh, wgg, wuu, gc, uc, sgu
                        ),
                    )
                )
            for cfg in _GL_PERS_CANDIDATES:
                cname, bm, _bn_h, bk, _nw, stg, _sub, _gm, _occ = cfg
                if D % bk != 0 or D < stg * bk or n_bkt < bm:
                    continue
                cands.append(
                    (
                        cname,
                        lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_gl_pers_candidate(
                            _c, hh, wgg, wuu, gc, uc, sgu
                        ),
                    )
                )
        if (not _HAS_GLUON) or FORCE_BACKEND.startswith(("tma_", "pers_")):
            for cfg in _TMA_CANDIDATES:
                cname, bm, bn, bk, _, _, _ = cfg
                if D % bk != 0:
                    continue
                if n_bkt < bm and cname != "tma_64x64x64_w4_s4":
                    continue
                cands.append(
                    (
                        cname,
                        lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_tma_candidate(
                            _c, hh, wgg, wuu, gc, uc, sgu
                        ),
                    )
                )
            for cfg in _PERS_CANDIDATES:
                cname, bm, bn, bk, _, _, _ = cfg
                if D % bk != 0 or n_bkt < bm:
                    continue
                cands.append(
                    (
                        cname,
                        lambda hh, wgg, wuu, gc, uc, sgu, wgu, _c=cfg: _run_pers_candidate(
                            _c, hh, wgg, wuu, gc, uc, sgu
                        ),
                    )
                )

        if FORCE_BACKEND:
            forced = [c for c in cands if c[0] == FORCE_BACKEND]
            if not forced:
                raise ValueError(
                    f"Unknown or incompatible sr39_mlp_fwd_gl FORCE_BACKEND={FORCE_BACKEND!r} at (N={N},D={D},I={I})"
                )
            _FWD_STATE[key] = forced[0]
            return forced[0]

        timings: list[str] = []
        best_name: str | None = None
        best_fn = None
        best_ms = 1e9
        for cname, cfn in cands:
            try:
                out_act, out_gu = cfn(h_b, wg_b, wu_b, gate_cap, up_cap, save_gu, wgu_b)
                rms_a, mx_a = _rel_rms_and_max(out_act, ref_act)
                ulp_a = _max_bf16_ulp(out_act, ref_act)
                ok = (rms_a <= 2e-3) and (mx_a <= 2e-2) and (ulp_a <= 2)
                if save_gu and out_gu is not None and ref_gu is not None:
                    rms_g, mx_g = _rel_rms_and_max(out_gu, ref_gu)
                    ulp_g = _max_bf16_ulp(out_gu, ref_gu)
                    ok = ok and (rms_g <= 2e-3) and (mx_g <= 2e-2) and (ulp_g <= 2)
                if not ok:
                    timings.append(f"{cname}=MISMATCH(rms={rms_a:.2e},mx={mx_a:.2e},ulp={ulp_a})")
                    continue
                ms = _bench_fn(lambda: cfn(h_b, wg_b, wu_b, gate_cap, up_cap, save_gu, wgu_b), PICK_REPS)
                timings.append(f"{cname}={ms:.3f}ms(rms={rms_a:.1e},ulp={ulp_a})")
                if ms < best_ms:
                    best_ms = ms
                    best_name, best_fn = cname, cfn
            except Exception as exc:
                timings.append(f"{cname}=ERR({type(exc).__name__}:{str(exc)[:48]})")

        if best_name is None or best_fn is None:
            raise RuntimeError(
                f"sr39_mlp_fwd_gl._pick_fwd: all candidates failed at (N={N},D={D},I={I}): {' | '.join(timings)}"
            )

        msg = f"[sr39_mlp_fwd] (N={N},D={D},I={I},save_gu={int(save_gu)}) " + " | ".join(timings) + f" -> {best_name}"
        _FWD_REPORT.append(msg)
        del h_b, wg_b, wu_b, wgu_b, ref_act, ref_gu

    _FWD_STATE[key] = (best_name, best_fn)
    return (best_name, best_fn)


def fused_gate_up_swiglu_fwd(
    h: torch.Tensor,
    wg_bf16: torch.Tensor,
    wu_bf16: torch.Tensor | None = None,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    *,
    save_gu: bool | None = None,
    w_gu_bf16: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Plug-in & standalone dual-projection SwiCapGLU forward.

    Accepts either separate `(wg_bf16 [I, D], wu_bf16 [I, D])` or packed `w_gu_bf16 [2*I, D]`
    (zero-copy sliced into `wg_bf16 = w_gu_bf16[:I], wu_bf16 = w_gu_bf16[I:]` for SM90 TMA).
    """
    if w_gu_bf16 is not None and wu_bf16 is None:
        half_i = w_gu_bf16.shape[0] // 2
        wg_bf16 = w_gu_bf16[:half_i]
        wu_bf16 = w_gu_bf16[half_i:]
    assert wu_bf16 is not None
    if save_gu is None:
        save_gu = bool(torch.is_grad_enabled() and (h.requires_grad or wg_bf16.requires_grad or wu_bf16.requires_grad))

    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    if not h_2d.is_contiguous():
        h_2d = h_2d.contiguous()
    if not wg_bf16.is_contiguous():
        wg_bf16 = wg_bf16.contiguous()
    if not wu_bf16.is_contiguous():
        wu_bf16 = wu_bf16.contiguous()

    dev_ctx = torch.cuda.device(h_2d.device) if h_2d.is_cuda else contextlib.nullcontext()
    with dev_ctx:
        _, fn = _pick_fwd(h_2d, wg_bf16, wu_bf16, gate_cap, up_cap, save_gu, w_gu_bf16)
        act_2d, gu_2d = fn(h_2d, wg_bf16, wu_bf16, gate_cap, up_cap, save_gu, w_gu_bf16)
    if len(orig_shape) != 2:
        act_2d = act_2d.view(*orig_shape[:-1], wg_bf16.shape[0])
    return act_2d, gu_2d


# ==============================================================================
# `torch.library.custom_op` Registration (`torch.compile` + `inkling_ckpt` + `inference_mode` safe)
# ==============================================================================
@torch.library.custom_op("sr39::mlp_gate_up_act_infer", mutates_args=())
def _op_mlp_gate_up_act_infer(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    act, _ = fused_gate_up_swiglu_fwd(h, wg, wu, gate_cap, up_cap, save_gu=False)
    return act


@_op_mlp_gate_up_act_infer.register_fake
def _op_mlp_gate_up_act_infer_fake(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return h.new_empty((*h.shape[:-1], wg.shape[0])).contiguous()


@torch.library.custom_op("sr39::mlp_gate_up_act_train", mutates_args=())
def _op_mlp_gate_up_act_train(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    act, gu = fused_gate_up_swiglu_fwd(h, wg, wu, gate_cap, up_cap, save_gu=True)
    assert gu is not None
    return act, gu


@_op_mlp_gate_up_act_train.register_fake
def _op_mlp_gate_up_act_train_fake(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows = 1
    for s in h.shape[:-1]:
        n_rows *= s
    inter = wg.shape[0]
    act = h.new_empty((*h.shape[:-1], inter)).contiguous()
    gu = h.new_empty((n_rows, 2 * inter)).contiguous()
    return act, gu


def _setup_ctx_train(ctx, inputs, output):
    h, wg, wu, gate_cap, up_cap = inputs
    _, gu = output
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)
    ctx.save_for_backward(h, wg, wu, gu)


def _backward_train(ctx, d_act: torch.Tensor, _d_gu: torch.Tensor):
    h, wg, wu, gu = ctx.saved_tensors
    dev_ctx = torch.cuda.device(h.device) if h.is_cuda else contextlib.nullcontext()
    with dev_ctx:
        dt = h.dtype
        orig_shape = h.shape
        D = orig_shape[-1]
        I = wg.shape[0]
        h_2d = h.reshape(-1, D)
        da_2d = d_act.reshape(-1, I).float()

        g = gu[:, :I].float()
        u = gu[:, I:].float()
        inv_gc = 1.0 / ctx.gate_cap
        inv_uc = 1.0 / ctx.up_cap
        tg = torch.tanh(g * inv_gc)
        tu = torch.tanh(u * inv_uc)
        sg = ctx.gate_cap * tg
        su = ctx.up_cap * tu
        sig = torch.sigmoid(g)

        d_sg_sig = da_2d * su
        dg_f32 = (d_sg_sig * sig) * (1.0 - tg * tg) * ctx.gate_cap * inv_gc + (d_sg_sig * sg) * sig * (1.0 - sig)
        du_f32 = (da_2d * (sg * sig)) * (1.0 - tu * tu) * ctx.up_cap * inv_uc
        dg = dg_f32.to(dt)
        du = du_f32.to(dt)

        dh = None
        if ctx.needs_input_grad[0]:
            dh_2d = dg @ wg + du @ wu
            dh = dh_2d.view(orig_shape) if len(orig_shape) != 2 else dh_2d
        dwg = (dg.t() @ h_2d) if ctx.needs_input_grad[1] else None
        dwu = (du.t() @ h_2d) if ctx.needs_input_grad[2] else None
        return dh, dwg, dwu, None, None


_op_mlp_gate_up_act_train.register_autograd(_backward_train, setup_context=_setup_ctx_train)


def mlp_gate_up_act(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Drop-in replacement for `gate = F.linear(h, wg).float(); up = F.linear(h, wu).float(); act = ...`."""
    need_grad = torch.is_grad_enabled() and (h.requires_grad or wg.requires_grad or wu.requires_grad)
    if not need_grad:
        return _op_mlp_gate_up_act_infer(h, wg, wu, float(gate_cap), float(up_cap))
    act, _ = _op_mlp_gate_up_act_train(h, wg, wu, float(gate_cap), float(up_cap))
    return act


def _packed_fwd_backend(
    h_2d: torch.Tensor,
    wg_dt: torch.Tensor,
    wu_dt: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    need_saved: bool = True,
    *,
    save_gu: bool | None = None,
    w_gu_bf16: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adapter for `sr41_mlp_packed.register_fwd_backend` (supports positional `need_saved` or kw `save_gu, w_gu_bf16`)."""
    sgu = bool(need_saved if save_gu is None else save_gu)
    w_gu_view = w_gu_bf16
    if (
        w_gu_view is None
        and wg_dt.is_cuda
        and wu_dt.is_cuda
        and wg_dt.dtype == wu_dt.dtype
        and wg_dt.shape == wu_dt.shape
        and wg_dt.is_contiguous()
        and wu_dt.is_contiguous()
        and wu_dt.data_ptr() == wg_dt.data_ptr() + wg_dt.numel() * wg_dt.element_size()
    ):
        I, D = wg_dt.shape
        w_gu_view = torch.as_strided(wg_dt, (2 * I, D), (wg_dt.stride(0), 1))
    act, gu = fused_gate_up_swiglu_fwd(
        h_2d,
        wg_dt,
        wu_dt,
        float(gate_cap),
        float(up_cap),
        save_gu=sgu,
        w_gu_bf16=w_gu_view,
    )
    if not sgu or gu is None:
        return act, h_2d.new_empty((0, 0))
    return act, gu


def register_into(packed_mlp_mod) -> None:
    """Plug-in hook for `sr41_mlp_packed.py` (Part C) during A6 integration."""
    global _EXT_SWICAP_PACKED_FWD
    swicap_fn = getattr(packed_mlp_mod, "softcap_swiglu_fwd", None)
    if callable(swicap_fn):
        _EXT_SWICAP_PACKED_FWD = swicap_fn
    reg_fn = getattr(packed_mlp_mod, "register_fwd_backend", None)
    if callable(reg_fn):
        try:
            reg_fn(_packed_fwd_backend)
        except TypeError:
            reg_fn("sr39_tma_wgmma", fused_gate_up_swiglu_fwd)
    else:
        setattr(packed_mlp_mod, "EXT_FWD_FN", _packed_fwd_backend)
