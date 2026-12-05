"""Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm (`sr-38`, Area A5 Part C, v5).

Exact-math replacements for the four pre-attention non-GEMM stages in `_sliding_attn_pre` and `_full_attn_pre`:
  1. `fused_qkv_rel_clip_norm` (plus standalone `fused_q_rel_clip` and `fused_kv_clip_norm`):
     - `q = scaled_l2_clip(q_raw, q_scale, qk_clip)` (`[N, H, HD]`)
     - `rel_states = scaled_l2_clip(rel_raw, rel_scale, rel_clip)` (`[N, H, DR]`)
       (+ optional full-attention `* log_scale[:, None, None]`, preserving exact intermediate BF16 rounding)
     - `k = l2_clip(k_conv, qk_clip)` (`[N, KV, HD]`)
     - `v = unweighted_rms_norm_f32(v_conv, eps).to(dt)` (`[N, KV, HD]`)

v5 SM90 architecture:
  - `@torch.library.triton_op` + `torch.library.wrap_triton` integration for CUDA training & compiled inference:
    Inductor lowers the kernels directly into compiled C++ `cuLaunchKernel` calls (`triton_kernel_wrapper_mutation`
    after `reinplace`), eliminating CPython GIL / `custom_op` callback overhead inside `compile_blocks` and
    `inkling_ckpt` `split_block` (`use_reentrant=False`).
  - Direct 1-launch eager fast path under `torch.inference_mode()` / `torch.no_grad()` when not compiling, with
    runtime `i32` `Q_CTAS` + `@triton.jit(do_not_specialize=["N", "total_kv_rows", "Q_CTAS"])` so all variable tail
    windows `1 <= T <= 32768` in `nanotb.score` share 2 cubins total (zero dynamic-`T` recompilation).
  - Single-launch heterogeneous SM90 forward (`_het_qkv_rel_fwd_kernel`) with uniform scalar `int64` row-base pointer
    arithmetic: `(BM=2, BH=8)` on `HD=64, H%8==0` (`0 B` shmem, `0` `BAR.SYNC`, `LDG.E.128`), `(BM=4, BH=4)` on `H=12`,
    and `(BM=2, BH=4)` on `HD=128` (`40` regs, `12` CTAs/SM = `75%` occupancy).
  - Two-launch heterogeneous SM90 backward (`_het_qkv_rel_bwd_kernel` + L2-resident `_reduce_q_rel_scales_kernel`):
    3D `[BM_Q=2, BH=8, HD=64]` tiling with private in-thread `[BH, HD]` / `[BH, DR]` accumulators eliminates all
    sub-128-bit `.64` and scalar `.U16` global loads/stores on `HD=64` (`LDG=(11,0,3,0)`, `STG=(6,0,2,0)`, `0` `BAR.SYNC`,
    `0 B` shmem, `80` regs = `6` CTAs/SM) while preserving 2D `BM_Q=1, BH=4` (`54-56` regs = `9` CTAs/SM, `0` `BAR.SYNC`)
    on `HD=128`, paired with a `4x`-CTA `(BLOCK_S=64, BLOCK_E=16)` `32xLDG.E.128` scale reduction (`32` regs).
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    triton_op = None
    wrap_triton = None
    _HAS_TRITON = False

_INTERP = os.environ.get("TRITON_INTERPRET") == "1"
_ENABLED = True


def set_enabled(flag: bool) -> None:
    global _ENABLED
    _ENABLED = bool(flag)


def is_enabled() -> bool:
    return _ENABLED


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _use_triton(x: torch.Tensor) -> bool:
    return _ENABLED and _HAS_TRITON and (x.is_cuda or _INTERP) and x.dtype in (torch.bfloat16, torch.float32)


def _use_cuda_triton(x: torch.Tensor) -> bool:
    return _ENABLED and _HAS_TRITON and x.is_cuda and (not _INTERP) and x.dtype in (torch.bfloat16, torch.float32)


def _contig(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous() else x.contiguous()


def _pick_het_fwd_cfg(N: int, H: int, KV: int, HD: int, is_cuda: bool) -> tuple[int, int, int, int, int]:
    """Return `(BM, BH, Q_TILES, MKV, KV_TILES)` for `_het_qkv_rel_fwd_kernel` (`num_warps=4`).

    Constant wrt `N` on CUDA so variable tail lengths `1 <= T <= 32768` in `nanotb.score` compile 2 cubins total.
    """
    if HD <= 64 and H >= 8 and (H % 8 == 0):
        bm, bh, q_tiles_cuda = 2, 8, 8
    else:
        bh = 1 if H <= 1 else (2 if H == 2 else 4)
        bm = 4 if HD <= 64 else (2 if HD == 128 else 1)
        q_tiles_cuda = 4 if HD <= 64 else 8
    mkv = 16 if HD <= 64 else (8 if HD == 128 else 4)

    if (not is_cuda) or _INTERP:
        return bm, bh, 1, mkv, 1

    return bm, bh, q_tiles_cuda, mkv, 4


def _pick_het_bwd_cfg(N: int, H: int, KV: int, HD: int, is_cuda: bool) -> tuple[int, int, int, int, int]:
    """Return `(BM_Q, BH, Q_TILES, MKV, KV_TILES)` for `_het_qkv_rel_bwd_kernel` (`num_warps=4`)."""
    if HD <= 64 and H >= 8:
        bm_q, bh = 2, 8
    elif H >= 4:
        bm_q, bh = 1, 4
    elif H == 2:
        bm_q, bh = 1, 2
    else:
        bm_q, bh = 1, 1
    mkv = 16 if HD <= 64 else (8 if HD == 128 else 4)

    if (not is_cuda) or _INTERP:
        raw_t = max(1, (min(max(1, N), 4) + bm_q - 1) // bm_q)
        q_tiles = 1 if raw_t <= 1 else (1 << (raw_t - 1).bit_length())
        return bm_q, bh, q_tiles, mkv, 1

    if N <= 2048:
        raw_rows = min(max(bm_q, N), 8)
        rows_q = bm_q if raw_rows <= bm_q else (1 << (raw_rows - 1).bit_length())
    else:
        target_splits = 1024
        raw_rows = max(4 * bm_q, (N + target_splits - 1) // target_splits)
        rows_q = 1 << (raw_rows - 1).bit_length()

    q_tiles = max(1, rows_q // bm_q)
    total_kv = max(1, N * KV)
    kv_tiles = 1 if total_kv <= 4 * mkv else 4
    return bm_q, bh, q_tiles, mkv, kv_tiles


def _pick_q_rel_2d_cfg(N: int, H: int, HD: int, is_cuda: bool, is_bwd: bool) -> tuple[int, int, int]:
    """Return `(BH, ROWS, num_warps)` for standalone `fused_q_rel_clip`."""
    if HD <= 64 and H >= 8:
        bh, nw = 8, 4
    elif H >= 4:
        bh, nw = 4, 4
    elif H == 2:
        bh, nw = 2, (2 if HD >= 128 else 1)
    else:
        bh, nw = 1, (2 if HD >= 256 else 1)

    if (not is_cuda) or _INTERP:
        return bh, min(max(1, N), 4), nw
    if N <= 2048:
        raw_r = min(max(1, N), 8)
        return bh, (1 if raw_r <= 1 else (1 << (raw_r - 1).bit_length())), nw

    target_splits = 1024
    raw_r = max(4, (N + target_splits - 1) // target_splits)
    return bh, (1 << (raw_r - 1).bit_length()), nw


def _pick_kv_2d_cfg(total_rows: int, HD: int, is_cuda: bool) -> tuple[int, int, int]:
    """Return `(MKV, KV_TILES, num_warps)` for standalone `fused_kv_clip_norm`."""
    mkv = 16 if HD <= 64 else (8 if HD <= 128 else 4)
    if (not is_cuda) or _INTERP or total_rows <= 4 * mkv:
        return mkv, 1, 4
    return mkv, 4, 4


def _pick_reduce_scales_cfg(grid_n: int, total_scale_elems: int, is_cuda: bool) -> tuple[int, int, int, int]:
    """Return `(BLOCK_S, BLOCK_E, NUM_STEPS, UNROLL)` for `_reduce_q_rel_scales_kernel`."""
    block_e = 16 if (is_cuda and (not _INTERP) and total_scale_elems >= 64) else (
        64 if total_scale_elems >= 256 else 32
    )
    if (not is_cuda) or _INTERP:
        block_s = min(16, max(1, 1 << (max(1, grid_n) - 1).bit_length()))
        return block_s, block_e, max(1, (grid_n + block_s - 1) // block_s), 1

    if grid_n >= 64:
        block_s = 64
    elif grid_n >= 32:
        block_s = 32
    else:
        block_s = max(1, 1 << (max(1, grid_n) - 1).bit_length())
    num_steps = max(1, (grid_n + block_s - 1) // block_s)
    unroll = min(4, num_steps)
    return block_s, block_e, num_steps, unroll


# ----------------------------------------------------------------------------- Exact PyTorch Reference Fallbacks
def _ref_scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def _ref_l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def _cpu_q_rel_clip_fwd(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    has_log_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    dt = q_raw.dtype
    q = _ref_scaled_l2_clip(q_raw, q_scale.view(H, HD), qk_clip)
    rel = _ref_scaled_l2_clip(rel_raw, rel_scale.view(H, DR), rel_clip)
    if has_log_scale:
        ls = log_scale[:, None, None]
        q = (q.float() * ls).to(dt)
        rel = (rel.float() * ls).to(dt)
    return q, rel


def _cpu_scaled_clip_bwd_one(
    dy: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    log_scale: torch.Tensor,
    threshold: float,
    has_log_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, D = x.shape[1], x.shape[2]
    dt = x.dtype
    g = dy.float()
    if has_log_scale:
        g = (g * log_scale[:, None, None]).to(dt).float()
    x_f = x.float()
    s_f = scale.view(H, D).float()
    xf = x_f * s_f
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    inv = 1.0 / (norm + 1e-6)
    r = threshold * inv
    c = r.clamp(max=1.0)
    dot = (g * xf).sum(dim=-1, keepdim=True)
    active = (r <= 1.0) & (norm > 0.0)
    safe_norm = torch.where(active, norm, torch.ones_like(norm))
    coeff = torch.where(active, dot * (r * inv / safe_norm), torch.zeros_like(dot))
    dxf = g * c - coeff * xf
    dx = (dxf * s_f).to(dt)
    ds = (dxf * x_f).sum(dim=0).reshape(scale.shape).to(scale.dtype).contiguous()
    return dx, ds


def _cpu_q_rel_clip_bwd(
    dq: torch.Tensor,
    drel: torch.Tensor,
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    has_log_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq_raw, dq_scale = _cpu_scaled_clip_bwd_one(dq, q_raw, q_scale, log_scale, qk_clip, has_log_scale)
    drel_raw, drel_scale = _cpu_scaled_clip_bwd_one(drel, rel_raw, rel_scale, log_scale, rel_clip, has_log_scale)
    return dq_raw, dq_scale, drel_raw, drel_scale


def _cpu_kv_clip_norm_fwd(
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = k_conv.dtype
    k = _ref_l2_clip(k_conv, qk_clip)
    v = F.rms_norm(v_conv.float(), (v_conv.shape[-1],), eps=eps).to(dt)
    return k, v


def _cpu_kv_clip_norm_bwd(
    dk: torch.Tensor,
    dv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    HD = k_conv.shape[-1]
    gk = dk.float()
    kf = k_conv.float()
    norm = torch.linalg.vector_norm(kf, dim=-1, keepdim=True)
    inv = 1.0 / (norm + 1e-6)
    r = qk_clip * inv
    c = r.clamp(max=1.0)
    dot_k = (gk * kf).sum(dim=-1, keepdim=True)
    active = (r <= 1.0) & (norm > 0.0)
    safe_norm = torch.where(active, norm, torch.ones_like(norm))
    coeff_k = torch.where(active, dot_k * (r * inv / safe_norm), torch.zeros_like(dot_k))
    dk_conv = (gk * c - coeff_k * kf).to(k_conv.dtype)

    gv = dv.float()
    vf = v_conv.float()
    rstd = torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + eps)
    dot_v = (gv * vf).sum(dim=-1, keepdim=True)
    dv_conv = (gv * rstd - vf * (dot_v * (1.0 / HD) * (rstd * rstd * rstd))).to(v_conv.dtype)
    return dk_conv, dv_conv


# ----------------------------------------------------------------------------- SM90 Zero-Barrier Triton Kernels
if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N", "total_kv_rows", "Q_CTAS"])
    def _het_qkv_rel_fwd_kernel(
        Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr, K_ptr, V_ptr,
        QO_ptr, RO_ptr, KO_ptr, VO_ptr,
        N, total_kv_rows, qk_clip, rel_clip, eps, inv_hd, Q_CTAS,
        GRID_H: tl.constexpr,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        BM: tl.constexpr,
        BH: tl.constexpr,
        Q_TILES: tl.constexpr,
        MKV: tl.constexpr,
        KV_TILES: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid < Q_CTAS:
            pid_g = pid // GRID_H
            pid_h = pid % GRID_H

            offs_qm = tl.arange(0, BM)
            heads = pid_h * BH + tl.arange(0, BH)
            mask_h = heads < H

            offs_hd = tl.arange(0, HD)
            offs_dr = tl.arange(0, DR)
            tl.max_contiguous(offs_hd, HD)
            tl.max_contiguous(offs_dr, DR)

            stride_q: tl.constexpr = H * HD
            stride_r: tl.constexpr = H * DR

            qs_idx = heads[:, None] * HD + offs_hd[None, :]
            qs = tl.load(QS_ptr + qs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

            rs_idx = heads[:, None] * DR + offs_dr[None, :]
            rs = tl.load(RS_ptr + rs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

            q_tile_idx = offs_qm[:, None, None] * stride_q + qs_idx[None, :, :]
            r_tile_idx = offs_qm[:, None, None] * stride_r + rs_idx[None, :, :]

            q_row_base = pid_g * (Q_TILES * BM)
            q_unroll: tl.constexpr = 2 if Q_TILES >= 2 else 1
            for qt in tl.range(0, Q_TILES, loop_unroll_factor=q_unroll):
                row0 = q_row_base + qt * BM
                q_rows = row0 + offs_qm
                mask_qm = q_rows < N
                mask_mh = mask_qm[:, None] & mask_h[None, :]

                if HAS_LOG_SCALE:
                    ls = tl.load(LS_ptr + q_rows, mask=mask_qm, other=1.0).to(tl.float32)

                # ---- Stage 1: Q scaled_l2_clip (+ optional log_scale) ----
                q_base_off = tl.cast(row0, tl.int64) * stride_q
                q_raw = tl.load((Q_ptr + q_base_off) + q_tile_idx, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
                qf = q_raw * qs[None, :, :]
                q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=2))
                q_c = tl.minimum(tl.div_rn(qk_clip, q_norm + 1e-6), 1.0)
                qy = qf * q_c[:, :, None]
                if HAS_LOG_SCALE:
                    if OUT_BF16:
                        qy = qy.to(tl.bfloat16).to(tl.float32)
                    qy = qy * ls[:, None, None]
                tl.store((QO_ptr + q_base_off) + q_tile_idx, qy.to(QO_ptr.dtype.element_ty), mask=mask_mh[:, :, None])

                # ---- Stage 2: rel_states scaled_l2_clip (+ optional log_scale) ----
                r_base_off = tl.cast(row0, tl.int64) * stride_r
                r_raw = tl.load((R_ptr + r_base_off) + r_tile_idx, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
                rf = r_raw * rs[None, :, :]
                r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=2))
                r_c = tl.minimum(tl.div_rn(rel_clip, r_norm + 1e-6), 1.0)
                ry = rf * r_c[:, :, None]
                if HAS_LOG_SCALE:
                    if OUT_BF16:
                        ry = ry.to(tl.bfloat16).to(tl.float32)
                    ry = ry * ls[:, None, None]
                tl.store((RO_ptr + r_base_off) + r_tile_idx, ry.to(RO_ptr.dtype.element_ty), mask=mask_mh[:, :, None])
        else:
            pid_kv = pid - Q_CTAS
            offs_kvm = tl.arange(0, MKV)
            offs_kvd = tl.arange(0, HD)
            tl.max_contiguous(offs_kvd, HD)
            kv_tile_idx = offs_kvm[:, None] * HD + offs_kvd[None, :]
            kv_base = pid_kv * (KV_TILES * MKV)
            kv_unroll: tl.constexpr = 2 if KV_TILES >= 2 else 1

            for kvt in tl.range(0, KV_TILES, loop_unroll_factor=kv_unroll):
                kv_row0 = kv_base + kvt * MKV
                kv_mr = kv_row0 + offs_kvm
                mask_kvm = kv_mr < total_kv_rows
                kv_base_off = tl.cast(kv_row0, tl.int64) * HD

                # ---- Stage 3: K l2_clip ----
                kf = tl.load((K_ptr + kv_base_off) + kv_tile_idx, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=1))
                k_c = tl.minimum(tl.div_rn(qk_clip, k_norm + 1e-6), 1.0)
                ky = kf * k_c[:, None]
                tl.store((KO_ptr + kv_base_off) + kv_tile_idx, ky.to(KO_ptr.dtype.element_ty), mask=mask_kvm[:, None])

                # ---- Stage 4: V unweighted_rms_norm ----
                vf = tl.load((V_ptr + kv_base_off) + kv_tile_idx, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                v_rstd = tl.rsqrt(tl.sum(vf * vf, axis=1) * inv_hd + eps)
                vy = vf * v_rstd[:, None]
                tl.store((VO_ptr + kv_base_off) + kv_tile_idx, vy.to(VO_ptr.dtype.element_ty), mask=mask_kvm[:, None])

    @triton.jit(do_not_specialize=["N", "total_kv_rows", "Q_CTAS"])
    def _het_qkv_rel_bwd_kernel(
        DQ_ptr, DR_ptr, DK_ptr, DV_ptr,
        Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr, K_ptr, V_ptr,
        DQX_ptr, DRX_ptr, DKX_ptr, DVX_ptr, DS_PART_ptr,
        N, total_kv_rows, qk_clip, rel_clip, eps, inv_hd, Q_CTAS,
        GRID_H: tl.constexpr,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        BM_Q: tl.constexpr,
        BH: tl.constexpr,
        Q_TILES: tl.constexpr,
        MKV: tl.constexpr,
        KV_TILES: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid < Q_CTAS:
            pid_g = pid // GRID_H
            pid_h = pid % GRID_H

            heads = pid_h * BH + tl.arange(0, BH)
            mask_h = heads < H

            offs_hd = tl.arange(0, HD)
            offs_dr = tl.arange(0, DR)
            tl.max_contiguous(offs_hd, HD)
            tl.max_contiguous(offs_dr, DR)

            stride_q: tl.constexpr = H * HD
            stride_r: tl.constexpr = H * DR

            qs_idx = heads[:, None] * HD + offs_hd[None, :]
            qs = tl.load(QS_ptr + qs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

            rs_idx = heads[:, None] * DR + offs_dr[None, :]
            rs = tl.load(RS_ptr + rs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

            acc_dqs = tl.zeros([BH, HD], dtype=tl.float32)
            acc_drs = tl.zeros([BH, DR], dtype=tl.float32)

            if BM_Q == 1:
                q_row_base = pid_g * Q_TILES
                q_unroll: tl.constexpr = 2 if Q_TILES >= 2 else 1
                for qt in tl.range(0, Q_TILES, loop_unroll_factor=q_unroll):
                    row = q_row_base + qt
                    in_m = row < N
                    mask_mh = in_m & mask_h[:, None]

                    if HAS_LOG_SCALE:
                        ls = tl.load(LS_ptr + row, mask=in_m, other=0.0).to(tl.float32)

                    q_base_off = tl.cast(row, tl.int64) * stride_q
                    q_raw = tl.load((Q_ptr + q_base_off) + qs_idx, mask=mask_mh, other=0.0).to(tl.float32)
                    gq = tl.load((DQ_ptr + q_base_off) + qs_idx, mask=mask_mh, other=0.0).to(tl.float32)
                    if HAS_LOG_SCALE:
                        gq = gq * ls
                        if OUT_BF16:
                            gq = gq.to(tl.bfloat16).to(tl.float32)

                    qf = q_raw * qs
                    q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=1))
                    q_inv = tl.div_rn(1.0, q_norm + 1e-6)
                    q_r = qk_clip * q_inv
                    q_c = tl.minimum(q_r, 1.0)
                    q_dot = tl.sum(gq * qf, axis=1)
                    q_active = (q_r <= 1.0) & (q_norm > 0.0)
                    q_safe_norm = tl.where(q_active, q_norm, 1.0)
                    q_coeff = tl.where(q_active, q_dot * tl.div_rn(q_r * q_inv, q_safe_norm), 0.0)
                    dqf = gq * q_c[:, None] - q_coeff[:, None] * qf

                    dqx = dqf * qs
                    tl.store((DQX_ptr + q_base_off) + qs_idx, dqx.to(DQX_ptr.dtype.element_ty), mask=mask_mh)
                    acc_dqs += dqf * q_raw

                    r_base_off = tl.cast(row, tl.int64) * stride_r
                    r_raw = tl.load((R_ptr + r_base_off) + rs_idx, mask=mask_mh, other=0.0).to(tl.float32)
                    gr = tl.load((DR_ptr + r_base_off) + rs_idx, mask=mask_mh, other=0.0).to(tl.float32)
                    if HAS_LOG_SCALE:
                        gr = gr * ls
                        if OUT_BF16:
                            gr = gr.to(tl.bfloat16).to(tl.float32)

                    rf = r_raw * rs
                    r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=1))
                    r_inv = tl.div_rn(1.0, r_norm + 1e-6)
                    r_r = rel_clip * r_inv
                    r_c = tl.minimum(r_r, 1.0)
                    r_dot = tl.sum(gr * rf, axis=1)
                    r_active = (r_r <= 1.0) & (r_norm > 0.0)
                    r_safe_norm = tl.where(r_active, r_norm, 1.0)
                    r_coeff = tl.where(r_active, r_dot * tl.div_rn(r_r * r_inv, r_safe_norm), 0.0)
                    drf = gr * r_c[:, None] - r_coeff[:, None] * rf

                    drx = drf * rs
                    tl.store((DRX_ptr + r_base_off) + rs_idx, drx.to(DRX_ptr.dtype.element_ty), mask=mask_mh)
                    acc_drs += drf * r_raw
            else:
                offs_qm = tl.arange(0, BM_Q)
                q_tile_idx = offs_qm[:, None, None] * stride_q + qs_idx[None, :, :]
                r_tile_idx = offs_qm[:, None, None] * stride_r + rs_idx[None, :, :]

                q_row_base = pid_g * (Q_TILES * BM_Q)
                for qt in tl.range(0, Q_TILES, loop_unroll_factor=1):
                    row0 = q_row_base + qt * BM_Q
                    q_rows = row0 + offs_qm
                    mask_qm = q_rows < N
                    mask_mh = mask_qm[:, None] & mask_h[None, :]

                    if HAS_LOG_SCALE:
                        ls = tl.load(LS_ptr + q_rows, mask=mask_qm, other=0.0).to(tl.float32)

                    q_base_off = tl.cast(row0, tl.int64) * stride_q
                    q_raw = tl.load(
                        (Q_ptr + q_base_off) + q_tile_idx, mask=mask_mh[:, :, None], other=0.0
                    ).to(tl.float32)
                    gq = tl.load(
                        (DQ_ptr + q_base_off) + q_tile_idx, mask=mask_mh[:, :, None], other=0.0
                    ).to(tl.float32)
                    if HAS_LOG_SCALE:
                        gq = gq * ls[:, None, None]
                        if OUT_BF16:
                            gq = gq.to(tl.bfloat16).to(tl.float32)

                    qf = q_raw * qs[None, :, :]
                    q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=2))
                    q_inv = tl.div_rn(1.0, q_norm + 1e-6)
                    q_r = qk_clip * q_inv
                    q_c = tl.minimum(q_r, 1.0)
                    q_dot = tl.sum(gq * qf, axis=2)
                    q_active = (q_r <= 1.0) & (q_norm > 0.0)
                    q_safe_norm = tl.where(q_active, q_norm, 1.0)
                    q_coeff = tl.where(q_active, q_dot * tl.div_rn(q_r * q_inv, q_safe_norm), 0.0)
                    dqf = gq * q_c[:, :, None] - q_coeff[:, :, None] * qf

                    dqx = dqf * qs[None, :, :]
                    tl.store(
                        (DQX_ptr + q_base_off) + q_tile_idx, dqx.to(DQX_ptr.dtype.element_ty), mask=mask_mh[:, :, None]
                    )
                    acc_dqs += tl.sum(dqf * q_raw, axis=0)

                    r_base_off = tl.cast(row0, tl.int64) * stride_r
                    r_raw = tl.load(
                        (R_ptr + r_base_off) + r_tile_idx, mask=mask_mh[:, :, None], other=0.0
                    ).to(tl.float32)
                    gr = tl.load(
                        (DR_ptr + r_base_off) + r_tile_idx, mask=mask_mh[:, :, None], other=0.0
                    ).to(tl.float32)
                    if HAS_LOG_SCALE:
                        gr = gr * ls[:, None, None]
                        if OUT_BF16:
                            gr = gr.to(tl.bfloat16).to(tl.float32)

                    rf = r_raw * rs[None, :, :]
                    r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=2))
                    r_inv = tl.div_rn(1.0, r_norm + 1e-6)
                    r_r = rel_clip * r_inv
                    r_c = tl.minimum(r_r, 1.0)
                    r_dot = tl.sum(gr * rf, axis=2)
                    r_active = (r_r <= 1.0) & (r_norm > 0.0)
                    r_safe_norm = tl.where(r_active, r_norm, 1.0)
                    r_coeff = tl.where(r_active, r_dot * tl.div_rn(r_r * r_inv, r_safe_norm), 0.0)
                    drf = gr * r_c[:, :, None] - r_coeff[:, :, None] * rf

                    drx = drf * rs[None, :, :]
                    tl.store(
                        (DRX_ptr + r_base_off) + r_tile_idx, drx.to(DRX_ptr.dtype.element_ty), mask=mask_mh[:, :, None]
                    )
                    acc_drs += tl.sum(drf * r_raw, axis=0)

            part_stride: tl.constexpr = H * (HD + DR)
            part_base = tl.cast(pid_g, tl.int64) * part_stride
            tl.store(DS_PART_ptr + part_base + qs_idx, acc_dqs, mask=mask_h[:, None])
            tl.store(DS_PART_ptr + part_base + (H * HD) + rs_idx, acc_drs, mask=mask_h[:, None])
        else:
            pid_kv = pid - Q_CTAS
            offs_kvm = tl.arange(0, MKV)
            offs_kvd = tl.arange(0, HD)
            tl.max_contiguous(offs_kvd, HD)
            kv_tile_idx = offs_kvm[:, None] * HD + offs_kvd[None, :]
            kv_base = pid_kv * (KV_TILES * MKV)
            kv_unroll: tl.constexpr = 2 if KV_TILES >= 2 else 1

            for kvt in tl.range(0, KV_TILES, loop_unroll_factor=kv_unroll):
                kv_row0 = kv_base + kvt * MKV
                kv_mr = kv_row0 + offs_kvm
                mask_kvm = kv_mr < total_kv_rows
                kv_base_off = tl.cast(kv_row0, tl.int64) * HD

                # ---- K l2_clip backward ----
                kf = tl.load((K_ptr + kv_base_off) + kv_tile_idx, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                gk = tl.load((DK_ptr + kv_base_off) + kv_tile_idx, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=1))
                k_inv = tl.div_rn(1.0, k_norm + 1e-6)
                k_r = qk_clip * k_inv
                k_c = tl.minimum(k_r, 1.0)
                k_dot = tl.sum(gk * kf, axis=1)
                k_active = (k_r <= 1.0) & (k_norm > 0.0)
                k_safe_norm = tl.where(k_active, k_norm, 1.0)
                k_coeff = tl.where(k_active, k_dot * tl.div_rn(k_r * k_inv, k_safe_norm), 0.0)
                dkx = gk * k_c[:, None] - k_coeff[:, None] * kf
                tl.store(
                    (DKX_ptr + kv_base_off) + kv_tile_idx, dkx.to(DKX_ptr.dtype.element_ty), mask=mask_kvm[:, None]
                )

                # ---- V unweighted_rms_norm backward ----
                vf = tl.load((V_ptr + kv_base_off) + kv_tile_idx, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                gv = tl.load((DV_ptr + kv_base_off) + kv_tile_idx, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                v_rstd = tl.rsqrt(tl.sum(vf * vf, axis=1) * inv_hd + eps)
                v_dot = tl.sum(gv * vf, axis=1)
                v_coeff = (v_dot * inv_hd) * (v_rstd * v_rstd * v_rstd)
                dvx = gv * v_rstd[:, None] - v_coeff[:, None] * vf
                tl.store(
                    (DVX_ptr + kv_base_off) + kv_tile_idx, dvx.to(DVX_ptr.dtype.element_ty), mask=mask_kvm[:, None]
                )

    @triton.jit(do_not_specialize=["N"])
    def _fused_q_rel_clip_fwd_kernel(
        Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr,
        QO_ptr, RO_ptr,
        N, qk_clip, rel_clip,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        ROWS: tl.constexpr,
        BH: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_h = tl.program_id(1)

        heads = pid_h * BH + tl.arange(0, BH)
        mask_h = heads < H

        offs_hd = tl.arange(0, HD)
        offs_dr = tl.arange(0, DR)
        tl.max_contiguous(offs_hd, HD)
        tl.max_contiguous(offs_dr, DR)

        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        qs_idx = heads[:, None] * HD + offs_hd[None, :]
        qs = tl.load(QS_ptr + qs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        rs_idx = heads[:, None] * DR + offs_dr[None, :]
        rs = tl.load(RS_ptr + rs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        row_base = pid_g * ROWS
        q_unroll: tl.constexpr = 2 if ROWS >= 2 else 1
        for r in tl.range(0, ROWS, loop_unroll_factor=q_unroll):
            row = row_base + r
            in_m = row < N
            mask_mh = in_m & mask_h[:, None]

            if HAS_LOG_SCALE:
                ls = tl.load(LS_ptr + row, mask=in_m, other=1.0).to(tl.float32)

            q_base_off = tl.cast(row, tl.int64) * stride_q
            q_raw = tl.load((Q_ptr + q_base_off) + qs_idx, mask=mask_mh, other=0.0).to(tl.float32)
            qf = q_raw * qs
            q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=1))
            q_scale_clip = tl.minimum(tl.div_rn(qk_clip, q_norm + 1e-6), 1.0)
            qy = qf * q_scale_clip[:, None]
            if HAS_LOG_SCALE:
                if OUT_BF16:
                    qy = qy.to(tl.bfloat16).to(tl.float32)
                qy = qy * ls
            tl.store((QO_ptr + q_base_off) + qs_idx, qy.to(QO_ptr.dtype.element_ty), mask=mask_mh)

            r_base_off = tl.cast(row, tl.int64) * stride_r
            r_raw = tl.load((R_ptr + r_base_off) + rs_idx, mask=mask_mh, other=0.0).to(tl.float32)
            rf = r_raw * rs
            r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=1))
            r_scale_clip = tl.minimum(tl.div_rn(rel_clip, r_norm + 1e-6), 1.0)
            ry = rf * r_scale_clip[:, None]
            if HAS_LOG_SCALE:
                if OUT_BF16:
                    ry = ry.to(tl.bfloat16).to(tl.float32)
                ry = ry * ls
            tl.store((RO_ptr + r_base_off) + rs_idx, ry.to(RO_ptr.dtype.element_ty), mask=mask_mh)

    @triton.jit(do_not_specialize=["N"])
    def _fused_q_rel_clip_bwd_kernel(
        DQ_ptr, DR_ptr, Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr,
        DQX_ptr, DRX_ptr, DS_PART_ptr,
        N, qk_clip, rel_clip,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        ROWS: tl.constexpr,
        BH: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_h = tl.program_id(1)

        heads = pid_h * BH + tl.arange(0, BH)
        mask_h = heads < H

        offs_hd = tl.arange(0, HD)
        offs_dr = tl.arange(0, DR)
        tl.max_contiguous(offs_hd, HD)
        tl.max_contiguous(offs_dr, DR)

        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        qs_idx = heads[:, None] * HD + offs_hd[None, :]
        qs = tl.load(QS_ptr + qs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        rs_idx = heads[:, None] * DR + offs_dr[None, :]
        rs = tl.load(RS_ptr + rs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        acc_dqs = tl.zeros([BH, HD], dtype=tl.float32)
        acc_drs = tl.zeros([BH, DR], dtype=tl.float32)

        row_base = pid_g * ROWS
        q_unroll: tl.constexpr = 2 if ROWS >= 2 else 1
        for r in tl.range(0, ROWS, loop_unroll_factor=q_unroll):
            row = row_base + r
            in_m = row < N
            mask_mh = in_m & mask_h[:, None]

            if HAS_LOG_SCALE:
                ls = tl.load(LS_ptr + row, mask=in_m, other=0.0).to(tl.float32)

            q_base_off = tl.cast(row, tl.int64) * stride_q
            q_raw = tl.load((Q_ptr + q_base_off) + qs_idx, mask=mask_mh, other=0.0).to(tl.float32)
            gq = tl.load((DQ_ptr + q_base_off) + qs_idx, mask=mask_mh, other=0.0).to(tl.float32)
            if HAS_LOG_SCALE:
                gq = gq * ls
                if OUT_BF16:
                    gq = gq.to(tl.bfloat16).to(tl.float32)

            qf = q_raw * qs
            q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=1))
            q_inv = tl.div_rn(1.0, q_norm + 1e-6)
            q_r = qk_clip * q_inv
            q_c = tl.minimum(q_r, 1.0)
            q_dot = tl.sum(gq * qf, axis=1)
            q_active = (q_r <= 1.0) & (q_norm > 0.0)
            q_safe_norm = tl.where(q_active, q_norm, 1.0)
            q_coeff = tl.where(q_active, q_dot * tl.div_rn(q_r * q_inv, q_safe_norm), 0.0)
            dqf = gq * q_c[:, None] - q_coeff[:, None] * qf

            dqx = dqf * qs
            tl.store((DQX_ptr + q_base_off) + qs_idx, dqx.to(DQX_ptr.dtype.element_ty), mask=mask_mh)
            acc_dqs += dqf * q_raw

            r_base_off = tl.cast(row, tl.int64) * stride_r
            r_raw = tl.load((R_ptr + r_base_off) + rs_idx, mask=mask_mh, other=0.0).to(tl.float32)
            gr = tl.load((DR_ptr + r_base_off) + rs_idx, mask=mask_mh, other=0.0).to(tl.float32)
            if HAS_LOG_SCALE:
                gr = gr * ls
                if OUT_BF16:
                    gr = gr.to(tl.bfloat16).to(tl.float32)

            rf = r_raw * rs
            r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=1))
            r_inv = tl.div_rn(1.0, r_norm + 1e-6)
            r_r = rel_clip * r_inv
            r_c = tl.minimum(r_r, 1.0)
            r_dot = tl.sum(gr * rf, axis=1)
            r_active = (r_r <= 1.0) & (r_norm > 0.0)
            r_safe_norm = tl.where(r_active, r_norm, 1.0)
            r_coeff = tl.where(r_active, r_dot * tl.div_rn(r_r * r_inv, r_safe_norm), 0.0)
            drf = gr * r_c[:, None] - r_coeff[:, None] * rf

            drx = drf * rs
            tl.store((DRX_ptr + r_base_off) + rs_idx, drx.to(DRX_ptr.dtype.element_ty), mask=mask_mh)
            acc_drs += drf * r_raw

        part_stride: tl.constexpr = H * (HD + DR)
        part_base = tl.cast(pid_g, tl.int64) * part_stride
        tl.store(DS_PART_ptr + part_base + qs_idx, acc_dqs, mask=mask_h[:, None])
        tl.store(DS_PART_ptr + part_base + (H * HD) + rs_idx, acc_drs, mask=mask_h[:, None])

    @triton.jit(do_not_specialize=["num_splits"])
    def _reduce_q_rel_scales_kernel(
        DS_PART_ptr, DQS_ptr, DRS_ptr,
        num_splits,
        Q_ELEMS: tl.constexpr,
        TOTAL_ELEMS: tl.constexpr,
        NUM_STEPS: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_E: tl.constexpr,
        UNROLL: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        tl.max_contiguous(offs_e, BLOCK_E)
        mask_e = offs_e < TOTAL_ELEMS
        offs_s0 = tl.arange(0, BLOCK_S)
        tile_idx = tl.cast(offs_s0[:, None], tl.int64) * TOTAL_ELEMS + offs_e[None, :]

        acc = tl.zeros([BLOCK_S, BLOCK_E], dtype=tl.float32)
        for step in tl.range(0, NUM_STEPS, loop_unroll_factor=UNROLL):
            s_base = step * BLOCK_S
            offs_s = s_base + offs_s0
            mask_se = (offs_s[:, None] < num_splits) & mask_e[None, :]
            base_off = tl.cast(s_base, tl.int64) * TOTAL_ELEMS
            acc += tl.load((DS_PART_ptr + base_off) + tile_idx, mask=mask_se, other=0.0)

        out = tl.sum(acc, axis=0)
        mask_q = offs_e < Q_ELEMS
        tl.store(DQS_ptr + offs_e, out.to(DQS_ptr.dtype.element_ty), mask=mask_q)
        mask_r = (offs_e >= Q_ELEMS) & mask_e
        r_offs = tl.maximum(offs_e - Q_ELEMS, 0)
        tl.store(DRS_ptr + r_offs, out.to(DRS_ptr.dtype.element_ty), mask=mask_r)

    @triton.jit(do_not_specialize=["total_rows"])
    def _fused_kv_clip_norm_fwd_kernel(
        K_ptr, V_ptr, KO_ptr, VO_ptr,
        total_rows, qk_clip, eps, inv_hd,
        HD: tl.constexpr,
        KV_TILES: tl.constexpr,
        MKV: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        offs_m = tl.arange(0, MKV)
        offs_d = tl.arange(0, HD)
        tl.max_contiguous(offs_d, HD)
        tile_idx = offs_m[:, None] * HD + offs_d[None, :]
        row_base = pid_g * (KV_TILES * MKV)
        kv_unroll: tl.constexpr = 2 if KV_TILES >= 2 else 1

        for tile in tl.range(0, KV_TILES, loop_unroll_factor=kv_unroll):
            row0 = row_base + tile * MKV
            mr = row0 + offs_m
            mask_m = mr < total_rows
            base_off = tl.cast(row0, tl.int64) * HD

            kf = tl.load((K_ptr + base_off) + tile_idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
            k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=1))
            k_c = tl.minimum(tl.div_rn(qk_clip, k_norm + 1e-6), 1.0)
            ky = kf * k_c[:, None]
            tl.store((KO_ptr + base_off) + tile_idx, ky.to(KO_ptr.dtype.element_ty), mask=mask_m[:, None])

            vf = tl.load((V_ptr + base_off) + tile_idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
            v_rstd = tl.rsqrt(tl.sum(vf * vf, axis=1) * inv_hd + eps)
            vy = vf * v_rstd[:, None]
            tl.store((VO_ptr + base_off) + tile_idx, vy.to(VO_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit(do_not_specialize=["total_rows"])
    def _fused_kv_clip_norm_bwd_kernel(
        DK_ptr, DV_ptr, K_ptr, V_ptr, DKX_ptr, DVX_ptr,
        total_rows, qk_clip, eps, inv_hd,
        HD: tl.constexpr,
        KV_TILES: tl.constexpr,
        MKV: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        offs_m = tl.arange(0, MKV)
        offs_d = tl.arange(0, HD)
        tl.max_contiguous(offs_d, HD)
        tile_idx = offs_m[:, None] * HD + offs_d[None, :]
        row_base = pid_g * (KV_TILES * MKV)
        kv_unroll: tl.constexpr = 2 if KV_TILES >= 2 else 1

        for tile in tl.range(0, KV_TILES, loop_unroll_factor=kv_unroll):
            row0 = row_base + tile * MKV
            mr = row0 + offs_m
            mask_m = mr < total_rows
            base_off = tl.cast(row0, tl.int64) * HD

            kf = tl.load((K_ptr + base_off) + tile_idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
            gk = tl.load((DK_ptr + base_off) + tile_idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
            k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=1))
            k_inv = tl.div_rn(1.0, k_norm + 1e-6)
            k_r = qk_clip * k_inv
            k_c = tl.minimum(k_r, 1.0)
            k_dot = tl.sum(gk * kf, axis=1)
            k_active = (k_r <= 1.0) & (k_norm > 0.0)
            k_safe_norm = tl.where(k_active, k_norm, 1.0)
            k_coeff = tl.where(k_active, k_dot * tl.div_rn(k_r * k_inv, k_safe_norm), 0.0)
            dkx = gk * k_c[:, None] - k_coeff[:, None] * kf
            tl.store((DKX_ptr + base_off) + tile_idx, dkx.to(DKX_ptr.dtype.element_ty), mask=mask_m[:, None])

            vf = tl.load((V_ptr + base_off) + tile_idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
            gv = tl.load((DV_ptr + base_off) + tile_idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
            v_rstd = tl.rsqrt(tl.sum(vf * vf, axis=1) * inv_hd + eps)
            v_dot = tl.sum(gv * vf, axis=1)
            v_coeff = (v_dot * inv_hd) * (v_rstd * v_rstd * v_rstd)
            dvx = gv * v_rstd[:, None] - v_coeff[:, None] * vf
            tl.store((DVX_ptr + base_off) + tile_idx, dvx.to(DVX_ptr.dtype.element_ty), mask=mask_m[:, None])


# ----------------------------------------------------------------------------- Launch Helpers (Eager + wrap_triton)
def _launch_het_qkv_rel_fwd(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    has_log_scale: bool,
    use_wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    KV = k_conv.shape[1]
    DR = rel_raw.shape[2]
    total_kv = N * KV

    q_c = _contig(q_raw)
    r_c = _contig(rel_raw)
    k_c = _contig(k_conv)
    v_c = _contig(v_conv)
    qs_c = _contig(q_scale)
    rs_c = _contig(rel_scale)
    ls_c = _contig(log_scale) if has_log_scale else q_c

    q_out = torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device)
    k_out = torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device)
    v_out = torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device)
    r_out = torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device)

    bm, bh, q_tiles, mkv, kv_tiles = _pick_het_fwd_cfg(N, H, KV, HD, q_raw.is_cuda)
    grid_h = triton.cdiv(H, bh)
    q_ctas = triton.cdiv(N, q_tiles * bm) * grid_h
    kv_ctas = triton.cdiv(total_kv, kv_tiles * mkv)

    kfn = wrap_triton(_het_qkv_rel_fwd_kernel) if use_wrap else _het_qkv_rel_fwd_kernel
    kfn[(q_ctas + kv_ctas,)](
        q_c, qs_c, r_c, rs_c, ls_c, k_c, v_c,
        q_out, r_out, k_out, v_out,
        N, total_kv, float(qk_clip), float(rel_clip), float(eps), float(1.0 / HD), q_ctas,
        GRID_H=grid_h,
        H=H,
        HD=HD,
        DR=DR,
        BM=bm,
        BH=bh,
        Q_TILES=q_tiles,
        MKV=mkv,
        KV_TILES=kv_tiles,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=4,
    )
    return q_out, k_out, v_out, r_out


def _launch_het_qkv_rel_bwd(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    drel: torch.Tensor,
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    has_log_scale: bool,
    use_wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    KV = k_conv.shape[1]
    DR = rel_raw.shape[2]
    total_kv = N * KV

    q_c = _contig(q_raw)
    r_c = _contig(rel_raw)
    k_c = _contig(k_conv)
    v_c = _contig(v_conv)
    dq_c = _contig(dq)
    dr_c = _contig(drel)
    dk_c = _contig(dk)
    dv_c = _contig(dv)
    qs_c = _contig(q_scale)
    rs_c = _contig(rel_scale)
    ls_c = _contig(log_scale) if has_log_scale else q_c

    dq_out = torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device)
    dr_out = torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device)
    dk_out = torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device)
    dv_out = torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device)

    bm_q, bh, q_tiles, mkv, kv_tiles = _pick_het_bwd_cfg(N, H, KV, HD, q_raw.is_cuda)
    grid_n = triton.cdiv(N, bm_q * q_tiles)
    grid_h = triton.cdiv(H, bh)
    q_ctas = grid_n * grid_h
    kv_ctas = triton.cdiv(total_kv, kv_tiles * mkv)

    q_elems = H * HD
    total_scale_elems = H * (HD + DR)
    ds_part = torch.empty((grid_n, total_scale_elems), dtype=torch.float32, device=q_raw.device)

    kfn_bwd = wrap_triton(_het_qkv_rel_bwd_kernel) if use_wrap else _het_qkv_rel_bwd_kernel
    kfn_bwd[(q_ctas + kv_ctas,)](
        dq_c, dr_c, dk_c, dv_c,
        q_c, qs_c, r_c, rs_c, ls_c, k_c, v_c,
        dq_out, dr_out, dk_out, dv_out, ds_part,
        N, total_kv, float(qk_clip), float(rel_clip), float(eps), float(1.0 / HD), q_ctas,
        GRID_H=grid_h,
        H=H,
        HD=HD,
        DR=DR,
        BM_Q=bm_q,
        BH=bh,
        Q_TILES=q_tiles,
        MKV=mkv,
        KV_TILES=kv_tiles,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=4,
    )

    dqs_out = torch.empty(q_scale.shape, dtype=q_scale.dtype, device=q_raw.device)
    drs_out = torch.empty(rel_scale.shape, dtype=rel_scale.dtype, device=q_raw.device)
    block_s, block_e, num_steps, unroll = _pick_reduce_scales_cfg(grid_n, total_scale_elems, q_raw.is_cuda)

    kfn_red = wrap_triton(_reduce_q_rel_scales_kernel) if use_wrap else _reduce_q_rel_scales_kernel
    kfn_red[(triton.cdiv(total_scale_elems, block_e),)](
        ds_part, dqs_out, drs_out,
        grid_n,
        Q_ELEMS=q_elems,
        TOTAL_ELEMS=total_scale_elems,
        NUM_STEPS=num_steps,
        BLOCK_S=block_s,
        BLOCK_E=block_e,
        UNROLL=unroll,
        num_warps=4,
    )
    return dq_out, dqs_out, dr_out, drs_out, dk_out, dv_out


def _launch_q_rel_fwd(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    has_log_scale: bool,
    use_wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    q_c = _contig(q_raw)
    r_c = _contig(rel_raw)
    qs_c = _contig(q_scale)
    rs_c = _contig(rel_scale)
    ls_c = _contig(log_scale) if has_log_scale else q_c
    q_out = torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device)
    r_out = torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device)

    bh, rows, nw = _pick_q_rel_2d_cfg(N, H, HD, q_raw.is_cuda, is_bwd=False)
    grid = (triton.cdiv(N, rows), triton.cdiv(H, bh))
    kfn = wrap_triton(_fused_q_rel_clip_fwd_kernel) if use_wrap else _fused_q_rel_clip_fwd_kernel
    kfn[grid](
        q_c, qs_c, r_c, rs_c, ls_c,
        q_out, r_out,
        N, float(qk_clip), float(rel_clip),
        H=H, HD=HD, DR=DR, ROWS=rows, BH=bh,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=nw,
    )
    return q_out, r_out


def _launch_q_rel_bwd(
    dq: torch.Tensor,
    drel: torch.Tensor,
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    has_log_scale: bool,
    use_wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    q_c = _contig(q_raw)
    r_c = _contig(rel_raw)
    dq_c = _contig(dq)
    dr_c = _contig(drel)
    qs_c = _contig(q_scale)
    rs_c = _contig(rel_scale)
    ls_c = _contig(log_scale) if has_log_scale else q_c

    dq_out = torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device)
    dr_out = torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device)

    bh, rows, nw = _pick_q_rel_2d_cfg(N, H, HD, q_raw.is_cuda, is_bwd=True)
    grid_n = triton.cdiv(N, rows)
    grid_h = triton.cdiv(H, bh)
    q_elems = H * HD
    total_scale_elems = H * (HD + DR)
    ds_part = torch.empty((grid_n, total_scale_elems), dtype=torch.float32, device=q_raw.device)

    kfn_bwd = wrap_triton(_fused_q_rel_clip_bwd_kernel) if use_wrap else _fused_q_rel_clip_bwd_kernel
    kfn_bwd[(grid_n, grid_h)](
        dq_c, dr_c, q_c, qs_c, r_c, rs_c, ls_c,
        dq_out, dr_out, ds_part,
        N, float(qk_clip), float(rel_clip),
        H=H, HD=HD, DR=DR, ROWS=rows, BH=bh,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=nw,
    )

    dqs_out = torch.empty(q_scale.shape, dtype=q_scale.dtype, device=q_raw.device)
    drs_out = torch.empty(rel_scale.shape, dtype=rel_scale.dtype, device=q_raw.device)
    block_s, block_e, num_steps, unroll = _pick_reduce_scales_cfg(grid_n, total_scale_elems, q_raw.is_cuda)

    kfn_red = wrap_triton(_reduce_q_rel_scales_kernel) if use_wrap else _reduce_q_rel_scales_kernel
    kfn_red[(triton.cdiv(total_scale_elems, block_e),)](
        ds_part, dqs_out, drs_out,
        grid_n,
        Q_ELEMS=q_elems,
        TOTAL_ELEMS=total_scale_elems,
        NUM_STEPS=num_steps,
        BLOCK_S=block_s,
        BLOCK_E=block_e,
        UNROLL=unroll,
        num_warps=4,
    )
    return dq_out, dqs_out, dr_out, drs_out


def _launch_kv_fwd(
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
    use_wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, KV, HD = k_conv.shape
    total_rows = N * KV
    k_c = _contig(k_conv)
    v_c = _contig(v_conv)
    k_out = torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device)
    v_out = torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device)

    mkv, kv_tiles, nw = _pick_kv_2d_cfg(total_rows, HD, k_conv.is_cuda)
    grid = (triton.cdiv(total_rows, kv_tiles * mkv),)
    kfn = wrap_triton(_fused_kv_clip_norm_fwd_kernel) if use_wrap else _fused_kv_clip_norm_fwd_kernel
    kfn[grid](
        k_c, v_c, k_out, v_out,
        total_rows, float(qk_clip), float(eps), float(1.0 / HD),
        HD=HD, KV_TILES=kv_tiles, MKV=mkv,
        num_warps=nw,
    )
    return k_out, v_out


def _launch_kv_bwd(
    dk: torch.Tensor,
    dv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
    use_wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, KV, HD = k_conv.shape
    total_rows = N * KV
    k_c = _contig(k_conv)
    v_c = _contig(v_conv)
    dk_c = _contig(dk)
    dv_c = _contig(dv)
    dk_out = torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device)
    dv_out = torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device)

    mkv, kv_tiles, nw = _pick_kv_2d_cfg(total_rows, HD, k_conv.is_cuda)
    grid = (triton.cdiv(total_rows, kv_tiles * mkv),)
    kfn = wrap_triton(_fused_kv_clip_norm_bwd_kernel) if use_wrap else _fused_kv_clip_norm_bwd_kernel
    kfn[grid](
        dk_c, dv_c, k_c, v_c, dk_out, dv_out,
        total_rows, float(qk_clip), float(eps), float(1.0 / HD),
        HD=HD, KV_TILES=kv_tiles, MKV=mkv,
        num_warps=nw,
    )
    return dk_out, dv_out


# ----------------------------------------------------------------------------- Shared Autograd Setup Helpers
def _setup_q_rel(ctx, inputs, output):
    q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale = inputs
    ctx.qk_clip = float(qk_clip)
    ctx.rel_clip = float(rel_clip)
    ctx.has_log_scale = bool(has_log_scale)
    if has_log_scale:
        ctx.save_for_backward(q_raw, q_scale, rel_raw, rel_scale, log_scale)
    else:
        ctx.save_for_backward(q_raw, q_scale, rel_raw, rel_scale)


def _setup_kv(ctx, inputs, output):
    k_conv, v_conv, qk_clip, eps = inputs
    ctx.qk_clip = float(qk_clip)
    ctx.eps = float(eps)
    ctx.save_for_backward(k_conv, v_conv)


def _setup_qkv_rel(ctx, inputs, output):
    q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale, qk_clip, rel_clip, eps, has_log_scale = inputs
    ctx.qk_clip = float(qk_clip)
    ctx.rel_clip = float(rel_clip)
    ctx.eps = float(eps)
    ctx.has_log_scale = bool(has_log_scale)
    if has_log_scale:
        ctx.save_for_backward(q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale)
    else:
        ctx.save_for_backward(q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv)


# ----------------------------------------------------------------------------- torch.library.triton_op (SM90 C++ Lowering)
if _HAS_TRITON and triton_op is not None:

    @triton_op("sr38::fused_q_rel_clip_triton_fwd", mutates_args=())
    def fused_q_rel_clip_triton_fwd_op(
        q_raw: torch.Tensor,
        q_scale: torch.Tensor,
        rel_raw: torch.Tensor,
        rel_scale: torch.Tensor,
        log_scale: torch.Tensor,
        qk_clip: float,
        rel_clip: float,
        has_log_scale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, H, _ = q_raw.shape
        if N == 0 or H == 0:
            return q_raw.clone(), rel_raw.clone()
        return _launch_q_rel_fwd(
            q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale, use_wrap=True
        )

    @triton_op("sr38::fused_q_rel_clip_triton_bwd", mutates_args=())
    def fused_q_rel_clip_triton_bwd_op(
        dq: torch.Tensor,
        drel: torch.Tensor,
        q_raw: torch.Tensor,
        q_scale: torch.Tensor,
        rel_raw: torch.Tensor,
        rel_scale: torch.Tensor,
        log_scale: torch.Tensor,
        qk_clip: float,
        rel_clip: float,
        has_log_scale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N, H, _ = q_raw.shape
        if N == 0 or H == 0:
            return (
                torch.zeros_like(q_raw),
                torch.zeros_like(q_scale).contiguous(),
                torch.zeros_like(rel_raw),
                torch.zeros_like(rel_scale).contiguous(),
            )
        return _launch_q_rel_bwd(
            dq, drel, q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale, use_wrap=True
        )

    def _backward_q_rel_triton(ctx, dq, drel):
        if ctx.has_log_scale:
            q_raw, q_scale, rel_raw, rel_scale, log_scale = ctx.saved_tensors
        else:
            q_raw, q_scale, rel_raw, rel_scale = ctx.saved_tensors
            log_scale = q_raw
        if dq is None:
            dq = torch.zeros_like(q_raw)
        if drel is None:
            drel = torch.zeros_like(rel_raw)
        dq_raw, dq_scale, drel_raw, drel_scale = fused_q_rel_clip_triton_bwd_op(
            dq, drel, q_raw, q_scale, rel_raw, rel_scale, log_scale,
            ctx.qk_clip, ctx.rel_clip, ctx.has_log_scale,
        )
        return dq_raw, dq_scale, drel_raw, drel_scale, None, None, None, None

    fused_q_rel_clip_triton_fwd_op.register_autograd(_backward_q_rel_triton, setup_context=_setup_q_rel)

    @triton_op("sr38::fused_kv_clip_norm_triton_fwd", mutates_args=())
    def fused_kv_clip_norm_triton_fwd_op(
        k_conv: torch.Tensor,
        v_conv: torch.Tensor,
        qk_clip: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, KV, _ = k_conv.shape
        if N == 0 or KV == 0:
            return k_conv.clone(), v_conv.clone()
        return _launch_kv_fwd(k_conv, v_conv, qk_clip, eps, use_wrap=True)

    @triton_op("sr38::fused_kv_clip_norm_triton_bwd", mutates_args=())
    def fused_kv_clip_norm_triton_bwd_op(
        dk: torch.Tensor,
        dv: torch.Tensor,
        k_conv: torch.Tensor,
        v_conv: torch.Tensor,
        qk_clip: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, KV, _ = k_conv.shape
        if N == 0 or KV == 0:
            return torch.zeros_like(k_conv), torch.zeros_like(v_conv)
        return _launch_kv_bwd(dk, dv, k_conv, v_conv, qk_clip, eps, use_wrap=True)

    def _backward_kv_triton(ctx, dk, dv):
        k_conv, v_conv = ctx.saved_tensors
        if dk is None:
            dk = torch.zeros_like(k_conv)
        if dv is None:
            dv = torch.zeros_like(v_conv)
        dk_conv, dv_conv = fused_kv_clip_norm_triton_bwd_op(dk, dv, k_conv, v_conv, ctx.qk_clip, ctx.eps)
        return dk_conv, dv_conv, None, None

    fused_kv_clip_norm_triton_fwd_op.register_autograd(_backward_kv_triton, setup_context=_setup_kv)

    @triton_op("sr38::fused_qkv_rel_clip_norm_triton_fwd", mutates_args=())
    def fused_qkv_rel_clip_norm_triton_fwd_op(
        q_raw: torch.Tensor,
        q_scale: torch.Tensor,
        rel_raw: torch.Tensor,
        rel_scale: torch.Tensor,
        k_conv: torch.Tensor,
        v_conv: torch.Tensor,
        log_scale: torch.Tensor,
        qk_clip: float,
        rel_clip: float,
        eps: float,
        has_log_scale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N, H, _ = q_raw.shape
        KV = k_conv.shape[1]
        if N == 0 or H == 0 or KV == 0:
            return q_raw.clone(), k_conv.clone(), v_conv.clone(), rel_raw.clone()
        return _launch_het_qkv_rel_fwd(
            q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale,
            qk_clip, rel_clip, eps, has_log_scale, use_wrap=True,
        )

    @triton_op("sr38::fused_qkv_rel_clip_norm_triton_bwd", mutates_args=())
    def fused_qkv_rel_clip_norm_triton_bwd_op(
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        drel: torch.Tensor,
        q_raw: torch.Tensor,
        q_scale: torch.Tensor,
        rel_raw: torch.Tensor,
        rel_scale: torch.Tensor,
        k_conv: torch.Tensor,
        v_conv: torch.Tensor,
        log_scale: torch.Tensor,
        qk_clip: float,
        rel_clip: float,
        eps: float,
        has_log_scale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N, H, _ = q_raw.shape
        KV = k_conv.shape[1]
        if N == 0 or H == 0 or KV == 0:
            return (
                torch.zeros_like(q_raw),
                torch.zeros_like(q_scale).contiguous(),
                torch.zeros_like(rel_raw),
                torch.zeros_like(rel_scale).contiguous(),
                torch.zeros_like(k_conv),
                torch.zeros_like(v_conv),
            )
        return _launch_het_qkv_rel_bwd(
            dq, dk, dv, drel, q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale,
            qk_clip, rel_clip, eps, has_log_scale, use_wrap=True,
        )

    def _backward_qkv_rel_triton(ctx, dq, dk, dv, drel):
        if ctx.has_log_scale:
            q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale = ctx.saved_tensors
        else:
            q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv = ctx.saved_tensors
            log_scale = q_raw
        if dq is None:
            dq = torch.zeros_like(q_raw)
        if dk is None:
            dk = torch.zeros_like(k_conv)
        if dv is None:
            dv = torch.zeros_like(v_conv)
        if drel is None:
            drel = torch.zeros_like(rel_raw)
        dq_raw, dq_scale, drel_raw, drel_scale, dk_conv, dv_conv = fused_qkv_rel_clip_norm_triton_bwd_op(
            dq, dk, dv, drel, q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale,
            ctx.qk_clip, ctx.rel_clip, ctx.eps, ctx.has_log_scale,
        )
        return dq_raw, dq_scale, drel_raw, drel_scale, dk_conv, dv_conv, None, None, None, None, None

    fused_qkv_rel_clip_norm_triton_fwd_op.register_autograd(_backward_qkv_rel_triton, setup_context=_setup_qkv_rel)


# ----------------------------------------------------------------------------- torch.library.custom_op (CPU / TRITON_INTERPRET)
@torch.library.custom_op("sr38::fused_q_rel_clip_fwd", mutates_args=())
def fused_q_rel_clip_fwd_op(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    has_log_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    if N == 0 or H == 0:
        return q_raw.clone(), rel_raw.clone()
    if not (_use_triton(q_raw) and _is_pow2(HD) and _is_pow2(DR) and HD <= 256 and DR <= 128):
        return _cpu_q_rel_clip_fwd(q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale)
    return _launch_q_rel_fwd(q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale)


@fused_q_rel_clip_fwd_op.register_fake
def _(q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale):
    N, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    return (
        torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device),
        torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device),
    )


@torch.library.custom_op("sr38::fused_q_rel_clip_bwd", mutates_args=())
def fused_q_rel_clip_bwd_op(
    dq: torch.Tensor,
    drel: torch.Tensor,
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    has_log_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    if N == 0 or H == 0:
        return (
            torch.zeros_like(q_raw),
            torch.zeros_like(q_scale).contiguous(),
            torch.zeros_like(rel_raw),
            torch.zeros_like(rel_scale).contiguous(),
        )
    if not (_use_triton(q_raw) and _is_pow2(HD) and _is_pow2(DR) and HD <= 256 and DR <= 128):
        return _cpu_q_rel_clip_bwd(
            dq, drel, q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale
        )
    return _launch_q_rel_bwd(dq, drel, q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale)


@fused_q_rel_clip_bwd_op.register_fake
def _(dq, drel, q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale):
    N, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    return (
        torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device),
        torch.empty_like(q_scale).contiguous(),
        torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device),
        torch.empty_like(rel_scale).contiguous(),
    )


def _backward_q_rel(ctx, dq, drel):
    if ctx.has_log_scale:
        q_raw, q_scale, rel_raw, rel_scale, log_scale = ctx.saved_tensors
    else:
        q_raw, q_scale, rel_raw, rel_scale = ctx.saved_tensors
        log_scale = q_raw
    if dq is None:
        dq = torch.zeros_like(q_raw)
    if drel is None:
        drel = torch.zeros_like(rel_raw)
    dq_raw, dq_scale, drel_raw, drel_scale = fused_q_rel_clip_bwd_op(
        dq, drel, q_raw, q_scale, rel_raw, rel_scale, log_scale,
        ctx.qk_clip, ctx.rel_clip, ctx.has_log_scale,
    )
    return dq_raw, dq_scale, drel_raw, drel_scale, None, None, None, None


fused_q_rel_clip_fwd_op.register_autograd(_backward_q_rel, setup_context=_setup_q_rel)


@torch.library.custom_op("sr38::fused_kv_clip_norm_fwd", mutates_args=())
def fused_kv_clip_norm_fwd_op(
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, KV, HD = k_conv.shape
    if N == 0 or KV == 0:
        return k_conv.clone(), v_conv.clone()
    if not (_use_triton(k_conv) and _is_pow2(HD) and HD <= 256):
        return _cpu_kv_clip_norm_fwd(k_conv, v_conv, qk_clip, eps)
    return _launch_kv_fwd(k_conv, v_conv, qk_clip, eps)


@fused_kv_clip_norm_fwd_op.register_fake
def _(k_conv, v_conv, qk_clip, eps):
    N, KV, HD = k_conv.shape
    return (
        torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device),
        torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device),
    )


@torch.library.custom_op("sr38::fused_kv_clip_norm_bwd", mutates_args=())
def fused_kv_clip_norm_bwd_op(
    dk: torch.Tensor,
    dv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, KV, HD = k_conv.shape
    if N == 0 or KV == 0:
        return torch.zeros_like(k_conv), torch.zeros_like(v_conv)
    if not (_use_triton(k_conv) and _is_pow2(HD) and HD <= 256):
        return _cpu_kv_clip_norm_bwd(dk, dv, k_conv, v_conv, qk_clip, eps)
    return _launch_kv_bwd(dk, dv, k_conv, v_conv, qk_clip, eps)


@fused_kv_clip_norm_bwd_op.register_fake
def _(dk, dv, k_conv, v_conv, qk_clip, eps):
    N, KV, HD = k_conv.shape
    return (
        torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device),
        torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device),
    )


def _backward_kv(ctx, dk, dv):
    k_conv, v_conv = ctx.saved_tensors
    if dk is None:
        dk = torch.zeros_like(k_conv)
    if dv is None:
        dv = torch.zeros_like(v_conv)
    dk_conv, dv_conv = fused_kv_clip_norm_bwd_op(dk, dv, k_conv, v_conv, ctx.qk_clip, ctx.eps)
    return dk_conv, dv_conv, None, None


fused_kv_clip_norm_fwd_op.register_autograd(_backward_kv, setup_context=_setup_kv)


@torch.library.custom_op("sr38::fused_qkv_rel_clip_norm_fwd", mutates_args=())
def fused_qkv_rel_clip_norm_fwd_op(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    has_log_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    KV = k_conv.shape[1]
    DR = rel_raw.shape[2]
    if N == 0 or H == 0 or KV == 0:
        return q_raw.clone(), k_conv.clone(), v_conv.clone(), rel_raw.clone()
    if not (_use_triton(q_raw) and _is_pow2(HD) and _is_pow2(DR) and HD <= 256 and DR <= 128):
        q, r = _cpu_q_rel_clip_fwd(q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale)
        k, v = _cpu_kv_clip_norm_fwd(k_conv, v_conv, qk_clip, eps)
        return q, k, v, r
    return _launch_het_qkv_rel_fwd(
        q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale,
        qk_clip, rel_clip, eps, has_log_scale,
    )


@fused_qkv_rel_clip_norm_fwd_op.register_fake
def _(q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale, qk_clip, rel_clip, eps, has_log_scale):
    N, H, HD = q_raw.shape
    KV = k_conv.shape[1]
    DR = rel_raw.shape[2]
    return (
        torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device),
        torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device),
        torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device),
        torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device),
    )


@torch.library.custom_op("sr38::fused_qkv_rel_clip_norm_bwd", mutates_args=())
def fused_qkv_rel_clip_norm_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    drel: torch.Tensor,
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    log_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    has_log_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, HD = q_raw.shape
    KV = k_conv.shape[1]
    DR = rel_raw.shape[2]
    if N == 0 or H == 0 or KV == 0:
        return (
            torch.zeros_like(q_raw),
            torch.zeros_like(q_scale).contiguous(),
            torch.zeros_like(rel_raw),
            torch.zeros_like(rel_scale).contiguous(),
            torch.zeros_like(k_conv),
            torch.zeros_like(v_conv),
        )
    if not (_use_triton(q_raw) and _is_pow2(HD) and _is_pow2(DR) and HD <= 256 and DR <= 128):
        dq_raw, dq_scale, drel_raw, drel_scale = _cpu_q_rel_clip_bwd(
            dq, drel, q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale
        )
        dk_conv, dv_conv = _cpu_kv_clip_norm_bwd(dk, dv, k_conv, v_conv, qk_clip, eps)
        return dq_raw, dq_scale, drel_raw, drel_scale, dk_conv, dv_conv
    return _launch_het_qkv_rel_bwd(
        dq, dk, dv, drel, q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale,
        qk_clip, rel_clip, eps, has_log_scale,
    )


@fused_qkv_rel_clip_norm_bwd_op.register_fake
def _(dq, dk, dv, drel, q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale, qk_clip, rel_clip, eps, has_log_scale):
    N, H, HD = q_raw.shape
    KV = k_conv.shape[1]
    DR = rel_raw.shape[2]
    return (
        torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device),
        torch.empty_like(q_scale).contiguous(),
        torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device),
        torch.empty_like(rel_scale).contiguous(),
        torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device),
        torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device),
    )


def _backward_qkv_rel(ctx, dq, dk, dv, drel):
    if ctx.has_log_scale:
        q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale = ctx.saved_tensors
    else:
        q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv = ctx.saved_tensors
        log_scale = q_raw
    if dq is None:
        dq = torch.zeros_like(q_raw)
    if dk is None:
        dk = torch.zeros_like(k_conv)
    if dv is None:
        dv = torch.zeros_like(v_conv)
    if drel is None:
        drel = torch.zeros_like(rel_raw)
    dq_raw, dq_scale, drel_raw, drel_scale, dk_conv, dv_conv = fused_qkv_rel_clip_norm_bwd_op(
        dq, dk, dv, drel, q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, log_scale,
        ctx.qk_clip, ctx.rel_clip, ctx.eps, ctx.has_log_scale,
    )
    return dq_raw, dq_scale, drel_raw, drel_scale, dk_conv, dv_conv, None, None, None, None, None


fused_qkv_rel_clip_norm_fwd_op.register_autograd(_backward_qkv_rel, setup_context=_setup_qkv_rel)


# ----------------------------------------------------------------------------- Public Entrypoints
def fused_q_rel_clip(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    log_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _ENABLED:
        return _cpu_q_rel_clip_fwd(
            q_raw, q_scale, rel_raw, rel_scale,
            q_raw if log_scale is None else log_scale,
            qk_clip, rel_clip, log_scale is not None,
        )
    has_ls = log_scale is not None
    ls_arg = log_scale if has_ls else q_raw
    N, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    if _use_cuda_triton(q_raw) and _is_pow2(HD) and _is_pow2(DR) and HD <= 256 and DR <= 128:
        if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
            if N == 0 or H == 0:
                return q_raw.clone(), rel_raw.clone()
            return _launch_q_rel_fwd(
                q_raw, q_scale, rel_raw, rel_scale, ls_arg, float(qk_clip), float(rel_clip), has_ls
            )
        return fused_q_rel_clip_triton_fwd_op(
            q_raw, q_scale, rel_raw, rel_scale, ls_arg, float(qk_clip), float(rel_clip), has_ls
        )
    return fused_q_rel_clip_fwd_op(
        q_raw, q_scale, rel_raw, rel_scale, ls_arg, float(qk_clip), float(rel_clip), has_ls
    )


def fused_kv_clip_norm(
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _ENABLED:
        return _cpu_kv_clip_norm_fwd(k_conv, v_conv, qk_clip, eps)
    N, KV, HD = k_conv.shape
    if _use_cuda_triton(k_conv) and _is_pow2(HD) and HD <= 256:
        if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
            if N == 0 or KV == 0:
                return k_conv.clone(), v_conv.clone()
            return _launch_kv_fwd(k_conv, v_conv, float(qk_clip), float(eps))
        return fused_kv_clip_norm_triton_fwd_op(k_conv, v_conv, float(qk_clip), float(eps))
    return fused_kv_clip_norm_fwd_op(k_conv, v_conv, float(qk_clip), float(eps))


def fused_qkv_rel_clip_norm(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    log_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _ENABLED:
        q, r = _cpu_q_rel_clip_fwd(
            q_raw, q_scale, rel_raw, rel_scale,
            q_raw if log_scale is None else log_scale,
            qk_clip, rel_clip, log_scale is not None,
        )
        k, v = _cpu_kv_clip_norm_fwd(k_conv, v_conv, qk_clip, eps)
        return q, k, v, r
    has_ls = log_scale is not None
    ls_arg = log_scale if has_ls else q_raw
    N, H, HD = q_raw.shape
    KV = k_conv.shape[1]
    DR = rel_raw.shape[2]
    if _use_cuda_triton(q_raw) and _is_pow2(HD) and _is_pow2(DR) and HD <= 256 and DR <= 128:
        if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
            if N == 0 or H == 0 or KV == 0:
                return q_raw.clone(), k_conv.clone(), v_conv.clone(), rel_raw.clone()
            return _launch_het_qkv_rel_fwd(
                q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, ls_arg,
                float(qk_clip), float(rel_clip), float(eps), has_ls,
            )
        return fused_qkv_rel_clip_norm_triton_fwd_op(
            q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, ls_arg,
            float(qk_clip), float(rel_clip), float(eps), has_ls,
        )
    return fused_qkv_rel_clip_norm_fwd_op(
        q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, ls_arg,
        float(qk_clip), float(rel_clip), float(eps), has_ls,
    )
