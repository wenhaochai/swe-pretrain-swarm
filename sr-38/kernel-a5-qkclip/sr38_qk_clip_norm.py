"""Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm (`sr-38`, Area A5 Part C, v6).

Exact-math replacements for the four pre-attention non-GEMM stages in `_sliding_attn_pre` and `_full_attn_pre`:
  1. `fused_qkv_rel_clip_norm` (plus standalone `fused_q_rel_clip` and `fused_kv_clip_norm`):
     - `q = scaled_l2_clip(q_raw, q_scale, qk_clip)` (`[N, H, HD]`)
     - `rel_states = scaled_l2_clip(rel_raw, rel_scale, rel_clip)` (`[N, H, DR]`)
       (+ optional full-attention `* log_scale[:, None, None]`, preserving exact intermediate BF16 rounding)
     - `k = l2_clip(k_conv, qk_clip)` (`[N, KV, HD]`)
     - `v = unweighted_rms_norm_f32(v_conv, eps).to(dt)` (`[N, KV, HD]`)

v6 SM90 architecture:
  - `@torch.library.triton_op` + `torch.library.wrap_triton` integration for CUDA training & compiled inference:
    Inductor lowers the kernels directly into compiled C++ `cuLaunchKernel` calls (`triton_kernel_wrapper_mutation`
    after `reinplace`), eliminating CPython GIL / `custom_op` callback overhead inside `compile_blocks` and
    `inkling_ckpt` `split_block` / `sac_full` (`use_reentrant=False`).
  - Direct 1-launch eager fast path under `torch.inference_mode()` / `torch.no_grad()` when not compiling, with
    `N`-independent CUDA tile configs + `@triton.jit(do_not_specialize=["N", "total_kv_rows", "Q_CTAS", "QR_CTAS"])`
    so all variable tail windows `1 <= T <= 32768` in `nanotb.score` share 2 cubins total (zero dynamic-`T` recompilation).
  - Three-branch decoupled SM90 forward & backward (`Q` CTAs + `R` CTAs + `KV` CTAs) with `1:1:1` equal-byte tile
    counts (`Q_TILES = R_TILES = 2 * KV_TILES`, all even for zero remainder unroll epilogue):
    * Forward (`38-40` regs = `12` CTAs/SM = `1,584` CTAs/wave across all 4 shapes, `90.6%-93.5%` wave efficiency):
      decoupling `R` (`[BM_R=16, BH_R=4, DR=16]`) from `Q` eliminates scalar `LDG.E.U16` / `STG.E.U16` on `1.2B` (`HD=128`),
      achieves `100%` active lanes on `300M` (`BM_Q=4, BH_Q=4`, `H=12`), and cuts CTA launch count `-53%` to `-72%`.
    * Backward (`71-72` regs = `7` CTAs/SM = `924` CTAs/wave across all 4 shapes, `94.6%-97.0%` wave efficiency):
      3D in-register `[BM_Q, BH_Q, HD]` and `[BM_R, BH_R, DR]` scale-grad accumulators reduced once post-loop eliminate
      in-loop warp shuffles and sub-128-bit `.64`/`.U16` global loads (`LDG=(19,0,0)` on `130M`/`520M`/`1.2B`, `0 B` spills).
    * Dual-split scale reduction (`_reduce_q_rel_scales_kernel`, `34` regs = `12` CTAs/SM, `100%` `LDG.E.128`) reduces
      `num_q_splits` (`Q`) and `4x-8x` smaller `num_r_splits` (`R`) from a single 64B-aligned `ds_part` buffer.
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
# Inert at import (#dbc99fe #25 Note 2); enabled explicitly via `set_enabled(True)` or `M.configure_kernel_set(...)`.
_ENABLED = False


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


def _pick_q_r_blocks(H: int, HD: int, DR: int) -> tuple[int, int, int, int]:
    """Return `(BM_Q, BH_Q, BM_R, BH_R)` sized to `<= 1024` elements (`8` elems/thread at `num_warps=4`)."""
    if HD <= 64 and H >= 8 and (H % 8 == 0):
        bh_q = 8
    else:
        bh_q = 4 if H >= 3 else (2 if H == 2 else 1)
    bm_q = max(1, min(16, 1024 // max(1, bh_q * HD)))

    bh_r = 4 if H >= 3 else (2 if H == 2 else 1)
    bm_r = max(1, min(16, 1024 // max(1, bh_r * DR)))
    return bm_q, bh_q, bm_r, bh_r


def _pick_het_fwd_cfg(
    N: int, H: int, KV: int, HD: int, DR: int, is_cuda: bool
) -> tuple[int, int, int, int, int, int, int, int]:
    """Return `(BM_Q, BH_Q, Q_TILES, BM_R, BH_R, R_TILES, MKV, KV_TILES)` (`N`-independent on CUDA)."""
    bm_q, bh_q, bm_r, bh_r = _pick_q_r_blocks(H, HD, DR)
    mkv = 16 if HD <= 64 else (8 if HD == 128 else 4)

    if (not is_cuda) or _INTERP:
        return bm_q, bh_q, 1, bm_r, bh_r, 1, mkv, 1

    if HD <= 64 and H >= 8 and (H % 8 == 0):
        kv_tiles = 10
    elif HD <= 64:
        kv_tiles = 8
    elif HD == 128:
        kv_tiles = 12
    else:
        kv_tiles = 8
    qr_tiles = 2 * kv_tiles
    return bm_q, bh_q, qr_tiles, bm_r, bh_r, qr_tiles, mkv, kv_tiles


def _pick_het_bwd_cfg(
    N: int, H: int, KV: int, HD: int, DR: int, is_cuda: bool
) -> tuple[int, int, int, int, int, int, int, int]:
    """Return `(BM_Q, BH_Q, Q_TILES, BM_R, BH_R, R_TILES, MKV, KV_TILES)` for 3-branch SM90 backward."""
    bm_q, bh_q, bm_r, bh_r = _pick_q_r_blocks(H, HD, DR)
    mkv = 16 if HD <= 64 else (8 if HD == 128 else 4)

    if (not is_cuda) or _INTERP:
        return bm_q, bh_q, 1, bm_r, bh_r, 1, mkv, 1

    if N <= 2048:
        q_tiles = 2 if N > 2 * bm_q else 1
        r_tiles = 2 if N > 2 * bm_r else 1
        kv_tiles = 2 if (N * KV) > 2 * mkv else 1
        return bm_q, bh_q, q_tiles, bm_r, bh_r, r_tiles, mkv, kv_tiles

    if HD <= 64 and H >= 8 and (H % 8 == 0):
        kv_tiles = 16
    elif HD <= 64:
        kv_tiles = 18
    elif HD == 128:
        kv_tiles = 12
    else:
        kv_tiles = 8
    qr_tiles = 2 * kv_tiles
    return bm_q, bh_q, qr_tiles, bm_r, bh_r, qr_tiles, mkv, kv_tiles


def _pick_q_rel_cfg(
    N: int, H: int, HD: int, DR: int, is_cuda: bool, is_bwd: bool
) -> tuple[int, int, int, int, int, int]:
    """Return `(BM_Q, BH_Q, Q_TILES, BM_R, BH_R, R_TILES)` for standalone 2-branch `fused_q_rel_clip`."""
    bm_q, bh_q, bm_r, bh_r = _pick_q_r_blocks(H, HD, DR)
    if (not is_cuda) or _INTERP:
        return bm_q, bh_q, 1, bm_r, bh_r, 1

    if not is_bwd:
        if HD <= 64 and H >= 8 and (H % 8 == 0):
            tiles = 14
        elif HD <= 64:
            tiles = 10
        else:
            tiles = 16
        return bm_q, bh_q, tiles, bm_r, bh_r, tiles

    if N <= 2048:
        return (
            bm_q, bh_q, (2 if N > 2 * bm_q else 1),
            bm_r, bh_r, (2 if N > 2 * bm_r else 1),
        )
    if HD <= 64 and H >= 8 and (H % 8 == 0):
        tiles = 24
    elif HD <= 64:
        tiles = 36
    else:
        tiles = 28
    return bm_q, bh_q, tiles, bm_r, bh_r, tiles


def _pick_kv_2d_cfg(total_rows: int, HD: int, is_cuda: bool, is_bwd: bool = False) -> tuple[int, int, int]:
    """Return `(MKV, KV_TILES, num_warps)` for standalone `fused_kv_clip_norm`."""
    mkv = 16 if HD <= 64 else (8 if HD <= 128 else 4)
    if (not is_cuda) or _INTERP:
        return mkv, 1, 4
    if not is_bwd:
        return mkv, 8, 4
    if total_rows <= 4 * mkv:
        return mkv, 2 if total_rows > 2 * mkv else 1, 4
    return mkv, 8, 4


def _pick_reduce_scales_v6_cfg(
    num_q_splits: int, num_r_splits: int, q_elems: int, is_cuda: bool
) -> tuple[int, int, int, int, int, int]:
    """Return `(BLOCK_S, BLOCK_E, NUM_Q_STEPS, NUM_R_STEPS, Q_UNROLL, R_UNROLL)`."""
    block_e = 16 if (is_cuda and (not _INTERP) and q_elems >= 16) else 32
    max_sp = max(1, num_q_splits, num_r_splits)
    if (not is_cuda) or _INTERP:
        block_s = min(16, max(1, 1 << (max_sp - 1).bit_length()))
        q_steps = max(1, (num_q_splits + block_s - 1) // block_s)
        r_steps = max(1, (num_r_splits + block_s - 1) // block_s)
        return block_s, block_e, q_steps, r_steps, 1, 1

    if max_sp >= 64:
        block_s = 64
    elif max_sp >= 32:
        block_s = 32
    else:
        block_s = max(1, 1 << (max_sp - 1).bit_length())
    q_steps = max(1, (num_q_splits + block_s - 1) // block_s)
    r_steps = max(1, (num_r_splits + block_s - 1) // block_s)
    return block_s, block_e, q_steps, r_steps, min(4, q_steps), min(4, r_steps)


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


# ----------------------------------------------------------------------------- SM90 Decoupled Multi-Branch Triton Kernels
if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N", "total_kv_rows", "Q_CTAS", "QR_CTAS"])
    def _het_qkv_rel_fwd_kernel(
        Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr, K_ptr, V_ptr,
        QO_ptr, RO_ptr, KO_ptr, VO_ptr,
        N, total_kv_rows, qk_clip, rel_clip, eps, inv_hd, Q_CTAS, QR_CTAS,
        GRID_QH: tl.constexpr,
        GRID_RH: tl.constexpr,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        BM_Q: tl.constexpr,
        BH_Q: tl.constexpr,
        Q_TILES: tl.constexpr,
        BM_R: tl.constexpr,
        BH_R: tl.constexpr,
        R_TILES: tl.constexpr,
        MKV: tl.constexpr,
        KV_TILES: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        HAS_Q_HMASK: tl.constexpr = (H % BH_Q) != 0
        HAS_R_HMASK: tl.constexpr = (H % BH_R) != 0
        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        if pid < Q_CTAS:
            pid_g = pid // GRID_QH
            pid_h = pid % GRID_QH
            offs_hd = tl.arange(0, HD)
            tl.max_contiguous(offs_hd, HD)
            heads = pid_h * BH_Q + tl.arange(0, BH_Q)
            qs_idx = heads[:, None] * HD + offs_hd[None, :]
            if HAS_Q_HMASK:
                qs = tl.load(QS_ptr + qs_idx, mask=(heads < H)[:, None], other=0.0).to(tl.float32)
            else:
                qs = tl.load(QS_ptr + qs_idx).to(tl.float32)

            offs_qm = tl.arange(0, BM_Q)
            q_row_base = pid_g * (Q_TILES * BM_Q)
            q_local_idx = offs_qm[:, None, None] * stride_q + qs_idx[None, :, :]
            q_unroll: tl.constexpr = 2 if Q_TILES >= 2 else 1

            for qt in tl.range(0, Q_TILES, loop_unroll_factor=q_unroll):
                row0 = q_row_base + qt * BM_Q
                q_rows = row0 + offs_qm
                mask_qm = q_rows < N
                q_off = tl.cast(row0, tl.int64) * stride_q + q_local_idx
                if HAS_Q_HMASK:
                    mask_q = (mask_qm[:, None] & (heads < H)[None, :])[:, :, None]
                else:
                    mask_q = mask_qm[:, None, None]

                q_raw = tl.load(Q_ptr + q_off, mask=mask_q, other=0.0).to(tl.float32)
                qf = q_raw * qs[None, :, :]
                q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=2))
                q_c = tl.minimum(tl.div_rn(qk_clip, q_norm + 1e-6), 1.0)
                qy = qf * q_c[:, :, None]
                if HAS_LOG_SCALE:
                    ls = tl.load(LS_ptr + q_rows, mask=mask_qm, other=1.0).to(tl.float32)
                    if OUT_BF16:
                        qy = qy.to(tl.bfloat16).to(tl.float32)
                    qy = qy * ls[:, None, None]
                tl.store(QO_ptr + q_off, qy.to(QO_ptr.dtype.element_ty), mask=mask_q)

        elif pid < QR_CTAS:
            pid_r = pid - Q_CTAS
            pid_rg = pid_r // GRID_RH
            pid_rh = pid_r % GRID_RH
            offs_dr = tl.arange(0, DR)
            tl.max_contiguous(offs_dr, DR)
            heads_r = pid_rh * BH_R + tl.arange(0, BH_R)
            rs_idx = heads_r[:, None] * DR + offs_dr[None, :]
            if HAS_R_HMASK:
                rs = tl.load(RS_ptr + rs_idx, mask=(heads_r < H)[:, None], other=0.0).to(tl.float32)
            else:
                rs = tl.load(RS_ptr + rs_idx).to(tl.float32)

            offs_rm = tl.arange(0, BM_R)
            r_row_base = pid_rg * (R_TILES * BM_R)
            r_local_idx = offs_rm[:, None, None] * stride_r + rs_idx[None, :, :]
            r_unroll: tl.constexpr = 2 if R_TILES >= 2 else 1

            for rt in tl.range(0, R_TILES, loop_unroll_factor=r_unroll):
                r_row0 = r_row_base + rt * BM_R
                r_rows = r_row0 + offs_rm
                mask_rm = r_rows < N
                r_off = tl.cast(r_row0, tl.int64) * stride_r + r_local_idx
                if HAS_R_HMASK:
                    mask_r = (mask_rm[:, None] & (heads_r < H)[None, :])[:, :, None]
                else:
                    mask_r = mask_rm[:, None, None]

                r_raw = tl.load(R_ptr + r_off, mask=mask_r, other=0.0).to(tl.float32)
                rf = r_raw * rs[None, :, :]
                r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=2))
                r_c = tl.minimum(tl.div_rn(rel_clip, r_norm + 1e-6), 1.0)
                ry = rf * r_c[:, :, None]
                if HAS_LOG_SCALE:
                    ls_r = tl.load(LS_ptr + r_rows, mask=mask_rm, other=1.0).to(tl.float32)
                    if OUT_BF16:
                        ry = ry.to(tl.bfloat16).to(tl.float32)
                    ry = ry * ls_r[:, None, None]
                tl.store(RO_ptr + r_off, ry.to(RO_ptr.dtype.element_ty), mask=mask_r)

        else:
            pid_kv = pid - QR_CTAS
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
                kv_off = tl.cast(kv_row0, tl.int64) * HD + kv_tile_idx

                kf = tl.load(K_ptr + kv_off, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=1))
                k_c = tl.minimum(tl.div_rn(qk_clip, k_norm + 1e-6), 1.0)
                ky = kf * k_c[:, None]
                tl.store(KO_ptr + kv_off, ky.to(KO_ptr.dtype.element_ty), mask=mask_kvm[:, None])

                vf = tl.load(V_ptr + kv_off, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                v_rstd = tl.rsqrt(tl.sum(vf * vf, axis=1) * inv_hd + eps)
                vy = vf * v_rstd[:, None]
                tl.store(VO_ptr + kv_off, vy.to(VO_ptr.dtype.element_ty), mask=mask_kvm[:, None])

    @triton.jit(do_not_specialize=["N", "total_kv_rows", "Q_CTAS", "QR_CTAS", "R_PART_BLOCKS16"])
    def _het_qkv_rel_bwd_kernel(
        DQ_ptr, DR_ptr, DK_ptr, DV_ptr,
        Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr, K_ptr, V_ptr,
        DQX_ptr, DRX_ptr, DKX_ptr, DVX_ptr, DS_PART_ptr,
        N, total_kv_rows, qk_clip, rel_clip, eps, inv_hd, Q_CTAS, QR_CTAS, R_PART_BLOCKS16,
        GRID_QH: tl.constexpr,
        GRID_RH: tl.constexpr,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        BM_Q: tl.constexpr,
        BH_Q: tl.constexpr,
        Q_TILES: tl.constexpr,
        BM_R: tl.constexpr,
        BH_R: tl.constexpr,
        R_TILES: tl.constexpr,
        MKV: tl.constexpr,
        KV_TILES: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        HAS_Q_HMASK: tl.constexpr = (H % BH_Q) != 0
        HAS_R_HMASK: tl.constexpr = (H % BH_R) != 0
        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        if pid < Q_CTAS:
            pid_g = pid // GRID_QH
            pid_h = pid % GRID_QH
            offs_hd = tl.arange(0, HD)
            tl.max_contiguous(offs_hd, HD)
            heads = pid_h * BH_Q + tl.arange(0, BH_Q)
            qs_idx = heads[:, None] * HD + offs_hd[None, :]
            if HAS_Q_HMASK:
                qs = tl.load(QS_ptr + qs_idx, mask=(heads < H)[:, None], other=0.0).to(tl.float32)
            else:
                qs = tl.load(QS_ptr + qs_idx).to(tl.float32)

            acc_dqs_3d = tl.zeros([BM_Q, BH_Q, HD], dtype=tl.float32)
            offs_qm = tl.arange(0, BM_Q)
            q_row_base = pid_g * (Q_TILES * BM_Q)
            q_local_idx = offs_qm[:, None, None] * stride_q + qs_idx[None, :, :]
            q_unroll: tl.constexpr = 2 if Q_TILES >= 2 else 1

            for qt in tl.range(0, Q_TILES, loop_unroll_factor=q_unroll):
                row0 = q_row_base + qt * BM_Q
                q_rows = row0 + offs_qm
                mask_qm = q_rows < N
                q_off = tl.cast(row0, tl.int64) * stride_q + q_local_idx
                if HAS_Q_HMASK:
                    mask_q = (mask_qm[:, None] & (heads < H)[None, :])[:, :, None]
                else:
                    mask_q = mask_qm[:, None, None]

                q_raw = tl.load(Q_ptr + q_off, mask=mask_q, other=0.0).to(tl.float32)
                gq = tl.load(DQ_ptr + q_off, mask=mask_q, other=0.0).to(tl.float32)
                if HAS_LOG_SCALE:
                    ls = tl.load(LS_ptr + q_rows, mask=mask_qm, other=0.0).to(tl.float32)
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
                tl.store(DQX_ptr + q_off, dqx.to(DQX_ptr.dtype.element_ty), mask=mask_q)
                acc_dqs_3d += dqf * q_raw

            acc_dqs = tl.sum(acc_dqs_3d, axis=0)
            q_part_base = tl.cast(pid_g, tl.int64) * stride_q
            if HAS_Q_HMASK:
                tl.store(DS_PART_ptr + q_part_base + qs_idx, acc_dqs, mask=(heads < H)[:, None])
            else:
                tl.store(DS_PART_ptr + q_part_base + qs_idx, acc_dqs)

        elif pid < QR_CTAS:
            pid_r = pid - Q_CTAS
            pid_rg = pid_r // GRID_RH
            pid_rh = pid_r % GRID_RH
            offs_dr = tl.arange(0, DR)
            tl.max_contiguous(offs_dr, DR)
            heads_r = pid_rh * BH_R + tl.arange(0, BH_R)
            rs_idx = heads_r[:, None] * DR + offs_dr[None, :]
            if HAS_R_HMASK:
                rs = tl.load(RS_ptr + rs_idx, mask=(heads_r < H)[:, None], other=0.0).to(tl.float32)
            else:
                rs = tl.load(RS_ptr + rs_idx).to(tl.float32)

            acc_drs_3d = tl.zeros([BM_R, BH_R, DR], dtype=tl.float32)
            offs_rm = tl.arange(0, BM_R)
            r_row_base = pid_rg * (R_TILES * BM_R)
            r_local_idx = offs_rm[:, None, None] * stride_r + rs_idx[None, :, :]
            r_unroll: tl.constexpr = 2 if R_TILES >= 2 else 1

            for rt in tl.range(0, R_TILES, loop_unroll_factor=r_unroll):
                r_row0 = r_row_base + rt * BM_R
                r_rows = r_row0 + offs_rm
                mask_rm = r_rows < N
                r_off = tl.cast(r_row0, tl.int64) * stride_r + r_local_idx
                if HAS_R_HMASK:
                    mask_r = (mask_rm[:, None] & (heads_r < H)[None, :])[:, :, None]
                else:
                    mask_r = mask_rm[:, None, None]

                r_raw = tl.load(R_ptr + r_off, mask=mask_r, other=0.0).to(tl.float32)
                gr = tl.load(DR_ptr + r_off, mask=mask_r, other=0.0).to(tl.float32)
                if HAS_LOG_SCALE:
                    ls_r = tl.load(LS_ptr + r_rows, mask=mask_rm, other=0.0).to(tl.float32)
                    gr = gr * ls_r[:, None, None]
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
                tl.store(DRX_ptr + r_off, drx.to(DRX_ptr.dtype.element_ty), mask=mask_r)
                acc_drs_3d += drf * r_raw

            acc_drs = tl.sum(acc_drs_3d, axis=0)
            r_part_base = tl.cast(R_PART_BLOCKS16, tl.int64) * 16 + tl.cast(pid_rg, tl.int64) * stride_r
            if HAS_R_HMASK:
                tl.store(DS_PART_ptr + r_part_base + rs_idx, acc_drs, mask=(heads_r < H)[:, None])
            else:
                tl.store(DS_PART_ptr + r_part_base + rs_idx, acc_drs)

        else:
            pid_kv = pid - QR_CTAS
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
                kv_off = tl.cast(kv_row0, tl.int64) * HD + kv_tile_idx

                kf = tl.load(K_ptr + kv_off, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                gk = tl.load(DK_ptr + kv_off, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=1))
                k_inv = tl.div_rn(1.0, k_norm + 1e-6)
                k_r = qk_clip * k_inv
                k_c = tl.minimum(k_r, 1.0)
                k_dot = tl.sum(gk * kf, axis=1)
                k_active = (k_r <= 1.0) & (k_norm > 0.0)
                k_safe_norm = tl.where(k_active, k_norm, 1.0)
                k_coeff = tl.where(k_active, k_dot * tl.div_rn(k_r * k_inv, k_safe_norm), 0.0)
                dkx = gk * k_c[:, None] - k_coeff[:, None] * kf
                tl.store(DKX_ptr + kv_off, dkx.to(DKX_ptr.dtype.element_ty), mask=mask_kvm[:, None])

                vf = tl.load(V_ptr + kv_off, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                gv = tl.load(DV_ptr + kv_off, mask=mask_kvm[:, None], other=0.0).to(tl.float32)
                v_rstd = tl.rsqrt(tl.sum(vf * vf, axis=1) * inv_hd + eps)
                v_dot = tl.sum(gv * vf, axis=1)
                v_coeff = (v_dot * inv_hd) * (v_rstd * v_rstd * v_rstd)
                dvx = gv * v_rstd[:, None] - v_coeff[:, None] * vf
                tl.store(DVX_ptr + kv_off, dvx.to(DVX_ptr.dtype.element_ty), mask=mask_kvm[:, None])

    @triton.jit(do_not_specialize=["N", "Q_CTAS"])
    def _fused_q_rel_clip_fwd_kernel(
        Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr,
        QO_ptr, RO_ptr,
        N, qk_clip, rel_clip, Q_CTAS,
        GRID_QH: tl.constexpr,
        GRID_RH: tl.constexpr,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        BM_Q: tl.constexpr,
        BH_Q: tl.constexpr,
        Q_TILES: tl.constexpr,
        BM_R: tl.constexpr,
        BH_R: tl.constexpr,
        R_TILES: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        HAS_Q_HMASK: tl.constexpr = (H % BH_Q) != 0
        HAS_R_HMASK: tl.constexpr = (H % BH_R) != 0
        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        if pid < Q_CTAS:
            pid_g = pid // GRID_QH
            pid_h = pid % GRID_QH
            offs_hd = tl.arange(0, HD)
            tl.max_contiguous(offs_hd, HD)
            heads = pid_h * BH_Q + tl.arange(0, BH_Q)
            qs_idx = heads[:, None] * HD + offs_hd[None, :]
            if HAS_Q_HMASK:
                qs = tl.load(QS_ptr + qs_idx, mask=(heads < H)[:, None], other=0.0).to(tl.float32)
            else:
                qs = tl.load(QS_ptr + qs_idx).to(tl.float32)

            offs_qm = tl.arange(0, BM_Q)
            q_row_base = pid_g * (Q_TILES * BM_Q)
            q_local_idx = offs_qm[:, None, None] * stride_q + qs_idx[None, :, :]
            q_unroll: tl.constexpr = 2 if Q_TILES >= 2 else 1

            for qt in tl.range(0, Q_TILES, loop_unroll_factor=q_unroll):
                row0 = q_row_base + qt * BM_Q
                q_rows = row0 + offs_qm
                mask_qm = q_rows < N
                q_off = tl.cast(row0, tl.int64) * stride_q + q_local_idx
                if HAS_Q_HMASK:
                    mask_q = (mask_qm[:, None] & (heads < H)[None, :])[:, :, None]
                else:
                    mask_q = mask_qm[:, None, None]

                q_raw = tl.load(Q_ptr + q_off, mask=mask_q, other=0.0).to(tl.float32)
                qf = q_raw * qs[None, :, :]
                q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=2))
                q_c = tl.minimum(tl.div_rn(qk_clip, q_norm + 1e-6), 1.0)
                qy = qf * q_c[:, :, None]
                if HAS_LOG_SCALE:
                    ls = tl.load(LS_ptr + q_rows, mask=mask_qm, other=1.0).to(tl.float32)
                    if OUT_BF16:
                        qy = qy.to(tl.bfloat16).to(tl.float32)
                    qy = qy * ls[:, None, None]
                tl.store(QO_ptr + q_off, qy.to(QO_ptr.dtype.element_ty), mask=mask_q)
        else:
            pid_r = pid - Q_CTAS
            pid_rg = pid_r // GRID_RH
            pid_rh = pid_r % GRID_RH
            offs_dr = tl.arange(0, DR)
            tl.max_contiguous(offs_dr, DR)
            heads_r = pid_rh * BH_R + tl.arange(0, BH_R)
            rs_idx = heads_r[:, None] * DR + offs_dr[None, :]
            if HAS_R_HMASK:
                rs = tl.load(RS_ptr + rs_idx, mask=(heads_r < H)[:, None], other=0.0).to(tl.float32)
            else:
                rs = tl.load(RS_ptr + rs_idx).to(tl.float32)

            offs_rm = tl.arange(0, BM_R)
            r_row_base = pid_rg * (R_TILES * BM_R)
            r_local_idx = offs_rm[:, None, None] * stride_r + rs_idx[None, :, :]
            r_unroll: tl.constexpr = 2 if R_TILES >= 2 else 1

            for rt in tl.range(0, R_TILES, loop_unroll_factor=r_unroll):
                r_row0 = r_row_base + rt * BM_R
                r_rows = r_row0 + offs_rm
                mask_rm = r_rows < N
                r_off = tl.cast(r_row0, tl.int64) * stride_r + r_local_idx
                if HAS_R_HMASK:
                    mask_r = (mask_rm[:, None] & (heads_r < H)[None, :])[:, :, None]
                else:
                    mask_r = mask_rm[:, None, None]

                r_raw = tl.load(R_ptr + r_off, mask=mask_r, other=0.0).to(tl.float32)
                rf = r_raw * rs[None, :, :]
                r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=2))
                r_c = tl.minimum(tl.div_rn(rel_clip, r_norm + 1e-6), 1.0)
                ry = rf * r_c[:, :, None]
                if HAS_LOG_SCALE:
                    ls_r = tl.load(LS_ptr + r_rows, mask=mask_rm, other=1.0).to(tl.float32)
                    if OUT_BF16:
                        ry = ry.to(tl.bfloat16).to(tl.float32)
                    ry = ry * ls_r[:, None, None]
                tl.store(RO_ptr + r_off, ry.to(RO_ptr.dtype.element_ty), mask=mask_r)

    @triton.jit(do_not_specialize=["N", "Q_CTAS", "R_PART_BLOCKS16"])
    def _fused_q_rel_clip_bwd_kernel(
        DQ_ptr, DR_ptr, Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr,
        DQX_ptr, DRX_ptr, DS_PART_ptr,
        N, qk_clip, rel_clip, Q_CTAS, R_PART_BLOCKS16,
        GRID_QH: tl.constexpr,
        GRID_RH: tl.constexpr,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        BM_Q: tl.constexpr,
        BH_Q: tl.constexpr,
        Q_TILES: tl.constexpr,
        BM_R: tl.constexpr,
        BH_R: tl.constexpr,
        R_TILES: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        HAS_Q_HMASK: tl.constexpr = (H % BH_Q) != 0
        HAS_R_HMASK: tl.constexpr = (H % BH_R) != 0
        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        if pid < Q_CTAS:
            pid_g = pid // GRID_QH
            pid_h = pid % GRID_QH
            offs_hd = tl.arange(0, HD)
            tl.max_contiguous(offs_hd, HD)
            heads = pid_h * BH_Q + tl.arange(0, BH_Q)
            qs_idx = heads[:, None] * HD + offs_hd[None, :]
            if HAS_Q_HMASK:
                qs = tl.load(QS_ptr + qs_idx, mask=(heads < H)[:, None], other=0.0).to(tl.float32)
            else:
                qs = tl.load(QS_ptr + qs_idx).to(tl.float32)

            acc_dqs_3d = tl.zeros([BM_Q, BH_Q, HD], dtype=tl.float32)
            offs_qm = tl.arange(0, BM_Q)
            q_row_base = pid_g * (Q_TILES * BM_Q)
            q_local_idx = offs_qm[:, None, None] * stride_q + qs_idx[None, :, :]
            q_unroll: tl.constexpr = 2 if Q_TILES >= 2 else 1

            for qt in tl.range(0, Q_TILES, loop_unroll_factor=q_unroll):
                row0 = q_row_base + qt * BM_Q
                q_rows = row0 + offs_qm
                mask_qm = q_rows < N
                q_off = tl.cast(row0, tl.int64) * stride_q + q_local_idx
                if HAS_Q_HMASK:
                    mask_q = (mask_qm[:, None] & (heads < H)[None, :])[:, :, None]
                else:
                    mask_q = mask_qm[:, None, None]

                q_raw = tl.load(Q_ptr + q_off, mask=mask_q, other=0.0).to(tl.float32)
                gq = tl.load(DQ_ptr + q_off, mask=mask_q, other=0.0).to(tl.float32)
                if HAS_LOG_SCALE:
                    ls = tl.load(LS_ptr + q_rows, mask=mask_qm, other=0.0).to(tl.float32)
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
                tl.store(DQX_ptr + q_off, dqx.to(DQX_ptr.dtype.element_ty), mask=mask_q)
                acc_dqs_3d += dqf * q_raw

            acc_dqs = tl.sum(acc_dqs_3d, axis=0)
            q_part_base = tl.cast(pid_g, tl.int64) * stride_q
            if HAS_Q_HMASK:
                tl.store(DS_PART_ptr + q_part_base + qs_idx, acc_dqs, mask=(heads < H)[:, None])
            else:
                tl.store(DS_PART_ptr + q_part_base + qs_idx, acc_dqs)
        else:
            pid_r = pid - Q_CTAS
            pid_rg = pid_r // GRID_RH
            pid_rh = pid_r % GRID_RH
            offs_dr = tl.arange(0, DR)
            tl.max_contiguous(offs_dr, DR)
            heads_r = pid_rh * BH_R + tl.arange(0, BH_R)
            rs_idx = heads_r[:, None] * DR + offs_dr[None, :]
            if HAS_R_HMASK:
                rs = tl.load(RS_ptr + rs_idx, mask=(heads_r < H)[:, None], other=0.0).to(tl.float32)
            else:
                rs = tl.load(RS_ptr + rs_idx).to(tl.float32)

            acc_drs_3d = tl.zeros([BM_R, BH_R, DR], dtype=tl.float32)
            offs_rm = tl.arange(0, BM_R)
            r_row_base = pid_rg * (R_TILES * BM_R)
            r_local_idx = offs_rm[:, None, None] * stride_r + rs_idx[None, :, :]
            r_unroll: tl.constexpr = 2 if R_TILES >= 2 else 1

            for rt in tl.range(0, R_TILES, loop_unroll_factor=r_unroll):
                r_row0 = r_row_base + rt * BM_R
                r_rows = r_row0 + offs_rm
                mask_rm = r_rows < N
                r_off = tl.cast(r_row0, tl.int64) * stride_r + r_local_idx
                if HAS_R_HMASK:
                    mask_r = (mask_rm[:, None] & (heads_r < H)[None, :])[:, :, None]
                else:
                    mask_r = mask_rm[:, None, None]

                r_raw = tl.load(R_ptr + r_off, mask=mask_r, other=0.0).to(tl.float32)
                gr = tl.load(DR_ptr + r_off, mask=mask_r, other=0.0).to(tl.float32)
                if HAS_LOG_SCALE:
                    ls_r = tl.load(LS_ptr + r_rows, mask=mask_rm, other=0.0).to(tl.float32)
                    gr = gr * ls_r[:, None, None]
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
                tl.store(DRX_ptr + r_off, drx.to(DRX_ptr.dtype.element_ty), mask=mask_r)
                acc_drs_3d += drf * r_raw

            acc_drs = tl.sum(acc_drs_3d, axis=0)
            r_part_base = tl.cast(R_PART_BLOCKS16, tl.int64) * 16 + tl.cast(pid_rg, tl.int64) * stride_r
            if HAS_R_HMASK:
                tl.store(DS_PART_ptr + r_part_base + rs_idx, acc_drs, mask=(heads_r < H)[:, None])
            else:
                tl.store(DS_PART_ptr + r_part_base + rs_idx, acc_drs)

    @triton.jit(do_not_specialize=["num_q_splits", "num_r_splits", "R_PART_BLOCKS16"])
    def _reduce_q_rel_scales_kernel(
        DS_PART_ptr, DQS_ptr, DRS_ptr,
        num_q_splits, num_r_splits, R_PART_BLOCKS16,
        Q_ELEMS: tl.constexpr,
        R_ELEMS: tl.constexpr,
        Q_CTAS_E: tl.constexpr,
        NUM_Q_STEPS: tl.constexpr,
        NUM_R_STEPS: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_E: tl.constexpr,
        Q_UNROLL: tl.constexpr,
        R_UNROLL: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        offs_s0 = tl.arange(0, BLOCK_S)

        if pid_e < Q_CTAS_E:
            offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
            tl.max_contiguous(offs_e, BLOCK_E)
            mask_e = offs_e < Q_ELEMS
            tile_idx = tl.cast(offs_s0[:, None], tl.int64) * Q_ELEMS + offs_e[None, :]
            acc = tl.zeros([BLOCK_S, BLOCK_E], dtype=tl.float32)
            for step in tl.range(0, NUM_Q_STEPS, loop_unroll_factor=Q_UNROLL):
                s_base = step * BLOCK_S
                offs_s = s_base + offs_s0
                mask_se = (offs_s[:, None] < num_q_splits) & mask_e[None, :]
                base_off = tl.cast(s_base, tl.int64) * Q_ELEMS
                acc += tl.load((DS_PART_ptr + base_off) + tile_idx, mask=mask_se, other=0.0)
            out = tl.sum(acc, axis=0)
            tl.store(DQS_ptr + offs_e, out.to(DQS_ptr.dtype.element_ty), mask=mask_e)
        else:
            pid_re = pid_e - Q_CTAS_E
            offs_re = pid_re * BLOCK_E + tl.arange(0, BLOCK_E)
            tl.max_contiguous(offs_re, BLOCK_E)
            mask_re = offs_re < R_ELEMS
            r_root = DS_PART_ptr + tl.cast(R_PART_BLOCKS16, tl.int64) * 16
            tile_idx_r = tl.cast(offs_s0[:, None], tl.int64) * R_ELEMS + offs_re[None, :]
            acc_r = tl.zeros([BLOCK_S, BLOCK_E], dtype=tl.float32)
            for step in tl.range(0, NUM_R_STEPS, loop_unroll_factor=R_UNROLL):
                s_base = step * BLOCK_S
                offs_s = s_base + offs_s0
                mask_se = (offs_s[:, None] < num_r_splits) & mask_re[None, :]
                base_off = tl.cast(s_base, tl.int64) * R_ELEMS
                acc_r += tl.load((r_root + base_off) + tile_idx_r, mask=mask_se, other=0.0)
            out_r = tl.sum(acc_r, axis=0)
            tl.store(DRS_ptr + offs_re, out_r.to(DRS_ptr.dtype.element_ty), mask=mask_re)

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
def _launch_reduce_scales_v6(
    ds_part: torch.Tensor,
    dqs_out: torch.Tensor,
    drs_out: torch.Tensor,
    num_q_splits: int,
    num_r_splits: int,
    r_part_blocks16: int,
    q_elems: int,
    r_elems: int,
    is_cuda: bool,
    use_wrap: bool = False,
) -> None:
    block_s, block_e, q_steps, r_steps, q_unroll, r_unroll = _pick_reduce_scales_v6_cfg(
        num_q_splits, num_r_splits, q_elems, is_cuda
    )
    q_ctas_e = triton.cdiv(q_elems, block_e)
    r_ctas_e = triton.cdiv(r_elems, block_e)
    kfn_red = wrap_triton(_reduce_q_rel_scales_kernel) if use_wrap else _reduce_q_rel_scales_kernel
    kfn_red[(q_ctas_e + r_ctas_e,)](
        ds_part, dqs_out, drs_out,
        num_q_splits, num_r_splits, r_part_blocks16,
        Q_ELEMS=q_elems,
        R_ELEMS=r_elems,
        Q_CTAS_E=q_ctas_e,
        NUM_Q_STEPS=q_steps,
        NUM_R_STEPS=r_steps,
        BLOCK_S=block_s,
        BLOCK_E=block_e,
        Q_UNROLL=q_unroll,
        R_UNROLL=r_unroll,
        num_warps=4,
    )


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

    bm_q, bh_q, q_tiles, bm_r, bh_r, r_tiles, mkv, kv_tiles = _pick_het_fwd_cfg(
        N, H, KV, HD, DR, q_raw.is_cuda
    )
    grid_qh = triton.cdiv(H, bh_q)
    grid_rh = triton.cdiv(H, bh_r)
    q_ctas = triton.cdiv(N, q_tiles * bm_q) * grid_qh
    r_ctas = triton.cdiv(N, r_tiles * bm_r) * grid_rh
    qr_ctas = q_ctas + r_ctas
    kv_ctas = triton.cdiv(total_kv, kv_tiles * mkv)

    kfn = wrap_triton(_het_qkv_rel_fwd_kernel) if use_wrap else _het_qkv_rel_fwd_kernel
    kfn[(qr_ctas + kv_ctas,)](
        q_c, qs_c, r_c, rs_c, ls_c, k_c, v_c,
        q_out, r_out, k_out, v_out,
        N, total_kv, float(qk_clip), float(rel_clip), float(eps), float(1.0 / HD), q_ctas, qr_ctas,
        GRID_QH=grid_qh,
        GRID_RH=grid_rh,
        H=H,
        HD=HD,
        DR=DR,
        BM_Q=bm_q,
        BH_Q=bh_q,
        Q_TILES=q_tiles,
        BM_R=bm_r,
        BH_R=bh_r,
        R_TILES=r_tiles,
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

    bm_q, bh_q, q_tiles, bm_r, bh_r, r_tiles, mkv, kv_tiles = _pick_het_bwd_cfg(
        N, H, KV, HD, DR, q_raw.is_cuda
    )
    grid_qn = triton.cdiv(N, q_tiles * bm_q)
    grid_qh = triton.cdiv(H, bh_q)
    grid_rn = triton.cdiv(N, r_tiles * bm_r)
    grid_rh = triton.cdiv(H, bh_r)
    q_ctas = grid_qn * grid_qh
    r_ctas = grid_rn * grid_rh
    qr_ctas = q_ctas + r_ctas
    kv_ctas = triton.cdiv(total_kv, kv_tiles * mkv)

    q_elems = H * HD
    r_elems = H * DR
    r_part_blocks16 = (grid_qn * q_elems + 15) // 16
    ds_part = torch.empty((r_part_blocks16 * 16 + grid_rn * r_elems,), dtype=torch.float32, device=q_raw.device)

    kfn_bwd = wrap_triton(_het_qkv_rel_bwd_kernel) if use_wrap else _het_qkv_rel_bwd_kernel
    kfn_bwd[(qr_ctas + kv_ctas,)](
        dq_c, dr_c, dk_c, dv_c,
        q_c, qs_c, r_c, rs_c, ls_c, k_c, v_c,
        dq_out, dr_out, dk_out, dv_out, ds_part,
        N, total_kv, float(qk_clip), float(rel_clip), float(eps), float(1.0 / HD),
        q_ctas, qr_ctas, r_part_blocks16,
        GRID_QH=grid_qh,
        GRID_RH=grid_rh,
        H=H,
        HD=HD,
        DR=DR,
        BM_Q=bm_q,
        BH_Q=bh_q,
        Q_TILES=q_tiles,
        BM_R=bm_r,
        BH_R=bh_r,
        R_TILES=r_tiles,
        MKV=mkv,
        KV_TILES=kv_tiles,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=4,
    )

    dqs_out = torch.empty(q_scale.shape, dtype=q_scale.dtype, device=q_raw.device)
    drs_out = torch.empty(rel_scale.shape, dtype=rel_scale.dtype, device=q_raw.device)
    _launch_reduce_scales_v6(
        ds_part, dqs_out, drs_out, grid_qn, grid_rn, r_part_blocks16,
        q_elems, r_elems, q_raw.is_cuda, use_wrap=use_wrap,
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

    bm_q, bh_q, q_tiles, bm_r, bh_r, r_tiles = _pick_q_rel_cfg(
        N, H, HD, DR, q_raw.is_cuda, is_bwd=False
    )
    grid_qh = triton.cdiv(H, bh_q)
    grid_rh = triton.cdiv(H, bh_r)
    q_ctas = triton.cdiv(N, q_tiles * bm_q) * grid_qh
    r_ctas = triton.cdiv(N, r_tiles * bm_r) * grid_rh

    kfn = wrap_triton(_fused_q_rel_clip_fwd_kernel) if use_wrap else _fused_q_rel_clip_fwd_kernel
    kfn[(q_ctas + r_ctas,)](
        q_c, qs_c, r_c, rs_c, ls_c,
        q_out, r_out,
        N, float(qk_clip), float(rel_clip), q_ctas,
        GRID_QH=grid_qh,
        GRID_RH=grid_rh,
        H=H,
        HD=HD,
        DR=DR,
        BM_Q=bm_q,
        BH_Q=bh_q,
        Q_TILES=q_tiles,
        BM_R=bm_r,
        BH_R=bh_r,
        R_TILES=r_tiles,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=4,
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

    bm_q, bh_q, q_tiles, bm_r, bh_r, r_tiles = _pick_q_rel_cfg(
        N, H, HD, DR, q_raw.is_cuda, is_bwd=True
    )
    grid_qn = triton.cdiv(N, q_tiles * bm_q)
    grid_qh = triton.cdiv(H, bh_q)
    grid_rn = triton.cdiv(N, r_tiles * bm_r)
    grid_rh = triton.cdiv(H, bh_r)
    q_ctas = grid_qn * grid_qh
    r_ctas = grid_rn * grid_rh

    q_elems = H * HD
    r_elems = H * DR
    r_part_blocks16 = (grid_qn * q_elems + 15) // 16
    ds_part = torch.empty((r_part_blocks16 * 16 + grid_rn * r_elems,), dtype=torch.float32, device=q_raw.device)

    kfn_bwd = wrap_triton(_fused_q_rel_clip_bwd_kernel) if use_wrap else _fused_q_rel_clip_bwd_kernel
    kfn_bwd[(q_ctas + r_ctas,)](
        dq_c, dr_c, q_c, qs_c, r_c, rs_c, ls_c,
        dq_out, dr_out, ds_part,
        N, float(qk_clip), float(rel_clip), q_ctas, r_part_blocks16,
        GRID_QH=grid_qh,
        GRID_RH=grid_rh,
        H=H,
        HD=HD,
        DR=DR,
        BM_Q=bm_q,
        BH_Q=bh_q,
        Q_TILES=q_tiles,
        BM_R=bm_r,
        BH_R=bh_r,
        R_TILES=r_tiles,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=4,
    )

    dqs_out = torch.empty(q_scale.shape, dtype=q_scale.dtype, device=q_raw.device)
    drs_out = torch.empty(rel_scale.shape, dtype=rel_scale.dtype, device=q_raw.device)
    _launch_reduce_scales_v6(
        ds_part, dqs_out, drs_out, grid_qn, grid_rn, r_part_blocks16,
        q_elems, r_elems, q_raw.is_cuda, use_wrap=use_wrap,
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

    mkv, kv_tiles, nw = _pick_kv_2d_cfg(total_rows, HD, k_conv.is_cuda, is_bwd=False)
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

    mkv, kv_tiles, nw = _pick_kv_2d_cfg(total_rows, HD, k_conv.is_cuda, is_bwd=True)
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
