"""Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm (`sr-38`, Area A5 Part C).

Exact-math replacements for the four pre-attention non-GEMM stages in `_sliding_attn_pre` and `_full_attn_pre`:
  1. `fused_q_rel_clip`: fuses `q = scaled_l2_clip(q_raw, q_scale, qk_clip)` (`[N, H, HD]`) and
     `rel_states = scaled_l2_clip(rel_raw, rel_scale, rel_clip)` (`[N, H, DR]`), plus optional full-attention
     `* log_scale[:, None, None]` (preserving exact intermediate BF16 rounding when input/output dtype is BF16).
     Forward runs in 1 kernel launch with zero auxiliary saved norm buffers; backward runs in 1 split-N SM90 kernel
     keeping `[BM, BH, HD]` and `[BM, BH, DR]` accumulators in registers with zero in-loop barriers, followed by one
     deterministic L2-resident `.sum(0)` over a compact packed `[SPLIT_N, H * (HD + DR)]` FP32 buffer (eliminating
     Inductor's `[N, H, HD]` and `[N, H, DR]` FP32 HBM materializations).
  2. `fused_kv_clip_norm`: fuses `k = l2_clip(k_conv, qk_clip)` (`[N, KV, HD]`) and
     `v = unweighted_rms_norm_f32(v_conv, eps).to(dt)` (`[N, KV, HD]`) into 1 forward launch and 1 backward launch
     with zero auxiliary saved buffers.

All ops use constexpr contiguous row strides so SM90 emits 128-bit `ld.global.v4.b32` / `st.global.v4.b32` transfers
with 0 register spills, and are registered via `torch.library.custom_op` (`mutates_args=()`), `register_fake`, and
`register_autograd` so `M.compile_blocks()`, `1.2B` split `grad_ckpt`, and `torch.inference_mode()` (`grad_modes = 0.0`)
work without graph breaks or version-counter side effects.
"""
from __future__ import annotations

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


def _pick_bh(H: int) -> int:
    if H % 4 == 0:
        return 4
    if H % 2 == 0:
        return 2
    return 1


def _pick_8_elems_per_thread(bh: int, hd: int) -> tuple[int, int]:
    """Choose (BM, num_warps) so BM * bh * hd == 256 * num_warps (8 BF16 elements/thread -> ld.global.v4.b32)
    while keeping each (m, h) row inside a single warp (zero cross-warp barriers on axis=2)."""
    row_elems = bh * hd
    if row_elems <= 64:
        return 8, 2
    if row_elems <= 128:
        return 4, 2
    if row_elems <= 256:
        return 2, 2
    if row_elems <= 512:
        return 2, 4
    return 1, 4


def _pick_q_rel_cfg(N: int, H: int, HD: int, is_cuda: bool) -> tuple[int, int, int, int]:
    bh = _pick_bh(H)
    bm, nw = _pick_8_elems_per_thread(bh, HD)
    if not is_cuda:
        rows = max(bm, triton.cdiv(N, 2) if N > bm else bm)
        rows = ((rows + bm - 1) // bm) * bm
        return bm, bh, rows, nw
    gh = H // bh
    target_splits = 128 if N >= 16384 else max(1, min(64, triton.cdiv(N, bm * 8)))
    if gh == 1 and N >= 32768:
        target_splits = 256
    tiles_per_split = max(1, triton.cdiv(triton.cdiv(N, bm), target_splits))
    rows = tiles_per_split * bm
    return bm, bh, rows, nw


def _pick_kv_cfg(KV: int, HD: int) -> tuple[int, int, int]:
    bkv = _pick_bh(KV)
    bm, nw = _pick_8_elems_per_thread(bkv, HD)
    return bm, bkv, nw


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


# ----------------------------------------------------------------------------- SM90 Triton Kernels
if _HAS_TRITON:

    @triton.jit
    def _fused_q_rel_clip_fwd_kernel(
        Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr,
        QO_ptr, RO_ptr,
        N, qk_clip, rel_clip,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        BM: tl.constexpr,
        BH: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)

        rows = pid_m * BM + tl.arange(0, BM)
        heads = pid_h * BH + tl.arange(0, BH)
        mask_m = rows < N
        mask_h = heads < H
        mask_mh = mask_m[:, None] & mask_h[None, :]

        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        if HAS_LOG_SCALE:
            ls = tl.load(LS_ptr + rows, mask=mask_m, other=1.0).to(tl.float32)

        # ---- Stage 1: Q scaled_l2_clip (+ optional log_scale) ----
        offs_qd = tl.arange(0, HD)
        qs_idx = heads[:, None] * HD + offs_qd[None, :]
        qs = tl.load(QS_ptr + qs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        q_off = rows[:, None, None].to(tl.int64) * stride_q + qs_idx[None, :, :]
        q_raw = tl.load(Q_ptr + q_off, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
        qf = q_raw * qs[None, :, :]
        q_norm = tl.sqrt_rn(tl.sum(qf * qf, axis=2))
        q_scale_clip = tl.minimum(tl.div_rn(qk_clip, q_norm + 1e-6), 1.0)
        qy = qf * q_scale_clip[:, :, None]
        if HAS_LOG_SCALE:
            if OUT_BF16:
                qy = qy.to(tl.bfloat16).to(tl.float32)
            qy = qy * ls[:, None, None]
        tl.store(QO_ptr + q_off, qy.to(QO_ptr.dtype.element_ty), mask=mask_mh[:, :, None])

        # ---- Stage 2: rel_states scaled_l2_clip (+ optional log_scale) ----
        offs_rd = tl.arange(0, DR)
        rs_idx = heads[:, None] * DR + offs_rd[None, :]
        rs = tl.load(RS_ptr + rs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        r_off = rows[:, None, None].to(tl.int64) * stride_r + rs_idx[None, :, :]
        r_raw = tl.load(R_ptr + r_off, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
        rf = r_raw * rs[None, :, :]
        r_norm = tl.sqrt_rn(tl.sum(rf * rf, axis=2))
        r_scale_clip = tl.minimum(tl.div_rn(rel_clip, r_norm + 1e-6), 1.0)
        ry = rf * r_scale_clip[:, :, None]
        if HAS_LOG_SCALE:
            if OUT_BF16:
                ry = ry.to(tl.bfloat16).to(tl.float32)
            ry = ry * ls[:, None, None]
        tl.store(RO_ptr + r_off, ry.to(RO_ptr.dtype.element_ty), mask=mask_mh[:, :, None])

    @triton.jit
    def _fused_q_rel_clip_bwd_kernel(
        DQ_ptr, DR_ptr, Q_ptr, QS_ptr, R_ptr, RS_ptr, LS_ptr,
        DQX_ptr, DRX_ptr, DS_PART_ptr,
        N, qk_clip, rel_clip,
        H: tl.constexpr,
        HD: tl.constexpr,
        DR: tl.constexpr,
        ROWS: tl.constexpr,
        BM: tl.constexpr,
        BH: tl.constexpr,
        HAS_LOG_SCALE: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_h = tl.program_id(1)

        heads = pid_h * BH + tl.arange(0, BH)
        mask_h = heads < H

        stride_q: tl.constexpr = H * HD
        stride_r: tl.constexpr = H * DR

        offs_qd = tl.arange(0, HD)
        qs_idx = heads[:, None] * HD + offs_qd[None, :]
        qs = tl.load(QS_ptr + qs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        offs_rd = tl.arange(0, DR)
        rs_idx = heads[:, None] * DR + offs_rd[None, :]
        rs = tl.load(RS_ptr + rs_idx, mask=mask_h[:, None], other=0.0).to(tl.float32)

        acc_dqs = tl.zeros([BM, BH, HD], dtype=tl.float32)
        acc_drs = tl.zeros([BM, BH, DR], dtype=tl.float32)

        row_base = pid_g * ROWS
        for tile in tl.range(0, ROWS // BM, loop_unroll_factor=1):
            rows = row_base + tile * BM + tl.arange(0, BM)
            mask_m = rows < N
            mask_mh = mask_m[:, None] & mask_h[None, :]

            if HAS_LOG_SCALE:
                ls = tl.load(LS_ptr + rows, mask=mask_m, other=0.0).to(tl.float32)

            # ---- Q backward ----
            q_off = rows[:, None, None].to(tl.int64) * stride_q + qs_idx[None, :, :]
            q_raw = tl.load(Q_ptr + q_off, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
            gq = tl.load(DQ_ptr + q_off, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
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
            tl.store(DQX_ptr + q_off, dqx.to(DQX_ptr.dtype.element_ty), mask=mask_mh[:, :, None])
            acc_dqs += dqf * q_raw

            # ---- rel_states backward ----
            r_off = rows[:, None, None].to(tl.int64) * stride_r + rs_idx[None, :, :]
            r_raw = tl.load(R_ptr + r_off, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
            gr = tl.load(DR_ptr + r_off, mask=mask_mh[:, :, None], other=0.0).to(tl.float32)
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
            tl.store(DRX_ptr + r_off, drx.to(DRX_ptr.dtype.element_ty), mask=mask_mh[:, :, None])
            acc_drs += drf * r_raw

        part_stride: tl.constexpr = H * (HD + DR)
        part_base = pid_g.to(tl.int64) * part_stride
        tl.store(DS_PART_ptr + part_base + qs_idx, tl.sum(acc_dqs, axis=0), mask=mask_h[:, None])
        tl.store(DS_PART_ptr + part_base + (H * HD) + rs_idx, tl.sum(acc_drs, axis=0), mask=mask_h[:, None])

    @triton.jit
    def _fused_kv_clip_norm_fwd_kernel(
        K_ptr, V_ptr, KO_ptr, VO_ptr,
        N, qk_clip, eps, inv_hd,
        KV: tl.constexpr,
        HD: tl.constexpr,
        BM: tl.constexpr,
        BKV: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)

        rows = pid_m * BM + tl.arange(0, BM)
        heads = pid_h * BKV + tl.arange(0, BKV)
        offs_d = tl.arange(0, HD)
        mask_m = rows < N
        mask_h = heads < KV
        mask_3d = (mask_m[:, None] & mask_h[None, :])[:, :, None]

        stride_kv: tl.constexpr = KV * HD
        kv_off = rows[:, None, None].to(tl.int64) * stride_kv + heads[None, :, None] * HD + offs_d[None, None, :]

        # ---- K l2_clip ----
        kf = tl.load(K_ptr + kv_off, mask=mask_3d, other=0.0).to(tl.float32)
        k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=2))
        k_c = tl.minimum(tl.div_rn(qk_clip, k_norm + 1e-6), 1.0)
        ky = kf * k_c[:, :, None]
        tl.store(KO_ptr + kv_off, ky.to(KO_ptr.dtype.element_ty), mask=mask_3d)

        # ---- V unweighted_rms_norm ----
        vf = tl.load(V_ptr + kv_off, mask=mask_3d, other=0.0).to(tl.float32)
        v_ms = tl.sum(vf * vf, axis=2) * inv_hd
        v_rstd = tl.rsqrt(v_ms + eps)
        vy = vf * v_rstd[:, :, None]
        tl.store(VO_ptr + kv_off, vy.to(VO_ptr.dtype.element_ty), mask=mask_3d)

    @triton.jit
    def _fused_kv_clip_norm_bwd_kernel(
        DK_ptr, DV_ptr, K_ptr, V_ptr, DKX_ptr, DVX_ptr,
        N, qk_clip, eps, inv_hd,
        KV: tl.constexpr,
        HD: tl.constexpr,
        BM: tl.constexpr,
        BKV: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)

        rows = pid_m * BM + tl.arange(0, BM)
        heads = pid_h * BKV + tl.arange(0, BKV)
        offs_d = tl.arange(0, HD)
        mask_m = rows < N
        mask_h = heads < KV
        mask_3d = (mask_m[:, None] & mask_h[None, :])[:, :, None]

        stride_kv: tl.constexpr = KV * HD
        kv_off = rows[:, None, None].to(tl.int64) * stride_kv + heads[None, :, None] * HD + offs_d[None, None, :]

        # ---- K l2_clip backward ----
        kf = tl.load(K_ptr + kv_off, mask=mask_3d, other=0.0).to(tl.float32)
        gk = tl.load(DK_ptr + kv_off, mask=mask_3d, other=0.0).to(tl.float32)
        k_norm = tl.sqrt_rn(tl.sum(kf * kf, axis=2))
        k_inv = tl.div_rn(1.0, k_norm + 1e-6)
        k_r = qk_clip * k_inv
        k_c = tl.minimum(k_r, 1.0)
        k_dot = tl.sum(gk * kf, axis=2)
        k_active = (k_r <= 1.0) & (k_norm > 0.0)
        k_safe_norm = tl.where(k_active, k_norm, 1.0)
        k_coeff = tl.where(k_active, k_dot * tl.div_rn(k_r * k_inv, k_safe_norm), 0.0)
        dkx = gk * k_c[:, :, None] - k_coeff[:, :, None] * kf
        tl.store(DKX_ptr + kv_off, dkx.to(DKX_ptr.dtype.element_ty), mask=mask_3d)

        # ---- V unweighted_rms_norm backward ----
        vf = tl.load(V_ptr + kv_off, mask=mask_3d, other=0.0).to(tl.float32)
        gv = tl.load(DV_ptr + kv_off, mask=mask_3d, other=0.0).to(tl.float32)
        v_ms = tl.sum(vf * vf, axis=2) * inv_hd
        v_rstd = tl.rsqrt(v_ms + eps)
        v_dot = tl.sum(gv * vf, axis=2)
        v_coeff = (v_dot * inv_hd) * (v_rstd * v_rstd * v_rstd)
        dvx = gv * v_rstd[:, :, None] - v_coeff[:, :, None] * vf
        tl.store(DVX_ptr + kv_off, dvx.to(DVX_ptr.dtype.element_ty), mask=mask_3d)


# ----------------------------------------------------------------------------- torch.library.custom_op Registrations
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

    q_c = q_raw.contiguous()
    r_c = rel_raw.contiguous()
    qs_c = q_scale.contiguous()
    rs_c = rel_scale.contiguous()
    ls_c = log_scale.contiguous() if has_log_scale else q_c
    q_out = torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device)
    r_out = torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device)

    bm, bh, _, nw = _pick_q_rel_cfg(N, H, HD, q_raw.is_cuda)
    grid = (triton.cdiv(N, bm), triton.cdiv(H, bh))
    _fused_q_rel_clip_fwd_kernel[grid](
        q_c, qs_c, r_c, rs_c, ls_c,
        q_out, r_out,
        N, float(qk_clip), float(rel_clip),
        H=H, HD=HD, DR=DR, BM=bm, BH=bh,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=nw,
    )
    return q_out, r_out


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

    q_c = q_raw.contiguous()
    r_c = rel_raw.contiguous()
    dq_c = dq.contiguous()
    dr_c = drel.contiguous()
    qs_c = q_scale.contiguous()
    rs_c = rel_scale.contiguous()
    ls_c = log_scale.contiguous() if has_log_scale else q_c

    dq_out = torch.empty((N, H, HD), dtype=q_raw.dtype, device=q_raw.device)
    dr_out = torch.empty((N, H, DR), dtype=rel_raw.dtype, device=rel_raw.device)

    bm, bh, rows, nw = _pick_q_rel_cfg(N, H, HD, q_raw.is_cuda)
    grid_n = triton.cdiv(N, rows)
    grid_h = triton.cdiv(H, bh)
    total_scale_elems = H * (HD + DR)
    ds_part = torch.empty((grid_n, total_scale_elems), dtype=torch.float32, device=q_raw.device)

    _fused_q_rel_clip_bwd_kernel[(grid_n, grid_h)](
        dq_c, dr_c, q_c, qs_c, r_c, rs_c, ls_c,
        dq_out, dr_out, ds_part,
        N, float(qk_clip), float(rel_clip),
        H=H, HD=HD, DR=DR, ROWS=rows, BM=bm, BH=bh,
        HAS_LOG_SCALE=has_log_scale,
        OUT_BF16=(q_raw.dtype == torch.bfloat16),
        num_warps=nw,
    )
    ds_all = ds_part[0] if grid_n == 1 else ds_part.sum(dim=0)
    q_elems = H * HD
    dqs = ds_all[:q_elems].reshape(q_scale.shape).to(dtype=q_scale.dtype, copy=True).contiguous()
    drs = ds_all[q_elems:].reshape(rel_scale.shape).to(dtype=rel_scale.dtype, copy=True).contiguous()
    return dq_out, dqs, dr_out, drs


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


def _setup_q_rel(ctx, inputs, output):
    q_raw, q_scale, rel_raw, rel_scale, log_scale, qk_clip, rel_clip, has_log_scale = inputs
    ctx.qk_clip = float(qk_clip)
    ctx.rel_clip = float(rel_clip)
    ctx.has_log_scale = bool(has_log_scale)
    if has_log_scale:
        ctx.save_for_backward(q_raw, q_scale, rel_raw, rel_scale, log_scale)
    else:
        ctx.save_for_backward(q_raw, q_scale, rel_raw, rel_scale)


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

    k_c = k_conv.contiguous()
    v_c = v_conv.contiguous()
    k_out = torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device)
    v_out = torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device)

    bm, bkv, nw = _pick_kv_cfg(KV, HD)
    grid = (triton.cdiv(N, bm), triton.cdiv(KV, bkv))
    _fused_kv_clip_norm_fwd_kernel[grid](
        k_c, v_c, k_out, v_out,
        N, float(qk_clip), float(eps), float(1.0 / HD),
        KV=KV, HD=HD, BM=bm, BKV=bkv,
        num_warps=nw,
    )
    return k_out, v_out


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

    k_c = k_conv.contiguous()
    v_c = v_conv.contiguous()
    dk_c = dk.contiguous()
    dv_c = dv.contiguous()
    dk_out = torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device)
    dv_out = torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device)

    bm, bkv, nw = _pick_kv_cfg(KV, HD)
    grid = (triton.cdiv(N, bm), triton.cdiv(KV, bkv))
    _fused_kv_clip_norm_bwd_kernel[grid](
        dk_c, dv_c, k_c, v_c, dk_out, dv_out,
        N, float(qk_clip), float(eps), float(1.0 / HD),
        KV=KV, HD=HD, BM=bm, BKV=bkv,
        num_warps=nw,
    )
    return dk_out, dv_out


@fused_kv_clip_norm_bwd_op.register_fake
def _(dk, dv, k_conv, v_conv, qk_clip, eps):
    N, KV, HD = k_conv.shape
    return (
        torch.empty((N, KV, HD), dtype=k_conv.dtype, device=k_conv.device),
        torch.empty((N, KV, HD), dtype=v_conv.dtype, device=v_conv.device),
    )


def _setup_kv(ctx, inputs, output):
    k_conv, v_conv, qk_clip, eps = inputs
    ctx.qk_clip = float(qk_clip)
    ctx.eps = float(eps)
    ctx.save_for_backward(k_conv, v_conv)


def _backward_kv(ctx, dk, dv):
    k_conv, v_conv = ctx.saved_tensors
    if dk is None:
        dk = torch.zeros_like(k_conv)
    if dv is None:
        dv = torch.zeros_like(v_conv)
    dk_conv, dv_conv = fused_kv_clip_norm_bwd_op(dk, dv, k_conv, v_conv, ctx.qk_clip, ctx.eps)
    return dk_conv, dv_conv, None, None


fused_kv_clip_norm_fwd_op.register_autograd(_backward_kv, setup_context=_setup_kv)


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
    return fused_kv_clip_norm_fwd_op(k_conv, v_conv, float(qk_clip), float(eps))
