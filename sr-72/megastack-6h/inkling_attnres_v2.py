"""Triton block attention residuals, RMSNorm, smear lerp, and residual cast-add glue for Inkling 2 Mini.

Provides:
- Single-query and multi-query fused Block Attention Residuals + weighted RMSNorm
- Direct-store 3-query backward reduction (`_ar_nq_sum_store_kernel`) eliminating 132 `.sum`+`.copy_` launches/step
- Zero-aux `no_grad` / `torch.inference_mode` forward fast paths (`STORE_AUX=False`)
- Fused causal 1-tap `smear_gate` lerp and `Block.forward` `bf16_add_f32` / `f32_add_to_dtype` residual glue
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

MAX_FUSED_BLOCKS = 12
_NQ_SCRATCH_BYTES = 128 << 20


def _nq_tile_rows(n, d, nb, nq, rows):
    per_row = (nb + 1) * nq * d * 4
    return min(n, max(1, _NQ_SCRATCH_BYTES // (per_row * rows)) * rows)


def _pick_block_d(D: int) -> int:
    bd = triton.next_power_of_2(D)
    return max(bd, 128)


def _pick_warps(block_d: int) -> int:
    return 8 if block_d >= 512 else 4


def _rows_per_cta(N: int, block_d: int, nb: int, nq: int = 1) -> int:
    if N < 512:
        return 1
    if block_d > 1024 or nq > 1 or nb > 8:
        return 4
    return 8


def _pad_block_ptrs(blocks: list[torch.Tensor], dummy: torch.Tensor) -> tuple[torch.Tensor, ...]:
    nb = len(blocks)
    return tuple(blocks[i] if i < nb else dummy for i in range(MAX_FUSED_BLOCKS))


def _need_grad(*tensors: torch.Tensor | None) -> bool:
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        return False
    for t in tensors:
        if t is not None and t.requires_grad:
            return True
    return False


# ----------------------------------------------------------------------------- Reference / CPU exact implementations
def _ref_block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = F.rms_norm(partial.float(), (partial.shape[-1],), eps=eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def _ref_message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = F.rms_norm(prev_hidden.float(), (prev_hidden.shape[-1],), eps=eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


# ----------------------------------------------------------------------------- SM90 Triton Kernels
if _HAS_TRITON:
    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, RSTD_ptr,
        stride_xn, stride_yn,
        N, D: tl.constexpr, eps,
        HAS_WEIGHT: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                x = tl.load(X_ptr + row * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_ptr + row, rstd)
                y = (x * rstd) * w if HAS_WEIGHT else (x * rstd)
                tl.store(Y_ptr + row * stride_yn + offs_d, y, mask=mask_d)

    @triton.jit
    def _rms_norm_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, RSTD_ptr,
        DX_ptr, DW_PART_ptr,
        stride_dyn, stride_xn, stride_dxn,
        N, D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                x = tl.load(X_ptr + row * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                dy = tl.load(DY_ptr + row * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd = tl.load(RSTD_ptr + row).to(tl.float32)
                x_hat = x * rstd
                if HAS_WEIGHT:
                    dw_acc += dy * x_hat
                    dy_w = dy * w
                else:
                    dy_w = dy
                c1 = tl.sum(dy_w * x_hat, axis=0) * inv_d
                dx = rstd * (dy_w - c1 * x_hat)
                tl.store(DX_ptr + row * stride_dxn + offs_d, dx, mask=mask_d)
        if HAS_WEIGHT:
            tl.store(DW_PART_ptr + pid * D + offs_d, dw_acc, mask=mask_d)

    @triton.jit
    def _ar1_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_yn, stride_probn,
        N, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_P_ptr + row, rstd_p)
                vp = p_raw * rstd_p
                lp = tl.sum(vp * q, axis=0)
                m_max = lp

                b_off = row * stride_bn + offs_d
                if NB > 0:
                    b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l0 = tl.sum(b0 * q, axis=0)
                    m_max = tl.maximum(m_max, l0)
                if NB > 1:
                    b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l1 = tl.sum(b1 * q, axis=0)
                    m_max = tl.maximum(m_max, l1)
                if NB > 2:
                    b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l2 = tl.sum(b2 * q, axis=0)
                    m_max = tl.maximum(m_max, l2)
                if NB > 3:
                    b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l3 = tl.sum(b3 * q, axis=0)
                    m_max = tl.maximum(m_max, l3)
                if NB > 4:
                    b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l4 = tl.sum(b4 * q, axis=0)
                    m_max = tl.maximum(m_max, l4)
                if NB > 5:
                    b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l5 = tl.sum(b5 * q, axis=0)
                    m_max = tl.maximum(m_max, l5)
                if NB > 6:
                    b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l6 = tl.sum(b6 * q, axis=0)
                    m_max = tl.maximum(m_max, l6)
                if NB > 7:
                    b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l7 = tl.sum(b7 * q, axis=0)
                    m_max = tl.maximum(m_max, l7)
                if NB > 8:
                    b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l8 = tl.sum(b8 * q, axis=0)
                    m_max = tl.maximum(m_max, l8)
                if NB > 9:
                    b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l9 = tl.sum(b9 * q, axis=0)
                    m_max = tl.maximum(m_max, l9)
                if NB > 10:
                    b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l10 = tl.sum(b10 * q, axis=0)
                    m_max = tl.maximum(m_max, l10)
                if NB > 11:
                    b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l11 = tl.sum(b11 * q, axis=0)
                    m_max = tl.maximum(m_max, l11)

                ep = tl.exp(lp - m_max)
                denom = ep
                if NB > 0:
                    e0 = tl.exp(l0 - m_max); denom += e0
                if NB > 1:
                    e1 = tl.exp(l1 - m_max); denom += e1
                if NB > 2:
                    e2 = tl.exp(l2 - m_max); denom += e2
                if NB > 3:
                    e3 = tl.exp(l3 - m_max); denom += e3
                if NB > 4:
                    e4 = tl.exp(l4 - m_max); denom += e4
                if NB > 5:
                    e5 = tl.exp(l5 - m_max); denom += e5
                if NB > 6:
                    e6 = tl.exp(l6 - m_max); denom += e6
                if NB > 7:
                    e7 = tl.exp(l7 - m_max); denom += e7
                if NB > 8:
                    e8 = tl.exp(l8 - m_max); denom += e8
                if NB > 9:
                    e9 = tl.exp(l9 - m_max); denom += e9
                if NB > 10:
                    e10 = tl.exp(l10 - m_max); denom += e10
                if NB > 11:
                    e11 = tl.exp(l11 - m_max); denom += e11

                inv_den = 1.0 / denom
                pp = ep * inv_den
                if STORE_AUX:
                    prob_base = PROBS_ptr + row * stride_probn
                    tl.store(prob_base + NB, pp)
                out = pp * vp
                if NB > 0:
                    pr0 = e0 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 0, pr0)
                    out += pr0 * b0
                if NB > 1:
                    pr1 = e1 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 1, pr1)
                    out += pr1 * b1
                if NB > 2:
                    pr2 = e2 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 2, pr2)
                    out += pr2 * b2
                if NB > 3:
                    pr3 = e3 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 3, pr3)
                    out += pr3 * b3
                if NB > 4:
                    pr4 = e4 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 4, pr4)
                    out += pr4 * b4
                if NB > 5:
                    pr5 = e5 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 5, pr5)
                    out += pr5 * b5
                if NB > 6:
                    pr6 = e6 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 6, pr6)
                    out += pr6 * b6
                if NB > 7:
                    pr7 = e7 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 7, pr7)
                    out += pr7 * b7
                if NB > 8:
                    pr8 = e8 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 8, pr8)
                    out += pr8 * b8
                if NB > 9:
                    pr9 = e9 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 9, pr9)
                    out += pr9 * b9
                if NB > 10:
                    pr10 = e10 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 10, pr10)
                    out += pr10 * b10
                if NB > 11:
                    pr11 = e11 * inv_den
                    if STORE_AUX:
                        tl.store(prob_base + 11, pr11)
                    out += pr11 * b11

                if FUSE_LN:
                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    if STORE_AUX:
                        tl.store(RSTD_M_ptr + row, rstd_m)
                    y = (out * rstd_m) * ln_w
                    tl.store(Y_ptr + row * stride_yn + offs_d, y, mask=mask_d)
                else:
                    tl.store(Y_ptr + row * stride_yn + offs_d, out, mask=mask_d)

    @triton.jit
    def _ar1_bwd_kernel(
        DY_ptr, P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        DP_ptr, DQ_PART_ptr, DW_PART_ptr,
        DB0_ptr, DB1_ptr, DB2_ptr, DB3_ptr, DB4_ptr, DB5_ptr,
        DB6_ptr, DB7_ptr, DB8_ptr, DB9_ptr, DB10_ptr, DB11_ptr,
        stride_dyn, stride_pn, stride_bn, stride_probn, stride_dpn, stride_dbn,
        N, D: tl.constexpr, scale,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        ACCUM_B: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q_scaled = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        if FUSE_LN:
            ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.load(RSTD_P_ptr + row).to(tl.float32)
                vp = p_raw * rstd_p
                dy = tl.load(DY_ptr + row * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)

                prob_base = PROBS_ptr + row * stride_probn
                pp = tl.load(prob_base + NB).to(tl.float32)
                b_off = row * stride_bn + offs_d
                if NB > 0:
                    b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr0 = tl.load(prob_base + 0).to(tl.float32)
                if NB > 1:
                    b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr1 = tl.load(prob_base + 1).to(tl.float32)
                if NB > 2:
                    b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr2 = tl.load(prob_base + 2).to(tl.float32)
                if NB > 3:
                    b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr3 = tl.load(prob_base + 3).to(tl.float32)
                if NB > 4:
                    b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr4 = tl.load(prob_base + 4).to(tl.float32)
                if NB > 5:
                    b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr5 = tl.load(prob_base + 5).to(tl.float32)
                if NB > 6:
                    b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr6 = tl.load(prob_base + 6).to(tl.float32)
                if NB > 7:
                    b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr7 = tl.load(prob_base + 7).to(tl.float32)
                if NB > 8:
                    b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr8 = tl.load(prob_base + 8).to(tl.float32)
                if NB > 9:
                    b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr9 = tl.load(prob_base + 9).to(tl.float32)
                if NB > 10:
                    b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr10 = tl.load(prob_base + 10).to(tl.float32)
                if NB > 11:
                    b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    pr11 = tl.load(prob_base + 11).to(tl.float32)

                if FUSE_LN:
                    m_vec = pp * vp
                    if NB > 0: m_vec += pr0 * b0
                    if NB > 1: m_vec += pr1 * b1
                    if NB > 2: m_vec += pr2 * b2
                    if NB > 3: m_vec += pr3 * b3
                    if NB > 4: m_vec += pr4 * b4
                    if NB > 5: m_vec += pr5 * b5
                    if NB > 6: m_vec += pr6 * b6
                    if NB > 7: m_vec += pr7 * b7
                    if NB > 8: m_vec += pr8 * b8
                    if NB > 9: m_vec += pr9 * b9
                    if NB > 10: m_vec += pr10 * b10
                    if NB > 11: m_vec += pr11 * b11
                    rstd_m = tl.load(RSTD_M_ptr + row).to(tl.float32)
                    m_hat = m_vec * rstd_m
                    dw_acc += dy * m_hat
                    dy_w = dy * ln_w
                    c_m = tl.sum(dy_w * m_hat, axis=0) * inv_d
                    dm = rstd_m * (dy_w - c_m * m_hat)
                else:
                    dm = dy

                gp = tl.sum(dm * vp, axis=0)
                g_bar = pp * gp
                if NB > 0: g0 = tl.sum(dm * b0, axis=0); g_bar += pr0 * g0
                if NB > 1: g1 = tl.sum(dm * b1, axis=0); g_bar += pr1 * g1
                if NB > 2: g2 = tl.sum(dm * b2, axis=0); g_bar += pr2 * g2
                if NB > 3: g3 = tl.sum(dm * b3, axis=0); g_bar += pr3 * g3
                if NB > 4: g4 = tl.sum(dm * b4, axis=0); g_bar += pr4 * g4
                if NB > 5: g5 = tl.sum(dm * b5, axis=0); g_bar += pr5 * g5
                if NB > 6: g6 = tl.sum(dm * b6, axis=0); g_bar += pr6 * g6
                if NB > 7: g7 = tl.sum(dm * b7, axis=0); g_bar += pr7 * g7
                if NB > 8: g8 = tl.sum(dm * b8, axis=0); g_bar += pr8 * g8
                if NB > 9: g9 = tl.sum(dm * b9, axis=0); g_bar += pr9 * g9
                if NB > 10: g10 = tl.sum(dm * b10, axis=0); g_bar += pr10 * g10
                if NB > 11: g11 = tl.sum(dm * b11, axis=0); g_bar += pr11 * g11

                dlp = pp * (gp - g_bar)
                dq_row = dlp * vp
                db_off = row * stride_dbn + offs_d
                if NB > 0:
                    dl0 = pr0 * (g0 - g_bar); dq_row += dl0 * b0
                    v0 = (pr0 * dm + dl0 * q_scaled).to(DB0_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v0 = (tl.load(DB0_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v0.to(tl.float32)).to(DB0_ptr.dtype.element_ty)
                    tl.store(DB0_ptr + db_off, v0, mask=mask_d)
                if NB > 1:
                    dl1 = pr1 * (g1 - g_bar); dq_row += dl1 * b1
                    v1 = (pr1 * dm + dl1 * q_scaled).to(DB1_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v1 = (tl.load(DB1_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v1.to(tl.float32)).to(DB1_ptr.dtype.element_ty)
                    tl.store(DB1_ptr + db_off, v1, mask=mask_d)
                if NB > 2:
                    dl2 = pr2 * (g2 - g_bar); dq_row += dl2 * b2
                    v2 = (pr2 * dm + dl2 * q_scaled).to(DB2_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v2 = (tl.load(DB2_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v2.to(tl.float32)).to(DB2_ptr.dtype.element_ty)
                    tl.store(DB2_ptr + db_off, v2, mask=mask_d)
                if NB > 3:
                    dl3 = pr3 * (g3 - g_bar); dq_row += dl3 * b3
                    v3 = (pr3 * dm + dl3 * q_scaled).to(DB3_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v3 = (tl.load(DB3_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v3.to(tl.float32)).to(DB3_ptr.dtype.element_ty)
                    tl.store(DB3_ptr + db_off, v3, mask=mask_d)
                if NB > 4:
                    dl4 = pr4 * (g4 - g_bar); dq_row += dl4 * b4
                    v4 = (pr4 * dm + dl4 * q_scaled).to(DB4_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v4 = (tl.load(DB4_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v4.to(tl.float32)).to(DB4_ptr.dtype.element_ty)
                    tl.store(DB4_ptr + db_off, v4, mask=mask_d)
                if NB > 5:
                    dl5 = pr5 * (g5 - g_bar); dq_row += dl5 * b5
                    v5 = (pr5 * dm + dl5 * q_scaled).to(DB5_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v5 = (tl.load(DB5_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v5.to(tl.float32)).to(DB5_ptr.dtype.element_ty)
                    tl.store(DB5_ptr + db_off, v5, mask=mask_d)
                if NB > 6:
                    dl6 = pr6 * (g6 - g_bar); dq_row += dl6 * b6
                    v6 = (pr6 * dm + dl6 * q_scaled).to(DB6_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v6 = (tl.load(DB6_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v6.to(tl.float32)).to(DB6_ptr.dtype.element_ty)
                    tl.store(DB6_ptr + db_off, v6, mask=mask_d)
                if NB > 7:
                    dl7 = pr7 * (g7 - g_bar); dq_row += dl7 * b7
                    v7 = (pr7 * dm + dl7 * q_scaled).to(DB7_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v7 = (tl.load(DB7_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v7.to(tl.float32)).to(DB7_ptr.dtype.element_ty)
                    tl.store(DB7_ptr + db_off, v7, mask=mask_d)
                if NB > 8:
                    dl8 = pr8 * (g8 - g_bar); dq_row += dl8 * b8
                    v8 = (pr8 * dm + dl8 * q_scaled).to(DB8_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v8 = (tl.load(DB8_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v8.to(tl.float32)).to(DB8_ptr.dtype.element_ty)
                    tl.store(DB8_ptr + db_off, v8, mask=mask_d)
                if NB > 9:
                    dl9 = pr9 * (g9 - g_bar); dq_row += dl9 * b9
                    v9 = (pr9 * dm + dl9 * q_scaled).to(DB9_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v9 = (tl.load(DB9_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v9.to(tl.float32)).to(DB9_ptr.dtype.element_ty)
                    tl.store(DB9_ptr + db_off, v9, mask=mask_d)
                if NB > 10:
                    dl10 = pr10 * (g10 - g_bar); dq_row += dl10 * b10
                    v10 = (pr10 * dm + dl10 * q_scaled).to(DB10_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v10 = (tl.load(DB10_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v10.to(tl.float32)).to(DB10_ptr.dtype.element_ty)
                    tl.store(DB10_ptr + db_off, v10, mask=mask_d)
                if NB > 11:
                    dl11 = pr11 * (g11 - g_bar); dq_row += dl11 * b11
                    v11 = (pr11 * dm + dl11 * q_scaled).to(DB11_ptr.dtype.element_ty)
                    if ACCUM_B:
                        v11 = (tl.load(DB11_ptr + db_off, mask=mask_d, other=0.0).to(tl.float32) + v11.to(tl.float32)).to(DB11_ptr.dtype.element_ty)
                    tl.store(DB11_ptr + db_off, v11, mask=mask_d)

                dq_acc += dq_row * scale
                dvp = pp * dm + dlp * q_scaled
                c_p = tl.sum(dvp * vp, axis=0) * inv_d
                dp = rstd_p * (dvp - c_p * vp)
                tl.store(DP_ptr + row * stride_dpn + offs_d, dp, mask=mask_d)

        tl.store(DQ_PART_ptr + pid * D + offs_d, dq_acc, mask=mask_d)
        if FUSE_LN:
            tl.store(DW_PART_ptr + pid * D + offs_d, dw_acc, mask=mask_d)

    @triton.jit
    def _ar_nq_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_yq, stride_yn, stride_probq, stride_probn,
        N, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Multi-query (`nq = 3` full-attn Q/K/V or `nq = L_loop*4` message_attn_res_all) grid `(ceil(N/R), nq)`."""
        pid_r = tl.program_id(0)
        pid_q = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row0 = pid_r * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                if STORE_AUX and pid_q == 0:
                    tl.store(RSTD_P_ptr + row, rstd_p)
                vp = p_raw * rstd_p
                lp = tl.sum(vp * q, axis=0)
                m_max = lp
                b_off = row * stride_bn + offs_d
                if NB > 0:
                    b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l0 = tl.sum(b0 * q, axis=0); m_max = tl.maximum(m_max, l0)
                if NB > 1:
                    b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l1 = tl.sum(b1 * q, axis=0); m_max = tl.maximum(m_max, l1)
                if NB > 2:
                    b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l2 = tl.sum(b2 * q, axis=0); m_max = tl.maximum(m_max, l2)
                if NB > 3:
                    b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l3 = tl.sum(b3 * q, axis=0); m_max = tl.maximum(m_max, l3)
                if NB > 4:
                    b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l4 = tl.sum(b4 * q, axis=0); m_max = tl.maximum(m_max, l4)
                if NB > 5:
                    b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l5 = tl.sum(b5 * q, axis=0); m_max = tl.maximum(m_max, l5)
                if NB > 6:
                    b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l6 = tl.sum(b6 * q, axis=0); m_max = tl.maximum(m_max, l6)
                if NB > 7:
                    b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l7 = tl.sum(b7 * q, axis=0); m_max = tl.maximum(m_max, l7)
                if NB > 8:
                    b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l8 = tl.sum(b8 * q, axis=0); m_max = tl.maximum(m_max, l8)
                if NB > 9:
                    b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l9 = tl.sum(b9 * q, axis=0); m_max = tl.maximum(m_max, l9)
                if NB > 10:
                    b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l10 = tl.sum(b10 * q, axis=0); m_max = tl.maximum(m_max, l10)
                if NB > 11:
                    b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    l11 = tl.sum(b11 * q, axis=0); m_max = tl.maximum(m_max, l11)

                ep = tl.exp(lp - m_max)
                denom = ep
                if NB > 0: e0 = tl.exp(l0 - m_max); denom += e0
                if NB > 1: e1 = tl.exp(l1 - m_max); denom += e1
                if NB > 2: e2 = tl.exp(l2 - m_max); denom += e2
                if NB > 3: e3 = tl.exp(l3 - m_max); denom += e3
                if NB > 4: e4 = tl.exp(l4 - m_max); denom += e4
                if NB > 5: e5 = tl.exp(l5 - m_max); denom += e5
                if NB > 6: e6 = tl.exp(l6 - m_max); denom += e6
                if NB > 7: e7 = tl.exp(l7 - m_max); denom += e7
                if NB > 8: e8 = tl.exp(l8 - m_max); denom += e8
                if NB > 9: e9 = tl.exp(l9 - m_max); denom += e9
                if NB > 10: e10 = tl.exp(l10 - m_max); denom += e10
                if NB > 11: e11 = tl.exp(l11 - m_max); denom += e11

                inv_den = 1.0 / denom
                pp = ep * inv_den
                if STORE_AUX:
                    prob_base = PROBS_ptr + pid_q * stride_probq + row * stride_probn
                    tl.store(prob_base + NB, pp)
                out = pp * vp
                if NB > 0:
                    pr0 = e0 * inv_den
                    if STORE_AUX: tl.store(prob_base + 0, pr0)
                    out += pr0 * b0
                if NB > 1:
                    pr1 = e1 * inv_den
                    if STORE_AUX: tl.store(prob_base + 1, pr1)
                    out += pr1 * b1
                if NB > 2:
                    pr2 = e2 * inv_den
                    if STORE_AUX: tl.store(prob_base + 2, pr2)
                    out += pr2 * b2
                if NB > 3:
                    pr3 = e3 * inv_den
                    if STORE_AUX: tl.store(prob_base + 3, pr3)
                    out += pr3 * b3
                if NB > 4:
                    pr4 = e4 * inv_den
                    if STORE_AUX: tl.store(prob_base + 4, pr4)
                    out += pr4 * b4
                if NB > 5:
                    pr5 = e5 * inv_den
                    if STORE_AUX: tl.store(prob_base + 5, pr5)
                    out += pr5 * b5
                if NB > 6:
                    pr6 = e6 * inv_den
                    if STORE_AUX: tl.store(prob_base + 6, pr6)
                    out += pr6 * b6
                if NB > 7:
                    pr7 = e7 * inv_den
                    if STORE_AUX: tl.store(prob_base + 7, pr7)
                    out += pr7 * b7
                if NB > 8:
                    pr8 = e8 * inv_den
                    if STORE_AUX: tl.store(prob_base + 8, pr8)
                    out += pr8 * b8
                if NB > 9:
                    pr9 = e9 * inv_den
                    if STORE_AUX: tl.store(prob_base + 9, pr9)
                    out += pr9 * b9
                if NB > 10:
                    pr10 = e10 * inv_den
                    if STORE_AUX: tl.store(prob_base + 10, pr10)
                    out += pr10 * b10
                if NB > 11:
                    pr11 = e11 * inv_den
                    if STORE_AUX: tl.store(prob_base + 11, pr11)
                    out += pr11 * b11

                y_off = pid_q * stride_yq + row * stride_yn + offs_d
                if FUSE_LN:
                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    if STORE_AUX:
                        tl.store(RSTD_M_ptr + pid_q * N + row, rstd_m)
                    tl.store(Y_ptr + y_off, (out * rstd_m) * ln_w, mask=mask_d)
                else:
                    tl.store(Y_ptr + y_off, out, mask=mask_d)

    @triton.jit
    def _ar_nq_bwd_kernel(
        DY_ptr, P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        DP_PART_ptr, DQ_PART_ptr, DW_PART_ptr,
        DB0_PART_ptr, DB1_PART_ptr, DB2_PART_ptr, DB3_PART_ptr, DB4_PART_ptr, DB5_PART_ptr,
        DB6_PART_ptr, DB7_PART_ptr, DB8_PART_ptr, DB9_PART_ptr, DB10_PART_ptr, DB11_PART_ptr,
        stride_dyq, stride_dyn, stride_pn, stride_bn, stride_probq, stride_probn,
        stride_dpq, stride_dpn, stride_dbq, stride_dbn,
        N, D: tl.constexpr, NUM_R_CTAS, stride_rmq, scale,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Write per-query gradients and per-CTA parameter gradient contributions."""
        pid_r = tl.program_id(0)
        pid_q = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q_scaled = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        if FUSE_LN:
            ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row0 = pid_r * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.load(RSTD_P_ptr + row).to(tl.float32)
                vp = p_raw * rstd_p
                dy = tl.load(DY_ptr + pid_q * stride_dyq + row * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)

                prob_base = PROBS_ptr + pid_q * stride_probq + row * stride_probn
                pp = tl.load(prob_base + NB).to(tl.float32)
                b_off = row * stride_bn + offs_d
                if NB > 0: b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr0 = tl.load(prob_base + 0).to(tl.float32)
                if NB > 1: b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr1 = tl.load(prob_base + 1).to(tl.float32)
                if NB > 2: b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr2 = tl.load(prob_base + 2).to(tl.float32)
                if NB > 3: b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr3 = tl.load(prob_base + 3).to(tl.float32)
                if NB > 4: b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr4 = tl.load(prob_base + 4).to(tl.float32)
                if NB > 5: b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr5 = tl.load(prob_base + 5).to(tl.float32)
                if NB > 6: b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr6 = tl.load(prob_base + 6).to(tl.float32)
                if NB > 7: b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr7 = tl.load(prob_base + 7).to(tl.float32)
                if NB > 8: b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr8 = tl.load(prob_base + 8).to(tl.float32)
                if NB > 9: b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr9 = tl.load(prob_base + 9).to(tl.float32)
                if NB > 10: b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr10 = tl.load(prob_base + 10).to(tl.float32)
                if NB > 11: b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); pr11 = tl.load(prob_base + 11).to(tl.float32)

                if FUSE_LN:
                    m_vec = pp * vp
                    if NB > 0: m_vec += pr0 * b0
                    if NB > 1: m_vec += pr1 * b1
                    if NB > 2: m_vec += pr2 * b2
                    if NB > 3: m_vec += pr3 * b3
                    if NB > 4: m_vec += pr4 * b4
                    if NB > 5: m_vec += pr5 * b5
                    if NB > 6: m_vec += pr6 * b6
                    if NB > 7: m_vec += pr7 * b7
                    if NB > 8: m_vec += pr8 * b8
                    if NB > 9: m_vec += pr9 * b9
                    if NB > 10: m_vec += pr10 * b10
                    if NB > 11: m_vec += pr11 * b11
                    rstd_m = tl.load(RSTD_M_ptr + pid_q * stride_rmq + row).to(tl.float32)
                    m_hat = m_vec * rstd_m
                    dw_acc += dy * m_hat
                    dy_w = dy * ln_w
                    c_m = tl.sum(dy_w * m_hat, axis=0) * inv_d
                    dm = rstd_m * (dy_w - c_m * m_hat)
                else:
                    dm = dy

                gp = tl.sum(dm * vp, axis=0)
                g_bar = pp * gp
                if NB > 0: g0 = tl.sum(dm * b0, axis=0); g_bar += pr0 * g0
                if NB > 1: g1 = tl.sum(dm * b1, axis=0); g_bar += pr1 * g1
                if NB > 2: g2 = tl.sum(dm * b2, axis=0); g_bar += pr2 * g2
                if NB > 3: g3 = tl.sum(dm * b3, axis=0); g_bar += pr3 * g3
                if NB > 4: g4 = tl.sum(dm * b4, axis=0); g_bar += pr4 * g4
                if NB > 5: g5 = tl.sum(dm * b5, axis=0); g_bar += pr5 * g5
                if NB > 6: g6 = tl.sum(dm * b6, axis=0); g_bar += pr6 * g6
                if NB > 7: g7 = tl.sum(dm * b7, axis=0); g_bar += pr7 * g7
                if NB > 8: g8 = tl.sum(dm * b8, axis=0); g_bar += pr8 * g8
                if NB > 9: g9 = tl.sum(dm * b9, axis=0); g_bar += pr9 * g9
                if NB > 10: g10 = tl.sum(dm * b10, axis=0); g_bar += pr10 * g10
                if NB > 11: g11 = tl.sum(dm * b11, axis=0); g_bar += pr11 * g11

                dlp = pp * (gp - g_bar)
                dq_row = dlp * vp
                db_off = pid_q * stride_dbq + row * stride_dbn + offs_d
                if NB > 0:
                    dl0 = pr0 * (g0 - g_bar); dq_row += dl0 * b0
                    tl.store(DB0_PART_ptr + db_off, pr0 * dm + dl0 * q_scaled, mask=mask_d)
                if NB > 1:
                    dl1 = pr1 * (g1 - g_bar); dq_row += dl1 * b1
                    tl.store(DB1_PART_ptr + db_off, pr1 * dm + dl1 * q_scaled, mask=mask_d)
                if NB > 2:
                    dl2 = pr2 * (g2 - g_bar); dq_row += dl2 * b2
                    tl.store(DB2_PART_ptr + db_off, pr2 * dm + dl2 * q_scaled, mask=mask_d)
                if NB > 3:
                    dl3 = pr3 * (g3 - g_bar); dq_row += dl3 * b3
                    tl.store(DB3_PART_ptr + db_off, pr3 * dm + dl3 * q_scaled, mask=mask_d)
                if NB > 4:
                    dl4 = pr4 * (g4 - g_bar); dq_row += dl4 * b4
                    tl.store(DB4_PART_ptr + db_off, pr4 * dm + dl4 * q_scaled, mask=mask_d)
                if NB > 5:
                    dl5 = pr5 * (g5 - g_bar); dq_row += dl5 * b5
                    tl.store(DB5_PART_ptr + db_off, pr5 * dm + dl5 * q_scaled, mask=mask_d)
                if NB > 6:
                    dl6 = pr6 * (g6 - g_bar); dq_row += dl6 * b6
                    tl.store(DB6_PART_ptr + db_off, pr6 * dm + dl6 * q_scaled, mask=mask_d)
                if NB > 7:
                    dl7 = pr7 * (g7 - g_bar); dq_row += dl7 * b7
                    tl.store(DB7_PART_ptr + db_off, pr7 * dm + dl7 * q_scaled, mask=mask_d)
                if NB > 8:
                    dl8 = pr8 * (g8 - g_bar); dq_row += dl8 * b8
                    tl.store(DB8_PART_ptr + db_off, pr8 * dm + dl8 * q_scaled, mask=mask_d)
                if NB > 9:
                    dl9 = pr9 * (g9 - g_bar); dq_row += dl9 * b9
                    tl.store(DB9_PART_ptr + db_off, pr9 * dm + dl9 * q_scaled, mask=mask_d)
                if NB > 10:
                    dl10 = pr10 * (g10 - g_bar); dq_row += dl10 * b10
                    tl.store(DB10_PART_ptr + db_off, pr10 * dm + dl10 * q_scaled, mask=mask_d)
                if NB > 11:
                    dl11 = pr11 * (g11 - g_bar); dq_row += dl11 * b11
                    tl.store(DB11_PART_ptr + db_off, pr11 * dm + dl11 * q_scaled, mask=mask_d)

                dq_acc += dq_row * scale
                dvp = pp * dm + dlp * q_scaled
                c_p = tl.sum(dvp * vp, axis=0) * inv_d
                dp = rstd_p * (dvp - c_p * vp)
                tl.store(DP_PART_ptr + pid_q * stride_dpq + row * stride_dpn + offs_d, dp, mask=mask_d)

        part_idx = (pid_q * NUM_R_CTAS + pid_r) * D + offs_d
        tl.store(DQ_PART_ptr + part_idx, dq_acc, mask=mask_d)
        if FUSE_LN:
            tl.store(DW_PART_ptr + part_idx, dw_acc, mask=mask_d)

    @triton.jit
    def _ar_nq3_sum_store_kernel(
        SCR_ptr,
        Y0_ptr, Y1_ptr, Y2_ptr, Y3_ptr, Y4_ptr,
        stride_ss, stride_sq,
        n_elem,
        BLOCK: tl.constexpr,
        ACCUM_B: tl.constexpr = False,
    ):
        """Fused 3-query sum + direct cast/accum store for `states <= 5` (`Y0` may be FP32, `Y1..Y4` BF16/FP32)."""
        pid_x = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs = pid_x * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        base = pid_s.to(tl.int64) * stride_ss + offs.to(tl.int64)
        a = tl.load(SCR_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(SCR_ptr + base + stride_sq, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(SCR_ptr + base + 2 * stride_sq, mask=mask, other=0.0).to(tl.float32)
        total = (a + b) + c
        total = tl.where(total == 0.0, 0.0, total)
        if pid_s == 0:
            tl.store(Y0_ptr + offs, total.to(Y0_ptr.dtype.element_ty), mask=mask)
        elif pid_s == 1:
            v1 = total.to(Y1_ptr.dtype.element_ty)
            if ACCUM_B:
                v1 = (tl.load(Y1_ptr + offs, mask=mask, other=0.0).to(tl.float32) + v1.to(tl.float32)).to(Y1_ptr.dtype.element_ty)
            tl.store(Y1_ptr + offs, v1, mask=mask)
        elif pid_s == 2:
            v2 = total.to(Y2_ptr.dtype.element_ty)
            if ACCUM_B:
                v2 = (tl.load(Y2_ptr + offs, mask=mask, other=0.0).to(tl.float32) + v2.to(tl.float32)).to(Y2_ptr.dtype.element_ty)
            tl.store(Y2_ptr + offs, v2, mask=mask)
        elif pid_s == 3:
            v3 = total.to(Y3_ptr.dtype.element_ty)
            if ACCUM_B:
                v3 = (tl.load(Y3_ptr + offs, mask=mask, other=0.0).to(tl.float32) + v3.to(tl.float32)).to(Y3_ptr.dtype.element_ty)
            tl.store(Y3_ptr + offs, v3, mask=mask)
        else:
            v4 = total.to(Y4_ptr.dtype.element_ty)
            if ACCUM_B:
                v4 = (tl.load(Y4_ptr + offs, mask=mask, other=0.0).to(tl.float32) + v4.to(tl.float32)).to(Y4_ptr.dtype.element_ty)
            tl.store(Y4_ptr + offs, v4, mask=mask)

    @triton.jit
    def _bf16_add_f32_kernel(B_ptr, F_ptr, OUT_ptr, n_elem, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(F_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT_ptr + offs, b + f, mask=mask)

    @triton.jit
    def _f32_add_to_dtype_kernel(A_ptr, B_ptr, OUT_ptr, n_elem, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        a = tl.load(A_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT_ptr + offs, (a + b).to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _smear_lerp_fwd_kernel(
        H_ptr, G_ptr, S1_ptr, OUT_ptr,
        stride_hn, stride_gn, stride_s1, stride_on,
        N, D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        h = tl.load(H_ptr + row.to(tl.int64) * stride_hn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + row.to(tl.int64) * stride_gn).to(tl.float32)
        if row > 0:
            s = tl.load(S1_ptr + (row - 1).to(tl.int64) * stride_s1).to(tl.float32)
            hp = tl.load(H_ptr + (row - 1).to(tl.int64) * stride_hn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            prev = hp * s
        else:
            prev = tl.zeros([BLOCK_D], dtype=tl.float32)
        out = (1.0 - g) * h + g * prev
        tl.store(OUT_ptr + row.to(tl.int64) * stride_on + offs_d, out.to(OUT_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _smear_lerp_dh_kernel(
        DY_ptr, G_ptr, S1_ptr, DH_ptr,
        stride_dyn, stride_gn, stride_s1, stride_dhn,
        N, D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        dy = tl.load(DY_ptr + row.to(tl.int64) * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + row.to(tl.int64) * stride_gn).to(tl.float32)
        dh = dy * (1.0 - g)
        if row + 1 < N:
            dy1 = tl.load(DY_ptr + (row + 1).to(tl.int64) * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            g1 = tl.load(G_ptr + (row + 1).to(tl.int64) * stride_gn).to(tl.float32)
            s1 = tl.load(S1_ptr + row.to(tl.int64) * stride_s1).to(tl.float32)
            dh = dh + (dy1 * g1) * s1
        tl.store(DH_ptr + row.to(tl.int64) * stride_dhn + offs_d, dh.to(DH_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _smear_lerp_dg_kernel(
        DY_ptr, H_ptr, S1_ptr, DG_ptr,
        stride_dyn, stride_hn, stride_s1,
        N, D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        dy = tl.load(DY_ptr + row.to(tl.int64) * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        h = tl.load(H_ptr + row.to(tl.int64) * stride_hn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dg_a = -tl.sum(dy * h, axis=0)
        if row > 0:
            s = tl.load(S1_ptr + (row - 1).to(tl.int64) * stride_s1).to(tl.float32)
            hp = tl.load(H_ptr + (row - 1).to(tl.int64) * stride_hn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dg_b = tl.sum(dy * (hp * s), axis=0)
        else:
            dg_b = 0.0
        tl.store(DG_ptr + row, dg_a + dg_b)


# ----------------------------------------------------------------------------- Autograd & Inference Helpers
def _rms_norm_nograd(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    x_c = x.contiguous()
    N, D = x_c.shape
    has_w = weight is not None
    w_c = weight.contiguous() if has_w else x_c
    y = torch.empty((N, D), device=x.device, dtype=out_dtype)
    bd = _pick_block_d(D)
    rows = _rows_per_cta(N, bd, 0, 1)
    _rms_norm_fwd_kernel[(triton.cdiv(N, rows),)](
        x_c, w_c, y, x_c,
        x_c.stride(0), y.stride(0),
        N, D, float(eps),
        HAS_WEIGHT=has_w, STORE_AUX=False, BLOCK_D=bd, ROWS_PER_CTA=rows,
        num_warps=_pick_warps(bd),
    )
    return y


def _ar1_nograd(
    partial: torch.Tensor,
    query: torch.Tensor,
    ln_w: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    blocks: list[torch.Tensor],
) -> torch.Tensor:
    p_c = partial.contiguous()
    q_c = query.contiguous()
    N, D = p_c.shape
    nb = len(blocks)
    b_list = [b.contiguous() for b in blocks]
    fuse_ln = ln_w is not None
    w_c = ln_w.contiguous() if fuse_ln else p_c
    scale = D ** -0.5
    y = torch.empty((N, D), device=p_c.device, dtype=out_dtype if fuse_ln else torch.float32)
    bd = _pick_block_d(D)
    rows = _rows_per_cta(N, bd, nb, 1)
    b_ptrs = _pad_block_ptrs(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    _ar1_fwd_kernel[(triton.cdiv(N, rows),)](
        p_c, q_c, w_c,
        *b_ptrs,
        y, p_c, p_c, p_c,
        p_c.stride(0), stride_bn, y.stride(0), nb + 1,
        N, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=False, BLOCK_D=bd, ROWS_PER_CTA=rows,
        num_warps=_pick_warps(bd),
    )
    return y


def _ar_nq_nograd(
    partial: torch.Tensor,
    query_2d: torch.Tensor,
    ln_w_2d: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    blocks: list[torch.Tensor],
) -> torch.Tensor:
    p_c = partial.contiguous()
    q_c = query_2d.contiguous()
    N, D = p_c.shape
    nq = q_c.shape[0]
    nb = len(blocks)
    b_list = [b.contiguous() for b in blocks]
    fuse_ln = ln_w_2d is not None
    w_c = ln_w_2d.contiguous() if fuse_ln else p_c
    scale = D ** -0.5
    y = torch.empty((nq, N, D), device=p_c.device, dtype=out_dtype)
    bd = _pick_block_d(D)
    rows = _rows_per_cta(N, bd, nb, nq)
    b_ptrs = _pad_block_ptrs(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    _ar_nq_fwd_kernel[(triton.cdiv(N, rows), nq)](
        p_c, q_c, w_c,
        *b_ptrs,
        y, p_c, p_c, p_c,
        p_c.stride(0), stride_bn, y.stride(0), y.stride(1), N * (nb + 1), nb + 1,
        N, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=False, BLOCK_D=bd, ROWS_PER_CTA=rows,
        num_warps=_pick_warps(bd),
    )
    return y


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype):
        x_c = x.contiguous()
        N, D = x_c.shape
        has_w = weight is not None
        w_c = weight.contiguous() if has_w else x_c
        need_bwd = (not torch.is_inference_mode_enabled()) and (x.requires_grad or (has_w and weight.requires_grad))
        y = torch.empty((N, D), device=x.device, dtype=out_dtype)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32) if need_bwd else x_c
        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, 0, 1)
        grid = (triton.cdiv(N, rows),)
        _rms_norm_fwd_kernel[grid](
            x_c, w_c, y, rstd,
            x_c.stride(0), y.stride(0),
            N, D, float(eps),
            HAS_WEIGHT=has_w, STORE_AUX=need_bwd, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        if need_bwd:
            ctx.save_for_backward(x_c, w_c if has_w else torch.empty(0, device=x.device), rstd)
        ctx.has_w = has_w
        ctx.x_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c, rstd = ctx.saved_tensors
        dy_c = dy.contiguous()
        N, D = x_c.shape
        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, 0, 1)
        num_ctas = triton.cdiv(N, rows)
        dx = torch.empty((N, D), device=x_c.device, dtype=ctx.x_dtype)
        dw_part = torch.empty((num_ctas, D), device=x_c.device, dtype=torch.float32) if ctx.has_w else x_c
        _rms_norm_bwd_kernel[(num_ctas,)](
            dy_c, x_c, w_c if ctx.has_w else x_c, rstd,
            dx, dw_part,
            dy_c.stride(0), x_c.stride(0), dx.stride(0),
            N, D,
            HAS_WEIGHT=ctx.has_w, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        dw = dw_part.sum(dim=0).to(w_c.dtype) if ctx.has_w else None
        return dx, dw, None, None


class _BlockAttnRes1Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        partial: torch.Tensor,
        query: torch.Tensor,
        ln_w: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
        ds_holder: list | None,
        ds_mode: str,
        *blocks: torch.Tensor,
    ):
        p_c = partial.contiguous()
        q_c = query.contiguous()
        N, D = p_c.shape
        nb = len(blocks)
        b_list = [b.contiguous() for b in blocks]
        fuse_ln = ln_w is not None
        w_c = ln_w.contiguous() if fuse_ln else p_c
        scale = D ** -0.5
        need_bwd = (not torch.is_inference_mode_enabled()) and (
            partial.requires_grad or query.requires_grad or (fuse_ln and ln_w.requires_grad) or any(b.requires_grad for b in blocks)
        )

        y = torch.empty((N, D), device=p_c.device, dtype=out_dtype if fuse_ln else torch.float32)
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32) if need_bwd else p_c
        probs = torch.empty((N, nb + 1), device=p_c.device, dtype=torch.float32) if need_bwd else p_c
        rstd_m = torch.empty((N,), device=p_c.device, dtype=torch.float32) if (need_bwd and fuse_ln) else rstd_p

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, 1)
        num_ctas = triton.cdiv(N, rows)
        b_ptrs = _pad_block_ptrs(b_list, p_c)
        stride_bn = b_list[0].stride(0) if nb > 0 else D
        stride_probn = probs.stride(0) if need_bwd else (nb + 1)

        _ar1_fwd_kernel[(num_ctas,)](
            p_c, q_c, w_c,
            *b_ptrs,
            y, rstd_p, probs, rstd_m,
            p_c.stride(0), stride_bn, y.stride(0), stride_probn,
            N, D, scale, float(eps),
            NB=nb, FUSE_LN=fuse_ln, STORE_AUX=need_bwd, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        if need_bwd:
            saved_w = w_c if fuse_ln else torch.empty(0, device=p_c.device)
            saved_rm = rstd_m if fuse_ln else torch.empty(0, device=p_c.device)
            ctx.save_for_backward(p_c, q_c, saved_w, rstd_p, probs, saved_rm, *b_list)
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.p_dtype = partial.dtype
        ctx.q_dtype = query.dtype
        ctx.b_dtypes = [b.dtype for b in blocks]
        ctx.ds_holder = ds_holder
        ctx.ds_mode = ds_mode
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        p_c, q_c, w_c, rstd_p, probs, rstd_m = saved[:6]
        b_list = list(saved[6:])
        nb = ctx.nb
        fuse_ln = ctx.fuse_ln
        ds_mode = ctx.ds_mode
        ds_holder = ctx.ds_holder
        dy_c = dy.contiguous()
        N, D = p_c.shape
        scale = D ** -0.5

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, 1)
        num_ctas = triton.cdiv(N, rows)

        dp = torch.empty((N, D), device=p_c.device, dtype=ctx.p_dtype)
        dq_part = torch.empty((num_ctas, D), device=p_c.device, dtype=torch.float32)
        dw_part = torch.empty((num_ctas, D), device=p_c.device, dtype=torch.float32) if fuse_ln else dq_part

        use_bank = (ds_mode != "none") and (ds_holder is not None) and (nb > 0)
        if use_bank:
            bank = ds_holder[0]
            if ds_mode == "init" or bank is None:
                bank = torch.empty((nb, N, D), device=p_c.device, dtype=ctx.b_dtypes[0])
                ds_holder[0] = bank
                accum_b = False
            else:
                accum_b = True
            db_list = [bank[i] for i in range(nb)]
        else:
            accum_b = False
            db_list = [torch.empty((N, D), device=p_c.device, dtype=dt) for dt in ctx.b_dtypes]

        b_ptrs = _pad_block_ptrs(b_list, p_c)
        db_ptrs = _pad_block_ptrs(db_list, dp)
        stride_bn = b_list[0].stride(0) if nb > 0 else D
        stride_dbn = db_list[0].stride(0) if nb > 0 else D

        _ar1_bwd_kernel[(num_ctas,)](
            dy_c, p_c, q_c, w_c if fuse_ln else p_c,
            *b_ptrs,
            rstd_p, probs, rstd_m if fuse_ln else rstd_p,
            dp, dq_part, dw_part,
            *db_ptrs,
            dy_c.stride(0), p_c.stride(0), stride_bn, probs.stride(0), dp.stride(0), stride_dbn,
            N, D, scale,
            NB=nb, FUSE_LN=fuse_ln, BLOCK_D=bd, ROWS_PER_CTA=rows, ACCUM_B=accum_b,
            num_warps=_pick_warps(bd),
        )
        dq = dq_part.sum(dim=0).to(ctx.q_dtype)
        dw = dw_part.sum(dim=0).to(w_c.dtype) if fuse_ln else None
        if use_bank:
            if ds_mode == "pop_last":
                last_db = db_list[nb - 1]
                if nb == 1:
                    ds_holder[0] = None
                return (dp, dq, dw, None, None, None, None, *([None] * (nb - 1)), last_db)
            return (dp, dq, dw, None, None, None, None, *([None] * nb))
        return (dp, dq, dw, None, None, None, None, *db_list)


class _BlockAttnResNQFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        partial: torch.Tensor,
        query_2d: torch.Tensor,
        ln_w_2d: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
        ds_holder: list | None,
        ds_mode: str,
        *blocks: torch.Tensor,
    ):
        p_c = partial.contiguous()
        q_c = query_2d.contiguous()
        N, D = p_c.shape
        nq = q_c.shape[0]
        nb = len(blocks)
        b_list = [b.contiguous() for b in blocks]
        fuse_ln = ln_w_2d is not None
        w_c = ln_w_2d.contiguous() if fuse_ln else p_c
        scale = D ** -0.5
        need_bwd = (not torch.is_inference_mode_enabled()) and (
            partial.requires_grad or query_2d.requires_grad or (fuse_ln and ln_w_2d.requires_grad) or any(b.requires_grad for b in blocks)
        )

        y = torch.empty((nq, N, D), device=p_c.device, dtype=out_dtype)
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32) if need_bwd else p_c
        probs = torch.empty((nq, N, nb + 1), device=p_c.device, dtype=torch.float32) if need_bwd else p_c
        rstd_m = torch.empty((nq, N), device=p_c.device, dtype=torch.float32) if (need_bwd and fuse_ln) else rstd_p

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, nq)
        num_r = triton.cdiv(N, rows)
        b_ptrs = _pad_block_ptrs(b_list, p_c)
        stride_bn = b_list[0].stride(0) if nb > 0 else D
        stride_probq = probs.stride(0) if need_bwd else (N * (nb + 1))
        stride_probn = probs.stride(1) if need_bwd else (nb + 1)

        _ar_nq_fwd_kernel[(num_r, nq)](
            p_c, q_c, w_c,
            *b_ptrs,
            y, rstd_p, probs, rstd_m,
            p_c.stride(0), stride_bn, y.stride(0), y.stride(1), stride_probq, stride_probn,
            N, D, scale, float(eps),
            NB=nb, FUSE_LN=fuse_ln, STORE_AUX=need_bwd, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        if need_bwd:
            saved_w = w_c if fuse_ln else torch.empty(0, device=p_c.device)
            saved_rm = rstd_m if fuse_ln else torch.empty(0, device=p_c.device)
            ctx.save_for_backward(p_c, q_c, saved_w, rstd_p, probs, saved_rm, *b_list)
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.nq = nq
        ctx.p_dtype = partial.dtype
        ctx.q_dtype = query_2d.dtype
        ctx.b_dtypes = [b.dtype for b in blocks]
        ctx.ds_holder = ds_holder
        ctx.ds_mode = ds_mode
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        p_c, q_c, w_c, rstd_p, probs, rstd_m = saved[:6]
        b_list = list(saved[6:])
        nb, nq, fuse_ln = ctx.nb, ctx.nq, ctx.fuse_ln
        ds_mode = ctx.ds_mode
        ds_holder = ctx.ds_holder
        dy_c = dy.contiguous()
        N, D = p_c.shape
        scale = D ** -0.5

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, nq)
        num_r = triton.cdiv(N, rows)

        tile = _nq_tile_rows(N, D, nb, nq, rows)
        scratch = torch.empty((nb + 1, nq, tile, D), device=p_c.device, dtype=torch.float32)
        use_bank = (ds_mode == "accum") and (ds_holder is not None) and (ds_holder[0] is not None) and (nb > 0)
        if use_bank:
            bank = ds_holder[0]
            outputs = [torch.empty_like(p_c), *[bank[i] for i in range(nb)]]
        else:
            outputs = [torch.empty_like(t) for t in (p_c, *b_list)]
        dq_part = torch.empty((nq, num_r, D), device=p_c.device, dtype=torch.float32)
        dw_part = torch.empty_like(dq_part) if fuse_ln else dq_part
        dp_part, *db_parts = scratch.unbind(0)
        db_ptrs = _pad_block_ptrs(db_parts, dp_part)
        use_fast_sum = nq == 3 and (nb + 1) <= 5

        for start in range(0, N, tile):
            length = min(tile, N - start)
            b_ptrs = _pad_block_ptrs([t[start:] for t in b_list], p_c)
            _ar_nq_bwd_kernel[(triton.cdiv(length, rows), nq)](
                dy_c[:, start:], p_c[start:], q_c, w_c if fuse_ln else p_c,
                *b_ptrs,
                rstd_p[start:], probs[:, start:], rstd_m[:, start:] if fuse_ln else rstd_p,
                dp_part, dq_part[:, start // rows:], dw_part[:, start // rows:],
                *db_ptrs,
                dy_c.stride(0), dy_c.stride(1), D, D, probs.stride(0), probs.stride(1),
                tile * D, D, tile * D, D,
                length, D, num_r, N, scale,
                NB=nb, FUSE_LN=fuse_ln, BLOCK_D=bd, ROWS_PER_CTA=rows,
                num_warps=_pick_warps(bd),
            )
            if use_fast_sum:
                n_elem = length * D
                y0 = outputs[0][start:start + length]
                y1 = outputs[1][start:start + length] if nb >= 1 else y0
                y2 = outputs[2][start:start + length] if nb >= 2 else y0
                y3 = outputs[3][start:start + length] if nb >= 3 else y0
                y4 = outputs[4][start:start + length] if nb >= 4 else y0
                _ar_nq3_sum_store_kernel[(triton.cdiv(n_elem, 1024), nb + 1)](
                    scratch,
                    y0, y1, y2, y3, y4,
                    scratch.stride(0), scratch.stride(1),
                    n_elem,
                    BLOCK=1024,
                    ACCUM_B=use_bank,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                outputs[0][start:start + length].copy_(scratch[0, :, :length].sum(dim=0))
                for k_i in range(nb):
                    dst_s = outputs[k_i + 1][start:start + length]
                    val_b = scratch[k_i + 1, :, :length].sum(dim=0).to(dst_s.dtype)
                    if use_bank:
                        dst_s.copy_((dst_s.float() + val_b.float()).to(dst_s.dtype))
                    else:
                        dst_s.copy_(val_b)
        dp, *dbs = outputs
        dq = dq_part.sum(dim=1).to(ctx.q_dtype)
        dw = dw_part.sum(dim=1).to(w_c.dtype) if fuse_ln else None
        if use_bank:
            return (dp, dq, dw, None, None, None, None, *([None] * nb))
        return (dp, dq, dw, None, None, None, None, *dbs)


class _BF16AddF32Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b: torch.Tensor, f: torch.Tensor):
        b_c = b if b.is_contiguous() else b.contiguous()
        f_c = f if f.is_contiguous() else f.contiguous()
        out = torch.empty_like(f_c, dtype=torch.float32)
        n_elem = out.numel()
        if n_elem > 0:
            _bf16_add_f32_kernel[(triton.cdiv(n_elem, 1024),)](
                b_c, f_c, out, n_elem, BLOCK=1024, num_warps=4, enable_fp_fusion=False
            )
        ctx.b_dtype = b.dtype
        ctx.need_b = b.requires_grad
        ctx.need_f = f.requires_grad
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        db = dy.to(ctx.b_dtype) if ctx.need_b else None
        df = dy if ctx.need_f else None
        return db, df


class _F32AddToDtypeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype):
        a_c = a if a.is_contiguous() else a.contiguous()
        b_c = b if b.is_contiguous() else b.contiguous()
        out = torch.empty(a_c.shape, device=a_c.device, dtype=out_dtype)
        n_elem = out.numel()
        if n_elem > 0:
            _f32_add_to_dtype_kernel[(triton.cdiv(n_elem, 1024),)](
                a_c, b_c, out, n_elem, BLOCK=1024, num_warps=4, enable_fp_fusion=False
            )
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        ctx.need_a = a.requires_grad
        ctx.need_b = b.requires_grad
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        dy_f = dy.float() if (ctx.need_a or ctx.need_b) else None
        da = dy_f.to(ctx.a_dtype) if ctx.need_a else None
        db = dy_f.to(ctx.b_dtype) if ctx.need_b else None
        return da, db, None


class _SmearLerpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, g_sm: torch.Tensor, same1: torch.Tensor, out_dtype: torch.dtype):
        h_c = h if h.stride(-1) == 1 else h.contiguous()
        g_c = g_sm.contiguous()
        N, D = h_c.shape
        out = torch.empty((N, D), device=h_c.device, dtype=out_dtype)
        s1_ptr = same1 if same1.numel() > 0 else g_c
        s1_st = same1.stride(0) if same1.numel() > 0 else 0
        bd = _pick_block_d(D)
        if N > 0:
            _smear_lerp_fwd_kernel[(N,)](
                h_c, g_c, s1_ptr, out,
                h_c.stride(0), g_c.stride(0), s1_st, out.stride(0),
                N, D, BLOCK_D=bd, num_warps=_pick_warps(bd), enable_fp_fusion=False,
            )
        need_bwd = (not torch.is_inference_mode_enabled()) and (h.requires_grad or g_sm.requires_grad)
        if need_bwd:
            ctx.save_for_backward(h_c, g_c, same1)
        ctx.h_dtype = h.dtype
        ctx.need_h = h.requires_grad
        ctx.need_g = g_sm.requires_grad
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h_c, g_c, same1 = ctx.saved_tensors
        dy_c = dy if dy.stride(-1) == 1 else dy.contiguous()
        N, D = h_c.shape
        s1_ptr = same1 if same1.numel() > 0 else g_c
        s1_st = same1.stride(0) if same1.numel() > 0 else 0
        bd = _pick_block_d(D)
        nw = _pick_warps(bd)
        dh = None
        dg = None
        if ctx.need_h:
            dh = torch.empty((N, D), device=h_c.device, dtype=ctx.h_dtype)
            if N > 0:
                _smear_lerp_dh_kernel[(N,)](
                    dy_c, g_c, s1_ptr, dh,
                    dy_c.stride(0), g_c.stride(0), s1_st, dh.stride(0),
                    N, D, BLOCK_D=bd, num_warps=nw, enable_fp_fusion=False,
                )
        if ctx.need_g:
            dg = torch.empty((N, 1), device=h_c.device, dtype=g_c.dtype)
            if N > 0:
                _smear_lerp_dg_kernel[(N,)](
                    dy_c, h_c, s1_ptr, dg,
                    dy_c.stride(0), h_c.stride(0), s1_st,
                    N, D, BLOCK_D=bd, num_warps=nw, enable_fp_fusion=False,
                )
        return dh, dg, None, None


# ----------------------------------------------------------------------------- Public Drop-In Entrypoints
def _use_triton(x: torch.Tensor, nb: int = 0) -> bool:
    on_dev = x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
    return bool(_HAS_TRITON and on_dev and nb <= MAX_FUSED_BLOCKS and x.shape[-1] <= 2048)


def bf16_add_f32(b: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    if not _use_triton(b, 0) or f.dtype != torch.float32:
        return b.float() + f
    if not _need_grad(b, f):
        b_c = b if b.is_contiguous() else b.contiguous()
        f_c = f if f.is_contiguous() else f.contiguous()
        out = torch.empty_like(f_c, dtype=torch.float32)
        n_elem = out.numel()
        if n_elem > 0:
            _bf16_add_f32_kernel[(triton.cdiv(n_elem, 1024),)](
                b_c, f_c, out, n_elem, BLOCK=1024, num_warps=4, enable_fp_fusion=False
            )
        return out
    return _BF16AddF32Fn.apply(b, f)


def f32_add_to_dtype(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if not _use_triton(a, 0) or a.dtype != torch.float32 or b.dtype != torch.float32:
        return (a + b).to(out_dtype)
    if not _need_grad(a, b):
        a_c = a if a.is_contiguous() else a.contiguous()
        b_c = b if b.is_contiguous() else b.contiguous()
        out = torch.empty(a_c.shape, device=a_c.device, dtype=out_dtype)
        n_elem = out.numel()
        if n_elem > 0:
            _f32_add_to_dtype_kernel[(triton.cdiv(n_elem, 1024),)](
                a_c, b_c, out, n_elem, BLOCK=1024, num_warps=4, enable_fp_fusion=False
            )
        return out
    return _F32AddToDtypeFn.apply(a, b, out_dtype)


def smear_gate(
    hidden_states: torch.Tensor,
    smear_proj: torch.Tensor,
    smear_bias: torch.Tensor,
    same1: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    g_sm = 0.20 * torch.sigmoid(
        F.linear(hidden_states, smear_proj.unsqueeze(0).to(out_dtype)).float() + smear_bias.float()
    )
    if not _use_triton(hidden_states, 0) or hidden_states.ndim != 2:
        if hidden_states.shape[0] > 1:
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
        else:
            prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
        return ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(out_dtype)
    if not _need_grad(hidden_states, g_sm):
        h_c = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        g_c = g_sm.contiguous()
        N, D = h_c.shape
        out = torch.empty((N, D), device=h_c.device, dtype=out_dtype)
        s1_ptr = same1 if same1.numel() > 0 else g_c
        s1_st = same1.stride(0) if same1.numel() > 0 else 0
        bd = _pick_block_d(D)
        if N > 0:
            _smear_lerp_fwd_kernel[(N,)](
                h_c, g_c, s1_ptr, out,
                h_c.stride(0), g_c.stride(0), s1_st, out.stride(0),
                N, D, BLOCK_D=bd, num_warps=_pick_warps(bd), enable_fp_fusion=False,
            )
        return out
    return _SmearLerpFn.apply(hidden_states, g_sm, same1, out_dtype)


def rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    od = x.dtype if out_dtype is None else out_dtype
    if _use_triton(x, 0) and x.ndim == 2:
        if not _need_grad(x, weight):
            return _rms_norm_nograd(x, weight, eps, od)
        return _TritonRMSNormFn.apply(x, weight, eps, od)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=weight.float(), eps=eps).to(od)


def unweighted_rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    if _use_triton(x, 0) and x.ndim == 2:
        if not _need_grad(x):
            return _rms_norm_nograd(x, None, eps, out_dtype)
        return _TritonRMSNormFn.apply(x, None, eps, out_dtype)
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(out_dtype)


def block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6):
    nb = len(normed_blocks)
    if not _use_triton(partial, nb):
        return _ref_block_attn_res(normed_blocks, partial, query, eps)
    if query.ndim == 1:
        if not _need_grad(partial, query, *normed_blocks):
            return _ar1_nograd(partial, query, None, eps, torch.float32, normed_blocks)
        return _BlockAttnRes1Fn.apply(partial, query, None, eps, torch.float32, None, "none", *normed_blocks)
    q2 = query.squeeze(1)
    if not _need_grad(partial, q2, *normed_blocks):
        return _ar_nq_nograd(partial, q2, None, eps, torch.float32, normed_blocks).unbind(0)
    y = _BlockAttnResNQFn.apply(partial, q2, None, eps, torch.float32, None, "none", *normed_blocks)
    return y.unbind(0)


def block_attn_res_rms_norm(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor | None,
    ln_weight: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
    ds_holder: list | None = None,
    ds_mode: str = "none",
) -> torch.Tensor:
    if query is None:
        return rms_norm_bf16(partial, ln_weight, eps, out_dtype)
    nb = len(normed_blocks)
    if _use_triton(partial, nb):
        if not _need_grad(partial, query, ln_weight, *normed_blocks):
            return _ar1_nograd(partial, query, ln_weight, eps, out_dtype, normed_blocks)
        return _BlockAttnRes1Fn.apply(partial, query, ln_weight, eps, out_dtype, ds_holder, ds_mode, *normed_blocks)
    h = _ref_block_attn_res(normed_blocks, partial, query, eps)
    return F.rms_norm(h.float(), (h.shape[-1],), weight=ln_weight.float(), eps=eps).to(out_dtype)


def block_attn_res_rms_norm_3way(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query_3: torch.Tensor | None,
    q_ln_w: torch.Tensor,
    k_ln_w: torch.Tensor,
    v_ln_w: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
    ds_holder: list | None = None,
    ds_mode: str = "none",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if query_3 is None:
        return (
            rms_norm_bf16(partial, q_ln_w, eps, out_dtype),
            rms_norm_bf16(partial, k_ln_w, eps, out_dtype),
            rms_norm_bf16(partial, v_ln_w, eps, out_dtype),
        )
    nb = len(normed_blocks)
    if _use_triton(partial, nb):
        q2 = query_3.squeeze(1)
        w3 = torch.stack([q_ln_w, k_ln_w, v_ln_w], dim=0)
        if not _need_grad(partial, q2, w3, *normed_blocks):
            y = _ar_nq_nograd(partial, q2, w3, eps, out_dtype, normed_blocks)
            return y[0], y[1], y[2]
        y = _BlockAttnResNQFn.apply(partial, q2, w3, eps, out_dtype, ds_holder, ds_mode, *normed_blocks)
        return y[0], y[1], y[2]
    qh, kh, vh = _ref_block_attn_res(normed_blocks, partial, query_3, eps)
    D = partial.shape[-1]
    return (
        F.rms_norm(qh.float(), (D,), weight=q_ln_w.float(), eps=eps).to(out_dtype),
        F.rms_norm(kh.float(), (D,), weight=k_ln_w.float(), eps=eps).to(out_dtype),
        F.rms_norm(vh.float(), (D,), weight=v_ln_w.float(), eps=eps).to(out_dtype),
    )


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    nb = len(prev_normed_blocks)
    L_loop, Q_num, D = queries.shape
    if (L_loop * Q_num <= 3 or not torch.is_grad_enabled()) and _use_triton(prev_hidden, nb):
        q2 = queries.reshape(L_loop * Q_num, D)
        if not _need_grad(prev_hidden, q2, *prev_normed_blocks):
            return _ar_nq_nograd(prev_hidden, q2, None, eps, torch.bfloat16, prev_normed_blocks).reshape(L_loop, Q_num, -1, D)
        y = _BlockAttnResNQFn.apply(prev_hidden, q2, None, eps, torch.bfloat16, None, "none", *prev_normed_blocks)
        return y.reshape(L_loop, Q_num, -1, D)
    return _ref_message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps)


# ----------------------------------------------------------------------------- Optional Patch Helper (kept for compatibility)
def _mlp_normed_impl(
    h_bf16: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    static_sconv_fn,
):
    gate = F.linear(h_bf16, wg.to(torch.bfloat16)).float()
    up = F.linear(h_bf16, wu.to(torch.bfloat16)).float()
    act = ((torch.tanh(gate / gate_cap) * gate_cap) * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv_fn(out, pm_sconv_w, same1, same2, same3).float()
