"""Triton block attention residuals and RMSNorm for Inkling 2 Mini.

The kernels process a full hidden row, optionally applying weighted RMSNorm
before writing the residual mixture. Multi-query backward writes per-query
partial gradients in row tiles. The reusable (nb + 1) * nq scratch vectors
are limited to 128 MiB, separate from output and parameter-gradient buffers. Cross-pass
message mixing with more than three queries uses PyTorch when gradients are
enabled. CPU and unsupported sizes also use PyTorch implementations.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    import sr37_attnres_fwd_smear as _SR37
    _SR37.ENABLED = False
except Exception:
    _SR37 = None


def set_kernel_set(kernel_set: str) -> None:
    if _SR37 is not None:
        _SR37.ENABLED = (kernel_set in ("gd_a5b", "gd_a5")) and (os.environ.get("SR37_DISABLE", "0") != "1")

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
                prob_base = PROBS_ptr + row * stride_probn
                tl.store(prob_base + NB, pp)
                out = pp * vp
                if NB > 0:
                    pr0 = e0 * inv_den; tl.store(prob_base + 0, pr0); out += pr0 * b0
                if NB > 1:
                    pr1 = e1 * inv_den; tl.store(prob_base + 1, pr1); out += pr1 * b1
                if NB > 2:
                    pr2 = e2 * inv_den; tl.store(prob_base + 2, pr2); out += pr2 * b2
                if NB > 3:
                    pr3 = e3 * inv_den; tl.store(prob_base + 3, pr3); out += pr3 * b3
                if NB > 4:
                    pr4 = e4 * inv_den; tl.store(prob_base + 4, pr4); out += pr4 * b4
                if NB > 5:
                    pr5 = e5 * inv_den; tl.store(prob_base + 5, pr5); out += pr5 * b5
                if NB > 6:
                    pr6 = e6 * inv_den; tl.store(prob_base + 6, pr6); out += pr6 * b6
                if NB > 7:
                    pr7 = e7 * inv_den; tl.store(prob_base + 7, pr7); out += pr7 * b7
                if NB > 8:
                    pr8 = e8 * inv_den; tl.store(prob_base + 8, pr8); out += pr8 * b8
                if NB > 9:
                    pr9 = e9 * inv_den; tl.store(prob_base + 9, pr9); out += pr9 * b9
                if NB > 10:
                    pr10 = e10 * inv_den; tl.store(prob_base + 10, pr10); out += pr10 * b10
                if NB > 11:
                    pr11 = e11 * inv_den; tl.store(prob_base + 11, pr11); out += pr11 * b11

                if FUSE_LN:
                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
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
                    tl.store(DB0_ptr + db_off, pr0 * dm + dl0 * q_scaled, mask=mask_d)
                if NB > 1:
                    dl1 = pr1 * (g1 - g_bar); dq_row += dl1 * b1
                    tl.store(DB1_ptr + db_off, pr1 * dm + dl1 * q_scaled, mask=mask_d)
                if NB > 2:
                    dl2 = pr2 * (g2 - g_bar); dq_row += dl2 * b2
                    tl.store(DB2_ptr + db_off, pr2 * dm + dl2 * q_scaled, mask=mask_d)
                if NB > 3:
                    dl3 = pr3 * (g3 - g_bar); dq_row += dl3 * b3
                    tl.store(DB3_ptr + db_off, pr3 * dm + dl3 * q_scaled, mask=mask_d)
                if NB > 4:
                    dl4 = pr4 * (g4 - g_bar); dq_row += dl4 * b4
                    tl.store(DB4_ptr + db_off, pr4 * dm + dl4 * q_scaled, mask=mask_d)
                if NB > 5:
                    dl5 = pr5 * (g5 - g_bar); dq_row += dl5 * b5
                    tl.store(DB5_ptr + db_off, pr5 * dm + dl5 * q_scaled, mask=mask_d)
                if NB > 6:
                    dl6 = pr6 * (g6 - g_bar); dq_row += dl6 * b6
                    tl.store(DB6_ptr + db_off, pr6 * dm + dl6 * q_scaled, mask=mask_d)
                if NB > 7:
                    dl7 = pr7 * (g7 - g_bar); dq_row += dl7 * b7
                    tl.store(DB7_ptr + db_off, pr7 * dm + dl7 * q_scaled, mask=mask_d)
                if NB > 8:
                    dl8 = pr8 * (g8 - g_bar); dq_row += dl8 * b8
                    tl.store(DB8_ptr + db_off, pr8 * dm + dl8 * q_scaled, mask=mask_d)
                if NB > 9:
                    dl9 = pr9 * (g9 - g_bar); dq_row += dl9 * b9
                    tl.store(DB9_ptr + db_off, pr9 * dm + dl9 * q_scaled, mask=mask_d)
                if NB > 10:
                    dl10 = pr10 * (g10 - g_bar); dq_row += dl10 * b10
                    tl.store(DB10_ptr + db_off, pr10 * dm + dl10 * q_scaled, mask=mask_d)
                if NB > 11:
                    dl11 = pr11 * (g11 - g_bar); dq_row += dl11 * b11
                    tl.store(DB11_ptr + db_off, pr11 * dm + dl11 * q_scaled, mask=mask_d)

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
                if pid_q == 0:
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
                prob_base = PROBS_ptr + pid_q * stride_probq + row * stride_probn
                tl.store(prob_base + NB, pp)
                out = pp * vp
                if NB > 0: pr0 = e0 * inv_den; tl.store(prob_base + 0, pr0); out += pr0 * b0
                if NB > 1: pr1 = e1 * inv_den; tl.store(prob_base + 1, pr1); out += pr1 * b1
                if NB > 2: pr2 = e2 * inv_den; tl.store(prob_base + 2, pr2); out += pr2 * b2
                if NB > 3: pr3 = e3 * inv_den; tl.store(prob_base + 3, pr3); out += pr3 * b3
                if NB > 4: pr4 = e4 * inv_den; tl.store(prob_base + 4, pr4); out += pr4 * b4
                if NB > 5: pr5 = e5 * inv_den; tl.store(prob_base + 5, pr5); out += pr5 * b5
                if NB > 6: pr6 = e6 * inv_den; tl.store(prob_base + 6, pr6); out += pr6 * b6
                if NB > 7: pr7 = e7 * inv_den; tl.store(prob_base + 7, pr7); out += pr7 * b7
                if NB > 8: pr8 = e8 * inv_den; tl.store(prob_base + 8, pr8); out += pr8 * b8
                if NB > 9: pr9 = e9 * inv_den; tl.store(prob_base + 9, pr9); out += pr9 * b9
                if NB > 10: pr10 = e10 * inv_den; tl.store(prob_base + 10, pr10); out += pr10 * b10
                if NB > 11: pr11 = e11 * inv_den; tl.store(prob_base + 11, pr11); out += pr11 * b11

                y_off = pid_q * stride_yq + row * stride_yn + offs_d
                if FUSE_LN:
                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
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


# ----------------------------------------------------------------------------- Autograd Functions
def _use_sr37(x: torch.Tensor, nb: int = 0) -> bool:
    return bool(_SR37 is not None and _SR37.use_triton(x, nb))


def _any_req_grad(*tensors) -> bool:
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.requires_grad:
            return True
    return False


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype):
        has_w = weight is not None
        if _use_sr37(x, 0):
            y, x_c, w_c, rstd = _SR37.run_rms_norm_fwd(x, weight, eps, out_dtype, store_aux=True)
            ctx.save_for_backward(x_c, w_c if has_w else torch.empty(0, device=x.device), rstd)
            ctx.has_w = has_w
            ctx.x_dtype = x.dtype
            return y
        x_c = x.contiguous()
        N, D = x_c.shape
        w_c = weight.contiguous() if has_w else x_c
        y = torch.empty((N, D), device=x.device, dtype=out_dtype)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, 0, 1)
        grid = (triton.cdiv(N, rows),)
        _rms_norm_fwd_kernel[grid](
            x_c, w_c, y, rstd,
            x_c.stride(0), y.stride(0),
            N, D, float(eps),
            HAS_WEIGHT=has_w, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        ctx.save_for_backward(x_c, w_c if has_w else torch.empty(0, device=x.device), rstd)
        ctx.has_w = has_w
        ctx.x_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c, rstd = ctx.saved_tensors
        N, D = x_c.shape
        if N == 0:
            return (
                torch.zeros_like(x_c, dtype=ctx.x_dtype),
                torch.zeros_like(w_c) if ctx.has_w else None,
                None,
                None,
            )
        dy_c = dy.contiguous()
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


class _TritonRMSNorm3WayFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        q_ln_w: torch.Tensor,
        k_ln_w: torch.Tensor,
        v_ln_w: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ):
        y0, y1, y2, x_c, (wq_c, wk_c, wv_c), rstd = _SR37.run_rms_norm_3way_fwd(
            x, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, store_aux=True
        )
        ctx.save_for_backward(x_c, wq_c, wk_c, wv_c, rstd)
        ctx.x_dtype = x.dtype
        return y0, y1, y2

    @staticmethod
    def backward(ctx, dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor):
        x_c, wq_c, wk_c, wv_c, rstd = ctx.saved_tensors
        N, D = x_c.shape
        if N == 0:
            return (
                torch.zeros_like(x_c, dtype=ctx.x_dtype),
                torch.zeros_like(wq_c),
                torch.zeros_like(wk_c),
                torch.zeros_like(wv_c),
                None,
                None,
            )
        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, 0, 1)
        num_ctas = triton.cdiv(N, rows)
        warps = _pick_warps(bd)
        dx_acc = None
        dws = []
        for dy_i, w_i in ((dy0, wq_c), (dy1, wk_c), (dy2, wv_c)):
            dy_c = dy_i.contiguous()
            dx_i = torch.empty((N, D), device=x_c.device, dtype=ctx.x_dtype)
            dw_part = torch.empty((num_ctas, D), device=x_c.device, dtype=torch.float32)
            _rms_norm_bwd_kernel[(num_ctas,)](
                dy_c, x_c, w_i, rstd,
                dx_i, dw_part,
                dy_c.stride(0), x_c.stride(0), dx_i.stride(0),
                N, D,
                HAS_WEIGHT=True, BLOCK_D=bd, ROWS_PER_CTA=rows,
                num_warps=warps,
            )
            dx_acc = dx_i if dx_acc is None else (dx_acc + dx_i)
            dws.append(dw_part.sum(dim=0).to(w_i.dtype))
        return dx_acc, dws[0], dws[1], dws[2], None, None


class _BlockAttnRes1Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial: torch.Tensor, query: torch.Tensor, ln_w: torch.Tensor | None, eps: float, out_dtype: torch.dtype, *blocks: torch.Tensor):
        nb = len(blocks)
        fuse_ln = ln_w is not None
        if _use_sr37(partial, nb):
            y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m = _SR37.run_ar1_fwd(
                partial, query, ln_w, blocks, eps, out_dtype, store_aux=True
            )
            saved_w = w_c if fuse_ln else torch.empty(0, device=p_c.device)
            saved_rm = rstd_m if fuse_ln else torch.empty(0, device=p_c.device)
            ctx.save_for_backward(p_c, q_c, saved_w, rstd_p, probs, saved_rm, *b_list)
            ctx.fuse_ln = fuse_ln
            ctx.nb = nb
            ctx.p_dtype = partial.dtype
            ctx.q_dtype = query.dtype
            ctx.b_dtypes = [b.dtype for b in blocks]
            return y
        p_c = partial.contiguous()
        q_c = query.contiguous()
        N, D = p_c.shape
        b_list = [b.contiguous() for b in blocks]
        w_c = ln_w.contiguous() if fuse_ln else p_c
        scale = D ** -0.5

        y = torch.empty((N, D), device=p_c.device, dtype=out_dtype if fuse_ln else torch.float32)
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32)
        probs = torch.empty((N, nb + 1), device=p_c.device, dtype=torch.float32)
        rstd_m = torch.empty((N,), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, 1)
        num_ctas = triton.cdiv(N, rows)
        b_ptrs = _pad_block_ptrs(b_list, p_c)
        stride_bn = b_list[0].stride(0) if nb > 0 else D

        _ar1_fwd_kernel[(num_ctas,)](
            p_c, q_c, w_c,
            *b_ptrs,
            y, rstd_p, probs, rstd_m,
            p_c.stride(0), stride_bn, y.stride(0), probs.stride(0),
            N, D, scale, float(eps),
            NB=nb, FUSE_LN=fuse_ln, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        saved_w = w_c if fuse_ln else torch.empty(0, device=p_c.device)
        saved_rm = rstd_m if fuse_ln else torch.empty(0, device=p_c.device)
        ctx.save_for_backward(p_c, q_c, saved_w, rstd_p, probs, saved_rm, *b_list)
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.p_dtype = partial.dtype
        ctx.q_dtype = query.dtype
        ctx.b_dtypes = [b.dtype for b in blocks]
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        p_c, q_c, w_c, rstd_p, probs, rstd_m = saved[:6]
        b_list = list(saved[6:])
        nb = ctx.nb
        fuse_ln = ctx.fuse_ln
        N, D = p_c.shape
        if N == 0:
            return (
                torch.zeros_like(p_c, dtype=ctx.p_dtype),
                torch.zeros_like(q_c, dtype=ctx.q_dtype),
                torch.zeros_like(w_c) if fuse_ln else None,
                None,
                None,
                *[torch.zeros_like(b, dtype=dt) for b, dt in zip(b_list, ctx.b_dtypes)],
            )
        dy_c = dy.contiguous()
        scale = D ** -0.5

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, 1)
        num_ctas = triton.cdiv(N, rows)

        dp = torch.empty((N, D), device=p_c.device, dtype=ctx.p_dtype)
        dq_part = torch.empty((num_ctas, D), device=p_c.device, dtype=torch.float32)
        dw_part = torch.empty((num_ctas, D), device=p_c.device, dtype=torch.float32) if fuse_ln else dq_part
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
            NB=nb, FUSE_LN=fuse_ln, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        dq = dq_part.sum(dim=0).to(ctx.q_dtype)
        dw = dw_part.sum(dim=0).to(w_c.dtype) if fuse_ln else None
        return (dp, dq, dw, None, None, *db_list)


class _BlockAttnResNQFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial: torch.Tensor, query_2d: torch.Tensor, ln_w_2d: torch.Tensor | None, eps: float, out_dtype: torch.dtype, *blocks: torch.Tensor):
        nb = len(blocks)
        nq = query_2d.shape[0]
        fuse_ln = ln_w_2d is not None
        if _use_sr37(partial, nb):
            y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m = _SR37.run_ar_nq_fwd(
                partial, query_2d, ln_w_2d, blocks, eps, out_dtype, store_aux=True
            )
            saved_w = w_c if fuse_ln else torch.empty(0, device=p_c.device)
            saved_rm = rstd_m if fuse_ln else torch.empty(0, device=p_c.device)
            ctx.save_for_backward(p_c, q_c, saved_w, rstd_p, probs, saved_rm, *b_list)
            ctx.fuse_ln = fuse_ln
            ctx.nb = nb
            ctx.nq = nq
            ctx.p_dtype = partial.dtype
            ctx.q_dtype = query_2d.dtype
            ctx.b_dtypes = [b.dtype for b in blocks]
            return y
        p_c = partial.contiguous()
        q_c = query_2d.contiguous()
        N, D = p_c.shape
        b_list = [b.contiguous() for b in blocks]
        w_c = ln_w_2d.contiguous() if fuse_ln else p_c
        scale = D ** -0.5

        y = torch.empty((nq, N, D), device=p_c.device, dtype=out_dtype)
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32)
        probs = torch.empty((nq, N, nb + 1), device=p_c.device, dtype=torch.float32)
        rstd_m = torch.empty((nq, N), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, nq)
        num_r = triton.cdiv(N, rows)
        b_ptrs = _pad_block_ptrs(b_list, p_c)
        stride_bn = b_list[0].stride(0) if nb > 0 else D

        _ar_nq_fwd_kernel[(num_r, nq)](
            p_c, q_c, w_c,
            *b_ptrs,
            y, rstd_p, probs, rstd_m,
            p_c.stride(0), stride_bn, y.stride(0), y.stride(1), probs.stride(0), probs.stride(1),
            N, D, scale, float(eps),
            NB=nb, FUSE_LN=fuse_ln, BLOCK_D=bd, ROWS_PER_CTA=rows,
            num_warps=_pick_warps(bd),
        )
        saved_w = w_c if fuse_ln else torch.empty(0, device=p_c.device)
        saved_rm = rstd_m if fuse_ln else torch.empty(0, device=p_c.device)
        ctx.save_for_backward(p_c, q_c, saved_w, rstd_p, probs, saved_rm, *b_list)
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.nq = nq
        ctx.p_dtype = partial.dtype
        ctx.q_dtype = query_2d.dtype
        ctx.b_dtypes = [b.dtype for b in blocks]
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        p_c, q_c, w_c, rstd_p, probs, rstd_m = saved[:6]
        b_list = list(saved[6:])
        nb, nq, fuse_ln = ctx.nb, ctx.nq, ctx.fuse_ln
        N, D = p_c.shape
        if N == 0:
            return (
                torch.zeros_like(p_c, dtype=ctx.p_dtype),
                torch.zeros_like(q_c, dtype=ctx.q_dtype),
                torch.zeros_like(w_c) if fuse_ln else None,
                None,
                None,
                *[torch.zeros_like(b, dtype=dt) for b, dt in zip(b_list, ctx.b_dtypes)],
            )
        dy_c = dy.contiguous()
        scale = D ** -0.5

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, nq)
        num_r = triton.cdiv(N, rows)

        tile = _nq_tile_rows(N, D, nb, nq, rows)
        scratch = torch.empty((nb + 1, nq, tile, D), device=p_c.device, dtype=torch.float32)
        outputs = [torch.empty_like(t) for t in (p_c, *b_list)]
        dq_part = torch.empty((nq, num_r, D), device=p_c.device, dtype=torch.float32)
        dw_part = torch.empty_like(dq_part) if fuse_ln else dq_part
        dp_part, *db_parts = scratch.unbind(0)
        db_ptrs = _pad_block_ptrs(db_parts, dp_part)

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
            for src, dst in zip(scratch.unbind(0), outputs):
                # Accumulate in FP32 and cast once, as in the untiled backward.
                dst[start:start + length].copy_(src[:, :length].sum(dim=0))
        dp, *dbs = outputs
        dq = dq_part.sum(dim=1).to(ctx.q_dtype)
        dw = dw_part.sum(dim=1).to(w_c.dtype) if fuse_ln else None
        return (dp, dq, dw, None, None, *dbs)


class _BlockAttnRes3Fn(torch.autograd.Function):
    """Single-CTA 3-way forward (`_SR37.run_ar3_fwd`, no `torch.stack` on LN weights in forward)
    paired with stock `_BlockAttnResNQFn` backward."""

    @staticmethod
    def forward(
        ctx,
        partial: torch.Tensor,
        query_2d: torch.Tensor,
        q_ln_w: torch.Tensor | None,
        k_ln_w: torch.Tensor | None,
        v_ln_w: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
        *blocks: torch.Tensor,
    ):
        nb = len(blocks)
        fuse_ln = q_ln_w is not None
        y, p_c, q_c, (wq_c, wk_c, wv_c), b_list, rstd_p, probs, rstd_m = _SR37.run_ar3_fwd(
            partial, query_2d, q_ln_w, k_ln_w, v_ln_w, blocks, eps, out_dtype,
            store_aux=True, layout="stacked",
        )
        if fuse_ln:
            ctx.save_for_backward(p_c, q_c, wq_c, wk_c, wv_c, rstd_p, probs, rstd_m, *b_list)
            ctx.w_dtypes = (q_ln_w.dtype, k_ln_w.dtype, v_ln_w.dtype)
        else:
            empty = torch.empty(0, device=p_c.device)
            ctx.save_for_backward(p_c, q_c, empty, empty, empty, rstd_p, probs, empty, *b_list)
            ctx.w_dtypes = None
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.nq = 3
        ctx.p_dtype = partial.dtype
        ctx.q_dtype = query_2d.dtype
        ctx.b_dtypes = [b.dtype for b in blocks]
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        p_c, q_c, wq_c, wk_c, wv_c, rstd_p, probs, rstd_m = saved[:8]
        b_list = list(saved[8:])
        fuse_ln = ctx.fuse_ln
        w3 = torch.stack([wq_c, wk_c, wv_c], dim=0) if fuse_ln else torch.empty(0, device=p_c.device)
        ctx.saved_for_nq = (p_c, q_c, w3, rstd_p, probs, rstd_m, *b_list)

        class _Proxy:
            pass

        proxy = _Proxy()
        proxy.saved_tensors = ctx.saved_for_nq
        proxy.nb = ctx.nb
        proxy.nq = 3
        proxy.fuse_ln = fuse_ln
        proxy.p_dtype = ctx.p_dtype
        proxy.q_dtype = ctx.q_dtype
        proxy.b_dtypes = ctx.b_dtypes
        res = _BlockAttnResNQFn.backward(proxy, dy)
        dp, dq, dw3 = res[0], res[1], res[2]
        dbs = res[5:]
        if fuse_ln:
            dwq = dw3[0].to(ctx.w_dtypes[0])
            dwk = dw3[1].to(ctx.w_dtypes[1])
            dwv = dw3[2].to(ctx.w_dtypes[2])
        else:
            dwq = dwk = dwv = None
        return (dp, dq, dwq, dwk, dwv, None, None, *dbs)


# ----------------------------------------------------------------------------- Public Drop-In Entrypoints
def _use_triton(x: torch.Tensor, nb: int = 0) -> bool:
    is_dev = x.is_cuda or bool(_SR37 is not None and _SR37._FORCE_TRITON)
    return bool(_HAS_TRITON and is_dev and nb <= MAX_FUSED_BLOCKS and x.shape[-1] <= 2048)


def rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    od = x.dtype if out_dtype is None else out_dtype
    if x.ndim == 2:
        need_grad = torch.is_grad_enabled() and _any_req_grad(x, weight)
        if not need_grad and _use_sr37(x, 0):
            y, _, _, _ = _SR37.run_rms_norm_fwd(x, weight, eps, od, store_aux=False)
            return y
        if _use_triton(x, 0):
            return _TritonRMSNormFn.apply(x, weight, eps, od)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=weight.float(), eps=eps).to(od)


def unweighted_rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    if x.ndim == 2:
        need_grad = torch.is_grad_enabled() and x.requires_grad
        if not need_grad and _use_sr37(x, 0):
            y, _, _, _ = _SR37.run_rms_norm_fwd(x, None, eps, out_dtype, store_aux=False)
            return y
        if _use_triton(x, 0):
            return _TritonRMSNormFn.apply(x, None, eps, out_dtype)
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(out_dtype)


def block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6):
    nb = len(normed_blocks)
    need_grad = torch.is_grad_enabled() and _any_req_grad(partial, query, *normed_blocks)
    if not need_grad and _use_sr37(partial, nb):
        if query.ndim == 1:
            y, _, _, _, _, _, _, _ = _SR37.run_ar1_fwd(
                partial, query, None, normed_blocks, eps, torch.float32, store_aux=False
            )
            return y
        q2 = query.squeeze(1)
        if q2.shape[0] == 3:
            y, _, _, _, _, _, _, _ = _SR37.run_ar3_fwd(
                partial, q2, None, None, None, normed_blocks, eps, torch.float32,
                store_aux=False, layout="stacked",
            )
            return y[0], y[1], y[2]
        y, _, _, _, _, _, _, _ = _SR37.run_ar_nq_fwd(
            partial, q2, None, normed_blocks, eps, torch.float32, store_aux=False
        )
        return y.unbind(0)
    if not _use_triton(partial, nb):
        return _ref_block_attn_res(normed_blocks, partial, query, eps)
    if query.ndim == 1:
        return _BlockAttnRes1Fn.apply(partial, query, None, eps, torch.float32, *normed_blocks)
    q2 = query.squeeze(1)
    if q2.shape[0] == 3 and _use_sr37(partial, nb):
        y = _BlockAttnRes3Fn.apply(partial, q2, None, None, None, eps, torch.float32, *normed_blocks)
        return y[0], y[1], y[2]
    y = _BlockAttnResNQFn.apply(partial, q2, None, eps, torch.float32, *normed_blocks)
    return y.unbind(0)


def block_attn_res_rms_norm(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor | None,
    ln_weight: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if query is None:
        return rms_norm_bf16(partial, ln_weight, eps, out_dtype)
    nb = len(normed_blocks)
    need_grad = torch.is_grad_enabled() and _any_req_grad(partial, query, ln_weight, *normed_blocks)
    if not need_grad and _use_sr37(partial, nb):
        y, _, _, _, _, _, _, _ = _SR37.run_ar1_fwd(
            partial, query, ln_weight, normed_blocks, eps, out_dtype, store_aux=False
        )
        return y
    if _use_triton(partial, nb):
        return _BlockAttnRes1Fn.apply(partial, query, ln_weight, eps, out_dtype, *normed_blocks)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if query_3 is None:
        if partial.ndim == 2 and _use_sr37(partial, 0):
            need_grad = torch.is_grad_enabled() and _any_req_grad(partial, q_ln_w, k_ln_w, v_ln_w)
            if not need_grad:
                y0, y1, y2, _, _, _ = _SR37.run_rms_norm_3way_fwd(
                    partial, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, store_aux=False
                )
                return y0, y1, y2
            if _use_triton(partial, 0):
                return _TritonRMSNorm3WayFn.apply(partial, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype)
        return (
            rms_norm_bf16(partial, q_ln_w, eps, out_dtype),
            rms_norm_bf16(partial, k_ln_w, eps, out_dtype),
            rms_norm_bf16(partial, v_ln_w, eps, out_dtype),
        )
    nb = len(normed_blocks)
    q2 = query_3.squeeze(1)
    need_grad = torch.is_grad_enabled() and _any_req_grad(partial, q2, q_ln_w, k_ln_w, v_ln_w, *normed_blocks)
    if not need_grad and _use_sr37(partial, nb):
        y, _, _, _, _, _, _, _ = _SR37.run_ar3_fwd(
            partial, q2, q_ln_w, k_ln_w, v_ln_w, normed_blocks, eps, out_dtype,
            store_aux=False, layout="stacked",
        )
        return y[0], y[1], y[2]
    if _use_triton(partial, nb):
        if _use_sr37(partial, nb):
            y = _BlockAttnRes3Fn.apply(partial, q2, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, *normed_blocks)
            return y[0], y[1], y[2]
        w3 = torch.stack([q_ln_w, k_ln_w, v_ln_w], dim=0)
        y = _BlockAttnResNQFn.apply(partial, q2, w3, eps, out_dtype, *normed_blocks)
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
    need_grad = torch.is_grad_enabled() and _any_req_grad(prev_hidden, queries, *prev_normed_blocks)
    if not need_grad and _use_sr37(prev_hidden, nb):
        q2 = queries.reshape(L_loop * Q_num, D)
        y, _, _, _, _, _, _, _ = _SR37.run_ar_nq_fwd(
            prev_hidden, q2, None, prev_normed_blocks, eps, torch.bfloat16, store_aux=False
        )
        return y.reshape(L_loop, Q_num, -1, D)
    if (L_loop * Q_num <= 3 or not torch.is_grad_enabled()) and _use_triton(prev_hidden, nb):
        q2 = queries.reshape(L_loop * Q_num, D)
        y = _BlockAttnResNQFn.apply(prev_hidden, q2, None, eps, torch.bfloat16, *prev_normed_blocks)
        return y.reshape(L_loop, Q_num, -1, D)
    return _ref_message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps)


# ----------------------------------------------------------------------------- Patch / Installer for Inkling 2 Mini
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


def patch_inkling_attnres_v2(mod, compile_mlp_normed: bool = True, compile_kw: dict | None = None,
                             *, mlp_post_prenormed=None):
    """Replace the block and hidden forwards. An optional MLP post callable
    accepts already normalized bf16 activations (the `_mlp_post_normed_py` ABI).
    With cross-pass messages the gate still precedes the original `_MLP_POST`.
    """
    mod._BLOCK_AR = block_attn_res
    mod.message_attn_res_all = message_attn_res_all

    sconv_fn = getattr(mod, "static_sconv")

    def _mlp_post_normed_py(h_bf16, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap):
        return _mlp_normed_impl(h_bf16, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, sconv_fn)

    if mlp_post_prenormed is not None:
        _mlp_post_normed = mlp_post_prenormed
    elif compile_mlp_normed and torch.cuda.is_available():
        kw = compile_kw or {}
        _mlp_post_normed = torch.compile(_mlp_post_normed_py, **kw)
    else:
        _mlp_post_normed = _mlp_post_normed_py

    mod._MLP_POST_NORMED = _mlp_post_normed
    stock_mlp_ref = getattr(mod, "_mlp_and_sconv", None)

    def _fast_block_forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            if messages is None:
                q_in = k_in = v_in = block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else mod._BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                qm, km, vm, _ = messages
                q_in = rms_norm_bf16(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps, dtype)
                k_in = rms_norm_bf16(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps, dtype)
                v_in = rms_norm_bf16(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = mod._SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            if messages is None:
                q_in, k_in, v_in = block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = mod._BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                qm, km, vm, _ = messages
                q_in = rms_norm_bf16(self.q_msg_gate(qh, qm), self.q_input_layernorm, self.eps, dtype)
                k_in = rms_norm_bf16(self.k_msg_gate(kh, km), self.k_input_layernorm, self.eps, dtype)
                v_in = rms_norm_bf16(self.v_msg_gate(vh, vm), self.v_input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = mod._FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )

        if getattr(mod, "_HAS_TRITON", False) and q.is_cuda:
            attn_out = mod._InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = mod.inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = mod._ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        # Detect whether an external fused _MLP_POST (e.g. sr-54 #1162ff4) replaced stock _mlp_and_sconv
        cur_mlp_post = getattr(mod, "_MLP_POST", None)
        cur_orig = getattr(cur_mlp_post, "_torchdynamo_orig_callable", cur_mlp_post)
        custom_mlp_post = cur_orig is not stock_mlp_ref

        if messages is None and (mlp_post_prenormed is not None or not custom_mlp_post):
            m_h = block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, torch.bfloat16
            )
            m_f32 = mod._MLP_POST_NORMED(
                m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap,
            )
        else:
            m_in = mod._BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            m_f32 = cur_mlp_post(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            )
        return (residual + m_f32).to(dtype), normed_br

    orig_hidden = mod.Inkling2Mini.hidden

    def _fast_hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = mod.build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        hidden_states = rms_norm_bf16(self.embed(ids), self.embed_norm, eps, torch.bfloat16)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = mod.grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = mod.grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        return block_attn_res_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, torch.bfloat16)

    mod.Block.forward = _fast_block_forward
    mod.Inkling2Mini._orig_hidden = orig_hidden
    mod.Inkling2Mini.hidden = _fast_hidden
    return mod
