"""SM90 Triton Part B kernels for Area A5 (`sr-37`, forum `#786e5c9`):
  1. Wave-coalesced persistent `BlockAttnRes + RMSNorm` forward (`_rms_norm_fwd_kernel`,
     `_rms_norm_3way_fwd_kernel`, `_ar1_fwd_kernel`, single-CTA `_ar3_fwd_kernel`,
     `_ar_nq_fwd_kernel`) across `D in {512, 768, 1024, 2048}`, `NB in 0..16`, with
     `STORE_AUX=False` zero-aux fast paths under `torch.inference_mode()` / `torch.no_grad()`
     and configurable `"stacked"` (`[3, N, nb+1]`) or `"interleaved"` (`[N, 3*(nb+1)]`)
     saved-tensor stride layouts for zero-copy composition with `@sr-28` Part A backward.
  2. Contiguous-tile dual-halo fused `embed_rms_norm + <eos>-SmearGate` forward & backward
     (`embed_norm_and_smear`) matching exact `act_dt` intermediate rounding (`ROUND_BF16`)
     and `torch.inference_mode()` / `torch.no_grad()` zero-aux execution.
"""
from __future__ import annotations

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

ENABLED: bool = True
_FORCE_TRITON: bool = False

MAX_FUSED_BLOCKS: int = 16
SM90_NUM_SMS: int = 132


def use_triton(x: torch.Tensor, nb: int = 0) -> bool:
    return bool(
        ENABLED
        and _HAS_TRITON
        and (x.is_cuda or _FORCE_TRITON)
        and nb <= MAX_FUSED_BLOCKS
        and x.shape[-1] <= 2048
    )


def pick_block_d(D: int) -> int:
    return max(128, triton.next_power_of_2(D))


def pick_fwd_warps(block_d: int, nq: int = 1, nb: int = 0, is_attnres: bool = False) -> int:
    """SM90 warp count verified via `ptxas -v -arch=sm_90a` for 0B spill across all ladder shapes."""
    if block_d >= 2048:
        return 16
    if is_attnres and block_d >= 1024:
        return 16
    if block_d >= 512:
        return 8
    return 4


def pick_smear_warps(block_d: int) -> int:
    if block_d >= 2048:
        return 16
    if block_d >= 512:
        return 8
    return 4


def pick_persistent_ctas(N: int, block_d: int, nq: int = 1, nb: int = 0, is_attnres: bool = False) -> int:
    """Choose SM90 wave-quantized CTA count so each CTA processes multiple coalesced grid-stride rows."""
    if N <= 0:
        return 1
    if _FORCE_TRITON and not torch.cuda.is_available():
        return min(N, max(1, triton.cdiv(N, 8)))
    warps = pick_fwd_warps(block_d, nq=nq, nb=nb, is_attnres=is_attnres)
    min_rows = 4 if (block_d >= 2048 or nq >= 3 or nb > 6) else 8
    if warps >= 16:
        ctas_per_sm = 2 if (is_attnres and nq >= 3 and nb >= 4) else 4
    else:
        ctas_per_sm = 8
    target = SM90_NUM_SMS * ctas_per_sm
    return max(1, min(triton.cdiv(N, min_rows), target))


def pick_smear_rows_per_cta(N: int, block_d: int) -> int:
    """Contiguous rows/CTA for dual-halo SmearGate (`<= 1.6%` halo read overhead at N >= 32K)."""
    if N <= 4:
        return max(1, N)
    if _FORCE_TRITON and not torch.cuda.is_available():
        return min(N, 8)
    target_ctas = SM90_NUM_SMS * (2 if block_d >= 2048 else 4)
    raw = max(8, triton.cdiv(N, target_ctas))
    p2 = triton.next_power_of_2(raw)
    return min(128, max(8, p2))


def pad_block_ptrs_16(blocks: list[torch.Tensor] | tuple[torch.Tensor, ...], dummy: torch.Tensor) -> tuple[torch.Tensor, ...]:
    nb = len(blocks)
    return tuple(blocks[i] if i < nb else dummy for i in range(MAX_FUSED_BLOCKS))


# ==============================================================================
# Exact PyTorch Reference Fallbacks (CPU / non-CUDA / disabled)
# ==============================================================================
def ref_embed_norm_and_smear(
    x_emb: torch.Tensor,
    embed_norm: torch.Tensor,
    smear_proj: torch.Tensor | None,
    smear_bias: torch.Tensor | None,
    same1: torch.Tensor,
    eps: float,
    act_dt: torch.dtype,
) -> torch.Tensor:
    hidden_states = F.rms_norm(x_emb.float(), (x_emb.shape[-1],), weight=embed_norm.float(), eps=eps).to(act_dt)
    if smear_proj is not None:
        g_sm = 0.20 * torch.sigmoid(
            F.linear(hidden_states, smear_proj.unsqueeze(0).to(act_dt)).float() + smear_bias.float()
        )
        if hidden_states.shape[0] > 1:
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
        else:
            prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
        hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)
    return hidden_states


# ==============================================================================
# SM90 Triton Kernels (Part B: Forward AttnRes/RMSNorm + Fused SmearGate Fwd/Bwd)
# ==============================================================================
if _HAS_TRITON:
    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, RSTD_ptr,
        stride_xn, stride_yn,
        N, num_ctas, D: tl.constexpr, eps,
        HAS_WEIGHT: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid
        while row < N:
            x = tl.load(X_ptr + row * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            if STORE_AUX:
                tl.store(RSTD_ptr + row, rstd)
            y = (x * rstd) * w if HAS_WEIGHT else (x * rstd)
            tl.store(Y_ptr + row * stride_yn + offs_d, y, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _rms_norm_3way_fwd_kernel(
        X_ptr, WQ_ptr, WK_ptr, WV_ptr,
        Y0_ptr, Y1_ptr, Y2_ptr, RSTD_ptr,
        stride_xn, stride_y0n, stride_y1n, stride_y2n,
        N, num_ctas, D: tl.constexpr, eps,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        wq = tl.load(WQ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wk = tl.load(WK_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wv = tl.load(WV_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid
        while row < N:
            x = tl.load(X_ptr + row * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            if STORE_AUX:
                tl.store(RSTD_ptr + row, rstd)
            xh = x * rstd
            tl.store(Y0_ptr + row * stride_y0n + offs_d, xh * wq, mask=mask_d)
            tl.store(Y1_ptr + row * stride_y1n + offs_d, xh * wk, mask=mask_d)
            tl.store(Y2_ptr + row * stride_y2n + offs_d, xh * wv, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _ar1_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_yn, stride_probn,
        N, num_ctas, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid
        while row < N:
            p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0, eviction_policy="evict_first").to(tl.float32)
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
            if NB > 12:
                b12 = tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l12 = tl.sum(b12 * q, axis=0)
                m_max = tl.maximum(m_max, l12)
            if NB > 13:
                b13 = tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l13 = tl.sum(b13 * q, axis=0)
                m_max = tl.maximum(m_max, l13)
            if NB > 14:
                b14 = tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l14 = tl.sum(b14 * q, axis=0)
                m_max = tl.maximum(m_max, l14)
            if NB > 15:
                b15 = tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l15 = tl.sum(b15 * q, axis=0)
                m_max = tl.maximum(m_max, l15)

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
            if NB > 12: e12 = tl.exp(l12 - m_max); denom += e12
            if NB > 13: e13 = tl.exp(l13 - m_max); denom += e13
            if NB > 14: e14 = tl.exp(l14 - m_max); denom += e14
            if NB > 15: e15 = tl.exp(l15 - m_max); denom += e15

            inv_den = 1.0 / denom
            pp = ep * inv_den
            if STORE_AUX:
                prob_base = PROBS_ptr + row * stride_probn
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
            if NB > 12:
                pr12 = e12 * inv_den
                if STORE_AUX: tl.store(prob_base + 12, pr12)
                out += pr12 * b12
            if NB > 13:
                pr13 = e13 * inv_den
                if STORE_AUX: tl.store(prob_base + 13, pr13)
                out += pr13 * b13
            if NB > 14:
                pr14 = e14 * inv_den
                if STORE_AUX: tl.store(prob_base + 14, pr14)
                out += pr14 * b14
            if NB > 15:
                pr15 = e15 * inv_den
                if STORE_AUX: tl.store(prob_base + 15, pr15)
                out += pr15 * b15

            if FUSE_LN:
                rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_M_ptr + row, rstd_m)
                tl.store(Y_ptr + row * stride_yn + offs_d, (out * rstd_m) * ln_w, mask=mask_d)
            else:
                tl.store(Y_ptr + row * stride_yn + offs_d, out, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _ar3_fwd_kernel(
        P_ptr, Q_ptr, WQ_ptr, WK_ptr, WV_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y0_ptr, Y1_ptr, Y2_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_y0n, stride_y1n, stride_y2n,
        stride_probq, stride_probn, stride_rmq, stride_rmn,
        N, num_ctas, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-CTA 3-query forward reading `partial` and `b_0..b_{NB-1}` once per row instead of 3x."""
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q0 = tl.load(Q_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        q1 = tl.load(Q_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        q2 = tl.load(Q_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            wq = tl.load(WQ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            wk = tl.load(WK_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            wv = tl.load(WV_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid
        while row < N:
            p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
            if STORE_AUX:
                tl.store(RSTD_P_ptr + row, rstd_p)
            vp = p_raw * rstd_p

            lp0 = tl.sum(vp * q0, axis=0)
            lp1 = tl.sum(vp * q1, axis=0)
            lp2 = tl.sum(vp * q2, axis=0)
            m0, m1, m2 = lp0, lp1, lp2

            b_off = row * stride_bn + offs_d
            if NB > 0:
                b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l0_0 = tl.sum(b0 * q0, axis=0); m0 = tl.maximum(m0, l0_0)
                l0_1 = tl.sum(b0 * q1, axis=0); m1 = tl.maximum(m1, l0_1)
                l0_2 = tl.sum(b0 * q2, axis=0); m2 = tl.maximum(m2, l0_2)
            if NB > 1:
                b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l1_0 = tl.sum(b1 * q0, axis=0); m0 = tl.maximum(m0, l1_0)
                l1_1 = tl.sum(b1 * q1, axis=0); m1 = tl.maximum(m1, l1_1)
                l1_2 = tl.sum(b1 * q2, axis=0); m2 = tl.maximum(m2, l1_2)
            if NB > 2:
                b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l2_0 = tl.sum(b2 * q0, axis=0); m0 = tl.maximum(m0, l2_0)
                l2_1 = tl.sum(b2 * q1, axis=0); m1 = tl.maximum(m1, l2_1)
                l2_2 = tl.sum(b2 * q2, axis=0); m2 = tl.maximum(m2, l2_2)
            if NB > 3:
                b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l3_0 = tl.sum(b3 * q0, axis=0); m0 = tl.maximum(m0, l3_0)
                l3_1 = tl.sum(b3 * q1, axis=0); m1 = tl.maximum(m1, l3_1)
                l3_2 = tl.sum(b3 * q2, axis=0); m2 = tl.maximum(m2, l3_2)
            if NB > 4:
                b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l4_0 = tl.sum(b4 * q0, axis=0); m0 = tl.maximum(m0, l4_0)
                l4_1 = tl.sum(b4 * q1, axis=0); m1 = tl.maximum(m1, l4_1)
                l4_2 = tl.sum(b4 * q2, axis=0); m2 = tl.maximum(m2, l4_2)
            if NB > 5:
                b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l5_0 = tl.sum(b5 * q0, axis=0); m0 = tl.maximum(m0, l5_0)
                l5_1 = tl.sum(b5 * q1, axis=0); m1 = tl.maximum(m1, l5_1)
                l5_2 = tl.sum(b5 * q2, axis=0); m2 = tl.maximum(m2, l5_2)
            if NB > 6:
                b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l6_0 = tl.sum(b6 * q0, axis=0); m0 = tl.maximum(m0, l6_0)
                l6_1 = tl.sum(b6 * q1, axis=0); m1 = tl.maximum(m1, l6_1)
                l6_2 = tl.sum(b6 * q2, axis=0); m2 = tl.maximum(m2, l6_2)
            if NB > 7:
                b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l7_0 = tl.sum(b7 * q0, axis=0); m0 = tl.maximum(m0, l7_0)
                l7_1 = tl.sum(b7 * q1, axis=0); m1 = tl.maximum(m1, l7_1)
                l7_2 = tl.sum(b7 * q2, axis=0); m2 = tl.maximum(m2, l7_2)
            if NB > 8:
                b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l8_0 = tl.sum(b8 * q0, axis=0); m0 = tl.maximum(m0, l8_0)
                l8_1 = tl.sum(b8 * q1, axis=0); m1 = tl.maximum(m1, l8_1)
                l8_2 = tl.sum(b8 * q2, axis=0); m2 = tl.maximum(m2, l8_2)
            if NB > 9:
                b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l9_0 = tl.sum(b9 * q0, axis=0); m0 = tl.maximum(m0, l9_0)
                l9_1 = tl.sum(b9 * q1, axis=0); m1 = tl.maximum(m1, l9_1)
                l9_2 = tl.sum(b9 * q2, axis=0); m2 = tl.maximum(m2, l9_2)
            if NB > 10:
                b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l10_0 = tl.sum(b10 * q0, axis=0); m0 = tl.maximum(m0, l10_0)
                l10_1 = tl.sum(b10 * q1, axis=0); m1 = tl.maximum(m1, l10_1)
                l10_2 = tl.sum(b10 * q2, axis=0); m2 = tl.maximum(m2, l10_2)
            if NB > 11:
                b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l11_0 = tl.sum(b11 * q0, axis=0); m0 = tl.maximum(m0, l11_0)
                l11_1 = tl.sum(b11 * q1, axis=0); m1 = tl.maximum(m1, l11_1)
                l11_2 = tl.sum(b11 * q2, axis=0); m2 = tl.maximum(m2, l11_2)
            if NB > 12:
                b12 = tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l12_0 = tl.sum(b12 * q0, axis=0); m0 = tl.maximum(m0, l12_0)
                l12_1 = tl.sum(b12 * q1, axis=0); m1 = tl.maximum(m1, l12_1)
                l12_2 = tl.sum(b12 * q2, axis=0); m2 = tl.maximum(m2, l12_2)
            if NB > 13:
                b13 = tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l13_0 = tl.sum(b13 * q0, axis=0); m0 = tl.maximum(m0, l13_0)
                l13_1 = tl.sum(b13 * q1, axis=0); m1 = tl.maximum(m1, l13_1)
                l13_2 = tl.sum(b13 * q2, axis=0); m2 = tl.maximum(m2, l13_2)
            if NB > 14:
                b14 = tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l14_0 = tl.sum(b14 * q0, axis=0); m0 = tl.maximum(m0, l14_0)
                l14_1 = tl.sum(b14 * q1, axis=0); m1 = tl.maximum(m1, l14_1)
                l14_2 = tl.sum(b14 * q2, axis=0); m2 = tl.maximum(m2, l14_2)
            if NB > 15:
                b15 = tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l15_0 = tl.sum(b15 * q0, axis=0); m0 = tl.maximum(m0, l15_0)
                l15_1 = tl.sum(b15 * q1, axis=0); m1 = tl.maximum(m1, l15_1)
                l15_2 = tl.sum(b15 * q2, axis=0); m2 = tl.maximum(m2, l15_2)

            ep0 = tl.exp(lp0 - m0); den0 = ep0
            ep1 = tl.exp(lp1 - m1); den1 = ep1
            ep2 = tl.exp(lp2 - m2); den2 = ep2
            if NB > 0:
                e0_0 = tl.exp(l0_0 - m0); den0 += e0_0
                e0_1 = tl.exp(l0_1 - m1); den1 += e0_1
                e0_2 = tl.exp(l0_2 - m2); den2 += e0_2
            if NB > 1:
                e1_0 = tl.exp(l1_0 - m0); den0 += e1_0
                e1_1 = tl.exp(l1_1 - m1); den1 += e1_1
                e1_2 = tl.exp(l1_2 - m2); den2 += e1_2
            if NB > 2:
                e2_0 = tl.exp(l2_0 - m0); den0 += e2_0
                e2_1 = tl.exp(l2_1 - m1); den1 += e2_1
                e2_2 = tl.exp(l2_2 - m2); den2 += e2_2
            if NB > 3:
                e3_0 = tl.exp(l3_0 - m0); den0 += e3_0
                e3_1 = tl.exp(l3_1 - m1); den1 += e3_1
                e3_2 = tl.exp(l3_2 - m2); den2 += e3_2
            if NB > 4:
                e4_0 = tl.exp(l4_0 - m0); den0 += e4_0
                e4_1 = tl.exp(l4_1 - m1); den1 += e4_1
                e4_2 = tl.exp(l4_2 - m2); den2 += e4_2
            if NB > 5:
                e5_0 = tl.exp(l5_0 - m0); den0 += e5_0
                e5_1 = tl.exp(l5_1 - m1); den1 += e5_1
                e5_2 = tl.exp(l5_2 - m2); den2 += e5_2
            if NB > 6:
                e6_0 = tl.exp(l6_0 - m0); den0 += e6_0
                e6_1 = tl.exp(l6_1 - m1); den1 += e6_1
                e6_2 = tl.exp(l6_2 - m2); den2 += e6_2
            if NB > 7:
                e7_0 = tl.exp(l7_0 - m0); den0 += e7_0
                e7_1 = tl.exp(l7_1 - m1); den1 += e7_1
                e7_2 = tl.exp(l7_2 - m2); den2 += e7_2
            if NB > 8:
                e8_0 = tl.exp(l8_0 - m0); den0 += e8_0
                e8_1 = tl.exp(l8_1 - m1); den1 += e8_1
                e8_2 = tl.exp(l8_2 - m2); den2 += e8_2
            if NB > 9:
                e9_0 = tl.exp(l9_0 - m0); den0 += e9_0
                e9_1 = tl.exp(l9_1 - m1); den1 += e9_1
                e9_2 = tl.exp(l9_2 - m2); den2 += e9_2
            if NB > 10:
                e10_0 = tl.exp(l10_0 - m0); den0 += e10_0
                e10_1 = tl.exp(l10_1 - m1); den1 += e10_1
                e10_2 = tl.exp(l10_2 - m2); den2 += e10_2
            if NB > 11:
                e11_0 = tl.exp(l11_0 - m0); den0 += e11_0
                e11_1 = tl.exp(l11_1 - m1); den1 += e11_1
                e11_2 = tl.exp(l11_2 - m2); den2 += e11_2
            if NB > 12:
                e12_0 = tl.exp(l12_0 - m0); den0 += e12_0
                e12_1 = tl.exp(l12_1 - m1); den1 += e12_1
                e12_2 = tl.exp(l12_2 - m2); den2 += e12_2
            if NB > 13:
                e13_0 = tl.exp(l13_0 - m0); den0 += e13_0
                e13_1 = tl.exp(l13_1 - m1); den1 += e13_1
                e13_2 = tl.exp(l13_2 - m2); den2 += e13_2
            if NB > 14:
                e14_0 = tl.exp(l14_0 - m0); den0 += e14_0
                e14_1 = tl.exp(l14_1 - m1); den1 += e14_1
                e14_2 = tl.exp(l14_2 - m2); den2 += e14_2
            if NB > 15:
                e15_0 = tl.exp(l15_0 - m0); den0 += e15_0
                e15_1 = tl.exp(l15_1 - m1); den1 += e15_1
                e15_2 = tl.exp(l15_2 - m2); den2 += e15_2

            inv0 = 1.0 / den0
            inv1 = 1.0 / den1
            inv2 = 1.0 / den2
            pp0 = ep0 * inv0
            pp1 = ep1 * inv1
            pp2 = ep2 * inv2

            if STORE_AUX:
                pb0 = PROBS_ptr + row * stride_probn + 0 * stride_probq
                pb1 = PROBS_ptr + row * stride_probn + 1 * stride_probq
                pb2 = PROBS_ptr + row * stride_probn + 2 * stride_probq
                tl.store(pb0 + NB, pp0)
                tl.store(pb1 + NB, pp1)
                tl.store(pb2 + NB, pp2)

            out0 = pp0 * vp
            out1 = pp1 * vp
            out2 = pp2 * vp
            if NB > 0:
                pr0_0 = e0_0 * inv0; pr0_1 = e0_1 * inv1; pr0_2 = e0_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 0, pr0_0); tl.store(pb1 + 0, pr0_1); tl.store(pb2 + 0, pr0_2)
                out0 += pr0_0 * b0; out1 += pr0_1 * b0; out2 += pr0_2 * b0
            if NB > 1:
                pr1_0 = e1_0 * inv0; pr1_1 = e1_1 * inv1; pr1_2 = e1_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 1, pr1_0); tl.store(pb1 + 1, pr1_1); tl.store(pb2 + 1, pr1_2)
                out0 += pr1_0 * b1; out1 += pr1_1 * b1; out2 += pr1_2 * b1
            if NB > 2:
                pr2_0 = e2_0 * inv0; pr2_1 = e2_1 * inv1; pr2_2 = e2_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 2, pr2_0); tl.store(pb1 + 2, pr2_1); tl.store(pb2 + 2, pr2_2)
                out0 += pr2_0 * b2; out1 += pr2_1 * b2; out2 += pr2_2 * b2
            if NB > 3:
                pr3_0 = e3_0 * inv0; pr3_1 = e3_1 * inv1; pr3_2 = e3_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 3, pr3_0); tl.store(pb1 + 3, pr3_1); tl.store(pb2 + 3, pr3_2)
                out0 += pr3_0 * b3; out1 += pr3_1 * b3; out2 += pr3_2 * b3
            if NB > 4:
                pr4_0 = e4_0 * inv0; pr4_1 = e4_1 * inv1; pr4_2 = e4_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 4, pr4_0); tl.store(pb1 + 4, pr4_1); tl.store(pb2 + 4, pr4_2)
                out0 += pr4_0 * b4; out1 += pr4_1 * b4; out2 += pr4_2 * b4
            if NB > 5:
                pr5_0 = e5_0 * inv0; pr5_1 = e5_1 * inv1; pr5_2 = e5_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 5, pr5_0); tl.store(pb1 + 5, pr5_1); tl.store(pb2 + 5, pr5_2)
                out0 += pr5_0 * b5; out1 += pr5_1 * b5; out2 += pr5_2 * b5
            if NB > 6:
                pr6_0 = e6_0 * inv0; pr6_1 = e6_1 * inv1; pr6_2 = e6_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 6, pr6_0); tl.store(pb1 + 6, pr6_1); tl.store(pb2 + 6, pr6_2)
                out0 += pr6_0 * b6; out1 += pr6_1 * b6; out2 += pr6_2 * b6
            if NB > 7:
                pr7_0 = e7_0 * inv0; pr7_1 = e7_1 * inv1; pr7_2 = e7_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 7, pr7_0); tl.store(pb1 + 7, pr7_1); tl.store(pb2 + 7, pr7_2)
                out0 += pr7_0 * b7; out1 += pr7_1 * b7; out2 += pr7_2 * b7
            if NB > 8:
                pr8_0 = e8_0 * inv0; pr8_1 = e8_1 * inv1; pr8_2 = e8_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 8, pr8_0); tl.store(pb1 + 8, pr8_1); tl.store(pb2 + 8, pr8_2)
                out0 += pr8_0 * b8; out1 += pr8_1 * b8; out2 += pr8_2 * b8
            if NB > 9:
                pr9_0 = e9_0 * inv0; pr9_1 = e9_1 * inv1; pr9_2 = e9_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 9, pr9_0); tl.store(pb1 + 9, pr9_1); tl.store(pb2 + 9, pr9_2)
                out0 += pr9_0 * b9; out1 += pr9_1 * b9; out2 += pr9_2 * b9
            if NB > 10:
                pr10_0 = e10_0 * inv0; pr10_1 = e10_1 * inv1; pr10_2 = e10_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 10, pr10_0); tl.store(pb1 + 10, pr10_1); tl.store(pb2 + 10, pr10_2)
                out0 += pr10_0 * b10; out1 += pr10_1 * b10; out2 += pr10_2 * b10
            if NB > 11:
                pr11_0 = e11_0 * inv0; pr11_1 = e11_1 * inv1; pr11_2 = e11_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 11, pr11_0); tl.store(pb1 + 11, pr11_1); tl.store(pb2 + 11, pr11_2)
                out0 += pr11_0 * b11; out1 += pr11_1 * b11; out2 += pr11_2 * b11
            if NB > 12:
                pr12_0 = e12_0 * inv0; pr12_1 = e12_1 * inv1; pr12_2 = e12_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 12, pr12_0); tl.store(pb1 + 12, pr12_1); tl.store(pb2 + 12, pr12_2)
                out0 += pr12_0 * b12; out1 += pr12_1 * b12; out2 += pr12_2 * b12
            if NB > 13:
                pr13_0 = e13_0 * inv0; pr13_1 = e13_1 * inv1; pr13_2 = e13_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 13, pr13_0); tl.store(pb1 + 13, pr13_1); tl.store(pb2 + 13, pr13_2)
                out0 += pr13_0 * b13; out1 += pr13_1 * b13; out2 += pr13_2 * b13
            if NB > 14:
                pr14_0 = e14_0 * inv0; pr14_1 = e14_1 * inv1; pr14_2 = e14_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 14, pr14_0); tl.store(pb1 + 14, pr14_1); tl.store(pb2 + 14, pr14_2)
                out0 += pr14_0 * b14; out1 += pr14_1 * b14; out2 += pr14_2 * b14
            if NB > 15:
                pr15_0 = e15_0 * inv0; pr15_1 = e15_1 * inv1; pr15_2 = e15_2 * inv2
                if STORE_AUX:
                    tl.store(pb0 + 15, pr15_0); tl.store(pb1 + 15, pr15_1); tl.store(pb2 + 15, pr15_2)
                out0 += pr15_0 * b15; out1 += pr15_1 * b15; out2 += pr15_2 * b15

            if FUSE_LN:
                rm0 = tl.rsqrt(tl.sum(out0 * out0, axis=0) * inv_d + eps)
                rm1 = tl.rsqrt(tl.sum(out1 * out1, axis=0) * inv_d + eps)
                rm2 = tl.rsqrt(tl.sum(out2 * out2, axis=0) * inv_d + eps)
                if STORE_AUX:
                    rm_base = RSTD_M_ptr + row * stride_rmn
                    tl.store(rm_base + 0 * stride_rmq, rm0)
                    tl.store(rm_base + 1 * stride_rmq, rm1)
                    tl.store(rm_base + 2 * stride_rmq, rm2)
                tl.store(Y0_ptr + row * stride_y0n + offs_d, (out0 * rm0) * wq, mask=mask_d)
                tl.store(Y1_ptr + row * stride_y1n + offs_d, (out1 * rm1) * wk, mask=mask_d)
                tl.store(Y2_ptr + row * stride_y2n + offs_d, (out2 * rm2) * wv, mask=mask_d)
            else:
                tl.store(Y0_ptr + row * stride_y0n + offs_d, out0, mask=mask_d)
                tl.store(Y1_ptr + row * stride_y1n + offs_d, out1, mask=mask_d)
                tl.store(Y2_ptr + row * stride_y2n + offs_d, out2, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _ar_nq_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_yq, stride_yn, stride_probq, stride_probn,
        N, num_ctas, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Wave-coalesced general multi-query (`nq != 3`, e.g. `message_attn_res_all`) forward."""
        pid_r = tl.program_id(0)
        pid_q = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid_r
        while row < N:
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
            if NB > 12:
                b12 = tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l12 = tl.sum(b12 * q, axis=0); m_max = tl.maximum(m_max, l12)
            if NB > 13:
                b13 = tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l13 = tl.sum(b13 * q, axis=0); m_max = tl.maximum(m_max, l13)
            if NB > 14:
                b14 = tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l14 = tl.sum(b14 * q, axis=0); m_max = tl.maximum(m_max, l14)
            if NB > 15:
                b15 = tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l15 = tl.sum(b15 * q, axis=0); m_max = tl.maximum(m_max, l15)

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
            if NB > 12: e12 = tl.exp(l12 - m_max); denom += e12
            if NB > 13: e13 = tl.exp(l13 - m_max); denom += e13
            if NB > 14: e14 = tl.exp(l14 - m_max); denom += e14
            if NB > 15: e15 = tl.exp(l15 - m_max); denom += e15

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
            if NB > 12:
                pr12 = e12 * inv_den
                if STORE_AUX: tl.store(prob_base + 12, pr12)
                out += pr12 * b12
            if NB > 13:
                pr13 = e13 * inv_den
                if STORE_AUX: tl.store(prob_base + 13, pr13)
                out += pr13 * b13
            if NB > 14:
                pr14 = e14 * inv_den
                if STORE_AUX: tl.store(prob_base + 14, pr14)
                out += pr14 * b14
            if NB > 15:
                pr15 = e15 * inv_den
                if STORE_AUX: tl.store(prob_base + 15, pr15)
                out += pr15 * b15

            y_off = pid_q * stride_yq + row * stride_yn + offs_d
            if FUSE_LN:
                rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_M_ptr + pid_q * N + row, rstd_m)
                tl.store(Y_ptr + y_off, (out * rstd_m) * ln_w, mask=mask_d)
            else:
                tl.store(Y_ptr + y_off, out, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _smear_fwd_kernel(
        X_ptr, EN_ptr, PROJ_ptr, BIAS_ptr, SAME1_ptr,
        Y_ptr, RSTD_ptr, SIG_ptr,
        stride_xn, stride_yn,
        N, rows_per_cta, D: tl.constexpr, eps,
        STORE_AUX: tl.constexpr,
        ROUND_BF16: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Contiguous-tile `<eos>`-isolated `embed_rms_norm + SmearGate` forward (1 lower-halo row/CTA)."""
        pid = tl.program_id(0)
        row0 = pid * rows_per_cta
        if row0 >= N:
            return
        row_end = tl.minimum(N, row0 + rows_per_cta)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        w_en = tl.load(EN_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w_pr_raw = tl.load(PROJ_ptr + offs_d, mask=mask_d, other=0.0)
        w_pr = w_pr_raw.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else w_pr_raw.to(tl.float32)
        b_sm = tl.load(BIAS_ptr).to(tl.float32)

        prev_hf = tl.zeros([BLOCK_D], dtype=tl.float32)
        if row0 > 0:
            s_m1 = tl.load(SAME1_ptr + (row0 - 1)).to(tl.float32)
            if s_m1 != 0.0:
                xm1 = tl.load(X_ptr + (row0 - 1) * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rm1 = tl.rsqrt(tl.sum(xm1 * xm1, axis=0) * inv_d + eps)
                hm1 = xm1 * rm1 * w_en
                if ROUND_BF16:
                    hm1 = hm1.to(tl.bfloat16).to(tl.float32)
                prev_hf = s_m1 * hm1

        row = row0
        while row < row_end:
            x = tl.load(X_ptr + row * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            hf = x * rstd * w_en
            if ROUND_BF16:
                hf = hf.to(tl.bfloat16).to(tl.float32)

            dot = tl.sum(hf * w_pr, axis=0)
            if ROUND_BF16:
                dot = dot.to(tl.bfloat16).to(tl.float32)
            sig = tl.sigmoid(dot + b_sm)
            g = 0.20 * sig
            y_row = (1.0 - g) * hf + g * prev_hf

            if STORE_AUX:
                tl.store(RSTD_ptr + row, rstd)
                tl.store(SIG_ptr + row, sig)
            tl.store(Y_ptr + row * stride_yn + offs_d, y_row, mask=mask_d)

            if row + 1 < row_end:
                s_cur = tl.load(SAME1_ptr + row).to(tl.float32)
                prev_hf = s_cur * hf
            row += 1

    @triton.jit
    def _smear_bwd_kernel(
        DY_ptr, X_ptr, EN_ptr, PROJ_ptr, SAME1_ptr, RSTD_ptr, SIG_ptr,
        DX_ptr, PART_ptr,
        stride_dyn, stride_xn, stride_dxn, stride_part,
        N, rows_per_cta, D: tl.constexpr,
        ROUND_BF16: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Contiguous-tile dual-halo 1-row-lookahead `embed_rms_norm + SmearGate` backward."""
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        den_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwp_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        db_acc = 0.0

        row0 = pid * rows_per_cta
        if row0 < N:
            row_end = tl.minimum(N, row0 + rows_per_cta)
            w_en = tl.load(EN_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w_pr_raw = tl.load(PROJ_ptr + offs_d, mask=mask_d, other=0.0)
            w_pr = w_pr_raw.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else w_pr_raw.to(tl.float32)

            prev_hf = tl.zeros([BLOCK_D], dtype=tl.float32)
            if row0 > 0:
                s_m1 = tl.load(SAME1_ptr + (row0 - 1)).to(tl.float32)
                if s_m1 != 0.0:
                    xm1 = tl.load(X_ptr + (row0 - 1) * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    rm1 = tl.load(RSTD_ptr + (row0 - 1)).to(tl.float32)
                    hm1 = xm1 * rm1 * w_en
                    if ROUND_BF16:
                        hm1 = hm1.to(tl.bfloat16).to(tl.float32)
                    prev_hf = s_m1 * hm1

            x_cur = tl.load(X_ptr + row0 * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd_cur = tl.load(RSTD_ptr + row0).to(tl.float32)
            sig_cur = tl.load(SIG_ptr + row0).to(tl.float32)
            dy_cur = tl.load(DY_ptr + row0 * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)

            row = row0
            while row < row_end:
                x_hat = x_cur * rstd_cur
                hf = x_hat * w_en
                if ROUND_BF16:
                    hf = hf.to(tl.bfloat16).to(tl.float32)

                s_cur = 0.0
                if row + 1 < N:
                    s_cur = tl.load(SAME1_ptr + row).to(tl.float32)

                has_next_tile = (row + 1) < row_end
                if has_next_tile:
                    x_nxt = tl.load(X_ptr + (row + 1) * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    rstd_nxt = tl.load(RSTD_ptr + (row + 1)).to(tl.float32)
                    sig_nxt = tl.load(SIG_ptr + (row + 1)).to(tl.float32)
                    dy_nxt = tl.load(DY_ptr + (row + 1) * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                else:
                    x_nxt = x_cur
                    rstd_nxt = rstd_cur
                    if (row + 1 < N) and (s_cur != 0.0):
                        sig_nxt = tl.load(SIG_ptr + (row + 1)).to(tl.float32)
                        dy_nxt = tl.load(DY_ptr + (row + 1) * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    else:
                        sig_nxt = 0.0
                        dy_nxt = tl.zeros([BLOCK_D], dtype=tl.float32)

                g_cur = 0.20 * sig_cur
                g_nxt = 0.20 * sig_nxt

                dz = tl.sum(dy_cur * (prev_hf - hf), axis=0) * (0.20 * sig_cur * (1.0 - sig_cur))
                db_acc += dz
                d_dot = dz.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else dz
                dwp_acc += d_dot * hf

                t_self = (1.0 - g_cur) * dy_cur
                t_next = (s_cur * g_nxt) * dy_nxt
                t_gate = d_dot * w_pr
                if ROUND_BF16:
                    s12 = (t_self.to(tl.bfloat16).to(tl.float32) + t_next.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                    dh = (s12 + t_gate.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                else:
                    dh = t_self + t_next + t_gate

                den_acc += dh * x_hat
                dh_w = dh * w_en
                c1 = tl.sum(dh_w * x_hat, axis=0) * inv_d
                dx = rstd_cur * (dh_w - c1 * x_hat)
                tl.store(DX_ptr + row * stride_dxn + offs_d, dx, mask=mask_d)

                prev_hf = s_cur * hf
                x_cur = x_nxt
                rstd_cur = rstd_nxt
                sig_cur = sig_nxt
                dy_cur = dy_nxt
                row += 1

        part_base = PART_ptr + pid * stride_part
        tl.store(part_base + offs_d, den_acc, mask=mask_d)
        tl.store(part_base + D + offs_d, dwp_acc, mask=mask_d)
        tl.store(part_base + 2 * D, db_acc)


# ==============================================================================
# Host Launchers & Autograd Wrappers (Plug-In Contract with Part A `sr28`)
# ==============================================================================
def run_rms_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    *,
    store_aux: bool,
):
    x_c = x.contiguous()
    N, D = x_c.shape
    has_w = weight is not None
    w_c = weight.contiguous() if has_w else x_c
    y = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    if N == 0:
        rstd = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        return y, x_c, w_c, rstd
    rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None
    bd = pick_block_d(D)
    num_ctas = pick_persistent_ctas(N, bd, nq=1, nb=0)
    _rms_norm_fwd_kernel[(num_ctas,)](
        x_c, w_c, y, rstd if store_aux else x_c,
        x_c.stride(0), y.stride(0),
        N, num_ctas, D, float(eps),
        HAS_WEIGHT=has_w, STORE_AUX=store_aux, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=1, nb=0),
    )
    return y, x_c, w_c, rstd


def run_rms_norm_3way_fwd(
    x: torch.Tensor,
    q_ln_w: torch.Tensor,
    k_ln_w: torch.Tensor,
    v_ln_w: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    store_aux: bool,
):
    x_c = x.contiguous()
    N, D = x_c.shape
    wq_c, wk_c, wv_c = q_ln_w.contiguous(), k_ln_w.contiguous(), v_ln_w.contiguous()
    y = torch.empty((3, N, D), device=x_c.device, dtype=out_dtype)
    if N == 0:
        rstd = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        return y[0], y[1], y[2], x_c, (wq_c, wk_c, wv_c), rstd
    rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None
    bd = pick_block_d(D)
    num_ctas = pick_persistent_ctas(N, bd, nq=3, nb=0)
    _rms_norm_3way_fwd_kernel[(num_ctas,)](
        x_c, wq_c, wk_c, wv_c,
        y[0], y[1], y[2], rstd if store_aux else x_c,
        x_c.stride(0), y[0].stride(0), y[1].stride(0), y[2].stride(0),
        N, num_ctas, D, float(eps),
        STORE_AUX=store_aux, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=3, nb=0),
    )
    return y[0], y[1], y[2], x_c, (wq_c, wk_c, wv_c), rstd


def run_ar1_fwd(
    partial: torch.Tensor,
    query: torch.Tensor,
    ln_w: torch.Tensor | None,
    blocks: list[torch.Tensor] | tuple[torch.Tensor, ...],
    eps: float,
    out_dtype: torch.dtype,
    *,
    store_aux: bool,
):
    p_c = partial.contiguous()
    q_c = query.contiguous()
    N, D = p_c.shape
    nb = len(blocks)
    b_list = [b.contiguous() for b in blocks]
    fuse_ln = ln_w is not None
    w_c = ln_w.contiguous() if fuse_ln else p_c
    eff_dt = out_dtype if fuse_ln else torch.float32
    y = torch.empty((N, D), device=p_c.device, dtype=eff_dt)
    if N == 0:
        rstd_p = torch.empty((0,), device=p_c.device, dtype=torch.float32) if store_aux else None
        probs = torch.empty((0, nb + 1), device=p_c.device, dtype=torch.float32) if store_aux else None
        rstd_m = (torch.empty((0,), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p) if store_aux else None
        return y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m

    rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32) if store_aux else None
    probs = torch.empty((N, nb + 1), device=p_c.device, dtype=torch.float32) if store_aux else None
    rstd_m = (torch.empty((N,), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p) if store_aux else None

    bd = pick_block_d(D)
    num_ctas = pick_persistent_ctas(N, bd, nq=1, nb=nb, is_attnres=True)
    b_ptrs = pad_block_ptrs_16(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    scale = D ** -0.5

    _ar1_fwd_kernel[(num_ctas,)](
        p_c, q_c, w_c,
        *b_ptrs,
        y,
        rstd_p if store_aux else p_c,
        probs if store_aux else p_c,
        rstd_m if (store_aux and fuse_ln) else p_c,
        p_c.stride(0), stride_bn, y.stride(0), (nb + 1),
        N, num_ctas, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=store_aux, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=1, nb=nb, is_attnres=True),
    )
    return y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m


def run_ar3_fwd(
    partial: torch.Tensor,
    query_2d: torch.Tensor,
    q_ln_w: torch.Tensor | None,
    k_ln_w: torch.Tensor | None,
    v_ln_w: torch.Tensor | None,
    blocks: list[torch.Tensor] | tuple[torch.Tensor, ...],
    eps: float,
    out_dtype: torch.dtype,
    *,
    store_aux: bool,
    layout: str = "stacked",
):
    """Single-CTA 3-way forward.

    `layout`:
      - `"stacked"`: `probs` is `(3, N, nb + 1)` and `rstd_m` is `(3, N)` (plugs directly into stock `_ar_nq_bwd_kernel`).
      - `"interleaved"`: `probs` is `(N, 3 * (nb + 1))` and `rstd_m` is `(N, 3)` (zero-copy contract for `@sr-28` Part A `_ar3_bwd_kernel`).
    """
    p_c = partial.contiguous()
    q_c = query_2d.contiguous()
    N, D = p_c.shape
    nb = len(blocks)
    b_list = [b.contiguous() for b in blocks]
    fuse_ln = q_ln_w is not None
    wq_c = q_ln_w.contiguous() if fuse_ln else p_c
    wk_c = k_ln_w.contiguous() if fuse_ln else p_c
    wv_c = v_ln_w.contiguous() if fuse_ln else p_c
    eff_dt = out_dtype if fuse_ln else torch.float32
    y = torch.empty((3, N, D), device=p_c.device, dtype=eff_dt)

    interleaved = (layout == "interleaved")
    if N == 0:
        rstd_p = torch.empty((0,), device=p_c.device, dtype=torch.float32) if store_aux else None
        if store_aux:
            probs = (
                torch.empty((0, 3 * (nb + 1)), device=p_c.device, dtype=torch.float32)
                if interleaved
                else torch.empty((3, 0, nb + 1), device=p_c.device, dtype=torch.float32)
            )
            rstd_m = (
                (torch.empty((0, 3), device=p_c.device, dtype=torch.float32) if interleaved else torch.empty((3, 0), device=p_c.device, dtype=torch.float32))
                if fuse_ln
                else rstd_p
            )
        else:
            probs, rstd_m = None, None
        return y, p_c, q_c, (wq_c, wk_c, wv_c), b_list, rstd_p, probs, rstd_m

    if store_aux:
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32)
        if interleaved:
            probs = torch.empty((N, 3 * (nb + 1)), device=p_c.device, dtype=torch.float32)
            stride_probq, stride_probn = (nb + 1), 3 * (nb + 1)
            if fuse_ln:
                rstd_m = torch.empty((N, 3), device=p_c.device, dtype=torch.float32)
                stride_rmq, stride_rmn = 1, 3
            else:
                rstd_m = rstd_p
                stride_rmq, stride_rmn = 0, 1
        else:
            probs = torch.empty((3, N, nb + 1), device=p_c.device, dtype=torch.float32)
            stride_probq, stride_probn = N * (nb + 1), (nb + 1)
            if fuse_ln:
                rstd_m = torch.empty((3, N), device=p_c.device, dtype=torch.float32)
                stride_rmq, stride_rmn = N, 1
            else:
                rstd_m = rstd_p
                stride_rmq, stride_rmn = 0, 1
    else:
        rstd_p, probs, rstd_m = None, None, None
        stride_probq, stride_probn, stride_rmq, stride_rmn = 0, 0, 0, 0

    bd = pick_block_d(D)
    num_ctas = pick_persistent_ctas(N, bd, nq=3, nb=nb, is_attnres=True)
    b_ptrs = pad_block_ptrs_16(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    scale = D ** -0.5

    _ar3_fwd_kernel[(num_ctas,)](
        p_c, q_c, wq_c, wk_c, wv_c,
        *b_ptrs,
        y[0], y[1], y[2],
        rstd_p if store_aux else p_c,
        probs if store_aux else p_c,
        rstd_m if (store_aux and fuse_ln) else p_c,
        p_c.stride(0), stride_bn, y[0].stride(0), y[1].stride(0), y[2].stride(0),
        stride_probq, stride_probn, stride_rmq, stride_rmn,
        N, num_ctas, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=store_aux, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=3, nb=nb, is_attnres=True),
    )
    return y, p_c, q_c, (wq_c, wk_c, wv_c), b_list, rstd_p, probs, rstd_m


def run_ar_nq_fwd(
    partial: torch.Tensor,
    query_2d: torch.Tensor,
    ln_w_2d: torch.Tensor | None,
    blocks: list[torch.Tensor] | tuple[torch.Tensor, ...],
    eps: float,
    out_dtype: torch.dtype,
    *,
    store_aux: bool,
):
    nq = query_2d.shape[0]
    if nq == 3:
        if ln_w_2d is not None:
            w_c = ln_w_2d.contiguous()
            y, p_c, q_c, _, b_list, rstd_p, probs, rstd_m = run_ar3_fwd(
                partial, query_2d, w_c[0], w_c[1], w_c[2], blocks, eps, out_dtype,
                store_aux=store_aux, layout="stacked",
            )
            return y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m
        y, p_c, q_c, _, b_list, rstd_p, probs, rstd_m = run_ar3_fwd(
            partial, query_2d, None, None, None, blocks, eps, out_dtype,
            store_aux=store_aux, layout="stacked",
        )
        return y, p_c, q_c, p_c, b_list, rstd_p, probs, rstd_m

    p_c = partial.contiguous()
    q_c = query_2d.contiguous()
    N, D = p_c.shape
    nb = len(blocks)
    b_list = [b.contiguous() for b in blocks]
    fuse_ln = ln_w_2d is not None
    w_c = ln_w_2d.contiguous() if fuse_ln else p_c
    y = torch.empty((nq, N, D), device=p_c.device, dtype=out_dtype)
    if N == 0:
        rstd_p = torch.empty((0,), device=p_c.device, dtype=torch.float32) if store_aux else None
        probs = torch.empty((nq, 0, nb + 1), device=p_c.device, dtype=torch.float32) if store_aux else None
        rstd_m = (torch.empty((nq, 0), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p) if store_aux else None
        return y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m

    rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32) if store_aux else None
    probs = torch.empty((nq, N, nb + 1), device=p_c.device, dtype=torch.float32) if store_aux else None
    rstd_m = (torch.empty((nq, N), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p) if store_aux else None

    bd = pick_block_d(D)
    num_ctas = max(1, pick_persistent_ctas(N, bd, nq=nq, nb=nb, is_attnres=True) // max(1, min(nq, 4)))
    b_ptrs = pad_block_ptrs_16(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    scale = D ** -0.5

    _ar_nq_fwd_kernel[(num_ctas, nq)](
        p_c, q_c, w_c,
        *b_ptrs,
        y,
        rstd_p if store_aux else p_c,
        probs if store_aux else p_c,
        rstd_m if (store_aux and fuse_ln) else p_c,
        p_c.stride(0), stride_bn, y.stride(0), y.stride(1),
        probs.stride(0) if store_aux else 0,
        probs.stride(1) if store_aux else 0,
        N, num_ctas, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=store_aux, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=nq, nb=nb, is_attnres=True),
    )
    return y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m


# ==============================================================================
# Fused `embed_rms_norm + <eos>-SmearGate` Runner & Autograd Function
# ==============================================================================
def run_smear_fwd(
    x_emb: torch.Tensor,
    embed_norm: torch.Tensor,
    smear_proj: torch.Tensor,
    smear_bias: torch.Tensor,
    same1: torch.Tensor,
    eps: float,
    act_dt: torch.dtype,
    *,
    store_aux: bool,
):
    x_c = x_emb.contiguous()
    en_c = embed_norm.contiguous()
    pr_c = smear_proj.contiguous()
    bi_c = smear_bias.contiguous()
    N, D = x_c.shape
    y = torch.empty((N, D), device=x_c.device, dtype=act_dt)
    if N == 0:
        rstd = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        sig = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        s1_c = x_c
        return y, x_c, en_c, pr_c, bi_c, s1_c, rstd, sig

    s1_c = same1.reshape(-1).contiguous() if N > 1 else x_c
    rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None
    sig = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None

    bd = pick_block_d(D)
    rows_per_cta = pick_smear_rows_per_cta(N, bd)
    num_ctas = triton.cdiv(N, rows_per_cta)
    round_bf16 = (act_dt == torch.bfloat16)

    _smear_fwd_kernel[(num_ctas,)](
        x_c, en_c, pr_c, bi_c, s1_c,
        y,
        rstd if store_aux else x_c,
        sig if store_aux else x_c,
        x_c.stride(0), y.stride(0),
        N, rows_per_cta, D, float(eps),
        STORE_AUX=store_aux, ROUND_BF16=round_bf16, BLOCK_D=bd,
        num_warps=pick_smear_warps(bd),
    )
    return y, x_c, en_c, pr_c, bi_c, s1_c, rstd, sig


class _EmbedNormSmearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_emb: torch.Tensor,
        embed_norm: torch.Tensor,
        smear_proj: torch.Tensor,
        smear_bias: torch.Tensor,
        same1: torch.Tensor,
        eps: float,
        act_dt: torch.dtype,
    ) -> torch.Tensor:
        y, x_c, en_c, pr_c, bi_c, s1_c, rstd, sig = run_smear_fwd(
            x_emb, embed_norm, smear_proj, smear_bias, same1, eps, act_dt, store_aux=True
        )
        ctx.save_for_backward(x_c, en_c, pr_c, bi_c, s1_c, rstd, sig)
        ctx.act_dt = act_dt
        ctx.x_dtype = x_emb.dtype
        ctx.en_dtype = embed_norm.dtype
        ctx.proj_dtype = smear_proj.dtype
        ctx.bias_dtype = smear_bias.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, en_c, pr_c, bi_c, s1_c, rstd, sig = ctx.saved_tensors
        N, D = x_c.shape
        if N == 0:
            return (
                torch.zeros_like(x_c, dtype=ctx.x_dtype),
                torch.zeros_like(en_c, dtype=ctx.en_dtype),
                torch.zeros_like(pr_c, dtype=ctx.proj_dtype),
                torch.zeros_like(bi_c, dtype=ctx.bias_dtype),
                None,
                None,
                None,
            )
        dy_c = dy.contiguous()
        bd = pick_block_d(D)
        rows_per_cta = pick_smear_rows_per_cta(N, bd)
        num_ctas = triton.cdiv(N, rows_per_cta)
        round_bf16 = (ctx.act_dt == torch.bfloat16)

        dx = torch.empty((N, D), device=x_c.device, dtype=ctx.x_dtype)
        stride_part = 2 * D + 16
        part = torch.empty((num_ctas, stride_part), device=x_c.device, dtype=torch.float32)

        _smear_bwd_kernel[(num_ctas,)](
            dy_c, x_c, en_c, pr_c, s1_c, rstd, sig,
            dx, part,
            dy_c.stride(0), x_c.stride(0), dx.stride(0), stride_part,
            N, rows_per_cta, D,
            ROUND_BF16=round_bf16, BLOCK_D=bd,
            num_warps=pick_smear_warps(bd),
        )
        part_sum = part.sum(dim=0)
        den = part_sum[:D].to(ctx.en_dtype)
        dproj_raw = part_sum[D : 2 * D]
        if round_bf16:
            dproj_raw = dproj_raw.to(torch.bfloat16)
        dproj = dproj_raw.to(ctx.proj_dtype)
        dbias = part_sum[2 * D : 2 * D + 1].reshape_as(bi_c).to(ctx.bias_dtype)
        return dx, den, dproj, dbias, None, None, None


def embed_norm_and_smear(
    x_emb: torch.Tensor,
    embed_norm: torch.Tensor,
    smear_proj: torch.Tensor | None,
    smear_bias: torch.Tensor | None,
    same1: torch.Tensor,
    eps: float = 1e-6,
    act_dt: torch.dtype | None = None,
) -> torch.Tensor:
    """Drop-in replacement for `model.py:1311-1320` (`embed_norm` + `<eos>`-SmearGate)."""
    if act_dt is None:
        act_dt = torch.bfloat16 if x_emb.is_cuda else torch.float32
    if smear_proj is None:
        if use_triton(x_emb, 0) and x_emb.ndim == 2:
            need_grad = torch.is_grad_enabled() and (x_emb.requires_grad or embed_norm.requires_grad)
            if not need_grad:
                y, _, _, _ = run_rms_norm_fwd(x_emb, embed_norm, eps, act_dt, store_aux=False)
                return y
        return F.rms_norm(x_emb.float(), (x_emb.shape[-1],), weight=embed_norm.float(), eps=eps).to(act_dt)

    if not (use_triton(x_emb, 0) and x_emb.ndim == 2):
        return ref_embed_norm_and_smear(x_emb, embed_norm, smear_proj, smear_bias, same1, eps, act_dt)

    need_grad = torch.is_grad_enabled() and (
        x_emb.requires_grad
        or embed_norm.requires_grad
        or smear_proj.requires_grad
        or (smear_bias is not None and smear_bias.requires_grad)
    )
    if not need_grad:
        y, _, _, _, _, _, _, _ = run_smear_fwd(
            x_emb, embed_norm, smear_proj, smear_bias, same1, eps, act_dt, store_aux=False
        )
        return y
    return _EmbedNormSmearFn.apply(x_emb, embed_norm, smear_proj, smear_bias, same1, float(eps), act_dt)


def gpu_self_check_and_bench(
    device: torch.device,
    shapes: tuple[tuple[str, int, int, int], ...] = (("130M", 512, 65536, 4),),
    iters: int = 20,
) -> list[str]:
    """Silicon exactness check + standalone CUDA-event op microbenchmark (stock vs sr37 Part B)."""
    global ENABLED
    import inkling_attnres_v2 as iar2

    prev_enabled = ENABLED
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device)
    notes: list[str] = []
    try:
        for tag, D, N_bench, nb in shapes:
            g = torch.Generator(device=device).manual_seed(9037 + D)
            N_chk = 4096
            p0 = torch.randn((N_chk, D), generator=g, device=device, dtype=torch.float32)
            q1 = torch.randn((D,), generator=g, device=device, dtype=torch.float32)
            q3 = torch.randn((3, 1, D), generator=g, device=device, dtype=torch.float32)
            wq = torch.randn((D,), generator=g, device=device, dtype=torch.float32)
            wk = torch.randn((D,), generator=g, device=device, dtype=torch.float32)
            wv = torch.randn((D,), generator=g, device=device, dtype=torch.float32)
            blks = [torch.randn((N_chk, D), generator=g, device=device, dtype=torch.bfloat16) for _ in range(nb)]

            ENABLED = False
            s_r1 = iar2.rms_norm_bf16(p0, wq, 1e-6, torch.bfloat16)
            s_a1 = iar2.block_attn_res_rms_norm(blks, p0, q1, wq, 1e-6, torch.bfloat16)
            s_3n = iar2.block_attn_res_rms_norm_3way([], p0, None, wq, wk, wv, 1e-6, torch.bfloat16)
            s_a3 = iar2.block_attn_res_rms_norm_3way(blks, p0, q3, wq, wk, wv, 1e-6, torch.bfloat16)

            ENABLED = True
            t_r1 = iar2.rms_norm_bf16(p0, wq, 1e-6, torch.bfloat16)
            t_a1 = iar2.block_attn_res_rms_norm(blks, p0, q1, wq, 1e-6, torch.bfloat16)
            t_3n = iar2.block_attn_res_rms_norm_3way([], p0, None, wq, wk, wv, 1e-6, torch.bfloat16)
            t_a3 = iar2.block_attn_res_rms_norm_3way(blks, p0, q3, wq, wk, wv, 1e-6, torch.bfloat16)
            with torch.inference_mode():
                i_a1 = iar2.block_attn_res_rms_norm(blks, p0, q1, wq, 1e-6, torch.bfloat16)
                i_a3 = iar2.block_attn_res_rms_norm_3way(blks, p0, q3, wq, wk, wv, 1e-6, torch.bfloat16)

            d_fwd = max(
                float((t_r1.float() - s_r1.float()).abs().max().item()),
                float((t_a1.float() - s_a1.float()).abs().max().item()),
                max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(t_3n, s_3n)),
                max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(t_a3, s_a3)),
                float((i_a1.float() - t_a1.float()).abs().max().item()),
                max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(i_a3, t_a3)),
            )

            x_e = torch.randn((N_chk, D), generator=g, device=device, dtype=torch.bfloat16)
            en_w = torch.randn((D,), generator=g, device=device, dtype=torch.float32)
            pr_w = (torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.1)
            bi_w = torch.tensor([-2.0], device=device, dtype=torch.float32)
            s1 = (torch.rand((N_chk - 1, 1), generator=g, device=device) > 0.02).float()
            dy = torch.randn((N_chk, D), generator=g, device=device, dtype=torch.bfloat16)

            xr = x_e.detach().clone().requires_grad_(True)
            enr = en_w.detach().clone().requires_grad_(True)
            prr = pr_w.detach().clone().requires_grad_(True)
            bir = bi_w.detach().clone().requires_grad_(True)
            yr = ref_embed_norm_and_smear(xr, enr, prr, bir, s1, 1e-6, torch.bfloat16)
            yr.backward(dy)

            xt = x_e.detach().clone().requires_grad_(True)
            ent = en_w.detach().clone().requires_grad_(True)
            prt = pr_w.detach().clone().requires_grad_(True)
            bit = bi_w.detach().clone().requires_grad_(True)
            yt = embed_norm_and_smear(xt, ent, prt, bit, s1, 1e-6, torch.bfloat16)
            yt.backward(dy)
            with torch.inference_mode():
                yi = embed_norm_and_smear(x_e, en_w, pr_w, bi_w, s1, 1e-6, torch.bfloat16)

            sm_dy = float((yt.float() - yr.float()).abs().max().item())
            sm_di = float((yi.float() - yt.float()).abs().max().item())
            sm_dx = float((xt.grad.float() - xr.grad.float()).abs().max().item())
            sm_den = float((ent.grad.float() - enr.grad.float()).abs().max().item())
            sm_dpr = float((prt.grad.float() - prr.grad.float()).abs().max().item())
            sm_dbi = float((bit.grad.float() - bir.grad.float()).abs().max().item())
            notes.append(
                f"[sr37_check] {tag} D={D} nb={nb}: attnres_fwd_max|d|={d_fwd:.2e} "
                f"smear(|dy|={sm_dy:.2e},|inf|={sm_di:.2e},|dx|={sm_dx:.2e},|den|={sm_den:.2e},|dpr|={sm_dpr:.2e},|dbi|={sm_dbi:.2e})"
            )
            del p0, blks, x_e, xr, xt, yr, yt, yi, dy

            # Standalone op microbenchmark at real ladder N_bench
            pb = torch.randn((N_bench, D), generator=g, device=device, dtype=torch.float32)
            bb = [torch.randn((N_bench, D), generator=g, device=device, dtype=torch.bfloat16) for _ in range(nb)]
            xb = torch.randn((N_bench, D), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True)
            enb = en_w.detach().clone().requires_grad_(True)
            prb = pr_w.detach().clone().requires_grad_(True)
            bib = bi_w.detach().clone().requires_grad_(True)
            s1b = (torch.rand((N_bench - 1, 1), generator=g, device=device) > 0.002).float()
            dyb = torch.randn((N_bench, D), generator=g, device=device, dtype=torch.bfloat16)

            def _time_us(fn):
                for _ in range(4):
                    fn()
                torch.cuda.synchronize(device)
                ts = []
                for _ in range(iters):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    fn()
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1000.0)
                ts.sort()
                return ts[len(ts) // 2]

            def _stk_ar3():
                global ENABLED
                ENABLED = False
                iar2.block_attn_res_rms_norm_3way(bb, pb, q3, wq, wk, wv, 1e-6, torch.bfloat16)

            def _tri_ar3_aux():
                global ENABLED
                ENABLED = True
                run_ar3_fwd(pb, q3.squeeze(1), wq, wk, wv, bb, 1e-6, torch.bfloat16, store_aux=True)

            def _tri_ar3_inf():
                global ENABLED
                ENABLED = True
                with torch.inference_mode():
                    iar2.block_attn_res_rms_norm_3way(bb, pb, q3, wq, wk, wv, 1e-6, torch.bfloat16)

            def _stk_rms3():
                global ENABLED
                ENABLED = False
                iar2.block_attn_res_rms_norm_3way([], pb, None, wq, wk, wv, 1e-6, torch.bfloat16)

            def _tri_rms3():
                global ENABLED
                ENABLED = True
                iar2.block_attn_res_rms_norm_3way([], pb, None, wq, wk, wv, 1e-6, torch.bfloat16)

            def _stk_smear_fb():
                xb.grad = enb.grad = prb.grad = bib.grad = None
                y = ref_embed_norm_and_smear(xb, enb, prb, bib, s1b, 1e-6, torch.bfloat16)
                y.backward(dyb)

            def _tri_smear_fb():
                global ENABLED
                ENABLED = True
                xb.grad = enb.grad = prb.grad = bib.grad = None
                y = embed_norm_and_smear(xb, enb, prb, bib, s1b, 1e-6, torch.bfloat16)
                y.backward(dyb)

            def _stk_smear_inf():
                with torch.inference_mode():
                    ref_embed_norm_and_smear(xb, enb, prb, bib, s1b, 1e-6, torch.bfloat16)

            def _tri_smear_inf():
                global ENABLED
                ENABLED = True
                with torch.inference_mode():
                    embed_norm_and_smear(xb, enb, prb, bib, s1b, 1e-6, torch.bfloat16)

            u_sa3 = _time_us(_stk_ar3)
            u_ta3 = _time_us(_tri_ar3_aux)
            u_ia3 = _time_us(_tri_ar3_inf)
            u_sr3 = _time_us(_stk_rms3)
            u_tr3 = _time_us(_tri_rms3)
            u_ssm = _time_us(_stk_smear_fb)
            u_tsm = _time_us(_tri_smear_fb)
            u_ism_s = _time_us(_stk_smear_inf)
            u_ism_t = _time_us(_tri_smear_inf)
            notes.append(
                f"[sr37_bench] {tag} N={N_bench} D={D} nb={nb} (us): "
                f"ar3_fwd {u_sa3:.1f}->{u_ta3:.1f} (inf {u_ia3:.1f}); "
                f"rms3_fwd {u_sr3:.1f}->{u_tr3:.1f}; "
                f"smear_fb {u_ssm:.1f}->{u_tsm:.1f} (inf {u_ism_s:.1f}->{u_ism_t:.1f})"
            )
            del pb, bb, xb, enb, prb, bib, s1b, dyb
            torch.cuda.empty_cache()
    finally:
        ENABLED = prev_enabled
        torch.set_rng_state(rng_cpu)
        torch.cuda.set_rng_state(rng_cuda, device)
    return notes

