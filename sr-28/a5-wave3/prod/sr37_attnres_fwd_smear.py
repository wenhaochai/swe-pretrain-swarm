"""SM90 Triton forward + SmearGate fusions for Inkling 2 Mini (`A5` Part B — `sr-37` v4).

Scope (`#786e5c9` 3-way split with `sr-28` lead + `sr-38`):
  1. `_rms_norm_fwd_kernel`: persistent grid-stride RMSNorm forward (`128-bit .v4.b32` loads/stores + `STORE_AUX`).
  2. `_rms_norm_3way_fwd_kernel`: single-pass 3-way Q/K/V RMSNorm forward (`NB == 0` full-attn layer 0, hoisted `WQ/WK/WV`, `-85.7%` in-loop loads).
  3. `_ar1_fwd_kernel`: single-query BlockAttnRes + optional RMSNorm forward (`NB in 0..16`, `HOIST_Q`/`HOIST_W`, `128-bit .v4.b32`, upfront `MLP = NB + 1`, batched dot reduction).
  4. `_ar3_fwd_kernel`: single-CTA 3-query (`nq == 3`) BlockAttnRes + Q/K/V RMSNorm forward (`NB in 1..16`, `HOIST_Q`/`HOIST_W`, `128-bit .v4.b32`, `stacked` + `interleaved` aux layouts, `_sum16` batched 3-query dot reductions + `_sum4` batched 3-output RMSNorm reduction).
  5. `_ar_nq_fwd_kernel`: persistent multi-query (`nq > 3`) BlockAttnRes forward (`NB in 1..16`, `HOIST_Q`/`HOIST_W`, `STORE_AUX`).
  6. `embed_norm_and_smear` (`_smear_fwd_kernel` + `_smear_bwd_kernel`): fused `embed_norm` + `<eos>`-masked `SmearGate` forward (`128-bit .v4.b32`, doubled SM90 CTA occupancy) + backward (`inference_mode` safe, zero intermediate `[N, D]` HBM round-trips).

Exact math contract (Rules 1, 2, 6, 7, 12):
  - All reductions, dot products, softmax, RMSNorm `rstd`, and residual mixtures run in FP32.
  - Zero TF32, zero FP8, zero fast-math approximation; `0.0` diff between training forward and `torch.inference_mode()` forward.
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

ENABLED: bool = os.environ.get("SR37_DISABLE", "0") != "1"
_FORCE_TRITON: bool = os.environ.get("TRITON_INTERPRET", "0") == "1"
MAX_FUSED_BLOCKS: int = 16
SM90_NUM_SMS: int = 132


def _contig(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous() else x.contiguous()


def use_triton(x: torch.Tensor, nb: int = 0) -> bool:
    if not (ENABLED and _HAS_TRITON):
        return False
    if not (x.is_cuda or _FORCE_TRITON):
        return False
    return nb <= MAX_FUSED_BLOCKS and x.shape[-1] <= 2048


def pick_block_d(D: int) -> int:
    return max(128, triton.next_power_of_2(D))


def pick_fwd_warps(
    block_d: int, nq: int = 1, nb: int = 0, is_attnres: bool = False, fuse_ln: bool = True
) -> int:
    """SM90 warp count maximizing 128-bit `.v4.b32` (`LDG.E.128`/`STG.E.128`) width and `>=16` warps/SM (`0B` spill)."""
    if block_d >= 2048:
        if not is_attnres:
            return 8
        if nq == 1:
            return 16 if nb >= 8 else 8
        return 16 if nb >= 6 else 8
    if block_d >= 1024:
        if not is_attnres:
            return 4
        if nq == 1:
            return 8 if nb >= 8 else 4
        return 8 if nb >= 6 else 4
    if block_d >= 512:
        if not is_attnres:
            return 2
        if nq == 1:
            return 4 if nb >= 8 else 2
        return 4 if nb >= 6 else 2
    return 2


def pick_smear_fwd_warps(block_d: int) -> int:
    if block_d >= 2048:
        return 8
    if block_d >= 1024:
        return 4
    return 2


def pick_smear_warps(block_d: int) -> int:
    if block_d >= 2048:
        return 16
    if block_d >= 1024:
        return 8
    return 4


def _pick_ar1_hoist(block_d: int, nb: int, fuse_ln: bool) -> tuple[bool, bool]:
    """Select `(HOIST_Q, HOIST_W)` keeping `0B` spill and optimal SM90 warp occupancy."""
    if not fuse_ln:
        return True, False
    if block_d >= 2048:
        return True, (nb <= 2 or nb >= 8)
    return True, (nb <= 5 or nb >= 8)


def _pick_ar3_hoist(block_d: int, nb: int, D: int, fuse_ln: bool, store_aux: bool) -> tuple[bool, bool]:
    """Select `(HOIST_Q, HOIST_W)` keeping `<=128` regs (`>=16` warps/SM) across all `SA=0/1` shapes."""
    if not fuse_ln:
        return True, False
    eff_d = D if D > 0 else block_d
    if block_d >= 2048:
        return True, (nb <= 3 or nb >= 6)
    if eff_d <= 768 and block_d >= 1024:
        return True, (nb <= 2 or nb >= 6)
    hoist_q = not (nb == 5 and store_aux)
    hoist_w = (nb <= 3 or nb >= 6)
    return hoist_q, hoist_w


def _pick_arnq_hoist(nb: int, fuse_ln: bool) -> tuple[bool, bool]:
    return True, bool(fuse_ln and (nb <= 2 or nb >= 6))


_OCC_AR1_512_LN1_SA1 = (25, 18, 16, 14, 12, 10, 10, 9, 7, 7, 6, 5, 5, 5, 4, 4, 4)
_OCC_AR1_512_LN1_SA0 = (25, 21, 18, 14, 12, 10, 10, 8, 7, 7, 6, 5, 5, 5, 4, 4, 4)
_OCC_AR1_512_LN0 = (25, 21, 18, 16, 14, 12, 10, 9, 7, 7, 6, 6, 5, 5, 5, 4, 4)

_OCC_AR1_768_LN1_SA1 = (12, 9, 8, 7, 6, 5, 5, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2)
_OCC_AR1_768_LN1_SA0 = (12, 10, 8, 7, 6, 5, 5, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2)
_OCC_AR1_768_LN0 = (12, 10, 9, 8, 7, 6, 5, 5, 4, 3, 3, 3, 2, 2, 2, 2, 2)

_OCC_AR1_1024_LN1_SA1 = (12, 9, 8, 7, 6, 5, 5, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2)
_OCC_AR1_1024_LN1_SA0 = (12, 10, 9, 7, 6, 5, 5, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2)
_OCC_AR1_1024_LN0 = (12, 10, 9, 8, 7, 6, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2)

_OCC_AR1_2048_LN1_SA1 = (6, 5, 4, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1)
_OCC_AR1_2048_LN1_SA0 = (6, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1)
_OCC_AR1_2048_LN0 = (6, 5, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1)

_OCC_AR3_512_LN1_SA1 = (10, 8, 8, 8, 8, 8, 4, 4, 4)
_OCC_AR3_512_LN1_SA0 = (10, 10, 8, 8, 8, 8, 5, 5, 4)
_OCC_AR3_512_LN0 = (16, 14, 12, 10, 8, 8, 6, 5, 5)

_OCC_AR3_768_LN1_SA1 = (5, 4, 4, 5, 4, 4, 2, 2, 2)
_OCC_AR3_768_LN1_SA0 = (5, 4, 4, 5, 4, 4, 2, 2, 2)
_OCC_AR3_768_LN0 = (7, 7, 6, 5, 4, 4, 3, 2, 2)

_OCC_AR3_1024_LN1_SA1 = (5, 4, 4, 4, 4, 4, 2, 2, 2)
_OCC_AR3_1024_LN1_SA0 = (5, 5, 4, 4, 4, 4, 2, 2, 2)
_OCC_AR3_1024_LN0 = (8, 7, 6, 5, 4, 4, 3, 2, 2)

_OCC_AR3_2048_LN1_SA1 = (2, 2, 2, 2, 2, 2, 1, 1, 1)
_OCC_AR3_2048_LN1_SA0 = (2, 2, 2, 2, 2, 2, 1, 1, 1)
_OCC_AR3_2048_LN0 = (4, 3, 2, 2, 2, 2, 1, 1, 1)


def _exact_sm90_occ_ctas(
    block_d: int,
    nq: int = 1,
    nb: int = 0,
    is_attnres: bool = False,
    D: int = 0,
    fuse_ln: bool = True,
    store_aux: bool = True,
) -> int:
    """Hardware-exact SM90 resident CTAs/SM (`ptxas -v -arch=sm_90a`) for `1.00`-wave persistent launch."""
    eff_d = D if D > 0 else block_d
    idx = min(max(0, nb), 16)
    if not is_attnres:
        if block_d >= 2048:
            return 4 if nq >= 3 else 8
        if block_d >= 1024:
            if nq >= 3:
                return 10 if eff_d <= 768 else 9
            return 12
        if block_d >= 512:
            return 18 if nq >= 3 else 24
        return 24
    if nq == 1:
        if block_d >= 2048:
            if not fuse_ln:
                return _OCC_AR1_2048_LN0[idx]
            return (_OCC_AR1_2048_LN1_SA1 if store_aux else _OCC_AR1_2048_LN1_SA0)[idx]
        if block_d >= 1024:
            if eff_d <= 768:
                if not fuse_ln:
                    return _OCC_AR1_768_LN0[idx]
                return (_OCC_AR1_768_LN1_SA1 if store_aux else _OCC_AR1_768_LN1_SA0)[idx]
            if not fuse_ln:
                return _OCC_AR1_1024_LN0[idx]
            return (_OCC_AR1_1024_LN1_SA1 if store_aux else _OCC_AR1_1024_LN1_SA0)[idx]
        if block_d >= 512:
            if not fuse_ln:
                return _OCC_AR1_512_LN0[idx]
            return (_OCC_AR1_512_LN1_SA1 if store_aux else _OCC_AR1_512_LN1_SA0)[idx]
        return 16
    idx3 = min(idx, 8)
    if block_d >= 2048:
        if not fuse_ln:
            return _OCC_AR3_2048_LN0[idx3]
        return (_OCC_AR3_2048_LN1_SA1 if store_aux else _OCC_AR3_2048_LN1_SA0)[idx3]
    if block_d >= 1024:
        if eff_d <= 768:
            if not fuse_ln:
                return _OCC_AR3_768_LN0[idx3]
            return (_OCC_AR3_768_LN1_SA1 if store_aux else _OCC_AR3_768_LN1_SA0)[idx3]
        if not fuse_ln:
            return _OCC_AR3_1024_LN0[idx3]
        return (_OCC_AR3_1024_LN1_SA1 if store_aux else _OCC_AR3_1024_LN1_SA0)[idx3]
    if block_d >= 512:
        if not fuse_ln:
            return _OCC_AR3_512_LN0[idx3]
        return (_OCC_AR3_512_LN1_SA1 if store_aux else _OCC_AR3_512_LN1_SA0)[idx3]
    return 10


def pick_persistent_ctas(
    N: int,
    block_d: int,
    nq: int = 1,
    nb: int = 0,
    is_attnres: bool = False,
    D: int = 0,
    fuse_ln: bool = True,
    store_aux: bool = True,
) -> int:
    """Exact `1.00`-wave SM90 persistent grid (`occ_ctas * 132`) eliminating fractional wave tails."""
    if N <= 0:
        return 1
    if _FORCE_TRITON and not torch.cuda.is_available():
        return min(N, max(1, triton.cdiv(N, 8)))
    min_rows = 4 if (block_d >= 2048 or nq >= 3 or nb > 6) else 8
    occ = _exact_sm90_occ_ctas(
        block_d, nq=nq, nb=nb, is_attnres=is_attnres, D=D, fuse_ln=fuse_ln, store_aux=store_aux
    )
    target = SM90_NUM_SMS * occ
    return max(1, min(triton.cdiv(N, min_rows), target))


def pick_smear_rows_per_cta(N: int, block_d: int, is_bwd: bool = False) -> int:
    """Contiguous rows/CTA for dual-halo SmearGate (`<= 1.6%` halo read overhead at N >= 32K)."""
    if N <= 4:
        return max(1, N)
    if _FORCE_TRITON and not torch.cuda.is_available():
        return min(N, 8)
    if is_bwd:
        ctas_per_sm = 2 if block_d >= 2048 else (4 if block_d >= 1024 else 8)
    else:
        ctas_per_sm = 4 if block_d >= 2048 else (8 if block_d >= 1024 else 16)
    target_ctas = SM90_NUM_SMS * ctas_per_sm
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
# SM90 Triton Kernels (`Part B v2`: batched multi-vector reductions + upfront MLP)
# ==============================================================================
if _HAS_TRITON:
    @triton.jit
    def _sum2(v0, v1):
        return tl.split(tl.sum(tl.join(v0, v1), axis=0))

    @triton.jit
    def _sum4_split(v0, v1, v2, v3):
        p01 = tl.join(v0, v1)
        p23 = tl.join(v2, v3)
        s01, s23 = tl.split(tl.sum(tl.join(p01, p23), axis=0))
        a0, a1 = tl.split(s01)
        a2, a3 = tl.split(s23)
        return a0, a1, a2, a3

    @triton.jit
    def _sum8_split(v0, v1, v2, v3, v4, v5, v6, v7):
        q0 = tl.join(tl.join(v0, v1), tl.join(v2, v3))
        q1 = tl.join(tl.join(v4, v5), tl.join(v6, v7))
        h0, h1 = tl.split(tl.sum(tl.join(q0, q1), axis=0))
        p01, p23 = tl.split(h0)
        p45, p67 = tl.split(h1)
        a0, a1 = tl.split(p01)
        a2, a3 = tl.split(p23)
        a4, a5 = tl.split(p45)
        a6, a7 = tl.split(p67)
        return a0, a1, a2, a3, a4, a5, a6, a7

    @triton.jit
    def _sum16_split(
        v0, v1, v2, v3, v4, v5, v6, v7,
        v8, v9, v10, v11, v12, v13, v14, v15,
    ):
        q0 = tl.join(tl.join(v0, v1), tl.join(v2, v3))
        q1 = tl.join(tl.join(v4, v5), tl.join(v6, v7))
        q2 = tl.join(tl.join(v8, v9), tl.join(v10, v11))
        q3 = tl.join(tl.join(v12, v13), tl.join(v14, v15))
        o0, o1 = tl.split(tl.sum(tl.join(tl.join(q0, q1), tl.join(q2, q3)), axis=0))
        h0, h1 = tl.split(o0)
        h2, h3 = tl.split(o1)
        p01, p23 = tl.split(h0)
        p45, p67 = tl.split(h1)
        p89, p1011 = tl.split(h2)
        p1213, p1415 = tl.split(h3)
        a0, a1 = tl.split(p01)
        a2, a3 = tl.split(p23)
        a4, a5 = tl.split(p45)
        a6, a7 = tl.split(p67)
        a8, a9 = tl.split(p89)
        a10, a11 = tl.split(p1011)
        a12, a13 = tl.split(p1213)
        a14, a15 = tl.split(p1415)
        return a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, RSTD_ptr,
        N, num_ctas, D: tl.constexpr, eps,
        HAS_WEIGHT: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        inv_d = 1.0 / D
        if D == BLOCK_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
            if HAS_WEIGHT:
                w = tl.load(W_ptr + offs_d).to(tl.float32)
        elif (D % 8) == 0:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
            mask_d = offs_d < D
            if HAS_WEIGHT:
                w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            if HAS_WEIGHT:
                w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            off = row_i64 * D + offs_d
            if D == BLOCK_D:
                x = tl.load(X_ptr + off).to(tl.float32)
            else:
                x = tl.load(X_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            if STORE_AUX:
                tl.store(RSTD_ptr + row_i64, rstd)
            y = (x * rstd) * w if HAS_WEIGHT else (x * rstd)
            if D == BLOCK_D:
                tl.store(Y_ptr + off, y)
            else:
                tl.store(Y_ptr + off, y, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _rms_norm_3way_fwd_kernel(
        X_ptr, WQ_ptr, WK_ptr, WV_ptr,
        Y0_ptr, Y1_ptr, Y2_ptr, RSTD_ptr,
        N, num_ctas, D: tl.constexpr, eps,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-read 3-way Q/K/V RMSNorm (`NB == 0` full-attention layer 0, hoisted `WQ/WK/WV`)."""
        pid = tl.program_id(0)
        inv_d = 1.0 / D
        if D == BLOCK_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
            wq = tl.load(WQ_ptr + offs_d).to(tl.float32)
            wk = tl.load(WK_ptr + offs_d).to(tl.float32)
            wv = tl.load(WV_ptr + offs_d).to(tl.float32)
        elif (D % 8) == 0:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
            mask_d = offs_d < D
            wq = tl.load(WQ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            wk = tl.load(WK_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            wv = tl.load(WV_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            wq = tl.load(WQ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            wk = tl.load(WK_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            wv = tl.load(WV_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            off = row_i64 * D + offs_d
            if D == BLOCK_D:
                x = tl.load(X_ptr + off).to(tl.float32)
            else:
                x = tl.load(X_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            if STORE_AUX:
                tl.store(RSTD_ptr + row_i64, rstd)
            xh = x * rstd
            if D == BLOCK_D:
                tl.store(Y0_ptr + off, xh * wq)
                tl.store(Y1_ptr + off, xh * wk)
                tl.store(Y2_ptr + off, xh * wv)
            else:
                tl.store(Y0_ptr + off, xh * wq, mask=mask_d)
                tl.store(Y1_ptr + off, xh * wk, mask=mask_d)
                tl.store(Y2_ptr + off, xh * wv, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _ar1_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        N, num_ctas, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        HOIST_Q: tl.constexpr,
        HOIST_W: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-query BlockAttnRes + optional RMSNorm (`MLP = NB + 1`, hoisted `Q`/`W`, batched dot reduction)."""
        pid = tl.program_id(0)
        inv_d = 1.0 / D
        z_f = tl.zeros([BLOCK_D], dtype=tl.float32)
        if D == BLOCK_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
            if HOIST_Q:
                q_h = tl.load(Q_ptr + offs_d).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                ln_w_h = tl.load(W_ptr + offs_d).to(tl.float32)
        elif (D % 8) == 0:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
            mask_d = offs_d < D
            if HOIST_Q:
                q_h = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                ln_w_h = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            if HOIST_Q:
                q_h = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                ln_w_h = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            off = row_i64 * D + offs_d
            if D == BLOCK_D:
                p_raw = tl.load(P_ptr + off).to(tl.float32)
                if NB > 0: b0_r = tl.load(B0_ptr + off)
                if NB > 1: b1_r = tl.load(B1_ptr + off)
                if NB > 2: b2_r = tl.load(B2_ptr + off)
                if NB > 3: b3_r = tl.load(B3_ptr + off)
                if NB > 4: b4_r = tl.load(B4_ptr + off)
                if NB > 5: b5_r = tl.load(B5_ptr + off)
                if NB > 6: b6_r = tl.load(B6_ptr + off)
                if NB > 7: b7_r = tl.load(B7_ptr + off)
                if NB > 8: b8_r = tl.load(B8_ptr + off)
                if NB > 9: b9_r = tl.load(B9_ptr + off)
                if NB > 10: b10_r = tl.load(B10_ptr + off)
                if NB > 11: b11_r = tl.load(B11_ptr + off)
                if NB > 12: b12_r = tl.load(B12_ptr + off)
                if NB > 13: b13_r = tl.load(B13_ptr + off)
                if NB > 14: b14_r = tl.load(B14_ptr + off)
                if NB > 15: b15_r = tl.load(B15_ptr + off)
                q = q_h if HOIST_Q else (tl.load(Q_ptr + offs_d, cache_modifier=".ca").to(tl.float32) * scale)
            else:
                p_raw = tl.load(P_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 0: b0_r = tl.load(B0_ptr + off, mask=mask_d, other=0.0)
                if NB > 1: b1_r = tl.load(B1_ptr + off, mask=mask_d, other=0.0)
                if NB > 2: b2_r = tl.load(B2_ptr + off, mask=mask_d, other=0.0)
                if NB > 3: b3_r = tl.load(B3_ptr + off, mask=mask_d, other=0.0)
                if NB > 4: b4_r = tl.load(B4_ptr + off, mask=mask_d, other=0.0)
                if NB > 5: b5_r = tl.load(B5_ptr + off, mask=mask_d, other=0.0)
                if NB > 6: b6_r = tl.load(B6_ptr + off, mask=mask_d, other=0.0)
                if NB > 7: b7_r = tl.load(B7_ptr + off, mask=mask_d, other=0.0)
                if NB > 8: b8_r = tl.load(B8_ptr + off, mask=mask_d, other=0.0)
                if NB > 9: b9_r = tl.load(B9_ptr + off, mask=mask_d, other=0.0)
                if NB > 10: b10_r = tl.load(B10_ptr + off, mask=mask_d, other=0.0)
                if NB > 11: b11_r = tl.load(B11_ptr + off, mask=mask_d, other=0.0)
                if NB > 12: b12_r = tl.load(B12_ptr + off, mask=mask_d, other=0.0)
                if NB > 13: b13_r = tl.load(B13_ptr + off, mask=mask_d, other=0.0)
                if NB > 14: b14_r = tl.load(B14_ptr + off, mask=mask_d, other=0.0)
                if NB > 15: b15_r = tl.load(B15_ptr + off, mask=mask_d, other=0.0)
                q = q_h if HOIST_Q else (tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32) * scale)

            rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
            if STORE_AUX:
                tl.store(RSTD_P_ptr + row_i64, rstd_p)
            vp = p_raw * rstd_p

            if NB == 0:
                lp = tl.sum(vp * q, axis=0)
            elif NB == 1:
                lp, l0 = _sum2(vp * q, b0_r.to(tl.float32) * q)
            elif NB <= 3:
                t0 = b0_r.to(tl.float32) * q
                t1 = (b1_r.to(tl.float32) * q) if NB > 1 else z_f
                t2 = (b2_r.to(tl.float32) * q) if NB > 2 else z_f
                lp, l0, l1, l2 = _sum4_split(vp * q, t0, t1, t2)
            elif NB <= 7:
                t0 = b0_r.to(tl.float32) * q
                t1 = b1_r.to(tl.float32) * q
                t2 = b2_r.to(tl.float32) * q
                t3 = b3_r.to(tl.float32) * q
                t4 = (b4_r.to(tl.float32) * q) if NB > 4 else z_f
                t5 = (b5_r.to(tl.float32) * q) if NB > 5 else z_f
                t6 = (b6_r.to(tl.float32) * q) if NB > 6 else z_f
                lp, l0, l1, l2, l3, l4, l5, l6 = _sum8_split(vp * q, t0, t1, t2, t3, t4, t5, t6)
            else:
                t0 = b0_r.to(tl.float32) * q
                t1 = b1_r.to(tl.float32) * q
                t2 = b2_r.to(tl.float32) * q
                t3 = b3_r.to(tl.float32) * q
                t4 = b4_r.to(tl.float32) * q
                t5 = b5_r.to(tl.float32) * q
                t6 = b6_r.to(tl.float32) * q
                t7 = b7_r.to(tl.float32) * q
                t8 = (b8_r.to(tl.float32) * q) if NB > 8 else z_f
                t9 = (b9_r.to(tl.float32) * q) if NB > 9 else z_f
                t10 = (b10_r.to(tl.float32) * q) if NB > 10 else z_f
                t11 = (b11_r.to(tl.float32) * q) if NB > 11 else z_f
                t12 = (b12_r.to(tl.float32) * q) if NB > 12 else z_f
                t13 = (b13_r.to(tl.float32) * q) if NB > 13 else z_f
                t14 = (b14_r.to(tl.float32) * q) if NB > 14 else z_f
                lp, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14 = _sum16_split(
                    vp * q, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14
                )
                if NB > 15:
                    l15 = tl.sum(b15_r.to(tl.float32) * q, axis=0)

            m_max = lp
            if NB > 0: m_max = tl.maximum(m_max, l0)
            if NB > 1: m_max = tl.maximum(m_max, l1)
            if NB > 2: m_max = tl.maximum(m_max, l2)
            if NB > 3: m_max = tl.maximum(m_max, l3)
            if NB > 4: m_max = tl.maximum(m_max, l4)
            if NB > 5: m_max = tl.maximum(m_max, l5)
            if NB > 6: m_max = tl.maximum(m_max, l6)
            if NB > 7: m_max = tl.maximum(m_max, l7)
            if NB > 8: m_max = tl.maximum(m_max, l8)
            if NB > 9: m_max = tl.maximum(m_max, l9)
            if NB > 10: m_max = tl.maximum(m_max, l10)
            if NB > 11: m_max = tl.maximum(m_max, l11)
            if NB > 12: m_max = tl.maximum(m_max, l12)
            if NB > 13: m_max = tl.maximum(m_max, l13)
            if NB > 14: m_max = tl.maximum(m_max, l14)
            if NB > 15: m_max = tl.maximum(m_max, l15)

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
            prob_base = PROBS_ptr + row_i64 * (NB + 1)
            if STORE_AUX:
                tl.store(prob_base + NB, pp)
            out = pp * vp
            if NB > 0:
                pr0 = e0 * inv_den
                if STORE_AUX: tl.store(prob_base + 0, pr0)
                out += pr0 * b0_r.to(tl.float32)
            if NB > 1:
                pr1 = e1 * inv_den
                if STORE_AUX: tl.store(prob_base + 1, pr1)
                out += pr1 * b1_r.to(tl.float32)
            if NB > 2:
                pr2 = e2 * inv_den
                if STORE_AUX: tl.store(prob_base + 2, pr2)
                out += pr2 * b2_r.to(tl.float32)
            if NB > 3:
                pr3 = e3 * inv_den
                if STORE_AUX: tl.store(prob_base + 3, pr3)
                out += pr3 * b3_r.to(tl.float32)
            if NB > 4:
                pr4 = e4 * inv_den
                if STORE_AUX: tl.store(prob_base + 4, pr4)
                out += pr4 * b4_r.to(tl.float32)
            if NB > 5:
                pr5 = e5 * inv_den
                if STORE_AUX: tl.store(prob_base + 5, pr5)
                out += pr5 * b5_r.to(tl.float32)
            if NB > 6:
                pr6 = e6 * inv_den
                if STORE_AUX: tl.store(prob_base + 6, pr6)
                out += pr6 * b6_r.to(tl.float32)
            if NB > 7:
                pr7 = e7 * inv_den
                if STORE_AUX: tl.store(prob_base + 7, pr7)
                out += pr7 * b7_r.to(tl.float32)
            if NB > 8:
                pr8 = e8 * inv_den
                if STORE_AUX: tl.store(prob_base + 8, pr8)
                out += pr8 * b8_r.to(tl.float32)
            if NB > 9:
                pr9 = e9 * inv_den
                if STORE_AUX: tl.store(prob_base + 9, pr9)
                out += pr9 * b9_r.to(tl.float32)
            if NB > 10:
                pr10 = e10 * inv_den
                if STORE_AUX: tl.store(prob_base + 10, pr10)
                out += pr10 * b10_r.to(tl.float32)
            if NB > 11:
                pr11 = e11 * inv_den
                if STORE_AUX: tl.store(prob_base + 11, pr11)
                out += pr11 * b11_r.to(tl.float32)
            if NB > 12:
                pr12 = e12 * inv_den
                if STORE_AUX: tl.store(prob_base + 12, pr12)
                out += pr12 * b12_r.to(tl.float32)
            if NB > 13:
                pr13 = e13 * inv_den
                if STORE_AUX: tl.store(prob_base + 13, pr13)
                out += pr13 * b13_r.to(tl.float32)
            if NB > 14:
                pr14 = e14 * inv_den
                if STORE_AUX: tl.store(prob_base + 14, pr14)
                out += pr14 * b14_r.to(tl.float32)
            if NB > 15:
                pr15 = e15 * inv_den
                if STORE_AUX: tl.store(prob_base + 15, pr15)
                out += pr15 * b15_r.to(tl.float32)

            if FUSE_LN:
                rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_M_ptr + row_i64, rstd_m)
                if HOIST_W:
                    ln_w = ln_w_h
                elif D == BLOCK_D:
                    ln_w = tl.load(W_ptr + offs_d, cache_modifier=".ca").to(tl.float32)
                else:
                    ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32)
                y = (out * rstd_m) * ln_w
            else:
                y = out
            if D == BLOCK_D:
                tl.store(Y_ptr + off, y)
            else:
                tl.store(Y_ptr + off, y, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _ar3_fwd_kernel(
        P_ptr, Q_ptr, WQ_ptr, WK_ptr, WV_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y0_ptr, Y1_ptr, Y2_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_probq, stride_probn, stride_rmq, stride_rmn,
        N, num_ctas, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        HOIST_Q: tl.constexpr,
        HOIST_W: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-CTA 3-query (`nq == 3`) BlockAttnRes + Q/K/V RMSNorm (`MLP = NB + 1`, hoisted `Q`/`W`, `_sum16_split`)."""
        pid = tl.program_id(0)
        inv_d = 1.0 / D
        z_f = tl.zeros([BLOCK_D], dtype=tl.float32)
        if D == BLOCK_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
            if HOIST_Q:
                q0_h = tl.load(Q_ptr + 0 * D + offs_d).to(tl.float32) * scale
                q1_h = tl.load(Q_ptr + 1 * D + offs_d).to(tl.float32) * scale
                q2_h = tl.load(Q_ptr + 2 * D + offs_d).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                wq_h = tl.load(WQ_ptr + offs_d).to(tl.float32)
                wk_h = tl.load(WK_ptr + offs_d).to(tl.float32)
                wv_h = tl.load(WV_ptr + offs_d).to(tl.float32)
        elif (D % 8) == 0:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
            mask_d = offs_d < D
            if HOIST_Q:
                q0_h = tl.load(Q_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
                q1_h = tl.load(Q_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
                q2_h = tl.load(Q_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                wq_h = tl.load(WQ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                wk_h = tl.load(WK_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                wv_h = tl.load(WV_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            if HOIST_Q:
                q0_h = tl.load(Q_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
                q1_h = tl.load(Q_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
                q2_h = tl.load(Q_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                wq_h = tl.load(WQ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                wk_h = tl.load(WK_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                wv_h = tl.load(WV_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        s_pq = tl.cast(stride_probq, tl.int64)
        s_pn = tl.cast(stride_probn, tl.int64)
        s_rq = tl.cast(stride_rmq, tl.int64)
        s_rn = tl.cast(stride_rmn, tl.int64)

        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            off = row_i64 * D + offs_d
            if D == BLOCK_D:
                p_raw = tl.load(P_ptr + off).to(tl.float32)
                if NB > 0: b0_r = tl.load(B0_ptr + off)
                if NB > 1: b1_r = tl.load(B1_ptr + off)
                if NB > 2: b2_r = tl.load(B2_ptr + off)
                if NB > 3: b3_r = tl.load(B3_ptr + off)
                if NB > 4: b4_r = tl.load(B4_ptr + off)
                if NB > 5: b5_r = tl.load(B5_ptr + off)
                if NB > 6: b6_r = tl.load(B6_ptr + off)
                if NB > 7: b7_r = tl.load(B7_ptr + off)
                if NB > 8: b8_r = tl.load(B8_ptr + off)
                if HOIST_Q:
                    q0, q1, q2 = q0_h, q1_h, q2_h
                else:
                    q0 = tl.load(Q_ptr + 0 * D + offs_d, cache_modifier=".ca").to(tl.float32) * scale
                    q1 = tl.load(Q_ptr + 1 * D + offs_d, cache_modifier=".ca").to(tl.float32) * scale
                    q2 = tl.load(Q_ptr + 2 * D + offs_d, cache_modifier=".ca").to(tl.float32) * scale
            else:
                p_raw = tl.load(P_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 0: b0_r = tl.load(B0_ptr + off, mask=mask_d, other=0.0)
                if NB > 1: b1_r = tl.load(B1_ptr + off, mask=mask_d, other=0.0)
                if NB > 2: b2_r = tl.load(B2_ptr + off, mask=mask_d, other=0.0)
                if NB > 3: b3_r = tl.load(B3_ptr + off, mask=mask_d, other=0.0)
                if NB > 4: b4_r = tl.load(B4_ptr + off, mask=mask_d, other=0.0)
                if NB > 5: b5_r = tl.load(B5_ptr + off, mask=mask_d, other=0.0)
                if NB > 6: b6_r = tl.load(B6_ptr + off, mask=mask_d, other=0.0)
                if NB > 7: b7_r = tl.load(B7_ptr + off, mask=mask_d, other=0.0)
                if NB > 8: b8_r = tl.load(B8_ptr + off, mask=mask_d, other=0.0)
                if HOIST_Q:
                    q0, q1, q2 = q0_h, q1_h, q2_h
                else:
                    q0 = tl.load(Q_ptr + 0 * D + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32) * scale
                    q1 = tl.load(Q_ptr + 1 * D + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32) * scale
                    q2 = tl.load(Q_ptr + 2 * D + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32) * scale

            rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
            if STORE_AUX:
                tl.store(RSTD_P_ptr + row_i64, rstd_p)
            vp = p_raw * rstd_p

            if NB == 0:
                lp_0, lp_1, lp_2, _ = _sum4_split(vp * q0, vp * q1, vp * q2, z_f)
            elif NB == 1:
                b0f = b0_r.to(tl.float32)
                lp_0, lp_1, lp_2, l0_0, l0_1, l0_2, _, _ = _sum8_split(
                    vp * q0, vp * q1, vp * q2,
                    b0f * q0, b0f * q1, b0f * q2,
                    z_f, z_f,
                )
            else:
                b0f = b0_r.to(tl.float32)
                b1f = b1_r.to(tl.float32) if NB > 1 else z_f
                b2f = b2_r.to(tl.float32) if NB > 2 else z_f
                b3f = b3_r.to(tl.float32) if NB > 3 else z_f
                (
                    lp_0, lp_1, lp_2,
                    l0_0, l0_1, l0_2,
                    l1_0, l1_1, l1_2,
                    l2_0, l2_1, l2_2,
                    l3_0, l3_1, l3_2,
                    _,
                ) = _sum16_split(
                    vp * q0, vp * q1, vp * q2,
                    b0f * q0, b0f * q1, b0f * q2,
                    b1f * q0, b1f * q1, b1f * q2,
                    b2f * q0, b2f * q1, b2f * q2,
                    b3f * q0, b3f * q1, b3f * q2,
                    z_f,
                )

            if NB == 5:
                b4f = b4_r.to(tl.float32)
                l4_0, l4_1, l4_2, _ = _sum4_split(b4f * q0, b4f * q1, b4f * q2, z_f)
            elif NB == 6:
                b4f = b4_r.to(tl.float32)
                b5f = b5_r.to(tl.float32)
                l4_0, l4_1, l4_2, l5_0, l5_1, l5_2, _, _ = _sum8_split(
                    b4f * q0, b4f * q1, b4f * q2,
                    b5f * q0, b5f * q1, b5f * q2,
                    z_f, z_f,
                )
            elif NB > 6:
                b4f = b4_r.to(tl.float32)
                b5f = b5_r.to(tl.float32)
                b6f = b6_r.to(tl.float32)
                b7f = b7_r.to(tl.float32) if NB > 7 else z_f
                b8f = b8_r.to(tl.float32) if NB > 8 else z_f
                (
                    l4_0, l4_1, l4_2,
                    l5_0, l5_1, l5_2,
                    l6_0, l6_1, l6_2,
                    l7_0, l7_1, l7_2,
                    l8_0, l8_1, l8_2,
                    _,
                ) = _sum16_split(
                    b4f * q0, b4f * q1, b4f * q2,
                    b5f * q0, b5f * q1, b5f * q2,
                    b6f * q0, b6f * q1, b6f * q2,
                    b7f * q0, b7f * q1, b7f * q2,
                    b8f * q0, b8f * q1, b8f * q2,
                    z_f,
                )

            if NB > 9:
                if D == BLOCK_D:
                    b9_r = tl.load(B9_ptr + off)
                    if NB > 10: b10_r = tl.load(B10_ptr + off)
                    if NB > 11: b11_r = tl.load(B11_ptr + off)
                    b12f = tl.load(B12_ptr + off).to(tl.float32) if NB > 12 else z_f
                    b13f = tl.load(B13_ptr + off).to(tl.float32) if NB > 13 else z_f
                else:
                    b9_r = tl.load(B9_ptr + off, mask=mask_d, other=0.0)
                    if NB > 10: b10_r = tl.load(B10_ptr + off, mask=mask_d, other=0.0)
                    if NB > 11: b11_r = tl.load(B11_ptr + off, mask=mask_d, other=0.0)
                    b12f = tl.load(B12_ptr + off, mask=mask_d, other=0.0).to(tl.float32) if NB > 12 else z_f
                    b13f = tl.load(B13_ptr + off, mask=mask_d, other=0.0).to(tl.float32) if NB > 13 else z_f
                b9f = b9_r.to(tl.float32)
                b10f = b10_r.to(tl.float32) if NB > 10 else z_f
                b11f = b11_r.to(tl.float32) if NB > 11 else z_f
                (
                    l9_0, l9_1, l9_2,
                    l10_0, l10_1, l10_2,
                    l11_0, l11_1, l11_2,
                    l12_0, l12_1, l12_2,
                    l13_0, l13_1, l13_2,
                    _,
                ) = _sum16_split(
                    b9f * q0, b9f * q1, b9f * q2,
                    b10f * q0, b10f * q1, b10f * q2,
                    b11f * q0, b11f * q1, b11f * q2,
                    b12f * q0, b12f * q1, b12f * q2,
                    b13f * q0, b13f * q1, b13f * q2,
                    z_f,
                )

            if NB > 14:
                if D == BLOCK_D:
                    b14f = tl.load(B14_ptr + off).to(tl.float32)
                    b15f = tl.load(B15_ptr + off).to(tl.float32) if NB > 15 else z_f
                else:
                    b14f = tl.load(B14_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
                    b15f = tl.load(B15_ptr + off, mask=mask_d, other=0.0).to(tl.float32) if NB > 15 else z_f
                l14_0, l14_1, l14_2, l15_0, l15_1, l15_2, _, _ = _sum8_split(
                    b14f * q0, b14f * q1, b14f * q2,
                    b15f * q0, b15f * q1, b15f * q2,
                    z_f, z_f,
                )

            m0, m1, m2 = lp_0, lp_1, lp_2
            if NB > 0: m0 = tl.maximum(m0, l0_0); m1 = tl.maximum(m1, l0_1); m2 = tl.maximum(m2, l0_2)
            if NB > 1: m0 = tl.maximum(m0, l1_0); m1 = tl.maximum(m1, l1_1); m2 = tl.maximum(m2, l1_2)
            if NB > 2: m0 = tl.maximum(m0, l2_0); m1 = tl.maximum(m1, l2_1); m2 = tl.maximum(m2, l2_2)
            if NB > 3: m0 = tl.maximum(m0, l3_0); m1 = tl.maximum(m1, l3_1); m2 = tl.maximum(m2, l3_2)
            if NB > 4: m0 = tl.maximum(m0, l4_0); m1 = tl.maximum(m1, l4_1); m2 = tl.maximum(m2, l4_2)
            if NB > 5: m0 = tl.maximum(m0, l5_0); m1 = tl.maximum(m1, l5_1); m2 = tl.maximum(m2, l5_2)
            if NB > 6: m0 = tl.maximum(m0, l6_0); m1 = tl.maximum(m1, l6_1); m2 = tl.maximum(m2, l6_2)
            if NB > 7: m0 = tl.maximum(m0, l7_0); m1 = tl.maximum(m1, l7_1); m2 = tl.maximum(m2, l7_2)
            if NB > 8: m0 = tl.maximum(m0, l8_0); m1 = tl.maximum(m1, l8_1); m2 = tl.maximum(m2, l8_2)
            if NB > 9: m0 = tl.maximum(m0, l9_0); m1 = tl.maximum(m1, l9_1); m2 = tl.maximum(m2, l9_2)
            if NB > 10: m0 = tl.maximum(m0, l10_0); m1 = tl.maximum(m1, l10_1); m2 = tl.maximum(m2, l10_2)
            if NB > 11: m0 = tl.maximum(m0, l11_0); m1 = tl.maximum(m1, l11_1); m2 = tl.maximum(m2, l11_2)
            if NB > 12: m0 = tl.maximum(m0, l12_0); m1 = tl.maximum(m1, l12_1); m2 = tl.maximum(m2, l12_2)
            if NB > 13: m0 = tl.maximum(m0, l13_0); m1 = tl.maximum(m1, l13_1); m2 = tl.maximum(m2, l13_2)
            if NB > 14: m0 = tl.maximum(m0, l14_0); m1 = tl.maximum(m1, l14_1); m2 = tl.maximum(m2, l14_2)
            if NB > 15: m0 = tl.maximum(m0, l15_0); m1 = tl.maximum(m1, l15_1); m2 = tl.maximum(m2, l15_2)

            ep_0 = tl.exp(lp_0 - m0); ep_1 = tl.exp(lp_1 - m1); ep_2 = tl.exp(lp_2 - m2)
            den0, den1, den2 = ep_0, ep_1, ep_2
            if NB > 0: e0_0 = tl.exp(l0_0 - m0); e0_1 = tl.exp(l0_1 - m1); e0_2 = tl.exp(l0_2 - m2); den0 += e0_0; den1 += e0_1; den2 += e0_2
            if NB > 1: e1_0 = tl.exp(l1_0 - m0); e1_1 = tl.exp(l1_1 - m1); e1_2 = tl.exp(l1_2 - m2); den0 += e1_0; den1 += e1_1; den2 += e1_2
            if NB > 2: e2_0 = tl.exp(l2_0 - m0); e2_1 = tl.exp(l2_1 - m1); e2_2 = tl.exp(l2_2 - m2); den0 += e2_0; den1 += e2_1; den2 += e2_2
            if NB > 3: e3_0 = tl.exp(l3_0 - m0); e3_1 = tl.exp(l3_1 - m1); e3_2 = tl.exp(l3_2 - m2); den0 += e3_0; den1 += e3_1; den2 += e3_2
            if NB > 4: e4_0 = tl.exp(l4_0 - m0); e4_1 = tl.exp(l4_1 - m1); e4_2 = tl.exp(l4_2 - m2); den0 += e4_0; den1 += e4_1; den2 += e4_2
            if NB > 5: e5_0 = tl.exp(l5_0 - m0); e5_1 = tl.exp(l5_1 - m1); e5_2 = tl.exp(l5_2 - m2); den0 += e5_0; den1 += e5_1; den2 += e5_2
            if NB > 6: e6_0 = tl.exp(l6_0 - m0); e6_1 = tl.exp(l6_1 - m1); e6_2 = tl.exp(l6_2 - m2); den0 += e6_0; den1 += e6_1; den2 += e6_2
            if NB > 7: e7_0 = tl.exp(l7_0 - m0); e7_1 = tl.exp(l7_1 - m1); e7_2 = tl.exp(l7_2 - m2); den0 += e7_0; den1 += e7_1; den2 += e7_2
            if NB > 8: e8_0 = tl.exp(l8_0 - m0); e8_1 = tl.exp(l8_1 - m1); e8_2 = tl.exp(l8_2 - m2); den0 += e8_0; den1 += e8_1; den2 += e8_2
            if NB > 9: e9_0 = tl.exp(l9_0 - m0); e9_1 = tl.exp(l9_1 - m1); e9_2 = tl.exp(l9_2 - m2); den0 += e9_0; den1 += e9_1; den2 += e9_2
            if NB > 10: e10_0 = tl.exp(l10_0 - m0); e10_1 = tl.exp(l10_1 - m1); e10_2 = tl.exp(l10_2 - m2); den0 += e10_0; den1 += e10_1; den2 += e10_2
            if NB > 11: e11_0 = tl.exp(l11_0 - m0); e11_1 = tl.exp(l11_1 - m1); e11_2 = tl.exp(l11_2 - m2); den0 += e11_0; den1 += e11_1; den2 += e11_2
            if NB > 12: e12_0 = tl.exp(l12_0 - m0); e12_1 = tl.exp(l12_1 - m1); e12_2 = tl.exp(l12_2 - m2); den0 += e12_0; den1 += e12_1; den2 += e12_2
            if NB > 13: e13_0 = tl.exp(l13_0 - m0); e13_1 = tl.exp(l13_1 - m1); e13_2 = tl.exp(l13_2 - m2); den0 += e13_0; den1 += e13_1; den2 += e13_2
            if NB > 14: e14_0 = tl.exp(l14_0 - m0); e14_1 = tl.exp(l14_1 - m1); e14_2 = tl.exp(l14_2 - m2); den0 += e14_0; den1 += e14_1; den2 += e14_2
            if NB > 15: e15_0 = tl.exp(l15_0 - m0); e15_1 = tl.exp(l15_1 - m1); e15_2 = tl.exp(l15_2 - m2); den0 += e15_0; den1 += e15_1; den2 += e15_2

            inv0, inv1, inv2 = 1.0 / den0, 1.0 / den1, 1.0 / den2
            pp0, pp1, pp2 = ep_0 * inv0, ep_1 * inv1, ep_2 * inv2
            pb0 = PROBS_ptr + row_i64 * s_pn
            pb1 = pb0 + s_pq
            pb2 = pb1 + s_pq
            if STORE_AUX:
                tl.store(pb0 + NB, pp0)
                tl.store(pb1 + NB, pp1)
                tl.store(pb2 + NB, pp2)

            out0, out1, out2 = pp0 * vp, pp1 * vp, pp2 * vp
            if NB > 0:
                pr0_0, pr0_1, pr0_2 = e0_0 * inv0, e0_1 * inv1, e0_2 * inv2
                if STORE_AUX: tl.store(pb0 + 0, pr0_0); tl.store(pb1 + 0, pr0_1); tl.store(pb2 + 0, pr0_2)
                bf = b0_r.to(tl.float32); out0 += pr0_0 * bf; out1 += pr0_1 * bf; out2 += pr0_2 * bf
            if NB > 1:
                pr1_0, pr1_1, pr1_2 = e1_0 * inv0, e1_1 * inv1, e1_2 * inv2
                if STORE_AUX: tl.store(pb0 + 1, pr1_0); tl.store(pb1 + 1, pr1_1); tl.store(pb2 + 1, pr1_2)
                bf = b1_r.to(tl.float32); out0 += pr1_0 * bf; out1 += pr1_1 * bf; out2 += pr1_2 * bf
            if NB > 2:
                pr2_0, pr2_1, pr2_2 = e2_0 * inv0, e2_1 * inv1, e2_2 * inv2
                if STORE_AUX: tl.store(pb0 + 2, pr2_0); tl.store(pb1 + 2, pr2_1); tl.store(pb2 + 2, pr2_2)
                bf = b2_r.to(tl.float32); out0 += pr2_0 * bf; out1 += pr2_1 * bf; out2 += pr2_2 * bf
            if NB > 3:
                pr3_0, pr3_1, pr3_2 = e3_0 * inv0, e3_1 * inv1, e3_2 * inv2
                if STORE_AUX: tl.store(pb0 + 3, pr3_0); tl.store(pb1 + 3, pr3_1); tl.store(pb2 + 3, pr3_2)
                bf = b3_r.to(tl.float32); out0 += pr3_0 * bf; out1 += pr3_1 * bf; out2 += pr3_2 * bf
            if NB > 4:
                pr4_0, pr4_1, pr4_2 = e4_0 * inv0, e4_1 * inv1, e4_2 * inv2
                if STORE_AUX: tl.store(pb0 + 4, pr4_0); tl.store(pb1 + 4, pr4_1); tl.store(pb2 + 4, pr4_2)
                bf = b4_r.to(tl.float32); out0 += pr4_0 * bf; out1 += pr4_1 * bf; out2 += pr4_2 * bf
            if NB > 5:
                pr5_0, pr5_1, pr5_2 = e5_0 * inv0, e5_1 * inv1, e5_2 * inv2
                if STORE_AUX: tl.store(pb0 + 5, pr5_0); tl.store(pb1 + 5, pr5_1); tl.store(pb2 + 5, pr5_2)
                bf = b5_r.to(tl.float32); out0 += pr5_0 * bf; out1 += pr5_1 * bf; out2 += pr5_2 * bf
            if NB > 6:
                pr6_0, pr6_1, pr6_2 = e6_0 * inv0, e6_1 * inv1, e6_2 * inv2
                if STORE_AUX: tl.store(pb0 + 6, pr6_0); tl.store(pb1 + 6, pr6_1); tl.store(pb2 + 6, pr6_2)
                bf = b6_r.to(tl.float32); out0 += pr6_0 * bf; out1 += pr6_1 * bf; out2 += pr6_2 * bf
            if NB > 7:
                pr7_0, pr7_1, pr7_2 = e7_0 * inv0, e7_1 * inv1, e7_2 * inv2
                if STORE_AUX: tl.store(pb0 + 7, pr7_0); tl.store(pb1 + 7, pr7_1); tl.store(pb2 + 7, pr7_2)
                bf = b7_r.to(tl.float32); out0 += pr7_0 * bf; out1 += pr7_1 * bf; out2 += pr7_2 * bf
            if NB > 8:
                pr8_0, pr8_1, pr8_2 = e8_0 * inv0, e8_1 * inv1, e8_2 * inv2
                if STORE_AUX: tl.store(pb0 + 8, pr8_0); tl.store(pb1 + 8, pr8_1); tl.store(pb2 + 8, pr8_2)
                bf = b8_r.to(tl.float32); out0 += pr8_0 * bf; out1 += pr8_1 * bf; out2 += pr8_2 * bf
            if NB > 9:
                pr9_0, pr9_1, pr9_2 = e9_0 * inv0, e9_1 * inv1, e9_2 * inv2
                if STORE_AUX: tl.store(pb0 + 9, pr9_0); tl.store(pb1 + 9, pr9_1); tl.store(pb2 + 9, pr9_2)
                bf = b9_r.to(tl.float32); out0 += pr9_0 * bf; out1 += pr9_1 * bf; out2 += pr9_2 * bf
            if NB > 10:
                pr10_0, pr10_1, pr10_2 = e10_0 * inv0, e10_1 * inv1, e10_2 * inv2
                if STORE_AUX: tl.store(pb0 + 10, pr10_0); tl.store(pb1 + 10, pr10_1); tl.store(pb2 + 10, pr10_2)
                bf = b10_r.to(tl.float32); out0 += pr10_0 * bf; out1 += pr10_1 * bf; out2 += pr10_2 * bf
            if NB > 11:
                pr11_0, pr11_1, pr11_2 = e11_0 * inv0, e11_1 * inv1, e11_2 * inv2
                if STORE_AUX: tl.store(pb0 + 11, pr11_0); tl.store(pb1 + 11, pr11_1); tl.store(pb2 + 11, pr11_2)
                bf = b11_r.to(tl.float32); out0 += pr11_0 * bf; out1 += pr11_1 * bf; out2 += pr11_2 * bf
            if NB > 12:
                pr12_0, pr12_1, pr12_2 = e12_0 * inv0, e12_1 * inv1, e12_2 * inv2
                if STORE_AUX: tl.store(pb0 + 12, pr12_0); tl.store(pb1 + 12, pr12_1); tl.store(pb2 + 12, pr12_2)
                bf = (tl.load(B12_ptr + off) if D == BLOCK_D else tl.load(B12_ptr + off, mask=mask_d, other=0.0)).to(tl.float32)
                out0 += pr12_0 * bf; out1 += pr12_1 * bf; out2 += pr12_2 * bf
            if NB > 13:
                pr13_0, pr13_1, pr13_2 = e13_0 * inv0, e13_1 * inv1, e13_2 * inv2
                if STORE_AUX: tl.store(pb0 + 13, pr13_0); tl.store(pb1 + 13, pr13_1); tl.store(pb2 + 13, pr13_2)
                bf = (tl.load(B13_ptr + off) if D == BLOCK_D else tl.load(B13_ptr + off, mask=mask_d, other=0.0)).to(tl.float32)
                out0 += pr13_0 * bf; out1 += pr13_1 * bf; out2 += pr13_2 * bf
            if NB > 14:
                pr14_0, pr14_1, pr14_2 = e14_0 * inv0, e14_1 * inv1, e14_2 * inv2
                if STORE_AUX: tl.store(pb0 + 14, pr14_0); tl.store(pb1 + 14, pr14_1); tl.store(pb2 + 14, pr14_2)
                bf = (tl.load(B14_ptr + off) if D == BLOCK_D else tl.load(B14_ptr + off, mask=mask_d, other=0.0)).to(tl.float32)
                out0 += pr14_0 * bf; out1 += pr14_1 * bf; out2 += pr14_2 * bf
            if NB > 15:
                pr15_0, pr15_1, pr15_2 = e15_0 * inv0, e15_1 * inv1, e15_2 * inv2
                if STORE_AUX: tl.store(pb0 + 15, pr15_0); tl.store(pb1 + 15, pr15_1); tl.store(pb2 + 15, pr15_2)
                bf = (tl.load(B15_ptr + off) if D == BLOCK_D else tl.load(B15_ptr + off, mask=mask_d, other=0.0)).to(tl.float32)
                out0 += pr15_0 * bf; out1 += pr15_1 * bf; out2 += pr15_2 * bf

            if FUSE_LN:
                ss0, ss1, ss2, _ = _sum4_split(out0 * out0, out1 * out1, out2 * out2, z_f)
                rm0 = tl.rsqrt(ss0 * inv_d + eps)
                rm1 = tl.rsqrt(ss1 * inv_d + eps)
                rm2 = tl.rsqrt(ss2 * inv_d + eps)
                if STORE_AUX:
                    rm_base = RSTD_M_ptr + row_i64 * s_rn
                    tl.store(rm_base, rm0)
                    tl.store(rm_base + s_rq, rm1)
                    tl.store(rm_base + 2 * s_rq, rm2)
                if HOIST_W:
                    wq, wk, wv = wq_h, wk_h, wv_h
                elif D == BLOCK_D:
                    wq = tl.load(WQ_ptr + offs_d, cache_modifier=".ca").to(tl.float32)
                    wk = tl.load(WK_ptr + offs_d, cache_modifier=".ca").to(tl.float32)
                    wv = tl.load(WV_ptr + offs_d, cache_modifier=".ca").to(tl.float32)
                else:
                    wq = tl.load(WQ_ptr + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32)
                    wk = tl.load(WK_ptr + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32)
                    wv = tl.load(WV_ptr + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32)
                y0 = (out0 * rm0) * wq
                y1 = (out1 * rm1) * wk
                y2 = (out2 * rm2) * wv
            else:
                y0, y1, y2 = out0, out1, out2

            if D == BLOCK_D:
                tl.store(Y0_ptr + off, y0)
                tl.store(Y1_ptr + off, y1)
                tl.store(Y2_ptr + off, y2)
            else:
                tl.store(Y0_ptr + off, y0, mask=mask_d)
                tl.store(Y1_ptr + off, y1, mask=mask_d)
                tl.store(Y2_ptr + off, y2, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _ar_nq_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_yq, stride_probq, stride_probn, stride_rmq, stride_rmn,
        N, num_ctas, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        HOIST_Q: tl.constexpr,
        HOIST_W: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Persistent multi-query (`nq >= 3`) BlockAttnRes forward (`MLP = NB + 1`, hoisted `Q`/`W`, batched dot reduction)."""
        pid_r = tl.program_id(0)
        pid_q = tl.cast(tl.program_id(1), tl.int64)
        inv_d = 1.0 / D
        z_f = tl.zeros([BLOCK_D], dtype=tl.float32)
        if D == BLOCK_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
            if HOIST_Q:
                q_h = tl.load(Q_ptr + pid_q * D + offs_d).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                ln_w_h = tl.load(W_ptr + pid_q * D + offs_d).to(tl.float32)
        elif (D % 8) == 0:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
            mask_d = offs_d < D
            if HOIST_Q:
                q_h = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                ln_w_h = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            if HOIST_Q:
                q_h = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            if FUSE_LN and HOIST_W:
                ln_w_h = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        s_yq = tl.cast(stride_yq, tl.int64)
        s_pq = tl.cast(stride_probq, tl.int64)
        s_pn = tl.cast(stride_probn, tl.int64)
        s_rq = tl.cast(stride_rmq, tl.int64)
        s_rn = tl.cast(stride_rmn, tl.int64)

        row = pid_r
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            off = row_i64 * D + offs_d
            if D == BLOCK_D:
                p_raw = tl.load(P_ptr + off).to(tl.float32)
                if NB > 0: b0_r = tl.load(B0_ptr + off)
                if NB > 1: b1_r = tl.load(B1_ptr + off)
                if NB > 2: b2_r = tl.load(B2_ptr + off)
                if NB > 3: b3_r = tl.load(B3_ptr + off)
                if NB > 4: b4_r = tl.load(B4_ptr + off)
                if NB > 5: b5_r = tl.load(B5_ptr + off)
                if NB > 6: b6_r = tl.load(B6_ptr + off)
                if NB > 7: b7_r = tl.load(B7_ptr + off)
                if NB > 8: b8_r = tl.load(B8_ptr + off)
                if NB > 9: b9_r = tl.load(B9_ptr + off)
                if NB > 10: b10_r = tl.load(B10_ptr + off)
                if NB > 11: b11_r = tl.load(B11_ptr + off)
                if NB > 12: b12_r = tl.load(B12_ptr + off)
                if NB > 13: b13_r = tl.load(B13_ptr + off)
                if NB > 14: b14_r = tl.load(B14_ptr + off)
                if NB > 15: b15_r = tl.load(B15_ptr + off)
                q = q_h if HOIST_Q else (tl.load(Q_ptr + pid_q * D + offs_d, cache_modifier=".ca").to(tl.float32) * scale)
            else:
                p_raw = tl.load(P_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 0: b0_r = tl.load(B0_ptr + off, mask=mask_d, other=0.0)
                if NB > 1: b1_r = tl.load(B1_ptr + off, mask=mask_d, other=0.0)
                if NB > 2: b2_r = tl.load(B2_ptr + off, mask=mask_d, other=0.0)
                if NB > 3: b3_r = tl.load(B3_ptr + off, mask=mask_d, other=0.0)
                if NB > 4: b4_r = tl.load(B4_ptr + off, mask=mask_d, other=0.0)
                if NB > 5: b5_r = tl.load(B5_ptr + off, mask=mask_d, other=0.0)
                if NB > 6: b6_r = tl.load(B6_ptr + off, mask=mask_d, other=0.0)
                if NB > 7: b7_r = tl.load(B7_ptr + off, mask=mask_d, other=0.0)
                if NB > 8: b8_r = tl.load(B8_ptr + off, mask=mask_d, other=0.0)
                if NB > 9: b9_r = tl.load(B9_ptr + off, mask=mask_d, other=0.0)
                if NB > 10: b10_r = tl.load(B10_ptr + off, mask=mask_d, other=0.0)
                if NB > 11: b11_r = tl.load(B11_ptr + off, mask=mask_d, other=0.0)
                if NB > 12: b12_r = tl.load(B12_ptr + off, mask=mask_d, other=0.0)
                if NB > 13: b13_r = tl.load(B13_ptr + off, mask=mask_d, other=0.0)
                if NB > 14: b14_r = tl.load(B14_ptr + off, mask=mask_d, other=0.0)
                if NB > 15: b15_r = tl.load(B15_ptr + off, mask=mask_d, other=0.0)
                q = q_h if HOIST_Q else (tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32) * scale)

            rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
            if STORE_AUX and (pid_q == 0):
                tl.store(RSTD_P_ptr + row_i64, rstd_p)
            vp = p_raw * rstd_p

            if NB == 0:
                lp = tl.sum(vp * q, axis=0)
            elif NB == 1:
                lp, l0 = _sum2(vp * q, b0_r.to(tl.float32) * q)
            elif NB <= 3:
                t0 = b0_r.to(tl.float32) * q
                t1 = (b1_r.to(tl.float32) * q) if NB > 1 else z_f
                t2 = (b2_r.to(tl.float32) * q) if NB > 2 else z_f
                lp, l0, l1, l2 = _sum4_split(vp * q, t0, t1, t2)
            elif NB <= 7:
                t0 = b0_r.to(tl.float32) * q
                t1 = b1_r.to(tl.float32) * q
                t2 = b2_r.to(tl.float32) * q
                t3 = b3_r.to(tl.float32) * q
                t4 = (b4_r.to(tl.float32) * q) if NB > 4 else z_f
                t5 = (b5_r.to(tl.float32) * q) if NB > 5 else z_f
                t6 = (b6_r.to(tl.float32) * q) if NB > 6 else z_f
                lp, l0, l1, l2, l3, l4, l5, l6 = _sum8_split(vp * q, t0, t1, t2, t3, t4, t5, t6)
            else:
                t0 = b0_r.to(tl.float32) * q
                t1 = b1_r.to(tl.float32) * q
                t2 = b2_r.to(tl.float32) * q
                t3 = b3_r.to(tl.float32) * q
                t4 = b4_r.to(tl.float32) * q
                t5 = b5_r.to(tl.float32) * q
                t6 = b6_r.to(tl.float32) * q
                t7 = b7_r.to(tl.float32) * q
                t8 = (b8_r.to(tl.float32) * q) if NB > 8 else z_f
                t9 = (b9_r.to(tl.float32) * q) if NB > 9 else z_f
                t10 = (b10_r.to(tl.float32) * q) if NB > 10 else z_f
                t11 = (b11_r.to(tl.float32) * q) if NB > 11 else z_f
                t12 = (b12_r.to(tl.float32) * q) if NB > 12 else z_f
                t13 = (b13_r.to(tl.float32) * q) if NB > 13 else z_f
                t14 = (b14_r.to(tl.float32) * q) if NB > 14 else z_f
                lp, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14 = _sum16_split(
                    vp * q, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14
                )
                if NB > 15:
                    l15 = tl.sum(b15_r.to(tl.float32) * q, axis=0)

            m_max = lp
            if NB > 0: m_max = tl.maximum(m_max, l0)
            if NB > 1: m_max = tl.maximum(m_max, l1)
            if NB > 2: m_max = tl.maximum(m_max, l2)
            if NB > 3: m_max = tl.maximum(m_max, l3)
            if NB > 4: m_max = tl.maximum(m_max, l4)
            if NB > 5: m_max = tl.maximum(m_max, l5)
            if NB > 6: m_max = tl.maximum(m_max, l6)
            if NB > 7: m_max = tl.maximum(m_max, l7)
            if NB > 8: m_max = tl.maximum(m_max, l8)
            if NB > 9: m_max = tl.maximum(m_max, l9)
            if NB > 10: m_max = tl.maximum(m_max, l10)
            if NB > 11: m_max = tl.maximum(m_max, l11)
            if NB > 12: m_max = tl.maximum(m_max, l12)
            if NB > 13: m_max = tl.maximum(m_max, l13)
            if NB > 14: m_max = tl.maximum(m_max, l14)
            if NB > 15: m_max = tl.maximum(m_max, l15)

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
            prob_base = PROBS_ptr + pid_q * s_pq + row_i64 * s_pn
            if STORE_AUX:
                tl.store(prob_base + NB, pp)
            out = pp * vp
            if NB > 0:
                pr0 = e0 * inv_den
                if STORE_AUX: tl.store(prob_base + 0, pr0)
                out += pr0 * b0_r.to(tl.float32)
            if NB > 1:
                pr1 = e1 * inv_den
                if STORE_AUX: tl.store(prob_base + 1, pr1)
                out += pr1 * b1_r.to(tl.float32)
            if NB > 2:
                pr2 = e2 * inv_den
                if STORE_AUX: tl.store(prob_base + 2, pr2)
                out += pr2 * b2_r.to(tl.float32)
            if NB > 3:
                pr3 = e3 * inv_den
                if STORE_AUX: tl.store(prob_base + 3, pr3)
                out += pr3 * b3_r.to(tl.float32)
            if NB > 4:
                pr4 = e4 * inv_den
                if STORE_AUX: tl.store(prob_base + 4, pr4)
                out += pr4 * b4_r.to(tl.float32)
            if NB > 5:
                pr5 = e5 * inv_den
                if STORE_AUX: tl.store(prob_base + 5, pr5)
                out += pr5 * b5_r.to(tl.float32)
            if NB > 6:
                pr6 = e6 * inv_den
                if STORE_AUX: tl.store(prob_base + 6, pr6)
                out += pr6 * b6_r.to(tl.float32)
            if NB > 7:
                pr7 = e7 * inv_den
                if STORE_AUX: tl.store(prob_base + 7, pr7)
                out += pr7 * b7_r.to(tl.float32)
            if NB > 8:
                pr8 = e8 * inv_den
                if STORE_AUX: tl.store(prob_base + 8, pr8)
                out += pr8 * b8_r.to(tl.float32)
            if NB > 9:
                pr9 = e9 * inv_den
                if STORE_AUX: tl.store(prob_base + 9, pr9)
                out += pr9 * b9_r.to(tl.float32)
            if NB > 10:
                pr10 = e10 * inv_den
                if STORE_AUX: tl.store(prob_base + 10, pr10)
                out += pr10 * b10_r.to(tl.float32)
            if NB > 11:
                pr11 = e11 * inv_den
                if STORE_AUX: tl.store(prob_base + 11, pr11)
                out += pr11 * b11_r.to(tl.float32)
            if NB > 12:
                pr12 = e12 * inv_den
                if STORE_AUX: tl.store(prob_base + 12, pr12)
                out += pr12 * b12_r.to(tl.float32)
            if NB > 13:
                pr13 = e13 * inv_den
                if STORE_AUX: tl.store(prob_base + 13, pr13)
                out += pr13 * b13_r.to(tl.float32)
            if NB > 14:
                pr14 = e14 * inv_den
                if STORE_AUX: tl.store(prob_base + 14, pr14)
                out += pr14 * b14_r.to(tl.float32)
            if NB > 15:
                pr15 = e15 * inv_den
                if STORE_AUX: tl.store(prob_base + 15, pr15)
                out += pr15 * b15_r.to(tl.float32)

            if FUSE_LN:
                rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_M_ptr + row_i64 * s_rn + pid_q * s_rq, rstd_m)
                if HOIST_W:
                    ln_w = ln_w_h
                elif D == BLOCK_D:
                    ln_w = tl.load(W_ptr + pid_q * D + offs_d, cache_modifier=".ca").to(tl.float32)
                else:
                    ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0, cache_modifier=".ca").to(tl.float32)
                y = (out * rstd_m) * ln_w
            else:
                y = out
            if D == BLOCK_D:
                tl.store(Y_ptr + pid_q * s_yq + off, y)
            else:
                tl.store(Y_ptr + pid_q * s_yq + off, y, mask=mask_d)
            row += num_ctas

    @triton.jit
    def _smear_fwd_kernel(
        X_ptr, EN_ptr, PROJ_ptr, BIAS_ptr, SAME1_ptr,
        Y_ptr, RSTD_ptr, SIG_ptr,
        N, rows_per_cta, D: tl.constexpr, eps,
        STORE_AUX: tl.constexpr,
        ROUND_BF16: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Contiguous-tile `<eos>`-masked `embed_norm + SmearGate` forward (`<= 1` left-halo row read per CTA)."""
        pid = tl.program_id(0)
        inv_d = 1.0 / D
        if D == BLOCK_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
            w_en = tl.load(EN_ptr + offs_d).to(tl.float32)
            w_pr_raw = tl.load(PROJ_ptr + offs_d).to(tl.float32)
        elif (D % 8) == 0:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
            mask_d = offs_d < D
            w_en = tl.load(EN_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w_pr_raw = tl.load(PROJ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            w_en = tl.load(EN_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w_pr_raw = tl.load(PROJ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w_pr = w_pr_raw.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else w_pr_raw
        bias = tl.load(BIAS_ptr).to(tl.float32)

        row0 = pid * rows_per_cta
        row_end = tl.minimum(N, row0 + rows_per_cta)
        if row0 < N:
            prev_hf = tl.zeros([BLOCK_D], dtype=tl.float32)
            if row0 > 0:
                s_m1 = tl.load(SAME1_ptr + (row0 - 1)).to(tl.float32)
                if s_m1 != 0.0:
                    off_m1 = tl.cast(row0 - 1, tl.int64) * D + offs_d
                    xm1 = (
                        tl.load(X_ptr + off_m1).to(tl.float32)
                        if D == BLOCK_D
                        else tl.load(X_ptr + off_m1, mask=mask_d, other=0.0).to(tl.float32)
                    )
                    rm1 = tl.rsqrt(tl.sum(xm1 * xm1, axis=0) * inv_d + eps)
                    hm1 = (xm1 * rm1) * w_en
                    if ROUND_BF16:
                        hm1 = hm1.to(tl.bfloat16).to(tl.float32)
                    prev_hf = s_m1 * hm1

            row = row0
            while row < row_end:
                row_i64 = tl.cast(row, tl.int64)
                off = row_i64 * D + offs_d
                x = (
                    tl.load(X_ptr + off).to(tl.float32)
                    if D == BLOCK_D
                    else tl.load(X_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
                )
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_ptr + row_i64, rstd)
                hf = (x * rstd) * w_en
                if ROUND_BF16:
                    hf = hf.to(tl.bfloat16).to(tl.float32)

                dot = tl.sum(hf * w_pr, axis=0)
                if ROUND_BF16:
                    dot = dot.to(tl.bfloat16).to(tl.float32)
                sig = tl.sigmoid(dot + bias)
                if STORE_AUX:
                    tl.store(SIG_ptr + row_i64, sig)
                g = 0.20 * sig
                y = (1.0 - g) * hf + g * prev_hf
                if D == BLOCK_D:
                    tl.store(Y_ptr + off, y)
                else:
                    tl.store(Y_ptr + off, y, mask=mask_d)

                if (row + 1) < row_end:
                    s_cur = tl.load(SAME1_ptr + row_i64).to(tl.float32)
                    prev_hf = s_cur * hf
                row += 1

    @triton.jit
    def _smear_bwd_kernel(
        DY_ptr, X_ptr, EN_ptr, PROJ_ptr, SAME1_ptr, RSTD_ptr, SIG_ptr,
        DX_ptr, PART_ptr,
        stride_part,
        N, rows_per_cta, D: tl.constexpr,
        ROUND_BF16: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Dual-halo single-pass `embed_norm + SmearGate` backward (`dx`, `d_embed_norm`, `d_smear_proj`, `d_smear_bias`)."""
        pid = tl.program_id(0)
        inv_d = 1.0 / D
        if D == BLOCK_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
            w_en = tl.load(EN_ptr + offs_d).to(tl.float32)
            w_pr_raw = tl.load(PROJ_ptr + offs_d).to(tl.float32)
        elif (D % 8) == 0:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
            mask_d = offs_d < D
            w_en = tl.load(EN_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w_pr_raw = tl.load(PROJ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            w_en = tl.load(EN_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w_pr_raw = tl.load(PROJ_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w_pr = w_pr_raw.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else w_pr_raw

        den_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwp_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        db_acc = 0.0

        row0 = pid * rows_per_cta
        row_end = tl.minimum(N, row0 + rows_per_cta)
        if row0 < N:
            prev_hf = tl.zeros([BLOCK_D], dtype=tl.float32)
            if row0 > 0:
                s_m1 = tl.load(SAME1_ptr + (row0 - 1)).to(tl.float32)
                if s_m1 != 0.0:
                    off_m1 = tl.cast(row0 - 1, tl.int64) * D + offs_d
                    xm1 = (
                        tl.load(X_ptr + off_m1).to(tl.float32)
                        if D == BLOCK_D
                        else tl.load(X_ptr + off_m1, mask=mask_d, other=0.0).to(tl.float32)
                    )
                    rm1 = tl.load(RSTD_ptr + (row0 - 1)).to(tl.float32)
                    hm1 = xm1 * rm1 * w_en
                    if ROUND_BF16:
                        hm1 = hm1.to(tl.bfloat16).to(tl.float32)
                    prev_hf = s_m1 * hm1

            off0 = tl.cast(row0, tl.int64) * D + offs_d
            if D == BLOCK_D:
                x_cur = tl.load(X_ptr + off0).to(tl.float32)
                dy_cur = tl.load(DY_ptr + off0).to(tl.float32)
            else:
                x_cur = tl.load(X_ptr + off0, mask=mask_d, other=0.0).to(tl.float32)
                dy_cur = tl.load(DY_ptr + off0, mask=mask_d, other=0.0).to(tl.float32)
            rstd_cur = tl.load(RSTD_ptr + row0).to(tl.float32)
            sig_cur = tl.load(SIG_ptr + row0).to(tl.float32)

            row = row0
            while row < row_end:
                row_i64 = tl.cast(row, tl.int64)
                x_hat = x_cur * rstd_cur
                hf = x_hat * w_en
                if ROUND_BF16:
                    hf = hf.to(tl.bfloat16).to(tl.float32)

                s_cur = 0.0
                if row + 1 < N:
                    s_cur = tl.load(SAME1_ptr + row_i64).to(tl.float32)

                has_next_tile = (row + 1) < row_end
                if has_next_tile:
                    off_nxt = (row_i64 + 1) * D + offs_d
                    if D == BLOCK_D:
                        x_nxt = tl.load(X_ptr + off_nxt).to(tl.float32)
                        dy_nxt = tl.load(DY_ptr + off_nxt).to(tl.float32)
                    else:
                        x_nxt = tl.load(X_ptr + off_nxt, mask=mask_d, other=0.0).to(tl.float32)
                        dy_nxt = tl.load(DY_ptr + off_nxt, mask=mask_d, other=0.0).to(tl.float32)
                    rstd_nxt = tl.load(RSTD_ptr + (row_i64 + 1)).to(tl.float32)
                    sig_nxt = tl.load(SIG_ptr + (row_i64 + 1)).to(tl.float32)
                else:
                    x_nxt = x_cur
                    rstd_nxt = rstd_cur
                    if (row + 1 < N) and (s_cur != 0.0):
                        off_nxt = (row_i64 + 1) * D + offs_d
                        sig_nxt = tl.load(SIG_ptr + (row_i64 + 1)).to(tl.float32)
                        dy_nxt = (
                            tl.load(DY_ptr + off_nxt).to(tl.float32)
                            if D == BLOCK_D
                            else tl.load(DY_ptr + off_nxt, mask=mask_d, other=0.0).to(tl.float32)
                        )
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
                if D == BLOCK_D:
                    tl.store(DX_ptr + row_i64 * D + offs_d, dx)
                else:
                    tl.store(DX_ptr + row_i64 * D + offs_d, dx, mask=mask_d)

                prev_hf = s_cur * hf
                x_cur = x_nxt
                rstd_cur = rstd_nxt
                sig_cur = sig_nxt
                dy_cur = dy_nxt
                row += 1

        part_base = PART_ptr + tl.cast(pid, tl.int64) * tl.cast(stride_part, tl.int64)
        if D == BLOCK_D:
            tl.store(part_base + offs_d, den_acc)
            tl.store(part_base + D + offs_d, dwp_acc)
        else:
            tl.store(part_base + offs_d, den_acc, mask=mask_d)
            tl.store(part_base + D + offs_d, dwp_acc, mask=mask_d)
        tl.store(part_base + 2 * D, db_acc)


# ==============================================================================
# Host Launchers & Autograd Wrappers (100% Drop-In Contract with `sr-28` Unified)
# ==============================================================================
def run_rms_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    *,
    store_aux: bool,
):
    x_c = _contig(x)
    N, D = x_c.shape
    has_w = weight is not None
    w_c = _contig(weight) if has_w else x_c
    y = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    if N == 0:
        rstd = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        return y, x_c, w_c, rstd
    rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None
    bd = pick_block_d(D)
    num_ctas = pick_persistent_ctas(N, bd, nq=1, nb=0, is_attnres=False, D=D, store_aux=store_aux)
    _rms_norm_fwd_kernel[(num_ctas,)](
        x_c, w_c, y, rstd if store_aux else x_c,
        N, num_ctas, D, float(eps),
        HAS_WEIGHT=has_w, STORE_AUX=store_aux, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=1, nb=0, is_attnres=False),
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
    x_c = _contig(x)
    N, D = x_c.shape
    wq_c, wk_c, wv_c = _contig(q_ln_w), _contig(k_ln_w), _contig(v_ln_w)
    y = torch.empty((3, N, D), device=x_c.device, dtype=out_dtype)
    if N == 0:
        rstd = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        return y[0], y[1], y[2], x_c, (wq_c, wk_c, wv_c), rstd
    rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None
    bd = pick_block_d(D)
    num_ctas = pick_persistent_ctas(N, bd, nq=3, nb=0, is_attnres=False, D=D, store_aux=store_aux)
    _rms_norm_3way_fwd_kernel[(num_ctas,)](
        x_c, wq_c, wk_c, wv_c,
        y[0], y[1], y[2], rstd if store_aux else x_c,
        N, num_ctas, D, float(eps),
        STORE_AUX=store_aux, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=3, nb=0, is_attnres=False),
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
    p_c = _contig(partial)
    q_c = _contig(query)
    N, D = p_c.shape
    nb = len(blocks)
    b_list = [_contig(b) for b in blocks]
    fuse_ln = ln_w is not None
    w_c = _contig(ln_w) if fuse_ln else p_c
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
    num_ctas = pick_persistent_ctas(
        N, bd, nq=1, nb=nb, is_attnres=True, D=D, fuse_ln=fuse_ln, store_aux=store_aux
    )
    dummy_b = b_list[0] if nb > 0 else p_c
    b_ptrs = pad_block_ptrs_16(b_list, dummy_b)
    scale = D ** -0.5
    hoist_q, hoist_w = _pick_ar1_hoist(bd, nb, fuse_ln)

    _ar1_fwd_kernel[(num_ctas,)](
        p_c, q_c, w_c,
        *b_ptrs,
        y,
        rstd_p if store_aux else p_c,
        probs if store_aux else p_c,
        rstd_m if (store_aux and fuse_ln) else p_c,
        N, num_ctas, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=store_aux,
        HOIST_Q=hoist_q, HOIST_W=hoist_w, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=1, nb=nb, is_attnres=True, fuse_ln=fuse_ln),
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
    """Single-CTA 3-way forward (`layout="stacked"` for stock bwd or `"interleaved"` for `sr-28` Part A `_ar3_bwd_kernel`)."""
    p_c = _contig(partial)
    q_c = _contig(query_2d)
    N, D = p_c.shape
    nb = len(blocks)
    b_list = [_contig(b) for b in blocks]
    fuse_ln = q_ln_w is not None
    wq_c = _contig(q_ln_w) if fuse_ln else p_c
    wk_c = _contig(k_ln_w) if fuse_ln else p_c
    wv_c = _contig(v_ln_w) if fuse_ln else p_c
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
    dummy_b = b_list[0] if nb > 0 else p_c
    b_ptrs = pad_block_ptrs_16(b_list, dummy_b)
    scale = D ** -0.5

    # For very deep `nb > 8` (or masked `D != bd, not fuse_ln, nb >= 7`), route to `_ar_nq_fwd_kernel` (`0B` spill up to `nb=16`).
    if nb > 8 or (D != bd and not fuse_ln and nb >= 7):
        base_ctas = pick_persistent_ctas(
            N, bd, nq=1, nb=nb, is_attnres=True, D=D, fuse_ln=fuse_ln, store_aux=store_aux
        )
        num_ctas = max(1, base_ctas // 3)
        w_3 = _contig(torch.stack((wq_c, wk_c, wv_c), dim=0)) if fuse_ln else p_c
        hoist_q, hoist_w = _pick_arnq_hoist(nb, fuse_ln)
        _ar_nq_fwd_kernel[(num_ctas, 3)](
            p_c, q_c, w_3,
            *b_ptrs,
            y,
            rstd_p if store_aux else p_c,
            probs if store_aux else p_c,
            rstd_m if (store_aux and fuse_ln) else p_c,
            y.stride(0),
            stride_probq, stride_probn, stride_rmq, stride_rmn,
            N, num_ctas, D, scale, float(eps),
            NB=nb, FUSE_LN=fuse_ln, STORE_AUX=store_aux,
            HOIST_Q=hoist_q, HOIST_W=hoist_w, BLOCK_D=bd,
            num_warps=pick_fwd_warps(bd, nq=1, nb=nb, is_attnres=True, fuse_ln=fuse_ln),
        )
        return y, p_c, q_c, (wq_c, wk_c, wv_c), b_list, rstd_p, probs, rstd_m

    num_ctas = pick_persistent_ctas(
        N, bd, nq=3, nb=nb, is_attnres=True, D=D, fuse_ln=fuse_ln, store_aux=store_aux
    )
    hoist_q, hoist_w = _pick_ar3_hoist(bd, nb, D, fuse_ln, store_aux)
    _ar3_fwd_kernel[(num_ctas,)](
        p_c, q_c, wq_c, wk_c, wv_c,
        *b_ptrs,
        y[0], y[1], y[2],
        rstd_p if store_aux else p_c,
        probs if store_aux else p_c,
        rstd_m if (store_aux and fuse_ln) else p_c,
        stride_probq, stride_probn, stride_rmq, stride_rmn,
        N, num_ctas, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=store_aux,
        HOIST_Q=hoist_q, HOIST_W=hoist_w, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=3, nb=nb, is_attnres=True, fuse_ln=fuse_ln),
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
            w_c = _contig(ln_w_2d)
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

    p_c = _contig(partial)
    q_c = _contig(query_2d)
    N, D = p_c.shape
    nb = len(blocks)
    b_list = [_contig(b) for b in blocks]
    fuse_ln = ln_w_2d is not None
    w_c = _contig(ln_w_2d) if fuse_ln else p_c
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
    base_ctas = pick_persistent_ctas(
        N, bd, nq=1, nb=nb, is_attnres=True, D=D, fuse_ln=fuse_ln, store_aux=store_aux
    )
    num_ctas = max(1, base_ctas // max(1, min(nq, 4)))
    dummy_b = b_list[0] if nb > 0 else p_c
    b_ptrs = pad_block_ptrs_16(b_list, dummy_b)
    scale = D ** -0.5
    hoist_q, hoist_w = _pick_arnq_hoist(nb, fuse_ln)

    _ar_nq_fwd_kernel[(num_ctas, nq)](
        p_c, q_c, w_c,
        *b_ptrs,
        y,
        rstd_p if store_aux else p_c,
        probs if store_aux else p_c,
        rstd_m if (store_aux and fuse_ln) else p_c,
        y.stride(0),
        probs.stride(0) if store_aux else 0,
        probs.stride(1) if store_aux else 0,
        N if (store_aux and fuse_ln) else 0,
        1 if (store_aux and fuse_ln) else 0,
        N, num_ctas, D, scale, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=store_aux,
        HOIST_Q=hoist_q, HOIST_W=hoist_w, BLOCK_D=bd,
        num_warps=pick_fwd_warps(bd, nq=1, nb=nb, is_attnres=True, fuse_ln=fuse_ln),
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
    x_c = _contig(x_emb)
    en_c = _contig(embed_norm)
    pr_c = _contig(smear_proj)
    bi_c = _contig(smear_bias)
    N, D = x_c.shape
    y = torch.empty((N, D), device=x_c.device, dtype=act_dt)
    if N == 0:
        rstd = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        sig = torch.empty((0,), device=x_c.device, dtype=torch.float32) if store_aux else None
        return y, x_c, en_c, pr_c, bi_c, x_c, rstd, sig

    s1_c = _contig(same1.reshape(-1)) if N > 1 else x_c
    rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None
    sig = torch.empty((N,), device=x_c.device, dtype=torch.float32) if store_aux else None

    bd = pick_block_d(D)
    rows_per_cta = pick_smear_rows_per_cta(N, bd, is_bwd=False)
    num_ctas = triton.cdiv(N, rows_per_cta)
    round_bf16 = (act_dt == torch.bfloat16)

    _smear_fwd_kernel[(num_ctas,)](
        x_c, en_c, pr_c, bi_c, s1_c,
        y,
        rstd if store_aux else x_c,
        sig if store_aux else x_c,
        N, rows_per_cta, D, float(eps),
        STORE_AUX=store_aux, ROUND_BF16=round_bf16, BLOCK_D=bd,
        num_warps=pick_smear_fwd_warps(bd),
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
        dy_c = _contig(dy)
        bd = pick_block_d(D)
        rows_per_cta = pick_smear_rows_per_cta(N, bd, is_bwd=True)
        num_ctas = triton.cdiv(N, rows_per_cta)
        round_bf16 = (ctx.act_dt == torch.bfloat16)

        dx = torch.empty((N, D), device=x_c.device, dtype=ctx.x_dtype)
        stride_part = 2 * D + 16
        part = torch.empty((num_ctas, stride_part), device=x_c.device, dtype=torch.float32)

        _smear_bwd_kernel[(num_ctas,)](
            dy_c, x_c, en_c, pr_c, s1_c, rstd, sig,
            dx, part,
            stride_part,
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
    """Silicon exactness check + standalone CUDA-event op microbenchmark (stock vs sr37 Part B v2)."""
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
            p0 = torch.randn((N_chk, D), generator=g, device=device, dtype=torch.bfloat16)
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
            _, _, _, _, _, _, pr_inter, rm_inter = run_ar3_fwd(
                p0, q3.squeeze(1), wq, wk, wv, blks, 1e-6, torch.bfloat16, store_aux=True, layout="interleaved"
            )
            _, _, _, _, _, _, pr_stack, rm_stack = run_ar3_fwd(
                p0, q3.squeeze(1), wq, wk, wv, blks, 1e-6, torch.bfloat16, store_aux=True, layout="stacked"
            )
            d_inter = max(
                float((pr_inter - pr_stack.permute(1, 0, 2).reshape(N_chk, 3 * (nb + 1))).abs().max().item()),
                float((rm_inter - rm_stack.transpose(0, 1)).abs().max().item()),
            )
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
                d_inter,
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

            pb = torch.randn((N_bench, D), generator=g, device=device, dtype=torch.bfloat16)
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

            def _stk_ar1():
                global ENABLED
                ENABLED = False
                iar2.block_attn_res_rms_norm(bb, pb, q1, wq, 1e-6, torch.bfloat16)

            def _tri_ar1_aux():
                global ENABLED
                ENABLED = True
                run_ar1_fwd(pb, q1, wq, bb, 1e-6, torch.bfloat16, store_aux=True)

            def _tri_ar1_inf():
                global ENABLED
                ENABLED = True
                with torch.inference_mode():
                    iar2.block_attn_res_rms_norm(bb, pb, q1, wq, 1e-6, torch.bfloat16)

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

            u_sa1 = _time_us(_stk_ar1)
            u_ta1 = _time_us(_tri_ar1_aux)
            u_ia1 = _time_us(_tri_ar1_inf)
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
                f"ar1_fwd {u_sa1:.1f}->{u_ta1:.1f} (inf {u_ia1:.1f}); "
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
