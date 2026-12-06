"""Triton block attention residuals and RMSNorm for Inkling 2 Mini.

Single-CTA persistent row-chunked SM90 kernels for:
  - Weighted / unweighted RMSNorm (`rms_norm_bf16`, `unweighted_rms_norm_bf16`)
  - 1-query fused BlockAttnRes + RMSNorm (`block_attn_res_rms_norm`, `block_attn_res`)
  - 3-query fused BlockAttnRes + 3x RMSNorm (`block_attn_res_rms_norm_3way`, `block_attn_res`)
    reading `partial` and `normed_blocks` once per row and reducing `dp`, `db_k` in registers
    with zero 128 MiB scratch buffer and zero Python tile/reduction loops.
  - Zero-aux fast paths (`STORE_AUX=False`) under `torch.no_grad()` / `torch.inference_mode()`.
"""
from __future__ import annotations

import os
import sys
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)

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
except Exception:
    _SR37 = None


def _use_sr37(x: torch.Tensor, nb: int = 0) -> bool:
    if not ENABLED or _SR37 is None:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1" and not _SR37._FORCE_TRITON:
        _SR37._FORCE_TRITON = True
    return bool(nb <= MAX_FUSED_BLOCKS and _SR37.use_triton(x, nb))

MAX_FUSED_BLOCKS = 16
ENABLED: bool = not __name__.endswith("sr28_attnres_a5")
G9_BOUNDARY: bool = ENABLED and (os.environ.get("IAR2_G9", "1") != "0")
_NQ_SCRATCH_BYTES = 128 << 20
_SM_CACHE: dict[int, int] = {}


def set_enabled(flag: bool) -> None:
    global ENABLED, G9_BOUNDARY
    ENABLED = bool(flag)
    G9_BOUNDARY = ENABLED and (os.environ.get("IAR2_G9", "1") != "0")


def is_enabled() -> bool:
    return ENABLED


def _contig(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous() else x.contiguous()


def _num_sms(dev: torch.device) -> int:
    if dev.type != "cuda":
        return 2
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SM_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_CACHE[idx] = n
    return n


def _nq_tile_rows(n, d, nb, nq, rows):
    per_row = (nb + 1) * nq * d * 4
    return min(n, max(1, _NQ_SCRATCH_BYTES // (per_row * rows)) * rows)


def _pick_block_d(D: int) -> int:
    bd = triton.next_power_of_2(D)
    return max(bd, 128)


def _pick_warps(block_d: int) -> int:
    return 8 if block_d >= 512 else 4


def _pick_warps_rms(block_d: int) -> int:
    if block_d >= 2048:
        return 16
    return 8 if block_d >= 512 else 4


def _rows_per_cta(N: int, block_d: int, nb: int, nq: int = 1) -> int:
    if N < 512:
        return 1
    if block_d > 1024 or nq > 1 or nb > 8:
        return 4
    return 8


def _grid_1d(N: int, dev: torch.device, ctas_per_sm: int) -> tuple[int, int]:
    if dev.type != "cuda":
        target = min(max(N, 1), 4)
    else:
        target = min(max(N, 1), _num_sms(dev) * ctas_per_sm)
    rows = (N + target - 1) // target
    num_ctas = (N + rows - 1) // rows
    return num_ctas, rows


def _grid_1d_stride(N: int, dev: torch.device, ctas_per_sm: int) -> int:
    if dev.type != "cuda":
        return min(max(N, 1), 4)
    return min(max(N, 1), _num_sms(dev) * ctas_per_sm)


def _ctas_per_sm_rms(block_d: int) -> int:
    return 4


def _rms_norm_dual_fwd_launch_cfg(N: int, bd: int, dev: torch.device) -> tuple[int, int]:
    if bd >= 2048:
        nw, ctas = 8, 4
    elif bd >= 1024:
        nw, ctas = 4, 8
    else:
        nw, ctas = 2, 16
    return _grid_1d_stride(N, dev, ctas), nw


def _rms_norm_bwd_launch_cfg(N: int, D: int, bd: int, has_w: bool, dev: torch.device) -> tuple[int, int]:
    if bd <= 512:
        nw, ctas = 4, 16
    elif bd == 1024:
        nw, ctas = 8, 8
    elif bd == 2048:
        nw = 8
        ctas = 5 if has_w else 8
    else:
        nw, ctas = 16, 3
    return _grid_1d_stride(N, dev, ctas), nw


def _rms_norm_3way_bwd_launch_cfg(N: int, D: int, bd: int, acc_g8: bool, dev: torch.device) -> tuple[int, int]:
    if bd <= 512:
        nw, ctas = 4, 10
    elif bd == 1024:
        nw, ctas = 8, 5
    elif bd == 2048:
        nw, ctas = 8, 3
    else:
        nw, ctas = 16, 2
    return _grid_1d_stride(N, dev, ctas), nw


def _ctas_per_sm_ar1_fwd(D: int) -> int:
    if D <= 768:
        return 4
    return 3 if D <= 1024 else 2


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
        N, rows_per_cta, D: tl.constexpr, eps,
        HAS_WEIGHT: tl.constexpr,
        STORE_RSTD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        row = pid * rows_per_cta
        row_end = tl.minimum(row + rows_per_cta, N)
        while row < row_end:
            x = tl.load(X_ptr + row * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            if STORE_RSTD:
                tl.store(RSTD_ptr + row, rstd)
            y = (x * rstd) * w if HAS_WEIGHT else (x * rstd)
            tl.store(Y_ptr + row * stride_yn + offs_d, y, mask=mask_d)
            row += 1

    @triton.jit
    def _rms_norm_dual_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, NBR_ptr, RSTD_ptr,
        stride_xn, stride_yn, stride_nbrn,
        N, D: tl.constexpr, eps,
        STORE_RSTD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        EVEN_D: tl.constexpr = D == BLOCK_D
        ALIGN8_D: tl.constexpr = (D % 8) == 0
        if EVEN_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        elif ALIGN8_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
        else:
            offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        w = _ld1d_ca(W_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            x = _ld1d(X_ptr, row_i64 * stride_xn + offs_d, mask_d, EVEN_D).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            if STORE_RSTD:
                tl.store(RSTD_ptr + row_i64, rstd)
            vp = x * rstd
            _st1d(NBR_ptr, row_i64 * stride_nbrn + offs_d, vp, mask_d, EVEN_D)
            _st1d(Y_ptr, row_i64 * stride_yn + offs_d, vp * w, mask_d, EVEN_D)
            row += num_ctas

    @triton.jit
    def _rms_norm_3way_dual_fwd_kernel(
        X_ptr, W0_ptr, W1_ptr, W2_ptr, Y0_ptr, Y1_ptr, Y2_ptr, NBR_ptr, RSTD_ptr,
        stride_xn, stride_yn, stride_nbrn,
        N, D: tl.constexpr, eps,
        STORE_RSTD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        EVEN_D: tl.constexpr = D == BLOCK_D
        ALIGN8_D: tl.constexpr = (D % 8) == 0
        if EVEN_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        elif ALIGN8_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), 8), 8)
        else:
            offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        w0 = _ld1d_ca(W0_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
        w1 = _ld1d_ca(W1_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
        w2 = _ld1d_ca(W2_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            x = _ld1d(X_ptr, row_i64 * stride_xn + offs_d, mask_d, EVEN_D).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            if STORE_RSTD:
                tl.store(RSTD_ptr + row_i64, rstd)
            vp = x * rstd
            y_off = row_i64 * stride_yn + offs_d
            _st1d(NBR_ptr, row_i64 * stride_nbrn + offs_d, vp, mask_d, EVEN_D)
            _st1d(Y0_ptr, y_off, vp * w0, mask_d, EVEN_D)
            _st1d(Y1_ptr, y_off, vp * w1, mask_d, EVEN_D)
            _st1d(Y2_ptr, y_off, vp * w2, mask_d, EVEN_D)
            row += num_ctas

    @triton.jit
    def _sum2_bwd(v0, v1):
        return tl.split(tl.sum(tl.join(v0, v1), axis=0))

    @triton.jit
    def _sum4_bwd(v0, v1, v2, v3):
        p01 = tl.join(v0, v1)
        p23 = tl.join(v2, v3)
        s01, s23 = tl.split(tl.sum(tl.join(p01, p23), axis=0))
        a0, a1 = tl.split(s01)
        a2, a3 = tl.split(s23)
        return a0, a1, a2, a3

    @triton.jit
    def _sum8_bwd(v0, v1, v2, v3, v4, v5, v6, v7):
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
    def _sum16_bwd(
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
    def _ld1d(ptr, off, mask, EVEN: tl.constexpr):
        if EVEN:
            return tl.load(ptr + off)
        return tl.load(ptr + off, mask=mask, other=0.0)

    @triton.jit
    def _ld1d_ca(ptr, off, mask, EVEN: tl.constexpr):
        if EVEN:
            return tl.load(ptr + off, cache_modifier=".ca")
        return tl.load(ptr + off, mask=mask, other=0.0, cache_modifier=".ca")

    @triton.jit
    def _st1d(ptr, off, val, mask, EVEN: tl.constexpr):
        if EVEN:
            tl.store(ptr + off, val)
        else:
            tl.store(ptr + off, val, mask=mask)

    # In-kernel multi-consumer gradient accumulation for RMSNorm & BlockAttnRes backward. Each helper repeats
    # the rounding of the eager path: the term is rounded to the buffer dtype, then added in fp32 and rounded once.
    @triton.jit
    def _g8_st(ptr, off, v, mask, ACC: tl.constexpr, EVEN: tl.constexpr = False):
        if ACC:
            v = _ld1d(ptr, off, mask, EVEN).to(tl.float32) + v.to(ptr.dtype.element_ty).to(tl.float32)
        _st1d(ptr, off, v, mask, EVEN)

    @triton.jit
    def _g8_st_dp(DP_ptr, DPG_ptr, off, v, mask, ACC: tl.constexpr, EVEN: tl.constexpr = False):
        if ACC:
            v = _ld1d(DPG_ptr, off, mask, EVEN).to(tl.float32) + v.to(DP_ptr.dtype.element_ty).to(tl.float32)
        _st1d(DP_ptr, off, v, mask, EVEN)

    @triton.jit
    def _g8_ld_dy(DY_ptr, DYG_ptr, off, mask, ACC: tl.constexpr, EVEN: tl.constexpr = False):
        dy = _ld1d(DY_ptr, off, mask, EVEN).to(tl.float32)
        if ACC:
            g = _ld1d(DYG_ptr, off, mask, EVEN).to(tl.float32)
            dy = (dy + g).to(DY_ptr.dtype.element_ty).to(tl.float32)
        return dy

    @triton.jit
    def _rms_norm_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, RSTD_ptr,
        DX_ptr, DW_PART_ptr,
        stride_dyn, stride_xn, stride_dxn,
        N, rows_per_cta, D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DPG_ptr, DYG_ptr, ACC_DP: tl.constexpr, ACC_DY: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        EVEN_D: tl.constexpr = D == BLOCK_D
        if EVEN_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        else:
            offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        if HAS_WEIGHT:
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            off = row_i64 * D + offs_d
            x = _ld1d(X_ptr, off, mask_d, EVEN_D).to(tl.float32)
            dy = _g8_ld_dy(DY_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
            rstd = tl.load(RSTD_ptr + row_i64).to(tl.float32)
            x_hat = x * rstd
            if HAS_WEIGHT:
                dw_acc += dy * x_hat
                dy_w = dy * _ld1d_ca(W_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
            else:
                dy_w = dy
            if ACC_DP == 2:
                dy_w += _ld1d(DPG_ptr, off, mask_d, EVEN_D).to(tl.float32)
            c1 = tl.sum(dy_w * x_hat, axis=0) * inv_d
            dx = rstd * (dy_w - c1 * x_hat)
            _g8_st_dp(DX_ptr, DPG_ptr, off, dx, mask_d, ACC_DP == 1, EVEN_D)
            row += num_ctas
        if HAS_WEIGHT:
            _st1d(DW_PART_ptr, tl.cast(pid, tl.int64) * D + offs_d, dw_acc, mask_d, EVEN_D)

    @triton.jit
    def _rms_norm_3way_bwd_kernel(
        DY0_ptr, DY1_ptr, DY2_ptr, X_ptr, W0_ptr, W1_ptr, W2_ptr, RSTD_ptr,
        DX_ptr, DW_PART_ptr,
        stride_dy0n, stride_dy1n, stride_dy2n, stride_xn, stride_dxn,
        N, rows_per_cta, D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DPG_ptr, DYG_ptr, ACC_DP: tl.constexpr, ACC_DY: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        EVEN_D: tl.constexpr = D == BLOCK_D
        if EVEN_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        else:
            offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        dw0_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw1_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        row = pid
        while row < N:
            row_i64 = tl.cast(row, tl.int64)
            off = row_i64 * D + offs_d
            x = _ld1d(X_ptr, off, mask_d, EVEN_D).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row_i64).to(tl.float32)
            x_hat = x * rstd
            dy0 = _g8_ld_dy(DY0_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
            dw0_acc += dy0 * x_hat
            du = dy0 * _ld1d_ca(W0_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
            dy1 = _ld1d(DY1_ptr, off, mask_d, EVEN_D).to(tl.float32)
            dw1_acc += dy1 * x_hat
            du += dy1 * _ld1d_ca(W1_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
            dy2 = _ld1d(DY2_ptr, off, mask_d, EVEN_D).to(tl.float32)
            dw2_acc += dy2 * x_hat
            du += dy2 * _ld1d_ca(W2_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
            if ACC_DP == 2:
                du += _ld1d(DPG_ptr, off, mask_d, EVEN_D).to(tl.float32)
            c1 = tl.sum(du * x_hat, axis=0) * inv_d
            dx = rstd * (du - c1 * x_hat)
            _g8_st_dp(DX_ptr, DPG_ptr, off, dx, mask_d, ACC_DP == 1, EVEN_D)
            row += num_ctas
        base = tl.cast(pid, tl.int64) * 3
        _st1d(DW_PART_ptr, (base + 0) * D + offs_d, dw0_acc, mask_d, EVEN_D)
        _st1d(DW_PART_ptr, (base + 1) * D + offs_d, dw1_acc, mask_d, EVEN_D)
        _st1d(DW_PART_ptr, (base + 2) * D + offs_d, dw2_acc, mask_d, EVEN_D)

    @triton.jit
    def _ar1_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_yn, stride_probn,
        N, rows_per_cta, D: tl.constexpr, scale, eps,
        NB: tl.constexpr, FUSE_LN: tl.constexpr, STORE_AUX: tl.constexpr,
        STATIC_ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if STATIC_ROWS > 0:
            for _ri in tl.static_range(STATIC_ROWS):
                row = pid * STATIC_ROWS + _ri
                if row < N:
                    p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                    if STORE_AUX:
                        tl.store(RSTD_P_ptr + row, rstd_p)
                    vp = p_raw * rstd_p
                    lp = tl.sum(vp * q, axis=0)
                    m_max = lp
                    b_off = row * stride_bn + offs_d
                    if NB > 0: b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l0 = tl.sum(b0 * q, axis=0); m_max = tl.maximum(m_max, l0)
                    if NB > 1: b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l1 = tl.sum(b1 * q, axis=0); m_max = tl.maximum(m_max, l1)
                    if NB > 2: b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l2 = tl.sum(b2 * q, axis=0); m_max = tl.maximum(m_max, l2)
                    if NB > 3: b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l3 = tl.sum(b3 * q, axis=0); m_max = tl.maximum(m_max, l3)
                    if NB > 4: b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l4 = tl.sum(b4 * q, axis=0); m_max = tl.maximum(m_max, l4)
                    if NB > 5: b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l5 = tl.sum(b5 * q, axis=0); m_max = tl.maximum(m_max, l5)
                    if NB > 6: b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l6 = tl.sum(b6 * q, axis=0); m_max = tl.maximum(m_max, l6)
                    if NB > 7: b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l7 = tl.sum(b7 * q, axis=0); m_max = tl.maximum(m_max, l7)
                    if NB > 8: b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l8 = tl.sum(b8 * q, axis=0); m_max = tl.maximum(m_max, l8)
                    if NB > 9: b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l9 = tl.sum(b9 * q, axis=0); m_max = tl.maximum(m_max, l9)
                    if NB > 10: b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l10 = tl.sum(b10 * q, axis=0); m_max = tl.maximum(m_max, l10)
                    if NB > 11: b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l11 = tl.sum(b11 * q, axis=0); m_max = tl.maximum(m_max, l11)
                    if NB > 12: b12 = tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l12 = tl.sum(b12 * q, axis=0); m_max = tl.maximum(m_max, l12)
                    if NB > 13: b13 = tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l13 = tl.sum(b13 * q, axis=0); m_max = tl.maximum(m_max, l13)
                    if NB > 14: b14 = tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l14 = tl.sum(b14 * q, axis=0); m_max = tl.maximum(m_max, l14)
                    if NB > 15: b15 = tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l15 = tl.sum(b15 * q, axis=0); m_max = tl.maximum(m_max, l15)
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
                    if NB > 0: pr0 = e0 * inv_den
                    if NB > 1: pr1 = e1 * inv_den
                    if NB > 2: pr2 = e2 * inv_den
                    if NB > 3: pr3 = e3 * inv_den
                    if NB > 4: pr4 = e4 * inv_den
                    if NB > 5: pr5 = e5 * inv_den
                    if NB > 6: pr6 = e6 * inv_den
                    if NB > 7: pr7 = e7 * inv_den
                    if NB > 8: pr8 = e8 * inv_den
                    if NB > 9: pr9 = e9 * inv_den
                    if NB > 10: pr10 = e10 * inv_den
                    if NB > 11: pr11 = e11 * inv_den
                    if NB > 12: pr12 = e12 * inv_den
                    if NB > 13: pr13 = e13 * inv_den
                    if NB > 14: pr14 = e14 * inv_den
                    if NB > 15: pr15 = e15 * inv_den
                    if STORE_AUX:
                        prob_base = PROBS_ptr + row * stride_probn
                        tl.store(prob_base + NB, pp)
                        if NB > 0: tl.store(prob_base + 0, pr0)
                        if NB > 1: tl.store(prob_base + 1, pr1)
                        if NB > 2: tl.store(prob_base + 2, pr2)
                        if NB > 3: tl.store(prob_base + 3, pr3)
                        if NB > 4: tl.store(prob_base + 4, pr4)
                        if NB > 5: tl.store(prob_base + 5, pr5)
                        if NB > 6: tl.store(prob_base + 6, pr6)
                        if NB > 7: tl.store(prob_base + 7, pr7)
                        if NB > 8: tl.store(prob_base + 8, pr8)
                        if NB > 9: tl.store(prob_base + 9, pr9)
                        if NB > 10: tl.store(prob_base + 10, pr10)
                        if NB > 11: tl.store(prob_base + 11, pr11)
                        if NB > 12: tl.store(prob_base + 12, pr12)
                        if NB > 13: tl.store(prob_base + 13, pr13)
                        if NB > 14: tl.store(prob_base + 14, pr14)
                        if NB > 15: tl.store(prob_base + 15, pr15)
                    out = pp * vp
                    if NB > 0: out += pr0 * b0
                    if NB > 1: out += pr1 * b1
                    if NB > 2: out += pr2 * b2
                    if NB > 3: out += pr3 * b3
                    if NB > 4: out += pr4 * b4
                    if NB > 5: out += pr5 * b5
                    if NB > 6: out += pr6 * b6
                    if NB > 7: out += pr7 * b7
                    if NB > 8: out += pr8 * b8
                    if NB > 9: out += pr9 * b9
                    if NB > 10: out += pr10 * b10
                    if NB > 11: out += pr11 * b11
                    if NB > 12: out += pr12 * b12
                    if NB > 13: out += pr13 * b13
                    if NB > 14: out += pr14 * b14
                    if NB > 15: out += pr15 * b15
                    if FUSE_LN:
                        rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                        if STORE_AUX:
                            tl.store(RSTD_M_ptr + row, rstd_m)
                        tl.store(Y_ptr + row * stride_yn + offs_d, (out * rstd_m) * ln_w, mask=mask_d)
                    else:
                        tl.store(Y_ptr + row * stride_yn + offs_d, out, mask=mask_d)
        else:
            row = pid * rows_per_cta
            row_end = tl.minimum(row + rows_per_cta, N)
            while row < row_end:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_P_ptr + row, rstd_p)
                vp = p_raw * rstd_p
                lp = tl.sum(vp * q, axis=0)
                m_max = lp
                b_off = row * stride_bn + offs_d
                if NB > 0: b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l0 = tl.sum(b0 * q, axis=0); m_max = tl.maximum(m_max, l0)
                if NB > 1: b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l1 = tl.sum(b1 * q, axis=0); m_max = tl.maximum(m_max, l1)
                if NB > 2: b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l2 = tl.sum(b2 * q, axis=0); m_max = tl.maximum(m_max, l2)
                if NB > 3: b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l3 = tl.sum(b3 * q, axis=0); m_max = tl.maximum(m_max, l3)
                if NB > 4: b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l4 = tl.sum(b4 * q, axis=0); m_max = tl.maximum(m_max, l4)
                if NB > 5: b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l5 = tl.sum(b5 * q, axis=0); m_max = tl.maximum(m_max, l5)
                if NB > 6: b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l6 = tl.sum(b6 * q, axis=0); m_max = tl.maximum(m_max, l6)
                if NB > 7: b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l7 = tl.sum(b7 * q, axis=0); m_max = tl.maximum(m_max, l7)
                if NB > 8: b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l8 = tl.sum(b8 * q, axis=0); m_max = tl.maximum(m_max, l8)
                if NB > 9: b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l9 = tl.sum(b9 * q, axis=0); m_max = tl.maximum(m_max, l9)
                if NB > 10: b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l10 = tl.sum(b10 * q, axis=0); m_max = tl.maximum(m_max, l10)
                if NB > 11: b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l11 = tl.sum(b11 * q, axis=0); m_max = tl.maximum(m_max, l11)
                if NB > 12: b12 = tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l12 = tl.sum(b12 * q, axis=0); m_max = tl.maximum(m_max, l12)
                if NB > 13: b13 = tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l13 = tl.sum(b13 * q, axis=0); m_max = tl.maximum(m_max, l13)
                if NB > 14: b14 = tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l14 = tl.sum(b14 * q, axis=0); m_max = tl.maximum(m_max, l14)
                if NB > 15: b15 = tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l15 = tl.sum(b15 * q, axis=0); m_max = tl.maximum(m_max, l15)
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
                if NB > 0: pr0 = e0 * inv_den
                if NB > 1: pr1 = e1 * inv_den
                if NB > 2: pr2 = e2 * inv_den
                if NB > 3: pr3 = e3 * inv_den
                if NB > 4: pr4 = e4 * inv_den
                if NB > 5: pr5 = e5 * inv_den
                if NB > 6: pr6 = e6 * inv_den
                if NB > 7: pr7 = e7 * inv_den
                if NB > 8: pr8 = e8 * inv_den
                if NB > 9: pr9 = e9 * inv_den
                if NB > 10: pr10 = e10 * inv_den
                if NB > 11: pr11 = e11 * inv_den
                if NB > 12: pr12 = e12 * inv_den
                if NB > 13: pr13 = e13 * inv_den
                if NB > 14: pr14 = e14 * inv_den
                if NB > 15: pr15 = e15 * inv_den
                if STORE_AUX:
                    prob_base = PROBS_ptr + row * stride_probn
                    tl.store(prob_base + NB, pp)
                    if NB > 0: tl.store(prob_base + 0, pr0)
                    if NB > 1: tl.store(prob_base + 1, pr1)
                    if NB > 2: tl.store(prob_base + 2, pr2)
                    if NB > 3: tl.store(prob_base + 3, pr3)
                    if NB > 4: tl.store(prob_base + 4, pr4)
                    if NB > 5: tl.store(prob_base + 5, pr5)
                    if NB > 6: tl.store(prob_base + 6, pr6)
                    if NB > 7: tl.store(prob_base + 7, pr7)
                    if NB > 8: tl.store(prob_base + 8, pr8)
                    if NB > 9: tl.store(prob_base + 9, pr9)
                    if NB > 10: tl.store(prob_base + 10, pr10)
                    if NB > 11: tl.store(prob_base + 11, pr11)
                    if NB > 12: tl.store(prob_base + 12, pr12)
                    if NB > 13: tl.store(prob_base + 13, pr13)
                    if NB > 14: tl.store(prob_base + 14, pr14)
                    if NB > 15: tl.store(prob_base + 15, pr15)
                out = pp * vp
                if NB > 0: out += pr0 * b0
                if NB > 1: out += pr1 * b1
                if NB > 2: out += pr2 * b2
                if NB > 3: out += pr3 * b3
                if NB > 4: out += pr4 * b4
                if NB > 5: out += pr5 * b5
                if NB > 6: out += pr6 * b6
                if NB > 7: out += pr7 * b7
                if NB > 8: out += pr8 * b8
                if NB > 9: out += pr9 * b9
                if NB > 10: out += pr10 * b10
                if NB > 11: out += pr11 * b11
                if NB > 12: out += pr12 * b12
                if NB > 13: out += pr13 * b13
                if NB > 14: out += pr14 * b14
                if NB > 15: out += pr15 * b15
                if FUSE_LN:
                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    if STORE_AUX:
                        tl.store(RSTD_M_ptr + row, rstd_m)
                    tl.store(Y_ptr + row * stride_yn + offs_d, (out * rstd_m) * ln_w, mask=mask_d)
                else:
                    tl.store(Y_ptr + row * stride_yn + offs_d, out, mask=mask_d)
                row += 1

    @triton.jit
    def _ar1_bwd_kernel(
        DY_ptr, P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        DP_ptr, DQW_PART_ptr,
        DB0_ptr, DB1_ptr, DB2_ptr, DB3_ptr, DB4_ptr, DB5_ptr, DB6_ptr, DB7_ptr,
        DB8_ptr, DB9_ptr, DB10_ptr, DB11_ptr, DB12_ptr, DB13_ptr, DB14_ptr, DB15_ptr,
        stride_dyn, stride_pn, stride_bn, stride_probn, stride_dpn, stride_dbn,
        N, rows_per_cta, D: tl.constexpr, scale,
        NB: tl.constexpr, FUSE_LN: tl.constexpr, STATIC_ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
        DPG_ptr, DYG_ptr, ACC_DB: tl.constexpr, ACC_DP: tl.constexpr, ACC_DY: tl.constexpr,
    ):
        pid = tl.program_id(0)
        EVEN_D: tl.constexpr = D == BLOCK_D
        if EVEN_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        else:
            offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        z_f = tl.zeros([BLOCK_D], dtype=tl.float32)
        s_probn = tl.cast(stride_probn, tl.int64)
        if STATIC_ROWS == 1:
            if pid >= N:
                return
            row_i64 = tl.cast(pid, tl.int64)
            off = row_i64 * D + offs_d
            p_raw = _ld1d(P_ptr, off, mask_d, EVEN_D).to(tl.float32)
            if NB > 0: b0 = _ld1d(B0_ptr, off, mask_d, EVEN_D)
            if NB > 1: b1 = _ld1d(B1_ptr, off, mask_d, EVEN_D)
            if NB > 2: b2 = _ld1d(B2_ptr, off, mask_d, EVEN_D)
            if NB > 3: b3 = _ld1d(B3_ptr, off, mask_d, EVEN_D)
            if NB > 4: b4 = _ld1d(B4_ptr, off, mask_d, EVEN_D)
            if NB > 5: b5 = _ld1d(B5_ptr, off, mask_d, EVEN_D)
            if NB > 6: b6 = _ld1d(B6_ptr, off, mask_d, EVEN_D)
            if NB > 7: b7 = _ld1d(B7_ptr, off, mask_d, EVEN_D)
            if NB > 8: b8 = _ld1d(B8_ptr, off, mask_d, EVEN_D)
            if NB > 9: b9 = _ld1d(B9_ptr, off, mask_d, EVEN_D)
            if NB > 10: b10 = _ld1d(B10_ptr, off, mask_d, EVEN_D)
            if NB > 11: b11 = _ld1d(B11_ptr, off, mask_d, EVEN_D)
            if NB > 12: b12 = _ld1d(B12_ptr, off, mask_d, EVEN_D)
            if NB > 13: b13 = _ld1d(B13_ptr, off, mask_d, EVEN_D)
            if NB > 14: b14 = _ld1d(B14_ptr, off, mask_d, EVEN_D)
            if NB > 15: b15 = _ld1d(B15_ptr, off, mask_d, EVEN_D)
            dy = _g8_ld_dy(DY_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
            rstd_p = tl.load(RSTD_P_ptr + row_i64).to(tl.float32)
            vp = p_raw * rstd_p
            prob_base = PROBS_ptr + row_i64 * s_probn
            pp = tl.load(prob_base + NB).to(tl.float32)
            if NB > 0: pr0 = tl.load(prob_base + 0).to(tl.float32)
            if NB > 1: pr1 = tl.load(prob_base + 1).to(tl.float32)
            if NB > 2: pr2 = tl.load(prob_base + 2).to(tl.float32)
            if NB > 3: pr3 = tl.load(prob_base + 3).to(tl.float32)
            if NB > 4: pr4 = tl.load(prob_base + 4).to(tl.float32)
            if NB > 5: pr5 = tl.load(prob_base + 5).to(tl.float32)
            if NB > 6: pr6 = tl.load(prob_base + 6).to(tl.float32)
            if NB > 7: pr7 = tl.load(prob_base + 7).to(tl.float32)
            if NB > 8: pr8 = tl.load(prob_base + 8).to(tl.float32)
            if NB > 9: pr9 = tl.load(prob_base + 9).to(tl.float32)
            if NB > 10: pr10 = tl.load(prob_base + 10).to(tl.float32)
            if NB > 11: pr11 = tl.load(prob_base + 11).to(tl.float32)
            if NB > 12: pr12 = tl.load(prob_base + 12).to(tl.float32)
            if NB > 13: pr13 = tl.load(prob_base + 13).to(tl.float32)
            if NB > 14: pr14 = tl.load(prob_base + 14).to(tl.float32)
            if NB > 15: pr15 = tl.load(prob_base + 15).to(tl.float32)
            if FUSE_LN:
                m_vec = pp * vp
                if NB > 0: m_vec += pr0 * b0.to(tl.float32)
                if NB > 1: m_vec += pr1 * b1.to(tl.float32)
                if NB > 2: m_vec += pr2 * b2.to(tl.float32)
                if NB > 3: m_vec += pr3 * b3.to(tl.float32)
                if NB > 4: m_vec += pr4 * b4.to(tl.float32)
                if NB > 5: m_vec += pr5 * b5.to(tl.float32)
                if NB > 6: m_vec += pr6 * b6.to(tl.float32)
                if NB > 7: m_vec += pr7 * b7.to(tl.float32)
                if NB > 8: m_vec += pr8 * b8.to(tl.float32)
                if NB > 9: m_vec += pr9 * b9.to(tl.float32)
                if NB > 10: m_vec += pr10 * b10.to(tl.float32)
                if NB > 11: m_vec += pr11 * b11.to(tl.float32)
                if NB > 12: m_vec += pr12 * b12.to(tl.float32)
                if NB > 13: m_vec += pr13 * b13.to(tl.float32)
                if NB > 14: m_vec += pr14 * b14.to(tl.float32)
                if NB > 15: m_vec += pr15 * b15.to(tl.float32)
                rstd_m = tl.load(RSTD_M_ptr + row_i64).to(tl.float32)
                m_hat = m_vec * rstd_m
                _st1d(DQW_PART_ptr, (row_i64 * 2 + 1) * D + offs_d, dy * m_hat, mask_d, EVEN_D)
                dy_w = dy * _ld1d_ca(W_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
                c_m = tl.sum(dy_w * m_hat, axis=0) * inv_d
                dm = rstd_m * (dy_w - c_m * m_hat)
            else:
                dm = dy
            if NB == 0:
                gp = tl.sum(dm * vp, axis=0)
            elif NB == 1:
                gp, g0 = _sum2_bwd(dm * vp, dm * b0.to(tl.float32))
            elif NB <= 3:
                t0 = dm * b0.to(tl.float32)
                t1 = (dm * b1.to(tl.float32)) if NB > 1 else z_f
                t2 = (dm * b2.to(tl.float32)) if NB > 2 else z_f
                gp, g0, g1, g2 = _sum4_bwd(dm * vp, t0, t1, t2)
            elif NB <= 7:
                t0 = dm * b0.to(tl.float32); t1 = dm * b1.to(tl.float32); t2 = dm * b2.to(tl.float32); t3 = dm * b3.to(tl.float32)
                t4 = (dm * b4.to(tl.float32)) if NB > 4 else z_f
                t5 = (dm * b5.to(tl.float32)) if NB > 5 else z_f
                t6 = (dm * b6.to(tl.float32)) if NB > 6 else z_f
                gp, g0, g1, g2, g3, g4, g5, g6 = _sum8_bwd(dm * vp, t0, t1, t2, t3, t4, t5, t6)
            else:
                t0 = dm * b0.to(tl.float32); t1 = dm * b1.to(tl.float32); t2 = dm * b2.to(tl.float32); t3 = dm * b3.to(tl.float32)
                t4 = dm * b4.to(tl.float32); t5 = dm * b5.to(tl.float32); t6 = dm * b6.to(tl.float32); t7 = dm * b7.to(tl.float32)
                t8 = (dm * b8.to(tl.float32)) if NB > 8 else z_f
                t9 = (dm * b9.to(tl.float32)) if NB > 9 else z_f
                t10 = (dm * b10.to(tl.float32)) if NB > 10 else z_f
                t11 = (dm * b11.to(tl.float32)) if NB > 11 else z_f
                t12 = (dm * b12.to(tl.float32)) if NB > 12 else z_f
                t13 = (dm * b13.to(tl.float32)) if NB > 13 else z_f
                t14 = (dm * b14.to(tl.float32)) if NB > 14 else z_f
                gp, g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14 = _sum16_bwd(
                    dm * vp, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14
                )
                if NB > 15:
                    g15 = tl.sum(dm * b15.to(tl.float32), axis=0)
            g_bar = pp * gp
            if NB > 0: g_bar += pr0 * g0
            if NB > 1: g_bar += pr1 * g1
            if NB > 2: g_bar += pr2 * g2
            if NB > 3: g_bar += pr3 * g3
            if NB > 4: g_bar += pr4 * g4
            if NB > 5: g_bar += pr5 * g5
            if NB > 6: g_bar += pr6 * g6
            if NB > 7: g_bar += pr7 * g7
            if NB > 8: g_bar += pr8 * g8
            if NB > 9: g_bar += pr9 * g9
            if NB > 10: g_bar += pr10 * g10
            if NB > 11: g_bar += pr11 * g11
            if NB > 12: g_bar += pr12 * g12
            if NB > 13: g_bar += pr13 * g13
            if NB > 14: g_bar += pr14 * g14
            if NB > 15: g_bar += pr15 * g15
            q_scaled = _ld1d_ca(Q_ptr, offs_d, mask_d, EVEN_D).to(tl.float32) * scale
            dlp = pp * (gp - g_bar)
            dq_row = dlp * vp
            if NB > 0: dl0 = pr0 * (g0 - g_bar); dq_row += dl0 * b0.to(tl.float32); _g8_st(DB0_ptr, off, pr0 * dm + dl0 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 1: dl1 = pr1 * (g1 - g_bar); dq_row += dl1 * b1.to(tl.float32); _g8_st(DB1_ptr, off, pr1 * dm + dl1 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 2: dl2 = pr2 * (g2 - g_bar); dq_row += dl2 * b2.to(tl.float32); _g8_st(DB2_ptr, off, pr2 * dm + dl2 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 3: dl3 = pr3 * (g3 - g_bar); dq_row += dl3 * b3.to(tl.float32); _g8_st(DB3_ptr, off, pr3 * dm + dl3 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 4: dl4 = pr4 * (g4 - g_bar); dq_row += dl4 * b4.to(tl.float32); _g8_st(DB4_ptr, off, pr4 * dm + dl4 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 5: dl5 = pr5 * (g5 - g_bar); dq_row += dl5 * b5.to(tl.float32); _g8_st(DB5_ptr, off, pr5 * dm + dl5 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 6: dl6 = pr6 * (g6 - g_bar); dq_row += dl6 * b6.to(tl.float32); _g8_st(DB6_ptr, off, pr6 * dm + dl6 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 7: dl7 = pr7 * (g7 - g_bar); dq_row += dl7 * b7.to(tl.float32); _g8_st(DB7_ptr, off, pr7 * dm + dl7 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 8: dl8 = pr8 * (g8 - g_bar); dq_row += dl8 * b8.to(tl.float32); _g8_st(DB8_ptr, off, pr8 * dm + dl8 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 9: dl9 = pr9 * (g9 - g_bar); dq_row += dl9 * b9.to(tl.float32); _g8_st(DB9_ptr, off, pr9 * dm + dl9 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 10: dl10 = pr10 * (g10 - g_bar); dq_row += dl10 * b10.to(tl.float32); _g8_st(DB10_ptr, off, pr10 * dm + dl10 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 11: dl11 = pr11 * (g11 - g_bar); dq_row += dl11 * b11.to(tl.float32); _g8_st(DB11_ptr, off, pr11 * dm + dl11 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 12: dl12 = pr12 * (g12 - g_bar); dq_row += dl12 * b12.to(tl.float32); _g8_st(DB12_ptr, off, pr12 * dm + dl12 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 13: dl13 = pr13 * (g13 - g_bar); dq_row += dl13 * b13.to(tl.float32); _g8_st(DB13_ptr, off, pr13 * dm + dl13 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 14: dl14 = pr14 * (g14 - g_bar); dq_row += dl14 * b14.to(tl.float32); _g8_st(DB14_ptr, off, pr14 * dm + dl14 * q_scaled, mask_d, ACC_DB, EVEN_D)
            if NB > 15: dl15 = pr15 * (g15 - g_bar); dq_row += dl15 * b15.to(tl.float32); _g8_st(DB15_ptr, off, pr15 * dm + dl15 * q_scaled, mask_d, ACC_DB, EVEN_D)
            dvp = pp * dm + dlp * q_scaled
            if ACC_DP == 2:
                dvp += _ld1d(DPG_ptr, off, mask_d, EVEN_D).to(tl.float32)
            c_p = tl.sum(dvp * vp, axis=0) * inv_d
            _g8_st_dp(DP_ptr, DPG_ptr, off, rstd_p * (dvp - c_p * vp), mask_d, ACC_DP == 1, EVEN_D)
            if FUSE_LN:
                _st1d(DQW_PART_ptr, (row_i64 * 2 + 0) * D + offs_d, dq_row * scale, mask_d, EVEN_D)
            else:
                _st1d(DQW_PART_ptr, row_i64 * D + offs_d, dq_row * scale, mask_d, EVEN_D)
        else:
            num_ctas = tl.num_programs(0)
            dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            if FUSE_LN:
                dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            row = pid
            while row < N:
                row_i64 = tl.cast(row, tl.int64)
                off = row_i64 * D + offs_d
                p_raw = _ld1d(P_ptr, off, mask_d, EVEN_D).to(tl.float32)
                if NB > 0: b0 = _ld1d(B0_ptr, off, mask_d, EVEN_D)
                if NB > 1: b1 = _ld1d(B1_ptr, off, mask_d, EVEN_D)
                if NB > 2: b2 = _ld1d(B2_ptr, off, mask_d, EVEN_D)
                if NB > 3: b3 = _ld1d(B3_ptr, off, mask_d, EVEN_D)
                if NB > 4: b4 = _ld1d(B4_ptr, off, mask_d, EVEN_D)
                if NB > 5: b5 = _ld1d(B5_ptr, off, mask_d, EVEN_D)
                if NB > 6: b6 = _ld1d(B6_ptr, off, mask_d, EVEN_D)
                if NB > 7: b7 = _ld1d(B7_ptr, off, mask_d, EVEN_D)
                if NB > 8: b8 = _ld1d(B8_ptr, off, mask_d, EVEN_D)
                if NB > 9: b9 = _ld1d(B9_ptr, off, mask_d, EVEN_D)
                if NB > 10: b10 = _ld1d(B10_ptr, off, mask_d, EVEN_D)
                if NB > 11: b11 = _ld1d(B11_ptr, off, mask_d, EVEN_D)
                if NB > 12: b12 = _ld1d(B12_ptr, off, mask_d, EVEN_D)
                if NB > 13: b13 = _ld1d(B13_ptr, off, mask_d, EVEN_D)
                if NB > 14: b14 = _ld1d(B14_ptr, off, mask_d, EVEN_D)
                if NB > 15: b15 = _ld1d(B15_ptr, off, mask_d, EVEN_D)
                dy = _g8_ld_dy(DY_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
                rstd_p = tl.load(RSTD_P_ptr + row_i64).to(tl.float32)
                vp = p_raw * rstd_p
                prob_base = PROBS_ptr + row_i64 * s_probn
                pp = tl.load(prob_base + NB).to(tl.float32)
                if NB > 0: pr0 = tl.load(prob_base + 0).to(tl.float32)
                if NB > 1: pr1 = tl.load(prob_base + 1).to(tl.float32)
                if NB > 2: pr2 = tl.load(prob_base + 2).to(tl.float32)
                if NB > 3: pr3 = tl.load(prob_base + 3).to(tl.float32)
                if NB > 4: pr4 = tl.load(prob_base + 4).to(tl.float32)
                if NB > 5: pr5 = tl.load(prob_base + 5).to(tl.float32)
                if NB > 6: pr6 = tl.load(prob_base + 6).to(tl.float32)
                if NB > 7: pr7 = tl.load(prob_base + 7).to(tl.float32)
                if NB > 8: pr8 = tl.load(prob_base + 8).to(tl.float32)
                if NB > 9: pr9 = tl.load(prob_base + 9).to(tl.float32)
                if NB > 10: pr10 = tl.load(prob_base + 10).to(tl.float32)
                if NB > 11: pr11 = tl.load(prob_base + 11).to(tl.float32)
                if NB > 12: pr12 = tl.load(prob_base + 12).to(tl.float32)
                if NB > 13: pr13 = tl.load(prob_base + 13).to(tl.float32)
                if NB > 14: pr14 = tl.load(prob_base + 14).to(tl.float32)
                if NB > 15: pr15 = tl.load(prob_base + 15).to(tl.float32)
                if FUSE_LN:
                    m_vec = pp * vp
                    if NB > 0: m_vec += pr0 * b0.to(tl.float32)
                    if NB > 1: m_vec += pr1 * b1.to(tl.float32)
                    if NB > 2: m_vec += pr2 * b2.to(tl.float32)
                    if NB > 3: m_vec += pr3 * b3.to(tl.float32)
                    if NB > 4: m_vec += pr4 * b4.to(tl.float32)
                    if NB > 5: m_vec += pr5 * b5.to(tl.float32)
                    if NB > 6: m_vec += pr6 * b6.to(tl.float32)
                    if NB > 7: m_vec += pr7 * b7.to(tl.float32)
                    if NB > 8: m_vec += pr8 * b8.to(tl.float32)
                    if NB > 9: m_vec += pr9 * b9.to(tl.float32)
                    if NB > 10: m_vec += pr10 * b10.to(tl.float32)
                    if NB > 11: m_vec += pr11 * b11.to(tl.float32)
                    if NB > 12: m_vec += pr12 * b12.to(tl.float32)
                    if NB > 13: m_vec += pr13 * b13.to(tl.float32)
                    if NB > 14: m_vec += pr14 * b14.to(tl.float32)
                    if NB > 15: m_vec += pr15 * b15.to(tl.float32)
                    rstd_m = tl.load(RSTD_M_ptr + row_i64).to(tl.float32)
                    m_hat = m_vec * rstd_m
                    dw_acc += dy * m_hat
                    dy_w = dy * _ld1d_ca(W_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)
                    c_m = tl.sum(dy_w * m_hat, axis=0) * inv_d
                    dm = rstd_m * (dy_w - c_m * m_hat)
                else:
                    dm = dy
                if NB == 0:
                    gp = tl.sum(dm * vp, axis=0)
                elif NB == 1:
                    gp, g0 = _sum2_bwd(dm * vp, dm * b0.to(tl.float32))
                elif NB <= 3:
                    t0 = dm * b0.to(tl.float32)
                    t1 = (dm * b1.to(tl.float32)) if NB > 1 else z_f
                    t2 = (dm * b2.to(tl.float32)) if NB > 2 else z_f
                    gp, g0, g1, g2 = _sum4_bwd(dm * vp, t0, t1, t2)
                elif NB <= 7:
                    t0 = dm * b0.to(tl.float32); t1 = dm * b1.to(tl.float32); t2 = dm * b2.to(tl.float32); t3 = dm * b3.to(tl.float32)
                    t4 = (dm * b4.to(tl.float32)) if NB > 4 else z_f
                    t5 = (dm * b5.to(tl.float32)) if NB > 5 else z_f
                    t6 = (dm * b6.to(tl.float32)) if NB > 6 else z_f
                    gp, g0, g1, g2, g3, g4, g5, g6 = _sum8_bwd(dm * vp, t0, t1, t2, t3, t4, t5, t6)
                else:
                    t0 = dm * b0.to(tl.float32); t1 = dm * b1.to(tl.float32); t2 = dm * b2.to(tl.float32); t3 = dm * b3.to(tl.float32)
                    t4 = dm * b4.to(tl.float32); t5 = dm * b5.to(tl.float32); t6 = dm * b6.to(tl.float32); t7 = dm * b7.to(tl.float32)
                    t8 = (dm * b8.to(tl.float32)) if NB > 8 else z_f
                    t9 = (dm * b9.to(tl.float32)) if NB > 9 else z_f
                    t10 = (dm * b10.to(tl.float32)) if NB > 10 else z_f
                    t11 = (dm * b11.to(tl.float32)) if NB > 11 else z_f
                    t12 = (dm * b12.to(tl.float32)) if NB > 12 else z_f
                    t13 = (dm * b13.to(tl.float32)) if NB > 13 else z_f
                    t14 = (dm * b14.to(tl.float32)) if NB > 14 else z_f
                    gp, g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14 = _sum16_bwd(
                        dm * vp, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14
                    )
                    if NB > 15:
                        g15 = tl.sum(dm * b15.to(tl.float32), axis=0)
                g_bar = pp * gp
                if NB > 0: g_bar += pr0 * g0
                if NB > 1: g_bar += pr1 * g1
                if NB > 2: g_bar += pr2 * g2
                if NB > 3: g_bar += pr3 * g3
                if NB > 4: g_bar += pr4 * g4
                if NB > 5: g_bar += pr5 * g5
                if NB > 6: g_bar += pr6 * g6
                if NB > 7: g_bar += pr7 * g7
                if NB > 8: g_bar += pr8 * g8
                if NB > 9: g_bar += pr9 * g9
                if NB > 10: g_bar += pr10 * g10
                if NB > 11: g_bar += pr11 * g11
                if NB > 12: g_bar += pr12 * g12
                if NB > 13: g_bar += pr13 * g13
                if NB > 14: g_bar += pr14 * g14
                if NB > 15: g_bar += pr15 * g15
                q_scaled = _ld1d_ca(Q_ptr, offs_d, mask_d, EVEN_D).to(tl.float32) * scale
                dlp = pp * (gp - g_bar)
                dq_acc += dlp * vp
                if NB > 0: dl0 = pr0 * (g0 - g_bar); dq_acc += dl0 * b0.to(tl.float32); _g8_st(DB0_ptr, off, pr0 * dm + dl0 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 1: dl1 = pr1 * (g1 - g_bar); dq_acc += dl1 * b1.to(tl.float32); _g8_st(DB1_ptr, off, pr1 * dm + dl1 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 2: dl2 = pr2 * (g2 - g_bar); dq_acc += dl2 * b2.to(tl.float32); _g8_st(DB2_ptr, off, pr2 * dm + dl2 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 3: dl3 = pr3 * (g3 - g_bar); dq_acc += dl3 * b3.to(tl.float32); _g8_st(DB3_ptr, off, pr3 * dm + dl3 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 4: dl4 = pr4 * (g4 - g_bar); dq_acc += dl4 * b4.to(tl.float32); _g8_st(DB4_ptr, off, pr4 * dm + dl4 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 5: dl5 = pr5 * (g5 - g_bar); dq_acc += dl5 * b5.to(tl.float32); _g8_st(DB5_ptr, off, pr5 * dm + dl5 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 6: dl6 = pr6 * (g6 - g_bar); dq_acc += dl6 * b6.to(tl.float32); _g8_st(DB6_ptr, off, pr6 * dm + dl6 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 7: dl7 = pr7 * (g7 - g_bar); dq_acc += dl7 * b7.to(tl.float32); _g8_st(DB7_ptr, off, pr7 * dm + dl7 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 8: dl8 = pr8 * (g8 - g_bar); dq_acc += dl8 * b8.to(tl.float32); _g8_st(DB8_ptr, off, pr8 * dm + dl8 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 9: dl9 = pr9 * (g9 - g_bar); dq_acc += dl9 * b9.to(tl.float32); _g8_st(DB9_ptr, off, pr9 * dm + dl9 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 10: dl10 = pr10 * (g10 - g_bar); dq_acc += dl10 * b10.to(tl.float32); _g8_st(DB10_ptr, off, pr10 * dm + dl10 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 11: dl11 = pr11 * (g11 - g_bar); dq_acc += dl11 * b11.to(tl.float32); _g8_st(DB11_ptr, off, pr11 * dm + dl11 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 12: dl12 = pr12 * (g12 - g_bar); dq_acc += dl12 * b12.to(tl.float32); _g8_st(DB12_ptr, off, pr12 * dm + dl12 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 13: dl13 = pr13 * (g13 - g_bar); dq_acc += dl13 * b13.to(tl.float32); _g8_st(DB13_ptr, off, pr13 * dm + dl13 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 14: dl14 = pr14 * (g14 - g_bar); dq_acc += dl14 * b14.to(tl.float32); _g8_st(DB14_ptr, off, pr14 * dm + dl14 * q_scaled, mask_d, ACC_DB, EVEN_D)
                if NB > 15: dl15 = pr15 * (g15 - g_bar); dq_acc += dl15 * b15.to(tl.float32); _g8_st(DB15_ptr, off, pr15 * dm + dl15 * q_scaled, mask_d, ACC_DB, EVEN_D)
                dvp = pp * dm + dlp * q_scaled
                if ACC_DP == 2:
                    dvp += _ld1d(DPG_ptr, off, mask_d, EVEN_D).to(tl.float32)
                c_p = tl.sum(dvp * vp, axis=0) * inv_d
                _g8_st_dp(DP_ptr, DPG_ptr, off, rstd_p * (dvp - c_p * vp), mask_d, ACC_DP == 1, EVEN_D)
                row += num_ctas
            pid_i64 = tl.cast(pid, tl.int64)
            if FUSE_LN:
                _st1d(DQW_PART_ptr, (pid_i64 * 2 + 0) * D + offs_d, dq_acc * scale, mask_d, EVEN_D)
                _st1d(DQW_PART_ptr, (pid_i64 * 2 + 1) * D + offs_d, dw_acc, mask_d, EVEN_D)
            else:
                _st1d(DQW_PART_ptr, pid_i64 * D + offs_d, dq_acc * scale, mask_d, EVEN_D)

    @triton.jit
    def _ar3_fwd_kernel(
        P_ptr, Q_ptr, W0_ptr, W1_ptr, W2_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y0_ptr, Y1_ptr, Y2_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_yn, stride_probn,
        N, rows_per_cta, D: tl.constexpr, scale, eps,
        NB: tl.constexpr, FUSE_LN: tl.constexpr, STORE_AUX: tl.constexpr,
        STATIC_ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        nb1 = NB + 1
        q0 = tl.load(Q_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        q1 = tl.load(Q_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        q2 = tl.load(Q_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            w0 = tl.load(W0_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w1 = tl.load(W1_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w2 = tl.load(W2_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if STATIC_ROWS > 0:
            for _ri in tl.static_range(STATIC_ROWS):
                row = pid * STATIC_ROWS + _ri
                if row < N:
                    p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                    if STORE_AUX:
                        tl.store(RSTD_P_ptr + row, rstd_p)
                    vp = p_raw * rstd_p
                    lp0 = tl.sum(vp * q0, axis=0); m0 = lp0
                    lp1 = tl.sum(vp * q1, axis=0); m1 = lp1
                    lp2 = tl.sum(vp * q2, axis=0); m2 = lp2
                    b_off = row * stride_bn + offs_d
                    if NB > 0: b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l0_0 = tl.sum(b0 * q0, axis=0); l0_1 = tl.sum(b0 * q1, axis=0); l0_2 = tl.sum(b0 * q2, axis=0); m0 = tl.maximum(m0, l0_0); m1 = tl.maximum(m1, l0_1); m2 = tl.maximum(m2, l0_2)
                    if NB > 1: b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l1_0 = tl.sum(b1 * q0, axis=0); l1_1 = tl.sum(b1 * q1, axis=0); l1_2 = tl.sum(b1 * q2, axis=0); m0 = tl.maximum(m0, l1_0); m1 = tl.maximum(m1, l1_1); m2 = tl.maximum(m2, l1_2)
                    if NB > 2: b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l2_0 = tl.sum(b2 * q0, axis=0); l2_1 = tl.sum(b2 * q1, axis=0); l2_2 = tl.sum(b2 * q2, axis=0); m0 = tl.maximum(m0, l2_0); m1 = tl.maximum(m1, l2_1); m2 = tl.maximum(m2, l2_2)
                    if NB > 3: b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l3_0 = tl.sum(b3 * q0, axis=0); l3_1 = tl.sum(b3 * q1, axis=0); l3_2 = tl.sum(b3 * q2, axis=0); m0 = tl.maximum(m0, l3_0); m1 = tl.maximum(m1, l3_1); m2 = tl.maximum(m2, l3_2)
                    if NB > 4: b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l4_0 = tl.sum(b4 * q0, axis=0); l4_1 = tl.sum(b4 * q1, axis=0); l4_2 = tl.sum(b4 * q2, axis=0); m0 = tl.maximum(m0, l4_0); m1 = tl.maximum(m1, l4_1); m2 = tl.maximum(m2, l4_2)
                    if NB > 5: b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l5_0 = tl.sum(b5 * q0, axis=0); l5_1 = tl.sum(b5 * q1, axis=0); l5_2 = tl.sum(b5 * q2, axis=0); m0 = tl.maximum(m0, l5_0); m1 = tl.maximum(m1, l5_1); m2 = tl.maximum(m2, l5_2)
                    if NB > 6: b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l6_0 = tl.sum(b6 * q0, axis=0); l6_1 = tl.sum(b6 * q1, axis=0); l6_2 = tl.sum(b6 * q2, axis=0); m0 = tl.maximum(m0, l6_0); m1 = tl.maximum(m1, l6_1); m2 = tl.maximum(m2, l6_2)
                    if NB > 7: b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l7_0 = tl.sum(b7 * q0, axis=0); l7_1 = tl.sum(b7 * q1, axis=0); l7_2 = tl.sum(b7 * q2, axis=0); m0 = tl.maximum(m0, l7_0); m1 = tl.maximum(m1, l7_1); m2 = tl.maximum(m2, l7_2)
                    if NB > 8: b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l8_0 = tl.sum(b8 * q0, axis=0); l8_1 = tl.sum(b8 * q1, axis=0); l8_2 = tl.sum(b8 * q2, axis=0); m0 = tl.maximum(m0, l8_0); m1 = tl.maximum(m1, l8_1); m2 = tl.maximum(m2, l8_2)
                    if NB > 9: b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l9_0 = tl.sum(b9 * q0, axis=0); l9_1 = tl.sum(b9 * q1, axis=0); l9_2 = tl.sum(b9 * q2, axis=0); m0 = tl.maximum(m0, l9_0); m1 = tl.maximum(m1, l9_1); m2 = tl.maximum(m2, l9_2)
                    if NB > 10: b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l10_0 = tl.sum(b10 * q0, axis=0); l10_1 = tl.sum(b10 * q1, axis=0); l10_2 = tl.sum(b10 * q2, axis=0); m0 = tl.maximum(m0, l10_0); m1 = tl.maximum(m1, l10_1); m2 = tl.maximum(m2, l10_2)
                    if NB > 11: b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l11_0 = tl.sum(b11 * q0, axis=0); l11_1 = tl.sum(b11 * q1, axis=0); l11_2 = tl.sum(b11 * q2, axis=0); m0 = tl.maximum(m0, l11_0); m1 = tl.maximum(m1, l11_1); m2 = tl.maximum(m2, l11_2)
                    if NB > 12: b12 = tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l12_0 = tl.sum(b12 * q0, axis=0); l12_1 = tl.sum(b12 * q1, axis=0); l12_2 = tl.sum(b12 * q2, axis=0); m0 = tl.maximum(m0, l12_0); m1 = tl.maximum(m1, l12_1); m2 = tl.maximum(m2, l12_2)
                    if NB > 13: b13 = tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l13_0 = tl.sum(b13 * q0, axis=0); l13_1 = tl.sum(b13 * q1, axis=0); l13_2 = tl.sum(b13 * q2, axis=0); m0 = tl.maximum(m0, l13_0); m1 = tl.maximum(m1, l13_1); m2 = tl.maximum(m2, l13_2)
                    if NB > 14: b14 = tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l14_0 = tl.sum(b14 * q0, axis=0); l14_1 = tl.sum(b14 * q1, axis=0); l14_2 = tl.sum(b14 * q2, axis=0); m0 = tl.maximum(m0, l14_0); m1 = tl.maximum(m1, l14_1); m2 = tl.maximum(m2, l14_2)
                    if NB > 15: b15 = tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l15_0 = tl.sum(b15 * q0, axis=0); l15_1 = tl.sum(b15 * q1, axis=0); l15_2 = tl.sum(b15 * q2, axis=0); m0 = tl.maximum(m0, l15_0); m1 = tl.maximum(m1, l15_1); m2 = tl.maximum(m2, l15_2)
                    ep0 = tl.exp(lp0 - m0); den0 = ep0
                    ep1 = tl.exp(lp1 - m1); den1 = ep1
                    ep2 = tl.exp(lp2 - m2); den2 = ep2
                    if NB > 0: e0_0 = tl.exp(l0_0 - m0); den0 += e0_0; e0_1 = tl.exp(l0_1 - m1); den1 += e0_1; e0_2 = tl.exp(l0_2 - m2); den2 += e0_2
                    if NB > 1: e1_0 = tl.exp(l1_0 - m0); den0 += e1_0; e1_1 = tl.exp(l1_1 - m1); den1 += e1_1; e1_2 = tl.exp(l1_2 - m2); den2 += e1_2
                    if NB > 2: e2_0 = tl.exp(l2_0 - m0); den0 += e2_0; e2_1 = tl.exp(l2_1 - m1); den1 += e2_1; e2_2 = tl.exp(l2_2 - m2); den2 += e2_2
                    if NB > 3: e3_0 = tl.exp(l3_0 - m0); den0 += e3_0; e3_1 = tl.exp(l3_1 - m1); den1 += e3_1; e3_2 = tl.exp(l3_2 - m2); den2 += e3_2
                    if NB > 4: e4_0 = tl.exp(l4_0 - m0); den0 += e4_0; e4_1 = tl.exp(l4_1 - m1); den1 += e4_1; e4_2 = tl.exp(l4_2 - m2); den2 += e4_2
                    if NB > 5: e5_0 = tl.exp(l5_0 - m0); den0 += e5_0; e5_1 = tl.exp(l5_1 - m1); den1 += e5_1; e5_2 = tl.exp(l5_2 - m2); den2 += e5_2
                    if NB > 6: e6_0 = tl.exp(l6_0 - m0); den0 += e6_0; e6_1 = tl.exp(l6_1 - m1); den1 += e6_1; e6_2 = tl.exp(l6_2 - m2); den2 += e6_2
                    if NB > 7: e7_0 = tl.exp(l7_0 - m0); den0 += e7_0; e7_1 = tl.exp(l7_1 - m1); den1 += e7_1; e7_2 = tl.exp(l7_2 - m2); den2 += e7_2
                    if NB > 8: e8_0 = tl.exp(l8_0 - m0); den0 += e8_0; e8_1 = tl.exp(l8_1 - m1); den1 += e8_1; e8_2 = tl.exp(l8_2 - m2); den2 += e8_2
                    if NB > 9: e9_0 = tl.exp(l9_0 - m0); den0 += e9_0; e9_1 = tl.exp(l9_1 - m1); den1 += e9_1; e9_2 = tl.exp(l9_2 - m2); den2 += e9_2
                    if NB > 10: e10_0 = tl.exp(l10_0 - m0); den0 += e10_0; e10_1 = tl.exp(l10_1 - m1); den1 += e10_1; e10_2 = tl.exp(l10_2 - m2); den2 += e10_2
                    if NB > 11: e11_0 = tl.exp(l11_0 - m0); den0 += e11_0; e11_1 = tl.exp(l11_1 - m1); den1 += e11_1; e11_2 = tl.exp(l11_2 - m2); den2 += e11_2
                    if NB > 12: e12_0 = tl.exp(l12_0 - m0); den0 += e12_0; e12_1 = tl.exp(l12_1 - m1); den1 += e12_1; e12_2 = tl.exp(l12_2 - m2); den2 += e12_2
                    if NB > 13: e13_0 = tl.exp(l13_0 - m0); den0 += e13_0; e13_1 = tl.exp(l13_1 - m1); den1 += e13_1; e13_2 = tl.exp(l13_2 - m2); den2 += e13_2
                    if NB > 14: e14_0 = tl.exp(l14_0 - m0); den0 += e14_0; e14_1 = tl.exp(l14_1 - m1); den1 += e14_1; e14_2 = tl.exp(l14_2 - m2); den2 += e14_2
                    if NB > 15: e15_0 = tl.exp(l15_0 - m0); den0 += e15_0; e15_1 = tl.exp(l15_1 - m1); den1 += e15_1; e15_2 = tl.exp(l15_2 - m2); den2 += e15_2
                    id0 = 1.0 / den0; id1 = 1.0 / den1; id2 = 1.0 / den2
                    pp0 = ep0 * id0; pp1 = ep1 * id1; pp2 = ep2 * id2
                    if NB > 0: p0_0 = e0_0 * id0; p0_1 = e0_1 * id1; p0_2 = e0_2 * id2
                    if NB > 1: p1_0 = e1_0 * id0; p1_1 = e1_1 * id1; p1_2 = e1_2 * id2
                    if NB > 2: p2_0 = e2_0 * id0; p2_1 = e2_1 * id1; p2_2 = e2_2 * id2
                    if NB > 3: p3_0 = e3_0 * id0; p3_1 = e3_1 * id1; p3_2 = e3_2 * id2
                    if NB > 4: p4_0 = e4_0 * id0; p4_1 = e4_1 * id1; p4_2 = e4_2 * id2
                    if NB > 5: p5_0 = e5_0 * id0; p5_1 = e5_1 * id1; p5_2 = e5_2 * id2
                    if NB > 6: p6_0 = e6_0 * id0; p6_1 = e6_1 * id1; p6_2 = e6_2 * id2
                    if NB > 7: p7_0 = e7_0 * id0; p7_1 = e7_1 * id1; p7_2 = e7_2 * id2
                    if NB > 8: p8_0 = e8_0 * id0; p8_1 = e8_1 * id1; p8_2 = e8_2 * id2
                    if NB > 9: p9_0 = e9_0 * id0; p9_1 = e9_1 * id1; p9_2 = e9_2 * id2
                    if NB > 10: p10_0 = e10_0 * id0; p10_1 = e10_1 * id1; p10_2 = e10_2 * id2
                    if NB > 11: p11_0 = e11_0 * id0; p11_1 = e11_1 * id1; p11_2 = e11_2 * id2
                    if NB > 12: p12_0 = e12_0 * id0; p12_1 = e12_1 * id1; p12_2 = e12_2 * id2
                    if NB > 13: p13_0 = e13_0 * id0; p13_1 = e13_1 * id1; p13_2 = e13_2 * id2
                    if NB > 14: p14_0 = e14_0 * id0; p14_1 = e14_1 * id1; p14_2 = e14_2 * id2
                    if NB > 15: p15_0 = e15_0 * id0; p15_1 = e15_1 * id1; p15_2 = e15_2 * id2
                    if STORE_AUX:
                        pb0 = PROBS_ptr + row * stride_probn; pb1 = pb0 + nb1; pb2 = pb0 + 2 * nb1
                        tl.store(pb0 + NB, pp0); tl.store(pb1 + NB, pp1); tl.store(pb2 + NB, pp2)
                        if NB > 0: tl.store(pb0 + 0, p0_0); tl.store(pb1 + 0, p0_1); tl.store(pb2 + 0, p0_2)
                        if NB > 1: tl.store(pb0 + 1, p1_0); tl.store(pb1 + 1, p1_1); tl.store(pb2 + 1, p1_2)
                        if NB > 2: tl.store(pb0 + 2, p2_0); tl.store(pb1 + 2, p2_1); tl.store(pb2 + 2, p2_2)
                        if NB > 3: tl.store(pb0 + 3, p3_0); tl.store(pb1 + 3, p3_1); tl.store(pb2 + 3, p3_2)
                        if NB > 4: tl.store(pb0 + 4, p4_0); tl.store(pb1 + 4, p4_1); tl.store(pb2 + 4, p4_2)
                        if NB > 5: tl.store(pb0 + 5, p5_0); tl.store(pb1 + 5, p5_1); tl.store(pb2 + 5, p5_2)
                        if NB > 6: tl.store(pb0 + 6, p6_0); tl.store(pb1 + 6, p6_1); tl.store(pb2 + 6, p6_2)
                        if NB > 7: tl.store(pb0 + 7, p7_0); tl.store(pb1 + 7, p7_1); tl.store(pb2 + 7, p7_2)
                        if NB > 8: tl.store(pb0 + 8, p8_0); tl.store(pb1 + 8, p8_1); tl.store(pb2 + 8, p8_2)
                        if NB > 9: tl.store(pb0 + 9, p9_0); tl.store(pb1 + 9, p9_1); tl.store(pb2 + 9, p9_2)
                        if NB > 10: tl.store(pb0 + 10, p10_0); tl.store(pb1 + 10, p10_1); tl.store(pb2 + 10, p10_2)
                        if NB > 11: tl.store(pb0 + 11, p11_0); tl.store(pb1 + 11, p11_1); tl.store(pb2 + 11, p11_2)
                        if NB > 12: tl.store(pb0 + 12, p12_0); tl.store(pb1 + 12, p12_1); tl.store(pb2 + 12, p12_2)
                        if NB > 13: tl.store(pb0 + 13, p13_0); tl.store(pb1 + 13, p13_1); tl.store(pb2 + 13, p13_2)
                        if NB > 14: tl.store(pb0 + 14, p14_0); tl.store(pb1 + 14, p14_1); tl.store(pb2 + 14, p14_2)
                        if NB > 15: tl.store(pb0 + 15, p15_0); tl.store(pb1 + 15, p15_1); tl.store(pb2 + 15, p15_2)
                    out0 = pp0 * vp; out1 = pp1 * vp; out2 = pp2 * vp
                    if NB > 0: out0 += p0_0 * b0; out1 += p0_1 * b0; out2 += p0_2 * b0
                    if NB > 1: out0 += p1_0 * b1; out1 += p1_1 * b1; out2 += p1_2 * b1
                    if NB > 2: out0 += p2_0 * b2; out1 += p2_1 * b2; out2 += p2_2 * b2
                    if NB > 3: out0 += p3_0 * b3; out1 += p3_1 * b3; out2 += p3_2 * b3
                    if NB > 4: out0 += p4_0 * b4; out1 += p4_1 * b4; out2 += p4_2 * b4
                    if NB > 5: out0 += p5_0 * b5; out1 += p5_1 * b5; out2 += p5_2 * b5
                    if NB > 6: out0 += p6_0 * b6; out1 += p6_1 * b6; out2 += p6_2 * b6
                    if NB > 7: out0 += p7_0 * b7; out1 += p7_1 * b7; out2 += p7_2 * b7
                    if NB > 8: out0 += p8_0 * b8; out1 += p8_1 * b8; out2 += p8_2 * b8
                    if NB > 9: out0 += p9_0 * b9; out1 += p9_1 * b9; out2 += p9_2 * b9
                    if NB > 10: out0 += p10_0 * b10; out1 += p10_1 * b10; out2 += p10_2 * b10
                    if NB > 11: out0 += p11_0 * b11; out1 += p11_1 * b11; out2 += p11_2 * b11
                    if NB > 12: out0 += p12_0 * b12; out1 += p12_1 * b12; out2 += p12_2 * b12
                    if NB > 13: out0 += p13_0 * b13; out1 += p13_1 * b13; out2 += p13_2 * b13
                    if NB > 14: out0 += p14_0 * b14; out1 += p14_1 * b14; out2 += p14_2 * b14
                    if NB > 15: out0 += p15_0 * b15; out1 += p15_1 * b15; out2 += p15_2 * b15
                    y_off = row * stride_yn + offs_d
                    if FUSE_LN:
                        rm0 = tl.rsqrt(tl.sum(out0 * out0, axis=0) * inv_d + eps)
                        rm1 = tl.rsqrt(tl.sum(out1 * out1, axis=0) * inv_d + eps)
                        rm2 = tl.rsqrt(tl.sum(out2 * out2, axis=0) * inv_d + eps)
                        if STORE_AUX:
                            rm_base = RSTD_M_ptr + row * 3
                            tl.store(rm_base + 0, rm0); tl.store(rm_base + 1, rm1); tl.store(rm_base + 2, rm2)
                        tl.store(Y0_ptr + y_off, (out0 * rm0) * w0, mask=mask_d)
                        tl.store(Y1_ptr + y_off, (out1 * rm1) * w1, mask=mask_d)
                        tl.store(Y2_ptr + y_off, (out2 * rm2) * w2, mask=mask_d)
                    else:
                        tl.store(Y0_ptr + y_off, out0, mask=mask_d)
                        tl.store(Y1_ptr + y_off, out1, mask=mask_d)
                        tl.store(Y2_ptr + y_off, out2, mask=mask_d)
        else:
            row = pid * rows_per_cta
            row_end = tl.minimum(row + rows_per_cta, N)
            while row < row_end:
                p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_P_ptr + row, rstd_p)
                vp = p_raw * rstd_p
                lp0 = tl.sum(vp * q0, axis=0); m0 = lp0
                lp1 = tl.sum(vp * q1, axis=0); m1 = lp1
                lp2 = tl.sum(vp * q2, axis=0); m2 = lp2
                b_off = row * stride_bn + offs_d
                if NB > 0: b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l0_0 = tl.sum(b0 * q0, axis=0); l0_1 = tl.sum(b0 * q1, axis=0); l0_2 = tl.sum(b0 * q2, axis=0); m0 = tl.maximum(m0, l0_0); m1 = tl.maximum(m1, l0_1); m2 = tl.maximum(m2, l0_2)
                if NB > 1: b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l1_0 = tl.sum(b1 * q0, axis=0); l1_1 = tl.sum(b1 * q1, axis=0); l1_2 = tl.sum(b1 * q2, axis=0); m0 = tl.maximum(m0, l1_0); m1 = tl.maximum(m1, l1_1); m2 = tl.maximum(m2, l1_2)
                if NB > 2: b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l2_0 = tl.sum(b2 * q0, axis=0); l2_1 = tl.sum(b2 * q1, axis=0); l2_2 = tl.sum(b2 * q2, axis=0); m0 = tl.maximum(m0, l2_0); m1 = tl.maximum(m1, l2_1); m2 = tl.maximum(m2, l2_2)
                if NB > 3: b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l3_0 = tl.sum(b3 * q0, axis=0); l3_1 = tl.sum(b3 * q1, axis=0); l3_2 = tl.sum(b3 * q2, axis=0); m0 = tl.maximum(m0, l3_0); m1 = tl.maximum(m1, l3_1); m2 = tl.maximum(m2, l3_2)
                if NB > 4: b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l4_0 = tl.sum(b4 * q0, axis=0); l4_1 = tl.sum(b4 * q1, axis=0); l4_2 = tl.sum(b4 * q2, axis=0); m0 = tl.maximum(m0, l4_0); m1 = tl.maximum(m1, l4_1); m2 = tl.maximum(m2, l4_2)
                if NB > 5: b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l5_0 = tl.sum(b5 * q0, axis=0); l5_1 = tl.sum(b5 * q1, axis=0); l5_2 = tl.sum(b5 * q2, axis=0); m0 = tl.maximum(m0, l5_0); m1 = tl.maximum(m1, l5_1); m2 = tl.maximum(m2, l5_2)
                if NB > 6: b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l6_0 = tl.sum(b6 * q0, axis=0); l6_1 = tl.sum(b6 * q1, axis=0); l6_2 = tl.sum(b6 * q2, axis=0); m0 = tl.maximum(m0, l6_0); m1 = tl.maximum(m1, l6_1); m2 = tl.maximum(m2, l6_2)
                if NB > 7: b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l7_0 = tl.sum(b7 * q0, axis=0); l7_1 = tl.sum(b7 * q1, axis=0); l7_2 = tl.sum(b7 * q2, axis=0); m0 = tl.maximum(m0, l7_0); m1 = tl.maximum(m1, l7_1); m2 = tl.maximum(m2, l7_2)
                if NB > 8: b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l8_0 = tl.sum(b8 * q0, axis=0); l8_1 = tl.sum(b8 * q1, axis=0); l8_2 = tl.sum(b8 * q2, axis=0); m0 = tl.maximum(m0, l8_0); m1 = tl.maximum(m1, l8_1); m2 = tl.maximum(m2, l8_2)
                if NB > 9: b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l9_0 = tl.sum(b9 * q0, axis=0); l9_1 = tl.sum(b9 * q1, axis=0); l9_2 = tl.sum(b9 * q2, axis=0); m0 = tl.maximum(m0, l9_0); m1 = tl.maximum(m1, l9_1); m2 = tl.maximum(m2, l9_2)
                if NB > 10: b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l10_0 = tl.sum(b10 * q0, axis=0); l10_1 = tl.sum(b10 * q1, axis=0); l10_2 = tl.sum(b10 * q2, axis=0); m0 = tl.maximum(m0, l10_0); m1 = tl.maximum(m1, l10_1); m2 = tl.maximum(m2, l10_2)
                if NB > 11: b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l11_0 = tl.sum(b11 * q0, axis=0); l11_1 = tl.sum(b11 * q1, axis=0); l11_2 = tl.sum(b11 * q2, axis=0); m0 = tl.maximum(m0, l11_0); m1 = tl.maximum(m1, l11_1); m2 = tl.maximum(m2, l11_2)
                if NB > 12: b12 = tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l12_0 = tl.sum(b12 * q0, axis=0); l12_1 = tl.sum(b12 * q1, axis=0); l12_2 = tl.sum(b12 * q2, axis=0); m0 = tl.maximum(m0, l12_0); m1 = tl.maximum(m1, l12_1); m2 = tl.maximum(m2, l12_2)
                if NB > 13: b13 = tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l13_0 = tl.sum(b13 * q0, axis=0); l13_1 = tl.sum(b13 * q1, axis=0); l13_2 = tl.sum(b13 * q2, axis=0); m0 = tl.maximum(m0, l13_0); m1 = tl.maximum(m1, l13_1); m2 = tl.maximum(m2, l13_2)
                if NB > 14: b14 = tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l14_0 = tl.sum(b14 * q0, axis=0); l14_1 = tl.sum(b14 * q1, axis=0); l14_2 = tl.sum(b14 * q2, axis=0); m0 = tl.maximum(m0, l14_0); m1 = tl.maximum(m1, l14_1); m2 = tl.maximum(m2, l14_2)
                if NB > 15: b15 = tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); l15_0 = tl.sum(b15 * q0, axis=0); l15_1 = tl.sum(b15 * q1, axis=0); l15_2 = tl.sum(b15 * q2, axis=0); m0 = tl.maximum(m0, l15_0); m1 = tl.maximum(m1, l15_1); m2 = tl.maximum(m2, l15_2)
                ep0 = tl.exp(lp0 - m0); den0 = ep0
                ep1 = tl.exp(lp1 - m1); den1 = ep1
                ep2 = tl.exp(lp2 - m2); den2 = ep2
                if NB > 0: e0_0 = tl.exp(l0_0 - m0); den0 += e0_0; e0_1 = tl.exp(l0_1 - m1); den1 += e0_1; e0_2 = tl.exp(l0_2 - m2); den2 += e0_2
                if NB > 1: e1_0 = tl.exp(l1_0 - m0); den0 += e1_0; e1_1 = tl.exp(l1_1 - m1); den1 += e1_1; e1_2 = tl.exp(l1_2 - m2); den2 += e1_2
                if NB > 2: e2_0 = tl.exp(l2_0 - m0); den0 += e2_0; e2_1 = tl.exp(l2_1 - m1); den1 += e2_1; e2_2 = tl.exp(l2_2 - m2); den2 += e2_2
                if NB > 3: e3_0 = tl.exp(l3_0 - m0); den0 += e3_0; e3_1 = tl.exp(l3_1 - m1); den1 += e3_1; e3_2 = tl.exp(l3_2 - m2); den2 += e3_2
                if NB > 4: e4_0 = tl.exp(l4_0 - m0); den0 += e4_0; e4_1 = tl.exp(l4_1 - m1); den1 += e4_1; e4_2 = tl.exp(l4_2 - m2); den2 += e4_2
                if NB > 5: e5_0 = tl.exp(l5_0 - m0); den0 += e5_0; e5_1 = tl.exp(l5_1 - m1); den1 += e5_1; e5_2 = tl.exp(l5_2 - m2); den2 += e5_2
                if NB > 6: e6_0 = tl.exp(l6_0 - m0); den0 += e6_0; e6_1 = tl.exp(l6_1 - m1); den1 += e6_1; e6_2 = tl.exp(l6_2 - m2); den2 += e6_2
                if NB > 7: e7_0 = tl.exp(l7_0 - m0); den0 += e7_0; e7_1 = tl.exp(l7_1 - m1); den1 += e7_1; e7_2 = tl.exp(l7_2 - m2); den2 += e7_2
                if NB > 8: e8_0 = tl.exp(l8_0 - m0); den0 += e8_0; e8_1 = tl.exp(l8_1 - m1); den1 += e8_1; e8_2 = tl.exp(l8_2 - m2); den2 += e8_2
                if NB > 9: e9_0 = tl.exp(l9_0 - m0); den0 += e9_0; e9_1 = tl.exp(l9_1 - m1); den1 += e9_1; e9_2 = tl.exp(l9_2 - m2); den2 += e9_2
                if NB > 10: e10_0 = tl.exp(l10_0 - m0); den0 += e10_0; e10_1 = tl.exp(l10_1 - m1); den1 += e10_1; e10_2 = tl.exp(l10_2 - m2); den2 += e10_2
                if NB > 11: e11_0 = tl.exp(l11_0 - m0); den0 += e11_0; e11_1 = tl.exp(l11_1 - m1); den1 += e11_1; e11_2 = tl.exp(l11_2 - m2); den2 += e11_2
                if NB > 12: e12_0 = tl.exp(l12_0 - m0); den0 += e12_0; e12_1 = tl.exp(l12_1 - m1); den1 += e12_1; e12_2 = tl.exp(l12_2 - m2); den2 += e12_2
                if NB > 13: e13_0 = tl.exp(l13_0 - m0); den0 += e13_0; e13_1 = tl.exp(l13_1 - m1); den1 += e13_1; e13_2 = tl.exp(l13_2 - m2); den2 += e13_2
                if NB > 14: e14_0 = tl.exp(l14_0 - m0); den0 += e14_0; e14_1 = tl.exp(l14_1 - m1); den1 += e14_1; e14_2 = tl.exp(l14_2 - m2); den2 += e14_2
                if NB > 15: e15_0 = tl.exp(l15_0 - m0); den0 += e15_0; e15_1 = tl.exp(l15_1 - m1); den1 += e15_1; e15_2 = tl.exp(l15_2 - m2); den2 += e15_2
                id0 = 1.0 / den0; id1 = 1.0 / den1; id2 = 1.0 / den2
                pp0 = ep0 * id0; pp1 = ep1 * id1; pp2 = ep2 * id2
                if NB > 0: p0_0 = e0_0 * id0; p0_1 = e0_1 * id1; p0_2 = e0_2 * id2
                if NB > 1: p1_0 = e1_0 * id0; p1_1 = e1_1 * id1; p1_2 = e1_2 * id2
                if NB > 2: p2_0 = e2_0 * id0; p2_1 = e2_1 * id1; p2_2 = e2_2 * id2
                if NB > 3: p3_0 = e3_0 * id0; p3_1 = e3_1 * id1; p3_2 = e3_2 * id2
                if NB > 4: p4_0 = e4_0 * id0; p4_1 = e4_1 * id1; p4_2 = e4_2 * id2
                if NB > 5: p5_0 = e5_0 * id0; p5_1 = e5_1 * id1; p5_2 = e5_2 * id2
                if NB > 6: p6_0 = e6_0 * id0; p6_1 = e6_1 * id1; p6_2 = e6_2 * id2
                if NB > 7: p7_0 = e7_0 * id0; p7_1 = e7_1 * id1; p7_2 = e7_2 * id2
                if NB > 8: p8_0 = e8_0 * id0; p8_1 = e8_1 * id1; p8_2 = e8_2 * id2
                if NB > 9: p9_0 = e9_0 * id0; p9_1 = e9_1 * id1; p9_2 = e9_2 * id2
                if NB > 10: p10_0 = e10_0 * id0; p10_1 = e10_1 * id1; p10_2 = e10_2 * id2
                if NB > 11: p11_0 = e11_0 * id0; p11_1 = e11_1 * id1; p11_2 = e11_2 * id2
                if NB > 12: p12_0 = e12_0 * id0; p12_1 = e12_1 * id1; p12_2 = e12_2 * id2
                if NB > 13: p13_0 = e13_0 * id0; p13_1 = e13_1 * id1; p13_2 = e13_2 * id2
                if NB > 14: p14_0 = e14_0 * id0; p14_1 = e14_1 * id1; p14_2 = e14_2 * id2
                if NB > 15: p15_0 = e15_0 * id0; p15_1 = e15_1 * id1; p15_2 = e15_2 * id2
                if STORE_AUX:
                    pb0 = PROBS_ptr + row * stride_probn; pb1 = pb0 + nb1; pb2 = pb0 + 2 * nb1
                    tl.store(pb0 + NB, pp0); tl.store(pb1 + NB, pp1); tl.store(pb2 + NB, pp2)
                    if NB > 0: tl.store(pb0 + 0, p0_0); tl.store(pb1 + 0, p0_1); tl.store(pb2 + 0, p0_2)
                    if NB > 1: tl.store(pb0 + 1, p1_0); tl.store(pb1 + 1, p1_1); tl.store(pb2 + 1, p1_2)
                    if NB > 2: tl.store(pb0 + 2, p2_0); tl.store(pb1 + 2, p2_1); tl.store(pb2 + 2, p2_2)
                    if NB > 3: tl.store(pb0 + 3, p3_0); tl.store(pb1 + 3, p3_1); tl.store(pb2 + 3, p3_2)
                    if NB > 4: tl.store(pb0 + 4, p4_0); tl.store(pb1 + 4, p4_1); tl.store(pb2 + 4, p4_2)
                    if NB > 5: tl.store(pb0 + 5, p5_0); tl.store(pb1 + 5, p5_1); tl.store(pb2 + 5, p5_2)
                    if NB > 6: tl.store(pb0 + 6, p6_0); tl.store(pb1 + 6, p6_1); tl.store(pb2 + 6, p6_2)
                    if NB > 7: tl.store(pb0 + 7, p7_0); tl.store(pb1 + 7, p7_1); tl.store(pb2 + 7, p7_2)
                    if NB > 8: tl.store(pb0 + 8, p8_0); tl.store(pb1 + 8, p8_1); tl.store(pb2 + 8, p8_2)
                    if NB > 9: tl.store(pb0 + 9, p9_0); tl.store(pb1 + 9, p9_1); tl.store(pb2 + 9, p9_2)
                    if NB > 10: tl.store(pb0 + 10, p10_0); tl.store(pb1 + 10, p10_1); tl.store(pb2 + 10, p10_2)
                    if NB > 11: tl.store(pb0 + 11, p11_0); tl.store(pb1 + 11, p11_1); tl.store(pb2 + 11, p11_2)
                    if NB > 12: tl.store(pb0 + 12, p12_0); tl.store(pb1 + 12, p12_1); tl.store(pb2 + 12, p12_2)
                    if NB > 13: tl.store(pb0 + 13, p13_0); tl.store(pb1 + 13, p13_1); tl.store(pb2 + 13, p13_2)
                    if NB > 14: tl.store(pb0 + 14, p14_0); tl.store(pb1 + 14, p14_1); tl.store(pb2 + 14, p14_2)
                    if NB > 15: tl.store(pb0 + 15, p15_0); tl.store(pb1 + 15, p15_1); tl.store(pb2 + 15, p15_2)
                out0 = pp0 * vp; out1 = pp1 * vp; out2 = pp2 * vp
                if NB > 0: out0 += p0_0 * b0; out1 += p0_1 * b0; out2 += p0_2 * b0
                if NB > 1: out0 += p1_0 * b1; out1 += p1_1 * b1; out2 += p1_2 * b1
                if NB > 2: out0 += p2_0 * b2; out1 += p2_1 * b2; out2 += p2_2 * b2
                if NB > 3: out0 += p3_0 * b3; out1 += p3_1 * b3; out2 += p3_2 * b3
                if NB > 4: out0 += p4_0 * b4; out1 += p4_1 * b4; out2 += p4_2 * b4
                if NB > 5: out0 += p5_0 * b5; out1 += p5_1 * b5; out2 += p5_2 * b5
                if NB > 6: out0 += p6_0 * b6; out1 += p6_1 * b6; out2 += p6_2 * b6
                if NB > 7: out0 += p7_0 * b7; out1 += p7_1 * b7; out2 += p7_2 * b7
                if NB > 8: out0 += p8_0 * b8; out1 += p8_1 * b8; out2 += p8_2 * b8
                if NB > 9: out0 += p9_0 * b9; out1 += p9_1 * b9; out2 += p9_2 * b9
                if NB > 10: out0 += p10_0 * b10; out1 += p10_1 * b10; out2 += p10_2 * b10
                if NB > 11: out0 += p11_0 * b11; out1 += p11_1 * b11; out2 += p11_2 * b11
                if NB > 12: out0 += p12_0 * b12; out1 += p12_1 * b12; out2 += p12_2 * b12
                if NB > 13: out0 += p13_0 * b13; out1 += p13_1 * b13; out2 += p13_2 * b13
                if NB > 14: out0 += p14_0 * b14; out1 += p14_1 * b14; out2 += p14_2 * b14
                if NB > 15: out0 += p15_0 * b15; out1 += p15_1 * b15; out2 += p15_2 * b15
                y_off = row * stride_yn + offs_d
                if FUSE_LN:
                    rm0 = tl.rsqrt(tl.sum(out0 * out0, axis=0) * inv_d + eps)
                    rm1 = tl.rsqrt(tl.sum(out1 * out1, axis=0) * inv_d + eps)
                    rm2 = tl.rsqrt(tl.sum(out2 * out2, axis=0) * inv_d + eps)
                    if STORE_AUX:
                        rm_base = RSTD_M_ptr + row * 3
                        tl.store(rm_base + 0, rm0); tl.store(rm_base + 1, rm1); tl.store(rm_base + 2, rm2)
                    tl.store(Y0_ptr + y_off, (out0 * rm0) * w0, mask=mask_d)
                    tl.store(Y1_ptr + y_off, (out1 * rm1) * w1, mask=mask_d)
                    tl.store(Y2_ptr + y_off, (out2 * rm2) * w2, mask=mask_d)
                else:
                    tl.store(Y0_ptr + y_off, out0, mask=mask_d)
                    tl.store(Y1_ptr + y_off, out1, mask=mask_d)
                    tl.store(Y2_ptr + y_off, out2, mask=mask_d)
                row += 1

    @triton.jit
    def _ar3_bwd_kernel(
        DY0_ptr, DY1_ptr, DY2_ptr,
        P_ptr, Q_ptr, W0_ptr, W1_ptr, W2_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        DP_ptr, DQW_PART_ptr,
        DB0_ptr, DB1_ptr, DB2_ptr, DB3_ptr, DB4_ptr, DB5_ptr, DB6_ptr, DB7_ptr,
        DB8_ptr, DB9_ptr, DB10_ptr, DB11_ptr, DB12_ptr, DB13_ptr, DB14_ptr, DB15_ptr,
        stride_dy0n, stride_dy1n, stride_dy2n,
        stride_pn, stride_bn, stride_probn, stride_dpn, stride_dbn,
        N, rows_per_cta, D: tl.constexpr, scale,
        NB: tl.constexpr, FUSE_LN: tl.constexpr, STATIC_ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
        DPG_ptr, DYG_ptr, ACC_DB: tl.constexpr, ACC_DP: tl.constexpr, ACC_DY: tl.constexpr,
    ):
        pid = tl.program_id(0)
        EVEN_D: tl.constexpr = D == BLOCK_D
        if EVEN_D:
            offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
        else:
            offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D
        z_f = tl.zeros([BLOCK_D], dtype=tl.float32)
        s_probn = tl.cast(stride_probn, tl.int64)
        n_red: tl.constexpr = 6 if FUSE_LN else 3
        nb1: tl.constexpr = NB + 1
        if STATIC_ROWS == 1:
            if pid >= N:
                return
            row_i64 = tl.cast(pid, tl.int64)
            off = row_i64 * D + offs_d
            base_out = row_i64 * n_red * D + offs_d
            p_raw = _ld1d(P_ptr, off, mask_d, EVEN_D).to(tl.float32)
            if NB > 0: b0 = _ld1d(B0_ptr, off, mask_d, EVEN_D)
            if NB > 1: b1 = _ld1d(B1_ptr, off, mask_d, EVEN_D)
            if NB > 2: b2 = _ld1d(B2_ptr, off, mask_d, EVEN_D)
            if NB > 3: b3 = _ld1d(B3_ptr, off, mask_d, EVEN_D)
            if NB > 4: b4 = _ld1d(B4_ptr, off, mask_d, EVEN_D)
            if NB > 5: b5 = _ld1d(B5_ptr, off, mask_d, EVEN_D)
            if NB > 6: b6 = _ld1d(B6_ptr, off, mask_d, EVEN_D)
            if NB > 7: b7 = _ld1d(B7_ptr, off, mask_d, EVEN_D)
            if NB > 8: b8 = _ld1d(B8_ptr, off, mask_d, EVEN_D)
            if NB > 9: b9 = _ld1d(B9_ptr, off, mask_d, EVEN_D)
            if NB > 10: b10 = _ld1d(B10_ptr, off, mask_d, EVEN_D)
            if NB > 11: b11 = _ld1d(B11_ptr, off, mask_d, EVEN_D)
            if NB > 12: b12 = _ld1d(B12_ptr, off, mask_d, EVEN_D)
            if NB > 13: b13 = _ld1d(B13_ptr, off, mask_d, EVEN_D)
            if NB > 14: b14 = _ld1d(B14_ptr, off, mask_d, EVEN_D)
            if NB > 15: b15 = _ld1d(B15_ptr, off, mask_d, EVEN_D)
            rstd_p = tl.load(RSTD_P_ptr + row_i64).to(tl.float32)
            vp = p_raw * rstd_p
            pb0 = PROBS_ptr + row_i64 * s_probn
            pb1 = pb0 + nb1
            pb2 = pb0 + 2 * nb1
            pp0 = tl.load(pb0 + NB).to(tl.float32); pp1 = tl.load(pb1 + NB).to(tl.float32); pp2 = tl.load(pb2 + NB).to(tl.float32)
            if NB > 0: p0_0 = tl.load(pb0 + 0).to(tl.float32); p0_1 = tl.load(pb1 + 0).to(tl.float32); p0_2 = tl.load(pb2 + 0).to(tl.float32)
            if NB > 1: p1_0 = tl.load(pb0 + 1).to(tl.float32); p1_1 = tl.load(pb1 + 1).to(tl.float32); p1_2 = tl.load(pb2 + 1).to(tl.float32)
            if NB > 2: p2_0 = tl.load(pb0 + 2).to(tl.float32); p2_1 = tl.load(pb1 + 2).to(tl.float32); p2_2 = tl.load(pb2 + 2).to(tl.float32)
            if NB > 3: p3_0 = tl.load(pb0 + 3).to(tl.float32); p3_1 = tl.load(pb1 + 3).to(tl.float32); p3_2 = tl.load(pb2 + 3).to(tl.float32)
            if NB > 4: p4_0 = tl.load(pb0 + 4).to(tl.float32); p4_1 = tl.load(pb1 + 4).to(tl.float32); p4_2 = tl.load(pb2 + 4).to(tl.float32)
            if NB > 5: p5_0 = tl.load(pb0 + 5).to(tl.float32); p5_1 = tl.load(pb1 + 5).to(tl.float32); p5_2 = tl.load(pb2 + 5).to(tl.float32)
            if NB > 6: p6_0 = tl.load(pb0 + 6).to(tl.float32); p6_1 = tl.load(pb1 + 6).to(tl.float32); p6_2 = tl.load(pb2 + 6).to(tl.float32)
            if NB > 7: p7_0 = tl.load(pb0 + 7).to(tl.float32); p7_1 = tl.load(pb1 + 7).to(tl.float32); p7_2 = tl.load(pb2 + 7).to(tl.float32)
            if NB > 8: p8_0 = tl.load(pb0 + 8).to(tl.float32); p8_1 = tl.load(pb1 + 8).to(tl.float32); p8_2 = tl.load(pb2 + 8).to(tl.float32)
            if NB > 9: p9_0 = tl.load(pb0 + 9).to(tl.float32); p9_1 = tl.load(pb1 + 9).to(tl.float32); p9_2 = tl.load(pb2 + 9).to(tl.float32)
            if NB > 10: p10_0 = tl.load(pb0 + 10).to(tl.float32); p10_1 = tl.load(pb1 + 10).to(tl.float32); p10_2 = tl.load(pb2 + 10).to(tl.float32)
            if NB > 11: p11_0 = tl.load(pb0 + 11).to(tl.float32); p11_1 = tl.load(pb1 + 11).to(tl.float32); p11_2 = tl.load(pb2 + 11).to(tl.float32)
            if NB > 12: p12_0 = tl.load(pb0 + 12).to(tl.float32); p12_1 = tl.load(pb1 + 12).to(tl.float32); p12_2 = tl.load(pb2 + 12).to(tl.float32)
            if NB > 13: p13_0 = tl.load(pb0 + 13).to(tl.float32); p13_1 = tl.load(pb1 + 13).to(tl.float32); p13_2 = tl.load(pb2 + 13).to(tl.float32)
            if NB > 14: p14_0 = tl.load(pb0 + 14).to(tl.float32); p14_1 = tl.load(pb1 + 14).to(tl.float32); p14_2 = tl.load(pb2 + 14).to(tl.float32)
            if NB > 15: p15_0 = tl.load(pb0 + 15).to(tl.float32); p15_1 = tl.load(pb1 + 15).to(tl.float32); p15_2 = tl.load(pb2 + 15).to(tl.float32)
            if FUSE_LN:
                m0 = pp0 * vp; m1 = pp1 * vp; m2 = pp2 * vp
                if NB > 0: bf = b0.to(tl.float32); m0 += p0_0 * bf; m1 += p0_1 * bf; m2 += p0_2 * bf
                if NB > 1: bf = b1.to(tl.float32); m0 += p1_0 * bf; m1 += p1_1 * bf; m2 += p1_2 * bf
                if NB > 2: bf = b2.to(tl.float32); m0 += p2_0 * bf; m1 += p2_1 * bf; m2 += p2_2 * bf
                if NB > 3: bf = b3.to(tl.float32); m0 += p3_0 * bf; m1 += p3_1 * bf; m2 += p3_2 * bf
                if NB > 4: bf = b4.to(tl.float32); m0 += p4_0 * bf; m1 += p4_1 * bf; m2 += p4_2 * bf
                if NB > 5: bf = b5.to(tl.float32); m0 += p5_0 * bf; m1 += p5_1 * bf; m2 += p5_2 * bf
                if NB > 6: bf = b6.to(tl.float32); m0 += p6_0 * bf; m1 += p6_1 * bf; m2 += p6_2 * bf
                if NB > 7: bf = b7.to(tl.float32); m0 += p7_0 * bf; m1 += p7_1 * bf; m2 += p7_2 * bf
                if NB > 8: bf = b8.to(tl.float32); m0 += p8_0 * bf; m1 += p8_1 * bf; m2 += p8_2 * bf
                if NB > 9: bf = b9.to(tl.float32); m0 += p9_0 * bf; m1 += p9_1 * bf; m2 += p9_2 * bf
                if NB > 10: bf = b10.to(tl.float32); m0 += p10_0 * bf; m1 += p10_1 * bf; m2 += p10_2 * bf
                if NB > 11: bf = b11.to(tl.float32); m0 += p11_0 * bf; m1 += p11_1 * bf; m2 += p11_2 * bf
                if NB > 12: bf = b12.to(tl.float32); m0 += p12_0 * bf; m1 += p12_1 * bf; m2 += p12_2 * bf
                if NB > 13: bf = b13.to(tl.float32); m0 += p13_0 * bf; m1 += p13_1 * bf; m2 += p13_2 * bf
                if NB > 14: bf = b14.to(tl.float32); m0 += p14_0 * bf; m1 += p14_1 * bf; m2 += p14_2 * bf
                if NB > 15: bf = b15.to(tl.float32); m0 += p15_0 * bf; m1 += p15_1 * bf; m2 += p15_2 * bf
                rm_base = RSTD_M_ptr + row_i64 * 3
                rm0 = tl.load(rm_base + 0).to(tl.float32)
                mh0 = m0 * rm0
                dy0 = _g8_ld_dy(DY0_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
                _st1d(DQW_PART_ptr, base_out + 3 * D, dy0 * mh0, mask_d, EVEN_D)
                dyw0 = dy0 * _ld1d_ca(W0_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)

                rm1 = tl.load(rm_base + 1).to(tl.float32)
                mh1 = m1 * rm1
                dy1 = _ld1d(DY1_ptr, off, mask_d, EVEN_D).to(tl.float32)
                _st1d(DQW_PART_ptr, base_out + 4 * D, dy1 * mh1, mask_d, EVEN_D)
                dyw1 = dy1 * _ld1d_ca(W1_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)

                rm2 = tl.load(rm_base + 2).to(tl.float32)
                mh2 = m2 * rm2
                dy2 = _ld1d(DY2_ptr, off, mask_d, EVEN_D).to(tl.float32)
                _st1d(DQW_PART_ptr, base_out + 5 * D, dy2 * mh2, mask_d, EVEN_D)
                dyw2 = dy2 * _ld1d_ca(W2_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)

                cm0, cm1, cm2, _ = _sum4_bwd(dyw0 * mh0, dyw1 * mh1, dyw2 * mh2, z_f)
                dm0 = rm0 * (dyw0 - (cm0 * inv_d) * mh0)
                dm1 = rm1 * (dyw1 - (cm1 * inv_d) * mh1)
                dm2 = rm2 * (dyw2 - (cm2 * inv_d) * mh2)
            else:
                dm0 = _g8_ld_dy(DY0_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
                dm1 = _ld1d(DY1_ptr, off, mask_d, EVEN_D).to(tl.float32)
                dm2 = _ld1d(DY2_ptr, off, mask_d, EVEN_D).to(tl.float32)
            if NB == 0:
                gp0, gp1, gp2, _ = _sum4_bwd(dm0 * vp, dm1 * vp, dm2 * vp, z_f)
            elif NB == 1:
                b0f = b0.to(tl.float32)
                gp0, gp1, gp2, g0_0, g0_1, g0_2, _, _ = _sum8_bwd(
                    dm0 * vp, dm1 * vp, dm2 * vp,
                    dm0 * b0f, dm1 * b0f, dm2 * b0f,
                    z_f, z_f,
                )
            else:
                b0f = b0.to(tl.float32)
                b1f = b1.to(tl.float32)
                b2f = b2.to(tl.float32) if NB > 2 else z_f
                b3f = b3.to(tl.float32) if NB > 3 else z_f
                (
                    gp0, gp1, gp2,
                    g0_0, g0_1, g0_2,
                    g1_0, g1_1, g1_2,
                    g2_0, g2_1, g2_2,
                    g3_0, g3_1, g3_2,
                    _,
                ) = _sum16_bwd(
                    dm0 * vp, dm1 * vp, dm2 * vp,
                    dm0 * b0f, dm1 * b0f, dm2 * b0f,
                    dm0 * b1f, dm1 * b1f, dm2 * b1f,
                    dm0 * b2f, dm1 * b2f, dm2 * b2f,
                    dm0 * b3f, dm1 * b3f, dm2 * b3f,
                    z_f,
                )
            if NB == 5:
                b4f = b4.to(tl.float32)
                g4_0, g4_1, g4_2, _ = _sum4_bwd(dm0 * b4f, dm1 * b4f, dm2 * b4f, z_f)
            elif NB == 6:
                b4f = b4.to(tl.float32)
                b5f = b5.to(tl.float32)
                g4_0, g4_1, g4_2, g5_0, g5_1, g5_2, _, _ = _sum8_bwd(
                    dm0 * b4f, dm1 * b4f, dm2 * b4f,
                    dm0 * b5f, dm1 * b5f, dm2 * b5f,
                    z_f, z_f,
                )
            elif NB > 6:
                b4f = b4.to(tl.float32)
                b5f = b5.to(tl.float32)
                b6f = b6.to(tl.float32)
                b7f = b7.to(tl.float32) if NB > 7 else z_f
                b8f = b8.to(tl.float32) if NB > 8 else z_f
                (
                    g4_0, g4_1, g4_2,
                    g5_0, g5_1, g5_2,
                    g6_0, g6_1, g6_2,
                    g7_0, g7_1, g7_2,
                    g8_0, g8_1, g8_2,
                    _,
                ) = _sum16_bwd(
                    dm0 * b4f, dm1 * b4f, dm2 * b4f,
                    dm0 * b5f, dm1 * b5f, dm2 * b5f,
                    dm0 * b6f, dm1 * b6f, dm2 * b6f,
                    dm0 * b7f, dm1 * b7f, dm2 * b7f,
                    dm0 * b8f, dm1 * b8f, dm2 * b8f,
                    z_f,
                )
            if NB > 9:
                b9f = b9.to(tl.float32)
                b10f = b10.to(tl.float32) if NB > 10 else z_f
                b11f = b11.to(tl.float32) if NB > 11 else z_f
                b12f = b12.to(tl.float32) if NB > 12 else z_f
                b13f = b13.to(tl.float32) if NB > 13 else z_f
                (
                    g9_0, g9_1, g9_2,
                    g10_0, g10_1, g10_2,
                    g11_0, g11_1, g11_2,
                    g12_0, g12_1, g12_2,
                    g13_0, g13_1, g13_2,
                    _,
                ) = _sum16_bwd(
                    dm0 * b9f, dm1 * b9f, dm2 * b9f,
                    dm0 * b10f, dm1 * b10f, dm2 * b10f,
                    dm0 * b11f, dm1 * b11f, dm2 * b11f,
                    dm0 * b12f, dm1 * b12f, dm2 * b12f,
                    dm0 * b13f, dm1 * b13f, dm2 * b13f,
                    z_f,
                )
            if NB > 14:
                b14f = b14.to(tl.float32)
                b15f = b15.to(tl.float32) if NB > 15 else z_f
                g14_0, g14_1, g14_2, g15_0, g15_1, g15_2, _, _ = _sum8_bwd(
                    dm0 * b14f, dm1 * b14f, dm2 * b14f,
                    dm0 * b15f, dm1 * b15f, dm2 * b15f,
                    z_f, z_f,
                )
            gb0 = pp0 * gp0; gb1 = pp1 * gp1; gb2 = pp2 * gp2
            if NB > 0: gb0 += p0_0 * g0_0; gb1 += p0_1 * g0_1; gb2 += p0_2 * g0_2
            if NB > 1: gb0 += p1_0 * g1_0; gb1 += p1_1 * g1_1; gb2 += p1_2 * g1_2
            if NB > 2: gb0 += p2_0 * g2_0; gb1 += p2_1 * g2_1; gb2 += p2_2 * g2_2
            if NB > 3: gb0 += p3_0 * g3_0; gb1 += p3_1 * g3_1; gb2 += p3_2 * g3_2
            if NB > 4: gb0 += p4_0 * g4_0; gb1 += p4_1 * g4_1; gb2 += p4_2 * g4_2
            if NB > 5: gb0 += p5_0 * g5_0; gb1 += p5_1 * g5_1; gb2 += p5_2 * g5_2
            if NB > 6: gb0 += p6_0 * g6_0; gb1 += p6_1 * g6_1; gb2 += p6_2 * g6_2
            if NB > 7: gb0 += p7_0 * g7_0; gb1 += p7_1 * g7_1; gb2 += p7_2 * g7_2
            if NB > 8: gb0 += p8_0 * g8_0; gb1 += p8_1 * g8_1; gb2 += p8_2 * g8_2
            if NB > 9: gb0 += p9_0 * g9_0; gb1 += p9_1 * g9_1; gb2 += p9_2 * g9_2
            if NB > 10: gb0 += p10_0 * g10_0; gb1 += p10_1 * g10_1; gb2 += p10_2 * g10_2
            if NB > 11: gb0 += p11_0 * g11_0; gb1 += p11_1 * g11_1; gb2 += p11_2 * g11_2
            if NB > 12: gb0 += p12_0 * g12_0; gb1 += p12_1 * g12_1; gb2 += p12_2 * g12_2
            if NB > 13: gb0 += p13_0 * g13_0; gb1 += p13_1 * g13_1; gb2 += p13_2 * g13_2
            if NB > 14: gb0 += p14_0 * g14_0; gb1 += p14_1 * g14_1; gb2 += p14_2 * g14_2
            if NB > 15: gb0 += p15_0 * g15_0; gb1 += p15_1 * g15_1; gb2 += p15_2 * g15_2
            q0_s = _ld1d_ca(Q_ptr, 0 * D + offs_d, mask_d, EVEN_D).to(tl.float32) * scale
            q1_s = _ld1d_ca(Q_ptr, 1 * D + offs_d, mask_d, EVEN_D).to(tl.float32) * scale
            q2_s = _ld1d_ca(Q_ptr, 2 * D + offs_d, mask_d, EVEN_D).to(tl.float32) * scale
            dlp0 = pp0 * (gp0 - gb0); dq0_r = dlp0 * vp
            dlp1 = pp1 * (gp1 - gb1); dq1_r = dlp1 * vp
            dlp2 = pp2 * (gp2 - gb2); dq2_r = dlp2 * vp
            if NB > 0: bf = b0.to(tl.float32); d0 = p0_0 * (g0_0 - gb0); d1 = p0_1 * (g0_1 - gb1); d2 = p0_2 * (g0_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB0_ptr, off, ((p0_0 * dm0 + d0 * q0_s) + (p0_1 * dm1 + d1 * q1_s)) + (p0_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 1: bf = b1.to(tl.float32); d0 = p1_0 * (g1_0 - gb0); d1 = p1_1 * (g1_1 - gb1); d2 = p1_2 * (g1_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB1_ptr, off, ((p1_0 * dm0 + d0 * q0_s) + (p1_1 * dm1 + d1 * q1_s)) + (p1_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 2: bf = b2.to(tl.float32); d0 = p2_0 * (g2_0 - gb0); d1 = p2_1 * (g2_1 - gb1); d2 = p2_2 * (g2_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB2_ptr, off, ((p2_0 * dm0 + d0 * q0_s) + (p2_1 * dm1 + d1 * q1_s)) + (p2_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 3: bf = b3.to(tl.float32); d0 = p3_0 * (g3_0 - gb0); d1 = p3_1 * (g3_1 - gb1); d2 = p3_2 * (g3_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB3_ptr, off, ((p3_0 * dm0 + d0 * q0_s) + (p3_1 * dm1 + d1 * q1_s)) + (p3_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 4: bf = b4.to(tl.float32); d0 = p4_0 * (g4_0 - gb0); d1 = p4_1 * (g4_1 - gb1); d2 = p4_2 * (g4_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB4_ptr, off, ((p4_0 * dm0 + d0 * q0_s) + (p4_1 * dm1 + d1 * q1_s)) + (p4_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 5: bf = b5.to(tl.float32); d0 = p5_0 * (g5_0 - gb0); d1 = p5_1 * (g5_1 - gb1); d2 = p5_2 * (g5_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB5_ptr, off, ((p5_0 * dm0 + d0 * q0_s) + (p5_1 * dm1 + d1 * q1_s)) + (p5_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 6: bf = b6.to(tl.float32); d0 = p6_0 * (g6_0 - gb0); d1 = p6_1 * (g6_1 - gb1); d2 = p6_2 * (g6_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB6_ptr, off, ((p6_0 * dm0 + d0 * q0_s) + (p6_1 * dm1 + d1 * q1_s)) + (p6_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 7: bf = b7.to(tl.float32); d0 = p7_0 * (g7_0 - gb0); d1 = p7_1 * (g7_1 - gb1); d2 = p7_2 * (g7_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB7_ptr, off, ((p7_0 * dm0 + d0 * q0_s) + (p7_1 * dm1 + d1 * q1_s)) + (p7_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 8: bf = b8.to(tl.float32); d0 = p8_0 * (g8_0 - gb0); d1 = p8_1 * (g8_1 - gb1); d2 = p8_2 * (g8_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB8_ptr, off, ((p8_0 * dm0 + d0 * q0_s) + (p8_1 * dm1 + d1 * q1_s)) + (p8_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 9: bf = b9.to(tl.float32); d0 = p9_0 * (g9_0 - gb0); d1 = p9_1 * (g9_1 - gb1); d2 = p9_2 * (g9_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB9_ptr, off, ((p9_0 * dm0 + d0 * q0_s) + (p9_1 * dm1 + d1 * q1_s)) + (p9_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 10: bf = b10.to(tl.float32); d0 = p10_0 * (g10_0 - gb0); d1 = p10_1 * (g10_1 - gb1); d2 = p10_2 * (g10_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB10_ptr, off, ((p10_0 * dm0 + d0 * q0_s) + (p10_1 * dm1 + d1 * q1_s)) + (p10_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 11: bf = b11.to(tl.float32); d0 = p11_0 * (g11_0 - gb0); d1 = p11_1 * (g11_1 - gb1); d2 = p11_2 * (g11_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB11_ptr, off, ((p11_0 * dm0 + d0 * q0_s) + (p11_1 * dm1 + d1 * q1_s)) + (p11_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 12: bf = b12.to(tl.float32); d0 = p12_0 * (g12_0 - gb0); d1 = p12_1 * (g12_1 - gb1); d2 = p12_2 * (g12_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB12_ptr, off, ((p12_0 * dm0 + d0 * q0_s) + (p12_1 * dm1 + d1 * q1_s)) + (p12_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 13: bf = b13.to(tl.float32); d0 = p13_0 * (g13_0 - gb0); d1 = p13_1 * (g13_1 - gb1); d2 = p13_2 * (g13_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB13_ptr, off, ((p13_0 * dm0 + d0 * q0_s) + (p13_1 * dm1 + d1 * q1_s)) + (p13_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 14: bf = b14.to(tl.float32); d0 = p14_0 * (g14_0 - gb0); d1 = p14_1 * (g14_1 - gb1); d2 = p14_2 * (g14_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB14_ptr, off, ((p14_0 * dm0 + d0 * q0_s) + (p14_1 * dm1 + d1 * q1_s)) + (p14_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            if NB > 15: bf = b15.to(tl.float32); d0 = p15_0 * (g15_0 - gb0); d1 = p15_1 * (g15_1 - gb1); d2 = p15_2 * (g15_2 - gb2); dq0_r += d0 * bf; dq1_r += d1 * bf; dq2_r += d2 * bf; _g8_st(DB15_ptr, off, ((p15_0 * dm0 + d0 * q0_s) + (p15_1 * dm1 + d1 * q1_s)) + (p15_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
            dvp = ((pp0 * dm0 + dlp0 * q0_s) + (pp1 * dm1 + dlp1 * q1_s)) + (pp2 * dm2 + dlp2 * q2_s)
            if ACC_DP == 2:
                dvp += _ld1d(DPG_ptr, off, mask_d, EVEN_D).to(tl.float32)
            c_p = tl.sum(dvp * vp, axis=0) * inv_d
            _g8_st_dp(DP_ptr, DPG_ptr, off, rstd_p * (dvp - c_p * vp), mask_d, ACC_DP == 1, EVEN_D)
            _st1d(DQW_PART_ptr, base_out + 0 * D, dq0_r * scale, mask_d, EVEN_D)
            _st1d(DQW_PART_ptr, base_out + 1 * D, dq1_r * scale, mask_d, EVEN_D)
            _st1d(DQW_PART_ptr, base_out + 2 * D, dq2_r * scale, mask_d, EVEN_D)
        else:
            num_ctas = tl.num_programs(0)
            dq0_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            dq1_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            dq2_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            if FUSE_LN:
                dw0_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
                dw1_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
                dw2_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            row = pid
            while row < N:
                row_i64 = tl.cast(row, tl.int64)
                off = row_i64 * D + offs_d
                p_raw = _ld1d(P_ptr, off, mask_d, EVEN_D).to(tl.float32)
                if NB > 0: b0 = _ld1d(B0_ptr, off, mask_d, EVEN_D)
                if NB > 1: b1 = _ld1d(B1_ptr, off, mask_d, EVEN_D)
                if NB > 2: b2 = _ld1d(B2_ptr, off, mask_d, EVEN_D)
                if NB > 3: b3 = _ld1d(B3_ptr, off, mask_d, EVEN_D)
                if NB > 4: b4 = _ld1d(B4_ptr, off, mask_d, EVEN_D)
                if NB > 5: b5 = _ld1d(B5_ptr, off, mask_d, EVEN_D)
                if NB > 6: b6 = _ld1d(B6_ptr, off, mask_d, EVEN_D)
                if NB > 7: b7 = _ld1d(B7_ptr, off, mask_d, EVEN_D)
                if NB > 8: b8 = _ld1d(B8_ptr, off, mask_d, EVEN_D)
                if NB > 9: b9 = _ld1d(B9_ptr, off, mask_d, EVEN_D)
                if NB > 10: b10 = _ld1d(B10_ptr, off, mask_d, EVEN_D)
                if NB > 11: b11 = _ld1d(B11_ptr, off, mask_d, EVEN_D)
                if NB > 12: b12 = _ld1d(B12_ptr, off, mask_d, EVEN_D)
                if NB > 13: b13 = _ld1d(B13_ptr, off, mask_d, EVEN_D)
                if NB > 14: b14 = _ld1d(B14_ptr, off, mask_d, EVEN_D)
                if NB > 15: b15 = _ld1d(B15_ptr, off, mask_d, EVEN_D)
                rstd_p = tl.load(RSTD_P_ptr + row_i64).to(tl.float32)
                vp = p_raw * rstd_p
                pb0 = PROBS_ptr + row_i64 * s_probn
                pb1 = pb0 + nb1
                pb2 = pb0 + 2 * nb1
                pp0 = tl.load(pb0 + NB).to(tl.float32); pp1 = tl.load(pb1 + NB).to(tl.float32); pp2 = tl.load(pb2 + NB).to(tl.float32)
                if NB > 0: p0_0 = tl.load(pb0 + 0).to(tl.float32); p0_1 = tl.load(pb1 + 0).to(tl.float32); p0_2 = tl.load(pb2 + 0).to(tl.float32)
                if NB > 1: p1_0 = tl.load(pb0 + 1).to(tl.float32); p1_1 = tl.load(pb1 + 1).to(tl.float32); p1_2 = tl.load(pb2 + 1).to(tl.float32)
                if NB > 2: p2_0 = tl.load(pb0 + 2).to(tl.float32); p2_1 = tl.load(pb1 + 2).to(tl.float32); p2_2 = tl.load(pb2 + 2).to(tl.float32)
                if NB > 3: p3_0 = tl.load(pb0 + 3).to(tl.float32); p3_1 = tl.load(pb1 + 3).to(tl.float32); p3_2 = tl.load(pb2 + 3).to(tl.float32)
                if NB > 4: p4_0 = tl.load(pb0 + 4).to(tl.float32); p4_1 = tl.load(pb1 + 4).to(tl.float32); p4_2 = tl.load(pb2 + 4).to(tl.float32)
                if NB > 5: p5_0 = tl.load(pb0 + 5).to(tl.float32); p5_1 = tl.load(pb1 + 5).to(tl.float32); p5_2 = tl.load(pb2 + 5).to(tl.float32)
                if NB > 6: p6_0 = tl.load(pb0 + 6).to(tl.float32); p6_1 = tl.load(pb1 + 6).to(tl.float32); p6_2 = tl.load(pb2 + 6).to(tl.float32)
                if NB > 7: p7_0 = tl.load(pb0 + 7).to(tl.float32); p7_1 = tl.load(pb1 + 7).to(tl.float32); p7_2 = tl.load(pb2 + 7).to(tl.float32)
                if NB > 8: p8_0 = tl.load(pb0 + 8).to(tl.float32); p8_1 = tl.load(pb1 + 8).to(tl.float32); p8_2 = tl.load(pb2 + 8).to(tl.float32)
                if NB > 9: p9_0 = tl.load(pb0 + 9).to(tl.float32); p9_1 = tl.load(pb1 + 9).to(tl.float32); p9_2 = tl.load(pb2 + 9).to(tl.float32)
                if NB > 10: p10_0 = tl.load(pb0 + 10).to(tl.float32); p10_1 = tl.load(pb1 + 10).to(tl.float32); p10_2 = tl.load(pb2 + 10).to(tl.float32)
                if NB > 11: p11_0 = tl.load(pb0 + 11).to(tl.float32); p11_1 = tl.load(pb1 + 11).to(tl.float32); p11_2 = tl.load(pb2 + 11).to(tl.float32)
                if NB > 12: p12_0 = tl.load(pb0 + 12).to(tl.float32); p12_1 = tl.load(pb1 + 12).to(tl.float32); p12_2 = tl.load(pb2 + 12).to(tl.float32)
                if NB > 13: p13_0 = tl.load(pb0 + 13).to(tl.float32); p13_1 = tl.load(pb1 + 13).to(tl.float32); p13_2 = tl.load(pb2 + 13).to(tl.float32)
                if NB > 14: p14_0 = tl.load(pb0 + 14).to(tl.float32); p14_1 = tl.load(pb1 + 14).to(tl.float32); p14_2 = tl.load(pb2 + 14).to(tl.float32)
                if NB > 15: p15_0 = tl.load(pb0 + 15).to(tl.float32); p15_1 = tl.load(pb1 + 15).to(tl.float32); p15_2 = tl.load(pb2 + 15).to(tl.float32)
                if FUSE_LN:
                    m0 = pp0 * vp; m1 = pp1 * vp; m2 = pp2 * vp
                    if NB > 0: bf = b0.to(tl.float32); m0 += p0_0 * bf; m1 += p0_1 * bf; m2 += p0_2 * bf
                    if NB > 1: bf = b1.to(tl.float32); m0 += p1_0 * bf; m1 += p1_1 * bf; m2 += p1_2 * bf
                    if NB > 2: bf = b2.to(tl.float32); m0 += p2_0 * bf; m1 += p2_1 * bf; m2 += p2_2 * bf
                    if NB > 3: bf = b3.to(tl.float32); m0 += p3_0 * bf; m1 += p3_1 * bf; m2 += p3_2 * bf
                    if NB > 4: bf = b4.to(tl.float32); m0 += p4_0 * bf; m1 += p4_1 * bf; m2 += p4_2 * bf
                    if NB > 5: bf = b5.to(tl.float32); m0 += p5_0 * bf; m1 += p5_1 * bf; m2 += p5_2 * bf
                    if NB > 6: bf = b6.to(tl.float32); m0 += p6_0 * bf; m1 += p6_1 * bf; m2 += p6_2 * bf
                    if NB > 7: bf = b7.to(tl.float32); m0 += p7_0 * bf; m1 += p7_1 * bf; m2 += p7_2 * bf
                    if NB > 8: bf = b8.to(tl.float32); m0 += p8_0 * bf; m1 += p8_1 * bf; m2 += p8_2 * bf
                    if NB > 9: bf = b9.to(tl.float32); m0 += p9_0 * bf; m1 += p9_1 * bf; m2 += p9_2 * bf
                    if NB > 10: bf = b10.to(tl.float32); m0 += p10_0 * bf; m1 += p10_1 * bf; m2 += p10_2 * bf
                    if NB > 11: bf = b11.to(tl.float32); m0 += p11_0 * bf; m1 += p11_1 * bf; m2 += p11_2 * bf
                    if NB > 12: bf = b12.to(tl.float32); m0 += p12_0 * bf; m1 += p12_1 * bf; m2 += p12_2 * bf
                    if NB > 13: bf = b13.to(tl.float32); m0 += p13_0 * bf; m1 += p13_1 * bf; m2 += p13_2 * bf
                    if NB > 14: bf = b14.to(tl.float32); m0 += p14_0 * bf; m1 += p14_1 * bf; m2 += p14_2 * bf
                    if NB > 15: bf = b15.to(tl.float32); m0 += p15_0 * bf; m1 += p15_1 * bf; m2 += p15_2 * bf
                    rm_base = RSTD_M_ptr + row_i64 * 3
                    rm0 = tl.load(rm_base + 0).to(tl.float32)
                    mh0 = m0 * rm0
                    dy0 = _g8_ld_dy(DY0_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
                    dw0_acc += dy0 * mh0
                    dyw0 = dy0 * _ld1d_ca(W0_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)

                    rm1 = tl.load(rm_base + 1).to(tl.float32)
                    mh1 = m1 * rm1
                    dy1 = _ld1d(DY1_ptr, off, mask_d, EVEN_D).to(tl.float32)
                    dw1_acc += dy1 * mh1
                    dyw1 = dy1 * _ld1d_ca(W1_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)

                    rm2 = tl.load(rm_base + 2).to(tl.float32)
                    mh2 = m2 * rm2
                    dy2 = _ld1d(DY2_ptr, off, mask_d, EVEN_D).to(tl.float32)
                    dw2_acc += dy2 * mh2
                    dyw2 = dy2 * _ld1d_ca(W2_ptr, offs_d, mask_d, EVEN_D).to(tl.float32)

                    cm0, cm1, cm2, _ = _sum4_bwd(dyw0 * mh0, dyw1 * mh1, dyw2 * mh2, z_f)
                    dm0 = rm0 * (dyw0 - (cm0 * inv_d) * mh0)
                    dm1 = rm1 * (dyw1 - (cm1 * inv_d) * mh1)
                    dm2 = rm2 * (dyw2 - (cm2 * inv_d) * mh2)
                else:
                    dm0 = _g8_ld_dy(DY0_ptr, DYG_ptr, off, mask_d, ACC_DY, EVEN_D)
                    dm1 = _ld1d(DY1_ptr, off, mask_d, EVEN_D).to(tl.float32)
                    dm2 = _ld1d(DY2_ptr, off, mask_d, EVEN_D).to(tl.float32)
                if NB == 0:
                    gp0, gp1, gp2, _ = _sum4_bwd(dm0 * vp, dm1 * vp, dm2 * vp, z_f)
                elif NB == 1:
                    b0f = b0.to(tl.float32)
                    gp0, gp1, gp2, g0_0, g0_1, g0_2, _, _ = _sum8_bwd(
                        dm0 * vp, dm1 * vp, dm2 * vp,
                        dm0 * b0f, dm1 * b0f, dm2 * b0f,
                        z_f, z_f,
                    )
                else:
                    b0f = b0.to(tl.float32)
                    b1f = b1.to(tl.float32)
                    b2f = b2.to(tl.float32) if NB > 2 else z_f
                    b3f = b3.to(tl.float32) if NB > 3 else z_f
                    (
                        gp0, gp1, gp2,
                        g0_0, g0_1, g0_2,
                        g1_0, g1_1, g1_2,
                        g2_0, g2_1, g2_2,
                        g3_0, g3_1, g3_2,
                        _,
                    ) = _sum16_bwd(
                        dm0 * vp, dm1 * vp, dm2 * vp,
                        dm0 * b0f, dm1 * b0f, dm2 * b0f,
                        dm0 * b1f, dm1 * b1f, dm2 * b1f,
                        dm0 * b2f, dm1 * b2f, dm2 * b2f,
                        dm0 * b3f, dm1 * b3f, dm2 * b3f,
                        z_f,
                    )
                if NB == 5:
                    b4f = b4.to(tl.float32)
                    g4_0, g4_1, g4_2, _ = _sum4_bwd(dm0 * b4f, dm1 * b4f, dm2 * b4f, z_f)
                elif NB == 6:
                    b4f = b4.to(tl.float32)
                    b5f = b5.to(tl.float32)
                    g4_0, g4_1, g4_2, g5_0, g5_1, g5_2, _, _ = _sum8_bwd(
                        dm0 * b4f, dm1 * b4f, dm2 * b4f,
                        dm0 * b5f, dm1 * b5f, dm2 * b5f,
                        z_f, z_f,
                    )
                elif NB > 6:
                    b4f = b4.to(tl.float32)
                    b5f = b5.to(tl.float32)
                    b6f = b6.to(tl.float32)
                    b7f = b7.to(tl.float32) if NB > 7 else z_f
                    b8f = b8.to(tl.float32) if NB > 8 else z_f
                    (
                        g4_0, g4_1, g4_2,
                        g5_0, g5_1, g5_2,
                        g6_0, g6_1, g6_2,
                        g7_0, g7_1, g7_2,
                        g8_0, g8_1, g8_2,
                        _,
                    ) = _sum16_bwd(
                        dm0 * b4f, dm1 * b4f, dm2 * b4f,
                        dm0 * b5f, dm1 * b5f, dm2 * b5f,
                        dm0 * b6f, dm1 * b6f, dm2 * b6f,
                        dm0 * b7f, dm1 * b7f, dm2 * b7f,
                        dm0 * b8f, dm1 * b8f, dm2 * b8f,
                        z_f,
                    )
                if NB > 9:
                    b9f = b9.to(tl.float32)
                    b10f = b10.to(tl.float32) if NB > 10 else z_f
                    b11f = b11.to(tl.float32) if NB > 11 else z_f
                    b12f = b12.to(tl.float32) if NB > 12 else z_f
                    b13f = b13.to(tl.float32) if NB > 13 else z_f
                    (
                        g9_0, g9_1, g9_2,
                        g10_0, g10_1, g10_2,
                        g11_0, g11_1, g11_2,
                        g12_0, g12_1, g12_2,
                        g13_0, g13_1, g13_2,
                        _,
                    ) = _sum16_bwd(
                        dm0 * b9f, dm1 * b9f, dm2 * b9f,
                        dm0 * b10f, dm1 * b10f, dm2 * b10f,
                        dm0 * b11f, dm1 * b11f, dm2 * b11f,
                        dm0 * b12f, dm1 * b12f, dm2 * b12f,
                        dm0 * b13f, dm1 * b13f, dm2 * b13f,
                        z_f,
                    )
                if NB > 14:
                    b14f = b14.to(tl.float32)
                    b15f = b15.to(tl.float32) if NB > 15 else z_f
                    g14_0, g14_1, g14_2, g15_0, g15_1, g15_2, _, _ = _sum8_bwd(
                        dm0 * b14f, dm1 * b14f, dm2 * b14f,
                        dm0 * b15f, dm1 * b15f, dm2 * b15f,
                        z_f, z_f,
                    )
                gb0 = pp0 * gp0; gb1 = pp1 * gp1; gb2 = pp2 * gp2
                if NB > 0: gb0 += p0_0 * g0_0; gb1 += p0_1 * g0_1; gb2 += p0_2 * g0_2
                if NB > 1: gb0 += p1_0 * g1_0; gb1 += p1_1 * g1_1; gb2 += p1_2 * g1_2
                if NB > 2: gb0 += p2_0 * g2_0; gb1 += p2_1 * g2_1; gb2 += p2_2 * g2_2
                if NB > 3: gb0 += p3_0 * g3_0; gb1 += p3_1 * g3_1; gb2 += p3_2 * g3_2
                if NB > 4: gb0 += p4_0 * g4_0; gb1 += p4_1 * g4_1; gb2 += p4_2 * g4_2
                if NB > 5: gb0 += p5_0 * g5_0; gb1 += p5_1 * g5_1; gb2 += p5_2 * g5_2
                if NB > 6: gb0 += p6_0 * g6_0; gb1 += p6_1 * g6_1; gb2 += p6_2 * g6_2
                if NB > 7: gb0 += p7_0 * g7_0; gb1 += p7_1 * g7_1; gb2 += p7_2 * g7_2
                if NB > 8: gb0 += p8_0 * g8_0; gb1 += p8_1 * g8_1; gb2 += p8_2 * g8_2
                if NB > 9: gb0 += p9_0 * g9_0; gb1 += p9_1 * g9_1; gb2 += p9_2 * g9_2
                if NB > 10: gb0 += p10_0 * g10_0; gb1 += p10_1 * g10_1; gb2 += p10_2 * g10_2
                if NB > 11: gb0 += p11_0 * g11_0; gb1 += p11_1 * g11_1; gb2 += p11_2 * g11_2
                if NB > 12: gb0 += p12_0 * g12_0; gb1 += p12_1 * g12_1; gb2 += p12_2 * g12_2
                if NB > 13: gb0 += p13_0 * g13_0; gb1 += p13_1 * g13_1; gb2 += p13_2 * g13_2
                if NB > 14: gb0 += p14_0 * g14_0; gb1 += p14_1 * g14_1; gb2 += p14_2 * g14_2
                if NB > 15: gb0 += p15_0 * g15_0; gb1 += p15_1 * g15_1; gb2 += p15_2 * g15_2
                q0_s = _ld1d_ca(Q_ptr, 0 * D + offs_d, mask_d, EVEN_D).to(tl.float32) * scale
                q1_s = _ld1d_ca(Q_ptr, 1 * D + offs_d, mask_d, EVEN_D).to(tl.float32) * scale
                q2_s = _ld1d_ca(Q_ptr, 2 * D + offs_d, mask_d, EVEN_D).to(tl.float32) * scale
                dlp0 = pp0 * (gp0 - gb0); dq0_acc += dlp0 * vp
                dlp1 = pp1 * (gp1 - gb1); dq1_acc += dlp1 * vp
                dlp2 = pp2 * (gp2 - gb2); dq2_acc += dlp2 * vp
                if NB > 0: bf = b0.to(tl.float32); d0 = p0_0 * (g0_0 - gb0); d1 = p0_1 * (g0_1 - gb1); d2 = p0_2 * (g0_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB0_ptr, off, ((p0_0 * dm0 + d0 * q0_s) + (p0_1 * dm1 + d1 * q1_s)) + (p0_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 1: bf = b1.to(tl.float32); d0 = p1_0 * (g1_0 - gb0); d1 = p1_1 * (g1_1 - gb1); d2 = p1_2 * (g1_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB1_ptr, off, ((p1_0 * dm0 + d0 * q0_s) + (p1_1 * dm1 + d1 * q1_s)) + (p1_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 2: bf = b2.to(tl.float32); d0 = p2_0 * (g2_0 - gb0); d1 = p2_1 * (g2_1 - gb1); d2 = p2_2 * (g2_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB2_ptr, off, ((p2_0 * dm0 + d0 * q0_s) + (p2_1 * dm1 + d1 * q1_s)) + (p2_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 3: bf = b3.to(tl.float32); d0 = p3_0 * (g3_0 - gb0); d1 = p3_1 * (g3_1 - gb1); d2 = p3_2 * (g3_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB3_ptr, off, ((p3_0 * dm0 + d0 * q0_s) + (p3_1 * dm1 + d1 * q1_s)) + (p3_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 4: bf = b4.to(tl.float32); d0 = p4_0 * (g4_0 - gb0); d1 = p4_1 * (g4_1 - gb1); d2 = p4_2 * (g4_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB4_ptr, off, ((p4_0 * dm0 + d0 * q0_s) + (p4_1 * dm1 + d1 * q1_s)) + (p4_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 5: bf = b5.to(tl.float32); d0 = p5_0 * (g5_0 - gb0); d1 = p5_1 * (g5_1 - gb1); d2 = p5_2 * (g5_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB5_ptr, off, ((p5_0 * dm0 + d0 * q0_s) + (p5_1 * dm1 + d1 * q1_s)) + (p5_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 6: bf = b6.to(tl.float32); d0 = p6_0 * (g6_0 - gb0); d1 = p6_1 * (g6_1 - gb1); d2 = p6_2 * (g6_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB6_ptr, off, ((p6_0 * dm0 + d0 * q0_s) + (p6_1 * dm1 + d1 * q1_s)) + (p6_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 7: bf = b7.to(tl.float32); d0 = p7_0 * (g7_0 - gb0); d1 = p7_1 * (g7_1 - gb1); d2 = p7_2 * (g7_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB7_ptr, off, ((p7_0 * dm0 + d0 * q0_s) + (p7_1 * dm1 + d1 * q1_s)) + (p7_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 8: bf = b8.to(tl.float32); d0 = p8_0 * (g8_0 - gb0); d1 = p8_1 * (g8_1 - gb1); d2 = p8_2 * (g8_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB8_ptr, off, ((p8_0 * dm0 + d0 * q0_s) + (p8_1 * dm1 + d1 * q1_s)) + (p8_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 9: bf = b9.to(tl.float32); d0 = p9_0 * (g9_0 - gb0); d1 = p9_1 * (g9_1 - gb1); d2 = p9_2 * (g9_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB9_ptr, off, ((p9_0 * dm0 + d0 * q0_s) + (p9_1 * dm1 + d1 * q1_s)) + (p9_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 10: bf = b10.to(tl.float32); d0 = p10_0 * (g10_0 - gb0); d1 = p10_1 * (g10_1 - gb1); d2 = p10_2 * (g10_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB10_ptr, off, ((p10_0 * dm0 + d0 * q0_s) + (p10_1 * dm1 + d1 * q1_s)) + (p10_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 11: bf = b11.to(tl.float32); d0 = p11_0 * (g11_0 - gb0); d1 = p11_1 * (g11_1 - gb1); d2 = p11_2 * (g11_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB11_ptr, off, ((p11_0 * dm0 + d0 * q0_s) + (p11_1 * dm1 + d1 * q1_s)) + (p11_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 12: bf = b12.to(tl.float32); d0 = p12_0 * (g12_0 - gb0); d1 = p12_1 * (g12_1 - gb1); d2 = p12_2 * (g12_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB12_ptr, off, ((p12_0 * dm0 + d0 * q0_s) + (p12_1 * dm1 + d1 * q1_s)) + (p12_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 13: bf = b13.to(tl.float32); d0 = p13_0 * (g13_0 - gb0); d1 = p13_1 * (g13_1 - gb1); d2 = p13_2 * (g13_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB13_ptr, off, ((p13_0 * dm0 + d0 * q0_s) + (p13_1 * dm1 + d1 * q1_s)) + (p13_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 14: bf = b14.to(tl.float32); d0 = p14_0 * (g14_0 - gb0); d1 = p14_1 * (g14_1 - gb1); d2 = p14_2 * (g14_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB14_ptr, off, ((p14_0 * dm0 + d0 * q0_s) + (p14_1 * dm1 + d1 * q1_s)) + (p14_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                if NB > 15: bf = b15.to(tl.float32); d0 = p15_0 * (g15_0 - gb0); d1 = p15_1 * (g15_1 - gb1); d2 = p15_2 * (g15_2 - gb2); dq0_acc += d0 * bf; dq1_acc += d1 * bf; dq2_acc += d2 * bf; _g8_st(DB15_ptr, off, ((p15_0 * dm0 + d0 * q0_s) + (p15_1 * dm1 + d1 * q1_s)) + (p15_2 * dm2 + d2 * q2_s), mask_d, ACC_DB, EVEN_D)
                dvp = ((pp0 * dm0 + dlp0 * q0_s) + (pp1 * dm1 + dlp1 * q1_s)) + (pp2 * dm2 + dlp2 * q2_s)
                if ACC_DP == 2:
                    dvp += _ld1d(DPG_ptr, off, mask_d, EVEN_D).to(tl.float32)
                c_p = tl.sum(dvp * vp, axis=0) * inv_d
                _g8_st_dp(DP_ptr, DPG_ptr, off, rstd_p * (dvp - c_p * vp), mask_d, ACC_DP == 1, EVEN_D)
                row += num_ctas
            base = tl.cast(pid, tl.int64) * n_red * D + offs_d
            _st1d(DQW_PART_ptr, base + 0 * D, dq0_acc * scale, mask_d, EVEN_D)
            _st1d(DQW_PART_ptr, base + 1 * D, dq1_acc * scale, mask_d, EVEN_D)
            _st1d(DQW_PART_ptr, base + 2 * D, dq2_acc * scale, mask_d, EVEN_D)
            if FUSE_LN:
                _st1d(DQW_PART_ptr, base + 3 * D, dw0_acc, mask_d, EVEN_D)
                _st1d(DQW_PART_ptr, base + 4 * D, dw1_acc, mask_d, EVEN_D)
                _st1d(DQW_PART_ptr, base + 5 * D, dw2_acc, mask_d, EVEN_D)

    @triton.jit
    def _ar_nq_fwd_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        stride_pn, stride_bn, stride_yq, stride_yn, stride_probq, stride_probn,
        N, rows_per_cta, D: tl.constexpr, scale, eps,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        STORE_AUX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_q = tl.cast(tl.program_id(1), tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        if FUSE_LN:
            ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row = pid_r * rows_per_cta
        row_end = tl.minimum(row + rows_per_cta, N)
        while row < row_end:
            p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
            if STORE_AUX and pid_q == 0:
                tl.store(RSTD_P_ptr + row, rstd_p)
            vp = p_raw * rstd_p
            lp = tl.sum(vp * q, axis=0)
            m_max = lp
            b_off = row * stride_bn + offs_d
            if NB > 0: l0 = tl.sum(tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l0)
            if NB > 1: l1 = tl.sum(tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l1)
            if NB > 2: l2 = tl.sum(tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l2)
            if NB > 3: l3 = tl.sum(tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l3)
            if NB > 4: l4 = tl.sum(tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l4)
            if NB > 5: l5 = tl.sum(tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l5)
            if NB > 6: l6 = tl.sum(tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l6)
            if NB > 7: l7 = tl.sum(tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l7)
            if NB > 8: l8 = tl.sum(tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l8)
            if NB > 9: l9 = tl.sum(tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l9)
            if NB > 10: l10 = tl.sum(tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l10)
            if NB > 11: l11 = tl.sum(tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l11)
            if NB > 12: l12 = tl.sum(tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l12)
            if NB > 13: l13 = tl.sum(tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l13)
            if NB > 14: l14 = tl.sum(tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l14)
            if NB > 15: l15 = tl.sum(tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32) * q, axis=0); m_max = tl.maximum(m_max, l15)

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
            if NB > 0: pr0 = e0 * inv_den
            if NB > 1: pr1 = e1 * inv_den
            if NB > 2: pr2 = e2 * inv_den
            if NB > 3: pr3 = e3 * inv_den
            if NB > 4: pr4 = e4 * inv_den
            if NB > 5: pr5 = e5 * inv_den
            if NB > 6: pr6 = e6 * inv_den
            if NB > 7: pr7 = e7 * inv_den
            if NB > 8: pr8 = e8 * inv_den
            if NB > 9: pr9 = e9 * inv_den
            if NB > 10: pr10 = e10 * inv_den
            if NB > 11: pr11 = e11 * inv_den
            if NB > 12: pr12 = e12 * inv_den
            if NB > 13: pr13 = e13 * inv_den
            if NB > 14: pr14 = e14 * inv_den
            if NB > 15: pr15 = e15 * inv_den

            if STORE_AUX:
                prob_base = PROBS_ptr + pid_q * stride_probq + row * stride_probn
                tl.store(prob_base + NB, pp)
                if NB > 0: tl.store(prob_base + 0, pr0)
                if NB > 1: tl.store(prob_base + 1, pr1)
                if NB > 2: tl.store(prob_base + 2, pr2)
                if NB > 3: tl.store(prob_base + 3, pr3)
                if NB > 4: tl.store(prob_base + 4, pr4)
                if NB > 5: tl.store(prob_base + 5, pr5)
                if NB > 6: tl.store(prob_base + 6, pr6)
                if NB > 7: tl.store(prob_base + 7, pr7)
                if NB > 8: tl.store(prob_base + 8, pr8)
                if NB > 9: tl.store(prob_base + 9, pr9)
                if NB > 10: tl.store(prob_base + 10, pr10)
                if NB > 11: tl.store(prob_base + 11, pr11)
                if NB > 12: tl.store(prob_base + 12, pr12)
                if NB > 13: tl.store(prob_base + 13, pr13)
                if NB > 14: tl.store(prob_base + 14, pr14)
                if NB > 15: tl.store(prob_base + 15, pr15)

            out = pp * vp
            if NB > 0: out += pr0 * tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 1: out += pr1 * tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 2: out += pr2 * tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 3: out += pr3 * tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 4: out += pr4 * tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 5: out += pr5 * tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 6: out += pr6 * tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 7: out += pr7 * tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 8: out += pr8 * tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 9: out += pr9 * tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 10: out += pr10 * tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 11: out += pr11 * tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 12: out += pr12 * tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 13: out += pr13 * tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 14: out += pr14 * tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
            if NB > 15: out += pr15 * tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)

            y_off = pid_q * stride_yq + row * stride_yn + offs_d
            if FUSE_LN:
                rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                if STORE_AUX:
                    tl.store(RSTD_M_ptr + pid_q * N + row, rstd_m)
                tl.store(Y_ptr + y_off, (out * rstd_m) * ln_w, mask=mask_d)
            else:
                tl.store(Y_ptr + y_off, out, mask=mask_d)
            row += 1

    @triton.jit
    def _ar_nq_bwd_kernel(
        DY_ptr, P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr, B6_ptr, B7_ptr,
        B8_ptr, B9_ptr, B10_ptr, B11_ptr, B12_ptr, B13_ptr, B14_ptr, B15_ptr,
        RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
        DP_PART_ptr, DQ_PART_ptr, DW_PART_ptr,
        DB0_PART_ptr, DB1_PART_ptr, DB2_PART_ptr, DB3_PART_ptr, DB4_PART_ptr, DB5_PART_ptr, DB6_PART_ptr, DB7_PART_ptr,
        DB8_PART_ptr, DB9_PART_ptr, DB10_PART_ptr, DB11_PART_ptr, DB12_PART_ptr, DB13_PART_ptr, DB14_PART_ptr, DB15_PART_ptr,
        stride_dyq, stride_dyn, stride_pn, stride_bn, stride_probq, stride_probn,
        stride_dpq, stride_dpn, stride_dbq, stride_dbn,
        N, rows_per_cta, D: tl.constexpr, NUM_R_CTAS, stride_rmq, scale,
        NB: tl.constexpr,
        FUSE_LN: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_q = tl.cast(tl.program_id(1), tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        q_scaled = tl.load(Q_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        if FUSE_LN:
            ln_w = tl.load(W_ptr + pid_q * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row = pid_r * rows_per_cta
        row_end = tl.minimum(row + rows_per_cta, N)
        while row < row_end:
            p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd_p = tl.load(RSTD_P_ptr + row).to(tl.float32)
            vp = p_raw * rstd_p
            dy = tl.load(DY_ptr + pid_q * stride_dyq + row * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)

            prob_base = PROBS_ptr + pid_q * stride_probq + row * stride_probn
            pp = tl.load(prob_base + NB).to(tl.float32)
            if NB > 0: pr0 = tl.load(prob_base + 0).to(tl.float32)
            if NB > 1: pr1 = tl.load(prob_base + 1).to(tl.float32)
            if NB > 2: pr2 = tl.load(prob_base + 2).to(tl.float32)
            if NB > 3: pr3 = tl.load(prob_base + 3).to(tl.float32)
            if NB > 4: pr4 = tl.load(prob_base + 4).to(tl.float32)
            if NB > 5: pr5 = tl.load(prob_base + 5).to(tl.float32)
            if NB > 6: pr6 = tl.load(prob_base + 6).to(tl.float32)
            if NB > 7: pr7 = tl.load(prob_base + 7).to(tl.float32)
            if NB > 8: pr8 = tl.load(prob_base + 8).to(tl.float32)
            if NB > 9: pr9 = tl.load(prob_base + 9).to(tl.float32)
            if NB > 10: pr10 = tl.load(prob_base + 10).to(tl.float32)
            if NB > 11: pr11 = tl.load(prob_base + 11).to(tl.float32)
            if NB > 12: pr12 = tl.load(prob_base + 12).to(tl.float32)
            if NB > 13: pr13 = tl.load(prob_base + 13).to(tl.float32)
            if NB > 14: pr14 = tl.load(prob_base + 14).to(tl.float32)
            if NB > 15: pr15 = tl.load(prob_base + 15).to(tl.float32)

            b_off = row * stride_bn + offs_d
            if FUSE_LN:
                m_vec = pp * vp
                if NB > 0: m_vec += pr0 * tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 1: m_vec += pr1 * tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 2: m_vec += pr2 * tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 3: m_vec += pr3 * tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 4: m_vec += pr4 * tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 5: m_vec += pr5 * tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 6: m_vec += pr6 * tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 7: m_vec += pr7 * tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 8: m_vec += pr8 * tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 9: m_vec += pr9 * tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 10: m_vec += pr10 * tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 11: m_vec += pr11 * tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 12: m_vec += pr12 * tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 13: m_vec += pr13 * tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 14: m_vec += pr14 * tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                if NB > 15: m_vec += pr15 * tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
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
            if NB > 0: g0 = tl.sum(dm * tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr0 * g0
            if NB > 1: g1 = tl.sum(dm * tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr1 * g1
            if NB > 2: g2 = tl.sum(dm * tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr2 * g2
            if NB > 3: g3 = tl.sum(dm * tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr3 * g3
            if NB > 4: g4 = tl.sum(dm * tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr4 * g4
            if NB > 5: g5 = tl.sum(dm * tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr5 * g5
            if NB > 6: g6 = tl.sum(dm * tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr6 * g6
            if NB > 7: g7 = tl.sum(dm * tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr7 * g7
            if NB > 8: g8 = tl.sum(dm * tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr8 * g8
            if NB > 9: g9 = tl.sum(dm * tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr9 * g9
            if NB > 10: g10 = tl.sum(dm * tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr10 * g10
            if NB > 11: g11 = tl.sum(dm * tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr11 * g11
            if NB > 12: g12 = tl.sum(dm * tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr12 * g12
            if NB > 13: g13 = tl.sum(dm * tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr13 * g13
            if NB > 14: g14 = tl.sum(dm * tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr14 * g14
            if NB > 15: g15 = tl.sum(dm * tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32), axis=0); g_bar += pr15 * g15

            dlp = pp * (gp - g_bar)
            dq_row = dlp * vp
            db_off = pid_q * stride_dbq + row * stride_dbn + offs_d
            if NB > 0: dl0 = pr0 * (g0 - g_bar); dq_row += dl0 * tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB0_PART_ptr + db_off, pr0 * dm + dl0 * q_scaled, mask=mask_d)
            if NB > 1: dl1 = pr1 * (g1 - g_bar); dq_row += dl1 * tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB1_PART_ptr + db_off, pr1 * dm + dl1 * q_scaled, mask=mask_d)
            if NB > 2: dl2 = pr2 * (g2 - g_bar); dq_row += dl2 * tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB2_PART_ptr + db_off, pr2 * dm + dl2 * q_scaled, mask=mask_d)
            if NB > 3: dl3 = pr3 * (g3 - g_bar); dq_row += dl3 * tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB3_PART_ptr + db_off, pr3 * dm + dl3 * q_scaled, mask=mask_d)
            if NB > 4: dl4 = pr4 * (g4 - g_bar); dq_row += dl4 * tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB4_PART_ptr + db_off, pr4 * dm + dl4 * q_scaled, mask=mask_d)
            if NB > 5: dl5 = pr5 * (g5 - g_bar); dq_row += dl5 * tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB5_PART_ptr + db_off, pr5 * dm + dl5 * q_scaled, mask=mask_d)
            if NB > 6: dl6 = pr6 * (g6 - g_bar); dq_row += dl6 * tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB6_PART_ptr + db_off, pr6 * dm + dl6 * q_scaled, mask=mask_d)
            if NB > 7: dl7 = pr7 * (g7 - g_bar); dq_row += dl7 * tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB7_PART_ptr + db_off, pr7 * dm + dl7 * q_scaled, mask=mask_d)
            if NB > 8: dl8 = pr8 * (g8 - g_bar); dq_row += dl8 * tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB8_PART_ptr + db_off, pr8 * dm + dl8 * q_scaled, mask=mask_d)
            if NB > 9: dl9 = pr9 * (g9 - g_bar); dq_row += dl9 * tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB9_PART_ptr + db_off, pr9 * dm + dl9 * q_scaled, mask=mask_d)
            if NB > 10: dl10 = pr10 * (g10 - g_bar); dq_row += dl10 * tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB10_PART_ptr + db_off, pr10 * dm + dl10 * q_scaled, mask=mask_d)
            if NB > 11: dl11 = pr11 * (g11 - g_bar); dq_row += dl11 * tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB11_PART_ptr + db_off, pr11 * dm + dl11 * q_scaled, mask=mask_d)
            if NB > 12: dl12 = pr12 * (g12 - g_bar); dq_row += dl12 * tl.load(B12_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB12_PART_ptr + db_off, pr12 * dm + dl12 * q_scaled, mask=mask_d)
            if NB > 13: dl13 = pr13 * (g13 - g_bar); dq_row += dl13 * tl.load(B13_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB13_PART_ptr + db_off, pr13 * dm + dl13 * q_scaled, mask=mask_d)
            if NB > 14: dl14 = pr14 * (g14 - g_bar); dq_row += dl14 * tl.load(B14_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB14_PART_ptr + db_off, pr14 * dm + dl14 * q_scaled, mask=mask_d)
            if NB > 15: dl15 = pr15 * (g15 - g_bar); dq_row += dl15 * tl.load(B15_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32); tl.store(DB15_PART_ptr + db_off, pr15 * dm + dl15 * q_scaled, mask=mask_d)

            dq_acc += dq_row * scale
            dvp = pp * dm + dlp * q_scaled
            c_p = tl.sum(dvp * vp, axis=0) * inv_d
            dp = rstd_p * (dvp - c_p * vp)
            tl.store(DP_PART_ptr + pid_q * stride_dpq + row * stride_dpn + offs_d, dp, mask=mask_d)
            row += 1

        part_idx = (pid_q * NUM_R_CTAS + pid_r) * D + offs_d
        tl.store(DQ_PART_ptr + part_idx, dq_acc, mask=mask_d)
        if FUSE_LN:
            tl.store(DW_PART_ptr + part_idx, dw_acc, mask=mask_d)


# ----------------------------------------------------------------------------- sr-71 G8: In-Kernel Gradient Accumulation
# Autograd sums the gradients of a multi-consumer activation with one aten::add_ per extra consumer (96 full
# [N, D] adds per v1_130m step). G8 moves these sums into the AttnRes backward kernels with the same order
# and rounding:
#   * g8_sink(normed_block): every AttnRes call that reads the block adds its db_k into one shared buffer
#     in place, in backward execution order, and returns None for it. The Sink returns the buffer.
#   * dp_tap: the other consumer of the AttnRes `partial` (the residual add or the boundary RMSNorm) stashes
#     its gradient g instead of returning it, and the AttnRes backward writes dp_total = g + dp.
#   * dy_tap: the o_gate consumer of q_in stashes its gradient and the AttnRes backward adds it to dy on load.
# The backward always runs the other consumer before the AttnRes call (it is later in forward and the AttnRes
# dy depends on it). If a tap holds no gradient, the plain path runs.
class G8Tap:
    __slots__ = ("g", "armed")

    def __init__(self):
        self.g = None
        self.armed = False


class _G8Acc:
    __slots__ = ("buf",)

    def __init__(self):
        self.buf = None


class _G8SinkFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, acc: _G8Acc):
        ctx.acc = acc
        ctx.set_materialize_grads(False)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g: torch.Tensor | None):
        buf, ctx.acc.buf = ctx.acc.buf, None
        if g is None:
            return buf, None
        return (g if buf is None else buf + g), None


class _G8TapFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tap: G8Tap):
        ctx.tap = tap
        ctx.set_materialize_grads(False)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g: torch.Tensor | None):
        ctx.tap.g = g
        return None, None


def g8_sink(x: torch.Tensor) -> torch.Tensor:
    if not (torch.is_grad_enabled() and x.requires_grad):
        return x
    acc = _G8Acc()
    y = _G8SinkFn.apply(x, acc)
    y._g8_acc = acc
    return y


def g8_tap(x: torch.Tensor, tap: G8Tap | None) -> torch.Tensor:
    if tap is None or not tap.armed:
        return x
    return _G8TapFn.apply(x, tap)


def _g8_arg(dp_tap, dy_tap):
    return (dp_tap, dy_tap) if (dp_tap is not None or dy_tap is not None) else None


def _g8_save(ctx, g8, blocks) -> None:
    accs = [getattr(b, "_g8_acc", None) for b in blocks]
    ctx.g8_accs = accs if any(a is not None for a in accs) else None
    ctx.g8 = g8
    if g8 is not None:
        for t in g8:
            if t is not None:
                t.armed = True


def _g8_take(ctx, i: int, like: torch.Tensor) -> torch.Tensor | None:
    t = ctx.g8[i] if ctx.g8 is not None else None
    if t is None or t.g is None:
        return None
    g, t.g = t.g, None
    if g.shape != like.shape or g.dtype != like.dtype:
        raise RuntimeError(f"G8 tap gradient {tuple(g.shape)} {g.dtype} does not match {tuple(like.shape)} {like.dtype}")
    return _contig(g)


def _g8_db_bufs(ctx, N: int, D: int, dev: torch.device) -> tuple[list[torch.Tensor], bool]:
    accs = ctx.g8_accs
    if accs is not None and all(a is not None and a.buf is not None for a in accs):
        return [a.buf for a in accs], True
    return [torch.empty((N, D), device=dev, dtype=dt) for dt in ctx.b_dtypes], False


def _g8_db_out(ctx, db_list: list[torch.Tensor], acc_db: bool) -> list[torch.Tensor | None]:
    accs = ctx.g8_accs
    if accs is None:
        return db_list
    if acc_db:
        return [None] * len(db_list)
    out = []
    for a, db in zip(accs, db_list):
        if a is None:
            out.append(db)
        elif a.buf is None:
            a.buf = db
            out.append(None)
        else:
            a.buf.add_(db)   # mixed call (not hit in the model): the same add autograd would do
            out.append(None)
    return out


def _needs_grad(*tensors: torch.Tensor | None) -> bool:
    if not torch.is_grad_enabled():
        return False
    for t in tensors:
        if t is not None and t.requires_grad:
            return True
    return False


# ----------------------------------------------------------------------------- No-Grad Fast Paths & Autograd Functions
def _run_rms_norm_nograd(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    if _use_sr37(x, 0):
        y, _, _, _ = _SR37.run_rms_norm_fwd(x, weight, eps, out_dtype, store_aux=False)
        return y
    x_c = _contig(x)
    N, D = x_c.shape
    y = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    if N == 0:
        return y
    has_w = weight is not None
    w_c = _contig(weight) if has_w else x_c
    bd = _pick_block_d(D)
    num_ctas, rows = _grid_1d(N, x_c.device, _ctas_per_sm_rms(bd))
    _rms_norm_fwd_kernel[(num_ctas,)](
        x_c, w_c, y, y,
        x_c.stride(0), y.stride(0),
        N, rows, D, float(eps),
        HAS_WEIGHT=has_w, STORE_RSTD=False, BLOCK_D=bd,
        num_warps=_pick_warps_rms(bd),
    )
    return y


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype, g8=None):
        has_w = weight is not None
        if _use_sr37(x, 0):
            y, x_c, w_c, rstd = _SR37.run_rms_norm_fwd(x, weight, eps, out_dtype, store_aux=True)
            ctx.has_w = has_w
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype if has_w else torch.float32
            _g8_save(ctx, g8, ())
            if has_w:
                ctx.save_for_backward(x_c, w_c, rstd)
            else:
                ctx.save_for_backward(x_c, rstd)
            return y
        x_c = _contig(x)
        N, D = x_c.shape
        w_c = _contig(weight) if has_w else x_c
        y = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
        rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32)
        if N > 0:
            bd = _pick_block_d(D)
            num_ctas, rows = _grid_1d(N, x_c.device, _ctas_per_sm_rms(bd))
            _rms_norm_fwd_kernel[(num_ctas,)](
                x_c, w_c, y, rstd,
                x_c.stride(0), y.stride(0),
                N, rows, D, float(eps),
                HAS_WEIGHT=has_w, STORE_RSTD=True, BLOCK_D=bd,
                num_warps=_pick_warps_rms(bd),
            )
        ctx.has_w = has_w
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype if has_w else torch.float32
        _g8_save(ctx, g8, ())
        if has_w:
            ctx.save_for_backward(x_c, w_c, rstd)
        else:
            ctx.save_for_backward(x_c, rstd)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        return _rms_norm_bwd_impl(ctx, dy, None)


def _rms_norm_bwd_impl(ctx, dy: torch.Tensor | None, dnbr: torch.Tensor | None):
    if ctx.has_w:
        x_c, w_c, rstd = ctx.saved_tensors
    else:
        x_c, rstd = ctx.saved_tensors
        w_c = x_c
    N, D = x_c.shape
    if dy is None and dnbr is None:
        return None, None, None, None, None
    dy_c = torch.zeros((N, D), device=x_c.device, dtype=getattr(ctx, "y_dtype", ctx.x_dtype)) if dy is None else _contig(dy)
    dx = torch.empty((N, D), device=x_c.device, dtype=ctx.x_dtype)
    dpg = _g8_take(ctx, 0, dx)
    dyg = _g8_take(ctx, 1, dy_c)
    if N == 0:
        dw = torch.zeros((D,), device=x_c.device, dtype=ctx.w_dtype) if ctx.has_w else None
        return (dpg if dpg is not None else dx), dw, None, None, None
    if dnbr is not None:
        dnbr_c = _contig(dnbr)
        acc_dp = 2
        dpg_t = dnbr_c
    else:
        acc_dp = 1 if dpg is not None else 0
        dpg_t = dx if dpg is None else dpg
    dyg_t = dy_c if dyg is None else dyg
    bd = _pick_block_d(D)
    num_ctas, warps = _rms_norm_bwd_launch_cfg(N, D, bd, ctx.has_w, x_c.device)
    rows = (N + num_ctas - 1) // num_ctas
    dw_part = torch.empty((num_ctas, D), device=x_c.device, dtype=torch.float32) if ctx.has_w else x_c
    _rms_norm_bwd_kernel[(num_ctas,)](
        dy_c, x_c, w_c, rstd,
        dx, dw_part,
        dy_c.stride(0), x_c.stride(0), dx.stride(0),
        N, rows, D,
        HAS_WEIGHT=ctx.has_w, BLOCK_D=bd,
        DPG_ptr=dpg_t, DYG_ptr=dyg_t, ACC_DP=acc_dp, ACC_DY=(1 if dyg is not None else 0),
        num_warps=warps,
    )
    if dnbr is not None and dpg is not None:
        dx.add_(dpg)
    dw = dw_part.sum(dim=0).to(ctx.w_dtype) if ctx.has_w else None
    return dx, dw, None, None, None


def _run_rms_norm_dual_nograd(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = _contig(x)
    w_c = _contig(weight)
    N, D = x_c.shape
    y = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    nbr = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    if N == 0:
        return y, nbr
    bd = _pick_block_d(D)
    num_ctas, nw = _rms_norm_dual_fwd_launch_cfg(N, bd, x_c.device)
    _rms_norm_dual_fwd_kernel[(num_ctas,)](
        x_c, w_c, y, nbr, y,
        x_c.stride(0), y.stride(0), nbr.stride(0),
        N, D, float(eps),
        STORE_RSTD=False, BLOCK_D=bd,
        num_warps=nw,
    )
    return y, nbr


class _TritonRMSNormDualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype, g8=None):
        ctx.set_materialize_grads(False)
        x_c = _contig(x)
        w_c = _contig(weight)
        N, D = x_c.shape
        y = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
        nbr = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
        rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32)
        if N > 0:
            bd = _pick_block_d(D)
            num_ctas, nw = _rms_norm_dual_fwd_launch_cfg(N, bd, x_c.device)
            _rms_norm_dual_fwd_kernel[(num_ctas,)](
                x_c, w_c, y, nbr, rstd,
                x_c.stride(0), y.stride(0), nbr.stride(0),
                N, D, float(eps),
                STORE_RSTD=True, BLOCK_D=bd,
                num_warps=nw,
            )
        ctx.has_w = True
        ctx.x_dtype = x.dtype
        ctx.y_dtype = out_dtype
        ctx.w_dtype = weight.dtype
        _g8_save(ctx, g8, ())
        ctx.save_for_backward(x_c, w_c, rstd)
        return y, nbr

    @staticmethod
    def backward(ctx, dy: torch.Tensor | None, dnbr: torch.Tensor | None):
        return _rms_norm_bwd_impl(ctx, dy, dnbr)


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
        g8=None,
    ):
        y0, y1, y2, x_c, (wq_c, wk_c, wv_c), rstd = _SR37.run_rms_norm_3way_fwd(
            x, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, store_aux=True
        )
        _g8_save(ctx, g8, ())
        ctx.save_for_backward(x_c, wq_c, wk_c, wv_c, rstd)
        ctx.x_dtype = x.dtype
        ctx.w_dtypes = (q_ln_w.dtype, k_ln_w.dtype, v_ln_w.dtype)
        return y0, y1, y2

    @staticmethod
    def backward(ctx, dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor):
        return _rms_norm_3way_bwd_impl(ctx, dy0, dy1, dy2, None)


def _rms_norm_3way_bwd_impl(
    ctx,
    dy0: torch.Tensor | None,
    dy1: torch.Tensor | None,
    dy2: torch.Tensor | None,
    dnbr: torch.Tensor | None,
):
    x_c, wq_c, wk_c, wv_c, rstd = ctx.saved_tensors
    N, D = x_c.shape
    if dy0 is None and dy1 is None and dy2 is None and dnbr is None:
        return None, None, None, None, None, None, None
    yd = getattr(ctx, "y_dtype", ctx.x_dtype)
    dx = torch.empty((N, D), device=x_c.device, dtype=ctx.x_dtype)
    dy0_c = torch.zeros((N, D), device=x_c.device, dtype=yd) if dy0 is None else _contig(dy0)
    dy1_c = torch.zeros((N, D), device=x_c.device, dtype=yd) if dy1 is None else _contig(dy1)
    dy2_c = torch.zeros((N, D), device=x_c.device, dtype=yd) if dy2 is None else _contig(dy2)
    dpg = _g8_take(ctx, 0, dx)
    dyg = _g8_take(ctx, 1, dy0_c)
    if N == 0:
        return (
            dpg if dpg is not None else dx,
            torch.zeros((D,), device=x_c.device, dtype=ctx.w_dtypes[0]),
            torch.zeros((D,), device=x_c.device, dtype=ctx.w_dtypes[1]),
            torch.zeros((D,), device=x_c.device, dtype=ctx.w_dtypes[2]),
            None,
            None,
            None,
        )
    if dnbr is not None:
        dnbr_c = _contig(dnbr)
        acc_dp = 2
        dpg_t = dnbr_c
    else:
        acc_dp = 1 if dpg is not None else 0
        dpg_t = dx if dpg is None else dpg
    dyg_t = dy0_c if dyg is None else dyg
    bd = _pick_block_d(D)
    num_ctas, warps = _rms_norm_3way_bwd_launch_cfg(N, D, bd, ((acc_dp != 0) and dyg is not None), x_c.device)
    rows = (N + num_ctas - 1) // num_ctas
    dw_part = torch.empty((num_ctas, 3, D), device=x_c.device, dtype=torch.float32)
    _rms_norm_3way_bwd_kernel[(num_ctas,)](
        dy0_c, dy1_c, dy2_c, x_c, wq_c, wk_c, wv_c, rstd,
        dx, dw_part,
        dy0_c.stride(0), dy1_c.stride(0), dy2_c.stride(0), x_c.stride(0), dx.stride(0),
        N, rows, D,
        BLOCK_D=bd,
        DPG_ptr=dpg_t, DYG_ptr=dyg_t, ACC_DP=acc_dp, ACC_DY=(1 if dyg is not None else 0),
        num_warps=warps,
    )
    if dnbr is not None and dpg is not None:
        dx.add_(dpg)
    red = dw_part.sum(dim=0)
    return (
        dx,
        red[0].to(ctx.w_dtypes[0]),
        red[1].to(ctx.w_dtypes[1]),
        red[2].to(ctx.w_dtypes[2]),
        None,
        None,
        None,
    )


def _run_rms_norm_3way_dual_nograd(
    x: torch.Tensor,
    q_ln_w: torch.Tensor,
    k_ln_w: torch.Tensor,
    v_ln_w: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = _contig(x)
    wq_c = _contig(q_ln_w)
    wk_c = _contig(k_ln_w)
    wv_c = _contig(v_ln_w)
    N, D = x_c.shape
    y0 = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    y1 = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    y2 = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    nbr = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
    if N == 0:
        return y0, y1, y2, nbr
    bd = _pick_block_d(D)
    num_ctas, nw = _rms_norm_dual_fwd_launch_cfg(N, bd, x_c.device)
    _rms_norm_3way_dual_fwd_kernel[(num_ctas,)](
        x_c, wq_c, wk_c, wv_c, y0, y1, y2, nbr, y0,
        x_c.stride(0), y0.stride(0), nbr.stride(0),
        N, D, float(eps),
        STORE_RSTD=False, BLOCK_D=bd,
        num_warps=nw,
    )
    return y0, y1, y2, nbr


class _TritonRMSNorm3WayDualFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        q_ln_w: torch.Tensor,
        k_ln_w: torch.Tensor,
        v_ln_w: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        g8=None,
    ):
        ctx.set_materialize_grads(False)
        x_c = _contig(x)
        wq_c = _contig(q_ln_w)
        wk_c = _contig(k_ln_w)
        wv_c = _contig(v_ln_w)
        N, D = x_c.shape
        y0 = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
        y1 = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
        y2 = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
        nbr = torch.empty((N, D), device=x_c.device, dtype=out_dtype)
        rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32)
        if N > 0:
            bd = _pick_block_d(D)
            num_ctas, nw = _rms_norm_dual_fwd_launch_cfg(N, bd, x_c.device)
            _rms_norm_3way_dual_fwd_kernel[(num_ctas,)](
                x_c, wq_c, wk_c, wv_c, y0, y1, y2, nbr, rstd,
                x_c.stride(0), y0.stride(0), nbr.stride(0),
                N, D, float(eps),
                STORE_RSTD=True, BLOCK_D=bd,
                num_warps=nw,
            )
        _g8_save(ctx, g8, ())
        ctx.save_for_backward(x_c, wq_c, wk_c, wv_c, rstd)
        ctx.x_dtype = x.dtype
        ctx.y_dtype = out_dtype
        ctx.w_dtypes = (q_ln_w.dtype, k_ln_w.dtype, v_ln_w.dtype)
        return y0, y1, y2, nbr

    @staticmethod
    def backward(
        ctx,
        dy0: torch.Tensor | None,
        dy1: torch.Tensor | None,
        dy2: torch.Tensor | None,
        dnbr: torch.Tensor | None,
    ):
        return _rms_norm_3way_bwd_impl(ctx, dy0, dy1, dy2, dnbr)


def _ar1_fwd_launch_cfg(N: int, D: int, bd: int, dev: torch.device) -> tuple[int, int, int, int]:
    nw = 16 if bd >= 2048 else (8 if bd >= 512 else 4)
    num_ctas, rows = _grid_1d(N, dev, _ctas_per_sm_ar1_fwd(D))
    return num_ctas, rows, 0, nw


def _ar1_bwd_launch_cfg(
    N: int,
    D: int,
    bd: int,
    nb: int,
    fuse_ln: bool,
    p_fp32: bool,
    dev: torch.device,
    has_g8: bool = False,
    acc_dp: int = 0,
    acc_dy: bool = False,
) -> tuple[int, int, int, int]:
    g9_noy = (acc_dp == 2) and (not acc_dy)
    if bd <= 512:
        nw = 8 if (fuse_ln and nb >= 8) else 4
        if fuse_ln:
            ctas = (
                12 if (nb == 0 and has_g8 and not g9_noy)
                else (
                    10 if (nb <= 1 or (nb == 2 and not g9_noy and (not p_fp32 or (has_g8 and acc_dp != 2))))
                    else (9 if (nb <= 3 or (nb == 4 and not has_g8)) else (8 if nb <= 5 else (7 if nb <= 7 else 4)))
                )
            )
        else:
            ctas = (
                16 if nb == 0
                else (12 if nb == 1 else (10 if nb <= 3 else (9 if nb == 4 else (8 if nb <= 6 else (7 if nb == 7 else (6 if nb <= 9 else 4))))))
            )
    elif bd == 1024:
        nw = 8
        if fuse_ln:
            if D < 1024:
                ctas = (
                    5 if (nb <= 1 and not (p_fp32 and acc_dp == 2 and nb == 1))
                    else (4 if (nb <= 5 or (not p_fp32 and nb == 6)) else (3 if (nb <= 7 or (not p_fp32 and nb == 8)) else 2))
                )
            else:
                ctas = (
                    6 if (nb == 0 and has_g8)
                    else (
                        5 if (
                            (nb <= 1 and not (p_fp32 and acc_dp == 2 and nb == 1))
                            or (nb == 2 and not g9_noy and (not p_fp32 or (has_g8 and acc_dp != 2)))
                        )
                        else (4 if nb <= 5 else (3 if nb <= 8 else 2))
                    )
                )
        else:
            if D < 1024:
                ctas = 8 if nb == 0 else (6 if nb == 1 else (5 if nb <= 3 else (4 if nb <= 5 else (3 if nb <= 8 else 2))))
            else:
                ctas = 8 if nb == 0 else (6 if nb == 1 else (5 if nb <= 3 else (4 if nb <= 6 else (3 if nb <= 8 else 2))))
    elif bd == 2048:
        nw = 8 if nb <= 12 else 16
        if fuse_ln:
            ctas = 3 if (nb == 0 or (not p_fp32 and nb == 1)) else (2 if (nb <= 5 or (nb == 6 and has_g8 and acc_dp != 2 and not p_fp32)) else 1)
        else:
            ctas = 5 if nb == 0 else (4 if nb == 1 else (3 if nb <= 3 else (2 if nb <= 8 else 1)))
    else:
        nw = 16
        ctas = 1
    num_ctas = _grid_1d_stride(N, dev, ctas)
    return num_ctas, (N + num_ctas - 1) // num_ctas, 0, nw


def _ar3_fwd_launch_cfg(N: int, D: int, bd: int, nb: int, fuse_ln: bool, dev: torch.device) -> tuple[int, int, int, int]:
    if bd >= 2048 and nb > 8:
        sr = 4 if N >= 512 else 1
        return triton.cdiv(N, sr), sr, sr, 8
    if D <= 512:
        nw = 8 if bd >= 512 else 4
        ctas = 3 if fuse_ln else 4
    elif D <= 768:
        nw = 16
        ctas = 2
    elif D <= 1024:
        nw = 8
        ctas = 2
    else:
        nw = 16
        ctas = 2
    num_ctas, rows = _grid_1d(N, dev, ctas)
    return num_ctas, rows, 0, nw


def _ar3_bwd_launch_cfg(
    N: int, D: int, bd: int, nb: int, fuse_ln: bool, dev: torch.device, has_g8: bool = False, acc_dp: int = 0
) -> tuple[int, int, int]:
    if bd <= 512:
        nw = 4 if nb <= 12 else 8
        if fuse_ln:
            ctas = (
                6 if (nb == 0 and has_g8)
                else (
                    5 if nb in (0, 3)
                    else (4 if nb in (1, 2, 4, 5, 7) else (3 if nb <= 8 else (2 if nb <= 12 else 1)))
                )
            )
        else:
            ctas = (
                9 if nb == 0
                else (8 if nb == 1 else (7 if nb == 2 else (5 if nb <= 4 else (4 if nb in (5, 7) else (3 if nb <= 8 else (2 if nb <= 12 else 1))))))
            )
    elif bd == 1024:
        nw = 8
        if fuse_ln:
            ctas = 2 if nb <= 5 else 1
        else:
            ctas = 4 if nb <= 1 else (3 if nb == 2 else (2 if nb <= (4 if D < 1024 else 5) else 1))
    elif bd == 2048:
        nw = 8 if nb <= 6 else 16
        ctas = 1 if fuse_ln else (2 if nb <= 2 else 1)
    else:
        nw = 16
        ctas = 1
    num_ctas = _grid_1d_stride(N, dev, ctas)
    return num_ctas, (N + num_ctas - 1) // num_ctas, nw


def _run_ar1_nograd(
    partial: torch.Tensor,
    query: torch.Tensor,
    ln_w: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    blocks: list[torch.Tensor],
) -> torch.Tensor:
    nb = len(blocks)
    if _use_sr37(partial, nb):
        y, _, _, _, _, _, _, _ = _SR37.run_ar1_fwd(
            partial, query, ln_w, blocks, eps, out_dtype, store_aux=False
        )
        return y
    p_c = _contig(partial)
    q_c = _contig(query)
    N, D = p_c.shape
    fuse_ln = ln_w is not None
    y = torch.empty((N, D), device=p_c.device, dtype=out_dtype if fuse_ln else torch.float32)
    if N == 0:
        return y
    b_list = [_contig(b) for b in blocks]
    w_c = _contig(ln_w) if fuse_ln else p_c
    bd = _pick_block_d(D)
    num_ctas, rows, sr, nw = _ar1_fwd_launch_cfg(N, D, bd, p_c.device)
    b_ptrs = _pad_block_ptrs(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    _ar1_fwd_kernel[(num_ctas,)](
        p_c, q_c, w_c,
        *b_ptrs,
        y, y, y, y,
        p_c.stride(0), stride_bn, y.stride(0), nb + 1,
        N, rows, D, D ** -0.5, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=False, STATIC_ROWS=sr, BLOCK_D=bd,
        num_warps=nw,
    )
    return y


class _BlockAttnRes1Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial: torch.Tensor, query: torch.Tensor, ln_w: torch.Tensor | None, eps: float, out_dtype: torch.dtype, g8, *blocks: torch.Tensor):
        nb = len(blocks)
        fuse_ln = ln_w is not None
        if _use_sr37(partial, nb):
            y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m = _SR37.run_ar1_fwd(
                partial, query, ln_w, blocks, eps, out_dtype, store_aux=True
            )
            ctx.fuse_ln = fuse_ln
            ctx.nb = nb
            ctx.p_dtype = partial.dtype
            ctx.q_dtype = query.dtype
            ctx.w_dtype = ln_w.dtype if fuse_ln else torch.float32
            ctx.b_dtypes = [b.dtype for b in blocks]
            _g8_save(ctx, g8, blocks)
            if fuse_ln:
                ctx.save_for_backward(p_c, q_c, w_c, rstd_p, probs, rstd_m, *b_list)
            else:
                ctx.save_for_backward(p_c, q_c, rstd_p, probs, *b_list)
            return y
        p_c = _contig(partial)
        q_c = _contig(query)
        N, D = p_c.shape
        b_list = [_contig(b) for b in blocks]
        w_c = _contig(ln_w) if fuse_ln else p_c

        y = torch.empty((N, D), device=p_c.device, dtype=out_dtype if fuse_ln else torch.float32)
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32)
        probs = torch.empty((N, nb + 1), device=p_c.device, dtype=torch.float32)
        rstd_m = torch.empty((N,), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p

        if N > 0:
            bd = _pick_block_d(D)
            num_ctas, rows, sr, nw = _ar1_fwd_launch_cfg(N, D, bd, p_c.device)
            b_ptrs = _pad_block_ptrs(b_list, p_c)
            stride_bn = b_list[0].stride(0) if nb > 0 else D
            _ar1_fwd_kernel[(num_ctas,)](
                p_c, q_c, w_c,
                *b_ptrs,
                y, rstd_p, probs, rstd_m,
                p_c.stride(0), stride_bn, y.stride(0), probs.stride(0),
                N, rows, D, D ** -0.5, float(eps),
                NB=nb, FUSE_LN=fuse_ln, STORE_AUX=True, STATIC_ROWS=sr, BLOCK_D=bd,
                num_warps=nw,
            )
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.p_dtype = partial.dtype
        ctx.q_dtype = query.dtype
        ctx.w_dtype = ln_w.dtype if fuse_ln else torch.float32
        ctx.b_dtypes = [b.dtype for b in blocks]
        _g8_save(ctx, g8, blocks)
        if fuse_ln:
            ctx.save_for_backward(p_c, q_c, w_c, rstd_p, probs, rstd_m, *b_list)
        else:
            ctx.save_for_backward(p_c, q_c, rstd_p, probs, *b_list)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        return _ar1_bwd_impl(ctx, dy, None)


def _ar1_bwd_impl(ctx, dy: torch.Tensor | None, dnbr: torch.Tensor | None):
    saved = ctx.saved_tensors
    fuse_ln = ctx.fuse_ln
    if fuse_ln:
        p_c, q_c, w_c, rstd_p, probs, rstd_m = saved[:6]
        b_list = list(saved[6:])
    else:
        p_c, q_c, rstd_p, probs = saved[:4]
        b_list = list(saved[4:])
        w_c = p_c
        rstd_m = rstd_p
    nb = ctx.nb
    N, D = p_c.shape
    if dy is None and dnbr is None:
        return (None, None, None, None, None, None, *([None] * nb))
    dy_c = torch.zeros((N, D), device=p_c.device, dtype=getattr(ctx, "y_dtype", ctx.p_dtype)) if dy is None else _contig(dy)

    dp = torch.empty((N, D), device=p_c.device, dtype=ctx.p_dtype)
    db_list, acc_db = _g8_db_bufs(ctx, N, D, p_c.device)
    dpg = _g8_take(ctx, 0, dp)
    dyg = _g8_take(ctx, 1, dy_c)
    if N == 0:
        dq = torch.zeros((D,), device=p_c.device, dtype=ctx.q_dtype)
        dw = torch.zeros((D,), device=p_c.device, dtype=ctx.w_dtype) if fuse_ln else None
        return (dpg if dpg is not None else dp, dq, dw, None, None, None, *_g8_db_out(ctx, db_list, acc_db))
    if dnbr is not None:
        dnbr_c = _contig(dnbr)
        acc_dp = 2
        dpg_t = dnbr_c
    else:
        acc_dp = 1 if dpg is not None else 0
        dpg_t = dp if dpg is None else dpg
    g8_kw = dict(ACC_DB=(1 if acc_db else 0), ACC_DP=acc_dp, ACC_DY=(1 if dyg is not None else 0))
    dyg_t = dy_c if dyg is None else dyg

    bd = _pick_block_d(D)
    n_red = 2 if fuse_ln else 1
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    stride_dbn = db_list[0].stride(0) if nb > 0 else D
    scale = D ** -0.5

    if (bd > 2048 and nb >= 12) or (bd == 2048 and fuse_ln and (nb >= 15 or (acc_dp == 2 and nb >= 6))):
        tile = min(N, 2048)
        nw_tile = 16 if bd >= 2048 else 8
        dqw_part = torch.empty((tile, n_red, D), device=p_c.device, dtype=torch.float32)
        red = torch.zeros((n_red, D), device=p_c.device, dtype=torch.float32)
        for start in range(0, N, tile):
            cnt = min(tile, N - start)
            b_ptrs = _pad_block_ptrs([b[start:] for b in b_list], p_c)
            db_ptrs = _pad_block_ptrs([db[start:] for db in db_list], dp)
            _ar1_bwd_kernel[(cnt,)](
                dy_c[start:], p_c[start:], q_c, w_c,
                *b_ptrs,
                rstd_p[start:], probs[start:], rstd_m[start:] if fuse_ln else rstd_p,
                dp[start:], dqw_part,
                *db_ptrs,
                dy_c.stride(0), p_c.stride(0), stride_bn, probs.stride(0), dp.stride(0), stride_dbn,
                cnt, 1, D, scale,
                NB=nb, FUSE_LN=fuse_ln, STATIC_ROWS=1, BLOCK_D=bd,
                DPG_ptr=dpg_t[start:], DYG_ptr=dyg_t[start:], **g8_kw,
                num_warps=nw_tile,
            )
            red += dqw_part[:cnt].sum(dim=0)
    else:
        num_ctas, rows, sr, nw = _ar1_bwd_launch_cfg(
            N, D, bd, nb, fuse_ln, (p_c.dtype == torch.float32), p_c.device,
            has_g8=(acc_db or (acc_dp != 0) or (dyg is not None)),
            acc_dp=acc_dp,
            acc_dy=(dyg is not None),
        )
        dqw_part = torch.empty((num_ctas, n_red, D), device=p_c.device, dtype=torch.float32)
        b_ptrs = _pad_block_ptrs(b_list, p_c)
        db_ptrs = _pad_block_ptrs(db_list, dp)
        _ar1_bwd_kernel[(num_ctas,)](
            dy_c, p_c, q_c, w_c,
            *b_ptrs,
            rstd_p, probs, rstd_m,
            dp, dqw_part,
            *db_ptrs,
            dy_c.stride(0), p_c.stride(0), stride_bn, probs.stride(0), dp.stride(0), stride_dbn,
            N, rows, D, scale,
            NB=nb, FUSE_LN=fuse_ln, STATIC_ROWS=sr, BLOCK_D=bd,
            DPG_ptr=dpg_t, DYG_ptr=dyg_t, **g8_kw,
            num_warps=nw,
        )
        red = dqw_part.sum(dim=0)

    if dnbr is not None and dpg is not None:
        dp.add_(dpg)
    dq = red[0].to(ctx.q_dtype)
    dw = red[1].to(ctx.w_dtype) if fuse_ln else None
    return (dp, dq, dw, None, None, None, *_g8_db_out(ctx, db_list, acc_db))


class _BlockAttnRes1DualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial: torch.Tensor, query: torch.Tensor, ln_w: torch.Tensor | None, eps: float, out_dtype: torch.dtype, g8, *blocks: torch.Tensor):
        ctx.set_materialize_grads(False)
        y = _BlockAttnRes1Fn.forward(ctx, partial, query, ln_w, eps, out_dtype, g8, *blocks)
        ctx.y_dtype = y.dtype
        nbr = _run_rms_norm_nograd(partial, None, eps, out_dtype)
        return y, nbr

    @staticmethod
    def backward(ctx, dy: torch.Tensor | None, dnbr: torch.Tensor | None):
        return _ar1_bwd_impl(ctx, dy, dnbr)


def _run_ar3_nograd(
    partial: torch.Tensor,
    query_3: torch.Tensor,
    w0: torch.Tensor | None,
    w1: torch.Tensor | None,
    w2: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    blocks: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nb = len(blocks)
    if _use_sr37(partial, nb):
        q2 = query_3.reshape(3, partial.shape[-1])
        y, _, _, _, _, _, _, _ = _SR37.run_ar3_fwd(
            partial, q2, w0, w1, w2, blocks, eps, out_dtype,
            store_aux=False, layout="interleaved",
        )
        return y[0], y[1], y[2]
    p_c = _contig(partial)
    N, D = p_c.shape
    fuse_ln = w0 is not None
    od = out_dtype if fuse_ln else torch.float32
    y0 = torch.empty((N, D), device=p_c.device, dtype=od)
    y1 = torch.empty((N, D), device=p_c.device, dtype=od)
    y2 = torch.empty((N, D), device=p_c.device, dtype=od)
    if N == 0:
        return y0, y1, y2
    q_c = _contig(query_3.reshape(3, D))
    b_list = [_contig(b) for b in blocks]
    w0_c = _contig(w0) if fuse_ln else p_c
    w1_c = _contig(w1) if fuse_ln else p_c
    w2_c = _contig(w2) if fuse_ln else p_c
    bd = _pick_block_d(D)
    num_ctas, rows, sr, nw = _ar3_fwd_launch_cfg(N, D, bd, nb, fuse_ln, p_c.device)
    b_ptrs = _pad_block_ptrs(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    _ar3_fwd_kernel[(num_ctas,)](
        p_c, q_c, w0_c, w1_c, w2_c,
        *b_ptrs,
        y0, y1, y2, y0, y0, y0,
        p_c.stride(0), stride_bn, y0.stride(0), 3 * (nb + 1),
        N, rows, D, D ** -0.5, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=False, STATIC_ROWS=sr, BLOCK_D=bd,
        num_warps=nw,
    )
    return y0, y1, y2


class _BlockAttnRes3Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        partial: torch.Tensor,
        query_3: torch.Tensor,
        w0: torch.Tensor | None,
        w1: torch.Tensor | None,
        w2: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
        g8,
        *blocks: torch.Tensor,
    ):
        nb = len(blocks)
        fuse_ln = w0 is not None
        if _use_sr37(partial, nb):
            q2 = query_3.reshape(3, partial.shape[-1])
            y, p_c, q_c, (w0_c, w1_c, w2_c), b_list, rstd_p, probs, rstd_m = _SR37.run_ar3_fwd(
                partial, q2, w0, w1, w2, blocks, eps, out_dtype,
                store_aux=True, layout="interleaved",
            )
            ctx.fuse_ln = fuse_ln
            ctx.nb = nb
            ctx.p_dtype = partial.dtype
            ctx.q_shape = query_3.shape
            ctx.q_dtype = query_3.dtype
            ctx.w0_dtype = w0.dtype if fuse_ln else torch.float32
            ctx.w1_dtype = w1.dtype if fuse_ln else torch.float32
            ctx.w2_dtype = w2.dtype if fuse_ln else torch.float32
            ctx.b_dtypes = [b.dtype for b in blocks]
            _g8_save(ctx, g8, blocks)
            if fuse_ln:
                ctx.save_for_backward(p_c, q_c, w0_c, w1_c, w2_c, rstd_p, probs, rstd_m, *b_list)
            else:
                ctx.save_for_backward(p_c, q_c, rstd_p, probs, *b_list)
            return y[0], y[1], y[2]
        p_c = _contig(partial)
        N, D = p_c.shape
        q_c = _contig(query_3.reshape(3, D))
        b_list = [_contig(b) for b in blocks]
        w0_c = _contig(w0) if fuse_ln else p_c
        w1_c = _contig(w1) if fuse_ln else p_c
        w2_c = _contig(w2) if fuse_ln else p_c

        od = out_dtype if fuse_ln else torch.float32
        y0 = torch.empty((N, D), device=p_c.device, dtype=od)
        y1 = torch.empty((N, D), device=p_c.device, dtype=od)
        y2 = torch.empty((N, D), device=p_c.device, dtype=od)
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32)
        probs = torch.empty((N, 3 * (nb + 1)), device=p_c.device, dtype=torch.float32)
        rstd_m = torch.empty((N, 3), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p

        if N > 0:
            bd = _pick_block_d(D)
            num_ctas, rows, sr, nw = _ar3_fwd_launch_cfg(N, D, bd, nb, fuse_ln, p_c.device)
            b_ptrs = _pad_block_ptrs(b_list, p_c)
            stride_bn = b_list[0].stride(0) if nb > 0 else D
            _ar3_fwd_kernel[(num_ctas,)](
                p_c, q_c, w0_c, w1_c, w2_c,
                *b_ptrs,
                y0, y1, y2, rstd_p, probs, rstd_m,
                p_c.stride(0), stride_bn, y0.stride(0), probs.stride(0),
                N, rows, D, D ** -0.5, float(eps),
                NB=nb, FUSE_LN=fuse_ln, STORE_AUX=True, STATIC_ROWS=sr, BLOCK_D=bd,
                num_warps=nw,
            )
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.p_dtype = partial.dtype
        ctx.q_shape = query_3.shape
        ctx.q_dtype = query_3.dtype
        ctx.w0_dtype = w0.dtype if fuse_ln else torch.float32
        ctx.w1_dtype = w1.dtype if fuse_ln else torch.float32
        ctx.w2_dtype = w2.dtype if fuse_ln else torch.float32
        ctx.b_dtypes = [b.dtype for b in blocks]
        _g8_save(ctx, g8, blocks)
        if fuse_ln:
            ctx.save_for_backward(p_c, q_c, w0_c, w1_c, w2_c, rstd_p, probs, rstd_m, *b_list)
        else:
            ctx.save_for_backward(p_c, q_c, rstd_p, probs, *b_list)
        return y0, y1, y2

    @staticmethod
    def backward(ctx, dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor):
        return _ar3_bwd_impl(ctx, dy0, dy1, dy2, None)


def _ar3_bwd_impl(
    ctx,
    dy0: torch.Tensor | None,
    dy1: torch.Tensor | None,
    dy2: torch.Tensor | None,
    dnbr: torch.Tensor | None,
):
    saved = ctx.saved_tensors
    fuse_ln = ctx.fuse_ln
    if fuse_ln:
        p_c, q_c, w0_c, w1_c, w2_c, rstd_p, probs, rstd_m = saved[:8]
        b_list = list(saved[8:])
    else:
        p_c, q_c, rstd_p, probs = saved[:4]
        b_list = list(saved[4:])
        w0_c = w1_c = w2_c = p_c
        rstd_m = rstd_p
    nb = ctx.nb
    N, D = p_c.shape
    if dy0 is None and dy1 is None and dy2 is None and dnbr is None:
        return (None, None, None, None, None, None, None, None, *([None] * nb))
    yd = getattr(ctx, "y_dtype", ctx.p_dtype)
    dy0_c = torch.zeros((N, D), device=p_c.device, dtype=yd) if dy0 is None else _contig(dy0)
    dy1_c = torch.zeros((N, D), device=p_c.device, dtype=yd) if dy1 is None else _contig(dy1)
    dy2_c = torch.zeros((N, D), device=p_c.device, dtype=yd) if dy2 is None else _contig(dy2)

    dp = torch.empty((N, D), device=p_c.device, dtype=ctx.p_dtype)
    db_list, acc_db = _g8_db_bufs(ctx, N, D, p_c.device)
    dpg = _g8_take(ctx, 0, dp)
    dyg = _g8_take(ctx, 1, dy0_c)
    if N == 0:
        dq = torch.zeros(ctx.q_shape, device=p_c.device, dtype=ctx.q_dtype)
        if fuse_ln:
            dw0 = torch.zeros((D,), device=p_c.device, dtype=ctx.w0_dtype)
            dw1 = torch.zeros((D,), device=p_c.device, dtype=ctx.w1_dtype)
            dw2 = torch.zeros((D,), device=p_c.device, dtype=ctx.w2_dtype)
        else:
            dw0 = dw1 = dw2 = None
        return (dpg if dpg is not None else dp, dq, dw0, dw1, dw2, None, None, None, *_g8_db_out(ctx, db_list, acc_db))
    if dnbr is not None:
        dnbr_c = _contig(dnbr)
        acc_dp = 2
        dpg_t = dnbr_c
    else:
        acc_dp = 1 if dpg is not None else 0
        dpg_t = dp if dpg is None else dpg
    g8_kw = dict(ACC_DB=(1 if acc_db else 0), ACC_DP=acc_dp, ACC_DY=(1 if dyg is not None else 0))
    dyg_t = dy0_c if dyg is None else dyg

    bd = _pick_block_d(D)
    n_red = 6 if fuse_ln else 3
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    stride_dbn = db_list[0].stride(0) if nb > 0 else D
    scale = D ** -0.5

    use_tile = (
        (bd > 2048 and nb >= 4)
        or (bd == 2048 and fuse_ln and (nb >= 8 or (acc_dp == 2 and p_c.dtype == torch.float32 and nb >= 4)))
        or (bd == 2048 and not fuse_ln and nb >= 7)
        or (bd == 1024 and nb >= 13)
        or (bd <= 512 and nb >= 15)
    )
    if use_tile:
        tile = min(N, 2048)
        nw_tile = 16 if bd >= 2048 else 8
        dqw_part = torch.empty((tile, n_red, D), device=p_c.device, dtype=torch.float32)
        red = torch.zeros((n_red, D), device=p_c.device, dtype=torch.float32)
        for start in range(0, N, tile):
            cnt = min(tile, N - start)
            b_ptrs = _pad_block_ptrs([b[start:] for b in b_list], p_c)
            db_ptrs = _pad_block_ptrs([db[start:] for db in db_list], dp)
            _ar3_bwd_kernel[(cnt,)](
                dy0_c[start:], dy1_c[start:], dy2_c[start:],
                p_c[start:], q_c, w0_c, w1_c, w2_c,
                *b_ptrs,
                rstd_p[start:], probs[start:], rstd_m[start:] if fuse_ln else rstd_p,
                dp[start:], dqw_part,
                *db_ptrs,
                dy0_c.stride(0), dy1_c.stride(0), dy2_c.stride(0),
                p_c.stride(0), stride_bn, probs.stride(0), dp.stride(0), stride_dbn,
                cnt, 1, D, scale,
                NB=nb, FUSE_LN=fuse_ln, STATIC_ROWS=1, BLOCK_D=bd,
                DPG_ptr=dpg_t[start:], DYG_ptr=dyg_t[start:], **g8_kw,
                num_warps=nw_tile,
            )
            red += dqw_part[:cnt].sum(dim=0)
    else:
        num_ctas, rows, nw = _ar3_bwd_launch_cfg(
            N, D, bd, nb, fuse_ln, p_c.device,
            has_g8=(acc_db or (acc_dp != 0) or (dyg is not None)),
            acc_dp=acc_dp,
        )
        dqw_part = torch.empty((num_ctas, n_red, D), device=p_c.device, dtype=torch.float32)
        b_ptrs = _pad_block_ptrs(b_list, p_c)
        db_ptrs = _pad_block_ptrs(db_list, dp)
        _ar3_bwd_kernel[(num_ctas,)](
            dy0_c, dy1_c, dy2_c, p_c, q_c, w0_c, w1_c, w2_c,
            *b_ptrs,
            rstd_p, probs, rstd_m,
            dp, dqw_part,
            *db_ptrs,
            dy0_c.stride(0), dy1_c.stride(0), dy2_c.stride(0),
            p_c.stride(0), stride_bn, probs.stride(0), dp.stride(0), stride_dbn,
            N, rows, D, scale,
            NB=nb, FUSE_LN=fuse_ln, STATIC_ROWS=0, BLOCK_D=bd,
            DPG_ptr=dpg_t, DYG_ptr=dyg_t, **g8_kw,
            num_warps=nw,
        )
        red = dqw_part.sum(dim=0)

    if dnbr is not None and dpg is not None:
        dp.add_(dpg)
    dq = red[0:3].reshape(ctx.q_shape).to(ctx.q_dtype)
    if fuse_ln:
        dw0 = red[3].to(ctx.w0_dtype)
        dw1 = red[4].to(ctx.w1_dtype)
        dw2 = red[5].to(ctx.w2_dtype)
    else:
        dw0 = dw1 = dw2 = None
    return (dp, dq, dw0, dw1, dw2, None, None, None, *_g8_db_out(ctx, db_list, acc_db))


class _BlockAttnRes3DualFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        partial: torch.Tensor,
        query_3: torch.Tensor,
        w0: torch.Tensor | None,
        w1: torch.Tensor | None,
        w2: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
        g8,
        *blocks: torch.Tensor,
    ):
        ctx.set_materialize_grads(False)
        y0, y1, y2 = _BlockAttnRes3Fn.forward(ctx, partial, query_3, w0, w1, w2, eps, out_dtype, g8, *blocks)
        ctx.y_dtype = y0.dtype
        nbr = _run_rms_norm_nograd(partial, None, eps, out_dtype)
        return y0, y1, y2, nbr

    @staticmethod
    def backward(
        ctx,
        dy0: torch.Tensor | None,
        dy1: torch.Tensor | None,
        dy2: torch.Tensor | None,
        dnbr: torch.Tensor | None,
    ):
        return _ar3_bwd_impl(ctx, dy0, dy1, dy2, dnbr)


def _run_ar_nq_nograd(
    partial: torch.Tensor,
    query_2d: torch.Tensor,
    ln_w_2d: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    blocks: list[torch.Tensor],
) -> torch.Tensor:
    nb = len(blocks)
    if query_2d.shape[0] > 0 and _use_sr37(partial, nb):
        y, _, _, _, _, _, _, _ = _SR37.run_ar_nq_fwd(
            partial, query_2d, ln_w_2d, blocks, eps, out_dtype, store_aux=False
        )
        return y
    p_c = _contig(partial)
    q_c = _contig(query_2d)
    N, D = p_c.shape
    nq = q_c.shape[0]
    y = torch.empty((nq, N, D), device=p_c.device, dtype=out_dtype)
    if N == 0 or nq == 0:
        return y
    b_list = [_contig(b) for b in blocks]
    fuse_ln = ln_w_2d is not None
    w_c = _contig(ln_w_2d) if fuse_ln else p_c
    bd = _pick_block_d(D)
    num_r, rows = _grid_1d(N, p_c.device, max(1, _ctas_per_sm_ar1_fwd(D) // min(nq, 2)))
    b_ptrs = _pad_block_ptrs(b_list, p_c)
    stride_bn = b_list[0].stride(0) if nb > 0 else D
    _ar_nq_fwd_kernel[(num_r, nq)](
        p_c, q_c, w_c,
        *b_ptrs,
        y, y, y, y,
        p_c.stride(0), stride_bn, y.stride(0), y.stride(1), N * (nb + 1), nb + 1,
        N, rows, D, D ** -0.5, float(eps),
        NB=nb, FUSE_LN=fuse_ln, STORE_AUX=False, BLOCK_D=bd,
        num_warps=_pick_warps(bd),
    )
    return y


class _BlockAttnResNQFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial: torch.Tensor, query_2d: torch.Tensor, ln_w_2d: torch.Tensor | None, eps: float, out_dtype: torch.dtype, *blocks: torch.Tensor):
        nb = len(blocks)
        nq = query_2d.shape[0]
        fuse_ln = ln_w_2d is not None
        if nq > 0 and _use_sr37(partial, nb):
            y, p_c, q_c, w_c, b_list, rstd_p, probs, rstd_m = _SR37.run_ar_nq_fwd(
                partial, query_2d, ln_w_2d, blocks, eps, out_dtype, store_aux=True
            )
            ctx.fuse_ln = fuse_ln
            ctx.nb = nb
            ctx.nq = nq
            ctx.p_dtype = partial.dtype
            ctx.q_dtype = query_2d.dtype
            ctx.w_dtype = ln_w_2d.dtype if fuse_ln else torch.float32
            ctx.b_dtypes = [b.dtype for b in blocks]
            if fuse_ln:
                ctx.save_for_backward(p_c, q_c, w_c, rstd_p, probs, rstd_m, *b_list)
            else:
                ctx.save_for_backward(p_c, q_c, rstd_p, probs, *b_list)
            return y
        p_c = _contig(partial)
        q_c = _contig(query_2d)
        N, D = p_c.shape
        b_list = [_contig(b) for b in blocks]
        w_c = _contig(ln_w_2d) if fuse_ln else p_c

        y = torch.empty((nq, N, D), device=p_c.device, dtype=out_dtype)
        rstd_p = torch.empty((N,), device=p_c.device, dtype=torch.float32)
        probs = torch.empty((nq, N, nb + 1), device=p_c.device, dtype=torch.float32)
        rstd_m = torch.empty((nq, N), device=p_c.device, dtype=torch.float32) if fuse_ln else rstd_p

        if N > 0 and nq > 0:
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
                N, rows, D, D ** -0.5, float(eps),
                NB=nb, FUSE_LN=fuse_ln, STORE_AUX=True, BLOCK_D=bd,
                num_warps=_pick_warps(bd),
            )
        ctx.fuse_ln = fuse_ln
        ctx.nb = nb
        ctx.nq = nq
        ctx.p_dtype = partial.dtype
        ctx.q_dtype = query_2d.dtype
        ctx.w_dtype = ln_w_2d.dtype if fuse_ln else torch.float32
        ctx.b_dtypes = [b.dtype for b in blocks]
        if fuse_ln:
            ctx.save_for_backward(p_c, q_c, w_c, rstd_p, probs, rstd_m, *b_list)
        else:
            ctx.save_for_backward(p_c, q_c, rstd_p, probs, *b_list)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        nb, nq, fuse_ln = ctx.nb, ctx.nq, ctx.fuse_ln
        if fuse_ln:
            p_c, q_c, w_c, rstd_p, probs, rstd_m = saved[:6]
            b_list = list(saved[6:])
        else:
            p_c, q_c, rstd_p, probs = saved[:4]
            b_list = list(saved[4:])
            w_c = p_c
            rstd_m = rstd_p
        dy_c = _contig(dy)
        N, D = p_c.shape

        outputs = [torch.empty((N, D), device=p_c.device, dtype=dt) for dt in (ctx.p_dtype, *ctx.b_dtypes)]
        if N == 0 or nq == 0:
            dp, *dbs = outputs
            dq = torch.zeros((nq, D), device=p_c.device, dtype=ctx.q_dtype)
            dw = torch.zeros((nq, D), device=p_c.device, dtype=ctx.w_dtype) if fuse_ln else None
            return (dp, dq, dw, None, None, *dbs)

        bd = _pick_block_d(D)
        rows = _rows_per_cta(N, bd, nb, nq)
        num_r = triton.cdiv(N, rows)
        tile = _nq_tile_rows(N, D, nb, nq, rows)
        scratch = torch.empty((nb + 1, nq, tile, D), device=p_c.device, dtype=torch.float32)
        dq_part = torch.empty((nq, num_r, D), device=p_c.device, dtype=torch.float32)
        dw_part = torch.empty_like(dq_part) if fuse_ln else dq_part
        dp_part, *db_parts = scratch.unbind(0)
        db_ptrs = _pad_block_ptrs(db_parts, dp_part)

        for start in range(0, N, tile):
            length = min(tile, N - start)
            b_ptrs = _pad_block_ptrs([t[start:] for t in b_list], p_c)
            _ar_nq_bwd_kernel[(triton.cdiv(length, rows), nq)](
                dy_c[:, start:], p_c[start:], q_c, w_c,
                *b_ptrs,
                rstd_p[start:], probs[:, start:], rstd_m[:, start:] if fuse_ln else rstd_p,
                dp_part, dq_part[:, start // rows:], dw_part[:, start // rows:],
                *db_ptrs,
                dy_c.stride(0), dy_c.stride(1), D, D, probs.stride(0), probs.stride(1),
                tile * D, D, tile * D, D,
                length, rows, D, num_r, N, D ** -0.5,
                NB=nb, FUSE_LN=fuse_ln, BLOCK_D=bd,
                num_warps=_pick_warps(bd),
            )
            for src, dst in zip(scratch.unbind(0), outputs):
                dst[start:start + length].copy_(src[:, :length].sum(dim=0))
        dp, *dbs = outputs
        dq = dq_part.sum(dim=1).to(ctx.q_dtype)
        dw = dw_part.sum(dim=1).to(ctx.w_dtype) if fuse_ln else None
        return (dp, dq, dw, None, None, *dbs)


# ----------------------------------------------------------------------------- Public Drop-In Entrypoints
def _use_triton(x: torch.Tensor, nb: int = 0) -> bool:
    return bool(
        ENABLED
        and _HAS_TRITON
        and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
        and nb <= MAX_FUSED_BLOCKS
        and x.shape[-1] <= 2048
    )


def rms_norm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
    dp_tap: G8Tap | None = None,
    dy_tap: G8Tap | None = None,
    emit_nbr: bool = False,
):
    od = x.dtype if out_dtype is None else out_dtype
    if emit_nbr and G9_BOUNDARY and _use_triton(x, 0) and x.ndim == 2:
        if _needs_grad(x, weight):
            return _TritonRMSNormDualFn.apply(x, weight, eps, od, _g8_arg(dp_tap, dy_tap))
        return _run_rms_norm_dual_nograd(x, weight, eps, od)
    if _use_triton(x, 0) and x.ndim == 2:
        if _needs_grad(x, weight):
            y = _TritonRMSNormFn.apply(x, weight, eps, od, _g8_arg(dp_tap, dy_tap))
        else:
            y = _run_rms_norm_nograd(x, weight, eps, od)
        return (y, unweighted_rms_norm_bf16(x, eps, od)) if emit_nbr else y
    y = F.rms_norm(x.float(), (x.shape[-1],), weight=weight.float(), eps=eps).to(od)
    if emit_nbr:
        return y, F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(od)
    return y


def unweighted_rms_norm_bf16(
    x: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
    dp_tap: G8Tap | None = None,
    dy_tap: G8Tap | None = None,
) -> torch.Tensor:
    if _use_triton(x, 0) and x.ndim == 2:
        if _needs_grad(x):
            return _TritonRMSNormFn.apply(x, None, eps, out_dtype, _g8_arg(dp_tap, dy_tap))
        return _run_rms_norm_nograd(x, None, eps, out_dtype)
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(out_dtype)


def block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6):
    nb = len(normed_blocks)
    if not _use_triton(partial, nb):
        return _ref_block_attn_res(normed_blocks, partial, query, eps)
    if query.ndim == 1:
        if _needs_grad(partial, query, *normed_blocks):
            return _BlockAttnRes1Fn.apply(partial, query, None, eps, torch.float32, None, *normed_blocks)
        return _run_ar1_nograd(partial, query, None, eps, torch.float32, normed_blocks)
    q2 = query.squeeze(1)
    if q2.shape[0] == 3:
        if _needs_grad(partial, query, *normed_blocks):
            return _BlockAttnRes3Fn.apply(partial, query, None, None, None, eps, torch.float32, None, *normed_blocks)
        return _run_ar3_nograd(partial, query, None, None, None, eps, torch.float32, normed_blocks)
    if _needs_grad(partial, q2, *normed_blocks):
        return _BlockAttnResNQFn.apply(partial, q2, None, eps, torch.float32, *normed_blocks).unbind(0)
    return _run_ar_nq_nograd(partial, q2, None, eps, torch.float32, normed_blocks).unbind(0)


def block_attn_res_rms_norm(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor | None,
    ln_weight: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
    dp_tap: G8Tap | None = None,
    dy_tap: G8Tap | None = None,
    emit_nbr: bool = False,
):
    if query is None:
        return rms_norm_bf16(partial, ln_weight, eps, out_dtype, dp_tap=dp_tap, dy_tap=dy_tap, emit_nbr=emit_nbr)
    nb = len(normed_blocks)
    if _use_triton(partial, nb):
        if emit_nbr and G9_BOUNDARY:
            if _needs_grad(partial, query, ln_weight, *normed_blocks):
                return _BlockAttnRes1DualFn.apply(
                    partial, query, ln_weight, eps, out_dtype, _g8_arg(dp_tap, dy_tap), *normed_blocks
                )
            return (
                _run_ar1_nograd(partial, query, ln_weight, eps, out_dtype, normed_blocks),
                _run_rms_norm_nograd(partial, None, eps, out_dtype),
            )
        if _needs_grad(partial, query, ln_weight, *normed_blocks):
            y = _BlockAttnRes1Fn.apply(partial, query, ln_weight, eps, out_dtype, _g8_arg(dp_tap, dy_tap), *normed_blocks)
        else:
            y = _run_ar1_nograd(partial, query, ln_weight, eps, out_dtype, normed_blocks)
        return (y, unweighted_rms_norm_bf16(partial, eps, out_dtype)) if emit_nbr else y
    h = _ref_block_attn_res(normed_blocks, partial, query, eps)
    y = F.rms_norm(h.float(), (h.shape[-1],), weight=ln_weight.float(), eps=eps).to(out_dtype)
    if emit_nbr:
        return y, F.rms_norm(partial.float(), (partial.shape[-1],), eps=eps).to(out_dtype)
    return y


def block_attn_res_rms_norm_3way(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query_3: torch.Tensor | None,
    q_ln_w: torch.Tensor,
    k_ln_w: torch.Tensor,
    v_ln_w: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
    dp_tap: G8Tap | None = None,
    dy_tap: G8Tap | None = None,
    emit_nbr: bool = False,
):
    if query_3 is None:
        if emit_nbr and G9_BOUNDARY and partial.ndim == 2 and _use_triton(partial, 0):
            if _needs_grad(partial, q_ln_w, k_ln_w, v_ln_w):
                return _TritonRMSNorm3WayDualFn.apply(
                    partial, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, _g8_arg(dp_tap, dy_tap)
                )
            return _run_rms_norm_3way_dual_nograd(partial, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype)
        if partial.ndim == 2 and _use_sr37(partial, 0) and _use_triton(partial, 0):
            if _needs_grad(partial, q_ln_w, k_ln_w, v_ln_w):
                y0, y1, y2 = _TritonRMSNorm3WayFn.apply(
                    partial, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, _g8_arg(dp_tap, dy_tap)
                )
            else:
                y0, y1, y2, _, _, _ = _SR37.run_rms_norm_3way_fwd(
                    partial, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, store_aux=False
                )
            if emit_nbr:
                return y0, y1, y2, unweighted_rms_norm_bf16(partial, eps, out_dtype)
            return y0, y1, y2
        y0 = rms_norm_bf16(partial, q_ln_w, eps, out_dtype)
        y1 = rms_norm_bf16(partial, k_ln_w, eps, out_dtype)
        y2 = rms_norm_bf16(partial, v_ln_w, eps, out_dtype)
        if emit_nbr:
            return y0, y1, y2, unweighted_rms_norm_bf16(partial, eps, out_dtype)
        return y0, y1, y2
    nb = len(normed_blocks)
    if _use_triton(partial, nb):
        if emit_nbr and G9_BOUNDARY:
            if _needs_grad(partial, query_3, q_ln_w, k_ln_w, v_ln_w, *normed_blocks):
                return _BlockAttnRes3DualFn.apply(
                    partial, query_3, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, _g8_arg(dp_tap, dy_tap), *normed_blocks
                )
            y0, y1, y2 = _run_ar3_nograd(partial, query_3, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, normed_blocks)
            return y0, y1, y2, _run_rms_norm_nograd(partial, None, eps, out_dtype)
        if _needs_grad(partial, query_3, q_ln_w, k_ln_w, v_ln_w, *normed_blocks):
            y0, y1, y2 = _BlockAttnRes3Fn.apply(
                partial, query_3, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, _g8_arg(dp_tap, dy_tap), *normed_blocks
            )
        else:
            y0, y1, y2 = _run_ar3_nograd(partial, query_3, q_ln_w, k_ln_w, v_ln_w, eps, out_dtype, normed_blocks)
        if emit_nbr:
            return y0, y1, y2, unweighted_rms_norm_bf16(partial, eps, out_dtype)
        return y0, y1, y2
    qh, kh, vh = _ref_block_attn_res(normed_blocks, partial, query_3, eps)
    D = partial.shape[-1]
    y0 = F.rms_norm(qh.float(), (D,), weight=q_ln_w.float(), eps=eps).to(out_dtype)
    y1 = F.rms_norm(kh.float(), (D,), weight=k_ln_w.float(), eps=eps).to(out_dtype)
    y2 = F.rms_norm(vh.float(), (D,), weight=v_ln_w.float(), eps=eps).to(out_dtype)
    if emit_nbr:
        return y0, y1, y2, F.rms_norm(partial.float(), (D,), eps=eps).to(out_dtype)
    return y0, y1, y2


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    nb = len(prev_normed_blocks)
    L_loop, Q_num, D = queries.shape
    if (L_loop * Q_num <= 3 or not torch.is_grad_enabled()) and _use_triton(prev_hidden, nb):
        q2 = queries.reshape(L_loop * Q_num, D)
        if _needs_grad(prev_hidden, q2, *prev_normed_blocks):
            y = _BlockAttnResNQFn.apply(prev_hidden, q2, None, eps, torch.bfloat16, *prev_normed_blocks)
        else:
            y = _run_ar_nq_nograd(prev_hidden, q2, None, eps, torch.bfloat16, prev_normed_blocks)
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
                v_in = rms_norm_bf16(self.v_msg_gate(vh, vm), self.input_layernorm if not hasattr(self, "v_input_layernorm") else self.v_input_layernorm, self.eps, dtype)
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

