"""SM90 zero-spill, zero-atomic Triton multi-scale <eos>-isolated causal depthwise conv for NextTransformer Hydra Source 0.

Computes 3 causal depthwise prefix filters over widths {4, 8, 12} (`taps24: [24, D]`, split `[0:4], [4:12], [12:24]`)
in a single HBM pass without crossing document boundaries (`doc_start`, `doc_end`).
Includes:
  - Exact PyTorch ATen implementation (`hydra_msconv_ref`) for CPU / non-Triton execution
  - Custom op `sr09::hydra_msconv` + `sr09::hydra_msconv_bwd` (`torch.compile` opaque, 0 graph breaks)
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def hydra_msconv_ref(
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> torch.Tensor:
    """Exact <eos>-isolated causal depthwise conv for widths {4, 8, 12}: returns [N, 3 * D] in `x.dtype`."""
    N, D = x.shape
    orig_dtype = x.dtype
    xf = x.float()
    wf = taps24.reshape(24, D).float()  # [24, D] (or [24, 1, D]): [0:4] -> w4, [4:12] -> w8, [12:24] -> w12
    w4 = wf[0:4]
    w8 = wf[4:12]
    w12 = wf[12:24]

    if N == 0:
        return torch.empty((0, 3 * D), dtype=orig_dtype, device=x.device)

    pos = torch.arange(N, dtype=torch.int64, device=x.device) - doc_start.to(torch.int64)
    acc4 = xf * w4[0]
    acc8 = xf * w8[0]
    acc12 = xf * w12[0]
    for k in range(1, 12):
        if k >= N:
            break
        valid = (pos[k:] >= k).to(torch.float32).unsqueeze(-1)
        xk = xf[:-k] * valid
        if k < 4:
            acc4[k:] = acc4[k:] + xk * w4[k]
        if k < 8:
            acc8[k:] = acc8[k:] + xk * w8[k]
        acc12[k:] = acc12[k:] + xk * w12[k]
    return torch.cat([acc4, acc8, acc12], dim=-1).to(orig_dtype)


if HAS_TRITON:
    @triton.jit
    def _hydra_msconv_fwd_kernel(
        X_ptr,
        W_ptr,
        DS_ptr,
        Y_ptr,
        sxn,
        syn,
        N,
        D,
        BN: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_n = offs_n < N
        mask_d = offs_d < D

        ds = tl.load(DS_ptr + offs_n, mask=mask_n, other=N).to(tl.int64)
        offs_n64 = offs_n.to(tl.int64)
        offs_d64 = offs_d.to(tl.int64)

        acc4 = tl.zeros([BN, BD], dtype=tl.float32)
        acc8 = tl.zeros([BN, BD], dtype=tl.float32)
        acc12 = tl.zeros([BN, BD], dtype=tl.float32)

        for k in range(0, 12):
            src_n = offs_n64 - k
            valid_n = mask_n & (src_n >= ds) & (src_n >= 0)
            src_clamped = tl.maximum(src_n, 0)
            xk = tl.load(
                X_ptr + src_clamped[:, None] * sxn + offs_d64[None, :],
                mask=valid_n[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            w12_k = tl.load(W_ptr + (12 + k) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
            acc12 += xk * w12_k[None, :]
            if k < 8:
                w8_k = tl.load(W_ptr + (4 + k) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                acc8 += xk * w8_k[None, :]
            if k < 4:
                w4_k = tl.load(W_ptr + k * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                acc4 += xk * w4_k[None, :]

        mask_nd = mask_n[:, None] & mask_d[None, :]
        base_y = Y_ptr + offs_n64[:, None] * syn + offs_d64[None, :]
        tl.store(base_y, acc4.to(Y_ptr.dtype.element_ty), mask=mask_nd)
        tl.store(base_y + D, acc8.to(Y_ptr.dtype.element_ty), mask=mask_nd)
        tl.store(base_y + 2 * D, acc12.to(Y_ptr.dtype.element_ty), mask=mask_nd)

    @triton.jit
    def _hydra_msconv_bwd_dx_kernel(
        DY_ptr,
        W_ptr,
        DE_ptr,
        DX_ptr,
        sdyn,
        sdxn,
        N,
        D,
        BN: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_n = offs_n < N
        mask_d = offs_d < D

        de = tl.load(DE_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        offs_n64 = offs_n.to(tl.int64)
        offs_d64 = offs_d.to(tl.int64)

        dx = tl.zeros([BN, BD], dtype=tl.float32)
        for k in range(0, 12):
            dst_n = offs_n64 + k
            valid_n = mask_n & (dst_n < de) & (dst_n < N)
            dst_clamped = tl.minimum(dst_n, tl.maximum(N - 1, 0))
            mask_kd = valid_n[:, None] & mask_d[None, :]
            base_dy = DY_ptr + dst_clamped[:, None] * sdyn + offs_d64[None, :]

            dy12 = tl.load(base_dy + 2 * D, mask=mask_kd, other=0.0).to(tl.float32)
            w12_k = tl.load(W_ptr + (12 + k) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
            contrib = dy12 * w12_k[None, :]

            if k < 8:
                dy8 = tl.load(base_dy + D, mask=mask_kd, other=0.0).to(tl.float32)
                w8_k = tl.load(W_ptr + (4 + k) * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                contrib += dy8 * w8_k[None, :]
            if k < 4:
                dy4 = tl.load(base_dy, mask=mask_kd, other=0.0).to(tl.float32)
                w4_k = tl.load(W_ptr + k * D + offs_d64, mask=mask_d, other=0.0).to(tl.float32)
                contrib += dy4 * w4_k[None, :]
            dx += contrib

        tl.store(
            DX_ptr + offs_n64[:, None] * sdxn + offs_d64[None, :],
            dx.to(DX_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _hydra_msconv_bwd_dw_kernel(
        X_ptr,
        DY_ptr,
        DS_ptr,
        DW_PART_ptr,
        sxn,
        sdyn,
        N,
        D,
        N_PER_SPLIT,
        BN: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < D
        offs_d64 = offs_d.to(tl.int64)

        n_lo = pid_s * N_PER_SPLIT
        n_hi = tl.minimum(N, n_lo + N_PER_SPLIT)
        base_out = DW_PART_ptr + pid_s.to(tl.int64) * (24 * D)

        # Rolled outer tap loop keeps only 3 x [BD] fp32 accumulators live -> zero register spills on SM90
        for k in range(0, 12):
            acc12 = tl.zeros([BD], dtype=tl.float32)
            acc8 = tl.zeros([BD], dtype=tl.float32)
            acc4 = tl.zeros([BD], dtype=tl.float32)
            for n0 in range(n_lo, n_hi, BN):
                offs_n = n0 + tl.arange(0, BN)
                mask_n = offs_n < n_hi
                ds = tl.load(DS_ptr + offs_n, mask=mask_n, other=N).to(tl.int64)
                offs_n64 = offs_n.to(tl.int64)
                src_n = offs_n64 - k
                valid_n = mask_n & (src_n >= ds) & (src_n >= 0)
                src_clamped = tl.maximum(src_n, 0)
                mask_kd = valid_n[:, None] & mask_d[None, :]

                xk = tl.load(
                    X_ptr + src_clamped[:, None] * sxn + offs_d64[None, :],
                    mask=mask_kd,
                    other=0.0,
                ).to(tl.float32)
                base_dy = DY_ptr + offs_n64[:, None] * sdyn + offs_d64[None, :]
                dy12 = tl.load(base_dy + 2 * D, mask=mask_kd, other=0.0).to(tl.float32)
                acc12 += tl.sum(xk * dy12, axis=0)
                if k < 8:
                    dy8 = tl.load(base_dy + D, mask=mask_kd, other=0.0).to(tl.float32)
                    acc8 += tl.sum(xk * dy8, axis=0)
                if k < 4:
                    dy4 = tl.load(base_dy, mask=mask_kd, other=0.0).to(tl.float32)
                    acc4 += tl.sum(xk * dy4, axis=0)

            tl.store(base_out + (12 + k) * D + offs_d64, acc12, mask=mask_d)
            if k < 8:
                tl.store(base_out + (4 + k) * D + offs_d64, acc8, mask=mask_d)
            if k < 4:
                tl.store(base_out + k * D + offs_d64, acc4, mask=mask_d)


def _use_triton_hydra(x: torch.Tensor) -> bool:
    if not HAS_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    return x.is_cuda


def _hydra_msconv_fwd_impl(
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> torch.Tensor:
    if not _use_triton_hydra(x):
        return hydra_msconv_ref(x, taps24, doc_start, doc_end)
    x_c = x.contiguous()
    N, D = x_c.shape
    w_c = taps24.reshape(24, D).float().contiguous()
    ds_c = doc_start.to(torch.int32).contiguous()
    y = torch.empty((N, 3 * D), dtype=x_c.dtype, device=x_c.device)
    if N == 0:
        return y
    BN, BD = 64, 64
    grid = (triton.cdiv(N, BN), triton.cdiv(D, BD))
    _hydra_msconv_fwd_kernel[grid](
        x_c, w_c, ds_c, y,
        x_c.stride(0), y.stride(0),
        N, D,
        BN=BN, BD=BD,
        num_warps=8, num_stages=2,
    )
    return y


def _hydra_msconv_bwd_impl(
    dy: torch.Tensor,
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _use_triton_hydra(x):
        with torch.enable_grad():
            x_g = x.detach().requires_grad_(True)
            w_g = taps24.detach().requires_grad_(True)
            y_g = hydra_msconv_ref(x_g, w_g, doc_start, doc_end)
            dx, dw = torch.autograd.grad(y_g, (x_g, w_g), dy)
        return dx.to(x.dtype).contiguous(), dw.to(taps24.dtype).contiguous()

    dy_c = dy.contiguous()
    x_c = x.contiguous()
    N, D = x_c.shape
    w_c = taps24.reshape(24, D).float().contiguous()
    ds_c = doc_start.to(torch.int32).contiguous()
    de_c = doc_end.to(torch.int32).contiguous()
    dx = torch.empty((N, D), dtype=x.dtype, device=x.device)
    if N == 0:
        return dx, taps24.new_zeros(taps24.shape)

    BN, BD = 64, 64
    grid_dx = (triton.cdiv(N, BN), triton.cdiv(D, BD))
    _hydra_msconv_bwd_dx_kernel[grid_dx](
        dy_c, w_c, de_c, dx,
        dy_c.stride(0), dx.stride(0),
        N, D,
        BN=BN, BD=BD,
        num_warps=8, num_stages=2,
    )

    n_splits = min(32, max(1, triton.cdiv(N, 1024)))
    n_per_split = triton.cdiv(N, n_splits)
    dw_part = torch.zeros((n_splits, 24, D), dtype=torch.float32, device=x_c.device)
    grid_dw = (triton.cdiv(D, BD), n_splits)
    _hydra_msconv_bwd_dw_kernel[grid_dw](
        x_c, dy_c, ds_c, dw_part,
        x_c.stride(0), dy_c.stride(0),
        N, D, n_per_split,
        BN=BN, BD=BD,
        num_warps=4, num_stages=2,
    )
    dw = dw_part.sum(dim=0).reshape_as(taps24).to(taps24.dtype).contiguous()
    return dx, dw


@torch.library.custom_op("sr09::hydra_msconv", mutates_args=())
def _hydra_msconv_op(
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> torch.Tensor:
    return _hydra_msconv_fwd_impl(x, taps24, doc_start, doc_end)


@_hydra_msconv_op.register_fake
def _(
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], 3 * x.shape[1]))


@torch.library.custom_op("sr09::hydra_msconv_bwd", mutates_args=())
def _hydra_msconv_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _hydra_msconv_bwd_impl(dy, x, taps24, doc_start, doc_end)


@_hydra_msconv_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), taps24.new_empty(taps24.shape)


def _hydra_setup_ctx(ctx, inputs, output):
    x, taps24, doc_start, doc_end = inputs
    ctx.save_for_backward(x, taps24, doc_start, doc_end)


def _hydra_backward(ctx, dy):
    x, taps24, doc_start, doc_end = ctx.saved_tensors
    dx, dw = _hydra_msconv_bwd_op(dy, x, taps24, doc_start, doc_end)
    return dx, dw, None, None


_hydra_msconv_op.register_autograd(_hydra_backward, setup_context=_hydra_setup_ctx)


def hydra_msconv(
    x: torch.Tensor,
    taps24: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
) -> torch.Tensor:
    if not _use_triton_hydra(x):
        return hydra_msconv_ref(x, taps24, doc_start, doc_end)
    return _hydra_msconv_op(x, taps24, doc_start, doc_end)
