"""<eos>-Isolated 12-Tap Unit-Anchor Multi-Scale Attention-Residual Depth Source (`BoundaryMSAR12`).

Provides a zero-table, strictly causal, document-isolated (`doc_start` / `doc_end`) 12-tap depthwise filter
at `BlockAttnRes` super-boundaries (`[L0, L6, L12]` on `18L`, `[L0, L4, L8, L12]` on `16L`), giving every
downstream `BlockAttnRes` query access to both the instantaneous block residual and a multi-horizon local
trajectory summary without exceeding `MAX_FUSED_BLOCKS = 12` in `inkling_attnres`.

All custom-op outputs allocate contiguous `torch.empty((N, C), ...)` buffers matching `@register_fake`
(`KERNELS.md` Guard #3 — never `torch.empty_like`).
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _use_triton_msar(x: torch.Tensor) -> bool:
    return bool(
        _HAS_TRITON
        and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
    )


if _HAS_TRITON:
    @triton.jit
    def _msar12_fwd_kernel(
        X_ptr,
        W_ptr,
        DS_ptr,
        Out_ptr,
        stride_xn,
        stride_wr,
        stride_on,
        N,
        C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C

        ds = tl.load(DS_ptr + offs_n, mask=mask_n, other=N).to(tl.int32)
        x0 = tl.load(
            X_ptr + offs_n[:, None] * stride_xn + offs_c[None, :],
            mask=mask_n[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)
        w0 = tl.load(W_ptr + 0 * stride_wr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc = x0 + x0 * w0[None, :]

        for r in tl.static_range(1, 12):
            src_n = offs_n - r
            valid_r = mask_n & (src_n >= ds) & (src_n >= 0)
            xr = tl.load(
                X_ptr + src_n[:, None] * stride_xn + offs_c[None, :],
                mask=valid_r[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            wr = tl.load(W_ptr + r * stride_wr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc += xr * wr[None, :]

        tl.store(
            Out_ptr + offs_n[:, None] * stride_on + offs_c[None, :],
            acc.to(Out_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _msar12_bwd_dx_kernel(
        GY_ptr,
        W_ptr,
        DE_ptr,
        DX_ptr,
        stride_gn,
        stride_wr,
        stride_dxn,
        N,
        C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C

        de = tl.load(DE_ptr + offs_n, mask=mask_n, other=0).to(tl.int32)
        gy0 = tl.load(
            GY_ptr + offs_n[:, None] * stride_gn + offs_c[None, :],
            mask=mask_n[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)
        w0 = tl.load(W_ptr + 0 * stride_wr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc = gy0 + gy0 * w0[None, :]

        for r in tl.static_range(1, 12):
            dst_n = offs_n + r
            valid_r = mask_n & (dst_n < de) & (dst_n < N)
            gyr = tl.load(
                GY_ptr + dst_n[:, None] * stride_gn + offs_c[None, :],
                mask=valid_r[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            wr = tl.load(W_ptr + r * stride_wr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc += gyr * wr[None, :]

        tl.store(
            DX_ptr + offs_n[:, None] * stride_dxn + offs_c[None, :],
            acc.to(DX_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _msar12_bwd_dw_kernel(
        GY_ptr,
        X_ptr,
        DS_ptr,
        DW_ptr,
        stride_gn,
        stride_xn,
        stride_dws,
        stride_dwr,
        N,
        C,
        NUM_SPLITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw4 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw5 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw6 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw7 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw8 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw9 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw10 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw11 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        row_base = pid_s * BLOCK_N
        step_n = NUM_SPLITS * BLOCK_N
        while row_base < N:
            offs_n = row_base + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            ds = tl.load(DS_ptr + offs_n, mask=mask_n, other=N).to(tl.int32)
            gy = tl.load(
                GY_ptr + offs_n[:, None] * stride_gn + offs_c[None, :],
                mask=mask_n[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            x0 = tl.load(
                X_ptr + offs_n[:, None] * stride_xn + offs_c[None, :],
                mask=mask_n[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            dw0 += tl.sum(gy * x0, axis=0)

            s1 = offs_n - 1
            m1 = mask_n & (s1 >= ds) & (s1 >= 0)
            dw1 += tl.sum(gy * tl.load(X_ptr + s1[:, None] * stride_xn + offs_c[None, :], mask=m1[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s2 = offs_n - 2
            m2 = mask_n & (s2 >= ds) & (s2 >= 0)
            dw2 += tl.sum(gy * tl.load(X_ptr + s2[:, None] * stride_xn + offs_c[None, :], mask=m2[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s3 = offs_n - 3
            m3 = mask_n & (s3 >= ds) & (s3 >= 0)
            dw3 += tl.sum(gy * tl.load(X_ptr + s3[:, None] * stride_xn + offs_c[None, :], mask=m3[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s4 = offs_n - 4
            m4 = mask_n & (s4 >= ds) & (s4 >= 0)
            dw4 += tl.sum(gy * tl.load(X_ptr + s4[:, None] * stride_xn + offs_c[None, :], mask=m4[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s5 = offs_n - 5
            m5 = mask_n & (s5 >= ds) & (s5 >= 0)
            dw5 += tl.sum(gy * tl.load(X_ptr + s5[:, None] * stride_xn + offs_c[None, :], mask=m5[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s6 = offs_n - 6
            m6 = mask_n & (s6 >= ds) & (s6 >= 0)
            dw6 += tl.sum(gy * tl.load(X_ptr + s6[:, None] * stride_xn + offs_c[None, :], mask=m6[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s7 = offs_n - 7
            m7 = mask_n & (s7 >= ds) & (s7 >= 0)
            dw7 += tl.sum(gy * tl.load(X_ptr + s7[:, None] * stride_xn + offs_c[None, :], mask=m7[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s8 = offs_n - 8
            m8 = mask_n & (s8 >= ds) & (s8 >= 0)
            dw8 += tl.sum(gy * tl.load(X_ptr + s8[:, None] * stride_xn + offs_c[None, :], mask=m8[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s9 = offs_n - 9
            m9 = mask_n & (s9 >= ds) & (s9 >= 0)
            dw9 += tl.sum(gy * tl.load(X_ptr + s9[:, None] * stride_xn + offs_c[None, :], mask=m9[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s10 = offs_n - 10
            m10 = mask_n & (s10 >= ds) & (s10 >= 0)
            dw10 += tl.sum(gy * tl.load(X_ptr + s10[:, None] * stride_xn + offs_c[None, :], mask=m10[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            s11 = offs_n - 11
            m11 = mask_n & (s11 >= ds) & (s11 >= 0)
            dw11 += tl.sum(gy * tl.load(X_ptr + s11[:, None] * stride_xn + offs_c[None, :], mask=m11[:, None] & mask_c[None, :], other=0.0).to(tl.float32), axis=0)

            row_base += step_n

        base = DW_ptr + pid_s * stride_dws + offs_c
        tl.store(base + 0 * stride_dwr, dw0, mask=mask_c)
        tl.store(base + 1 * stride_dwr, dw1, mask=mask_c)
        tl.store(base + 2 * stride_dwr, dw2, mask=mask_c)
        tl.store(base + 3 * stride_dwr, dw3, mask=mask_c)
        tl.store(base + 4 * stride_dwr, dw4, mask=mask_c)
        tl.store(base + 5 * stride_dwr, dw5, mask=mask_c)
        tl.store(base + 6 * stride_dwr, dw6, mask=mask_c)
        tl.store(base + 7 * stride_dwr, dw7, mask=mask_c)
        tl.store(base + 8 * stride_dwr, dw8, mask=mask_c)
        tl.store(base + 9 * stride_dwr, dw9, mask=mask_c)
        tl.store(base + 10 * stride_dwr, dw10, mask=mask_c)
        tl.store(base + 11 * stride_dwr, dw11, mask=mask_c)


def _cpu_msar12_fwd(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    out = torch.empty((N, C), dtype=x.dtype, device=x.device)
    if N == 0:
        return out
    xf = x.float().contiguous()
    wf = w12.reshape(12, C).float().contiguous()
    y = xf + xf * wf[0]
    if N > 1:
        idx = torch.arange(N, device=x.device, dtype=torch.int32)
        ds_i = doc_start.to(torch.int32)
        for r in range(1, min(12, N)):
            same_r = ((idx[r:] - r) >= ds_i[r:]).unsqueeze(-1).to(torch.float32)
            y[r:] = y[r:] + (xf[:-r] * same_r) * wf[r]
    out.copy_(y.to(x.dtype))
    return out


def _cpu_msar12_bwd(
    gy: torch.Tensor, x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    dx_out = torch.empty((N, C), dtype=x.dtype, device=x.device)
    dw_out = torch.empty(w12.shape, dtype=w12.dtype, device=w12.device)
    if N == 0:
        dw_out.zero_()
        return dx_out, dw_out
    gf = gy.float().contiguous()
    xf = x.float().contiguous()
    wf = w12.reshape(12, C).float().contiguous()
    dx = gf + gf * wf[0]
    dw = torch.zeros((12, C), dtype=torch.float32, device=x.device)
    dw[0] = (gf * xf).sum(dim=0)
    if N > 1:
        idx = torch.arange(N, device=x.device, dtype=torch.int32)
        ds_i = doc_start.to(torch.int32)
        de_i = doc_end.to(torch.int32)
        for r in range(1, min(12, N)):
            same_bwd = ((idx[:-r] + r) < de_i[:-r]).unsqueeze(-1).to(torch.float32)
            dx[:-r] = dx[:-r] + (gf[r:] * same_bwd) * wf[r]
            same_fwd = ((idx[r:] - r) >= ds_i[r:]).unsqueeze(-1).to(torch.float32)
            dw[r] = (gf[r:] * (xf[:-r] * same_fwd)).sum(dim=0)
    dx_out.copy_(dx.to(x.dtype))
    dw_out.copy_(dw.reshape(w12.shape).to(w12.dtype))
    return dx_out, dw_out


@torch.library.custom_op("sr32::msar12_fwd", mutates_args=())
def msar12_fwd(
    x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor
) -> torch.Tensor:
    N, C = x.shape
    out = torch.empty((N, C), dtype=x.dtype, device=x.device)
    if N == 0:
        return out
    if not _use_triton_msar(x):
        return _cpu_msar12_fwd(x, w12, doc_start)
    xc = x.contiguous()
    wc = w12.reshape(12, C).float().contiguous()
    dsc = doc_start.to(torch.int32).contiguous()
    block_n = 64
    block_c = 64
    grid = (triton.cdiv(N, block_n), triton.cdiv(C, block_c))
    _msar12_fwd_kernel[grid](
        xc, wc, dsc, out,
        xc.stride(0), wc.stride(0), out.stride(0),
        N, C,
        BLOCK_N=block_n, BLOCK_C=block_c,
        num_warps=4,
    )
    return out


@msar12_fwd.register_fake
def _(x, w12, doc_start, doc_end):
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr32::msar12_bwd", mutates_args=())
def msar12_bwd(
    gy: torch.Tensor, x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0:
        return (
            torch.empty((0, C), dtype=x.dtype, device=x.device),
            torch.zeros(w12.shape, dtype=w12.dtype, device=w12.device),
        )
    if not _use_triton_msar(x):
        return _cpu_msar12_bwd(gy, x, w12, doc_start, doc_end)
    gyc = gy.contiguous()
    xc = x.contiguous()
    wc = w12.reshape(12, C).float().contiguous()
    dsc = doc_start.to(torch.int32).contiguous()
    dec = doc_end.to(torch.int32).contiguous()

    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    block_n = 64
    block_c = 64
    grid_dx = (triton.cdiv(N, block_n), triton.cdiv(C, block_c))
    _msar12_bwd_dx_kernel[grid_dx](
        gyc, wc, dec, dx,
        gyc.stride(0), wc.stride(0), dx.stride(0),
        N, C,
        BLOCK_N=block_n, BLOCK_C=block_c,
        num_warps=4,
    )

    n_tiles = triton.cdiv(N, block_n)
    n_splits = 64 if n_tiles >= 64 else (16 if n_tiles >= 16 else 2)
    dw_part = torch.empty((n_splits, 12, C), dtype=torch.float32, device=x.device)
    grid_dw = (n_splits, triton.cdiv(C, block_c))
    _msar12_bwd_dw_kernel[grid_dw](
        gyc, xc, dsc, dw_part,
        gyc.stride(0), xc.stride(0), dw_part.stride(0), dw_part.stride(1),
        N, C,
        NUM_SPLITS=n_splits, BLOCK_N=block_n, BLOCK_C=block_c,
        num_warps=4,
    )
    dw = dw_part.sum(dim=0).reshape(w12.shape).to(w12.dtype).contiguous()
    return dx, dw


@msar12_bwd.register_fake
def _(gy, x, w12, doc_start, doc_end):
    return (
        torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device),
        torch.empty(w12.shape, dtype=w12.dtype, device=w12.device),
    )


def _msar12_setup_ctx(ctx, inputs, output):
    x, w12, doc_start, doc_end = inputs
    ctx.save_for_backward(x, w12, doc_start, doc_end)


def _msar12_backward(ctx, gy):
    x, w12, doc_start, doc_end = ctx.saved_tensors
    dx, dw = msar12_bwd(gy.contiguous(), x, w12, doc_start, doc_end)
    return dx, dw, None, None


msar12_fwd.register_autograd(_msar12_backward, setup_context=_msar12_setup_ctx)


def unit_msar_12tap(
    x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor
) -> torch.Tensor:
    """`<eos>`-isolated 12-tap unit-anchor causal filter `[N, C] -> [N, C]`."""
    return msar12_fwd(x, w12, doc_start, doc_end)
