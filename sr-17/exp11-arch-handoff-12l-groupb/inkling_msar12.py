"""Fused `<eos>`-isolated K=12 unit-anchor causal depthwise convolution (`inkling_msar12.py`) for Boundary MSAR.

Computes exact multi-scale boundary depth source (NextTransformer / Group C `sr-66`):
    y[n, c] = (x[n, c] + sum_{r=0..11} w[r, c] * x[n - r, c] * 1[n - r >= doc_start[n]]).to(x.dtype)

Properties:
  - Zero-init `w12` ([12, 1, C] or [12, C]) is an exact identity at step 0 (`y == x`).
  - Strict `<eos>` document isolation using existing `doc_start: int32[N]` (`0` extra mask tensors).
  - Exact FP32 accumulation, BF16 or FP32 I/O.
  - Deterministic backward (`dx` + tiled `dw_part[grid_g, 12, C].sum(0)` -> `0` atomics).
  - Loop-carried `tl.static_range` keeps SM90 register usage minimal (`0B` spills).
  - Registered as opaque `torch.library.custom_op` (`0` Dynamo graph breaks under `torch.compile`).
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
    _HAS_TRITON = False

MSAR_K = 12
FWD_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages)
BWD_CFG = (16, 64, 4, 2)
BWD_TILES = 16


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if (t.ndim == 2 and t.stride(-1) == 1) else t.contiguous()


if _HAS_TRITON:
    @triton.jit
    def _msar12_fwd_kernel(
        X_ptr, W_ptr, DS_ptr, OUT_ptr,
        stride_xn, stride_on,
        N, C,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < C
        mc2 = mask_n[:, None] & mask_c[None, :]

        ds = tl.load(DS_ptr + rows, mask=mask_n, other=N)
        x0 = tl.load(
            X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=mc2, other=0.0,
        ).to(tl.float32)
        w0 = tl.load(W_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
        acc = x0 * (1.0 + w0[None, :])

        for r in tl.static_range(1, K):
            valid_r = mask_n & (rows >= r) & ((rows - r) >= ds)
            pr = tl.maximum(rows - r, 0)
            xr = tl.load(
                X_ptr + pr[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=valid_r[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            wr = tl.load(W_ptr + r * C + cols, mask=mask_c, other=0.0).to(tl.float32)
            acc = acc + xr * wr[None, :]

        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            acc.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _msar12_bwd_dx_kernel(
        DY_ptr, W_ptr, DS_ptr, DX_ptr,
        stride_gn, stride_dxn,
        N, C,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < C
        mc2 = mask_n[:, None] & mask_c[None, :]

        dy0 = tl.load(
            DY_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :],
            mask=mc2, other=0.0,
        ).to(tl.float32)
        w0 = tl.load(W_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
        acc = dy0 * (1.0 + w0[None, :])

        for r in tl.static_range(1, K):
            pr = rows + r
            in_bounds = mask_n & (pr < N)
            ds_pr = tl.load(DS_ptr + pr, mask=in_bounds, other=N + 1)
            valid_r = in_bounds & (ds_pr <= rows)
            dyr = tl.load(
                DY_ptr + pr[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=valid_r[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            wr = tl.load(W_ptr + r * C + cols, mask=mask_c, other=0.0).to(tl.float32)
            acc = acc + dyr * wr[None, :]

        tl.store(
            DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :],
            acc.to(DX_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _msar12_bwd_dw_kernel(
        DY_ptr, X_ptr, DS_ptr, DW_PART_ptr,
        stride_gn, stride_xn,
        N, C,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_r = tl.program_id(2)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C
        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        base_n = pid_g * (TILES * BLOCK_N)

        for t in range(TILES):
            rows = base_n + t * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = rows < N
            ds = tl.load(DS_ptr + rows, mask=mask_n, other=N)
            valid = mask_n & (rows >= pid_r) & ((rows - pid_r) >= ds)
            pr = tl.maximum(rows - pid_r, 0)
            m2 = valid[:, None] & mask_c[None, :]
            dy = tl.load(
                DY_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=m2, other=0.0,
            ).to(tl.float32)
            xr = tl.load(
                X_ptr + pr[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=m2, other=0.0,
            ).to(tl.float32)
            dw_acc = dw_acc + tl.sum(dy * xr, axis=0)

        tl.store(
            DW_PART_ptr + (pid_g * K + pid_r).to(tl.int64) * C + cols,
            dw_acc,
            mask=mask_c,
        )


def _msar12_ref_fwd(x: torch.Tensor, w2d: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    wf = w2d.float()
    N = xf.shape[0]
    K = wf.shape[0]
    pos = torch.arange(N, device=xf.device, dtype=doc_start.dtype)
    y = xf * (1.0 + wf[0])
    for r in range(1, K):
        if r >= N:
            break
        valid = ((pos[r:] - r) >= doc_start[r:]).to(xf.dtype).unsqueeze(-1)
        y[r:] = y[r:] + xf[:-r] * valid * wf[r]
    return y.to(x.dtype)


def _msar12_ref_bwd(
    dy: torch.Tensor, x: torch.Tensor, w2d: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dyf = dy.float()
    xf = x.float()
    wf = w2d.float()
    N = xf.shape[0]
    K = wf.shape[0]
    pos = torch.arange(N, device=xf.device, dtype=doc_start.dtype)
    dx = dyf * (1.0 + wf[0])
    dw = torch.zeros_like(wf)
    dw[0] = (dyf * xf).sum(dim=0)
    for r in range(1, K):
        if r >= N:
            break
        valid = ((pos[r:] - r) >= doc_start[r:]).to(xf.dtype).unsqueeze(-1)
        dw[r] = (dyf[r:] * xf[:-r] * valid).sum(dim=0)
        dx[:-r] = dx[:-r] + dyf[r:] * valid * wf[r]
    return dx.to(x.dtype), dw.to(w2d.dtype)


@torch.library.custom_op("nanotb_inkling::msar12_fwd", mutates_args=())
def _msar12_fwd_op(x: torch.Tensor, w2d: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or not _use_triton(x):
        return _msar12_ref_fwd(x, w2d, doc_start).contiguous()
    x_c = _prep_2d(x)
    w_c = w2d.float().contiguous()
    ds_c = doc_start.to(torch.int32).contiguous()
    out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _msar12_fwd_kernel[grid](
        x_c, w_c, ds_c, out,
        x_c.stride(0), out.stride(0),
        N, C,
        K=MSAR_K, BLOCK_N=bn, BLOCK_C=bc,
        num_warps=nw, num_stages=ns,
    )
    return out


@_msar12_fwd_op.register_fake
def _msar12_fwd_fake(x: torch.Tensor, w2d: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("nanotb_inkling::msar12_bwd", mutates_args=())
def _msar12_bwd_op(
    dy: torch.Tensor, x: torch.Tensor, w2d: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or not _use_triton(x):
        dx_r, dw_r = _msar12_ref_bwd(dy, x, w2d, doc_start)
        return dx_r.contiguous(), dw_r.contiguous()
    dy_c = _prep_2d(dy)
    x_c = _prep_2d(x)
    w_c = w2d.float().contiguous()
    ds_c = doc_start.to(torch.int32).contiguous()
    dx = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device)
    bn, bc, nw, ns = BWD_CFG
    grid_dx = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _msar12_bwd_dx_kernel[grid_dx](
        dy_c, w_c, ds_c, dx,
        dy_c.stride(0), dx.stride(0),
        N, C,
        K=MSAR_K, BLOCK_N=bn, BLOCK_C=bc,
        num_warps=nw, num_stages=ns,
    )
    grid_g = triton.cdiv(N, bn * BWD_TILES)
    dw_part = torch.empty((grid_g, MSAR_K, C), device=x.device, dtype=torch.float32)
    grid_dw = (grid_g, triton.cdiv(C, bc), MSAR_K)
    _msar12_bwd_dw_kernel[grid_dw](
        dy_c, x_c, ds_c, dw_part,
        dy_c.stride(0), x_c.stride(0),
        N, C,
        K=MSAR_K, BLOCK_N=bn, BLOCK_C=bc, TILES=BWD_TILES,
        num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(dim=0).to(w2d.dtype).contiguous()
    return dx, dw


@_msar12_bwd_op.register_fake
def _msar12_bwd_fake(
    dy: torch.Tensor, x: torch.Tensor, w2d: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(w2d.shape, dtype=w2d.dtype, device=w2d.device),
    )


def _setup_ctx(ctx, inputs, output):
    x, w2d, doc_start = inputs
    ctx.save_for_backward(x, w2d, doc_start)


def _backward(ctx, dy):
    x, w2d, doc_start = ctx.saved_tensors
    dx, dw = _msar12_bwd_op(dy, x, w2d, doc_start)
    return dx, dw, None


_msar12_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


def msar12_conv(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    """Exact `<eos>`-isolated K=12 unit-anchor causal depthwise conv (`w12` shape `[12, 1, C]` or `[12, C]`)."""
    w2d = w12.squeeze(1) if w12.ndim == 3 else w12
    assert w2d.shape[0] == MSAR_K, f"Expected K={MSAR_K}, got {tuple(w2d.shape)}"
    return _msar12_fwd_op(x, w2d, doc_start)
