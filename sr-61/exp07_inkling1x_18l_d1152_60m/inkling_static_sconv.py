"""Fused 4-tap causal short convolution (`static_sconv`) for Inkling 2 Mini (Group D, sr-54, issue #1ad04e8).

Replaces `/opt/start/arch/inkling_2_mini/model.py::static_sconv`, which executes 88 times per forward
(20 sliding visits x 4 [k, v, post_attn, post_mlp] + 4 full visits x 2 [post_attn, post_mlp]) plus
loop-checkpoint replays and 88 backward calls.

Two drop-in entry points (both wrapped as opaque `torch.library.custom_op`s so `M.compile_blocks()`
traces without graph breaks and Inductor never fuses multi-lag N-reductions across RMSNorm/clip):

1. Zero-signature-change drop-in for stock `model.py`:
       import model as M, inkling_static_sconv
       inkling_static_sconv.patch(M)   # before M.compile_blocks()

2. Direct `doc_start: int32[N]` entry point (zero `same1..3` mask tensors):
       from inkling_static_sconv import static_sconv_triton
       y = static_sconv_triton(x, w3, doc_start)

Semantics (exact FP32 accumulation, BF16 or FP32 I/O, isolated at `<eos>` boundaries):
    y[n, c] = ((sum_{lag=0..3} w3[lag, 0, c] * x[n - lag, c] * same_doc(n, n - lag) + x[n, c]) / sqrt(5)).to(x.dtype)
Backward computes `dx` and deterministic per-program partial sums `dw_part[grid_n, 4, C]` in one pass (no atomics).
"""
from __future__ import annotations

import math
import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_INV_SQRT5 = 1.0 / math.sqrt(5.0)

# Tuned for Hopper SM90 (checked via offline_compile.py: ~64-80 regs, zero stack spills, high SM occupancy).
FWD_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages)
BWD_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages)
BWD_TILES = 16


_TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


if _HAS_TRITON:
    @triton.jit
    def _static_sconv_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, DS_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_sqrt5,
        USE_DOC_START: tl.constexpr,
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

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        xf0 = tl.load(
            X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=mc2, other=0.0,
        ).to(tl.float32)
        y = xf0 * w0[None, :]

        if USE_DOC_START:
            ds = tl.load(DS_ptr + rows, mask=mask_n, other=N)

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        if USE_DOC_START:
            s1 = tl.where(v1 & ((rows - 1) >= ds), 1.0, 0.0)
        else:
            s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
        x1 = tl.load(
            X_ptr + p1[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v1[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        if USE_DOC_START:
            s2 = tl.where(v2 & ((rows - 2) >= ds), 1.0, 0.0)
        else:
            s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
        x2 = tl.load(
            X_ptr + p2[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v2[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        if USE_DOC_START:
            s3 = tl.where(v3 & ((rows - 3) >= ds), 1.0, 0.0)
        else:
            s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
        x3 = tl.load(
            X_ptr + p3[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v3[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3[None, :]

        out = (y + xf0) * inv_sqrt5
        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            out.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _static_sconv_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, DS_ptr,
        DX_ptr, DW_PART_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C, inv_sqrt5,
        USE_DOC_START: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for tile in tl.range(0, TILES, loop_unroll_factor=1):
            rows = (pid_g * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_m = rows < N
            mc2 = mask_m[:, None] & mask_c[None, :]

            xm = tl.load(
                X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=mc2, other=0.0,
            ).to(tl.float32)
            gm = tl.load(
                DY_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=mc2, other=0.0,
            ).to(tl.float32) * inv_sqrt5

            dx = gm + gm * w0[None, :]
            dw0 += tl.sum(gm * xm, axis=0)

            v1 = rows + 1 < N
            n1 = tl.minimum(rows + 1, N - 1)
            g1 = tl.load(
                DY_ptr + n1[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=v1[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32) * inv_sqrt5
            if USE_DOC_START:
                ds1 = tl.load(DS_ptr + n1, mask=v1, other=N)
                s1 = tl.where(v1 & (rows >= ds1), 1.0, 0.0)
            else:
                s1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
            dx = dx + (g1 * w1[None, :]) * s1[:, None]
            dw1 += tl.sum(g1 * (xm * s1[:, None]), axis=0)

            v2 = rows + 2 < N
            n2 = tl.minimum(rows + 2, N - 1)
            g2 = tl.load(
                DY_ptr + n2[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=v2[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32) * inv_sqrt5
            if USE_DOC_START:
                ds2 = tl.load(DS_ptr + n2, mask=v2, other=N)
                s2 = tl.where(v2 & (rows >= ds2), 1.0, 0.0)
            else:
                s2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
            dx = dx + (g2 * w2[None, :]) * s2[:, None]
            dw2 += tl.sum(g2 * (xm * s2[:, None]), axis=0)

            v3 = rows + 3 < N
            n3 = tl.minimum(rows + 3, N - 1)
            g3 = tl.load(
                DY_ptr + n3[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=v3[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32) * inv_sqrt5
            if USE_DOC_START:
                ds3 = tl.load(DS_ptr + n3, mask=v3, other=N)
                s3 = tl.where(v3 & (rows >= ds3), 1.0, 0.0)
            else:
                s3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
            dx = dx + (g3 * w3[None, :]) * s3[:, None]
            dw3 += tl.sum(g3 * (xm * s3[:, None]), axis=0)

            tl.store(
                DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :],
                dx.to(DX_ptr.dtype.element_ty),
                mask=mc2,
            )

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)


def _safe_mask_ptr(m: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback, 0
    return m, m.stride(0)


def _cpu_fwd_same(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor) -> torch.Tensor:
    N, _ = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if N > 1:
        y[1:] = y[1:] + (xf[:-1] * same1) * wf[1]
    if N > 2:
        y[2:] = y[2:] + (xf[:-2] * same2) * wf[2]
    if N > 3:
        y[3:] = y[3:] + (xf[:-3] * same3) * wf[3]
    return ((y + xf) * _INV_SQRT5).to(x.dtype)


def _cpu_bwd_same(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float() * _INV_SQRT5
    dx = g + g * wf[0]
    dw = torch.empty((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] = dx[:-lag] + (g[lag:] * wf[lag]) * same
            dw[lag] = (g[lag:] * (xf[:-lag] * same)).sum(dim=0)
        else:
            dw[lag].zero_()
    return dx.to(x.dtype), dw.view_as(w3).to(w3.dtype).contiguous()


@torch.library.custom_op("sr54::static_sconv", mutates_args=())
def static_sconv_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return x.clone()
    if not _use_triton(x):
        return _cpu_fwd_same(x, w3, same1, same2, same3)
    x2 = _prep_2d(x)
    w_c = w3.reshape(4, C).contiguous()
    out = torch.empty_like(x2)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _static_sconv_fwd_kernel[grid](
        x2, w_c, s1_p, s2_p, s3_p, x2, out,
        x2.stride(0), st1, st2, st3, out.stride(0),
        N, C, _INV_SQRT5,
        USE_DOC_START=False, BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@static_sconv_fwd_op.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty_like(x)


@torch.library.custom_op("sr54::static_sconv_bwd", mutates_args=())
def static_sconv_bwd_op(
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.zeros_like(x), torch.zeros_like(w3).contiguous()
    if not _use_triton(x):
        return _cpu_bwd_same(gy, x, w3, same1, same2, same3)
    x2 = _prep_2d(x)
    g2 = _prep_2d(gy)
    w_c = w3.reshape(4, C).contiguous()
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    bn, bc, nw, ns = BWD_CFG
    tiles_eff = 2 if (not x.is_cuda) else BWD_TILES
    grid_n = triton.cdiv(N, bn * tiles_eff)
    dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x.device)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    _static_sconv_bwd_kernel[(grid_n, triton.cdiv(C, bc))](
        g2, x2, w_c, s1_p, s2_p, s3_p, x2,
        dx, dw_part,
        g2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0),
        N, C, _INV_SQRT5,
        USE_DOC_START=False, BLOCK_N=bn, BLOCK_C=bc, TILES=tiles_eff, num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(dim=0).reshape(w3.shape).to(w3.dtype).contiguous()
    return dx, dw


@static_sconv_bwd_op.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty_like(x), torch.empty_like(w3).contiguous()


def _setup_same(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _backward_same(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None


static_sconv_fwd_op.register_autograd(_backward_same, setup_context=_setup_same)


@torch.library.custom_op("sr54::static_sconv_ds", mutates_args=())
def static_sconv_ds_fwd_op(x: torch.Tensor, w3: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return x.clone()
    ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    if not _use_triton(x):
        idx = torch.arange(N, device=x.device, dtype=torch.int32)
        s1 = (idx[:-1] >= ds[1:]).float().unsqueeze(-1) if N > 1 else x.new_zeros((0, 1), dtype=torch.float32)
        s2 = (idx[:-2] >= ds[2:]).float().unsqueeze(-1) if N > 2 else x.new_zeros((0, 1), dtype=torch.float32)
        s3 = (idx[:-3] >= ds[3:]).float().unsqueeze(-1) if N > 3 else x.new_zeros((0, 1), dtype=torch.float32)
        return _cpu_fwd_same(x, w3, s1, s2, s3)
    x2 = _prep_2d(x)
    w_c = w3.reshape(4, C).contiguous()
    out = torch.empty_like(x2)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _static_sconv_fwd_kernel[grid](
        x2, w_c, x2, x2, x2, ds, out,
        x2.stride(0), 0, 0, 0, out.stride(0),
        N, C, _INV_SQRT5,
        USE_DOC_START=True, BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@static_sconv_ds_fwd_op.register_fake
def _(x, w3, doc_start):
    return torch.empty_like(x)


@torch.library.custom_op("sr54::static_sconv_ds_bwd", mutates_args=())
def static_sconv_ds_bwd_op(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.zeros_like(x), torch.zeros_like(w3).contiguous()
    ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    if not _use_triton(x):
        idx = torch.arange(N, device=x.device, dtype=torch.int32)
        s1 = (idx[:-1] >= ds[1:]).float().unsqueeze(-1) if N > 1 else x.new_zeros((0, 1), dtype=torch.float32)
        s2 = (idx[:-2] >= ds[2:]).float().unsqueeze(-1) if N > 2 else x.new_zeros((0, 1), dtype=torch.float32)
        s3 = (idx[:-3] >= ds[3:]).float().unsqueeze(-1) if N > 3 else x.new_zeros((0, 1), dtype=torch.float32)
        return _cpu_bwd_same(gy, x, w3, s1, s2, s3)
    x2 = _prep_2d(x)
    g2 = _prep_2d(gy)
    w_c = w3.reshape(4, C).contiguous()
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    bn, bc, nw, ns = BWD_CFG
    tiles_eff = 2 if (not x.is_cuda) else BWD_TILES
    grid_n = triton.cdiv(N, bn * tiles_eff)
    dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x.device)
    _static_sconv_bwd_kernel[(grid_n, triton.cdiv(C, bc))](
        g2, x2, w_c, x2, x2, x2, ds,
        dx, dw_part,
        g2.stride(0), x2.stride(0), 0, 0, 0, dx.stride(0),
        N, C, _INV_SQRT5,
        USE_DOC_START=True, BLOCK_N=bn, BLOCK_C=bc, TILES=tiles_eff, num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(dim=0).reshape(w3.shape).to(w3.dtype).contiguous()
    return dx, dw


@static_sconv_ds_bwd_op.register_fake
def _(gy, x, w3, doc_start):
    return torch.empty_like(x), torch.empty_like(w3).contiguous()


def _setup_ds(ctx, inputs, output):
    x, w3, doc_start = inputs
    ctx.save_for_backward(x, w3, doc_start)


def _backward_ds(ctx, gy):
    x, w3, doc_start = ctx.saved_tensors
    dx, dw = static_sconv_ds_bwd_op(gy, x, w3, doc_start)
    return dx, dw, None


static_sconv_ds_fwd_op.register_autograd(_backward_ds, setup_context=_setup_ds)


def static_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Drop-in replacement for `model.static_sconv(x, w3, same1, same2, same3)`."""
    return static_sconv_fwd_op(x, w3, same1, same2, same3)


def static_sconv_triton(x: torch.Tensor, w3: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    """Direct `doc_start: int32[N]` causal 4-tap short conv (no `same1..3` buffers required)."""
    return static_sconv_ds_fwd_op(x, w3, doc_start)


def static_sconv_ref(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Verbatim copy of `/opt/start/arch/inkling_2_mini/model.py::static_sconv`."""
    import torch.nn.functional as F
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * _INV_SQRT5).to(x.dtype)


def patch(M):
    """Replace `M.static_sconv` before `M.compile_blocks()`."""
    M.static_sconv = static_sconv
    return M


# ==============================================================================
# Opaque 3-Tap Zero-Init Residual Causal Depthwise Conv (`Canon-D`, sr-08 #45e5edb)
# y[n, c] = (x[n, c] + sum_{lag=1..3} w[lag-1, 0, c] * x[n - lag, c] * same_lag[n - lag]).to(x.dtype)
# ==============================================================================
if _HAS_TRITON:
    @triton.jit
    def _canon_d_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C,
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

        w1 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        y = tl.load(
            X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=mc2, other=0.0,
        ).to(tl.float32)

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
        x1 = tl.load(
            X_ptr + p1[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v1[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
        x2 = tl.load(
            X_ptr + p2[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v2[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
        x3 = tl.load(
            X_ptr + p3[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=v3[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3[None, :]

        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            y.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _canon_d_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w1 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for tile in tl.range(0, TILES, loop_unroll_factor=1):
            rows = (pid_g * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_m = rows < N
            mc2 = mask_m[:, None] & mask_c[None, :]

            xm = tl.load(
                X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=mc2, other=0.0,
            ).to(tl.float32)
            dx = tl.load(
                DY_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=mc2, other=0.0,
            ).to(tl.float32)

            v1 = rows + 1 < N
            n1 = tl.minimum(rows + 1, N - 1)
            g1 = tl.load(
                DY_ptr + n1[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=v1[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            s1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
            dx = dx + (g1 * w1[None, :]) * s1[:, None]
            dw1 += tl.sum(g1 * (xm * s1[:, None]), axis=0)

            v2 = rows + 2 < N
            n2 = tl.minimum(rows + 2, N - 1)
            g2 = tl.load(
                DY_ptr + n2[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=v2[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            s2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
            dx = dx + (g2 * w2[None, :]) * s2[:, None]
            dw2 += tl.sum(g2 * (xm * s2[:, None]), axis=0)

            v3 = rows + 3 < N
            n3 = tl.minimum(rows + 3, N - 1)
            g3 = tl.load(
                DY_ptr + n3[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=v3[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            s3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
            dx = dx + (g3 * w3[None, :]) * s3[:, None]
            dw3 += tl.sum(g3 * (xm * s3[:, None]), axis=0)

            tl.store(
                DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :],
                dx.to(DX_ptr.dtype.element_ty),
                mask=mc2,
            )

        base_dw = pid_g.to(tl.int64) * (3 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw3, mask=mask_c)


def _cpu_canon_d_fwd(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor) -> torch.Tensor:
    N, _ = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf.clone()
    if N > 1:
        y[1:] = y[1:] + (xf[:-1] * same1) * wf[0]
    if N > 2:
        y[2:] = y[2:] + (xf[:-2] * same2) * wf[1]
    if N > 3:
        y[3:] = y[3:] + (xf[:-3] * same3) * wf[2]
    return y.to(x.dtype)


def _cpu_canon_d_bwd(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float()
    dx = g.clone()
    dw = torch.empty((3, C), dtype=torch.float32, device=x.device)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] = dx[:-lag] + (g[lag:] * wf[lag - 1]) * same
            dw[lag - 1] = (g[lag:] * (xf[:-lag] * same)).sum(dim=0)
        else:
            dw[lag - 1].zero_()
    return dx.to(x.dtype), dw.view_as(w3).to(w3.dtype).contiguous()


@torch.library.custom_op("sr61::canon_d", mutates_args=())
def canon_d_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return x.clone()
    if not _use_triton(x):
        return _cpu_canon_d_fwd(x, w3, same1, same2, same3)
    x2 = _prep_2d(x)
    w_c = w3.reshape(3, C).contiguous()
    out = torch.empty_like(x2)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _canon_d_fwd_kernel[grid](
        x2, w_c, s1_p, s2_p, s3_p, out,
        x2.stride(0), st1, st2, st3, out.stride(0),
        N, C,
        BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@canon_d_fwd_op.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty_like(x)


@torch.library.custom_op("sr61::canon_d_bwd", mutates_args=())
def canon_d_bwd_op(
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.zeros_like(x), torch.zeros_like(w3).contiguous()
    if not _use_triton(x):
        return _cpu_canon_d_bwd(gy, x, w3, same1, same2, same3)
    x2 = _prep_2d(x)
    g2 = _prep_2d(gy)
    w_c = w3.reshape(3, C).contiguous()
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    bn, bc, nw, ns = BWD_CFG
    tiles_eff = 2 if (not x.is_cuda) else BWD_TILES
    grid_n = triton.cdiv(N, bn * tiles_eff)
    dw_part = torch.empty((grid_n, 3, C), dtype=torch.float32, device=x.device)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    _canon_d_bwd_kernel[(grid_n, triton.cdiv(C, bc))](
        g2, x2, w_c, s1_p, s2_p, s3_p,
        dx, dw_part,
        g2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0),
        N, C,
        BLOCK_N=bn, BLOCK_C=bc, TILES=tiles_eff, num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(dim=0).reshape(w3.shape).to(w3.dtype).contiguous()
    return dx, dw


@canon_d_bwd_op.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty_like(x), torch.empty_like(w3).contiguous()


def _setup_canon_d(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _backward_canon_d(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = canon_d_bwd_op(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None


canon_d_fwd_op.register_autograd(_backward_canon_d, setup_context=_setup_canon_d)


def canon_d(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Zero-init 3-tap `<eos>`-isolated residual causal depthwise conv (`Canon-D`)."""
    return canon_d_fwd_op(x, w3, same1, same2, same3)
