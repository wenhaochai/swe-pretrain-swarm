"""Fused 4-tap causal short convolution (`static_sconv` & `unit_sconv`) for Inkling 2 Mini.

Upgraded with a zero-`tl.sum`, zero-SMEM 1D column-owned reverse shift-register backward kernel (`1x` `DY` HBM read
instead of `4x`, `0` cross-warp reductions) and collective-safe `self_check`.
Wrapped as opaque `torch.library.custom_op` so `compile_blocks()` traces without graph breaks.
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
    triton = None
    tl = None
    _HAS_TRITON = False

_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_TRITON_RUNTIME_OK = True

FWD_CFG = (16, 128, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages)
BWD_CHUNK_N = 128
BWD_BLOCK_C = 128


def _is_interpret() -> bool:
    if not _HAS_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    rt = getattr(getattr(triton, "knobs", None), "runtime", None)
    return bool(rt and getattr(rt, "interpret", False))


def set_triton_enabled(flag: bool) -> None:
    global _TRITON_RUNTIME_OK
    _TRITON_RUNTIME_OK = bool(flag)


def _use_triton(x: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and _TRITON_RUNTIME_OK and (x.is_cuda or _is_interpret()))


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


if _HAS_TRITON:
    @triton.jit
    def _static_sconv_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_sqrt5,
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
        y = xf0 * (1.0 + w0[None, :])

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

        out = y * inv_sqrt5
        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            out.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _static_sconv_bwd_1d_kernel(
        DY_ptr, X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C, inv_sqrt5,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C
        cols64 = cols.to(tl.int64)
        sgn = tl.full([], stride_gn, dtype=tl.int64)
        sxn = tl.full([], stride_xn, dtype=tl.int64)
        sdxn = tl.full([], stride_dxn, dtype=tl.int64)

        w0p1 = 1.0 + tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        n0 = pid_g * CHUNK_N
        t1 = n0 + CHUNK_N
        r1 = tl.minimum(t1, N - 1).to(tl.int64)
        r2 = tl.minimum(t1 + 1, N - 1).to(tl.int64)
        r3 = tl.minimum(t1 + 2, N - 1).to(tl.int64)
        g1 = tl.load(DY_ptr + r1 * sgn + cols64, mask=mask_c & (t1 < N), other=0.0).to(tl.float32) * inv_sqrt5
        g2 = tl.load(DY_ptr + r2 * sgn + cols64, mask=mask_c & ((t1 + 1) < N), other=0.0).to(tl.float32) * inv_sqrt5
        g3 = tl.load(DY_ptr + r3 * sgn + cols64, mask=mask_c & ((t1 + 2) < N), other=0.0).to(tl.float32) * inv_sqrt5

        for step in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            m = (t1 - 1) - step
            if m < N:
                m64 = m.to(tl.int64)
                g0 = tl.load(DY_ptr + m64 * sgn + cols64, mask=mask_c, other=0.0).to(tl.float32) * inv_sqrt5
                xm = tl.load(X_ptr + m64 * sxn + cols64, mask=mask_c, other=0.0).to(tl.float32)

                v1 = (m + 1) < N
                v2 = (m + 2) < N
                v3 = (m + 3) < N
                s1 = tl.load(S1_ptr + m64 * stride_s1, mask=v1, other=0.0).to(tl.float32)
                s2 = tl.load(S2_ptr + m64 * stride_s2, mask=v2, other=0.0).to(tl.float32)
                s3 = tl.load(S3_ptr + m64 * stride_s3, mask=v3, other=0.0).to(tl.float32)

                dx = g0 * w0p1 + (g1 * w1) * s1 + (g2 * w2) * s2 + (g3 * w3) * s3
                tl.store(DX_ptr + m64 * sdxn + cols64, dx.to(DX_ptr.dtype.element_ty), mask=mask_c)

                dw0 += g0 * xm
                dw1 += g1 * (xm * s1)
                dw2 += g2 * (xm * s2)
                dw3 += g3 * (xm * s3)

                g3 = g2
                g2 = g1
                g1 = g0

        C64 = tl.full([], C, dtype=tl.int64)
        base_dw = pid_g.to(tl.int64) * (4 * C64) + cols64
        tl.store(DW_PART_ptr + base_dw + 0 * C64, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C64, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C64, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C64, dw3, mask=mask_c)


def _safe_mask_ptr(m: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback, 0
    return m, m.stride(0)


def _cpu_fwd_same(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, scale: float
) -> torch.Tensor:
    N, _ = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * (1.0 + wf[0])
    if N > 1:
        y[1:] = y[1:] + (xf[:-1] * same1) * wf[1]
    if N > 2:
        y[2:] = y[2:] + (xf[:-2] * same2) * wf[2]
    if N > 3:
        y[3:] = y[3:] + (xf[:-3] * same3) * wf[3]
    return (y * scale if scale != 1.0 else y).to(x.dtype)


def _cpu_bwd_same(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float() * scale if scale != 1.0 else gy.float()
    dx = g * (1.0 + wf[0])
    dw = torch.empty((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] = dx[:-lag] + (g[lag:] * wf[lag]) * same
            dw[lag] = (g[lag:] * (xf[:-lag] * same)).sum(dim=0)
        else:
            dw[lag].zero_()
    return dx.to(x.dtype), dw.view_as(w3).to(w3.dtype).contiguous()


def _run_fwd(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, scale: float
) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return x.contiguous().clone()
    if not _use_triton(x):
        return _cpu_fwd_same(x, w3, same1, same2, same3, scale).contiguous()
    x2 = _prep_2d(x)
    w_c = w3.reshape(4, C).contiguous()
    out = torch.empty_like(x2)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    bn, bc, nw, ns = FWD_CFG
    if not x.is_cuda:
        bc = 64
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _static_sconv_fwd_kernel[grid](
        x2, w_c, s1_p, s2_p, s3_p, out,
        x2.stride(0), st1, st2, st3, out.stride(0),
        N, C, float(scale),
        BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


def _run_bwd(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.zeros(x.shape, dtype=x.dtype, device=x.device), torch.zeros(w3.shape, dtype=w3.dtype, device=w3.device)
    if not _use_triton(x):
        dx_c, dw_c = _cpu_bwd_same(gy, x, w3, same1, same2, same3, scale)
        return dx_c.contiguous(), dw_c.contiguous()
    x2 = _prep_2d(x)
    g2 = _prep_2d(gy)
    w_c = w3.reshape(4, C).contiguous()
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    chunk_n = 16 if (not x.is_cuda) else BWD_CHUNK_N
    bc = 64 if (not x.is_cuda) else BWD_BLOCK_C
    grid_n = triton.cdiv(N, chunk_n)
    dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x.device)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    _static_sconv_bwd_1d_kernel[(grid_n, triton.cdiv(C, bc))](
        g2, x2, w_c, s1_p, s2_p, s3_p,
        dx, dw_part,
        g2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0),
        N, C, float(scale),
        CHUNK_N=chunk_n, BLOCK_C=bc, num_warps=4, num_stages=2,
    )
    dw = dw_part.sum(dim=0).reshape(w3.shape).to(w3.dtype).contiguous()
    return dx, dw


@torch.library.custom_op("sr54::static_sconv", mutates_args=())
def static_sconv_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return _run_fwd(x, w3, same1, same2, same3, _INV_SQRT5)


@static_sconv_fwd_op.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr54::static_sconv_bwd", mutates_args=())
def static_sconv_bwd_op(
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_bwd(gy, x, w3, same1, same2, same3, _INV_SQRT5)


@static_sconv_bwd_op.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device), torch.empty(w3.shape, dtype=w3.dtype, device=w3.device)


def _setup_same(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _backward_same(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None


static_sconv_fwd_op.register_autograd(_backward_same, setup_context=_setup_same)


def static_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Drop-in replacement for `model.static_sconv(x, w3, same1, same2, same3)`."""
    return static_sconv_fwd_op(x, w3, same1, same2, same3)


@torch.library.custom_op("sr54::unit_sconv", mutates_args=())
def unit_sconv_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return _run_fwd(x, w3, same1, same2, same3, 1.0)


@unit_sconv_fwd_op.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr54::unit_sconv_bwd", mutates_args=())
def unit_sconv_bwd_op(
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_bwd(gy, x, w3, same1, same2, same3, 1.0)


@unit_sconv_bwd_op.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device), torch.empty(w3.shape, dtype=w3.dtype, device=w3.device)


def _unit_backward_same(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = unit_sconv_bwd_op(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None


unit_sconv_fwd_op.register_autograd(_unit_backward_same, setup_context=_setup_same)


def unit_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Zero-init identity-preserving 4-tap `<eos>`-isolated causal residual conv (`Canon-B/D`, scale=1.0)."""
    return unit_sconv_fwd_op(x, w3, same1, same2, same3)


def self_check(device: torch.device, channels: int = 128) -> bool:
    if not (_HAS_TRITON and (device.type == "cuda" or _is_interpret())):
        return True
    try:
        N, C = 37, int(channels)
        dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        tol = 3e-2 if dt == torch.bfloat16 else 2e-4
        g = torch.Generator(device="cpu").manual_seed(4343)
        x0 = torch.randn((N, C), generator=g).to(device=device, dtype=dt)
        w0 = (torch.randn((4, 1, C), generator=g) * 0.25).to(device=device, dtype=torch.float32)
        dy = torch.randn((N, C), generator=g).to(device=device, dtype=dt)
        ds = torch.zeros((N,), dtype=torch.int32, device=device)
        ds[17:] = 17
        pos = torch.arange(N, dtype=torch.int32, device=device)
        s1 = ((pos[1:] - 1) >= ds[1:]).to(torch.float32).unsqueeze(-1)
        s2 = ((pos[2:] - 2) >= ds[2:]).to(torch.float32).unsqueeze(-1)
        s3 = ((pos[3:] - 3) >= ds[3:]).to(torch.float32).unsqueeze(-1)

        xa, wa = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        ya = static_sconv(xa, wa, s1, s2, s3)
        (ya.float() * dy.float()).sum().backward()

        yb = _cpu_fwd_same(x0, w0, s1, s2, s3, _INV_SQRT5)
        dxb, dwb = _cpu_bwd_same(dy, x0, w0, s1, s2, s3, _INV_SQRT5)
        for ta, tb in ((ya, yb), (xa.grad, dxb), (wa.grad, dwb)):
            if not torch.isfinite(ta).all():
                return False
            if (ta.float() - tb.float()).abs().max().item() > tol:
                return False
        return True
    except Exception:
        return False
