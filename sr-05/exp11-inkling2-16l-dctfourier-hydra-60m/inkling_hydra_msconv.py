"""Fused 3-Branch Causal Multi-Scale Depthwise Conv (`Hydra-MSConv`) for Inkling 2 Mini.

Replaces Inkling's post-MLP 8-tap `sconv_op` (`K=8`) with three parallel document-boundary-masked
depthwise causal convolution branches at horizons `k in {4, 8, 12}` (`24` total depthwise taps per
channel) combined via learned per-channel sigmoid gates (`init=0.0 -> sigmoid=0.5`, scaled by `2/3`
so total initial branch gain matches `1.0`):

  b4[n, c]  = 1/sqrt(5)  * (x[n, c] + sum_{j=0..3}  w4[j, c]  * x[n-j, c] * 1_{n-j >= ds[n]})
  b8[n, c]  = 1/sqrt(9)  * (x[n, c] + sum_{j=0..7}  w8[j, c]  * x[n-j, c] * 1_{n-j >= ds[n]})
  b12[n, c] = 1/sqrt(13) * (x[n, c] + sum_{j=0..11} w12[j, c] * x[n-j, c] * 1_{n-j >= ds[n]})
  y[n, c]   = (2/3) * (sigmoid(g[0, c]) * b4 + sigmoid(g[1, c]) * b8 + sigmoid(g[2, c]) * b12)

Single fused Triton forward + single fused Triton backward (`BLOCK_N=64, BLOCK_C=64, TILES=4`),
registered as `torch.library.custom_op("sr65::hydra_msconv")` with contiguous `torch.empty` /
`torch.zeros` allocations for full `torch.compile` and `torch.library.opcheck` compatibility.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_INV_SQRT9 = 1.0 / 3.0
_INV_SQRT13 = 1.0 / math.sqrt(13.0)
_SCALE_3 = 2.0 / 3.0

FWD_CFG = (64, 64, 4, 2)
BWD_CFG = (64, 64, 4, 2)
BWD_TILES = 4


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _hydra_msconv_fwd_kernel(
    X_ptr,
    W_ptr,  # [24, C]: 0..3 -> k4, 4..11 -> k8, 12..23 -> k12
    G_ptr,  # [3, C]
    DS_ptr,
    Y_ptr,
    stride_xn,
    stride_yn,
    N,
    C,
    INV5: tl.constexpr,
    INV9: tl.constexpr,
    INV13: tl.constexpr,
    SCALE3: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_n = offs_n < N
    mask_c = offs_c < C
    mask_nc = mask_n[:, None] & mask_c[None, :]

    ds = tl.load(DS_ptr + offs_n, mask=mask_n, other=N).to(tl.int32)
    x0 = tl.load(X_ptr + offs_n[:, None] * stride_xn + offs_c[None, :], mask=mask_nc, other=0.0).to(tl.float32)

    g0 = tl.sigmoid(tl.load(G_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32))[None, :]
    g1 = tl.sigmoid(tl.load(G_ptr + 1 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32))[None, :]
    g2 = tl.sigmoid(tl.load(G_ptr + 2 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32))[None, :]

    acc4 = x0 + x0 * tl.load(W_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    acc8 = x0 + x0 * tl.load(W_ptr + 4 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    acc12 = x0 + x0 * tl.load(W_ptr + 12 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]

    for k in tl.static_range(1, 12):
        idx_k = offs_n - k
        valid_k = mask_n & (idx_k >= ds) & (idx_k >= 0)
        xk = tl.load(
            X_ptr + idx_k[:, None] * stride_xn + offs_c[None, :],
            mask=valid_k[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)
        if k < 4:
            wk4 = tl.load(W_ptr + k * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
            acc4 += xk * wk4
        if k < 8:
            wk8 = tl.load(W_ptr + (4 + k) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
            acc8 += xk * wk8
        wk12 = tl.load(W_ptr + (12 + k) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
        acc12 += xk * wk12

    y = SCALE3 * (g0 * (acc4 * INV5) + g1 * (acc8 * INV9) + g2 * (acc12 * INV13))
    tl.store(Y_ptr + offs_n[:, None] * stride_yn + offs_c[None, :], y.to(Y_ptr.dtype.element_ty), mask=mask_nc)


@triton.jit
def _hydra_msconv_bwd_kernel(
    GY_ptr,
    X_ptr,
    W_ptr,
    G_ptr,
    DS_ptr,
    DX_ptr,
    DW_ptr,  # [grid_n, 24, C]
    DG_ptr,  # [grid_n, 3, C]
    stride_gyn,
    stride_xn,
    stride_dxn,
    N,
    C,
    INV5: tl.constexpr,
    INV9: tl.constexpr,
    INV13: tl.constexpr,
    SCALE3: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
    TILES: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    sig0 = tl.sigmoid(tl.load(G_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32))
    sig1 = tl.sigmoid(tl.load(G_ptr + 1 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32))
    sig2 = tl.sigmoid(tl.load(G_ptr + 2 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32))
    alpha4 = (SCALE3 * INV5 * sig0)[None, :]
    alpha8 = (SCALE3 * INV9 * sig1)[None, :]
    alpha12 = (SCALE3 * INV13 * sig2)[None, :]
    dsig0 = (SCALE3 * INV5 * sig0 * (1.0 - sig0))
    dsig1 = (SCALE3 * INV9 * sig1 * (1.0 - sig1))
    dsig2 = (SCALE3 * INV13 * sig2 * (1.0 - sig2))

    dg0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dg1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dg2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    w0_4 = tl.load(W_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    w0_8 = tl.load(W_ptr + 4 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    w0_12 = tl.load(W_ptr + 12 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    c_eff0 = alpha4 * (1.0 + w0_4) + alpha8 * (1.0 + w0_8) + alpha12 * (1.0 + w0_12)

    dw_base = pid_n * 24 * C
    for t in tl.static_range(0, 24):
        tl.store(DW_ptr + dw_base + t * C + offs_c, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=mask_c)

    for tile in range(TILES):
        offs_n = (pid_n * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        mask_nc = mask_n[:, None] & mask_c[None, :]
        ds0 = tl.load(DS_ptr + offs_n, mask=mask_n, other=N).to(tl.int32)
        x0 = tl.load(X_ptr + offs_n[:, None] * stride_xn + offs_c[None, :], mask=mask_nc, other=0.0).to(tl.float32)
        gy0 = tl.load(GY_ptr + offs_n[:, None] * stride_gyn + offs_c[None, :], mask=mask_nc, other=0.0).to(tl.float32)

        acc4 = x0 * (1.0 + w0_4)
        acc8 = x0 * (1.0 + w0_8)
        acc12 = x0 * (1.0 + w0_12)
        dx = gy0 * c_eff0

        # lag 0 dw contributions
        dw0_4 = tl.sum(gy0 * alpha4 * x0, axis=0)
        dw0_8 = tl.sum(gy0 * alpha8 * x0, axis=0)
        dw0_12 = tl.sum(gy0 * alpha12 * x0, axis=0)
        tl.store(
            DW_ptr + dw_base + 0 * C + offs_c,
            tl.load(DW_ptr + dw_base + 0 * C + offs_c, mask=mask_c, other=0.0) + dw0_4,
            mask=mask_c,
        )
        tl.store(
            DW_ptr + dw_base + 4 * C + offs_c,
            tl.load(DW_ptr + dw_base + 4 * C + offs_c, mask=mask_c, other=0.0) + dw0_8,
            mask=mask_c,
        )
        tl.store(
            DW_ptr + dw_base + 12 * C + offs_c,
            tl.load(DW_ptr + dw_base + 12 * C + offs_c, mask=mask_c, other=0.0) + dw0_12,
            mask=mask_c,
        )

        for k in tl.static_range(1, 12):
            idx_b = offs_n - k
            vb = mask_n & (idx_b >= ds0) & (idx_b >= 0)
            xb = tl.load(
                X_ptr + idx_b[:, None] * stride_xn + offs_c[None, :],
                mask=vb[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)

            idx_f = offs_n + k
            mf = mask_n & (idx_f < N)
            ds_f = tl.load(DS_ptr + idx_f, mask=mf, other=N).to(tl.int32)
            vf = mf & (offs_n >= ds_f)
            gyf = tl.load(
                GY_ptr + idx_f[:, None] * stride_gyn + offs_c[None, :],
                mask=vf[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)

            wk12 = tl.load(W_ptr + (12 + k) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
            acc12 += xb * wk12
            c_eff_k = alpha12 * wk12
            tl.store(
                DW_ptr + dw_base + (12 + k) * C + offs_c,
                tl.load(DW_ptr + dw_base + (12 + k) * C + offs_c, mask=mask_c, other=0.0) + tl.sum(gy0 * alpha12 * xb, axis=0),
                mask=mask_c,
            )
            if k < 8:
                wk8 = tl.load(W_ptr + (4 + k) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
                acc8 += xb * wk8
                c_eff_k += alpha8 * wk8
                tl.store(
                    DW_ptr + dw_base + (4 + k) * C + offs_c,
                    tl.load(DW_ptr + dw_base + (4 + k) * C + offs_c, mask=mask_c, other=0.0) + tl.sum(gy0 * alpha8 * xb, axis=0),
                    mask=mask_c,
                )
            if k < 4:
                wk4 = tl.load(W_ptr + k * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
                acc4 += xb * wk4
                c_eff_k += alpha4 * wk4
                tl.store(
                    DW_ptr + dw_base + k * C + offs_c,
                    tl.load(DW_ptr + dw_base + k * C + offs_c, mask=mask_c, other=0.0) + tl.sum(gy0 * alpha4 * xb, axis=0),
                    mask=mask_c,
                )
            dx += gyf * c_eff_k

        dg0 += tl.sum(gy0 * acc4, axis=0) * dsig0
        dg1 += tl.sum(gy0 * acc8, axis=0) * dsig1
        dg2 += tl.sum(gy0 * acc12, axis=0) * dsig2
        tl.store(DX_ptr + offs_n[:, None] * stride_dxn + offs_c[None, :], dx.to(DX_ptr.dtype.element_ty), mask=mask_nc)

    dg_base = pid_n * 3 * C
    tl.store(DG_ptr + dg_base + 0 * C + offs_c, dg0, mask=mask_c)
    tl.store(DG_ptr + dg_base + 1 * C + offs_c, dg1, mask=mask_c)
    tl.store(DG_ptr + dg_base + 2 * C + offs_c, dg2, mask=mask_c)


def hydra_msconv_ref(x: torch.Tensor, w24: torch.Tensor, gates3: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    xf = x.float()
    wf = w24.reshape(24, C).float()
    gf = torch.sigmoid(gates3.reshape(3, C).float())
    idx = torch.arange(N, device=x.device, dtype=torch.int64)
    ds = doc_start.to(torch.int64)
    acc4 = xf + xf * wf[0]
    acc8 = xf + xf * wf[4]
    acc12 = xf + xf * wf[12]
    for k in range(1, 12):
        if N > k:
            same_k = (idx[:-k] >= ds[k:]).float().unsqueeze(-1)
            xk = torch.cat([torch.zeros((k, C), dtype=torch.float32, device=x.device), xf[:-k] * same_k], dim=0)
            if k < 4:
                acc4 = acc4 + xk * wf[k]
            if k < 8:
                acc8 = acc8 + xk * wf[4 + k]
            acc12 = acc12 + xk * wf[12 + k]
    y = _SCALE_3 * (gf[0] * (acc4 * _INV_SQRT5) + gf[1] * (acc8 * _INV_SQRT9) + gf[2] * (acc12 * _INV_SQRT13))
    return y.to(x.dtype).contiguous()


@torch.library.custom_op("sr65::hydra_msconv", mutates_args=())
def hydra_msconv_fwd_op(x: torch.Tensor, w24: torch.Tensor, gates3: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if not _use_triton(x):
        return hydra_msconv_ref(x, w24, gates3, doc_start)
    x2 = x if x.stride(1) == 1 else x.contiguous()
    w_c = w24.reshape(24, C).contiguous()
    g_c = gates3.reshape(3, C).contiguous()
    ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    out = torch.empty((N, C), dtype=x.dtype, device=x.device)
    bn, bc, nw, ns = FWD_CFG
    _hydra_msconv_fwd_kernel[(triton.cdiv(N, bn), triton.cdiv(C, bc))](
        x2, w_c, g_c, ds, out,
        x2.stride(0), out.stride(0), N, C,
        _INV_SQRT5, _INV_SQRT9, _INV_SQRT13, _SCALE_3,
        BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@hydra_msconv_fwd_op.register_fake
def _(x, w24, gates3, doc_start):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr65::hydra_msconv_bwd", mutates_args=())
def hydra_msconv_bwd_op(
    gy: torch.Tensor, x: torch.Tensor, w24: torch.Tensor, gates3: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return (
            torch.zeros(x.shape, dtype=x.dtype, device=x.device),
            torch.zeros(w24.shape, dtype=w24.dtype, device=w24.device),
            torch.zeros(gates3.shape, dtype=gates3.dtype, device=gates3.device),
        )
    if not _use_triton(x):
        xf = x.float().contiguous()
        wf = w24.reshape(24, C).float()
        gf_raw = gates3.reshape(3, C).float()
        sig = torch.sigmoid(gf_raw)
        g_out = gy.float().contiguous() * _SCALE_3
        idx = torch.arange(N, device=x.device, dtype=torch.int64)
        ds64 = doc_start.to(torch.int64)
        acc4 = xf + xf * wf[0]
        acc8 = xf + xf * wf[4]
        acc12 = xf + xf * wf[12]
        same_list = [None]
        for k in range(1, 12):
            if N > k:
                sk = (idx[:-k] >= ds64[k:]).float().unsqueeze(-1)
                same_list.append(sk)
                xk = xf[:-k] * sk
                if k < 4:
                    acc4[k:] = acc4[k:] + xk * wf[k]
                if k < 8:
                    acc8[k:] = acc8[k:] + xk * wf[4 + k]
                acc12[k:] = acc12[k:] + xk * wf[12 + k]
            else:
                same_list.append(None)
        b4 = acc4 * _INV_SQRT5
        b8 = acc8 * _INV_SQRT9
        b12 = acc12 * _INV_SQRT13
        dg0 = (g_out * b4).sum(dim=0) * sig[0] * (1.0 - sig[0])
        dg1 = (g_out * b8).sum(dim=0) * sig[1] * (1.0 - sig[1])
        dg2 = (g_out * b12).sum(dim=0) * sig[2] * (1.0 - sig[2])
        dg = torch.stack((dg0, dg1, dg2), dim=0).reshape(gates3.shape).to(gates3.dtype).contiguous()
        ga4 = g_out * (sig[0] * _INV_SQRT5)
        ga8 = g_out * (sig[1] * _INV_SQRT9)
        ga12 = g_out * (sig[2] * _INV_SQRT13)
        dx = ga4 * (1.0 + wf[0]) + ga8 * (1.0 + wf[4]) + ga12 * (1.0 + wf[12])
        dw = torch.zeros((24, C), dtype=torch.float32, device=x.device)
        dw[0] = (ga4 * xf).sum(dim=0)
        dw[4] = (ga8 * xf).sum(dim=0)
        dw[12] = (ga12 * xf).sum(dim=0)
        for k in range(1, 12):
            sk = same_list[k]
            if sk is not None:
                xk = xf[:-k] * sk
                dx_k = ga12[k:] * wf[12 + k]
                dw[12 + k] = (ga12[k:] * xk).sum(dim=0)
                if k < 8:
                    dx_k = dx_k + ga8[k:] * wf[4 + k]
                    dw[4 + k] = (ga8[k:] * xk).sum(dim=0)
                if k < 4:
                    dx_k = dx_k + ga4[k:] * wf[k]
                    dw[k] = (ga4[k:] * xk).sum(dim=0)
                dx[:-k] = dx[:-k] + dx_k * sk
        return dx.to(x.dtype).contiguous(), dw.reshape(w24.shape).to(w24.dtype).contiguous(), dg
    x2 = x if x.stride(1) == 1 else x.contiguous()
    g2 = gy if gy.stride(1) == 1 else gy.contiguous()
    w_c = w24.reshape(24, C).contiguous()
    gc = gates3.reshape(3, C).contiguous()
    ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    bn, bc, nw, ns = BWD_CFG
    grid_n = triton.cdiv(N, bn * BWD_TILES)
    dw_part = torch.empty((grid_n, 24, C), dtype=torch.float32, device=x.device)
    dg_part = torch.empty((grid_n, 3, C), dtype=torch.float32, device=x.device)
    _hydra_msconv_bwd_kernel[(grid_n, triton.cdiv(C, bc))](
        g2, x2, w_c, gc, ds, dx, dw_part, dg_part,
        g2.stride(0), x2.stride(0), dx.stride(0), N, C,
        _INV_SQRT5, _INV_SQRT9, _INV_SQRT13, _SCALE_3,
        BLOCK_N=bn, BLOCK_C=bc, TILES=BWD_TILES, num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(dim=0).reshape(w24.shape).to(w24.dtype).contiguous()
    dg = dg_part.sum(dim=0).reshape(gates3.shape).to(gates3.dtype).contiguous()
    return dx, dw, dg


@hydra_msconv_bwd_op.register_fake
def _(gy, x, w24, gates3, doc_start):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(w24.shape, dtype=w24.dtype, device=w24.device),
        torch.empty(gates3.shape, dtype=gates3.dtype, device=gates3.device),
    )


def _setup_hydra(ctx, inputs, output):
    x, w24, gates3, doc_start = inputs
    ctx.save_for_backward(x, w24, gates3, doc_start)


def _bwd_hydra(ctx, gy):
    x, w24, gates3, doc_start = ctx.saved_tensors
    dx, dw, dg = hydra_msconv_bwd_op(gy, x, w24, gates3, doc_start)
    return dx, dw, dg, None


hydra_msconv_fwd_op.register_autograd(_bwd_hydra, setup_context=_setup_hydra)


def hydra_msconv(x: torch.Tensor, w24: torch.Tensor, gates3: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    return hydra_msconv_fwd_op(x, w24, gates3, doc_start)
