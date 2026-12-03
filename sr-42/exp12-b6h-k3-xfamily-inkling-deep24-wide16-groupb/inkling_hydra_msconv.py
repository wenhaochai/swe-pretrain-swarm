"""Fused `<eos>`-isolated `{4, 8, 12}`-tap multi-scale causal depthwise conv (`HydraMSConvSource`) for Inkling 2 Mini.

Computes all three causal phrase scales (`K = 4, 8, 12`) in a single Triton pass over `x0` (`[N, D]`), reading each
shifted token `x0[n - lag]` once across all three filter banks (`2.0x` fewer HBM reads than 3 separate convs and zero
intermediate `[N, D]` lag allocations) and writing `[N, 3 * D]` FP32 directly for RMSNorm -> `Linear(3D, D)`.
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

FWD_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages)
BWD_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages)
BWD_TILES = 16


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


if _HAS_TRITON:
    @triton.jit
    def _hydra_msconv_fwd_kernel(
        X_ptr, W24_ptr, DS_ptr, OUT_ptr,
        stride_xn, stride_on,
        N, D,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """`W24_ptr` packs `[w4 (0..3), w8 (4..11), w12 (12..23)]` as `[24, D]` contiguous FP32."""
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < D
        mc2 = mask_n[:, None] & mask_c[None, :]

        ds = tl.load(DS_ptr + rows, mask=mask_n, other=N)

        acc4 = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        acc8 = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        acc12 = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)

        for lag in tl.static_range(0, 12):
            valid = mask_n & (rows >= lag) & ((rows - lag) >= ds)
            p_idx = tl.maximum(rows - lag, 0)
            xl = tl.load(
                X_ptr + p_idx[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=valid[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            w12 = tl.load(W24_ptr + (12 + lag) * D + cols, mask=mask_c, other=0.0).to(tl.float32)
            acc12 += xl * w12[None, :]
            if lag < 8:
                w8 = tl.load(W24_ptr + (4 + lag) * D + cols, mask=mask_c, other=0.0).to(tl.float32)
                acc8 += xl * w8[None, :]
            if lag < 4:
                w4 = tl.load(W24_ptr + lag * D + cols, mask=mask_c, other=0.0).to(tl.float32)
                acc4 += xl * w4[None, :]

        out_base = OUT_ptr + rows[:, None].to(tl.int64) * stride_on
        tl.store(out_base + (0 * D + cols)[None, :], acc4, mask=mc2)
        tl.store(out_base + (1 * D + cols)[None, :], acc8, mask=mc2)
        tl.store(out_base + (2 * D + cols)[None, :], acc12, mask=mc2)

    @triton.jit
    def _hydra_msconv_bwd_dx_kernel(
        GY_ptr, W24_ptr, DS_ptr, DX_ptr,
        stride_gn, stride_dxn,
        N, D,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Computes `dx0` (`[N, D]`) cleanly with tiny register footprint (`0` spills)."""
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < D
        mc2 = mask_n[:, None] & mask_c[None, :]

        dx = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        for lag in tl.static_range(0, 12):
            v_next = mask_n & ((rows + lag) < N)
            n_idx = tl.minimum(rows + lag, N - 1)
            ds_n = tl.load(DS_ptr + n_idx, mask=v_next, other=N)
            valid = v_next & (rows >= ds_n)
            vm2 = valid[:, None] & mask_c[None, :]
            g_base = GY_ptr + n_idx[:, None].to(tl.int64) * stride_gn

            g12 = tl.load(g_base + (2 * D + cols)[None, :], mask=vm2, other=0.0).to(tl.float32)
            w12 = tl.load(W24_ptr + (12 + lag) * D + cols, mask=mask_c, other=0.0).to(tl.float32)
            contrib = g12 * w12[None, :]
            if lag < 8:
                g8 = tl.load(g_base + (1 * D + cols)[None, :], mask=vm2, other=0.0).to(tl.float32)
                w8 = tl.load(W24_ptr + (4 + lag) * D + cols, mask=mask_c, other=0.0).to(tl.float32)
                contrib += g8 * w8[None, :]
            if lag < 4:
                g4 = tl.load(g_base + (0 * D + cols)[None, :], mask=vm2, other=0.0).to(tl.float32)
                w4 = tl.load(W24_ptr + lag * D + cols, mask=mask_c, other=0.0).to(tl.float32)
                contrib += g4 * w4[None, :]
            dx += contrib

        tl.store(
            DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :],
            dx.to(DX_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _hydra_msconv_bwd_dw_kernel(
        GY_ptr, X_ptr, DS_ptr, DW_PART_ptr,
        stride_gn, stride_xn,
        N, D,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        """3D grid `(grid_n, cdiv(D, BLOCK_C), 24)` — each CTA reduces 1 filter row `idx24 in 0..23` (`0` spills!)."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        idx24 = tl.program_id(2)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < D

        is_b0 = idx24 < 4
        is_b1 = (idx24 >= 4) & (idx24 < 12)
        lag = tl.where(is_b0, idx24, tl.where(is_b1, idx24 - 4, idx24 - 12))
        c_off = tl.where(is_b0, 0, tl.where(is_b1, D, 2 * D)) + cols

        dw = tl.zeros([BLOCK_C], dtype=tl.float32)
        for tile in tl.range(0, TILES, loop_unroll_factor=1):
            rows = (pid_g * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            valid = (rows < N) & (rows >= lag)
            ds = tl.load(DS_ptr + rows, mask=valid, other=N)
            same = valid & ((rows - lag) >= ds)
            vm2 = same[:, None] & mask_c[None, :]
            p_idx = tl.maximum(rows - lag, 0)

            xl = tl.load(X_ptr + p_idx[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=vm2, other=0.0).to(tl.float32)
            gy = tl.load(GY_ptr + rows[:, None].to(tl.int64) * stride_gn + c_off[None, :], mask=vm2, other=0.0).to(tl.float32)
            dw += tl.sum(gy * xl, axis=0)

        tl.store(DW_PART_ptr + (pid_g.to(tl.int64) * 24 + idx24) * D + cols, dw, mask=mask_c)


def _cpu_fwd(x0: torch.Tensor, w24: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, D = x0.shape
    ds = doc_start.to(torch.int32)
    pos = torch.arange(N, device=x0.device, dtype=torch.int32) - ds
    xf = x0.float()
    wf = w24.reshape(24, D).float()
    outs = []
    for off, K in ((0, 4), (4, 8), (12, 12)):
        acc = xf * wf[off]
        for lag in range(1, min(K, N)):
            same_l = (pos[lag:] >= lag).float().unsqueeze(-1)
            acc = acc + F.pad(xf[:-lag] * same_l, (0, 0, lag, 0)) * wf[off + lag]
        outs.append(acc)
    return torch.cat(outs, dim=-1)


def _cpu_bwd(gy: torch.Tensor, x0: torch.Tensor, w24: torch.Tensor, doc_start: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    N, D = x0.shape
    ds = doc_start.to(torch.int32)
    pos = torch.arange(N, device=x0.device, dtype=torch.int32) - ds
    xf = x0.float()
    wf = w24.reshape(24, D).float()
    gf = gy.float()
    dx = torch.zeros((N, D), dtype=torch.float32, device=x0.device)
    dw = torch.zeros((24, D), dtype=torch.float32, device=x0.device)
    for b_idx, (off, K) in enumerate(((0, 4), (4, 8), (12, 12))):
        gb = gf[:, b_idx * D:(b_idx + 1) * D]
        dx = dx + gb * wf[off]
        dw[off] = (gb * xf).sum(dim=0)
        for lag in range(1, min(K, N)):
            same_l = (pos[lag:] >= lag).float().unsqueeze(-1)
            dx[:-lag] = dx[:-lag] + (gb[lag:] * wf[off + lag]) * same_l
            dw[off + lag] = (gb[lag:] * (xf[:-lag] * same_l)).sum(dim=0)
    return dx.to(x0.dtype), dw.reshape(w24.shape).to(w24.dtype).contiguous()


@torch.library.custom_op("inkling::hydra_msconv", mutates_args=())
def hydra_msconv_fwd_op(x0: torch.Tensor, w24: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, D = x0.shape
    if N == 0 or D == 0:
        return torch.empty((N, 3 * D), dtype=torch.float32, device=x0.device)
    if not _use_triton(x0):
        return _cpu_fwd(x0, w24, doc_start)
    x2 = _prep_2d(x0)
    w_c = w24.reshape(24, D).float().contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    out = torch.empty((N, 3 * D), dtype=torch.float32, device=x0.device)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(D, bc))
    _hydra_msconv_fwd_kernel[grid](
        x2, w_c, ds_c, out,
        x2.stride(0), out.stride(0),
        N, D,
        BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@hydra_msconv_fwd_op.register_fake
def _(x0, w24, doc_start):
    return torch.empty((x0.shape[0], 3 * x0.shape[1]), dtype=torch.float32, device=x0.device)


@torch.library.custom_op("inkling::hydra_msconv_bwd", mutates_args=())
def hydra_msconv_bwd_op(
    gy: torch.Tensor, x0: torch.Tensor, w24: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    N, D = x0.shape
    if N == 0 or D == 0:
        return torch.zeros_like(x0), torch.zeros_like(w24).contiguous()
    if not _use_triton(x0):
        return _cpu_bwd(gy, x0, w24, doc_start)
    x2 = _prep_2d(x0)
    g2 = _prep_2d(gy)
    w_c = w24.reshape(24, D).float().contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    dx = torch.empty((N, D), dtype=x0.dtype, device=x0.device)
    bn, bc, nw, ns = BWD_CFG
    _hydra_msconv_bwd_dx_kernel[(triton.cdiv(N, bn), triton.cdiv(D, bc))](
        g2, w_c, ds_c, dx,
        g2.stride(0), dx.stride(0),
        N, D,
        BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    tiles_eff = 2 if (not x0.is_cuda) else BWD_TILES
    grid_n = triton.cdiv(N, bn * tiles_eff)
    dw_part = torch.empty((grid_n, 24, D), dtype=torch.float32, device=x0.device)
    _hydra_msconv_bwd_dw_kernel[(grid_n, triton.cdiv(D, bc), 24)](
        g2, x2, ds_c, dw_part,
        g2.stride(0), x2.stride(0),
        N, D,
        BLOCK_N=bn, BLOCK_C=bc, TILES=tiles_eff, num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(dim=0).reshape(w24.shape).to(w24.dtype).contiguous()
    return dx, dw


@hydra_msconv_bwd_op.register_fake
def _(gy, x0, w24, doc_start):
    return (
        torch.empty(x0.shape, dtype=x0.dtype, device=x0.device),
        torch.empty(w24.shape, dtype=w24.dtype, device=w24.device),
    )


def _hydra_setup(ctx, inputs, output):
    x0, w24, doc_start = inputs
    ctx.save_for_backward(x0, w24, doc_start)


def _hydra_bwd(ctx, gy):
    x0, w24, doc_start = ctx.saved_tensors
    dx, dw = hydra_msconv_bwd_op(gy, x0, w24, doc_start)
    return dx, dw, None


hydra_msconv_fwd_op.register_autograd(_hydra_bwd, setup_context=_hydra_setup)


def hydra_msconv(x0: torch.Tensor, w24: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    """Fused `<eos>`-isolated `{4, 8, 12}`-tap multi-scale causal depthwise conv returning `[N, 3 * D]` FP32."""
    return hydra_msconv_fwd_op(x0, w24, doc_start)
