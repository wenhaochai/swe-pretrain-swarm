"""SM90 Triton `<eos>`-Isolated `K=12` Unit-Anchor Boundary Depth Source (`Boundary MSAR-12`) for Inkling 2 Mini.

Adopted from `sr-15/exp09-a60m-inkling2-wide16-msar12-v2/inkling_msar12.py` (inspired by `MSAR` / NextTransformer),
wrapped via `torch.autograd.Function` (zero global custom-op registration side effects across reloads).

Semantics (FP32 accumulation, BF16 or FP32 I/O, exact `<eos>` document-boundary isolation via `doc_start: int32[N]`):
    y[n, c] = (x[n, c] + sum_{r=0..11} w12[r, 0, c] * x[n - r, c] * 1[n - r >= doc_start[n]]).to(x.dtype)
Initialized at `w12[0] = 0.0`, `w12[r] = 2^{-r}` (`r = 1..11`) so `y[doc_start] == x[doc_start]` (exact unit RMS `1.0`
at document starts) while giving `BlockAttnRes` an immediate 12-token multi-horizon depth trace.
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

MSAR_K = 12
FWD_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages) — 0 spills on SM90
BWD_CFG = (16, 64, 4, 2)
BWD_TILES = 16


_DISABLE_CUDA = False


def _use_triton(x: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and ((x.is_cuda and not _DISABLE_CUDA) or os.environ.get("TRITON_INTERPRET") == "1"))


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


if _HAS_TRITON:
    @triton.jit
    def _msar12_fwd_kernel(
        X_ptr, W_ptr, DS_ptr, OUT_ptr,
        stride_xn, stride_on,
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

        ds = tl.load(DS_ptr + rows, mask=mask_n, other=N)
        xf0 = tl.load(
            X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
            mask=mc2, other=0.0,
        ).to(tl.float32)
        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        y = xf0 + xf0 * w0[None, :]

        for r in tl.static_range(1, 12):
            vr = mask_n & (rows >= r) & ((rows - r) >= ds)
            pr = tl.maximum(rows - r, 0)
            xr = tl.load(
                X_ptr + pr[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=vr[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            wr = tl.load(W_ptr + r * C + cols, mask=mask_c, other=0.0).to(tl.float32)
            y = y + xr * wr[None, :]

        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            y.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _msar12_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, DS_ptr,
        DX_ptr, DW_PART_ptr,
        stride_gn, stride_xn, stride_dxn,
        N, C,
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
        w4 = tl.load(W_ptr + 4 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w5 = tl.load(W_ptr + 5 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w6 = tl.load(W_ptr + 6 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w7 = tl.load(W_ptr + 7 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w8 = tl.load(W_ptr + 8 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w9 = tl.load(W_ptr + 9 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w10 = tl.load(W_ptr + 10 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w11 = tl.load(W_ptr + 11 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw8 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw9 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw10 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw11 = tl.zeros([BLOCK_C], dtype=tl.float32)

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
            ).to(tl.float32)

            dx = gm + gm * w0[None, :]
            dw0 += tl.sum(gm * xm, axis=0)

            v1 = rows + 1 < N
            n1 = tl.minimum(rows + 1, N - 1)
            ds1 = tl.load(DS_ptr + n1, mask=v1, other=N)
            m1 = v1 & (rows >= ds1)
            g1 = tl.load(DY_ptr + n1[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g1 * w1[None, :]
            dw1 += tl.sum(g1 * xm, axis=0)

            v2 = rows + 2 < N
            n2 = tl.minimum(rows + 2, N - 1)
            ds2 = tl.load(DS_ptr + n2, mask=v2, other=N)
            m2 = v2 & (rows >= ds2)
            g2 = tl.load(DY_ptr + n2[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g2 * w2[None, :]
            dw2 += tl.sum(g2 * xm, axis=0)

            v3 = rows + 3 < N
            n3 = tl.minimum(rows + 3, N - 1)
            ds3 = tl.load(DS_ptr + n3, mask=v3, other=N)
            m3 = v3 & (rows >= ds3)
            g3 = tl.load(DY_ptr + n3[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g3 * w3[None, :]
            dw3 += tl.sum(g3 * xm, axis=0)

            v4 = rows + 4 < N
            n4 = tl.minimum(rows + 4, N - 1)
            ds4 = tl.load(DS_ptr + n4, mask=v4, other=N)
            m4 = v4 & (rows >= ds4)
            g4 = tl.load(DY_ptr + n4[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m4[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g4 * w4[None, :]
            dw4 += tl.sum(g4 * xm, axis=0)

            v5 = rows + 5 < N
            n5 = tl.minimum(rows + 5, N - 1)
            ds5 = tl.load(DS_ptr + n5, mask=v5, other=N)
            m5 = v5 & (rows >= ds5)
            g5 = tl.load(DY_ptr + n5[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m5[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g5 * w5[None, :]
            dw5 += tl.sum(g5 * xm, axis=0)

            v6 = rows + 6 < N
            n6 = tl.minimum(rows + 6, N - 1)
            ds6 = tl.load(DS_ptr + n6, mask=v6, other=N)
            m6 = v6 & (rows >= ds6)
            g6 = tl.load(DY_ptr + n6[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m6[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g6 * w6[None, :]
            dw6 += tl.sum(g6 * xm, axis=0)

            v7 = rows + 7 < N
            n7 = tl.minimum(rows + 7, N - 1)
            ds7 = tl.load(DS_ptr + n7, mask=v7, other=N)
            m7 = v7 & (rows >= ds7)
            g7 = tl.load(DY_ptr + n7[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m7[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g7 * w7[None, :]
            dw7 += tl.sum(g7 * xm, axis=0)

            v8 = rows + 8 < N
            n8 = tl.minimum(rows + 8, N - 1)
            ds8 = tl.load(DS_ptr + n8, mask=v8, other=N)
            m8 = v8 & (rows >= ds8)
            g8 = tl.load(DY_ptr + n8[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m8[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g8 * w8[None, :]
            dw8 += tl.sum(g8 * xm, axis=0)

            v9 = rows + 9 < N
            n9 = tl.minimum(rows + 9, N - 1)
            ds9 = tl.load(DS_ptr + n9, mask=v9, other=N)
            m9 = v9 & (rows >= ds9)
            g9 = tl.load(DY_ptr + n9[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m9[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g9 * w9[None, :]
            dw9 += tl.sum(g9 * xm, axis=0)

            v10 = rows + 10 < N
            n10 = tl.minimum(rows + 10, N - 1)
            ds10 = tl.load(DS_ptr + n10, mask=v10, other=N)
            m10 = v10 & (rows >= ds10)
            g10 = tl.load(DY_ptr + n10[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m10[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g10 * w10[None, :]
            dw10 += tl.sum(g10 * xm, axis=0)

            v11 = rows + 11 < N
            n11 = tl.minimum(rows + 11, N - 1)
            ds11 = tl.load(DS_ptr + n11, mask=v11, other=N)
            m11 = v11 & (rows >= ds11)
            g11 = tl.load(DY_ptr + n11[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=m11[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dx = dx + g11 * w11[None, :]
            dw11 += tl.sum(g11 * xm, axis=0)

            tl.store(
                DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :],
                dx.to(DX_ptr.dtype.element_ty),
                mask=mc2,
            )

        base_dw = pid_g.to(tl.int64) * (12 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 4 * C, dw4, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 5 * C, dw5, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 6 * C, dw6, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 7 * C, dw7, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 8 * C, dw8, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 9 * C, dw9, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 10 * C, dw10, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 11 * C, dw11, mask=mask_c)


def _cpu_fwd(x: torch.Tensor, w12: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    xf = x.float()
    wf = w12.reshape(MSAR_K, C).float()
    y = xf + xf * wf[0]
    if N > 1:
        idx = torch.arange(N, device=x.device, dtype=torch.int32)
        ds_i = ds.to(torch.int32)
        for r in range(1, min(MSAR_K, N)):
            same_r = (idx[r:] - r >= ds_i[r:]).unsqueeze(-1).to(torch.float32)
            y[r:] = y[r:] + (xf[:-r] * same_r) * wf[r]
    return y.to(x.dtype)


def _cpu_bwd(gy: torch.Tensor, x: torch.Tensor, w12: torch.Tensor, ds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    wf = w12.reshape(MSAR_K, C).float()
    g = gy.float()
    dx = g + g * wf[0]
    dw = torch.zeros((MSAR_K, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    if N > 1:
        idx = torch.arange(N, device=x.device, dtype=torch.int32)
        ds_i = ds.to(torch.int32)
        for r in range(1, min(MSAR_K, N)):
            same_r = (idx[r:] - r >= ds_i[r:]).unsqueeze(-1).to(torch.float32)
            dx[:-r] = dx[:-r] + (g[r:] * wf[r]) * same_r
            dw[r] = (g[r:] * (xf[:-r] * same_r)).sum(dim=0)
    return dx.to(x.dtype), dw.view_as(w12).to(w12.dtype).contiguous()


class _UnitMSAR12Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
        N, C = x.shape
        ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
        ctx.save_for_backward(x, w12, ds)
        if N == 0 or C == 0:
            return x.clone()
        if not _use_triton(x):
            return _cpu_fwd(x, w12, ds)
        x2 = _prep_2d(x)
        w_c = w12.reshape(MSAR_K, C).contiguous()
        out = torch.empty_like(x2)
        bn, bc, nw, ns = FWD_CFG
        grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
        _msar12_fwd_kernel[grid](
            x2, w_c, ds, out,
            x2.stride(0), out.stride(0),
            N, C,
            BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
        )
        return out

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, w12, ds = ctx.saved_tensors
        N, C = x.shape
        if N == 0 or C == 0:
            return torch.zeros_like(x), torch.zeros_like(w12).contiguous(), None
        if not _use_triton(x):
            dx, dw = _cpu_bwd(gy, x, w12, ds)
            return dx, dw, None
        x2 = _prep_2d(x)
        g2 = _prep_2d(gy)
        w_c = w12.reshape(MSAR_K, C).contiguous()
        dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
        bn, bc, nw, ns = BWD_CFG
        tiles_eff = 2 if (not x.is_cuda) else BWD_TILES
        grid_n = triton.cdiv(N, bn * tiles_eff)
        dw_part = torch.empty((grid_n, MSAR_K, C), dtype=torch.float32, device=x.device)
        _msar12_bwd_kernel[(grid_n, triton.cdiv(C, bc))](
            g2, x2, w_c, ds,
            dx, dw_part,
            g2.stride(0), x2.stride(0), dx.stride(0),
            N, C,
            BLOCK_N=bn, BLOCK_C=bc, TILES=tiles_eff, num_warps=nw, num_stages=ns,
        )
        dw = dw_part.sum(dim=0).reshape(w12.shape).to(w12.dtype).contiguous()
        return dx, dw, None


def unit_msar_12tap(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    return _UnitMSAR12Fn.apply(x, w12, doc_start)


def verify_cuda_parity(device: torch.device, tol: float = 0.05) -> tuple[bool, float]:
    """On-CUDA fwd+bwd parity self-check vs `_cpu_fwd / _cpu_bwd` (`KERNELS.md` `nanotb/437` guard)."""
    global _DISABLE_CUDA
    if device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        return True, 0.0
    try:
        g = torch.Generator(device=device).manual_seed(43702)
        N, C = 600, 192
        dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        x0 = torch.randn((N, C), device=device, dtype=dt, generator=g).requires_grad_(True)
        w0 = (torch.randn((MSAR_K, 1, C), device=device, dtype=torch.float32, generator=g) * 0.15).requires_grad_(True)
        dout = torch.randn((N, C), device=device, dtype=dt, generator=g)
        ds = torch.zeros(N, device=device, dtype=torch.int32)
        ds[251:440] = 251
        ds[440:] = 440

        with torch.enable_grad():
            y_tri = unit_msar_12tap(x0, w0, ds)
            dx_t, dw_t = torch.autograd.grad(y_tri, (x0, w0), grad_outputs=dout)
        y_ref = _cpu_fwd(x0.detach(), w0.detach(), ds)
        dx_r, dw_r = _cpu_bwd(dout, x0.detach(), w0.detach(), ds)

        max_err = 0.0
        for a, b in ((y_tri, y_ref), (dx_t, dx_r), (dw_t, dw_r)):
            if not torch.isfinite(a).all():
                _DISABLE_CUDA = True
                return False, float("inf")
            err = float((a.float() - b.float()).abs().max().item())
            if err > max_err:
                max_err = err
        ok = max_err <= float(tol)
        if not ok:
            _DISABLE_CUDA = True
        return ok, max_err
    except Exception:
        _DISABLE_CUDA = True
        return False, float("inf")

