"""Single-Kernel SM90 Triton `<eos>`-Isolated 3-Branch `(K0, K1, K2)` `HydraMSConv` (`sr-01/exp12`).

Fuses `Inkling2Mini`'s 3-branch `(4, 8, 12)` causal depthwise token convolution (`model.py:2312-2356`):
    b0[n, c] = sum_{r=0..K0-1} w0[r, c] * x0[n - r, c] * 1[n - r >= doc_start[n]]
    b1[n, c] = sum_{r=0..K1-1} w1[r, c] * x0[n - r, c] * 1[n - r >= doc_start[n]]
    b2[n, c] = sum_{r=0..K2-1} w2[r, c] * x0[n - r, c] * 1[n - r >= doc_start[n]]
(`1 <= K0, K1, K2 <= 12`, e.g. `(4, 8, 12)`) into one SM90 forward kernel (`_hydra_msconv3_fwd_kernel`)
and one deterministic zero-atomic SM90 backward kernel (`_hydra_msconv3_bwd_kernel`).

Eliminates ~200 eager Python `F.pad`/mask/recompute CUDA kernel launches per step and `4.2 GiB`
of transient `[N, D]` FP32 intermediate tensors so `grad_ckpt` recomputation is no longer needed.
Output layout `[N, 3, D]` (`float32`) allows a single `IAR2.unweighted_rms_norm_bf16(b.view(3*N, D))`
followed by a zero-copy `.view(N, 3*D)` into `hydra_ms_proj`.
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

MAX_TAP = 12
FWD_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages) — ~48 regs, 0 spills on SM90
BWD_CFG = (16, 64, 4, 2)   # ~76 regs, 0 spills, 0 atomics on SM90
BWD_TILES = 16


def _use_triton(x: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"))


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _pack_w36(w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, C: int) -> torch.Tensor:
    w36 = torch.zeros((36, C), dtype=torch.float32, device=w0.device)
    k0, k1, k2 = w0.shape[0], w1.shape[0], w2.shape[0]
    w36[0:k0].copy_(w0.reshape(k0, C).float())
    w36[12:12 + k1].copy_(w1.reshape(k1, C).float())
    w36[24:24 + k2].copy_(w2.reshape(k2, C).float())
    return w36


if _HAS_TRITON:
    @triton.jit
    def _hydra_msconv3_fwd_kernel(
        X_ptr, W36_ptr, DS_ptr, OUT_ptr,
        stride_xn,
        N, C,
        K0: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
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

        w0_0 = tl.load(W36_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1_0 = tl.load(W36_ptr + 12 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2_0 = tl.load(W36_ptr + 24 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        y0 = xf0 * w0_0[None, :]
        y1 = xf0 * w1_0[None, :]
        y2 = xf0 * w2_0[None, :]

        for r in tl.static_range(1, 12):
            if (r < K0) or (r < K1) or (r < K2):
                vr = mask_n & (rows >= r) & ((rows - r) >= ds)
                pr = tl.maximum(rows - r, 0)
                xr = tl.load(
                    X_ptr + pr[:, None].to(tl.int64) * stride_xn + cols[None, :],
                    mask=vr[:, None] & mask_c[None, :], other=0.0,
                ).to(tl.float32)
                if r < K0:
                    w0_r = tl.load(W36_ptr + (0 + r) * C + cols, mask=mask_c, other=0.0).to(tl.float32)
                    y0 = y0 + xr * w0_r[None, :]
                if r < K1:
                    w1_r = tl.load(W36_ptr + (12 + r) * C + cols, mask=mask_c, other=0.0).to(tl.float32)
                    y1 = y1 + xr * w1_r[None, :]
                if r < K2:
                    w2_r = tl.load(W36_ptr + (24 + r) * C + cols, mask=mask_c, other=0.0).to(tl.float32)
                    y2 = y2 + xr * w2_r[None, :]

        stride_on = 3 * C
        base_out = rows[:, None].to(tl.int64) * stride_on + cols[None, :]
        tl.store(OUT_ptr + base_out + 0 * C, y0, mask=mc2)
        tl.store(OUT_ptr + base_out + 1 * C, y1, mask=mc2)
        tl.store(OUT_ptr + base_out + 2 * C, y2, mask=mc2)

    @triton.jit
    def _bwd_lag_step(
        r: tl.constexpr,
        rows, xm, cols, mask_c, N, C, stride_gn,
        DY_ptr, W36_ptr, DS_ptr,
        K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
    ):
        vr = rows + r < N
        nr = tl.minimum(rows + r, N - 1)
        dsr = tl.load(DS_ptr + nr, mask=vr, other=N)
        mr = (vr & (rows >= dsr))[:, None] & mask_c[None, :]
        br = nr[:, None].to(tl.int64) * stride_gn + cols[None, :]

        dx_r = tl.zeros([xm.shape[0], xm.shape[1]], dtype=tl.float32)
        dw0_r = tl.zeros([xm.shape[1]], dtype=tl.float32)
        dw1_r = tl.zeros([xm.shape[1]], dtype=tl.float32)
        dw2_r = tl.zeros([xm.shape[1]], dtype=tl.float32)

        if r < K0:
            g0 = tl.load(DY_ptr + br + 0 * C, mask=mr, other=0.0).to(tl.float32)
            w0 = tl.load(W36_ptr + (0 + r) * C + cols, mask=mask_c, other=0.0).to(tl.float32)
            dx_r = dx_r + g0 * w0[None, :]
            dw0_r = tl.sum(g0 * xm, axis=0)
        if r < K1:
            g1 = tl.load(DY_ptr + br + 1 * C, mask=mr, other=0.0).to(tl.float32)
            w1 = tl.load(W36_ptr + (12 + r) * C + cols, mask=mask_c, other=0.0).to(tl.float32)
            dx_r = dx_r + g1 * w1[None, :]
            dw1_r = tl.sum(g1 * xm, axis=0)
        if r < K2:
            g2 = tl.load(DY_ptr + br + 2 * C, mask=mr, other=0.0).to(tl.float32)
            w2 = tl.load(W36_ptr + (24 + r) * C + cols, mask=mask_c, other=0.0).to(tl.float32)
            dx_r = dx_r + g2 * w2[None, :]
            dw2_r = tl.sum(g2 * xm, axis=0)
        return dx_r, dw0_r, dw1_r, dw2_r

    @triton.jit
    def _hydra_msconv3_bwd_kernel(
        DY_ptr, X_ptr, W36_ptr, DS_ptr,
        DX_ptr, DW_PART_ptr,
        stride_xn, stride_dxn,
        N, C,
        K0: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C
        stride_gn = 3 * C

        w0_0 = tl.load(W36_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1_0 = tl.load(W36_ptr + 12 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2_0 = tl.load(W36_ptr + 24 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw0_0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_8 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_9 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_10 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw0_11 = tl.zeros([BLOCK_C], dtype=tl.float32)

        dw1_0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_8 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_9 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_10 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1_11 = tl.zeros([BLOCK_C], dtype=tl.float32)

        dw2_0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_8 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_9 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_10 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2_11 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for tile in tl.range(0, TILES, loop_unroll_factor=1):
            rows = (pid_g * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_m = rows < N
            mc2 = mask_m[:, None] & mask_c[None, :]

            xm = tl.load(
                X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=mc2, other=0.0,
            ).to(tl.float32)

            base_g0 = rows[:, None].to(tl.int64) * stride_gn + cols[None, :]
            g0_0 = tl.load(DY_ptr + base_g0 + 0 * C, mask=mc2, other=0.0).to(tl.float32)
            g1_0 = tl.load(DY_ptr + base_g0 + 1 * C, mask=mc2, other=0.0).to(tl.float32)
            g2_0 = tl.load(DY_ptr + base_g0 + 2 * C, mask=mc2, other=0.0).to(tl.float32)

            dx = g0_0 * w0_0[None, :] + g1_0 * w1_0[None, :] + g2_0 * w2_0[None, :]
            dw0_0 += tl.sum(g0_0 * xm, axis=0)
            dw1_0 += tl.sum(g1_0 * xm, axis=0)
            dw2_0 += tl.sum(g2_0 * xm, axis=0)

            d1, a0, a1, a2 = _bwd_lag_step(1, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d1; dw0_1 += a0; dw1_1 += a1; dw2_1 += a2
            d2, a0, a1, a2 = _bwd_lag_step(2, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d2; dw0_2 += a0; dw1_2 += a1; dw2_2 += a2
            d3, a0, a1, a2 = _bwd_lag_step(3, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d3; dw0_3 += a0; dw1_3 += a1; dw2_3 += a2
            d4, a0, a1, a2 = _bwd_lag_step(4, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d4; dw0_4 += a0; dw1_4 += a1; dw2_4 += a2
            d5, a0, a1, a2 = _bwd_lag_step(5, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d5; dw0_5 += a0; dw1_5 += a1; dw2_5 += a2
            d6, a0, a1, a2 = _bwd_lag_step(6, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d6; dw0_6 += a0; dw1_6 += a1; dw2_6 += a2
            d7, a0, a1, a2 = _bwd_lag_step(7, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d7; dw0_7 += a0; dw1_7 += a1; dw2_7 += a2
            d8, a0, a1, a2 = _bwd_lag_step(8, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d8; dw0_8 += a0; dw1_8 += a1; dw2_8 += a2
            d9, a0, a1, a2 = _bwd_lag_step(9, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d9; dw0_9 += a0; dw1_9 += a1; dw2_9 += a2
            d10, a0, a1, a2 = _bwd_lag_step(10, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d10; dw0_10 += a0; dw1_10 += a1; dw2_10 += a2
            d11, a0, a1, a2 = _bwd_lag_step(11, rows, xm, cols, mask_c, N, C, stride_gn, DY_ptr, W36_ptr, DS_ptr, K0, K1, K2)
            dx += d11; dw0_11 += a0; dw1_11 += a1; dw2_11 += a2

            tl.store(
                DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :],
                dx.to(DX_ptr.dtype.element_ty),
                mask=mc2,
            )

        base_dw = pid_g.to(tl.int64) * (36 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0_0, mask=mask_c)
        if K0 > 1: tl.store(DW_PART_ptr + base_dw + 1 * C, dw0_1, mask=mask_c)
        if K0 > 2: tl.store(DW_PART_ptr + base_dw + 2 * C, dw0_2, mask=mask_c)
        if K0 > 3: tl.store(DW_PART_ptr + base_dw + 3 * C, dw0_3, mask=mask_c)
        if K0 > 4: tl.store(DW_PART_ptr + base_dw + 4 * C, dw0_4, mask=mask_c)
        if K0 > 5: tl.store(DW_PART_ptr + base_dw + 5 * C, dw0_5, mask=mask_c)
        if K0 > 6: tl.store(DW_PART_ptr + base_dw + 6 * C, dw0_6, mask=mask_c)
        if K0 > 7: tl.store(DW_PART_ptr + base_dw + 7 * C, dw0_7, mask=mask_c)
        if K0 > 8: tl.store(DW_PART_ptr + base_dw + 8 * C, dw0_8, mask=mask_c)
        if K0 > 9: tl.store(DW_PART_ptr + base_dw + 9 * C, dw0_9, mask=mask_c)
        if K0 > 10: tl.store(DW_PART_ptr + base_dw + 10 * C, dw0_10, mask=mask_c)
        if K0 > 11: tl.store(DW_PART_ptr + base_dw + 11 * C, dw0_11, mask=mask_c)

        tl.store(DW_PART_ptr + base_dw + 12 * C, dw1_0, mask=mask_c)
        if K1 > 1: tl.store(DW_PART_ptr + base_dw + 13 * C, dw1_1, mask=mask_c)
        if K1 > 2: tl.store(DW_PART_ptr + base_dw + 14 * C, dw1_2, mask=mask_c)
        if K1 > 3: tl.store(DW_PART_ptr + base_dw + 15 * C, dw1_3, mask=mask_c)
        if K1 > 4: tl.store(DW_PART_ptr + base_dw + 16 * C, dw1_4, mask=mask_c)
        if K1 > 5: tl.store(DW_PART_ptr + base_dw + 17 * C, dw1_5, mask=mask_c)
        if K1 > 6: tl.store(DW_PART_ptr + base_dw + 18 * C, dw1_6, mask=mask_c)
        if K1 > 7: tl.store(DW_PART_ptr + base_dw + 19 * C, dw1_7, mask=mask_c)
        if K1 > 8: tl.store(DW_PART_ptr + base_dw + 20 * C, dw1_8, mask=mask_c)
        if K1 > 9: tl.store(DW_PART_ptr + base_dw + 21 * C, dw1_9, mask=mask_c)
        if K1 > 10: tl.store(DW_PART_ptr + base_dw + 22 * C, dw1_10, mask=mask_c)
        if K1 > 11: tl.store(DW_PART_ptr + base_dw + 23 * C, dw1_11, mask=mask_c)

        tl.store(DW_PART_ptr + base_dw + 24 * C, dw2_0, mask=mask_c)
        if K2 > 1: tl.store(DW_PART_ptr + base_dw + 25 * C, dw2_1, mask=mask_c)
        if K2 > 2: tl.store(DW_PART_ptr + base_dw + 26 * C, dw2_2, mask=mask_c)
        if K2 > 3: tl.store(DW_PART_ptr + base_dw + 27 * C, dw2_3, mask=mask_c)
        if K2 > 4: tl.store(DW_PART_ptr + base_dw + 28 * C, dw2_4, mask=mask_c)
        if K2 > 5: tl.store(DW_PART_ptr + base_dw + 29 * C, dw2_5, mask=mask_c)
        if K2 > 6: tl.store(DW_PART_ptr + base_dw + 30 * C, dw2_6, mask=mask_c)
        if K2 > 7: tl.store(DW_PART_ptr + base_dw + 31 * C, dw2_7, mask=mask_c)
        if K2 > 8: tl.store(DW_PART_ptr + base_dw + 32 * C, dw2_8, mask=mask_c)
        if K2 > 9: tl.store(DW_PART_ptr + base_dw + 33 * C, dw2_9, mask=mask_c)
        if K2 > 10: tl.store(DW_PART_ptr + base_dw + 34 * C, dw2_10, mask=mask_c)
        if K2 > 11: tl.store(DW_PART_ptr + base_dw + 35 * C, dw2_11, mask=mask_c)


def _cpu_fwd(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    k0, k1, k2 = w0.shape[0], w1.shape[0], w2.shape[0]
    k_max = max(k0, k1, k2)
    xf = x.float()
    w0f = w0.reshape(k0, C).float()
    w1f = w1.reshape(k1, C).float()
    w2f = w2.reshape(k2, C).float()
    out = torch.empty((N, 3, C), dtype=torch.float32, device=x.device)
    b0 = xf * w0f[0]
    b1 = xf * w1f[0]
    b2 = xf * w2f[0]
    if N > 1:
        ds_i = ds.to(torch.int32)
        for r in range(1, min(k_max, N)):
            same_r = (ds_i[r:] == ds_i[:-r]).unsqueeze(-1).to(torch.float32)
            sh = xf[:-r] * same_r
            if r < k0:
                b0[r:] = b0[r:] + sh * w0f[r]
            if r < k1:
                b1[r:] = b1[r:] + sh * w1f[r]
            if r < k2:
                b2[r:] = b2[r:] + sh * w2f[r]
    out[:, 0, :] = b0
    out[:, 1, :] = b1
    out[:, 2, :] = b2
    return out


def _cpu_bwd(
    gy: torch.Tensor, x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, ds: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    k0, k1, k2 = w0.shape[0], w1.shape[0], w2.shape[0]
    k_max = max(k0, k1, k2)
    xf = x.float()
    w0f = w0.reshape(k0, C).float()
    w1f = w1.reshape(k1, C).float()
    w2f = w2.reshape(k2, C).float()
    gf = gy.reshape(N, 3, C).float()
    g0, g1, g2 = gf[:, 0], gf[:, 1], gf[:, 2]
    dx = g0 * w0f[0] + g1 * w1f[0] + g2 * w2f[0]
    dw0 = torch.zeros((k0, C), dtype=torch.float32, device=x.device)
    dw1 = torch.zeros((k1, C), dtype=torch.float32, device=x.device)
    dw2 = torch.zeros((k2, C), dtype=torch.float32, device=x.device)
    dw0[0] = (g0 * xf).sum(dim=0)
    dw1[0] = (g1 * xf).sum(dim=0)
    dw2[0] = (g2 * xf).sum(dim=0)
    if N > 1:
        ds_i = ds.to(torch.int32)
        for r in range(1, min(k_max, N)):
            same_r = (ds_i[r:] == ds_i[:-r]).unsqueeze(-1).to(torch.float32)
            xm_s = xf[:-r] * same_r
            acc_g = torch.zeros_like(xm_s)
            if r < k0:
                acc_g = acc_g + g0[r:] * w0f[r]
                dw0[r] = (g0[r:] * xm_s).sum(dim=0)
            if r < k1:
                acc_g = acc_g + g1[r:] * w1f[r]
                dw1[r] = (g1[r:] * xm_s).sum(dim=0)
            if r < k2:
                acc_g = acc_g + g2[r:] * w2f[r]
                dw2[r] = (g2[r:] * xm_s).sum(dim=0)
            dx[:-r] = dx[:-r] + acc_g * same_r
    return (
        dx.to(x.dtype),
        dw0.view_as(w0).to(w0.dtype).clone(),
        dw1.view_as(w1).to(w1.dtype).clone(),
        dw2.view_as(w2).to(w2.dtype).clone(),
    )


@torch.library.custom_op("sr01::hydra_msconv3_fwd", mutates_args=())
def hydra_msconv3_fwd_op(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, doc_start: torch.Tensor
) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.empty((N, 3, C), dtype=torch.float32, device=x.device)
    k0, k1, k2 = w0.shape[0], w1.shape[0], w2.shape[0]
    ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    if (not _use_triton(x)) or max(k0, k1, k2) > MAX_TAP:
        return _cpu_fwd(x, w0, w1, w2, ds)
    x2 = _prep_2d(x)
    w36 = _pack_w36(w0, w1, w2, C)
    out = torch.empty((N, 3, C), dtype=torch.float32, device=x.device)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _hydra_msconv3_fwd_kernel[grid](
        x2, w36, ds, out,
        x2.stride(0),
        N, C,
        K0=k0, K1=k1, K2=k2,
        BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@hydra_msconv3_fwd_op.register_fake
def _(x, w0, w1, w2, doc_start):
    N, C = x.shape
    return torch.empty((N, 3, C), dtype=torch.float32, device=x.device)


@torch.library.custom_op("sr01::hydra_msconv3_bwd", mutates_args=())
def hydra_msconv3_bwd_op(
    gy: torch.Tensor, x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return (
            torch.zeros((N, C), dtype=x.dtype, device=x.device),
            torch.zeros(w0.shape, dtype=w0.dtype, device=w0.device),
            torch.zeros(w1.shape, dtype=w1.dtype, device=w1.device),
            torch.zeros(w2.shape, dtype=w2.dtype, device=w2.device),
        )
    k0, k1, k2 = w0.shape[0], w1.shape[0], w2.shape[0]
    ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    if (not _use_triton(x)) or max(k0, k1, k2) > MAX_TAP:
        return _cpu_bwd(gy, x, w0, w1, w2, ds)
    x2 = _prep_2d(x)
    g3 = gy.reshape(N, 3, C).float().contiguous()
    w36 = _pack_w36(w0, w1, w2, C)
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    bn, bc, nw, ns = BWD_CFG
    tiles_eff = 2 if (not x.is_cuda) else BWD_TILES
    grid_n = triton.cdiv(N, bn * tiles_eff)
    dw_part = torch.empty((grid_n, 36, C), dtype=torch.float32, device=x.device)
    _hydra_msconv3_bwd_kernel[(grid_n, triton.cdiv(C, bc))](
        g3, x2, w36, ds,
        dx, dw_part,
        x2.stride(0), dx.stride(0),
        N, C,
        K0=k0, K1=k1, K2=k2,
        BLOCK_N=bn, BLOCK_C=bc, TILES=tiles_eff, num_warps=nw, num_stages=ns,
    )
    dw36 = dw_part.sum(dim=0)
    dw0 = dw36[0:k0].reshape(w0.shape).to(w0.dtype).clone()
    dw1 = dw36[12:12 + k1].reshape(w1.shape).to(w1.dtype).clone()
    dw2 = dw36[24:24 + k2].reshape(w2.shape).to(w2.dtype).clone()
    return dx, dw0, dw1, dw2


@hydra_msconv3_bwd_op.register_fake
def _(gy, x, w0, w1, w2, doc_start):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(w0.shape, dtype=w0.dtype, device=w0.device),
        torch.empty(w1.shape, dtype=w1.dtype, device=w1.device),
        torch.empty(w2.shape, dtype=w2.dtype, device=w2.device),
    )


def _setup_ctx(ctx, inputs, output):
    x, w0, w1, w2, doc_start = inputs
    if any(ctx.needs_input_grad) and not torch.is_inference_mode_enabled():
        ctx.save_for_backward(x, w0, w1, w2, doc_start)


def _backward(ctx, gy):
    x, w0, w1, w2, doc_start = ctx.saved_tensors
    dx, dw0, dw1, dw2 = hydra_msconv3_bwd_op(gy, x, w0, w1, w2, doc_start)
    return dx, dw0, dw1, dw2, None


hydra_msconv3_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


def hydra_msconv_3branch(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, doc_start: torch.Tensor
) -> torch.Tensor:
    return hydra_msconv3_fwd_op(x, w0, w1, w2, doc_start)
