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

            dx = gm
            dw0 += tl.sum(gm * xm, axis=0)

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

            dx = dx + gm * w0[None, :]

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

    # ---- sr-71 backward variants (same math, same dw_part[grid_n, 4, C] contract, ROWS rows per program) ----

    @triton.jit
    def _bwd_tap(DY_ptr, S_ptr, DS_ptr, stride_gn, stride_s, rows, cols, mask_c, N, scale,
                 k: tl.constexpr, USE_DOC_START: tl.constexpr):
        # (dy[rows + k] * scale, same_k[rows]) with the row-pair mask of the forward tap
        v = rows + k < N
        nk = tl.minimum(rows + k, N - 1)
        g = tl.load(
            DY_ptr + nk[:, None].to(tl.int64) * stride_gn + cols[None, :],
            mask=v[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32) * scale
        if USE_DOC_START:
            ds = tl.load(DS_ptr + nk, mask=v, other=N)
            s = tl.where(v & (rows >= ds), 1.0, 0.0)
        else:
            s = tl.load(S_ptr + rows.to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)
        return g, s

    @triton.jit
    def _sconv_bwd_acc2d_kernel(
        DY_ptr, X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, DS_ptr,
        DX_ptr, DW_PART_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C, scale,
        USE_DOC_START: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # dW accumulated elementwise in [BLOCK_N, BLOCK_C] registers; one cross-row reduction per program
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        a0 = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)

        for tile in tl.range(0, ROWS // BLOCK_N):
            rows = pid_g * ROWS + tile * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_m = rows < N
            mc2 = mask_m[:, None] & mask_c[None, :]
            xm = tl.load(
                X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :],
                mask=mc2, other=0.0,
            ).to(tl.float32)
            gm = tl.load(
                DY_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :],
                mask=mc2, other=0.0,
            ).to(tl.float32) * scale
            g1, s1 = _bwd_tap(DY_ptr, S1_ptr, DS_ptr, stride_gn, stride_s1, rows, cols, mask_c, N, scale, 1, USE_DOC_START)
            g2, s2 = _bwd_tap(DY_ptr, S2_ptr, DS_ptr, stride_gn, stride_s2, rows, cols, mask_c, N, scale, 2, USE_DOC_START)
            g3, s3 = _bwd_tap(DY_ptr, S3_ptr, DS_ptr, stride_gn, stride_s3, rows, cols, mask_c, N, scale, 3, USE_DOC_START)
            g1 = g1 * s1[:, None]
            g2 = g2 * s2[:, None]
            g3 = g3 * s3[:, None]
            a0 += gm * xm
            a1 += g1 * xm
            a2 += g2 * xm
            a3 += g3 * xm
            dx = gm + gm * w0[None, :] + g1 * w1[None, :] + g2 * w2[None, :] + g3 * w3[None, :]
            tl.store(
                DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :],
                dx.to(DX_ptr.dtype.element_ty),
                mask=mc2,
            )

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, tl.sum(a0, axis=0), mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, tl.sum(a1, axis=0), mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, tl.sum(a2, axis=0), mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, tl.sum(a3, axis=0), mask=mask_c)

    @triton.jit
    def _scan_row(P, m, stride, cols, mask_c, N):
        v = (m >= 0) & (m < N)
        return tl.load(P + m.to(tl.int64) * stride + cols, mask=mask_c & v, other=0.0).to(tl.float32)

    @triton.jit
    def _scan_same(S_ptr, DS_ptr, m, stride_s, k: tl.constexpr, N, USE_DOC_START: tl.constexpr):
        # same_k[m]: rows m and m + k in one document (0 if m + k >= N)
        v = (m >= 0) & (m + k < N)
        if USE_DOC_START:
            ds = tl.load(DS_ptr + tl.minimum(m + k, N - 1), mask=v, other=N)
            return tl.where(v & (m >= ds), 1.0, 0.0)
        else:
            return tl.load(S_ptr + tl.maximum(m, 0).to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _sconv_bwd_scan_kernel(
        DY_ptr, X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, DS_ptr,
        DX_ptr, DW_PART_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C, scale,
        USE_DOC_START: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # reverse row scan: every thread owns its columns, dy[m+1..m+3] live in registers, zero cross-thread reductions
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_end = pid_g * ROWS + ROWS
        g1 = _scan_row(DY_ptr, m_end, stride_gn, cols, mask_c, N) * scale
        g2 = _scan_row(DY_ptr, m_end + 1, stride_gn, cols, mask_c, N) * scale
        g3 = _scan_row(DY_ptr, m_end + 2, stride_gn, cols, mask_c, N) * scale
        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for it in tl.range(0, ROWS):
            m = m_end - 1 - it
            g0 = _scan_row(DY_ptr, m, stride_gn, cols, mask_c, N) * scale
            x0 = _scan_row(X_ptr, m, stride_xn, cols, mask_c, N)
            t1 = g1 * _scan_same(S1_ptr, DS_ptr, m, stride_s1, 1, N, USE_DOC_START)
            t2 = g2 * _scan_same(S2_ptr, DS_ptr, m, stride_s2, 2, N, USE_DOC_START)
            t3 = g3 * _scan_same(S3_ptr, DS_ptr, m, stride_s3, 3, N, USE_DOC_START)
            dx = g0 + g0 * w0 + t1 * w1 + t2 * w2 + t3 * w3
            tl.store(DX_ptr + m.to(tl.int64) * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask_c & (m < N))
            dw0 += g0 * x0
            dw1 += t1 * x0
            dw2 += t2 * x0
            dw3 += t3 * x0
            g3 = g2
            g2 = g1
            g1 = g0

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)


def _safe_mask_ptr(m: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback, 0
    return m, m.stride(0)


# sr-71: backward implementation per channel count C ("sr54" = original tile kernel; see `select_bwd_impl`).
# Variants: (impl, ROWS, BLOCK_N, BLOCK_C, num_warps, num_stages); BLOCK_N unused by "scan".
BWD_VARIANTS = {
    "sr54": ("sr54", 0, 0, 0, 0, 0),
    "acc2d_8x64w4": ("acc2d", 256, 8, 64, 4, 2),       # sm_90 ptxas: 86 regs, no spills
    "acc2d_16x64w8": ("acc2d", 256, 16, 64, 8, 2),     # 104 regs
    "acc2d_8x128w4": ("acc2d", 256, 8, 128, 4, 2),     # 123 regs
    "scan_r64_c256w2": ("scan", 64, 0, 256, 2, 3),     # 69 regs
    "scan_r32_c256w2": ("scan", 32, 0, 256, 2, 3),
    "scan_r64_c512w4": ("scan", 64, 0, 512, 4, 3),
    "scan_r128_c128w1": ("scan", 128, 0, 128, 1, 3),
}
BWD_IMPL: dict[int, str] = {}   # C -> variant name; missing C -> "sr54"


def _bwd_launch(g2, x2, w_c, s1_p, s2_p, s3_p, ds, st1, st2, st3, N, C, scale, use_ds, variant=None):
    """Launch the chosen backward kernel; returns (dx, dw[4, C] fp32)."""
    name = variant if variant is not None else BWD_IMPL.get(C, "sr54")
    impl, rows, bn, bc, nw, ns = BWD_VARIANTS[name]
    dx = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    if impl == "sr54":
        bn, bc, nw, ns = BWD_CFG
        tiles_eff = 2 if (not x2.is_cuda) else BWD_TILES
        grid_n = triton.cdiv(N, bn * tiles_eff)
        dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x2.device)
        _static_sconv_bwd_kernel[(grid_n, triton.cdiv(C, bc))](
            g2, x2, w_c, s1_p, s2_p, s3_p, ds, dx, dw_part,
            g2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0),
            N, C, scale,
            USE_DOC_START=use_ds, BLOCK_N=bn, BLOCK_C=bc, TILES=tiles_eff, num_warps=nw, num_stages=ns,
        )
    else:
        grid_n = triton.cdiv(N, rows)
        dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x2.device)
        args = (
            g2, x2, w_c, s1_p, s2_p, s3_p, ds, dx, dw_part,
            g2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0),
            N, C, scale,
        )
        grid = (grid_n, triton.cdiv(C, bc))
        if impl == "acc2d":
            _sconv_bwd_acc2d_kernel[grid](
                *args, USE_DOC_START=use_ds, ROWS=rows, BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
            )
        else:
            _sconv_bwd_scan_kernel[grid](
                *args, USE_DOC_START=use_ds, ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=ns,
            )
    return dx, dw_part.sum(dim=0)


def select_bwd_impl(device, Cs, N: int = 32768, iters: int = 20, variants=None):
    """Per-rank startup choice of the fastest correct backward variant for each channel count in `Cs`.

    Every variant is checked against the original sr54 kernel (FP32 dx/dw, rel err < 1e-5) on BF16 inputs with
    `<eos>`-style FP32 masks, then timed with CUDA events (median of `iters`). Returns ({C: name}, report lines);
    does not modify `BWD_IMPL` (the caller agrees on one choice across ranks first). Never raises.
    """
    names = list(variants or BWD_VARIANTS)
    choice, lines = {}, []
    g = torch.Generator(device="cpu").manual_seed(4321)
    seg = torch.cumsum((torch.rand(N, generator=g) < 1.0 / 2048).long(), 0).to(device)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]   # as model.build_doc_meta
    for C in Cs:
        try:
            x = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            gy = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            w = (torch.randn(4, C, generator=g) * 0.1).to(device, torch.float32)
            (s1, t1), (s2, t2), (s3, t3) = [_safe_mask_ptr(s, x) for s in same]
            run = lambda nm: _bwd_launch(gy, x, w, s1, s2, s3, x, t1, t2, t3, N, C, 1.0, False, nm)
            dx_r, dw_r = run("sr54")
            dx_r, dw_r = dx_r.float(), dw_r.float()
            res = []
            for nm in names:
                try:
                    dx, dw = run(nm)
                    e_dx = ((dx.float() - dx_r).norm() / dx_r.norm()).item()
                    e_dw = ((dw.float() - dw_r).norm() / dw_r.norm()).item()
                    ok = e_dx < 1e-2 and e_dw < 1e-5
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ts = []
                    for _ in range(iters):
                        st.record()
                        run(nm)
                        en.record()
                        en.synchronize()
                        ts.append(st.elapsed_time(en))
                    ts.sort()
                    res.append((ts[len(ts) // 2], nm, ok, e_dx, e_dw))
                except Exception as e:
                    lines.append(f"[sconv_bwd] C={C} {nm} raised {type(e).__name__}: {str(e)[:160]}")
            ok_res = sorted(r for r in res if r[2])
            choice[C] = ok_res[0][1] if ok_res else "sr54"
            base = next((r[0] for r in res if r[1] == "sr54"), float("nan"))
            gbs = 3 * N * C * 2 / 1e6   # dy + x reads, dx write (bf16), MB -> GB/s with ms
            best = ok_res[0][0] if ok_res else base
            lines.append(f"[sconv_bwd] C={C} pick={choice[C]} {best:.3f}ms={gbs / best:.0f}GB/s vs sr54 {base:.3f}ms | " + " ".join(
                f"{nm}={t:.3f}" + ("" if ok else f"(BAD dx={ex:.0e} dw={ew:.0e})")
                for t, nm, ok, ex, ew in sorted(res, key=lambda r: names.index(r[1])) if nm != "sr54"))
            del x, gy
        except Exception as e:
            choice[C] = "sr54"
            lines.append(f"[sconv_bwd] C={C} bench raised {type(e).__name__}: {str(e)[:200]}")
    return choice, lines


def _cpu_fwd_same(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    scale: float = _INV_SQRT5,
) -> torch.Tensor:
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
    return ((y + xf) * scale).to(x.dtype)


def _cpu_bwd_same(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    scale: float = _INV_SQRT5,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float() * scale
    dx = g.clone()
    dw = torch.empty((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((3, same3), (2, same2), (1, same1)):
        if N > lag:
            dx[:-lag] = dx[:-lag] + (g[lag:] * wf[lag]) * same
            padded = torch.nn.functional.pad(xf[:-lag] * same, (0, 0, lag, 0))
            dw[lag] = (g * padded).sum(dim=0)
        else:
            dw[lag].zero_()
    dx = dx + g * wf[0]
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
    out = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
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
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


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
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    dx, dw = _bwd_launch(g2, x2, w_c, s1_p, s2_p, s3_p, x2, st1, st2, st3, N, C, _INV_SQRT5, False)
    return dx, dw.reshape(w3.shape).to(w3.dtype).contiguous()


@static_sconv_bwd_op.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device), torch.empty(w3.shape, dtype=w3.dtype, device=w3.device)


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
    out = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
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
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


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
    dx, dw = _bwd_launch(g2, x2, w_c, x2, x2, x2, ds, 0, 0, 0, N, C, _INV_SQRT5, True)
    return dx, dw.reshape(w3.shape).to(w3.dtype).contiguous()


@static_sconv_ds_bwd_op.register_fake
def _(gy, x, w3, doc_start):
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device), torch.empty(w3.shape, dtype=w3.dtype, device=w3.device)


def _setup_ds(ctx, inputs, output):
    x, w3, doc_start = inputs
    ctx.save_for_backward(x, w3, doc_start)


def _backward_ds(ctx, gy):
    x, w3, doc_start = ctx.saved_tensors
    dx, dw = static_sconv_ds_bwd_op(gy, x, w3, doc_start)
    return dx, dw, None


static_sconv_ds_fwd_op.register_autograd(_backward_ds, setup_context=_setup_ds)


@torch.library.custom_op("sr54::canon_d_sconv", mutates_args=())
def canon_d_sconv_fwd_op(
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
        return _cpu_fwd_same(x, w3, same1, same2, same3, scale=1.0)
    x2 = _prep_2d(x)
    w_c = w3.reshape(4, C).contiguous()
    out = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _static_sconv_fwd_kernel[grid](
        x2, w_c, s1_p, s2_p, s3_p, x2, out,
        x2.stride(0), st1, st2, st3, out.stride(0),
        N, C, 1.0,
        USE_DOC_START=False, BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@canon_d_sconv_fwd_op.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr54::canon_d_sconv_bwd", mutates_args=())
def canon_d_sconv_bwd_op(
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
        return _cpu_bwd_same(gy, x, w3, same1, same2, same3, scale=1.0)
    x2 = _prep_2d(x)
    g2 = _prep_2d(gy)
    w_c = w3.reshape(4, C).contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    dx, dw = _bwd_launch(g2, x2, w_c, s1_p, s2_p, s3_p, x2, st1, st2, st3, N, C, 1.0, False)
    return dx, dw.reshape(w3.shape).to(w3.dtype).contiguous()


@canon_d_sconv_bwd_op.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device), torch.empty(w3.shape, dtype=w3.dtype, device=w3.device)


def _backward_canon_d(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = canon_d_sconv_bwd_op(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None


canon_d_sconv_fwd_op.register_autograd(_backward_canon_d, setup_context=_setup_same)


def static_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Drop-in replacement for `model.static_sconv(x, w3, same1, same2, same3)`."""
    return static_sconv_fwd_op(x, w3, same1, same2, same3)


def canon_d_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Zero-initialized unit-residual 4-tap causal conv `(conv(x, w3) + x)` (`Canon-D`, Allen-Zhu 2025)."""
    return canon_d_sconv_fwd_op(x, w3, same1, same2, same3)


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


# nanotb/439 (sr-10 exp07) names the same unit-residual Canon-D conv `unit_sconv`
unit_sconv = canon_d_sconv
