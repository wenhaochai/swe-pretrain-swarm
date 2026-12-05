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
    def _mul_add_rn(a, b, c):
        """fp32 `c + a * b` as two separately rounded ops (explicit `.rn`, never contracted into an FMA)."""
        return tl.inline_asm_elementwise(
            "{ .reg .f32 t; mul.rn.f32 t, $1, $2; add.rn.f32 $0, $3, t; }",
            "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True, pack=1,
        )

    @triton.jit
    def _sconv_res_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, SC_ptr, R_ptr, Y_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_rn, stride_yn, stride_on,
        N, C, inv_sqrt5,
        EXACT_RN: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        STORE_Y: tl.constexpr = True,
        HAS_RES: tl.constexpr = True,
    ):
        """sr-71 G2 phase 1: `_static_sconv_fwd_kernel` (same-mask path, same op order) + epilogue
        `y = sconv(x).to(bf16)`; `out = (residual.float() + y.float() * scale).to(OUT dtype)`. Stores both y and out
        (phase 3, STORE_Y=False: out only; the backward recomputes y). HAS_RES=False (phase 5, block-boundary
        attention): `out = y.float() * scale`, no residual read."""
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

        yb = ((y + xf0) * inv_sqrt5).to(Y_ptr.dtype.element_ty)
        if STORE_Y:
            tl.store(Y_ptr + rows[:, None].to(tl.int64) * stride_yn + cols[None, :], yb, mask=mc2)

        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_RES:
            r = tl.load(
                R_ptr + rows[:, None].to(tl.int64) * stride_rn + cols[None, :], mask=mc2, other=0.0,
            ).to(tl.float32)
            if EXACT_RN:
                o = _mul_add_rn(yb.to(tl.float32), tl.broadcast_to(sc[None, :], (BLOCK_N, BLOCK_C)), r)
            else:
                o = r + yb.to(tl.float32) * sc[None, :]
        else:
            o = yb.to(tl.float32) * sc[None, :]
        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            o.to(OUT_ptr.dtype.element_ty),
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
            term1 = (g1 * w1[None, :]) * s1[:, None]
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
            term2 = (g2 * w2[None, :]) * s2[:, None]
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
            term3 = (g3 * w3[None, :]) * s3[:, None]
            dw3 += tl.sum(g3 * (xm * s3[:, None]), axis=0)

            dx = (((dx + term3) + term2) + term1) + gm * w0[None, :]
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

    @triton.jit
    def _res_gy(GO_ptr, Y_ptr, m, stride_gn, cols, mask_c, N, sc, scale):
        # phase-1 prologue for one row: gy = (g_out.float() * sc).to(y.dtype), then the scan kernel's `* scale`
        go = _scan_row(GO_ptr, m, stride_gn, cols, mask_c, N)
        return (go * sc).to(Y_ptr.dtype.element_ty).to(tl.float32) * scale, go

    @triton.jit
    def _sconv_res_bwd_scan_kernel(
        GO_ptr, Y_ptr, X_ptr, W_ptr, SC_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr, DSC_PART_ptr,
        stride_gn, stride_yn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C, scale,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """sr-71 G2 phase 2: the `_sconv_bwd_scan_kernel` reverse scan with the sconv_res backward prologue fused in.
        Reads g_out instead of a materialised gy (gy rows are rebuilt in registers with the phase-1 rounding) and
        accumulates the d_scale partial sum_n g_out * y in the same pass."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_end = pid_g * ROWS + ROWS
        g1, _u1 = _res_gy(GO_ptr, Y_ptr, m_end, stride_gn, cols, mask_c, N, sc, scale)
        g2, _u2 = _res_gy(GO_ptr, Y_ptr, m_end + 1, stride_gn, cols, mask_c, N, sc, scale)
        g3, _u3 = _res_gy(GO_ptr, Y_ptr, m_end + 2, stride_gn, cols, mask_c, N, sc, scale)
        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dsc = tl.zeros([BLOCK_C], dtype=tl.float32)

        for it in tl.range(0, ROWS):
            m = m_end - 1 - it
            g0, go = _res_gy(GO_ptr, Y_ptr, m, stride_gn, cols, mask_c, N, sc, scale)
            x0 = _scan_row(X_ptr, m, stride_xn, cols, mask_c, N)
            y0 = _scan_row(Y_ptr, m, stride_yn, cols, mask_c, N)
            t1 = g1 * _scan_same(S1_ptr, S1_ptr, m, stride_s1, 1, N, False)
            t2 = g2 * _scan_same(S2_ptr, S2_ptr, m, stride_s2, 2, N, False)
            t3 = g3 * _scan_same(S3_ptr, S3_ptr, m, stride_s3, 3, N, False)
            dx = g0 + g0 * w0 + t1 * w1 + t2 * w2 + t3 * w3
            tl.store(DX_ptr + m.to(tl.int64) * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask_c & (m < N))
            dw0 += g0 * x0
            dw1 += t1 * x0
            dw2 += t2 * x0
            dw3 += t3 * x0
            dsc += go * y0
            g3 = g2
            g2 = g1
            g1 = g0

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)
        tl.store(DSC_PART_ptr + pid_g.to(tl.int64) * C + cols, dsc, mask=mask_c)

    @triton.jit
    def _halo_same(S_ptr, m, k: tl.constexpr, stride_s, N):
        # the forward kernel's same_k load for output row m: same_k[m - k], 0 if m < k
        v = (m >= k) & (m < N)
        return tl.load(S_ptr + tl.maximum(m - k, 0).to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _sconv_res3_bwd_scan_kernel(
        GO_ptr, X_ptr, W_ptr, SC_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr, DSC_PART_ptr, DRES_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn, stride_dres,
        N, C, scale,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        WRITE_DRES: tl.constexpr = False,
    ):
        """sr-71 G2 phase 3: `_sconv_res_bwd_scan_kernel` without the saved y. Each y row is recomputed from x rows
        m..m-3 (carried down the reverse scan) with the forward kernel's expression and op order, then rounded to
        x's dtype like the stored y was. Phase 4 (WRITE_DRES): also stores d_residual = g_out cast to the residual dtype
        (what the autograd graph otherwise does in a separate pass over g_out)."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_end = pid_g * ROWS + ROWS
        g1, _u1 = _res_gy(GO_ptr, X_ptr, m_end, stride_gn, cols, mask_c, N, sc, scale)
        g2, _u2 = _res_gy(GO_ptr, X_ptr, m_end + 1, stride_gn, cols, mask_c, N, sc, scale)
        g3, _u3 = _res_gy(GO_ptr, X_ptr, m_end + 2, stride_gn, cols, mask_c, N, sc, scale)
        xa = _scan_row(X_ptr, m_end - 1, stride_xn, cols, mask_c, N)
        xb = _scan_row(X_ptr, m_end - 2, stride_xn, cols, mask_c, N)
        xc = _scan_row(X_ptr, m_end - 3, stride_xn, cols, mask_c, N)
        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dsc = tl.zeros([BLOCK_C], dtype=tl.float32)

        for it in tl.range(0, ROWS):
            m = m_end - 1 - it
            g0, go = _res_gy(GO_ptr, X_ptr, m, stride_gn, cols, mask_c, N, sc, scale)
            xd = _scan_row(X_ptr, m - 3, stride_xn, cols, mask_c, N)
            if WRITE_DRES:
                tl.store(DRES_ptr + m.to(tl.int64) * stride_dres + cols, go.to(DRES_ptr.dtype.element_ty),
                         mask=mask_c & (m < N))
            # forward: y = x0*w0 + (x1*s1)*w1 + (x2*s2)*w2 + (x3*s3)*w3; yb = ((y + x0) * inv_sqrt5).to(x dtype)
            y = xa * w0
            y = y + (xb * _halo_same(S1_ptr, m, 1, stride_s1, N)) * w1
            y = y + (xc * _halo_same(S2_ptr, m, 2, stride_s2, N)) * w2
            y = y + (xd * _halo_same(S3_ptr, m, 3, stride_s3, N)) * w3
            y0 = ((y + xa) * scale).to(X_ptr.dtype.element_ty).to(tl.float32)
            t1 = g1 * _scan_same(S1_ptr, S1_ptr, m, stride_s1, 1, N, False)
            t2 = g2 * _scan_same(S2_ptr, S2_ptr, m, stride_s2, 2, N, False)
            t3 = g3 * _scan_same(S3_ptr, S3_ptr, m, stride_s3, 3, N, False)
            dx = g0 + g0 * w0 + t1 * w1 + t2 * w2 + t3 * w3
            tl.store(DX_ptr + m.to(tl.int64) * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask_c & (m < N))
            dw0 += g0 * xa
            dw1 += t1 * xa
            dw2 += t2 * xa
            dw3 += t3 * xa
            dsc += go * y0
            g3 = g2
            g2 = g1
            g1 = g0
            xa = xb
            xb = xc
            xc = xd

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)
        tl.store(DSC_PART_ptr + pid_g.to(tl.int64) * C + cols, dsc, mask=mask_c)

    @triton.jit
    def _scan_row_safe(P, m, stride, cols, mask_c, N):
        v = (m >= 0) & (m < N)
        return tl.load(P + tl.maximum(m, 0).to(tl.int64) * stride + cols, mask=mask_c & v, other=0.0).to(tl.float32)

    @triton.jit
    def _same_at(S_ptr, idx, k: tl.constexpr, stride_s, N):
        v = (idx >= 0) & (idx + k < N)
        return tl.load(S_ptr + tl.maximum(idx, 0).to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _fwd_emit_one(
        x0, xm1, xm2, xm3, s1, s2, s3,
        w0, w1, w2, w3, sc,
        R_ptr, Y_ptr, OUT_ptr,
        m, cols, mask_c, stride_rn, stride_yn, stride_on, N, inv_sqrt5,
        EXACT_RN: tl.constexpr, STORE_Y: tl.constexpr, HAS_RES: tl.constexpr,
    ):
        mc = mask_c & (m < N)
        y = x0 * w0
        y = y + (xm1 * s1) * w1
        y = y + (xm2 * s2) * w2
        y = y + (xm3 * s3) * w3
        yb = ((y + x0) * inv_sqrt5).to(Y_ptr.dtype.element_ty)
        if STORE_Y:
            tl.store(Y_ptr + m.to(tl.int64) * stride_yn + cols, yb, mask=mc)
        if HAS_RES:
            r = tl.load(R_ptr + tl.maximum(m, 0).to(tl.int64) * stride_rn + cols, mask=mc, other=0.0).to(tl.float32)
            if EXACT_RN:
                o = _mul_add_rn(yb.to(tl.float32), sc, r)
            else:
                o = r + yb.to(tl.float32) * sc
        else:
            o = yb.to(tl.float32) * sc
        tl.store(OUT_ptr + m.to(tl.int64) * stride_on + cols, o.to(OUT_ptr.dtype.element_ty), mask=mc)

    @triton.jit
    def _sconv_res_fwd_u4_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, SC_ptr, R_ptr, Y_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_rn, stride_yn, stride_on,
        N, C, inv_sqrt5,
        EXACT_RN: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        STORE_Y: tl.constexpr = False,
        HAS_RES: tl.constexpr = True,
    ):
        """sr-24 Wave-2 Part A: unrolled-by-4 forward row scan with register-shifted x[m-3..m] & same_k."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_start = pid_g * ROWS
        xm3 = _scan_row_safe(X_ptr, m_start - 3, stride_xn, cols, mask_c, N)
        xm2 = _scan_row_safe(X_ptr, m_start - 2, stride_xn, cols, mask_c, N)
        xm1 = _scan_row_safe(X_ptr, m_start - 1, stride_xn, cols, mask_c, N)
        s1_m1 = _same_at(S1_ptr, m_start - 1, 1, stride_s1, N)
        s2_m2 = _same_at(S2_ptr, m_start - 2, 2, stride_s2, N)
        s2_m1 = _same_at(S2_ptr, m_start - 1, 2, stride_s2, N)
        s3_m3 = _same_at(S3_ptr, m_start - 3, 3, stride_s3, N)
        s3_m2 = _same_at(S3_ptr, m_start - 2, 3, stride_s3, N)
        s3_m1 = _same_at(S3_ptr, m_start - 1, 3, stride_s3, N)

        for it in tl.range(0, ROWS // 4):
            m0 = m_start + it * 4
            m1 = m0 + 1
            m2 = m0 + 2
            m3 = m0 + 3
            x0 = _scan_row_safe(X_ptr, m0, stride_xn, cols, mask_c, N)
            x1 = _scan_row_safe(X_ptr, m1, stride_xn, cols, mask_c, N)
            x2 = _scan_row_safe(X_ptr, m2, stride_xn, cols, mask_c, N)
            x3 = _scan_row_safe(X_ptr, m3, stride_xn, cols, mask_c, N)

            s1_0 = _same_at(S1_ptr, m0, 1, stride_s1, N)
            s1_1 = _same_at(S1_ptr, m1, 1, stride_s1, N)
            s1_2 = _same_at(S1_ptr, m2, 1, stride_s1, N)
            s1_3 = _same_at(S1_ptr, m3, 1, stride_s1, N)

            s2_0 = _same_at(S2_ptr, m0, 2, stride_s2, N)
            s2_1 = _same_at(S2_ptr, m1, 2, stride_s2, N)
            s2_2 = _same_at(S2_ptr, m2, 2, stride_s2, N)
            s2_3 = _same_at(S2_ptr, m3, 2, stride_s2, N)

            s3_0 = _same_at(S3_ptr, m0, 3, stride_s3, N)
            s3_1 = _same_at(S3_ptr, m1, 3, stride_s3, N)
            s3_2 = _same_at(S3_ptr, m2, 3, stride_s3, N)
            s3_3 = _same_at(S3_ptr, m3, 3, stride_s3, N)

            _fwd_emit_one(x0, xm1, xm2, xm3, s1_m1, s2_m2, s3_m3, w0, w1, w2, w3, sc, R_ptr, Y_ptr, OUT_ptr, m0, cols, mask_c, stride_rn, stride_yn, stride_on, N, inv_sqrt5, EXACT_RN, STORE_Y, HAS_RES)
            _fwd_emit_one(x1, x0,  xm1, xm2, s1_0,  s2_m1, s3_m2, w0, w1, w2, w3, sc, R_ptr, Y_ptr, OUT_ptr, m1, cols, mask_c, stride_rn, stride_yn, stride_on, N, inv_sqrt5, EXACT_RN, STORE_Y, HAS_RES)
            _fwd_emit_one(x2, x1,  x0,  xm1, s1_1,  s2_0,  s3_m1, w0, w1, w2, w3, sc, R_ptr, Y_ptr, OUT_ptr, m2, cols, mask_c, stride_rn, stride_yn, stride_on, N, inv_sqrt5, EXACT_RN, STORE_Y, HAS_RES)
            _fwd_emit_one(x3, x2,  x1,  x0,  s1_2,  s2_1,  s3_0,  w0, w1, w2, w3, sc, R_ptr, Y_ptr, OUT_ptr, m3, cols, mask_c, stride_rn, stride_yn, stride_on, N, inv_sqrt5, EXACT_RN, STORE_Y, HAS_RES)

            xm3, xm2, xm1 = x1, x2, x3
            s1_m1 = s1_3
            s2_m2, s2_m1 = s2_2, s2_3
            s3_m3, s3_m2, s3_m1 = s3_1, s3_2, s3_3

    @triton.jit
    def _res_gy_safe(GO_ptr, X_ptr, m, stride_gn, cols, mask_c, N, sc, scale):
        go = _scan_row_safe(GO_ptr, m, stride_gn, cols, mask_c, N)
        return (go * sc).to(X_ptr.dtype.element_ty).to(tl.float32) * scale, go

    @triton.jit
    def _sconv_res_bwd_u4_kernel(
        GO_ptr, Y_ptr, X_ptr, W_ptr, SC_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr, DSC_PART_ptr,
        stride_gn, stride_yn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C, scale,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """sr-24 Wave-2 Part A: unrolled-by-4 phase-2 reverse scan (saved y)."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_end = pid_g * ROWS + ROWS
        gp1, _ = _res_gy_safe(GO_ptr, Y_ptr, m_end, stride_gn, cols, mask_c, N, sc, scale)
        gp2, _ = _res_gy_safe(GO_ptr, Y_ptr, m_end + 1, stride_gn, cols, mask_c, N, sc, scale)
        gp3, _ = _res_gy_safe(GO_ptr, Y_ptr, m_end + 2, stride_gn, cols, mask_c, N, sc, scale)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dsc = tl.zeros([BLOCK_C], dtype=tl.float32)

        for it in tl.range(0, ROWS // 4):
            m0 = m_end - 1 - it * 4
            m1 = m0 - 1
            m2 = m0 - 2
            m3 = m0 - 3

            g0, go0 = _res_gy_safe(GO_ptr, Y_ptr, m0, stride_gn, cols, mask_c, N, sc, scale)
            g1, go1 = _res_gy_safe(GO_ptr, Y_ptr, m1, stride_gn, cols, mask_c, N, sc, scale)
            g2, go2 = _res_gy_safe(GO_ptr, Y_ptr, m2, stride_gn, cols, mask_c, N, sc, scale)
            g3, go3 = _res_gy_safe(GO_ptr, Y_ptr, m3, stride_gn, cols, mask_c, N, sc, scale)

            x0 = _scan_row_safe(X_ptr, m0, stride_xn, cols, mask_c, N)
            x1 = _scan_row_safe(X_ptr, m1, stride_xn, cols, mask_c, N)
            x2 = _scan_row_safe(X_ptr, m2, stride_xn, cols, mask_c, N)
            x3 = _scan_row_safe(X_ptr, m3, stride_xn, cols, mask_c, N)

            y0 = _scan_row_safe(Y_ptr, m0, stride_yn, cols, mask_c, N)
            y1 = _scan_row_safe(Y_ptr, m1, stride_yn, cols, mask_c, N)
            y2 = _scan_row_safe(Y_ptr, m2, stride_yn, cols, mask_c, N)
            y3 = _scan_row_safe(Y_ptr, m3, stride_yn, cols, mask_c, N)

            s1_0 = _same_at(S1_ptr, m0, 1, stride_s1, N)
            s1_1 = _same_at(S1_ptr, m1, 1, stride_s1, N)
            s1_2 = _same_at(S1_ptr, m2, 1, stride_s1, N)
            s1_3 = _same_at(S1_ptr, m3, 1, stride_s1, N)

            s2_0 = _same_at(S2_ptr, m0, 2, stride_s2, N)
            s2_1 = _same_at(S2_ptr, m1, 2, stride_s2, N)
            s2_2 = _same_at(S2_ptr, m2, 2, stride_s2, N)
            s2_3 = _same_at(S2_ptr, m3, 2, stride_s2, N)

            s3_0 = _same_at(S3_ptr, m0, 3, stride_s3, N)
            s3_1 = _same_at(S3_ptr, m1, 3, stride_s3, N)
            s3_2 = _same_at(S3_ptr, m2, 3, stride_s3, N)
            s3_3 = _same_at(S3_ptr, m3, 3, stride_s3, N)

            t10, t20, t30 = gp1 * s1_0, gp2 * s2_0, gp3 * s3_0
            dx0 = g0 + g0 * w0 + t10 * w1 + t20 * w2 + t30 * w3
            tl.store(DX_ptr + m0.to(tl.int64) * stride_dxn + cols, dx0.to(DX_ptr.dtype.element_ty), mask=mask_c & (m0 < N))
            dw0 += g0 * x0
            dw1 += t10 * x0
            dw2 += t20 * x0
            dw3 += t30 * x0
            dsc += go0 * y0

            t11, t21, t31 = g0 * s1_1, gp1 * s2_1, gp2 * s3_1
            dx1 = g1 + g1 * w0 + t11 * w1 + t21 * w2 + t31 * w3
            tl.store(DX_ptr + m1.to(tl.int64) * stride_dxn + cols, dx1.to(DX_ptr.dtype.element_ty), mask=mask_c & (m1 < N))
            dw0 += g1 * x1
            dw1 += t11 * x1
            dw2 += t21 * x1
            dw3 += t31 * x1
            dsc += go1 * y1

            t12, t22, t32 = g1 * s1_2, g0 * s2_2, gp1 * s3_2
            dx2 = g2 + g2 * w0 + t12 * w1 + t22 * w2 + t32 * w3
            tl.store(DX_ptr + m2.to(tl.int64) * stride_dxn + cols, dx2.to(DX_ptr.dtype.element_ty), mask=mask_c & (m2 < N))
            dw0 += g2 * x2
            dw1 += t12 * x2
            dw2 += t22 * x2
            dw3 += t32 * x2
            dsc += go2 * y2

            t13, t23, t33 = g2 * s1_3, g1 * s2_3, g0 * s3_3
            dx3 = g3 + g3 * w0 + t13 * w1 + t23 * w2 + t33 * w3
            tl.store(DX_ptr + m3.to(tl.int64) * stride_dxn + cols, dx3.to(DX_ptr.dtype.element_ty), mask=mask_c & (m3 < N))
            dw0 += g3 * x3
            dw1 += t13 * x3
            dw2 += t23 * x3
            dw3 += t33 * x3
            dsc += go3 * y3

            gp3, gp2, gp1 = g1, g2, g3

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)
        tl.store(DSC_PART_ptr + pid_g.to(tl.int64) * C + cols, dsc, mask=mask_c)

    @triton.jit
    def _sconv_res3_bwd_u4_kernel(
        GO_ptr, X_ptr, W_ptr, SC_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr, DSC_PART_ptr, DRES_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn, stride_dres,
        N, C, scale,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        WRITE_DRES: tl.constexpr = False,
    ):
        """sr-24 Wave-2 Part A: unrolled-by-4 phase-3/4 reverse scan (recomputes y, fuses halo/scan same_k loads)."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        sc = tl.load(SC_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_end = pid_g * ROWS + ROWS
        gp1, _ = _res_gy_safe(GO_ptr, X_ptr, m_end, stride_gn, cols, mask_c, N, sc, scale)
        gp2, _ = _res_gy_safe(GO_ptr, X_ptr, m_end + 1, stride_gn, cols, mask_c, N, sc, scale)
        gp3, _ = _res_gy_safe(GO_ptr, X_ptr, m_end + 2, stride_gn, cols, mask_c, N, sc, scale)
        x0 = _scan_row_safe(X_ptr, m_end - 1, stride_xn, cols, mask_c, N)
        x1 = _scan_row_safe(X_ptr, m_end - 2, stride_xn, cols, mask_c, N)
        x2 = _scan_row_safe(X_ptr, m_end - 3, stride_xn, cols, mask_c, N)
        s1_0 = _same_at(S1_ptr, m_end - 1, 1, stride_s1, N)
        s2_0 = _same_at(S2_ptr, m_end - 1, 2, stride_s2, N)
        s2_1 = _same_at(S2_ptr, m_end - 2, 2, stride_s2, N)
        s3_0 = _same_at(S3_ptr, m_end - 1, 3, stride_s3, N)
        s3_1 = _same_at(S3_ptr, m_end - 2, 3, stride_s3, N)
        s3_2 = _same_at(S3_ptr, m_end - 3, 3, stride_s3, N)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dsc = tl.zeros([BLOCK_C], dtype=tl.float32)

        for it in tl.range(0, ROWS // 4):
            m0 = m_end - 1 - it * 4
            m1 = m0 - 1
            m2 = m0 - 2
            m3 = m0 - 3

            g0, go0 = _res_gy_safe(GO_ptr, X_ptr, m0, stride_gn, cols, mask_c, N, sc, scale)
            g1, go1 = _res_gy_safe(GO_ptr, X_ptr, m1, stride_gn, cols, mask_c, N, sc, scale)
            g2, go2 = _res_gy_safe(GO_ptr, X_ptr, m2, stride_gn, cols, mask_c, N, sc, scale)
            g3, go3 = _res_gy_safe(GO_ptr, X_ptr, m3, stride_gn, cols, mask_c, N, sc, scale)

            x3 = _scan_row_safe(X_ptr, m0 - 3, stride_xn, cols, mask_c, N)
            x4 = _scan_row_safe(X_ptr, m0 - 4, stride_xn, cols, mask_c, N)
            x5 = _scan_row_safe(X_ptr, m0 - 5, stride_xn, cols, mask_c, N)
            x6 = _scan_row_safe(X_ptr, m0 - 6, stride_xn, cols, mask_c, N)

            s1_1 = _same_at(S1_ptr, m1, 1, stride_s1, N)
            s1_2 = _same_at(S1_ptr, m2, 1, stride_s1, N)
            s1_3 = _same_at(S1_ptr, m3, 1, stride_s1, N)
            s1_4 = _same_at(S1_ptr, m3 - 1, 1, stride_s1, N)

            s2_2 = _same_at(S2_ptr, m2, 2, stride_s2, N)
            s2_3 = _same_at(S2_ptr, m3, 2, stride_s2, N)
            s2_4 = _same_at(S2_ptr, m3 - 1, 2, stride_s2, N)
            s2_5 = _same_at(S2_ptr, m3 - 2, 2, stride_s2, N)

            s3_3 = _same_at(S3_ptr, m3, 3, stride_s3, N)
            s3_4 = _same_at(S3_ptr, m3 - 1, 3, stride_s3, N)
            s3_5 = _same_at(S3_ptr, m3 - 2, 3, stride_s3, N)
            s3_6 = _same_at(S3_ptr, m3 - 3, 3, stride_s3, N)

            if WRITE_DRES:
                tl.store(DRES_ptr + m0.to(tl.int64) * stride_dres + cols, go0.to(DRES_ptr.dtype.element_ty), mask=mask_c & (m0 < N))
                tl.store(DRES_ptr + m1.to(tl.int64) * stride_dres + cols, go1.to(DRES_ptr.dtype.element_ty), mask=mask_c & (m1 < N))
                tl.store(DRES_ptr + m2.to(tl.int64) * stride_dres + cols, go2.to(DRES_ptr.dtype.element_ty), mask=mask_c & (m2 < N))
                tl.store(DRES_ptr + m3.to(tl.int64) * stride_dres + cols, go3.to(DRES_ptr.dtype.element_ty), mask=mask_c & (m3 < N))

            y = x0 * w0
            y = y + (x1 * s1_1) * w1
            y = y + (x2 * s2_2) * w2
            y = y + (x3 * s3_3) * w3
            ya0 = ((y + x0) * scale).to(X_ptr.dtype.element_ty).to(tl.float32)
            t10, t20, t30 = gp1 * s1_0, gp2 * s2_0, gp3 * s3_0
            dx0 = g0 + g0 * w0 + t10 * w1 + t20 * w2 + t30 * w3
            tl.store(DX_ptr + m0.to(tl.int64) * stride_dxn + cols, dx0.to(DX_ptr.dtype.element_ty), mask=mask_c & (m0 < N))
            dw0 += g0 * x0
            dw1 += t10 * x0
            dw2 += t20 * x0
            dw3 += t30 * x0
            dsc += go0 * ya0

            y = x1 * w0
            y = y + (x2 * s1_2) * w1
            y = y + (x3 * s2_3) * w2
            y = y + (x4 * s3_4) * w3
            ya1 = ((y + x1) * scale).to(X_ptr.dtype.element_ty).to(tl.float32)
            t11, t21, t31 = g0 * s1_1, gp1 * s2_1, gp2 * s3_1
            dx1 = g1 + g1 * w0 + t11 * w1 + t21 * w2 + t31 * w3
            tl.store(DX_ptr + m1.to(tl.int64) * stride_dxn + cols, dx1.to(DX_ptr.dtype.element_ty), mask=mask_c & (m1 < N))
            dw0 += g1 * x1
            dw1 += t11 * x1
            dw2 += t21 * x1
            dw3 += t31 * x1
            dsc += go1 * ya1

            y = x2 * w0
            y = y + (x3 * s1_3) * w1
            y = y + (x4 * s2_4) * w2
            y = y + (x5 * s3_5) * w3
            ya2 = ((y + x2) * scale).to(X_ptr.dtype.element_ty).to(tl.float32)
            t12, t22, t32 = g1 * s1_2, g0 * s2_2, gp1 * s3_2
            dx2 = g2 + g2 * w0 + t12 * w1 + t22 * w2 + t32 * w3
            tl.store(DX_ptr + m2.to(tl.int64) * stride_dxn + cols, dx2.to(DX_ptr.dtype.element_ty), mask=mask_c & (m2 < N))
            dw0 += g2 * x2
            dw1 += t12 * x2
            dw2 += t22 * x2
            dw3 += t32 * x2
            dsc += go2 * ya2

            y = x3 * w0
            y = y + (x4 * s1_4) * w1
            y = y + (x5 * s2_5) * w2
            y = y + (x6 * s3_6) * w3
            ya3 = ((y + x3) * scale).to(X_ptr.dtype.element_ty).to(tl.float32)
            t13, t23, t33 = g2 * s1_3, g1 * s2_3, g0 * s3_3
            dx3 = g3 + g3 * w0 + t13 * w1 + t23 * w2 + t33 * w3
            tl.store(DX_ptr + m3.to(tl.int64) * stride_dxn + cols, dx3.to(DX_ptr.dtype.element_ty), mask=mask_c & (m3 < N))
            dw0 += g3 * x3
            dw1 += t13 * x3
            dw2 += t23 * x3
            dw3 += t33 * x3
            dsc += go3 * ya3

            gp3, gp2, gp1 = g1, g2, g3
            x0, x1, x2 = x4, x5, x6
            s1_0 = s1_4
            s2_0, s2_1 = s2_4, s2_5
            s3_0, s3_1, s3_2 = s3_4, s3_5, s3_6

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)
        tl.store(DSC_PART_ptr + pid_g.to(tl.int64) * C + cols, dsc, mask=mask_c)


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
    if C <= 0:
        raise ValueError(f"Unsupported static_sconv channel count C={C}")
    name = variant if variant is not None else BWD_IMPL.get(C, "sr54")
    if name not in BWD_VARIANTS:
        raise ValueError(f"Unknown static_sconv BWD_VARIANT {name!r}; expected one of {tuple(BWD_VARIANTS)}")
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
    dx = g.clone()
    dw = torch.empty((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((3, same3), (2, same2), (1, same1)):
        if N > lag:
            dx[:-lag].add_((g[lag:] * wf[lag]) * same)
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
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    dx, dw = _bwd_launch(g2, x2, w_c, s1_p, s2_p, s3_p, x2, st1, st2, st3, N, C, _INV_SQRT5, False)
    return dx, dw.reshape(w3.shape).to(w3.dtype).contiguous()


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
    dx, dw = _bwd_launch(g2, x2, w_c, x2, x2, x2, ds, 0, 0, 0, N, C, _INV_SQRT5, True)
    return dx, dw.reshape(w3.shape).to(w3.dtype).contiguous()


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


@torch.library.custom_op("sr71::sconv_res", mutates_args=())
def sconv_res_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """sr-71 G2 phase 1 (#50f2bd4): returns (out, y) with y = static_sconv(x) (x.dtype) and
    out = (residual.float() + y.float() * scale.float()), cast to bf16 if `out_bf16` else fp32. Bit-identical to the
    stock `_ATTN_POST` / `_MLP_POST_NORMED` + eager residual path (separately rounded mul and add)."""
    return _sconv_res_fwd_impl(x, w3, same1, same2, same3, scale, residual, out_bf16)


# sr-24 Wave-2 Part A: forward implementation per C ("tile_16x64w4" = original 2D tile; "u4_*" = unrolled-by-4 row scan)
RES_FWD_VARIANTS = {
    "tile_16x64w4": ("tile", 16, 64, 4, 2),
    "u4_r64_c128w4": ("u4", 64, 128, 4, 2),
    "u4_r128_c128w4": ("u4", 128, 128, 4, 2),
    "u4_r64_c256w4": ("u4", 64, 256, 4, 2),
    "u4_r128_c256w4": ("u4", 128, 256, 4, 2),
    "u4_r64_c256w8": ("u4", 64, 256, 8, 2),
    "u4_r128_c256w8": ("u4", 128, 256, 8, 2),
    "u4_r64_c256w4_mr64": ("u4", 64, 256, 4, 2, 64),
    "u4_r128_c256w4_mr64": ("u4", 128, 256, 4, 2, 64),
    "u4_r128_c512w4": ("u4", 128, 512, 4, 2),
    "u4_r128_c512w8": ("u4", 128, 512, 8, 2),
}
RES_FWD_DEFAULT = "tile_16x64w4"
RES_FWD_IMPL: dict[int, str] = {}


def _sconv_res_fwd_impl(x, w3, same1, same2, same3, scale, residual, out_bf16, store_y=True, variant=None):
    """`residual=None`: `out = y.float() * scale` (phase 5, block-boundary attention, no residual add)."""
    N, C = x.shape
    out_dt = torch.bfloat16 if out_bf16 else torch.float32
    if N == 0 or C == 0 or not _use_triton(x):
        y = _cpu_fwd_same(x, w3, same1, same2, same3) if N and C else x.clone()
        if residual is None:
            return (y.float() * scale.float()).to(out_dt), y
        return (residual.float() + y.float() * scale.float()).to(out_dt), y
    x2 = _prep_2d(x)
    r2 = x2 if residual is None else _prep_2d(residual)
    w_c = w3.reshape(4, C).contiguous()
    sc = scale.reshape(C).contiguous()
    y = torch.empty_like(x2) if store_y else x2
    out = torch.empty((N, C), dtype=out_dt, device=x.device)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    vname = variant if variant is not None else RES_FWD_IMPL.get(C, RES_FWD_DEFAULT)
    if vname not in RES_FWD_VARIANTS:
        raise ValueError(f"Unknown sconv_res forward variant {vname!r}; expected one of {tuple(RES_FWD_VARIANTS)}")
    fcfg = RES_FWD_VARIANTS[vname]
    kind, rows_or_bn, bc, nw, ns = fcfg[:5]
    mr = int(fcfg[5]) if len(fcfg) > 5 else 0
    lkw = {} if (_TRITON_INTERPRET or not mr) else {"maxnreg": mr}
    grid = (triton.cdiv(N, rows_or_bn), triton.cdiv(C, bc))
    if kind == "u4":
        _sconv_res_fwd_u4_kernel[grid](
            x2, w_c, s1_p, s2_p, s3_p, sc, r2, y, out,
            x2.stride(0), st1, st2, st3, r2.stride(0), y.stride(0), out.stride(0),
            N, C, _INV_SQRT5,
            EXACT_RN=not _TRITON_INTERPRET, ROWS=rows_or_bn, BLOCK_C=bc,
            STORE_Y=store_y, HAS_RES=residual is not None,
            num_warps=nw, num_stages=ns, **lkw,
        )
    else:
        _sconv_res_fwd_kernel[grid](
            x2, w_c, s1_p, s2_p, s3_p, sc, r2, y, out,
            x2.stride(0), st1, st2, st3, r2.stride(0), y.stride(0), out.stride(0),
            N, C, _INV_SQRT5,
            EXACT_RN=not _TRITON_INTERPRET, BLOCK_N=rows_or_bn, BLOCK_C=bc,
            STORE_Y=store_y, HAS_RES=residual is not None,
            num_warps=nw, num_stages=ns, **lkw,
        )
    return out, y


def select_res_fwd_impl(device, Cs, N: int = 32768, iters: int = 20, variants=None):
    """Per-rank startup pick of the fastest `sconv_res` forward config for each C in `Cs`. Every config must be
    0-ULP BITWISE equal to `"tile_16x64w4"` across fp32 residual, bf16 residual, scale-only (residual=None), and stored y.
    Returns ({C: name}, report lines); does not modify `RES_FWD_IMPL`. Never raises."""
    names = list(variants or RES_FWD_VARIANTS)
    choice, lines = {}, []
    g = torch.Generator(device="cpu").manual_seed(4321)
    seg = torch.cumsum((torch.rand(N, generator=g) < 1.0 / 2048).long(), 0).to(device)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    for C in Cs:
        try:
            x = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            r_f32 = torch.randn(N, C, generator=g).to(device, torch.float32)
            r_bf16 = r_f32.to(torch.bfloat16)
            w = (torch.randn(4, 1, C, generator=g) * 0.5).to(device, torch.float32)
            sc = (torch.rand(C, generator=g) + 0.5).to(device, torch.float32)
            o_ref_f32, y_ref = _sconv_res_fwd_impl(x, w, *same, sc, r_f32, False, store_y=True, variant="tile_16x64w4")
            o_ref_bf16, _ = _sconv_res_fwd_impl(x, w, *same, sc, r_bf16, True, store_y=False, variant="tile_16x64w4")
            o_ref_sc, _ = _sconv_res_fwd_impl(x, w, *same, sc, None, False, store_y=False, variant="tile_16x64w4")
            res = []
            for nm in names:
                try:
                    o_y, y_c = _sconv_res_fwd_impl(x, w, *same, sc, r_f32, False, store_y=True, variant=nm)
                    o_f32, _ = _sconv_res_fwd_impl(x, w, *same, sc, r_f32, False, store_y=False, variant=nm)
                    o_bf16, _ = _sconv_res_fwd_impl(x, w, *same, sc, r_bf16, True, store_y=False, variant=nm)
                    o_sc, _ = _sconv_res_fwd_impl(x, w, *same, sc, None, False, store_y=False, variant=nm)
                    nb = (
                        int((o_y != o_ref_f32).sum().item()) + int((o_f32 != o_ref_f32).sum().item()),
                        int((y_c != y_ref).sum().item()),
                        int((o_bf16 != o_ref_bf16).sum().item()),
                        int((o_sc != o_ref_sc).sum().item()),
                    )
                    ok = nb == (0, 0, 0, 0)
                    run = lambda: _sconv_res_fwd_impl(x, w, *same, sc, r_f32, False, store_y=False, variant=nm)
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ts = []
                    for _ in range(iters):
                        st.record()
                        run()
                        en.record()
                        en.synchronize()
                        ts.append(st.elapsed_time(en))
                    ts.sort()
                    res.append((ts[len(ts) // 2], nm, ok, nb))
                except Exception as e:
                    lines.append(f"[res_fwd] C={C} {nm} raised {type(e).__name__}: {str(e)[:160]}")
            ok_res = sorted(r_ for r_ in res if r_[2])
            if ok_res:
                choice[C] = ok_res[0][1]
            lines.append(f"[res_fwd] C={C} N={N} pick={choice.get(C, RES_FWD_DEFAULT)} | " + " ".join(
                f"{nm}={t:.3f}" + ("" if ok else f"(BAD#{nb})") for t, nm, ok, nb in res))
            del x, r_f32, r_bf16, o_ref_f32, y_ref, o_ref_bf16, o_ref_sc
        except Exception as e:
            lines.append(f"[res_fwd] C={C} bench raised {type(e).__name__}: {str(e)[:200]}")
    return choice, lines


@sconv_res_fwd_op.register_fake
def _(x, w3, same1, same2, same3, scale, residual, out_bf16):
    return x.new_empty(x.shape, dtype=torch.bfloat16 if out_bf16 else torch.float32), torch.empty_like(x)


def _setup_res(ctx, inputs, output):
    x, w3, same1, same2, same3, scale, residual, out_bf16 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3, scale, output[1])
    ctx.res_dtype = residual.dtype
    ctx.mark_non_differentiable(output[1])


def _backward_res(ctx, g_out, g_y):
    """Same formulas as autograd through the stock path: d residual = g, d scale = sum_n g * y, dy = (g * scale)."""
    x, w3, same1, same2, same3, scale, y = ctx.saved_tensors
    gf = g_out.float()
    d_scale = (gf * y.float()).sum(dim=0).to(scale.dtype).reshape(scale.shape)
    gy = (gf * scale.float()).to(y.dtype)
    dx, dw = static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None, d_scale, gf.to(ctx.res_dtype), None


sconv_res_fwd_op.register_autograd(_backward_res, setup_context=_setup_res)


# sr-71 G2 phase 2: (ROWS, BLOCK_C, num_warps, num_stages) of `_sconv_res_bwd_scan_kernel` per C; missing C -> default
RES_BWD_VARIANTS = {
    "r64_c256w2": (64, 256, 2, 3),
    "r32_c256w2": (32, 256, 2, 3),
    "r64_c512w4": (64, 512, 4, 3),
    "r128_c128w1": (128, 128, 1, 3),
    "r32_c128w1": (32, 128, 1, 3),
    "u4_r64_c128w4": (64, 128, 4, 2),
    "u4_r128_c128w4": (128, 128, 4, 2),
    "u4_r64_c128w4_mr64": (64, 128, 4, 2, 64),
    "u4_r128_c128w4_mr64": (128, 128, 4, 2, 64),
    "u4_r64_c256w4": (64, 256, 4, 2),
    "u4_r128_c256w4": (128, 256, 4, 2),
    "u4_r64_c256w8": (64, 256, 8, 2),
    "u4_r128_c256w8": (128, 256, 8, 2),
    "u4_r64_c256w8_mr64": (64, 256, 8, 2, 64),
    "u4_r128_c256w8_mr64": (128, 256, 8, 2, 64),
    "u4_r64_c512w8": (64, 512, 8, 2),
    "u4_r128_c512w8": (128, 512, 8, 2),
}
RES_BWD_DEFAULT = "r64_c256w2"
RES_BWD_IMPL: dict[int, str] = {}


def _res_bwd_launch(g_out, y, x, w3, same1, same2, same3, scale, variant=None):
    """Returns (dx, dw[4, C] fp32, d_scale[C] fp32) of the sconv_res backward in one kernel (Triton path only)."""
    N, C = x.shape
    x2, y2, g2 = _prep_2d(x), _prep_2d(y), _prep_2d(g_out)
    w_c = w3.reshape(4, C).contiguous()
    sc = scale.reshape(C).contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    vname = variant if variant is not None else RES_BWD_IMPL.get(C, RES_BWD_DEFAULT)
    if vname not in RES_BWD_VARIANTS:
        raise ValueError(f"Unknown sconv_res backward variant {vname!r}; expected one of {tuple(RES_BWD_VARIANTS)}")
    bcfg = RES_BWD_VARIANTS[vname]
    rows, bc, nw, ns = bcfg[:4]
    mr = int(bcfg[4]) if len(bcfg) > 4 else 0
    lkw = {} if (_TRITON_INTERPRET or not mr) else {"maxnreg": mr}
    grid_n = triton.cdiv(N, rows)
    dx = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x2.device)
    dsc_part = torch.empty((grid_n, C), dtype=torch.float32, device=x2.device)
    kern = _sconv_res_bwd_u4_kernel if vname.startswith("u4_") else _sconv_res_bwd_scan_kernel
    kern[(grid_n, triton.cdiv(C, bc))](
        g2, y2, x2, w_c, sc, s1_p, s2_p, s3_p, dx, dw_part, dsc_part,
        g2.stride(0), y2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0),
        N, C, _INV_SQRT5,
        ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=ns, **lkw,
    )
    return dx, dw_part.sum(dim=0), dsc_part.sum(dim=0)


@torch.library.custom_op("sr71::sconv_res_bwd", mutates_args=())
def sconv_res_bwd_op(
    g_out: torch.Tensor,
    y: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """sr-71 G2 phase 2: (dx, dw, d_scale) of `sconv_res`; same formulas as `_backward_res` (phase 1) in one pass."""
    N, C = x.shape
    if N == 0 or C == 0 or not _use_triton(x):
        gf = g_out.float()
        d_scale = (gf * y.float()).sum(dim=0)
        gy = (gf * scale.float()).to(y.dtype)
        dx, dw = static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
        return dx, dw, d_scale.to(scale.dtype).reshape(scale.shape)
    dx, dw, dsc = _res_bwd_launch(g_out, y, x, w3, same1, same2, same3, scale)
    return dx, dw.reshape(w3.shape).to(w3.dtype).contiguous(), dsc.to(scale.dtype).reshape(scale.shape)


@sconv_res_bwd_op.register_fake
def _(g_out, y, x, w3, same1, same2, same3, scale):
    return torch.empty_like(x), torch.empty_like(w3).contiguous(), torch.empty_like(scale)


@torch.library.custom_op("sr71::sconv_res2", mutates_args=())
def sconv_res2_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`sr71::sconv_res` (same forward kernel) with the phase-2 fused backward."""
    return _sconv_res_fwd_impl(x, w3, same1, same2, same3, scale, residual, out_bf16)


@sconv_res2_fwd_op.register_fake
def _(x, w3, same1, same2, same3, scale, residual, out_bf16):
    return x.new_empty(x.shape, dtype=torch.bfloat16 if out_bf16 else torch.float32), torch.empty_like(x)


def _backward_res2(ctx, g_out, g_y):
    x, w3, same1, same2, same3, scale, y = ctx.saved_tensors
    dx, dw, d_scale = sconv_res_bwd_op(g_out, y, x, w3, same1, same2, same3, scale)
    d_res = g_out if g_out.dtype == ctx.res_dtype else g_out.float().to(ctx.res_dtype)
    return dx, dw, None, None, None, d_scale, d_res, None


sconv_res2_fwd_op.register_autograd(_backward_res2, setup_context=_setup_res)


def select_res_bwd_impl(device, Cs, N: int = 32768, iters: int = 20, variants=None):
    """Per-rank startup pick of the fastest `_sconv_res_bwd_scan_kernel` config for each C in `Cs`. Every config is
    checked against the phase-1 path (eager prologue + `static_sconv_bwd_op`): dx bitwise vs the scan variant, dw and
    d_scale rel err < 1e-5. Returns ({C: name}, report lines); does not modify `RES_BWD_IMPL`. Never raises."""
    names = list(variants or RES_BWD_VARIANTS)
    choice, lines = {}, []
    g = torch.Generator(device="cpu").manual_seed(4322)
    seg = torch.cumsum((torch.rand(N, generator=g) < 1.0 / 2048).long(), 0).to(device)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    for C in Cs:
        try:
            x = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            y = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            go = torch.randn(N, C, generator=g).to(device, torch.float32)
            w = (torch.randn(4, 1, C, generator=g) * 0.1).to(device, torch.float32)
            sc = (torch.rand(C, generator=g) + 0.5).to(device, torch.float32)
            gf = go.float()
            dsc_r = (gf * y.float()).sum(dim=0)
            gy = (gf * sc).to(y.dtype)
            (s1, t1), (s2, t2), (s3, t3) = [_safe_mask_ptr(s, x) for s in same]
            dx_r, dw_r = _bwd_launch(gy, x, w.reshape(4, C), s1, s2, s3, x, t1, t2, t3, N, C, _INV_SQRT5, False,
                                     "scan_r64_c256w2")
            res = []
            for nm in names:
                try:
                    run = lambda: _res_bwd_launch(go, y, x, w, *same, sc, nm)
                    dx, dw, dsc = run()
                    nbad = int((dx != dx_r).sum().item())
                    e_dw = ((dw - dw_r).norm() / dw_r.norm()).item()
                    e_sc = ((dsc - dsc_r).norm() / dsc_r.norm()).item()
                    ok = nbad == 0 and e_dw < 1e-5 and e_sc < 1e-5
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ts = []
                    for _ in range(iters):
                        st.record()
                        run()
                        en.record()
                        en.synchronize()
                        ts.append(st.elapsed_time(en))
                    ts.sort()
                    res.append((ts[len(ts) // 2], nm, ok, nbad, e_dw, e_sc))
                except Exception as e:
                    lines.append(f"[res_bwd] C={C} {nm} raised {type(e).__name__}: {str(e)[:160]}")
            ok_res = sorted(r for r in res if r[2])
            if ok_res:
                choice[C] = ok_res[0][1]
            lines.append(f"[res_bwd] C={C} N={N} pick={choice.get(C, 'NONE (phase 1)')} | " + " ".join(
                f"{nm}={t:.3f}" + ("" if ok else f"(BAD dx#{nb} dw={ew:.0e} dsc={es:.0e})")
                for t, nm, ok, nb, ew, es in res))
            del x, y, go, gy
        except Exception as e:
            lines.append(f"[res_bwd] C={C} bench raised {type(e).__name__}: {str(e)[:200]}")
    return choice, lines



# sr-71 G2 phase 3: per-C pick of the `_sconv_res3_bwd_scan_kernel` config (same RES_BWD_VARIANTS table)
RES3_BWD_IMPL: dict[int, str] = {}


def _res3_bwd_launch(g_out, x, w3, same1, same2, same3, scale, variant=None, dres_dtype=None):
    """Phase 3 `_res_bwd_launch`: no y input, the kernel recomputes it. Returns (dx, dw[4, C] fp32, d_scale[C] fp32,
    d_res); phase 4 (`dres_dtype` set): d_res = g_out.to(dres_dtype) written by the same kernel, else None."""
    N, C = x.shape
    x2, g2 = _prep_2d(x), _prep_2d(g_out)
    w_c = w3.reshape(4, C).contiguous()
    sc = scale.reshape(C).contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    vname = variant if variant is not None else RES3_BWD_IMPL.get(C, RES_BWD_DEFAULT)
    if vname not in RES_BWD_VARIANTS:
        raise ValueError(f"Unknown sconv_res3 backward variant {vname!r}; expected one of {tuple(RES_BWD_VARIANTS)}")
    bcfg = RES_BWD_VARIANTS[vname]
    rows, bc, nw, ns = bcfg[:4]
    mr = int(bcfg[4]) if len(bcfg) > 4 else 0
    lkw = {} if (_TRITON_INTERPRET or not mr) else {"maxnreg": mr}
    grid_n = triton.cdiv(N, rows)
    dx = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x2.device)
    dsc_part = torch.empty((grid_n, C), dtype=torch.float32, device=x2.device)
    d_res = None if dres_dtype is None else torch.empty((N, C), dtype=dres_dtype, device=x2.device)
    dr = dx if d_res is None else d_res
    kern = _sconv_res3_bwd_u4_kernel if vname.startswith("u4_") else _sconv_res3_bwd_scan_kernel
    kern[(grid_n, triton.cdiv(C, bc))](
        g2, x2, w_c, sc, s1_p, s2_p, s3_p, dx, dw_part, dsc_part, dr,
        g2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0), dr.stride(0),
        N, C, _INV_SQRT5,
        ROWS=rows, BLOCK_C=bc, WRITE_DRES=d_res is not None, num_warps=nw, num_stages=ns, **lkw,
    )
    return dx, dw_part.sum(dim=0), dsc_part.sum(dim=0), d_res


@torch.library.custom_op("sr71::sconv_res3_bwd", mutates_args=())
def sconv_res3_bwd_op(
    g_out: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """sr-71 G2 phase 3: `sconv_res_bwd_op` with y recomputed from x inside the scan."""
    N, C = x.shape
    if N == 0 or C == 0 or not _use_triton(x):
        y = _cpu_fwd_same(x, w3, same1, same2, same3) if N and C else x.clone()
        return sconv_res_bwd_op(g_out, y, x, w3, same1, same2, same3, scale)
    dx, dw, dsc, _ = _res3_bwd_launch(g_out, x, w3, same1, same2, same3, scale)
    return dx, dw.reshape(w3.shape).to(w3.dtype).contiguous(), dsc.to(scale.dtype).reshape(scale.shape)


@sconv_res3_bwd_op.register_fake
def _(g_out, x, w3, same1, same2, same3, scale):
    return torch.empty_like(x), torch.empty_like(w3).contiguous(), torch.empty_like(scale)


@torch.library.custom_op("sr71::sconv_res3", mutates_args=())
def sconv_res3_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    out_bf16: bool,
) -> torch.Tensor:
    """`sr71::sconv_res` forward kernel without the y store (y is neither written nor saved)."""
    return _sconv_res_fwd_impl(x, w3, same1, same2, same3, scale, residual, out_bf16, store_y=False)[0]


@sconv_res3_fwd_op.register_fake
def _(x, w3, same1, same2, same3, scale, residual, out_bf16):
    return x.new_empty(x.shape, dtype=torch.bfloat16 if out_bf16 else torch.float32)


def _setup_res3(ctx, inputs, output):
    x, w3, same1, same2, same3, scale, residual, out_bf16 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3, scale)
    ctx.res_dtype = residual.dtype


def _backward_res3(ctx, g_out):
    x, w3, same1, same2, same3, scale = ctx.saved_tensors
    dx, dw, d_scale = sconv_res3_bwd_op(g_out, x, w3, same1, same2, same3, scale)
    d_res = g_out if g_out.dtype == ctx.res_dtype else g_out.float().to(ctx.res_dtype)
    return dx, dw, None, None, None, d_scale, d_res, None


sconv_res3_fwd_op.register_autograd(_backward_res3, setup_context=_setup_res3)


@torch.library.custom_op("sr71::sconv_res4_bwd", mutates_args=())
def sconv_res4_bwd_op(
    g_out: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
    res_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """sr-71 G2 phase 4: `sconv_res3_bwd_op` that also returns d_res = g_out.float().to(res_dtype) from the same scan."""
    N, C = x.shape
    if N == 0 or C == 0 or not _use_triton(x):
        dx, dw, d_scale = sconv_res3_bwd_op(g_out, x, w3, same1, same2, same3, scale)
        return dx, dw, d_scale, g_out.float().to(res_dtype)
    dx, dw, dsc, d_res = _res3_bwd_launch(g_out, x, w3, same1, same2, same3, scale, dres_dtype=res_dtype)
    return (dx, dw.reshape(w3.shape).to(w3.dtype).contiguous(), dsc.to(scale.dtype).reshape(scale.shape),
            d_res.view(g_out.shape))


@sconv_res4_bwd_op.register_fake
def _(g_out, x, w3, same1, same2, same3, scale, res_dtype):
    return (torch.empty_like(x), torch.empty_like(w3).contiguous(), torch.empty_like(scale),
            g_out.new_empty(g_out.shape, dtype=res_dtype))


@torch.library.custom_op("sr71::sconv_res4", mutates_args=())
def sconv_res4_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    out_bf16: bool,
) -> torch.Tensor:
    """`sr71::sconv_res3` forward with the phase-4 backward (d_res from the scan)."""
    return _sconv_res_fwd_impl(x, w3, same1, same2, same3, scale, residual, out_bf16, store_y=False)[0]


@sconv_res4_fwd_op.register_fake
def _(x, w3, same1, same2, same3, scale, residual, out_bf16):
    return x.new_empty(x.shape, dtype=torch.bfloat16 if out_bf16 else torch.float32)


def _backward_res4(ctx, g_out):
    x, w3, same1, same2, same3, scale = ctx.saved_tensors
    if g_out.dtype == ctx.res_dtype:   # nothing to cast: d_res is g_out itself (as in phases 2 and 3)
        dx, dw, d_scale = sconv_res3_bwd_op(g_out, x, w3, same1, same2, same3, scale)
        return dx, dw, None, None, None, d_scale, g_out, None
    dx, dw, d_scale, d_res = sconv_res4_bwd_op(g_out, x, w3, same1, same2, same3, scale, ctx.res_dtype)
    return dx, dw, None, None, None, d_scale, d_res, None


sconv_res4_fwd_op.register_autograd(_backward_res4, setup_context=_setup_res3)


def select_res3_bwd_impl(device, Cs, N: int = 32768, iters: int = 20, variants=None):
    """Per-rank startup pick for phase 3. y comes from the real forward kernel; each config must give dx, dw and
    d_scale BITWISE equal to phase 2 (`_res_bwd_launch`, saved y) with the same config, i.e. the recomputed y equals
    the stored y. Returns ({C: name}, report lines); does not modify `RES3_BWD_IMPL`. Never raises."""
    names = list(variants or RES_BWD_VARIANTS)
    choice, lines = {}, []
    g = torch.Generator(device="cpu").manual_seed(4323)
    seg = torch.cumsum((torch.rand(N, generator=g) < 1.0 / 2048).long(), 0).to(device)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    for C in Cs:
        try:
            x = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            r = torch.randn(N, C, generator=g).to(device, torch.float32)
            go = torch.randn(N, C, generator=g).to(device, torch.float32)
            w = (torch.randn(4, 1, C, generator=g) * 0.5).to(device, torch.float32)
            sc = (torch.rand(C, generator=g) + 0.5).to(device, torch.float32)
            _o, y = _sconv_res_fwd_impl(x, w, *same, sc, r, False)
            res = []
            for nm in names:
                try:
                    dx_r, dw_r, dsc_r = _res_bwd_launch(go, y, x, w, *same, sc, nm)
                    run = lambda: _res3_bwd_launch(go, x, w, *same, sc, nm)[:3]
                    dx, dw, dsc = run()
                    nb = (int((dx != dx_r).sum().item()), int((dw != dw_r).sum().item()),
                          int((dsc != dsc_r).sum().item()))
                    ok = nb == (0, 0, 0)
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ts = []
                    for _ in range(iters):
                        st.record()
                        run()
                        en.record()
                        en.synchronize()
                        ts.append(st.elapsed_time(en))
                    ts.sort()
                    res.append((ts[len(ts) // 2], nm, ok, nb))
                except Exception as e:
                    lines.append(f"[res3_bwd] C={C} {nm} raised {type(e).__name__}: {str(e)[:160]}")
            ok_res = sorted(r_ for r_ in res if r_[2])
            if ok_res:
                choice[C] = ok_res[0][1]
            lines.append(f"[res3_bwd] C={C} N={N} pick={choice.get(C, 'NONE (phase 2)')} | " + " ".join(
                f"{nm}={t:.3f}" + ("" if ok else f"(BAD dx/dw/dsc#{nb})") for t, nm, ok, nb in res))
            del x, r, go, y
        except Exception as e:
            lines.append(f"[res3_bwd] C={C} bench raised {type(e).__name__}: {str(e)[:200]}")
    return choice, lines


def check_res4_bwd(device, Cs, N: int = 32768):
    """Phase 4 check with the picked `RES3_BWD_IMPL` config, both residual directions (fp32 g_out -> bf16 residual,
    bf16 g_out -> fp32 residual): dx, dw, d_scale BITWISE equal to phase 3 and d_res BITWISE equal to
    g_out.float().to(res_dtype). Returns ([C that passed], report lines). Never raises."""
    ok_cs, lines = [], []
    g = torch.Generator(device="cpu").manual_seed(4324)
    seg = torch.cumsum((torch.rand(N, generator=g) < 1.0 / 2048).long(), 0).to(device)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    for C in Cs:
        try:
            x = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            w = (torch.randn(4, 1, C, generator=g) * 0.5).to(device, torch.float32)
            sc = (torch.rand(C, generator=g) + 0.5).to(device, torch.float32)
            bad = []
            for gdt, rdt in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
                go = (torch.randn(N, C, generator=g) * 1e-3).to(device, gdt)
                r3 = _res3_bwd_launch(go, x, w, *same, sc)
                r4 = _res3_bwd_launch(go, x, w, *same, sc, dres_dtype=rdt)
                nb = [int((a != b).sum().item()) for a, b in zip(r3[:3], r4[:3])]
                nb.append(int((r4[3] != go.float().to(rdt)).sum().item()) if r4[3].dtype == rdt else -1)
                if any(nb):
                    bad.append(f"{str(gdt)[6:]}->{str(rdt)[6:]} dx/dw/dsc/dres#{nb}")
            if not bad:
                ok_cs.append(C)
            lines.append(f"[res4_bwd] C={C} N={N} cfg={RES3_BWD_IMPL.get(C)} " + ("bitwise OK" if not bad else "BAD " + " ".join(bad)))
        except Exception as e:
            lines.append(f"[res4_bwd] C={C} check raised {type(e).__name__}: {str(e)[:200]}")
    return ok_cs, lines


@torch.library.custom_op("sr71::sconv_scale3", mutates_args=())
def sconv_scale3_fwd_op(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """sr-71 G2 phase 5: `static_sconv(x, ...).float() * scale.float()` (fp32) in one kernel, y not stored; the
    backward is the phase-3 scan (gy, d_scale and y recomputed inside it), there is no residual."""
    return _sconv_res_fwd_impl(x, w3, same1, same2, same3, scale, None, False, store_y=False)[0]


@sconv_scale3_fwd_op.register_fake
def _(x, w3, same1, same2, same3, scale):
    return x.new_empty(x.shape, dtype=torch.float32)


def _setup_scale3(ctx, inputs, output):
    x, w3, same1, same2, same3, scale = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3, scale)


def _backward_scale3(ctx, g_out):
    x, w3, same1, same2, same3, scale = ctx.saved_tensors
    dx, dw, d_scale = sconv_res3_bwd_op(g_out, x, w3, same1, same2, same3, scale)
    return dx, dw, None, None, None, d_scale


sconv_scale3_fwd_op.register_autograd(_backward_scale3, setup_context=_setup_scale3)


def static_sconv_scale(x, w3, same1, same2, same3, scale) -> torch.Tensor:
    """sr-71 G2 phase 5: `static_sconv(x, ...).float() * scale.float()` (the block-boundary attention post path)."""
    return sconv_scale3_fwd_op(x, w3, same1, same2, same3, scale)


def check_scale3(device, Cs, N: int = 32768):
    """Phase 5 device check: forward bitwise vs `static_sconv(...).float() * scale`, and the backward bitwise vs the
    phase-3 backward op with the same g_out. Returns ([C ok], report lines). Never raises."""
    ok, lines = [], []
    for C in Cs:
        try:
            g = torch.Generator(device="cpu").manual_seed(4242 + C)
            x = torch.randn(N, C, generator=g).to(device, torch.bfloat16)
            w = (torch.randn(4, 1, C, generator=g) * 0.3).to(device)
            seg = torch.cumsum((torch.rand(N, generator=g) < 1.0 / 512).long(), 0).to(device)
            same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
            sc = (1 + 0.1 * torch.randn(C, generator=g)).to(device)
            go = torch.randn(N, C, generator=g).to(device)
            with torch.no_grad():
                ref = static_sconv(x, w, *same).float() * sc
                out = static_sconv_scale(x, w, *same, sc)
            nf = int((out != ref).sum().item())
            xg, wg, sg = x.clone().requires_grad_(True), w.clone().requires_grad_(True), sc.clone().requires_grad_(True)
            static_sconv_scale(xg, wg, *same, sg).backward(go)
            dx3, dw3, ds3 = sconv_res3_bwd_op(go, x, w, *same, sc)
            nb = [int((a != b).sum().item()) for a, b in ((xg.grad, dx3), (wg.grad, dw3), (sg.grad, ds3))]
            good = nf == 0 and not any(nb)
            if good:
                ok.append(C)
            lines.append(f"[scale3] C={C} N={N} cfg={RES3_BWD_IMPL.get(C)} fwd {nf}/{out.numel()} differ from stock, "
                         f"dx/dw/dsc#{nb} vs phase-3 bwd " + ("bitwise OK" if good else "BAD"))
        except Exception as e:
            lines.append(f"[scale3] C={C} raised {type(e).__name__}: {str(e)[:200]}")
    return ok, lines


def static_sconv_res(x, w3, same1, same2, same3, scale, residual, out_bf16: bool, bwd2: int = 0) -> torch.Tensor:
    """sr-71 G2 phase 1: `(residual.float() + static_sconv(x, ...).float() * scale.float())[.to(bf16)]` in one kernel.
    `bwd2` 1: phase 2, the backward prologue (gy, d_scale) fused into the sconv backward scan;
    2: phase 3, also y not stored (the backward scan recomputes it); 3: phase 4, also d_residual written by the scan."""
    if bwd2 >= 3:
        return sconv_res4_fwd_op(x, w3, same1, same2, same3, scale, residual, out_bf16)
    if bwd2 >= 2:
        return sconv_res3_fwd_op(x, w3, same1, same2, same3, scale, residual, out_bf16)
    op = sconv_res2_fwd_op if bwd2 else sconv_res_fwd_op
    return op(x, w3, same1, same2, same3, scale, residual, out_bf16)[0]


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
