"""Fused Packed-W_gu + SM90 SoftcappedSwiGLU + Post-MLP SConv-Residual for Inkling 2 Mini (Group D, sr-53, #437ac5c).

Eliminates the remaining MLP GEMM and HBM bottlenecks in 1-pass and 3-pass Inkling 2 Mini (`model.py::_mlp_and_sconv`
and `Block.forward` lines 938-943):
  1. Fused SM90 Triton `RMSNorm` (`m_in` FP32/BF16 -> `h` BF16 + `rstd` FP32) with deterministic stripe-reduced `d_ln_w`.
  2. Packed `[wg; wu]` single TensorCore GEMM (`gu = h @ [wg; wu]^T`), cutting MLP GEMMs from 6 -> 4 per layer visit
     (1 fwd + 2 bwd GEMMs for gate+up instead of 2 fwd + 4 bwd).
  3. Zero-spill SM90 Triton `SoftcappedSwiGLU` (`gate_cap*tanh(g/gate_cap) * sigmoid(g) * up_cap*tanh(u/up_cap)`),
     with a packed `[dg, du]` backward buffer.
  4. Fused SM90 Triton 4-tap causal `post_mlp_sconv + residual` (`doc_start`/`doc_end` indexed, zero `same1..3` loads,
     exact `.to(out.dtype)` sconv rounding before FP32 residual addition + final cast, deterministic stripe-reduced `dw`).

Drop-in usage:
    import model as M, inkling_mlp_fused
    inkling_mlp_fused.patch(M)   # patches M.build_doc_meta, M._MLP_POST, and Block MLP epilogue
"""
from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_INV_SQRT5 = 1.0 / math.sqrt(5.0)
RMS_BWD_STRIPES = 128
SCONV_CFG = (16, 64, 4, 2)   # (BLOCK_N, BLOCK_C, num_warps, num_stages)
SCONV_BWD_STRIPES = 128
SWIGLU_CFG = (128, 4, 2)     # (BLOCK_I, num_warps, num_stages)


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


if _HAS_TRITON:
    @triton.jit
    def _fast_exact_tanh(x):
        """High-accuracy float32 tanh (<1e-6 rel error everywhere, 0 overflow, works on SM90 & TRITON_INTERPRET=1)."""
        ax = tl.abs(x)
        x2 = x * x
        poly = x * (1.0 - x2 * (0.3333333333333333 - 0.13333333333333333 * x2))
        sig = 2.0 * tl.sigmoid(2.0 * x) - 1.0
        return tl.where(ax < 0.0625, poly, sig)

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, RSTD_ptr,
        stride_xn, stride_yn,
        N, D, eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        cols = tl.arange(0, BLOCK_D)
        m = cols < D
        xf = tl.load(X_ptr + row.to(tl.int64) * stride_xn + cols, mask=m, other=0.0).to(tl.float32)
        wf = tl.load(W_ptr + cols, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        tl.store(RSTD_ptr + row, rstd)
        yf = xf * rstd * wf
        tl.store(Y_ptr + row.to(tl.int64) * stride_yn + cols, yf.to(Y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _rms_norm_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, RSTD_ptr, DX_ptr, DW_PART_ptr,
        stride_dyn, stride_xn, stride_dxn, stride_dws,
        N, D, inv_d,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_stripes = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_D)
        m = cols < D
        wf = tl.load(W_ptr + cols, mask=m, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        row = pid
        while row < N:
            dy = tl.load(DY_ptr + row.to(tl.int64) * stride_dyn + cols, mask=m, other=0.0).to(tl.float32)
            xf = tl.load(X_ptr + row.to(tl.int64) * stride_xn + cols, mask=m, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row).to(tl.float32)
            x_hat = xf * rstd
            dw_acc += dy * x_hat
            u = dy * wf
            c1 = tl.sum(u * x_hat, axis=0) * inv_d
            dx = rstd * (u - c1 * x_hat)
            tl.store(DX_ptr + row.to(tl.int64) * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=m)
            row += n_stripes
        tl.store(DW_PART_ptr + pid.to(tl.int64) * stride_dws + cols, dw_acc, mask=m)

    @triton.jit
    def _softcap_swiglu_fwd_kernel(
        GU_ptr, ACT_ptr,
        stride_gun, stride_actn,
        N, I,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_i = tl.program_id(1)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        m = (row < N) & (cols < I)
        base_gu = row.to(tl.int64) * stride_gun
        g = tl.load(GU_ptr + base_gu + cols, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + base_gu + I + cols, mask=m, other=0.0).to(tl.float32)
        tg = _fast_exact_tanh(g * inv_gate_cap)
        sg = tl.sigmoid(g)
        tu = _fast_exact_tanh(u * inv_up_cap)
        act = (gate_cap * tg) * sg * (up_cap * tu)
        tl.store(ACT_ptr + row.to(tl.int64) * stride_actn + cols, act.to(ACT_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _softcap_swiglu_bwd_kernel(
        DACT_ptr, GU_ptr, DGU_ptr,
        stride_dan, stride_gun,
        N, I,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_i = tl.program_id(1)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        m = (row < N) & (cols < I)
        base_gu = row.to(tl.int64) * stride_gun
        da = tl.load(DACT_ptr + row.to(tl.int64) * stride_dan + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.load(GU_ptr + base_gu + cols, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + base_gu + I + cols, mask=m, other=0.0).to(tl.float32)
        tg = _fast_exact_tanh(g * inv_gate_cap)
        sg = tl.sigmoid(g)
        tu = _fast_exact_tanh(u * inv_up_cap)
        sc_g = gate_cap * tg
        sc_u = up_cap * tu
        d_scg_sg = sg * ((1.0 - tg * tg) + sc_g * (1.0 - sg))
        dg = da * d_scg_sg * sc_u
        du = da * sc_g * sg * (1.0 - tu * tu)
        tl.store(DGU_ptr + base_gu + cols, dg.to(GU_ptr.dtype.element_ty), mask=m)
        tl.store(DGU_ptr + base_gu + I + cols, du.to(GU_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _sconv4_res_fwd_kernel(
        X_ptr, W_ptr, DS_ptr, S1_ptr, S2_ptr, S3_ptr, RES_ptr, OUT_ptr,
        stride_xn, stride_s1, stride_s2, stride_s3, stride_rn, stride_on,
        N, C, inv_sqrt5,
        USE_DOC_START: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mn = rows < N
        mc = cols < C
        mc2 = mn[:, None] & mc[None, :]

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mc, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mc, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mc, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mc, other=0.0).to(tl.float32)

        xf0 = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
        y = xf0 * w0[None, :]

        if USE_DOC_START:
            ds = tl.load(DS_ptr + rows, mask=mn, other=N).to(tl.int32)
            v1 = mn & ((rows - 1) >= ds) & (rows >= 1)
            v2 = mn & ((rows - 2) >= ds) & (rows >= 2)
            v3 = mn & ((rows - 3) >= ds) & (rows >= 3)
            r1 = tl.maximum(rows - 1, 0).to(tl.int64)
            r2 = tl.maximum(rows - 2, 0).to(tl.int64)
            r3 = tl.maximum(rows - 3, 0).to(tl.int64)
            x1 = tl.load(X_ptr + r1[:, None] * stride_xn + cols[None, :], mask=v1[:, None] & mc[None, :], other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + r2[:, None] * stride_xn + cols[None, :], mask=v2[:, None] & mc[None, :], other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + r3[:, None] * stride_xn + cols[None, :], mask=v3[:, None] & mc[None, :], other=0.0).to(tl.float32)
            y = y + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
        else:
            r1 = tl.maximum(rows - 1, 0).to(tl.int64)
            r2 = tl.maximum(rows - 2, 0).to(tl.int64)
            r3 = tl.maximum(rows - 3, 0).to(tl.int64)
            m1 = mn & (rows >= 1)
            m2 = mn & (rows >= 2)
            m3 = mn & (rows >= 3)
            s1 = tl.load(S1_ptr + r1 * stride_s1, mask=m1, other=0.0).to(tl.float32)
            s2 = tl.load(S2_ptr + r2 * stride_s2, mask=m2, other=0.0).to(tl.float32)
            s3 = tl.load(S3_ptr + r3 * stride_s3, mask=m3, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + r1[:, None] * stride_xn + cols[None, :], mask=m1[:, None] & mc[None, :], other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + r2[:, None] * stride_xn + cols[None, :], mask=m2[:, None] & mc[None, :], other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + r3[:, None] * stride_xn + cols[None, :], mask=m3[:, None] & mc[None, :], other=0.0).to(tl.float32)
            y = y + (x1 * s1[:, None]) * w1[None, :] + (x2 * s2[:, None]) * w2[None, :] + (x3 * s3[:, None]) * w3[None, :]

        # Match model.py::static_sconv exact rounding to X.dtype before FP32 residual addition
        sc = ((y + xf0) * inv_sqrt5).to(X_ptr.dtype.element_ty).to(tl.float32)
        if HAS_RESIDUAL:
            res = tl.load(RES_ptr + rows[:, None].to(tl.int64) * stride_rn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
            out_v = (res + sc).to(OUT_ptr.dtype.element_ty)
        else:
            out_v = sc.to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out_v, mask=mc2)

    @triton.jit
    def _sconv4_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, DS_ptr, DE_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr,
        stride_dyn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn, stride_dws,
        N, C, inv_sqrt5,
        USE_DOC_START: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_c = tl.program_id(1)
        n_stripes = tl.num_programs(0)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mc, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mc, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mc, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mc, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        n_blocks = tl.cdiv(N, BLOCK_N)
        blk = pid_s
        while blk < n_blocks:
            rows = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            mn = rows < N
            mc2 = mn[:, None] & mc[None, :]

            # static_sconv rounds output to X.dtype, so upstream grad passes through .to(X.dtype)
            dy0_raw = tl.load(DY_ptr + rows[:, None].to(tl.int64) * stride_dyn + cols[None, :], mask=mc2, other=0.0)
            dy0 = dy0_raw.to(X_ptr.dtype.element_ty).to(tl.float32) * inv_sqrt5
            xf0 = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
            dw0 += tl.sum(dy0 * xf0, axis=0)
            dx = dy0 * (1.0 + w0[None, :])

            if USE_DOC_START:
                ds = tl.load(DS_ptr + rows, mask=mn, other=N).to(tl.int32)
                de = tl.load(DE_ptr + rows, mask=mn, other=0).to(tl.int32)

                # dw1..dw3 from backward lags (rows - k)
                v_b1 = mn & ((rows - 1) >= ds) & (rows >= 1)
                v_b2 = mn & ((rows - 2) >= ds) & (rows >= 2)
                v_b3 = mn & ((rows - 3) >= ds) & (rows >= 3)
                rb1 = tl.maximum(rows - 1, 0).to(tl.int64)
                rb2 = tl.maximum(rows - 2, 0).to(tl.int64)
                rb3 = tl.maximum(rows - 3, 0).to(tl.int64)
                xb1 = tl.load(X_ptr + rb1[:, None] * stride_xn + cols[None, :], mask=v_b1[:, None] & mc[None, :], other=0.0).to(tl.float32)
                xb2 = tl.load(X_ptr + rb2[:, None] * stride_xn + cols[None, :], mask=v_b2[:, None] & mc[None, :], other=0.0).to(tl.float32)
                xb3 = tl.load(X_ptr + rb3[:, None] * stride_xn + cols[None, :], mask=v_b3[:, None] & mc[None, :], other=0.0).to(tl.float32)
                dw1 += tl.sum(dy0 * xb1, axis=0)
                dw2 += tl.sum(dy0 * xb2, axis=0)
                dw3 += tl.sum(dy0 * xb3, axis=0)

                # dx contributions from forward lags (rows + k < doc_end[rows])
                v_f1 = mn & ((rows + 1) < de) & ((rows + 1) < N)
                v_f2 = mn & ((rows + 2) < de) & ((rows + 2) < N)
                v_f3 = mn & ((rows + 3) < de) & ((rows + 3) < N)
                rf1 = tl.minimum(rows + 1, N - 1).to(tl.int64)
                rf2 = tl.minimum(rows + 2, N - 1).to(tl.int64)
                rf3 = tl.minimum(rows + 3, N - 1).to(tl.int64)
                dy1 = tl.load(DY_ptr + rf1[:, None] * stride_dyn + cols[None, :], mask=v_f1[:, None] & mc[None, :], other=0.0).to(X_ptr.dtype.element_ty).to(tl.float32) * inv_sqrt5
                dy2 = tl.load(DY_ptr + rf2[:, None] * stride_dyn + cols[None, :], mask=v_f2[:, None] & mc[None, :], other=0.0).to(X_ptr.dtype.element_ty).to(tl.float32) * inv_sqrt5
                dy3 = tl.load(DY_ptr + rf3[:, None] * stride_dyn + cols[None, :], mask=v_f3[:, None] & mc[None, :], other=0.0).to(X_ptr.dtype.element_ty).to(tl.float32) * inv_sqrt5
                dx += dy1 * w1[None, :] + dy2 * w2[None, :] + dy3 * w3[None, :]
            else:
                rb1 = tl.maximum(rows - 1, 0).to(tl.int64)
                rb2 = tl.maximum(rows - 2, 0).to(tl.int64)
                rb3 = tl.maximum(rows - 3, 0).to(tl.int64)
                mb1 = mn & (rows >= 1)
                mb2 = mn & (rows >= 2)
                mb3 = mn & (rows >= 3)
                sb1 = tl.load(S1_ptr + rb1 * stride_s1, mask=mb1, other=0.0).to(tl.float32)
                sb2 = tl.load(S2_ptr + rb2 * stride_s2, mask=mb2, other=0.0).to(tl.float32)
                sb3 = tl.load(S3_ptr + rb3 * stride_s3, mask=mb3, other=0.0).to(tl.float32)
                xb1 = tl.load(X_ptr + rb1[:, None] * stride_xn + cols[None, :], mask=mb1[:, None] & mc[None, :], other=0.0).to(tl.float32)
                xb2 = tl.load(X_ptr + rb2[:, None] * stride_xn + cols[None, :], mask=mb2[:, None] & mc[None, :], other=0.0).to(tl.float32)
                xb3 = tl.load(X_ptr + rb3[:, None] * stride_xn + cols[None, :], mask=mb3[:, None] & mc[None, :], other=0.0).to(tl.float32)
                dw1 += tl.sum(dy0 * xb1 * sb1[:, None], axis=0)
                dw2 += tl.sum(dy0 * xb2 * sb2[:, None], axis=0)
                dw3 += tl.sum(dy0 * xb3 * sb3[:, None], axis=0)

                mf1 = mn & ((rows + 1) < N)
                mf2 = mn & ((rows + 2) < N)
                mf3 = mn & ((rows + 3) < N)
                rf1 = tl.minimum(rows + 1, N - 1).to(tl.int64)
                rf2 = tl.minimum(rows + 2, N - 1).to(tl.int64)
                rf3 = tl.minimum(rows + 3, N - 1).to(tl.int64)
                sf1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=mf1, other=0.0).to(tl.float32)
                sf2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=mf2, other=0.0).to(tl.float32)
                sf3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=mf3, other=0.0).to(tl.float32)
                dy1 = tl.load(DY_ptr + rf1[:, None] * stride_dyn + cols[None, :], mask=mf1[:, None] & mc[None, :], other=0.0).to(X_ptr.dtype.element_ty).to(tl.float32) * inv_sqrt5
                dy2 = tl.load(DY_ptr + rf2[:, None] * stride_dyn + cols[None, :], mask=mf2[:, None] & mc[None, :], other=0.0).to(X_ptr.dtype.element_ty).to(tl.float32) * inv_sqrt5
                dy3 = tl.load(DY_ptr + rf3[:, None] * stride_dyn + cols[None, :], mask=mf3[:, None] & mc[None, :], other=0.0).to(X_ptr.dtype.element_ty).to(tl.float32) * inv_sqrt5
                dx += (dy1 * sf1[:, None]) * w1[None, :] + (dy2 * sf2[:, None]) * w2[None, :] + (dy3 * sf3[:, None]) * w3[None, :]

            tl.store(DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :], dx.to(DX_ptr.dtype.element_ty), mask=mc2)
            blk += n_stripes

        base_dw = pid_s.to(tl.int64) * stride_dws
        tl.store(DW_PART_ptr + base_dw + 0 * C + cols, dw0, mask=mc)
        tl.store(DW_PART_ptr + base_dw + 1 * C + cols, dw1, mask=mc)
        tl.store(DW_PART_ptr + base_dw + 2 * C + cols, dw2, mask=mc)
        tl.store(DW_PART_ptr + base_dw + 3 * C + cols, dw3, mask=mc)


def triton_rms_norm_fwd(x: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype):
    N, D = x.shape
    xc = x if x.stride(-1) == 1 else x.contiguous()
    wc = w.contiguous()
    y = torch.empty((N, D), device=x.device, dtype=out_dtype)
    rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
    bd = triton.next_power_of_2(D)
    nw = 4 if bd <= 1024 else 8
    _rms_norm_fwd_kernel[(N,)](
        xc, wc, y, rstd,
        xc.stride(0), y.stride(0),
        N, D, float(eps),
        BLOCK_D=bd, num_warps=nw, num_stages=1,
    )
    return y, rstd


def triton_rms_norm_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor):
    N, D = x.shape
    dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
    xc = x if x.stride(-1) == 1 else x.contiguous()
    wc = w.contiguous()
    dx = torch.empty_like(xc)
    n_stripes = max(1, min(RMS_BWD_STRIPES, N))
    dw_part = torch.empty((n_stripes, D), device=x.device, dtype=torch.float32)
    bd = triton.next_power_of_2(D)
    nw = 4 if bd <= 1024 else 8
    _rms_norm_bwd_kernel[(n_stripes,)](
        dyc, xc, wc, rstd, dx, dw_part,
        dyc.stride(0), xc.stride(0), dx.stride(0), dw_part.stride(0),
        N, D, 1.0 / float(D),
        BLOCK_D=bd, num_warps=nw, num_stages=1,
    )
    dw = dw_part.sum(0).to(w.dtype)
    return dx, dw


def triton_sconv4_fwd(
    x: torch.Tensor,
    w3: torch.Tensor,
    doc_start: torch.Tensor | None,
    same1: torch.Tensor | None,
    same2: torch.Tensor | None,
    same3: torch.Tensor | None,
    residual: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    N, C = x.shape
    xc = x if x.stride(-1) == 1 else x.contiguous()
    wc = w3.contiguous()
    out = torch.empty((N, C), device=x.device, dtype=out_dtype)
    bn, bc, nw, ns = SCONV_CFG
    use_ds = doc_start is not None
    has_res = residual is not None
    rc = (residual if residual.stride(-1) == 1 else residual.contiguous()) if has_res else xc
    ds_t = doc_start.contiguous() if use_ds else xc
    s1_t = same1 if (not use_ds and same1 is not None and N > 1) else xc
    s2_t = same2 if (not use_ds and same2 is not None and N > 2) else xc
    s3_t = same3 if (not use_ds and same3 is not None and N > 3) else xc
    _sconv4_res_fwd_kernel[(triton.cdiv(N, bn), triton.cdiv(C, bc))](
        xc, wc, ds_t, s1_t, s2_t, s3_t, rc, out,
        xc.stride(0),
        s1_t.stride(0) if (not use_ds and same1 is not None and N > 1) else 0,
        s2_t.stride(0) if (not use_ds and same2 is not None and N > 2) else 0,
        s3_t.stride(0) if (not use_ds and same3 is not None and N > 3) else 0,
        rc.stride(0), out.stride(0),
        N, C, _INV_SQRT5,
        USE_DOC_START=use_ds,
        HAS_RESIDUAL=has_res,
        BLOCK_N=bn, BLOCK_C=bc,
        num_warps=nw, num_stages=ns,
    )
    return out


def triton_sconv4_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    doc_start: torch.Tensor | None,
    doc_end: torch.Tensor | None,
    same1: torch.Tensor | None,
    same2: torch.Tensor | None,
    same3: torch.Tensor | None,
):
    N, C = x.shape
    dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
    xc = x if x.stride(-1) == 1 else x.contiguous()
    wc = w3.contiguous()
    dx = torch.empty_like(xc)
    bn, bc, nw, ns = SCONV_CFG
    n_blocks = triton.cdiv(N, bn)
    n_stripes = max(1, min(SCONV_BWD_STRIPES, n_blocks))
    dw_part = torch.empty((n_stripes, 4, C), device=x.device, dtype=torch.float32)
    use_ds = (doc_start is not None) and (doc_end is not None)
    ds_t = doc_start.contiguous() if use_ds else xc
    de_t = doc_end.contiguous() if use_ds else xc
    s1_t = same1 if (not use_ds and same1 is not None and N > 1) else xc
    s2_t = same2 if (not use_ds and same2 is not None and N > 2) else xc
    s3_t = same3 if (not use_ds and same3 is not None and N > 3) else xc
    _sconv4_bwd_kernel[(n_stripes, triton.cdiv(C, bc))](
        dyc, xc, wc, ds_t, de_t, s1_t, s2_t, s3_t,
        dx, dw_part,
        dyc.stride(0), xc.stride(0),
        s1_t.stride(0) if (not use_ds and same1 is not None and N > 1) else 0,
        s2_t.stride(0) if (not use_ds and same2 is not None and N > 2) else 0,
        s3_t.stride(0) if (not use_ds and same3 is not None and N > 3) else 0,
        dx.stride(0), dw_part.stride(0),
        N, C, _INV_SQRT5,
        USE_DOC_START=use_ds,
        BLOCK_N=bn, BLOCK_C=bc,
        num_warps=nw, num_stages=ns,
    )
    dw = dw_part.sum(0).view_as(w3).to(w3.dtype)
    return dx, dw


def _pack_w2(w0: torch.Tensor, w1: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    r0, c = w0.shape
    r1 = w1.shape[0]
    out = torch.empty((r0 + r1, c), device=w0.device, dtype=dt)
    out[:r0].copy_(w0)
    out[r0:].copy_(w1)
    return out


class _InklingMLPFusedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        m_in: torch.Tensor,
        residual: torch.Tensor | None,
        ln_w: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        pm_sconv_w: torch.Tensor,
        doc_start: torch.Tensor | None,
        doc_end: torch.Tensor | None,
        same1: torch.Tensor | None,
        same2: torch.Tensor | None,
        same3: torch.Tensor | None,
        gate_cap: float,
        up_cap: float,
        eps: float,
        out_dtype: torch.dtype,
    ):
        act_dt = out_dtype if residual is not None else torch.bfloat16
        N, D = m_in.shape
        I = wg.shape[0]

        h, rstd = triton_rms_norm_fwd(m_in, ln_w, eps, act_dt)
        w_gu = _pack_w2(wg, wu, act_dt)
        gu = torch.mm(h, w_gu.t())
        del w_gu

        act = torch.empty((N, I), device=m_in.device, dtype=act_dt)
        bi, nw, ns = SWIGLU_CFG
        _softcap_swiglu_fwd_kernel[(N, triton.cdiv(I, bi))](
            gu, act,
            gu.stride(0), act.stride(0),
            N, I,
            float(gate_cap), 1.0 / float(gate_cap), float(up_cap), 1.0 / float(up_cap),
            BLOCK_I=bi, num_warps=nw, num_stages=ns,
        )

        wd_dt = wd if wd.dtype == act_dt else wd.to(act_dt)
        out = torch.mm(act, wd_dt.t())
        y = triton_sconv4_fwd(out, pm_sconv_w, doc_start, same1, same2, same3, residual, out_dtype)

        ctx.has_res = residual is not None
        ctx.res_dtype = residual.dtype if residual is not None else torch.float32
        ctx.act_dt = act_dt
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.use_ds = (doc_start is not None) and (doc_end is not None)
        if ctx.use_ds:
            ctx.save_for_backward(m_in, rstd, ln_w, h, gu, act, out, wg, wu, wd, pm_sconv_w, doc_start, doc_end)
        else:
            s1 = same1 if same1 is not None else m_in.new_empty(0)
            s2 = same2 if same2 is not None else m_in.new_empty(0)
            s3 = same3 if same3 is not None else m_in.new_empty(0)
            ctx.save_for_backward(m_in, rstd, ln_w, h, gu, act, out, wg, wu, wd, pm_sconv_w, s1, s2, s3)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        if ctx.use_ds:
            m_in, rstd, ln_w, h, gu, act, out, wg, wu, wd, pm_sconv_w, doc_start, doc_end = saved
            same1 = same2 = same3 = None
        else:
            m_in, rstd, ln_w, h, gu, act, out, wg, wu, wd, pm_sconv_w, s1, s2, s3 = saved
            doc_start = doc_end = None
            same1 = s1 if s1.numel() else None
            same2 = s2 if s2.numel() else None
            same3 = s3 if s3.numel() else None

        act_dt = ctx.act_dt
        N, I = act.shape

        d_res = dy.to(ctx.res_dtype) if ctx.has_res else None
        d_out, d_pm_sconv_w = triton_sconv4_bwd(dy, out, pm_sconv_w, doc_start, doc_end, same1, same2, same3)

        wd_dt = wd if wd.dtype == act_dt else wd.to(act_dt)
        d_act = torch.mm(d_out, wd_dt)
        d_wd = torch.mm(d_out.t(), act).to(wd.dtype)

        # Preserve saved activations for retained-graph backward / VJPs.
        d_gu = torch.empty_like(gu)
        bi, nw, ns = SWIGLU_CFG
        _softcap_swiglu_bwd_kernel[(N, triton.cdiv(I, bi))](
            d_act, gu, d_gu,
            d_act.stride(0), gu.stride(0),
            N, I,
            ctx.gate_cap, 1.0 / ctx.gate_cap, ctx.up_cap, 1.0 / ctx.up_cap,
            BLOCK_I=bi, num_warps=nw, num_stages=ns,
        )

        w_gu = _pack_w2(wg, wu, act_dt)
        dh = torch.mm(d_gu, w_gu)
        del w_gu
        dw_gu = torch.mm(d_gu.t(), h)
        d_wg = dw_gu[:I].to(wg.dtype)
        d_wu = dw_gu[I:].to(wu.dtype)
        del dw_gu

        d_m_in, d_ln_w = triton_rms_norm_bwd(dh, m_in, ln_w, rstd)
        return (
            d_m_in, d_res, d_ln_w, d_wg, d_wu, d_wd, d_pm_sconv_w,
            None, None, None, None, None, None, None, None, None,
        )


def _ref_mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    residual: torch.Tensor | None,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    act_dt = out_dtype if residual is not None else torch.bfloat16
    xf = mlp_in_f32.float()
    h = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * ln_w.float()).to(act_dt)
    gate = F.linear(h, wg.to(act_dt)).float()
    up = F.linear(h, wu.to(act_dt)).float()
    act = (gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate) * (up_cap * torch.tanh(up / up_cap))).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    N = out.shape[0]
    of = out.float()
    wf = pm_sconv_w.float().squeeze(1)
    y = of * wf[0]
    if N > 1:
        y = y + F.pad(of[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(of[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(of[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    sc = ((y + of) * _INV_SQRT5).to(out.dtype).float()
    if residual is not None:
        return (residual.float() + sc).to(out_dtype)
    return sc.to(out_dtype)


def fused_mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
) -> torch.Tensor:
    """Signature-compatible replacement for `model.py::_mlp_and_sconv` (`-> float32[N, D]`)."""
    if _use_triton(mlp_in_f32):
        ds = getattr(same1, "_sr53_doc_start", None)
        de = getattr(same1, "_sr53_doc_end", None)
        return _InklingMLPFusedFn.apply(
            mlp_in_f32, None, ln_w, wg, wu, wd, pm_sconv_w,
            ds, de, same1, same2, same3,
            gate_cap, up_cap, eps, torch.float32,
        )
    return _ref_mlp_and_sconv(
        mlp_in_f32, None, ln_w, wg, wu, wd, pm_sconv_w,
        same1, same2, same3, gate_cap, up_cap, eps, torch.float32,
    )


def fused_mlp_sconv_add_res(
    mlp_in_f32: torch.Tensor,
    residual: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    doc_start: torch.Tensor | None,
    doc_end: torch.Tensor | None,
    same1: torch.Tensor | None,
    same2: torch.Tensor | None,
    same3: torch.Tensor | None,
    gate_cap: float,
    up_cap: float,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Whole-MLP epilogue fusing `(residual + _MLP_POST(...)).to(out_dtype)` in one SConv-Residual kernel."""
    if _use_triton(mlp_in_f32):
        return _InklingMLPFusedFn.apply(
            mlp_in_f32, residual, ln_w, wg, wu, wd, pm_sconv_w,
            doc_start, doc_end, same1, same2, same3,
            gate_cap, up_cap, eps, out_dtype,
        )
    return _ref_mlp_and_sconv(
        mlp_in_f32, residual, ln_w, wg, wu, wd, pm_sconv_w,
        same1, same2, same3, gate_cap, up_cap, eps, out_dtype,
    )


def _attach_doc_meta(M):
    if getattr(M.build_doc_meta, "_sr53_doc_meta", False):
        return
    orig = M.build_doc_meta

    def wrapped(*args, **kwargs):
        out = orig(*args, **kwargs)
        doc_start, doc_end, log_scale, same1, same2, same3 = out
        same1._sr53_doc_start = doc_start
        same1._sr53_doc_end = doc_end
        return out

    wrapped._sr53_doc_meta = True
    wrapped._sr53_orig = orig
    M.build_doc_meta = wrapped


def patch(M, patch_block: bool = True, ckpt_mod=None):
    """Patch `M._MLP_POST` (and optionally `M.Block.forward` + `inkling_ckpt._post`) with fused MLP+SConv+Residual."""
    _attach_doc_meta(M)
    M._mlp_and_sconv = fused_mlp_and_sconv
    M._MLP_POST = fused_mlp_and_sconv

    if patch_block and not getattr(M.Block.forward, "_sr53_qkv_patched", False):
        def _block_fwd_mlp(self, hidden_states, normed_blocks, messages, meta):
            doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
            dtype = hidden_states.dtype
            block_residual = hidden_states

            if self.is_sliding:
                h_in = hidden_states if self.attn_res_query is None else M._BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                if messages is None:
                    q_in = k_in = v_in = M.rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
                else:
                    qm, km, vm, mm = messages
                    q_in = M.rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                    k_in = M.rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                    v_in = M.rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
                q, k, v, rel_states, sinks = M._SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                if messages is not None:
                    qm, km, vm, mm = messages
                    qh = self.q_msg_gate(qh, qm)
                    kh = self.k_msg_gate(kh, km)
                    vh = self.v_msg_gate(vh, vm)
                q_in = M.rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
                k_in = M.rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
                v_in = M.rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
                q, k, v, rel_states, sinks = M._FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )

            if M._HAS_TRITON and q.is_cuda:
                attn_out = M._InklingTritonAttn.apply(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
            else:
                attn_out = M.inkling_attn_ref(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                )

            a_f32 = M._ATTN_POST(attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                                 self.post_attn_sconv, same1, same2, same3)
            if self.is_block_boundary:
                normed_br = M.unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = block_residual.float() + a_f32

            m_in = M._BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            out_h = fused_mlp_sconv_add_res(
                m_in, residual, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, doc_start, doc_end, same1, same2, same3,
                self.gate_cap, self.up_cap, self.eps, dtype,
            )
            return out_h, normed_br

        _block_fwd_mlp._sr53_mlp_patched = True
        M.Block.forward = _block_fwd_mlp

    if ckpt_mod is not None and not getattr(ckpt_mod._post, "_sr53_qkv_patched", False):
        def _ckpt_post_mlp(M_, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
            doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
            dtype = hidden_states.dtype
            block_residual = hidden_states
            a_f32 = M_._ATTN_POST(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                                  blk.post_attn_sconv, same1, same2, same3)
            if blk.is_block_boundary:
                normed_br = M_.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = block_residual.float() + a_f32
            m_in = M_._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
            if messages is not None:
                m_in = blk.mlp_msg_gate(m_in, messages[3])
            out_h = fused_mlp_sconv_add_res(
                m_in, residual, blk.post_attention_layernorm,
                blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                blk.post_mlp_sconv, doc_start, doc_end, same1, same2, same3,
                blk.gate_cap, blk.up_cap, blk.eps, dtype,
            )
            return out_h, normed_br

        ckpt_mod._post = _ckpt_post_mlp
    return M
