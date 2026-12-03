"""Fused SM90 Triton Looped-Core MessageGate (+ shared-QKV & post-gate RMSNorm) for Inkling 2 Mini (Group D, sr-56, #b0ac77a / #8081b9c).

Addresses `#8081b9c` Item 2 and the `2026-12-02 08:00 UTC` owner note ("ask group D for fused kernels for the looped core
and the short convolution"):

In `/opt/start/arch/inkling_2_mini/model.py:611-626, 877-902, 936-938`, `_msg_gate_fn` executes 48 times in forward +
48 times in checkpoint replay + 48 times in backward (144 calls/step on 12L x 3-pass Inkling 2 Mini):
  - Eliminates `torch.cat([nh, nm], dim=-1)` (`bf16[N, 2*D]`, 268 MB/call at `N=65,536, D=1024`) via split BF16
    Tensor-Core projections `nh @ w_down[:, :D].T + nm @ w_down[:, D:].T`.
  - Eliminates the two skinny FP32 SIMT SGEMMs (`g @ w_forget.T`, `g @ w_msg.T`, `R=32`) and both `[N, D]` FP32
    `fg`/`mg` HBM round-trips (536 MB/call) via a single SM90 Triton forward/backward gate+blend kernel keeping
    `g[BLOCK_N, R]` in registers.
  - On looped core blocks (`messages is not None`), fuses post-gate `rms_norm_f32(..., layernorm, eps).to(bf16)` directly
    into the gate kernel (never materializing `[N, D]` FP32 `y` or `dy` in HBM, and accumulating `dg[N, R]` in registers
    across `D`), and on the 5 sliding core layers (30/48 gates) normalizes shared `h_in` once instead of 3x and batches
    `nh @ w_down_h_qkv.T` into one `[N, 3*R, D]` Tensor-Core GEMM.
  - Wraps `M.compile_blocks` so `model.py:789` (`_MSG_GATE = torch.compile(_msg_gate_fn)`) does not overwrite the fused op.

Usage:
    import model as M, inkling_msg_gate
    inkling_msg_gate.patch(M)      # safe before or after M.compile_blocks()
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


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


if _HAS_TRITON:
    @triton.jit
    def _tanh_f32(x):
        ax = tl.minimum(tl.abs(x), 20.0)
        e = tl.exp(-2.0 * ax)
        num = 1.0 - e
        den = 1.0 + e
        return tl.where(x >= 0.0, num / den, -num / den)

    @triton.jit
    def _single_rmsnorm_bf16_fwd_kernel(
        X, Y_BF16, RSTD, N, D: tl.constexpr, eps, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        xf = tl.load(X + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / D) + eps)
        tl.store(RSTD + row, rstd)
        tl.store(Y_BF16 + row * D + offs_d, (xf * rstd).to(tl.bfloat16), mask=mask_d)

    @triton.jit
    def _dual_rmsnorm_bf16_fwd_kernel(
        H, M_PTR, NH, NM, RSTD_H, RSTD_M, N, D: tl.constexpr, eps, BLOCK_D: tl.constexpr, IS_CAT: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        hf = tl.load(H + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        mf = tl.load(M_PTR + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rh = tl.rsqrt(tl.sum(hf * hf, axis=0) * (1.0 / D) + eps)
        rm = tl.rsqrt(tl.sum(mf * mf, axis=0) * (1.0 / D) + eps)
        tl.store(RSTD_H + row, rh)
        tl.store(RSTD_M + row, rm)
        if IS_CAT:
            tl.store(NH + row * (2 * D) + offs_d, (hf * rh).to(tl.bfloat16), mask=mask_d)
            tl.store(NH + row * (2 * D) + D + offs_d, (mf * rm).to(tl.bfloat16), mask=mask_d)
        else:
            tl.store(NH + row * D + offs_d, (hf * rh).to(tl.bfloat16), mask=mask_d)
            tl.store(NM + row * D + offs_d, (mf * rm).to(tl.bfloat16), mask=mask_d)

    @triton.jit
    def _rmsnorm_bwd_add_kernel(
        DNH, H, RSTD, DH_DIR, OUT_DH, N, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        dnh = tl.load(DNH + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        hf = tl.load(H + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row).to(tl.float32)
        dh_dir = tl.load(DH_DIR + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        u = hf * rstd
        c = tl.sum(dnh * u, axis=0) * (1.0 / D)
        dh = dh_dir + rstd * (dnh - u * c)
        tl.store(OUT_DH + row * D + offs_d, dh.to(OUT_DH.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _dual_rmsnorm_bwd_add_kernel(
        DNH, DNM, H, M_PTR, RSTD_H, RSTD_M, DH_DIR, DM_DIR, OUT_DH, OUT_DM,
        N, D: tl.constexpr, BLOCK_D: tl.constexpr, IS_CAT: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        if IS_CAT:
            dnh = tl.load(DNH + row * (2 * D) + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dnm = tl.load(DNH + row * (2 * D) + D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            dnh = tl.load(DNH + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dnm = tl.load(DNM + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        hf = tl.load(H + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        mf = tl.load(M_PTR + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rh = tl.load(RSTD_H + row).to(tl.float32)
        rm = tl.load(RSTD_M + row).to(tl.float32)
        dh_dir = tl.load(DH_DIR + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dm_dir = tl.load(DM_DIR + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        uh = hf * rh
        um = mf * rm
        ch = tl.sum(dnh * uh, axis=0) * (1.0 / D)
        cm = tl.sum(dnm * um, axis=0) * (1.0 / D)
        dh = dh_dir + rh * (dnh - uh * ch)
        dm = dm_dir + rm * (dnm - um * cm)
        tl.store(OUT_DH + row * D + offs_d, dh.to(OUT_DH.dtype.element_ty), mask=mask_d)
        tl.store(OUT_DM + row * D + offs_d, dm.to(OUT_DM.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _msggate_blend_fwd_kernel(
        H, M_PTR, G, WF, WM, OUT,
        N, D, R: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_r = tl.arange(0, BLOCK_R)
        mn = offs_n < N
        md = offs_d < D
        mr = offs_r < R
        m2d = mn[:, None] & md[None, :]

        g = tl.load(G + offs_n[:, None] * R + offs_r[None, :], mask=mn[:, None] & mr[None, :], other=0.0).to(tl.float32)
        wf_t = tl.load(WF + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)
        wm_t = tl.load(WM + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)

        fg = _tanh_f32(tl.dot(g, wf_t, input_precision="ieee"))
        mg = _tanh_f32(tl.dot(g, wm_t, input_precision="ieee"))

        hf = tl.load(H + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
        mf = tl.load(M_PTR + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
        y = (1.0 - fg) * hf + mg * mf
        tl.store(OUT + offs_n[:, None] * D + offs_d[None, :], y, mask=m2d)

    @triton.jit
    def _msggate_blend_bwd_kernel(
        DY, H, M_PTR, G, WF, WM, DH_DIR, DM_DIR, DG_PART, DWF_PART, DWM_PART,
        N, D, R: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_r = tl.arange(0, BLOCK_R)
        mn = offs_n < N
        md = offs_d < D
        mr = offs_r < R
        m2d = mn[:, None] & md[None, :]

        g = tl.load(G + offs_n[:, None] * R + offs_r[None, :], mask=mn[:, None] & mr[None, :], other=0.0).to(tl.float32)
        wf = tl.load(WF + offs_d[:, None] * R + offs_r[None, :], mask=md[:, None] & mr[None, :], other=0.0).to(tl.float32)
        wm = tl.load(WM + offs_d[:, None] * R + offs_r[None, :], mask=md[:, None] & mr[None, :], other=0.0).to(tl.float32)

        fg = _tanh_f32(tl.dot(g, tl.trans(wf), input_precision="ieee"))
        mg = _tanh_f32(tl.dot(g, tl.trans(wm), input_precision="ieee"))

        dy = tl.load(DY + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
        hf = tl.load(H + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
        mf = tl.load(M_PTR + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)

        tl.store(DH_DIR + offs_n[:, None] * D + offs_d[None, :], dy * (1.0 - fg), mask=m2d)
        tl.store(DM_DIR + offs_n[:, None] * D + offs_d[None, :], dy * mg, mask=m2d)

        duf = tl.where(m2d, -dy * hf * (1.0 - fg * fg), 0.0)
        dum = tl.where(m2d, dy * mf * (1.0 - mg * mg), 0.0)

        dg = tl.dot(duf, wf, input_precision="ieee") + tl.dot(dum, wm, input_precision="ieee")
        tl.store(DG_PART + (pid_d * N + offs_n[:, None]) * R + offs_r[None, :], dg, mask=mn[:, None] & mr[None, :])

        dwf = tl.dot(tl.trans(duf), g, input_precision="ieee")
        dwm = tl.dot(tl.trans(dum), g, input_precision="ieee")
        w_base = (pid_n * D + offs_d[:, None]) * R + offs_r[None, :]
        tl.store(DWF_PART + w_base, dwf, mask=md[:, None] & mr[None, :])
        tl.store(DWM_PART + w_base, dwm, mask=md[:, None] & mr[None, :])

    @triton.jit
    def _msggate_blend_rmsnorm_fwd_kernel(
        H, M_PTR, G, WF, WM, LN_W, OUT, RSTD_Y,
        N, D, R: tl.constexpr, eps,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_r = tl.arange(0, BLOCK_R)
        mn = offs_n < N
        mr = offs_r < R

        g = tl.load(G + offs_n[:, None] * R + offs_r[None, :], mask=mn[:, None] & mr[None, :], other=0.0).to(tl.float32)
        sum_sq = tl.zeros([BLOCK_N], dtype=tl.float32)

        d0 = 0
        while d0 < D:
            offs_d = d0 + tl.arange(0, BLOCK_D)
            md = offs_d < D
            m2d = mn[:, None] & md[None, :]
            wf_t = tl.load(WF + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)
            wm_t = tl.load(WM + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)
            fg = _tanh_f32(tl.dot(g, wf_t, input_precision="ieee"))
            mg = _tanh_f32(tl.dot(g, wm_t, input_precision="ieee"))
            hf = tl.load(H + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            mf = tl.load(M_PTR + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            y = tl.where(m2d, (1.0 - fg) * hf + mg * mf, 0.0)
            sum_sq += tl.sum(y * y, axis=1)
            d0 += BLOCK_D

        rstd_y = tl.rsqrt(sum_sq * (1.0 / D) + eps)
        tl.store(RSTD_Y + offs_n, rstd_y, mask=mn)

        d0 = 0
        while d0 < D:
            offs_d = d0 + tl.arange(0, BLOCK_D)
            md = offs_d < D
            m2d = mn[:, None] & md[None, :]
            wf_t = tl.load(WF + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)
            wm_t = tl.load(WM + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)
            fg = _tanh_f32(tl.dot(g, wf_t, input_precision="ieee"))
            mg = _tanh_f32(tl.dot(g, wm_t, input_precision="ieee"))
            hf = tl.load(H + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            mf = tl.load(M_PTR + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            ln_w = tl.load(LN_W + offs_d, mask=md, other=0.0).to(tl.float32)
            y = (1.0 - fg) * hf + mg * mf
            out = (y * rstd_y[:, None]) * ln_w[None, :]
            tl.store(OUT + offs_n[:, None] * D + offs_d[None, :], out.to(OUT.dtype.element_ty), mask=m2d)
            d0 += BLOCK_D

    @triton.jit
    def _msggate_rmsnorm_c_dln_kernel(
        DOUT, H, M_PTR, G, WF, WM, LN_W, RSTD_Y,
        C_ROW, DLN_PART,
        N, D, R: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_r = tl.arange(0, BLOCK_R)
        mn = offs_n < N
        mr = offs_r < R

        g = tl.load(G + offs_n[:, None] * R + offs_r[None, :], mask=mn[:, None] & mr[None, :], other=0.0).to(tl.float32)
        rstd_y = tl.load(RSTD_Y + offs_n, mask=mn, other=0.0).to(tl.float32)
        dot_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

        d0 = 0
        while d0 < D:
            offs_d = d0 + tl.arange(0, BLOCK_D)
            md = offs_d < D
            m2d = mn[:, None] & md[None, :]
            wf_t = tl.load(WF + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)
            wm_t = tl.load(WM + offs_d[None, :] * R + offs_r[:, None], mask=mr[:, None] & md[None, :], other=0.0).to(tl.float32)
            fg = _tanh_f32(tl.dot(g, wf_t, input_precision="ieee"))
            mg = _tanh_f32(tl.dot(g, wm_t, input_precision="ieee"))
            hf = tl.load(H + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            mf = tl.load(M_PTR + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            dout = tl.load(DOUT + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            ln_w = tl.load(LN_W + offs_d, mask=md, other=0.0).to(tl.float32)
            y = tl.where(m2d, (1.0 - fg) * hf + mg * mf, 0.0)
            u = y * rstd_y[:, None]
            tl.store(DLN_PART + pid_n * D + offs_d, tl.sum(dout * u, axis=0), mask=md)
            dot_sum += tl.sum((dout * ln_w[None, :]) * u, axis=1)
            d0 += BLOCK_D

        tl.store(C_ROW + offs_n, dot_sum * (1.0 / D), mask=mn)

    @triton.jit
    def _msggate_blend_ln_tile_bwd_kernel(
        DOUT, H, M_PTR, G, WF, WM, LN_W, RSTD_Y, C_ROW,
        DH_DIR, DM_DIR, DG_PART, DWF_PART, DWM_PART,
        N, D, R: tl.constexpr,
        ADD_DH_DIR: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_r = tl.arange(0, BLOCK_R)
        mn = offs_n < N
        md = offs_d < D
        mr = offs_r < R
        m2d = mn[:, None] & md[None, :]

        g = tl.load(G + offs_n[:, None] * R + offs_r[None, :], mask=mn[:, None] & mr[None, :], other=0.0).to(tl.float32)
        wf = tl.load(WF + offs_d[:, None] * R + offs_r[None, :], mask=md[:, None] & mr[None, :], other=0.0).to(tl.float32)
        wm = tl.load(WM + offs_d[:, None] * R + offs_r[None, :], mask=md[:, None] & mr[None, :], other=0.0).to(tl.float32)

        fg = _tanh_f32(tl.dot(g, tl.trans(wf), input_precision="ieee"))
        mg = _tanh_f32(tl.dot(g, tl.trans(wm), input_precision="ieee"))

        hf = tl.load(H + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
        mf = tl.load(M_PTR + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
        dout = tl.load(DOUT + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
        ln_w = tl.load(LN_W + offs_d, mask=md, other=0.0).to(tl.float32)
        rstd_y = tl.load(RSTD_Y + offs_n, mask=mn, other=0.0).to(tl.float32)
        c_row = tl.load(C_ROW + offs_n, mask=mn, other=0.0).to(tl.float32)

        y = (1.0 - fg) * hf + mg * mf
        u = y * rstd_y[:, None]
        dy = tl.where(m2d, rstd_y[:, None] * (dout * ln_w[None, :] - u * c_row[:, None]), 0.0)

        dh_tile = dy * (1.0 - fg)
        if ADD_DH_DIR:
            prev_dh = tl.load(DH_DIR + offs_n[:, None] * D + offs_d[None, :], mask=m2d, other=0.0).to(tl.float32)
            dh_tile = prev_dh + dh_tile
        tl.store(DH_DIR + offs_n[:, None] * D + offs_d[None, :], dh_tile, mask=m2d)
        tl.store(DM_DIR + offs_n[:, None] * D + offs_d[None, :], dy * mg, mask=m2d)

        w_base = (pid_n * D + offs_d[:, None]) * R + offs_r[None, :]
        duf = tl.where(m2d, -dy * hf * (1.0 - fg * fg), 0.0)
        dg = tl.dot(duf, wf, input_precision="ieee")
        tl.store(DWF_PART + w_base, tl.dot(tl.trans(duf), g, input_precision="ieee"), mask=md[:, None] & mr[None, :])

        dum = tl.where(m2d, dy * mf * (1.0 - mg * mg), 0.0)
        dg += tl.dot(dum, wm, input_precision="ieee")
        tl.store(DWM_PART + w_base, tl.dot(tl.trans(dum), g, input_precision="ieee"), mask=md[:, None] & mr[None, :])
        tl.store(DG_PART + (pid_d * N + offs_n[:, None]) * R + offs_r[None, :], dg, mask=mn[:, None] & mr[None, :])


def _rmsnorm_bf16_py(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1) + eps)
    return (xf * rstd.unsqueeze(-1)).to(torch.bfloat16), rstd


def _rmsnorm_bwd_add_py(dnh_bf16: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, dx_dir: torch.Tensor) -> torch.Tensor:
    dnh = dnh_bf16.float()
    u = x.float() * rstd.unsqueeze(-1)
    dx = dx_dir + rstd.unsqueeze(-1) * (dnh - u * (dnh * u).mean(dim=-1, keepdim=True))
    return dx.to(x.dtype)


# --------------------------------------------------------------------------- 1. Standalone fused _MSG_GATE custom op
@torch.library.custom_op("sr56::msg_gate_fwd", mutates_args=())
def msg_gate_fwd(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = h.shape
    R = w_forget.shape[1]
    if N == 0:
        return (
            torch.empty((0, D), dtype=torch.float32, device=h.device),
            torch.empty((0, 2 * D), dtype=torch.bfloat16, device=h.device),
            torch.empty((0,), dtype=torch.float32, device=h.device),
            torch.empty((0,), dtype=torch.float32, device=h.device),
            torch.empty((0, R), dtype=torch.float32, device=h.device),
        )

    hc = h.contiguous()
    mc = m.contiguous()
    wd_bf16 = w_down.to(torch.bfloat16).contiguous()

    if _use_triton(hc):
        cat_hm = torch.empty((N, 2 * D), dtype=torch.bfloat16, device=hc.device)
        rstd_h = torch.empty((N,), dtype=torch.float32, device=hc.device)
        rstd_m = torch.empty((N,), dtype=torch.float32, device=hc.device)
        BLOCK_D_RN = max(16, triton.next_power_of_2(D))
        _dual_rmsnorm_bf16_fwd_kernel[(N,)](
            hc, mc, cat_hm, cat_hm, rstd_h, rstd_m, N, D=D, eps=eps, BLOCK_D=BLOCK_D_RN, IS_CAT=True, num_warps=4,
        )
        g = F.linear(cat_hm, wd_bf16).float().contiguous()
        out = torch.empty((N, D), dtype=torch.float32, device=hc.device)
        BLOCK_N, BLOCK_D = 32, 64
        BLOCK_R = max(16, triton.next_power_of_2(R))
        wfc = w_forget.float().contiguous()
        wmc = w_msg.float().contiguous()
        _msggate_blend_fwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(D, BLOCK_D))](
            hc, mc, g, wfc, wmc, out, N, D, R=R,
            BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R, num_warps=8, num_stages=1,
        )
        return out, cat_hm, rstd_h, rstd_m, g

    nh, rstd_h = _rmsnorm_bf16_py(hc, eps)
    nm, rstd_m = _rmsnorm_bf16_py(mc, eps)
    cat_hm = torch.cat([nh, nm], dim=-1)
    g = F.linear(cat_hm, wd_bf16).float().contiguous()
    hf, mf = hc.float(), mc.float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    out = ((1.0 - fg) * hf + mg * mf).contiguous()
    return out, cat_hm, rstd_h, rstd_m, g


@msg_gate_fwd.register_fake
def _(h, m, w_down, w_forget, w_msg, eps):
    N, D = h.shape
    R = w_forget.shape[1]
    return (
        torch.empty((N, D), dtype=torch.float32, device=h.device),
        torch.empty((N, 2 * D), dtype=torch.bfloat16, device=h.device),
        torch.empty((N,), dtype=torch.float32, device=h.device),
        torch.empty((N,), dtype=torch.float32, device=h.device),
        torch.empty((N, R), dtype=torch.float32, device=h.device),
    )


@torch.library.custom_op("sr56::msg_gate_bwd", mutates_args=())
def msg_gate_bwd(
    dy: torch.Tensor,
    h: torch.Tensor,
    m: torch.Tensor,
    cat_hm: torch.Tensor,
    rstd_h: torch.Tensor,
    rstd_m: torch.Tensor,
    g: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = h.shape
    R = w_forget.shape[1]
    if N == 0:
        return (
            torch.zeros_like(h),
            torch.zeros_like(m),
            torch.zeros_like(w_down),
            torch.zeros_like(w_forget),
            torch.zeros_like(w_msg),
        )
    dyc = dy.float().contiguous()
    hc = h.contiguous()
    mc = m.contiguous()
    gc = g.contiguous()
    wd_bf16 = w_down.to(torch.bfloat16).contiguous()

    if _use_triton(hc):
        BLOCK_N, BLOCK_D = 32, 64
        BLOCK_R = max(16, triton.next_power_of_2(R))
        num_n = triton.cdiv(N, BLOCK_N)
        num_d = triton.cdiv(D, BLOCK_D)
        dh_dir = torch.empty((N, D), dtype=torch.float32, device=hc.device)
        dm_dir = torch.empty((N, D), dtype=torch.float32, device=hc.device)
        dg_part = torch.empty((num_d, N, R), dtype=torch.float32, device=hc.device)
        dwf_part = torch.empty((num_n, D, R), dtype=torch.float32, device=hc.device)
        dwm_part = torch.empty((num_n, D, R), dtype=torch.float32, device=hc.device)
        wfc = w_forget.float().contiguous()
        wmc = w_msg.float().contiguous()
        _msggate_blend_bwd_kernel[(num_n, num_d)](
            dyc, hc, mc, gc, wfc, wmc, dh_dir, dm_dir, dg_part, dwf_part, dwm_part,
            N, D, R=R, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R, num_warps=8, num_stages=1,
        )
        dg = dg_part.sum(0)
        dw_forget = dwf_part.sum(0).to(w_forget.dtype).contiguous()
        dw_msg = dwm_part.sum(0).to(w_msg.dtype).contiguous()

        dg_bf16 = dg.to(torch.bfloat16)
        dcat = (dg_bf16 @ wd_bf16).contiguous()
        dw_down = (dg_bf16.t() @ cat_hm).to(w_down.dtype).contiguous()

        dh = torch.empty_like(hc)
        dm = torch.empty_like(mc)
        BLOCK_D_RN = max(16, triton.next_power_of_2(D))
        _dual_rmsnorm_bwd_add_kernel[(N,)](
            dcat, dcat, hc, mc, rstd_h, rstd_m, dh_dir, dm_dir, dh, dm,
            N, D=D, BLOCK_D=BLOCK_D_RN, IS_CAT=True, num_warps=4,
        )
        return dh, dm, dw_down, dw_forget, dw_msg

    hf, mf = hc.float(), mc.float()
    wfc = w_forget.float()
    wmc = w_msg.float()
    fg = torch.tanh(F.linear(gc, wfc))
    mg = torch.tanh(F.linear(gc, wmc))
    dh_dir = dyc * (1.0 - fg)
    dm_dir = dyc * mg
    duf = -dyc * hf * (1.0 - fg * fg)
    dum = dyc * mf * (1.0 - mg * mg)
    dg = duf @ wfc + dum @ wmc
    dw_forget = (duf.t() @ gc).to(w_forget.dtype).contiguous()
    dw_msg = (dum.t() @ gc).to(w_msg.dtype).contiguous()
    dg_bf16 = dg.to(torch.bfloat16)
    dcat = dg_bf16 @ wd_bf16
    dw_down = (dg_bf16.t() @ cat_hm).to(w_down.dtype).contiguous()
    dh = _rmsnorm_bwd_add_py(dcat[:, :D], hc, rstd_h, dh_dir)
    dm = _rmsnorm_bwd_add_py(dcat[:, D:], mc, rstd_m, dm_dir)
    return dh.contiguous(), dm.contiguous(), dw_down, dw_forget, dw_msg


@msg_gate_bwd.register_fake
def _(dy, h, m, cat_hm, rstd_h, rstd_m, g, w_down, w_forget, w_msg):
    return (
        torch.empty_like(h),
        torch.empty_like(m),
        torch.empty_like(w_down),
        torch.empty_like(w_forget),
        torch.empty_like(w_msg),
    )


def _setup_mg(ctx, inputs, output):
    h, m, w_down, w_forget, w_msg, _eps = inputs
    _out, cat_hm, rstd_h, rstd_m, g = output
    ctx.save_for_backward(h, m, cat_hm, rstd_h, rstd_m, g, w_down, w_forget, w_msg)


def _bwd_mg(ctx, *grads):
    dy = grads[0]
    h, m, cat_hm, rstd_h, rstd_m, g, w_down, w_forget, w_msg = ctx.saved_tensors
    dh, dm, dw_down, dw_forget, dw_msg = msg_gate_bwd(
        dy.contiguous(), h, m, cat_hm, rstd_h, rstd_m, g, w_down, w_forget, w_msg,
    )
    return dh, dm, dw_down, dw_forget, dw_msg, None


msg_gate_fwd.register_autograd(_bwd_mg, setup_context=_setup_mg)


def msg_gate_fused(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Drop-in replacement for owner `_msg_gate_fn(h, m, w_down, w_forget, w_msg, eps) -> fp32[N, D]`."""
    return msg_gate_fwd(h, m, w_down, w_forget, w_msg, float(eps))[0]


# ------------------------------- 2. Fused Gate + Post-Gate RMSNorm (single & shared-h_in QKV)
def _blend_ln_fwd_one(
    hc: torch.Tensor,
    mc: torch.Tensor,
    gc: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, D = hc.shape
    R = w_forget.shape[1]
    if N == 0:
        return torch.empty((0, D), dtype=out_dtype, device=hc.device), torch.empty((0,), dtype=torch.float32, device=hc.device)
    if _use_triton(hc):
        out = torch.empty((N, D), dtype=out_dtype, device=hc.device)
        rstd_y = torch.empty((N,), dtype=torch.float32, device=hc.device)
        BLOCK_N, BLOCK_D = 16, 32
        BLOCK_R = max(16, triton.next_power_of_2(R))
        _msggate_blend_rmsnorm_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
            hc, mc, gc, w_forget.float().contiguous(), w_msg.float().contiguous(), ln_w.contiguous(),
            out, rstd_y, N, D, R=R, eps=eps,
            BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R, num_warps=4, num_stages=1,
        )
        return out, rstd_y
    hf, mf = hc.float(), mc.float()
    fg = torch.tanh(F.linear(gc, w_forget.float()))
    mg = torch.tanh(F.linear(gc, w_msg.float()))
    y = (1.0 - fg) * hf + mg * mf
    rstd_y = torch.rsqrt(y.pow(2).mean(dim=-1) + eps)
    out = ((y * rstd_y.unsqueeze(-1)) * ln_w.float()).to(out_dtype).contiguous()
    return out, rstd_y


def _blend_ln_bwd_one(
    dout: torch.Tensor,
    hc: torch.Tensor,
    mc: torch.Tensor,
    gc: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    ln_w: torch.Tensor,
    rstd_y: torch.Tensor,
    dh_dir_acc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = hc.shape
    R = w_forget.shape[1]
    if _use_triton(hc):
        BLOCK_N_C, BLOCK_D_C = 16, 32
        BLOCK_N, BLOCK_D = 32, 64
        BLOCK_R = max(16, triton.next_power_of_2(R))
        num_n_c = triton.cdiv(N, BLOCK_N_C)
        num_n = triton.cdiv(N, BLOCK_N)
        num_d = triton.cdiv(D, BLOCK_D)
        dout_c = dout.contiguous()
        wfc = w_forget.float().contiguous()
        wmc = w_msg.float().contiguous()
        ln_wc = ln_w.contiguous()
        c_row = torch.empty((N,), dtype=torch.float32, device=hc.device)
        dln_part = torch.empty((num_n_c, D), dtype=torch.float32, device=hc.device)
        _msggate_rmsnorm_c_dln_kernel[(num_n_c,)](
            dout_c, hc, mc, gc, wfc, wmc, ln_wc, rstd_y, c_row, dln_part,
            N, D, R=R, BLOCK_N=BLOCK_N_C, BLOCK_D=BLOCK_D_C, BLOCK_R=BLOCK_R, num_warps=4, num_stages=1,
        )
        add_dh = dh_dir_acc is not None
        dh_dir = dh_dir_acc if add_dh else torch.empty((N, D), dtype=torch.float32, device=hc.device)
        dm_dir = torch.empty((N, D), dtype=torch.float32, device=hc.device)
        dg_part = torch.empty((num_d, N, R), dtype=torch.float32, device=hc.device)
        dwf_part = torch.empty((num_n, D, R), dtype=torch.float32, device=hc.device)
        dwm_part = torch.empty((num_n, D, R), dtype=torch.float32, device=hc.device)
        _msggate_blend_ln_tile_bwd_kernel[(num_n, num_d)](
            dout_c, hc, mc, gc, wfc, wmc, ln_wc, rstd_y, c_row,
            dh_dir, dm_dir, dg_part, dwf_part, dwm_part,
            N, D, R=R, ADD_DH_DIR=add_dh,
            BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R, num_warps=8, num_stages=1,
        )
        dg = dg_part.sum(0)
        dwf = dwf_part.sum(0).to(w_forget.dtype).contiguous()
        dwm = dwm_part.sum(0).to(w_msg.dtype).contiguous()
        dln = dln_part.sum(0).to(ln_w.dtype)
        return dh_dir, dm_dir, dg, dwf, dwm, dln

    hf, mf = hc.float(), mc.float()
    wfc, wmc = w_forget.float(), w_msg.float()
    fg = torch.tanh(F.linear(gc, wfc))
    mg = torch.tanh(F.linear(gc, wmc))
    y = (1.0 - fg) * hf + mg * mf
    u = y * rstd_y.unsqueeze(-1)
    dout_f = dout.float()
    dln = (dout_f * u).sum(dim=0).to(ln_w.dtype)
    du = dout_f * ln_w.float()
    dy = rstd_y.unsqueeze(-1) * (du - u * (du * u).mean(dim=-1, keepdim=True))
    dh_tile = dy * (1.0 - fg)
    dh_dir = (dh_dir_acc + dh_tile) if dh_dir_acc is not None else dh_tile
    dm_dir = dy * mg
    duf = -dy * hf * (1.0 - fg * fg)
    dum = dy * mf * (1.0 - mg * mg)
    dg = duf @ wfc + dum @ wmc
    dwf = (duf.t() @ gc).to(w_forget.dtype).contiguous()
    dwm = (dum.t() @ gc).to(w_msg.dtype).contiguous()
    return dh_dir, dm_dir, dg, dwf, dwm, dln


@torch.library.custom_op("sr56::msg_gate_ln_fwd", mutates_args=())
def msg_gate_ln_fwd(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = h.shape
    R = w_forget.shape[1]
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    if N == 0:
        return (
            torch.empty((0, D), dtype=out_dtype, device=h.device),
            torch.empty((0, 2 * D), dtype=torch.bfloat16, device=h.device),
            torch.empty((0,), dtype=torch.float32, device=h.device),
            torch.empty((0,), dtype=torch.float32, device=h.device),
            torch.empty((0, R), dtype=torch.float32, device=h.device),
            torch.empty((0,), dtype=torch.float32, device=h.device),
        )
    hc = h.contiguous()
    mc = m.contiguous()
    wd_bf16 = w_down.to(torch.bfloat16).contiguous()
    if _use_triton(hc):
        cat_hm = torch.empty((N, 2 * D), dtype=torch.bfloat16, device=hc.device)
        rstd_h = torch.empty((N,), dtype=torch.float32, device=hc.device)
        rstd_m = torch.empty((N,), dtype=torch.float32, device=hc.device)
        _dual_rmsnorm_bf16_fwd_kernel[(N,)](
            hc, mc, cat_hm, cat_hm, rstd_h, rstd_m, N, D=D, eps=eps,
            BLOCK_D=max(16, triton.next_power_of_2(D)), IS_CAT=True, num_warps=4,
        )
    else:
        nh, rstd_h = _rmsnorm_bf16_py(hc, eps)
        nm, rstd_m = _rmsnorm_bf16_py(mc, eps)
        cat_hm = torch.cat([nh, nm], dim=-1)
    g = F.linear(cat_hm, wd_bf16).float().contiguous()
    out, rstd_y = _blend_ln_fwd_one(hc, mc, g, w_forget, w_msg, ln_w, eps, out_dtype)
    return out, cat_hm, rstd_h, rstd_m, g, rstd_y


@msg_gate_ln_fwd.register_fake
def _(h, m, w_down, w_forget, w_msg, ln_w, eps, out_bf16):
    N, D = h.shape
    R = w_forget.shape[1]
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    return (
        torch.empty((N, D), dtype=out_dtype, device=h.device),
        torch.empty((N, 2 * D), dtype=torch.bfloat16, device=h.device),
        torch.empty((N,), dtype=torch.float32, device=h.device),
        torch.empty((N,), dtype=torch.float32, device=h.device),
        torch.empty((N, R), dtype=torch.float32, device=h.device),
        torch.empty((N,), dtype=torch.float32, device=h.device),
    )


@torch.library.custom_op("sr56::msg_gate_ln_bwd", mutates_args=())
def msg_gate_ln_bwd(
    dout: torch.Tensor,
    h: torch.Tensor,
    m: torch.Tensor,
    cat_hm: torch.Tensor,
    rstd_h: torch.Tensor,
    rstd_m: torch.Tensor,
    g: torch.Tensor,
    rstd_y: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    ln_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = h.shape
    if N == 0:
        return (
            torch.zeros_like(h), torch.zeros_like(m),
            torch.zeros_like(w_down), torch.zeros_like(w_forget), torch.zeros_like(w_msg), torch.zeros_like(ln_w),
        )
    hc, mc, gc = h.contiguous(), m.contiguous(), g.contiguous()
    dh_dir, dm_dir, dg, dwf, dwm, dln = _blend_ln_bwd_one(dout, hc, mc, gc, w_forget, w_msg, ln_w, rstd_y)
    wd_bf16 = w_down.to(torch.bfloat16).contiguous()
    dg_bf16 = dg.to(torch.bfloat16)
    dcat = (dg_bf16 @ wd_bf16).contiguous()
    dw_down = (dg_bf16.t() @ cat_hm).to(w_down.dtype).contiguous()
    if _use_triton(hc):
        dh = torch.empty_like(hc)
        dm = torch.empty_like(mc)
        _dual_rmsnorm_bwd_add_kernel[(N,)](
            dcat, dcat, hc, mc, rstd_h, rstd_m, dh_dir, dm_dir, dh, dm,
            N, D=D, BLOCK_D=max(16, triton.next_power_of_2(D)), IS_CAT=True, num_warps=4,
        )
    else:
        dh = _rmsnorm_bwd_add_py(dcat[:, :D], hc, rstd_h, dh_dir).contiguous()
        dm = _rmsnorm_bwd_add_py(dcat[:, D:], mc, rstd_m, dm_dir).contiguous()
    return dh, dm, dw_down, dwf, dwm, dln.contiguous()


@msg_gate_ln_bwd.register_fake
def _(dout, h, m, cat_hm, rstd_h, rstd_m, g, rstd_y, w_down, w_forget, w_msg, ln_w):
    return (
        torch.empty_like(h), torch.empty_like(m),
        torch.empty_like(w_down), torch.empty_like(w_forget), torch.empty_like(w_msg), torch.empty_like(ln_w),
    )


def _setup_mg_ln(ctx, inputs, output):
    h, m, w_down, w_forget, w_msg, ln_w, _eps, _out_bf16 = inputs
    _out, cat_hm, rstd_h, rstd_m, g, rstd_y = output
    ctx.save_for_backward(h, m, cat_hm, rstd_h, rstd_m, g, rstd_y, w_down, w_forget, w_msg, ln_w)


def _bwd_mg_ln(ctx, *grads):
    dout = grads[0]
    h, m, cat_hm, rstd_h, rstd_m, g, rstd_y, w_down, w_forget, w_msg, ln_w = ctx.saved_tensors
    dh, dm, dwd, dwf, dwm, dln = msg_gate_ln_bwd(
        dout.contiguous(), h, m, cat_hm, rstd_h, rstd_m, g, rstd_y, w_down, w_forget, w_msg, ln_w,
    )
    return dh, dm, dwd, dwf, dwm, dln, None, None


msg_gate_ln_fwd.register_autograd(_bwd_mg_ln, setup_context=_setup_mg_ln)


def msg_gate_rms_norm(
    h: torch.Tensor,
    m: torch.Tensor,
    gate,
    ln_w: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused `rms_norm_f32(gate(h, m), ln_w, eps).to(out_dtype)` without materializing `[N, D]` FP32 gate output."""
    out = msg_gate_ln_fwd(
        h, m, gate.down_proj.weight, gate.forget_gate_proj.weight, gate.message_gate_proj.weight,
        ln_w, float(eps), out_dtype == torch.bfloat16,
    )[0]
    return out.to(out_dtype)


# ---------------------- 3. Shared-h_in Sliding QKV MessageGate + Post-Gate RMSNorm
@torch.library.custom_op("sr56::sliding_qkv_mg_ln_fwd", mutates_args=())
def sliding_qkv_mg_ln_fwd(
    h_in: torch.Tensor,
    qm: torch.Tensor,
    km: torch.Tensor,
    vm: torch.Tensor,
    wq_d: torch.Tensor, wq_f: torch.Tensor, wq_m: torch.Tensor,
    wk_d: torch.Tensor, wk_f: torch.Tensor, wk_m: torch.Tensor,
    wv_d: torch.Tensor, wv_f: torch.Tensor, wv_m: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    out_bf16: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    N, D = h_in.shape
    R = wq_f.shape[1]
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    if N == 0:
        return (
            torch.empty((0, D), dtype=out_dtype, device=h_in.device),
            torch.empty((0, D), dtype=out_dtype, device=h_in.device),
            torch.empty((0, D), dtype=out_dtype, device=h_in.device),
            torch.empty((0, D), dtype=torch.bfloat16, device=h_in.device),
            torch.empty((0, D), dtype=torch.bfloat16, device=h_in.device),
            torch.empty((0, D), dtype=torch.bfloat16, device=h_in.device),
            torch.empty((0, D), dtype=torch.bfloat16, device=h_in.device),
            torch.empty((0,), dtype=torch.float32, device=h_in.device),
            torch.empty((0,), dtype=torch.float32, device=h_in.device),
            torch.empty((0,), dtype=torch.float32, device=h_in.device),
            torch.empty((0,), dtype=torch.float32, device=h_in.device),
            torch.empty((0, R), dtype=torch.float32, device=h_in.device),
            torch.empty((0, R), dtype=torch.float32, device=h_in.device),
            torch.empty((0, R), dtype=torch.float32, device=h_in.device),
            torch.empty((0,), dtype=torch.float32, device=h_in.device),
            torch.empty((0,), dtype=torch.float32, device=h_in.device),
            torch.empty((0,), dtype=torch.float32, device=h_in.device),
        )

    hc = h_in.contiguous()
    qmc, kmc, vmc = qm.contiguous(), km.contiguous(), vm.contiguous()
    if _use_triton(hc):
        BLOCK_D_RN = max(16, triton.next_power_of_2(D))
        nh = torch.empty((N, D), dtype=torch.bfloat16, device=hc.device)
        rstd_h = torch.empty((N,), dtype=torch.float32, device=hc.device)
        _single_rmsnorm_bf16_fwd_kernel[(N,)](hc, nh, rstd_h, N, D=D, eps=eps, BLOCK_D=BLOCK_D_RN, num_warps=4)
        nm_q = torch.empty((N, D), dtype=torch.bfloat16, device=hc.device)
        nm_k = torch.empty((N, D), dtype=torch.bfloat16, device=hc.device)
        rstd_qm = torch.empty((N,), dtype=torch.float32, device=hc.device)
        rstd_km = torch.empty((N,), dtype=torch.float32, device=hc.device)
        _dual_rmsnorm_bf16_fwd_kernel[(N,)](
            qmc, kmc, nm_q, nm_k, rstd_qm, rstd_km, N, D=D, eps=eps, BLOCK_D=BLOCK_D_RN, IS_CAT=False, num_warps=4,
        )
        nm_v = torch.empty((N, D), dtype=torch.bfloat16, device=hc.device)
        rstd_vm = torch.empty((N,), dtype=torch.float32, device=hc.device)
        _single_rmsnorm_bf16_fwd_kernel[(N,)](vmc, nm_v, rstd_vm, N, D=D, eps=eps, BLOCK_D=BLOCK_D_RN, num_warps=4)
    else:
        nh, rstd_h = _rmsnorm_bf16_py(hc, eps)
        nm_q, rstd_qm = _rmsnorm_bf16_py(qmc, eps)
        nm_k, rstd_km = _rmsnorm_bf16_py(kmc, eps)
        nm_v, rstd_vm = _rmsnorm_bf16_py(vmc, eps)

    wq_b, wk_b, wv_b = wq_d.to(torch.bfloat16), wk_d.to(torch.bfloat16), wv_d.to(torch.bfloat16)
    w_h_qkv = torch.cat([wq_b[:, :D], wk_b[:, :D], wv_b[:, :D]], dim=0)
    gh_q, gh_k, gh_v = F.linear(nh, w_h_qkv).float().split(R, dim=-1)
    gq = (gh_q + F.linear(nm_q, wq_b[:, D:]).float()).contiguous()
    gk = (gh_k + F.linear(nm_k, wk_b[:, D:]).float()).contiguous()
    gv = (gh_v + F.linear(nm_v, wv_b[:, D:]).float()).contiguous()

    q_in, rstd_yq = _blend_ln_fwd_one(hc, qmc, gq, wq_f, wq_m, ln_w, eps, out_dtype)
    k_in, rstd_yk = _blend_ln_fwd_one(hc, kmc, gk, wk_f, wk_m, ln_w, eps, out_dtype)
    v_in, rstd_yv = _blend_ln_fwd_one(hc, vmc, gv, wv_f, wv_m, ln_w, eps, out_dtype)
    return (
        q_in, k_in, v_in,
        nh, nm_q, nm_k, nm_v,
        rstd_h, rstd_qm, rstd_km, rstd_vm,
        gq, gk, gv,
        rstd_yq, rstd_yk, rstd_yv,
    )


@sliding_qkv_mg_ln_fwd.register_fake
def _(h_in, qm, km, vm, wq_d, wq_f, wq_m, wk_d, wk_f, wk_m, wv_d, wv_f, wv_m, ln_w, eps, out_bf16):
    N, D = h_in.shape
    R = wq_f.shape[1]
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    eo = lambda: torch.empty((N, D), dtype=out_dtype, device=h_in.device)
    eb = lambda: torch.empty((N, D), dtype=torch.bfloat16, device=h_in.device)
    er = lambda: torch.empty((N,), dtype=torch.float32, device=h_in.device)
    eg = lambda: torch.empty((N, R), dtype=torch.float32, device=h_in.device)
    return eo(), eo(), eo(), eb(), eb(), eb(), eb(), er(), er(), er(), er(), eg(), eg(), eg(), er(), er(), er()


@torch.library.custom_op("sr56::sliding_qkv_mg_ln_bwd", mutates_args=())
def sliding_qkv_mg_ln_bwd(
    dq_in: torch.Tensor, dk_in: torch.Tensor, dv_in: torch.Tensor,
    h_in: torch.Tensor, qm: torch.Tensor, km: torch.Tensor, vm: torch.Tensor,
    nh: torch.Tensor, nm_q: torch.Tensor, nm_k: torch.Tensor, nm_v: torch.Tensor,
    rstd_h: torch.Tensor, rstd_qm: torch.Tensor, rstd_km: torch.Tensor, rstd_vm: torch.Tensor,
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
    rstd_yq: torch.Tensor, rstd_yk: torch.Tensor, rstd_yv: torch.Tensor,
    wq_d: torch.Tensor, wq_f: torch.Tensor, wq_m: torch.Tensor,
    wk_d: torch.Tensor, wk_f: torch.Tensor, wk_m: torch.Tensor,
    wv_d: torch.Tensor, wv_f: torch.Tensor, wv_m: torch.Tensor,
    ln_w: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor,
]:
    N, D = h_in.shape
    if N == 0:
        return (
            torch.zeros_like(h_in), torch.zeros_like(qm), torch.zeros_like(km), torch.zeros_like(vm),
            torch.zeros_like(wq_d), torch.zeros_like(wq_f), torch.zeros_like(wq_m),
            torch.zeros_like(wk_d), torch.zeros_like(wk_f), torch.zeros_like(wk_m),
            torch.zeros_like(wv_d), torch.zeros_like(wv_f), torch.zeros_like(wv_m),
            torch.zeros_like(ln_w),
        )
    hc = h_in.contiguous()
    qmc, kmc, vmc = qm.contiguous(), km.contiguous(), vm.contiguous()

    dh_dir, dqm_dir, dgq, dwq_f, dwq_m, dln_q = _blend_ln_bwd_one(dq_in, hc, qmc, gq, wq_f, wq_m, ln_w, rstd_yq, None)
    dh_dir, dkm_dir, dgk, dwk_f, dwk_m, dln_k = _blend_ln_bwd_one(dk_in, hc, kmc, gk, wk_f, wk_m, ln_w, rstd_yk, dh_dir)
    dh_dir, dvm_dir, dgv, dwv_f, dwv_m, dln_v = _blend_ln_bwd_one(dv_in, hc, vmc, gv, wv_f, wv_m, ln_w, rstd_yv, dh_dir)
    dln_w = (dln_q.float() + dln_k.float() + dln_v.float()).to(ln_w.dtype).contiguous()

    wq_b, wk_b, wv_b = wq_d.to(torch.bfloat16), wk_d.to(torch.bfloat16), wv_d.to(torch.bfloat16)
    dgq_b, dgk_b, dgv_b = dgq.to(torch.bfloat16), dgk.to(torch.bfloat16), dgv.to(torch.bfloat16)

    dg_qkv_b = torch.cat([dgq_b, dgk_b, dgv_b], dim=-1)
    w_h_qkv = torch.cat([wq_b[:, :D], wk_b[:, :D], wv_b[:, :D]], dim=0)
    dnh_total = (dg_qkv_b @ w_h_qkv).contiguous()

    dnm_q = (dgq_b @ wq_b[:, D:]).contiguous()
    dnm_k = (dgk_b @ wk_b[:, D:]).contiguous()
    dnm_v = (dgv_b @ wv_b[:, D:]).contiguous()

    dwq_d = torch.cat([dgq_b.t() @ nh, dgq_b.t() @ nm_q], dim=1).to(wq_d.dtype).contiguous()
    dwk_d = torch.cat([dgk_b.t() @ nh, dgk_b.t() @ nm_k], dim=1).to(wk_d.dtype).contiguous()
    dwv_d = torch.cat([dgv_b.t() @ nh, dgv_b.t() @ nm_v], dim=1).to(wv_d.dtype).contiguous()

    if _use_triton(hc):
        BLOCK_D_RN = max(16, triton.next_power_of_2(D))
        dh_in = torch.empty_like(hc)
        dqm = torch.empty_like(qmc)
        _dual_rmsnorm_bwd_add_kernel[(N,)](
            dnh_total, dnm_q, hc, qmc, rstd_h, rstd_qm, dh_dir, dqm_dir, dh_in, dqm,
            N, D=D, BLOCK_D=BLOCK_D_RN, IS_CAT=False, num_warps=4,
        )
        dkm = torch.empty_like(kmc)
        dvm = torch.empty_like(vmc)
        _dual_rmsnorm_bwd_add_kernel[(N,)](
            dnm_k, dnm_v, kmc, vmc, rstd_km, rstd_vm, dkm_dir, dvm_dir, dkm, dvm,
            N, D=D, BLOCK_D=BLOCK_D_RN, IS_CAT=False, num_warps=4,
        )
    else:
        dh_in = _rmsnorm_bwd_add_py(dnh_total, hc, rstd_h, dh_dir).contiguous()
        dqm = _rmsnorm_bwd_add_py(dnm_q, qmc, rstd_qm, dqm_dir).contiguous()
        dkm = _rmsnorm_bwd_add_py(dnm_k, kmc, rstd_km, dkm_dir).contiguous()
        dvm = _rmsnorm_bwd_add_py(dnm_v, vmc, rstd_vm, dvm_dir).contiguous()

    return (
        dh_in, dqm, dkm, dvm,
        dwq_d, dwq_f, dwq_m,
        dwk_d, dwk_f, dwk_m,
        dwv_d, dwv_f, dwv_m,
        dln_w,
    )


@sliding_qkv_mg_ln_bwd.register_fake
def _(
    dq_in, dk_in, dv_in, h_in, qm, km, vm, nh, nm_q, nm_k, nm_v,
    rstd_h, rstd_qm, rstd_km, rstd_vm, gq, gk, gv, rstd_yq, rstd_yk, rstd_yv,
    wq_d, wq_f, wq_m, wk_d, wk_f, wk_m, wv_d, wv_f, wv_m, ln_w,
):
    return (
        torch.empty_like(h_in), torch.empty_like(qm), torch.empty_like(km), torch.empty_like(vm),
        torch.empty_like(wq_d), torch.empty_like(wq_f), torch.empty_like(wq_m),
        torch.empty_like(wk_d), torch.empty_like(wk_f), torch.empty_like(wk_m),
        torch.empty_like(wv_d), torch.empty_like(wv_f), torch.empty_like(wv_m),
        torch.empty_like(ln_w),
    )


def _setup_qkv_mg_ln(ctx, inputs, output):
    (
        h_in, qm, km, vm,
        wq_d, wq_f, wq_m, wk_d, wk_f, wk_m, wv_d, wv_f, wv_m,
        ln_w, _eps, _out_bf16,
    ) = inputs
    (
        _qi, _ki, _vi, nh, nm_q, nm_k, nm_v,
        rstd_h, rstd_qm, rstd_km, rstd_vm, gq, gk, gv, rstd_yq, rstd_yk, rstd_yv,
    ) = output
    ctx.save_for_backward(
        h_in, qm, km, vm, nh, nm_q, nm_k, nm_v,
        rstd_h, rstd_qm, rstd_km, rstd_vm, gq, gk, gv, rstd_yq, rstd_yk, rstd_yv,
        wq_d, wq_f, wq_m, wk_d, wk_f, wk_m, wv_d, wv_f, wv_m, ln_w,
    )


def _bwd_qkv_mg_ln(ctx, *grads):
    dq_in, dk_in, dv_in = grads[0], grads[1], grads[2]
    saved = ctx.saved_tensors
    out_grads = sliding_qkv_mg_ln_bwd(dq_in.contiguous(), dk_in.contiguous(), dv_in.contiguous(), *saved)
    return (*out_grads, None, None)


sliding_qkv_mg_ln_fwd.register_autograd(_bwd_qkv_mg_ln, setup_context=_setup_qkv_mg_ln)


def sliding_qkv_msg_gate_norm(
    h_in: torch.Tensor,
    qm: torch.Tensor,
    km: torch.Tensor,
    vm: torch.Tensor,
    q_gate,
    k_gate,
    v_gate,
    ln_w: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared-`h_in` sliding Q/K/V `MessageGate` + post-gate `RMSNorm` (`30/48` looped core gates)."""
    q_in, k_in, v_in = sliding_qkv_mg_ln_fwd(
        h_in, qm, km, vm,
        q_gate.down_proj.weight, q_gate.forget_gate_proj.weight, q_gate.message_gate_proj.weight,
        k_gate.down_proj.weight, k_gate.forget_gate_proj.weight, k_gate.message_gate_proj.weight,
        v_gate.down_proj.weight, v_gate.forget_gate_proj.weight, v_gate.message_gate_proj.weight,
        ln_w, float(eps), out_dtype == torch.bfloat16,
    )[:3]
    if out_dtype not in (torch.bfloat16, torch.float32):
        return q_in.to(out_dtype), k_in.to(out_dtype), v_in.to(out_dtype)
    return q_in, k_in, v_in


def _patched_block_forward(M, self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states

    if self.is_sliding:
        h_in = hidden_states if self.attn_res_query is None else M._BLOCK_AR(
            normed_blocks, hidden_states, self.attn_res_query, self.eps,
        )
        if messages is None:
            q_in = k_in = v_in = M.rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
        else:
            qm, km, vm, _mm = messages
            q_in, k_in, v_in = sliding_qkv_msg_gate_norm(
                h_in, qm, km, vm, self.q_msg_gate, self.k_msg_gate, self.v_msg_gate,
                self.input_layernorm, self.eps, dtype,
            )
        q, k, v, rel_states, sinks = M._SLIDE_PRE(
            q_in, k_in, v_in,
            self.q_proj.weight, self.q_scale,
            self.k_proj.weight, self.k_sconv,
            self.v_proj.weight, self.v_sconv,
            self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
            same1, same2, same3,
            self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            getattr(self, "q_sconv", None),
        )
    else:
        if self.attn_res_query is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
        if messages is None:
            q_in = M.rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
        else:
            qm, km, vm, _mm = messages
            q_in = msg_gate_rms_norm(qh, qm, self.q_msg_gate, self.q_input_layernorm, self.eps, dtype)
            k_in = msg_gate_rms_norm(kh, km, self.k_msg_gate, self.k_input_layernorm, self.eps, dtype)
            v_in = msg_gate_rms_norm(vh, vm, self.v_msg_gate, self.v_input_layernorm, self.eps, dtype)
        q, k, v, rel_states, sinks = M._FULL_PRE(
            q_in, k_in, v_in,
            self.q_proj.weight, self.q_scale,
            self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
            self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
            self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
            log_scale, same1, same2, same3,
            self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            getattr(self, "q_sconv", None),
        )

    if M._should_use_triton_attn(q):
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
                         self.post_attn_sconv, same1, same2, same3, getattr(self, "post_attn_scale", None))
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
    m_f32 = M._MLP_POST(
        m_in, self.post_attention_layernorm,
        self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
        self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
        getattr(self, "post_mlp_scale", None),
        getattr(self, "mlp_gate_sconv", None),
        getattr(self, "mlp_up_sconv", None),
    )
    return (residual + m_f32).to(dtype), normed_br


def patch_ckpt(ckpt_mod):
    """Optional helper for `sr-71/d-inkling-ckpt`: route `inkling_ckpt._pre` Q/K/V message gates + RMSNorm here."""
    def _pre_fused(M, blk, hidden_states, normed_blocks, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps,
            )
            if messages is None:
                q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            else:
                qm, km, vm, _mm = messages
                q_in, k_in, v_in = sliding_qkv_msg_gate_norm(
                    h_in, qm, km, vm, blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate,
                    blk.input_layernorm, blk.eps, dtype,
                )
            q, k, v, rel_states, sinks = M._SLIDE_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                getattr(blk, "q_sconv", None),
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is None:
                q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
                k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
                v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
            else:
                qm, km, vm, _mm = messages
                q_in = msg_gate_rms_norm(qh, qm, blk.q_msg_gate, blk.q_input_layernorm, blk.eps, dtype)
                k_in = msg_gate_rms_norm(kh, km, blk.k_msg_gate, blk.k_input_layernorm, blk.eps, dtype)
                v_in = msg_gate_rms_norm(vh, vm, blk.v_msg_gate, blk.v_input_layernorm, blk.eps, dtype)
            q, k, v, rel_states, sinks = M._FULL_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                getattr(blk, "q_sconv", None),
            )
        return q, k, v, rel_states, sinks, q_in

    ckpt_mod._pre = _pre_fused
    return ckpt_mod


def patch(M, fuse_block_qkv: bool = True):
    """Install fused SM90 Triton `MessageGate` (+ shared-QKV & post-gate RMSNorm) on owner `model` module `M`.
    Safe to call either before or after `M.compile_blocks()`."""
    M._msg_gate_fn = msg_gate_fused
    M._MSG_GATE = msg_gate_fused
    orig_compile = getattr(M, "compile_blocks", None)
    if orig_compile is not None and not getattr(orig_compile, "_sr56_wrapped", False):
        def _compile_blocks_wrapped(**kw):
            res = orig_compile(**kw)
            M._MSG_GATE = msg_gate_fused
            return res
        _compile_blocks_wrapped._sr56_wrapped = True
        M.compile_blocks = _compile_blocks_wrapped
    if fuse_block_qkv:
        def _fwd(self, hidden_states, normed_blocks, messages, meta):
            return _patched_block_forward(M, self, hidden_states, normed_blocks, messages, meta)
        M.Block.forward = _fwd
    return M
