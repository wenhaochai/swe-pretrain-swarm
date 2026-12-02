"""Experimental dense sublayer replacements for Inkling 2 Mini (sr-54, #1162ff4).

The public functions target the reference sliding/full attention pre-stages,
attention output and MLP output. Projection weights remain separate parameters.
Packed GEMMs and hand-written backwards must pass the equal-step test before
training use; preservation of parameter shapes does not imply update parity.
See README.md for the scope of compile, numerical and hardware results.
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
_INV_SQRT9 = 1.0 / 3.0

SWIGLU_CFG = (8, 128, 4, 2)      # (BLOCK_N, BLOCK_I, num_warps, num_stages)
SIGMUL_CFG = (8, 128, 4, 2)      # (BLOCK_N, BLOCK_D, num_warps, num_stages)
SCONV_CFG = (16, 64, 4, 2)       # (BLOCK_N, BLOCK_C, num_warps, num_stages)
SCONV_BWD_TILES = 16
QREL_BLOCK_N = 16
KV_BLOCK_N = 16
KV_BWD_TILES = 16
RMS_BWD_PROGS = 256


def _kv_bwd_warps(hd: int, dynamic: bool) -> int:
    # Four warps spill in the dynamic HD=64 backward pass on Hopper.
    return 8 if dynamic and hd >= 64 else 4


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if (t.ndim == 2 and t.stride(-1) == 1) else t.reshape(t.shape[0], -1).contiguous()


def _pad8(n: int) -> int:
    return ((n + 7) // 8) * 8


if _HAS_TRITON:
    @triton.jit
    def _fast_exact_tanh(z):
        az = tl.abs(z)
        e = tl.exp(-2.0 * az)
        mag = (1.0 - e) / (1.0 + e)
        z2 = z * z
        small = z * (1.0 - z2 * (0.3333333432674408 - 0.13333334028720856 * z2))
        return tl.where(az < 2.0e-2, small, tl.where(z >= 0.0, mag, -mag))

    @triton.jit
    def _fast_exact_sigmoid(z):
        az = tl.abs(z)
        e = tl.exp(-az)
        return tl.where(z >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    # ------------------------------------------------------------------ 1. RMSNorm f32 -> bf16 + zero-atomic bwd
    @triton.jit
    def _rms_norm_bf16_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, RSTD_ptr,
        stride_xn, stride_yn,
        N, D, inv_d, eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        cols = tl.arange(0, BLOCK_D)
        mc = cols < D
        xf = tl.load(X_ptr + row.to(tl.int64) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32)
        wf = tl.load(W_ptr + cols, mask=mc, other=0.0).to(tl.float32)
        var = tl.sum(xf * xf, axis=0) * inv_d
        rstd = 1.0 / tl.sqrt(var + eps)
        tl.store(RSTD_ptr + row, rstd)
        y = (xf * rstd) * wf
        tl.store(Y_ptr + row.to(tl.int64) * stride_yn + cols, y.to(Y_ptr.dtype.element_ty), mask=mc)

    @triton.jit
    def _rms_norm_bf16_bwd_kernel(
        DY_ptr, X_ptr, RSTD_ptr, W_ptr,
        DX_ptr, DW_PART_ptr,
        stride_dyn, stride_xn, stride_dxn,
        N, D, inv_d, GRID_G,
        BLOCK_D: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mc = cols < D
        wf = tl.load(W_ptr + cols, mask=mc, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row = pid_g
        while row < N:
            xf = tl.load(X_ptr + row.to(tl.int64) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row.to(tl.int64) * stride_dyn + cols, mask=mc, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row).to(tl.float32)
            x_hat = xf * rstd
            dw_acc += dy * x_hat
            dx_hat = dy * wf
            c = tl.sum(dx_hat * x_hat, axis=0) * inv_d
            dx = rstd * (dx_hat - x_hat * c)
            tl.store(DX_ptr + row.to(tl.int64) * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=mc)
            row += GRID_G

        tl.store(DW_PART_ptr + pid_g.to(tl.int64) * D + cols, dw_acc, mask=mc)

    # ------------------------------------------------------------------ 2. Softcapped SwiGLU fwd + in-place bwd
    @triton.jit
    def _softcap_swiglu_fwd_kernel(
        GU_ptr, ACT_ptr,
        stride_gun, stride_an,
        N, I,
        gate_cap, inv_gc, up_cap, inv_uc,
        BLOCK_N: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_i = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        m = (rows[:, None] < N) & (cols[None, :] < I)

        base_gu = rows[:, None].to(tl.int64) * stride_gun
        g = tl.load(GU_ptr + base_gu + cols[None, :], mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + base_gu + (I + cols[None, :]), mask=m, other=0.0).to(tl.float32)

        tg = _fast_exact_tanh(g * inv_gc)
        gt = tg * gate_cap
        sig = _fast_exact_sigmoid(g)
        tu = _fast_exact_tanh(u * inv_uc)
        ut = tu * up_cap
        act = (gt * sig) * ut
        tl.store(
            ACT_ptr + rows[:, None].to(tl.int64) * stride_an + cols[None, :],
            act.to(ACT_ptr.dtype.element_ty),
            mask=m,
        )

    @triton.jit
    def _softcap_swiglu_bwd_inplace_kernel(
        DACT_ACT_ptr, GU_DGU_ptr,
        stride_dan, stride_gun,
        N, I,
        gate_cap, inv_gc, up_cap, inv_uc,
        WRITE_ACT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_i = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        m = (rows[:, None] < N) & (cols[None, :] < I)

        da_ptrs = DACT_ACT_ptr + rows[:, None].to(tl.int64) * stride_dan + cols[None, :]
        g_ptrs = GU_DGU_ptr + rows[:, None].to(tl.int64) * stride_gun + cols[None, :]
        u_ptrs = GU_DGU_ptr + rows[:, None].to(tl.int64) * stride_gun + (I + cols[None, :])

        da = tl.load(da_ptrs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptrs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptrs, mask=m, other=0.0).to(tl.float32)

        tg = _fast_exact_tanh(g * inv_gc)
        gt = tg * gate_cap
        sig = _fast_exact_sigmoid(g)
        tu = _fast_exact_tanh(u * inv_uc)
        ut = tu * up_cap

        gs = gt * sig
        if WRITE_ACT:
            act = gs * ut
            tl.store(da_ptrs, act.to(DACT_ACT_ptr.dtype.element_ty), mask=m)

        dgs_dg = sig * ((1.0 - tg * tg) + gt * (1.0 - sig))
        dg = (da * ut) * dgs_dg
        du = (da * gs) * (1.0 - tu * tu)
        tl.store(g_ptrs, dg.to(GU_DGU_ptr.dtype.element_ty), mask=m)
        tl.store(u_ptrs, du.to(GU_DGU_ptr.dtype.element_ty), mask=m)

    # ------------------------------------------------------------------ 3. Sigmoid-mul fwd + in-place bwd
    @triton.jit
    def _sigmoid_mul_fwd_kernel(
        A_ptr, GR_ptr, OUT_ptr,
        stride_an, stride_grn, stride_on,
        N, D,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m = (rows[:, None] < N) & (cols[None, :] < D)

        af = tl.load(A_ptr + rows[:, None].to(tl.int64) * stride_an + cols[None, :], mask=m, other=0.0).to(tl.float32)
        gr = tl.load(GR_ptr + rows[:, None].to(tl.int64) * stride_grn + cols[None, :], mask=m, other=0.0).to(tl.float32)
        s = _fast_exact_sigmoid(gr)
        out = af * s
        tl.store(OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out.to(OUT_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _sigmoid_mul_bwd_inplace_kernel(
        DGATED_GATED_ptr, A_ptr, GR_DGR_ptr, DA_ptr,
        stride_dgn, stride_an, stride_grn, stride_dan,
        N, D,
        WRITE_GATED: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m = (rows[:, None] < N) & (cols[None, :] < D)

        dg_ptrs = DGATED_GATED_ptr + rows[:, None].to(tl.int64) * stride_dgn + cols[None, :]
        gr_ptrs = GR_DGR_ptr + rows[:, None].to(tl.int64) * stride_grn + cols[None, :]
        da_ptrs = DA_ptr + rows[:, None].to(tl.int64) * stride_dan + cols[None, :]

        dg = tl.load(dg_ptrs, mask=m, other=0.0).to(tl.float32)
        af = tl.load(A_ptr + rows[:, None].to(tl.int64) * stride_an + cols[None, :], mask=m, other=0.0).to(tl.float32)
        gr = tl.load(gr_ptrs, mask=m, other=0.0).to(tl.float32)

        s = _fast_exact_sigmoid(gr)
        if WRITE_GATED:
            gated = af * s
            tl.store(dg_ptrs, gated.to(DGATED_GATED_ptr.dtype.element_ty), mask=m)
        da = dg * s
        dgr = (dg * af) * (s * (1.0 - s))
        tl.store(da_ptrs, da.to(DA_ptr.dtype.element_ty), mask=m)
        tl.store(gr_ptrs, dgr.to(GR_DGR_ptr.dtype.element_ty), mask=m)

    # ------------------------------------------------------------------ 4. Post-sublayer static_sconv -> fp32
    @triton.jit
    def _static_sconv_to_f32_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_F32_ptr,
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

        xf0 = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
        y = xf0 * w0[None, :]

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + p1[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + p2[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
        x3 = tl.load(X_ptr + p3[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3[None, :]

        # Exact match to static_sconv(x, ...).float(): round to X_ptr element_ty first, then widen to fp32
        out_x = ((y + xf0) * inv_sqrt5).to(X_ptr.dtype.element_ty)
        tl.store(OUT_F32_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out_x.to(tl.float32), mask=mc2)

    @triton.jit
    def _static_sconv_from_f32_bwd_kernel(
        DY_F32_ptr, X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DW_PART_ptr,
        stride_gn, stride_xn, stride_s1, stride_s2, stride_s3, stride_dxn,
        N, C, inv_sqrt5,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C
        x_dt = X_ptr.dtype.element_ty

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

            xm = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
            gm = tl.load(DY_F32_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=mc2, other=0.0).to(x_dt).to(tl.float32) * inv_sqrt5

            dx = gm + gm * w0[None, :]
            dw0 += tl.sum(gm * xm, axis=0)

            v1 = rows + 1 < N
            n1 = tl.minimum(rows + 1, N - 1)
            g1 = tl.load(DY_F32_ptr + n1[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(x_dt).to(tl.float32) * inv_sqrt5
            s1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
            dx = dx + (g1 * w1[None, :]) * s1[:, None]
            dw1 += tl.sum(g1 * (xm * s1[:, None]), axis=0)

            v2 = rows + 2 < N
            n2 = tl.minimum(rows + 2, N - 1)
            g2 = tl.load(DY_F32_ptr + n2[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(x_dt).to(tl.float32) * inv_sqrt5
            s2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
            dx = dx + (g2 * w2[None, :]) * s2[:, None]
            dw2 += tl.sum(g2 * (xm * s2[:, None]), axis=0)

            v3 = rows + 3 < N
            n3 = tl.minimum(rows + 3, N - 1)
            g3 = tl.load(DY_F32_ptr + n3[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(x_dt).to(tl.float32) * inv_sqrt5
            s3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
            dx = dx + (g3 * w3[None, :]) * s3[:, None]
            dw3 += tl.sum(g3 * (xm * s3[:, None]), axis=0)

            tl.store(DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :], dx.to(DX_ptr.dtype.element_ty), mask=mc2)

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DW_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)

    # ------------------------------------------------------------------ 5. Headwise (Q, rel_states, sinks) clip
    @triton.jit
    def _qrel_sink_clip_fwd_kernel(
        PROJ_ptr, QSC_ptr, RSC_ptr, LS_ptr,
        Q_ptr, REL_ptr, SINK_ptr,
        stride_pn, q_off, rel_off, sink_off,
        stride_qn, stride_qh,
        stride_rn, stride_rh,
        stride_sn,
        N, H, qk_clip, rel_clip,
        HAS_LOG_SCALE: tl.constexpr,
        HD: tl.constexpr,
        D_REL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = rows < N
        out_dt = Q_ptr.dtype.element_ty

        if HAS_LOG_SCALE:
            ls = tl.load(LS_ptr + rows, mask=mn, other=1.0).to(tl.float32)[:, None]

        # Q scaled_l2_clip (+ optional log_scale)
        qd = tl.arange(0, HD)
        qsc = tl.load(QSC_ptr + pid_h * HD + qd).to(tl.float32)
        q_raw = tl.load(
            PROJ_ptr + rows[:, None].to(tl.int64) * stride_pn + (q_off + pid_h * HD) + qd[None, :],
            mask=mn[:, None], other=0.0,
        ).to(tl.float32)
        qf = q_raw * qsc[None, :]
        qnorm = tl.sqrt(tl.sum(qf * qf, axis=1, keep_dims=True))
        qfac = tl.minimum(qk_clip / (qnorm + 1.0e-6), 1.0)
        qc = (qf * qfac).to(out_dt)
        if HAS_LOG_SCALE:
            qc = (qc.to(tl.float32) * ls).to(out_dt)
        tl.store(Q_ptr + rows[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + qd[None, :], qc, mask=mn[:, None])

        # rel_states scaled_l2_clip (+ optional log_scale)
        rd = tl.arange(0, D_REL)
        rsc = tl.load(RSC_ptr + pid_h * D_REL + rd).to(tl.float32)
        r_raw = tl.load(
            PROJ_ptr + rows[:, None].to(tl.int64) * stride_pn + (rel_off + pid_h * D_REL) + rd[None, :],
            mask=mn[:, None], other=0.0,
        ).to(tl.float32)
        rf = r_raw * rsc[None, :]
        rnorm = tl.sqrt(tl.sum(rf * rf, axis=1, keep_dims=True))
        rfac = tl.minimum(rel_clip / (rnorm + 1.0e-6), 1.0)
        rc = (rf * rfac).to(out_dt)
        if HAS_LOG_SCALE:
            rc = (rc.to(tl.float32) * ls).to(out_dt)
        tl.store(REL_ptr + rows[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + rd[None, :], rc, mask=mn[:, None])

        # sinks -> fp32
        sk = tl.load(PROJ_ptr + rows.to(tl.int64) * stride_pn + (sink_off + pid_h), mask=mn, other=0.0).to(tl.float32)
        tl.store(SINK_ptr + rows.to(tl.int64) * stride_sn + pid_h, sk, mask=mn)

    @triton.jit
    def _qrel_sink_clip_bwd_kernel(
        PROJ_ptr, DQ_ptr, DREL_ptr, DSINK_ptr,
        QSC_ptr, RSC_ptr, LS_ptr,
        DPROJ_ptr, DQSC_PART_ptr, DRSC_PART_ptr,
        stride_pn, stride_dpn, q_off, rel_off, sink_off,
        stride_dqn, stride_dqh,
        stride_drn, stride_drh,
        stride_dsn,
        N, H, qk_clip, rel_clip, GRID_G,
        HAS_LOG_SCALE: tl.constexpr,
        HD: tl.constexpr,
        D_REL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_h = tl.program_id(1)
        out_dt = DPROJ_ptr.dtype.element_ty

        qd = tl.arange(0, HD)
        rd = tl.arange(0, D_REL)
        qsc = tl.load(QSC_ptr + pid_h * HD + qd).to(tl.float32)
        rsc = tl.load(RSC_ptr + pid_h * D_REL + rd).to(tl.float32)
        dqsc_acc = tl.zeros([HD], dtype=tl.float32)
        drsc_acc = tl.zeros([D_REL], dtype=tl.float32)

        num_tiles = tl.cdiv(N, BLOCK_N)
        tile = pid_g
        while tile < num_tiles:
            rows = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            mn = rows < N
            if HAS_LOG_SCALE:
                ls = tl.load(LS_ptr + rows, mask=mn, other=1.0).to(tl.float32)[:, None]

            # Q bwd
            q_raw = tl.load(
                PROJ_ptr + rows[:, None].to(tl.int64) * stride_pn + (q_off + pid_h * HD) + qd[None, :],
                mask=mn[:, None], other=0.0,
            ).to(tl.float32)
            dq = tl.load(
                DQ_ptr + rows[:, None].to(tl.int64) * stride_dqn + pid_h * stride_dqh + qd[None, :],
                mask=mn[:, None], other=0.0,
            ).to(tl.float32)
            if HAS_LOG_SCALE:
                dq = (dq * ls).to(out_dt).to(tl.float32)
            qf = q_raw * qsc[None, :]
            qnorm = tl.sqrt(tl.sum(qf * qf, axis=1, keep_dims=True))
            qdenom = qnorm + 1.0e-6
            qu = qk_clip / qdenom
            qfac = tl.minimum(qu, 1.0)
            q_dfac = tl.where(qu <= 1.0, tl.sum(dq * qf, axis=1, keep_dims=True) * (-qk_clip / (qdenom * qdenom)), 0.0)
            q_dnorm = tl.where(qnorm > 0.0, q_dfac / qnorm, 0.0)
            dqf = dq * qfac + q_dnorm * qf
            dq_raw = (dqf * qsc[None, :]).to(out_dt)
            dqsc_acc += tl.sum(tl.where(mn[:, None], dqf * q_raw, 0.0), axis=0)
            tl.store(
                DPROJ_ptr + rows[:, None].to(tl.int64) * stride_dpn + (q_off + pid_h * HD) + qd[None, :],
                dq_raw, mask=mn[:, None],
            )

            # rel_states bwd
            r_raw = tl.load(
                PROJ_ptr + rows[:, None].to(tl.int64) * stride_pn + (rel_off + pid_h * D_REL) + rd[None, :],
                mask=mn[:, None], other=0.0,
            ).to(tl.float32)
            dr = tl.load(
                DREL_ptr + rows[:, None].to(tl.int64) * stride_drn + pid_h * stride_drh + rd[None, :],
                mask=mn[:, None], other=0.0,
            ).to(tl.float32)
            if HAS_LOG_SCALE:
                dr = (dr * ls).to(out_dt).to(tl.float32)
            rf = r_raw * rsc[None, :]
            rnorm = tl.sqrt(tl.sum(rf * rf, axis=1, keep_dims=True))
            rdenom = rnorm + 1.0e-6
            ru = rel_clip / rdenom
            rfac = tl.minimum(ru, 1.0)
            r_dfac = tl.where(ru <= 1.0, tl.sum(dr * rf, axis=1, keep_dims=True) * (-rel_clip / (rdenom * rdenom)), 0.0)
            r_dnorm = tl.where(rnorm > 0.0, r_dfac / rnorm, 0.0)
            drf = dr * rfac + r_dnorm * rf
            dr_raw = (drf * rsc[None, :]).to(out_dt)
            drsc_acc += tl.sum(tl.where(mn[:, None], drf * r_raw, 0.0), axis=0)
            tl.store(
                DPROJ_ptr + rows[:, None].to(tl.int64) * stride_dpn + (rel_off + pid_h * D_REL) + rd[None, :],
                dr_raw, mask=mn[:, None],
            )

            # sinks bwd
            dsk = tl.load(DSINK_ptr + rows.to(tl.int64) * stride_dsn + pid_h, mask=mn, other=0.0).to(out_dt)
            tl.store(DPROJ_ptr + rows.to(tl.int64) * stride_dpn + (sink_off + pid_h), dsk, mask=mn)
            tile += GRID_G

        tl.store(DQSC_PART_ptr + (pid_g * H + pid_h) * HD + qd, dqsc_acc)
        tl.store(DRSC_PART_ptr + (pid_g * H + pid_h) * D_REL + rd, drsc_acc)

    # ------------------------------------------------------------------ 6. Dual-KV ShortConv + K clip + V RMSNorm
    @triton.jit
    def _dual_kv_sconv_norm_fwd_kernel(
        KPROJ_ptr, VPROJ_ptr, WK_ptr, WV_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        K_ptr, V_ptr,
        stride_kpn, k_off, k_dyn_off,
        stride_vpn, v_off, v_dyn_off,
        stride_s1, stride_s2, stride_s3,
        stride_kn, stride_kh,
        stride_vn, stride_vh,
        N, KV, qk_clip, eps, inv_hd, sconv_scale,
        IS_DYNAMIC: tl.constexpr,
        HD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.arange(0, HD)
        mn = rows < N
        C = KV * HD
        cols = pid_kv * HD + d
        out_dt = K_ptr.dtype.element_ty

        wk0 = tl.load(WK_ptr + 0 * C + cols).to(tl.float32)[None, :]
        wk1 = tl.load(WK_ptr + 1 * C + cols).to(tl.float32)[None, :]
        wk2 = tl.load(WK_ptr + 2 * C + cols).to(tl.float32)[None, :]
        wk3 = tl.load(WK_ptr + 3 * C + cols).to(tl.float32)[None, :]
        wv0 = tl.load(WV_ptr + 0 * C + cols).to(tl.float32)[None, :]
        wv1 = tl.load(WV_ptr + 1 * C + cols).to(tl.float32)[None, :]
        wv2 = tl.load(WV_ptr + 2 * C + cols).to(tl.float32)[None, :]
        wv3 = tl.load(WV_ptr + 3 * C + cols).to(tl.float32)[None, :]

        if IS_DYNAMIC:
            kp_d = KPROJ_ptr + rows.to(tl.int64) * stride_kpn + (k_dyn_off + pid_kv * 4)
            vp_d = VPROJ_ptr + rows.to(tl.int64) * stride_vpn + (v_dyn_off + pid_kv * 4)
            wk0 = wk0 + tl.load(kp_d + 0, mask=mn, other=0.0).to(tl.float32)[:, None]
            wk1 = wk1 + tl.load(kp_d + 1, mask=mn, other=0.0).to(tl.float32)[:, None]
            wk2 = wk2 + tl.load(kp_d + 2, mask=mn, other=0.0).to(tl.float32)[:, None]
            wk3 = wk3 + tl.load(kp_d + 3, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv0 = wv0 + tl.load(vp_d + 0, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv1 = wv1 + tl.load(vp_d + 1, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv2 = wv2 + tl.load(vp_d + 2, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv3 = wv3 + tl.load(vp_d + 3, mask=mn, other=0.0).to(tl.float32)[:, None]

        k0 = tl.load(KPROJ_ptr + rows[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        v0 = tl.load(VPROJ_ptr + rows[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        yk = k0 * wk0
        yv = v0 * wv0

        m1 = mn & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=m1, other=0.0).to(tl.float32)[:, None]
        k1 = tl.load(KPROJ_ptr + p1[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=m1[:, None], other=0.0).to(tl.float32) * s1
        v1 = tl.load(VPROJ_ptr + p1[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=m1[:, None], other=0.0).to(tl.float32) * s1
        yk = yk + k1 * wk1
        yv = yv + v1 * wv1

        m2 = mn & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=m2, other=0.0).to(tl.float32)[:, None]
        k2 = tl.load(KPROJ_ptr + p2[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=m2[:, None], other=0.0).to(tl.float32) * s2
        v2 = tl.load(VPROJ_ptr + p2[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=m2[:, None], other=0.0).to(tl.float32) * s2
        yk = yk + k2 * wk2
        yv = yv + v2 * wv2

        m3 = mn & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=m3, other=0.0).to(tl.float32)[:, None]
        k3 = tl.load(KPROJ_ptr + p3[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=m3[:, None], other=0.0).to(tl.float32) * s3
        v3 = tl.load(VPROJ_ptr + p3[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=m3[:, None], other=0.0).to(tl.float32) * s3
        yk = yk + k3 * wk3
        yv = yv + v3 * wv3

        # Exact BF16 intermediate rounding of sconv output before clip / unweighted_rms_norm
        kc = ((yk + k0) * sconv_scale).to(out_dt).to(tl.float32)
        vc = ((yv + v0) * sconv_scale).to(out_dt).to(tl.float32)

        knorm = tl.sqrt(tl.sum(kc * kc, axis=1, keep_dims=True))
        kfac = tl.minimum(qk_clip / (knorm + 1.0e-6), 1.0)
        k_out = (kc * kfac).to(out_dt)

        vrstd = 1.0 / tl.sqrt(tl.sum(vc * vc, axis=1, keep_dims=True) * inv_hd + eps)
        v_out = (vc * vrstd).to(out_dt)

        tl.store(K_ptr + rows[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + d[None, :], k_out, mask=mn[:, None])
        tl.store(V_ptr + rows[:, None].to(tl.int64) * stride_vn + pid_kv * stride_vh + d[None, :], v_out, mask=mn[:, None])

    @triton.jit
    def _dual_kv_norm_bwd_recompute_kernel(
        KPROJ_ptr, VPROJ_ptr, WK_ptr, WV_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        DK_ptr, DV_ptr,
        DKC_ptr, DVC_ptr,
        DKPROJ_ptr, DVPROJ_ptr,
        stride_kpn, k_off, k_dyn_off,
        stride_vpn, v_off, v_dyn_off,
        stride_s1, stride_s2, stride_s3,
        stride_dkn, stride_dkh,
        stride_dvn, stride_dvh,
        stride_dkcn,
        stride_dkpn, stride_dvpn,
        N, KV, qk_clip, eps, inv_hd, sconv_scale,
        IS_DYNAMIC: tl.constexpr,
        HD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.arange(0, HD)
        mn = rows < N
        C = KV * HD
        cols = pid_kv * HD + d
        out_dt = DKC_ptr.dtype.element_ty

        wk0 = tl.load(WK_ptr + 0 * C + cols).to(tl.float32)[None, :]
        wk1 = tl.load(WK_ptr + 1 * C + cols).to(tl.float32)[None, :]
        wk2 = tl.load(WK_ptr + 2 * C + cols).to(tl.float32)[None, :]
        wk3 = tl.load(WK_ptr + 3 * C + cols).to(tl.float32)[None, :]
        wv0 = tl.load(WV_ptr + 0 * C + cols).to(tl.float32)[None, :]
        wv1 = tl.load(WV_ptr + 1 * C + cols).to(tl.float32)[None, :]
        wv2 = tl.load(WV_ptr + 2 * C + cols).to(tl.float32)[None, :]
        wv3 = tl.load(WV_ptr + 3 * C + cols).to(tl.float32)[None, :]

        if IS_DYNAMIC:
            kp_d = KPROJ_ptr + rows.to(tl.int64) * stride_kpn + (k_dyn_off + pid_kv * 4)
            vp_d = VPROJ_ptr + rows.to(tl.int64) * stride_vpn + (v_dyn_off + pid_kv * 4)
            wk0 = wk0 + tl.load(kp_d + 0, mask=mn, other=0.0).to(tl.float32)[:, None]
            wk1 = wk1 + tl.load(kp_d + 1, mask=mn, other=0.0).to(tl.float32)[:, None]
            wk2 = wk2 + tl.load(kp_d + 2, mask=mn, other=0.0).to(tl.float32)[:, None]
            wk3 = wk3 + tl.load(kp_d + 3, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv0 = wv0 + tl.load(vp_d + 0, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv1 = wv1 + tl.load(vp_d + 1, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv2 = wv2 + tl.load(vp_d + 2, mask=mn, other=0.0).to(tl.float32)[:, None]
            wv3 = wv3 + tl.load(vp_d + 3, mask=mn, other=0.0).to(tl.float32)[:, None]

        k0 = tl.load(KPROJ_ptr + rows[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        v0 = tl.load(VPROJ_ptr + rows[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        yk = k0 * wk0
        yv = v0 * wv0

        m1 = mn & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=m1, other=0.0).to(tl.float32)[:, None]
        k1 = tl.load(KPROJ_ptr + p1[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=m1[:, None], other=0.0).to(tl.float32) * s1
        v1 = tl.load(VPROJ_ptr + p1[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=m1[:, None], other=0.0).to(tl.float32) * s1
        yk = yk + k1 * wk1
        yv = yv + v1 * wv1

        m2 = mn & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=m2, other=0.0).to(tl.float32)[:, None]
        k2 = tl.load(KPROJ_ptr + p2[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=m2[:, None], other=0.0).to(tl.float32) * s2
        v2 = tl.load(VPROJ_ptr + p2[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=m2[:, None], other=0.0).to(tl.float32) * s2
        yk = yk + k2 * wk2
        yv = yv + v2 * wv2

        m3 = mn & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=m3, other=0.0).to(tl.float32)[:, None]
        k3 = tl.load(KPROJ_ptr + p3[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=m3[:, None], other=0.0).to(tl.float32) * s3
        v3 = tl.load(VPROJ_ptr + p3[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=m3[:, None], other=0.0).to(tl.float32) * s3
        yk = yk + k3 * wk3
        yv = yv + v3 * wv3

        kc = ((yk + k0) * sconv_scale).to(out_dt).to(tl.float32)
        vc = ((yv + v0) * sconv_scale).to(out_dt).to(tl.float32)

        dk = tl.load(DK_ptr + rows[:, None].to(tl.int64) * stride_dkn + pid_kv * stride_dkh + d[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        dv = tl.load(DV_ptr + rows[:, None].to(tl.int64) * stride_dvn + pid_kv * stride_dvh + d[None, :], mask=mn[:, None], other=0.0).to(tl.float32)

        # l2_clip bwd -> dkc
        knorm = tl.sqrt(tl.sum(kc * kc, axis=1, keep_dims=True))
        kdenom = knorm + 1.0e-6
        ku = qk_clip / kdenom
        kfac = tl.minimum(ku, 1.0)
        k_dfac = tl.where(ku <= 1.0, tl.sum(dk * kc, axis=1, keep_dims=True) * (-qk_clip / (kdenom * kdenom)), 0.0)
        k_dnorm = tl.where(knorm > 0.0, k_dfac / knorm, 0.0)
        dkc = (dk * kfac + k_dnorm * kc).to(out_dt)

        # unweighted_rms_norm bwd -> dvc
        vrstd = 1.0 / tl.sqrt(tl.sum(vc * vc, axis=1, keep_dims=True) * inv_hd + eps)
        vhat = vc * vrstd
        dvc = (vrstd * (dv - vhat * (tl.sum(dv * vhat, axis=1, keep_dims=True) * inv_hd))).to(out_dt)

        tl.store(DKC_ptr + rows[:, None].to(tl.int64) * stride_dkcn + cols[None, :], dkc, mask=mn[:, None])
        tl.store(DVC_ptr + rows[:, None].to(tl.int64) * stride_dkcn + cols[None, :], dvc, mask=mn[:, None])

        if IS_DYNAMIC:
            gmk = dkc.to(tl.float32) * sconv_scale
            gmv = dvc.to(tl.float32) * sconv_scale
            dkd = DKPROJ_ptr + rows.to(tl.int64) * stride_dkpn + (k_dyn_off + pid_kv * 4)
            dvd = DVPROJ_ptr + rows.to(tl.int64) * stride_dvpn + (v_dyn_off + pid_kv * 4)
            tl.store(dkd + 0, tl.sum(gmk * k0, axis=1).to(out_dt), mask=mn)
            tl.store(dkd + 1, tl.sum(gmk * k1, axis=1).to(out_dt), mask=mn)
            tl.store(dkd + 2, tl.sum(gmk * k2, axis=1).to(out_dt), mask=mn)
            tl.store(dkd + 3, tl.sum(gmk * k3, axis=1).to(out_dt), mask=mn)
            tl.store(dvd + 0, tl.sum(gmv * v0, axis=1).to(out_dt), mask=mn)
            tl.store(dvd + 1, tl.sum(gmv * v1, axis=1).to(out_dt), mask=mn)
            tl.store(dvd + 2, tl.sum(gmv * v2, axis=1).to(out_dt), mask=mn)
            tl.store(dvd + 3, tl.sum(gmv * v3, axis=1).to(out_dt), mask=mn)

    @triton.jit
    def _dual_kv_sconv_bwd_kernel(
        DKC_ptr, DVC_ptr,
        KPROJ_ptr, VPROJ_ptr, WK_ptr, WV_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        DKPROJ_ptr, DVPROJ_ptr, DWK_PART_ptr, DWV_PART_ptr,
        stride_dkcn,
        stride_kpn, k_off, k_dyn_off,
        stride_vpn, v_off, v_dyn_off,
        stride_s1, stride_s2, stride_s3,
        stride_dkpn, stride_dvpn,
        N, KV, sconv_scale,
        IS_DYNAMIC: tl.constexpr,
        HD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_kv = tl.program_id(1)
        d = tl.arange(0, HD)
        C = KV * HD
        cols = pid_kv * HD + d
        out_dt = DKPROJ_ptr.dtype.element_ty

        wk0_s = tl.load(WK_ptr + 0 * C + cols).to(tl.float32)
        wk1_s = tl.load(WK_ptr + 1 * C + cols).to(tl.float32)
        wk2_s = tl.load(WK_ptr + 2 * C + cols).to(tl.float32)
        wk3_s = tl.load(WK_ptr + 3 * C + cols).to(tl.float32)
        wv0_s = tl.load(WV_ptr + 0 * C + cols).to(tl.float32)
        wv1_s = tl.load(WV_ptr + 1 * C + cols).to(tl.float32)
        wv2_s = tl.load(WV_ptr + 2 * C + cols).to(tl.float32)
        wv3_s = tl.load(WV_ptr + 3 * C + cols).to(tl.float32)

        dwk0 = tl.zeros([HD], dtype=tl.float32)
        dwk1 = tl.zeros([HD], dtype=tl.float32)
        dwk2 = tl.zeros([HD], dtype=tl.float32)
        dwk3 = tl.zeros([HD], dtype=tl.float32)
        dwv0 = tl.zeros([HD], dtype=tl.float32)
        dwv1 = tl.zeros([HD], dtype=tl.float32)
        dwv2 = tl.zeros([HD], dtype=tl.float32)
        dwv3 = tl.zeros([HD], dtype=tl.float32)

        for tile in tl.range(0, TILES, loop_unroll_factor=1):
            rows = (pid_g * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            mn = rows < N

            km = tl.load(KPROJ_ptr + rows[:, None].to(tl.int64) * stride_kpn + k_off + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            vm = tl.load(VPROJ_ptr + rows[:, None].to(tl.int64) * stride_vpn + v_off + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            gmk0 = tl.load(DKC_ptr + rows[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32) * sconv_scale
            gmv0 = tl.load(DVC_ptr + rows[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=mn[:, None], other=0.0).to(tl.float32) * sconv_scale

            wk0 = wk0_s[None, :]
            wv0 = wv0_s[None, :]
            if IS_DYNAMIC:
                wk0 = wk0 + tl.load(KPROJ_ptr + rows.to(tl.int64) * stride_kpn + (k_dyn_off + pid_kv * 4 + 0), mask=mn, other=0.0).to(tl.float32)[:, None]
                wv0 = wv0 + tl.load(VPROJ_ptr + rows.to(tl.int64) * stride_vpn + (v_dyn_off + pid_kv * 4 + 0), mask=mn, other=0.0).to(tl.float32)[:, None]
            dk_acc = gmk0 + gmk0 * wk0
            dv_acc = gmv0 + gmv0 * wv0
            dwk0 += tl.sum(gmk0 * km, axis=0)
            dwv0 += tl.sum(gmv0 * vm, axis=0)

            f1 = rows + 1 < N
            n1 = tl.minimum(rows + 1, N - 1)
            s1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=f1, other=0.0).to(tl.float32)[:, None]
            gmk1 = tl.load(DKC_ptr + n1[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=f1[:, None], other=0.0).to(tl.float32) * sconv_scale
            gmv1 = tl.load(DVC_ptr + n1[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=f1[:, None], other=0.0).to(tl.float32) * sconv_scale
            wk1 = wk1_s[None, :]
            wv1 = wv1_s[None, :]
            if IS_DYNAMIC:
                wk1 = wk1 + tl.load(KPROJ_ptr + n1.to(tl.int64) * stride_kpn + (k_dyn_off + pid_kv * 4 + 1), mask=f1, other=0.0).to(tl.float32)[:, None]
                wv1 = wv1 + tl.load(VPROJ_ptr + n1.to(tl.int64) * stride_vpn + (v_dyn_off + pid_kv * 4 + 1), mask=f1, other=0.0).to(tl.float32)[:, None]
            dk_acc += (gmk1 * wk1) * s1
            dv_acc += (gmv1 * wv1) * s1
            dwk1 += tl.sum(gmk1 * (km * s1), axis=0)
            dwv1 += tl.sum(gmv1 * (vm * s1), axis=0)

            f2 = rows + 2 < N
            n2 = tl.minimum(rows + 2, N - 1)
            s2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=f2, other=0.0).to(tl.float32)[:, None]
            gmk2 = tl.load(DKC_ptr + n2[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=f2[:, None], other=0.0).to(tl.float32) * sconv_scale
            gmv2 = tl.load(DVC_ptr + n2[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=f2[:, None], other=0.0).to(tl.float32) * sconv_scale
            wk2 = wk2_s[None, :]
            wv2 = wv2_s[None, :]
            if IS_DYNAMIC:
                wk2 = wk2 + tl.load(KPROJ_ptr + n2.to(tl.int64) * stride_kpn + (k_dyn_off + pid_kv * 4 + 2), mask=f2, other=0.0).to(tl.float32)[:, None]
                wv2 = wv2 + tl.load(VPROJ_ptr + n2.to(tl.int64) * stride_vpn + (v_dyn_off + pid_kv * 4 + 2), mask=f2, other=0.0).to(tl.float32)[:, None]
            dk_acc += (gmk2 * wk2) * s2
            dv_acc += (gmv2 * wv2) * s2
            dwk2 += tl.sum(gmk2 * (km * s2), axis=0)
            dwv2 += tl.sum(gmv2 * (vm * s2), axis=0)

            f3 = rows + 3 < N
            n3 = tl.minimum(rows + 3, N - 1)
            s3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=f3, other=0.0).to(tl.float32)[:, None]
            gmk3 = tl.load(DKC_ptr + n3[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=f3[:, None], other=0.0).to(tl.float32) * sconv_scale
            gmv3 = tl.load(DVC_ptr + n3[:, None].to(tl.int64) * stride_dkcn + cols[None, :], mask=f3[:, None], other=0.0).to(tl.float32) * sconv_scale
            wk3 = wk3_s[None, :]
            wv3 = wv3_s[None, :]
            if IS_DYNAMIC:
                wk3 = wk3 + tl.load(KPROJ_ptr + n3.to(tl.int64) * stride_kpn + (k_dyn_off + pid_kv * 4 + 3), mask=f3, other=0.0).to(tl.float32)[:, None]
                wv3 = wv3 + tl.load(VPROJ_ptr + n3.to(tl.int64) * stride_vpn + (v_dyn_off + pid_kv * 4 + 3), mask=f3, other=0.0).to(tl.float32)[:, None]
            dk_acc += (gmk3 * wk3) * s3
            dv_acc += (gmv3 * wv3) * s3
            dwk3 += tl.sum(gmk3 * (km * s3), axis=0)
            dwv3 += tl.sum(gmv3 * (vm * s3), axis=0)

            tl.store(DKPROJ_ptr + rows[:, None].to(tl.int64) * stride_dkpn + k_off + cols[None, :], dk_acc.to(out_dt), mask=mn[:, None])
            tl.store(DVPROJ_ptr + rows[:, None].to(tl.int64) * stride_dvpn + v_off + cols[None, :], dv_acc.to(out_dt), mask=mn[:, None])

        base_dw = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DWK_PART_ptr + base_dw + 0 * C, dwk0)
        tl.store(DWK_PART_ptr + base_dw + 1 * C, dwk1)
        tl.store(DWK_PART_ptr + base_dw + 2 * C, dwk2)
        tl.store(DWK_PART_ptr + base_dw + 3 * C, dwk3)
        tl.store(DWV_PART_ptr + base_dw + 0 * C, dwv0)
        tl.store(DWV_PART_ptr + base_dw + 1 * C, dwv1)
        tl.store(DWV_PART_ptr + base_dw + 2 * C, dwv2)
        tl.store(DWV_PART_ptr + base_dw + 3 * C, dwv3)


# --------------------------------------------------------------------------------------------- Python launchers & CPU exact
def _safe_mask_ptr(m: torch.Tensor, fallback_f32: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback_f32, 0
    return m, m.stride(0)


def _rms_norm_bf16_fwd(x: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = _prep_2d(x)
    N, D = x2.shape
    if N == 0 or D == 0:
        return x2.to(out_dtype), torch.empty((N,), device=x.device, dtype=torch.float32)
    if _use_triton(x2) and D <= 2048:
        wc = w.float().contiguous()
        y = torch.empty((N, D), device=x2.device, dtype=out_dtype)
        rstd = torch.empty((N,), device=x2.device, dtype=torch.float32)
        bd = max(16, triton.next_power_of_2(D))
        nw = 4 if bd <= 512 else 8
        _rms_norm_bf16_fwd_kernel[(N,)](
            x2, wc, y, rstd,
            x2.stride(0), y.stride(0),
            N, D, 1.0 / float(D), float(eps),
            BLOCK_D=bd, num_warps=nw, num_stages=1,
        )
        return y, rstd
    xf = x2.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1) + float(eps))
    y = ((xf * rstd.unsqueeze(-1)) * w.float()).to(out_dtype)
    return y, rstd


def _rms_norm_bf16_bwd(
    dy: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dy2 = _prep_2d(dy)
    x2 = _prep_2d(x)
    N, D = x2.shape
    if N == 0 or D == 0:
        return torch.zeros_like(x), torch.zeros_like(w)
    if _use_triton(x2) and D <= 2048:
        wc = w.float().contiguous()
        dx = torch.empty_like(x2)
        grid_g = min(N, RMS_BWD_PROGS)
        dw_part = torch.empty((grid_g, D), device=x2.device, dtype=torch.float32)
        bd = max(16, triton.next_power_of_2(D))
        nw = 4 if bd <= 512 else 8
        _rms_norm_bf16_bwd_kernel[(grid_g,)](
            dy2, x2, rstd, wc, dx, dw_part,
            dy2.stride(0), x2.stride(0), dx.stride(0),
            N, D, 1.0 / float(D), grid_g,
            BLOCK_D=bd, num_warps=nw, num_stages=1,
        )
        dw = dw_part.sum(dim=0).view_as(w).to(w.dtype)
        return dx.view_as(x), dw
    xf = x2.float()
    dyf = dy2.float()
    wf = w.float()
    x_hat = xf * rstd.unsqueeze(-1)
    dw = (dyf * x_hat).sum(dim=0).view_as(w).to(w.dtype)
    dx_hat = dyf * wf
    c = (dx_hat * x_hat).mean(dim=-1, keepdim=True)
    dx = (rstd.unsqueeze(-1) * (dx_hat - x_hat * c)).to(x.dtype)
    return dx.view_as(x), dw


def _softcap_swiglu_fwd(gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    N, two_I = gu.shape
    I = two_I // 2
    if N == 0 or I == 0:
        return gu.new_empty((N, I))
    if _use_triton(gu):
        act = torch.empty((N, I), device=gu.device, dtype=gu.dtype)
        bn, bi, nw, ns = SWIGLU_CFG
        grid = (triton.cdiv(N, bn), triton.cdiv(I, bi))
        _softcap_swiglu_fwd_kernel[grid](
            gu, act,
            gu.stride(0), act.stride(0),
            N, I,
            float(gate_cap), 1.0 / float(gate_cap), float(up_cap), 1.0 / float(up_cap),
            BLOCK_N=bn, BLOCK_I=bi, num_warps=nw, num_stages=ns,
        )
        return act
    gf = gu[:, :I].float()
    uf = gu[:, I:].float()
    gt = torch.tanh(gf * (1.0 / float(gate_cap))) * float(gate_cap)
    ut = torch.tanh(uf * (1.0 / float(up_cap))) * float(up_cap)
    return ((gt * torch.sigmoid(gf)) * ut).to(gu.dtype)


def _softcap_swiglu_bwd_inplace(
    dact_and_act: torch.Tensor, gu_and_dgu: torch.Tensor, gate_cap: float, up_cap: float, write_act: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, I = dact_and_act.shape
    if N == 0 or I == 0:
        return dact_and_act, gu_and_dgu
    if _use_triton(gu_and_dgu):
        bn, bi, nw, ns = SWIGLU_CFG
        grid = (triton.cdiv(N, bn), triton.cdiv(I, bi))
        _softcap_swiglu_bwd_inplace_kernel[grid](
            dact_and_act, gu_and_dgu,
            dact_and_act.stride(0), gu_and_dgu.stride(0),
            N, I,
            float(gate_cap), 1.0 / float(gate_cap), float(up_cap), 1.0 / float(up_cap),
            WRITE_ACT=write_act,
            BLOCK_N=bn, BLOCK_I=bi, num_warps=nw, num_stages=ns,
        )
        return dact_and_act, gu_and_dgu
    da = dact_and_act.float()
    gf = gu_and_dgu[:, :I].float()
    uf = gu_and_dgu[:, I:].float()
    tg = torch.tanh(gf * (1.0 / float(gate_cap)))
    gt = tg * float(gate_cap)
    sig = torch.sigmoid(gf)
    tu = torch.tanh(uf * (1.0 / float(up_cap)))
    ut = tu * float(up_cap)
    gs = gt * sig
    if write_act:
        dact_and_act.copy_((gs * ut).to(dact_and_act.dtype))
    dg = (da * ut) * (sig * ((1.0 - tg * tg) + gt * (1.0 - sig)))
    du = (da * gs) * (1.0 - tu * tu)
    gu_and_dgu[:, :I].copy_(dg.to(gu_and_dgu.dtype))
    gu_and_dgu[:, I:].copy_(du.to(gu_and_dgu.dtype))
    return dact_and_act, gu_and_dgu


def _sigmoid_mul_fwd(a_flat: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
    N, D = a_flat.shape
    if N == 0 or D == 0:
        return a_flat.clone()
    if _use_triton(a_flat):
        out = torch.empty_like(a_flat)
        bn, bd, nw, ns = SIGMUL_CFG
        grid = (triton.cdiv(N, bn), triton.cdiv(D, bd))
        _sigmoid_mul_fwd_kernel[grid](
            a_flat, gate_raw, out,
            a_flat.stride(0), gate_raw.stride(0), out.stride(0),
            N, D,
            BLOCK_N=bn, BLOCK_D=bd, num_warps=nw, num_stages=ns,
        )
        return out
    return (a_flat.float() * torch.sigmoid(gate_raw.float())).to(a_flat.dtype)


def _sigmoid_mul_bwd_inplace(
    dgated_and_gated: torch.Tensor, a_flat: torch.Tensor, gate_raw_and_dgr: torch.Tensor, write_gated: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = a_flat.shape
    da = torch.empty_like(a_flat)
    if N == 0 or D == 0:
        return da, dgated_and_gated, gate_raw_and_dgr
    if _use_triton(a_flat):
        bn, bd, nw, ns = SIGMUL_CFG
        grid = (triton.cdiv(N, bn), triton.cdiv(D, bd))
        _sigmoid_mul_bwd_inplace_kernel[grid](
            dgated_and_gated, a_flat, gate_raw_and_dgr, da,
            dgated_and_gated.stride(0), a_flat.stride(0), gate_raw_and_dgr.stride(0), da.stride(0),
            N, D,
            WRITE_GATED=write_gated,
            BLOCK_N=bn, BLOCK_D=bd, num_warps=nw, num_stages=ns,
        )
        return da, dgated_and_gated, gate_raw_and_dgr
    dg = dgated_and_gated.float()
    af = a_flat.float()
    s = torch.sigmoid(gate_raw_and_dgr.float())
    if write_gated:
        dgated_and_gated.copy_((af * s).to(dgated_and_gated.dtype))
    da.copy_((dg * s).to(da.dtype))
    gate_raw_and_dgr.copy_(((dg * af) * (s * (1.0 - s))).to(gate_raw_and_dgr.dtype))
    return da, dgated_and_gated, gate_raw_and_dgr


def _static_sconv_to_f32_fwd(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> torch.Tensor:
    x2 = _prep_2d(x)
    N, C = x2.shape
    if N == 0 or C == 0:
        return x2.float()
    if _use_triton(x2):
        wc = w3.float().reshape(4, C).contiguous()
        out = torch.empty((N, C), device=x2.device, dtype=torch.float32)
        s1_p, st1 = _safe_mask_ptr(same1, wc)
        s2_p, st2 = _safe_mask_ptr(same2, wc)
        s3_p, st3 = _safe_mask_ptr(same3, wc)
        bn, bc, nw, ns = SCONV_CFG
        grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
        _static_sconv_to_f32_fwd_kernel[grid](
            x2, wc, s1_p, s2_p, s3_p, out,
            x2.stride(0), st1, st2, st3, out.stride(0),
            N, C, _INV_SQRT5,
            BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
        )
        return out
    xf = x2.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if N > 1:
        y[1:] = y[1:] + (xf[:-1] * same1) * wf[1]
    if N > 2:
        y[2:] = y[2:] + (xf[:-2] * same2) * wf[2]
    if N > 3:
        y[3:] = y[3:] + (xf[:-3] * same3) * wf[3]
    return ((y + xf) * _INV_SQRT5).to(x2.dtype).float()


def _static_sconv_from_f32_bwd(
    dy_f32: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dy2 = _prep_2d(dy_f32)
    x2 = _prep_2d(x)
    N, C = x2.shape
    if N == 0 or C == 0:
        return torch.zeros_like(x2), torch.zeros_like(w3)
    if _use_triton(x2):
        wc = w3.float().reshape(4, C).contiguous()
        dx = torch.empty_like(x2)
        s1_p, st1 = _safe_mask_ptr(same1, wc)
        s2_p, st2 = _safe_mask_ptr(same2, wc)
        s3_p, st3 = _safe_mask_ptr(same3, wc)
        bn, bc, nw, ns = SCONV_CFG
        rows_per_prog = bn * SCONV_BWD_TILES
        grid_g = triton.cdiv(N, rows_per_prog)
        grid_c = triton.cdiv(C, bc)
        dw_part = torch.empty((grid_g, 4, C), device=x2.device, dtype=torch.float32)
        _static_sconv_from_f32_bwd_kernel[(grid_g, grid_c)](
            dy2, x2, wc, s1_p, s2_p, s3_p, dx, dw_part,
            dy2.stride(0), x2.stride(0), st1, st2, st3, dx.stride(0),
            N, C, _INV_SQRT5,
            BLOCK_N=bn, BLOCK_C=bc, TILES=SCONV_BWD_TILES,
            num_warps=nw, num_stages=ns,
        )
        dw = dw_part.sum(dim=0).view_as(w3).to(w3.dtype)
        return dx, dw
    xf = x2.float()
    wf = w3.squeeze(1).float()
    g = dy2.to(x2.dtype).float() * _INV_SQRT5
    dx = g + g * wf[0]
    dw = torch.empty((4, C), dtype=torch.float32, device=x2.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] = dx[:-lag] + (g[lag:] * wf[lag]) * same
            dw[lag] = (g[lag:] * (xf[:-lag] * same)).sum(dim=0)
        else:
            dw[lag].zero_()
    return dx.to(x2.dtype), dw.view_as(w3).to(w3.dtype)


def _qrel_sink_clip_fwd(
    proj: torch.Tensor, q_off: int, rel_off: int, sink_off: int,
    q_scale: torch.Tensor, rel_scale: torch.Tensor, log_scale: torch.Tensor | None,
    H: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = proj.shape[0]
    q = torch.empty((N, H, hd), device=proj.device, dtype=out_dtype)
    rel = torch.empty((N, H, d_rel), device=proj.device, dtype=out_dtype)
    sinks = torch.empty((N, H), device=proj.device, dtype=torch.float32)
    if N == 0:
        return q, rel, sinks
    use_ls = log_scale is not None
    pow2_ok = ((hd & (hd - 1)) == 0) and ((d_rel & (d_rel - 1)) == 0) and hd <= 256 and d_rel <= 128
    if _use_triton(proj) and pow2_ok:
        qsc = q_scale.float().contiguous()
        rsc = rel_scale.float().contiguous()
        ls_p = log_scale.contiguous() if use_ls else qsc
        grid = (triton.cdiv(N, QREL_BLOCK_N), H)
        _qrel_sink_clip_fwd_kernel[grid](
            proj, qsc, rsc, ls_p,
            q, rel, sinks,
            proj.stride(0), q_off, rel_off, sink_off,
            q.stride(0), q.stride(1),
            rel.stride(0), rel.stride(1),
            sinks.stride(0),
            N, H, float(qk_clip), float(rel_clip),
            HAS_LOG_SCALE=use_ls, HD=hd, D_REL=d_rel, BLOCK_N=QREL_BLOCK_N,
            num_warps=4, num_stages=1,
        )
        return q, rel, sinks
    qf = proj[:, q_off:q_off + H * hd].view(N, H, hd).float() * q_scale.view(H, hd).float()
    qn = torch.linalg.vector_norm(qf, dim=-1, keepdim=True)
    qc = (qf * (float(qk_clip) / (qn + 1e-6)).clamp(max=1.0)).to(out_dtype)
    rf = proj[:, rel_off:rel_off + H * d_rel].view(N, H, d_rel).float() * rel_scale.view(H, d_rel).float()
    rn = torch.linalg.vector_norm(rf, dim=-1, keepdim=True)
    rc = (rf * (float(rel_clip) / (rn + 1e-6)).clamp(max=1.0)).to(out_dtype)
    if use_ls:
        ls = log_scale[:, None, None].float()
        qc = (qc.float() * ls).to(out_dtype)
        rc = (rc.float() * ls).to(out_dtype)
    sinks.copy_(proj[:, sink_off:sink_off + H].float())
    q.copy_(qc)
    rel.copy_(rc)
    return q, rel, sinks


def _qrel_sink_clip_bwd(
    proj: torch.Tensor, dq: torch.Tensor, drel: torch.Tensor, dsinks: torch.Tensor,
    dproj_out: torch.Tensor, q_off: int, rel_off: int, sink_off: int, sink_pad: int,
    q_scale: torch.Tensor, rel_scale: torch.Tensor, log_scale: torch.Tensor | None,
    H: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = proj.shape[0]
    if sink_pad > H:
        dproj_out[:, sink_off + H:sink_off + sink_pad].zero_()
    if N == 0:
        return torch.zeros_like(q_scale), torch.zeros_like(rel_scale)
    use_ls = log_scale is not None
    pow2_ok = ((hd & (hd - 1)) == 0) and ((d_rel & (d_rel - 1)) == 0) and hd <= 256 and d_rel <= 128
    dq_c = dq if dq.stride(-1) == 1 else dq.contiguous()
    dr_c = drel if drel.stride(-1) == 1 else drel.contiguous()
    ds_c = dsinks if dsinks.stride(-1) == 1 else dsinks.contiguous()
    if _use_triton(proj) and pow2_ok:
        qsc = q_scale.float().contiguous()
        rsc = rel_scale.float().contiguous()
        ls_p = log_scale.contiguous() if use_ls else qsc
        grid_g = min(triton.cdiv(N, QREL_BLOCK_N), 128)
        dqsc_part = torch.empty((grid_g, H * hd), device=proj.device, dtype=torch.float32)
        drsc_part = torch.empty((grid_g, H * d_rel), device=proj.device, dtype=torch.float32)
        _qrel_sink_clip_bwd_kernel[(grid_g, H)](
            proj, dq_c, dr_c, ds_c,
            qsc, rsc, ls_p,
            dproj_out, dqsc_part, drsc_part,
            proj.stride(0), dproj_out.stride(0), q_off, rel_off, sink_off,
            dq_c.stride(0), dq_c.stride(1),
            dr_c.stride(0), dr_c.stride(1),
            ds_c.stride(0),
            N, H, float(qk_clip), float(rel_clip), grid_g,
            HAS_LOG_SCALE=use_ls, HD=hd, D_REL=d_rel, BLOCK_N=QREL_BLOCK_N,
            num_warps=4, num_stages=1,
        )
        return dqsc_part.sum(dim=0).view_as(q_scale).to(q_scale.dtype), drsc_part.sum(dim=0).view_as(rel_scale).to(rel_scale.dtype)

    out_dt = dproj_out.dtype
    ls = log_scale[:, None, None].float() if use_ls else None
    # Q
    q_raw = proj[:, q_off:q_off + H * hd].view(N, H, hd).float()
    qsc = q_scale.view(H, hd).float()
    qf = q_raw * qsc
    qn = torch.sqrt((qf * qf).sum(dim=-1, keepdim=True))
    qden = qn + 1e-6
    qu = float(qk_clip) / qden
    qfac = torch.minimum(qu, torch.ones_like(qu))
    dqf_in = (dq_c.float() * ls).to(out_dt).float() if use_ls else dq_c.float()
    q_dfac = torch.where(qu <= 1.0, (dqf_in * qf).sum(dim=-1, keepdim=True) * (-float(qk_clip) / (qden * qden)), torch.zeros_like(qn))
    q_dn = torch.where(qn > 0.0, q_dfac / qn, torch.zeros_like(qn))
    dqf = dqf_in * qfac + q_dn * qf
    dproj_out[:, q_off:q_off + H * hd].copy_((dqf * qsc).reshape(N, H * hd).to(out_dt))
    dq_scale = (dqf * q_raw).sum(dim=0).view_as(q_scale).to(q_scale.dtype)
    # Rel
    r_raw = proj[:, rel_off:rel_off + H * d_rel].view(N, H, d_rel).float()
    rsc = rel_scale.view(H, d_rel).float()
    rf = r_raw * rsc
    rn = torch.sqrt((rf * rf).sum(dim=-1, keepdim=True))
    rden = rn + 1e-6
    ru = float(rel_clip) / rden
    rfac = torch.minimum(ru, torch.ones_like(ru))
    drf_in = (dr_c.float() * ls).to(out_dt).float() if use_ls else dr_c.float()
    r_dfac = torch.where(ru <= 1.0, (drf_in * rf).sum(dim=-1, keepdim=True) * (-float(rel_clip) / (rden * rden)), torch.zeros_like(rn))
    r_dn = torch.where(rn > 0.0, r_dfac / rn, torch.zeros_like(rn))
    drf = drf_in * rfac + r_dn * rf
    dproj_out[:, rel_off:rel_off + H * d_rel].copy_((drf * rsc).reshape(N, H * d_rel).to(out_dt))
    drel_scale = (drf * r_raw).sum(dim=0).view_as(rel_scale).to(rel_scale.dtype)
    # Sinks
    dproj_out[:, sink_off:sink_off + H].copy_(ds_c.to(out_dt))
    return dq_scale, drel_scale


def _dual_kv_sconv_norm_fwd(
    k_proj: torch.Tensor, k_off: int, k_dyn_off: int,
    v_proj: torch.Tensor, v_off: int, v_dyn_off: int,
    k_static_w: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    KV: int, hd: int, qk_clip: float, eps: float, is_dynamic: bool, out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = k_proj.shape[0]
    C = KV * hd
    k = torch.empty((N, KV, hd), device=k_proj.device, dtype=out_dtype)
    v = torch.empty((N, KV, hd), device=k_proj.device, dtype=out_dtype)
    if N == 0:
        return k, v
    pow2_ok = ((hd & (hd - 1)) == 0) and hd <= 256
    sconv_scale = _INV_SQRT9 if is_dynamic else _INV_SQRT5
    if _use_triton(k_proj) and pow2_ok:
        wk_c = k_static_w.float().reshape(4, C).contiguous()
        wv_c = v_static_w.float().reshape(4, C).contiguous()
        s1_p, st1 = _safe_mask_ptr(same1, wk_c)
        s2_p, st2 = _safe_mask_ptr(same2, wk_c)
        s3_p, st3 = _safe_mask_ptr(same3, wk_c)
        grid = (triton.cdiv(N, KV_BLOCK_N), KV)
        _dual_kv_sconv_norm_fwd_kernel[grid](
            k_proj, v_proj, wk_c, wv_c,
            s1_p, s2_p, s3_p,
            k, v,
            k_proj.stride(0), k_off, k_dyn_off,
            v_proj.stride(0), v_off, v_dyn_off,
            st1, st2, st3,
            k.stride(0), k.stride(1),
            v.stride(0), v.stride(1),
            N, KV, float(qk_clip), float(eps), 1.0 / float(hd), sconv_scale,
            IS_DYNAMIC=is_dynamic, HD=hd, BLOCK_N=KV_BLOCK_N,
            num_warps=4, num_stages=1,
        )
        return k, v

    # Exact CPU fallback
    kf = k_proj[:, k_off:k_off + C].float()
    vf = v_proj[:, v_off:v_off + C].float()
    if is_dynamic:
        kw_d = k_proj[:, k_dyn_off:k_dyn_off + KV * 4].float().view(N, KV, 1, 4)
        vw_d = v_proj[:, v_dyn_off:v_dyn_off + KV * 4].float().view(N, KV, 1, 4)
        kw = (k_static_w.squeeze(1).float().T.view(1, KV, hd, 4) + kw_d).permute(3, 0, 1, 2).reshape(4, N, C)
        vw = (v_static_w.squeeze(1).float().T.view(1, KV, hd, 4) + vw_d).permute(3, 0, 1, 2).reshape(4, N, C)
        yk, yv = kf * kw[0], vf * vw[0]
        for lag, same in ((1, same1), (2, same2), (3, same3)):
            if N > lag:
                yk[lag:] = yk[lag:] + (kf[:-lag] * same) * kw[lag, lag:]
                yv[lag:] = yv[lag:] + (vf[:-lag] * same) * vw[lag, lag:]
    else:
        kw = k_static_w.squeeze(1).float()
        vw = v_static_w.squeeze(1).float()
        yk, yv = kf * kw[0], vf * vw[0]
        for lag, same in ((1, same1), (2, same2), (3, same3)):
            if N > lag:
                yk[lag:] = yk[lag:] + (kf[:-lag] * same) * kw[lag]
                yv[lag:] = yv[lag:] + (vf[:-lag] * same) * vw[lag]
    kc = ((yk + kf) * sconv_scale).to(out_dtype).view(N, KV, hd).float()
    vc = ((yv + vf) * sconv_scale).to(out_dtype).view(N, KV, hd).float()
    kn = torch.linalg.vector_norm(kc, dim=-1, keepdim=True)
    k.copy_((kc * (float(qk_clip) / (kn + 1e-6)).clamp(max=1.0)).to(out_dtype))
    vrstd = torch.rsqrt((vc * vc).mean(dim=-1, keepdim=True) + float(eps))
    v.copy_((vc * vrstd).to(out_dtype))
    return k, v


def _dual_kv_sconv_norm_bwd(
    k_proj: torch.Tensor, k_off: int, k_dyn_off: int, k_dyn_pad: int,
    v_proj: torch.Tensor, v_off: int, v_dyn_off: int, v_dyn_pad: int,
    k_static_w: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    dk: torch.Tensor, dv: torch.Tensor,
    dk_proj_out: torch.Tensor, dv_proj_out: torch.Tensor,
    KV: int, hd: int, qk_clip: float, eps: float, is_dynamic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = k_proj.shape[0]
    C = KV * hd
    if is_dynamic:
        if k_dyn_pad > KV * 4:
            dk_proj_out[:, k_dyn_off + KV * 4:k_dyn_off + k_dyn_pad].zero_()
        if v_dyn_pad > KV * 4:
            dv_proj_out[:, v_dyn_off + KV * 4:v_dyn_off + v_dyn_pad].zero_()
    if N == 0:
        return torch.zeros_like(k_static_w), torch.zeros_like(v_static_w)

    pow2_ok = ((hd & (hd - 1)) == 0) and hd <= 256
    sconv_scale = _INV_SQRT9 if is_dynamic else _INV_SQRT5
    dk_c = dk if dk.stride(-1) == 1 else dk.contiguous()
    dv_c = dv if dv.stride(-1) == 1 else dv.contiguous()

    if _use_triton(k_proj) and pow2_ok:
        wk_c = k_static_w.float().reshape(4, C).contiguous()
        wv_c = v_static_w.float().reshape(4, C).contiguous()
        s1_p, st1 = _safe_mask_ptr(same1, wk_c)
        s2_p, st2 = _safe_mask_ptr(same2, wk_c)
        s3_p, st3 = _safe_mask_ptr(same3, wk_c)
        dkc = torch.empty((N, C), device=k_proj.device, dtype=dk_proj_out.dtype)
        dvc = torch.empty((N, C), device=k_proj.device, dtype=dk_proj_out.dtype)
        grid1 = (triton.cdiv(N, KV_BLOCK_N), KV)
        _dual_kv_norm_bwd_recompute_kernel[grid1](
            k_proj, v_proj, wk_c, wv_c,
            s1_p, s2_p, s3_p,
            dk_c, dv_c,
            dkc, dvc,
            dk_proj_out, dv_proj_out,
            k_proj.stride(0), k_off, k_dyn_off,
            v_proj.stride(0), v_off, v_dyn_off,
            st1, st2, st3,
            dk_c.stride(0), dk_c.stride(1),
            dv_c.stride(0), dv_c.stride(1),
            dkc.stride(0),
            dk_proj_out.stride(0), dv_proj_out.stride(0),
            N, KV, float(qk_clip), float(eps), 1.0 / float(hd), sconv_scale,
            IS_DYNAMIC=is_dynamic, HD=hd, BLOCK_N=KV_BLOCK_N,
            num_warps=4, num_stages=1,
        )
        rows_per_prog = KV_BLOCK_N * KV_BWD_TILES
        grid_g = triton.cdiv(N, rows_per_prog)
        dwk_part = torch.empty((grid_g, 4, C), device=k_proj.device, dtype=torch.float32)
        dwv_part = torch.empty((grid_g, 4, C), device=k_proj.device, dtype=torch.float32)
        _dual_kv_sconv_bwd_kernel[(grid_g, KV)](
            dkc, dvc,
            k_proj, v_proj, wk_c, wv_c,
            s1_p, s2_p, s3_p,
            dk_proj_out, dv_proj_out, dwk_part, dwv_part,
            dkc.stride(0),
            k_proj.stride(0), k_off, k_dyn_off,
            v_proj.stride(0), v_off, v_dyn_off,
            st1, st2, st3,
            dk_proj_out.stride(0), dv_proj_out.stride(0),
            N, KV, sconv_scale,
            IS_DYNAMIC=is_dynamic, HD=hd, BLOCK_N=KV_BLOCK_N, TILES=KV_BWD_TILES,
            num_warps=_kv_bwd_warps(hd, is_dynamic), num_stages=1,
        )
        return (
            dwk_part.sum(dim=0).view_as(k_static_w).to(k_static_w.dtype),
            dwv_part.sum(dim=0).view_as(v_static_w).to(v_static_w.dtype),
        )

    # Exact CPU fallback
    out_dt = dk_proj_out.dtype
    kf = k_proj[:, k_off:k_off + C].float()
    vf = v_proj[:, v_off:v_off + C].float()
    if is_dynamic:
        kw_d = k_proj[:, k_dyn_off:k_dyn_off + KV * 4].float().view(N, KV, 1, 4)
        vw_d = v_proj[:, v_dyn_off:v_dyn_off + KV * 4].float().view(N, KV, 1, 4)
        kw = (k_static_w.squeeze(1).float().T.view(1, KV, hd, 4) + kw_d).permute(3, 0, 1, 2).reshape(4, N, C)
        vw = (v_static_w.squeeze(1).float().T.view(1, KV, hd, 4) + vw_d).permute(3, 0, 1, 2).reshape(4, N, C)
        yk, yv = kf * kw[0], vf * vw[0]
        for lag, same in ((1, same1), (2, same2), (3, same3)):
            if N > lag:
                yk[lag:] = yk[lag:] + (kf[:-lag] * same) * kw[lag, lag:]
                yv[lag:] = yv[lag:] + (vf[:-lag] * same) * vw[lag, lag:]
    else:
        kw = k_static_w.squeeze(1).float()
        vw = v_static_w.squeeze(1).float()
        yk, yv = kf * kw[0], vf * vw[0]
        for lag, same in ((1, same1), (2, same2), (3, same3)):
            if N > lag:
                yk[lag:] = yk[lag:] + (kf[:-lag] * same) * kw[lag]
                yv[lag:] = yv[lag:] + (vf[:-lag] * same) * vw[lag]

    kc = ((yk + kf) * sconv_scale).to(out_dt).view(N, KV, hd).float()
    vc = ((yv + vf) * sconv_scale).to(out_dt).view(N, KV, hd).float()

    kn = torch.sqrt((kc * kc).sum(dim=-1, keepdim=True))
    kden = kn + 1e-6
    ku = float(qk_clip) / kden
    kfac = torch.minimum(ku, torch.ones_like(ku))
    dkf = dk_c.float()
    k_dfac = torch.where(ku <= 1.0, (dkf * kc).sum(dim=-1, keepdim=True) * (-float(qk_clip) / (kden * kden)), torch.zeros_like(kn))
    k_dn = torch.where(kn > 0.0, k_dfac / kn, torch.zeros_like(kn))
    dkc = (dkf * kfac + k_dn * kc).reshape(N, C).to(out_dt)

    vrstd = torch.rsqrt((vc * vc).mean(dim=-1, keepdim=True) + float(eps))
    vhat = vc * vrstd
    dvf = dv_c.float()
    dvc = (vrstd * (dvf - vhat * (dvf * vhat).mean(dim=-1, keepdim=True))).reshape(N, C).to(out_dt)

    gmk = dkc.float() * sconv_scale
    gmv = dvc.float() * sconv_scale
    dwk = torch.zeros((4, C), dtype=torch.float32, device=k_proj.device)
    dwv = torch.zeros((4, C), dtype=torch.float32, device=k_proj.device)
    if is_dynamic:
        dk_acc = gmk * (1.0 + kw[0])
        dv_acc = gmv * (1.0 + vw[0])
        dwk[0] = (gmk * kf).sum(dim=0)
        dwv[0] = (gmv * vf).sum(dim=0)
        ddk = torch.zeros((N, KV, 4), dtype=torch.float32, device=k_proj.device)
        ddv = torch.zeros((N, KV, 4), dtype=torch.float32, device=k_proj.device)
        ddk[:, :, 0] = (gmk * kf).view(N, KV, hd).sum(dim=-1)
        ddv[:, :, 0] = (gmv * vf).view(N, KV, hd).sum(dim=-1)
        for lag, same in ((1, same1), (2, same2), (3, same3)):
            if N > lag:
                dk_acc[:-lag] = dk_acc[:-lag] + (gmk[lag:] * kw[lag, lag:]) * same
                dv_acc[:-lag] = dv_acc[:-lag] + (gmv[lag:] * vw[lag, lag:]) * same
                kl = kf[:-lag] * same
                vl = vf[:-lag] * same
                dwk[lag] = (gmk[lag:] * kl).sum(dim=0)
                dwv[lag] = (gmv[lag:] * vl).sum(dim=0)
                ddk[lag:, :, lag] = (gmk[lag:] * kl).view(N - lag, KV, hd).sum(dim=-1)
                ddv[lag:, :, lag] = (gmv[lag:] * vl).view(N - lag, KV, hd).sum(dim=-1)
        dk_proj_out[:, k_dyn_off:k_dyn_off + KV * 4].copy_(ddk.reshape(N, KV * 4).to(out_dt))
        dv_proj_out[:, v_dyn_off:v_dyn_off + KV * 4].copy_(ddv.reshape(N, KV * 4).to(out_dt))
    else:
        dk_acc = gmk * (1.0 + kw[0])
        dv_acc = gmv * (1.0 + vw[0])
        dwk[0] = (gmk * kf).sum(dim=0)
        dwv[0] = (gmv * vf).sum(dim=0)
        for lag, same in ((1, same1), (2, same2), (3, same3)):
            if N > lag:
                dk_acc[:-lag] = dk_acc[:-lag] + (gmk[lag:] * kw[lag]) * same
                dv_acc[:-lag] = dv_acc[:-lag] + (gmv[lag:] * vw[lag]) * same
                dwk[lag] = (gmk[lag:] * (kf[:-lag] * same)).sum(dim=0)
                dwv[lag] = (gmv[lag:] * (vf[:-lag] * same)).sum(dim=0)
    dk_proj_out[:, k_off:k_off + C].copy_(dk_acc.to(out_dt))
    dv_proj_out[:, v_off:v_off + C].copy_(dv_acc.to(out_dt))
    return dwk.view_as(k_static_w).to(k_static_w.dtype), dwv.view_as(v_static_w).to(v_static_w.dtype)


# --------------------------------------------------------------------------------------------- Autograd Sublayer Stages
def _post_bwd_scratch(saved: torch.Tensor) -> torch.Tensor:
    # In-place kernel outputs may reuse private intermediates only on the last
    # VJP. Preserve them when the graph can be traversed again (or if unknown).
    keep = getattr(torch._C._autograd, '_get_current_graph_task_keep_graph', None)
    return saved.clone() if keep is None or keep() else saved


class _FusedMlpPostFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mlp_in: torch.Tensor,
        ln_w: torch.Tensor | None,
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
        recompute_gu: bool,
    ):
        has_norm = ln_w is not None
        if has_norm:
            h, rstd = _rms_norm_bf16_fwd(mlp_in, ln_w, eps, torch.bfloat16)
        else:
            h = _prep_2d(mlp_in).to(torch.bfloat16)
            rstd = mlp_in.new_empty((0,), dtype=torch.float32)

        I, D = wg.shape
        wgu = torch.empty((2 * I, D), device=h.device, dtype=h.dtype)
        wgu[:I].copy_(wg)
        wgu[I:].copy_(wu)
        gu = torch.mm(h, wgu.t())
        act = _softcap_swiglu_fwd(gu, gate_cap, up_cap)
        down = torch.mm(act, wd.to(h.dtype).t())
        del act

        out_f32 = _static_sconv_to_f32_fwd(down, pm_sconv_w, same1, same2, same3)

        ctx.has_norm = has_norm
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.eps = float(eps)
        ctx.recompute_gu = bool(recompute_gu)
        if recompute_gu:
            empty = h.new_empty((0,))
            ctx.save_for_backward(mlp_in, rstd, empty, empty, down, ln_w if has_norm else empty, wg, wu, wd, pm_sconv_w, same1, same2, same3)
        else:
            ctx.save_for_backward(mlp_in, rstd, h, gu, down, ln_w if has_norm else h.new_empty((0,)), wg, wu, wd, pm_sconv_w, same1, same2, same3)
        return out_f32

    @staticmethod
    def backward(ctx, dy_f32: torch.Tensor):
        mlp_in, rstd, h_saved, gu_saved, down, ln_w_saved, wg, wu, wd, pm_sconv_w, same1, same2, same3 = ctx.saved_tensors
        need_in, need_lnw, need_wg, need_wu, need_wd, need_sconv = ctx.needs_input_grad[:6]

        d_down, dpm_sconv = _static_sconv_from_f32_bwd(dy_f32, down, pm_sconv_w, same1, same2, same3)
        if not need_sconv:
            dpm_sconv = None

        I, D = wg.shape
        work_dt = torch.bfloat16
        wgu = torch.empty((2 * I, D), device=d_down.device, dtype=work_dt)
        wgu[:I].copy_(wg)
        wgu[I:].copy_(wu)

        if ctx.recompute_gu:
            if ctx.has_norm:
                xf = _prep_2d(mlp_in).float()
                h = ((xf * rstd.unsqueeze(-1)) * ln_w_saved.float()).to(work_dt)
            else:
                h = _prep_2d(mlp_in).to(work_dt)
            gu = torch.mm(h, wgu.t())
        else:
            h = h_saved
            gu = _post_bwd_scratch(gu_saved)

        dact = torch.mm(d_down, wd.to(work_dt))
        act_recomp, dgu = _softcap_swiglu_bwd_inplace(dact, gu, ctx.gate_cap, ctx.up_cap, write_act=bool(need_wd))
        dwd = torch.mm(d_down.t(), act_recomp).to(wd.dtype) if need_wd else None
        del act_recomp, d_down

        # Reference has two independent bf16 linear VJPs. A single packed
        # GEMM rounds only after summing both contributions and changes dH.
        dh = (torch.mm(dgu[:, I:], wgu[I:]) + torch.mm(dgu[:, :I], wgu[:I])) if (need_in or need_lnw) else None
        del wgu
        if need_wg or need_wu:
            dwgu = torch.mm(dgu.t(), h)
            dwg = dwgu[:I].to(wg.dtype) if need_wg else None
            dwu = dwgu[I:].to(wu.dtype) if need_wu else None
            del dwgu
        else:
            dwg = dwu = None

        if ctx.has_norm:
            if need_in or need_lnw:
                dmlp_in, dln_w = _rms_norm_bf16_bwd(dh, mlp_in, rstd, ln_w_saved)
                if not need_in:
                    dmlp_in = None
                if not need_lnw:
                    dln_w = None
            else:
                dmlp_in = dln_w = None
        else:
            dmlp_in = dh.to(mlp_in.dtype).view_as(mlp_in) if need_in else None
            dln_w = None

        return dmlp_in, dln_w, dwg, dwu, dwd, dpm_sconv, None, None, None, None, None, None, None


class _FusedAttnPostFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        q_in: torch.Tensor | None,
        gate_raw_in: torch.Tensor | None,
        wo_gate: torch.Tensor | None,
        wo: torch.Tensor,
        pa_sconv_w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
    ):
        N = attn_out.shape[0]
        a_flat = _prep_2d(attn_out)
        has_q_in = gate_raw_in is None
        if has_q_in:
            q2 = _prep_2d(q_in)
            work_dt = q2.dtype
            gate_raw = torch.mm(q2, wo_gate.to(work_dt).t())
        else:
            q2 = a_flat.new_empty((0,))
            work_dt = a_flat.dtype
            gate_raw = _prep_2d(gate_raw_in).clone()

        gated = _sigmoid_mul_fwd(a_flat, gate_raw)
        proj = torch.mm(gated, wo.to(work_dt).t())
        del gated
        out_f32 = _static_sconv_to_f32_fwd(proj, pa_sconv_w, same1, same2, same3)

        ctx.has_q_in = has_q_in
        ctx.attn_shape = attn_out.shape
        ctx.qin_shape = q_in.shape if has_q_in else None
        empty = a_flat.new_empty((0,))
        ctx.save_for_backward(
            a_flat, q2, gate_raw, proj,
            wo_gate if has_q_in else empty, wo, pa_sconv_w, same1, same2, same3,
        )
        return out_f32

    @staticmethod
    def backward(ctx, dout_f32: torch.Tensor):
        a_flat, q2, gate_raw, proj, wo_gate, wo, pa_sconv_w, same1, same2, same3 = ctx.saved_tensors
        need_a, need_qin, need_gr, need_wog, need_wo, need_sconv = ctx.needs_input_grad[:6]

        dproj, dpa_sconv = _static_sconv_from_f32_bwd(dout_f32, proj, pa_sconv_w, same1, same2, same3)
        if not need_sconv:
            dpa_sconv = None

        work_dt = dproj.dtype
        dgated = torch.mm(dproj, wo.to(work_dt))
        da_flat, gated_recomp, dgate_raw = _sigmoid_mul_bwd_inplace(
            dgated, a_flat, _post_bwd_scratch(gate_raw), write_gated=bool(need_wo),
        )
        dwo = torch.mm(dproj.t(), gated_recomp).to(wo.dtype) if need_wo else None
        del gated_recomp, dproj

        d_attn = da_flat.view(ctx.attn_shape) if need_a else None
        if ctx.has_q_in:
            dq_in = torch.mm(dgate_raw, wo_gate.to(work_dt)).view(ctx.qin_shape) if need_qin else None
            dwo_gate = torch.mm(dgate_raw.t(), q2).to(wo_gate.dtype) if need_wog else None
            dgr_in = None
        else:
            dq_in = None
            dwo_gate = None
            dgr_in = dgate_raw if need_gr else None

        return d_attn, dq_in, dgr_in, dwo_gate, dwo, dpa_sconv, None, None, None


def _pre_input_grad(dproj, *pieces):
    """Sum separately rounded projection adjoints in reference autograd order."""
    dx = None
    for off, weight in pieces:
        part = torch.mm(dproj[:, off:off + weight.shape[0]], weight.to(dproj.dtype))
        if dx is None:
            dx = part
        else:
            dx.add_(part)
    return dx


class _SlidePreSharedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        wq: torch.Tensor, q_scale: torch.Tensor,
        wk: torch.Tensor, k_sconv_w: torch.Tensor,
        wv: torch.Tensor, v_sconv_w: torch.Tensor,
        wsink: torch.Tensor, wrel: torch.Tensor, rel_scale: torch.Tensor,
        same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
        H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
    ):
        q2 = _prep_2d(q_in)
        N, D = q2.shape
        dt = q2.dtype
        q_dim = H * hd
        kv_dim = KV * hd
        rel_dim = H * d_rel
        h_pad = _pad8(H)
        k_off = q_dim
        v_off = k_off + kv_dim
        rel_off = v_off + kv_dim
        sink_off = rel_off + rel_dim
        total_out = sink_off + h_pad

        w_all = torch.empty((total_out, D), device=q2.device, dtype=dt)
        w_all[:q_dim].copy_(wq)
        w_all[k_off:v_off].copy_(wk)
        w_all[v_off:rel_off].copy_(wv)
        w_all[rel_off:sink_off].copy_(wrel)
        w_all[sink_off:sink_off + H].copy_(wsink)
        if h_pad > H:
            w_all[sink_off + H:].zero_()

        proj_all = torch.mm(q2, w_all.t())
        del w_all

        q, rel_states, sinks = _qrel_sink_clip_fwd(
            proj_all, 0, rel_off, sink_off,
            q_scale, rel_scale, None,
            H, hd, d_rel, qk_clip, rel_clip, dt,
        )
        k, v = _dual_kv_sconv_norm_fwd(
            proj_all, k_off, 0,
            proj_all, v_off, 0,
            k_sconv_w, v_sconv_w,
            same1, same2, same3,
            KV, hd, qk_clip, eps, False, dt,
        )

        ctx.meta = (H, KV, hd, d_rel, float(qk_clip), float(rel_clip), float(eps), q_in.shape)
        ctx.save_for_backward(q2, proj_all, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wsink, wrel, rel_scale, same1, same2, same3)
        return q, k, v, rel_states, sinks

    @staticmethod
    def backward(ctx, dq, dk, dv, drel, dsinks):
        q2, proj_all, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wsink, wrel, rel_scale, same1, same2, same3 = ctx.saved_tensors
        H, KV, hd, d_rel, qk_clip, rel_clip, eps, qin_shape = ctx.meta
        N, D = q2.shape
        dt = q2.dtype
        q_dim = H * hd
        kv_dim = KV * hd
        rel_dim = H * d_rel
        h_pad = _pad8(H)
        k_off = q_dim
        v_off = k_off + kv_dim
        rel_off = v_off + kv_dim
        sink_off = rel_off + rel_dim
        total_out = sink_off + h_pad

        dproj_all = torch.empty((N, total_out), device=q2.device, dtype=dt)
        dq_scale, drel_scale = _qrel_sink_clip_bwd(
            proj_all, dq, drel, dsinks,
            dproj_all, 0, rel_off, sink_off, h_pad,
            q_scale, rel_scale, None,
            H, hd, d_rel, qk_clip, rel_clip,
        )
        dk_sconv, dv_sconv = _dual_kv_sconv_norm_bwd(
            proj_all, k_off, 0, 0,
            proj_all, v_off, 0, 0,
            k_sconv_w, v_sconv_w,
            same1, same2, same3,
            dk, dv,
            dproj_all, dproj_all,
            KV, hd, qk_clip, eps, False,
        )

        need = ctx.needs_input_grad
        if need[0]:
            dq_in = _pre_input_grad(dproj_all, (rel_off, wrel), (sink_off, wsink),
                                    (v_off, wv), (k_off, wk), (0, wq)).view(qin_shape)
        else:
            dq_in = None

        if need[1] or need[3] or need[5] or need[7] or need[8]:
            dw_all = torch.mm(dproj_all.t(), q2)
            dwq = dw_all[:q_dim].to(wq.dtype) if need[1] else None
            dwk = dw_all[k_off:v_off].to(wk.dtype) if need[3] else None
            dwv = dw_all[v_off:rel_off].to(wv.dtype) if need[5] else None
            dwrel = dw_all[rel_off:sink_off].to(wrel.dtype) if need[8] else None
            dwsink = dw_all[sink_off:sink_off + H].to(wsink.dtype) if need[7] else None
            del dw_all
        else:
            dwq = dwk = dwv = dwrel = dwsink = None

        return (
            dq_in,
            dwq, dq_scale if need[2] else None,
            dwk, dk_sconv if need[4] else None,
            dwv, dv_sconv if need[6] else None,
            dwsink, dwrel, drel_scale if need[9] else None,
            None, None, None,
            None, None, None, None, None, None, None,
        )


class _AttnPreDistinctFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
        wq: torch.Tensor, q_scale: torch.Tensor,
        wk: torch.Tensor, k_static_w: torch.Tensor, k_wproj: torch.Tensor | None,
        wv: torch.Tensor, v_static_w: torch.Tensor, v_wproj: torch.Tensor | None,
        wsink: torch.Tensor, wrel: torch.Tensor, rel_scale: torch.Tensor,
        log_scale: torch.Tensor | None,
        same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
        H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
        is_dynamic: bool,
    ):
        q2 = _prep_2d(q_in)
        k2 = _prep_2d(k_in)
        v2 = _prep_2d(v_in)
        N, D = q2.shape
        dt = q2.dtype
        q_dim = H * hd
        kv_dim = KV * hd
        rel_dim = H * d_rel
        h_pad = _pad8(H)
        dyn_pad = _pad8(KV * 4) if is_dynamic else 0

        # Pack [wq; wrel; wsink_pad]
        wqrs = torch.empty((q_dim + rel_dim + h_pad, D), device=q2.device, dtype=dt)
        wqrs[:q_dim].copy_(wq)
        wqrs[q_dim:q_dim + rel_dim].copy_(wrel)
        wqrs[q_dim + rel_dim:q_dim + rel_dim + H].copy_(wsink)
        if h_pad > H:
            wqrs[q_dim + rel_dim + H:].zero_()
        qrs_proj = torch.mm(q2, wqrs.t())
        del wqrs

        # K & V projections (with packed [wk; k_wproj_pad] & [wv; v_wproj_pad] when is_dynamic)
        if is_dynamic:
            wk_pack = torch.empty((kv_dim + dyn_pad, D), device=k2.device, dtype=dt)
            wk_pack[:kv_dim].copy_(wk)
            wk_pack[kv_dim:kv_dim + KV * 4].copy_(k_wproj)
            if dyn_pad > KV * 4:
                wk_pack[kv_dim + KV * 4:].zero_()
            k_proj = torch.mm(k2, wk_pack.t())
            del wk_pack

            wv_pack = torch.empty((kv_dim + dyn_pad, D), device=v2.device, dtype=dt)
            wv_pack[:kv_dim].copy_(wv)
            wv_pack[kv_dim:kv_dim + KV * 4].copy_(v_wproj)
            if dyn_pad > KV * 4:
                wv_pack[kv_dim + KV * 4:].zero_()
            v_proj = torch.mm(v2, wv_pack.t())
            del wv_pack
        else:
            k_proj = torch.mm(k2, wk.to(dt).t())
            v_proj = torch.mm(v2, wv.to(dt).t())

        q, rel_states, sinks = _qrel_sink_clip_fwd(
            qrs_proj, 0, q_dim, q_dim + rel_dim,
            q_scale, rel_scale, log_scale,
            H, hd, d_rel, qk_clip, rel_clip, dt,
        )
        k, v = _dual_kv_sconv_norm_fwd(
            k_proj, 0, kv_dim,
            v_proj, 0, kv_dim,
            k_static_w, v_static_w,
            same1, same2, same3,
            KV, hd, qk_clip, eps, is_dynamic, dt,
        )

        empty = q2.new_empty((0,))
        ctx.meta = (H, KV, hd, d_rel, float(qk_clip), float(rel_clip), float(eps), bool(is_dynamic), log_scale is not None, q_in.shape, k_in.shape, v_in.shape)
        ctx.save_for_backward(
            q2, k2, v2, qrs_proj, k_proj, v_proj,
            wq, q_scale, wk, k_static_w, k_wproj if is_dynamic else empty,
            wv, v_static_w, v_wproj if is_dynamic else empty,
            wsink, wrel, rel_scale, log_scale if log_scale is not None else empty,
            same1, same2, same3,
        )
        return q, k, v, rel_states, sinks

    @staticmethod
    def backward(ctx, dq, dk, dv, drel, dsinks):
        (
            q2, k2, v2, qrs_proj, k_proj, v_proj,
            wq, q_scale, wk, k_static_w, k_wproj,
            wv, v_static_w, v_wproj,
            wsink, wrel, rel_scale, log_scale_saved,
            same1, same2, same3,
        ) = ctx.saved_tensors
        H, KV, hd, d_rel, qk_clip, rel_clip, eps, is_dynamic, has_ls, q_sh, k_sh, v_sh = ctx.meta
        N, D = q2.shape
        dt = q2.dtype
        q_dim = H * hd
        kv_dim = KV * hd
        rel_dim = H * d_rel
        h_pad = _pad8(H)
        dyn_pad = _pad8(KV * 4) if is_dynamic else 0
        ls = log_scale_saved if has_ls else None

        dqrs = torch.empty((N, q_dim + rel_dim + h_pad), device=q2.device, dtype=dt)
        dq_scale, drel_scale = _qrel_sink_clip_bwd(
            qrs_proj, dq, drel, dsinks,
            dqrs, 0, q_dim, q_dim + rel_dim, h_pad,
            q_scale, rel_scale, ls,
            H, hd, d_rel, qk_clip, rel_clip,
        )

        dk_proj = torch.empty((N, kv_dim + dyn_pad), device=k2.device, dtype=dt)
        dv_proj = torch.empty((N, kv_dim + dyn_pad), device=v2.device, dtype=dt)
        dk_static, dv_static = _dual_kv_sconv_norm_bwd(
            k_proj, 0, kv_dim, dyn_pad,
            v_proj, 0, kv_dim, dyn_pad,
            k_static_w, v_static_w,
            same1, same2, same3,
            dk, dv,
            dk_proj, dv_proj,
            KV, hd, qk_clip, eps, is_dynamic,
        )

        need = ctx.needs_input_grad
        # Q/rel/sink GEMMs
        if need[0]:
            dq_in = _pre_input_grad(dqrs, (q_dim, wrel), (q_dim + rel_dim, wsink),
                                    (0, wq)).view(q_sh)
        else:
            dq_in = None

        if need[3] or need[11] or need[12]:
            dwqrs = torch.mm(dqrs.t(), q2)
            dwq = dwqrs[:q_dim].to(wq.dtype) if need[3] else None
            dwrel = dwqrs[q_dim:q_dim + rel_dim].to(wrel.dtype) if need[12] else None
            dwsink = dwqrs[q_dim + rel_dim:q_dim + rel_dim + H].to(wsink.dtype) if need[11] else None
            del dwqrs
        else:
            dwq = dwrel = dwsink = None
        del dqrs

        # K & V GEMMs
        if is_dynamic:
            if need[1]:
                dk_in = _pre_input_grad(dk_proj, (kv_dim, k_wproj), (0, wk)).view(k_sh)
            else:
                dk_in = None
            if need[5] or need[7]:
                dwk_pack = torch.mm(dk_proj.t(), k2)
                dwk = dwk_pack[:kv_dim].to(wk.dtype) if need[5] else None
                dk_wproj = dwk_pack[kv_dim:kv_dim + KV * 4].to(k_wproj.dtype) if need[7] else None
                del dwk_pack
            else:
                dwk = dk_wproj = None

            if need[2]:
                dv_in = _pre_input_grad(dv_proj, (kv_dim, v_wproj), (0, wv)).view(v_sh)
            else:
                dv_in = None
            if need[8] or need[10]:
                dwv_pack = torch.mm(dv_proj.t(), v2)
                dwv = dwv_pack[:kv_dim].to(wv.dtype) if need[8] else None
                dv_wproj = dwv_pack[kv_dim:kv_dim + KV * 4].to(v_wproj.dtype) if need[10] else None
                del dwv_pack
            else:
                dwv = dv_wproj = None
        else:
            dk_in = torch.mm(dk_proj, wk.to(dt)).view(k_sh) if need[1] else None
            dwk = torch.mm(dk_proj.t(), k2).to(wk.dtype) if need[5] else None
            dk_wproj = None
            dv_in = torch.mm(dv_proj, wv.to(dt)).view(v_sh) if need[2] else None
            dwv = torch.mm(dv_proj.t(), v2).to(wv.dtype) if need[8] else None
            dv_wproj = None

        return (
            dq_in, dk_in, dv_in,
            dwq, dq_scale if need[4] else None,
            dwk, dk_static if need[6] else None, dk_wproj,
            dwv, dv_static if need[9] else None, dv_wproj,
            dwsink, dwrel, drel_scale if need[13] else None,
            None, None, None, None,
            None, None, None, None, None, None, None, None,
        )


# --------------------------------------------------------------------------------------------- Public API & patch(M)
RECOMPUTE_GU_DEFAULT = False


def fused_mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor | None,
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
    return _FusedMlpPostFn.apply(
        mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3,
        gate_cap, up_cap, eps, RECOMPUTE_GU_DEFAULT,
    )


def mlp_post_prenormed(
    h_bf16: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    recompute_gu: bool | None = None,
) -> torch.Tensor:
    rg = RECOMPUTE_GU_DEFAULT if recompute_gu is None else bool(recompute_gu)
    return _FusedMlpPostFn.apply(
        h_bf16, None, wg, wu, wd, pm_sconv_w, same1, same2, same3,
        gate_cap, up_cap, 1e-6, rg,
    )


def fused_attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return _FusedAttnPostFn.apply(attn_out, q_in, None, wo_gate, wo, pa_sconv_w, same1, same2, same3)


def attn_post_preprojected(
    attn_out: torch.Tensor,
    gate_raw: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return _FusedAttnPostFn.apply(attn_out, None, gate_raw, None, wo, pa_sconv_w, same1, same2, same3)


def fused_sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    if q_in is k_in and q_in is v_in:
        return _SlidePreSharedFn.apply(
            q_in,
            wq, q_scale, wk, k_sconv_w, wv, v_sconv_w,
            wsink, wrel, rel_scale,
            same1, same2, same3,
            H, KV, hd, d_rel, qk_clip, rel_clip, eps,
        )
    return _AttnPreDistinctFn.apply(
        q_in, k_in, v_in,
        wq, q_scale,
        wk, k_sconv_w, None,
        wv, v_sconv_w, None,
        wsink, wrel, rel_scale,
        None,
        same1, same2, same3,
        H, KV, hd, d_rel, qk_clip, rel_clip, eps,
        False,
    )


def fused_full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    return _AttnPreDistinctFn.apply(
        q_in, k_in, v_in,
        wq, q_scale,
        wk, k_static_w, k_wproj,
        wv, v_static_w, v_wproj,
        wsink, wrel, rel_scale,
        log_scale,
        same1, same2, same3,
        H, KV, hd, d_rel, qk_clip, rel_clip, eps,
        True,
    )


def patch(
    model_mod,
    *,
    slide_pre: bool = True,
    full_pre: bool = True,
    attn_post: bool = True,
    mlp_post: bool = True,
    recompute_gu: bool = False,
):
    """Drop-in patch for `/opt/start/arch/inkling_2_mini/model.py` (works before or after `M.compile_blocks()`,
    and composes with `inkling_attnres`, `inkling_ckpt`, `inkling_msg_gate`, and `inkling_attn_fused`)."""
    selected = getattr(model_mod, "_sr54_sublayer_hooks", None)
    if selected is None:
        selected = model_mod._sr54_sublayer_hooks = {}
        if hasattr(model_mod, "compile_blocks"):
            orig_compile_blocks = model_mod.compile_blocks

            def _wrapped_compile_blocks(**kw):
                out = orig_compile_blocks(**kw)
                for name, fn in selected.items():
                    setattr(model_mod, name, fn)
                return out

            model_mod.compile_blocks = _wrapped_compile_blocks

    if slide_pre:
        selected['_SLIDE_PRE'] = fused_sliding_attn_pre
    if full_pre:
        selected['_FULL_PRE'] = fused_full_attn_pre
    if attn_post:
        selected['_ATTN_POST'] = fused_attn_out_and_sconv
    if mlp_post:
        def _recomputed_mlp(*args):
            return _FusedMlpPostFn.apply(*args, True)
        selected['_MLP_POST'] = _recomputed_mlp if recompute_gu else fused_mlp_and_sconv
    for name, fn in selected.items():
        setattr(model_mod, name, fn)
    return model_mod
