"""Hopper SM90 Zero-Spill Fused RMSNorm & Block Attention Residual Triton Kernels (`sr-15/exp07`).

Pure-static trunk kernels:
  1. Tiled `BLOCK_N=4` forward + persistent `132`-CTA backward `RMSNorm` (`fused_rms_norm`) & `RMSNorm+Add` (`fused_rms_norm_add`).
  2. Hopper SM90 zero-spill fused `BlockAttentionResidual` + pre-sublayer `RMSNorm` (`fused_block_attn_res_norm`, `NB in 1..8`).
"""
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_TRITON_CPU = os.environ.get("NANOTB_TRITON_CPU", "0") == "1"
USE_TRITON_KERNELS = _HAS_TRITON
PERSIST_SMS = 132


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or _TRITON_CPU)


def N_nonempty(x: torch.Tensor) -> bool:
    return x.shape[0] > 0


if _HAS_TRITON:
    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr, w_ptr, y_ptr, rstd_ptr,
        stride_xn, stride_yn,
        N, eps,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D
        mask = mask_n[:, None] & mask_d[None, :]
        x = tl.load(x_ptr + offs_n[:, None] * stride_xn + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]
        msq = tl.sum(x * x, axis=1) / D
        rstd = tl.rsqrt(msq + eps)
        tl.store(rstd_ptr + offs_n, rstd, mask=mask_n)
        y = x * rstd[:, None] * w
        tl.store(y_ptr + offs_n[:, None] * stride_yn + cols[None, :], y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rms_norm_add_fwd_kernel(
        res_ptr, x_ptr, w_ptr, y_ptr, rstd_ptr,
        stride_rn, stride_xn, stride_yn,
        N, eps,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D
        mask = mask_n[:, None] & mask_d[None, :]
        res = tl.load(res_ptr + offs_n[:, None] * stride_rn + cols[None, :], mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
        x = tl.load(x_ptr + offs_n[:, None] * stride_xn + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]
        msq = tl.sum(x * x, axis=1) / D
        rstd = tl.rsqrt(msq + eps)
        tl.store(rstd_ptr + offs_n, rstd, mask=mask_n)
        normed = (x * rstd[:, None] * w).to(tl.bfloat16).to(tl.float32)
        out = res + normed
        tl.store(y_ptr + offs_n[:, None] * stride_yn + cols[None, :], out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dw_part_ptr,
        stride_dyn, stride_xn, stride_dxn, stride_dwp,
        N,
        D: tl.constexpr, BLOCK_D: tl.constexpr, NUM_SMS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row = pid
        while row < N:
            dy = tl.load(dy_ptr + row * stride_dyn + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + row * stride_xn + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            dw_acc += dy * x_hat
            dx_hat = dy * w
            c1 = tl.sum(dx_hat * x_hat, axis=0) / D
            dx = (dx_hat - x_hat * c1) * rstd
            tl.store(dx_ptr + row * stride_dxn + cols, dx.to(tl.bfloat16), mask=mask)
            row += NUM_SMS

        tl.store(dw_part_ptr + pid * stride_dwp + cols, dw_acc, mask=mask)

    @triton.jit
    def _block_attn_res_norm_fwd_kernel(
        p_ptr, q_ptr, w_ptr,
        b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr, b6_ptr, b7_ptr,
        h_ptr, probs_ptr, rstd_p_ptr, rstd_y_ptr,
        N, eps, inv_sqrt_d,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr, NB: tl.constexpr,
    ):
        K_TOT: tl.constexpr = NB + 1
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D
        mask = mask_n[:, None] & mask_d[None, :]
        offs = offs_n[:, None] * D + cols[None, :]

        qs = (tl.load(q_ptr + cols, mask=mask_d, other=0.0).to(tl.float32) * inv_sqrt_d)[None, :]
        w = tl.load(w_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_p = tl.rsqrt(tl.sum(p * p, axis=1) / D + eps)
        tl.store(rstd_p_ptr + offs_n, rstd_p, mask=mask_n)
        sp = p * rstd_p[:, None]
        lp = tl.sum(sp * qs, axis=1)

        s0 = tl.load(b0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        l0 = tl.sum(s0 * qs, axis=1)
        m_max = tl.maximum(l0, lp)

        if NB >= 2:
            s1 = tl.load(b1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l1 = tl.sum(s1 * qs, axis=1)
            m_max = tl.maximum(m_max, l1)
        else:
            s1 = s0
            l1 = l0
        if NB >= 3:
            s2 = tl.load(b2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l2 = tl.sum(s2 * qs, axis=1)
            m_max = tl.maximum(m_max, l2)
        else:
            s2 = s0
            l2 = l0
        if NB >= 4:
            s3 = tl.load(b3_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l3 = tl.sum(s3 * qs, axis=1)
            m_max = tl.maximum(m_max, l3)
        else:
            s3 = s0
            l3 = l0
        if NB >= 5:
            s4 = tl.load(b4_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l4 = tl.sum(s4 * qs, axis=1)
            m_max = tl.maximum(m_max, l4)
        else:
            s4 = s0
            l4 = l0
        if NB >= 6:
            s5 = tl.load(b5_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l5 = tl.sum(s5 * qs, axis=1)
            m_max = tl.maximum(m_max, l5)
        else:
            s5 = s0
            l5 = l0
        if NB >= 7:
            s6 = tl.load(b6_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l6 = tl.sum(s6 * qs, axis=1)
            m_max = tl.maximum(m_max, l6)
        else:
            s6 = s0
            l6 = l0
        if NB >= 8:
            s7 = tl.load(b7_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l7 = tl.sum(s7 * qs, axis=1)
            m_max = tl.maximum(m_max, l7)
        else:
            s7 = s0
            l7 = l0

        e0 = tl.exp(l0 - m_max)
        ep = tl.exp(lp - m_max)
        denom = e0 + ep
        e1 = tl.exp(l1 - m_max) if NB >= 2 else 0.0
        if NB >= 2:
            denom = denom + e1
        e2 = tl.exp(l2 - m_max) if NB >= 3 else 0.0
        if NB >= 3:
            denom = denom + e2
        e3 = tl.exp(l3 - m_max) if NB >= 4 else 0.0
        if NB >= 4:
            denom = denom + e3
        e4 = tl.exp(l4 - m_max) if NB >= 5 else 0.0
        if NB >= 5:
            denom = denom + e4
        e5 = tl.exp(l5 - m_max) if NB >= 6 else 0.0
        if NB >= 6:
            denom = denom + e5
        e6 = tl.exp(l6 - m_max) if NB >= 7 else 0.0
        if NB >= 7:
            denom = denom + e6
        e7 = tl.exp(l7 - m_max) if NB >= 8 else 0.0
        if NB >= 8:
            denom = denom + e7

        inv_den = 1.0 / denom
        a0 = e0 * inv_den
        ap = ep * inv_den
        p_base = offs_n * K_TOT
        tl.store(probs_ptr + p_base + 0, a0, mask=mask_n)
        tl.store(probs_ptr + p_base + NB, ap, mask=mask_n)
        y = a0[:, None] * s0 + ap[:, None] * sp

        if NB >= 2:
            a1 = e1 * inv_den
            tl.store(probs_ptr + p_base + 1, a1, mask=mask_n)
            y = y + a1[:, None] * s1
        if NB >= 3:
            a2 = e2 * inv_den
            tl.store(probs_ptr + p_base + 2, a2, mask=mask_n)
            y = y + a2[:, None] * s2
        if NB >= 4:
            a3 = e3 * inv_den
            tl.store(probs_ptr + p_base + 3, a3, mask=mask_n)
            y = y + a3[:, None] * s3
        if NB >= 5:
            a4 = e4 * inv_den
            tl.store(probs_ptr + p_base + 4, a4, mask=mask_n)
            y = y + a4[:, None] * s4
        if NB >= 6:
            a5 = e5 * inv_den
            tl.store(probs_ptr + p_base + 5, a5, mask=mask_n)
            y = y + a5[:, None] * s5
        if NB >= 7:
            a6 = e6 * inv_den
            tl.store(probs_ptr + p_base + 6, a6, mask=mask_n)
            y = y + a6[:, None] * s6
        if NB >= 8:
            a7 = e7 * inv_den
            tl.store(probs_ptr + p_base + 7, a7, mask=mask_n)
            y = y + a7[:, None] * s7

        rstd_y = tl.rsqrt(tl.sum(y * y, axis=1) / D + eps)
        tl.store(rstd_y_ptr + offs_n, rstd_y, mask=mask_n)
        tl.store(h_ptr + offs, (y * rstd_y[:, None] * w).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _block_attn_res_norm_bwd_kernel(
        dh_ptr, p_ptr, q_ptr, w_ptr,
        b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr, b6_ptr, b7_ptr,
        probs_ptr, rstd_p_ptr, rstd_y_ptr,
        dp_ptr,
        db0_ptr, db1_ptr, db2_ptr, db3_ptr, db4_ptr, db5_ptr, db6_ptr, db7_ptr,
        dqw_part_ptr,
        N, inv_sqrt_d,
        D: tl.constexpr, BLOCK_D: tl.constexpr, NB: tl.constexpr, NUM_SMS: tl.constexpr,
    ):
        K_TOT: tl.constexpr = NB + 1
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D

        q = tl.load(q_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        qs = q * inv_sqrt_d
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row = pid
        while row < N:
            off = row * D + cols
            p_base = row * K_TOT
            dh = tl.load(dh_ptr + off, mask=mask, other=0.0).to(tl.float32)
            p = tl.load(p_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rp = tl.load(rstd_p_ptr + row).to(tl.float32)
            ry = tl.load(rstd_y_ptr + row).to(tl.float32)
            sp = p * rp

            s0 = tl.load(b0_ptr + off, mask=mask, other=0.0).to(tl.float32)
            a0 = tl.load(probs_ptr + p_base + 0).to(tl.float32)
            ap = tl.load(probs_ptr + p_base + NB).to(tl.float32)
            y = a0 * s0 + ap * sp

            if NB >= 2:
                s1 = tl.load(b1_ptr + off, mask=mask, other=0.0).to(tl.float32)
                a1 = tl.load(probs_ptr + p_base + 1).to(tl.float32)
                y = y + a1 * s1
            else:
                s1 = s0
                a1 = 0.0
            if NB >= 3:
                s2 = tl.load(b2_ptr + off, mask=mask, other=0.0).to(tl.float32)
                a2 = tl.load(probs_ptr + p_base + 2).to(tl.float32)
                y = y + a2 * s2
            else:
                s2 = s0
                a2 = 0.0
            if NB >= 4:
                s3 = tl.load(b3_ptr + off, mask=mask, other=0.0).to(tl.float32)
                a3 = tl.load(probs_ptr + p_base + 3).to(tl.float32)
                y = y + a3 * s3
            else:
                s3 = s0
                a3 = 0.0
            if NB >= 5:
                s4 = tl.load(b4_ptr + off, mask=mask, other=0.0).to(tl.float32)
                a4 = tl.load(probs_ptr + p_base + 4).to(tl.float32)
                y = y + a4 * s4
            else:
                s4 = s0
                a4 = 0.0
            if NB >= 6:
                s5 = tl.load(b5_ptr + off, mask=mask, other=0.0).to(tl.float32)
                a5 = tl.load(probs_ptr + p_base + 5).to(tl.float32)
                y = y + a5 * s5
            else:
                s5 = s0
                a5 = 0.0
            if NB >= 7:
                s6 = tl.load(b6_ptr + off, mask=mask, other=0.0).to(tl.float32)
                a6 = tl.load(probs_ptr + p_base + 6).to(tl.float32)
                y = y + a6 * s6
            else:
                s6 = s0
                a6 = 0.0
            if NB >= 8:
                s7 = tl.load(b7_ptr + off, mask=mask, other=0.0).to(tl.float32)
                a7 = tl.load(probs_ptr + p_base + 7).to(tl.float32)
                y = y + a7 * s7
            else:
                s7 = s0
                a7 = 0.0

            y_hat = y * ry
            dw_acc += dh * y_hat
            dy_hat = dh * w
            cy = tl.sum(dy_hat * y_hat, axis=0) / D
            dy = (dy_hat - y_hat * cy) * ry

            g0 = tl.sum(dy * s0, axis=0)
            gp = tl.sum(dy * sp, axis=0)
            gbar = a0 * g0 + ap * gp
            g1 = tl.sum(dy * s1, axis=0) if NB >= 2 else 0.0
            if NB >= 2:
                gbar = gbar + a1 * g1
            g2 = tl.sum(dy * s2, axis=0) if NB >= 3 else 0.0
            if NB >= 3:
                gbar = gbar + a2 * g2
            g3 = tl.sum(dy * s3, axis=0) if NB >= 4 else 0.0
            if NB >= 4:
                gbar = gbar + a3 * g3
            g4 = tl.sum(dy * s4, axis=0) if NB >= 5 else 0.0
            if NB >= 5:
                gbar = gbar + a4 * g4
            g5 = tl.sum(dy * s5, axis=0) if NB >= 6 else 0.0
            if NB >= 6:
                gbar = gbar + a5 * g5
            g6 = tl.sum(dy * s6, axis=0) if NB >= 7 else 0.0
            if NB >= 7:
                gbar = gbar + a6 * g6
            g7 = tl.sum(dy * s7, axis=0) if NB >= 8 else 0.0
            if NB >= 8:
                gbar = gbar + a7 * g7

            dl0 = a0 * (g0 - gbar)
            dlp = ap * (gp - gbar)
            dq_row = dl0 * s0 + dlp * sp
            tl.store(db0_ptr + off, (a0 * dy + dl0 * qs).to(tl.bfloat16), mask=mask)

            if NB >= 2:
                dl1 = a1 * (g1 - gbar)
                dq_row = dq_row + dl1 * s1
                tl.store(db1_ptr + off, (a1 * dy + dl1 * qs).to(tl.bfloat16), mask=mask)
            if NB >= 3:
                dl2 = a2 * (g2 - gbar)
                dq_row = dq_row + dl2 * s2
                tl.store(db2_ptr + off, (a2 * dy + dl2 * qs).to(tl.bfloat16), mask=mask)
            if NB >= 4:
                dl3 = a3 * (g3 - gbar)
                dq_row = dq_row + dl3 * s3
                tl.store(db3_ptr + off, (a3 * dy + dl3 * qs).to(tl.bfloat16), mask=mask)
            if NB >= 5:
                dl4 = a4 * (g4 - gbar)
                dq_row = dq_row + dl4 * s4
                tl.store(db4_ptr + off, (a4 * dy + dl4 * qs).to(tl.bfloat16), mask=mask)
            if NB >= 6:
                dl5 = a5 * (g5 - gbar)
                dq_row = dq_row + dl5 * s5
                tl.store(db5_ptr + off, (a5 * dy + dl5 * qs).to(tl.bfloat16), mask=mask)
            if NB >= 7:
                dl6 = a6 * (g6 - gbar)
                dq_row = dq_row + dl6 * s6
                tl.store(db6_ptr + off, (a6 * dy + dl6 * qs).to(tl.bfloat16), mask=mask)
            if NB >= 8:
                dl7 = a7 * (g7 - gbar)
                dq_row = dq_row + dl7 * s7
                tl.store(db7_ptr + off, (a7 * dy + dl7 * qs).to(tl.bfloat16), mask=mask)

            dq_acc += dq_row * inv_sqrt_d
            dsp = ap * dy + dlp * qs
            cp = tl.sum(dsp * sp, axis=0) / D
            dp = (dsp - sp * cp) * rp
            tl.store(dp_ptr + off, dp.to(tl.bfloat16), mask=mask)
            row += NUM_SMS

        tl.store(dqw_part_ptr + (pid * 2 + 0) * D + cols, dq_acc, mask=mask)
        tl.store(dqw_part_ptr + (pid * 2 + 1) * D + cols, dw_acc, mask=mask)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float):
        x2d = x.contiguous().view(-1, x.shape[-1])
        N, D = x2d.shape
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        y = torch.empty_like(x2d)
        rstd = torch.empty(N, dtype=torch.float32, device=x.device)
        if N > 0:
            _rms_norm_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                x2d, w, y, rstd,
                x2d.stride(0), y.stride(0),
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.orig_shape = x.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        N, D = x2d.shape
        BLOCK_D = triton.next_power_of_2(D)
        dy2d = dy.contiguous().view(N, D)
        dx = torch.empty_like(x2d)
        if N > 0:
            NUM_SMS = min(PERSIST_SMS if x2d.is_cuda else 16, N)
            dw_part = torch.empty((NUM_SMS, D), dtype=torch.float32, device=x2d.device)
            _rms_norm_bwd_kernel[(NUM_SMS,)](
                dy2d, x2d, w, rstd, dx, dw_part,
                dy2d.stride(0), x2d.stride(0), dx.stride(0), dw_part.stride(0),
                N,
                D=D, BLOCK_D=BLOCK_D, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dw = dw_part.sum(dim=0).to(w.dtype)
        else:
            dw = torch.zeros_like(w)
        return dx.view(ctx.orig_shape), dw, None


class _FusedRMSNormAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, res: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float):
        res2d = res.contiguous().view(-1, res.shape[-1])
        x2d = x.contiguous().view(-1, x.shape[-1])
        N, D = x2d.shape
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        y = torch.empty_like(x2d)
        rstd = torch.empty(N, dtype=torch.float32, device=x.device)
        if N > 0:
            _rms_norm_add_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                res2d, x2d, w, y, rstd,
                res2d.stride(0), x2d.stride(0), y.stride(0),
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.orig_shape = x.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        N, D = x2d.shape
        BLOCK_D = triton.next_power_of_2(D)
        dy2d = dy.contiguous().view(N, D)
        dx = torch.empty_like(x2d)
        if N > 0:
            NUM_SMS = min(PERSIST_SMS if x2d.is_cuda else 16, N)
            dw_part = torch.empty((NUM_SMS, D), dtype=torch.float32, device=x2d.device)
            _rms_norm_bwd_kernel[(NUM_SMS,)](
                dy2d, x2d, w, rstd, dx, dw_part,
                dy2d.stride(0), x2d.stride(0), dx.stride(0), dw_part.stride(0),
                N,
                D=D, BLOCK_D=BLOCK_D, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dw = dw_part.sum(dim=0).to(w.dtype)
        else:
            dw = torch.zeros_like(w)
        return dy, dx.view(ctx.orig_shape), dw, None


def fused_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if _use_triton(x) and x.dtype == torch.bfloat16:
        return _FusedRMSNormFn.apply(x, w, eps)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def fused_rms_norm_add(res: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if _use_triton(x) and x.dtype == torch.bfloat16 and res.dtype == torch.bfloat16:
        return _FusedRMSNormAddFn.apply(res, x, w, eps)
    return res + F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def block_attn_res_norm_ref(
    partial: torch.Tensor,
    query: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    normed_blocks,
) -> torch.Tensor:
    """Exact eager FP32-accumulated reference for `BlockAttentionResidual` + pre-sublayer `RMSNorm`."""
    dt = partial.dtype
    D = partial.shape[-1]
    s_p = F.rms_norm(partial.float(), (D,), eps=eps)
    if not normed_blocks:
        return F.rms_norm(s_p, (D,), weight=ln_w.float(), eps=eps).to(dt)
    qf = query.float() * (D ** -0.5)
    states = [b.float() for b in normed_blocks] + [s_p]
    scores = torch.stack([(s * qf).sum(dim=-1) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    y = probs[:, 0:1] * states[0]
    for k in range(1, len(states)):
        y = y + probs[:, k:k + 1] * states[k]
    return F.rms_norm(y, (D,), weight=ln_w.float(), eps=eps).to(dt)


class _FusedBlockAttnResNormFn(torch.autograd.Function):
    """Hopper SM90 Zero-Spill Fused `BlockAttentionResidual` + Pre-Sublayer `RMSNorm` (`NB in 1..8`)."""

    @staticmethod
    def forward(ctx, partial: torch.Tensor, query: torch.Tensor, ln_w: torch.Tensor, eps: float, *normed_blocks):
        p_c = partial.contiguous()
        N, D = p_c.shape
        NB = len(normed_blocks)
        assert 1 <= NB <= 8
        blks_c = tuple(b.contiguous() for b in normed_blocks)
        pad_b = blks_c + (p_c,) * (8 - NB)

        h_out = torch.empty_like(p_c)
        probs = torch.empty((N, NB + 1), dtype=torch.float32, device=p_c.device)
        rstd_p = torch.empty(N, dtype=torch.float32, device=p_c.device)
        rstd_y = torch.empty(N, dtype=torch.float32, device=p_c.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 2 if NB <= 4 else 1
        inv_sqrt_d = float(D ** -0.5)

        if N > 0:
            _block_attn_res_norm_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                p_c, query, ln_w,
                pad_b[0], pad_b[1], pad_b[2], pad_b[3], pad_b[4], pad_b[5], pad_b[6], pad_b[7],
                h_out, probs, rstd_p, rstd_y,
                N, float(eps), inv_sqrt_d,
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N, NB=NB,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )

        ctx.save_for_backward(p_c, query, ln_w, probs, rstd_p, rstd_y, *blks_c)
        ctx.NB = NB
        ctx.inv_sqrt_d = inv_sqrt_d
        return h_out

    @staticmethod
    def backward(ctx, dh: torch.Tensor):
        saved = ctx.saved_tensors
        p_c, query, ln_w, probs, rstd_p, rstd_y = saved[:6]
        blks_c = saved[6:]
        NB = ctx.NB
        N, D = p_c.shape
        dh_c = dh.contiguous() if dh is not None else torch.zeros_like(p_c)
        dp = torch.empty_like(p_c)
        dbs = tuple(torch.empty_like(p_c) for _ in range(NB))
        BLOCK_D = triton.next_power_of_2(D)

        if N > 0:
            pad_b = blks_c + (p_c,) * (8 - NB)
            pad_db = dbs + (dp,) * (8 - NB)
            NUM_SMS = min(PERSIST_SMS if p_c.is_cuda else 16, N)
            dqw_part = torch.empty((NUM_SMS * 2, D), dtype=torch.float32, device=p_c.device)
            _block_attn_res_norm_bwd_kernel[(NUM_SMS,)](
                dh_c, p_c, query, ln_w,
                pad_b[0], pad_b[1], pad_b[2], pad_b[3], pad_b[4], pad_b[5], pad_b[6], pad_b[7],
                probs, rstd_p, rstd_y,
                dp,
                pad_db[0], pad_db[1], pad_db[2], pad_db[3], pad_db[4], pad_db[5], pad_db[6], pad_db[7],
                dqw_part,
                N, ctx.inv_sqrt_d,
                D=D, BLOCK_D=BLOCK_D, NB=NB, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dqw_2 = dqw_part.view(NUM_SMS, 2, D).sum(dim=0)
            dq = dqw_2[0].to(query.dtype)
            dw = dqw_2[1].to(ln_w.dtype)
        else:
            dp.zero_()
            for db in dbs:
                db.zero_()
            dq = torch.zeros_like(query)
            dw = torch.zeros_like(ln_w)
        return (dp, dq, dw, None, *dbs)


def fused_block_attn_res_norm(
    partial: torch.Tensor,
    query: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    normed_blocks,
) -> torch.Tensor:
    nb = len(normed_blocks)
    if _use_triton(partial) and partial.dtype == torch.bfloat16 and 1 <= nb <= 8:
        return _FusedBlockAttnResNormFn.apply(partial, query, ln_w, eps, *normed_blocks)
    return block_attn_res_norm_ref(partial, query, ln_w, eps, normed_blocks)
