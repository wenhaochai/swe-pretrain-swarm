"""Gen-10 Hopper SM90 Spill-Free Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused Triton Engine (`nanotb-16/exp10`).

Zero-approximation Hopper SM90 acceleration combining:
  1. Gen-9 Persistent Inter-Layer Fused Trunk:
       - Tiled `BLOCK_N=4` forward + Persistent `132`-CTA backward RMSNorm & ResMix-RMSNorm.
       - `_GGPostPreFusedFn` (`Post(l) + PreNorm(l+1)` fusion, including `SKIP_IS_SELF` at U-Net bottleneck).
       - `_GGPostFinalNormFn` (`Post(L-1) + FinalRMSNorm` fusion).
       - Fused `IsoCTW` forward/backward + Direct BF16 leaf grads for `W_ve_all_bf16`, `W_uvqk_bf16[l]`, `W_o_bf16[l]`.
  2. NEW Gen-10 O(log N) Spill-Free Parallel-Scan Spectral Negacyclic `Holo-PPM*` (`6` kernels: pass1/carry/pass2
     fwd + bwd via `tl.associative_scan` + precomputed `holo_cs` -> `0` `.local` bytes, `0` register spills on SM90,
     `smem=8192B`, replacing the O(N) sequential recurrence).
  3. NEW Fused `AtomBridge` + Quarter-0 + RoPE/SSMax/Recency/PtrSink inside `_gg_qk_rope_ssmax_fwd/bwd_kernel`:
     eliminates `q_base`/`k_base`/`dq_in`/`dk_in` buffers completely and writes contiguous `[2, H_HOLO, N, 32]`
     `x_holo` directly.
  4. NEW Fused `LexMix-V` (`(2-g)*v_raw + g*ve`) + Zero-Race Single-Write `dve_all` + `AtomBridge` grad accumulation
     inside persistent `_gg_v_ve_bwd_kernel`: `1.0x` pure store to `dve_all` (zero memset, zero RMW, zero atomics).
"""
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

_TRITON_CPU = os.environ.get("NANOTB_TRITON_CPU", "0") == "1"
USE_TRITON_KERNELS = _HAS_TRITON
PERSIST_SMS = 132
_HOLO_CS_CACHE: dict = {}


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or _TRITON_CPU)


def N_nonempty(x: torch.Tensor) -> bool:
    return x.shape[0] > 0


def get_holo_cs(device: torch.device) -> torch.Tensor:
    """Precomputed 32-float `[cos(th_0..15), sin(th_0..15)]` for zero-spill SM90 Holo-PPM* kernels."""
    key = (device.type, device.index)
    t = _HOLO_CS_CACHE.get(key)
    if t is None:
        th = (2.0 * torch.arange(16, dtype=torch.float32, device=device) + 1.0) * (math.pi / 32.0)
        t = torch.cat([torch.cos(th), torch.sin(th)], dim=0).contiguous()
        _HOLO_CS_CACHE[key] = t
    return t


if _HAS_TRITON:
    # -----------------------------------------------------------------------
    # 1. Tiled BLOCK_N=4 Fused RMSNorm / RMSNorm+Add & Persistent 132-CTA Bwd
    # -----------------------------------------------------------------------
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
    def _post_norm_boundary_fwd_kernel(
        x_ptr, o_ptr, post_ln_ptr,
        nbr_ptr, a_out_ptr, rstd_x_ptr, rstd_o_ptr,
        N, eps,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D
        mask = mask_n[:, None] & mask_d[None, :]
        offs = offs_n[:, None] * D + cols[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        post_w = tl.load(post_ln_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]

        rstd_x = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
        rstd_o = tl.rsqrt(tl.sum(o * o, axis=1) / D + eps)
        tl.store(rstd_x_ptr + offs_n, rstd_x, mask=mask_n)
        tl.store(rstd_o_ptr + offs_n, rstd_o, mask=mask_n)

        tl.store(nbr_ptr + offs, (x * rstd_x[:, None]).to(tl.bfloat16), mask=mask)
        tl.store(a_out_ptr + offs, (o * rstd_o[:, None] * post_w).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _post_norm_boundary_bwd_kernel(
        dnbr_ptr, da_ptr, x_ptr, o_ptr, post_ln_ptr, rstd_x_ptr, rstd_o_ptr,
        dx_ptr, do_ptr, dpost_part_ptr,
        N,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
        HAS_DNBR: tl.constexpr, HAS_DA: tl.constexpr, NUM_SMS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        post_w = tl.load(post_ln_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dpost_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row = pid
        while row < N:
            off = row * D + cols
            if HAS_DNBR:
                dn = tl.load(dnbr_ptr + off, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
                rx = tl.load(rstd_x_ptr + row).to(tl.float32)
                x_hat = x * rx
                cx = tl.sum(dn * x_hat, axis=0) / D
                dx = (dn - x_hat * cx) * rx
                tl.store(dx_ptr + off, dx.to(tl.bfloat16), mask=mask)
            else:
                tl.store(dx_ptr + off, tl.zeros([BLOCK_D], dtype=tl.bfloat16), mask=mask)

            if HAS_DA:
                da = tl.load(da_ptr + off, mask=mask, other=0.0).to(tl.float32)
                o = tl.load(o_ptr + off, mask=mask, other=0.0).to(tl.float32)
                ro = tl.load(rstd_o_ptr + row).to(tl.float32)
                o_hat = o * ro
                dpost_acc += da * o_hat
                do_hat = da * post_w
                co = tl.sum(do_hat * o_hat, axis=0) / D
                do = (do_hat - o_hat * co) * ro
                tl.store(do_ptr + off, do.to(tl.bfloat16), mask=mask)
            else:
                tl.store(do_ptr + off, tl.zeros([BLOCK_D], dtype=tl.bfloat16), mask=mask)
            row += NUM_SMS

        tl.store(dpost_part_ptr + pid * D + cols, dpost_acc, mask=mask)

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

    # -----------------------------------------------------------------------
    # 2. Tiled Pre-Layer ResMix + RMSNorm (Layer 0) & Inter-Layer Post+Pre / Post+Final
    # -----------------------------------------------------------------------
    @triton.jit
    def _gg_res_mix_rms_norm_fwd_kernel(
        x_ptr, x0_ptr, skip_ptr, rs_ptr, xs_ptr, ss_ptr, w_ptr,
        h_ptr, rstd_ptr,
        N, eps,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr, HAS_SKIP: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D
        mask = mask_n[:, None] & mask_d[None, :]
        offs = offs_n[:, None] * D + cols[None, :]

        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x0v = tl.load(x0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rs = tl.load(rs_ptr).to(tl.bfloat16).to(tl.float32)
        xs = tl.load(xs_ptr).to(tl.bfloat16).to(tl.float32)
        xi_bf = ((xv * rs).to(tl.bfloat16).to(tl.float32) + (x0v * xs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if HAS_SKIP:
            sv = tl.load(skip_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            ss = tl.load(ss_ptr).to(tl.bfloat16).to(tl.float32)
            xi_bf = (xi_bf.to(tl.float32) + (sv * ss).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        xi = xi_bf.to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]
        rstd = tl.rsqrt(tl.sum(xi * xi, axis=1) / D + eps)
        tl.store(rstd_ptr + offs_n, rstd, mask=mask_n)
        tl.store(h_ptr + offs, (xi * rstd[:, None] * w).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gg_res_mix_rms_norm_bwd_kernel(
        dh_ptr, x_ptr, x0_ptr, skip_ptr, rs_ptr, xs_ptr, ss_ptr, w_ptr, rstd_ptr,
        dx_ptr, dx0_ptr, dskip_ptr, dw_part_ptr, dscale_part_ptr,
        N,
        D: tl.constexpr, BLOCK_D: tl.constexpr, HAS_SKIP: tl.constexpr, NUM_SMS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rs = tl.load(rs_ptr).to(tl.bfloat16).to(tl.float32)
        xs = tl.load(xs_ptr).to(tl.bfloat16).to(tl.float32)
        ss = tl.load(ss_ptr).to(tl.bfloat16).to(tl.float32) if HAS_SKIP else 0.0

        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        drs_acc = 0.0
        dxs_acc = 0.0
        dss_acc = 0.0

        row = pid
        while row < N:
            off = row * D + cols
            dh = tl.load(dh_ptr + off, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            x0v = tl.load(x0_ptr + off, mask=mask, other=0.0).to(tl.float32)
            xi_bf = ((xv * rs).to(tl.bfloat16).to(tl.float32) + (x0v * xs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            if HAS_SKIP:
                sv = tl.load(skip_ptr + off, mask=mask, other=0.0).to(tl.float32)
                xi_bf = (xi_bf.to(tl.float32) + (sv * ss).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            else:
                sv = tl.zeros([BLOCK_D], dtype=tl.float32)
            xi = xi_bf.to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)

            x_hat = xi * rstd
            dw_acc += dh * x_hat
            dx_hat = dh * w
            c1 = tl.sum(dx_hat * x_hat, axis=0) / D
            dxi = (dx_hat - x_hat * c1) * rstd

            drs_acc += tl.sum(dxi * xv, axis=0)
            dxs_acc += tl.sum(dxi * x0v, axis=0)
            tl.store(dx_ptr + off, (dxi * rs).to(tl.bfloat16), mask=mask)
            tl.store(dx0_ptr + off, (dxi * xs).to(tl.bfloat16), mask=mask)
            if HAS_SKIP:
                dss_acc += tl.sum(dxi * sv, axis=0)
                tl.store(dskip_ptr + off, (dxi * ss).to(tl.bfloat16), mask=mask)
            row += NUM_SMS

        tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)
        tl.store(dscale_part_ptr + pid * 3 + 0, drs_acc)
        tl.store(dscale_part_ptr + pid * 3 + 1, dxs_acc)
        if HAS_SKIP:
            tl.store(dscale_part_ptr + pid * 3 + 2, dss_acc)

    @triton.jit
    def _gg_post_pre_fused_fwd_kernel(
        x_ptr, o_ptr, post_ln_ptr, x0_ptr, skip_ptr, rs_ptr, xs_ptr, ss_ptr, in_ln_ptr,
        x_next_ptr, h_next_ptr, rstd_o_ptr, rstd_in_ptr,
        N, eps,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_SKIP: tl.constexpr, SKIP_IS_SELF: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D
        mask = mask_n[:, None] & mask_d[None, :]
        offs = offs_n[:, None] * D + cols[None, :]

        post_w = tl.load(post_ln_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]
        in_w = tl.load(in_ln_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]
        rs = tl.load(rs_ptr).to(tl.bfloat16).to(tl.float32)
        xs = tl.load(xs_ptr).to(tl.bfloat16).to(tl.float32)
        ss = tl.load(ss_ptr).to(tl.bfloat16).to(tl.float32) if HAS_SKIP else 0.0

        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
        ov = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_o = tl.rsqrt(tl.sum(ov * ov, axis=1) / D + eps)
        tl.store(rstd_o_ptr + offs_n, rstd_o, mask=mask_n)
        norm_o = (ov * rstd_o[:, None] * post_w).to(tl.bfloat16).to(tl.float32)
        x_next_bf = (xv + norm_o).to(tl.bfloat16)
        tl.store(x_next_ptr + offs, x_next_bf, mask=mask)

        xn = x_next_bf.to(tl.float32)
        x0v = tl.load(x0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        xi_bf = ((xn * rs).to(tl.bfloat16).to(tl.float32) + (x0v * xs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if HAS_SKIP:
            if SKIP_IS_SELF:
                sv = xn
            else:
                sv = tl.load(skip_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            xi_bf = (xi_bf.to(tl.float32) + (sv * ss).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        xi = xi_bf.to(tl.float32)
        rstd_in = tl.rsqrt(tl.sum(xi * xi, axis=1) / D + eps)
        tl.store(rstd_in_ptr + offs_n, rstd_in, mask=mask_n)
        tl.store(h_next_ptr + offs, (xi * rstd_in[:, None] * in_w).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gg_post_pre_fused_bwd_kernel(
        dx_next_ptr, dh_next_ptr,
        x_next_ptr, o_ptr, post_ln_ptr, rstd_o_ptr,
        x0_ptr, skip_ptr, rs_ptr, xs_ptr, ss_ptr, in_ln_ptr, rstd_in_ptr,
        dx_out_ptr, do_out_ptr, dx0_out_ptr, dskip_out_ptr, dln_part_ptr, dscale_part_ptr,
        N,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
        HAS_SKIP: tl.constexpr, SKIP_IS_SELF: tl.constexpr, HAS_DX_NEXT: tl.constexpr,
        NUM_SMS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        post_w = tl.load(post_ln_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        in_w = tl.load(in_ln_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rs = tl.load(rs_ptr).to(tl.bfloat16).to(tl.float32)
        xs = tl.load(xs_ptr).to(tl.bfloat16).to(tl.float32)
        ss = tl.load(ss_ptr).to(tl.bfloat16).to(tl.float32) if HAS_SKIP else 0.0

        dpost_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        din_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        drs_acc = 0.0
        dxs_acc = 0.0
        dss_acc = 0.0

        row = pid
        while row < N:
            off = row * D + cols
            dh = tl.load(dh_next_ptr + off, mask=mask, other=0.0).to(tl.float32)
            xn = tl.load(x_next_ptr + off, mask=mask, other=0.0).to(tl.float32)
            x0v = tl.load(x0_ptr + off, mask=mask, other=0.0).to(tl.float32)
            xi_bf = ((xn * rs).to(tl.bfloat16).to(tl.float32) + (x0v * xs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            if HAS_SKIP:
                if SKIP_IS_SELF:
                    sv = xn
                else:
                    sv = tl.load(skip_ptr + off, mask=mask, other=0.0).to(tl.float32)
                xi_bf = (xi_bf.to(tl.float32) + (sv * ss).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            else:
                sv = tl.zeros([BLOCK_D], dtype=tl.float32)
            xi = xi_bf.to(tl.float32)
            rstd_in = tl.load(rstd_in_ptr + row).to(tl.float32)

            x_hat_in = xi * rstd_in
            din_acc += dh * x_hat_in
            dx_hat_in = dh * in_w
            c_in = tl.sum(dx_hat_in * x_hat_in, axis=0) / D
            dxi = (dx_hat_in - x_hat_in * c_in) * rstd_in

            drs_acc += tl.sum(dxi * xn, axis=0)
            dxs_acc += tl.sum(dxi * x0v, axis=0)
            tl.store(dx0_out_ptr + off, (dxi * xs).to(tl.bfloat16), mask=mask)

            if HAS_DX_NEXT:
                dx_tot = tl.load(dx_next_ptr + off, mask=mask, other=0.0).to(tl.float32) + dxi * rs
            else:
                dx_tot = dxi * rs

            if HAS_SKIP:
                dss_acc += tl.sum(dxi * sv, axis=0)
                if SKIP_IS_SELF:
                    dx_tot = dx_tot + dxi * ss
                else:
                    tl.store(dskip_out_ptr + off, (dxi * ss).to(tl.bfloat16), mask=mask)

            tl.store(dx_out_ptr + off, dx_tot.to(tl.bfloat16), mask=mask)

            ov = tl.load(o_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rstd_o = tl.load(rstd_o_ptr + row).to(tl.float32)
            o_hat = ov * rstd_o
            dpost_acc += dx_tot * o_hat
            do_hat = dx_tot * post_w
            c_o = tl.sum(do_hat * o_hat, axis=0) / D
            do_v = (do_hat - o_hat * c_o) * rstd_o
            tl.store(do_out_ptr + off, do_v.to(tl.bfloat16), mask=mask)
            row += NUM_SMS

        tl.store(dln_part_ptr + (pid * 2 + 0) * D + cols, dpost_acc, mask=mask)
        tl.store(dln_part_ptr + (pid * 2 + 1) * D + cols, din_acc, mask=mask)
        tl.store(dscale_part_ptr + pid * 3 + 0, drs_acc)
        tl.store(dscale_part_ptr + pid * 3 + 1, dxs_acc)
        if HAS_SKIP:
            tl.store(dscale_part_ptr + pid * 3 + 2, dss_acc)

    @triton.jit
    def _gg_post_final_norm_fwd_kernel(
        x_ptr, o_ptr, post_ln_ptr, final_ln_ptr,
        h_final_ptr, rstd_o_ptr, rstd_f_ptr,
        N, eps,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D
        mask = mask_n[:, None] & mask_d[None, :]
        offs = offs_n[:, None] * D + cols[None, :]

        post_w = tl.load(post_ln_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]
        final_w = tl.load(final_ln_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)[None, :]
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
        ov = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_o = tl.rsqrt(tl.sum(ov * ov, axis=1) / D + eps)
        tl.store(rstd_o_ptr + offs_n, rstd_o, mask=mask_n)
        norm_o = (ov * rstd_o[:, None] * post_w).to(tl.bfloat16).to(tl.float32)
        xf = (xv + norm_o).to(tl.bfloat16).to(tl.float32)
        rstd_f = tl.rsqrt(tl.sum(xf * xf, axis=1) / D + eps)
        tl.store(rstd_f_ptr + offs_n, rstd_f, mask=mask_n)
        tl.store(h_final_ptr + offs, (xf * rstd_f[:, None] * final_w).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gg_post_final_norm_bwd_kernel(
        dh_ptr, x_ptr, o_ptr, post_ln_ptr, final_ln_ptr, rstd_o_ptr, rstd_f_ptr,
        dx_out_ptr, do_out_ptr, dln_part_ptr,
        N,
        D: tl.constexpr, BLOCK_D: tl.constexpr, NUM_SMS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        post_w = tl.load(post_ln_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        final_w = tl.load(final_ln_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dpost_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dfinal_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row = pid
        while row < N:
            off = row * D + cols
            dh = tl.load(dh_ptr + off, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
            ov = tl.load(o_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rstd_o = tl.load(rstd_o_ptr + row).to(tl.float32)
            rstd_f = tl.load(rstd_f_ptr + row).to(tl.float32)

            o_hat = ov * rstd_o
            norm_o = (o_hat * post_w).to(tl.bfloat16).to(tl.float32)
            xf = (xv + norm_o).to(tl.bfloat16).to(tl.float32)

            xf_hat = xf * rstd_f
            dfinal_acc += dh * xf_hat
            dxf_hat = dh * final_w
            c_f = tl.sum(dxf_hat * xf_hat, axis=0) / D
            dxf = (dxf_hat - xf_hat * c_f) * rstd_f
            tl.store(dx_out_ptr + off, dxf.to(tl.bfloat16), mask=mask)

            dpost_acc += dxf * o_hat
            do_hat = dxf * post_w
            c_o = tl.sum(do_hat * o_hat, axis=0) / D
            do_v = (do_hat - o_hat * c_o) * rstd_o
            tl.store(do_out_ptr + off, do_v.to(tl.bfloat16), mask=mask)
            row += NUM_SMS

        tl.store(dln_part_ptr + (pid * 2 + 0) * D + cols, dpost_acc, mask=mask)
        tl.store(dln_part_ptr + (pid * 2 + 1) * D + cols, dfinal_acc, mask=mask)

    # -----------------------------------------------------------------------
    # 3. 2D-Tiled QK-RMSNorm + NeoX Partial-RoPE_32 + Global SSMax + Optional Sink
    #    (When `USE_FHRR=True`, `_gg_fhrr_sink_*` runs immediately after to apply
    #     Orders 0/1/2/3 FHRR n-gram binding + sentinel `k_sink`.)
    # -----------------------------------------------------------------------
    @triton.jit
    def _gg_qk_rope_ssmax_fwd_kernel(
        proj_ptr, qn_ptr, kn_ptr, krob_ptr, cos_ptr, sin_ptr,
        logpos_ptr, ss_gain_ptr, rec_lin_ptr, rec_log_ptr, sink_ptr, ksink_ptr,
        ve_all_ptr, atom_q_ptr, atom_k_ptr,
        q_out_ptr, k_out_ptr, x_holo_ptr, rstd_q_ptr, rstd_k_ptr,
        stride_projn, stride_cosn, stride_ven, q_col_off, ve_col_off,
        N, eps,
        H: tl.constexpr, KV: tl.constexpr, Q_SZ: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_ROPE: tl.constexpr, HAS_K_RO_BIAS: tl.constexpr, USE_SSMAX: tl.constexpr, USE_RECENCY: tl.constexpr,
        HAS_SINK: tl.constexpr, USE_HOLO: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        h_idx = tl.program_id(1)

        d16 = tl.arange(0, 16)
        d32 = tl.arange(0, 32)
        if HAS_ROPE:
            c = tl.load(cos_ptr + offs_n[:, None] * stride_cosn + d16[None, :], mask=mask_n[:, None], other=1.0).to(tl.float32)
            s = tl.load(sin_ptr + offs_n[:, None] * stride_cosn + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

        if h_idx < H:
            base_q = offs_n[:, None] * stride_projn + q_col_off + h_idx * 64
            qr0 = tl.load(proj_ptr + base_q + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qr1 = tl.load(proj_ptr + base_q + 16 + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qr2 = tl.load(proj_ptr + base_q + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

            msq = (tl.sum(qr0 * qr0, axis=1) + tl.sum(qr1 * qr1, axis=1) + tl.sum(qr2 * qr2, axis=1)) * (1.0 / 64.0)
            rstd = tl.rsqrt(msq + eps)
            tl.store(rstd_q_ptr + offs_n * H + h_idx, rstd, mask=mask_n)

            qn0 = tl.load(qn_ptr + h_idx * 64 + d16)[None, :].to(tl.float32)
            qn1 = tl.load(qn_ptr + h_idx * 64 + 16 + d16)[None, :].to(tl.float32)
            qn2 = tl.load(qn_ptr + h_idx * 64 + 32 + d32)[None, :].to(tl.float32)

            qf0 = qr0 * rstd[:, None] * qn0
            qf1 = qr1 * rstd[:, None] * qn1
            qf2 = qr2 * rstd[:, None] * qn2

            if USE_SSMAX:
                ss = tl.load(ss_gain_ptr + h_idx).to(tl.float32)
                lp = tl.load(logpos_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                mult = (1.0 + ss * lp)[:, None]
                qf0 = qf0 * mult
                qf1 = qf1 * mult
                if not USE_HOLO:
                    qf2 = qf2 * mult

            if HAS_ROPE:
                qo0_f = qf0 * c - qf1 * s
                qo1_f = qf1 * c + qf0 * s
            else:
                qo0_f = qf0
                qo1_f = qf1

            if USE_RECENCY:
                is_last = (d16 == 15)[None, :]
                rl = 8.0 * tl.load(rec_lin_ptr + h_idx).to(tl.float32)
                rg = 8.0 * tl.load(rec_log_ptr + h_idx).to(tl.float32)
                qo0_f = tl.where(is_last, rl, qo0_f)
                qo1_f = tl.where(is_last, rg, qo1_f)

            out_q = ((offs_n * H + h_idx) * 64)[:, None]
            tl.store(q_out_ptr + out_q + d16[None, :], qo0_f.to(tl.bfloat16), mask=mask_n[:, None])
            tl.store(q_out_ptr + out_q + 16 + d16[None, :], qo1_f.to(tl.bfloat16), mask=mask_n[:, None])

            if USE_HOLO:
                ve2 = tl.load(
                    ve_all_ptr + offs_n[:, None] * stride_ven + ve_col_off + h_idx * 64 + 32 + d32[None, :],
                    mask=mask_n[:, None], other=0.0,
                ).to(tl.bfloat16).to(tl.float32)
                aq = tl.load(atom_q_ptr + h_idx).to(tl.float32)
                x_hi = qf2 + aq * ve2
                if h_idx < Q_SZ:
                    if USE_SSMAX:
                        x_hi = x_hi * mult
                    tl.store(q_out_ptr + out_q + 32 + d32[None, :], x_hi.to(tl.bfloat16), mask=mask_n[:, None])
                else:
                    h_rel = h_idx - Q_SZ
                    xh_off = ((h_rel * N + offs_n) * 32)[:, None] + d32[None, :]
                    tl.store(x_holo_ptr + xh_off, x_hi.to(tl.bfloat16), mask=mask_n[:, None])
            else:
                tl.store(q_out_ptr + out_q + 32 + d32[None, :], qf2.to(tl.bfloat16), mask=mask_n[:, None])
        else:
            kv = h_idx - H
            base_k = offs_n[:, None] * stride_projn + q_col_off + (H + kv) * 64
            kr0 = tl.load(proj_ptr + base_k + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            kr1 = tl.load(proj_ptr + base_k + 16 + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            kr2 = tl.load(proj_ptr + base_k + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

            msq = (tl.sum(kr0 * kr0, axis=1) + tl.sum(kr1 * kr1, axis=1) + tl.sum(kr2 * kr2, axis=1)) * (1.0 / 64.0)
            rstd = tl.rsqrt(msq + eps)
            tl.store(rstd_k_ptr + offs_n * KV + kv, rstd, mask=mask_n)

            kn0 = tl.load(kn_ptr + kv * 64 + d16)[None, :].to(tl.float32)
            kn1 = tl.load(kn_ptr + kv * 64 + 16 + d16)[None, :].to(tl.float32)
            kn2 = tl.load(kn_ptr + kv * 64 + 32 + d32)[None, :].to(tl.float32)

            kf0 = kr0 * rstd[:, None] * kn0
            kf1 = kr1 * rstd[:, None] * kn1
            kf2 = kr2 * rstd[:, None] * kn2

            if HAS_K_RO_BIAS:
                kb0 = tl.load(krob_ptr + kv * 32 + d16)[None, :].to(tl.float32)
                kb1 = tl.load(krob_ptr + kv * 32 + 16 + d16)[None, :].to(tl.float32)
                kf0 = kf0 + kb0
                kf1 = kf1 + kb1

            if HAS_ROPE:
                ko0_f = kf0 * c - kf1 * s
                ko1_f = kf1 * c + kf0 * s
            else:
                ko0_f = kf0
                ko1_f = kf1

            if USE_RECENCY:
                lp = tl.load(logpos_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                t_lin = ((tl.exp(lp) - 1.0) * (16.0 / 65536.0))[:, None]
                t_log = (lp * (1.0 / 8.31801025))[:, None]
                is_last = (d16 == 15)[None, :]
                ko0_f = tl.where(is_last, t_lin, ko0_f)
                ko1_f = tl.where(is_last, t_log, ko1_f)

            if HAS_SINK:
                is_sink = tl.load(sink_ptr + offs_n, mask=mask_n, other=False).to(tl.int1)[:, None]
                ks0 = tl.load(ksink_ptr + kv * 64 + d16)[None, :].to(tl.float32)
                ks1 = tl.load(ksink_ptr + kv * 64 + 16 + d16)[None, :].to(tl.float32)
                if USE_RECENCY:
                    ks0 = tl.where(is_last, ks0 + t_lin, ks0)
                    ks1 = tl.where(is_last, ks1 + t_log, ks1)
                ko0_f = tl.where(is_sink, ks0, ko0_f)
                ko1_f = tl.where(is_sink, ks1, ko1_f)

            out_k = ((offs_n * KV + kv) * 64)[:, None]
            tl.store(k_out_ptr + out_k + d16[None, :], ko0_f.to(tl.bfloat16), mask=mask_n[:, None])
            tl.store(k_out_ptr + out_k + 16 + d16[None, :], ko1_f.to(tl.bfloat16), mask=mask_n[:, None])

            if USE_HOLO:
                ve2 = tl.load(
                    ve_all_ptr + offs_n[:, None] * stride_ven + ve_col_off + kv * 64 + 32 + d32[None, :],
                    mask=mask_n[:, None], other=0.0,
                ).to(tl.bfloat16).to(tl.float32)
                ak = tl.load(atom_k_ptr + kv).to(tl.float32)
                x_hi = kf2 + ak * ve2
                if kv < Q_SZ:
                    ko2 = x_hi.to(tl.bfloat16)
                    if HAS_SINK:
                        ks2 = tl.load(ksink_ptr + kv * 64 + 32 + d32)[None, :].to(tl.bfloat16)
                        ko2 = tl.where(is_sink, ks2, ko2)
                    tl.store(k_out_ptr + out_k + 32 + d32[None, :], ko2, mask=mask_n[:, None])
                else:
                    H_HOLO: tl.constexpr = H - Q_SZ
                    h_rel = kv - Q_SZ
                    xh_off = (((H_HOLO + h_rel) * N + offs_n) * 32)[:, None] + d32[None, :]
                    tl.store(x_holo_ptr + xh_off, x_hi.to(tl.bfloat16), mask=mask_n[:, None])
            else:
                ko2 = kf2.to(tl.bfloat16)
                if HAS_SINK:
                    ks2 = tl.load(ksink_ptr + kv * 64 + 32 + d32)[None, :].to(tl.bfloat16)
                    ko2 = tl.where(is_sink, ks2, ko2)
                tl.store(k_out_ptr + out_k + 32 + d32[None, :], ko2, mask=mask_n[:, None])

    @triton.jit
    def _gg_qk_rope_ssmax_bwd_kernel(
        dq_ptr, dk_ptr, dx_holo_ptr, proj_ptr, ve_all_ptr,
        qn_ptr, kn_ptr, cos_ptr, sin_ptr,
        logpos_ptr, ss_gain_ptr, atom_q_ptr, sink_ptr,
        rstd_q_ptr, rstd_k_ptr,
        dproj_ptr, dqn_part_ptr, dkn_part_ptr, dkrob_part_ptr, dss_part_ptr,
        drec_lin_part_ptr, drec_log_part_ptr, dksink_part_ptr,
        stride_projn, stride_dprojn, stride_cosn, stride_ven, q_col_off, ve_col_off,
        N,
        H: tl.constexpr, KV: tl.constexpr, Q_SZ: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_ROPE: tl.constexpr, HAS_K_RO_BIAS: tl.constexpr, USE_SSMAX: tl.constexpr, USE_RECENCY: tl.constexpr,
        HAS_SINK: tl.constexpr, USE_HOLO: tl.constexpr, NUM_BLOCKS: tl.constexpr,
    ):
        bid = tl.program_id(0)
        h_idx = tl.program_id(1)
        d16 = tl.arange(0, 16)
        d32 = tl.arange(0, 32)
        step_n = NUM_BLOCKS * BLOCK_N

        if h_idx < H:
            qn0 = tl.load(qn_ptr + h_idx * 64 + d16)[None, :].to(tl.float32)
            qn1 = tl.load(qn_ptr + h_idx * 64 + 16 + d16)[None, :].to(tl.float32)
            qn2 = tl.load(qn_ptr + h_idx * 64 + 32 + d32)[None, :].to(tl.float32)
            dqn0 = tl.zeros([16], dtype=tl.float32)
            dqn1 = tl.zeros([16], dtype=tl.float32)
            dqn2 = tl.zeros([32], dtype=tl.float32)
            ss = tl.load(ss_gain_ptr + h_idx).to(tl.float32) if USE_SSMAX else 0.0
            aq = tl.load(atom_q_ptr + h_idx).to(tl.float32) if (USE_HOLO and USE_SSMAX) else 0.0
            dss_acc = 0.0
            drec_lin_acc = 0.0
            drec_log_acc = 0.0

            base_n = bid * BLOCK_N
            while base_n < N:
                offs_n = base_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N
                rstd = tl.load(rstd_q_ptr + offs_n * H + h_idx, mask=mask_n, other=0.0).to(tl.float32)[:, None]

                in_q = ((offs_n * H + h_idx) * 64)[:, None]
                dy0 = tl.load(dq_ptr + in_q + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                dy1 = tl.load(dq_ptr + in_q + 16 + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

                if USE_RECENCY:
                    is_last = (d16 == 15)[None, :]
                    drec_lin_acc += 8.0 * tl.sum(tl.where(is_last, dy0, 0.0))
                    drec_log_acc += 8.0 * tl.sum(tl.where(is_last, dy1, 0.0))
                    dy0 = tl.where(is_last, 0.0, dy0)
                    dy1 = tl.where(is_last, 0.0, dy1)

                if HAS_ROPE:
                    c = tl.load(cos_ptr + offs_n[:, None] * stride_cosn + d16[None, :], mask=mask_n[:, None], other=1.0).to(tl.float32)
                    s = tl.load(sin_ptr + offs_n[:, None] * stride_cosn + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                    dqf0 = dy0 * c + dy1 * s
                    dqf1 = dy1 * c - dy0 * s
                else:
                    dqf0 = dy0
                    dqf1 = dy1

                base_q = offs_n[:, None] * stride_projn + q_col_off + h_idx * 64
                xh0 = tl.load(proj_ptr + base_q + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32) * rstd
                xh1 = tl.load(proj_ptr + base_q + 16 + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32) * rstd
                xh2 = tl.load(proj_ptr + base_q + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32) * rstd

                if USE_HOLO:
                    if h_idx < Q_SZ:
                        dy2 = tl.load(dq_ptr + in_q + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                        if USE_SSMAX:
                            lp = tl.load(logpos_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                            ve2 = tl.load(
                                ve_all_ptr + offs_n[:, None] * stride_ven + ve_col_off + h_idx * 64 + 32 + d32[None, :],
                                mask=mask_n[:, None], other=0.0,
                            ).to(tl.bfloat16).to(tl.float32)
                            dot_ss = (
                                tl.sum(dqf0 * (xh0 * qn0), axis=1)
                                + tl.sum(dqf1 * (xh1 * qn1), axis=1)
                                + tl.sum(dy2 * (xh2 * qn2 + aq * ve2), axis=1)
                            )
                            dss_acc += tl.sum(dot_ss * lp, axis=0)
                            mult = (1.0 + ss * lp)[:, None]
                            dqf0 = dqf0 * mult
                            dqf1 = dqf1 * mult
                            dqf2 = dy2 * mult
                        else:
                            dqf2 = dy2
                    else:
                        h_rel = h_idx - Q_SZ
                        dxh_off = ((h_rel * N + offs_n) * 32)[:, None] + d32[None, :]
                        dqf2 = tl.load(dx_holo_ptr + dxh_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                        if USE_SSMAX:
                            lp = tl.load(logpos_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                            dot_ss = (
                                tl.sum(dqf0 * (xh0 * qn0), axis=1)
                                + tl.sum(dqf1 * (xh1 * qn1), axis=1)
                            )
                            dss_acc += tl.sum(dot_ss * lp, axis=0)
                            mult = (1.0 + ss * lp)[:, None]
                            dqf0 = dqf0 * mult
                            dqf1 = dqf1 * mult
                else:
                    dy2 = tl.load(dq_ptr + in_q + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                    dqf2 = dy2
                    if USE_SSMAX:
                        lp = tl.load(logpos_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                        dot_ss = (
                            tl.sum(dqf0 * (xh0 * qn0), axis=1)
                            + tl.sum(dqf1 * (xh1 * qn1), axis=1)
                            + tl.sum(dqf2 * (xh2 * qn2), axis=1)
                        )
                        dss_acc += tl.sum(dot_ss * lp, axis=0)
                        mult = (1.0 + ss * lp)[:, None]
                        dqf0 = dqf0 * mult
                        dqf1 = dqf1 * mult
                        dqf2 = dqf2 * mult

                dqn0 += tl.sum(dqf0 * xh0, axis=0)
                dqn1 += tl.sum(dqf1 * xh1, axis=0)
                dqn2 += tl.sum(dqf2 * xh2, axis=0)

                dxh0 = dqf0 * qn0
                dxh1 = dqf1 * qn1
                dxh2 = dqf2 * qn2
                c1 = ((tl.sum(dxh0 * xh0, axis=1) + tl.sum(dxh1 * xh1, axis=1) + tl.sum(dxh2 * xh2, axis=1)) * (1.0 / 64.0))[:, None]

                dqr0 = ((dxh0 - xh0 * c1) * rstd).to(tl.bfloat16)
                dqr1 = ((dxh1 - xh1 * c1) * rstd).to(tl.bfloat16)
                dqr2 = ((dxh2 - xh2 * c1) * rstd).to(tl.bfloat16)
                out_dq = offs_n[:, None] * stride_dprojn + q_col_off + h_idx * 64
                tl.store(dproj_ptr + out_dq + d16[None, :], dqr0, mask=mask_n[:, None])
                tl.store(dproj_ptr + out_dq + 16 + d16[None, :], dqr1, mask=mask_n[:, None])
                tl.store(dproj_ptr + out_dq + 32 + d32[None, :], dqr2, mask=mask_n[:, None])
                base_n += step_n

            part_off = (bid * H + h_idx) * 64
            tl.store(dqn_part_ptr + part_off + d16, dqn0)
            tl.store(dqn_part_ptr + part_off + 16 + d16, dqn1)
            tl.store(dqn_part_ptr + part_off + 32 + d32, dqn2)
            if USE_SSMAX:
                tl.store(dss_part_ptr + bid * H + h_idx, dss_acc)
            if USE_RECENCY:
                tl.store(drec_lin_part_ptr + bid * H + h_idx, drec_lin_acc)
                tl.store(drec_log_part_ptr + bid * H + h_idx, drec_log_acc)
        else:
            kv = h_idx - H
            kn0 = tl.load(kn_ptr + kv * 64 + d16)[None, :].to(tl.float32)
            kn1 = tl.load(kn_ptr + kv * 64 + 16 + d16)[None, :].to(tl.float32)
            kn2 = tl.load(kn_ptr + kv * 64 + 32 + d32)[None, :].to(tl.float32)
            dkn0 = tl.zeros([16], dtype=tl.float32)
            dkn1 = tl.zeros([16], dtype=tl.float32)
            dkn2 = tl.zeros([32], dtype=tl.float32)
            dkb0 = tl.zeros([16], dtype=tl.float32)
            dkb1 = tl.zeros([16], dtype=tl.float32)
            dks0 = tl.zeros([16], dtype=tl.float32)
            dks1 = tl.zeros([16], dtype=tl.float32)
            dks2 = tl.zeros([32], dtype=tl.float32)

            base_n = bid * BLOCK_N
            while base_n < N:
                offs_n = base_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N
                rstd = tl.load(rstd_k_ptr + offs_n * KV + kv, mask=mask_n, other=0.0).to(tl.float32)[:, None]

                in_k = ((offs_n * KV + kv) * 64)[:, None]
                dy0 = tl.load(dk_ptr + in_k + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                dy1 = tl.load(dk_ptr + in_k + 16 + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

                if HAS_SINK:
                    is_sink = tl.load(sink_ptr + offs_n, mask=mask_n, other=False).to(tl.int1)
                    m_s = (mask_n & is_sink)[:, None]
                    dks0 += tl.sum(tl.where(m_s, dy0, 0.0), axis=0)
                    dks1 += tl.sum(tl.where(m_s, dy1, 0.0), axis=0)
                    dy0 = tl.where(is_sink[:, None], 0.0, dy0)
                    dy1 = tl.where(is_sink[:, None], 0.0, dy1)

                if USE_RECENCY:
                    is_last = (d16 == 15)[None, :]
                    dy0 = tl.where(is_last, 0.0, dy0)
                    dy1 = tl.where(is_last, 0.0, dy1)

                if HAS_ROPE:
                    c = tl.load(cos_ptr + offs_n[:, None] * stride_cosn + d16[None, :], mask=mask_n[:, None], other=1.0).to(tl.float32)
                    s = tl.load(sin_ptr + offs_n[:, None] * stride_cosn + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                    dkf0 = dy0 * c + dy1 * s
                    dkf1 = dy1 * c - dy0 * s
                else:
                    dkf0 = dy0
                    dkf1 = dy1

                if HAS_K_RO_BIAS:
                    dkb0 += tl.sum(tl.where(mask_n[:, None], dkf0, 0.0), axis=0)
                    dkb1 += tl.sum(tl.where(mask_n[:, None], dkf1, 0.0), axis=0)

                if USE_HOLO:
                    if kv < Q_SZ:
                        dy2 = tl.load(dk_ptr + in_k + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                        if HAS_SINK:
                            dks2 += tl.sum(tl.where(m_s, dy2, 0.0), axis=0)
                            dy2 = tl.where(is_sink[:, None], 0.0, dy2)
                        dkf2 = dy2
                    else:
                        H_HOLO: tl.constexpr = H - Q_SZ
                        h_rel = kv - Q_SZ
                        dxh_off = (((H_HOLO + h_rel) * N + offs_n) * 32)[:, None] + d32[None, :]
                        dkf2 = tl.load(dx_holo_ptr + dxh_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                else:
                    dy2 = tl.load(dk_ptr + in_k + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                    if HAS_SINK:
                        dks2 += tl.sum(tl.where(m_s, dy2, 0.0), axis=0)
                        dy2 = tl.where(is_sink[:, None], 0.0, dy2)
                    dkf2 = dy2

                base_k = offs_n[:, None] * stride_projn + q_col_off + (H + kv) * 64
                xh0 = tl.load(proj_ptr + base_k + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32) * rstd
                xh1 = tl.load(proj_ptr + base_k + 16 + d16[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32) * rstd
                xh2 = tl.load(proj_ptr + base_k + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32) * rstd

                dkn0 += tl.sum(dkf0 * xh0, axis=0)
                dkn1 += tl.sum(dkf1 * xh1, axis=0)
                dkn2 += tl.sum(dkf2 * xh2, axis=0)

                dxh0 = dkf0 * kn0
                dxh1 = dkf1 * kn1
                dxh2 = dkf2 * kn2
                c1 = ((tl.sum(dxh0 * xh0, axis=1) + tl.sum(dxh1 * xh1, axis=1) + tl.sum(dxh2 * xh2, axis=1)) * (1.0 / 64.0))[:, None]

                dkr0 = ((dxh0 - xh0 * c1) * rstd).to(tl.bfloat16)
                dkr1 = ((dxh1 - xh1 * c1) * rstd).to(tl.bfloat16)
                dkr2 = ((dxh2 - xh2 * c1) * rstd).to(tl.bfloat16)
                out_dk = offs_n[:, None] * stride_dprojn + q_col_off + (H + kv) * 64
                tl.store(dproj_ptr + out_dk + d16[None, :], dkr0, mask=mask_n[:, None])
                tl.store(dproj_ptr + out_dk + 16 + d16[None, :], dkr1, mask=mask_n[:, None])
                tl.store(dproj_ptr + out_dk + 32 + d32[None, :], dkr2, mask=mask_n[:, None])
                base_n += step_n

            part_off = (bid * KV + kv) * 64
            tl.store(dkn_part_ptr + part_off + d16, dkn0)
            tl.store(dkn_part_ptr + part_off + 16 + d16, dkn1)
            tl.store(dkn_part_ptr + part_off + 32 + d32, dkn2)
            if HAS_K_RO_BIAS:
                kb_off = (bid * KV + kv) * 32
                tl.store(dkrob_part_ptr + kb_off + d16, dkb0)
                tl.store(dkrob_part_ptr + kb_off + 16 + d16, dkb1)
            if HAS_SINK:
                tl.store(dksink_part_ptr + part_off + d16, dks0)
                tl.store(dksink_part_ptr + part_off + 16 + d16, dks1)
                tl.store(dksink_part_ptr + part_off + 32 + d32, dks2)

    # -----------------------------------------------------------------------
    # 3b. Gen-10 Hopper SM90 Spill-Free O(log N) Parallel-Scan Spectral
    #     Negacyclic Holo-PPM* (6 kernels: pass1/carry/pass2 fwd + bwd).
    #     0 .local bytes, 0 register spills, smem=8192B on SM90.
    # -----------------------------------------------------------------------
    @triton.jit
    def _holo_affine_combine(ar1, ai1, br1, bi1, ar2, ai2, br2, bi2):
        ar = ar2 * ar1 - ai2 * ai1
        ai = ar2 * ai1 + ai2 * ar1
        br = ar2 * br1 - ai2 * bi1 + br2
        bi = ar2 * bi1 + ai2 * br1 + bi2
        return ar, ai, br, bi

    @triton.jit
    def _gg_holo_scan_pass1_fwd_kernel(
        x_holo_ptr, dk_ptr, holo_logit_ptr, holo_cs_ptr,
        chunk_ar_ptr, chunk_ai_ptr, chunk_sr_ptr, chunk_si_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        g = 0.90 * tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai = g * ci

        dk = tl.load(dk_ptr + t, mask=mt, other=False).to(tl.int1)
        x_base = ((is_k * H_HOLO + h_rel) * N + t)[:, None] * 32
        xr = tl.load(x_holo_ptr + x_base + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        xi = tl.load(x_holo_ptr + x_base + 16 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)

        a_r = tl.where(dk[:, None], ar[None, :], 0.0)
        a_i = tl.where(dk[:, None], ai[None, :], 0.0)

        ar_s, ai_s, sr, si = tl.associative_scan(
            (a_r, a_i, xr, xi), axis=0, combine_fn=_holo_affine_combine, reverse=False,
        )
        is_last = (t_off == (CHUNK_N - 1))[:, None]
        end_ar = tl.sum(tl.where(is_last, ar_s, 0.0), axis=0)
        end_ai = tl.sum(tl.where(is_last, ai_s, 0.0), axis=0)
        end_sr = tl.sum(tl.where(is_last, sr, 0.0), axis=0)
        end_si = tl.sum(tl.where(is_last, si, 0.0), axis=0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        tl.store(chunk_ar_ptr + c_off, end_ar)
        tl.store(chunk_ai_ptr + c_off, end_ai)
        tl.store(chunk_sr_ptr + c_off, end_sr)
        tl.store(chunk_si_ptr + c_off, end_si)

    @triton.jit
    def _gg_holo_carry_fwd_kernel(
        chunk_ar_ptr, chunk_ai_ptr, chunk_sr_ptr, chunk_si_ptr,
        init_r_ptr, init_i_ptr,
        M, H_HOLO: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        h_rel = tl.program_id(0)
        is_k = tl.program_id(1)
        m_off = tl.arange(0, BLOCK_M)
        d16 = tl.arange(0, 16)
        row_base = (is_k * H_HOLO + h_rel) * M

        tl.store(init_r_ptr + row_base * 16 + d16, tl.zeros([16], dtype=tl.float32))
        tl.store(init_i_ptr + row_base * 16 + d16, tl.zeros([16], dtype=tl.float32))

        sr_c = tl.zeros([16], dtype=tl.float32)
        si_c = tl.zeros([16], dtype=tl.float32)

        m_base = 0
        while m_base < M:
            m = m_base + m_off
            mm = m < M
            off = (row_base + m)[:, None] * 16 + d16[None, :]
            c_ar = tl.load(chunk_ar_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_ai = tl.load(chunk_ai_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_sr = tl.load(chunk_sr_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_si = tl.load(chunk_si_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)

            is_first = (m_off == 0)[:, None]
            c_sr = tl.where(is_first, c_sr + (c_ar * sr_c[None, :] - c_ai * si_c[None, :]), c_sr)
            c_si = tl.where(is_first, c_si + (c_ar * si_c[None, :] + c_ai * sr_c[None, :]), c_si)

            _, _, st_r, st_i = tl.associative_scan(
                (c_ar, c_ai, c_sr, c_si), axis=0, combine_fn=_holo_affine_combine, reverse=False,
            )
            mp1 = m + 1
            m_dst = mm & (mp1 < M)
            dst_off = (row_base + mp1)[:, None] * 16 + d16[None, :]
            tl.store(init_r_ptr + dst_off, st_r, mask=m_dst[:, None])
            tl.store(init_i_ptr + dst_off, st_i, mask=m_dst[:, None])

            is_last = (m_off == (BLOCK_M - 1))[:, None]
            sr_c = tl.sum(tl.where(is_last, st_r, 0.0), axis=0)
            si_c = tl.sum(tl.where(is_last, st_i, 0.0), axis=0)
            m_base += BLOCK_M

    @triton.jit
    def _gg_holo_scan_pass2_fwd_kernel(
        x_holo_ptr, dk_ptr, sink_ptr, lp_ptr,
        holo_logit_ptr, holo_cs_ptr, scale_q_ptr, scale_k_ptr, ss_gain_ptr, ksink_ptr,
        init_r_ptr, init_i_ptr,
        q_out_ptr, k_out_ptr, y_unit_ptr, rstd_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
        USE_SSMAX: tl.constexpr, HAS_SINK: tl.constexpr, SAVE_BF16: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        g = 0.90 * tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai = g * ci

        dk = tl.load(dk_ptr + t, mask=mt, other=False).to(tl.int1)
        x_base = ((is_k * H_HOLO + h_rel) * N + t)[:, None] * 32
        xr = tl.load(x_holo_ptr + x_base + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        xi = tl.load(x_holo_ptr + x_base + 16 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)

        a_r = tl.where(dk[:, None], ar[None, :], 0.0)
        a_i = tl.where(dk[:, None], ai[None, :], 0.0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        ir = tl.load(init_r_ptr + c_off).to(tl.float32)
        ii = tl.load(init_i_ptr + c_off).to(tl.float32)

        is_first = (t_off == 0)[:, None]
        xr = tl.where(is_first, xr + (a_r * ir[None, :] - a_i * ii[None, :]), xr)
        xi = tl.where(is_first, xi + (a_r * ii[None, :] + a_i * ir[None, :]), xi)

        _, _, sr, si = tl.associative_scan(
            (a_r, a_i, xr, xi), axis=0, combine_fn=_holo_affine_combine, reverse=False,
        )

        sq = (tl.sum(sr * sr, axis=1) + tl.sum(si * si, axis=1)) * (1.0 / 32.0) + 1e-4
        rs = tl.math.rsqrt(sq)
        yr = sr * rs[:, None]
        yi = si * rs[:, None]

        tl.store(rstd_ptr + (is_k * H_HOLO + h_rel) * N + t, rs, mask=mt)
        if SAVE_BF16:
            tl.store(y_unit_ptr + x_base + d16[None, :], yr.to(tl.bfloat16), mask=mt[:, None])
            tl.store(y_unit_ptr + x_base + 16 + d16[None, :], yi.to(tl.bfloat16), mask=mt[:, None])
        else:
            tl.store(y_unit_ptr + x_base + d16[None, :], yr, mask=mt[:, None])
            tl.store(y_unit_ptr + x_base + 16 + d16[None, :], yi, mask=mt[:, None])

        if is_k == 0:
            sc = tl.load(scale_q_ptr + h).to(tl.float32)
            if USE_SSMAX:
                ss_g = tl.load(ss_gain_ptr + h).to(tl.float32)
                lp = tl.load(lp_ptr + t, mask=mt, other=0.0).to(tl.float32)
                mult = ((1.0 + ss_g * lp) * sc)[:, None]
            else:
                mult = sc
            q_base = ((t * H + h) * 64)[:, None]
            if SAVE_BF16:
                tl.store(q_out_ptr + q_base + 32 + d16[None, :], (yr * mult).to(tl.bfloat16), mask=mt[:, None])
                tl.store(q_out_ptr + q_base + 48 + d16[None, :], (yi * mult).to(tl.bfloat16), mask=mt[:, None])
            else:
                tl.store(q_out_ptr + q_base + 32 + d16[None, :], yr * mult, mask=mt[:, None])
                tl.store(q_out_ptr + q_base + 48 + d16[None, :], yi * mult, mask=mt[:, None])
        else:
            sc = tl.load(scale_k_ptr + h).to(tl.float32)
            if HAS_SINK:
                ks_r = tl.load(ksink_ptr + h * 64 + 32 + d16).to(tl.float32)
                ks_i = tl.load(ksink_ptr + h * 64 + 48 + d16).to(tl.float32)
            else:
                ks_r = tl.zeros([16], dtype=tl.float32)
                ks_i = tl.zeros([16], dtype=tl.float32)

            if m == 0:
                if HAS_SINK:
                    sk0 = tl.load(sink_ptr + 0).to(tl.int1)
                    k0r = tl.where(sk0, ks_r, 0.0)
                    k0i = tl.where(sk0, ks_i, 0.0)
                else:
                    k0r = tl.zeros([16], dtype=tl.float32)
                    k0i = tl.zeros([16], dtype=tl.float32)
                k0_base = h * 64
                if SAVE_BF16:
                    tl.store(k_out_ptr + k0_base + 32 + d16, k0r.to(tl.bfloat16))
                    tl.store(k_out_ptr + k0_base + 48 + d16, k0i.to(tl.bfloat16))
                else:
                    tl.store(k_out_ptr + k0_base + 32 + d16, k0r)
                    tl.store(k_out_ptr + k0_base + 48 + d16, k0i)

            tp1 = t + 1
            mp1 = mt & (tp1 < N)
            dk_p1 = tl.load(dk_ptr + tp1, mask=mp1, other=False).to(tl.int1)
            outr = tl.where(dk_p1[:, None], yr * sc, 0.0)
            outi = tl.where(dk_p1[:, None], yi * sc, 0.0)
            if HAS_SINK:
                sk_p1 = tl.load(sink_ptr + tp1, mask=mp1, other=False).to(tl.int1)
                outr = tl.where(sk_p1[:, None], ks_r[None, :], outr)
                outi = tl.where(sk_p1[:, None], ks_i[None, :], outi)
            kp1_base = ((tp1 * H + h) * 64)[:, None]
            if SAVE_BF16:
                tl.store(k_out_ptr + kp1_base + 32 + d16[None, :], outr.to(tl.bfloat16), mask=mp1[:, None])
                tl.store(k_out_ptr + kp1_base + 48 + d16[None, :], outi.to(tl.bfloat16), mask=mp1[:, None])
            else:
                tl.store(k_out_ptr + kp1_base + 32 + d16[None, :], outr, mask=mp1[:, None])
                tl.store(k_out_ptr + kp1_base + 48 + d16[None, :], outi, mask=mp1[:, None])

    @triton.jit
    def _gg_holo_scan_pass1_bwd_kernel(
        dq_ptr, dk_out_ptr, y_unit_ptr, rstd_ptr, dk_ptr, sink_ptr, lp_ptr,
        holo_logit_ptr, holo_cs_ptr, scale_q_ptr, scale_k_ptr, ss_gain_ptr,
        b_ar_ptr, b_ai_ptr, b_sr_ptr, b_si_ptr,
        dscale_part_ptr, dss_part_ptr, dksink_hi_part_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
        USE_SSMAX: tl.constexpr, HAS_SINK: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        g = 0.90 * tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai_neg = -(g * ci)

        y_base = ((is_k * H_HOLO + h_rel) * N + t)[:, None] * 32
        yr = tl.load(y_unit_ptr + y_base + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        yi = tl.load(y_unit_ptr + y_base + 16 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        rs = tl.load(rstd_ptr + (is_k * H_HOLO + h_rel) * N + t, mask=mt, other=0.0).to(tl.float32)

        if is_k == 0:
            sc = tl.load(scale_q_ptr + h).to(tl.float32)
            b_base = ((t * H + h) * 64)[:, None]
            dqr = tl.load(dq_ptr + b_base + 32 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            dqi = tl.load(dq_ptr + b_base + 48 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            dot_q = tl.sum(dqr * yr, axis=1) + tl.sum(dqi * yi, axis=1)
            if USE_SSMAX:
                ss_g = tl.load(ss_gain_ptr + h).to(tl.float32)
                lp = tl.load(lp_ptr + t, mask=mt, other=0.0).to(tl.float32)
                ss_m = 1.0 + ss_g * lp
                dss_acc = tl.sum(tl.where(mt, dot_q * sc * lp, 0.0))
                dscale_acc = tl.sum(tl.where(mt, dot_q * ss_m, 0.0))
                mult = (ss_m * sc)[:, None]
                tl.store(dss_part_ptr + m * H_HOLO + h_rel, dss_acc)
            else:
                dscale_acc = tl.sum(tl.where(mt, dot_q, 0.0))
                mult = sc
            dyr = dqr * mult
            dyi = dqi * mult
        else:
            sc = tl.load(scale_k_ptr + h).to(tl.float32)
            if HAS_SINK:
                b_base = ((t * H + h) * 64)[:, None]
                sk_t = tl.load(sink_ptr + t, mask=mt, other=False).to(tl.int1)
                ms = (mt & sk_t)[:, None]
                dks_r = tl.sum(tl.where(ms, tl.load(dk_out_ptr + b_base + 32 + d16[None, :], mask=ms, other=0.0).to(tl.float32), 0.0), axis=0)
                dks_i = tl.sum(tl.where(ms, tl.load(dk_out_ptr + b_base + 48 + d16[None, :], mask=ms, other=0.0).to(tl.float32), 0.0), axis=0)
                ks_off = (m * H_HOLO + h_rel) * 32
                tl.store(dksink_hi_part_ptr + ks_off + d16, dks_r)
                tl.store(dksink_hi_part_ptr + ks_off + 16 + d16, dks_i)
            tp1 = t + 1
            mp1 = mt & (tp1 < N)
            dk_p1 = tl.load(dk_ptr + tp1, mask=mp1, other=False).to(tl.int1)
            if HAS_SINK:
                sk_p1 = tl.load(sink_ptr + tp1, mask=mp1, other=False).to(tl.int1)
                act_p1 = mp1 & dk_p1 & (~sk_p1)
            else:
                act_p1 = mp1 & dk_p1
            bp1 = ((tp1 * H + h) * 64)[:, None]
            dkr_p1 = tl.load(dk_out_ptr + bp1 + 32 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dki_p1 = tl.load(dk_out_ptr + bp1 + 48 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dscale_acc = tl.sum(tl.where(act_p1, tl.sum(dkr_p1 * yr, axis=1) + tl.sum(dki_p1 * yi, axis=1), 0.0))
            dyr = dkr_p1 * sc
            dyi = dki_p1 * sc

        tl.store(dscale_part_ptr + (is_k * M + m) * H_HOLO + h_rel, dscale_acc)

        dot = (tl.sum(dyr * yr, axis=1) + tl.sum(dyi * yi, axis=1)) * (1.0 / 32.0)
        dsr = tl.where(mt[:, None], rs[:, None] * (dyr - yr * dot[:, None]), 0.0)
        dsi = tl.where(mt[:, None], rs[:, None] * (dyi - yi * dot[:, None]), 0.0)

        tp1_s = t + 1
        mp1_s = mt & (tp1_s < N)
        dk_next = tl.load(dk_ptr + tp1_s, mask=mp1_s, other=False).to(tl.int1)
        a_r = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ar[None, :], 0.0), 1.0)
        a_i = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ai_neg[None, :], 0.0), 0.0)

        ar_s, ai_s, gr, gi = tl.associative_scan(
            (a_r, a_i, dsr, dsi), axis=0, combine_fn=_holo_affine_combine, reverse=True,
        )
        is_first = (t_off == 0)[:, None]
        st_ar = tl.sum(tl.where(is_first, ar_s, 0.0), axis=0)
        st_ai = tl.sum(tl.where(is_first, ai_s, 0.0), axis=0)
        st_gr = tl.sum(tl.where(is_first, gr, 0.0), axis=0)
        st_gi = tl.sum(tl.where(is_first, gi, 0.0), axis=0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        tl.store(b_ar_ptr + c_off, st_ar)
        tl.store(b_ai_ptr + c_off, st_ai)
        tl.store(b_sr_ptr + c_off, st_gr)
        tl.store(b_si_ptr + c_off, st_gi)

    @triton.jit
    def _gg_holo_carry_bwd_kernel(
        b_ar_ptr, b_ai_ptr, b_sr_ptr, b_si_ptr,
        b_init_r_ptr, b_init_i_ptr,
        M, H_HOLO: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        h_rel = tl.program_id(0)
        is_k = tl.program_id(1)
        m_off = tl.arange(0, BLOCK_M)
        d16 = tl.arange(0, 16)
        row_base = (is_k * H_HOLO + h_rel) * M

        tl.store(b_init_r_ptr + (row_base + M - 1) * 16 + d16, tl.zeros([16], dtype=tl.float32))
        tl.store(b_init_i_ptr + (row_base + M - 1) * 16 + d16, tl.zeros([16], dtype=tl.float32))

        gr_c = tl.zeros([16], dtype=tl.float32)
        gi_c = tl.zeros([16], dtype=tl.float32)

        n_tiles = (M + BLOCK_M - 1) // BLOCK_M
        tile = n_tiles - 1
        while tile >= 0:
            m_base = tile * BLOCK_M
            m = m_base + m_off
            mm = m < M
            off = (row_base + m)[:, None] * 16 + d16[None, :]
            c_ar = tl.load(b_ar_ptr + off, mask=mm[:, None], other=1.0).to(tl.float32)
            c_ai = tl.load(b_ai_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_sr = tl.load(b_sr_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_si = tl.load(b_si_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)

            is_last = (m_off == (BLOCK_M - 1))[:, None]
            c_sr = tl.where(is_last, c_sr + (c_ar * gr_c[None, :] - c_ai * gi_c[None, :]), c_sr)
            c_si = tl.where(is_last, c_si + (c_ar * gi_c[None, :] + c_ai * gr_c[None, :]), c_si)

            _, _, st_r, st_i = tl.associative_scan(
                (c_ar, c_ai, c_sr, c_si), axis=0, combine_fn=_holo_affine_combine, reverse=True,
            )
            mm1 = m - 1
            m_dst = mm & (m > 0)
            dst_off = (row_base + tl.maximum(mm1, 0))[:, None] * 16 + d16[None, :]
            tl.store(b_init_r_ptr + dst_off, st_r, mask=m_dst[:, None])
            tl.store(b_init_i_ptr + dst_off, st_i, mask=m_dst[:, None])

            is_first = (m_off == 0)[:, None]
            gr_c = tl.sum(tl.where(is_first, st_r, 0.0), axis=0)
            gi_c = tl.sum(tl.where(is_first, st_i, 0.0), axis=0)
            tile -= 1

    @triton.jit
    def _gg_holo_scan_pass2_bwd_kernel(
        dq_ptr, dk_out_ptr, y_unit_ptr, rstd_ptr, dk_ptr, sink_ptr, lp_ptr,
        holo_logit_ptr, holo_cs_ptr, scale_q_ptr, scale_k_ptr, ss_gain_ptr,
        b_init_r_ptr, b_init_i_ptr,
        dx_holo_ptr, dgamma_part_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
        USE_SSMAX: tl.constexpr, HAS_SINK: tl.constexpr, SAVE_BF16: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        sig_l = tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        g = 0.90 * sig_l
        dg_dl = g * (1.0 - sig_l)
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai_neg = -(g * ci)

        y_base = ((is_k * H_HOLO + h_rel) * N + t)[:, None] * 32
        yr = tl.load(y_unit_ptr + y_base + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        yi = tl.load(y_unit_ptr + y_base + 16 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        rs = tl.load(rstd_ptr + (is_k * H_HOLO + h_rel) * N + t, mask=mt, other=0.0).to(tl.float32)

        if is_k == 0:
            sc = tl.load(scale_q_ptr + h).to(tl.float32)
            b_base = ((t * H + h) * 64)[:, None]
            dqr = tl.load(dq_ptr + b_base + 32 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            dqi = tl.load(dq_ptr + b_base + 48 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            if USE_SSMAX:
                ss_g = tl.load(ss_gain_ptr + h).to(tl.float32)
                lp = tl.load(lp_ptr + t, mask=mt, other=0.0).to(tl.float32)
                mult = ((1.0 + ss_g * lp) * sc)[:, None]
            else:
                mult = sc
            dyr = dqr * mult
            dyi = dqi * mult
        else:
            sc = tl.load(scale_k_ptr + h).to(tl.float32)
            tp1 = t + 1
            mp1 = mt & (tp1 < N)
            dk_p1 = tl.load(dk_ptr + tp1, mask=mp1, other=False).to(tl.int1)
            if HAS_SINK:
                sk_p1 = tl.load(sink_ptr + tp1, mask=mp1, other=False).to(tl.int1)
                act_p1 = mp1 & dk_p1 & (~sk_p1)
            else:
                act_p1 = mp1 & dk_p1
            bp1 = ((tp1 * H + h) * 64)[:, None]
            dkr_p1 = tl.load(dk_out_ptr + bp1 + 32 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dki_p1 = tl.load(dk_out_ptr + bp1 + 48 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dyr = dkr_p1 * sc
            dyi = dki_p1 * sc

        dot = (tl.sum(dyr * yr, axis=1) + tl.sum(dyi * yi, axis=1)) * (1.0 / 32.0)
        dsr = tl.where(mt[:, None], rs[:, None] * (dyr - yr * dot[:, None]), 0.0)
        dsi = tl.where(mt[:, None], rs[:, None] * (dyi - yi * dot[:, None]), 0.0)

        tp1_s = t + 1
        mp1_s = mt & (tp1_s < N)
        dk_next = tl.load(dk_ptr + tp1_s, mask=mp1_s, other=False).to(tl.int1)
        a_r = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ar[None, :], 0.0), 1.0)
        a_i = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ai_neg[None, :], 0.0), 0.0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        bir = tl.load(b_init_r_ptr + c_off).to(tl.float32)
        bii = tl.load(b_init_i_ptr + c_off).to(tl.float32)

        is_last = (t_off == (CHUNK_N - 1))[:, None]
        dsr = tl.where(is_last, dsr + (a_r * bir[None, :] - a_i * bii[None, :]), dsr)
        dsi = tl.where(is_last, dsi + (a_r * bii[None, :] + a_i * bir[None, :]), dsi)

        _, _, gr, gi = tl.associative_scan(
            (a_r, a_i, dsr, dsi), axis=0, combine_fn=_holo_affine_combine, reverse=True,
        )

        if SAVE_BF16:
            tl.store(dx_holo_ptr + y_base + d16[None, :], gr.to(tl.bfloat16), mask=mt[:, None])
            tl.store(dx_holo_ptr + y_base + 16 + d16[None, :], gi.to(tl.bfloat16), mask=mt[:, None])
        else:
            tl.store(dx_holo_ptr + y_base + d16[None, :], gr, mask=mt[:, None])
            tl.store(dx_holo_ptr + y_base + 16 + d16[None, :], gi, mask=mt[:, None])

        dk_t = tl.load(dk_ptr + t, mask=mt, other=False).to(tl.int1)
        tm1 = tl.maximum(t - 1, 0)
        m_prev = mt & dk_t & (t > 0)
        ym1_base = ((is_k * H_HOLO + h_rel) * N + tm1)[:, None] * 32
        ypr = tl.load(y_unit_ptr + ym1_base + d16[None, :], mask=m_prev[:, None], other=0.0).to(tl.float32)
        ypi = tl.load(y_unit_ptr + ym1_base + 16 + d16[None, :], mask=m_prev[:, None], other=0.0).to(tl.float32)
        rs_p = tl.load(rstd_ptr + (is_k * H_HOLO + h_rel) * N + tm1, mask=m_prev, other=1.0).to(tl.float32)
        inv_rsp = tl.where(m_prev, 1.0 / rs_p, 0.0)[:, None]
        spr = ypr * inv_rsp
        spi = ypi * inv_rsp

        rot_r = cr[None, :] * spr - ci[None, :] * spi
        rot_i = ci[None, :] * spr + cr[None, :] * spi
        dg_acc = tl.sum(tl.where(m_prev[:, None], gr * rot_r + gi * rot_i, 0.0))
        tl.store(dgamma_part_ptr + (is_k * M + m) * H_HOLO + h_rel, dg_acc * dg_dl)

    # -----------------------------------------------------------------------
    # 4. Fused LexMix-V + Value-Embedding Gate + Zero-Race Single-Write `dve_all`
    #    (with fused `AtomBridge` hi-half grad accumulation in persistent backward).
    # -----------------------------------------------------------------------
    @triton.jit
    def _gg_v_ve_fwd_kernel(
        proj_ptr, ve_all_ptr, gv_ptr, sink_ptr, v_out_ptr, v_diag_out_ptr,
        stride_projn, stride_ven, v_col_off, ve_col_off,
        N, KV: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_SINK: tl.constexpr, USE_LEXMIX_V: tl.constexpr, V_DIAG_MODE: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        kv = tl.program_id(1)
        d64 = tl.arange(0, 64)
        vr = tl.load(
            proj_ptr + offs_n[:, None] * stride_projn + v_col_off + kv * 64 + d64[None, :],
            mask=mask_n[:, None], other=0.0,
        ).to(tl.bfloat16).to(tl.float32)
        gv = tl.load(gv_ptr + offs_n * KV + kv, mask=mask_n, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gv)
        g_ve = (2.0 * sig).to(tl.bfloat16).to(tl.float32)[:, None]
        ve = tl.load(
            ve_all_ptr + offs_n[:, None] * stride_ven + ve_col_off + kv * 64 + d64[None, :],
            mask=mask_n[:, None], other=0.0,
        ).to(tl.bfloat16).to(tl.float32)
        if USE_LEXMIX_V:
            g_vr = (2.0 * (1.0 - sig)).to(tl.bfloat16).to(tl.float32)[:, None]
            vr_s = (g_vr * vr).to(tl.bfloat16)
            vo = (vr_s.to(tl.float32) + (g_ve * ve).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        else:
            vr_s = vr.to(tl.bfloat16)
            vo = (vr + (g_ve * ve).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if HAS_SINK:
            is_sink = tl.load(sink_ptr + offs_n, mask=mask_n, other=False).to(tl.int1)[:, None]
            vo = tl.where(is_sink, tl.zeros([BLOCK_N, 64], dtype=tl.bfloat16), vo)
        v_off = ((offs_n * KV + kv) * 64)[:, None] + d64[None, :]
        tl.store(v_out_ptr + v_off, vo, mask=mask_n[:, None])
        if V_DIAG_MODE != 0:
            vd = vr.to(tl.bfloat16) if V_DIAG_MODE == 1 else vr_s
            if HAS_SINK:
                vd = tl.where(is_sink, tl.zeros([BLOCK_N, 64], dtype=tl.bfloat16), vd)
            tl.store(v_diag_out_ptr + v_off, vd, mask=mask_n[:, None])

    @triton.jit
    def _gg_v_ve_bwd_kernel(
        dv_ptr, dv_diag_ptr, proj_ptr, ve_all_ptr, gv_ptr, sink_ptr,
        dq_ptr, dk_ptr, dx_holo_ptr, lp_ptr, ss_gain_ptr, atom_q_ptr, atom_k_ptr,
        dproj_ptr, dve_all_ptr, dgv_ptr, daq_part_ptr, dak_part_ptr,
        stride_projn, stride_dprojn, stride_ven, stride_dven, v_col_off, ve_col_off, dve_col_off,
        N,
        H: tl.constexpr, KV: tl.constexpr, Q_SZ: tl.constexpr, BLOCK_N: tl.constexpr,
        NUM_BLOCKS: tl.constexpr, HAS_SINK: tl.constexpr, USE_LEXMIX_V: tl.constexpr,
        USE_HOLO: tl.constexpr, USE_SSMAX: tl.constexpr, V_DIAG_MODE: tl.constexpr,
    ):
        bid = tl.program_id(0)
        kv = tl.program_id(1)
        d32 = tl.arange(0, 32)
        step_n = NUM_BLOCKS * BLOCK_N

        aq = tl.load(atom_q_ptr + kv).to(tl.float32) if USE_HOLO else 0.0
        ak = tl.load(atom_k_ptr + kv).to(tl.float32) if USE_HOLO else 0.0
        ss = tl.load(ss_gain_ptr + kv).to(tl.float32) if (USE_HOLO and USE_SSMAX) else 0.0
        daq_acc = 0.0
        dak_acc = 0.0

        base_n = bid * BLOCK_N
        while base_n < N:
            offs_n = base_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            v_base = ((offs_n * KV + kv) * 64)[:, None]
            dv_lo = tl.load(dv_ptr + v_base + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            dv_hi = tl.load(dv_ptr + v_base + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            if HAS_SINK:
                is_sink = tl.load(sink_ptr + offs_n, mask=mask_n, other=False).to(tl.int1)
                dv_lo = tl.where(is_sink[:, None], tl.zeros([BLOCK_N, 32], dtype=tl.bfloat16), dv_lo)
                dv_hi = tl.where(is_sink[:, None], tl.zeros([BLOCK_N, 32], dtype=tl.bfloat16), dv_hi)
            dv_lo_f = dv_lo.to(tl.float32)
            dv_hi_f = dv_hi.to(tl.float32)
            if V_DIAG_MODE != 0:
                dvd_lo = tl.load(dv_diag_ptr + v_base + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
                dvd_hi = tl.load(dv_diag_ptr + v_base + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
                if HAS_SINK:
                    dvd_lo = tl.where(is_sink[:, None], tl.zeros([BLOCK_N, 32], dtype=tl.bfloat16), dvd_lo)
                    dvd_hi = tl.where(is_sink[:, None], tl.zeros([BLOCK_N, 32], dtype=tl.bfloat16), dvd_hi)
                dvd_lo_f = dvd_lo.to(tl.float32)
                dvd_hi_f = dvd_hi.to(tl.float32)

            gv = tl.load(gv_ptr + offs_n * KV + kv, mask=mask_n, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gv)
            g_ve = (2.0 * sig).to(tl.bfloat16).to(tl.float32)[:, None]

            ve_base = offs_n[:, None] * stride_ven + ve_col_off + kv * 64
            ve_lo = tl.load(ve_all_ptr + ve_base + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
            ve_hi = tl.load(ve_all_ptr + ve_base + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)

            dp_base = offs_n[:, None] * stride_dprojn + v_col_off + kv * 64
            if USE_LEXMIX_V:
                g_vr = (2.0 * (1.0 - sig)).to(tl.bfloat16).to(tl.float32)[:, None]
                p_base = offs_n[:, None] * stride_projn + v_col_off + kv * 64
                vr_lo = tl.load(proj_ptr + p_base + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
                vr_hi = tl.load(proj_ptr + p_base + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
                if V_DIAG_MODE == 0:
                    dp_lo = dv_lo_f * g_vr
                    dp_hi = dv_hi_f * g_vr
                    dgv = (tl.sum(dv_lo_f * (ve_lo - vr_lo), axis=1) + tl.sum(dv_hi_f * (ve_hi - vr_hi), axis=1)) * (2.0 * sig * (1.0 - sig))
                elif V_DIAG_MODE == 1:
                    dp_lo = dv_lo_f * g_vr + dvd_lo_f
                    dp_hi = dv_hi_f * g_vr + dvd_hi_f
                    dgv = (tl.sum(dv_lo_f * (ve_lo - vr_lo), axis=1) + tl.sum(dv_hi_f * (ve_hi - vr_hi), axis=1)) * (2.0 * sig * (1.0 - sig))
                else:
                    dp_lo = (dv_lo_f + dvd_lo_f) * g_vr
                    dp_hi = (dv_hi_f + dvd_hi_f) * g_vr
                    dgv = (
                        tl.sum(dv_lo_f * (ve_lo - vr_lo) - dvd_lo_f * vr_lo, axis=1)
                        + tl.sum(dv_hi_f * (ve_hi - vr_hi) - dvd_hi_f * vr_hi, axis=1)
                    ) * (2.0 * sig * (1.0 - sig))
                tl.store(dproj_ptr + dp_base + d32[None, :], dp_lo.to(tl.bfloat16), mask=mask_n[:, None])
                tl.store(dproj_ptr + dp_base + 32 + d32[None, :], dp_hi.to(tl.bfloat16), mask=mask_n[:, None])
            else:
                if V_DIAG_MODE == 0:
                    tl.store(dproj_ptr + dp_base + d32[None, :], dv_lo, mask=mask_n[:, None])
                    tl.store(dproj_ptr + dp_base + 32 + d32[None, :], dv_hi, mask=mask_n[:, None])
                else:
                    tl.store(dproj_ptr + dp_base + d32[None, :], (dv_lo_f + dvd_lo_f).to(tl.bfloat16), mask=mask_n[:, None])
                    tl.store(dproj_ptr + dp_base + 32 + d32[None, :], (dv_hi_f + dvd_hi_f).to(tl.bfloat16), mask=mask_n[:, None])
                dgv = (tl.sum(dv_lo_f * ve_lo, axis=1) + tl.sum(dv_hi_f * ve_hi, axis=1)) * (2.0 * sig * (1.0 - sig))
            tl.store(dgv_ptr + offs_n * KV + kv, dgv, mask=mask_n)

            dve_lo = dv_lo_f * g_ve
            dve_hi = dv_hi_f * g_ve
            if USE_HOLO:
                if kv < Q_SZ:
                    qk_off = ((offs_n * H + kv) * 64 + 32)[:, None] + d32[None, :]
                    dxq_hi = tl.load(dq_ptr + qk_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    if USE_SSMAX:
                        lp = tl.load(lp_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                        dxq_hi = dxq_hi * (1.0 + ss * lp)[:, None]
                    dxk_hi = tl.load(dk_ptr + qk_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    if HAS_SINK:
                        dxk_hi = tl.where(is_sink[:, None], 0.0, dxk_hi)
                else:
                    H_HOLO: tl.constexpr = H - Q_SZ
                    h_rel = kv - Q_SZ
                    dxq_off = ((h_rel * N + offs_n) * 32)[:, None] + d32[None, :]
                    dxk_off = (((H_HOLO + h_rel) * N + offs_n) * 32)[:, None] + d32[None, :]
                    dxq_hi = tl.load(dx_holo_ptr + dxq_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    dxk_hi = tl.load(dx_holo_ptr + dxk_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                daq_acc += tl.sum(dxq_hi * ve_hi)
                dak_acc += tl.sum(dxk_hi * ve_hi)
                dve_hi = dve_hi + aq * dxq_hi + ak * dxk_hi

            dve_base = offs_n[:, None] * stride_dven + dve_col_off + kv * 64
            tl.store(dve_all_ptr + dve_base + d32[None, :], dve_lo.to(tl.bfloat16), mask=mask_n[:, None])
            tl.store(dve_all_ptr + dve_base + 32 + d32[None, :], dve_hi.to(tl.bfloat16), mask=mask_n[:, None])
            base_n += step_n

        if USE_HOLO:
            tl.store(daq_part_ptr + bid * KV + kv, daq_acc)
            tl.store(dak_part_ptr + bid * KV + kv, dak_acc)

    # -----------------------------------------------------------------------
    # 5. 2D-Tiled Grouped-Gate (`g_u = 2` or `1`) Self-Diagonal GAU Readout:
    #      gated_{h,g} = bf16(SiLU(u_raw_{h,g})) * bf16(av_h + bf16(diag_beta_{h,g}) * v_{h//G_q})
    #    Reads `u_raw` directly from strided `proj[:, :EU]` and writes `du_raw`
    #    directly into `dproj[:, :EU]` (zero `SiLU(u_raw)` HBM materialization!).
    # -----------------------------------------------------------------------
    @triton.jit
    def _gg_gau_gate_fwd_kernel(
        proj_ptr, av_ptr, v_ptr, db_ptr, gated_ptr,
        stride_projn, stride_gn,
        N, H: tl.constexpr, KV: tl.constexpr, G_Q: tl.constexpr, G_U: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        h = tl.program_id(1)
        kv = h // G_Q
        d64 = tl.arange(0, 64)

        av_off = ((offs_n * H + h) * 64)[:, None] + d64[None, :]
        v_off = ((offs_n * KV + kv) * 64)[:, None] + d64[None, :]
        av = tl.load(av_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
        vv = tl.load(v_ptr + v_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)

        for g in tl.static_range(0, G_U):
            hg = h * G_U + g
            db = tl.load(db_ptr + hg).to(tl.bfloat16).to(tl.float32)
            av_eff = (av + (db * vv).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            u_col = hg * 64 + d64[None, :]
            ur = tl.load(proj_ptr + offs_n[:, None] * stride_projn + u_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
            u_bf = (ur * tl.sigmoid(ur)).to(tl.bfloat16).to(tl.float32)
            tl.store(
                gated_ptr + offs_n[:, None] * stride_gn + u_col,
                (u_bf * av_eff).to(tl.bfloat16),
                mask=mask_n[:, None],
            )

    @triton.jit
    def _gg_gau_gate_bwd_kernel(
        dgated_ptr, proj_ptr, av_ptr, v_ptr, db_ptr,
        dproj_ptr, dav_ptr, dv_diag_ptr, ddb_part_ptr,
        stride_dgn, stride_projn, stride_dprojn,
        N, H: tl.constexpr, KV: tl.constexpr, G_Q: tl.constexpr, G_U: tl.constexpr,
        BLOCK_N: tl.constexpr, NUM_BLOCKS: tl.constexpr,
    ):
        bid = tl.program_id(0)
        kv = tl.program_id(1)
        d64 = tl.arange(0, 64)
        step_n = NUM_BLOCKS * BLOCK_N

        for gq in tl.static_range(0, G_Q):
            h = kv * G_Q + gq
            for g in tl.static_range(0, G_U):
                hg = h * G_U + g
                db_f = tl.load(db_ptr + hg).to(tl.bfloat16).to(tl.float32)
                ddb_acc = 0.0
                base_n = bid * BLOCK_N
                while base_n < N:
                    offs_n = base_n + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N
                    av_off = ((offs_n * H + h) * 64)[:, None] + d64[None, :]
                    v_off = ((offs_n * KV + kv) * 64)[:, None] + d64[None, :]
                    u_col = hg * 64 + d64[None, :]

                    dg = tl.load(dgated_ptr + offs_n[:, None] * stride_dgn + u_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    ur = tl.load(proj_ptr + offs_n[:, None] * stride_projn + u_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    sig = tl.sigmoid(ur)
                    u_bf = (ur * sig).to(tl.bfloat16).to(tl.float32)
                    dsilu = sig * (1.0 + ur * (1.0 - sig))

                    av = tl.load(av_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
                    vv = tl.load(v_ptr + v_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
                    av_eff = (av + (db_f * vv).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)

                    dy = dg * u_bf
                    du_r = (dg * av_eff * dsilu).to(tl.bfloat16)
                    tl.store(dproj_ptr + offs_n[:, None] * stride_dprojn + u_col, du_r, mask=mask_n[:, None])

                    ddb_acc += tl.sum(tl.sum(dy * vv, axis=1), axis=0)

                    # Accumulate `dav` across `g in 0..G_U-1`
                    if g == 0:
                        dav_prev = tl.zeros([BLOCK_N, 64], dtype=tl.float32)
                    else:
                        dav_prev = tl.load(dav_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    dav_new = dav_prev + dy
                    tl.store(dav_ptr + av_off, dav_new.to(tl.bfloat16), mask=mask_n[:, None])

                    # Accumulate `dv_diag` across `(gq, g)` sharing `kv`
                    if gq == 0 and g == 0:
                        dv_prev = tl.zeros([BLOCK_N, 64], dtype=tl.float32)
                    else:
                        dv_prev = tl.load(dv_diag_ptr + v_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                    dv_new = dv_prev + dy * db_f
                    tl.store(dv_diag_ptr + v_off, dv_new.to(tl.bfloat16), mask=mask_n[:, None])

                    base_n += step_n

                tl.store(ddb_part_ptr + bid * (H * G_U) + hg, ddb_acc)

    # -----------------------------------------------------------------------
    # 5b. Cross-Head CTW-IsoCopy Exclusion & Synthesis Arbitration (`G_U=2, H=KV`)
    #       e[n,h] = 0.5 * log(mean_d(av[n,h,d]^2) + 1e-4)
    #       c0, c1 = 2 * sigmoid(e @ W_ctw{0,1}^T + b_ctw{0,1})   (init 1.0)
    #       Slot 0 (copy exclusion):     Y_0 = c0 * AV + beta_0 * V
    #       Slot 1 (synthesis arbit.):   Y_1 = AV + (c1 * beta_1) * V
    # -----------------------------------------------------------------------
    @triton.jit
    def _gg_av_evid_fwd_kernel(
        av_ptr, evid_ptr, inv_denom_ptr,
        N, H: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        h = tl.program_id(1)
        d64 = tl.arange(0, 64)
        av_off = ((offs_n * H + h) * 64)[:, None] + d64[None, :]
        av = tl.load(av_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
        m = tl.sum(av * av, axis=1) * (1.0 / 64.0)
        denom = m + 1e-4
        e = 0.5 * tl.log(denom)
        inv_d = (1.0 / 64.0) / denom
        tl.store(evid_ptr + offs_n * H + h, e, mask=mask_n)
        tl.store(inv_denom_ptr + offs_n * H + h, inv_d, mask=mask_n)


    @triton.jit
    def _gg_gau_gate_ctw_fwd_kernel(
        proj_ptr, av_ptr, v_ptr, db_ptr, z_both_ptr, s_iso_ptr, gated_ptr,
        stride_projn, stride_gn,
        N, H: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        h = tl.program_id(1)
        d64 = tl.arange(0, 64)

        av_off = ((offs_n * H + h) * 64)[:, None] + d64[None, :]
        av = tl.load(av_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
        vv = tl.load(v_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)

        s_iso_h = tl.load(s_iso_ptr + h).to(tl.float32)
        z0 = tl.load(z_both_ptr + offs_n * (2 * H) + h, mask=mask_n, other=0.0).to(tl.float32)
        z1 = tl.load(z_both_ptr + offs_n * (2 * H) + (H + h), mask=mask_n, other=0.0).to(tl.float32)
        c0 = (s_iso_h * tl.sigmoid(z0))[:, None]
        c1 = (2.0 * tl.sigmoid(z1))[:, None]

        db0 = tl.load(db_ptr + (h * 2 + 0)).to(tl.bfloat16).to(tl.float32)
        db1 = tl.load(db_ptr + (h * 2 + 1)).to(tl.bfloat16).to(tl.float32)

        # Slot 0: additive isotropic CTW bypass `(SiLU(u_0) + c0 * 1_64) * (AV + beta_0 * V)`
        y0 = (av + db0 * vv).to(tl.bfloat16).to(tl.float32)
        u0_col = (h * 2 + 0) * 64 + d64[None, :]
        ur0 = tl.load(proj_ptr + offs_n[:, None] * stride_projn + u0_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
        u0_eff = ((ur0 * tl.sigmoid(ur0)).to(tl.bfloat16).to(tl.float32) + c0).to(tl.bfloat16).to(tl.float32)
        tl.store(gated_ptr + offs_n[:, None] * stride_gn + u0_col, (u0_eff * y0).to(tl.bfloat16), mask=mask_n[:, None])

        # Slot 1: synthesis-arbitration `SiLU(u_1) * (AV + (c1 * beta_1) * V)`
        y1 = (av + (c1 * db1) * vv).to(tl.bfloat16).to(tl.float32)
        u1_col = (h * 2 + 1) * 64 + d64[None, :]
        ur1 = tl.load(proj_ptr + offs_n[:, None] * stride_projn + u1_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
        u1_bf = (ur1 * tl.sigmoid(ur1)).to(tl.bfloat16).to(tl.float32)
        tl.store(gated_ptr + offs_n[:, None] * stride_gn + u1_col, (u1_bf * y1).to(tl.bfloat16), mask=mask_n[:, None])

    @triton.jit
    def _gg_gau_gate_ctw_bwd_kernel(
        dgated_ptr, proj_ptr, av_ptr, v_ptr, db_ptr, z_both_ptr, s_iso_ptr,
        dproj_ptr, dav_ptr, dv_diag_ptr, dz_both_ptr,
        ddb_part_ptr, daux_part_ptr,
        stride_dgn, stride_projn, stride_dprojn,
        N, H: tl.constexpr, BLOCK_N: tl.constexpr, NUM_BLOCKS: tl.constexpr,
    ):
        bid = tl.program_id(0)
        h = tl.program_id(1)
        d64 = tl.arange(0, 64)
        step_n = NUM_BLOCKS * BLOCK_N

        db0 = tl.load(db_ptr + (h * 2 + 0)).to(tl.bfloat16).to(tl.float32)
        db1 = tl.load(db_ptr + (h * 2 + 1)).to(tl.bfloat16).to(tl.float32)
        s_iso_h = tl.load(s_iso_ptr + h).to(tl.float32)
        ddb0_acc = 0.0
        ddb1_acc = 0.0
        ds_iso_acc = 0.0
        db0_acc = 0.0
        db1_acc = 0.0
        u0_col = (h * 2 + 0) * 64 + d64[None, :]
        u1_col = (h * 2 + 1) * 64 + d64[None, :]

        base_n = bid * BLOCK_N
        while base_n < N:
            offs_n = base_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            av_off = ((offs_n * H + h) * 64)[:, None] + d64[None, :]

            av = tl.load(av_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
            vv = tl.load(v_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
            z0_v = tl.load(z_both_ptr + offs_n * (2 * H) + h, mask=mask_n, other=0.0).to(tl.float32)
            z1_v = tl.load(z_both_ptr + offs_n * (2 * H) + (H + h), mask=mask_n, other=0.0).to(tl.float32)
            p0_v = tl.sigmoid(z0_v)
            p1_v = tl.sigmoid(z1_v)
            c0 = (s_iso_h * p0_v)[:, None]
            c1_v = 2.0 * p1_v
            c1 = c1_v[:, None]

            # Slot 0: additive isotropic CTW bypass `(SiLU(u_0) + c0) * (AV + beta_0 * V)`
            dg0 = tl.load(dgated_ptr + offs_n[:, None] * stride_dgn + u0_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
            ur0 = tl.load(proj_ptr + offs_n[:, None] * stride_projn + u0_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
            sig0 = tl.sigmoid(ur0)
            u0_bf = (ur0 * sig0).to(tl.bfloat16).to(tl.float32)
            u0_eff = (u0_bf + c0).to(tl.bfloat16).to(tl.float32)
            dsilu0 = sig0 * (1.0 + ur0 * (1.0 - sig0))
            y0 = (av + db0 * vv).to(tl.bfloat16).to(tl.float32)
            dg0_y0 = dg0 * y0
            tl.store(dproj_ptr + offs_n[:, None] * stride_dprojn + u0_col, (dg0_y0 * dsilu0).to(tl.bfloat16), mask=mask_n[:, None])
            dc0 = tl.sum(dg0_y0, axis=1)
            ds_iso_acc += tl.sum(tl.where(mask_n, dc0 * p0_v, 0.0), axis=0)
            dz0 = dc0 * s_iso_h * p0_v * (1.0 - p0_v)
            db0_acc += tl.sum(tl.where(mask_n, dz0, 0.0), axis=0)
            tl.store(dz_both_ptr + offs_n * (2 * H) + h, dz0, mask=mask_n)
            dy0 = dg0 * u0_eff
            ddb0_acc += tl.sum(tl.sum(dy0 * vv, axis=1), axis=0)

            # Slot 1
            dg1 = tl.load(dgated_ptr + offs_n[:, None] * stride_dgn + u1_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
            ur1 = tl.load(proj_ptr + offs_n[:, None] * stride_projn + u1_col, mask=mask_n[:, None], other=0.0).to(tl.float32)
            sig1 = tl.sigmoid(ur1)
            u1_bf = (ur1 * sig1).to(tl.bfloat16).to(tl.float32)
            dsilu1 = sig1 * (1.0 + ur1 * (1.0 - sig1))
            y1 = (av + (c1 * db1) * vv).to(tl.bfloat16).to(tl.float32)
            dy1 = dg1 * u1_bf
            tl.store(dproj_ptr + offs_n[:, None] * stride_dprojn + u1_col, (dg1 * y1 * dsilu1).to(tl.bfloat16), mask=mask_n[:, None])
            dy1_dot_v = tl.sum(dy1 * vv, axis=1)
            dc1 = dy1_dot_v * db1
            dz1 = dc1 * (2.0 * p1_v * (1.0 - p1_v))
            db1_acc += tl.sum(tl.where(mask_n, dz1, 0.0), axis=0)
            tl.store(dz_both_ptr + offs_n * (2 * H) + (H + h), dz1, mask=mask_n)
            ddb1_acc += tl.sum(tl.where(mask_n, dy1_dot_v * c1_v, 0.0), axis=0)

            dav_tot = dy0 + dy1
            dv_tot = dy0 * db0 + dy1 * (c1 * db1)
            tl.store(dav_ptr + av_off, dav_tot.to(tl.bfloat16), mask=mask_n[:, None])
            tl.store(dv_diag_ptr + av_off, dv_tot.to(tl.bfloat16), mask=mask_n[:, None])

            base_n += step_n

        tl.store(ddb_part_ptr + bid * (H * 2) + (h * 2 + 0), ddb0_acc)
        tl.store(ddb_part_ptr + bid * (H * 2) + (h * 2 + 1), ddb1_acc)
        tl.store(daux_part_ptr + bid * (H * 3) + (0 * H + h), ds_iso_acc)
        tl.store(daux_part_ptr + bid * (H * 3) + (1 * H + h), db0_acc)
        tl.store(daux_part_ptr + bid * (H * 3) + (2 * H + h), db1_acc)

    @triton.jit
    def _gg_ctw_dav_add_kernel(
        dav_ptr, av_ptr, de_ptr, inv_denom_ptr,
        N, H: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        h = tl.program_id(1)
        d64 = tl.arange(0, 64)
        av_off = ((offs_n * H + h) * 64)[:, None] + d64[None, :]
        dav = tl.load(dav_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
        av = tl.load(av_ptr + av_off, mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
        de = tl.load(de_ptr + offs_n * H + h, mask=mask_n, other=0.0).to(tl.float32)
        inv_d = tl.load(inv_denom_ptr + offs_n * H + h, mask=mask_n, other=0.0).to(tl.float32)
        ds = (de * inv_d)[:, None]
        tl.store(dav_ptr + av_off, (dav + ds * av).to(tl.bfloat16), mask=mask_n[:, None])


# ---------------------------------------------------------------------------
# Autograd Wrappers
# ---------------------------------------------------------------------------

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


class _FusedGGResMixRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, x0: torch.Tensor, skip, r_scale: torch.Tensor,
                x0_scale: torch.Tensor, skip_scale, w: torch.Tensor, eps: float):
        x_c = x.contiguous()
        x0_c = x0.contiguous()
        N, D = x_c.shape
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        has_skip = (skip is not None) and (skip_scale is not None)
        skip_c = skip.contiguous() if has_skip else x_c
        h = torch.empty_like(x_c)
        rstd = torch.empty(N, dtype=torch.float32, device=x.device)
        if N > 0:
            _gg_res_mix_rms_norm_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                x_c, x0_c, skip_c, r_scale, x0_scale, skip_scale if has_skip else r_scale, w,
                h, rstd,
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N, HAS_SKIP=has_skip,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
        ctx.save_for_backward(
            x_c, x0_c,
            skip_c if has_skip else torch.empty(0, device=x.device),
            r_scale, x0_scale,
            skip_scale if has_skip else torch.empty(0, device=x.device),
            w, rstd,
        )
        ctx.has_skip = has_skip
        return h

    @staticmethod
    def backward(ctx, dh: torch.Tensor):
        x_c, x0_c, skip_c, r_scale, x0_scale, skip_scale, w, rstd = ctx.saved_tensors
        N, D = x_c.shape
        BLOCK_D = triton.next_power_of_2(D)
        has_skip = ctx.has_skip
        dh_c = dh.contiguous()
        dx = torch.empty_like(x_c)
        dx0 = torch.empty_like(x0_c)
        dskip = torch.empty_like(skip_c) if has_skip else dx
        if N > 0:
            NUM_SMS = min(PERSIST_SMS if x_c.is_cuda else 16, N)
            dw_part = torch.empty((NUM_SMS, D), dtype=torch.float32, device=x_c.device)
            dscale_part = torch.empty((NUM_SMS, 3), dtype=torch.float32, device=x_c.device)
            _gg_res_mix_rms_norm_bwd_kernel[(NUM_SMS,)](
                dh_c, x_c, x0_c, skip_c if has_skip else x_c,
                r_scale, x0_scale, skip_scale if has_skip else r_scale, w, rstd,
                dx, dx0, dskip, dw_part, dscale_part,
                N,
                D=D, BLOCK_D=BLOCK_D, HAS_SKIP=has_skip, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dscales = dscale_part.sum(dim=0)
            drs = dscales[0].view_as(r_scale).to(r_scale.dtype)
            dxs = dscales[1].view_as(x0_scale).to(x0_scale.dtype)
            dss = dscales[2].view_as(skip_scale).to(skip_scale.dtype) if has_skip else None
            dw = dw_part.sum(dim=0).to(w.dtype)
        else:
            dx.zero_()
            dx0.zero_()
            if has_skip:
                dskip.zero_()
            drs = torch.zeros_like(r_scale)
            dxs = torch.zeros_like(x0_scale)
            dss = torch.zeros_like(skip_scale) if has_skip else None
            dw = torch.zeros_like(w)
        return dx, dx0, dskip if has_skip else None, drs, dxs, dss, dw, None


def fused_gg_res_mix_norm(
    x: torch.Tensor, x0: torch.Tensor, skip,
    r_scale: torch.Tensor, x0_scale: torch.Tensor, skip_scale,
    w: torch.Tensor, eps: float,
) -> torch.Tensor:
    if _use_triton(x) and x.dtype == torch.bfloat16 and N_nonempty(x):
        return _FusedGGResMixRMSNormFn.apply(x, x0, skip, r_scale, x0_scale, skip_scale, w, eps)
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None and skip_scale is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    return fused_rms_norm(x_in, w, eps)


# ---------------------------------------------------------------------------
# 6. Trunk-Wide Fused VE GEMM + Direct-BF16-Leaf Pre / Inter-Layer Post+Pre / Post+Final
# ---------------------------------------------------------------------------

class _VEAllProjFn(torch.autograd.Function):
    """Computes `ve_all = x0 @ W_ve_all_bf16^T` (`[N, L * EKV]`) in 1 single GEMM across all L layers.
    When `direct_leaf=True`, returns BF16 `dw_all` directly for `W_ve_all_bf16` (zero 12x FP32 slice casts!).
    """

    @staticmethod
    def forward(ctx, x0: torch.Tensor, W_ve_all_bf16: torch.Tensor, EKV: int, direct_leaf: bool, *w_ve_params):
        x0_c = x0.contiguous()
        ve_all = torch.mm(x0_c, W_ve_all_bf16.t())
        ctx.save_for_backward(x0_c, W_ve_all_bf16)
        ctx.EKV = int(EKV)
        ctx.direct_leaf = bool(direct_leaf)
        ctx.w_dtypes = [p.dtype for p in w_ve_params]
        return ve_all

    @staticmethod
    def backward(ctx, dve_all: torch.Tensor):
        x0_c, W_ve_all_bf16 = ctx.saved_tensors
        dve_c = dve_all.contiguous()
        dx0 = torch.mm(dve_c, W_ve_all_bf16)
        dw_all_bf16 = torch.mm(dve_c.t(), x0_c)
        if ctx.direct_leaf:
            return (dx0, dw_all_bf16, None, None) + (None,) * len(ctx.w_dtypes)
        EKV = ctx.EKV
        dw_list = [
            dw_all_bf16[l * EKV : (l + 1) * EKV].to(dt)
            for l, dt in enumerate(ctx.w_dtypes)
        ]
        return (dx0, None, None, None, *dw_list)


class _GGPreFn(torch.autograd.Function):
    """Gen-10 Fused per-layer pre-attention: Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Recency + SSMax + PtrSink."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        ve_track_or_none,
        ve_all_detached: torch.Tensor,
        dve_all_box: list,
        W_uvqk_bf16: torch.Tensor,
        w_u,
        w_v,
        w_q,
        w_k,
        ve_gate: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        k_ro_bias,
        ss_gain,
        rec_lin,
        rec_log,
        holo_logit,
        holo_scale_q,
        holo_scale_k,
        atom_q,
        atom_k,
        k_sink,
        holo_cs,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_keep_flat: torch.Tensor,
        log_pos_flat,
        sink_mask_flat,
        layer_idx: int,
        H: int,
        KV: int,
        g_u: int,
        r_dim: int,
        veg_dim: int,
        use_holo: bool,
        use_lexmix_v: bool,
        direct_leaf: bool,
        eps: float,
        v_diag_mode: int = 0,
    ):
        h_c = h.contiguous()
        N, D = h_c.shape
        EU = H * g_u * 64
        EKV = KV * 64
        EQ = H * 64
        v_col_off = EU
        q_col_off = EU + EKV
        ve_col_off = layer_idx * EKV
        Q_SZ = H // 4
        H_HOLO = H - Q_SZ
        vd_mode = int(v_diag_mode)

        proj = torch.mm(h_c, W_uvqk_bf16.t())
        gv = F.linear(h_c[:, :veg_dim].float(), ve_gate.view(KV, veg_dim))

        q_out = torch.empty((N, H, 64), dtype=torch.bfloat16, device=h.device)
        k_out = torch.empty((N, KV, 64), dtype=torch.bfloat16, device=h.device)
        v_out = torch.empty((N, KV, 64), dtype=torch.bfloat16, device=h.device)
        rstd_q = torch.empty((N, H), dtype=torch.float32, device=h.device)
        rstd_k = torch.empty((N, KV), dtype=torch.float32, device=h.device)

        BLOCK_N = 16
        CHUNK_N = 64
        BLOCK_M = 64
        n_tiles = max(1, triton.cdiv(N, BLOCK_N))
        dk_c = doc_keep_flat.contiguous().view(-1)
        has_rope = r_dim == 32
        has_krob = (k_ro_bias is not None) and has_rope
        has_ssmax = (ss_gain is not None) and (log_pos_flat is not None)
        has_rec = (rec_lin is not None) and (rec_log is not None) and (log_pos_flat is not None) and has_rope
        has_sink = (k_sink is not None) and (sink_mask_flat is not None)
        has_holo = bool(use_holo and (holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
        has_lexmix = bool(use_lexmix_v)

        dummy_f = torch.empty(1, dtype=torch.float32, device=h.device)
        dummy_bf = torch.empty(1, dtype=torch.bfloat16, device=h.device)
        dummy_b = torch.empty(1, dtype=torch.bool, device=h.device)
        v_diag_out = torch.empty((N, KV, 64), dtype=torch.bfloat16, device=h.device) if vd_mode != 0 else dummy_bf
        lp_c = log_pos_flat.contiguous().view(-1) if (has_ssmax or has_rec) else dummy_f
        sk_c = sink_mask_flat.contiguous().view(-1) if has_sink else dummy_b
        krob_p = k_ro_bias if has_krob else dummy_f
        ss_p = ss_gain if has_ssmax else dummy_f
        rl_p = rec_lin if has_rec else dummy_f
        rg_p = rec_log if has_rec else dummy_f
        hl_p = holo_logit if has_holo else dummy_f
        hsq_p = holo_scale_q if has_holo else dummy_f
        hsk_p = holo_scale_k if has_holo else dummy_f
        aq_p = atom_q if has_holo else dummy_f
        ak_p = atom_k if has_holo else dummy_f
        ks_p = k_sink if has_sink else dummy_f
        hcs_p = (holo_cs if holo_cs is not None else get_holo_cs(h.device)) if has_holo else dummy_f

        y_unit = dummy_bf
        rstd_holo = dummy_f

        if N > 0:
            x_holo = torch.empty((2, H_HOLO, N, 32), dtype=torch.bfloat16, device=h.device) if has_holo else dummy_bf
            _gg_qk_rope_ssmax_fwd_kernel[(n_tiles, H + KV)](
                proj, q_norm, k_norm, krob_p, cos, sin,
                lp_c, ss_p, rl_p, rg_p, sk_c, ks_p,
                ve_all_detached, aq_p, ak_p,
                q_out, k_out, x_holo, rstd_q, rstd_k,
                proj.stride(0), cos.stride(0), ve_all_detached.stride(0), q_col_off, ve_col_off,
                N, float(eps),
                H=H, KV=KV, Q_SZ=Q_SZ, BLOCK_N=BLOCK_N,
                HAS_ROPE=has_rope, HAS_K_RO_BIAS=has_krob, USE_SSMAX=has_ssmax, USE_RECENCY=has_rec,
                HAS_SINK=has_sink, USE_HOLO=has_holo,
                num_warps=4,
            )
            if has_holo:
                M = triton.cdiv(N, CHUNK_N)
                chunk_ar = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h.device)
                chunk_ai = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h.device)
                chunk_sr = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h.device)
                chunk_si = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h.device)
                init_r = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h.device)
                init_i = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h.device)
                y_unit = torch.empty((2, H_HOLO, N, 32), dtype=torch.bfloat16, device=h.device)
                rstd_holo = torch.empty((2, H_HOLO, N), dtype=torch.float32, device=h.device)

                _gg_holo_scan_pass1_fwd_kernel[(M, H_HOLO, 2)](
                    x_holo, dk_c, hl_p, hcs_p,
                    chunk_ar, chunk_ai, chunk_sr, chunk_si,
                    N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
                    num_warps=4,
                )
                _gg_holo_carry_fwd_kernel[(H_HOLO, 2)](
                    chunk_ar, chunk_ai, chunk_sr, chunk_si,
                    init_r, init_i,
                    M, H_HOLO=H_HOLO, BLOCK_M=BLOCK_M,
                    num_warps=4,
                )
                _gg_holo_scan_pass2_fwd_kernel[(M, H_HOLO, 2)](
                    x_holo, dk_c, sk_c, lp_c,
                    hl_p, hcs_p, hsq_p, hsk_p, ss_p, ks_p,
                    init_r, init_i,
                    q_out, k_out, y_unit, rstd_holo,
                    N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
                    USE_SSMAX=has_ssmax, HAS_SINK=has_sink, SAVE_BF16=True,
                    num_warps=4,
                )
                del x_holo, chunk_ar, chunk_ai, chunk_sr, chunk_si, init_r, init_i

            _gg_v_ve_fwd_kernel[(n_tiles, KV)](
                proj, ve_all_detached, gv, sk_c, v_out, v_diag_out,
                proj.stride(0), ve_all_detached.stride(0), v_col_off, ve_col_off,
                N, KV=KV, BLOCK_N=BLOCK_N, HAS_SINK=has_sink, USE_LEXMIX_V=has_lexmix,
                V_DIAG_MODE=vd_mode,
                num_warps=4,
            )

        ctx.save_for_backward(
            h_c, proj, ve_all_detached, W_uvqk_bf16,
            ve_gate, q_norm, k_norm, ss_p, hl_p, hsq_p, hsk_p, aq_p, ak_p, ks_p, hcs_p,
            cos, sin, dk_c, lp_c, sk_c, rstd_q, rstd_k, gv, y_unit, rstd_holo,
        )
        ctx.dve_all_box = dve_all_box
        ctx.is_ve_owner = ve_track_or_none is not None
        ctx.layer_idx = layer_idx
        ctx.H, ctx.KV, ctx.g_u = H, KV, g_u
        ctx.EU, ctx.EKV, ctx.EQ = EU, EKV, EQ
        ctx.veg_dim = veg_dim
        ctx.has_rope = has_rope
        ctx.has_krob = has_krob
        ctx.has_ssmax = has_ssmax
        ctx.has_rec = has_rec
        ctx.has_holo = has_holo
        ctx.has_lexmix = has_lexmix
        ctx.has_sink = has_sink
        ctx.v_diag_mode = vd_mode
        ctx.direct_leaf = bool(direct_leaf)
        ctx.krob_none = k_ro_bias is None
        ctx.ss_none = ss_gain is None
        ctx.rec_none = (rec_lin is None) or (rec_log is None)
        ctx.holo_none = holo_logit is None
        ctx.ksink_none = k_sink is None
        ctx.krob_dtype = k_ro_bias.dtype if k_ro_bias is not None else torch.float32
        ctx.ss_dtype = ss_gain.dtype if ss_gain is not None else torch.float32
        ctx.rec_dtypes = (
            (rec_lin.dtype, rec_log.dtype)
            if (rec_lin is not None and rec_log is not None)
            else (torch.float32, torch.float32)
        )
        ctx.holo_dtypes = (
            (holo_logit.dtype, holo_scale_q.dtype, holo_scale_k.dtype, atom_q.dtype, atom_k.dtype)
            if holo_logit is not None
            else (torch.float32,) * 5
        )
        ctx.ksink_dtype = k_sink.dtype if k_sink is not None else torch.float32
        ctx.w_dtypes = (
            (w_u.dtype, w_v.dtype, w_q.dtype, w_k.dtype)
            if (not direct_leaf and w_u is not None)
            else (torch.bfloat16,) * 4
        )
        return proj, q_out, k_out, v_out, v_diag_out

    @staticmethod
    def backward(ctx, dproj_in: torch.Tensor, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, dv_diag=None):
        (
            h_c, proj, ve_all_detached, W_uvqk_bf16,
            ve_gate, q_norm, k_norm, ss_p, hl_p, hsq_p, hsk_p, aq_p, ak_p, ks_p, hcs_p,
            cos, sin, dk_c, lp_c, sk_c, rstd_q, rstd_k, gv, y_unit, rstd_holo,
        ) = ctx.saved_tensors
        N, D = h_c.shape
        H, KV = ctx.H, ctx.KV
        EU, EKV, EQ = ctx.EU, ctx.EKV, ctx.EQ
        Q_SZ = H // 4
        H_HOLO = H - Q_SZ
        v_col_off = EU
        q_col_off = EU + EKV
        ve_col_off = ctx.layer_idx * EKV
        veg_dim = ctx.veg_dim

        dproj = dproj_in if (dproj_in.is_contiguous() and dproj_in.shape == proj.shape) else dproj_in.contiguous()
        if ctx.dve_all_box[0] is None:
            ctx.dve_all_box[0] = torch.empty_like(ve_all_detached)
        dve_all_buf = ctx.dve_all_box[0]

        BLOCK_N = 16
        CHUNK_N = 64
        BLOCK_M = 64
        n_tiles = max(1, triton.cdiv(N, BLOCK_N))
        NUM_BLOCKS = min(256 if h_c.is_cuda else 8, n_tiles)

        dq_c = dq.contiguous()
        dk_t = dk.contiguous()
        dv_c = dv.contiguous()
        vd_mode = ctx.v_diag_mode
        dv_diag_c = dv_diag.contiguous() if (vd_mode != 0 and dv_diag is not None) else dv_c
        dgv = torch.empty_like(gv)

        dk_ro_bias = dss_gain = drec_lin = drec_log = dk_sink = None
        dholo_logit = dholo_sq = dholo_sk = datom_q = datom_k = None

        if N > 0:
            dqn_part = torch.empty((NUM_BLOCKS, EQ), dtype=torch.float32, device=h_c.device)
            dkn_part = torch.empty((NUM_BLOCKS, EKV), dtype=torch.float32, device=h_c.device)
            dkrob_part = torch.empty((NUM_BLOCKS, KV * 32), dtype=torch.float32, device=h_c.device) if ctx.has_krob else lp_c
            dss_part = torch.empty((NUM_BLOCKS, H), dtype=torch.float32, device=h_c.device) if ctx.has_ssmax else lp_c
            drl_part = torch.empty((NUM_BLOCKS, H), dtype=torch.float32, device=h_c.device) if ctx.has_rec else lp_c
            drg_part = torch.empty((NUM_BLOCKS, H), dtype=torch.float32, device=h_c.device) if ctx.has_rec else lp_c
            dksink_part = torch.empty((NUM_BLOCKS, EKV), dtype=torch.float32, device=h_c.device) if ctx.has_sink else lp_c

            dx_holo = torch.empty((2, H_HOLO, N, 32), dtype=torch.bfloat16, device=h_c.device) if ctx.has_holo else dq_c
            dss_holo_part = None
            dksink_hi_part = None

            if ctx.has_holo:
                M = triton.cdiv(N, CHUNK_N)
                b_ar = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h_c.device)
                b_ai = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h_c.device)
                b_sr = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h_c.device)
                b_si = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h_c.device)
                b_init_r = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h_c.device)
                b_init_i = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=h_c.device)
                dscale_part = torch.empty((2, M, H_HOLO), dtype=torch.float32, device=h_c.device)
                dgamma_part = torch.empty((2, M, H_HOLO), dtype=torch.float32, device=h_c.device)
                dss_holo_part = torch.empty((M, H_HOLO), dtype=torch.float32, device=h_c.device) if ctx.has_ssmax else lp_c
                dksink_hi_part = torch.empty((M, H_HOLO, 32), dtype=torch.float32, device=h_c.device) if ctx.has_sink else lp_c

                _gg_holo_scan_pass1_bwd_kernel[(M, H_HOLO, 2)](
                    dq_c, dk_t, y_unit, rstd_holo, dk_c, sk_c, lp_c,
                    hl_p, hcs_p, hsq_p, hsk_p, ss_p,
                    b_ar, b_ai, b_sr, b_si,
                    dscale_part, dss_holo_part, dksink_hi_part,
                    N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
                    USE_SSMAX=ctx.has_ssmax, HAS_SINK=ctx.has_sink,
                    num_warps=4,
                )
                _gg_holo_carry_bwd_kernel[(H_HOLO, 2)](
                    b_ar, b_ai, b_sr, b_si,
                    b_init_r, b_init_i,
                    M, H_HOLO=H_HOLO, BLOCK_M=BLOCK_M,
                    num_warps=4,
                )
                _gg_holo_scan_pass2_bwd_kernel[(M, H_HOLO, 2)](
                    dq_c, dk_t, y_unit, rstd_holo, dk_c, sk_c, lp_c,
                    hl_p, hcs_p, hsq_p, hsk_p, ss_p,
                    b_init_r, b_init_i,
                    dx_holo, dgamma_part,
                    N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
                    USE_SSMAX=ctx.has_ssmax, HAS_SINK=ctx.has_sink, SAVE_BF16=True,
                    num_warps=4,
                )
                del b_ar, b_ai, b_sr, b_si, b_init_r, b_init_i

                dhl_dt, dhsq_dt, dhsk_dt, daq_dt, dak_dt = ctx.holo_dtypes
                dholo_logit = torch.zeros(H, dtype=dhl_dt, device=h_c.device)
                dholo_logit[Q_SZ:] = dgamma_part.sum(dim=(0, 1)).to(dhl_dt)
                dholo_sq = torch.zeros(H, dtype=dhsq_dt, device=h_c.device)
                dholo_sq[Q_SZ:] = dscale_part[0].sum(dim=0).to(dhsq_dt)
                dholo_sk = torch.zeros(H, dtype=dhsk_dt, device=h_c.device)
                dholo_sk[Q_SZ:] = dscale_part[1].sum(dim=0).to(dhsk_dt)

            _gg_qk_rope_ssmax_bwd_kernel[(NUM_BLOCKS, H + KV)](
                dq_c, dk_t, dx_holo, proj, ve_all_detached,
                q_norm, k_norm, cos, sin,
                lp_c, ss_p, aq_p, sk_c,
                rstd_q, rstd_k,
                dproj, dqn_part, dkn_part, dkrob_part, dss_part, drl_part, drg_part, dksink_part,
                proj.stride(0), dproj.stride(0), cos.stride(0), ve_all_detached.stride(0), q_col_off, ve_col_off,
                N,
                H=H, KV=KV, Q_SZ=Q_SZ, BLOCK_N=BLOCK_N,
                HAS_ROPE=ctx.has_rope, HAS_K_RO_BIAS=ctx.has_krob, USE_SSMAX=ctx.has_ssmax, USE_RECENCY=ctx.has_rec,
                HAS_SINK=ctx.has_sink, USE_HOLO=ctx.has_holo, NUM_BLOCKS=NUM_BLOCKS,
                num_warps=4,
            )

            daq_part = torch.empty((NUM_BLOCKS, KV), dtype=torch.float32, device=h_c.device) if ctx.has_holo else lp_c
            dak_part = torch.empty((NUM_BLOCKS, KV), dtype=torch.float32, device=h_c.device) if ctx.has_holo else lp_c
            _gg_v_ve_bwd_kernel[(NUM_BLOCKS, KV)](
                dv_c, dv_diag_c, proj, ve_all_detached, gv, sk_c,
                dq_c, dk_t, dx_holo, lp_c, ss_p, aq_p, ak_p,
                dproj, dve_all_buf, dgv, daq_part, dak_part,
                proj.stride(0), dproj.stride(0), ve_all_detached.stride(0), dve_all_buf.stride(0),
                v_col_off, ve_col_off, ve_col_off,
                N,
                H=H, KV=KV, Q_SZ=Q_SZ, BLOCK_N=BLOCK_N, NUM_BLOCKS=NUM_BLOCKS,
                HAS_SINK=ctx.has_sink, USE_LEXMIX_V=ctx.has_lexmix,
                USE_HOLO=ctx.has_holo, USE_SSMAX=ctx.has_ssmax, V_DIAG_MODE=vd_mode,
                num_warps=4,
            )

            dqn = dqn_part.sum(dim=0).to(q_norm.dtype)
            dkn = dkn_part.sum(dim=0).to(k_norm.dtype)
            if ctx.has_krob:
                dk_ro_bias = dkrob_part.sum(dim=0).to(ctx.krob_dtype)
            if ctx.has_holo:
                datom_q = daq_part.sum(dim=0).to(ctx.holo_dtypes[3])
                datom_k = dak_part.sum(dim=0).to(ctx.holo_dtypes[4])
            if ctx.has_ssmax:
                dss_f = dss_part.sum(dim=0)
                if ctx.has_holo:
                    dss_f[Q_SZ:] = dss_f[Q_SZ:] + dss_holo_part.sum(dim=0)
                dss_gain = dss_f.to(ctx.ss_dtype)
            if ctx.has_rec:
                drec_lin = drl_part.sum(dim=0).to(ctx.rec_dtypes[0])
                drec_log = drg_part.sum(dim=0).to(ctx.rec_dtypes[1])
            if ctx.has_sink:
                dks_f = dksink_part.sum(dim=0)
                if ctx.has_holo:
                    dks_f.view(KV, 64)[Q_SZ:, 32:] = dks_f.view(KV, 64)[Q_SZ:, 32:] + dksink_hi_part.sum(dim=0)
                dk_sink = dks_f.to(ctx.ksink_dtype)
        else:
            dqn = torch.zeros_like(q_norm)
            dkn = torch.zeros_like(k_norm)
            dgv.zero_()

        if dk_ro_bias is None and not ctx.krob_none:
            dk_ro_bias = torch.zeros(KV * 32, dtype=ctx.krob_dtype, device=h_c.device)
        if dss_gain is None and not ctx.ss_none:
            dss_gain = torch.zeros(H, dtype=ctx.ss_dtype, device=h_c.device)
        if drec_lin is None and not ctx.rec_none:
            drec_lin = torch.zeros(H, dtype=ctx.rec_dtypes[0], device=h_c.device)
            drec_log = torch.zeros(H, dtype=ctx.rec_dtypes[1], device=h_c.device)
        if dholo_logit is None and not ctx.holo_none:
            dhl_dt, dhsq_dt, dhsk_dt, daq_dt, dak_dt = ctx.holo_dtypes
            dholo_logit = torch.zeros(H, dtype=dhl_dt, device=h_c.device)
            dholo_sq = torch.zeros(H, dtype=dhsq_dt, device=h_c.device)
            dholo_sk = torch.zeros(H, dtype=dhsk_dt, device=h_c.device)
            datom_q = torch.zeros(H, dtype=daq_dt, device=h_c.device)
            datom_k = torch.zeros(H, dtype=dak_dt, device=h_c.device)
        if dk_sink is None and not ctx.ksink_none:
            dk_sink = torch.zeros(EKV, dtype=ctx.ksink_dtype, device=h_c.device)

        dh = torch.mm(dproj, W_uvqk_bf16)
        veg_2d = ve_gate.view(KV, veg_dim)
        dh[:, :veg_dim].add_((dgv @ veg_2d.float()).to(dh.dtype))
        dve_gate = (dgv.t() @ h_c[:, :veg_dim].float()).reshape_as(ve_gate).to(ve_gate.dtype)

        dw_all = torch.mm(dproj.t(), h_c)
        if ctx.direct_leaf:
            dw_uvqk_ret = dw_all
            dw_u = dw_v = dw_q = dw_k = None
        else:
            dw_uvqk_ret = None
            dt_u, dt_v, dt_q, dt_k = ctx.w_dtypes
            dw_u = dw_all[:EU].to(dt_u)
            dw_v = dw_all[EU : EU + EKV].to(dt_v)
            dw_q = dw_all[EU + EKV : EU + EKV + EQ].to(dt_q)
            dw_k = dw_all[EU + EKV + EQ :].to(dt_k)

        dve_ret = ctx.dve_all_box[0] if ctx.is_ve_owner else None
        if ctx.is_ve_owner:
            ctx.dve_all_box[0] = None

        return (
            dh, dve_ret, None, None,
            dw_uvqk_ret, dw_u, dw_v, dw_q, dw_k,
            dve_gate, dqn, dkn, dk_ro_bias,
            dss_gain, drec_lin, drec_log,
            dholo_logit, dholo_sq, dholo_sk, datom_q, datom_k, dk_sink,
            None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None,
        )


def _ctw_gate_fwd(proj, av_c, v_c, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H, KV, g_u, has_ctw):
    N = av_c.shape[0]
    EU = H * g_u * 64
    G_Q = H // KV
    gated = torch.empty((N, EU), dtype=torch.bfloat16, device=av_c.device)
    BLOCK_N = 16
    n_tiles = max(1, triton.cdiv(N, BLOCK_N))
    if has_ctw and N > 0:
        evid = torch.empty((N, H), dtype=torch.float32, device=av_c.device)
        inv_denom = torch.empty((N, H), dtype=torch.float32, device=av_c.device)
        _gg_av_evid_fwd_kernel[(n_tiles, H)](
            av_c, evid, inv_denom,
            N, H=H, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        w_both = torch.cat([w_ctw0.view(H, H), w_ctw1.view(H, H)], dim=0).float()
        b_both = torch.cat([b_ctw0, b_ctw1], dim=0).float()
        z_both = F.linear(evid, w_both, b_both).contiguous()
        _gg_gau_gate_ctw_fwd_kernel[(n_tiles, H)](
            proj, av_c, v_c, diag_beta, z_both, s_iso, gated,
            proj.stride(0), gated.stride(0),
            N, H=H, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
    else:
        evid = torch.empty(0, dtype=torch.float32, device=av_c.device)
        inv_denom = torch.empty(0, dtype=torch.float32, device=av_c.device)
        z_both = torch.empty(0, dtype=torch.float32, device=av_c.device)
        if N > 0:
            _gg_gau_gate_fwd_kernel[(n_tiles, H)](
                proj, av_c, v_c, diag_beta, gated,
                proj.stride(0), gated.stride(0),
                N, H=H, KV=KV, G_Q=G_Q, G_U=g_u, BLOCK_N=BLOCK_N,
                num_warps=4,
            )
    return gated, evid, inv_denom, z_both


def _ctw_gate_bwd(
    dgated, proj, av_c, v_c, diag_beta,
    w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
    evid, inv_denom, z_both,
    H, KV, g_u, has_ctw, ctw_none, ctw_dtypes,
):
    N = av_c.shape[0]
    G_Q = H // KV
    dproj = torch.empty_like(proj)
    dav = torch.empty_like(av_c)
    dv_diag = torch.empty_like(v_c)
    BLOCK_N = 16
    n_tiles = max(1, triton.cdiv(N, BLOCK_N))
    NUM_BLOCKS = min(256 if av_c.is_cuda else 8, n_tiles)

    dw_ctw0 = db_ctw0 = dw_ctw1 = db_ctw1 = ds_iso = None
    if N > 0:
        ddb_part = torch.empty((NUM_BLOCKS, H * g_u), dtype=torch.float32, device=av_c.device)
        if has_ctw:
            dz_both = torch.empty((N, 2 * H), dtype=torch.float32, device=av_c.device)
            daux_part = torch.empty((NUM_BLOCKS, 3 * H), dtype=torch.float32, device=av_c.device)
            _gg_gau_gate_ctw_bwd_kernel[(NUM_BLOCKS, H)](
                dgated, proj, av_c, v_c, diag_beta, z_both, s_iso,
                dproj, dav, dv_diag, dz_both, ddb_part, daux_part,
                dgated.stride(0), proj.stride(0), dproj.stride(0),
                N, H=H, BLOCK_N=BLOCK_N, NUM_BLOCKS=NUM_BLOCKS,
                num_warps=4,
            )
            ddiag_beta = ddb_part.sum(dim=0).to(diag_beta.dtype)
            daux = daux_part.sum(dim=0)
            dt0, dtb0, dt1, dtb1, dt_s = ctw_dtypes
            ds_iso = daux[:H].to(dt_s)
            db_ctw0 = daux[H : 2 * H].to(dtb0)
            db_ctw1 = daux[2 * H :].to(dtb1)
            dw_both = dz_both.t() @ evid
            dw_ctw0 = dw_both[:H].reshape_as(w_ctw0).to(dt0)
            dw_ctw1 = dw_both[H:].reshape_as(w_ctw1).to(dt1)
            w_both = torch.cat([w_ctw0.view(H, H), w_ctw1.view(H, H)], dim=0).float()
            de = (dz_both @ w_both).contiguous()
            _gg_ctw_dav_add_kernel[(n_tiles, H)](
                dav, av_c, de, inv_denom,
                N, H=H, BLOCK_N=BLOCK_N,
                num_warps=4,
            )
        else:
            _gg_gau_gate_bwd_kernel[(NUM_BLOCKS, KV)](
                dgated, proj, av_c, v_c, diag_beta,
                dproj, dav, dv_diag, ddb_part,
                dgated.stride(0), proj.stride(0), dproj.stride(0),
                N, H=H, KV=KV, G_Q=G_Q, G_U=g_u,
                BLOCK_N=BLOCK_N, NUM_BLOCKS=NUM_BLOCKS,
                num_warps=4,
            )
            ddiag_beta = ddb_part.sum(dim=0).to(diag_beta.dtype)
    else:
        dproj.zero_()
        dav.zero_()
        dv_diag.zero_()
        ddiag_beta = torch.zeros_like(diag_beta)
        if not ctw_none:
            dt0, dtb0, dt1, dtb1, dt_s = ctw_dtypes
            dw_ctw0 = torch.zeros(H * H, dtype=dt0, device=av_c.device)
            db_ctw0 = torch.zeros(H, dtype=dtb0, device=av_c.device)
            dw_ctw1 = torch.zeros(H * H, dtype=dt1, device=av_c.device)
            db_ctw1 = torch.zeros(H, dtype=dtb1, device=av_c.device)
            ds_iso = torch.zeros(H, dtype=dt_s, device=av_c.device)
    return dproj, dav, dv_diag, ddiag_beta, dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso


class _GGPostPreFusedFn(torch.autograd.Function):
    """Gen-9 Inter-Layer Fused `Post(l) + PreNorm(l+1)`:
      - Fused `IsoCTW` gating -> `o = gated @ W_o_bf16^T`
      - Single tiled `BLOCK_N=4` Triton kernel computes `x_next = x + RMSNorm(o, post_ln)` AND
        `h_next = RMSNorm(rs * x_next + xs * x0 (+ ss * skip_next), in_ln_next)` directly from registers!
      - Supports `skip_is_self=True` for the `L/2-1 -> L/2` U-Net bottleneck (where `skip_next` IS `x_next`).
      - Backward runs ONE persistent `132`-CTA kernel eliminating `dx_next` HBM round-trip!
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        proj: torch.Tensor,
        av: torch.Tensor,
        v_out: torch.Tensor,
        diag_beta: torch.Tensor,
        w_ctw0,
        b_ctw0,
        w_ctw1,
        b_ctw1,
        s_iso,
        W_o_bf16: torch.Tensor,
        w_o,
        post_ln: torch.Tensor,
        x0: torch.Tensor,
        skip_next,
        rs_next: torch.Tensor,
        xs_next: torch.Tensor,
        ss_next,
        in_ln_next: torch.Tensor,
        H: int,
        KV: int,
        g_u: int,
        use_ctw: bool,
        skip_is_self: bool,
        direct_leaf: bool,
        eps: float,
    ):
        x_c = x.contiguous()
        av_c = av.contiguous()
        v_c = v_out.contiguous()
        x0_c = x0.contiguous()
        N, D = x_c.shape
        has_ctw = bool(use_ctw and w_ctw0 is not None and s_iso is not None and g_u == 2 and H == KV)
        has_skip = bool(ss_next is not None and (skip_is_self or skip_next is not None))
        skip_c = skip_next.contiguous() if (has_skip and not skip_is_self) else x_c

        gated, evid, inv_denom, z_both = _ctw_gate_fwd(
            proj, av_c, v_c, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H, KV, g_u, has_ctw
        )
        o = torch.mm(gated, W_o_bf16.t())

        x_next = torch.empty_like(x_c)
        h_next = torch.empty_like(x_c)
        rstd_o = torch.empty(N, dtype=torch.float32, device=x.device)
        rstd_in = torch.empty(N, dtype=torch.float32, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        if N > 0:
            _gg_post_pre_fused_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                x_c, o, post_ln, x0_c, skip_c, rs_next, xs_next, ss_next if has_skip else rs_next, in_ln_next,
                x_next, h_next, rstd_o, rstd_in,
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                HAS_SKIP=has_skip, SKIP_IS_SELF=bool(skip_is_self and has_skip),
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )

        dummy = torch.empty(0, dtype=torch.float32, device=x.device)
        ctx.save_for_backward(
            proj, av_c, v_c, diag_beta,
            w_ctw0 if has_ctw else dummy,
            b_ctw0 if has_ctw else dummy,
            w_ctw1 if has_ctw else dummy,
            b_ctw1 if has_ctw else dummy,
            s_iso if has_ctw else dummy,
            evid, inv_denom, z_both,
            W_o_bf16, gated, o, post_ln, rstd_o,
            x_next, x0_c,
            skip_c if (has_skip and not skip_is_self) else dummy,
            rs_next, xs_next,
            ss_next if has_skip else dummy,
            in_ln_next, rstd_in,
        )
        ctx.H, ctx.KV, ctx.g_u = H, KV, g_u
        ctx.has_ctw = has_ctw
        ctx.has_skip = has_skip
        ctx.skip_is_self = bool(skip_is_self and has_skip)
        ctx.direct_leaf = bool(direct_leaf)
        ctx.ctw_none = (w_ctw0 is None) or (s_iso is None)
        ctx.ctw_dtypes = (
            (w_ctw0.dtype, b_ctw0.dtype, w_ctw1.dtype, b_ctw1.dtype, s_iso.dtype)
            if (w_ctw0 is not None and s_iso is not None)
            else (torch.float32,) * 5
        )
        ctx.w_o_dtype = w_o.dtype if (not direct_leaf and w_o is not None) else torch.bfloat16
        return x_next, h_next

    @staticmethod
    def backward(ctx, dx_next, dh_next):
        (
            proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            W_o_bf16, gated, o, post_ln, rstd_o,
            x_next, x0_c, skip_c, rs_next, xs_next, ss_next, in_ln_next, rstd_in,
        ) = ctx.saved_tensors
        N, D = o.shape
        has_skip = ctx.has_skip
        skip_is_self = ctx.skip_is_self
        has_dx_next = dx_next is not None
        dx_next_c = dx_next.contiguous() if has_dx_next else x_next
        dh_next_c = dh_next.contiguous() if dh_next is not None else torch.zeros_like(x_next)

        dx_out = torch.empty_like(o)
        do_out = torch.empty_like(o)
        dx0_out = torch.empty_like(x0_c)
        dskip_out = torch.empty_like(skip_c) if (has_skip and not skip_is_self) else dx_out
        BLOCK_D = triton.next_power_of_2(D)

        if N > 0:
            NUM_SMS = min(PERSIST_SMS if o.is_cuda else 16, N)
            dln_part = torch.empty((NUM_SMS * 2, D), dtype=torch.float32, device=o.device)
            dscale_part = torch.empty((NUM_SMS, 3), dtype=torch.float32, device=o.device)
            _gg_post_pre_fused_bwd_kernel[(NUM_SMS,)](
                dx_next_c, dh_next_c,
                x_next, o, post_ln, rstd_o,
                x0_c, skip_c if (has_skip and not skip_is_self) else x_next,
                rs_next, xs_next, ss_next if has_skip else rs_next, in_ln_next, rstd_in,
                dx_out, do_out, dx0_out, dskip_out, dln_part, dscale_part,
                N,
                D=D, BLOCK_D=BLOCK_D,
                HAS_SKIP=has_skip, SKIP_IS_SELF=skip_is_self, HAS_DX_NEXT=has_dx_next,
                NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dln_2 = dln_part.view(NUM_SMS, 2, D).sum(dim=0)
            dpost_ln = dln_2[0].to(post_ln.dtype)
            din_ln_next = dln_2[1].to(in_ln_next.dtype)
            dscales = dscale_part.sum(dim=0)
            drs_next = dscales[0].view_as(rs_next).to(rs_next.dtype)
            dxs_next = dscales[1].view_as(xs_next).to(xs_next.dtype)
            dss_next = dscales[2].view_as(ss_next).to(ss_next.dtype) if has_skip else None
        else:
            dx_out.zero_()
            do_out.zero_()
            dx0_out.zero_()
            if has_skip and not skip_is_self:
                dskip_out.zero_()
            dpost_ln = torch.zeros_like(post_ln)
            din_ln_next = torch.zeros_like(in_ln_next)
            drs_next = torch.zeros_like(rs_next)
            dxs_next = torch.zeros_like(xs_next)
            dss_next = torch.zeros_like(ss_next) if has_skip else None

        dgated = torch.mm(do_out, W_o_bf16)
        dw_o_bf16 = torch.mm(do_out.t(), gated)
        if ctx.direct_leaf:
            dw_o_leaf = dw_o_bf16
            dw_o_fp = None
        else:
            dw_o_leaf = None
            dw_o_fp = dw_o_bf16.to(ctx.w_o_dtype)

        dproj, dav, dv_diag, ddiag_beta, dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso = _ctw_gate_bwd(
            dgated, proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            ctx.H, ctx.KV, ctx.g_u, ctx.has_ctw, ctx.ctw_none, ctx.ctw_dtypes,
        )

        return (
            dx_out, dproj, dav, dv_diag, ddiag_beta,
            dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso,
            dw_o_leaf, dw_o_fp, dpost_ln,
            dx0_out, dskip_out if (has_skip and not skip_is_self) else None,
            drs_next, dxs_next, dss_next, din_ln_next,
            None, None, None, None, None, None, None,
        )


class _GGPostFinalNormFn(torch.autograd.Function):
    """Gen-9 Fused `Post(L-1) + FinalRMSNorm`: computes `x_final` in registers without ever writing it to HBM!"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        proj: torch.Tensor,
        av: torch.Tensor,
        v_out: torch.Tensor,
        diag_beta: torch.Tensor,
        w_ctw0,
        b_ctw0,
        w_ctw1,
        b_ctw1,
        s_iso,
        W_o_bf16: torch.Tensor,
        w_o,
        post_ln: torch.Tensor,
        final_ln: torch.Tensor,
        H: int,
        KV: int,
        g_u: int,
        use_ctw: bool,
        direct_leaf: bool,
        eps: float,
    ):
        x_c = x.contiguous()
        av_c = av.contiguous()
        v_c = v_out.contiguous()
        N, D = x_c.shape
        has_ctw = bool(use_ctw and w_ctw0 is not None and s_iso is not None and g_u == 2 and H == KV)

        gated, evid, inv_denom, z_both = _ctw_gate_fwd(
            proj, av_c, v_c, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H, KV, g_u, has_ctw
        )
        o = torch.mm(gated, W_o_bf16.t())

        h_final = torch.empty_like(x_c)
        rstd_o = torch.empty(N, dtype=torch.float32, device=x.device)
        rstd_f = torch.empty(N, dtype=torch.float32, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        if N > 0:
            _gg_post_final_norm_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                x_c, o, post_ln, final_ln,
                h_final, rstd_o, rstd_f,
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )

        dummy = torch.empty(0, dtype=torch.float32, device=x.device)
        ctx.save_for_backward(
            proj, av_c, v_c, diag_beta,
            w_ctw0 if has_ctw else dummy,
            b_ctw0 if has_ctw else dummy,
            w_ctw1 if has_ctw else dummy,
            b_ctw1 if has_ctw else dummy,
            s_iso if has_ctw else dummy,
            evid, inv_denom, z_both,
            W_o_bf16, gated, x_c, o, post_ln, final_ln, rstd_o, rstd_f,
        )
        ctx.H, ctx.KV, ctx.g_u = H, KV, g_u
        ctx.has_ctw = has_ctw
        ctx.direct_leaf = bool(direct_leaf)
        ctx.ctw_none = (w_ctw0 is None) or (s_iso is None)
        ctx.ctw_dtypes = (
            (w_ctw0.dtype, b_ctw0.dtype, w_ctw1.dtype, b_ctw1.dtype, s_iso.dtype)
            if (w_ctw0 is not None and s_iso is not None)
            else (torch.float32,) * 5
        )
        ctx.w_o_dtype = w_o.dtype if (not direct_leaf and w_o is not None) else torch.bfloat16
        return h_final

    @staticmethod
    def backward(ctx, dh_final: torch.Tensor):
        (
            proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            W_o_bf16, gated, x_c, o, post_ln, final_ln, rstd_o, rstd_f,
        ) = ctx.saved_tensors
        N, D = o.shape
        dh_c = dh_final.contiguous()
        dx_out = torch.empty_like(o)
        do_out = torch.empty_like(o)
        BLOCK_D = triton.next_power_of_2(D)

        if N > 0:
            NUM_SMS = min(PERSIST_SMS if o.is_cuda else 16, N)
            dln_part = torch.empty((NUM_SMS * 2, D), dtype=torch.float32, device=o.device)
            _gg_post_final_norm_bwd_kernel[(NUM_SMS,)](
                dh_c, x_c, o, post_ln, final_ln, rstd_o, rstd_f,
                dx_out, do_out, dln_part,
                N,
                D=D, BLOCK_D=BLOCK_D, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dln_2 = dln_part.view(NUM_SMS, 2, D).sum(dim=0)
            dpost_ln = dln_2[0].to(post_ln.dtype)
            dfinal_ln = dln_2[1].to(final_ln.dtype)
        else:
            dx_out.zero_()
            do_out.zero_()
            dpost_ln = torch.zeros_like(post_ln)
            dfinal_ln = torch.zeros_like(final_ln)

        dgated = torch.mm(do_out, W_o_bf16)
        dw_o_bf16 = torch.mm(do_out.t(), gated)
        if ctx.direct_leaf:
            dw_o_leaf = dw_o_bf16
            dw_o_fp = None
        else:
            dw_o_leaf = None
            dw_o_fp = dw_o_bf16.to(ctx.w_o_dtype)

        dproj, dav, dv_diag, ddiag_beta, dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso = _ctw_gate_bwd(
            dgated, proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            ctx.H, ctx.KV, ctx.g_u, ctx.has_ctw, ctx.ctw_none, ctx.ctw_dtypes,
        )

        return (
            dx_out, dproj, dav, dv_diag, ddiag_beta,
            dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso,
            dw_o_leaf, dw_o_fp, dpost_ln, dfinal_ln,
            None, None, None, None, None, None,
        )


# ---------------------------------------------------------------------------
# 7. Fused SwiGLU MLP + Inter-Layer Post+Pre / Post+Final Norm (Hybrid Copy-GAU)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _silu_mul_fwd_kernel(
        gu_ptr, act_ptr,
        stride_gun, stride_an,
        N, D_FF: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < D_FF)
        g = tl.load(gu_ptr + offs_n[:, None] * stride_gun + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + offs_n[:, None] * stride_gun + (D_FF + offs_k[None, :]), mask=mask, other=0.0).to(tl.float32)
        act = (g * tl.sigmoid(g)) * u
        tl.store(act_ptr + offs_n[:, None] * stride_an + offs_k[None, :], act.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(
        dact_ptr, gu_ptr, dgu_ptr,
        stride_dan, stride_gun, stride_dgun,
        N, D_FF: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < D_FF)
        da = tl.load(dact_ptr + offs_n[:, None] * stride_dan + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gu_ptr + offs_n[:, None] * stride_gun + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + offs_n[:, None] * stride_gun + (D_FF + offs_k[None, :]), mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        dg = da * u * dsilu
        du = da * silu
        tl.store(dgu_ptr + offs_n[:, None] * stride_dgun + offs_k[None, :], dg.to(tl.bfloat16), mask=mask)
        tl.store(dgu_ptr + offs_n[:, None] * stride_dgun + (D_FF + offs_k[None, :]), du.to(tl.bfloat16), mask=mask)


class _SwiGLUPostPreFusedFn(torch.autograd.Function):
    """Fused SwiGLU MLP (`W_gu`, `SiLU*up`, `W_down`) + Post-MLP-Norm + Next-Layer ResMix Pre-Norm."""

    @staticmethod
    def forward(
        ctx,
        x_mid: torch.Tensor,
        h_mlp: torch.Tensor,
        W_gu_bf16: torch.Tensor,
        w_gate,
        w_up,
        W_down_bf16: torch.Tensor,
        w_down,
        post_mlp_ln: torch.Tensor,
        x0: torch.Tensor,
        skip_next,
        rs_next: torch.Tensor,
        xs_next: torch.Tensor,
        ss_next,
        in_ln_next: torch.Tensor,
        skip_is_self: bool,
        direct_leaf: bool,
        eps: float,
    ):
        x_c = x_mid.contiguous()
        h_c = h_mlp.contiguous()
        x0_c = x0.contiguous()
        N, D = x_c.shape
        D_ff = W_down_bf16.shape[1]
        has_skip = bool(ss_next is not None and (skip_is_self or skip_next is not None))
        skip_c = skip_next.contiguous() if (has_skip and not skip_is_self) else x_c

        gu = torch.mm(h_c, W_gu_bf16.t())
        act = torch.empty((N, D_ff), dtype=torch.bfloat16, device=x_c.device)
        if N > 0:
            BLOCK_N = 16
            BLOCK_K = 128
            _silu_mul_fwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(D_ff, BLOCK_K))](
                gu, act, gu.stride(0), act.stride(0),
                N, D_FF=D_ff, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
            )
        o_mlp = torch.mm(act, W_down_bf16.t())

        x_next = torch.empty_like(x_c)
        h_next = torch.empty_like(x_c)
        rstd_o = torch.empty(N, dtype=torch.float32, device=x_c.device)
        rstd_in = torch.empty(N, dtype=torch.float32, device=x_c.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        if N > 0:
            _gg_post_pre_fused_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                x_c, o_mlp, post_mlp_ln, x0_c, skip_c, rs_next, xs_next, ss_next if has_skip else rs_next, in_ln_next,
                x_next, h_next, rstd_o, rstd_in,
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                HAS_SKIP=has_skip, SKIP_IS_SELF=bool(skip_is_self and has_skip),
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )

        dummy = torch.empty(0, dtype=torch.float32, device=x_c.device)
        ctx.save_for_backward(
            h_c, W_gu_bf16, gu, act, W_down_bf16, o_mlp, post_mlp_ln, rstd_o,
            x_next, x0_c,
            skip_c if (has_skip and not skip_is_self) else dummy,
            rs_next, xs_next,
            ss_next if has_skip else dummy,
            in_ln_next, rstd_in,
        )
        ctx.D_ff = D_ff
        ctx.has_skip = has_skip
        ctx.skip_is_self = bool(skip_is_self and has_skip)
        ctx.direct_leaf = bool(direct_leaf)
        ctx.w_dtypes = (
            (w_gate.dtype, w_up.dtype, w_down.dtype)
            if (not direct_leaf and w_gate is not None)
            else (torch.bfloat16, torch.bfloat16, torch.bfloat16)
        )
        return x_next, h_next

    @staticmethod
    def backward(ctx, dx_next, dh_next):
        (
            h_c, W_gu_bf16, gu, act, W_down_bf16, o_mlp, post_mlp_ln, rstd_o,
            x_next, x0_c, skip_c, rs_next, xs_next, ss_next, in_ln_next, rstd_in,
        ) = ctx.saved_tensors
        N, D = o_mlp.shape
        D_ff = ctx.D_ff
        has_skip = ctx.has_skip
        skip_is_self = ctx.skip_is_self
        has_dx_next = dx_next is not None
        dx_next_c = dx_next.contiguous() if has_dx_next else x_next
        dh_next_c = dh_next.contiguous() if dh_next is not None else torch.zeros_like(x_next)

        dx_mid = torch.empty_like(o_mlp)
        do_mlp = torch.empty_like(o_mlp)
        dx0_out = torch.empty_like(x0_c)
        dskip_out = torch.empty_like(skip_c) if (has_skip and not skip_is_self) else dx_mid
        BLOCK_D = triton.next_power_of_2(D)

        if N > 0:
            NUM_SMS = min(PERSIST_SMS if o_mlp.is_cuda else 16, N)
            dln_part = torch.empty((NUM_SMS * 2, D), dtype=torch.float32, device=o_mlp.device)
            dscale_part = torch.empty((NUM_SMS, 3), dtype=torch.float32, device=o_mlp.device)
            _gg_post_pre_fused_bwd_kernel[(NUM_SMS,)](
                dx_next_c, dh_next_c,
                x_next, o_mlp, post_mlp_ln, rstd_o,
                x0_c, skip_c if (has_skip and not skip_is_self) else x_next,
                rs_next, xs_next, ss_next if has_skip else rs_next, in_ln_next, rstd_in,
                dx_mid, do_mlp, dx0_out, dskip_out, dln_part, dscale_part,
                N,
                D=D, BLOCK_D=BLOCK_D,
                HAS_SKIP=has_skip, SKIP_IS_SELF=skip_is_self, HAS_DX_NEXT=has_dx_next,
                NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dln_2 = dln_part.view(NUM_SMS, 2, D).sum(dim=0)
            dpost_mlp_ln = dln_2[0].to(post_mlp_ln.dtype)
            din_ln_next = dln_2[1].to(in_ln_next.dtype)
            dscales = dscale_part.sum(dim=0)
            drs_next = dscales[0].view_as(rs_next).to(rs_next.dtype)
            dxs_next = dscales[1].view_as(xs_next).to(xs_next.dtype)
            dss_next = dscales[2].view_as(ss_next).to(ss_next.dtype) if has_skip else None
        else:
            dx_mid.zero_()
            do_mlp.zero_()
            dx0_out.zero_()
            if has_skip and not skip_is_self:
                dskip_out.zero_()
            dpost_mlp_ln = torch.zeros_like(post_mlp_ln)
            din_ln_next = torch.zeros_like(in_ln_next)
            drs_next = torch.zeros_like(rs_next)
            dxs_next = torch.zeros_like(xs_next)
            dss_next = torch.zeros_like(ss_next) if has_skip else None

        dact = torch.mm(do_mlp, W_down_bf16)
        dw_down_bf16 = torch.mm(do_mlp.t(), act)

        dgu = torch.empty_like(gu)
        if N > 0:
            BLOCK_N = 16
            BLOCK_K = 128
            _silu_mul_bwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(D_ff, BLOCK_K))](
                dact, gu, dgu, dact.stride(0), gu.stride(0), dgu.stride(0),
                N, D_FF=D_ff, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
            )

        dh_mlp = torch.mm(dgu, W_gu_bf16)
        dw_gu_bf16 = torch.mm(dgu.t(), h_c)

        if ctx.direct_leaf:
            dw_gu_leaf = dw_gu_bf16
            dw_gate_fp = dw_up_fp = None
            dw_down_leaf = dw_down_bf16
            dw_down_fp = None
        else:
            dt_g, dt_u, dt_d = ctx.w_dtypes
            dw_gu_leaf = None
            dw_gate_fp = dw_gu_bf16[:D_ff].to(dt_g)
            dw_up_fp = dw_gu_bf16[D_ff:].to(dt_u)
            dw_down_leaf = None
            dw_down_fp = dw_down_bf16.to(dt_d)

        return (
            dx_mid, dh_mlp,
            dw_gu_leaf, dw_gate_fp, dw_up_fp,
            dw_down_leaf, dw_down_fp,
            dpost_mlp_ln,
            dx0_out, dskip_out if (has_skip and not skip_is_self) else None,
            drs_next, dxs_next, dss_next, din_ln_next,
            None, None, None,
        )


class _SwiGLUPostFinalNormFn(torch.autograd.Function):
    """Fused final-layer SwiGLU MLP + Post-MLP-Norm + FinalRMSNorm."""

    @staticmethod
    def forward(
        ctx,
        x_mid: torch.Tensor,
        h_mlp: torch.Tensor,
        W_gu_bf16: torch.Tensor,
        w_gate,
        w_up,
        W_down_bf16: torch.Tensor,
        w_down,
        post_mlp_ln: torch.Tensor,
        final_ln: torch.Tensor,
        direct_leaf: bool,
        eps: float,
    ):
        x_c = x_mid.contiguous()
        h_c = h_mlp.contiguous()
        N, D = x_c.shape
        D_ff = W_down_bf16.shape[1]

        gu = torch.mm(h_c, W_gu_bf16.t())
        act = torch.empty((N, D_ff), dtype=torch.bfloat16, device=x_c.device)
        if N > 0:
            BLOCK_N = 16
            BLOCK_K = 128
            _silu_mul_fwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(D_ff, BLOCK_K))](
                gu, act, gu.stride(0), act.stride(0),
                N, D_FF=D_ff, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
            )
        o_mlp = torch.mm(act, W_down_bf16.t())

        h_final = torch.empty_like(x_c)
        rstd_o = torch.empty(N, dtype=torch.float32, device=x_c.device)
        rstd_f = torch.empty(N, dtype=torch.float32, device=x_c.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        if N > 0:
            _gg_post_final_norm_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                x_c, o_mlp, post_mlp_ln, final_ln,
                h_final, rstd_o, rstd_f,
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )

        ctx.save_for_backward(
            h_c, W_gu_bf16, gu, act, W_down_bf16, x_c, o_mlp, post_mlp_ln, final_ln, rstd_o, rstd_f
        )
        ctx.D_ff = D_ff
        ctx.direct_leaf = bool(direct_leaf)
        ctx.w_dtypes = (
            (w_gate.dtype, w_up.dtype, w_down.dtype)
            if (not direct_leaf and w_gate is not None)
            else (torch.bfloat16, torch.bfloat16, torch.bfloat16)
        )
        return h_final

    @staticmethod
    def backward(ctx, dh_final: torch.Tensor):
        (
            h_c, W_gu_bf16, gu, act, W_down_bf16, x_c, o_mlp, post_mlp_ln, final_ln, rstd_o, rstd_f
        ) = ctx.saved_tensors
        N, D = o_mlp.shape
        D_ff = ctx.D_ff
        dh_c = dh_final.contiguous()
        dx_mid = torch.empty_like(o_mlp)
        do_mlp = torch.empty_like(o_mlp)
        BLOCK_D = triton.next_power_of_2(D)

        if N > 0:
            NUM_SMS = min(PERSIST_SMS if o_mlp.is_cuda else 16, N)
            dln_part = torch.empty((NUM_SMS * 2, D), dtype=torch.float32, device=o_mlp.device)
            _gg_post_final_norm_bwd_kernel[(NUM_SMS,)](
                dh_c, x_c, o_mlp, post_mlp_ln, final_ln, rstd_o, rstd_f,
                dx_mid, do_mlp, dln_part,
                N,
                D=D, BLOCK_D=BLOCK_D, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dln_2 = dln_part.view(NUM_SMS, 2, D).sum(dim=0)
            dpost_mlp_ln = dln_2[0].to(post_mlp_ln.dtype)
            dfinal_ln = dln_2[1].to(final_ln.dtype)
        else:
            dx_mid.zero_()
            do_mlp.zero_()
            dpost_mlp_ln = torch.zeros_like(post_mlp_ln)
            dfinal_ln = torch.zeros_like(final_ln)

        dact = torch.mm(do_mlp, W_down_bf16)
        dw_down_bf16 = torch.mm(do_mlp.t(), act)

        dgu = torch.empty_like(gu)
        if N > 0:
            BLOCK_N = 16
            BLOCK_K = 128
            _silu_mul_bwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(D_ff, BLOCK_K))](
                dact, gu, dgu, dact.stride(0), gu.stride(0), dgu.stride(0),
                N, D_FF=D_ff, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
            )

        dh_mlp = torch.mm(dgu, W_gu_bf16)
        dw_gu_bf16 = torch.mm(dgu.t(), h_c)

        if ctx.direct_leaf:
            dw_gu_leaf = dw_gu_bf16
            dw_gate_fp = dw_up_fp = None
            dw_down_leaf = dw_down_bf16
            dw_down_fp = None
        else:
            dt_g, dt_u, dt_d = ctx.w_dtypes
            dw_gu_leaf = None
            dw_gate_fp = dw_gu_bf16[:D_ff].to(dt_g)
            dw_up_fp = dw_gu_bf16[D_ff:].to(dt_u)
            dw_down_leaf = None
            dw_down_fp = dw_down_bf16.to(dt_d)

        return (
            dx_mid, dh_mlp,
            dw_gu_leaf, dw_gate_fp, dw_up_fp,
            dw_down_leaf, dw_down_fp,
            dpost_mlp_ln, dfinal_ln,
            None, None,
        )



def block_attn_res_norm_ref(
    partial: torch.Tensor,
    query: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    normed_blocks,
) -> torch.Tensor:
    """Exact eager FP32-accumulated reference for `Inkling2LoopBlockAttentionResidual` + pre-sublayer `RMSNorm`."""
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
    """Hopper SM90 Zero-Spill Fused `Inkling2LoopBlockAttentionResidual` + Pre-Sublayer `RMSNorm` (`NB in 1..8`)."""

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


class _GGPostOnlyFn(torch.autograd.Function):
    """Fused GAU Post (`IsoCTW` + `W_o_bf16` Direct-BF16-Leaf + Boundary/Add PostNorm) for `BlockAttnRes`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        proj: torch.Tensor,
        av: torch.Tensor,
        v_out: torch.Tensor,
        diag_beta: torch.Tensor,
        w_ctw0,
        b_ctw0,
        w_ctw1,
        b_ctw1,
        s_iso,
        W_o_bf16: torch.Tensor,
        w_o,
        post_ln: torch.Tensor,
        H: int,
        KV: int,
        g_u: int,
        use_ctw: bool,
        is_boundary: bool,
        direct_leaf: bool,
        eps: float,
    ):
        x_c = x.contiguous()
        av_c = av.contiguous()
        v_c = v_out.contiguous()
        N, D = x_c.shape
        has_ctw = bool(use_ctw and w_ctw0 is not None and s_iso is not None and g_u == 2 and H == KV)

        gated, evid, inv_denom, z_both = _ctw_gate_fwd(
            proj, av_c, v_c, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H, KV, g_u, has_ctw
        )
        o = torch.mm(gated, W_o_bf16.t())

        res_out = torch.empty_like(x_c)
        rstd_o = torch.empty(N, dtype=torch.float32, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        dummy = torch.empty(0, dtype=torch.float32, device=x.device)

        if is_boundary:
            nbr_out = torch.empty_like(x_c)
            rstd_x = torch.empty(N, dtype=torch.float32, device=x.device)
            if N > 0:
                _post_norm_boundary_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                    x_c, o, post_ln,
                    nbr_out, res_out, rstd_x, rstd_o,
                    N, float(eps),
                    D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                    num_warps=4 if BLOCK_D <= 1024 else 8,
                )
        else:
            nbr_out = torch.empty(0, dtype=x_c.dtype, device=x.device)
            rstd_x = dummy
            if N > 0:
                _rms_norm_add_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                    x_c, o, post_ln, res_out, rstd_o,
                    x_c.stride(0), o.stride(0), res_out.stride(0),
                    N, float(eps),
                    D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                    num_warps=4 if BLOCK_D <= 1024 else 8,
                )

        ctx.save_for_backward(
            proj, av_c, v_c, diag_beta,
            w_ctw0 if has_ctw else dummy,
            b_ctw0 if has_ctw else dummy,
            w_ctw1 if has_ctw else dummy,
            b_ctw1 if has_ctw else dummy,
            s_iso if has_ctw else dummy,
            evid, inv_denom, z_both,
            W_o_bf16, gated,
            x_c if is_boundary else dummy,
            o, post_ln, rstd_x, rstd_o,
        )
        ctx.H, ctx.KV, ctx.g_u = H, KV, g_u
        ctx.has_ctw = has_ctw
        ctx.is_boundary = bool(is_boundary)
        ctx.direct_leaf = bool(direct_leaf)
        ctx.ctw_none = (w_ctw0 is None) or (s_iso is None)
        ctx.ctw_dtypes = (
            (w_ctw0.dtype, b_ctw0.dtype, w_ctw1.dtype, b_ctw1.dtype, s_iso.dtype)
            if (w_ctw0 is not None and s_iso is not None)
            else (torch.float32,) * 5
        )
        ctx.w_o_dtype = w_o.dtype if (not direct_leaf and w_o is not None) else torch.bfloat16
        return nbr_out, res_out

    @staticmethod
    def backward(ctx, dnbr, dres):
        (
            proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            W_o_bf16, gated,
            x_c, o, post_ln, rstd_x, rstd_o,
        ) = ctx.saved_tensors
        N, D = o.shape
        BLOCK_D = triton.next_power_of_2(D)

        if ctx.is_boundary:
            has_dnbr = dnbr is not None and dnbr.numel() > 0
            has_da = dres is not None
            dnbr_c = dnbr.contiguous() if has_dnbr else o
            da_c = dres.contiguous() if has_da else o
            dx_out = torch.empty_like(o)
            do_out = torch.empty_like(o)
            if N > 0:
                NUM_SMS = min(PERSIST_SMS if o.is_cuda else 16, N)
                dpost_part = torch.empty((NUM_SMS, D), dtype=torch.float32, device=o.device)
                _post_norm_boundary_bwd_kernel[(NUM_SMS,)](
                    dnbr_c, da_c, x_c, o, post_ln, rstd_x, rstd_o,
                    dx_out, do_out, dpost_part,
                    N,
                    D=D, BLOCK_D=BLOCK_D,
                    HAS_DNBR=has_dnbr, HAS_DA=has_da, NUM_SMS=NUM_SMS,
                    num_warps=4 if BLOCK_D <= 1024 else 8,
                )
                dpost_ln = dpost_part.sum(dim=0).to(post_ln.dtype)
            else:
                dx_out.zero_()
                do_out.zero_()
                dpost_ln = torch.zeros_like(post_ln)
        else:
            dres_c = dres.contiguous() if dres is not None else torch.zeros_like(o)
            dx_out = dres_c
            do_out = torch.empty_like(o)
            if N > 0:
                NUM_SMS = min(PERSIST_SMS if o.is_cuda else 16, N)
                dpost_part = torch.empty((NUM_SMS, D), dtype=torch.float32, device=o.device)
                _rms_norm_bwd_kernel[(NUM_SMS,)](
                    dres_c, o, post_ln, rstd_o, do_out, dpost_part,
                    dres_c.stride(0), o.stride(0), do_out.stride(0), dpost_part.stride(0),
                    N,
                    D=D, BLOCK_D=BLOCK_D, NUM_SMS=NUM_SMS,
                    num_warps=4 if BLOCK_D <= 1024 else 8,
                )
                dpost_ln = dpost_part.sum(dim=0).to(post_ln.dtype)
            else:
                do_out.zero_()
                dpost_ln = torch.zeros_like(post_ln)

        dgated = torch.mm(do_out, W_o_bf16)
        dw_o_bf16 = torch.mm(do_out.t(), gated)
        if ctx.direct_leaf:
            dw_o_leaf = dw_o_bf16
            dw_o_fp = None
        else:
            dw_o_leaf = None
            dw_o_fp = dw_o_bf16.to(ctx.w_o_dtype)

        dproj, dav, dv_diag, ddiag_beta, dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso = _ctw_gate_bwd(
            dgated, proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            ctx.H, ctx.KV, ctx.g_u, ctx.has_ctw, ctx.ctw_none, ctx.ctw_dtypes,
        )

        return (
            dx_out, dproj, dav, dv_diag, ddiag_beta,
            dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso,
            dw_o_leaf, dw_o_fp, dpost_ln,
            None, None, None, None, None, None, None,
        )


class _SwiGLUPostOnlyFn(torch.autograd.Function):
    """Fused SwiGLU MLP (`W_gu_bf16`, `W_down_bf16` Direct-BF16-Leaf) + `RMSNormAdd` for `BlockAttnRes`."""

    @staticmethod
    def forward(
        ctx,
        x_mid: torch.Tensor,
        h_mlp: torch.Tensor,
        W_gu_bf16: torch.Tensor,
        w_gate,
        w_up,
        W_down_bf16: torch.Tensor,
        w_down,
        post_mlp_ln: torch.Tensor,
        direct_leaf: bool,
        eps: float,
    ):
        x_c = x_mid.contiguous()
        h_c = h_mlp.contiguous()
        N, D = x_c.shape
        D_ff = W_down_bf16.shape[1]

        gu = torch.mm(h_c, W_gu_bf16.t())
        act = torch.empty((N, D_ff), dtype=torch.bfloat16, device=x_c.device)
        if N > 0:
            BLOCK_N = 16
            BLOCK_K = 128
            _silu_mul_fwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(D_ff, BLOCK_K))](
                gu, act, gu.stride(0), act.stride(0),
                N, D_FF=D_ff, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
            )
        o_mlp = torch.mm(act, W_down_bf16.t())

        x_out = torch.empty_like(x_c)
        rstd_o = torch.empty(N, dtype=torch.float32, device=x_c.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        if N > 0:
            _rms_norm_add_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                x_c, o_mlp, post_mlp_ln, x_out, rstd_o,
                x_c.stride(0), o_mlp.stride(0), x_out.stride(0),
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )

        ctx.save_for_backward(h_c, W_gu_bf16, gu, act, W_down_bf16, o_mlp, post_mlp_ln, rstd_o)
        ctx.D_ff = D_ff
        ctx.direct_leaf = bool(direct_leaf)
        ctx.w_dtypes = (
            (w_gate.dtype, w_up.dtype, w_down.dtype)
            if (not direct_leaf and w_gate is not None)
            else (torch.bfloat16, torch.bfloat16, torch.bfloat16)
        )
        return x_out

    @staticmethod
    def backward(ctx, dx_out: torch.Tensor):
        h_c, W_gu_bf16, gu, act, W_down_bf16, o_mlp, post_mlp_ln, rstd_o = ctx.saved_tensors
        N, D = o_mlp.shape
        D_ff = ctx.D_ff
        dx_c = dx_out.contiguous() if dx_out is not None else torch.zeros_like(o_mlp)
        dx_mid = dx_c
        do_mlp = torch.empty_like(o_mlp)
        BLOCK_D = triton.next_power_of_2(D)

        if N > 0:
            NUM_SMS = min(PERSIST_SMS if o_mlp.is_cuda else 16, N)
            dpost_part = torch.empty((NUM_SMS, D), dtype=torch.float32, device=o_mlp.device)
            _rms_norm_bwd_kernel[(NUM_SMS,)](
                dx_c, o_mlp, post_mlp_ln, rstd_o, do_mlp, dpost_part,
                dx_c.stride(0), o_mlp.stride(0), do_mlp.stride(0), dpost_part.stride(0),
                N,
                D=D, BLOCK_D=BLOCK_D, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dpost_mlp_ln = dpost_part.sum(dim=0).to(post_mlp_ln.dtype)
        else:
            do_mlp.zero_()
            dpost_mlp_ln = torch.zeros_like(post_mlp_ln)

        dact = torch.mm(do_mlp, W_down_bf16)
        dw_down_bf16 = torch.mm(do_mlp.t(), act)

        dgu = torch.empty_like(gu)
        if N > 0:
            BLOCK_N = 16
            BLOCK_K = 128
            _silu_mul_bwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(D_ff, BLOCK_K))](
                dact, gu, dgu, dact.stride(0), gu.stride(0), dgu.stride(0),
                N, D_FF=D_ff, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
            )

        dh_mlp = torch.mm(dgu, W_gu_bf16)
        dw_gu_bf16 = torch.mm(dgu.t(), h_c)

        if ctx.direct_leaf:
            dw_gu_leaf = dw_gu_bf16
            dw_gate_fp = dw_up_fp = None
            dw_down_leaf = dw_down_bf16
            dw_down_fp = None
        else:
            dt_g, dt_u, dt_d = ctx.w_dtypes
            dw_gu_leaf = None
            dw_gate_fp = dw_gu_bf16[:D_ff].to(dt_g)
            dw_up_fp = dw_gu_bf16[D_ff:].to(dt_u)
            dw_down_leaf = None
            dw_down_fp = dw_down_bf16.to(dt_d)

        return (
            dx_mid, dh_mlp,
            dw_gu_leaf, dw_gate_fp, dw_up_fp,
            dw_down_leaf, dw_down_fp,
            dpost_mlp_ln,
            None, None,
        )


