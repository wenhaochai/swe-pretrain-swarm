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
    #     Orders 0/1/2/3 FHRR suffix-tree binding + Pointer-Sentinel `k_sink`.)
    # -----------------------------------------------------------------------
    @triton.jit
    def _gg_qk_rope_ssmax_fwd_kernel(
        proj_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr,
        logpos_ptr, ss_gain_ptr, rec_lin_ptr, rec_log_ptr, sink_ptr, ksink_ptr,
        ve_all_ptr, atom_q_ptr, atom_k_ptr,
        q_out_ptr, k_out_ptr, x_holo_ptr, rstd_q_ptr, rstd_k_ptr,
        stride_projn, stride_cosn, stride_ven, q_col_off, ve_col_off,
        N, eps, rec_lin_scale, rec_log_scale,
        H: tl.constexpr, KV: tl.constexpr, Q_SZ: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_ROPE: tl.constexpr, USE_SSMAX: tl.constexpr, USE_RECENCY: tl.constexpr,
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

            if HAS_ROPE:
                ko0_f = kf0 * c - kf1 * s
                ko1_f = kf1 * c + kf0 * s
            else:
                ko0_f = kf0
                ko1_f = kf1

            if USE_RECENCY:
                lp = tl.load(logpos_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                t_lin = ((tl.exp(lp) - 1.0) * rec_lin_scale)[:, None]
                t_log = (lp * rec_log_scale)[:, None]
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
        dproj_ptr, dqn_part_ptr, dkn_part_ptr, dss_part_ptr,
        drec_lin_part_ptr, drec_log_part_ptr, dksink_part_ptr,
        stride_projn, stride_dprojn, stride_cosn, stride_ven, q_col_off, ve_col_off,
        N,
        H: tl.constexpr, KV: tl.constexpr, Q_SZ: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_ROPE: tl.constexpr, USE_SSMAX: tl.constexpr, USE_RECENCY: tl.constexpr,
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
        proj_ptr, ve_all_ptr, gv_ptr, sink_ptr, v_out_ptr,
        stride_projn, stride_ven, v_col_off, ve_col_off,
        N, KV: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_SINK: tl.constexpr, USE_LEXMIX_V: tl.constexpr,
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
            vo = ((g_vr * vr).to(tl.bfloat16).to(tl.float32) + (g_ve * ve).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        else:
            vo = (vr + (g_ve * ve).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if HAS_SINK:
            is_sink = tl.load(sink_ptr + offs_n, mask=mask_n, other=False).to(tl.int1)[:, None]
            vo = tl.where(is_sink, tl.zeros([BLOCK_N, 64], dtype=tl.bfloat16), vo)
        v_off = ((offs_n * KV + kv) * 64)[:, None] + d64[None, :]
        tl.store(v_out_ptr + v_off, vo, mask=mask_n[:, None])

    @triton.jit
    def _gg_v_ve_bwd_kernel(
        dv_ptr, proj_ptr, ve_all_ptr, gv_ptr, sink_ptr,
        dq_ptr, dk_ptr, dx_holo_ptr, lp_ptr, ss_gain_ptr, atom_q_ptr, atom_k_ptr,
        dproj_ptr, dve_all_ptr, dgv_ptr, daq_part_ptr, dak_part_ptr,
        stride_projn, stride_dprojn, stride_ven, stride_dven, v_col_off, ve_col_off, dve_col_off,
        N,
        H: tl.constexpr, KV: tl.constexpr, Q_SZ: tl.constexpr, BLOCK_N: tl.constexpr,
        NUM_BLOCKS: tl.constexpr, HAS_SINK: tl.constexpr, USE_LEXMIX_V: tl.constexpr,
        USE_HOLO: tl.constexpr, USE_SSMAX: tl.constexpr,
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

            gv = tl.load(gv_ptr + offs_n * KV + kv, mask=mask_n, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gv)
            g_ve = (2.0 * sig).to(tl.bfloat16).to(tl.float32)[:, None]

            ve_base = offs_n[:, None] * stride_ven + ve_col_off + kv * 64
            ve_lo = tl.load(ve_all_ptr + ve_base + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
            ve_hi = tl.load(ve_all_ptr + ve_base + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)

            dp_base = offs_n[:, None] * stride_dprojn + v_col_off + kv * 64
            if USE_LEXMIX_V:
                g_vr = (2.0 * (1.0 - sig)).to(tl.bfloat16).to(tl.float32)[:, None]
                tl.store(dproj_ptr + dp_base + d32[None, :], (dv_lo_f * g_vr).to(tl.bfloat16), mask=mask_n[:, None])
                tl.store(dproj_ptr + dp_base + 32 + d32[None, :], (dv_hi_f * g_vr).to(tl.bfloat16), mask=mask_n[:, None])
                p_base = offs_n[:, None] * stride_projn + v_col_off + kv * 64
                vr_lo = tl.load(proj_ptr + p_base + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
                vr_hi = tl.load(proj_ptr + p_base + 32 + d32[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
                dgv = (tl.sum(dv_lo_f * (ve_lo - vr_lo), axis=1) + tl.sum(dv_hi_f * (ve_hi - vr_hi), axis=1)) * (2.0 * sig * (1.0 - sig))
            else:
                tl.store(dproj_ptr + dp_base + d32[None, :], dv_lo, mask=mask_n[:, None])
                tl.store(dproj_ptr + dp_base + 32 + d32[None, :], dv_hi, mask=mask_n[:, None])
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
        rec_lin_scale: float = 16.0 / 32768.0,
        rec_log_scale: float = 1.0 / 7.79792865,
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
        has_ssmax = (ss_gain is not None) and (log_pos_flat is not None)
        has_rec = (rec_lin is not None) and (rec_log is not None) and (log_pos_flat is not None) and has_rope
        has_sink = (k_sink is not None) and (sink_mask_flat is not None)
        has_holo = bool(use_holo and (holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
        has_lexmix = bool(use_lexmix_v)

        dummy_f = torch.empty(1, dtype=torch.float32, device=h.device)
        dummy_bf = torch.empty(1, dtype=torch.bfloat16, device=h.device)
        dummy_b = torch.empty(1, dtype=torch.bool, device=h.device)
        lp_c = log_pos_flat.contiguous().view(-1) if (has_ssmax or has_rec) else dummy_f
        sk_c = sink_mask_flat.contiguous().view(-1) if has_sink else dummy_b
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
                proj, q_norm, k_norm, cos, sin,
                lp_c, ss_p, rl_p, rg_p, sk_c, ks_p,
                ve_all_detached, aq_p, ak_p,
                q_out, k_out, x_holo, rstd_q, rstd_k,
                proj.stride(0), cos.stride(0), ve_all_detached.stride(0), q_col_off, ve_col_off,
                N, float(eps), float(rec_lin_scale), float(rec_log_scale),
                H=H, KV=KV, Q_SZ=Q_SZ, BLOCK_N=BLOCK_N,
                HAS_ROPE=has_rope, USE_SSMAX=has_ssmax, USE_RECENCY=has_rec,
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
                proj, ve_all_detached, gv, sk_c, v_out,
                proj.stride(0), ve_all_detached.stride(0), v_col_off, ve_col_off,
                N, KV=KV, BLOCK_N=BLOCK_N, HAS_SINK=has_sink, USE_LEXMIX_V=has_lexmix,
                num_warps=4,
            )

        ctx.save_for_backward(
            h_c, proj, ve_all_detached, W_uvqk_bf16,
            ve_gate, q_norm, k_norm, ss_p, hl_p, hsq_p, hsk_p, aq_p, ak_p, ks_p, hcs_p,
            cos, sin, dk_c, lp_c, sk_c, rstd_q, rstd_k, gv, y_unit, rstd_holo,
        )
        ctx.dve_all_box = dve_all_box
        ctx.layer_idx = layer_idx
        ctx.H, ctx.KV, ctx.g_u = H, KV, g_u
        ctx.EU, ctx.EKV, ctx.EQ = EU, EKV, EQ
        ctx.veg_dim = veg_dim
        ctx.has_rope = has_rope
        ctx.has_ssmax = has_ssmax
        ctx.has_rec = has_rec
        ctx.has_holo = has_holo
        ctx.has_lexmix = has_lexmix
        ctx.has_sink = has_sink
        ctx.direct_leaf = bool(direct_leaf)
        ctx.ss_none = ss_gain is None
        ctx.rec_none = (rec_lin is None) or (rec_log is None)
        ctx.holo_none = holo_logit is None
        ctx.ksink_none = k_sink is None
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
        return proj, q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dproj_in: torch.Tensor, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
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
            ctx.dve_all_box[0] = torch.zeros_like(ve_all_detached)
        dve_all_buf = ctx.dve_all_box[0]

        BLOCK_N = 16
        CHUNK_N = 64
        BLOCK_M = 64
        n_tiles = max(1, triton.cdiv(N, BLOCK_N))
        NUM_BLOCKS = min(256 if h_c.is_cuda else 8, n_tiles)

        dq_c = dq.contiguous()
        dk_t = dk.contiguous()
        dv_c = dv.contiguous()
        dgv = torch.empty_like(gv)

        dss_gain = drec_lin = drec_log = dk_sink = None
        dholo_logit = dholo_sq = dholo_sk = datom_q = datom_k = None

        if N > 0:
            dqn_part = torch.empty((NUM_BLOCKS, EQ), dtype=torch.float32, device=h_c.device)
            dkn_part = torch.empty((NUM_BLOCKS, EKV), dtype=torch.float32, device=h_c.device)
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
                dproj, dqn_part, dkn_part, dss_part, drl_part, drg_part, dksink_part,
                proj.stride(0), dproj.stride(0), cos.stride(0), ve_all_detached.stride(0), q_col_off, ve_col_off,
                N,
                H=H, KV=KV, Q_SZ=Q_SZ, BLOCK_N=BLOCK_N,
                HAS_ROPE=ctx.has_rope, USE_SSMAX=ctx.has_ssmax, USE_RECENCY=ctx.has_rec,
                HAS_SINK=ctx.has_sink, USE_HOLO=ctx.has_holo, NUM_BLOCKS=NUM_BLOCKS,
                num_warps=4,
            )

            daq_part = torch.empty((NUM_BLOCKS, KV), dtype=torch.float32, device=h_c.device) if ctx.has_holo else lp_c
            dak_part = torch.empty((NUM_BLOCKS, KV), dtype=torch.float32, device=h_c.device) if ctx.has_holo else lp_c
            _gg_v_ve_bwd_kernel[(NUM_BLOCKS, KV)](
                dv_c, proj, ve_all_detached, gv, sk_c,
                dq_c, dk_t, dx_holo, lp_c, ss_p, aq_p, ak_p,
                dproj, dve_all_buf, dgv, daq_part, dak_part,
                proj.stride(0), dproj.stride(0), ve_all_detached.stride(0), dve_all_buf.stride(0),
                v_col_off, ve_col_off, ve_col_off,
                N,
                H=H, KV=KV, Q_SZ=Q_SZ, BLOCK_N=BLOCK_N, NUM_BLOCKS=NUM_BLOCKS,
                HAS_SINK=ctx.has_sink, USE_LEXMIX_V=ctx.has_lexmix,
                USE_HOLO=ctx.has_holo, USE_SSMAX=ctx.has_ssmax,
                num_warps=4,
            )

            dqn = dqn_part.sum(dim=0).to(q_norm.dtype)
            dkn = dkn_part.sum(dim=0).to(k_norm.dtype)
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

        ctx.dve_all_box[1] -= 1
        if ctx.dve_all_box[1] == 0:
            dve_ret = ctx.dve_all_box[0]
            ctx.dve_all_box[0] = None
        else:
            dve_ret = None

        return (
            dh, dve_ret, None, None,
            dw_uvqk_ret, dw_u, dw_v, dw_q, dw_k,
            dve_gate, dqn, dkn,
            dss_gain, drec_lin, drec_log,
            dholo_logit, dholo_sq, dholo_sk, datom_q, datom_k, dk_sink,
            None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None,
            None, None,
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


class _VESliceFn(torch.autograd.Function):
    """Zero-copy slice of trunk-wide `ve_all` (`[N, L_tot * EKV]`) for non-GAU layers (e.g. `NegEigGDNLayer`),
    accumulating `dve_slice` directly into the shared `dve_all_box[0]` buffer."""

    @staticmethod
    def forward(ctx, ve_track, ve_all_detached: torch.Tensor, dve_all_box: list, layer_idx: int, EKV: int):
        ctx.ve_proto = ve_all_detached
        ctx.dve_all_box = dve_all_box
        ctx.layer_idx = int(layer_idx)
        ctx.EKV = int(EKV)
        l = int(layer_idx)
        return ve_all_detached[:, l * EKV : (l + 1) * EKV]

    @staticmethod
    def backward(ctx, dve_slice: torch.Tensor):
        if ctx.dve_all_box[0] is None:
            ctx.dve_all_box[0] = torch.zeros_like(ctx.ve_proto)
        l, EKV = ctx.layer_idx, ctx.EKV
        ctx.dve_all_box[0][:, l * EKV : (l + 1) * EKV].copy_(dve_slice)
        ctx.dve_all_box[1] -= 1
        if ctx.dve_all_box[1] == 0:
            dve_ret = ctx.dve_all_box[0]
            ctx.dve_all_box[0] = None
        else:
            dve_ret = None
        return dve_ret, None, None, None, None


class _PackedLinearFn(torch.autograd.Function):
    """Direct-BF16-leaf or split-FP32-grad linear projection `y = x @ W_bf16^T`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, W_bf16: torch.Tensor, direct_leaf: bool, split_sizes: tuple, *w_params):
        x_c = x.contiguous()
        y = torch.mm(x_c, W_bf16.t())
        ctx.save_for_backward(x_c, W_bf16)
        ctx.direct_leaf = bool(direct_leaf)
        ctx.split_sizes = split_sizes
        ctx.w_dtypes = [p.dtype for p in w_params]
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, W_bf16 = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.mm(dy_c, W_bf16)
        dw_bf16 = torch.mm(dy_c.t(), x_c)
        if ctx.direct_leaf:
            return (dx, dw_bf16, None, None) + (None,) * len(ctx.w_dtypes)
        outs = []
        off = 0
        for sz, dt in zip(ctx.split_sizes, ctx.w_dtypes):
            outs.append(dw_bf16[off : off + sz].to(dt))
            off += sz
        return (dx, None, None, None, *outs)


class _GGPostDeltaFn(torch.autograd.Function):
    """Fused `Copy-GAU` post-projection returning pure sublayer delta `RMSNorm(o, post_ln)` for `AttnRes`."""

    @staticmethod
    def forward(
        ctx,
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
        direct_leaf: bool,
        eps: float,
    ):
        av_c = av.contiguous()
        v_c = v_out.contiguous()
        N = av_c.shape[0]
        D = W_o_bf16.shape[0]
        has_ctw = bool(use_ctw and w_ctw0 is not None and s_iso is not None and g_u == 2 and H == KV)

        gated, evid, inv_denom, z_both = _ctw_gate_fwd(
            proj, av_c, v_c, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H, KV, g_u, has_ctw
        )
        o = torch.mm(gated, W_o_bf16.t())

        delta = torch.empty((N, D), dtype=torch.bfloat16, device=av_c.device)
        rstd_o = torch.empty(N, dtype=torch.float32, device=av_c.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 4
        if N > 0:
            _rms_norm_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                o, post_ln, delta, rstd_o,
                o.stride(0), delta.stride(0),
                N, float(eps),
                D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )

        dummy = torch.empty(0, dtype=torch.float32, device=av_c.device)
        ctx.save_for_backward(
            proj, av_c, v_c, diag_beta,
            w_ctw0 if has_ctw else dummy,
            b_ctw0 if has_ctw else dummy,
            w_ctw1 if has_ctw else dummy,
            b_ctw1 if has_ctw else dummy,
            s_iso if has_ctw else dummy,
            evid, inv_denom, z_both,
            W_o_bf16, gated, o, post_ln, rstd_o,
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
        return delta

    @staticmethod
    def backward(ctx, ddelta: torch.Tensor):
        (
            proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            W_o_bf16, gated, o, post_ln, rstd_o,
        ) = ctx.saved_tensors
        N, D = o.shape
        dd_c = ddelta.contiguous()
        do_out = torch.empty_like(o)
        BLOCK_D = triton.next_power_of_2(D)

        if N > 0:
            NUM_SMS = min(PERSIST_SMS if o.is_cuda else 16, N)
            dln_part = torch.empty((NUM_SMS, D), dtype=torch.float32, device=o.device)
            _rms_norm_bwd_kernel[(NUM_SMS,)](
                dd_c, o, post_ln, rstd_o, do_out, dln_part,
                dd_c.stride(0), o.stride(0), do_out.stride(0), dln_part.stride(0),
                N,
                D=D, BLOCK_D=BLOCK_D, NUM_SMS=NUM_SMS,
                num_warps=4 if BLOCK_D <= 1024 else 8,
            )
            dpost_ln = dln_part.sum(dim=0).to(post_ln.dtype)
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
            dproj, dav, dv_diag, ddiag_beta,
            dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso,
            dw_o_leaf, dw_o_fp, dpost_ln,
            None, None, None, None, None, None,
        )


# ---------------------------------------------------------------------------
# 7. Hopper Tensor-Core Chunked Gated-DeltaNet Inter-Chunk State Scan (`allow_neg_eigval`)
#    Exact mid-chunk & inter-chunk `<eos>` document isolation (`doc_id_c`).
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _gdn_scan_fwd_kernel(
        q_ptr, k_ptr, w_ptr, u_ptr, g_ptr, doc_ptr,
        o_inter_ptr, v_new_ptr, h_all_ptr,
        NC,
        H: tl.constexpr, C: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H

        offs_t = tl.arange(0, C)
        offs_k = tl.arange(0, K)
        offs_v = pid_v * BV + tl.arange(0, BV)

        b_h = tl.zeros([K, BV], dtype=tl.float32)

        c = 0
        while c < NC:
            bhc = bh * NC + c
            bc = b * NC + c

            h_off = bhc * (K * V) + offs_k[:, None] * V + offs_v[None, :]
            tl.store(h_all_ptr + h_off, b_h)

            d_cur = tl.load(doc_ptr + bc * C + offs_t)
            d_last = tl.load(doc_ptr + bc * C + (C - 1))
            m_last = d_cur == d_last

            gc = tl.load(g_ptr + bhc * C + offs_t).to(tl.float32)
            g_last = tl.load(g_ptr + bhc * C + (C - 1)).to(tl.float32)

            v_off = bhc * (C * V) + offs_t[:, None] * V + offs_v[None, :]
            k_off = bhc * (C * K) + offs_t[:, None] * K + offs_k[None, :]

            b_u = tl.load(u_ptr + v_off).to(tl.float32)
            b_k = tl.load(k_ptr + k_off).to(tl.float32)

            if c > 0:
                d_prev = tl.load(doc_ptr + (bc - 1) * C + (C - 1))
                m_prev = d_cur == d_prev
                carry = d_last == d_prev

                b_w = tl.load(w_ptr + k_off).to(tl.float32)
                b_q = tl.load(q_ptr + k_off).to(tl.float32)
                exp_g = tl.exp(tl.minimum(gc, 0.0))

                b_w_eff = tl.where(m_prev[:, None], b_w, 0.0).to(tl.bfloat16)
                b_q_eff = tl.where(m_prev[:, None], b_q * exp_g[:, None], 0.0).to(tl.bfloat16)
                b_h_bf = b_h.to(tl.bfloat16)

                b_v_new = b_u - tl.dot(b_w_eff, b_h_bf)
                b_o_inter = tl.dot(b_q_eff, b_h_bf)
                h_decay = tl.where(carry, tl.exp(tl.minimum(g_last, 0.0)), 0.0)
                b_h = b_h * h_decay
            else:
                b_v_new = b_u
                b_o_inter = tl.zeros([C, BV], dtype=tl.float32)
                b_h = tl.zeros([K, BV], dtype=tl.float32)

            tl.store(v_new_ptr + v_off, b_v_new.to(tl.bfloat16))
            tl.store(o_inter_ptr + v_off, b_o_inter.to(tl.bfloat16))

            g_diff = tl.where(m_last, tl.minimum(g_last - gc, 0.0), 0.0)
            b_k_state = tl.where(m_last[:, None], b_k * tl.exp(g_diff)[:, None], 0.0).to(tl.bfloat16)
            b_h = b_h + tl.dot(tl.trans(b_k_state), b_v_new.to(tl.bfloat16))
            c += 1

    @triton.jit
    def _gdn_scan_bwd_kernel(
        q_ptr, k_ptr, w_ptr, v_new_ptr, h_all_ptr, g_ptr, doc_ptr,
        do_ptr, dv_intra_ptr,
        dq_part_ptr, dk_part_ptr, dw_part_ptr, du_ptr, dg_part_ptr,
        B, NC,
        H: tl.constexpr, C: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        BHC = B * H * NC

        offs_t = tl.arange(0, C)
        offs_k = tl.arange(0, K)
        offs_v = pid_v * BV + tl.arange(0, BV)

        b_dh = tl.zeros([K, BV], dtype=tl.float32)

        rev_c = 0
        while rev_c < NC:
            c = (NC - 1) - rev_c
            bhc = bh * NC + c
            bc = b * NC + c
            part_bhc = pid_v * BHC + bhc

            d_cur = tl.load(doc_ptr + bc * C + offs_t)
            d_last = tl.load(doc_ptr + bc * C + (C - 1))
            m_last = d_cur == d_last

            gc = tl.load(g_ptr + bhc * C + offs_t).to(tl.float32)
            g_last = tl.load(g_ptr + bhc * C + (C - 1)).to(tl.float32)

            v_off = bhc * (C * V) + offs_t[:, None] * V + offs_v[None, :]
            k_off = bhc * (C * K) + offs_t[:, None] * K + offs_k[None, :]
            h_off = bhc * (K * V) + offs_k[:, None] * V + offs_v[None, :]
            pk_off = part_bhc * (C * K) + offs_t[:, None] * K + offs_k[None, :]

            b_k = tl.load(k_ptr + k_off).to(tl.float32)
            b_v_new = tl.load(v_new_ptr + v_off).to(tl.bfloat16)
            b_do = tl.load(do_ptr + v_off).to(tl.bfloat16)
            b_dv_in = tl.load(dv_intra_ptr + v_off).to(tl.float32)
            b_h = tl.load(h_all_ptr + h_off).to(tl.float32)

            g_diff = tl.where(m_last, tl.minimum(g_last - gc, 0.0), 0.0)
            exp_g_diff = tl.exp(g_diff)
            b_k_state_f = tl.where(m_last[:, None], b_k * exp_g_diff[:, None], 0.0)
            b_dh_bf = b_dh.to(tl.bfloat16)

            b_dv_tot = b_dv_in + tl.dot(b_k_state_f.to(tl.bfloat16), b_dh_bf)
            tl.store(du_ptr + v_off, b_dv_tot.to(tl.bfloat16))

            dk_tilde = tl.dot(b_v_new, tl.trans(b_dh_bf))
            b_dk = tl.where(m_last[:, None], dk_tilde * exp_g_diff[:, None], 0.0)
            tl.store(dk_part_ptr + pk_off, b_dk.to(tl.bfloat16))
            k_dot_dk = tl.sum(b_k_state_f * dk_tilde, axis=1)

            if c > 0:
                d_prev = tl.load(doc_ptr + (bc - 1) * C + (C - 1))
                m_prev = d_cur == d_prev
                carry = d_last == d_prev

                b_q = tl.load(q_ptr + k_off).to(tl.float32)
                b_w = tl.load(w_ptr + k_off).to(tl.float32)
                exp_g = tl.exp(tl.minimum(gc, 0.0))
                b_q_eff_f = tl.where(m_prev[:, None], b_q * exp_g[:, None], 0.0)
                b_w_eff_bf = tl.where(m_prev[:, None], b_w, 0.0).to(tl.bfloat16)
                b_h_bf = b_h.to(tl.bfloat16)

                dq_tilde = tl.dot(b_do, tl.trans(b_h_bf))
                b_dq = tl.where(m_prev[:, None], dq_tilde * exp_g[:, None], 0.0)
                b_dw = tl.where(m_prev[:, None], -tl.dot(b_dv_tot.to(tl.bfloat16), tl.trans(b_h_bf)), 0.0)
                tl.store(dq_part_ptr + pk_off, b_dq.to(tl.bfloat16))
                tl.store(dw_part_ptr + pk_off, b_dw.to(tl.bfloat16))

                dg_q = tl.sum(b_q_eff_f * dq_tilde, axis=1)
                exp_g_last = tl.where(carry, tl.exp(tl.minimum(g_last, 0.0)), 0.0)
                h_dot_dh = exp_g_last * tl.sum(tl.sum(b_h * b_dh, axis=1), axis=0)
                dg_vec = dg_q - k_dot_dk
                dg_last_extra = tl.sum(k_dot_dk, axis=0) + h_dot_dh
                dg_vec = tl.where(offs_t == (C - 1), dg_vec + dg_last_extra, dg_vec)
                tl.store(dg_part_ptr + part_bhc * C + offs_t, dg_vec)

                b_dh = (
                    b_dh * exp_g_last
                    + tl.dot(tl.trans(b_q_eff_f.to(tl.bfloat16)), b_do)
                    - tl.dot(tl.trans(b_w_eff_bf), b_dv_tot.to(tl.bfloat16))
                )
            else:
                z_k = tl.zeros([C, K], dtype=tl.bfloat16)
                tl.store(dq_part_ptr + pk_off, z_k)
                tl.store(dw_part_ptr + pk_off, z_k)
                dg_vec = -k_dot_dk
                dg_last_extra = tl.sum(k_dot_dk, axis=0)
                dg_vec = tl.where(offs_t == (C - 1), dg_vec + dg_last_extra, dg_vec)
                tl.store(dg_part_ptr + part_bhc * C + offs_t, dg_vec)
                b_dh = tl.zeros([K, BV], dtype=tl.float32)
            rev_c += 1


class _TritonChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_scaled: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g_cum: torch.Tensor,
        doc_id_c: torch.Tensor,
    ):
        q_c = q_scaled.contiguous()
        k_c = k.contiguous()
        w_c = w.contiguous()
        u_c = u.contiguous()
        g_c = g_cum.float().contiguous()
        d_c = doc_id_c.to(torch.int32).contiguous()

        B, H, NC, C, K = q_c.shape
        V = u_c.shape[-1]
        BV = 32
        NV = V // BV

        o_inter = torch.empty_like(u_c)
        v_new = torch.empty_like(u_c)
        h_all = torch.empty((B, H, NC, K, V), dtype=torch.float32, device=q_c.device)

        _gdn_scan_fwd_kernel[(NV, B * H)](
            q_c, k_c, w_c, u_c, g_c, d_c,
            o_inter, v_new, h_all,
            NC,
            H=H, C=C, K=K, V=V, BV=BV,
            num_warps=4,
        )
        ctx.save_for_backward(q_c, k_c, w_c, v_new, h_all, g_c, d_c)
        ctx.g_dtype = g_cum.dtype
        return o_inter, v_new

    @staticmethod
    def backward(ctx, do_inter: torch.Tensor, dv_intra: torch.Tensor):
        q_c, k_c, w_c, v_new, h_all, g_c, d_c = ctx.saved_tensors
        B, H, NC, C, K = q_c.shape
        V = v_new.shape[-1]
        BV = 32
        NV = V // BV

        do_c = do_inter.contiguous()
        dv_c = dv_intra.contiguous()

        dq_part = torch.empty((NV, B, H, NC, C, K), dtype=torch.bfloat16, device=q_c.device)
        dk_part = torch.empty((NV, B, H, NC, C, K), dtype=torch.bfloat16, device=q_c.device)
        dw_part = torch.empty((NV, B, H, NC, C, K), dtype=torch.bfloat16, device=q_c.device)
        du = torch.empty_like(v_new)
        dg_part = torch.empty((NV, B, H, NC, C), dtype=torch.float32, device=q_c.device)

        _gdn_scan_bwd_kernel[(NV, B * H)](
            q_c, k_c, w_c, v_new, h_all, g_c, d_c,
            do_c, dv_c,
            dq_part, dk_part, dw_part, du, dg_part,
            B, NC,
            H=H, C=C, K=K, V=V, BV=BV,
            num_warps=4,
        )
        dq = dq_part.sum(dim=0)
        dk = dk_part.sum(dim=0)
        dw = dw_part.sum(dim=0)
        dg = dg_part.sum(dim=0).to(ctx.g_dtype)
        return dq, dk, dw, du, dg, None


def _pytorch_chunk_scan(
    q_scaled: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g_cum: torch.Tensor,
    doc_id_c: torch.Tensor,
):
    B, H, NC, C, K = q_scaled.shape
    V = u.shape[-1]
    orig_dt = u.dtype
    qf = q_scaled.float()
    kf = k.float()
    wf = w.float()
    uf = u.float()
    gf = g_cum.float()

    h = qf.new_zeros((B, H, K, V))
    o_list = []
    v_list = []
    for c in range(NC):
        d_cur = doc_id_c[:, c, :]
        d_last = d_cur[:, -1:]
        m_last = (d_cur == d_last).unsqueeze(1).unsqueeze(-1)
        gc = gf[:, :, c, :]
        g_last = gc[:, :, -1:]
        uc = uf[:, :, c]

        if c > 0:
            d_prev = doc_id_c[:, c - 1, -1:]
            m_prev = (d_cur == d_prev).unsqueeze(1).unsqueeze(-1)
            carry = (d_cur[:, -1] == doc_id_c[:, c - 1, -1]).view(B, 1, 1, 1)
            exp_g = torch.exp(gc.clamp(max=0.0)).unsqueeze(-1)
            wc_eff = torch.where(m_prev, wf[:, :, c], 0.0)
            qc_eff = torch.where(m_prev, qf[:, :, c] * exp_g, 0.0)
            vc_new = uc - torch.matmul(wc_eff, h)
            oc_inter = torch.matmul(qc_eff, h)
            h_base = h * torch.where(carry, torch.exp(g_last.clamp(max=0.0)).unsqueeze(-1), 0.0)
        else:
            vc_new = uc
            oc_inter = torch.zeros_like(uc)
            h_base = 0.0

        g_diff = torch.where(m_last.squeeze(-1), (g_last - gc).clamp(max=0.0), 0.0).unsqueeze(-1)
        kc_state = torch.where(m_last, kf[:, :, c] * torch.exp(g_diff), 0.0)
        h = h_base + torch.matmul(kc_state.transpose(-1, -2), vc_new)

        o_list.append(oc_inter.to(orig_dt))
        v_list.append(vc_new.to(orig_dt))

    return torch.stack(o_list, dim=2), torch.stack(v_list, dim=2)


def gdn_chunk_scan(
    q_scaled: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g_cum: torch.Tensor,
    doc_id_c: torch.Tensor,
):
    if (
        _HAS_TRITON
        and q_scaled.is_cuda
        and q_scaled.dtype == torch.bfloat16
        and q_scaled.shape[-2] == 64
        and q_scaled.shape[-1] == 64
        and u.shape[-1] == 64
    ):
        return _TritonChunkScan.apply(q_scaled, k, w, u, g_cum, doc_id_c)
    return _pytorch_chunk_scan(q_scaled, k, w, u, g_cum, doc_id_c)


# ---------------------------------------------------------------------------
# 8. Fused SiTU-GLU (`g * sigmoid(b1 * g) * tanh(b2 * g) * u`) & Doc-Isolated 4-Tap ShortConv1d
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _situ_glu_fwd_kernel(
        gu_ptr, y_ptr, stride_gun, stride_yn,
        N, D_FF, b1, b2,
        BLOCK_X: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        tot = N * D_FF
        mask = idx < tot
        row = idx // D_FF
        col = idx - row * D_FF
        base = row * stride_gun + col
        g = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + D_FF, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(tl.minimum(tl.maximum(b1 * g, -40.0), 40.0))
        t = 2.0 * tl.sigmoid(tl.minimum(tl.maximum((2.0 * b2) * g, -20.0), 20.0)) - 1.0
        y = (g * s * t) * u
        tl.store(y_ptr + row * stride_yn + col, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _situ_glu_bwd_kernel(
        dy_ptr, gu_ptr, dgu_ptr, stride_dyn, stride_gun, stride_dgun,
        N, D_FF, b1, b2,
        BLOCK_X: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
        tot = N * D_FF
        mask = idx < tot
        row = idx // D_FF
        col = idx - row * D_FF
        base = row * stride_gun + col
        dy = tl.load(dy_ptr + row * stride_dyn + col, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + D_FF, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(tl.minimum(tl.maximum(b1 * g, -40.0), 40.0))
        t = 2.0 * tl.sigmoid(tl.minimum(tl.maximum((2.0 * b2) * g, -20.0), 20.0)) - 1.0
        phi = g * s * t
        dphi = s * t * (1.0 + b1 * g * (1.0 - s)) + b2 * g * s * (1.0 - t * t)
        dg = dy * u * dphi
        du = dy * phi
        out_base = row * stride_dgun + col
        tl.store(dgu_ptr + out_base, dg.to(tl.bfloat16), mask=mask)
        tl.store(dgu_ptr + out_base + D_FF, du.to(tl.bfloat16), mask=mask)


class _SiTUGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: torch.Tensor, beta1: float, beta2: float):
        gu_c = gu.contiguous()
        N, two_dff = gu_c.shape
        D_FF = two_dff // 2
        y = torch.empty((N, D_FF), dtype=torch.bfloat16, device=gu_c.device)
        if N * D_FF > 0:
            BLOCK_X = 1024
            _situ_glu_fwd_kernel[(triton.cdiv(N * D_FF, BLOCK_X),)](
                gu_c, y, gu_c.stride(0), y.stride(0),
                N, D_FF, float(beta1), float(beta2),
                BLOCK_X=BLOCK_X, num_warps=4,
            )
        ctx.save_for_backward(gu_c)
        ctx.beta1 = float(beta1)
        ctx.beta2 = float(beta2)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (gu_c,) = ctx.saved_tensors
        dy_c = dy.contiguous()
        N, two_dff = gu_c.shape
        D_FF = two_dff // 2
        dgu = torch.empty_like(gu_c)
        if N * D_FF > 0:
            BLOCK_X = 1024
            _situ_glu_bwd_kernel[(triton.cdiv(N * D_FF, BLOCK_X),)](
                dy_c, gu_c, dgu, dy_c.stride(0), gu_c.stride(0), dgu.stride(0),
                N, D_FF, ctx.beta1, ctx.beta2,
                BLOCK_X=BLOCK_X, num_warps=4,
            )
        return dgu, None, None


def fused_situ_glu(gu: torch.Tensor, beta1: float = 4.0, beta2: float = 25.0) -> torch.Tensor:
    if _use_triton(gu) and gu.dtype == torch.bfloat16:
        return _SiTUGLUActFn.apply(gu, beta1, beta2)
    dt = gu.dtype
    g, u = gu.float().chunk(2, dim=-1)
    phi = g * torch.sigmoid(beta1 * g) * torch.tanh(beta2 * g)
    return (phi * u).to(dt)


if _HAS_TRITON:
    @triton.jit
    def _swiglu_fwd_kernel(
        gu_ptr, y_ptr, stride_gun, stride_yn,
        N, D_FF,
        BLOCK_X: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_X + tl.arange(0, BLOCK_X)
        mask = col < D_FF
        base = row * stride_gun + col
        g = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + D_FF, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        y = (g * s) * u
        tl.store(y_ptr + row * stride_yn + col, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        dy_ptr, gu_ptr, dgu_ptr, stride_dyn, stride_gun, stride_dgun,
        N, D_FF,
        BLOCK_X: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_X + tl.arange(0, BLOCK_X)
        mask = col < D_FF
        base = row * stride_gun + col
        dy = tl.load(dy_ptr + row * stride_dyn + col, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + D_FF, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        phi = g * s
        dphi = s * (1.0 + g * (1.0 - s))
        dg = dy * u * dphi
        du = dy * phi
        out_base = row * stride_dgun + col
        tl.store(dgu_ptr + out_base, dg.to(tl.bfloat16), mask=mask)
        tl.store(dgu_ptr + out_base + D_FF, du.to(tl.bfloat16), mask=mask)


class _SwiGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: torch.Tensor):
        gu_c = gu.contiguous()
        N, two_dff = gu_c.shape
        D_FF = two_dff // 2
        y = torch.empty((N, D_FF), dtype=torch.bfloat16, device=gu_c.device)
        if N * D_FF > 0:
            BLOCK_X = 1024
            _swiglu_fwd_kernel[(N, triton.cdiv(D_FF, BLOCK_X))](
                gu_c, y, gu_c.stride(0), y.stride(0),
                N, D_FF,
                BLOCK_X=BLOCK_X, num_warps=4,
            )
        ctx.save_for_backward(gu_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (gu_c,) = ctx.saved_tensors
        dy_c = dy.contiguous()
        N, two_dff = gu_c.shape
        D_FF = two_dff // 2
        dgu = torch.empty_like(gu_c)
        if N * D_FF > 0:
            BLOCK_X = 1024
            _swiglu_bwd_kernel[(N, triton.cdiv(D_FF, BLOCK_X))](
                dy_c, gu_c, dgu, dy_c.stride(0), gu_c.stride(0), dgu.stride(0),
                N, D_FF,
                BLOCK_X=BLOCK_X, num_warps=4,
            )
        return dgu


def fused_swiglu(gu: torch.Tensor) -> torch.Tensor:
    if _use_triton(gu) and gu.dtype == torch.bfloat16:
        return _SwiGLUActFn.apply(gu)
    dt = gu.dtype
    g, u = gu.float().chunk(2, dim=-1)
    return (F.silu(g) * u).to(dt)


if _HAS_TRITON:
    @triton.jit
    def _doc_shortconv4_fwd_kernel(
        x_ptr, w_ptr, doc_ptr, y_ptr,
        stride_xn, stride_yn,
        N, C,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = cols < C

        d0 = tl.load(doc_ptr + row)
        w3 = tl.load(w_ptr + cols * 4 + 3, mask=mc, other=0.0).to(tl.float32)
        acc = tl.load(x_ptr + row * stride_xn + cols, mask=mc, other=0.0).to(tl.float32) * w3

        if row >= 1:
            if tl.load(doc_ptr + row - 1) == d0:
                w2 = tl.load(w_ptr + cols * 4 + 2, mask=mc, other=0.0).to(tl.float32)
                acc += tl.load(x_ptr + (row - 1) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32) * w2
        if row >= 2:
            if tl.load(doc_ptr + row - 2) == d0:
                w1 = tl.load(w_ptr + cols * 4 + 1, mask=mc, other=0.0).to(tl.float32)
                acc += tl.load(x_ptr + (row - 2) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32) * w1
        if row >= 3:
            if tl.load(doc_ptr + row - 3) == d0:
                w0 = tl.load(w_ptr + cols * 4 + 0, mask=mc, other=0.0).to(tl.float32)
                acc += tl.load(x_ptr + (row - 3) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32) * w0

        out = acc * tl.sigmoid(acc)
        tl.store(y_ptr + row * stride_yn + cols, out.to(tl.bfloat16), mask=mc)

    @triton.jit
    def _doc_shortconv4_bwd_pre_kernel(
        dy_ptr, x_ptr, w_ptr, doc_ptr, dz_ptr, dw_part_ptr,
        stride_dyn, stride_xn, stride_dzn,
        N, C,
        BLOCK_C: tl.constexpr, NUM_SMS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = cols < C

        w0 = tl.load(w_ptr + cols * 4 + 0, mask=mc, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + cols * 4 + 1, mask=mc, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + cols * 4 + 2, mask=mc, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + cols * 4 + 3, mask=mc, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        row = pid
        while row < N:
            d0 = tl.load(doc_ptr + row)
            x0 = tl.load(x_ptr + row * stride_xn + cols, mask=mc, other=0.0).to(tl.float32)
            x1 = tl.zeros([BLOCK_C], dtype=tl.float32)
            x2 = tl.zeros([BLOCK_C], dtype=tl.float32)
            x3 = tl.zeros([BLOCK_C], dtype=tl.float32)
            if row >= 1:
                if tl.load(doc_ptr + row - 1) == d0:
                    x1 = tl.load(x_ptr + (row - 1) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32)
            if row >= 2:
                if tl.load(doc_ptr + row - 2) == d0:
                    x2 = tl.load(x_ptr + (row - 2) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32)
            if row >= 3:
                if tl.load(doc_ptr + row - 3) == d0:
                    x3 = tl.load(x_ptr + (row - 3) * stride_xn + cols, mask=mc, other=0.0).to(tl.float32)

            z = x0 * w3 + x1 * w2 + x2 * w1 + x3 * w0
            sig = tl.sigmoid(z)
            dsilu = sig * (1.0 + z * (1.0 - sig))
            dy = tl.load(dy_ptr + row * stride_dyn + cols, mask=mc, other=0.0).to(tl.float32)
            dz = dy * dsilu
            tl.store(dz_ptr + row * stride_dzn + cols, dz.to(tl.bfloat16), mask=mc)

            dw3 += dz * x0
            dw2 += dz * x1
            dw1 += dz * x2
            dw0 += dz * x3
            row += NUM_SMS

        p_base = pid * (C * 4) + cols * 4
        tl.store(dw_part_ptr + p_base + 0, dw0, mask=mc)
        tl.store(dw_part_ptr + p_base + 1, dw1, mask=mc)
        tl.store(dw_part_ptr + p_base + 2, dw2, mask=mc)
        tl.store(dw_part_ptr + p_base + 3, dw3, mask=mc)

    @triton.jit
    def _doc_shortconv4_bwd_dx_kernel(
        dz_ptr, w_ptr, doc_ptr, dx_ptr,
        stride_dzn, stride_dxn,
        N, C,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = cols < C

        d0 = tl.load(doc_ptr + row)
        w3 = tl.load(w_ptr + cols * 4 + 3, mask=mc, other=0.0).to(tl.float32)
        dx = tl.load(dz_ptr + row * stride_dzn + cols, mask=mc, other=0.0).to(tl.float32) * w3

        if row + 1 < N:
            if tl.load(doc_ptr + row + 1) == d0:
                w2 = tl.load(w_ptr + cols * 4 + 2, mask=mc, other=0.0).to(tl.float32)
                dx += tl.load(dz_ptr + (row + 1) * stride_dzn + cols, mask=mc, other=0.0).to(tl.float32) * w2
        if row + 2 < N:
            if tl.load(doc_ptr + row + 2) == d0:
                w1 = tl.load(w_ptr + cols * 4 + 1, mask=mc, other=0.0).to(tl.float32)
                dx += tl.load(dz_ptr + (row + 2) * stride_dzn + cols, mask=mc, other=0.0).to(tl.float32) * w1
        if row + 3 < N:
            if tl.load(doc_ptr + row + 3) == d0:
                w0 = tl.load(w_ptr + cols * 4 + 0, mask=mc, other=0.0).to(tl.float32)
                dx += tl.load(dz_ptr + (row + 3) * stride_dzn + cols, mask=mc, other=0.0).to(tl.float32) * w0

        tl.store(dx_ptr + row * stride_dxn + cols, dx.to(tl.bfloat16), mask=mc)


class _DocShortConv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, conv_w: torch.Tensor, doc_id_flat: torch.Tensor):
        x_c = x.contiguous()
        w_c = conv_w.contiguous()
        d_c = doc_id_flat.to(torch.int32).contiguous()
        N, C = x_c.shape
        y = torch.empty_like(x_c)
        if N > 0 and C > 0:
            BLOCK_C = 256
            _doc_shortconv4_fwd_kernel[(N, triton.cdiv(C, BLOCK_C))](
                x_c, w_c, d_c, y,
                x_c.stride(0), y.stride(0),
                N, C, BLOCK_C=BLOCK_C, num_warps=4,
            )
        ctx.save_for_backward(x_c, w_c, d_c)
        ctx.w_dtype = conv_w.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c, d_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        N, C = x_c.shape
        dx = torch.empty_like(x_c)
        if N > 0 and C > 0:
            BLOCK_C = 256
            n_cblk = triton.cdiv(C, BLOCK_C)
            NUM_SMS = min(PERSIST_SMS if x_c.is_cuda else 16, N)
            dz = torch.empty_like(x_c)
            dw_part = torch.empty((NUM_SMS, C, 4), dtype=torch.float32, device=x_c.device)
            _doc_shortconv4_bwd_pre_kernel[(NUM_SMS, n_cblk)](
                dy_c, x_c, w_c, d_c, dz, dw_part,
                dy_c.stride(0), x_c.stride(0), dz.stride(0),
                N, C, BLOCK_C=BLOCK_C, NUM_SMS=NUM_SMS, num_warps=4,
            )
            _doc_shortconv4_bwd_dx_kernel[(N, n_cblk)](
                dz, w_c, d_c, dx,
                dz.stride(0), dx.stride(0),
                N, C, BLOCK_C=BLOCK_C, num_warps=4,
            )
            dw = dw_part.sum(dim=0).to(ctx.w_dtype)
        else:
            dx.zero_()
            dw = torch.zeros_like(w_c)
        return dx, dw, None


def doc_shortconv4_silu(x: torch.Tensor, conv_w: torch.Tensor, doc_id_flat: torch.Tensor) -> torch.Tensor:
    """Strictly causal 4-tap depthwise `ShortConv1d + SiLU` over `[N, C]` with exact `<eos>` & row isolation.
    `conv_w` has shape `[C, 4]` where `conv_w[:, 3]` is lag-0 (current token) and `conv_w[:, 0]` is lag-3.
    """
    if _use_triton(x) and x.dtype == torch.bfloat16:
        return _DocShortConv4Fn.apply(x, conv_w, doc_id_flat)
    N, C = x.shape
    if N == 0:
        return x
    dt = x.dtype
    xf = x.float()
    wf = conv_w.float()
    d = doc_id_flat.reshape(N)
    acc = xf * wf[:, 3].unsqueeze(0)
    z1 = xf.new_zeros((1, C))
    if N > 1:
        m1 = (d[1:] == d[:-1]).unsqueeze(-1)
        acc = acc + torch.cat([z1, torch.where(m1, xf[:-1] * wf[:, 2].unsqueeze(0), 0.0)], dim=0)
    if N > 2:
        m2 = (d[2:] == d[:-2]).unsqueeze(-1)
        acc = acc + torch.cat([xf.new_zeros((2, C)), torch.where(m2, xf[:-2] * wf[:, 1].unsqueeze(0), 0.0)], dim=0)
    if N > 3:
        m3 = (d[3:] == d[:-3]).unsqueeze(-1)
        acc = acc + torch.cat([xf.new_zeros((3, C)), torch.where(m3, xf[:-3] * wf[:, 0].unsqueeze(0), 0.0)], dim=0)
    return F.silu(acc).to(dt)


# ---------------------------------------------------------------------------
# 9. Fused Row-Wise 3TS Krause-RMS Spherical Retraction Step (32K DynEval)
#    Collapses 24 eager `[V, D]` HBM round-trips per chunk into ONE kernel!
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _sph_3ts_step_kernel(
        g_raw_ptr, Wh0_ptr, r0_head_ptr, r0_step_ptr, phi_ptr, h_rms_ptr,
        acc_g2_ptr, du_ptr, df_ptr, ds_ptr, W_cur_dt_ptr,
        inv_D, sat_scale, step_clip_rel, max_rel_tan,
        mul_u, neg_eta_u, mul_f, neg_eta_f, mul_s, neg_eta_s,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_U: tl.constexpr, USE_F: tl.constexpr, USE_S: tl.constexpr,
        HAS_RST: tl.constexpr, OUT_BF16: tl.constexpr,
    ):
        v = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        row_off = v * D + cols

        h_rms = tl.load(h_rms_ptr).to(tl.float32)
        g_raw = tl.load(g_raw_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        g = g_raw / h_rms

        g_sq_sum = tl.sum(g * g, axis=0)
        if HAS_RST:
            old_acc = 0.0
        else:
            old_acc = tl.load(acc_g2_ptr + v).to(tl.float32)
        new_acc = old_acc + inv_D * g_sq_sum
        tl.store(acc_g2_ptr + v, new_acc)

        phi = tl.load(phi_ptr + v).to(tl.float32)
        r0_h = tl.load(r0_head_ptr + v).to(tl.float32)
        r0_st = tl.load(r0_step_ptr + v).to(tl.float32)

        wh0 = tl.load(Wh0_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        w0_u = wh0 / r0_h

        row_pre = phi * tl.rsqrt(1.0 + sat_scale * new_acc)
        u = g * (row_pre * r0_st)

        u_dot_w0 = tl.sum(u * w0_u, axis=0)
        u_perp = tl.where(mask, u - u_dot_w0 * w0_u, 0.0)
        u_norm = tl.sqrt(tl.sum(u_perp * u_perp, axis=0))
        u_scale = tl.minimum((step_clip_rel * r0_h) / tl.maximum(u_norm, 1e-12), 1.0)
        u_perp = u_perp * u_scale

        delta_tot = tl.zeros([BLOCK_D], dtype=tl.float32)
        if USE_U:
            if HAS_RST:
                du_new = neg_eta_u * u_perp
            else:
                du_prev = tl.load(du_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
                du_new = du_prev * mul_u + neg_eta_u * u_perp
            tl.store(du_ptr + row_off, du_new, mask=mask)
            delta_tot += du_new
        if USE_F:
            if HAS_RST:
                df_new = neg_eta_f * u_perp
            else:
                df_prev = tl.load(df_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
                df_new = df_prev * mul_f + neg_eta_f * u_perp
            tl.store(df_ptr + row_off, df_new, mask=mask)
            delta_tot += df_new
        if USE_S:
            if HAS_RST:
                ds_new = neg_eta_s * u_perp
            else:
                ds_prev = tl.load(ds_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
                ds_new = ds_prev * mul_s + neg_eta_s * u_perp
            tl.store(ds_ptr + row_off, ds_new, mask=mask)
            delta_tot += ds_new

        d_dot_w0 = tl.sum(delta_tot * w0_u, axis=0)
        delta_tot = tl.where(mask, delta_tot - d_dot_w0 * w0_u, 0.0)
        d_norm = tl.sqrt(tl.sum(delta_tot * delta_tot, axis=0))
        d_scale = tl.minimum((max_rel_tan * r0_h) / tl.maximum(d_norm, 1e-12), 1.0)
        delta_tot = delta_tot * d_scale

        w_new = tl.where(mask, wh0 + delta_tot, 0.0)
        w_norm = tl.sqrt(tl.sum(w_new * w_new, axis=0))
        w_cur = w_new * (r0_h / tl.maximum(w_norm, 1e-10))
        if OUT_BF16:
            tl.store(W_cur_dt_ptr + row_off, w_cur.to(tl.bfloat16), mask=mask)
        else:
            tl.store(W_cur_dt_ptr + row_off, w_cur, mask=mask)


def sph_3ts_step_inplace(
    g_raw: torch.Tensor,
    Wh0: torch.Tensor,
    w0_unit: torch.Tensor,
    r0_head: torch.Tensor,
    r0_step: torch.Tensor,
    phi_prior: torch.Tensor,
    h_rms: torch.Tensor,
    acc_g2: torch.Tensor,
    delta_u,
    delta_f,
    delta_s,
    W_cur_dt: torch.Tensor,
    inv_D: float,
    sat_scale: float,
    step_clip_rel: float,
    max_rel_tan: float,
    mul_u: float,
    eta_u: float,
    mul_f: float,
    eta_f: float,
    mul_s: float,
    eta_s: float,
    has_rst: bool,
) -> None:
    """In-place 3TS Krause-RMS Spherical Retraction update writing `W_cur_dt` (`[V, D]` BF16/FP32) directly."""
    V, D = Wh0.shape
    use_u = delta_u is not None
    use_f = delta_f is not None
    use_s = delta_s is not None
    BLOCK_D = triton.next_power_of_2(D) if _HAS_TRITON else D
    if (
        _use_triton(Wh0)
        and BLOCK_D <= 2048
        and W_cur_dt.dtype in (torch.bfloat16, torch.float32)
        and g_raw.is_contiguous()
        and Wh0.is_contiguous()
        and W_cur_dt.is_contiguous()
    ):
        dummy = Wh0
        _sph_3ts_step_kernel[(V,)](
            g_raw,
            Wh0,
            r0_head.reshape(-1),
            r0_step.reshape(-1),
            phi_prior.reshape(-1),
            h_rms.reshape(-1),
            acc_g2,
            delta_u if use_u else dummy,
            delta_f if use_f else dummy,
            delta_s if use_s else dummy,
            W_cur_dt,
            float(inv_D),
            float(sat_scale),
            float(step_clip_rel),
            float(max_rel_tan),
            float(mul_u),
            float(-eta_u),
            float(mul_f),
            float(-eta_f),
            float(mul_s),
            float(-eta_s),
            D=D,
            BLOCK_D=BLOCK_D,
            USE_U=use_u,
            USE_F=use_f,
            USE_S=use_s,
            HAS_RST=bool(has_rst),
            OUT_BF16=(W_cur_dt.dtype == torch.bfloat16),
            num_warps=4 if BLOCK_D <= 1024 else 8,
        )
        return

    if has_rst:
        if use_u:
            delta_u.zero_()
        if use_f:
            delta_f.zero_()
        if use_s:
            delta_s.zero_()
        acc_g2.zero_()

    g = g_raw.float() / h_rms
    acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
    row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
    u = (g * row_pre[:, None]) * r0_step

    u_perp = u - (u * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
    u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
    u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

    delta_tot = None
    if use_u:
        delta_u.mul_(mul_u).add_(u_perp, alpha=-eta_u)
        delta_tot = delta_u.clone()
    if use_f:
        delta_f.mul_(mul_f).add_(u_perp, alpha=-eta_f)
        delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
    if use_s:
        delta_s.mul_(mul_s).add_(u_perp, alpha=-eta_s)
        delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

    delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
    d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
    delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
    W_new = Wh0 + delta_tot
    W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))
    W_cur_dt.copy_(W_cur.to(W_cur_dt.dtype))



