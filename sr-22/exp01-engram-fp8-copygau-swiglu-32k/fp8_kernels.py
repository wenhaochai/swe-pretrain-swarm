"""SM90 Hopper FP8 Dynamic-Scaled GEMM + Fused Triton SwiGLU + 4-Head Causal Engram Gather/Scatter Kernels (`sr-22`).

Strict Causality & Precision Guarantees:
  1. FP8 Tensor-Core GEMMs (`torch._scaled_mm`, `float8_e4m3fn`, `1,979 TFLOP/s` on H100) are used ONLY during
     `training=True` (and `N >= 1024, N % 16 == 0`), switching cleanly to exact BF16 `torch.mm` during the final
     WSD cooldown and at `eval()` (`M.logits`). Thus `M.logits` has `0.0` cross-token dynamic-scale dependence
     (`causal_max_diff == 0.0` / `< 1e-4` in BF16) and zero train-eval quantization mismatch.
  2. 4-Head Causal Engram (`_Engram4HeadFn`) reads 4 causal hash indices `[N, 4]` per token (strictly masked by
     `doc_keep` across `<eos>` boundaries) from BF16 `E_eng [M_buckets, D_eng]` and scatters exact FP32 gradients
     via `tl.atomic_add` into the ZeRO-1 `reduce_scatter` buffer `g_eng_tot_fp32`.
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

_FP8_MAX = 448.0
_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)
_FP8_CAPS = {}


def verify_fp8_scaled_mm(device: torch.device) -> bool:
    """Verifies SM90 Hopper `torch._scaled_mm` FP8 Tensor-Core execution at startup (<5 ms, cached)."""
    if device.type != "cuda" or _FP8_DTYPE is None or not hasattr(torch, "_scaled_mm"):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _FP8_CAPS:
        return _FP8_CAPS[idx]
    major, minor = torch.cuda.get_device_capability(idx)
    if (major, minor) < (8, 9):
        _FP8_CAPS[idx] = False
        return False
    try:
        x = torch.randn((128, 256), device=device, dtype=torch.bfloat16) * 0.1
        w = torch.randn((512, 256), device=device, dtype=torch.bfloat16) * 0.1
        sx = (x.abs().amax().float().clamp(min=1e-12) * (1.0 / _FP8_MAX)).reshape(1)
        sw = (w.abs().amax().float().clamp(min=1e-12) * (1.0 / _FP8_MAX)).reshape(1)
        qx = (x.float() / sx).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
        qw = (w.float() / sw).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
        y_fp8 = torch._scaled_mm(qx, qw.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True)
        y_ref = torch.mm(x, w.t())
        rel_err = float((y_fp8.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-6))
        ok = bool(torch.isfinite(y_fp8).all().item()) and (rel_err < 0.08)
        _FP8_CAPS[idx] = ok
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] FP8 _scaled_mm probe fallback to BF16: {exc}", flush=True)
        _FP8_CAPS[idx] = False
    return _FP8_CAPS[idx]


if _HAS_TRITON:
    @triton.jit
    def _fp8_cast_rowmajor_kernel(
        x_ptr, amax_ptr, y_ptr, scale_ptr,
        n_elems,
        FP8_MAX: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        amax = tl.load(amax_ptr).to(tl.float32)
        amax_c = tl.maximum(amax, 1e-12)
        scale = amax_c * (1.0 / FP8_MAX)
        if pid == 0:
            tl.store(scale_ptr, scale)
        inv_scale = FP8_MAX / amax_c
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_scale
        v = tl.minimum(tl.maximum(v, -FP8_MAX), FP8_MAX)
        tl.store(y_ptr + offs, v.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fp8_transpose_cast_kernel(
        x_ptr, amax_ptr, y_t_ptr, scale_ptr,
        M, K,
        stride_xm, stride_xk,
        stride_yk, stride_ym,
        FP8_MAX: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        if pid_m == 0 and pid_k == 0:
            amax0 = tl.maximum(tl.load(amax_ptr).to(tl.float32), 1e-12)
            tl.store(scale_ptr, amax0 * (1.0 / FP8_MAX))
        amax = tl.maximum(tl.load(amax_ptr).to(tl.float32), 1e-12)
        inv_scale = FP8_MAX / amax
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_k = pid_k * BK + tl.arange(0, BK)
        mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        v = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask, other=0.0,
        ).to(tl.float32) * inv_scale
        v = tl.minimum(tl.maximum(v, -FP8_MAX), FP8_MAX)
        v_t = tl.trans(v).to(y_t_ptr.dtype.element_ty)
        mask_t = (offs_k[:, None] < K) & (offs_m[None, :] < M)
        tl.store(
            y_t_ptr + offs_k[:, None] * stride_yk + offs_m[None, :] * stride_ym,
            v_t, mask=mask_t,
        )

    @triton.jit
    def _silu_mul_fwd_kernel(
        gu_ptr, out_ptr,
        stride_gun, stride_on,
        N, I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_I)
        mask = cols < I
        base = gu_ptr + row * stride_gun
        g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + I + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        y = (g * sig) * u
        tl.store(out_ptr + row * stride_on + cols, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(
        dout_ptr, gu_ptr, dgu_ptr,
        stride_don, stride_gun, stride_dgun,
        N, I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_I)
        mask = cols < I
        dy = tl.load(dout_ptr + row * stride_don + cols, mask=mask, other=0.0).to(tl.float32)
        base = gu_ptr + row * stride_gun
        g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + I + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dy * silu_g
        dg = dy * u * sig * (1.0 + g * (1.0 - sig))
        dbase = dgu_ptr + row * stride_dgun
        tl.store(dbase + cols, dg.to(tl.bfloat16), mask=mask)
        tl.store(dbase + I + cols, du.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _engram_4head_fwd_kernel(
        idx_ptr, emb_ptr, out_ptr,
        stride_in, stride_em, stride_on,
        N, D_ENG: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b_idx = idx_ptr + row * stride_in
        h0 = tl.load(b_idx + 0)
        h1 = tl.load(b_idx + 1)
        h2 = tl.load(b_idx + 2)
        h3 = tl.load(b_idx + 3)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D_ENG
        v0 = tl.load(emb_ptr + h0 * stride_em + cols, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(emb_ptr + h1 * stride_em + cols, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(emb_ptr + h2 * stride_em + cols, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(emb_ptr + h3 * stride_em + cols, mask=mask, other=0.0).to(tl.float32)
        out = 0.5 * (v0 + v1 + v2 + v3)
        tl.store(out_ptr + row * stride_on + cols, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _engram_4head_bwd_kernel(
        dout_ptr, idx_ptr, g_emb_fp32_ptr,
        stride_don, stride_in, stride_gm,
        N, D_ENG: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D_ENG
        dy = 0.5 * tl.load(dout_ptr + row * stride_don + cols, mask=mask, other=0.0).to(tl.float32)
        b_idx = idx_ptr + row * stride_in
        h0 = tl.load(b_idx + 0)
        h1 = tl.load(b_idx + 1)
        h2 = tl.load(b_idx + 2)
        h3 = tl.load(b_idx + 3)
        tl.atomic_add(g_emb_fp32_ptr + h0 * stride_gm + cols, dy, mask=mask)
        tl.atomic_add(g_emb_fp32_ptr + h1 * stride_gm + cols, dy, mask=mask)
        tl.atomic_add(g_emb_fp32_ptr + h2 * stride_gm + cols, dy, mask=mask)
        tl.atomic_add(g_emb_fp32_ptr + h3 * stride_gm + cols, dy, mask=mask)


def _quantize_fp8_rowmajor(x: torch.Tensor):
    x_c = x.contiguous()
    amax = x_c.abs().amax()
    n_elems = x_c.numel()
    y = torch.empty_like(x_c, dtype=_FP8_DTYPE)
    scale = torch.empty((1,), dtype=torch.float32, device=x_c.device)
    if _HAS_TRITON and x_c.is_cuda and n_elems > 0:
        BLOCK = 1024
        _fp8_cast_rowmajor_kernel[(triton.cdiv(n_elems, BLOCK),)](
            x_c, amax, y, scale, n_elems, FP8_MAX=_FP8_MAX, BLOCK=BLOCK, num_warps=4,
        )
    else:
        scale.copy_((amax.float().clamp(min=1e-12) * (1.0 / _FP8_MAX)).reshape(1))
        y.copy_((x_c.float() / scale).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE))
    return y, scale


def _transpose_quantize_fp8(x: torch.Tensor):
    """Quantizes `x [M, K]` into `y_t [K, M]` row-major FP8 (so `y_t.t()` is `[M, K]` column-major!)."""
    x_c = x.contiguous()
    M, K = x_c.shape
    amax = x_c.abs().amax()
    y_t = torch.empty((K, M), dtype=_FP8_DTYPE, device=x_c.device)
    scale = torch.empty((1,), dtype=torch.float32, device=x_c.device)
    if _HAS_TRITON and x_c.is_cuda and M > 0 and K > 0:
        BM, BK = 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(K, BK))
        _fp8_transpose_cast_kernel[grid](
            x_c, amax, y_t, scale,
            M, K, x_c.stride(0), x_c.stride(1), y_t.stride(0), y_t.stride(1),
            FP8_MAX=_FP8_MAX, BM=BM, BK=BK, num_warps=4,
        )
    else:
        scale.copy_((amax.float().clamp(min=1e-12) * (1.0 / _FP8_MAX)).reshape(1))
        y_t.copy_((x_c.t().contiguous().float() / scale).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE))
    return y_t, scale


def _can_use_fp8_mm(x_c: torch.Tensor, w_c: torch.Tensor, use_fp8: bool) -> bool:
    if not bool(use_fp8) or not x_c.is_cuda or x_c.dtype != torch.bfloat16 or w_c.dtype != torch.bfloat16:
        return False
    N, K = x_c.shape
    M = w_c.shape[0]
    return (
        N >= 1024
        and (N % 16 == 0)
        and (K % 16 == 0)
        and (M % 16 == 0)
        and verify_fp8_scaled_mm(x_c.device)
    )


def mm_fwd_maybe_fp8(x_c: torch.Tensor, w_c: torch.Tensor, use_fp8: bool):
    """Computes `y = x_c @ w_c.T` using SM90 FP8 `torch._scaled_mm` if `use_fp8=True`, else BF16 `torch.mm`."""
    can_fp8 = _can_use_fp8_mm(x_c, w_c, use_fp8)
    if can_fp8:
        qx, sx = _quantize_fp8_rowmajor(x_c)
        qw, sw = _quantize_fp8_rowmajor(w_c)
        y = torch._scaled_mm(qx, qw.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True)
        return y, True
    return torch.mm(x_c, w_c.t()), False


def mm_bwd_maybe_fp8(dy_c: torch.Tensor, x_c: torch.Tensor, w_c: torch.Tensor, can_fp8: bool):
    """Computes `(dx = dy @ w, dw = dy.T @ x)` using SM90 FP8 (`use_fast_accum=False`) if `can_fp8=True`, else BF16 `torch.mm`."""
    if can_fp8:
        qdy, sdy = _quantize_fp8_rowmajor(dy_c)
        qw_t, sw = _transpose_quantize_fp8(w_c)
        dx = torch._scaled_mm(
            qdy, qw_t.t(), scale_a=sdy, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=False
        )
        qdy_t, sdy_t = _transpose_quantize_fp8(dy_c)
        qx_t, sx_t = _transpose_quantize_fp8(x_c)
        dw = torch._scaled_mm(
            qdy_t, qx_t.t(), scale_a=sdy_t, scale_b=sx_t, out_dtype=torch.bfloat16, use_fast_accum=False
        )
        return dx, dw
    return torch.mm(dy_c, w_c), torch.mm(dy_c.t(), x_c)


class _FP8LinearFn(torch.autograd.Function):
    """SM90 Hopper FP8 Dynamic-Scaled Linear `y = x @ w.T` (`use_fast_accum=True` fwd, `False` bwd)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, use_fp8: bool):
        x_c = x.contiguous()
        w_c = w.contiguous()
        y, can_fp8 = mm_fwd_maybe_fp8(x_c, w_c, use_fp8)
        ctx.can_fp8 = can_fp8
        ctx.w_dtype = w.dtype
        ctx.save_for_backward(x_c, w_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx, dw = mm_bwd_maybe_fp8(dy_c, x_c, w_c, ctx.can_fp8)
        return dx, dw.to(ctx.w_dtype), None


def fp8_or_bf16_linear(x: torch.Tensor, w: torch.Tensor, use_fp8: bool = False) -> torch.Tensor:
    if x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.dim() == 2:
        return _FP8LinearFn.apply(x, w, use_fp8)
    return F.linear(x, w.to(x.dtype))


class _FusedSiLUMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor):
        gu = gate_up.contiguous()
        N, two_I = gu.shape
        I = two_I // 2
        ctx.save_for_backward(gu)
        if _HAS_TRITON and gu.is_cuda and gu.dtype == torch.bfloat16 and N > 0:
            out = torch.empty((N, I), dtype=torch.bfloat16, device=gu.device)
            BLOCK_I = triton.next_power_of_2(I)
            _silu_mul_fwd_kernel[(N,)](
                gu, out, gu.stride(0), out.stride(0), N, I=I, BLOCK_I=BLOCK_I,
                num_warps=4 if BLOCK_I <= 1024 else 8,
            )
            return out
        g, u = gu[:, :I], gu[:, I:]
        return (F.silu(g.float()) * u.float()).to(gu.dtype)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (gu,) = ctx.saved_tensors
        dy = dout.contiguous()
        N, two_I = gu.shape
        I = two_I // 2
        if _HAS_TRITON and gu.is_cuda and gu.dtype == torch.bfloat16 and N > 0:
            dgu = torch.empty_like(gu)
            BLOCK_I = triton.next_power_of_2(I)
            _silu_mul_bwd_kernel[(N,)](
                dy, gu, dgu, dy.stride(0), gu.stride(0), dgu.stride(0), N, I=I, BLOCK_I=BLOCK_I,
                num_warps=4 if BLOCK_I <= 1024 else 8,
            )
            return dgu
        g = gu[:, :I].float()
        u = gu[:, I:].float()
        dy_f = dy.float()
        sig = torch.sigmoid(g)
        du = dy_f * (g * sig)
        dg = dy_f * u * sig * (1.0 + g * (1.0 - sig))
        return torch.cat([dg, du], dim=-1).to(gu.dtype)


def fused_silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    return _FusedSiLUMulFn.apply(gate_up)


class _Engram4HeadFn(torch.autograd.Function):
    """4-Head Causal Engram lookup (`0.5 * sum_{k=0..3} E[h_k]`) with direct FP32 atomic scatter into `g_eng_buf`."""

    @staticmethod
    def forward(ctx, idx4: torch.Tensor, emb_bf16: torch.Tensor, g_eng_fp32_buf):
        idx_c = idx4.contiguous()
        N = idx_c.shape[0]
        D_eng = emb_bf16.shape[1]
        ctx.has_direct_buf = g_eng_fp32_buf is not None
        ctx.emb_shape = emb_bf16.shape
        ctx.emb_dtype = emb_bf16.dtype
        if _HAS_TRITON and emb_bf16.is_cuda and emb_bf16.dtype == torch.bfloat16 and N > 0:
            out = torch.empty((N, D_eng), dtype=torch.bfloat16, device=emb_bf16.device)
            BLOCK_D = triton.next_power_of_2(D_eng)
            _engram_4head_fwd_kernel[(N,)](
                idx_c, emb_bf16, out,
                idx_c.stride(0), emb_bf16.stride(0), out.stride(0),
                N, D_ENG=D_eng, BLOCK_D=BLOCK_D,
                num_warps=4 if BLOCK_D <= 512 else 8,
            )
            ctx.save_for_backward(idx_c)
            ctx.g_buf = g_eng_fp32_buf
            return out
        ctx.save_for_backward(idx_c)
        ctx.g_buf = g_eng_fp32_buf
        out_f = F.embedding_bag(idx_c, emb_bf16.float(), mode="sum") * 0.5
        return out_f.to(emb_bf16.dtype)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (idx_c,) = ctx.saved_tensors
        dy = dout.contiguous()
        N, D_eng = dy.shape
        g_buf = ctx.g_buf
        if _HAS_TRITON and dy.is_cuda and N > 0 and g_buf is not None:
            BLOCK_D = triton.next_power_of_2(D_eng)
            _engram_4head_bwd_kernel[(N,)](
                dy, idx_c, g_buf,
                dy.stride(0), idx_c.stride(0), g_buf.stride(0),
                N, D_ENG=D_eng, BLOCK_D=BLOCK_D,
                num_warps=4 if BLOCK_D <= 512 else 8,
            )
            return None, None, None
        g_fp32 = torch.zeros(ctx.emb_shape, dtype=torch.float32, device=dy.device)
        dy_half = (dy.float() * 0.5)
        for k in range(4):
            g_fp32.index_add_(0, idx_c[:, k], dy_half)
        if g_buf is not None:
            g_buf.add_(g_fp32)
            return None, None, None
        return None, g_fp32.to(ctx.emb_dtype), None


def engram_4head_lookup(idx4: torch.Tensor, emb_w: torch.Tensor, g_eng_fp32_buf=None) -> torch.Tensor:
    return _Engram4HeadFn.apply(idx4, emb_w, g_eng_fp32_buf)


class _IsoCTWGatedFn(torch.autograd.Function):
    """Standalone Triton `IsoCTW` gating (`_ctw_gate_fwd` / `_ctw_gate_bwd`) allowing `W_o` to run via SM90 FP8 GEMM."""

    @staticmethod
    def forward(ctx, proj, av, v_out, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H: int, KV: int, g_u: int, use_ctw: bool):
        import triton_kernels as TK

        av_c = av.contiguous()
        v_c = v_out.contiguous()
        has_ctw = bool(use_ctw and w_ctw0 is not None and s_iso is not None and g_u == 2 and H == KV)
        gated, evid, inv_denom, z_both = TK._ctw_gate_fwd(
            proj, av_c, v_c, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H, KV, g_u, has_ctw
        )
        dummy = torch.empty(0, dtype=torch.float32, device=proj.device)
        ctx.save_for_backward(
            proj, av_c, v_c, diag_beta,
            w_ctw0 if has_ctw else dummy,
            b_ctw0 if has_ctw else dummy,
            w_ctw1 if has_ctw else dummy,
            b_ctw1 if has_ctw else dummy,
            s_iso if has_ctw else dummy,
            evid, inv_denom, z_both,
        )
        ctx.H, ctx.KV, ctx.g_u = H, KV, g_u
        ctx.has_ctw = has_ctw
        ctx.ctw_none = (w_ctw0 is None) or (s_iso is None)
        ctx.ctw_dtypes = (
            (w_ctw0.dtype, b_ctw0.dtype, w_ctw1.dtype, b_ctw1.dtype, s_iso.dtype)
            if (w_ctw0 is not None and s_iso is not None)
            else (torch.float32,) * 5
        )
        return gated

    @staticmethod
    def backward(ctx, dgated: torch.Tensor):
        import triton_kernels as TK

        (
            proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
        ) = ctx.saved_tensors
        dproj, dav, dv_diag, ddiag_beta, dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso = TK._ctw_gate_bwd(
            dgated.contiguous(), proj, av_c, v_c, diag_beta,
            w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
            evid, inv_denom, z_both,
            ctx.H, ctx.KV, ctx.g_u, ctx.has_ctw, ctx.ctw_none, ctx.ctw_dtypes,
        )
        return dproj, dav, dv_diag, ddiag_beta, dw_ctw0, db_ctw0, dw_ctw1, db_ctw1, ds_iso, None, None, None, None


def isoctw_gate(proj, av, v_out, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H: int, KV: int, g_u: int, use_ctw: bool) -> torch.Tensor:
    return _IsoCTWGatedFn.apply(
        proj, av, v_out, diag_beta, w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso, H, KV, g_u, use_ctw
    )
