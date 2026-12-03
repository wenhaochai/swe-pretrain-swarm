"""Research only: fused Triton 4-tap dynamic short convolution for full-attention K/V (L3/L9)."""
from __future__ import annotations

import os
import inkling_sconv as stock
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_INV3 = 1.0 / 3.0
FWD_BLOCK_N = 16


def _use_triton(x: torch.Tensor, hd: int) -> bool:
    return bool(_HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1") and hd <= 256 and (hd & (hd - 1)) == 0)


def _safe_mask_ptr(m: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback, 0
    return m, m.stride(0)


if _HAS_TRITON:
    @triton.jit
    def _dyn_sconv_fwd_kernel(
        X_ptr, DYN_ptr, ST_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_dn, stride_dh, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv3,
        HD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_h * HD + tl.arange(0, HD)
        mask_n = rows < N
        mc = mask_n[:, None]

        st0 = tl.load(ST_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(ST_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(ST_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(ST_ptr + 3 * C + cols).to(tl.float32)

        d_base = rows.to(tl.int64) * stride_dn + pid_h * stride_dh
        d0 = tl.load(DYN_ptr + d_base + 0, mask=mask_n, other=0.0).to(tl.float32)
        d1 = tl.load(DYN_ptr + d_base + 1, mask=mask_n, other=0.0).to(tl.float32)
        d2 = tl.load(DYN_ptr + d_base + 2, mask=mask_n, other=0.0).to(tl.float32)
        d3 = tl.load(DYN_ptr + d_base + 3, mask=mask_n, other=0.0).to(tl.float32)

        w0 = st0[None, :] + d0[:, None]
        w1 = st1[None, :] + d1[:, None]
        w2 = st2[None, :] + d2[:, None]
        w3 = st3[None, :] + d3[:, None]

        x0 = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc, other=0.0).to(tl.float32)
        y = x0 * w0

        if N > 1:
            v1 = mask_n & (rows >= 1)
            p1 = tl.maximum(rows - 1, 0)
            s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + p1[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v1[:, None], other=0.0).to(tl.float32)
            y = y + (x1 * s1[:, None]) * w1

        if N > 2:
            v2 = mask_n & (rows >= 2)
            p2 = tl.maximum(rows - 2, 0)
            s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + p2[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v2[:, None], other=0.0).to(tl.float32)
            y = y + (x2 * s2[:, None]) * w2

        if N > 3:
            v3 = mask_n & (rows >= 3)
            p3 = tl.maximum(rows - 3, 0)
            s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + p3[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v3[:, None], other=0.0).to(tl.float32)
            y = y + (x3 * s3[:, None]) * w3

        out = ((y + x0) * inv3).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out, mask=mc)

@torch.library.custom_op("sr56::dyn_sconv_triton", mutates_args=())
def dyn_sconv_triton_fwd(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return x.clone()
    hd = C // num_heads
    if not _use_triton(x, hd):
        return stock.dyn_sconv_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)
    x2 = x if x.stride(-1) == 1 else x.contiguous()
    dw3 = dyn_w.reshape(N, num_heads, 4)
    if dw3.stride(-1) != 1:
        dw3 = dw3.contiguous()
    st_c = static_w3.reshape(4, C).contiguous()
    out = torch.empty_like(x2)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    nw = 4 if hd <= 64 else 8
    _dyn_sconv_fwd_kernel[(triton.cdiv(N, FWD_BLOCK_N), num_heads)](
        x2, dw3, st_c, s1_p, s2_p, s3_p, out,
        x2.stride(0), dw3.stride(0), dw3.stride(1), st1, st2, st3, out.stride(0),
        N, C, _INV3,
        HD=hd, BLOCK_N=FWD_BLOCK_N, num_warps=nw, num_stages=2, enable_fp_fusion=False,
    )
    return out


@dyn_sconv_triton_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x)


def _setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    if not torch.is_inference_mode_enabled():
        ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = stock.dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_triton_fwd.register_autograd(_backward, setup_context=_setup)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    """Drop-in for `inkling_sconv.dynamic_sconv`, keeping the same `F.linear` projection and guarding inference mode."""
    N, _ = x.shape
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    return dyn_sconv_triton_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)


def patch(M):
    M.dynamic_sconv = dynamic_sconv
    return M
