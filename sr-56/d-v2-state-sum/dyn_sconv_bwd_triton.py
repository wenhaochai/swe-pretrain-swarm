"""Research only: fused Triton dx + single-buffer tap-streamed dw backward for dynamic_sconv."""
from __future__ import annotations

import os
import inkling_sconv as stock
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

from dyn_sconv_triton import _INV3, FWD_BLOCK_N, _safe_mask_ptr, _use_triton, dyn_sconv_triton_fwd

BWD_BLOCK_N = 16


if _HAS_TRITON:
    @triton.jit
    def _dyn_sconv_dx_kernel(
        GY_ptr, DYN_ptr, ST_ptr, S1_ptr, S2_ptr, S3_ptr, DX_ptr,
        stride_gn, stride_dn, stride_dh, stride_s1, stride_s2, stride_s3, stride_dxn,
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

        gm = tl.load(GY_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=mc, other=0.0).to(tl.float32) * inv3
        d0 = tl.load(DYN_ptr + rows.to(tl.int64) * stride_dn + pid_h * stride_dh + 0, mask=mask_n, other=0.0).to(tl.float32)
        dx = gm + gm * (st0[None, :] + d0[:, None])

        if N > 1:
            v1 = mask_n & (rows + 1 < N)
            n1 = tl.minimum(rows + 1, N - 1)
            g1 = tl.load(GY_ptr + n1[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v1[:, None], other=0.0).to(tl.float32) * inv3
            s1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
            d1 = tl.load(DYN_ptr + n1.to(tl.int64) * stride_dn + pid_h * stride_dh + 1, mask=v1, other=0.0).to(tl.float32)
            dx = dx + (g1 * (st1[None, :] + d1[:, None])) * s1[:, None]

        if N > 2:
            v2 = mask_n & (rows + 2 < N)
            n2 = tl.minimum(rows + 2, N - 1)
            g2 = tl.load(GY_ptr + n2[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v2[:, None], other=0.0).to(tl.float32) * inv3
            s2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
            d2 = tl.load(DYN_ptr + n2.to(tl.int64) * stride_dn + pid_h * stride_dh + 2, mask=v2, other=0.0).to(tl.float32)
            dx = dx + (g2 * (st2[None, :] + d2[:, None])) * s2[:, None]

        if N > 3:
            v3 = mask_n & (rows + 3 < N)
            n3 = tl.minimum(rows + 3, N - 1)
            g3 = tl.load(GY_ptr + n3[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v3[:, None], other=0.0).to(tl.float32) * inv3
            s3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
            d3 = tl.load(DYN_ptr + n3.to(tl.int64) * stride_dn + pid_h * stride_dh + 3, mask=v3, other=0.0).to(tl.float32)
            dx = dx + (g3 * (st3[None, :] + d3[:, None])) * s3[:, None]

        tl.store(DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :], dx.to(DX_ptr.dtype.element_ty), mask=mc)


@torch.library.custom_op("sr56::dyn_sconv_bwd_full", mutates_args=())
def dyn_sconv_bwd_full(
    gy: torch.Tensor,
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.zeros_like(x), torch.zeros_like(dyn_w).contiguous(), torch.zeros_like(static_w3).contiguous()
    hd = C // num_heads
    if not _use_triton(x, hd):
        return stock.dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, num_heads)

    g2 = gy if gy.stride(-1) == 1 else gy.contiguous()
    dw3 = dyn_w.reshape(N, num_heads, 4)
    if dw3.stride(-1) != 1:
        dw3 = dw3.contiguous()
    st_c = static_w3.reshape(4, C).contiguous()
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    s1_p, st1 = _safe_mask_ptr(same1, g2)
    s2_p, st2 = _safe_mask_ptr(same2, g2)
    s3_p, st3 = _safe_mask_ptr(same3, g2)
    nw = 4 if hd <= 64 else 8
    _dyn_sconv_dx_kernel[(triton.cdiv(N, BWD_BLOCK_N), num_heads)](
        g2, dw3, st_c, s1_p, s2_p, s3_p, dx,
        g2.stride(0), dw3.stride(0), dw3.stride(1), st1, st2, st3, dx.stride(0),
        N, C, _INV3,
        HD=hd, BLOCK_N=BWD_BLOCK_N, num_warps=nw, num_stages=2, enable_fp_fusion=False,
    )

    # Reuse one [N, C] FP32 buffer across all four lags so PyTorch's exact reduction trees match stock.
    xf = x.float()
    g = g2.float() * _INV3
    buf = torch.empty((N, C), dtype=torch.float32, device=x.device)
    d_dyn = torch.empty((4, N, num_heads), dtype=torch.float32, device=x.device)
    d_st = torch.empty((4, C), dtype=torch.float32, device=x.device)
    torch.mul(g, xf, out=buf)
    torch.sum(buf.view(N, num_heads, hd), dim=-1, out=d_dyn[0])
    torch.sum(buf, dim=0, out=d_st[0])
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            buf[:lag].zero_()
            torch.mul(g[lag:], xf[:-lag] * same, out=buf[lag:])
        else:
            buf.zero_()
        torch.sum(buf.view(N, num_heads, hd), dim=-1, out=d_dyn[lag])
        torch.sum(buf, dim=0, out=d_st[lag])
    return dx, d_dyn.permute(1, 2, 0).reshape(dyn_w.shape).to(dyn_w.dtype).contiguous(), d_st.view(static_w3.shape).to(static_w3.dtype).contiguous()


@dyn_sconv_bwd_full.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x), torch.empty_like(dyn_w).contiguous(), torch.empty_like(static_w3).contiguous()


@torch.library.custom_op("sr56::dyn_sconv_full", mutates_args=())
def dyn_sconv_full_fwd(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    return dyn_sconv_triton_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)


@dyn_sconv_full_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x)


def _setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    if not torch.is_inference_mode_enabled():
        ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd_full(gy, x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_full_fwd.register_autograd(_backward, setup_context=_setup)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    N, _ = x.shape
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    dyn_w = torch.nn.functional.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    return dyn_sconv_full_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)


def patch(M):
    M.dynamic_sconv = dynamic_sconv
    return M
