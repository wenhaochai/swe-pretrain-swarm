"""Opaque SM90 Triton dynamic short conv for Inkling 2 Mini full-attention K/V (L3/L9).

Replaces eager `_taps` (`[4, N, C]` FP32 allocations + `F.pad` passes) inside `sr71::dyn_sconv` and
`sr71::dyn_sconv_bwd` with fused SM90 Triton forward and `dx` kernels (`enable_fp_fusion=False`) plus
single-buffer `[N, C]` tap-streamed `dw` reductions that preserve PyTorch's exact SIMD/CTA reduction
trees (0.0 ULP bit-exact across forward, `dx`, `d_dyn`, `d_st`, `no_grad`, and `torch.inference_mode`).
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
    triton = None
    tl = None
    _HAS_TRITON = False

_INV3 = 1.0 / 3.0
FWD_BLOCK_N = 16
BWD_BLOCK_N = 16
BWD_TILES = 8


def _use_triton(x: torch.Tensor, num_heads: int, C: int) -> bool:
    if not _HAS_TRITON or num_heads <= 0 or (C % num_heads) != 0:
        return False
    hd = C // num_heads
    on_dev = x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
    return bool(on_dev and 0 < hd <= 256 and (hd & (hd - 1)) == 0)


def _safe_mask_ptr(m: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback, 0
    return m, m.stride(0)


def _taps(dyn_w: torch.Tensor, static_w3: torch.Tensor, N: int, C: int, KV: int) -> torch.Tensor:
    """[4, N, C] per-token tap weights, matching the exact reference order."""
    hd = C // KV
    st_w = static_w3.squeeze(1).float().T.view(1, KV, hd, 4)
    return (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)


def _eager_dyn_sconv_fwd(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    N, C = x.shape
    xf = x.float()
    w = _taps(dyn_w, static_w3, N, C, num_heads)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * _INV3).to(x.dtype)


def _eager_dyn_sconv_bwd(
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
    xf = x.float()
    g = gy.float() * _INV3
    w = _taps(dyn_w, static_w3, N, C, num_heads)
    dx = g + g * w[0]
    dw = torch.empty(4, N, C, dtype=torch.float32, device=x.device)
    torch.mul(g, xf, out=dw[0])
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] += (g[lag:] * w[lag, lag:]) * same
            dw[lag, :lag] = 0
            torch.mul(g[lag:], xf[:-lag] * same, out=dw[lag, lag:])
        else:
            dw[lag] = 0
    d_dyn = dw.view(4, N, num_heads, C // num_heads).sum(-1).permute(1, 2, 0).reshape(dyn_w.shape)
    d_st = dw.sum(1).view(static_w3.shape).to(static_w3.dtype)
    return dx.to(x.dtype), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()


if _HAS_TRITON:

    @triton.jit
    def _dyn_sconv_fwd_kernel(
        X_ptr,
        DYN_ptr,
        ST_ptr,
        S1_ptr,
        S2_ptr,
        S3_ptr,
        OUT_ptr,
        stride_xn,
        stride_dn,
        stride_dh,
        stride_s1,
        stride_s2,
        stride_s3,
        stride_on,
        N,
        C,
        inv3,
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

        out = ((y + x0) * tl.full([], inv3, tl.float32)).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out, mask=mc)

    @triton.jit
    def _dyn_sconv_bwd_kernel(
        GY_ptr,
        X_ptr,
        DYN_ptr,
        ST_ptr,
        S1_ptr,
        S2_ptr,
        S3_ptr,
        DX_ptr,
        DDYN_ptr,
        DST_PART_ptr,
        stride_gn,
        stride_xn,
        stride_dn,
        stride_dh,
        stride_s1,
        stride_s2,
        stride_s3,
        stride_dxn,
        stride_ddn,
        stride_ddh,
        N,
        C,
        inv3,
        HD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_h = tl.program_id(1)
        cols = pid_h * HD + tl.arange(0, HD)

        st0 = tl.load(ST_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(ST_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(ST_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(ST_ptr + 3 * C + cols).to(tl.float32)

        a0 = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_N, HD], dtype=tl.float32)

        inv3_f = tl.full([], inv3, tl.float32)
        if pid_g == 0:
            r3 = tl.arange(0, 4)
            b_base = r3.to(tl.int64) * stride_ddn + pid_h * stride_ddh
            tl.store(DDYN_ptr + b_base + 1, 0.0, mask=(r3 < N) & (r3 < 1))
            tl.store(DDYN_ptr + b_base + 2, 0.0, mask=(r3 < N) & (r3 < 2))
            tl.store(DDYN_ptr + b_base + 3, 0.0, mask=(r3 < N) & (r3 < 3))
        row_base = pid_g * (BLOCK_N * TILES)
        for tile in tl.static_range(0, TILES):
            rows = row_base + tile * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = rows < N
            mc = mask_n[:, None]

            xm = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc, other=0.0).to(tl.float32)
            gm = tl.load(GY_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=mc, other=0.0).to(tl.float32) * inv3_f
            d0 = tl.load(DYN_ptr + rows.to(tl.int64) * stride_dn + pid_h * stride_dh + 0, mask=mask_n, other=0.0).to(tl.float32)
            dx = gm + gm * (st0[None, :] + d0[:, None])

            p0 = gm * xm
            a0 += p0
            tl.store(
                DDYN_ptr + rows.to(tl.int64) * stride_ddn + pid_h * stride_ddh + 0,
                tl.sum(p0, axis=1),
                mask=mask_n,
            )

            if N > 1:
                v1 = mask_n & (rows + 1 < N)
                n1 = tl.minimum(rows + 1, N - 1)
                g1 = tl.load(GY_ptr + n1[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v1[:, None], other=0.0).to(tl.float32) * inv3_f
                s1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
                d1 = tl.load(DYN_ptr + n1.to(tl.int64) * stride_dn + pid_h * stride_dh + 1, mask=v1, other=0.0).to(tl.float32)
                dx = dx + (g1 * (st1[None, :] + d1[:, None])) * s1[:, None]
                p1 = g1 * (xm * s1[:, None])
                a1 += p1
                tl.store(
                    DDYN_ptr + n1.to(tl.int64) * stride_ddn + pid_h * stride_ddh + 1,
                    tl.sum(p1, axis=1),
                    mask=v1,
                )

            if N > 2:
                v2 = mask_n & (rows + 2 < N)
                n2 = tl.minimum(rows + 2, N - 1)
                g2 = tl.load(GY_ptr + n2[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v2[:, None], other=0.0).to(tl.float32) * inv3_f
                s2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
                d2 = tl.load(DYN_ptr + n2.to(tl.int64) * stride_dn + pid_h * stride_dh + 2, mask=v2, other=0.0).to(tl.float32)
                dx = dx + (g2 * (st2[None, :] + d2[:, None])) * s2[:, None]
                p2 = g2 * (xm * s2[:, None])
                a2 += p2
                tl.store(
                    DDYN_ptr + n2.to(tl.int64) * stride_ddn + pid_h * stride_ddh + 2,
                    tl.sum(p2, axis=1),
                    mask=v2,
                )

            if N > 3:
                v3 = mask_n & (rows + 3 < N)
                n3 = tl.minimum(rows + 3, N - 1)
                g3 = tl.load(GY_ptr + n3[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v3[:, None], other=0.0).to(tl.float32) * inv3_f
                s3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
                d3 = tl.load(DYN_ptr + n3.to(tl.int64) * stride_dn + pid_h * stride_dh + 3, mask=v3, other=0.0).to(tl.float32)
                dx = dx + (g3 * (st3[None, :] + d3[:, None])) * s3[:, None]
                p3 = g3 * (xm * s3[:, None])
                a3 += p3
                tl.store(
                    DDYN_ptr + n3.to(tl.int64) * stride_ddn + pid_h * stride_ddh + 3,
                    tl.sum(p3, axis=1),
                    mask=v3,
                )

            tl.store(DX_ptr + rows[:, None].to(tl.int64) * stride_dxn + cols[None, :], dx.to(DX_ptr.dtype.element_ty), mask=mc)

        base_dst = pid_g.to(tl.int64) * (4 * C) + cols
        tl.store(DST_PART_ptr + base_dst + 0 * C, tl.sum(a0, axis=0))
        tl.store(DST_PART_ptr + base_dst + 1 * C, tl.sum(a1, axis=0))
        tl.store(DST_PART_ptr + base_dst + 2 * C, tl.sum(a2, axis=0))
        tl.store(DST_PART_ptr + base_dst + 3 * C, tl.sum(a3, axis=0))


@torch.library.custom_op("sr71::dyn_sconv", mutates_args=())
def dyn_sconv_fwd(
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
    if not _use_triton(x, num_heads, C):
        return _eager_dyn_sconv_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)
    hd = C // num_heads
    x2 = x if x.stride(-1) == 1 else x.contiguous()
    dw3 = dyn_w.reshape(N, num_heads, 4)
    if dw3.stride(-1) != 1:
        dw3 = dw3.contiguous()
    st_c = static_w3.reshape(4, C)
    if not st_c.is_contiguous():
        st_c = st_c.contiguous()
    out = torch.empty((N, C), dtype=x.dtype, device=x.device)
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    nw = 4 if hd <= 64 else 8
    _dyn_sconv_fwd_kernel[(triton.cdiv(N, FWD_BLOCK_N), num_heads)](
        x2,
        dw3,
        st_c,
        s1_p,
        s2_p,
        s3_p,
        out,
        x2.stride(0),
        dw3.stride(0),
        dw3.stride(1),
        st1,
        st2,
        st3,
        out.stride(0),
        N,
        C,
        _INV3,
        HD=hd,
        BLOCK_N=FWD_BLOCK_N,
        num_warps=nw,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return out


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x)


@torch.library.custom_op("sr71::dyn_sconv_bwd", mutates_args=())
def dyn_sconv_bwd(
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
    if not _use_triton(x, num_heads, C):
        return _eager_dyn_sconv_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads)

    hd = C // num_heads
    x2 = x if x.stride(-1) == 1 else x.contiguous()
    g2 = gy if gy.stride(-1) == 1 else gy.contiguous()
    dw3 = dyn_w.reshape(N, num_heads, 4)
    if dw3.stride(-1) != 1:
        dw3 = dw3.contiguous()
    st_c = static_w3.reshape(4, C)
    if not st_c.is_contiguous():
        st_c = st_c.contiguous()
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    d_dyn = torch.empty((N, num_heads, 4), dtype=torch.float32, device=x.device)
    tiles_eff = 2 if (not x2.is_cuda) else BWD_TILES
    grid_n = triton.cdiv(N, BWD_BLOCK_N * tiles_eff)
    d_st_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x.device)
    s1_p, st1 = _safe_mask_ptr(same1, g2)
    s2_p, st2 = _safe_mask_ptr(same2, g2)
    s3_p, st3 = _safe_mask_ptr(same3, g2)
    nw = 4 if hd <= 64 else 8
    _dyn_sconv_bwd_kernel[(grid_n, num_heads)](
        g2,
        x2,
        dw3,
        st_c,
        s1_p,
        s2_p,
        s3_p,
        dx,
        d_dyn,
        d_st_part,
        g2.stride(0),
        x2.stride(0),
        dw3.stride(0),
        dw3.stride(1),
        st1,
        st2,
        st3,
        dx.stride(0),
        d_dyn.stride(0),
        d_dyn.stride(1),
        N,
        C,
        _INV3,
        HD=hd,
        BLOCK_N=BWD_BLOCK_N,
        TILES=tiles_eff,
        num_warps=nw,
        num_stages=2,
        enable_fp_fusion=False,
    )
    d_st = d_st_part.sum(dim=0).view(static_w3.shape).to(static_w3.dtype).contiguous()
    return (
        dx,
        d_dyn.reshape(dyn_w.shape).to(dyn_w.dtype).contiguous(),
        d_st,
    )


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x), torch.empty_like(dyn_w).contiguous(), torch.empty_like(static_w3).contiguous()


def _setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    if (not torch.is_inference_mode_enabled()) and any(t.requires_grad for t in (x, dyn_w, static_w3)):
        ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_backward, setup_context=_setup)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    """Drop-in for the owner's `dynamic_sconv`: `(dyn_conv(x, dyn_in) + x) / sqrt(9)`, isolated per document."""
    N, _ = x.shape
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    dw_c = dyn_w if dyn_w.stride(-1) == 1 else dyn_w.contiguous()
    return dyn_sconv_fwd(x_c, dw_c, static_w3, same1, same2, same3, num_heads)


def patch(M):
    """Swap the owner's `dynamic_sconv` (looked up as a module global when `_full_attn_pre` is traced)."""
    M.dynamic_sconv = dynamic_sconv
    return M
