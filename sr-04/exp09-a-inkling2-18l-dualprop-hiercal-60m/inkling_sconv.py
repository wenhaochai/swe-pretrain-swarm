"""Fused SM90 Triton + Opaque Custom-Op Short Convolutions for Inkling 2 Mini (`sr-04/exp07`).

Covers:
  1. `static_sconv(x, w3, same1, same2, same3)` — `1/sqrt(5)`-scaled `<eos>`-isolated 4-tap residual conv (`local_spill=0B`).
  2. `canon_sconv(x, w3, same1, same2, same3)` — unit-gain (`1.0`) `<eos>`-isolated 4-tap residual conv (`Q-Canon` / `Canon-D`,
     zero-initialized `w3` so step 0 is an exact identity, `local_spill=0B`).
  3. `dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)` — Full-32K dynamic+static K/V conv.
"""
import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

INV_SQRT5 = 1.0 / math.sqrt(5.0)
UNIT_SCALE = 1.0
INV_3 = 1.0 / 3.0
N_SLOTS_STATIC = 32


if HAS_TRITON:
    @triton.jit
    def _static_sconv_fwd_kernel(
        X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, Y_ptr,
        stride_xn, C, N, inv_scale,
        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C
        m_nc = mask_n[:, None] & mask_c[None, :]

        w0 = tl.load(W_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        x0 = tl.load(
            X_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_nc, other=0.0,
        ).to(tl.float32)
        acc = x0 * (w0[None, :] + 1.0)

        m1 = mask_n & (offs_n >= 1)
        idx1 = tl.maximum(offs_n - 1, 0)
        s1 = tl.load(S1_ptr + idx1, mask=m1 & (idx1 < tl.maximum(N - 1, 0)), other=0.0).to(tl.float32)
        x1 = tl.load(
            X_ptr + idx1[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m1[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        acc += (x1 * s1[:, None]) * w1[None, :]

        m2 = mask_n & (offs_n >= 2)
        idx2 = tl.maximum(offs_n - 2, 0)
        s2 = tl.load(S2_ptr + idx2, mask=m2 & (idx2 < tl.maximum(N - 2, 0)), other=0.0).to(tl.float32)
        x2 = tl.load(
            X_ptr + idx2[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m2[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        acc += (x2 * s2[:, None]) * w2[None, :]

        m3 = mask_n & (offs_n >= 3)
        idx3 = tl.maximum(offs_n - 3, 0)
        s3 = tl.load(S3_ptr + idx3, mask=m3 & (idx3 < tl.maximum(N - 3, 0)), other=0.0).to(tl.float32)
        x3 = tl.load(
            X_ptr + idx3[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m3[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        acc += (x3 * s3[:, None]) * w3[None, :]

        out = acc * inv_scale
        tl.store(
            Y_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            out.to(Y_ptr.dtype.element_ty),
            mask=m_nc,
        )

    @triton.jit
    def _static_sconv_bwd_kernel(
        GY_ptr, X_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, DX_ptr, DW_SLOTS_ptr,
        stride_xn, C, N, inv_scale, n_slots,
        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C
        m_nc = mask_n[:, None] & mask_c[None, :]

        w0 = tl.load(W_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        x0 = tl.load(
            X_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_nc, other=0.0,
        ).to(tl.float32)
        g0 = tl.load(
            GY_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_nc, other=0.0,
        ).to(tl.float32) * inv_scale

        dw0 = tl.sum(g0 * x0, axis=0)

        m_lag1 = mask_n & (offs_n >= 1)
        im1 = tl.maximum(offs_n - 1, 0)
        s1_bwd = tl.load(S1_ptr + im1, mask=m_lag1 & (im1 < tl.maximum(N - 1, 0)), other=0.0).to(tl.float32)
        xm1 = tl.load(
            X_ptr + im1[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_lag1[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        dw1 = tl.sum((g0 * s1_bwd[:, None]) * xm1, axis=0)

        m_lag2 = mask_n & (offs_n >= 2)
        im2 = tl.maximum(offs_n - 2, 0)
        s2_bwd = tl.load(S2_ptr + im2, mask=m_lag2 & (im2 < tl.maximum(N - 2, 0)), other=0.0).to(tl.float32)
        xm2 = tl.load(
            X_ptr + im2[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_lag2[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        dw2 = tl.sum((g0 * s2_bwd[:, None]) * xm2, axis=0)

        m_lag3 = mask_n & (offs_n >= 3)
        im3 = tl.maximum(offs_n - 3, 0)
        s3_bwd = tl.load(S3_ptr + im3, mask=m_lag3 & (im3 < tl.maximum(N - 3, 0)), other=0.0).to(tl.float32)
        xm3 = tl.load(
            X_ptr + im3[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_lag3[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        dw3 = tl.sum((g0 * s3_bwd[:, None]) * xm3, axis=0)

        dx = g0 * (w0[None, :] + 1.0)

        mp1 = mask_n & ((offs_n + 1) < N)
        ip1 = tl.minimum(offs_n + 1, tl.maximum(N - 1, 0))
        s1_f = tl.load(S1_ptr + offs_n, mask=mp1, other=0.0).to(tl.float32)
        gp1 = tl.load(
            GY_ptr + ip1[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=mp1[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32) * inv_scale
        dx += (gp1 * s1_f[:, None]) * w1[None, :]

        mp2 = mask_n & ((offs_n + 2) < N)
        ip2 = tl.minimum(offs_n + 2, tl.maximum(N - 1, 0))
        s2_f = tl.load(S2_ptr + offs_n, mask=mp2, other=0.0).to(tl.float32)
        gp2 = tl.load(
            GY_ptr + ip2[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=mp2[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32) * inv_scale
        dx += (gp2 * s2_f[:, None]) * w2[None, :]

        mp3 = mask_n & ((offs_n + 3) < N)
        ip3 = tl.minimum(offs_n + 3, tl.maximum(N - 1, 0))
        s3_f = tl.load(S3_ptr + offs_n, mask=mp3, other=0.0).to(tl.float32)
        gp3 = tl.load(
            GY_ptr + ip3[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=mp3[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32) * inv_scale
        dx += (gp3 * s3_f[:, None]) * w3[None, :]

        tl.store(
            DX_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            dx.to(DX_ptr.dtype.element_ty),
            mask=m_nc,
        )

        slot = pid_n % n_slots
        slot_base = DW_SLOTS_ptr + slot * (4 * C)
        tl.atomic_add(slot_base + 0 * C + offs_c, dw0, mask=mask_c)
        tl.atomic_add(slot_base + 1 * C + offs_c, dw1, mask=mask_c)
        tl.atomic_add(slot_base + 2 * C + offs_c, dw2, mask=mask_c)
        tl.atomic_add(slot_base + 3 * C + offs_c, dw3, mask=mask_c)


def _use_triton(x: torch.Tensor) -> bool:
    if not HAS_TRITON:
        return False
    if x.is_cuda:
        return True
    return type(_static_sconv_fwd_kernel).__name__ == "InterpretedFunction"


def _sconv_fwd_impl(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, scale: float) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return torch.empty_like(x)
    if _use_triton(x):
        xc = x.contiguous()
        wf = w3.squeeze(1).float().contiguous()
        s1 = same1.reshape(-1).contiguous()
        s2 = same2.reshape(-1).contiguous()
        s3 = same3.reshape(-1).contiguous()
        y = torch.empty_like(xc)
        BM, BC = 64, 64
        grid = (triton.cdiv(N, BM), triton.cdiv(C, BC))
        _static_sconv_fwd_kernel[grid](
            xc, wf, s1, s2, s3, y,
            xc.stride(0), C, N, scale,
            BLOCK_N=BM, BLOCK_C=BC, num_warps=8, num_stages=1,
        )
        return y
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * (wf[0] + 1.0)
    if N > 1:
        y[1:].add_((xf[:-1] * same1) * wf[1])
    if N > 2:
        y[2:].add_((xf[:-2] * same2) * wf[2])
    if N > 3:
        y[3:].add_((xf[:-3] * same3) * wf[3])
    if scale != 1.0:
        y.mul_(scale)
    return y.to(x.dtype).contiguous()


def _sconv_bwd_impl(gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0:
        return torch.zeros_like(x), torch.zeros_like(w3)
    if _use_triton(x):
        gyc = gy.contiguous()
        xc = x.contiguous()
        wf = w3.squeeze(1).float().contiguous()
        s1 = same1.reshape(-1).contiguous()
        s2 = same2.reshape(-1).contiguous()
        s3 = same3.reshape(-1).contiguous()
        dx = torch.empty_like(xc)
        BM, BC = 64, 64
        n_tiles = triton.cdiv(N, BM)
        ns = min(N_SLOTS_STATIC, max(1, n_tiles))
        dw_slots = torch.zeros((ns, 4, C), dtype=torch.float32, device=x.device)
        grid = (n_tiles, triton.cdiv(C, BC))
        _static_sconv_bwd_kernel[grid](
            gyc, xc, wf, s1, s2, s3, dx, dw_slots,
            xc.stride(0), C, N, scale, ns,
            BLOCK_N=BM, BLOCK_C=BC, num_warps=8, num_stages=1,
        )
        dw = dw_slots.sum(dim=0).view_as(w3).to(w3.dtype).contiguous()
        return dx, dw
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float() * scale if scale != 1.0 else gy.float().clone()
    dx = g * (wf[0] + 1.0)
    dw = torch.zeros((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            gl = g[lag:] * same
            dx[:-lag].add_(gl * wf[lag])
            dw[lag] = (gl * xf[:-lag]).sum(dim=0)
    return dx.to(x.dtype).contiguous(), dw.view_as(w3).to(w3.dtype).contiguous()


@torch.library.custom_op("sr04::static_sconv", mutates_args=())
def static_sconv_fwd(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor
) -> torch.Tensor:
    return _sconv_fwd_impl(x, w3, same1, same2, same3, INV_SQRT5)


@static_sconv_fwd.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty_like(x)


@torch.library.custom_op("sr04::static_sconv_bwd", mutates_args=())
def static_sconv_bwd(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _sconv_bwd_impl(gy, x, w3, same1, same2, same3, INV_SQRT5)


@static_sconv_bwd.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty_like(x), torch.empty_like(w3)


def _static_setup(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _static_backward(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = static_sconv_bwd(gy.contiguous(), x, w3, same1, same2, same3)
    return dx, dw, None, None, None


static_sconv_fwd.register_autograd(_static_backward, setup_context=_static_setup)


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Drop-in replacement for Inkling 2 Mini `static_sconv` (`1/sqrt(5)` gain)."""
    return static_sconv_fwd(x.contiguous(), w3, same1, same2, same3)


@torch.library.custom_op("sr04::canon_sconv", mutates_args=())
def canon_sconv_fwd(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor
) -> torch.Tensor:
    return _sconv_fwd_impl(x, w3, same1, same2, same3, UNIT_SCALE)


@canon_sconv_fwd.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty_like(x)


@torch.library.custom_op("sr04::canon_sconv_bwd", mutates_args=())
def canon_sconv_bwd(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _sconv_bwd_impl(gy, x, w3, same1, same2, same3, UNIT_SCALE)


@canon_sconv_bwd.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty_like(x), torch.empty_like(w3)


def _canon_setup(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _canon_backward(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = canon_sconv_bwd(gy.contiguous(), x, w3, same1, same2, same3)
    return dx, dw, None, None, None


canon_sconv_fwd.register_autograd(_canon_backward, setup_context=_canon_setup)


def canon_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Unit-gain (`1.0`) causal depthwise-4 residual conv (`Q-Canon` / `Canon-D`, exact identity at `w3=0`)."""
    return canon_sconv_fwd(x.contiguous(), w3, same1, same2, same3)


# ==============================================================================
# Dynamic Short Convolution (`sr71::dyn_sconv` opaque custom op, zero [4,N,C] pad)
# ==============================================================================
def _taps(dyn_w, static_w3, N, C, KV):
    hd = C // KV
    st_w = static_w3.squeeze(1).float().T.view(1, KV, hd, 4)
    return (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)


@torch.library.custom_op("sr71::dyn_sconv", mutates_args=())
def dyn_sconv_fwd(
    x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> torch.Tensor:
    N, C = x.shape
    xf = x.float()
    w = _taps(dyn_w, static_w3, N, C, num_heads)
    y = xf * (w[0] + 1.0)
    if N > 1:
        y[1:].add_((xf[:-1] * same1) * w[1, 1:])
    if N > 2:
        y[2:].add_((xf[:-2] * same2) * w[2, 2:])
    if N > 3:
        y[3:].add_((xf[:-3] * same3) * w[3, 3:])
    y.mul_(INV_3)
    return y.to(x.dtype).contiguous()


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x)


@torch.library.custom_op("sr71::dyn_sconv_bwd", mutates_args=())
def dyn_sconv_bwd(
    gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    g = gy.float() * INV_3
    w = _taps(dyn_w, static_w3, N, C, num_heads)
    dx = g * (w[0] + 1.0)
    dw = torch.empty((4, N, C), dtype=torch.float32, device=x.device)
    torch.mul(g, xf, out=dw[0])
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag].add_((g[lag:] * w[lag, lag:]) * same)
            dw[lag, :lag].zero_()
            torch.mul(g[lag:], xf[:-lag] * same, out=dw[lag, lag:])
        else:
            dw[lag].zero_()
    d_dyn = dw.view(4, N, num_heads, C // num_heads).sum(-1).permute(1, 2, 0).reshape(dyn_w.shape)
    d_st = dw.sum(1).view(static_w3.shape).to(static_w3.dtype)
    return dx.to(x.dtype).contiguous(), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x), torch.empty_like(dyn_w), torch.empty_like(static_w3)


def _dyn_setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _dyn_backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_dyn_backward, setup_context=_dyn_setup)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    """Drop-in replacement for Inkling 2 Mini `dynamic_sconv`."""
    N, C = x.shape
    dt = torch.bfloat16 if x.is_cuda else x.dtype
    w_use = w_proj if w_proj.dtype == dt else w_proj.to(dt)
    dyn_w = F.linear(dyn_in.to(dt), w_use).float().view(N, num_heads, 1, 4)
    return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, num_heads)
