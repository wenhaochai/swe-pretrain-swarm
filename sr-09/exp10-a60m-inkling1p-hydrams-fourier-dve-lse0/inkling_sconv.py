"""Opaque dynamic short conv for the Inkling 2 Mini full-attention K/V path (group D, sr-71).

The owner's `dynamic_sconv` runs inside the compiled `_full_attn_pre`. On H100 Inductor fused the V-RMSNorm backward into
the static-tap gradient reduction over N and emitted one kernel that takes 31 ms per call (4 calls per step, 7.8% of a
D=512 trunk step at N=65,536, independent of D). Here the conv forward and backward are two `torch.library` custom ops,
so Inductor cannot fuse across them. The forward is the owner's arithmetic in the owner's order; the backward is analytic.

    import model as M, inkling_sconv
    inkling_sconv.patch(M)      # before M.compile_blocks(); replaces M.dynamic_sconv (same arguments and outputs)
"""
import torch
import torch.nn.functional as F


def _taps(dyn_w, static_w3, N, C, KV):
    """[4, N, C] per-token tap weights, exactly as the owner builds them."""
    hd = C // KV
    st_w = static_w3.squeeze(1).float().T.view(1, KV, hd, 4)
    return (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)


@torch.library.custom_op("sr71::dyn_sconv", mutates_args=())
def dyn_sconv_fwd(x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor, same1: torch.Tensor,
                  same2: torch.Tensor, same3: torch.Tensor, num_heads: int) -> torch.Tensor:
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
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x)


@torch.library.custom_op("sr71::dyn_sconv_bwd", mutates_args=())
def dyn_sconv_bwd(gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor, same1: torch.Tensor,
                  same2: torch.Tensor, same3: torch.Tensor,
                  num_heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    g = gy.float() * (1.0 / 3.0)
    w = _taps(dyn_w, static_w3, N, C, num_heads)
    dx = g + g * w[0]
    dw = torch.empty(4, N, C, dtype=torch.float32, device=x.device)   # d(loss)/d(tap weight) per token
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
    return dx.to(x.dtype), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()   # fake impl promises contiguous


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x), torch.empty_like(dyn_w), torch.empty_like(static_w3)


def _setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_backward, setup_context=_setup)


def dynamic_sconv_preproj(x, dyn_w_flat, static_w3, same1, same2, same3, num_heads):
    """Same arithmetic as `dynamic_sconv` when `dyn_w_flat = F.linear(dyn_in, w_proj)` was packed upstream."""
    N = x.shape[0]
    dyn_w = dyn_w_flat.float().view(N, num_heads, 1, 4)
    return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, num_heads)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    """Drop-in for the owner's `dynamic_sconv`: `(dyn_conv(x, dyn_in) + x) / sqrt(9)`, isolated per document."""
    dt = dyn_in.dtype
    dyn_w_flat = F.linear(dyn_in, w_proj.to(dt))
    return dynamic_sconv_preproj(x, dyn_w_flat, static_w3, same1, same2, same3, num_heads)


def patch(M):
    """Swap the owner's `dynamic_sconv` (looked up as a module global when `_full_attn_pre` is traced)."""
    M.dynamic_sconv = dynamic_sconv
    return M
