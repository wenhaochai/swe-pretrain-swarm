"""Opaque dynamic short conv for the Inkling 2 Mini full-attention K/V path (SM90 Inductor-safe custom op).

Both real and `@register_fake` kernels return strictly contiguous `torch.empty(shape, ...)` tensors (never `empty_like`),
and custom op registration is idempotent across repeated module loads (`spec_from_file_location` preflight checks).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _taps(dyn_w: torch.Tensor, static_w3: torch.Tensor, N: int, C: int, KV: int) -> torch.Tensor:
    """[4, N, C] per-token tap weights, matching `/opt/start/arch/inkling_2_mini` arithmetic."""
    hd = C // KV
    st_w = static_w3.squeeze(1).float().T.view(1, KV, hd, 4)
    return (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)


def _register_ops() -> None:
    if hasattr(torch.ops, "sr22_dynsconv") and hasattr(torch.ops.sr22_dynsconv, "fwd"):
        return

    @torch.library.custom_op("sr22_dynsconv::fwd", mutates_args=())
    def fwd(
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
            return torch.empty((N, C), dtype=x.dtype, device=x.device)
        xf = x.float()
        w = _taps(dyn_w, static_w3, N, C, num_heads)
        y = xf * w[0]
        if N > 1:
            y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
        if N > 2:
            y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
        if N > 3:
            y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
        return ((y + xf) * (1.0 / 3.0)).to(x.dtype).contiguous()

    @fwd.register_fake
    def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
        return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)

    @torch.library.custom_op("sr22_dynsconv::bwd", mutates_args=())
    def bwd(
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
            return (
                torch.zeros((N, C), dtype=x.dtype, device=x.device),
                torch.zeros(dyn_w.shape, dtype=dyn_w.dtype, device=dyn_w.device),
                torch.zeros(static_w3.shape, dtype=static_w3.dtype, device=static_w3.device),
            )
        xf = x.float()
        g = gy.float() * (1.0 / 3.0)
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
        return dx.to(x.dtype).contiguous(), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()

    @bwd.register_fake
    def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
        return (
            torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device),
            torch.empty(dyn_w.shape, dtype=dyn_w.dtype, device=dyn_w.device),
            torch.empty(static_w3.shape, dtype=static_w3.dtype, device=static_w3.device),
        )

    def _setup(ctx, inputs, output):
        x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
        ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
        ctx.num_heads = num_heads

    def _backward(ctx, gy):
        x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
        dx, d_dyn, d_st = torch.ops.sr22_dynsconv.bwd(
            gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads
        )
        return dx, d_dyn, d_st, None, None, None, None

    fwd.register_autograd(_backward, setup_context=_setup)


_register_ops()


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    """Drop-in for `dynamic_sconv`: `(dyn_conv(x, dyn_in) + x) / 3`, isolated per document."""
    N, C = x.shape
    dt = dyn_in.dtype if dyn_in.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    return torch.ops.sr22_dynsconv.fwd(
        x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, int(num_heads)
    )


def patch(M):
    M.dynamic_sconv = dynamic_sconv
    return M
