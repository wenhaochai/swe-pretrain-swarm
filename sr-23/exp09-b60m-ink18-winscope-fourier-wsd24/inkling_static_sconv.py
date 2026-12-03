"""Fused 1-pass Triton static depthwise short conv for Inkling 2 Mini (Group D, sr-54 / sr-72@002fd10b).

Replaces the 3x `F.pad` + 4x `[N, C]` FP32 Inductor kernels in `static_sconv` (`(conv(x) + x) / sqrt(5)`,
`/opt/start/arch/inkling_2_mini/model.py` line 146) with one 2D `[BLOCK_T, BLOCK_C]` Triton halo-tile forward
kernel and one backward kernel (`dx` + staged `dw`), using contiguous `torch.empty(t.shape, ...)` in every
`@register_fake` (`KERNELS.md §3` Guard #4: safe on non-contiguous slices from packed projections).
"""
import math
import os
import torch
import torch.nn.functional as F

_RSQRT5 = 1.0 / math.sqrt(5.0)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _static_sconv_fwd_kernel(
        X_ptr,
        W_ptr,
        S1_ptr,
        S2_ptr,
        S3_ptr,
        Y_ptr,
        N,
        C,
        ADD_RES: tl.constexpr,
        SCALE_RSQRT5: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        t0 = pid_t * BLOCK_T
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C

        w0 = tl.load(W_ptr + 0 * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + offs_c, mask=mc, other=0.0).to(tl.float32)

        offs_t = t0 + tl.arange(0, BLOCK_T)
        mt = offs_t < N
        m1 = mt & (offs_t >= 1)
        m2 = mt & (offs_t >= 2)
        m3 = mt & (offs_t >= 3)

        s1 = tl.load(S1_ptr + tl.maximum(offs_t - 1, 0), mask=m1, other=0.0).to(tl.float32)
        s2 = tl.load(S2_ptr + tl.maximum(offs_t - 2, 0), mask=m2, other=0.0).to(tl.float32)
        s3 = tl.load(S3_ptr + tl.maximum(offs_t - 3, 0), mask=m3, other=0.0).to(tl.float32)

        c64 = offs_c[None, :].to(tl.int64)
        x0 = tl.load(X_ptr + offs_t[:, None].to(tl.int64) * C + c64, mask=mt[:, None] & mc[None, :], other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + tl.maximum(offs_t - 1, 0)[:, None].to(tl.int64) * C + c64, mask=m1[:, None] & mc[None, :], other=0.0).to(tl.float32) * s1[:, None]
        x2 = tl.load(X_ptr + tl.maximum(offs_t - 2, 0)[:, None].to(tl.int64) * C + c64, mask=m2[:, None] & mc[None, :], other=0.0).to(tl.float32) * s2[:, None]
        x3 = tl.load(X_ptr + tl.maximum(offs_t - 3, 0)[:, None].to(tl.int64) * C + c64, mask=m3[:, None] & mc[None, :], other=0.0).to(tl.float32) * s3[:, None]

        y = x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
        if ADD_RES:
            y = y + x0
        if SCALE_RSQRT5:
            y = y * 0.4472135954999579
        idx_out = offs_t[:, None].to(tl.int64) * C + offs_c[None, :]
        tl.store(Y_ptr + idx_out, y.to(Y_ptr.dtype.element_ty), mask=mt[:, None] & mc[None, :])

    @triton.jit
    def _static_sconv_bwd_kernel(
        GY_ptr,
        X_ptr,
        W_ptr,
        S1_ptr,
        S2_ptr,
        S3_ptr,
        DX_ptr,
        DW_PART_ptr,
        N,
        C,
        ADD_RES: tl.constexpr,
        SCALE_RSQRT5: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        n_tiles_t = tl.num_programs(0)
        t0 = pid_t * BLOCK_T
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C

        w0 = tl.load(W_ptr + 0 * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + offs_c, mask=mc, other=0.0).to(tl.float32)

        offs_t = t0 + tl.arange(0, BLOCK_T)
        mt = offs_t < N
        c64 = offs_c[None, :].to(tl.int64)
        sc = 0.4472135954999579 if SCALE_RSQRT5 else 1.0

        mf1 = mt & ((offs_t + 1) < N)
        mf2 = mt & ((offs_t + 2) < N)
        mf3 = mt & ((offs_t + 3) < N)

        s1_dx = tl.load(S1_ptr + offs_t, mask=mf1, other=0.0).to(tl.float32)
        s2_dx = tl.load(S2_ptr + offs_t, mask=mf2, other=0.0).to(tl.float32)
        s3_dx = tl.load(S3_ptr + offs_t, mask=mf3, other=0.0).to(tl.float32)

        g0 = tl.load(GY_ptr + offs_t[:, None].to(tl.int64) * C + c64, mask=mt[:, None] & mc[None, :], other=0.0).to(tl.float32) * sc
        g1 = tl.load(GY_ptr + tl.minimum(offs_t + 1, N - 1)[:, None].to(tl.int64) * C + c64, mask=mf1[:, None] & mc[None, :], other=0.0).to(tl.float32) * (sc * s1_dx[:, None])
        g2 = tl.load(GY_ptr + tl.minimum(offs_t + 2, N - 1)[:, None].to(tl.int64) * C + c64, mask=mf2[:, None] & mc[None, :], other=0.0).to(tl.float32) * (sc * s2_dx[:, None])
        g3 = tl.load(GY_ptr + tl.minimum(offs_t + 3, N - 1)[:, None].to(tl.int64) * C + c64, mask=mf3[:, None] & mc[None, :], other=0.0).to(tl.float32) * (sc * s3_dx[:, None])

        w0_eff = (w0 + 1.0) if ADD_RES else w0
        dx = g0 * w0_eff[None, :] + g1 * w1[None, :] + g2 * w2[None, :] + g3 * w3[None, :]
        idx_dx = offs_t[:, None].to(tl.int64) * C + c64
        tl.store(DX_ptr + idx_dx, dx.to(DX_ptr.dtype.element_ty), mask=mt[:, None] & mc[None, :])

        mb1 = mt & (offs_t >= 1)
        mb2 = mt & (offs_t >= 2)
        mb3 = mt & (offs_t >= 3)

        s1_dw = tl.load(S1_ptr + tl.maximum(offs_t - 1, 0), mask=mb1, other=0.0).to(tl.float32)
        s2_dw = tl.load(S2_ptr + tl.maximum(offs_t - 2, 0), mask=mb2, other=0.0).to(tl.float32)
        s3_dw = tl.load(S3_ptr + tl.maximum(offs_t - 3, 0), mask=mb3, other=0.0).to(tl.float32)

        x0 = tl.load(X_ptr + offs_t[:, None].to(tl.int64) * C + c64, mask=mt[:, None] & mc[None, :], other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + tl.maximum(offs_t - 1, 0)[:, None].to(tl.int64) * C + c64, mask=mb1[:, None] & mc[None, :], other=0.0).to(tl.float32) * s1_dw[:, None]
        x2 = tl.load(X_ptr + tl.maximum(offs_t - 2, 0)[:, None].to(tl.int64) * C + c64, mask=mb2[:, None] & mc[None, :], other=0.0).to(tl.float32) * s2_dw[:, None]
        x3 = tl.load(X_ptr + tl.maximum(offs_t - 3, 0)[:, None].to(tl.int64) * C + c64, mask=mb3[:, None] & mc[None, :], other=0.0).to(tl.float32) * s3_dw[:, None]

        g0m = tl.where(mt[:, None], g0, 0.0)
        dw0 = tl.sum(g0m * x0, axis=0)
        dw1 = tl.sum(g0m * x1, axis=0)
        dw2 = tl.sum(g0m * x2, axis=0)
        dw3 = tl.sum(g0m * x3, axis=0)

        base = pid_t.to(tl.int64) * (4 * C)
        tl.store(DW_PART_ptr + base + 0 * C + offs_c, dw0, mask=mc)
        tl.store(DW_PART_ptr + base + 1 * C + offs_c, dw1, mask=mc)
        tl.store(DW_PART_ptr + base + 2 * C + offs_c, dw2, mask=mc)
        tl.store(DW_PART_ptr + base + 3 * C + offs_c, dw3, mask=mc)
        _ = n_tiles_t


_BLOCK_T_FWD = 128
_BLOCK_C_FWD = 64
_BLOCK_T_BWD = 256
_BLOCK_C_BWD = 64


def _ref_fwd(x2, w2, s1, s2, s3, add_res: bool, scale_rsqrt5: bool) -> torch.Tensor:
    N, _ = x2.shape
    xf = x2.float()
    wf = w2.float()
    y = xf * wf[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * s1.float().unsqueeze(-1), (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * s2.float().unsqueeze(-1), (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * s3.float().unsqueeze(-1), (0, 0, 3, 0)) * wf[3]
    if add_res:
        y = y + xf
    if scale_rsqrt5:
        y = y * _RSQRT5
    return y.to(x2.dtype).contiguous()


def _ref_bwd(gy2, x2, w2, s1, s2, s3, add_res: bool, scale_rsqrt5: bool):
    N, C = x2.shape
    xf = x2.float()
    wf = w2.float()
    g = gy2.float() * (_RSQRT5 if scale_rsqrt5 else 1.0)
    dx = g * ((wf[0] + 1.0) if add_res else wf[0])
    dw = torch.empty((4, C), dtype=torch.float32, device=x2.device)
    dw[0] = (g * xf).sum(0)
    for lag, s in ((1, s1), (2, s2), (3, s3)):
        if N > lag:
            sf = s.float().unsqueeze(-1)
            dx[:-lag] = dx[:-lag] + (g[lag:] * wf[lag]) * sf
            dw[lag] = (g[lag:] * (xf[:-lag] * sf)).sum(0)
        else:
            dw[lag].zero_()
    return dx.to(x2.dtype).contiguous(), dw


def _prep_2d(t: torch.Tensor):
    orig = t.shape
    if t.ndim == 2:
        return t.contiguous(), orig
    return t.reshape(-1, orig[-1]).contiguous(), orig


def _prep_1d(s: torch.Tensor) -> torch.Tensor:
    return s.reshape(-1).contiguous()


def _run_fwd(x, weight, same1, same2, same3, add_res: bool, scale_rsqrt5: bool) -> torch.Tensor:
    x2, orig = _prep_2d(x)
    N, C = x2.shape
    if N == 0 or C == 0:
        return torch.empty(orig, dtype=x.dtype, device=x.device)
    w2 = weight.reshape(4, C).contiguous()
    s1, s2, s3 = _prep_1d(same1), _prep_1d(same2), _prep_1d(same3)
    use_triton = _HAS_TRITON and (N > 3) and (x2.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1")
    if not use_triton:
        return _ref_fwd(x2, w2, s1, s2, s3, add_res, scale_rsqrt5).view(orig)
    y2 = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    grid = (triton.cdiv(N, _BLOCK_T_FWD), triton.cdiv(C, _BLOCK_C_FWD))
    _static_sconv_fwd_kernel[grid](
        x2, w2, s1, s2, s3, y2, N, C,
        ADD_RES=add_res, SCALE_RSQRT5=scale_rsqrt5,
        BLOCK_T=_BLOCK_T_FWD, BLOCK_C=_BLOCK_C_FWD,
        num_warps=4, num_stages=2,
    )
    return y2.view(orig)


def _run_bwd(gy, x, weight, same1, same2, same3, add_res: bool, scale_rsqrt5: bool):
    gy2, _ = _prep_2d(gy)
    x2, orig = _prep_2d(x)
    N, C = x2.shape
    if N == 0 or C == 0:
        return (
            torch.zeros(orig, dtype=x.dtype, device=x.device),
            torch.zeros(weight.shape, dtype=weight.dtype, device=weight.device),
        )
    w2 = weight.reshape(4, C).contiguous()
    s1, s2, s3 = _prep_1d(same1), _prep_1d(same2), _prep_1d(same3)
    use_triton = _HAS_TRITON and (N > 3) and (x2.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1")
    if not use_triton:
        dx2, dw2 = _ref_bwd(gy2, x2, w2, s1, s2, s3, add_res, scale_rsqrt5)
        return dx2.view(orig), dw2.to(weight.dtype).reshape(weight.shape).contiguous()
    dx2 = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    n_tiles_t = triton.cdiv(N, _BLOCK_T_BWD)
    dw_part = torch.empty((n_tiles_t, 4, C), dtype=torch.float32, device=x2.device)
    grid = (n_tiles_t, triton.cdiv(C, _BLOCK_C_BWD))
    _static_sconv_bwd_kernel[grid](
        gy2, x2, w2, s1, s2, s3, dx2, dw_part, N, C,
        ADD_RES=add_res, SCALE_RSQRT5=scale_rsqrt5,
        BLOCK_T=_BLOCK_T_BWD, BLOCK_C=_BLOCK_C_BWD,
        num_warps=4, num_stages=2,
    )
    dw = dw_part.sum(dim=0).to(weight.dtype).reshape(weight.shape).contiguous()
    return dx2.view(orig), dw


@torch.library.custom_op("sr23_exp09::static_sconv", mutates_args=())
def static_sconv_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return _run_fwd(x, weight, same1, same2, same3, add_res=True, scale_rsqrt5=True)


@static_sconv_op.register_fake
def _static_fwd_fake(x, weight, same1, same2, same3):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr23_exp09::static_sconv_bwd", mutates_args=())
def static_sconv_bwd_op(
    gy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_bwd(gy, x, weight, same1, same2, same3, add_res=True, scale_rsqrt5=True)


@static_sconv_bwd_op.register_fake
def _static_bwd_fake(gy, x, weight, same1, same2, same3):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(weight.shape, dtype=weight.dtype, device=weight.device),
    )


def _static_setup(ctx, inputs, output):
    x, weight, same1, same2, same3 = inputs
    ctx.save_for_backward(x, weight, same1, same2, same3)


def _static_bwd(ctx, gy):
    x, weight, same1, same2, same3 = ctx.saved_tensors
    dx, dw = static_sconv_bwd_op(gy, x, weight, same1, same2, same3)
    return dx, dw, None, None, None


static_sconv_op.register_autograd(_static_bwd, setup_context=_static_setup)


def static_sconv(x, weight, same1, same2, same3):
    """Drop-in for `Inkling 2 Mini` `static_sconv`: `(conv(x) + x) / sqrt(5)`, `<eos>`-isolated."""
    return static_sconv_op(x, weight, same1, same2, same3)


def patch(M):
    """Swap `M.static_sconv` before `M.compile_blocks()`."""
    M.static_sconv = static_sconv
    return M
