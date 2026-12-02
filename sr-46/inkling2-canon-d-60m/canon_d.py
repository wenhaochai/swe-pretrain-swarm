"""H3a: two independent unscaled residual short convolutions, then capped SwiGLU.

CUDA adapts sr-54's static_sconv (H100 variant aa8d0a0f0): masked gathers and partial dW reduction.
Unlike the stock op we neither shrink nor round corrected projections before SwiGLU.
Only raw projections (normally BF16), weights and O(N) masks are saved for backward.
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


def _cpu_canon(x, w, masks):
    x, w = x.float(), w[:, 0].float()
    y = x * w[0]
    for k, same in enumerate(masks, 1):
        if x.shape[0] > k:
            y = y + F.pad(x[:-k] * same, (0, 0, k, 0)) * w[k]
    return x + y


if triton is not None:
    @triton.jit
    def _shift_mask(M, r, N, K: tl.constexpr):
        return tl.load(M + r - K, (r >= K) & (r < N), other=0.) != 0.

    @triton.jit
    def _correct(X, W, r, c, m1, m2, m3, N, C: tl.constexpr):
        off = r[:, None].to(tl.int64) * C + c[None, :]
        vc = c < C
        x = tl.load(X + off, (r < N)[:, None] & vc[None, :], 0.).to(tl.float32)
        y = x * tl.load(W + c, vc, 0.)[None, :]
        for k in tl.static_range(1, 4):
            mask = m1 if k == 1 else (m2 if k == 2 else m3)
            xk = tl.load(X + off - k*C, mask[:, None] & vc[None, :], 0.).to(tl.float32)
            y += xk * tl.load(W + k*C + c, vc, 0.)[None, :]
        return x + y, x

    @triton.jit
    def _pair(G, U, W, V, M1, M2, M3, r, c, N, C: tl.constexpr, GC: tl.constexpr, UC: tl.constexpr):
        m1 = _shift_mask(M1, r, N, 1)
        m2 = _shift_mask(M2, r, N, 2)
        m3 = _shift_mask(M3, r, N, 3)
        g, x = _correct(G, W, r, c, m1, m2, m3, N, C)
        u, y = _correct(U, V, r, c, m1, m2, m3, N, C)
        return libdevice.tanh(g / GC), tl.sigmoid(g), libdevice.tanh(u / UC), x, y

    @triton.jit
    def _fwd(G, U, W, V, M1, M2, M3, A, N, C: tl.constexpr, GC: tl.constexpr, UC: tl.constexpr,
             R: tl.constexpr, B: tl.constexpr):
        r = tl.program_id(0)*R + tl.arange(0, R)
        c = tl.program_id(1)*B + tl.arange(0, B)
        tg, s, tu, _, _ = _pair(G, U, W, V, M1, M2, M3, r, c, N, C, GC, UC)
        tl.store(A + r[:, None].to(tl.int64)*C + c[None, :], ((tg*GC)*s)*(tu*UC),
                 (r < N)[:, None] & (c < C)[None, :])

    @triton.jit
    def _bwd(G, U, W, V, M1, M2, M3, DA, DG, DU, PART, N, C: tl.constexpr,
             GC: tl.constexpr, UC: tl.constexpr, R: tl.constexpr, B: tl.constexpr, T: tl.constexpr):
        # Each tile owns R-3 source rows. Its three right halo rows provide all future
        # local adjoints needed for dX without atomics or materializing two FP32 dY arrays.
        c = tl.program_id(1)*B + tl.arange(0, B)
        i = tl.arange(0, R)
        vc = c < C
        dw = (tl.full((B,), 0, tl.float32),) * 8
        for tile in tl.range(0, T, loop_unroll_factor=1):
            r = (tl.program_id(0)*T + tile)*(R-3) + i
            off = r[:, None].to(tl.int64)*C + c[None, :]
            valid = (r < N)[:, None] & vc[None, :]
            own = (i < R-3) & (r < N)
            tg, s, tu, x, y = _pair(G, U, W, V, M1, M2, M3, r, c, N, C, GC, UC)
            da = tl.load(DA + off, valid, 0.).to(tl.float32)
            dg = (da*(tu*UC)) * (s*(1.-tg*tg) + (tg*GC)*(s*(1.-s)))
            du = (da*((tg*GC)*s)) * (1.-tu*tu)
            dx, dy = dg, du
            next_dw = ()
            for k in tl.static_range(4):
                if k == 0:
                    gk, uk = dg, du
                else:
                    # Mask indexed by source (not destination) row.
                    m = M1 if k == 1 else (M2 if k == 2 else M3)
                    ok = tl.load(m + r, own & (r+k < N), 0.) != 0.
                    idx = tl.broadcast_to(tl.minimum(i+k, R-1)[:, None], (R, B))
                    gk = tl.where(ok[:, None], tl.gather(dg, idx, 0), 0.)
                    uk = tl.where(ok[:, None], tl.gather(du, idx, 0), 0.)
                dx += gk * tl.load(W + k*C + c, vc, 0.)[None, :]
                dy += uk * tl.load(V + k*C + c, vc, 0.)[None, :]
                next_dw += (dw[2*k] + tl.sum(tl.where(own[:, None], gk*x, 0.), 0),
                            dw[2*k+1] + tl.sum(tl.where(own[:, None], uk*y, 0.), 0))
            dw = next_dw
            tl.store(DG + off, dx, own[:, None] & vc[None, :])
            tl.store(DU + off, dy, own[:, None] & vc[None, :])
        for j in tl.static_range(8):
            tl.store(PART + (tl.program_id(0)*8+j)*C + c, dw[j], vc)


# Tiling 29 unique rows/program iteration; partials take 8*ceil(N/232)*I floats.
_R, _B, _T = 32, 32, 8


def _mask_ptrs(x, masks):
    # Tiny documents can have empty mask tensors (null storage); no active loads.
    return tuple(m if m.numel() else x for m in masks)


@torch.library.custom_op('inkling::canon_d', mutates_args=())
def _op(g: torch.Tensor, u: torch.Tensor, w: torch.Tensor, v: torch.Tensor, m1: torch.Tensor,
        m2: torch.Tensor, m3: torch.Tensor, gc: float, uc: float) -> torch.Tensor:
    n, c = g.shape
    a = torch.empty_like(g)
    if n:
        _fwd[(triton.cdiv(n, 16), triton.cdiv(c, 64))](g, u, w, v, *_mask_ptrs(g, (m1, m2, m3)),
            a, n, c, gc, uc, 16, 64, enable_fp_fusion=False)
    return a


@_op.register_fake
def _(g, u, w, v, m1, m2, m3, gc, uc):
    return torch.empty_like(g)


@torch.library.custom_op('inkling::canon_d_backward', mutates_args=())
def _grad(da: torch.Tensor, g: torch.Tensor, u: torch.Tensor, w: torch.Tensor, v: torch.Tensor,
          m1: torch.Tensor, m2: torch.Tensor, m3: torch.Tensor, gc: float, uc: float
          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, c = g.shape
    dx, dy = torch.empty_like(g), torch.empty_like(u)
    if not n:
        return dx, dy, torch.zeros_like(w), torch.zeros_like(v)
    groups = triton.cdiv(n, (_R-3)*_T)
    part = torch.empty((groups, 4, 2, c), device=g.device, dtype=torch.float32)
    _bwd[(groups, triton.cdiv(c, _B))](g, u, w, v, *_mask_ptrs(g, (m1, m2, m3)),
        da.contiguous(), dx, dy, part, n, c, gc, uc, _R, _B, _T, num_warps=8, num_stages=1, enable_fp_fusion=False)
    dw, dv = part.sum(0).unbind(1)
    return dx, dy, dw.reshape_as(w).contiguous(), dv.reshape_as(v).contiguous()


@_grad.register_fake
def _(da, g, u, w, v, m1, m2, m3, gc, uc):
    return tuple(torch.empty_like(t) for t in (g, u, w, v))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:7])
    ctx.caps = inputs[7:]


def _backward(ctx, da):
    return (*_grad(da, *ctx.saved_tensors, *ctx.caps), None, None, None, None, None)


_op.register_autograd(_backward, setup_context=_setup)


def canon_swiglu(g, u, w, v, m1, m2, m3, gc, uc):
    if g.is_cuda and triton is not None:
        return _op(g.contiguous(), u.contiguous(), w.contiguous(), v.contiguous(),
                   m1.contiguous(), m2.contiguous(), m3.contiguous(), gc, uc)
    masks = (m1, m2, m3)
    x, y = _cpu_canon(g, w, masks), _cpu_canon(u, v, masks)
    return ((torch.tanh(x/gc)*gc) * torch.sigmoid(x) * (torch.tanh(y/uc)*uc)).to(g.dtype)
