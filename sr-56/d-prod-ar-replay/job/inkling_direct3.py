"""Fused VJP for three-query AttnRes + RMSNorm, small depth, D<=1024.

All query branches meet in one CTA before storing each state gradient.
No [3, n_states, N, D] contribution scratch or atomics. The [3,G,D]
parameter partials are FP32; G=ceil(N/(BLOCK_M * GROUP)).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _state(P, S, off, mask, rp, k: tl.constexpr):
    if k == len(S):
        return tl.load(P + off, mask, other=0.).to(tl.float32) * rp[:, None]
    else:
        return tl.load(S[k] + off, mask, other=0.).to(tl.float32)


@triton.jit
def _row_vjp(P, S, Q, W, DY, RP, PROB, RM, DP, DS, N, D: tl.constexpr,
             row0, BM: tl.constexpr, BD: tl.constexpr):
    r = row0 + tl.arange(0, BM)
    c = tl.arange(0, BD)
    off = r[:, None].to(tl.int64) * D + c[None, :]
    valid = (r[:, None] < N) & (c[None, :] < D)
    rp = tl.load(RP + r, r < N, other=0.)
    dm = ()
    mean = ()
    qs = ()
    dw = ()
    K: tl.constexpr = len(S) + 1
    # Each endpoint has its own weighted RMS normalizer. Recompute mixed
    # states rather than reading/saving the three full fp32 matrices.
    for q in tl.static_range(3):
        po = (q * N + r) * K
        mix = tl.load(PROB + po + K - 1, r < N, other=0.)[:, None] * _state(P,S,off,valid,rp,K-1)
        for k in tl.static_range(K-1):
            x = _state(P, S, off, valid, rp, k)
            a = tl.load(PROB + po + k, r < N, other=0.)
            mix += a[:, None] * x
        rm = tl.load(RM + q * N + r, r < N, other=0.)
        unit = mix * rm[:, None]
        dy = tl.load(DY[q] + off, valid, other=0.).to(tl.float32)
        w = tl.load(W + q * D + c, c < D, other=0.).to(tl.float32)
        du = dy * w[None, :]
        g = (du - unit * (tl.sum(du * unit, 1) / D)[:, None]) * rm[:, None]
        dm += (g,)
        mean += (tl.sum(g * mix, 1),)
        qs += (tl.load(Q + q * D + c, c < D, other=0.).to(tl.float32) * (D ** -0.5),)
        dw += (tl.sum(dy * unit, 0),)
    dq0 = tl.full((BD,), 0., tl.float32)
    dq1 = tl.full((BD,), 0., tl.float32)
    dq2 = tl.full((BD,), 0., tl.float32)
    for k in tl.static_range(K):
        x = _state(P, S, off, valid, rp, k)
        gx = tl.full((BM, BD), 0., tl.float32)
        for q in tl.static_range(3):
            a = tl.load(PROB + (q * N + r) * K + k, r < N, other=0.)
            dl = a * (tl.sum(dm[q] * x, 1) - mean[q])
            gx += a[:, None] * dm[q] + dl[:, None] * qs[q][None, :]
            part = tl.sum(dl[:, None] * x, 0) * (D ** -0.5)
            if q == 0:
                dq0 += part
            elif q == 1:
                dq1 += part
            else:
                dq2 += part
        if k == K - 1:
            gx = rp[:, None] * (gx - x * (tl.sum(gx * x, 1) / D)[:, None])
            tl.store(DP + off, gx, valid)
        else:
            tl.store(DS[k] + off, gx, valid)
    return (dq0, dq1, dq2, dw[0], dw[1], dw[2])


@triton.jit
def _direct(P, S, Q, W, DY, RP, PROB, RM, DP, DS, DQ, DW, N, D: tl.constexpr,
            BM: tl.constexpr, BD: tl.constexpr, GROUP: tl.constexpr):
    c = tl.arange(0, BD)
    first = tl.program_id(0) * GROUP * BM
    # Rolled loop: keep small row tiles for register occupancy, but perform
    # fewer full-width partial reductions per parameter.
    a0 = tl.full((BD,), 0., tl.float32); a1 = tl.full((BD,), 0., tl.float32)
    a2 = tl.full((BD,), 0., tl.float32); b0 = tl.full((BD,), 0., tl.float32)
    b1 = tl.full((BD,), 0., tl.float32); b2 = tl.full((BD,), 0., tl.float32)
    for i in range(GROUP):
        aa, ab, ac, ba, bb, bc = _row_vjp(P,S,Q,W,DY,RP,PROB,RM,DP,DS,N,D,first+i*BM,BM,BD)
        a0 += aa; a1 += ab; a2 += ac; b0 += ba; b1 += bb; b2 += bc
    off = tl.program_id(0) * D + c
    for q in tl.static_range(3):
        qo = off + q * tl.num_programs(0) * D
        tl.store(DQ + qo, (a0,a1,a2)[q], c < D)
        tl.store(DW + qo, (b0,b1,b2)[q], c < D)



def backward(ctx, *dys):
    p, q, w, rp, prob, rm, *states = ctx.saved_tensors
    assert ctx.fuse_ln and ctx.nq == 3 and len(states) <= 4
    n, d = p.shape
    block_m, group = 2, 16
    g = triton.cdiv(n, block_m * group)
    dp = torch.empty_like(p)
    ds = tuple(torch.empty_like(x) for x in states)
    dq = torch.empty((3, g, d), dtype=torch.float32, device=p.device)
    dw = torch.empty_like(dq)
    _direct[(g,)](p, tuple(states), q, w, tuple(y.contiguous() for y in dys), rp,
                  prob, rm, dp, ds, dq, dw, n, d, block_m, triton.next_power_of_2(d), group, num_warps=8)
    return (dp, dq.sum(1).to(q.dtype), dw.sum(1).to(w.dtype), None, None, *ds)


def install(ar):
    cls = ar._BlockAttnResNQFn
    original = cls.backward

    def dispatch(ctx, *dys):
        if ctx.nq == 3 and ctx.nb <= 4 and ctx.fuse_ln and ctx.saved_tensors[0].shape[1] <= 1024:
            return backward(ctx, *dys)
        return original(ctx, *dys)
    cls.backward = staticmethod(dispatch)
    return lambda: setattr(cls, 'backward', staticmethod(original))
