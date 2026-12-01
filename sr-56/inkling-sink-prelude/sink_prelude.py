"""Backward prelude for sr-72's contiguous [N,H,D] attention tensors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _prelude(DO, OUT, SINK, LSE, DELTA, DSINK, rows, HD: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    d = tl.arange(0, BD)
    off = r[:, None].to(tl.int64) * HD + d[None, :]
    mask = (r[:, None] < rows) & (d[None, :] < HD)
    g = tl.load(DO + off, mask, other=0.).to(tl.float32)
    o = tl.load(OUT + off, mask, other=0.).to(tl.float32)
    delta = tl.sum(g * o, axis=1)
    s = tl.load(SINK + r, r < rows, other=0.)
    l = tl.load(LSE + r, r < rows, other=0.)
    tl.store(DELTA + r, delta, r < rows)
    tl.store(DSINK + r, -tl.exp(s-l)*delta, r < rows)


def prelude(do, out, sinks_f, lse):
    n,h,d = do.shape
    assert 0 < d <= 256 and do.shape == out.shape and sinks_f.shape == lse.shape == (n,h)
    assert all(x.is_contiguous() for x in (do,out,sinks_f,lse))
    assert sinks_f.dtype == lse.dtype == torch.float32
    delta = torch.empty_like(lse); dsinks = torch.empty_like(lse)
    if n*h:
        _prelude[(triton.cdiv(n*h,16),)](do,out,sinks_f,lse,delta,dsinks,n*h,d,16,triton.next_power_of_2(d),num_warps=4)
    return delta, dsinks
