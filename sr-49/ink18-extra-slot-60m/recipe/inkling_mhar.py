"""Optional multi-head BlockAttnRes for the Inkling recipe.

In the trainer AND inference entry point, before building/compiling the model:

    from functools import partial
    import model as M
    from inkling_mhar import mh_block_attn_res
    if depth_heads != 1:
        M._BLOCK_AR = partial(mh_block_attn_res, depth_heads=depth_heads)

Use depth_heads=4 for the Stage-7 multi-head variant. The head count must
be persisted with the run config; there are no new checkpoint parameters.
This hook covers the attention, MLP, and final reads (not cross-pass messages).
"""
import math
import os

import torch
import torch.nn.functional as F

try:
    from inkling_attnres import block_attn_res as _stock_ar
except ImportError:  # PyTorch-only installation
    _stock_ar = None


def _eager(blocks, partial, query, eps, heads):
    n, d = partial.shape
    width = d // heads
    # Keep this norm outside the head split: its backward couples all heads.
    p = F.rms_norm(partial.float(), (d,), eps=eps)
    states = [s.float().reshape(n, heads, width) for s in (*blocks, p)]
    outs = []
    for q in (query.float().reshape(-1, heads, width) * width**-0.5).unbind():
        logits = torch.stack([(s * q).sum(-1) for s in states])  # [K,N,G]
        probs = logits.softmax(0)
        out = probs[0, ..., None] * states[0]
        for k in range(1, len(states)):
            out = out + probs[k, ..., None] * states[k]
        outs.append(out.reshape(n, d))
    return outs[0] if query.ndim == 1 else tuple(outs)


def mh_block_attn_res(normed_blocks, partial, query, eps: float, depth_heads: int = 1,
                      *, use_fused: bool = True):
    """Read [N,D] states with [D] or [Q,1,D] queries; return FP32 tensor or tuple.

    On CUDA, reuse the stock kernel for Q=1 (vector) or Q=3. For G>1 this
    makes G full-width calls; use_fused=False selects the head-local eager
    contractions instead. Benchmark both on the target shape before training.
    """
    if partial.ndim != 2:
        raise ValueError('partial must have shape [N,D]')
    n, d = partial.shape
    if not isinstance(depth_heads, int) or depth_heads <= 0 or not d or d % depth_heads:
        raise ValueError('depth_heads must be a positive divisor of D')
    if query.shape != (d,) and not (query.ndim == 3 and query.shape[0] > 0 and query.shape[1:] == (1, d)):
        raise ValueError('query must have shape [D] or [Q,1,D]')
    if query.device != partial.device or any(b.shape != partial.shape or b.device != partial.device
                                              for b in normed_blocks):
        raise ValueError('all tensors must share a device and all states must have shape [N,D]')

    stock_shape = query.ndim == 1 or query.shape[0] == 3
    if use_fused and _stock_ar is not None and stock_shape and n:
        if depth_heads == 1:
            return _stock_ar(normed_blocks, partial, query, eps)
        if ((partial.is_cuda or os.environ.get('TRITON_INTERPRET') == '1')
                and len({b.dtype for b in normed_blocks}) <= 1):
            # For head h, pad its query with zeros. The stock scale 1/sqrt(D)
            # times sqrt(G) gives 1/sqrt(D/G); slicing the weighted sum yields
            # precisely head h. Keep the ORIGINAL partial in every call, so
            # stock backward differentiates the same full-D RMS in every head.
            width = d // depth_heads
            # Sum the cross-head partial gradients in FP32 before casting back.
            partial_f = partial.float()
            pieces = []
            for lo in range(0, d, width):
                hi = lo + width
                q = F.pad(query[..., lo:hi].float() * math.sqrt(depth_heads), (lo, d - hi))
                out = _stock_ar(normed_blocks, partial_f, q, eps)
                values = (out,) if query.ndim == 1 else out
                pieces.append(tuple(v[:, lo:hi] for v in values))
            merged = tuple(torch.cat(parts, dim=-1) for parts in zip(*pieces))
            return merged[0] if query.ndim == 1 else merged
    return _eager(normed_blocks, partial, query, eps, depth_heads)
