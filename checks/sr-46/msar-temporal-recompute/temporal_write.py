"""Packed H4 temporal write only. Segment IDs must identify contiguous documents uniquely."""
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


KS = (4, 8, 12)


def _inputs(raw, seg, taps):
    if raw.ndim != 2 or min(raw.shape) < 1 or not raw.is_floating_point():
        raise ValueError('raw must be a nonempty floating [N,D] tensor')
    n, d = raw.shape
    if seg.shape != (n,) or seg.dtype not in (torch.int32, torch.int64) or seg.device != raw.device:
        raise ValueError('expected integer segment IDs on the same device, one per row')
    if len(taps) != len(KS):
        raise ValueError('expected three independent tap banks')
    for k, w in zip(KS, taps):
        if w.shape not in ((k,d), (k,1,d)) or not w.is_floating_point() or w.device != raw.device:
            raise ValueError(f'expected floating [{k},1,{d}] or [{k},{d}] taps on raw.device')
    return raw.float(), seg, *(w.reshape(k,d).float() for k, w in zip(KS, taps))


def reference(raw, seg, *taps):
    """Eager H4 baseline: multiply each padded masked shift by a learnable tap."""
    x, ids, *weights = _inputs(raw, seg, taps)
    branches = [x]
    for w in weights:
        y = x * w[0]
        for lag in range(1, min(len(x), len(w))):
            same = (ids[lag:] == ids[:-lag]).float()[:, None]
            shifted = F.pad(x[:-lag] * same, (0, 0, lag, 0))
            y = y + shifted * w[lag]
        branches.append(y)
    return torch.stack(branches, dim=1)


class _Recompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, *weights):
        ctx.save_for_backward(x, ids, *weights)
        out = x.new_empty((len(x), 4, x.shape[1]))
        out[:, 0] = x
        for b, w in enumerate(weights, 1):
            out[:, b] = x * w[0]
        for lag in range(1, min(len(x), max(KS))):
            shifted = x[:-lag] * (ids[:-lag] == ids[lag:])[:, None]
            for b, w in enumerate(weights, 1):
                if lag < len(w):
                    out[lag:, b].add_(shifted * w[lag])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, ids, *weights = ctx.saved_tensors
        dx = grad[:, 0].clone() if ctx.needs_input_grad[0] else None
        dw = [torch.zeros_like(w) if need else None
              for w, need in zip(weights, ctx.needs_input_grad[2:])]
        for lag in range(min(len(x), max(KS))):
            # Source row i contributes to destination row i+lag only in the same doc.
            end = len(x) - lag
            same = (ids[:end] == ids[lag:])[:, None] if lag else None
            src = x[:end] if not lag else x[:end] * same
            for b, (w, bank_grad) in enumerate(zip(weights, dw), 1):
                if lag >= len(w):
                    continue
                g = grad[lag:, b]
                if bank_grad is not None:
                    bank_grad[lag] = (g * src).sum(dim=0)
                if dx is not None:
                    contrib = g * w[lag]
                    dx[:end].add_(contrib if not lag else contrib * same)
        return dx, None, *dw


def recompute(raw, seg, *taps):
    """Return fp32 [N,4,D] in raw/K4/K8/K12 order. First-order autograd only."""
    return _Recompute.apply(*_inputs(raw, seg, taps))
