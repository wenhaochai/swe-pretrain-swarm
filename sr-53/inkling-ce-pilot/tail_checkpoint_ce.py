"""Retain each BF16 projection; checkpoint only the native FP32 CE tail."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class CastEdge(torch.autograd.Function):
    """One private widening edge per chunk (sr-55/inkling-mix-pilot@74ebe7f3)."""
    @staticmethod
    def forward(ctx, weight, value):
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad.float(), None


def tail_checkpoint_ce(h, weight, y, *, share_cast=False):
    shared = weight.detach().bfloat16() if share_cast else None
    def ce(logits, target):
        return F.cross_entropy(logits.float(), target, reduction='sum')

    def chunk(x, target):
        head = weight.bfloat16() if shared is None else CastEdge.apply(weight, shared)
        logits = F.linear(x, head)
        return checkpoint(ce, logits, target, use_reentrant=False)

    return sum(chunk(h[i:i+256], y[i:i+256]) for i in range(0, len(y), 256)) / len(y)
