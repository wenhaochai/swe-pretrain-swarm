"""Retain each BF16 projection; checkpoint only the native FP32 CE tail."""
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def tail_checkpoint_ce(h, weight, y):
    def ce(logits, target):
        return F.cross_entropy(logits.float(), target, reduction='sum')

    def chunk(x, target):
        logits = F.linear(x, weight.bfloat16())
        return checkpoint(ce, logits, target, use_reentrant=False)

    return sum(chunk(h[i:i+256], y[i:i+256]) for i in range(0, len(y), 256)) / len(y)
