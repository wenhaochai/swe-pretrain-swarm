"""Checkpoint the parent's deterministic CE chunks without snapshotting RNG state."""
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def checkpoint_ce(h, weight, y, *, preserve_rng_state=False):
    def ce(x, target):
        logits = F.linear(x, weight.bfloat16()).float()
        return F.cross_entropy(logits, target, reduction='sum')

    return sum(checkpoint(ce, h[i:i+256], y[i:i+256], use_reentrant=False,
                          preserve_rng_state=preserve_rng_state)
               for i in range(0, len(y), 256)) / len(y)
