"""Cap the number of BF16 CE projection chunks retained for backward."""
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from deterministic_ce import checkpoint_ce
from tail_checkpoint_ce import CastEdge


def bounded_ce(h, weight, y, keep, *, share_cast=None):
    if type(keep) is not int or keep < 0:
        raise ValueError('keep must be a nonnegative chunk count')
    if share_cast is None:
        share_cast = keep > 0
    if keep == 0 and not share_cast:
        return checkpoint_ce(h, weight, y, preserve_rng_state=True)
    shared = weight.detach().bfloat16() if share_cast else None

    def project(x):
        head = weight.bfloat16() if shared is None else CastEdge.apply(weight, shared)
        return F.linear(x, head)

    def ce(z, target):
        return F.cross_entropy(z.float(), target, reduction='sum')

    def full(x, target):
        return ce(project(x), target)

    def chunk(i):
        x, target = h[i:i+256], y[i:i+256]
        if i // 256 < keep:
            return checkpoint(ce, project(x), target, use_reentrant=False)
        return checkpoint(full, x, target, use_reentrant=False)

    return sum(chunk(i) for i in range(0, len(y), 256)) / len(y)
