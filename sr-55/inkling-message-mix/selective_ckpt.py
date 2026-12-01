"""Replacement for Inkling's grad_ckpt at the two non-reentrant core call sites."""
from torch.utils.checkpoint import checkpoint


def core_checkpoint(policy):
    if policy not in ('all','none','full','sliding'):
        raise ValueError(policy)
    def run(block,*args,use_reentrant):
        if use_reentrant:
            raise ValueError('expected non-reentrant checkpoint')
        if policy=='all' or (policy=='sliding' and block.is_sliding) or (policy=='full' and not block.is_sliding):
            return checkpoint(block,*args,use_reentrant=False)
        return block(*args)
    return run
