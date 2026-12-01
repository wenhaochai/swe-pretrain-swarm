"""Wrap the supplied deterministic message mix before installing it in the model."""
import torch
from torch.utils.checkpoint import checkpoint


def checkpoint_mix(reference):
    def mix(prev_blocks,hidden,queries,eps):
        if not torch.is_grad_enabled():
            return reference(prev_blocks,hidden,queries,eps)
        return checkpoint(reference,tuple(prev_blocks),hidden,queries,eps,
                          use_reentrant=False,preserve_rng_state=False)
    return mix
