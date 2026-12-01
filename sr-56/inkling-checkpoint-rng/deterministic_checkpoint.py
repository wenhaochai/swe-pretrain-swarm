"""Non-reentrant checkpoint for reviewed RNG-free Inkling loop blocks only."""
from torch.utils.checkpoint import checkpoint


def deterministic_checkpoint(block, *args, use_reentrant=False):
    if use_reentrant is not False:
        raise ValueError('requires non-reentrant activation checkpointing')
    return checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False)
