"""Only for deterministic blocks; do not use with dropout or stochastic routing."""
from functools import partial
from torch.utils.checkpoint import checkpoint

grad_ckpt = partial(checkpoint, preserve_rng_state=False)
