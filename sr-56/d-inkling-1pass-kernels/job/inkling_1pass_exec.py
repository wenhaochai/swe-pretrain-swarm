"""Per-call checkpoint policy for Inkling2Mini.hidden, independent of block kernels."""
import torch


def checkpoint_core(config, n_passes):
    """Use the resolved call's pass count, not the model default (scoring can override it).

    Replace the `use_ckpt = ...` assignment in hidden() with
    `use_ckpt = checkpoint_core(self.c, n_passes)`. Leave the split checkpoint
    dispatch downstream untouched. Enable `skip_checkpoint_1pass` only after
    a full-context training memory probe at the intended per-rank batch size.
    """
    return (torch.is_grad_enabled() and config.get('checkpoint_loop', True)
            and not (n_passes == 1 and config.get('skip_checkpoint_1pass', False)))
