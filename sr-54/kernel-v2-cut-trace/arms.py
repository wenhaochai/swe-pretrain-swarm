"""Construct diagnostic arms *after* the stock trainer's preflight; do not patch other blocks."""
import torch
from torch._functorch import config


def make_arms(module, inner=None):
    # A is the existing compiled callable, not a recompiled approximation of stock.
    if module._MLP_POST_NORMED is module._mlp_normed_and_sconv:
        raise ValueError('compile_blocks must run before constructing the v2 arms')
    if config.activation_memory_budget != 1.0:
        raise ValueError('stock compiler budget is not 1.0')
    if inner is None:
        from torch._inductor import compile as inner

    def candidate_backend(gm, inputs, **kwargs):
        with config.patch(activation_memory_budget=.75):
            return inner(gm, inputs, **kwargs)

    return {'A': module._MLP_POST_NORMED,
            'B': torch.compile(module._mlp_normed_and_sconv, backend=candidate_backend)}
