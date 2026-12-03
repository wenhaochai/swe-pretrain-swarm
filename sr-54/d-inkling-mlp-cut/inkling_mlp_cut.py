"""Choose the activation cut at compile time only, for one Inkling MLP region."""
import torch
from torch._functorch import config as aot_config


def scoped_backend(budget, inner=None):
    if not (0.0 <= budget <= 1.0):
        raise ValueError('AOT activation memory budget must be in [0, 1]')
    if inner is None:
        from torch._inductor import compile as inner

    def compile_region(gm, inputs, **kwargs):
        # torch.compile is lazy: patch inside the backend, not around creation
        # of the callable. Recompiles for later stage shapes see the same cut.
        with aot_config.patch(activation_memory_budget=budget):
            return inner(gm, inputs, **kwargs)

    return compile_region


def install(module, budget=0.75, **kwargs):
    # Call immediately AFTER module.compile_blocks(), BEFORE its first invocation.
    module._MLP_POST = torch.compile(module._mlp_and_sconv, backend=scoped_backend(budget), **kwargs)
