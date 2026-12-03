"""Training-only stock MLP binding. Never imported by the scorer."""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache, partial

import torch
from torch._functorch import config

import model

STOCK, CANDIDATE = 1.0, 0.75
ABBA = (STOCK, CANDIDATE, CANDIDATE, STOCK)
# Per-process Dynamo backend entries (not native binary or disk-cache misses).
backend_calls = Counter()


@lru_cache(maxsize=None)
def compiled_arm(budget, device_type):
    if budget not in (STOCK, CANDIDATE) or device_type not in ('cuda', 'cpu'):
        raise ValueError((budget, device_type))
    if model._HAS_TRITON:
        from inkling_attnres import BWD_TILES
        if BWD_TILES != 16:
            raise RuntimeError('both arms require stock BWD_TILES=16')
    elif device_type == 'cuda':
        raise RuntimeError('CUDA screen requires stock fused kernels')

    # Each closure is a distinct Dynamo backend/cache identity. Scope the
    # partitioner, not the training step: unrelated graphs always see stock.
    def backend(gm, inputs):
        if config.activation_memory_budget != STOCK:
            raise RuntimeError('unexpected ambient activation_memory_budget')
        backend_calls[device_type, budget] += 1
        with config.patch(activation_memory_budget=budget):
            if device_type == 'cuda':
                from torch._inductor.compile_fx import compile_fx
                return compile_fx(gm, inputs)
            # CPU plumbing control only: Inductor decompositions/partitioner,
            # eager boxed FX forward/backward. No native CPU codegen.
            from torch._dynamo.backends.common import aot_autograd
            from torch._functorch.aot_autograd import make_boxed_func
            from torch._functorch.partitioners import min_cut_rematerialization_partition
            from torch._inductor.decomposition import select_decomp_table
            def boxed(graph, _):
                return make_boxed_func(graph.forward)
            return aot_autograd(fw_compiler=boxed, bw_compiler=boxed,
                                decompositions=select_decomp_table(),
                                partition_fn=partial(min_cut_rematerialization_partition,
                                                     compiler='inductor'))(gm, inputs)

    return torch.compile(model._mlp_and_sconv, backend=backend, dynamic=False, fullgraph=True)


@contextmanager
def arm(budget, device):
    if budget is None:  # unpaired stock trainer; no experiment, no compilation here
        yield
        return
    previous = model._MLP_POST
    model._MLP_POST = compiled_arm(budget, device.type)
    try:
        yield
    finally:
        model._MLP_POST = previous
