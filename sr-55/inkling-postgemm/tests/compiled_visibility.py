"""Do eager selective-checkpoint contexts see a warmed, compiled Inkling MLP?"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts
from torch._dynamo.utils import counters

parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('--backend', choices=('aot_eager', 'inductor'), default='inductor')
args = parser.parse_args()
spec = importlib.util.spec_from_file_location('m', args.source / 'model.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
torch.set_num_threads(1); torch.manual_seed(55)
n, d, inter = 64, 32, 96
weights = [torch.randn(shape).mul_(.1).requires_grad_() for shape in
           [(n,d), (d,), (inter,d), (inter,d), (d,inter), (4,1,d)]]
segments = torch.arange(n) // 17
mask = [(segments[:-j] == segments[j:])[:,None] for j in (1,2,3)]
target = torch.randn(n,d)

def run(fn, save_mm):
    caches = []
    def contexts():
        pair = create_selective_checkpoint_contexts([torch.ops.aten.mm.default])
        caches.append(pair[0].storage)
        return pair
    for x in weights:
        x.grad = None
    kw = dict(context_fn=contexts) if save_mm else {}
    y = checkpoint(fn, *weights, *mask, 4., 25., 1e-6, use_reentrant=False, **kw)
    count = sum(len(c.get(torch.ops.aten.mm.default, [])) for c in caches)
    (y * target).sum().backward()
    return count, [a.detach().clone() for a in [y, *(w.grad for w in weights)]]

from torch._dynamo.backends.registry import lookup_backend

executions = 0

def counted_backend(gm, inputs):
    executable = lookup_backend(args.backend)(gm, inputs)
    def count(*inputs):
        global executions
        executions += 1
        return executable(*inputs)
    return count

compiled = torch.compile(m._mlp_and_sconv, backend=counted_backend)
for label, fn in [('eager', m._mlp_and_sconv), (args.backend, compiled)]:
    initial = executions
    _, ref = run(fn,False)
    warmed = executions
    before = dict(counters['stats'])
    count, candidate = run(fn,True)
    print(json.dumps(dict(mode=label, cached_mm=count, max_deltas=[(a-b).abs().max().item() for a,b in zip(ref,candidate)],
                          compiled_calls_control=warmed-initial, compiled_calls_candidate=executions-warmed,
                          compile_stats_before=before, compile_stats_after=dict(counters['stats']))), flush=True)
