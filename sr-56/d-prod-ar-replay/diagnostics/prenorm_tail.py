"""CPU-only AOT study. python -IB probe.py TRUSTED_MODEL_PY TRUSTED_PATCH_PY
Executes selected function definitions: the paths must point to trusted source.
"""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import sys

if not sys.flags.isolated:
    raise SystemExit('Run with python -I')
root = Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for var, sub in [('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'cache'), ('TORCHINDUCTOR_CACHE_DIR', 'cache/inductor'), ('TRITON_CACHE_DIR', 'cache/triton')]:
    dest = root / sub
    dest.mkdir(parents=True, exist_ok=True)
    os.environ[var] = str(dest)

import torch
from torch.nn import functional as F
from torch._functorch import config
from torch._functorch.aot_autograd import aot_function, make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode


def load(model, patch):
    ns = dict(torch=torch, F=F, math=math)
    hashes = {}
    for file, paths in [(model, ['softcap', 'static_sconv']), (patch, ['install.mlp_tail'])]:
        data = file.read_bytes()
        hashes[str(file.resolve())] = hashlib.sha256(data).hexdigest()
        tree = ast.parse(data)
        for path in paths:
            node = tree
            for part in path.split('.'):
                node, = (n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == part)
            exec(compile(ast.Module([node], []), str(file), 'exec'), ns)
    ns['sconv'] = ns['static_sconv']
    return lambda *xs: ns['mlp_tail'](*xs, 4., 25.), hashes


labels = ['h', 'wg', 'wu', 'wd', 'sw']

def inputs(n, d, i, fake):
    shapes = [(n, d), (i, d), (i, d), (d, i), (4, 1, d)]
    xs = []
    for j, shape in enumerate(shapes):
        dt = torch.bfloat16 if j == 0 else torch.float32
        x = torch.empty(shape, dtype=dt) if fake else torch.randn(shape, dtype=dt)
        if not fake and 1 <= j <= 3:
            x /= math.sqrt(shape[1])
        xs.append(x.requires_grad_())
    seg = torch.arange(n) // 7
    return xs + [(seg[k:] == seg[:-k]).float()[:, None] for k in (1, 2, 3)]


def compiled(fn, stats):
    def partition(joint, args, *, num_fwd_outputs, **kw):
        fw, bw = min_cut_rematerialization_partition(joint, args, compiler='inductor', num_fwd_outputs=num_fwd_outputs, **kw)
        assert num_fwd_outputs == 1
        outs, = next(n for n in fw.graph.nodes if n.op == 'output').args
        def storage(n):
            v = n.meta['val']
            assert isinstance(v, FakeTensor) and v.device.type == 'cpu'
            return v.untyped_storage()
        def key(n): return storage(n)._cdata
        excluded = {key(n) for n in fw.graph.nodes if n.op == 'placeholder'} | {key(outs[0])}
        unique = {key(n): n for n in outs[1:]}
        stats['saved_bytes'] = {n.name: storage(n).nbytes() for n in unique.values()}
        stats['noninput_bytes'] = sum(storage(n).nbytes() for k, n in unique.items() if k not in excluded)
        stats['total_bytes'] = sum(stats['saved_bytes'].values())
        def gemms(g):
            return {n.name: (str(n.target), [x.name for x in n.all_input_nodes]) for n in g.graph.nodes
                    if n.target in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default, torch.ops.aten.addmm.default)}
        forward, backward, orig = gemms(fw), gemms(bw), gemms(joint)
        assert all(orig[k] == v for nodes in (forward, backward) for k, v in nodes.items())
        stats.update(forward=list(forward), replayed=[k for k in backward if k in forward], derivative=[k for k in backward if k not in forward])
        return fw, bw
    def boxed(g, _): return make_boxed_func(g.forward)
    return aot_function(fn, boxed, boxed, partition_fn=partition, decompositions=select_decomp_table(), dynamic=False)


def evaluate(fn, xs, tangent):
    y = fn(*xs)
    return (y, *torch.autograd.grad(y, xs[:5], tangent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['model', 'patch']: parser.add_argument(name, type=Path)
    args = parser.parse_args()
    fn, hashes = load(args.model, args.patch)
    torch.set_num_threads(1)
    torch.manual_seed(56)
    small = inputs(29, 16, 48, False)
    tangent = torch.randn(29, 16)
    reference = evaluate(fn, small, tangent)
    result = dict(torch=str(torch.__version__), sources=hashes, estimator=config.activation_memory_budget_runtime_estimator,
                  solver=config.activation_memory_budget_solver, stages={}, real_max_abs={})
    for budget in (1., .75):
        with config.patch(activation_memory_budget=budget):
            for stage, n in [('S2', 32768), ('S3', 65536)]:
                stats = result['stages'].setdefault(stage, {})[budget] = {}
                with FakeTensorMode():
                    xs = inputs(n, 1024, 3072, True)
                    evaluate(compiled(fn, stats), xs, torch.empty(n, 1024))
            vals = evaluate(compiled(fn, {}), small, tangent)
            errors = result['real_max_abs'][budget] = {}
            for label, y, ref in zip(['out', *labels], vals, reference, strict=True):
                torch.testing.assert_close(y, ref, rtol=.02, atol=.004)
                errors[label] = (y.detach().float() - ref.detach().float()).abs().max().item()
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
