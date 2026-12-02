"""Exercise the unchanged and candidate MTP preparation blocks from the actual trainer sources."""
import ast
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def extract(recipe):
    src = (Path(recipe) / 'train.py').read_text()
    step, = [node for node in ast.walk(ast.parse(src)) if isinstance(node, ast.FunctionDef) and node.name == 'run_step']
    first, = [i for i, node in enumerate(step.body) if ast.unparse(node).startswith('mtp_active =')]
    last, = [i for i, node in enumerate(step.body) if ast.unparse(node).startswith('w_stats =')]
    body = '\n'.join(ast.unparse(node) for node in step.body[first:last+1])
    args = 'valid, cat_idx, lam2_cur, lam3_cur, mtp_cap, use_mtp, mtp_cat_lut, w_tot, device, mtp_zero_sum'
    body += '\nreturn idx2, idx3, w2_sel, w3_sel, w_stats'
    scope = {'torch': torch}
    exec('def run(' + args + '):\n' + '\n'.join('    ' + line for line in body.splitlines()), scope)
    return scope['run']


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func)] += 1
        return func(*args, **(kwargs or {}))


torch.set_num_threads(1); torch.manual_seed(5314)
a, b = map(extract, sys.argv[1:]); lut = torch.tensor([0.,0.,0.,0.,0.,.5,1.,1.,0.,.25]); zero = torch.zeros(())
checks = 0
for n in (0,1,2,3,7,128,16384,32768):
    valid0 = torch.rand(n) > .1; cat0 = torch.randint(0,10,(n,)); w = torch.rand(n)
    for enabled,h2,h3,cap,ties in itertools.product((False,True),(0.,.12),(0.,.06),(1,3072),(False,True)):
        args = (valid0 if not ties else torch.ones_like(valid0), cat0 if not ties else torch.full_like(cat0,7), h2,h3,cap,enabled,lut,w,'cpu',zero)
        for x,y in zip(a(*args),b(*args)):
            assert (x is y is None) or (x is not None and y is not None and x.dtype == y.dtype and torch.equal(x,y))
        assert zero.item() == 0.; checks += 1

out = {}
for active in (False,True):
    args = (valid0,cat0,.12,.06,3072,active,lut,w,'cpu',zero)
    counts = []
    for fn in (a,b):
        with Count() as c: fn(*args)
        counts.append(c.ops)
    assert [c['aten.index_select.default'] for c in counts] == ([2,1] if active else [0,0])
    assert [c['aten.zeros.default'] for c in counts] == [2,0]
    clocks = []; cpu = []
    for order in itertools.permutations(range(3)):
        row = [0.]*3; ticks = [0.]*3
        for j in order:
            fn = (a,a,b)[j]; fn(*args); t = time.perf_counter(); ct = time.thread_time()
            for _ in range(96): fn(*args)
            row[j] = time.perf_counter()-t; ticks[j] = time.thread_time()-ct
        clocks.append(row); cpu.append(ticks)
    sums = list(map(sum,zip(*clocks)))
    out[str(active)] = dict(ops=counts,seconds=clocks,thread_seconds=cpu,B_over_A=sums[2]/sums[0],A2_over_A=sums[1]/sums[0],wins=sum(z<min(x,y) for x,y,z in clocks))
print(json.dumps(dict(checks=checks,N=n,iterations=96,arms=out),indent=2))
