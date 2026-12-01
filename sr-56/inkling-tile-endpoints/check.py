"""Run under TRITON_INTERPRET=1; pass the pinned parent kernel file as argv[1]."""
import builtins
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
import torch
import triton.runtime.interpreter as ti


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class InterpreterInt(builtins.int):
    def __new__(cls, x=0, *args):
        if isinstance(x, np.ndarray):
            x = x.reshape(-1)[0]
        return builtins.int(x, *args)


ti.int = InterpreterInt  # same numpy compatibility fix as parent test_equiv.py
parent = load('inkling_attn_fused', sys.argv[1])
stock = parent._block_bounds
candidate = load('endpoints', Path(__file__).with_name('endpoints.py')).block_bounds
torch.set_num_threads(1)


def docs(n, cuts):
    cu = torch.tensor(sorted({0, n, *cuts}), dtype=torch.int32)
    seg = torch.searchsorted(cu[1:], torch.arange(n, dtype=torch.int32), right=True)
    return cu[seg], cu[seg + 1]


def exercise(seed):
    rng = random.Random(seed)
    for i in range(512):
        n = rng.choice([1, 63, 64, 65, 129, rng.randint(1, 890)])
        cuts = [[], range(n), [n//2], rng.choices(range(n), k=rng.randrange(30))][i % 4]
        args = (*docs(n, cuts), n, bool(i % 8 < 4), rng.choice([1, 63, 64, n, n+37]),
                rng.choice([16, 32, 64, 128]), rng.choice([16, 32, 64, 128]))
        for a, b in zip(stock(*args), candidate(*args), strict=True):
            assert torch.equal(a, b) and b.dtype == torch.int32 and b.is_contiguous()
    times = {}
    for sliding in [False, True]:
        args = (*docs(65536, rng.choices(range(65536), k=7)), 65536, sliding, 1024, 64, 64)
        pairs = []
        for i in range(14):
            elapsed = []
            for fn in ((stock, candidate) if i % 2 == 0 else (candidate, stock)):
                start = perf_counter_ns()
                for _ in range(40):
                    fn(*args)
                elapsed.append((perf_counter_ns()-start)/40000)
            if i >= 2:
                pairs.append(elapsed if i % 2 == 0 else elapsed[::-1])
        times[str(sliding)] = dict(us_pairs=pairs, median_paired_ratio=median(a/b for a,b in pairs))
    return times


def replay(seed, fn):
    parent._block_bounds = fn
    g = torch.Generator().manual_seed(seed)
    n = 83
    weights = [torch.randn(*s, generator=g).mul_(0.2).requires_grad_() for s in
               [(n,2,16),(n,1,16),(n,1,16),(n,2,16),(32,16),(n,2)]]
    opt = torch.optim.AdamW(weights, lr=0.003)
    result = []
    for i in range(4):
        ds,de = docs(n,[3+i,42,69-i])
        y = parent.inkling_attn_fused(*weights, ds, de, bool(i%2), 37, 32)
        target = torch.randn(y.shape, generator=g)
        loss = (y-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        result.append((loss.detach(), [w.detach().clone() for w in weights]))
    return result


if __name__ == '__main__':
    results = {}
    for seed in [56,57]:
        times = exercise(seed)
        ref, alt = replay(seed,stock), replay(seed,candidate)
        for (x,ws),(y,vs) in zip(ref,alt):
            assert torch.equal(x,y) and all(torch.equal(w,v) for w,v in zip(ws,vs))
        results[seed] = dict(cases=512, times=times, replay_losses=[x.item() for x,_ in ref])
    print(json.dumps(results, indent=2))
