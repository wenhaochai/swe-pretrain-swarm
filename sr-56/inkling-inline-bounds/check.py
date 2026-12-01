"""Pass the pinned parent file. Run with TRITON_INTERPRET=1."""
import builtins
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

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


def run(seed, ref, alt):
    g = torch.Generator().manual_seed(seed)
    n = 143
    values = [torch.randn(*shape, generator=g) * 0.2 for shape in
              [(n,4,16), (n,2,16), (n,2,16), (n,4,16), (32,16), (n,4)]]
    ws = [[w.clone().requires_grad_() for w in values] for _ in range(2)]
    opts = [torch.optim.AdamW(w, lr=0.003) for w in ws]
    losses, pairs = [], []
    for i in range(8):
        cuts = [0, 1, 63, 65, 128, n] if i % 4 < 2 else [0, n]
        cu = torch.tensor(cuts, dtype=torch.int32)
        seg = torch.searchsorted(cu[1:], torch.arange(n), right=True)
        ds, de = cu[seg], cu[seg+1]
        target = torch.randn(n, 4, 16, generator=g)
        pair = [None, None]
        out = [None, None]
        for j in ((0, 1) if (i + seed)%2 == 0 else (1, 0)):
            opts[j].zero_grad(set_to_none=True)
            start = perf_counter()
            y = (ref, alt)[j].inkling_attn_fused(*ws[j], ds, de, bool(i%2), (1,37,257)[i%3], 32)
            loss = (y-target).square().mean()
            loss.backward()
            pair[j] = perf_counter() - start
            out[j] = y.detach(), loss.detach()
            opts[j].step()
        for a,b in zip(out[0],out[1]):
            assert torch.equal(a,b)
        for a,b in zip(*ws):
            assert torch.equal(a.grad,b.grad) and torch.equal(a,b)
        losses.append(loss.item())
        pairs.append(pair)
    return dict(losses=losses, seconds=pairs, ratio_excluding_first=median(a/b for a,b in pairs[1:]))


if __name__ == '__main__':
    ti.int = InterpreterInt  # same interpreter compatibility fix as sr-72
    torch.set_num_threads(1)
    ref = load('ref_attn', sys.argv[1]); alt = load('inline_attention', Path(__file__).with_name('inline_attention.py'))
    print(json.dumps({s:run(s,ref,alt) for s in (56,57)}, indent=2))
