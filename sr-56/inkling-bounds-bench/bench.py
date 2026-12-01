"""Paired bounds-only experiment. Pass the three pinned source files as paths."""
import argparse
import builtins
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter

import torch
import triton

HASHES = ('129f7be39afcfdc919706800a0c8528588f3b487e29819e3a5d8fda4e448cbf7',
          'a46576b4705f821b8842181d16a4d7970a3ea6994fdf530df459b18c3f9631dd',
          '5c9ab0ae63444375bdc41ccbb9c4f0f813449a5ed72a0819f49f106b5dd83e9c')
ARMS = ('parent', 'endpoints', 'inline')
FIELDS = ('out', 'dq', 'dk', 'dv', 'drel', 'dP', 'dsink')


def load(name, path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'unexpected source for {name}')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def accepted(errors, cpu):
    # Only the striped dP reduction uses atomic additions. This is an engineering
    # screen, not a statistical bound on the distribution of that reduction.
    return all(math.isfinite(e) and e <= (1e-4 if k == 'dP' and not cpu else 0.)
               for k,e in errors.items()) and set(errors) == set(FIELDS)


def compare(ref, obs):
    result = {}
    for name,a,b in zip(FIELDS,ref,obs,strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        denom, diff = 0., 0.
        for x,y in zip(a.reshape(-1).split(1<<20), b.reshape(-1).split(1<<20)):
            x,y = x.float(),y.float()
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                raise ValueError(f'nonfinite {name}')
            denom = max(denom, x.abs().max().item())
            diff = max(diff, (x-y).abs().max().item())
        result[name] = diff / max(denom, 1e-12)
    return result


def case(fns, n, h, kv, hd, rel, win, cuts, sliding, seed, cpu):
    device = 'cpu' if cpu else 'cuda'; dtype = torch.float32 if cpu else torch.bfloat16
    g = torch.Generator(device=device).manual_seed(seed)
    def rand(shape, scale=1., dtype=dtype):
        return (torch.randn(shape, device=device, generator=g) * scale).to(dtype)
    xs = [rand((n,h,hd),.5), rand((n,kv,hd),.5), rand((n,kv,hd)), rand((n,h,16),.3),
          rand((rel,16),.1,torch.float32), rand((n,h),.1,torch.float32)]
    for x in xs: x.requires_grad_()
    do = rand((n,h,hd)); cu = torch.tensor(cuts,device=device,dtype=torch.int32)
    seg = torch.searchsorted(cu[1:],torch.arange(n,device=device,dtype=torch.int32),right=True)
    ds,de = cu[seg],cu[seg+1]
    def invoke(arm, capture=False):
        out = fns[arm](*xs,ds,de,sliding,win,rel)
        grads = torch.autograd.grad(out,xs,do)
        if capture:
            return tuple(t.detach().cpu() for t in (out,*grads))
    ref = invoke('parent',True)
    errors = {arm:compare(ref,invoke(arm,True)) for arm in ARMS}
    del ref
    record = dict(n=n,h=h,kv=kv,hd=hd,rel=rel,window=win,sliding=sliding,cuts=cuts,seed=seed,
                  max_rel=errors,passed=all(accepted(e,cpu) for e in errors.values()))
    if not record['passed']: return record
    # Warm all three timed code paths. Parity captures are not in timing or peak stats.
    for arm in ARMS: invoke(arm)
    orders = list(itertools.permutations(ARMS)); random.Random(seed).shuffle(orders)
    rows = []
    for order in orders:
        row = {}
        for arm in order:
            if not cpu:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base=torch.cuda.memory_allocated()
            start = perf_counter(); invoke(arm)
            if not cpu: torch.cuda.synchronize()
            ms = 1000*(perf_counter()-start)
            row[arm] = dict(ms=ms, extra_allocated_bytes=None if cpu else torch.cuda.max_memory_allocated()-base)
        rows.append(row)
    record.update(rows=rows, paired_ratio={arm:median(row['parent']['ms']/row[arm]['ms'] for row in rows) for arm in ARMS[1:]})
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path); p.add_argument('endpoint',type=Path); p.add_argument('inline',type=Path)
    p.add_argument('--cpu-smoke',action='store_true'); p.add_argument('--mode',choices=('sliding','full'),default='sliding')
    p.add_argument('--docs-per-window',type=int,choices=(1,4),default=4); p.add_argument('--seed',type=int,default=56)
    args=p.parse_args(); cpu=args.cpu_smoke
    if cpu != (os.environ.get('TRITON_INTERPRET') == '1'): p.error('set TRITON_INTERPRET=1 for CPU smoke only')
    if cpu:
        import numpy as np
        import triton.runtime.interpreter as ti
        class InterpreterInt(builtins.int):
            def __new__(cls,x=0,*args):
                if isinstance(x,np.ndarray): x=x.reshape(-1)[0]
                return builtins.int(x,*args)
        ti.int=InterpreterInt; torch.set_num_threads(1)
    elif not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9,0):
        p.error('requires a real sm90 device; no automatic CPU fallback')
    ref=load('bounds_original',args.parent,HASHES[0]); ep=load('bounds_endpoint_parent',args.parent,HASHES[0])
    ep._block_bounds=load('bounds_endpoint_math',args.endpoint,HASHES[1]).block_bounds
    inline=load('bounds_inline',args.inline,HASHES[2]); assert ref._block_bounds is not ep._block_bounds
    fns={arm:mod.inkling_attn_fused for arm,mod in zip(ARMS,(ref,ep,inline))}
    n,h,kv,hd,rel,win=(79,2,1,16,32,37) if cpu else (65536,12,4,64,1024,1024)
    cuts=[n*i//(2*args.docs_per_window) for i in range(2*args.docs_per_window+1)]
    report=case(fns,n,h,kv,hd,rel,win,cuts,args.mode=='sliding',args.seed,cpu)
    report.update(device='CPU interpreter FP32' if cpu else torch.cuda.get_device_name(),torch=str(torch.__version__),triton=triton.__version__)
    print(json.dumps(report)); return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
