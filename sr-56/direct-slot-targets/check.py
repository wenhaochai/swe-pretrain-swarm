"""CPU diagnostic for the exact patched producer, including the unchanged consumer."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('trainer', type=Path)
p.add_argument('patched', type=Path)
p.add_argument('--seed', type=int, required=True)
a = p.parse_args()
sys.path[:0] = [str(a.trainer.resolve()), str(Path(__file__).resolve().parent)]
import train
from slot_targets import fill_targets
spec = importlib.util.spec_from_file_location('candidate_train', a.patched)
candidate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = candidate
spec.loader.exec_module(candidate)
assert "fill_targets" in candidate.StageLoader._run.__code__.co_names and "build_dense_targets" not in candidate.StageLoader._run.__code__.co_names
assert "build_dense_targets" in train.StageLoader._run.__code__.co_names
torch.set_num_threads(1)
rng = np.random.default_rng(a.seed)
def arrays(b,t):
    return (rng.integers(0,32,(b,t),dtype=np.int64), rng.integers(0,10,(b,t),dtype=np.uint8), rng.random((b,t)) < .8)
def outputs(x):
    return tuple(np.empty(v.size,v.dtype) for v in x)
def helper(arm,x,out):
    if arm: fill_targets(*x,2,*out)
    else:
        for dest,src in zip(out,train.build_dense_targets(*x,2)): dest[:] = src
for i in range(512):
    x = arrays(rng.integers(1,6),1 if i%5==0 else rng.integers(2,160)); out=outputs(x)
    if i%3==0: x[0][:,::2]=2
    if i%7==0: x[2][:]=False
    helper(1,x,out)
    assert all(np.array_equal(u,v) for u,v in zip(out,train.build_dense_targets(*x,2)))

def pairs(f,n):
    rows=[]
    for i in range(n):
        row=[None,None]
        for arm in ((0,1) if (a.seed+i)%2==0 else (1,0)): row[arm]=f(arm)
        rows.append(row)
    return dict(seconds=rows,median_ratio=median(r/c for r,c in rows))
rows=[]
for t,b in [(16384,16),(32768,8),(32768,16)]:
    x=arrays(b//8,t); out=outputs(x)
    def ht(arm):
        start=perf_counter()
        for _ in range(200): helper(arm,x,out)
        return perf_counter()-start
    h=pairs(ht,6)
    # Deliberately synthetic packed descriptors: mixed real/synthetic categories,
    # suppressed prefixes, EOS, short final segments and BOS tail padding.
    toks=rng.integers(0,2048,12*t,np.uint16); cats=rng.integers(0,9,len(toks),np.uint8)
    bins=[]
    for j in range(5*b+1):
        rem=int(rng.integers(t//2,t+1)); seg=[]
        while rem:
            n=min(rem,int(rng.integers(64,t//2))); lo=int(rng.integers(len(toks)-n)); rem-=n
            seg.append((j if len(seg)%3 else -1,lo,lo+n,min(n,int(rng.integers(0,48)))))
        bins.append(seg)
    costs=np.array([sum(s[2]-s[1] for s in seg)/t for seg in bins]); device=torch.device('cpu')
    def loader(arm):
        return (train,candidate)[arm].StageLoader(toks,cats,t,b,2,8,a.seed,1,2,8,{},lambda T,ep:(bins,[0,len(bins)],costs))
    r,c=loader(0),loader(1)
    try:
        for _ in range(24):
            u,v=r.next(device),c.next(device)
            assert len(u)==len(v)==8 and all(torch.equal(i,j) if isinstance(i,torch.Tensor) else i==j for i,j in zip(u,v))
    finally: r.stop();c.stop()
    def lt(arm):
        l=loader(arm)
        try:
            for _ in range(12): l.next(device)
            start=perf_counter()
            for _ in range(144): l.next(device)
            return perf_counter()-start
        finally: l.stop()
    rows.append(dict(T=t,B=b,helper=h,threaded=pairs(lt,6)))
print(json.dumps(dict(seed=a.seed,edge_cases=512,checked_batches_per_shape=24,shapes=rows)))
