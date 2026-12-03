"""Instrumented TRAIN fit and planner microbenchmark. Never used by scoring."""
import json,time
from pathlib import Path
import numpy as np

def diff(stock,chosen):
    a,b,c=stock;x,y,z=chosen
    assert b==y and np.array_equal(c,z) and len(a)==len(x)
    for u,v in zip(a,x):
        assert [(i,h-l) for i,l,h,_ in u]==[(i,h-l) for i,l,h,_ in v]
    return np.array([u!=v for u,v in zip(a,x)])

def benchmark(pack,perm,block,seed,out):
    result=[]
    for T,B in ((16384,16),(32768,8)):
        # Same deterministic epoch and metadata per arm. One warm-up then ABBA x3.
        a=pack(T,False);b=pack(T,True);changed=diff(a,b);times={False:[],True:[]}
        for mode in (False,True,True,False)*3:
            start=time.perf_counter_ns();p=pack(T,mode);dt=(time.perf_counter_ns()-start)*1e-6
            ref=b if mode else a;assert p[:2]==ref[:2] and np.array_equal(p[2],ref[2]);times[mode].append(dt)
        ids=perm(b[1],b[2],B,B//8,block,seed+1000,0).reshape(-1,B);prefix=ids[:max(1,len(ids)//2)]
        result.append(dict(T=T,B=B,planned=len(changed),planned_changed=int(changed.sum()),replay_batches=len(prefix),replay_changed_batches=int(changed[prefix].any(1).sum()),replay_changed_rows=int(changed[prefix].sum()),replay_rows=prefix.size,stock_ms=times[False],choice_ms=times[True]))
    with (Path(out)/'planner.json').open('x') as f:json.dump(result,f,indent=2)
