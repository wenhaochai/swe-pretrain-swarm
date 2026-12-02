"""Compare full epoch preparation and exact generator consumption in the single-row stage."""
import ast
import collections
import heapq
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = 'sr-53/macro-static-trunk/recipe/train.py'
NAMES = {'GoldenEpochResampler', 'compute_bin_costs', 'build_eval_aligned_bins',
         'pack_epoch_sharded_bins', 'build_serpentine_workmatched_perm'}


def load(text):
    tree = ast.parse(text)
    tree.body = [n for n in tree.body if getattr(n, 'name', '') in NAMES]
    ns = dict(np=np, collections=collections, heapq=heapq)
    exec(compile(tree, TRAIN, 'exec'), ns)
    return SimpleNamespace(**{n:ns[n] for n in NAMES})


def timed(fn):
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    product = fn()
    return product, [(time.perf_counter_ns()-wall)/1e6, (time.process_time_ns()-cpu)/1e6]


def main():
    base = load(subprocess.check_output(['git','-C',str(HERE),'show','b16c18d1:'+TRAIN], text=True))
    alt = load((HERE.parents[1]/TRAIN).read_text())
    cases = 0
    for b in (1,2,3,8,16,32):
        for rows in (1,2,7,8,19,64):
            for seed in range(8):
                r,s = (np.random.default_rng(seed) for _ in range(2))
                x = np.arange(rows*b).reshape(rows,b); y = x.copy()
                for row in x: r.shuffle(row)
                s.permuted(y,axis=1,out=y)
                assert x.tobytes()==y.tobytes() and r.bit_generator.state==s.bit_generator.state
                cases += 1
    for n in (0,1,7,8,9,63,64,65,139,257):
        bounds = [0,n//2,n//2,n]; costs = np.arange(n)%3
        for b,bl in ((8,1),(8,2),(16,2),(1,1)):
            for epoch in range(4):
                a,z = [m.build_serpentine_workmatched_perm(bounds,costs,b,bl,64,345,epoch) for m in (base,alt)]
                assert a.dtype==z.dtype and a.tobytes()==z.tobytes()
    off=np.load('/data/train/offsets.npy',allow_pickle=False); n=len(off); rng=np.random.default_rng(5463)
    hashes=rng.bit_generator.random_raw(n); shards=rng.integers(0,16,n)
    sampler=base.GoldenEpochResampler(rng.uniform(.6,1.,n),rng.integers(0,500,n),set(),5463)
    results=[]
    for k in range(8):
        plan=[None,None]; prep=[None,None]; local=[None,None]
        for j in (k%2,1-k%2):
            m=(base,alt)[j]
            def build():
                bins,bounds,cost=m.pack_epoch_sharded_bins(off,32768,shards,16,sampler,hashes,True,128,k,[2048,-1]*6)
                return bins,bounds,cost,m.build_serpentine_workmatched_perm(bounds,cost,8,1,64,5463,k)
            plan[j],prep[j]=timed(build)
        (bins,bounds,cost,p),(bb,bs,co,q)=plan
        assert bins==bb and bounds==bs and cost.tobytes()==co.tobytes() and p.tobytes()==q.tobytes()
        for j in (1-k%2,k%2):
            perm,local[j]=timed(lambda:(base,alt)[j].build_serpentine_workmatched_perm(bounds,cost,8,1,64,5463,k))
            assert perm.tobytes()==p.tobytes()
        results.append(dict(bins=len(bins),plan_ms=prep,perm_ms=local))
    print(json.dumps(dict(numpy=np.__version__,rng_cases=cases,plan_edge_cases=160,docs=n,results=results)),flush=True)


if __name__=='__main__': main()
