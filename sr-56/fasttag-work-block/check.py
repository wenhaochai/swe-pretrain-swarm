"""Planner-only A/B. Never load any model, train tokens, or dev records."""
import ast
import hashlib
import heapq
import json
from pathlib import Path
import sys
import numpy as np


def load_planner(path):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'
    tree=ast.parse(raw);names={'build_eval_aligned_bins','compute_bin_costs','pack_epoch_sharded_bins','build_serpentine_workmatched_perm'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(tree.body)==len(names)
    env=dict(np=np,heapq=heapq,GoldenEpochResampler=object)
    exec(compile(tree,str(path),'exec'),env)
    return env['pack_epoch_sharded_bins'],env['build_serpentine_workmatched_perm']


def stats(work):
    rank=work.sum(axis=2);peak=rank.max(axis=1);avg=rank.mean(axis=1);ratio=peak/avg
    return dict(steps=len(peak),sum_peak=float(peak.sum()),sum_mean=float(avg.sum()),
                mean_imbalance=float(ratio.mean()),p99_imbalance=float(np.quantile(ratio,.99)),
                over_10pct=int((ratio>1.10).sum()),ideal_overhead=float(peak.sum()/avg.sum()-1))


def main():
    pack,order=load_planner(Path(sys.argv[1]));offsets=np.load(Path(sys.argv[2])/'train/offsets.npy',allow_pickle=False)
    assert offsets.ndim==2 and offsets.shape[1]==2
    windows=[1024,2048,4096,8192,2048,-1]*2;rows=[]
    for seed in (56,57):
        rng=np.random.default_rng(seed);shards=rng.integers(0,16,len(offsets));hashes=rng.integers(0,2**63,len(offsets),dtype=np.uint64)
        for ep in (0,1,2):
            for T,batches in [(16384,[16]),(32768,[8,16])]:
                bins,bounds,cost=pack(offsets,T,shards,16,None,hashes,True,128,ep,windows)
                for B in batches:
                    bl=B//8;arms=[];multiset=None;orders=[]
                    for block in (64,256):
                        perm=order(bounds,cost,B,bl,block,seed+1000,ep);counts=np.bincount(perm,minlength=len(bins))
                        assert counts.min()>=1 and (multiset is None or np.array_equal(counts,multiset));multiset=counts
                        orders.append(perm);arms.append(stats(cost[perm].reshape(-1,8,bl)))
                    assert np.isclose(arms[0]['sum_mean'],arms[1]['sum_mean'],atol=1e-9,rtol=0)
                    rows.append(dict(seed=seed,epoch=ep,T=T,B=B,bins=len(bins),duplicated=len(perm)-len(bins),
                                     reordered_fraction=float((orders[0]!=orders[1]).mean()),arms=arms,
                                     peak_reduction_pct=100*(1-arms[1]['sum_peak']/arms[0]['sum_peak'])))
    print(json.dumps(dict(n_sessions=len(offsets),rows=rows),indent=2))

if __name__=='__main__':main()
