"""Full schedule on source train lengths, not fitted BPE lengths. No dev or GPU."""
import ast
import heapq
import json
import statistics
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = 'sr-54/system-role-worker/recipe/train.py'
NAMES = {'GoldenEpochResampler', 'build_eval_aligned_bins', 'compute_bin_costs',
         'pack_epoch_sharded_bins', 'build_serpentine_workmatched_perm'}


def load(text):
    import collections
    tree = ast.parse(text)
    tree.body = [node for node in tree.body if getattr(node, 'name', '') in NAMES]
    ns = dict(np=np, heapq=heapq, collections=collections)
    exec(compile(tree, TRAIN, 'exec'), ns)
    return SimpleNamespace(**{k: ns[k] for k in NAMES})


def main():
    base = load(subprocess.check_output(['git', '-C', str(HERE), 'show', '985e99e5:'+TRAIN], text=True))
    alt = load((HERE.parents[1]/TRAIN).read_text())
    rng = np.random.default_rng(5463)
    # Repeated and shuffled IDs, exactly T, T+1, empty, odd T, all window cases.
    for t in (1, 7, 16, 127):
        lens = np.array([0, 1, t-1, t, t+1, 2*t, 4*t+1])
        hi = np.cumsum(lens); offs = np.column_stack([hi-lens, hi]); ids = rng.permutation(len(hi)).repeat(2)
        hashes = rng.bit_generator.random_raw(len(hi))
        for selected in (ids, ids[:0], ids.tolist(), None):
            for h in (hashes, None):
                for epoch in (-1, 0, 1, 2, 17, 2**70):
                    for one in (True, False):
                        args = (offs,t,selected,one,h,33,epoch)
                        assert base.build_eval_aligned_bins(*args) == alt.build_eval_aligned_bins(*args)
    offs = np.load('/data/train/offsets.npy'); n = len(offs)
    hashes = rng.bit_generator.random_raw(n); shards = rng.integers(0,16,n)
    sampler = base.GoldenEpochResampler(rng.uniform(.6,1.,n),rng.integers(0,500,n),set(),5463)
    layers = [1024,2048,4096,8192,2048,-1]*2
    for t in (16384,32768):
        rows = []
        for k in range(6):
            checks = []; times = [None, None]
            for j in (k%2,1-k%2):
                m = (base,alt)[j]
                start = time.perf_counter(); cpu = time.process_time()
                bins,bounds,cost = m.pack_epoch_sharded_bins(offs,t,shards,16,sampler,hashes,True,128,k,layers)
                perm = m.build_serpentine_workmatched_perm(bounds,cost,16,2,64,5463,k)
                times[j] = (time.perf_counter()-start,time.process_time()-cpu)
                checks.append((bins,bounds,cost.tobytes(),perm.tobytes()))
                del bins, bounds, cost, perm
            assert checks[0] == checks[1]; del checks
            rows.append(times)
        print(json.dumps(dict(context=t, seconds=rows, median_ms=[[round(1000*statistics.median(r[j][v] for r in rows),2) for v in range(2)] for j in range(2)], wins=[sum(r[0][v]>r[1][v] for r in rows) for v in range(2)])), flush=True)


if __name__ == '__main__': main()
