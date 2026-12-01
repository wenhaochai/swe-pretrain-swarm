"""Verify metadata and time the enclosing boundary + metadata stage on CPU."""
import argparse, json, sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import torch

p = argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--seed', type=int, default=56); p.add_argument('--vs-sr54', action='store_true'); a = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent)); from linear_meta import build_doc_meta
sys.path.insert(0, str(Path(a.source).resolve())); import model as M
torch.set_num_threads(1); rng = torch.Generator().manual_seed(a.seed)
ops = (M.build_doc_meta, build_doc_meta)
if a.vs_sr54:
    from single_doc import with_single_doc
    from sr54_docmeta import build_doc_meta as prior
    ops = (prior, with_single_doc(prior))

def verify(cu, n, floor):
    u, v = (fn(cu, n, floor, .1) for fn in ops)
    for x, y in zip(u, v, strict=True):
        assert x.dtype == y.dtype and y.is_contiguous() and torch.equal(x, y)

for n in [1, 2, 3, 4, 37, 128, 2048, 32768]:
    for d in [0, 1, 15, min(n, 200)]:
        for _ in range(8):
            # Also exercise duplicate interior, leading and trailing boundaries.
            ends = torch.randint(n + 1, (d,), generator=rng, dtype=torch.int32).sort().values
            cu = torch.cat((ends.new_zeros(1), ends, ends.new_full((1,), n)))
            verify(cu, n, 2); verify(cu, n, 8192)
print('exact randomized cases', 512, flush=True)
for n in (2048, 32768):
    for docs in (1, 8, n // 32):
        ids = torch.zeros((1,n), dtype=torch.long)
        if docs > 1: ids[0, torch.randperm(n-1, generator=rng)[:docs-1]] = M.EOS_ID
        cu, mx = M.doc_boundaries(ids); assert cu.numel() == docs + 1; verify(cu,n,8192)
        def stage(k):
            cu, _ = M.doc_boundaries(ids)
            return ops[k](cu,n,8192,.1)
        def timed(k):
            tic = perf_counter_ns()
            for _ in range(12): stage(k)
            return (perf_counter_ns() - tic) / 12000
        timed(0); timed(1); wall = [[], []]
        for r in range(10):
            for k in ((0,1) if (r+a.seed)%2 == 0 else (1,0)): wall[k].append(timed(k))
        print(json.dumps(dict(seed=a.seed,tokens=n,docs=docs,reference_us=wall[0],candidate_us=wall[1],median_paired=median(x/y for x,y in zip(*wall)))), flush=True)
