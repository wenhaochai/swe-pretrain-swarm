"""CPU prefetch, excluding pinning/queue/H2D, at the owner batch geometry."""
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), sys.argv[1]]
import model as owner
from active_rows import active_rows


def run():
    torch.set_num_threads(1)
    V, T, B = owner.CONFIG['vocab'], 32768, 16
    for xs in ([np.array([], np.int64)], [np.array([0, V-1, 1, 1])]*3):
        assert np.array_equal(active_rows(xs,V), np.unique(np.concatenate(xs)))
    toks = np.memmap('/data/train/tokens.bin', mode='r', dtype=np.uint32)
    n = len(toks)//T
    rng = np.random.default_rng(42)
    a = int(rng.integers(1,n))
    while math.gcd(a,n) != 1:
        a = int(rng.integers(1,n))
    b = int(rng.integers(0,n))
    times = [[],[]]; inner = [[],[]]; counts = []
    for step in range(34):
        starts = [((a*((step*B+j)%n)+b)%n)*T for j in range(B)]
        # Touch the same pages in both arms (this is not cold storage latency).
        for start in starts:
            toks[start:start+T].sum(dtype=np.uint64)
        expected = None
        for arm in (step%2,1-step%2):
            start_time = time.perf_counter()
            windows = [np.asarray(toks[p:p+T], dtype=np.int64) for p in starts]
            rank = step%8
            ids = torch.from_numpy(np.stack(windows[2*rank:2*rank+2]))
            t0 = time.perf_counter()
            values = active_rows(windows,V) if arm else np.unique(np.concatenate(windows))
            uniq = torch.from_numpy(values)
            mid = time.perf_counter()
            cu, mx = owner.doc_boundaries(ids)
            res = ids.flatten(), cu, mx, uniq
            end = time.perf_counter()
            if expected is not None:
                assert all(torch.equal(x,y) and x.dtype==y.dtype if isinstance(x,torch.Tensor) else x==y for x,y in zip(expected,res))
                counts.append(uniq.numel())
            expected = res
            if step>=2:
                times[arm].append(end-start_time); inner[arm].append(mid-t0)
    print('34 paired batches exact; active row range:',min(counts),max(counts))
    for name, t in [('assembly',times),('row selection',inner)]:
        print(name, 'median ms:',*[round(statistics.median(v)*1e3,3) for v in t],
              'median paired ratio:',statistics.median(x/y for x,y in zip(*t)),
              'wins:',sum(x>y for x,y in zip(*t)),'of',len(t[0]))


if __name__=='__main__':run()
