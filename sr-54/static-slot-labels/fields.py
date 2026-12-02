"""Verify direct writes including wrap columns; check the threaded call path."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'recipe'))
import train
spec = importlib.util.spec_from_file_location('input_only', HERE.parent/'static-slot-input/recipe/train.py')
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)


def main():
    rng = np.random.default_rng(5450); cases = 0
    for t in (1, 2, 17, 16384, 32768):
        for b in (1, 3):
            for stride in (1, 2):
                ids = rng.integers(0, 33, (b, t*stride))[:, ::stride]
                cats = rng.integers(0, 10, (b, t*stride), dtype=np.uint8)[:, ::stride]
                elig = rng.integers(0, 2, (b, t*stride), dtype=np.uint8).astype(bool)[:, ::stride]
                for eos in (0, 1, 99):
                    ref = base.build_dense_targets(ids, cats, elig, eos)
                    out = [np.full(a.shape, 1, dtype=a.dtype) for a in ref]
                    train.fill_targets(ids, cats, elig, eos, *out)
                    assert all(a.tobytes() == b.tobytes() for a, b in zip(ref, out)); cases += 1
    called = []; fill = train.fill_targets
    def observed(*a):
        called.append(1); return fill(*a)
    train.fill_targets = observed
    for t in (16384, 32768):
        n = t * 9; tokens = rng.integers(0, 1024, n, dtype=np.uint16); cats = rng.integers(0, 10, n, dtype=np.uint8)
        bins = [[(i, i*t, (i+1)*t-i, 0)] for i in range(9)]
        def pack(t, ep): return bins, [0, len(bins)], np.arange(len(bins), dtype=np.float64)
        for rank in (0, 7):
            loaders = [m.StageLoader(tokens, cats, t, 16, rank, 8, 541, 0, 1, 64, {}, pack, autostart=False) for m in (base, train)]
            try:
                for ld in loaders: ld.start()
                for _ in range(12):
                    a, b = [ld.next(torch.device('cpu')) for ld in loaders]
                    assert len(a) == len(b) == 8
                    for x,y in zip(a,b):
                        if torch.is_tensor(x): assert x.shape == y.shape and x.dtype == y.dtype and torch.equal(x,y)
                        else: assert x == y
            finally:
                for ld in loaders: ld.stop()
    assert len(called) >= 48
    print(cases, 'edge cases; 48 matched 8-field batches on two ranks and contexts')


if __name__ == '__main__': main()
