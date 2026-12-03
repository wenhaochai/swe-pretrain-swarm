"""Compare packing of identical source-token segments; no model or tokenizer fitting."""
import argparse
import bisect
import importlib.util
import json
from pathlib import Path

import numpy as np

ref = Path(__file__).resolve().parents[1] / 'data-v1-control15/recipe/train.py'
spec = importlib.util.spec_from_file_location('reference_train', ref)
stock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stock)


def tight(bins, T):
    full, short = [], []
    for row in bins:
        if len(row) == 1 and row[0][2] - row[0][1] == T:
            full.append(row)
        else:
            short.extend(row)
    packed, free = [], []
    for seg in sorted(short, key=lambda s: (s[1] - s[2], *s)):
        length = seg[2] - seg[1]
        pos = bisect.bisect_left(free, (length, -1))
        if pos == len(free):
            i, capacity = len(packed), T
            packed.append([])
        else:
            capacity, i = free.pop(pos)
        packed[i].append(seg)
        if capacity > length:
            bisect.insort(free, (capacity-length, i))
    return full + packed


def audit(offs, T, shards, hashes):
    before = after = used = 0
    for ids in shards:
        a = stock.build_eval_aligned_bins(offs, T, ids, sess_hashes=hashes)
        b = tight(a, T)
        flat = lambda bins: sorted(seg for row in bins for seg in row)
        segments = flat(a)
        assert segments == flat(b) and [s[0] for s in segments] == sorted(ids)
        full = lambda bins: [r for r in bins if len(r)==1 and r[0][2]-r[0][1]==T]
        assert full(a) == full(b)
        assert all(0 < sum(y-x for _,x,y,_ in r) <= T for r in b)
        before += len(a); after += len(b); used += sum(y-x for _,x,y,_ in segments)
    return dict(before=before, after=after, used=used, reduction=1-after/before,
                stock_fill=used/(before*T), tight_fill=used/(after*T))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('offsets', type=Path)
    offs = np.load(p.parse_args().offsets, mmap_mode='r', allow_pickle=False)
    for seed in (52,152):
        rng = np.random.default_rng(seed)
        shards = np.array_split(rng.permutation(len(offs)),16)
        hashes = rng.integers(0, 2**31, len(offs))
        for T in (8192,16384,32768):
            print(json.dumps(dict(seed=seed, T=T, **audit(offs,T,shards,hashes))), flush=True)
