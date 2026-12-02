"""Compare the two pinned CPU schedulers on original train offsets."""
import ast
import hashlib
import heapq
import itertools
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


def load(path, sha):
    data = Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha
    tree = ast.parse(data)
    names = {'compute_bin_costs', 'build_eval_aligned_bins', 'pack_epoch_sharded_bins', 'build_serpentine_workmatched_perm'}
    tree.body = [fn for fn in tree.body if getattr(fn, 'name', None) in names]
    assert len(tree.body) == len(names)
    env = dict(np=np, heapq=heapq, GoldenEpochResampler=object)
    exec(compile(tree, str(path), 'exec'), env)
    return env


a, b = [load(path, sha) for path, sha in zip(sys.argv[1:3], (
    'ba322c18b2342ff866a332da2f1b5101c4774ed3550342cdba0a417fb55c0a60',
    '52df4d0923b645ba1ac58a813e4a83e5cef320c29ed2ce28a67bfc6108f17d81'))]
windows = [1024, 2048, 4096, 8192, 2048, -1] * 2
for T, ws in itertools.product((1, 2047, 2048, 2049, 32768), (None, [], [-1], [0, 1, -1], windows)):
    bins = [[]] + [[(0, 111, 111 + k, 0)] for k in {1, T, max(1, T-1), min(T, 2048)}]
    if T > 1:
        bins.append([(0, 1, 2, 0), (1, 3, 3+T-1, 0)])
    assert a['compute_bin_costs'](bins, T, ws).tobytes() == b['compute_bin_costs'](bins, T, ws).tobytes()

off = np.load(sys.argv[3], allow_pickle=False)
rng = np.random.default_rng(53)
sh = rng.integers(16, size=len(off))
hv = rng.integers(2**63, size=len(off), dtype=np.uint64)
cells = []
for T in (16384, 32768):
    def pack(env, ep):
        return env['pack_epoch_sharded_bins'](off, T, sh, 16, None, hv, True, 128, ep, windows)

    bins, bounds, costs = pack(a, 0)
    def measure(label, full, ep):
        env = (a, a, b)[label]
        start = perf_counter()
        if full:
            bs, bd, cs = pack(env, ep)
            perm = env['build_serpentine_workmatched_perm'](bd, cs, 16, 2, 64, 53, ep)
        else:
            bs, bd, cs, perm = bins, bounds, env['compute_bin_costs'](bins, T, windows), np.empty(0)
        seconds = perf_counter() - start
        # Outside clock; pin not just alignment costs but the actual bins and row order.
        digests = tuple(hashlib.sha256(x).hexdigest() for x in (repr(bs).encode(), repr(bd).encode(), cs.tobytes(), perm.tobytes()))
        return seconds, digests

    for full in (False, True):
        rows = []
        for ep, order in enumerate(itertools.permutations(range(3))):
            times = [0.] * 3
            checks = []
            for label in order:
                times[label], digest = measure(label, full, ep)
                checks.append(digest)
            assert len(set(checks)) == 1
            rows.append(times)
        sums = np.sum(rows, axis=0)
        cells.append(dict(T=T, full=full, bins=len(bins), seconds=rows, B_A=sums[2]/sums[0], A2_A=sums[1]/sums[0], wins=sum(r[2]<min(r[:2]) for r in rows)))
print(json.dumps(cells, indent=2))
