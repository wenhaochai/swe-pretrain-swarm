"""Exercise the exact two built assembly/target functions on synthetic mixed bins."""
import ast
from pathlib import Path
import sys
import numpy as np


def api(d):
    tree = ast.parse((Path(d) / 'train.py').read_text())
    names = {'build_dense_targets', '_pad_tail_2048', 'assemble_and_tag_bin_fast'}
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    env = {'np': np}
    exec(compile(tree, 'train.py', 'exec'), env)
    return env['assemble_and_tag_bin_fast'], env['build_dense_targets']


base, variant = map(api, sys.argv[1:])
rng = np.random.default_rng(45)
added = 0
for n in range(2, 97):
    ids = rng.integers(5, 300, n + 16)
    tags = rng.integers(0, 9, n + 16, dtype=np.uint8)
    for sf in (0, 1, n // 2, n - 1):
        for i in (-1, 0):
            ids[3] = 2
            segs = [(1, 0, 4, 0), (i, 4, 4+n, sf)]
            A, B = [f(ids, tags, segs, n+12, 1, 2) for f, _ in (base, variant)]
            extra = np.zeros(n+12, bool)
            if i >= 0:
                sl = slice(4+(sf+1)//2, 4+sf)
                extra[sl] = np.isin(tags[sl], [6, 7])
            assert np.array_equal(A[0], B[0]) and np.array_equal(B[2], A[2] | extra)
            assert np.array_equal(A[1][~extra], B[1][~extra]) and np.array_equal(B[1][extra], tags[:n+12][extra])
            dense = [g(*(ar[None, :] for ar in trip), 2) for (_,g),trip in zip((base,variant),(A,B))]
            at, ac, av = dense[0]; bt, bc, bv = dense[1]
            assert np.array_equal(at, bt) and np.all(~av | bv)
            allowed = np.roll(extra, -1) & (B[0] != 2) & (bt != 2)
            allowed[-1] = False
            assert np.array_equal(bv & ~av, allowed)
            added += allowed.sum()
assert added > 0
print(f'Matched IDs, tag scope, shifted labels, EOS and padding; {added} additional valid synthetic targets.')
