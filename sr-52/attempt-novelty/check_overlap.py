"""Check argument-span membership, exact collisions and parent PPS mass on synthetic fixtures."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
from action_overlap import _gram_rows, secondary_weights
from train import compute_selection_plan

rng = np.random.default_rng(3)
for n in range(90):
    x = rng.integers(0, 65536, n, dtype=np.uint16)
    c = rng.integers(0, 3, n) + 5
    for k in (1, 2, 4, 16):
        expect = [x[j:j+k].tobytes() for j in range(n-k+1) if np.all(c[j:j+k] >= 6)]
        assert [s.tobytes() for s in _gram_rows(x, c, k)] == expect
        assert len(_gram_rows(x, c, k, 5)) == min(5, len(expect))

n, length = 7, 32
x = np.tile(np.arange(length, dtype='u2'), n)
c = np.full(len(x), 6)
x[64:96] += 10000
c[96:128] = 0
includes = {'a': [0, 1, 2, 3], 'b': [4], 'c': [5]}
primary = np.array([1, 0, 0, 0, 1, 1, 0], dtype=bool)
offs = np.arange(len(x)).reshape(n, length)[:, [0, -1]] + [0, 1]
w, stats = secondary_weights(x, c, offs, includes, primary, .22)
assert np.allclose(w, [1., .22, .61, .22, 1., 1., .22])
assert stats['n_secondary_scored'] == 2
args = dict(offs=offs, meta=(np.ones(n), ['r']*n, list('aaaabca')), prompt_hashes=np.arange(n), holdout_set={6}, T=32, one_win_per_sess=True, tier_a_frac=.5, repo_alpha=.5, res0_rel=.16, dup_rel=.22)
p0, _, s0 = compute_selection_plan(**args)
p1, _, s1 = compute_selection_plan(**args, toks=x, cats=c)
assert p0[-1] == p1[-1] == 0
assert p1[2] > p0[2]
assert abs(p0.sum() - p1.sum()) < 1e-5
# No reading of reserved tokens for either the primary reference or the queries.
x[-length:] += 500
c[-length:] = 0
assert np.array_equal(compute_selection_plan(**args, toks=x, cats=c)[0], p1)
print('exact gram and boundary checks passed; expected session mass', p0.sum(), p1.sum(), 'novel secondary p', p0[2], p1[2])
