"""Test the controlled contrast, including held-out data isolation."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
from train import compute_selection_plan

n, length = 8, 32
x = np.tile(np.arange(length, dtype='u2'), n)
c = np.full(len(x), 6)
x[2*length:3*length] += 4096
c[3*length:4*length] = 0
offs = np.arange(n*length).reshape(n, length)[:, [0,-1]] + [0,1]
args = dict(offs=offs, meta=(np.ones(n), ['r']*n, list('aaaabcda')), prompt_hashes=np.arange(n), holdout_set={7}, T=32, one_win_per_sess=True, tier_a_frac=.5, repo_alpha=.5, res0_rel=.16, dup_rel=.22)
# For the eligible secondaries the raw weights are .22, .61, .22.
# The last session shares their metadata but must not enter the mean.
p, _, stats = compute_selection_plan(**args, toks=x, cats=c)
mean = (.22+.61+.22)/3
ref, _, _ = compute_selection_plan(**dict(args, dup_rel=mean))
np.testing.assert_allclose(p, ref, atol=1e-7, rtol=0)
assert np.all(p[1:4] == p[1]) and p[-1] == 0
assert stats['n_secondary_scored'] == 2
assert abs(stats['constant_secondary_weight'] - mean) < 1e-12
x[-length:] += 8192
np.testing.assert_array_equal(p, compute_selection_plan(**args, toks=x, cats=c)[0])
none = dict(args, meta=(np.ones(n), ['r']*n, list('abcdefgh')))
a, _, no_dup = compute_selection_plan(**none, toks=x, cats=c)
b, _, _ = compute_selection_plan(**none)
np.testing.assert_array_equal(a, b)
assert 'constant_secondary_weight' not in no_dup
print('constant weight',mean,'matches equivalent baseline exactly; reserved and empty-group checks passed')
