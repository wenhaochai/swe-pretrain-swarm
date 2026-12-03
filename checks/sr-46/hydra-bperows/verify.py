"""Verify stored per-repo bit totals, source, denominator and completion marker."""
import hashlib
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
d = json.loads(path.read_bytes())
assert d['source_sha256'] == hashlib.sha256(path.with_name('run.py').read_bytes()).hexdigest()
assert d['seconds'] > 0 and d['seeds'] == [46211,46212] and d['fit_windows'] == 1469
assert len(d['per_repo_bytes']) == 14 and min(d['per_repo_bytes']) > 0
n = sum(d['per_repo_bytes']); assert n == 3924 and sum(d['per_repo_targets']) == 1562
for seed in d['seeds']:
    c = d['runs'][str(seed)]
    for k in ('4096','6144'):
        v = c[k]; assert len(v['per_repo_bits']) == 14 and abs(sum(v['per_repo_bits']) / n - v['bpb']) < 1e-10
    diffs = [x-y for x,y in zip(c['6144']['per_repo_bits'], c['4096']['per_repo_bits'])]
    assert abs(sum(diffs)/n-c['delta']) < 1e-10 and sum(x<0 for x in diffs) == c['wins']
    print(seed, c['4096']['bpb'], c['6144']['bpb'], c['delta'], c['wins'])
