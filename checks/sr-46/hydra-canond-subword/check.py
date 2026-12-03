"""Reconstruct Canon-D's subword contrasts and verify exact replay of the prior control."""
import hashlib
import json
import math
from pathlib import Path
import sys

path, reference = map(Path, sys.argv[1:]); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
r, ref = (json.loads(p.read_bytes()) for p in (path,reference))
assert r['seconds'] > 0 and r['reference_sha256'] == sha(reference)
assert r['source_sha256'] == sha(path.with_name('run.py'))
assert r['seeds'] == ref['seeds'] == [46211,46212]
assert r['per_repo_bytes'] == ref['per_repo_bytes'] and len(r['per_repo_bytes']) == 14
n = sum(r['per_repo_bytes']); assert n == 3924 and sum(r['per_repo_targets']) == 1562
for seed in r['seeds']:
    cell = r['runs'][str(seed)]; a,b = (cell[name] for name in ('hash','hash_canon'))
    assert a == ref['runs'][str(seed)]['4096']
    assert len(b['lag123_norms']) == 12 and all(math.isfinite(v) and v>0 for v in b['lag123_norms'].values())
    for v in (a,b):
        assert len(v['per_repo_bits']) == 14 and abs(sum(v['per_repo_bits'])/n - v['bpb']) < 1e-10
    diff = [x-y for x,y in zip(b['per_repo_bits'],a['per_repo_bits'])]; delta = sum(diff)/n
    assert abs(delta-cell['delta']) < 1e-10 and cell['wins'] == sum(v<0 for v in diff)
    print(seed, 'control', a['bpb'], 'Canon-D', b['bpb'], 'delta', delta, 'wins', cell['wins'])
