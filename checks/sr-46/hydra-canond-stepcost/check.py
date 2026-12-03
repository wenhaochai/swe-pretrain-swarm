"""Verify per-repository sums and replay; print loss with hypothetical step budgets."""
import hashlib
import json
from pathlib import Path
import sys

p, refpath = map(Path,sys.argv[1:]); sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
r, ref=[json.loads(f.read_bytes()) for f in (p,refpath)]
assert r['source_sha256']==sha(p.with_name('run.py')) and r['reference_sha256']==sha(refpath)
assert r['seconds']>0 and r['eval_steps']==[28,30,31,32] and r['seeds']==[46211,46212]
assert r['per_repo_bytes']==ref['per_repo_bytes'] and sum(r['per_repo_bytes'])==3924 and sum(r['per_repo_targets'])==1562
for seed in r['seeds']:
    orig=ref['runs'][str(seed)];c=r['runs'][str(seed)];assert c['32']['per_repo_bits']==orig['hash_canon']['per_repo_bits']
    for step in r['eval_steps']:
        v=c[str(step)];bits=v['per_repo_bits']; assert len(bits)==14 and abs(sum(bits)/3924-v['bpb'])<1e-10
        ds=[x-y for x,y in zip(bits,orig['hash']['per_repo_bits'])];assert abs(sum(ds)/3924-v['delta_vs_hash32'])<1e-10 and sum(d<0 for d in ds)==v['wins']
        print(seed,step,v['bpb'],v['delta_vs_hash32'],v['wins'])
