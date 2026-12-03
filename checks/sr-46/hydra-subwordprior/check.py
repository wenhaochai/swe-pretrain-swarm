"""Audit pooled before/after CE for arguments and non-argument lexical targets separately."""
import hashlib
import json
from pathlib import Path
import sys

p, refpath=map(Path,sys.argv[1:]); sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
r,ref=[json.loads(f.read_bytes()) for f in (p,refpath)];assert r['seconds']>0 and r['strength']==.5 and r['smoothing']==1
assert r['source_sha256']==sha(p.with_name('run.py')) and r['reference_sha256']==sha(refpath) and r['seeds']==ref['seeds']
assert sum(r['per_repo_bytes'])==3924 and r['fit_lexical_tokens']>r['fit_arg_tokens']==64839
for seed in r['seeds']:
    c=r['runs'][str(seed)]; a,b=c['argument_bits']; assert max(abs(u-v) for u,v in zip(a,ref['runs'][str(seed)]['4096']['per_repo_bits']))<1e-9
    assert len(a)==len(b)==14 and max(abs(sum(bits)/3924-score) for bits,score in zip((a,b),c['arg_bpb']))<1e-10
    ds=[v-u for u,v in zip(a,b)];assert abs(sum(ds)/3924-c['delta'])<1e-10 and sum(d<0 for d in ds)==c['wins'];assert c['other_token_count']>0 and all(len(bits)==14 and abs(sum(bits)/c['other_token_count']-score)<1e-10 for bits,score in zip(c['other_bits'],c['other_bits_per_token']))
    print(seed,c['arg_bpb'],c['delta'],c['wins'],c['other_bits_per_token'],c['other_token_count'])
