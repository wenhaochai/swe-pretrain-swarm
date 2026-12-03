"""Verify archived controls per repo and print pooled paired differences."""
import hashlib,json,math,sys
from pathlib import Path
p=Path(__file__).resolve().parent; sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest(); prev=Path('/workspace/rescal-temp46/results.json'); old=json.loads(prev.read_bytes()); r=json.loads((p/'result.json').read_bytes()); assert not sys.flags.optimize and sha(prev)==r['reference_sha'] and sha(p/'run.py')==r['source_sha']
assert r['repos']==old['repos'] and r['fit_sha']==old['fit']['selection_sha256'] and r['check_sha']==old['check']['selection_sha256']; assert r['fit_mean']==9785/22673 and 0<r['constant']<1
ab,nt=[sum(v[k] for v in r['repos'].values()) for k in ('arg_bytes','nonarg_tokens')]; assert (ab,nt)==(5743,7466); assert r['models'].keys()==old['models'].keys()
for seed,byrepo in r['models'].items():
    assert byrepo.keys()==r['repos'].keys()
    for k,s in byrepo.items():
        assert set(s)=={'raw','full','constant','token'} and all(len(v)==2 and all(math.isfinite(q) and q>0 for q in v) for v in s.values())
        for arm,ref in [('raw','raw'),('full','residual')]:
            for i,z in enumerate(('arg_bits','nonarg_bits')): assert abs(s[arm][i]-old['models'][seed]['scores'][k][ref][z])<1e-7
    for arm,ref in [('full','raw'),('constant','raw'),('token','raw'),('token','constant'),('token','full')]:
        d=[[v[arm][i]-v[ref][i] for v in byrepo.values()] for i in (0,1)]
        print(seed,arm,'minus',ref,round(sum(d[0])/ab,6),round(sum(d[1])/nt,6),'wins',*[sum(a<0 for a in v) for v in d], 'total bits',round(sum(map(sum,d)),3))
print('Gate averages:',r['constant'],r['mean_gate_check'])
