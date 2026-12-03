"""Compare frozen gate arms against the archived baseline on 12 other training repos."""
from pathlib import Path
import json,math,hashlib,sys
root=Path(__file__).resolve().parent; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); prev=Path('/workspace/rescal-transfer46/results.json'); r=json.loads((root/'transfer.json').read_bytes()); old=json.loads(prev.read_bytes()); assert not sys.flags.optimize and sha(prev)==r['baseline_sha'] and sha(root/'transfer.py')==r['source_sha']
assert len(r['repos'])==len(old['repos'])==12; keys=('arg_bits','nonarg_bits'); names=old['pooled'].keys(); den=[sum(z['den'][k] for z in r['repos']) for k in ('arg_bytes','nonarg_tokens')]; assert den==[12188,14287]
for z,o in zip(r['repos'],old['repos']):
    assert z['repo']==o['repo'] and z['den']==o['den'] and z['scores'].keys()==names
    for name,s in z['scores'].items():
        assert set(s)=={'raw','full','constant','token'} and all(len(v)==2 and all(math.isfinite(q) and q>0 for q in v) for v in s.values())
        for arm,ref in [('raw','raw'),('full','residual')]:
            for i,k in enumerate(keys): assert abs(s[arm][i]-o['scores'][name][ref][k])<1e-7
for name in names:
    for arm,ref in [('full','raw'),('constant','raw'),('token','raw'),('token','constant'),('token','full')]:
        d=[[s['scores'][name][arm][i]-s['scores'][name][ref][i] for s in r['repos']] for i in (0,1)]
        print(name,arm,'minus',ref,*(round(sum(v)/n,6) for v,n in zip(d,den)), 'wins',*[sum(x<0 for x in v) for v in d],'total bits',round(sum(map(sum,d)),3))
