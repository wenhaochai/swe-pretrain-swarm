"""Check exact historical baselines before reporting marginal-vs-residual gains."""
from pathlib import Path
import hashlib,json,math,sys
root=Path(__file__).resolve().parent;parent=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();r=json.loads((root/'results.json').read_bytes());old=json.loads(parent.read_bytes())
assert r['reference_sha']==sha(parent) and r['source_sha']==sha(root/'run.py') and r['parent_sha']==old['script_sha256']
assert r['seconds']>0 and r['check']==old['check'] and r['fit']==old['fit'] and set(r['models'])==set(old['models']) and len(r['models'])==2
c=r['check']['counts']['total'];a,n=c['arg_bytes'],c['nonarg_tokens'];assert (a,n)==(5743,7466)
for name,s in r['models'].items():
    assert {s['checkpoint_sha'],s['other_checkpoint_sha']}=={z['checkpoint_sha256'] for z in old['models'].values()};assert s['checkpoint_sha']==old['models'][name]['checkpoint_sha256'];bits=s['bits'];assert set(bits)=={'raw','matched_prior','full_prior','own','swapped'}
    for k,h in [('raw','raw'),('full_prior','prior'),('own','residual')]:
        v=old['models'][name]['scores']['total'][h];assert all(abs(b-v[m])<1e-7 for b,m in zip(bits[k],('arg_bits','nonarg_bits')))
    for k,(x,y) in bits.items():assert x>0 and y>0 and math.isfinite(x+y); print(name,k,x/a,y/n)
    for l,k in [('own','matched_prior'),('matched_prior','full_prior'),('own','swapped')]:print(name,l,'minus',k,(bits[l][0]-bits[k][0])/a,(bits[l][1]-bits[k][1])/n)
