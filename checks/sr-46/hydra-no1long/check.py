"""Dense exact-rational prefix oracle and checks on the aggregate only."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib, json, math, os, runpy, sys

assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
cpu=os.sched_getaffinity(0); assert len(cpu)==1 and not cpu & {25,29}
root=Path(__file__).resolve().parent
scores=runpy.run_path(str(root/'model.py'))['scores']
v=4; eos=3

def close(x,y): return math.isclose(x,y,rel_tol=2e-13,abs_tol=2e-15)

def oracle(row):
    # Reconstruct all continuations from visible input substrings (no scoring labels).
    h=row[next((i+1 for i in reversed(range(len(row))) if row[i]==eos),0):]
    p=[(h.count(y)+F(1,v))/(len(h)+1) for y in range(v)]
    fields=[]; raw=[]
    for orders in ((1,2,4,8),(2,4,8)):
        q=p[:]; a=F(1); seen=set(); has_context=False
        for k in orders:
            succ=[h[i] for i in range(k,len(h)) if h[i-k:i]==h[-k:]]
            has_context |= bool(succ); seen.update(succ)
            q=[(succ.count(y)+4*t)/(len(succ)+4) for y,t in enumerate(q)]
            a*=F(4,4+len(succ))
        raw.append(a); w=max(a,F(1,5)); scale=(1-w)/(1-a) if a!=1 else 1
        dist=[t+scale*(u-t) for t,u in zip(p,q)]
        assert sum(dist)==sum(p)==1 and min(dist)>0
        assert all((val==w*p[y])==(y not in seen) for y,val in enumerate(dist))
        fields.append([(val,w,y not in seen) for y,val in enumerate(dist)])
    # Choose deliberately inconsistent earlier labels; include an unseen candidate and EOS.
    for y in range(v):
        got=list(scores(row,[(x+y+1)%v for x in row[:-1]]+[y],eos,v))[-1]
        want=(*fields[0][y],*fields[1][y],has_context)
        assert all(close(a,b) for a,b in zip(got,want,strict=True)),(row,y,got,want)
    return raw

queries=0
for n in range(1,8):
    for row in product((0,1,eos),repeat=n): oracle(row); queries+=v
for row in [(1,0)*16+(2,1), (0,1,2)*16+(0,1), (0,1)*14+(eos,1,0), (1,)*38]:
    for end in range(1,len(row)+1): oracle(row[:end]); queries+=v
assert oracle((1,0)*16+(2,1))[0]==F(1,5)
# Exactly 16 completed occurrences of (0,1), without a longer matching context.
assert oracle((0,1,2)*16+(2,2,0,1))[1]==F(1,5)
queries+=2*v
print(f'Dense normalization, floor and causal prefix checks passed ({queries} paired queries).')
if sys.argv[1:]==['--oracle-only']: sys.exit(0)

data=json.loads((root/'aggregate.json').read_bytes()); assert data['sessions']==24 and data['windows']==50
for name,h in data['source_sha'].items(): assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
path=Path('/workspace/hydra-histlong46/aggregate.json'); assert hashlib.sha256(path.read_bytes()).hexdigest()==data['reference_sha']; old=json.loads(path.read_bytes())
for key in ('arg','other'):
    r=data[key]; den=r['denominator']; n=r['targets']; assert den==old[key]['denominator'] and n==old[key]['targets']
    assert abs(r['bits']['full']-old[key]['bits']['capped'])<1e-6 and sum(r['wtl'])==24
    for arm in ('full','no1'):
        f=r['floor'][arm]; assert 0<f['targets']<=n and 0<=f['bits_per_zero_target']<=math.log2(5)
        assert close(f['bits_per_zero_target']*f['targets'],f['bits']) and close(f['full_rate']*den,f['bits']) and close(r['bits'][arm]/den,r['rates'][arm])
    delta=r['bits']['no1']-r['bits']['full']; assert close(r['delta_rate']*den,delta)
    assert r['floor']['full']['targets']<=r['floor']['no1']['targets']==r['split']['target_support2plus']['absent']['targets']
    assert r['split']['context2plus']['absent']['targets']<=r['floor']['no1']['targets']
    for cells in r['split'].values():
        assert sum(c['targets'] for c in cells.values())==n
        assert abs(sum(c['delta_bits'] for c in cells.values())-delta)<1e-6
        assert all(close(c['delta_rate']*den,c['delta_bits']) for c in cells.values())
print('Denominators, historical cap80 bits, paired record, floors and delta partitions reconciled.')
