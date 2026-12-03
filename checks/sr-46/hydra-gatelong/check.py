"""Exact dense prefix oracle (no streaming tables) and anonymous artifact checks."""
from fractions import Fraction as F
from itertools import product, combinations
import hashlib, json, math, os, runpy, sys
from pathlib import Path

root=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert os.sched_getaffinity(0)=={28}
model=runpy.run_path(str(root/'model.py')); scores=model['scores']; gate=model['gate']
V=4; EOS=3; one=F(1)

def close(a,b): return math.isclose(a,b,rel_tol=3e-13,abs_tol=1e-15)

def oracle(row):
    start=max((i+1 for i,t in enumerate(row) if t==EOS),default=0); h=row[start:]
    p=[(h.count(t)+one/V)/(len(h)+1) for t in range(V)]
    q=p.copy(); weight=one
    for k in (1,2,4,8):
        hist=[h[i] for i in range(k,len(h)) if h[i-k:i]==h[-k:]]
        weight*=F(4,4+len(hist))
        q=[(hist.count(t)+4*val)/(len(hist)+4) for t,val in enumerate(q)]
    a=max(weight,F(1,5)); scale=(1-a)/(1-weight) if weight<1 else one
    add=[t+scale*(u-t) for t,u in zip(p,q)]; b=[u-a*t for t,u in zip(p,add)]
    unnorm=[t*(1+v/a) for t,v in zip(p,b)]; tilt=[u/sum(unnorm) for u in unnorm]
    m=max(p); eff=(1-m)*(1-a)
    gated=[(1-eff)*t+(1-m)*v for t,v in zip(p,b)]
    assert all(sum(dist)==1 and min(dist)>=0 for dist in (p,add,tilt,gated))
    assert min(b)>=0 and sum(b)==1-a
    for y in range(V):
        queries=[(i+y+1)%V for i in range(len(row)-1)]+[y]
        got=list(scores(row,queries,EOS,V))[-1]
        assert all(close(s,t) for s,t in zip(got,(p[y],add[y],tilt[y],gated[y],1-a,eff,m),strict=True))
        # Reuse this prefix's B and A, not its empirical gate, for an oracle base.
        delta=[F(t==y) for t in range(V)]; oracle_add=[a*t+v for t,v in zip(delta,b)]
        assert [gate(t,u,max(delta)) for t,u in zip(delta,oracle_add)]==delta
    return weight

queries=0
for n in range(1,8):
    for row in product((0,1,EOS),repeat=n): oracle(row); queries+=V
threshold=(0,1)*16+(2,0); assert oracle(threshold)==F(1,5); queries+=V
for row in [(0,1,2)*10,(1,)*35,(0,1)*10+(EOS,0,1,2),(EOS,)*20,(0,)*12+(1,2)*8+(1,1,1)*4]:
    for end in range(1,len(row)+1): oracle(row[:end]); queries+=V
print(f'Passed {queries} dense prefix queries and point-mass oracle comparisons.')

def aggregate():
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    arch=Path('/workspace/hydra-tiltlong46/aggregate.json')
    assert sha(arch)=='d77ac2e3e5f411f053dc4fb567e8d79cdad8b53433de8d76c8c6810e429914bb'
    prev=json.loads(arch.read_bytes()); data=json.loads((root/'aggregate.json').read_bytes())
    assert (data['sessions'],data['windows'],data['vocab'])==(24,50,14592)
    assert 0<=data['max_abs_session_replay_bits']<1e-6
    for f in ('run.py','model.py'): assert data['source_sha'][f]==sha(root/f)
    names=('raw','additive','tilt','gate')
    for k in ('arg','other'):
        r=data[k]; old=prev[k]; bits=r['bits']; den=r['denominator']; w=data['wins_ties_losses'][k]
        assert den==old['denominator'] and r['targets']==old['targets']
        for field in names: assert bits[field]>=0 and close(r['rate'][field],bits[field]/den)
        for m in names[:3]: assert abs(bits[m]-old['bits'][m])<1e-6
        means=r['mean_history_mass_per_target']
        for m in ('additive','gate'): assert close(means[m],r['history_mass_sum'][m]/r['targets'])
        assert 0<=means['gate']<=means['additive']<=.8
        assert set(w)=={f'{b} vs {a}' for a,b in combinations(names,2)}
        assert all(len(x)==3 and sum(x)==24 and all(type(i)==int and i>=0 for i in x) for x in w.values())
        assert all(w[m]==v for m,v in prev['wins_ties_losses'][k].items())
    print('Passed archived controls, denominators, mass means, W/T/L totals and source checks.')

if sys.argv[1:]!=['--oracle-only']: aggregate()
