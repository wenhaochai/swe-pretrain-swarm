"""Independent exact dense oracle from visible substrings, plus artifact checks."""
from fractions import Fraction as F
from itertools import product, combinations
import hashlib, json, math, os, runpy, sys
from pathlib import Path

root=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert len(os.sched_getaffinity(0))==1 and not os.sched_getaffinity(0)&{25,29}
scores=runpy.run_path(str(root/'model.py'))['scores']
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
    # Cap via interpolation between dense p and q, not the sparse recurrence.
    a=max(weight,F(1,5)); scale=(1-a)/(1-weight) if weight<1 else one
    add=[t+scale*(u-t) for t,u in zip(p,q)]; r=[u/a-t for t,u in zip(p,add)]
    unnorm=[t*(1+v) for t,v in zip(p,r)]; z=sum(unnorm); tilt=[u/z for u in unnorm]
    assert all(sum(dist)==1 and min(dist)>=0 for dist in (p,q,add,tilt))
    assert min(r)>=0 and sum(r)==(1-a)/a and 1<=z<=5
    for y in range(V):
        queries=[(i+y+1)%V for i in range(len(row)-1)]+[y]
        got=list(scores(row,queries,EOS,V))[-1]
        assert all(close(s,t) for s,t in zip(got,(p[y],add[y],tilt[y],z,1+r[y]),strict=True))
        # Recompute the entire normalizer for the oracle base (R stays fixed).
        delta=[F(t==y) for t in range(V)]; mass=[t*(1+v) for t,v in zip(delta,r)]
        assert mass[y]/sum(mass)==1 and sum(mass)==1+r[y]
        assert close(-math.log2(float(tilt[y]/p[y])),math.log2(float(z))-math.log2(float(1+r[y])))
    return weight

queries=0
for n in range(1,8):
    for row in product((0,1,EOS),repeat=n): oracle(row); queries+=V
threshold=(0,1)*16+(2,0); assert oracle(threshold)==F(1,5); queries+=V
for row in [(0,1,2)*10,(1,)*35,(0,1)*10+(EOS,0,1,2),(EOS,)*20]:
    for end in range(1,len(row)+1): oracle(row[:end]); queries+=V
print(f'Passed {queries} dense exact queries, including point-mass oracle.')

def aggregate():
    hist=Path('/workspace/hydra-histlong46/aggregate.json'); assert hashlib.sha256(hist.read_bytes()).hexdigest()=='3bdebe041be3fb1c72cb0e6cefe7026904465963a796e147b733c9afd0d6bc86'
    prev=json.loads(hist.read_bytes()); data=json.loads((root/'aggregate.json').read_bytes())
    assert (data['sessions'],data['windows'],data['vocab'])==(24,50,14592)
    assert 0<=data['max_abs_session_replay_bits']<1e-6
    for f in ('run.py','model.py'): assert data['source_sha'][f]==hashlib.sha256((root/f).read_bytes()).hexdigest()
    for k in ('arg','other'):
        r=data[k]; old=prev[k]; bits=r['bits']; den=r['denominator']; w=data['wins_ties_losses'][k]
        assert den==old['denominator'] and r['targets']==old['targets']
        for field in bits: assert close(r['rate'][field],bits[field]/den)
        for cur,past in [('raw','unigram'),('additive','capped')]: assert abs(bits[cur]-old['bits'][past])<1e-6
        assert all(0<=bits[key]<=r['targets']*math.log2(5) for key in ('normalization_cost','true_target_bonus'))
        assert abs(bits['tilt']-bits['raw']-bits['normalization_cost']+bits['true_target_bonus'])<1e-6
        assert set(w)=={f'{b} vs {a}' for a,b in combinations(('raw','additive','tilt'),2)}
        assert all(len(x)==3 and sum(x)==24 and all(type(i)==int and i>=0 for i in x) for x in w.values())
        assert w['additive vs raw']==prev['wins_ties_losses'][k]['capped vs unigram']
    print('Passed historical controls, rates, decomposition, W/T/L totals and source checks.')

if sys.argv[1:]!=['--oracle-only']: aggregate()
