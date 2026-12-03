"""Dense distribution oracle from visible substrings, then validate aggregate accounting."""
from fractions import Fraction as F
from itertools import product
import hashlib, json, math, os, runpy, sys
from pathlib import Path

root=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert len(os.sched_getaffinity(0))==1 and not os.sched_getaffinity(0)&{25,29}
scores=runpy.run_path(str(root/'model.py'))['scores']
v=4; eos=3

def close(x,y):
    return math.isclose(x,y,rel_tol=3e-13,abs_tol=1e-15)

def oracle(row):
    h=row[next((i+1 for i in reversed(range(len(row))) if row[i]==eos),0):]
    p=[(h.count(y)+F(1,v))/(len(h)+1) for y in range(v)]; q=p.copy(); weight=F(1)
    for k in (1,2,4,8):
        successors=[h[i] for i in range(k,len(h)) if h[i-k:i]==h[-k:]]
        d=len(successors)+4; weight*=F(4,d)
        q=[(successors.count(y)+4*t)/d for y,t in enumerate(q)]
    b=[u-weight*t for u,t in zip(q,p)]; active=weight<F(1,5)
    # Equivalent linear move from p towards q up to 80% total historical mass.
    scale=F(4,5)/(1-weight) if active else 1
    cap=[t+scale*(u-t) for u,t in zip(q,p)]
    assert all(sum(dist)==1 for dist in (p,q,cap)) and sum(b)==1-weight
    for y in range(v):
        *fields,flag=list(scores(row,[(i+y+1)%v for i in range(len(row)-1)]+[y],eos,v))[-1]
        assert flag==active and all(close(s,t) for s,t in zip(fields,(p[y],q[y],cap[y],weight,b[y]),strict=True))
    return weight

queries=0
for n in range(1,8):
    for row in product((0,1,eos),repeat=n):
        oracle(row); queries+=v
# Exercise order eight, EOS reset, unseen queries, and exact threshold (16 old order-one hits only).
# Make the final two-symbol context novel by using the unseen predecessor 2.
threshold=(0,1)*16+(2,0)
assert oracle(threshold)==F(1,5); queries+=v
for row in [(0,1,2)*10,(1,)*35,(0,1)*10+(eos,0,1,2),(eos,)*20]:
    for end in range(1,len(row)+1): oracle(row[:end]); queries+=v
print('Normalized dense exhaustive oracle plus directed prefixes passed:',queries,'target queries.')

def check_aggregate():
    data=json.loads((root/'aggregate.json').read_bytes()); assert data['sessions']==24 and data['windows']==50 and data['vocab']==14592
    for f in ('run.py','model.py'): assert data['source_sha'][f]==hashlib.sha256((root/f).read_bytes()).hexdigest()
    assert 0<=data['max_abs_replay_error_bits']<1e-6
    old=json.loads(Path('/workspace/hydra-twolong46/countbase.json').read_bytes())['docs']
    for i,(key,denkey) in enumerate((('arg','arg_bytes'),('other','other_targets'))):
        r=data[key]; den=r['denominator']; bits=r['bits']; assert den==sum(x[denkey] for x in old)
        for name,idx,col in [('unigram',0,0),('latest',0,1),('uncapped',1,0)]:
            assert close(bits[name],sum(d['bits'][i][idx][col] for d in old))
        assert 0<r['zero_B']<r['active']<=r['targets'] and r['zero_B']+r['positive_B']==r['active']
        for name,x in bits.items(): assert close(r['rate'][name],x/den)
        dz=r['active_zero_delta_bits']; dp=r['active_positive_delta_bits']; floor=r['active_zero_floor_bits']
        assert close(floor['capped'],r['zero_B']*math.log2(5)) and close(dz,floor['capped']-floor['uncapped']) and dz<0
        assert math.isclose(dz+dp,bits['capped']-bits['uncapped'],abs_tol=1e-7)
        wins=data['wins_ties_losses'][key]; assert len(wins)==6 and all(sum(w)==24 for w in wins.values())
    print('Aggregate replay, counts, losses, decomposition and floor identities passed.')

if sys.argv[1:]!=['--oracle-only']: check_aggregate()
