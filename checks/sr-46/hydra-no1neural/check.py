"""Independent prefix oracle and fail-closed check of paired aggregate records."""
import ast
import collections
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
root = Path(__file__).resolve().parent
old = Path('/workspace/hydra-histneural46')
source = (root/'run.py').read_bytes()
sha = lambda b: hashlib.sha256(b).hexdigest()
refs = {46211:'371911f176acbc1392f51707d8c6729a8f0828165c2222e0bc8812b0f631accb',
        46212:'b1b8da0d1a8d2d9f08cc4aafcd065b66bf9996c538f1c37c0adeddedd737fcc8'}
ages = ('96','256'); arms = ('cap80','no1_cap80'); fields = ('arg_bits','other_bits')
metrics = ('changed_p','changed_p_gt_1em12','hist_full','hist_no1','cap_full','cap_no1','cap_full_only','cap_no1_only')

def oracle():
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='hist_rows']
    env = {'collections':collections}; exec(compile(tree, str(root/'run.py'), 'exec'), env)
    rows = env['hist_rows']; eos = -1; vocab = range(4); p = [Fraction(i+1,10) for i in vocab]
    xs = [1,0,1,2,0,1,2,0,1,3]*5 + [eos,1,2,0,eos,eos] + [1,2]*11
    for orders in ((1,2,4,8),(2,4,8)):
        # 16 different successors after the shortest suffix: exactly .8 empirical mass.
        key = [0]*orders[0]; edge = [x for i in range(1,17) for x in (*key,i)] + key
        assert list(rows(edge, [1]*len(edge), eos, orders))[-1] == (.2,.05,False)
        by_y = [list(rows(xs, [y]*len(xs), eos, orders)) for y in vocab]
        prefix=[]; flags=set()
        for j,x in enumerate(xs):
            prefix = [] if x==eos else prefix+[x]
            q=list(p); a=Fraction(1)
            for k in orders:
                hits=collections.Counter(prefix[t] for t in range(k,len(prefix)) if prefix[t-k:t]==prefix[-k:])
                d=sum(hits.values()); q=[(hits[y]+4*q[y])/(d+4) for y in vocab]; a*=Fraction(4,d+4)
            assert sum(q)==1
            for y in vocab:
                A,B,cap=by_y[y][j]; assert A==float(a) and cap==(a<Fraction(1,5))
                assert math.isclose(B,float(q[y]-a*p[y]),rel_tol=1e-14)
            flags.add(cap)
        assert flags=={False,True}

oracle()
if sys.argv[1:]==['--synthetic']:
    print('PASS: both suffix lists agree with prefix oracle, EOS reset and exact threshold.'); sys.exit()
assert len(sys.argv)==1
shared={}; total_replay=0
for seed, digest in refs.items():
    prior=(old/f'{seed}.json').read_bytes(); assert sha(prior)==digest
    ref=json.loads(prior); r=json.loads((root/f'{seed}.json').read_bytes()); d=r['denominators']
    assert set(r)==(set(ref)-{'cap_activated'})|{'stats'}
    for key in ('stage_sha256','vocab','seeds','steps','batch','train_context','fit_windows','seed','cpu','denominators','selection'):
        assert r[key]==ref[key],key
    assert (r['source_sha256'],r['history_sha'])==(sha(source),digest)
    assert 0<r['seconds']<=1800 and tuple(r['arms'])==arms and set(r['runs'])==set(r['stats'])==set(ages)
    print(f"Seed {seed} on CPU {r['cpu']} ({r['seconds']:.1f}s). Deltas no1 minus full; W/T/L favors lower bits.")
    for age in ages:
        z=r['runs'][age]; st=r['stats'][age]; assert set(z)==set(arms) and set(st)==set(metrics)
        assert z['cap80']==ref['runs'][age]['cap80'] and st['cap_full']==ref['cap_activated']
        for k in metrics[2:]: assert shared.setdefault(k,st[k])==st[k]
        assert all(set(v)==set(fields) for v in (*z.values(),*st.values()))
        for field,den,tar in zip(fields,('arg_bytes','other_targets'),('arg_targets','other_targets')):
            m=d[tar]; N=sum(d[den]); arrays=[st[k][field] for k in metrics]
            assert len(m)==32 and all(len(arr)==32 for arr in arrays)
            for n,counts in zip(m,zip(*arrays,strict=True),strict=True):
                assert all(type(c)==int and 0<=c<=n for c in counts)
                change,material,hf,hn,cf,cn,fo,no=counts
                assert material<=change<=hf and cn<=hn<=hf and cn<=cf<=hf and cf-cn==fo and no==0
            full,no1=(z[a][field] for a in arms)
            assert len(full)==len(no1)==32 and all(math.isfinite(x) and x>=0 for x in full+no1)
            diffs=[b-a for a,b in zip(full,no1,strict=True)]; delta=math.fsum(diffs); total_replay+=len(full)
            assert all(c or v==0 for c,v in zip(arrays[0],diffs,strict=True))
            w,t,l=(sum(x<0 for x in diffs),sum(x==0 for x in diffs),sum(x>0 for x in diffs))
            print(f'{age} {field} full/no1 {math.fsum(full)/N:.7f}/{math.fsum(no1)/N:.7f}; delta bits {delta:+.5f}, rate {delta/N:+.7f}; {w}/{t}/{l}')
            print(f'  targets {sum(m)}, '+', '.join(f'{k} {sum(v)}' for k,v in zip(metrics,arrays)))
assert total_replay==256
print('PASS: 256 exact full cap80 per-repo sums; matched denominators, activation nesting and historical activations.')
