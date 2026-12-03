"""Independent left-prefix oracle, adversarial reset fixtures, and aggregate arithmetic."""
from pathlib import Path
import hashlib, itertools, json, math, random, runpy, sys
root=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
choices=runpy.run_path(str(root/'run.py'))['choices']; EOS=9

def oracle(prefix):
    seg=list(reversed(list(itertools.takewhile(lambda v:v!=EOS,reversed(prefix)))))
    for k in (8,4,2):
        succ=[seg[j] for j in range(k,len(seg)) if seg[j-k:j]==seg[-k:]]
        if succ:
            return succ[-1],k,1 if len(succ)==1 else 2 if succ[-1]==succ[-2] else 3
    return -1,0,0

rng=random.Random(4612); covered=set()
rows=[[1]*22,[1,2,3,1,2,3,1,2,4,1,2,4,1,2],[],[EOS,EOS]]
rows += [list(seq) for seq in itertools.product((0,1,EOS),repeat=7)]
rows += [[rng.choice([0,1,1,2,2,3,EOS]) for _ in range(70)] for _ in range(48)]
for row in rows:
    got=list(choices(row,EOS)); assert got==[oracle(row[:i+1]) for i in range(len(row))]
    covered.update((k,c) for _,k,c in got)
    cut=rng.randrange(len(row)+1); altered=row[:cut]+[EOS,2,4]*5
    assert list(choices(altered,EOS))[:cut]==got[:cut]
    assert list(choices([2,4,2,4,2,EOS]+row,EOS))[6:]==got
# Interleave two independent row iterators and make row B start with a seen suffix of A.
a=choices([1,2,7,1,2]*2,EOS); b=choices([1,2,5,1,2],EOS)
assert list(itertools.islice(a,5))[-1]==(7,2,1)
assert list(b)==[oracle([1,2,5,1,2][:j]) for j in range(1,6)]
assert list(a)==[oracle(([1,2,7,1,2]*2)[:j]) for j in range(6,11)]
assert {k for k,c in covered}=={0,2,4,8} and {c for k,c in covered}==set(range(4))
r=json.loads((root/'results.json').read_text()); assert r['source_sha256']==hashlib.sha256((root/'run.py').read_bytes()).hexdigest()
assert r['sessions']==12 and r['arg_bytes']==134943
for bucket,t,a,h in [('arg',39800,31905,24702),('other',391369,280682,188724)]:
    d=r['buckets'][bucket]; cells=d['groups']; den=d['denominator']; assert den==(134943 if bucket=='arg' else t)
    assert d['targets']==t==sum(z['targets'] for z in cells.values()) and sum(z['active'] for z in cells.values())==a and sum(z['hits'] for z in cells.values())==h
    assert set(cells)=={'inactive','first','agree','conflict'}
    floor=[0.,0.]; lost=gained=0
    for g,z in cells.items():
        n=z['active']; hits=z['hits']; wrong=n-hits; down=g in ('first','conflict'); assert 0<=hits<=n and n==(0 if g=='inactive' else z['targets'])
        assert z['coverage']==n/t and z['correct_downweighted']==hits*down
        costs=[wrong*math.log2(5)/den,wrong*(math.log2(1.25) if down else math.log2(5))/den]
        assert all(math.isclose(x,y) for x,y in zip(costs,[z['constant_wrong_floor'],z['gate_wrong_floor']]))
        floor=[x+y for x,y in zip(floor,costs)]; lost+=hits*down; gained+=wrong*down
        print(bucket,g,n,hits,round(n/t,6),*[round(x,8) for x in costs])
    assert math.isclose(floor[0]-floor[1],2*gained/den)
    print(bucket,'total floor:',*floor,'high coverage:',cells['agree']['active']/t,'downweighted wrong/correct:',gained,lost,'sum mass gain/loss upper bounds:',.6*gained,.6*lost,'hit cost ceiling:',2*lost/den)
print('Passed: independent prefix oracle, future perturbations, row and EOS resets, aggregate parity and cost arithmetic.')
