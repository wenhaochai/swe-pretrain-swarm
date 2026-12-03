"""Check histogram semantics on synthetic inputs, then verify and report the aggregates."""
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
source = (root/'run.py').read_bytes()
seeds = {
    # Whole historical file, and canonical raw/conflict subrecord across both ages.
    46211: ('993dd95ddd908eb5e1dcb0a5815a8da6a874dc7e77ba81a63d80aa65fb5e3c14', '215bdecc3b3418b52b4ed79cb24459bf146b8cfcc1896ac92788803830dbf77e'),
    46212: ('c9357cd555e5f9264a2d790513c03cfe0120efb16635710e6266b9b8aa72009d', 'bd43925971de7e41e30362308205c07bf50d4eb3502fe5d6f428402f7d85b0f6'),
}
ages = ('96', '256')
arms = ('raw', 'conflict_only', 'uncapped', 'cap80')
fields = ('arg_bits', 'other_bits')

def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def synthetic():
    # Load just the measured count kernel, without import-time harness or ML libraries.
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name=='hist_rows') or
                 (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id=='ORDERS')]
    env = {'collections': collections}
    exec(compile(tree, str(root/'run.py'), 'exec'), env)
    row = [0,1,2,0,1,1,2,0,1,2]*7 + [3,2,1,2,1,0,3,3] + [0,1]*24
    # Exactly sixteen one-token successors, all distinct: A=1/5, cap must be off.
    edge = [x for i in range(1,17) for x in (0,i)] + [0]
    assert list(env['hist_rows'](edge, [1]*len(edge), -1))[-1] == (.2, .05, False)
    vocab = range(4); p = [Fraction(i+1,10) for i in vocab]; eos = 3
    for y in vocab:
        # Constant counterfactual labels (not observed successors); the oracle uses only visible inputs.
        prefix = []; actual = list(env['hist_rows'](row, [y]*len(row), eos))
        for x,(A,B,cap) in zip(row,actual,strict=True):
            prefix = [] if x==eos else prefix+[x]
            q = list(p); a = Fraction(1)
            for k in (1,2,4,8):
                hits = collections.Counter(prefix[j] for j in range(k,len(prefix)) if prefix[j-k:j]==prefix[-k:])
                den = sum(hits.values()); q = [(hits[t]+4*q[t])/(den+4) for t in vocab]; a *= Fraction(4,den+4)
            assert sum(q)==1 and A==float(a) and cap==(1-a>Fraction(4,5))
            assert math.isclose(A*float(p[y])+B, float(q[y]), rel_tol=1e-14)
    assert any(flag for _,_,flag in actual)

synthetic()
if sys.argv[1:]==['--synthetic']:
    print('PASS: prefix oracle, unseen targets, EOS resets and strict cap threshold'); sys.exit(0)
assert len(sys.argv)==1
shared_act = None
for seed, (history_sha, replay_sha) in seeds.items():
    r = json.loads((root/f'{seed}.json').read_bytes())
    assert r['source_sha256']==hashlib.sha256(source).hexdigest() and r['history_sha']==history_sha
    assert r['stage_sha256']=='30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'
    assert (r['seed'],r['seeds'],r['cpu'],r['steps'],r['vocab'],r['batch'],r['train_context'],r['fit_windows'])==(seed,[seed],{46211:25,46212:29}[seed],256,2048,2,160,1469)
    assert 0<r['seconds']<=1800 and tuple(r['arms'])==arms and set(r['runs'])==set(ages)
    assert digest(r['selection'])=='ba68a7b73e5088df3541ee61543f78b6f7d041f0843c4c389d2a744ce8d17414'
    d = r['denominators']; assert digest(d)=='23cfe1dd694ddb3a7e35011936e6c5dc52ec1639cfa9dd916ca126a93bb540da'
    replay = {age:{a:r['runs'][age][a] for a in arms[:2]} for age in ages}; assert digest(replay)==replay_sha
    act = r['cap_activated']; assert set(act)==set(fields)
    if shared_act is None: shared_act = act
    assert shared_act==act
    for f,k in zip(fields, ('arg_targets','other_targets')):
        assert len(act[f])==32 and all(type(x)==int and 0<=x<=n for x,n in zip(act[f],d[k],strict=True))
    print(f'Seed {seed}, CPU {r["cpu"]}, {r["seconds"]:.1f}s')
    for age in ages:
        z = r['runs'][age]; assert set(z)==set(arms)
        assert all(set(v)==set(fields) and all(len(vals)==32 and all(math.isfinite(x) and x>=0 for x in vals) for vals in v.values()) for v in z.values())
        for f,den,targets in zip(fields,('arg_bytes','other_targets'),('arg_targets','other_targets')):
            n = sum(d[den]); rates = [math.fsum(z[a][f])/n for a in arms]
            print(f'{age} {f}: raw/conflict_only/uncapped/cap80', *(f'{x:.7f}' for x in rates), f'activated {sum(act[f])}/{sum(d[targets])}')
            for b in ('raw','conflict_only','uncapped'):
                diffs = [x-y for x,y in zip(z['cap80'][f],z[b][f],strict=True)]
                w,t,l = sum(x<0 for x in diffs),sum(x==0 for x in diffs),sum(x>0 for x in diffs)
                print(f'  cap80 - {b}: {math.fsum(diffs)/n:+.7f} ({w}/{t}/{l})')
                if b=='uncapped': assert all(v==0 or c>0 for v,c in zip(diffs,act[f],strict=True))
print('PASS: 512 exact historical raw/conflict_only per-repo bit sums; matching panel, denominator and activation counts; synthetic prefix oracle.')
