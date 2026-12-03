"""Read-only dense oracle and audit. Never import the training driver."""
import ast
import collections
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = Path('/workspace/hydra-tiltneural46')
TILT_SOURCE = '8d2f916fb9930b25e9593e94b75f4d33da373e56a4d595fc7f2c8095e211b9af'
PINS = {46211: 'c3d4b78472efa15c1b53fba492e1c05302dca5f0dcd72b25cc0f9c80955a6507',
        46212: 'b0a40d60fa4871f2b72a7f35e90b2d1dc43b31fb1daa08ccff8917ac0c56b288'}
CONTROLS = ('raw', 'cap80', 'tilt')
ARMS = (*CONTROLS, 'gate')
AGES = ('96', '256')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def kernel(source, name, env):
    node, = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name]
    exec(compile(ast.Module([node], []), name, 'exec'), env)
    return env[name]


def oracle(prefix, p):
    # Independent reconstruction: enumerate matching past substrings from scratch.
    # Smooth a full vector, then cap by mixing back toward the base. All arithmetic
    # here is rational, including the max and the final convex combination.
    add, base = p.copy(), F(1)
    for k in (1, 2, 4, 8):
        h = [0] * len(p)
        for i in range(k, len(prefix)):
            if prefix[i-k:i] == prefix[-k:]:
                h[prefix[i]] += 1
        den = 4 + sum(h)
        add = [(4*x+n)/den for x,n in zip(add,h,strict=True)]
        base *= F(4, den)
    old_base = base
    if base < F(1,5):
        scale = F(4,5)/(1-base)
        add = [x+scale*(y-x) for x,y in zip(p,add,strict=True)]
        base = F(1,5)
    confidence = max(p)
    q = [confidence*x+(1-confidence)*y for x,y in zip(p,add,strict=True)]
    assert sum(q) == 1 and min(q) >= 0
    return q, (1-confidence)*(1-base), old_base


def synthetic(source, tilt):
    orders, = [n.value for n in ast.parse(tilt).body if isinstance(n,ast.Assign)
               and isinstance(n.targets[0],ast.Name) and n.targets[0].id == 'ORDERS']
    sparse = kernel(tilt, 'sparse_rows', {'ORDERS':ast.literal_eval(orders), 'collections':collections})
    gate_row = kernel(source, 'gate_row', {})
    vocab, eos = 20, 19
    # Exactly 16 distinct continuations of 0, then a 17th; directed order-8 repeats.
    edge = [x for v in range(1,17) for x in (0,v)] + [0]
    seq = edge + [17,0,eos,eos] + [0,1,2,0,1,3,0,1,2]*5 + [eos,1,1,2]
    rows = list(sparse(seq,eos)); assert len(rows) == len(seq)
    assert list(sparse([],eos)) == []
    rev = seq[::-1]
    assert list(zip(sparse(seq,eos),sparse(rev,eos),strict=True)) == list(zip(rows,list(sparse(rev,eos)),strict=True))
    prefix = []; boundary = set(); tests = 0
    for j,(x,(a,b)) in enumerate(zip(seq,rows,strict=True)):
        assert list(sparse(seq[:j+1]+[eos,5,4,0],eos))[:j+1] == rows[:j+1]
        prefix = [] if x == eos else prefix+[x]
        if x == eos:
            assert (a,b) == (1.,{}) and rows[j+1:] == list(sparse(seq[j+1:],eos))
        # Whole-vocab maximum on/off histogram support (including EOS), ties,
        # uniform, very confident and exact one-hot rows at every vocabulary index.
        modal = j % vocab
        weights = [[1]*vocab, [1+(i+j*7)%17 for i in range(vocab)],
                   [1+10**6*(i==eos) for i in range(vocab)],
                   [1+77*(i in (modal,(modal+1)%vocab)) for i in range(vocab)]]
        weights.extend([[int(t==i) for i in range(vocab)] for t in range(vocab)])
        for w in weights:
            den = sum(w); p = [F(v,den) for v in w]; pf = np.array(p,dtype=np.float64)
            expected, mass, pre = oracle(prefix,p)
            if j == len(edge)-1: assert pre == F(1,5)
            boundary.add((pre>F(1,5))-(pre<F(1,5)))
            q, m = gate_row(pf,a,b)
            np.testing.assert_allclose(q, np.array(expected,dtype=np.float64), rtol=2e-14, atol=2e-16)
            assert abs(float(m)-float(mass)) < 3e-16 and 0 <= m <= .8
            assert np.all(q >= 0) and abs(q.sum()-1) < 1e-15
            np.testing.assert_array_equal(pf, np.array(p,dtype=np.float64))
            if max(p) == 1 or a == 1:
                np.testing.assert_array_equal(q,pf); assert m == 0
            tests += 1
    assert boundary == {-1,0,1}
    print(f'PASS: {tests} dense gate rows; normalization, cap boundary, EOS resets, prefix/row isolation and point-mass identity.')


def records(source):
    replayed = 0
    for seed,pin in PINS.items():
        data = (OLD/f'{seed}.json').read_bytes(); assert sha(data) == pin
        ref = json.loads(data); r = json.loads((ROOT/f'{seed}.json').read_bytes())
        assert set(r) == (set(ref)-{'decomposition'}) | {'tilt_source_sha','mass_sums'}
        for k in ('stage_sha256','vocab','seeds','steps','batch','train_context','fit_windows',
                  'seed','cpu','selection','denominators'):
            assert r[k] == ref[k], (seed,k)
        assert (r['source_sha256'], r['tilt_source_sha'], r['history_sha']) == (sha(source), TILT_SOURCE, pin)
        assert tuple(r['arms']) == ARMS and 0 < r['seconds'] <= 1800
        assert set(r['runs']) == set(r['mass_sums']) == set(AGES)
        d = r['denominators']; assert [sum(d[k]) for k in ('arg_bytes','arg_targets','other_targets')] == [7456,2791,29913]
        print(f"Seed {seed}, CPU {r['cpu']}, {r['seconds']:.1f} harness seconds")
        for age in AGES:
            z = r['runs'][age]; masses = r['mass_sums'][age]; assert set(z) == set(ARMS)
            assert set(masses) == {'arg_targets','other_targets'}
            for a in ARMS:
                assert set(z[a]) == {'arg_bits','other_bits'}
                if a in CONTROLS:
                    assert z[a] == ref['runs'][age][a], (seed,age,a)
                    replayed += sum(map(len,z[a].values()))
            for b,unit,denkey in [('arg','BPB','arg_bytes'),('other','BPT','other_targets')]:
                vals = {a:z[a][b+'_bits'] for a in ARMS}; nt = d[b+'_targets']; ms = masses[b+'_targets']
                assert len(nt) == len(ms) == 32 and all(type(n) is int and n > 0 for n in nt)
                assert all(0 <= m <= .8*n for m,n in zip(ms,nt,strict=True))
                for losses in vals.values():
                    assert len(losses) == 32 and all(math.isfinite(x) and x >= 0 for x in losses)
                denom = sum(d[denkey]); pooled = {a:math.fsum(v)/denom for a,v in vals.items()}
                print(f'  {age} {b} {unit}: '+' '.join(f'{a}={v:.9f}' for a,v in pooled.items())+
                      f'  mean_effective_mass={math.fsum(ms)/sum(nt):.9f}')
                for a in CONTROLS:
                    delta = [g-c for g,c in zip(vals['gate'],vals[a],strict=True)]
                    w,t,l = sum(x<0 for x in delta),sum(x==0 for x in delta),sum(x>0 for x in delta)
                    assert w+t+l == 32
                    print(f'    gate - {a}: {math.fsum(delta)/denom:+.9f} {unit}; W/T/L {w}/{t}/{l}')
    assert replayed == 768
    print('PASS: 768 exact historical per-repo control replays (2 seeds × 2 ages × 2 buckets × 3 controls × 32 repos).')


if __name__ == '__main__':
    if sys.flags.optimize or not sys.flags.isolated or not sys.dont_write_bytecode or sys.argv[1:] not in ([],['--synthetic']):
        sys.exit('Use python3 -IB check.py [--synthetic] with assertions enabled.')
    source = (ROOT/'run.py').read_bytes(); tilt = (OLD/'run.py').read_bytes(); assert sha(tilt) == TILT_SOURCE
    synthetic(source, tilt)
    if not sys.argv[1:]:
        records(source)
