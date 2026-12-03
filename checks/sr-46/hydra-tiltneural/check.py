"""python -IB check.py [--synthetic]; read-only, never imports the training harness."""
import ast
import collections
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = Path('/workspace/hydra-histneural46')
PIN = {46211: '371911f176acbc1392f51707d8c6729a8f0828165c2222e0bc8812b0f631accb',
       46212: 'b1b8da0d1a8d2d9f08cc4aafcd065b66bf9996c538f1c37c0adeddedd737fcc8'}
AGES = ('96', '256')
ARMS = ('raw', 'cap80', 'tilt')
PARTS = ('cost', 'bonus', 'dense_roundoff')
FIELDS = ('arg_bits', 'other_bits')


def kernels(source):
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if
                 (isinstance(n, ast.FunctionDef) and n.name in ('sparse_rows', 'tilt_terms')) or
                 (isinstance(n, ast.Assign) and len(n.targets) == 1 and
                  isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'ORDERS')]
    env = {'np': np, 'math': math, 'collections': collections}
    exec(compile(tree, str(ROOT / 'run.py'), 'exec'), env)
    return env['sparse_rows'], env['tilt_terms']


def dense_prefix(prefix, vocab):
    # Re-scan each visible suffix; never carry counts or use a prediction label.
    # Apply smoothing to a dense vector including one extra coordinate for the base.
    mix = [Fraction(0)] * vocab + [Fraction(1)]
    for length in (1, 2, 4, 8):
        counts = [0] * (vocab + 1)
        for j in range(length, len(prefix)):
            if prefix[j-length:j] == prefix[-length:]:
                counts[prefix[j]] += 1
        den = 4 + sum(counts)
        mix = [(4*v+c)/den for v, c in zip(mix, counts, strict=True)]
    b, a = mix[:-1], mix[-1]
    if a < Fraction(1, 5):
        b = [v * Fraction(4, 5) / (1-a) for v in b]
        a = Fraction(1, 5)
    assert sum(b) + a == 1
    return float(a), np.array(b, dtype=np.float64)


def synthetic(source):
    sparse, terms = kernels(source)
    vocab, eos = 20, 19
    edge = [x for i in range(1, 17) for x in (0, i)] + [0]
    seq = edge + [17, 0, eos, eos] + [0, 1, 2, 0, 1, 3, 0, 1, 2] * 5 + [eos, 1, 1, 2]
    rows = list(sparse(seq, eos)); assert len(rows) == len(seq)
    # Dirty adjacent documents, independent generators interleaved, and changed futures.
    assert list(sparse([], eos)) == []
    rev = seq[::-1]; pair = list(zip(sparse(seq, eos), sparse(rev, eos), strict=True))
    assert pair == list(zip(rows, list(sparse(rev, eos)), strict=True))
    for j in range(len(seq)):
        alt = seq[:j+1] + [eos, 4, 2, 1]
        assert list(sparse(alt, eos))[:j+1] == rows[:j+1], ('future leakage', j)
        if seq[j] == eos:
            assert rows[j] == (1., {}) and rows[j+1:] == list(sparse(seq[j+1:], eos))
    assert rows[len(edge)-1] == (.2, dict.fromkeys(range(1, 17), .05))

    prefix, weights, base_weights = [], [], []
    for x, (a, b) in zip(seq, rows, strict=True):
        prefix = [] if x == eos else prefix + [x]
        ea, eb = dense_prefix(prefix, vocab)
        assert a == ea and set(b) == set(np.flatnonzero(eb))
        np.testing.assert_allclose([b.get(t, 0.) for t in range(vocab)], eb, atol=0., rtol=3e-15)
        weights.append(1 + eb / ea); base_weights.append(ea)
    weights = np.array(weights)
    # Different base distributions per position and every counterfactual target, including EOS.
    rng = np.random.default_rng(46)
    p = np.exp(rng.uniform(-8, 8, size=weights.shape)); p[::4] = 1.; p /= p.sum(axis=1)[:, None]
    unnormalized = p * weights; norm = unnormalized.sum(axis=1)
    assert np.all((weights-1).sum(axis=1) <= 4+2e-15)
    additive = np.asarray(base_weights)[:, None] * (p + (weights-1))
    np.testing.assert_allclose(additive.sum(axis=1), 1., rtol=0., atol=1e-15)
    for j, (a, b) in enumerate(rows):
        actual = [a*p[j,t]+b.get(t, 0.) for t in range(vocab)]
        np.testing.assert_allclose(actual, additive[j], atol=1e-15, rtol=2e-15)
        if a == 1.:
            np.testing.assert_array_equal(actual, p[j]); np.testing.assert_array_equal(unnormalized[j], p[j])
    q = unnormalized / norm[:, None]
    np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-15, rtol=0.)
    ix = np.arange(len(rows)); perm = rng.permutation(len(rows))
    for t in range(vocab):
        y = (ix + t) % vocab
        cost, bonus = terms(p.copy(), y.copy(), iter(rows))
        assert all(isinstance(v, np.ndarray) and v.shape == y.shape and v.dtype == np.float64 for v in (cost, bonus))
        for actual, expected in ((cost, np.log(norm)), (bonus, np.log(weights[ix, y])),
                                 (-np.log(p[ix, y])+cost-bonus, -np.log(q[ix, y]))):
            np.testing.assert_allclose(actual, expected, atol=4e-15, rtol=2e-15)
        # Permuting a batch must only permute its outputs.
        c, b = terms(p[perm], y[perm], (rows[j] for j in perm))
        np.testing.assert_array_equal(c, cost[perm]); np.testing.assert_array_equal(b, bonus[perm])
    print('PASS: dense prefix/count and normalized tilt oracle; strict cap boundary, EOS, future and row isolation.')


def check_records(source_sha):
    replayed = 0
    for seed, pin in PIN.items():
        old = (OLD / f'{seed}.json').read_bytes()
        assert hashlib.sha256(old).hexdigest() == pin, f'historical digest {seed}'
        ref = json.loads(old); r = json.loads((ROOT / f'{seed}.json').read_bytes())
        assert set(r) == (set(ref) - {'cap_activated'}) | {'decomposition'}
        for key in ('stage_sha256', 'vocab', 'seeds', 'steps', 'batch', 'train_context', 'fit_windows',
                    'seed', 'cpu', 'selection', 'denominators'):
            assert r[key] == ref[key], (seed, key)
        assert (r['source_sha256'], r['history_sha']) == (source_sha, pin)
        assert 0 < r['seconds'] <= 1800 and tuple(r['arms']) == ARMS
        assert set(r['runs']) == set(r['decomposition']) == set(AGES)
        print(f"Seed {seed}, CPU {r['cpu']}, {r['seconds']:.1f}s; paired repo W/T/L favors lower bits.")
        for age in AGES:
            z = r['runs'][age]; parts = r['decomposition'][age]; d = r['denominators']
            assert set(z) == set(ARMS) and set(parts) == set(PARTS)
            for a in ('raw', 'cap80'):
                assert z[a] == ref['runs'][age][a], (seed, age, a)
            for key, cell in {**z, **parts}.items():
                assert set(cell) == set(FIELDS)
                for v in cell.values():
                    assert isinstance(v, list) and len(v) == 32
                    assert all(type(x) in (float, int) and math.isfinite(x) and
                               (key == 'dense_roundoff' or x >= 0) for x in v)
            for f, denom, targets in zip(FIELDS, ('arg_bytes', 'other_targets'), ('arg_targets', 'other_targets'), strict=True):
                replayed += 2*len(z['raw'][f]); n = sum(d[denom]); v = {k: c[f] for k, c in {**z, **parts}.items()}
                for i, nt in enumerate(d[targets]):
                    # Post-cap total B/A <= 4, so each log2 multiplier is at most log2(5).
                    assert max(v['cost'][i], v['bonus'][i]) <= nt*math.log2(5) + 1e-10
                    assert abs(v['dense_roundoff'][i]) <= 2e-5*nt
                    residual = math.fsum(sign*v[k][i] for k, sign in
                                         [('tilt', 1), ('raw', -1), ('cost', -1), ('bonus', 1), ('dense_roundoff', -1)])
                    assert abs(residual) <= 1e-10, (seed, age, f, i, residual)
                print(f'  {age} {f} / {denom} ({n}): ' + ' '.join(f'{k}={math.fsum(v[k])/n:.9f}' for k in ARMS))
                print('    per denominator: ' + ' '.join(f'{k}={math.fsum(v[k])/n:+.10g}' for k in PARTS))
                for base in ('raw', 'cap80'):
                    diffs = [a-b for a,b in zip(v['tilt'], v[base], strict=True)]
                    delta = math.fsum(diffs); w,t,l = sum(x<0 for x in diffs),sum(x==0 for x in diffs),sum(x>0 for x in diffs)
                    print(f'    tilt - {base}: bits={delta:+.6f} rate={delta/n:+.9f} W/T/L={w}/{t}/{l}')
    assert replayed == 512
    print('PASS: pinned histories; 512 exact raw/cap80 per-repo replays; 256 per-repo tilt decompositions.')


if __name__ == '__main__':
    if sys.flags.optimize or not sys.flags.isolated or not sys.dont_write_bytecode:
        sys.exit('Use python -IB check.py [--synthetic] with assertions enabled.')
    if sys.argv[1:] not in ([], ['--synthetic']):
        sys.exit('Usage: python -IB check.py [--synthetic]')
    source = (ROOT / 'run.py').read_bytes()
    synthetic(source)
    if not sys.argv[1:]:
        check_records(hashlib.sha256(source).hexdigest())
