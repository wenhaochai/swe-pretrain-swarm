"""Check two saved synthetic trainer runs: rank-1 gradient fault, then short tail.

In the fault run (3 updates), add 1 to the gate weight VJP returned by
_GateUp.backward on rank 1 only. In the tail run, use the normal B for 10
updates. Both runs use the smoke_test.py fixture with --steps 12.
"""
import argparse
import json
from pathlib import Path


def read(root, name):
    return json.loads((root / name).read_text())


def trace(root):
    return [json.loads(line) for line in (root / 'train_log.jsonl').read_text().splitlines()]


def check(corrupt, tail):
    gate = read(corrupt, 'preflight.json')
    assert gate['loss_equal'] and not gate['passed'] and not gate['gradients_equal']
    assert gate['stock_replay']['passed']
    ranks = {r['rank']: r for r in gate['by_rank']}
    assert len(ranks) == 2 and not ranks[0]['bad_gradients']
    bad = ranks[1]['bad_gradients']
    assert len(set(bad)) == 6 and all(n.endswith('gate_proj.weight') for n in bad), bad
    rows = trace(corrupt)
    assert [(r['arm'], r['phase']) for r in rows] == [('A', 'stock_only')] * 3
    a = read(corrupt, 'abba.json')
    assert not a['pairs'] and not a['complete_cycles'] and a['median_speedup'] is None
    assert (corrupt / 'model.pt').stat().st_size > 0

    assert read(tail, 'preflight.json')['passed']
    rows = trace(tail)
    assert len(rows) == 10 and [r['phase'] for r in rows] == ['warmup'] * 4 + ['measure'] * 6
    assert ''.join(r['arm'] for r in rows[4:]) == 'ABBABA'
    a = read(tail, 'abba.json')
    assert a['complete_cycles'] == len(a['pairs']) == 1 and a['discarded_tail_steps'] == 2
    pair, = a['pairs']
    assert pair['steps'] == [5, 6, 7, 8] and pair['order'] == 'ABBA'
    assert a['median_speedup'] == pair['speedup']
    print('PASS: rank-local fault closed B; incomplete second cycle excluded.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('fault_output', type=Path)
    ap.add_argument('tail_output', type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('run without -O')
    check(args.fault_output, args.tail_output)
