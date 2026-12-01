"""Paired BPB differences on identical target sets, conditional on trained checkpoints."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def load(name):
    return {r['seed']: r for r in json.loads((HERE.parent / ('sr-45-' + name) / 'results.json').read_text())}


def compare(test, ref):
    assert test['tokenizer_sha'] == ref['tokenizer_sha']
    x, y = test['rows'], ref['rows']
    assert [(r['source_id'], r['targets'], r['bytes']) for r in x] == [(r['source_id'], r['targets'], r['bytes']) for r in y]
    bits = np.array([r['bits'] for r in x]) - np.array([r['bits'] for r in y])
    b = np.array([r['bytes'] for r in x])
    idx = np.random.default_rng(6213).integers(len(b), size=(10000, len(b)))
    bs = bits.sum(1)[idx].sum(1) / b.sum(1)[idx].sum(1)
    return dict(bytes=b.sum(0).tolist(), pooled=bits.sum()/b.sum(), stratum=(bits.sum(0)/b.sum(0)).tolist(),
                sessions_worse=int((bits.sum(1)>0).sum()), conditional_interval=np.quantile(bs,[.025,.975]).tolist())


if __name__ == '__main__':
    parent, dropped, mass = map(load, ('head-phase','two-horizon','horizon-mass'))
    for seed in mass:
        new = mass[seed]['treatment']
        print(seed, json.dumps(dict(vs_parent=compare(new,parent[seed]['control']),vs_dropped=compare(new,dropped[seed]['treatment']))))
