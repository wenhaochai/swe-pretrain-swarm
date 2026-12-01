"""Compute byte-weighted paired scores, plus intervals conditional on each pair of fits."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def summarize(control, treatment):
    assert treatment['tokenizer_sha'] == control['tokenizer_sha']
    a, b = control['rows'], treatment['rows']
    key = lambda r: (r['source_id'], r['targets'], r['bytes'])
    assert list(map(key,a)) == list(map(key,b))
    denominators = np.array([r['bytes'] for r in b])
    bits = np.array([r['bits'] for r in b]) - np.array([r['bits'] for r in a])
    byte_total, bit_diff = denominators.sum(1), bits.sum(1)
    ix = np.random.default_rng(6213).integers(len(b),size=(10000,len(b)))
    sampled = bit_diff[ix].sum(1) / byte_total[ix].sum(1)
    return dict(bytes=int(byte_total.sum()), delta_pooled=bit_diff.sum()/byte_total.sum(),
                delta_unmatched_copied=(bits.sum(0)/denominators.sum(0)).tolist(),
                sessions_better=int((bit_diff<0).sum()), conditional_interval=np.quantile(sampled,[.025,.975]).tolist())

if __name__ == '__main__':
    controls = {r['seed']:r['control'] for r in json.loads((HERE.parent/'sr-45-head-phase/results.json').read_text())}
    for row in json.loads((HERE/'results.json').read_text()):
        print(row['seed'], json.dumps(summarize(controls[row['seed']], row['treatment'])))
