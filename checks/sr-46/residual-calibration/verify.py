"""Verify published aggregates without the corpus, vectors, model, or PyTorch."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

root = Path(__file__).resolve().parent
r = json.loads((root/'results.json').read_text())
assert sha256((root/'experiment.py').read_bytes()).hexdigest() == r['script_sha256']
assert r['fit']['repos'] == 70 and r['check']['docs'] == r['check']['repos'] == 6

def same(x, y):
    assert isclose(x, y, abs_tol=1e-7, rel_tol=0), (x, y)

for split in ('fit','check'):
    d = r[split]['counts']
    for k, v in d['total'].items():
        assert v == d['arg_present'][k] + d['arg_absent'][k]
    assert d['arg_absent']['arg_tokens'] == 0 < d['arg_present']['arg_tokens']
    assert d['total']['windows'] <= 2*r['window_cap_per_stratum_per_doc'][split]*r[split]['docs']

for m in r['models'].values():
    same(m['fit_counts']['observed_total'], r['fit']['counts']['total']['arg_tokens'])
    same(m['fit_counts']['expected_total'], m['fit_counts']['observed_total'])
    scores = m['scores']; total = scores['total']
    for arm, v in total.items():
        for k in ('arg_bits','nonarg_bits','all_bits'):
            same(v[k], sum(scores[g][arm][k] for g in ('arg_present','arg_absent')))
        for g, d in r['check']['counts'].items():
            s = scores[g][arm]; same(s['nonarg_bits']/d['nonarg_tokens'], s['nonarg_bits_per_token'])
            if d['arg_bytes']: same(s['arg_bits']/d['arg_bytes'], s['arg_bits_per_literal_byte'])
            same(s['arg_bits'] + s['nonarg_bits'], s['all_bits'])
    for pair, metrics in m['deltas'].items():
        a,b = pair.split('_minus_');
        for k,v in metrics.items(): same(total[a][k]-total[b][k], v)
print('Source hash, counts, pooled rates, bit sums and paired differences verified.')
