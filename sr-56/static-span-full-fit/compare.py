"""Validate the paired measurements and summarize only data-independent counts and totals."""
import json
from pathlib import Path
import sys


def load(path, arm):
    r = json.loads((path/(arm+'.log')).read_text().splitlines()[-1])
    assert r['arm'] == arm and r['fit_s'] > 0 and r['vocab'] == 32768
    assert r['decoded_slices'] > 0 and len(r['slice_digest']) == 64
    counts = r['counts']
    assert 0 < counts['arg_tokens'] <= counts['tokens'] and 0 < counts['arg_bytes'] < counts['text_bytes']
    assert counts['spans'] > 0 and counts['sessions'] == 128
    assert all(0 <= counts[k] <= counts['spans'] for k in ('left_crossings','right_crossings'))
    return r


path = Path(sys.argv[1]); a,b = [load(path, arm) for arm in ('control','no_repeat')]
assert all(a[k] == b[k] for k in ('slice_digest','decoded_slices','vocab'))
x,y = a['counts'],b['counts']
assert all(x[k] == y[k] for k in ('sessions','text_bytes','arg_bytes','spans'))
print(json.dumps(dict(control=a,no_repeat=b,delta={k:y[k]-x[k] for k in ('tokens','arg_tokens','left_crossings','right_crossings')}),indent=2))
