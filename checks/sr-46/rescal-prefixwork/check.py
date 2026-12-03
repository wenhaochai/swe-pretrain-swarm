"""Reconstruct logical position counts without the corpus or either checkpoint."""
import json
from pathlib import Path
import sys

p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results.json')
r=json.loads(p.read_bytes()); hist={int(k):v for k,v in r['last_predictor_plus_one'].items()}; n,t=r['windows'],r['width']; h=r['selected']
assert sum(hist.values())==n==360 and hist[0]==180 and h==9785 and all(0<=k<=t and v>0 for k,v in hist.items())
assert r['fit_selection']=='d97957786ed1f67f212ca2d99e9ebd38d522b1a1c308ff20f446b931981c4ec1'
assert set(r['models'])=={'4601-main_only','4602-main_only'}
for m in r['models'].values(): assert 0<=m['max_bias_error']<1e-5 and 0<=m['max_logit_error']<1e-4
present=(n-hist[0])*t; prefix=sum(k*v for k,v in hist.items()); assert h<=prefix<=present<=n*t
print(f'All windows padded: {n*t}; argument-present windows padded: {present}; exact causal prefixes: {prefix}; selected head rows: {h}.')
print(f'Prefix saves {1-prefix/present:.2%} vs dropping empty windows only. Head projects {h/prefix:.2%} of retained prefix positions.')
print('Largest absolute logit, expected-count, and bias differences:',*[max(m[k] for m in r['models'].values()) for k in ('max_logit_error','max_count_error','max_bias_error')])
