"""Verify and print the published aggregate without data, checkpoints or torch."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

here=Path(__file__).resolve().parent
r=json.loads((here/'results.json').read_text())
assert sha256((here/'confirm.py').read_bytes()).hexdigest()==r['script_sha256']
assert r['fit']['selection_sha256']=='d97957786ed1f67f212ca2d99e9ebd38d522b1a1c308ff20f446b931981c4ec1'
assert r['fit_hashes']['ordered_texts']=='ffd5d8440e820c9af35a3e286443654ca19f0a5ee13b84f34d324344b6cbfe37'
assert r['fit_hashes']['vocabulary']=='9dfd76664f4b618441f3e3648ce8637a3616e9c9429ce2543757ed32770d53c9'
repos=r['repos']; d=r['den']; idx=[p['row_index'] for p in repos]
assert idx==sorted(set(idx)) and idx[0]>=2048 and idx[-1]+1==r['rows_read']==2628 and len(idx)==12
assert all(sum(p['den'][k] for p in repos)==v for k,v in d.items())
assert r['fit']['counts']['total']==dict(arg_tokens=9785,nonarg_tokens=12888,arg_bytes=11994,windows=360)
assert r['full_check_den']==dict(tokens=1396310,arg_tokens=174764,arg_bytes=219699,arg_spans=452,windows_with_args=3204)
print('Shared fit:',r['fit']['counts']['total'],'\nShared check:',d)
print('Repo = ordinal in selection order; denominators shared by all arms and both checkpoints.')
print('repo   windows   arg_bytes   arg_tokens   nonarg_tokens')
for p in repos: print(f"{p['repo']:>4} {p['den']['windows']:>9} {p['den']['arg_bytes']:>11} {p['den']['arg_tokens']:>12} {p['den']['nonarg_tokens']:>15}")
for name,pool in r['pooled'].items():
    print('\n'+name+'; each entry = arg / nonarg / all bit sums (lower is better).')
    print('repo                         raw                           prior                        residual')
    for p in repos:
        print(f"{p['repo']:>4}",end='')
        for arm in ('raw','prior','residual'):
            s=p['scores'][name][arm]; a,n,t=s['arg_bits'],s['nonarg_bits'],s['all_bits']
            assert isclose(t,a+n,abs_tol=1e-8,rel_tol=0)
            print(f' {a:9.2f}/{n:9.2f}/{t:9.2f}',end='')
        print()
    for arm,s in pool.items():
        for k,v in s.items(): assert isclose(sum(p['scores'][name][arm][k] for p in repos),v,rel_tol=0,abs_tol=1e-7)
        print(f"{arm}: {s['arg_bits']:.2f} arg bits ({s['arg_bits']/d['arg_bytes']:.6f}/literal byte); {s['nonarg_bits']:.2f} nonarg bits ({s['nonarg_bits']/d['nonarg_tokens']:.6f}/token); {s['all_bits']:.2f} all bits")
    for pair,metrics in r['wins'][name].items():
        a,b=pair.split('_vs_'); print(f'{pair} (delta; repos won/tied/lost):',end='')
        for k,val in metrics.items():
            diff=[p['scores'][name][a][k]-p['scores'][name][b][k] for p in repos]
            assert val==dict(win=sum(v<0 for v in diff),tie=diff.count(0),loss=sum(v>0 for v in diff))
            assert isclose(pool[a][k]-pool[b][k],sum(diff),rel_tol=0,abs_tol=1e-7)
            print(f" {k} {sum(diff):+.2f}; {val['win']}/{val['tie']}/{val['loss']}",end='')
        print()
