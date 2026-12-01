"""Validate all arm comparisons before reporting (directory of check.py JSON logs)."""
import argparse, json
from pathlib import Path
from statistics import median
p=argparse.ArgumentParser();p.add_argument('logs',type=Path);a=p.parse_args()
read=lambda suffix:json.loads((a.logs/f'metatrain-{suffix}.log').read_text())
out={'reduced':[],'stock':[]}; ratios=[]
for s in (56,57):
    small=[read(f'small-{arm}-{s}') for arm in ('reference','meta','poison')]
    for r in small:
        assert r['seed']==s and len(r['losses'])==8
        assert all(r[k]==small[0][k] for k in ('weight_hash','losses','final_hash'))
    assert small[0]['rng_changed'] and not any(x['rng_changed'] for x in small[1:]);out['reduced']+=small
    for rep in (1,2):
        ref,meta=[read(f'stock-{arm}-{s}-{rep}') for arm in ('reference','meta')]
        assert ref['weight_hash']==meta['weight_hash'] and ref['rng_changed'] and not meta['rng_changed']
        assert ref['rng_hash']!=meta['rng_hash']
        ratio=ref['seconds']/meta['seconds'];ratios.append(ratio);out['stock'].append(dict(seed=s,rep=rep,ref=ref,meta=meta,speed_ratio=ratio,peak_delta_MiB=(meta['peak_KiB']-ref['peak_KiB'])/1024))
out['median_paired_speed_ratio']=median(ratios)
print(json.dumps(out,indent=2))
