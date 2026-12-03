"""Verify published aggregates without accessing the corpus or training a model."""
import json
import math
import statistics
from pathlib import Path

here=Path(__file__).resolve().parent
r=json.loads((here/'results.json').read_bytes()); assert r['status']=='complete' and 0<r['elapsed_seconds']<900
p=json.loads((here.parent/'data-shortboost-proxy/results.json').read_bytes()); ref=p['seeds']['51862']['per_repo']
assert r['held_plan_sha256']==p['held_plan_sha256'] and r['tokenizer_sha256']==p['tokenizer_sha256']
assert set(r['pairs'])=={'63121','63122'}

def near(x,y): assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-11),(x,y)

for pair in r['pairs'].values():
    ctl,tx=(pair['arms'][a] for a in ('control','halfwarm')); cc,tc,dc=(pair[k+'_counts'] for k in ('control','candidate','added'))
    assert sum(dc)==pair['added'] and sum(dc[6:8])==pair['added_arg']>=32 and sum(cc[6:8])>=1024 and all(t-c==d>=0 for c,t,d in zip(cc,tc,dc,strict=True))
    assert sum(pair['sf_histogram'].values())==384 and pair['input_slots']==49152 and tx['updates']==ctl['updates']==pair['updates']==192
    for i,counts in enumerate((cc,tc)): near(sum(n*w for n,w in zip(counts,r['control_lut'],strict=True)),pair['weight_mass'][i])
    for arm in (ctl,tx):
        for probe in (arm['init_probe'],arm['final_probe']): assert probe['distant_prefix_effect']>1e-5 and max(probe['suffix_leak'],probe['cross_window_leak'])<=1e-6
        scores=arm['scores']; a=scores['whole']; e=scores['early']; l=scores['late']
        for f in ('nats','targets','raw_bytes'): near(a[f],e[f]+l[f])
        for k,s in scores.items():
            for f in ('targets','raw_bytes','bearing'): assert s[f]==r['held_support'][k][f]
            assert s['bearing']>=(8 if k=='whole' else 4) and s['targets']>=(512 if k=='whole' else 64)
            near(s['nats']/(math.log(2)*s['raw_bytes']),s['bpb']); near(tx['scores'][k]['bpb']-ctl['scores'][k]['bpb'],pair['delta_bpb'][k])
    ds=[]
    for d,old in zip(pair['per_repo'],ref,strict=True):
        assert (d['index'],d['raw_bytes'],d['targets'])==(old['held_native_index'],old['raw_bytes'],old['targets'])
        if d['raw_bytes']:
            near(d['delta_bpb'],(d['halfwarm_nats']-d['control_nats'])/(math.log(2)*d['raw_bytes'])); ds.append(d['delta_bpb'])
        else: assert d['delta_bpb'] is None and d['halfwarm_nats']==d['control_nats']==0
    near(statistics.mean(ds),pair['equal_repo_mean_delta'])
    for arm in ('control','halfwarm'): near(sum(d[arm+'_nats'] for d in pair['per_repo']),pair['arms'][arm]['scores']['whole']['nats'])
for k,v in r['mean_delta_bpb'].items(): near(v,statistics.mean(d['delta_bpb'][k] for d in r['pairs'].values()))
near(r['mean_equal_repo_delta'],statistics.mean(d['equal_repo_mean_delta'] for d in r['pairs'].values()))
w=[d['delta_bpb']['whole'] for d in r['pairs'].values()]; assert r['decision']==('favorable' if max(w)<0 else 'unfavorable' if min(w)>0 else 'mixed')
print('Verified paired endpoints, exposure counts, held support, position cells, repo arithmetic and decision.')
