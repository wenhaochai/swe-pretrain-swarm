"""Verify frozen support gates and reported arithmetic, using only the aggregate JSON."""
import json
import math
from pathlib import Path

r=json.loads(Path(__file__).with_name('results.json').read_bytes()); split=r['split']
assert len(split['held_indices'])==32 and len(split['train_indices'])==128 and len(set(split['held_indices']+split['train_indices']))==160
assert split['held_train_overlap']==0 and all(x['train_overlap']==x['held_overlap']==0 for x in split['exclusions'].values())
assert {'onset_train_indices','onset_held_indices','halfwarm_exposure','fit_extra','fit_native'}<=split['exclusions'].keys()
keys=('local_copy','distant_copy','synth'); h=r['held']['support']; errors=[]
def close(x,y): return math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-10)
for key in ('targets','raw_bytes'): assert sum(h[k][key] for k in keys)==h['arg'][key]
assert all(z['distinct']==z['targets'] for z in h.values())
if h['arg']['targets']<512 or h['arg']['repos']<8 or not h['synth']['raw_bytes'] or any(h[k]['targets']<64 or h[k]['repos']<4 for k in keys[:2]): errors.append('held support')
assert set(r['seeds'])=={'64732','64733'}
for seed,p in r['seeds'].items():
    s=p['support']; assert p['batches']==192 and p['max_mass_error']<=2e-6 and sum(s[k]['targets'] for k in keys)==s['arg']['targets']
    if s['arg']['targets']<1024 or p['local_weight_gain']<=0 or any(s[k]['targets']<128 or s[k]['distinct']<64 or s[k]['repos']<8 for k in keys[:2]): errors.append(seed+' train support')
assert errors==r['failed_gates']
if errors:
    assert r['status']=='support stop' and all('arms' not in p for p in r['seeds'].values()) and 'decision' not in r
else:
    complete=r['status']=='complete'; assert complete or r['status']=='incomplete'
    if not complete: assert 'decision' not in r and 'mean_delta_bpb' not in r
    vals=[]
    for pair in r['seeds'].values():
        for arm,rec in pair.get('arms',{}).items():
            assert 0<=rec['updates']<=192
            if 'scores' in rec:
                assert rec['updates']==192
                for k,z in rec['scores'].items(): assert (z['targets'],z['arg_raw_bytes'])==(h[k]['targets'],h[k]['raw_bytes']) and close(z['bpb'],z['nll_nats']/(math.log(2)*z['arg_raw_bytes']))
        if 'per_repo' in pair: vals.append(pair)
    if complete: assert len(vals)==2
    for p in vals:
        for arm,rec in p['arms'].items():
            assert rec['updates']==192
            for name in ('init_probe','final_probe'):
                q=rec[name]; assert q['distant_prefix_effect']>1e-5 and max(q['suffix_leak'],q['cross_window_leak'])<=1e-6
            s=rec['scores']; assert close(sum(s[k]['nll_nats'] for k in keys),s['arg']['nll_nats'])
            for k,z in s.items(): assert (z['targets'],z['arg_raw_bytes'])==(h[k]['targets'],h[k]['raw_bytes']) and close(z['bpb'],z['nll_nats']/(math.log(2)*z['arg_raw_bytes']))
            rows=p['per_repo']; assert [z['held_native_index'] for z in rows]==split['held_indices'] and close(sum(z[arm+'_nll_nats'] for z in rows),s['arg']['nll_nats'])
        for k in ('arg',*keys):
            d=p['arms']['localcopy']['scores'][k]['bpb']-p['arms']['control']['scores'][k]['bpb']; assert close(p['delta_bpb'][k],d)
            if k in keys: assert close(p['contributions'][k],d*h[k]['raw_bytes']/h['arg']['raw_bytes'])
        assert close(sum(p['contributions'].values()),p['delta_bpb']['arg']); ds=[]
        for row in rows:
            if row['raw_bytes']:
                d=(row['localcopy_nll_nats']-row['control_nll_nats'])/(math.log(2)*row['raw_bytes']); assert close(d,row['delta_bpb']); ds.append(d)
            else: assert row['delta_bpb'] is None
        s=p['repo_summary']; assert len(ds)==h['arg']['repos']==s['bearing'] and sum(x<0 for x in ds)==s['improved'] and sum(x>0 for x in ds)==s['worsened'] and close(sum(ds)/len(ds),s['macro_mean'])
    if complete:
        for k in ('arg',*keys): assert close(sum(p['delta_bpb'][k] for p in vals)/2,r['mean_delta_bpb'][k])
        assert close(sum(p['repo_summary']['macro_mean'] for p in vals)/2,r['mean_equal_repo_delta'])
        ds=[p['delta_bpb']['arg'] for p in vals]; assert r['decision']==('favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed')
print(r['status'],errors or r.get('decision'))
