"""Check published aggregates without accessing data, weights, or model code."""
import json
import math
from pathlib import Path

r=json.loads(Path(__file__).with_name('results.json').read_bytes())
s=r['split']; assert len(set(s['held_indices']+s['train_indices']))==160
assert len(s['held_indices'])==32 and len(s['train_indices'])==128
assert s['held_train_overlap']==0 and all(z['held_overlap']==z['train_overlap']==0 for z in s['exclusions'].values())
h=r['held']['support']; failures=[]
for which,al in r['alignment'].items():
    for k in ('captures_without_native_piece','onset_mismatched_positions','argument_mismatched_positions'):
        if al.get(k,0): failures.append(which+' '+k)
    assert al['start_straddles']<=al['eligible_captures'] and al['end_straddles']<=al['eligible_captures']
held_onset=h['onset_6']+h['onset_7']; assert held_onset==h['distinct_onsets']
if h['arg']<512 or held_onset<64 or h['onset_repos']<12 or min(h['onset_6'],h['onset_7'])<8: failures.append('held support')
assert set(r['seeds'])=={'62472','62473'}
for seed,pair in r['seeds'].items():
    t=pair['support']; a=pair['mass_audit']; assert t['input_tokens']==49152 and a['max_relative_error']<=2e-6
    if t['arg']<1024 or t['onset_6']+t['onset_7']<64 or min(t['onset_6'],t['onset_7'])<8 or t['distinct_onsets']<32 or min(a['6'],a['7'])<=0: failures.append(seed+' train support')
assert failures==r['failed_gates']
if failures:
    assert r['status']=='stopped before fitting' and all('arms' not in z for z in r['seeds'].values()) and 'direction' not in r
else:
    def close(x,y): return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10)
    ds=[]; macros=[]
    for pair in r['seeds'].values():
        arms=pair['arms']; rows=pair['per_repo']; sm=pair['repo_summary']; assert len(rows)==32
        for arm,rec in arms.items():
            assert rec['updates']==192
            for name in ('init_probe','final_probe'):
                probe=rec[name]; assert probe['distant_prefix_effect']>1e-5 and max(probe['suffix_leak'],probe['cross_window_leak'])<=1e-6
            scores=rec['scores']; allarg=scores['arg']; on=scores['onset']; cont=scores['continuation']
            assert allarg['targets']==h['arg'] and allarg['arg_raw_bytes']==h['raw_bytes'] and on['targets']==held_onset
            assert close(sum(row[arm+'_nll_nats' if arm=='control' else 'onset_arm_nll_nats'] for row in rows),allarg['nll_nats'])
            for k in ('targets','arg_raw_bytes','nll_nats'): assert close(on[k]+cont[k],allarg[k])
            for z in scores.values(): assert close(z['bpb'],z['nll_nats']/(math.log(2)*z['arg_raw_bytes']))
        d=arms['onset']['scores']['arg']['bpb']-arms['control']['scores']['arg']['bpb']; ds.append(d)
        assert close(pair['delta_arg_bpb'],d) and close(sum(pair['contributions'].values()),d)
        for k in ('onset','continuation'):
            assert close(pair['contributions'][k],(arms['onset']['scores'][k]['nll_nats']-arms['control']['scores'][k]['nll_nats'])/(math.log(2)*h['raw_bytes']))
        rd=[]
        for row in rows:
            if row['raw_bytes']:
                z=(row['onset_arm_nll_nats']-row['control_nll_nats'])/(math.log(2)*row['raw_bytes']); assert close(z,row['delta_bpb']); rd.append(z)
            else: assert row['delta_bpb'] is None
        macros.append(sum(rd)/len(rd)); assert close(macros[-1],sm['macro_mean']) and sm['improved']==sum(x<0 for x in rd) and sm['worsened']==sum(x>0 for x in rd)
    assert r['status']=='complete' and close(sum(ds)/2,r['mean_pooled']) and close(sum(macros)/2,r['mean_macro'])
    assert r['direction']==('favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed')
print(r['status'],failures or r['direction'])
