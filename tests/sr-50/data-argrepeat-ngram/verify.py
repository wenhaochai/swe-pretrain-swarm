"""Verify published aggregate record without importing learner, opening train/dev or fitting."""
from pathlib import Path
import hashlib, json, math

here=Path(__file__).resolve().parent
record=(here/'results.json').read_bytes(); r=json.loads(record)
a=json.loads((here.parents[2]/'sr-50/data-argrepeat-ngram/attempt.json').read_bytes())
assert hashlib.sha256(record).hexdigest()==a['results_sha256']
assert a['runner_invocations']==1 and a['cpu_affinity_count']==1 and a['wall_limit_seconds']==600
near=lambda a,b: math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)
if 'split' in r:
    s=r['split']; assert len(s['held_indices'])==32 and len(s['train_indices'])==128 and len(set(s['train_indices']+s['held_indices']))==160
    assert not s['held_train_overlap'] and all(not (k['train_overlap'] or k['held_overlap']) for k in s['exclusions'].values())
    assert {'fit_extra','fit_native','halfwarm_exposure','onset_held_indices','onset_train_indices','localcopy_held_indices','localcopy_train_indices'}<=s['exclusions'].keys()
if 'gates' in r:
    assert set(r['seeds'])=={'78232','78233'}; checked={}
    streams=[r['held'],*r['seeds'].values()]; assert len({t['stream_sha256'] for t in streams})==3
    for seed,t in zip(('None','78232','78233'),streams,strict=True):
        cells=t['cells']; s=t['support']; assert sum(c['targets'] for c in cells.values())==t['rows']
        for role,lut in enumerate(r['control_lut']):
            keys=[f'{role}:{j}' for j in ([0,1] if role in (6,7) else [-1])]; grp=[cells[k] for k in keys]; n=sum(c['targets'] for c in grp)
            for k,c in zip(keys,grp,strict=True):
                count=c['targets']; assert near(c['base'],lut*count) and 0<=c['repos']<=count and (c['bytes']>=count if role in (6,7) else c['bytes']==0)
                factor=1 if role not in (6,7) else 1+.5*(int(k[-1])-grp[1]['targets']/max(n,1)); assert near(c['treated'],factor*count*lut)
            assert near(sum(c['treated'] for c in grp),lut*n)
        for j,label in enumerate(('repeat','novel')):
            assert s[label]==sum(cells[f'{role}:{j}']['targets'] for role in (6,7))
        moved=sum(cells[f'{role}:1']['treated']-cells[f'{role}:1']['base'] for role in (6,7)); assert near(moved,t['mass_transferred'])
        held=seed=='None'; assert s['arg']==s['repeat']+s['novel']
        checked[seed]=(s['arg']>=(512 if held else 1024) and min(s['repeat'],s['novel'])>=(64 if held else 128) and min(s['repeat_repos'],s['novel_repos'])>=4 and (s['arg_repos']>=8 if held else moved>0))
    assert checked==r['gates']; h=r['held']; by=h['repo_bytes']; total=sum(by); assert total==sum(c['bytes'] for c in h['cells'].values()) and len(by)==32 and sum(v>0 for v in by)==h['support']['arg_repos']
if r['stage']=='complete':
    assert a['exit_code']==0 and all(checked.values()) and r['elapsed_seconds']<600; ds=[]
    for pair in r['seeds'].values():
        arms=pair['arms']; assert set(arms)=={'control','redistributed'}
        for arm in arms.values():
            assert set(arm['cell_bits'])=={k for k,c in h['cells'].items() if c['targets']}; assert set(arm['repo_bits'])=={str(i) for i,v in enumerate(by) if v}
            assert all(v>0 for v in arm['cell_bits'].values()) and near(sum(arm['cell_bits'].values()),arm['bits']) and near(sum(arm['repo_bits'].values()),arm['bits']) and near(arm['bpb'],arm['bits']/total)
        c,t=arms['control'],arms['redistributed']; d=(t['bits']-c['bits'])/total; assert near(d,pair['delta_bpb']); ds.append(d)
        rd=[(t['repo_bits'][str(i)]-c['repo_bits'][str(i)])/v for i,v in enumerate(by) if v]; assert near(sum(rd)/len(rd),pair['equal_repo_mean_delta'])
    assert near(sum(ds)/2,r['mean_delta_bpb']) and r['decision']==('favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed')
else:
    assert r['decision'] is None and 'mean_delta_bpb' not in r
    if r['stage']=='no support': assert not all(checked.values()) and all('arms' not in p for p in r['seeds'].values())
    else:
        assert a['exit_code'] is None and 'killed at 600s' in a['termination']
        assert r['stage']=='loading' and not r['seeds'] and 'split' not in r and 'gates' not in r
        assert a['actual_fits']==a['complete_pairs']==0 and a['support_gates']=='not reached' and not a['split_verified']
        assert a['held_arg_bpb'] is a['mean_delta_bpb'] is None
assert a['decision']==r['decision']; print('Verified:',r['stage'],r['decision'])
