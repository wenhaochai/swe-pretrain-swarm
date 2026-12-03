"""Pinned train-only replay adding novel-argument (category-6) crop choice alongside native and 6+7 choice."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent.parent/'data-v2-crop-held-bigram';orig=root/'held.py';ref=root/'checked.json'
assert hashlib.sha256(orig.read_bytes()).hexdigest()=='eb9b4e2897c83264d71ec2ccd7f9468cb95b3c774252d650865526a52f08b891'
assert hashlib.sha256(ref.read_bytes()).hexdigest()=='0262324aef9440b9bd591f79ba4cd219e7681c5ce09ed3338eb6f41afb8c9288'
src=orig.read_text();sink="with out.open('x') as f:";assert src.count(sink)==1;src=src[:src.index(sink)]
ns={'held_keys':[],'arm_bits':{},'fit_roles':{}}
reps=[
    ('he_repos.add(repo);','held_keys.append(repo);he_repos.add(repo);'),
    ("choose=np.count_nonzero((second[2]==6)|(second[2]==7))>np.count_nonzero((first[2]==6)|(first[2]==7));stats['switches']+=int(choose);train.append((first[:2],second[:2] if choose else first[:2]))",
     "choose=np.count_nonzero((second[2]==6)|(second[2]==7))>np.count_nonzero((first[2]==6)|(first[2]==7));novel=np.count_nonzero(second[2]==6)>np.count_nonzero(first[2]==6);stats['switches']+=int(choose);stats['novel_switches']+=int(novel);stats['choice_agree']+=int(choose==novel);train.append((first,second if choose else first,second if novel else first))"),
    ("for arm,name in enumerate(('native','choice')):", "for arm,name in enumerate(('native','choice','novel')):"),
    ("result['arms'][name]['fit_pairs']=len(X)","result['arms'][name]['fit_pairs']=len(X);arm_bits[name]=bits.copy();C=np.concatenate([z[arm][2] for z in train]);fit_roles[name]=dict(valid=len(C),synth=int((C==6).sum()),copy=int((C==7).sum()))")
]
for old,new in reps:
    assert src.count(old)==1;src=src.replace(old,new)
exec(compile(src,str(orig),'exec'),ns)
base=json.loads(ref.read_bytes());assert {k:ns['result']['arms'][k] for k in ('native','choice')}==base['arms']
assert {k:v for k,v in ns['result']['stats'].items() if k in base['stats']}==base['stats']
labels,index=np.unique(ns['held_keys'],return_inverse=True);group=np.repeat(index,[len(entry[0]) for entry in ns['held']]);size=ns['tok'].pb_lens[ns['y']]
ng=len(labels);rng=np.random.default_rng(64121);draw=rng.integers(0,ng,(4096,ng));deltas={}
for cand in ('choice','novel'):
    delta=ns['arm_bits'][cand]-ns['arm_bits']['native'];deltas[cand]={}
    for role,mask in [('all',ns['c']>=0),('synth',ns['c']==6),('copy',ns['c']==7)]:
        d=np.bincount(group[mask],weights=delta[mask],minlength=ng);b=np.bincount(group[mask],weights=size[mask],minlength=ng);active=b>0
        pooled=d.sum()/b.sum();assert abs(pooled-(ns['result']['arms'][cand][role]['bits_per_piece_byte']-ns['result']['arms']['native'][role]['bits_per_piece_byte']))<1e-10
        deltas[cand][role]=dict(pooled=float(pooled),equal_repo_mean=float((d[active]/b[active]).mean()),improved=int((d[active]<0).sum()),worsened=int((d[active]>0).sum()),ties=int((d[active]==0).sum()),contributing=int(active.sum()),bootstrap_percentile_95=np.quantile(d[draw].sum(1)/b[draw].sum(1),[.025,.975]).tolist())
with ns['out'].open('x') as f:json.dump(dict(original_arms_reproduced=True,stats=dict(ns['result']['stats']),fit_roles=ns['fit_roles'],arms=ns['result']['arms'],deltas_vs_native=deltas),f,indent=2);f.write('\n')
