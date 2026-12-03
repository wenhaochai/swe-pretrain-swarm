"""Observe held repo membership and bit vectors during an exact, pinned train-only replay."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent.parent/'data-v2-crop-held-bigram';orig=root/'held.py';ref=root/'checked.json'
assert hashlib.sha256(orig.read_bytes()).hexdigest()=='eb9b4e2897c83264d71ec2ccd7f9468cb95b3c774252d650865526a52f08b891'
assert hashlib.sha256(ref.read_bytes()).hexdigest()=='0262324aef9440b9bd591f79ba4cd219e7681c5ce09ed3338eb6f41afb8c9288'
src=orig.read_text();sink="with out.open('x') as f:";assert src.count(sink)==1;src=src[:src.index(sink)]
ns={'held_keys':[], 'arm_bits':{}}
for old,new in [('he_repos.add(repo);','held_keys.append(repo);he_repos.add(repo);'),("result['arms'][name]['fit_pairs']=len(X)","result['arms'][name]['fit_pairs']=len(X);arm_bits[name]=bits.copy()")]:
    assert src.count(old)==1;src=src.replace(old,new)
exec(compile(src,str(orig),'exec'),ns);assert ns['result']==json.loads(ref.read_bytes())
labels,index=np.unique(ns['held_keys'],return_inverse=True);group=np.repeat(index,[len(entry[0]) for entry in ns['held']]);delta=ns['arm_bits']['choice']-ns['arm_bits']['native'];size=ns['tok'].pb_lens[ns['y']];assert len(group)==len(size)==len(delta)
ng=len(labels);rng=np.random.default_rng(64121);draw=rng.integers(0,ng,(4096,ng));summary={}
for role,mask in [('all',ns['c']>=0),('synth',ns['c']==6),('copy',ns['c']==7)]:
    d=np.bincount(group[mask],weights=delta[mask],minlength=ng);b=np.bincount(group[mask],weights=size[mask],minlength=ng);active=b>0
    ratio=d.sum()/b.sum();macro=(d[active]/b[active]).mean();loo=(d.sum()-d)/(b.sum()-b);boot_d=d[draw].sum(1);boot_b=b[draw].sum(1);assert (boot_b>0).all()
    arms=ns['result']['arms'];assert abs(ratio-(arms['choice'][role]['bits_per_piece_byte']-arms['native'][role]['bits_per_piece_byte']))<1e-10
    summary[role]=dict(pooled=ratio,macro=macro,improved=int((d[active]<0).sum()),worsened=int((d[active]>0).sum()),ties=int((d[active]==0).sum()),contributing=int(active.sum()),leave_one_out=[loo.min(),loo.max()],bootstrap_percentile_95=np.quantile(boot_d/boot_b,[.025,.975]).tolist())
with ns['out'].open('x') as f:json.dump(dict(original_fully_reproduced=True,train_stats=ns['result']['stats'],seed=64121,bootstrap_draws=4096,roles=summary),f,indent=2);f.write('\n')
