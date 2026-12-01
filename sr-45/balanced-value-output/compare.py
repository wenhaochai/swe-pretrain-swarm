"""Interleaved CPU training, equal steps and common training-wall threshold."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF,build_pair,evaluate,load,pilot


def main():
    torch.set_num_threads(2); seed=1103
    plain=load('balanced',HERE/'model.py'); full=load('quarter',HERE.parent/'quarter-attention-init/model.py');windows=load('data_recipe',HALF/'data.py').Windows
    audit={};tok,crops,conf=pilot.dataset(1024,seed=seed,crop_seed=1109,exclude_seed=(409,571,733,877,991),audit=audit)
    tok,conf,sizes,batches,a,_=build_pair(seed,full,full,windows,8,tok,crops,conf)
    assert audit['excluded_counts']==[156,181,205,203,215] and audit['excluded_repositories']==960 and audit['overlap']==0
    assert audit['confirmation_repositories']==len(conf)==16 and (sizes>0).all()
    print('fixture:',audit,'argument bytes:',int(sizes.sum()),flush=True)
    torch.manual_seed(seed);b=plain.Net(dict(dim=64,layers=8,heads=4,inter=192,vocab=tok.vocab_size,context=1024))
    for name,w in a.state_dict().items():
        v=b.state_dict()[name];expected=w
        if name.endswith('.o.weight'):expected=2*w
        elif name.endswith('.qkv.weight'):
            expected=w.clone();expected[128:]*=.5
        assert torch.equal(expected,v)
    x,p=batches[0];assert torch.equal(a.hidden(x[:,:1024]),b.hidden(x[:,:1024]))
    la,lb=a(x,p),b(x,p);assert torch.equal(la,lb);la.backward();lb.backward()
    for u,v in zip(a.blocks,b.blocks):
        assert torch.equal(v.o.weight.grad,.5*u.o.weight.grad) and u.o.weight.grad.norm()>0
        assert torch.equal(v.qkv.weight.grad[128:],2*u.qkv.weight.grad[128:]) and u.qkv.weight.grad[128:].norm()>0
    for m in (a,b):m.zero_grad(set_to_none=True)
    print('initial hidden/loss and reciprocal O/V gradient ratios verified',flush=True)
    nets=(a,b); opts=[torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.95),weight_decay=.05) for m in nets]
    totals=[0.,0.];timed=[None,None]; scores=[{},{}]; averages=[None,None];snaps=0
    for step,(x,p) in enumerate(batches,1):
        snapshot=step in (103,111,118,126,128);snaps+=snapshot
        for i in ((0,1) if step%2 else (1,0)):
            t=time.perf_counter();m=nets[i];opt=opts[i];opt.param_groups[0]['lr']=.001*min(step/16,1)*max(.1,min(1.,(1-(step-1)/128)/.25))
            opt.zero_grad(set_to_none=True);m(x,p).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            if snapshot:
                sd=m.state_dict()
                if averages[i] is None: averages[i]={k:v.clone() for k,v in sd.items()}
                else:
                    for k,v in sd.items():averages[i][k].add_((v-averages[i][k])/snaps)
                if step==128:m.load_state_dict(averages[i])
            totals[i]+=time.perf_counter()-t
            if totals[i]>=15 and timed[i] is None:
                timed[i]=dict(step=step,seconds=totals[i]);scores[i]['wall']=evaluate(m,tok,conf)
            if step in (64,128):scores[i][str(step)]=evaluate(m,tok,conf)
    ref=json.loads((HERE.parent/'quarter-init-replication/results.json').read_text());assert audit==ref['fixture'] and sizes.sum()==ref['bytes']
    assert all(timed) and all(scores[0][k].sum()/sizes.sum()==ref['scores'][k]['quarter'] for k in ('64','128'))
    with torch.no_grad():
        z=x[:,:100];h=b.hidden(z);alt=z.clone();alt[:,71:]=2;assert torch.equal(h[:,:71],b.hidden(alt)[:,:71]) and torch.equal(h,b.hidden(z))
    ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)));out={}
    for key in ('wall','64','128'):
        u,v=(s[key] for s in scores);d=v-u;out[key]=dict(quarter=u.sum()/sizes.sum(),balanced=v.sum()/sizes.sum(),delta=d.sum()/sizes.sum(),better=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist())
    r=dict(seed=seed,fixture=audit,bytes=int(sizes.sum()),wall_checkpoint_quarter_balanced=timed,training_seconds_quarter_balanced=totals,scores=out);print(r,flush=True)
    with (HERE/'results.json').open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
