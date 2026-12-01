"""Change only the gate-input gradient; preserve identical scoring for identical weights."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF,build_pair,fit,load,pilot


def verify(a,b,batch):
    x,p=batch
    for probe in (False,True):
        with torch.no_grad():
            for m in (a,b):
                if probe: m.blocks[-1].head_gate.copy_(torch.linspace(-.1,.1,64)[None])
        la,lb=a(x,p),b(x,p); assert torch.equal(la,lb)
        la.backward();lb.backward()
        if not probe:
            assert all(torch.equal(v.grad,w.grad) for v,w in zip(a.parameters(),b.parameters(),strict=True))
        else:
            ga,gb=(m.blocks[-1].head_gate.grad for m in (a,b)); assert torch.equal(ga,gb) and ga.norm()>0
            diff=(a.embed.weight.grad-b.embed.weight.grad).norm().item();assert diff>0
        for m in (a,b): m.zero_grad(set_to_none=True)
    with torch.no_grad():
        for m in (a,b): m.blocks[-1].head_gate.zero_()
    return diff


def main():
    torch.set_num_threads(2); seed=877
    control=load('base',HERE.parent/'shared-head-gate/model.py');treatment=load('stop',HERE/'model.py')
    windows=load('data_recipe',HALF/'data.py').Windows
    audit={};tok,crops,conf=pilot.dataset(1024,seed=seed,crop_seed=881,exclude_seed=(409,571,733),audit=audit)
    tok,conf,sizes,batches,a,b=build_pair(seed,control,treatment,windows,8,tok,crops,conf)
    prior=json.loads((HERE.parent/'shared-gate-replication/results.json').read_text());assert audit==prior[-1]['fixture'] and sizes.sum()==prior[-1]['bytes']
    diff=verify(a,b,batches[0]);print('gradient check passed',diff,flush=True)
    ra=fit(a,batches,tok,conf);assert all(ra[r['step']].sum()/sizes.sum()==r['shared'] for r in prior)
    rb=fit(b,batches,tok,conf);ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)));results=[]
    z=batches[0][0][:,:100]
    with torch.no_grad():
        a.load_state_dict(b.state_dict());out=b.hidden(z);assert torch.equal(out,a.hidden(z));alt=z.clone();alt[:,71:]=2;assert torch.equal(out[:,:71],b.hidden(alt)[:,:71]) and torch.equal(out,b.hidden(z))
    for step in (64,128):
        d=rb[step]-ra[step];r=dict(step=step,intact=ra[step].sum()/sizes.sum(),detached=rb[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),worse=int((d>0).sum()),better=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist());results.append(r);print(r,flush=True)
    with (HERE/'results.json').open('x') as f: json.dump(dict(seed=seed,bytes=int(sizes.sum()),probe_embedding_grad_difference_norm=diff,results=results),f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
