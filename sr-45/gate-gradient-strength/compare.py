"""Cross gate input derivatives 0/1/2 with a common identity forward mapping."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF,build_pair,fit,load,pilot


def verify(nets,batch):
    x,p=batch
    for probe in (False,True):
        for m in nets:
            if probe:
                with torch.no_grad(): m.blocks[-1].head_gate.copy_(torch.linspace(-.1,.1,64)[None])
        losses=[m(x,p) for m in nets];assert all(torch.equal(l,losses[0]) for l in losses)
        for l in losses: l.backward()
        if not probe:
            for ps in zip(*(m.parameters() for m in nets),strict=True):assert all(torch.equal(v.grad,ps[0].grad) for v in ps)
        else:
            gs=[m.blocks[-1].head_gate.grad for m in nets];assert gs[0].norm()>0 and all(torch.equal(g,gs[0]) for g in gs)
            a,b,c=[m.embed.weight.grad for m in nets];err=((c-b)-(b-a)).norm()/(b-a).norm();assert err<1e-4
        for m in nets:m.zero_grad(set_to_none=True)
    with torch.no_grad():
        for m in nets:m.blocks[-1].head_gate.zero_()
    return err.item()


def main():
    torch.set_num_threads(2);seed=733
    base=load('intact',HERE.parent/'shared-head-gate/model.py');stop=load('stop',HERE.parent/'gate-input-gradient/model.py');double=load('double',HERE/'model.py');windows=load('data_recipe',HALF/'data.py').Windows
    audit={};tok,crops,conf=pilot.dataset(1024,seed=seed,crop_seed=739,exclude_seed=(409,571),audit=audit)
    tok,conf,sizes,batches,a,b=build_pair(seed,base,stop,windows,8,tok,crops,conf)
    torch.manual_seed(seed);c=double.Net(dict(dim=64,layers=8,heads=4,inter=192,vocab=tok.vocab_size,context=1024));assert all(torch.equal(v,c.state_dict()[k]) for k,v in a.state_dict().items())
    prior=json.loads((HERE.parent/'shared-head-gate/results.json').read_text());assert prior[-1]['fixture']==audit and sizes.sum()==prior[-1]['bytes']
    err=verify((b,a,c),batches[0]);print('gradient linearity relative error:',err,flush=True)
    ref=fit(a,batches,tok,conf);assert all(ref[r['step']].sum()/sizes.sum()==r['shared'] for r in prior)
    results=[];ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
    for strength,m in [(0,b),(2,c)]:
        scores=fit(m,batches,tok,conf)
        with torch.no_grad():
            x=batches[0][0][:,:100];a.load_state_dict(m.state_dict());h=m.hidden(x);assert torch.equal(h,a.hidden(x));alt=x.clone();alt[:,71:]=2;assert torch.equal(h[:,:71],m.hidden(alt)[:,:71]) and torch.equal(h,m.hidden(x))
        for step in (64,128):
            d=scores[step]-ref[step];r=dict(strength=strength,step=step,intact=ref[step].sum()/sizes.sum(),treatment=scores[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),better=int((d<0).sum()),worse=int((d>0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist());results.append(r);print(r,flush=True)
    with (HERE/'results.json').open('x') as f:json.dump(dict(seed=seed,bytes=int(sizes.sum()),linearity_error=err,results=results),f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__': main()
