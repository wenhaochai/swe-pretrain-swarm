"""Compare token-conditioned attention scale with two parameterizations of static scales."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF,build_pair,fit,load,pilot


def main():
    torch.set_num_threads(2); seed=877
    dynamic=load('dynamic',HERE.parent/'shared-head-gate/model.py');static=load('static',HERE/'model.py')
    windows=load('data_recipe',HALF/'data.py').Windows
    audit={};tok,crops,conf=pilot.dataset(1024,seed=seed,crop_seed=881,exclude_seed=(409,571,733),audit=audit)
    prior=json.loads((HERE.parent/'shared-gate-replication/results.json').read_text())
    tok,conf,sizes,batches,a,_=build_pair(seed,dynamic,dynamic,windows,8,tok,crops,conf)
    assert audit==prior[-1]['fixture'] and int(sizes.sum())==prior[-1]['bytes']
    print('fixture ready',audit,flush=True)
    x,p=batches[0]; arms=[]
    for scale in (1.,8.):
        torch.manual_seed(seed);b=static.Net(dict(dim=64,layers=8,heads=4,inter=192,vocab=tok.vocab_size,context=1024))
        for block in b.blocks: block.scalar_multiplier=scale
        for name,v in a.state_dict().items():
            w=b.state_dict()[name];assert torch.equal(v,w.expand_as(v) if name.endswith('head_gate') else w)
        with torch.no_grad(): assert torch.equal(a.hidden(x[:,:1024]),b.hidden(x[:,:1024])) and torch.equal(a(x,p),b(x,p))
        arms.append(b)
    ref=fit(a,batches,tok,conf);assert all(ref[r['step']].sum()/sizes.sum()==r['shared'] for r in prior)
    print('dynamic control reproduced',flush=True)
    ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)));results=[]
    for b in arms:
        scores=fit(b,batches,tok,conf);scale=b.blocks[0].scalar_multiplier
        with torch.no_grad():
            gate=[(2*torch.sigmoid(scale*l.head_gate)).item() for l in b.blocks]
            z=x[:,:100];h=b.hidden(z);alt=z.clone();alt[:,71:]=2
            assert torch.equal(h[:,:71],b.hidden(alt)[:,:71]) and torch.equal(h,b.hidden(z))
        for step in (64,128):
            d=scores[step]-ref[step];r=dict(scale=scale,step=step,dynamic=ref[step].sum()/sizes.sum(),static=scores[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),nonworse=int((d<=0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),endpoint_gates=gate);results.append(r);print(r,flush=True)
    with (HERE/'results.json').open('x') as f: json.dump(dict(seed=seed,bytes=int(sizes.sum()),arms=results),f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
