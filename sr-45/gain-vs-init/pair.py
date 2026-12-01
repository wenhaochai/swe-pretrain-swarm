"""Distinguish initial forward scale from continual embedding gain during fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF,load,fixture,fit


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--control',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();torch.set_num_threads(2)
    assert hashlib.sha256(args.control.read_bytes()).hexdigest()=='0c697f6c52172117936a1d3fa28be598a75e3aa1b12a0680bd482a7ff8a29aad'
    plain=load('parallel',args.control);gain=load('gain',HERE.parent/'input-gain/model.py');windows=load('train_data',HALF/'data.py').Windows
    prior=json.loads((HERE.parent/'input-gain/results.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,a,b=fixture(seed,gain,plain,windows);x,p=batches[0]
        with torch.no_grad():
            b.embed.weight.mul_(8);initial=b.embed.weight.clone();assert torch.equal(a.hidden(x[:,:1024]),b.hidden(x[:,:1024]))
        la,lb=a(x,p),b(x,p);assert torch.equal(la,lb);la.backward();lb.backward()
        assert torch.equal(a.embed.weight.grad,8*b.embed.weight.grad)
        for (na,wa),(nb,wb) in zip(a.named_parameters(),b.named_parameters()):
            assert na==nb
            if na!='embed.weight':assert torch.equal(wa.grad,wb.grad)
        for net in (a,b):net.zero_grad(set_to_none=True)
        ra,rb=[fit(net,batches,tok,conf) for net in (a,b)]
        with torch.no_grad():
            rms_change=[(w-initial).square().mean().sqrt().item() for w in (8*a.embed.weight,b.embed.weight)]
            v=x[:,:100];z=b.hidden(v);alt=v.clone();alt[:,71:]=2;assert torch.equal(z[:,:71],b.hidden(alt)[:,:71]) and torch.equal(z,b.hidden(v))
        ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
        for step in (64,128):
            ref=next(r for r in prior if r['seed']==seed and r['step']==step);permanent=ra[step].sum()/sizes.sum();assert permanent==ref['gain8'] and sizes.sum()==ref['bytes'];d=rb[step]-ra[step];folded=rb[step].sum()/sizes.sum()
            rec=dict(seed=seed,step=step,bytes=int(sizes.sum()),permanent=permanent,folded=folded,folded_minus_permanent=d.sum()/sizes.sum(),permanent_wins=int((d>0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),folded_minus_ordinary=folded-ref['control'],endpoint_effective_embedding_rms_change=rms_change);out.append(rec);print(rec,flush=True)
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
