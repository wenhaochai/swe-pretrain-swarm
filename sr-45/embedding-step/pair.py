"""Ordinary small embedding initialization, with and without a larger embedding AdamW step."""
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
    plain=load('parallel',args.control);windows=load('train_data',HALF/'data.py').Windows
    prior=json.loads((HERE.parent/'input-gain/results.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,a,b=fixture(seed,plain,plain,windows);x,p=batches[0];initial=b.embed.weight.detach().clone()
        with torch.no_grad():assert torch.equal(a(x,p),b(x,p))
        ra=fit(a,batches,tok,conf);rb=fit(b,batches,tok,conf,embedding_lr=8.)
        with torch.no_grad():
            change=[(net.embed.weight-initial).square().mean().sqrt().item() for net in (a,b)]
            v=x[:,:100];z=b.hidden(v);alt=v.clone();alt[:,71:]=2;assert torch.equal(z[:,:71],b.hidden(alt)[:,:71]) and torch.equal(z,b.hidden(v))
        ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
        for step in (64,128):
            ref=next(r for r in prior if r['seed']==seed and r['step']==step);base=ra[step].sum()/sizes.sum();fast=rb[step].sum()/sizes.sum();assert base==ref['control'] and sizes.sum()==ref['bytes'];d=rb[step]-ra[step]
            rec=dict(seed=seed,step=step,bytes=int(sizes.sum()),ordinary=base,fast=fast,fast_minus_ordinary=d.sum()/sizes.sum(),wins=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),fast_minus_permanent=fast-ref['gain8'],endpoint_embedding_rms_change=change);out.append(rec);print(rec,flush=True)
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
