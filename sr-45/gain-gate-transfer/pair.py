"""Transfer the peer's identity-initialized head gate to the T1024 gain8 fixtures."""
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
    ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();torch.set_num_threads(2)
    base=HERE.parent/'input-gain/model.py';assert hashlib.sha256(base.read_bytes()).hexdigest()=='7b669621456ea0c2a48c4855057d6acbdb049c862d868028b08b3005125407ef'
    control=load('base',base);gated=load('gated',HERE/'model.py');windows=load('train_data',HALF/'data.py').Windows;prior=json.loads((HERE.parent/'input-gain-depth/results.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,a,b=fixture(seed,control,gated,windows,layers=8);x,p=batches[0];assert all(not torch.count_nonzero(l.head_gate) for l in b.blocks)
        with torch.no_grad():assert torch.equal(a.hidden(x[:,:1024]),b.hidden(x[:,:1024])) and torch.equal(a(x,p),b(x,p))
        ra,rb=[fit(m,batches,tok,conf) for m in (a,b)]
        with torch.no_grad():
            v=x[:,:100];z=b.hidden(v);alt=v.clone();alt[:,71:]=2;assert torch.equal(z[:,:71],b.hidden(alt)[:,:71]) and torch.equal(z,b.hidden(v))
            wrms=[l.head_gate.square().mean().sqrt().item() for l in b.blocks]
        ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
        for step in (64,128):
            ref=next(r for r in prior if r['seed']==seed and r['step']==step);baseline=ra[step].sum()/sizes.sum();assert baseline==ref['gain8'] and sizes.sum()==ref['bytes'];d=rb[step]-ra[step]
            rec=dict(seed=seed,step=step,bytes=int(sizes.sum()),ungated=baseline,gated=rb[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),wins=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),endpoint_gate_weight_rms=wrms);out.append(rec);print(rec,flush=True)
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
