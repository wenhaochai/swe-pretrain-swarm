"""Paired first-layer value residual on the parallel Qwen model."""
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
    p=argparse.ArgumentParser();p.add_argument('--control',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    assert hashlib.sha256(a.control.read_bytes()).hexdigest()=='0c697f6c52172117936a1d3fa28be598a75e3aa1b12a0680bd482a7ff8a29aad'
    ctrl=load('ctrl',a.control);variant=load('variant',HERE/'model.py');windows=load('data_recipe',HALF/'data.py').Windows;prior=json.loads((HERE.parent/'parallel-rotary/results.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,m,n=fixture(seed,ctrl,variant,windows);r,p=batches[0];v=r[:,:100].clone();assert torch.equal(m.hidden(v),n.hidden(v));loss=n(r,p);assert torch.equal(loss,m(r,p));loss.backward();g=[float(b.value_gate.grad) for b in list(n.blocks)[1:]];assert all(np.isfinite(g)) and all(g);n.zero_grad(set_to_none=True)
        x,y=[fit(net,batches,tok,conf) for net in (m,n)];ix=np.random.default_rng(317).integers(16,size=(10000,16));gates=[b.value_gate.tanh().item() for b in list(n.blocks)[1:]]
        with torch.no_grad():
            z=n.hidden(v);v[:,71:]=2;assert torch.equal(z[:,:71],n.hidden(v)[:,:71]);assert torch.equal(n.hidden(r[:,:100]),z)
        for step in (64,128):
            ref=next(t for t in prior if t['seed']==seed and t['step']==step);base=x[step].sum()/sizes.sum();assert base==ref['parallel_full'];d=y[step]-x[step];rec=dict(seed=seed,step=step,bytes=int(sizes.sum()),control=base,treatment=y[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),improved=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),initial_gate_grads=g,endpoint_gates=gates);out.append(rec);print(rec,flush=True)
    with a.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
