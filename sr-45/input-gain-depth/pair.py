"""Depth transfer for the full-rotary parallel model with and without 8x input gain."""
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


@torch.no_grad()
def first_block(net,x):
    stats={}
    def record(module,inputs,out):
        residual=inputs[0];stats.update(input_rms=residual.square().mean().sqrt().item(),update_rms=(out-residual).square().mean().sqrt().item())
    hook=net.blocks[0].register_forward_hook(record)
    try:net.hidden(x)
    finally:hook.remove()
    return stats


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--control',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();torch.set_num_threads(2)
    assert hashlib.sha256(args.control.read_bytes()).hexdigest()=='0c697f6c52172117936a1d3fa28be598a75e3aa1b12a0680bd482a7ff8a29aad'
    ctrl=load('parallel',args.control);var=load('gain',HERE.parent/'input-gain/model.py');windows=load('train_data',HALF/'data.py').Windows;prior=json.loads((HERE.parent/'input-gain/results.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,a,b=fixture(seed,ctrl,var,windows,layers=8);assert len(a.blocks)==len(b.blocks)==8;x=batches[0][0][:,:1024];initial=[first_block(net,x) for net in (a,b)];assert initial[1]['input_rms']==8*initial[0]['input_rms']
        ra,rb=[fit(m,batches,tok,conf) for m in (a,b)];ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
        with torch.no_grad():
            x=x[:,:100];z=b.hidden(x);edited=x.clone();edited[:,71:]=2;assert torch.equal(b.hidden(edited)[:,:71],z[:,:71]);assert torch.equal(b.hidden(x),z)
        for step in (64,128):
            ref=next(r for r in prior if r['seed']==seed and r['step']==step);base=ra[step].sum()/sizes.sum();assert sizes.sum()==ref['bytes'];d=rb[step]-ra[step]
            r=dict(seed=seed,step=step,bytes=int(sizes.sum()),control=base,gain8=rb[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),improved=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),layers=8,delta_at_three_layers=ref['delta'],delta8_minus_delta3=d.sum()/sizes.sum()-ref['delta'],initial_control_treatment=initial);print(r,flush=True);out.append(r)
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
