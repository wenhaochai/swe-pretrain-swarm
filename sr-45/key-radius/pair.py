"""Compare headwise key normalization with preserving key magnitude at matched expected RMS."""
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
def initial_radii(net,x):
    radii=[]
    def record(module,inputs,output):
        key=output.reshape(*x.shape,3,net.blocks[0].h,-1)[:,:,1]
        r=(3*key.float().square().mean(-1)).sqrt();radii.append(dict(rms=r.square().mean().sqrt().item(),sd=r.std().item()))
    hooks=[b.qkv.register_forward_hook(record) for b in net.blocks]
    try:net.hidden(x)
    finally:
        for h in hooks:h.remove()
    return radii


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--control',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();torch.set_num_threads(2)
    assert hashlib.sha256(args.control.read_bytes()).hexdigest()=='0c697f6c52172117936a1d3fa28be598a75e3aa1b12a0680bd482a7ff8a29aad'
    ctrl=load('parallel',args.control);var=load('radius',HERE/'model.py');windows=load('train_data',HALF/'data.py').Windows;prior=json.loads((HERE.parent/'parallel-rotary/results.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,a,b=fixture(seed,ctrl,var,windows);x=batches[0][0][:,:1024];radii=initial_radii(b,x)
        ra,rb=[fit(m,batches,tok,conf) for m in (a,b)];ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
        with torch.no_grad():
            x=x[:,:100];z=b.hidden(x);edited=x.clone();edited[:,71:]=2;assert torch.equal(b.hidden(edited)[:,:71],z[:,:71]);assert torch.equal(b.hidden(x),z)
        for step in (64,128):
            ref=next(r for r in prior if r['seed']==seed and r['step']==step);base=ra[step].sum()/sizes.sum();assert base==ref['parallel_full'];d=rb[step]-ra[step]
            r=dict(seed=seed,step=step,bytes=int(sizes.sum()),control=base,radius=rb[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),improved=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),initial_scaled_key_radii=radii);print(r,flush=True);out.append(r)
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
