"""Test the rotary mask on the exact peer parallel-residual model, using matched prior serial scores."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
CHECK=HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'
sys.path.insert(0,str(CHECK))
from transfer import HALF,load,fixture,fit


def main():
    p=argparse.ArgumentParser();p.add_argument('--parallel',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    assert hashlib.sha256(a.parallel.read_bytes()).hexdigest()=='0c697f6c52172117936a1d3fa28be598a75e3aa1b12a0680bd482a7ff8a29aad'
    parallel=load('parallel_net',a.parallel);windows=load('gpu_data',HALF/'data.py').Windows;prior=json.loads((CHECK/'transfer.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,full,half=fixture(seed,parallel,parallel,windows)
        # Preserve the original angular frequencies on fast pairs, identity on slow pairs.
        d=half.cos.shape[-1];keep=torch.arange(d)%(d//2)<d//4
        half.cos[...,~keep]=1;half.sin[...,~keep]=0
        assert torch.equal(half.cos[...,keep],full.cos[...,keep]) and torch.equal(half.sin[...,keep],full.sin[...,keep])
        x,y=[fit(net,batches,tok,conf) for net in (full,half)];ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
        for step in (64,128):
            ref=next(r for r in prior if r['seed']==seed and r['step']==step);assert sizes.sum()==ref['bytes'];diff=y[step]-x[step];total=sizes.sum();pf=x[step].sum()/total;ph=y[step].sum()/total;delta=diff.sum()/total
            r=dict(seed=seed,step=step,bytes=int(total),serial_full=ref['full'],serial_half=ref['half'],parallel_full=pf,parallel_half=ph,parallel_minus_serial_full=pf-ref['full'],parallel_minus_serial_half=ph-ref['half'],half_minus_full_parallel=delta,improved=int((diff<0).sum()),interval=np.quantile(diff[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),interaction=delta-ref['delta']);out.append(r);print(r,flush=True)
    with a.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
