"""Two-fixture transfer from the supplied Qwen pilot to the four-file GPU model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];HALF=ROOT/'sr-45/qwen15-half-rotary'
sys.path[:0]=[str(HERE),str(ROOT/'sr-45/half-rotary'),str(HALF)]
from tables import load
import pilot


@torch.no_grad()
def evaluate(net,tok,confirm,*,cap=1024):
    bits=[]
    for ids,mask,_ in confirm:
        total=0.;seen=0
        for lo,hi,start,pre in pilot.bpb.plan(len(ids),cap-1,tok.bos_id,ids[0]):
            first=max(start,lo+1-int(pre));j=np.flatnonzero(mask[first:hi])+first
            if not len(j):continue
            x=torch.tensor(([tok.bos_id] if pre else [])+ids[lo:hi]);p=j-lo+int(pre)-1
            z=net.head(net.hidden(x[None])[0,p]);total+=F.cross_entropy(z,x[p+1],reduction='none').double().sum().item();seen+=len(p)
        assert seen==sum(mask);bits.append(total/math.log(2))
    return np.array(bits)


def fit(net,batches,tok,confirm,*,embedding_lr=1.):
    params=net.parameters() if embedding_lr==1. else [dict(params=[p for p in net.parameters() if p is not net.embed.weight]),dict(params=[net.embed.weight],weight_decay=.05/embedding_lr)]
    opt=torch.optim.AdamW(params,lr=.001,betas=(.9,.95),weight_decay=.05);avg=None;snaps=[];results={}
    for step,(x,picks) in enumerate(batches,1):
        lr=.001*min(step/16,1)*max(.1,min(1.,(1-(step-1)/128)/.25));opt.param_groups[0]['lr']=lr
        if embedding_lr!=1.:opt.param_groups[1]['lr']=lr*embedding_lr
        opt.zero_grad(set_to_none=True)
        net(x,picks).backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step in (103,111,118,126,128):
            sd=net.state_dict();snaps.append(step)
            if avg is None:avg={k:v.clone() for k,v in sd.items()}
            else:
                for k,v in sd.items():avg[k].add_((v-avg[k])/len(snaps))
        if step in (64,128):
            if step==128:net.load_state_dict(avg)
            results[step]=evaluate(net,tok,confirm)
    return results


def fixture(seed,full,half,windows,*,layers=3):
    tok,crops,conf=pilot.dataset(1024,seed=seed,crop_seed=301 if seed==409 else 577,exclude_seed=None if seed==409 else 409)
    sizes=np.array([r[2] for r in conf]);reference='long_context.json' if seed==409 else 'replication.json';assert sizes.tolist()==json.loads((ROOT/'sr-45/half-rotary'/reference).read_text())['bytes']
    return build_pair(seed,full,half,windows,layers,tok,crops,conf)


def build_pair(seed,full,half,windows,layers,tok,crops,conf):
    sizes=np.array([r[2] for r in conf])
    batches=[]
    for i,x in enumerate(crops):
        rows,p=windows([x.numpy()],tok,seed+13*i).batch(1,1024);assert torch.equal(torch.from_numpy(rows[0]),x);batches.append((torch.from_numpy(rows),torch.from_numpy(p)))
    cfg=dict(dim=64,layers=layers,heads=4,inter=192,vocab=tok.vocab_size,context=1024);torch.manual_seed(seed);a=full.Net(cfg);torch.manual_seed(seed);b=half.Net(cfg)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    return tok,conf,sizes,batches,a,b


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--control',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();torch.set_num_threads(2)
    assert hashlib.sha256((args.control/'model.py').read_bytes()).hexdigest()=='1cbcd985b06e8bfedab3af3bfdb36f915e1a99461a0936251615bca320fbffca'
    full,half=load('full_gpu',args.control/'model.py'),load('half_gpu',HALF/'model.py');windows=load('gpu_data',HALF/'data.py').Windows;out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,a,b=fixture(seed,full,half,windows)
        ra,rb=[fit(m,batches,tok,conf) for m in (a,b)];ix=np.random.default_rng(317).integers(16,size=(10000,16))
        for step in (64,128):
            d=rb[step]-ra[step];r=dict(seed=seed,step=step,bytes=int(sizes.sum()),full=ra[step].sum()/sizes.sum(),half=rb[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),improved=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist());out.append(r);print(r,flush=True)
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
