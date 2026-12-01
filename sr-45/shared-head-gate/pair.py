"""Train one token-dependent scale shared by all heads versus per-head scaling."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF,load,build_pair,fit,pilot


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();torch.set_num_threads(2)
    base=HERE.parent/'gain-gate-transfer/model.py';assert hashlib.sha256(base.read_bytes()).hexdigest()=='28623ed2fe38328a4ccff52c634d8921952a607621b42d43f8ec258b596cde58'
    control=load('base',base);shared=load('shared',HERE/'model.py');windows=load('train_data',HALF/'data.py').Windows;out=[]
    for seed in (733,):
        audit={};tok,crops,conf=pilot.dataset(1024,seed=seed,crop_seed=739,exclude_seed=(409,571),audit=audit)
        assert audit['excluded_counts']==[156,181] and audit['overlap']==0 and audit['confirmation_repositories']==16
        print('fixture:',audit,flush=True)
        tok,conf,sizes,batches,a,_=build_pair(seed,control,control,windows,8,tok,crops,conf);x,p=batches[0]
        torch.manual_seed(seed);b=shared.Net(dict(dim=64,layers=8,heads=4,inter=192,vocab=tok.vocab_size,context=1024));prior=json.loads((HERE.parent/'gate-fresh-repos/results.json').read_text())
        for k,w in a.state_dict().items():
            v=b.state_dict()[k];assert torch.equal(w,v.expand_as(w) if k.endswith('head_gate') else v)
        assert all(l.head_gate.shape==(1,64) for l in b.blocks)
        with torch.no_grad():assert torch.equal(a.hidden(x[:,:1024]),b.hidden(x[:,:1024])) and torch.equal(a(x,p),b(x,p))
        ra,rb=[fit(m,batches,tok,conf) for m in (a,b)]
        with torch.no_grad():
            v=x[:,:100];z=b.hidden(v);alt=v.clone();alt[:,71:]=2;assert torch.equal(z[:,:71],b.hidden(alt)[:,:71]) and torch.equal(z,b.hidden(v))
            wrms=[l.head_gate.square().mean().sqrt().item() for l in b.blocks]
        ix=np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
        for step in (64,128):
            ref=next(r for r in prior if r['step']==step);baseline=ra[step].sum()/sizes.sum();assert baseline==ref['gated'] and sizes.sum()==ref['bytes'];d=rb[step]-ra[step]
            rec=dict(seed=seed,step=step,bytes=int(sizes.sum()),per_head=baseline,shared=rb[step].sum()/sizes.sum(),delta=d.sum()/sizes.sum(),wins=int((d<0).sum()),nonworse=int((d<=0).sum()),shared_minus_ungated=rb[step].sum()/sizes.sum()-ref['ungated'],interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),endpoint_gate_weight_rms=wrms,fixture=audit);out.append(rec);print(rec,flush=True)
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
