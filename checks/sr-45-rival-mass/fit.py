"""Strongest-rival, count-only, and pooled-strength comparison on fixed copy evidence."""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-rival-margin'))
from pair_margin import variant as tied,load,pair,with_trunk,init_check

pooled=load('rival-mass')


class Count(tied.Bonus):
    @staticmethod
    def margin(f):
        valid=f[:,:,0]!=0
        adjustment=0.5*(valid.sum(1,keepdim=True)-1).clamp_min(1).float().log()
        return torch.where(valid,tied.Bonus.margin(f)-adjustment,0.)


def check():
    g=torch.Generator().manual_seed(31);lengths=torch.randint(1,121,(64,12),generator=g).float().log1p();lengths[0,0]=math.log(121);lengths[0,1:]=math.log(2);lengths[1]=3.;mask=torch.rand(64,12,generator=g)>.4;mask[:2]=True;mask[2]=False;mask[3]=False;mask[3,3]=True
    f=torch.zeros(64,12,16);f[:,:,0]=mask;f[:,:,1]=lengths;f[:,:,2]=torch.where(mask,0.,1e5);a=pooled.Bonus.margin(f);b=Count.margin(f)
    for i in range(64):
        for k in range(12):
            rivals=lengths[i,mask[i] & (torch.arange(12)!=k)].double();x=y=0.
            if mask[i,k] and rivals.numel():
                x=float(lengths[i,k]-.5*torch.logsumexp(2*rivals,0));y=float(lengths[i,k]-rivals.max()-.5*math.log(len(rivals)))
            assert abs(a[i,k].item()-x)<2e-6 and abs(b[i,k].item()-y)<2e-6


def run(m,data,fit,conf):
    pair.old=tied;pair.new=pooled
    _,tr=pair.collect(m,data,fit,1024);cr,te=pair.collect(m,data,conf,1024);assert all(torch.equal(b[0],b[1]) and torch.equal(b[3],b[4]) for b in (tr,te))
    prior=json.loads((HERE.parent/'sr-45-margin-controls/control.json').read_text())['result'];assert prior['confirmation']==cr
    size=np.array([r['bytes'] for r in cr])*math.log(2);boot=np.random.default_rng(317).integers(len(cr),size=(10000,len(cr)));records=[]
    def stats(d):return dict(delta=d.sum()/size.sum(),better=int((d<0).sum()),interval=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]).tolist())
    for i,start in enumerate((41,71,97)):
        nats={};weights={}
        for name,mod in [('tied',tied),('count',SimpleNamespace(Bonus=Count)),('pooled',pooled)]:
            pair.old=mod;net=pair.fit_bonus(tr,start,0);v=pair.score_bonus(net,te,0);nats[name]=np.array([float(p.double().sum()) for p in v.split([r['positions'] for r in cr])]);weights[name]=net.margin_weight.item()
        assert nats['tied'].tolist()==prior['results'][i]['arms']['full']['per_doc_nats']
        rec=dict(start=start,weights=weights,comparisons={k:stats(nats[x]-nats[y]) for k,x,y in [('pool_vs_tied','pooled','tied'),('count_vs_tied','count','tied'),('pool_vs_count','pooled','count')]},per_doc_nats={k:v.tolist() for k,v in nats.items()});records.append(rec);print(start,{k:v['delta'] for k,v in rec['comparisons'].items()},flush=True)
    return dict(confirmation=cr,records=records)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',required=True,type=Path);a=p.parse_args();init_check();check();r,m=with_trunk(run)
    with a.report.open('x') as f:json.dump(dict(result=r,fixture=m),f,indent=2,allow_nan=False);f.write('\n')
