"""Separate winner, loser and absolute-length effects on the signed margin fixture."""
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
from pair_margin import parent,variant,load,with_trunk,pair,init_check


class Winner(variant.Bonus):
    @staticmethod
    def margin(f):return variant.Bonus.margin(f).clamp_min(0.)


class Own(variant.Bonus):
    @staticmethod
    def margin(f):
        valid=f[:,:,0]!=0
        return torch.where(valid & (valid.sum(1,keepdim=True)>1),torch.maximum(f[:,:,1],f[:,:,2]),0.)


def run(m,data,fit,conf):
    pair.old=parent;pair.new=variant
    _,tr=pair.collect(m,data,fit,1024);cr,te=pair.collect(m,data,conf,1024)
    assert all(torch.equal(b[0],b[1]) and torch.equal(b[3],b[4]) for b in (tr,te))
    neg=load('margin-controls');f=te[0];assert torch.equal(Winner.margin(f)+neg.Bonus.margin(f),variant.Bonus.margin(f));assert not (Own.margin(f)[f[:,:,0]==0]!=0).any()
    prior=json.loads((HERE.parent/'sr-45-rival-margin/pair_margin.json').read_text())['result'];old=json.loads((HERE.parent/'sr-45-diverse-tail/fit.json').read_text())['results']['vs_plain10']['plain20'];assert prior['confirmation']==cr
    size=np.array([r['bytes'] for r in cr])*math.log(2);boot=np.random.default_rng(317).integers(len(cr),size=(10000,len(cr)));results=[]
    def stats(d):return dict(delta=float(d.sum()/size.sum()),better=int((d<0).sum()),interval=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]).tolist())
    for i,start in enumerate((41,71,97)):
        losses={}; weights={}
        for name,mod in [('none',parent),('full',variant),('winner',SimpleNamespace(Bonus=Winner)),('loser',neg),('own',SimpleNamespace(Bonus=Own))]:
            pair.old=mod; net=pair.fit_bonus(tr,start,0);v=pair.score_bonus(net,te,0);losses[name]=np.array([float(p.double().sum()) for p in v.split([r['positions'] for r in cr])]);weights[name]=None if name=='none' else net.margin_weight.item()
        assert losses['none'].tolist()==old['results'][i]['extra_nats_new'] and (losses['full']-losses['none']).tolist()==prior['records'][i]['per_doc_delta_nats']
        rec={}
        for name,y in losses.items():
            d=y-losses['none'];rec[name]=dict(vs_none=stats(d),vs_full=stats(y-losses['full']),fraction=d.sum()/(losses['full']-losses['none']).sum(),weight=weights[name],per_doc_nats=y.tolist())
        print(start,{n:round(v['fraction'],4) for n,v in rec.items()},flush=True);results.append(dict(start=start,arms=rec))
    return dict(confirmation=cr,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();init_check();r,m=with_trunk(run)
    with a.report.open('x') as f:json.dump(dict(result=r,fixture=m),f,indent=2,allow_nan=False);f.write('\n')
