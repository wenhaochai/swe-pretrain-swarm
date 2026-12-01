"""Fit and score signed/no-margin copy residuals at crossed context limits."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pair_margin import parent,variant,pair,with_trunk


def run(m,data,fit,conf):
    caps=(256,1024);arms=(parent,variant);train={};test={};docs={};fitdocs={}
    pair.old=parent;pair.new=variant
    for cap in caps:
        fitdocs[cap],train[cap]=pair.collect(m,data,fit,cap);docs[cap],test[cap]=pair.collect(m,data,conf,cap)
        assert all(torch.equal(b[0],b[1]) and torch.equal(b[3],b[4]) for b in (train[cap],test[cap]))
    for split in (docs,fitdocs):
        sig=lambda cap:[(r['source_id'],r['bytes'],r['targets']) for r in split[cap]]
        assert sig(256)==sig(1024)
    prior=json.loads((HERE/'pair_margin.json').read_text())['result'];assert prior['confirmation']==docs[1024]
    plain=json.loads((HERE.parent/'sr-45-diverse-tail/fit.json').read_text())['results']['vs_plain10']['plain20']['results']
    size=np.array([r['bytes'] for r in docs[1024]])*math.log(2);boot=np.random.default_rng(317).integers(len(size),size=(10000,len(size)));results=[]
    def stats(d):return dict(delta=d.sum()/size.sum(),better=int((d<0).sum()),interval=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]).tolist())
    for i,start in enumerate((41,71,97)):
        losses={};cells=[];weights={}
        for fc in caps:
            nets=[]
            for a,mod in enumerate(arms):
                pair.old=mod;nets.append(pair.fit_bonus(train[fc],start,a))
            weights[fc]=nets[1].margin_weight.item()
            for tc in caps:
                v=[]
                for a,net in enumerate(nets):
                    y=pair.score_bonus(net,test[tc],a);v.append(np.array([float(p.double().sum()) for p in y.split([r['positions'] for r in docs[tc]])]))
                base=sum(r['base_nats'] for r in docs[tc]);losses[fc,tc]=v;cells.append(dict(fit_cap=fc,score_cap=tc,bpb=[(base+p.sum())/size.sum() for p in v],margin=stats(v[1]-v[0])))
        x,y=losses[1024,1024];assert x.tolist()==plain[i]['extra_nats_new'] and (y-x).tolist()==prior['records'][i]['per_doc_delta_nats']
        short,long=losses[256,1024],losses[1024,1024]; retention=(short[1]-short[0]).sum()/(long[1]-long[0]).sum()
        penalties={name:stats(short[a]-long[a]) for a,name in enumerate(('plain','signed'))};results.append(dict(start=start,cells=cells,retained=retention,penalties_at_1024=penalties,margin_weights=weights));print(start,retention,[(c['fit_cap'],c['score_cap'],round(c['margin']['delta'],6)) for c in cells],flush=True)
    return dict(docs=docs,fitdocs=fitdocs,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();r,m=with_trunk(run)
    with a.report.open('x') as f:json.dump(dict(result=r,fixture=m),f,indent=2,allow_nan=False);f.write('\n')
