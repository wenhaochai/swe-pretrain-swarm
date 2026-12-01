"""Compare all four fit-history combinations while holding score windows fixed."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from split_history import split_collect,parent,variant,pair,with_trunk


def run(m,data,fit,conf):
    prior=json.loads((HERE/'transfer.json').read_text())['result'];ref=json.loads((HERE/'split_history.json').read_text())['result'];pair.old=parent;pair.new=variant
    cr,te=pair.collect(m,data,conf,1024);assert cr==prior['docs']['1024'];tr={}
    for nc,rc in ((256,1024),(1024,256)):
        h,counts=split_collect(m,data,fit,prior['fitdocs'],neural_cap=nc,copy_cap=rc);docs,r=pair.collect(m,data,fit,rc)
        assert docs==prior['fitdocs'][str(rc)] and counts==[d['positions'] for d in docs] and torch.equal(h[0][:,:,:14],r[0][:,:,:14]) and torch.equal(h[3],r[3]);tr[nc]=h
    pair.old=variant;size=np.array([r['bytes'] for r in cr])*math.log(2);base=sum(r['base_nats'] for r in cr);boot=np.random.default_rng(317).integers(len(cr),size=(10000,len(cr)));results=[]
    for i,start in enumerate((41,71,97)):
        row=ref['results'][i];assert row['start']==start;ns={};scores={}
        for nc in tr:
            net=pair.fit_bonus(tr[nc],start,1);v=pair.score_bonus(net,te,1);ns[nc]=np.array([float(p.double().sum()) for p in v.split([r['positions'] for r in cr])]);scores[nc]=(base+ns[nc].sum())/size.sum()
        cl,nl=scores[256],scores[1024];assert cl==row['hybrid'];short,full=row['short'],row['full'];d=ns[256]-ns[1024];ci=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]);rec=dict(start=start,short=short,long_copy_only=cl,long_neural_only=nl,full=full,copy_minus_neural=cl-nl,ci_copy_minus_neural=ci.tolist(),copy_better_sessions=int((d<0).sum()),neural_recovered=(short-nl)/(short-full),copy_recovered=row['recovered'],interaction=full-cl-nl+short);results.append(rec);print(rec,flush=True)
    return dict(results=results,confirmation_bytes=sum(r['bytes'] for r in cr))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();r,m=with_trunk(run)
    with a.report.open('x') as f:json.dump(dict(result=r,fixture=m),f,indent=2,allow_nan=False);f.write('\n')
