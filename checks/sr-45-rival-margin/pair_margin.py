"""Paired single-parameter ablation on frozen depth-twenty copy evidence."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-implied-overlap'))
from bench import load
from replicate import with_trunk
import pair

parent=load('implied-overlap'); variant=load('rival-margin')


def init_check():
    x=torch.zeros(5,12,16); expected=torch.zeros(5,12)
    for i,(vals,margin) in enumerate([([],[]),([1],[0]),([2,2],[0,0]),([1,3,3],[-2,0,0]),([4,3,1],[1,-1,-3])]):
        for k,v in enumerate(vals):x[i,k,0]=1;x[i,k,1+k%2]=v
        expected[i,:len(vals)]=torch.tensor(margin)
    x[:,11,2]=90;assert torch.equal(variant.Bonus.margin(x),expected)
    torch.manual_seed(17);a=parent.Bonus();torch.manual_seed(17);b=variant.Bonus()
    assert torch.equal(a(x),b(x)) and all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    restored=variant.Bonus();restored.load_state_dict({k:torch.tensor(v.tolist()) for k,v in b.state_dict().items()});assert torch.equal(restored(x),b(x))


def run(m,data,fit,conf):
    pair.old=parent;pair.new=variant
    _,tr=pair.collect(m,data,fit,1024);cr,te=pair.collect(m,data,conf,1024)
    assert all(torch.equal(batch[0],batch[1]) and torch.equal(batch[3],batch[4]) for batch in (tr,te))
    old=json.loads((HERE.parent/'sr-45-diverse-tail/fit.json').read_text())['results']['vs_plain10']['plain20'];size=np.array([r['bytes'] for r in cr])*math.log(2);boot=np.random.default_rng(317).integers(len(cr),size=(10000,len(cr)));records=[]
    for i,start in enumerate((41,71,97)):
        out=[]
        for arm,mod in enumerate((parent,variant)):
            pair.old=mod;net=pair.fit_bonus(tr,start,arm);diff=pair.score_bonus(net,te,arm);out.append(np.array([float(v.double().sum()) for v in diff.split([r['positions'] for r in cr])]))
        a,b=out;assert a.tolist()==old['results'][i]['extra_nats_new'];d=b-a;base=sum(r['base_nats'] for r in cr)
        rec=dict(start=start,parent=(base+a.sum())/size.sum(),variant=(base+b.sum())/size.sum(),delta=d.sum()/size.sum(),margin_weight=net.margin_weight.item(),improved=int((d<0).sum()),conditional_ci=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]).tolist(),per_doc_delta_nats=d.tolist());records.append(rec);print(start,rec['delta'],rec['margin_weight'],flush=True)
    return dict(records=records,confirmation=cr)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',required=True,type=Path);a=p.parse_args();init_check();result,meta=with_trunk(run)
    with a.report.open('x') as f:json.dump(dict(result=result,fixture=meta),f,indent=2,allow_nan=False);f.write('\n')
