"""Fit positive and negative slopes jointly, against the tied signed-gap parent."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-rival-margin'))
from pair_margin import variant as tied,load,pair,with_trunk,init_check

untied=load('untied-margin')


def run(m,data,fit,conf):
    pair.old=tied;pair.new=untied
    _,tr=pair.collect(m,data,fit,1024);cr,te=pair.collect(m,data,conf,1024)
    assert all(torch.equal(b[0],b[1]) and torch.equal(b[3],b[4]) for b in (tr,te))
    prior=json.loads((HERE.parent/'sr-45-margin-controls/control.json').read_text())['result'];assert prior['confirmation']==cr
    size=np.array([r['bytes'] for r in cr])*math.log(2);boot=np.random.default_rng(317).integers(len(cr),size=(10000,len(cr)));records=[]
    for i,start in enumerate((41,71,97)):
        ns=[];nets=[]
        for a,mod in enumerate((tied,untied)):
            pair.old=mod;net=pair.fit_bonus(tr,start,a);nets.append(net);v=pair.score_bonus(net,te,a);ns.append(np.array([float(p.double().sum()) for p in v.split([r['positions'] for r in cr])]))
        x,y=nets;left,right=ns;assert left.tolist()==prior['results'][i]['arms']['full']['per_doc_nats']
        # Equal slopes must express the fitted parent, including clipping and padded IDs.
        check=untied.Bonus();check.net.load_state_dict(x.net.state_dict())
        with torch.no_grad():
            check.winner_weight.copy_(x.margin_weight);check.loser_weight.copy_(x.margin_weight);assert torch.equal(check(te[0]),x(te[0]))
            clone=untied.Bonus();clone.load_state_dict({k:torch.as_tensor(v.tolist()) for k,v in y.state_dict().items()});assert torch.equal(clone(te[1]),y(te[1]))
        d=right-left;r=dict(start=start,delta=d.sum()/size.sum(),better=int((d<0).sum()),ci=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]).tolist(),tied=x.margin_weight.item(),winner=y.winner_weight.item(),loser=y.loser_weight.item(),per_doc_delta_nats=d.tolist());records.append(r);print(start,r['delta'],r['winner'],r['loser'],flush=True)
    return dict(confirmation=cr,records=records)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--report',type=Path,required=True);args=a.parse_args();init_check();r,m=with_trunk(run)
    with args.report.open('x') as f:json.dump(dict(result=r,fixture=m),f,indent=2,allow_nan=False);f.write('\n')
