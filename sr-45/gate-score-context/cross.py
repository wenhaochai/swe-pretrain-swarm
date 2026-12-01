"""Cross frozen head-gated and ungated models with the scoring-window cap."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF,load,build_pair,fit,pilot,evaluate


def extend(net):
    hd=net.cos.size(-1);phase=torch.outer(torch.arange(2048),500000**(-torch.arange(0,hd,2)/hd)).repeat(1,2)[:,None,:]
    cs,sn=phase.cos(),phase.sin();assert torch.equal(cs[:1024],net.cos) and torch.equal(sn[:1024],net.sin);net.cos,net.sin=cs,sn


def histories(ids,mask,tok,cap):
    targets=[];lengths=[]
    for lo,hi,start,pre in pilot.bpb.plan(len(ids),cap-1,tok.bos_id,ids[0]):
        first=max(start,lo+1-int(pre));j=np.flatnonzero(mask[first:hi])+first;targets.extend(j);lengths.extend(j-lo+int(pre))
    return np.array(targets),np.array(lengths)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();torch.set_num_threads(2);seed=733
    control=load('base',HERE.parent/'input-gain/model.py');gated=load('gated',HERE.parent/'gain-gate-transfer/model.py');windows=load('data_recipe',HALF/'data.py').Windows
    audit={};tok,crops,conf=pilot.dataset(1024,seed=seed,crop_seed=739,exclude_seed=(409,571),audit=audit);assert audit['excluded_counts']==[156,181] and audit['overlap']==0
    tok,conf,sizes,batches,a,b=build_pair(seed,control,gated,windows,8,tok,crops,conf);targets=long=0
    for ids,mask,_ in conf:
        i,h=histories(ids,mask,tok,1024);j,k=histories(ids,mask,tok,2048);assert np.array_equal(i,j) and len(i)==sum(mask);targets+=len(j);long+=int((k>1024).sum())
    assert long>0
    print('same targets:',targets,'with over 1024 predecessors at cap 2048:',long,flush=True)
    prior=json.loads((HERE.parent/'gate-fresh-repos/results.json').read_text());cells=[]
    for name,net in [('ungated',a),('gated',b)]:
        short=fit(net,batches,tok,conf);assert all(short[r['step']].sum()/sizes.sum()==r[name] for r in prior);extend(net);wide=evaluate(net,tok,conf,cap=2048);cells.extend((short[128],wide))
    a1,a2,b1,b2=cells;ix=np.random.default_rng(317).integers(16,size=(10000,16))
    def paired(d):return dict(bpb=d.sum()/sizes.sum(),negative=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist())
    rec=dict(seed=seed,bytes=int(sizes.sum()),targets=targets,over1024=long,scores={k:v.sum()/sizes.sum() for k,v in zip(('ungated1024','ungated2048','gated1024','gated2048'),cells)},gate1024=paired(b1-a1),gate2048=paired(b2-a2),ungated_context=paired(a2-a1),gated_context=paired(b2-b1),interaction=paired((b2-a2)-(b1-a1)));print(rec,flush=True)
    with args.report.open('x') as f:json.dump(rec,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
