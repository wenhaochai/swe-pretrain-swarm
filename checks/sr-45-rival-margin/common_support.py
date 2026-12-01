"""Control for fit sample count when a short window misses candidate-bearing positions."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from split_history import windows,parent,variant,pair,with_trunk


def subsamples(m,data,fit,docs):
    off=np.load(data/'train/offsets.npy');src=np.memmap(data/'train/tokens.bin',np.uint32,'r');dec=pair.SourceDecoder(str(data/'tokenizer.json'))
    rng=np.random.default_rng(875);common=[];random=[];counts=[];offset=0
    for i,row in zip(fit,docs):
        text=dec.decode_body(src,*map(int,off[i]))[0];ids=list(m.tokenize(text));offs=pair.decode_offsets(m,ids,text);assert offs is not None
        sc=pair.score;sp=sc.tool_args_spans(text,sc.tool_call_spans(text,sc.assistant_spans(text)));mask=sc.model_output_mask(text,offs,sp)
        positions=[]
        for cap in (256,1024):
            keys=[]
            for x,q,j in windows(ids,mask,m,cap):
                p,_,_=variant.candidates(x,m.tok);keys.extend(j[np.isin(q,p)])
            keys=np.array(keys,dtype=int);assert np.all(np.diff(keys)>0);positions.append(keys)
        short,long=positions;keep=np.flatnonzero(np.isin(long,short));n=len(keep);assert row['source_id']==i and row['positions']==len(long)
        common.extend(offset+keep);random.extend(offset+np.sort(rng.choice(len(long),size=n,replace=False)));offset+=len(long);counts.append(dict(source=i,long=len(long),short=len(short),common=n))
    return torch.tensor(common),torch.tensor(random),counts


def run(m,data,fit,conf):
    pair.old=parent;pair.new=variant;fr,tr=pair.collect(m,data,fit,1024);cr,te=pair.collect(m,data,conf,1024);k,r,counts=subsamples(m,data,fit,fr);pair.old=variant
    sets=[tr,[t[k] for t in tr],[t[r] for t in tr]];prior=json.loads((HERE/'pair_margin.json').read_text())['result'];assert prior['confirmation']==cr
    sizes=np.array([row['bytes'] for row in cr])*math.log(2);base=sum(row['base_nats'] for row in cr);boot=np.random.default_rng(317).integers(len(cr),size=(10000,len(cr)));results=[]
    for start,ref in zip((41,71,97),prior['records']):
        vals=[]
        for train in sets:
            loss=pair.score_bonus(pair.fit_bonus(train,start,1),te,1);vals.append(np.array([float(a.double().sum()) for a in loss.split([row['positions'] for row in cr])]))
        full,common,rand=[(base+a.sum())/sizes.sum() for a in vals];assert full==ref['variant'];diff=vals[1]-vals[2]
        rec=dict(start=start,full=full,common=common,random=rand,common_minus_random=common-rand,common_worse_sessions=int((diff>0).sum()),interval=np.quantile(diff[boot].sum(1)/sizes[boot].sum(1),[.025,.975]).tolist());results.append(rec);print(rec,flush=True)
    return dict(results=results,fit_counts=counts,bytes=sum(row['bytes'] for row in cr))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);args=p.parse_args();res,meta=with_trunk(run)
    with args.report.open('x') as f:json.dump(dict(result=res,fixture=meta),f,indent=2,allow_nan=False);f.write('\n')
