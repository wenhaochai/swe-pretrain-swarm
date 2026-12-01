"""Fit with long retrieval history but short neural history; score with both long."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pair_margin import parent,variant,pair,with_trunk


def windows(ids,mask,m,cap):
    for lo,hi,s,pre in pair.bpb.plan(len(ids),pair.bpb.window_len(m,cap),m.bos_id,ids[0]):
        start=max(s,lo+1-int(pre));j=np.flatnonzero(mask[start:hi])+start
        if not len(j):continue
        x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi]);q=j-lo+int(pre)-1
        assert (q>=0).all() and torch.equal(x[q+1],torch.tensor(np.asarray(ids)[j]));yield x,q,j


@torch.no_grad()
def split_collect(m,data,docs,prior,*,neural_cap=256,copy_cap=1024):
    off=np.load(data/'train/offsets.npy');src=np.memmap(data/'train/tokens.bin',np.uint32,'r');dec=pair.SourceDecoder(str(data/'tokenizer.json'));ft=[];ll=[];ht=[];counts=[]
    for idx,i in enumerate(docs):
        text=dec.decode_body(src,*map(int,off[i]))[0];ids=list(m.tokenize(text));offset=pair.decode_offsets(m,ids,text);assert offset is not None
        sc=pair.score;spans=sc.tool_args_spans(text,sc.tool_call_spans(text,sc.assistant_spans(text)));mask=sc.model_output_mask(text,offset,spans)
        keys=[];cc=[];ff=[]
        for x,q,j in windows(ids,mask,m,copy_cap):
            p,c,f=variant.candidates(x,m.tok);sel=np.isin(p,q);sub=np.searchsorted(q,p[sel]);assert np.array_equal(q[sub],p[sel]);keys.extend(j[sub]);cc.extend(c[sel]);ff.extend(f[sel])
        keys=np.asarray(keys,dtype=np.int64);assert np.all(np.diff(keys)>0);cc=torch.tensor(np.asarray(cc));ff=torch.tensor(np.asarray(ff));n=0;base=0.;nq=0
        for x,q,j in windows(ids,mask,m,neural_cap):
            z=m.logits(x[None])[0];base+=float(F.cross_entropy(z[q],x[q+1],reduction='none').double().sum());nq+=len(q)
            take=np.flatnonzero(np.isin(j,keys));ix=np.searchsorted(keys,j[take]);assert np.array_equal(ix,np.arange(n,n+len(ix)));n+=len(ix)
            if not len(ix):continue
            p=q[take];target=x[p+1,None];c,f=cc[ix],ff[ix];lg=z[p];feat,lse,_=variant.enrich(lg,c,f);ft.append(feat);ll.append(lg.gather(1,target)-lse);ht.append((c==target)&(f[:,:,0]!=0))
        a,b=(prior[str(k)][idx] for k in (neural_cap,copy_cap));assert i==a['source_id']==b['source_id'] and nq==a['targets']==b['targets'] and base==a['base_nats'] and n==len(keys)==b['positions'];counts.append(n)
    feat,logp,hit=map(torch.cat,(ft,ll,ht));return [feat,feat,logp,hit,hit],counts


def run(m,data,fit,conf):
    pair.old=parent;pair.new=variant;prev=json.loads((HERE/'transfer.json').read_text())['result'];h,counts=split_collect(m,data,fit,prev['fitdocs']);cr,te=pair.collect(m,data,conf,1024);lr,long=pair.collect(m,data,fit,1024);assert cr==prev['docs']['1024'] and lr==prev['fitdocs']['1024'];assert torch.equal(h[0][:,:,:14],long[0][:,:,:14]) and torch.equal(h[3],long[3]);del long
    size=np.array([r['bytes'] for r in cr])*math.log(2);base=sum(r['base_nats'] for r in cr);pair.old=variant;res=[]
    old=json.loads((HERE/'pair_margin.json').read_text())['result'];plain=json.loads((HERE.parent/'sr-45-diverse-tail/fit.json').read_text())['results']['vs_plain10']['plain20']['results'];boot=np.random.default_rng(317).integers(16,size=(10000,16))
    for i,start in enumerate((41,71,97)):
        net=pair.fit_bonus(h,start,1);d=pair.score_bonus(net,te,1);nats=np.array([float(p.double().sum()) for p in d.split([r['positions'] for r in cr])]);score=(base+nats.sum())/size.sum(); ref=prev['results'][i];short,full=[next(c['bpb'][1] for c in ref['cells'] if c['score_cap']==1024 and c['fit_cap']==cap) for cap in (256,1024)]
        diff=nats-(np.array(plain[i]['extra_nats_new'])+old['records'][i]['per_doc_delta_nats']);assert abs(diff.sum()/size.sum()-(score-full))<1e-10
        row=dict(start=start,short=short,hybrid=score,full=full,vs_short=score-short,vs_full=score-full,recovered=(short-score)/(short-full),better_than_full=int((diff<0).sum()),interval_vs_full=np.quantile(diff[boot].sum(1)/size[boot].sum(1),[.025,.975]).tolist(),weight=net.margin_weight.item());res.append(row);print(row,flush=True)
    return dict(results=res,fit_candidate_positions=counts,confirmation_bytes=sum(r['bytes'] for r in cr))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();r,m=with_trunk(run)
    with a.report.open('x') as f:json.dump(dict(result=r,fixture=m),f,indent=2,allow_nan=False);f.write('\n')
