"""TRAIN-only equal-token rotary screen, reusing supplied Qwen3 with segmented CPU SDPA."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'checks/sr-45-temp-range'))
from group_fixture import select,AsyncMetadataScanner
from train import fit_copy_tokenizer,SourceDecoder
from nanotb import bpb,score
spec=importlib.util.spec_from_file_location('supplied_qwen','/opt/start/arch/qwen3/model.py');Q=importlib.util.module_from_spec(spec);spec.loader.exec_module(Q)


def tables(half,context=256):
    cs,sn=Q.rope_tables(context,16,500000.,'cpu')
    if half:
        for x,value in ((cs,1.),(sn,0.)):
            x[:,4:8]=value;x[:,12:16]=value
    return cs,sn


def dataset(context=256,*,seed=409,crop_seed=301,exclude_seed=None,audit=None):
    src=Path('/data');off=np.load(src/'train/offsets.npy');raw=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r');dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'))
    meta,elapsed,err=AsyncMetadataScanner(str(src/'train'),len(off),900).join()
    if err is not None:raise RuntimeError(f'TRAIN metadata scan failed after {elapsed:.1f}s: {err}')
    source=np.arange(len(off));forbidden=set();excluded_counts=[]
    seeds=() if exclude_seed is None else (exclude_seed,) if isinstance(exclude_seed,int) else tuple(exclude_seed)
    submeta=meta
    for old_seed in seeds:
        old,_,_,_=select(off[source],submeta,old_seed);old_repos={meta[1][i] for i in source[old]};assert not old_repos&forbidden
        excluded_counts.append(len(old_repos));forbidden.update(old_repos)
        source=np.array([i for i,r in enumerate(meta[1]) if r and r not in forbidden]);submeta=tuple([column[i] for i in source] for column in meta)
    indices,unused,held,_=select(off[source],submeta,seed);ids=source[indices]
    repos={meta[1][i] for i in ids};assert not repos&forbidden
    if audit is not None:audit.update(excluded_counts=excluded_counts,excluded_repositories=len(forbidden),fixture_repositories=len(repos),overlap=len(repos&forbidden),confirmation_repositories=len({meta[1][ids[i]] for i in held}))
    fit=sorted(set(range(len(ids)))-set(held+unused));fo=off[ids[fit]]
    tok=fit_copy_tokenizer(raw,fo,dec,1024,32,seed,slice_toks=1024);docs=[];confirm=[]
    for i in fit+held:
        text=dec.decode_body(raw,*map(int,off[ids[i]]))[0];seq=tok.encode(text);assert tok.decode(seq)==text
        if i in held:
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));mask=score.model_output_mask(text,np.asarray(tok.token_offsets(text)),spans);confirm.append((seq,mask,score.span_bytes(text,spans)))
        elif len(seq)>=context+3:docs.append(seq)
    rng=np.random.default_rng(crop_seed);crops=[]
    for _ in range(128):
        doc=docs[rng.integers(len(docs))];a=rng.integers(len(doc)-context-2);crops.append(torch.tensor(doc[a:a+context+3]))
    return tok,crops,confirm


def arm(tok,crops,confirm,half,*,context=256,score_caps=None,seed=409):
    caps=score_caps or (context,);assert max(caps)<=context and all(len(x)==context+3 for x in crops)
    cfg=dict(Q.CONFIG,vocab=tok.vocab_size,hidden=64,inter=192,layers=3,heads=4,kv_heads=4,head_dim=16,seq_len=context);torch.manual_seed(seed);m=Q.Qwen3(cfg);m.init_weights(seed);cs,sn=tables(half,context)
    aux=torch.nn.ModuleList([torch.nn.Linear(64,64,bias=False) for _ in range(2)]);opt=torch.optim.AdamW([*m.parameters(),*aux.parameters()],lr=.0015);swa=None;trace=[];clock=0.
    def hidden(x):
        cu,mx=Q.doc_boundaries(x[None]);return m.hidden(x,cs[:len(x)],sn[:len(x)],cu,mx).float()
    @torch.no_grad()
    def evaluate(cap):
        losses=[]
        for ids,mask,size in confirm:
            nats=0.;count=0
            for lo,hi,start,pre in bpb.plan(len(ids),cap-1,tok.bos_id,ids[0]):
                j=np.flatnonzero(mask[max(start,lo+1-int(pre)):hi])+max(start,lo+1-int(pre));
                if not len(j):continue
                x=torch.tensor(([tok.bos_id] if pre else [])+ids[lo:hi]);p=j-lo+int(pre)-1;z=m.lm_head(hidden(x)[p]);nats+=F.cross_entropy(z,x[p+1],reduction='none').double().sum().item();count+=len(p)
            assert count==sum(mask);losses.append(nats/math.log(2))
        return losses
    with torch.no_grad():
        x=crops[0][:100].clone();x[47]=tok.eos_id;a=hidden(x);y=x.clone();y[60:]=3;assert torch.equal(a[:60],hidden(y)[:60]);y=x.clone();y[:45]=4;assert torch.equal(a[48:],hidden(y)[48:])
    for step,x in enumerate(crops,1):
        t=time.perf_counter();opt.zero_grad();h=hidden(x[:context]);loss=F.cross_entropy(m.lm_head(h),x[1:context+1]);
        for k,w in enumerate((.12,.06)):loss=loss+w*F.cross_entropy(m.lm_head(aux[k](h)),x[2+k:context+2+k])
        loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(aux.parameters()),1.));opt.step();clock+=time.perf_counter()-t
        if step in (104,112,120,128):
            if swa is None:swa={k:v.clone() for k,v in m.state_dict().items()}
            else:
                for k,v in m.state_dict().items():swa[k]+=v
        if step in (64,128):
            if step==128:m.load_state_dict({k:v*.25 for k,v in swa.items()})
            for cap in caps:
                bits=evaluate(cap);trace.append(dict(step=step,score_cap=cap,optimization_seconds=clock,bits=bits,bpb=sum(bits)/sum(d[2] for d in confirm)));print(half,step,cap,trace[-1]['bpb'],flush=True)
    return trace


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--report',type=Path,required=True);args=parser.parse_args();torch.set_num_threads(2);tok,crops,confirm=dataset();Q.EOS_ID=tok.eos_id
    full,half=[arm(tok,crops,confirm,v) for v in (False,True)];size=np.array([d[2] for d in confirm]);d=np.array(half[-1]['bits'])-full[-1]['bits'];ix=np.random.default_rng(317).integers(16,size=(10000,16));r=dict(full=full,half=half,bytes=size.tolist(),delta=d.sum()/size.sum(),improved=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/size[ix].sum(1),[.025,.975]).tolist());print(r['delta'],r['improved'],flush=True)
    with args.report.open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
