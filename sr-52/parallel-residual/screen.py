"""TRAIN-only equal-token parallel-residual screen (adapted from sr-45/half-rotary), reusing supplied Qwen3 with segmented CPU SDPA."""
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


def parallel_post(x,o,wo,ln_pa,ln_pre_mlp,wg,wu,wd,ln_pm,eps):
    # Keep the supplied residual addition order; change only the input of the FFN.
    a=F.linear(o.reshape(x.shape[0],-1),wo.to(torch.bfloat16))
    h=Q.rms_norm(x,ln_pre_mlp,eps)
    m=F.linear(F.silu(F.linear(h,wg.to(torch.bfloat16)))*F.linear(h,wu.to(torch.bfloat16)),wd.to(torch.bfloat16))
    return (x+Q.rms_norm(a,ln_pa,eps))+Q.rms_norm(m,ln_pm,eps)


def dataset(context=256):
    src=Path('/data');off=np.load(src/'train/offsets.npy');raw=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r');dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'))
    meta,_,err=AsyncMetadataScanner(str(src/'train'),len(off),180).join();assert err is None
    ids,unused,held,_=select(off,meta,409);fit=sorted(set(range(len(ids)))-set(held+unused));fo=off[ids[fit]]
    tok=fit_copy_tokenizer(raw,fo,dec,1024,32,409,slice_toks=1024);docs=[];confirm=[]
    for i in fit+held:
        text=dec.decode_body(raw,*map(int,off[ids[i]]))[0];seq=tok.encode(text);assert tok.decode(seq)==text
        if i in held:
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));mask=score.model_output_mask(text,np.asarray(tok.token_offsets(text)),spans);confirm.append((seq,mask,score.span_bytes(text,spans)))
        elif len(seq)>=context+3:docs.append(seq)
    rng=np.random.default_rng(301);crops=[]
    for _ in range(128):
        doc=docs[rng.integers(len(docs))];a=rng.integers(len(doc)-context-2);crops.append(torch.tensor(doc[a:a+context+3]))
    return tok,crops,confirm


def arm(tok,crops,confirm,parallel,seed,*,context=256,score_caps=None):
    caps=score_caps or (context,);assert max(caps)<=context and all(len(x)==context+3 for x in crops)
    cfg=dict(Q.CONFIG,vocab=tok.vocab_size,hidden=64,inter=192,layers=3,heads=4,kv_heads=4,head_dim=16,seq_len=context);torch.manual_seed(seed);m=Q.Qwen3(cfg);m.init_weights(seed);cs,sn=Q.rope_tables(context,16,500000.,"cpu")
    Q._POST=parallel_post if parallel else Q.block_post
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
                bits=evaluate(cap);trace.append(dict(step=step,score_cap=cap,optimization_seconds=clock,bits=bits,bpb=sum(bits)/sum(d[2] for d in confirm)));print(seed,parallel,step,cap,trace[-1]['bpb'],flush=True)
    return trace


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--report',type=Path,required=True);args=parser.parse_args();torch.set_num_threads(2);tok,crops,confirm=dataset();Q.EOS_ID=tok.eos_id
    out=[];size=np.array([d[2] for d in confirm]);ix=np.random.default_rng(317).integers(len(size),size=(10000,len(size)))
    for seed in (409,523):
        arms={}
        for parallel in ((False,True) if seed==409 else (True,False)):
            arms[parallel]=arm(tok,crops,confirm,parallel,seed)
        for a,b in zip(arms[False],arms[True]):
            d=np.array(b['bits'])-a['bits'];out.append(dict(seed=seed,updates=a['step'],positions=a['step']*256,bytes=int(size.sum()),serial=a['bpb'],parallel=b['bpb'],delta=d.sum()/size.sum(),wins=int(sum(d<0)),interval=np.quantile(d[ix].sum(1)/size[ix].sum(1),[.025,.975]).tolist(),optimizer_seconds=[a['optimization_seconds'],b['optimization_seconds']]))
    with args.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
