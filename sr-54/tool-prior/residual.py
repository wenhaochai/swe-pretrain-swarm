"""Train-only moment residual pilot, not packaged. python -I residual.py CKPT /data
Fit one random eligible judge-plan window per session 800:864, then evaluate 864:928.
"""
import gzip
import itertools
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parent/'recipe'),'/task']
import model
from tool_prior import runs
from nanotb.bpb import plan
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes


def main(checkpoint,root,start=800):
    torch.set_num_threads(2); r=model.load(checkpoint,torch.device('cpu')); n=len(np.load(root/'train/offsets.npy',mmap_mode='r'))
    skip=set(np.linspace(0,n-1,96,dtype=np.int64)); pre=set(np.random.default_rng((0,9911)).choice(n,128,replace=False)); avail=np.array([i for i in range(n) if i not in pre]); skip.update(avail[np.random.default_rng(1337).choice(len(avail),40,replace=False)])
    rng=np.random.default_rng(5451); obs={}; exp={}; residual={}; records=[[],[]]; t_fit=0.
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,start+128)):
            if i<start or i in skip: continue
            text=json.loads(line)['text']; ids=r.tokenize(text); off=np.array(r.token_offsets(text)); spans=assistant_spans(text); calls=tool_call_spans(text,spans); args=tool_args_spans(text,calls)
            idx=np.flatnonzero(model_output_mask(text,off,spans)&model_output_mask(text,off,calls)&model_output_mask(text,off,args)); idx=idx[idx>0]
            if not len(idx): continue
            fitting=i<start+64; tic=time.perf_counter(); sample=np.sort(rng.choice(idx,1 if fitting else min(16,len(idx)),replace=False)); bits=np.zeros(5)
            if not fitting and not residual:
                residual={k:.125*((v+1)/(exp[k]+1)).log().clamp(-3,3) for k,v in obs.items()}
                pool=sum(obs.values())+.5; pool/=pool.sum()
                same_raw={k:.125*(((v+256*pool)/(v.sum()+256))/pool).log().clamp(-3,3) for k,v in obs.items()}
                global_res=.125*((sum(obs.values())+1)/(sum(exp.values())+1)).log().clamp(-3,3)
                print('fit eligible targets',sum(int(o.sum()) for o in obs.values()),'tools',len(obs),'forward_and_accumulate_s',round(t_fit,3),flush=True)
            for lo,hi,s,prep in plan(len(ids),r.context-int(r.bos_id is not None),r.bos_id,ids[0]):
                sub=sample[(sample>=s)&(sample<hi)]
                if not len(sub): continue
                x=torch.tensor(([r.bos_id] if prep else [])+ids[lo:hi]); raw=r._base_logits(x[None])[0]; ranges=list(runs(x.numpy(),r.tok))
                if fitting:
                    for a,b,key in ranges:
                        ix=idx[(idx>=max(s,lo+a+1-int(prep)))&(idx<min(hi,lo+b+1-int(prep)))]; pos=ix-lo+int(prep)-1
                        if not len(ix): continue
                        if key not in obs: obs[key]=torch.zeros(raw.shape[1],dtype=torch.float64); exp[key]=torch.zeros_like(obs[key])
                        ys=torch.tensor([ids[k] for k in ix]); obs[key]+=torch.bincount(ys,minlength=raw.shape[1]); exp[key]+=raw[pos].softmax(-1).sum(0).double()
                else:
                    for k in sub:
                        p=k-lo+int(prep)-1; row=raw[p]; y=ids[k]; key=next((key for a,b,key in ranges if a<=p<b),None)
                        bits-=np.array([z.log_softmax(-1)[y].item() for z in (row,row+r.tool_prior.get(key,0),row+residual.get(key,0),row+same_raw.get(key,0),row+(global_res if key in residual else 0))])/math.log(2)
            if fitting: t_fit+=time.perf_counter()-tic
            else: records[(i-start-64)//32].append([*(bits*len(idx)/len(sample)),span_bytes(text,args),len(sample)])
    for block,rec in enumerate(records):
        g=np.asarray(rec); tot=g.sum(0); a,b,c,d,e,n,s=tot; rep=g[np.random.default_rng(5452).integers(len(g),size=(2000,len(g)))].sum(1)
        print('block',block,'docs',len(g),'samples',int(s),'bytes',int(n),'base,raw,residual,same_raw,global_residual',(tot[:5]/n).tolist())
        for j in (1,3,4): print('residual gain vs arm',j,(tot[j]-c)/n,'CI',np.quantile((rep[:,j]-rep[:,2])/rep[:,5],[.025,.975]).tolist())


if __name__=='__main__': main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 800)
