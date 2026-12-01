"""Test five vs ten one-token occurrence histories on identical frozen logits and minibatches."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]; CODE=ROOT/'sr-45/temp-range'
sys.path[:0]=[str(HERE.parent/'sr-45-temp-range'),str(CODE),'/task']
from group_fixture import AsyncMetadataScanner, build, select
from preflight import FLAGS, variant
from train import SourceDecoder
from nanotb import bpb,score
from nanotb.appl import decode_offsets
import rendercopy as old
spec=importlib.util.spec_from_file_location('deep',ROOT/'sr-45/copy-depth/rendercopy.py');new=importlib.util.module_from_spec(spec);spec.loader.exec_module(new)


@torch.no_grad()
def collect(m,data,docs,cap=256,*,include_novel=False):
    dec=SourceDecoder(str(data/'tokenizer.json'));off=np.load(data/'train/offsets.npy');src=np.memmap(data/'train/tokens.bin',dtype=np.uint32,mode='r'); rows=[]; arrays=[[] for _ in range(5+int(include_novel))]
    for i in docs:
        text=dec.decode_body(src,*map(int,off[i]))[0];ids=list(m.tokenize(text));offset=decode_offsets(m,ids,text);assert offset is not None
        spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); mask=score.model_output_mask(text,offset,spans); nats=0.;seen=nc=gained=lost=0
        for lo,hi,s,prepend in bpb.plan(len(ids),bpb.window_len(m,cap),m.bos_id,ids[0]):
            x=torch.tensor(([m.bos_id] if prepend else [])+ids[lo:hi]); start=max(s,lo+1-int(prepend));qs=np.flatnonzero(mask[start:hi])+start-lo+int(prepend)-1
            if not len(qs):continue
            z=m.logits(x[None])[0];nats+=float(torch.nn.functional.cross_entropy(z[qs],x[qs+1],reduction='none').double().sum());seen+=len(qs)
            p,c,f=old.candidates(x,m.tok);v,d,g=new.candidates(x,m.tok);assert np.array_equal(p,v); sel=np.isin(p,qs);p,c,d,f,g=[t[sel] for t in (p,c,d,f,g)]
            if not len(p):continue
            nc+=len(p); c,d,f,g=map(torch.from_numpy,(c,d,f,g));lg=z[p];target=x[p+1,None];fo,lse,_=old.enrich(lg,c,f);fn,_,_=new.enrich(lg,d,g)
            ho=(c==target)&(f[:,:,0]!=0); hn=(d==target)&(g[:,:,0]!=0)
            gained+=int((hn.any(1)&~ho.any(1)).sum());lost+=int((ho.any(1)&~hn.any(1)).sum())
            if include_novel:
                overlap=((d[:,:,None]==c[:,None,:])&(f[:,None,:,0]!=0)).any(2)
                extra=(g[:,:,0]!=0)&~overlap
                assert torch.equal((hn&extra).any(1),hn.any(1)&~ho.any(1))
                arrays[5].append(extra)
            for a,t in zip(arrays,(fo,fn,lg.gather(1,target)-lse,ho,hn)):a.append(t)
        assert seen==mask.sum();rows.append(dict(source_id=i,targets=seen,bytes=score.span_bytes(text,spans),positions=nc,gained=gained,lost=lost,base_nats=nats))
    return rows,[torch.cat(a) for a in arrays]


def cost(net,feat,ll,hit):
    hit=hit[:,:feat.shape[1]];b=net(feat);return torch.log1p(b.exp().sum(1))-torch.log1p(((b-ll).clamp(max=50).exp()*hit).sum(1))


def fit_bonus(train,seed,arm):
    torch.manual_seed(seed);net=old.Bonus();opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.0001); feat=train[arm]
    for _ in range(450):
        ix=torch.randint(len(feat),(min(512,len(feat)),));loss=cost(net,feat[ix],train[2][ix],train[3+arm][ix]).mean();opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return net


@torch.no_grad()
def score_bonus(net,test,arm):
    return torch.cat([cost(net,f,l,h) for f,l,h in zip(test[arm].split(512),test[2].split(512),test[3+arm].split(512))])


def fit_score(train,test,seed,arm,docs):
    diff=score_bonus(fit_bonus(train,seed,arm),test,arm)
    return [float(v.double().sum()) for v in diff.split([r['positions'] for r in docs])]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',HF_HUB_OFFLINE='1');torch.set_num_threads(2);seed=137
    src=Path('/data');off=np.load(src/'train/offsets.npy');meta,_,err=AsyncMetadataScanner(str(src/'train'),len(off),180).join();assert err is None;ids,fit,conf,desc=select(off,meta,seed)
    with tempfile.TemporaryDirectory(prefix='sr45-depth-fit-',dir='/tmp') as td:
        w=Path(td);data=w/'data';out=w/'out';build(src,data,off,meta,ids);flags=list(FLAGS);flags[flags.index('--seed')+1]=str(seed)
        subprocess.run([sys.executable,'-I','-B',str(CODE/'train.py'),'--data',str(data),'--out',str(out),*flags,'--max_steps','256'],cwd=w,env=dict(os.environ,TMPDIR=td),check=True,timeout=420)
        cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary'];tc=s['temperature_calibration'];assert s['steps']==256 and tc['fit']['source_ids']==fit and tc['confirmation']['source_ids']==conf
        m=score.load_model(str(CODE),str(variant(out,w,'raw',cfg,None,False)),torch.device('cpu'));assert m.pointer is not None and m.bonus is None
        fitrows,tr=collect(m,data,fit);confrows,te=collect(m,data,conf);den=sum(r['bytes'] for r in confrows)*math.log(2);base=sum(r['base_nats'] for r in confrows)/den;results=[]
        for start in (41,71,97):
            x,y=[fit_score(tr,te,start,j,confrows) for j in (0,1)];res=dict(seed=start,old_bpb=base+sum(x)/den,new_bpb=base+sum(y)/den,delta=(sum(y)-sum(x))/den,old_extra_nats=x,new_extra_nats=y);results.append(res);print(start,res['delta'],flush=True)
        prior=json.loads((HERE.parent/'sr-45-field-recency/matched.json').read_text()); assert base==prior['base_bpb'] and all(a['old_extra_nats']==b['old_extra_nats'] for a,b in zip(results,prior['results']))
        res=dict(base_bpb=base,fit=fitrows,confirmation=confrows,split=desc['group_disjoint'],results=results)
        with a.report.open('x') as f:json.dump(res,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
