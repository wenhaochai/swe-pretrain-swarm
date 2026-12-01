"""Compare fixed CPU models on every argument in specified held-train blocks."""
import gzip
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
sys.path[:0] = [str(Path(__file__).parent/'recipe'), '/task']
from nanotb.bpb import plan
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
import model


def run(dense,paired,root,blocks):
    assert (dense/'custom_tok.json').read_bytes()==(paired/'custom_tok.json').read_bytes()
    torch.set_num_threads(2); models=[model.load(p,torch.device('cpu')) for p in (dense,paired)]
    a,b=models;assert a.context==b.context and a.bos_id==b.bos_id
    test='abc def\n<tool_call>\n{"name": "x", "arguments": {"path": "ok"}}\n</tool_call>'
    x=torch.tensor([a.tokenize(test)]); assert a.detokenize(x[0].tolist())==b.detokenize(x[0].tolist())==test
    for m in models:
        y=x.clone(); k=x.shape[1]//2; y[:,k:]=x[:,k:].flip([1]); v=m.logits(x);u=m.logits(y);v2=m.logits(x)
        assert torch.isfinite(v).all() and torch.equal(v,v2);diff=(v[:,:k]-u[:,:k]).abs().max().item();assert diff<=.001; print('causal_diff',diff,flush=True)
    for start,end in blocks:
        rows=[]
        with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
            for line in itertools.islice(f,start,end):
                text=json.loads(line)['text']; ids=np.asarray(a.tokenize(text));offs=np.asarray(a.token_offsets(text)); asp=assistant_spans(text);tsp=tool_call_spans(text,asp);sp=tool_args_spans(text,tsp);mask=model_output_mask(text,offs,asp)&model_output_mask(text,offs,tsp)&model_output_mask(text,offs,sp);bits=np.zeros(2);count=0
                for lo,hi,s,prep in plan(len(ids),a.context-int(a.bos_id is not None),a.bos_id,ids[0]):
                    ix=np.flatnonzero(mask[s:hi])+s;ix=ix[ix>0];count+=len(ix)
                    if not len(ix): continue
                    x=torch.tensor(np.r_[a.bos_id,ids[lo:hi]] if prep else ids[lo:hi]).unsqueeze(0);pos=ix-lo+int(prep)-1
                    for j,m in enumerate(models):
                        lg=m.logits(x)[0,pos].float();bits[j]+=((lg.logsumexp(-1)-lg[np.arange(len(ix)),ids[ix]]).double().sum().item()/math.log(2))
                assert count==mask[1:].sum();rows.append([*bits,span_bytes(text,sp),count])
        rr=np.array(rows);d,p,nb,nt=rr.sum(0);boot=rr[np.random.default_rng(54540).integers(len(rows),size=(2000,len(rows)))].sum(1);print('range',start,end,'dense/paired',d/nb,p/nb,'delta',(p-d)/nb,np.quantile((boot[:,1]-boot[:,0])/boot[:,2],[.025,.975]).tolist(),'bytes/targets',int(nb),int(nt),flush=True)


if __name__=='__main__':
    with torch.no_grad():run(*map(Path,sys.argv[1:4]),[tuple(map(int,s.split(':'))) for s in sys.argv[4:]])
