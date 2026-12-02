"""Test a targeted sampler on one length-blindly selected argument per held-out repo."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import (Codec, assistant_spans, decode_offsets, fit_model, measure,
                                  model_output_mask, samples, span_bytes, tool_args_spans, tool_call_spans)


def panel(codec,exclude,count=32):
    rows=[]; seen=set(exclude)
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line); repo=row.get('repo_key') or row.get('repo')
            if not repo or repo in seen: continue
            h=hashlib.sha256(repo.encode()).digest()
            if h[0]%4: continue
            text=row['text']; calls=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
            if not calls: continue
            # Choose the call before tokenization; no retry for an unfavorable length or position.
            span=calls[int.from_bytes(h[8:16],'big')%len(calls)]
            ids=codec.tok.encode(text,add_special_tokens=False).ids
            offsets=decode_offsets(codec,ids,text); assert offsets is not None
            idx=np.flatnonzero(model_output_mask(text,offsets,[span])); assert len(idx) and idx[0]>0
            lo,end=int(idx[0]),int(idx[-1])+1; assert end-lo==len(idx)
            blocks=[]
            for i in range(lo,end,64):
                start=max(0,i-64); blocks.append((torch.tensor(ids[start:min(i+64,end)]),i-start))
            assert sum(len(x)-s for x,s in blocks)==len(idx)
            rows.append((blocks,len(idx),span_bytes(text,[span]))); seen.add(repo)
            if len(rows)==count: return rows
    raise RuntimeError('insufficient disjoint probe repos')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[5605,5606,5607]); args=parser.parse_args()
    torch.set_num_threads(1); codec=Codec()
    fit,_,_,seen=samples(codec,width=128); rows=panel(codec,seen)
    sizes=np.array([n for _,_,n in rows]); nbytes=int(sizes.sum())
    print(json.dumps(dict(fit_repos=len(fit),probe_repos=len(rows),nbytes=nbytes,
                          arg_tokens=sum(n for _,n,_ in rows),min_max_bytes=[int(sizes.min()),int(sizes.max())])),flush=True)
    for seed in args.seeds:
        order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist(); bits={}
        for arm,pattern in [('natural',(0,0,0,0)),('half',(1,0,0,2))]:
            data=[fit[j][pattern[i%4]] for i,j in enumerate(order)]
            model=fit_model(data,seed,1.,vocab=codec.tok.get_vocab_size())
            bits[arm]=np.array([measure(model,b)*n for b,n,_ in rows]); del model
        delta=bits['half']-bits['natural']; largest=int(sizes.argmax())
        print(json.dumps(dict(seed=seed,**{k:v.sum()/nbytes for k,v in bits.items()},
                              half_wins=int((delta<0).sum()),without_largest_delta=(delta.sum()-delta[largest])/(nbytes-sizes[largest]))),flush=True)


if __name__=='__main__': main()
