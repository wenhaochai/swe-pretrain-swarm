"""Offline matched RenderCopy candidate audit on tokenizer-disjoint TRAIN documents."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'sr-45/field-recency'),'/task']
import rendercopy as new
from nanotb import bpb,score
from train import SourceDecoder,fit_copy_tokenizer
spec=spec_from_file_location('old_rc',ROOT/'sr-45/temp-range/rendercopy.py');old=module_from_spec(spec);spec.loader.exec_module(old)


def check(tok,ids):
    p,c,f=old.candidates(ids,tok);q,d,g=new.candidates(ids,tok)
    assert np.array_equal(p,q) and np.array_equal(c,d) and np.array_equal(f[:,:,:9],g[:,:,:9])
    field=lambda v: (v[:,0,9:]*np.arange(1,6)).sum(1).astype(int)
    return p,field(f),field(g)


def synthetic(tok):
    ids=tok.encode('<tool_call>{"path":"x","old_str":"xxxxxxxxxx","new_str":"yyyyyyy"}</tool_call>')
    p,x,y=check(tok,ids);assert (x!=y).any()
    for cut in range(1,len(ids)+1):
        prefix=new.candidates(ids[:cut],tok)
        full=new.candidates(ids,tok); ix=full[0]<cut
        assert all(np.array_equal(a,b[ix]) for a,b in zip(prefix,full))
    both=new.candidates(ids+[tok.eos_id]+ids,tok); one=new.candidates(ids,tok); ix=both[0]>len(ids)
    assert np.array_equal(both[0][ix]-len(ids)-1,one[0]);assert all(np.array_equal(u[ix],v) for u,v in zip(both[1:],one[1:]))
    return int((x!=y).sum())


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
    base=Path('/data');src=np.memmap(base/'train/tokens.bin',dtype=np.uint32,mode='r'); off=np.load(base/'train/offsets.npy',allow_pickle=False);dec=SourceDecoder(str(base/'tokenizer/tokenizer.json'))
    length=off[:,1]-off[:,0];pool=np.flatnonzero((length>=2048)&(length<=8192)); chosen=np.random.default_rng(379).choice(pool,64,replace=False)
    tok=fit_copy_tokenizer(src,off,dec,target_vocab=8192,fit_docs=64,seed=379,exclude_src_set=set(chosen),slice_toks=2048); sy=synthetic(tok); totals=Counter();pairs=Counter();docs=[]
    for doc in chosen:
        text=dec.decode_body(src,*map(int,off[doc]))[0]; ids=tok.encode(text); assert tok.decode(ids)==text
        spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));mask=score.model_output_mask(text,np.array(tok.token_offsets(text)),spans)
        counts=Counter();counts['targets']=int(mask.sum())
        for lo,hi,start,prepend in bpb.plan(len(ids),4095,tok.bos_id,ids[0]):
            x=([tok.bos_id] if prepend else [])+ids[lo:hi];p,old_f,new_f=check(tok,x); target=p+lo+1-int(prepend); elig=(target>=start)&(target<hi);elig[elig]&=mask[target[elig]]
            o,n=old_f[elig],new_f[elig];changed=o!=n; counts['candidate_queries']+=len(o);counts['changed']+=int(changed.sum());pairs.update((int(u),int(v)) for u,v in zip(o[changed],n[changed]))
        docs.append(dict(source_id=int(doc),**counts));totals.update(counts)
    res=dict(seed=379,cap=4096,totals=dict(totals),affected_docs=sum(r['changed']>0 for r in docs),transitions={f'{u}->{v}':c for (u,v),c in sorted(pairs.items())},synthetic_changed=sy,docs=docs)
    with a.report.open('x') as f: json.dump(res,f,indent=2);f.write('\n')
    print({k:v for k,v in res.items() if k!='docs'})


if __name__=='__main__': main()
