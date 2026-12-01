"""Compare ordinary depth 10, ordinary depth 20, and a diversified tail on aligned 32K TRAIN queries."""
from pathlib import Path
import argparse
import json
import sys
import time
import types
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-copy-depth'))
from long_sessions import SourceDecoder, fit_copy_tokenizer, score, bpb


from importlib.util import module_from_spec,spec_from_file_location
sys.path.insert(0,str(HERE.parent/'sr-45-compact-trigrams'))
from check import compact,exact
spec=spec_from_file_location('diverse',HERE.parents[1]/'sr-45/diverse-tail/rendercopy.py'); diverse=module_from_spec(spec);spec.loader.exec_module(diverse)


def twenty():
    src=Path(compact.__file__).read_text(); literal='collections.deque(maxlen=10)'; assert src.count(literal)==1
    mod=types.ModuleType('plain20');exec(compile(src.replace(literal,'collections.deque(maxlen=20)'),mod.__name__,'exec'),mod.__dict__);return mod


def edges(tok):
    a,b,c,d=[x for x in range(len(tok.pb)) if x not in set(tok.special_tokens.values())|{tok.bos_id,tok.eos_id}][:4]
    x=[a,d]+[a,b,a,c]*7+[tok.special_tokens['<tool_call>'],a]; result=diverse.candidates(x,tok); p,ids,f=result
    for mod,expected in ((compact,False),(twenty(),True),(diverse,True)):
        v,cs,fs=mod.candidates(x,tok); assert v[-1]==len(x)-1 and bool(((cs[-1]==d)&(fs[-1,:,0]!=0)).any())==expected
    for i in range(1,len(x)+1):exact(diverse.candidates(x[:i],tok),[v[p<i] for v in result])
    twice=diverse.candidates(x+[tok.eos_id]+x,tok); keep=twice[0]>len(x);exact((twice[0][keep]-len(x)-1,twice[1][keep],twice[2][keep]),result)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    ref=json.loads((HERE.parent/'sr-45-copy-depth/long_sessions.json').read_text()); src=Path('/data'); off=np.load(src/'train/offsets.npy'); t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); dec=SourceDecoder(str(src/'tokenizer/tokenizer.json')); lengths=off[:,1]-off[:,0]; pool=np.flatnonzero((lengths>=32768)&(lengths<=65536));assert len(pool)==ref['pool_size']
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=991,exclude_src_set=set(pool),slice_toks=2048); edges(tok); mods=[compact,twenty(),diverse]; names=['plain10','plain20','diverse']; packed=np.zeros(8,dtype=np.int64);timings=[];docs=[]
    for doc in ref['docs']:
        i=doc['source_id'];txt=dec.decode_body(t,*map(int,off[i]))[0];ids=tok.encode(txt); assert len(ids)==doc['model_length'] and tok.decode(ids)==txt
        spans=score.tool_args_spans(txt,score.tool_call_spans(txt,score.assistant_spans(txt)));mask=score.model_output_mask(txt,np.asarray(tok.token_offsets(txt)),spans);assert int(mask.sum())==doc['targets']; counts=np.zeros_like(packed);covered=np.zeros_like(mask)
        for lo,hi,start,pre in bpb.plan(len(ids),32767,tok.bos_id,ids[0]):
            j=np.flatnonzero(mask[start:hi])+start
            if not len(j):continue
            assert not covered[j].any();covered[j]=True
            x=np.asarray(([tok.bos_id] if pre else [])+ids[lo:hi]);q=j-lo-1+int(pre);pattern=np.zeros(len(q),np.int32);pos=None;times=[0.]*3
            if not timings:
                for mod in mods:mod.candidates(x,tok)
            for z in range(3):
                arm=(z+len(timings))%3;now=time.perf_counter();p,c,f=mods[arm].candidates(x,tok);times[arm]=time.perf_counter()-now
                if pos is None:pos=p
                else:assert np.array_equal(pos,p)
                take=np.isin(p,q);rows=p[take];ix=np.searchsorted(q,rows);assert np.array_equal(q[ix],rows);hit=((c[take]==x[rows+1,None])&(f[take,:,0]!=0)).any(1);pattern[ix]+=hit.astype(np.int32)<<arm
                del c,f
            counts+=np.bincount(pattern,minlength=8);timings.append(times)
        assert np.array_equal(covered,mask); packed+=counts; docs.append(dict(source_id=i,patterns=counts.tolist()))
    b=(np.arange(8)[:,None]&(1<<np.arange(3)))!=0;hit=packed@b;assert (packed.sum(),hit[0],len(timings))==(95384,80152,42)
    pairs={}
    for left,right in ((0,1),(0,2),(1,2)):
        delta=np.stack([d['patterns'] for d in docs])@(b[:,right].astype(int)-b[:,left]); pairs[names[left]+':'+names[right]]=dict(gains=int(packed[~b[:,left]&b[:,right]].sum()),losses=int(packed[b[:,left]&~b[:,right]].sum()),positive=int((delta>0).sum()),delta=delta.tolist())
    res=dict(arms=names,patterns_lsb_first=packed.tolist(),hits=hit.tolist(),pairs=pairs,seconds=np.sum(timings,axis=0).tolist(),window_seconds=timings,docs=docs)
    with a.report.open('x') as f:json.dump(res,f,indent=2);f.write('\n')
    print({k:v for k,v in res.items() if k not in ('docs','window_seconds')})


if __name__=='__main__':main()
