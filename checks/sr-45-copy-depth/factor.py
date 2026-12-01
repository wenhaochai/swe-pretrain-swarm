"""Factor raw/rendered one-token index depths on aligned 32K TRAIN queries."""
from pathlib import Path
import argparse
import json
import sys
import time
import types
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from long_sessions import SourceDecoder, fit_copy_tokenizer, old, new, score, bpb


def asymmetric(raw,rendered):
    # Instantiate the two counterfactuals from our own committed source only.
    src=Path(old.__file__).read_text(); literal='collections.deque(maxlen=5)'; assert src.count(literal)==1
    src=src.replace(literal,f'collections.deque(maxlen={raw} if seqno == 0 else {rendered})')
    mod=types.ModuleType(f'rc_{raw}_{rendered}');exec(compile(src,mod.__name__,'exec'),mod.__dict__);return mod


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    ref=json.loads((HERE/'long_sessions.json').read_text()); src=Path('/data'); off=np.load(src/'train/offsets.npy'); t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); dec=SourceDecoder(str(src/'tokenizer/tokenizer.json')); lengths=off[:,1]-off[:,0]; pool=np.flatnonzero((lengths>=32768)&(lengths<=65536));assert len(pool)==ref['pool_size']
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=991,exclude_src_set=set(pool),slice_toks=2048); mods=[old,asymmetric(10,5),asymmetric(5,10),new]; names=['5/5','10/5','5/10','10/10']; packed=np.zeros(16,dtype=np.int64);timings=[];docs=[]
    for doc in ref['docs']:
        i=doc['source_id'];txt=dec.decode_body(t,*map(int,off[i]))[0];ids=tok.encode(txt); assert len(ids)==doc['model_length'] and tok.decode(ids)==txt
        spans=score.tool_args_spans(txt,score.tool_call_spans(txt,score.assistant_spans(txt)));mask=score.model_output_mask(txt,np.asarray(tok.token_offsets(txt)),spans);assert int(mask.sum())==doc['targets']; counts=np.zeros_like(packed);covered=np.zeros_like(mask)
        for lo,hi,start,pre in bpb.plan(len(ids),32767,tok.bos_id,ids[0]):
            j=np.flatnonzero(mask[start:hi])+start
            if not len(j):continue
            assert not covered[j].any();covered[j]=True
            x=np.asarray(([tok.bos_id] if pre else [])+ids[lo:hi]);q=j-lo-1+int(pre);pattern=np.zeros(len(q),np.int32);pos=None;times=[0.]*4
            if not timings:
                for mod in mods:mod.candidates(x,tok)
            for z in range(4):
                arm=(z+len(timings))%4;now=time.perf_counter();p,c,f=mods[arm].candidates(x,tok);times[arm]=time.perf_counter()-now
                if pos is None:pos=p
                else:assert np.array_equal(pos,p)
                take=np.isin(p,q);rows=p[take];ix=np.searchsorted(q,rows);assert np.array_equal(q[ix],rows);hit=((c[take]==x[rows+1,None])&(f[take,:,0]!=0)).any(1);pattern[ix]+=hit.astype(np.int32)<<arm
                del c,f
            counts+=np.bincount(pattern,minlength=16);timings.append(times)
        assert np.array_equal(covered,mask); packed+=counts; docs.append(dict(source_id=i,patterns=counts.tolist()))
    b=np.arange(16)[:,None]&(1<<np.arange(4));hit=packed@(b!=0);assert (packed.sum(),hit[0],hit[3])==(95384,79150,80152);assert packed[(b[:,0]==0)&(b[:,3]!=0)].sum()==1023
    res=dict(arms=names,patterns_lsb_first=packed.tolist(),hits=hit.tolist(),interaction=int(hit[3]-hit[2]-hit[1]+hit[0]),seconds=np.sum(timings,axis=0).tolist(),window_seconds=timings,docs=docs)
    with a.report.open('x') as f:json.dump(res,f,indent=2);f.write('\n')
    print({k:v for k,v in res.items() if k not in ('docs','window_seconds')})


if __name__=='__main__':main()
