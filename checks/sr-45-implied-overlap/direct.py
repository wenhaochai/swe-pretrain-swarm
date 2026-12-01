"""Direct cost and coverage of scalar depth ten vs optimized twenty on fresh TRAIN sources."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bench import SourceDecoder,fit_copy_tokenizer,bpb,load
from long_sessions import score


def sample():
    ref=json.loads((HERE.parent/'sr-45-copy-depth/long_sessions.json').read_text()); prior={r['source_id'] for r in ref['docs']}
    src=Path('/data'); off=np.load(src/'train/offsets.npy'); t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); dec=SourceDecoder(str(src/'tokenizer/tokenizer.json')); length=off[:,1]-off[:,0]; pool=np.flatnonzero((length>=32768)&(length<=65536)); assert len(pool)==ref['pool_size']
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=1093,exclude_src_set=set(pool),slice_toks=2048); docs=[]; windows=[]
    for i in np.random.default_rng(1093).permutation(pool):
        if i in prior:continue
        text=dec.decode_body(t,*map(int,off[i]))[0]; ids=tok.encode(text)
        if len(ids)<=32768:continue
        assert tok.decode(ids)==text
        spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));mask=score.model_output_mask(text,np.asarray(tok.token_offsets(text)),spans); visited=np.zeros_like(mask)
        for lo,hi,start,pre in bpb.plan(len(ids),32767,tok.bos_id,ids[0]):
            j=np.flatnonzero(mask[start:hi])+start; assert not visited[j].any();visited[j]=True
            x=np.asarray(([tok.bos_id] if pre else [])+ids[lo:hi]); q=j-lo-1+int(pre); assert (q>=0).all() and np.array_equal(x[q+1],np.asarray(ids)[j]); windows.append((len(docs),x,q))
        assert np.array_equal(mask,visited);docs.append(dict(source_id=int(i),length=len(ids),targets=int(mask.sum()),bytes=score.span_bytes(text,spans)))
        if len(docs)==16:break
    assert len(docs)==16;return tok,windows,docs


def hits(result,x,q):
    p,c,f=result; keep=np.isin(p,q);p,c,f=p[keep],c[keep],f[keep];idx=np.searchsorted(q,p);assert np.array_equal(q[idx],p)
    h=np.zeros(len(q),bool);h[idx]=((c==x[p+1,None])&(f[:,:,0]!=0)).any(1);return h


def main():
    a=argparse.ArgumentParser();a.add_argument('--report',type=Path,required=True); args=a.parse_args();tok,windows,docs=sample(); mods=[load('compact-trigrams'),load('implied-overlap')];passes=[]
    for m in mods:m.candidates(windows[0][1],tok)
    for rep in range(2):
        counts=np.zeros((len(docs),4),np.int64);times=[]
        for k,(d,x,q) in enumerate(windows):
            dt=[0.,0.]; res=[None,None]
            for arm in ((0,1) if (k+rep)%2==0 else (1,0)):
                gc.collect();start=time.perf_counter();res[arm]=mods[arm].candidates(x,tok);dt[arm]=time.perf_counter()-start
            assert np.array_equal(res[0][0],res[1][0]);old,new=[hits(out,x,q) for out in res];counts[d]+=np.bincount(old.astype(int)+2*new,minlength=4);times.append(dt);del res
        if rep==0:first=counts.copy()
        else:assert np.array_equal(first,counts)
        seconds=np.sum(times,axis=0);passes.append(dict(seconds=seconds.tolist(),ratio=float(seconds[1]/seconds[0]),window_seconds=times));print('pass',rep,seconds,flush=True)
    for row,c in zip(docs,counts):assert c.sum()==row['targets'];row.update(only_ten=int(c[1]),only_twenty=int(c[2]))
    n,loss,gain,both=map(int,counts.sum(0)); delta=counts[:,2]-counts[:,1];r=dict(seed=1093,windows=len(windows),docs=docs,passes=passes,ten=loss+both,twenty=gain+both,gained=gain,lost=loss,positive=int((delta>0).sum()),targets=n+loss+gain+both)
    with args.report.open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print({k:v for k,v in r.items() if k not in ('passes','docs')})


if __name__=='__main__':main()
