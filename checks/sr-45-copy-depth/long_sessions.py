"""Paired depth-5 vs depth-10 shortlist coverage in genuine sliding 32K TRAIN windows."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from screen import old,new,SourceDecoder,fit_copy_tokenizer,score
from nanotb import bpb


def support(mod,x,tok,queries):
    p,c,f=mod.candidates(x,tok)
    keep=np.isin(p,queries); p,c,f=p[keep],c[keep],f[keep]
    ix=np.searchsorted(queries,p); assert np.array_equal(queries[ix],p)
    result=np.zeros(len(queries),dtype=np.uint8)
    valid=f[:,:,0]!=0; hit=valid & (c==x[p+1,None]); row,col=np.where(hit)
    assert len(set(row.tolist()))==len(row)
    src=(f[row,col,1]>0).astype('uint8')+2*(f[row,col,2]>0).astype('uint8'); assert (src!=0).all()
    result[ix[row]]=src
    return result,ix


def measure(ids,mask,tok,cap):
    states=[Counter(),Counter()]; covered=np.zeros(len(ids),bool)
    for lo,hi,start,pre in bpb.plan(len(ids),cap-1,tok.bos_id,ids[0]):
        j=np.flatnonzero(mask[start:hi])+start; assert not covered[j].any();covered[j]=True
        if not len(j):continue
        x=np.asarray(([tok.bos_id] if pre else [])+ids[lo:hi]); q=j-lo-1+int(pre)
        assert (q>=0).all() and np.array_equal(x[q+1],np.asarray(ids)[j]); a,p=support(old,x,tok,q); b,v=support(new,x,tok,q); assert np.array_equal(p,v)
        gain=(a==0)&(b!=0); loss=(a!=0)&(b==0); s=states[int(lo>0)]
        s.update(targets=len(q),candidate_rows=len(p),old_hits=int((a!=0).sum()),new_hits=int((b!=0).sum()),gains=int(gain.sum()),losses=int(loss.sum()))
        for tag,side,which in [('gain',b,gain),('loss',a,loss)]:
            for i,name in enumerate(('raw','rendered','both'),1):s[tag+'_'+name]+=int(((side==i)&which).sum())
    assert np.array_equal(mask,covered)
    return states


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    src=Path('/data');off=np.load(src/'train/offsets.npy');t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r');dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'))
    lengths=off[:,1]-off[:,0];pool=np.flatnonzero((lengths>=32768)&(lengths<=65536));assert 16<=len(pool)<len(off)-64
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=991,exclude_src_set=set(pool),slice_toks=2048)
    caps=(4096,32768); pooled={k:[Counter(),Counter()] for k in caps};docs=[]
    for i in np.random.default_rng(991).permutation(pool):
        txt=dec.decode_body(t,*map(int,off[i]))[0];ids=tok.encode(txt)
        if len(ids)<=32768:continue
        assert tok.decode(ids)==txt
        spans=score.tool_args_spans(txt,score.tool_call_spans(txt,score.assistant_spans(txt)));mask=score.model_output_mask(txt,np.asarray(tok.token_offsets(txt)),spans)
        row=dict(source_id=int(i),model_length=len(ids),targets=int(mask.sum()),argument_bytes=score.span_bytes(txt,spans),net={})
        for cap in caps:
            counts=measure(ids,mask,tok,cap); assert sum(c['targets'] for c in counts)==row['targets']; row['net'][cap]=sum(c['gains']-c['losses'] for c in counts)
            for dest,c in zip(pooled[cap],counts):dest.update(c)
        docs.append(row);print(len(docs),row['model_length'],row['net'],flush=True)
        if len(docs)==16:break
    assert len(docs)==16
    result=dict(seed=991,pool_size=len(pool),docs=docs,first_window_then_later=pooled)
    with a.report.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
