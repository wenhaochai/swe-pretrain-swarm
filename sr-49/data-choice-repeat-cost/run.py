"""Check whether repeated dense-window choices trade distinct positions for repeat exposure."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;P=HERE.parent/'data-two-choice-rank-index'
spec=importlib.util.spec_from_file_location('rankidx',P/'run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r);t=r.t


def positions(b,ids,cats,T,tok):
    v,c,e=t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id);_,y,ok=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);p=np.flatnonzero(ok&np.isin(y,[6,7]))+1;src=np.concatenate([np.arange(lo,hi) for _,lo,hi,_ in b]);return src[p]


def main():
    old=json.loads((r.OLD/'results.json').read_text());rows=[]
    for seed,ex in ((4917,None),(4921,4917)):
        tok,ids,cats,offs,hs,full=r.m.p.prepare(seed,ex);idx=r.Index(ids,cats,tok.eos_id)
        for T in (16384,32768):
            ref=next(v for v in old['rows'] if v['T']==T and v['seed']==seed);n=1+np.maximum(0,(offs[:,1]-offs[:,0]-T+T//2-1)//(T//2));alt=((hs&0x7fffffff).astype(np.int64)+n//2)%n
            seen={s:np.zeros(len(ids),bool) for s in ('ref','greedy','first_only')};exp=dict.fromkeys(seen,0)
            for ep in range(4):
                aa,bb=[t.build_eval_aligned_bins(offs,T,sess_hashes=h,epoch=ep) for h in (hs,alt)];assert len(aa)*T==ref['positions']
                for a,b in zip(aa,bb,strict=True):
                    x=positions(a,ids,cats,T,tok);y=x
                    if a!=b:
                        assert len(a)==len(b)==1 and a[0][0]==b[0][0] and idx.count(a[0])==len(x)
                        if idx.count(b[0])>len(x):y=positions(b,ids,cats,T,tok);assert len(y)==idx.count(b[0])
                    for s,p in [('ref',x),('greedy',y),('first_only',x if ep else y)]:seen[s][p]=True;exp[s]+=len(p)
                unique={s:int(v.sum()) for s,v in seen.items()};assert all(unique[s]<=min(full,exp[s]) for s in seen)
                if ep==0:assert unique['ref']==sum(ref['ref']) and unique['greedy']==sum(ref['choice']) and unique==exp
                rows.append(dict(seed=seed,T=T,epochs=ep+1,full=full,positions=(ep+1)*ref['positions'],exposures=exp.copy(),unique=unique))
    ends=[v for v in rows if v['epochs']==4];print(json.dumps(dict(rows=rows,gate=all(v['unique']['greedy']>v['unique']['ref'] for v in ends),scope='Equal positions across four complete nominal epochs, not realized H100 exposure or held likelihood.'),indent=2))

if __name__=='__main__':main()
