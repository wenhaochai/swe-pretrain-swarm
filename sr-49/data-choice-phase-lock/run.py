"""Choose an initial native phase, then advance it normally for every later epoch."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-choice-repeat-cost'
spec=importlib.util.spec_from_file_location('repeat',OLD/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);t=m.t


def main():
    old=json.loads((OLD/'results.json').read_text());rows=[]
    for seed,ex in ((4917,None),(4921,4917)):
        tok,ids,cats,offs,hs,full=m.r.m.p.prepare(seed,ex);idx=m.r.Index(ids,cats,tok.eos_id)
        for T in (16384,32768):
            n=1+np.maximum(0,(offs[:,1]-offs[:,0]-T+T//2-1)//(T//2));alt=((hs&0x7fffffff).astype(np.int64)+n//2)%n;phase=hs.copy();aa,bb=[t.build_eval_aligned_bins(offs,T,sess_hashes=h) for h in (hs,alt)]
            for a,b in zip(aa,bb,strict=True):
                if a!=b:
                    assert len(a)==len(b)==1 and a[0][0]==b[0][0];s=a[0][0]
                    if idx.count(b[0])>idx.count(a[0]):phase[s]=alt[s]
            # Both arms only change starting phase of an exhaustive cyclic permutation.
            for x,y,k in zip(hs,phase,n):
                starts=[(int(v)&0x7fffffff)%int(k) for v in (x,y)];assert all(len({(s+j)%k for j in range(k)})==k for s in starts)
            seen=np.zeros(len(ids),bool);exposures=0
            for ep in range(4):
                ref=next(v for v in old['rows'] if v['seed']==seed and v['T']==T and v['epochs']==ep+1);bins=t.build_eval_aligned_bins(offs,T,sess_hashes=phase,epoch=ep);assert len(bins)*T*(ep+1)==ref['positions']
                for b in bins:
                    q=m.positions(b,ids,cats,T,tok);exposures+=len(q);seen[q]=True
                unique=int(seen.sum());assert unique<=min(full,exposures)
                if ep==0:assert unique==exposures==ref['unique']['greedy']
                rows.append(dict(seed=seed,T=T,epochs=ep+1,full=full,exposures=exposures,unique=unique,delta_unique={s:unique-v for s,v in ref['unique'].items()},delta_exposures=exposures-ref['exposures']['ref']))
    print(json.dumps(dict(rows=rows,gate=all(v['delta_unique']['ref']>0 for v in rows if v['epochs']==4),scope='Complete unsharded nominal epochs on the same TRAIN sessions. Fixed chosen phase, not held likelihood or official Dev BPB.'),indent=2))

if __name__=='__main__':main()
