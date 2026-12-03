"""Select denser of two legal crops without changing native session inclusion."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-native-pack-modes'
spec=importlib.util.spec_from_file_location('native',OLD/'run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);t=p.t


def main():
    old=json.loads((OLD/'results.json').read_text());rows=[]
    for seed,ex in [(4917,None),(4921,4917)]:
        tok,ids,cats,offs,hs,full=p.prepare(seed,ex)
        for T in (16384,32768):
            n=1+np.maximum(0,(offs[:,1]-offs[:,0]-T+T//2-1)//(T//2));alt=((hs&0x7fffffff).astype(np.int64)+n//2)%n
            def counts(phase):
                bins=t.build_eval_aligned_bins(offs,T,sess_hashes=phase);out=np.zeros((len(offs),2),np.int64)
                for b in bins:
                    v,c,e=t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id);_,ca,val=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);src=np.concatenate([np.full(hi-lo,s) for s,lo,hi,_ in b]);
                    for j,cat in enumerate((6,7)):
                        pos=np.flatnonzero(val&(ca==cat))+1;np.add.at(out[:,j],src[pos],1)
                return len(bins),out
            bins,a=counts(hs);nb,b=counts(alt);swap=b.sum(1)>a.sum(1);nb2,y=counts(np.where(swap,alt.astype(np.uint64),hs));assert bins==nb==nb2 and np.array_equal(y,np.where(swap[:,None],b,a));gain=(y-a).sum(1);assert min(gain)>=0
            if ex is None:assert int(a.sum())==next(r['args'] for r in old['rows'] if r['T']==T and r['one_window'])
            rows.append(dict(seed=seed,T=T,positions=bins*T,full=full,ref=a.sum(0).tolist(),choice=y.sum(0).tolist(),strict_alt_wins=int(swap.sum()),candidate_ties=int((a.sum(1)==b.sum(1)).sum()),strict_ref_wins=int((a.sum(1)>b.sum(1)).sum()),largest_share_of_gain=float(gain.max()/gain.sum()) if gain.sum() else 0))
    print(json.dumps(dict(rows=rows,scope='Epoch-zero unsharded native TRAIN geometry, categories 6/7, target selection uses training labels. Not held likelihood, wall time or Dev BPB.'),indent=2))

if __name__=='__main__':main()
