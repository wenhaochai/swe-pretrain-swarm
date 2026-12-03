"""Session-held transfer of fixed-position denser crop selection, not Dev BPB."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-native-two-choice'
spec=importlib.util.spec_from_file_location('choice',OLD/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);t=m.t


def extract(v,c,e,eos,V):
    trg,ca,ok=t.build_dense_targets(v[None,:],c[None,:],e[None,:],eos);mask=ok&np.isin(ca,[6,7]);return v[mask].astype(np.int64)*V+trg[mask]


def score(fit,test,V):
    k,c=np.unique(fit,return_counts=True);ctx=np.bincount(k//V,weights=c,minlength=V);base=(1+np.bincount(k%V,weights=c,minlength=V))/(len(fit)+V);q,f=np.unique(test,return_counts=True);j=k.searchsorted(q).clip(max=len(k)-1);n=np.where(k[j]==q,c[j],0);pr=(n+8*base[q%V])/(ctx[q//V]+8);return float(-np.average(np.log2(pr),weights=f))


def prepare():
    old=json.loads((OLD/'results.json').read_text());fits={};tests={};pieces=None
    for seed,ex in [(4917,None),(4921,4917)]:
        tok,ids,cats,offs,hs,full=m.p.prepare(seed,ex);V=tok.vocab_size
        if pieces is None:pieces=tok.pb
        else:assert pieces==tok.pb
        tests[seed]=np.concatenate([extract(ids[a:b],cats[a:b],np.ones(b-a,bool),tok.eos_id,V) for a,b in offs]);assert len(tests[seed])==full
        for T in (16384,32768):
            ref=next(r for r in old['rows'] if r['seed']==seed and r['T']==T);n=1+np.maximum(0,(offs[:,1]-offs[:,0]-T+T//2-1)//(T//2));alt=((hs&0x7fffffff).astype(np.int64)+n//2)%n
            def parts(phase):
                bins=t.build_eval_aligned_bins(offs,T,sess_hashes=phase);assert len(bins)*T==ref['positions'];out=[]
                for b in bins:
                    v,c,e=t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id);out.append(extract(v,c,e,tok.eos_id,V))
                return bins,out
            bins,a=parts(hs);other,b=parts(alt);assert [[i for i,*_ in seg] for seg in bins]==[[i for i,*_ in seg] for seg in other]
            for seg,x,y in zip(bins,a,b):
                if len(seg)>1:assert np.array_equal(x,y)
            lo=np.concatenate(a);hi=np.concatenate([x if len(x)>=len(y) else y for x,y in zip(a,b)]);assert len(lo)==sum(ref['ref']) and len(hi)==sum(ref['choice']);fits[seed,T]=lo,hi
    return fits,tests,V


def main():
    fits,tests,V=prepare();rows=[]
    for (s,T),(lo,hi) in fits.items():
        other=4921 if s==4917 else 4917;q=tests[other];a=score(lo,q,V);b=score(hi,q,V);rows.append(dict(fit_seed=s,test_seed=other,T=T,test_targets=len(q),ref=a,choice=b,delta=b-a))
    print(json.dumps(dict(rows=rows,gate=all(r['delta']<0 for r in rows),scope='Session-disjoint TRAIN panels, shared TRAIN-fit tokenizer, fixed packed positions not fixed number of fit targets. Pooled bits/argument target token, no neural model or Dev BPB.'),indent=2))

if __name__=='__main__':main()
