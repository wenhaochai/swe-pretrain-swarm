"""Compare early diversity of one-window-per-session crop permutations."""
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-native-pack-modes'
spec=importlib.util.spec_from_file_location('native',OLD/'run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);t=p.t


def stride(n):
    return min((i for i in range(1,n) if math.gcd(i,n)==1),key=lambda i:(abs(2*i-n),i)) if n>1 else 1


def main():
    old=json.loads((OLD/'results.json').read_text());tok,ids,cats,offs,hs,full=p.prepare();assert full==old['full_args'];rows=[]
    for T in (16384,32768):
        ref=next(r for r in old['rows'] if r['T']==T and r['one_window']);S=T//2;nwins=[1+max(0,(int(b-a)-T+S-1)//S) for a,b in offs];strides=[stride(n) for n in nwins];assert all(len({(j*k)%n for j in range(n)})==n for n,k in zip(nwins,strides))
        for spread in (False,True):
            seen=np.zeros(len(ids),bool);exposures=0
            for ep in range(4):
                # Reference selects (epoch + hash) % n. Shift its phase to (epoch * stride + hash) % n.
                phase=np.array([((int(h)&0x7fffffff)+ep*((k if spread else 1)-1))%n for h,k,n in zip(hs,strides,nwins)],np.uint64)
                bins=t.build_eval_aligned_bins(offs,T,one_win_per_sess=True,sess_hashes=phase,epoch=ep);assert len(bins)==ref['bins'];count=0
                for b in bins:
                    v,c,e=t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id);_,ca,val=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);pos=np.flatnonzero(val&np.isin(ca,[6,7]))+1
                    src=np.concatenate([np.arange(lo,hi) for _,lo,hi,_ in b]);assert np.all(pos<len(src));seen[src[pos]]=True;count+=len(pos)
                exposures+=count;unique=int(seen.sum());assert unique<=min(full,exposures)
                if ep==0:assert count==unique==ref['args']
                rows.append(dict(T=T,spread=spread,epochs=ep+1,positions=len(bins)*T*(ep+1),exposures=exposures,unique=unique,coverage=unique/full))
    gains=[]
    for T in (16384,32768):
        for ep in (2,4):
            a,b=[r for r in rows if r['T']==T and r['epochs']==ep];assert a['positions']==b['positions'];gains.append(dict(T=T,epochs=ep,delta_unique=b['unique']-a['unique'],delta_fraction=b['coverage']-a['coverage']))
    print(json.dumps(dict(full=full,rows=rows,gains=gains,gate=all(g['delta_unique']>0 for g in gains),scope='Unique original argument-token positions, same complete epochs, unsharded TRAIN panel. Not equal wall time or neural BPB.'),indent=2))

if __name__=='__main__':main()
