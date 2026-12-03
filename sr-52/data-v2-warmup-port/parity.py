"""Compare actual stock and candidate packers, holding every synthetic document fixed."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
stock=here.parent/'data-v2-control15/recipe'; cand=here/'recipe'
sys.path.insert(0,str(stock))
import train as base
spec=importlib.util.spec_from_file_location('candidate',cand/'train.py'); new=importlib.util.module_from_spec(spec);spec.loader.exec_module(new)


def run():
    files={p.name for p in stock.iterdir() if p.is_file()};assert files=={p.name for p in cand.iterdir() if p.is_file()}
    assert {f for f in files if (stock/f).read_bytes()!=(cand/f).read_bytes()}=={'train.py'}
    old=(stock/'train.py').read_text();cur=(cand/'train.py').read_text();a=cur.index('            crop_warm = min(warm, T // 8)');b=cur.index('        elif adaptive_multi_win:',a);assert cur[:a]+cur[a:b].split('\n',1)[1].replace('crop_warm','warm')+cur[b:]==old
    for T in (16384,32768):
        rng=np.random.default_rng(5291);lens=[21,100,T//4,T//2,T,T+1,2*T,3*T+11,*rng.integers(T+2,4*T,32)];edge=np.cumsum([0,*lens]);offs=np.column_stack((edge[:-1],edge[1:]));ids=rng.integers(2,1024,int(edge[-1]));ids[edge[1:]-1]=1;cats=rng.integers(0,9,len(ids),dtype=np.uint8);hv=rng.integers(0,2**31,len(lens));changed=extra=bins_checked=0
        for one,adaptive in ((True,False),(False,False),(False,True)):
            for ep in (0,1,2):
                kw=dict(one_win_per_sess=one,adaptive_multi_win=adaptive,epoch=ep,win_jitter=True,sess_hashes=hv)
                A=base.build_eval_aligned_bins(offs,T,**kw);B=new.build_eval_aligned_bins(offs,T,**kw);assert len(A)==len(B)
                for x,z in zip(A,B):
                    oracle=[(i,a,b,min(sf,T//8) if one else sf) for i,a,b,sf in x];assert z==oracle
                    left=base.assemble_and_tag_bin_fast(ids,cats,x,T,0,1);right=new.assemble_and_tag_bin_fast(ids,cats,z,T,0,1);assert np.array_equal(left[0],right[0]);y,c,v=base.build_dense_targets(*(u[None] for u in left),1);q,d,w=new.build_dense_targets(*(u[None] for u in right),1);assert np.array_equal(y,q) and np.all(w[v]) and np.array_equal(c[v],d[v]);idx=np.flatnonzero(w&~v);assert not len(idx) or (one and len(z)==1 and z[0][1]>offs[z[0][0],0] and idx.min()+1>=T//8);changed+=int(bool(len(idx)));extra+=len(idx);bins_checked+=1
        assert changed and extra;print(json.dumps(dict(T=T,bins=bins_checked,changed=changed,new_valid=extra)),flush=True)


if __name__=='__main__':run()
