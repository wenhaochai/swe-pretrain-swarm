"""Geometric eligibility for mask-free 64x64 attention tiles; no kernel timings."""
from functools import lru_cache
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M


def classify(cuts,w,rel):
    n=cuts[-1];q=np.arange(0,n,64);k=q[None,:];end=np.minimum(q+63,n-1)
    start=lambda i:cuts[np.searchsorted(cuts,i,side='right')-1]
    lo=start(q);lo=np.maximum(lo,q-w+1) if w else lo
    visited=(k<=q[:,None])&(k+63>=lo[:,None])
    full=(q[:,None]+63<n)&(k+63<=q[:,None])&(k>=start(end)[:,None])
    if w:full&=end[:,None]-k<w
    return visited,full,full&(q[:,None]-(k+63)>=rel)


def oracle(cuts,w,rel):
    n=cuts[-1];idx=np.arange(n);d=idx[:,None]-idx;seg=np.searchsorted(cuts,idx,side='right');v=(seg[:,None]==seg)&(d>=0)
    if w:v&=d<w
    def blocks(a):
        a=np.pad(a,((0,(-n)%64),(0,(-n)%64)));return a.reshape(len(a)//64,64,-1,64)
    return blocks(v).any((1,3)),blocks(v).all((1,3)),blocks(v&(d>=rel)).all((1,3))


@lru_cache(maxsize=256)
def counts(cuts,w,rel):return tuple(int(x.sum()) for x in classify(np.asarray(cuts),w,rel))

if __name__=='__main__':
    rng=np.random.default_rng(5355)
    for n in (1,63,64,65,129,257,1027,2048):
        for cuts in (np.array([0,n]),np.unique(np.r_[0,n,np.array([1,63,64,65,127,128]).clip(0,n)]),np.unique(np.r_[0,n,rng.integers(n,size=13)])):
            for w in (0,1,64,65,1024):
                a=classify(cuts,w,1024);b=oracle(cuts,w,1024);assert all(np.array_equal(x,y) for x,y in zip(a,b))
    T=2048;world=8;steps=4096;ws=(0,M.CONFIG['sliding_window_size']);rel=M.CONFIG['rel_extent'];tot=np.zeros((2,3),dtype=np.int64)
    data=np.memmap('/data/train/tokens.bin',np.uint32,'r');rng=np.random.default_rng(0)
    for i in range(steps):
        off=int(rng.integers(len(data)-world*T+1));rows=data[off:off+world*T].reshape(world,T)
        for row in rows:
            cuts=tuple(np.r_[0,np.flatnonzero(row[:-1]==M.EOS_ID)+1,T]);tot+=[counts(cuts,w,rel) for w in ws]
    for w,(v,f,b) in zip(ws,tot):print(json.dumps(dict(window=w,visited=int(v),full=int(f),full_beyond_rel=int(b),full_fraction=f/v,beyond_fraction=b/v)))
