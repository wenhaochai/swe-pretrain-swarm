"""Logical K/V rows requested and padded dot work; neither counts cache misses."""
from pathlib import Path
import sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));from model import EOS_ID


def counts(cuts,w,bm):
    q=np.arange(0,cuts[-1],bm);end=np.minimum(q+bm,cuts[-1]);lo=cuts[np.searchsorted(cuts,q,side='right')-1]
    if w:lo=np.maximum(lo,q-w+1)
    start=lo//64*64;rows=end-start;visits=((rows+63)//64).sum()
    return [visits,rows.sum(),visits*bm*64]


def dense(cuts,w,bm):
    i=np.arange(cuts[-1]);doc=np.searchsorted(cuts,i,side='right');d=i[:,None]-i
    valid=(doc[:,None]==doc)&(d>=0)
    if w:valid&=d<w
    visits=rows=0
    for q in range(0,len(i),bm):
        end=min(q+bm,len(i));keys=valid[q:end].any(axis=0)
        for k in range(0,end,64):
            if keys[k:k+64].any():visits+=1;rows+=min(64,end-k)
    return [visits,rows,visits*bm*64]

rng=np.random.default_rng(5358)
for n in (1,31,32,33,63,64,65,131,2048):
    for cuts in (np.array([0,n]),np.unique(np.r_[0,rng.integers(n,size=17),n])):
        for bm in (32,64):
            for w in (0,1,33,64,1024):assert counts(cuts,w,bm)==dense(cuts,w,bm)
T=2048;world=8;steps=4096;data=np.memmap('/data/train/tokens.bin',np.uint32,'r');rng=np.random.default_rng(0)
work=np.empty((steps,world,2,2,3),dtype=np.int64)
for i in range(steps):
    off=int(rng.integers(len(data)-T*world+1))
    for rank,row in enumerate(data[off:off+T*world].reshape(world,T)):
        cuts=np.r_[0,np.flatnonzero(row[:-1]==EOS_ID)+1,T]
        for j,w in enumerate((0,1024)):
            for k,bm in enumerate((64,32)):work[i,rank,j,k]=counts(cuts,w,bm)
for j,w in enumerate((0,1024)):
    for agg,x in [('rank',work[:,:,j].mean(axis=(0,1))),('step_max',work[:,:,j].max(axis=1).mean(axis=0))]:
        print(json.dumps(dict(window=w,agg=agg,metrics=['visits','kv_rows','dot_cells'],q64=x[0].tolist(),q32=x[1].tolist(),ratio=(x[1]/x[0]).tolist())))
