"""Forward/dQ loop tile counts per query head, not kernel timings."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M


def tiles(cuts,window):
    # Earliest visible key is monotone in query index; the first query sets tile start.
    q=np.arange(0,cuts[-1],64);start=cuts[np.searchsorted(cuts,q,side='right')-1]
    if window:start=np.maximum(start,q-window+1)
    return int((q//64-start//64+1).sum())


def dense(cuts,window):
    i=np.arange(cuts[-1]);doc=np.searchsorted(cuts,i,side='right');d=i[:,None]-i
    valid=(doc[:,None]==doc)&(d>=0)
    if window:valid&=d<window
    pad=(-len(i))%64;valid=np.pad(valid,((0,pad),(0,pad)))
    return valid.reshape(len(valid)//64,64,-1,64).any(axis=(1,3)).sum()

rng=np.random.default_rng(5354)
for n in (1,63,64,65,128,129,1027,2048):
    for cuts in (np.array([0,n]),np.unique(np.r_[0,rng.integers(n,size=13),n])):
        for w in (0,1,64,65,1024):assert tiles(cuts,w)==dense(cuts,w)
T=2048;world=8;steps=4096;windows=(0,M.CONFIG['sliding_window_size']);rng=np.random.default_rng(0)
data=np.memmap('/data/train/tokens.bin',np.uint32,'r');work=np.empty((steps,world,2),dtype=int);multi=np.empty((steps,world),dtype=bool)
for i in range(steps):
    start=int(rng.integers(len(data)-T*world+1));ids=data[start:start+world*T].reshape(world,T)
    for rank,row in enumerate(ids):
        cuts=np.r_[0,np.flatnonzero(row[:-1]==M.EOS_ID)+1,T];multi[i,rank]=len(cuts)>2
        work[i,rank]=[tiles(cuts,w) for w in windows]
mixed=multi.any(axis=1)&~multi.all(axis=1)
for j,w in enumerate(windows):
    x=work[:,:,j];mx=x.max(axis=1);ties=(x==mx[:,None])&multi
    print(json.dumps(dict(window=w,mean_rank_tiles=x.mean(),mean_step_max=mx.mean(),min_step_max=int(mx.min()),max_step_max=int(mx.max()),multi_rank_mean=x[multi].mean(),mixed_steps=int(mixed.sum()),mixed_multi_at_max=int(ties[mixed].any(axis=1).sum()))))
