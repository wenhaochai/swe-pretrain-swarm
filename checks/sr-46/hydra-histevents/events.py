"""Batched exact suffix-count contributions; no per-suffix Python loop or dense class × token tiles."""
import numpy as np
import torch


def classes(ids,eos):
    n=len(ids); ends=np.flatnonzero(ids!=eos); key=(np.cumsum(ids==eos,dtype=np.int64)[ends]<<16)|ids[ends]
    for k in (1,2,4,8):
        ordered=np.argsort(key,kind='stable'); p=ends[ordered]; v=key[ordered]; rank=np.zeros(n,np.int64); den=np.zeros(n,np.int64)
        first=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]]) if len(v) else np.array([],np.int64)
        size=np.r_[0,np.diff(np.r_[first,len(p)])]; start=np.r_[0,first]
        rank[p]=np.repeat(np.arange(1,len(size)),size[1:]);den[p]=np.arange(len(p))-start[rank[p]]
        yield k,ends,p,rank,den,start,size
        if k!=8:
            ends=ends[ends>=2*k-1];ends=ends[rank[ends-k]!=0];key=(rank[ends-k]<<16)|rank[ends]


def batches(row,eos,orders=(1,2,4,8),cap=.8,batch=65536):
    ids=np.asarray(row,np.int64);n=len(ids)
    if not n:return
    assert n<=32768 and ids.min()>=0 and ids.max()<65536 and 0<cap<=1 and batch>0
    records=[]; inv=np.ones(n,np.float64)
    for k,ends,p,cls,den,start,size in classes(ids,eos):
        if k not in orders:continue
        factor=inv*.25; inv=inv*(1+den*.25)
        ev=ends[den[ends]+1<size[cls[ends]]]
        if not len(ev):continue
        tok=ids[ev+1];assert not np.any(tok==eos)
        sig=(cls[ev]<<16)|tok; order=sig.argsort(kind='stable'); sig=sig[order];ev=ev[order];tok=tok[order]
        first=np.r_[True,sig[1:]!=sig[:-1]]; j=np.arange(len(ev));hits=1+j-np.maximum.accumulate(np.where(first,j,0))
        # In the suffix's time-sorted row list this count applies from the next
        # occurrence up to and including the next observation of the same token.
        lo=start[cls[ev]]+den[ev]+1;hi=start[cls[ev]]+size[cls[ev]]
        same=~first[1:];hi[:-1][same]=lo[1:][same];length=hi-lo;assert (length>0).all()
        records.append((p,factor,tok,hits,lo,np.r_[0,np.cumsum(length)]))
    scale=np.ones_like(inv)
    if cap<1:
        clipped=inv>1/(1-cap);scale[clipped]=(cap/(1-cap))/(inv[clipped]-1)
    for p,factor,tok,hits,lo,offset in records:
        for a in range(0,int(offset[-1]),batch):
            b=min(a+batch,int(offset[-1]));j=offset.searchsorted(a,side='right')-1;q=offset.searchsorted(b,side='left');edges=offset[j:q+1].copy();edges[0]=a;edges[-1]=b
            ev=np.repeat(np.arange(j,q),np.diff(edges));ix=p[lo[ev]+np.arange(a,b)-offset[ev]]
            yield ix,tok[ev],np.log((hits[ev]*factor[ix])*scale[ix]).astype(np.float32)


def mix_(z,ids,eos,orders=(1,2,4,8),cap=.8,batch=65536):
    assert z.dtype==torch.float32 and z.shape[:2]==ids.shape
    for b,row in enumerate(ids.detach().cpu().numpy()):
        norm=torch.empty(len(row),device=z.device,dtype=z.dtype)
        for s in range(0,len(row),128): norm[s:s+128]=z[b,s:s+128].logsumexp(-1)
        for payload in batches(row,eos,orders,cap,batch):
            # Within each order every cell is unique. Between orders bonuses add
            # sequentially to the same original unnormalized distribution.
            i,t,l=[torch.as_tensor(v,device=z.device) for v in payload]
            z[b,i,t]=torch.logaddexp(z[b,i,t],norm[i]+l)
    return z
