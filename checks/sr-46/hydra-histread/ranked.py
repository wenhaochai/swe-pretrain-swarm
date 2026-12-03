"""Offline suffix-rank scan for the same strictly prefix-only distribution as readout.py."""
import numpy as np
import torch


def plan(row,eos):
    ids=np.asarray(row,np.int64); n=len(ids)
    if n==0:return ids,[],[]
    assert n<=32768 and ids.min()>=0 and ids.max()<65536
    end=np.flatnonzero(ids!=eos); key=(np.cumsum(ids==eos,dtype=np.int64)[end]<<16) | ids[end]
    ranks=[]; totals=[]
    for k in (1,2,4,8):
        ordered=np.argsort(key,kind='stable'); p=end[ordered]; v=key[ordered]
        cls=np.zeros(n,np.int64); count=np.zeros(n,np.int64)
        if len(p):
            first=np.r_[True,v[1:]!=v[:-1]]; seq=np.arange(len(p)); cls[p]=first.cumsum(); count[p]=seq-np.maximum.accumulate(np.where(first,seq,0))
        ranks.append(cls); totals.append(count)
        if k!=8:
            end=end[end>=2*k-1];end=end[cls[end-k]!=0];key=(cls[end-k]<<16)|cls[end]
    return ids,ranks,totals


def tiles(row,eos,cap=.8,max_cells=262144):
    """Yield disjoint position × token tiles of sparse log-odds; at most max(max_cells,N) cells per tile."""
    ids,ranks,totals=plan(row,eos);n=len(ids)
    if not n:return
    assert 0<cap<=1 and max_cells>0
    inv=np.ones(n,np.float64); factors=[]
    for count in totals:
        factors.append(inv*.25); inv=inv*(1+.25*count)
    scale=np.ones(n,np.float64)
    if cap<1:
        clipped=inv>1/(1-cap);scale[clipped]=(cap/(1-cap))/(inv[clipped]-1)
    success=np.r_[ids[1:],-1];end=np.flatnonzero(ranks[0]); perm=end[np.argsort(ranks[0][end],kind='stable')]; keys=ranks[0][perm]
    for group in np.split(perm,np.flatnonzero(keys[1:]!=keys[:-1])+1):
        if len(group)<2:continue
        # Last occurrence's successor has no future query in this group. Excluding it
        # affects tiling only; prior counts, not token-set membership, grant copy mass.
        seq=success[group]; vocab=np.unique(seq[:-1]); assert np.all(vocab>=0) and not np.any(vocab==eos)
        width=max(1,min(len(vocab),max_cells//len(group))); orders=[]
        for cls,count,factor in zip(ranks,totals,factors):
            valid=np.flatnonzero(cls[group]!=0); order=valid[np.argsort(cls[group[valid]],kind='stable')]
            if len(order)<2:continue
            den=count[group[order]]; sel=np.flatnonzero(den); q=order[sel]; starts=sel-den[sel]
            if len(sel):orders.append((order,sel,q,starts,factor[group[q],None]))
        for j in range(0,len(vocab),width):
            tok=vocab[j:j+width];obs=seq[:,None]==tok; odds=np.zeros(obs.shape,np.float64)
            for order,sel,q,starts,factor in orders:
                # Exclusive cumulative sums in (suffix key, time) order.
                s=np.zeros((1+len(order),len(tok)),dtype=np.int32);np.cumsum(obs[order],axis=0,dtype=np.int32,out=s[1:]);odds[q]+=(s[sel]-s[starts])*factor
            ix,u=np.nonzero(odds)
            if len(ix):yield group[ix],tok[u],np.log(odds[ix,u]*scale[group[ix]]).astype(np.float32)


def pack_tiles(stream,limit=65536):
    # Thousands of short (one-token-suffix) groups should not mean thousands of GPU launches.
    assert limit>0
    buf=[np.empty(limit,dtype=d) for d in (np.int64,np.int64,np.float32)]; used=0
    for tile in stream:
        start=0
        while start<len(tile[0]):
            take=min(limit-used,len(tile[0])-start)
            for dst,src in zip(buf,tile):dst[used:used+take]=src[start:start+take]
            used+=take;start+=take
            if used==limit:
                yield buf
                buf=[np.empty(limit,dtype=d) for d in (np.int64,np.int64,np.float32)];used=0
    if used:yield [x[:used] for x in buf]


def mix_(z,ids,eos,cap=.8,max_cells=262144,chunk=128):
    assert z.dtype==torch.float32 and z.shape[:2]==ids.shape and chunk>0
    for b,row in enumerate(ids.detach().cpu().numpy()):
        # This single normalizer must be computed before any tile mutates logits.
        norm=torch.empty(len(row),device=z.device,dtype=z.dtype)
        for s in range(0,len(row),chunk):norm[s:s+chunk]=z[b,s:s+chunk].logsumexp(-1)
        for payload in pack_tiles(tiles(row,eos,cap,max_cells)):
            i,t,log_r=[torch.as_tensor(v,device=z.device) for v in payload];z[b,i,t]=torch.logaddexp(z[b,i,t],norm[i]+log_r)
    return z
