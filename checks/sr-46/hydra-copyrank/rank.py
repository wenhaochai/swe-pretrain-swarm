"""Exact suffix doubling with one stable integer sort per order; no hashing."""
import numpy as np

def ranked(row,eos):
    ids=np.asarray(row,dtype=np.int64); n=len(ids); out=np.full(n,-1,dtype=np.int64)
    if n<2:return out
    # Bounds of the official model/window; 16-bit token ids and <=32768 segments.
    assert n<=32768 and ids.min()>=0 and ids.max()<65536
    end=np.arange(1,n); end=end[(ids[end-1]!=eos)&(ids[end]!=eos)]
    seg=np.cumsum(ids==eos,dtype=np.int64)
    keys=(seg[end]<<32) | (ids[end-1]<<16) | ids[end]
    for k in (2,4,8):
        if len(end)<2:break
        perm=keys.argsort(kind='stable'); pos=end[perm]; ordered=keys[perm]; same=ordered[:-1]==ordered[1:]
        # End positions were already temporal; stable ties point to the last earlier end.
        out[pos[1:][same]]=ids[pos[:-1][same]+1]
        if k==8:break
        ranks=np.zeros(n,dtype=np.int64); ranks[pos]=np.cumsum(np.r_[True,~same],dtype=np.int64)
        end=end[end>=2*k-1];end=end[ranks[end-k]!=0]
        # Both contiguous halves are EOS-free, and their classes exactly identify the halves.
        keys=(ranks[end-k]<<16) | ranks[end]
    return out
