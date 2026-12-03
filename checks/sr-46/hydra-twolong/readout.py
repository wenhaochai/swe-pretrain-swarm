"""Two-witness readout prototype, FP32 output of a base LM, independent row and call."""
import math
import numpy as np
import torch


def candidates(row, eos):
    ids = np.asarray(row, dtype=np.int64)
    n = len(ids); newest = np.full(n,-1,dtype=np.int64); older = newest.copy()
    if n < 2: return newest, older
    assert n <= 32768 and ids.min() >= 0 and ids.max() < 65536
    end = np.arange(1,n); end = end[(ids[end-1]!=eos) & (ids[end]!=eos)]
    segment = np.cumsum(ids==eos,dtype=np.int64)
    keys = (segment[end]<<32) | (ids[end-1]<<16) | ids[end]
    for k in (2,4,8):
        if len(end)<2: break
        perm = keys.argsort(kind='stable'); pos = end[perm]; sort = keys[perm]
        same = sort[1:]==sort[:-1]; cur = pos[1:][same]
        newest[cur] = ids[pos[:-1][same]+1]; older[cur] = -1
        triple = same[1:] & same[:-1]; older[pos[2:][triple]] = ids[pos[:-2][triple]+1]
        if k==8: break
        ranks = np.zeros(n,dtype=np.int64); ranks[pos] = np.cumsum(np.r_[True,~same],dtype=np.int64)
        end = end[end>=2*k-1]; end = end[ranks[end-k]!=0]; keys = (ranks[end-k]<<16) | ranks[end]
    return newest, older


def mix_(z, ids, eos, chunk=128):
    assert z.dtype==torch.float32 and z.shape[:2]==ids.shape and chunk>0
    for b,row in enumerate(ids.detach().cpu().numpy()):
        a,c = candidates(row,eos); active = a>=0; conflict = active & (c>=0) & (c!=a)
        for shared in (False,True):
            ix = np.flatnonzero(active & (conflict==shared))
            if not ix.size: continue
            # Upload indices once per row/group. Both bonus logits must use the *original* Z.
            ii = torch.as_tensor(ix,device=z.device); aa = torch.as_tensor(a[ix],device=z.device)
            if shared: cc = torch.as_tensor(c[ix],device=z.device)
            odds = math.log(.1/.8) if shared else math.log(.8/.2)
            for lo in range(0,len(ix),chunk):
                sl = slice(lo,lo+chunk); i = ii[sl]; x = aa[sl]
                bonus = z[b].index_select(0,i).logsumexp(-1) + odds
                z[b,i,x] = torch.logaddexp(z[b,i,x],bonus)
                if shared:
                    y = cc[sl]; z[b,i,y] = torch.logaddexp(z[b,i,y],bonus)
    return z
