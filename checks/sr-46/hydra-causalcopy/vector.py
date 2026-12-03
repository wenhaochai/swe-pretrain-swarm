"""Stateless reference integration: exact integer suffix grouping, sparse logit edits."""
import math
import numpy as np
import torch

def candidates(row, eos):
    ids=np.asarray(row,dtype=np.int64); n=len(ids); out=np.full(n,-1,dtype=np.int64); orders=np.zeros(n,dtype=np.int64)
    # Positions in a key must be non-EOS and from the same segment. Within each
    # exact key, stable temporal order makes the adjacent predecessor the latest.
    seg=np.cumsum(ids==eos,dtype=np.int64)
    for k in (2,4,8):
        end=np.arange(k-1,n); end=end[(seg[end]==seg[end-k+1]) & (ids[end-k+1]!=eos)]
        if len(end)<2: continue
        cols=[ids[end-j] for j in range(k)]+[seg[end]]
        perm=np.lexsort(tuple([end]+cols)); a,b=perm[:-1],perm[1:]; same=np.ones(len(a),dtype=bool)
        for col in cols: same &= col[a]==col[b]
        prev,cur=end[a[same]],end[b[same]]; assert np.all(prev<cur)
        out[cur]=ids[prev+1]; orders[cur]=k
    return out,orders

@torch.no_grad()
def mix_(logits,ids,eos,chunk=128):
    # logits are caller-owned fresh FP32 output. Never mutate input tokens or weights.
    assert logits.dtype==torch.float32 and logits.shape[:2]==ids.shape and chunk>0
    for b,row in enumerate(ids.detach().cpu().numpy()):
        cand,_=candidates(row,eos); ix=np.flatnonzero(cand>=0)
        for i in range(0,len(ix),chunk):
            ii=torch.as_tensor(ix[i:i+chunk],device=logits.device); cc=torch.as_tensor(cand[ix[i:i+chunk]],device=logits.device)
            lse=logits[b].index_select(0,ii).logsumexp(-1); logits[b,ii,cc]=torch.logaddexp(logits[b,ii,cc],lse+math.log(.2/.8))
    return logits
