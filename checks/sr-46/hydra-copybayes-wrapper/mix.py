"""Prototype global Bayesian copy mass with strictly lagged, segment-local evidence."""
import torch

@torch.no_grad()
def mix_global_(z,ids,eos,lookup,chunk=128):
    assert z.dtype==torch.float32 and z.shape[:2]==ids.shape and chunk>0
    grid=torch.tensor([0.,.05,.2,.5,.8],dtype=torch.float64,device=z.device)
    miss=torch.log1p(-grid); logw=grid.log()
    for b,row in enumerate(ids.detach().cpu().numpy()):
        # Physically separate sums for each EOS segment; no prefix subtraction across EOS.
        starts=[0]+[int(j)+1 for j in (row==eos).nonzero()[0]]
        for lo,hi in zip(starts,starts[1:]+[len(row)]):
            cand=lookup(row[lo:hi],eos); which=(cand>=0).nonzero()[0];n=len(which)
            if n==0:continue
            ii=torch.as_tensor(which+lo,device=z.device);cc=torch.as_tensor(cand[which],device=z.device)
            # Only require base probability of the CANDIDATE: on a correct copy it is the observed token probability.
            cval=z[b,ii,cc];lse=torch.cat([z[b].index_select(0,ix).logsumexp(-1) for ix in ii.split(chunk)])
            # For active predictor m, every earlier active predictor's target is visible. Never score/update the last one here.
            lr=miss.expand(n,5).clone();was_right=ids[b,ii[:-1]+1]==cc[:-1];nll=(lse[:-1].double()-cval[:-1].double())[:,None]
            lr[1:]=torch.where(was_right[:,None],torch.logaddexp(miss,logw+nll),miss);lr[0].zero_()
            weights=(lr.cumsum(0).softmax(-1)*grid).sum(1)
            add=lse+torch.logit(weights).float();z[b,ii,cc]=torch.logaddexp(cval,add)
    return z
