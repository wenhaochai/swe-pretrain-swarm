"""Use a private FP32 probability buffer per subtile; preserve the outer reduction."""
import torch


@torch.no_grad()
def subtile_reuse(h,W,tgt,w,inv_n,out):
    terms=torch.empty_like(w)
    for lo in range(0,len(tgt),128):
        sl=slice(lo,lo+128);p=(h[sl] @ W.t()).float();lse=torch.logsumexp(p,-1)
        col=tgt[sl,None];terms[sl]=(lse-p.gather(1,col).squeeze(1))*w[sl]
        p.sub_(lse[:,None]).exp_();p.scatter_(1,col,p.gather(1,col)-1)
        p.mul_((w[sl]*inv_n)[:,None]);out[sl].copy_(p);del p
    return terms.sum()
