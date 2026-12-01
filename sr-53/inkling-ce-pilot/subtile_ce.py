"""Subtile the vocabulary projection without splitting the outer loss reduction."""
import torch


def subtile_ce(h,W,tgt,w,inv_n,out):
    terms=torch.empty_like(w)
    for lo in range(0,len(tgt),128):
        sl=slice(lo,lo+128);logits=(h[sl] @ W.t()).float();lse=torch.logsumexp(logits,-1)
        col=tgt[sl,None];terms[sl]=(lse-logits.gather(1,col).squeeze(1))*w[sl]
        p=torch.exp(logits-lse[:,None]);p.scatter_(1,col,p.gather(1,col)-1)
        out[sl].copy_((p*(w[sl]*inv_n)[:,None]).to(torch.bfloat16));del logits,p
    return terms.sum()
