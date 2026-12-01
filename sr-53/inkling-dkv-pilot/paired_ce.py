"""Explicit CE with ordinary autograd head gradients for DDP; switch only the inner chunk."""
import torch
from torch.nn import functional as F
from indexed_ce import ce_chunk


def reference(h,W,tgt,w,inv_n,out):
    logits=(h @ W.t()).float()
    lse=torch.logsumexp(logits,-1)
    tl=logits.gather(1,tgt[:,None]).squeeze(1)
    loss=((lse-tl)*w).sum()
    p=torch.exp(logits-lse[:,None])
    p=p-F.one_hot(tgt,logits.shape[1]).to(p.dtype)
    out.copy_((p*(w*inv_n)[:,None]).to(torch.bfloat16))
    return loss


def kernels(device):
    return tuple(torch.compile(f,fullgraph=True,dynamic=False) if device.type=='cuda' else f for f in (reference,ce_chunk))


class ExplicitCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,weight,y,fn,check):
        W=weight.to(torch.bfloat16); w=torch.ones_like(y,dtype=torch.float32); inv_n=1/w.sum().clamp(min=1)
        g=h.new_empty((len(y),len(W))); loss=w.new_zeros(())
        for i in range(0,len(y),256):
            sl=slice(i,i+256); args=(h[sl],W,y[sl],w[sl],inv_n); l=fn(*args,g[sl]); loss+=l
            if check is not None and (i==0 or i+256>=len(y)):
                buf=torch.empty_like(g[sl]); alt=check(*args,buf)
                if not torch.equal(alt,l) or not torch.equal(buf,g[sl]):
                    raise RuntimeError('CE parity failed on training batch; no timing claim')
        gh=g @ W; gw=(g.t() @ h).float(); ctx.save_for_backward(gh,gw)
        return loss*inv_n

    @staticmethod
    def backward(ctx,go):
        gh,gw=ctx.saved_tensors
        return gh*go.to(gh.dtype),gw*go,None,None,None
