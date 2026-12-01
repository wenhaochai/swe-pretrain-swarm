"""Explicit pilot CE retaining the head-gradient product at its native BF16 dtype."""
import torch


class DeferredDW(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,weight,y,fn,check):
        assert h.dtype==torch.bfloat16 and weight.dtype==torch.float32
        W=weight.to(torch.bfloat16);w=torch.ones_like(y,dtype=torch.float32);inv_n=1/w.sum().clamp(min=1)
        g=h.new_empty((len(y),len(W)));loss=w.new_zeros(())
        for i in range(0,len(y),256):
            sl=slice(i,i+256);args=h[sl],W,y[sl],w[sl],inv_n;l=fn(*args,g[sl]);loss+=l
            if check is not None and (i==0 or i+256>=len(y)):
                buf=torch.empty_like(g[sl]);alt=check(*args,buf)
                if not torch.equal(l,alt) or not torch.equal(g[sl],buf):raise RuntimeError('CE parity failed')
        ctx.save_for_backward(g @ W,g.t() @ h)
        return loss*inv_n

    @staticmethod
    def backward(ctx,go):
        gh,gw=ctx.saved_tensors
        return gh*go.to(gh.dtype),gw.float().mul_(go),None,None,None
