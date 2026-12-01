"""Experimental explicit CE: write a transposed view to make g.T contiguous."""
import torch
from paired_ce import ExplicitCE


def column_grad(h,W,y):return h.new_empty((len(W),len(y))).t()


class ColumnCE(ExplicitCE):
    @staticmethod
    def forward(ctx,h,weight,y,fn,check):
        W=weight.to(torch.bfloat16);w=torch.ones_like(y,dtype=torch.float32);inv_n=1/w.sum().clamp(min=1)
        g=column_grad(h,W,y);loss=w.new_zeros(())
        for i in range(0,len(y),256):
            sl=slice(i,i+256);args=h[sl],W,y[sl],w[sl],inv_n;l=fn(*args,g[sl]);loss+=l
            if check is not None and (i==0 or i+256>=len(y)):
                buf=torch.empty_like(g[sl]);alt=check(*args,buf)
                if not torch.equal(alt,l) or not torch.equal(buf,g[sl]):raise RuntimeError('CE parity failed')
        gh=g @ W;gw=(g.t() @ h).float();ctx.save_for_backward(gh,gw)
        return loss*inv_n
