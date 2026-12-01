"""Eager explicit CE with early release of temporary head matrices before widening."""
import torch


def forward(ctx,h,weight,y,fn,check,release,mark,project_dw=None,*,release_weight=False):
    if release and release_weight:raise ValueError('select only one release point')
    W=weight.to(torch.bfloat16);w=torch.ones_like(y,dtype=torch.float32);inv_n=1/w.sum().clamp(min=1)
    g=h.new_empty((len(y),len(W)));loss=w.new_zeros(())
    for i in range(0,len(y),256):
        sl=slice(i,i+256);args=h[sl],W,y[sl],w[sl],inv_n;l=fn(*args,g[sl]);loss+=l
        if check is not None and (i==0 or i+256>=len(y)):
            buf=torch.empty_like(g[sl]);alt=check(*args,buf)
            if not torch.equal(alt,l) or not torch.equal(buf,g[sl]):raise RuntimeError('CE parity failed')
            del buf
    if mark:mark('tiles')
    gh=g @ W
    if mark:mark('hidden_grad')
    if release_weight:
        del args,W
        if mark:mark('weight_released')
    gw=g.t() @ h if project_dw is None else project_dw(g,h)
    if mark:mark('products')
    if release:del args,g,W
    if mark:mark('before_cast')
    gw=gw.float();ctx.save_for_backward(gh,gw)
    if mark:mark('saved')
    return loss*inv_n


class LifetimeCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,weight,y,fn,check):return forward(ctx,h,weight,y,fn,check,True,None)
    @staticmethod
    def backward(ctx,go):
        gh,gw=ctx.saved_tensors
        return gh*go.to(gh.dtype),gw*go,None,None,None
