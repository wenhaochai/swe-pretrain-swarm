"""Compute the explicit BF16 dW product in independent vocabulary slices."""
import torch


@torch.no_grad()
def vocab_dw(g,h,block=8192):
    if block<=0:raise ValueError('block must be positive')
    out=torch.empty(g.shape[1],h.shape[1],dtype=torch.float32,device=h.device)
    for i in range(0,len(out),block):
        sl=slice(i,i+block);out[sl].copy_(g[:,sl].t() @ h)
    return out
