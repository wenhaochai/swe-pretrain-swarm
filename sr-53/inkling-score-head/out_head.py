"""Inference-only compact head with multi-tile GEMMs writing into their final rows."""
import torch


@torch.no_grad()
def out_head(h,weight,chunk=4096):
    W=weight.to(torch.bfloat16)
    if len(h)<=chunk:return h @ W.t()
    out=h.new_empty(len(h),len(W))
    for i in range(0,len(h),chunk):
        sl=slice(i,i+chunk);torch.mm(h[sl],W.t(),out=out[sl])
    return out
