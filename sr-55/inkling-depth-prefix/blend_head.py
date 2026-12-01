"""Fixed mixture of two depth distributions, writing only one full FP32 result."""
import math
import torch


@torch.no_grad()
def blend_head(shallow,deep,weight,deep_fraction,tile=128):
    if not 0<deep_fraction<1 or tile<1 or shallow.shape!=deep.shape:
        raise ValueError('expected matching hidden shapes, positive tile and interior mixture weight')
    w=weight.bfloat16();n=deep.size(0)
    out=deep.new_empty((n,w.size(0)),dtype=torch.float32)
    for i in range(0,n,tile):
        ix=slice(i,i+tile)
        def project(h):
            part=h[ix];m=len(part)
            # A single-row tail can select a different BF16 projection kernel.
            if n>tile and m<tile:part=torch.nn.functional.pad(part,(0,0,0,tile-m))
            return (part@w.T)[:m].float().log_softmax(-1)
        a=project(shallow).add_(math.log1p(-deep_fraction))
        b=project(deep).add_(math.log(deep_fraction))
        torch.logaddexp(a,b,out=out[ix])
        del a,b
    return out
