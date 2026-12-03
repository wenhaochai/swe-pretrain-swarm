"""CPU reduction-only screen through full context; input is synthetic FP32 tile totals, not gradients."""
import json

import torch


def stats(ref,x):
    assert torch.isfinite(ref).all() and torch.isfinite(x).all()
    return dict(count=ref.numel(),changed=int((ref!=x).sum()),max_abs=(ref-x).abs().max().item())


def screen(d):
    gen=torch.Generator().manual_seed(43221+d)
    pool=torch.randn((4096,d),generator=gen); scale=d**-.5
    for count in (5,16,17,64,128,256,512,1024,2048,4095,4096):
        tiles=pool[:count]; pad=(-count)%16
        groups=torch.nn.functional.pad(tiles,(0,0,0,pad)).reshape(-1,16,d)
        totals=groups[:,0].clone()
        for i in range(1,16): totals+=groups[:,i]
        # Stock groups of sixteen eight-row tiles, then host tensor sum, then scale.
        stock=totals.sum(0)*scale
        yield dict(d=d,tiles=count,nominal_rows=8*count,per_tile=stats(stock,(tiles*scale).sum(0)),late=stats(stock,tiles.sum(0)*scale))


if __name__=='__main__':
    torch.set_num_threads(1)
    for d in (32,1024):
        for r in screen(d): print(json.dumps(r),flush=True)
