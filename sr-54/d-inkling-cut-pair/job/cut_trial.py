"""One-pass Inkling MLP compiler ablation: paired device checks and summaries."""
from statistics import mean, median

import torch
import torch.distributed as dist


def check_vjp(arms, device, distributed):
    # Same weights, segmented input and upstream tangent. Don't consume training RNG.
    g = torch.Generator(device=device).manual_seed(54)
    n, d, i = 97, 128, 384
    def rand(shape):
        return torch.randn(shape, device=device, generator=g)
    x = [rand((n,d)).requires_grad_(), torch.nn.Parameter(1 + .1*rand((d,)))]
    x.extend(torch.nn.Parameter(rand(shape) / shape[-1]**.5) for shape in ((i,d),(i,d),(d,i)))
    x.append(torch.nn.Parameter(.2*rand((4,1,d))))
    seg = torch.arange(n, device=device)//13
    args = x + [(seg[k:]==seg[:-k]).float()[:,None] for k in (1,2,3)] + [4.,25.,1e-6]
    v = rand((n,d))
    def evaluate(fn):
        y = fn(*args)
        return (y.detach(), *torch.autograd.grad(y,x,v))
    a,b = [evaluate(arms[k]) for k in 'AB']
    err = torch.stack([(u-w).norm()/u.norm().clamp_min(1e-12) for u,w in zip(a,b)])
    err = torch.nan_to_num(err, nan=float('inf'), posinf=float('inf'))
    if distributed:
        dist.all_reduce(err,op=dist.ReduceOp.MAX)
    values=err.tolist()
    if max(values) > .003:
        raise RuntimeError(f'cut output/VJP relative L2 exceeds 0.003: {values}')
    return values


def summarize(rows):
    result = {}
    for stage in sorted({r[0] for r in rows}):
        obs = {idx:(arm,prefix,ms,gib) for s,idx,arm,prefix,ms,gib in rows if s==stage}
        cycles = []
        for start in range(9,max(obs)-6,8):
            if start <= 20 < start+8 or not all(i in obs for i in range(start,start+8)):
                continue
            chunk=[obs[i] for i in range(start,start+8)]
            assert ''.join(r[0] for r in chunk)=='ABBABAAB'
            assert len({r[1] for r in chunk})==1
            cycles.append(chunk)
        item = {'cycles':len(cycles),'steps':len(obs)}
        if cycles:
            arm_ms=lambda c,a: mean(r[2] for r in c if r[0]==a)
            ratio=lambda c: arm_ms(c,'A')/arm_ms(c,'B')
            item.update(prefix=cycles[0][0][1],median_ms={a:median(arm_ms(c,a) for c in cycles) for a in 'AB'},
                        peak_gib={a:max(r[3] for c in cycles for r in c if r[0]==a) for a in 'AB'},
                        median_speedup=median(ratio(c) for c in cycles),
                        order_speedup=[median(ratio(c[h:h+4]) for c in cycles) for h in (0,4)])
        result[stage]=item
    return result
