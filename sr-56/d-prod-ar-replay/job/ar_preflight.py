"""Real device op check for the production data types and completed-state counts."""
import torch
import torch.nn.functional as F
import torch.distributed as dist


def check(device, width, seed):
    import inkling_direct3
    import inkling_attnres_v2 as fused
    # Reuse the seed so both backwards see identical inputs and cotangents.
    _check(device, width, seed, 'tiled')
    undo = inkling_direct3.install(fused)
    try:
        _check(device, width, seed, 'direct')
    finally:
        undo()


def _check(device, width, seed, kind):
    from inkling_attnres import block_attn_res as stock
    import inkling_attnres_v2 as fused
    gen = torch.Generator(device=device).manual_seed(seed)
    def r(shape, dtype):
        return torch.randn(shape, dtype=torch.float32, generator=gen, device=device).to(dtype).requires_grad_()
    eps = 1e-6
    metrics = torch.zeros(4, device=device)
    for k, nq in ((1,1),(2,3),(4,3),(4,1)):
        n = 19
        b = [r((n,width), torch.bfloat16) for _ in range(k)]
        p = r((n,width), torch.float32 if nq==1 else torch.bfloat16)
        q = r((width,) if nq==1 else (3,1,width),torch.float32)
        w = [r((width,),torch.float32) for _ in range(nq)]
        xs = (p, q, *b, *w)
        y = stock(b,p,q,eps)
        ys = (y,) if nq==1 else y
        ref = tuple(F.rms_norm(z.float(),(width,),a,eps).bfloat16() for z,a in zip(ys,w))
        if nq==1:
            got = (fused.block_attn_res_rms_norm(b,p,q,w[0],eps,torch.bfloat16),)
        else:
            got = fused.block_attn_res_rms_norm_3way(b,p,q,*w,eps,torch.bfloat16)
        dy = tuple(r(z.shape,torch.bfloat16).detach() for z in ref)
        dg = torch.autograd.grad(got,xs,dy); dr = torch.autograd.grad(ref,xs,dy)
        for is_grad, aa, bb in [(False,got,ref),(True,dg,dr)]:
            for a, b0 in zip(aa,bb):
                d = (a.float()-b0.float()).detach()
                rnorm = d.norm() / b0.float().detach().norm().clamp_min(1e-5)
                slot = 2*int(is_grad)
                metrics[slot:slot+2] = torch.maximum(metrics[slot:slot+2],torch.stack((d.abs().max(),rnorm)))
    if dist.is_initialized():
        dist.all_reduce(metrics,op=dist.ReduceOp.MAX)
    ma, re, mg, rg = metrics.tolist()
    if not dist.is_initialized() or dist.get_rank()==0:
        print(f'[ar-op:{kind}] output: maxabs={ma:.8g} maxrelL2={re:.8g}; gradient: maxabs={mg:.8g} maxrelL2={rg:.8g}',flush=True)
    if not torch.isfinite(metrics).all().item() or re>0.004 or rg>0.005:
        raise RuntimeError('AttnRes op failed paired production equivalence check')
