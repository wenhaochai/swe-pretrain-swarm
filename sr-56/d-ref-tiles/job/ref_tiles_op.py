"""All-rank stock versus short backward-partial comparison; no training data used."""
import torch
import torch.distributed as dist
import inkling_attnres as ar


def check(device, width, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    def rand(shape, dtype):
        return torch.randn(shape, device=device, generator=gen).to(dtype).requires_grad_()
    errs = torch.zeros(3, device=device)
    original = ar.BWD_TILES
    try:
        for depth, nq in [(1,1),(2,3),(4,3),(4,1)]:
            n = 137  # crosses 128-row and 32-row boundaries with a partial last group
            p = rand((n,width),torch.float32 if nq==1 else torch.bfloat16)
            q = rand((width,) if nq==1 else (3,1,width),torch.float32)
            bs = [rand((n,width),torch.bfloat16) for _ in range(depth)]
            dy = tuple(rand((n,width),torch.float32).detach() for _ in range(nq))
            def evaluate(tiles):
                ar.BWD_TILES = tiles
                y = ar.block_attn_res(bs,p,q,1e-6); ys = (y,) if nq==1 else y
                return ys,torch.autograd.grad(ys,(q,p,*bs),dy)
            ya,ga = evaluate(16); yb,gb = evaluate(4)
            with torch.inference_mode():
                yi = ar.block_attn_res(bs,p,q,1e-6)
                for a,b in zip(ya,(yi,) if nq==1 else yi,strict=True):
                    errs[0] = torch.maximum(errs[0],(a.detach()-b).abs().max())
            for a,b in zip(ya,yb):
                errs[0] = torch.maximum(errs[0], (a.detach()-b.detach()).abs().max())
            for a,b in zip(ga[1:],gb[1:]):
                errs[1] = torch.maximum(errs[1], (a.float()-b.float()).abs().max())
            errs[2] = torch.maximum(errs[2], (ga[0]-gb[0]).norm()/ga[0].norm().clamp_min(1e-8))
    finally:
        ar.BWD_TILES = original
    if dist.is_initialized():
        dist.all_reduce(errs,op=dist.ReduceOp.MAX)
    fwd,state,query = errs.tolist()
    if not dist.is_initialized() or dist.get_rank()==0:
        print(f'[tiles-op] output_abs={fwd} state_grad_abs={state} query_grad_relL2={query}',flush=True)
    if not torch.isfinite(errs).all().item() or fwd!=0. or state!=0. or query>1e-5:
        raise RuntimeError('backward scheduling failed device equivalence')
    return dict(output_abs=fwd,state_grad_abs=state,query_rel_l2=query)

