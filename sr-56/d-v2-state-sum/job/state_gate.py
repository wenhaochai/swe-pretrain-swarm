"""Compare the actual v2 three-query backward with the stock per-state sums on shared inputs."""
import torch
import torch.distributed as dist
import inkling_attnres_v2 as ar


def check(device, width=1024):
    original=ar.BATCH_STATE_SUM;cap=ar._NQ_SCRATCH_BYTES
    gen=torch.Generator(device=device).manual_seed(5678)
    def rand(shape,dt):return torch.randn(shape,device=device,generator=gen).to(dt).requires_grad_()
    passed=torch.ones((),device=device,dtype=torch.int32);count=0
    try:
        for nb in (1,3):
            n=19;ar._NQ_SCRATCH_BYTES=(nb+1)*3*width*4*8 # two full tiles and a tail
            p=rand((n,width),torch.bfloat16);q=rand((3,width),torch.float32);w=rand((3,width),torch.float32);bs=[rand((n,width),torch.bfloat16) for _ in range(nb)];args=(p,q,w,1e-6,torch.bfloat16,*bs);dy=rand((3,n,width),torch.bfloat16).detach()
            def evaluate(flag):
                ar.BATCH_STATE_SUM=flag;y=ar._BlockAttnResNQFn.apply(*args)
                return (y.detach(),*torch.autograd.grad(y,(p,q,w,*bs),dy))
            a=evaluate(False);b=evaluate(True)
            with torch.inference_mode(): yi=ar._BlockAttnResNQFn.apply(*args)
            for x,z in zip((*a,a[0]),(*b,yi),strict=True):
                ok=torch.isfinite(x).all() & (x==z).all()
                passed.copy_(torch.minimum(passed,ok.int()));count+=x.numel()
    finally:ar.BATCH_STATE_SUM=original;ar._NQ_SCRATCH_BYTES=cap
    # The CUDA sum scheduler sees different strides on the final scratch tile.
    # Check the production reduction geometry too, without running the full trunk.
    sum_count=0
    for nb in (1,3):
        tile=ar._nq_tile_rows(32768,width,nb,3,4)
        scratch=torch.randn((nb+1,3,tile,width),device=device,generator=gen)
        for length in sorted({tile,32768%tile}-{0}):
            reduced=scratch[:,:,:length].sum(1)
            for x,z in zip(scratch.unbind(),reduced.unbind(),strict=True):
                ref=x[:,:length].sum(0)
                passed.copy_(torch.minimum(passed,(torch.isfinite(ref).all() & (ref==z).all()).int()));sum_count+=z.numel()
            del reduced,ref,z,x
        del scratch
    if dist.is_initialized():dist.all_reduce(passed,op=dist.ReduceOp.MIN)
    if not passed.item():raise RuntimeError('v2 batched state reduction failed equality')
    return dict(equal=True,checked_per_rank=count,sum_elements_per_rank=sum_count)
