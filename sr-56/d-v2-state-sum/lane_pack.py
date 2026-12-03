"""Research-only first-order VJP of three indexed views, for finite real cotangents."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(A,B,C,Y,N,D:tl.constexpr,SA0,SA1,SB0,SB1,SC0,SC1,MASK:tl.constexpr,MULTI:tl.constexpr,BLOCK:tl.constexpr):
    ix=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);row=ix//D;col=ix%D;valid=row<N
    for k in tl.static_range(3):
        if k==0 and MASK&1:v=tl.load(A+row*SA0+col*SA1,valid,other=0.)
        elif k==1 and MASK&2:v=tl.load(B+row*SB0+col*SB1,valid,other=0.)
        elif k==2 and MASK&4:v=tl.load(C+row*SC0+col*SC1,valid,other=0.)
        else:v=tl.full((BLOCK,),0.,tl.float32)
        if MULTI:
            v=v.to(Y.dtype.element_ty)
            if Y.dtype.element_ty==tl.bfloat16:
                raw=v.to(tl.uint16,bitcast=True);v=tl.where(raw==32768,0,raw).to(tl.uint16).to(tl.bfloat16,bitcast=True)
            else:
                raw=v.to(tl.uint32,bitcast=True);v=tl.where(raw==2147483648,0,raw).to(tl.uint32).to(tl.float32,bitcast=True)
        tl.store(Y+k*N*D+ix,v,valid)


class Lanes(torch.autograd.Function):
    @staticmethod
    def forward(ctx,y):
        ctx.set_materialize_grads(False)
        return y[0],y[1],y[2]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,*gs):
        used=[i for i,g in enumerate(gs) if g is not None]
        if not used:return None
        ref=gs[used[0]];n,d=ref.shape;assert ref.dtype in (torch.bfloat16,torch.float32) and 0<3*n*d<2**31
        args=[g if g is not None else ref for g in gs];assert all(g.shape==ref.shape and g.dtype==ref.dtype and sum((s-1)*t for s,t in zip(g.shape,g.stride()))<2**31 for g in args)
        y=ref.new_empty((3,n,d));_pack[(triton.cdiv(n*d,256),)](*args,y,n,d,*[s for g in args for s in g.stride()],sum(1<<i for i in used),len(used)>1,256,num_warps=4);return y
