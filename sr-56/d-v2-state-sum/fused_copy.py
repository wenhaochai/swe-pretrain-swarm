"""Research-only alternative after the existing NQ backward kernel. Not wired into the train."""
import triton
import triton.language as tl


@triton.jit
def _sum_store(X, Y, length, D:tl.constexpr, TILE:tl.constexpr, STATES:tl.constexpr, BLOCK:tl.constexpr):
    ix=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    mask=ix<length*D
    for s in tl.static_range(STATES):
        p=X+s*3*TILE*D+ix
        a=tl.load(p,mask,other=0.)
        b=tl.load(p+TILE*D,mask,other=0.)
        c=tl.load(p+2*TILE*D,mask,other=0.)
        total=(a+b)+c
        # Stock sum has a positive-zero identity. Preserve negative values that round to -0 in BF16.
        tl.store(Y[s]+ix,tl.where(total==0.,0.,total),mask)


def run(x,ys,length):
    states,nq,tile,d=x.shape
    assert nq==3 and states in (2,4) and x.is_contiguous() and 0<length<=tile
    assert len(ys)==states and all(y.is_contiguous() and y.shape==(length,d) for y in ys)
    assert states*3*tile*d<2**31
    _sum_store[(triton.cdiv(length*d,256),)](x,tuple(ys),length,d,tile,states,256,num_warps=4)
