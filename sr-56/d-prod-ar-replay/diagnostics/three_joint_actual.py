"""Actual autograd VJP with both partial reducers on identical lane intermediates; small probes only."""
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_ordered_probe import stock,ar,torch,errors,enable_interpreter_rne,ExitStack,patch,build
from three_joint_kernel import lane_kernel,_reduce_partial


def probe(depth,directory,cap=0):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; q=normal((3,1,d)).requires_grad_(); dy=[normal((n,d)) for _ in range(3)]
    fw=build(directory); lane=lane_kernel(directory); control={}
    class Grid:
        def __getitem__(self,grid): return lambda *a,**kw: fw[grid](*a,CHUNK_RSTD=True,ORDERED_DOT=True,**kw)
    class Joint(ar._BlockAttnResNQFn):
        @staticmethod
        def backward(ctx,*dys):
            if cap:
                from three_joint_stream import backward
                return backward(ctx,dys,lane,cap,control)
            p,q,_,r,pr,_,*blocks=ctx.saved_tensors; assert ctx.nq==3 and not ctx.fuse_ln
            n,d=p.shape; k=len(blocks); bd=ar._pick_block_d(d); tiles=(n+7)//8; scale=d**-.5
            def tmp(*shape): return torch.empty(shape,dtype=torch.float32,device=p.device)
            vs=tmp(k+1,3,n,d); cs=tmp(3,n); dq=tmp(3,tiles,d); inputs=ar._pad_block_ptrs(blocks,p)
            for i in range(3):
                outputs=ar._pad_block_ptrs([v[i] for v in vs[1:]],vs[0,i]); g=dys[i].contiguous()
                lane[(tiles,)](g,p,q[i],p,*inputs,r,pr[i],r,vs[0,i],dq[i],cs[i],*outputs,
                               d,d,d,k+1,d,d,n,d,scale,NB=k,FUSE_LN=False,BLOCK_D=bd,ROWS_PER_CTA=8,
                               STATE_TILES=True,PARTIAL_MODE=2,num_warps=ar._pick_warps(bd))
            dp=torch.empty_like(p); sep=torch.empty_like(p)
            for shared,dest in [(False,sep),(True,dp)]:
                _reduce_partial[(n,)](vs[0],cs,p,r,dest,n,d,k,bd,shared,num_warps=ar._pick_warps(bd))
            control['separate']=sep
            db=[((v[0]+v[1])+v[2]).to(b.dtype) for b,v in zip(blocks,vs[1:],strict=True)]
            return dp,(dq.sum(1)*scale).to(q.dtype),None,None,None,*db
    with ExitStack() as stack:
        enable_interpreter_rne(stack); stack.enter_context(patch.object(ar,'_ar_nq_fwd_kernel',Grid()))
        raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); ref=torch.autograd.grad(raw.unbind(0),(q,p,*bs),dy)
        out=Joint.apply(p,q.squeeze(1),None,1e-6,torch.float32,*bs); assert all(torch.equal(x,y) for x,y in zip(raw.unbind(0),out,strict=True))
        alt=torch.autograd.grad(out,(q,p,*bs),dy)
    extra=dict(cap=cap,lengths=control['lengths'],workspace_bytes=control['workspace_bytes'],chunk_query=errors(ref[0],control['chunk_query'].reshape_as(ref[0]))) if cap else {}
    return dict(**extra,depth=depth,n=n,d=d,scale=1.,shared={k:errors(a,b) for k,a,b in zip(['query','partial',*[f'history{i}' for i in range(depth)]],ref,alt,strict=True)},separate=errors(ref[1],control['separate']))


if __name__=='__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp: print(json.dumps(probe(int(sys.argv[1]),Path(tmp),int(sys.argv[2]) if len(sys.argv)>2 else 0)),flush=True)
