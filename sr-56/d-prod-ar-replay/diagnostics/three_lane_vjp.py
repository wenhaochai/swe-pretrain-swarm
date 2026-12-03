"""Activate Q/K/V cotangents separately on fixed stock and ordered three-query graphs."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_ordered_probe import stock,ar,torch,errors,enable_interpreter_rne,build
from one_dot_state_fit import pair,late_query,vjp


def probe(depth,directory):
    n,d=129,1024; g=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=g)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; q=normal((3,1,d)).requires_grad_(); dy=[normal((n,d)) for _ in range(3)]
    three=build(directory); one,_=pair(directory,'unrolled','gather')
    class Grid:
        def __getitem__(self,grid): return lambda *a,**kw: three[grid](*a,CHUNK_RSTD=True,ORDERED_DOT=True,**kw)
    names=['query','partial',*[f'history{i}' for i in range(depth)]]
    def stats(a,b): return {k:errors(x,y) for k,x,y in zip(names,a,b,strict=True)}
    with ExitStack() as stack:
        enable_interpreter_rne(stack); stack.enter_context(patch.object(ar,'_ar_nq_fwd_kernel',Grid()))
        stack.enter_context(patch.object(vjp,'_ar1_padded_fwd',one)); stack.enter_context(patch.object(ar,'_ar1_fwd_kernel',vjp.OrderedDot())); late_query(stack,directory)
        raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); outs=raw.unbind(0); alt=ar._BlockAttnResNQFn.apply(p,q.squeeze(1),None,1e-6,torch.float32,*bs)
        r,pr=raw.grad_fn.saved_tensors[2:4]; rr,pp=alt[0].grad_fn.saved_tensors[3:5]; kp=max(2,1<<depth.bit_length())
        assert torch.equal(r,rr) and all(torch.equal(pp[i],pr[:,i*kp:i*kp+depth+1]) and torch.equal(outs[i],alt[i]) for i in range(3))
        def grad(os,cot): return torch.autograd.grad(os,(q,p,*bs),cot,retain_graph=True)
        joint_s=grad(outs,dy); joint_a=grad(alt,dy); lanes=[]
        for i in range(3):
            cot=[v if j==i else torch.zeros_like(v) for j,v in enumerate(dy)]
            s=grad(outs,cot); a=grad(alt,cot)
            for gs,joint in [(s,joint_s),(a,joint_a)]:
                assert torch.equal(gs[0][i],joint[0][i]) and all(not torch.count_nonzero(gs[0][j]) for j in range(3) if i!=j)
            # Same query on its own, using the repaired one-query path (shared-input gradients are not summed across calls).
            qi=q[i,0]; single=ar._BlockAttnRes1Fn.apply(p,qi,None,1e-6,torch.float32,*bs); assert torch.equal(single,outs[i]); rs,ps=single.grad_fn.saved_tensors[3:5]; assert torch.equal(r,rs) and torch.equal(ps,pp[i])
            single_grad=torch.autograd.grad(single,(qi,p,*bs),dy[i]); ref=(s[0][i,0],*s[1:]); port=(a[0][i,0],*a[1:])
            lanes.append(dict(lane=i,ordered=stats(ref,port),repaired_one=stats(ref,single_grad)))
    return dict(n=n,d=d,depth=depth,scale=1.,joint=stats(joint_s,joint_a),lanes=lanes)


if __name__=='__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp: print(json.dumps(probe(int(sys.argv[1]),Path(tmp))),flush=True)
