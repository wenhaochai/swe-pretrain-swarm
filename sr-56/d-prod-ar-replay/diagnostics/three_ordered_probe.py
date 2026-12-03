"""Compare stock three-query, original port and ordered grid, including actual VJPs."""
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_mix_consumer import stock,ar,torch,errors,rms_norm_f32,ExitStack,patch,enable_interpreter_rne
from three_ordered_grid import build


def probe(depth,scale,kernel):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; q=(normal((3,1,d))*scale).requires_grad_(); dy=[normal((n,d)) for _ in range(3)]
    w=torch.ones(d)
    def evaluate(kind):
        if kind=='stock':
            raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); r,pr=raw.grad_fn.saved_tensors[2:4]; kp=max(2,1<<depth.bit_length())
            probs=torch.stack([pr[:,i*kp:i*kp+depth+1] for i in range(3)]); outs=raw.unbind(0)
        else:
            outs=ar._BlockAttnResNQFn.apply(p,q.squeeze(1),None,1e-6,torch.float32,*bs); r,probs=outs[0].grad_fn.saved_tensors[3:5]
            assert len({x.untyped_storage().data_ptr() for x in outs})==3
        dq,dp,*db=torch.autograd.grad(outs,(q,p,*bs),dy)
        return dict(r=r,probs=probs,**{f'out{i}':x.detach() for i,x in enumerate(outs)},
                    **{f'bf16_{i}':rms_norm_f32(x.detach(),w,1e-6).bfloat16() for i,x in enumerate(outs)},
                    query=dq,partial=dp,**{f'history{i}':x for i,x in enumerate(db)})
    class Ordered:
        def __getitem__(self,grid): return lambda *a,**kw: kernel[grid](*a,CHUNK_RSTD=True,ORDERED_DOT=True,**kw)
    with ExitStack() as stack:
        enable_interpreter_rne(stack); a=evaluate('stock'); b=evaluate('control'); stack.enter_context(patch.object(ar,'_ar_nq_fwd_kernel',Ordered())); c=evaluate('ordered')
    return dict(depth=depth,scale=scale,n=n,d=d,**{k:{name:errors(x,y[name]) for name,x in a.items()} for k,y in [('control',b),('ordered',c)]})


if __name__=='__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        kernel=build(Path(tmp))
        for scale in (0.,1.): print(json.dumps(probe(int(sys.argv[1]),scale,kernel)),flush=True)
