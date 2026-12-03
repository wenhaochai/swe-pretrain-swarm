"""Compare the real saved tensors and one-query VJPs, before external RMSNorm."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_mix_vjp import ar,stock,torch,enable_interpreter_rne,errors
from one_padded_kernel import _ar1_padded_fwd


class OrderedDot:
    def __getitem__(self,grid):
        return lambda *a,**kw: _ar1_padded_fwd[grid](*a,CHUNK_RSTD=True,ORDERED_DOT=True,**kw)


def probe(depth, scales=(0.,.001,1.), ordered=False, *, n=129,seed=None,pool=None):
    d=1024; gen=torch.Generator().manual_seed(5657+depth if seed is None else seed)
    pool=n if pool is None else pool
    assert 0<n<=pool
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((pool,d))[:n].bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; direction=normal((d,)); dy=normal((pool,d))[:n]
    for scale in scales:
        q=(direction*scale).requires_grad_()
        def evaluate(kind):
            if kind=='stock':
                raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs)
                r,probs=raw.grad_fn.saved_tensors[2:4]; y=raw[0]
            else:
                y=ar._BlockAttnRes1Fn.apply(p,q,None,1e-6,torch.float32,*bs)
                r,probs=y.grad_fn.saved_tensors[3:5]
            dq,dp,*db=torch.autograd.grad(y,(q,p,*bs),dy)
            return dict(rstd=r,prob=probs[:,:depth+1],out=y.detach(),query=dq,partial=dp,
                        **{f'history{i}':g for i,g in enumerate(db)})
        with ExitStack() as stack:
            enable_interpreter_rne(stack)
            ref=evaluate('stock')
            if ordered:
                stack.enter_context(patch.object(ar,'_ar1_fwd_kernel',OrderedDot()))
                result=evaluate('ordered')
                stats={k:errors(ref[k],result[k]) for k in ref}
                metadata={} if seed is None else dict(seed=seed,pool=pool)
                print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,ordered=stats,**metadata)),flush=True)
                continue
            orig=evaluate('original')
            stack.enter_context(patch.object(ar,'_ar1_fwd_kernel',_ar1_padded_fwd))
            padded=evaluate('padded')
        def compare(a,b): return {k:errors(a[k],b[k]) for k in a}
        print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,original=compare(ref,orig),
                              padded=compare(ref,padded))),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--ordered' in sys.argv:
        sys.argv.remove('--ordered'); probe(int(sys.argv[1]),[float(s) for s in sys.argv[2:]],ordered=True)
    elif len(sys.argv)>1: probe(int(sys.argv[1]),[float(s) for s in sys.argv[2:]])
    else:
        for depth in (0,1,2,4): probe(depth)
