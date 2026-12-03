"""Compare only the 3-query mix at production width, before the stock RMSNorm."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ['TRITON_INTERPRET']='1'
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'job'),str(root)]
import torch
from check_parity import enable_interpreter_rne
import inkling_attnres as stock
import inkling_attnres_v2 as ar


def errors(xs,ys):
    assert xs.shape==ys.shape and xs.dtype==ys.dtype
    a,b=xs.float(),ys.float(); diff=a-b
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(changed=int((a!=b).sum()),count=a.numel(),max_abs=diff.abs().max().item(),rel_l2=(diff.norm()/a.norm().clamp_min(1e-10)).item())


def probe(depth):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; direction=normal((3,1,d)); dy=[normal((n,d)) for _ in range(3)]
    for scale in (0.,.001,1.):
        q=(direction*scale).requires_grad_()
        def evaluate(fn):
            outs=fn(bs,p,q,1e-6); assert len(outs)==3
            grads=torch.autograd.grad(outs,(q,p,*bs),dy)
            return [*outs,*grads]
        with ExitStack() as stack:
            enable_interpreter_rne(stack); stack.enter_context(patch.object(ar,'_use_triton',lambda *a:True))
            a=evaluate(stock.block_attn_res); b=evaluate(ar.block_attn_res)
        names=['out_q','out_k','out_v','query','partial',*[f'history{i}' for i in range(depth)]]
        stats={name:errors(x.detach(),y.detach()) for name,x,y in zip(names,a,b,strict=True)}
        print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,stats=stats)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for depth in (2,4): probe(depth)
