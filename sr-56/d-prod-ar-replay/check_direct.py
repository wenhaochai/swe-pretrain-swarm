import os
os.environ['TRITON_INTERPRET']='1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent / 'job'))
import torch
import inkling_attnres_v2 as ar
import inkling_direct3 as d3

torch.set_num_threads(1)
torch.manual_seed(563)
# A CTA covers 32 rows. Exercise multiple groups, including a one-row tail,
# so indexing and reduction of the per-group parameter partials are tested.
for n,d,k in [(13,67,0),(16,128,1),(19,1024,2),(13,1024,4),
              (32,128,1),(33,128,2),(64,1024,2),(65,1024,4)]:
    for mixed in (False,True):
        make=lambda shape,dt: torch.randn(shape).to(dt).requires_grad_()
        dt=torch.bfloat16 if mixed else torch.float32
        p=make((n,d),dt); states=[make((n,d),dt) for _ in range(k)]; q,w=[make((3,d),torch.float32) for _ in range(2)]; x=(p,q,w,*states)
        dys=[torch.randn(n,d) for i in range(3)]
        def f():
            y=ar._BlockAttnResNQFn.apply(p,q,w,1e-6,torch.float32,*states)
            return torch.autograd.grad(y,x,dys)
        ref=f(); restore=d3.install(ar)
        try: got=f()
        finally: restore()
        err=max((a.float()-b.float()).abs().max().item() for a,b in zip(ref,got)); re=max((a.float()-b.float()).norm().item()/max(a.float().norm().item(),1e-8) for a,b in zip(ref,got));print(n,d,k,dt,err,re,flush=True)
        assert re<(5e-4 if mixed else 1e-5)
