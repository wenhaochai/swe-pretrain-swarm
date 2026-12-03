"""Compare scorer and grad-enabled dispatch with the mounted three-query entry point."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),'/opt/start/data_ref',str(Path(sys.argv[1]).resolve())]
import torch
import inkling_attnres_v2 as stock
from score_only import build
from check_parity import enable_interpreter_rne


def run(tmp):
    alt=build(tmp);torch.set_num_threads(1);g=torch.Generator().manual_seed(5684)
    def rand(shape,dt):return torch.randn(shape,generator=g).to(dt).requires_grad_()
    with ExitStack() as st:
        enable_interpreter_rne(st)
        for m in (stock,alt):st.enter_context(patch.object(m,'_use_triton',return_value=True));st.enter_context(patch.object(m,'_rows_per_cta',return_value=4))
        hits=[];kernel=alt._score_only_kernel
        class Trace:
            def __getitem__(self,grid):hits.append((grid,torch.is_grad_enabled(),torch.is_inference_mode_enabled()));return kernel[grid]
        st.enter_context(patch.object(alt,'_score_only_kernel',Trace()))
        for nb,d in [(1,1024),(3,1024),(2,65)]:
            n=11;p=rand((n,d),torch.bfloat16);q=rand((3,1,d),torch.float32);bs=[rand((n,d),p.dtype) for _ in range(nb)];ws=[rand((d,),q.dtype) for _ in range(3)];dy=[rand((n,d),p.dtype).detach() for _ in range(3)];hits.clear()
            def check(m):
                def call():return m.block_attn_res_rms_norm_3way(bs,p,q,*ws,1.e-6,p.dtype)
                y=call();grad=torch.autograd.grad(y,(p,q,*ws,*bs),dy)
                with torch.no_grad():nog=call()
                with torch.inference_mode():inf=call()
                assert all(torch.equal(v,w) and torch.equal(v,z) for v,w,z in zip(y,nog,inf,strict=True));return (*inf,*grad)
            a,b=check(stock),check(alt);assert hits==([((3,3),False,False),((3,3),False,True)] if nb in (1,3) else [])
            for x,y in zip(a,b,strict=True):
                dt=torch.int32 if x.dtype==torch.float32 else torch.int16;assert torch.isfinite(x).all() and torch.equal(x.view(dt),y.view(dt))
            print(json.dumps(dict(depth=nb,d=d,n=n,score_only_calls=len(hits),exact=sum(t.numel() for t in a))),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
