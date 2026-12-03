"""Trace per-tile full-row dispatch and compare VJPs against the staged backward."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
import inkling_attnres_v2 as staged
from full_rows import build
from check_parity import enable_interpreter_rne


def run(tmp):
    alt=build(tmp);torch.set_num_threads(1);g=torch.Generator().manual_seed(5693);bf=torch.bfloat16;fp=torch.float32
    def rand(shape,dt):return torch.randn(shape,generator=g).to(dt).requires_grad_()
    for nb,n,rows,fused in [(1,20,4,True),(3,19,4,True),(1,19,4,False),(3,20,4,False),(2,20,4,True),(1,11,1,True)]:
        d=65;p=rand((n,d),bf);bs=[rand((n,d),bf) for _ in range(nb)];q=rand((3,d),fp);w=rand((3,d),fp) if fused else None;od=bf if fused else fp;dy=rand((n,3,d),od).transpose(0,1).detach();inputs=(p,q,w,*bs) if fused else (p,q,*bs);calls=[];k=alt._ar_nq_bwd_kernel
        class Trace:
            def __getitem__(self,grid):
                def call(*a,**kw):calls.append((list(grid),kw['FULL_ROWS']));return k[grid](*a,**kw)
                return call
        with ExitStack() as st:
            enable_interpreter_rne(st);st.enter_context(patch.object(alt,'_ar_nq_bwd_kernel',Trace()));vals=[]
            for m in (staged,alt):
                st.enter_context(patch.object(m,'_rows_per_cta',return_value=rows));st.enter_context(patch.object(m,'_NQ_SCRATCH_BYTES',(nb+1)*3*8*d*4));y=m._BlockAttnResNQFn.apply(p,q,w,1e-6,od,*bs);vals.append((y.detach(),*torch.autograd.grad(y,inputs,dy)))
            for a,b in zip(*vals,strict=True):
                bits=torch.int32 if a.dtype==fp else torch.int16;assert torch.isfinite(a).all() and torch.equal(a.view(bits),b.view(bits))
            lengths=[min(8,n-start) for start in range(0,n,8)];assert calls==[([(length+rows-1)//rows,3],rows==4 and nb in (1,3) and length%4==0) for length in lengths];print(json.dumps(dict(depth=nb,n=n,rows=rows,fused=fused,calls=calls,exact=sum(a.numel() for a in vals[0]))),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
