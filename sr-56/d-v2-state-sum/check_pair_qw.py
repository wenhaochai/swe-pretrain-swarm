"""Check paired query/weight partial reduction, disjoint gradient views, and unfused fallback."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
from pair_qw import build
import inkling_attnres_v2 as staged
from check_parity import enable_interpreter_rne


def run(tmp):
    alt=build(tmp);g=torch.Generator().manual_seed(5688);torch.set_num_threads(1)
    def rand(shape,dt):return torch.randn(shape,generator=g).to(dt).requires_grad_()
    for nb,fused in ((1,True),(3,True),(3,False),(2,True)):
        n,d=19,1024;bf=torch.bfloat16;fp=torch.float32;p=rand((n,d),bf);bs=[rand((n,d),bf) for _ in range(nb)];q=rand((3,d),fp);w=rand((3,d),fp) if fused else None;od=bf if fused else fp;dy=rand((n,3,d),od).transpose(0,1).detach();inputs=(p,q,w,*bs) if fused else (p,q,*bs)
        with ExitStack() as st:
            enable_interpreter_rne(st);results=[]
            for m in (staged,alt):
                st.enter_context(patch.object(m,'_NQ_SCRATCH_BYTES',(nb+1)*3*8*d*4));st.enter_context(patch.object(m,'_rows_per_cta',return_value=4));y=m._BlockAttnResNQFn.apply(p,q,w,1e-6,od,*bs);results.append((y.detach(),*torch.autograd.grad(y,inputs,dy)))
            for x,z in zip(*results,strict=True):
                dt=torch.int32 if x.dtype==fp else torch.int16;assert torch.isfinite(x).all() and torch.equal(x.view(dt),z.view(dt))
            if fused:
                dq,dw=results[1][2:4];shared=dq.untyped_storage().data_ptr()==dw.untyped_storage().data_ptr();assert shared==(nb in (1,3));assert not shared or (dq.is_contiguous() and dw.is_contiguous() and dq.storage_offset()+dq.numel()==dw.storage_offset());saved=dw.clone();dq.zero_();assert torch.equal(dw,saved)
            print(json.dumps(dict(depth=nb,fused=fused,exact=sum(v.numel() for v in results[0]),paired=fused and nb in (1,3))),flush=True)
    x=torch.randn(2,3,8192,1024,generator=g);out=x.sum(2);assert all(torch.equal(a.sum(1).view(torch.int32),b.view(torch.int32)) for a,b in zip(x,out,strict=True));print(json.dumps(dict(full_shape=list(x.shape),exact=out.numel(),partial_bytes=x.numel()*4)),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
