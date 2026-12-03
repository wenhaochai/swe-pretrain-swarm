"""Trace projection storage ownership, copies and exact logits across the single-chunk cutoff."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),'/opt/start/data_ref']
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import model as stock
from head_copy import build as direct
from head_return import build


class Copies(TorchDispatchMode):
    def __init__(self,v):super().__init__();self.v=v;self.copies=0
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        if op==torch.ops.aten.copy_.default and args[0].ndim==2 and args[0].shape[1]==self.v:self.copies+=1
        return op(*args,**(kwargs or {}))


def run(tmp):
    torch.manual_seed(5699);torch.set_num_threads(1);v,d=128,32;net=SimpleNamespace(c={'eos_id':127},lm_head=SimpleNamespace(weight=torch.randn(v,d)),head_surface_rows=None);arms=[m._M(net,None,'cpu',8192) for m in (stock,direct(tmp),build(tmp))];linear=torch.nn.functional.linear
    for b,t in ((1,1),(1,4095),(2,2048),(1,4097),(2,2049)):
        n=b*t;ids=(torch.arange(n)%v).reshape(b,t)
        for dt in (torch.float32,torch.bfloat16):
            hidden=torch.randn(n,d).to(dt);net.hidden=lambda *a,**kw:hidden
            for inf in (False,True):
                ys=[];counts=[];aliases=[]
                with (torch.inference_mode() if inf else torch.no_grad()):
                    for k,m in enumerate(arms):
                        projs=[]
                        def observe(*args):out=linear(*args);projs.append(out);return out
                        trace=Copies(v)
                        with trace,patch.object(torch.nn.functional,'linear',observe):y=m.logits(ids)
                        assert [x.size(0) for x in projs]==[min(4096,n-i) for i in range(0,n,4096)]
                        alias=any(x.untyped_storage().data_ptr()==y.untyped_storage().data_ptr() for x in projs);assert alias==(dt==torch.float32 and k==2 and n<=4096)
                        assert trace.copies==(0 if k==2 and n<=4096 else len(projs));counts.append(trace.copies);aliases.append(alias);ys.append(y)
                    assert all(y.is_contiguous() and y.shape==(b,t,v) and y.dtype==torch.float32 and torch.isfinite(y).all() and torch.equal(y.view(torch.int32),ys[0].view(torch.int32)) for y in ys)
                    ys[-1].zero_();fresh=arms[-1].logits(ids);assert torch.equal(fresh.view(torch.int32),ys[0].view(torch.int32)) and fresh.abs().max()>0
                print(json.dumps(dict(b=b,t=t,dtype=str(dt),inference=inf,exact_per_alternative=n*v,copies=counts,projection_aliases=aliases)),flush=True)


with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
