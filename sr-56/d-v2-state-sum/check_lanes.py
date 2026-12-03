"""Compare public three-way select backward with a single unbind; trace exactly what reaches NQ."""
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import inkling_attnres_v2 as ar
from check_parity import enable_interpreter_rne


class Count(TorchDispatchMode):
    def __init__(self):super().__init__();self.ops=Counter()
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        self.ops[str(op)]+=1;return op(*args,**(kwargs or {}))


def views(y,unbind):return y.unbind(0) if unbind else (y[0],y[1],y[2])


def assemble():
    y=torch.zeros(3,7,9,requires_grad=True);neg=torch.full_like(y[0],-0.)
    for used in (1,2,3):
        for unbind in (False,True):
            outputs=views(y,unbind)[:used];trace=Count()
            with trace:g,=torch.autograd.grad(outputs,y,[neg]*used)
            signed=g.signbit().sum().item();assert signed==(used*neg.numel() if unbind or used==1 else 0)
            print(json.dumps(dict(scope='assembly',used=used,unbind=unbind,negative_zeros=signed,ops=trace.ops)),flush=True)


def vjp():
    torch.set_num_threads(1);gen=torch.Generator().manual_seed(5690);orig=ar._BlockAttnResNQFn.backward
    def rand(shape,dt):return torch.randn(shape,generator=gen).to(dt).requires_grad_()
    with ExitStack() as st:
        enable_interpreter_rne(st);st.enter_context(patch.object(ar,'_use_triton',return_value=True))
        for nb in (1,3):
            n,d=11,65;bf=torch.bfloat16;fp=torch.float32;p=rand((n,d),bf);bs=[rand((n,d),bf) for _ in range(nb)];q=rand((3,1,d),fp);ws=[rand((d,),fp) for _ in range(3)];inputs=(p,q,*ws,*bs);dy=rand((3,n,d),bf).detach();dy[:,:,::2]=-0.;dy[:,::3,1::2]=0.
            def arm(unbind):
                seen=[]
                def trace(ctx,g):seen.append(g.detach().clone());return orig(ctx,g)
                with patch.object(ar._BlockAttnResNQFn,'backward',staticmethod(trace)):
                    if unbind:out=ar._BlockAttnResNQFn.apply(p,q.squeeze(1),torch.stack(ws),1e-6,bf,*bs).unbind(0)
                    else:out=ar.block_attn_res_rms_norm_3way(bs,p,q,*ws,1e-6,bf)
                    grads=torch.autograd.grad(out,inputs,dy.unbind(0));assert len(seen)==1
                    return (*out,seen[0],*grads)
            counts=[]
            for a,b in zip(arm(False),arm(True),strict=True):
                bits=torch.int16 if a.dtype==bf else torch.int32;assert torch.isfinite(a).all() and torch.equal(a,b);counts.append((a.view(bits)!=b.view(bits)).sum().item())
            assert counts[:3]==[0,0,0] and counts[3]==torch.signbit(dy[dy==0]).sum().item()>0
            print(json.dumps(dict(scope='nq',depth=nb,output_bit_diffs=counts[:3],incoming_bit_diffs=counts[3],returned_grad_bit_diffs=counts[4:])),flush=True)


if __name__=='__main__':assemble();vjp()
