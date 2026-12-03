"""Trace real single-member logits with fixed BF16 hidden states and test the reduced scoring trunk."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),'/opt/start/data_ref','/task']
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import model as stock
from nanotb.bpb import token_bits
from head_copy import build


class Trace(TorchDispatchMode):
    def __init__(self,v):super().__init__();self.v=v;self.casts=[];self.copies=[]
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        kw=kwargs or {};x=args[0] if args else None
        if isinstance(x,torch.Tensor) and x.ndim==2 and x.size(1)==self.v:
            if x.dtype==torch.bfloat16 and ((op==torch.ops.aten._to_copy.default and kw.get('dtype')==torch.float32) or (op==torch.ops.aten.to.dtype and args[1]==torch.float32)):self.casts.append(x.size(0))
            if op==torch.ops.aten.copy_.default and x.dtype==torch.float32:self.copies.append((x.storage_offset(),x.size(0),str(args[1].dtype)))
        return op(*args,**kw)


def run(tmp):
    torch.manual_seed(5697);torch.set_num_threads(1);alt=build(tmp);v=128;d=32;c=dict(stock.CONFIG,vocab=v,hidden=d,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=8,seq_len=8192,eos_id=127);net=stock.Inkling2Mini(c);net.init_weights(5697);net.eval();mods=[m._M(net,None,torch.device('cpu'),8192) for m in (stock,alt)]
    for n in (4095,4096,4097):
        ids=(torch.arange(n)%v)[None];h=torch.randn(n,d).bfloat16();lengths=[min(4096,n-i) for i in range(0,n,4096)]
        with patch.object(net,'hidden',return_value=h):
            for inf in (False,True):
                ys=[];counts=[]
                with (torch.inference_mode() if inf else torch.no_grad()):
                    for j,m in enumerate(mods):
                        tr=Trace(v)
                        with tr:y=m.logits(ids)
                        assert tr.casts==([] if j else lengths) and tr.copies==[(i*4096*v,k,'torch.bfloat16' if j else 'torch.float32') for i,k in enumerate(lengths)],(tr.casts,tr.copies);ys.append(y);counts.append(len(tr.casts))
                a,b=ys;assert a.shape==b.shape==(1,n,v) and a.dtype==b.dtype==torch.float32 and torch.isfinite(a).all() and torch.equal(a.view(torch.int32),b.view(torch.int32));print(json.dumps(dict(fixed_hidden=True,n=n,inference=inf,exact=a.numel(),casts=counts)),flush=True)
    ids=list(range(1,22));ids[8]=127
    def bits(m,inf):
        ys=[];orig=m.logits
        def capture(x):y=orig(x);ys.append(y.clone());return y
        with patch.object(m,'logits',capture),(torch.inference_mode() if inf else nullcontext()):bs=token_bits(m,ids,'cpu',max_window=16)
        assert np.isnan(bs[0]) and np.isfinite(bs[1:]).all();return bs[1:],ys
    a,ref=bits(mods[0],False)
    for inf in (False,True):
        b,ys=bits(mods[1],inf);assert np.array_equal(a,b) and all(torch.equal(x.view(torch.int32),y.view(torch.int32)) for x,y in zip(ref,ys,strict=True));print(json.dumps(dict(fixed_hidden=False,inference=inf,window_lengths=[y.size(1) for y in ys],exact=sum(y.numel() for y in ys),token_bits=len(b))),flush=True)


with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
