"""Score-only boundary replay: retain segment starts; trace max and host scalar extraction."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),'/opt/start/data_ref','/task']
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import model as stock
from nanotb.bpb import token_bits
from score_cu import build


class Trace(TorchDispatchMode):
    def __init__(self):super().__init__();self.ops=Counter()
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        self.ops[op._schema.name]+=1;return op(*args,**(kwargs or {}))


def run(tmp):
    torch.set_num_threads(1);torch.manual_seed(5700);alt=build(tmp);eos=127;ops=('aten::nonzero','aten::max','aten::_local_scalar_dense','aten::item');count=0;cases=0
    for shape in ((0,3),(2,0),(1,1),(2,7),(3,17),(1,4097),(1,32768)):
        n=shape[0]*shape[1];x=torch.arange(n).reshape(shape);s=torch.empty((*shape,2),dtype=torch.long)[...,1];assert s.shape==shape
        for mask in (x<0,x>=0,x%5==1,(x%7<2)|(x%13==12)):
            s.copy_(torch.where(mask,eos,3));expected=sorted({0,n}|{i for i in range(1,n) if i%shape[1]==0 or s.flatten()[i-1].item()==eos}) if n<100 else None
            # Independent CPU oracle, including forced batch starts and no extra segment after terminal EOS.
            flat=s.reshape(-1).tolist();ref=[i for i in range(n) if i%shape[1]==0 or flat[i-1]==eos]+[n];assert expected is None or ref==expected
            for inf in (False,True):
                traces=[]
                with (torch.inference_mode() if inf else torch.no_grad()):
                    for fn in (stock.doc_boundaries,alt._score_cu):
                        tr=Trace()
                        with tr:out=fn(s,eos)
                        cu=out[0] if isinstance(out,tuple) else out;assert cu.dtype==torch.int32 and cu.tolist()==ref
                        if isinstance(out,tuple):assert out[1]==max((b-a for a,b in zip(ref,ref[1:])),default=0)
                        traces.append([tr.ops[o] for o in ops])
                    assert traces[1]==[int(n>0),0,0,0] and traces[0][0:2]==[int(n>0)]*2 and sum(traces[0][2:])==int(n>0),(traces,n)
                count+=len(ref);cases+=1
    print(json.dumps(dict(boundary_cases=cases,exact_offsets=count,retained_nonzero_per_nonempty=1,removed_max_and_scalar_per_nonempty=1)),flush=True)
    c=dict(stock.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=8,seq_len=64,eos_id=eos);net=stock.Inkling2Mini(c);net.init_weights(5700);net.eval();arms=[m._M(net,None,'cpu',64) for m in (stock,alt)];ids=(torch.arange(34)%100).reshape(2,17);ids[:,[0,7,8,16]]=eos;other=ids.clone();other[:,12:]=eos
    for inf in (False,True):
        with (torch.inference_mode() if inf else torch.no_grad()):
            a,b=[m.logits(ids) for m in arms];assert torch.isfinite(a).all() and torch.equal(a.view(torch.int32),b.view(torch.int32));p=arms[1].logits(other);assert torch.equal(b[:,:12].view(torch.int32),p[:,:12].view(torch.int32)) and torch.equal(arms[1].logits(ids).view(torch.int32),b.view(torch.int32));bits=[token_bits(m,ids.flatten().tolist(),'cpu',max_window=16) for m in arms];assert np.isnan(bits[0][0]) and np.isnan(bits[1][0]) and np.isfinite(bits[0][1:]).all() and np.array_equal(bits[0][1:],bits[1][1:]);print(json.dumps(dict(inference=inf,batch=2,exact_logits=b.numel(),unchanged_prefix_logits=b[:,:12].numel(),exact_token_bits=len(bits[0])-1)),flush=True)


with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
