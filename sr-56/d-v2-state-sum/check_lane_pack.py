"""Compare the one-kernel lane VJP with select_backward for all nonempty lane subsets."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
native=sys.argv[1]=='native';os.environ['TRITON_INTERPRET']=str(int(not native));sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from lane_pack import Lanes


def main(st):
    if native:
        if not torch.cuda.is_available() or 'H100' not in torch.cuda.get_device_name():raise RuntimeError('requires H100; no native result')
    else:
        sys.path.append(str(Path(sys.argv[1]).resolve()));from check_parity import enable_interpreter_rne
        torch.set_num_threads(1);torch.set_flush_denormal(False);enable_interpreter_rne(st)
    dev='cuda' if native else 'cpu';n,d=11,65
    for dt in (torch.bfloat16,torch.float32):
        x=torch.empty((3,n,d),device=dev,dtype=dt,requires_grad=True);bits=torch.int16 if dt==torch.bfloat16 else torch.int32
        tiny=torch.finfo(dt).tiny*torch.finfo(dt).eps;vals=torch.tensor([-0.,0.,tiny,-tiny,1.,-1.,torch.finfo(dt).max],device=dev,dtype=dt);assert vals[2]!=0
        def make(shape):return vals[(torch.arange(shape[0]*shape[1],device=dev)%len(vals)).reshape(shape)]
        gs=(make((n+2,2*d))[2:,1::2],make((d+1,n))[1:].T,make((1,d)).expand(n,d))
        checked=0
        for mask in range(1,8):
            selected=[i for i in range(3) if mask&(1<<i)]
            def run(out):return torch.autograd.grad([out[i] for i in selected],x,[gs[i] for i in selected])[0]
            a=run((x[0],x[1],x[2]));b=run(Lanes.apply(x));assert torch.equal(a.view(bits),b.view(bits)),(dt,mask);checked+=a.numel()
        print(json.dumps(dict(device=dev,dtype=str(dt),masks=7,strides=[g.stride() for g in gs],exact=checked)),flush=True)


with ExitStack() as st:main(st)
