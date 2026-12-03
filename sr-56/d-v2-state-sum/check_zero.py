"""Exercise the sign of exact FP32 zero, separately from tiny values rounded to BF16 zero."""
from contextlib import ExitStack
from itertools import product
import json
import os
from pathlib import Path
import sys
native=sys.argv[1]=='native'
sys.path.insert(0,str(Path(__file__).resolve().parent));os.environ['TRITON_INTERPRET']=str(int(not native))
import torch
from fused_copy import run

with ExitStack() as st:
    if native:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(9,0) or 'H100' not in torch.cuda.get_device_name():raise RuntimeError('requires native H100; no native evidence')
    else:
        sys.path.append(str(Path(sys.argv[1]).resolve()));from check_parity import enable_interpreter_rne
        enable_interpreter_rne(st);torch.set_num_threads(1);torch.set_flush_denormal(False)
    device='cuda' if native else 'cpu'
    tiny=torch.finfo(torch.float32).tiny/2**23
    patterns=list(product((-0.,0.),repeat=3))+[(-tiny,-0.,-0.),(tiny,0.,0.),(-1.,1.,-0.),(1.,-1.,0.),(2**25,-2**25,1.)]
    for states in (2,4):
        for length in (11,7):
            x=torch.tensor(patterns,dtype=torch.float32,device=device).T.contiguous()[None,:,None,:].expand(states,3,11,len(patterns)).contiguous();batch=x[:,:,:length].sum(1)
            for dt in (torch.float32,torch.bfloat16):
                bits=torch.int32 if dt==torch.float32 else torch.int16
                dst=[torch.empty((length,len(patterns)),dtype=dt,device=device) for _ in range(states)];run(x,dst,length);old_errors=0;errors=0
                for i,y in enumerate(dst):
                    a,b,c=x[i,:,:length];old=((a+b)+c).to(dt);ref=x[i,:,:length].sum(0).to(dt);assert torch.equal(ref.view(bits),batch[i].to(dt).view(bits));assert ref[0,0].view(bits).item()==0 and torch.signbit(ref[0,8]);old_errors+=(old.view(bits)!=ref.view(bits)).sum().item();errors+=(y.view(bits)!=ref.view(bits)).sum().item()
                assert old_errors==states*length
                print(json.dumps(dict(device=device,states=states,length=length,dtype=str(dt),checked=states*length*len(patterns),three_addend_mismatches=old_errors,candidate_mismatches=errors)),flush=True);assert errors==0
