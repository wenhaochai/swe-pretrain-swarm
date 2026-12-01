"""Direct BF16-storage parity, using the CPU interpreter or a real sm90 device."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sink_prelude import prelude


def ref(g,o,s,l):
    delta=(g.float()*o.float()).sum(-1).contiguous()
    return delta,-torch.exp(s-l)*delta


if __name__=='__main__':
    interp=os.environ.get('TRITON_INTERPRET')=='1'
    if not interp: assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(9,0)
    dev='cpu' if interp else 'cuda'; n,h=(37,3) if interp else (65536,12); res={}
    g=torch.Generator(device=dev).manual_seed(56)
    for d in (16,47,64,128):
        def rand(*shape):return torch.randn(*shape,device=dev,generator=g)
        a,b=rand(n,h,d).bfloat16(),rand(n,h,d).bfloat16();s=rand(n,h);l=s+rand(n,h).abs()
        x,y=ref(a,b,s,l),prelude(a,b,s,l)
        errors=[(i-j).abs().max().item()/max(i.abs().max().item(),1e-12) for i,j in zip(x,y)]
        res[d]=dict(errors=errors,passes=all(e<3e-6 for e in errors)); del x,y
        if not interp and res[d]['passes']:
            rows=[]
            for i in range(14):
                pair=[None,None]
                for k in ((0,1) if i%2==0 else (1,0)):
                    torch.cuda.synchronize(); t=perf_counter();z=(ref,prelude)[k](a,b,s,l);torch.cuda.synchronize()
                    pair[k]=1000*(perf_counter()-t);del z
                if i>=2:rows.append(pair)
            res[d].update(ms=rows,paired_ratio=median(a/b for a,b in rows))
    print(json.dumps(res,indent=2));sys.exit(0 if all(v['passes'] for v in res.values()) else 1)
