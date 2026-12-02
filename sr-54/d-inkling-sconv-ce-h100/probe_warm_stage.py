"""Counterbalanced warm cache for both actual submitted sliding stage arms."""
import types
import hashlib
import json
from pathlib import Path
import sys

import torch

JOB = Path(__file__).resolve().parent/'job'
sys.path.insert(0,str(JOB))
import train


def main(out):
    assert hashlib.sha256((JOB/'train.py').read_bytes()).hexdigest()=='6187eace7666dcd684761f2a819f473b4ad81d50e69459fef635be54ccc2c8ca'
    torch.manual_seed(54)
    M = train.M
    h,kv,hd,dr,d,n=4,2,16,8,64,17
    def inp(*shape,dtype=torch.float32): return torch.randn(*shape,dtype=dtype,requires_grad=True)
    x=inp(n,d,dtype=torch.bfloat16)
    params=[inp(h*hd,d),inp(h*hd),inp(kv*hd,d),inp(4,1,kv*hd),inp(kv*hd,d),inp(4,1,kv*hd),inp(h,d),inp(h*dr,d),inp(h*dr)]
    masks=M.build_doc_meta(torch.tensor([0,7,n],dtype=torch.int32),n,8,1.)[-3:]
    args=(x,x,x,*params,*masks,h,kv,hd,dr,8.,8.,1e-6)
    def run(f):
        y=f(*args); return (*y,*torch.autograd.grad(sum(t.float().sum() for t in y),[x,*params]))
    rows=[]
    for backend in ('eager','aot_eager'):
        for fresh in (False,True):
            for order in ('0110','1001'):
                torch._dynamo.reset()
                fs=[arm[0] for arm in train.build_stage_pair(False)]
                if fresh: fs=[types.FunctionType(f.__code__.replace(),f.__globals__,f.__name__,f.__defaults__,f.__closure__) for f in fs]
                refs=[run(f) for f in fs]
                calls=[torch.compile(f,backend=backend) for f in fs]
                for digit in order:
                    i=int(digit);row=dict(backend=backend,fresh_code=fresh,order=order,arm=i)
                    try:
                        obs=run(calls[i]); row['mismatches_vs_own_eager']=[j for j,(a,b) in enumerate(zip(obs,refs[i],strict=True)) if not torch.equal(a,b)]
                    except NameError as e:
                        assert e.name.startswith('__compiled_fn_');row.update(missing_global=True,in_called=e.name in fs[i].__globals__,in_other=e.name in fs[1-i].__globals__)
                    rows.append(row);print(row,flush=True)
    with out.open('x') as f: json.dump(dict(torch=str(torch.__version__),outputs=5,gradients=10,rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
