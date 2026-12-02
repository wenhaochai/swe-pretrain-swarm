"""Submitted stock sliding pre-stage, small CPU shapes, with and without copied globals."""
import inspect
import json
from pathlib import Path
import sys

import torch

JOB = Path(__file__).resolve().parent/'job'
sys.path.insert(0,str(JOB))
import train
import bench_h100 as bench


def main(out):
    assert 'f = lr_factor(step, args.steps)' in inspect.getsource(train.train_main)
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
        for origin in ('train','bench'):
            for order in ('0110','1001'):
                torch._dynamo.reset()
                groups=train.build_stage_pair(False) if origin=='train' else [bench.build_stages(f,str(i),False) for i,f in enumerate((M.static_sconv,train.inkling_static_sconv.static_sconv))]
                assert len({id(f.__code__) for group in groups for f in group})==6
                fns=[g[0] for g in groups]; refs=[run(f) for f in fns];calls=[torch.compile(f,backend=backend) for f in fns]
                for digit in order:
                    i=int(digit);result=run(calls[i]); assert all(torch.equal(x,y) for x,y in zip(refs[i],result,strict=True))
                rows.append(dict(backend=backend,origin=origin,order=order,exact_calls=len(order)));print(rows[-1],flush=True)
    with out.open('x') as f: json.dump(dict(torch=str(torch.__version__),outputs=5,gradients=10,rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
