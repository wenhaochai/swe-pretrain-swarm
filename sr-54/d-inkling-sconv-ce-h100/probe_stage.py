"""Submitted stock sliding pre-stage, small CPU shapes, with and without copied globals."""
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
    ref=run(M._sliding_attn_pre); rows=[]
    for backend in ('eager','aot_eager'):
        for kind in ('module','bound'):
            torch._dynamo.reset(); fn = M._sliding_attn_pre if kind=='module' else train.build_stage_pair(False)[0][0]
            row=dict(backend=backend,kind=kind)
            try:
                trace=run(torch.compile(fn,backend=backend)); row['different']=[i for i,(a,b) in enumerate(zip(trace,ref,strict=True)) if not torch.equal(a,b)]
            except NameError as e:
                assert e.name.startswith('__compiled_fn_'); row.update(missing_generated_global=True,in_module=e.name in vars(M),in_callable=e.name in fn.__globals__)
            rows.append(row);print(row,flush=True)
    with out.open('x') as f: json.dump(dict(torch=str(torch.__version__),outputs=5,gradients=10,rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
