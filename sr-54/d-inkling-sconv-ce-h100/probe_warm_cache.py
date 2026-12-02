"""Test warmed Dynamo code-object caches with separate callables and globals."""
import hashlib
import json
from pathlib import Path
import sys
import types

import torch

JOB=Path(__file__).resolve().parent/'job'
sys.path.insert(0,str(JOB))
import train


def plus(x): return x + 1

def minus(x): return x - 1

def first(x): return plus(x).square()

def second(x): return minus(x).square()


def trial(backend,mode,order):
    torch._dynamo.reset()
    gs=[dict(globals(),unused=i,plus=minus if i and mode in ('changed','fresh_code_changed') else plus) for i in range(2)]
    fs=[train._bind_fn(first,g,str(i)) for i,g in enumerate(gs)]
    if mode.startswith('fresh_code'):
        # Each independent copy retains the same operations but owns a code object.
        fs=[types.FunctionType(f.__code__.replace(),f.__globals__,f.__name__) for f in fs]
    if mode=='module': fs=[first,second]
    compiled=[torch.compile(f,backend=backend) for f in fs]
    x=torch.tensor([-2.,1.,3.],requires_grad=True);rows=[]
    for idx in order:
        i=int(idx); f=fs[i]; y=f(x); g,=torch.autograd.grad(y.sum(),x)
        try:
            z=compiled[i](x);h,=torch.autograd.grad(z.sum(),x)
            result=dict(output_equal=torch.equal(y,z),grad_equal=torch.equal(h,g))
        except NameError as e:
            assert e.name.startswith('__compiled_fn_'),str(e)
            result=dict(missing_generated_global=True,in_called_globals=e.name in f.__globals__,in_other_globals=e.name in fs[1-i].__globals__)
        rows.append(result)
    return dict(backend=backend,mode=mode,order=order,rows=rows)


def main(out):
    assert hashlib.sha256((JOB/'train.py').read_bytes()).hexdigest()=='6187eace7666dcd684761f2a819f473b4ad81d50e69459fef635be54ccc2c8ca'
    rows=[]
    for backend in ('eager','aot_eager'):
        for mode in ('unchanged','changed','fresh_code','fresh_code_changed','module'):
            for order in ('0110','1001'):
                r=trial(backend,mode,order);rows.append(r);print(backend,mode,order,r['rows'],flush=True)
    with out.open('x') as f:json.dump(dict(torch=str(torch.__version__),rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
