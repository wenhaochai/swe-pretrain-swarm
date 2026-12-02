"""CPU probe for job 6's missing generated global; no model or data required."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types

import torch


def plus(x): return x + 1

def minus(x): return x - 1

def stage(x): return plus(x).square()

def alternative(x): return minus(x).square()


def main(out):
    src = (Path(__file__).parent/'job/train.py').read_bytes()
    assert hashlib.sha256(src).hexdigest() == '6187eace7666dcd684761f2a819f473b4ad81d50e69459fef635be54ccc2c8ca'
    node, = [n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='_bind_fn']
    scope = {'types':types}; exec(compile(ast.Module([node],[]),'<submitted binder>','exec'),scope)
    x = torch.arange(6,dtype=torch.float32,requires_grad=True); rows = []
    for backend in (None,'eager','aot_eager'):
        for name in ('module_ref','bound_ref','bound_alt','module_alt'):
            torch._dynamo.reset()
            alt = name.endswith('alt'); fn = alternative if alt else stage
            if name.startswith('bound'):
                fn = scope['_bind_fn'](stage,dict(globals(),plus=minus if alt else plus),name)
            expected = (alternative if alt else stage)(x)
            row = dict(backend=backend or 'uncompiled',arm=name)
            try:
                call = torch.compile(fn,backend=backend,fullgraph=True) if backend else fn
                y = call(x); g, = torch.autograd.grad(y.sum(),x)
                assert torch.equal(y,expected) and torch.equal(g,torch.autograd.grad(expected.sum(),x)[0]); row['result']='exact'
            except NameError as e:
                assert name.startswith('bound') and backend and e.name.startswith('__compiled_fn_')
                row.update(result='missing_generated_global',in_module=e.name in globals(),in_callable=e.name in fn.__globals__)
            rows.append(row); print(row,flush=True)
    with out.open('x') as f: json.dump(dict(torch=str(torch.__version__),rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
