"""CPU AOTAutograd graph-capture probe; not an Inductor or H100 benchmark."""
import json
from pathlib import Path
import sys

import torch
sys.path.insert(0, str(Path(__file__).resolve().parent / 'job'))
import model as M
import inkling_pack_control as pack


def compare(name, ref, packed, inputs, tails, arg_order):
    def evaluate(fn):
        vals = [t.detach().clone().requires_grad_() for t in inputs]
        outputs = fn(*(vals[i] for i in arg_order), *tails)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        # Nonuniform adjoints exercise all split views. Include an independent
        # path from the input outside the compiled stage, as the block does.
        loss = vals[0].float().square().mean()
        for out in outputs:
            loss = loss + (out.float() * torch.linspace(-1, 1, out.numel()).view(out.shape)).mean()
        loss.backward()
        return tuple(v.detach() for v in outputs), [v.grad for v in vals]
    fns = [torch.compile(fn, backend='aot_eager', fullgraph=True) for fn in (ref, packed)]
    a, b = map(evaluate, fns)
    def errors(left, right):
        return [float((x.float()-y.float()).abs().max()) for x,y in zip(left,right,strict=True)]
    output, grad = errors(a[0],b[0]), errors(a[1],b[1])
    print(json.dumps(dict(stage=name,output_max_abs=output,grad_max_abs=grad)),flush=True)
    if any(output):
        raise AssertionError(f'{name}: forward differs')
    return not any(grad)


def main():
    torch.manual_seed(53); torch.set_num_threads(1)
    slide, mlp = M._SLIDE_PRE, M._MLP_POST
    pack.patch(M)
    n,d,h,kv,hd,dr=47,64,4,2,16,8
    tensor=lambda *shape: torch.randn(shape) * .1
    meta=M.build_doc_meta(torch.tensor([0,1,4,11,25,47],dtype=torch.int32),n,8192,.1)
    x=tensor(n,d).bfloat16()
    w=[tensor(h*hd,d),tensor(h,hd),tensor(kv*hd,d),tensor(4,1,kv*hd),tensor(kv*hd,d),
       tensor(4,1,kv*hd),tensor(h,d),tensor(h*dr,d),tensor(h,dr)]
    args=(*meta[-3:],h,kv,hd,dr,8.,4.,1e-6)
    shared=compare('slide_shared',slide,M._SLIDE_PRE,[x,*w],args,[0,0,0,*range(1,10)])
    fallback=compare('slide_distinct',slide,M._SLIDE_PRE,[x,x+1,x-1,*w],args,range(12))
    m=[tensor(n,d),tensor(d),tensor(128,d),tensor(128,d),tensor(d,128),tensor(4,1,d)]
    dense=compare('mlp',mlp,M._MLP_POST,m,(*meta[-3:],4.,25.,1e-6),range(6))
    print(json.dumps(dict(backend='CPU aot_eager fullgraph',exact_gradient=[shared,fallback,dense])))
    assert shared and fallback and dense, 'nonzero compiled gradient difference'


if __name__=='__main__':
    main()
