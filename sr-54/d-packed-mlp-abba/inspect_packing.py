"""Inspect the split AOT graphs for full MLP training; do not infer CUDA traffic or timing."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'job'))


def main():
    import torch
    from torch._dynamo.backends.debugging import aot_eager, boxed_nop
    import model as m
    import inkling_packed_mlp_control as packed
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(54)
    ref_fn = m._MLP_POST
    packed.patch(m)
    n = 35
    masks = m.build_doc_meta(torch.tensor([0,1,17,n]), n, 8192, .1)[-3:]
    results = []
    for d,i in ((512,672), (1024,3072)):
        shapes = ((n,d),(d,),(i,d),(i,d),(d,i),(4,1,d))
        ps = [(torch.randn(s)*scale).requires_grad_() for s,scale in
              zip(shapes,(1,1,d**-.5,d**-.5,i**-.5,.2), strict=True)]
        dy = torch.randn(n,d)
        def run(fn):
            out = fn(*ps, *masks, 4.,25.,1e-6)
            return (out.detach(), *torch.autograd.grad(out, ps, dy))
        ref = run(ref_fn)
        for arm, fn in (('stock',ref_fn), ('packed',m._MLP_POST)):
            graphs = {}
            def compiler(part, gm, inputs):
                if part in graphs:
                    raise ValueError('unexpected duplicate partition')
                nodes = []
                for node in gm.graph.nodes:
                    op = str(node.target)
                    if node.op != 'call_function' or op not in ('aten.mm.default', 'aten.cat.default', 'aten.clone.default', 'aten._to_copy.default'):
                        continue
                    v = node.meta['val']
                    nodes.append(dict(op=op, shape=list(v.shape), dtype=str(v.dtype), bytes=v.numel()*v.element_size(),
                                      inputs=[list(k.meta['val'].shape) for k in node.all_input_nodes]))
                graphs[part] = nodes
                return boxed_nop(gm, inputs)
            backend = partial(aot_eager,fw_compiler=partial(compiler,'forward'),bw_compiler=partial(compiler,'backward'))
            actual = run(torch.compile(fn, backend=backend, fullgraph=True, dynamic=False))
            unequal = [k for k,x,r in zip(('output','x','ln','wg','wu','wd','conv'), actual, ref, strict=True)
                       if not torch.equal(x,r) or not torch.isfinite(x).all().item()]
            assert not unequal, unequal
            summary = {p:{k:sum(node['op']==k for node in nodes) for k in sorted({node['op'] for node in nodes})}
                       for p,nodes in graphs.items()}
            assert set(graphs) == {'forward','backward'} and all(c.get('aten.mm.default',0)>0 for c in summary.values())
            row = dict(D=d,I=i,N=n,arm=arm,unequal=unequal,counts=summary,nodes=graphs)
            results.append(row)
            print(d,arm,summary,flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump(dict(torch=str(torch.__version__),backend='CPU aot_eager fullgraph static shapes',results=results),f,indent=1)


if __name__ == '__main__':
    main()
