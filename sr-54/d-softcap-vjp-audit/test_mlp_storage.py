"""Does activation-only recomputation change storage saved by the full MLP graph?"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'd-inkling-sublayers')]
import test_train_equiv as test


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tokens', type=int, default=35)
    ap.add_argument('--model', type=Path, default=Path('/opt/start/arch/inkling_2_mini/model.py'))
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()
    if args.tokens < 4:
        ap.error('need at least four tokens')
    test.single_cpu()
    import torch
    import recompute_act
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(54)
    m = test.load_mod('model', args.model)
    stock = m._MLP_POST
    recompute_act.patch(m, ordered=True)
    ordered = m._MLP_POST
    def capture(fn):
        return torch.compile(fn, backend='aot_eager', fullgraph=True)
    arms = [('stock_eager', stock), ('ordered_eager', ordered),
            ('stock_aot', capture(stock)), ('ordered_aot', capture(ordered))]
    n = args.tokens
    masks = m.build_doc_meta(torch.tensor([0, 1, n//2, n]), n, 8192, .1)[-3:]
    rows = []
    for d, i in ((512,672), (1024,3072)):
        ps = [(torch.randn(shape) * scale).requires_grad_() for shape,scale in
              [((n,d),1), ((d,),1), ((i,d),d**-.5), ((i,d),d**-.5), ((d,i),i**-.5), ((4,1,d),.2)]]
        dy = torch.randn(n,d)
        inputs = {t.untyped_storage().data_ptr() for t in (*ps, *masks)}
        ref = None
        for name, fn in arms:
            seen = {}
            def pack(t):
                st = t.untyped_storage()
                seen[st.data_ptr()] = st.nbytes()
                return t.detach()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t:t):
                y = fn(*ps, *masks, 4., 25., 1e-6)
            out = (y.detach(), *torch.autograd.grad(y, ps, dy))
            if ref is None:
                ref = out
            bad = [k for k,x,r in zip(('out','x','ln','wg','wu','wd','conv'),out,ref,strict=True)
                   if not torch.equal(x,r) or not torch.isfinite(x).all().item()]
            if not seen:
                raise RuntimeError('no saved tensors observed')
            excluded = inputs | {y.untyped_storage().data_ptr()}
            row = dict(N=n,D=d,I=i,arm=name,unique_storages=len(seen),saved_bytes=sum(seen.values()),
                       extra_saved_bytes=sum(v for k,v in seen.items() if k not in excluded), mismatch=bad)
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump(dict(torch=str(torch.__version__), device='cpu',rows=rows), f, indent=1)
    return int(any(r['mismatch'] for r in rows))


if __name__ == '__main__':
    sys.exit(main())
