"""Independent CPU partition study of stock attention output gate/projection + short conv.
No change to the MLP trainer. Run with python3 -IB attn_post.py.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import a, model, torch, config, FakeTensorMode


def inputs(n, d, h, fake):
    shapes = ((n,h,d//h), (n,d), (d,d), (d,d), (4,1,d))
    xs = []
    for j, s in enumerate(shapes):
        t = torch.empty(s) if fake else torch.randn(s) * (d**-.5 if j in (2,3) else 1.)
        xs.append((t.bfloat16() if j < 2 else t).requires_grad_())
    seg = torch.arange(n)//7
    return xs + [(seg[k:]==seg[:-k]).float()[:,None] for k in (1,2,3)]


def run(xs, dy):
    stats = {}
    y = a.compiled(model._attn_out_and_sconv, stats)(*xs)
    return (y,*torch.autograd.grad(y, xs[:5], dy)), stats


if __name__ == '__main__':
    torch.manual_seed(5657); torch.set_num_threads(1)
    xs = inputs(39,32,4,False); dy = torch.randn(39,32); ref = None
    for budget in (1.,.875,.75,.625,.5):
        with config.patch(activation_memory_budget=budget):
            vals,_ = run(xs,dy)
            if ref is None: ref = vals
            assert all(torch.isfinite(v).all() for v in vals)
            errors = [(v.float()-r.float()).abs().max().item() for v,r in zip(vals,ref,strict=True)]
            for n in (32768,65536):
                with FakeTensorMode():
                    _,s = run(inputs(n,1024,16,True),torch.empty(n,1024))
                print(json.dumps(dict(n=n,budget=budget,noninput_saved_bytes=s['noninput_bytes'],
                      forward=s['forward'],replayed=s['replayed'],derivative=s['derivative'],real_max_abs=errors)),flush=True)
