"""AOT partition study on the stock MLP including its RMSNorm, not the held fused port."""
import json
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'d-prod-ar-replay/diagnostics'))
import prenorm_tail as a
sys.path.insert(0,str(base/'d-stock-bwd-tiles/job'))
import model
import torch
from torch._functorch import config
from torch._subclasses.fake_tensor import FakeTensorMode


def inputs(n,d,fake):
    # Every projection weight and the incoming AttnRes result are FP32 in stock.
    shapes = [(n,d),(d,),(3*d,d),(3*d,d),(d,3*d),(4,1,d)]
    leaves = [(torch.empty(s) if fake else torch.randn(s)*.15).requires_grad_() for s in shapes]
    seg = torch.arange(n)//7
    return leaves + [(seg[k:]==seg[:-k]).float()[:,None] for k in (1,2,3)]


def fn(*ts): return model._mlp_and_sconv(*ts,4.,25.,1e-6)


def run(xs, dy):
    stats = {}
    y = a.compiled(fn,stats)(*xs)
    g = torch.autograd.grad(y,xs[:6],dy)
    return (y,*g),stats


def main():
    torch.set_num_threads(1); torch.manual_seed(5657)
    small = inputs(39,32,False); dy = torch.randn(39,32); ref = None
    for budget in (1.,.875,.75,.625):
        with config.patch(activation_memory_budget=budget):
            vals,_ = run(small,dy)
            assert all(v.isfinite().all() for v in vals)
            if ref is None: ref = vals
            delta = [(v-r).abs().max().item() for v,r in zip(vals,ref,strict=True)]
            for n in (32768,65536):
                with FakeTensorMode():
                    _,s = run(inputs(n,1024,True),torch.empty(n,1024))
                print(json.dumps(dict(n=n,budget=budget,noninput_saved_bytes=s['noninput_bytes'],forward=s['forward'],replayed=s['replayed'],derivative=s['derivative'],real_max_abs=delta)),flush=True)


if __name__=='__main__': main()
