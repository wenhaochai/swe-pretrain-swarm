"""Fixed-input/output-cotangent comparison, independent of optimizer, head or attention."""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trunk_parity import load_module, torch


def result(fn, inputs, masks, kv, gy):
    leaves = [t.detach().requires_grad_() for t in inputs]
    y = fn(*leaves, *masks, kv)
    grads = torch.autograd.grad(y, leaves, gy)
    return [y.detach(), *grads]


def compare(a, b):
    diff = (a.double() - b.double()).flatten()
    return (int(torch.count_nonzero(diff)), float(diff.abs().max()),
            float(diff.norm() / a.double().norm().clamp_min(1e-30)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('forum'); ap.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    ap.add_argument('--compile', action='store_true'); ap.add_argument('--n', type=int, default=1024)
    ap.add_argument('--hidden', type=int, default=256); ap.add_argument('--kv', type=int, default=4)
    ap.add_argument('--head-dim', type=int, default=64)
    args = ap.parse_args()
    if args.compile: torch._inductor.config.compile_threads = 1
    print('torch',torch.__version__,'device',torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',
          'compile',args.compile,'N/D/KV/head',args.n,args.hidden,args.kv,args.head_dim)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        old = load_module(args.forum,293,Path(a)); new = load_module(args.forum,350,Path(b))
        funcs = [old.dynamic_sconv, new.dynamic_sconv]
        if args.compile: funcs = [torch.compile(f, fullgraph=True) for f in funcs]
        n,d,k,c = args.n,args.hidden,args.kv,args.kv*args.head_dim
        idx = torch.arange(n,device=args.device)
        # Deliberately include adjacent one-token documents and long interiors.
        doc = ((idx%113==0)|(idx%113==1)|(idx%113==2)).long().cumsum(0)
        masks = [(doc[j:]==doc[:-j]).float().unsqueeze(1) for j in (1,2,3)]
        for seed in (47,71):
            gen = torch.Generator().manual_seed(seed)
            def draw(*shape, dtype=torch.float32, scale=1.):
                return (torch.randn(*shape,generator=gen)*scale).to(device=args.device,dtype=dtype)
            inputs = [draw(n,c,dtype=torch.bfloat16),draw(n,d,dtype=torch.bfloat16),
                      draw(4,1,c,scale=.02),draw(4*k,d,scale=d**-.5)]
            gy = draw(n,c,dtype=torch.bfloat16)
            ref,fast = [result(f,inputs,masks,k,gy) for f in funcs]
            for name,x,y in zip(['output','dx','d_conditioner_input','d_static_taps','d_projection'],ref,fast):
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                cnt,mx,rel = compare(x,y)
                print(f'{seed} {name:20s} different={cnt}/{x.numel()} max={mx:.8g} rel_l2={rel:.8g}',flush=True)

if __name__=='__main__': main()
