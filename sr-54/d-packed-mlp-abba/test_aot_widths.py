"""Check AOTAutograd capture against eager stock; no Inductor or GPU claim."""
import argparse
import json
from pathlib import Path
import sys

JOB = Path(__file__).resolve().parent / 'job'
sys.path.insert(0, str(JOB))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=35)
    args = parser.parse_args()
    if args.tokens < 4:
        parser.error('need at least 4 tokens')
    import torch
    import model as m
    import inkling_packed_mlp_control as packed
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(54)
    ref = m._MLP_POST
    packed.patch(m)
    cand = m._MLP_POST
    def capture(fn):
        return torch.compile(fn, backend='aot_eager', fullgraph=True)
    arms = {'stock_aot': capture(ref), 'packed_eager': cand, 'packed_aot': capture(cand)}
    n = args.tokens
    masks = m.build_doc_meta(torch.tensor([0, 1, n // 2, n]), n, 8192, .1)[-3:]
    ok = True
    for d, i in ((512, 672), (1024, 3072)):
        shapes = ((n, d), (d,), (i, d), (i, d), (d, i), (4, 1, d))
        scales = (1, 1, d**-.5, d**-.5, i**-.5, .2)
        ps = [(torch.randn(s) * a).requires_grad_() for s, a in zip(shapes, scales, strict=True)]
        dy = torch.randn(n, d)
        def run(fn):
            y = fn(*ps, *masks, 4., 25., 1e-6)
            return (y.detach(), *torch.autograd.grad(y, ps, dy))
        ref_out = run(ref)
        for arm, fn in arms.items():
            mismatches = {}
            for name, x, y in zip(('out', 'x', 'ln', 'wg', 'wu', 'wd', 'conv'), ref_out, run(fn), strict=True):
                count = (x != y).count_nonzero().item()
                if count or not torch.isfinite(y).all().item():
                    mismatches[name] = dict(count=count, max_abs=(x - y).abs().max().item())
            print(json.dumps(dict(D=d, I=i, N=n, arm=arm, vs='stock_eager', mismatches=mismatches)), flush=True)
            ok &= not mismatches
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
