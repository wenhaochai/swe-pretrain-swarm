"""Compare packed forward and all six MLP gradients exactly on synthetic inputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_train_equiv as T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--compile', action='store_true', help='compile both arms with Inductor')
    p.add_argument('--tokens', type=int, default=35)
    args = p.parse_args()
    if args.tokens < 4:
        p.error('--tokens must be >=4')
    if args.device == 'cpu':
        T.single_cpu()
    import torch
    import inkling_packed_mlp_control as C
    torch.set_num_threads(1)
    torch.manual_seed(54)
    m = T.load_mod('model', Path('/opt/start/arch/inkling_2_mini/model.py'))
    ref = m._MLP_POST
    C.patch(m)
    cand = m._MLP_POST
    if args.compile:
        ref, cand = (torch.compile(f, fullgraph=True) for f in (ref, cand))
    n, dev = args.tokens, args.device
    mask = m.build_doc_meta(torch.tensor([0, 1, n // 2, n], device=dev), n, 8192, .1)[-3:]
    ok = True
    for d, i in [(512, 672), (1024, 3072)]:
        def inp(shape, scale):
            return (torch.randn(shape, device=dev) * scale).requires_grad_()
        params = [inp((n,d), 1), inp((d,), 1), inp((i,d), d**-.5), inp((i,d), d**-.5),
                  inp((d,i), i**-.5), inp((4,1,d), .2)]
        dy = torch.randn(n, d, device=dev)
        def run(f):
            out = f(*params, *mask, 4., 25., 1e-6)
            return (out.detach(), *torch.autograd.grad(out, params, dy))
        a, b = run(ref), run(cand)
        for name, x, y in zip(('out','x','ln','wg','wu','wd','conv'), a, b, strict=True):
            diff = (x - y).abs()
            count = torch.count_nonzero(diff).item()
            print(f'D={d} I={i} {name} mismatches={count} max_abs={diff.max().item():.8g}', flush=True)
            ok &= count == 0
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
