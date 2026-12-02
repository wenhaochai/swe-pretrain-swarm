"""Isolate SoftcappedSwiGLU arithmetic on synthetic bf16 preactivations; no training."""
import argparse
import json
from pathlib import Path
import sys

import torch

PARENT = Path(__file__).resolve().parents[1] / 'd-inkling-sublayers'
sys.path.insert(0, str(PARENT))
import inkling_sublayers as legacy


def stock(g, u, da):
    g, u = g.requires_grad_(), u.requires_grad_()
    gf, uf = g.float(), u.float()
    act = ((gf / 4).tanh() * 4 * gf.sigmoid()) * ((uf / 25).tanh() * 25)
    act = act.bfloat16()
    return act.detach(), *torch.autograd.grad(act, (g, u), da)


def previous(g, u, da):
    gu = torch.cat((g[None], u[None]), 1)
    act = legacy._softcap_swiglu_fwd(gu, 4., 25.)
    _, dgu = legacy._softcap_swiglu_bwd_inplace(da[None].clone(), gu, 4., 25., write_act=True)
    return act[0], *dgu[0].chunk(2)


def manual(g, u, da, *, unfactor, divide, aten):
    g, u, da = (t.float() for t in (g, u, da))
    tg, tu = (g / 4).tanh(), ((u / 25) if divide else (u * .04)).tanh()
    gt, ut, s = tg * 4, tu * 25, g.sigmoid()
    gs = gt * s
    if unfactor:
        # Replay multiply, tanh backward, divide and fan-in in stock graph order.
        # tanh_backward on CPU need not equal the separate eager ops 1-y*y.
        if aten == 'reconstruct':
            tb = lambda dy, y: dy * torch.addcmul(torch.ones_like(y), y, y, value=-1)
            sb = lambda dy, y: (dy * (1 - y)) * y
        else:
            tb = torch.ops.aten.tanh_backward.default if aten in ('tanh', 'both') else lambda dy, y: dy * (1 - y * y)
            sb = torch.ops.aten.sigmoid_backward.default if aten in ('sigmoid', 'both') else lambda dy, y: dy * ((1 - y) * y)
        dgs = da * ut
        dg = sb(dgs * gt, s) + tb((dgs * s) * 4, tg) / 4
        du = tb((da * gs) * 25, tu) / 25
    else:
        dg = (da * ut) * (s * ((1 - tg * tg) + gt * (1 - s)))
        du = (da * gs) * (1 - tu * tu)
    return tuple(x.bfloat16() for x in (gs * ut, dg, du))


def cases(seed, n):
    rng = torch.Generator().manual_seed(seed)
    def normal(n):
        return torch.randn(n, generator=rng).bfloat16()
    yield 'unit_normal', normal(n), normal(n), normal(n)
    yield 'cap_tails', (normal(n)*8), (normal(n)*25), normal(n)
    # Enumerate both signs at every bf16 value in the bounded range (not all triples).
    grid = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    grid = grid[grid.isfinite() & (grid.abs() <= 128) & (grid.abs() >= 2**-10)]
    for gain in (1., 16.):
        a = grid.repeat(8)
        yield f'bf16_grid_up_gain_{gain:g}', a, normal(a.numel()) * gain, normal(a.numel())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', type=Path)
    ap.add_argument('--seed', type=int, default=54)
    ap.add_argument('--random-count', type=int, default=65536)
    args = ap.parse_args()
    if args.random_count < 1:
        ap.error('positive --random-count required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = []
    for case, g, u, da in cases(args.seed, args.random_count):
        ref = stock(g.clone(), u.clone(), da)
        for name, fn in [('parent', previous), ('division_only', lambda *xs: manual(*xs, unfactor=False, divide=True, aten=False)),
                         ('ordered', lambda *xs: manual(*xs, unfactor=True, divide=True, aten=False)),
                         *[(f'ordered_{mode}', lambda *xs, mode=mode: manual(*xs, unfactor=True, divide=True, aten=mode))
                           for mode in ('tanh', 'sigmoid', 'reconstruct', 'both')]]:
            actual = fn(g, u, da)
            row = dict(case=case, arm=name, elements=len(g), tensors={})
            for label, a, b in zip(('act','dg','du'), actual, ref, strict=True):
                if not bool((torch.isfinite(a) & torch.isfinite(b)).all()):
                    raise ValueError('nonfinite tensor')
                idx = (a != b).nonzero().flatten()
                delta = (a.float() - b.float()).abs()
                item = dict(unequal=len(idx), max_abs=delta.max().item())
                if len(idx):
                    i = int(idx[0]); item['example'] = [t[i].item() for t in (g,u,da,b,a)]
                row['tensors'][label] = item
            records.append(row)
            print(case, name, {k:v['unequal'] for k,v in row['tensors'].items()}, flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump({'seed': args.seed, 'random_count': args.random_count, 'torch': str(torch.__version__), 'scope': 'CPU synthetic, not GPU parity', 'records': records}, f, indent=1)
    # A mismatch from the explicitly replayed stock primitives invalidates the oracle.
    return int(any(t['unequal'] for r in records if r['arm']=='ordered_both' for t in r['tensors'].values()))


if __name__ == '__main__':
    sys.exit(main())
