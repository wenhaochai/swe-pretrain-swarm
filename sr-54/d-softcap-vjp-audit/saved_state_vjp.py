"""Probe just the VJP, supplying stock transcendental states and narrowing in torch.

This is a diagnostic, not a fused training implementation or hardware benchmark.
The wide arm evaluates 1-y*y in float64 before rounding to float32. It does not
change Triton interpreter internals and is not a proposal to use fp64 in training.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import cases, stock


@triton.jit
def vjp(TG, TU, S, D, DG, DU, N, MODE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    tg = tl.load(TG + i, mask=m, other=0.)
    tu = tl.load(TU + i, mask=m, other=0.)
    s = tl.load(S + i, mask=m, other=0.)
    da = tl.load(D + i, mask=m, other=0.)
    gt = tg * 4.
    dgs = da * (tu * 25.)
    dgu = da * (gt * s)
    if MODE == 0:
        cg = 1. - tg * tg
        cu = 1. - tu * tu
    elif MODE == 1:
        cg = tl.fma(-tg, tg, 1.)
        cu = tl.fma(-tu, tu, 1.)
    else:
        wg = tg.to(tl.float64)
        wu = tu.to(tl.float64)
        cg = (1. - wg * wg).to(tl.float32)
        cu = (1. - wu * wu).to(tl.float32)
    dg = ((dgs * gt) * (1. - s)) * s + (((dgs * s) * 4.) * cg) / 4.
    du = ((dgu * 25.) * cu) / 25.
    tl.store(DG + i, dg, mask=m)
    tl.store(DU + i, du, mask=m)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, default=54)
    ap.add_argument('--random-count', type=int, default=65536)
    ap.add_argument('--json', type=Path)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = ap.parse_args()
    if args.random_count <= 0 or (args.device == 'cpu') != (os.getenv('TRITON_INTERPRET') == '1'):
        ap.error('requires positive count; set TRITON_INTERPRET=1 only for CPU')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = []
    for name, g, u, da in cases(args.seed, args.random_count):
        g, u, da = (a.to(args.device) for a in (g, u, da))
        _, rg, ru = stock(g.clone(), u.clone(), da)
        gf, uf = g.float(), u.float()
        states = ((gf / 4).tanh(), (uf / 25).tanh(), gf.sigmoid(), da.float())
        for mode, tag in enumerate(('separate', 'fma', 'wide_diagnostic')):
            dg, du = (torch.full_like(gf, float('nan')) for _ in range(2))
            vjp[(triton.cdiv(len(g), 512),)](*states, dg, du, len(g), mode, 512, enable_fp_fusion=False)
            if not (torch.isfinite(dg) & torch.isfinite(du)).all().item():
                raise ValueError('nonfinite or unwritten output')
            row = dict(case=name, n=len(g), mode=tag, dg_unequal=int((dg.bfloat16()!=rg).sum()),
                       du_unequal=int((du.bfloat16()!=ru).sum()))
            records.append(row)
            print(row, flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump(dict(scope='saved-state VJP, torch bf16 narrowing', device=args.device,
                           seed=args.seed, torch=str(torch.__version__), triton=triton.__version__,
                           records=records), f, indent=1)
    return int(any(row['dg_unequal'] or row['du_unequal'] for row in records if row['mode']=='wide_diagnostic'))


if __name__ == '__main__':
    sys.exit(main())
