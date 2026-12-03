"""Paired projection and calibration cost. Pass model.py from the archived bincal branch."""
import argparse
import importlib.util
import itertools
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_py')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('binread', args.model_py)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    torch.set_num_threads(1)
    torch.manual_seed(5223)
    n, d, v = 2048, 1024, 32768
    h = torch.randn(n, d).bfloat16()
    w = (torch.randn(v, d) / d**0.5).bfloat16()
    ids, y = torch.randint(v, (n,)), torch.randint(v, (n,))
    table = torch.randint(15, 23, (v,)).float() / 20
    print(f'torch={torch.__version__} threads={torch.get_num_threads()} n={n} d={d} v={v}', flush=True)

    def base():
        return F.linear(h, w)

    def input_id():
        return F.linear((h.float() * table[ids, None]).bfloat16(), w)

    z = base()
    # Match a median-style threshold, outside the timed scoring calls.
    gaps = torch.cat([model.top_two_gap(tile) for tile in z.split(256)])
    threshold = gaps.median().item()
    del z

    def gap():
        return model.apply_frozen_bins_(base(), (threshold, .85, .95))

    fns = {'base': base, 'input_id': input_id, 'gap': gap}
    for fn in fns.values():
        fn()
    orders = list(itertools.permutations(fns))
    runs = []
    for order in orders:
        run = {}
        for key in order:
            start = perf_counter()
            out = fns[key]()
            run[key] = 1000 * (perf_counter()-start)
            del out
        runs.append(run)
        print('order=' + ','.join(order), ' '.join(f'{k}={run[k]:.1f}' for k in order), flush=True)
    for key in fns:
        print(f'{key} median_ms={median(r[key] for r in runs):.2f} '
              f'paired_delta_ms={median(r[key]-r["base"] for r in runs):+.2f}', flush=True)
    pre, raw = input_id(), base()
    errs, changed, max_abs = [], 0, 0.
    for i in range(0, n, 32):
        a = pre[i:i+32].float()
        b = raw[i:i+32].float() * table[ids[i:i+32], None]
        changed += (a.argmax(1) != b.argmax(1)).sum().item()
        max_abs = max(max_abs, (a-b).abs().max().item())
        ys = y[i:i+32]
        errs.append(F.cross_entropy(a, ys, reduction='none') - F.cross_entropy(b, ys, reduction='none'))
    err = torch.cat(errs)
    print(f'gap_threshold={threshold} gap_high_rows={(gaps>threshold).sum().item()} '
          f'max_abs_logit={max_abs:.6f} changed_argmax={changed}/{n} '
          f'signed_ce_nats={err.mean().item():+.8f} abs_ce_nats={err.abs().mean().item():.8f}')


if __name__ == '__main__':
    main()
