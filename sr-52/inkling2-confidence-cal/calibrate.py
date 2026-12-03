"""Compare frozen temperature and a shrunk two-bin calibration on reserved train repos."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, targets
import numpy as np
import torch
from torch.nn import functional as F


SCALES = np.arange(10, 41) / 20


def gaps(x):
    top = x.topk(2, dim=-1).values
    return top[:, 0] - top[:, 1]


def losses(x, y):
    return torch.stack([F.cross_entropy(x*s, y, reduction='none') for s in SCALES])


def report(net, data):
    net.eval()
    x, y, _ = targets(net, data['cal'], data['pb_lens'])
    l = losses(x, y)
    baseline = l.sum(1).argmin().item()
    threshold = gaps(x).median().item()
    above = gaps(x) > threshold
    choices = []
    for mask in (~above, above):
        # Empirical Bayes shrinkage: all-bin NLL curve normalized to 256 targets.
        choices.append((l[:, mask].sum(1) + 256*l.mean(1)).argmin().item())
    x, y, nbytes = targets(net, data['test'], data['pb_lens'])
    above = gaps(x) > threshold
    l = losses(x, y)
    chosen = torch.where(above, choices[1], choices[0]).long()
    denom = nbytes * np.log(2)
    a = l[baseline].sum().item()/denom
    b = l.gather(0, chosen[None])[0].sum().item()/denom
    print(f'cal_baseline={SCALES[baseline]:.2f} gap={threshold:.5f} '
          f'low_high={SCALES[choices].tolist()} test_n={len(y)} test_bytes={nbytes} '
          f'global={a:.7f} two_bin={b:.7f} delta={b-a:+.7f}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--replication-panel', action='store_true')
    args = ap.parse_args()
    data = S.build_windows(independent_panel=not args.replication_panel, replication_panel=args.replication_panel)
    if args.replication_panel:
        for name in ('cal', 'test'):
            print(f"{name}: repos={len(data[name + '_repos'])} windows={len(data[name])}", flush=True)
    arm = S.ARMS_12L[0]._replace(steps=108)
    print(f'seed={args.seed}', flush=True)
    S.run_arm(arm, args.seed, data, after_train=report)
