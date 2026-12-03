"""Fit frozen row temperatures from observed token IDs, not predicted IDs."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-confidence-cal'))
from calibrate import S, SCALES, losses
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def rows(net, windows):
    hs, ps, ys = [], [], []
    for start in range(0, len(windows), 8):
        ws = windows[start:start+8]
        ids = torch.from_numpy(np.stack([w[0] for w in ws]))
        tags = torch.from_numpy(np.stack([w[1] for w in ws]))
        keep = (tags == 6) | (tags == 7)
        keep[:, :16] = False
        b, t = keep.nonzero(as_tuple=True)
        hs.append(net.hidden(ids).reshape(*ids.shape, -1)[b, t-1])
        ps.append(ids[b, t-1])
        ys.append(ids[b, t])
    return torch.cat(hs), torch.cat(ps), torch.cat(ys)


@torch.no_grad()
def report(net, data):
    net.eval()
    W = net.base.lm_head.weight.float()
    h, p, y = rows(net, data['cal'])
    l = losses(F.linear(h, W).double(), y)
    base = l.sum(1).argmin().item()
    curves = (64*l.mean(1, keepdim=True)).expand(-1, len(W)).clone()
    curves.index_add_(1, p, l)
    chosen = curves.argmin(0)
    support = p.bincount(minlength=len(W))
    chosen[support == 0] = base
    h, p, y = rows(net, data['test'])
    z = F.linear(h, W)
    l = losses(z.double(), y)
    scales = torch.as_tensor(SCALES)[chosen[p]]
    test = l.gather(0, chosen[p][None]).sum().item()
    diff = (F.linear(h*scales.float()[:, None], W) - z*scales.float()[:, None]).abs().max().item()
    assert diff < 1e-4
    denom = int(data['pb_lens'][y.numpy()].sum()) * math.log(2)
    ref = l[base].sum().item()/denom
    print(f'n={len(y)} bytes={int(data["pb_lens"][y.numpy()].sum())} global_scale={SCALES[base]:.2f} '
          f'cal_seen_test={int((support[p]>0).sum())} changed_rows={int((chosen[p]!=base).sum())} '
          f'global_bpb={ref:.7f} id_bpb={test/denom:.7f} delta={test/denom-ref:+.7f} prehead_maxdiff={diff:.8g}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--initial-panel', action='store_true')
    args = ap.parse_args()
    data = S.build_windows(replication_panel=not args.initial_panel, independent_panel=args.initial_panel)
    print(f'seed={args.seed} initial_panel={args.initial_panel}', flush=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108), args.seed, data, after_train=report)
