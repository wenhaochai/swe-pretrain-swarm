"""Fit a frozen scalar from train-only calibration repositories, evaluate on distinct repos."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-nextt-1pass-60m'))
import screen as S
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def targets(net, windows, pb):
    ls, ys = [], []
    for start in range(0, len(windows), 8):
        chunk = windows[start:start+8]
        ids = torch.from_numpy(np.stack([w[0] for w in chunk]))
        cats = torch.from_numpy(np.stack([w[1] for w in chunk]))
        mask = (cats == 6) | (cats == 7)
        mask[:, :16] = False
        b, t = mask.nonzero(as_tuple=True)
        h = net.hidden(ids).reshape(*ids.shape, -1)
        ls.append(F.linear(h[b, t-1], net.base.lm_head.weight.float()).double())
        ys.append(ids[b, t])
    logits, y = torch.cat(ls), torch.cat(ys)
    return logits, y, int(pb[y.numpy()].sum())


def bpb(data, scale):
    ls, y, nbytes = data
    return F.cross_entropy(ls*scale, y, reduction='sum').item()/(nbytes*np.log(2.))


def report(net, payload):
    net.eval()
    cal = targets(net, payload['cal'], payload['pb_lens'])
    # Minimize convex NLL in inverse temperature, with a conservative fixed search interval.
    ls, y, _ = cal
    true = ls.gather(1, y[:,None]).mean()
    lo, hi = 0.5, 2.
    for _ in range(24):
        mid = (lo+hi)/2
        if ((ls*mid).softmax(-1)*ls).sum(-1).mean() > true:
            hi = mid
        else:
            lo = mid
    scale = (lo+hi)/2
    test = targets(net, payload['test'], payload['pb_lens'])
    for name, data in [('cal', cal), ('test', test)]:
        print(f'seed={args.seed} layers={args.layers} steps={args.steps} split={name} windows={len(payload[name])} tokens={len(data[1])} bytes={data[2]} inverse_temp={scale:.7f} unit_bpb={bpb(data,1):.6f} frozen_bpb={bpb(data,scale):.6f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--layers', type=int, default=12)
    p.add_argument('--steps', type=int, default=36)
    args = p.parse_args()
    data = S.build_windows(separate_calibration=True)
    arm = S.ARMS_12L[0]._replace(layers=args.layers, steps=args.steps)
    S.run_arm(arm, args.seed, data, after_train=report)
