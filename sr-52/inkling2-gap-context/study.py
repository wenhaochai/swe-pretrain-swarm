"""Fit short-context scales on reserved training repositories, then freeze and transfer."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-confidence-cal'))
from calibrate import S, SCALES, gaps, losses, targets
import numpy as np
import torch


def matched(net, windows, pb):
    short, long = [], []
    for ids, cats in windows:
        assert ids.shape == cats.shape == (192,)
        short.append((ids[96:], cats[96:]))
        tags = cats.copy()
        tags[:112] = 0
        long.append((ids, tags))
    a, b = (targets(net, ws, pb) for ws in (short, long))
    assert torch.equal(a[1], b[1]) and a[2] == b[2] and a[2] > 0
    return a, b


def fit(panel):
    x, y, _ = panel
    l = losses(x, y)
    g = gaps(x)
    cut = g.median().item()
    high = g > cut
    base = l.sum(1).argmin().item()
    bins = [(l[:,mask].sum(1) + 256*l.mean(1)).argmin().item() for mask in (~high, high)]
    return base, cut, bins


@torch.no_grad()
def report(net, data):
    net.eval()
    cal = matched(net, data['cal'], data['pb_lens'])
    fits = [fit(p) for p in cal]
    test = matched(net, data['test'], data['pb_lens'])
    print(f'cal_n={len(cal[0][1])} test_n={len(test[0][1])} test_bytes={test[0][2]} '
          f'cal_repos={len(data["cal_repos"])} test_repos={len(data["test_repos"])}', flush=True)
    for ctx, (x, y, nbytes) in enumerate(test):
        l = losses(x, y)
        g = gaps(x)
        d = nbytes*np.log(2.)
        for i in range(ctx+1):
            base, cut, bins = fits[i]
            high = g > cut
            chosen = torch.where(high, bins[1], bins[0]).long()
            raw = l[np.flatnonzero(SCALES == 1.).item()].sum().item()/d
            a = l[base].sum().item()/d
            b = l.gather(0,chosen[None]).sum().item()/d
            print(f'context={96*(ctx+1)} fit_context={96*(i+1)} raw={raw:.8f} global={a:.8f} bins={b:.8f} '
                  f'delta={b-a:+.8f} high={int(high.sum())} scale={SCALES[base]:.2f} '
                  f'bin_scales={SCALES[bins].tolist()} threshold={cut:.6f}', flush=True)
    cut = fits[0][1]
    print('short_fit_bin_flips=', int(((gaps(test[0][0]) > cut) != (gaps(test[1][0]) > cut)).sum()), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    seed = p.parse_args().seed
    print(f'seed={seed}', flush=True)
    data = S.build_windows(T=192, replication_panel=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108), seed, data, after_train=report)
