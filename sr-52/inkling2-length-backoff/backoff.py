"""Cross-repo comparison of global, piece-length and shuffled priors for ID calibration."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-cal-lag-control'))
from study import S, np, panel, torch


def fit(loss, key, groups):
    n = len(groups)
    pooled = (256 * loss.mean(1, keepdim=True)).expand(-1, 1 + int(groups.max())).clone()
    g = groups[key]
    pooled.index_add_(1, g, loss)
    pooled /= 256 + g.bincount(minlength=pooled.shape[1])
    curves = 64 * pooled[:, groups]
    curves.index_add_(1, key, loss)
    assert curves.shape == (len(loss), n)
    return curves.argmin(0)


@torch.no_grad()
def report(net, data):
    net.eval()
    loss, (key, _), _ = panel(net, data['cal'])
    lengths = np.asarray(data['pb_lens'])
    assert len(lengths) == net.base.lm_head.weight.shape[0]
    groups = torch.from_numpy(np.digitize(lengths, [1, 2, 3, 5]))
    shuffled = groups[np.random.default_rng(5219).permutation(len(groups))]
    tables = [fit(loss, key, g) for g in (torch.zeros_like(groups), groups, shuffled)]
    seen = key.bincount(minlength=len(groups)) > 0
    loss, (key, _), y = panel(net, data['test'])
    costs = [loss.gather(0, t[key][None])[0] for t in tables]
    for label, mask in [('all', torch.ones_like(key, dtype=torch.bool)), ('unseen', ~seen[key])]:
        nbytes = int(lengths[y[mask].numpy()].sum())
        if nbytes:
            scores = [c[mask].sum().item() / (nbytes * np.log(2)) for c in costs]
            print(f'{label} targets={mask.sum().item()} bytes={nbytes} id={scores[0]:.8f} length={scores[1]:.8f} shuffled={scores[2]:.8f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--confirm', action='store_true')
    args = p.parse_args()
    data = S.build_windows(replication_panel=not args.confirm, independent_panel=args.confirm)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108), args.seed, data, after_train=report)
