"""Measure the staged grid and BF16 fold, not a continuous post-logit rescale."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import S, F, torch, np

# Identical to CAL_SCALES in the ac2c959e recipe. Round inputs and output,
# accumulate in FP32 on CPU; this tests format effects, not H100 kernels.
SCALES = (1., .95, 1.05, .9, 1.1, .85, 1.15, .8, 1.2)


@torch.no_grad()
def features(net, windows):
    hs, ys = [], []
    for start in range(0, len(windows), 8):
        ids, cats = (torch.from_numpy(np.stack(x)) for x in zip(*windows[start:start+8]))
        mask = (cats == 6) | (cats == 7)
        mask[:, :16] = False
        b, t = mask.nonzero(as_tuple=True)
        h = net.hidden(ids).reshape(*ids.shape, -1)
        hs.append(h[b, t-1].bfloat16().float()); ys.append(ids[b, t])
    return torch.cat(hs), torch.cat(ys)


def project(h, w):
    return F.linear(h, w.bfloat16().float()).bfloat16().float()


def nll(z, y):
    return F.cross_entropy(z, y, reduction='sum').item()


@torch.no_grad()
def report(net, payload):
    net.eval()
    w = net.base.lm_head.weight.float()
    # At most sixteen repositories and one window per repository, like the cap
    # on calibration docs in the staged recipe. Keep the original test set.
    cal_windows = [w for ws in payload['cal_repos'][:16] for w in ws[:args.windows_per_repo]]
    h, y = features(net, cal_windows)
    z = project(h, w)
    costs = [sum(nll(a*s, b) for a,b in zip(z.split(128), y.split(128))) for s in SCALES]
    scale = SCALES[np.argmin(costs)] if len(y)>=256 and np.isfinite(costs).all() else 1.
    sums = np.zeros(3); wins = nbytes = 0
    for ws in payload['test_repos']:
        h, target = features(net, ws)
        unit = project(h, w)
        values = np.array([nll(unit, target), nll(unit*scale, target), nll(project(h, w*scale), target)])
        sums += values; wins += int(values[2] < values[0]); nbytes += int(payload['pb_lens'][target.numpy()].sum())
    unit, post, folded = sums/(nbytes*np.log(2.))
    print(f'seed={args.seed} steps=108 cal_tokens={len(y)} scale={scale} test_bytes={nbytes} repos={len(payload["test_repos"])} wins={wins} unit={unit:.7f} post={post:.7f} folded={folded:.7f} fold_minus_post={folded-post:+.7f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--windows-per-repo', type=int, choices=(1,2), default=1)
    args = p.parse_args()
    data = S.build_windows(independent_panel=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108), args.seed, data, after_train=report)
