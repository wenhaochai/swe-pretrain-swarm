"""Compare the same frozen ID tables with and without 96 additional context tokens."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-length-backoff'))
from backoff import S, fit, np, panel, torch


def matched(net, windows):
    short, long = [], []
    for ids, tags in windows:
        assert ids.shape == tags.shape == (192,)
        short.append((ids[96:], tags[96:]))
        masked = tags.copy()
        masked[:112] = 0
        long.append((ids, masked))
    a, b = (panel(net, w) for w in (short, long))
    assert torch.equal(a[2], b[2]) and torch.equal(a[1][0], b[1][0]) and len(a[2])
    return a, b


@torch.no_grad()
def report(net, data):
    net.eval()
    lengths = data['pb_lens']
    groups = torch.from_numpy(np.digitize(lengths, [1, 2, 3, 5]))
    shuffle = groups[np.random.default_rng(5219).permutation(len(groups))]
    tables = []
    for loss, (key, _), _ in matched(net, data['cal']):
        tables.append([fit(loss, key, g) for g in (torch.zeros_like(groups), groups, shuffle)])
    for j, (loss, (key, _), y) in enumerate(matched(net, data['test'])):
        nb = int(lengths[y.numpy()].sum())
        for i, fits in enumerate(tables[:j+1]):
            scores = [loss.gather(0, t[key][None]).sum().item() / (nb*np.log(2)) for t in fits]
            print(f'fit={96*(1+i)} test={96*(1+j)} targets={len(y)} bytes={nb} '
                  f'id={scores[0]:.8f} length={scores[1]:.8f} shuffled={scores[2]:.8f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', required=True, type=int)
    args = p.parse_args()
    data = S.build_windows(T=192, replication_panel=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108), args.seed, data, after_train=report)
