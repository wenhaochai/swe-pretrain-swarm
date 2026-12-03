"""Compare two frozen causal calibration keys on the exact same prediction rows."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-input-temperature'))
from screen_input import S, losses, rows
import numpy as np
import torch
from torch.nn import functional as F


def panel(net, windows):
    h, prev, y = rows(net, windows)
    ids, tags = (torch.from_numpy(np.stack([w[i] for w in windows])) for i in (0,1))
    keep = (tags == 6) | (tags == 7)
    keep[:, :16] = False
    b,t = keep.nonzero(as_tuple=True)
    assert torch.equal(prev, ids[b,t-1]) and torch.equal(y, ids[b,t])
    return losses(F.linear(h, net.base.lm_head.weight.float()).double(), y), (prev,ids[b,t-2]), y


@torch.no_grad()
def report(net, data):
    net.eval()
    l, keys, _ = panel(net, data['cal'])
    v = net.base.lm_head.weight.shape[0]
    base = l.sum(1).argmin().item()
    tables, supports = [], []
    for k in keys:
        curves = (64*l.mean(1,keepdim=True)).expand(-1,v).clone()
        curves.index_add_(1,k,l)
        support = k.bincount(minlength=v)
        table = curves.argmin(0)
        table[support == 0] = base
        tables.append(table)
        supports.append(support)
    l, keys, y = panel(net,data['test'])
    costs = [l[base]] + [l.gather(0,table[k][None])[0] for table,k in zip(tables,keys)]
    covered = [sup[k] > 0 for sup,k in zip(supports,keys)]
    print('supported', [int(m.sum()) for m in covered], flush=True)
    for label, mask in [('all',torch.ones_like(y,dtype=torch.bool)), ('both_supported',covered[0]&covered[1])]:
        nbytes = int(data['pb_lens'][y[mask].numpy()].sum())
        assert nbytes > 0
        scores = [c[mask].sum().item()/(nbytes*np.log(2.)) for c in costs]
        print(f'{label} n={int(mask.sum())} bytes={nbytes} global={scores[0]:.8f} '
              f'immediate={scores[1]:.8f} two_back={scores[2]:.8f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--confirm',action='store_true')
    args = p.parse_args()
    print(f'seed={args.seed} confirm={args.confirm}',flush=True)
    data = S.build_windows(replication_panel=not args.confirm, independent_panel=args.confirm)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108),args.seed,data,after_train=report)
