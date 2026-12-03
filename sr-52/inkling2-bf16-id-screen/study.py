"""Train the CPU trunk unchanged; fit and evaluate reduced-precision readouts."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-input-temperature'))
from screen_input import S, SCALES, losses, rows
import torch
from torch.nn import functional as F


@torch.no_grad()
def report(net, data):
    net.eval()
    w = net.base.lm_head.weight.bfloat16()
    h, prev, y = rows(net, data['cal'])
    l = losses(F.linear(h.bfloat16(), w).double(), y)
    global_idx = l.sum(1).argmin().item()
    curves = (64*l.mean(1, keepdim=True)).expand(-1, len(w)).clone()
    curves.index_add_(1, prev, l)
    table = curves.argmin(0)
    table[prev.bincount(minlength=len(w)) == 0] = global_idx

    h, prev, y = rows(net, data['test'])
    h = h.bfloat16()
    raw = F.linear(h, w).float()
    scales = torch.as_tensor(SCALES, dtype=torch.float32)
    nbytes = int(data['pb_lens'][y.numpy()].sum())
    values = []
    for name, s in [('global', scales[global_idx]), ('id', scales[table[prev], None])]:
        pre = F.linear((h.float()*s).bfloat16(), w).float()
        post = raw*s
        def bpb(z):
            return F.cross_entropy(z.double(), y, reduction='sum').item()/(math.log(2)*nbytes)
        values.append(bpb(pre))
        print(f'{name} targets={len(y)} bytes={nbytes} pre={values[-1]:.7f} post={bpb(post):.7f} '
              f'pre_minus_post={values[-1]-bpb(post):+.7f} '
              f'top_changed={int((pre.argmax(1)!=post.argmax(1)).sum())}', flush=True)
    print(f'primary_id_minus_global={values[1]-values[0]:+.7f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    print(f'seed={args.seed}', flush=True)
    data = S.build_windows(replication_panel=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108), args.seed, data, after_train=report)
