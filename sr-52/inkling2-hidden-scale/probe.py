"""Paired single-factor row scaling on the disjoint replication panel (#acc2faa)."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


Control = S.ScreenedNextTInkling


class HiddenScale(Control):
    def __init__(self, cfg, mode):
        super().__init__(cfg, mode)
        self.direction = torch.nn.Parameter(torch.zeros(cfg['hidden']))

    def hidden(self, ids):
        h = super().hidden(ids)
        scale = (0.5 * torch.tanh((h @ self.direction) / math.sqrt(h.size(-1)))).exp()
        if not self.training and hasattr(self, 'scale_samples'):
            self.scale_samples.append(scale.detach().flatten())
        return h * scale[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    data = S.build_windows(replication_panel=True)
    arm = S.ARMS_12L[0]._replace(steps=108)
    scores = []
    for cls in (Control, HiddenScale):
        S.ScreenedNextTInkling = cls

        def report(net, payload):
            net.eval()
            net.scale_samples = []
            panel = targets(net, payload['test'], payload['pb_lens'])
            scores.append(bpb(panel, 1.0))
            print(f'seed={args.seed} arm={cls.__name__} bpb={scores[-1]:.7f} '
                  f'targets={len(panel[1])} bytes={panel[2]}', flush=True)
            if net.scale_samples:
                scales = torch.cat(net.scale_samples)
                print(f'scale_mean={scales.mean():.6f} scale_std={scales.std():.6f} '
                      f'direction_norm={net.direction.norm():.6f}', flush=True)

        initial, seen, _, params = S.run_arm(arm, args.seed, data, after_train=report)
        print(f'params={params} initial_loss={initial:.7f} seen={seen:.7f}', flush=True)
    print(f'seed={args.seed} delta_bpb={scores[1]-scores[0]:+.7f}', flush=True)


if __name__ == '__main__':
    main()
