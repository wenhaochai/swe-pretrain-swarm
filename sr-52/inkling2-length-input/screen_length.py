"""Foldable byte-length input classes, paired with shuffled and ordinary controls."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import numpy as np
import torch
from torch.nn import functional as F


Control = S.ScreenedNextTInkling


def grouped_control(groups):
    class Grouped(Control):
        def __init__(self, cfg, mode):
            super().__init__(cfg, mode)
            self.register_buffer('groups', torch.from_numpy(groups.copy()))
            self.delta = torch.nn.Parameter(torch.zeros(6, 1, cfg['hidden']))
            self.hook = self.base.embed.register_forward_hook(self.add_group)

        def add_group(self, module, args, output):
            return output + self.delta[:, 0][self.groups[args[0]]] / output.size(-1)

        @torch.no_grad()
        def fold(self):
            w = self.base.embed.weight
            w.add_(self.delta[:, 0][self.groups] / w.size(-1))
            self.hook.remove()

    return Grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    data = S.build_windows(replication_panel=True)
    groups = np.minimum(5, np.log2(np.maximum(1, data['pb_lens'])).astype(np.int64))
    shuffled = np.random.default_rng(5212).permutation(groups)
    assert np.array_equal(np.bincount(groups), np.bincount(shuffled))
    arm = S.ARMS_12L[0]._replace(steps=108)
    for name, cls in [('plain', Control), ('length', grouped_control(groups)),
                      ('shuffled', grouped_control(shuffled))]:
        S.ScreenedNextTInkling = cls

        @torch.no_grad()
        def report(net, payload):
            net.eval()
            panel = targets(net, payload['test'], payload['pb_lens'])
            print(f'seed={args.seed} arm={name} test_bpb={bpb(panel, 1):.7f} '
                  f'targets={len(panel[1])} bytes={panel[2]}', flush=True)
            if name != 'plain':
                ids = torch.from_numpy(payload['test'][0][0]).unsqueeze(0)
                head = net.base.lm_head.weight
                before = F.linear(net.hidden(ids), head)
                net.fold()
                after = F.linear(net.hidden(ids), head)
                diff = (before-after).abs().max().item()
                print(f'fold_max_diff={diff:.8g} group_vector_norm={net.delta.norm().item():.7f}', flush=True)
                assert diff < 1e-5

        initial, seen, _, params = S.run_arm(arm, args.seed, data, after_train=report)
        print(f'params={params} initial_loss={initial:.7f} seen={seen:.7f}', flush=True)


if __name__ == '__main__':
    main()
