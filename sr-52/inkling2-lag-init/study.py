"""Test an initialization-only lag prior with a shuffled-order negative control."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch
from torch.nn import functional as F


def run(seed, only, replicate=False):
    base = S.ScreenedNextTInkling
    data = S.build_windows(replication_panel=not replicate, independent_panel=replicate)
    arms = ('plain', 'shuffled', 'shuffled_alt') if replicate else ('plain', 'ordered', 'shuffled')
    try:
        for arm in arms:
            if only and only != arm:
                continue

            class Initialized(base):
                @torch.no_grad()
                def init_weights(self, seed):
                    super().init_weights(seed)
                    adj = []
                    for block in self.base.layers:
                        w = block.rel_proj.weight
                        order = torch.arange(len(w))
                        if arm in ('shuffled', 'shuffled_alt'):
                            perm_seed = 5217 if arm == 'shuffled' else 5218
                            order[1:] = 1 + torch.randperm(len(w)-1, generator=torch.Generator().manual_seed(perm_seed))
                        if arm != 'plain':
                            before = w.clone()
                            rows = before[order]
                            mix = (rows[:-1] + rows[1:]) / math.sqrt(2)
                            # Preserve lag zero exactly and restore the norm of all other rows.
                            w[order[1:]] = mix * (rows[1:].norm() / mix.norm())
                            assert torch.equal(w[0], before[0]) and torch.isclose(w.norm(), before.norm(), rtol=1e-6)
                        adj.append(F.cosine_similarity(w[:-1], w[1:]).mean().item())
                    print(f'seed={seed} arm={arm} init_adjacent_cos={sum(adj)/len(adj):.7f}', flush=True)

            S.ScreenedNextTInkling = Initialized
            def report(net, payload):
                net.eval()
                panel = targets(net, payload['test'], payload['pb_lens'])
                print(f'seed={seed} arm={arm} test={bpb(panel,1):.8f} targets={len(panel[1])} bytes={panel[2]}', flush=True)
            _, seen, _, params = S.run_arm(S.ARMS_12L[0]._replace(steps=108), seed, data, after_train=report)
            assert params == 873472
            print(f'arm={arm} params={params} seen={seen:.8f}', flush=True)
    finally:
        S.ScreenedNextTInkling = base


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--replicate', action='store_true')
    parser.add_argument('--only', choices=('plain','ordered','shuffled','shuffled_alt'))
    args = parser.parse_args()
    if args.only == ('ordered' if args.replicate else 'shuffled_alt'):
        parser.error('requested arm is absent from the selected experiment')
    run(args.seed, args.only, args.replicate)
