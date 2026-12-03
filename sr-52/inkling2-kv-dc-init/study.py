"""Compare removing a constant vs alternating component of delayed K/V taps."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


def run(seed, confirm):
    data = S.build_windows(replication_panel=not confirm, independent_panel=confirm)
    base = S.ScreenedNextTInkling
    for name in ('plain', 'dc', 'alternating'):
        class Projected(base):
            @torch.no_grad()
            def init_weights(self, seed):
                super().init_weights(seed)
                dc_power = []
                for block in self.base.layers:
                    if not block.is_sliding:
                        continue
                    for w in (block.k_sconv, block.v_sconv):
                        assert w.shape[:2] == (4, 1)
                        current = w[0].clone()
                        delayed = w[1:]
                        x = delayed.double()
                        norms = x.norm(dim=0)
                        if name != 'plain':
                            direction = x.new_tensor([1, 1 if name == 'dc' else -1, 1])[:, None, None]
                            p = x - direction * (direction*x).sum(dim=0)/3
                            assert p.norm(dim=0).min() > 0
                            delayed.copy_(p * (norms / p.norm(dim=0)))
                            torch.testing.assert_close((direction*delayed).sum(dim=0), torch.zeros_like(norms), atol=1e-7, rtol=0)
                        assert torch.equal(current, w[0])
                        torch.testing.assert_close(delayed.double().norm(dim=0), norms, atol=1e-9, rtol=1e-6)
                        dc_power.append(delayed.sum(dim=0).square().mean().item())
                print(f'seed={seed} arm={name} mean_delayed_DC_power={sum(dc_power)/len(dc_power):.9g}',flush=True)

        def report(net, payload):
            net.eval()
            p = targets(net, payload['test'], payload['pb_lens'])
            print(f'seed={seed} arm={name} bpb={bpb(p,1):.8f} targets={len(p[1])} bytes={p[2]}',flush=True)

        S.ScreenedNextTInkling = Projected
        try:
            S.run_arm(S.ARMS_12L[0]._replace(steps=108), seed, data, after_train=report)
        finally:
            S.ScreenedNextTInkling = base


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--confirm', action='store_true')
    args = ap.parse_args()
    run(args.seed, args.confirm)
