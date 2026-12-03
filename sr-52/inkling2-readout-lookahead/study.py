"""Test a fixed late head displacement against a norm-matched scalar control."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


def run(seed):
    data = S.build_windows(independent_panel=True)
    arm = S.ARMS_12L[0]._replace(steps=108)
    original = S.ExtendedMuonHOptimizer
    snapshots = {}

    class Record(original):
        updates = 0

        def step(self, *args, **kwargs):
            super().step(*args, **kwargs)
            self.updates += 1
            if self.updates in (81, 108):
                assert self.inner.world == 1
                snapshots[self.updates] = self.inner.head_sh[:self.inner.head_vocab].detach().clone()

    @torch.no_grad()
    def report(net, data):
        net.eval()
        w = net.base.lm_head.weight
        final = snapshots[108]
        assert w.dtype == torch.float32 and torch.equal(w, final)
        ahead = final + .25*(final - snapshots[81])
        scale = ahead.double().norm() / final.double().norm()
        norm_control = final * scale.item()
        assert torch.isclose(ahead.double().norm(), norm_control.double().norm(), rtol=1e-7)
        print(f'seed={seed} repos={len(data["test_repos"])} norm_scale={scale.item():.8f}', flush=True)
        labels = None
        try:
            for name, head in [('final', final), ('norm_control', norm_control), ('lookahead', ahead)]:
                w.copy_(head)
                panel = targets(net, data['test'], data['pb_lens'])
                assert torch.isfinite(panel[0]).all() and panel[2] > 0
                if labels is not None:
                    assert torch.equal(panel[1], labels)
                labels = panel[1]
                print(f'seed={seed} head={name} test={bpb(panel,1):.8f} targets={len(labels)} bytes={panel[2]}', flush=True)
        finally:
            w.copy_(final)

    S.ExtendedMuonHOptimizer = Record
    try:
        S.run_arm(arm, seed, data, after_train=report)
    finally:
        S.ExtendedMuonHOptimizer = original


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int)
    run(parser.parse_args().seed)
