"""Average FP32 master readouts without modifying the one-pass Inkling trajectory."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


def run(seed):
    snapshots = {}
    class SnapshotOpt(S.ExtendedMuonHOptimizer):
        updates = 0

        def step(self, *args, **kwargs):
            super().step(*args, **kwargs)
            self.updates += 1
            if self.updates in (81, 90, 99, 108):
                assert self.inner.world == 1
                snapshots[self.updates] = self.inner.head_sh[:self.inner.head_vocab].detach().clone()

    @torch.no_grad()
    def report(net, data):
        net.eval()
        w = net.base.lm_head.weight
        assert tuple(snapshots) == (81, 90, 99, 108)
        assert w.dtype == torch.float32 and torch.equal(w, snapshots[108])
        assert not torch.equal(w, snapshots[81])
        try:
            for name, head in [('final', snapshots[108]), ('average', torch.stack(list(snapshots.values())).mean(0)),
                               ('early', snapshots[81])]:
                w.copy_(head)
                panel = targets(net, data['test'], data['pb_lens'])
                print(f'seed={seed} head={name} test={bpb(panel,1):.7f} targets={len(panel[1])} bytes={panel[2]}', flush=True)
        finally:
            w.copy_(snapshots[108])

    opt = S.ExtendedMuonHOptimizer
    S.ExtendedMuonHOptimizer = SnapshotOpt
    try:
        S.run_arm(S.ARMS_12L[0]._replace(steps=108), seed, S.build_windows(replication_panel=True), after_train=report)
    finally:
        S.ExtendedMuonHOptimizer = opt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    run(parser.parse_args().seed)
