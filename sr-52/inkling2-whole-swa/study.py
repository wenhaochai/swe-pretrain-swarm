"""Factor late-checkpoint averaging by trunk and head on the same training trajectory."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


def run(seed):
    steps = (81, 90, 99, 108)
    snapshots = {}
    opt = S.ExtendedMuonHOptimizer

    class SnapshotOpt(opt):
        def __init__(self, net):
            super().__init__(net)
            self.net = net

        def step(self, *args, **kwargs):
            super().step(*args, **kwargs)
            inner = self.inner
            if inner.t not in steps:
                return
            assert inner.world == 1
            masters = {id(inner.head): inner.head_sh[:inner.head_vocab]}
            for key, indices in inner.groups.items():
                for j, i in enumerate(indices):
                    x = inner.P_sh[key][j]
                    masters[id(inner.muon_params[i])] = x.t() if inner.is_transposed[i] else x
            state = {}
            for name, param in self.net.named_parameters():
                value = masters.get(id(param), param)
                assert value.dtype == torch.float32 and value.shape == param.shape
                state[name] = value.detach().clone()
            snapshots[inner.t] = state

    @torch.no_grad()
    def report(net, data):
        net.eval()
        params = dict(net.named_parameters())
        final = snapshots[108]
        assert tuple(snapshots) == steps and all(torch.equal(p, final[k]) for k,p in params.items())
        average = {k: torch.stack([s[k] for s in snapshots.values()]).mean(0) for k in final}
        head, = [k for k,p in params.items() if p is net.base.lm_head.weight]
        ref = None
        try:
            for label, trunk_avg, head_avg in [('final',False,False),('head',False,True),
                                                ('trunk',True,False),('whole',True,True)]:
                for k,p in params.items():
                    avg = head_avg if k == head else trunk_avg
                    p.copy_((average if avg else final)[k])
                panel = targets(net, data['test'], data['pb_lens'])
                if ref is None:
                    ref = (panel[1].clone(),panel[2])
                assert torch.equal(panel[1],ref[0]) and panel[2] == ref[1]
                print(f'seed={seed} arm={label} bpb={bpb(panel,1):.8f} targets={len(panel[1])} bytes={panel[2]}',flush=True)
        finally:
            for k,p in params.items():
                p.copy_(final[k])

    S.ExtendedMuonHOptimizer = SnapshotOpt
    try:
        S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,S.build_windows(replication_panel=True),after_train=report)
    finally:
        S.ExtendedMuonHOptimizer = opt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    run(parser.parse_args().seed)
