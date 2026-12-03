"""Compare independent and time-locked embedding channel dropout, train data only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


Base = S.ScreenedNextTInkling


def mask(x, span, locked):
    u = x.reshape(-1, span, x.size(-1))
    shape = (u.size(0), 1 if locked else span, u.size(-1))
    m = torch.empty(shape, device=u.device, dtype=u.dtype).bernoulli_(0.9).div_(0.9)
    return (u*m).reshape_as(x)


def treatment(locked):
    class Drop(Base):
        def __init__(self, cfg, mode):
            super().__init__(cfg, mode)
            self.span = cfg['seq_len']
            self.base.embed.register_forward_hook(self.input_dropout)

        def input_dropout(self, module, args, output):
            return mask(output, self.span, locked) if self.training else output

    return Drop


def run(seed, only):
    torch.manual_seed(0)
    x = torch.ones(4*96, 64)
    for locked in (True, False):
        z = mask(x, 96, locked).reshape(4,96,64)
        assert bool((z[:,1:] == z[:,:1]).all()) == locked
        assert not torch.equal(z[0], z[1]) and (z==0).any()
    data = S.build_windows(replication_panel=True)
    arm = S.ARMS_12L[0]._replace(steps=108)
    for name, cls in [('plain', Base), ('iid', treatment(False)), ('locked', treatment(True))]:
        if only and name != only:
            continue
        S.ScreenedNextTInkling = cls
        def report(net, payload):
            net.eval()
            panel = targets(net, payload['test'], payload['pb_lens'])
            if name != 'plain':
                emb_ids = torch.arange(96)
                assert torch.equal(net.base.embed(emb_ids), net.base.embed.weight[emb_ids])
            print(f'seed={seed} arm={name} test={bpb(panel,1):.7f} targets={len(panel[1])} '
                  f'bytes={panel[2]}', flush=True)
        initial, seen, _, params = S.run_arm(arm, seed, data, after_train=report)
        print(f'params={params} initial_loss={initial:.7f} seen={seen:.7f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--only', choices=('plain', 'iid', 'locked'))
    args = p.parse_args()
    run(args.seed, args.only)
