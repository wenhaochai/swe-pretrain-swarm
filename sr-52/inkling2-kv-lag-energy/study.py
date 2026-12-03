"""Change the initial allocation of K/V convolution energy, not network geometry."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, targets, bpb
import torch


def run(seed, names):
    data = S.build_windows(replication_panel=True)
    base = S.ScreenedNextTInkling
    for name in names:
        class Init(base):
            @torch.no_grad()
            def init_weights(self, seed):
                super().init_weights(seed)
                before, after = [], []
                for block in self.base.layers:
                    if not block.is_sliding:
                        continue
                    for w in (block.k_sconv, block.v_sconv):
                        assert w.shape[:2] == (4, 1)
                        delay = w[1:]
                        n = delay.norm(dim=0, keepdim=True)
                        before.append(delay.square().flatten(1).sum(1))
                        if name != 'plain':
                            env = [2,1,0.5] if name == 'near' else [0.5,1,2]
                            scaled = delay * w.new_tensor(env)[:,None,None]
                            delay.copy_(scaled * (n / scaled.norm(dim=0, keepdim=True).clamp_min(1e-30)))
                            torch.testing.assert_close(delay.norm(dim=0,keepdim=True), n, rtol=1e-6, atol=1e-9)
                        after.append(delay.square().flatten(1).sum(1))
                a,b = torch.stack(before).sum(0),torch.stack(after).sum(0)
                if name != 'plain':
                    assert (b[0]>a[0] and b[-1]<a[-1]) if name=='near' else (b[0]<a[0] and b[-1]>a[-1])
                print(f'seed={seed} arm={name} energy_fraction={(b/b.sum()).tolist()}',flush=True)

        def report(net, payload):
            net.eval()
            panel=targets(net,payload['test'],payload['pb_lens'])
            print(f'seed={seed} arm={name} bpb={bpb(panel,1):.8f} targets={len(panel[1])} bytes={panel[2]}',flush=True)

        S.ScreenedNextTInkling=Init
        try:
            S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)
        finally:
            S.ScreenedNextTInkling=base


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',choices=['plain','near','far'],default=['plain','near','far'])
    args=p.parse_args()
    run(args.seed,args.arms)
