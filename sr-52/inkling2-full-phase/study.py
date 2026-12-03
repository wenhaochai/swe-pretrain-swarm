"""Place identical initialized full blocks at three depths relative to Block AttnRes."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


def run(seed, only):
    original = S.ScreenedNextTInkling
    data = S.build_windows(replication_panel=True)
    try:
        for phase in (5, 4, 3):
            if only is not None and phase != only:
                continue

            class Placed(original):
                def init_weights(self, seed):
                    super().init_weights(seed)
                    blocks = list(self.base.layers)
                    assert len(blocks) == 12 and not any(b.is_loop_layer for b in blocks)
                    params = {id(p) for p in self.parameters()}
                    bounds = [b.is_block_boundary for b in blocks]
                    for start in (0, 6):
                        blocks.insert(start + phase, blocks.pop(start + 5))
                    self.base.layers = torch.nn.ModuleList(blocks)
                    for i, block in enumerate(blocks):
                        block.layer_idx = i
                        block.is_block_boundary = bounds[i]
                    assert [i for i, b in enumerate(blocks) if not b.is_sliding] == [phase, phase+6]
                    assert [i for i, b in enumerate(blocks) if b.is_block_boundary] == [0,3,6,9]
                    assert {id(p) for p in self.parameters()} == params

            S.ScreenedNextTInkling = Placed
            def report(net, payload):
                net.eval()
                panel = targets(net, payload['test'], payload['pb_lens'])
                print(f'seed={seed} phase={phase} test={bpb(panel,1):.8f} targets={len(panel[1])} bytes={panel[2]}', flush=True)

            initial, seen, _, params = S.run_arm(S.ARMS_12L[0]._replace(steps=108), seed, data, after_train=report)
            print(f'phase={phase} params={params} initial={initial:.8f} seen={seen:.8f}', flush=True)
    finally:
        S.ScreenedNextTInkling = original


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--only', choices=(3,4,5), type=int)
    args = parser.parse_args()
    run(args.seed, args.only)
