"""Local ablation: keep all native draws; start the 24 output-conv tap banks at zero."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ink12-block6-probe'))
import train as native
import torch


class ZeroPostConv(native.M.Inkling2Mini):
    @torch.no_grad()
    def init_weights(self, seed):
        super().init_weights(seed)
        count = 0
        for block in self.layers:
            for taps in (block.post_attn_sconv, block.post_mlp_sconv):
                assert taps.requires_grad and taps.count_nonzero() > 0
                taps.zero_()
                count += 1
        print(f'[init] zeroed {count} post-conv banks after native draws', flush=True)


if __name__ == '__main__':
    native.M.Inkling2Mini = ZeroPostConv
    native.main()
