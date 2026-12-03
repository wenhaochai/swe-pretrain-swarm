"""Local lag-extension probe: consume exactly the native draws before padding lag rows."""
import runpy
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'ink12-block6-probe'))
import train as native


class ExtendedLag(native.M.Inkling2Mini):
    def __init__(self, cfg):
        assert cfg['rel_extent'] == cfg['sliding_window_size'] == 64
        super().__init__(dict(cfg, rel_extent=32))

    @torch.no_grad()
    def init_weights(self, seed):
        super().init_weights(seed)
        self.c['rel_extent'] = 64
        for b in self.layers:
            proj = b.rel_proj
            assert proj.out_features == 32
            proj.weight = torch.nn.Parameter(torch.cat((proj.weight, torch.zeros_like(proj.weight))))
            proj.out_features = b.rel_ext = 64


if __name__ == '__main__':
    native.M.Inkling2Mini = ExtendedLag
    # Reuse the window-only probe's packing-cost policy and native trainer.
    runpy.run_path(str(root / 'ink12-window-only/train.py'), run_name='__main__')
