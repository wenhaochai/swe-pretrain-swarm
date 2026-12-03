from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'ink12-narrow-residual-60m/checks'))
sys.path.insert(0, str(root / 'ink12-block6-probe'))
from verify_group96 import signature
from model import Inkling2Mini
import torch


def checked(arm, window):
    cfg, *rest = signature(arm, 3, 112)
    with torch.device('meta'):
        model = Inkling2Mini(dict(cfg, n_layers_per_attn_res_block=3))
    assert [b.layer_idx for b in model.layers if not b.is_sliding] == [5, 11]
    assert all((b.window, b.rel_ext) == (window, 32) for b in model.layers)
    assert cfg.pop('sliding_window_size') == window
    return cfg, rest, model.param_counts()['total_params']


assert checked(Path(sys.argv[1]), 32) == checked(Path(sys.argv[2]), 64)
print('Matched data, tokenizer, 96 updates, schedule and parameters; windows 32 vs 64, bias reach 32')
