"""Match the 96-step exports except full-layer placement and verify physical layout."""
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root.parent / 'ink12-narrow-residual-60m' / 'checks')]
from model import Inkling2Mini
from verify_group96 import signature


def checked(arm, phase):
    cfg, *rest = signature(arm, 3, 112)
    with torch.device('meta'):
        m = Inkling2Mini(dict(cfg, n_layers_per_attn_res_block=3))
    assert [i for i,b in enumerate(m.layers) if not b.is_sliding] == [phase, phase+6]
    assert [i for i,b in enumerate(m.layers) if b.is_block_boundary] == [0,3,6,9]
    assert cfg.pop('full_phase', 5) == phase
    return cfg, rest, m.param_counts()['total_params']


if __name__ == '__main__':
    control, candidate = map(Path, sys.argv[1:])
    a, b = checked(control, 5), checked(candidate, 3)
    assert a == b, 'mismatch outside full-layer placement'
    print(f'Matched settings, data, schedules, tokenizer and {a[-1]} parameters; full layers 5/11 vs 3/9')
