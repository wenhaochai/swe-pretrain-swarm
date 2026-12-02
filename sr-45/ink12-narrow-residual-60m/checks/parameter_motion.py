"""Measure endpoint displacement from the exact CPU initialization (local fits only)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def measure(model_module, ckpt, seed):
    config = json.loads((ckpt / 'config.json').read_text())
    assert config['model']['loop_num_passes'] == 1
    model = model_module.Inkling2Mini(config['model'])
    model.init_weights(seed)
    fitted = torch.load(ckpt / 'model.pt', weights_only=True, map_location='cpu')
    initial = model.state_dict()
    assert initial.keys() == fitted.keys()
    groups = {}
    for name, value in initial.items():
        if name == 'embed.weight':
            group = 'embedding'
        elif name == 'lm_head.weight':
            group = 'head'
        elif '_msg_gate.' in name or name == 'message_queries':
            continue  # Not used by a one-pass forward.
        elif name.startswith('layers.') and value.ndim == 2:
            group = 'trunk_matrices'
        else:
            group = 'other'
        before, after = value.double(), fitted[name].double()
        squared_delta, squared_init = groups.get(group, (0., 0.))
        groups[group] = (squared_delta + (after - before).square().sum().item(),
                         squared_init + before.square().sum().item())
    return {k: (ds / ns) ** .5 for k, (ds, ns) in groups.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('checkpoints', nargs='+', type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    import model
    assert len({hashlib.sha256((c/'custom_tok.json').read_bytes()).digest() for c in args.checkpoints}) == 1
    print(json.dumps({c.name: measure(model, c, args.seed) for c in args.checkpoints}, indent=2))
