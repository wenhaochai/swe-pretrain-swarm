"""Count residual and FFN allocation variants using the trainer's actual modules."""
import json
from pathlib import Path
import sys

import torch

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent), str(here)]
from train import M, ToolCallMTPAdapter
from width_mac_budget import selected_macs


def budget(config, hidden, inter):
    with torch.device('meta'):
        trunk = M.Inkling2Mini(dict(config, hidden=hidden, inter=inter))
        mtp = ToolCallMTPAdapter(hidden)
    return dict(exported=sum(p.numel() for p in trunk.parameters()),
                training_only=sum(p.numel() for p in mtp.parameters()))


if __name__ == '__main__':
    mini = dict(M.CONFIG, vocab=2048, heads=4, kv_heads=2, head_dim=32,
                d_rel=8, rel_extent=32, sliding_window_size=32)
    results = {}
    for name, cfg, shapes in [('mini', mini, [(128,384),(112,336),(128,240)]),
                              ('production', M.CONFIG, [(1024,3072),(896,2688),(1024,1920)])]:
        rows = {}
        for hidden, inter in shapes:
            row = budget(cfg, hidden, inter)
            if name == 'production':
                row['selected_forward_macs_per_token'] = {
                    t: selected_macs(hidden, t, inter) for t in (1024, 16384, 32768)}
            rows[f'{hidden}x{inter}'] = row
        results[name] = rows
    print(json.dumps(results, indent=2))
