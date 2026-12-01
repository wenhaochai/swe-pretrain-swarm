"""Run with python -I, passing the trusted width recipe directory. No data or checkpoint needed."""
import sys
from pathlib import Path

import torch


def check(recipe):
    sys.path.insert(0, str(Path(recipe).resolve()))
    import model as M
    import pointer as P

    torch.set_num_threads(1)
    c = dict(M.CONFIG, hidden=64, layers=2, heads=2, kv_heads=2, gate_groups=2,
             vocab=1024, head_dim=32, rope_dim=16, ve_gate_dim=32)
    v = torch.arange(c['vocab'])

    def arm(width):
        torch.manual_seed(0)
        trunk = M.MHGAU(dict(c, mlp_dim=width))
        trunk.reset_parameters(0)
        def pointer_weights():
            return dict(P.SessionPointer(64, v, v.repeat(3, 1)).named_parameters())
        native = pointer_weights()
        torch.manual_seed(52000)
        return dict(trunk.named_parameters()), native, pointer_weights()

    narrow, wide = arm(2048), arm(3072)
    for label, a, b in zip(('trunk', 'native pointer', 'reseeded pointer'), narrow, wide):
        comparable = [k for k in a if a[k].shape == b[k].shape]
        changed = [k for k in comparable if not torch.equal(a[k], b[k])]
        print(label, len(changed), 'differ of', len(comparable), 'same-shaped tensors:', changed)
        assert len(changed) == {'trunk': 6, 'native pointer': 7, 'reseeded pointer': 0}[label]


if __name__ == '__main__':
    check(sys.argv[1])
