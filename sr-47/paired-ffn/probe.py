"""Synthetic CPU preflight only; run with python -I probe.py."""
import sys

import torch

sys.path.insert(0, '/opt/start/arch/qwen3')
from model import CONFIG, Qwen3, rope_tables


PROJECTIONS = ('gate_proj', 'up_proj', 'down_proj')


def pair_ffns(net):
    # Apply after seeded initialization and before constructing the optimizer.
    for even, odd in zip(net.layers[::2], net.layers[1::2]):
        for name in PROJECTIONS:
            setattr(odd, name, getattr(even, name))


def main():
    torch.set_num_threads(1)
    c = dict(CONFIG, hidden=64, inter=128, heads=4, kv_heads=2, head_dim=16,
             layers=4, seq_len=64, vocab=512)
    tied, free = Qwen3(c), Qwen3(c)
    for net in (tied, free):
        net.init_weights(47)
    pair_ffns(tied)
    # Untied control for gradient accounting only: identical values at each visit.
    free.load_state_dict(tied.state_dict())
    ids = torch.arange(47)
    rope = rope_tables(len(ids), c['head_dim'], c['rope_theta'], 'cpu')
    cu = torch.tensor([0, len(ids)], dtype=torch.int32)
    outputs = [net.hidden(ids, *rope, cu, len(ids)).float() for net in (tied, free)]
    assert torch.equal(*outputs)
    for y in outputs:
        y[:, 0].sum().backward()
    for i in (0, 2):
        for name in PROJECTIONS:
            a, b = [getattr(layer, name).weight for layer in free.layers[i:i+2]]
            shared = getattr(tied.layers[i], name).weight
            assert shared is getattr(tied.layers[i+1], name).weight
            torch.testing.assert_close(shared.grad, a.grad + b.grad)
        assert tied.layers[i].q_proj.weight is not tied.layers[i+1].q_proj.weight
    counts = [sum(p.numel() for p in net.parameters()) for net in (free, tied)]
    assert counts[0] - counts[1] == 2 * 3 * 64 * 128
    print('independent/shared parameters:', *counts, '; forward and gradient checks passed')


if __name__ == '__main__':
    main()
