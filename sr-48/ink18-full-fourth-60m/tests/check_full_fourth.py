"""Paired initial-state, one-pass order and packed-document checks; synthetic CPU inputs."""
import importlib.util
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import model as candidate

spec = importlib.util.spec_from_file_location('stock_model', root.parent / 'inkling2-unloop24-60m/model.py')
stock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stock)
torch.set_num_threads(1)
cfg = dict(vocab=128, hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16, layers=18,
           d_rel=4, rel_extent=8, sliding_window_size=8, log_scaling_n_floor=16)
s, c = (mod.Inkling2Mini(cfg) for mod in (stock, candidate))
for m in (s, c):
    m.init_weights(48)
keys = list(s.state_dict())
assert list(c.state_dict()) == keys and all(torch.equal(s.state_dict()[k], c.state_dict()[k]) for k in keys)
assert [i + 1 for i, j in enumerate(c.one_pass_order) if not c.layers[j].is_sliding] == [4, 10, 16]
ids = torch.arange(39) % 128
cu = torch.tensor([0, 17, 39], dtype=torch.int32)
visits = []
hooks = [b.register_forward_pre_hook(lambda block, args: visits.append(block.layer_idx)) for b in c.layers]
h = c.hidden(ids, cu, 22)
assert visits == c.one_pass_order and sorted(visits) == list(range(18))
for hook in hooks:
    hook.remove()
with torch.no_grad():
    stock_delta = (h - s.hidden(ids, cu, 22)).abs().max().item()
    assert stock_delta > 0.01
    for lo, hi in [(0, 17), (17, 39)]:
        alone = c.hidden(ids[lo:hi], torch.tensor([0, hi-lo], dtype=torch.int32), hi-lo)
        torch.testing.assert_close(alone, h[lo:hi], atol=3e-5, rtol=3e-5)
    mutated = ids.clone()
    mutated[28:] += 37
    torch.testing.assert_close(c.hidden(mutated, cu, 22)[:28], h[:28], atol=0, rtol=0)

def grads(model, hidden):
    model.lm_head(hidden).square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    return [p.grad.clone() for p in model.parameters()]
g = grads(c, h)
c.zero_grad(set_to_none=True)
c.c['ckpt_min_tokens'] = 1
h2 = c.hidden(ids, cu, 22)
g2 = grads(c, h2)
torch.testing.assert_close(h, h2, rtol=0, atol=0)
for x, y in zip(g, g2):
    torch.testing.assert_close(x, y, rtol=0, atol=0)
print(f'PASS: paired initialization, visits, isolated documents, causality and split-checkpoint gradients. Stock vs candidate max hidden change: {stock_delta:.6f}')
