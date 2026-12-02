"""Check neutral equivalence, initialization and learnability on packed TRAIN-like shapes."""
import importlib.util
import sys
from pathlib import Path

import torch


def model_at(path, name):
    sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location(name, Path(path) / 'model.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = dict(mod.CONFIG, layers=2, hidden=64, heads=4, kv_heads=2, head_dim=16,
               inter=160, seq_len=128, vocab=256, sliding_window_size=32, full_attn_every=2)
    net = mod.ParallelQwen3Winner(cfg)
    net.init_weights(46)
    return net


torch.set_num_threads(1)
base = model_at(sys.argv[1], 'parent46')
arm = model_at(sys.argv[2], 'arm46')
for k, v in base.state_dict().items():
    assert torch.equal(v, arm.state_dict()[k]), k
ids = torch.randint(256, (118,), generator=torch.Generator().manual_seed(46))
cu = torch.tensor([0, 32, 118], dtype=torch.int32)
y = base.hidden(ids, cu, 86)
out = arm.hidden(ids, cu, 86)
assert not torch.equal(out, y)
(out.float() * torch.linspace(-1, 1, out.shape[-1])).mean().backward()
for blk in arm.layers:
    grad = blk.head_log_scale.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().min() > 0
    assert torch.allclose(blk.head_log_scale.reshape(2, 2).mean(dim=1), torch.zeros(2))
    with torch.no_grad():
        blk.head_log_scale.zero_()
assert torch.equal(arm.hidden(ids, cu, 86), y)
print('Identical shared initialization; all head log-scales receive finite nonzero gradients; neutral arm exactly equals parent.')
