"""FP32 oracle: fold sliding key gain into stock key projections; check all adjoints."""
import math
import importlib.util
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import model as proposed
spec = importlib.util.spec_from_file_location('stock', root.parent / 'inkling2-unloop24-60m/model.py')
stock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stock)
torch.set_num_threads(1)
cfg = dict(vocab=128, hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16,
           d_rel=4, rel_extent=8, sliding_window_size=8, layers=18, log_scaling_n_floor=16)
a, b = [module.Inkling2Mini(cfg) for module in (stock, proposed)]
for m in (a, b):
    m.init_weights(48)
gain = math.sqrt(5.0)
sliding = {f'layers.{i}.k_proj.weight' for i in range(18) if (i+1)%6}
with torch.no_grad():
    for k, w in a.named_parameters():
        assert torch.equal(w, b.get_parameter(k))
        if k in sliding:
            w.mul_(gain)
ids = torch.arange(39)
cu = torch.tensor([0, 17, 39], dtype=torch.int32)
l, r = [m.lm_head(m.hidden(ids, cu, 22)) for m in (a, b)]
# Folding sqrt(5) before rather than after GEMM/conv reorders FP32 products.
print('max absolute logit error:', (l - r).abs().max().item())
torch.testing.assert_close(l, r, atol=5e-6, rtol=1e-5)
for x in (l, r):
    x.square().mean().backward()
for k, w in a.named_parameters():
    grad = b.get_parameter(k).grad
    if k in sliding:
        assert grad.norm() > 0
    torch.testing.assert_close(grad, w.grad * (gain if k in sliding else 1.), atol=2e-6, rtol=1e-5)
with torch.no_grad():
    changed = ids.clone(); changed[30:] += 45
    torch.testing.assert_close(b.lm_head(b.hidden(changed, cu, 22))[:30], r[:30], atol=0, rtol=0)
    torch.testing.assert_close(b.lm_head(b.hidden(ids[17:], torch.tensor([0, 22], dtype=cu.dtype), 22)), r[17:], atol=3e-5, rtol=3e-5)
print('PASS: folded-weight stock oracle, all gradient scale factors, prefix causality, packed isolation')
