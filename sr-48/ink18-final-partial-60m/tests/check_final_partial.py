"""Compare candidate final read and parameter gradients with an explicit stock-model oracle."""
import sys
import importlib.util
from pathlib import Path
import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import model as proposed
spec = importlib.util.spec_from_file_location('stock', root.parent / 'inkling2-unloop24-60m/model.py')
stock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stock)
cfg = dict(vocab=128, hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16,
           d_rel=4, rel_extent=8, sliding_window_size=8, layers=18, log_scaling_n_floor=16)
torch.set_num_threads(1)
a, b = (module.Inkling2Mini(cfg) for module in (stock, proposed))
for m in (a, b):
    m.init_weights(48)
assert a.state_dict().keys() == b.state_dict().keys()
assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
# Nonuniform query as well as uniform: the quarter-share must not replace trainable depth attention.
q = torch.linspace(-.25, .25, 32)
for m in (a, b):
    m.final_input_query.data.copy_(q)
read = stock._BLOCK_AR
seen = []
def oracle(states, partial, query, eps):
    if query is not a.final_input_query:
        return read(states, partial, query, eps)
    seen.append(len(states))
    states = torch.stack([*states, F.rms_norm(partial.float(), (partial.shape[-1],), eps=eps)], dim=1)
    weights = (states @ query * query.numel() ** -.5).softmax(1) * .75
    bias = torch.zeros_like(weights)
    bias[:, -1] = .25
    return ((weights + bias).unsqueeze(-1) * states).sum(1)
stock._BLOCK_AR = oracle
ids = torch.arange(39)
cu = torch.tensor([0,17,39], dtype=torch.int32)
h1, h2 = (m.hidden(ids, cu, 22) for m in (a,b))
assert seen == [3]
torch.testing.assert_close(h1, h2, atol=2e-6, rtol=1e-5)
for m,h in ((a,h1),(b,h2)):
    m.lm_head(h).square().mean().backward()
for p,r in zip(a.parameters(),b.parameters(),strict=True):
    assert p.grad is not None and r.grad is not None
    torch.testing.assert_close(p.grad,r.grad,atol=2e-5,rtol=1e-4)
assert b.final_input_query.grad.norm()>0
with torch.no_grad():
    other=ids.clone();other[29:]+=42
    torch.testing.assert_close(b.hidden(other,cu,22)[:29],h2[:29],atol=0,rtol=0)
    torch.testing.assert_close(b.hidden(ids[17:],torch.tensor([0,22],dtype=torch.int32),22),h2[17:],atol=3e-5,rtol=3e-5)
print('PASS: final depth weights, all parameter gradients, packed isolation and prefix causality')
