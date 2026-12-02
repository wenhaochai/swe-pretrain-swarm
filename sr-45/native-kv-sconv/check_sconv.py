"""Oracle check: document-isolated 4-tap K/V short conv forward, gradients, and optimizer routing."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import model, optim_zero1

torch.manual_seed(45)
torch.set_num_threads(1)

# 1. Exact per-document conv1d + residual oracle across singleton, 2-tok, 3-tok, and 6-tok docs
cu = torch.tensor([0, 1, 3, 6, 12], dtype=torch.int32)
n, ch = 12, 8
pos = model.doc_local_positions(cu, n)
same1 = (pos >= 1).unsqueeze(-1).to(torch.bfloat16)
same2 = (pos >= 2).unsqueeze(-1).to(torch.bfloat16)
same3 = (pos >= 3).unsqueeze(-1).to(torch.bfloat16)

u0 = torch.randn(n, ch, dtype=torch.bfloat16, requires_grad=True)
w0 = torch.zeros(4, 1, ch, dtype=torch.float32)
assert torch.equal(model._causal_sconv4_eos(u0.detach(), w0, same1, same2, same3), u0.detach())

w = torch.randn(4, 1, ch, dtype=torch.float32, requires_grad=True)
actual = model._causal_sconv4_eos(u0, w, same1, same2, same3)

pieces = []
wb = w.to(torch.bfloat16)
for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
    seg = u0[s:e]  # [L, C]
    conv = F.conv1d(F.pad(seg.t().unsqueeze(0), (3, 0)), wb.permute(2, 1, 0), groups=ch)[0].t()
    # Match exact accumulation order: u + lag0 + lag1 + lag2 + lag3 in bf16
    L = e - s
    ref = seg + seg * wb[3, 0]
    for lag, tap in ((1, 2), (2, 1), (3, 0)):
        if L > lag:
            ref = ref + torch.cat((seg.new_zeros((lag, ch)), seg[:-lag]), dim=0) * wb[tap, 0]
    assert torch.allclose(conv.float(), (ref - seg).float(), atol=2e-2, rtol=2e-2)
    pieces.append(ref)
expected = torch.cat(pieces, dim=0)
assert torch.equal(actual, expected)

probe = torch.randn_like(actual)
gu_act, gw_act = torch.autograd.grad(actual, (u0, w), probe)
gu_ref, gw_ref = torch.autograd.grad(expected, (u0, w), probe)
assert torch.equal(gu_act, gu_ref)
assert torch.allclose(gw_act, gw_ref, atol=4e-2, rtol=2e-2)
# Exact FP64 per-document gradient reference
u64 = u0.detach().double().requires_grad_(True)
w64 = w.detach().double().requires_grad_(True)
ref64 = torch.cat([
    u64[s:e] + sum(
        (u64[s:e] if lag == 0 else torch.cat((u64.new_zeros((lag, ch)), u64[s:e - lag]), dim=0)) * w64[3 - lag, 0]
        for lag in range(min(4, e - s))
    )
    for s, e in zip(cu[:-1].tolist(), cu[1:].tolist())
], dim=0)
gu64, gw64 = torch.autograd.grad(ref64, (u64, w64), probe.double())
assert torch.allclose(gu_act.double(), gu64, atol=5e-2, rtol=2e-2)
assert torch.allclose(gw_act.double(), gw64, atol=5e-2, rtol=2e-2)

# Verify strict cross-document non-interference
u_pert = u0.detach().clone()
u_pert[:6] = -7.5
after = model._causal_sconv4_eos(u_pert, w.detach(), same1, same2, same3)
assert torch.equal(after[6:], actual.detach()[6:])

# 2. Verify GenericZeRO1MuonH routes 3-D k_sconv/v_sconv to FP32 AdamW (never Muon)
cfg = dict(model.CONFIG, hidden=64, inter=160, layers=6, heads=4, kv_heads=2, head_dim=16, vocab=256)
net = model.ParallelQwen3Winner(cfg)
net.init_weights(7)
opt = optim_zero1.GenericZeRO1MuonH(net, rank=0, world=1)
sconv_ids = {id(b.k_sconv) for b in net.layers} | {id(b.v_sconv) for b in net.layers}
assert len(sconv_ids) == 12
assert sconv_ids.issubset({id(p) for p in opt.adam_other_params})
assert not (sconv_ids & {id(p) for p in opt.muon_params_unique})
print('K/V 4-tap short conv identity init, doc isolation, gradients, and AdamW routing verified.')
