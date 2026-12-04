import sys, torch
sys.path.insert(0, sys.argv[1])
import model as M, inkling_static_sconv, inkling_sconv
inkling_sconv.patch(M); inkling_static_sconv.patch(M)
M._fused_ar = lambda x: True   # exercise the _IAR2 (CPU fallback) branch incl. the G2 path
c = dict(M.CONFIG, hidden=128, inter=192, layers=6, heads=2, kv_heads=1, head_dim=64,
         sliding_window_size=64, rel_extent=64, vocab=512, bos_id=500, eos_id=501, seq_len=256, loop_start=3, loop_end=6)
torch.manual_seed(0)
m = M.Inkling2Mini(c); m.init_weights(0)
ids = torch.randint(0, 500, (256,)); ids[100] = 501
cu = torch.tensor([0, 101, 256], dtype=torch.int32)
res = {}
for on in (False, True):
    M.G2_EPILOGUE = on
    m.zero_grad(set_to_none=True)
    h = m.hidden(ids, cu, 256)
    (h.float().square().mean()).backward()
    res[on] = (h.detach().clone(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
h0, g0 = res[False]; h1, g1 = res[True]
print("hidden max|diff|", (h0 - h1).abs().max().item(), "nonzero", h0.abs().max().item())
print("grads", len(g0), len(g1), "max|diff|", max((g0[k] - g1[k]).abs().max().item() for k in g0))
print("post_attn_scale grads nonzero:", all(g0[k].abs().sum() > 0 for k in g0 if "post_attn_scale" in k))
