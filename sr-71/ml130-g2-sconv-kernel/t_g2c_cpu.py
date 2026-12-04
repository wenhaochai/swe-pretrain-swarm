import sys, torch
sys.path.insert(0, sys.argv[1])
import model as M, inkling_static_sconv, inkling_sconv
inkling_sconv.patch(M); inkling_static_sconv.patch(M)
M._fused_ar = lambda x: True   # exercise the _IAR2 (CPU fallback) branch incl. the G2 paths
dt = torch.bfloat16 if (len(sys.argv) > 2 and sys.argv[2] == "bf16") else None
c = dict(M.CONFIG, hidden=128, inter=192, layers=6, heads=2, kv_heads=1, head_dim=64,
         sliding_window_size=64, rel_extent=64, vocab=512, bos_id=500, eos_id=501, seq_len=256, loop_start=3, loop_end=6)
torch.manual_seed(0)
m = M.Inkling2Mini(c); m.init_weights(0)
with torch.no_grad():   # non-trivial sconv taps and scales so every term matters
    for n, p in m.named_parameters():
        if "sconv" in n or n.endswith("_scale"):
            p.add_(0.05 * torch.randn_like(p))
ids = torch.randint(0, 500, (256,)); ids[100] = 501
cu = torch.tensor([0, 101, 256], dtype=torch.int32)
res = {}
for mode in (0, 1, 2):
    M.G2_EPILOGUE, M.G2_KERNEL = mode >= 1, mode == 2
    m.zero_grad(set_to_none=True)
    h = m.hidden(ids, cu, 256)
    (h.float().square().mean()).backward()
    res[mode] = (h.detach().clone(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
h0, g0 = res[0]
for mode in (1, 2):
    h1, g1 = res[mode]
    print(f"mode {mode}: hidden max|diff| {(h0 - h1).abs().max().item()} (|h| {h0.abs().max().item():.3f}); grads {len(g0)}/{len(g1)} "
          f"max|diff| {max((g0[k] - g1[k]).abs().max().item() for k in g0):.3e}")
print("scale grads nonzero:", all(g0[k].abs().sum() > 0 for k in g0 if k.endswith("_scale")))

# op-level check: kernel/fallback vs stock formula, fp32 and bf16 out, bf16 x
N, C = 300, 96
x = torch.randn(N, C).to(torch.bfloat16)
w = torch.randn(4, 1, C) * 0.3
seg = torch.cumsum((torch.rand(N) < 0.02).long(), 0)
same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
sc = 1 + 0.1 * torch.randn(C)
for out_bf16, rdt in ((False, torch.bfloat16), (True, torch.float32)):
    r = torch.randn(N, C).to(rdt)
    ref = (r.float() + inkling_static_sconv.static_sconv_ref(x, w, *same).float() * sc.float())
    ref = ref.to(torch.bfloat16) if out_bf16 else ref
    xx, ww, ss, rr = [t.clone().requires_grad_(True) for t in (x.float(), w, sc, r.float())]
    o = inkling_static_sconv.static_sconv_res(x, w, *same, sc, r, out_bf16)
    print(f"op out_bf16={out_bf16}: dtype {o.dtype} max|diff| vs ref {(o.float() - ref.float()).abs().max().item()}")
