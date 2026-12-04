import sys, torch
sys.path.insert(0, sys.argv[1])
import model as M, inkling_static_sconv as S, inkling_sconv
inkling_sconv.patch(M); S.patch(M)
torch.manual_seed(0)
N, C = 256, 64
x = torch.randn(N, C)
w = torch.randn(4, 1, C) * 0.3
seg = torch.cumsum((torch.rand(N) < 0.02).long(), 0)
same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
def f_stock(x, w, sc, r):
    return r.float() + S.static_sconv(x, w, *same).float() * sc.float()
def f_k(x, w, sc, r):
    return S.static_sconv_res(x, w, *same, sc, r, False)
fk = torch.compile(f_k, backend="aot_eager", fullgraph=True)
outs = []
for fn in (f_stock, fk):
    t = [v.clone().requires_grad_(True) for v in (x, w, 1 + 0.1 * torch.randn(C, generator=torch.Generator().manual_seed(3)), torch.randn(N, C, generator=torch.Generator().manual_seed(4)))]
    o = fn(*t)
    (o.square().sum()).backward()
    outs.append([o.detach()] + [v.grad for v in t])
print("compiled vs stock max|diff| (out, dx, dw, dscale, dres):", [f"{(a - b).abs().max().item():.2e}" for a, b in zip(*outs)])
with torch.inference_mode():
    print("inference_mode out diff:", (fk(x, w, torch.ones(C), torch.zeros(N, C)) - f_stock(x, w, torch.ones(C), torch.zeros(N, C))).abs().max().item())
# model-level under inference_mode, mode 2
M._fused_ar = lambda x: True
c = dict(M.CONFIG, hidden=128, inter=192, layers=6, heads=2, kv_heads=1, head_dim=64,
         sliding_window_size=64, rel_extent=64, vocab=512, bos_id=500, eos_id=501, seq_len=256, loop_start=3, loop_end=6)
m = M.Inkling2Mini(c); m.init_weights(0)
ids = torch.randint(0, 500, (256,)); cu = torch.tensor([0, 256], dtype=torch.int32)
hs = []
for mode in (0, 2):
    M.G2_EPILOGUE, M.G2_KERNEL = mode >= 1, mode == 2
    with torch.inference_mode():
        hs.append(m.hidden(ids, cu, 256))
print("model inference_mode mode2 vs stock:", (hs[0] - hs[1]).abs().max().item())
