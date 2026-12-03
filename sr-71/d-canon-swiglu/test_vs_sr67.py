import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_canon_swiglu as K
import inkling_canond_swiglu as C67
torch.manual_seed(0)
N, I = 150, 40
seg = torch.cumsum((torch.rand(N) < 0.05).long(), 0)
s1, s2, s3 = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
idx = torch.arange(N)
is_start = torch.ones_like(seg, dtype=torch.bool); is_start[1:] = seg[1:] != seg[:-1]
ds = torch.cummax(torch.where(is_start, idx, torch.zeros_like(idx)), 0).values.to(torch.int32)
gu = torch.randn(N, 2 * I).requires_grad_(True); w = (torch.randn(4, 1, 2 * I) * 0.3).requires_grad_(True)
ga = torch.randn(N, I)
a = K.canon_swiglu(gu, w, s1, s2, s3, 4.0, 25.0); da = torch.autograd.grad(a, (gu, w), ga)
b = C67.canond_swiglu_packed(gu, w[..., :I], w[..., I:], ds, 4.0, 25.0); db = torch.autograd.grad(b, (gu, w), ga)
rel = lambda x, y: ((x - y).norm() / y.norm()).item()
print("act", rel(a, b), "dgu", rel(da[0], db[0]), "dw", rel(da[1], db[1]))
