import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util as u
s = u.spec_from_file_location("mm", os.path.join(HERE, "model.py")); M = u.module_from_spec(s); s.loader.exec_module(M)
CS = M._inkling_canon_swiglu
torch.manual_seed(0)
N, D, I = 70, 32, 48
seg = torch.cumsum((torch.rand(N) < 0.05).long(), 0)
s1, s2, s3 = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
P = lambda *sh, sc=0.2: (torch.randn(*sh) * sc).requires_grad_(True)
x = P(N, D, sc=1.0); ln = P(D, sc=1.0); cc = P(4, 1, D); cdg = P(4, 1, I); cdu = P(4, 1, I)
wg = P(I, D); wu = P(I, D); wd = P(D, I); pm = P(4, 1, D); sc = P(D)
args = (x, ln, cc, cdg, cdu, wg, wu, wd, pm, sc, s1, s2, s3, 4.0, 25.0, 1e-6, True)
res = []
for flag in (False, True):
    M.USE_CANON_SWIGLU = flag
    y = M._mlp_and_sconv(*args)
    gs = torch.autograd.grad(y.square().sum(), [a for a in args if torch.is_tensor(a) and a.requires_grad])
    res.append((y, gs))
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
print("out", rel(res[1][0], res[0][0]), "grads max", max(rel(a, b) for a, b in zip(res[1][1], res[0][1])))
with torch.inference_mode():
    print(CS.self_check("cpu", N=67, I=40))
