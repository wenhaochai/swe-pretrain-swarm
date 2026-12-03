import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inkling_canon_swiglu as K

def masks(N, seed):
    g = torch.Generator().manual_seed(seed)
    seg = torch.cumsum((torch.rand(N, generator=g) < 0.03).long(), 0)
    s = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    return s

def run(N, I, dt, seed=0):
    torch.manual_seed(seed)
    gu = (torch.randn(N, 2 * I) * 2.0).to(dt).requires_grad_(True)
    w = (torch.randn(4, 1, 2 * I) * 0.3).requires_grad_(True)
    s1, s2, s3 = masks(N, seed)
    ga = torch.randn(N, I).to(dt)
    out = K.canon_swiglu(gu, w, s1, s2, s3, 4.0, 25.0)
    dgu, dw = torch.autograd.grad(out, (gu, w), ga)
    # reference in fp64 math via autograd on the unfused path
    gu_r = gu.detach().double().requires_grad_(True); w_r = w.detach().double().requires_grad_(True)
    ref = K.canon_swiglu_ref(gu_r, w_r, s1.double(), s2.double(), s3.double(), 4.0, 25.0)
    dgu_r, dw_r = torch.autograd.grad(ref, (gu_r, w_r), ga.double())
    def rel(a, b): return ((a.double() - b).norm() / b.norm()).item()
    print(f"N={N} I={I} {dt}: fwd {rel(out, ref.to(dt).double()):.2e} dgu {rel(dgu, dgu_r):.2e} dw {rel(dw, dw_r):.2e}")
    tol = 2e-6 if dt == torch.float32 else 1e-2
    assert rel(out, ref.to(dt).double()) < tol and rel(dgu, dgu_r) < max(tol, 1e-5 if dt == torch.float32 else 1e-2) and rel(dw, dw_r) < (1e-5 if dt == torch.float32 else 1e-2)

for N, I in ((1, 32), (3, 32), (5, 40), (130, 32), (300, 96), (257, 72)):
    run(N, I, torch.float32)
run(300, 96, torch.bfloat16)
print("OK")
