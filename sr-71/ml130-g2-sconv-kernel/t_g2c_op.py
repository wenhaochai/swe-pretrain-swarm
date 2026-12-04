import sys, os, torch
sys.path.insert(0, sys.argv[1])
import inkling_static_sconv as S
print("interpret:", S._TRITON_INTERPRET, "use_triton(cpu):", S._use_triton(torch.zeros(1)))
torch.manual_seed(1)
N, C = 300, 96
x = torch.randn(N, C).to(torch.bfloat16)
w = torch.randn(4, 1, C) * 0.3
seg = torch.cumsum((torch.rand(N) < 0.02).long(), 0)
same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
sc = 1 + 0.1 * torch.randn(C)
for out_bf16, rdt in ((False, torch.bfloat16), (True, torch.float32)):
    r = torch.randn(N, C).to(rdt)
    # stock path: sconv op -> .float() * scale -> residual.float() + ... [-> bf16]
    xa, wa, sa, ra = [t.clone().requires_grad_(True) for t in (x, w, sc, r)]
    ya = S.static_sconv(xa, wa, *same)
    oa = ra.float() + ya.float() * sa.float()
    oa = oa.to(torch.bfloat16) if out_bf16 else oa
    xb, wb, sb, rb = [t.clone().requires_grad_(True) for t in (x, w, sc, r)]
    ob = S.static_sconv_res(xb, wb, *same, sb, rb, out_bf16)
    g = torch.randn(N, C).to(oa.dtype)
    oa.backward(g); ob.backward(g)
    d = lambda a, b: (a.float() - b.float()).abs().max().item()
    print(f"out_bf16={out_bf16}: out {d(oa, ob)} dx {d(xa.grad, xb.grad)} dw {d(wa.grad, wb.grad):.2e} "
          f"dscale {d(sa.grad, sb.grad):.2e} dres {d(ra.grad, rb.grad)} dtypes {ob.dtype} {rb.grad.dtype}")
