# sr-71 G2 phase 2: fused sconv_res backward vs phase 1, TRITON_INTERPRET=1 on CPU
import os, sys
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/workspace/exp_a4p2")
import torch
import inkling_static_sconv as SS

torch.manual_seed(0)
for (N, C, ob, gdt) in [(300, 96, True, torch.bfloat16), (257, 160, False, torch.float32), (64, 128, True, torch.bfloat16)]:
    seg = torch.cumsum((torch.rand(N) < 0.03).long(), 0)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    x = torch.randn(N, C).bfloat16()
    w = (torch.randn(4, 1, C) * 0.3)
    sc = 2.0 ** torch.randint(-2, 3, (C,)).float()   # exact in bf16: the interpreter truncates casts (GPU: RTNE)
    res = torch.randn(N, C).to(gdt)
    go = torch.randn(N, C).bfloat16().to(torch.bfloat16 if ob else torch.float32)
    outs = {}
    for b2 in (False, True):
        xs, ws, scs, rs = [t.clone().requires_grad_(True) for t in (x, w, sc, res)]
        o = SS.static_sconv_res(xs, ws, *same, scs, rs, ob, bwd2=b2)
        o.backward(go)
        outs[b2] = (o.detach(), xs.grad, ws.grad, scs.grad, rs.grad)
    names = ("out", "dx", "dw", "dscale", "dres")
    for n, a, b in zip(names, outs[False], outs[True]):
        d = (a.float() - b.float()).abs().max().item()
        r = d / max(a.float().abs().max().item(), 1e-30)
        print(f"N={N} C={C} out_bf16={ob} {n}: equal={torch.equal(a, b)} max|d|={d:.3e} rel={r:.2e} dtype {a.dtype}/{b.dtype}")
    for nm in SS.RES_BWD_VARIANTS:
        dx, dw, dsc = SS._res_bwd_launch(go, SS.sconv_res_fwd_op(x, w, *same, sc, res, ob)[1], x, w, *same, sc, nm)
        print(f"  variant {nm}: dx equal phase1={torch.equal(dx, outs[False][1])} "
              f"dw rel={((dw.reshape(w.shape) - outs[False][2]).norm() / outs[False][2].norm()).item():.1e} "
              f"dsc rel={((dsc - outs[False][3]).norm() / outs[False][3].norm()).item():.1e}")
