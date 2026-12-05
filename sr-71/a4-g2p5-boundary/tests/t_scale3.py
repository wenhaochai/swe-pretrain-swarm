# sr-71 G2 phase 5: sr71::sconv_scale3 (block-boundary attention post: static_sconv(x).float() * scale, no residual),
# TRITON_INTERPRET=1 on CPU. fwd must be BITWISE equal to the stock formula; bwd must be BITWISE equal to the phase-3
# backward op with the same g_out, and close to autograd through the stock formula (interpreter casts truncate).
import os, sys
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/workspace/exp_a4p5")
import torch
import inkling_static_sconv as SS

torch.manual_seed(0)
bad = 0
for (N, C) in [(300, 96), (257, 160), (64, 128), (3, 64), (130, 300)]:
    seg = torch.cumsum((torch.rand(N) < 0.03).long(), 0)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    x = torch.randn(N, C).bfloat16()
    w = torch.randn(4, 1, C) * 0.5
    sc = torch.rand(C) + 0.5
    go = torch.randn(N, C) * 1e-3
    ref = SS.static_sconv(x, w, *same).float() * sc.float()
    out = SS.static_sconv_scale(x, w, *same, sc)
    eq = torch.equal(ref, out) and out.dtype == torch.float32
    bad += not eq
    xs, ws, scs = [t.clone().requires_grad_(True) for t in (x, w, sc)]
    SS.static_sconv_scale(xs, ws, *same, scs).backward(go)
    r3 = SS.sconv_res3_bwd_op(go, x, w, *same, sc)
    eqs = [torch.equal(a, b) for a, b in zip((xs.grad, ws.grad, scs.grad), r3)]
    bad += not all(eqs)
    xa, wa, sa = [t.clone().requires_grad_(True) for t in (x, w, sc)]
    (SS.static_sconv(xa, wa, *same).float() * sa.float()).backward(go)
    rel = [((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()
           for a, b in zip((xs.grad, ws.grad, scs.grad), (xa.grad, wa.grad, sa.grad))]
    bad += max(rel) > 2e-2
    print(f"N={N} C={C}: fwd bitwise={eq}; dx/dw/dsc = phase-3 bwd {eqs}; vs stock autograd rel {[f'{r:.1e}' for r in rel]}")
ok, lines = SS.check_scale3(torch.device("cpu"), [64, 96], N=200)
print("check_scale3:", ok, *lines, sep="\n  ")
with torch.inference_mode():
    o = SS.static_sconv_scale(x, w, *same, sc)
print("inference_mode ok", tuple(o.shape), o.dtype)
f = torch.compile(lambda a, b, c: SS.static_sconv_scale(a, b, *same, c), backend="aot_eager")
xs, ws, scs = [t.clone().requires_grad_(True) for t in (x, w, sc)]
f(xs, ws, scs).backward(go)
print("aot_eager ok", xs.grad.shape, torch.equal(xs.grad, r3[0]))
print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad})")
