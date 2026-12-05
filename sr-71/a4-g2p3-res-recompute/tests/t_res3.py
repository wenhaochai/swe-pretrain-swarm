# sr-71 G2 phase 3: y-recomputing sconv_res backward vs phase 2 (saved y), TRITON_INTERPRET=1 on CPU.
# Phase 3 must be BITWISE equal to phase 2 with the same config (random data: both paths round y the same way).
import os, sys
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/workspace/exp_a4p3")
import torch
import inkling_static_sconv as SS

torch.manual_seed(0)
bad = 0
for (N, C, ob, gdt) in [(300, 96, True, torch.bfloat16), (257, 160, False, torch.float32), (64, 128, True, torch.bfloat16),
                        (3, 64, False, torch.float32), (130, 300, True, torch.bfloat16)]:
    seg = torch.cumsum((torch.rand(N) < 0.03).long(), 0)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    x = torch.randn(N, C).bfloat16()
    w = (torch.randn(4, 1, C) * 0.5)
    sc = torch.rand(C) + 0.5
    res = torch.randn(N, C).to(gdt)
    go = torch.randn(N, C).to(torch.bfloat16 if ob else torch.float32)
    out2, y = SS._sconv_res_fwd_impl(x, w, *same, sc, res, ob)
    out3 = SS.sconv_res3_fwd_op(x, w, *same, sc, res, ob)
    eq = torch.equal(out2, out3)
    bad += not eq
    print(f"N={N} C={C} out_bf16={ob}: fwd out equal={eq}")
    for nm in SS.RES_BWD_VARIANTS:
        r2 = SS._res_bwd_launch(go, y, x, w, *same, sc, nm)
        r3 = SS._res3_bwd_launch(go, x, w, *same, sc, nm)
        eqs = [torch.equal(a, b) for a, b in zip(r2, r3)]
        bad += not all(eqs)
        print(f"  {nm}: dx/dw/dsc bitwise equal phase 2 = {eqs}")
    # autograd: phase 3 vs phase 2 through static_sconv_res (default configs)
    outs = {}
    for b2 in (1, 2):
        xs, ws, scs, rs = [t.clone().requires_grad_(True) for t in (x, w, sc, res)]
        o = SS.static_sconv_res(xs, ws, *same, scs, rs, ob, bwd2=b2)
        o.backward(go)
        outs[b2] = (o.detach(), xs.grad, ws.grad, scs.grad, rs.grad)
    eqs = [torch.equal(a, b) for a, b in zip(outs[1], outs[2])]
    bad += not all(eqs)
    print(f"  autograd out/dx/dw/dscale/dres equal = {eqs}")
# inference_mode forward
with torch.inference_mode():
    o = SS.static_sconv_res(x, w, *same, sc, res, ob, bwd2=2)
print("inference_mode ok", tuple(o.shape), o.dtype)
print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad})")
