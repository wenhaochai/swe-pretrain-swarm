# sr-71 G2 phase 4: d_residual written by the phase-3 backward scan, TRITON_INTERPRET=1 on CPU.
# dx/dw/dsc must be BITWISE equal to phase 3; d_res must equal g_out.float().to(res_dtype). The interpreter's
# fp32->bf16 cast truncates (GPU = RTNE), so for fp32 g_out -> bf16 res we also accept the truncated value.
import os, sys
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/workspace/exp_a4p4")
import torch
import inkling_static_sconv as SS

def trunc_bf16(t):
    return (t.float().view(torch.int32) & -65536).view(torch.float32).bfloat16()

torch.manual_seed(0)
bad = 0
for (N, C, ob, gdt) in [(300, 96, True, torch.float32), (257, 160, False, torch.bfloat16), (64, 128, True, torch.bfloat16),
                        (3, 64, False, torch.bfloat16), (130, 300, True, torch.float32), (257, 160, False, torch.float32)]:
    seg = torch.cumsum((torch.rand(N) < 0.03).long(), 0)
    same = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    x = torch.randn(N, C).bfloat16()
    w = (torch.randn(4, 1, C) * 0.5)
    sc = torch.rand(C) + 0.5
    res = torch.randn(N, C).to(gdt)
    go = (torch.randn(N, C) * 1e-3).to(torch.bfloat16 if ob else torch.float32)
    out3 = SS.sconv_res3_fwd_op(x, w, *same, sc, res, ob)
    out4 = SS.sconv_res4_fwd_op(x, w, *same, sc, res, ob)
    eq = torch.equal(out3, out4)
    bad += not eq
    print(f"N={N} C={C} out_bf16={ob} res={gdt}: fwd out equal={eq}")
    ref = go.float().to(gdt)
    for nm in SS.RES_BWD_VARIANTS:
        r3 = SS._res3_bwd_launch(go, x, w, *same, sc, nm)
        r4 = SS._res3_bwd_launch(go, x, w, *same, sc, nm, dres_dtype=gdt)
        eqs = [torch.equal(a, b) for a, b in zip(r3[:3], r4[:3])]
        d = r4[3]
        rtne = torch.equal(d, ref)
        tr = gdt == torch.bfloat16 and go.dtype == torch.float32 and torch.equal(d, trunc_bf16(go))
        bad += not all(eqs) or not (rtne or tr) or r3[3] is not None
        print(f"  {nm}: dx/dw/dsc = phase 3 {eqs}; d_res dtype={d.dtype} rtne={rtne} trunc={tr}")
    outs = {}
    for b2 in (2, 3):
        xs, ws, scs, rs = [t.clone().requires_grad_(True) for t in (x, w, sc, res)]
        o = SS.static_sconv_res(xs, ws, *same, scs, rs, ob, bwd2=b2)
        o.backward(go)
        outs[b2] = (o.detach(), xs.grad, ws.grad, scs.grad, rs.grad)
    eqs = [torch.equal(a, b) for a, b in zip(outs[2], outs[3])]
    rg = outs[3][4]
    res_ok = eqs[4] or (gdt == torch.bfloat16 and go.dtype == torch.float32 and torch.equal(rg, trunc_bf16(go)))
    bad += not all(eqs[:4]) or not res_ok or rg.dtype != gdt
    print(f"  autograd p3 vs p4 out/dx/dw/dscale/dres equal = {eqs} (dres ok incl. interp trunc: {res_ok})")
with torch.inference_mode():
    o = SS.static_sconv_res(x, w, *same, sc, res, ob, bwd2=3)
print("inference_mode ok", tuple(o.shape), o.dtype)
# compile: the dtype arg must survive aot_eager tracing
f = torch.compile(lambda a, b, c: SS.static_sconv_res(a, b, *same, c, res, ob, bwd2=3), backend="aot_eager")
xs, ws, scs = [t.clone().requires_grad_(True) for t in (x, w, sc)]
f(xs, ws, scs).backward(go)
print("aot_eager ok", xs.grad.shape)
print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad})")
