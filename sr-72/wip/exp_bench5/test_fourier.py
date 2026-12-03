"""Exactness of inkling_attn_fourier against inkling_ref.inkling_attn_ref run with the profile the module applies
(P[:NEAR] exact, P[NEAR:] projected on the DCT basis): output and all six gradients, dP through the projection.
CPU: TRITON_INTERPRET=1, fp32 (the mid/far parts use the dense torch path). CUDA: bf16 with FA3, compared with the
same fp32 reference; the stock bf16 Triton kernel's error against it is printed as the yardstick."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import test_equiv as TE           # applies the interpreter int() patch and imports the reference
from inkling_attn_fourier import inkling_attn_fourier, projected_rel_proj, FourierCfg

IR = TE.IR


def run(N, lens, H, KV, HD, REL, sliding, window, dtype, near, nfreq, dev, seed=0):
    FourierCfg.NEAR, FourierCfg.NFREQ = near, nfreq
    g = torch.Generator().manual_seed(seed)
    cuts, pos = [0], 0
    while pos < N:
        for L in lens:
            pos += L
            if pos >= N:
                break
            cuts.append(pos)
    cu = torch.tensor(cuts + [N], dtype=torch.int32, device=dev)
    idx = torch.arange(N, dtype=torch.int32, device=dev)
    seg = torch.searchsorted(cu[1:], idx, right=True)
    ds, de = cu[seg].contiguous(), cu[seg + 1].contiguous()
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).to(dev)
    q, k, v = mk(N, H, HD, sc=0.7), mk(N, KV, HD, sc=0.7), mk(N, KV, HD)
    rs, rp, sk = mk(N, H, 16, sc=0.5), mk(REL, 16, sc=0.5), mk(N, H)
    do = mk(N, H, HD)
    outs = {}
    for name in ("ref", "fourier", "stock"):
        if name == "stock" and dev == "cpu":
            continue
        ins = [t.clone().to(dtype if t.dim() == 3 else torch.float32).requires_grad_() for t in (q, k, v, rs)]
        ins += [rp.clone().requires_grad_(), sk.clone().requires_grad_()]
        if name == "ref":
            Pp = projected_rel_proj(ins[4], REL, window, sliding)
            o = IR.inkling_attn_ref(*[t.float() for t in ins[:4]], Pp, ins[5], cu, sliding, window, REL)
        elif name == "fourier":
            o = inkling_attn_fourier(*ins, ds, de, sliding, window, REL)
        else:   # bf16 stock kernel on the same projected profile: the bf16 yardstick
            Pp = projected_rel_proj(ins[4], REL, window, sliding)
            o = IR._InklingTritonAttn.apply(*ins[:4], Pp, ins[5], ds, de, sliding, window, REL)
        o.float().backward(do)
        outs[name] = [o.detach().float()] + [t.grad.float() for t in ins]
    names = ["out", "dq", "dk", "dv", "drel", "dP", "dsink"]
    rel = lambda a, b: ((a - b).abs().max() / (a.abs().max() + 1e-12)).item()
    res = {n: rel(outs["ref"][i], outs["fourier"][i]) for i, n in enumerate(names)}
    stock = {n: rel(outs["ref"][i], outs["stock"][i]) for i, n in enumerate(names)} if "stock" in outs else None
    return res, stock


if __name__ == "__main__":
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    dev = "cpu" if interp or not torch.cuda.is_available() else "cuda"
    if dev == "cpu":
        cases = [dict(N=300, lens=[40, 260], H=4, KV=2, HD=16, REL=128, sliding=True, window=128, near=32, nfreq=8),
                 dict(N=300, lens=[300], H=4, KV=2, HD=16, REL=96, sliding=False, window=300, near=32, nfreq=16),
                 dict(N=257, lens=[100, 157], H=4, KV=4, HD=16, REL=128, sliding=True, window=96, near=40, nfreq=8),
                 dict(N=200, lens=[200], H=2, KV=1, HD=16, REL=64, sliding=True, window=64, near=64, nfreq=8)]
        dtype, tol = torch.float32, 2e-5
    else:
        cases = [dict(N=8192, lens=[3000, 5192], H=8, KV=2, HD=64, REL=1024, sliding=True, window=1024, near=64,
                      nfreq=32),
                 dict(N=8192, lens=[8192], H=8, KV=2, HD=64, REL=1024, sliding=False, window=8192, near=64, nfreq=32),
                 dict(N=4096, lens=[1500, 2596], H=4, KV=4, HD=64, REL=1024, sliding=True, window=1024, near=64,
                      nfreq=16)]
        dtype, tol = torch.bfloat16, None
    ok = True
    for c in cases:
        res, stock = run(**c, dtype=dtype, dev=dev)
        worst = max(res.values())
        line = f"[fourier_equiv] {c} worst_rel_err={worst:.2e} " + " ".join(f"{n}={e:.1e}" for n, e in res.items())
        if stock is not None:
            sw = max(stock.values())
            line += f" | stock_bf16 worst={sw:.2e}"
            ok &= worst <= 3 * sw + 1e-3
        else:
            ok &= worst <= tol
        print(line, flush=True)
    print(("PASS" if ok else "FAIL") + " fourier")
