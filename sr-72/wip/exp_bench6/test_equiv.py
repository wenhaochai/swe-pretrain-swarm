"""Equivalence of inkling_attn_fused against inkling_ref.inkling_attn_ref (fp32 reference), fwd + all grads."""
import sys, os, builtins, torch
if os.environ.get("TRITON_INTERPRET") == "1":   # numpy>=2.5: int() of a 1-element 1-d array raises inside the interpreter
    import numpy as np
    import triton.runtime.interpreter as _ti

    class _Int(builtins.int):
        def __new__(cls, x=0, *a):
            if isinstance(x, np.ndarray):
                x = x.reshape(-1)[0]
            return builtins.int(x, *a)
    _ti.int = _Int
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import inkling_ref as IR   # copy of /opt/start/arch/inkling_2_mini/model.py
except ImportError:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("inkling_ref", "/opt/start/arch/inkling_2_mini/model.py")
    IR = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(IR)
from inkling_attn_fused import inkling_attn_fused, InklingAttnFused

# EQUIV_SPLIT=1: lags >= rel_ext through the far-field split (FA3 on CUDA, exact torch reference on CPU)
InklingAttnFused.SPLIT_FAR = os.environ.get("EQUIV_SPLIT", "0") == "1"
# EQUIV_BIAS=mat: dense bias / bias-gradient mode instead of the in-tile bias
InklingAttnFused.BIAS_MODE = os.environ.get("EQUIV_BIAS", "tile")


def case(N, lens, H, KV, HD, REL, sliding, window, dtype, seed=0, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    cuts, pos = [0], 0
    while True:
        for L in lens:
            pos += L
            if pos >= N: break
            cuts.append(pos)
        if pos >= N: break
    cu = torch.tensor(cuts + [N], dtype=torch.int32, device=dev)
    idx = torch.arange(N, dtype=torch.int32, device=dev); seg = torch.searchsorted(cu[1:], idx, right=True)
    ds, de = cu[seg].contiguous(), cu[seg + 1].contiguous()
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).to(dev)
    q, k, v = mk(N, H, HD, sc=0.7), mk(N, KV, HD, sc=0.7), mk(N, KV, HD)
    rs, rp, sk = mk(N, H, 16, sc=0.5), mk(REL, 16, sc=0.5), mk(N, H)
    do = mk(N, H, HD)
    outs = {}
    for name in ("ref", "fused"):
        ins = [t.clone().to(dtype if t.dim() == 3 else torch.float32).requires_grad_() for t in (q, k, v, rs)]
        ins += [rp.clone().requires_grad_(), sk.clone().requires_grad_()]
        if name == "ref":
            o = IR.inkling_attn_ref(*[t.float() for t in ins], cu, sliding, window, REL)
        else:
            o = inkling_attn_fused(*ins, ds, de, sliding, window, REL)
        o.float().backward(do)
        outs[name] = [o.detach().float()] + [t.grad.float() for t in ins]
    names = ["out", "dq", "dk", "dv", "drel", "dP", "dsink"]
    res = {}
    for i, n in enumerate(names):
        a, b = outs["ref"][i], outs["fused"][i]
        res[n] = ((a - b).abs().max() / (a.abs().max() + 1e-12)).item()
    return res


if __name__ == "__main__":
    tol = {torch.float32: 2e-3, torch.bfloat16: 3e-2}
    ok = True
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    dev = "cpu" if interp or not torch.cuda.is_available() else "cuda"
    # the CPU interpreter mis-evaluates bf16 tl.dot (numpy 2.5), so bf16 is checked on GPU only
    for dtype in ((torch.float32,) if dev == "cpu" else (torch.float32, torch.bfloat16)):
        for (N, lens, sl, win, REL) in [(320, [100, 70, 150], True, 96, 64), (320, [100, 70, 150], False, 0, 64),
                                       (300, [300], False, 0, 128), (300, [40, 260], True, 200, 128)]:
            r = case(N, lens, 4, 2, 16, REL, sl, win, dtype, dev=dev)
            worst = max(r.values())
            ok &= worst < tol[dtype]
            print(f"{str(dtype):15s} N={N} lens={lens} sliding={sl} win={win} rel={REL} worst_rel_err={worst:.2e} "
                  + " ".join(f"{k}={v:.1e}" for k, v in r.items()), flush=True)
    if dev == "cuda":   # head dim 64 bf16: the shape where the far-field split uses FA3
        for (N, lens, sl, win, REL) in [(4096, [3000, 1096], False, 0, 512), (4096, [4096], True, 2048, 512),
                                       (4096, [700, 3396], False, 0, 1024)]:
            r = case(N, lens, 12, 4, 64, REL, sl, win, torch.bfloat16, dev=dev)
            worst = max(r.values())
            ok &= worst < tol[torch.bfloat16]
            print(f"{str(torch.bfloat16):15s} N={N} lens={lens} sliding={sl} win={win} rel={REL} worst_rel_err={worst:.2e} "
                  + " ".join(f"{k}={v:.1e}" for k, v in r.items()), flush=True)
    print(("PASS" if ok else "FAIL") + f" split_far={InklingAttnFused.SPLIT_FAR} bias_mode={InklingAttnFused.BIAS_MODE}")
