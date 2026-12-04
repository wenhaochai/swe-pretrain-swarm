"""Equality of sr72_attn_v3 against data_ref_v2's inkling_attn_fused (base) and the fp32 torch reference, fwd + all grads.

python3 test_v3.py [ref_dir]      (TRITON_INTERPRET=1 on CPU: fp32 only; on CUDA also bf16 at head dim 64)
Sliding and full layers (full = band + far field: FA3 on CUDA, exact torch on CPU), BIAS_MODE tile and hyb, a grid of
tiles / DP_MODE / MASK_SPLIT, and the forward under torch.inference_mode (through both entry points).
"""
import builtins
import itertools
import os
import sys

import torch

if os.environ.get("TRITON_INTERPRET") == "1":   # numpy>=2.5: int() of a 1-element 1-d array raises inside the interpreter
    import numpy as np
    import triton.runtime.interpreter as _ti

    class _Int(builtins.int):
        def __new__(cls, x=0, *a):
            if isinstance(x, np.ndarray):
                x = x.reshape(-1)[0]
            return builtins.int(x, *a)
    _ti.int = _Int

HERE = os.path.dirname(os.path.abspath(__file__))
REF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ref2")
sys.path.insert(0, REF)
import model as RM                      # noqa: E402  data_ref_v2 model.py (sets base BIAS_MODE = "hyb")
import inkling_attn_fused as B          # noqa: E402
sys.path.insert(0, HERE)
import sr72_attn_v3 as V3               # noqa: E402


def make(N, lens, H, KV, HD, REL, seed, dev):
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
    ins = [mk(N, H, HD, sc=0.7), mk(N, KV, HD, sc=0.7), mk(N, KV, HD), mk(N, H, 16, sc=0.5), mk(REL, 16, sc=0.5),
           mk(N, H)]
    return cu, ds, de, ins, mk(N, H, HD)


def run(fn, ins, do, dtype):
    xs = [t.clone().to(dtype if t.dim() == 3 else torch.float32).requires_grad_() for t in ins]
    o = fn(xs)
    o.float().backward(do)
    return [o.detach().float()] + [t.grad.float() for t in xs]


NAMES = ["out", "dq", "dk", "dv", "drel", "dP", "dsink"]


def rel_err(a, b):
    return {n: ((x - y).abs().max() / (x.abs().max() + 1e-12)).item() for n, x, y in zip(NAMES, a, b)}


def main():
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    dev = "cpu" if interp or not torch.cuda.is_available() else "cuda"
    A = V3.InklingAttnFused
    ok = True
    # (N, doc lens, sliding, window, REL); full layers (sliding False) take the far-field split when N > REL
    shapes = [(320, [100, 70, 150], True, 96, 64), (320, [100, 70, 150], False, 0, 64), (300, [40, 260], True, 200, 128),
              (256, [256], True, 64, 256), (300, [300], False, 0, 128)]
    if dev == "cuda":
        dtypes, HD = (torch.float32, torch.bfloat16), 64
        shapes += [(4096, [3000, 1096], True, 1024, 1024), (4096, [700, 3396], False, 0, 1024),
                   (8192, [8192], False, 0, 1024)]
    else:
        dtypes, HD = (torch.float32,), 16
    knobs = list(itertools.product(["tile", "hyb"],
                                   [(64, 64, 8, 2), (32, 32, 4, 2)],                      # FWD_TILE
                                   [(32, 32, 4, 2, 0), (32, 32, 4, 2, 1), (32, 64, 8, 2, 0)],   # DQ_TILE + DP_MODE (64x64: no sm_90 compile)
                                   [(32, 64, 8, 2), (64, 32, 4, 2)],                      # DKV_TILE
                                   [1, 0]))                                               # MASK_SPLIT
    if os.environ.get("TEST_V3_QUICK") == "1":
        shapes, knobs = shapes[:2], knobs[:1] + knobs[-1:]
    elif interp:   # the interpreter is slow: a diagonal of the knob grid
        knobs = [knobs[5], knobs[7], knobs[13], knobs[18], knobs[26], knobs[-1]]   # [5] = production defaults
    tol = {torch.float32: 2e-3, torch.bfloat16: 3e-2}
    for dtype in dtypes:
        for (N, lens, sl, win, REL) in shapes:
            if not sl:
                win = N
            cu, ds, de, ins, do = make(N, lens, 4, 2, HD, REL, 0, dev)
            ref = run(lambda x: RM.inkling_attn_ref(*[t.float() for t in x], cu, sl, win, REL), ins, do, dtype)
            base = run(lambda x: B.inkling_attn_fused(*x, ds, de, sl, win, REL), ins, do, dtype)
            e1 = rel_err(ref, base)
            worst_b = max(e1.values())
            for (bm, ft, dqt, dkt, ms) in knobs:
                A.BIAS_MODE, A.FWD_TILE, A.DQ_TILE, A.DP_MODE, A.DKV_TILE, A.MASK_SPLIT = bm, ft, dqt[:4], dqt[4], dkt, ms
                v3 = run(lambda x: V3.inkling_attn_fused(*x, ds, de, sl, win, REL), ins, do, dtype)
                e2, e21 = rel_err(ref, v3), rel_err(base, v3)
                worst = max(e2.values())
                good = worst < max(tol[dtype], 2 * worst_b)
                ok &= good
                print(f"[test_v3] {'ok ' if good else 'BAD'} {str(dtype)[6:]} N={N} lens={lens} sl={sl} win={win} rel={REL} "
                      f"{bm} fwd={ft[:2]} dq={dqt[:2]}dp{dqt[4]} dkv={dkt[:2]} ms={ms} ref:v3={worst:.1e} "
                      f"ref:base={worst_b:.1e} base:v3={max(e21.values()):.1e} " +
                      " ".join(f"{k}={v:.0e}" for k, v in e2.items()), flush=True)
            # scorer path: forward under inference_mode through both entry points, no autograd state kept
            A.BIAS_MODE, A.FWD_TILE, A.DQ_TILE, A.DP_MODE, A.DKV_TILE, A.MASK_SPLIT = \
                "tile", (64, 64, 8, 2), (32, 32, 4, 2), 1, (32, 64, 8, 2), 0
            with torch.inference_mode():
                x = [t.to(dtype if t.dim() == 3 else torch.float32) for t in ins]
                o1 = V3.inkling_attn_fused(*x, ds, de, sl, win, REL).float()
                o2 = V3.InklingAttnFused.apply(*x, ds, de, sl, win, REL).float()
            e = max(((o - ref[0]).abs().max() / ref[0].abs().max()).item() for o in (o1, o2))
            good = e < tol[dtype]
            ok &= good
            print(f"[test_v3] {'ok ' if good else 'BAD'} inference_mode fwd N={N} sl={sl} err={e:.1e}", flush=True)
    print("[test_v3] " + ("PASS" if ok else "FAIL"), flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
