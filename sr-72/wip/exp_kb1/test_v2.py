"""Equality of sr72_attn_v2 against data_ref's inkling_attn_fused (v1) and the fp32 torch reference, fwd + all grads.

python3 test_v2.py [ref_dir]      (TRITON_INTERPRET=1 on CPU: fp32 only; on CUDA also bf16 at head dim 64)
"""
import builtins
import importlib.util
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
REF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ref")
sys.path.insert(0, REF)
import model as RM                      # noqa: E402  data_ref model.py (imports data_ref's inkling_attn_fused = v1)
import inkling_attn_fused as V1         # noqa: E402
sys.path.insert(0, HERE)
import sr72_attn_v2 as V2               # noqa: E402
import inkling_split_band as SB1        # noqa: E402
import sr72_split_band as SB2           # noqa: E402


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
    A = V2.InklingAttnFused
    ok = True
    shapes = [(320, [100, 70, 150], True, 96, 64), (320, [100, 70, 150], False, 0, 64), (300, [300], False, 0, 128),
              (300, [40, 260], True, 200, 128), (256, [256], True, 64, 256)]
    if dev == "cuda":
        dtypes, HD = (torch.float32, torch.bfloat16), 64
        shapes += [(4096, [3000, 1096], True, 1024, 1024), (4096, [700, 3396], False, 0, 1024)]
    else:
        dtypes, HD = (torch.float32,), 16
    knobs = list(itertools.product([(64, 64, 8, 2), (32, 32, 4, 2)],                      # FWD_TILE
                                   [(64, 64, 8, 2, 1), (32, 32, 4, 2, 1), (32, 64, 8, 2, 0)],   # DQ_TILE + DP_MODE
                                   [(32, 64, 8, 2), (64, 32, 4, 2)],                      # DKV_TILE
                                   [1, 0]))                                               # MASK_SPLIT
    if os.environ.get("TEST_V2_QUICK") == "1":
        shapes, knobs = shapes[:1], knobs[:1]
    elif interp:   # the interpreter is slow: a diagonal of the knob grid
        knobs = [knobs[0], knobs[3], knobs[6 + 1], knobs[10], knobs[-1]]
    tol = {torch.float32: 2e-3, torch.bfloat16: 3e-2}
    for dtype in dtypes:
        for (N, lens, sl, win, REL) in shapes:
            cu, ds, de, ins, do = make(N, lens, 4, 2, HD, REL, 0, dev)
            ref = run(lambda x: RM.inkling_attn_ref(*[t.float() for t in x], cu, sl, win, REL), ins, do, dtype)
            v1 = run(lambda x: V1.inkling_attn_fused(*x, ds, de, sl, win, REL), ins, do, dtype)
            e1 = rel_err(ref, v1)
            worst_v1 = max(e1.values())
            for (ft, dqt, dkt, ms) in knobs:
                A.FWD_TILE, A.DQ_TILE, A.DP_MODE, A.DKV_TILE, A.MASK_SPLIT = ft, dqt[:4], dqt[4], dkt, ms
                v2 = run(lambda x: V2.inkling_attn_fused(*x, ds, de, sl, win, REL), ins, do, dtype)
                e2, e21 = rel_err(ref, v2), rel_err(v1, v2)
                worst = max(e2.values())
                # v2 may not be worse than v1 against the fp32 reference by more than the tolerance
                good = worst < max(tol[dtype], 2 * worst_v1)
                ok &= good
                print(f"[test_v2] {'ok ' if good else 'BAD'} {str(dtype)[6:]} N={N} lens={lens} sl={sl} win={win} rel={REL} "
                      f"fwd={ft[:2]} dq={dqt[:2]}dp{dqt[4]} dkv={dkt[:2]} ms={ms} ref:v2={worst:.1e} ref:v1={worst_v1:.1e} "
                      f"v1:v2={max(e21.values()):.1e} " + " ".join(f"{k}={v:.0e}" for k, v in e2.items()), flush=True)
            # scorer path: forward under inference_mode, no autograd state kept
            A.FWD_TILE, A.DQ_TILE, A.DP_MODE, A.DKV_TILE, A.MASK_SPLIT = (64, 64, 8, 2), (64, 64, 8, 2), 1, (32, 64, 8, 2), 1
            with torch.inference_mode():
                x = [t.to(dtype if t.dim() == 3 else torch.float32) for t in ins]
                oi = V2.inkling_attn_fused(*x, ds, de, sl, win, REL).float()
            e = ((oi - ref[0]).abs().max() / ref[0].abs().max()).item()
            good = e < tol[dtype]
            ok &= good
            print(f"[test_v2] {'ok ' if good else 'BAD'} inference_mode fwd N={N} sl={sl} err={e:.1e}", flush=True)
    # full layers: split band (near = sliding kernels, far = FA3 on CUDA / exact torch on CPU) vs the full reference
    for (N, lens, W, REL) in ([(320, [100, 70, 150], 96, 64), (300, [300], 128, 128)] if dev == "cpu" else
                              [(4096, [3000, 1096], 1024, 1024), (8192, [8192], 1024, 1024)]):
        dtype = dtypes[-1]
        cu, ds, de, ins, do = make(N, lens, 4, 2, HD, REL, 1, dev)
        meta = SB1.build_far_meta(doc_start=ds, doc_end=de, cu_seqlens=cu, n_tokens=N, split_w=W, max_seqlen=max(lens),
                                  max_ctx=N, far_rel_ranks=0, kv_heads=2, hd=HD, act_dtype=dtype)
        ref = run(lambda x: RM.inkling_attn_ref(*[t.float() for t in x], cu, False, W, REL), ins, do, dtype)
        sb = [run(lambda x: S.split_band_full_attn(*x[:6], None, None, 30.0, ds, de, None, meta, W, REL), ins, do,
                  dtype) for S in (SB1, SB2)]
        e1, e2, e12 = max(rel_err(ref, sb[0]).values()), max(rel_err(ref, sb[1]).values()), max(rel_err(*sb).values())
        good = e2 < max(tol[dtype], 2 * e1)
        ok &= good
        print(f"[test_v2] {'ok ' if good else 'BAD'} split_band {str(dtype)[6:]} N={N} lens={lens} W={W} rel={REL} "
              f"ref:v2={e2:.1e} ref:v1={e1:.1e} v1:v2={e12:.1e} far={meta.has_far}", flush=True)
        with torch.inference_mode():
            x = [t.to(dtype if t.dim() == 3 else torch.float32) for t in ins]
            oi = SB2.split_band_full_attn(*x[:6], None, None, 30.0, ds, de, None, meta, W, REL).float()
        e = ((oi - ref[0]).abs().max() / ref[0].abs().max()).item()
        ok &= e < tol[dtype]
        print(f"[test_v2] {'ok ' if e < tol[dtype] else 'BAD'} split_band inference_mode fwd N={N} err={e:.1e}", flush=True)
    print("[test_v2] " + ("PASS" if ok else "FAIL"), flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
