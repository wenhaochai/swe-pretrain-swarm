"""sr-72 group D: op-level H100 timing of data_ref_v2's attention module (base) against sr72_attn_v3 knob sets.

Production shape at N_loc = 32768: H16 KV4 hd64 DR16, REL = window = 1024; a sliding layer and a full layer (band +
FA3 far field). Per case: fwd ms (the whole forward incl. far field and LSE merge), fwd+bwd ms through autograd, the
inference_mode forward, and one profiled fwd+bwd split into kernel families (fwd / dq / dkv / fa3 / other). Every case
is checked against base on the same inputs (max rel err over out and all grads), so a fast but wrong config shows up.

Env: OP_DOCS = mixed | int, OP_LAYER = sliding | full, OP_CASES ("|"-separated `name` or `name:k=v;k=v`, name in
base | v3). Prints `[op] {...}` json lines.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ref2"))
import model as RM                       # noqa: E402,F401  sets base BIAS_MODE = "hyb" as data_ref_v2 runs it
import inkling_attn_fused as B           # noqa: E402
sys.path.insert(0, HERE)
import sr72_attn_v3 as V3                # noqa: E402

KNOBS = ("FWD_TILE", "DQ_TILE", "DKV_TILE", "BWD_TILE", "DP_MODE", "MASK_SPLIT", "BIAS_MODE", "SPLIT_FAR", "N_SLOTS",
         "FAR_ADD_FP32", "NOBIAS")
DEFAULTS = {mod: {k: getattr(mod.InklingAttnFused, k) for k in KNOBS if hasattr(mod.InklingAttnFused, k)}
            for mod in (B, V3)}


def use(case):
    name, _, kn = case.partition(":")
    mod = B if name.startswith("base") else V3
    for k, v in DEFAULTS[mod].items():
        setattr(mod.InklingAttnFused, k, v)
    for kv in filter(None, kn.split(";")):
        k, v = kv.split("=")
        setattr(mod.InklingAttnFused, k, eval(v))   # noqa: S307  knob literals from the job table
    return mod


def med_ms(fn, reps=10, warm=3):
    for _ in range(warm):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in ev)
    return round(ts[len(ts) // 2], 3)


def make_docs(N, docs, dev):
    g = torch.Generator().manual_seed(7)
    if docs == "mixed":
        lens, tot = [], 0
        while tot < N:
            L = int(min(N - tot, max(64, torch.empty(1).log_normal_(8.5, 1.0, generator=g).item())))
            lens.append(L)
            tot += L
    else:
        lens = [N // int(docs)] * int(docs)
        lens[-1] += N - sum(lens)
    cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device=dev)
    idx = torch.arange(N, dtype=torch.int32, device=dev)
    seg = torch.searchsorted(cu[1:], idx, right=True)
    return cu, cu[seg].contiguous(), cu[seg + 1].contiguous(), max(lens)


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def main():
    dev = torch.device("cuda")
    N, H, KV, HD, DR, REL, W = 32768, 16, 4, 64, 16, 1024, 1024
    docs = os.environ.get("OP_DOCS", "mixed")
    sliding = os.environ.get("OP_LAYER", "sliding") == "sliding"
    cases = os.environ.get("OP_CASES", "base|v3").split("|")
    cu, ds, de, mx = make_docs(N, docs, dev)
    g = torch.Generator(device=dev).manual_seed(0)
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g, device=dev) * sc)
    q, k, v = mk(N, H, HD, sc=0.7).bfloat16(), mk(N, KV, HD, sc=0.7).bfloat16(), mk(N, KV, HD).bfloat16()
    r, P, sk = mk(N, H, DR, sc=0.5).bfloat16(), mk(REL, DR, sc=0.05), mk(N, H)
    do = mk(N, H, HD).bfloat16()
    tag = f"N{N}_docs{docs}_{'sliding' if sliding else 'full'}"

    fa = B._fa3_iface()
    if fa is not None:   # lower bound: plain FA3 varlen with the same masks, no bias, no sinks (not the same math)
        wl = W - 1 if sliding else -1

        def fa_f():
            return fa.flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, causal=True, window_size=(wl, 0))

        def fa_fb():
            xs = [t.detach().requires_grad_() for t in (q, k, v)]
            o = fa.flash_attn_varlen_func(*xs, cu, cu, mx, mx, causal=True, window_size=(wl, 0))
            (o[0] if isinstance(o, tuple) else o).backward(do)
        try:
            print("[op] " + json.dumps({"tag": tag, "case": "fa3_nobias", "fwd": med_ms(fa_f),
                                        "fb": med_ms(fa_fb, reps=6)}), flush=True)
        except Exception as e:  # noqa: BLE001
            print("[op] " + json.dumps({"tag": tag, "case": "fa3_nobias", "err": f"{type(e).__name__}: {str(e)[:200]}"}),
                  flush=True)

    ref = None
    for case in cases:
        res = {"tag": tag, "case": case}
        try:
            mod = use(case)

            def fb():
                xs = [t.detach().requires_grad_() for t in (q, k, v, r, P, sk)]
                o = mod.inkling_attn_fused(*xs, ds, de, sliding, W, REL)
                o.backward(do)
                return [o] + [x.grad for x in xs]
            outs = fb()
            if ref is None:
                ref = [t.detach().clone() for t in outs]
            else:
                res["err_base"] = float(f"{max(rel(a, b) for a, b in zip(outs, ref)):.2e}")
            del outs
            res["fwd"] = med_ms(lambda: mod._attn_fwd(q, k, v, r, P, sk, ds, de, sliding, W, REL))
            res["fb"] = med_ms(fb, reps=6)
            with torch.inference_mode():
                res["infer"] = med_ms(lambda: mod.inkling_attn_fused(q, k, v, r, P, sk, ds, de, sliding, W, REL))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
                fb()
                torch.cuda.synchronize()
            fam = {}
            for e in p.key_averages():
                nm = e.key
                key = ("fwd" if "_fwd_kernel" in nm else "dq" if "_bwd_dq_kernel" in nm else
                       "dkv" if "_bwd_dkv_kernel" in nm else "fa3" if "flash" in nm.lower() else "other")
                fam[key] = fam.get(key, 0.0) + getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)) / 1e3
            res["prof"] = {kk: round(x, 2) for kk, x in sorted(fam.items())}
        except Exception as e:  # noqa: BLE001
            res["err"] = f"{type(e).__name__}: {str(e)[:200]}"
        print("[op] " + json.dumps(res), flush=True)
        torch.cuda.empty_cache()
    use("base")
    use("v3")


if __name__ == "__main__":
    main()
