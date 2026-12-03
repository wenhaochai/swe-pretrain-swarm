"""End-to-end training step of sr-69's 1-pass D=1024 Inkling 2 Mini (nanotb/364 model, sr-69/exp08) with the
attention swapped: sr-69's kernel copy (base) vs sr-72 tile / hyb / hyb+SPLIT_FAR / near+DCT (fourier) / plain FA3.

One model, one Adam optimizer; variants are interleaved in rotated order over E2E_ROUNDS rounds of E2E_STEPS steps
(after E2E_WARM warm-up steps each round), so drift and clock noise hit all variants alike. Before timing, every
variant runs fwd+bwd on the same weights and batch and is compared with base (loss and per-parameter gradient
rel err; fourier and fa3 are different models, so their gap is reported, not checked).

Env: E2E_VARIANTS (comma list; fourier:NEAR:NFREQ), E2E_SEQ (tokens, default 32768), E2E_DOCS (int docs per window
or "mixed"), E2E_CKPT = split | ckpt | none (sr-69 runs split), E2E_STEPS, E2E_WARM, E2E_ROUNDS.
Prints `[e2e2] {...}` json lines; the last one is the summary.
"""
import importlib.util
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
S69 = os.path.join(HERE, "s69")
sys.path.insert(0, S69)
_spec = importlib.util.spec_from_file_location("s69_model", os.path.join(S69, "model.py"))
M = importlib.util.module_from_spec(_spec)
sys.modules["s69_model"] = M
_spec.loader.exec_module(M)
assert M._HAS_TRITON, "sr-69 model did not load its Triton kernels"
sys.modules.pop("inkling_attn_fused")          # sr-69's copy stays bound in M; load sr-72's under the same name
while S69 in sys.path:
    sys.path.remove(S69)
sys.path.insert(0, HERE)
import inkling_attn_fused as IAF               # noqa: E402
import inkling_attn_fourier as IAQ             # noqa: E402

_BASE = M.inkling_attn_fused
_CU = {}


def _fa3_plain(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, *_):
    """Lower bound: plain FA3 varlen with the same masks, no rel bias, no sinks."""
    fa = IAF._fa3_iface()
    key = (doc_start.data_ptr(), doc_start._version, doc_start.numel())
    if key not in _CU:
        _CU.clear()
        cu = torch.unique(torch.cat([doc_start, doc_end])).to(torch.int32)
        _CU[key] = (cu, int((cu[1:] - cu[:-1]).max()))
    cu, mx = _CU[key]
    o = fa.flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, causal=True,
                                  window_size=(window - 1 if is_sliding else -1, 0))
    return o[0] if isinstance(o, tuple) else o


def make_attn(name):
    """name -> attention fn with sr-69's 12-arg signature (the 12th, sr-69's precomputed bounds, is ignored)."""
    if name == "base":
        return _BASE
    if name == "fa3":
        return _fa3_plain
    if name == "baseproj":   # sr-69's exact kernel on the profile near+DCT applies: the model fourier must match
        def h(*a):
            IAQ.FourierCfg.NEAR, IAQ.FourierCfg.NFREQ = 64, 32
            a = list(a)
            a[4] = IAQ.projected_rel_proj(a[4], a[10], a[9], a[8])
            return _BASE(*a)
        return h
    if name.startswith("fourier"):
        parts = name.split(":")
        near = int(parts[1]) if len(parts) > 1 else 64
        nfreq = int(parts[2]) if len(parts) > 2 else 32

        def f(*a):
            IAQ.FourierCfg.NEAR, IAQ.FourierCfg.NFREQ = near, nfreq
            IAF.InklingAttnFused.BIAS_MODE = "hyb"
            return IAQ.inkling_attn_fourier(*a[:11])
        return f
    mode = {"tile": ("tile", False), "hyb": ("hyb", False), "hybsplit": ("hyb", True), "tilesplit": ("tile", True)}[name]

    def g(*a):
        IAF.InklingAttnFused.BIAS_MODE, IAF.InklingAttnFused.SPLIT_FAR = mode
        return IAF.inkling_attn_fused(*a[:11])
    return g


def batch(step, T, docs, vocab, dev, eos):
    """Copy-task window: each doc is a random half and its repeat. docs = int count or 'mixed' (log-normal lengths)."""
    g = torch.Generator().manual_seed(1000 + step)
    if docs == "mixed":
        lens, tot = [], 0
        while tot < T:
            L = int(min(T - tot, max(64, torch.empty(1).log_normal_(8.5, 1.0, generator=g).item())))
            lens.append(L)
            tot += L
    else:
        lens = [T // int(docs)] * int(docs)
        lens[-1] += T - sum(lens)
    ids = []
    for L in lens:
        half = torch.randint(10, vocab - 16, ((L + 1) // 2,), generator=g)
        ids.append(torch.cat([half, half])[:L])
    ids = torch.cat(ids)
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32)
    return ids.to(dev), cu.to(dev), max(lens)


def loss_fn(model, ids, cu, mx):
    h = model.hidden(ids, cu, mx)
    tgt = torch.roll(ids, -1)
    T = ids.numel()
    loss = 0.0
    for i in range(0, T, 8192):
        lg = (h[i:i + 8192] @ model.lm_head.weight.to(h.dtype).t()).float()
        loss = loss + F.cross_entropy(lg, tgt[i:i + 8192], reduction="sum")
    return loss / T


def main():
    dev = torch.device("cuda")
    variants = os.environ.get("E2E_VARIANTS", "base,tile,hyb,hybsplit,fourier,fa3").split(",")
    T = int(os.environ.get("E2E_SEQ", "32768"))
    docs = os.environ.get("E2E_DOCS", "4")
    ckpt = os.environ.get("E2E_CKPT", "split")
    steps, warm, rounds = (int(os.environ.get(k, d)) for k, d in (("E2E_STEPS", "6"), ("E2E_WARM", "2"),
                                                                  ("E2E_ROUNDS", "3")))
    tag = f"T{T}_docs{docs}_{ckpt}"
    c = dict(M.CONFIG, loop_num_passes=1, seq_len=T, checkpoint_loop=ckpt != "none", split_checkpoint_loop=ckpt == "split")
    M.compile_blocks()
    torch.manual_seed(0)
    model = M.Inkling2Mini(c).to(dev)
    model.init_weights(0)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
    attn = {v: make_attn(v) for v in variants}
    eos = c["eos_id"]

    # 1. equivalence on identical weights and batch (no optimizer step)
    ids, cu, mx = batch(0, T, docs, c["vocab"], dev, eos)
    ref, eq = None, {}
    for v in variants:
        try:
            M.inkling_attn_fused = attn[v]
            for _ in range(2):   # second pass: compiled / autotuned
                model.zero_grad(set_to_none=True)
                loss = loss_fn(model, ids, cu, mx)
                loss.backward()
            grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
            if ref is None:
                ref = (loss.item(), grads)
                eq[v] = {"loss": round(loss.item(), 6)}
            else:
                errs = {n: ((g - ref[1][n]).norm() / ref[1][n].norm().clamp_min(1e-30)).item()
                        for n, g in grads.items() if n in ref[1]}
                worst = max(errs, key=errs.get) if errs else None
                eq[v] = {"loss": round(loss.item(), 6), "dloss": round(abs(loss.item() - ref[0]) / abs(ref[0]), 7),
                         "grad_med": round(sorted(errs.values())[len(errs) // 2], 5) if errs else None,
                         "grad_worst": [worst, round(errs[worst], 5)] if worst else None,
                         "n_grads": len(grads), "n_ref": len(ref[1])}
            del grads
        except Exception as e:  # noqa: BLE001
            eq[v] = {"err": f"{type(e).__name__}: {str(e)[:300]}"}
        print("[e2e2] " + json.dumps({"tag": tag, "equiv": v, **eq[v]}), flush=True)
    del ref
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    # 2. step time, rotated order per round
    ok = [v for v in variants if "err" not in eq[v]]
    ts = {v: [] for v in ok}
    peak = {v: 0.0 for v in ok}
    step = 1
    for rd in range(rounds):
        order = ok[rd % len(ok):] + ok[:rd % len(ok)] if rd % 2 == 0 else list(reversed(ok))
        for v in order:
            M.inkling_attn_fused = attn[v]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            try:
                for s in range(warm + steps):
                    ids, cu, mx = batch(step, T, docs, c["vocab"], dev, eos)
                    step += 1
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    loss = loss_fn(model, ids, cu, mx)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    torch.cuda.synchronize()
                    if s >= warm:
                        ts[v].append((time.perf_counter() - t0) * 1e3)
                peak[v] = max(peak[v], torch.cuda.max_memory_allocated() / 2**30)
            except Exception as e:  # noqa: BLE001
                eq[v]["time_err"] = f"{type(e).__name__}: {str(e)[:200]}"
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        print("[e2e2] " + json.dumps({"tag": tag, "round": rd, "loss": round(loss.item(), 4),
                                      "ms": {v: round(sorted(x[-steps:])[len(x[-steps:]) // 2], 1)
                                             for v, x in ts.items() if x}}), flush=True)
    summ = {"tag": tag, "gpu": torch.cuda.get_device_name(dev)}
    for v in ok:
        x = sorted(ts[v])
        if x:
            summ[v] = {"ms": round(x[len(x) // 2], 1), "ms_min": round(x[0], 1), "peak_gb": round(peak[v], 2)}
            if "base" in summ and v != "base":
                summ[v]["speedup"] = round(summ["base"]["ms"] / summ[v]["ms"], 3)
        if "time_err" in eq[v]:
            summ.setdefault(v, {})["time_err"] = eq[v]["time_err"]
    summ["equiv"] = {v: {k: x for k, x in e.items() if k in ("dloss", "grad_med", "grad_worst", "err")}
                     for v, e in eq.items() if v != "base"}
    print("[e2e2] " + json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
