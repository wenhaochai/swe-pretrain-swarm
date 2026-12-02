"""End-to-end Inkling 2 Mini training step: stock `_InklingTritonAttn` vs `inkling_attn_fused`, one GPU, equal steps.

Each run builds the model from the same seed and trains it with Adam on the same synthetic copy-task batches (every
doc is a random half followed by its exact repeat, so the loss can only fall through attention). Runs alternate
A B A B (stock, fused, stock, fused) on the same GPU; stock-vs-stock is the run-to-run timing and loss noise.
Prints `[e2e] {...}` json lines: median step ms (fwd+bwd+Adam, steps after warm-up), peak GB, loss trace.

Env: E2E_CFG = d512 | d1024, E2E_STEPS (default 12), E2E_BWD_TILE = e.g. "32,32,4,2" (fused bwd tile override),
E2E_SEQ (tokens per step, default 32768), E2E_DOCS (docs per window, default 4), E2E_SPLIT=1 (fused uses the
far-field split, InklingAttnFused.SPLIT_FAR), E2E_BIAS = tile | mat | hyb (InklingAttnFused.BIAS_MODE),
E2E_PASSES (loop passes, default the config's), E2E_ATTN=fourier (the "fused" runs use inkling_attn_fourier with
E2E_NEAR / E2E_NFREQ; that is a different bias model, so its loss gap is not an equivalence check).
"""
import json, os, sys, time
import torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import inkling_ref as IR
except ImportError:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("inkling_ref", "/opt/start/arch/inkling_2_mini/model.py")
    IR = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(IR)
import inkling_attn_fused as IAF

_STOCK = IR._InklingTritonAttn


class _Fused:
    apply = staticmethod(IAF.inkling_attn_fused)


if os.environ.get("E2E_ATTN") == "fourier":   # near band + DCT mid band on FA3 (a different, opt-in bias model)
    import inkling_attn_fourier as IAQ
    _Fused.apply = staticmethod(IAQ.inkling_attn_fourier)
    IAQ.FourierCfg.NFREQ = int(os.environ.get("E2E_NFREQ", IAQ.FourierCfg.NFREQ))
    IAQ.FourierCfg.NEAR = int(os.environ.get("E2E_NEAR", IAQ.FourierCfg.NEAR))


CFGS = {
    "d512": dict(),
    "d1024": dict(hidden=1024, inter=1344, heads=16, kv_heads=4),
}


def batch(step, T, n_docs, vocab, dev):
    g = torch.Generator().manual_seed(1000 + step)
    L = T // n_docs
    half = torch.randint(10, vocab, (n_docs, L // 2), generator=g)
    ids = torch.cat([half, half], 1).flatten()
    cu = torch.arange(0, T + 1, L, dtype=torch.int32)
    return ids.to(dev), cu.to(dev)


def run(mode, cfg_name, steps, T, n_docs, dev, warm=3):
    c = dict(IR.CONFIG, vocab=4096, seq_len=T, **CFGS[cfg_name])
    if os.environ.get("E2E_PASSES"):   # e.g. 1 = the 1-pass trunk (cross-pass message params then get no grad)
        c["loop_num_passes"] = int(os.environ["E2E_PASSES"])
    IR._InklingTritonAttn = _STOCK if mode == "stock" else _Fused
    torch.manual_seed(0)
    model = IR.Inkling2Mini(c).to(dev)
    model.init_weights(0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, fused=True)
    losses, ts = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps + warm):
        ids, cu = batch(step, T, n_docs, c["vocab"], dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        h = model.hidden(ids, cu, T // n_docs)
        tgt = torch.roll(ids, -1)
        loss = 0.0
        for i in range(0, T, 8192):
            lg = (h[i:i + 8192] @ model.lm_head.weight.to(h.dtype).t()).float()
            loss = loss + F.cross_entropy(lg, tgt[i:i + 8192], reduction="sum")
        loss = loss / T
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if step >= warm:
            ts.append((time.perf_counter() - t0) * 1e3)
        losses.append(round(loss.item(), 5))
    IR._InklingTritonAttn = _STOCK
    ts.sort()
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, opt
    torch.cuda.empty_cache()
    return dict(step_ms=round(ts[len(ts) // 2], 1), step_ms_min=round(ts[0], 1), peak_gb=round(peak, 2), losses=losses)


if __name__ == "__main__":
    dev = torch.device("cuda")
    cfg = os.environ.get("E2E_CFG", "d512")
    steps = int(os.environ.get("E2E_STEPS", "12"))
    T = int(os.environ.get("E2E_SEQ", "32768"))
    n_docs = int(os.environ.get("E2E_DOCS", "4"))
    tile = os.environ.get("E2E_BWD_TILE")
    if tile:
        IAF.InklingAttnFused.BWD_TILE = tuple(int(x) for x in tile.split(","))
    if os.environ.get("E2E_SPLIT", "0") == "1":
        IAF.InklingAttnFused.SPLIT_FAR = True
    IAF.InklingAttnFused.BIAS_MODE = os.environ.get("E2E_BIAS", "tile")
    tag = f"{cfg}_T{T}_docs{n_docs}" + (f"_bwd{tile.replace(',', 'x')}" if tile else "") + \
        ("_split" if IAF.InklingAttnFused.SPLIT_FAR else "") + f"_{IAF.InklingAttnFused.BIAS_MODE}" + \
        (f"_p{os.environ['E2E_PASSES']}" if os.environ.get("E2E_PASSES") else "") + \
        (f"_fourier{IAQ.FourierCfg.NEAR}x{IAQ.FourierCfg.NFREQ}" if os.environ.get("E2E_ATTN") == "fourier" else "")
    if os.environ.get("E2E_COMPILE", "1") == "1":
        IR.compile_blocks()
    res = {}
    for i, mode in enumerate(("stock", "fused", "stock", "fused")):
        try:
            res[f"{mode}{i // 2}"] = run(mode, cfg, steps, T, n_docs, dev)
        except Exception as e:  # noqa: BLE001
            res[f"{mode}{i // 2}"] = f"ERR {type(e).__name__}: {str(e)[:200]}"
            torch.cuda.empty_cache()
        r = res[f"{mode}{i // 2}"]
        print("[e2e] " + json.dumps({"tag": tag, "run": f"{mode}{i // 2}",
                                     **({k: v for k, v in r.items() if k != "losses"} if isinstance(r, dict) else {"err": r})}),
              flush=True)
    ok = [k for k, v in res.items() if isinstance(v, dict)]
    summ = {"tag": tag}
    for m in ("stock", "fused"):
        ms = [res[k]["step_ms"] for k in ok if k.startswith(m)]
        if ms:
            summ[f"{m}_ms"] = min(ms)
            summ[f"{m}_peak_gb"] = max(res[k]["peak_gb"] for k in ok if k.startswith(m))
    if "stock_ms" in summ and "fused_ms" in summ:
        summ["speedup"] = round(summ["stock_ms"] / summ["fused_ms"], 3)

    def gap(a, b):
        return round(max(abs(x - y) / abs(x) for x, y in zip(res[a]["losses"], res[b]["losses"])), 6)
    for a, b in (("stock0", "stock1"), ("stock0", "fused0"), ("stock0", "fused1"), ("fused0", "fused1")):
        if a in ok and b in ok:
            summ[f"lossgap_{a}_{b}"] = gap(a, b)
    if "stock0" in ok and "fused0" in ok:
        summ["loss_first_last"] = {k: [res[k]["losses"][0], res[k]["losses"][-1]] for k in ("stock0", "fused0")}
    print("[e2e] " + json.dumps(summ), flush=True)
