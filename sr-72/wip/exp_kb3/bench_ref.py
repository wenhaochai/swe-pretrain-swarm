"""sr-72 group D: end-to-end step time of the data_ref_v2 trunk (/opt/start/data_ref since 2026-12-03 16:25 UTC) with
its attention module (base) vs sr72_attn_v3 (same math), on one H100 at the production per-GPU shape (N_loc = 32768).

The model, optimizer, CE kernel and patches are built exactly as data_ref's train.py preflight does (its own parse()
defaults; inkling_sconv / inkling_static_sconv / inkling_ckpt patches; compile_blocks). Variants swap the attention
module bound in model.py (M.inkling_attn_fused, M._InklingTritonAttn; inkling_attnres_v2 calls the latter):
  base   data_ref_v2's inkling_attn_fused as shipped (BIAS_MODE "hyb")   baseb  the same again (run-to-run noise floor)
  base:<knob>=<val>;...  base with overrides         v3  sr72_attn_v3 defaults      v3:<knob>=<val>;...  overrides
1. equality on identical weights and batch: loss and per-parameter gradient rel err vs base (baseb gives the floor),
   and the inference_mode hidden states (the scorer's path) vs base;
2. fwd+bwd ms per step (no optimizer step: world=1 Muon is not the 8-GPU step), rotated order over rounds;
   inference_mode forward ms per window; one torch.profiler step per variant (attention kernels' CUDA ms).

Env: KB_VARIANTS ("|"-separated), KB_SEQ (window, default 32768), KB_NWIN (windows per step, default 1), KB_DOCS (mixed | int),
KB_CKPT (none | split), KB_STEPS, KB_WARM, KB_ROUNDS. Prints `[kb] {...}` json lines; the last one is the summary.
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "ref2")
sys.path.insert(0, REF)
sys.argv = [sys.argv[0], "--data", "/nonexistent", "--out", "/tmp/kb_unused"]
import ref_train as TR                   # noqa: E402  data_ref_v2 train.py (imports its model.py as `model`)
M = TR.M
CK = TR.CK
OZ = TR.OZ
import inkling_attn_fused as B           # noqa: E402  the module model.py imported (BIAS_MODE set to "hyb" there)
sys.path.insert(0, HERE)
import sr72_attn_v3 as V3                # noqa: E402

KNOBS = ("FWD_TILE", "DQ_TILE", "DKV_TILE", "BWD_TILE", "DP_MODE", "MASK_SPLIT", "BIAS_MODE", "SPLIT_FAR", "N_SLOTS",
         "FAR_ADD_FP32")
DEFAULTS = {mod: {k: getattr(mod.InklingAttnFused, k) for k in KNOBS if hasattr(mod.InklingAttnFused, k)}
            for mod in (B, V3)}


def use(variant):
    name, _, kn = variant.partition(":")
    mod = B if name.startswith("base") else V3
    M.inkling_attn_fused, M._InklingTritonAttn = mod, mod.InklingAttnFused
    for k, v in DEFAULTS[mod].items():
        setattr(mod.InklingAttnFused, k, v)
    for kv in filter(None, kn.split(";")):
        k, v = kv.split("=")
        setattr(mod.InklingAttnFused, k, eval(v))   # noqa: S307  bench knob literals from this file's job table


def batch(step, T, nwin, docs, vocab, dev):
    """nwin windows of T tokens; each doc is a random half and its repeat. docs = int per window or 'mixed'."""
    g = torch.Generator().manual_seed(1000 + step)
    ids, cuts, base, mx = [], [0], 0, 0
    for _ in range(nwin):
        if docs == "mixed":
            lens, tot = [], 0
            while tot < T:
                L = int(min(T - tot, max(64, torch.empty(1).log_normal_(8.5, 1.0, generator=g).item())))
                lens.append(L)
                tot += L
        else:
            lens = [T // int(docs)] * int(docs)
            lens[-1] += T - sum(lens)
        for L in lens:
            half = torch.randint(10, vocab - 16, ((L + 1) // 2,), generator=g)
            ids.append(torch.cat([half, half])[:L])
            base += L
            cuts.append(base)
            mx = max(mx, L)
    return torch.cat(ids).to(dev), torch.tensor(cuts, dtype=torch.int32, device=dev), mx


def main():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    variants = os.environ.get("KB_VARIANTS", "base|baseb|v3").split("|")
    T = int(os.environ.get("KB_SEQ", "32768"))
    nwin = int(os.environ.get("KB_NWIN", "1"))
    docs = os.environ.get("KB_DOCS", "mixed")
    ckpt = os.environ.get("KB_CKPT", "none")
    steps, warm, rounds = (int(os.environ.get(k, d)) for k, d in (("KB_STEPS", "5"), ("KB_WARM", "2"),
                                                                  ("KB_ROUNDS", "3")))
    args = TR.parse()
    tag = f"T{T}x{nwin}_docs{docs}_{ckpt}"
    if TR.inkling_sconv is not None:
        TR.inkling_sconv.patch(M)
    if TR.inkling_static_sconv is not None:
        TR.inkling_static_sconv.patch(M)
    if bool(args.split_checkpoint_loop) and TR.inkling_ckpt is not None:
        TR.inkling_ckpt.patch(M)
    M.compile_blocks()
    OZ.compile_optim_helpers()
    V = int(args.target_vocab)
    if not args.smem_ce:
        CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), V)] = None
    CK.verify_dense_bf16_ce(V, int(args.hidden), dev)
    mcfg = dict(
        M.CONFIG, vocab=V, layers=int(args.layers), hidden=int(args.hidden), inter=int(args.mlp_dim),
        heads=int(args.heads), kv_heads=int(args.kv_heads), head_dim=int(args.head_dim), seq_len=T,
        sliding_window_size=int(args.sliding_window), d_rel=int(args.d_rel), rel_extent=int(args.rel_extent),
        sconv_kernel_size=int(args.sconv_kernel), loop_start=max(0, min(int(args.layers), int(args.loop_start))),
        loop_end=max(0, min(int(args.layers), int(args.loop_end))), loop_num_passes=int(args.loop_passes),
        n_layers_per_attn_res_block=int(args.attn_res_block), loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=ckpt != "none", full_attn_every=int(args.full_attn_every),
        full_attn_offset=int(args.full_attn_offset), use_split_band=bool(args.use_split_band),
        use_smear=bool(args.use_smear), indep_head=bool(args.indep_head), sublayer_scale=bool(args.sublayer_scale),
        attn_out_scale_init=float(args.attn_out_scale_init), mlp_out_scale_init=float(args.mlp_out_scale_init),
        emb_drop=float(args.emb_drop),
    )
    model = M.Inkling2Mini(mcfg).to(dev)
    model.init_weights(int(args.seed))
    if int(args.use_in_surface) or int(args.use_surf_head):
        surf = torch.arange(V, device=dev, dtype=torch.long).unsqueeze(1).repeat(1, 4)
        if int(args.use_in_surface):
            model.surface_rows = surf
        if int(args.use_surf_head):
            model.head_surface_rows = surf
    opt = OZ.ShardedInklingMuonH(model, rank=0, world=1, horizon_b2=bool(args.horizon_b2), mom_warm_steps=200,
                                 emb_wd=float(args.emb_wd), muon_wd=float(args.muon_wd), head_wd=float(args.head_wd),
                                 head_row_eq=float(args.head_row_eq))
    opt.warmup_compiled_helpers()
    Ntok = T * nwin
    ce_ws = CK.DenseBF16CEWorkspace(chunk=min(int(args.ce_chunk), Ntok), vocab=V, hidden=int(args.hidden), device=dev,
                                    world=1, surf_rows=model.head_surface_rows)
    print("[kb] " + json.dumps({"tag": tag, "cfg": {k: mcfg[k] for k in ("layers", "hidden", "heads", "kv_heads",
                                                                          "sliding_window_size", "rel_extent",
                                                                          "full_attn_every", "full_attn_offset",
                                                                          "loop_num_passes", "use_split_band")}}),
          flush=True)

    def fwd_bwd(ids, cu, mx):
        opt.zero_grads()
        h = model.hidden(ids, cu, mx)
        tgt = torch.roll(ids, -1)
        wt = torch.ones(Ntok, device=dev, dtype=torch.float32)
        am = torch.zeros(Ntok, device=dev, dtype=torch.float32)
        hw = []
        as_ = [torch.zeros((), dtype=torch.float32, device=dev), torch.zeros((), dtype=torch.float32, device=dev)]
        loss = CK.FusedDenseBF16CE.apply(h, opt.head_act, tgt, wt, am, wt.sum(), None, 1.0, ce_ws, opt.g_head_sh, hw,
                                         as_, None, 0.0, True, float(args.z_loss))
        loss.backward()
        return loss

    # 1. equality on identical weights and batch
    ids, cu, mx = batch(0, T, nwin, docs, min(V, 4096), dev)
    ref, ref_h, eq = None, None, {}
    for v in variants:
        try:
            use(v)
            model.train()
            for _ in range(2):
                loss = fwd_bwd(ids, cu, mx)
            grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
            grads["<head>"] = opt.g_head_sh.detach().float().clone()
            model.eval()
            with torch.inference_mode():
                h_inf = model.hidden(ids, cu, mx).float()
            model.train()
            if ref is None:
                ref, ref_h = (loss.item(), grads), h_inf
                eq[v] = {"loss": round(loss.item(), 6)}
            else:
                errs = {n: ((g - ref[1][n]).norm() / ref[1][n].norm().clamp_min(1e-30)).item()
                        for n, g in grads.items() if n in ref[1]}
                worst = max(errs, key=errs.get) if errs else None
                eq[v] = {"loss": round(loss.item(), 6), "dloss": float(f"{abs(loss.item() - ref[0]) / abs(ref[0]):.2e}"),
                         "grad_med": float(f"{sorted(errs.values())[len(errs) // 2]:.2e}") if errs else None,
                         "grad_worst": [worst, float(f"{errs[worst]:.2e}")] if worst else None,
                         "n_grads": len(grads), "n_ref": len(ref[1]),
                         "infer_h": float(f"{((h_inf - ref_h).norm() / ref_h.norm()).item():.2e}")}
            del grads, h_inf
        except Exception as e:  # noqa: BLE001
            eq[v] = {"err": f"{type(e).__name__}: {str(e)[:300]}"}
        print("[kb] " + json.dumps({"tag": tag, "equiv": v, **eq[v]}), flush=True)
    del ref, ref_h
    opt.zero_grads()
    torch.cuda.empty_cache()

    # 2. fwd+bwd step time, rotated order per round
    ok = [v for v in variants if "err" not in eq[v]]
    ts, inf_ms, peak = {v: [] for v in ok}, {v: [] for v in ok}, {v: 0.0 for v in ok}
    step = 1
    for rd in range(rounds):
        order = ok[rd % len(ok):] + ok[:rd % len(ok)] if rd % 2 == 0 else list(reversed(ok))
        for v in order:
            use(v)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            try:
                for s in range(warm + steps):
                    ids, cu, mx = batch(step, T, nwin, docs, min(V, 4096), dev)
                    step += 1
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    loss = fwd_bwd(ids, cu, mx)
                    torch.cuda.synchronize()
                    if s >= warm:
                        ts[v].append((time.perf_counter() - t0) * 1e3)
                peak[v] = max(peak[v], torch.cuda.max_memory_allocated() / 2**30)
                model.eval()
                with torch.inference_mode():
                    for s in range(3):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        model.hidden(ids, cu, mx)
                        torch.cuda.synchronize()
                        if s:
                            inf_ms[v].append((time.perf_counter() - t0) * 1e3)
                model.train()
            except Exception as e:  # noqa: BLE001
                eq[v]["time_err"] = f"{type(e).__name__}: {str(e)[:200]}"
                model.train()
                opt.zero_grads()
                torch.cuda.empty_cache()
        print("[kb] " + json.dumps({"tag": tag, "round": rd, "ms": {v: round(sorted(x[-steps:])[len(x[-steps:]) // 2], 1)
                                                                     for v, x in ts.items() if x}}), flush=True)

    # 3. one profiled step per variant: CUDA ms of the attention kernels
    prof = {}
    for v in ok:
        try:
            use(v)
            ids, cu, mx = batch(step, T, nwin, docs, min(V, 4096), dev)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
                fwd_bwd(ids, cu, mx)
                torch.cuda.synchronize()
            fam = {}
            for e in p.key_averages():
                nm = e.key
                key = ("fwd" if "_fwd_kernel" in nm else "dq" if "_bwd_dq_kernel" in nm else
                       "dkv" if "_bwd_dkv_kernel" in nm else "fa3" if ("flash" in nm.lower() or "Flash" in nm) else
                       "other")
                fam[key] = fam.get(key, 0.0) + getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)) / 1e3
            prof[v] = {k: round(x, 1) for k, x in sorted(fam.items())}
        except Exception as e:  # noqa: BLE001
            prof[v] = {"err": f"{type(e).__name__}: {str(e)[:120]}"}
    summ = {"tag": tag, "gpu": torch.cuda.get_device_name(dev)}
    base = None
    for v in ok:
        x, y = sorted(ts[v]), sorted(inf_ms[v])
        if x:
            summ[v] = {"fb_ms": round(x[len(x) // 2], 1), "fb_min": round(x[0], 1), "peak_gb": round(peak[v], 2),
                       "infer_ms": round(y[len(y) // 2], 1) if y else None, "prof_ms": prof.get(v)}
            if v == "base":
                base = summ[v]
            elif base:
                summ[v]["speedup"] = round(base["fb_ms"] / summ[v]["fb_ms"], 3)
                if y and base["infer_ms"]:
                    summ[v]["infer_speedup"] = round(base["infer_ms"] / summ[v]["infer_ms"], 3)
        if "time_err" in eq[v]:
            summ.setdefault(v, {})["time_err"] = eq[v]["time_err"]
    summ["equiv"] = {v: {k: x for k, x in e.items() if k in ("dloss", "grad_med", "grad_worst", "infer_h", "err")}
                     for v, e in eq.items() if v != "base"}
    print("[kb] " + json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
