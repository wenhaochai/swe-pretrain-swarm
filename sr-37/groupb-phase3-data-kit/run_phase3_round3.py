"""Phase-3 Group B Round-3 Controlled 3-Seed Ablation on 1-Pass Inkling 2 Mini.

Dissects the Round-2 `ArgDense` finding (-0.22041 BPB, 3/3) and tests real-scale portability:
  1. Iso-Gradient Control (`S1_gold7_iso_w67`): uniform sampling with 3.2x higher `cat=6,7`
     loss weight vs genuine `best-of-K` `tool_args`-density window selection (`S2/S3/S4`).
  2. Extra-Only `best-of-2` / `best-of-3` (PRIMARY 100% uniform -> zero extra memorization)
     vs `best-of-3` on both during body + uniform PRIMARY cooldown (`S4`).
  3. Direct head-to-head `Gold-7` (`ab4 + c8/c11/c12`) vs `All-13 v5`, uniform (`S0 vs S5`)
     and with Extra `best-of-3` (`S3 vs S6`).
  4. Longer-Window Translation (`T=512`, `B=1`, iso-tokens/step, eval at `T=512`):
     `T0_ctrl` vs `T1_iso_w67` vs `T2_best3_extra`.

Strictly `/data/train` + `/data/train/extra/*` only (ZERO `/data/dev` reads; 0-repo-overlap val).
"""

import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/group_b_phase3")
from run_phase3_ablation import Inkling1PassMini, BASE_CAT_W, eval_bpb

CACHE_PATH = Path("/workspace/group_b_phase3/bench_cache/bench_data.pkl")

ISO_W67 = BASE_CAT_W.copy()
ISO_W67[6] *= 3.2
ISO_W67[7] *= 3.2


def _slice_one(d, rng, T, lut):
    ids = d["ids"]
    cat = d["cat"]
    L = len(ids)
    if L <= T + 1:
        n_c = L - 1
        x = np.zeros(T, dtype=np.int64)
        y = np.zeros(T, dtype=np.int64)
        w = np.zeros(T, dtype=np.float32)
        c_out = np.zeros(T, dtype=np.uint8)
        x[:n_c] = ids[:n_c]
        y[:n_c] = ids[1:L]
        c_t = np.clip(cat[1:L], 0, 7)
        c_out[:n_c] = c_t
        w[:n_c] = lut[c_t]
        n_args = int(((c_t == 6) | (c_t == 7)).sum())
        return x, y, w, c_out, n_args
    lo = int(rng.integers(0, L - T - 1))
    x = ids[lo:lo + T].astype(np.int64)
    y = ids[lo + 1:lo + T + 1].astype(np.int64)
    c_t = np.clip(cat[lo + 1:lo + T + 1], 0, 7)
    w = lut[c_t].copy()
    n_args = int(((c_t == 6) | (c_t == 7)).sum())
    return x, y, w, c_t, n_args


def sample_batch_r3(docs, rng, B, T, lut, best_of_k=1):
    xb = np.zeros((B, T), dtype=np.int64)
    yb = np.zeros((B, T), dtype=np.int64)
    wb = np.zeros((B, T), dtype=np.float32)
    cb = np.zeros((B, T), dtype=np.uint8)
    n_docs = len(docs)
    for b in range(B):
        best = None
        for _ in range(best_of_k):
            d = docs[int(rng.integers(0, n_docs))]
            cand = _slice_one(d, rng, T, lut)
            if best is None or cand[4] > best[4]:
                best = cand
        xb[b], yb[b], wb[b], cb[b] = best[0], best[1], best[2], best[3]
    return torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(wb), cb


_G_DATA = None


def _init_worker():
    global _G_DATA
    torch.set_num_threads(1)
    with open(CACHE_PATH, "rb") as f:
        d = pickle.load(f)
    d["pools"]["gold7_bal"] = d["pools"]["ab4_res1"] + d["pools"]["c81112_keep_rev"]
    _G_DATA = d


def _run_one(task):
    (name, pool_key, seed, steps, B, T, lut_mode, k_extra, k_prim_body, k_prim_cool) = task
    ts = time.time()
    train_docs = _G_DATA["train"]
    val_docs = _G_DATA["val"]
    extra_docs = _G_DATA["pools"][pool_key]
    lut = ISO_W67 if lut_mode == "iso_w67" else BASE_CAT_W

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    model = Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, betas=(0.9, 0.95), weight_decay=0.05)

    arg_toks = 0
    tot_toks = 0
    w67_sum = 0.0
    wtot_sum = 0.0

    for step in range(steps):
        frac = step / float(steps)
        if frac < 0.10:
            lr_m = (step + 1) / float(max(1, int(0.10 * steps)))
        elif frac < 0.70:
            lr_m = 1.0
        else:
            lr_m = max(0.05, 1.0 - 0.95 * (frac - 0.70) / 0.30)
        for pg in opt.param_groups:
            pg["lr"] = 4e-3 * lr_m

        if frac < 0.70:
            pe = 0.50
        elif frac < 0.85:
            pe = 0.50 * (1.0 - (frac - 0.70) / 0.15)
        else:
            pe = 0.0

        use_ex = (pe > 0.0) and (rng.random() < pe)
        if use_ex:
            xb, yb, wb, cb = sample_batch_r3(extra_docs, rng, B=B, T=T, lut=lut, best_of_k=k_extra)
        else:
            kp = k_prim_body if frac < 0.70 else k_prim_cool
            xb, yb, wb, cb = sample_batch_r3(train_docs, rng, B=B, T=T, lut=lut, best_of_k=kp)

        is_arg = (cb == 6) | (cb == 7)
        arg_toks += int(is_arg.sum())
        tot_toks += int(cb.size)
        wn = wb.numpy()
        w67_sum += float(wn[is_arg].sum())
        wtot_sum += float(wn.sum())

        model.train()
        logits = model(xb)
        per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none").view(B, T)
        loss = (per_tok * wb).sum() / wb.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    val_m = eval_bpb(model, val_docs, T=T)
    seen_m = eval_bpb(model, train_docs[:24], T=T)
    res = {
        "unseen_args": val_m["args_bpb"],
        "unseen_synth": val_m["synth_bpb"],
        "unseen_copy": val_m["copy_bpb"],
        "unseen_all": val_m["all_bpb"],
        "seen_args": seen_m["args_bpb"],
        "mem_gap": val_m["args_bpb"] - seen_m["args_bpb"],
        "arg_pct": 100.0 * arg_toks / max(1, tot_toks),
        "w67_share": 100.0 * w67_sum / max(1e-6, wtot_sum),
        "wall": time.time() - ts,
    }
    return name, seed, res


def main():
    t0 = time.time()
    # (name, pool_key, B, T, lut_mode, k_extra, k_prim_body, k_prim_cool)
    arms = [
        # Part A: T=256 (B=2, 512 tok/step)
        ("S0_gold7_ctrl",            "gold7_bal", 2, 256, "base",    1, 1, 1),
        ("S1_gold7_iso_w67",         "gold7_bal", 2, 256, "iso_w67", 1, 1, 1),
        ("S2_gold7_best2_extra",     "gold7_bal", 2, 256, "base",    2, 1, 1),
        ("S3_gold7_best3_extra",     "gold7_bal", 2, 256, "base",    3, 1, 1),
        ("S4_gold7_best3_body_cool", "gold7_bal", 2, 256, "base",    3, 3, 1),
        ("S5_all13_v5_ctrl",         "all13_v5",  2, 256, "base",    1, 1, 1),
        ("S6_all13_v5_best3_extra",  "all13_v5",  2, 256, "base",    3, 1, 1),
        # Part B: T=512 (B=1, 512 tok/step, longer-window translation)
        ("T0_T512_gold7_ctrl",       "gold7_bal", 1, 512, "base",    1, 1, 1),
        ("T1_T512_gold7_iso_w67",    "gold7_bal", 1, 512, "iso_w67", 1, 1, 1),
        ("T2_T512_gold7_best3_ex",   "gold7_bal", 1, 512, "base",    3, 1, 1),
    ]
    seeds = [101, 202, 303]
    steps = 180
    n_workers = 6
    tasks = []
    for seed in seeds:
        for name, pkey, B, T, lm, ke, kpb, kpc in arms:
            tasks.append((name, pkey, seed, steps, B, T, lm, ke, kpb, kpc))

    print(f"Running Phase-3 Round-3: {len(arms)} arms x {len(seeds)} seeds "
          f"(4L/D96 1-pass Inkling, {steps} steps, 512 tok/step, {n_workers} workers)...", flush=True)
    by_arm_seed = {name: {} for name, *_ in arms}
    with mp.Pool(processes=n_workers, initializer=_init_worker) as pool:
        for name, seed, res in pool.imap_unordered(_run_one, tasks):
            by_arm_seed[name][seed] = res
            print(f"  [s={seed}] {name:<25} args={res['unseen_args']:.5f} all={res['unseen_all']:.5f} "
                  f"(syn={res['unseen_synth']:.4f} cpy={res['unseen_copy']:.4f}) "
                  f"arg%={res['arg_pct']:4.1f}% w67={res['w67_share']:4.1f}% gap={res['mem_gap']:+.4f} [{res['wall']:.1f}s]",
                  flush=True)

    results = {name: [by_arm_seed[name][s] for s in seeds] for name, *_ in arms}

    print("\n================ ROUND-3 3-SEED SUMMARY (1-Pass Inkling 2 Mini, Unseen-Repo OOS) ================", flush=True)
    print(f"{'Arm':<25} {'args_bpb':>9} {'std':>7} {'all_bpb':>9} {'synth':>8} {'copy':>8} {'arg%':>6} {'w67%':>6} {'gap':>8}")
    for name, *_ in arms:
        arr = np.array([r["unseen_args"] for r in results[name]])
        allb = np.mean([r["unseen_all"] for r in results[name]])
        syn = np.mean([r["unseen_synth"] for r in results[name]])
        cpy = np.mean([r["unseen_copy"] for r in results[name]])
        ap = np.mean([r["arg_pct"] for r in results[name]])
        ws = np.mean([r["w67_share"] for r in results[name]])
        gap = np.mean([r["mem_gap"] for r in results[name]])
        print(f"{name:<25} {arr.mean():9.5f} {arr.std():7.5f} {allb:9.5f} {syn:8.5f} {cpy:8.5f} {ap:5.1f}% {ws:5.1f}% {gap:+8.4f}")

    print("\n=== PAIRED SINGLE-FACTOR CONTRASTS (3/3 Seed Sign Tests) ===")
    pairs = [
        ("Iso-Grad w67x3.2 vs Ctrl (S1 vs S0)",         "S1_gold7_iso_w67",         "S0_gold7_ctrl"),
        ("Best-of-2 Extra-Only vs Ctrl (S2 vs S0)",     "S2_gold7_best2_extra",     "S0_gold7_ctrl"),
        ("Best-of-3 Extra-Only vs Ctrl (S3 vs S0)",     "S3_gold7_best3_extra",     "S0_gold7_ctrl"),
        ("Best-of-3 Extra-Only vs Iso-Grad (S3 vs S1)", "S3_gold7_best3_extra",     "S1_gold7_iso_w67"),
        ("Best-of-3 Body+UnifCool vs Ctrl (S4 vs S0)",  "S4_gold7_best3_body_cool", "S0_gold7_ctrl"),
        ("Best-of-3 Body+UnifCool vs Iso-Grad (S4/S1)", "S4_gold7_best3_body_cool", "S1_gold7_iso_w67"),
        ("Gold-7 vs All-13 v5 Ctrl (S0 vs S5)",         "S0_gold7_ctrl",            "S5_all13_v5_ctrl"),
        ("All-13 v5 Best-of-3 Extra vs Ctrl (S6 vs S5)","S6_all13_v5_best3_extra",  "S5_all13_v5_ctrl"),
        ("Gold-7 vs All-13 both Best3-Ex (S3 vs S6)",   "S3_gold7_best3_extra",     "S6_all13_v5_best3_extra"),
        ("T512 Iso-Grad w67 vs Ctrl (T1 vs T0)",        "T1_T512_gold7_iso_w67",    "T0_T512_gold7_ctrl"),
        ("T512 Best-of-3 Extra vs Ctrl (T2 vs T0)",     "T2_T512_gold7_best3_ex",   "T0_T512_gold7_ctrl"),
        ("T512 Best-of-3 Extra vs Iso-Grad (T2 vs T1)", "T2_T512_gold7_best3_ex",   "T1_T512_gold7_iso_w67"),
    ]
    for label, treat, ctrl in pairs:
        vt = np.array([r["unseen_args"] for r in results[treat]])
        vc = np.array([r["unseen_args"] for r in results[ctrl]])
        diff = vt - vc
        wins = int(np.sum(diff < 0))
        all_d = np.mean([r["unseen_all"] for r in results[treat]]) - np.mean([r["unseen_all"] for r in results[ctrl]])
        gap_d = np.mean([r["mem_gap"] for r in results[treat]]) - np.mean([r["mem_gap"] for r in results[ctrl]])
        print(f"  {label:<46}: args={diff.mean():+.5f} ({', '.join(f'{x:+.4f}' for x in diff)}) wins={wins}/3 | all={all_d:+.5f} gap={gap_d:+.4f}")

    with open("/workspace/group_b_phase3/ablation_round3_results.pkl", "wb") as f:
        pickle.dump(results, f)
    print(f"\nTotal wall: {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
