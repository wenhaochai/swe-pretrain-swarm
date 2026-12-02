"""Phase-3 Group B Round-4 Controlled 3-Seed Ablation on 1-Pass Inkling 2 Mini (T=512).

Tests 6 high-impact, untouched Phase-3 data-only hypotheses directly on top of our verified
Round-3b winner `T3_T512_gold7_best3_body_cool` (args=3.07511, std=0.0043):
  - U1_copy_tilt      : Tilt tool-arg weights toward copy (`w6=0.90, w7=1.55` vs `1.35, 1.00`)
  - U2_src_cat8       : Window-scoped bigram antecedent source-token supervision (`cat=0,2,3`
                        rare antecedents copied by later `cat=7` boosted to `w=1.00`)
  - U3_obs_ctrl       : Uniform context-weight control (`cat=0,2: 0.35 -> 0.85`, vs U2)
  - U4_uniform_loss   : Stock Inkling unweighted CE (`w=1.0` everywhere) + `best-of-3` body/cool
                        (isolates exact value of `TokenStreamTagger` category weighting)
  - U5_copy_best3     : `best-of-3` ranked by in-window `cat=7` (copy) count instead of `cat=6|7`
  - U6_2tier_ab4_cool : 2-tier progressive cooldown (`70/30` native `ab4` / `c81112`,
                        `c81112` off `0.55->0.70`, `ab4` off `0.70->0.85`, `100%` primary `>=0.85`)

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
from run_phase3_round3 import CACHE_PATH

COPY_TILT_W = BASE_CAT_W.copy()
COPY_TILT_W[6] = 0.90
COPY_TILT_W[7] = 1.55

OBS_CTRL_W = BASE_CAT_W.copy()
OBS_CTRL_W[0] = 0.85
OBS_CTRL_W[2] = 0.85

UNIFORM_W = np.ones(8, dtype=np.float32)

_G_DATA = None


def _init_worker():
    global _G_DATA
    torch.set_num_threads(1)
    with open(CACHE_PATH, "rb") as f:
        d = pickle.load(f)
    d["pools"]["gold7_bal"] = d["pools"]["ab4_res1"] + d["pools"]["c81112_keep_rev"]
    _G_DATA = d


def _boost_antecedents_inplace(x, y, c_t, w, boost_w=1.00, max_occ=16):
    """Window-scoped 24-bit bigram antecedent boost: boost rare context tokens later copied by cat=7."""
    arg_pos = np.flatnonzero(c_t == 7)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) == 0:
        return 0
    # Target token at position t is y[t] preceded by x[t] (since x[t] == ids[lo+t], y[t] == ids[lo+t+1])
    bg = (x.astype(np.int64) << 24) | y.astype(np.int64)
    arg_keys = bg[arg_pos]
    uniq, inv = np.unique(arg_keys, return_inverse=True)
    U = len(uniq)
    # Latest copy position for each unique copied bigram
    last_copy = np.full(U, -1, dtype=np.int64)
    np.maximum.at(last_copy, inv, arg_pos)
    # Find all occurrences of these bigrams across the window
    idx = np.searchsorted(uniq, bg)
    in_b = idx < U
    hit = np.zeros(len(bg), dtype=bool)
    hit[in_b] = uniq[idx[in_b]] == bg[in_b]
    q_c = np.flatnonzero(hit)
    if len(q_c) == 0:
        return 0
    u_c = idx[q_c]
    occ = np.bincount(u_c, minlength=U)
    valid = (q_c < last_copy[u_c]) & (occ[u_c] <= max_occ)
    q_src = q_c[valid]
    if len(q_src) == 0:
        return 0
    ctx_mask = (c_t[q_src] == 0) | (c_t[q_src] == 2) | (c_t[q_src] == 3)
    q_boost = q_src[ctx_mask]
    if len(q_boost) > 0:
        w[q_boost] = np.maximum(w[q_boost], np.float32(boost_w))
    return int(len(q_boost))


def _slice_one_r4(d, rng, T, lut, score_mode="all_args", src_cat8=False):
    ids = d["ids"]
    cat = d["cat"]
    L = len(ids)
    if L <= T + 1:
        n_c = L - 1
        x = np.zeros(T, dtype=np.int64)
        y = np.zeros(T, dtype=np.int64)
        w = np.zeros(T, dtype=np.float32)
        c_t = np.zeros(T, dtype=np.uint8)
        x[:n_c] = ids[:n_c]
        y[:n_c] = ids[1:L]
        ct_valid = np.clip(cat[1:L], 0, 7)
        c_t[:n_c] = ct_valid
        w[:n_c] = lut[ct_valid]
    else:
        lo = int(rng.integers(0, L - T - 1))
        x = ids[lo:lo + T].astype(np.int64)
        y = ids[lo + 1:lo + T + 1].astype(np.int64)
        c_t = np.clip(cat[lo + 1:lo + T + 1], 0, 7)
        w = lut[c_t].copy()
    if score_mode == "copy_only":
        sc = int((c_t == 7).sum())
    else:
        sc = int(((c_t == 6) | (c_t == 7)).sum())
    n_src = 0
    if src_cat8:
        n_src = _boost_antecedents_inplace(x, y, c_t, w, boost_w=1.00, max_occ=16)
    return x, y, w, c_t, sc, n_src


def sample_batch_r4(docs, rng, B, T, lut, best_of_k=1, score_mode="all_args", src_cat8=False):
    xb = np.zeros((B, T), dtype=np.int64)
    yb = np.zeros((B, T), dtype=np.int64)
    wb = np.zeros((B, T), dtype=np.float32)
    cb = np.zeros((B, T), dtype=np.uint8)
    n_docs = len(docs)
    n_src_tot = 0
    for b in range(B):
        best = None
        for _ in range(best_of_k):
            d = docs[int(rng.integers(0, n_docs))]
            cand = _slice_one_r4(d, rng, T, lut, score_mode=score_mode, src_cat8=False)
            if best is None or cand[4] > best[4]:
                best = cand
        x, y, w, c_t = best[0], best[1], best[2], best[3]
        if src_cat8:
            n_src_tot += _boost_antecedents_inplace(x, y, c_t, w, boost_w=1.00, max_occ=16)
        xb[b], yb[b], wb[b], cb[b] = x, y, w, c_t
    return torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(wb), cb, n_src_tot


def _run_one_r4(task):
    (name, seed, steps, B, T, lut_mode, score_mode, src_cat8, mix_mode) = task
    ts = time.time()
    train_docs = _G_DATA["train"]
    val_docs = _G_DATA["val"]
    gold7_docs = _G_DATA["pools"]["gold7_bal"]
    ab4_docs = _G_DATA["pools"]["ab4_res1"]
    c8_docs = _G_DATA["pools"]["c81112_keep_rev"]

    if lut_mode == "copy_tilt":
        lut = COPY_TILT_W
    elif lut_mode == "obs_ctrl":
        lut = OBS_CTRL_W
    elif lut_mode == "uniform":
        lut = UNIFORM_W
    else:
        lut = BASE_CAT_W

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    model = Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, betas=(0.9, 0.95), weight_decay=0.05)

    arg_toks = 0
    tot_toks = 0
    w67_sum = 0.0
    wtot_sum = 0.0
    src_tot = 0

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

        k_cur = 3 if frac < 0.70 else 1

        if mix_mode == "2tier_ab4":
            # Progressive 2-tier cooldown: c81112 anneals 0.15->0 over [0.55, 0.70]; ab4 anneals 0.35->0 over [0.70, 0.85]
            if frac < 0.55:
                p_ab4, p_c8 = 0.35, 0.15
            elif frac < 0.70:
                p_ab4 = 0.35
                p_c8 = 0.15 * (1.0 - (frac - 0.55) / 0.15)
            elif frac < 0.85:
                p_ab4 = 0.35 * (1.0 - (frac - 0.70) / 0.15)
                p_c8 = 0.0
            else:
                p_ab4, p_c8 = 0.0, 0.0
            u = rng.random()
            if u < p_ab4:
                docs_cur = ab4_docs
            elif u < p_ab4 + p_c8:
                docs_cur = c8_docs
            else:
                docs_cur = train_docs
        else:
            if frac < 0.70:
                pe = 0.50
            elif frac < 0.85:
                pe = 0.50 * (1.0 - (frac - 0.70) / 0.15)
            else:
                pe = 0.0
            docs_cur = gold7_docs if (pe > 0.0 and rng.random() < pe) else train_docs

        xb, yb, wb, cb, n_src = sample_batch_r4(
            docs_cur, rng, B=B, T=T, lut=lut,
            best_of_k=k_cur, score_mode=score_mode, src_cat8=src_cat8,
        )
        src_tot += n_src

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
    return {
        "name": name,
        "seed": seed,
        "T": T,
        "unseen_args": val_m["args_bpb"],
        "unseen_synth": val_m["synth_bpb"],
        "unseen_copy": val_m["copy_bpb"],
        "unseen_all": val_m["all_bpb"],
        "seen_args": seen_m["args_bpb"],
        "mem_gap": val_m["args_bpb"] - seen_m["args_bpb"],
        "arg_pct": 100.0 * arg_toks / max(1, tot_toks),
        "w67_share": 100.0 * w67_sum / max(1e-6, wtot_sum),
        "src_pct": 100.0 * src_tot / max(1, tot_toks),
        "wall": time.time() - ts,
    }


def main():
    t0 = time.time()
    seeds = [101, 202, 303]
    arms = [
        # (name, lut_mode, score_mode, src_cat8, mix_mode)
        ("U1_T512_copy_tilt",     "copy_tilt", "all_args",  False, "flat"),
        ("U2_T512_src_cat8",      "base",      "all_args",  True,  "flat"),
        ("U3_T512_obs_ctrl",      "obs_ctrl",  "all_args",  False, "flat"),
        ("U4_T512_uniform_loss",  "uniform",   "all_args",  False, "flat"),
        ("U5_T512_copy_best3",    "base",      "copy_only", False, "flat"),
        ("U6_T512_2tier_ab4",     "base",      "all_args",  False, "2tier_ab4"),
    ]
    tasks = [(nm, s, 180, 1, 512, lm, sm, sc, mm) for (nm, lm, sm, sc, mm) in arms for s in seeds]
    print(f"Running Phase-3 Round-4 T=512 ablation ({len(tasks)} runs across 6 workers)...", flush=True)
    res_list = []
    with mp.Pool(6, initializer=_init_worker) as pool:
        for r in pool.imap_unordered(_run_one_r4, tasks):
            res_list.append(r)
            print(
                f"  [s={r['seed']}] {r['name']:24s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
                f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
                f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% "
                f"src%={r['src_pct']:4.1f}% gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
                flush=True,
            )

    # Combine with Round-3 & Round-3b results (dict[arm_name -> list[seed_dict] in seeds order])
    by_arm = {}
    for fn in ("ablation_round3_results.pkl", "ablation_round3b_t512_results.pkl"):
        p = Path("/workspace/group_b_phase3") / fn
        if p.exists():
            with open(p, "rb") as f:
                d_prev = pickle.load(f)
            if isinstance(d_prev, dict):
                for k, v in d_prev.items():
                    if isinstance(v, list) and len(v) == len(seeds):
                        by_arm[k] = {seeds[i]: v[i] for i in range(len(seeds))}
    for r in res_list:
        by_arm.setdefault(r["name"], {})[r["seed"]] = r

    order = [
        "T0_T512_gold7_ctrl",
        "T3_T512_gold7_best3_body_cool",
        "U1_T512_copy_tilt",
        "U2_T512_src_cat8",
        "U3_T512_obs_ctrl",
        "U4_T512_uniform_loss",
        "U5_T512_copy_best3",
        "U6_T512_2tier_ab4",
    ]
    print("\n================ ROUND-4 T=512 3-SEED TABLE (vs T0 & T3) ================", flush=True)
    print(f"{'Arm':30s} {'args_bpb':>9s} {'std':>7s} {'all_bpb':>9s} {'synth':>8s} {'copy':>8s} {'arg%':>6s} {'w67%':>6s} {'gap':>8s}", flush=True)
    for nm in order:
        if nm not in by_arm:
            continue
        rs = [by_arm[nm][s] for s in seeds if s in by_arm[nm]]
        args = [x["unseen_args"] for x in rs]
        alls = [x["unseen_all"] for x in rs]
        syns = [x["unseen_synth"] for x in rs]
        cpys = [x["unseen_copy"] for x in rs]
        af = [x["arg_pct"] for x in rs]
        ws = [x["w67_share"] for x in rs]
        gs = [x["mem_gap"] for x in rs]
        print(
            f"{nm:30s} {np.mean(args):9.5f} {np.std(args):7.5f} {np.mean(alls):9.5f} "
            f"{np.mean(syns):8.5f} {np.mean(cpys):8.5f} {np.mean(af):5.1f}% {np.mean(ws):5.1f}% {np.mean(gs):+8.4f}",
            flush=True,
        )

    print("\n=== ROUND-4 PAIRED CONTRASTS vs T3_best3_body_cool (3/3 Seed Sign Tests) ===", flush=True)
    base = "T3_T512_gold7_best3_body_cool"
    for nm in order[2:]:
        if nm not in by_arm or base not in by_arm:
            continue
        da = [by_arm[nm][s]["unseen_args"] - by_arm[base][s]["unseen_args"] for s in seeds]
        dc = [by_arm[nm][s]["unseen_copy"] - by_arm[base][s]["unseen_copy"] for s in seeds]
        dl = [by_arm[nm][s]["unseen_all"] - by_arm[base][s]["unseen_all"] for s in seeds]
        dg = [by_arm[nm][s]["mem_gap"] - by_arm[base][s]["mem_gap"] for s in seeds]
        wa = sum(x < 0 for x in da)
        wc = sum(x < 0 for x in dc)
        print(
            f"  {nm:26s} vs T3: args={np.mean(da):+.5f} ({da[0]:+.4f}, {da[1]:+.4f}, {da[2]:+.4f}) wins={wa}/3 | "
            f"copy={np.mean(dc):+.5f} ({wc}/3) | all={np.mean(dl):+.5f} gap={np.mean(dg):+.4f}",
            flush=True,
        )

    out_dict = {nm: [by_arm[nm][s] for s in seeds] for nm in order[2:] if nm in by_arm}
    out_pkl = Path("/workspace/group_b_phase3/ablation_round4_results.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(out_dict, f)
    print(f"\nSaved {out_pkl}. Total wall: {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
