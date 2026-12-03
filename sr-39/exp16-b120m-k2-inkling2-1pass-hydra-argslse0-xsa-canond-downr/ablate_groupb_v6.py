#!/usr/bin/env python3
"""
Group B v6 Data-Efficiency + 1-Pass Inkling Structural Ablation
(4-Seed, Strictly /data/train Repo-Disjoint, Zero /data/dev reads).

Tests 7 arms across 4 seeds (Stage-1 Discovery [1337, 2027] + Stage-2 OOS [271, 503]) on our locked
exp16@e578e22c 1-pass Inkling 2 Mini stack (Hydra + Canon-D + BoundaryLexMixV + Smear + SublayerScale + DownR):
  - V0_v5_ctrl   : exp16@e578e22c + FIXED wsd_decay=0.22 (argdense_k=3, res0_rel=0.12, full_off=5, ar_reset=True, lexmix=boundary8)
  - V1_prop15    : Single-factor — exact proportional arg-dense window sampling p(w) ~ n_args(w) + 0.15 * mean(n_args)
  - V2_boundfull : Single-factor — full_attn_offset=3 (boundary-aligned Full-32K + 2-layer synthesis coda)
  - V3_ar_noreset: Single-factor — ar_reset_boundary=False (preserve residual stream at BlockAttnRes boundaries)
  - V4_nolexmix  : Single-factor — lexmix_mode="off" (test dropping BoundaryLexMixV on top of Hydra + Canon-D)
  - V5_wsd78_bug : Single-factor — OLD inverted wsd_decay=0.78 bug (stable_end=0.22) to quantify exact bug cost
  - V6_combo_all : Combined — prop15 + full_attn_offset=3 + ar_reset_boundary=False + wsd_decay=0.22
"""
import collections
import concurrent.futures
import json
import math
import os
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/exp16_inkling2_1pass_groupb_nextt")

import ablate_exp16 as A16
import inkling_model as IM

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

V4_CACHE = "/tmp/groupb_v4_lowep_data.pkl"
V2_CACHE = "/tmp/groupb_v2_data.pkl"
OUT_JSON = "/workspace/ablate_groupb_v6_results.json"

T_WIN = 256
STRIDE = 128
WARM = 64
BLK = max(1, T_WIN // 128)
BATCH = 4
STEPS = 56


def _build_block_prefix(arg_mask: np.ndarray, blk: int = BLK) -> np.ndarray:
    n = len(arg_mask)
    nb = (n + blk - 1) // blk
    padded = np.zeros(nb * blk, dtype=np.int32)
    padded[:n] = arg_mask.astype(np.int32)
    b_sums = padded.reshape(nb, blk).sum(axis=1)
    pf = np.zeros(nb + 1, dtype=np.int32)
    np.cumsum(b_sums, out=pf[1:])
    return pf


def _query_block_args(pf: np.ndarray, lo: int, hi: int, blk: int = BLK) -> int:
    b0 = min(len(pf) - 1, max(0, lo // blk))
    b1 = min(len(pf) - 1, max(b0, (hi + blk - 1) // blk))
    return int(pf[b1] - pf[b0])


def _compute_reposqrt_head_bias(prim_tok, V: int, alpha_fixed: float = 4.0) -> torch.Tensor:
    repo_toks = collections.defaultdict(float)
    for d in prim_tok:
        rk = d.get("repo_key", "")
        repo_toks[rk] += float(max(1, len(d["ids"]) - 1))
    raw_w = [1.0 / math.sqrt(max(1.0, repo_toks[d.get("repo_key", "")])) for d in prim_tok]
    mean_w = float(np.mean(raw_w)) if raw_w else 1.0
    counts = np.zeros(V, dtype=np.float64)
    for d, w in zip(prim_tok, raw_w):
        tgt = d["ids"][1:]
        am = d["arg_mask"][1:]
        if am.any():
            np.add.at(counts, tgt[am], float(w / max(1e-12, mean_w)))
    log_p = np.log(counts + alpha_fixed)
    lse = float(np.log(np.exp(log_p - log_p.max()).sum()) + log_p.max())
    return torch.from_numpy((log_p - lse).astype(np.float32))


def load_data():
    with open(V4_CACHE, "rb") as f:
        v4 = pickle.load(f)
    with open(V2_CACHE, "rb") as f:
        v2 = pickle.load(f)

    prim_tok = v4["prim_tok"]
    for d in prim_tok:
        d["arg_pf"] = _build_block_prefix(d["arg_mask"], BLK)

    dsir = v2["dsir_by_sub"]
    dup = v2.get("dup_by_sub", {})
    base_subs = ["b4", "b1", "c5", "a", "c4", "b3", "c12", "c11", "c8"]
    best_llr = max(dsir[s] for s in base_subs)
    kept = [s for s in base_subs if dsir[s] >= best_llr - 0.35 and dup.get(s, 0.0) <= 10.0]
    w_base = {s: math.exp((dsir[s] - best_llr) / 0.18) for s in kept}
    w_tw = dict(w_base)
    w_tw["b5"] = 0.25 * sum(w_base.values())

    pool, ws = [], []
    for sub, sw in w_tw.items():
        docs = v2["extra_tok_clean"].get(sub, [])
        if docs:
            pool.extend(docs)
            ws.extend([sw / len(docs)] * len(docs))
    ws_arr = np.asarray(ws, dtype=np.float64)
    ws_arr /= ws_arr.sum()
    cdf = np.cumsum(ws_arr)
    cdf[-1] = 1.0

    V = v4["ctok"].vocab_size
    hb_fixed = _compute_reposqrt_head_bias(prim_tok, V, alpha_fixed=4.0)

    print(f"[v6_data] prim={len(prim_tok)} val_r1={len(v4['val_tok'])} extra={len(pool)}", flush=True)
    return {
        "ctok": v4["ctok"],
        "base_cfg": v4["base_cfg"],
        "surf_rows": v4["surf_rows"],
        "hb_fixed": hb_fixed,
        "prim_tok": prim_tok,
        "val_tok": v4["val_tok"],
        "extra_pool": pool,
        "extra_cdf": cdf,
    }


def _select_window_onewin(doc, mode: str, argdense_k: int, prop_alpha: float, rng: np.random.RandomState):
    ids = doc["ids"]
    am = doc["arg_mask"]
    L = len(ids) - 1
    if L <= T_WIN:
        return (ids[: T_WIN + 1], am[: T_WIN + 1], 0)
    n_win = (L - T_WIN + STRIDE - 1) // STRIDE + 1
    starts = [(0, 0)]
    for w in range(1, n_win - 1):
        starts.append((w * STRIDE, WARM))
    starts.append((L - T_WIN, WARM))

    if len(starts) <= 1:
        pick = 0
    elif mode == "prop":
        pf = doc["arg_pf"]
        cnts = np.empty(len(starts), dtype=np.float64)
        for wi, (s, sf) in enumerate(starts):
            cnts[wi] = float(_query_block_args(pf, s + sf + 1, s + T_WIN + 1))
        mean_c = float(cnts.mean())
        if mean_c <= 0.0:
            pick = int(rng.randint(0, len(starts)))
        else:
            wts = cnts + float(prop_alpha) * mean_c
            u = rng.random() * float(wts.sum())
            acc = 0.0
            pick = len(starts) - 1
            for wi in range(len(starts)):
                acc += float(wts[wi])
                if acc >= u:
                    pick = wi
                    break
    elif argdense_k > 1:
        pf = doc["arg_pf"]
        best_pick = -1
        best_cnt = -1
        for _ in range(argdense_k):
            idx = int(rng.randint(0, len(starts)))
            s, sf = starts[idx]
            cnt = _query_block_args(pf, s + sf + 1, s + T_WIN + 1)
            if cnt > best_cnt:
                best_cnt = cnt
                best_pick = idx
        pick = best_pick
    else:
        pick = int(rng.randint(0, len(starts)))

    s, sf = starts[pick]
    return (ids[s : s + T_WIN + 1], am[s : s + T_WIN + 1], sf)


def run_one(args_tuple):
    arm, seed, payload = args_tuple
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed * 1009 + 31)

    ctok = payload["ctok"]
    prim_tok = payload["prim_tok"]
    val_tok = payload["val_tok"]
    cfg = dict(payload["base_cfg"])

    win_mode = "prop" if arm in ("V1_prop15", "V6_combo_all") else "bestk"
    full_off = 3 if arm in ("V2_boundfull", "V6_combo_all") else 5
    ar_reset = False if arm in ("V3_ar_noreset", "V6_combo_all") else True
    lex_mode = "off" if arm == "V4_nolexmix" else "boundary8"
    wsd_decay = 0.78 if arm == "V5_wsd78_bug" else 0.22

    cfg["full_attn_offset"] = full_off
    cfg["ar_reset_boundary"] = ar_reset
    cfg["lexmix_mode"] = lex_mode

    model = IM.Inkling2Mini(cfg, init_weights=False)
    model.init_weights(seed=seed)
    surf_rows = payload["surf_rows"].clone()
    model.surface_rows = surf_rows
    model.head_surface_rows = surf_rows.clone()
    model.hydra_canon_lut.copy_(surf_rows[:, 0].to(torch.int32))
    model.head_bias = payload["hb_fixed"].clone()

    res0_rel = 0.12

    def build_epoch_windows(ep_rng):
        all_w = []
        for d in prim_tok:
            is_r1 = d["resolved"] == 1
            if (not is_r1) and (ep_rng.random() > res0_rel):
                continue
            all_w.append(_select_window_onewin(d, win_mode, 3, 0.15, ep_rng))
        ep_rng.shuffle(all_w)
        return all_w

    win_queue = collections.deque()
    ep_idx = 0
    while len(win_queue) < STEPS * BATCH + 16:
        ep_rng = np.random.RandomState(seed * 9973 + ep_idx * 131)
        win_queue.extend(build_epoch_windows(ep_rng))
        ep_idx += 1

    extra_pool = payload["extra_pool"]
    extra_cdf = payload["extra_cdf"]

    g_2d, g_emb, g_other, g_canon, g_hproj, g_hemb = [], [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "hydra_proj" in name:
            g_hproj.append(p)
        elif "hydra_emb" in name:
            g_hemb.append(p)
        elif "canon_d_" in name:
            g_canon.append(p)
        elif "embed.weight" in name or "lm_head.weight" in name:
            g_emb.append(p)
        elif p.ndim == 2 and min(p.shape) >= 16:
            g_2d.append(p)
        else:
            g_other.append(p)

    base_lr = 3.5e-3
    groups = [
        {"params": g_2d, "lr": base_lr, "base_lr": base_lr, "weight_decay": 0.01},
        {"params": g_emb, "lr": base_lr * 1.4, "base_lr": base_lr * 1.4, "weight_decay": 0.01},
        {"params": g_other, "lr": base_lr * 1.0, "base_lr": base_lr * 1.0, "weight_decay": 0.0},
    ]
    if g_canon:
        groups.append({"params": g_canon, "lr": base_lr * 3.0, "base_lr": base_lr * 3.0, "weight_decay": 0.0})
    if g_hproj:
        groups.append({"params": g_hproj, "lr": base_lr * 0.25, "base_lr": base_lr * 0.25, "weight_decay": 0.0})
    if g_hemb:
        groups.append({"params": g_hemb, "lr": base_lr * 1.0, "base_lr": base_lr * 1.0, "weight_decay": 0.0})

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    cu = torch.arange(0, BATCH * T_WIN + 1, T_WIN, dtype=torch.int32)
    stable_end = max(0.0, 1.0 - wsd_decay)

    for step in range(STEPS):
        frac = step / max(1, STEPS - 1)
        warm = min(1.0, (step + 1) / max(1, int(0.10 * STEPS)))
        if frac <= stable_end:
            wsd_f = 1.0
        else:
            cd_prog = min(1.0, max(0.0, (frac - stable_end) / max(1e-6, wsd_decay)))
            wsd_f = max(0.05, 1.0 - 0.95 * cd_prog)
        lr_m = min(warm, wsd_f)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_m

        if frac <= 0.65:
            p_ex = 0.30
        elif frac >= 0.78:
            p_ex = 0.0
        else:
            p_ex = 0.30 * (0.78 - frac) / (0.78 - 0.65)

        xs, ys, ws = [], [], []
        for _ in range(BATCH):
            if p_ex > 0.0 and rng.random() < p_ex:
                di = int(np.searchsorted(extra_cdf, rng.random(), side="right"))
                ed = extra_pool[min(di, len(extra_pool) - 1)]
                L_e = len(ed["ids"]) - 1
                s_e = int(rng.randint(0, max(1, L_e - T_WIN)))
                ids_s = ed["ids"][s_e : s_e + T_WIN + 1]
                am_s = ed["arg_mask"][s_e : s_e + T_WIN + 1]
                sf = 0
            else:
                ids_s, am_s, sf = win_queue.popleft()
            x_a = ids_s[:T_WIN].astype(np.int64)
            y_a = ids_s[1 : T_WIN + 1].astype(np.int64)
            am_t = am_s[1 : T_WIN + 1]
            w_a = np.where(am_t, 4.0, 1.0).astype(np.float32)
            if sf > 0:
                w_a[:sf] = 0.0
            xs.append(x_a)
            ys.append(y_a)
            ws.append(w_a)

        x_t = torch.from_numpy(np.concatenate(xs))
        y_t = torch.from_numpy(np.concatenate(ys))
        w_t = torch.from_numpy(np.concatenate(ws))
        opt.zero_grad(set_to_none=True)
        logits = model(x_t, cu).float()
        loss_tok = F.cross_entropy(logits, y_t, reduction="none")
        loss = (loss_tok * w_t).sum() / w_t.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    unseen_bpb, _ = A16.eval_bpb_exact(model, val_tok, ctok, T=T_WIN)
    return {
        "arm": arm,
        "seed": seed,
        "unseen_bpb": float(unseen_bpb),
        "wall_s": float(time.perf_counter() - t0),
    }


def main():
    t0 = time.perf_counter()
    payload = load_data()
    arms = [
        "V0_v5_ctrl",
        "V1_prop15",
        "V2_boundfull",
        "V3_ar_noreset",
        "V4_nolexmix",
        "V5_wsd78_bug",
        "V6_combo_all",
    ]
    jobs = [(a, s, payload) for s in (1337, 2027) for a in arms] + [(a, s, payload) for s in (271, 503) for a in arms]
    print(f"[v6] launching {len(jobs)} runs across 4 workers...", flush=True)

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"  done arm={r['arm']:14s} seed={r['seed']:4d} unseen_bpb={r['unseen_bpb']:.5f} wall={r['wall_s']:.1f}s", flush=True)
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)

    by_arm = collections.defaultdict(dict)
    for r in results:
        by_arm[r["arm"]][r["seed"]] = r["unseen_bpb"]

    print("\n=== GROUP B v6 SUMMARY (4-seed repo-disjoint 1-pass Inkling 2 Mini) ===", flush=True)
    ctrl = by_arm["V0_v5_ctrl"]
    for a in arms:
        d = by_arm[a]
        seeds = sorted(d.keys())
        mean_bpb = float(np.mean([d[s] for s in seeds]))
        std_bpb = float(np.std([d[s] for s in seeds]))
        deltas = [d[s] - ctrl[s] for s in seeds if s in ctrl]
        wins = sum(1 for x in deltas if x < 0.0)
        mean_d = float(np.mean(deltas)) if deltas else 0.0
        s1_d = float(np.mean([d[s] - ctrl[s] for s in (1337, 2027) if s in d and s in ctrl]))
        s2_d = float(np.mean([d[s] - ctrl[s] for s in (271, 503) if s in d and s in ctrl]))
        print(
            f"  {a:14s}: mean={mean_bpb:.5f} (std={std_bpb:.5f})  delta={mean_d:+.5f}  "
            f"(S1={s1_d:+.5f}, S2_OOS={s2_d:+.5f})  wins={wins}/{len(deltas)}",
            flush=True,
        )
    print(f"[v6] total wall={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
