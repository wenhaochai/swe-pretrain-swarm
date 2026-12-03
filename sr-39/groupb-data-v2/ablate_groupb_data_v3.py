#!/usr/bin/env python3
"""
Group B Data-Efficiency v3 Ablation & Stage-2 Held-Out OOS Confirmation (Train-Split Only).

Builds bit-exactly on `/tmp/groupb_v2_data.pkl` and `ablate_groupb_data_v2.py` (locked 1-pass Inkling 2 Mini C7,
36 strictly repo-disjoint resolved=1 holdout sessions, 0 repo overlap).

Tests:
  1. New Group B v3 single-factor levers on Discovery seeds [1337, 2027]:
     - H1_corpus_denom_prim: G0 + Unbiased Corpus-Ratio EMA Denominator (eliminates per-batch w.sum() ratio bias)
     - H2_corpus_denom_g6:   G6 + Unbiased Corpus-Ratio EMA Denominator (stops crushing dense b5/b2 windows!)
     - H3_doc_args_top60_g6: G6 + Within-Subset Top-60% Tool-Args Density Filter (exploits 30B-tok surplus)
     - H4_v3_combo_g6:       G6 + H2 + H3
  2. Stage-2 Held-Out OOS Confirmation on unseen seeds [271, 503] across BOTH v2 headline arms
     (G0, G3, G5, G6) AND v3 arms (H1, H2, H3, H4), yielding a full 4-seed two-stage OOS validation!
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
import ablate_groupb_data_v2 as V2
import inkling_model as IM
import lexical as LEX
import train as TR

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)


def _filter_top_args_density(docs, keep_frac: float = 0.60):
    if not docs or len(docs) < 5:
        return docs
    scored = []
    for d in docs:
        am = d["arg_mask"]
        af = float(am.mean()) if len(am) > 0 else 0.0
        scored.append((af, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    k = max(4, int(math.ceil(len(scored) * float(keep_frac))))
    return [d for _, d in scored[:k]]


def run_one_v3(arm: str, seed: int, payload: dict) -> dict:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = dict(payload["base_cfg"])
    model = IM.Inkling2Mini(cfg, init_weights=False)
    model.init_weights(seed=seed)
    surf_rows = payload["surf_rows"].clone()
    model.surface_rows = surf_rows
    model.head_surface_rows = surf_rows.clone()
    model.hydra_canon_lut.copy_(surf_rows[:, 0].to(torch.int32))
    model.head_bias = payload["head_bias"].clone()

    prim_tok = payload["prim_tok"]
    seen_tok = payload["seen_tok"]
    unseen_tok = payload["unseen_tok"]
    ctok = payload["ctok"]
    steps = payload["steps"]
    B = payload["B"]
    T = payload["T"]

    res0_rel = 0.16
    extra_pool = []
    extra_weights = []
    p_extra_max = 0.0
    use_corpus_denom = arm in ("H1_corpus_denom_prim", "H2_corpus_denom_g6", "H4_v3_combo_g6")
    use_top60_args = arm in ("H3_doc_args_top60_g6", "H4_v3_combo_g6")

    if arm in ("G0_train_r016", "H1_corpus_denom_prim"):
        res0_rel = 0.16
    elif arm == "G3_extra9_ctrl":
        p_extra_max = 0.55
        w_map = {"b3": 2.18, "b1": 1.90, "b4": 1.90, "a": 1.87, "c8": 1.41, "c11": 1.22, "c12": 1.18, "c4": 0.69, "c5": 0.69}
        for sub, sw in w_map.items():
            docs = payload["extra_tok_raw"][sub]
            if docs:
                extra_pool.extend(docs)
                extra_weights.extend([sw / len(docs)] * len(docs))
    elif arm in (
        "G5_dsir_antiloop",
        "G6_dsir_b5_thinkwrap",
        "H2_corpus_denom_g6",
        "H3_doc_args_top60_g6",
        "H4_v3_combo_g6",
    ):
        p_extra_max = 0.55
        dsir = payload["dsir_by_sub"]
        dup_by_sub = payload.get("dup_by_sub", {})
        base_subs = ["b4", "b1", "c5", "a", "c4", "b3", "c12", "c11", "c8"]
        best_llr = max(dsir[s] for s in base_subs)
        kept = [s for s in base_subs if dsir[s] >= best_llr - 0.35 and dup_by_sub.get(s, 0.0) <= 10.0]
        if not kept:
            kept = sorted(base_subs, key=lambda s: dsir[s], reverse=True)[:5]
        w_map = {s: math.exp((dsir[s] - best_llr) / 0.18) for s in kept}
        tot_w = sum(w_map.values())
        if arm != "G5_dsir_antiloop":
            w_map["b5"] = 0.25 * tot_w
        for sub, sw in w_map.items():
            docs = payload["extra_tok_clean"][sub]
            if use_top60_args:
                docs = _filter_top_args_density(docs, keep_frac=0.60)
            if docs:
                extra_pool.extend(docs)
                extra_weights.extend([sw / len(docs)] * len(docs))
    else:
        raise ValueError(arm)

    pw = np.asarray([1.0 if d["resolved"] == 1 else res0_rel for d in prim_tok], dtype=np.float64)
    pw = pw / pw.sum()
    p_cdf = np.cumsum(pw)
    p_cdf[-1] = 1.0

    e_cdf = None
    if extra_pool:
        ew = np.asarray(extra_weights, dtype=np.float64)
        ew = ew / ew.sum()
        e_cdf = np.cumsum(ew)
        e_cdf[-1] = 1.0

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
    rng = np.random.RandomState(seed * 1009 + 17)
    cu = torch.arange(0, B * T + 1, T, dtype=torch.int32)
    ex_used = 0
    tot_samples = 0

    ema_w = 0.0
    ema_beta = 0.92
    w_sums = []

    for step in range(steps):
        frac = step / max(1, steps - 1)
        if frac < 0.10:
            lr_m = (step + 1) / max(1, int(0.10 * steps))
        elif frac > 0.75:
            lr_m = max(0.05, 1.0 - (frac - 0.75) / 0.25 * 0.95)
        else:
            lr_m = 1.0
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_m

        if p_extra_max > 0.0 and e_cdf is not None:
            if frac <= 0.70:
                p_ex = p_extra_max
            elif frac >= 0.85:
                p_ex = 0.0
            else:
                u = (frac - 0.70) / 0.15
                p_ex = p_extra_max * 0.5 * (1.0 + math.cos(math.pi * u))
        else:
            p_ex = 0.0

        xs, ys, ws = [], [], []
        for _ in range(B):
            tot_samples += 1
            if p_ex > 0.0 and rng.random() < p_ex:
                ex_used += 1
                x, y, w = V2._sample_window(extra_pool, e_cdf, rng, T)
            else:
                x, y, w = V2._sample_window(prim_tok, p_cdf, rng, T)
            xs.append(x)
            ys.append(y)
            ws.append(w)

        x_t = torch.from_numpy(np.concatenate(xs))
        y_t = torch.from_numpy(np.concatenate(ys))
        w_t = torch.from_numpy(np.concatenate(ws))
        cur_w = float(w_t.sum().item())
        w_sums.append(cur_w)
        ema_w = ema_beta * ema_w + (1.0 - ema_beta) * cur_w
        denom_ema = max(1.0, ema_w / (1.0 - (ema_beta ** (step + 1))))

        opt.zero_grad(set_to_none=True)
        logits = model(x_t, cu).float()
        loss_tok = F.cross_entropy(logits, y_t, reduction="none")
        if use_corpus_denom:
            loss = (loss_tok * w_t).sum() / denom_ema
        else:
            loss = (loss_tok * w_t).sum() / w_t.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    unseen_bpb, _ = A16.eval_bpb_exact(model, unseen_tok, ctok, T=T)
    seen_bpb, _ = A16.eval_bpb_exact(model, seen_tok, ctok, T=T)
    ws_arr = np.asarray(w_sums, dtype=np.float64)
    return {
        "arm": arm,
        "seed": seed,
        "unseen_bpb": unseen_bpb,
        "seen_bpb": seen_bpb,
        "mem_gap": unseen_bpb - seen_bpb,
        "extra_frac": ex_used / max(1, tot_samples),
        "w_sum_cv": float(ws_arr.std() / max(1e-6, ws_arr.mean())),
        "wall_s": time.perf_counter() - t0,
    }


def _worker(args):
    return run_one_v3(*args)


def main():
    t0 = time.perf_counter()
    cache_p = "/tmp/groupb_v2_data.pkl"
    with open(cache_p, "rb") as f:
        data = pickle.load(f)
    print(f"[v3] loaded cache in {time.perf_counter()-t0:.2f}s", flush=True)

    ctok = data["ctok"]
    V = ctok.vocab_size
    tagger = TR.ToolArgsTokenTagger(ctok)
    sp_ids = set(ctok.special_tokens.values()) | set(getattr(ctok, "system_bodies", {}).values())
    surf_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, sp_ids).to(dtype=torch.long)

    counts = np.zeros(V, dtype=np.float64)
    for d in data["prim_tok"]:
        tgt = d["ids"][1:]
        am = d["arg_mask"][1:]
        if am.any():
            np.add.at(counts, tgt[am], 1.0)
    log_p = np.log(counts + 4.0)
    log_p = log_p - float(np.log(np.exp(log_p - log_p.max()).sum()) + log_p.max())
    head_bias = torch.from_numpy(log_p.astype(np.float32))

    base_cfg = dict(IM.INKLING_CONFIG)
    base_cfg.update(dict(
        vocab=V, bos_id=ctok.bos_id, eos_id=ctok.eos_id, eot_id=ctok.special_tokens["<|eot_id|>"],
        hidden=96, inter=256, layers=12, heads=4, kv_heads=1, head_dim=24,
        d_rel=16, rel_extent=128, sliding_window_size=64,
        n_layers_per_attn_res_block=6,
        loop_start=0, loop_end=12, loop_num_passes=1,
        checkpoint_loop=False, split_checkpoint_loop=False,
        lexmix_mode="boundary8", use_smear=True, indep_head=True,
        sublayer_scale=True,
        use_hydra=True, hydra_R=4093, hydra_d=24,
        use_xsa_full=True,
        use_canon_d=True,
        mlp_down_radius_scale=1.0 / math.sqrt(6.0),
    ))

    payload = dict(
        base_cfg=base_cfg,
        prim_tok=data["prim_tok"],
        seen_tok=data["seen_tok"],
        unseen_tok=data["unseen_tok"],
        extra_tok_raw=data["extra_tok_raw"],
        extra_tok_clean=data["extra_tok_clean"],
        dsir_by_sub=data["dsir_by_sub"],
        dup_by_sub=data["dup_by_sub"],
        ctok=ctok,
        surf_rows=surf_rows,
        head_bias=head_bias,
        steps=64,
        B=2,
        T=256,
    )

    out_p = "/workspace/ablate_groupb_data_v3_results.json"
    results = []
    done = set()
    # Seed with existing v2 results for G0/G3/G5/G6 on [1337, 2027]
    v2_p = "/workspace/ablate_groupb_data_v2_results.json"
    if os.path.isfile(v2_p):
        with open(v2_p) as f:
            for r in json.load(f):
                if r["arm"] in ("G0_train_r016", "G3_extra9_ctrl", "G5_dsir_antiloop", "G6_dsir_b5_thinkwrap"):
                    results.append(r)
                    done.add((r["arm"], int(r["seed"])))
    if os.path.isfile(out_p):
        with open(out_p) as f:
            for r in json.load(f):
                k = (r["arm"], int(r["seed"]))
                if k not in done:
                    results.append(r)
                    done.add(k)

    # Priority order: Batch A (v3 discovery on [1337, 2027]), then Batch B (Stage-2 OOS on [271, 503])
    schedule = [
        ("H1_corpus_denom_prim", 1337), ("H1_corpus_denom_prim", 2027),
        ("H2_corpus_denom_g6", 1337),   ("H2_corpus_denom_g6", 2027),
        ("H3_doc_args_top60_g6", 1337), ("H3_doc_args_top60_g6", 2027),
        ("H4_v3_combo_g6", 1337),       ("H4_v3_combo_g6", 2027),
        ("G0_train_r016", 271),         ("G0_train_r016", 503),
        ("H1_corpus_denom_prim", 271),  ("H1_corpus_denom_prim", 503),
        ("G3_extra9_ctrl", 271),        ("G3_extra9_ctrl", 503),
        ("G5_dsir_antiloop", 271),      ("G5_dsir_antiloop", 503),
        ("G6_dsir_b5_thinkwrap", 271),  ("G6_dsir_b5_thinkwrap", 503),
        ("H2_corpus_denom_g6", 271),    ("H2_corpus_denom_g6", 503),
        ("H3_doc_args_top60_g6", 271),  ("H3_doc_args_top60_g6", 503),
        ("H4_v3_combo_g6", 271),        ("H4_v3_combo_g6", 503),
    ]
    tasks = [(a, s, payload) for (a, s) in schedule if (a, s) not in done]
    print(f"[v3] launching {len(tasks)} runs across 2 workers ({len(done)} already cached)...", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            done.add((r["arm"], int(r["seed"])))
            with open(out_p, "w") as f:
                json.dump(results, f, indent=2)
            print(
                f"  done {r['arm']:24s} s={r['seed']:4d} | unseen={r['unseen_bpb']:.5f} "
                f"seen={r['seen_bpb']:.5f} gap={r['mem_gap']:.5f} cv={r.get('w_sum_cv',0):.2f} ({r['wall_s']:.1f}s)",
                flush=True,
            )

    # Final 4-seed summary table
    by_arm = collections.defaultdict(dict)
    for r in results:
        by_arm[r["arm"]][int(r["seed"])] = r
    arms_order = [
        "G0_train_r016", "H1_corpus_denom_prim",
        "G3_extra9_ctrl", "G5_dsir_antiloop", "G6_dsir_b5_thinkwrap",
        "H2_corpus_denom_g6", "H3_doc_args_top60_g6", "H4_v3_combo_g6",
    ]
    print("\n=== 4-SEED TWO-STAGE OOS SUMMARY (Discovery [1337,2027] + Held-Out OOS [271,503]) ===")
    for a in arms_order:
        d = by_arm[a]
        s_all = [d[s]["unseen_bpb"] for s in (1337, 2027, 271, 503) if s in d]
        s1 = [d[s]["unseen_bpb"] for s in (1337, 2027) if s in d]
        s2 = [d[s]["unseen_bpb"] for s in (271, 503) if s in d]
        g_all = [d[s]["mem_gap"] for s in (1337, 2027, 271, 503) if s in d]
        print(
            f"  {a:24s} | n={len(s_all)} | S1={np.mean(s1):.5f} | S2_OOS={np.mean(s2):.5f} | "
            f"4-seed={np.mean(s_all):.5f} | gap={np.mean(g_all):.5f}"
        )


if __name__ == "__main__":
    main()
