"""4-Seed Stratified (64% Py + 36% ML) Repo-Disjoint Single-Factor Ablation:
Group B `<tool_args>` Logit-Marginal Prior (`ArgsOnly-LSE0` + `Sqrt-Repo-Balanced`)
on Unlooped 1-Pass Inkling 2 Mini (`loop_num_passes = 1`, `#8720482`, `0` `/data/dev` reads).

Single-factor ladder on top of our winning `D2_kept_uniform` curated extra mix:
  - P0_no_bias                 : zero head_bias (exact exp11/exp12 baseline)
  - P1_raw_args_lse0           : frozen ArgsOnly-LSE0(mpt=8.0) from unweighted non-holdout `<tool_args>` counts
  - P2_sqrt_repo_args_lse0     : frozen Sqrt-Repo-Balanced ArgsOnly-LSE0(mpt=8.0) (`1/sqrt(repo_args_toks)`, sr-22/exp13)
  - P3_learnable_sqrt_args_lse0: learnable head_bias initialized to Sqrt-Repo-Balanced ArgsOnly-LSE0(mpt=8.0)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import collections
import concurrent.futures
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

EXP12_DIR = os.path.dirname(os.path.abspath(__file__))
EXP11_ABL_DIR = "/workspace/exp11_inkling_groupb/ablations"
EXP11_RECIPE_DIR = "/workspace/exp11_inkling_groupb/recipe"
sys.path.insert(0, EXP11_ABL_DIR)
sys.path.insert(0, EXP11_RECIPE_DIR)

_ew_spec = importlib.util.spec_from_file_location(
    "extra_worker_v5", os.path.join(EXP12_DIR, "recipe", "extra_worker.py")
)
EW5 = importlib.util.module_from_spec(_ew_spec)
_ew_spec.loader.exec_module(EW5)

import run_inkling1p_groupb_ablation as BASE  # noqa: E402
import ablate_extra_v4_inkling1p as EXV4  # noqa: E402
import ablate_t0_share_stratified as STRAT  # noqa: E402
import ablate_dsir_domain_match as DM  # noqa: E402


@dataclass(frozen=True)
class PriorArm:
    name: str
    bias_mode: str  # "none" | "raw_frozen" | "sqrt_repo_frozen" | "sqrt_repo_learnable"
    mpt: float = 8.0


ARMS = [
    PriorArm("P0_no_bias",                  bias_mode="none"),
    PriorArm("P1_raw_args_lse0",            bias_mode="raw_frozen",          mpt=8.0),
    PriorArm("P2_sqrt_repo_args_lse0",      bias_mode="sqrt_repo_frozen",    mpt=8.0),
    PriorArm("P3_learnable_sqrt_args_lse0", bias_mode="sqrt_repo_learnable", mpt=8.0),
]

_GLOBAL_CACHE = None


def _compute_args_lse0_bias(prim_docs, V: int, eos_id: int, mpt: float, repo_balance: bool) -> torch.Tensor:
    repo_mass = collections.defaultdict(float)
    if repo_balance:
        for d in prim_docs:
            ids = d["ids"]
            cats = d["cats"]
            if len(ids) < 2:
                continue
            tgt = ids[1:]
            inp = ids[:-1]
            m = (cats[1:] == 4) & (inp != eos_id) & (tgt != eos_id)
            nm = int(np.count_nonzero(m))
            if nm > 0:
                rk = d.get("repo", "") or ""
                repo_mass[rk] += float(nm)

    counts = np.zeros(V, dtype=np.float64)
    for d in prim_docs:
        ids = d["ids"]
        cats = d["cats"]
        if len(ids) < 2:
            continue
        tgt = ids[1:]
        inp = ids[:-1]
        m = (cats[1:] == 4) & (inp != eos_id) & (tgt != eos_id)
        if np.any(m):
            bc = np.bincount(tgt[m].astype(np.int64, copy=False), minlength=V)[:V]
            w_d = 1.0
            if repo_balance:
                rk = d.get("repo", "") or ""
                w_d = 1.0 / math.sqrt(max(1.0, repo_mass.get(rk, 1.0)))
            counts += w_d * bc

    tot = float(counts.sum())
    if tot <= 0.0:
        return torch.zeros(V, dtype=torch.float32)
    scaled = counts * ((float(mpt) * float(V)) / tot)
    b = np.log(scaled + 1.0) - math.log((float(mpt) + 1.0) * float(V))
    return torch.from_numpy(b.astype(np.float32))


@torch.no_grad()
def _eval_with_bias(wrapper, head_bias, eval_docs, T: int, bos_id: int, eos_id: int):
    wrapper.eval()
    W = wrapper.base.lm_head.weight
    ln2 = math.log(2.0)
    tot_arg_bits = 0.0
    tot_arg_bytes = 0
    tot_all_bits = 0.0
    tot_all_bytes = 0

    rows = []
    meta = []
    for doc in eval_docs:
        ids_np = doc["ids"]
        in_arg = doc["in_arg_tok"]
        if len(ids_np) < 2:
            continue
        for lo, hi, s, ab, tb in doc["wins"]:
            row = np.full(T, bos_id, dtype=np.int64)
            L_w = hi - lo
            row[:L_w] = ids_np[lo:hi]
            if L_w < T:
                row[L_w] = eos_id
            rows.append(row)
            meta.append((ids_np, in_arg, lo, hi, s, ab, tb))

    if not rows:
        wrapper.train()
        return 0.0, 0.0, 0, 0

    pad_2d = np.stack(rows, axis=0)
    bs = 16
    for i0 in range(0, len(rows), bs):
        batch_t = torch.from_numpy(pad_2d[i0:i0 + bs])
        h_all = wrapper.hidden(batch_t).view(len(batch_t), T, -1)
        for bi, (ids_np, in_arg, lo, hi, s, ab, tb) in enumerate(meta[i0:i0 + bs]):
            t_lo = max(s - lo, 1)
            t_hi = hi - lo
            if t_hi <= t_lo:
                continue
            pred_h = h_all[bi, t_lo - 1:t_hi - 1]
            tgt_t = torch.from_numpy(ids_np[lo + t_lo:lo + t_hi].astype(np.int64, copy=False))
            logits = F.linear(pred_h, W, head_bias)
            nll = F.cross_entropy(logits, tgt_t, reduction="none").numpy() / ln2
            arg_m = in_arg[lo + t_lo:lo + t_hi]
            tot_arg_bits += float(nll[arg_m].sum())
            tot_arg_bytes += int(ab)
            tot_all_bits += float(nll.sum())
            tot_all_bytes += int(tb)

    wrapper.train()
    return (
        tot_arg_bits / max(1, tot_arg_bytes),
        tot_all_bits / max(1, tot_all_bytes),
        tot_arg_bytes,
        tot_all_bytes,
    )


def _run_one(payload):
    arm, seed, steps, B, T = payload
    cache = _GLOBAL_CACHE
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 40013)

    bpe = cache["bpe"]
    prim_docs = cache["prim_docs"]
    t0_by_sub = cache["t0_by_sub"]
    t1_by_sub = cache["t1_by_sub"]
    t0_subs = cache["t0_subs"]
    t1_subs = cache["t1_subs"]
    val_py_docs = cache["val_py_docs"]
    val_ml_docs = cache["val_ml_docs"]
    seen_eval_docs = cache["seen_eval_docs"]
    bos_id, eos_id = int(bpe.bos_id), int(bpe.eos_id)

    w0 = np.full(len(t0_subs), 1.0 / len(t0_subs), dtype=np.float64)
    w1 = np.full(len(t1_subs), 1.0 / len(t1_subs), dtype=np.float64)

    cfg = dict(
        vocab=bpe.vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
        layers=4,
        hidden=96,
        mlp_dim=256,
        heads=4,
        kv_heads=2,
        head_dim=24,
        d_rel=16,
        rel_ext=128,
        window=128,
        sliding_window_every_n=2,
        n_layers_per_attn_res_block=1,
        loop_start=1,
        loop_end=3,
        loop_num_passes=1,
        seq_len=T,
        eps=1e-6,
        qk_clip=12.0,
        rel_clip=12.0,
        gate_cap=12.0,
        up_cap=12.0,
        sconv_k=4,
        sconv_init_std=0.02,
        log_scaling_n_floor=256.0,
        log_scaling_alpha=0.1,
    )
    wrapper = BASE.UnloopedInklingCPU(cfg)
    wrapper.init_weights(seed)
    wrapper.train()

    head_bias = None
    extra_params = []
    if arm.bias_mode == "raw_frozen":
        head_bias = cache["bias_raw"].clone()
    elif arm.bias_mode == "sqrt_repo_frozen":
        head_bias = cache["bias_sqrt"].clone()
    elif arm.bias_mode == "sqrt_repo_learnable":
        head_bias = torch.nn.Parameter(cache["bias_sqrt"].clone())
        extra_params.append(head_bias)

    param_groups = [{"params": list(wrapper.parameters()), "lr": 3.5e-3, "weight_decay": 0.05}]
    if extra_params:
        param_groups.append({"params": extra_params, "lr": 3.5e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    cat_w_lut = np.array([0.05, 0.35, 1.00, 1.50, 3.00], dtype=np.float32)

    n_prim = len(prim_docs)
    extra_body_p, t0_share, anneal_start, zero_frac = 0.52, 0.55, 0.72, 0.78

    for step in range(steps):
        frac = step / max(1, steps - 1)
        if frac < 0.08:
            lr_mult = (step + 1) / max(1, int(0.08 * steps))
        elif frac < 0.72:
            lr_mult = 1.0
        else:
            lr_mult = max(0.05, 1.0 - 0.95 * (frac - 0.72) / 0.28)
        for pg in opt.param_groups:
            pg["lr"] = 3.5e-3 * lr_mult

        if frac >= zero_frac:
            p_ex = 0.0
        elif frac <= anneal_start:
            p_ex = extra_body_p
        else:
            p_ex = extra_body_p * (zero_frac - frac) / max(1e-6, zero_frac - anneal_start)

        xb = np.empty((B, T), dtype=np.int64)
        wb = np.empty((B, T - 1), dtype=np.float32)
        for bi in range(B):
            if p_ex > 0.0 and rng.random() < p_ex:
                if rng.random() < t0_share:
                    doc, _ = DM._sample_weighted_doc(t0_by_sub, t0_subs, w0, rng)
                else:
                    doc, _ = DM._sample_weighted_doc(t1_by_sub, t1_subs, w1, rng)
            else:
                doc = prim_docs[int(rng.integers(0, n_prim))]
            x_row, c_row, warm = EXV4._sample_window_from_doc(doc, T, rng, bos_id, eos_id)
            xb[bi] = x_row
            w_row = cat_w_lut[c_row[1:]]
            if warm > 0:
                w_row[:warm] = 0.0
            eos_pad = (x_row[1:] == eos_id) & (x_row[:-1] == eos_id)
            w_row[eos_pad] = 0.0
            wb[bi] = w_row

        ids_t = torch.from_numpy(xb)
        tgt_t = ids_t[:, 1:].reshape(-1)
        w_t = torch.from_numpy(wb).reshape(-1)

        opt.zero_grad(set_to_none=True)
        h = wrapper.hidden(ids_t)
        h_pred = h.view(B, T, -1)[:, :-1, :].reshape(-1, cfg["hidden"])
        logits = F.linear(h_pred, wrapper.base.lm_head.weight, head_bias)
        ce = F.cross_entropy(logits, tgt_t, reduction="none")
        loss = (ce * w_t).sum() / w_t.sum().clamp(min=1.0)
        loss.backward()
        all_p = list(wrapper.parameters()) + extra_params
        torch.nn.utils.clip_grad_norm_(all_p, 1.0)
        opt.step()

    unseen_py, py_all, py_ab, py_tb = _eval_with_bias(wrapper, head_bias, val_py_docs, T, bos_id, eos_id)
    unseen_ml, ml_all, ml_ab, ml_tb = _eval_with_bias(wrapper, head_bias, val_ml_docs, T, bos_id, eos_id)
    unseen_arg = (unseen_py * py_ab + unseen_ml * ml_ab) / max(1, py_ab + ml_ab)
    unseen_all = (py_all * py_tb + ml_all * ml_tb) / max(1, py_tb + ml_tb)
    seen_arg, _, _, _ = _eval_with_bias(wrapper, head_bias, seen_eval_docs, T, bos_id, eos_id)
    lse_end = float(torch.logsumexp(head_bias.detach().double(), dim=0).item()) if head_bias is not None else 0.0
    return {
        "arm": arm.name,
        "seed": seed,
        "unseen_arg_bpb": float(unseen_arg),
        "unseen_py_bpb": float(unseen_py),
        "unseen_ml_bpb": float(unseen_ml),
        "unseen_all_bpb": float(unseen_all),
        "seen_arg_bpb": float(seen_arg),
        "mem_gap": float(unseen_arg - seen_arg),
        "bias_lse_end": round(lse_end, 4),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    global _GLOBAL_CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=384)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--per_subset_docs", type=int, default=56)
    ap.add_argument("--seeds", type=str, default="42,137,271,503")
    ap.add_argument("--out_json", type=str, default=os.path.join(EXP12_DIR, "args_lse0_results.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    train_dir = "/data/train"
    train_jsonl = os.path.join(train_dir, "sessions.jsonl.gz")
    extra_root = os.path.join(train_dir, "extra")

    prim_raw, val_py_raw, val_ml_raw = STRAT._build_stratified_primary(train_dir)
    val_raw = val_py_raw + val_ml_raw
    hold_repos_canon = {EW5._canon_repo_key(d["repo"]) for d in val_raw if EW5._canon_repo_key(d["repo"])}
    prim_repos_canon = {EW5._canon_repo_key(d["repo"]) for d in prim_raw if EW5._canon_repo_key(d["repo"])}
    assert len(prim_repos_canon & hold_repos_canon) == 0, "Train/val repo overlap!"

    bpe = BASE.MacroAwareBPE(prim_raw, vocab_size=4096, use_sys_macro=False)
    t0_subs, t1_subs, norm_specs = EW5._discover_extra_tiers(
        train_jsonl, extra_root, naive_mode=False, extra_norm_v3=True, return_weights=False,
    )
    prim_docs = EXV4._encode_doc_list(bpe, [("primary", d["text"]) for d in prim_raw], mask_empty_args=False)
    for enc, raw in zip(prim_docs, prim_raw):
        enc["repo"] = EW5._canon_repo_key(raw["repo"])

    def _mk_eval_doc(d):
        from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, span_bytes
        txt = d["text"]
        sp = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        ids_np, offs, _ = bpe.encode_with_offsets_and_cats(txt)
        if len(ids_np) > 0 and int(ids_np[-1]) == int(bpe.eos_id):
            ids_np = ids_np[:-1]
            offs = offs[:-1]
        n = len(ids_np)
        in_arg_ch = np.zeros(len(txt), dtype=bool)
        for cs, ce in sp:
            in_arg_ch[cs:ce] = True
        in_arg_tok = np.zeros(n, dtype=bool)
        for ti in range(1, n):
            cs, ce = offs[ti]
            if ce > cs and np.any(in_arg_ch[cs:ce]):
                in_arg_tok[ti] = True
        T_ev = int(args.seq_len)
        stride = max(1, T_ev // 2)
        if n <= T_ev:
            starts = [0]
        elif n <= T_ev + stride:
            starts = [0, stride]
        else:
            starts = [0, n - T_ev]
        wins = []
        for wi, lo in enumerate(starts):
            hi = min(lo + T_ev, n)
            s = lo if wi == 0 else min(lo + stride, hi)
            t_lo = max(s, 1)
            if hi <= t_lo:
                continue
            c_lo = int(offs[t_lo][0])
            c_hi = int(offs[hi - 1][1])
            cov_sp = [(max(cs, c_lo), min(ce, c_hi)) for cs, ce in sp if min(ce, c_hi) > max(cs, c_lo)]
            ab = int(span_bytes(txt, cov_sp)) if cov_sp else 0
            tb = len(txt[c_lo:c_hi].encode("utf-8"))
            wins.append((lo, hi, s, ab, tb))
        return {"ids": ids_np.astype(np.int64, copy=False), "in_arg_tok": in_arg_tok, "wins": wins, "repo": d["repo"]}

    val_py_docs = [_mk_eval_doc(d) for d in val_py_raw]
    val_ml_docs = [_mk_eval_doc(d) for d in val_ml_raw]
    seen_eval_docs = [_mk_eval_doc(d) for d in prim_raw[:24]]

    t0_by_sub, t1_by_sub = {}, {}
    for sub in t0_subs:
        rows, _, _ = DM._load_subset_docs(extra_root, sub, norm_specs.get(sub), hold_repos_canon, args.per_subset_docs, False)
        t0_by_sub[sub] = EXV4._encode_doc_list(bpe, [(s, txt) for s, txt, _ in rows], mask_empty_args=True, scale_extra=True)
    for sub in t1_subs:
        rows, _, _ = DM._load_subset_docs(extra_root, sub, norm_specs.get(sub), hold_repos_canon, args.per_subset_docs, False)
        t1_by_sub[sub] = EXV4._encode_doc_list(bpe, [(s, txt) for s, txt, _ in rows], mask_empty_args=True, scale_extra=True)

    V = bpe.vocab_size
    eos_id = int(bpe.eos_id)
    bias_raw = _compute_args_lse0_bias(prim_docs, V, eos_id, mpt=8.0, repo_balance=False)
    bias_sqrt = _compute_args_lse0_bias(prim_docs, V, eos_id, mpt=8.0, repo_balance=True)
    lse_raw = float(torch.logsumexp(bias_raw.double(), dim=0).item())
    lse_sqrt = float(torch.logsumexp(bias_sqrt.double(), dim=0).item())
    print(
        f"[setup] {time.perf_counter()-t0:.1f}s | prim={len(prim_docs)} val_py={len(val_py_docs)} val_ml={len(val_ml_docs)} "
        f"| bias_raw range=[{bias_raw.min():.2f},{bias_raw.max():.2f}] lse={lse_raw:+.2e} "
        f"| bias_sqrt range=[{bias_sqrt.min():.2f},{bias_sqrt.max():.2f}] lse={lse_sqrt:+.2e}",
        flush=True,
    )

    _GLOBAL_CACHE = {
        "bpe": bpe,
        "prim_docs": prim_docs,
        "t0_by_sub": t0_by_sub,
        "t1_by_sub": t1_by_sub,
        "t0_subs": t0_subs,
        "t1_subs": t1_subs,
        "val_py_docs": val_py_docs,
        "val_ml_docs": val_ml_docs,
        "seen_eval_docs": seen_eval_docs,
        "bias_raw": bias_raw,
        "bias_sqrt": bias_sqrt,
    }

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    jobs = [(arm, seed, args.steps, args.batch, args.seq_len) for seed in seeds for arm in ARMS]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"  done s={r['seed']:3d} {r['arm']:28s} arg={r['unseen_arg_bpb']:.5f} "
                f"(py={r['unseen_py_bpb']:.5f} ml={r['unseen_ml_bpb']:.5f}) "
                f"gap={r['mem_gap']:+.5f} lse={r['bias_lse_end']:+.3f} ({r['wall_s']:.1f}s)",
                flush=True,
            )

    by_arm = collections.defaultdict(dict)
    for r in results:
        by_arm[r["arm"]][r["seed"]] = r

    base_arm = "P0_no_bias"
    summary = {}
    print("\n=== 4-SEED SUMMARY (vs P0_no_bias) ===", flush=True)
    for arm in ARMS:
        nm = arm.name
        vals = [by_arm[nm][s]["unseen_arg_bpb"] for s in seeds]
        pys = [by_arm[nm][s]["unseen_py_bpb"] for s in seeds]
        mls = [by_arm[nm][s]["unseen_ml_bpb"] for s in seeds]
        gaps = [by_arm[nm][s]["mem_gap"] for s in seeds]
        diffs = [by_arm[nm][s]["unseen_arg_bpb"] - by_arm[base_arm][s]["unseen_arg_bpb"] for s in seeds]
        mean_d = float(np.mean(diffs))
        se_d = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
        wins = sum(1 for x in diffs if x < 0.0)
        summary[nm] = {
            "mean_all": float(np.mean(vals)),
            "mean_py": float(np.mean(pys)),
            "mean_ml": float(np.mean(mls)),
            "mean_gap": float(np.mean(gaps)),
            "delta_vs_p0": mean_d,
            "se_vs_p0": se_d,
            "wins_vs_p0": f"{wins}/{len(seeds)}",
        }
        print(
            f"{nm:28s} | all={np.mean(vals):.5f} (py={np.mean(pys):.5f} ml={np.mean(mls):.5f}) "
            f"| d_vs_P0={mean_d:+.5f} +/- {se_d:.5f} ({wins}/{len(seeds)}) | gap={np.mean(gaps):+.5f}",
            flush=True,
        )

    out = {"args": vars(args), "summary": summary, "runs": sorted(results, key=lambda x: (x["seed"], x["arm"]))}
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {args.out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
