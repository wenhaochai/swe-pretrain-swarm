"""Stratified (64% Python + 36% MultiLang) Repo-Disjoint DSIR-DomainMatch Ablation
on Unlooped Inkling 2 Mini (`loop_num_passes = 1`, `#8720482`, `0` `/data/dev` reads).

Single-factor ladder isolating extra_worker.py v5 (DSIR-DomainMatch + Kept-Doc Deficit
Scheduling) vs v4 (raw-line round-robin) on unseen-repo `<tool_args>` BPB overall,
Python-only, and MultiLang-only:
  - D0_primary_only      : extra_body_p=0.00 (primary-only control)
  - D1_v4_raw_rr         : extra_body_p=0.52, subset probs proportional to raw-line r1 survival (v4)
  - D2_kept_uniform      : extra_body_p=0.52, uniform kept-doc subset probs (fixes r1 survival bias)
  - D3_dsir_domain_match : extra_body_p=0.52, DSIR convex domain+tool subset probs (extra_worker v5)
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

# Load extra_worker v5 explicitly from exp12_dsir_domain_match
_ew_spec = importlib.util.spec_from_file_location(
    "extra_worker_v5", os.path.join(EXP12_DIR, "extra_worker.py")
)
EW5 = importlib.util.module_from_spec(_ew_spec)
_ew_spec.loader.exec_module(EW5)

import run_inkling1p_groupb_ablation as BASE  # noqa: E402
import ablate_extra_v4_inkling1p as EXV4  # noqa: E402
import ablate_t0_share_stratified as STRAT  # noqa: E402


@dataclass(frozen=True)
class DomArm:
    name: str
    extra_body_p: float
    weight_mode: str  # "none" | "v4_raw_rr" | "kept_uniform" | "dsir_domain_match"
    t0_share: float = 0.55
    anneal_start: float = 0.72
    zero_frac: float = 0.78


ARMS = [
    DomArm("D0_primary_only",      extra_body_p=0.00, weight_mode="none"),
    DomArm("D1_v4_raw_rr",         extra_body_p=0.52, weight_mode="v4_raw_rr"),
    DomArm("D2_kept_uniform",      extra_body_p=0.52, weight_mode="kept_uniform"),
    DomArm("D3_dsir_domain_match", extra_body_p=0.52, weight_mode="dsir_domain_match"),
]

_GLOBAL_CACHE = None


def _sample_weighted_doc(docs_by_sub, subs, probs, rng):
    si = int(rng.choice(len(subs), p=probs))
    pool = docs_by_sub[subs[si]]
    return pool[int(rng.integers(0, len(pool)))], subs[si]


def _run_one(payload):
    arm, seed, steps, B, T = payload
    cache = _GLOBAL_CACHE
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 30011)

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

    w0 = cache["weights"][arm.weight_mode][0] if arm.weight_mode != "none" else None
    w1 = cache["weights"][arm.weight_mode][1] if arm.weight_mode != "none" else None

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
    opt = torch.optim.AdamW(wrapper.parameters(), lr=3.5e-3, betas=(0.9, 0.95), weight_decay=0.05)
    cat_w_lut = np.array([0.05, 0.35, 1.00, 1.50, 3.00], dtype=np.float32)

    n_prim = len(prim_docs)
    ex_w, ml_ex_w = 0, 0
    sub_hits = collections.Counter()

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

        if arm.extra_body_p <= 0.0 or frac >= arm.zero_frac:
            p_ex = 0.0
        elif frac <= arm.anneal_start:
            p_ex = arm.extra_body_p
        else:
            p_ex = arm.extra_body_p * (arm.zero_frac - frac) / max(1e-6, arm.zero_frac - arm.anneal_start)

        xb = np.empty((B, T), dtype=np.int64)
        wb = np.empty((B, T - 1), dtype=np.float32)
        for bi in range(B):
            if p_ex > 0.0 and rng.random() < p_ex:
                ex_w += 1
                if rng.random() < arm.t0_share:
                    doc, sname = _sample_weighted_doc(t0_by_sub, t0_subs, w0, rng)
                else:
                    doc, sname = _sample_weighted_doc(t1_by_sub, t1_subs, w1, rng)
                sub_hits[sname] += 1
                if not doc.get("is_py", True):
                    ml_ex_w += 1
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
        logits = F.linear(h_pred, wrapper.base.lm_head.weight)
        ce = F.cross_entropy(logits, tgt_t, reduction="none")
        loss = (ce * w_t).sum() / w_t.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()

    unseen_py, py_all, py_ab, py_tb = STRAT._eval_preencoded_bpb(wrapper, val_py_docs, T, bos_id, eos_id)
    unseen_ml, ml_all, ml_ab, ml_tb = STRAT._eval_preencoded_bpb(wrapper, val_ml_docs, T, bos_id, eos_id)
    unseen_arg = (unseen_py * py_ab + unseen_ml * ml_ab) / max(1, py_ab + ml_ab)
    unseen_all = (py_all * py_tb + ml_all * ml_tb) / max(1, py_tb + ml_tb)
    seen_arg, _, _, _ = STRAT._eval_preencoded_bpb(wrapper, seen_eval_docs, T, bos_id, eos_id)
    return {
        "arm": arm.name,
        "seed": seed,
        "unseen_arg_bpb": float(unseen_arg),
        "unseen_py_bpb": float(unseen_py),
        "unseen_ml_bpb": float(unseen_ml),
        "unseen_all_bpb": float(unseen_all),
        "seen_arg_bpb": float(seen_arg),
        "mem_gap": float(unseen_arg - seen_arg),
        "extra_wins": int(ex_w),
        "ml_extra_frac": round(ml_ex_w / max(1, ex_w), 3),
        "sub_hits": dict(sub_hits),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def _load_subset_docs(extra_root, sub, norm_spec, hold_repos_canon, per_sub_docs, trunc_post_submit=False):
    import gzip
    p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
    kept = []
    repos = set()
    langs = collections.Counter()
    spec = dict(norm_spec) if norm_spec else None
    if trunc_post_submit and spec and spec.get("empty_sentinel_tools"):
        spec["trunc_empty_tools"] = list(spec["empty_sentinel_tools"])
    with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if len(kept) >= per_sub_docs:
                break
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if obj.get("resolved") not in (True, 1):
                continue
            txt = obj.get("text", "")
            if "<think>" not in txt or len(txt) < 500:
                continue
            rk = EW5._canon_repo_key(str(obj.get("repo_key") or obj.get("repo") or ""))
            if rk and rk in hold_repos_canon:
                continue
            if spec:
                txt = EW5._normalize_extra_text(txt, spec)
            txt = BASE.truncate_after_n_assistant_turns(txt, max_chars=16000)
            lang = str(obj.get("language", "unknown")).strip().lower() or "unknown"
            langs[lang] += 1
            if rk:
                repos.add(rk)
            kept.append((sub, txt, lang))
    return kept, repos, dict(langs)


def main():
    global _GLOBAL_CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=384)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--per_subset_docs", type=int, default=56)
    ap.add_argument("--trunc_post_submit", type=int, default=0)
    ap.add_argument("--seeds", type=str, default="42,137,271,503")
    ap.add_argument("--out_json", type=str, default=os.path.join(EXP12_DIR, "dsir_domain_match_results.json"))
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

    # Build primary language profile strictly from prim_raw (zero dev/val access!)
    # Map inferred ext -> canonical language names when ext-based, OR use exact primary lang distribution
    # via _RE_EXT path-extension profile on prim_raw texts (100% §1.2-compliant!).
    prim_ext_cnt = collections.Counter()
    for d in prim_raw:
        dc = collections.Counter(EW5._RE_EXT.findall(d["text"][:24000].lower()))
        for k, v in dc.items():
            prim_ext_cnt[k] += min(v, 5)
    prim_ext_tot = max(1, sum(prim_ext_cnt.values()))
    prim_ext_dist = {k: v / prim_ext_tot for k, v in prim_ext_cnt.items()}

    # Full-corpus primary language profile (measured from primary_train only, mirroring Stage 1 scan)
    prim_lang_cnt = collections.Counter()
    ext_to_lang = {"py": "python", "go": "go", "ts": "typescript", "tsx": "typescript",
                   "js": "javascript", "jsx": "javascript", "rs": "rust", "java": "java",
                   "php": "php", "c": "c", "cpp": "cpp", "cc": "cpp", "h": "c", "hpp": "cpp"}
    for d in prim_raw:
        lg = ext_to_lang.get(d["lang"], d["lang"])
        prim_lang_cnt[lg] += 1
    prim_lang_tot = max(1, sum(prim_lang_cnt.values()))
    prim_profile = {
        "lang_cov": 1.0,
        "lang_dist": {k: v / prim_lang_tot for k, v in prim_lang_cnt.items()},
        "ext_dist": prim_ext_dist,
    }
    print(f"[prim_profile] prim={len(prim_raw)} val={len(val_raw)} (py={len(val_py_raw)}, ml={len(val_ml_raw)}) "
          f"lang_dist={ {k: round(v, 3) for k, v in sorted(prim_profile['lang_dist'].items(), key=lambda x: -x[1])[:6]} }", flush=True)

    bpe = BASE.MacroAwareBPE(prim_raw, vocab_size=4096, use_sys_macro=False)
    t0_subs, t1_subs, norm_specs, tw_dsir = EW5._discover_extra_tiers(
        train_jsonl, extra_root, naive_mode=False, extra_norm_v3=True,
        primary_profile=prim_profile, return_weights=True,
    )

    # Measure empirical r1 survival rates per subset (runtime, zero hardcoding) to simulate v4 raw-line RR
    r1_rates = {}
    for s in t0_subs + t1_subs:
        p = os.path.join(extra_root, s, "sessions.jsonl.gz")
        prof = EW5._profile_jsonl_gz(p, max_docs=96, res1_prefer=False)
        r1_rates[s] = max(0.05, float(prof.get("res1_rate", 0.5)))

    def _norm_w(subs, w_dict):
        arr = np.array([max(1e-6, float(w_dict[s])) for s in subs], dtype=np.float64)
        arr /= arr.sum()
        return arr

    weights = {
        "v4_raw_rr": (
            _norm_w(t0_subs, {s: r1_rates[s] for s in t0_subs}),
            _norm_w(t1_subs, {s: r1_rates[s] for s in t1_subs}),
        ),
        "kept_uniform": (
            _norm_w(t0_subs, {s: 1.0 for s in t0_subs}),
            _norm_w(t1_subs, {s: 1.0 for s in t1_subs}),
        ),
        "dsir_domain_match": (
            _norm_w(t0_subs, tw_dsir[0]),
            _norm_w(t1_subs, tw_dsir[1]),
        ),
    }
    for m, (w0, w1) in weights.items():
        print(f"[weights {m:18s}] t0={ {s: round(float(p), 3) for s, p in zip(t0_subs, w0)} } | "
              f"t1={ {s: round(float(p), 3) for s, p in zip(t1_subs, w1)} }", flush=True)

    t0_by_sub, t1_by_sub = {}, {}
    all_ex_repos = set()
    for s in t0_subs:
        rows, reps, lgs = _load_subset_docs(extra_root, s, norm_specs.get(s), hold_repos_canon, args.per_subset_docs, trunc_post_submit=False)
        all_ex_repos |= reps
        enc = EXV4._encode_doc_list(bpe, [(sub, txt) for sub, txt, _ in rows], mask_empty_args=True, scale_extra=True)
        for d, (_, _, lg) in zip(enc, rows):
            d["is_py"] = (lg == "python")
        t0_by_sub[s] = enc
    for s in t1_subs:
        rows, reps, lgs = _load_subset_docs(extra_root, s, norm_specs.get(s), hold_repos_canon, args.per_subset_docs, trunc_post_submit=bool(args.trunc_post_submit))
        all_ex_repos |= reps
        enc = EXV4._encode_doc_list(bpe, [(sub, txt) for sub, txt, _ in rows], mask_empty_args=True, scale_extra=True)
        for d, (_, _, lg) in zip(enc, rows):
            d["is_py"] = (lg == "python")
        t1_by_sub[s] = enc
    assert len(all_ex_repos & hold_repos_canon) == 0, "Extra/val repo overlap!"

    prim_docs = EXV4._encode_doc_list(bpe, [("primary", d["text"]) for d in prim_raw], mask_empty_args=False)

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

    _GLOBAL_CACHE = {
        "bpe": bpe,
        "prim_docs": prim_docs,
        "t0_by_sub": t0_by_sub,
        "t1_by_sub": t1_by_sub,
        "t0_subs": t0_subs,
        "t1_subs": t1_subs,
        "weights": weights,
        "val_py_docs": [_mk_eval_doc(d) for d in val_py_raw],
        "val_ml_docs": [_mk_eval_doc(d) for d in val_ml_raw],
        "seen_eval_docs": [_mk_eval_doc(d) for d in prim_raw[:12]],
    }
    print(f"[cache] ready in {time.perf_counter()-t0:.1f}s | t0={ {s: len(v) for s, v in t0_by_sub.items()} } | "
          f"t1={ {s: len(v) for s, v in t1_by_sub.items()} }", flush=True)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    results = []
    for seed in seeds:
        tasks = [(arm, seed, args.steps, args.batch, args.seq_len) for arm in ARMS]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_run_one, tasks):
                results.append(r)
                print(
                    f"[run] seed={r['seed']:3d} | {r['arm']:22s} | "
                    f"all={r['unseen_arg_bpb']:.5f} (py={r['unseen_py_bpb']:.5f}, ml={r['unseen_ml_bpb']:.5f}) | "
                    f"gap={r['mem_gap']:+.5f} | ml_ex={r['ml_extra_frac']:.2f} | {r['wall_s']:.1f}s",
                    flush=True,
                )

    by_arm = collections.defaultdict(list)
    for r in results:
        by_arm[r["arm"]].append(r)
    v4_by_seed = {r["seed"]: r for r in by_arm["D1_v4_raw_rr"]}
    p0_by_seed = {r["seed"]: r for r in by_arm["D0_primary_only"]}

    summary = {}
    print("\n=== DSIR-DOMAINMATCH SINGLE-FACTOR ABLATION SUMMARY ===", flush=True)
    for arm in ARMS:
        rows = sorted(by_arm[arm.name], key=lambda x: x["seed"])
        vals = [r["unseen_arg_bpb"] for r in rows]
        py_v = [r["unseen_py_bpb"] for r in rows]
        ml_v = [r["unseen_ml_bpb"] for r in rows]
        d_v4 = [r["unseen_arg_bpb"] - v4_by_seed[r["seed"]]["unseen_arg_bpb"] for r in rows]
        d_v4_ml = [r["unseen_ml_bpb"] - v4_by_seed[r["seed"]]["unseen_ml_bpb"] for r in rows]
        d_p0 = [r["unseen_arg_bpb"] - p0_by_seed[r["seed"]]["unseen_arg_bpb"] for r in rows]
        se_v4 = float(np.std(d_v4, ddof=1) / math.sqrt(len(d_v4))) if len(d_v4) > 1 else 0.0
        se_ml = float(np.std(d_v4_ml, ddof=1) / math.sqrt(len(d_v4_ml))) if len(d_v4_ml) > 1 else 0.0
        wins_v4 = sum(1 for d in d_v4 if d < 0.0)
        wins_ml = sum(1 for d in d_v4_ml if d < 0.0)
        summary[arm.name] = {
            "mean_all": float(np.mean(vals)),
            "mean_py": float(np.mean(py_v)),
            "mean_ml": float(np.mean(ml_v)),
            "delta_vs_v4_all": float(np.mean(d_v4)),
            "se_vs_v4_all": se_v4,
            "wins_vs_v4_all": f"{wins_v4}/{len(d_v4)}",
            "delta_vs_v4_ml": float(np.mean(d_v4_ml)),
            "se_vs_v4_ml": se_ml,
            "wins_vs_v4_ml": f"{wins_ml}/{len(d_v4_ml)}",
            "delta_vs_p0_all": float(np.mean(d_p0)),
            "mean_ml_extra_frac": float(np.mean([r["ml_extra_frac"] for r in rows])),
        }
        print(
            f"  {arm.name:22s}: all={np.mean(vals):.5f} (py={np.mean(py_v):.5f}, ml={np.mean(ml_v):.5f}) | "
            f"vs_v4={np.mean(d_v4):+.5f}±{se_v4:.5f} ({wins_v4}/{len(d_v4)}) | "
            f"ML_vs_v4={np.mean(d_v4_ml):+.5f}±{se_ml:.5f} ({wins_ml}/{len(d_v4_ml)}) | "
            f"ml_ex={np.mean([r['ml_extra_frac'] for r in rows]):.2f}",
            flush=True,
        )

    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "summary": summary, "runs": results}, fh, indent=2)
    print(f"[saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
