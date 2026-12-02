#!/usr/bin/env python3
"""
Controlled 2-Seed Group B Data-Efficiency Ablation on Locked exp16 C7_combo_all 1-Pass Inkling 2 Mini.
Zero /data/dev reads. Evaluates strictly on unseen-repo resolved=1 /data/train sessions
(matching /data/train/stats.json: 'heldout/dev successful only').

Isolates 4 Group B hypotheses:
  1. Primary resolved=0 weighting in multi-epoch repetition: G0 (0.16) vs G1 (1.00) vs G2 (0.00)
  2. Current Extra9 heuristic cooldown baseline: G3 vs G0
  3. Single-factor Anti-Loop Verbatim-Tool-Call Truncation/Filter: G4 vs G3
  4. Runtime Tool-Args 2-gram DSIR Reweighting (drop c8, boost b4/b1/c5/a/c4): G5 vs G4
  5. First-in-swarm b5 rescue with lossless <think>-wrapping vs raw b5: G6 vs G5 vs G7
"""
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/exp16_inkling2_1pass_groupb_nextt")
import ablate_exp16 as A16
import extra_streamer as ES
import inkling_model as IM
import lexical as LEX
import train as TR

TRAIN_PATH = "/data/train/sessions.jsonl.gz"
EXTRA_ROOT = "/data/train/extra"

_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_TOOL_HDR = "<|start_header_id|>tool<|end_header_id|>"
_EOT = "<|eot_id|>"
_RE_TC_SPAN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_RE_ARGS = re.compile(r'"arguments"\s*:\s*(\{.*\})', re.DOTALL)
_RE_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,31}|[0-9]+|[^\sA-Za-z0-9_]")
_RE_THINK_TC = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"think"\s*,\s*"arguments"\s*:\s*\{\s*"thought"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_ASST_TURN = re.compile(
    r"(<\|start_header_id\|>assistant<\|end_header_id\|>\n)(.*?)(<\|eot_id\|>)",
    re.DOTALL,
)
HASH_B = 8192


def _hash_ngrams(text: str, max_toks: int = 800):
    toks = _RE_TOK.findall(text)[:max_toks]
    out = []
    for i in range(len(toks) - 1):
        h = int.from_bytes(
            hashlib.blake2b((toks[i] + "\x01" + toks[i + 1]).encode("utf-8", "ignore"), digest_size=4).digest(),
            "little",
        ) % HASH_B
        out.append(h)
    return out


def normalize_b5_think_wrap(text: str) -> str:
    """Losslessly aligns non-<think> OpenHands trajectories (e.g. b5/b2) to primary <think> format:
    1) Wraps pre-<tool_call> assistant prose in `<think>\\n...\\n</think>\\n` when `<think>` is absent.
    2) Converts `<tool_call>{"name":"think","arguments":{"thought":"..."}}</tool_call>` + trivial tool_response into `<think>`.
    """
    if "<think>" in text:
        return text

    # First replace explicit `think` tool calls + their trivial `<tool_response>` turn with `<think>` prose
    def _repl_think_turn(m):
        raw_t = m.group(1)
        try:
            thought = json.loads('"' + raw_t + '"')
        except Exception:
            thought = raw_t
        return f"<think>\n{thought.strip()}\n</think>"

    text = _RE_THINK_TC.sub(_repl_think_turn, text)
    # Remove trivial `<|eot_id|><|start_header_id|>tool<|end_header_id|>\n<tool_response>Your thought has been logged.</tool_response><|eot_id|><|start_header_id|>assistant<|end_header_id|>\n`
    text = re.sub(
        r"</think><\|eot_id\|><\|start_header_id\|>tool<\|end_header_id\|>\s*<tool_response>[^<]{0,120}</tool_response><\|eot_id\|><\|start_header_id\|>assistant<\|end_header_id\|>\n",
        "</think>\n",
        text,
    )

    # Wrap pre-<tool_call> prose in every assistant turn that lacks `<think>`
    def _wrap_turn(m):
        hdr, body, eot = m.group(1), m.group(2), m.group(3)
        if "<think>" in body:
            return m.group(0)
        tc_pos = body.find("<tool_call>")
        if tc_pos <= 0:
            return m.group(0)
        prose = body[:tc_pos].strip()
        if not prose:
            return m.group(0)
        return f"{hdr}<think>\n{prose}\n</think>\n{body[tc_pos:]}{eot}"

    return _RE_ASST_TURN.sub(_wrap_turn, text)


def antiloop_truncate_and_filter(text: str, max_dup_frac: float = 0.10):
    """Runtime-adaptive verbatim tool-call anti-loop sanitizer:
    - Truncates session cleanly before the assistant turn containing a 2nd consecutive identical `<tool_call>`
      OR a 3rd overall verbatim repeat of an earlier `<tool_call>`.
    - Drops any remaining session with `dup_tc_frac > max_dup_frac` (for sessions with >= 4 tool calls).
    Returns `(cleaned_text, was_truncated, was_dropped)`.
    """
    u_pos = text.find("<|start_header_id|>user<|end_header_id|>")
    search_from = u_pos if u_pos >= 0 else 0
    seen_cnt = collections.Counter()
    prev_tc = None
    cut_pos = None
    n_tc = 0
    n_dup = 0
    for m in _RE_TC_SPAN.finditer(text, search_from):
        tc_s = m.group(1).strip()
        n_tc += 1
        c = seen_cnt[tc_s]
        if c >= 1:
            n_dup += 1
        if (prev_tc is not None and tc_s == prev_tc) or (c >= 2):
            asst_start = text.rfind(_ASST_HDR, search_from, m.start())
            if asst_start > search_from:
                cut_pos = asst_start
                break
        seen_cnt[tc_s] = c + 1
        prev_tc = tc_s

    was_trunc = False
    if cut_pos is not None:
        text = text[:cut_pos].rstrip()
        was_trunc = True
        # Recompute residual dup fraction after clean truncation
        seen2 = set()
        n_tc, n_dup = 0, 0
        for m in _RE_TC_SPAN.finditer(text, search_from):
            tc_s = m.group(1).strip()
            n_tc += 1
            if tc_s in seen2:
                n_dup += 1
            else:
                seen2.add(tc_s)

    if n_tc == 0 or len(text) < 800:
        return None, was_trunc, True
    if n_tc >= 4 and (n_dup / float(n_tc)) > max_dup_frac:
        return None, was_trunc, True
    return text, was_trunc, False


def load_primary_and_extra():
    """Loads repo-disjoint primary train + resolved=1 unseen eval + real extra subsets (0 /data/dev reads)."""
    t0 = time.perf_counter()
    by_repo = collections.defaultdict(list)
    with gzip.open(TRAIN_PATH, "rt", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= 650:
                break
            d = json.loads(line)
            txt = d.get("text") or ""
            if len(txt) < 1200 or "<tool_call>" not in txt:
                continue
            rk = ES.norm_repo_key(d.get("repo_key") or d.get("repo") or f"r_{i}")
            res = int(d.get("resolved", 0) in (1, True))
            by_repo[rk].append({"text": txt, "repo": rk, "resolved": res})

    repos = sorted(by_repo.keys())
    unseen_repos = set()
    unseen_eval = []
    # Pick 36 strictly repo-disjoint resolved=1 unseen eval sessions (matching stats.json eval rule)
    for idx, r in enumerate(repos):
        if idx % 3 == 0 and len(unseen_eval) < 36:
            r1s = [x for x in by_repo[r] if x["resolved"] == 1]
            if r1s:
                unseen_repos.add(r)
                unseen_eval.append(r1s[0])

    # Pick 90 primary train docs (both r1 and r0 in natural ratio) + 20 seen-repo r1 docs for mem_gap
    prim_train = []
    seen_eval = []
    for r in repos:
        if r in unseen_repos:
            continue
        docs = by_repo[r]
        if len(docs) >= 2 and len(seen_eval) < 20:
            r1s = [x for x in docs if x["resolved"] == 1]
            if r1s:
                seen_eval.append(r1s[0])
                for x in docs:
                    if x is not r1s[0] and len(prim_train) < 90:
                        prim_train.append(x)
                continue
        for x in docs:
            if len(prim_train) < 90:
                prim_train.append(x)

    n_r1 = sum(1 for x in prim_train if x["resolved"] == 1)
    n_r0 = len(prim_train) - n_r1
    print(
        f"[data] primary_train={len(prim_train)} (r1={n_r1}, r0={n_r0}), "
        f"seen_eval={len(seen_eval)}, unseen_eval_r1={len(unseen_eval)} (0 repo overlap)",
        flush=True,
    )

    # Fit shared CopyTikTok strictly on primary train texts
    fit_texts = [x["text"] for x in prim_train]
    ctok = A16.fit_small_copytiktok(fit_texts, target_vocab=1536)
    modal_sys = next(iter((getattr(ctok, "system_bodies", None) or {}).keys()), "")
    trunc_marker = ES.probe_primary_trunc_marker("/data/train", max_docs=48)

    # Build runtime tool-args 2-gram DSIR reference strictly from primary_train
    ref_counts = np.zeros(HASH_B, dtype=np.float64)
    for x in prim_train:
        ab = []
        for m in _RE_TC_SPAN.finditer(x["text"]):
            ma = _RE_ARGS.search(m.group(1))
            if ma:
                ab.append(ma.group(1))
        if ab:
            gs = _hash_ngrams("\n".join(ab))
            if gs:
                np.add.at(ref_counts, gs, 1.0)

    # Load real extra subsets (excluding unseen_repos strictly!)
    extra_subs = ["b4", "b1", "b3", "a", "c5", "c4", "c12", "c11", "c8", "b5"]
    extra_raw = {}
    bg_counts = np.zeros(HASH_B, dtype=np.float64)
    for sub in extra_subs:
        gz_p = os.path.join(EXTRA_ROOT, sub, "sessions.jsonl.gz")
        docs = []
        with gzip.open(gz_p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(docs) >= 64:
                    break
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                rk = ES.norm_repo_key(d.get("repo_key") or d.get("repo") or "")
                if rk and rk in unseen_repos:
                    continue
                txt = d.get("text") or ""
                if len(txt) < 1200 or "<tool_call>" not in txt:
                    continue
                if sub != "b5" and "<think>" not in txt:
                    continue
                # Respect resolved=1 priority (res0 kept at 0.25 to match res_mode=3)
                is_r1 = d.get("resolved") in (1, True)
                if (not is_r1) and (len(docs) % 4 != 0):
                    continue
                repo_raw = str(d.get("repo") or d.get("repo_key") or "")
                norm_txt = ES.normalize_extra_text(
                    txt, sub, modal_sys, mask_empty_args=True, repo_raw=repo_raw, trunc_marker=trunc_marker
                )
                docs.append({"text": norm_txt, "sub": sub, "resolved": int(is_r1)})
                ab = []
                for m in _RE_TC_SPAN.finditer(norm_txt):
                    ma = _RE_ARGS.search(m.group(1))
                    if ma:
                        ab.append(ma.group(1))
                if ab:
                    gs = _hash_ngrams("\n".join(ab))
                    if gs:
                        np.add.at(bg_counts, gs, 1.0)
        extra_raw[sub] = docs

    # Compute exact runtime DSIR LLR per subset strictly against primary_train
    ref_lp = np.log((ref_counts + 1.0) / (ref_counts.sum() + HASH_B))
    bg_lp = np.log((bg_counts + 1.0) / (bg_counts.sum() + HASH_B))
    dsir_by_sub = {}
    dup_by_sub = {}
    for sub in extra_subs:
        llrs = []
        t_tc, d_tc = 0, 0
        for doc in extra_raw[sub]:
            seen = set()
            ab = []
            for m in _RE_TC_SPAN.finditer(doc["text"]):
                s = m.group(1).strip()
                t_tc += 1
                if s in seen:
                    d_tc += 1
                else:
                    seen.add(s)
                ma = _RE_ARGS.search(s)
                if ma:
                    ab.append(ma.group(1))
            if ab:
                gs = _hash_ngrams("\n".join(ab))
                if gs:
                    llrs.append(float((ref_lp[gs] - bg_lp[gs]).mean()))
        dsir_by_sub[sub] = float(np.mean(llrs)) if llrs else -1.0
        dup_by_sub[sub] = 100.0 * d_tc / max(1, t_tc)

    print("[dsir runtime probe vs primary_train]:", flush=True)
    for sub in sorted(extra_subs, key=lambda s: -dsir_by_sub[s]):
        print(f"  {sub:4s}: n={len(extra_raw[sub]):2d}, DSIR_LLR={dsir_by_sub[sub]:+.4f}, dupTC={dup_by_sub[sub]:5.2f}%", flush=True)

    # Pre-tokenize primary, seen, unseen, and extra variants (raw, antiloop, b5_thinkwrap+antiloop)
    prim_tok = A16.tokenize_and_tag([x["text"] for x in prim_train], ctok, max_toks_per_doc=1536)
    for d, x in zip(prim_tok, prim_train):
        d["resolved"] = x["resolved"]
    seen_tok = A16.tokenize_and_tag([x["text"] for x in seen_eval], ctok, max_toks_per_doc=1536)
    unseen_tok = A16.tokenize_and_tag([x["text"] for x in unseen_eval], ctok, max_toks_per_doc=1536)

    extra_tok_raw = {}
    extra_tok_clean = {}
    trunc_stats = {}
    for sub in extra_subs:
        extra_tok_raw[sub] = A16.tokenize_and_tag([x["text"] for x in extra_raw[sub]], ctok, max_toks_per_doc=1536)
        cleaned = []
        n_tr, n_dr = 0, 0
        for x in extra_raw[sub]:
            txt = normalize_b5_think_wrap(x["text"]) if sub == "b5" else x["text"]
            c_txt, wt, wd = antiloop_truncate_and_filter(txt, max_dup_frac=0.10)
            n_tr += int(wt)
            n_dr += int(wd)
            if c_txt is not None:
                cleaned.append(c_txt)
        extra_tok_clean[sub] = A16.tokenize_and_tag(cleaned, ctok, max_toks_per_doc=1536)
        trunc_stats[sub] = (len(extra_raw[sub]), len(cleaned), n_tr, n_dr)

    # Also keep b5_raw + antiloop (WITHOUT <think> wrap) to isolate <think> wrap cleanly in G7!
    b5_raw_clean = []
    for x in extra_raw["b5"]:
        c_txt, _, _ = antiloop_truncate_and_filter(x["text"], max_dup_frac=0.10)
        if c_txt is not None:
            b5_raw_clean.append(c_txt)
    extra_tok_clean["b5_raw"] = A16.tokenize_and_tag(b5_raw_clean, ctok, max_toks_per_doc=1536)

    print("[antiloop stats (in -> kept, truncated, dropped)]:", trunc_stats, flush=True)
    print(f"[data] ready in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "ctok": ctok,
        "prim_tok": prim_tok,
        "seen_tok": seen_tok,
        "unseen_tok": unseen_tok,
        "extra_tok_raw": extra_tok_raw,
        "extra_tok_clean": extra_tok_clean,
        "dsir_by_sub": dsir_by_sub,
        "dup_by_sub": dup_by_sub,
    }


def _sample_window(docs, weights_cdf, rng, T):
    u = rng.random()
    idx = int(np.searchsorted(weights_cdf, u, side="right"))
    if idx >= len(docs):
        idx = len(docs) - 1
    d = docs[idx]
    ids = d["ids"]
    am = d["arg_mask"]
    L = len(ids)
    if L <= T + 1:
        x = np.zeros(T, dtype=np.int64)
        y = np.zeros(T, dtype=np.int64)
        w = np.ones(T, dtype=np.float32)
        n = L - 1
        x[:n] = ids[:n]
        y[:n] = ids[1:L]
        w[:n] = np.where(am[1:L], 4.0, 1.0)
        return x, y, w
    s = int(rng.randint(0, L - T - 1))
    x = ids[s : s + T].astype(np.int64)
    y = ids[s + 1 : s + T + 1].astype(np.int64)
    w = np.where(am[s + 1 : s + T + 1], 4.0, 1.0).astype(np.float32)
    return x, y, w


def run_arm(task):
    arm, seed, payload = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = dict(payload["base_cfg"])
    t0 = time.perf_counter()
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

    # Configure primary weights & extra pool per arm
    res0_rel = 0.16
    extra_pool = []
    extra_weights = []
    p_extra_max = 0.0

    if arm == "G0_train_r016":
        res0_rel = 0.16
    elif arm == "G1_train_r100":
        res0_rel = 1.00
    elif arm == "G2_train_r000":
        res0_rel = 0.00
    elif arm == "G3_extra9_ctrl":
        p_extra_max = 0.55
        w_map = {"b3": 2.18, "b1": 1.90, "b4": 1.90, "a": 1.87, "c8": 1.41, "c11": 1.22, "c12": 1.18, "c4": 0.69, "c5": 0.69}
        for sub, sw in w_map.items():
            docs = payload["extra_tok_raw"][sub]
            if docs:
                extra_pool.extend(docs)
                extra_weights.extend([sw / len(docs)] * len(docs))
    elif arm == "G4_extra9_antiloop":
        p_extra_max = 0.55
        w_map = {"b3": 2.18, "b1": 1.90, "b4": 1.90, "a": 1.87, "c8": 1.41, "c11": 1.22, "c12": 1.18, "c4": 0.69, "c5": 0.69}
        for sub, sw in w_map.items():
            docs = payload["extra_tok_clean"][sub]
            if docs:
                extra_pool.extend(docs)
                extra_weights.extend([sw / len(docs)] * len(docs))
    elif arm in ("G5_dsir_antiloop", "G6_dsir_b5_thinkwrap", "G7_dsir_b5_raw"):
        p_extra_max = 0.55
        # Strictly runtime DSIR softmax-exp weighting (T=0.18) with automatic floor dropping low-LLR / high-loop subsets
        dsir = payload["dsir_by_sub"]
        dup_by_sub = payload.get("dup_by_sub", {})
        base_subs = ["b4", "b1", "c5", "a", "c4", "b3", "c12", "c11", "c8"]
        best_llr = max(dsir[s] for s in base_subs)
        kept = [s for s in base_subs if dsir[s] >= best_llr - 0.35 and dup_by_sub.get(s, 0.0) <= 10.0]
        if not kept:
            kept = sorted(base_subs, key=lambda s: dsir[s], reverse=True)[:5]
        w_map = {s: math.exp((dsir[s] - best_llr) / 0.18) for s in kept}
        tot_w = sum(w_map.values())
        if arm == "G6_dsir_b5_thinkwrap":
            # Give rescued b5 (25.8% tool-args density, 2.19B tok) a clean 20% extra share to measure real lift
            w_map["b5"] = 0.25 * tot_w
        elif arm == "G7_dsir_b5_raw":
            w_map["b5_raw"] = 0.25 * tot_w
        for sub, sw in w_map.items():
            docs = payload["extra_tok_clean"][sub]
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

    # Optimizer matching locked C7_combo_all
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

        # Cosine extra cooldown strictly to 0.0 over [0.70, 0.85] -> pure primary final 15%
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
                x, y, w = _sample_window(extra_pool, e_cdf, rng, T)
            else:
                x, y, w = _sample_window(prim_tok, p_cdf, rng, T)
            xs.append(x)
            ys.append(y)
            ws.append(w)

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

    unseen_bpb, _ = A16.eval_bpb_exact(model, unseen_tok, ctok, T=T)
    seen_bpb, _ = A16.eval_bpb_exact(model, seen_tok, ctok, T=T)
    return {
        "arm": arm,
        "seed": seed,
        "unseen_bpb": unseen_bpb,
        "seen_bpb": seen_bpb,
        "mem_gap": unseen_bpb - seen_bpb,
        "extra_frac": ex_used / max(1, tot_samples),
        "wall_s": time.perf_counter() - t0,
    }


def main():
    import pickle
    t0 = time.perf_counter()
    cache_p = "/tmp/groupb_v2_data.pkl"
    if os.path.isfile(cache_p):
        with open(cache_p, "rb") as f:
            data = pickle.load(f)
        print(f"[data] loaded from cache {cache_p} in {time.perf_counter()-t0:.2f}s", flush=True)
    else:
        data = load_primary_and_extra()
        with open(cache_p, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    ctok = data["ctok"]
    V = ctok.vocab_size
    tagger = TR.ToolArgsTokenTagger(ctok)
    sp_ids = set(ctok.special_tokens.values()) | set(getattr(ctok, "system_bodies", {}).values())
    surf_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, sp_ids).to(dtype=torch.long)

    # Exact ArgsOnly-LSE0 head_bias strictly from primary_train
    counts = np.zeros(V, dtype=np.float64)
    for d in data["prim_tok"]:
        tgt = d["ids"][1:]
        am = d["arg_mask"][1:]
        if am.any():
            np.add.at(counts, tgt[am], 1.0)
    log_p = np.log(counts + 4.0)
    log_p = log_p - float(np.log(np.exp(log_p - log_p.max()).sum()) + log_p.max())
    head_bias = torch.from_numpy(log_p.astype(np.float32))

    # Locked exp16 C7_combo_all 1-pass Inkling 2 Mini config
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

    arms = [
        "G0_train_r016",
        "G1_train_r100",
        "G2_train_r000",
        "G3_extra9_ctrl",
        "G4_extra9_antiloop",
        "G5_dsir_antiloop",
        "G6_dsir_b5_thinkwrap",
        "G7_dsir_b5_raw",
    ]
    jsonl_p = "/workspace/ablate_groupb_data_v2.jsonl"
    results = []
    done_keys = set()
    if os.path.isfile(jsonl_p):
        with open(jsonl_p) as jf:
            for line in jf:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                results.append(r)
                done_keys.add((r["arm"], int(r["seed"])))
        print(f"[resume] loaded {len(results)} completed runs from {jsonl_p}", flush=True)

    tasks = [(a, s, payload) for a in arms for s in (1337, 2027) if (a, int(s)) not in done_keys]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_arm, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            with open(jsonl_p, "a") as jf:
                jf.write(json.dumps(r) + "\n")
            print(
                f"  done {r['arm']:22s} s={r['seed']} | unseen={r['unseen_bpb']:.5f} "
                f"seen={r['seen_bpb']:.5f} gap={r['mem_gap']:.5f} ex={r['extra_frac']:.2f} ({r['wall_s']:.1f}s)",
                flush=True,
            )

    by_arm = collections.defaultdict(list)
    for r in results:
        by_arm[r["arm"]].append(r)

    g0_m = np.mean([r["unseen_bpb"] for r in by_arm["G0_train_r016"]])
    g3_m = np.mean([r["unseen_bpb"] for r in by_arm["G3_extra9_ctrl"]])

    print("\n================ GROUP B DATA-EFFICIENCY v2 SUMMARY (2-seed, C7_combo_all) ================")
    print(f"{'Arm':22s} | {'s1337':8s} | {'s2027':8s} | {'Mean':8s} | {'vs G0':8s} | {'vs G3':8s} | {'Gap':7s}")
    print("-" * 88)
    for a in arms:
        rs = sorted(by_arm[a], key=lambda x: x["seed"])
        m = np.mean([x["unseen_bpb"] for x in rs])
        mg = np.mean([x["mem_gap"] for x in rs])
        print(
            f"{a:22s} | {rs[0]['unseen_bpb']:8.5f} | {rs[1]['unseen_bpb']:8.5f} | {m:8.5f} | "
            f"{m - g0_m:+8.5f} | {m - g3_m:+8.5f} | {mg:7.5f}"
        )

    with open("/workspace/ablate_groupb_data_v2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[ablate_groupb_data_v2] completed in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
