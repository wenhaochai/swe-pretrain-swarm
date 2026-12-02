"""`[B][15m]` 8-Arm Epoch-Matched Memorization-Gap Screen Helpers (`sr-23/exp04`).

Implements:
  - 8 single-component arms (`Arms 0..7`) on top of `sr-37/exp03`'s pure static recipe.
  - Repo-stratified `/data/train` subset + strictly disjoint unseen-repo holdouts (`unseen_val_160`, `sel_32`)
    and `seen_train_80` memorization probe.
  - Arm 3: Exact 2-child BPE merge-tree LUTs + copy-preserving stochastic subword split.
  - Arm 4: `< median`-frequency rare-identifier boolean LUT for `MiniMax Forge` Stage-3 context floor.
  - Arm 5: Fast vectorized Witten-Bell interpolated 3-gram `ref_nll` (`float16` memmap) fit strictly on `seen_train`.
  - Arm 6: Fast vectorized 64-token cross-session context block deduplication (`float16` memmap) fit strictly on `seen_train`.
  - Exact 32K `AgenticBPB` (`nanotb.score` `tool_args_spans` + `nanotb.bpb.plan`) sparse-head evaluator
    and paired bootstrap CI (`B=2000`) curve & ablation table generator.
"""
import collections
import math
import time

import numpy as np
import torch

from nanotb.bpb import LN2, plan as bpb_window_plan
from nanotb.score import (
    assistant_spans,
    model_output_mask,
    span_bytes,
    tool_args_spans,
    tool_call_spans,
)

WIN_SCHED_12L = "1024,2048,4096,-1,1024,2048,8192,-1,1024,2048,8192,-1"
WIN_SCHED_16L = "1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,-1,1024,2048,4096,8192,-1"
WIN_SCHED_24L = (
    "1024,2048,4096,8192,2048,-1,"
    "1024,2048,4096,8192,2048,-1,"
    "1024,2048,4096,8192,2048,-1,"
    "1024,2048,4096,8192,2048,-1"
)

ARM_SPECS = [
    {
        "arm_id": 0,
        "name": "control_sr37",
        "desc": "12Lx768D (124M) exact sr-37 static recipe (NorMuonH rigid sphere WD=0, drop=0.03, 9-snap SWA)",
        "layers": 12,
        "hidden": 768,
        "heads": 12,
        "mlp_dim": 2048,
        "window_schedule": WIN_SCHED_12L,
        "muon_mode": "normuonh",
        "muon_sw_gamma_max": 0.0,
        "emb_wd": 0.03,
        "bpe_p_split": 0.0,
        "use_surface_embed": False,
        "forge_rare_floor": 0.0,
        "excess_alpha_max": 0.0,
        "use_block_dedup": False,
        "force_primary": True,
    },
    {
        "arm_id": 1,
        "name": "muon_sw_block",
        "desc": "Arm 0 + Muon-SW schedule-scaled contraction + square [D,D] Polar Express blocking (Qiu 2025; Apte 2026)",
        "layers": 12,
        "hidden": 768,
        "heads": 12,
        "mlp_dim": 2048,
        "window_schedule": WIN_SCHED_12L,
        "muon_mode": "muon_sw_block",
        "muon_sw_gamma_max": 4.5e-4,
        "emb_wd": 0.03,
        "bpe_p_split": 0.0,
        "use_surface_embed": False,
        "forge_rare_floor": 0.0,
        "excess_alpha_max": 0.0,
        "use_block_dedup": False,
        "force_primary": True,
    },
    {
        "arm_id": 2,
        "name": "aurora_radial_brake",
        "desc": "Arm 0 + Aurora pre-Polar column equilibration + 0.5x outward Radial Brake (Dewulf 2026; Abrahamsen 2026)",
        "layers": 12,
        "hidden": 768,
        "heads": 12,
        "mlp_dim": 2048,
        "window_schedule": WIN_SCHED_12L,
        "muon_mode": "aurora_radial_brake",
        "muon_sw_gamma_max": 0.0,
        "emb_wd": 0.03,
        "bpe_p_split": 0.0,
        "use_surface_embed": False,
        "forge_rare_floor": 0.0,
        "excess_alpha_max": 0.0,
        "use_block_dedup": False,
        "force_primary": True,
    },
    {
        "arm_id": 3,
        "name": "bpe_subword_reg",
        "desc": "Arm 0 + copy-preserving stochastic BPE merge-tree split p=0.06 annealed in cooldown (Kudo 2018; Su 2026)",
        "layers": 12,
        "hidden": 768,
        "heads": 12,
        "mlp_dim": 2048,
        "window_schedule": WIN_SCHED_12L,
        "muon_mode": "normuonh",
        "muon_sw_gamma_max": 0.0,
        "emb_wd": 0.03,
        "bpe_p_split": 0.06,
        "use_surface_embed": False,
        "forge_rare_floor": 0.0,
        "excess_alpha_max": 0.0,
        "use_block_dedup": False,
        "force_primary": True,
    },
    {
        "arm_id": 4,
        "name": "surface_forge_lex",
        "desc": "Arm 0 + compile-away SurfaceEmbed + MiniMax Forge >=0.45 rare-token Stage-3 context floor + emb_wd=0.06",
        "layers": 12,
        "hidden": 768,
        "heads": 12,
        "mlp_dim": 2048,
        "window_schedule": WIN_SCHED_12L,
        "muon_mode": "normuonh",
        "muon_sw_gamma_max": 0.0,
        "emb_wd": 0.06,
        "bpe_p_split": 0.0,
        "use_surface_embed": True,
        "forge_rare_floor": 0.45,
        "excess_alpha_max": 0.0,
        "use_block_dedup": False,
        "force_primary": True,
    },
    {
        "arm_id": 5,
        "name": "rho1_longce_excess",
        "desc": "Arm 0 + Witten-Bell 3-gram Rho-1/LongCE excess-loss token weighting annealed to 0 in final cooldown",
        "layers": 12,
        "hidden": 768,
        "heads": 12,
        "mlp_dim": 2048,
        "window_schedule": WIN_SCHED_12L,
        "muon_mode": "normuonh",
        "muon_sw_gamma_max": 0.0,
        "emb_wd": 0.03,
        "bpe_p_split": 0.0,
        "use_surface_embed": False,
        "forge_rare_floor": 0.0,
        "excess_alpha_max": 0.70,
        "use_block_dedup": False,
        "force_primary": True,
    },
    {
        "arm_id": 6,
        "name": "cross_sess_block_dedup",
        "desc": "Arm 0 + 64-tok rolling-hash cross-session context dedup (1/sqrt(c)) + unbiased GoldenEpochResampler",
        "layers": 12,
        "hidden": 768,
        "heads": 12,
        "mlp_dim": 2048,
        "window_schedule": WIN_SCHED_12L,
        "muon_mode": "normuonh",
        "muon_sw_gamma_max": 0.0,
        "emb_wd": 0.03,
        "bpe_p_split": 0.0,
        "use_surface_embed": False,
        "forge_rare_floor": 0.0,
        "excess_alpha_max": 0.0,
        "use_block_dedup": True,
        "force_primary": False,
    },
    {
        "arm_id": 7,
        "name": "size_vs_passes_327m",
        "desc": "16Lx1024D (327M, 2.6x params, ~2.3 passes) vs Arm 0 (124M, ~5.5 passes) on identical data & wall clock",
        "layers": 16,
        "hidden": 1024,
        "heads": 16,
        "mlp_dim": 2560,
        "window_schedule": WIN_SCHED_16L,
        "muon_mode": "normuonh",
        "muon_sw_gamma_max": 0.0,
        "emb_wd": 0.03,
        "bpe_p_split": 0.0,
        "use_surface_embed": False,
        "forge_rare_floor": 0.0,
        "excess_alpha_max": 0.0,
        "use_block_dedup": False,
        "force_primary": True,
    },
]


def select_b15m_corpus_split(
    src_offs: np.ndarray,
    raw_meta,
    seed: int = 1337,
    seq_len: int = 32768,
    target_eff_toks: int = 32_000_000,
    tier_a_frac: float = 0.75,
    n_unseen_val: int = 160,
    n_sel: int = 32,
    n_seen_eval: int = 80,
    smoke_mode: bool = False,
):
    """Selects repo-stratified `train_subset` + strictly repo-disjoint `unseen_val` & `sel` holdouts from `/data/train`."""
    n_total = len(src_offs)
    src_lens = np.maximum(1, (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64))
    # MacroTikTok V=32768 compresses Marin source tokens by ~0.83x
    est_ctok_lens = np.maximum(1.0, src_lens.astype(np.float64) * 0.83)
    eff_ctok_lens = np.minimum(est_ctok_lens, float(max(512, seq_len)))

    if smoke_mode or n_total < 400:
        n_pool = min(n_total, len(raw_meta[0])) if raw_meta is not None else n_total
        n_use = min(n_pool, 96 if smoke_mode else n_pool)
        sel_all = np.linspace(0, max(0, n_pool - 1), n_use, dtype=np.int64)
        n_uv = max(2, min(8, n_use // 8))
        n_sl = max(2, min(4, n_use // 12))
        unseen_local = list(range(0, n_uv))
        sel_local = list(range(n_uv, n_uv + n_sl))
        train_local = list(range(n_uv + n_sl, n_use))
        seen_local = train_local[: max(2, min(8, len(train_local) // 2))]
        return sel_all, {
            "unseen_val_docs": unseen_local,
            "sel_docs": sel_local,
            "seen_eval_docs": seen_local,
            "holdout_docs": sorted(set(unseen_local) | set(sel_local)),
            "n_train_repos": len(train_local),
            "n_unseen_repos": n_uv + n_sl,
        }

    if raw_meta is not None:
        res_arr, repos = raw_meta[0], raw_meta[1]
    else:
        res_arr = np.full(n_total, -1, dtype=np.int8)
        repos = [f"__doc_{i}" for i in range(n_total)]

    by_repo = collections.defaultdict(list)
    for i in range(n_total):
        rk = repos[i] if repos[i] else f"__singleton_{i}"
        by_repo[rk].append(i)

    rng = np.random.default_rng((int(seed), 20261201))
    min_eval_l = max(768, seq_len // 8)
    max_eval_l = max(seq_len * 4, int(np.quantile(src_lens, 0.96)))

    # 1. Pick strictly unseen holdout repos (small/medium repos <= 6 sessions so we preserve 95%+ repo pool)
    want_hold = int(n_unseen_val) + int(n_sel)
    short_cand_repos, long_cand_repos = [], []
    has_res1 = bool(np.any(res_arr == 1))

    for rk in sorted(by_repo.keys()):
        docs = by_repo[rk]
        if len(docs) > 6:
            continue
        elig = [
            d for d in docs
            if min_eval_l <= src_lens[d] <= max_eval_l and ((res_arr[d] == 1) if has_res1 else (res_arr[d] != 0))
        ]
        if not elig:
            continue
        elig.sort(key=lambda d: (abs(int(src_lens[d]) - seq_len), d))
        pick_d = elig[0]
        if est_ctok_lens[pick_d] <= seq_len:
            short_cand_repos.append((rk, pick_d))
        else:
            long_cand_repos.append((rk, pick_d))

    rng.shuffle(short_cand_repos)
    rng.shuffle(long_cand_repos)
    want_short = want_hold // 2
    want_long = want_hold - want_short
    picked_short = short_cand_repos[:want_short]
    picked_long = long_cand_repos[:want_long]
    rem_pool = short_cand_repos[len(picked_short):] + long_cand_repos[len(picked_long):]
    rng.shuffle(rem_pool)
    hold_pairs = picked_short + picked_long + rem_pool[: max(0, want_hold - len(picked_short) - len(picked_long))]

    # Interleave by length across unseen_val (160) and sel (32) for identical length profiles
    hold_pairs.sort(key=lambda x: int(src_lens[x[1]]), reverse=True)
    unseen_repo_set = {rk for rk, _ in hold_pairs}
    unseen_val_src, sel_src = [], []
    stride_sel = max(2, len(hold_pairs) // max(1, int(n_sel)))
    for idx_h, (_, doc_id) in enumerate(hold_pairs):
        if len(sel_src) < int(n_sel) and (idx_h % stride_sel == 0):
            sel_src.append(int(doc_id))
        elif len(unseen_val_src) < int(n_unseen_val):
            unseen_val_src.append(int(doc_id))
        else:
            sel_src.append(int(doc_id))

    # 2. Stratified whole-repo sampling from remaining repos to hit target_eff_toks (~32M kept effective MacroTikTok tokens)
    avail_repos = []
    for rk in sorted(by_repo.keys()):
        if rk in unseen_repo_set:
            continue
        docs = by_repo[rk]
        r_eff = float(np.sum(eff_ctok_lens[docs]))
        avail_repos.append((rk, docs, r_eff))

    # Sort repos by total effective tokens and stratify across 8 size quantiles so repo size & dup structure match /data/train
    avail_repos.sort(key=lambda x: (x[2], x[0]))
    n_q = min(8, max(1, len(avail_repos)))
    q_buckets = [avail_repos[q::n_q] for q in range(n_q)]
    for qb in q_buckets:
        rng.shuffle(qb)

    # Interleave shuffled quantile buckets and accumulate repos until raw effective tokens = target_eff_toks / tier_a_frac
    raw_target = float(target_eff_toks) / max(0.25, min(1.0, float(tier_a_frac)))
    chosen_train_src = []
    chosen_train_repos = 0
    acc_eff = 0.0
    max_q_len = max((len(qb) for qb in q_buckets), default=0)
    for step_i in range(max_q_len):
        for qb in q_buckets:
            if step_i >= len(qb):
                continue
            rk, docs, r_eff = qb[step_i]
            # Cap single gigantic outlier repos (>4M eff tokens) in b15m subset so >=80 diverse repos are represented
            if r_eff > 0.12 * raw_target and acc_eff > 0.25 * raw_target:
                continue
            chosen_train_src.extend(docs)
            chosen_train_repos += 1
            acc_eff += r_eff
            if acc_eff >= raw_target and chosen_train_repos >= 48:
                break
        if acc_eff >= raw_target and chosen_train_repos >= 48:
            break

    if not chosen_train_src:
        for _, docs, _ in avail_repos[:64]:
            chosen_train_src.extend(docs)
            chosen_train_repos += 1

    all_src = sorted(set(chosen_train_src) | set(unseen_val_src) | set(sel_src))
    src_to_local = {int(s): loc for loc, s in enumerate(all_src)}
    unseen_local = sorted(src_to_local[s] for s in unseen_val_src)
    sel_local = sorted(src_to_local[s] for s in sel_src)
    holdout_local_set = set(unseen_local) | set(sel_local)

    # Pick 80 seen resolved=1 trajectories (40 <=32K + 40 >32K) from chosen_train_src for seen_train_res1 curve
    seen_short, seen_long = [], []
    for s in chosen_train_src:
        if not (min_eval_l <= src_lens[s] <= max_eval_l):
            continue
        if has_res1 and res_arr[s] != 1:
            continue
        loc = src_to_local[int(s)]
        if loc in holdout_local_set:
            continue
        if est_ctok_lens[s] <= seq_len:
            seen_short.append(loc)
        else:
            seen_long.append(loc)
    rng.shuffle(seen_short)
    rng.shuffle(seen_long)
    half_s = int(n_seen_eval) // 2
    seen_pick = seen_short[:half_s] + seen_long[: int(n_seen_eval) - half_s]
    if len(seen_pick) < int(n_seen_eval):
        rem_s = seen_short[half_s:] + seen_long[int(n_seen_eval) - half_s :]
        seen_pick.extend(rem_s[: int(n_seen_eval) - len(seen_pick)])
    seen_local = sorted(set(seen_pick))

    return np.asarray(all_src, dtype=np.int64), {
        "unseen_val_docs": unseen_local,
        "sel_docs": sel_local,
        "seen_eval_docs": seen_local,
        "holdout_docs": sorted(holdout_local_set),
        "unseen_holdout_src_set": set(unseen_val_src) | set(sel_src),
        "n_train_repos": int(chosen_train_repos),
        "n_unseen_repos": int(len(unseen_repo_set)),
        "est_raw_eff_M": round(acc_eff / 1e6, 2),
    }


def finalize_seen_eval_docs(
    seen_candidates,
    p_inc: np.ndarray,
    offs: np.ndarray,
    seq_len: int,
    n_seen_eval: int = 80,
    meta=None,
    seed: int = 0,
):
    """Filters `seen_eval_docs` to high-inclusion (`p_inc >= 0.5`) trajectories so `seen_bpb` measures actually-trained docs."""
    high = [int(d) for d in seen_candidates if 0 <= int(d) < len(p_inc) and float(p_inc[int(d)]) >= 0.5]
    if len(seen_candidates) > 0 and len(high) >= min(16, len(seen_candidates)):
        return sorted(high[:n_seen_eval])
    pos = [int(d) for d in range(len(p_inc)) if float(p_inc[d]) >= 0.5]
    if len(pos) < n_seen_eval:
        pos = [int(d) for d in range(len(p_inc)) if float(p_inc[d]) > 0.0]
    if meta is not None and len(pos) >= n_seen_eval:
        res_arr = meta[0]
        res1_pos = [d for d in pos if int(res_arr[d]) == 1]
        if len(res1_pos) >= n_seen_eval:
            pos = res1_pos
    rng = np.random.default_rng((int(seed), 51515))
    pos = list(pos)
    rng.shuffle(pos)
    lens = offs[:, 1] - offs[:, 0]
    min_s = 128 if seq_len < 1024 else 512
    short = [d for d in pos if min_s <= lens[d] <= seq_len]
    long = [d for d in pos if lens[d] > seq_len]
    out = short[: n_seen_eval // 2] + long[: n_seen_eval - (n_seen_eval // 2)]
    if len(out) < min(n_seen_eval, len(pos)):
        used = set(out)
        out.extend([d for d in pos if d not in used][: n_seen_eval - len(out)])
    return sorted(out)


def build_bpe_split_luts(ctok):
    """Builds exact 2-child BPE merge-tree lookup tables `(left_lut, right_lut)` (`int32 [V]`, `-1` = unsplittable)."""
    V = int(ctok.vocab_size)
    left_lut = np.full(V, -1, dtype=np.int32)
    right_lut = np.full(V, -1, dtype=np.int32)
    ranks = ctok.mergeable_ranks
    special_ids = set(int(v) for v in ctok.special_tokens.values()) | set(int(v) for v in getattr(ctok, "macro_ids", ()))
    n_splittable = 0

    for b_piece, tok_id in ranks.items():
        tid = int(tok_id)
        if tid < 256 or tid >= V or tid in special_ids or len(b_piece) < 2:
            continue
        # Run BPE merges restricted strictly to rank < tid: must stop at exact 2 parent pieces
        parts = [bytes([x]) for x in b_piece]
        while len(parts) > 2:
            best_rank = tid
            best_i = -1
            for i in range(len(parts) - 1):
                rk = ranks.get(parts[i] + parts[i + 1], tid)
                if rk < best_rank:
                    best_rank = rk
                    best_i = i
            if best_i < 0:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]

        l_id = r_id = -1
        if len(parts) == 2:
            l_id = int(ranks.get(parts[0], -1))
            r_id = int(ranks.get(parts[1], -1))
        if not (0 <= l_id < tid and 0 <= r_id < tid):
            # Fallback scan for any valid 2-piece decomposition strictly below tid
            best_pair = None
            for k in range(1, len(b_piece)):
                la = ranks.get(b_piece[:k], -1)
                rb = ranks.get(b_piece[k:], -1)
                if 0 <= la < tid and 0 <= rb < tid:
                    cand = (max(la, rb), la, rb)
                    if best_pair is None or cand < best_pair:
                        best_pair = cand
            if best_pair is not None:
                _, l_id, r_id = best_pair

        if 0 <= l_id < tid and 0 <= r_id < tid and (ctok.pb[l_id] + ctok.pb[r_id] == b_piece):
            left_lut[tid] = l_id
            right_lut[tid] = r_id
            n_splittable += 1

    return left_lut, right_lut, {"n_splittable": int(n_splittable), "vocab_size": V}


def split_segment_copy_preserving(
    seg_ids: np.ndarray,
    seg_cats: np.ndarray,
    sf: int,
    left_lut: np.ndarray,
    right_lut: np.ndarray,
    p_split: float,
    rng: np.random.Generator,
    max_len: int,
):
    """Applies stochastic 2-child BPE split strictly outside copy spans (`cat in {7, 8, 9}`) and returns `(ids, cats, sf_new)`."""
    L = len(seg_ids)
    if L <= 2 or p_split <= 0.0 or left_lut is None:
        return seg_ids, seg_cats, sf
    splittable = (
        (left_lut[seg_ids] >= 0)
        & (seg_cats != 7)
        & (seg_cats != 8)
        & (seg_cats != 9)
        & (seg_cats != 255)
    )
    # Never split index 0 (preserve leading <|begin_of_text|> or continuation anchor)
    splittable[0] = False
    if not np.any(splittable):
        return seg_ids, seg_cats, sf
    do_split = splittable & (rng.random(L) < float(p_split))
    n_sp = int(do_split.sum())
    if n_sp == 0:
        return seg_ids, seg_cats, sf

    counts = 1 + do_split.astype(np.int64)
    out_ids = np.repeat(seg_ids, counts)
    out_cats = np.repeat(seg_cats, counts)
    # Indices in out_ids where split tokens start: cumsum(counts) - counts
    starts = np.cumsum(counts) - counts
    sp_pos = np.flatnonzero(do_split)
    sp_out = starts[sp_pos]
    orig_toks = seg_ids[sp_pos]
    out_ids[sp_out] = left_lut[orig_toks]
    out_ids[sp_out + 1] = right_lut[orig_toks]

    sf_new = int(starts[sf]) if 0 < sf < L else (len(out_ids) if sf >= L else 0)
    if len(out_ids) > max_len:
        out_ids = out_ids[:max_len]
        out_cats = out_cats[:max_len]
        sf_new = min(sf_new, max_len)
    return out_ids, out_cats, sf_new


def build_rare_token_lut(toks: np.ndarray, offs: np.ndarray, train_doc_mask: np.ndarray, ctok) -> tuple:
    """Builds `< median`-frequency boolean LUT (`bool [V]`) strictly on `seen_train` docs for `MiniMax Forge` floor."""
    V = int(ctok.vocab_size)
    counts = np.zeros(V, dtype=np.int64)
    for d in np.flatnonzero(train_doc_mask):
        slo, shi = int(offs[d, 0]), int(offs[d, 1])
        if shi > slo:
            counts += np.bincount(toks[slo:shi], minlength=V)[:V]
    special_ids = set(int(v) for v in ctok.special_tokens.values()) | set(int(v) for v in getattr(ctok, "macro_ids", ()))
    non_spec = np.ones(V, dtype=bool)
    for sid in special_ids:
        if 0 <= sid < V:
            non_spec[sid] = False
    seen_non_spec = counts[non_spec & (counts > 0)]
    med_cnt = int(np.median(seen_non_spec)) if len(seen_non_spec) > 0 else 1
    rare_lut = non_spec & (counts <= max(1, med_cnt))
    return rare_lut, {"median_train_cnt": int(med_cnt), "n_rare_vocab": int(rare_lut.sum())}


def build_witten_bell_3gram_ref_nll(
    toks: np.ndarray,
    offs: np.ndarray,
    train_doc_mask: np.ndarray,
    vocab_size: int,
    eos_id: int,
    out_path: str,
    min_bg_for_tg: int = 4,
):
    """Fits Witten-Bell interpolated 3-gram strictly on `train_doc_mask` and writes `float16` `ref_nll[t]` memmap."""
    t0 = time.perf_counter()
    V = int(vocab_size)
    total_toks = len(toks)
    train_docs = np.flatnonzero(train_doc_mask)

    # Gather train slices
    uni_counts = np.zeros(V, dtype=np.int64)
    bg_parts = []
    for d in train_docs:
        slo, shi = int(offs[d, 0]), int(offs[d, 1])
        if shi - slo < 2:
            continue
        sl = toks[slo:shi].astype(np.uint32)
        uni_counts += np.bincount(sl, minlength=V)[:V]
        bg_parts.append((sl[:-1] << np.uint32(16)) | sl[1:])

    tot_uni = max(1.0, float(uni_counts.sum()))
    p1 = ((uni_counts.astype(np.float64) + 0.5) / (tot_uni + 0.5 * float(V))).astype(np.float32)

    if bg_parts:
        all_bg = np.concatenate(bg_parts)
        del bg_parts
        uniq_bg, cnt_bg = np.unique(all_bg, return_counts=True)
        del all_bg
    else:
        uniq_bg = np.zeros(0, dtype=np.uint32)
        cnt_bg = np.zeros(0, dtype=np.int64)

    bg_w1 = (uniq_bg >> np.uint32(16)).astype(np.int64)
    c1_ctx = np.bincount(bg_w1, weights=cnt_bg, minlength=V).astype(np.float32)
    u1_ctx = np.bincount(bg_w1, minlength=V).astype(np.float32)
    lam2_lut = (c1_ctx / np.maximum(c1_ctx + u1_ctx, 1.0)).astype(np.float32)
    inv_c1_ctx = (1.0 / np.maximum(c1_ctx, 1.0)).astype(np.float32)
    cnt_bg_f32 = cnt_bg.astype(np.float32)

    # Trigrams only on frequent bigram contexts (count >= min_bg_for_tg)
    freq_bg_mask = cnt_bg >= int(min_bg_for_tg)
    freq_bg_keys = uniq_bg[freq_bg_mask]
    n_fbg = len(freq_bg_keys)

    tg_parts = []
    if n_fbg > 0:
        for d in train_docs:
            slo, shi = int(offs[d, 0]), int(offs[d, 1])
            if shi - slo < 3:
                continue
            sl = toks[slo:shi].astype(np.uint64)
            ctx_bg = ((sl[:-2] << np.uint64(16)) | sl[1:-1]).astype(np.uint32)
            idx_f = np.searchsorted(freq_bg_keys, ctx_bg)
            hit_f = (idx_f < n_fbg) & (freq_bg_keys[np.minimum(idx_f, n_fbg - 1)] == ctx_bg)
            if np.any(hit_f):
                pos_f = np.flatnonzero(hit_f)
                tg_parts.append((ctx_bg[pos_f].astype(np.uint64) << np.uint64(16)) | sl[pos_f + 2])

    if tg_parts:
        all_tg = np.concatenate(tg_parts)
        del tg_parts
        uniq_tg, cnt_tg = np.unique(all_tg, return_counts=True)
        del all_tg
        tg_ctx = (uniq_tg >> np.uint64(16)).astype(np.uint32)
        # Map tg_ctx into uniq_bg index
        bg_idx_of_tg = np.searchsorted(uniq_bg, tg_ctx)
        u2_bg = np.bincount(bg_idx_of_tg, minlength=len(uniq_bg)).astype(np.float32)
        c2_ctx_bg = np.bincount(bg_idx_of_tg, weights=cnt_tg, minlength=len(uniq_bg)).astype(np.float32)
        lam3_bg = (c2_ctx_bg / np.maximum(c2_ctx_bg + u2_bg, 1.0)).astype(np.float32)
        inv_c2_bg = (1.0 / np.maximum(c2_ctx_bg, 1.0)).astype(np.float32)
        cnt_tg_f32 = cnt_tg.astype(np.float32)
    else:
        uniq_tg = np.zeros(0, dtype=np.uint64)
        cnt_tg_f32 = np.zeros(0, dtype=np.float32)
        lam3_bg = np.zeros(len(uniq_bg), dtype=np.float32)
        inv_c2_bg = np.ones(len(uniq_bg), dtype=np.float32)

    # Evaluate across all retokenized docs in 4M-token chunks and write float16 memmap
    ref_mmap = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(total_toks,))
    n_ubg = len(uniq_bg)
    n_utg = len(uniq_tg)
    CHUNK = 4_194_304

    for c_lo in range(0, total_toks, CHUNK):
        c_hi = min(total_toks, c_lo + CHUNK)
        ext_lo = max(0, c_lo - 2)
        sl = toks[ext_lo:c_hi].astype(np.int64)
        off_s = c_lo - ext_lo
        tgt_w = sl[off_s:]
        p_cur = p1[tgt_w].copy()

        if len(sl) >= 2 and c_hi > max(1, c_lo):
            # Positions in tgt_w that have valid w_{t-1} != eos_id
            s1 = 1 if c_lo == 0 else 0
            w_prev1 = sl[off_s + s1 - 1 : len(sl) - 1]
            w_curr1 = tgt_w[s1:]
            valid_1 = w_prev1 != int(eos_id)
            bg_q = ((w_prev1.astype(np.uint32) << np.uint32(16)) | w_curr1.astype(np.uint32))
            p2 = p1[w_curr1] * (1.0 - lam2_lut[w_prev1])
            if n_ubg > 0:
                ib = np.searchsorted(uniq_bg, bg_q)
                hb = (ib < n_ubg) & (uniq_bg[np.minimum(ib, n_ubg - 1)] == bg_q)
                if np.any(hb):
                    ib_safe = np.minimum(ib, n_ubg - 1)
                    p2 = p2 + np.where(hb, cnt_bg_f32[ib_safe] * inv_c1_ctx[w_prev1] * lam2_lut[w_prev1], 0.0)
            else:
                ib = np.zeros_like(bg_q, dtype=np.int64)
                hb = np.zeros_like(valid_1)
            p_cur[s1:] = np.where(valid_1, p2, p_cur[s1:])

            # 3-gram update where valid w_{t-2}, w_{t-1} != eos_id and bigram context exists
            if len(sl) >= 3 and n_utg > 0 and c_hi > max(2, c_lo):
                s2 = 2 if c_lo == 0 else (1 if c_lo == 1 else 0)
                rel2 = s2 - s1
                w_prev2 = sl[off_s + s2 - 2 : len(sl) - 2]
                valid_2 = valid_1[rel2:] & (w_prev2 != int(eos_id)) & hb[rel2:]
                if np.any(valid_2):
                    ib2 = np.minimum(ib[rel2:], n_ubg - 1)
                    lam3 = lam3_bg[ib2]
                    has_tg_ctx = valid_2 & (lam3 > 0.0)
                    if np.any(has_tg_ctx):
                        p3 = p2[rel2:] * (1.0 - lam3)
                        tg_q = (
                            (w_prev2.astype(np.uint64) << np.uint64(32))
                            | (w_prev1[rel2:].astype(np.uint64) << np.uint64(16))
                            | w_curr1[rel2:].astype(np.uint64)
                        )
                        it = np.searchsorted(uniq_tg, tg_q)
                        ht = (it < n_utg) & (uniq_tg[np.minimum(it, n_utg - 1)] == tg_q)
                        if np.any(ht):
                            it_safe = np.minimum(it, n_utg - 1)
                            p3 = p3 + np.where(ht, cnt_tg_f32[it_safe] * inv_c2_bg[ib2] * lam3, 0.0)
                        p_cur[s2:] = np.where(has_tg_ctx, p3, p_cur[s2:])

        nll_chunk = np.clip(-np.log(np.maximum(p_cur, 1e-6)), 0.02, 11.0).astype(np.float16)
        ref_mmap[c_lo:c_hi] = nll_chunk

    ref_mmap.flush()
    ro_mmap = np.memmap(out_path, dtype=np.float16, mode="r", shape=(total_toks,))
    stats = {
        "n_uniq_bg": int(n_ubg),
        "n_uniq_tg": int(n_utg),
        "mean_ref_nll": round(float(np.mean(ro_mmap[: min(total_toks, 262144)].astype(np.float32))), 4),
        "ref_build_s": round(time.perf_counter() - t0, 2),
    }
    return ro_mmap, stats


def build_cross_session_block_dedup(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    train_doc_mask: np.ndarray,
    out_path: str,
    block_len: int = 64,
    min_mult: float = 0.20,
):
    """Counts cross-session occurrences of 64-token blocks across `train_doc_mask` and writes `float16` context multipliers."""
    t0 = time.perf_counter()
    total_toks = len(toks)
    B_LEN = int(block_len)
    rng_h = np.random.default_rng(2026120164)
    hash_w = (rng_h.integers(1, (1 << 61) - 1, size=B_LEN, dtype=np.uint64) | np.uint64(1))

    train_docs = np.flatnonzero(train_doc_mask)
    per_doc_uniq_hashes = []
    for d in train_docs:
        slo, shi = int(offs[d, 0]), int(offs[d, 1])
        n_blk = (shi - slo) // B_LEN
        if n_blk <= 0:
            continue
        mat = toks[slo : slo + n_blk * B_LEN].reshape(n_blk, B_LEN).astype(np.uint64)
        # Fast vectorized 64-bit universal block hash
        h = np.bitwise_xor.reduce((mat + np.uint64(257)) * hash_w[None, :], axis=1)
        per_doc_uniq_hashes.append(np.unique(h))

    if per_doc_uniq_hashes:
        all_h = np.concatenate(per_doc_uniq_hashes)
        del per_doc_uniq_hashes
        uniq_h, sess_cnt = np.unique(all_h, return_counts=True)
        del all_h
        dup_mask = sess_cnt >= 2
        dup_keys = uniq_h[dup_mask]
        dup_mults = np.maximum(float(min_mult), 1.0 / np.sqrt(sess_cnt[dup_mask].astype(np.float32))).astype(np.float16)
    else:
        dup_keys = np.zeros(0, dtype=np.uint64)
        dup_mults = np.zeros(0, dtype=np.float16)

    dedup_mmap = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(total_toks,))
    dedup_mmap[:] = np.float16(1.0)
    n_dup_keys = len(dup_keys)
    n_damped_toks = 0

    if n_dup_keys > 0:
        for d in train_docs:
            slo, shi = int(offs[d, 0]), int(offs[d, 1])
            n_blk = (shi - slo) // B_LEN
            if n_blk <= 0:
                continue
            end_b = slo + n_blk * B_LEN
            mat = toks[slo:end_b].reshape(n_blk, B_LEN).astype(np.uint64)
            h = np.bitwise_xor.reduce((mat + np.uint64(257)) * hash_w[None, :], axis=1)
            idx = np.searchsorted(dup_keys, h)
            hit = (idx < n_dup_keys) & (dup_keys[np.minimum(idx, n_dup_keys - 1)] == h)
            if not np.any(hit):
                continue
            blk_m = np.where(hit, dup_mults[np.minimum(idx, n_dup_keys - 1)], np.float16(1.0))
            tok_m = np.repeat(blk_m, B_LEN)
            c_sl = cats[slo:end_b]
            # Apply ONLY on context categories {0, 1, 2, 3, 8}; assistant synthesis/tool_calls keep 1.0
            ctx_mask = (c_sl <= 3) | (c_sl == 8)
            final_m = np.where(ctx_mask, tok_m, np.float16(1.0))
            n_damped_toks += int((final_m < 0.999).sum())
            dedup_mmap[slo:end_b] = final_m

    dedup_mmap.flush()
    ro_mmap = np.memmap(out_path, dtype=np.float16, mode="r", shape=(total_toks,))
    stats = {
        "n_dup_blocks": int(n_dup_keys),
        "damped_tok_frac": round(float(n_damped_toks) / max(1.0, float(total_toks)), 4),
        "dedup_build_s": round(time.perf_counter() - t0, 2),
    }
    return ro_mmap, stats


def build_eval_window_pack(
    src_toks,
    src_offs: np.ndarray,
    src_dec,
    doc_indices: np.ndarray,
    ctok,
    eval_doc_groups: dict,
    max_window: int = 32768,
):
    """Prebuilds exact `nanotb.score` + `nanotb.bpb` 32K evaluation windows on CPU for `seen`, `unseen`, and `sel`."""
    t0 = time.perf_counter()
    bos_id = int(ctok.bos_id)
    L_win = min(int(max_window), 32768) - 1
    out_groups = {}

    for grp_name, local_docs in eval_doc_groups.items():
        windows = []
        doc_bytes = np.zeros(len(local_docs), dtype=np.int64)
        for d_ord, loc_idx in enumerate(local_docs):
            src_idx = int(doc_indices[int(loc_idx)])
            text, _, _ = src_dec.decode_body(src_toks, int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1]))
            if not text:
                continue
            ids = ctok.encode(text)
            if not ids:
                continue
            spans = assistant_spans(text)
            if not spans:
                continue
            tcs = tool_call_spans(text, spans)
            if not tcs:
                continue
            ags = tool_args_spans(text, tcs)
            if not ags:
                continue
            ab = span_bytes(text, ags)
            if ab <= 0:
                continue
            off = np.asarray(ctok.token_offsets(text), dtype=np.int64).reshape(-1, 2)
            mo = model_output_mask(text, off, spans)
            mt = mo & model_output_mask(text, off, tcs)
            ma = mt & model_output_mask(text, off, ags)
            if not np.any(ma):
                continue
            doc_bytes[d_ord] = int(ab)
            ids_np = np.asarray(ids, dtype=np.int32)
            for lo, hi, s_prev, prepend in bpb_window_plan(len(ids_np), L_win, bos_id, int(ids_np[0])):
                off_b = 1 if prepend else 0
                s_eff = max(s_prev, lo + 1 - off_b)
                if s_eff >= hi:
                    continue
                ma_sl = ma[s_eff:hi]
                if not np.any(ma_sl):
                    # Static causal LM has zero cross-window state: windows with 0 scored tool_args tokens contribute 0 bits
                    continue
                rel_sc = np.flatnonzero(ma_sl)
                tgt_sc = ids_np[s_eff + rel_sc]
                pos_sc = (s_eff - lo + off_b - 1 + rel_sc).astype(np.int32)
                # Causal invariance: truncating input right after the last scored position gives identical logits on pos_sc!
                max_needed_in = int(pos_sc[-1]) + 1
                seg_end = min(hi, lo + max(1, max_needed_in - off_b))
                seg = ids_np[lo:seg_end]
                if prepend:
                    x_np = np.empty(len(seg) + 1, dtype=np.int32)
                    x_np[0] = bos_id
                    x_np[1:] = seg
                else:
                    x_np = seg.copy()
                windows.append((int(d_ord), x_np, pos_sc, tgt_sc.astype(np.int32)))

        # Sort windows descending by length so `[rank_ddp::world_ddp]` balances compute across all 8 DDP ranks
        windows.sort(key=lambda w: len(w[1]), reverse=True)
        out_groups[grp_name] = {
            "n_docs": int(len(local_docs)),
            "doc_bytes": doc_bytes,
            "total_bytes": int(doc_bytes.sum()),
            "windows": windows,
        }

    return out_groups, round(time.perf_counter() - t0, 2)


@torch.no_grad()
def evaluate_agentic_bpb_fast(
    model,
    head_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eval_group: dict,
    device: torch.device,
    eos_id: int,
    eot_id: int = -1,
    bf16_layer_views=None,
    w_ve_all_leaf=None,
    rank_ddp: int = 0,
    world_ddp: int = 1,
    use_ddp: bool = False,
) -> dict:
    """Exact 32K `AgenticBPB` (`bpb_tool_args`) evaluator bit-aligned to `model._M._eval_row_1d` (supports 8-rank DDP sharding)."""
    import torch.distributed as dist
    import model as M

    n_docs = int(eval_group["n_docs"])
    doc_bytes = eval_group["doc_bytes"]
    doc_bits = np.zeros(n_docs, dtype=np.float64)
    windows = eval_group["windows"]
    if n_docs == 0 or int(eval_group["total_bytes"]) == 0:
        return {"bpb": float("nan"), "bits": 0.0, "bytes": 0, "doc_bits": doc_bits, "doc_bytes": doc_bytes}

    sharded = bool(use_ddp and world_ddp > 1 and dist.is_initialized())
    my_windows = windows[int(rank_ddp) :: int(world_ddp)] if sharded else windows

    was_training = model.training
    model.eval()
    if bf16_layer_views is None:
        model._ws_dirty = True
    try:
        use_bf16 = device.type == "cuda"
        W_eval = head_weight.detach()
        if use_bf16 and W_eval.dtype != torch.bfloat16:
            W_eval = W_eval.to(dtype=torch.bfloat16)

        for d_ord, x_np, pos_sc_np, tgt_sc_np in my_windows:
            ids_1d = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
            cu_r, mx_r, pos_r, dk_r = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = ((~dk_r) | (ids_1d == int(eot_id))) if int(eot_id) >= 0 else (~dk_r)
            cos_m = rope_cos.index_select(0, pos_r)
            sin_m = rope_sin.index_select(0, pos_r)
            h = model.hidden(
                ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, mx_r),
                log_pos=lp_r, sink_local=sl_r,
                bf16_layer_views=bf16_layer_views, w_ve_all_leaf=w_ve_all_leaf,
            )

            pos_t = torch.from_numpy(pos_sc_np.astype(np.int64, copy=False)).to(device)
            tgt_t = torch.from_numpy(tgt_sc_np.astype(np.int64, copy=False)).to(device)
            h_sel = h.index_select(0, pos_t)
            bits_sum = 0.0
            for a in range(0, h_sel.shape[0], 2048):
                hs = h_sel[a : a + 2048]
                lg = (hs.to(W_eval.dtype) @ W_eval.t()).float()
                lse = torch.logsumexp(lg, dim=-1)
                tl = lg.gather(1, tgt_t[a : a + 2048, None])[:, 0]
                bits_sum += float(((lse - tl) / LN2).double().sum().item())
            doc_bits[d_ord] += bits_sum

        if sharded:
            bits_dev = torch.from_numpy(doc_bits).to(device=device, dtype=torch.float64)
            dist.all_reduce(bits_dev, op=dist.ReduceOp.SUM)
            doc_bits = bits_dev.cpu().numpy()
    finally:
        if was_training:
            model.train()

    tot_bits = float(doc_bits.sum())
    tot_bytes = int(doc_bytes.sum())
    return {
        "bpb": tot_bits / float(tot_bytes) if tot_bytes > 0 else float("nan"),
        "bits": tot_bits,
        "bytes": tot_bytes,
        "doc_bits": doc_bits,
        "doc_bytes": doc_bytes,
    }


@torch.no_grad()
def calibrate_head_temperature_fast(
    model,
    head_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eval_group: dict,
    base_sel: dict,
    device: torch.device,
    eos_id: int,
    eot_id: int = -1,
    rank_ddp: int = 0,
    world_ddp: int = 1,
    use_ddp: bool = False,
    min_gain: float = 5e-5,
) -> tuple:
    """Zero-FLOP post-SWA logit temperature sweep (`tau in [0.88..1.65]`) on `eval_group` (`sel`), verified under BF16 rounding."""
    import torch.distributed as dist
    import model as M

    n_docs = int(eval_group["n_docs"])
    tot_bytes = int(eval_group["total_bytes"])
    if n_docs == 0 or tot_bytes <= 0 or not math.isfinite(float(base_sel["bpb"])):
        return 1.0, False, base_sel

    tau_grid = [round(0.88 + 0.01 * i, 2) for i in range(78)]
    inv_taus = [1.0 / t for t in tau_grid]
    bits_grid = np.zeros(len(tau_grid), dtype=np.float64)

    sharded = bool(use_ddp and world_ddp > 1 and dist.is_initialized())
    windows = eval_group["windows"]
    my_windows = windows[int(rank_ddp) :: int(world_ddp)] if sharded else windows

    was_training = model.training
    model.eval()
    model._ws_dirty = True
    try:
        use_bf16 = device.type == "cuda"
        W_eval = head_weight.detach()
        if use_bf16 and W_eval.dtype != torch.bfloat16:
            W_eval = W_eval.to(dtype=torch.bfloat16)

        for _, x_np, pos_sc_np, tgt_sc_np in my_windows:
            ids_1d = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
            cu_r, mx_r, pos_r, dk_r = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = ((~dk_r) | (ids_1d == int(eot_id))) if int(eot_id) >= 0 else (~dk_r)
            cos_m = rope_cos.index_select(0, pos_r)
            sin_m = rope_sin.index_select(0, pos_r)
            h = model.hidden(
                ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, mx_r),
                log_pos=lp_r, sink_local=sl_r,
            )
            pos_t = torch.from_numpy(pos_sc_np.astype(np.int64, copy=False)).to(device)
            tgt_t = torch.from_numpy(tgt_sc_np.astype(np.int64, copy=False)).to(device)
            h_sel = h.index_select(0, pos_t)
            for a in range(0, h_sel.shape[0], 2048):
                hs = h_sel[a : a + 2048]
                lg = (hs.to(W_eval.dtype) @ W_eval.t()).float()
                tl = lg.gather(1, tgt_t[a : a + 2048, None])[:, 0]
                for j, inv_t in enumerate(inv_taus):
                    lse_j = torch.logsumexp(lg * inv_t, dim=-1)
                    bits_grid[j] += float(((lse_j - tl * inv_t) / LN2).double().sum().item())

        if sharded:
            bg_dev = torch.from_numpy(bits_grid).to(device=device, dtype=torch.float64)
            dist.all_reduce(bg_dev, op=dist.ReduceOp.SUM)
            bits_grid = bg_dev.cpu().numpy()

        bpb_grid = bits_grid / float(tot_bytes)
        j_best = int(np.argmin(bpb_grid))
        base_bpb = float(base_sel["bpb"])
        try_verify = int(
            abs(float(tau_grid[j_best]) - 1.0) >= 1e-6
            and (base_bpb - float(bpb_grid[j_best])) >= float(min_gain)
        )
        if sharded:
            dec_t = torch.tensor([j_best, try_verify], dtype=torch.int64, device=device)
            dist.broadcast(dec_t, src=0)
            j_best = int(dec_t[0].item())
            try_verify = int(dec_t[1].item())
        best_tau = float(tau_grid[j_best])
        if not try_verify:
            return 1.0, False, base_sel

        # Verify exact BF16-rounded scaled head weight before accepting
        w_scaled = (head_weight.detach().float() * (1.0 / best_tau)).to(dtype=head_weight.dtype)
        cal_sel = evaluate_agentic_bpb_fast(
            model, w_scaled, rope_cos, rope_sin, eval_group,
            device, eos_id, eot_id=eot_id,
            rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
        )
        accept = int((base_bpb - float(cal_sel["bpb"])) >= float(min_gain))
        if sharded:
            acc_t = torch.tensor([accept], dtype=torch.int64, device=device)
            dist.broadcast(acc_t, src=0)
            accept = int(acc_t.item())
        if accept:
            return best_tau, True, cal_sel
        return 1.0, False, base_sel
    finally:
        if was_training:
            model.train()


def _paired_bootstrap_delta(bits_a: np.ndarray, bytes_a: np.ndarray, bits_0: np.ndarray, bytes_0: np.ndarray, n_boot: int = 2000, seed: int = 20261201):
    valid = (bytes_a > 0) & (bytes_0 > 0)
    n = int(valid.sum())
    if n < 2:
        bpb_a = float(bits_a.sum() / max(1, bytes_a.sum()))
        bpb_0 = float(bits_0.sum() / max(1, bytes_0.sum()))
        return {"delta": bpb_a - bpb_0, "se": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    ba, na = bits_a[valid], bytes_a[valid].astype(np.float64)
    b0, n0 = bits_0[valid], bytes_0[valid].astype(np.float64)
    point = float(ba.sum() / na.sum() - b0.sum() / n0.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_a = ba[idx].sum(axis=1) / np.maximum(na[idx].sum(axis=1), 1.0)
    boot_0 = b0[idx].sum(axis=1) / np.maximum(n0[idx].sum(axis=1), 1.0)
    diffs = boot_a - boot_0
    return {
        "delta": point,
        "se": float(np.std(diffs, ddof=1)),
        "ci_lo": float(np.quantile(diffs, 0.025)),
        "ci_hi": float(np.quantile(diffs, 0.975)),
    }


def compute_paired_bootstrap_report(arm_results: dict, milestones_M: list) -> dict:
    """Builds complete equal-token curve + equal-time (`pre-SWA`, `post-SWA`) paired bootstrap summary vs `Arm 0`."""
    r0 = arm_results.get(0)
    summary_rows = []
    for arm_id in sorted(arm_results.keys()):
        r = arm_results[arm_id]
        post_u = r["post_swa"]["unseen"]
        post_s = r["post_swa"]["seen"]
        pre_u = r["pre_swa"]["unseen"]
        pre_s = r["pre_swa"]["seen"]
        post_sel = r["post_swa"]["sel"]

        if r0 is not None and arm_id != 0:
            pb_u = _paired_bootstrap_delta(
                post_u["doc_bits"], post_u["doc_bytes"],
                r0["post_swa"]["unseen"]["doc_bits"], r0["post_swa"]["unseen"]["doc_bytes"],
            )
            pb_pre = _paired_bootstrap_delta(
                pre_u["doc_bits"], pre_u["doc_bytes"],
                r0["pre_swa"]["unseen"]["doc_bits"], r0["pre_swa"]["unseen"]["doc_bytes"],
            )
        else:
            pb_u = {"delta": 0.0, "se": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
            pb_pre = {"delta": 0.0, "se": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}

        row = {
            "arm_id": int(arm_id),
            "name": r["name"],
            "params_M": r["params_M"],
            "steps": r["steps"],
            "tokens_M": round(r["tokens_M"], 2),
            "passes": round(r["passes"], 2),
            "train_s": round(r["train_s"], 1),
            "pre_seen_bpb": round(pre_s["bpb"], 5),
            "pre_unseen_bpb": round(pre_u["bpb"], 5),
            "pre_gap_bpb": round(pre_u["bpb"] - pre_s["bpb"], 5),
            "pre_delta_vs_0": round(pb_pre["delta"], 5),
            "post_seen_bpb": round(post_s["bpb"], 5),
            "post_unseen_bpb": round(post_u["bpb"], 5),
            "post_gap_bpb": round(post_u["bpb"] - post_s["bpb"], 5),
            "post_sel_bpb": round(post_sel["bpb"], 5),
            "delta_unseen_vs_0": round(pb_u["delta"], 5),
            "se_unseen": round(pb_u["se"], 5),
            "ci95_lo": round(pb_u["ci_lo"], 5),
            "ci95_hi": round(pb_u["ci_hi"], 5),
            "milestones": r.get("milestones", {}),
        }
        summary_rows.append(row)

    lines = []
    lines.append("\n=== [B][15m] sr-23 exp04 8-Arm Equal-Time Summary (Post-SWA & Pre-SWA, Paired Bootstrap B=2000 vs Arm 0) ===")
    lines.append(
        "| Arm | Name | Params | Tok(M) | Passes | PreSeen | PreUnseen | PostSeen | PostUnseen | Gap(U-S) | DeltaUnseen vs Arm0 | 95% CI | Sel32 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rw in summary_rows:
        lines.append(
            f"| {rw['arm_id']} | `{rw['name']}` | {rw['params_M']:.1f}M | {rw['tokens_M']:.1f} | {rw['passes']:.2f}x | "
            f"{rw['pre_seen_bpb']:.5f} | {rw['pre_unseen_bpb']:.5f} | "
            f"{rw['post_seen_bpb']:.5f} | **{rw['post_unseen_bpb']:.5f}** | {rw['post_gap_bpb']:+.5f} | "
            f"**{rw['delta_unseen_vs_0']:+.5f}** (±{rw['se_unseen']:.5f}) | "
            f"[{rw['ci95_lo']:+.5f}, {rw['ci95_hi']:+.5f}] | {rw['post_sel_bpb']:.5f} |"
        )

    lines.append("\n=== [B][15m] Equal-Token / Equal-Step Curves (UnseenBPB / SeenBPB / GapBPB across Passes) ===")
    hdr = "| Arm | Name | " + " | ".join(f"{m}M tok (U / S / Gap)" for m in milestones_M) + " |"
    sep = "|---|---|" + "|".join("---" for _ in milestones_M) + "|"
    lines.append(hdr)
    lines.append(sep)
    for rw in summary_rows:
        cells = []
        for m in milestones_M:
            mk = str(m)
            ms = rw["milestones"].get(mk) or rw["milestones"].get(int(m))
            if ms is None:
                cells.append("—")
            else:
                cells.append(f"{ms['unseen_bpb']:.5f} / {ms['seen_bpb']:.5f} / {ms['gap_bpb']:+.5f}")
        lines.append(f"| {rw['arm_id']} | `{rw['name']}` | " + " | ".join(cells) + " |")

    return {"rows": summary_rows, "markdown": "\n".join(lines)}


@torch.no_grad()
def collect_target_logprobs_fast(
    model,
    head_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eval_group: dict,
    device: torch.device,
    eos_id: int,
    eot_id: int = -1,
    rank_ddp: int = 0,
    world_ddp: int = 1,
    use_ddp: bool = False,
) -> np.ndarray:
    """Collects canonical 1D `float64` target log-probabilities `log p(y_i | x_<i)` across all windows in `eval_group`."""
    import torch.distributed as dist
    import model as M

    windows = eval_group["windows"]
    win_lens = [len(w[3]) for w in windows]
    win_offs = np.cumsum([0] + win_lens)
    total_targets = int(win_offs[-1])
    if total_targets == 0:
        return np.zeros(0, dtype=np.float64)

    lp_all = np.zeros(total_targets, dtype=np.float64)
    sharded = bool(use_ddp and world_ddp > 1 and dist.is_initialized())
    win_indices = range(int(rank_ddp), len(windows), int(world_ddp)) if sharded else range(len(windows))

    was_training = model.training
    model.eval()
    model._ws_dirty = True
    try:
        W_eval = head_weight.detach()
        if W_eval.dtype != model.embed.weight.dtype and device.type == "cuda":
            W_eval = W_eval.to(dtype=torch.bfloat16)

        for w_i in win_indices:
            _, x_np, pos_sc_np, tgt_sc_np = windows[w_i]
            n_t = len(tgt_sc_np)
            if n_t == 0:
                continue
            ids_1d = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
            cu_r, mx_r, pos_r, dk_r = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = ((~dk_r) | (ids_1d == int(eot_id))) if int(eot_id) >= 0 else (~dk_r)
            cos_m = rope_cos.index_select(0, pos_r)
            sin_m = rope_sin.index_select(0, pos_r)
            h = model.hidden(
                ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, mx_r),
                log_pos=lp_r, sink_local=sl_r,
            )
            pos_t = torch.from_numpy(pos_sc_np.astype(np.int64, copy=False)).to(device)
            tgt_t = torch.from_numpy(tgt_sc_np.astype(np.int64, copy=False)).to(device)
            h_sel = h.index_select(0, pos_t)
            w_lo = int(win_offs[w_i])
            for a in range(0, n_t, 2048):
                b = min(n_t, a + 2048)
                hs = h_sel[a:b]
                lg = (hs.to(W_eval.dtype) @ W_eval.t()).float()
                lse = torch.logsumexp(lg, dim=-1)
                tl = lg.gather(1, tgt_t[a:b, None])[:, 0]
                lp_all[w_lo + a : w_lo + b] = (tl - lse).double().cpu().numpy()

        if sharded:
            lp_dev = torch.from_numpy(lp_all).to(device=device, dtype=torch.float64)
            dist.all_reduce(lp_dev, op=dist.ReduceOp.SUM)
            lp_all = lp_dev.cpu().numpy()
        return lp_all
    finally:
        if was_training:
            model.train()


def eval_logprob_mixture_group(lp_list: list, weights: list, eval_group: dict) -> dict:
    """Evaluates exact convex probability mixture `sum_m w_m p_m(y | x)` from cached target log-probabilities."""
    n_docs = int(eval_group["n_docs"])
    tot_bytes = int(eval_group["total_bytes"])
    if n_docs == 0 or tot_bytes <= 0 or not lp_list:
        return {
            "bpb": float("nan"),
            "total_bits": 0.0,
            "total_bytes": 0,
            "n_docs": 0,
            "doc_bits": np.zeros(0, dtype=np.float64),
            "doc_bytes": np.zeros(0, dtype=np.int64),
        }

    sw = sum(max(1e-9, float(w)) for w in weights)
    w_norm = [max(1e-9, float(w)) / sw for w in weights]
    acc = None
    for lp_m, wm in zip(lp_list, w_norm):
        term = lp_m + math.log(wm)
        acc = term if acc is None else np.logaddexp(acc, term)

    bits_tok = -acc / LN2
    windows = eval_group["windows"]
    win_offs = np.cumsum([0] + [len(w[3]) for w in windows])
    doc_bits = np.zeros(n_docs, dtype=np.float64)
    for w_i, w_tup in enumerate(windows):
        d_idx = int(w_tup[0])
        lo, hi = int(win_offs[w_i]), int(win_offs[w_i + 1])
        if hi > lo:
            doc_bits[d_idx] += float(bits_tok[lo:hi].sum())
    tot_bits = float(doc_bits.sum())
    return {
        "bpb": tot_bits / float(tot_bytes),
        "total_bits": tot_bits,
        "total_bytes": tot_bytes,
        "n_docs": n_docs,
        "doc_bits": doc_bits,
        "doc_bytes": eval_group["doc_bytes"].copy(),
    }


def calibrate_ensemble_weights_fast(member_lps_by_split: list, eval_groups: dict, min_gain: float = 5e-5) -> dict:
    """Selects pure-static log-probability mixture weights on unseen `sel` and evaluates `seen` / `unseen`."""
    K = len(member_lps_by_split)
    unif_w = [1.0 / float(K)] * K
    sel_lps = [m["sel"] for m in member_lps_by_split]
    seen_lps = [m["seen"] for m in member_lps_by_split]
    unseen_lps = [m["unseen"] for m in member_lps_by_split]

    unif_sel = eval_logprob_mixture_group(sel_lps, unif_w, eval_groups["sel"])
    best_w = list(unif_w)
    best_sel = unif_sel
    cal_applied = False

    if K == 2 and int(eval_groups["sel"]["total_bytes"]) > 0 and math.isfinite(float(unif_sel["bpb"])):
        w0_grid = [round(0.20 + 0.025 * i, 4) for i in range(25)]
        cand_best_bpb = float(unif_sel["bpb"])
        cand_best_w = list(unif_w)
        cand_best_ev = unif_sel
        for w0 in w0_grid:
            w_cand = [w0, round(1.0 - w0, 4)]
            ev_c = eval_logprob_mixture_group(sel_lps, w_cand, eval_groups["sel"])
            if float(ev_c["bpb"]) < cand_best_bpb:
                cand_best_bpb = float(ev_c["bpb"])
                cand_best_w = w_cand
                cand_best_ev = ev_c
        if (float(unif_sel["bpb"]) - cand_best_bpb) >= float(min_gain):
            best_w = cand_best_w
            best_sel = cand_best_ev
            cal_applied = True

    ens_seen = eval_logprob_mixture_group(seen_lps, best_w, eval_groups["seen"])
    ens_unseen = eval_logprob_mixture_group(unseen_lps, best_w, eval_groups["unseen"])
    unif_unseen = eval_logprob_mixture_group(unseen_lps, unif_w, eval_groups["unseen"])
    return {
        "weights": best_w,
        "cal_applied": cal_applied,
        "unif_sel_bpb": round(float(unif_sel["bpb"]), 6),
        "sel": best_sel,
        "seen": ens_seen,
        "unseen": ens_unseen,
        "unif_unseen_bpb": round(float(unif_unseen["bpb"]), 6),
    }

