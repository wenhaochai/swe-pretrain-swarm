"""Group B (`sr-26`) Phase-3 Standalone Data-Efficiency & Anti-Memorization Toolkit.

Pure-static, split-agnostic (`--data` only, `0` `/data/dev` reads, `0` hardcoded subset names or
system prompts, `0` test-time adaptation / copy / pointer / cache states):

1. `compute_disp_args_prior`:
   - Computes exact normalized log-marginal prior `b_0[v] = log p_args(v)` over assistant `<tool_args>`
     target tokens (`cat in (6, 7)`, `pos >= 1` within each non-holdout session that contains chat headers).
   - Suppresses single-repository identifier bursts via concave per-repo count compression:
       `w_{r,v} = min(c_{r,v}, repo_cap) + burst_power * ((c_{r,v} - repo_cap) ** 0.5)_{+}`
     so universal tool-argument syntax/code tokens (`df_repo >> 1`) retain full mass while single-repo
     identifier bursts (`df_repo == 1, c_{r,v} >> repo_cap`) cannot inflate unseen-repo baseline logits.
   - Strictly normalized (`logsumexp(b_0) == 0.0` to FP64 precision) for compatibility with `z_loss`.

2. `classify_two_tier_extra_plan` & `allocate_two_tier_rank_subsets`:
   - Upgrades `dsir_extra.probe_extra_dsir_plan` for multi-hour (`2.5h` / `6h`) and arbitrary hidden-split
     token budgets without hardcoding subset names:
     - **Tier-0** (`d_hard <= hard_js_max`, matching `has_think`, `call_fmt`, AND `ws_tok` of primary `train/`):
       consumed 100% exclusively whenever estimated extra token demand fits within `tier0_max_passes` of
       Tier-0 `res=1` supply (e.g. `<= 1h` runs).
     - **Tier-1** (`d_think_fmt <= think_fmt_js_max`, `ws_tok != 'other'`, `res1_rate >= min_tier1_res1`):
       activated smoothly for spillover only when extra token demand exceeds `tier0_max_passes * supply_tier0`
       (e.g. `2.5h` / `6h` runs toward `<= 0.100` Dev AgenticBPB or small-Tier-0 hidden splits).

3. `build_golden_partition_bins`:
   - Inkling-aligned (`ctx_warmup = 1024` matching `sliding_window_size = 1024` & `rel_extent = 1024`)
     disjoint golden-ratio multi-window tiling (`96.9%` supervised token efficiency vs `75.0%` under `8192`
     fixed warmup, with `0` within-epoch target token overlap).
"""
from __future__ import annotations

import math
import numpy as np


def _logsumexp_f64(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))


def reorigin_pema_time(t_frac_cur: float, pema_start: float, eps: float = 1e-4) -> float:
    """Map `t_frac_cur in [pema_start, 1.0]` to `(eps, 1.0]` so EDM2 Power-EMA `(u_prev / u_cur)^(gamma+1)`
    drives snapshot-0 peak-LR weight `(eps / 1.0)^(gamma+1) -> 0` instead of `(pema_start / 1.0)^(gamma+1) = 32.7%`."""
    span = max(1e-6, 1.0 - float(pema_start))
    u = (float(t_frac_cur) - float(pema_start)) / span
    return float(max(float(eps), min(1.0, u)))


def compute_disp_args_prior(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    repo_ids: np.ndarray,
    excl_doc_indices: set[int],
    vocab_size: int,
    sh_id: int | None = None,
    forbid_ids: tuple[int, ...] = (),
    pseudo_count: float = 8.0,
    repo_cap: float = 0.0,
    burst_sqrt_scale: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Compute normalized `<tool_args>` log-marginal prior `b_0[v]` (`float32[vocab_size]`).

    Parameters
    ----------
    toks : uint16/int32 1D array of concatenated session token IDs (each ending with `eos_id`).
    cats : uint8 1D array aligned 1:1 with `toks` (`6` = synthesized `<tool_args>`, `7` = copied `<tool_args>`).
    offs : int64 1D array of length `n_docs + 1` giving `[lo, hi)` bounds per session in `toks`/`cats`.
    repo_ids : int64/int32 1D array of length `n_docs` (`>= 0` integer repository ID per session).
    excl_doc_indices : set of document indices held out for validation / temperature calibration (excluded!).
    vocab_size : model vocabulary size `V`.
    sh_id : `<|start_header_id|>` token ID; when provided, sessions without any header token are skipped
            so headerless fallback documents cannot pollute `<tool_args>` counts.
    forbid_ids : special token IDs (`bos_id`, `eos_id`, system-body macro IDs) excluded from target counts.
    pseudo_count : symmetric Dirichlet smoothing `m` per vocabulary ID (`default = 8.0`).
    repo_cap : linear count ceiling per `(repo, token)` before square-root burst compression (`<= 0` disables cap).
    burst_sqrt_scale : weight on `sqrt(max(0, c_{r,v} - repo_cap))` (`0.0` = hard cap, `1.0` = concave sqrt tail).
    """
    V = int(vocab_size)
    n_docs = len(offs) - 1
    if V <= 0 or n_docs <= 0:
        u = np.full(max(1, V), -math.log(max(1, V)), dtype=np.float32)
        return u, {"enabled": False, "reason": "empty_corpus", "n_fit_docs": 0, "n_args_targets": 0}

    # Group eligible document indices by repository ID so per-repo burst compression uses O(V) scratch only.
    repo_to_docs: dict[int, list[int]] = {}
    n_fit_docs = 0
    n_skipped_no_hdr = 0
    for d in range(n_docs):
        if d in excl_doc_indices:
            continue
        lo = int(offs[d])
        hi = int(offs[d + 1])
        # Exclude trailing EOS (`hi - 1`) and first token (`lo`, never a next-token target).
        end_excl_eos = hi - 1
        if end_excl_eos <= lo + 1:
            continue
        if sh_id is not None and sh_id >= 0:
            if not np.any(toks[lo:end_excl_eos] == sh_id):
                n_skipped_no_hdr += 1
                continue
        r = int(repo_ids[d]) if d < len(repo_ids) else d
        repo_to_docs.setdefault(r, []).append(d)
        n_fit_docs += 1

    eff_counts = np.zeros(V, dtype=np.float64)
    raw_counts = np.zeros(V, dtype=np.int64)
    df_repo = np.zeros(V, dtype=np.int32)
    use_cap = float(repo_cap) > 0.0
    cap_f = float(repo_cap)
    sqrt_s = float(burst_sqrt_scale)

    for _r, d_list in repo_to_docs.items():
        # Collect `<tool_args>` target tokens (`cat == 6` or `cat == 7`) at positions `lo + 1 .. hi - 2`
        seg_toks = []
        for d in d_list:
            lo = int(offs[d])
            end_excl_eos = int(offs[d + 1]) - 1
            t_slice = toks[lo + 1 : end_excl_eos]
            c_slice = cats[lo + 1 : end_excl_eos]
            mask = (c_slice == 6) | (c_slice == 7)
            if np.any(mask):
                seg_toks.append(t_slice[mask])
        if not seg_toks:
            continue
        r_toks = seg_toks[0] if len(seg_toks) == 1 else np.concatenate(seg_toks)
        u_ids, u_cnts = np.unique(r_toks, return_counts=True)
        valid = (u_ids >= 0) & (u_ids < V)
        if not np.all(valid):
            u_ids = u_ids[valid]
            u_cnts = u_cnts[valid]
        raw_counts[u_ids] += u_cnts
        df_repo[u_ids] += 1
        c_f = u_cnts.astype(np.float64)
        if use_cap:
            over = np.maximum(0.0, c_f - cap_f)
            w_f = np.minimum(c_f, cap_f) + sqrt_s * np.sqrt(over)
        else:
            w_f = c_f
        eff_counts[u_ids] += w_f

    for fid in forbid_ids:
        if 0 <= int(fid) < V:
            eff_counts[int(fid)] = 0.0
            raw_counts[int(fid)] = 0

    raw_total = int(raw_counts.sum())
    eff_total = float(eff_counts.sum())
    if raw_total <= 0 or eff_total <= 0.0:
        u = np.full(V, -math.log(V), dtype=np.float32)
        return u, {
            "enabled": False,
            "reason": "zero_args_targets",
            "n_fit_docs": n_fit_docs,
            "n_fit_repos": len(repo_to_docs),
            "n_args_targets": 0,
        }

    m = max(1e-6, float(pseudo_count))
    num = eff_counts + m
    log_p = np.log(num) - math.log(float(num.sum()))
    # Enforce exact FP64 normalization (`logsumexp == 0.0`)
    log_p -= _logsumexp_f64(log_p)
    b0 = log_p.astype(np.float32)

    n_seen_vocab = int((raw_counts > 0).sum())
    n_singleton_repo_vocab = int(((raw_counts > 0) & (df_repo == 1)).sum())
    stats = {
        "enabled": True,
        "reason": "ok",
        "n_fit_docs": int(n_fit_docs),
        "n_fit_repos": int(len(repo_to_docs)),
        "n_skipped_no_hdr": int(n_skipped_no_hdr),
        "n_args_targets_raw": int(raw_total),
        "n_args_targets_eff": round(eff_total, 1),
        "compression_ratio": round(eff_total / max(1.0, float(raw_total)), 4),
        "n_seen_args_vocab": n_seen_vocab,
        "n_singleton_repo_args_vocab": n_singleton_repo_vocab,
        "b0_min": round(float(b0.min()), 4),
        "b0_max": round(float(b0.max()), 4),
    }
    return b0, stats


def _js_divergence_dict(p_counts: dict, q_counts: dict) -> float:
    keys = set(p_counts.keys()) | set(q_counts.keys())
    if not keys:
        return 0.0
    p_tot = float(sum(p_counts.values()))
    q_tot = float(sum(q_counts.values()))
    if p_tot <= 0.0 or q_tot <= 0.0:
        return 1.0
    js = 0.0
    for k in keys:
        p = float(p_counts.get(k, 0)) / p_tot
        q = float(q_counts.get(k, 0)) / q_tot
        m = 0.5 * (p + q)
        if p > 0.0 and m > 0.0:
            js += 0.5 * p * math.log(p / m, 2.0)
        if q > 0.0 and m > 0.0:
            js += 0.5 * q * math.log(q / m, 2.0)
    return float(max(0.0, min(1.0, js)))


def classify_two_tier_extra_plan(
    primary_hists: dict[str, dict],
    subset_records: list[dict],
    hard_js_max: float = 0.30,
    soft_js_max: float = 0.68,
    tier1_think_fmt_js_max: float = 0.25,
    tier1_min_res1: float = 0.15,
    bytes_per_tok: float = 4.15,
) -> dict:
    """Split-agnostic 2-Tier `Trajectory-DSIR v2` classifier over probed `extra/*` subset records.

    Each entry in `subset_records` provides:
      `{"subset": str, "path": str, "size_bytes": int, "res1_rate": float, "hists": dict[str, dict]}`
    (exactly as produced by `dsir_extra._probe_subset_hists`, with zero hardcoded subset names).
    """
    hard_keys = ("has_think", "call_fmt", "ws_tok")
    think_fmt_keys = ("has_think", "call_fmt")
    soft_keys = ("sys_bin", "think_bin", "t0_name", "act_bin", "lang")

    tier0: list[dict] = []
    tier1: list[dict] = []
    rejected: list[dict] = []

    for rec in subset_records:
        if rec is None or rec.get("error"):
            continue
        hists = rec.get("hists") or rec.get("marginals") or {}
        res1 = float(rec.get("res1_rate", -1.0))
        sz_b = max(0, int(rec.get("size_bytes", 0)))
        # gzip coding sessions average ~3.75x compression -> ~0.90 tokens per `.jsonl.gz` byte
        est_raw_bytes = float(sz_b) * 3.75
        est_total_toks = est_raw_bytes / max(1.0, float(bytes_per_tok))
        est_res1_toks = est_total_toks * max(0.0, res1) if res1 >= 0.0 else 0.0

        d_hard = float(max(_js_divergence_dict(primary_hists.get(k, {}), hists.get(k, {})) for k in hard_keys))
        d_tf = float(max(_js_divergence_dict(primary_hists.get(k, {}), hists.get(k, {})) for k in think_fmt_keys))
        d_soft = float(np.mean([_js_divergence_dict(primary_hists.get(k, {}), hists.get(k, {})) for k in soft_keys]))

        ws_hist = hists.get("ws_tok") or {}
        ws_tot = max(1, sum(ws_hist.values()))
        other_frac = float(ws_hist.get("other", 0)) / float(ws_tot)

        entry = {
            "subset": rec["subset"],
            "path": rec.get("path", ""),
            "size_bytes": sz_b,
            "res1_rate": round(res1, 4),
            "d_hard": round(d_hard, 4),
            "d_think_fmt": round(d_tf, 4),
            "d_soft": round(d_soft, 4),
            "est_res1_toks": est_res1_toks,
        }

        if res1 > 0.05 and d_hard <= float(hard_js_max) and d_soft <= float(soft_js_max):
            d_score = 0.55 * d_hard + 0.45 * d_soft
            entry["tier"] = 0
            entry["d_score"] = round(d_score, 4)
            entry["affinity"] = round(max(0.14, math.exp(-3.2 * d_score) * (0.55 + 0.45 * min(1.0, res1))), 4)
            tier0.append(entry)
        elif res1 >= float(tier1_min_res1) and d_tf <= float(tier1_think_fmt_js_max) and other_frac < 0.35:
            d_score = 0.50 * d_tf + 0.50 * d_soft
            entry["tier"] = 1
            entry["d_score"] = round(d_score, 4)
            entry["affinity"] = round(max(0.10, math.exp(-2.6 * d_score) * (0.40 + 0.60 * min(1.0, res1))), 4)
            tier1.append(entry)
        else:
            entry["tier"] = -1
            rejected.append(entry)

    tier0.sort(key=lambda x: (-x["affinity"], x["d_score"], x["subset"]))
    tier1.sort(key=lambda x: (-x["affinity"], -x["res1_rate"], x["subset"]))

    return {
        "tier0": tier0,
        "tier1": tier1,
        "rejected": rejected,
        "tier0_est_res1_toks": float(sum(x["est_res1_toks"] for x in tier0)),
        "tier1_est_res1_toks": float(sum(x["est_res1_toks"] for x in tier1)),
    }


def allocate_two_tier_rank_subsets(
    two_tier_plan: dict,
    est_extra_demand_toks: float,
    world: int,
    tier0_max_passes: float = 0.45,
    max_tier1_share: float = 0.55,
) -> tuple[list[tuple[list[dict], int, int]], dict]:
    """Allocate `world` DDP ranks across Tier-0 and (only when needed) Tier-1 subsets.

    - Under `<= 1h` budgets (`est_extra_demand_toks <= tier0_max_passes * tier0_est_res1_toks`),
      `tier1_share == 0.0` so 100% of ranks draw pure zero-surface-shift Tier-0 trajectories.
    - Under `2.5h` / `6h` budgets (or hidden splits with small Tier-0), Tier-1 receives smooth
      spillover quota up to `max_tier1_share`.
    """
    t0 = list(two_tier_plan.get("tier0") or [])
    t1 = list(two_tier_plan.get("tier1") or [])
    W = max(1, int(world))
    demand = max(0.0, float(est_extra_demand_toks))
    s_t0 = float(two_tier_plan.get("tier0_est_res1_toks", 0.0))

    if not t0 and not t1:
        return [([], 0, 1) for _ in range(W)], {"active_tiers": [], "tier1_share": 0.0}

    if not t0:
        active = t1
        t1_share = 1.0
    elif not t1 or demand <= float(tier0_max_passes) * s_t0:
        active = t0
        t1_share = 0.0
    else:
        excess = demand - float(tier0_max_passes) * s_t0
        t1_share = min(float(max_tier1_share), max(0.0, excess / max(1.0, demand)))
        # Keep top `min(len(t1), max(2, W // 2))` Tier-1 subsets so each selected subset gets dedicated stream coverage
        t1_keep = t1[: max(2, min(len(t1), W // 2 + 1))]
        w0_sum = sum(float(x["affinity"]) for x in t0)
        w1_sum = sum(float(x["affinity"]) for x in t1_keep)
        active = []
        for x in t0:
            y = dict(x)
            y["eff_weight"] = (1.0 - t1_share) * float(x["affinity"]) / max(1e-9, w0_sum)
            active.append(y)
        for x in t1_keep:
            y = dict(x)
            y["eff_weight"] = t1_share * float(x["affinity"]) / max(1e-9, w1_sum)
            active.append(y)

    if "eff_weight" not in active[0]:
        w_sum = sum(float(x["affinity"]) for x in active)
        active = [dict(x, eff_weight=float(x["affinity"]) / max(1e-9, w_sum)) for x in active]

    weights = np.array([float(x["eff_weight"]) for x in active], dtype=np.float64)
    weights /= max(1e-12, weights.sum())
    exact = weights * float(W)
    counts = np.floor(exact).astype(np.int64)
    rem = int(W - int(counts.sum()))
    if rem > 0:
        order = np.argsort(-(exact - counts))
        for k in range(rem):
            counts[int(order[k % len(active)])] += 1

    rank_primary = []
    for s_i, c in enumerate(counts.tolist()):
        for r_loc in range(int(c)):
            rank_primary.append((s_i, r_loc, int(c)))
    while len(rank_primary) < W:
        s_i = len(rank_primary) % len(active)
        rank_primary.append((s_i, 0, 1))

    assignments = []
    for r in range(W):
        s0, r_loc, c_tot = rank_primary[r]
        rot = [active[(s0 + off) % len(active)] for off in range(len(active))]
        assignments.append((rot, int(r_loc), max(1, int(c_tot))))

    meta = {
        "active_subsets": [(x["subset"], x["tier"], round(float(x["eff_weight"]), 4)) for x in active],
        "tier1_share": round(float(t1_share), 4),
        "tier0_est_res1_B": round(s_t0 / 1e9, 3),
        "demand_B": round(demand / 1e9, 3),
    }
    return assignments, meta


def build_golden_partition_bins(
    doc_indices: np.ndarray,
    offs: np.ndarray,
    sess_hashes: np.ndarray,
    T: int,
    ctx_warmup: int = 1024,
    epoch: int = 0,
    one_win_per_doc: bool = False,
) -> tuple[list[list[tuple[int, int, int, int]]], list[tuple[int, int, int, int]]]:
    """Disjoint Golden-Phase Multi-Window Tiling (`ctx_warmup = 1024` matching Inkling SWA/rel_extent).

    Returns `(full_bins, short_segments)` where each segment is `(doc_idx, tok_lo, tok_hi, warm_prefix)`.
    Within any single `epoch`, target intervals `[tok_lo + warm_prefix, tok_hi)` across all emitted
    windows of a document are 100% pairwise disjoint (`0` duplicate target tokens within an epoch!),
    while across epochs `>= 1` interior phase shifts follow the low-discrepancy golden ratio `phi`.
    """
    T = int(T)
    warm_p = min(max(128, int(ctx_warmup)), T // 4)
    S = max(1, T - warm_p)
    phi = 0.6180339887498949
    n_sh = len(sess_hashes)

    full_bins: list[list[tuple[int, int, int, int]]] = []
    short_segs: list[tuple[int, int, int, int]] = []

    for s_idx_raw in doc_indices:
        s_idx = int(s_idx_raw)
        slo = int(offs[s_idx])
        shi = int(offs[s_idx + 1])
        n = shi - slo
        if n <= 1:
            continue
        if n <= T:
            short_segs.append((s_idx, slo, shi, 0))
            continue

        hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if s_idx < n_sh else ((s_idx * 2654435761) & 0xFFFFFFFF)
        if one_win_per_doc:
            # Low-discrepancy rotating single window across epochs (`0` loss discard on `epoch == 0` head window)
            if int(epoch) == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            else:
                max_st = n - T
                frac = ((int(epoch) * phi) + (hv / 4294967296.0)) % 1.0
                st = min(max_st, int(frac * (max_st + 1)))
                wp = 0 if st == 0 else min(warm_p, st)
                full_bins.append([(s_idx, slo + st, slo + st + T, wp)])
            continue

        # Multi-window golden partition: Window 0 covers `[0, T)` with `warm=0`; subsequent windows
        # tile `[T - shift, n)` with stride `S = T - warm_p` so supervised spans `[st + warm, end)` partition `[0, n)`!
        full_bins.append([(s_idx, slo, slo + T, 0)])
        max_shift = min(max(0, S - warm_p), max(0, n - T))
        if int(epoch) >= 1 and max_shift > 0:
            phi_frac = ((int(epoch) * phi) + (hv / 4294967296.0)) % 1.0
            shift = min(max_shift, int(phi_frac * (max_shift + 1)))
        else:
            shift = 0

        # First continuation starts its supervised targets at `T` (`st = T - warm_p`), or shifted earlier on `epoch >= 1`
        # with adjusted warmup `warm_cur = T - st` so `[st + warm_cur, st + T) = [T, st + T)` remains 100% disjoint from `[0, T)`!
        cur_sup_start = T
        if shift > 0 and (n - T) > S:
            # Phase-shift interior boundary while keeping exact partition of `[T, n)`
            first_len = max(warm_p + 64, T - shift)
            st1 = cur_sup_start - warm_p
            end1 = min(n, st1 + first_len)
            if end1 - st1 == T:
                full_bins.append([(s_idx, slo + st1, slo + end1, warm_p)])
            else:
                short_segs.append((s_idx, slo + st1, slo + end1, warm_p))
            cur_sup_start = end1

        while cur_sup_start < n:
            rem_sup = n - cur_sup_start
            if rem_sup >= S:
                st = cur_sup_start - warm_p
                full_bins.append([(s_idx, slo + st, slo + st + T, warm_p)])
                cur_sup_start += S
            else:
                # Tail window: anchor `[n - T, n)` with exact `warm_tail = cur_sup_start - (n - T)` so `[cur_sup_start, n)` is supervised once!
                st_tail = n - T
                warm_tail = cur_sup_start - st_tail
                full_bins.append([(s_idx, slo + st_tail, slo + n, warm_tail)])
                break

    return full_bins, short_segs
