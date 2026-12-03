"""Portable Group B Data Curation, Packing & Curriculum Toolkit (`groupb_data.py`, `sr-33`).

Designed for drop-in use on Unlooped `Inkling 2 Mini` (`loop_num_passes = 1`) and the upcoming
frozen `/opt/start/inkling_ref/` trunk (`2026-12-02 14:30 UTC` Phase 3 Mandate).

Strictly obeys `/task_live/README.md §1.2` (Dataset-Transfer Rule):
  - Zero hardcoded repo names, subset names, file sizes, or system-prompt strings.
  - Every corpus statistic (recurring system-body macros, repository token shares, Tier R1 vs R2
    resolution strata, instance duplicates, and `<tool_args>` unigram priors) is discovered
    dynamically at runtime strictly from `--data/train` (zero held-out eval reads).
"""
import collections
import heapq
import json
import math
import os
import re
import subprocess
import sys
import threading
import traceback

import numpy as np

_SYS_HDR_STR_RE = re.compile(
    r"<\|start_header_id\|>system<\|end_header_id\|>\n?(.*?)(?:<\|eot_id\|>|<\|start_header_id\|>)",
    re.DOTALL,
)


def discover_system_body_macros(
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec,
    sample_docs: int = 1600,
    min_chars: int = 256,
    min_frac: float = 0.015,
    max_macros: int = 4,
    seed: int = 0,
):
    """Discover recurring verbatim `system`-turn bodies dynamically on `--data/train`.

    Returns a list of UTF-8 `str` bodies ordered by descending frequency (`<= max_macros`),
    suitable for direct registration in `CopyTikTok.special_tokens` (100% lossless roundtrip).
    """
    n_docs = len(src_offs)
    if n_docs == 0 or max_macros <= 0:
        return []
    rng = np.random.default_rng(int(seed) + 31337)
    take = min(n_docs, int(sample_docs))
    idxs = rng.choice(n_docs, size=take, replace=False) if take < n_docs else np.arange(n_docs)
    counts = collections.Counter()
    has_decode_body = hasattr(src_dec, "decode_body")
    for d_i in idxs:
        lo, hi = int(src_offs[d_i, 0]), int(src_offs[d_i, 1])
        head_hi = min(hi, lo + 2560)
        if head_hi <= lo:
            continue
        if has_decode_body:
            text, _, _ = src_dec.decode_body(src_toks, lo, head_hi)
        else:
            raw = src_dec.decode_bytes(src_toks[lo:head_hi])
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        m = _SYS_HDR_STR_RE.search(text)
        if m:
            body = m.group(1)
            if len(body) >= int(min_chars) and "<|" not in body:
                counts[body] += 1
    min_cnt = max(4, int(math.ceil(float(min_frac) * take)))
    macros = [body for body, cnt in counts.most_common(int(max_macros)) if cnt >= min_cnt]
    return macros


def strip_known_macros_text(text: str, macro_bodies: list) -> str:
    """Remove discovered recurring system bodies from `text` before BPE merge training."""
    if not macro_bodies:
        return text
    for s in macro_bodies:
        if s in text:
            text = text.replace(s, "")
    return text


def compute_r1safe_selection_plan(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool = True,
    tier_a_frac: float = 0.78,
    repo_alpha: float = 0.35,
    quality_mode: str = "r1safe",
    q_r1_unsolved: float = 0.65,
    q_r2_res0: float = 0.20,
    res0_rel: float = 0.16,
    dup_rel: float = 0.22,
):
    """Compute per-session inclusion probabilities `p_inc` without `mean_q` inflation.

    Fixes the `mean_q[repo_ids]` division bug in `base_inkling/train.py:1293`:
      - Dividing `q_raw` by `mean_q[repo]` inflated 100%-failed `Tier R1` repos by `6.25x` and
        single-pass mixed repos by `4.10x`.
      - Conversely, blind `q_res0 = 0.16` everywhere (`quality_mode='blind_res0'`) starves all
        `~18%` `Tier R1` unsolved-only repositories by `6.25x`.
      - `quality_mode='r1safe'` applies `q = 1.00` (`resolved == 1`), `q = q_r1_unsolved` (`0.65`)
        on `Tier R1` repos with zero solved sessions, and `q = q_r2_res0` (`0.20`) on `resolved == 0`
        inside `Tier R2` repos that already have solved sessions, multiplied directly by sublinear
        repository balancing `repo_w = clip((repo_toks / med)^(-repo_alpha), 0.20, 2.50)`.
    """
    N = len(offs)
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, int(T)).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    is_hold = np.zeros(N, dtype=bool)
    for h_i in holdout_set:
        if 0 <= h_i < N:
            is_hold[h_i] = True
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None and len(meta[0]) == N:
        res_arr, repos, insts = meta
        res_arr = np.asarray(res_arr, dtype=np.int8)
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N

    use_res = bool(np.any(res_arr == 1) and np.any(res_arr == 0))
    use_repo = any(bool(r) for r in repos)
    use_inst = any(bool(k) for k in insts)

    if use_repo:
        rmap = {}
        repo_ids = np.empty(N, dtype=np.int64)
        for i, r in enumerate(repos):
            key = r if r else f"__h_{int(prompt_hashes[i])}"
            rid = rmap.get(key)
            if rid is None:
                rid = len(rmap)
                rmap[key] = rid
            repo_ids[i] = rid
        n_repos = len(rmap)
    else:
        rmap = {}
        repo_ids = np.empty(N, dtype=np.int64)
        for i in range(N):
            key = int(prompt_hashes[i])
            rid = rmap.get(key)
            if rid is None:
                rid = len(rmap)
                rmap[key] = rid
            repo_ids[i] = rid
        n_repos = len(rmap)
        use_repo = n_repos >= 16

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo and repo_alpha > 0.0:
        pos_toks = repo_toks[repo_toks > 0.0]
        med_toks = float(np.median(pos_toks)) if len(pos_toks) > 0 else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_toks)) ** (-float(repo_alpha)), 0.20, 2.50)
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    # Identify Tier R1 (unsolved-only) vs Tier R2 (has >= 1 resolved == 1 session) repositories
    repo_has_res1 = np.zeros(n_repos, dtype=bool)
    if use_res:
        for i in range(N):
            if (not is_hold[i]) and res_arr[i] == 1:
                repo_has_res1[repo_ids[i]] = True

    by_inst = collections.defaultdict(list)
    if use_inst:
        for i in range(N):
            if not is_hold[i]:
                key = insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"
                by_inst[key].append(i)
    else:
        for i in range(N):
            if not is_hold[i]:
                by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < max(1, N - int(is_hold.sum()))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(
                grp,
                key=lambda idx: (
                    (1 if (use_res and res_arr[idx] == 1) else 0),
                    -abs(int(lens[idx]) - med_len),
                    -idx,
                ),
            )
            is_prim[best] = True

    q_raw = np.ones(N, dtype=np.float64)
    if use_res and quality_mode != "uniform":
        if quality_mode == "r1safe":
            is_r1_doc = ~repo_has_res1[repo_ids]
            q_raw[(res_arr == 0) & is_r1_doc] *= float(q_r1_unsolved)
            q_raw[(res_arr == 0) & (~is_r1_doc)] *= float(q_r2_res0)
        elif quality_mode == "blind_res0":
            q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst and quality_mode != "uniform":
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Zero `mean_q` division! Direct product of sublinear repository balance and tier-safe quality.
    score = repo_w[repo_ids] * q_raw
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    if quality_mode == "uniform" and (not use_repo or repo_alpha <= 0.0):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff or tot_eff <= 0.0:
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_hold] = 0.0

    n_r1_repos = int(np.sum((repo_toks > 0.0) & (~repo_has_res1))) if use_res else 0
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "quality_mode": str(quality_mode),
        "repo_alpha": float(repo_alpha),
        "n_repos_tot": int(n_repos),
        "n_r1_unsolved_repos": int(n_r1_repos),
        "use_res": bool(use_res),
        "use_repo": bool(use_repo),
        "use_inst": bool(use_inst),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excludes `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
        self.N = len(p_inc)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in holdout_set and p_inc[i] > 0.0:
                by_repo[int(repo_ids[i])].append(i)

        rng = np.random.default_rng((int(seed), 424242))
        always_list = []
        rest_idx_parts, rest_cp_parts, rest_cc_parts, rest_u0_parts = [], [], [], []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            always_list.append(grp[0])
            u0 = float(rng.random())
            if len(grp) > 1:
                r_idxs = np.asarray(grp[1:], dtype=np.int64)
                ps = p_inc[r_idxs].astype(np.float64)
                cc = np.cumsum(ps)
                cp = np.empty_like(cc)
                cp[0] = 0.0
                cp[1:] = cc[:-1]
                rest_idx_parts.append(r_idxs)
                rest_cp_parts.append(cp)
                rest_cc_parts.append(cc)
                rest_u0_parts.append(np.full(len(r_idxs), u0, dtype=np.float64))

        self.always_idx = np.asarray(always_list, dtype=np.int64) if always_list else np.zeros(0, dtype=np.int64)
        if rest_idx_parts:
            self.rest_idx = np.concatenate(rest_idx_parts)
            self.rest_c_prev = np.concatenate(rest_cp_parts)
            self.rest_c_curr = np.concatenate(rest_cc_parts)
            self.rest_u0 = np.concatenate(rest_u0_parts)
        else:
            self.rest_idx = np.zeros(0, dtype=np.int64)
            self.rest_c_prev = np.zeros(0, dtype=np.float64)
            self.rest_c_curr = np.zeros(0, dtype=np.float64)
            self.rest_u0 = np.zeros(0, dtype=np.float64)

    def sample_mask(self, epoch: int) -> np.ndarray:
        keep = np.zeros(self.N, dtype=bool)
        if self.N == 0:
            return keep
        if len(self.always_idx) > 0:
            keep[self.always_idx] = True
        if len(self.rest_idx) > 0:
            u = (self.rest_u0 + float(epoch) * self.PHI) % 1.0
            hit = np.floor(u + self.rest_c_curr) > np.floor(u + self.rest_c_prev)
            keep[self.rest_idx[hit]] = True
        return keep


def _splitmix64_u01(k0: int, k1: int) -> float:
    """Deterministic SplitMix64 hash -> IEEE-754 uniform float in [0.0, 1.0)."""
    z = (((int(k0) & 0xFFFFFFFFFFFFFFFF) * 0x9E3779B97F4A7C15)
         ^ (((int(k1) + 1) & 0xFFFFFFFFFFFFFFFF) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return (z >> 11) * (1.0 / (1 << 53))


def _sample_prop_window(scores: list, prop_alpha: float, u01: float) -> int:
    """Exact micro-averaged proportional window sampler:
    p(w) proportional to n_args(w) + prop_alpha * mean(n_args).
    Matches exact micro-averaged `dev_bpb_tool_args` objective without best-of-K mode collapse.
    Falls back cleanly to uniform if all windows have 0 <tool_args> tokens.
    """
    n_win = len(scores)
    if n_win <= 1:
        return 0
    tot = sum(scores)
    if tot <= 0:
        return min(n_win - 1, int(u01 * n_win))
    mean_sc = tot / float(n_win)
    floor = max(0.0, float(prop_alpha)) * mean_sc
    tot_w = tot + floor * n_win
    target = u01 * tot_w
    acc = 0.0
    for wc, sc in enumerate(scores):
        acc += sc + floor
        if target < acc:
            return wc
    return n_win - 1


def build_block_arg_cs(cats_mmap: np.ndarray, block: int = 256) -> np.ndarray:
    """Build block-level int64 prefix sum of `<tool_args>` tokens `(cats == 6) | (cats == 7)`
    in streaming 16M-token chunks (~2s and ~48 MB for 1.5B tokens; deterministic across all ranks).
    """
    n = int(len(cats_mmap))
    b = max(1, int(block))
    nb = n // b
    has_tail = (nb * b) < n
    counts = np.zeros(nb + (1 if has_tail else 0), dtype=np.int32)
    chunk_blks = 65536
    for b0 in range(0, nb, chunk_blks):
        b1 = min(nb, b0 + chunk_blks)
        sl = cats_mmap[b0 * b:b1 * b].reshape(b1 - b0, b)
        counts[b0:b1] = ((sl == 6) | (sl == 7)).sum(axis=1, dtype=np.int32)
    if has_tail:
        tail = cats_mmap[nb * b:]
        counts[nb] = int(((tail == 6) | (tail == 7)).sum())
    cs = np.empty(len(counts) + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(counts, dtype=np.int64, out=cs[1:])
    return cs


def build_eval_aligned_bins_golden(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    golden_part_tile: bool = True,
    arg_blk_cs: np.ndarray = None,
    arg_blk: int = 256,
    prop_alpha: float = -1.0,
):
    """Eval-aligned `one_win_per_sess` rotating FFD bin packer with configurable warmup up to `T // 2`,
    optional exact micro-averaged proportional window sampling (`prop_alpha >= 0` with `arg_blk_cs`:
    `p(w) ~ n_args(w) + prop_alpha * mean(n_args)`), and optional `GoldenPartTile` Weyl gap filling.
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, int(T) // 2)
    # Allow warmup up to exact eval continuation boundary `S = T // 2` (fixes base_inkling's T//4 cap)
    warm = min(max(0, int(ctx_warmup)), S)
    min_gap = max(256, int(T) // 16)
    use_prop = (arg_blk_cs is not None) and (float(prop_alpha) >= 0.0) and (len(arg_blk_cs) > 1)
    blk = max(1, int(arg_blk))
    n_blks = (len(arg_blk_cs) - 1) if use_prop else 0

    full_bins = []
    short_segs = []
    long_pref_unused = []
    long_pref_all = []

    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        n = shi - slo
        if n <= 0:
            continue
        hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0))
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            if use_prop and n_win > 1:
                scs = []
                for wc in range(n_win):
                    if wc == 0:
                        c_lo, c_hi, c_sf = slo, slo + T, 0
                    elif wc == n_win - 1:
                        c_lo, c_hi, c_sf = shi - T, shi, warm
                    else:
                        c_lo, c_hi, c_sf = slo + wc * S, slo + wc * S + T, warm
                    b_lo = min(n_blks, (c_lo + c_sf) // blk)
                    b_hi = min(n_blks, (c_hi + blk - 1) // blk)
                    scs.append(max(0, int(arg_blk_cs[b_hi] - arg_blk_cs[b_lo])))
                w = _sample_prop_window(scs, float(prop_alpha), _splitmix64_u01(hv, epoch))
            else:
                w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
            if golden_part_tile:
                q_key = ((hv * 2654435761) + int(epoch) * 1640531527) & 0xFFFFFFFF
                cand = (q_key, s_idx, slo, shi)
                if w > 0:
                    long_pref_unused.append(cand)
                else:
                    long_pref_all.append(cand)
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = min(max(0, prev - lo), warm if lo > 0 else 0)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf)])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, b_idx))

    if golden_part_tile and heap:
        cands = long_pref_unused if long_pref_unused else long_pref_all
        if cands:
            cands.sort(key=lambda x: x[0])
            gaps = sorted(((T - used, b_idx) for (used, b_idx) in heap if (T - used) >= min_gap), reverse=True)
            n_c = len(cands)
            for g_i, (rem, b_idx) in enumerate(gaps):
                _, p_sidx, p_slo, p_shi = cands[g_i % n_c]
                take = min(rem, p_shi - p_slo)
                if take >= min_gap:
                    packed_bins[b_idx].append((p_sidx, p_slo, p_slo + take, 0))

    return full_bins + packed_bins


def retag_window_antecedents_(
    seg_ids: np.ndarray,
    seg_cats: np.ndarray,
    canon_lut: np.ndarray,
    start_pos: int = 1,
) -> int:
    """In-place antecedent-consistent `cat=7 -> cat=6` fix for non-zero window slices.

    Pre-tagged `cats_mmap` marks a tool-argument token as `cat=7` (copyable) if its
    canonical bigram appeared *anywhere* earlier in the full session — including before
    the window start `a_lo`, which is invisible to the model at inference! For any offset>0
    window, this checks whether an antecedent actually exists inside `[0, p - 1)` of the
    visible window; if not, it restores `cat=6` (novel tool argument).
    Verified 0/126,079 mismatches vs direct window tagging on >32K `/data/train` sessions.
    """
    n = len(seg_ids)
    if canon_lut is None or n < 2:
        return 0
    lo_chk = max(1, int(start_pos))
    if lo_chk >= n:
        return 0
    c7 = np.flatnonzero(seg_cats[lo_chk:n] == 7)
    if len(c7) == 0:
        return 0
    c7 = c7 + lo_chk
    ids64 = np.asarray(seg_ids, dtype=np.int64)
    c_ids = np.asarray(canon_lut[ids64], dtype=np.int64)
    bg = (c_ids[:-1] << 24) | c_ids[1:]
    i_arg = c7 - 1
    arg_keys = bg[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    idx_c = np.searchsorted(uniq_keys, bg)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]
    first_q = np.full(U, n + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)
    no_ant = first_q[inv_arg] >= i_arg
    flipped = int(no_ant.sum())
    if flipped:
        seg_cats[c7[no_ant]] = 6
    return flipped


def _fill_elig_u8(
    elig_u8: np.ndarray,
    pos: int,
    sf: int,
    L: int,
    orphan_ramp_end: int = 0,
    orphan_ramp_lo: float = 0.25,
):
    """Fill target-aligned `uint8` (`0..255`, representing `0.0..1.0`) eligibility weights on `[pos+sf, pos+L)`.
    When `sf > 0` (mid-document continuation) and `orphan_ramp_end > sf`, applies a smooth linear ramp
    `orphan_ramp_lo -> 1.0` over `[sf, min(L, orphan_ramp_end))` to recover prefix supervision without
    orphan-gradient variance; otherwise writes exact `255` (`1.0`).
    """
    if sf >= L:
        return
    elig_u8[pos + sf:pos + L] = 255
    if sf > 0 and orphan_ramp_end > sf:
        r_hi = min(L, int(orphan_ramp_end))
        span = r_hi - sf
        if span > 0:
            lo_f = max(0.0, min(1.0, float(orphan_ramp_lo)))
            ramp = np.rint(255.0 * np.linspace(lo_f, 1.0, span, dtype=np.float32)).astype(np.uint8)
            elig_u8[pos + sf:pos + r_hi] = np.maximum(np.uint8(1), ramp)


def assemble_and_tag_bin_safe(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    canon_lut: np.ndarray = None,
    orphan_ramp_end: int = 0,
    orphan_ramp_lo: float = 0.25,
):
    """Assemble `[T]` packed bin with exact `<eos>` document-boundary isolation and antecedent-consistent `cat=7->6` retagging."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=np.uint8)
    pos = 0
    n_segs = len(segs)
    for seg_i, (s_idx, a_lo, a_hi, sf) in enumerate(segs):
        L = min(int(a_hi - a_lo), T - pos)
        if L <= 0:
            break
        ids[pos:pos + L] = toks[a_lo:a_lo + L]
        if sf < L and s_idx >= 0:
            _fill_elig_u8(elig_tgt, pos, sf, L, orphan_ramp_end, orphan_ramp_lo)
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_lo + L]
            if sf > 0 and canon_lut is not None:
                retag_window_antecedents_(ids[pos:pos + L], cats[pos:pos + L], canon_lut, start_pos=sf)
        elif sf < L:
            _fill_elig_u8(elig_tgt, pos, sf, L, orphan_ramp_end, orphan_ramp_lo)
            cats[pos + sf:pos + L] = 6
        pos += L
        # Guarantee `<eos>` isolation between non-final packed segments (including GoldenPartTile prefixes)
        if seg_i + 1 < n_segs and L > 0 and ids[pos - 1] != eos_id:
            ids[pos - 1] = eos_id
            cats[pos - 1] = 0
            elig_tgt[pos - 1] = 0

    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id
    return ids, cats, elig_tgt


def compute_args_log_prior(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    vocab_size: int,
    alpha: float = 8.0,
    max_docs: int = 3000,
    seed: int = 0,
) -> np.ndarray:
    """Compute zero-centered `<tool_args>` unigram log-prior `b_v` strictly on non-holdout `--data/train`.

    Menon et al. (2021, ICLR, arXiv:2007.07314): `b_v = log((c_v + alpha) / sum_u (c_u + alpha))`.
    """
    n_docs = len(offs)
    elig_docs = [i for i in range(n_docs) if i not in holdout_set]
    if not elig_docs:
        return np.zeros(int(vocab_size), dtype=np.float32)
    rng = np.random.default_rng(int(seed) + 918273)
    if len(elig_docs) > max_docs:
        elig_docs = rng.choice(elig_docs, size=int(max_docs), replace=False).tolist()
    counts = np.zeros(int(vocab_size), dtype=np.float64)
    for d_i in elig_docs:
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if hi <= lo:
            continue
        c_slice = cats_mmap[lo:hi]
        mask = (c_slice == 6) | (c_slice == 7)
        if np.any(mask):
            t_slice = toks[lo:hi][mask]
            counts += np.bincount(t_slice, minlength=int(vocab_size))
    tot = float(counts.sum())
    if tot < 100.0:
        return np.zeros(int(vocab_size), dtype=np.float32)
    a = max(1e-3, float(alpha))
    probs = (counts + a) / (tot + a * float(vocab_size))
    logp = np.log(np.maximum(probs, 1e-12))
    logp -= float(logp.mean())
    return logp.astype(np.float32)


def compute_args_lse0_bias(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    vocab_size: int,
    eos_id: int,
    mpt: float = 8.0,
    repo_keys: list = None,
    repo_balance: bool = True,
) -> np.ndarray:
    """Compute exact `ArgsOnly-LSE0` (`logsumexp(b) == 0`) `<tool_args>` logit prior strictly on non-holdout `--data/train`.

    When `repo_balance=True`, weights each non-holdout session by `1 / sqrt(repo_args_toks)` so large
    training repos do not dominate the unigram marginal (Menon et al. 2021 ICLR, arXiv:2007.07314;
    sr-22/exp13 Sqrt-Repo-Balanced ArgsOnly-LSE0). Strictly train-split only; 100% dataset-transfer compliant.
    """
    V = int(vocab_size)
    n_docs = len(offs)
    elig_docs = [i for i in range(n_docs) if i not in holdout_set]
    if not elig_docs:
        return np.zeros(V, dtype=np.float32)

    repo_mass = {}
    if repo_balance and repo_keys is not None and len(repo_keys) >= n_docs:
        for d_i in elig_docs:
            lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
            if hi - lo < 2:
                continue
            t_slice = toks[lo:hi]
            c_slice = cats_mmap[lo:hi]
            m = ((c_slice[1:] == 6) | (c_slice[1:] == 7)) & (t_slice[:-1] != eos_id) & (t_slice[1:] != eos_id)
            nm = int(np.count_nonzero(m))
            if nm > 0:
                rk = str(repo_keys[d_i] or "")
                repo_mass[rk] = repo_mass.get(rk, 0.0) + float(nm)

    counts = np.zeros(V, dtype=np.float64)
    for d_i in elig_docs:
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if hi - lo < 2:
            continue
        t_slice = toks[lo:hi]
        c_slice = cats_mmap[lo:hi]
        m = ((c_slice[1:] == 6) | (c_slice[1:] == 7)) & (t_slice[:-1] != eos_id) & (t_slice[1:] != eos_id)
        if np.any(m):
            tgt = np.asarray(t_slice[1:][m], dtype=np.int64)
            bc = np.bincount(tgt, minlength=V)[:V]
            w_d = 1.0
            if repo_balance and repo_mass:
                rk = str(repo_keys[d_i] or "")
                w_d = 1.0 / math.sqrt(max(1.0, repo_mass.get(rk, 1.0)))
            counts += w_d * bc

    tot = float(counts.sum())
    if tot < 100.0:
        return np.zeros(V, dtype=np.float32)
    m_val = max(1e-3, float(mpt))
    scaled = counts * ((m_val * float(V)) / tot)
    b = np.log(scaled + 1.0) - math.log((m_val + 1.0) * float(V))
    return b.astype(np.float32)


def _pad_tail_eos(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


class ExtraShardPool:
    """Thread-safe zero-stall read-only mmap pool for background-tokenized `/data/train/extra/` shards.

    Supports two dynamically discovered tiers (`tier=0` closest exact-harness `<think> res=1` and
    `tier=1` remaining compatible `<think> res=1`) with linear WSD cooldown annealing strictly to
    `0.0` before cooldown (`zero_frac <= 0.78`) so WSD cooldown and post-extra SWA/PEMA train
    100% on pure `--data/train`. Enforces `<eos>` isolation between every packed segment.
    """

    def __init__(
        self,
        mode: str,
        rank: int,
        world: int,
        seed: int,
        body_p: float = 0.52,
        t0_share: float = 0.55,
        anneal_start: float = 0.72,
        zero_frac: float = 0.78,
        cd_t0_start: float = -1.0,
        cd_t0_end: float = 0.0,
        cd_t1_end: float = 0.0,
        ctx_warmup: int = 8192,
        canon_lut: np.ndarray = None,
        argdense_k: int = 1,
        prop_alpha: float = 0.15,
        pass_gate_full: float = 0.0,
        pass_gate_width: float = 0.15,
        orphan_ramp_end: int = 0,
        orphan_ramp_lo: float = 0.25,
    ):
        self.mode = str(mode)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.body_p = max(0.0, min(0.95, float(body_p)))
        self.t0_share = max(0.0, min(1.0, float(t0_share)))
        self.anneal_start = max(0.10, min(0.99, float(anneal_start)))
        self.zero_frac = max(self.anneal_start + 0.01, min(1.0, float(zero_frac)))
        self.cd_t0_start = float(cd_t0_start)
        self.cd_t0_end = max(0.0, min(0.95, float(cd_t0_end)))
        self.cd_t1_end = max(0.0, min(0.95, float(cd_t1_end)))
        self.ctx_warmup = int(ctx_warmup)
        self.orphan_ramp_end = max(0, int(orphan_ramp_end))
        self.orphan_ramp_lo = max(0.0, min(1.0, float(orphan_ramp_lo)))
        self.canon_lut = canon_lut
        self.argdense_k = max(1, int(argdense_k))
        self.prop_alpha = float(prop_alpha)
        self.pass_gate_full = max(0.0, float(pass_gate_full))
        self.pass_gate_start = max(0.0, self.pass_gate_full - max(0.01, float(pass_gate_width))) if self.pass_gate_full > 0.0 else 0.0

        self._lock = threading.Lock()
        self._seen_keys = set()
        self._shards = {0: [], 1: []}
        self._cur = {0: [0, 0, 0], 1: [0, 0, 0]}
        self._t_frac = 0.0
        self._prim_pass_frac = 0.0
        self.tot_toks_ready = {0: 0, 1: 0}
        self.tot_docs_ready = {0: 0, 1: 0}
        self.bins_drawn = {0: 0, 1: 0}
        self.toks_drawn = {0: 0, 1: 0}

    def set_t_frac(self, t_frac: float):
        self._t_frac = max(0.0, min(1.0, float(t_frac)))

    def set_prim_pass_frac(self, prim_pass_frac: float):
        self._prim_pass_frac = max(0.0, float(prim_pass_frac))

    def pass_gate_mult(self) -> float:
        if self.pass_gate_full <= 0.0:
            return 1.0
        if self._prim_pass_frac <= self.pass_gate_start:
            return 0.0
        if self._prim_pass_frac >= self.pass_gate_full:
            return 1.0
        return (self._prim_pass_frac - self.pass_gate_start) / max(1e-6, self.pass_gate_full - self.pass_gate_start)

    def add_shards(self, metas: list) -> int:
        added = 0
        for m in metas:
            if not isinstance(m, dict):
                continue
            key = str(m.get("prefix", ""))
            if not key or key in self._seen_keys:
                continue
            tier = int(m.get("tier", 0))
            if tier not in (0, 1):
                continue
            tok_p = m.get("tok_path", "")
            cat_p = m.get("cat_path", "")
            off_p = m.get("off_path", "")
            n_toks = int(m.get("n_toks", 0))
            if n_toks <= 0 or (not os.path.isfile(tok_p)) or (not os.path.isfile(cat_p)) or (not os.path.isfile(off_p)):
                continue
            try:
                tok_dt = np.uint32 if str(m.get("tok_dtype", "u16")) == "u32" else np.uint16
                toks_mm = np.memmap(tok_p, dtype=tok_dt, mode="r", shape=(n_toks,))
                cats_mm = np.memmap(cat_p, dtype=np.uint8, mode="r", shape=(n_toks,))
                offs = np.load(off_p)
                n_docs = len(offs)
                if n_docs <= 0:
                    continue
                my_docs = np.arange(self.rank, n_docs, self.world, dtype=np.int64)
                if len(my_docs) == 0:
                    my_docs = np.arange(n_docs, dtype=np.int64)
                rng_s = np.random.default_rng((self.seed, tier, int(m.get("shard_idx", 0)), self.rank))
                rng_s.shuffle(my_docs)
                arg_cs = None
                if self.argdense_k > 1 or self.prop_alpha >= 0.0:
                    arg_cs = np.empty(n_toks + 1, dtype=np.int32)
                    arg_cs[0] = 0
                    np.cumsum((cats_mm == 6) | (cats_mm == 7), dtype=np.int32, out=arg_cs[1:])
                entry = {
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs,
                    "my_docs": my_docs,
                    "arg_cs": arg_cs,
                    "n_toks": n_toks,
                    "n_docs": n_docs,
                    "subsets": m.get("subsets", []),
                }
                with self._lock:
                    self._seen_keys.add(key)
                    self._shards[tier].append(entry)
                    self.tot_toks_ready[tier] += n_toks
                    self.tot_docs_ready[tier] += n_docs
                added += 1
            except Exception:
                continue
        return added

    def current_probs(self):
        if self.mode == "off":
            return 0.0, 0.0
        gate = self.pass_gate_mult()
        if gate <= 0.0:
            return 0.0, 0.0
        with self._lock:
            has0 = len(self._shards[0]) > 0
            has1 = len(self._shards[1]) > 0
        if (not has0) and (not has1):
            return 0.0, 0.0
        tf = self._t_frac
        if self.mode == "naive":
            return (self.body_p * gate if has0 else 0.0), 0.0
        if self.mode == "tier0_only":
            if not has0:
                return 0.0, 0.0
            if tf < self.anneal_start:
                return self.body_p * gate, 0.0
            end_f = self.zero_frac if self.cd_t0_end <= 1e-6 else 1.0
            if self.cd_t0_end <= 1e-6 and tf >= end_f:
                return 0.0, 0.0
            p0_s = self.body_p if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
            u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
            return max(0.0, min(0.95, p0_s + u * (self.cd_t0_end - p0_s))) * gate, 0.0
        if tf < self.anneal_start:
            if has0 and has1:
                return self.body_p * self.t0_share * gate, self.body_p * (1.0 - self.t0_share) * gate
            return (self.body_p * gate, 0.0) if has0 else (0.0, self.body_p * gate)
        zero_both = (self.cd_t0_end <= 1e-6 and self.cd_t1_end <= 1e-6)
        end_f = self.zero_frac if zero_both else 1.0
        if zero_both and tf >= end_f:
            return 0.0, 0.0
        u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
        u1 = min(1.0, u * 2.0)
        p1_start = self.body_p * (1.0 - self.t0_share) if has1 else 0.0
        p0_body = (self.body_p * self.t0_share) if (has0 and has1) else (self.body_p if has0 else 0.0)
        p0_start = p0_body if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
        p1 = max(0.0, p1_start + u1 * (self.cd_t1_end - p1_start)) * gate if has1 else 0.0
        p0 = max(0.0, p0_start + u * (self.cd_t0_end - p0_start)) * gate if has0 else 0.0
        tot = p0 + p1
        if tot > 0.95:
            sc = 0.95 / tot
            p0 *= sc
            p1 *= sc
        return p0, p1

    def _next_doc(self, tier: int):
        with self._lock:
            sh_list = self._shards[tier]
            if not sh_list:
                return None
            sp, dp, p_idx = self._cur[tier]
            if sp >= len(sh_list):
                sp, dp, p_idx = 0, 0, p_idx + 1
            entry = sh_list[sp]
            if dp >= len(entry["my_docs"]):
                sp += 1
                dp = 0
                if sp >= len(sh_list):
                    sp = 0
                    p_idx += 1
                entry = sh_list[sp]
            doc_idx = int(entry["my_docs"][dp])
            dp += 1
            self._cur[tier] = [sp, dp, p_idx]
            return entry, doc_idx, p_idx

    def sample_bin(self, tier: int, T: int, bos_id: int, eos_id: int):
        """Pack length-`T` bin from without-replacement per-shard decks with strict `<eos>` isolation.
        When `argdense_k > 1` during body (`t_frac < anneal_start`), performs O(1) intra-doc best-of-K
        window selection on `>T` sessions via precomputed `arg_cs` (zero cross-session selection bias,
        100% session coverage), automatically reverting to `K=1` uniform during cooldown."""
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=np.uint8)
        pos = 0
        S = max(1, int(T) // 2)
        warm = min(max(0, self.ctx_warmup), max(1, int(T) // 4))
        ramp_end = min(self.orphan_ramp_end, max(1, int(T) // 4)) if self.orphan_ramp_end > 0 else 0
        k_eff = self.argdense_k if (self.argdense_k > 1 and self._t_frac < self.anneal_start) else 1
        for _ in range(16):
            if pos >= T:
                break
            rem = T - pos
            if pos > 0 and rem < 256:
                break
            nxt = self._next_doc(tier)
            if nxt is None:
                break
            entry, d_idx, p_idx = nxt
            slo = int(entry["offs"][d_idx, 0])
            shi = int(entry["offs"][d_idx, 1])
            n = shi - slo
            if n <= 1:
                continue
            if n <= rem:
                ids[pos:pos + n] = entry["toks"][slo:shi]
                cats[pos:pos + n] = entry["cats"][slo:shi]
                elig[pos:pos + n] = 255
                pos += n
                if pos < T and ids[pos - 1] != eos_id:
                    ids[pos - 1] = eos_id
                    cats[pos - 1] = 0
                    elig[pos - 1] = 0
            elif pos == 0:
                n_win = (n - T + S - 1) // S + 1
                w = p_idx % n_win
                arg_cs = entry.get("arg_cs")
                if self.prop_alpha >= 0.0 and n_win > 1 and arg_cs is not None:
                    # Exact micro-averaged proportional window sampling across body + cooldown:
                    # p(w) ~ n_args(w) + prop_alpha * mean(n_args).
                    scs = []
                    for wc in range(n_win):
                        if wc == 0:
                            c_lo, c_hi, c_sf = slo, slo + T, 0
                        elif wc == n_win - 1:
                            c_lo, c_hi, c_sf = shi - T, shi, warm
                        else:
                            c_lo, c_hi, c_sf = slo + wc * S, slo + wc * S + T, warm
                        scs.append(max(0, int(arg_cs[c_hi]) - int(arg_cs[c_lo + c_sf])))
                    u01 = _splitmix64_u01(
                        (int(d_idx) ^ (int(entry["n_toks"]) << 20)),
                        int(p_idx) * 1009 + self.rank * 31 + self.seed,
                    )
                    w = _sample_prop_window(scs, self.prop_alpha, u01)
                elif k_eff > 1 and n_win > 1 and arg_cs is not None:
                    best_w = w
                    best_sc = -1
                    stride_w = max(1, n_win // min(k_eff, n_win))
                    for j in range(min(k_eff, n_win)):
                        wc = (w + j * stride_w) % n_win
                        if wc == 0:
                            c_lo, c_hi, c_sf = slo, slo + T, 0
                        elif wc == n_win - 1:
                            c_lo, c_hi, c_sf = shi - T, shi, warm
                        else:
                            c_lo, c_hi, c_sf = slo + wc * S, slo + wc * S + T, warm
                        sc = int(arg_cs[c_hi]) - int(arg_cs[c_lo + c_sf])
                        if sc > best_sc:
                            best_sc = sc
                            best_w = wc
                    w = best_w
                if w == 0:
                    a_lo, a_hi, sf = slo, slo + T, 0
                elif w == n_win - 1:
                    a_lo, a_hi, sf = shi - T, shi, warm
                else:
                    a_lo, a_hi, sf = slo + w * S, slo + w * S + T, warm
                ids[:] = entry["toks"][a_lo:a_hi]
                cats[sf:] = entry["cats"][a_lo + sf:a_hi]
                _fill_elig_u8(elig, 0, sf, T, ramp_end, self.orphan_ramp_lo)
                if w > 0 and self.canon_lut is not None:
                    retag_window_antecedents_(ids, cats, self.canon_lut, start_pos=max(1, sf))
                pos = T
                break
            else:
                if rem >= 1024:
                    ids[pos:T] = entry["toks"][slo:slo + rem]
                    cats[pos:T] = entry["cats"][slo:slo + rem]
                    elig[pos:T] = 255
                    pos = T
                break
        _pad_tail_eos(ids, pos, T, eos_id)
        self.bins_drawn[tier] += 1
        self.toks_drawn[tier] += pos
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode,
                "t0_shards": len(self._shards[0]),
                "t1_shards": len(self._shards[1]),
                "t0_ready_M": round(self.tot_toks_ready[0] / 1e6, 1),
                "t1_ready_M": round(self.tot_toks_ready[1] / 1e6, 1),
                "t0_drawn_M": round(self.toks_drawn[0] / 1e6, 1),
                "t1_drawn_M": round(self.toks_drawn[1] / 1e6, 1),
                "t0_bins": int(self.bins_drawn[0]),
                "t1_bins": int(self.bins_drawn[1]),
                "argdense_k": int(self.argdense_k),
            }

    stats = summary


def compute_adaptive_extra_body_p(
    total_tok_budget: float,
    prim_unique_toks: float,
    max_prim_passes: float = 3.0,
    min_body_p: float = 0.52,
    max_body_p: float = 0.75,
    anneal_start: float = 0.72,
    zero_frac: float = 0.78,
) -> float:
    """Closed-form pass-budget controller for `ExtraShardPool(body_p=...)` (§1.2 compliant).

    Bounds expected primary-corpus exposure to `<= max_prim_passes * prim_unique_toks`
    across `sub10 15m`, `full 1h`, and `full 6h` regimes without hardcoded dataset sizes.
    """
    if total_tok_budget <= 0.0 or prim_unique_toks <= 0.0:
        return float(min_body_p)
    anneal_mid = max(1e-3, 0.5 * (float(anneal_start) + float(zero_frac)))
    prim_share_cap = (float(max_prim_passes) * float(prim_unique_toks)) / float(total_tok_budget)
    needed_extra_avg = max(0.0, 1.0 - prim_share_cap)
    raw_body_p = needed_extra_avg / anneal_mid
    return float(max(float(min_body_p), min(float(max_body_p), raw_body_p)))


def write_primary_domain_profile(langs, out_path: str) -> str:
    """Write full-corpus primary domain (language) distribution for DSIR-DomainMatch (§1.2 compliant).

    Zero hardcoded language names: counts whatever non-empty language tags appear in the primary
    training corpus. Returns `out_path` on success, or `""` when coverage is insufficient.
    """
    if not langs or not out_path:
        return ""
    cnt = collections.Counter()
    n_tot = len(langs)
    n_seen = 0
    for raw in langs:
        lg = str(raw or "").strip().lower()
        if lg and lg not in ("unknown", "none", "null"):
            cnt[lg] += 1
            n_seen += 1
    lang_cov = n_seen / float(max(1, n_tot))
    if n_seen == 0 or lang_cov < 0.25:
        return ""
    lang_dist = {k: v / float(n_seen) for k, v in cnt.most_common(64)}
    payload = {
        "n_docs": int(n_tot),
        "n_lang_seen": int(n_seen),
        "lang_cov": float(lang_cov),
        "lang_dist": lang_dist,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return out_path


def start_extra_worker(
    args,
    tok_json: str,
    extra_dir: str,
    stop_file: str,
    train_dir: str = "",
    hold_repos_file: str = "",
    r2_repos_file: str = "",
    primary_profile_file: str = "",
):
    """Spawn independent rank-0 `extra_worker.py` subprocess (§1.2 runtime DSIR discovery)."""
    mode = str(args.extra_mode)
    if mode == "off":
        return None
    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_worker.py")
    if not os.path.isfile(worker_py):
        print(f"[extra_worker] missing {worker_py}, disabling extra streaming", flush=True)
        return None
    extra_root = str(args.extra_root).strip() or (os.path.join(train_dir, "extra") if train_dir else "")
    primary_jsonl = os.path.join(train_dir, "sessions.jsonl.gz") if train_dir else ""
    if not extra_root or not os.path.isdir(extra_root):
        print(f"[extra_worker] extra_root={extra_root!r} absent; running primary-only", flush=True)
        return None

    raw_t0 = str(args.extra_tier0_subsets).strip()
    raw_t1 = str(args.extra_tier1_subsets).strip()
    if mode == "naive":
        t0_subs = "auto_naive" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "none"
        t0_think, t0_res1, t0_rr = 0, 0, 1
        t1_think, t1_res1, t1_rr = 0, 0, 0
        max_t0 = max(float(args.extra_max_toks_t0_b), float(args.extra_max_toks_t0_b) + float(args.extra_max_toks_t1_b))
        max_t1 = 0.0
    elif mode == "tier0_only":
        t0_subs = "auto" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "none"
        t0_think, t0_res1, t0_rr = 1, 1, 1
        t1_think, t1_res1, t1_rr = 1, 1, 0
        max_t0 = float(args.extra_max_toks_t0_b)
        max_t1 = 0.0
    else:
        t0_subs = "auto" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "auto" if raw_t1 in ("", "auto") else raw_t1
        t0_think, t0_res1, t0_rr = 1, 1, 1
        t1_think, t1_res1, t1_rr = 1, 1, 1
        max_t0 = float(args.extra_max_toks_t0_b)
        max_t1 = float(args.extra_max_toks_t1_b)

    os.makedirs(extra_dir, exist_ok=True)
    cmd = [
        sys.executable, worker_py,
        "--tok_json", tok_json,
        "--primary_jsonl", primary_jsonl,
        "--extra_root", extra_root,
        "--out_dir", extra_dir,
        "--stop_file", stop_file,
        "--tier0_subsets", t0_subs,
        "--tier1_subsets", t1_subs,
        "--t0_require_think", str(t0_think),
        "--t0_res1_only", str(t0_res1),
        "--t0_round_robin", str(t0_rr),
        "--t1_require_think", str(t1_think),
        "--t1_res1_only", str(t1_res1),
        "--t1_round_robin", str(t1_rr),
        "--shard_toks_m", str(float(args.extra_shard_toks_m)),
        "--max_toks_t0_b", str(max_t0),
        "--max_toks_t1_b", str(max_t1),
        "--max_gb", str(float(args.extra_max_gb)),
        "--threads", str(max(1, int(args.extra_threads))),
        "--extra_norm_v3", str(int(bool(args.extra_norm_v3))),
        "--mask_empty_args", str(int(bool(args.extra_mask_empty_args))),
        "--lang_match", str(int(bool(getattr(args, "extra_lang_match", 0)))),
        "--trunc_empty_sentinel", str(int(bool(getattr(args, "extra_trunc_post_submit", 0)))),
        "--domain_match", str(int(getattr(args, "extra_domain_match", 2))),
        "--excl_nonsub10", "0",
    ]
    if hold_repos_file:
        cmd.extend(["--hold_repos_file", hold_repos_file])
    if r2_repos_file and float(args.extra_r2_keep) < 1.0:
        cmd.extend(["--r2_repos_file", r2_repos_file, "--r2_keep", str(float(args.extra_r2_keep))])
    if primary_profile_file and os.path.isfile(primary_profile_file):
        cmd.extend(["--primary_profile_json", primary_profile_file])
    print(
        f"[extra_worker] spawning mode={mode} root={extra_root} t0={t0_subs} t1={t1_subs} "
        f"norm_v3={int(bool(args.extra_norm_v3))} dom_match={int(getattr(args, 'extra_domain_match', 2))} "
        f"r2_keep={args.extra_r2_keep} dir={extra_dir}",
        flush=True,
    )
    return subprocess.Popen(cmd, close_fds=True)


def poll_extra_shards_ddp(extra_dir: str, seen_files: set, extra_pool: ExtraShardPool, rank: int, use_ddp: bool) -> int:
    """Rank-0-guarded (`RECENT_FAILURES.md` N7) discovery & DDP broadcast of newly ready extra shards."""
    import torch.distributed as dist

    new_metas = []
    if rank == 0 and extra_dir:
        try:
            if os.path.isdir(extra_dir):
                for fn in sorted(os.listdir(extra_dir)):
                    if not fn.endswith(".ready.json") or fn in seen_files:
                        continue
                    fp = os.path.join(extra_dir, fn)
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            m = json.load(f)
                        seen_files.add(fn)
                        new_metas.append(m)
                    except Exception:
                        pass
        except Exception:
            traceback.print_exc()
            new_metas = []
    if use_ddp:
        obj = [new_metas]
        dist.broadcast_object_list(obj, src=0)
        new_metas = obj[0] if isinstance(obj[0], list) else []
    if new_metas:
        return extra_pool.add_shards(new_metas)
    return 0


class PowerEMAAccumulator:
    """Karras et al. (2024, CVPR) Post-Hoc Power-EMA weight accumulator (`w_k ~ (k / n)^gamma`).

    Must ONLY accumulate strictly AFTER extra-data annealing finishes (`t_frac >= extra_zero_frac`).
    """

    def __init__(self, gamma: float = 4.5):
        self.gamma = max(0.0, float(gamma))
        self.acc = None
        self.w_sum = 0.0
        self.n = 0

    def update(self, state_dict_cpu: dict, progress_u: float):
        u = max(1e-3, min(1.0, float(progress_u)))
        w = u ** self.gamma
        if self.acc is None:
            self.acc = {k: (v * w).clone() for k, v in state_dict_cpu.items()}
        else:
            for k, v in state_dict_cpu.items():
                self.acc[k].add_(v, alpha=w)
        self.w_sum += w
        self.n += 1

    def finalize(self) -> dict:
        if self.acc is None or self.w_sum <= 0.0:
            return None
        inv = 1.0 / self.w_sum
        return {k: (v * inv) for k, v in self.acc.items()}


_FAST_META_RES_RE = re.compile(rb'"resolved"\s*:\s*(true|false|1|0)')
_FAST_META_REPO_RE = re.compile(rb'"(?:repo_key|repo)"\s*:\s*"([^"\\]{1,160})"')
_FAST_META_INST_RE = re.compile(rb'"instance_id"\s*:\s*"([^"\\]{1,160})"')
_FAST_META_LANG_RE = re.compile(rb'"language"\s*:\s*"([^"\\]{1,32})"')


def scan_train_metadata_fast(train_dir: str, n_docs: int, timeout_s: float = 25.0, return_langs: bool = False):
    """Fast streaming regex scan of `--data/train/sessions.jsonl.gz` for `R1Safe-Quality` metadata.

    Returns `(res_arr[n_docs] int8, repos list[str], insts list[str])` (or 4-tuple adding `langs`
    when `return_langs=True`), or `None` if unavailable/timed out.
    """
    import gzip
    import time

    path = os.path.join(train_dir, "sessions.jsonl.gz")
    if n_docs <= 0 or not os.path.isfile(path):
        return None
    t0 = time.perf_counter()
    res = np.full(n_docs, -1, dtype=np.int8)
    repos = [""] * n_docs
    insts = [""] * n_docs
    langs = [""] * n_docs if return_langs else None
    def _iter_raw_lines(gz_p: str):
        try:
            import pyarrow as pa

            with pa.input_stream(gz_p, compression="gzip", buffer_size=4194304) as st:
                rem = b""
                while True:
                    chunk = st.read(4194304)
                    if not chunk:
                        if rem:
                            yield rem
                        return
                    parts = (rem + chunk).split(b"\n")
                    rem = parts[-1]
                    for ln in parts[:-1]:
                        if ln:
                            yield ln
            return
        except Exception:
            pass
        with gzip.open(gz_p, "rb") as fh:
            for ln in fh:
                if ln:
                    yield ln

    n_read = 0
    try:
        for line in _iter_raw_lines(path):
            if n_read >= n_docs:
                break
            if (n_read & 255) == 0 and (time.perf_counter() - t0) > float(timeout_s):
                return None
            # Metadata keys appear near the start or end of each JSONL record; scan head+tail slice.
            probe = line if len(line) <= 2048 else (line[:1024] + b" " + line[-1024:])
            mr = _FAST_META_RES_RE.search(probe)
            if mr:
                v = mr.group(1)
                res[n_read] = 1 if v in (b"true", b"1") else 0
            mp = _FAST_META_REPO_RE.search(probe)
            if mp:
                repos[n_read] = mp.group(1).decode("utf-8", errors="ignore")
            mi = _FAST_META_INST_RE.search(probe)
            if mi:
                insts[n_read] = mi.group(1).decode("utf-8", errors="ignore")
            if langs is not None:
                ml = _FAST_META_LANG_RE.search(probe)
                if ml:
                    langs[n_read] = ml.group(1).decode("utf-8", errors="ignore").strip().lower()
            n_read += 1
    except Exception:
        return None
    if n_read != n_docs:
        return None
    return (res, repos, insts, langs) if return_langs else (res, repos, insts)


# 9-category loss weights (0=tool_obs, 1=sys, 2=user, 3=think, 4=reply, 5=tc_shell,
# 6=arg_syn, 7=arg_cpy, 8=copy_src) for stock 128K `u32` Inkling drop-in (`w67_share ≈ 47%–50%`
# on real 32K `/data/train/tokens.bin`; avoids the >=75% over-weighting copy cliff while skipping
# 24-bit copy-split via `w[6]==w[7]` & `w[8]==w[0]` for ~3x faster CPU prefetch).
STOCK_SWEET_CAT_WEIGHTS = (0.20, 0.15, 0.25, 0.30, 0.35, 0.40, 2.20, 2.20, 0.20)
STOCK_EARLY_CTX_CAT_WEIGHTS = (0.30, 0.25, 0.35, 0.35, 0.35, 0.40, 1.35, 1.35, 0.30)


def compute_global_uniq_bitmap(x_local, vocab_size: int, y_local=None, group=None):
    """Exact global active-token IDs across DDP ranks via a `vocab_size`-byte `uint8` MAX all-reduce.

    Drop-in replacement for rank-0-only token uniqueness in stock Inkling's `sparse_embed_reduce=1`
    so independent per-rank extra shards never cause rank-local token-set divergence or NCCL hangs.
    """
    import torch
    import torch.distributed as dist

    v = int(vocab_size)
    dev = x_local.device
    bm = torch.zeros(v, dtype=torch.uint8, device=dev)
    bm[x_local.reshape(-1).clamp(0, v - 1)] = 1
    if y_local is not None and y_local is not x_local:
        bm[y_local.reshape(-1).clamp(0, v - 1)] = 1
    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.all_reduce(bm, op=dist.ReduceOp.MAX, group=group)
    return torch.nonzero(bm, as_tuple=False).squeeze(-1)


class StockInklingGroupBLoader:
    """Drop-in Group B replacement for stock `/opt/start/arch/inkling_2_mini/train.py::Loader` (`u32`/`u16`).

    Preserves the exact `(ids, cu, mx)` + `self.uniq` interface of stock `Loader` while adding:
      - `R1Safe-Quality` + `GoldenEpochResampler` + `GoldenPartTile` + `1-win-per-session`
      - Strict `<eos>` isolation + capped `ctx_warmup <= T // 4` continuation-window masking
      - Optional zero-hardcoding runtime 128K token-category weighting (`tok_json` + `cat_weights`,
        default `STOCK_SWEET_CAT_WEIGHTS` + optional two-phase `early_cat_weights` -> `cat_weights`)
      - Live async `/data/train/extra/` `.tok.u32`/`.tok.u16` mixing via `ExtraShardPool` (`extra_worker.py` v4)
    """

    def __init__(
        self,
        toks: np.ndarray,
        offs: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        doc_boundaries_fn,
        bos_id: int,
        eos_id: int,
        p_inc: np.ndarray = None,
        repo_ids: np.ndarray = None,
        holdout_set=None,
        extra_pool: ExtraShardPool = None,
        one_win_per_sess: bool = True,
        golden_part_tile: bool = True,
        ctx_warmup: int = 128,
        orphan_ramp_end: int = 4096,
        orphan_ramp_lo: float = 0.25,
        start_step: int = 0,
        tok_json: str = None,
        cat_weights=None,
        early_cat_weights=None,
        early_cat_end_frac: float = 0.40,
        mask_empty_args: bool = True,
    ):
        import queue

        self.toks = toks
        self.offs = np.asarray(offs, dtype=np.int64)
        self.T = int(T)
        self.B = int(B)
        self.world = max(1, int(world))
        self.rank = int(rank)
        assert self.B % self.world == 0, f"global batch {self.B} not divisible by world {self.world}"
        self.bl = self.B // self.world
        self.lo = self.rank * self.bl
        self.data_seed = int(data_seed)
        self.doc_boundaries_fn = doc_boundaries_fn
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.one_win_per_sess = bool(one_win_per_sess)
        self.golden_part_tile = bool(golden_part_tile)
        self.ctx_warmup = min(max(0, int(ctx_warmup)), max(1, self.T // 4))
        self.orphan_ramp_end = min(max(0, int(orphan_ramp_end)), max(1, self.T // 4)) if int(orphan_ramp_end) > 0 else 0
        self.orphan_ramp_lo = max(0.0, min(1.0, float(orphan_ramp_lo)))
        self.extra_pool = extra_pool
        if self.extra_pool is not None and (self.extra_pool.rank != 0 or self.extra_pool.world != 1):
            # Stock Inkling sparse embedding requires identical global `self.uniq` across all ranks,
            # so every rank must mirror the global extra stream and slice `[self.lo:self.lo + self.bl]`.
            if len(self.extra_pool._shards[0]) == 0 and len(self.extra_pool._shards[1]) == 0:
                self.extra_pool.rank = 0
                self.extra_pool.world = 1
            else:
                raise ValueError(
                    "StockInklingGroupBLoader requires extra_pool with rank=0, world=1 "
                    "for bit-exact global `self.uniq` parity across DDP ranks"
                )
        self.step = int(start_step)

        self._tagger = None
        self._cat_w_lut = None
        self._early_cat_w_lut = None
        self._early_cat_end_frac = max(0.0, min(1.0, float(early_cat_end_frac)))
        self._cur_t_frac = 0.0
        self._need_copy_split = False
        if tok_json:
            import extra_worker as _ew

            _tok_obj = _ew._load_worker_tokenizer(tok_json)
            self._tagger = _ew._StandaloneBaseTagger(_tok_obj, mask_empty_args=bool(mask_empty_args))
            w_main = STOCK_SWEET_CAT_WEIGHTS if cat_weights is None else tuple(float(x) for x in cat_weights)
            assert len(w_main) == 9, f"cat_weights must have 9 entries, got {len(w_main)}"
            self._cat_w_lut = np.asarray(w_main, dtype=np.float32)
            if early_cat_weights is not None:
                w_early = tuple(float(x) for x in early_cat_weights)
                assert len(w_early) == 9, f"early_cat_weights must have 9 entries, got {len(w_early)}"
                self._early_cat_w_lut = np.asarray(w_early, dtype=np.float32)
            for _lut in (self._cat_w_lut, self._early_cat_w_lut):
                if _lut is not None and (abs(float(_lut[6]) - float(_lut[7])) > 1e-6 or abs(float(_lut[8]) - float(_lut[0])) > 1e-6):
                    self._need_copy_split = True

        n_docs = len(self.offs)
        hold = set(holdout_set) if holdout_set else set()
        if p_inc is None:
            p_inc_arr = np.ones(n_docs, dtype=np.float64)
            for h in hold:
                if 0 <= int(h) < n_docs:
                    p_inc_arr[int(h)] = 0.0
        else:
            p_inc_arr = np.asarray(p_inc, dtype=np.float64)
        if repo_ids is None:
            r_ids = np.arange(n_docs, dtype=np.int64)
        else:
            r_ids = np.asarray(repo_ids, dtype=np.int64)
        self.resampler = GoldenEpochResampler(p_inc_arr, r_ids, hold, seed=self.data_seed + 777)

        self._stop = threading.Event()
        self._prefetch = 4
        self._q = queue.Queue(maxsize=self._prefetch)
        self._pending_lock = threading.Lock()
        self._pending_shards = []  # list of (visible_from_step, metas)
        self._pending_tfracs = []  # list of (visible_from_step, t_frac)
        self._consumed_step = int(self.step)
        self.uniq = None
        self.last_loss_mask = None
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def set_t_frac(self, t_frac: float, current_step: int = None):
        """Schedule `t_frac` update at a rank-identical future step so `self.uniq` & loss weights stay synchronized."""
        if self.extra_pool is None and self._early_cat_w_lut is None:
            return
        base_step = self._consumed_step if current_step is None else int(current_step)
        vis_step = base_step + self._prefetch + 2
        with self._pending_lock:
            self._pending_tfracs.append((vis_step, float(t_frac)))

    def register_extra_shards(self, metas, current_step: int = None):
        """Schedule newly discovered extra shards to activate at a rank-identical future step."""
        if not metas or self.extra_pool is None:
            return
        base_step = self._consumed_step if current_step is None else int(current_step)
        vis_step = base_step + self._prefetch + 2
        with self._pending_lock:
            self._pending_shards.append((vis_step, list(metas)))

    def close(self):
        self._stop.set()
        for _ in range(8):
            try:
                while not self._q.empty():
                    self._q.get_nowait()
            except Exception:
                pass
            if not self._th.is_alive():
                break
            self._th.join(timeout=0.5)

    def _build_epoch(self, ep: int):
        active = np.flatnonzero(self.resampler.sample_mask(ep))
        bins = build_eval_aligned_bins_golden(
            self.offs,
            T=self.T,
            sess_indices=active,
            one_win_per_sess=self.one_win_per_sess,
            sess_hashes=None,
            ctx_warmup=self.ctx_warmup,
            epoch=ep,
            golden_part_tile=self.golden_part_tile,
        )
        if not bins:
            bins = [[(0, int(self.offs[0, 0]), min(int(self.offs[0, 1]), int(self.offs[0, 0]) + self.T), 0)]]
        else:
            np.random.default_rng(self.data_seed + 131 * ep).shuffle(bins)
        return bins

    def _active_cat_w_lut(self):
        if self._cat_w_lut is None:
            return None
        if self._early_cat_w_lut is not None and self._cur_t_frac < self._early_cat_end_frac:
            return self._early_cat_w_lut
        return self._cat_w_lut

    def _elig_to_input_mask(self, ids: np.ndarray, elig: np.ndarray, cats: np.ndarray = None, w_lut: np.ndarray = None) -> np.ndarray:
        """Convert target-aligned eligibility `elig[t]` (`bool` or `uint8` `0..255`) and optional `cats[t]`
        into stock `train.py` input-aligned `w_mask[t]` for `tgt = torch.roll(ids, -1)`:
          - `w_mask[t] = scale[t + 1] * w_lut[cats[t + 1]]` iff `t < T - 1` and `elig[t + 1] > 0` and `ids[t] != eos_id`
          - `w_mask[T - 1] = 0.0` (never scores wrapped `torch.roll` target)
        """
        T = len(ids)
        w = np.zeros(T, dtype=np.float32)
        if T > 1:
            if elig.dtype == np.uint8:
                scale = elig[1:].astype(np.float32) * (1.0 / 255.0)
                valid = (elig[1:] > 0) & (ids[:-1] != self.eos_id)
            else:
                valid = elig[1:].astype(bool, copy=False) & (ids[:-1] != self.eos_id)
                scale = valid.astype(np.float32)
            if w_lut is not None and cats is not None:
                w[:-1] = np.where(valid, w_lut[cats[1:]] * scale, 0.0).astype(np.float32, copy=False)
            else:
                w[:-1] = np.where(valid, scale, 0.0).astype(np.float32, copy=False)
        return w

    def _assemble_primary(self, bin_spec, need_mask: bool = True, w_lut: np.ndarray = None):
        T = self.T
        ids = np.full(T, self.bos_id, dtype=np.int64)
        elig = np.zeros(T, dtype=np.uint8)
        pos = 0
        for _s_idx, a_lo, a_hi, sf in bin_spec:
            L = int(a_hi) - int(a_lo)
            if L <= 0 or pos >= T:
                continue
            take = min(L, T - pos)
            ids[pos:pos + take] = self.toks[a_lo:a_lo + take]
            sf_use = max(0, min(take, int(sf)))
            _fill_elig_u8(elig, pos, sf_use, take, self.orphan_ramp_end, self.orphan_ramp_lo)
            pos += take
        _pad_tail_eos(ids, pos, T, self.eos_id)
        if pos < T:
            elig[pos:] = 0
        if not need_mask:
            return ids, None
        cats = None
        if w_lut is not None and self._tagger is not None:
            cats = self._tagger.tag_session_slice(ids, 0, T, copy_split=self._need_copy_split)
        return ids, self._elig_to_input_mask(ids, elig, cats=cats, w_lut=w_lut)

    def _run(self):
        try:
            import torch

            use_pin = torch.cuda.is_available()
            s = self.step
            ep = 0
            bins = self._build_epoch(ep)
            cursor = 0
            while not self._stop.is_set():
                ready_metas = []
                ready_tfrac = None
                with self._pending_lock:
                    if self._pending_shards:
                        keep_s = []
                        for vs, ms in self._pending_shards:
                            if vs <= s:
                                ready_metas.extend(ms)
                            else:
                                keep_s.append((vs, ms))
                        self._pending_shards = keep_s
                    if self._pending_tfracs:
                        keep_t = []
                        for vs, tf in self._pending_tfracs:
                            if vs <= s:
                                ready_tfrac = tf
                            else:
                                keep_t.append((vs, tf))
                        self._pending_tfracs = keep_t
                if ready_metas and self.extra_pool is not None:
                    self.extra_pool.add_shards(ready_metas)
                if ready_tfrac is not None:
                    self._cur_t_frac = float(ready_tfrac)
                    if self.extra_pool is not None:
                        self.extra_pool.set_t_frac(ready_tfrac)
                w_lut = self._active_cat_w_lut()
                all_ids = []
                local_masks = []
                step_rng = np.random.default_rng(self.data_seed + 900001 + s * 1315423911)
                p0, p1 = self.extra_pool.current_probs() if self.extra_pool is not None else (0.0, 0.0)
                for j in range(self.B):
                    is_local = self.lo <= j < self.lo + self.bl
                    u_ex = float(step_rng.random())
                    if u_ex < p0:
                        e_ids, e_cats, e_elig = self.extra_pool.sample_bin(0, self.T, self.bos_id, self.eos_id)
                        ids_j = e_ids.astype(np.int64, copy=False)
                        mask_j = self._elig_to_input_mask(ids_j, e_elig, cats=e_cats, w_lut=w_lut) if is_local else None
                    elif u_ex < p0 + p1:
                        e_ids, e_cats, e_elig = self.extra_pool.sample_bin(1, self.T, self.bos_id, self.eos_id)
                        ids_j = e_ids.astype(np.int64, copy=False)
                        mask_j = self._elig_to_input_mask(ids_j, e_elig, cats=e_cats, w_lut=w_lut) if is_local else None
                    else:
                        if cursor >= len(bins):
                            ep += 1
                            bins = self._build_epoch(ep)
                            cursor = 0
                        ids_j, mask_j = self._assemble_primary(bins[cursor], need_mask=is_local, w_lut=w_lut)
                        cursor += 1
                    all_ids.append(ids_j)
                    if is_local:
                        local_masks.append(mask_j)

                ids_local = np.stack(all_ids[self.lo:self.lo + self.bl], axis=0)
                mask_local = np.stack(local_masks, axis=0)
                uniq = torch.from_numpy(np.unique(np.concatenate(all_ids)))
                t = torch.from_numpy(ids_local)
                w = torch.from_numpy(mask_local)
                cu, mx = self.doc_boundaries_fn(t)
                if use_pin:
                    item = ("OK", t.flatten().pin_memory(), cu.pin_memory(), mx, uniq.pin_memory(), w.flatten().pin_memory())
                else:
                    item = ("OK", t.flatten(), cu, mx, uniq, w.flatten())
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.2)
                        break
                    except Exception:
                        continue
                s += 1
        except Exception as exc:
            try:
                self._q.put(("ERR", exc), timeout=1.0)
            except Exception:
                pass

    def next(self, device):
        item = self._q.get()
        if item[0] == "ERR":
            raise RuntimeError(f"StockInklingGroupBLoader worker failed: {item[1]}") from item[1]
        _, ids, cu, mx, uniq, mask = item
        self._consumed_step += 1
        self.uniq = uniq.to(device, non_blocking=True)
        self.last_loss_mask = mask.to(device, non_blocking=True)
        return ids.to(device, non_blocking=True), cu.to(device, non_blocking=True), mx

    def next_weighted(self, device):
        ids, cu, mx = self.next(device)
        return ids, cu, mx, self.last_loss_mask

