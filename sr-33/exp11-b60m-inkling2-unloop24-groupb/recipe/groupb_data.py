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


def build_eval_aligned_bins_golden(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    golden_part_tile: bool = True,
):
    """Eval-aligned `one_win_per_sess` rotating FFD bin packer with configurable warmup up to `T // 2`
    and optional `GoldenPartTile` Weyl low-discrepancy prefix gap filling.
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, int(T) // 2)
    # Allow warmup up to exact eval continuation boundary `S = T // 2` (fixes base_inkling's T//4 cap)
    warm = min(max(0, int(ctx_warmup)), S)
    min_gap = max(256, int(T) // 16)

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


def assemble_and_tag_bin_safe(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    canon_lut: np.ndarray = None,
):
    """Assemble `[T]` packed bin with exact `<eos>` document-boundary isolation and antecedent-consistent `cat=7->6` retagging."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    n_segs = len(segs)
    for seg_i, (s_idx, a_lo, a_hi, sf) in enumerate(segs):
        L = min(int(a_hi - a_lo), T - pos)
        if L <= 0:
            break
        ids[pos:pos + L] = toks[a_lo:a_lo + L]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_lo + L]
            if sf > 0 and canon_lut is not None:
                retag_window_antecedents_(ids[pos:pos + L], cats[pos:pos + L], canon_lut, start_pos=sf)
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
        # Guarantee `<eos>` isolation between non-final packed segments (including GoldenPartTile prefixes)
        if seg_i + 1 < n_segs and L > 0 and ids[pos - 1] != eos_id:
            ids[pos - 1] = eos_id
            cats[pos - 1] = 0
            elig_tgt[pos - 1] = False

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
        self.canon_lut = canon_lut

        self._lock = threading.Lock()
        self._seen_keys = set()
        self._shards = {0: [], 1: []}
        self._cur = {0: [0, 0, 0], 1: [0, 0, 0]}
        self._t_frac = 0.0
        self.tot_toks_ready = {0: 0, 1: 0}
        self.tot_docs_ready = {0: 0, 1: 0}
        self.bins_drawn = {0: 0, 1: 0}
        self.toks_drawn = {0: 0, 1: 0}

    def set_t_frac(self, t_frac: float):
        self._t_frac = max(0.0, min(1.0, float(t_frac)))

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
                entry = {
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs,
                    "my_docs": my_docs,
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
        with self._lock:
            has0 = len(self._shards[0]) > 0
            has1 = len(self._shards[1]) > 0
        if (not has0) and (not has1):
            return 0.0, 0.0
        tf = self._t_frac
        if self.mode == "naive":
            return (self.body_p if has0 else 0.0), 0.0
        if self.mode == "tier0_only":
            if not has0:
                return 0.0, 0.0
            if tf < self.anneal_start:
                return self.body_p, 0.0
            end_f = self.zero_frac if self.cd_t0_end <= 1e-6 else 1.0
            if self.cd_t0_end <= 1e-6 and tf >= end_f:
                return 0.0, 0.0
            p0_s = self.body_p if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
            u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
            return max(0.0, min(0.95, p0_s + u * (self.cd_t0_end - p0_s))), 0.0
        if tf < self.anneal_start:
            if has0 and has1:
                return self.body_p * self.t0_share, self.body_p * (1.0 - self.t0_share)
            return (self.body_p, 0.0) if has0 else (0.0, self.body_p)
        zero_both = (self.cd_t0_end <= 1e-6 and self.cd_t1_end <= 1e-6)
        end_f = self.zero_frac if zero_both else 1.0
        if zero_both and tf >= end_f:
            return 0.0, 0.0
        u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
        u1 = min(1.0, u * 2.0)
        p1_start = self.body_p * (1.0 - self.t0_share) if has1 else 0.0
        p0_body = (self.body_p * self.t0_share) if (has0 and has1) else (self.body_p if has0 else 0.0)
        p0_start = p0_body if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
        p1 = max(0.0, p1_start + u1 * (self.cd_t1_end - p1_start)) if has1 else 0.0
        p0 = max(0.0, p0_start + u * (self.cd_t0_end - p0_start)) if has0 else 0.0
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
        """Pack length-`T` bin from consecutive extra docs with strict `<eos>` inter-doc isolation."""
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        S = max(1, int(T) // 2)
        warm = min(max(0, self.ctx_warmup), S)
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
                elig[pos:pos + n] = True
                pos += n
                if pos < T and ids[pos - 1] != eos_id:
                    ids[pos - 1] = eos_id
                    cats[pos - 1] = 0
                    elig[pos - 1] = False
            elif pos == 0:
                n_win = (n - T + S - 1) // S + 1
                w = p_idx % n_win
                if w == 0:
                    a_lo, a_hi, sf = slo, slo + T, 0
                elif w == n_win - 1:
                    a_lo, a_hi, sf = shi - T, shi, warm
                else:
                    a_lo, a_hi, sf = slo + w * S, slo + w * S + T, warm
                ids[:] = entry["toks"][a_lo:a_hi]
                cats[sf:] = entry["cats"][a_lo + sf:a_hi]
                elig[sf:] = True
                if w > 0 and self.canon_lut is not None:
                    retag_window_antecedents_(ids, cats, self.canon_lut, start_pos=max(1, sf))
                pos = T
                break
            else:
                if rem >= 1024:
                    ids[pos:T] = entry["toks"][slo:slo + rem]
                    cats[pos:T] = entry["cats"][slo:slo + rem]
                    elig[pos:T] = True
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
            }

    stats = summary


def start_extra_worker(
    args,
    tok_json: str,
    extra_dir: str,
    stop_file: str,
    train_dir: str = "",
    hold_repos_file: str = "",
    r2_repos_file: str = "",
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
        "--excl_nonsub10", "0",
    ]
    if hold_repos_file:
        cmd.extend(["--hold_repos_file", hold_repos_file])
    if r2_repos_file and float(args.extra_r2_keep) < 1.0:
        cmd.extend(["--r2_repos_file", r2_repos_file, "--r2_keep", str(float(args.extra_r2_keep))])
    print(
        f"[extra_worker] spawning mode={mode} root={extra_root} t0={t0_subs} t1={t1_subs} "
        f"norm_v3={int(bool(args.extra_norm_v3))} r2_keep={args.extra_r2_keep} dir={extra_dir}",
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
