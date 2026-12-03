"""Group B Selection, Packing, Rotated-Prefix Orphan-Copy Damping (`cat=9`), and Pre-Pinned `StageLoader`
with zero-GIL `B-RepoCPE` (`SharedRepoCPE`) + `B-TokenSelfRHO` (`SharedTokenSelfRHO`) integration (`sr-25`).
"""
import collections
import hashlib
import heapq
import queue
import threading
import zlib

import numpy as np
import torch

import model as M


def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    sh_positions = np.flatnonzero(head == tagger.sh_id)
    for p in sh_positions:
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def compute_prompt_hashes_and_shards(toks, offs: np.ndarray, tagger, n_shards: int, seed: int):
    n = len(offs)
    if n == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0, 1
    eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
    prompt_hashes = np.empty(n, dtype=np.uint64)
    sess_hashes = np.empty(n, dtype=np.uint64)
    by_prompt = collections.defaultdict(list)
    for s in range(n):
        slo, shi = int(offs[s, 0]), int(offs[s, 1])
        head = np.asarray(toks[slo:min(shi, slo + 4096)])
        end_u = _find_first_asst_pos(head, tagger)
        if end_u < 0 and shi - slo > 4096:
            head = np.asarray(toks[slo:min(shi, slo + 32768)])
            end_u = _find_first_asst_pos(head, tagger)
        if end_u <= 0:
            if eot_id is not None:
                eots = np.flatnonzero(head == eot_id)
                end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
            else:
                end_u = min(len(head), 512)
        ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
        sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
        sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
        prompt_hashes[s] = np.uint64(ph)
        sess_hashes[s] = np.uint64(sh)
        by_prompt[ph].append(s)

    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return prompt_hashes, sess_hashes, np.zeros(n, dtype=np.int32), len(by_prompt), 1

    rng = np.random.default_rng((seed, 314159))
    shard_of = np.zeros(n, dtype=np.int32)
    for ph in sorted(by_prompt.keys()):
        grp = by_prompt[ph]
        k = len(grp)
        if k > 1:
            grp = list(grp)
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return prompt_hashes, sess_hashes, shard_of, len(by_prompt), eff_shards


def is_sub10_repo(rk: str) -> bool:
    """Owner 20:00 UTC `[B][15m-sub10]` definition: `sha1(repo_key)` hex digest ends in `'0'`."""
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def pick_disjoint_non_sub10_unseen_docs(
    src_offs: np.ndarray, raw_meta, k_holdout: int, seed: int, seq_len: int
) -> list:
    """Picks up to `k_holdout` `resolved=1` distinct-repo `/data/train` sessions strictly outside `sub10`."""
    n = len(src_offs)
    if k_holdout <= 0 or raw_meta is None or n == 0:
        return []
    res_full, repos_full, _ = raw_meta
    m = min(n, len(res_full), len(repos_full))
    if m < max(16, k_holdout * 2):
        return []
    lens = src_offs[:m, 1] - src_offs[:m, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    rc = collections.Counter(repos_full[i] for i in range(m) if repos_full[i])
    cands_singleton = [
        i for i in range(m)
        if repos_full[i]
        and not is_sub10_repo(repos_full[i])
        and rc[repos_full[i]] == 1
        and int(res_full[i]) == 1
        and min_l <= lens[i] <= max_l
    ]
    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(cands_singleton)
    picked = list(cands_singleton[:k_holdout])
    used_repos = {repos_full[i] for i in picked}
    if len(picked) < k_holdout:
        extra = [
            i for i in range(m)
            if repos_full[i]
            and not is_sub10_repo(repos_full[i])
            and repos_full[i] not in used_repos
            and int(res_full[i]) == 1
            and min_l <= lens[i] <= max_l
        ]
        rng.shuffle(extra)
        for i in extra:
            if repos_full[i] not in used_repos:
                picked.append(i)
                used_repos.add(repos_full[i])
                if len(picked) >= k_holdout:
                    break
    return sorted(int(x) for x in picked[:k_holdout])


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` `resolved=1` singleton-repo sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(32, k_holdout * 4):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    res1_ok = lambda idx: (meta is None or int(meta[0][idx]) != 0)
    res1_strict = lambda idx: (meta is not None and int(meta[0][idx]) == 1)

    singletons = []
    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        singletons = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and res1_strict(i) and min_l <= lens[i] <= max_l]
        if len(singletons) < k_holdout:
            extra_r = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and res1_ok(i) and min_l <= lens[i] <= max_l and i not in set(singletons)
            ]
            singletons.extend(extra_r)

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [
            i for i in range(n)
            if pc[int(prompt_hashes[i])] == 1 and res1_ok(i) and min_l <= lens[i] <= max_l and i not in set(singletons)
        ]
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        extra2 = [i for i in range(n) if res1_ok(i) and lens[i] >= min_l and i not in set(singletons)]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    return sorted(int(x) for x in singletons[:k_holdout])


def pick_seen_train_probe_docs(
    offs: np.ndarray, meta, p_inc: np.ndarray, holdout_set: set, k_seen: int, seed: int, seq_len: int
):
    """Picks up to `k_seen` `resolved=1` included (`p_inc >= 0.99`) `/data/train` sessions to measure `train_seen_bpb`."""
    n = len(offs)
    if k_seen <= 0 or n == 0:
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    cands = []
    if meta is not None:
        res_arr = meta[0]
        cands = [
            i for i in range(n)
            if (i not in holdout_set) and p_inc[i] >= 0.95 and int(res_arr[i]) == 1 and min_l <= lens[i] <= max_l
        ]
    if len(cands) < k_seen:
        extra = [
            i for i in range(n)
            if (i not in holdout_set) and p_inc[i] > 0.5 and min_l <= lens[i] <= max_l and i not in set(cands)
        ]
        cands.extend(extra)
    if not cands:
        cands = [i for i in range(n) if i not in holdout_set and p_inc[i] > 0.0]
    if not cands:
        return []
    rng = np.random.default_rng((seed, 161803))
    rng.shuffle(cands)
    return sorted(int(x) for x in cands[:k_seen])


def compute_cpe_repo_ids(offs: np.ndarray, meta) -> np.ndarray:
    """Maps each `/data/train` document to a positive signed `int32` repo ID for `SharedRepoCPE` (`>= 1`)."""
    n = len(offs)
    rids = np.empty(n, dtype=np.int32)
    repos = meta[1] if meta is not None else None
    for i in range(n):
        rk = repos[i] if (repos is not None and i < len(repos)) else ""
        if rk:
            rids[i] = np.int32((zlib.crc32(rk.encode("utf-8")) & 0x3FFFFFFF) + 1)
        else:
            rids[i] = np.int32(0x40000000 + (i & 0x3FFFFFFF))
    return rids


def compute_selection_plan(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    tier_a_frac: float,
    repo_alpha: float,
    res0_rel: float,
    dup_rel: float,
    golden_part_tile: bool = False,
    cd_res0_rel: float = 0.04,
    cd_tier_a_frac: float = 0.85,
):
    N = len(offs)
    if N == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z.copy(), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = (
        np.minimum(lens, T).astype(np.float64)
        if (one_win_per_sess and not golden_part_tile)
        else lens.astype(np.float64)
    )
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * max(1, N - len(holdout_set)))) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_i)) < len(non_empty_i))
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos, insts = [""] * N, [""] * N
        use_repo = use_res = use_inst = False

    if use_repo:
        repo_map = {}
        repo_ids = np.empty(N, dtype=np.int32)
        for i, r in enumerate(repos):
            rk = r if r else "__unknown__"
            rid = repo_map.get(rk)
            if rid is None:
                rid = len(repo_map)
                repo_map[rk] = rid
            repo_ids[i] = rid
        n_repos = len(repo_map)
    else:
        repo_ids = np.zeros(N, dtype=np.int32)
        n_repos = 1

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        unk_rid = repo_map.get("__unknown__")
        if unk_rid is not None:
            repo_w[unk_rid] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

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
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(grp, key=lambda idx: ((1 if (use_res and res_arr[idx] == 1) else 0), -abs(int(lens[idx]) - med_len), -idx))
            is_prim[best] = True

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Preserve exact `res0_rel` and `dup_rel` across single-status (`100% res=0`) repos too (no `/ mean_q` erasure)
    score = repo_w[repo_ids] * q_raw
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())

    def _solve_p_inc(sc_vec: np.ndarray, t_frac: float) -> np.ndarray:
        if (not use_repo) and (not use_res) and (not use_inst):
            return np.where(is_hold, 0.0, 1.0).astype(np.float32)
        sc_sum = float(np.sum((sc_vec > 0.0) * eff_L_train))
        target_t = min(float(t_frac) * tot_eff, 0.999 * sc_sum)
        if target_t >= 0.995 * sc_sum:
            out_p = np.where((~is_hold) & (sc_vec > 0.0), 1.0, 0.0).astype(np.float32)
            return out_p
        lo, hi = 0.0, 400.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.minimum(1.0, mid * sc_vec) * eff_L_train)) < target_t:
                lo = mid
            else:
                hi = mid
        out_p = np.minimum(1.0, 0.5 * (lo + hi) * sc_vec).astype(np.float32)
        out_p[is_hold] = 0.0
        return out_p

    p_inc = _solve_p_inc(score, tier_a_frac)

    # `Res1-Target-Cooldown` probability plan (`p_inc_cd`): concentrates pure-`/data/train` WSD cooldown + `SphereSWA`
    # on `resolved=1` target trajectories while keeping `cd_res0_rel` (`4%`) contrast on `resolved=0`.
    q_cd = np.ones(N, dtype=np.float64)
    if use_res:
        q_cd[res_arr == 0] *= float(cd_res0_rel)
    if use_inst:
        q_cd[~is_prim] *= float(dup_rel)
    q_cd[is_hold] = 0.0
    score_cd = repo_w[repo_ids] * q_cd
    score_cd[is_hold] = 0.0
    p_inc_cd = _solve_p_inc(score_cd, cd_tier_a_frac) if use_res else p_inc.copy()

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "exp_kept_cd_B": round(float(np.sum(p_inc_cd.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
        "golden_part_tile": bool(golden_part_tile),
    }
    return p_inc, p_inc_cd, repo_ids, stats


class GoldenEpochResampler:
    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
        self.N = len(p_inc)
        self.repo_ids = repo_ids
        self.holdout_set = holdout_set
        self.seed = int(seed)
        self.set_probs(p_inc)

    def set_probs(self, p_inc: np.ndarray):
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in self.holdout_set and p_inc[i] > 0.0:
                by_repo[int(self.repo_ids[i])].append(i)

        rng = np.random.default_rng((self.seed, 424242))
        always_list = []
        rest_idx_parts, rest_cp_parts, rest_cc_parts, rest_u0_parts = [], [], [], []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            u0 = float(rng.random())
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                tail = grp[1:]
            else:
                tail = grp
            if tail:
                r_idxs = np.asarray(tail, dtype=np.int64)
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


def build_arg_block_prefix_sum(cats_mmap: np.ndarray, block_size: int = 256) -> np.ndarray:
    """Builds a compact O(1)-query prefix sum of `<tool_args>` token counts per `block_size`-token block."""
    n_tok = int(len(cats_mmap))
    bs = max(1, int(block_size))
    n_blk = (n_tok + bs - 1) // bs
    psum = np.zeros(n_blk + 1, dtype=np.int32)
    if n_tok <= 0:
        return psum
    chunk_blks = 65536  # 16M tokens per chunk (~16 MB transient RAM)
    chunk_toks = chunk_blks * bs
    b_pos = 0
    for lo in range(0, n_tok, chunk_toks):
        hi = min(n_tok, lo + chunk_toks)
        sl = np.asarray(cats_mmap[lo:hi], dtype=np.uint8)
        is_arg = ((sl == 6) | (sl == 7) | (sl == 9) | (sl == 12) | (sl == 13)).astype(np.uint8)
        rem = len(is_arg) % bs
        if rem != 0:
            is_arg = np.pad(is_arg, (0, bs - rem), mode="constant")
        cnts = is_arg.reshape(-1, bs).sum(axis=1, dtype=np.int32)
        psum[b_pos + 1:b_pos + 1 + len(cnts)] = cnts
        b_pos += len(cnts)
    np.cumsum(psum, out=psum)
    return psum


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    golden_part_tile: bool = False,
    interior_sink_bos: bool = False,
    argdense_k: int = 1,
    arg_blk_psum: np.ndarray = None,
    argdense_mode: str = "qmc_prop",
    argdense_alpha: float = 0.02,
    argdense_gamma: float = 2.0,
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    p_int = 1 if bool(interior_sink_bos) else 0
    T_int = max(2, int(T) - p_int)
    S = max(1, T_int // 2)
    warm = min(max(0, int(ctx_warmup)), max(1, T_int // 4))
    warm_tile = min(max(int(ctx_warmup), max(1, T_int // 8)), max(1, T_int // 4))
    full_bins = []
    short_segs = []
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
        n = shi - slo
        if n <= 0:
            continue
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0, 0)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0, 0))
        elif golden_part_tile:
            full_bins.append([(s_idx, slo, slo + T, 0, 0)])
            cur = T
            if epoch > 0:
                hv_f = (
                    ((int(sess_hashes[s_idx]) & 0x7FFFFFFF) * 4.656612875245797e-10)
                    if sess_hashes is not None
                    else ((s_idx * 0.38196601125) % 1.0)
                )
                u_ep = (hv_f + float(epoch) * 0.6180339887498949) % 1.0
                extra_ov = int(round(u_ep * float(max(0, T_int // 4))))
            else:
                extra_ov = 0
            first_int = True
            while cur < n:
                rem = n - cur
                if rem <= T_int - warm_tile:
                    if rem >= max(1, T_int // 2):
                        full_bins.append([(s_idx, shi - T_int, shi, T_int - rem, p_int)])
                    else:
                        lo_t = max(p_int, cur - warm_tile)
                        seg_t = (n - lo_t) + p_int
                        sf_t = cur - lo_t
                        if seg_t == T:
                            full_bins.append([(s_idx, slo + lo_t, shi, sf_t, p_int)])
                        else:
                            short_segs.append((-seg_t, s_idx, slo + lo_t, shi, sf_t, p_int))
                    break
                sf_w = min(cur, warm_tile + (extra_ov if first_int else 0))
                sf_w = min(sf_w, max(1, T_int // 2))
                first_int = False
                if rem <= T_int - sf_w:
                    full_bins.append([(s_idx, shi - T_int, shi, T_int - rem, p_int)])
                    break
                lo_w = cur - sf_w
                hi_w = lo_w + T_int
                full_bins.append([(s_idx, slo + lo_w, slo + hi_w, sf_w, p_int)])
                cur = hi_w
        elif one_win_per_sess:
            n_win = (n - T_int + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            base_w = (int(epoch) + hv) % n_win
            if n_win <= 1 or arg_blk_psum is None or argdense_mode == "off":
                w = base_w
            elif argdense_mode == "qmc_prop":
                psum_max = len(arg_blk_psum) - 1
                cnts = []
                tot_c = 0
                for w_c in range(n_win):
                    if w_c == 0:
                        c_lo, c_hi, sf_c = slo, slo + T, 0
                    elif w_c == n_win - 1:
                        c_lo, c_hi, sf_c = shi - T_int, shi, warm
                    else:
                        lo_c = min(w_c * S, n - T_int)
                        c_lo, c_hi, sf_c = slo + lo_c, slo + lo_c + T_int, warm
                    sc_lo = min(c_hi, c_lo + sf_c)
                    b0 = min(psum_max, max(0, sc_lo >> 8))
                    b1 = min(psum_max, max(b0, (c_hi + 255) >> 8))
                    c_i = max(0, int(arg_blk_psum[b1] - arg_blk_psum[b0]))
                    cnts.append(c_i)
                    tot_c += c_i
                if tot_c <= 0:
                    w = base_w
                else:
                    g_pow = max(0.25, float(argdense_gamma))
                    pows = [(float(c_i) ** g_pow) if c_i > 0 else 0.0 for c_i in cnts]
                    tot_p = sum(pows)
                    mean_p = tot_p / float(n_win)
                    floor_w = max(0.0, float(argdense_alpha)) * mean_p
                    tot_w = tot_p + float(n_win) * floor_w
                    u0 = float((hv * 2654435761) & 0x7FFFFFFF) / 2147483648.0
                    u_qmc = (u0 + float(epoch) * 0.6180339887498949) % 1.0
                    u_tgt = u_qmc * tot_w
                    acc = 0.0
                    w = n_win - 1
                    for w_c, p_i in enumerate(pows):
                        acc += p_i + floor_w
                        if acc >= u_tgt:
                            w = w_c
                            break
            else:
                k_eff = min(max(1, int(argdense_k)), n_win)
                if k_eff <= 1:
                    w = base_w
                else:
                    best_w = base_w
                    best_sc = -1
                    psum_max = len(arg_blk_psum) - 1
                    for c_i in range(k_eff):
                        w_c = (base_w + (c_i * n_win) // k_eff) % n_win
                        if w_c == 0:
                            c_lo, c_hi = slo, slo + T
                        elif w_c == n_win - 1:
                            c_lo, c_hi = shi - T_int, shi
                        else:
                            lo_c = min(w_c * S, n - T_int)
                            c_lo, c_hi = slo + lo_c, slo + lo_c + T_int
                        b0 = max(0, c_lo >> 8)
                        b1 = min(psum_max, (c_hi + 255) >> 8)
                        sc = int(arg_blk_psum[b1] - arg_blk_psum[b0])
                        if sc > best_sc:
                            best_sc = sc
                            best_w = w_c
                    w = best_w
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T_int, shi, warm, p_int)])
            else:
                lo = min(w * S, n - T_int)
                full_bins.append([(s_idx, slo + lo, slo + lo + T_int, warm, p_int)])
        else:
            lo, prev = 0, 0
            while True:
                prep = 0 if lo == 0 else p_int
                cap = T - prep
                hi = min(n, lo + cap)
                seg_len = (hi - lo) + prep
                sf = max(0, prev - lo)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf, prep)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf, prep))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins, heap = [], []
    for neg_len, s_idx, a_lo, a_hi, sf, prep in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf, prep))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf, prep)])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, b_idx))
    return full_bins + packed_bins


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    if not layer_windows:
        layer_windows = [-1]
    n_layers = float(len(layer_windows))
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * n_layers)

    def _seg_area(L: int) -> float:
        lf = float(L)
        a = 0.0
        for w in layer_windows:
            if w < 0 or L <= w:
                a += 0.5 * lf * lf
            else:
                wf = float(w)
                a += wf * lf - 0.5 * wf * wf
        return a

    pad_2048_area = _seg_area(2048)
    costs = np.empty(len(bins), dtype=np.float64)
    for i, segs in enumerate(bins):
        used = 0
        area = 0.0
        for seg in segs:
            a_lo, a_hi = seg[1], seg[2]
            prep = int(seg[4]) if len(seg) > 4 else 0
            L = (a_hi - a_lo) + prep
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            n_full = rem // 2048
            r_last = rem % 2048
            area += n_full * pad_2048_area + (_seg_area(r_last) if r_last > 0 else 0.0)
        costs[i] = area * inv_norm
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray,
    T: int,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    layer_windows=None,
    golden_part_tile: bool = False,
    interior_sink_bos: bool = False,
    argdense_k: int = 1,
    arg_blk_psum: np.ndarray = None,
    argdense_mode: str = "qmc_prop",
    argdense_alpha: float = 0.02,
    argdense_gamma: float = 2.0,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                golden_part_tile=golden_part_tile, interior_sink_bos=interior_sink_bos,
                argdense_k=argdense_k, arg_blk_psum=arg_blk_psum,
                argdense_mode=argdense_mode, argdense_alpha=argdense_alpha,
                argdense_gamma=argdense_gamma,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        golden_part_tile=golden_part_tile, interior_sink_bos=interior_sink_bos,
                        argdense_k=argdense_k, arg_blk_psum=arg_blk_psum,
                        argdense_mode=argdense_mode, argdense_alpha=argdense_alpha,
                        argdense_gamma=argdense_gamma,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0, 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    parts = []
    for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]):
        if hi_s > lo_s:
            parts.append(lo_s + rng.permutation(hi_s - lo_s).astype(np.int64))
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])

    blk_target = max(2 * B, int(work_match_block) * bl)
    blk_sz = (blk_target // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b:off_b + blk_sz]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun:(c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bundles = np.stack(cols, axis=1)
                bun_work = bin_costs[bundles].sum(axis=1)
                bundles = bundles[np.argsort(bun_work, kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b:off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def assemble_and_tag_bin_groupb(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    cpe_rids: np.ndarray = None,
    orphan_prefix: int = 4096,
    doc_ctrl_ids: np.ndarray = None,
):
    """Assembles a `T`-token packed bin with `AgentBOS-CTRL` + `InteriorSinkBOS` + Rotated-Prefix Orphan-Copy Damping."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    corp_pos = np.full(T, -1, dtype=np.int64)
    n_s = len(segs)
    seg_starts = np.empty(n_s, dtype=np.int32)
    seg_ends = np.empty(n_s, dtype=np.int32)
    seg_rids = np.empty(n_s, dtype=np.int32)
    pos = 0
    for idx_s, seg in enumerate(segs):
        s_idx, a_lo, a_hi, sf = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
        prep = int(seg[4]) if len(seg) > 4 else 0
        L_slice = a_hi - a_lo
        L = L_slice + prep
        ctrl_id = (
            int(doc_ctrl_ids[s_idx])
            if (doc_ctrl_ids is not None and 0 <= s_idx < len(doc_ctrl_ids))
            else int(bos_id)
        )
        seg_starts[idx_s] = pos
        seg_ends[idx_s] = pos + L
        if prep == 1:
            ids[pos] = ctrl_id
            ids[pos + 1:pos + L] = toks[a_lo:a_hi]
            elig_tgt[pos] = False
            if s_idx >= 0:
                seg_rids[idx_s] = int(cpe_rids[s_idx]) if (cpe_rids is not None and s_idx < len(cpe_rids)) else (s_idx + 1)
                if sf < L_slice:
                    elig_tgt[pos + 1 + sf:pos + L] = True
                    c_sl = cats_mmap[a_lo + sf:a_hi].copy()
                    if orphan_prefix > 0 and sf > 0:
                        op_end = min(L_slice - sf, max(0, int(orphan_prefix)))
                        if op_end > 0:
                            sub = c_sl[:op_end]
                            sub[sub == 7] = 9
                    cats[pos + 1 + sf:pos + L] = c_sl
                    corp_pos[pos + 1 + sf:pos + L] = np.arange(a_lo + sf, a_hi, dtype=np.int64)
            else:
                seg_rids[idx_s] = -1
                if sf < L_slice:
                    elig_tgt[pos + 1 + sf:pos + L] = True
                    cats[pos + 1 + sf:pos + L] = 6
        else:
            ids[pos:pos + L_slice] = toks[a_lo:a_hi]
            has_bos_front = (L_slice > 0 and int(ids[pos]) == int(bos_id))
            if s_idx >= 0 and has_bos_front:
                ids[pos] = ctrl_id
            if s_idx >= 0:
                seg_rids[idx_s] = int(cpe_rids[s_idx]) if (cpe_rids is not None and s_idx < len(cpe_rids)) else (s_idx + 1)
                sf_eff = max(1, sf) if has_bos_front else sf
                if sf_eff < L_slice:
                    elig_tgt[pos + sf_eff:pos + L_slice] = True
                    c_sl = cats_mmap[a_lo + sf_eff:a_hi].copy()
                    if orphan_prefix > 0 and sf > 0:
                        op_end = min(L_slice - sf_eff, max(0, int(orphan_prefix)))
                        if op_end > 0:
                            sub = c_sl[:op_end]
                            sub[sub == 7] = 9
                    cats[pos + sf_eff:pos + L_slice] = c_sl
                    corp_pos[pos + sf_eff:pos + L_slice] = np.arange(a_lo + sf_eff, a_hi, dtype=np.int64)
            else:
                seg_rids[idx_s] = -1
                if sf < L_slice:
                    elig_tgt[pos + sf:pos + L_slice] = True
                    cats[pos + sf:pos + L_slice] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt, corp_pos, seg_starts, seg_ends, seg_rids


def build_dense_targets_groupb(
    ids_2d: np.ndarray,
    cats_2d: np.ndarray,
    elig_tgt_2d: np.ndarray,
    corp_pos_2d: np.ndarray,
    eos_id: int,
):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    corp_tgt = np.roll(corp_pos_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    tgt0_2d = np.where(valid, tgt0_2d, 0)
    corp_tgt = np.where(valid, corp_tgt, -1)
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1), corp_tgt.reshape(-1)


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` integrating `SharedRepoCPE` + `SharedTokenSelfRHO`."""

    RING_DEPTH = 4

    def __init__(
        self,
        toks: np.ndarray,
        cats_mmap: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        bos_id: int,
        eos_id: int,
        work_match_block: int,
        epoch_cache: dict,
        pack_fn,
        cpe=None,
        cpe_rids: np.ndarray = None,
        cpe_do_update: bool = True,
        srho=None,
        orphan_prefix: int = 4096,
        doc_ctrl_ids: np.ndarray = None,
        extra_pool=None,
        p_extra_fn=None,
        step_offset: int = 0,
        interior_sink_bos: bool = False,
        ctx_warmup: int = 128,
        start_ep: int = 0,
        start_frac: float = 0.0,
        autostart: bool = True,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.T, self.B = int(T), int(B)
        self.rank = int(rank)
        self.world = int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = rank * self.bl
        self.data_seed = int(data_seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.work_match_block = int(work_match_block)
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn
        self.cpe = cpe
        self.cpe_rids = cpe_rids
        self.cpe_do_update = bool(cpe_do_update)
        self.srho = srho
        self.orphan_prefix = int(orphan_prefix)
        self.doc_ctrl_ids = doc_ctrl_ids
        self.extra_pool = extra_pool
        self.p_extra_fn = p_extra_fn
        self.step_offset = int(step_offset)
        self.interior_sink_bos = bool(interior_sink_bos)
        self.ctx_warmup = int(ctx_warmup)
        self.primary_steps_consumed = 0
        self.extra_steps_consumed = 0
        self._sym_prim_global_seqs = 0
        self._sym_extra_global_seqs = 0

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "cpe": torch.ones(self.N_loc, dtype=torch.float32, pin_memory=self._pin),
                "prev_q8": torch.full((self.N_loc,), 255, dtype=torch.uint8, pin_memory=self._pin),
                "corp_tgt": np.full(self.N_loc, -1, dtype=np.int64),
                "evt": torch.cuda.Event() if self._pin else None,
            })

        self.free_q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            self.free_q.put(s_i)
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        self._in_flight_slot = None
        self._stop_evt = threading.Event()
        self._started = False
        self._thr = None
        if autostart:
            self.start()

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = (bins, shard_bounds, bin_costs)
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)

    def cursor_state(self, steps_consumed: int):
        ep = self._init_ep
        pos = self._init_ep_step
        rem = int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
            n_st = max(1, n_pad // self.B)
            avail = n_st - pos
            if rem < avail:
                pos += rem
                return ep, pos / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_st = max(1, n_pad // self.B)
        return ep, pos / float(n_st)

    def start(self):
        if not self._started:
            self._init_ep = self._cur_ep
            self._init_ep_step = self.ep_step
            self._started = True
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=3.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        prim_seq_pos = self.ep_step * self.bl
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        corp_2d = np.empty((self.bl, T), dtype=np.int64)
        seg_meta = [None] * self.bl
        seq_is_extra = [False] * self.bl
        rng_extra = np.random.default_rng((self.data_seed, 88211, self.rank))
        loc_step = 0
        phi_gold = 0.6180339887498949
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                self._load_epoch(ep)
                g_step = self.step_offset + loc_step
                p_ex = float(self.p_extra_fn(g_step)) if (self.extra_pool is not None and self.p_extra_fn is not None) else 0.0

                # Rank-symmetric global sequence count for stage-boundary cursor synchronization across all 8 GPUs
                sym_prim_g = 0
                if p_ex > 0.0:
                    g_base = g_step * self.B + 1
                    for sl_i in range(self.B):
                        if (((float(g_base + sl_i) * phi_gold) % 1.0) >= p_ex):
                            sym_prim_g += 1
                else:
                    sym_prim_g = self.B

                # Per-sequence intra-batch & cross-GPU `extra/` mixing (eliminates 8-GPU whole-step domain oscillation)
                for j in range(self.bl):
                    slot_global = g_step * self.B + self.lo + j
                    want_ex = (p_ex > 0.0) and ((((float(slot_global + 1) * phi_gold) % 1.0) < p_ex))
                    ex_tup = None
                    if want_ex and self.extra_pool is not None:
                        ex_tup = self.extra_pool.sample_bin(
                            T, rng_extra,
                            orphan_prefix=self.orphan_prefix,
                            interior_sink_bos=self.interior_sink_bos,
                            ctx_warmup=self.ctx_warmup,
                        )
                    if ex_tup is not None:
                        ids_1d, cats_1d, elig_1d, corp_1d, ss, se, sr = ex_tup
                        seq_is_extra[j] = True
                    else:
                        if prim_seq_pos >= self.n_ep_steps * self.bl:
                            ep += 1
                            prim_seq_pos = 0
                            self._load_epoch(ep)
                        step_in_ep = prim_seq_pos // self.bl
                        j_in_step = prim_seq_pos % self.bl
                        prim_seq_pos += 1
                        b_idx = int(self._perm[step_in_ep * self.B + self.lo + j_in_step])
                        ids_1d, cats_1d, elig_1d, corp_1d, ss, se, sr = assemble_and_tag_bin_groupb(
                            self.toks, self.cats_mmap, self.bins[b_idx], T,
                            self.bos_id, self.eos_id, self.cpe_rids, self.orphan_prefix,
                            doc_ctrl_ids=self.doc_ctrl_ids,
                        )
                        seq_is_extra[j] = False
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                    corp_2d[j] = corp_1d
                    seg_meta[j] = (ss, se, sr)

                tgt_flat, cat_tgt_flat, valid_flat, corp_tgt_flat = build_dense_targets_groupb(
                    ids_2d, cats_2d, elig_2d, corp_2d, self.eos_id
                )
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                sl = self._slots[slot_idx]
                cpe_np = sl["cpe"].numpy()
                if self.cpe is not None:
                    for j in range(self.bl):
                        r0, r1 = j * T, (j + 1) * T
                        cat_row = cat_tgt_flat[r0:r1]
                        cat_cpe = np.where(cat_row == 9, np.uint8(7), cat_row)
                        ss, se, sr = seg_meta[j]
                        self.cpe.query_and_update_window(
                            ids_2d[j].astype(np.uint16, copy=False),
                            cat_cpe,
                            valid_flat[r0:r1].astype(np.uint8),
                            ss, se, sr,
                            do_update=(self.cpe_do_update and (not seq_is_extra[j])),
                            out_mult_f32=cpe_np[r0:r1],
                        )
                else:
                    cpe_np.fill(1.0)

                pq_np = sl["prev_q8"].numpy()
                if self.srho is not None:
                    pq_np.fill(255)
                    for j in range(self.bl):
                        if not seq_is_extra[j]:
                            r0, r1 = j * T, (j + 1) * T
                            self.srho.gather_prev_q8(corp_tgt_flat[r0:r1], pq_np[r0:r1])
                else:
                    pq_np.fill(255)

                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat
                sl["corp_tgt"][:] = corp_tgt_flat

                item = (slot_idx, cu_len, mx, int(sym_prim_g))
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                loc_step += 1
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
        if self._in_flight_slot is not None:
            prev_idx = self._in_flight_slot
            self._in_flight_slot = None
            prev_sl = self._slots[prev_idx]
            if device.type == "cuda" and prev_sl["evt"] is not None:
                prev_sl["evt"].synchronize()
            self.free_q.put(prev_idx)

        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        slot_idx, cu_len, mx, sym_prim_g = item
        self._sym_prim_global_seqs += int(sym_prim_g)
        self._sym_extra_global_seqs += max(0, int(self.B) - int(sym_prim_g))
        self.primary_steps_consumed = self._sym_prim_global_seqs // max(1, int(self.B))
        self.extra_steps_consumed = self._sym_extra_global_seqs // max(1, int(self.B))
        sl = self._slots[slot_idx]
        corp_tgt_np = sl["corp_tgt"].copy()
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["pos"].to(device, non_blocking=True),
                sl["dk"].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
                sl["cpe"].to(device, non_blocking=True),
                sl["prev_q8"].to(device, non_blocking=True),
                corp_tgt_np,
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return out
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["pos"].clone(),
            sl["dk"].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
            sl["cpe"].clone(),
            sl["prev_q8"].clone(),
            corp_tgt_np,
        )
        self.free_q.put(slot_idx)
        return out

