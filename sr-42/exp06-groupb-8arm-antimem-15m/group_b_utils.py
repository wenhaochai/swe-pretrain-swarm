"""Group B (Data Efficiency) modular utilities for sr-42 on top of sr-37/exp03 static trunk.

Strict zero-dev-access, train-only fit, 0.0s eval overhead, and DDP-safe design:
1. Causal prefix-only 3-gram entropy LUT (`fit_causal_prefix_entropy_lut`, `compute_prefix_entropy_mult`):
   provably zero Bayes-optimal calibration bias (depends ONLY on causal prefix `(x_{t-2}, x_{t-1})`).
2. Multi-horizon Frobenius-sphere tail EMA + BEMA lag-free drift extrapolation (`SphereBEMAAccumulator`).
3. Equal-quality `instance_id` twin rotation across epochs (`extract_equal_quality_twins`, `rotate_twin_keep_mask`).
4. Length-matched `train_res1` vs `val_res1` memorization-gap probe builder (`build_matched_train_probe_docs`).
"""

import collections
import math
import time
import numpy as np
import torch


HASH_A = 1315423911
HASH_B = 2654435761


def fit_causal_prefix_entropy_lut(
    toks: np.ndarray,
    offs: np.ndarray,
    train_doc_ids,
    vocab_size: int,
    seed: int = 0,
    fit_docs: int = 400,
    max_toks_per_doc: int = 25000,
    tri_bits: int = 20,
):
    """Fits causal prefix-only bigram `H_big[V]` and hashed-trigram `(H_tri[M], n_tri[M])` entropy tables
    strictly on `train_doc_ids` (zero holdout / zero dev access). Runs in ~1-2s on CPU.
    """
    t0 = time.perf_counter()
    V = int(vocab_size)
    M = 1 << int(tri_bits)
    mask = M - 1

    train_list = list(train_doc_ids)
    if not train_list:
        H_big = np.full(V, 2.5, dtype=np.float32)
        H_tri = np.full(M, 2.5, dtype=np.float32)
        n_tri = np.zeros(M, dtype=np.float32)
        return H_big, H_tri, n_tri, {"fit_s": 0.0, "n_docs": 0, "n_toks": 0}

    rng = np.random.default_rng((int(seed), 51515))
    n_pick = min(int(fit_docs), len(train_list))
    if n_pick < len(train_list):
        chosen_pos = rng.choice(len(train_list), size=n_pick, replace=False)
        chosen_docs = [int(train_list[int(i)]) for i in chosen_pos]
    else:
        chosen_docs = [int(d) for d in train_list]

    p2_parts, p1_parts, nx_parts = [], [], []
    n_toks = 0
    for d in chosen_docs:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        if hi - lo < 4:
            continue
        hi_c = min(hi, lo + int(max_toks_per_doc))
        seq = np.asarray(toks[lo:hi_c], dtype=np.int64)
        p2_parts.append(seq[:-2])
        p1_parts.append(seq[1:-1])
        nx_parts.append(seq[2:])
        n_toks += len(seq) - 2

    if not p1_parts:
        H_big = np.full(V, 2.5, dtype=np.float32)
        H_tri = np.full(M, 2.5, dtype=np.float32)
        n_tri = np.zeros(M, dtype=np.float32)
        return H_big, H_tri, n_tri, {"fit_s": round(time.perf_counter() - t0, 3), "n_docs": 0, "n_toks": 0}

    p2 = np.concatenate(p2_parts)
    p1 = np.concatenate(p1_parts)
    nx = np.concatenate(nx_parts)
    del p2_parts, p1_parts, nx_parts

    # Clamp token IDs defensively into [0, V-1]
    p2 = np.clip(p2, 0, V - 1)
    p1 = np.clip(p1, 0, V - 1)
    nx = np.clip(nx, 0, V - 1)

    # 1. Exact empirical bigram prefix entropy H(X_t | X_{t-1})
    # Pack (p1 << 20) | nx into uint64 (safe for V <= 1M)
    bg_pair = (p1.astype(np.uint64) << np.uint64(20)) | nx.astype(np.uint64)
    bg_pair.sort()
    chg = np.empty(len(bg_pair), dtype=bool)
    chg[0] = True
    chg[1:] = bg_pair[1:] != bg_pair[:-1]
    idx = np.flatnonzero(chg)
    cnt = np.diff(np.append(idx, len(bg_pair))).astype(np.float64)
    u_p1 = (bg_pair[idx] >> np.uint64(20)).astype(np.int64)
    tot_bg = np.bincount(u_p1, weights=cnt, minlength=V)
    p_bg = cnt / np.maximum(tot_bg[u_p1], 1.0)
    H_big = np.bincount(u_p1, weights=-p_bg * np.log(np.maximum(p_bg, 1e-12)), minlength=V).astype(np.float32)
    seen_bg = tot_bg > 0
    h_global = float(np.mean(H_big[seen_bg])) if np.any(seen_bg) else 2.5
    H_big[~seen_bg] = h_global
    del bg_pair, chg, idx, cnt, u_p1, p_bg

    # 2. Hashed trigram prefix entropy H(X_t | hash(X_{t-2}, X_{t-1}))
    ctx_h = ((p2 * HASH_A) ^ (p1 * HASH_B)) & mask
    del p2, p1
    tri_pair = (ctx_h.astype(np.uint64) << np.uint64(20)) | nx.astype(np.uint64)
    del ctx_h, nx
    tri_pair.sort()
    chg = np.empty(len(tri_pair), dtype=bool)
    chg[0] = True
    chg[1:] = tri_pair[1:] != tri_pair[:-1]
    idx = np.flatnonzero(chg)
    cnt = np.diff(np.append(idx, len(tri_pair))).astype(np.float64)
    u_ctx = (tri_pair[idx] >> np.uint64(20)).astype(np.int64)
    tot_tri = np.bincount(u_ctx, weights=cnt, minlength=M)
    p_tri = cnt / np.maximum(tot_tri[u_ctx], 1.0)
    H_tri = np.bincount(u_ctx, weights=-p_tri * np.log(np.maximum(p_tri, 1e-12)), minlength=M).astype(np.float32)
    n_tri = np.minimum(tot_tri, 1e4).astype(np.float32)
    seen_tri = tot_tri > 0
    H_tri[~seen_tri] = h_global
    del tri_pair, chg, idx, cnt, u_ctx, p_tri

    stats = {
        "fit_s": round(time.perf_counter() - t0, 3),
        "n_docs": int(len(chosen_docs)),
        "n_toks": int(n_toks),
        "tri_buckets": int(M),
        "seen_big_frac": round(float(np.mean(seen_bg)), 4),
        "seen_tri_frac": round(float(np.mean(seen_tri)), 4),
        "h_global": round(h_global, 4),
        "mean_h_tri_seen": round(float(np.mean(H_tri[seen_tri])) if np.any(seen_tri) else h_global, 4),
    }
    return H_big, H_tri, n_tri, stats


@torch.no_grad()
def compute_prefix_entropy_mult(
    ids: torch.Tensor,
    pos_ids: torch.Tensor,
    active_mask: torch.Tensor,
    H_big_gpu: torch.Tensor,
    H_tri_gpu: torch.Tensor,
    n_tri_gpu: torch.Tensor,
    lo: float = 0.55,
    hi: float = 1.45,
    ent_pow: float = 0.75,
    h_scale: float = 4.2,
    prior_k: float = 6.0,
    strength: float = 1.0,
) -> torch.Tensor:
    """Computes strictly causal, mean-normalized per-token loss weight multiplier from `(ids[i-1], ids[i])` ONLY.

    Guarantees:
    - Never touches `tgt[i]` -> zero Bayes-optimal calibration bias!
    - Masks `ids[i-1]` across `<eos>` document boundaries (`pos_ids == 0`) -> zero cross-doc leak!
    - Mean over `active_mask` equals `1.0` -> preserves exact global gradient scale!
    """
    strength = float(strength)
    if strength <= 1e-6:
        return torch.ones(ids.shape[0], dtype=torch.float32, device=ids.device)

    M_mask = int(H_tri_gpu.shape[0]) - 1
    prev1 = ids.to(torch.int64)
    prev2 = torch.roll(prev1, shifts=1, dims=0)
    has_prev = pos_ids > 0
    if has_prev.numel() > 0:
        has_prev = has_prev.clone()
        has_prev[0] = False

    ctx_h = ((prev2 * HASH_A) ^ (prev1 * HASH_B)) & M_mask
    hb = H_big_gpu.index_select(0, prev1).float()
    ht = H_tri_gpu.index_select(0, ctx_h).float()
    nc = torch.where(has_prev, n_tri_gpu.index_select(0, ctx_h).float(), torch.zeros((), dtype=torch.float32, device=ids.device))
    h_eff = (nc * ht + float(prior_k) * hb) / (nc + float(prior_k))

    u = (h_eff / max(1e-3, float(h_scale))).clamp_(0.0, 1.0).pow_(float(ent_pow))
    m_raw = (float(lo) + (float(hi) - float(lo)) * u).clamp_(float(lo), float(hi))
    m_eff = 1.0 + strength * (m_raw - 1.0)

    # Mean-normalize over active tokens (no sync needed; 32K+ tokens per rank has <0.2% variance)
    act_sum = active_mask.sum()
    mean_m = torch.where(
        act_sum > 16.0,
        (m_eff * active_mask).sum() / act_sum.clamp(min=1.0),
        torch.ones((), dtype=torch.float32, device=ids.device),
    )
    m_eff = m_eff / mean_m.clamp(min=0.25, max=4.0)
    return m_eff


def is_sphere_param(name: str, tensor: torch.Tensor) -> bool:
    """True iff `name` is maintained on a Frobenius sphere by `ShardedSplitMuonH` (`NorMuonH` 2D + `lm_head`)."""
    if name == "lm_head.weight":
        return True
    return name.startswith("layers.") and name.endswith(".weight") and tensor.ndim == 2


def compute_sphere_norms(state_dict: dict) -> dict:
    """Computes FP32 Frobenius norms of all sphere-constrained parameters in `state_dict`."""
    norms = {}
    for k, v in state_dict.items():
        if is_sphere_param(k, v):
            norms[k] = float(v.detach().float().norm().item())
    return norms


def project_to_sphere_fp32(cand_sd: dict, ref_norms: dict) -> dict:
    """Projects every sphere-constrained tensor in `cand_sd` back onto its exact Frobenius sphere radius."""
    out = {}
    for k, v in cand_sd.items():
        vf = v.float() if v.dtype != torch.float32 else v
        r_ref = ref_norms.get(k)
        if r_ref is not None and r_ref > 0.0:
            cur = float(vf.norm().item())
            if cur > 1e-12:
                out[k] = vf * (r_ref / cur)
            else:
                out[k] = vf.clone()
        else:
            out[k] = vf.clone()
    return out


class SphereBEMAAccumulator:
    """Multi-horizon CPU FP32 tail accumulator + Frobenius-sphere projection + BEMA lag-free extrapolation.

    Collects `n_snaps` DDP-synchronized snapshots across `[start_frac, 0.990]` with zero extra GPU HBM.
    Maintains 3 horizons (`wide`, `med`, `short`) + an early cooldown `anchor` (`anchor_frac`) for
    Block & Zhang (2025) BEMA drift extrapolation `theta_bar + alpha * (theta_T - theta_anchor)`.
    """

    def __init__(
        self,
        start_frac: float = 0.76,
        med_frac: float = 0.88,
        short_frac: float = 0.94,
        anchor_frac: float = 0.80,
        n_snaps: int = 24,
    ):
        self.start_frac = float(start_frac)
        self.med_frac = float(med_frac)
        self.short_frac = float(short_frac)
        self.anchor_frac = float(anchor_frac)
        self.n_snaps = max(2, int(n_snaps))
        self.milestones = [
            self.start_frac + (0.990 - self.start_frac) * (i / max(1, self.n_snaps - 1))
            for i in range(self.n_snaps)
        ]
        self.next_i = 0
        self.acc_wide = None
        self.n_wide = 0
        self.acc_med = None
        self.n_med = 0
        self.acc_short = None
        self.n_short = 0
        self.anchor_sd = None
        self.anchor_t = None

    def next_milestone(self) -> float:
        return self.milestones[self.next_i] if self.next_i < len(self.milestones) else 2.0

    def should_capture(self, t_frac: float) -> bool:
        return self.next_i < len(self.milestones) and float(t_frac) >= self.milestones[self.next_i]

    def advance(self, t_frac: float):
        while self.next_i < len(self.milestones) and float(t_frac) >= self.milestones[self.next_i]:
            self.next_i += 1

    def add_snapshot_rank0(self, state_dict: dict, t_frac: float):
        """Rank-0 CPU FP32 accumulation (single GPU->CPU copy per snapshot)."""
        sd_cpu = {k: v.detach().float().cpu() for k, v in state_dict.items()}
        tf = float(t_frac)

        if self.acc_wide is None:
            self.acc_wide = {k: v.clone() for k, v in sd_cpu.items()}
        else:
            for k, v in sd_cpu.items():
                self.acc_wide[k].add_(v)
        self.n_wide += 1

        if tf >= self.med_frac - 1e-6:
            if self.acc_med is None:
                self.acc_med = {k: v.clone() for k, v in sd_cpu.items()}
            else:
                for k, v in sd_cpu.items():
                    self.acc_med[k].add_(v)
            self.n_med += 1

        if tf >= self.short_frac - 1e-6:
            if self.acc_short is None:
                self.acc_short = {k: v.clone() for k, v in sd_cpu.items()}
            else:
                for k, v in sd_cpu.items():
                    self.acc_short[k].add_(v)
            self.n_short += 1

        if self.anchor_sd is None and tf >= self.anchor_frac - 1e-6:
            self.anchor_sd = {k: v.clone() for k, v in sd_cpu.items()}
            self.anchor_t = tf

    def finalize_means_rank0(self, final_sd_cpu: dict):
        """Includes final iterate `theta_T` in all horizons and returns mean dicts + sphere reference norms."""
        ref_norms = compute_sphere_norms(final_sd_cpu)
        means = {}
        if self.acc_wide is not None:
            w_tot = self.n_wide + 1
            means["wide"] = {k: (self.acc_wide[k] + final_sd_cpu[k]) / float(w_tot) for k in final_sd_cpu}
        if self.acc_med is not None and self.n_med >= 1:
            m_tot = self.n_med + 1
            means["med"] = {k: (self.acc_med[k] + final_sd_cpu[k]) / float(m_tot) for k in final_sd_cpu}
        if self.acc_short is not None and self.n_short >= 1:
            s_tot = self.n_short + 1
            means["short"] = {k: (self.acc_short[k] + final_sd_cpu[k]) / float(s_tot) for k in final_sd_cpu}
        return means, ref_norms

    def iter_primary_candidates_rank0(self, means: dict, final_sd_cpu: dict, ref_norms: dict):
        """Lazily yields `(name, is_spherical, sd_fp32_cpu)` for Euclidean + multi-horizon spherical candidates."""
        if "wide" in means:
            yield ("euclid_wide", False, means["wide"])
            yield ("sph_wide", True, project_to_sphere_fp32(means["wide"], ref_norms))
        if "med" in means:
            yield ("sph_med", True, project_to_sphere_fp32(means["med"], ref_norms))
        if "short" in means:
            yield ("sph_short", True, project_to_sphere_fp32(means["short"], ref_norms))
        if "wide" in means and "med" in means:
            blend_mw = {k: 0.5 * means["med"][k] + 0.5 * means["wide"][k] for k in final_sd_cpu}
            yield ("sph_blend_mw", True, project_to_sphere_fp32(blend_mw, ref_norms))
        if "med" in means and "short" in means:
            blend_ms = {k: 0.5 * means["med"][k] + 0.5 * means["short"][k] for k in final_sd_cpu}
            yield ("sph_blend_ms", True, project_to_sphere_fp32(blend_ms, ref_norms))
        if "med" in means:
            blend_mf = {k: 0.65 * means["med"][k] + 0.35 * final_sd_cpu[k] for k in final_sd_cpu}
            yield ("sph_blend_mf", True, project_to_sphere_fp32(blend_mf, ref_norms))

    def iter_bema_candidates_rank0(
        self,
        base_sph_sd: dict,
        final_sd_cpu: dict,
        ref_norms: dict,
        anc_alphas=(0.06, 0.12, 0.20),
        lag_alphas=(0.12, 0.25),
    ):
        """Lazily yields BEMA lag-free drift-extrapolated spherical candidates around `base_sph_sd`."""
        if self.anchor_sd is not None:
            for a in anc_alphas:
                af = float(a)
                cand = {k: base_sph_sd[k] + af * (final_sd_cpu[k] - self.anchor_sd[k]) for k in final_sd_cpu}
                yield (f"bema_anc_{af:.2f}", project_to_sphere_fp32(cand, ref_norms))
        for a in lag_alphas:
            af = float(a)
            cand = {k: base_sph_sd[k] + af * (final_sd_cpu[k] - base_sph_sd[k]) for k in final_sd_cpu}
            yield (f"bema_lag_{af:.2f}", project_to_sphere_fp32(cand, ref_norms))


def extract_equal_quality_twins(offs: np.ndarray, meta, prompt_hashes: np.ndarray, holdout_set: set):
    """Finds all equal-quality duplicate `instance_id` groups in `~holdout_set` for cross-epoch twin rotation.

    Specifically captures `(1, 1)` and `(0, 0)` twin pairs (never mixing `resolved=1` with `resolved=0`),
    cutting exact per-trajectory repetition in half while preserving exact repo balance & `resolved=1` share.
    """
    N = len(offs)
    if N == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), [])

    if meta is not None:
        res_arr, _, insts = meta
        non_empty_i = [x for i, x in enumerate(insts) if x and (i not in holdout_set)]
        use_inst = (len(non_empty_i) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_i)) < len(non_empty_i))
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        insts = [""] * N
        use_inst = False

    by_key = collections.defaultdict(list)
    for i in range(N):
        if i in holdout_set:
            continue
        if use_inst:
            key = insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"
        else:
            key = int(prompt_hashes[i])
        by_key[(key, int(res_arr[i]))].append(i)

    pair_a, pair_b, multi_groups = [], [], []
    for grp in by_key.values():
        if len(grp) == 2:
            pair_a.append(grp[0])
            pair_b.append(grp[1])
        elif len(grp) > 2:
            multi_groups.append(tuple(grp))

    return (
        np.asarray(pair_a, dtype=np.int64),
        np.asarray(pair_b, dtype=np.int64),
        multi_groups,
    )


def rotate_twin_keep_mask(keep: np.ndarray, twin_pkg, epoch: int) -> np.ndarray:
    """Cyclically rotates inclusion flags within equal-quality twin groups by `epoch % len(grp)`."""
    if twin_pkg is None:
        return keep
    pair_a, pair_b, multi_groups = twin_pkg
    if len(pair_a) > 0 and (int(epoch) & 1) == 1:
        ka = keep[pair_a].copy()
        keep[pair_a] = keep[pair_b]
        keep[pair_b] = ka
    for grp in multi_groups:
        k = len(grp)
        sh = int(epoch) % k
        if sh != 0:
            vals = [bool(keep[idx]) for idx in grp]
            for j, idx in enumerate(grp):
                keep[idx] = vals[(j - sh) % k]
    return keep


def build_matched_train_probe_docs(
    offs: np.ndarray,
    cats_mmap: np.ndarray,
    train_doc_ids,
    val_probe_docs,
    meta,
    p_inc: np.ndarray,
    T: int,
    max_windows: int = 2,
    seed: int = 0,
):
    """Selects length-matched `resolved=1` primary sessions from `train_doc_ids` for exact memorization-gap probing."""
    if not val_probe_docs or not train_doc_ids:
        return []
    S = max(1, int(T) // 2)
    res_arr = meta[0] if meta is not None else None
    rng = np.random.default_rng((int(seed), 73737))

    # Prefer `resolved=1` primary sessions (`p_inc >= 0.90`); fall back gracefully on tiny synthetic datasets
    cands = []
    for d in train_doc_ids:
        if res_arr is not None and int(res_arr[d]) != 1:
            continue
        if p_inc is not None and len(p_inc) > d and float(p_inc[d]) < 0.90:
            continue
        cands.append(int(d))
    if len(cands) < len(val_probe_docs) * 4:
        cands = [int(d) for d in train_doc_ids]

    # Sample a bounded pool of up to 400 candidates to scan quickly for tool_args tokens
    if len(cands) > 400:
        pick = rng.choice(len(cands), size=400, replace=False)
        cands = [cands[int(i)] for i in pick]

    valid_cands = []
    for d in cands:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        n = hi - lo
        if n < 2:
            continue
        hi_chk = min(hi, lo + int(T) + max(0, int(max_windows) - 1) * S)
        c_slice = cats_mmap[lo:hi_chk]
        if np.any((c_slice == 6) | (c_slice == 7)):
            valid_cands.append((n, d))

    if not valid_cands:
        return [int(d) for d in cands[: len(val_probe_docs)]]

    valid_cands.sort()
    used = set()
    matched = []
    for vd in val_probe_docs:
        v_len = int(offs[vd, 1] - offs[vd, 0])
        best_i = -1
        best_diff = 1 << 60
        for idx, (clen, cd) in enumerate(valid_cands):
            if cd in used:
                continue
            diff = abs(clen - v_len)
            if diff < best_diff:
                best_diff = diff
                best_i = idx
            elif clen > v_len and diff > best_diff:
                break
        if best_i >= 0:
            cd = valid_cands[best_i][1]
            used.add(cd)
            matched.append(int(cd))
    return matched
