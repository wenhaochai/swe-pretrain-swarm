"""Static `<tool_args>`-only `lse=0` Laplace log-marginal `head_bias` builder (`sr-15/exp10`).

Strictly scans training-eligible native `/data/train` documents (`p_inc > 0`, excluding all held-out docs and
held-out repositories), counting runtime category `{6, 7}` (`<tool_args>` synthetic and contextual) target tokens
with exact document-boundary masking (`not doc_start`, `tid != eos_id`, `prev_tid != eos_id`).

Satisfies the exact analytical identity:
    b_v = log(1 + c_v * (mpt * V / sum_u c_u)) - log((mpt + 1) * V)
    ==> sum_v exp(b_v) = (V + mpt * V) / ((mpt + 1) * V) = 1.0  ==>  logsumexp(b) == 0.0.
"""
import math
import time

import numpy as np


def eligible_train_docs(
    p_inc: np.ndarray, holdout_docs, repos_meta=None, canon_fn=None, prompt_hashes=None
) -> np.ndarray:
    """Boolean mask of native training documents provably disjoint from `holdout_docs`, their prompts, and held-out repos."""
    n_docs = len(p_inc)
    keep = np.asarray(p_inc, dtype=np.float64) > 0.0
    if holdout_docs:
        valid_h = [int(d) for d in holdout_docs if 0 <= int(d) < n_docs]
        for di in valid_h:
            keep[di] = False
        if prompt_hashes is not None and len(prompt_hashes) >= n_docs and valid_h:
            held_ph = {int(prompt_hashes[di]) for di in valid_h}
            ph_disjoint = np.fromiter(
                (int(prompt_hashes[i]) not in held_ph for i in range(n_docs)),
                dtype=bool,
                count=n_docs,
            )
            keep &= ph_disjoint
        if repos_meta is not None and len(repos_meta) >= n_docs and valid_h:
            canon_keys = [
                (canon_fn(r) if canon_fn is not None else str(r or ""))
                for r in repos_meta[:n_docs]
            ]
            has_any_repo = any(bool(k) for k in canon_keys)
            if has_any_repo:
                held_repos = {canon_keys[di] for di in valid_h if canon_keys[di]}
                has_unid_hold = any(not canon_keys[di] for di in valid_h)
                if held_repos or has_unid_hold:
                    disjoint = np.fromiter(
                        (
                            (bool(k) and (k not in held_repos))
                            if has_unid_hold
                            else ((not k) or (k not in held_repos))
                            for k in canon_keys
                        ),
                        dtype=bool,
                        count=n_docs,
                    )
                    keep &= disjoint
    return keep


def fit_args_lse0_marginal(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    keep: np.ndarray,
    vocab_size: int,
    eos_id: int,
    mpt: float = 8.0,
    chunk_tokens: int = 1 << 20,
    repo_balance: bool = False,
    repos_meta=None,
    canon_fn=None,
):
    """Counts `<tool_args>` (`cats in {6, 7}`) target tokens across `keep` docs and returns `(bias_f32, info_dict)`."""
    t0 = time.perf_counter()
    V = int(vocab_size)
    mpt_f = float(mpt)
    n_docs = len(keep)
    if V < 1 or chunk_tokens < 1 or len(toks) != len(cats) or len(offs) != n_docs:
        raise ValueError("invalid marginal input dimensions")

    docs = np.flatnonzero(keep & (offs[:, 1] > offs[:, 0]))
    use_rb = bool(repo_balance) and (repos_meta is not None) and (len(repos_meta) >= n_docs) and (len(docs) > 0)

    if use_rb:
        counts_f = np.zeros(V, dtype=np.float64)
        canon_keys = [
            (canon_fn(r) if canon_fn is not None else str(r or ""))
            for r in repos_meta[:n_docs]
        ]
        eff_keys = [canon_keys[i] if canon_keys[i] else f"__unlabeled_{i}" for i in range(n_docs)]
        repo_tok_mass = {}
        doc_valid_ids = {}
        for di in docs:
            d = int(di)
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            if hi - lo <= 1:
                continue
            tags = cats[lo + 1:hi]
            rel = np.flatnonzero((tags == 6) | (tags == 7))
            if rel.size == 0:
                continue
            pos = rel + (lo + 1)
            ids = toks[pos]
            prev_ids = toks[pos - 1]
            ids = ids[(ids != eos_id) & (prev_ids != eos_id) & (ids < V)]
            if ids.size > 0:
                doc_valid_ids[d] = ids
                rk = eff_keys[d]
                repo_tok_mass[rk] = repo_tok_mass.get(rk, 0) + int(ids.size)
        raw_toks = int(sum(repo_tok_mass.values()))
        for d, ids in doc_valid_ids.items():
            w_d = 1.0 / math.sqrt(float(repo_tok_mass[eff_keys[d]]))
            if ids.size < max(1, V // 32):
                np.add.at(counts_f, ids, w_d)
            else:
                counts_f += np.bincount(ids.astype(np.intp, copy=False), minlength=V) * w_d
        total_mass = float(counts_f.sum())
        if total_mass > 0.0:
            bias64 = np.log1p(counts_f * (mpt_f * V / total_mass)) - math.log((mpt_f + 1.0) * V)
        else:
            bias64 = np.full(V, -math.log(max(1, V)), dtype=np.float64)
        bias = bias64.astype(np.float32)
        lse_val = float(np.logaddexp.reduce(bias.astype(np.float64)))
        return bias, {
            "mode": "args_lse0_sqrt_repo",
            "repo_balance": True,
            "n_repos": len(repo_tok_mass),
            "mpt": mpt_f,
            "used_docs": int(len(docs)),
            "tot_args_toks": raw_toks,
            "tot_weighted_mass": round(total_mass, 4),
            "nonzero_vocab": int(np.count_nonzero(counts_f)),
            "min_bias": round(float(bias.min()), 4),
            "max_bias": round(float(bias.max()), 4),
            "lse": round(lse_val, 10),
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    counts = np.zeros(V, dtype=np.int64)
    if len(docs) > 0:
        cuts = np.flatnonzero(offs[docs[:-1], 1] != offs[docs[1:], 0]) + 1 if len(docs) > 1 else []
        for run in np.split(docs, cuts):
            if len(run) == 0:
                continue
            starts = offs[run, 0]
            end = int(offs[run[-1], 1])
            for lo in range(int(starts[0]), end, chunk_tokens):
                hi = min(end, lo + chunk_tokens)
                tags = cats[lo:hi]
                mask = (tags == 6) | (tags == 7)
                a, b = starts.searchsorted((lo, hi))
                mask[starts[a:b] - lo] = False
                pos = np.flatnonzero(mask) + lo
                if pos.size == 0:
                    continue
                valid_pos = pos[pos > 0]
                if valid_pos.size == 0:
                    continue
                ids = toks[valid_pos]
                prev_ids = toks[valid_pos - 1]
                ids = ids[(ids != eos_id) & (prev_ids != eos_id) & (ids < V)]
                if ids.size:
                    if ids.size < max(1, V // 32):
                        np.add.at(counts, ids, 1)
                    else:
                        counts += np.bincount(ids.astype(np.intp, copy=False), minlength=V)

    total = int(counts.sum())
    if total > 0:
        bias64 = np.log1p(counts.astype(np.float64) * (mpt_f * V / float(total))) - math.log((mpt_f + 1.0) * V)
    else:
        bias64 = np.full(V, -math.log(max(1, V)), dtype=np.float64)
    bias = bias64.astype(np.float32)
    lse_val = float(np.logaddexp.reduce(bias.astype(np.float64)))
    return bias, {
        "mode": "args_lse0",
        "mpt": mpt_f,
        "used_docs": int(len(docs)),
        "tot_args_toks": total,
        "nonzero_vocab": int(np.count_nonzero(counts)),
        "min_bias": round(float(bias.min()), 4),
        "max_bias": round(float(bias.max()), 4),
        "lse": round(lse_val, 10),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
