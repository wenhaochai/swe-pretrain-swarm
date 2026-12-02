"""Compile-away factorized lexical input embeddings + Directed +1 Positive-PMI SVD Init.

Adapted from sr-51/surface-embedding@4e86681 and sr-51/qwen60-directed@d9946b0e (Bojanowski et al. 2017;
Levy & Goldberg 2014; Halko, Martinsson & Tropp 2011).
  - `SurfaceEmbedding` groups morphological feature row IDs strictly within `D//2 : D` (`1/4` lemma, `1/8` prefix,
    `1/8` suffix) and folds linearly into `nn.Embedding(V, D)` at save time (`0.0e+00` inference diff).
  - `install_pmi_init` writes row-norm-matched Directed `+1` Positive-PMI singular vectors exclusively into the
    private spelling slice `0 : r` (`r <= D//2`), maintaining zero collision with `SurfaceEmbedding`.
"""
import re
import time
import warnings

import numpy as np
import torch
from torch.nn import functional as F


def build_surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(x) for x in specials if x is not None and int(x) >= 0)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i])
        c = pieces[ci] if 0 <= ci < V and pieces[ci] else raw
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def surface_embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    # 1/2 private spelling, 1/4 normalized lemma, 1/8 prefix, 1/8 suffix
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat(
        [F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])],
        dim=-1,
    )


@torch.no_grad()
def fold_surface_embed(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Materializes factorized surface slices directly into `weight` ([V, D]) in-place for zero-overhead inference."""
    all_ids = torch.arange(weight.shape[0], device=weight.device, dtype=torch.long)
    folded = surface_embed(all_ids, weight, rows.to(device=weight.device, dtype=torch.long))
    weight.copy_(folded)
    return weight


def sample_directed_pairs_from_corpus(
    toks: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    vocab_size: int,
    eos_id: int,
    seed: int = 8301,
    limit: int = 2**21,
    window: int = 2048,
) -> np.ndarray:
    """Samples adjacent intra-document token pairs `(x, y)` strictly from non-holdout `/data/train` documents."""
    n_docs = len(offs)
    valid_docs = [i for i in range(n_docs) if i not in holdout_set and int(offs[i, 1] - offs[i, 0]) > 2]
    if not valid_docs or limit <= 0:
        return np.empty(0, dtype=np.int64)
    lens = np.array([int(offs[i, 1] - offs[i, 0]) - 1 for i in valid_docs], dtype=np.int64)
    total = int(lens.sum())
    if total <= 0:
        return np.empty(0, dtype=np.int64)

    V = int(vocab_size)
    rng = np.random.default_rng(int(seed))
    if total <= limit:
        chunks = []
        for i in valid_docs:
            slo, shi = int(offs[i, 0]), int(offs[i, 1])
            seg = np.asarray(toks[slo:shi], dtype=np.int64)
            a, b = seg[:-1], seg[1:]
            ok = (a != eos_id) & (b != eos_id) & (a >= 0) & (b >= 0) & (a < V) & (b < V)
            if ok.any():
                chunks.append(a[ok] * V + b[ok])
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)

    ends = np.cumsum(lens)
    out = np.empty(limit, dtype=np.int64)
    used = 0
    while used < limit:
        j = int(np.searchsorted(ends, rng.integers(total), side="right"))
        d_idx = valid_docs[min(j, len(valid_docs) - 1)]
        slo, shi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        m = shi - slo - 1
        n = min(window, limit - used, m)
        start = int(rng.integers(max(1, m - n + 1))) if m > n else 0
        seg = np.asarray(toks[slo + start:slo + start + n + 1], dtype=np.int64)
        a, b = seg[:-1], seg[1:]
        ok = (a != eos_id) & (b != eos_id) & (a >= 0) & (b >= 0) & (a < V) & (b < V)
        if not ok.any():
            continue
        vals = a[ok] * V + b[ok]
        take = min(len(vals), limit - used)
        out[used:used + take] = vals[:take]
        used += take
    return out


def compute_pmi_svd_factors(
    encoded_pairs: np.ndarray,
    vocab_size: int,
    rank: int,
    seed: int = 8301,
    device=None,
):
    """Directed `+1` Positive-PMI randomized SVD (`sr-51/qwen60-directed`) for `embed` & `lm_head` init."""
    t0 = time.perf_counter()
    if len(encoded_pairs) == 0 or rank <= 0:
        return None, {"elapsed_s": 0.0, "nnz": 0, "rank": 0}
    V = int(vocab_size)
    uniq, g = np.unique(encoded_pairs, return_counts=True)
    x, y = np.divmod(uniq, V)
    left = np.bincount(x, weights=g, minlength=V)
    right = np.bincount(y, weights=g, minlength=V)
    denom = np.maximum(1.0, left[x] * right[y])
    weight = (g / (4.0 + g)) * np.maximum(0.0, np.log((g * float(len(encoded_pairs))) / denom))
    keep = weight > 0
    if not np.any(keep):
        return None, {"elapsed_s": round(time.perf_counter() - t0, 3), "nnz": 0, "rank": 0}
    x, y, weight = x[keep], y[keep], weight[keep]
    r = min(int(rank), V)
    l_oversamp = min(V, r + 16)

    def _csr(a, b, w):
        ptr = np.r_[0, np.bincount(a, minlength=V).cumsum()]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return torch.sparse_csr_tensor(
                torch.as_tensor(ptr),
                torch.as_tensor(b),
                torch.as_tensor(w, dtype=torch.float32),
                size=(V, V),
            )

    A = _csr(x, y, weight)
    ix = np.lexsort((x, y))
    AT = _csr(y[ix], x[ix], weight[ix])
    del ix
    dev = torch.device(device) if device is not None else torch.device("cpu")

    def _qr_q(mat_cpu: torch.Tensor) -> torch.Tensor:
        if dev.type == "cuda":
            return torch.linalg.qr(mat_cpu.to(dev, non_blocking=True)).Q.cpu()
        return torch.linalg.qr(mat_cpu).Q

    gen = torch.Generator().manual_seed(int(seed))
    omega = torch.randn(V, l_oversamp, generator=gen)
    q = _qr_q(A @ omega)
    for _ in range(2):
        q = _qr_q(A @ _qr_q(AT @ q))
    b_mat = AT @ q
    if dev.type == "cuda":
        v_d, s_d, ut_d = torch.linalg.svd(b_mat.to(dev, non_blocking=True), full_matrices=False)
        v, s, ut = v_d.cpu(), s_d.cpu(), ut_d.cpu()
    else:
        v, s, ut = torch.linalg.svd(b_mat, full_matrices=False)
    r_eff = min(r, int(s.shape[0]))
    root = s[:r_eff].clamp_min(0.0).sqrt()
    di = (q @ ut[:r_eff, :].T) * root
    do = v[:, :r_eff] * root
    active_l = torch.as_tensor(np.bincount(x, minlength=V) > 0)
    active_r = torch.as_tensor(np.bincount(y, minlength=V) > 0)
    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "nnz": int(len(x)),
        "rank": int(r_eff),
        "active_l": int(active_l.sum().item()),
        "active_r": int(active_r.sum().item()),
    }
    return (di, do, active_l, active_r), stats


@torch.no_grad()
def install_pmi_init(
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    fitted,
    special_ids=(),
) -> tuple[int, int]:
    """Row-norm-preserving replacement of `w[:, :r]` (`r <= D//2`) on active non-special rows of `embed` & `lm_head`."""
    if fitted is None:
        return 0, 0
    di, do, al, ar = fitted
    r = int(di.shape[1])
    assert r <= input_weight.shape[1] // 2, f"PMI rank {r} must stay inside private SurfaceEmbedding slice 0..D//2"
    counts = []
    for w, d, active in ((input_weight, di, al), (output_weight, do, ar)):
        dev = w.device
        d_dev = d.to(device=dev, dtype=torch.float32)
        act = active.to(device=dev).clone()
        for sid in special_ids:
            if sid is not None:
                sid_i = int(sid)
                if 0 <= sid_i < act.shape[0]:
                    act[sid_i] = False
        act &= d_dev.norm(dim=1) > 1e-8
        n_act = int(act.sum().item())
        counts.append(n_act)
        if n_act > 0:
            wpart = w[act, :r]
            target_norm = wpart.float().norm(dim=1, keepdim=True)
            w[act, :r] = (F.normalize(d_dev[act], dim=1) * target_norm).to(w.dtype)
    return counts[0], counts[1]
