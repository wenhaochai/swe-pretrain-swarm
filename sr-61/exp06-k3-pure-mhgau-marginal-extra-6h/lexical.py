"""Disjoint input embedding channels for token, normalized lemma, prefix, suffix.

Feature row IDs are grouped only within a channel (`1/2 private, 1/4 normalized spelling,
1/8 3-byte prefix, 1/8 3-byte suffix`). The complete representation is materializable
bit-exactly as an ordinary `[V, D]` embedding table via `fold_surface_rows()` after
training/SWA selection, giving zero inference parameter and latency overhead.
"""
import re
import time
import warnings
import numpy as np
import torch
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canonical[i])]
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids, weight, rows):
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Compose `[V, D]` DualSurface vocabulary matrix `P(weight)` once per step (`32,768` rows)."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    return torch.cat(
        (
            weight[:, :s1],
            weight[:, s1:s2].index_select(0, r[:, 0]),
            weight[:, s2:s3].index_select(0, r[:, 1]),
            weight[:, s3:].index_select(0, r[:, 2]),
        ),
        dim=-1,
    )


@torch.no_grad()
def zero_non_owner_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Zero dead non-owner slice entries (`i != rows[i, j]`) in-place so 100% of AdamH sphere norm is active."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    idx = torch.arange(weight.shape[0], device=weight.device)
    weight[idx != r[:, 0], s1:s2] = 0.0
    weight[idx != r[:, 1], s2:s3] = 0.0
    weight[idx != r[:, 2], s3:] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor = None) -> torch.Tensor:
    """In-place exact adjoint `P^T(gW)` on `[V, D]` FP32 gradient buffer right before `reduce_scatter_tensor`."""
    d = gW.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=gW.device)
    if tmp is None or tmp.shape[0] < gW.shape[0] or tmp.shape[1] < (s2 - s1):
        tmp = torch.empty((gW.shape[0], s2 - s1), dtype=gW.dtype, device=gW.device)
    for col, lo, hi in ((0, s1, s2), (1, s2, s3), (2, s3, d)):
        w = hi - lo
        buf = tmp[:, :w]
        buf.zero_()
        buf.index_add_(0, r[:, col], gW[:, lo:hi])
        gW[:, lo:hi].copy_(buf)
    return gW


@torch.no_grad()
def fold_surface_rows_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Fold 4-channel surface slices bit-exactly in-place into `weight` (`[V, D]`, `0.000s` inference overhead)."""
    weight.copy_(compose_vocab(weight, rows))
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
    """Samples adjacent intra-document token pairs `(x, y)` strictly from non-holdout training docs."""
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
            ok = (a != eos_id) & (b != eos_id) & (a < V) & (b < V)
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
        ok = (a != eos_id) & (b != eos_id) & (a < V) & (b < V)
        if not ok.any():
            continue
        vals = a[ok] * V + b[ok]
        take = min(len(vals), limit - used)
        out[used:used + take] = vals[:take]
        used += take
    return out


def compute_pmi_svd_factors(encoded_pairs: np.ndarray, vocab_size: int, rank: int, seed: int = 8301):
    """Directed +1 Positive-PMI randomized SVD (sr-51/qwen60-directed) for embed & lm_head init.

    Writes exclusively into `0 : rank` (<= D//8 <= D//2), keeping zero collision with SurfaceEmbedding's
    shared morphological slices (`D//2 : D`) while preserving exact row norms on both tables.
    """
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
    l = min(V, r + 16)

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
    gen = torch.Generator().manual_seed(int(seed))
    omega = torch.randn(V, l, generator=gen)
    q = torch.linalg.qr(A @ omega).Q
    for _ in range(2):
        q = torch.linalg.qr(A @ torch.linalg.qr(AT @ q).Q).Q
    v, s, ut = torch.linalg.svd(AT @ q, full_matrices=False)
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
    """Row-norm-preserving replacement of `w[:, D//4 : D//4 + r]` on active non-special rows of embed & lm_head.

    Places Directed +1 PPMI SVD strictly inside `[D//4 : D//2]` (sr-05 `#55b991f` verified non-overlapping slice)
    so `[:32]` (`ve_gate` input) and `[D//2 : D]` (`DualSurface` lexical slice) are both 100% preserved.
    """
    if fitted is None:
        return 0, 0
    di, do, al, ar = fitted
    c0 = int(input_weight.shape[1]) // 4
    r = min(int(di.shape[1]), c0)
    if r <= 0:
        return 0, 0
    counts = []
    for w, d, active in ((input_weight, di, al), (output_weight, do, ar)):
        dev = w.device
        c_start = int(w.shape[1]) // 4
        r_use = min(r, c_start)
        d_dev = d[:, :r_use].to(device=dev, dtype=torch.float32)
        act = active.to(device=dev).clone()
        for sid in special_ids:
            sid_i = int(sid)
            if 0 <= sid_i < act.shape[0]:
                act[sid_i] = False
        act &= d_dev.norm(dim=1) > 1e-8
        n_act = int(act.sum().item())
        counts.append(n_act)
        if n_act > 0:
            wpart = w[act, c_start : c_start + r_use]
            target_norm = wpart.float().norm(dim=1, keepdim=True)
            w[act, c_start : c_start + r_use] = (F.normalize(d_dev[act], dim=1) * target_norm).to(w.dtype)
    return counts[0], counts[1]
