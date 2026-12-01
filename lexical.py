"""Compile-away factorized surface/lexical input embedding (adapted from sr-51/surface-embedding #c6042bf).

Splits the input embedding table `embed.weight [V, D]` into 4 disjoint channel groups:
  - `0 : D//2`       : private token identity
  - `D//2 : 3D//4`   : normalized lowercase stripped spelling / canonical surface
  - `3D//4 : 7D//8`  : digit-normalized 3-byte prefix
  - `7D//8 : D`      : digit-normalized 3-byte suffix

Zero extra parameters, zero extra optimizer state, and `fold_surface_rows()` materializes
the exact effective table into a standard `nn.Embedding(V, D)` at save time (zero scoring overhead).
"""
import re
import time
import warnings
import numpy as np
import torch
from torch.nn import functional as F

_IDENT_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canonical[i])]
        norm = c.strip(b" ").lower()
        if norm and _IDENT_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    c1 = d // 2
    c2 = (3 * d) // 4
    c3 = (7 * d) // 8
    r = rows[ids]
    return torch.cat(
        (
            F.embedding(ids, weight[:, :c1]),
            F.embedding(r[..., 0], weight[:, c1:c2]),
            F.embedding(r[..., 1], weight[:, c2:c3]),
            F.embedding(r[..., 2], weight[:, c3:]),
        ),
        dim=-1,
    )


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
    """Row-norm-preserving replacement of `w[:, :r]` on active non-special rows of embed & lm_head."""
    if fitted is None:
        return 0, 0
    di, do, al, ar = fitted
    r = int(di.shape[1])
    assert r <= input_weight.shape[1] // 2, f"PMI rank {r} must stay inside private SurfaceEmb slice 0..D//2"
    counts = []
    for w, d, active in ((input_weight, di, al), (output_weight, do, ar)):
        dev = w.device
        d_dev = d.to(device=dev, dtype=torch.float32)
        act = active.to(device=dev).clone()
        for sid in special_ids:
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

