"""Compile-away SurfaceEmbedding + Directed +1 Positive-PMI SVD Lexical Init (`sr-51`, 0 extra params, 0 inference overhead).

1. `SurfaceEmbedding` (`build_surface_rows`, `surface_embed`):
   - `cuts = (0, d // 2, 3*d // 4, 7*d // 8, d)`:
     - `[0 : d // 2]` is the private per-token coordinate block (`ids`).
     - `[d // 2 : d]` shares canonical lemma, 3-char prefix, and 3-char suffix across morphological variants,
       then folds permanently into `embed.weight` via `model.fold_surface_rows()` before saving.
2. `Directed +1 Positive-PMI SVD` (`sample_non_holdout_pairs`, `fit_pmi_factors`, `install_pmi_init`):
   - Fits rank-`r` SVD of discounted adjacent `(x_t, x_{t+1})` positive PMI strictly on non-holdout `/data/train` docs.
   - Spreads `r` singular modes via orthogonal QR across `[0 : min(d // 2, 4 * r)]` (100% inside the private token block,
     never touching `[d // 2 : d]` morphological channels!) while preserving Inkling 2 Mini's per-row norms.
"""
import numpy as np
import torch


def _key(raw: bytes, n: int) -> bytes:
    s = raw.lstrip(b" \t\r\n")
    return s[:n].lower() if s else raw[:n]


def build_surface_rows(piece_bytes: list, canon_lut: np.ndarray, specials=()) -> torch.Tensor:
    v = len(piece_bytes)
    special = set(int(i) for i in specials if 0 <= int(i) < v)
    row_of = [{}, {}]
    rows = np.zeros((3, v), dtype=np.int64)
    for i in range(v):
        raw = piece_bytes[i]
        if i in special or not raw:
            rows[:, i] = i
            continue
        c = int(canon_lut[i]) if i < len(canon_lut) else i
        rows[0, i] = c if 0 <= c < v else i
        rows[1, i] = row_of[0].setdefault(_key(raw, 3), i)
        rows[2, i] = row_of[1].setdefault(_key(raw[::-1], 3), i)
    return torch.from_numpy(rows)


def surface_embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, rows[0][ids], rows[1][ids], rows[2][ids])
    return torch.cat([weight[m, a:b] for m, (a, b) in zip(maps, zip(cuts, cuts[1:]))], dim=-1)


def sample_non_holdout_pairs(toks: np.ndarray, offs: np.ndarray, holdout_set: set, n_pairs: int, seed: int):
    """Samples up to `n_pairs` strictly intra-document `(x_t, x_{t+1})` pairs from non-holdout training docs."""
    if len(offs) == 0 or n_pairs <= 0:
        z = torch.zeros(0, dtype=torch.long)
        return z, z
    keep_docs = [
        i for i in range(len(offs))
        if (i not in holdout_set) and (int(offs[i, 1]) - int(offs[i, 0]) >= 2)
    ]
    if not keep_docs:
        z = torch.zeros(0, dtype=torch.long)
        return z, z

    doc_arr = np.asarray(keep_docs, dtype=np.int64)
    starts = offs[doc_arr, 0].astype(np.int64)
    pair_lens = (offs[doc_arr, 1] - offs[doc_arr, 0] - 1).astype(np.int64)
    cum = np.cumsum(pair_lens, dtype=np.int64)
    tot_pairs = int(cum[-1])
    if tot_pairs <= 0:
        z = torch.zeros(0, dtype=torch.long)
        return z, z

    rng = np.random.default_rng((int(seed), 51051))
    m = min(int(n_pairs), tot_pairs)
    if m == tot_pairs:
        g_idx = np.arange(tot_pairs, dtype=np.int64)
    else:
        # Stratified systematic + jittered sampling across the training corpus for low-variance PMI counts
        stride = tot_pairs / float(m)
        g_idx = np.minimum(
            tot_pairs - 1,
            (np.arange(m, dtype=np.float64) * stride + rng.uniform(0.0, stride, size=m)).astype(np.int64),
        )
    d_pos = np.searchsorted(cum, g_idx, side="right")
    prev_cum = np.where(d_pos > 0, cum[np.maximum(0, d_pos - 1)], 0)
    abs_pos = starts[d_pos] + (g_idx - prev_cum)
    left_np = np.asarray(toks[abs_pos], dtype=np.int64)
    right_np = np.asarray(toks[abs_pos + 1], dtype=np.int64)
    return torch.from_numpy(left_np), torch.from_numpy(right_np)


@torch.no_grad()
def fit_pmi_factors(left: torch.Tensor, right: torch.Tensor, vocab_size: int, rank: int, seed: int = 0):
    """Low-rank SVD of discounted `+1` adjacent positive PMI (`sr-51/lexical-rank-spread`)."""
    v = int(vocab_size)
    r = max(1, min(int(rank), v // 2))
    if left.numel() == 0:
        z = torch.zeros((v, r), dtype=torch.float32)
        return z, z
    flat = left * v + right
    uniq, counts = torch.unique(flat, return_counts=True)
    rows = torch.div(uniq, v, rounding_mode="floor")
    cols = uniq % v
    lc = torch.bincount(left, minlength=v).float().clamp_min_(1.0)
    rc = torch.bincount(right, minlength=v).float().clamp_min_(1.0)
    g = counts.float()
    n_tot = float(left.numel())
    vals = (g / (4.0 + g)) * torch.log((g * n_tot) / (lc[rows] * rc[cols])).clamp_min_(0.0)
    a = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (v, v)).coalesce()
    torch.manual_seed(int(seed) + 5151)
    q_rank = min(v, r + 8)
    u, s, vt = torch.svd_lowrank(a, q=q_rank, niter=2)
    rt = s[:r].clamp_min(0.0).sqrt()
    return u[:, :r] * rt, vt[:, :r] * rt


@torch.no_grad()
def install_pmi_init(
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor,
    fitted_uv,
    special_ids=(),
    seed: int = 0,
) -> int:
    """Installs orthogonalized PMI factors into `[:, :min(D // 2, 4 * rank)]` preserving per-row stock norms."""
    f_in, f_out = fitted_uv
    v, r = f_in.shape
    d = embed_weight.shape[1]
    width = min(d // 2, 4 * r)
    if width < r or r <= 0:
        return 0
    dev = embed_weight.device
    active = torch.ones(v, dtype=torch.bool, device=dev)
    for sid in special_ids:
        si = int(sid)
        if 0 <= si < v:
            active[si] = False
    g = torch.Generator(device="cpu").manual_seed(int(seed) + 9191)
    raw = torch.randn((width, r), generator=g, dtype=torch.float32)
    proj = torch.linalg.qr(raw, mode="reduced")[0].T.contiguous().to(device=dev)  # [r, width]
    for w, fac in ((embed_weight, f_in.to(device=dev, dtype=torch.float32)), (head_weight, f_out.to(device=dev, dtype=torch.float32))):
        spread = fac[active] @ proj
        fn = spread.norm(dim=1, keepdim=True)
        has_sig = (fn.squeeze(-1) > 1e-8)
        if not bool(has_sig.any()):
            continue
        act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)[has_sig]
        w_slice = w[act_idx, :width].float()
        orig_norm = w_slice.norm(dim=1, keepdim=True).clamp_min(1e-12)
        unit_spread = spread[has_sig] / fn[has_sig].clamp_min(1e-8)
        w[act_idx, :width] = (unit_spread * orig_norm).to(w.dtype)
    return int(width)
