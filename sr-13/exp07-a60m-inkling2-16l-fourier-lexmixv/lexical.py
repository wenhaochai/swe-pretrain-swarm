"""Bilateral Disjoint Compile-Away Surface Channels (`InSurface` + `SurfHead`) + Directed `+1` Positive-PMI SVD Init.

1. Bilateral `DualSurface` (`surface_rows`, `embed`, `compose_vocab`, `zero_non_owner_`, `scatter_surface_grad_`, `fold_surface_rows_`):
   - `cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)`:
     * `[0 : d // 2]` is the private per-token coordinate block (`ids`).
     * `[d // 2 : d]` shares normalized lemma (`[d//2 : 3d//4]`), digit-masked 3-char prefix (`[3d//4 : 7d//8]`),
       and digit-masked 3-char suffix (`[7d//8 : d]`) across morphological/escape/numeric variants on BOTH
       `embed.weight` AND `lm_head.weight` (`0` extra params).
     * At the end of training (`model.fold_surface_rows()`), both composite representations fold bit-exactly
       into standard `[V, D]` matrices (`0.000 s` scoring overhead).
2. `Directed +1 Positive-PMI SVD` (`sample_non_holdout_pairs`, `fit_pmi_factors`, `install_pmi_init`):
   - Fits rank-`r` SVD of discounted adjacent `(x_t, x_{t+1})` positive PMI strictly on non-holdout `/data/train` docs.
   - Spreads `r` singular modes via orthogonal QR strictly inside `[0 : min(d // 2, 4 * r)]` (100% inside the private
     token slice, never touching `[d // 2 : d]` surface channels) while preserving per-row stock norms.
"""
import re
import numpy as np
import torch
import torch.nn.functional as F


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Returns `[V, 3]` owner row indices `(lemma_owner, num_prefix3_owner, num_suffix3_owner)`."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(x) for x in specials if 0 <= int(x) < V)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if i < len(canonical) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" \t\r\n").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    for j in range(3):
        out[:, j] = out[out[:, j], j]
    return torch.from_numpy(out)


build_surface_rows = surface_rows


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r = rows if rows.device == ids.device else rows.to(device=ids.device)
    if ids.ndim == 1:
        mapped = r.index_select(0, ids)
        maps = (ids, mapped[:, 0], mapped[:, 1], mapped[:, 2])
    else:
        mapped = r[ids]
        maps = (ids, mapped[..., 0], mapped[..., 1], mapped[..., 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


surface_embed = embed


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Materialize `[V, D]` composite table from disjoint `[0:D/2, D/2:3D/4, 3D/4:7D/8, 7D/8:D]` owner rows."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows if rows.device == weight.device else rows.to(device=weight.device)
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
    """Zero non-owner entries in shared surface channels `[D/2:]` so Frobenius norm tracks active parameters."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows if rows.device == weight.device else rows.to(device=weight.device)
    idx = torch.arange(weight.shape[0], device=weight.device)
    weight[idx != r[:, 0], s1:s2] = 0.0
    weight[idx != r[:, 1], s2:s3] = 0.0
    weight[idx != r[:, 2], s3:] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor = None) -> torch.Tensor:
    """Exact adjoint `compose_vocab^T(gW)` onto owner rows (non-owner entries strictly `0.0`)."""
    d = gW.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows if rows.device == gW.device else rows.to(device=gW.device)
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
    """In-place bit-exact fold of composite surface channels into standard `[V, D]` matrix."""
    folded = compose_vocab(weight, rows)
    weight.copy_(folded)
    return weight


def sample_non_holdout_pairs(toks, offs: np.ndarray, holdout_set: set, n_pairs: int, seed: int):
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
