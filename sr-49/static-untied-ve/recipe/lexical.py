"""Compile-away 4-channel subword DualSurface vocabulary (`InSurface` + `SurfHead` + Composed MTP).

Splits `embed.weight` and `lm_head.weight` into four disjoint channel slices:
  - `[0 : D/2]`     : token-private representation (`50%`)
  - `[D/2 : 3D/4]`  : lowercase whitespace-trimmed canonical/stem owner (`25%`)
  - `[3D/4 : 7D/8]` : digit-masked 3-byte prefix owner (`12.5%`)
  - `[7D/8 : D]`    : digit-masked 3-byte suffix owner (`12.5%`)

Because `compose_vocab(W, rows)` is a linear projection `P(W)` of `W`:
  1. Zeroing dead non-owner slice entries (`i != rows[i, j]`) at initialization via
     `zero_non_owner_(W, rows)` preserves exact `embed <-> lm_head` alignment and keeps
     100% of `AdamH`'s Frobenius sphere norm `||W||_F^2` allocated to active coordinates.
  2. `scatter_surface_grad_(gW, rows, tmp)` applies the exact adjoint `P^T(gW)` in-place
     on `ws.gW_fp32` right before ZeRO-1 `reduce_scatter_tensor` (`0` extra collectives).
  3. It commutes linearly with Frobenius-Sphere SWA and folds bit-exactly (`diff = 0.0`)
     into `embed.weight` and `lm_head.weight` at save time via `fold_surface_rows_`,
     adding zero inference parameters, memory, or FLOPs (`0.000 s` scoring cost).
"""
import re
import numpy as np
import torch

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Build `[V, 3]` int64 lookup rows `(lemma_id, prefix3_id, suffix3_id)` from `pieces`."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if (canonical is not None and i < n_can) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather 4-channel surface embedding `[..., D]` from `weight` (`[V, D]`) and `rows` (`[V, 3]`)."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    flat_ids = ids.reshape(-1)
    priv = weight[:, :s1].index_select(0, flat_ids).view(*ids.shape, s1)
    idx = r.index_select(0, flat_ids)
    lem = weight[:, s1:s2].index_select(0, idx[:, 0]).view(*ids.shape, s2 - s1)
    pre = weight[:, s2:s3].index_select(0, idx[:, 1]).view(*ids.shape, s3 - s2)
    suf = weight[:, s3:].index_select(0, idx[:, 2]).view(*ids.shape, d - s3)
    return torch.cat((priv, lem, pre, suf), dim=-1)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Compose `[V, D]` vocabulary matrix `P(weight)` once per step (`32,768` rows)."""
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
    """Zero dead non-owner slice entries (`i != rows[i, j]`) in-place on `weight` (`[V, D]`)."""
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
    """In-place adjoint `P^T(gW)` on `[V, D]` FP32 gradient buffer before `reduce_scatter_tensor`."""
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
    """Fold 4-channel surface slices in-place into `weight` (`[V, D]`) so standard lookup/matmul is bit-exact."""
    folded = compose_vocab(weight, rows)
    weight.copy_(folded)
    return weight


def compose_ve_vocab(weight: torch.Tensor, rows: torch.Tensor, k_tables: int) -> torch.Tensor:
    """Compose `[V, K * EKV]` multi-table VE vocabulary with quarter-head-aligned 4-channel surface sharing."""
    V, tot = weight.shape
    d = tot // int(k_tables)
    w3 = weight.view(V, int(k_tables), d)
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    return torch.cat(
        (
            w3[:, :, :s1],
            w3[:, :, s1:s2].index_select(0, r[:, 0]),
            w3[:, :, s2:s3].index_select(0, r[:, 1]),
            w3[:, :, s3:].index_select(0, r[:, 2]),
        ),
        dim=-1,
    ).reshape(V, tot)


@torch.no_grad()
def zero_ve_non_owner_(weight: torch.Tensor, rows: torch.Tensor, k_tables: int) -> torch.Tensor:
    """Zero dead non-owner slice entries (`i != rows[i, j]`) in-place across all `K` VE tables (`[V, K * EKV]`)."""
    V, tot = weight.shape
    d = tot // int(k_tables)
    w3 = weight.view(V, int(k_tables), d)
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    idx = torch.arange(V, device=weight.device)
    w3[idx != r[:, 0], :, s1:s2] = 0.0
    w3[idx != r[:, 1], :, s2:s3] = 0.0
    w3[idx != r[:, 2], :, s3:] = 0.0
    return weight


@torch.no_grad()
def scatter_ve_surface_grad_(
    gW: torch.Tensor, rows: torch.Tensor, k_tables: int, tmp: torch.Tensor = None
) -> torch.Tensor:
    """In-place adjoint `P^T(gW)` across all `K` VE tables (`[V, K * EKV]`) in 3 `index_add_` ops total."""
    V, tot = gW.shape
    k = int(k_tables)
    d = tot // k
    g3 = gW.view(V, k, d)
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=gW.device)
    if tmp is None or tmp.shape[0] < V or tmp.shape[1] < k or tmp.shape[2] < (s2 - s1):
        tmp = torch.empty((V, k, s2 - s1), dtype=gW.dtype, device=gW.device)
    for col, lo, hi in ((0, s1, s2), (1, s2, s3), (2, s3, d)):
        w = hi - lo
        buf = tmp[:V, :k, :w]
        buf.zero_()
        buf.index_add_(0, r[:, col], g3[:, :, lo:hi])
        g3[:, :, lo:hi].copy_(buf)
    return gW


@torch.no_grad()
def fold_ve_surface_rows_(weight: torch.Tensor, rows: torch.Tensor, k_tables: int) -> torch.Tensor:
    """Fold 4-channel surface slices in-place across all `K` VE tables (`[V, K * EKV]`)."""
    folded = compose_ve_vocab(weight, rows, k_tables)
    weight.copy_(folded)
    return weight
