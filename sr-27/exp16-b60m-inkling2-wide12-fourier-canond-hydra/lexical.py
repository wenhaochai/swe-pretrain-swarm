"""Disjoint compile-away input embedding channels for private token, normalized lemma, prefix, and suffix.

Feature row IDs are grouped strictly within each disjoint channel slice of `embed.weight`.
At the end of training (`fold_surface_rows()`), the composite representation folds bit-exactly
into the standard `[V, D]` embedding table with zero extra inference operations (`sr-51` #c6042bf).
"""
import re
import numpy as np
import torch
import torch.nn.functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(x) for x in specials)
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


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    mapped = rows.index_select(0, ids)
    maps = (ids, mapped[:, 0], mapped[:, 1], mapped[:, 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Materialize `[V, D]` composite table from disjoint `[0:D/2, D/2:3D/4, 3D/4:7D/8, 7D/8:D]` owner rows."""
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
    """Zero non-owner entries in shared surface channels `[D/2:]` so Frobenius norm tracks active parameters."""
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
    """Exact adjoint `compose_vocab^T(gW)` onto owner rows (non-owner entries strictly `0.0`)."""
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
    """In-place bit-exact fold of composite surface channels into standard `[V, D]` matrix."""
    folded = compose_vocab(weight, rows)
    weight.copy_(folded)
    return weight
