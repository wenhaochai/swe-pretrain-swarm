"""Compile-away 4-channel subword Surface & DualSurface vocabulary (`InSurface` + `PerHead-VE` + `SurfHead`).

Splits vocabulary tables into four disjoint channel slices:
  - `[0 : d/2]`     : token-private representation (`50%`)
  - `[d/2 : 3d/4]`  : lowercase whitespace-trimmed canonical/stem owner (`25%`)
  - `[3d/4 : 7d/8]` : digit-masked 3-byte prefix owner (`12.5%`)
  - `[7d/8 : d]`    : digit-masked 3-byte suffix owner (`12.5%`)

For `[V, KV * hd]` Untied Token Value Embeddings (`ve_embeds`), `embed_per_head` applies the 4-channel split
within every KV head (`hd` channels per KV head) so all KV heads receive `[hd/2 priv | hd/4 stem | hd/8 pre3 | hd/8 suf3]`.
At save time, `fold_weight`, `fold_weight_per_head`, and `fold_surface_rows_` fold all composed slices bit-exactly
(`max_diff = 0.0`) into standard lookup/matmul weights with `0.000 s` inference overhead.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials if s is not None and int(s) >= 0)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i]) if (canonical is not None and i < n_can and 0 <= int(canonical[i]) < V) else i
        c = pieces[ci]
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
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r = rows.to(device=weight.device)
    maps = (ids, *r[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


def embed_per_head(
    ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, kv_heads: int, head_dim: int
) -> torch.Tensor:
    """Per-KV-head 4-channel surface lookup on `[V, KV * hd]` value embedding tables."""
    if head_dim < 8 or (head_dim % 8) != 0:
        return embed(ids, weight, rows)
    V = weight.shape[0]
    w3 = weight.view(V, kv_heads, head_dim)
    c1, c2, c3 = head_dim // 2, (3 * head_dim) // 4, (7 * head_dim) // 8
    r = rows.to(device=weight.device)
    flat_ids = ids.reshape(-1)
    idx = r.index_select(0, flat_ids)
    p0 = w3[:, :, :c1].reshape(V, kv_heads * c1).index_select(0, flat_ids).view(-1, kv_heads, c1)
    p1 = w3[:, :, c1:c2].reshape(V, kv_heads * (c2 - c1)).index_select(0, idx[:, 0]).view(-1, kv_heads, c2 - c1)
    p2 = w3[:, :, c2:c3].reshape(V, kv_heads * (c3 - c2)).index_select(0, idx[:, 1]).view(-1, kv_heads, c3 - c2)
    p3 = w3[:, :, c3:].reshape(V, kv_heads * (head_dim - c3)).index_select(0, idx[:, 2]).view(-1, kv_heads, head_dim - c3)
    return torch.cat((p0, p1, p2, p3), dim=-1).view(*ids.shape, kv_heads * head_dim)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Compose `[V, D]` vocabulary matrix `P(weight)` once per step."""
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
def zero_non_owner_per_head_(
    weight: torch.Tensor, rows: torch.Tensor, kv_heads: int, head_dim: int
) -> torch.Tensor:
    """Zero dead non-owner slice entries per KV head in-place on `weight` (`[V, KV * hd]`)."""
    if head_dim < 8 or (head_dim % 8) != 0:
        return zero_non_owner_(weight, rows)
    V = weight.shape[0]
    w3 = weight.view(V, kv_heads, head_dim)
    c1, c2, c3 = head_dim // 2, (3 * head_dim) // 4, (7 * head_dim) // 8
    r = rows.to(device=weight.device)
    idx = torch.arange(V, device=weight.device)
    w3[idx != r[:, 0], :, c1:c2] = 0.0
    w3[idx != r[:, 1], :, c2:c3] = 0.0
    w3[idx != r[:, 2], :, c3:] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor | None = None) -> torch.Tensor:
    """In-place adjoint `P^T(gW)` on `[V, D]` FP32 gradient buffer before `all_reduce` / `reduce_scatter`."""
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
def fold_weight(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    V = weight.shape[0]
    ids = torch.arange(V, device=weight.device, dtype=torch.long)
    return embed(ids, weight, rows.to(device=weight.device, dtype=torch.long))


@torch.no_grad()
def fold_weight_per_head(weight: torch.Tensor, rows: torch.Tensor, kv_heads: int, head_dim: int) -> torch.Tensor:
    V = weight.shape[0]
    ids = torch.arange(V, device=weight.device, dtype=torch.long)
    return embed_per_head(ids, weight, rows.to(device=weight.device, dtype=torch.long), kv_heads, head_dim)


@torch.no_grad()
def fold_surface_rows_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    weight.copy_(compose_vocab(weight, rows))
    return weight
