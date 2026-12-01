"""Compile-away disjoint input embedding channels (token, normalized spelling, 3-char prefix, 3-char suffix).

Adapted from sr-51/surface-embedding@67f5c8cf: zero extra parameters and zero inference overhead
after folding `surface_rows` into `embed.weight` at save time via `fold_surface_rows()`.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(int(s) for s in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if i < len(canonical) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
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
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


@torch.no_grad()
def fold_surface_rows(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Fold compile-away surface channels directly into `embed.weight` for zero-overhead inference."""
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    w = weight.clone()
    r = rows.to(weight.device)
    for j in range(3):
        a, b = cuts[j + 1], cuts[j + 2]
        w[:, a:b] = weight[r[:, j], a:b]
    return w
