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
