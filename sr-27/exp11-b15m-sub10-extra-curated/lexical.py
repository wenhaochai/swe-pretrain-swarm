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
