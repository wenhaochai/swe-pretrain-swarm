"""Compile-away disjoint surface-channel input embeddings (`sr-51/surface-embedding@67f5c8cf`).

Splits each token's `D`-dim input embedding into 4 disjoint channels:
  - `[0 : D/2]`       private token row
  - `[D/2 : 3D/4]`    normalized spelling (`strip(' ').lower()`)
  - `[3D/4 : 7D/8]`   3-char normalized prefix (digits collapsed to `#`)
  - `[7D/8 : D]`      3-char normalized suffix (digits collapsed to `#`)

Because grouping is strictly within disjoint channels, `fold_surface_rows()` materializes
the exact bit-for-bit equivalent dense `embed.weight` table after SWA selection, giving
zero extra parameters and zero inference/scoring overhead.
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
    r = rows[ids]
    maps = (ids, r[..., 0], r[..., 1], r[..., 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)
