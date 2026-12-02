"""Disjoint compile-away input embedding channels (`variant in {0, 1, 2}` for ensemble diversity):
  1/2 private token, 1/4 normalized spelling, 1/8 k_pre-char prefix, 1/8 k_suf-char suffix.
Builds on sr-51/surface-embedding@67f5c8cf (-0.001545 BPB matched seed 0, +1.01s train, 0 inference ops).
Materializes losslessly into standard `embed.weight` via `model.fold_surface_rows()` at export.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F

_VARIANT_AFF = {
    0: (3, 3),
    1: (4, 4),
    2: (2, 5),
}


def surface_rows(pieces, canonical, specials=(), variant: int = 0):
    V = len(pieces)
    k_pre, k_suf = _VARIANT_AFF.get(int(variant) % 3, (3, 3))
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials if s is not None)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canonical[i])]
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:k_pre]), (2, numerical[-k_suf:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids, weight, rows):
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat(
        [F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])],
        dim=-1,
    )
