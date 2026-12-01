"""Disjoint input embedding channels for token, normalized lemma, prefix, suffix.

Builds-on: `sr-51/surface-embedding@67f5c8cf` (Literature #c6042bf, #c5430a0).
Feature row IDs are grouped only within a channel, so the entire representation
folds into an ordinary `nn.Embedding` table after training with zero inference overhead.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(specials)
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


def embed(ids, weight, rows):
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r = rows.index_select(0, ids)
    maps = (ids, r[:, 0], r[:, 1], r[:, 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)
