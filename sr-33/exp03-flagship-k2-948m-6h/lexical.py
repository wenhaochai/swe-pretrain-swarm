"""Compile-away factorized surface input embeddings (sr-51/layout-surface, DIGEST_01 #11).

Partitions input embedding channels into 4 disjoint subspaces:
  - [0 : D/2]      private token spelling
  - [D/2 : 3D/4]   normalized lemma (case/whitespace/escape-canonicalized)
  - [3D/4 : 7D/8]  3-char normalized prefix
  - [7D/8 : D]     3-char normalized suffix

Strictly linear in the embedding table: materializes cleanly into an ordinary
contiguous `nn.Embedding(V, D)` weight matrix at export with ZERO inference cost.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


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
    r = rows[ids]
    maps = (ids, r[..., 0], r[..., 1], r[..., 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)
