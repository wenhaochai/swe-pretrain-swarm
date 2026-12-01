"""Disjoint input embedding channels for token, normalized lemma, prefix, suffix.

Channel grouping shares gradients across case/space/quote/escape/gutter variants
and morphological relatives during training, then folds bit-for-bit exactly into
a standard contiguous `embed.weight` table before SWA/export (zero inference FLOPs).
Adapted from sr-51/surface-embedding.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(int(s) for s in specials if s is not None and int(s) >= 0)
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
    # 1/2 private, 1/4 normalized spelling, 1/8 prefix-3, 1/8 suffix-3.
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


@torch.no_grad()
def fold_weight(weight, rows):
    ids = torch.arange(weight.shape[0], dtype=torch.long, device=weight.device)
    return embed(ids, weight, rows.to(weight.device)).contiguous()
