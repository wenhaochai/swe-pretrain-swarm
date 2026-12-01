"""Disjoint morphological & surface-normalized input embedding channels (compiled away at export).

Grounded in Bojanowski et al. 2017 (arXiv:1607.04606) and Sennrich & Haddow 2016 (arXiv:1606.02892),
adapted from sr-51/surface-embedding (#c6042bf) with two complementary channel splits (`variant=0` and `variant=1`)
for diverse multi-view ensembling. At export, `fold_surface_rows` materializes an ordinary `[V, D]` embedding table
with zero inference cost.
"""
import re
import numpy as np
import torch
import torch.nn.functional as F


def surface_rows(pieces, canonical, specials=(), variant: int = 0) -> torch.Tensor:
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(int(x) for x in specials)
    affix_k = 3 if int(variant) == 0 else 4
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if i < len(canonical) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" \t\r\n").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:affix_k]), (2, numerical[-affix_k:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    d = weight.shape[1]
    if int(variant) == 1:
        # 3/8 private, 3/8 normalized spelling, 1/8 4-char prefix, 1/8 4-char suffix
        c1 = ((3 * d) // 8 // 8) * 8
        c2 = ((6 * d) // 8 // 8) * 8
        c3 = ((7 * d) // 8 // 8) * 8
        cuts = (0, c1, c2, c3, d)
    else:
        # 1/2 private, 1/4 normalized spelling, 1/8 3-char prefix, 1/8 3-char suffix
        cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r_sel = rows.index_select(0, ids)
    maps = (ids, r_sel[:, 0], r_sel[:, 1], r_sel[:, 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)
