"""Compile-away factorized lexical input embeddings (token + normalized lemma + 3-char prefix + 3-char suffix).

Adapted from sr-51/surface-embedding@4e86681 (Bojanowski et al. 2017; Kim et al. 2016; Sennrich & Haddow 2016).
Feature row IDs are grouped strictly within disjoint channel slices of `embed.weight` ([V, D]), so the full
table materializes linearly into a standard `nn.Embedding(V, D)` at export with zero inference overhead.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


def build_surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(x) for x in specials if x is not None and int(x) >= 0)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i])
        c = pieces[ci] if 0 <= ci < V and pieces[ci] else raw
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def surface_embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    # 1/2 private spelling, 1/4 normalized lemma, 1/8 prefix, 1/8 suffix
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat(
        [F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])],
        dim=-1,
    )


@torch.no_grad()
def fold_surface_embed(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Materializes factorized surface slices directly into `weight` ([V, D]) in-place for zero-overhead inference."""
    all_ids = torch.arange(weight.shape[0], device=weight.device, dtype=torch.long)
    folded = surface_embed(all_ids, weight, rows.to(device=weight.device, dtype=torch.long))
    weight.copy_(folded)
    return weight
