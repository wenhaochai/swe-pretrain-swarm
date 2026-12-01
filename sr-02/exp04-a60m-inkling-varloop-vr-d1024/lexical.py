"""Disjoint input embedding channels for token, normalized lemma, prefix, suffix.

Adapted from sr-51/surface-embedding (`67f5c8c`, matched -0.001545 BPB gain at
zero inference overhead). Feature row IDs are grouped only within a channel, so
the complete representation materializes exactly into an ordinary `nn.Embedding`
weight table via `fold_surface_rows()` at export time.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials if s is not None and int(s) >= 0)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i]) if 0 <= int(canonical[i]) < V else i
        c = pieces[ci]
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
    # 1/2 private, 1/4 normalized spelling, 1/8 3-char prefix, 1/8 3-char suffix.
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


@torch.no_grad()
def fold_weight(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    V = weight.shape[0]
    ids = torch.arange(V, device=weight.device, dtype=torch.long)
    return embed(ids, weight, rows.to(device=weight.device, dtype=torch.long))
