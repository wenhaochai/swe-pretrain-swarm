"""Compile-away Surface Embeddings (sr-51/surface-embedding, -0.00155 BPB at zero inference cost).

Disjoint input embedding channels for private token (1/2), normalized lemma (1/4),
3-char prefix (1/8), and 3-char suffix (1/8). Because feature row IDs are grouped strictly
within disjoint channels, the full representation folds exactly into a standard `[V, D]`
`nn.Embedding` weight table at export (`model.fold_surface_rows()`).
"""
import re
import numpy as np
import torch
import torch.nn.functional as F


def surface_rows(pieces, canonical, specials=()):
    """Builds `[V, 3]` int64 lookup table mapping each token to its (lemma, prefix, suffix) representative row."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    special = set(int(s) for s in specials if s is not None and int(s) >= 0)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i]) if 0 <= int(canonical[i]) < V else i
        c = pieces[ci] if pieces[ci] else raw
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Computes channel-shared surface embedding with exact 1/2 + 1/4 + 1/8 + 1/8 split."""
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r_ids = rows[ids]
    maps = (ids, r_ids[..., 0], r_ids[..., 1], r_ids[..., 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)
