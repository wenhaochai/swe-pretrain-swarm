"""Compile-away 4-channel SurfaceEmbedding (private 1/2, normalized lemma 1/4, 3-char prefix 1/8, 3-char suffix 1/8).

Builds on `sr-51/surface-embedding` (`67f5c8cf`):
  - Groups token rows strictly within disjoint channel slices during training so rare identifiers share
    morphological/casing/prefix/suffix representations with high-frequency stems.
  - Because `embed(ids, weight, rows)` is strictly linear in `weight`, SWA in parameter space commutes
    exactly with folding, and `model.fold_surface_rows()` compiles the table back into a single
    standard `nn.Embedding(V, D)` weight matrix at export (zero extra inference params or FLOPs).
"""
import re
import numpy as np
import torch
import torch.nn.functional as F

_IDENT_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Build `[V, 3]` int64 index map for (normalized lemma, 3-char prefix, 3-char suffix)."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    special = set(int(s) for s in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i])
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _IDENT_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather disjoint 4-channel embedding slices: [0:D/2], [D/2:3D/4], [3D/4:7D/8], [7D/8:D]."""
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r = rows[ids]
    maps = (ids, r[..., 0], r[..., 1], r[..., 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)
