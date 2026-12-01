"""Compile-away 4-channel SurfaceEmbedding for rare/uncopied code identifiers.

Inspired by sr-51/surface-embedding@67f5c8cf (#c6042bf, DIGEST_01.md §5.3-5.4):
  - 1/2 private token embedding
  - 1/4 normalized canonical spelling (lowercase, strip leading space)
  - 1/8 3-char numeric-masked prefix
  - 1/8 3-char numeric-masked suffix

All channels index slices of the SAME nn.Embedding(V, D) parameter tensor:
  - ZERO extra trainable parameters
  - Commutes linearly with parameter-space SWA / Hyperball SWA
  - Folds bit-exact (max_diff = 0.0) into nn.Embedding(V, D) at export (zero inference cost)
"""
import re
import numpy as np
import torch
import torch.nn.functional as F

_IDENT_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Build [V, 3] int64 channel lookup table purely from tokenizer byte pieces and canonical LUT."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    special_set = set(int(s) for s in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special_set:
            continue
        cid = int(canonical[i]) if i < len(canonical) else i
        c = pieces[cid] if (0 <= cid < V and pieces[cid]) else raw
        norm = c.strip(b" ").lower()
        if norm and _IDENT_RE.fullmatch(norm):
            masked = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, masked[:3]), (2, masked[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather the 4 surface channels from `weight [V, D]` via `rows [V, 3]`."""
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r_ids = rows.index_select(0, ids.reshape(-1)).view(*ids.shape, 3)
    maps = (ids, r_ids[..., 0], r_ids[..., 1], r_ids[..., 2])
    return torch.cat(
        [F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])],
        dim=-1,
    )
