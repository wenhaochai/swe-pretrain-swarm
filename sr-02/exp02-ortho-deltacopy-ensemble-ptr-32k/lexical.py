"""Disjoint 4-channel input embedding for private token, normalized lemma, 3-byte prefix, and 3-byte suffix.

Because row sharing occurs strictly within disjoint column slices of `embed.weight`, the trained
representation commutes linearly with FP32 SWA and folds bit-exactly (`max_diff = 0.0`) into a
standard `nn.Embedding(V, D)` table via `fold_surface_rows()` prior to checkpoint save.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(x) for x in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if i < len(canonical) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    # 1/2 private, 1/4 normalized spelling, 1/8 digit-masked prefix, 1/8 digit-masked suffix
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    mapped = rows.index_select(0, ids.reshape(-1)).view(*ids.shape, 3)
    maps = (ids, mapped[..., 0], mapped[..., 1], mapped[..., 2])
    return torch.cat(
        [F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts[:-1], cuts[1:])],
        dim=-1,
    )
