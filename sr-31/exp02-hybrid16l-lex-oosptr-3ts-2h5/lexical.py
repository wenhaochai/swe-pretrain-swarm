"""Compile-away factorized surface/morpheme input embedding channels (`sr-51/surface-embedding` + `PAT_LINE_HOMO_48`).

Splits input embedding width `D` into 4 disjoint channels:
  - `1/2 D` private per-token identity (`0 .. D//2`),
  - `1/4 D` canonical normalized spelling / JSON-unescaped form (`D//2 .. 3D//4`),
  - `1/8 D` digit-masked 3-byte prefix (`3D//4 .. 7D//8`),
  - `1/8 D` digit-masked 3-byte suffix (`7D//8 .. D`).

Because each channel indexes rows within its own column slice of `embed.weight`, calling
`model.fold_surface_rows()` after training/SWA materializes the exact composite representation into
`model.embed.weight` as a standard `nn.Embedding(V, D)` lookup with zero inference overhead.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F

_IDENT_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(int(x) for x in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if 0 <= int(canonical[i]) < V else i
        c = pieces[c_idx] or raw
        norm = c.strip(b" \t\r\n\"'\\").lower()
        if norm and _IDENT_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c[:3]), (2, c[-3:]))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r = rows.index_select(0, ids.reshape(-1)).view(*ids.shape, 3)
    maps = (ids, r.select(-1, 0), r.select(-1, 1), r.select(-1, 2))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)
