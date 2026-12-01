"""Compile-Away Factorized Surface Embeddings (adapted from sr-51/surface-embedding@67f5c8cf).

Shares input embedding channels across morphological & surface-escaped relatives of each BPE token:
  - [0 : D/2]      private exact-token spelling channel
  - [D/2 : 3D/4]   canonical stripped/lowercased lemma channel (ties raw, space-prefixed, JSON-escaped forms)
  - [3D/4 : 7D/8]  3-byte digit-normalized prefix channel
  - [7D/8 : D]     3-byte digit-normalized suffix channel

Materializes back into a single contiguous `[V, D]` `embed.weight` via `model.fold_surface_rows()`
after training & SWA selection -> ZERO inference latency and ZERO extra runtime parameters.
"""
import re
import numpy as np
import torch
import torch.nn.functional as F

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Build `[V, 3]` int64 channel-index lookup table deterministically from vocabulary pieces."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    special = set(int(s) for s in specials if s is not None)
    for i, raw in enumerate(pieces):
        if (not raw) or (i in special):
            continue
        c_idx = int(canonical[i]) if i < len(canonical) else i
        c = pieces[c_idx] if (0 <= c_idx < V) else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            num = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, num[:3]), (2, num[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def factorized_embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather the 4 disjoint surface channels from `[V, D]` weight table."""
    d = weight.shape[1]
    d1 = d // 2
    d2 = (3 * d) // 4
    d3 = (7 * d) // 8
    r = rows[ids]
    return torch.cat(
        (
            F.embedding(ids, weight[:, :d1]),
            F.embedding(r[..., 0], weight[:, d1:d2]),
            F.embedding(r[..., 1], weight[:, d2:d3]),
            F.embedding(r[..., 2], weight[:, d3:]),
        ),
        dim=-1,
    )
