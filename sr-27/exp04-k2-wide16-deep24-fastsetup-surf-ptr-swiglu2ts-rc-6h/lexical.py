"""Compile-away 4-channel SurfaceEmbedding with variant-specific morphological tie-groups.

Variant 0 (Member 0, Wide-16L):
  [1/2 private, 1/4 case-folded identifier lemma, 1/8 3-char num-prefix, 1/8 3-char num-suffix]
Variant 1 (Member 1, Deep-24L):
  [1/2 private, 1/4 camel/snake stem-normalized lemma, 1/8 4-char num-prefix, 1/8 4-char num-suffix]

At checkpoint export (BEFORE SWA norm comparison), `model.fold_surface_rows()` compiles the 4 slices
into `embed.weight` so `model.load()` runs a plain `nn.Embedding(V, D)` lookup at zero extra FLOPs.
"""
import re
import numpy as np
import torch
import torch.nn.functional as F

_IDENT_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")
_NUMS_RE = re.compile(rb"[0-9]+")
_CAMEL1_RE = re.compile(rb"([A-Z]+)([A-Z][a-z])")
_CAMEL2_RE = re.compile(rb"([a-z0-9])([A-Z])")
_MULTI_US_RE = re.compile(rb"_+")


def _camel_snake_stem(c_bytes: bytes) -> bytes:
    s = _CAMEL1_RE.sub(rb"\1_\2", c_bytes.strip(b" "))
    s = _CAMEL2_RE.sub(rb"\1_\2", s).lower()
    s = _MULTI_US_RE.sub(rb"_", s).strip(b"_")
    s_nodig = _NUMS_RE.sub(b"", s).strip(b"_")
    return s_nodig if len(s_nodig) >= 3 else s


def surface_rows(pieces, canonical, specials=(), variant: int = 0) -> torch.Tensor:
    """Build `[V, 3]` int64 index map for (normalized lemma, k-char prefix, k-char suffix)."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    special = set(int(s) for s in specials)
    v_id = int(variant)
    k_affix = 3 if v_id == 0 else 4
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i])
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _IDENT_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            stem = norm if v_id == 0 else (_camel_snake_stem(c) or norm)
            keys = ((0, stem), (1, numerical[:k_affix]), (2, numerical[-k_affix:]))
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
