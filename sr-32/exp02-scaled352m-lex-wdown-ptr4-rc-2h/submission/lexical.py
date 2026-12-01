"""Compile-away factored surface & morpheme input embeddings across escape/gutter/case variants.

Builds-on: `sr-51/surface-embedding@4e866813` (`#c6042bf`), extended with dual-pass RFC-8259 unescape +
`cat -n` gutter canonicalization so raw, single-escaped JSON, double-escaped bash, leading-space,
and case variants share normalized lemma/prefix/suffix embedding channels during training and fold
into a single standard contiguous `embed.weight` table before saving (zero inference overhead).
"""
import re
import numpy as np
import torch
import torch.nn.functional as F

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Maps each vocab ID `i` -> `(lemma_row, prefix3_row, suffix3_row)` strictly within `[0, V)`."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    for i in range(V):
        raw = pieces[i]
        if not raw or i in special:
            continue
        ci = int(canonical[i])
        c = pieces[ci] if 0 <= ci < V else raw
        norm = c.strip(b" \t").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Factored lookup: 1/2 private token, 1/4 canonical lemma, 1/8 3-char prefix, 1/8 3-char suffix."""
    d = int(weight.shape[1])
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    flat_ids = ids.reshape(-1)
    r_sel = rows.index_select(0, flat_ids).reshape(*ids.shape, 3)
    maps = (ids, r_sel[..., 0], r_sel[..., 1], r_sel[..., 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts[:-1], cuts[1:])], dim=-1)
