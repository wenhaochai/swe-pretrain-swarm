"""Disjoint compile-away input embedding channels for token, normalized lemma, prefix, and suffix.

Adapted from sr-51/layout-surface@1ab97d7 (matched seed-0 ablation: -0.00155 BPB at +1.0s train, 0 inference cost).
Because each channel indexes a static function of the token ID into disjoint column slices of `embed.weight`,
the entire factorized table folds algebraically into a single `[V, D]` `embed.weight` tensor before inference/save.
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canonical[i])]
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids, weight, rows):
    d = weight.shape[1]
    # 1/2 private, 1/4 normalized spelling/lemma, 1/8 3-char prefix, 1/8 3-char suffix.
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


@torch.no_grad()
def fold_surface_into_embed(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Algebraically folds disjoint surface channels into `weight` in-place (0ms inference cost, 0.0 diff)."""
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    rows_d = rows.to(device=weight.device, dtype=torch.long)
    out = weight.clone()
    for ch, (a, b) in enumerate(zip(cuts[1:], cuts[2:])):
        out[:, a:b] = weight[rows_d[:, ch], a:b]
    weight.copy_(out)
    return weight

