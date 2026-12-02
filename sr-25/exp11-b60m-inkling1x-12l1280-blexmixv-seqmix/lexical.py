"""Disjoint morphological & surface-normalized bilateral vocabulary channels (compiled away at export).

Grounded in Bojanowski et al. 2017 (arXiv:1607.04606) and Sennrich & Haddow 2016 (arXiv:1606.02892),
adapted from sr-51/fast-surface (#c6042bf) and extended bilaterally to `lm_head` (`SurfHead`).
At export, `fold_surface_rows` materializes ordinary `[V, D]` `embed` and `lm_head` tables (`0.0 s` eval cost).
"""
import re
import numpy as np
import torch
import torch.nn.functional as F


def _cuts(d: int, variant: int = 0) -> tuple[int, int, int, int, int]:
    if int(variant) == 1:
        c1 = ((3 * d) // 8 // 8) * 8
        c2 = ((6 * d) // 8 // 8) * 8
        c3 = ((7 * d) // 8 // 8) * 8
        return (0, c1, c2, c3, d)
    return (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)


def surface_rows(pieces, canonical, specials=(), variant: int = 0) -> torch.Tensor:
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(int(x) for x in specials)
    affix_k = 3 if int(variant) == 0 else 4
    alnum_re = re.compile(rb"[a-z0-9_]+")
    num_re = re.compile(rb"[0-9]")
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if i < len(canonical) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" \t\r\n").lower()
        if norm and alnum_re.fullmatch(norm):
            numerical = num_re.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:affix_k]), (2, numerical[-affix_k:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    cuts = _cuts(weight.shape[1], variant)
    r_sel = rows.index_select(0, ids)
    maps = (ids, r_sel[:, 0], r_sel[:, 1], r_sel[:, 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    cuts = _cuts(weight.shape[1], variant)
    r = rows.to(device=weight.device)
    parts = [weight[:, cuts[0]:cuts[1]]]
    for col, (lo, hi) in enumerate(zip(cuts[1:-1], cuts[2:])):
        parts.append(weight[:, lo:hi].index_select(0, r[:, col]))
    return torch.cat(parts, dim=-1)


@torch.no_grad()
def zero_non_owner_(weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    cuts = _cuts(weight.shape[1], variant)
    r = rows.to(device=weight.device)
    idx = torch.arange(weight.shape[0], device=weight.device)
    for col, (lo, hi) in enumerate(zip(cuts[1:-1], cuts[2:])):
        weight[idx != r[:, col], lo:hi] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(
    gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor = None, variant: int = 0
) -> torch.Tensor:
    cuts = _cuts(gW.shape[1], variant)
    r = rows.to(device=gW.device)
    max_w = max(hi - lo for lo, hi in zip(cuts[1:-1], cuts[2:]))
    if tmp is None or tmp.shape[0] < gW.shape[0] or tmp.shape[1] < max_w:
        tmp = torch.empty((gW.shape[0], max_w), dtype=gW.dtype, device=gW.device)
    for col, (lo, hi) in enumerate(zip(cuts[1:-1], cuts[2:])):
        w = hi - lo
        buf = tmp[:, :w]
        buf.zero_()
        buf.index_add_(0, r[:, col], gW[:, lo:hi])
        gW[:, lo:hi].copy_(buf)
    return gW


@torch.no_grad()
def fold_surface_rows_(weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    cuts = _cuts(weight.shape[1], variant)
    r = rows.to(device=weight.device)
    for col, (lo, hi) in enumerate(zip(cuts[1:-1], cuts[2:])):
        src = weight[:, lo:hi].index_select(0, r[:, col])
        weight[:, lo:hi].copy_(src)
    return weight
