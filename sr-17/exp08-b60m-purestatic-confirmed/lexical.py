"""Disjoint morphological & surface-normalized input/output lexical channels (compiled away at export).

Grounded in Bojanowski et al. 2017 (arXiv:1607.04606) and Sennrich & Haddow 2016 (arXiv:1606.02892),
adapted from sr-51/surface-embedding (#c6042bf) and sr-26/exp04 DualSurface (`nanotb/213`, `nanotb/253`).
At export, `fold_surface_rows` / `fold_head_surface_rows` materialize ordinary `[V, D]` embedding and
`lm_head` tables with zero inference cost.
"""
import re
import numpy as np
import torch
import torch.nn.functional as F


def _surface_cuts(d: int, variant: int = 0):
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
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if i < len(canonical) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" \t\r\n").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:affix_k]), (2, numerical[-affix_k:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    cuts = _surface_cuts(weight.shape[1], variant=variant)
    r_sel = rows.index_select(0, ids)
    maps = (ids, r_sel[:, 0], r_sel[:, 1], r_sel[:, 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    cuts = _surface_cuts(weight.shape[1], variant=variant)
    r = rows.to(device=weight.device, dtype=torch.long)
    return torch.cat(
        [
            weight[:, cuts[0]:cuts[1]],
            weight[r[:, 0], cuts[1]:cuts[2]],
            weight[r[:, 1], cuts[2]:cuts[3]],
            weight[r[:, 2], cuts[3]:cuts[4]],
        ],
        dim=-1,
    )


@torch.no_grad()
def zero_non_owner_(weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    """Zeros dead non-owner coordinates so 100% of AdamH's Frobenius sphere stays in active coordinates."""
    cuts = _surface_cuts(weight.shape[1], variant=variant)
    r = rows.to(device=weight.device, dtype=torch.long)
    idx = torch.arange(weight.shape[0], device=weight.device, dtype=torch.long)
    weight[idx != r[:, 0], cuts[1]:cuts[2]] = 0.0
    weight[idx != r[:, 1], cuts[2]:cuts[3]] = 0.0
    weight[idx != r[:, 2], cuts[3]:cuts[4]] = 0.0
    return weight


@torch.no_grad()
def fold_surface_rows_(weight: torch.Tensor, rows: torch.Tensor, variant: int = 0) -> torch.Tensor:
    cuts = _surface_cuts(weight.shape[1], variant=variant)
    r = rows.to(device=weight.device, dtype=torch.long)
    weight[:, cuts[1]:cuts[2]].copy_(weight[r[:, 0], cuts[1]:cuts[2]])
    weight[:, cuts[2]:cuts[3]].copy_(weight[r[:, 1], cuts[2]:cuts[3]])
    weight[:, cuts[3]:cuts[4]].copy_(weight[r[:, 2], cuts[3]:cuts[4]])
    return weight


@torch.no_grad()
def scatter_surface_grad_(
    gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor = None, variant: int = 0
) -> torch.Tensor:
    """Exact adjoint of `fold_surface_rows_` on `gW_fp32 [V, D]` before ZeRO-1 `reduce_scatter_tensor`."""
    cuts = _surface_cuts(gW.shape[1], variant=variant)
    r = rows.to(device=gW.device, dtype=torch.long)
    max_w = max(cuts[2] - cuts[1], cuts[3] - cuts[2], cuts[4] - cuts[3])
    if tmp is None or tmp.shape[0] < gW.shape[0] or tmp.shape[1] < max_w:
        tmp = torch.empty((gW.shape[0], max_w), dtype=gW.dtype, device=gW.device)
    for col, lo, hi in ((0, cuts[1], cuts[2]), (1, cuts[2], cuts[3]), (2, cuts[3], cuts[4])):
        w = hi - lo
        buf = tmp[:, :w]
        buf.zero_()
        buf.index_add_(0, r[:, col], gW[:, lo:hi])
        gW[:, lo:hi].copy_(buf)
    return gW
