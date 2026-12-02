"""Compile-away factorized lexical surface embeddings (Bojanowski et al. 2017; Sennrich & Haddow 2016; sr-51 #c6042bf).

Splits the [V, D] input embedding table into four disjoint channel slices during training:
  - [0 : D/2]      private token embedding
  - [D/2 : 3D/4]   normalized spelling (canonical escape/homograph -> strip space -> lowercase)
  - [3D/4 : 7D/8]  3-byte digit-normalized prefix
  - [7D/8 : D]     3-byte digit-normalized suffix

Because each slice is a pure row-gather over the existing [V, D] table, the entire factorized
representation folds linearly into an ordinary contiguous [V, D] `embed.weight` at export time
(and commutes exactly with SWA weight averaging) with ZERO inference overhead or extra parameters.
"""
import re
import numpy as np
import torch
import torch.nn.functional as F

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def build_surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = ({}, {}, {})
    special = set(int(s) for s in specials if s is not None and int(s) >= 0)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i]) if i < len(canonical) else i
        c = pieces[ci] if 0 <= ci < V else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            num = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, num[:3]), (2, num[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def surface_embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    c1 = d // 2
    c2 = (3 * d) // 4
    c3 = (7 * d) // 8
    r = rows[ids]
    return torch.cat(
        (
            F.embedding(ids, weight[:, :c1]),
            F.embedding(r[..., 0], weight[:, c1:c2]),
            F.embedding(r[..., 1], weight[:, c2:c3]),
            F.embedding(r[..., 2], weight[:, c3:]),
        ),
        dim=-1,
    )


@torch.no_grad()
def fold_surface_weight(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Materialize the exact equivalent [V, D] weight table for zero-overhead inference."""
    d = weight.shape[1]
    c1 = d // 2
    c2 = (3 * d) // 4
    c3 = (7 * d) // 8
    r = rows.to(device=weight.device, dtype=torch.long)
    out = weight.clone()
    out[:, c1:c2] = weight.index_select(0, r[:, 0])[:, c1:c2]
    out[:, c2:c3] = weight.index_select(0, r[:, 1])[:, c2:c3]
    out[:, c3:] = weight.index_select(0, r[:, 2])[:, c3:]
    return out


@torch.no_grad()
def zero_surface_non_owners_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Zero dead non-owner slice entries (i != rows[i, j]) so Frobenius-sphere AdamH / AdamW
    allocates 100% of parameter norm to active morphological owner coordinates."""
    V, d = weight.shape
    c1 = d // 2
    c2 = (3 * d) // 4
    c3 = (7 * d) // 8
    r = rows.to(device=weight.device, dtype=torch.long)
    ar = torch.arange(V, device=weight.device, dtype=torch.long)
    weight[r[:, 0] != ar, c1:c2] = 0.0
    weight[r[:, 1] != ar, c2:c3] = 0.0
    weight[r[:, 2] != ar, c3:] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(gW: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Exact in-place adjoint P^T of fold_surface_weight on [V, D] gradient tensor gW.
    Maps dL/dW_eff -> dL/dW: private slice [0:D/2] is untouched; shared slices scatter-add
    into their morphological owner rows and zero dead non-owner coordinates."""
    d = gW.shape[1]
    c1 = d // 2
    c2 = (3 * d) // 4
    c3 = (7 * d) // 8
    r = rows.to(device=gW.device, dtype=torch.long)
    for j, (a, b) in enumerate(((c1, c2), (c2, c3), (c3, d))):
        sl = gW[:, a:b]
        acc = torch.zeros_like(sl)
        acc.index_add_(0, r[:, j], sl)
        sl.copy_(acc)
    return gW
