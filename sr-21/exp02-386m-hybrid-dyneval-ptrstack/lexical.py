"""Compile-away SurfaceEmbedding (sr-51/surface-embedding@67f5c8cf, adapted for V=49,152 CodeSuperIso4).

Factorizes input embedding rows during training into four channel slices:
  - [0 : D//2]:        private per-token embedding
  - [D//2 : 3*D//4]:   shared stripped/lowercased canonical surface lemma
  - [3*D//4 : 7*D//8]: shared 3-char digit-masked identifier prefix
  - [7*D//8 : D]:      shared 3-char digit-masked identifier suffix

Before saving `model.pt`, `fold_surface_weight(weight, rows)` materializes the composed `[V, D]`
embedding matrix in-place so inference runs a single standard `F.embedding` lookup at zero overhead.
"""
import re
import numpy as np
import torch
import torch.nn.functional as F

_IDENT_RE = re.compile(rb"^[a-z0-9_]+$")
_DIGIT_RE = re.compile(rb"[0-9]")


def build_surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Builds `[V, 3]` int64 index map `(lemma_row, prefix3_row, suffix3_row)` for `SurfaceEmbedding`."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    spec = set(int(x) for x in specials if x is not None and 0 <= int(x) < V)
    for i in range(V):
        raw = pieces[i]
        if not raw or i in spec:
            continue
        ci = int(canonical[i]) if (canonical is not None and 0 <= int(canonical[i]) < V) else i
        c = pieces[ci] if pieces[ci] else raw
        norm = c.strip(b" \t\r\n").lower()
        if norm and _IDENT_RE.match(norm):
            num_masked = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, num_masked[:3]), (2, num_masked[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed_surface(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Factorized embedding lookup supporting arbitrary `ids` shape (`[N]` or `[N, K]`)."""
    if rows is None:
        return F.embedding(ids, weight)
    d = weight.shape[1]
    c1 = d // 2
    c2 = (3 * d) // 4
    c3 = (7 * d) // 8
    r = rows[ids]
    r0, r1, r2 = r.unbind(dim=-1)
    return torch.cat(
        (
            F.embedding(ids, weight[:, :c1]),
            F.embedding(r0, weight[:, c1:c2]),
            F.embedding(r1, weight[:, c2:c3]),
            F.embedding(r2, weight[:, c3:]),
        ),
        dim=-1,
    )


@torch.no_grad()
def fold_surface_weight(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Materializes the full `[V, D]` composed embedding table so `rows` can be dropped at save time."""
    if rows is None:
        return weight
    V = weight.shape[0]
    idx = torch.arange(V, dtype=torch.long, device=weight.device)
    folded = embed_surface(idx, weight, rows.to(weight.device))
    weight.copy_(folded)
    return weight
