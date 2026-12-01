"""Compile-away full-rank additive FastText surface embedding (`Sennrich & Haddow 2016`; `Bojanowski et al. 2017`).

  - Couples each token's full-rank `D` private row `W[i]` with lower-triangular (`r_c(i) <= i`) canonical-lemma,
    digit-masked 3-byte prefix, and digit-masked 3-byte suffix anchor rows:
      `E_eff[i] = 0.65 * W[i] + 0.20 * W[r_lem(i)] + 0.075 * W[r_pre3(i)] + 0.075 * W[r_suf3(i)]`.
  - Unlike slice concatenation (which restricts private token capacity to `D/2`), the lower-triangular operator
    `M` has diagonal `>= 0.65` everywhere (`det(M) >= 0.65^V > 0`), preserving full rank `D` for every token while
    sharing morphological/escape/gutter gradients across `D` channels with zero extra parameters.
  - Strictly linear in `embed.weight`, so sharded Cooldown SWA commutes (`fold(E[W]) == E[fold(W)]`), and
    `fold_surface_rows()` materializes a standard `nn.Embedding` before calibration/export (zero eval overhead).
"""
import re
import numpy as np
import torch
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(int(x) for x in specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i]) if i < len(canonical) else i
        c = pieces[ci] if 0 <= ci < V else raw
        norm = c.strip(b" \t\r\n").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    r_idx = rows.index_select(0, ids.reshape(-1)).view(*ids.shape, 3)
    e0 = F.embedding(ids, weight)
    e1 = F.embedding(r_idx[..., 0], weight)
    e2 = F.embedding(r_idx[..., 1], weight)
    e3 = F.embedding(r_idx[..., 2], weight)
    return e0 * 0.65 + e1 * 0.20 + (e2 + e3) * 0.075
