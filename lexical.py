"""Compile-away Surface Embeddings (disjoint slice & full-rank additive modes).

- `slice` mode (`sr-51/surface-embedding@67f5c8cf`): splits channels `[D/2, D/4, D/8, D/8]` across private,
  normalized canonical lemma, 3-byte prefix, and 3-byte suffix.
- `add` mode (full-rank FastText-style additive, `DIGEST_01.md` §5): keeps full rank `D` on `embed.weight`
  while summing full-`D` shared morphological tables (`lemma`, `prefix3`, `suffix3`) scaled by `alpha`:
      E_eff[v] = E_priv[v] + alpha * (E_lemma[r0[v]] + E_pre[r1[v]] + E_suf[r2[v]])
  Linear in all parameters -> exact with Tail-SWA and folds bit-identically (`max_diff = 0.0`) into
  `embed.weight` at export with ZERO extra inference parameters or FLOPs.
"""
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def surface_rows(pieces, canonical, specials=()):
    V = len(pieces)
    out = np.repeat(np.arange(V)[:, None], 3, axis=1)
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


def compact_surface_rows(pieces, canonical, specials=()):
    """Returns compact index maps `(r0, r1, r2)` and group counts `(n0, n1, n2)` plus active mask `[V]`."""
    V = len(pieces)
    dicts = [{}, {}, {}]
    rows = np.zeros((V, 3), dtype=np.int64)
    active = np.zeros(V, dtype=np.float32)
    special = set(specials)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canonical[i])]
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = (norm, numerical[:3], numerical[-3:])
            active[i] = 1.0
        else:
            keys = (c, c, c)
            active[i] = 0.5
        for j, (k, d) in enumerate(zip(keys, dicts)):
            rows[i, j] = d.setdefault(k, len(d))
    counts = [max(1, len(d)) for d in dicts]
    return torch.from_numpy(rows), torch.from_numpy(active), counts


def embed(ids, weight, rows):
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


class FullRankSurfaceEmb(nn.Module):
    """Training-only full-rank additive morphological embedding tables that fold bit-exact into `embed.weight`."""

    def __init__(self, pieces, canonical, hidden: int, specials=(), alpha: float = 0.25):
        super().__init__()
        rows, active, counts = compact_surface_rows(pieces, canonical, specials=specials)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("active", active, persistent=False)
        self.alpha = float(alpha)
        self.counts = list(counts)
        # Zero-init auxiliary tables so step-0 exact distribution matches standard init, then learns shared morphology
        self.lemma_emb = nn.Parameter(torch.zeros((counts[0], hidden), dtype=torch.float32))
        self.pre_emb = nn.Parameter(torch.zeros((counts[1], hidden), dtype=torch.float32))
        self.suf_emb = nn.Parameter(torch.zeros((counts[2], hidden), dtype=torch.float32))

    def forward(self, ids: torch.Tensor, base_emb: torch.Tensor) -> torch.Tensor:
        r = self.rows[ids]
        act = self.active[ids].unsqueeze(-1) * self.alpha
        add = (
            F.embedding(r[..., 0], self.lemma_emb)
            + F.embedding(r[..., 1], self.pre_emb)
            + F.embedding(r[..., 2], self.suf_emb)
        )
        return base_emb + (add * act).to(base_emb.dtype)

    @torch.no_grad()
    def fold_into(self, embed_weight: torch.Tensor):
        V = embed_weight.shape[0]
        ids = torch.arange(V, device=embed_weight.device, dtype=torch.long)
        eff = self.forward(ids, embed_weight)
        embed_weight.copy_(eff)
