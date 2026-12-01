"""Full-Rank Additive Compile-Away SurfaceEmbedding (FastText subword/affix/escape-stem sharing).

Grounded in Bojanowski et al. (2017, FastText) and swarm findings (sr-51, sr-09, sr-23):
  E_eff[v] = E_priv[v] + alpha * (E_stem[stem_id[v]] + E_pref[pref_id[v]] + E_suff[suff_id[v]])

Unlike channel-split concatenation ([D/2, D/4, D/8, D/8]) which halves private lexical rank to D/2,
additive full-rank tables preserve 100% D=1024 private token capacity while sharing full-D gradients
across JSON-escaped/raw canonical stems, 3-byte digit-masked prefixes, and 3-byte suffixes.
Zero-initialized at step 0 (exact identity), accumulated seamlessly by SWA, and folded bit-exact
(`max_abs_diff = 0.0`) into `embed.weight` after SWA -> ZERO extra saved params and ZERO eval latency.
"""
import re
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_RE_IDENT = re.compile(rb"[a-z0-9_]+")
_RE_DIGIT = re.compile(rb"[0-9]")


def build_surface_index_tables(
    pieces,
    canonical,
    specials=(),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Build compact `[V]` int64 index tensors `(stem_ids, pref_ids, suff_ids)` for additive SurfaceEmbedding.

    Index 0 in each table is reserved as a null/masked slot (always excluded via mask or zeroed) for special/empty
    tokens so special tokens never receive shared lexical drift.
    """
    V = len(pieces)
    stem_ids = np.zeros(V, dtype=np.int64)
    pref_ids = np.zeros(V, dtype=np.int64)
    suff_ids = np.zeros(V, dtype=np.int64)
    special = set(int(x) for x in specials if x is not None and int(x) >= 0)

    stem_dict = {}
    pref_dict = {}
    suff_dict = {}

    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        ci = int(canonical[i]) if 0 <= i < len(canonical) else i
        c = pieces[ci] if (0 <= ci < V and pieces[ci]) else raw
        norm = c.strip(b" \t").lower()
        # Strip leading single punctuation often attached by BPE (e.g. `.foo`, `(bar`, `_baz`)
        core = norm.lstrip(b".:,(/\"'\\")
        if core and _RE_IDENT.fullmatch(core):
            num_masked = _RE_DIGIT.sub(b"#", core)
            sk = (0, core)
            pk = (1, num_masked[:3])
            qk = (2, num_masked[-3:])
        else:
            # Non-identifier / punctuation / escape tokens still share canonical unescaped stem!
            sk = (3, c)
            pk = (4, c[:3])
            qk = (5, c[-3:])

        if sk not in stem_dict:
            stem_dict[sk] = len(stem_dict) + 1
        if pk not in pref_dict:
            pref_dict[pk] = len(pref_dict) + 1
        if qk not in suff_dict:
            suff_dict[qk] = len(suff_dict) + 1
        stem_ids[i] = stem_dict[sk]
        pref_ids[i] = pref_dict[pk]
        suff_ids[i] = suff_dict[qk]

    stats = {
        "n_stem": len(stem_dict) + 1,
        "n_pref": len(pref_dict) + 1,
        "n_suff": len(suff_dict) + 1,
        "vocab": V,
    }
    return (
        torch.from_numpy(stem_ids),
        torch.from_numpy(pref_ids),
        torch.from_numpy(suff_ids),
        stats,
    )


class AdditiveSurfaceTables(nn.Module):
    """Full-rank zero-initialized additive subword tables folded bit-exact into `embed.weight` at export."""

    def __init__(
        self,
        stem_ids: torch.Tensor,
        pref_ids: torch.Tensor,
        suff_ids: torch.Tensor,
        n_stem: int,
        n_pref: int,
        n_suff: int,
        dim: int,
        alpha: float = 0.25,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.register_buffer("stem_ids", stem_ids.long(), persistent=False)
        self.register_buffer("pref_ids", pref_ids.long(), persistent=False)
        self.register_buffer("suff_ids", suff_ids.long(), persistent=False)
        self.surf_stem = nn.Parameter(torch.zeros((int(n_stem), int(dim)), dtype=torch.float32))
        self.surf_pref = nn.Parameter(torch.zeros((int(n_pref), int(dim)), dtype=torch.float32))
        self.surf_suff = nn.Parameter(torch.zeros((int(n_suff), int(dim)), dtype=torch.float32))

    def lookup(self, ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        s_idx = self.stem_ids[ids]
        p_idx = self.pref_ids[ids]
        q_idx = self.suff_ids[ids]
        # Mask out index 0 (special tokens) strictly so they receive zero surface contribution
        mask = (s_idx != 0).to(torch.float32).unsqueeze(-1)
        tot = (
            F.embedding(s_idx, self.surf_stem)
            + F.embedding(p_idx, self.surf_pref)
            + F.embedding(q_idx, self.surf_suff)
        )
        return (tot * (self.alpha * mask)).to(out_dtype)

    @torch.no_grad()
    def fold_into(self, embed_weight: torch.Tensor) -> float:
        """Fold bit-exact into `embed_weight` (`[V, D]`) in-place; returns max abs delta added."""
        V = embed_weight.shape[0]
        idx = torch.arange(V, device=embed_weight.device, dtype=torch.long)
        s_idx = self.stem_ids.to(embed_weight.device)[idx]
        p_idx = self.pref_ids.to(embed_weight.device)[idx]
        q_idx = self.suff_ids.to(embed_weight.device)[idx]
        mask = (s_idx != 0).to(torch.float32).unsqueeze(-1)
        delta = (
            F.embedding(s_idx, self.surf_stem.float())
            + F.embedding(p_idx, self.surf_pref.float())
            + F.embedding(q_idx, self.surf_suff.float())
        ) * (self.alpha * mask)
        embed_weight.data.copy_((embed_weight.data.float() + delta).to(embed_weight.dtype))
        return float(delta.abs().max().item()) if delta.numel() > 0 else 0.0
