"""Compile-away morphological/canonical surface input embedding channels.

Builds on `sr-51/surface-embedding@67f5c8cf` (`lexical.py`, DIGEST_01 §1.11 / Sennrich et al. 2016),
extended to extract normalized identifier stems even when tokens carry JSON-escape or punctuation
affixes (e.g. `\\"repo_name`, `.get_user(`, `_idx2`).

During training, `embed(ids, weight, rows)` composes `[1/2 private, 1/4 canonical lower spelling,
1/8 digit-masked prefix-3, 1/8 digit-masked suffix-3]` directly from disjoint column slices of
`model.embed.weight` (`0` extra parameters, `0` optimizer changes). At export, `materialize()`
compiles the shared slices into a standard `nn.Embedding` lookup table (`0` inference overhead).
"""
import re

import numpy as np
import torch
import torch.nn.functional as F

_ALNUM_CORE_RE = re.compile(rb"[a-z0-9_]{2,}")


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{} for _ in range(3)]
    special = set(int(s) for s in specials if s is not None and int(s) >= 0)
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if 0 <= int(canonical[i]) < V else i
        c = pieces[c_idx] or raw
        norm = c.strip(b" \t\r\n").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            num = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, num[:3]), (2, num[-3:]))
        else:
            m = _ALNUM_CORE_RE.search(norm)
            if m is not None:
                core = re.sub(rb"[0-9]", b"#", m.group(0))
                keys = ((0, norm if norm else c), (1, b"~" + core[:3]), (2, b"~" + core[-3:]))
            else:
                keys = ((0, c), (1, c[:3]), (2, c[-3:]))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r_dev = rows if rows.device == ids.device else rows.to(ids.device)
    maps = (ids, *r_dev.index_select(0, ids.reshape(-1)).view(*ids.shape, 3).unbind(-1))
    return torch.cat(
        [F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])],
        dim=-1,
    )


@torch.no_grad()
def materialize(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    all_ids = torch.arange(weight.shape[0], device=weight.device, dtype=torch.long)
    return embed(all_ids, weight, rows.to(weight.device)).to(weight.dtype).contiguous()
