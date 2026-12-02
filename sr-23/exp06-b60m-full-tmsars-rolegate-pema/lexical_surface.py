"""Full-Rank Additive Transducer + Morphological Surface Embeddings (`Bojanowski et al. 2017`).

Shares statistical strength across JSON-escaped, whitespace/delimiter-prefixed, cased, and compound
code identifiers (`\\"my_var`, ` my_var`, `\\n    my_var`, `.my_var`, `MyVar`, `get_my_var`) while
preserving 100% full `D`-dimensional private token capacity (`embed.weight`).

Initialized at zero so step-0 `use_lexsym_init` embedding/head symmetry is preserved bit-exactly,
trained with AdamW across all DDP ranks, and folded into `embed.weight` after Tight Cooldown SWA
with `max_abs_diff == 0.0` (`0` extra saved parameters, `0` inference overhead).
"""
import collections
import re
from typing import Iterable, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_CAMEL_SPLIT_RE = re.compile(rb"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|$)")
_IDENT_RUN_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*|[A-Za-z0-9_]{2,}")
_DIGITS_RE = re.compile(rb"[0-9]+")
_STRIP_BYTES = b" \t\r\n\"'.,:;()[]{}/\\=+-*<>|&!~?@#$%^`"


def _unescape_json_bytes(b: bytes) -> bytes:
    """Undo 1 or 2 levels of RFC-8259 string escaping so `\\"foo` / `\\\\n    bar` align with raw `foo` / `bar`."""
    cur = b
    for _ in range(2):
        nxt = (
            cur.replace(b"\\n", b"\n")
            .replace(b"\\r", b"\r")
            .replace(b"\\t", b"\t")
            .replace(b'\\"', b'"')
            .replace(b"\\'", b"'")
            .replace(b"\\\\", b"\\")
        )
        if nxt == cur:
            break
        cur = nxt
    return cur


def _extract_last_subword(raw_ident: bytes) -> bytes:
    """Extract trailing snake_case or camelCase lexical head (e.g. `get_user_token` -> `token`, `MyVarName` -> `name`)."""
    parts = [p for p in raw_ident.split(b"_") if p]
    tail = parts[-1] if parts else raw_ident
    camel = _CAMEL_SPLIT_RE.findall(tail)
    sub = camel[-1].lower() if camel else tail.lower()
    sub = _DIGITS_RE.sub(b"#", sub)
    return sub if len(sub) >= 2 else b""


def build_transducer_surface_groups(
    pieces: list,
    canon_lut: np.ndarray,
    special_ids: Iterable[int] = (),
) -> Tuple[torch.Tensor, Tuple[int, int, int, int], dict]:
    """Build `[V, 4]` group-index tensor `(stem_id, pref_id, suff_id, subw_id)` with `0` = padding/singleton."""
    V = len(pieces)
    special_set = {int(x) for x in special_ids if x is not None and int(x) >= 0}
    raw_keys = [[None] * V for _ in range(4)]

    for i in range(V):
        raw = pieces[i] if i < len(pieces) else b""
        if not raw or i in special_set:
            continue
        unesc = _unescape_json_bytes(raw)
        trimmed = unesc.strip(_STRIP_BYTES)
        m_all = _IDENT_RUN_RE.findall(trimmed if trimmed else unesc)
        if m_all:
            # Pick longest identifier span in token (handles `.foo_bar`, `\\"foo_bar`, `\\n    foo_bar`)
            ident_orig = max(m_all, key=len)
            ident_low = _DIGITS_RE.sub(b"#", ident_orig.lower())
            raw_keys[0][i] = (b"id", ident_low[:24])
            if len(ident_low) >= 3:
                raw_keys[1][i] = (b"pr", ident_low[:4])
                raw_keys[2][i] = (b"su", ident_low[-4:])
            subw = _extract_last_subword(ident_orig)
            if subw and subw != ident_low[:24]:
                raw_keys[3][i] = (b"sw", subw[:16])
        else:
            ci = int(canon_lut[i]) if 0 <= i < len(canon_lut) else i
            c_bytes = pieces[ci] if (0 <= ci < V and pieces[ci]) else unesc
            norm_p = c_bytes.strip(b" \t")
            if norm_p:
                raw_keys[0][i] = (b"op", norm_p[:16])

    rows = np.zeros((V, 4), dtype=np.int64)
    sizes = []
    active_tokens = np.zeros(V, dtype=bool)
    for col in range(4):
        counts = collections.Counter(k for k in raw_keys[col] if k is not None)
        key_to_gid = {}
        next_gid = 1  # 0 reserved for padding / singleton
        for i in range(V):
            k = raw_keys[col][i]
            if k is not None and counts[k] >= 2:
                gid = key_to_gid.get(k)
                if gid is None:
                    gid = next_gid
                    key_to_gid[k] = gid
                    next_gid += 1
                rows[i, col] = gid
                active_tokens[i] = True
        sizes.append(max(2, next_gid))

    stats = {
        "n_stem_groups": sizes[0] - 1,
        "n_pref_groups": sizes[1] - 1,
        "n_suff_groups": sizes[2] - 1,
        "n_subw_groups": sizes[3] - 1,
        "n_covered_vocab": int(active_tokens.sum()),
    }
    return torch.from_numpy(rows), (sizes[0], sizes[1], sizes[2], sizes[3]), stats


class AdditiveSurfaceEmbed(nn.Module):
    """Full-rank `D`-dimensional additive surface tables that fold bit-exact (`0.0` diff) into `embed.weight`."""

    def __init__(self, vocab_size: int, hidden: int, sizes: Tuple[int, int, int, int] = (2, 2, 2, 2)):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden = int(hidden)
        self.register_buffer("rows", torch.zeros((self.vocab_size, 4), dtype=torch.long), persistent=False)
        self.w_stem = nn.Parameter(torch.zeros((int(sizes[0]), self.hidden), dtype=torch.float32))
        self.w_pref = nn.Parameter(torch.zeros((int(sizes[1]), self.hidden), dtype=torch.float32))
        self.w_suff = nn.Parameter(torch.zeros((int(sizes[2]), self.hidden), dtype=torch.float32))
        self.w_subw = nn.Parameter(torch.zeros((int(sizes[3]), self.hidden), dtype=torch.float32))
        self.active = True

    @torch.no_grad()
    def bind_groups(self, rows: torch.Tensor, sizes: Tuple[int, int, int, int]):
        dev = self.w_stem.device
        self.rows = rows.to(device=dev, dtype=torch.long)
        self.w_stem = nn.Parameter(torch.zeros((int(sizes[0]), self.hidden), dtype=torch.float32, device=dev))
        self.w_pref = nn.Parameter(torch.zeros((int(sizes[1]), self.hidden), dtype=torch.float32, device=dev))
        self.w_suff = nn.Parameter(torch.zeros((int(sizes[2]), self.hidden), dtype=torch.float32, device=dev))
        self.w_subw = nn.Parameter(torch.zeros((int(sizes[3]), self.hidden), dtype=torch.float32, device=dev))
        self.active = True

    @torch.no_grad()
    def zero_pad_rows_(self):
        for w in (self.w_stem, self.w_pref, self.w_suff, self.w_subw):
            if w.shape[0] > 0:
                w.data[0].zero_()

    def delta_for_ids(self, ids: torch.Tensor) -> torch.Tensor:
        r = self.rows.index_select(0, ids)
        d0 = F.embedding(r[:, 0], self.w_stem, padding_idx=0)
        d1 = F.embedding(r[:, 1], self.w_pref, padding_idx=0)
        d2 = F.embedding(r[:, 2], self.w_suff, padding_idx=0)
        d3 = F.embedding(r[:, 3], self.w_subw, padding_idx=0)
        return (d0 + d1) + (d2 + d3)

    def forward(self, ids: torch.Tensor, priv_weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        base = F.embedding(ids, priv_weight)
        if not self.active:
            return base.to(out_dtype)
        return (base.float() + self.delta_for_ids(ids)).to(out_dtype)

    @torch.no_grad()
    def fold_into_embedding_(self, embed_weight: nn.Parameter) -> float:
        """Fold learned surface tables directly into `embed_weight` (`max_abs_diff == 0.0`) and deactivate."""
        if not self.active:
            return 0.0
        self.zero_pad_rows_()
        dev = embed_weight.device
        all_ids = torch.arange(self.vocab_size, device=dev, dtype=torch.long)
        before = (embed_weight.data.float() + self.delta_for_ids(all_ids)).clone()
        embed_weight.data.copy_(before.to(embed_weight.dtype))
        for w in (self.w_stem, self.w_pref, self.w_suff, self.w_subw):
            w.data.zero_()
        self.active = False
        after = F.embedding(all_ids, embed_weight.data).float()
        return float((before - after).abs().max().item())
