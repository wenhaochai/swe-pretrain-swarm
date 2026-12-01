"""Strictly prefix-causal 2D (col, line) layout rotary coordinates.

Extends layout-aware rotary planes (sr-52/layout-rope@d41efa32) to handle:
  - Raw newlines (`\\r\\n`, `\\r`, `\\n`), 1st-order JSON escapes (`\\n`),
    2nd-order bash-in-JSON escapes (`\\\\n`), and 3rd-order escapes (`\\\\\\n`)
  - `cat -n` / `nl` line-number gutters (`[ \\t]*\\d{1,6}\\t`)
  - Raw tabs (`\\t`) and escaped tabs (`\\t`, `\\\\t`) normalized to 4-column width
Always clones `cos, sin` before writing rotary planes so cached RoPE tables are never mutated.
"""

import re
import torch

_BREAK_RE = re.compile(rb"\r\n|\r|\n|\\+n")
_GUTTER_RE = re.compile(rb"[ \t]*\d{1,6}\t")
_ESC_TAB_RE = re.compile(rb"\\+t")
_LAYOUT_PLANES = (2, 5, 8, 3, 7, 11)
_LAYOUT_PLANES_HI = tuple(k + 16 for k in _LAYOUT_PLANES)


def build_layout_lut(tok, vocab_size: int) -> torch.Tensor:
    """Build `[V, 3]` int32 table of `(width_inc, n_newlines, trailing_width)` per token ID."""
    V = int(vocab_size)
    pb = getattr(tok, "pb", None)
    rows = []
    for tid in range(V):
        if pb is not None and tid < len(pb):
            piece = pb[tid]
        else:
            s = tok.id_to_token(tid) if hasattr(tok, "id_to_token") else ""
            piece = s.encode("utf-8", errors="ignore") if s else b""
        if not piece:
            rows.append((0, 0, 0))
            continue
        matches = list(_BREAK_RE.finditer(piece))
        if matches:
            after = piece[matches[-1].end() :]
            gm = _GUTTER_RE.match(after)
            tail = after[gm.end() :] if gm is not None else after
        else:
            tail = piece
        tail_norm = _ESC_TAB_RE.sub(b"    ", tail).replace(b"\t", b"    ")
        w = len(tail_norm)
        rows.append((w, len(matches), w))
    return torch.tensor(rows, dtype=torch.int32)


def layout_coordinates(ids_flat: torch.Tensor, doc_keep: torch.Tensor, lut: torch.Tensor):
    width, nlines, tail = lut.index_select(0, ids_flat).unbind(1)
    total = width.cumsum(0, dtype=torch.long)
    line = nlines.cumsum(0, dtype=torch.long)
    starts = ~doc_keep.reshape(-1)
    colbase = torch.where(starts | (nlines != 0), total - tail, 0).cummax(0).values
    linebase = torch.where(starts, line - nlines, 0).cummax(0).values
    return total - colbase, line - linebase


def apply_layout_rotary(
    ids_flat: torch.Tensor,
    doc_keep: torch.Tensor,
    lut: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
):
    if lut is None or cos.ndim != 2 or cos.shape[1] != 32 or ids_flat.numel() == 0:
        return cos, sin
    col, line = layout_coordinates(ids_flat, doc_keep, lut)
    cf = col.to(dtype=cos.dtype)
    lf = line.to(dtype=cos.dtype)
    phase = torch.stack(
        (cf * (1.0 / 3.0), cf * (1.0 / 12.0), cf * (1.0 / 48.0),
         lf * (1.0 / 2.0), lf * (1.0 / 12.0), lf * (1.0 / 64.0)),
        dim=1,
    )
    p_cos = phase.cos()
    p_sin = phase.sin()
    cos_out = cos.clone()
    sin_out = sin.clone()
    cos_out[:, _LAYOUT_PLANES] = p_cos
    cos_out[:, _LAYOUT_PLANES_HI] = p_cos
    sin_out[:, _LAYOUT_PLANES] = p_sin
    sin_out[:, _LAYOUT_PLANES_HI] = p_sin
    return cos_out, sin_out
