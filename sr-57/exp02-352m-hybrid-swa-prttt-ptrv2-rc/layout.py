"""Causal 2D (column, line) escape/gutter-canonicalized Layout-RoPE coordinates (adapted from sr-52/layout-rope).

Replaces 6 of 16 rotary planes (for rope_dim=32) with strictly causal (col, line) coordinates
that reset on raw/escaped newlines and strip `cat -n` line-number gutters.
Zero extra parameters, zero extra attention FLOPs, 100% causal and stateless.
"""
import re
import torch

_BREAK_RE = re.compile(rb"\r\n|\r|\n|\\+n")
_GUTTER_RE = re.compile(rb"[ ]*\d{1,6}\t")


def token_layout(pieces) -> torch.Tensor:
    """Precompute per-vocab `(width, nlines, tail_width)` LUT of shape `[V, 3]` (int32)."""
    rows = []
    for piece in pieces:
        if isinstance(piece, str):
            piece = piece.encode("utf-8", errors="ignore")
        matches = list(_BREAK_RE.finditer(piece))
        if matches:
            tail = piece[matches[-1].end() :]
            if _GUTTER_RE.match(tail):
                tail = _GUTTER_RE.sub(b"", tail, count=1)
        else:
            tail = piece
        width = len(tail.replace(b"\\t", b"    ").replace(b"\t", b"    "))
        rows.append((width, len(matches), width))
    return torch.tensor(rows, dtype=torch.int32)


def coordinates(ids: torch.Tensor, keep: torch.Tensor, lut: torch.Tensor):
    """Strictly causal `(col, line)` coordinates per position in `ids` (`[N]`)."""
    width, nlines, tail = lut.index_select(0, ids).unbind(1)
    total = width.cumsum(0, dtype=torch.long)
    line = nlines.cumsum(0, dtype=torch.long)
    starts = ~keep.reshape(-1)
    colbase = torch.where(starts | (nlines != 0), total - tail, 0).cummax(0).values
    linebase = torch.where(starts, line - nlines, 0).cummax(0).values
    return total - colbase, line - linebase


def layout_rotary(
    ids: torch.Tensor,
    keep: torch.Tensor,
    lut: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
):
    """Inject causal 2D `(col, line)` phases into 6 rotary planes of `(cos, sin)` (`[N, 32]`)."""
    if lut is None or cos.shape[1] != 32:
        return cos, sin
    cos_out = cos.clone()
    sin_out = sin.clone()
    col, line = coordinates(ids, keep, lut)
    col_f, line_f = col.float(), line.float()
    phase = torch.stack(
        (col_f / 3.0, col_f / 12.0, col_f / 48.0, line_f / 2.0, line_f / 12.0, line_f / 64.0),
        dim=1,
    )
    planes = (2, 5, 8, 3, 7, 11)
    planes_hi = (18, 21, 24, 19, 23, 27)
    c_val = phase.cos().to(cos_out.dtype)
    s_val = phase.sin().to(sin_out.dtype)
    cos_out[:, planes] = c_val
    cos_out[:, planes_hi] = c_val
    sin_out[:, planes] = s_val
    sin_out[:, planes_hi] = s_val
    return cos_out, sin_out
