"""Strictly causal 2D line/column layout rotary coordinates (escape & gutter canonicalized)."""
import re
import torch

_break = re.compile(rb'\r\n|\r|\n|\\+n')
_gutter = re.compile(rb'[ ]*\d{1,6}\t')


def token_layout(pieces):
    """Build [V, 3] int32 LUT of (logical width, newline count, trailing width) from tokenizer or byte pieces."""
    if hasattr(pieces, "pb"):
        pieces = pieces.pb
    rows = []
    for piece in pieces:
        matches = list(_break.finditer(piece))
        if matches:
            tail_raw = piece[matches[-1].end():]
            tail = _gutter.sub(b'', tail_raw, count=1) if _gutter.match(tail_raw) else tail_raw
        else:
            tail = piece
        width = len(tail.replace(b'\\t', b'    ').replace(b'\t', b'    '))
        rows.append((width, len(matches), width))
    return torch.tensor(rows, dtype=torch.int32)


def coordinates(ids: torch.Tensor, keep: torch.Tensor, lut: torch.Tensor):
    """Strictly causal per-document (col, line) coordinates using monotone cummax forward-fill."""
    width, nlines, tail = lut.index_select(0, ids).unbind(1)
    total = width.cumsum(0, dtype=torch.long)
    line = nlines.cumsum(0, dtype=torch.long)
    starts = ~keep.reshape(-1)
    colbase = torch.where(starts | (nlines != 0), total - tail, 0).cummax(0).values
    linebase = torch.where(starts, line - nlines, 0).cummax(0).values
    return total - colbase, line - linebase


def layout_rotary(ids: torch.Tensor, keep: torch.Tensor, lut: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Replace 6/16 rotary planes with causal (col, line) phases without aliasing input cos/sin."""
    if cos.shape[1] != 32:
        return cos, sin
    col, line = coordinates(ids, keep, lut)
    col_f, line_f = col.float(), line.float()
    phase = torch.stack((col_f / 3.0, col_f / 12.0, col_f / 48.0, line_f / 2.0, line_f / 12.0, line_f / 64.0), dim=1)
    planes = (2, 5, 8, 3, 7, 11)
    cos_out = cos.clone()
    sin_out = sin.clone()
    p_cos = phase.cos().to(cos_out.dtype)
    p_sin = phase.sin().to(sin_out.dtype)
    for dest, values in ((cos_out, p_cos), (sin_out, p_sin)):
        dest[:, planes] = values
        dest[:, tuple(k + 16 for k in planes)] = values
    return cos_out, sin_out
