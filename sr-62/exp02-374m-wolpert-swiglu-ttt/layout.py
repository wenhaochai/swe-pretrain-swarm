"""Causal 2D code layout coordinates (column, line) for Layout-RoPE.

Shared identically by train.py and model.py; strictly causal (depends only on
prefix tokens within the current document segment). Handles both raw newlines
and JSON-escaped \\n, and strips cat -n line-number gutters so raw code in
<tool_response> and JSON-escaped code in <tool_call> share aligned 2D phases.
Adapted from sr-52/layout-rope.
"""
import re
import torch

_break = re.compile(rb"\r\n|\r|\n|\\+n")
_gutter = re.compile(rb"[ ]*\d{1,6}\t")


def token_layout(pieces):
    """Per-token (width, nlines, trailing_width) table of shape [V, 3] (int32)."""
    rows = []
    for piece in pieces:
        matches = list(_break.finditer(piece))
        if matches:
            tail_raw = piece[matches[-1].end():]
            tail = _gutter.sub(b"", tail_raw, count=1) if _gutter.match(tail_raw) else tail_raw
        else:
            tail = piece
        width = len(tail.replace(b"\\t", b"    ").replace(b"\t", b"    "))
        rows.append((width, len(matches), width))
    return torch.tensor(rows, dtype=torch.int32)


def coordinates(ids, keep, lut):
    width, nlines, tail = lut.index_select(0, ids).unbind(1)
    total = width.cumsum(0, dtype=torch.long)
    line = nlines.cumsum(0, dtype=torch.long)
    starts = ~keep.reshape(-1)
    colbase = torch.where(starts | (nlines != 0), total - tail, 0).cummax(0).values
    linebase = torch.where(starts, line - nlines, 0).cummax(0).values
    return total - colbase, line - linebase


def layout_rotary(ids, keep, lut, cos, sin):
    if cos.shape[1] != 32:
        return cos, sin
    col, line = coordinates(ids, keep, lut)
    col_f = col.to(cos.dtype)
    line_f = line.to(cos.dtype)
    phase = torch.stack((col_f / 3.0, col_f / 12.0, col_f / 48.0, line_f / 2.0, line_f / 12.0, line_f / 64.0), dim=1)
    planes = (2, 5, 8, 3, 7, 11)
    planes_hi = tuple(k + 16 for k in planes)
    cos_out = cos.clone()
    sin_out = sin.clone()
    p_cos = phase.cos().to(cos_out.dtype)
    p_sin = phase.sin().to(sin_out.dtype)
    cos_out[:, planes] = p_cos
    cos_out[:, planes_hi] = p_cos
    sin_out[:, planes] = p_sin
    sin_out[:, planes_hi] = p_sin
    return cos_out, sin_out
