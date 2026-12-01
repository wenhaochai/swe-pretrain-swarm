"""Causal 2D `(col, line)` Layout-RoPE coordinates shared by trainer and evaluator.

Adapted from `sr-52/layout-rope@d41efa32` with non-mutating rotary plane injection.
"""
import re

import torch

_break = re.compile(rb"\r\n|\r|\n|\\+n")
_gutter = re.compile(rb"[ ]*\d{1,6}\t")


def token_layout(pieces):
    """Build `[V, 3]` int32 LUT of `(logical_width_inc, num_newlines, trailing_width)`."""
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
    """Strictly causal `(col, line)` coordinates reset at document boundaries (`~keep`)."""
    ids_1d = ids.reshape(-1)
    if ids_1d.numel() == 0:
        z = torch.zeros((0,), dtype=torch.long, device=ids.device)
        return z, z
    width, nlines, tail = lut.index_select(0, ids_1d).unbind(1)
    total = width.cumsum(0, dtype=torch.long)
    line = nlines.cumsum(0, dtype=torch.long)
    starts = ~keep.reshape(-1)
    colbase = torch.where(starts | (nlines != 0), total - tail, 0).cummax(0).values
    linebase = torch.where(starts, line - nlines, 0).cummax(0).values
    return total - colbase, line - linebase


def layout_rotary(ids, keep, lut, cos, sin):
    """Inject 2D `(col, line)` rotary frequencies into planes `(2, 5, 8, 3, 7, 11)` (+16)."""
    if cos.shape[1] != 32 or ids.numel() == 0:
        return cos, sin
    col, line = coordinates(ids, keep, lut)
    col_f = col.to(dtype=torch.float32)
    line_f = line.to(dtype=torch.float32)
    phase = torch.stack(
        (col_f * (1.0 / 3.0), col_f * (1.0 / 12.0), col_f * (1.0 / 48.0),
         line_f * 0.5, line_f * (1.0 / 12.0), line_f * (1.0 / 64.0)),
        dim=1,
    )
    planes = (2, 5, 8, 3, 7, 11)
    planes_hi = (18, 21, 24, 19, 23, 27)
    cos_out = cos.clone()
    sin_out = sin.clone()
    p_cos = phase.cos().to(dtype=cos_out.dtype)
    p_sin = phase.sin().to(dtype=sin_out.dtype)
    cos_out[:, planes] = p_cos
    cos_out[:, planes_hi] = p_cos
    sin_out[:, planes] = p_sin
    sin_out[:, planes_hi] = p_sin
    return cos_out, sin_out
