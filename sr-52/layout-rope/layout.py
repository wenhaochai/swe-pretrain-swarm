"""Causal layout coordinates shared by the trainer and evaluator."""
import re

import torch


_break = re.compile(rb'\r\n|\r|\n|\\+n')
_gutter = re.compile(rb'[ ]*\d{1,6}\t')


def token_layout(pieces):
    # Each row is (logical width increment, number of newlines, trailing width).
    # Width is measured in bytes; tabs get a fixed width rather than tab stops.
    rows = []
    for piece in pieces:
        matches = list(_break.finditer(piece))
        if matches:
            tail = _gutter.sub(b'', piece[matches[-1].end():], count=1) if _gutter.match(piece[matches[-1].end():]) else piece[matches[-1].end():]
        else:
            tail = piece
        width = len(tail.replace(b'\\t', b'    ').replace(b'\t', b'    '))
        rows.append((width, len(matches), width))
    return torch.tensor(rows, dtype=torch.int32)


def coordinates(ids, keep, lut):
    width, nlines, tail = lut.index_select(0, ids).unbind(1)
    total = width.cumsum(0, dtype=torch.long)
    line = nlines.cumsum(0, dtype=torch.long)
    # Monotone offsets let cummax act as a parallel forward fill.
    starts = ~keep.reshape(-1)
    colbase = torch.where(starts | (nlines != 0), total - tail, 0).cummax(0).values
    linebase = torch.where(starts, line - nlines, 0).cummax(0).values
    return total - colbase, line - linebase


def layout_rotary(ids, keep, lut, cos, sin):
    if cos.shape[1] != 32:
        return cos, sin
    col, line = coordinates(ids, keep, lut)
    col, line = col.float(), line.float()
    phase = torch.stack((col / 3, col / 12, col / 48, line / 2, line / 12, line / 64), dim=1)
    planes = (2, 5, 8, 3, 7, 11)
    for dest, values in ((cos, phase.cos()), (sin, phase.sin())):
        dest[:, planes] = values
        dest[:, tuple(k + 16 for k in planes)] = values
    return cos, sin
