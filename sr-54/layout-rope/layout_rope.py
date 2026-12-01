"""Causal text-layout coordinates for rotary attention (token / logical row / byte column)."""
import re

import torch


_ESCAPE = re.compile(rb'\\+([nrt"\\])')
_UNESCAPE = {b'n': b'\n', b'r': b'\r', b't': b'\t', b'"': b'"', b'\\': b'\\'}
_GUTTER = re.compile(rb'(\n+) *[0-9]+\t$')


def layout_vocab(tok, device):
    rows = []
    for piece in tok.pb:
        b = _ESCAPE.sub(lambda m: _UNESCAPE[m[1]], piece).replace(b'\r\n', b'\n').replace(b'\r', b'\n')
        b = _GUTTER.sub(rb'\1', b)
        b = b.replace(b'\t', b'    ')
        rows.append((len(b), b.count(b'\n'), len(b.rsplit(b'\n', 1)[-1])))
    return torch.tensor(rows, dtype=torch.int32, device=device)


def coordinates(lut, ids, pos_ids, eot):
    ids = ids.reshape(-1)
    width, breaks, tail = lut.index_select(0, ids).unbind(1)
    reset = (ids == eot) | (pos_ids == 0)
    byte = width.cumsum(0, dtype=torch.int32)
    line = breaks.cumsum(0, dtype=torch.int32)
    # The maximum cumulative position of a reset is always the most recent one.
    start_line = torch.cummax(torch.where(reset, line - breaks, 0), 0).values
    start_byte = torch.cummax(torch.where((breaks != 0) | reset, byte - tail, 0), 0).values
    return line - start_line, byte - start_byte


class LayoutRoPE:
    def __init__(self, tok, device, eot, rope_dim, theta):
        self.lut = layout_vocab(tok, device)
        self.eot = eot
        n = rope_dim // 2
        nt, nr = n // 2, n // 4
        nc = n - nt - nr
        assert min(nt, nr, nc) > 0
        self.sizes = (nt, nr, nc)
        # Span the original spectrum for token distance, and narrower spectra for
        # layout distances (rows within a turn and bytes within a line).
        self.inv = tuple(base ** (-torch.arange(count, dtype=torch.float32, device=device) / count)
                         for count, base in zip(self.sizes, (theta, 2048., 256.)))

    def __call__(self, ids, pos_ids):
        line, column = coordinates(self.lut, ids, pos_ids, self.eot)
        phase = torch.cat([c[:, None].float() * inv for c, inv in zip((pos_ids, line, column), self.inv)], dim=-1)
        phase = torch.cat([phase, phase], dim=-1)
        return phase.cos(), phase.sin()
