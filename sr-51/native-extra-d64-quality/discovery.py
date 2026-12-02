"""Bounded prefix discovery adapted from native_extra.py at 5dcc1e3e (sr-34 Tier 0)."""
from collections import Counter
import gzip
from itertools import islice
import json
import os
import re

PREFIX_BYTES = 12 << 20
LINE_BYTES = 1 << 20
MAX_ENTRIES = 1024
MAX_SOURCES = 16
_BOS = '<|begin_of_text|>'
_HEADER = '<|start_header_id|>system<|end_header_id|>\n'
_EOT = '<|eot_id|>'
_TOOL = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_MARKERS = ('<think>', '<tool_call>')
_FILE = 'sessions.jsonl.gz'

def _checked(path):
    if path.resolve() != path:
        raise ValueError(f'noncanonical or symlinked train path: {path}')
    return path


class _CompressedLimit(Exception):
    pass


class _LimitedInput:
    """gzip can consume empty members/header fields without emitting bytes."""
    def __init__(self, f):
        self.file = f
        self.left = PREFIX_BYTES

    def read(self, n=-1):
        if not self.left:
            raise _CompressedLimit
        data = self.file.read(self.left if n < 0 else min(n, self.left))
        self.left -= len(data)
        return data


def _rows(stack, path, accept, lines):
    # A suspended reader holds at most one bounded row. Drop the rest of an
    # overlong physical line in chunks, never resync mid-line.
    source = stack.enter_context(_checked(path).open('rb'))
    f = stack.enter_context(gzip.GzipFile(fileobj=_LimitedInput(source), mode='rb'))

    def read_row(left):
        n = min(left, LINE_BYTES + 1)
        buf = f.readline(n)
        size = len(buf)
        if size > LINE_BYTES:
            while not buf.endswith(b'\n') and size < left and buf:
                buf = f.readline(min(65536, left - size))
                size += len(buf)
            return size, None
        # No newline at the budget boundary: possibly a partial JSON object.
        if not size or (size == left and not buf.endswith(b'\n')):
            return size, None
        return size, accept(json.loads(buf))

    def rows():
        left = PREFIX_BYTES
        try:
            for line in range(1, lines + 1):
                if not left:
                    break
                size, row = read_row(left)
                if not size:
                    break
                left -= size
                if row is not None:
                    yield line, row
                    del row
        except _CompressedLimit:
            return
    return rows()


def _body(text):
    off = len(_BOS) if text.startswith(_BOS) else 0
    if text.startswith(_HEADER, off):
        start = off + len(_HEADER)
        end = text.find(_EOT, start, start + 32768)
        if end > start:
            return text[start:end]
    return None


def _training_profile(rows):
    # Input is one bounded byte prefix. Prefer resolved primary fit docs.
    rows = [(text, resolved) for _, (_, text, _, resolved) in rows]
    success = any(resolved for _, resolved in rows)
    texts = [text for text, resolved in rows if resolved or not success]
    tools = {m[1] for t in texts for m in _TOOL.finditer(t)}
    bodies = Counter(b for t in texts if (b := _body(t)) and len(b) >= 128)
    rates = [sum(marker in t for t in texts) / max(1, len(texts)) for marker in _MARKERS]
    return success, (tools, bodies.most_common(1)[0][0] if bodies else None, rates)


def _native(texts, profile):
    tools, body, rates = profile
    if not texts or not tools:
        return False
    for marker, rate in zip(_MARKERS, rates):
        if rate >= .5 and sum(marker in t for t in texts) < .5 * rate * len(texts):
            return False
    if body is not None and sum(_body(t) != body for t in texts) >= .3 * len(texts):
        return False
    hits = total = 0
    for text in texts:
        for m in _TOOL.finditer(text):
            hits += m[1] in tools
            total += 1
    return total > 0 and hits >= .8 * total


def _paths(extra):
    # Never materialize an unbounded listing or use OS enumeration order as
    # a truncation policy. Too many entries fails closed.
    with os.scandir(extra) as entries:
        names = [e.name for e in islice(entries, MAX_ENTRIES + 1)]
    if len(names) > MAX_ENTRIES:
        raise ValueError('native extra directory exceeds enumeration budget')
    paths = []
    for name in sorted(names):
        sub = _checked(extra / name)
        if sub.is_dir():
            path = _checked(sub / _FILE)
            if path.is_file():
                paths.append(path)
                if len(paths) == MAX_SOURCES:
                    break
    return paths


