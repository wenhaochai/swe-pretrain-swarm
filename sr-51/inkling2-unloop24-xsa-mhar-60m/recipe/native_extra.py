"""Bounded, train-only Tier 0 discovery; no tokenizer fit, cache, or normalization.

Adapted from sr-51/inkling2-extra-transfer-pilot@de79a43d, itself based on
sr-34/exp09-b60m-inkling2-groupb-datatools@ea66ba7a (extra_stream.py).
Inputs must be immutable during the two passes. Prefix limits count physical
lines and uncompressed bytes, including blocked, oversized and rejected rows.
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re

import numpy as np
from primary_split import repo_key

# Fixed, corpus-independent budgets, per rank. Profile one source at a time.
MAX_ENTRIES = 1024
MAX_SOURCES = 16
PRIMARY_LINES = 96
PROFILE_LINES = 48
EMIT_LINES = 96
PREFIX_BYTES = 12 << 20         # per file/pass, compressed AND decompressed
LINE_BYTES = 1 << 20            # includes JSON syntax and newline
TEXT_BYTES = 512 << 10          # UTF-8 before any tokenizer call
SESSION_TOKENS = 128 << 10      # includes appended EOS, before tagging
ENCODES_PER_SOURCE = 12
ENCODE_BYTES_PER_SOURCE = 4 << 20
POOL_SESSIONS = 64
POOL_TOKENS = 2 << 20
POOL_BYTES = 6 << 20            # ids + cats + serialized provenance payload
POOL_TEXT_BYTES = 8 << 20       # original UTF-8 represented, not retained

_BOS = '<|begin_of_text|>'
_HEADER = '<|start_header_id|>system<|end_header_id|>\n'
_EOT = '<|eot_id|>'
_TOOL = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_MARKERS = ('<think>', '<tool_call>')
_FILE = 'sessions.jsonl.gz'


@dataclass(frozen=True)
class ExtraSession:
    source: str       # relative to train
    line: int         # 1-based physical line in gzip
    repo: str         # same canonical key as PrimarySplit.repos
    sha256: str       # rendered UTF-8, before synthetic EOS
    ids: np.ndarray   # uint16 incl. EOS
    cats: np.ndarray  # aligned uint8, synthetic EOS = 0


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


def _row(buf, blocked):
    obj = json.loads(buf)
    if not isinstance(obj, dict) or obj.get('split', 'train') != 'train':
        return None
    keys = {repo_key(obj[k]) for k in ('repo', 'repo_key') if obj.get(k) is not None}
    if len(keys) != 1 or '' in keys or keys & blocked:
        return None
    text = obj.get('text')
    if not isinstance(text, str) or not 0 < len(text) <= TEXT_BYTES:
        return None
    raw = text.encode('utf-8')
    if len(raw) <= TEXT_BYTES:
        return keys.pop(), text, raw, obj.get('resolved') in (True, 1)
    return None


def _rows(stack, path, blocked, lines):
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
        return size, _row(buf, blocked)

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


def _encode(tok, tagger, text, raw):
    ids = tok.encode(text)
    if len(ids) + 1 > SESSION_TOKENS:
        return None
    if (not ids or ids[0] != tok.bos_id or ids.count(tok.bos_id) != 1 or tok.eos_id in ids
            or min(min(ids), tok.eos_id) < 0 or max(max(ids), tok.eos_id) > 65535):
        raise ValueError('invalid extra session token sequence')
    # Don't join arbitrary token pieces into a second unbounded byte string.
    offset = 0
    for i in ids:
        piece = tok.pb[i]
        if not piece or not raw.startswith(piece, offset):
            raise ValueError('native extra token byte roundtrip failed')
        offset += len(piece)
    if offset != len(raw):
        raise ValueError('native extra token byte roundtrip failed')
    ids.append(tok.eos_id)
    ids = np.asarray(ids, dtype=np.uint16)
    cats = tagger.tag_session_slice(ids[:-1], 0, len(ids))
    if cats.shape != ids.shape or cats.dtype != np.uint8 or cats[-1] or cats.max() > 8:
        raise ValueError('baseline role output is not session aligned')
    if np.any(cats == 5) and np.any((cats == 6) | (cats == 7)):
        return ids, cats
    return None


def _sessions(rows, source, tok, tagger, success, profile, seen):
    calls = encoded = 0
    for line, (repo, text, raw, resolved) in rows:
        if ((success and not resolved) or not text.startswith(_BOS) or not text.endswith(_EOT)
                or len(raw) + encoded > ENCODE_BYTES_PER_SOURCE or not _native([text], profile)):
            continue
        sha = hashlib.sha256(raw).hexdigest()
        if sha in seen:
            continue
        if calls >= ENCODES_PER_SOURCE:
            break
        calls += 1
        encoded += len(raw)
        seen.add(sha)
        pair = _encode(tok, tagger, text, raw)
        if pair is not None:
            size = len(raw)
            del raw, text
            yield ExtraSession(source, line, repo, sha, *pair), size
            del pair


def _provenance(s):
    return json.dumps([s.source, s.line, s.repo, s.sha256], separators=(',', ':')).encode('ascii')


def build_pool(train: Path, tok, tagger, heldout_repos) -> tuple[ExtraSession, ...]:
    """Pass split.held_repos verbatim; re-normalizing those keys can change them."""
    if heldout_repos is None or isinstance(heldout_repos, (str, bytes)):
        raise ValueError('expected frozen holdout repo keys')
    blocked = frozenset(heldout_repos)
    if not blocked or not all(isinstance(k, str) and re.fullmatch('[a-z0-9_.-]+', k) for k in blocked):
        raise ValueError('expected nonempty canonical frozen repo keys')
    if not tagger.enabled:
        raise ValueError('baseline role tagger is disabled')
    train = _checked(Path(train).absolute())
    if train.name != 'train':
        raise ValueError('expected canonical train directory')
    extra = _checked(train / 'extra')
    paths = _paths(extra) if extra.is_dir() else []
    if not paths:
        return ()
    with ExitStack() as files:
        success, profile = _training_profile(_rows(files, train / _FILE, blocked, PRIMARY_LINES))
    if not profile[0]:
        return ()

    seen, pool = set(), []
    tokens = stored = represented = 0
    with ExitStack() as files:
        streams = []
        for path in paths:
            with ExitStack() as probe:
                texts = [t for _, (_, t, _, ok) in _rows(probe, path, blocked, PROFILE_LINES) if ok or not success]
                native = _native(texts, profile)
                del texts
            if native:
                streams.append(_sessions(_rows(files, path, blocked, EMIT_LINES),
                                         path.relative_to(train).as_posix(), tok, tagger, success, profile, seen))
        # One valid unique candidate per active source per round, not a flat
        # chain. Per-source encode quotas isolate low-yield sources. Oversized
        # candidates needn't stop later, smaller candidates from fitting.
        while streams and len(pool) < POOL_SESSIONS:
            active = []
            for stream in streams:
                candidate = next(stream, None)
                if candidate is None:
                    continue
                active.append(stream)
                s, n = candidate
                cost = s.ids.nbytes + s.cats.nbytes + len(_provenance(s))
                if (tokens + len(s.ids) > POOL_TOKENS or stored + cost > POOL_BYTES
                        or represented + n > POOL_TEXT_BYTES):
                    continue
                pool.append(s)
                tokens += len(s.ids)
                stored += cost
                represented += n
                if len(pool) == POOL_SESSIONS:
                    break
            streams = active
    return tuple(pool)


def pool_digest(pool) -> str:
    """SHA-256, order-sensitive, length-framed; canonical little-endian IDs."""
    h = hashlib.sha256(b'sr51-native-pool-v1\0')
    for s in pool:
        for field in (_provenance(s), memoryview(s.ids.astype('<u2', copy=False)).cast('B'), memoryview(s.cats)):
            h.update(len(field).to_bytes(8, 'big'))
            h.update(field)
    return h.hexdigest()
