"""Separate attention and MLP gain initializations on fresh, repo-capped short-call panels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch
import zlib

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R
from nanotb import score

ARMS = [('combined', 2., .5), ('attention', 2., 1.), ('mlp', 1., .5), ('unit', 1., 1.)]


def old_pool(stream):
    # Reconstruct the whole candidate pool, not just repositories giving packed windows.
    old = set(); counts = [0, 0, 0]; sessions = 0
    for line in stream:
        obj = json.loads(line)
        if not obj.get('resolved'):
            continue
        snips = R.extract_snippets_from_session(obj.get('text') or '')
        if not snips:
            continue
        repo = str(obj.get('repo_key') or obj.get('repo') or 'unknown')
        old.add(repo)
        bucket = zlib.crc32(repo.encode()) % 20
        counts[0 if bucket < 14 else 1 if bucket < 17 else 2] += len(snips)
        sessions += 1
        if sessions >= 320 and min(counts[1:]) >= 90:
            return old
    raise RuntimeError('could not reconstruct original pool')


def pack(tok, text, call, span, n=96):
    start = max(0, call[0] - 900)
    snip = text[start:call[1]]
    ids = tok.encode(snip)
    off = np.asarray(tok.token_offsets(snip))
    a, b = span[0] - start, span[1] - start
    keep = max(0, len(ids) - n + 1)
    if keep >= len(ids) or off[keep, 0] > a:
        return None  # full argument must survive left truncation
    mask = score.model_output_mask(snip, off, [(a, b)])
    pos = np.flatnonzero(mask[keep:]) + 1
    if len(pos) < 4:
        return None
    arr = np.full(n, tok.eos_id, dtype=np.int64)
    arr[0] = tok.bos_id; arr[1:1+len(ids)-keep] = ids[keep:]
    return (arr, 1+len(ids)-keep, pos), score.span_bytes(snip, [(a, b)])


