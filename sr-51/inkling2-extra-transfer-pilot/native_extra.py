"""Train-only CPU adapter, NOT integrated into the cfa9542a trainer.

Native tier of sr-34/exp09-b60m-inkling2-groupb-datatools@ea66ba7a,
extra_stream.py: canon_repo_key, _extract_sys_body_span and the native
branch of auto_discover_subsets. No normalizer, weighting, or async packer.
"""
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import re

import numpy as np

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_BOS_STR = "<|begin_of_text|>"
_SYS_HDR_LLAMA = "<|start_header_id|>system<|end_header_id|>\n"
_EOT_STR = "<|eot_id|>"

_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if "\\/" in s:
        s = s.replace("\\/", "/")
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _extract_sys_body_span(txt: str):
    """Return `(body_start, body_end)` for a Llama-style single-newline system turn, or `None`."""
    if not txt:
        return None
    off = len(_BOS_STR) if txt.startswith(_BOS_STR) else 0
    if not txt.startswith(_SYS_HDR_LLAMA, off):
        return None
    b_start = off + len(_SYS_HDR_LLAMA)
    b_end = txt.find(_EOT_STR, b_start, b_start + 32768)
    if b_end <= b_start:
        return None
    return b_start, b_end


def _key(value):
    # Explicit slug metadata only. Never infer an unknown repo from prompt text.
    if not isinstance(value, str) or not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)?', value.strip(), re.ASCII):
        return ''
    return canon_repo_key(value)


def _repo(obj):
    keys = {_key(obj[k]) for k in ('repo', 'repo_key') if obj.get(k) is not None}
    return keys.pop() if len(keys) == 1 else ''


def _checked(path):
    if path.resolve() != path:
        raise ValueError(f'symlink or noncanonical train path: {path}')
    return path


def _rows(path, blocked, limit=None):
    with gzip.open(_checked(path), 'rb') as f:
        for line, raw in enumerate(islice(f, limit), 1):
            obj = json.loads(raw)
            repo = _repo(obj)
            if (not repo or repo in blocked or obj.get('split', 'train') != 'train'
                    or not isinstance(obj.get('text'), str) or not obj['text']):
                continue
            yield line, repo, obj


def _body(text):
    span = _extract_sys_body_span(text)
    return text[slice(*span)] if span else None


def _profile(rows):
    # Same bounded primary profile as sr-34; fail closed if no tool vocabulary.
    success = any(o.get('resolved') in (1, True) for o in rows)
    texts = [o['text'] for o in rows if not success or o.get('resolved') in (1, True)]
    tools = {t for text in texts for t in _TOOL_NAME_RE.findall(text)}
    bodies = Counter(b for text in texts if (b := _body(text)) and len(b) >= 128)
    rates = [sum(marker in t for t in texts) / max(1, len(texts))
             for marker in ('<think>', '<tool_call>')]
    return success, tools, bodies.most_common(1)[0][0] if bodies else None, rates


def _native(texts, tools, body, rates):
    # Projection of auto_discover_subsets' exact-tool Tier 0 admission. Ignore
    # sys_only, OH and bash_json rather than introducing normalization/role gates.
    if not texts or not tools:
        return False
    for marker, rate in zip(('<think>', '<tool_call>'), rates):
        if rate >= .5 and sum(marker in t for t in texts) / len(texts) < .5 * rate:
            return False
    names = [name for text in texts for name in _TOOL_NAME_RE.findall(text)]
    return (bool(names) and sum(t in tools for t in names) >= .8 * len(names)
            and (body is None or sum(_body(t) != body for t in texts) < .3 * len(texts)))


@dataclass
class ExtraSession:
    source: str       # path relative to /data/train
    line: int         # 1-based line in original gzip
    repo: str
    sha256: str       # original rendered UTF-8, before synthetic EOS
    ids: np.ndarray
    cats: np.ndarray


def _sources(train, tagger, heldout_repos):
    # Caller supplies ALL primary holdout repo keys from the frozen split.
    if heldout_repos is None or isinstance(heldout_repos, (str, bytes)):
        raise ValueError('expected holdout repo keys from a completed split')
    blocked = {_key(r) for r in heldout_repos}
    if not blocked or '' in blocked:
        raise ValueError('missing holdout repository metadata')
    if not tagger.enabled:
        raise ValueError('baseline role tagger is disabled')
    train = _checked(train)
    extra = _checked(train / 'extra')
    if not extra.is_dir():
        return
    success, tools, body, rates = _profile([o for _, _, o in _rows(
        train / 'sessions.jsonl.gz', blocked, 96)])
    for sub in sorted(extra.iterdir()):
        if not _checked(sub).is_dir():
            continue
        path = _checked(sub / 'sessions.jsonl.gz')
        if not path.is_file():
            continue
        texts = [o['text'] for _, _, o in _rows(path, blocked, 48) if not success or o.get('resolved') in (1, True)]
        if not _native(texts, tools, body, rates):
            continue
        yield path, blocked, success, tools, body, rates


def _emit(train, tok, tagger, path, blocked, success, tools, body, rates, line_limit=None):
    for line, repo, obj in _rows(path, blocked, line_limit):
        text = obj['text']
        if (success and obj.get('resolved') not in (1, True)) or not _native([text], tools, body, rates):
            continue
        # Keep native BOS and trailing EOT, append exactly the baseline EOS.
        if not text.startswith(_BOS_STR) or not text.endswith(_EOT_STR):
            continue
        raw = text.encode('utf-8')
        ids = tok.encode(text)
        if (not ids or ids[0] != tok.bos_id or max(max(ids), tok.eos_id) > 65535
                or min(min(ids), tok.eos_id) < 0 or tok.eos_id in ids or ids.count(tok.bos_id) != 1
                or b''.join(tok.pb[i] for i in ids) != raw):
            raise ValueError('native extra token byte roundtrip failed')
        ids = np.asarray([*ids, tok.eos_id], dtype=np.int64)
        cats = tagger.tag_session_slice(ids[:-1], 0, len(ids))
        if cats.shape != ids.shape or cats.dtype != np.uint8 or cats.max() > 8 or cats[-1] != 0:
            raise ValueError('baseline role output is not session aligned')
        # Actual assistant tool + argument categories, not `<tool_call>` in system text.
        if not ((cats == 5).any() and ((cats == 6) | (cats == 7)).any()):
            continue
        yield ExtraSession(str(path.relative_to(train)), line, repo, hashlib.sha256(raw).hexdigest(),
                           ids.astype(np.uint16), cats)


def _sessions(train, tok, tagger, heldout_repos):
    for source in _sources(train, tagger, heldout_repos):
        yield from _emit(train, tok, tagger, *source)


def train_extra_sessions(tok, tagger, *, heldout_repos=None, enabled=False):
    """Inside timed training only, after holdout selection. OFF opens nothing."""
    if enabled:
        yield from _sessions(Path('/data/train'), tok, tagger, heldout_repos)
