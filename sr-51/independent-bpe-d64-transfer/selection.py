"""Freeze a TRAIN-only panel from repository metadata, without consulting outcomes."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = Path('/data/train')
KEY = b'sr51-independent-bpe-d64-transfer-v1'
N_HELD = 48
# Exact file copied from c5811264:sr-51/inkling2-unloop-nextt-ablation/panel.json
PREVIOUS_SHA = 'aa7c4cb94e186ad412da7df423f50ef55c1555bb07dd5746444707316f54ff7e'
FIT_SHA = 'f866c0aea13de0a685887c71492cbe1501aa45e76dff0b2e88adbd6cf9e57bf6'
OFFSETS_SHA = 'b651c2d3e7eb28bc0db9b3af59ae0315c3e6358628df7a595fc987688001018b'


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _ids(ids, n=None):
    ids = list(ids)
    if (any(type(i) is not int or i < 0 or (n is not None and i >= n) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('duplicate, invalid or out-of-range TRAIN row indices')
    return ids


def _offsets(data_dir):
    raw = (Path(data_dir) / 'offsets.npy').read_bytes()
    if _sha(raw) != OFFSETS_SHA:
        raise ValueError('TRAIN offsets changed')
    return np.load(io.BytesIO(raw), allow_pickle=False)


def fit_ids(data_dir=TRAIN):
    """Original ordered U0 fit rows; verify by reproducing its exact offsets.npy."""
    offsets = _offsets(data_dir)
    ids = _ids(json.loads((HERE / 'fit-ids.json').read_bytes())['ids'], len(offsets))
    buf = io.BytesIO()
    np.save(buf, offsets[ids], allow_pickle=False)
    if len(ids) != 1024 or _sha(buf.getvalue()) != FIT_SHA:
        raise ValueError('fit indices do not reproduce original fitting offsets')
    return ids


# The distributed sessions schema puts repo_key ahead of text. Anchor the match
# at the top level and consume whole JSON strings, not substrings of values.
_STRING = rb'"(?:[^"\\\x00-\x1f]|\\.)*"'
_SCALAR = rb'(?:' + _STRING + rb'|true|false|null|-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
_MEMBER = re.compile(rb'\s*(' + _STRING + rb')\s*:\s*(' + _SCALAR + rb')\s*([,}])')


def _repo_key(line):
    pos = re.match(rb'\s*\{', line)
    if pos:
        off = pos.end()
        # Limit regex work. Nonstandard member order/escaping or metadata
        # wider than the limit falls back to the ordinary JSON parser.
        while m := _MEMBER.match(line, off, min(len(line), 8192)):
            if m[1] == b'"repo_key"' or (b'\\' in m[1] and json.loads(m[1]) == 'repo_key'):
                key = json.loads(m[2]); break
            if m[3] != b',':
                raise ValueError('missing repo_key')
            off = m.end()
        else:
            key = json.loads(line).get('repo_key')
    else:
        raise ValueError('expected JSON object')
    if not isinstance(key, str) or not key.strip():
        raise ValueError('missing or invalid repo_key')
    return key


def select(keys, fit, legacy, prior, size=N_HELD):
    """Pure metadata selection. Singleton means one occurrence in *all* TRAIN."""
    if type(size) is not int or size <= 0 or any(not isinstance(k, str) or not k.strip() for k in keys):
        raise ValueError('invalid panel size or repo key')
    counts = Counter(keys)
    blocked = {keys[i] for group in (fit, legacy, prior) for i in _ids(group, len(keys))}
    eligible = [i for i,k in enumerate(keys) if counts[k] == 1 and k not in blocked]
    if len(eligible) < size:
        raise ValueError('not enough disjoint singleton repositories')
    def rank(i):
        return hashlib.blake2b(keys[i].encode('utf-8'), key=KEY, digest_size=32).digest(), keys[i]
    ids = sorted(eligible, key=rank)[:size]
    return dict(ids=ids, repo_keys=[keys[i] for i in ids], rank_hex=[rank(i)[0].hex() for i in ids],
                eligible_singletons=len(eligible), train_docs=len(keys), train_repos=len(counts),
                global_singletons=sum(n == 1 for n in counts.values()), excluded_repos=len(blocked))


def _scan(keep, data_dir):
    keys, texts = [], {}
    with gzip.open(Path(data_dir) / 'sessions.jsonl.gz', 'rb') as f:
        for i, line in enumerate(f):
            keys.append(_repo_key(line))
            if i in keep:
                r = json.loads(line)
                if not isinstance(r['text'], str) or r['repo_key'] != keys[-1]:
                    raise ValueError(f'inconsistent selected TRAIN session {i}')
                texts[i] = r['text']
    return keys, texts


def _build(keep, data_dir):
    previous = (HERE / 'previous-panel.json').read_bytes()
    if _sha(previous) != PREVIOUS_SHA:
        raise ValueError('previous panel source changed')
    p = json.loads(previous)
    fit = fit_ids(data_dir)
    keys, texts = _scan(keep, data_dir)
    if (len(keys) != p['train_docs'] or len({keys[i] for i in fit}) != p['fit_repos']
            or [keys[i] for i in p['eval_ids']] != p['repo_keys']):
        raise ValueError('TRAIN metadata disagrees with historical panel audit')
    doc = select(keys, fit, p['legacy_ids'], p['eval_ids'])
    doc.update(rule='Global exact repo_key singletons outside all fit, legacy and U panel repositories; ascending (keyed BLAKE2b-256(repo_key UTF-8), repo_key).',
               key=KEY.decode(), offsets_sha256=OFFSETS_SHA, fit_offsets_sha256=FIT_SHA,
               previous_panel_sha256=PREVIOUS_SHA, fit_docs=len(fit), fit_repos=p['fit_repos'],
               prior_panel_docs=len(p['eval_ids']), legacy_panel_docs=len(p['legacy_ids']))
    return doc, texts


def verify_panel(data_dir=TRAIN):
    """Verify the full repo-key audit; return manifest and raw session texts in rank order."""
    pinned = json.loads((HERE / 'panel.json').read_bytes())
    chosen = _ids(pinned['ids'])
    if len(chosen) != N_HELD:
        raise ValueError('wrong frozen panel size')
    doc, texts = _build(set(chosen), data_dir)
    if doc != pinned:
        raise ValueError('panel differs from metadata-only freeze')
    return doc, [texts[i] for i in chosen]


def _rows(name, ids, data_dir):
    want = set(_ids(ids))
    if not want:
        return
    with gzip.open(Path(data_dir) / name, 'rb') as f:
        for i,line in enumerate(f):
            if i in want:
                want.remove(i)
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f'{name} row {i} is not an object')
                yield i, row
                if not want:
                    return
    raise ValueError(f'{name}: missing {len(want)} requested rows')


def load_sessions(ids, data_dir=TRAIN):
    """Read only selected session objects, once, in corpus order."""
    yield from _rows('sessions.jsonl.gz', ids, data_dir)


def load_aligned(ids, data_dir=TRAIN):
    """Stream selected paired rows by index. Detect shifts via explicit identities."""
    ids = _ids(ids)
    sessions, traces = load_sessions(ids, data_dir), _rows('traces.jsonl.gz', ids, data_dir)
    for (i,s),(j,t) in zip(sessions, traces, strict=True):
        if (i != j or t.get('split', 'train') != 'train' or
                any(not isinstance(s.get(k), str) or not s[k].strip() or t.get(k) != s[k]
                    for k in ('id', 'instance_id', 'repo_key'))):
            raise ValueError(f'misaligned TRAIN session and trace at row {i}')
        yield i,s,t


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--select-only', required=True, action='store_true')
    ap.parse_args()
    manifest, _ = _build(set(), TRAIN)
    path = HERE / 'panel.json'
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError('refusing to replace mismatched frozen manifest')
    else:
        with path.open('x') as f:
            json.dump(manifest, f, indent=2); f.write('\n')
    print(f"PANEL_OK docs={manifest['train_docs']} eligible={manifest['eligible_singletons']} held={len(manifest['ids'])} sha256={_sha(path.read_bytes())}")
