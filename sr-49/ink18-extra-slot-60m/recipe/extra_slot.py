"""Runtime-only extra/a selection, after native-only fit. Never inspects dev.

The model/tagger are supplied by the native recipe. The single outer BOS/EOS
convention follows sr-53/system-body-extra-pack. No fit, raw text, or persistent
selection cache. The parent must only draw bins whose *every* source interval
is in open_allowed_crops(). Equal absolute intervals across stages denote the
same exact bytes; approval is independent of stage, labels and warmup.
"""
from collections import Counter
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np


class ExtraUnavailable(RuntimeError):
    """No safe pool; collectively retain the native-only loader."""


BOS, EOS = '<|begin_of_text|>', '<|end_of_text|>'
SH, EH, EOT = '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>'
USER, ASST = SH + 'user' + EH, SH + 'assistant' + EH
_MAX_LINE = 4 << 20
_MAX_HELD_TOKENS = 16_000_000
_MAX_CROPS = 300_000
_RESOURCE_S = 70.0
_POOL = 'extra_a_pool'


def _canon(value):
    if not isinstance(value, str) or len(value) > 300 or not value.isascii():
        return None
    s = value.strip().lower()
    s = re.sub(r'^(?:https?://(?:www\.)?github\.com/|git@github\.com:)', '', s)
    s = s.rstrip('/').removesuffix('.git')
    m = re.fullmatch(r'([a-z0-9][a-z0-9-]*)[/_]([a-z0-9._-]+)', s)
    if not m:
        return None
    # Match sr49 proxy. Conservative punctuation collisions only exclude data.
    parts = [re.sub('[^a-z0-9]+', '_', x).strip('_') for x in m.groups()]
    if any(x in ('', 'unknown', 'none', 'null', 'missing', 'n_a', 'na', 'undefined', 'placeholder') for x in parts):
        return None
    return '_'.join(parts)


def _repo(row):
    keys = {_canon(row[k]) for k in ('repo_key', 'repo') if k in row}
    return next(iter(keys)) if len(keys) == 1 and None not in keys else None


def _pairs(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError('duplicate_json_key')
    return d


def _row(line):
    try:
        d = json.loads(line, object_pairs_hook=_pairs)
    except (ValueError, UnicodeError, RecursionError):
        return {}
    return d if isinstance(d, dict) else {}


def _prompt(text):
    """Digest the exact first user body, not system template/BOS/repository key."""
    if not isinstance(text, str):
        return None
    a = text.find(ASST)
    if a < 0:
        return None
    u = text.find(USER, 0, a)
    if u < 0 or text.find(USER, u + len(USER), a) >= 0:
        return None
    b = u + len(USER)
    e = text.find(EOT, b, a)
    if e < 0 or not text[b:e].strip() or SH in text[b:e] or text[e + len(EOT):a].strip():
        return None
    try:
        return hashlib.sha256(text[b:e].encode('utf-8')).hexdigest()
    except UnicodeError:
        return None


def _lines(stream, line_cap, deadline=None):
    # Never let gzip.readline() allocate a hostile unbounded JSON line. Drain a
    # rejected oversize row in small chunks and keep the true source index.
    while True:
        line = stream.readline(line_cap + 1)
        if not line:
            return
        if len(line) > line_cap:
            while line and not line.endswith(b'\n'):
                if deadline is not None and time.monotonic() >= deadline:
                    raise ExtraUnavailable('extra_read_timeout')
                line = stream.readline(65536)
            yield None
        else:
            yield line


def _scan_native(path, dest, count):
    # Isolated rank-0 child, overlapped with native fit. Check full JSON, not a
    # regex over its first KiB: order, missing/contradictory aliases, escaped
    # strings and duplicate object keys must not change row alignment.
    try:
        import pyarrow as pa
        stream = io.BufferedReader(pa.input_stream(path, compression='gzip'), buffer_size=1 << 20)
    except ImportError:
        stream = gzip.open(path, 'rb')
    start = time.monotonic()
    n = 0
    with stream, open(dest, 'w', encoding='ascii') as out:
        for n, line in enumerate(_lines(stream, 16 << 20), start=1):
            if n > count:
                raise ExtraUnavailable('native_metadata_count')
            row = _row(line) if line is not None else {}
            out.write(f"{_repo(row) or '-'}\t{_prompt(row.get('text')) or '-'}\n")
    if n != count:
        raise ExtraUnavailable('native_metadata_count')
    Path(dest + '.seconds').write_text(str(time.monotonic() - start))


def _input_path(train_dir, relative):
    path = Path(train_dir).resolve() / relative
    if path.resolve() != path:
        raise ExtraUnavailable('input_path_redirected')
    return path


class StrictNativeScanner:
    def __init__(self, train_dir, expected_n):
        if not _input_path(train_dir, 'extra/a/sessions.jsonl.gz').is_file():
            raise ExtraUnavailable('missing_extra_a')
        source = _input_path(train_dir, 'sessions.jsonl.gz')
        if not source.is_file() or not 0 < expected_n <= 200_000:
            raise ExtraUnavailable('missing_native_metadata')
        self.expected_n = int(expected_n)
        self.started = time.monotonic()
        self.tmp = tempfile.TemporaryDirectory(prefix='extra_a_meta_')
        self.path = Path(self.tmp.name) / 'keys.tsv'
        self.proc = subprocess.Popen([sys.executable, '-IB', str(Path(__file__).resolve()),
                                      str(source), str(self.path), str(self.expected_n)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))

    def collect(self, deadline):
        try:
            rc = self.proc.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.close()
            raise ExtraUnavailable('native_scan_timeout') from None
        if rc:
            raise ExtraUnavailable('native_scan_failed')
        self.elapsed_s = float(Path(str(self.path) + '.seconds').read_text())
        rows = []
        with self.path.open(encoding='ascii') as f:
            for line in f:
                repo, ph = line.rstrip('\n').split('\t')
                rows.append((repo, ph))
        if len(rows) != self.expected_n:
            raise ExtraUnavailable('native_metadata_count')
        return rows

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.tmp.cleanup()


def _spans(n, lengths, end_aligned=False):
    # Same ranges as build_eval_aligned_bins(one_win_per_sess=False); held
    # denylist also covers end-aligned final windows for the one-win variant.
    for t in lengths:
        for lo in range(0, n, max(1, t // 2)):
            hi = min(n, lo + t)
            yield lo, hi
            if hi == n:
                if end_aligned and n > t and n-t != lo:
                    yield n-t, n
                break


def _digest(ids):
    return hashlib.sha256(memoryview(np.asarray(ids, dtype='<u2'))).digest()


def _held_prompt(ids, tagger, ctok):
    if len(ids) > 1_000_000:
        return None
    # Only materialize the prefix through the first assistant, never the whole
    # session. A missing/oversized prompt cannot be replaced with a fallback.
    head = ids[:32768]
    for p in np.flatnonzero(head == tagger.sh_id):
        if tagger._match_role(head, int(p), tagger.asst_ids, tagger.eh_id):
            end = int(p) + 2 + len(tagger.asst_ids)
            try:
                prefix = b''.join(ctok.pb[int(x)] for x in head[:end]).decode('utf-8')
            except (IndexError, UnicodeError):
                return None
            return _prompt(prefix)
    return None


def _pack(text, ctok):
    # Remove at most the existing outer markers; never double-add BOS/EOS or
    # silently repair malformed repeated boundaries. Native fit only (no fit
    # method is called). Use the same system-macro dispatch as ctok.encode.
    if text.startswith(BOS):
        text = text[len(BOS):]
    if text.endswith(EOS):
        text = text[:-len(EOS)]
    if not text or BOS in text or EOS in text:
        return None
    prefix, rest = ctok._split_system(text)
    tail = ctok._enc.encode_to_numpy(rest, allowed_special='all')
    if len(prefix) + len(tail) > 500_000:
        return None
    ids = np.empty(2 + len(prefix) + len(tail), dtype=np.uint16)
    ids[0], ids[-1] = ctok.bos_id, ctok.eos_id
    ids[1:1+len(prefix)] = prefix
    ids[1+len(prefix):-1] = tail
    return ids


def prepare(train_dir, dest, ctok, tagger, native_toks, native_offs, meta, holdout_docs, *,
            crop_lengths, held_source_indices, strict_scanner, native_repos=None,
            max_docs=192, max_rows=20000, max_tokens=8_000_000):
    start = time.monotonic()
    deadline = start + _RESOURCE_S
    source = _input_path(train_dir, 'extra/a/sessions.jsonl.gz')
    if not source.is_file():
        raise ExtraUnavailable('missing_extra_a')
    if not (0 < max_docs <= 192 and 0 < max_rows <= 20000 and 0 < max_tokens <= 8_000_000):
        raise ValueError('invalid extra/a preparation limits')
    lengths = sorted(set(map(int, crop_lengths)))
    if not lengths or len(lengths) > 8 or not all(2 <= t <= 131072 for t in lengths):
        raise ValueError('invalid extra/a crop lengths')
    if not getattr(tagger, 'enabled', False) or not 0 < ctok.vocab_size <= 65536:
        raise ExtraUnavailable('invalid_native_tokenizer_or_tagger')
    held = list(map(int, holdout_docs))
    source_ids = list(map(int, held_source_indices))
    if (not held or len(held) != len(source_ids) or len(set(held)) != len(held)
            or len(set(source_ids)) != len(held) or len(held) > 512):
        raise ExtraUnavailable('unknown_holdout_identity')
    if meta is None or len(meta) != 3 or len(meta[1]) != len(native_offs) or strict_scanner is None:
        raise ExtraUnavailable('missing_native_metadata')
    native = strict_scanner.collect(deadline)
    scan_wait = time.monotonic() - start
    if native_repos is not None and len(native_repos) != len(native):
        raise ExtraUnavailable('native_metadata_count')
    native_prompts = {ph for _, ph in native if ph != '-'}
    native_keys = set()
    for idx, (key, _) in enumerate(native):
        if key == '-' or (native_repos is not None and key != _canon(native_repos[idx])):
            raise ExtraUnavailable('unknown_holdout_identity' if idx in source_ids else 'uncertain_native_repo')
        native_keys.add(key)
    held_prompts, held_hashes = set(), set()
    held_tokens = 0
    for h, src in zip(held, source_ids):
        if not (0 <= h < len(native_offs) and 0 <= src < len(native)):
            raise ExtraUnavailable('unknown_holdout_identity')
        key, ph = native[src]
        lo, hi = map(int, native_offs[h])
        held_tokens += hi-lo
        if not 0 <= lo < hi <= len(native_toks) or held_tokens > _MAX_HELD_TOKENS:
            raise ExtraUnavailable('invalid_held_bounds')
        ids = native_toks[lo:hi]
        if ph == '-' or key != _canon(meta[1][h]) or ph != _held_prompt(ids, tagger, ctok):
            raise ExtraUnavailable('unknown_holdout_identity')
        held_prompts.add(ph)
        for a, b in _spans(len(ids), lengths, end_aligned=True):
            held_hashes.add(_digest(ids[a:b]))
            if len(held_hashes) > _MAX_CROPS or time.monotonic() >= deadline:
                raise ExtraUnavailable('incomplete_held_crop_guard')
    del native
    audit = dict(status='prepared', crop_lengths=lengths, held_docs=len(held), held_prompts=len(held_prompts),
                 native_repos_checked=len(native_keys), native_prompts_checked=len(native_prompts),
                 native_scan_s=round(strict_scanner.elapsed_s, 3), held_crops_checked=len(held_hashes),
                 crop_scope='exact native-token ranges: held and accepted extra only; T//2 stride including truncated tail, also end-aligned held tail',
                 tokenizer_fit='native_only', scanned_rows=0, native_scan_wait_s=round(scan_wait, 3))
    by_repo, rejected, crop_rejected = Counter(), Counter(), Counter()
    prompts, session_ids, extra_hashes = set(), set(), set()
    offsets, allowed = [], []
    total = 0
    stop = 'eof'
    # Directory rename publishes offsets, approved intervals, tokens and cats
    # together. A failed build never makes its partial output openable.
    final = Path(dest) / _POOL
    if final.exists():
        raise RuntimeError('extra/a pool already exists in this private runtime directory')
    tmp = Path(tempfile.mkdtemp(prefix='building_extra_a_', dir=dest))
    try:
        with gzip.open(source, 'rb') as stream, (tmp/'tokens.u16').open('wb') as ft, (tmp/'cats.u8').open('wb') as fc:
            lines = _lines(stream, _MAX_LINE, deadline)
            for _ in range(max_rows):
                if time.monotonic() >= deadline:
                    stop = 'deadline'; break
                try:
                    line = next(lines)
                except StopIteration:
                    break
                audit['scanned_rows'] += 1
                if line is None:
                    rejected['oversize'] += 1; continue
                row = _row(line)
                if type(row.get('resolved')) not in (int, bool) or row['resolved'] != 1:
                    rejected['not_resolved'] += 1; continue
                key, sid, text = _repo(row), row.get('id'), row.get('text')
                if not key or not isinstance(sid, str) or not sid.strip() or len(sid) > 256:
                    rejected['bad_identity'] += 1; continue
                if key in native_keys:
                    rejected['native_repo'] += 1; continue
                if by_repo[key] >= 2 or (not by_repo[key] and len(by_repo) >= 96):
                    rejected['repo_quota'] += 1; continue
                ph = _prompt(text)
                if not ph or ph in native_prompts or ph in prompts or sid in session_ids:
                    rejected['bad_or_duplicate_prompt_or_id'] += 1; continue
                try:
                    ids = _pack(text, ctok)
                except UnicodeError:
                    ids = None
                if ids is None or total + len(ids) > max_tokens:
                    rejected['token_limit_or_bad_boundary'] += 1; continue
                if _held_prompt(ids, tagger, ctok) != ph:
                    rejected['unmatched_encoded_prompt'] += 1; continue
                fresh, scratch = [], set()
                # Union across stages: for the SAME interval the hash/eligibility
                # is identical. Different intervals with identical bytes collide.
                # Bound the temporary interval set even for unusually small T.
                if sum(1 + len(ids) // max(1, t//2) for t in lengths) > _MAX_CROPS:
                    rejected['too_many_crops'] += 1; continue
                for a,b in sorted(set(_spans(len(ids), lengths))):
                    digest = _digest(ids[a:b])
                    if digest in held_hashes:
                        crop_rejected['held'] += 1
                    elif digest in extra_hashes or digest in scratch:
                        crop_rejected['extra'] += 1
                    else:
                        fresh.append((total + a, total + b)); scratch.add(digest)
                if not fresh:
                    rejected['no_unique_crop'] += 1; continue
                if len(fresh) + len(allowed) > _MAX_CROPS or time.monotonic() >= deadline:
                    rejected['setup_limit'] += 1; stop = 'setup_limit'; break
                cats = tagger.tag_session_slice(ids[:-1].astype(np.int64), 0, len(ids))
                if cats.dtype != np.uint8 or cats.shape != ids.shape or np.any(cats > 8):
                    raise ExtraUnavailable('invalid_extra_tags')
                if not np.any((cats == 6) | (cats == 7)):
                    rejected['no_argument_targets'] += 1; continue
                ft.write(memoryview(ids)); fc.write(memoryview(cats))
                allowed.extend(fresh); extra_hashes.update(scratch)
                offsets.append((total, total + len(ids))); total += len(ids)
                by_repo[key] += 1; session_ids.add(sid); prompts.add(ph)
                if len(offsets) == max_docs or total == max_tokens:
                    stop = 'pool_limit'; break
            else:
                stop = 'row_limit'
        if not offsets:
            raise ExtraUnavailable('no_eligible_data')
        np.save(tmp/'offs.npy', np.array(offsets, dtype=np.int64), allow_pickle=False)
        np.save(tmp/'allowed.npy', np.array(allowed, dtype=np.int64), allow_pickle=False)
        tmp.rename(final)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    audit.update(prepared_docs=len(offsets), prepared_tokens=total, prepared_repos=len(by_repo),
                 prepared_crops=len(allowed), rejected=dict(rejected), rejected_crops=dict(crop_rejected),
                 stop=stop, setup_s=round(time.monotonic()-start, 3))
    return audit


def open_pool(dest):
    root = Path(dest) / _POOL
    offs = np.load(root/'offs.npy', mmap_mode='r', allow_pickle=False)
    toks = np.memmap(root/'tokens.u16', mode='r', dtype=np.uint16)
    cats = np.memmap(root/'cats.u8', mode='r', dtype=np.uint8)
    if (offs.ndim != 2 or offs.shape[1] != 2 or len(offs) == 0 or offs[0,0] != 0
            or not np.all(offs[:,1] > offs[:,0]) or not np.array_equal(offs[1:,0], offs[:-1,1])
            or offs[-1,1] != len(toks) or len(cats) != len(toks)):
        raise RuntimeError('invalid prepared extra/a pool')
    return toks, cats, offs


def open_allowed_crops(dest):
    a = np.load(Path(dest)/_POOL/'allowed.npy', mmap_mode='r', allow_pickle=False)
    if a.ndim != 2 or a.shape[1] != 2 or not 0 < len(a) <= _MAX_CROPS:
        raise RuntimeError('invalid extra/a allowed ranges')
    return {(int(lo), int(hi)) for lo, hi in a}


if __name__ == '__main__':
    _scan_native(sys.argv[1], sys.argv[2], int(sys.argv[3]))
