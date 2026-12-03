"""Proven data, tokenizer, pretagging, bin-packing, MTP, and WSD utilities for exp06."""
import os
import argparse
import collections
import glob
import hashlib
import heapq
import json
import math
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]



# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, re, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
max_rows = int(sys.argv[4]) if len(sys.argv) > 4 else 0
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(16777216)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with open(file_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            buf = fp.read(4194304)
            if not buf:
                tail = dec.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = dec.decompress(buf)
                if out:
                    yield out
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    buf = b""

first_line = bytearray()
for u in iter_chunks(path):
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

if not first_line:
    sys.exit(2)

t_idx = first_line.find(b'"text":')
if t_idx < 0:
    t_idx = first_line.find(b'"messages":')
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 2048) else first_line[:2048])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 2048)
)

rows = []
def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    ml = re_lang.search(hdr)
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lg = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ml else ""
    sc = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lg}\t{sc}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
        if max_rows > 0 and len(rows) >= max_rows:
            break
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        clen = len(chunk)
        while pos < clen:
            if max_rows > 0 and len(rows) >= max_rows:
                break
            if need_hdr:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 2048:
                        need_hdr = False
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
    if hdr_buf and (max_rows <= 0 or len(rows) < max_rows):
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    for chunk in iter_chunks(path):
        if max_rows > 0 and len(rows) >= max_rows:
            break
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        while True:
            if max_rows > 0 and len(rows) >= max_rows:
                break
            nl = chunk.find(b"\n", pos)
            if nl < 0:
                line_buf.extend(chunk[pos:])
                break
            line_buf.extend(chunk[pos:nl])
            if line_buf:
                d = json.loads(line_buf)
                rv = d.get("resolved")
                rvi = -1 if rv is None else int(bool(rv))
                rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
                ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
                lg = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
                sc = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\t{sc}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf and (max_rows <= 0 or len(rows) < max_rows):
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lg = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
        sc = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\t{sc}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""

class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 150.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = self._find_source()
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [
                    sys.executable, "-I", "-c", _META_WORKER_CODE,
                    path, self._tmp_path, str(self.timeout_s), str(self.expected_n),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def is_done(self) -> bool:
        if self._proc is None:
            return True
        return self._proc.poll() is not None

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def join(self):
        if self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        try:
            rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                self.error = f"timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
            langs = [""] * self.expected_n
            srcs = [""] * self.expected_n
            n_read = 0
            with open(self._tmp_path, "r", encoding="utf-8") as f:
                for line in f:
                    if n_read >= self.expected_n:
                        n_read += 1
                        break
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        try:
                            res_arr[n_read] = int(parts[0])
                        except ValueError:
                            res_arr[n_read] = -1
                        repos[n_read] = parts[1]
                        insts[n_read] = parts[2]
                        if len(parts) >= 4:
                            langs[n_read] = parts[3]
                        if len(parts) >= 5:
                            srcs[n_read] = parts[4]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs, srcs)
            return self.result, time.perf_counter() - self._t0, None
        except Exception as exc:
            self.error = str(exc)
            return None, time.perf_counter() - self._t0, self.error
        finally:
            self.elapsed_s = time.perf_counter() - self._t0
            self._proc = None
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass

    def stop(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass


# ----------------------------------------------------------------------- runtime-adaptive CopyTikTok fitting & retok
def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class SourceDecoder:
    """Fast byte-exact decoder for the source tokens.bin + tokenizer.json (100% dataset-agnostic)."""

    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(
            max(vocab.values()) if vocab else 0,
            max(spec_b.keys()) if spec_b else 0,
        )
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        # Group D packed-byte Arrow gather (sr-54/decoder-corpus@f4d73f6b, 3.72x bit-exact decode speedup)
        self._pa_table = None
        self._pa = None
        self._pc = None
        self._pa_refs = None
        try:
            from itertools import accumulate
            import pyarrow as _pa
            import pyarrow.compute as _pc
            _offs = np.fromiter(accumulate(map(len, pb), initial=0), dtype=np.int64)
            _blob = b"".join(pb)
            self._pa_refs = (_offs, _blob)
            self._pa_table = _pa.Array.from_buffers(
                _pa.large_binary(), len(pb), [None, _pa.py_buffer(_offs), _pa.py_buffer(_blob)]
            )
            self._pa = _pa
            self._pc = _pc
        except Exception:
            self._pa_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._pa_table is not None:
            _pa = self._pa
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            keys = _pa.Array.from_buffers(_pa.uint32(), len(idx), [None, _pa.py_buffer(idx)])
            values = self._pc.take(self._pa_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            if end == 0 or data is None:
                return "", has_bos, has_eos
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_RE_MOUNT_SUBDIR_STR = re.compile(
    r"(?:^|[\s\"'=`(])/(?:home/[^/\s\"']+/|[A-Za-z0-9_.\-]{2,32}/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
_OS_SKIP_DIRS = frozenset({
    "tmp", "var", "usr", "bin", "sbin", "etc", "opt", "lib", "lib64", "dev", "proc",
    "sys", "run", "boot", "mnt", "media", "srv", "root", "venv", "conda",
    "local", "share", "include", "cache", "site-packages", "dist-packages", "node_modules",
})


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header (100% dataset-agnostic)."""
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_MOUNT_SUBDIR_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in _OS_SKIP_DIRS:
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    compress_system_body: bool = False,
    extra_dir: str = "",
    max_system_bodies: int = 12,
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY.

    Pass 1 accepts <=1 slice per unique path-extracted repo hash; rejected duplicates go into `overflow`
    so remaining budget up to `max_mb` fills with zero extra decoding. Samples 95% post-system contiguous
    `slice_toks` slices (5% prefixes) plus up to `tc_frac` raw `<tool_call>` spans.
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif k_i % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
            else:
                sys_end = 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = _extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append(s)

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans = []
    tc_bytes = 0
    if tc_budget > 0:
        for s in texts:
            pos_tc = 0
            while tc_bytes < tc_budget:
                p0 = s.find("<tool_call>", pos_tc)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                span = s[p0:p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[:min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    bodies = []
    if compress_system_body:
        _bos_pfx = "<|begin_of_text|>"
        _eot_mark = "<|eot_id|>"
        _max_b = max(1, int(max_system_bodies))

        def _extract_sys_body(text: str):
            st0 = len(_bos_pfx) if text.startswith(_bos_pfx) else 0
            if not text.startswith(M.SYSTEM_HEADER, st0):
                return None
            b0 = st0 + len(M.SYSTEM_HEADER)
            b1 = text.find(_eot_mark, b0, b0 + 32780)
            if b1 < 0:
                return None
            body = text[b0:b1]
            if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                return body
            return None

        primary_counts = collections.Counter()
        if src_dec.eot_id is not None:
            for idx in cand_idxs[:256]:
                lo_s, hi_s = int(src_offs[idx, 0]), int(src_offs[idx, 1])
                ends = np.flatnonzero(src_toks[lo_s:min(hi_s, lo_s + 16384)] == src_dec.eot_id)
                if len(ends):
                    pref, _, _ = src_dec.decode_body(src_toks, lo_s, lo_s + int(ends[0]))
                    st0 = len(_bos_pfx) if pref.startswith(_bos_pfx) else 0
                    if pref.startswith(M.SYSTEM_HEADER, st0):
                        body = pref[st0 + len(M.SYSTEM_HEADER):]
                        if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                            primary_counts[body] += 1
        # Primary `/data/train` system bodies ALWAYS come first so `extra_stream._extract_sys_prefix` stays exact
        bodies = [body for body, n in primary_counts.most_common(min(4, _max_b)) if n >= 4]
        seen_bodies = set(bodies)

        # Runtime-discovered `/data/train/extra/*` system bodies (`README.md §1.2`: zero hardcoded subset names)
        if extra_dir and os.path.isdir(extra_dir) and len(bodies) < _max_b:
            import gzip as _gzip

            extra_counts = collections.Counter()
            try:
                sub_names = sorted(os.listdir(extra_dir))
            except OSError:
                sub_names = []
            for sub in sub_names:
                if sub.startswith("."):
                    continue
                sub_p = os.path.join(extra_dir, sub)
                if not os.path.isdir(sub_p):
                    continue
                gz_path = None
                try:
                    for fn in sorted(os.listdir(sub_p)):
                        if fn.endswith(".jsonl.gz") and os.path.isfile(os.path.join(sub_p, fn)):
                            gz_path = os.path.join(sub_p, fn)
                            break
                except OSError:
                    continue
                if gz_path is None:
                    continue
                try:
                    with _gzip.open(gz_path, "rb") as fh:
                        for _ in range(16):
                            ln = fh.readline()
                            if not ln:
                                break
                            try:
                                obj = json.loads(ln)
                            except Exception:
                                continue
                            txt = obj.get("text") if isinstance(obj, dict) else None
                            if isinstance(txt, str) and txt:
                                b_ex = _extract_sys_body(txt)
                                if b_ex is not None:
                                    extra_counts[b_ex] += 1
                except Exception:
                    continue
            for body, n in extra_counts.most_common(_max_b):
                if n >= 4 and body not in seen_bodies and len(bodies) < _max_b:
                    bodies.append(body)
                    seen_bodies.add(body)

    body_set = set(bodies)
    chunks = []
    for s in texts:
        sc = s
        if body_set:
            st0 = len("<|begin_of_text|>") if sc.startswith("<|begin_of_text|>") else 0
            if sc.startswith(M.SYSTEM_HEADER, st0):
                b0 = st0 + len(M.SYSTEM_HEADER)
                b1 = sc.find("<|eot_id|>", b0, b0 + 32780)
                if b1 >= 0 and sc[b0:b1] in body_set:
                    sc = sc[b1:]
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
        system_bodies=system_bodies,
    )

    verify_texts = list(texts[:min(8, len(texts))])
    for b_v in bodies:
        verify_texts.append(f"<|begin_of_text|>{M.SYSTEM_HEADER}{b_v}<|eot_id|>hello")
        verify_texts.append(f"{M.SYSTEM_HEADER}{b_v}<|eot_id|>world")
    for s in verify_texts:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _has_large_ram_for_shm(min_ram_bytes: int = (64 << 30)) -> bool:
    """Guard `/dev/shm` usage against cgroup memory caps even when tmpfs reports host free space."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    avail_b = int(ln.split()[1]) * 1024
                    if avail_b < min_ram_bytes:
                        return False
                    break
    except OSError:
        pass
    for cg_p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            if os.path.isfile(cg_p):
                raw = open(cg_p, "r", encoding="utf-8").read().strip()
                if raw and raw != "max":
                    lim_b = int(raw)
                    if 0 < lim_b < (1 << 60) and lim_b < min_ram_bytes:
                        return False
        except (OSError, ValueError):
            pass
    return True


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    cands = ("/dev/shm", tempfile.gettempdir(), fallback_parent) if _has_large_ram_for_shm(max(64 << 30, need * 2)) else (tempfile.gettempdir(), fallback_parent)
    for base in cands:
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_total, 24)
            cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            ctok.encode_batch(cal_texts, num_threads=threads_per_rank)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
            if est_wall_s <= args.retok_max_s:
                n_use = n_total
            else:
                frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                n_use = min(n_total, max(1, int(round(n_total * frac))))
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
        meta = [tmp_dir, int(n_use), float(cal_mb_s)]
    else:
        meta = [None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )

    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    with open(shard_path, "wb") as f_sh:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos:pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                parts.append(arr)
                my_lens.append(n_i)
            if parts:
                f_sh.write(np.concatenate(parts).tobytes())

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_path = os.path.join(tmp_dir, "merged.u16")

    if rank == 0:
        with open(merged_path, "wb") as f_m:
            f_m.truncate(total_toks * 2)
    if use_ddp:
        dist.barrier()

    byte_off = sum(shard_toks[:rank]) * 2
    if shard_toks[rank] > 0:
        fd_out = os.open(merged_path, os.O_WRONLY)
        try:
            with open(shard_path, "rb") as f_in:
                cur_off = byte_off
                while True:
                    buf = f_in.read(16 << 20)
                    if not buf:
                        break
                    os.pwrite(fd_out, buf, cur_off)
                    cur_off += len(buf)
        finally:
            os.close(fd_out)
    try:
        os.unlink(shard_path)
    except OSError:
        pass

    if use_ddp:
        dist.barrier()

    flat_lens = np.concatenate([np.asarray(ls, dtype=np.int64) for ls in all_lens if ls])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    new_toks = np.memmap(merged_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    elapsed = time.perf_counter() - t0
    return new_toks, new_offs, doc_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(elapsed, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 2),
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
    }


# --------- exact 10-category escape-aware prequential + hindsight copy-source + IBD-Mask tagger (`merged_cats.u8`)
from atomic_tagger import AtomicThinkMixin as _AtomicThinkMixin


def build_surface_owner_luts(tok: M.CopyTikTok, canon_lut: np.ndarray):
    """Builds 4-channel deterministic morphological owner LUTs (`[4, V]` int32 + `[4, V]` bool active mask)
    strictly from the `/data/train`-fitted CopyTikTok vocabulary (`0` dev access, bit-exact compile-away folding):
      - ch 0 (`[0 : D/2]`):     token-private (`owner[v] = v`)
      - ch 1 (`[D/2 : 3D/4]`):  canonical stem owner (escaped/gutter canonicalized + lowercase/stripped stem)
      - ch 2 (`[3D/4 : 7D/8]`): digit-masked 3-char prefix owner
      - ch 3 (`[7D/8 : D]`):    digit-masked 3-char suffix owner
    """
    V = int(tok.vocab_size)
    pb = tok.pb
    owners = np.empty((4, V), dtype=np.int32)
    owners[0] = np.arange(V, dtype=np.int32)

    stem_first = {}
    pre3_first = {}
    suf3_first = {}

    def _mask_digits(s: str) -> str:
        out = []
        for ch in s:
            out.append("0" if ("0" <= ch <= "9") else ch)
        return "".join(out)

    sys_body_ids = set(getattr(tok, "system_bodies", {}).values())
    for v in range(V):
        if v in sys_body_ids:
            owners[1, v] = v
            owners[2, v] = v
            owners[3, v] = v
            continue
        c_v = int(canon_lut[v]) if (canon_lut is not None and v < len(canon_lut)) else v
        raw_b = pb[c_v] if c_v < len(pb) else b""
        try:
            s = raw_b.decode("utf-8", errors="ignore")
        except Exception:
            s = ""
        st = s.strip(" \t\r\n_\"'").lower()
        if len(st) >= 2:
            st_key = _mask_digits(st)
            owners[1, v] = stem_first.setdefault(st_key, v)
        else:
            owners[1, v] = min(v, c_v)

        al = _mask_digits(s.lstrip(" \t\r\n").lower())
        if len(al) >= 3:
            owners[2, v] = pre3_first.setdefault(al[:3], v)
        else:
            owners[2, v] = v

        ar = _mask_digits(s.rstrip(" \t\r\n").lower())
        if len(ar) >= 3:
            owners[3, v] = suf3_first.setdefault(ar[-3:], v)
        else:
            owners[3, v] = v

    for c in range(1, 4):
        owners[c] = owners[c, owners[c]]
    ar_v = np.arange(V, dtype=np.int32)[None, :]
    is_owner = (owners == ar_v)
    return owners, is_owner


class _BaseToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9/10-category classifier operating on CopyTikTok uint16 slices.

    Categories (`0..9`):
      0: `tool_dead`  (<tool_response> tokens never reused in later tool_args, first-occurrence lines)
      1: `sys`        (system header/prompt)
      2: `user`       (user prompt)
      3: `think_dead` (<think> tokens never reused in later tool_args)
      4: `reply`      (assistant natural-language reply outside <think>/<tool_call>)
      5: `tc_shell`   (<tool_call> JSON envelope outside arguments payload)
      6: `args_synth` (novel tool_args token whose 2-gram was NOT seen earlier raw or RFC-8259-escaped)
      7: `args_copy`  (copied tool_args token whose 2-gram WAS seen earlier raw or RFC-8259-escaped)
      8: `copy_src`   (<tool_response> or <think> antecedent token matched by a strictly later tool_args 2-gram)
      9: `dup_resp`   (intra-session duplicate `<tool_response>` lines >= 24B, occurrences #2+, when `ibd_mask=True`)
    """

    def __init__(self, tok: M.CopyTikTok, ibd_mask: bool = False):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.ibd_mask = bool(ibd_mask)
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True

    def tag_session_slice(
        self,
        ids_no_eos: np.ndarray,
        c_lo: int,
        c_hi: int,
        demote_empty_args: bool = False,
        empty_arg_cat: int = 20,
    ) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[:len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    arg_spans = []
                    empty_arg_spans = []
                    for m in ARGS_B.finditer(b_raw, pos):
                        inner = m.group(1)[1:-1].strip()
                        if inner or not demote_empty_args:
                            arg_spans.append((m.start(1), m.end(1)))
                        else:
                            empty_arg_spans.append((m.start(1), m.end(1)))
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = 6
                    if empty_arg_spans:
                        es_arr = np.array([x[0] for x in empty_arg_spans], dtype=np.int64)
                        ee_arr = np.array([x[1] for x in empty_arg_spans], dtype=np.int64)
                        je = np.searchsorted(es_arr, last_b, side="right") - 1
                        is_empty = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                        body_cat[is_empty] = int(empty_arg_cat)

                full_cat[c_start:q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        # Collision-free transducer-canonicalized prequential split (6 vs 7) + hindsight copy-source tag (8):
        # `canon_lut` maps single/double-escaped JSON tokens -> raw AND `cat -n` gutters (`\n    43\t`) -> `\n`,
        # matching `<tool_args>` lines copied from `cat -n` `<tool_response>` outputs in ONE exact `searchsorted` pass.
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


class ToolArgsTokenTagger(_AtomicThinkMixin, _BaseToolArgsTokenTagger):
    """Bit-exact sr-56 AtomicThinkMixin 1.89x fast-path tagger + optional IBD-Mask (cat=9 dup `<tool_response>` lines)."""

    def __init__(self, tok: M.CopyTikTok, ibd_mask: bool = False):
        _BaseToolArgsTokenTagger.__init__(self, tok, ibd_mask=ibd_mask)
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf = tok.token_to_id("\n")
        self.slow = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)
        self.has_nl = np.array([b"\n" in p for p in tok.pb], dtype=bool)

    def tag_session_slice(
        self,
        ids_no_eos: np.ndarray,
        c_lo: int,
        c_hi: int,
        demote_empty_args: bool = False,
        empty_arg_cat: int = 20,
    ) -> np.ndarray:
        cats = super().tag_session_slice(
            ids_no_eos,
            c_lo,
            c_hi,
            demote_empty_args=demote_empty_args,
            empty_arg_cat=empty_arg_cat,
        )
        if not self.ibd_mask or len(cats) == 0:
            return cats
        # Mark intra-session duplicate `<tool_response>` lines (>= 24 bytes, occurrences #2+) as cat=9.
        # Only touches cat==0 (`tool_dead`), preserving occurrence #1 AND `copy_src` (cat==8) untouched!
        n_ids = len(ids_no_eos)
        if c_lo != 0 or c_hi < n_ids:
            return cats
        # Fast newline-jump IBD-Mask: only visits line boundaries inside `<tool_response>` (cat in {0, 8}).
        c_view = cats[:n_ids]
        resp_mask = (c_view == 0) | (c_view == 8)
        if not resp_mask.any():
            return cats
        nl_mask = self.has_nl[ids_no_eos]
        # Line boundaries occur at newline tokens or transitions out of `<tool_response>`
        pb = self.pb
        seen_lines = set()
        # Find contiguous runs of resp_mask
        rm_pad = np.empty(n_ids + 2, dtype=np.bool_)
        rm_pad[0] = False
        rm_pad[1:-1] = resp_mask
        rm_pad[-1] = False
        starts = np.flatnonzero((~rm_pad[:-1]) & rm_pad[1:])
        ends = np.flatnonzero(rm_pad[:-1] & (~rm_pad[1:]))
        ids_u16 = np.asarray(ids_no_eos, dtype=np.uint16)
        for r0, r1 in zip(starts.tolist(), ends.tolist()):
            if r1 - r0 < 6:
                continue
            nl_pos = np.flatnonzero(nl_mask[r0:r1])
            cur = r0
            for rel_p in nl_pos.tolist():
                p = r0 + rel_p
                if p - cur >= 5:
                    lb = ids_u16[cur:p].tobytes()
                    if lb in seen_lines:
                        sub = c_view[cur:p + 1]
                        sub[sub == 0] = 9
                    else:
                        seen_lines.add(lb)
                cur = p + 1
            if r1 - cur >= 5:
                lb = ids_u16[cur:r1].tobytes()
                if lb in seen_lines:
                    sub = c_view[cur:r1]
                    sub[sub == 0] = 9
                else:
                    seen_lines.add(lb)
        return cats


def pretag_corpus_parallel(
    toks: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Tags all sessions in `toks` ONCE across all `world` ranks in parallel before `clock.init()`,
    writing `merged_cats.u8` (`1 byte/tok`, bit-exact to per-step `tag_session_slice`).
    """
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    if rank == 0:
        with open(cats_path, "wb") as f_c:
            f_c.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    if d1 > d0 and total_toks > 0:
        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            buf_parts = []
            buf_start = int(offs[d0, 0])
            buf_bytes = 0
            for s_idx in range(d0, d1):
                slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                L = shi - slo
                if L <= 0:
                    continue
                has_eos = int(toks[shi - 1]) == eos_id
                ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, L)
                buf_parts.append(c_arr)
                buf_bytes += L
                if buf_bytes >= (8 << 20):
                    raw_b = np.concatenate(buf_parts).tobytes()
                    os.pwrite(fd_out, raw_b, buf_start)
                    buf_start += len(raw_b)
                    buf_parts.clear()
                    buf_bytes = 0
            if buf_parts:
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
        finally:
            os.close(fd_out)

    if use_ddp:
        dist.barrier()
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    return cats_mmap, round(time.perf_counter() - t0, 2)


def load_source_tokens(split_dir: str):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    return toks, off


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    """10-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(10, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=10)[:10]
    tot = max(1, int(counts.sum()))
    args_cnt = int(counts[6] + counts[7])
    w_tc_shell, w_reply, anneal_min = args.w_tc_shell, args.w_reply, args.anneal_min
    if args_cnt / tot < 0.002:
        if counts[5] > 0:
            w_tc_shell = args.w_args
        if counts[4] > 0:
            w_reply = args.w_args
        if args_cnt == 0:
            anneal_min = 1.0
    return counts, w_tc_shell, w_reply, anneal_min


# ---------------------- Within-Repo PPS + Golden-Ratio Epoch Resampler + Unseen Holdout Split + 1-Win Serpentine FFD
def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    sh_positions = np.flatnonzero(head == tagger.sh_id)
    for p in sh_positions:
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def compute_prompt_hashes_and_shards(toks, offs: np.ndarray, tagger, n_shards: int, seed: int):
    """Computes 64-bit prompt hashes, session hashes, and antithetic shard assignments."""
    n = len(offs)
    if n == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0, 1
    eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
    prompt_hashes = np.empty(n, dtype=np.uint64)
    sess_hashes = np.empty(n, dtype=np.uint64)
    by_prompt = collections.defaultdict(list)
    for s in range(n):
        slo, shi = int(offs[s, 0]), int(offs[s, 1])
        head = np.asarray(toks[slo:min(shi, slo + 4096)])
        end_u = _find_first_asst_pos(head, tagger)
        if end_u < 0 and shi - slo > 4096:
            head = np.asarray(toks[slo:min(shi, slo + 32768)])
            end_u = _find_first_asst_pos(head, tagger)
        if end_u <= 0:
            if eot_id is not None:
                eots = np.flatnonzero(head == eot_id)
                end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
            else:
                end_u = min(len(head), 512)
        ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
        sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
        sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
        prompt_hashes[s] = np.uint64(ph)
        sess_hashes[s] = np.uint64(sh)
        by_prompt[ph].append(s)

    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return prompt_hashes, sess_hashes, np.zeros(n, dtype=np.int32), len(by_prompt), 1

    rng = np.random.default_rng((seed, 314159))
    shard_of = np.zeros(n, dtype=np.int32)
    for ph in sorted(by_prompt.keys()):
        grp = by_prompt[ph]
        k = len(grp)
        if k > 1:
            grp = list(grp)
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return prompt_hashes, sess_hashes, shard_of, len(by_prompt), eff_shards


def pick_unseen_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_holdout: int,
    seed: int,
    seq_len: int,
    prefer_resolved: bool = True,
):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`.
    When `prefer_resolved=True` and `resolved` metadata is present, prioritizes `resolved==1` singleton repos
    stratified to match `/data/train`'s `resolved==1` `(language, task_source)` distribution."""
    n = len(offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))

    chosen = []
    chosen_set = set()
    if meta is not None:
        res_arr, repos, _ = meta[:3]
        langs = meta[3] if len(meta) >= 5 else [""] * n
        srcs = meta[4] if len(meta) >= 5 else [""] * n
        rc = collections.Counter(r for r in repos if r)
        all_sing = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
        if prefer_resolved and np.any(res_arr == 1):
            res1_sing = [i for i in all_sing if int(res_arr[i]) == 1]
            # Stratify res=1 singletons by (lang, src) matching /data/train res=1 doc shares
            has_strata = any(bool(langs[i] or srcs[i]) for i in res1_sing)
            if has_strata and len(res1_sing) >= k_holdout:
                tot_by_g = collections.Counter(
                    (langs[i], srcs[i]) for i in range(n) if int(res_arr[i]) == 1
                )
                tot_res1 = max(1, sum(tot_by_g.values()))
                by_g = collections.defaultdict(list)
                for i in res1_sing:
                    by_g[(langs[i], srcs[i])].append(i)
                for g in by_g:
                    rng.shuffle(by_g[g])
                # Largest-remainder allocation proportional to res=1 distribution
                quotas = {}
                rems = []
                for g, pool in by_g.items():
                    exact = k_holdout * (tot_by_g.get(g, 0) / tot_res1)
                    q = min(len(pool), int(math.floor(exact)))
                    quotas[g] = q
                    rems.append((exact - q, g))
                rem_k = k_holdout - sum(quotas.values())
                rems.sort(key=lambda x: (-x[0], x[1]))
                for _, g in rems:
                    if rem_k <= 0:
                        break
                    if quotas[g] < len(by_g[g]):
                        quotas[g] += 1
                        rem_k -= 1
                for g in sorted(by_g.keys()):
                    take = by_g[g][:quotas[g]]
                    chosen.extend(take)
                    chosen_set.update(take)
            elif res1_sing:
                rng.shuffle(res1_sing)
                take = res1_sing[:k_holdout]
                chosen.extend(take)
                chosen_set.update(take)
        if len(chosen) < k_holdout:
            rem_sing = [i for i in all_sing if i not in chosen_set]
            rng.shuffle(rem_sing)
            take = rem_sing[: (k_holdout - len(chosen))]
            chosen.extend(take)
            chosen_set.update(take)

    if len(chosen) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in chosen_set]
        rng.shuffle(extra)
        take = extra[: (k_holdout - len(chosen))]
        chosen.extend(take)
        chosen_set.update(take)
    if len(chosen) < k_holdout:
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in chosen_set]
        rng.shuffle(extra2)
        take = extra2[: (k_holdout - len(chosen))]
        chosen.extend(take)
        chosen_set.update(take)
    if not chosen:
        return []
    return sorted(int(x) for x in chosen[:k_holdout])


def compute_selection_plan(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    tier_a_frac: float,
    repo_alpha: float,
    res0_rel: float,
    dup_rel: float,
    sampler_mode: str = "tmsars",
    res1_dup_rel: float = 0.90,
    r1_unsolved_rel: float = None,
    r2_res0_rel: float = None,
):
    """Adaptive Selection Plan excluding `holdout_set`.
    - `sampler_mode="tmsars"` (Target-Matched Stratified Anti-Repetition Sampling, fixing the upstream
      within-repo normalization inversion bug): stratifies by `(language, task_source)` to match `/data/train`
      `resolved==1` token shares, preserves `(1,1)` twins (`res1_dup_rel`), and uses direct global quality
      weights `repo_w_g * q_raw` without dividing by per-repo mean quality.
    - `sampler_mode="sr37"`: legacy within-repo normalized selector (for controlled ablations).
    """
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta[:3]
        langs = meta[3] if len(meta) >= 5 else [""] * N
        srcs = meta[4] if len(meta) >= 5 else [""] * N
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * max(1, N - len(holdout_set)))) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_i)) < len(non_empty_i))
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        langs = [""] * N
        srcs = [""] * N
        use_repo = False
        use_res = False
        use_inst = False

    if use_repo:
        repo_map = {}
        repo_ids = np.empty(N, dtype=np.int32)
        for i, r in enumerate(repos):
            rk = r if r else "__unknown__"
            rid = repo_map.get(rk)
            if rid is None:
                rid = len(repo_map)
                repo_map[rk] = rid
            repo_ids[i] = rid
        n_repos = len(repo_map)
    else:
        repo_ids = np.zeros(N, dtype=np.int32)
        n_repos = 1

    by_inst = collections.defaultdict(list)
    if use_inst:
        for i in range(N):
            if is_hold[i]:
                continue
            key = insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"
            by_inst[key].append(i)
    else:
        for i in range(N):
            if is_hold[i]:
                continue
            by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(
                grp,
                key=lambda idx: (
                    (1 if (use_res and res_arr[idx] == 1) else 0),
                    -abs(int(lens[idx]) - med_len),
                    -idx,
                ),
            )
            is_prim[best] = True

    tot_eff = float(eff_L_train.sum())
    if sampler_mode == "tmsars":
        # R1Safe-Quality: preserve unsolved-only (R1) repos with `r1_unsolved_rel` while suppressing
        # `res=0` noise in already-solved (R2) repos with `r2_res0_rel` (zero per-repo mean_q division).
        q_raw = np.ones(N, dtype=np.float64)
        if use_res:
            q_r1 = float(res0_rel if r1_unsolved_rel is None else r1_unsolved_rel)
            q_r2 = float(res0_rel if r2_res0_rel is None else r2_res0_rel)
            if use_repo and (abs(q_r1 - q_r2) > 1e-9):
                train_valid = ~is_hold
                repo_has_res1 = (
                    np.bincount(
                        repo_ids[train_valid],
                        weights=(res_arr[train_valid] == 1).astype(np.float64),
                        minlength=n_repos,
                    )
                    > 0.5
                )
                doc_in_r2 = repo_has_res1[repo_ids]
                is_res0 = res_arr == 0
                q_raw[is_res0 & doc_in_r2] *= q_r2
                q_raw[is_res0 & (~doc_in_r2)] *= q_r1
            else:
                q_raw[res_arr == 0] *= float(res0_rel)
        if use_inst:
            if use_res:
                dup_r1 = (~is_prim) & (res_arr == 1)
                dup_other = (~is_prim) & (res_arr != 1)
                q_raw[dup_r1] *= float(res1_dup_rel)
                q_raw[dup_other] *= float(dup_rel)
            else:
                q_raw[~is_prim] *= float(dup_rel)
        q_raw[is_hold] = 0.0

        # Strata: (language, task_source) when present
        non_empty_ls = sum(1 for i in range(N) if (not is_hold[i]) and (langs[i] or srcs[i]))
        strata_keys = [(langs[i], srcs[i]) for i in range(N)]
        uniq_strata = set(strata_keys[i] for i in range(N) if not is_hold[i])
        use_strata = (non_empty_ls >= int(0.5 * max(1, N - len(holdout_set)))) and (len(uniq_strata) >= 2)
        if not use_strata:
            strata_keys = [("", "")] * N
            uniq_strata = {("", "")}

        by_stratum = collections.defaultdict(list)
        for i in range(N):
            if not is_hold[i]:
                by_stratum[strata_keys[i]].append(i)

        # Target token share P_target(g) strictly from /data/train resolved==1 (fallback to all train if !use_res)
        target_mask = (~is_hold) & (res_arr == 1) if use_res else (~is_hold)
        target_tot_toks = float(eff_L[target_mask].sum())
        if target_tot_toks <= 0.0:
            target_mask = ~is_hold
            target_tot_toks = max(1.0, float(eff_L[target_mask].sum()))

        p_target = {}
        cap_g = {}
        for g, idxs in by_stratum.items():
            ia = np.asarray(idxs, dtype=np.int64)
            cap_g[g] = float(eff_L[ia].sum())
            p_target[g] = float(eff_L[ia][target_mask[ia]].sum()) / target_tot_toks

        # Max achievable total budget without oversampling any major stratum (p_inc <= 1.0)
        ceilings = [cap_g[g] / pt for g, pt in p_target.items() if pt > 1e-4 and cap_g[g] > 0.0]
        max_exact_budget = min(ceilings) if ceilings else tot_eff
        total_budget = min(tot_eff, float(tier_a_frac) * max_exact_budget)

        p_inc = np.zeros(N, dtype=np.float32)
        for g, idxs in by_stratum.items():
            ia = np.asarray(idxs, dtype=np.int64)
            if len(ia) == 0:
                continue
            tg = min(cap_g[g], total_budget * p_target[g])
            if tg <= 0.0:
                continue
            if tg >= 0.998 * cap_g[g]:
                p_inc[ia] = 1.0
                continue
            # Within-stratum smooth repo balance (no per-repo mean_q cancellation!)
            if use_repo:
                r_sub = repo_ids[ia]
                r_toks = np.bincount(r_sub, weights=eff_L[ia], minlength=n_repos)
                pos = r_toks[r_toks > 0]
                med_r = float(np.median(pos)) if len(pos) else 1.0
                r_w = np.clip((np.maximum(r_toks[r_sub], 1.0) / max(1.0, med_r)) ** (-repo_alpha), 0.15, 2.5)
            else:
                r_w = np.ones(len(ia), dtype=np.float64)
            sc = r_w * q_raw[ia]
            el = eff_L[ia]
            if float(sc.sum()) <= 0.0:
                continue
            lo, hi = 0.0, 1e4
            while float(np.sum(np.minimum(1.0, hi * sc) * el)) < tg and hi < 1e9:
                hi *= 4.0
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * sc) * el)) < tg:
                    lo = mid
                else:
                    hi = mid
            p_inc[ia] = np.minimum(1.0, 0.5 * (lo + hi) * sc).astype(np.float32)
        p_inc[is_hold] = 0.0
        exp_kept = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
        res1_share = float(np.sum(p_inc[res_arr == 1].astype(np.float64) * eff_L_train[res_arr == 1])) / max(1.0, exp_kept) if use_res else -1.0
        lang_counts = collections.Counter(langs[i].lower() for i in range(N) if (not is_hold[i]) and langs[i])
        modal_lang = lang_counts.most_common(1)[0][0] if lang_counts else ""
        if modal_lang:
            ml_mask = np.array([(langs[i].lower() == modal_lang) for i in range(N)], dtype=bool)
            non_ml_mask = np.array([(bool(langs[i]) and langs[i].lower() != modal_lang) for i in range(N)], dtype=bool)
            ml_share = float(np.sum(p_inc[ml_mask].astype(np.float64) * eff_L_train[ml_mask])) / max(1.0, exp_kept)
            nml_share = float(np.sum(p_inc[non_ml_mask].astype(np.float64) * eff_L_train[non_ml_mask])) / max(1.0, exp_kept) if np.any(non_ml_mask) else 0.0
        else:
            ml_share, nml_share = -1.0, -1.0
        stats = {
            "mode": "tmsars",
            "n_tot": int(N),
            "n_holdout": int(is_hold.sum()),
            "tot_eff_B": round(tot_eff / 1e9, 4),
            "exp_kept_B": round(exp_kept / 1e9, 4),
            "max_exact_B": round(max_exact_budget / 1e9, 4),
            "res1_tok_share": round(res1_share, 4),
            "modal_lang_tok_share": round(ml_share, 4),
            "nonmodal_lang_tok_share": round(nml_share, 4),
            "use_strata": bool(use_strata),
            "n_strata": int(len(by_stratum)),
            "use_repo": bool(use_repo),
            "use_res": bool(use_res),
            "use_inst": bool(use_inst),
            "n_repos_tot": int(n_repos),
        }
        return p_inc, repo_ids, stats

    # sr37 selector (+ optional R1Safe-Quality when r1_unsolved_rel / r2_res0_rel provided)
    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        unk_rid = repo_map.get("__unknown__")
        if unk_rid is not None:
            repo_w[unk_rid] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_r1 = float(res0_rel if r1_unsolved_rel is None else r1_unsolved_rel)
        q_r2 = float(res0_rel if r2_res0_rel is None else r2_res0_rel)
        if use_repo and (abs(q_r1 - q_r2) > 1e-9):
            train_valid = ~is_hold
            repo_has_res1 = (
                np.bincount(
                    repo_ids[train_valid],
                    weights=(res_arr[train_valid] == 1).astype(np.float64),
                    minlength=n_repos,
                )
                > 0.5
            )
            doc_in_r2 = repo_has_res1[repo_ids]
            is_res0 = res_arr == 0
            q_raw[is_res0 & doc_in_r2] *= q_r2
            q_raw[is_res0 & (~doc_in_r2)] *= q_r1
        else:
            q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        if use_res:
            dup_r1 = (~is_prim) & (res_arr == 1)
            dup_other = (~is_prim) & (res_arr != 1)
            q_raw[dup_r1] *= float(res1_dup_rel)
            q_raw[dup_other] *= float(dup_rel)
        else:
            q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Avoid per-repo mean_q cancellation (preserves res=0 downweighting in all-res0 repos)
    score = repo_w[repo_ids] * q_raw
    score[is_hold] = 0.0

    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff:
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_hold] = 0.0

    stats = {
        "mode": "sr37",
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(
        self,
        p_inc: np.ndarray,
        repo_ids: np.ndarray,
        holdout_set: set,
        seed: int,
        force_one_per_repo: bool = False,
    ):
        self.N = len(p_inc)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in holdout_set and p_inc[i] > 0.0:
                by_repo[int(repo_ids[i])].append(i)

        rng = np.random.default_rng((int(seed), 424242))
        always_list = []
        rest_idx_parts, rest_cp_parts, rest_cc_parts, rest_u0_parts = [], [], [], []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            if force_one_per_repo:
                always_list.append(grp[0])
                rem_grp = grp[1:]
            else:
                rem_grp = []
                for idx in grp:
                    if float(p_inc[idx]) >= 0.9999:
                        always_list.append(idx)
                    else:
                        rem_grp.append(idx)
            u0 = float(rng.random())
            if rem_grp:
                r_idxs = np.asarray(rem_grp, dtype=np.int64)
                ps = p_inc[r_idxs].astype(np.float64)
                cc = np.cumsum(ps)
                cp = np.empty_like(cc)
                cp[0] = 0.0
                cp[1:] = cc[:-1]
                rest_idx_parts.append(r_idxs)
                rest_cp_parts.append(cp)
                rest_cc_parts.append(cc)
                rest_u0_parts.append(np.full(len(r_idxs), u0, dtype=np.float64))

        self.always_idx = np.asarray(always_list, dtype=np.int64) if always_list else np.zeros(0, dtype=np.int64)
        if rest_idx_parts:
            self.rest_idx = np.concatenate(rest_idx_parts)
            self.rest_c_prev = np.concatenate(rest_cp_parts)
            self.rest_c_curr = np.concatenate(rest_cc_parts)
            self.rest_u0 = np.concatenate(rest_u0_parts)
        else:
            self.rest_idx = np.zeros(0, dtype=np.int64)
            self.rest_c_prev = np.zeros(0, dtype=np.float64)
            self.rest_c_curr = np.zeros(0, dtype=np.float64)
            self.rest_u0 = np.zeros(0, dtype=np.float64)

    def sample_mask(self, epoch: int) -> np.ndarray:
        keep = np.zeros(self.N, dtype=bool)
        if self.N == 0:
            return keep
        if len(self.always_idx) > 0:
            keep[self.always_idx] = True
        if len(self.rest_idx) > 0:
            u = (self.rest_u0 + float(epoch) * self.PHI) % 1.0
            hit = np.floor(u + self.rest_c_curr) > np.floor(u + self.rest_c_prev)
            keep[self.rest_idx[hit]] = True
        return keep


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    window_jitter: bool = False,
    arg_psum: np.ndarray = None,
    win_best_k: int = 1,
    win_prop_exact: float = -1.0,
):
    """Packs `<=T` sessions intact and `>T` sessions via eval-aligned windows (`L=T, S=T//2`).
    When `one_win_per_sess=True` and `arg_psum is not None` and `win_best_k > 1`, evaluates `k`
    non-overlapping window candidates per epoch (`(epoch * k + hv + j) % n_win`) in `O(1)` via
    `arg_psum` and selects the window maximizing supervised `<tool_args>` density (`Z2`).
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    raw_warm = (T // 8) if int(ctx_warmup) < 0 else int(ctx_warmup)
    warm = min(max(0, raw_warm), T // 4)
    best_k = max(1, int(win_best_k))
    full_bins = []
    short_segs = []
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        n = shi - slo
        if n <= 0:
            continue
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0))
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if arg_psum is not None and float(win_prop_exact) >= 0.0 and n_win > 1:
                w_arr = np.arange(n_win, dtype=np.int64)
                a_lo_arr = np.where(w_arr == n_win - 1, shi - T, slo + w_arr * S)
                a_hi_arr = np.where(w_arr == n_win - 1, shi, a_lo_arr + T)
                sf_arr = np.where(w_arr == 0, 0, warm)
                cnts = np.maximum(0, arg_psum[a_hi_arr] - arg_psum[a_lo_arr + sf_arr]).astype(np.float64)
                mean_c = float(cnts.mean())
                weights = cnts + float(win_prop_exact) * max(1.0, mean_c)
                tot_w = float(weights.sum())
                if tot_w > 0.0:
                    u_gold = (((hv * 0.6180339887498949) + (int(epoch) + 1) * 0.7548776662466927) % 1.0) * tot_w
                    w_sel = min(n_win - 1, int(np.searchsorted(np.cumsum(weights), u_gold, side="right")))
                else:
                    w_sel = (int(epoch) + hv) % n_win
                full_bins.append([(s_idx, int(a_lo_arr[w_sel]), int(a_hi_arr[w_sel]), int(sf_arr[w_sel]))])
            else:
                k_eff = min(best_k, n_win) if arg_psum is not None else 1
                if k_eff <= 1:
                    w = (int(epoch) + hv) % n_win
                    if w == 0:
                        full_bins.append([(s_idx, slo, slo + T, 0)])
                    elif w == n_win - 1:
                        full_bins.append([(s_idx, shi - T, shi, warm)])
                    else:
                        lo = w * S
                        full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
                else:
                    base_w = int(epoch) * k_eff + hv
                    best_seg = None
                    best_cnt = -1
                    for j in range(k_eff):
                        w = (base_w + j) % n_win
                        if w == 0:
                            a_lo, a_hi, sf = slo, slo + T, 0
                        elif w == n_win - 1:
                            a_lo, a_hi, sf = shi - T, shi, warm
                        else:
                            lo_w = w * S
                            a_lo, a_hi, sf = slo + lo_w, slo + lo_w + T, warm
                        cnt = int(arg_psum[a_hi] - arg_psum[a_lo + sf])
                        if cnt > best_cnt:
                            best_cnt = cnt
                            best_seg = (s_idx, a_lo, a_hi, sf)
                    full_bins.append([best_seg])
        else:
            # Exact-partition tiling with stride = T - warm (~87.5% GPU supervised efficiency vs 58% at T//2)
            # and deterministic per-epoch Golden-phase boundary jitter (0 gaps, 0 duplicates, >= warm left context).
            full_bins.append([(s_idx, slo, slo + T, 0)])
            prev = T
            stride = max(1, T - warm)
            if window_jitter and int(epoch) > 0 and stride >= 4:
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                j_span = max(1, min(S // 2, stride // 2))
                j = ((hv * 2654435761 + int(epoch) * 1013904223) & 0x7FFFFFFF) % j_span
                lo = max(1, T - warm - j)
            else:
                lo = max(1, T - warm)
            while prev < n:
                hi = lo + T
                if hi >= n:
                    lo_f = max(0, n - T)
                    sf = max(0, prev - lo_f)
                    full_bins.append([(s_idx, slo + lo_f, slo + n, sf)])
                    break
                sf = max(0, prev - lo)
                full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                prev = hi
                lo = prev - warm

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf)])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, b_idx))

    return full_bins + packed_bins


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    """Exact L-layer causal FA3 attention-area cost (accounting for sliding-window vs global layers)."""
    if not layer_windows:
        layer_windows = [-1]
    n_layers = float(len(layer_windows))
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * n_layers)

    def _seg_area(L: int) -> float:
        lf = float(L)
        a = 0.0
        for w in layer_windows:
            if w < 0 or L <= w:
                a += 0.5 * lf * lf
            else:
                wf = float(w)
                a += wf * lf - 0.5 * wf * wf
        return a

    pad_2048_area = _seg_area(2048)
    costs = np.empty(len(bins), dtype=np.float64)
    for i, segs in enumerate(bins):
        used = 0
        area = 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            n_full = rem // 2048
            r_last = rem % 2048
            area += n_full * pad_2048_area + (_seg_area(r_last) if r_last > 0 else 0.0)
        costs[i] = area * inv_norm
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray,
    T: int,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    layer_windows=None,
    window_jitter: bool = False,
    arg_psum: np.ndarray = None,
    win_best_k: int = 1,
    win_prop_exact: float = -1.0,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                window_jitter=window_jitter, arg_psum=arg_psum, win_best_k=win_best_k,
                win_prop_exact=win_prop_exact,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        window_jitter=window_jitter, arg_psum=arg_psum, win_best_k=win_best_k,
                        win_prop_exact=win_prop_exact,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    """Combines antithetic shard ordering with serpentine intra-GPU pairing + inter-GPU work-matching."""
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    parts = []
    for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]):
        if hi_s > lo_s:
            parts.append(lo_s + rng.permutation(hi_s - lo_s).astype(np.int64))
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])

    blk_target = max(2 * B, int(work_match_block) * bl)
    blk_sz = (blk_target // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b:off_b + blk_sz]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun:(c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bundles = np.stack(cols, axis=1)
                bun_work = bin_costs[bundles].sum(axis=1)
                bundles = bundles[np.argsort(bun_work, kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b:off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly returning `(ids, cats, elig_tgt, cats_in, abs_blk)`."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    cats_in = np.full(T, 1, dtype=np.uint8)  # default 1 (sys/protected) so pad tokens are never dropped
    abs_blk = np.full(T, -1, dtype=np.int32)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if s_idx >= 0:
            cats_in[pos:pos + L] = cats_mmap[a_lo:a_hi]
            abs_blk[pos:pos + L] = (np.arange(a_lo, a_hi, dtype=np.int64) >> 6).astype(np.int32)
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt, cats_in, abs_blk


def build_dense_targets(
    ids_2d: np.ndarray,
    cats_2d: np.ndarray,
    elig_tgt_2d: np.ndarray,
    eos_id: int,
    abs_blk_2d: np.ndarray = None,
):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    if abs_blk_2d is not None:
        blk_tgt = np.roll(abs_blk_2d, -1, axis=1)
        blk_tgt = np.where(valid, blk_tgt, -1).astype(np.int32)
        return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1), blk_tgt.reshape(-1)
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1)


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (`0` per-step `cudaHostAlloc` / regex tagging)."""

    RING_DEPTH = 4

    def __init__(
        self,
        toks: np.ndarray,
        cats_mmap: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        bos_id: int,
        eos_id: int,
        work_match_block: int,
        epoch_cache: dict,
        pack_fn,
        start_ep: int = 0,
        start_frac: float = 0.0,
        autostart: bool = True,
        extra_mgr=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.T, self.B = int(T), int(B)
        self.world = int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = rank * self.bl
        self.data_seed = int(data_seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.work_match_block = int(work_match_block)
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn
        self.extra_mgr = extra_mgr
        self._rank_bins = None
        self._main_ep = int(start_ep)
        self._main_ptr = 0

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "cat_in": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "blk_tgt": torch.empty(self.N_loc, dtype=torch.int32, pin_memory=self._pin),
                "evt": torch.cuda.Event() if self._pin else None,
            })

        self.free_q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            self.free_q.put(s_i)
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        self._in_flight_slot = None
        self._stop_evt = threading.Event()
        self._started = False
        self._thr = None
        if autostart:
            self.start()

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = (bins, shard_bounds, bin_costs)
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)
        n_full = self.n_ep_steps * self.B
        perm_2d = self._perm[:n_full].reshape(self.n_ep_steps, self.B)
        self._rank_bins = np.ascontiguousarray(perm_2d[:, self.lo : self.lo + self.bl].reshape(-1))

    def cursor_state(self, steps_consumed: int):
        """Computes exact `(cur_ep, ep_frac)` after `steps_consumed` steps from initial cursor."""
        ep = self._init_ep
        pos = self._init_ep_step
        rem = int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
            n_st = max(1, n_pad // self.B)
            avail = n_st - pos
            if rem < avail:
                pos += rem
                return ep, pos / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_st = max(1, n_pad // self.B)
        return ep, pos / float(n_st)

    def start(self):
        if not self._started:
            self._init_ep = self._cur_ep
            self._init_ep_step = self.ep_step
            self._started = True
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=10.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
        main_ptr = pos * self.bl
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        cats_in_2d = np.empty((self.bl, T), dtype=np.uint8)
        abs_blk_2d = np.empty((self.bl, T), dtype=np.int32)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                self._load_epoch(ep)
                if self.extra_mgr is None:
                    if pos >= self.n_ep_steps:
                        ep += 1
                        pos = 0
                        self._load_epoch(ep)
                    base = pos * self.B + self.lo
                    for j in range(self.bl):
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d, cats_in_1d, abs_blk_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                        )
                        ids_2d[j] = ids_1d
                        cats_2d[j] = cats_1d
                        cats_in_2d[j] = cats_in_1d
                        abs_blk_2d[j] = abs_blk_1d
                        elig_2d[j] = elig_1d
                else:
                    for j in range(self.bl):
                        _, extra_res = self.extra_mgr.try_sample_bin(T, self.bos_id, self.eos_id)
                        if extra_res is not None:
                            ids_1d, cats_1d, elig_1d, cats_in_1d, abs_blk_1d = extra_res
                        else:
                            if main_ptr >= len(self._rank_bins):
                                ep += 1
                                main_ptr = 0
                                self._load_epoch(ep)
                            b_idx = int(self._rank_bins[main_ptr])
                            main_ptr += 1
                            ids_1d, cats_1d, elig_1d, cats_in_1d, abs_blk_1d = assemble_and_tag_bin_fast(
                                self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                            )
                        ids_2d[j] = ids_1d
                        cats_2d[j] = cats_1d
                        cats_in_2d[j] = cats_in_1d
                        abs_blk_2d[j] = abs_blk_1d
                        elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, valid_flat, blk_tgt_flat = build_dense_targets(
                    ids_2d, cats_2d, elig_2d, self.eos_id, abs_blk_2d=abs_blk_2d
                )
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                # Pure NumPy writes into pre-pinned CPU slot — ZERO CUDA API calls in bg thread!
                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat
                sl["cat_in"].numpy()[:] = cats_in_2d.reshape(-1)
                sl["blk_tgt"].numpy()[:] = blk_tgt_flat

                item = (slot_idx, cu_len, mx)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                pos += 1
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
        # Recycle previous step's slot on MAIN THREAD ONLY (H2D DMA finished 1 full step ago -> 0.00ms wait)
        if self._in_flight_slot is not None:
            prev_idx = self._in_flight_slot
            self._in_flight_slot = None
            prev_sl = self._slots[prev_idx]
            if device.type == "cuda" and prev_sl["evt"] is not None:
                prev_sl["evt"].synchronize()
            self.free_q.put(prev_idx)

        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        slot_idx, cu_len, mx = item
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["pos"].to(device, non_blocking=True),
                sl["dk"].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
                sl["cat_in"].to(device, non_blocking=True),
                sl["blk_tgt"].to(device, non_blocking=True),
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return out
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["pos"].clone(),
            sl["dk"].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
            sl["cat_in"].clone(),
            sl["blk_tgt"].clone(),
        )
        self.free_q.put(slot_idx)
        return out




# --------------------- Clock-Fraction WSD Schedule + MTP Horizon Heads
class _MTPHorizonHead(torch.nn.Module):
    """Lightweight Teacher-Forced Gated Bilinear Horizon Head (`k=2` or `k=3`, training-only, zero inference cost)."""

    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    """Training-only Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
    decay_shape: str = "1-sqrt",
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`) with configurable
    `1-sqrt` (Hagele et al., NeurIPS 2024), `air` (Affine Inverse-square-Root, arXiv 2610.40362,
    alpha = K/8), `linear`, or `cosine` decay + smooth SDE critical-batch compensation +
    target annealing + MomCooldown + cd_prog for beta2 ramp.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if decay_shape == "1-sqrt":
            dec_mult = 1.0 - math.sqrt(cd_prog)
        elif decay_shape == "air":
            # q(u) = (1 + u / (1/8))^(-1/2) = (1 + 8*u)^(-1/2), q(1) = 1/3
            q_u = (1.0 + 8.0 * cd_prog) ** -0.5
            q_1 = 1.0 / 3.0
            dec_mult = (q_u - q_1) / (1.0 - q_1)
        elif decay_shape == "cosine":
            dec_mult = 0.5 * (1.0 + math.cos(math.pi * cd_prog))
        else:
            dec_mult = 1.0 - cd_prog
        wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * dec_mult)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac, cd_prog


# --------------------- Exact Spec 8.3 Holdout Scoring & Deduplication Helpers
_EVAL_ASST_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>\n?(.*?<\|eot_id\|>)", re.S)
_EVAL_THINK_RE = re.compile(r"<think>.*?</think>\n?", re.S)
_EVAL_TOOL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_EVAL_ARGS_RE = re.compile(r'<tool_call>\n\{"name": "[^"]*", "arguments": (.*?)\}\n</tool_call>', re.S)
_EVAL_ARGS_FALLBACK_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]*"\s*,\s*"arguments"\s*:\s*(.*?)\}\s*</tool_call>', re.S)


def _hash_norm_prompt_bytes(b: bytes) -> int:
    """63-bit normalized prompt fingerprint (whitespace-collapsed + lowercased) for leak-free dedup."""
    if not b:
        return 0
    norm = b" ".join(b[:8192].split()).lower()
    if len(norm) < 16:
        return 0
    return _hash64_nonzero(norm)


def _find_eval_tool_args_char_spans(text: str) -> list:
    """Exact Spec 8.3 `<tool_args>` character spans inside assistant model-output turns (post leading `<think>`)."""
    asst_spans = []
    for m in _EVAL_ASST_RE.finditer(text):
        a, b = m.span(1)
        t = _EVAL_THINK_RE.match(text, a, b)
        if t:
            a = t.end()
        if b > a:
            asst_spans.append((a, b))
    if not asst_spans:
        return []
    tc_spans = [t.span() for a, b in asst_spans for t in _EVAL_TOOL_RE.finditer(text, a, b)]
    if not tc_spans:
        return []
    out = [m.span(1) for a, b in tc_spans for m in _EVAL_ARGS_RE.finditer(text, a, b)]
    if not out:
        out = [m.span(1) for a, b in tc_spans for m in _EVAL_ARGS_FALLBACK_RE.finditer(text, a, b)]
    return out


def _eval_model_output_mask(offsets: np.ndarray, spans: list) -> np.ndarray:
    """Exact Spec 8.3 token attribution: token belongs to span holding its LAST character (`off[:, 1] - 1`)."""
    if not spans or offsets is None or len(offsets) == 0:
        return np.zeros(0 if offsets is None else len(offsets), dtype=bool)
    offs = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    starts = np.array([a for a, _ in spans], dtype=np.int64)
    ends = np.array([b for _, b in spans], dtype=np.int64)
    last = np.maximum(offs[:, 1] - 1, offs[:, 0])
    j = np.searchsorted(starts, last, side="right") - 1
    return (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (offs[:, 1] > offs[:, 0])


def _eval_windows_spec83(n: int, ctx: int, bos_id: int, first_id: int) -> list:
    """Exact `nanotb.bpb.plan`: `[(lo, hi, score_start, prepend_bos)]` with `L = ctx - 1`, `S = L // 2`."""
    L = max(2, int(ctx) - (1 if bos_id is not None else 0))
    S = max(1, L // 2)
    out, lo, prev = [], 0, 0
    while True:
        hi = min(n, lo + L)
        prepend = (bos_id is not None) and not (lo == 0 and int(first_id) == int(bos_id))
        out.append((lo, hi, prev, prepend))
        if hi >= n:
            return out
        prev = hi
        lo += S


def _eval_windows(n: int, T: int, S: int) -> list:
    out, lo, prev = [], 0, 0
    while True:
        hi = min(n, lo + T)
        out.append((lo, hi, prev - lo))
        if hi >= n:
            return out
        prev = hi
        lo += max(1, int(S))


def prescan_holdout_candidates(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    k_holdout: int,
    seed: int,
    seq_len: int,
) -> set:
    """Pre-reserve singleton-repo holdout candidates from `src_toks` BEFORE CopyTikTok BPE fitting (`0` leakage)."""
    n = len(src_offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return set()
    lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.92))))
    rhashes = np.zeros(n, dtype=np.int64)
    rc = collections.Counter()
    for i in range(n):
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        if shi - slo < 32:
            continue
        s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 3072))
        if s:
            rh = _extract_repo_hash_str(s)
            rhashes[i] = rh
            if rh != 0:
                rc[rh] += 1
    sing = [i for i in range(n) if rhashes[i] != 0 and rc[rhashes[i]] == 1 and min_l <= lens[i] <= max_l]
    if len(sing) < k_holdout:
        sing = [i for i in range(n) if min_l <= lens[i] <= max_l]
    rng = np.random.default_rng((int(seed), 271828))
    rng.shuffle(sing)
    return set(int(x) for x in sing[: min(len(sing), max(k_holdout * 3, 64))])


def extract_corpus_metadata_fallback(toks: np.ndarray, offs: np.ndarray, ctok: M.CopyTikTok):
    """Dataset-agnostic fallback metadata extractor when `sessions.jsonl.gz` is unavailable."""
    n = len(offs)
    res_arr = np.full(n, -1, dtype=np.int8)
    repos = [""] * n
    insts = [""] * n
    langs = [""] * n
    srcs = [""] * n
    for i in range(n):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo < 16:
            continue
        s = ctok.decode(toks[slo : min(shi, slo + 3072)].astype(np.int64).tolist())
        rh = _extract_repo_hash_str(s)
        if rh != 0:
            repos[i] = f"path:{rh:016x}"
    return (res_arr, repos, insts, langs, srcs)


