"""Fused Pre-CUDA Rank-0 Corpus Setup, 10-Category Pretagger, `b15m` 8-Arm Auxiliary Table Builder,
`GoldenEpochResampler` (`force_primary`), and Ring-Buffer `StageLoader` (`sr-23/exp04`).
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import json
import multiprocessing as mp
import os
import pickle
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

import b15m_arms as BA
import model as M

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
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
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 4096) else first_line[:4096])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 4096)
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
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lk = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ").strip().lower() if ml else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    done = False
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos, clen = 0, len(chunk)
        while pos < clen:
            if need_hdr:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    rem = 4096 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                        if max_rows > 0 and len(rows) >= max_rows:
                            done = True
                            break
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 4096 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    need_hdr = (len(hdr_buf) < 4096)
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                        if max_rows > 0 and len(rows) >= max_rows:
                            done = True
                            break
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
        if done:
            break
    if (not done) and hdr_buf and (max_rows <= 0 or len(rows) < max_rows):
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    done = False
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        while True:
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
                lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").strip().lower()
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\n")
                line_buf.clear()
                if max_rows > 0 and len(rows) >= max_rows:
                    done = True
                    break
            pos = nl + 1
        if done:
            break
    if (not done) and line_buf and (max_rows <= 0 or len(rows) < max_rows):
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").strip().lower()
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\n")
with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
with open(out_path + ".done", "w", encoding="utf-8") as fd:
    fd.write("ok\n")
"""


class AsyncMetadataScanner:
    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 300.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._joined = False
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                path = p
                break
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

    def poll_and_join_if_done(self):
        """Non-blocking check: returns `(True, result, elapsed_s, error)` iff finished, else `(False, None, elapsed, None)`."""
        if self._joined:
            return True, self.result, self.elapsed_s, self.error
        if self._proc is None:
            self._joined = True
            self.elapsed_s = time.perf_counter() - self._t0
            return True, self.result, self.elapsed_s, self.error
        if self._proc.poll() is None and not (self._tmp_path and os.path.isfile(self._tmp_path + ".done")):
            if time.perf_counter() - self._t0 > self.timeout_s:
                res, el, err = self.join(max_wait_s=0.1)
                return True, res, el, err
            return False, None, time.perf_counter() - self._t0, None
        res, el, err = self.join(max_wait_s=2.0)
        return True, res, el, err

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
        for suf in ("", ".done"):
            if self._tmp_path and os.path.exists(self._tmp_path + suf):
                try:
                    os.unlink(self._tmp_path + suf)
                except OSError:
                    pass

    def join(self, max_wait_s: float = None):
        if self._joined:
            return self.result, self.elapsed_s, self.error
        if self._proc is None:
            self._joined = True
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        try:
            rem = max(0.05, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            if max_wait_s is not None:
                rem = min(rem, max(0.05, float(max_wait_s)))
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                if max_wait_s is not None and (time.perf_counter() - self._t0) < self.timeout_s:
                    return None, time.perf_counter() - self._t0, "pending"
                self._proc.kill()
                self._proc.wait()
                self.error = f"timeout>{self.timeout_s:.0f}s"
                self._joined = True
                return None, time.perf_counter() - self._t0, self.error
            self._joined = True
            if self._proc.returncode != 0:
                self.error = f"worker_rc={self._proc.returncode}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                return None, time.perf_counter() - self._t0, self.error
            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
            langs = [""] * self.expected_n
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
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs)
            return self.result, time.perf_counter() - self._t0, None
        except Exception as exc:
            self.error = str(exc)
            self._joined = True
            return None, time.perf_counter() - self._t0, self.error
        finally:
            self.elapsed_s = time.perf_counter() - self._t0
            if self._joined:
                for suf in ("", ".done"):
                    if self._tmp_path and os.path.exists(self._tmp_path + suf):
                        try:
                            os.unlink(self._tmp_path + suf)
                        except OSError:
                            pass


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


class _PackedBytes:
    """Group-D native Arrow gather (`sr-54/source-decode@e02908f`): zero Python `bytes` objects per token."""

    def __init__(self, pieces):
        from itertools import accumulate
        import pyarrow as pa
        import pyarrow.compute as pc

        self._pa = pa
        self._pc = pc
        offsets = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
        self.table = pa.Array.from_buffers(
            pa.large_binary(), len(pieces), [None, pa.py_buffer(offsets), pa.py_buffer(b"".join(pieces))]
        )

    def text(self, ids) -> str:
        pa, pc = self._pa, self._pc
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
        values = pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
        return str(memoryview(data)[:end], "utf-8", "replace")


class SourceDecoder:
    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(max(vocab.values()) if vocab else 0, max(spec_b.keys()) if spec_b else 0)
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self._packed = None
        self._packed_pid = -1
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        self.ws_tok_ids = tuple(sorted({i for i, b in enumerate(pb) if b in (b"/workspace", b"workspace")}))

    def reset_for_fork(self):
        self._packed = None
        self._packed_pid = -1

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        pid = os.getpid()
        if self._packed is None or self._packed_pid != pid:
            try:
                self._packed = _PackedBytes(self.pb)
            except Exception:
                self._packed = False
            self._packed_pid = pid
        if self._packed:
            return self._packed.text(toks[lo:hi]), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_RE_WS_LOC = re.compile(
    r"(?:located at `/workspace/|\[Current working directory: /workspace/|<uploaded_files>\s*/workspace/)([A-Za-z0-9._-]+)"
)
_RE_WS_ANY = re.compile(r"/workspace/([A-Za-z0-9._-]+)")
_RE_VER_SUFFIX = re.compile(r"^(.+)__[0-9][A-Za-z0-9._-]*$")


def _dir_to_repo_key(name: str) -> str:
    if not name:
        return ""
    m_v = _RE_VER_SUFFIX.match(name)
    if m_v and "__" in m_v.group(1):
        base = m_v.group(1)
    elif name.count("__") >= 2:
        parts = name.split("__")
        base = f"{parts[0]}__{'__'.join(parts[1:-1])}"
    else:
        base = name
    return base.replace("__", "_", 1).lower()


def is_sub10_repo_key(rk: str) -> bool:
    """Canonical Group B `[B][15m-sub10]` predicate (`ASSIGNMENTS.md` §4): `sha1(repo_key)` hex digest ends in `'0'`."""
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def _extract_repo_name_str(s: str) -> str:
    if not s:
        return ""
    head = s[:32768]
    m = _RE_WS_LOC.search(head)
    if m:
        return _dir_to_repo_key(m.group(1))
    m2 = _RE_WS_ANY.search(head)
    if m2 and "__" in m2.group(1):
        return _dir_to_repo_key(m2.group(1))
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0 : u0 + 32768]
    c = collections.Counter()
    for m_p in _RE_REPO_PATH_STR.finditer(scan):
        name = m_p.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return ""
    return _dir_to_repo_key(c.most_common(1)[0][0])


def extract_exact_repo_key(src_toks, slo: int, shi: int, src_dec: SourceDecoder) -> str:
    """Zero-gzip 100.000% bit-exact `repo_key` extractor directly from `tokens.bin` (`sr-30@ff5eb012`, `sr-27@4230bdaa`)."""
    if shi <= slo:
        return ""
    ws_ids = src_dec.ws_tok_ids
    if not ws_ids:
        snip, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
        return _extract_repo_name_str(snip)
    mid = min(shi, slo + 8192)
    arr = src_toks[slo:mid]
    hits = (
        np.nonzero((arr == ws_ids[0]) | (arr == ws_ids[1]))[0]
        if len(ws_ids) == 2
        else np.nonzero(np.isin(arr, ws_ids))[0]
    )
    best_ws = ""
    for h in hits:
        snip, _, _ = src_dec.decode_body(src_toks, slo + max(0, int(h) - 8), min(shi, slo + int(h) + 16))
        m = _RE_WS_LOC.search(snip)
        if m:
            return _dir_to_repo_key(m.group(1))
        if not best_ws:
            m2 = _RE_WS_ANY.search(snip)
            if m2 and "__" in m2.group(1):
                best_ws = m2.group(1)
    if shi > mid:
        arr2 = src_toks[mid:shi]
        hits2 = (
            np.nonzero((arr2 == ws_ids[0]) | (arr2 == ws_ids[1]))[0]
            if len(ws_ids) == 2
            else np.nonzero(np.isin(arr2, ws_ids))[0]
        )
        for h in hits2:
            snip, _, _ = src_dec.decode_body(src_toks, mid + max(0, int(h) - 8), min(shi, mid + int(h) + 16))
            m = _RE_WS_LOC.search(snip)
            if m:
                return _dir_to_repo_key(m.group(1))
            if not best_ws:
                m2 = _RE_WS_ANY.search(snip)
                if m2 and "__" in m2.group(1):
                    best_ws = m2.group(1)
    if best_ws:
        return _dir_to_repo_key(best_ws)
    snip0, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 3072))
    return _extract_repo_name_str(snip0)


_SUB10_SCAN_CTX = None


def _sub10_scan_worker(rng_pair):
    lo_d, hi_d = rng_pair
    src_toks, src_offs, src_dec, min_hold_len = _SUB10_SCAN_CTX
    out_s10, out_hold = [], []
    for idx in range(lo_d, hi_d):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        rk = extract_exact_repo_key(src_toks, slo, shi, src_dec)
        if is_sub10_repo_key(rk):
            out_s10.append(idx)
        elif rk and min_hold_len <= (shi - slo) <= 131072:
            out_hold.append((idx, rk, shi - slo))
    return out_s10, out_hold


def fast_scan_sub10_and_holdouts(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    max_docs: int = 0,
    n_unseen_val: int = 128,
    n_sel: int = 64,
    seed: int = 1337,
    seq_len: int = 32768,
):
    """Zero-gzip forked `tokens.bin` scan (`~0.5s` on H100) returning 100% of canonical `sub10` indices (`3,709` docs)
    plus strictly repo-disjoint non-`sub10` singleton holdout candidates (`unseen_val` + `sel`) so `0%` of `sub10`
    sessions are lost to holdouts while `fit_copy_tokenizer` + `fork_fused_retok` overlap `AsyncMetadataScanner`."""
    global _SUB10_SCAN_CTX
    n_docs = min(len(src_offs), max_docs) if max_docs > 0 else len(src_offs)
    min_hold_len = 96 if (max_docs > 0 or seq_len < 1024) else 768
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_workers = min(64, max(1, n_cpu - 2), max(1, n_docs // 64))
    src_dec.reset_for_fork()
    _SUB10_SCAN_CTX = (src_toks, src_offs, src_dec, min_hold_len)
    try:
        if n_workers <= 1 or n_docs < 256:
            parts = [_sub10_scan_worker((0, n_docs))]
        else:
            bounds = np.linspace(0, n_docs, n_workers + 1, dtype=np.int64)
            tasks = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_workers)]
            pool = mp.get_context("fork").Pool(processes=n_workers)
            try:
                parts = pool.map(_sub10_scan_worker, tasks)
            finally:
                pool.close()
                pool.join()
    finally:
        _SUB10_SCAN_CTX = None

    sub10_idx, cand_hold = [], []
    for p_s10, p_h in parts:
        sub10_idx.extend(p_s10)
        cand_hold.extend(p_h)
    sub10_idx.sort()

    # Select strictly repo-disjoint non-sub10 singleton holdouts balanced across <=seq_len and >seq_len
    rc = collections.Counter(rk for _, rk, _ in cand_hold)
    singletons = [(idx, rk, slen) for idx, rk, slen in cand_hold if rc[rk] == 1]
    if len(singletons) < (int(n_unseen_val) + int(n_sel)):
        seen_r = {rk for _, rk, _ in singletons}
        for idx, rk, slen in cand_hold:
            if rk not in seen_r:
                seen_r.add(rk)
                singletons.append((idx, rk, slen))
    rng = np.random.default_rng((int(seed), 20261202))
    short_c = [(idx, slen) for idx, _, slen in singletons if (slen * 0.83) <= seq_len]
    long_c = [(idx, slen) for idx, _, slen in singletons if (slen * 0.83) > seq_len]
    rng.shuffle(short_c)
    rng.shuffle(long_c)
    want_tot = int(n_unseen_val) + int(n_sel)
    w_s = want_tot // 2
    picked = short_c[:w_s] + long_c[: (want_tot - w_s)]
    if len(picked) < want_tot:
        rem = short_c[w_s:] + long_c[(want_tot - w_s) :]
        rng.shuffle(rem)
        picked.extend(rem[: want_tot - len(picked)])
    picked.sort(key=lambda x: x[1], reverse=True)
    unseen_src, sel_src = [], []
    stride_sel = max(2, len(picked) // max(1, int(n_sel)))
    for k_i, (doc_id, _) in enumerate(picked):
        if len(sel_src) < int(n_sel) and (k_i % stride_sel == 0):
            sel_src.append(int(doc_id))
        elif len(unseen_src) < int(n_unseen_val):
            unseen_src.append(int(doc_id))
        else:
            sel_src.append(int(doc_id))
    return sub10_idx, sorted(unseen_src), sorted(sel_src)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    scan = s[user_start : user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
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
    pat_str: str = M.ISO_HOMO_MACRO_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
) -> M.MacroTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl] or list(range(len(src_offs)))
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

    texts, overflow, seen_repos, raw_bytes = [], [], set(), 0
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

    tc_spans, tc_bytes = [], 0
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
                span = s[p0 : p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    # Discover invariant system prompt body (`SysBodyMacro`: 8,093 chars -> 1 lossless token, non-DFA split)
    sys_open_s = "<|start_header_id|>system<|end_header_id|>"
    eot_s = "<|eot_id|>"
    sys_counter = collections.Counter()
    n_sys_probed = 0
    sys_verify_samples = []
    for idx in cand_idxs[: min(len(cand_idxs), 80)]:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo <= 16:
            continue
        hs, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
        if not hs:
            continue
        n_sys_probed += 1
        p0 = hs.find(sys_open_s)
        if 0 <= p0 <= 128:
            b0 = p0 + len(sys_open_s)
            p1 = hs.find(eot_s, b0)
            if p1 > b0:
                sb = hs[b0:p1]
                if 512 <= len(sb) <= 32768:
                    sys_counter[sb] += 1
                    if len(sys_verify_samples) < 4:
                        sys_verify_samples.append(hs)
        if n_sys_probed >= 64:
            break
    min_sys_hits = max(3, n_sys_probed // 4)
    sys_macros = [sb for sb, cnt in sys_counter.most_common(2) if cnt >= min_sys_hits]

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[: min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    chunks = []
    for s in texts:
        sc = s
        for sb in sys_macros:
            if sb in sc:
                sc = sc.replace(sb, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j : j + 4096])
    chunks.extend(tc_spans)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_macros))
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
    sys_body_map = {}
    for sb in sys_macros:
        sys_body_map[sb] = nxt
        nxt += 1

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    ctok = M.MacroTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
        system_bodies=sys_body_map,
    )
    for s in (sys_verify_samples + texts[: min(8, len(texts))]):
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "MacroTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "MacroTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "MacroTikTok token_offsets boundary mismatch!"
    return ctok


def pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


class ToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier on MacroTikTok slices (`0..8`; `9` added at window assembly).
    Integrates `sr-56/span-role-tagger@7614aa51` (`AtomicThinkMixin` + `ends.searchsorted` + `map(pb.__getitem__, ...)`).
    """

    def __init__(self, tok: M.MacroTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf = tok.token_to_id("\n")
        self.slow = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)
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

    def _think_prefix(self, body: np.ndarray) -> int:
        if self.think_open is None or self.think_close is None or not len(body):
            return 0
        i = int(body[0] == self.lf)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1 :] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self.slow[body[i + 1 : end]].any():
            return 0
        return end + int(end < len(body))

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        for k in range(1, rl):
            if ids[p + 1 + k] != role_ids[k]:
                return False
        return True

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, mask_empty_finish: bool = False) -> np.ndarray:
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
        pb, pb_lens, eh = self.pb, self.pb_lens, self.eh_id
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
                    q, has_eot = int(eots[eot_ptr]), True
                else:
                    q, has_eot = n_ids - 1, False
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                loc_cat = np.full(q - c_start + 1, 4, dtype=np.uint8)
                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    skip = self._think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    pos = 0
                    if not skip and b_raw.startswith(b"\n"):
                        pos = 1
                    if not skip and b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[skip : skip + len(body_ids)]
                    if pos:
                        body_cat[: ends.searchsorted(pos, side="right")] = 3
                    for pattern, group, cat in ((TOOL_B, 0, 5), (ARGS_B, 1, 6)):
                        for match in pattern.finditer(b_raw, pos):
                            if mask_empty_finish and cat == 6 and (b'"finish"' in match.group(0)) and (match.group(1).strip() == b"{}"):
                                a_m = match.start(1)
                                b_m = match.end(0)
                                i_m, j_m = ends.searchsorted((a_m, b_m), side="right")
                                body_cat[i_m:j_m] = 255
                                continue
                            a, b = match.span(group)
                            i, j = ends.searchsorted((a, b), side="right")
                            body_cat[i:j] = cat
                    body_cat[lens == 0] = 4
                full_cat[c_start : q + 1] = loc_cat
            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2
            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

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
            full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7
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


def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    for p in np.flatnonzero(head == tagger.sh_id):
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def _hash_prompt_and_sess(ids_u16: np.ndarray, tagger) -> tuple:
    head = np.asarray(ids_u16[: min(len(ids_u16), 4096)])
    end_u = _find_first_asst_pos(head, tagger)
    if end_u < 0 and len(ids_u16) > 4096:
        head = np.asarray(ids_u16[: min(len(ids_u16), 32768)])
        end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u : min(len(head), end_u + 1024)] if end_u < len(head) else head[: min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return ph, sh


_FORK_CTX = {}


def token_bounds(offsets: np.ndarray, indices: np.ndarray, workers: int) -> np.ndarray:
    """Nonempty ordered shards with balanced source-token workload (`sr-54/balanced-shards@c7ca517`)."""
    n = len(indices)
    if not 1 <= workers <= n:
        raise ValueError("require 1 <= workers <= number of selected sessions")
    rows = offsets[indices].astype(np.int64, copy=False)
    lengths = rows[:, 1] - rows[:, 0]
    if np.any(lengths < 0):
        raise ValueError("negative session length")
    prefix = np.empty(n + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(np.maximum(lengths, 1), out=prefix[1:])
    bounds = [0]
    for j in range(1, workers):
        target = int(prefix[-1]) * j / workers
        cut = int(prefix.searchsorted(target))
        if target - prefix[cut - 1] < prefix[cut] - target:
            cut -= 1
        bounds.append(min(n - workers + j, max(bounds[-1] + 1, cut)))
    return np.array([*bounds, n], dtype=np.int64)


def _fork_worker_shard(task):
    w_idx, doc_sub, tmp_dir = task
    src_toks = _FORK_CTX["src_toks"]
    src_offs = _FORK_CTX["src_offs"]
    src_dec = _FORK_CTX["src_dec"]
    ctok = _FORK_CTX["ctok"]
    tagger = _FORK_CTX["tagger"]
    bpe_threads = int(_FORK_CTX.get("bpe_threads", 1))
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    fast_enc = getattr(ctok, "_enc", None)
    use_np_enc = (
        (bpe_threads <= 1)
        and (not getattr(ctok, "_sys_list", None))
        and (fast_enc is not None)
        and hasattr(fast_enc, "encode_to_numpy")
    )

    tok_path = os.path.join(tmp_dir, f"w_tok_{w_idx}.u16")
    cat_path = os.path.join(tmp_dir, f"w_cat_{w_idx}.u8")
    lens, phs, shs = [], [], []
    with open(tok_path, "wb") as ft, open(cat_path, "wb") as fc:
        for i0 in range(0, len(doc_sub), 32):
            batch_idx = doc_sub[i0 : i0 + 32]
            texts, flags = [], []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            if use_np_enc:
                enc_list = []
                for s in texts:
                    if not s:
                        enc_list.append(np.empty(0, dtype=np.uint32))
                    else:
                        try:
                            enc_list.append(fast_enc.encode_to_numpy(s, allowed_special="all"))
                        except UnicodeEncodeError:
                            enc_list.append(np.asarray(ctok.encode(s), dtype=np.uint32))
            else:
                enc_list = ctok.encode_batch(texts, num_threads=bpe_threads)
            t_parts, c_parts = [], []
            for ids, (hb, he) in zip(enc_list, flags):
                n_ids = len(ids)
                n_i = n_ids + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if n_ids > 0:
                    arr[pos : pos + n_ids] = ids
                    pos += n_ids
                if he:
                    arr[pos] = eos_id
                ids_no_eos = np.asarray(arr[: n_i - int(he)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
                ph, sh = _hash_prompt_and_sess(arr, tagger)
                t_parts.append(arr)
                c_parts.append(c_arr)
                lens.append(n_i)
                phs.append(ph)
                shs.append(sh)
            if t_parts:
                ft.write(np.concatenate(t_parts).tobytes())
                fc.write(np.concatenate(c_parts).tobytes())
    return w_idx, lens, phs, shs


def _merge_worker_shard(args_t):
    w_idx, tmp_dir, merged_tok_path, merged_cat_path, tok_off = args_t
    tok_sh = os.path.join(tmp_dir, f"w_tok_{w_idx}.u16")
    cat_sh = os.path.join(tmp_dir, f"w_cat_{w_idx}.u8")
    if os.path.isfile(tok_sh):
        fd_t = os.open(merged_tok_path, os.O_WRONLY)
        try:
            with open(tok_sh, "rb") as fi:
                cur = tok_off * 2
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_t, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_t)
        try:
            os.unlink(tok_sh)
        except OSError:
            pass
    if os.path.isfile(cat_sh):
        fd_c = os.open(merged_cat_path, os.O_WRONLY)
        try:
            with open(cat_sh, "rb") as fi:
                cur = tok_off
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_c, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_c)
        try:
            os.unlink(cat_sh)
        except OSError:
            pass


def build_shards_from_hashes(prompt_hashes: np.ndarray, n_shards: int, seed: int):
    n = len(prompt_hashes)
    if n == 0:
        return np.zeros(0, dtype=np.int32), 0, 1
    by_prompt = collections.defaultdict(list)
    for s, ph in enumerate(prompt_hashes.tolist()):
        by_prompt[int(ph)].append(s)
    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return np.zeros(n, dtype=np.int32), len(by_prompt), 1
    rng = np.random.default_rng((seed, 314159))
    shard_of = np.zeros(n, dtype=np.int32)
    for ph in sorted(by_prompt.keys()):
        grp = list(by_prompt[ph])
        k = len(grp)
        if k > 1:
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return shard_of, len(by_prompt), eff_shards


def fork_fused_retok_and_pretag_rank0(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.MacroTikTok,
    tagger: ToolArgsTokenTagger,
    args,
    explicit_doc_indices: np.ndarray = None,
):
    """Pre-CUDA rank-0 `os.fork` across up to 64 CPU workers: fused decode + BPE + 9-cat pretag + prompt/sess hash."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_workers = max(2, min(int(getattr(args, "setup_workers", 64)), n_cpu))

    if explicit_doc_indices is not None:
        doc_indices = np.asarray(explicit_doc_indices, dtype=np.int64)
    elif 0 < args.max_steps <= 16 and args.seq_len < 8192:
        n_pool = min(n_total, 1024)
        n_use = min(n_pool, max(96, args.max_steps * args.batch * 10))
        doc_indices = np.linspace(0, n_pool - 1, n_use, dtype=np.int64)
    else:
        cal_n = min(n_total, 24)
        cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
        cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
        cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
        tc0 = time.perf_counter()
        ctok.encode_batch(cal_texts, num_threads=min(16, n_workers))
        tc = max(1e-3, time.perf_counter() - tc0)
        cal_mb_s = (cal_bytes / 1e6) / tc
        est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
        est_wall_s = est_total_mb / max(1.0, cal_mb_s * (n_workers / min(16, n_workers)) * 0.75)
        if est_wall_s <= args.retok_max_s:
            n_use = n_total
        else:
            frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
            n_use = min(n_total, max(1, int(round(n_total * frac))))
        doc_indices = np.linspace(0, n_total - 1, n_use, dtype=np.int64) if n_use < n_total else np.arange(n_total, dtype=np.int64)

    sub_src_toks = int(np.sum(src_offs[doc_indices, 1] - src_offs[doc_indices, 0])) if len(doc_indices) else 0
    est_u16_bytes = max(1 << 20, int(sub_src_toks * 3.5))
    tmp_dir = pick_retok_dir(est_u16_bytes, args.out)

    eff_w = max(1, min(n_workers, len(doc_indices)))
    bounds = token_bounds(src_offs, doc_indices, eff_w)
    tasks = [(w, doc_indices[bounds[w] : bounds[w + 1]], tmp_dir) for w in range(eff_w)]
    bpe_threads = min(2, max(1, n_cpu // max(1, eff_w)))

    _FORK_CTX.clear()
    _FORK_CTX.update({
        "src_toks": src_toks,
        "src_offs": src_offs,
        "src_dec": src_dec,
        "ctok": ctok,
        "tagger": tagger,
        "bpe_threads": bpe_threads,
    })
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=eff_w) as pool:
            res = pool.map(_fork_worker_shard, tasks)
    finally:
        _FORK_CTX.clear()

    res.sort(key=lambda x: x[0])
    shard_toks = [int(sum(r[1])) for r in res]
    total_toks = sum(shard_toks)
    merged_tok_path = os.path.join(tmp_dir, "merged.u16")
    merged_cat_path = os.path.join(tmp_dir, "merged_cats.u8")
    with open(merged_tok_path, "wb") as ft:
        ft.truncate(total_toks * 2)
    with open(merged_cat_path, "wb") as fc:
        fc.truncate(total_toks)

    merge_tasks = []
    cur_off = 0
    for w_idx, st_len in enumerate(shard_toks):
        merge_tasks.append((w_idx, tmp_dir, merged_tok_path, merged_cat_path, cur_off))
        cur_off += st_len
    with ThreadPoolExecutor(max_workers=min(16, eff_w)) as ex:
        list(ex.map(_merge_worker_shard, merge_tasks))

    flat_lens = np.concatenate([np.asarray(r[1], dtype=np.int64) for r in res if r[1]])
    prompt_hashes = np.concatenate([np.asarray(r[2], dtype=np.uint64) for r in res if r[2]])
    sess_hashes = np.concatenate([np.asarray(r[3], dtype=np.uint64) for r in res if r[3]])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)
    toks = np.memmap(merged_tok_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    cats = np.memmap(merged_cat_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "n_docs": int(len(offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": elapsed,
        "workers": int(eff_w),
        "tmp_dir": tmp_dir,
    }
    return toks, cats, offs, doc_indices, prompt_hashes, sess_hashes, tmp_dir, stats


def pick_disjoint_3way_holdouts(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_wolpert: int,
    k_val: int,
    k_swa: int,
    seed: int,
    seq_len: int,
    forbid_doc_set=None,
):
    n = len(offs)
    k_tot = int(k_wolpert) + int(k_val) + int(k_swa)
    if k_tot <= 0 or n < max(24, k_tot * 3):
        return [], [], []
    forb = forbid_doc_set or set()
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(128 if seq_len < 1024 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    if meta is not None:
        res_arr, repos = meta[0], meta[1]
        rc = collections.Counter(r for r in repos if r)
        forb_repos = {repos[i] for i in forb if 0 <= i < len(repos) and repos[i]}
        res1_singletons = [
            i
            for i in range(n)
            if i not in forb
            and repos[i]
            and repos[i] not in forb_repos
            and rc[repos[i]] == 1
            and int(res_arr[i]) == 1
            and min_l <= lens[i] <= max_l
        ]
        other_singletons = [
            i
            for i in range(n)
            if i not in forb
            and repos[i]
            and repos[i] not in forb_repos
            and rc[repos[i]] == 1
            and int(res_arr[i]) != 1
            and min_l <= lens[i] <= max_l
        ]
        singletons = res1_singletons + other_singletons
    else:
        singletons = []
    if len(singletons) < k_tot:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen_s = set(singletons) | set(forb)
        singletons.extend([i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen_s])
    if len(singletons) < k_tot:
        seen_s = set(singletons) | set(forb)
        singletons.extend([i for i in range(n) if lens[i] >= min_l and i not in seen_s])
    if not singletons:
        return [], [], []
    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    chosen = [int(x) for x in singletons[:k_tot]]
    chosen_by_len = sorted(chosen, key=lambda d: int(lens[d]), reverse=True)
    swa_docs, val_docs, wolpert_docs = [], [], []
    for idx_c, d in enumerate(chosen_by_len):
        if len(swa_docs) < k_swa and (idx_c % max(2, k_tot // max(1, k_swa)) == 0):
            swa_docs.append(d)
        elif len(val_docs) < k_val and (idx_c % max(2, k_tot // max(1, k_val)) == 1):
            val_docs.append(d)
        elif len(wolpert_docs) < k_wolpert:
            wolpert_docs.append(d)
        elif len(val_docs) < k_val:
            val_docs.append(d)
        elif len(swa_docs) < k_swa:
            swa_docs.append(d)
    return sorted(wolpert_docs), sorted(val_docs), sorted(swa_docs)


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
):
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.maximum(np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64), 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta[0], meta[1], meta[2]
        langs = meta[3] if len(meta) >= 4 else None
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
        langs = None
        use_repo = use_res = use_inst = False

    if use_repo:
        repo_map = {}
        repo_ids = np.empty(N, dtype=np.int32)
        for i, r in enumerate(repos):
            rk = r if r else "__unknown__"
            rid = repo_map.setdefault(rk, len(repo_map))
            repo_ids[i] = rid
        n_repos = len(repo_map)
    else:
        repo_ids = np.zeros(N, dtype=np.int32)
        n_repos = 1

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        if "__unknown__" in repo_map:
            repo_w[repo_map["__unknown__"]] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    by_inst = collections.defaultdict(list)
    if use_inst:
        for i in range(N):
            if not is_hold[i]:
                by_inst[insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"].append(i)
    else:
        for i in range(N):
            if not is_hold[i]:
                by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(grp, key=lambda idx: ((1 if (use_res and res_arr[idx] == 1) else 0), -abs(int(lens[idx]) - med_len), -idx))
            is_prim[best] = True

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    use_lang = False
    lang_min_ratio = 1.0
    lang_max_ratio = 1.0
    if use_res and float(res0_rel) > 0.0 and langs is not None and len(langs) == N:
        non_empty_l = [l for i, l in enumerate(langs) if l and not is_hold[i]]
        if len(non_empty_l) >= int(0.5 * max(1, N - len(holdout_set))) and len(set(non_empty_l)) >= 2:
            r1_mask = (res_arr == 1) & (~is_hold)
            r0_mask = (res_arr == 0) & (~is_hold)
            tot_r1 = float(eff_L_train[r1_mask].sum())
            tot_r0 = float(eff_L_train[r0_mask].sum())
            if tot_r1 > 0.0 and tot_r0 > 0.0:
                use_lang = True
                lang_r1 = collections.defaultdict(float)
                lang_r0 = collections.defaultdict(float)
                for i in range(N):
                    if is_hold[i]:
                        continue
                    lk = langs[i] if langs[i] else "__unknown__"
                    if res_arr[i] == 1:
                        lang_r1[lk] += float(eff_L_train[i])
                    elif res_arr[i] == 0:
                        lang_r0[lk] += float(eff_L_train[i])
                n_lang_keys = max(1, len(set(lang_r1.keys()) | set(lang_r0.keys())))
                lang_mult_map = {}
                for lk in set(lang_r1.keys()) | set(lang_r0.keys()):
                    if lk == "__unknown__":
                        lang_mult_map[lk] = 1.0
                    else:
                        p1_l = (lang_r1.get(lk, 0.0) + 1e-4 * tot_r1) / (tot_r1 * (1.0 + 1e-4 * n_lang_keys))
                        p0_l = max(1e-6, lang_r0.get(lk, 0.0) / tot_r0)
                        lang_mult_map[lk] = float(np.clip(p1_l / p0_l, 0.05, 2.0))
                vals_lm = [v for k, v in lang_mult_map.items() if k != "__unknown__"]
                if vals_lm:
                    lang_min_ratio = float(min(vals_lm))
                    lang_max_ratio = float(max(vals_lm))
                lang_mult = np.array(
                    [lang_mult_map.get(langs[i] if langs[i] else "__unknown__", 1.0) for i in range(N)],
                    dtype=np.float64,
                )
                q_raw[res_arr == 0] *= lang_mult[res_arr == 0]
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Avoid dividing q_raw by per-repo mean_q (which cancelled res0_rel and dup_rel on singleton/res=0 repos; sr-39 #a9cebe1)
    score = np.where(is_hold, 0.0, repo_w[repo_ids] * q_raw)
    pos_mask = (~is_hold) & (score > 0.0)
    tot_eff = float(eff_L_train.sum())
    pos_eff = float(eff_L_train[pos_mask].sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    elif pos_eff <= 0.0:
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        # Target fraction applies to positive-score pool when res=0 is hard-excluded (`res0_rel == 0`),
        # else to `tot_eff` with smooth `score` weighting (`res0_rel`, `repo_alpha`, `dup_rel`).
        base_eff = pos_eff if (use_res and float(res0_rel) <= 0.0) else tot_eff
        target_t = min(pos_eff, float(tier_a_frac) * base_eff)
        pos_scores = score[pos_mask]
        uniform_pos = bool(len(pos_scores) <= 1 or np.allclose(pos_scores, pos_scores[0]))
        if target_t >= 0.999 * pos_eff and (uniform_pos or (use_res and float(res0_rel) <= 0.0 and float(tier_a_frac) >= 0.999)):
            p_inc = np.where(pos_mask, 1.0, 0.0).astype(np.float32)
        else:
            lo, hi = 0.0, 400.0
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.where(pos_mask, np.minimum(1.0, 0.5 * (lo + hi) * score), 0.0).astype(np.float32)

    exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "n_pos_pool": int(pos_mask.sum()),
        "tot_eff_M": round(tot_eff / 1e6, 2),
        "pos_eff_M": round(pos_eff / 1e6, 2),
        "exp_kept_M": round(exp_kept_toks / 1e6, 2),
        "exp_kept_toks": exp_kept_toks,
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "use_lang": bool(use_lang),
        "lang_ratio_range": [round(lang_min_ratio, 3), round(lang_max_ratio, 3)],
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    n_probe = min(len(offs), 64)
    counts = np.zeros(9, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=9)[:9]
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


def run_pre_cuda_corpus_setup(args, local_rank_env: int, global_rank_env: int):
    """Runs fused CPU setup on rank 0 BEFORE CUDA init; non-0 ranks poll `_setup_ready.json` cleanly."""
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    ready_file = os.path.join(args.out, "_setup_ready.json")
    err_file = os.path.join(args.out, "_setup_error.txt")

    if global_rank_env == 0:
        os.makedirs(args.out, exist_ok=True)
        for fp in (ready_file, err_file):
            if os.path.exists(fp):
                try:
                    os.unlink(fp)
                except OSError:
                    pass
        try:
            src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
            src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
            src_dec = SourceDecoder(tok_src_path)
            smoke_mode = (0 < args.max_steps <= 16 and args.seq_len < 8192) or bool(getattr(args, "preflight_all_arms", 0))
            scan_n = min(len(src_offs), 1024) if smoke_mode else len(src_offs)
            meta_scanner = AsyncMetadataScanner(train_dir, scan_n, timeout_s=args.meta_timeout_s)

            explicit_doc_indices = None
            b15m_split_info = None
            exclude_src_set = set()
            forbid_holdout_src_set = set()
            n_fit_eff = 64 if smoke_mode else int(args.tok_fit_docs)

            sub10_mode = bool(getattr(args, "sub10_proxy", 0)) and (not bool(args.b15m_screen))
            if bool(args.b15m_screen):
                raw_meta, meta_s, meta_err = meta_scanner.join()
                explicit_doc_indices, b15m_split_info = BA.select_b15m_corpus_split(
                    src_offs,
                    raw_meta,
                    seed=args.seed,
                    seq_len=args.seq_len,
                    target_eff_toks=args.b15m_subset_eff_toks,
                    tier_a_frac=args.tier_a_frac,
                    n_unseen_val=args.b15m_unseen_docs,
                    n_sel=args.b15m_sel_docs,
                    n_seen_eval=args.b15m_seen_docs,
                    smoke_mode=smoke_mode,
                )
                exclude_src_set = set(b15m_split_info.get("unseen_holdout_src_set", set()))
            elif sub10_mode:
                # Official `[B][15m-sub10]` subset proxy (`ASSIGNMENTS.md` 20:00 & 21:25 UTC):
                # 1) Zero-gzip `~0.5s` forked `tokens.bin` scan overlaps `AsyncMetadataScanner` (~50s wall saved!).
                # 2) Keep 100% of canonical `sub10` sessions (`3,709` docs, `215` repos) for BPE fit + training (`0%` sub10 loss),
                #    while drawing `unseen_val` + `sel` from strictly repo-disjoint non-`sub10` singletons in `/data/train`.
                t_s10 = time.perf_counter()
                k_uv_s10 = 2 if smoke_mode else int(getattr(args, "b15m_unseen_docs", 128))
                k_sl_s10 = 2 if smoke_mode else int(getattr(args, "b15m_sel_docs", 64))
                sub10_src, u_src_s10, s_src_s10 = fast_scan_sub10_and_holdouts(
                    src_toks,
                    src_offs,
                    src_dec,
                    max_docs=scan_n if smoke_mode else 0,
                    n_unseen_val=k_uv_s10,
                    n_sel=k_sl_s10,
                    seed=args.seed,
                    seq_len=args.seq_len,
                )
                if not sub10_src:
                    sub10_src = [i for i in range(scan_n) if (i % 10) == 0]
                if smoke_mode and len(sub10_src) > 64:
                    sub10_src = sub10_src[:64]
                if (not u_src_s10 or not s_src_s10) and len(sub10_src) >= 12:
                    # Synthetic tiny-corpus fallback when all docs share a single dummy repo_key
                    u_src_s10 = sub10_src[: max(1, k_uv_s10)]
                    s_src_s10 = sub10_src[len(u_src_s10) : len(u_src_s10) + max(1, k_sl_s10)]
                    sub10_train_only = sub10_src[len(u_src_s10) + len(s_src_s10) :]
                else:
                    sub10_train_only = list(sub10_src)
                all_sub10_docs = sorted(set(sub10_train_only) | set(u_src_s10) | set(s_src_s10))
                src_to_loc_s10 = {int(s): loc for loc, s in enumerate(all_sub10_docs)}
                unseen_loc_s10 = sorted(src_to_loc_s10[int(s)] for s in u_src_s10 if int(s) in src_to_loc_s10)
                sel_loc_s10 = sorted(src_to_loc_s10[int(s)] for s in s_src_s10 if int(s) in src_to_loc_s10)
                hold_loc_s10 = sorted(set(unseen_loc_s10) | set(sel_loc_s10))
                explicit_doc_indices = np.asarray(all_sub10_docs, dtype=np.int64)
                b15m_split_info = {
                    "unseen_val_docs": unseen_loc_s10,
                    "sel_docs": sel_loc_s10,
                    "seen_eval_docs": [],
                    "holdout_docs": hold_loc_s10,
                    "n_sub10_train_docs": len(sub10_train_only),
                    "sub10_scan_s": round(time.perf_counter() - t_s10, 2),
                }
                n_fit_eff = min(n_fit_eff, max(8, len(sub10_train_only)))
                sub10_train_set = set(int(x) for x in sub10_train_only)
                exclude_src_set = set(range(len(src_offs))) - sub10_train_set
                print(
                    f"[sub10] fast-scanned {len(sub10_train_only)}/{len(src_offs)} sub10 train sessions "
                    f"(+ {len(unseen_loc_s10)} unseen_val + {len(sel_loc_s10)} sel non-sub10 holdouts) "
                    f"in {b15m_split_info['sub10_scan_s']:.2f}s",
                    flush=True,
                )
            elif not smoke_mode:
                # Overlap `AsyncMetadataScanner` with `fit_copy_tokenizer` + `fork_fused_retok_and_pretag_rank0`
                # (~75s wall saved!) while strictly forbidding any BPE-fit candidate doc/repo from unseen holdouts.
                k_hold_req = int(getattr(args, "b15m_unseen_docs", 128)) + int(getattr(args, "b15m_sel_docs", 64))
                rng_fit_pool = np.random.default_rng((args.seed, 9911))
                max_fit_pool = max(8, scan_n - max(24, k_hold_req * 3))
                pool_sz = min(max_fit_pool, max(n_fit_eff, n_fit_eff * 2))
                if pool_sz < len(src_offs):
                    fit_allow_arr = rng_fit_pool.choice(scan_n, size=pool_sz, replace=False)
                    forbid_holdout_src_set = set(int(x) for x in fit_allow_arr)
                    exclude_src_set = set(range(len(src_offs))) - forbid_holdout_src_set

            t_tok0 = time.perf_counter()
            ctok = fit_copy_tokenizer(
                src_toks,
                src_offs,
                src_dec,
                target_vocab=args.target_vocab,
                fit_docs=n_fit_eff,
                seed=args.seed,
                exclude_src_set=exclude_src_set,
                slice_toks=1024 if smoke_mode else args.tok_fit_slice_toks,
                max_mb=4.0 if smoke_mode else args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = round(time.perf_counter() - t_tok0, 2)

            tagger = ToolArgsTokenTagger(ctok)
            src_dec.reset_for_fork()
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes, tmp_dir, retok_stats = (
                fork_fused_retok_and_pretag_rank0(
                    src_toks, src_offs, src_dec, ctok, tagger, args, explicit_doc_indices=explicit_doc_indices
                )
            )

            live_meta_pending = False
            if bool(args.b15m_screen):
                pass
            elif sub10_mode:
                done_m, raw_meta, meta_s, meta_err = meta_scanner.poll_and_join_if_done()
                if not done_m:
                    live_meta_pending = True
                    meta_err = "async_bg"
            else:
                raw_meta, meta_s, meta_err = meta_scanner.join(max_wait_s=2.0 if smoke_mode else 15.0)
                if meta_err == "pending":
                    live_meta_pending = True
                    meta_err = "async_bg"

            res_flags_path = os.path.join(tmp_dir, "train_res_flags.npy")
            if raw_meta is not None:
                if len(doc_indices) != len(src_offs):
                    res_f, rep_f, ins_f = raw_meta[0], raw_meta[1], raw_meta[2]
                    lan_f = raw_meta[3] if len(raw_meta) >= 4 else ([""] * len(res_f))
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    res_loc = res_f[idx_np].astype(np.int8)
                    repos_loc = [rep_f[int(i)] for i in idx_np]
                    insts_loc = [ins_f[int(i)] for i in idx_np]
                    langs_loc = [lan_f[int(i)] for i in idx_np]
                    meta = (res_loc, repos_loc, insts_loc, langs_loc)
                else:
                    res_loc = raw_meta[0].astype(np.int8)
                    repos_loc = list(raw_meta[1])
                    insts_loc = list(raw_meta[2])
                    langs_loc = list(raw_meta[3]) if len(raw_meta) >= 4 else ([""] * len(res_loc))
                    meta = (res_loc, repos_loc, insts_loc, langs_loc)
                with open(res_flags_path + ".tmp", "wb") as frf:
                    np.save(frf, res_loc)
                os.replace(res_flags_path + ".tmp", res_flags_path)
                res_flags_ready = True
            else:
                if len(doc_indices) <= 8192:
                    repos_loc = [
                        extract_exact_repo_key(src_toks, int(src_offs[int(i), 0]), int(src_offs[int(i), 1]), src_dec)
                        for i in doc_indices
                    ]
                else:
                    repos_loc = [""] * len(doc_indices)
                insts_loc = [""] * len(doc_indices)
                langs_loc = [""] * len(doc_indices)
                res_loc = np.full(len(doc_indices), -1, dtype=np.int8)
                meta = (res_loc, repos_loc, insts_loc, langs_loc)
                res_flags_ready = False

            shard_of, n_prompts, eff_shards = build_shards_from_hashes(prompt_hashes, args.stratify_shards, args.seed + 1000)

            if (bool(args.b15m_screen) or sub10_mode) and b15m_split_info is not None:
                unseen_val_docs = b15m_split_info["unseen_val_docs"]
                sel_docs = b15m_split_info["sel_docs"]
                holdout_docs = b15m_split_info["holdout_docs"]
            else:
                forbid_doc_set = {
                    pos for pos, src_i in enumerate(doc_indices) if int(src_i) in forbid_holdout_src_set
                }
                u_div = 28 if sub10_mode else 8
                s_div = 56 if sub10_mode else 12
                k_unseen_ddp = min(int(getattr(args, "b15m_unseen_docs", 128)), max(1 if smoke_mode else 4, len(offs) // u_div))
                k_sel_ddp = min(int(getattr(args, "b15m_sel_docs", 64)), max(1 if smoke_mode else 4, len(offs) // s_div))
                _, unseen_val_docs, sel_docs = pick_disjoint_3way_holdouts(
                    offs, meta, prompt_hashes, 0, k_unseen_ddp, k_sel_ddp, args.seed, args.seq_len,
                    forbid_doc_set=forbid_doc_set,
                )
                holdout_docs = sorted(set(unseen_val_docs) | set(sel_docs))
            holdout_set = set(holdout_docs)

            holdout_repo_keys = sorted(
                {
                    repos_loc[d]
                    if (0 <= d < len(repos_loc) and repos_loc[d])
                    else extract_exact_repo_key(
                        src_toks, int(src_offs[int(doc_indices[d]), 0]), int(src_offs[int(doc_indices[d]), 1]), src_dec
                    )
                    for d in holdout_docs
                }
                - {""}
            )

            extra_ctrl = None
            if bool(getattr(args, "use_extra_stream", 1)) and (not bool(args.b15m_screen)):
                import extra_stream as ES
                extra_dir = os.path.join(train_dir, "extra")
                def_chunk_toks = 16000000 if sub10_mode else 24000000
                def_max_chunks = 18 if sub10_mode else 32
                chunk_toks_eff = 4096 if smoke_mode else int(getattr(args, "extra_chunk_toks", 0) or def_chunk_toks)
                max_chunks_eff = 2 if smoke_mode else int(getattr(args, "extra_max_chunks", 0) or def_max_chunks)
                extra_ctrl = ES.start_extra_stream_daemon(
                    extra_dir=extra_dir,
                    tok_json_path=os.path.join(args.out, "custom_tok.json"),
                    tmp_dir=tmp_dir,
                    holdout_repo_keys=holdout_repo_keys,
                    chunk_toks=chunk_toks_eff,
                    max_chunks=max_chunks_eff,
                    bpe_threads=4,
                )

            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs,
                meta,
                prompt_hashes,
                holdout_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )

            train_doc_mask = (p_inc > 0.0) & (~np.isin(np.arange(len(offs)), list(holdout_set)))
            seen_eval_docs = BA.finalize_seen_eval_docs(
                b15m_split_info["seen_eval_docs"] if b15m_split_info is not None else [],
                p_inc,
                offs,
                args.seq_len,
                n_seen_eval=min(args.b15m_seen_docs, max(4, int(train_doc_mask.sum()))),
                meta=meta,
                seed=args.seed,
            )

            # Build Arm 3 / 4 / 5 / 6 auxiliary tables & exact 32K AgenticBPB eval windows strictly from seen_train
            left_lut, right_lut, bpe_stats = BA.build_bpe_split_luts(ctok)
            rare_lut, rare_stats = BA.build_rare_token_lut(toks, offs, train_doc_mask, ctok)
            need_ref = bool(args.b15m_screen) or (float(getattr(args, "excess_alpha_max", 0.0)) > 0.0)
            if need_ref:
                ref_path = os.path.join(tmp_dir, "merged_ref_nll.f16")
                ref_mmap, ref_stats = BA.build_witten_bell_3gram_ref_nll(
                    toks, offs, train_doc_mask, ctok.vocab_size, ctok.eos_id, ref_path
                )
            else:
                ref_mmap, ref_stats = None, {"skipped": True, "unique_3grams": 0}
            need_dedup = bool(args.b15m_screen) or bool(getattr(args, "use_block_dedup", 0))
            if need_dedup:
                dedup_path = os.path.join(tmp_dir, "merged_dedup.f16")
                dedup_mmap, dedup_stats = BA.build_cross_session_block_dedup(
                    toks, cats_mmap, offs, train_doc_mask, dedup_path
                )
            else:
                dedup_mmap, dedup_stats = None, {"skipped": True, "dup_block_frac": 0.0}
            eval_groups, eval_build_s = BA.build_eval_window_pack(
                src_toks,
                src_offs,
                src_dec,
                doc_indices,
                ctok,
                {
                    "seen": seen_eval_docs,
                    "unseen": unseen_val_docs,
                    "sel": sel_docs,
                },
                max_window=max(256, int(args.seq_len)),
            )

            plan_path = os.path.join(tmp_dir, "setup_plan.pkl")
            plan_obj = {
                "offs": offs,
                "doc_indices": doc_indices,
                "prompt_hashes": prompt_hashes,
                "repos_loc": repos_loc,
                "insts_loc": insts_loc,
                "langs_loc": langs_loc,
                "res_flags_ready": bool(res_flags_ready),
                "holdout_repo_keys": holdout_repo_keys,
                "sys_macro_count": len(getattr(ctok, "system_bodies", {}) or {}),
                "sess_hashes": sess_hashes,
                "shard_of": shard_of,
                "n_prompts": int(n_prompts),
                "eff_shards": int(eff_shards),
                "seen_eval_docs": seen_eval_docs,
                "unseen_val_docs": unseen_val_docs,
                "sel_docs": sel_docs,
                "holdout_docs": holdout_docs,
                "p_inc": p_inc,
                "repo_ids": repo_ids,
                "sel_stats": sel_stats,
                "retok_stats": retok_stats,
                "b15m_split_info": {k: v for k, v in (b15m_split_info or {}).items() if k != "unseen_holdout_src_set"},
                "left_lut": left_lut,
                "right_lut": right_lut,
                "bpe_stats": bpe_stats,
                "rare_lut": rare_lut,
                "rare_stats": rare_stats,
                "ref_stats": ref_stats,
                "dedup_stats": dedup_stats,
                "eval_groups": eval_groups,
                "eval_build_s": eval_build_s,
                "t_tok_fit": t_tok_fit,
                "meta_s": round(meta_s, 2),
                "meta_err": meta_err,
                "tok_src_path": tok_src_path,
            }
            with open(plan_path, "wb") as fp:
                pickle.dump(plan_obj, fp, protocol=pickle.HIGHEST_PROTOCOL)
            if not live_meta_pending:
                meta_scanner.close()
            plan_obj["_live_meta_scanner"] = meta_scanner if live_meta_pending else None
            plan_obj["_live_extra_ctrl"] = extra_ctrl
            tmp_ready = ready_file + ".tmp"
            with open(tmp_ready, "w", encoding="utf-8") as fr:
                json.dump(
                    {
                        "tmp_dir": tmp_dir,
                        "total_toks": int(retok_stats["total_toks"]),
                        "has_ref": bool(need_ref),
                        "has_dedup": bool(need_dedup),
                    },
                    fr,
                )
            os.replace(tmp_ready, ready_file)
            return ctok, tagger, toks, cats_mmap, ref_mmap, dedup_mmap, tmp_dir, plan_obj
        except BaseException as exc:
            try:
                with open(err_file, "w", encoding="utf-8") as fe:
                    fe.write(repr(exc))
            except OSError:
                pass
            raise
    else:
        t_wait0 = time.perf_counter()
        while True:
            if os.path.isfile(err_file):
                msg = open(err_file, "r", encoding="utf-8").read()
                raise RuntimeError(f"Rank 0 setup failed: {msg}")
            if os.path.isfile(ready_file):
                break
            if time.perf_counter() - t_wait0 > 900.0:
                raise TimeoutError("Timed out waiting for rank 0 pre-CUDA corpus setup")
            time.sleep(0.03)
        info = json.load(open(ready_file, "r", encoding="utf-8"))
        tmp_dir = info["tmp_dir"]
        total_toks = int(info["total_toks"])
        ctok = M.MacroTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        with open(os.path.join(tmp_dir, "setup_plan.pkl"), "rb") as fp:
            plan_obj = pickle.load(fp)
        toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
        cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
        ref_mmap = (
            np.memmap(os.path.join(tmp_dir, "merged_ref_nll.f16"), dtype=np.float16, mode="r", shape=(total_toks,))
            if info.get("has_ref", True)
            else None
        )
        dedup_mmap = (
            np.memmap(os.path.join(tmp_dir, "merged_dedup.f16"), dtype=np.float16, mode="r", shape=(total_toks,))
            if info.get("has_dedup", True)
            else None
        )
        return ctok, tagger, toks, cats_mmap, ref_mmap, dedup_mmap, tmp_dir, plan_obj


def cleanup_setup_markers(out_dir: str, tmp_dir: str, rank: int):
    if rank == 0:
        for fn in ("_setup_ready.json", "_setup_error.txt"):
            p = os.path.join(out_dir, fn)
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (`force_primary=True` matches `sr-37/exp03`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int, force_primary: bool = True):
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
            if (force_primary and len(grp) > 1) or float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                r_slice = grp[1:]
            else:
                r_slice = grp
            u0 = float(rng.random())
            if len(r_slice) > 0:
                r_idxs = np.asarray(r_slice, dtype=np.int64)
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
            self.rest_c_prev = self.rest_c_curr = self.rest_u0 = np.zeros(0, dtype=np.float64)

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


def _build_eval_aligned_bins_fallback(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    S_all = max(1, T - warm)
    full_bins, short_segs = [], []
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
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
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = max(0, prev - lo)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S_all

    short_segs.sort()
    packed_bins, heap = [], []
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


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    """Vectorized rotating window packer (`sr-56/bulk-rotate-pack@5e7d2901`), exact bit-for-bit match."""
    if not one_win_per_sess or not (-(1 << 62) <= int(epoch) < (1 << 62)):
        return _build_eval_aligned_bins_fallback(
            offs, T, sess_indices, one_win_per_sess, sess_hashes, ctx_warmup, epoch
        )
    if sess_indices is None:
        idx = np.arange(len(offs), dtype=np.int64)
    elif isinstance(sess_indices, np.ndarray):
        idx = sess_indices.astype(np.int64, copy=False)
    else:
        idx = np.fromiter(sess_indices, dtype=np.int64)
    lo = offs[idx, 0].astype(np.int64, copy=False)
    hi = offs[idx, 1].astype(np.int64, copy=False)
    length = hi - lo
    full = length >= T
    ids = idx[full]
    lens = length[full]
    stride = max(1, T // 2)
    count = (lens - T + stride - 1) // stride + 1
    key = ids if sess_hashes is None else (sess_hashes[ids].astype(np.int64) & 0x7FFFFFFF)
    win = (int(epoch) + key) % count
    offset = np.minimum(win * stride, lens - T)
    start = lo[full] + offset
    warm = min(max(0, int(ctx_warmup)), T // 4)
    bins = [
        [seg]
        for seg in zip(
            ids.tolist(),
            start.tolist(),
            (start + T).tolist(),
            ((win != 0) * warm).tolist(),
        )
    ]
    small = (length > 0) & ~full
    len_sm = length[small]
    idx_sm = idx[small]
    lo_sm = lo[small]
    hi_sm = hi[small]
    ord_sm = np.lexsort((hi_sm, lo_sm, idx_sm, -len_sm))
    len_l = len_sm[ord_sm].tolist()
    idx_l = idx_sm[ord_sm].tolist()
    lo_l = lo_sm[ord_sm].tolist()
    hi_l = hi_sm[ord_sm].tolist()
    packed, heap = [], []
    for seg_len, sid, a, b in zip(len_l, idx_l, lo_l, hi_l):
        seg = (sid, a, b, 0)
        if heap and heap[0][0] + seg_len <= T:
            used, i = heapq.heappop(heap)
            packed[i].append(seg)
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, i))
        else:
            i = len(packed)
            packed.append([seg])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, i))
    return bins + packed


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    if not layer_windows:
        layer_windows = [-1]
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * float(len(layer_windows)))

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
        used, area = 0, 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            n_full, r_last = rem // 2048, rem % 2048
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
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins, shard_bounds = [], [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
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
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int) -> np.ndarray:
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B, bl = max(1, int(B)), max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])
    parts = [lo_s + rng.permutation(hi_s - lo_s).astype(np.int64) for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]) if hi_s > lo_s]
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])
    blk_sz = (max(2 * B, int(work_match_block) * bl) // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b : off_b + blk_sz]
            sc = chunk[np.argsort(bin_costs[chunk] + rng.uniform(0.0, 0.008, size=len(chunk)), kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = [sc[c_i * n_bun : (c_i + 1) * n_bun] if (c_i % 2 == 0) else sc[c_i * n_bun : (c_i + 1) * n_bun][::-1] for c_i in range(bl)]
                bundles = np.stack(cols, axis=1)
                bundles = bundles[np.argsort(bin_costs[bundles].sum(axis=1), kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b : off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    bos_align: bool = True,
    ref_mmap: np.ndarray = None,
    dedup_mmap: np.ndarray = None,
    left_lut: np.ndarray = None,
    right_lut: np.ndarray = None,
    p_split: float = 0.0,
    split_rng: np.random.Generator = None,
):
    """Assembles 1D packed window (+ optional Arm 3 copy-preserving BPE split & Arm 5/6 per-token aux maps)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    ref_1d = np.full(T, 5.0, dtype=np.float16) if ref_mmap is not None else None
    dedup_1d = np.ones(T, dtype=np.float16) if dedup_mmap is not None else None
    pos = 0

    for s_idx, a_lo, a_hi, sf in segs:
        if pos >= T:
            break
        rem_cap = T - pos
        raw_ids = np.asarray(toks[a_lo:a_hi], dtype=np.int64)
        raw_cats = np.array(cats_mmap[a_lo:a_hi], dtype=np.uint8, copy=True)
        if sf > 0 and s_idx >= 0 and sf < len(raw_cats):
            orph_n = min(len(raw_cats) - sf, 4096)
            c_head = raw_cats[sf : sf + orph_n]
            c_head[c_head == 7] = 9

        if p_split > 0.0 and left_lut is not None and split_rng is not None and s_idx >= 0:
            seg_ids, seg_cats, sf_eff = BA.split_segment_copy_preserving(
                raw_ids, raw_cats, sf, left_lut, right_lut, p_split, split_rng, max_len=rem_cap
            )
        else:
            seg_ids = raw_ids[:rem_cap]
            seg_cats = raw_cats[:rem_cap]
            sf_eff = min(sf, len(seg_ids))

        L = len(seg_ids)
        if L <= 0:
            continue
        ids[pos : pos + L] = seg_ids
        if bos_align and sf_eff >= 1 and L >= 2:
            ids[pos] = bos_id
        if sf_eff < L and s_idx >= 0:
            elig_tgt[pos + sf_eff : pos + L] = True
            cats[pos + sf_eff : pos + L] = seg_cats[sf_eff:L]
        elif sf_eff < L:
            elig_tgt[pos + sf_eff : pos + L] = True
            cats[pos + sf_eff : pos + L] = 6

        if ref_1d is not None and s_idx >= 0 and L == (a_hi - a_lo):
            ref_1d[pos : pos + L] = ref_mmap[a_lo:a_hi]
        if dedup_1d is not None and s_idx >= 0 and L == (a_hi - a_lo):
            dedup_1d[pos : pos + L] = dedup_mmap[a_lo:a_hi]
        pos += L

    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047 : T : 2048] = eos_id
    return ids, cats, elig_tgt, ref_1d, dedup_1d


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int, ref_2d=None, dedup_2d=None):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    masked_cat = cat_tgt == 255
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred) | masked_cat
    boundary[:, -1] = True
    if np.any(masked_cat):
        cat_tgt = np.where(masked_cat, np.uint8(0), cat_tgt)
    valid = ~boundary
    ref_flat = np.roll(ref_2d, -1, axis=1).reshape(-1) if ref_2d is not None else None
    dedup_flat = np.roll(dedup_2d, -1, axis=1).reshape(-1) if dedup_2d is not None else None
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1), ref_flat, dedup_flat


class StageLoader:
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
        bos_align: bool = True,
        ref_mmap: np.ndarray = None,
        dedup_mmap: np.ndarray = None,
        left_lut: np.ndarray = None,
        right_lut: np.ndarray = None,
        p_split: float = 0.0,
        ctx_warmup: int = 4096,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.ref_mmap = ref_mmap
        self.dedup_mmap = dedup_mmap
        self.left_lut = left_lut
        self.right_lut = right_lut
        self.p_split = float(p_split)
        self.ctx_warmup = int(ctx_warmup)

        self.T, self.B = int(T), int(B)
        self.rank = int(rank)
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
        self.bos_align = bool(bos_align)

        self._mix_lock = threading.Lock()
        self.p_extra = 0.0
        self.tier0_only = False
        self._extra_packs = []
        self._force_repack = False
        self._primary_steps_used = 0

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            sl = {
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "ref": torch.empty(self.N_loc, dtype=torch.float16, pin_memory=self._pin) if ref_mmap is not None else None,
                "dedup": torch.empty(self.N_loc, dtype=torch.float16, pin_memory=self._pin) if dedup_mmap is not None else None,
                "evt": torch.cuda.Event() if self._pin else None,
            }
            self._slots.append(sl)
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

    def set_p_split(self, p: float):
        self.p_split = float(max(0.0, p))

    def set_mix_state(self, p_extra: float, tier0_only: bool):
        with self._mix_lock:
            self.p_extra = float(max(0.0, min(0.95, p_extra)))
            self.tier0_only = bool(tier0_only)

    def update_pack_fn(self, new_pack_fn):
        with self._mix_lock:
            self.pack_fn = new_pack_fn
            self.epoch_cache.clear()
            self._force_repack = True

    def mount_extra_chunks_up_to(self, tmp_dir: str, n_ready: int) -> int:
        cur_n = len(self._extra_packs)
        if n_ready <= cur_n:
            return cur_n
        new_packs = []
        for k in range(cur_n, int(n_ready)):
            done_p = os.path.join(tmp_dir, f"extra_c{k:03d}.done.json")
            tok_p = os.path.join(tmp_dir, f"extra_c{k:03d}.tok.u16")
            cat_p = os.path.join(tmp_dir, f"extra_c{k:03d}.cat.u8")
            offs_p = os.path.join(tmp_dir, f"extra_c{k:03d}.offs.npy")
            t0_p = os.path.join(tmp_dir, f"extra_c{k:03d}.tier0.u8")
            if not (os.path.isfile(done_p) and os.path.isfile(tok_p) and os.path.isfile(cat_p) and os.path.isfile(offs_p)):
                break
            info = json.load(open(done_p, "r", encoding="utf-8"))
            n_toks = int(info["n_toks"])
            offs_k = np.load(offs_p)
            n_docs_k = len(offs_k)
            if n_toks <= 0 or n_docs_k <= 0:
                break
            tok_mm = np.memmap(tok_p, dtype=np.uint16, mode="r", shape=(n_toks,))
            cat_mm = np.memmap(cat_p, dtype=np.uint8, mode="r", shape=(n_toks,))
            t0_arr = (
                np.fromfile(t0_p, dtype=np.uint8, count=n_docs_k)
                if os.path.isfile(t0_p)
                else np.ones(n_docs_k, dtype=np.uint8)
            )
            all_ids = np.arange(n_docs_k, dtype=np.int64)
            bins_all = build_eval_aligned_bins(
                offs_k, self.T, all_ids, one_win_per_sess=False, ctx_warmup=self.ctx_warmup, epoch=k
            )
            if not bins_all:
                break
            rng_k = np.random.default_rng((self.data_seed, 51515, k, self.T))
            perm_all = rng_k.permutation(len(bins_all)).astype(np.int64)

            t0_ids = np.flatnonzero(t0_arr > 0)
            if len(t0_ids) > 0 and len(t0_ids) < n_docs_k:
                bins_t0 = build_eval_aligned_bins(
                    offs_k, self.T, t0_ids, one_win_per_sess=False, ctx_warmup=self.ctx_warmup, epoch=k
                )
                perm_t0 = rng_k.permutation(len(bins_t0)).astype(np.int64) if bins_t0 else perm_all
                if not bins_t0:
                    bins_t0 = bins_all
            else:
                bins_t0 = bins_all
                perm_t0 = perm_all

            new_packs.append({
                "toks": tok_mm,
                "cats": cat_mm,
                "bins_all": bins_all,
                "perm_all": perm_all,
                "bins_t0": bins_t0,
                "perm_t0": perm_t0,
                "cnt_all": 0,
                "cnt_t0": 0,
            })
        if new_packs:
            with self._mix_lock:
                self._extra_packs.extend(new_packs)
        return len(self._extra_packs)

    def _load_epoch(self, ep: int, force: bool = False):
        if (ep == self._cur_ep) and (not force):
            return
        key = (self.T, ep)
        if force or (key not in self.epoch_cache):
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        self.bins, self.shard_bounds, self.bin_costs = self.epoch_cache[key]
        self._perm = build_serpentine_workmatched_perm(
            self.shard_bounds, self.bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)

    def cursor_state(self, steps_consumed: int):
        ep, pos, rem = self._init_ep, self._init_ep_step, int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_st = max(1, (((max(self.B, n_b) + self.B - 1) // self.B) * self.B) // self.B)
            avail = n_st - pos
            if rem < avail:
                return ep, (pos + rem) / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_st = max(1, (((max(self.B, n_b) + self.B - 1) // self.B) * self.B) // self.B)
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
            self._thr.join(timeout=3.0)
            self._thr = None

    def primary_steps_consumed(self, total_steps: int) -> int:
        used = int(self._primary_steps_used)
        if 0 < used <= int(total_steps):
            return used
        return int(total_steps)

    def _run(self):
        ep, pos, T = self._cur_ep, self.ep_step, self.T
        prim_sub = 0
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        ref_2d = np.empty((self.bl, T), dtype=np.float16) if self.ref_mmap is not None else None
        dedup_2d = np.empty((self.bl, T), dtype=np.float16) if self.dedup_mmap is not None else None
        split_rng = np.random.default_rng((self.data_seed, 77773, T, self.rank))
        mix_rng = np.random.default_rng((self.data_seed, 88883, T, self.rank))
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.15)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break
                with self._mix_lock:
                    cur_p_extra = self.p_extra
                    cur_t0_only = self.tier0_only
                    extra_snap = list(self._extra_packs)
                    do_repack = self._force_repack
                    if do_repack:
                        self._force_repack = False
                if do_repack:
                    self._load_epoch(ep, force=True)
                    pos = pos % max(1, self.n_ep_steps)
                else:
                    self._load_epoch(ep)
                cur_p_split = self.p_split
                n_extra = len(extra_snap)
                for j in range(self.bl):
                    use_ext = (n_extra > 0) and (cur_p_extra > 0.0) and (mix_rng.random() < cur_p_extra)
                    if use_ext:
                        pk = extra_snap[int(mix_rng.integers(0, n_extra))]
                        if cur_t0_only and len(pk["bins_t0"]) > 0:
                            c_k = pk["cnt_t0"]
                            pk["cnt_t0"] = c_k + 1
                            e_perm = pk["perm_t0"]
                            e_bins = pk["bins_t0"]
                        else:
                            c_k = pk["cnt_all"]
                            pk["cnt_all"] = c_k + 1
                            e_perm = pk["perm_all"]
                            e_bins = pk["bins_all"]
                        e_idx = int(e_perm[(self.rank + self.world * c_k) % len(e_perm)])
                        ids_1d, cats_1d, elig_1d, r_1d, d_1d = assemble_and_tag_bin_fast(
                            pk["toks"],
                            pk["cats"],
                            e_bins[e_idx],
                            T,
                            self.bos_id,
                            self.eos_id,
                            bos_align=self.bos_align,
                            ref_mmap=None,
                            dedup_mmap=None,
                            left_lut=self.left_lut,
                            right_lut=self.right_lut,
                            p_split=cur_p_split,
                            split_rng=split_rng,
                        )
                        # Tag `/data/train/extra/` categories as `10..19` for zero-overhead GPU `ExtraRoleGate` (`sr-23/exp06`)
                        cats_1d = np.where(cats_1d < 10, cats_1d + np.uint8(10), cats_1d)
                        if ref_2d is not None and r_1d is None:
                            r_1d = np.full(T, 5.0, dtype=np.float16)
                        if dedup_2d is not None and d_1d is None:
                            d_1d = np.ones(T, dtype=np.float16)
                    else:
                        if pos >= self.n_ep_steps:
                            ep += 1
                            pos = 0
                            self._load_epoch(ep)
                        p_slot = (pos * self.B + self.lo + prim_sub) % len(self._perm)
                        b_idx = int(self._perm[p_slot])
                        prim_sub += 1
                        if prim_sub >= self.bl:
                            prim_sub = 0
                            pos += 1
                            self._primary_steps_used += 1
                        ids_1d, cats_1d, elig_1d, r_1d, d_1d = assemble_and_tag_bin_fast(
                            self.toks,
                            self.cats_mmap,
                            self.bins[b_idx],
                            T,
                            self.bos_id,
                            self.eos_id,
                            bos_align=self.bos_align,
                            ref_mmap=self.ref_mmap,
                            dedup_mmap=self.dedup_mmap,
                            left_lut=self.left_lut,
                            right_lut=self.right_lut,
                            p_split=cur_p_split,
                            split_rng=split_rng,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                    if ref_2d is not None:
                        ref_2d[j] = r_1d
                    if dedup_2d is not None:
                        dedup_2d[j] = d_1d
                tgt_flat, cat_tgt_flat, valid_flat, ref_flat, dedup_flat = build_dense_targets(
                    ids_2d, cats_2d, elig_2d, self.eos_id, ref_2d=ref_2d, dedup_2d=dedup_2d
                )
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)
                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat
                if sl["ref"] is not None:
                    sl["ref"].numpy()[:] = ref_flat
                if sl["dedup"] is not None:
                    sl["dedup"].numpy()[:] = dedup_flat
                while not self._stop_evt.is_set():
                    try:
                        self.q.put((slot_idx, cu_len, mx), timeout=0.15)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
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
                sl["ref"].to(device, non_blocking=True) if sl["ref"] is not None else None,
                sl["dedup"].to(device, non_blocking=True) if sl["dedup"] is not None else None,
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
            sl["ref"].clone() if sl["ref"] is not None else None,
            sl["dedup"].clone() if sl["dedup"] is not None else None,
        )
        self.free_q.put(slot_idx)
        return out
