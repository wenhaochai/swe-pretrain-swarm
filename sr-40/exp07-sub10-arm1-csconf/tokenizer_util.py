"""Tokenizer, parallel retokenization, 9-category role tagging, and Group B Broad-Data WSD sampling utilities.

Strictly operates on `--data/train` only (zero access to dev split, zero precomputed external artifacts).
"""
import base64
import collections
import hashlib
import heapq
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate

import numpy as np
import torch
import torch.distributed as dist

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
except Exception:
    _pa = None
    _pc = None

BOS_FALLBACK = 128000
EOS_FALLBACK = 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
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

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def find_source_tokenizer(data_dir: str) -> str:
    cands = [
        os.path.join(data_dir, "tokenizer", "tokenizer.json"),
        os.path.join(data_dir, "tokenizer.json"),
        os.path.join(os.path.dirname(os.path.abspath(data_dir)), "tokenizer", "tokenizer.json"),
        *DEFAULT_TOKENIZER_PATHS,
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find source tokenizer.json near {data_dir}")


SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n"


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = dict(system_bodies or {})
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all") if self.system_bodies else []
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        self._single_str = [b.decode("utf-8", errors="replace") for b in pb]
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def _split_system(self, text: str):
        if not self.system_bodies:
            return [], text
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        if not prefix:
            return self._enc.encode(rest, allowed_special="all")
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_array(self, text: str):
        """Native uint32 array encoding (sr-54/bpe-buffer, sr-56/macro-native-pool) with surrogate fallback."""
        prefix, rest = self._split_system(text)
        fn = getattr(self._enc, "encode_to_numpy", None)
        if fn is not None:
            try:
                tail = fn(rest, allowed_special="all")
                if not prefix:
                    return tail
                out = np.empty(len(prefix) + len(tail), dtype=np.uint32)
                out[:len(prefix)] = prefix
                out[len(prefix):] = tail
                return out
            except UnicodeEncodeError:
                pass
        tail_l = self._enc.encode(rest, allowed_special="all")
        return prefix + tail_l if prefix else tail_l

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t if p else t for p, t in zip(pref, tails)]

    def encode_array_batch(self, texts: list, num_threads: int = 4, pool=None) -> list:
        if getattr(self._enc, "encode_to_numpy", None) is None:
            return self.encode_batch(texts, num_threads=num_threads)
        if pool is not None:
            return list(pool.map(self.encode_array, texts))
        with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as ex:
            return list(ex.map(self.encode_array, texts))

    def decode(self, ids) -> str:
        n = len(ids)
        if n == 0:
            return ""
        if n == 1:
            return self._single_str[int(ids[0])]
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "system_bodies": self.system_bodies,
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        sb = d.get("system_bodies")
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies={k: int(v) for k, v in sb.items()} if sb else None,
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


def rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(getattr(tok, "system_bodies", {}).values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


# ----------------------------------------------- async streaming metadata scanner
_META_WORKER_CODE = r"""
import itertools, json, re, shutil, subprocess, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

def _iter_subproc(exe, file_path):
    proc = subprocess.Popen([exe, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=4194304)
    try:
        while True:
            buf = proc.stdout.read(4194304)
            if not buf:
                break
            yield buf
    finally:
        proc.stdout.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{exe} rc={proc.returncode}")

def iter_chunks(file_path):
    # 1. pigz (multi-threaded gzip, fastest when installed)
    if shutil.which("pigz"):
        try:
            yield from _iter_subproc("pigz", file_path)
            return
        except Exception:
            pass
    # 2. pyarrow C++ streaming gzip (>2x faster than single-threaded /usr/bin/gzip)
    try:
        import pyarrow as pa
        try:
            s = pa.input_stream(file_path, compression="gzip", buffer_size=16 * 1024 * 1024)
        except TypeError:
            s = pa.input_stream(file_path, compression="gzip")
        with s:
            while True:
                buf = s.read(4194304)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    # 3. /usr/bin/gzip fallback
    if shutil.which("gzip"):
        try:
            yield from _iter_subproc("gzip", file_path)
            return
        except Exception:
            pass
    # 4. Pure-Python zlib fallback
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

stream = iter_chunks(path)
init_chunks = []
first_line = bytearray()
for u in stream:
    init_chunks.append(u)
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
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 1024) else first_line[:1024])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 1024)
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
    lk = ml.group(1).decode("utf-8", "ignore").strip().lower().replace("\t", " ").replace("\n", " ") if ml else ""
    sk = ms.group(1).decode("utf-8", "ignore").strip().lower().replace("\t", " ").replace("\n", " ") if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\t{sk}\n")

all_chunks = itertools.chain(init_chunks, stream)
if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in all_chunks:
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        clen = len(chunk)
        while pos < clen:
            if need_hdr:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 1024:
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
    if hdr_buf:
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    for chunk in all_chunks:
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
                lk = str(d.get("language") or "").strip().lower().replace("\t", " ").replace("\n", " ")
                sk = str(d.get("task_source") or "").strip().lower().replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").strip().lower().replace("\t", " ").replace("\n", " ")
        sk = str(d.get("task_source") or "").strip().lower().replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 240.0):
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
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def join(self):
        if getattr(self, "_joined", False) or self._proc is None:
            if not getattr(self, "_joined", False):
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
                        if len(parts) >= 5:
                            langs[n_read] = parts[3]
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
            self._joined = True
            self._proc = None
            self.elapsed_s = time.perf_counter() - self._t0
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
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


class PackedBytes:
    """Native PyArrow gather for SourceDecoder's variable-length byte pieces (sr-54/source-decode)."""

    def __init__(self, pieces):
        offsets = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
        self.table = _pa.Array.from_buffers(
            _pa.large_binary(),
            len(pieces),
            [None, _pa.py_buffer(offsets), _pa.py_buffer(b"".join(pieces))],
        )

    def text(self, ids) -> str:
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        if len(idx) == 0:
            return ""
        keys = _pa.Array.from_buffers(_pa.uint32(), len(idx), [None, _pa.py_buffer(idx)])
        values = _pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
        if end == 0 or data is None:
            return ""
        return str(memoryview(data)[:end], "utf-8", "replace")


class SourceDecoder:
    """Fast byte-exact decoder for the source tokens.bin + tokenizer.json."""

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
        self._packed = PackedBytes(pb) if (_pa is not None and _pc is not None) else None
        self.bos_id = spec_s.get("<|begin_of_text|>", BOS_FALLBACK)
        self.eos_id = spec_s.get("<|end_of_text|>", EOS_FALLBACK)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._packed is not None:
            return self._packed.text(toks[lo:hi]), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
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
    target_vocab: int = 32768,
    fit_docs: int = 2800,
    seed: int = 0,
    pat_str: str = ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
    macro_tok: int = 0,
) -> CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer on `--data/train` ONLY."""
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

    # Train-only lossless scaffold-macro discovery (zero dev reads):
    #   macro_tok >= 1: recurring exact system prompt bodies (sr-53/system-body-token@d0609844)
    #   macro_tok >= 2: recurring non-argument bracketed scaffold status lines/prefixes (sr-39/exp11-b15m-macro2@5a8d252e)
    bodies = []
    scan_idxs = cand_idxs[:min(128, len(cand_idxs))]
    if int(macro_tok) >= 1 and src_dec.eot_id is not None and scan_idxs:
        sys_counts = collections.Counter()
        for idx in scan_idxs:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(SYSTEM_HEADER):
                    body = pref[len(SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
        bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    if int(macro_tok) >= 2 and len(scan_idxs) >= 16:
        pat_br = re.compile(r"\[[^\n\[\]]{20,80}\]")
        pat_pr = re.compile(r"\[[A-Za-z][A-Za-z0-9 _-]{12,50}: ")
        br_occ, br_docs = collections.Counter(), collections.Counter()
        pr_occ, pr_docs = collections.Counter(), collections.Counter()
        tc_arg_spans = []
        n_scan = len(scan_idxs)
        for idx in scan_idxs:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            s_full, _, _ = src_dec.decode_body(src_toks, lo, hi)
            e0 = s_full.find("<|eot_id|>")
            rest = s_full[e0 + len("<|eot_id|>"):] if e0 >= 0 else s_full
            non_tc_parts = []
            pos_tc = 0
            while True:
                a_tc = rest.find("<tool_call>", pos_tc)
                if a_tc < 0:
                    non_tc_parts.append(rest[pos_tc:])
                    break
                non_tc_parts.append(rest[pos_tc:a_tc])
                b_tc = rest.find("</tool_call>", a_tc + 11)
                if b_tc < 0:
                    tc_arg_spans.append(rest[a_tc:])
                    break
                tc_arg_spans.append(rest[a_tc:b_tc + 12])
                pos_tc = b_tc + 12
            clean = "".join(non_tc_parts)
            seen_b, seen_p = set(), set()
            for m in pat_br.finditer(clean):
                st = m.group(0)
                if not any(ch in st for ch in '<>"{}') and all(sp not in st for sp in specials):
                    br_occ[st] += 1
                    if st not in seen_b:
                        seen_b.add(st)
                        br_docs[st] += 1
            for m in pat_pr.finditer(clean):
                st = m.group(0)
                if not any(ch in st for ch in '<>"{}') and all(sp not in st for sp in specials):
                    pr_occ[st] += 1
                    if st not in seen_p:
                        seen_p.add(st)
                        pr_docs[st] += 1
        min_docs = max(6, int(0.40 * n_scan))
        min_occ = max(32, int(1.15 * n_scan))
        cands_br = [
            st for st, occ in sorted(br_occ.items(), key=lambda kv: -kv[1] * len(kv[0]))
            if br_docs[st] >= min_docs and occ >= min_occ
        ][:6]
        cands_pr = [
            st for st, occ in sorted(pr_occ.items(), key=lambda kv: -kv[1] * len(kv[0]))
            if pr_docs[st] >= min_docs and occ >= min_occ and not any(st in b for b in cands_br)
        ][:2]
        tc_joined = "\n".join(tc_arg_spans)
        for st in cands_br + cands_pr:
            if st not in special_set and st not in tc_joined:
                specials.append(st)
                special_set.add(st)

    chunks = []
    for s in texts:
        sc = s
        for b_sys in bodies:
            if b_sys in sc:
                sc = sc.replace(b_sys, "\n")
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

    body_map = {}
    for body in bodies:
        body_map[body] = nxt
        nxt += 1

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=body_map,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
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
    ctok: CopyTikTok,
    out_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
    retok_max_s: float = 45.0,
    max_docs_override: int = 0,
    doc_indices_override=None,
):
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if doc_indices_override is not None:
            di_arr = np.asarray(doc_indices_override, dtype=np.int64)
            n_use = len(di_arr)
            cal_mb_s = 0.0
        elif max_docs_override > 0:
            di_arr = None
            n_use = min(n_total, int(max_docs_override))
            cal_mb_s = 0.0
        else:
            di_arr = None
            cal_n = min(n_total, 24)
            cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            ctok.encode_array_batch(cal_texts, num_threads=threads_per_rank)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
            if est_wall_s <= retok_max_s:
                n_use = n_total
            else:
                frac = max(0.55, min(1.0, retok_max_s / est_wall_s))
                n_use = min(n_total, max(1, int(round(n_total * frac))))
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, out_dir)
        meta = [tmp_dir, int(n_use), float(cal_mb_s), di_arr]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use, cal_mb_s, di_arr = meta[0], int(meta[1]), float(meta[2]), meta[3]

    if di_arr is not None:
        doc_indices = np.asarray(di_arr, dtype=np.int64)
    else:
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

    with open(shard_path, "wb") as f_sh, ThreadPoolExecutor(max_workers=max(1, int(threads_per_rank))) as enc_pool:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_array_batch(texts, num_threads=threads_per_rank, pool=enc_pool)
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_ids = len(ids)
                n_i = n_ids + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if n_ids:
                    arr[pos:pos + n_ids] = ids
                    pos += n_ids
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


# 4-bit upper-nibble lower-bound distance thresholds (tokens) packed into cats.u8 for cat == 7 (args_copy).
# Low nibble (`val & 0x0F`) is the exact 9-class role category (0..8). High nibble (`val >> 4`) satisfies
# `nearest_prior_dist >= ORPHAN_DIST_THRESH[val >> 4]`, so `ORPHAN_DIST_THRESH[val >> 4] > rel_pos` guarantees
# a true causal window orphan (`nearest_prior_pos < a_lo`) with 0.00% false positives and 0 extra RAM/IO.
ORPHAN_DIST_THRESH = np.array(
    [0, 128, 256, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 16384, 20480, 24576, 28672, 32768],
    dtype=np.int32,
)


class ToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices."""

    def __init__(self, tok: CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf_id = tok.token_to_id("\n")
        # Any empty-byte token or token containing '<' could begin a split </think> delimiter; fall back to bytes.
        self._think_slow = np.array([(not p) or (b"<" in p) for p in tok.pb], dtype=bool)
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, conj_stats = build_transducer_conjugate_tables(tok, tok.vocab_size)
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
        """Exact fast path (sr-56/span-role-tagger) for canonical atomic <think>...</think> prefix."""
        if self.think_open is None or self.think_close is None or len(body) == 0:
            return 0
        i = int(body[0] == self.lf_id) if self.lf_id is not None else 0
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self._think_slow[body[i + 1:end]].any():
            return 0
        return end + int(end < len(body))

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

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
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
                    skip = self._think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    if len(body_ids) > 0:
                        b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)

                        pos = 0
                        if not skip and b_raw.startswith(b"\n"):
                            pos = 1
                        if not skip and b_raw.startswith(b"<think>", pos):
                            mt = THINK_B.match(b_raw, pos)
                            pos = mt.end() if mt else len(b_raw)

                        body_cat = loc_cat[skip:skip + len(body_ids)]
                        if pos:
                            body_cat[:int(ends.searchsorted(pos, side="right"))] = 3
                        for pattern, group, cat in ((TOOL_B, 0, 5), (ARGS_B, 1, 6)):
                            for match in pattern.finditer(b_raw, pos):
                                a, b = match.span(group)
                                i_s, j_s = ends.searchsorted((a, b), side="right")
                                body_cat[int(i_s):int(j_s)] = cat
                        body_cat[lens == 0] = 4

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

            # Pack exact nearest-prior-occurrence distance lower bound into high 4 bits of cat==7 (0 extra bytes!)
            if len(q_c) > 0 and is_copy.any():
                order = np.lexsort((q_c, u_c))
                u_s = u_c[order]
                q_s = q_c[order]
                same_u = u_s[1:] == u_s[:-1]
                if same_u.any():
                    prev_q = np.full(n_ids, -1, dtype=np.int64)
                    prev_q[q_s[1:][same_u]] = q_s[:-1][same_u]
                    arg_copy = arg_pos[is_copy]
                    i_copy = i_arg[is_copy]
                    pq_copy = prev_q[i_copy]
                    valid_pq = pq_copy >= 0
                    if valid_pq.any():
                        dist = i_copy[valid_pq] - pq_copy[valid_pq]
                        bkt = (np.searchsorted(ORPHAN_DIST_THRESH, dist, side="right") - 1).clip(0, 15).astype(np.uint8)
                        full_cat[arg_copy[valid_pq]] |= (bkt << 4)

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
            n_threads = min(4, max(1, (os.cpu_count() or 8) // max(1, world)))
            if (d1 - d0) < 32:
                n_threads = 1

            def _tag_range(a: int, b: int):
                buf_parts = []
                buf_start = int(offs[a, 0])
                buf_bytes = 0
                for s_idx in range(a, b):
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

            if n_threads <= 1:
                _tag_range(d0, d1)
            else:
                sub = np.linspace(d0, d1, n_threads + 1, dtype=np.int64)
                with ThreadPoolExecutor(max_workers=n_threads) as ex:
                    futs = [
                        ex.submit(_tag_range, int(sub[k]), int(sub[k + 1]))
                        for k in range(n_threads)
                        if int(sub[k + 1]) > int(sub[k])
                    ]
                    for fu in futs:
                        fu.result()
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
    n = len(offs)
    if n == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(n, dtype=np.int32), 0, 1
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


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` unseen-repo (preferring `resolved == 1`) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    k_holdout = min(k_holdout, max(2, n // 8))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    cands = []
    if meta is not None:
        res_arr, repos, _ = meta[0], meta[1], meta[2]
        rc = collections.Counter(r for r in repos if r)
        # Prefer singleton-repo resolved == 1 sessions first!
        cands = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and min_l <= lens[i] <= max_l]
        if len(cands) < k_holdout:
            extra_r = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and i not in set(cands)]
            cands.extend(extra_r)

    if len(cands) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen = set(cands)
        if meta is not None:
            res_arr = meta[0]
            extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and res_arr[i] == 1 and min_l <= lens[i] <= max_l and i not in seen]
            cands.extend(extra)
            seen.update(extra)
        if len(cands) < k_holdout:
            extra2 = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen]
            cands.extend(extra2)
            seen.update(extra2)
    if len(cands) < k_holdout:
        seen = set(cands)
        cands.extend(i for i in range(n) if lens[i] >= min_l and i not in seen)
    if not cands:
        return []

    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(cands)
    return sorted(int(x) for x in cands[:k_holdout])


def pick_matched_train_probe_docs(
    offs: np.ndarray, meta, holdout_docs: list, k_probe: int, seed: int, seq_len: int
):
    """Picks `k_probe` in-train `resolved == 1` docs matched in length range to `holdout_docs` for memorization-gap logging."""
    n = len(offs)
    hold_set = set(holdout_docs)
    if k_probe <= 0 or n - len(hold_set) < 4:
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    if meta is not None:
        res_arr = meta[0]
        pool = [i for i in range(n) if i not in hold_set and res_arr[i] == 1 and min_l <= lens[i] <= max_l]
    else:
        pool = []
    if len(pool) < k_probe:
        seen = set(pool) | hold_set
        pool.extend(i for i in range(n) if i not in seen and min_l <= lens[i] <= max_l)
    if len(pool) < k_probe:
        seen = set(pool) | hold_set
        pool.extend(i for i in range(n) if i not in seen)
    rng = np.random.default_rng((seed, 987654))
    rng.shuffle(pool)
    return sorted(int(x) for x in pool[:min(k_probe, len(pool))])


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
    res1_dup_rel: float = 0.90,
):
    """Group-B TM-SARS: Target-Matched Stratified Anti-Repetition Selection strictly excluding `holdout_set`.

    Dynamically estimates target `(language, task_source)` token shares `P_target(g)` strictly from
    `/data/train` `resolved == 1` sessions (zero hardcoded shares, zero dev split access) and allocates
    within-stratum PPS inclusion probabilities without the within-repo `mean_q` inversion bug.
    """
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)
    n_train = max(1, N - int(is_hold.sum()))

    if meta is not None:
        res_arr, repos, insts = meta[0], meta[1], meta[2]
        langs = meta[3] if len(meta) >= 5 else [""] * N
        srcs = meta[4] if len(meta) >= 5 else [""] * N
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * n_train)) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * n_train)) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * n_train)) and (len(set(non_empty_i)) < len(non_empty_i))
        strata_keys = [f"{langs[i]}|{srcs[i]}" if (langs[i] or srcs[i]) else "" for i in range(N)]
        non_empty_s = [s for i, s in enumerate(strata_keys) if s and not is_hold[i]]
        use_strata = use_res and (len(non_empty_s) >= int(0.5 * n_train)) and (len(set(non_empty_s)) >= 2)
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        langs = [""] * N
        srcs = [""] * N
        strata_keys = [""] * N
        use_repo = False
        use_res = False
        use_inst = False
        use_strata = False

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
        repo_map = {"__all__": 0}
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
        use_inst = len(by_inst) < n_train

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

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        if use_res:
            q_raw[(~is_prim) & (res_arr == 1)] *= float(res1_dup_rel)
            q_raw[(~is_prim) & (res_arr != 1)] *= float(dup_rel)
        else:
            q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    def _solve_pps(idx_arr: np.ndarray, scores_sub: np.ndarray, eff_sub: np.ndarray, target_toks: float) -> np.ndarray:
        avail = float(eff_sub.sum())
        if avail <= 0.0 or target_toks <= 0.0:
            return np.zeros(len(idx_arr), dtype=np.float32)
        if target_toks >= 0.995 * avail:
            return np.ones(len(idx_arr), dtype=np.float32)
        lo, hi = 0.0, 1e4
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.minimum(1.0, mid * scores_sub) * eff_sub)) < target_toks:
                lo = mid
            else:
                hi = mid
        return np.minimum(1.0, 0.5 * (lo + hi) * scores_sub).astype(np.float32)

    tot_eff = float(eff_L_train.sum())
    p_inc = np.zeros(N, dtype=np.float32)
    n_strata = 1

    if use_strata:
        s_map = {}
        s_ids = np.empty(N, dtype=np.int32)
        for i, sk in enumerate(strata_keys):
            k = sk if sk else "__other__"
            sid = s_map.get(k)
            if sid is None:
                sid = len(s_map)
                s_map[k] = sid
            s_ids[i] = sid
        n_strata = len(s_map)

        avail_g = np.bincount(s_ids, weights=eff_L_train, minlength=n_strata)
        res1_g = np.bincount(s_ids, weights=np.where(res_arr == 1, eff_L_train, 0.0), minlength=n_strata)
        res1_sum = float(res1_g.sum())
        if res1_sum > 0.0:
            p_tgt = res1_g / res1_sum
            # Maximum total target-matched pool achievable without saturating major (>=1%) target strata
            major_ratios = [avail_g[g] / p_tgt[g] for g in range(n_strata) if p_tgt[g] >= 0.01 and avail_g[g] > 0.0]
            b_max = min(major_ratios) if major_ratios else tot_eff
            b_max = min(b_max, tot_eff)
            b_tot = float(tier_a_frac) * b_max

            for g in range(n_strata):
                idx_g = np.flatnonzero((s_ids == g) & (~is_hold))
                if len(idx_g) == 0:
                    continue
                tgt_g = min(float(avail_g[g]), b_tot * float(p_tgt[g]))
                if tgt_g <= 0.0:
                    continue
                eff_g = eff_L_train[idx_g]
                if use_repo:
                    r_g = repo_ids[idx_g]
                    u_r, inv_r = np.unique(r_g, return_inverse=True)
                    rt_g = np.bincount(inv_r, weights=eff_g, minlength=len(u_r))
                    med_g = float(np.median(rt_g[rt_g > 0])) if np.any(rt_g > 0) else 1.0
                    rw_g = np.clip((np.maximum(rt_g, 1.0) / max(1.0, med_g)) ** (-repo_alpha), 0.25, 2.5)
                    scores_g = rw_g[inv_r] * q_raw[idx_g]
                else:
                    scores_g = q_raw[idx_g]
                p_inc[idx_g] = _solve_pps(idx_g, scores_g, eff_g, tgt_g)
        else:
            use_strata = False

    if not use_strata:
        if (not use_repo) and (not use_res) and (not use_inst):
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        else:
            idx_tr = np.flatnonzero(~is_hold)
            eff_tr = eff_L_train[idx_tr]
            if use_repo:
                rt = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
                pos_rt = rt[rt > 0]
                med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
                rw = np.clip((np.maximum(rt, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.25, 2.5)
                unk_rid = repo_map.get("__unknown__")
                if unk_rid is not None:
                    rw[unk_rid] = 1.0
                scores_tr = rw[repo_ids[idx_tr]] * q_raw[idx_tr]
            else:
                scores_tr = q_raw[idx_tr]
            p_inc[idx_tr] = _solve_pps(idx_tr, scores_tr, eff_tr, float(tier_a_frac) * tot_eff)

    p_inc[is_hold] = 0.0
    exp_kept = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    py_mask = np.array([l == "python" for l in langs], dtype=bool)
    py_kept = float(np.sum(p_inc[py_mask].astype(np.float64) * eff_L_train[py_mask])) if np.any(py_mask) else 0.0

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(exp_kept / 1e9, 4),
        "py_share": round(py_kept / max(1.0, exp_kept), 4) if np.any(py_mask) else -1.0,
        "use_strata": bool(use_strata),
        "n_strata": int(n_strata),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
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
            rem = []
            for idx in grp:
                if float(p_inc[idx]) >= 0.999999:
                    always_list.append(idx)
                else:
                    rem.append(idx)
            u0 = float(rng.random())
            if rem:
                r_idxs = np.asarray(rem, dtype=np.int64)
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
    one_win_per_sess: bool = False,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 1024,
    epoch: int = 0,
    jitter_windows: bool = True,
    seed: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions via Adaptive Multi-Window Tiling + Per-Epoch Offset Jitter.

    When `one_win_per_sess=False` (default, Group B anti-repetition):
      `>T` sessions receive `k = max(1, round(n / (T - warm)))` windows evenly spanning `[0, n - T]`
      with golden-ratio / per-epoch random start-offset jitter (`>= 87.5%` active loss tokens per window,
      eliminating both `27.5%` truncation loss and short-session over-repetition).
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    step_span = max(1, T - warm)
    phi = 0.6180339887498949
    rng = np.random.default_rng((int(seed), 77777 + int(epoch) * 1009))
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
            k_ep = int(epoch) % n_win
            n_even = (n_win + 1) // 2
            off_w = (2 * k_ep) if k_ep < n_even else (2 * (k_ep - n_even) + 1)
            w = (hv + off_w) % n_win
            if w == 0 and (not jitter_windows or int(epoch) == 0):
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1 and (not jitter_windows):
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                base_lo = 0 if w == 0 else (n - T if w == n_win - 1 else w * S)
                if jitter_windows and n > T:
                    max_j = min(S // 2, n - T)
                    if max_j > 0:
                        lo_min = max(0, base_lo - max_j // 2)
                        lo_max = min(n - T, base_lo + max_j // 2)
                        lo = int(rng.integers(lo_min, lo_max + 1)) if lo_max > lo_min else base_lo
                    else:
                        lo = base_lo
                else:
                    lo = min(base_lo, n - T)
                sf = 0 if lo == 0 else min(warm, lo)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
        else:
            # Adaptive Multi-Window Tiling + Golden-Ratio / Per-Epoch Offset Jitter
            k_win = max(1, int(round(n / step_span)))
            max_lo = n - T
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if k_win == 1:
                if jitter_windows and max_lo > 0:
                    u = ((hv * phi) + float(epoch) * phi) % 1.0
                    lo = int(round(u * max_lo))
                else:
                    lo = 0
                sf = 0 if lo == 0 else min(warm, lo)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
            else:
                j_lim = min(warm // 2, max(1, max_lo // (2 * k_win))) if (jitter_windows and epoch >= 1 and max_lo > 0) else 0
                for m in range(k_win):
                    base_lo = int(round(m * max_lo / (k_win - 1)))
                    if j_lim > 0:
                        lo_min = max(0, base_lo - j_lim)
                        lo_max = min(max_lo, base_lo + j_lim)
                        lo = int(rng.integers(lo_min, lo_max + 1)) if lo_max > lo_min else base_lo
                    else:
                        lo = base_lo
                    sf = 0 if lo == 0 else min(warm, lo)
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])

    if jitter_windows and len(short_segs) > 1:
        j_keys = rng.integers(-64, 65, size=len(short_segs))
        short_segs = [seg for _, seg in sorted(zip(j_keys, short_segs), key=lambda p: (p[1][0] + int(p[0]), p[1][1]))]
    else:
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
            tail = rem - n_full * 2048
            area += n_full * pad_2048_area + (_seg_area(tail) if tail > 0 else 0.0)
        costs[i] = area * inv_norm
    return costs
