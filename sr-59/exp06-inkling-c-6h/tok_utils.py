"""Tokenizer (`CopyTikTok`), transducer canonicalizer, pre-CUDA 64-worker fused setup,
9-category escape-aware `ToolArgsTokenTagger`, Group B dual-regime selection, and jittered eval-aligned bin packing.
"""
import collections
import glob
import hashlib
import heapq
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import tiktoken

BOS_ID = 128000
EOS_ID = 128001

ISO_HOMO_COPY_BPE_PAT = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)"""
    r"""|(?<=\\)(?:n|t|r|"|\\)"""
    r"""|(?<=\\\\)(?:n|t|r|"|\\)"""
    r"""|(?<=\\u)[0-9a-fA-F]{4}"""
    r"""|[^\r\n\p{L}\p{N}\\]?\p{L}+"""
    r"""|\p{N}{1,3}"""
    r"""| ?[^\s\p{L}\p{N}\\]+[\r\n]*"""
    r"""|\\+"""
    r"""|\s*[\r\n]+"""
    r"""|\s+(?!\S)"""
    r"""|\s+"""
)

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
_RE_CAT_GUTTER = re.compile(rb"^(?:\r?\n)?[ \t]{0,8}\d{1,6}\t$")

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


SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


class CopyTikTok:
    """Lossless byte-level tiktoken BPE tokenizer with optional recurring system-body macro tokens (sr-53@d0609844) and exact char offsets."""

    def __init__(self, pat_str, mergeable_ranks, special_tokens, vocab_size, bos_id, eos_id, system_bodies=None):
        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.vocab_size = int(vocab_size)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for raw_b, tid in self.mergeable_ranks.items():
            if 0 <= tid < self.vocab_size:
                pb[tid] = raw_b
        for s_str, tid in self.special_tokens.items():
            if 0 <= tid < self.vocab_size:
                pb[tid] = s_str.encode("utf-8")
        for body, tid in self.system_bodies.items():
            if 0 <= tid < self.vocab_size:
                pb[tid] = body.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self._special_id_set = set(self.special_tokens.values()) | set(self.system_bodies.values())
        self._id_to_special = {v: k for k, v in self.special_tokens.items()}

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

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b, None)

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_native(self, text: str):
        """Bit-exact native uint32 array encoding via tiktoken.encode_to_numpy (Group D: sr-54/bpe-buffer, sr-56/sr42-batch-buffer)."""
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                arr = enc_np(rest, allowed_special="all")
                if prefix:
                    return np.concatenate([np.asarray(prefix, dtype=arr.dtype), arr])
                return arr
            except UnicodeEncodeError:
                pass
        return prefix + self._enc.encode(rest, allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        import codecs
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        inc_dec = None
        for i, tid in enumerate(ids):
            if inc_dec is None:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    continue
                inc_dec = codecs.getincrementaldecoder("utf-8")("replace")
            s = inc_dec.decode(pb[tid], final=False)
            end = pos + len(s)
            out[i] = (pos, end)
            pos = end
            if not inc_dec.getstate()[0]:
                inc_dec = None
        if inc_dec is not None:
            s = inc_dec.decode(b"", final=True)
            if s:
                out[n - 1] = (out[n - 1][0], pos + len(s))
        return out

    def save(self, path: str):
        data = {
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "system_bodies": self.system_bodies,
            "merges_hex": [[k.hex(), v] for k, v in self.mergeable_ranks.items()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mr = {bytes.fromhex(k): int(v) for k, v in d["merges_hex"]}
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mr,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            system_bodies=d.get("system_bodies"),
        )


def _json_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 10:
            out.extend(b"\\n")
        elif ch == 9:
            out.extend(b"\\t")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 92:
            out.extend(b"\\\\")
        else:
            out.append(ch)
    return bytes(out)


def _json_unescape_bytes(b: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        if b[i] == 92 and i + 1 < n:
            nxt = b[i + 1]
            if nxt == 110:
                out.append(10); i += 2; continue
            if nxt == 116:
                out.append(9); i += 2; continue
            if nxt == 114:
                out.append(13); i += 2; continue
            if nxt == 34:
                out.append(34); i += 2; continue
            if nxt == 92:
                out.append(92); i += 2; continue
        out.append(b[i])
        i += 1
    return bytes(out)


def build_transducer_conjugate_tables(tok: CopyTikTok, vocab_size: int):
    """Builds exact raw <-> JSON-escaped canonicalizer LUT `canon_lut` (used for 9-cat tagging & SurfaceEmbedding)."""
    V = int(vocab_size)
    pb = tok.pb
    b2id = {}
    special_ids = getattr(tok, "_special_id_set", set())
    for tid in range(min(V, len(pb))):
        if tid in special_ids:
            continue
        b = pb[tid]
        if b and b not in b2id:
            b2id[b] = tid

    nl_id = b2id.get(b"\n", -1)
    canon_lut = np.arange(V, dtype=np.int64)
    n_esc1 = 0
    n_esc2 = 0
    n_gutter = 0
    for tid in range(min(V, len(pb))):
        if tid in special_ids:
            continue
        b = pb[tid]
        if not b:
            continue
        if nl_id >= 0 and _RE_CAT_GUTTER.match(b):
            canon_lut[tid] = nl_id
            n_gutter += 1
            continue
        u1 = _json_unescape_bytes(b)
        if u1 != b:
            u2 = _json_unescape_bytes(u1)
            if u2 != u1 and u2 in b2id:
                canon_lut[tid] = b2id[u2]
                n_esc2 += 1
            elif u1 in b2id:
                canon_lut[tid] = b2id[u1]
                n_esc1 += 1
    return canon_lut, {"n_esc1": n_esc1, "n_esc2": n_esc2, "n_gutter": n_gutter}


# ----------------------------------------------- async streaming metadata scanner
_META_WORKER_CODE = r"""
import json, re, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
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
    lk = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ").lower() if ml else ""
    sk = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ").lower() if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\t{sk}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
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
                lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").lower()
                sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ").lower()
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").lower()
        sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ").lower()
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit, retok, and Stage-1 GPU training."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 240.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._done = False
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
        else:
            self._done = True

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def _cleanup_tmp(self):
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass
        self._tmp_path = None

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
        self._proc = None
        self._done = True
        self._cleanup_tmp()

    def _parse_finished(self, err_b: bytes = b""):
        try:
            rc = self._proc.returncode if self._proc is not None else -1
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
            self.elapsed_s = time.perf_counter() - self._t0
            self._proc = None
            self._done = True
            self._cleanup_tmp()

    def try_join(self, wait_s: float = 0.0):
        """Non-blocking poll (optional short wait); returns (meta, elapsed_s, err, done)."""
        if self._done or self._proc is None:
            self._done = True
            return self.result, self.elapsed_s, self.error, True
        rc = self._proc.poll()
        if rc is None and wait_s > 0.0:
            try:
                self._proc.wait(timeout=float(wait_s))
                rc = self._proc.returncode
            except subprocess.TimeoutExpired:
                rc = None
        if rc is None:
            elapsed = time.perf_counter() - self._t0
            if elapsed > self.timeout_s + 5.0:
                self.close()
                self.error = f"timeout>{self.timeout_s:.0f}s"
                self.elapsed_s = elapsed
                return None, elapsed, self.error, True
            return None, elapsed, None, False
        err_b = b""
        if self._proc.stderr is not None:
            try:
                err_b = self._proc.stderr.read()
            except Exception:
                pass
        meta, elapsed, err = self._parse_finished(err_b)
        return meta, elapsed, err, True

    def join(self):
        if self._done or self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
        try:
            _, err_b = self._proc.communicate(timeout=rem)
        except subprocess.TimeoutExpired:
            self.close()
            self.error = f"timeout>{self.timeout_s:.0f}s"
            self.elapsed_s = time.perf_counter() - self._t0
            return None, self.elapsed_s, self.error
        return self._parse_finished(err_b)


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
    """Fast byte-exact decoder for source tokens.bin + tokenizer.json."""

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
        self.bos_id = spec_s.get("<|begin_of_text|>", BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        # Group D (sr-54/decoder-corpus@f4d73f6b): 2.7-3.7x bit-exact PyArrow PackedBytes gather for decode_body
        self._packed_table = None
        try:
            import itertools
            import pyarrow as pa
            import pyarrow.compute as pc

            offs_b = np.fromiter(itertools.accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._packed_pa = pa
            self._packed_pc = pc
            self._packed_table = pa.Array.from_buffers(
                pa.large_binary(), len(pb), [None, pa.py_buffer(offs_b), pa.py_buffer(b"".join(pb))]
            )
        except Exception:
            self._packed_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._packed_table is not None:
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            pa = self._packed_pa
            keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
            values = self._packed_pc.take(self._packed_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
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
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = ISO_HOMO_COPY_BPE_PAT,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
) -> CopyTikTok:
    """Fits a lossless CopyTikTok byte-level BPE tokenizer on `/data/train` only."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    n_avail = len(src_offs)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [int(ci) for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(range(n_avail))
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

    chunks = []
    for s in texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    # Compress only repeatedly observed exact complete system bodies (sr-53/system-body-token@d0609844).
    # Header and EOT stay literal; unrecognized system bodies fall back seamlessly to literal BPE.
    sys_counts = collections.Counter()
    sys_samples = []
    if src_dec.eot_id is not None:
        for idx in cand_idxs[:128]:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[slo:min(shi, slo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, slo, slo + int(ends[0]))
                if pref.startswith("<|begin_of_text|>"):
                    pref_s = pref[len("<|begin_of_text|>"):]
                else:
                    pref_s = pref
                if pref_s.startswith(SYSTEM_HEADER):
                    body = pref_s[len(SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
                        if len(sys_samples) < 4:
                            sys_samples.append(pref + "<|eot_id|>\n")
    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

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

    ctok = CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
        system_bodies=system_bodies,
    )

    for s in texts[:min(8, len(texts))] + sys_samples:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)
    # Cap /dev/shm at <=512 MiB so multi-GB retok + extra shards never consume Linux cgroup RAM (N8 fix)
    cands = ("/dev/shm", tempfile.gettempdir(), fallback_parent) if est_bytes <= (512 << 20) else (tempfile.gettempdir(), fallback_parent)
    for base in cands:
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=fallback_parent if os.path.isdir(fallback_parent) else None)


class ToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices.

    Categories (`0..8`):
      0: tool_dead  (<tool_response> tokens never reused in later tool_args)
      1: sys        (system prompt)
      2: user       (user prompt)
      3: think_dead (<think> tokens never reused in later tool_args)
      4: reply      (assistant natural-language reply outside <think>/<tool_call>)
      5: tc_shell   (<tool_call> JSON envelope outside arguments payload)
      6: args_synth (novel tool_args token whose 2-gram was NOT seen earlier raw or escaped)
      7: args_copy  (copied tool_args token whose 2-gram WAS seen earlier raw or escaped)
      8: copy_src   (<tool_response> or <think> antecedent token matched by a later tool_args 2-gram)
    """

    def __init__(self, tok: CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        # Group D (sr-56/span-role-tagger@7614aa51): atomic <think>...</think> fast path + inverted span slices
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf_id = tok.token_to_id("\n")
        self._slow_lt = np.array([(not p) or (b"<" in p) for p in tok.pb], dtype=bool)
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        canon_lut, conj_stats = build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    def _think_prefix(self, body: np.ndarray) -> int:
        if self.think_open is None or self.think_close is None or len(body) == 0:
            return 0
        i = int(self.lf_id is not None and body[0] == self.lf_id)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self._slow_lt[body[i + 1:end]].any():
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
                        body_cat[:ends.searchsorted(pos, side="right")] = 3
                    for pattern, group, cat in ((TOOL_B, 0, 5), (ARGS_B, 1, 6)):
                        for match in pattern.finditer(b_raw, pos):
                            a, b = match.span(group)
                            i_s, j_s = ends.searchsorted((a, b), side="right")
                            body_cat[i_s:j_s] = cat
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
    if tagger is None or not tagger.enabled or len(head) == 0:
        return -1
    sh_pos = np.flatnonzero(head == tagger.sh_id)
    for p in sh_pos:
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def _compute_doc_hashes_from_arr(arr: np.ndarray, tagger) -> tuple:
    n = len(arr)
    head = arr[:min(n, 4096)]
    end_u = _find_first_asst_pos(head, tagger)
    if end_u < 0 and n > 4096:
        head = arr[:min(n, 32768)]
        end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return ph, sh


def _pre_cuda_fused_worker(
    w_idx: int,
    my_docs: np.ndarray,
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    tok_out_path: str,
    tagger: ToolArgsTokenTagger,
    tmp_dir: str,
):
    ctok_w = CopyTikTok.load(tok_out_path)
    bos_id, eos_id = ctok_w.bos_id, ctok_w.eos_id
    n_mine = len(my_docs)
    lens_w = np.empty(n_mine, dtype=np.int64)
    ph_w = np.empty(n_mine, dtype=np.uint64)
    sh_w = np.empty(n_mine, dtype=np.uint64)

    u16_path = os.path.join(tmp_dir, f"w_{w_idx}.u16")
    u8_path = os.path.join(tmp_dir, f"w_{w_idx}.u8")
    tok_parts = []
    cat_parts = []
    buf_toks = 0
    with open(u16_path, "wb") as f_t, open(u8_path, "wb") as f_c:
        for k in range(n_mine):
            idx = int(my_docs[k])
            s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
            ids = ctok_w.encode_native(s)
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
            ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            ph, sh = _compute_doc_hashes_from_arr(arr, tagger)
            lens_w[k] = n_i
            ph_w[k] = np.uint64(ph)
            sh_w[k] = np.uint64(sh)
            tok_parts.append(arr)
            cat_parts.append(c_arr)
            buf_toks += n_i
            if buf_toks >= (4 << 20):
                f_t.write(np.concatenate(tok_parts).tobytes())
                f_c.write(np.concatenate(cat_parts).tobytes())
                tok_parts.clear()
                cat_parts.clear()
                buf_toks = 0
        if tok_parts:
            f_t.write(np.concatenate(tok_parts).tobytes())
            f_c.write(np.concatenate(cat_parts).tobytes())
    np.savez(os.path.join(tmp_dir, f"w_{w_idx}_meta.npz"), lens=lens_w, ph=ph_w, sh=sh_w)


def resolve_train_and_tokenizer(data_arg: str):
    """Resolves `train_dir` and source `tokenizer.json` whether `--data` is `/data` or `/data/train`."""
    data_abs = os.path.abspath(data_arg)
    if os.path.isfile(os.path.join(data_abs, "tokens.bin")):
        train_dir = data_abs
        root_dir = os.path.dirname(data_abs)
    else:
        train_dir = os.path.join(data_abs, "train")
        root_dir = data_abs
    cands = [
        os.path.join(root_dir, "tokenizer", "tokenizer.json"),
        os.path.join(root_dir, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer", "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
    ]
    tok_json_path = None
    for p in cands:
        if os.path.isfile(p):
            tok_json_path = p
            break
    if tok_json_path is None:
        try:
            from nanotb import common as NC
            tok_json_path = str(NC.data_tokenizer(data_arg))
        except Exception:
            tok_json_path = cands[0]
    return train_dir, tok_json_path


def run_pre_cuda_fused_setup(args, pre_rank: int):
    """Pre-CUDA 64-worker fused tokenize + 9-cat tag + hash + metadata setup on rank 0 BEFORE CUDA/NCCL init."""
    train_dir, tok_json_path = resolve_train_and_tokenizer(args.data)
    os.makedirs(args.out, exist_ok=True)
    run_tag = os.environ.get("MASTER_PORT", "29500")
    sentinel = os.path.join(args.out, f".pre_cuda_setup_{run_tag}.json")
    sentinel_tmp = sentinel + ".tmp"

    if pre_rank == 0:
        t0 = time.perf_counter()
        src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
        src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
        n_total = len(src_offs)

        meta_scanner = AsyncMetadataScanner(train_dir, n_total, timeout_s=args.meta_timeout_s)
        src_dec = SourceDecoder(tok_json_path)

        t_fit0 = time.perf_counter()
        ctok = fit_copy_tokenizer(
            src_toks=src_toks,
            src_offs=src_offs,
            src_dec=src_dec,
            target_vocab=args.custom_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            pat_str=ISO_HOMO_COPY_BPE_PAT,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
        )
        tok_out_path = os.path.join(args.out, "copy_tokenizer.json")
        ctok.save(tok_out_path)
        fit_s = round(time.perf_counter() - t_fit0, 2)
        tagger = ToolArgsTokenTagger(ctok)

        # Quick calibration to estimate retok speed and pick doc budget within retok_max_s
        cal_docs = min(24, n_total)
        t_c0 = time.perf_counter()
        cal_bytes = 0
        for i in range(cal_docs):
            s, _, _ = src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))
            cal_bytes += len(s.encode("utf-8"))
            _ = ctok.encode_native(s)
        cal_s = max(1e-4, time.perf_counter() - t_c0)
        cal_mb_s = (cal_bytes / (1024 * 1024)) / cal_s

        n_cpu = max(1, os.cpu_count() or 8)
        n_workers = min(max(1, int(args.pre_cuda_workers)), n_cpu, max(1, n_total))
        est_tot_bytes = int(len(src_toks) * 4.2)
        est_full_s = (est_tot_bytes / (1024 * 1024)) / max(1.0, cal_mb_s * max(1.0, 0.55 * n_workers))
        max_docs_cap = int(getattr(args, "retok_max_docs", 0) or 0)
        if max_docs_cap > 0 and max_docs_cap < n_total:
            rng = np.random.default_rng(args.seed + 7777)
            doc_indices = np.sort(rng.choice(n_total, size=max_docs_cap, replace=False)).astype(np.int64)
        elif est_full_s <= float(args.retok_max_s) or n_total <= 512:
            doc_indices = np.arange(n_total, dtype=np.int64)
        else:
            frac = max(0.08, min(1.0, float(args.retok_max_s) / max(1e-3, est_full_s)))
            n_keep = max(min(n_total, 256), int(n_total * frac))
            rng = np.random.default_rng(args.seed + 7777)
            doc_indices = np.sort(rng.choice(n_total, size=n_keep, replace=False)).astype(np.int64)

        doc_lens_src = (src_offs[doc_indices, 1] - src_offs[doc_indices, 0]).astype(np.int64)
        est_kept_toks = int(doc_lens_src.sum())
        tmp_dir = _pick_retok_dir(est_kept_toks * 3, args.out)

        order = np.argsort(-doc_lens_src)
        loads = np.zeros(n_workers, dtype=np.int64)
        buckets = [[] for _ in range(n_workers)]
        for oi in order:
            w = int(np.argmin(loads))
            buckets[w].append(int(doc_indices[oi]))
            loads[w] += int(doc_lens_src[oi])

        t_r0 = time.perf_counter()
        ctx = multiprocessing.get_context("fork")
        procs = []
        active_ws = []
        for w in range(n_workers):
            if not buckets[w]:
                continue
            active_ws.append(w)
            my_arr = np.asarray(buckets[w], dtype=np.int64)
            p = ctx.Process(
                target=_pre_cuda_fused_worker,
                args=(w, my_arr, src_toks, src_offs, src_dec, tok_out_path, tagger, tmp_dir),
            )
            p.start()
            procs.append((w, my_arr, p))

        for w, _, p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"pre-CUDA fused worker {w} exited with code {p.exitcode}")

        # Merge shards in canonical doc order (grouped by worker, mapping back to doc_indices order)
        merged_toks_path = os.path.join(tmp_dir, "merged.u16")
        merged_cats_path = os.path.join(tmp_dir, "merged_cats.u8")
        doc_ids_list, lens_list, ph_list, sh_list = [], [], [], []
        with open(merged_toks_path, "wb") as f_tok, open(merged_cats_path, "wb") as f_cat:
            for w, my_arr, _ in procs:
                mz = np.load(os.path.join(tmp_dir, f"w_{w}_meta.npz"))
                doc_ids_list.append(my_arr)
                lens_list.append(mz["lens"])
                ph_list.append(mz["ph"])
                sh_list.append(mz["sh"])
                u16_p = os.path.join(tmp_dir, f"w_{w}.u16")
                u8_p = os.path.join(tmp_dir, f"w_{w}.u8")
                with open(u16_p, "rb") as s_t:
                    shutil.copyfileobj(s_t, f_tok, length=16 << 20)
                with open(u8_p, "rb") as s_c:
                    shutil.copyfileobj(s_c, f_cat, length=16 << 20)
                os.unlink(u16_p)
                os.unlink(u8_p)
                os.unlink(os.path.join(tmp_dir, f"w_{w}_meta.npz"))

        final_doc_indices = np.concatenate(doc_ids_list)
        all_lens = np.concatenate(lens_list)
        all_ph = np.concatenate(ph_list)
        all_sh = np.concatenate(sh_list)
        ends = np.cumsum(all_lens, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        if len(ends) > 1:
            starts[1:] = ends[:-1]
        offs = np.stack([starts, ends], axis=1)
        total_toks = int(ends[-1]) if len(ends) else 0
        retok_s = round(time.perf_counter() - t_r0, 2)

        meta_full, meta_s, meta_err, meta_done = meta_scanner.try_join(0.15)
        has_meta = meta_full is not None
        meta_pending = not meta_done
        if has_meta:
            res_full, repos_full, insts_full, langs_full, srcs_full = meta_full
            res_sub = res_full[final_doc_indices]
            repos_sub = [repos_full[int(i)] for i in final_doc_indices]
            insts_sub = [insts_full[int(i)] for i in final_doc_indices]
            langs_sub = [langs_full[int(i)] for i in final_doc_indices]
            srcs_sub = [srcs_full[int(i)] for i in final_doc_indices]
            meta_sub = (res_sub, repos_sub, insts_sub, langs_sub, srcs_sub)
        else:
            res_sub = np.full(len(offs), -1, dtype=np.int8)
            meta_sub = None

        if meta_pending and args.holdout_docs > 0:
            pool_k = min(max(args.holdout_docs * 2, 64), max(0, len(offs) // 4))
            holdout_pool, probe_pool = pick_unseen_holdout_and_probe_docs(
                offs, meta_sub, all_ph, pool_k, args.seed, args.seq_len
            )
            holdout_docs = holdout_pool[:args.holdout_docs]
            train_probe_docs = probe_pool[:args.holdout_docs]
            holdout_set = set(holdout_pool)
        else:
            holdout_docs, train_probe_docs = pick_unseen_holdout_and_probe_docs(
                offs, meta_sub, all_ph, args.holdout_docs, args.seed, args.seq_len
            )
            holdout_pool = list(holdout_docs)
            holdout_set = set(holdout_docs)

        # Dual Group B selection plans: broad plateau vs resolved-aligned cooldown
        p_inc_plat, repo_ids, plat_stats = compute_selection_plan(
            offs, meta_sub, all_ph, holdout_set, args.seq_len,
            one_win_per_sess=bool(args.plat_one_win),
            tier_a_frac=float(args.plat_tier_a_frac),
            repo_alpha=float(args.repo_alpha),
            res0_rel=float(args.plat_res0_rel),
            dup_rel=float(args.plat_dup_rel),
        )
        p_inc_cool, _, cool_stats = compute_selection_plan(
            offs, meta_sub, all_ph, holdout_set, args.seq_len,
            one_win_per_sess=bool(args.cool_one_win),
            tier_a_frac=float(args.cool_tier_a_frac),
            repo_alpha=float(args.repo_alpha),
            res0_rel=float(args.cool_res0_rel),
            dup_rel=float(args.cool_dup_rel),
        )

        np.save(os.path.join(tmp_dir, "offs.npy"), offs)
        np.save(os.path.join(tmp_dir, "prompt_hashes.npy"), all_ph)
        np.save(os.path.join(tmp_dir, "sess_hashes.npy"), all_sh)
        np.save(os.path.join(tmp_dir, "p_inc_plat.npy"), p_inc_plat)
        np.save(os.path.join(tmp_dir, "p_inc_cool.npy"), p_inc_cool)
        np.save(os.path.join(tmp_dir, "repo_ids.npy"), repo_ids)
        np.save(os.path.join(tmp_dir, "resolved.npy"), res_sub)

        holdout_repo_keys = (
            sorted({repos_sub[int(d)] for d in holdout_set if repos_sub[int(d)]})
            if has_meta
            else []
        )

        info = {
            "tmp_dir": tmp_dir,
            "tok_path": tok_out_path,
            "total_toks": total_toks,
            "n_docs": int(len(offs)),
            "n_total_docs": int(n_total),
            "vocab_size": int(ctok.vocab_size),
            "bos_id": int(ctok.bos_id),
            "eos_id": int(ctok.eos_id),
            "holdout_docs": [int(x) for x in holdout_docs],
            "holdout_pool": [int(x) for x in holdout_pool],
            "holdout_repo_keys": holdout_repo_keys,
            "train_probe_docs": [int(x) for x in train_probe_docs],
            "fit_s": fit_s,
            "retok_s": retok_s,
            "meta_s": round(meta_s, 2),
            "meta_err": meta_err,
            "has_meta": has_meta,
            "meta_pending": meta_pending,
            "setup_total_s": round(time.perf_counter() - t0, 2),
            "n_workers": int(len(active_ws)),
            "plat_stats": plat_stats,
            "cool_stats": cool_stats,
            "conj_stats": tagger.conj_stats,
        }
        with open(sentinel_tmp, "w", encoding="utf-8") as f:
            json.dump(info, f)
        os.replace(sentinel_tmp, sentinel)
        if meta_pending:
            info["_meta_scanner"] = meta_scanner
            info["_final_doc_indices"] = final_doc_indices
        return info
    else:
        t_wait = time.perf_counter()
        while not os.path.isfile(sentinel):
            if time.perf_counter() - t_wait > 600.0:
                raise TimeoutError(f"rank {pre_rank} timed out waiting for {sentinel}")
            time.sleep(0.05)
        with open(sentinel, "r", encoding="utf-8") as f:
            return json.load(f)


def pick_unseen_holdout_and_probe_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks `k_holdout` unseen-repo (preferring resolved=1) validation docs AND matched `k_holdout` seen resolved=1 train probe docs."""
    n = len(offs)
    if k_holdout <= 0 or n < max(64, k_holdout * 4):
        return [], []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    res_arr = meta[0] if meta is not None else np.full(n, -1, dtype=np.int8)
    repos = meta[1] if meta is not None else [""] * n

    rc = collections.Counter(r for r in repos if r)
    # Priority 1: singleton-repo AND resolved==1
    sing_res1 = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and min_l <= lens[i] <= max_l]
    # Priority 2: any singleton-repo
    sing_any = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and i not in set(sing_res1)]
    cands = sing_res1 + sing_any
    if len(cands) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen_c = set(cands)
        extra_r1 = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and res_arr[i] == 1 and min_l <= lens[i] <= max_l and i not in seen_c]
        cands.extend(extra_r1)
        seen_c.update(extra_r1)
        extra_any = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen_c]
        cands.extend(extra_any)
    if len(cands) < k_holdout:
        seen_c = set(cands)
        cands.extend(i for i in range(n) if lens[i] >= min_l and i not in seen_c)

    rng = np.random.default_rng((seed, 271828))
    if len(sing_res1) >= k_holdout:
        rng.shuffle(sing_res1)
        holdout = sorted(int(x) for x in sing_res1[:k_holdout])
    else:
        tail = cands[len(sing_res1):]
        rng.shuffle(tail)
        holdout = sorted(int(x) for x in (sing_res1 + tail)[:k_holdout])

    hold_set = set(holdout)
    # Matched seen train probe set (strictly disjoint from holdout, preferring resolved==1 in same length band)
    probe_r1 = [i for i in range(n) if i not in hold_set and res_arr[i] == 1 and min_l <= lens[i] <= max_l]
    if len(probe_r1) < k_holdout:
        probe_r1 = [i for i in range(n) if i not in hold_set and min_l <= lens[i] <= max_l]
    rng_p = np.random.default_rng((seed, 314159))
    rng_p.shuffle(probe_r1)
    train_probe = sorted(int(x) for x in probe_r1[:min(k_holdout, len(probe_r1))])
    return holdout, train_probe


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
    """Target-Matched Stratified Anti-Repetition Selection (TM-SARS, fixes sr-37 within-repo inversion bug).

    Dynamically estimates target `(language, task_source)` token shares from `/data/train` `resolved==1`
    sessions and allocates PPS inclusion probabilities within each stratum using `res=1` + `res=0` data
    without cancelling `res0_rel` on `res0`-only repos. Gracefully falls back when metadata is absent.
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
        res_arr = meta[0]
        repos = meta[1]
        insts = meta[2]
        langs = meta[3] if len(meta) >= 5 else [""] * N
        srcs = meta[4] if len(meta) >= 5 else [""] * N
        n_tr = max(1, N - len(holdout_set))
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * n_tr)) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * n_tr)) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * n_tr)) and (len(set(non_empty_i)) < len(non_empty_i))
        non_empty_ls = [(langs[i], srcs[i]) for i in range(N) if (langs[i] or srcs[i]) and not is_hold[i]]
        use_strat = use_res and (len(non_empty_ls) >= int(0.5 * n_tr)) and (len(set(non_empty_ls)) >= 2)
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        langs = [""] * N
        srcs = [""] * N
        use_repo = use_res = use_inst = use_strat = False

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
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        lang_shares = {}
    elif use_strat:
        # Target-Matched Stratified PPS (sr-43 TM-SARS): match resolved==1 (language, task_source) token mix
        strata = collections.defaultdict(list)
        for i in range(N):
            if not is_hold[i]:
                strata[(langs[i], srcs[i])].append(i)
        r1_mass = {}
        cap_mass = {}
        for gk, idxs in strata.items():
            idx_a = np.asarray(idxs, dtype=np.int64)
            cap_mass[gk] = float(eff_L_train[idx_a].sum())
            r1_mass[gk] = float(eff_L_train[idx_a[res_arr[idx_a] == 1]].sum())
        tot_r1 = max(1.0, sum(r1_mass.values()))
        p_tgt = {gk: r1_mass[gk] / tot_r1 for gk in strata}

        # Largest feasible total epoch token budget that preserves exact P_target on every non-tiny stratum
        b_max = tot_eff
        for gk, pt in p_tgt.items():
            if pt >= 0.01 and cap_mass[gk] > 0.0:
                b_max = min(b_max, cap_mass[gk] / pt)
        b_tot = float(tier_a_frac) * b_max

        p_inc = np.zeros(N, dtype=np.float32)
        for gk, idxs in strata.items():
            idx_a = np.asarray(idxs, dtype=np.int64)
            target_g = min(cap_mass[gk], b_tot * p_tgt[gk])
            if target_g <= 0.0:
                continue
            if target_g >= 0.995 * cap_mass[gk]:
                p_inc[idx_a] = 1.0
                continue
            # Within-stratum repo balancing (never compares Python repos against tiny Rust/Java repos)
            if use_repo:
                rids_g = repo_ids[idx_a]
                uniq_r, inv_r = np.unique(rids_g, return_inverse=True)
                rt_g = np.bincount(inv_r, weights=eff_L_train[idx_a], minlength=len(uniq_r))
                med_g = float(np.median(rt_g[rt_g > 0])) if np.any(rt_g > 0) else 1.0
                rw_g = np.clip((np.maximum(rt_g, 1.0) / max(1.0, med_g)) ** (-repo_alpha), 0.20, 2.5)[inv_r]
            else:
                rw_g = np.ones(len(idx_a), dtype=np.float64)
            # No division by mean_q[repo]: res0_rel is preserved faithfully even on res0-only repos!
            sc_g = rw_g * q_raw[idx_a]
            el_g = eff_L_train[idx_a]
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * sc_g) * el_g)) < target_g:
                    lo = mid
                else:
                    hi = mid
            p_inc[idx_a] = np.minimum(1.0, 0.5 * (lo + hi) * sc_g).astype(np.float32)
        p_inc[is_hold] = 0.0

        # Report achieved language shares for rank-0 telemetry
        exp_by_lang = collections.defaultdict(float)
        exp_tot = 0.0
        for i in range(N):
            if not is_hold[i] and p_inc[i] > 0.0:
                w_i = float(p_inc[i]) * float(eff_L_train[i])
                exp_by_lang[langs[i] or "unk"] += w_i
                exp_tot += w_i
        lang_shares = {k: round(v / max(1.0, exp_tot), 4) for k, v in sorted(exp_by_lang.items(), key=lambda kv: -kv[1])[:6]}
    else:
        # Unstratified fallback (still fixes sr-37 within-repo cancellation of res0_rel)
        repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
        if use_repo:
            pos_rt = repo_toks[repo_toks > 0]
            med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
            repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.20, 2.5)
        else:
            repo_w = np.ones(n_repos, dtype=np.float64)
        score = repo_w[repo_ids] * q_raw
        score[is_hold] = 0.0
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
        lang_shares = {}

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "use_strat": bool(use_strat),
        "n_repos_tot": int(n_repos),
        "lang_shares": lang_shares,
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (strictly excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
        self.N = len(p_inc)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in holdout_set and p_inc[i] > 0.0:
                by_repo[int(repo_ids[i])].append(i)

        rng = np.random.default_rng((int(seed), 424242))
        rest_idx_parts, rest_cp_parts, rest_cc_parts, rest_u0_parts = [], [], [], []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            u0 = float(rng.random())
            r_idxs = np.asarray(grp, dtype=np.int64)
            ps = p_inc[r_idxs].astype(np.float64)
            cc = np.cumsum(ps)
            cp = np.empty_like(cc)
            cp[0] = 0.0
            cp[1:] = cc[:-1]
            rest_idx_parts.append(r_idxs)
            rest_cp_parts.append(cp)
            rest_cc_parts.append(cc)
            rest_u0_parts.append(np.full(len(r_idxs), u0, dtype=np.float64))

        self.always_idx = np.zeros(0, dtype=np.int64)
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
    ctx_warmup: int = 8192,
    epoch: int = 0,
    window_jitter: bool = True,
):
    """Packs `<=T` sessions intact and `>T` sessions with per-epoch window-offset jitter (anti-memorization)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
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
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                jit = ((hv * 2654435761 + int(epoch) * 1013904223) & 0x7FFFFFFF) % max(1, S // 4) if (window_jitter and epoch > 0) else 0
                lo = min(n - T, w * S + jit)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        else:
            # Golden-Phase Exact Partition Tiling (credits sr-19 #30a4279):
            # Stride = T - warm (warm=T/8: 2048@16K, 4096@32K) gives +48%@16K / +21%@32K more supervised tokens
            # per GPU FLOP vs S=T/2 while forming an exact 1x disjoint partition of [0, n) with >=warm left context
            # on every interior window, and golden-ratio boundary shift across epoch >= 1.
            w_eff = max(1, min(warm, T // 4))
            stride = max(1, T - w_eff)
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if window_jitter and epoch > 0 and stride >= 4:
                phi_u = (float(epoch) * 0.6180339887498949 + (hv % 1000003) / 1000003.0) % 1.0
                shift = int(phi_u * (stride // 2))
            else:
                shift = 0
            lo, prev = 0, 0
            first_win = True
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = prev - lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                if first_win and shift > 0:
                    lo = max(1, prev - w_eff - shift)
                    first_win = False
                else:
                    lo = max(1, prev - w_eff)
                    first_win = False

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


def compute_directed_pmi_svd(
    toks,
    offs: np.ndarray,
    holdout_set: set[int],
    vocab_size: int,
    eos_id: int,
    rank: int = 64,
    max_toks: int = 8_000_000,
    min_count: int = 2,
    shift_k: float = 1.0,
    seed: int = 0,
    device=None,
):
    """Directed +1 Positive-PMI randomized sparse SVD strictly from non-holdout training tokens.

    Credits: Levy & Goldberg (2014), sr-51 #2fc674f, sr-57 #1ef4f49, sr-12 #e032d28.
    Returns `(U_pmi, V_pmi)` FP32 tensors of shape `[vocab_size, rank]` (U * sqrt(S), V * sqrt(S)) on CPU.
    """
    import math
    import torch

    V = int(vocab_size)
    r = max(1, min(int(rank), V - 2))
    eos = int(eos_id)
    n_docs = len(offs)
    train_docs = [i for i in range(n_docs) if i not in holdout_set]
    if not train_docs:
        train_docs = list(range(n_docs))

    # Evenly strided sample of training docs up to `max_toks` (zero holdout / zero dev reads)
    total_tr_toks = int(sum(int(offs[i, 1] - offs[i, 0]) for i in train_docs))
    stride = max(1, total_tr_toks // max(1, int(max_toks)))
    u_parts, v_parts = [], []
    uni = np.zeros(V, dtype=np.float64)
    collected = 0
    for idx in range(0, len(train_docs), stride):
        d = train_docs[idx]
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        if hi - lo < 2:
            continue
        arr = np.asarray(toks[lo:hi], dtype=np.int64)
        if collected + len(arr) > max_toks and collected > 0:
            arr = arr[: max(2, int(max_toks) - collected)]
        np.add.at(uni, arr, 1.0)
        u_d = arr[:-1]
        v_d = arr[1:]
        ok = (u_d != eos) & (v_d != eos)
        if ok.any():
            u_parts.append(u_d[ok])
            v_parts.append(v_d[ok])
        collected += len(arr)
        if collected >= max_toks:
            break

    if not u_parts:
        z = torch.zeros((V, r), dtype=torch.float32)
        return z, z.clone()

    u = np.concatenate(u_parts)
    v = np.concatenate(v_parts)
    total = float(len(u))
    pairs = u * V + v
    uniq_p, cnts = np.unique(pairs, return_counts=True)
    if int((cnts >= min_count).sum()) >= max(64, r * 8):
        keep_c = cnts >= min_count
        uniq_p, cnts = uniq_p[keep_c], cnts[keep_c]
    ru = uniq_p // V
    rv = uniq_p % V
    pmi = np.log((cnts * total) / np.maximum(uni[ru] * uni[rv], 1.0)) - math.log(max(float(shift_k), 1e-6))
    keep = pmi > 0.0
    if not keep.any():
        z = torch.zeros((V, r), dtype=torch.float32)
        return z, z.clone()
    ru, rv, val = ru[keep], rv[keep], pmi[keep].astype(np.float32)

    dev = torch.device(device) if device is not None else torch.device("cpu")
    idx_t = torch.from_numpy(np.stack([ru, rv], axis=0)).to(device=dev, dtype=torch.long)
    val_t = torch.from_numpy(val).to(device=dev, dtype=torch.float32)
    mat = torch.sparse_coo_tensor(idx_t, val_t, (V, V), device=dev).coalesce()
    mat_t = mat.transpose(0, 1).coalesce()

    g = torch.Generator(device=dev).manual_seed(int(seed))
    k_over = min(V - 1, r + 16)
    Q = torch.randn((V, k_over), generator=g, dtype=torch.float32, device=dev)
    Q, _ = torch.linalg.qr(torch.sparse.mm(mat, Q), mode="reduced")
    for _ in range(3):
        Z, _ = torch.linalg.qr(torch.sparse.mm(mat_t, Q), mode="reduced")
        Q, _ = torch.linalg.qr(torch.sparse.mm(mat, Z), mode="reduced")
    B = torch.sparse.mm(mat_t, Q).t()
    Ub, S, Vt = torch.linalg.svd(B, full_matrices=False)
    U = (Q @ Ub)[:, :r]
    S = S[:r].clamp(min=0.0)
    V_mat = Vt[:r, :].t()
    sq = S.sqrt()[None, :]
    return (U * sq).detach().cpu().contiguous(), (V_mat * sq).detach().cpu().contiguous()


def apply_pmi_init(model, U_pmi, V_pmi) -> int:
    """Row-masked norm-preserving overwrite of private slice `[0..r]` (`r <= D//2`, disjoint from `SurfaceEmbedding`).
    Leaves rare/uncovered tokens untouched so zero-rows never corrupt rare embeddings or inflate covered-row RMS.
    """
    import torch

    if U_pmi is None or V_pmi is None:
        return 0
    D = int(model.embed.weight.shape[1])
    r = min(int(U_pmi.shape[1]), D // 2)
    if r <= 0:
        return 0
    with torch.no_grad():
        for W, F_mat in ((model.embed.weight, U_pmi[:, :r]), (model.lm_head.weight, V_pmi[:, :r])):
            f_t = F_mat.to(device=W.device, dtype=torch.float32)
            nz = f_t.pow(2).sum(dim=1) > 1e-12
            if not bool(nz.any().item()):
                continue
            f_rms = f_t[nz].pow(2).mean().sqrt()
            if float(f_rms.item()) <= 1e-8:
                continue
            cur_rms = W[nz, :r].float().pow(2).mean().sqrt().clamp(min=1e-8)
            W[nz, :r] = (f_t[nz] * (cur_rms / f_rms)).to(W.dtype)
    return r

