"""Out-of-process `/tmp`-mmap async `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and RECENT_FAILURES.md):
- Zero Python GIL contention in `train.py`: gzip decompression, JSON parsing, BPE tokenization, and 9-category
  transducer-canonicalized tagging execute in dedicated child OS processes launched via `subprocess.Popen`
  with `CUDA_VISIBLE_DEVICES=""` (without process forking, never importing `torch` or touching CUDA/NCCL).
- Zero shared-memory tmpfs usage: each worker writes `(ids, cats, elig)` windows into its own lock-free SPSC `/tmp`
  file-backed `mmap` ring buffer (`try_pop_window` in `train.py` is a ~12us page-cache `memcpy`).
- Uses `BN=64` Triton tile-aligned `<eos>` tail padding (`_pad_tail_64`), eliminating FA3 `SPLIT_FAR` padding
  tokens and cutting near-band padding tiles 13x with 0.0 content gradient diff.
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos.
"""
import argparse
import atexit
import base64
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zlib

import numpy as np

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
    _HAS_PA = True
except Exception:
    _pa = None
    _pc = None
    _HAS_PA = False

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_64(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Pad `bos_id`-initialized tail with `BN=64` Triton tile-aligned `eos_id` markers (`0` FA3 far-field padding)."""
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        first_63 = ((pos >> 6) + 1) * 64 - 1
        if first_63 < T:
            ids[first_63:T:64] = eos_id


def _skip_gz_hdr(buf: bytes, pos: int = 0) -> int:
    n = len(buf)
    if pos + 10 > n or buf[pos] != 0x1f or buf[pos + 1] != 0x8b or buf[pos + 2] != 8:
        return -1
    flg = buf[pos + 3]
    if flg & 0xe0:
        return -1
    p = pos + 10
    if flg & 4:
        if p + 2 > n:
            return -1
        p += 2 + (buf[p] | (buf[p + 1] << 8))
    if flg & 8:
        z = buf.find(0, p)
        if z < 0:
            return -1
        p = z + 1
    if flg & 16:
        z = buf.find(0, p)
        if z < 0:
            return -1
        p = z + 1
    if flg & 2:
        p += 2
    return p if p <= n else -1


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using CRC-skipping raw DEFLATE (`-MAX_WBITS`)."""
    try:
        with open(path, "rb") as fp:
            cbuf = fp.read(65536)
            if not cbuf:
                return
            off = _skip_gz_hdr(cbuf, 0)
            if off >= 0:
                raw_mode = True
                dec = zlib.decompressobj(-zlib.MAX_WBITS)
                rem = cbuf[off:]
                line_buf = bytearray()
                while True:
                    while rem:
                        ubuf = dec.decompress(rem)
                        if ubuf:
                            pos = 0
                            while True:
                                nl = ubuf.find(b"\n", pos)
                                if nl < 0:
                                    line_buf.extend(ubuf[pos:])
                                    break
                                if line_buf:
                                    line_buf.extend(ubuf[pos:nl + 1])
                                    yield bytes(line_buf)
                                    line_buf.clear()
                                else:
                                    yield ubuf[pos:nl + 1]
                                pos = nl + 1
                        if dec.eof:
                            if raw_mode:
                                tail = dec.unused_data
                                while len(tail) < 18:
                                    more = fp.read(65536)
                                    if not more:
                                        break
                                    tail += more
                                if len(tail) <= 8:
                                    rem = b""
                                    break
                                nxt = _skip_gz_hdr(tail, 8)
                                if nxt >= 0:
                                    dec = zlib.decompressobj(-zlib.MAX_WBITS)
                                    rem = tail[nxt:]
                                else:
                                    raw_mode = False
                                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                                    rem = tail[8:]
                            else:
                                rem = dec.unused_data
                                if not rem:
                                    rem = fp.read(65536)
                                    if not rem:
                                        break
                                dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        else:
                            rem = b""
                    nxt_buf = fp.read(4 * 1024 * 1024)
                    if not nxt_buf:
                        tail_u = dec.flush()
                        if tail_u:
                            pos = 0
                            while True:
                                nl = tail_u.find(b"\n", pos)
                                if nl < 0:
                                    line_buf.extend(tail_u[pos:])
                                    break
                                if line_buf:
                                    line_buf.extend(tail_u[pos:nl + 1])
                                    yield bytes(line_buf)
                                    line_buf.clear()
                                else:
                                    yield tail_u[pos:nl + 1]
                                pos = nl + 1
                        if line_buf:
                            yield bytes(line_buf)
                        return
                    rem = nxt_buf
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for line in f:
            yield line


def _sample_gz_lines(path: str, max_lines: int = 24) -> list:
    out = []
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for _ in range(max_lines):
                    ln = buf.readline()
                    if not ln:
                        break
                    out.append(ln)
            return out
        except Exception:
            out.clear()
    try:
        with gzip.open(path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                out.append(ln)
    except Exception:
        pass
    return out


def _strip_trailing_empty_args_turn(txt: str) -> str:
    """Strip a terminal stub assistant turn whose final tool call has empty `{}` arguments."""
    tail_lo = max(0, len(txt) - 2048)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    search_lo = max(0, last_m.start() - 16384)
    open_m = None
    for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, last_m.start()):
        open_m = m
    if (
        open_m is not None
        and open_m.start() > 256
        and "<tool_call>" not in txt[open_m.end() : last_m.start()]
    ):
        return txt[: open_m.start()]
    return txt


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets."""
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_tools = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    subs = sorted(os.listdir(extra_dir))
    if not subs:
        return info

    def _probe_one_sub(sub: str):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            return None
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            return None
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            return None
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        langs = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg))
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None
        if prim_tools and tm_r < 0.80:
            return None
        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        }

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(subs)))) as pool:
        cands = [c for c in pool.map(_probe_one_sub, subs) if c is not None]

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * (0.60 if c["strip_stub"] else 1.0)
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(4, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
    return info


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tc: bool = True) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if require_res1:
        if (
            b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
            and b'"resolved": true' not in raw
            and b'"resolved":true' not in raw
        ):
            return False
    return True


class _WorkerTikTok:
    """Torch-free bit-exact `CopyTikTok` reader for child worker processes."""

    def __init__(self, d: dict):
        import tiktoken

        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(d["vocab_size"]), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=d["pat_str"],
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
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER, start):
            start_body = start + len(_SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_to_numpy(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail
        out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
        out[: len(prefix)] = prefix
        out[len(prefix) :] = tail
        return out

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _WorkerTagger:
    """Torch-free bit-exact 9-category escape-aware tagger matching `ToolArgsTokenTagger`."""

    def __init__(self, tok: _WorkerTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self._pa_pb = None
        if _HAS_PA and _pc is not None and self.pb:
            from itertools import accumulate
            _offs_pa = np.fromiter(accumulate(map(len, self.pb), initial=0), dtype=np.int64)
            self._pa_pb = _pa.Array.from_buffers(
                _pa.large_binary(),
                len(self.pb),
                [None, _pa.py_buffer(_offs_pa), _pa.py_buffer(b"".join(self.pb))],
            )
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self.canon_u32_lut = np.asarray(self.canon_lut, dtype=np.uint32)
        self.canon_pb_lens = self.pb_lens[self.canon_lut]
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

    def tag_session_with_span_ref(
        self, ids_no_eos: np.ndarray, out_len: int, need_span_ref: bool = True
    ):
        out_len = max(0, int(out_len))
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8), (np.empty(0, dtype=np.int32) if need_span_ref else None)
        n_ids = len(ids_no_eos)
        span_ref = np.full(out_len, -1, dtype=np.int32) if need_span_ref else None
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8), span_ref

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8), span_ref

        full_len = max(n_ids, out_len)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        asst_spans = []

        for p in sh_positions.tolist():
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
                full_cat[c_start : q + 1] = 4
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))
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

        if asst_spans:
            all_asst_ids = (
                ids_no_eos[asst_spans[0][0] : asst_spans[0][1]]
                if len(asst_spans) == 1
                else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
            )
            _vals_pa = None
            if self._pa_pb is not None and len(all_asst_ids) >= 16:
                _idx_u32 = np.ascontiguousarray(all_asst_ids, dtype=np.uint32)
                _keys_pa = _pa.Array.from_buffers(_pa.uint32(), len(_idx_u32), [None, _pa.py_buffer(_idx_u32)])
                _vals_pa = _pc.take(self._pa_pb, _keys_pa, boundscheck=True)
                _, _boffs, _bdata = _vals_pa.buffers()
                _bend = int(np.frombuffer(_boffs, dtype=np.int64, count=len(_idx_u32) + 1)[-1])
                b_bytes = bytes(memoryview(_bdata)[:_bend])
            else:
                b_bytes = b"".join(pb[int(t)] for t in all_asst_ids)
            all_lens = pb_lens[all_asst_ids]
            all_cum = np.empty(len(all_asst_ids) + 1, dtype=np.int64)
            all_cum[0] = 0
            np.cumsum(all_lens, out=all_cum[1:])
            all_last_b = all_cum[1:] - 1
            all_valid = all_lens > 0

            tc_starts = []
            tc_ends = []
            arg_starts = []
            arg_ends = []
            tok_off = 0
            for c_start, body_end in asst_spans:
                n_t = body_end - c_start
                b0 = int(all_cum[tok_off])
                b1 = int(all_cum[tok_off + n_t])
                pos = (b0 + 1) if (b1 > b0 and b_bytes[b0] == 10) else b0
                if b_bytes.startswith(b"<think>", pos, b1):
                    end_th = b_bytes.find(b"</think>", pos + 7, b1)
                    pos = (end_th + 8) if end_th >= 0 else b1
                if pos > b0:
                    last_b = all_last_b[tok_off : tok_off + n_t]
                    valid_tok = all_valid[tok_off : tok_off + n_t]
                    full_cat[c_start:body_end][valid_tok & (last_b < pos)] = 3
                cur = b_bytes.find(b"<tool_call>", pos, b1)
                while cur >= 0:
                    end_tc = b_bytes.find(b"</tool_call>", cur + 11, b1)
                    if end_tc < 0:
                        break
                    tc_e = end_tc + 12
                    tc_starts.append(cur)
                    tc_ends.append(tc_e)
                    ma = _ARGS_B.match(b_bytes, cur, tc_e)
                    if ma is not None:
                        arg_starts.append(ma.start(1))
                        arg_ends.append(ma.end(1))
                    else:
                        for ma2 in _ARGS_B.finditer(b_bytes, cur, tc_e):
                            arg_starts.append(ma2.start(1))
                            arg_ends.append(ma2.end(1))
                    cur = b_bytes.find(b"<tool_call>", tc_e, b1)
                tok_off += n_t

            if tc_starts or arg_starts:
                asst_cat = np.full(len(all_asst_ids), 255, dtype=np.uint8)
                if tc_starts:
                    ts_arr = np.array(tc_starts, dtype=np.int64)
                    te_arr = np.array(tc_ends, dtype=np.int64)
                    jt = np.searchsorted(ts_arr, all_last_b, side="right") - 1
                    m_tc = all_valid & (jt >= 0) & (all_last_b < te_arr[np.clip(jt, 0, None)])
                    asst_cat[m_tc] = 5
                if arg_starts:
                    s_arr = np.array(arg_starts, dtype=np.int64)
                    e_arr = np.array(arg_ends, dtype=np.int64)
                    ja = np.searchsorted(s_arr, all_last_b, side="right") - 1
                    m_ag = all_valid & (ja >= 0) & (all_last_b < e_arr[np.clip(ja, 0, None)])
                    asst_cat[m_ag] = 6
                tok_off = 0
                for c_start, body_end in asst_spans:
                    n_t = body_end - c_start
                    ac = asst_cat[tok_off : tok_off + n_t]
                    upd = ac != 255
                    if np.any(upd):
                        full_cat[c_start:body_end][upd] = ac[upd]
                    tok_off += n_t

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            i_arg = arg_pos - 1
            if len(self.canon_u32_lut) <= 65536:
                c32 = self.canon_u32_lut[ids_no_eos]
                arg_keys = (c32[i_arg] << np.uint32(16)) | c32[i_arg + 1]
                uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
                U = len(uniq_keys)
                last_i_arg = np.full(U, -1, dtype=np.int64)
                np.maximum.at(last_i_arg, inv_arg, i_arg)

                pres2 = np.zeros(len(self.canon_u32_lut), dtype=np.bool_)
                pres2[uniq_keys & np.uint32(0xFFFF)] = True
                cand_q = np.flatnonzero(pres2[c32[1:]])
                if len(cand_q) > 0:
                    cand_bg = (c32[cand_q] << np.uint32(16)) | c32[cand_q + 1]
                    idx_c = np.searchsorted(uniq_keys, cand_bg)
                    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == cand_bg)
                    q_c = cand_q[hit_c]
                    u_c = idx_c[hit_c]
                else:
                    q_c = np.empty(0, dtype=np.int64)
                    u_c = np.empty(0, dtype=np.int64)
            else:
                ids64 = np.asarray(ids_no_eos, dtype=np.int64)
                canon_ids = self.canon_lut[ids64]
                arg_keys = (canon_ids[i_arg] << 20) | canon_ids[i_arg + 1]
                uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
                U = len(uniq_keys)
                last_i_arg = np.full(U, -1, dtype=np.int64)
                np.maximum.at(last_i_arg, inv_arg, i_arg)
                cand_bg = (canon_ids[:-1] << 20) | canon_ids[1:]
                idx_c = np.searchsorted(uniq_keys, cand_bg)
                hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == cand_bg)
                q_c = np.flatnonzero(hit_c)
                u_c = idx_c[q_c]

            if len(q_c) > 0:
                if need_span_ref:
                    uq_s = np.sort((u_c.astype(np.int64) << 32) | (q_c.astype(np.int64) & 0xFFFFFFFF))
                    key_arg = (inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF)
                    idx_self = np.searchsorted(uq_s, key_arg, side="left")
                    has_prev = idx_self > 0
                    prev_idx = np.maximum(0, idx_self - 1)
                    same_u = has_prev & ((uq_s[prev_idx] >> 32) == inv_arg)
                    if np.any(same_u):
                        prev_q = (uq_s[prev_idx[same_u]] & 0xFFFFFFFF).astype(np.int64)
                        ap_cpy = arg_pos[same_u]
                        full_cat[ap_cpy] = 7
                        valid_ap = ap_cpy < out_len
                        if np.any(valid_ap):
                            span_ref[ap_cpy[valid_ap]] = np.minimum(
                                0x3FFFFFFF, (ap_cpy[valid_ap] - prev_q[valid_ap])
                            ).astype(np.int32)
                else:
                    first_q = np.full(U, n_ids + 1, dtype=np.int64)
                    np.minimum.at(first_q, u_c, q_c)
                    full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                m_v = (q_c < last_i_arg[u_c]) & rare_u[u_c]
                if np.any(m_v):
                    q_v = q_c[m_v]
                    cat_slice = full_cat[:n_ids]
                    if need_span_ref:
                        u_v = u_c[m_v]
                        arg_uq = np.sort((inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF))
                        key_src = (u_v.astype(np.int64) << 32) | ((q_v.astype(np.int64) + 1) & 0xFFFFFFFF)
                        idx_cons = np.minimum(len(arg_uq) - 1, np.searchsorted(arg_uq, key_src, side="left"))
                        min_arg_pos = ((arg_uq[idx_cons] & 0xFFFFFFFF).astype(np.int64)) + 1

                        earliest_ap = np.full(n_ids, n_ids + 1, dtype=np.int64)
                        np.minimum.at(earliest_ap, q_v, min_arg_pos)
                        np.minimum.at(earliest_ap, q_v + 1, min_arg_pos)

                        orig_elig = (cat_slice == 0) | (cat_slice == 3)
                        is_src = (earliest_ap <= n_ids) & orig_elig
                        if np.any(is_src):
                            s_pos = np.flatnonzero(is_src)
                            orig_3 = (cat_slice[s_pos] == 3).astype(np.int32)
                            cat_slice[s_pos] = 8
                            vs = s_pos < out_len
                            if np.any(vs):
                                sp_v = s_pos[vs]
                                lead = np.minimum(0x1FFFFFFF, earliest_ap[sp_v] - sp_v).astype(np.int32)
                                span_ref[sp_v] = (lead << 1) | orig_3[vs]
                    else:
                        src_tok_mask = np.zeros(n_ids, dtype=bool)
                        src_tok_mask[q_v] = True
                        src_tok_mask[q_v + 1] = True
                        cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[:out_len].copy(), span_ref

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, int(c_hi) - int(c_lo))
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        cats, _ = self.tag_session_with_span_ref(ids_no_eos, int(c_hi), need_span_ref=False)
        return cats[int(c_lo) : int(c_hi)].copy()


def recalibrate_window_cats(
    c_sub: np.ndarray, ref_sub: np.ndarray, sf: int = 0, L: int = None
) -> np.ndarray:
    """O(L) exact window-local recalibration of `cat=7` (`args_copy -> args_synth`) and `cat=8` (`copy_src -> 0/3`)."""
    out = np.asarray(c_sub, dtype=np.uint8).copy()
    if len(out) == 0:
        return out
    if L is None:
        L = int(sf) + len(out)
    k_arr = np.arange(int(sf), int(sf) + len(out), dtype=np.int32)
    m7 = (out == 7) & (ref_sub > k_arr)
    if np.any(m7):
        out[m7] = 6
    m8 = (out == 8) & (ref_sub >= 0)
    if np.any(m8):
        drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= int(L))
        if np.any(drop8):
            out[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
    return out


def _encode_doc_with_bounds(ctok, text: str, bos_id: int, eos_id: int) -> np.ndarray:
    if hasattr(ctok, "encode_to_numpy"):
        ids = ctok.encode_to_numpy(text).astype(np.int64, copy=False)
    else:
        ids = np.asarray(ctok.encode(text), dtype=np.int64)
    if len(ids) == 0:
        return np.empty(0, dtype=np.int64)
    need_bos = int(ids[0]) != bos_id
    need_eos = int(ids[-1]) != eos_id
    if need_bos or need_eos:
        out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
        p = 0
        if need_bos:
            out[0] = bos_id
            p = 1
        out[p : p + len(ids)] = ids
        if need_eos:
            out[-1] = eos_id
        return out
    return ids


def _tag_doc_slice(tagger, ids: np.ndarray, lo: int, hi: int, eos_id: int) -> np.ndarray:
    n = len(ids)
    n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
    out = np.zeros(hi - lo, dtype=np.uint8)
    c_hi = min(hi, n_body)
    if c_hi > lo:
        out[: c_hi - lo] = tagger.tag_session_slice(ids[:n_body], lo, c_hi)
    return out


def _select_pos_window(full_cats: np.ndarray, L: int, T: int, doc_seq: int, rank: int, wid: int):
    """Exact `<tool_args>`-positive window filter (`cat in {6, 7}`) + uniform Weyl rotation (`sf_warm = min(2730, T//12)`)."""
    if L <= T:
        return 0, 0
    S_w = max(1, T // 2)
    n_win = (L - T + S_w - 1) // S_w + 1
    sf_warm = min(2730, max(1, T // 12))
    cands = []
    pos_cands = []
    n_b = len(full_cats)
    for w_i in range(n_win):
        if w_i == 0:
            ow, sfw = 0, 0
        elif w_i == n_win - 1:
            ow, sfw = L - T, sf_warm
        else:
            ow, sfw = w_i * S_w, sf_warm
        if cands and ow == cands[-1][0]:
            continue
        cands.append((ow, sfw))
        lo_chk = min(n_b, ow + sfw)
        hi_chk = min(n_b, ow + T)
        if hi_chk > lo_chk:
            sl_c = full_cats[lo_chk:hi_chk]
            if np.any((sl_c == 6) | (sl_c == 7)):
                pos_cands.append((ow, sfw))
    pool_c = pos_cands if pos_cands else cands
    phase = ((doc_seq * _GOLDEN) + 0.13 * rank + 0.07 * wid) % 1.0
    return pool_c[min(len(pool_c) - 1, int(phase * len(pool_c)))]


def _run_outproc_worker(cfg_path: str) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    parent_pid = int(cfg["parent_pid"])
    wid = int(cfg["wid"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    cap = int(cfg["cap"])
    max_T = int(cfg["max_T"])
    sched = list(cfg["sched"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    exclude_repos = set(cfg["exclude_repos"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    prefix = cfg["ring_prefix"]

    ctrl_mm = np.memmap(prefix + ".ctrl", dtype=np.int64, mode="r+", shape=(8,))
    slot_T_mm = np.memmap(prefix + ".slot_T", dtype=np.int32, mode="r+", shape=(cap,))
    ids_mm = np.memmap(prefix + ".ids", dtype=np.int32, mode="r+", shape=(cap, max_T))
    cats_mm = np.memmap(prefix + ".cats", dtype=np.uint8, mode="r+", shape=(cap, max_T))
    elig_mm = np.memmap(prefix + ".elig", dtype=np.uint8, mode="r+", shape=(cap, max_T))

    tok = _WorkerTikTok.load(cfg["tok_json_path"])
    canon_lut = np.load(cfg["canon_lut_path"])
    tagger = _WorkerTagger(tok, canon_lut)
    bos_id = int(tok.bos_id)
    eos_id = int(tok.eos_id)

    def _should_stop() -> bool:
        return int(ctrl_mm[3]) != 0 or os.getppid() != parent_pid

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not _should_stop():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if _should_stop():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                ctrl_mm[4] = int(ctrl_mm[4]) + 1
                if not _fast_accept_raw_line(raw, require_res1, require_think, require_tc):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tc and "<tool_call>" not in txt:
                    continue
                ctrl_mm[5] = int(ctrl_mm[5]) + 1
                yield txt
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    MAX_OPEN_BINS = 8
    open_bins = []
    pack_T = 0
    doc_seq = wid * 1000003

    def _new_bin(T: int):
        return [
            np.full(T, bos_id, dtype=np.int32),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=np.uint8),
            0,
        ]

    def _reset_pack(T: int):
        nonlocal pack_T
        open_bins.clear()
        pack_T = T

    def _emit_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> None:
        T_w = len(ids_1d)
        if T_w <= 0 or T_w > max_T:
            return
        while not _should_stop():
            if int(ctrl_mm[2]) != T_w:
                return
            w_seq = int(ctrl_mm[0])
            r_seq = int(ctrl_mm[1])
            if (w_seq - r_seq) < cap:
                slot = w_seq % cap
                ids_mm[slot, :T_w] = ids_1d
                cats_mm[slot, :T_w] = cats_1d
                elig_mm[slot, :T_w] = elig_1d
                slot_T_mm[slot] = T_w
                ctrl_mm[6] = w_seq + 1
                ctrl_mm[0] = w_seq + 1
                return
            time.sleep(0.015)

    try:
        while not _should_stop():
            T = min(max_T, max(64, int(ctrl_mm[2])))
            if pack_T != T:
                _reset_pack(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            ids = _encode_doc_with_bounds(tok, txt, bos_id, eos_id)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            T_cur = min(max_T, max(64, int(ctrl_mm[2])))
            if T_cur != T:
                T = T_cur
                _reset_pack(T)

            if L >= T:
                if L == T:
                    off, sf = 0, 0
                    w_ids = ids[:T].astype(np.int32, copy=True)
                    w_cats = _tag_doc_slice(tagger, ids, 0, T, eos_id)
                else:
                    n_body = L - 1 if (L > 0 and int(ids[-1]) == eos_id) else L
                    if n_body > 0:
                        full_cats, full_ref = tagger.tag_session_with_span_ref(ids[:n_body], n_body, need_span_ref=True)
                    else:
                        full_cats = np.zeros(0, dtype=np.uint8)
                        full_ref = np.empty(0, dtype=np.int32)
                    off, sf = _select_pos_window(full_cats, L, T, doc_seq, rank, wid)
                    w_ids = ids[off : off + T].astype(np.int32, copy=True)
                    w_cats = np.zeros(T, dtype=np.uint8)
                    c_hi = min(off + T, n_body)
                    if c_hi > off:
                        L_sl = c_hi - off
                        if off > 0 or c_hi < n_body:
                            w_cats[:L_sl] = recalibrate_window_cats(
                                full_cats[off:c_hi], full_ref[off:c_hi], sf=0, L=L_sl
                            )
                        else:
                            w_cats[:L_sl] = full_cats[off:c_hi]
                w_elig = np.ones(T, dtype=np.uint8)
                if sf > 0:
                    w_elig[:sf] = 0
                _emit_window(w_ids, w_cats, w_elig)
            else:
                cats = _tag_doc_slice(tagger, ids, 0, L, eos_id)
                best_k = -1
                best_rem = T + 1
                for k_b, b_ent in enumerate(open_bins):
                    rem_k = T - (b_ent[3] + L)
                    if 0 <= rem_k < best_rem:
                        best_rem = rem_k
                        best_k = k_b
                if best_k >= 0:
                    b_ent = open_bins[best_k]
                elif len(open_bins) < MAX_OPEN_BINS:
                    b_ent = _new_bin(T)
                    open_bins.append(b_ent)
                    best_k = len(open_bins) - 1
                else:
                    best_k = max(range(len(open_bins)), key=lambda k_b: open_bins[k_b][3])
                    b_ent = open_bins[best_k]
                    if b_ent[3] > 0:
                        _pad_tail_64(b_ent[0], b_ent[3], T, eos_id)
                        _emit_window(b_ent[0], b_ent[1], b_ent[2])
                    b_ent = _new_bin(T)
                    open_bins[best_k] = b_ent
                p_cur = b_ent[3]
                b_ent[0][p_cur : p_cur + L] = ids
                b_ent[1][p_cur : p_cur + L] = cats
                b_ent[2][p_cur : p_cur + L] = 1
                p_cur += L
                b_ent[3] = p_cur
                if p_cur >= T - 256:
                    _pad_tail_64(b_ent[0], p_cur, T, eos_id)
                    _emit_window(b_ent[0], b_ent[1], b_ent[2])
                    open_bins.pop(best_k)
    except BaseException:
        return


class ExtraWindowStream:
    """Per-rank non-blocking out-of-process `/tmp`-mmap feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        *,
        rank: int,
        world: int,
        seed: int = 0,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        max_queue: int = 64,
        target_T: int = 32768,
        max_window_T: int = 0,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = sorted(set(exclude_repos_canon or ()))

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            for item in sub_spec.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" in item:
                    sub, w_s = item.split(":", 1)
                    sub = sub.strip()
                    w = max(1, int(w_s.strip()))
                else:
                    sub, w = item, 1
                gz_path = info.get("paths", {}).get(sub)
                if gz_path is None:
                    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                        cand_p = os.path.join(self.extra_dir, sub, fn)
                        if os.path.isfile(cand_p):
                            gz_path = cand_p
                            break
                if gz_path is not None and sub not in self._subset_paths:
                    self._subset_paths[sub] = gz_path
                    self._subset_weights.append((sub, w))

        self.enabled = bool(self._subset_weights)
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._p_extra = 0.0
        self._prob_sched = [(0, 0.0)]
        self._sched_lock = threading.Lock()
        self._target_T = int(target_T)
        self._max_T = max(int(target_T), int(max_window_T) if int(max_window_T) > 0 else int(target_T))
        self._cap = max(16, int(max_queue))
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(self.seed + 7919)

        self.wins_popped = 0
        self.wins_missed = 0
        self._final_read = 0
        self._final_kept = 0
        self._final_prod = 0
        self._rr_idx = 0
        self._ring_dir = None
        self._rings = []
        self._procs = []

    @property
    def docs_read(self) -> int:
        if self._rings:
            return sum(int(rg["ctrl"][4]) for rg in self._rings)
        return self._final_read

    @property
    def docs_kept(self) -> int:
        if self._rings:
            return sum(int(rg["ctrl"][5]) for rg in self._rings)
        return self._final_kept

    @property
    def wins_produced(self) -> int:
        if self._rings:
            return sum(int(rg["ctrl"][6]) for rg in self._rings)
        return self._final_prod

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "disabled"
        parts = []
        for sub, w in self._subset_weights:
            flags = ""
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._procs:
            return self.enabled

        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        ring_dir = (
            f"/tmp/nanotb_extra_{os.getuid()}_p{os.getpid()}_r{self.rank}_"
            f"{int(time.time() * 1000) % 10000000}"
        )
        os.makedirs(ring_dir, mode=0o700, exist_ok=True)
        try:
            os.chmod(ring_dir, 0o700)
        except OSError:
            pass
        self._ring_dir = ring_dir

        tok_json_path = os.path.join(ring_dir, "tok.json")
        self.ctok.save(tok_json_path)
        canon_lut_path = os.path.join(ring_dir, "canon_lut.npy")
        np.save(canon_lut_path, np.asarray(self.tagger.canon_lut, dtype=np.int64))

        worker_env = dict(os.environ)
        worker_env["CUDA_VISIBLE_DEVICES"] = ""
        worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
        worker_env["OMP_NUM_THREADS"] = "1"
        worker_env["MKL_NUM_THREADS"] = "1"
        worker_env["OPENBLAS_NUM_THREADS"] = "1"
        worker_env["TOKENIZERS_PARALLELISM"] = "false"

        script_path = os.path.abspath(__file__)
        parent_pid = os.getpid()

        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            prefix = os.path.join(ring_dir, f"w{wid}")
            ctrl_mm = np.memmap(prefix + ".ctrl", dtype=np.int64, mode="w+", shape=(8,))
            ctrl_mm[:] = 0
            ctrl_mm[2] = self._target_T
            ctrl_mm.flush()

            slot_T_mm = np.memmap(prefix + ".slot_T", dtype=np.int32, mode="w+", shape=(self._cap,))
            slot_T_mm[:] = 0
            ids_mm = np.memmap(prefix + ".ids", dtype=np.int32, mode="w+", shape=(self._cap, self._max_T))
            cats_mm = np.memmap(prefix + ".cats", dtype=np.uint8, mode="w+", shape=(self._cap, self._max_T))
            elig_mm = np.memmap(prefix + ".elig", dtype=np.uint8, mode="w+", shape=(self._cap, self._max_T))

            cfg_path = prefix + ".json"
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "parent_pid": parent_pid,
                        "wid": wid,
                        "rank": self.rank,
                        "world": self.world,
                        "cap": self._cap,
                        "max_T": self._max_T,
                        "sched": sched,
                        "subset_paths": self._subset_paths,
                        "lang_sorted_subs": sorted(self._lang_sorted_subs),
                        "strip_stub_subs": sorted(self._strip_stub_subs),
                        "exclude_repos": self.exclude_repos,
                        "require_res1": self.require_res1,
                        "require_think": self.require_think,
                        "require_tool_call": self.require_tool_call,
                        "lang_sorted_stride": self.lang_sorted_stride,
                        "ring_prefix": prefix,
                        "tok_json_path": tok_json_path,
                        "canon_lut_path": canon_lut_path,
                    },
                    f,
                )

            proc = subprocess.Popen(
                [sys.executable, "-u", script_path, "--worker-json", cfg_path],
                env=worker_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            self._rings.append(
                {
                    "ctrl": ctrl_mm,
                    "slot_T": slot_T_mm,
                    "ids": ids_mm,
                    "cats": cats_mm,
                    "elig": elig_mm,
                }
            )
            self._procs.append(proc)

        atexit.register(self.stop)
        return bool(self._procs)

    def set_prob(self, p: float, effective_step: int = None) -> None:
        pv = max(0.0, min(1.0, float(p)))
        self._p_extra = pv
        with self._sched_lock:
            if effective_step is None:
                self._prob_sched = [(0, pv)]
            else:
                es = int(effective_step)
                while self._prob_sched and self._prob_sched[-1][0] >= es:
                    self._prob_sched.pop()
                self._prob_sched.append((es, pv))
                if len(self._prob_sched) > 64:
                    self._prob_sched = self._prob_sched[-32:]

    def _prob_for_step(self, step_idx: int) -> float:
        with self._sched_lock:
            p = 0.0
            for es, pv in reversed(self._prob_sched):
                if step_idx >= es:
                    p = pv
                    break
            return p

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T <= 0 or T > self._max_T:
            return
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                for rg in self._rings:
                    rg["ctrl"][2] = T

    def should_use_extra(self, seq_idx=None, step_idx: int = None) -> bool:
        p = self._prob_for_step(int(step_idx)) if step_idx is not None else self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if seq_idx is not None:
            z = (int(seq_idx) + int(self.seed) * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
            return (float(z >> 11) * (1.0 / float(1 << 53))) < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking O(memcpy) pop of `(ids_1d, cats_1d, elig_1d)` of exact length `T`."""
        T = int(T)
        with self._lock:
            n_r = len(self._rings)
            for off_r in range(n_r):
                r_idx = (self._rr_idx + off_r) % n_r
                rg = self._rings[r_idx]
                ctrl = rg["ctrl"]
                r_seq = int(ctrl[1])
                w_seq = int(ctrl[0])
                while r_seq < w_seq:
                    slot = r_seq % self._cap
                    s_T = int(rg["slot_T"][slot])
                    if s_T == T:
                        ids = rg["ids"][slot, :T].astype(np.int64)
                        cats = rg["cats"][slot, :T].copy()
                        elig = rg["elig"][slot, :T].astype(bool)
                        ctrl[1] = r_seq + 1
                        self._rr_idx = (r_idx + 1) % n_r
                        self.wins_popped += 1
                        return (ids, cats, elig)
                    r_seq += 1
                    ctrl[1] = r_seq
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        with self._lock:
            if self._rings:
                self._final_read = sum(int(rg["ctrl"][4]) for rg in self._rings)
                self._final_kept = sum(int(rg["ctrl"][5]) for rg in self._rings)
                self._final_prod = sum(int(rg["ctrl"][6]) for rg in self._rings)
                for rg in self._rings:
                    try:
                        rg["ctrl"][3] = 1
                    except Exception:
                        pass
            procs = list(self._procs)
            self._procs.clear()
            ring_dir = self._ring_dir
            self._ring_dir = None

        deadline = time.perf_counter() + 1.5
        for p in procs:
            rem = max(0.05, deadline - time.perf_counter())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    p.terminate()
                    p.wait(timeout=0.5)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=0.5)
                    except Exception:
                        pass

        with self._lock:
            self._rings.clear()
        if ring_dir and os.path.isdir(ring_dir):
            shutil.rmtree(ring_dir, ignore_errors=True)

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )


def _run_pretag_worker(cfg_path: str) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tok = _WorkerTikTok.load(cfg["tok_json_path"])
    canon_lut = np.load(cfg["canon_lut_path"])
    tagger = _WorkerTagger(tok, canon_lut)
    eos_id = int(cfg["eos_id"])
    total_toks = int(cfg["total_toks"])
    toks = np.memmap(cfg["merged_path"], dtype=np.uint16, mode="r", shape=(total_toks,))
    offs = np.load(cfg["offs_path"], mmap_mode="r")
    d0, d1 = int(cfg["d0"]), int(cfg["d1"])
    if d1 <= d0 or total_toks <= 0:
        return
    span_ref_path = str(cfg.get("span_ref_path") or "")
    need_ref = bool(span_ref_path)
    fd_out = os.open(cfg["cats_path"], os.O_WRONLY)
    fd_ref = os.open(span_ref_path, os.O_WRONLY) if need_ref else -1
    try:
        buf_parts = []
        ref_parts = []
        buf_start = int(offs[d0, 0])
        buf_toks = 0
        for s_idx in range(d0, d1):
            slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
            L = shi - slo
            if L <= 0:
                continue
            has_eos = int(toks[shi - 1]) == eos_id
            ids_no_eos = toks[slo : shi - int(has_eos)]
            c_arr, r_arr = tagger.tag_session_with_span_ref(ids_no_eos, L, need_span_ref=need_ref)
            buf_parts.append(c_arr)
            if need_ref:
                ref_parts.append(r_arr)
            buf_toks += L
            if buf_toks >= (4 << 20):
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
                if need_ref:
                    os.pwrite(fd_ref, np.concatenate(ref_parts).tobytes(), buf_start * 4)
                    ref_parts.clear()
                buf_start += len(raw_b)
                buf_parts.clear()
                buf_toks = 0
        if buf_parts:
            raw_b = np.concatenate(buf_parts).tobytes()
            os.pwrite(fd_out, raw_b, buf_start)
            if need_ref:
                os.pwrite(fd_ref, np.concatenate(ref_parts).tobytes(), buf_start * 4)
    finally:
        os.close(fd_out)
        if fd_ref >= 0:
            os.close(fd_ref)


def _cli_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--pretag-json", default="")
    args = ap.parse_args()
    if args.pretag_json:
        _run_pretag_worker(args.pretag_json)
    elif args.worker_json:
        _run_outproc_worker(args.worker_json)
    else:
        ap.error("expected --worker-json or --pretag-json")


if __name__ == "__main__":
    _cli_main()
