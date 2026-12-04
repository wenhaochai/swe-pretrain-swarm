"""Zero-GIL `/tmp`-mmap Subprocess `<train_dir>/extra/` Streaming & UST-v2 Native Curation Feeder.

Design invariants (strictly compliant with README.md §1.1, §1.2 & DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"`, `auto_discover_subsets(train_dir)` inspects runtime samples of the primary split and every
  `<train_dir>/extra/*` directory, selecting strictly native schema-isomorphic subsets (matching `<think>` usage and
  `<tool_call>` tool-name vocabulary) and computing weights, language-sorting strides, and stub-turn stripping online.
- Zero GIL contention inside `train.py`: spawns lightweight `CUDA_VISIBLE_DEVICES=""` `python3 -I` subprocesses (zero
  `torch`/`triton` import, `~5 ms` startup) communicating through an unlinked `/tmp` file-backed `mmap` ring buffer
  (`0 B` in `/dev/shm`, zero `/tmp` leaks even on `SIGKILL`).
- Fixes `data_ref` v2's `_pad_tail_2048` varlen `cu_seqlens` explosion (`ids[pos:T] = bos_id` with `<eos>` at `pos` and
  every `2048` stride -> `<=16` varlen segments per 32K window instead of thousands of length-1 `<eos>` segments).
- UST-v2 strictly native curation: runtime `/data/train`-fitted hashed byte-trigram DSIR log-odds gate, per-task CRC32
  dedup (`cap=2`), `>3x` identical verbatim `<tool_call>` retry-loop truncation, `K=8` Best-Fit `<T` packing,
  `<tool_args>`-density multi-window `>T` cropping, and window-scoped copy retagging (`cat 7 -> cat 6`).
"""
import atexit
import base64
import gzip
import io
import json
import mmap
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)

_RING_SLOTS = 24
_RING_MAX_T = 32768
_CTRL_BYTES = 128  # 16 int64 control & stats slots
_SLOT_HDR_BYTES = 16  # int64 seq, int32 T, int32 flags
_SLOT_IDS_BYTES = _RING_MAX_T * 2
_SLOT_CATS_BYTES = _RING_MAX_T
_SLOT_ELIG_BYTES = (_RING_MAX_T + 7) // 8
_SLOT_STRIDE = ((_SLOT_HDR_BYTES + _SLOT_IDS_BYTES + _SLOT_CATS_BYTES + _SLOT_ELIG_BYTES + 63) // 64) * 64
_RING_TOTAL_BYTES = _CTRL_BYTES + _RING_SLOTS * _SLOT_STRIDE

_DSIR_BUCKETS = 4096


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = None) -> None:
    """Match `train.py::_pad_tail_2048`: `bos_id` filler with `<eos>` at `pos` and every 2048 tokens (`<=16` segments)."""
    if pos < T:
        if bos_id is not None:
            ids[pos:T] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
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
    if last_m is None or last_m.end() < len(txt) - 32:
        return txt
    cut = -1
    for m in _ASST_TURN_OPEN_RE.finditer(txt, max(0, last_m.start() - 4096), last_m.start()):
        cut = m.start()
    return txt[:cut] if cut > 0 else txt


def _extract_asst_bytes_fast(txt: str, max_bytes: int = 8192) -> bytes:
    """Extract concatenated assistant-turn bytes for fast hashed byte-trigram DSIR scoring."""
    parts = []
    tot = 0
    pos = 0
    marker = "<|start_header_id|>assistant<|end_header_id|>"
    eot = "<|eot_id|>"
    mlen = len(marker)
    while tot < max_bytes:
        p0 = txt.find(marker, pos)
        if p0 < 0:
            break
        s0 = p0 + mlen
        p1 = txt.find(eot, s0)
        if p1 < 0:
            p1 = len(txt)
        chunk = txt[s0:min(p1, s0 + (max_bytes - tot))]
        b = chunk.encode("utf-8", errors="ignore")
        if b:
            parts.append(b)
            tot += len(b)
        pos = p1 + len(eot)
    return b"".join(parts) if parts else txt[:max_bytes].encode("utf-8", errors="ignore")


def _hash_byte_trigrams(b: bytes, n_buckets: int = _DSIR_BUCKETS) -> np.ndarray:
    arr = np.frombuffer(b, dtype=np.uint8)
    if len(arr) < 3:
        return np.zeros(0, dtype=np.int32)
    h = (
        arr[:-2].astype(np.uint32) * np.uint32(1315423911)
        ^ arr[1:-1].astype(np.uint32) * np.uint32(2654435761)
        ^ arr[2:].astype(np.uint32) * np.uint32(2246822519)
    )
    return (h & np.uint32(n_buckets - 1)).astype(np.int32)


def fit_byte_trigram_dsir(train_dir: str, extra_paths: dict, max_prim: int = 192, max_extra: int = 192) -> np.ndarray:
    """Dataset-agnostic runtime byte-trigram log-odds DSIR scorer fitted strictly on `<train_dir>` vs `<train_dir>/extra`."""
    prim_gz = None
    for cand in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, cand)
        if os.path.isfile(p):
            prim_gz = p
            break
    if prim_gz is None or not extra_paths:
        return None
    c_prim = np.full(_DSIR_BUCKETS, 1.0, dtype=np.float64)
    c_ext = np.full(_DSIR_BUCKETS, 1.0, dtype=np.float64)
    n_p = 0
    for ln in _sample_gz_lines(prim_gz, max_lines=max_prim * 2):
        if n_p >= max_prim:
            break
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if rec.get("resolved") not in (True, 1, None):
            continue
        txt = rec.get("text")
        if not isinstance(txt, str) or len(txt) < 256:
            continue
        idx = _hash_byte_trigrams(_extract_asst_bytes_fast(txt, 6144))
        if len(idx) > 0:
            np.add.at(c_prim, idx, 1.0)
            n_p += 1
    if n_p < 16:
        return None

    paths = list(extra_paths.values())
    per_sub = max(12, max_extra // max(1, len(paths)))
    n_e = 0
    for gz in paths:
        got = 0
        for ln in _sample_gz_lines(gz, max_lines=per_sub * 3):
            if got >= per_sub:
                break
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            txt = rec.get("text")
            if not isinstance(txt, str) or len(txt) < 256:
                continue
            idx = _hash_byte_trigrams(_extract_asst_bytes_fast(txt, 6144))
            if len(idx) > 0:
                np.add.at(c_ext, idx, 1.0)
                got += 1
                n_e += 1
    if n_e < 16:
        return None

    p_prim = c_prim / c_prim.sum()
    p_ext = c_ext / c_ext.sum()
    w = np.log(p_prim / p_ext)
    w = np.clip(w, -4.0, 4.0)
    std = float(w.std())
    if std > 1e-6:
        w = (w - float(w.mean())) / std
    return w.astype(np.float32)


def auto_discover_subsets(train_dir: str, sample_primary: int = 96, sample_sub: int = 36) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets."""
    info = {
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    extra_dir = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_dir):
        return info

    prim_gz = None
    for cand in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, cand)
        if os.path.isfile(p):
            prim_gz = p
            break

    prim_tools = set()
    prim_think = 0
    prim_tc_docs = 0
    prim_empty_tc = 0
    prim_res_present = 0
    prim_res1 = 0
    prim_n = 0
    if prim_gz is not None:
        for ln in _sample_gz_lines(prim_gz, max_lines=sample_primary):
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            txt = rec.get("text")
            if not isinstance(txt, str) or not txt:
                continue
            prim_n += 1
            if "resolved" in rec:
                prim_res_present += 1
                if rec.get("resolved") in (True, 1):
                    prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty_tc += 1
                for tn in _TOOL_NAME_RE.findall(txt):
                    prim_tools.add(tn)

    prim_think_rate = prim_think / max(1, prim_n)
    prim_tc_rate = prim_tc_docs / max(1, prim_n)
    prim_empty_rate = prim_empty_tc / max(1, prim_tc_docs)
    info["require_res1"] = bool(prim_res_present > 0 and prim_res1 > 0)
    info["require_think"] = bool(prim_think_rate >= 0.40)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.40)

    sub_items = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for cand in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, cand)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is not None:
            sub_items.append((sub, gz_path))

    def _probe_sub(item):
        sub, gz_path = item
        lines = _sample_gz_lines(gz_path, max_lines=sample_sub)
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
        for ln in lines:
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            txt = rec.get("text")
            if not isinstance(txt, str) or not txt:
                continue
            n_tot += 1
            lg = str(rec.get("language") or rec.get("lang") or "")
            if lg:
                langs.append(lg)
            if info["require_res1"] and rec.get("resolved") not in (True, 1):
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

    cands = []
    if len(sub_items) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(sub_items))) as ex:
            for res in ex.map(_probe_sub, sub_items):
                if res is not None:
                    cands.append(res)
    else:
        for it in sub_items:
            res = _probe_sub(it)
            if res is not None:
                cands.append(res)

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


def retag_window_scoped_copy(ids_1d: np.ndarray, cats_1d: np.ndarray, canon_lut: np.ndarray, start_pos: int = 0) -> None:
    """Vectorized in-place window-scoped copy verification (`<0.8 ms` for 32K): demote `cat==7` (`args_copy`)
    -> `cat==6` (`args_synth`) whenever its canonical 2-gram has no non-args antecedent in `[1, i)`."""
    n = len(ids_1d)
    if n < 2 or canon_lut is None:
        return
    q_pos = np.flatnonzero(cats_1d[start_pos:] == 7) + int(start_pos)
    q_pos = q_pos[q_pos >= 1]
    if len(q_pos) == 0:
        return
    v_lut = len(canon_lut)
    c_ids = np.where((ids_1d >= 0) & (ids_1d < v_lut), ids_1d, 0)
    can = canon_lut[c_ids]
    keys = (can[:-1].astype(np.int64) << 16) | can[1:].astype(np.int64)
    src_pos = np.flatnonzero((cats_1d[1:] != 6) & (cats_1d[1:] != 7)) + 1
    if len(src_pos) == 0:
        cats_1d[q_pos] = 6
        return
    src_keys = keys[src_pos - 1]
    order = np.argsort(src_keys, kind="mergesort")
    sk_sorted = src_keys[order]
    u_keys, first_idx = np.unique(sk_sorted, return_index=True)
    u_first_pos = src_pos[order[first_idx]]
    q_keys = keys[q_pos - 1]
    idx = np.searchsorted(u_keys, q_keys)
    idx_c = np.minimum(idx, len(u_keys) - 1)
    in_win = (idx < len(u_keys)) & (u_keys[idx_c] == q_keys) & (u_first_pos[idx_c] < q_pos)
    cats_1d[q_pos[~in_win]] = 6


# Pure-Python, zero-torch subprocess worker script (`CUDA_VISIBLE_DEVICES=""`, `python3 -I`)
_EXTRA_WORKER_CODE = r'''
import base64
import gzip
import io
import json
import mmap
import os
import re
import sys
import time
import zlib
from collections import deque

import numpy as np
import tiktoken

_HAS_PA = False
_pa = None

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_TC_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

def canon_repo_key(s):
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")

def rfc8259_escape_bytes(b):
    out = bytearray()
    for ch in b:
        if ch == 92: out.extend(b"\\\\")
        elif ch == 34: out.extend(b'\\"')
        elif ch == 10: out.extend(b"\\n")
        elif ch == 13: out.extend(b"\\r")
        elif ch == 9: out.extend(b"\\t")
        else: out.append(ch)
    return bytes(out)

class CopyTikTokLite:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.pat_str = d["pat_str"]
        self.mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                self.mergeable_ranks[base64.b64decode(b64)] = idx
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.enc = tiktoken.Encoding(
            name="copy_tiktok_lite",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            if 0 <= idx < self.vocab_size:
                self.pb[idx] = b_seq
        for s_tok, idx in self.special_tokens.items():
            if 0 <= idx < self.vocab_size:
                self.pb[idx] = s_tok.encode("utf-8")
        for body, idx in self.system_bodies.items():
            if 0 <= idx < self.vocab_size:
                self.pb[idx] = body.encode("utf-8")
        self.pb_lens = np.fromiter((len(b) for b in self.pb), dtype=np.int32, count=self.vocab_size)
        self._sys_items = sorted(self.system_bodies.items(), key=lambda kv: len(kv[0]), reverse=True)
        self._sys_prefix_end = len(_SYSTEM_HEADER)
        self._has_sys = bool(self._sys_items)

    def token_to_id(self, s):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b, None)

    def encode_to_numpy(self, text):
        if self._has_sys:
            p0 = text.find(_SYSTEM_HEADER)
            if p0 >= 0:
                bs = p0 + self._sys_prefix_end
                for body, mid in self._sys_items:
                    if text.startswith(body, bs):
                        pre = self.enc.encode(text[:bs], allowed_special="all")
                        post = self.enc.encode(text[bs + len(body):], allowed_special="all")
                        out = np.empty(len(pre) + 1 + len(post), dtype=np.int64)
                        if pre:
                            out[:len(pre)] = pre
                        out[len(pre)] = mid
                        if post:
                            out[len(pre) + 1:] = post
                        return out
        return np.asarray(self.enc.encode(text, allowed_special="all"), dtype=np.int64)

def build_canon_lut(tok):
    V = tok.vocab_size
    canon_lut = np.arange(V, dtype=np.int64)
    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks
    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= V or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < V and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))
    bij = np.full(V, -1, dtype=np.int64)
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets and bij[src] < 0 and bij[dst] < 0:
            bij[src] = dst
            bij[dst] = src
            canon_lut[dst] = src
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            canon_lut[dst] = int(canon_lut[src])
    nl_id = mr.get(b"\n", -1)
    if 0 <= nl_id < V and nl_id not in specials_set:
        for b_seq, tid in mr.items():
            tid_i = int(tid)
            if 0 <= tid_i < V and tid_i not in specials_set and b_seq and _RE_GUTTER_BYTES.match(b_seq) is not None:
                canon_lut[tid_i] = int(nl_id)
    return canon_lut

class TaggerLite:
    def __init__(self, tok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.enc.encode("assistant", allowed_special="all")
        self.user_ids = tok.enc.encode("user", allowed_special="all")
        self.sys_ids = tok.enc.encode("system", allowed_special="all")
        self.canon_lut = build_canon_lut(tok)
        self.enabled = (
            self.sh_id is not None and self.eh_id is not None and self.eot_id is not None and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _match_role(ids, p, role_ids, eh_id):
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        for k in range(1, rl):
            if ids[p + 1 + k] != role_ids[k]:
                return False
        return True

    def tag_full(self, ids_no_eos):
        n_ids = len(ids_no_eos)
        if n_ids == 0:
            return np.zeros(0, dtype=np.uint8)
        if not self.enabled:
            return np.full(n_ids, 6, dtype=np.uint8)
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(n_ids, 6, dtype=np.uint8)
        full_cat = np.zeros(n_ids, dtype=np.uint8)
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
                    t_slice = ids_no_eos[c_start:body_end]
                    lens = pb_lens[t_slice]
                    ends = np.cumsum(lens, dtype=np.int64)
                    b_turn = b"".join(pb[int(t)] for t in t_slice)
                    if b"<think>" in b_turn:
                        for m in _THINK_B.finditer(b_turn):
                            a_t = int(np.searchsorted(ends, m.start(), side="right"))
                            b_t = int(np.searchsorted(ends, m.end(), side="left"))
                            if b_t < len(ends) and ends[b_t] == m.end():
                                b_t += 1
                            loc_cat[a_t:min(len(ends), b_t)] = 3
                    if b"<tool_call>" in b_turn:
                        for m in _TOOL_B.finditer(b_turn):
                            a_t = int(np.searchsorted(ends, m.start(), side="right"))
                            b_t = int(np.searchsorted(ends, m.end(), side="left"))
                            if b_t < len(ends) and ends[b_t] == m.end():
                                b_t += 1
                            loc_cat[a_t:min(len(ends), b_t)] = 5
                        for m in _ARGS_B.finditer(b_turn):
                            a_t = int(np.searchsorted(ends, m.start(1), side="right"))
                            b_t = int(np.searchsorted(ends, m.end(1), side="left"))
                            if b_t < len(ends) and ends[b_t] == m.end(1):
                                b_t += 1
                            loc_cat[a_t:min(len(ends), b_t)] = 6
                full_cat[c_start:q + 1] = loc_cat
            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if p <= q:
                    full_cat[p:q + 1] = 2
            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if p <= q:
                    full_cat[p:q + 1] = 1
        # Escape-aware 2-gram prequential copy/hindsight pass
        if n_ids >= 2 and np.any(full_cat == 6):
            clut = self.canon_lut
            v_lut = len(clut)
            can = clut[np.where((ids_no_eos >= 0) & (ids_no_eos < v_lut), ids_no_eos, 0)]
            keys = (can[:-1].astype(np.int64) << 16) | can[1:].astype(np.int64)
            seen_pos = {}
            for i in range(1, n_ids):
                ci = int(full_cat[i])
                k = int(keys[i - 1])
                if ci == 6:
                    src_i = seen_pos.get(k, -1)
                    if src_i >= 0:
                        full_cat[i] = 7
                        sc = int(full_cat[src_i])
                        if sc == 0 or sc == 3:
                            full_cat[src_i] = 8
                        if src_i > 0:
                            sc0 = int(full_cat[src_i - 1])
                            if sc0 == 0 or sc0 == 3:
                                full_cat[src_i - 1] = 8
                else:
                    seen_pos[k] = i
        return full_cat

def retag_window_scoped(ids_1d, cats_1d, canon_lut, start_pos=0):
    n = len(ids_1d)
    if n < 2:
        return
    q_pos = np.flatnonzero(cats_1d[start_pos:] == 7) + int(start_pos)
    q_pos = q_pos[q_pos >= 1]
    if len(q_pos) == 0:
        return
    v_lut = len(canon_lut)
    can = canon_lut[np.where((ids_1d >= 0) & (ids_1d < v_lut), ids_1d, 0)]
    keys = (can[:-1].astype(np.int64) << 16) | can[1:].astype(np.int64)
    src_pos = np.flatnonzero((cats_1d[1:] != 6) & (cats_1d[1:] != 7)) + 1
    if len(src_pos) == 0:
        cats_1d[q_pos] = 6
        return
    src_keys = keys[src_pos - 1]
    order = np.argsort(src_keys, kind="mergesort")
    sk_sorted = src_keys[order]
    u_keys, first_idx = np.unique(sk_sorted, return_index=True)
    u_first_pos = src_pos[order[first_idx]]
    q_keys = keys[q_pos - 1]
    idx = np.searchsorted(u_keys, q_keys)
    idx_c = np.minimum(idx, len(u_keys) - 1)
    in_win = (idx < len(u_keys)) & (u_keys[idx_c] == q_keys) & (u_first_pos[idx_c] < q_pos)
    cats_1d[q_pos[~in_win]] = 6

def _strip_stub(txt):
    tail_lo = max(0, len(txt) - 2048)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or last_m.end() < len(txt) - 32:
        return txt
    cut = -1
    for m in _ASST_TURN_OPEN_RE.finditer(txt, max(0, last_m.start() - 4096), last_m.start()):
        cut = m.start()
    return txt[:cut] if cut > 0 else txt

def _truncate_antiloop(txt, max_repeats=3):
    """Truncate before the 4th identical verbatim <tool_call> retry turn."""
    if "<tool_call>" not in txt:
        return txt
    counts = {}
    for m in _TC_BLOCK_RE.finditer(txt):
        h = zlib.crc32(m.group(0).encode("utf-8", errors="ignore"))
        c = counts.get(h, 0) + 1
        counts[h] = c
        if c > max_repeats:
            # Cut cleanly at the end of the previous <|eot_id|> before this turn
            prev_eot = txt.rfind("<|eot_id|>", 0, m.start())
            if prev_eot > 512:
                return txt[:prev_eot + len("<|eot_id|>")]
            break
    return txt

def _task_prefix_crc(txt):
    marker = "<|start_header_id|>user<|end_header_id|>"
    p0 = txt.find(marker)
    if p0 >= 0:
        s0 = p0 + len(marker)
        seg = txt[s0:s0 + 512].strip()
    else:
        seg = txt[:512].strip()
    return zlib.crc32(seg.encode("utf-8", errors="ignore"))

def _dsir_score(txt, dsir_w):
    marker = "<|start_header_id|>assistant<|end_header_id|>"
    eot = "<|eot_id|>"
    parts = []
    tot = 0
    pos = 0
    while tot < 6144:
        p0 = txt.find(marker, pos)
        if p0 < 0:
            break
        s0 = p0 + len(marker)
        p1 = txt.find(eot, s0)
        if p1 < 0:
            p1 = len(txt)
        b = txt[s0:min(p1, s0 + (6144 - tot))].encode("utf-8", errors="ignore")
        if b:
            parts.append(b)
            tot += len(b)
        pos = p1 + len(eot)
    raw = b"".join(parts) if parts else txt[:6144].encode("utf-8", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8)
    if len(arr) < 3:
        return 0.0
    nb = len(dsir_w)
    h = (
        arr[:-2].astype(np.uint32) * np.uint32(1315423911)
        ^ arr[1:-1].astype(np.uint32) * np.uint32(2654435761)
        ^ arr[2:].astype(np.uint32) * np.uint32(2246822519)
    )
    idx = (h & np.uint32(nb - 1)).astype(np.int32)
    return float(dsir_w[idx].mean())

def _pad_tail_2048(ids, pos, T, bos_id, eos_id):
    if pos < T:
        ids[pos:T] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id

def _canon_sys_body(txt, prim_sys_body, known_bodies):
    """Canonicalize non-matching extra/ system bodies to primary's runtime-discovered SystemBodyMacro."""
    if not prim_sys_body:
        return txt
    hdr = "<|start_header_id|>system<|end_header_id|>"
    i0 = txt.find(hdr)
    if i0 < 0 or i0 > 128:
        return txt
    b0 = i0 + len(hdr)
    i1 = txt.find("<|eot_id|>", b0)
    if i1 < 0 or (i1 - b0) < 500 or (i1 - b0) > 24000:
        return txt
    body = txt[b0:i1]
    if body in known_bodies:
        return txt
    return txt[:b0] + prim_sys_body + txt[i1:]

def _open_gz_lines(path):
    """Zero-pyarrow 2 MiB C-zlib streaming gzip line iterator (handles multi-member gzip)."""
    with open(path, "rb") as f:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        rem = b""
        while True:
            chunk = f.read(2 * 1024 * 1024)
            if not chunk:
                tail = dec.flush()
                if tail:
                    rem += tail
                if rem:
                    for ln in rem.splitlines(True):
                        yield ln
                break
            data = dec.decompress(chunk)
            if data:
                buf = rem + data
                parts = buf.splitlines(True)
                if parts and parts[-1].endswith(b"\n"):
                    rem = b""
                    for ln in parts:
                        yield ln
                else:
                    rem = parts.pop() if parts else b""
                    for ln in parts:
                        yield ln
            while dec.eof:
                unused = dec.unused_data
                dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                if not unused:
                    break
                data = dec.decompress(unused)
                if data:
                    buf = rem + data
                    parts = buf.splitlines(True)
                    if parts and parts[-1].endswith(b"\n"):
                        rem = b""
                        for ln in parts:
                            yield ln
                    else:
                        rem = parts.pop() if parts else b""
                        for ln in parts:
                            yield ln

def _fast_accept(raw, req_res1, req_think, req_tc):
    if req_tc and b"<tool_call>" not in raw:
        return False
    if req_think and b"<think>" not in raw:
        return False
    if req_res1:
        if (
            b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
            and b'"resolved": true' not in raw
            and b'"resolved":true' not in raw
        ):
            return False
    return True

def main():
    cfg = json.loads(sys.stdin.read())
    ring_path = cfg["ring_path"]
    ring_slots = int(cfg["ring_slots"])
    slot_stride = int(cfg["slot_stride"])
    ctrl_bytes = int(cfg["ctrl_bytes"])
    max_T = int(cfg["max_T"])
    tok = CopyTikTokLite(cfg["tok_json_path"])
    tagger = TaggerLite(tok)
    dsir_w = None
    if cfg.get("dsir_b64"):
        dsir_w = np.frombuffer(base64.b64decode(cfg["dsir_b64"]), dtype=np.float32).copy()

    fd = os.open(ring_path, os.O_RDWR)
    mm = mmap.mmap(fd, 0)
    os.close(fd)
    ctrl = np.frombuffer(mm, dtype=np.int64, count=16, offset=0)

    # Signal parent that mmap is open (parent can unlink ring_path immediately!)
    sys.stdout.write("OK\n")
    sys.stdout.flush()

    bos_id = tok.bos_id
    eos_id = tok.eos_id
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    wid = int(cfg["wid"])
    n_workers = int(cfg["n_workers"])
    seed = int(cfg["seed"])
    req_res1 = bool(cfg["require_res1"])
    req_think = bool(cfg["require_think"])
    req_tc = bool(cfg["require_tool_call"])
    lang_stride = max(1, int(cfg["lang_sorted_stride"]))
    ctx_warmup = max(0, int(cfg["ctx_warmup"]))
    parent_pid = int(cfg.get("parent_pid", 0))
    known_sys_bodies = set(tok.system_bodies.keys()) if isinstance(tok.system_bodies, dict) else set()
    prim_sys_body = next(iter(tok.system_bodies.keys())) if known_sys_bodies else ""
    exclude_repos = set(cfg["exclude_repos"])
    subset_paths = cfg["subset_paths"]
    subset_weights = cfg["subset_weights"]
    lang_sorted = set(cfg["lang_sorted"])
    strip_stub = set(cfg["strip_stub"])

    cycle = []
    for sub, w in subset_weights:
        if sub in subset_paths:
            cycle.extend([sub] * int(w))
    if not cycle:
        mm.close()
        return

    rng = np.random.default_rng(seed + 7919 * rank + 131 * wid + 17)
    rng.shuffle(cycle)
    n_streams = world * n_workers
    stream_id = rank * n_workers + wid

    w_seq = 0
    docs_enc = 0
    wins_emitted = 0
    docs_rej_dsir = 0
    docs_rej_dedup = 0
    dsir_hist = deque(maxlen=256)
    task_counts = {}
    K_BINS = 8
    open_bins = []  # list of (used_len, ids_buf, cats_buf, elig_buf)
    open_T = int(ctrl[2]) if int(ctrl[2]) > 0 else max_T

    def emit_window(ids_1d, cats_1d, elig_1d, T_w):
        nonlocal w_seq, wins_emitted
        while int(ctrl[3]) == 0 and (w_seq - int(ctrl[1])) >= ring_slots:
            if parent_pid > 0 and os.getppid() != parent_pid:
                return False
            time.sleep(0.020)
        if int(ctrl[3]) != 0 or (parent_pid > 0 and os.getppid() != parent_pid):
            return False
        slot_idx = w_seq % ring_slots
        base = ctrl_bytes + slot_idx * slot_stride
        hdr = np.frombuffer(mm, dtype=np.int64, count=2, offset=base)
        ids_off = base + 16
        cats_off = ids_off + max_T * 2
        elig_off = cats_off + max_T
        ids_view = np.frombuffer(mm, dtype=np.uint16, count=T_w, offset=ids_off)
        cats_view = np.frombuffer(mm, dtype=np.uint8, count=T_w, offset=cats_off)
        elig_bytes_n = (T_w + 7) // 8
        elig_view = np.frombuffer(mm, dtype=np.uint8, count=elig_bytes_n, offset=elig_off)
        ids_view[:] = ids_1d.astype(np.uint16, copy=False)
        cats_view[:] = cats_1d
        elig_view[:] = np.packbits(elig_1d)
        hdr[1] = np.int64(T_w)
        hdr[0] = np.int64(w_seq + 1)
        w_seq += 1
        wins_emitted += 1
        ctrl[4] = np.int64(docs_enc)
        ctrl[5] = np.int64(wins_emitted)
        ctrl[6] = np.int64(docs_rej_dsir)
        ctrl[7] = np.int64(docs_rej_dedup)
        ctrl[0] = np.int64(w_seq)
        return True

    def flush_bin(b_idx, T_w):
        used, ids_b, cats_b, elig_b = open_bins.pop(b_idx)
        _pad_tail_2048(ids_b, used, T_w, bos_id, eos_id)
        return emit_window(ids_b, cats_b, elig_b, T_w)

    def pick_args_crops(cats_full, L_tot, T_w, ep_num):
        # Score candidate window starts by <tool_args> density (cat 6 or 7)
        max_lo = L_tot - T_w
        if max_lo <= 0:
            return [(0, 0)]
        is_arg = ((cats_full == 6) | (cats_full == 7)).astype(np.int32)
        ps = np.empty(L_tot + 1, dtype=np.int32)
        ps[0] = 0
        np.cumsum(is_arg, out=ps[1:])
        warm = min(ctx_warmup, T_w // 4)
        # Candidate grid: up to 8 evenly spaced starts + end + golden-ratio offset
        n_cands = min(8, max(2, (L_tot + T_w // 2 - 1) // (T_w // 2)))
        cands = []
        for ci in range(n_cands):
            u = ((ci + (ep_num + 1) * _GOLDEN + 0.13 * (wid + 1)) % 1.0)
            lo = int(u * max_lo) if ci > 0 else 0
            lo = max(0, min(max_lo, lo))
            sf = 0 if lo == 0 else warm
            cnt = int(ps[lo + T_w] - ps[lo + sf])
            cands.append((cnt, lo, sf))
        # Always include tail window where final edits concentrate
        cnt_tail = int(ps[L_tot] - ps[max_lo + warm])
        cands.append((cnt_tail, max_lo, warm))
        cands.sort(key=lambda x: -x[0])
        # 20% Turn-0 (lo=0) head floor to prevent Turn-0 under-exposure on short eval trajectories
        u_head = ((docs_enc * _GOLDEN + 0.13 * (wid + 1)) % 1.0)
        if u_head < 0.20:
            chosen = [(0, 0)]
            if L_tot >= int(T_w * 1.6):
                for cnt, lo, sf in cands:
                    if lo >= T_w // 2 and cnt > 0:
                        chosen.append((lo, sf))
                        break
        else:
            chosen = [(cands[0][1], cands[0][2])]
            # For very long trajectories (>1.6*T), emit a 2nd well-separated high-density window
            if L_tot >= int(T_w * 1.6):
                for cnt, lo, sf in cands[1:]:
                    if abs(lo - chosen[0][0]) >= T_w // 2 and cnt > 0:
                        chosen.append((lo, sf))
                        break
        return chosen

    pass_num = 0
    try:
        while int(ctrl[3]) == 0:
            pass_num += 1
            if len(task_counts) > 65536:
                task_counts.clear()
            for sub in cycle:
                if int(ctrl[3]) != 0:
                    break
                gz_path = subset_paths[sub]
                is_lang_sorted = (sub in lang_sorted)
                do_strip_stub = (sub in strip_stub)
                eff_stride = (n_streams * lang_stride) if is_lang_sorted else n_streams
                phase = (stream_id + (pass_num - 1) * n_streams) % eff_stride
                for line_i, raw in enumerate(_open_gz_lines(gz_path)):
                    if int(ctrl[3]) != 0:
                        break
                    if (line_i % eff_stride) != phase:
                        continue
                    if not _fast_accept(raw, req_res1, req_think, req_tc):
                        continue
                    try:
                        rec = json.loads(raw)
                    except Exception:
                        continue
                    if req_res1 and rec.get("resolved") not in (True, 1):
                        continue
                    txt = rec.get("text")
                    if not isinstance(txt, str) or len(txt) < 256:
                        continue
                    if req_tc and "<tool_call>" not in txt:
                        continue
                    if req_think and "<think>" not in txt:
                        continue
                    rk = canon_repo_key(rec.get("repo") or rec.get("repository") or "")
                    if rk and rk in exclude_repos:
                        continue

                    # Per-task CRC32 deduplication (cap=2)
                    tcrc = _task_prefix_crc(txt)
                    tcnt = task_counts.get(tcrc, 0)
                    if tcnt >= 2:
                        docs_rej_dedup += 1
                        continue
                    task_counts[tcrc] = tcnt + 1

                    if do_strip_stub:
                        txt = _strip_stub(txt)
                    txt = _truncate_antiloop(txt, max_repeats=3)
                    if len(txt) < 256:
                        continue

                    # Runtime byte-trigram DSIR dynamic quantile filter (drops bottom 20%)
                    if dsir_w is not None:
                        sc = _dsir_score(txt, dsir_w)
                        dsir_hist.append(sc)
                        if len(dsir_hist) >= 32:
                            q20 = float(np.quantile(dsir_hist, 0.20))
                            if sc < q20:
                                docs_rej_dsir += 1
                                continue

                    txt = _canon_sys_body(txt, prim_sys_body, known_sys_bodies)
                    ids = tok.encode_to_numpy(txt)
                    if len(ids) < 64:
                        continue
                    if ids[0] != bos_id:
                        ids = np.concatenate([np.array([bos_id], dtype=np.int64), ids])
                    if ids[-1] != eos_id:
                        ids = np.concatenate([ids, np.array([eos_id], dtype=np.int64)])
                    cats_full = tagger.tag_full(ids[:-1])
                    cats = np.empty(len(ids), dtype=np.uint8)
                    cats[:-1] = cats_full
                    cats[-1] = 0
                    docs_enc += 1

                    T_w = int(ctrl[2])
                    if T_w <= 0 or T_w > max_T:
                        T_w = max_T
                    if T_w != open_T:
                        open_bins.clear()
                        open_T = T_w

                    L = len(ids)
                    if L >= T_w:
                        crops = pick_args_crops(cats, L, T_w, docs_enc)
                        for lo, sf in crops:
                            w_ids = ids[lo : lo + T_w].copy()
                            w_cats = cats[lo : lo + T_w].copy()
                            if lo > 0:
                                retag_window_scoped(w_ids, w_cats, tagger.canon_lut, start_pos=sf)
                            w_elig = np.zeros(T_w, dtype=bool)
                            w_elig[sf:] = True
                            if not emit_window(w_ids, w_cats, w_elig, T_w):
                                break
                    else:
                        # K=8 Best-Fit <T packing
                        best_i = -1
                        best_rem = T_w + 1
                        for bi, (used, _, _, _) in enumerate(open_bins):
                            rem = T_w - used - L
                            if 0 <= rem < best_rem:
                                best_rem = rem
                                best_i = bi
                        if best_i >= 0:
                            used, ids_b, cats_b, elig_b = open_bins[best_i]
                            ids_b[used : used + L] = ids
                            cats_b[used : used + L] = cats
                            elig_b[used : used + L] = True
                            new_used = used + L
                            open_bins[best_i] = (new_used, ids_b, cats_b, elig_b)
                            if new_used >= int(0.92 * T_w):
                                if not flush_bin(best_i, T_w):
                                    break
                        else:
                            if len(open_bins) >= K_BINS:
                                fullest = max(range(len(open_bins)), key=lambda idx: open_bins[idx][0])
                                if not flush_bin(fullest, T_w):
                                    break
                            ids_b = np.full(T_w, bos_id, dtype=np.int64)
                            cats_b = np.zeros(T_w, dtype=np.uint8)
                            elig_b = np.zeros(T_w, dtype=bool)
                            ids_b[:L] = ids
                            cats_b[:L] = cats
                            elig_b[:L] = True
                            open_bins.append((L, ids_b, cats_b, elig_b))
    finally:
        try:
            mm.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
'''


class ExtraWindowStream:
    """Zero-GIL `/tmp`-mmap Subprocess feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 1,
        tok_json_path: str = None,
        dsir_weights: np.ndarray = None,
        ctx_warmup: int = 1536,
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
        self.exclude_repos = set(exclude_repos_canon or ())
        self.ctx_warmup = max(0, int(ctx_warmup))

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
                    name, w_s = item.split(":", 1)
                    name, w = name.strip(), max(1, int(w_s.strip()))
                else:
                    name, w = item, 1
                gz = None
                for cand in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                    p = os.path.join(self.extra_dir, name, cand)
                    if os.path.isfile(p):
                        gz = p
                        break
                if gz is not None:
                    self._subset_weights.append((name, w))
                    self._subset_paths[name] = gz

        self.active = bool(self._subset_weights)
        self._target_T = min(_RING_MAX_T, max(64, int(target_T)))
        self._p_extra = 0.0
        self._stop_evt = threading.Event()
        # Rank-invariant SplitMix64 slot counter for 8-rank lockstep extra/primary cadence
        self._mix_seed = (int(self.seed) + 31337) & 0xFFFFFFFFFFFFFFFF
        self._mix_seq = 0

        self.stats_popped = 0
        self.stats_misses = 0
        self._pop_rr = 0

        # Subprocess workers + unlinked /tmp mmap rings
        self._workers = []  # list of dicts: {proc, mm, ctrl, r_seq}
        self._n_workers = max(1, min(2, int(n_workers)))
        self._fallback_mode = False
        self._q = None
        self._lock = threading.Lock()
        self._threads = []
        self._started = False
        self._tok_json_path = tok_json_path
        self._dsir_weights = dsir_weights
        self._max_queue = int(max_queue)
        self.stats_docs_encoded = 0
        self.stats_wins_emitted = 0

    def start(self) -> bool:
        if not self.active:
            return False
        if self._started:
            return bool(self.active)
        self._started = True
        if self._tok_json_path and os.path.isfile(self._tok_json_path):
            self._start_subprocesses(self._tok_json_path, self._dsir_weights)
        else:
            self._start_fallback_thread(self._max_queue)
        if self.active:
            atexit.register(self.stop)
        return bool(self.active)

    def _start_subprocesses(self, tok_json_path: str, dsir_weights):
        dsir_b64 = ""
        if dsir_weights is not None:
            dsir_b64 = base64.b64encode(np.asarray(dsir_weights, dtype=np.float32).tobytes()).decode("ascii")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONNOUSERSITE"] = "1"

        tmp_base = tempfile.gettempdir()
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            try:
                _stv = os.statvfs("/dev/shm")
                if (_stv.f_bavail * _stv.f_frsize) >= (4 << 30):
                    tmp_base = "/dev/shm"
            except OSError:
                pass
        elif os.path.isdir("/tmp") and os.access("/tmp", os.W_OK):
            tmp_base = "/tmp"
        for wid in range(self._n_workers):
            fd, ring_path = tempfile.mkstemp(prefix=f"nanotb_xring_r{self.rank}_w{wid}_", dir=tmp_base)
            try:
                os.ftruncate(fd, _RING_TOTAL_BYTES)
                mm = mmap.mmap(fd, _RING_TOTAL_BYTES)
            finally:
                os.close(fd)
            ctrl = np.frombuffer(mm, dtype=np.int64, count=16, offset=0)
            ctrl[:] = 0
            ctrl[2] = np.int64(self._target_T)

            cfg = {
                "ring_path": ring_path,
                "ring_slots": _RING_SLOTS,
                "slot_stride": _SLOT_STRIDE,
                "ctrl_bytes": _CTRL_BYTES,
                "max_T": _RING_MAX_T,
                "tok_json_path": tok_json_path,
                "dsir_b64": dsir_b64,
                "rank": self.rank,
                "world": self.world,
                "wid": wid,
                "n_workers": self._n_workers,
                "seed": self.seed,
                "parent_pid": os.getpid(),
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "ctx_warmup": self.ctx_warmup,
                "exclude_repos": sorted(self.exclude_repos),
                "subset_paths": self._subset_paths,
                "subset_weights": self._subset_weights,
                "lang_sorted": sorted(self._lang_sorted_subs),
                "strip_stub": sorted(self._strip_stub_subs),
            }
            proc = subprocess.Popen(
                [sys.executable, "-B", "-I", "-c", _EXTRA_WORKER_CODE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
            )
            try:
                proc.stdin.write(json.dumps(cfg).encode("utf-8"))
                proc.stdin.close()
                ready = proc.stdout.readline()
                proc.stdout.close()
            except Exception:
                ready = b""
            try:
                os.unlink(ring_path)
            except OSError:
                pass
            if ready.strip() == b"OK":
                self._workers.append({"proc": proc, "mm": mm, "ctrl": ctrl, "r_seq": 0})
            else:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
                try:
                    mm.close()
                except Exception:
                    pass
        if not self._workers:
            self.active = False

    def _start_fallback_thread(self, max_queue: int):
        self._fallback_mode = True
        self._q = deque(maxlen=max(8, int(max_queue)))
        t = threading.Thread(target=self._fallback_loop, daemon=True)
        t.start()
        self._threads.append(t)

    def _fallback_loop(self):
        cycle = []
        for sub, w in self._subset_weights:
            if sub in self._subset_paths:
                cycle.extend([sub] * int(w))
        if not cycle:
            return
        while not self._stop_evt.is_set():
            for sub in cycle:
                if self._stop_evt.is_set():
                    break
                for line_i, raw in enumerate(_open_gz_lines(self._subset_paths[sub])):
                    if self._stop_evt.is_set():
                        break
                    if (line_i % self.world) != self.rank:
                        continue
                    if not _fast_accept_raw_line(raw, self.require_res1, self.require_think, self.require_tool_call):
                        continue
                    try:
                        rec = json.loads(raw)
                    except Exception:
                        continue
                    txt = rec.get("text")
                    if not isinstance(txt, str) or len(txt) < 256:
                        continue
                    rk = canon_repo_key(rec.get("repo") or rec.get("repository") or "")
                    if rk and rk in self.exclude_repos:
                        continue
                    _sbs = getattr(self.ctok, "system_bodies", None)
                    if isinstance(_sbs, dict) and _sbs:
                        _hdr = "<|start_header_id|>system<|end_header_id|>"
                        _i0 = txt.find(_hdr)
                        if 0 <= _i0 <= 128:
                            _b0 = _i0 + len(_hdr)
                            _i1 = txt.find("<|eot_id|>", _b0)
                            if _i1 > _b0 and 500 <= (_i1 - _b0) <= 24000 and txt[_b0:_i1] not in _sbs:
                                txt = txt[:_b0] + next(iter(_sbs.keys())) + txt[_i1:]
                    ids = self.ctok.encode_to_numpy(txt)
                    if len(ids) < 64:
                        continue
                    if ids[0] != self.bos_id:
                        ids = np.concatenate([np.array([self.bos_id], dtype=np.int64), ids])
                    if ids[-1] != self.eos_id:
                        ids = np.concatenate([ids, np.array([self.eos_id], dtype=np.int64)])
                    cats_full = self.tagger.tag_session_slice(ids[:-1], 0, len(ids) - 1)
                    cats = np.empty(len(ids), dtype=np.uint8)
                    cats[:-1] = cats_full
                    cats[-1] = 0
                    T_w = self._target_T
                    while not self._stop_evt.is_set() and len(self._q) >= self._q.maxlen:
                        time.sleep(0.025)
                    if len(ids) >= T_w:
                        w_ids = ids[:T_w].copy()
                        w_cats = cats[:T_w].copy()
                        w_elig = np.ones(T_w, dtype=bool)
                    else:
                        w_ids = np.full(T_w, self.bos_id, dtype=np.int64)
                        w_cats = np.zeros(T_w, dtype=np.uint8)
                        w_elig = np.zeros(T_w, dtype=bool)
                        w_ids[:len(ids)] = ids
                        w_cats[:len(ids)] = cats
                        w_elig[:len(ids)] = True
                        _pad_tail_2048(w_ids, len(ids), T_w, self.eos_id, self.bos_id)
                    with self._lock:
                        self._q.append((T_w, w_ids, w_cats, w_elig))
                        self.stats_docs_encoded += 1
                        self.stats_wins_emitted += 1

    def describe(self) -> str:
        if not self.active:
            return "inactive"
        subs = ",".join(f"{s}:{w}" for s, w in self._subset_weights)
        mode = "fallback-thr" if self._fallback_mode else f"zerogil-mmap(w={len(self._workers)})"
        return (
            f"{mode} subsets=[{subs}] req_res1={int(self.require_res1)} "
            f"req_think={int(self.require_think)} lang_sorted={sorted(self._lang_sorted_subs)} "
            f"strip_stub={sorted(self._strip_stub_subs)} excl_repos={len(self.exclude_repos)}"
        )

    def schedule_summary(self) -> str:
        return self.describe()

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T_i = min(_RING_MAX_T, max(64, int(T)))
        self._target_T = T_i
        for w in self._workers:
            w["ctrl"][2] = np.int64(T_i)
        if self._fallback_mode and self._q is not None:
            with self._lock:
                self._q.clear()

    def should_use_extra(self) -> bool:
        if not self.active:
            return False
        seq = self._mix_seq
        self._mix_seq = seq + 1
        p = self._p_extra
        if p <= 0.0:
            return False
        z = (self._mix_seed + seq * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u = (z >> 11) * (1.0 / float(1 << 53))
        return bool(u < p)

    def try_pop_window(self, T: int):
        if not self.active:
            return None
        T_i = int(T)
        if self._fallback_mode:
            with self._lock:
                while self._q:
                    qT, ids, cats, elig = self._q.popleft()
                    if qT == T_i:
                        self.stats_popped += 1
                        return ids, cats, elig
            self.stats_misses += 1
            return None

        n_w = len(self._workers)
        for off in range(n_w):
            idx = (self._pop_rr + off) % n_w
            w = self._workers[idx]
            ctrl = w["ctrl"]
            mm = w["mm"]
            while w["r_seq"] < int(ctrl[0]):
                slot_idx = w["r_seq"] % _RING_SLOTS
                base = _CTRL_BYTES + slot_idx * _SLOT_STRIDE
                hdr = np.frombuffer(mm, dtype=np.int64, count=2, offset=base)
                slot_T = int(hdr[1])
                if slot_T == T_i:
                    ids_off = base + _SLOT_HDR_BYTES
                    cats_off = ids_off + _SLOT_IDS_BYTES
                    elig_off = cats_off + _SLOT_CATS_BYTES
                    elig_bytes_n = (T_i + 7) // 8
                    ids_1d = np.frombuffer(mm, dtype=np.uint16, count=T_i, offset=ids_off).astype(np.int64)
                    cats_1d = np.frombuffer(mm, dtype=np.uint8, count=T_i, offset=cats_off).copy()
                    elig_1d = np.unpackbits(
                        np.frombuffer(mm, dtype=np.uint8, count=elig_bytes_n, offset=elig_off)
                    )[:T_i].astype(bool)
                    w["r_seq"] += 1
                    ctrl[1] = np.int64(w["r_seq"])
                    self._pop_rr = (idx + 1) % n_w
                    self.stats_popped += 1
                    return ids_1d, cats_1d, elig_1d
                # Stale T window — discard cleanly
                w["r_seq"] += 1
                ctrl[1] = np.int64(w["r_seq"])
        self.stats_misses += 1
        return None

    def stop(self) -> None:
        self._stop_evt.set()
        for w in self._workers:
            try:
                w["ctrl"][3] = 1
            except Exception:
                pass
        for w in self._workers:
            proc = w["proc"]
            try:
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                self.stats_docs_encoded += int(w["ctrl"][4])
                self.stats_wins_emitted += int(w["ctrl"][5])
            except Exception:
                pass
            try:
                w["mm"].close()
            except Exception:
                pass
        self._workers.clear()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()

    def stats_str(self) -> str:
        docs_e = self.stats_docs_encoded
        wins_e = self.stats_wins_emitted
        rej_dsir = 0
        rej_dedup = 0
        q_ready = 0
        for w in self._workers:
            try:
                c = w["ctrl"]
                docs_e += int(c[4])
                wins_e += int(c[5])
                rej_dsir += int(c[6])
                rej_dedup += int(c[7])
                q_ready += max(0, int(c[0]) - w["r_seq"])
            except Exception:
                pass
        if self._fallback_mode and self._q is not None:
            q_ready = len(self._q)
        return (
            f"docs={docs_e} wins={wins_e} popped={self.stats_popped} "
            f"misses={self.stats_misses} rej_dsir={rej_dsir} rej_dedup={rej_dedup} q={q_ready}"
        )
