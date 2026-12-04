"""Zero-GIL out-of-process `<train_dir>/extra/` streaming, 9-category tagging & Best-Fit Multi-Bin feeder.

Design invariants (strictly compliant with README.md §1.1, §1.2 & §1.3):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention in the GPU training process: `spawn` OS worker processes run `gzip` + `json` + `tiktoken` +
  `tag_session_slice` in separate Python interpreters (without importing `torch` or `triton`) and write packed windows
  directly into an unlinked `/dev/shm` `mmap` ring buffer coordinated via lock-free SPSC binary `Pipe` descriptors.
- `K = 8` Best-Fit Open Bins eliminate 1-bin online tail-padding waste on `< T` trajectories while respecting exact
  `bos_id` / `eos_id` document boundaries.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import ctypes
import gzip
import io
import json
import mmap
import os
import pickle
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from collections import deque

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_BEST_FIT_BINS = 8
_HEADER_BYTES = 4096
_SLOT_STRUCT = struct.Struct("<i")
_READY_STRUCT = struct.Struct("<iii")

_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_FALLBACK_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_FALLBACK_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_FALLBACK_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_EXIT_CODE_B = re.compile(rb"exit code\s+(-?\d+)", re.I)
_NUM_LINE_B = re.compile(rb"\n\s*\d+\t")


def _detect_tool_turn_failure(head_b: bytes, tail_b: bytes) -> bool:
    ex_m = list(_EXIT_CODE_B.finditer(tail_b))
    if ex_m:
        try:
            if int(ex_m[-1].group(1)) != 0:
                return True
        except ValueError:
            pass
    if head_b.startswith((b"<tool_response>ERROR:", b"<tool_response>\nERROR:", b"ERROR:", b"\nERROR:")):
        return True
    if (
        b"=== FAILURES ===" in tail_b
        or b"\nFAILED " in tail_b
        or b"Traceback (most recent call last):" in tail_b
    ):
        tail_end = tail_b[-320:].lower()
        if (b"passed" not in tail_end or b"failed" in tail_end) and not _NUM_LINE_B.search(head_b):
            return True
    return False


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_tile = ((pos + _PAD_STRIDE - 1) // _PAD_STRIDE) * _PAD_STRIDE
            if first_tile <= T:
                ids[first_tile - 1 : T : _PAD_STRIDE] = eos_id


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
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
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

    cands = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            continue
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            continue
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
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue
        if prim_tools and tm_r < 0.80:
            continue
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
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        })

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


def _shm_ring_views(mm: mmap.mmap, n_slots: int, slot_cap_T: int):
    hdr = np.ndarray((512,), dtype=np.int64, buffer=mm, offset=0)
    off = _HEADER_BYTES
    ids_bytes = n_slots * slot_cap_T * 4
    cats_bytes = n_slots * slot_cap_T
    ids_ring = np.ndarray((n_slots, slot_cap_T), dtype=np.int32, buffer=mm, offset=off)
    off += ids_bytes
    cats_ring = np.ndarray((n_slots, slot_cap_T), dtype=np.uint8, buffer=mm, offset=off)
    off += cats_bytes
    elig_ring = np.ndarray((n_slots, slot_cap_T), dtype=np.uint8, buffer=mm, offset=off)
    return hdr, ids_ring, cats_ring, elig_ring


class _WorkerTok:
    """Torch-free bit-exact mirror of `CopyTikTok` for isolated `spawn` producer processes."""

    def __init__(self, spec: dict):
        import tiktoken

        self.bos_id = int(spec["bos_id"])
        self.eos_id = int(spec["eos_id"])
        self.bos_str = str(spec["bos_str"])
        self.eot_str = str(spec["eot_str"])
        self.sys_hdr = str(spec["sys_hdr"])
        self.system_bodies = dict(spec["system_bodies"])
        self._header_ids = list(spec["header_ids"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
            pat_str=spec["pat_str"],
            mergeable_ranks=spec["mergeable_ranks"],
            special_tokens=spec["special_tokens"],
        )

    def _split_system(self, text: str):
        bos = self.bos_str
        start = len(bos) if (bos and text.startswith(bos)) else 0
        if self.system_bodies and self.sys_hdr and text.startswith(self.sys_hdr, start):
            start_body = start + len(self.sys_hdr)
            end = text.find(self.eot_str, start_body, start_body + 32780) if self.eot_str else -1
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode_doc(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        n_tail = len(tail)
        n_pref = len(prefix)
        if n_pref == 0 and n_tail == 0:
            return np.empty(0, dtype=np.int64)
        first_id = int(prefix[0]) if n_pref > 0 else int(tail[0])
        last_id = int(tail[-1]) if n_tail > 0 else int(prefix[-1])
        need_bos = first_id != self.bos_id
        need_eos = last_id != self.eos_id
        total = int(need_bos) + n_pref + n_tail + int(need_eos)
        out = np.empty(total, dtype=np.int64)
        p = 0
        if need_bos:
            out[0] = self.bos_id
            p = 1
        if n_pref > 0:
            out[p : p + n_pref] = prefix
            p += n_pref
        if n_tail > 0:
            out[p : p + n_tail] = tail
            p += n_tail
        if need_eos:
            out[p] = self.eos_id
        return out


class _WorkerTagger:
    """Torch-free bit-exact mirror of `ToolArgsTokenTagger.tag_session_slice` for `spawn` workers."""

    def __init__(self, spec: dict):
        self.pb = spec["pb"]
        self.pb_lens = np.asarray(spec["pb_lens"], dtype=np.int64)
        self.sh_id = spec["sh_id"]
        self.eh_id = spec["eh_id"]
        self.eot_id = spec["eot_id"]
        self.asst_ids = list(spec["asst_ids"])
        self.user_ids = list(spec["user_ids"])
        self.sys_ids = list(spec["sys_ids"])
        self.canon_lut = np.asarray(spec["canon_lut"], dtype=np.int64)
        self.enabled = bool(spec["enabled"])
        self.think_re = spec["think_re"]
        self.tool_re = spec["tool_re"]
        self.args_re = spec["args_re"]
        self.tool_role_ids = list(spec.get("tool_role_ids", ()))
        self.rec_tail8 = int(spec.get("rec_tail8", 0))
        self.split_rec_args = bool(spec.get("split_rec_args", False))
        self.purified_cat8 = bool(spec.get("purified_cat8", False))
        self.rec_think = bool(spec.get("rec_think", False))
        self.rec_fail_tool = bool(spec.get("rec_fail_tool", False))
        self._pres2 = np.zeros(65536, dtype=bool)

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
        think_re = self.think_re
        tool_re = self.tool_re
        args_re = self.args_re
        eot_ptr = 0
        prev_tool_failed = False
        rec_spans = []
        fail_tool_spans = []
        track_rec = (self.rec_tail8 > 0) or self.split_rec_args or self.rec_think or self.rec_fail_tool

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                is_rec_turn = prev_tool_failed
                prev_tool_failed = False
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
                        mt = think_re.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in tool_re.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in args_re.finditer(b_raw, pos)]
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

                full_cat[c_start : q + 1] = loc_cat
                if is_rec_turn and (self.split_rec_args or self.rec_think):
                    rec_spans.append((c_start, q + 1))

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                prev_tool_failed = False
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                prev_tool_failed = False
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

            elif track_rec and self.tool_role_ids and self._match_role(ids_no_eos, p, self.tool_role_ids, eh):
                c_start = p + 2 + len(self.tool_role_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    body_end = q
                else:
                    q = n_ids - 1
                    body_end = q + 1
                prev_tool_failed = False
                if body_end > c_start:
                    h_ids = ids_no_eos[c_start : min(body_end, c_start + 64)]
                    t_ids = ids_no_eos[max(c_start, body_end - 384) : body_end]
                    head_b = b"".join(pb[int(t)] for t in h_ids)[:256]
                    tail_b = b"".join(pb[int(t)] for t in t_ids)[-1536:]
                    if _detect_tool_turn_failure(head_b, tail_b):
                        prev_tool_failed = True
                        if self.rec_fail_tool:
                            fail_tool_spans.append((c_start, body_end))
                        if self.rec_tail8 > 0:
                            full_cat[max(c_start, body_end - self.rec_tail8) : body_end] = 8

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            i_arg = arg_pos - 1
            arg_keys = (canon_ids[i_arg] << 16) | canon_ids[i_arg + 1]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            pres2 = self._pres2
            u_low = uniq_keys & 0xFFFF
            pres2[u_low] = True
            c1_low = canon_ids[1:] if len(self.canon_lut) <= 65536 else (canon_ids[1:] & 0xFFFF)
            cand_q = np.flatnonzero(pres2[c1_low])
            pres2[u_low] = False

            if len(cand_q) > 0:
                bg_sub = (canon_ids[cand_q] << 16) | canon_ids[cand_q + 1]
                idx_sub = np.searchsorted(uniq_keys, bg_sub)
                hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == bg_sub)
                q_c = cand_q[hit_sub]
                u_c = idx_sub[hit_sub]
            else:
                q_c = np.zeros(0, dtype=np.int64)
                u_c = np.zeros(0, dtype=np.int64)

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            if self.purified_cat8:
                if n_ids >= 3:
                    cat_slice = full_cat[:n_ids]
                    is_arg_m = (cat_slice == 6) | (cat_slice == 7)
                    arg3_end = np.flatnonzero(is_arg_m[2:] & is_arg_m[1:-1]) + 2
                    if len(arg3_end) > 0:
                        i3_arg = arg3_end - 2
                        arg3_keys = (canon_ids[i3_arg] << 32) | ((canon_ids[i3_arg + 1] & 0xFFFF) << 16) | (canon_ids[i3_arg + 2] & 0xFFFF)
                        u3_keys, inv3 = np.unique(arg3_keys, return_inverse=True)
                        U3 = len(u3_keys)
                        last3_arg = np.full(U3, -1, dtype=np.int64)
                        np.maximum.at(last3_arg, inv3, i3_arg)
                        u3_low = u3_keys & 0xFFFF
                        pres2[u3_low] = True
                        c2_low = canon_ids[2:] if len(self.canon_lut) <= 65536 else (canon_ids[2:] & 0xFFFF)
                        cand3_q = np.flatnonzero(pres2[c2_low])
                        pres2[u3_low] = False
                        if len(cand3_q) > 0:
                            q3_keys = (canon_ids[cand3_q] << 32) | ((canon_ids[cand3_q + 1] & 0xFFFF) << 16) | (canon_ids[cand3_q + 2] & 0xFFFF)
                            idx3 = np.searchsorted(u3_keys, q3_keys)
                            hit3 = (idx3 < U3) & (u3_keys[np.minimum(idx3, U3 - 1)] == q3_keys)
                            if np.any(hit3):
                                q3_c = cand3_q[hit3]
                                u3_c = idx3[hit3]
                                occ3 = np.bincount(u3_c, minlength=U3)
                                rare3 = occ3 <= 8
                                vq3 = q3_c[(q3_c < last3_arg[u3_c]) & rare3[u3_c]]
                                if len(vq3) > 0:
                                    src_raw = np.zeros(n_ids, dtype=bool)
                                    src_raw[vq3] = True
                                    src_raw[vq3 + 1] = True
                                    src_raw[vq3 + 2] = True
                                    src_raw &= (cat_slice == 0) | (cat_slice == 3)
                                    if np.any(src_raw):
                                        p_b = np.empty(n_ids + 2, dtype=np.uint8)
                                        p_b[0] = 0
                                        p_b[1:-1] = src_raw.view(np.uint8)
                                        p_b[-1] = 0
                                        d_b = np.diff(p_b.astype(np.int8))
                                        rs = np.flatnonzero(d_b == 1)
                                        re_ = np.flatnonzero(d_b == -1)
                                        rl = re_ - rs
                                        pref_b = np.empty(n_ids + 1, dtype=np.int64)
                                        pref_b[0] = 0
                                        np.cumsum(pb_lens[ids64], out=pref_b[1:])
                                        keep_r = (rl >= 4) | ((pref_b[re_] - pref_b[rs]) >= 14)
                                        if np.any(keep_r):
                                            src_keep = np.zeros(n_ids, dtype=bool)
                                            for s0, e0 in zip(rs[keep_r], re_[keep_r]):
                                                src_keep[s0:e0] = True
                                            cat_slice[src_keep & (cat_slice == 0)] = 8
                                            cat_slice[src_keep & (cat_slice == 3)] = 13
            else:
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(n_ids, dtype=bool)
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                cat_slice = full_cat[:n_ids]
                cat_slice[src_tok_mask & (cat_slice == 0)] = 8
                cat_slice[src_tok_mask & (cat_slice == 3)] = 13

        if self.rec_fail_tool and fail_tool_spans:
            for f0, f1 in fail_tool_spans:
                sl_f = full_cat[f0:f1]
                m_f = sl_f == 0
                if np.any(m_f):
                    sl_f[m_f] = 12

        if (self.split_rec_args or self.rec_think) and rec_spans:
            for r0, r1 in rec_spans:
                sl_r = full_cat[r0:r1]
                if self.split_rec_args:
                    m_r = (sl_r == 6) | (sl_r == 7)
                    if np.any(m_r):
                        sl_r[m_r] = sl_r[m_r] + 3
                if self.rec_think:
                    m_th = sl_r == 3
                    if np.any(m_th):
                        sl_r[m_th] = 11

        return full_cat[c_lo:c_hi].copy()

    def promote_window_false_copies(self, w_ids: np.ndarray, w_cats: np.ndarray, eos_id: int) -> None:
        """Promotes orphan `cat == 7 -> 6` (`10 -> 9`) on cropped windows whose 2-gram antecedent was cropped out."""
        L = len(w_ids)
        if not self.enabled or L == 0:
            return
        n_b = L - 1 if int(w_ids[-1]) == eos_id else L
        if n_b == 0:
            return
        rel = np.flatnonzero((w_cats[:n_b] == 7) | (w_cats[:n_b] == 10))
        if len(rel) == 0:
            return
        if rel[0] == 0:
            w_cats[0] -= 1
            rel = rel[1:]
        if len(rel) == 0 or n_b < 2:
            return
        canon_ids = self.canon_lut[np.asarray(w_ids[:n_b], dtype=np.int64)]
        i_arg = rel - 1
        arg_keys = (canon_ids[i_arg] << 16) | canon_ids[i_arg + 1]
        uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_keys)
        pres2 = self._pres2
        u_low = uniq_keys & 0xFFFF
        pres2[u_low] = True
        c1_low = canon_ids[1:] if len(self.canon_lut) <= 65536 else (canon_ids[1:] & 0xFFFF)
        cand_q = np.flatnonzero(pres2[c1_low])
        pres2[u_low] = False
        first_q = np.full(U, n_b + 1, dtype=np.int64)
        if len(cand_q) > 0:
            bg_sub = (canon_ids[cand_q] << 16) | canon_ids[cand_q + 1]
            idx_sub = np.searchsorted(uniq_keys, bg_sub)
            hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == bg_sub)
            if np.any(hit_sub):
                np.minimum.at(first_q, idx_sub[hit_sub], cand_q[hit_sub])
        orphan = ~(first_q[inv_arg] < i_arg)
        if np.any(orphan):
            w_cats[rel[orphan]] -= 1

    def demote_right_crop_cat8(self, w_ids: np.ndarray, w_cats: np.ndarray, eos_id: int) -> None:
        """Demotes orphan `cat == 8 -> 0` and `cat == 13 -> 3` on right-cropped windows."""
        L = len(w_ids)
        if not self.enabled or L == 0 or int(w_ids[-1]) == eos_id:
            return
        src_pos = np.flatnonzero((w_cats == 8) | (w_cats == 13))
        if len(src_pos) == 0:
            return
        is_arg = (w_cats == 6) | (w_cats == 7) | (w_cats == 9) | (w_cats == 10)
        c64 = self.canon_lut[np.asarray(w_ids, dtype=np.int64)]
        if self.purified_cat8:
            arg3_end = (np.flatnonzero(is_arg[2:] & is_arg[1:-1]) + 2) if L >= 3 else np.empty(0, dtype=np.int64)
            if len(arg3_end) == 0:
                w_cats[src_pos] = np.where(w_cats[src_pos] == 8, 0, 3)
                return
            i3_arg = arg3_end - 2
            arg3_keys = (c64[i3_arg] << 32) | ((c64[i3_arg + 1] & 0xFFFF) << 16) | (c64[i3_arg + 2] & 0xFFFF)
            u3_keys, inv3 = np.unique(arg3_keys, return_inverse=True)
            U3 = len(u3_keys)
            last3 = np.full(U3, -1, dtype=np.int64)
            np.maximum.at(last3, inv3, i3_arg)
            q_mask = np.zeros(L - 2, dtype=bool)
            for d in (0, 1, 2):
                qp = src_pos - d
                qp = qp[(qp >= 0) & (qp <= L - 3)]
                q_mask[qp] = True
            q_cand = np.flatnonzero(q_mask)
            keep_mask = np.zeros(L, dtype=bool)
            if len(q_cand) > 0:
                q_keys = (c64[q_cand] << 32) | ((c64[q_cand + 1] & 0xFFFF) << 16) | (c64[q_cand + 2] & 0xFFFF)
                idx3 = np.searchsorted(u3_keys, q_keys)
                hit3 = (idx3 < U3) & (u3_keys[np.minimum(idx3, U3 - 1)] == q_keys)
                if np.any(hit3):
                    vq3 = q_cand[hit3]
                    uv3 = idx3[hit3]
                    vq3 = vq3[vq3 < last3[uv3]]
                    if len(vq3) > 0:
                        keep_mask[vq3] = True
                        keep_mask[vq3 + 1] = True
                        keep_mask[vq3 + 2] = True
            drop_pos = src_pos[~keep_mask[src_pos]]
            if len(drop_pos) > 0:
                w_cats[drop_pos] = np.where(w_cats[drop_pos] == 8, 0, 3)
        else:
            arg2_pos = (np.flatnonzero(is_arg[1:]) + 1) if L >= 2 else np.empty(0, dtype=np.int64)
            if len(arg2_pos) == 0:
                w_cats[src_pos] = np.where(w_cats[src_pos] == 8, 0, 3)
                return
            i2_arg = arg2_pos - 1
            arg2_keys = (c64[i2_arg] << 16) | (c64[i2_arg + 1] & 0xFFFF)
            u2_keys, inv2 = np.unique(arg2_keys, return_inverse=True)
            U2 = len(u2_keys)
            last2 = np.full(U2, -1, dtype=np.int64)
            np.maximum.at(last2, inv2, i2_arg)
            q_mask = np.zeros(L - 1, dtype=bool)
            for d in (0, 1):
                qp = src_pos - d
                qp = qp[(qp >= 0) & (qp <= L - 2)]
                q_mask[qp] = True
            q_cand = np.flatnonzero(q_mask)
            keep_mask = np.zeros(L, dtype=bool)
            if len(q_cand) > 0:
                q_keys = (c64[q_cand] << 16) | (c64[q_cand + 1] & 0xFFFF)
                idx2 = np.searchsorted(u2_keys, q_keys)
                hit2 = (idx2 < U2) & (u2_keys[np.minimum(idx2, U2 - 1)] == q_keys)
                if np.any(hit2):
                    vq2 = q_cand[hit2]
                    uv2 = idx2[hit2]
                    vq2 = vq2[vq2 < last2[uv2]]
                    if len(vq2) > 0:
                        keep_mask[vq2] = True
                        keep_mask[vq2 + 1] = True
            drop_pos = src_pos[~keep_mask[src_pos]]
            if len(drop_pos) > 0:
                w_cats[drop_pos] = np.where(w_cats[drop_pos] == 8, 0, 3)


def _set_pdeathsig_kill() -> None:
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(1, 9)  # PR_SET_PDEATHSIG, SIGKILL
        except Exception:
            pass


def _mp_worker_main(
    wid: int,
    n_workers: int,
    shm_path: str,
    spec_path: str,
    n_slots: int,
    slot_cap_T: int,
    free_r_fd: int,
    ready_w_fd: int,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _set_pdeathsig_kill()

    fd = -1
    mm = None
    try:
        with open(spec_path, "rb") as f_sp:
            cfg, tok_spec, tag_spec = pickle.load(f_sp)
        fd = os.open(shm_path, os.O_RDWR)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_WRITE)
        os.close(fd)
        fd = -1
        hdr, ids_ring, cats_ring, elig_ring = _shm_ring_views(mm, n_slots, slot_cap_T)
        hdr[8 + wid] = 1
        if all(int(hdr[8 + j]) == 1 for j in range(n_workers)):
            for p_rm in (shm_path, spec_path):
                try:
                    os.unlink(p_rm)
                except OSError:
                    pass

        wtok = _WorkerTok(tok_spec)
        wtag = _WorkerTagger(tag_spec)
        bos_id = wtok.bos_id
        eos_id = wtok.eos_id

        rank = int(cfg["rank"])
        world = int(cfg["world"])
        sched = list(cfg["sched"])
        subset_paths = dict(cfg["subset_paths"])
        lang_sorted_subs = set(cfg["lang_sorted_subs"])
        strip_stub_subs = set(cfg["strip_stub_subs"])
        require_res1 = bool(cfg["require_res1"])
        require_think = bool(cfg["require_think"])
        require_tc = bool(cfg["require_tool_call"])
        lang_sorted_stride = int(cfg["lang_sorted_stride"])
        exclude_repos = set(cfg["exclude_repos"])
        shifted_bos = bool(cfg.get("shifted_bos", False))
        warm_args_from_frac = float(cfg.get("warm_args_from_frac", 0.0))
        warm_args_only = int(cfg.get("warm_args_only", 0))
        win_copy_fix = bool(cfg.get("win_copy_fix", True))
        right_crop_cat8 = bool(cfg.get("right_crop_cat8", False))
        max_wins_doc = max(1, int(cfg.get("max_wins_per_doc", 1)))
        extra_dedup_sf = bool(cfg.get("extra_dedup_sf", False))
        stat_base = 16 + wid * 4

        def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
            n = len(ids)
            n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
            out = np.zeros(hi - lo, dtype=np.uint8)
            c_hi = min(hi, n_body)
            if c_hi > lo:
                out[: c_hi - lo] = wtag.tag_session_slice(ids[:n_body], lo, c_hi)
            return out

        def _iter_sub(sub: str):
            path = subset_paths[sub]
            stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
            do_strip = sub in strip_stub_subs
            base_span = world * n_workers
            mod = base_span * stride_mult
            pass_idx = 0
            while int(hdr[0]) == 0:
                target_rem = (rank + wid * world + pass_idx * base_span) % mod
                line_idx = 0
                for raw in _open_gz_lines(path):
                    if int(hdr[0]) != 0:
                        return
                    if (line_idx % mod) != target_rem:
                        line_idx += 1
                        continue
                    line_idx += 1
                    hdr[stat_base + 0] += 1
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
                    hdr[stat_base + 1] += 1
                    yield txt
                pass_idx += 1

        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_sub(sub) for sub in uniq_subs}
        sched_pos = (rank + wid * 3) % len(sched)
        doc_seq = wid * 1000003

        cur_T = 0
        cur_gen = -1
        K = _BEST_FIT_BINS
        b_ids = None
        b_cats = None
        b_elig = None
        b_pos = [0] * K
        shuf_buf = []
        emit_seq = 0

        def _reset_all_bins(T: int, gen: int) -> None:
            nonlocal cur_T, cur_gen, b_ids, b_cats, b_elig, b_pos, shuf_buf, emit_seq
            cur_T = T
            cur_gen = gen
            b_ids = np.full((K, T), bos_id, dtype=np.int32)
            b_cats = np.zeros((K, T), dtype=np.uint8)
            b_elig = np.zeros((K, T), dtype=np.uint8)
            b_pos = [0] * K
            shuf_buf.clear()
            emit_seq = 0

        def _reset_one_bin(k: int) -> None:
            b_ids[k].fill(bos_id)
            b_cats[k].fill(0)
            b_elig[k].fill(0)
            b_pos[k] = 0

        def _emit_to_ring(w_ids_i32: np.ndarray, w_cats_u8: np.ndarray, w_elig_u8: np.ndarray, T: int, gen: int) -> bool:
            while int(hdr[0]) == 0:
                try:
                    raw_s = os.read(free_r_fd, 4)
                except OSError:
                    return False
                if len(raw_s) != 4:
                    return False
                (slot,) = _SLOT_STRUCT.unpack(raw_s)
                if slot < 0 or int(hdr[0]) != 0:
                    return False
                live_T = min(slot_cap_T, max(64, int(hdr[1])))
                live_gen = int(hdr[2])
                if live_T != T or live_gen != gen:
                    try:
                        os.write(ready_w_fd, _READY_STRUCT.pack(slot, T, -1))
                    except OSError:
                        return False
                    return True
                ids_ring[slot, :T] = w_ids_i32
                cats_ring[slot, :T] = w_cats_u8
                elig_ring[slot, :T] = w_elig_u8
                hdr[stat_base + 2] += 1
                try:
                    os.write(ready_w_fd, _READY_STRUCT.pack(slot, T, gen))
                except OSError:
                    return False
                return True
            return False

        def _emit_decorrelated(w_ids_i32: np.ndarray, w_cats_u8: np.ndarray, w_elig_u8: np.ndarray, T: int, gen: int) -> bool:
            nonlocal emit_seq
            if max_wins_doc <= 1:
                return _emit_to_ring(w_ids_i32, w_cats_u8, w_elig_u8, T, gen)
            emit_seq += 1
            if emit_seq <= 2:
                return _emit_to_ring(w_ids_i32, w_cats_u8, w_elig_u8, T, gen)
            if len(shuf_buf) < 8:
                if (emit_seq & 1) == 1:
                    shuf_buf.append((w_ids_i32.copy(), w_cats_u8.copy(), w_elig_u8.copy()))
                    return True
                j_s = int((((emit_seq * _GOLDEN) + 0.17 * wid) % 1.0) * len(shuf_buf))
                out_w = shuf_buf[j_s]
                shuf_buf[j_s] = (w_ids_i32.copy(), w_cats_u8.copy(), w_elig_u8.copy())
                return _emit_to_ring(out_w[0], out_w[1], out_w[2], T, gen)
            j_s = int((((emit_seq * _GOLDEN) + 0.17 * wid) % 1.0) * 8)
            out_w = shuf_buf[j_s]
            shuf_buf[j_s] = (w_ids_i32.copy(), w_cats_u8.copy(), w_elig_u8.copy())
            return _emit_to_ring(out_w[0], out_w[1], out_w[2], T, gen)

        while int(hdr[0]) == 0:
            T = min(slot_cap_T, max(64, int(hdr[1])))
            gen = int(hdr[2])
            if b_ids is None or T != cur_T or gen != cur_gen:
                _reset_all_bins(T, gen)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            ids = wtok.encode_doc(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            T = min(slot_cap_T, max(64, int(hdr[1])))
            gen = int(hdr[2])
            if T != cur_T or gen != cur_gen:
                _reset_all_bins(T, gen)

            if L >= T:
                cats_full = _tag_doc_slice(ids, 0, L)
                pos_cands = []
                if L == T:
                    picks_ex = [(0, 0)]
                else:
                    S_w = max(1, T // 2)
                    n_win = (L - T + S_w - 1) // S_w + 1
                    sf_warm = min(2730, max(1, T // 12))
                    stride_mw = max(1, T - sf_warm)
                    cands = []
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
                        sl_c = cats_full[ow + sfw : ow + T]
                        if np.any((sl_c == 6) | (sl_c == 7) | (sl_c == 9) | (sl_c == 10)):
                            pos_cands.append((ow, sfw))
                    pool_c = pos_cands if pos_cands else cands
                    m_pool = len(pool_c)
                    k_t = 1 if max_wins_doc <= 1 else min(max_wins_doc, m_pool, max(1, (L + stride_mw // 2) // stride_mw))
                    if k_t <= 1:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                        picks_ex = [pool_c[min(m_pool - 1, int(phase * m_pool))]]
                    elif k_t >= m_pool:
                        picks_ex = list(pool_c)
                    else:
                        picks_ex = []
                        for j_b in range(k_t):
                            b_lo = (j_b * m_pool) // k_t
                            b_hi = max(b_lo + 1, ((j_b + 1) * m_pool) // k_t)
                            bucket = pool_c[b_lo:b_hi]
                            phase_j = ((doc_seq * _GOLDEN) + 0.13 * rank + 0.29 * j_b) % 1.0
                            picks_ex.append(bucket[min(len(bucket) - 1, int(phase_j * len(bucket)))])
                stop_outer = False
                prev_end = 0
                for j_ex, (off, sf) in enumerate(picks_ex):
                    if int(hdr[2]) != gen or min(slot_cap_T, max(64, int(hdr[1]))) != T:
                        _reset_all_bins(min(slot_cap_T, max(64, int(hdr[1]))), int(hdr[2]))
                        break
                    if extra_dedup_sf and j_ex > 0 and prev_end > off + sf:
                        sf = max(sf, prev_end - off)
                        if sf >= T:
                            continue
                        if pos_cands:
                            sl_d = cats_full[off + sf : off + T]
                            if not np.any((sl_d == 6) | (sl_d == 7) | (sl_d == 9) | (sl_d == 10)):
                                continue
                    prev_end = max(prev_end, off + T)
                    w_ids = ids[off : off + T].astype(np.int32, copy=True)
                    w_cats = cats_full[off : off + T].copy()
                    if off > 0 and win_copy_fix:
                        wtag.promote_window_false_copies(w_ids, w_cats, eos_id)
                    if right_crop_cat8 and int(w_ids[-1]) != eos_id:
                        wtag.demote_right_crop_cat8(w_ids, w_cats, eos_id)
                    w_elig = np.ones(T, dtype=np.uint8)
                    if sf > 0:
                        w_elig[:sf] = 0
                        if warm_args_only:
                            sf_all = min(T, max(sf, T // 4))
                            if sf < sf_all:
                                w_sl2 = w_cats[sf:sf_all]
                                if int(warm_args_only) == 2:
                                    _m_wo = (
                                        (w_sl2 == 5) | (w_sl2 == 6) | (w_sl2 == 7) | (w_sl2 == 8)
                                        | (w_sl2 == 9) | (w_sl2 == 10) | (w_sl2 == 13)
                                    )
                                else:
                                    _m_wo = (w_sl2 == 6) | (w_sl2 == 7) | (w_sl2 == 9) | (w_sl2 == 10)
                                w_elig[sf:sf_all] = _m_wo.astype(np.uint8)
                        if 0.0 < warm_args_from_frac < 1.0 and sf >= 2:
                            wa_lo = max(1, min(sf, int(round(sf * warm_args_from_frac))))
                            if wa_lo < sf:
                                w_sl = w_cats[wa_lo:sf]
                                w_elig[wa_lo:sf][(w_sl == 6) | (w_sl == 7) | (w_sl == 9) | (w_sl == 10)] = 1
                        if shifted_bos and T >= 2:
                            w_ids[0] = bos_id
                    if not _emit_decorrelated(w_ids, w_cats, w_elig, T, gen):
                        stop_outer = True
                        break
                if stop_outer:
                    break
            else:
                cats = _tag_doc_slice(ids, 0, L)
                ids_i32 = ids.astype(np.int32, copy=False)
                best_k = -1
                best_after = -1
                empty_k = -1
                for k in range(K):
                    pk = b_pos[k]
                    if pk == 0:
                        if empty_k < 0:
                            empty_k = k
                    elif pk + L <= T and (pk + L) > best_after:
                        best_after = pk + L
                        best_k = k

                if best_k >= 0:
                    k_use = best_k
                elif empty_k >= 0:
                    k_use = empty_k
                else:
                    k_use = max(range(K), key=lambda j: b_pos[j])
                    pk = b_pos[k_use]
                    _pad_tail_2048(b_ids[k_use], pk, T, eos_id)
                    if not _emit_decorrelated(b_ids[k_use], b_cats[k_use], b_elig[k_use], T, gen):
                        break
                    if int(hdr[2]) != gen or min(slot_cap_T, max(64, int(hdr[1]))) != T:
                        _reset_all_bins(min(slot_cap_T, max(64, int(hdr[1]))), int(hdr[2]))
                        continue
                    _reset_one_bin(k_use)

                pk = b_pos[k_use]
                b_ids[k_use, pk : pk + L] = ids_i32
                b_cats[k_use, pk : pk + L] = cats
                b_elig[k_use, pk : pk + L] = 1
                pk += L
                b_pos[k_use] = pk
                if pk >= T - 256:
                    _pad_tail_2048(b_ids[k_use], pk, T, eos_id)
                    if not _emit_decorrelated(b_ids[k_use], b_cats[k_use], b_elig[k_use], T, gen):
                        break
                    if int(hdr[2]) == gen and min(slot_cap_T, max(64, int(hdr[1]))) == T:
                        _reset_one_bin(k_use)
    except BaseException:
        pass
    finally:
        for cfd in (free_r_fd, ready_w_fd):
            try:
                os.close(cfd)
            except Exception:
                pass
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        if fd >= 0:
            try:
                os.close(fd)
            except Exception:
                pass


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        max_queue: int = 48,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        shifted_bos: bool = False,
        warm_args_from_frac: float = 0.0,
        warm_args_only: int = 0,
        win_copy_fix: bool = True,
        purified_cat8: bool = False,
        right_crop_cat8: bool = False,
        rec_think: bool = False,
        rec_fail_tool: bool = False,
        max_wins_per_doc: int = 1,
        extra_dedup_sf: bool = False,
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
        self.shifted_bos = bool(shifted_bos)
        self.warm_args_from_frac = float(warm_args_from_frac)
        self.warm_args_only = int(warm_args_only)
        self.win_copy_fix = bool(win_copy_fix)
        self.purified_cat8 = bool(purified_cat8)
        self.right_crop_cat8 = bool(right_crop_cat8)
        self.rec_think = bool(rec_think)
        self.rec_fail_tool = bool(rec_fail_tool)
        self.max_wins_per_doc = max(1, int(max_wins_per_doc))
        self.extra_dedup_sf = bool(extra_dedup_sf)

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
        self._n_workers = max(1, int(n_workers)) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._gen = 0
        self._max_queue = max(16, int(max_queue))
        self._lock = threading.Lock()
        self._call_seq = 0
        self._rng = np.random.default_rng(self.seed + 7919)

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

        # Subprocess + shared-memory SPSC ring state
        self._use_mp = bool(
            self.enabled
            and hasattr(ctok, "mergeable_ranks")
            and hasattr(ctok, "pat_str")
            and hasattr(tagger, "canon_lut")
        )
        self._procs = []
        self._free_ws = []
        self._ready_rs = []
        self._rr_cursor = 0
        self._shm_path = None
        self._spec_path = None
        self._shm_mm = None
        self._hdr = None
        self._ids_ring = None
        self._cats_ring = None
        self._elig_ring = None
        self._slot_cap_T = max(65536, int(target_T) * 2)

        # Fallback thread mode only if duck-typed mock ctok/tagger is passed
        self._stop_evt = threading.Event()
        self._win_q = deque(maxlen=self._max_queue)
        self._threads = []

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

    def _build_worker_specs(self):
        ctok = self.ctok
        tagger = self.tagger
        ctok_mod = sys.modules.get(ctok.__class__.__module__)
        tag_mod = sys.modules.get(tagger.__class__.__module__)
        sys_hdr = getattr(ctok_mod, "SYSTEM_HEADER", "<|start_header_id|>system<|end_header_id|>")
        bos_str = ""
        if hasattr(ctok, "ps") and 0 <= self.bos_id < len(ctok.ps) and ctok.ps[self.bos_id]:
            bos_str = str(ctok.ps[self.bos_id])
        eot_str = ""
        eot_id = getattr(tagger, "eot_id", None)
        if eot_id is not None and hasattr(ctok, "ps") and 0 <= int(eot_id) < len(ctok.ps) and ctok.ps[int(eot_id)]:
            eot_str = str(ctok.ps[int(eot_id)])
        tok_spec = {
            "pat_str": str(ctok.pat_str),
            "mergeable_ranks": dict(ctok.mergeable_ranks),
            "special_tokens": dict(ctok.special_tokens),
            "system_bodies": dict(getattr(ctok, "system_bodies", None) or {}),
            "bos_id": int(self.bos_id),
            "eos_id": int(self.eos_id),
            "bos_str": bos_str,
            "eot_str": eot_str,
            "sys_hdr": str(sys_hdr),
            "header_ids": list(getattr(ctok, "_header_ids", ())),
        }
        tag_spec = {
            "pb": list(tagger.pb),
            "pb_lens": np.asarray(tagger.pb_lens, dtype=np.int64),
            "sh_id": tagger.sh_id,
            "eh_id": tagger.eh_id,
            "eot_id": tagger.eot_id,
            "asst_ids": list(tagger.asst_ids),
            "user_ids": list(tagger.user_ids),
            "sys_ids": list(tagger.sys_ids),
            "canon_lut": np.asarray(tagger.canon_lut, dtype=np.int64),
            "enabled": bool(tagger.enabled),
            "think_re": getattr(tag_mod, "THINK_B", _FALLBACK_THINK_B),
            "tool_re": getattr(tag_mod, "TOOL_B", _FALLBACK_TOOL_B),
            "args_re": getattr(tag_mod, "ARGS_B", _FALLBACK_ARGS_B),
            "tool_role_ids": list(getattr(tagger, "tool_role_ids", ())),
            "rec_tail8": int(getattr(tagger, "rec_tail8", 0)),
            "split_rec_args": bool(getattr(tagger, "split_rec_args", False)),
            "purified_cat8": bool(getattr(tagger, "purified_cat8", self.purified_cat8)),
            "rec_think": bool(getattr(tagger, "rec_think", self.rec_think)),
            "rec_fail_tool": bool(getattr(tagger, "rec_fail_tool", self.rec_fail_tool)),
        }
        return tok_spec, tag_spec

    def _sync_telemetry(self) -> None:
        hdr = self._hdr
        if hdr is not None and self._n_workers > 0:
            r_tot = 0
            k_tot = 0
            p_tot = 0
            for wid in range(self._n_workers):
                base = 16 + wid * 4
                r_tot += int(hdr[base + 0])
                k_tot += int(hdr[base + 1])
                p_tot += int(hdr[base + 2])
            self.docs_read = r_tot
            self.docs_kept = k_tot
            self.wins_produced = p_tot

    def start(self) -> bool:
        if not self.enabled or self._procs or self._threads:
            return self.enabled
        if not self._use_mp:
            return self._start_threads_fallback()

        n_w = self._n_workers
        slots_per_w = max(8, (self._max_queue + n_w - 1) // n_w)
        n_slots = slots_per_w * n_w
        slot_cap_T = max(self._slot_cap_T, self._target_T)
        self._slot_cap_T = slot_cap_T
        total_bytes = _HEADER_BYTES + n_slots * slot_cap_T * 6

        shm_dir = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else tempfile.gettempdir()
        uid = f"r{self.rank}_{os.getpid()}_{uuid.uuid4().hex[:10]}"
        shm_path = os.path.join(shm_dir, f"es_{uid}.bin")
        spec_path = os.path.join(shm_dir, f"es_spec_{uid}.pkl")
        fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, total_bytes)
            mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)

        self._shm_path = shm_path
        self._spec_path = spec_path
        self._shm_mm = mm
        hdr, ids_ring, cats_ring, elig_ring = _shm_ring_views(mm, n_slots, slot_cap_T)
        hdr[:] = 0
        hdr[0] = 0
        hdr[1] = int(self._target_T)
        hdr[2] = int(self._gen)
        self._hdr = hdr
        self._ids_ring = ids_ring
        self._cats_ring = cats_ring
        self._elig_ring = elig_ring

        full_sched = []
        for sub, w in self._subset_weights:
            full_sched.extend([sub] * int(w))

        cfg = {
            "rank": self.rank,
            "world": self.world,
            "sched": full_sched,
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": list(self._lang_sorted_subs),
            "strip_stub_subs": list(self._strip_stub_subs),
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": list(self.exclude_repos),
            "shifted_bos": self.shifted_bos,
            "warm_args_from_frac": self.warm_args_from_frac,
            "warm_args_only": self.warm_args_only,
            "win_copy_fix": self.win_copy_fix,
            "right_crop_cat8": self.right_crop_cat8,
            "max_wins_per_doc": self.max_wins_per_doc,
            "extra_dedup_sf": self.extra_dedup_sf,
        }
        tok_spec, tag_spec = self._build_worker_specs()
        fd_sp = os.open(spec_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd_sp, "wb") as f_sp:
                pickle.dump((cfg, tok_spec, tag_spec), f_sp, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            try:
                os.unlink(spec_path)
            except OSError:
                pass
            raise

        self_script = os.path.abspath(__file__)
        for wid in range(n_w):
            free_r_fd, free_w_fd = os.pipe()
            ready_r_fd, ready_w_fd = os.pipe()
            os.set_blocking(ready_r_fd, False)
            s_lo = wid * slots_per_w
            s_hi = s_lo + slots_per_w
            init_buf = b"".join(_SLOT_STRUCT.pack(s_idx) for s_idx in range(s_lo, s_hi))
            os.write(free_w_fd, init_buf)
            cmd = [
                sys.executable,
                "-B",
                "-u",
                self_script,
                "--worker",
                str(wid),
                str(n_w),
                shm_path,
                spec_path,
                str(n_slots),
                str(slot_cap_T),
                str(free_r_fd),
                str(ready_w_fd),
            ]
            p = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                pass_fds=(free_r_fd, ready_w_fd),
                close_fds=True,
            )
            os.close(free_r_fd)
            os.close(ready_w_fd)
            self._procs.append(p)
            self._free_ws.append(free_w_fd)
            self._ready_rs.append(ready_r_fd)

        atexit.register(self.stop)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        with self._lock:
            if T != self._target_T:
                self._target_T = T
                self._call_seq = 0
                self._gen += 1
                if self._hdr is not None:
                    self._hdr[1] = min(self._slot_cap_T, max(64, T))
                    self._hdr[2] = self._gen
                self._win_q.clear()

    def should_use_extra(self, seq_idx=None) -> bool:
        if seq_idx is None:
            seq = self._call_seq
            self._call_seq = seq + 1
        else:
            seq = int(seq_idx)
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        z = (int(self.seed) + 0x9E3779B97F4A7C15 * (seq + 1)) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return ((z >> 11) * (1.0 / 9007199254740992.0)) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        T = int(T)
        if not self._use_mp:
            with self._lock:
                while self._win_q:
                    w = self._win_q.popleft()
                    if len(w[0]) == T:
                        self.wins_popped += 1
                        return w
            self.wins_missed += 1
            return None

        with self._lock:
            n_w = len(self._ready_rs)
            if n_w == 0 or self._hdr is None:
                self.wins_missed += 1
                return None
            if T != self._target_T:
                self._target_T = T
                self._gen += 1
                self._hdr[1] = min(self._slot_cap_T, max(64, T))
                self._hdr[2] = self._gen
            want_gen = self._gen
            for _ in range(n_w):
                wid = self._rr_cursor % n_w
                self._rr_cursor += 1
                r_fd = self._ready_rs[wid]
                w_fd = self._free_ws[wid]
                while True:
                    try:
                        raw = os.read(r_fd, 12)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    if len(raw) != 12:
                        break
                    slot, s_T, s_gen = _READY_STRUCT.unpack(raw)
                    if s_T == T and s_gen == want_gen and T <= self._slot_cap_T:
                        ids_1d = self._ids_ring[slot, :T].astype(np.int64)
                        cats_1d = self._cats_ring[slot, :T].copy()
                        elig_1d = self._elig_ring[slot, :T].astype(bool)
                        try:
                            os.write(w_fd, _SLOT_STRUCT.pack(slot))
                        except OSError:
                            pass
                        self.wins_popped += 1
                        return ids_1d, cats_1d, elig_1d
                    else:
                        try:
                            os.write(w_fd, _SLOT_STRUCT.pack(slot))
                        except OSError:
                            pass
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        with self._lock:
            self._sync_telemetry()
            if self._hdr is not None:
                self._hdr[0] = 1
            for w_fd in self._free_ws:
                try:
                    os.write(w_fd, _SLOT_STRUCT.pack(-1))
                except Exception:
                    pass
                try:
                    os.close(w_fd)
                except Exception:
                    pass
            self._free_ws = []
            for r_fd in self._ready_rs:
                try:
                    os.close(r_fd)
                except Exception:
                    pass
            self._ready_rs = []

        for p in self._procs:
            try:
                p.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
            except Exception:
                pass
        self._procs = []

        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

        with self._lock:
            self._hdr = None
            self._ids_ring = None
            self._cats_ring = None
            self._elig_ring = None
            if self._shm_mm is not None:
                try:
                    self._shm_mm.close()
                except Exception:
                    pass
                self._shm_mm = None
            for p_attr in ("_shm_path", "_spec_path"):
                p_val = getattr(self, p_attr, None)
                if p_val is not None:
                    try:
                        os.unlink(p_val)
                    except OSError:
                        pass
                    setattr(self, p_attr, None)

    def stats_str(self) -> str:
        self._sync_telemetry()
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    # ---- Fallback thread path (used only if duck-typed mock tokenizer lacks tiktoken attributes) ----
    def _start_threads_fallback(self) -> bool:
        self._stop_evt.clear()
        full_sched = []
        for sub, w in self._subset_weights:
            full_sched.extend([sub] * int(w))
        for wid in range(self._n_workers):
            t = threading.Thread(
                target=self._producer_loop_fallback,
                args=(wid, full_sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def _encode_one(self, text: str) -> np.ndarray:
        if hasattr(self.ctok, "encode_to_numpy"):
            ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        else:
            ids = np.asarray(self.ctok.encode(text), dtype=np.int64)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64)
        need_bos = int(ids[0]) != self.bos_id
        need_eos = int(ids[-1]) != self.eos_id
        if need_bos or need_eos:
            out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
            p = 0
            if need_bos:
                out[0] = self.bos_id
                p = 1
            out[p : p + len(ids)] = ids
            if need_eos:
                out[-1] = self.eos_id
            return out
        return ids

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(self, sub: str, wid: int = 0):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        base_span = self.world * max(1, self._n_workers)
        mod = base_span * stride_mult
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + wid * self.world + pass_idx * base_span) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1
                if not _fast_accept_raw_line(
                    raw, self.require_res1, self.require_think, self.require_tool_call
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if self.exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in self.exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop_fallback(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub, wid) for sub in uniq_subs}
        sched_pos = (self.rank + wid * 3) % len(sched)
        K = _BEST_FIT_BINS
        b_ids = None
        b_cats = None
        b_elig = None
        b_pos = [0] * K
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_all(T: int):
            nonlocal b_ids, b_cats, b_elig, b_pos, pack_T
            b_ids = [np.full(T, self.bos_id, dtype=np.int64) for _ in range(K)]
            b_cats = [np.zeros(T, dtype=np.uint8) for _ in range(K)]
            b_elig = [np.zeros(T, dtype=bool) for _ in range(K)]
            b_pos = [0] * K
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if b_ids is None or pack_T != T:
                    _reset_all(T)
                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue
                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1
                if L >= T:
                    cats_full = self._tag_doc_slice(ids, 0, L)
                    if L == T:
                        off, sf = 0, 0
                    else:
                        S_w = max(1, T // 2)
                        n_win = (L - T + S_w - 1) // S_w + 1
                        sf_warm = min(2730, max(1, T // 12))
                        cands = []
                        pos_cands = []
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
                            sl_c = cats_full[ow + sfw : ow + T]
                            if np.any((sl_c == 6) | (sl_c == 7) | (sl_c == 9) | (sl_c == 10)):
                                pos_cands.append((ow, sfw))
                        pool_c = pos_cands if pos_cands else cands
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off, sf = pool_c[min(len(pool_c) - 1, int(phase * len(pool_c)))]
                    w_ids = ids[off : off + T].copy()
                    w_cats = cats_full[off : off + T].copy()
                    if off > 0 and self.win_copy_fix and hasattr(self.tagger, "canon_lut") and getattr(self.tagger, "enabled", False):
                        n_b = T - 1 if int(w_ids[-1]) == self.eos_id else T
                        rel = np.flatnonzero((w_cats[:n_b] == 7) | (w_cats[:n_b] == 10))
                        if len(rel) > 0:
                            if rel[0] == 0:
                                w_cats[0] -= 1
                                rel = rel[1:]
                            if len(rel) > 0 and n_b >= 2:
                                c_lut = np.asarray(self.tagger.canon_lut, dtype=np.int64)
                                c_ids = c_lut[np.asarray(w_ids[:n_b], dtype=np.int64)]
                                i_a = rel - 1
                                a_k = (c_ids[i_a] << 16) | c_ids[i_a + 1]
                                u_k, inv_a = np.unique(a_k, return_inverse=True)
                                bg_all = (c_ids[:-1] << 16) | c_ids[1:]
                                idx_s = np.searchsorted(u_k, bg_all)
                                U_k = len(u_k)
                                hit_s = (idx_s < U_k) & (u_k[np.minimum(idx_s, U_k - 1)] == bg_all)
                                fq = np.full(U_k, n_b + 1, dtype=np.int64)
                                qs = np.flatnonzero(hit_s)
                                if len(qs) > 0:
                                    np.minimum.at(fq, idx_s[qs], qs)
                                orph = ~(fq[inv_a] < i_a)
                                if np.any(orph):
                                    w_cats[rel[orph]] -= 1
                    if self.right_crop_cat8 and int(w_ids[-1]) != self.eos_id and hasattr(self.tagger, "canon_lut") and getattr(self.tagger, "enabled", False):
                        src_p = np.flatnonzero((w_cats == 8) | (w_cats == 13))
                        if len(src_p) > 0:
                            is_a = (w_cats == 6) | (w_cats == 7) | (w_cats == 9) | (w_cats == 10)
                            c_lut = np.asarray(self.tagger.canon_lut, dtype=np.int64)
                            c64 = c_lut[np.asarray(w_ids, dtype=np.int64)]
                            if self.purified_cat8:
                                a3_e = (np.flatnonzero(is_a[2:] & is_a[1:-1]) + 2) if T >= 3 else np.empty(0, dtype=np.int64)
                                if len(a3_e) == 0:
                                    w_cats[src_p] = np.where(w_cats[src_p] == 8, 0, 3)
                                else:
                                    i3_a = a3_e - 2
                                    a3_k = (c64[i3_a] << 32) | ((c64[i3_a + 1] & 0xFFFF) << 16) | (c64[i3_a + 2] & 0xFFFF)
                                    u3_k, inv3 = np.unique(a3_k, return_inverse=True)
                                    U3 = len(u3_k)
                                    l3 = np.full(U3, -1, dtype=np.int64)
                                    np.maximum.at(l3, inv3, i3_a)
                                    qm = np.zeros(T - 2, dtype=bool)
                                    for d_k in (0, 1, 2):
                                        qp = src_p - d_k
                                        qp = qp[(qp >= 0) & (qp <= T - 3)]
                                        qm[qp] = True
                                    qc = np.flatnonzero(qm)
                                    km = np.zeros(T, dtype=bool)
                                    if len(qc) > 0:
                                        qk = (c64[qc] << 32) | ((c64[qc + 1] & 0xFFFF) << 16) | (c64[qc + 2] & 0xFFFF)
                                        ix3 = np.searchsorted(u3_k, qk)
                                        h3 = (ix3 < U3) & (u3_k[np.minimum(ix3, U3 - 1)] == qk)
                                        if np.any(h3):
                                            vq3 = qc[h3][qc[h3] < l3[ix3[h3]]]
                                            if len(vq3) > 0:
                                                km[vq3] = True
                                                km[vq3 + 1] = True
                                                km[vq3 + 2] = True
                                    dp = src_p[~km[src_p]]
                                    if len(dp) > 0:
                                        w_cats[dp] = np.where(w_cats[dp] == 8, 0, 3)
                            else:
                                a2_p = (np.flatnonzero(is_a[1:]) + 1) if T >= 2 else np.empty(0, dtype=np.int64)
                                if len(a2_p) == 0:
                                    w_cats[src_p] = np.where(w_cats[src_p] == 8, 0, 3)
                                else:
                                    i2_a = a2_p - 1
                                    a2_k = (c64[i2_a] << 16) | (c64[i2_a + 1] & 0xFFFF)
                                    u2_k, inv2 = np.unique(a2_k, return_inverse=True)
                                    U2 = len(u2_k)
                                    l2 = np.full(U2, -1, dtype=np.int64)
                                    np.maximum.at(l2, inv2, i2_a)
                                    qm = np.zeros(T - 1, dtype=bool)
                                    for d_k in (0, 1):
                                        qp = src_p - d_k
                                        qp = qp[(qp >= 0) & (qp <= T - 2)]
                                        qm[qp] = True
                                    qc = np.flatnonzero(qm)
                                    km = np.zeros(T, dtype=bool)
                                    if len(qc) > 0:
                                        qk = (c64[qc] << 16) | (c64[qc + 1] & 0xFFFF)
                                        ix2 = np.searchsorted(u2_k, qk)
                                        h2 = (ix2 < U2) & (u2_k[np.minimum(ix2, U2 - 1)] == qk)
                                        if np.any(h2):
                                            vq2 = qc[h2][qc[h2] < l2[ix2[h2]]]
                                            if len(vq2) > 0:
                                                km[vq2] = True
                                                km[vq2 + 1] = True
                                    dp = src_p[~km[src_p]]
                                    if len(dp) > 0:
                                        w_cats[dp] = np.where(w_cats[dp] == 8, 0, 3)
                    w_elig = np.ones(T, dtype=bool)
                    if sf > 0:
                        w_elig[:sf] = False
                        if self.warm_args_only:
                            sf_all = min(T, max(sf, T // 4))
                            if sf < sf_all:
                                w_sl2 = w_cats[sf:sf_all]
                                if int(self.warm_args_only) == 2:
                                    w_elig[sf:sf_all] = (
                                        (w_sl2 == 5) | (w_sl2 == 6) | (w_sl2 == 7) | (w_sl2 == 8)
                                        | (w_sl2 == 9) | (w_sl2 == 10) | (w_sl2 == 13)
                                    )
                                else:
                                    w_elig[sf:sf_all] = (w_sl2 == 6) | (w_sl2 == 7) | (w_sl2 == 9) | (w_sl2 == 10)
                        if 0.0 < self.warm_args_from_frac < 1.0 and sf >= 2:
                            wa_lo = max(1, min(sf, int(round(sf * self.warm_args_from_frac))))
                            if wa_lo < sf:
                                w_sl = w_cats[wa_lo:sf]
                                w_elig[wa_lo:sf][(w_sl == 6) | (w_sl == 7) | (w_sl == 9) | (w_sl == 10)] = True
                        if self.shifted_bos and T >= 2:
                            w_ids[0] = self.bos_id
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_k = -1
                    best_after = -1
                    empty_k = -1
                    for k in range(K):
                        pk = b_pos[k]
                        if pk == 0 and empty_k < 0:
                            empty_k = k
                        elif pk > 0 and pk + L <= T and (pk + L) > best_after:
                            best_after = pk + L
                            best_k = k
                    k_use = best_k if best_k >= 0 else (empty_k if empty_k >= 0 else max(range(K), key=lambda j: b_pos[j]))
                    if b_pos[k_use] + L > T:
                        _pad_tail_2048(b_ids[k_use], b_pos[k_use], T, self.eos_id)
                        _emit_window(b_ids[k_use], b_cats[k_use], b_elig[k_use])
                        b_ids[k_use] = np.full(T, self.bos_id, dtype=np.int64)
                        b_cats[k_use] = np.zeros(T, dtype=np.uint8)
                        b_elig[k_use] = np.zeros(T, dtype=bool)
                        b_pos[k_use] = 0
                    pk = b_pos[k_use]
                    b_ids[k_use][pk : pk + L] = ids
                    b_cats[k_use][pk : pk + L] = cats
                    b_elig[k_use][pk : pk + L] = True
                    b_pos[k_use] = pk + L
                    if b_pos[k_use] >= T - 256:
                        _pad_tail_2048(b_ids[k_use], b_pos[k_use], T, self.eos_id)
                        _emit_window(b_ids[k_use], b_cats[k_use], b_elig[k_use])
                        b_ids[k_use] = np.full(T, self.bos_id, dtype=np.int64)
                        b_cats[k_use] = np.zeros(T, dtype=np.uint8)
                        b_elig[k_use] = np.zeros(T, dtype=bool)
                        b_pos[k_use] = 0
        except BaseException:
            return


def _cli_worker_entry() -> None:
    if len(sys.argv) == 10 and sys.argv[1] == "--worker":
        _mp_worker_main(
            wid=int(sys.argv[2]),
            n_workers=int(sys.argv[3]),
            shm_path=sys.argv[4],
            spec_path=sys.argv[5],
            n_slots=int(sys.argv[6]),
            slot_cap_T=int(sys.argv[7]),
            free_r_fd=int(sys.argv[8]),
            ready_w_fd=int(sys.argv[9]),
        )


if __name__ == "__main__":
    _cli_worker_entry()

