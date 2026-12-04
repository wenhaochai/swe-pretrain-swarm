"""Zero-GIL out-of-process async `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention in the training process (DATA_TRACK.md v2 fix): gzip decompression, JSON parsing,
  `tiktoken` BPE encoding, and 9-category transducer tagging run inside isolated CPU-only (`CUDA_VISIBLE_DEVICES=""`,
  zero `torch`/`triton` import) child processes streaming compact binary frames over anonymous `os.pipe()` descriptors
  (`0 B` in `/dev/shm`, `0` left-over `/tmp` files, automatic kernel pipe backpressure, and parent-death watchdog).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import base64
import gzip
import io
import json
import os
os.environ.setdefault("RAYON_NUM_THREADS", "2")
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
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
_N_OPEN_BINS = 8
_GOLDEN = 0.6180339887498949
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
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
_ARGS_SPAN_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*\})\s*\}\s*</tool_call>\Z',
    re.DOTALL,
)
_FRAME_MAGIC = 0x45585731
_CTRL_MAGIC = 0x54534554
_HDR_STRUCT = struct.Struct("<IIII")


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Match `train.py` `_pad_tail_64`: place `<eos>` at `pos` and every BN=64 block boundary (preserving `<bos>` fill)."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        first_63 = ((pos >> 6) + 1) * 64 - 1
        if first_63 < T:
            ids[first_63:T:64] = eos_id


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


# ------------------------------------------------------------------------------
# Zero-Torch / Zero-Triton Lightweight Tokenizer + 9-Category Tagger for Workers
# ------------------------------------------------------------------------------
class _LiteCopyTikTok:
    """Bit-exact `CopyTikTok` clone importing only `tiktoken` + `numpy` (zero `torch`/`triton` overhead)."""

    def __init__(self, tok_json_path: str):
        import tiktoken

        with open(tok_json_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.pat_str = d["pat_str"]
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
            pat_str=self.pat_str,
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

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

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


class _LiteTagger:
    """Bit-exact `ToolArgsTokenTagger` clone operating purely in NumPy."""

    def __init__(self, ctok: _LiteCopyTikTok, cfg: dict):
        self.pb = ctok.pb
        self.pb_lens = ctok.pb_lens
        self.sh_id = cfg["sh_id"]
        self.eh_id = cfg["eh_id"]
        self.eot_id = cfg["eot_id"]
        self.asst_ids = list(cfg["asst_ids"])
        self.user_ids = list(cfg["user_ids"])
        self.sys_ids = list(cfg["sys_ids"])
        self.canon_lut = np.frombuffer(base64.b64decode(cfg["canon_lut_b64"]), dtype=np.int64).copy()
        self.canon_u32 = self.canon_lut.astype(np.uint32)
        self.think_open_id = ctok.token_to_id("<think>")
        self.think_close_id = ctok.token_to_id("</think>")
        self.tc_open_id = ctok.token_to_id("<tool_call>")
        self.tc_close_id = ctok.token_to_id("</tool_call>")
        self._fast_tok_ids = (
            self.think_open_id is not None
            and self.think_close_id is not None
            and self.tc_open_id is not None
            and self.tc_close_id is not None
            and self.pb[self.think_open_id] == b"<think>"
            and self.pb[self.think_close_id] == b"</think>"
            and self.pb[self.tc_open_id] == b"<tool_call>"
            and self.pb[self.tc_close_id] == b"</tool_call>"
            and not any(
                (i != self.tc_open_id and b"<tool_call" in b)
                or (i != self.think_open_id and b"<think" in b)
                for i, b in enumerate(self.pb)
            )
        )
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
        fast_tok = self._fast_tok_ids
        th_open = self.think_open_id
        th_close = self.think_close_id
        tc_open = self.tc_open_id
        tc_close = self.tc_close_id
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
                    n_body_t = len(body_ids)
                    body_cat = loc_cat[:n_body_t]
                    if fast_tok and int(pb_lens[int(body_ids[0])]) > 0:
                        t0 = int(body_ids[0])
                        th_k0 = -1
                        if t0 == th_open:
                            th_k0 = 0
                        elif pb[t0] == b"\n" and n_body_t > 1 and int(body_ids[1]) == th_open:
                            th_k0 = 1
                        scan_start = 0
                        if th_k0 >= 0:
                            closes_th = np.flatnonzero(body_ids[th_k0 + 1 :] == th_close)
                            if len(closes_th) > 0:
                                th_end = th_k0 + 1 + int(closes_th[0]) + 1
                            else:
                                th_end = n_body_t
                            th_slice = body_ids[:th_end]
                            body_cat[:th_end][pb_lens[th_slice] > 0] = 3
                            scan_start = th_end
                        elif pb[t0] == b"\n":
                            body_cat[0] = 3
                            scan_start = 1
                        if scan_start < n_body_t:
                            rem = body_ids[scan_start:]
                            tc_opens = np.flatnonzero(rem == tc_open)
                            if len(tc_opens) > 0:
                                o0 = int(tc_opens[0])
                                tc_closes = np.flatnonzero(rem[o0:] == tc_close)
                                if len(tc_closes) > 0:
                                    sub_lo = scan_start + o0
                                    sub_hi = sub_lo + int(tc_closes[-1]) + 1
                                    sub_ids = body_ids[sub_lo:sub_hi]
                                    b_sub = b"".join(pb[int(t)] for t in sub_ids)
                                    lens_sub = pb_lens[sub_ids]
                                    last_b = np.cumsum(lens_sub, dtype=np.int64) - 1
                                    valid_sub = lens_sub > 0
                                    tc_spans = []
                                    arg_spans = []
                                    for m in _TOOL_B.finditer(b_sub):
                                        ts, te = m.start(), m.end()
                                        tc_spans.append((ts, te))
                                        ma = _ARGS_SPAN_B.match(b_sub, ts, te)
                                        if ma is not None:
                                            arg_spans.append((ma.start(1), ma.end(1)))
                                    sub_cat = body_cat[sub_lo:sub_hi]
                                    if tc_spans:
                                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                                        is_tc = valid_sub & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                                        sub_cat[is_tc] = 5
                                    if arg_spans:
                                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                                        is_arg = valid_sub & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                                        sub_cat[is_arg] = 6
                    else:
                        b_raw = b"".join(pb[int(t)] for t in body_ids)
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        last_b = ends - 1
                        valid_tok = lens > 0

                        pos = 0
                        if b_raw.startswith(b"\n"):
                            pos = 1
                        if b_raw.startswith(b"<think>", pos):
                            mt = _THINK_B.match(b_raw, pos)
                            pos = mt.end() if mt else len(b_raw)

                        is_think = valid_tok & (last_b < pos)
                        body_cat[is_think] = 3

                        tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                        arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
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
            canon_ids = self.canon_u32[ids_no_eos]
            bg_canon = (canon_ids[:-1] << np.uint32(16)) | canon_ids[1:]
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


def retag_window_copy_fast(
    ids_seg: np.ndarray,
    cats_seg: np.ndarray,
    eos_id: int,
    canon_u32: np.ndarray,
    do_left: bool = True,
    do_right: bool = False,
    eot_id: int = -1,
) -> np.ndarray:
    """Bidirectional window-local copy/hindsight category recalibration (`bpb.py`-exact 32K visibility):
    - `do_left`: promotes `cat7 -> cat6` when no matching canonical bigram antecedent exists in `[0, i)`.
    - `do_right`: demotes orphaned `cat8 -> 3/0` when its downstream `<tool_args>` consumer fell beyond `n_eff`.
    """
    L = len(ids_seg)
    n_eff = L - 1 if (L > 0 and int(ids_seg[L - 1]) == eos_id) else L
    out = cats_seg.copy()
    if n_eff < 2 or canon_u32 is None:
        if do_left and n_eff == 1 and out[0] == 7:
            out[0] = 6
        if do_right and n_eff >= 1:
            is_8 = out[:n_eff] == 8
            if np.any(is_8):
                out[:n_eff][is_8] = 0
        return out
    has_7 = bool(do_left and np.any(out[:n_eff] == 7))
    has_8 = bool(do_right and np.any(out[:n_eff] == 8))
    if not (has_7 or has_8):
        return out
    if has_7:
        out[:n_eff][out[:n_eff] == 7] = 6
    arg_pos = np.flatnonzero((out[:n_eff] == 6) | (out[:n_eff] == 7))
    arg_pos = arg_pos[arg_pos >= 1]
    canon_ids = canon_u32[ids_seg[:n_eff]]
    bg_canon = (canon_ids[:-1] << np.uint32(16)) | canon_ids[1:]
    keep8 = np.zeros(n_eff, dtype=bool)
    if len(arg_pos) > 0:
        i_arg = arg_pos - 1
        arg_keys = bg_canon[i_arg]
        uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_keys)
        idx_c = np.searchsorted(uniq_keys, bg_canon)
        hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
        q_c = np.flatnonzero(hit_c)
        if has_7:
            first_q = np.full(U, n_eff + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, idx_c[q_c], q_c)
            out[arg_pos[first_q[inv_arg] < i_arg]] = 7
        if has_8 and len(q_c) > 0:
            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)
            u_c = idx_c[q_c]
            valid_qc = q_c[q_c < last_i_arg[u_c]]
            if len(valid_qc) > 0:
                keep8[valid_qc] = True
                keep8[valid_qc + 1] = True
    if has_8:
        orphan8 = np.flatnonzero((out[:n_eff] == 8) & (~keep8))
        if len(orphan8) > 0:
            out[orphan8] = 0
            if eot_id >= 0:
                eot_pos = np.flatnonzero(ids_seg[:n_eff] == eot_id)
                bounds = [0] + (eot_pos + 1).tolist() + ([n_eff] if (len(eot_pos) == 0 or int(eot_pos[-1]) + 1 < n_eff) else [])
                for bi in range(len(bounds) - 1):
                    b0, b1 = bounds[bi], bounds[bi + 1]
                    if b1 > b0:
                        seg_c = cats_seg[b0:b1]
                        if np.any((seg_c >= 3) & (seg_c <= 7)):
                            m_o = (orphan8 >= b0) & (orphan8 < b1)
                            if np.any(m_o):
                                out[orphan8[m_o]] = 3
    return out


def _write_all(fd: int, data: memoryview) -> bool:
    mv = memoryview(data)
    off = 0
    n = len(mv)
    while off < n:
        try:
            w = os.write(fd, mv[off:])
        except (BrokenPipeError, OSError):
            return False
        if w <= 0:
            return False
        off += w
    return True


def _read_exact(fd: int, n: int):
    buf = bytearray(n)
    mv = memoryview(buf)
    off = 0
    while off < n:
        try:
            r = os.read(fd, mv[off:])
        except OSError:
            return None
        if not r:
            return None
        off += len(r)
        if len(r) > 0 and isinstance(r, bytes):
            mv[off - len(r) : off] = r
    return bytes(buf)


def _read_exact_fast(fd: int, n: int):
    chunks = []
    rem = n
    while rem > 0:
        try:
            chunk = os.read(fd, rem)
        except OSError:
            return None
        if not chunk:
            return None
        chunks.append(chunk)
        rem -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _worker_main(cfg_path: str, wid: int, data_w_fd: int, ctrl_r_fd: int) -> None:
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    except Exception:
        pass
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ctok = _LiteCopyTikTok(cfg["tok_json_path"])
    tagger = _LiteTagger(ctok, cfg)
    ppid_expected = int(cfg["ppid"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    target_T = int(cfg["target_T"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    exclude_repos = set(cfg["exclude_repos"])
    sched = list(cfg["sched_by_worker"][wid])
    shifted_bos = bool(cfg.get("shifted_bos", False))
    prefix_ramp = bool(cfg.get("prefix_ramp", True))
    win_retag = int(cfg.get("win_retag", 2))
    win_mode = str(cfg.get("win_mode", "unipos")).strip().lower()
    ctx_warmup_frac = float(cfg.get("ctx_warmup_frac", 1.0 / 16.0))
    bos_id = ctok.bos_id
    eos_id = ctok.eos_id
    eot_id_w = -1 if tagger.eot_id is None else int(tagger.eot_id)

    if not _write_all(data_w_fd, memoryview(b"RDY!")):
        return
    if not sched:
        return

    docs_read_acc = 0
    docs_kept_acc = 0
    stopped = False

    def _poll_ctrl_or_parent() -> bool:
        nonlocal target_T, stopped
        if os.getppid() != ppid_expected:
            stopped = True
            return False
        while True:
            try:
                rlist, _, _ = select.select([ctrl_r_fd], [], [], 0.0)
            except Exception:
                stopped = True
                return False
            if not rlist:
                return True
            msg = _read_exact_fast(ctrl_r_fd, 8)
            if msg is None or len(msg) < 8:
                stopped = True
                return False
            mg, val = struct.unpack("<II", msg)
            if mg == _CTRL_MAGIC and val > 0:
                target_T = int(val)

    def _encode_one(text: str) -> np.ndarray:
        ids = ctok.encode_to_numpy(text).astype(np.int64, copy=False)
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

    def _iter_subset_docs(sub: str):
        nonlocal docs_read_acc, docs_kept_acc
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not stopped:
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx & 63) == 0 and not _poll_ctrl_or_parent():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                docs_read_acc += 1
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
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tc and "<tool_call>" not in txt:
                    continue
                docs_kept_acc += 1
                yield txt
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    open_bins = []
    pack_T = 0
    doc_seq = wid * 1000003

    def _new_bin(T: int):
        return [
            np.full(T, bos_id, dtype=np.int64),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=np.uint8),
            0,
        ]

    def _emit_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_u8: np.ndarray) -> bool:
        nonlocal docs_read_acc, docs_kept_acc
        T_cur = len(ids_1d)
        hdr = _HDR_STRUCT.pack(_FRAME_MAGIC, T_cur, docs_read_acc, docs_kept_acc)
        docs_read_acc = 0
        docs_kept_acc = 0
        ids_u16 = np.asarray(ids_1d, dtype=np.uint16)
        payload = b"".join((hdr, ids_u16.tobytes(), cats_1d.tobytes(), elig_u8.tobytes()))
        return _write_all(data_w_fd, memoryview(payload))

    try:
        while not stopped and _poll_ctrl_or_parent():
            T = int(target_T)
            if pack_T != T:
                open_bins.clear()
                pack_T = T

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            ids = _encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1
            n_body = L - 1 if (L > 0 and int(ids[-1]) == eos_id) else L
            full_cats = np.zeros(L, dtype=np.uint8)
            if n_body > 0:
                full_cats[:n_body] = tagger.tag_session_slice(ids[:n_body], 0, n_body)

            T = int(target_T)
            if pack_T != T:
                open_bins.clear()
                pack_T = T

            if L >= T:
                warm = min(max(16, T // 8), max(16, int(round(T * ctx_warmup_frac))))
                if L == T:
                    w_lo, sf = 0, 0
                else:
                    S = max(1, T // 2)
                    sf_shifted = max(2, warm // 8) if prefix_ramp else warm
                    n_win = (L - T + S - 1) // S + 1
                    u = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    if win_mode == "skewed":
                        masses = np.empty(n_win, dtype=np.float64)
                        cands = []
                        for w in range(n_win):
                            if w == 0:
                                lo_w, sf_w, sc_off = 0, 0, 0
                            elif w == n_win - 1:
                                lo_w, sf_w, sc_off = L - T, sf_shifted, warm
                            else:
                                lo_w, sf_w, sc_off = w * S, sf_shifted, warm
                            c_sc = full_cats[lo_w + sc_off : lo_w + T]
                            n6 = float(np.sum(c_sc == 6))
                            n7 = float(np.sum(c_sc == 7))
                            masses[w] = (2.5 * n6 + 0.5 * n7 + 4.0) ** 1.5
                            cands.append((lo_w, sf_w))
                        cdf = np.cumsum(masses)
                        cdf /= max(1e-9, cdf[-1])
                        w_sel = min(n_win - 1, int(np.searchsorted(cdf, u, side="right")))
                        w_lo, sf = cands[w_sel]
                    else:
                        pos_cands = []
                        all_cands = []
                        for w in range(n_win):
                            if w == 0:
                                lo_w, sf_w, sc_off = 0, 0, 0
                            elif w == n_win - 1:
                                lo_w, sf_w, sc_off = L - T, sf_shifted, warm
                            else:
                                lo_w, sf_w, sc_off = w * S, sf_shifted, warm
                            all_cands.append((lo_w, sf_w))
                            c_sc = full_cats[lo_w + sc_off : lo_w + T]
                            if np.any((c_sc == 6) | (c_sc == 7)):
                                pos_cands.append((lo_w, sf_w))
                        use_cands = pos_cands if pos_cands else all_cands
                        w_sel = min(len(use_cands) - 1, int(u * len(use_cands)))
                        w_lo, sf = use_cands[w_sel]
                w_ids = ids[w_lo : w_lo + T].copy()
                if shifted_bos and w_lo > 0 and sf >= 1 and T >= 2:
                    w_ids[0] = bos_id
                do_l_w = bool(win_retag >= 1 and w_lo > 0)
                do_r_w = bool(win_retag >= 2 and (w_lo + T) < L)
                if do_l_w or do_r_w:
                    w_cats = retag_window_copy_fast(
                        w_ids, full_cats[w_lo : w_lo + T], eos_id, tagger.canon_u32,
                        do_left=do_l_w, do_right=do_r_w, eot_id=eot_id_w,
                    )
                else:
                    w_cats = full_cats[w_lo : w_lo + T].copy()
                if w_lo > 0 and prefix_ramp and warm > sf:
                    r_hi = min(T, warm)
                    if r_hi > sf:
                        span_r = r_hi - sf
                        rb = 1 + (np.arange(span_r, dtype=np.int32) * 15) // span_r
                        w_cats[sf:r_hi] = (w_cats[sf:r_hi] & np.uint8(15)) | (rb.astype(np.uint8) << np.uint8(4))
                w_elig = np.ones(T, dtype=np.uint8)
                if sf > 0:
                    w_elig[:sf] = 0
                if not _emit_window(w_ids, w_cats, w_elig):
                    break
            else:
                # Best-fit decreasing residual across `_N_OPEN_BINS` open packing bins (`~96-98%` fill vs `~77%`)
                best_i = -1
                best_rem = T + 1
                for b_i, b_rec in enumerate(open_bins):
                    rem_b = T - (b_rec[3] + L)
                    if 0 <= rem_b < best_rem:
                        best_rem = rem_b
                        best_i = b_i
                if best_i >= 0:
                    b_rec = open_bins[best_i]
                    p_b = b_rec[3]
                    b_rec[0][p_b : p_b + L] = ids
                    b_rec[1][p_b : p_b + L] = full_cats
                    b_rec[2][p_b : p_b + L] = 1
                    p_b += L
                    b_rec[3] = p_b
                    if p_b >= T - 512:
                        open_bins.pop(best_i)
                        _pad_tail_2048(b_rec[0], p_b, T, eos_id)
                        if not _emit_window(b_rec[0], b_rec[1], b_rec[2]):
                            break
                elif len(open_bins) < _N_OPEN_BINS:
                    b_rec = _new_bin(T)
                    b_rec[0][:L] = ids
                    b_rec[1][:L] = full_cats
                    b_rec[2][:L] = 1
                    b_rec[3] = L
                    if L >= T - 512:
                        _pad_tail_2048(b_rec[0], L, T, eos_id)
                        if not _emit_window(b_rec[0], b_rec[1], b_rec[2]):
                            break
                    else:
                        open_bins.append(b_rec)
                else:
                    full_i = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                    b_rec = open_bins[full_i]
                    _pad_tail_2048(b_rec[0], b_rec[3], T, eos_id)
                    if not _emit_window(b_rec[0], b_rec[1], b_rec[2]):
                        break
                    b_rec[0].fill(bos_id)
                    b_rec[1].fill(0)
                    b_rec[2].fill(0)
                    b_rec[0][:L] = ids
                    b_rec[1][:L] = full_cats
                    b_rec[2][:L] = 1
                    b_rec[3] = L
                    if L >= T - 512:
                        open_bins.pop(full_i)
                        _pad_tail_2048(b_rec[0], L, T, eos_id)
                        if not _emit_window(b_rec[0], b_rec[1], b_rec[2]):
                            break
    finally:
        for fd in (data_w_fd, ctrl_r_fd):
            try:
                os.close(fd)
            except OSError:
                pass


class ExtraWindowStream:
    """Per-rank non-blocking out-of-process feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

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
        n_workers: int = 2,
        shifted_bos: bool = False,
        prefix_ramp: bool = True,
        win_retag: int = 2,
        win_mode: str = "unipos",
        ctx_warmup_frac: float = 1.0 / 16.0,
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
        self.prefix_ramp = bool(prefix_ramp)
        self.win_retag = int(win_retag)
        self.win_mode = str(win_mode).strip().lower()
        self.ctx_warmup_frac = float(ctx_warmup_frac)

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
        self._target_T = int(target_T)
        self._max_queue = max(12, int(max_queue))
        self._stop_evt = threading.Event()
        self._cv = threading.Condition()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))
        self._coin_seq = 0

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

        self._procs = []
        self._data_r_fds = []
        self._ctrl_w_fds = []
        self._recv_threads = []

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
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        active_buckets = [b for b in buckets if b]
        if not active_buckets:
            self.enabled = False
            return False

        tmp_dir = tempfile.mkdtemp(prefix=f"nanotb_ex_r{self.rank}_{os.getpid()}_")
        try:
            tok_json_path = os.path.join(tmp_dir, "tok.json")
            self.ctok.save(tok_json_path)
            canon_arr = np.asarray(self.tagger.canon_lut, dtype=np.int64)
            cfg = {
                "tok_json_path": tok_json_path,
                "sh_id": self.tagger.sh_id,
                "eh_id": self.tagger.eh_id,
                "eot_id": self.tagger.eot_id,
                "asst_ids": [int(x) for x in self.tagger.asst_ids],
                "user_ids": [int(x) for x in self.tagger.user_ids],
                "sys_ids": [int(x) for x in self.tagger.sys_ids],
                "canon_lut_b64": base64.b64encode(canon_arr.tobytes()).decode("ascii"),
                "ppid": os.getpid(),
                "rank": self.rank,
                "world": self.world,
                "target_T": self._target_T,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "subset_paths": self._subset_paths,
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "exclude_repos": sorted(self.exclude_repos),
                "sched_by_worker": active_buckets,
                "shifted_bos": self.shifted_bos,
                "prefix_ramp": self.prefix_ramp,
                "win_retag": self.win_retag,
                "win_mode": self.win_mode,
                "ctx_warmup_frac": self.ctx_warmup_frac,
            }
            cfg_path = os.path.join(tmp_dir, "cfg.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, separators=(",", ":"))

            w_env = os.environ.copy()
            w_env["CUDA_VISIBLE_DEVICES"] = ""
            w_env["OMP_NUM_THREADS"] = "1"
            w_env["MKL_NUM_THREADS"] = "1"
            w_env["OPENBLAS_NUM_THREADS"] = "1"

            script_path = os.path.abspath(__file__)
            for wid in range(len(active_buckets)):
                data_r, data_w = os.pipe()
                ctrl_r, ctrl_w = os.pipe()
                p = subprocess.Popen(
                    [
                        sys.executable, "-I", "-u", script_path,
                        "--pipe-worker", cfg_path, str(wid), str(data_w), str(ctrl_r),
                    ],
                    pass_fds=(data_w, ctrl_r),
                    env=w_env,
                    close_fds=True,
                )
                os.close(data_w)
                os.close(ctrl_r)
                self._procs.append(p)
                self._data_r_fds.append(data_r)
                self._ctrl_w_fds.append(ctrl_w)

            # Wait for fast worker handshake (`<100ms`, zero torch/triton import) before unlinking tmp_dir
            for data_r in self._data_r_fds:
                rlist, _, _ = select.select([data_r], [], [], 15.0)
                if not rlist or _read_exact_fast(data_r, 4) != b"RDY!":
                    self.stop()
                    return False
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        for wid, data_r in enumerate(self._data_r_fds):
            t = threading.Thread(
                target=self._receiver_loop,
                args=(wid, data_r),
                name=f"extra_rx_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._recv_threads.append(t)
        return True

    def _receiver_loop(self, wid: int, data_r: int) -> None:
        while not self._stop_evt.is_set():
            with self._cv:
                while not self._stop_evt.is_set() and len(self._win_q) >= (self._max_queue - 2):
                    self._cv.wait(timeout=0.05)
                if self._stop_evt.is_set():
                    return
            hdr_b = _read_exact_fast(data_r, _HDR_STRUCT.size)
            if hdr_b is None or len(hdr_b) < _HDR_STRUCT.size:
                return
            mg, T_w, d_read, d_kept = _HDR_STRUCT.unpack(hdr_b)
            if mg != _FRAME_MAGIC or T_w == 0 or T_w > (1 << 20):
                return
            body_b = _read_exact_fast(data_r, T_w * 4)
            if body_b is None or len(body_b) < T_w * 4:
                return
            ids_1d = np.frombuffer(body_b, dtype=np.uint16, count=T_w, offset=0).astype(np.int64)
            cats_1d = np.frombuffer(body_b, dtype=np.uint8, count=T_w, offset=T_w * 2).copy()
            elig_1d = np.frombuffer(body_b, dtype=np.uint8, count=T_w, offset=T_w * 3).astype(bool)
            with self._cv:
                self.docs_read += int(d_read)
                self.docs_kept += int(d_kept)
                self.wins_produced += 1
                if int(T_w) == self._target_T and not self._stop_evt.is_set():
                    self._win_q.append((ids_1d, cats_1d, elig_1d))

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            with self._cv:
                self._target_T = T
                self._win_q.clear()
                self._cv.notify_all()
            msg = struct.pack("<II", _CTRL_MAGIC, T)
            for ctrl_w in self._ctrl_w_fds:
                try:
                    os.write(ctrl_w, msg)
                except OSError:
                    pass

    def coin_for_slot(self, slot_seq: int) -> bool:
        """Rank-synchronized SplitMix64 Bernoulli draw on `(self.seed, slot_seq)`.
        Because `self.seed` is identical across all DDP ranks (while worker shard streams
        remain rank-disjoint via `self.rank`), all ranks make the same `use_extra` decision
        per batch step, eliminating single-doc 32K vs packed-extra straggler skew across ranks.
        """
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        z = ((int(self.seed) + 1) * 0x9E3779B97F4A7C15 + (int(slot_seq) + 1) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
        u = (z >> 11) * (1.0 / float(1 << 53))
        return u < p

    def should_use_extra(self) -> bool:
        seq = self._coin_seq
        self._coin_seq = seq + 1
        return self.coin_for_slot(seq)

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._cv:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    self._cv.notify_all()
                    return w
            self._cv.notify_all()
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        with self._cv:
            self._win_q.clear()
            self._cv.notify_all()
        for fd in self._ctrl_w_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._ctrl_w_fds = []
        for fd in self._data_r_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._data_r_fds = []
        for t in self._recv_threads:
            t.join(timeout=2.0)
        self._recv_threads = []
        for p in self._procs:
            try:
                p.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    p.kill()
                    p.wait(timeout=1.0)
                except Exception:
                    pass
        self._procs = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )


def _pretag_worker_main(cfg_path: str, d0: int, d1: int) -> None:
    """Zero-Torch/Zero-Triton subprocess shard worker for `pretag_corpus_parallel` (`100%` bit-exact)."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    total_toks = int(cfg["total_toks"])
    if d1 <= d0 or total_toks <= 0:
        return
    ctok = _LiteCopyTikTok(cfg["tok_json_path"])
    tagger = _LiteTagger(ctok, cfg)
    eos_id = int(cfg["eos_id"])
    toks = np.memmap(cfg["merged_u16_path"], dtype=np.uint16, mode="r", shape=(total_toks,))
    offs = np.load(cfg["offs_npy_path"], mmap_mode="r")
    fd_out = os.open(cfg["cats_u8_path"], os.O_WRONLY)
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
            ids_no_eos = toks[slo : shi - int(has_eos)]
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


if __name__ == "__main__" and len(sys.argv) >= 2:
    if sys.argv[1] == "--pipe-worker" and len(sys.argv) >= 6:
        _worker_main(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
        sys.exit(0)
    if sys.argv[1] == "--pretag-worker" and len(sys.argv) >= 5:
        _pretag_worker_main(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        sys.exit(0)
