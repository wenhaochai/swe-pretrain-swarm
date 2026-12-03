"""Zero-stall out-of-process `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention on the training critical path: spawns zero-CUDA `python -I` OS worker subprocesses per rank
  that perform all gzip decompression, JSON parsing, BPE encoding, and 9-category tagging out-of-process and stream
  compact binary `(uint16 ids, uint8 cats, packbits elig)` frames over an OS pipe to a lightweight C-blocking reader.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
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
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_FRAME_HDR = struct.Struct("<IIII")
_FRAME_MAGIC = 0x45535732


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


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    pos = 0
    while pos < n:
        chunk = stream.read(n - pos)
        if not chunk:
            return b""
        k = len(chunk)
        mv[pos : pos + k] = chunk
        pos += k
    return bytes(buf)


class _LiteTokenizer:
    """Zero-torch exact replica of CopyTikTok encoding for out-of-process worker subprocesses."""

    def __init__(self, d: dict):
        import tiktoken

        self.pat_str = d["pat_str"]
        self.mergeable_ranks = d["mergeable_ranks"]
        self.special_tokens = d["special_tokens"]
        self.system_bodies = d["system_bodies"]
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.vocab_size = int(d["vocab_size"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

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
    """Zero-torch bit-exact replica of ToolArgsTokenTagger.tag_session_slice."""

    def __init__(self, ltok: _LiteTokenizer, td: dict):
        self.pb = ltok.pb
        self.pb_lens = ltok.pb_lens
        self.sh_id = td["sh_id"]
        self.eh_id = td["eh_id"]
        self.eot_id = td["eot_id"]
        self.asst_ids = td["asst_ids"]
        self.user_ids = td["user_ids"]
        self.sys_ids = td["sys_ids"]
        self.canon_lut = td["canon_lut"]
        self.enabled = bool(td["enabled"])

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
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, copy_win_lo: int = 0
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
        skip_outside = copy_win_lo > 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids or (skip_outside and p >= c_hi):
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
                if c_start > q or (skip_outside and q < c_lo):
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[t] for t in body_ids.tolist())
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

                    body_cat = loc_cat[: len(body_ids)]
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
                if q >= c_start and not (skip_outside and q < c_lo):
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start and not (skip_outside and q < c_lo):
                    full_cat[c_start : q + 1] = 1

        lo_w = max(0, min(n_ids, int(copy_win_lo)))
        hi_w = max(lo_w, min(n_ids, c_hi if skip_outside else n_ids))
        if hi_w - lo_w >= 2:
            arg_rel = np.flatnonzero(full_cat[lo_w:hi_w] == 6)
            arg_rel = arg_rel[arg_rel >= 1]
            if len(arg_rel) > 0:
                ids64 = np.asarray(ids_no_eos[lo_w:hi_w], dtype=np.int64)
                canon_ids = self.canon_lut[ids64]
                bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
                i_arg = arg_rel - 1

                arg_keys = bg_canon[i_arg]
                uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
                U = len(uniq_keys)

                last_i_arg = np.full(U, -1, dtype=np.int64)
                np.maximum.at(last_i_arg, inv_arg, i_arg)

                idx_c = np.searchsorted(uniq_keys, bg_canon)
                hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
                q_c = np.flatnonzero(hit_c)
                u_c = idx_c[q_c]

                first_q = np.full(U, (hi_w - lo_w) + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)

                is_copy = first_q[inv_arg] < i_arg
                full_cat[lo_w + arg_rel[is_copy]] = 7

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(hi_w - lo_w, dtype=bool)
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                cat_slice = full_cat[lo_w:hi_w]
                cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


class ExtraWindowStream:
    """Per-rank non-blocking out-of-process feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        pack_bins: int = 6,
        use_subprocess: bool = True,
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
        self.pack_bins = max(1, int(pack_bins))
        self._use_subprocess = bool(use_subprocess)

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
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._tmp_files = []
        self._ctrl_mm = None
        self._ctrl_fd = -1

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

    def _serialize_worker_state(self, buckets: list, ctrl_path: str) -> str:
        payload = {
            "tok": {
                "pat_str": self.ctok.pat_str,
                "mergeable_ranks": dict(self.ctok.mergeable_ranks),
                "special_tokens": dict(self.ctok.special_tokens),
                "system_bodies": dict(getattr(self.ctok, "system_bodies", None) or {}),
                "bos_id": int(self.bos_id),
                "eos_id": int(self.eos_id),
                "vocab_size": int(self.ctok.vocab_size),
            },
            "tagger": {
                "sh_id": self.tagger.sh_id,
                "eh_id": self.tagger.eh_id,
                "eot_id": self.tagger.eot_id,
                "asst_ids": list(self.tagger.asst_ids),
                "user_ids": list(self.tagger.user_ids),
                "sys_ids": list(self.tagger.sys_ids),
                "canon_lut": np.asarray(self.tagger.canon_lut, dtype=np.int64),
                "enabled": bool(self.tagger.enabled),
            },
            "rank": self.rank,
            "world": self.world,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": set(self.exclude_repos),
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": set(self._lang_sorted_subs),
            "strip_stub_subs": set(self._strip_stub_subs),
            "pack_bins": self.pack_bins,
            "buckets": buckets,
            "ctrl_path": ctrl_path,
            "parent_pid": os.getpid(),
        }
        fd, pkl_path = tempfile.mkstemp(prefix=f"nanotb_es_r{self.rank}_", suffix=".pkl")
        with os.fdopen(fd, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._tmp_files.append(pkl_path)
        return pkl_path

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._use_subprocess and int(self.ctok.vocab_size) <= 65535:
            try:
                cfd, ctrl_path = tempfile.mkstemp(prefix=f"nanotb_es_ctrl_r{self.rank}_", suffix=".bin")
                os.write(cfd, struct.pack("<IIII", int(self._target_T), 0, 0, 0))
                self._ctrl_fd = cfd
                self._ctrl_mm = mmap.mmap(cfd, 16, access=mmap.ACCESS_WRITE)
                self._tmp_files.append(ctrl_path)
                pkl_path = self._serialize_worker_state(buckets, ctrl_path)

                script_path = os.path.abspath(__file__)
                w_env = dict(os.environ)
                w_env["CUDA_VISIBLE_DEVICES"] = ""
                w_env["OMP_NUM_THREADS"] = "1"
                w_env["RAYON_NUM_THREADS"] = "1"
                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    proc = subprocess.Popen(
                        [sys.executable, "-I", "-u", script_path, "--es-worker", pkl_path, str(wid)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                        close_fds=True,
                        env=w_env,
                    )
                    self._procs.append(proc)
                    t = threading.Thread(
                        target=self._pipe_reader_loop,
                        args=(wid, proc),
                        name=f"extra_ipc_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    t.start()
                    self._threads.append(t)
                atexit.register(self.stop)
                return True
            except Exception:
                self.stop()
                self._stop_evt.clear()

        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def _pipe_reader_loop(self, wid: int, proc: subprocess.Popen) -> None:
        pipe = proc.stdout
        if pipe is None:
            return
        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                hdr = _read_exact(pipe, _FRAME_HDR.size)
                if not hdr:
                    break
                magic, T_win, d_read, d_kept = _FRAME_HDR.unpack(hdr)
                if magic != _FRAME_MAGIC or T_win <= 0 or T_win > 262144:
                    break
                n_elig_b = (T_win + 7) // 8
                body = _read_exact(pipe, T_win * 2 + T_win + n_elig_b)
                if not body:
                    break
                mv = memoryview(body)
                p1 = T_win * 2
                p2 = p1 + T_win
                w_ids = np.frombuffer(mv[:p1], dtype=np.uint16).astype(np.int64)
                w_cats = np.frombuffer(mv[p1:p2], dtype=np.uint8).copy()
                w_elig = np.unpackbits(np.frombuffer(mv[p2:], dtype=np.uint8))[:T_win].astype(bool)
                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                    if T_win == self._target_T:
                        self._win_q.append((w_ids, w_cats, w_elig))
                        self.wins_produced += 1
        except BaseException:
            return
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._ctrl_mm is not None:
                try:
                    struct.pack_into("<I", self._ctrl_mm, 0, T)
                except Exception:
                    pass
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self, slot_seq=None, p_override=None) -> bool:
        p = self._p_extra if p_override is None else float(p_override)
        if not self.enabled or self._stop_evt.is_set() or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if slot_seq is not None:
            x = ((self.seed ^ 0x9E3779B97F4A7C15) + int(slot_seq) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
            return (float(x >> 11) * (1.0 / 9007199254740992.0)) < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        if self._ctrl_mm is not None:
            try:
                struct.pack_into("<I", self._ctrl_mm, 4, 1)
            except Exception:
                pass
        for proc in self._procs:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.terminate()
            except Exception:
                pass
        for proc in self._procs:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._procs = []
        for t in self._threads:
            t.join(timeout=1.5)
        self._threads = []
        if self._ctrl_mm is not None:
            try:
                self._ctrl_mm.close()
            except Exception:
                pass
            self._ctrl_mm = None
        if self._ctrl_fd >= 0:
            try:
                os.close(self._ctrl_fd)
            except Exception:
                pass
            self._ctrl_fd = -1
        while self._tmp_files:
            fp = self._tmp_files.pop()
            try:
                os.unlink(fp)
            except OSError:
                pass

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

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

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int, copy_win_lo: int = 0) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi, copy_win_lo=copy_win_lo)
        return out

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        mod = self.world * stride_mult
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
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

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        k_bins = self.pack_bins
        open_bins = []
        pack_T = 0
        doc_seq = wid * 1000003

        def _new_bin(T: int):
            return [
                np.full(T, self.bos_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=bool),
                0,
            ]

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
                if pack_T != T:
                    open_bins.clear()
                    pack_T = T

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
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - max(1, T - 1)))
                    if off == 0 or T < 2:
                        w_ids = ids[:T].copy()
                        w_cats = self._tag_doc_slice(ids, 0, T, copy_win_lo=0)
                        w_elig = np.ones(T, dtype=bool)
                    else:
                        w_ids = np.empty(T, dtype=np.int64)
                        w_ids[0] = self.bos_id
                        w_ids[1:] = ids[off : off + T - 1]
                        w_cats = np.zeros(T, dtype=np.uint8)
                        w_cats[1:] = self._tag_doc_slice(ids, off, off + T - 1, copy_win_lo=off)
                        sf = min(2048, max(1, T // 16))
                        w_elig = np.ones(T, dtype=bool)
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_bi = -1
                    best_rem = T + 1
                    for bi, b_st in enumerate(open_bins):
                        rem = T - (b_st[3] + L)
                        if 0 <= rem < best_rem:
                            best_rem = rem
                            best_bi = bi
                    if best_bi < 0:
                        if len(open_bins) < k_bins:
                            open_bins.append(_new_bin(T))
                            best_bi = len(open_bins) - 1
                        else:
                            best_bi = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                            b_fl = open_bins[best_bi]
                            if b_fl[3] > 0:
                                _pad_tail_2048(b_fl[0], b_fl[3], T, self.eos_id)
                                _emit_window(b_fl[0], b_fl[1], b_fl[2])
                            open_bins[best_bi] = _new_bin(T)
                    b_cur = open_bins[best_bi]
                    p0 = b_cur[3]
                    b_cur[0][p0 : p0 + L] = ids
                    b_cur[1][p0 : p0 + L] = cats
                    b_cur[2][p0 : p0 + L] = True
                    p1 = p0 + L
                    b_cur[3] = p1
                    if p1 >= T - 256:
                        _pad_tail_2048(b_cur[0], p1, T, self.eos_id)
                        _emit_window(b_cur[0], b_cur[1], b_cur[2])
                        open_bins.pop(best_bi)
        except BaseException:
            return


def _run_es_worker_main(pkl_path: str, wid: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    with open(pkl_path, "rb") as f:
        st = pickle.load(f)

    sched = st["buckets"][wid]
    if not sched:
        return

    cfd = os.open(st["ctrl_path"], os.O_RDONLY)
    ctrl_mm = mmap.mmap(cfd, 16, access=mmap.ACCESS_READ)

    ltok = _LiteTokenizer(st["tok"])
    ltag = _LiteTagger(ltok, st["tagger"])
    bos_id = ltok.bos_id
    eos_id = ltok.eos_id
    rank = int(st["rank"])
    world = int(st["world"])
    require_res1 = bool(st["require_res1"])
    require_think = bool(st["require_think"])
    require_tool_call = bool(st["require_tool_call"])
    lang_sorted_stride = int(st["lang_sorted_stride"])
    exclude_repos = st["exclude_repos"]
    subset_paths = st["subset_paths"]
    lang_sorted_subs = st["lang_sorted_subs"]
    strip_stub_subs = st["strip_stub_subs"]

    parent_pid = int(st.get("parent_pid", 0))
    d_read_acc = 0
    d_kept_acc = 0

    def _stopped() -> bool:
        if struct.unpack_from("<I", ctrl_mm, 4)[0] != 0:
            return True
        if parent_pid > 0 and os.getppid() != parent_pid:
            return True
        return False

    def _cur_T() -> int:
        return int(struct.unpack_from("<I", ctrl_mm, 0)[0])

    def _encode_one(text: str) -> np.ndarray:
        ids = ltok.encode_to_numpy(text).astype(np.int64, copy=False)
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

    def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int, copy_win_lo: int = 0) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = ltag.tag_session_slice(ids[:n_body], lo, c_hi, copy_win_lo=copy_win_lo)
        return out

    def _iter_subset_docs(sub: str):
        nonlocal d_read_acc, d_kept_acc
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not _stopped():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx & 63) == 0 and _stopped():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                d_read_acc += 1
                if not _fast_accept_raw_line(raw, require_res1, require_think, require_tool_call):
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
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                d_kept_acc += 1
                yield txt
            pass_idx += 1

    out_fp = sys.stdout.buffer
    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    k_bins = max(1, int(st.get("pack_bins", 6)))
    open_bins = []
    pack_T = 0
    doc_seq = wid * 1000003

    def _new_bin(T: int):
        return [
            np.full(T, bos_id, dtype=np.int64),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=bool),
            0,
        ]

    def _emit_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray):
        nonlocal d_read_acc, d_kept_acc
        T_w = len(ids_1d)
        hdr = _FRAME_HDR.pack(_FRAME_MAGIC, T_w, d_read_acc, d_kept_acc)
        d_read_acc = 0
        d_kept_acc = 0
        out_fp.write(hdr)
        out_fp.write(ids_1d.astype(np.uint16, copy=False).tobytes())
        out_fp.write(cats_1d.tobytes())
        out_fp.write(np.packbits(elig_1d).tobytes())
        out_fp.flush()

    try:
        while not _stopped():
            T = _cur_T()
            if T <= 0:
                time.sleep(0.01)
                continue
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

            if L >= T:
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    off = int(phase * (L - max(1, T - 1)))
                if off == 0 or T < 2:
                    w_ids = ids[:T].copy()
                    w_cats = _tag_doc_slice(ids, 0, T, copy_win_lo=0)
                    w_elig = np.ones(T, dtype=bool)
                else:
                    w_ids = np.empty(T, dtype=np.int64)
                    w_ids[0] = bos_id
                    w_ids[1:] = ids[off : off + T - 1]
                    w_cats = np.zeros(T, dtype=np.uint8)
                    w_cats[1:] = _tag_doc_slice(ids, off, off + T - 1, copy_win_lo=off)
                    sf = min(2048, max(1, T // 16))
                    w_elig = np.ones(T, dtype=bool)
                    w_elig[:sf] = False
                _emit_window(w_ids, w_cats, w_elig)
            else:
                cats = _tag_doc_slice(ids, 0, L)
                best_bi = -1
                best_rem = T + 1
                for bi, b_st in enumerate(open_bins):
                    rem = T - (b_st[3] + L)
                    if 0 <= rem < best_rem:
                        best_rem = rem
                        best_bi = bi
                if best_bi < 0:
                    if len(open_bins) < k_bins:
                        open_bins.append(_new_bin(T))
                        best_bi = len(open_bins) - 1
                    else:
                        best_bi = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                        b_fl = open_bins[best_bi]
                        if b_fl[3] > 0:
                            _pad_tail_2048(b_fl[0], b_fl[3], T, eos_id)
                            _emit_window(b_fl[0], b_fl[1], b_fl[2])
                        open_bins[best_bi] = _new_bin(T)
                b_cur = open_bins[best_bi]
                p0 = b_cur[3]
                b_cur[0][p0 : p0 + L] = ids
                b_cur[1][p0 : p0 + L] = cats
                b_cur[2][p0 : p0 + L] = True
                p1 = p0 + L
                b_cur[3] = p1
                if p1 >= T - 256:
                    _pad_tail_2048(b_cur[0], p1, T, eos_id)
                    _emit_window(b_cur[0], b_cur[1], b_cur[2])
                    open_bins.pop(best_bi)
    except (BrokenPipeError, OSError):
        pass
    finally:
        try:
            ctrl_mm.close()
        except Exception:
            pass
        try:
            os.close(cfd)
        except Exception:
            pass


if __name__ == "__main__" and len(sys.argv) >= 4 and sys.argv[1] == "--es-worker":
    _run_es_worker_main(sys.argv[2], int(sys.argv[3]))
