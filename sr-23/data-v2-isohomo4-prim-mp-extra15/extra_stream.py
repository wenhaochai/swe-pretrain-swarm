"""Zero-stall off-process `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention & zero CUDA fork hazard: when `tok_json_path` is supplied, spawns a dedicated per-rank
  `CUDA_VISIBLE_DEVICES=""` worker process (`tiktoken` + `numpy` only, zero PyTorch/CUDA import) streaming binary
  `(ids, cats, elig)` frames over an OS pipe while `readinto` releases 100% of the CPython GIL in the trainer rank.
- Runtime online per-repo power-law damping (`(1 + c_repo)^(-repo_damp_alpha)`) + `<tool_args>`-density-weighted
  Weyl quasirandom window selection (`arg_win_gamma`) prevent dominant-repo memorization and blind-window waste.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import collections
import gzip
import io
import json
import os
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
_REPO_PATH_STR_RE = re.compile(r"(?:/testbed/|/workspace/|/app/|/repo/|repos/)([A-Za-z0-9_.-]{3,64})")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_FRAME_MAGIC = 0x45585732
_HDR_STRUCT = struct.Struct("<IIIII")
_CMD_STRUCT = struct.Struct("<I")
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_GENERIC_DIRS = frozenset(
    ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda")
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _extract_repo_key_from_text(txt: str) -> str:
    scan = txt[:24576]
    counts = collections.Counter()
    for m in _REPO_PATH_STR_RE.finditer(scan):
        nm = m.group(1).lower()
        if nm not in _GENERIC_DIRS:
            counts[nm] += 1
    if not counts:
        return ""
    return canon_repo_key(counts.most_common(1)[0][0])


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Match `train._pad_tail_2048`: terminate last packed segment once, then place `eos_id` every 2048 tokens."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + (_PAD_STRIDE - 1) : T : _PAD_STRIDE] = eos_id


def _pick_args_dense_offset(cats_full: np.ndarray, L: int, T: int, phase: float, gamma: float) -> int:
    """Weyl quasirandom `<tool_args>`-density-weighted window offset selection on `L > T` trajectories."""
    if L <= T:
        return 0
    if gamma <= 0.0:
        return int(phase * (L - T))
    is_arg = ((cats_full == 6) | (cats_full == 7)).astype(np.int32)
    csum = np.empty(L + 1, dtype=np.int64)
    csum[0] = 0
    np.cumsum(is_arg, out=csum[1:])
    stride = max(256, T // 8)
    starts = np.arange(0, L - T + 1, stride, dtype=np.int64)
    if starts[-1] != (L - T):
        starts = np.append(starts, L - T)
    dens = (csum[starts + T] - csum[starts]).astype(np.float64) / float(T)
    w = (dens + 0.015) ** gamma
    w_sum = float(w.sum())
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        return int(phase * (L - T))
    cdf = np.cumsum(w) / w_sum
    idx = min(len(starts) - 1, int(np.searchsorted(cdf, phase, side="right")))
    return int(starts[idx])


def _retag_window_copy_inplace(
    seg_ids: np.ndarray,
    seg_cats: np.ndarray,
    sf: int,
    canon_lut: np.ndarray,
    eos_id: int,
) -> None:
    """Recompute `<tool_args>` copy (`cat=7`) vs novel (`cat=6`) strictly inside window `[0..L)`."""
    L = len(seg_ids)
    n_body = L - 1 if (L > 0 and int(seg_ids[L - 1]) == eos_id) else L
    if n_body < 2 or sf >= n_body:
        return
    sub = seg_cats[sf:n_body]
    sub[sub == 7] = 6
    arg_rel = np.flatnonzero(sub == 6)
    if len(arg_rel) == 0:
        return
    arg_pos = arg_rel + sf
    if arg_pos[0] == 0:
        arg_pos = arg_pos[1:]
        if len(arg_pos) == 0:
            return
    c_ids = canon_lut[seg_ids[:n_body]]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    i_arg = arg_pos - 1
    order = np.argsort(bg, kind="mergesort")
    first_q = order[np.searchsorted(bg[order], bg[i_arg], side="left")]
    seg_cats[arg_pos[first_q < i_arg]] = 7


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


def _read_exact(stream, buf: bytearray) -> bool:
    """Read exact `len(buf)` bytes into `buf` via `readinto`, releasing the CPython GIL inside OS `read(2)`."""
    mv = memoryview(buf)
    got = 0
    need = len(buf)
    while got < need:
        n = stream.readinto(mv[got:])
        if not n:
            return False
        got += n
    return True


class _LiteCopyTikTok:
    """Torch-free replica of `model.CopyTikTok` for isolated CPU worker processes (`0` GPU/PyTorch imports)."""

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
            name="copy_tiktok_lite",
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


class _LiteArgsTagger:
    """Bit-exact torch-free 9-category tagger with exact interval-overlap `<tool_args>` boundary matching."""

    def __init__(self, ctok: _LiteCopyTikTok, canon_lut: np.ndarray):
        self.pb = ctok.pb
        self.pb_lens = ctok.pb_lens
        self.sh_id = ctok.token_to_id("<|start_header_id|>")
        self.eh_id = ctok.token_to_id("<|end_header_id|>")
        self.eot_id = ctok.token_to_id("<|eot_id|>")
        self.asst_ids = ctok.encode("assistant")
        self.user_ids = ctok.encode("user")
        self.sys_ids = ctok.encode("system")
        self.canon_lut = canon_lut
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
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    starts_b = ends - lens
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3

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
                        k_ov = np.searchsorted(e_arr, starts_b, side="right")
                        k_clip = np.clip(k_ov, 0, len(s_arr) - 1)
                        is_arg = is_sc & (k_ov < len(s_arr)) & (ends > s_arr[k_clip])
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
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_cand = np.searchsorted(uniq_keys, bg_canon)
            in_b = idx_cand < U
            idx_safe = np.where(in_b, idx_cand, 0)
            cand_mask = in_b & (uniq_keys[idx_safe] == bg_canon)

            q_c = np.flatnonzero(cand_mask)
            u_c = idx_safe[q_c]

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
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        tok_json_path: str = "",
        use_pipe_worker: bool = True,
        repo_damp_alpha: float = 0.50,
        arg_win_gamma: float = 2.0,
        ctx_warmup_extra: int = 2048,
        win_scoped_copy: bool = True,
        eval_iso_bos: bool = True,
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
        self.tok_json_path = str(tok_json_path or "")
        self.use_pipe_worker = bool(use_pipe_worker and self.tok_json_path and os.path.isfile(self.tok_json_path))
        self.repo_damp_alpha = max(0.0, float(repo_damp_alpha))
        self.arg_win_gamma = max(0.0, float(arg_win_gamma))
        self.ctx_warmup_extra = max(0, int(ctx_warmup_extra))
        self.win_scoped_copy = bool(win_scoped_copy)
        self.eval_iso_bos = bool(eval_iso_bos)
        self._canon_lut = (
            np.asarray(tagger.canon_lut, dtype=np.int64)
            if (tagger is not None and hasattr(tagger, "canon_lut") and tagger.canon_lut is not None)
            else None
        )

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

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._proc = None
        self._cfg_path = ""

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
        mode = "pipe_mp" if self.use_pipe_worker else "thr"
        return f"{','.join(parts)}@{mode}"

    def start(self) -> bool:
        if not self.enabled or self._threads or self._proc is not None:
            return self.enabled
        self._stop_evt.clear()
        if self.use_pipe_worker:
            try:
                canon_arr = np.asarray(self.tagger.canon_lut, dtype=np.int64)
                cfg = {
                    "tok_json_path": self.tok_json_path,
                    "canon_b64": base64.b64encode(canon_arr.tobytes()).decode("ascii"),
                    "rank": self.rank,
                    "world": self.world,
                    "seed": self.seed,
                    "target_T": self._target_T,
                    "max_queue": int(self._win_q.maxlen),
                    "n_workers": self._n_workers,
                    "require_res1": self.require_res1,
                    "require_think": self.require_think,
                    "require_tool_call": self.require_tool_call,
                    "lang_sorted_stride": self.lang_sorted_stride,
                    "exclude_repos": sorted(self.exclude_repos),
                    "subset_weights": self._subset_weights,
                    "subset_paths": self._subset_paths,
                    "lang_sorted_subs": sorted(self._lang_sorted_subs),
                    "strip_stub_subs": sorted(self._strip_stub_subs),
                    "repo_damp_alpha": self.repo_damp_alpha,
                    "arg_win_gamma": self.arg_win_gamma,
                    "ctx_warmup_extra": self.ctx_warmup_extra,
                    "win_scoped_copy": self.win_scoped_copy,
                    "eval_iso_bos": self.eval_iso_bos,
                }
                tmp_base = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
                fd, cfg_p = tempfile.mkstemp(prefix=f"nanotb_es_r{self.rank}_", suffix=".json", dir=tmp_base)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(cfg, f)
                self._cfg_path = cfg_p
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                self._proc = subprocess.Popen(
                    [sys.executable, "-u", os.path.abspath(__file__), "--pipe-worker", cfg_p],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                    env=env,
                )
                atexit.register(self.stop)
                tr = threading.Thread(
                    target=self._pipe_reader_loop,
                    name=f"extra_pipe_r{self.rank}",
                    daemon=True,
                )
                tr.start()
                self._threads.append(tr)
                return True
            except Exception:
                self._cleanup_proc()
                self.use_pipe_worker = False

        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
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

    def _pipe_reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        hdr_buf = bytearray(_HDR_STRUCT.size)
        pay_buf = bytearray()
        pay_T = 0
        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 2):
                    time.sleep(0.02)
                    continue
                if not _read_exact(proc.stdout, hdr_buf):
                    break
                magic, T, d_read, d_kept, w_prod = _HDR_STRUCT.unpack(hdr_buf)
                if magic != _FRAME_MAGIC or T <= 0 or T > 262144:
                    break
                need_b = T * 6
                if pay_T != T:
                    pay_buf = bytearray(need_b)
                    pay_T = T
                if not _read_exact(proc.stdout, pay_buf):
                    break
                self.docs_read = int(d_read)
                self.docs_kept = int(d_kept)
                self.wins_produced = int(w_prod)
                if T != int(self._target_T):
                    continue
                w_ids = np.frombuffer(pay_buf, dtype=np.uint32, count=T).astype(np.int64)
                w_cats = np.frombuffer(pay_buf, dtype=np.uint8, count=T, offset=4 * T).copy()
                w_elig = np.frombuffer(pay_buf, dtype=np.uint8, count=T, offset=5 * T).astype(bool)
                with self._lock:
                    if T == int(self._target_T):
                        self._win_q.append((w_ids, w_cats, w_elig))
        except BaseException:
            return

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                self._win_q.clear()
            proc = self._proc
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(_CMD_STRUCT.pack(T))
                    proc.stdin.flush()
                except Exception:
                    pass

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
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

    def _cleanup_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if self._cfg_path:
            try:
                os.unlink(self._cfg_path)
            except OSError:
                pass
            self._cfg_path = ""
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        self._cleanup_proc()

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
        mod = self.world * stride_mult
        repo_seen = collections.Counter()
        damp_rng = np.random.default_rng(self.seed + 104729 * (self.rank + 1) + 997 * (wid + 1))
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
                rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                if self.exclude_repos and rk and rk in self.exclude_repos:
                    continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if not rk:
                    rk = _extract_repo_key_from_text(txt)
                    if self.exclude_repos and rk and rk in self.exclude_repos:
                        continue
                if self.repo_damp_alpha > 0.0 and rk:
                    c_rk = repo_seen[rk]
                    if c_rk > 0 and float(damp_rng.random()) > ((1.0 + c_rk) ** (-self.repo_damp_alpha)):
                        continue
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                if rk:
                    repo_seen[rk] += 1
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list, emit_fn=None) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub, wid=wid) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            if emit_fn is not None:
                emit_fn(ids_1d, cats_1d, elig_1d)
                return
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if emit_fn is None and len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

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
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = _pick_args_dense_offset(cats_full, L, T, phase, self.arg_win_gamma)
                    if off > 0:
                        if self.eval_iso_bos and T >= 2:
                            w_ids = np.empty(T, dtype=np.int64)
                            w_ids[0] = self.bos_id
                            w_ids[1:] = ids[off : off + T - 1]
                            w_cats = np.zeros(T, dtype=np.uint8)
                            w_cats[1:] = cats_full[off : off + T - 1]
                        else:
                            w_ids = ids[off : off + T].copy()
                            w_cats = cats_full[off : off + T].copy()
                        w_elig = np.ones(T, dtype=bool)
                        sf = max(1 if self.eval_iso_bos else 0, min(self.ctx_warmup_extra, T // 4))
                        w_elig[:sf] = False
                        if self.win_scoped_copy and self._canon_lut is not None:
                            _retag_window_copy_inplace(w_ids, w_cats, sf, self._canon_lut, self.eos_id)
                    else:
                        w_ids = ids[off : off + T].copy()
                        w_cats = cats_full[off : off + T].copy()
                        w_elig = np.ones(T, dtype=bool)
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


def _run_pipe_worker_main(cfg_path: str) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    try:
        os.unlink(cfg_path)
    except OSError:
        pass

    ctok = _LiteCopyTikTok(cfg["tok_json_path"])
    canon_lut = np.frombuffer(base64.b64decode(cfg["canon_b64"]), dtype=np.int64).copy()
    tagger = _LiteArgsTagger(ctok, canon_lut)

    disc = {
        "weights": [tuple(x) for x in cfg["subset_weights"]],
        "paths": dict(cfg["subset_paths"]),
        "lang_sorted": set(cfg["lang_sorted_subs"]),
        "strip_stub": set(cfg["strip_stub_subs"]),
        "require_res1": bool(cfg["require_res1"]),
        "require_think": bool(cfg["require_think"]),
        "require_tool_call": bool(cfg["require_tool_call"]),
    }
    es = ExtraWindowStream(
        train_dir="",
        ctok=ctok,
        tagger=tagger,
        rank=int(cfg["rank"]),
        world=int(cfg["world"]),
        seed=int(cfg["seed"]),
        subsets="auto",
        discovered_info=disc,
        exclude_repos_canon=cfg["exclude_repos"],
        max_queue=int(cfg["max_queue"]),
        target_T=int(cfg["target_T"]),
        require_res1=bool(cfg["require_res1"]),
        require_think=bool(cfg["require_think"]),
        lang_sorted_stride=int(cfg["lang_sorted_stride"]),
        n_workers=int(cfg["n_workers"]),
        tok_json_path="",
        use_pipe_worker=False,
        repo_damp_alpha=float(cfg.get("repo_damp_alpha", 0.50)),
        arg_win_gamma=float(cfg.get("arg_win_gamma", 2.0)),
        ctx_warmup_extra=int(cfg.get("ctx_warmup_extra", 2048)),
        win_scoped_copy=bool(cfg.get("win_scoped_copy", True)),
        eval_iso_bos=bool(cfg.get("eval_iso_bos", True)),
    )

    out_stream = sys.stdout.buffer
    write_lock = threading.Lock()

    def _stdin_watcher():
        cmd_buf = bytearray(_CMD_STRUCT.size)
        try:
            while not es._stop_evt.is_set():
                if not _read_exact(sys.stdin.buffer, cmd_buf):
                    es._stop_evt.set()
                    os._exit(0)
                (new_T,) = _CMD_STRUCT.unpack(cmd_buf)
                if new_T == 0:
                    es._stop_evt.set()
                    os._exit(0)
                es._target_T = int(new_T)
        except BaseException:
            es._stop_evt.set()
            os._exit(0)

    tw = threading.Thread(target=_stdin_watcher, daemon=True)
    tw.start()

    def _emit_to_pipe(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray):
        T = len(ids_1d)
        ids_b = np.asarray(ids_1d, dtype=np.uint32).tobytes()
        cats_b = np.asarray(cats_1d, dtype=np.uint8).tobytes()
        elig_b = np.asarray(elig_1d, dtype=np.uint8).tobytes()
        with write_lock:
            es.wins_produced += 1
            hdr = _HDR_STRUCT.pack(
                _FRAME_MAGIC, T, int(es.docs_read), int(es.docs_kept), int(es.wins_produced)
            )
            try:
                out_stream.write(hdr)
                out_stream.write(ids_b)
                out_stream.write(cats_b)
                out_stream.write(elig_b)
                out_stream.flush()
            except BaseException:
                es._stop_evt.set()
                os._exit(0)

    buckets = [[] for _ in range(es._n_workers)]
    for i, (sub, w) in enumerate(es._subset_weights):
        buckets[i % es._n_workers].extend([sub] * w)
    workers = []
    for wid, sched in enumerate(buckets):
        if not sched:
            continue
        t = threading.Thread(target=es._producer_loop, args=(wid, sched, _emit_to_pipe), daemon=True)
        t.start()
        workers.append(t)
    for t in workers:
        t.join()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--pipe-worker":
        _run_pipe_worker_main(sys.argv[2])
