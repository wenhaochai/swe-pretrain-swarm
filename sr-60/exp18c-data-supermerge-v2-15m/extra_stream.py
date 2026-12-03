"""GIL-Free `/tmp`-`mmap` Subprocess `<train_dir>/extra/` streaming, curation & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  `auto_discover_subsets(train_dir)` discovers schema-isomorphic subsets purely from runtime statistics.
- Zero Python GIL contention in the GPU training process (directly resolves DATA_TRACK.md v2 `433 -> 618 ms/step`):
  gzip/pyarrow decompression + JSON parsing + CopyTikTok BPE encoding + 9-category transducer tagging run inside
  dedicated OS worker subprocesses (`CUDA_VISIBLE_DEVICES=""`, zero torch/triton imports) writing directly into
  SPSC `/tmp` file-backed `mmap` ring buffers (`0 B` in `/dev/shm` to protect NCCL; immediate `os.unlink` on attach +
  parent-PID watchdog + `atexit` teardown).
- Online curation inside workers:
  1) `_pad_tail_2048` fixed (single `eos_id` at `pos` + stride-2048 over `bos_id` fill; zero 1-token FA3 varlen spikes).
  2) `K=6` Best-Fit Open-Bin packing for `< T` sessions (minimizes padding waste).
  3) `D2A` online per-repo count damping `(1 + c_repo)^-0.5` prevents mega-repo bursts.
  4) Exact `span_exact` overlap `<tool_args>` tagging + `demote_empty_args` + vectorized `pb_obj` byte-join.
  5) `<tool_args>`-dense QMC window selection + window-scoped `[w_lo, w_hi)` copy tagging + `CopySafe-Ramp` `uint8` `elig_w`.
- Rank-synchronized `should_use_extra()` keeps all 8 DDP ranks work-matched and pairs with non-skipping `StageLoader`.
"""
import atexit
import gzip
import io
import json
import math
import mmap
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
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

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

# Shared-memory SPSC ring geometry (per worker subprocess, backed by `/tmp` file -> 0 B in `/dev/shm`)
_SHM_RING_CAP = 20
_SHM_MAX_T = 32768
_SHM_HDR_BYTES = 256  # int64[8] @ 0..64 + int32[_SHM_RING_CAP] slot_T @ 64..144
_SHM_IDS_OFF = _SHM_HDR_BYTES
_SHM_IDS_BYTES = _SHM_RING_CAP * _SHM_MAX_T * 4  # int32[cap, max_T]
_SHM_CATS_OFF = _SHM_IDS_OFF + _SHM_IDS_BYTES
_SHM_CATS_BYTES = _SHM_RING_CAP * _SHM_MAX_T     # uint8[cap, max_T]
_SHM_ELIG_OFF = _SHM_CATS_OFF + _SHM_CATS_BYTES
_SHM_ELIG_BYTES = _SHM_RING_CAP * _SHM_MAX_T     # uint8[cap, max_T]
_SHM_TOTAL_BYTES = _SHM_ELIG_OFF + _SHM_ELIG_BYTES


def _bind_ring_views(mm: mmap.mmap):
    hdr = np.ndarray((8,), dtype=np.int64, buffer=mm, offset=0)
    slot_t = np.ndarray((_SHM_RING_CAP,), dtype=np.int32, buffer=mm, offset=64)
    slot_ids = np.ndarray((_SHM_RING_CAP, _SHM_MAX_T), dtype=np.int32, buffer=mm, offset=_SHM_IDS_OFF)
    slot_cats = np.ndarray((_SHM_RING_CAP, _SHM_MAX_T), dtype=np.uint8, buffer=mm, offset=_SHM_CATS_OFF)
    slot_elig = np.ndarray((_SHM_RING_CAP, _SHM_MAX_T), dtype=np.uint8, buffer=mm, offset=_SHM_ELIG_OFF)
    return hdr, slot_t, slot_ids, slot_cats, slot_elig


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


def _build_copysafe_elig_u8(
    T: int,
    cats: np.ndarray,
    off: int,
    ctx_warmup: int,
    ctx_warmup_ramp_end: int,
    ctx_warmup_ramp_min: float,
    copysafe_ramp: bool = True,
) -> np.ndarray:
    elig = np.full(T, 255, dtype=np.uint8)
    if off <= 0:
        return elig
    sf = min(max(0, int(ctx_warmup)), T // 4, off)
    re_c = min(T, max(sf, min(int(ctx_warmup_ramp_end), T // 2, off)))
    if sf > 0:
        elig[:sf] = 0
    rmin = max(0.0, min(1.0, float(ctx_warmup_ramp_min)))
    if re_c > sf:
        if rmin < 0.999:
            r_len = re_c - sf
            lo_u8 = max(1.0, rmin * 255.0)
            ramp_u8 = np.rint(np.linspace(lo_u8, 255.0, r_len, endpoint=False)).astype(np.uint8)
            elig[sf:re_c] = np.maximum(ramp_u8, np.uint8(1))
        if copysafe_ramp and cats is not None:
            elig_sl = elig[sf:re_c]
            elig_sl[cats[sf:re_c] == 7] = 0
    return elig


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


class _LiteCopyTikTok:
    """Torch-free exact mirror of `model.CopyTikTok` for standalone worker subprocesses."""

    def __init__(self, spec: dict):
        import tiktoken

        self.bos_id = int(spec["bos_id"])
        self.eos_id = int(spec["eos_id"])
        self.system_bodies = dict(spec["system_bodies"])
        self._header_ids = list(spec["header_ids"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
            pat_str=spec["pat_str"],
            mergeable_ranks=spec["mergeable_ranks"],
            special_tokens=spec["special_tokens"],
        )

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
    """Torch-free exact mirror of `train.ToolArgsTokenTagger` (with `pb_obj`, `span_exact`, `demote_empty_args`,
    and window-scoped `[w_lo, w_hi)` 2-gram copy tagging)."""

    def __init__(self, spec: dict):
        self.enabled = bool(spec["enabled"])
        self.pb = spec["pb"]
        self.pb_obj = np.asarray(self.pb, dtype=object)
        self.pb_lens = spec["pb_lens"]
        self.demote_empty_args = bool(spec.get("demote_empty_args", True))
        self.sh_id = spec["sh_id"]
        self.eh_id = spec["eh_id"]
        self.eot_id = spec["eot_id"]
        self.asst_ids = spec["asst_ids"]
        self.user_ids = spec["user_ids"]
        self.sys_ids = spec["sys_ids"]
        self.canon_lut = spec["canon_lut"]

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

    def tag_roles_base(self, ids_no_eos: np.ndarray) -> np.ndarray:
        """Tags categories 0..6 across full session (before window-scoped copy/source 6->7 & 8 pass)."""
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(n_ids, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(n_ids, 6, dtype=np.uint8)

        full_cat = np.zeros(n_ids, dtype=np.uint8)
        pb_obj = self.pb_obj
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
                    b_raw = b"".join(pb_obj[body_ids].tolist())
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
                    if self.demote_empty_args:
                        arg_spans = [
                            (m.start(1), m.end(1))
                            for m in _ARGS_B.finditer(b_raw, pos)
                            if b_raw[m.start(1) : m.end(1)].strip() != b"{}"
                        ]
                    else:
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
                        starts_b = ends - lens
                        k = np.searchsorted(e_arr, starts_b, side="right")
                        is_arg = is_sc & (k < len(s_arr)) & (ends > s_arr[np.minimum(k, len(s_arr) - 1)])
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

        return full_cat

    def finalize_window_copy(self, ids_no_eos: np.ndarray, base_cat: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        """Applies window-scoped `[w_lo, w_hi)` 2-gram `canon_lut` copy/hindsight tagging (6->7 and 8)."""
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        out = np.zeros(out_len, dtype=np.uint8)
        w_lo = max(0, min(int(c_lo), n_ids))
        w_hi = max(w_lo, min(int(c_hi), n_ids))
        w_n = w_hi - w_lo
        if w_n == 0:
            return out
        cat_slice = base_cat[w_lo:w_hi].copy()
        arg_rel = np.flatnonzero(cat_slice == 6)
        arg_rel = arg_rel[arg_rel >= 1]
        if len(arg_rel) > 0 and w_n >= 2:
            ids64 = np.asarray(ids_no_eos[w_lo:w_hi], dtype=np.int64)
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

            first_q = np.full(U, w_n + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            cat_slice[arg_rel[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(w_n, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8
        out[:w_n] = cat_slice
        return out

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        base_cat = self.tag_roles_base(ids_no_eos)
        return self.finalize_window_copy(ids_no_eos, base_cat, c_lo, c_hi)


class ExtraWindowStream:
    """Per-rank GIL-free `/tmp`-`mmap` subprocess feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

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
        ctx_warmup: int = 128,
        ctx_warmup_ramp_end: int = 2048,
        ctx_warmup_ramp_min: float = 0.25,
        copysafe_ramp: bool = True,
        use_subproc: bool = True,
        pack_k_bins: int = 6,
        repo_damp_alpha: float = 0.50,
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
        self.ctx_warmup = int(ctx_warmup)
        self.ctx_warmup_ramp_end = int(ctx_warmup_ramp_end)
        self.ctx_warmup_ramp_min = float(ctx_warmup_ramp_min)
        self.copysafe_ramp = bool(copysafe_ramp)
        self._use_subproc = bool(use_subproc)
        self.pack_k_bins = max(1, int(pack_k_bins))
        self.repo_damp_alpha = max(0.0, float(repo_damp_alpha))

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() in ("auto", "all", "*"):
            disc = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(disc.get("weights", ()))
            self._subset_paths = dict(disc.get("paths", {}))
            self._lang_sorted_subs = set(disc.get("lang_sorted", ()))
            self._strip_stub_subs = set(disc.get("strip_stub", ()))
            self.require_res1 = bool(disc.get("require_res1", self.require_res1))
            self.require_think = bool(disc.get("require_think", self.require_think))
            self.require_tool_call = bool(disc.get("require_tool_call", True))
        else:
            for item in sub_spec.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" in item:
                    sub, w_s = item.split(":", 1)
                    w = max(1, int(w_s))
                else:
                    sub, w = item, 1
                sub = sub.strip()
                p_gz = None
                for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                    cand = os.path.join(self.extra_dir, sub, fn)
                    if os.path.isfile(cand):
                        p_gz = cand
                        break
                if p_gz is not None:
                    self._subset_weights.append((sub, w))
                    self._subset_paths[sub] = p_gz

        self.enabled = len(self._subset_weights) > 0
        self._n_workers = max(1, min(int(n_workers), max(1, len(self._subset_weights))))
        self._target_T = int(target_T)
        self._p_extra = 0.0
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        # Rank-synchronized Bernoulli stream so all 8 DDP ranks step into extra vs primary together
        self._rng = np.random.default_rng(self.seed + 7919)

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._rings = []
        self._shm_paths = []
        self._cfg_path = None
        self._rr_wid = 0

    def schedule_summary(self) -> str:
        parts = []
        for sub, w in self._subset_weights:
            flags = []
            if sub in self._lang_sorted_subs:
                flags.append("stride")
            if sub in self._strip_stub_subs:
                flags.append("strip_stub")
            fl = f"({'+'.join(flags)})" if flags else ""
            parts.append(f"{sub}:{w}{fl}")
        return ",".join(parts)

    def _serialize_worker_cfg(self, buckets: list) -> str:
        shm_dir = tempfile.gettempdir()
        cfg_path = os.path.join(shm_dir, f"es_cfg_r{self.rank}_{os.getpid()}_{uuid.uuid4().hex[:8]}.pkl")
        header_ids = list(getattr(self.ctok, "_header_ids", ()))
        if not header_ids and hasattr(self.ctok, "_enc"):
            header_ids = list(self.ctok._enc.encode(_SYSTEM_HEADER, allowed_special="all"))
        payload = {
            "rank": self.rank,
            "world": self.world,
            "seed": self.seed,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": self.exclude_repos,
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": self._lang_sorted_subs,
            "strip_stub_subs": self._strip_stub_subs,
            "buckets": buckets,
            "ctx_warmup": self.ctx_warmup,
            "ctx_warmup_ramp_end": self.ctx_warmup_ramp_end,
            "ctx_warmup_ramp_min": self.ctx_warmup_ramp_min,
            "copysafe_ramp": self.copysafe_ramp,
            "pack_k_bins": self.pack_k_bins,
            "repo_damp_alpha": self.repo_damp_alpha,
            "ctok": {
                "pat_str": self.ctok.pat_str,
                "mergeable_ranks": self.ctok.mergeable_ranks,
                "special_tokens": self.ctok.special_tokens,
                "system_bodies": self.ctok.system_bodies,
                "bos_id": self.bos_id,
                "eos_id": self.eos_id,
                "header_ids": header_ids,
            },
            "tagger": {
                "enabled": bool(self.tagger.enabled),
                "pb": self.tagger.pb,
                "pb_lens": self.tagger.pb_lens,
                "demote_empty_args": bool(getattr(self.tagger, "demote_empty_args", True)),
                "sh_id": self.tagger.sh_id,
                "eh_id": self.tagger.eh_id,
                "eot_id": self.tagger.eot_id,
                "asst_ids": self.tagger.asst_ids,
                "user_ids": self.tagger.user_ids,
                "sys_ids": self.tagger.sys_ids,
                "canon_lut": self.tagger.canon_lut,
            },
        }
        with open(cfg_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return cfg_path

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        buckets = [b for b in buckets if b]
        if not buckets:
            return False

        if self._use_subproc and int(self._target_T) <= _SHM_MAX_T:
            cfg_path = None
            try:
                cfg_path = self._serialize_worker_cfg(buckets)
                shm_dir = os.path.dirname(cfg_path)
                worker_env = dict(os.environ)
                worker_env["CUDA_VISIBLE_DEVICES"] = ""
                worker_env["OMP_NUM_THREADS"] = "1"
                worker_env["MKL_NUM_THREADS"] = "1"
                worker_env["OPENBLAS_NUM_THREADS"] = "1"
                worker_env["RAYON_NUM_THREADS"] = "1"
                worker_env["TOKENIZERS_PARALLELISM"] = "false"
                script_path = os.path.abspath(__file__)
                ppid_s = str(os.getpid())

                for wid in range(len(buckets)):
                    shm_path = os.path.join(
                        shm_dir, f"es_ring_r{self.rank}_w{wid}_{os.getpid()}_{uuid.uuid4().hex[:8]}.mmap"
                    )
                    with open(shm_path, "wb") as f_sh:
                        f_sh.truncate(_SHM_TOTAL_BYTES)
                    f_rw = open(shm_path, "r+b")
                    mm = mmap.mmap(f_rw.fileno(), _SHM_TOTAL_BYTES, access=mmap.ACCESS_WRITE)
                    f_rw.close()
                    hdr, slot_t, slot_ids, slot_cats, slot_elig = _bind_ring_views(mm)
                    hdr[:] = 0
                    hdr[2] = int(self._target_T)
                    proc = subprocess.Popen(
                        [sys.executable, "-u", script_path, "--shm-worker", shm_path, cfg_path, ppid_s, str(wid)],
                        env=worker_env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self._procs.append(proc)
                    self._rings.append((mm, hdr, slot_t, slot_ids, slot_cats, slot_elig))
                    self._shm_paths.append(shm_path)

                self._cfg_path = cfg_path
                self._mode = "shm_subproc"
                atexit.register(self.stop)
                return True
            except Exception:
                if cfg_path is not None:
                    try:
                        os.unlink(cfg_path)
                    except OSError:
                        pass
                self.stop()
                self._stop_evt.clear()

        for wid, sched in enumerate(buckets):
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra-r{self.rank}-w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def set_p_extra(self, p: float) -> None:
        self._p_extra = max(0.0, min(0.95, float(p)))

    set_prob = set_p_extra

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                self._win_q.clear()
                for _, hdr, _, _, _, _ in self._rings:
                    hdr[2] = T

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        return float(self._rng.random()) < p

    def _sync_subproc_telemetry(self) -> None:
        if self._rings:
            self.docs_read = sum(int(r[1][4]) for r in self._rings)
            self.docs_kept = sum(int(r[1][5]) for r in self._rings)
            self.wins_produced = sum(int(r[1][6]) for r in self._rings)

    def try_pop_window(self, T: int):
        """Strictly non-blocking GIL-free pop of a `(ids_1d, cats_1d, elig_u8_1d)` window of exact length `T`."""
        T = int(T)
        if self._rings:
            with self._lock:
                n_r = len(self._rings)
                for k in range(n_r):
                    wid = (self._rr_wid + k) % n_r
                    _, hdr, slot_t, slot_ids, slot_cats, slot_elig = self._rings[wid]
                    r_seq = int(hdr[1])
                    w_seq = int(hdr[0])
                    while r_seq < w_seq:
                        s = r_seq % _SHM_RING_CAP
                        st_len = int(slot_t[s])
                        if st_len == T:
                            w_ids = slot_ids[s, :T].astype(np.int64, copy=True)
                            w_cats = slot_cats[s, :T].copy()
                            w_elig = slot_elig[s, :T].copy()
                            hdr[1] = r_seq + 1
                            self._rr_wid = (wid + 1) % n_r
                            self.wins_popped += 1
                            return w_ids, w_cats, w_elig
                        r_seq += 1
                        hdr[1] = r_seq
            self.wins_missed += 1
            return None

        with self._lock:
            while self._win_q:
                w_T, ids, cats, elig = self._win_q.popleft()
                if w_T == T:
                    self.wins_popped += 1
                    return ids, cats, elig
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        self._sync_subproc_telemetry()
        for _, hdr, _, _, _, _ in self._rings:
            try:
                hdr[3] = 1
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    p.terminate()
                    p.wait(timeout=0.5)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
            except Exception:
                pass
        self._procs = []
        for mm, _, _, _, _, _ in self._rings:
            try:
                mm.close()
            except Exception:
                pass
        self._rings = []
        for sp in self._shm_paths:
            try:
                os.unlink(sp)
            except OSError:
                pass
        self._shm_paths = []
        if self._cfg_path is not None:
            try:
                os.unlink(self._cfg_path)
            except OSError:
                pass
            self._cfg_path = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        self._sync_subproc_telemetry()
        mode = getattr(self, "_mode", "shm_subproc" if self._procs else "thread")
        return (
            f"mode={mode} read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _encode_one(self, text: str) -> np.ndarray:
        ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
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

    def _tag_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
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
                if not _fast_accept_raw_line(raw, self.require_res1, self.require_think, self.require_tool_call):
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
        """Fallback thread producer (only used if subprocess launch fails or T > _SHM_MAX_T)."""
        try:
            uniq_subs = sorted(set(sched))
            iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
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
                pack_elig = np.zeros(T, dtype=np.uint8)
                pack_pos = 0
                pack_T = T

            def _emit(ids_1d, cats_1d, elig_1d, T: int):
                with self._lock:
                    if T == self._target_T:
                        self._win_q.append((T, ids_1d, cats_1d, elig_1d))
                        self.wins_produced += 1

            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen or 40) - 2:
                    self._stop_evt.wait(0.04)
                    continue
                T = self._target_T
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

                if self._target_T != T:
                    T = self._target_T
                    _reset_pack(T)

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = self._tag_slice(ids, off, off + T)
                    w_elig = _build_copysafe_elig_u8(
                        T, w_cats, off, self.ctx_warmup, self.ctx_warmup_ramp_end,
                        self.ctx_warmup_ramp_min, self.copysafe_ramp,
                    )
                    _emit(w_ids, w_cats, w_elig, T)
                else:
                    cats = self._tag_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit(pack_ids, pack_cats, pack_elig, T)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = 255
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit(pack_ids, pack_cats, pack_elig, T)
                        _reset_pack(T)
        except BaseException:
            return


def _pick_dense_args_offset(
    base_cat: np.ndarray,
    L: int,
    T: int,
    ctx_warmup: int,
    doc_seq: int,
    rank: int,
) -> int:
    """Selects a `T`-window from a `>T` session weighted by post-`sf` `<tool_args>` density via Weyl QMC."""
    if L <= T:
        return 0
    S = max(1, T // 2)
    n_win = (L - T + S - 1) // S + 1
    if n_win <= 1:
        return 0
    is_a = (base_cat == 6)
    csum = np.empty(len(base_cat) + 1, dtype=np.int32)
    csum[0] = 0
    np.cumsum(is_a, dtype=np.int32, out=csum[1:])
    n_b = len(base_cat)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    los = [0 if w_i == 0 else ((L - T) if w_i == n_win - 1 else (w_i * S)) for w_i in range(n_win)]
    cnts = np.empty(n_win, dtype=np.float64)
    for idx_w, lo_i in enumerate(los):
        sf_i = 0 if lo_i == 0 else min(warm, lo_i)
        a_s = min(n_b, lo_i + sf_i)
        a_e = min(n_b, lo_i + T)
        cnts[idx_w] = float(max(0, int(csum[a_e] - csum[a_s])))
    pw = cnts ** 1.5
    pw = pw + 0.05 * max(1.0, float(pw.mean()))
    cdf = np.cumsum(pw)
    cdf /= max(1e-12, float(cdf[-1]))
    u = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
    w = int(np.searchsorted(cdf, u, side="right"))
    if w >= n_win:
        w = n_win - 1
    return los[w]


def _run_shm_worker_main(shm_path: str, cfg_path: str, parent_pid: int, wid: int) -> None:
    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    f_rw = open(shm_path, "r+b")
    mm = mmap.mmap(f_rw.fileno(), _SHM_TOTAL_BYTES, access=mmap.ACCESS_WRITE)
    f_rw.close()
    try:
        os.unlink(shm_path)
    except OSError:
        pass
    hdr, slot_t, slot_ids, slot_cats, slot_elig = _bind_ring_views(mm)

    ctok = _LiteCopyTikTok(cfg["ctok"])
    tagger = _LiteTagger(cfg["tagger"])
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    seed = int(cfg.get("seed", 0))
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    exclude_repos = set(cfg["exclude_repos"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    sched = list(cfg["buckets"][wid])
    ctx_warmup = int(cfg.get("ctx_warmup", 128))
    ctx_warmup_ramp_end = int(cfg.get("ctx_warmup_ramp_end", 2048))
    ctx_warmup_ramp_min = float(cfg.get("ctx_warmup_ramp_min", 0.25))
    copysafe_ramp = bool(cfg.get("copysafe_ramp", True))
    pack_k_bins = max(1, int(cfg.get("pack_k_bins", 6)))
    repo_damp_alpha = max(0.0, float(cfg.get("repo_damp_alpha", 0.50)))

    hdr[7] = 1
    w_rng = np.random.default_rng(seed + 104729 * (rank + 1) + 7919 * (wid + 1))
    repo_counts = {}

    def _stopped() -> bool:
        return int(hdr[3]) != 0 or os.getppid() != parent_pid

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

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not _stopped():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if _stopped():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                hdr[4] = int(hdr[4]) + 1
                if not _fast_accept_raw_line(raw, require_res1, require_think, require_tc):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if require_res1 and obj.get("resolved") not in (1, True):
                    continue
                rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                if exclude_repos and rk and rk in exclude_repos:
                    continue
                # D2A online per-repo damping: prevent giant extra/ repos from dominating windows
                if rk and repo_damp_alpha > 0.0:
                    c_r = repo_counts.get(rk, 0)
                    if c_r > 0:
                        p_keep = (1.0 + c_r) ** (-repo_damp_alpha)
                        if float(w_rng.random()) >= p_keep:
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
                if rk:
                    repo_counts[rk] = repo_counts.get(rk, 0) + 1
                hdr[5] = int(hdr[5]) + 1
                yield txt
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    open_bins = []  # list of [ids_arr, cats_arr, elig_arr, pos]
    pack_T = 0
    doc_seq = wid * 1000003

    def _new_bin(T: int):
        return [
            np.full(T, bos_id, dtype=np.int32),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=np.uint8),
            0,
        ]

    def _reset_bins(T: int):
        nonlocal open_bins, pack_T
        open_bins = []
        pack_T = T

    def _emit(ids_1d, cats_1d, elig_1d, T: int):
        while not _stopped():
            w_seq = int(hdr[0])
            r_seq = int(hdr[1])
            if (w_seq - r_seq) < (_SHM_RING_CAP - 1):
                s = w_seq % _SHM_RING_CAP
                slot_ids[s, :T] = ids_1d
                slot_cats[s, :T] = cats_1d
                slot_elig[s, :T] = elig_1d
                slot_t[s] = T
                hdr[6] = int(hdr[6]) + 1
                hdr[0] = w_seq + 1
                return
            if int(hdr[2]) != T:
                return
            time.sleep(0.015)

    try:
        while not _stopped():
            w_seq = int(hdr[0])
            r_seq = int(hdr[1])
            if (w_seq - r_seq) >= (_SHM_RING_CAP - 1):
                time.sleep(0.015)
                continue
            T = int(hdr[2])
            if T <= 0 or T > _SHM_MAX_T:
                time.sleep(0.02)
                continue
            if pack_T != T:
                _reset_bins(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                continue

            ids = _encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            cur_T = int(hdr[2])
            if cur_T != T and 0 < cur_T <= _SHM_MAX_T:
                T = cur_T
                _reset_bins(T)

            n_body = L - 1 if (L > 0 and int(ids[-1]) == eos_id) else L
            ids_body = ids[:n_body]
            base_cat = tagger.tag_roles_base(ids_body)

            if L >= T:
                off = _pick_dense_args_offset(base_cat, L, T, ctx_warmup, doc_seq, rank)
                w_ids = ids[off : off + T].astype(np.int32, copy=False)
                w_cats = tagger.finalize_window_copy(ids_body, base_cat, off, off + T)
                w_elig = _build_copysafe_elig_u8(
                    T, w_cats, off, ctx_warmup, ctx_warmup_ramp_end, ctx_warmup_ramp_min, copysafe_ramp
                )
                _emit(w_ids, w_cats, w_elig, T)
            else:
                cats = tagger.finalize_window_copy(ids_body, base_cat, 0, L)
                # K-Bin Best-Fit Packing: pick open bin with smallest remaining slack >= L
                best_bi = -1
                best_rem = T + 1
                for bi, b in enumerate(open_bins):
                    rem = T - b[3]
                    if L <= rem < best_rem:
                        best_rem = rem
                        best_bi = bi
                if best_bi < 0:
                    if len(open_bins) >= pack_k_bins:
                        # Flush fullest open bin
                        full_bi = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                        fb = open_bins.pop(full_bi)
                        _pad_tail_2048(fb[0], fb[3], T, eos_id)
                        _emit(fb[0], fb[1], fb[2], T)
                    open_bins.append(_new_bin(T))
                    best_bi = len(open_bins) - 1
                b = open_bins[best_bi]
                bp = b[3]
                b[0][bp : bp + L] = ids
                b[1][bp : bp + L] = cats
                b[2][bp : bp + L] = 255
                b[3] = bp + L
                if b[3] >= T - 256:
                    fb = open_bins.pop(best_bi)
                    _pad_tail_2048(fb[0], fb[3], T, eos_id)
                    _emit(fb[0], fb[1], fb[2], T)
    finally:
        try:
            mm.close()
        except Exception:
            pass


if __name__ == "__main__" and len(sys.argv) >= 6 and sys.argv[1] == "--shm-worker":
    _run_shm_worker_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
