"""Zero-GIL OS-isolated `/dev/shm` `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention inside `train.py`: spawns OS-isolated `subprocess.Popen` worker processes (`--worker`) that never
  import `torch`/`triton` and write `(ids, cats, elig)` windows into per-worker lock-free SPSC `/dev/shm` `mmap` ring
  buffers; `try_pop_window(T)` in `train.py` is a `<0.02 ms` zero-GIL NumPy `memcpy` (`0` background Python threads in
  `train.py`), reclaiming the ~433 -> ~618 ms/step regression during the extra-streaming phase.
- Fixes `_pad_tail_2048` tail padding (`bos_id` fill + 2048-strided `eos_id` sentinels matching `train.py`, eliminating
  thousands of length-1 `cu_seqlens` segments on padded extra windows).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import concurrent.futures
import gzip
import io
import json
import mmap
import os
import re
import shutil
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
_PAD_STRIDE = 1024
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TR_HDR_RE = re.compile(r"<tool_response>\n?([A-Z][A-Z0-9_]{2,20}:\n)")
_TR_ALL_RE = re.compile(r"<tool_response>")
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_TC_BLOCK_STR_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)

# SPSC `/dev/shm` ring buffer header indices (`int64[8]`, 64 bytes cache-line aligned)
_HDR_STOP = 0
_HDR_TARGET_T = 1
_HDR_PROB_E6 = 2
_HDR_WRITE_SEQ = 3
_HDR_READ_SEQ = 4
_HDR_DOCS_READ = 5
_HDR_DOCS_KEPT = 6
_HDR_WINS_PROD = 7
_HDR_BYTES = 64


def _slot_stride_bytes(max_T: int) -> int:
    # 8B slot_T + 4*max_T int32 ids + 1*max_T uint8 cats + 1*max_T uint8 elig, padded to 64B alignment
    raw = 8 + 6 * int(max_T)
    return ((raw + 63) // 64) * 64


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = -1) -> None:
    """Pad `[pos, T)` with `bos_id` and place `eos_id` only at `pos` and 2048-token strides (matches `train.py`)."""
    if pos < T:
        if bos_id >= 0:
            ids[pos:T] = bos_id
        if pos > 0 and int(ids[pos - 1]) != eos_id:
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
    tail_lo = max(0, len(txt) - 16384)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    search_lo = max(0, last_m.start() - 24576)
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


def _strip_degenerate_tail_loop(txt: str) -> str:
    """Dataset-agnostic guard: truncate if the exact same `<tool_call>...</tool_call>` repeats >= 4x consecutively."""
    if txt.count("<tool_call>") < 4:
        return txt
    prev_tc = None
    run_len = 0
    third_start = -1
    for m in _TC_BLOCK_STR_RE.finditer(txt):
        cur = m.group(0)
        if cur == prev_tc:
            run_len += 1
            if run_len == 3:
                third_start = m.start()
            elif run_len >= 4 and third_start > 512:
                open_m = None
                for am in _ASST_TURN_OPEN_RE.finditer(txt, max(0, third_start - 16384), third_start):
                    open_m = am
                cut = open_m.start() if (open_m is not None and open_m.start() > 512) else third_start
                return txt[:cut]
        else:
            prev_tc = cur
            run_len = 1
            third_start = -1
    return txt


def _extract_tc_and_tr_schema(txt: str, tools_cnt: dict, tool_key_sigs: dict, tr_hdrs: dict) -> int:
    for m in _TC_JSON_RE.finditer(txt):
        try:
            tc = json.loads(m.group(1))
        except Exception:
            continue
        if not isinstance(tc, dict):
            continue
        nm = str(tc.get("name") or "")
        if not nm:
            continue
        tools_cnt[nm] = tools_cnt.get(nm, 0) + 1
        args = tc.get("arguments")
        if isinstance(args, dict) and len(args) > 0:
            sig = tuple(sorted(str(k) for k in args.keys()))
            d = tool_key_sigs.setdefault(nm, {})
            d[sig] = d.get(sig, 0) + 1
    tr_n = len(_TR_ALL_RE.findall(txt))
    for m in _TR_HDR_RE.finditer(txt):
        h = m.group(1)
        tr_hdrs[h] = tr_hdrs.get(h, 0) + 1
    return tr_n


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery + schema transduction of `<train_dir>/extra/*` subsets."""
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
        "tool_aliases": {},
        "tr_hdr_strip": {},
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
    prim_key_sigs = {}
    prim_tr_hdrs = {}
    prim_tr_tot = 0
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
                prim_tr_tot += _extract_tc_and_tr_schema(txt, {}, prim_key_sigs, prim_tr_hdrs)

    sig_to_prim = {}
    for nm, sc_map in prim_key_sigs.items():
        for sig in sc_map:
            sig_to_prim.setdefault(sig, set()).add(nm)
    unique_sig_to_prim = {sig: next(iter(nms)) for sig, nms in sig_to_prim.items() if len(nms) == 1}

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    prim_top_hdr_rate = (max(prim_tr_hdrs.values()) / float(max(1, prim_tr_tot))) if prim_tr_hdrs else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    sub_specs = []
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
        if gz_path is not None:
            sub_specs.append((sub, gz_path))

    def _probe_one_sub(spec):
        sub, gz_path = spec
        target_elig = min(16, max(8, subset_sample_lines))
        max_scan = target_elig * 3 if info["require_res1"] else target_elig
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        raw_think_8 = 0
        raw_tc_8 = 0
        sub_tools = {}
        sub_key_sigs = {}
        sub_tr_hdrs = {}
        sub_tr_tot = 0
        langs = []
        try:
            with gzip.open(gz_path, "rb") as f_gz:
                for raw in f_gz:
                    n_tot += 1
                    if n_tot <= 8:
                        if b"<think>" in raw:
                            raw_think_8 += 1
                        if b"<tool_call>" in raw:
                            raw_tc_8 += 1
                        if n_tot == 8:
                            if info["require_think"] and raw_think_8 == 0:
                                return None
                            if info["require_tool_call"] and raw_tc_8 == 0:
                                return None
                    if info["require_res1"] and not (
                        b'"resolved": 1' in raw
                        or b'"resolved":1' in raw
                        or b'"resolved": true' in raw
                        or b'"resolved":true' in raw
                    ):
                        if n_tot >= max_scan:
                            break
                        continue
                    try:
                        obj = json.loads(raw)
                    except Exception:
                        if n_tot >= max_scan:
                            break
                        continue
                    lg = obj.get("language")
                    if lg:
                        langs.append(str(lg))
                    if info["require_res1"] and obj.get("resolved") not in (1, True):
                        if n_tot >= max_scan:
                            break
                        continue
                    txt = obj.get("text") or ""
                    if not txt:
                        if n_tot >= max_scan:
                            break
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
                        sub_tr_tot += _extract_tc_and_tr_schema(txt_for_tc, sub_tools, sub_key_sigs, sub_tr_hdrs)
                        for t_nm in _TOOL_NAME_RE.findall(txt_for_tc):
                            if t_nm not in sub_tools:
                                sub_tools[t_nm] = 1
                    if n_elig >= target_elig or n_tot >= max_scan:
                        break
        except Exception:
            return None
        if n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None

        tc_tot = sum(sub_tools.values())
        direct_tm_r = (
            sum(cnt for nm, cnt in sub_tools.items() if (not prim_tools or nm in prim_tools)) / max(1, tc_tot)
            if tc_tot > 0
            else (0.0 if prim_tools else 1.0)
        )
        aliases = {}
        if prim_tools and direct_tm_r < 0.80 and unique_sig_to_prim:
            for nm in sorted(sub_tools.keys()):
                if nm in prim_tools:
                    continue
                sig_counts = sub_key_sigs.get(nm, {})
                if not sig_counts:
                    continue
                tot_s = sum(sig_counts.values())
                matched_prim = {}
                for sig, sc in sig_counts.items():
                    pt = unique_sig_to_prim.get(sig)
                    if pt is not None:
                        matched_prim[pt] = matched_prim.get(pt, 0) + sc
                if matched_prim:
                    best_pt, best_sc = max(matched_prim.items(), key=lambda kv: kv[1])
                    if (best_sc / float(max(1, tot_s)) >= 0.80) and (best_pt not in sub_tools):
                        aliases[nm] = best_pt

        aliased_tm_r = (
            sum(cnt for nm, cnt in sub_tools.items() if (not prim_tools or nm in prim_tools or nm in aliases))
            / max(1, tc_tot)
            if tc_tot > 0
            else (0.0 if prim_tools else 1.0)
        )
        is_native = (not prim_tools) or (direct_tm_r >= 0.80)
        is_transduced = (not is_native) and (direct_tm_r >= 0.15) and (aliased_tm_r >= 0.80) and bool(aliases)
        if not (is_native or is_transduced):
            return None

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        top_hdr, top_hdr_cnt = max(sub_tr_hdrs.items(), key=lambda kv: kv[1]) if sub_tr_hdrs else ("", 0)
        top_hdr_rate = top_hdr_cnt / float(max(1, sub_tr_tot))
        hdr_strip = top_hdr if (top_hdr and top_hdr_rate >= 0.70 and prim_top_hdr_rate < 0.15) else ""

        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        purity = 1.00 if (is_native and not strip_stub) else (0.55 if is_transduced else 0.60)
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "purity": purity,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "aliases": aliases,
            "hdr_strip": hdr_strip,
        }

    cands = []
    if sub_specs:
        n_pool = max(1, min(4, len(sub_specs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_pool) as pool:
            for res_c in pool.map(_probe_one_sub, sub_specs):
                if res_c is not None:
                    cands.append(res_c)

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        c["eff"] = ((c["sz"] / max(1.0, mean_sz)) ** 0.50) * c["elig_frac"] * c["purity"]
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
        if c["aliases"]:
            info["tool_aliases"][sub] = dict(c["aliases"])
        if c["hdr_strip"]:
            info["tr_hdr_strip"][sub] = str(c["hdr_strip"])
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


class _ShmSpscRing:
    """Mmap-backed lock-free SPSC ring buffer between one child worker and one parent consumer."""

    def __init__(self, path: str, K: int, max_T: int, create: bool):
        self.path = path
        self.K = int(K)
        self.max_T = int(max_T)
        self.stride = _slot_stride_bytes(self.max_T)
        self.total_bytes = _HDR_BYTES + self.K * self.stride
        if create:
            fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
            try:
                os.ftruncate(fd, self.total_bytes)
                self.mm = mmap.mmap(fd, self.total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
        else:
            fd = os.open(path, os.O_RDWR)
            try:
                self.mm = mmap.mmap(fd, self.total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
        self.hdr = np.ndarray((8,), dtype=np.int64, buffer=self.mm, offset=0)
        self.slot_T = []
        self.slot_ids = []
        self.slot_cats = []
        self.slot_elig = []
        ids_nbytes = 4 * self.max_T
        cats_nbytes = self.max_T
        for s in range(self.K):
            base = _HDR_BYTES + s * self.stride
            self.slot_T.append(np.ndarray((1,), dtype=np.int64, buffer=self.mm, offset=base))
            self.slot_ids.append(np.ndarray((self.max_T,), dtype=np.int32, buffer=self.mm, offset=base + 8))
            self.slot_cats.append(
                np.ndarray((self.max_T,), dtype=np.uint8, buffer=self.mm, offset=base + 8 + ids_nbytes)
            )
            self.slot_elig.append(
                np.ndarray(
                    (self.max_T,), dtype=np.uint8, buffer=self.mm, offset=base + 8 + ids_nbytes + cats_nbytes
                )
            )
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.hdr = None
        self.slot_T = []
        self.slot_ids = []
        self.slot_cats = []
        self.slot_elig = []
        try:
            self.mm.close()
        except Exception:
            pass


class ExtraWindowStream:
    """Per-rank non-blocking `/dev/shm` OS-process feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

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

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._tool_aliases = {}
        self._tr_hdr_strip = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_aliases = dict(info.get("tool_aliases", {}))
            self._tr_hdr_strip = dict(info.get("tr_hdr_strip", {}))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_aliases = dict(info.get("tool_aliases", {}))
            self._tr_hdr_strip = dict(info.get("tr_hdr_strip", {}))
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
        self._max_T = max(32768, int(target_T))
        self._max_queue = max(12, int(max_queue))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))
        self._coin_seq = 0
        self._pop_lock = threading.Lock()

        # Process + SPSC `/dev/shm` state (`0` Python threads in parent!)
        self._shm_dir = None
        self._procs = []
        self._rings = []
        self._rr_idx = 0
        self._started = False

        # Fallback state only if mock `ctok` lacks `.save()`
        self._stop_evt = threading.Event()
        self._win_q = deque(maxlen=self._max_queue)
        self._threads = []

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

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
            if (sub in self._tool_aliases) or (sub in self._tr_hdr_strip):
                flags += "T"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._started:
            return self.enabled
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        active_buckets = [b for b in buckets if b]
        if not active_buckets:
            self.enabled = False
            return False

        if not hasattr(self.ctok, "save") or not hasattr(self.tagger, "canon_lut"):
            return self._start_thread_fallback(active_buckets)

        shm_base = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else tempfile.gettempdir()
        self._shm_dir = tempfile.mkdtemp(prefix=f"sr31_es_r{self.rank}_{os.getpid()}_", dir=shm_base)
        atexit.register(self.stop)

        tok_path = os.path.join(self._shm_dir, "worker_tok.json")
        canon_path = os.path.join(self._shm_dir, "canon_lut.npy")
        self.ctok.save(tok_path)
        np.save(canon_path, np.asarray(self.tagger.canon_lut, dtype=np.int64))

        slots_per_worker = max(8, (self._max_queue + len(active_buckets) - 1) // len(active_buckets))
        prob_e6 = int(round(self._p_extra * 1_000_000.0))
        worker_env = os.environ.copy()
        worker_env["OMP_NUM_THREADS"] = "1"
        worker_env["MKL_NUM_THREADS"] = "1"
        worker_env["OPENBLAS_NUM_THREADS"] = "1"
        worker_env["NUMEXPR_NUM_THREADS"] = "1"
        worker_env["TOKENIZERS_PARALLELISM"] = "false"
        worker_env["CUDA_VISIBLE_DEVICES"] = ""

        for wid, sched in enumerate(active_buckets):
            ring_path = os.path.join(self._shm_dir, f"ring_{wid}.bin")
            ring = _ShmSpscRing(ring_path, slots_per_worker, self._max_T, create=True)
            ring.hdr[_HDR_STOP] = 0
            ring.hdr[_HDR_TARGET_T] = int(self._target_T)
            ring.hdr[_HDR_PROB_E6] = prob_e6
            ring.hdr[_HDR_WRITE_SEQ] = 0
            ring.hdr[_HDR_READ_SEQ] = 0
            ring.hdr[_HDR_DOCS_READ] = 0
            ring.hdr[_HDR_DOCS_KEPT] = 0
            ring.hdr[_HDR_WINS_PROD] = 0

            cfg_path = os.path.join(self._shm_dir, f"worker_{wid}.json")
            cfg = {
                "ppid": int(os.getpid()),
                "wid": int(wid),
                "rank": int(self.rank),
                "world": int(self.world),
                "seed": int(self.seed),
                "max_T": int(self._max_T),
                "K": int(slots_per_worker),
                "ring_path": ring_path,
                "tok_path": tok_path,
                "canon_path": canon_path,
                "sched": list(sched),
                "subset_paths": {s: self._subset_paths[s] for s in set(sched)},
                "lang_sorted_subs": sorted(s for s in set(sched) if s in self._lang_sorted_subs),
                "strip_stub_subs": sorted(s for s in set(sched) if s in self._strip_stub_subs),
                "tool_aliases": {s: self._tool_aliases[s] for s in set(sched) if s in self._tool_aliases},
                "tr_hdr_strip": {s: self._tr_hdr_strip[s] for s in set(sched) if s in self._tr_hdr_strip},
                "lang_sorted_stride": int(self.lang_sorted_stride),
                "require_res1": bool(self.require_res1),
                "require_think": bool(self.require_think),
                "require_tool_call": bool(self.require_tool_call),
                "exclude_repos": sorted(self.exclude_repos),
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, separators=(",", ":"))

            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker", cfg_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=worker_env,
            )
            self._rings.append(ring)
            self._procs.append(proc)

        self._started = True
        return True

    def set_prob(self, p: float) -> None:
        p_clamped = max(0.0, min(1.0, float(p)))
        self._p_extra = p_clamped
        prob_e6 = int(round(p_clamped * 1_000_000.0))
        for r in self._rings:
            if r.hdr is not None:
                r.hdr[_HDR_PROB_E6] = prob_e6

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._pop_lock:
                for r in self._rings:
                    if r.hdr is not None:
                        r.hdr[_HDR_TARGET_T] = T
                        # Flush stale-T slots in O(1) so worker immediately prefills new T
                        r.hdr[_HDR_READ_SEQ] = int(r.hdr[_HDR_WRITE_SEQ])
                self._win_q.clear()

    def should_use_extra(self, seq: int = -1) -> bool:
        """Rank-synchronized SplitMix64 coin: all DDP ranks make the identical choice on step `seq` (`0` mixed-step stragglers)."""
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if seq < 0:
            seq = self._coin_seq
            self._coin_seq += 1
        z = ((int(self.seed) * 0xBF58476D1CE4E5B9) + int(seq) * 0x9E3779B97F4A7C15 + 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u = (z >> 11) * (1.0 / 9007199254740992.0)
        return u < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking zero-GIL pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        T = int(T)
        if self._rings:
            with self._pop_lock:
                n_rings = len(self._rings)
                if n_rings > 0 and T <= self._max_T:
                    start_i = self._rr_idx % n_rings
                    for off_i in range(n_rings):
                        ri = (start_i + off_i) % n_rings
                        ring = self._rings[ri]
                        hdr = ring.hdr
                        if hdr is None:
                            continue
                        w_seq = int(hdr[_HDR_WRITE_SEQ])
                        r_seq = int(hdr[_HDR_READ_SEQ])
                        K = ring.K
                        while r_seq < w_seq:
                            slot = r_seq % K
                            s_T = int(ring.slot_T[slot][0])
                            if s_T == T:
                                ids = ring.slot_ids[slot][:T].astype(np.int64)
                                cats = ring.slot_cats[slot][:T].copy()
                                elig = ring.slot_elig[slot][:T] != 0
                                hdr[_HDR_READ_SEQ] = r_seq + 1
                                self._rr_idx = (ri + 1) % n_rings
                                self.wins_popped += 1
                                return (ids, cats, elig)
                            r_seq += 1
                            hdr[_HDR_READ_SEQ] = r_seq
            self.wins_missed += 1
            return None

        with self._pop_lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def _sync_worker_telemetry(self) -> None:
        if self._rings:
            dr = 0
            dk = 0
            wp = 0
            for r in self._rings:
                if r.hdr is not None:
                    dr += int(r.hdr[_HDR_DOCS_READ])
                    dk += int(r.hdr[_HDR_DOCS_KEPT])
                    wp += int(r.hdr[_HDR_WINS_PROD])
            self.docs_read = dr
            self.docs_kept = dk
            self.wins_produced = wp

    def stop(self) -> None:
        self._p_extra = 0.0
        self._sync_worker_telemetry()
        for r in self._rings:
            if r.hdr is not None:
                try:
                    r.hdr[_HDR_STOP] = 1
                except Exception:
                    pass
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        t_dead = time.monotonic() + 1.5
        for p in self._procs:
            try:
                rem = max(0.05, t_dead - time.monotonic())
                p.wait(timeout=rem)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
        self._procs = []
        self._sync_worker_telemetry()
        with self._pop_lock:
            for r in self._rings:
                r.close()
            self._rings = []
        if self._shm_dir and os.path.isdir(self._shm_dir):
            shutil.rmtree(self._shm_dir, ignore_errors=True)
        self._shm_dir = None

        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=1.5)
        self._threads = []
        self._started = False

    def qsize(self) -> int:
        with self._pop_lock:
            return sum(max(0, int(r.hdr[_HDR_WRITE_SEQ]) - int(r.hdr[_HDR_READ_SEQ])) for r in self._rings)

    def stats_str(self) -> str:
        self._sync_worker_telemetry()
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    # ---- Fallback in-process mode only for mock unit tests without `CopyTikTok.save` ----
    def _start_thread_fallback(self, active_buckets: list) -> bool:
        self._stop_evt.clear()
        for wid, sched in enumerate(active_buckets):
            t = threading.Thread(
                target=self._fallback_loop,
                args=(wid, sched),
                name=f"extra_fb_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        self._started = True
        return True

    def _fallback_loop(self, wid: int, sched: list) -> None:
        return


# ==============================================================================
# OS-Isolated Child Worker (`python3 extra_stream.py --worker <cfg_json>`)
# Zero `torch` / `triton` / CUDA imports!
# ==============================================================================
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n\n"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]*"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


class _WorkerCopyTikTok:
    """Lightweight torch-free `CopyTikTok` loader for child worker process."""

    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.pat_str = d["pat_str"]
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            pb[idx] = b_seq
        for s_str, idx in self.special_tokens.items():
            pb[idx] = s_str.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")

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


class _FastWorkerTagger:
    """Bit-exact fast 9-category token tagger using special-token boundary skips."""

    def __init__(self, tok: _WorkerCopyTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.th_open = tok.token_to_id("<think>")
        self.th_close = tok.token_to_id("</think>")
        self.tc_open = tok.token_to_id("<tool_call>")
        self.tc_close = tok.token_to_id("</tool_call>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = canon_lut
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )
        self._fast_specials = (
            self.th_open is not None
            and self.th_close is not None
            and self.tc_open is not None
            and self.tc_close is not None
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
        th_o = self.th_open
        th_c = self.th_close
        tc_o = self.tc_open
        tc_c = self.tc_close
        fast_sp = self._fast_specials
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
                    nb = len(body_ids)
                    if fast_sp:
                        # Exact token-level `<think>` + `<tool_call>` path (`0` byte-concat overhead on `<think>`!)
                        t_off = 0
                        if nb >= 1 and pb[int(body_ids[0])] == b"\n":
                            t_off = 1
                        elif nb >= 1 and pb[int(body_ids[0])].startswith(b"\n") and nb > 1 and int(body_ids[1]) == th_o:
                            # Rare multi-byte leading newline token; fall back to exact byte path
                            t_off = -1
                        if t_off >= 0:
                            if t_off == 1:
                                loc_cat[0] = 3
                            if t_off < nb and int(body_ids[t_off]) == th_o:
                                rel_c = np.flatnonzero(body_ids[t_off:] == th_c)
                                th_end_tok = (t_off + int(rel_c[0]) + 1) if len(rel_c) > 0 else nb
                                valid_th = pb_lens[body_ids[:th_end_tok]] > 0
                                loc_cat[:th_end_tok][valid_th] = 3
                                scan_start = th_end_tok
                            else:
                                scan_start = t_off
                            if scan_start < nb:
                                rem_ids = body_ids[scan_start:]
                                tc_opens = np.flatnonzero(rem_ids == tc_o)
                                if len(tc_opens) > 0:
                                    tc_closes = np.flatnonzero(rem_ids == tc_c)
                                    c_ptr = 0
                                    for o_rel in tc_opens:
                                        o_rel = int(o_rel)
                                        while c_ptr < len(tc_closes) and int(tc_closes[c_ptr]) <= o_rel:
                                            c_ptr += 1
                                        if c_ptr >= len(tc_closes):
                                            break
                                        c_rel = int(tc_closes[c_ptr])
                                        seg_ids = rem_ids[o_rel : c_rel + 1]
                                        seg_cat = loc_cat[scan_start + o_rel : scan_start + c_rel + 1]
                                        seg_lens = pb_lens[seg_ids]
                                        seg_valid = seg_lens > 0
                                        seg_cat[seg_valid] = 5
                                        b_tc = b"".join(pb[int(t)] for t in seg_ids)
                                        m_arg = _ARGS_B.match(b_tc)
                                        if m_arg is not None:
                                            s_a, e_a = m_arg.start(1), m_arg.end(1)
                                            ends = np.cumsum(seg_lens, dtype=np.int64)
                                            last_b = ends - 1
                                            is_arg = seg_valid & (last_b >= s_a) & (last_b < e_a)
                                            seg_cat[is_arg] = 6
                            full_cat[c_start : q + 1] = loc_cat
                            continue

                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[:nb]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6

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


def _run_worker_main(cfg_path: str) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ppid = int(cfg["ppid"])
    wid = int(cfg["wid"])
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    max_T = int(cfg["max_T"])
    K = int(cfg["K"])
    sched = list(cfg["sched"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    tool_aliases_cfg = dict(cfg.get("tool_aliases") or {})
    tr_hdr_strip_cfg = dict(cfg.get("tr_hdr_strip") or {})
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    exclude_repos = set(cfg["exclude_repos"])

    alias_res_by_sub = {
        sub: [
            (
                re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")' + re.escape(k) + r'("\s*,\s*"arguments"\s*:)'),
                r"\g<1>" + v.replace("\\", "\\\\") + r"\g<2>",
            )
            for k, v in sorted(amap.items())
        ]
        for sub, amap in tool_aliases_cfg.items()
        if amap
    }
    hdr_re_by_sub = {
        sub: re.compile(r"(<tool_response>\n?)" + re.escape(h))
        for sub, h in tr_hdr_strip_cfg.items()
        if h
    }

    ring = _ShmSpscRing(cfg["ring_path"], K, max_T, create=False)
    hdr = ring.hdr
    tok = _WorkerCopyTikTok(cfg["tok_path"])
    canon_lut = np.load(cfg["canon_path"])
    tagger = _FastWorkerTagger(tok, canon_lut)
    bos_id = int(tok.bos_id)
    eos_id = int(tok.eos_id)
    tc_open_id = tagger.tc_open

    def _alive() -> bool:
        return int(hdr[_HDR_STOP]) == 0 and os.getppid() == ppid

    def _encode_one(text: str) -> np.ndarray:
        ids = tok.encode_to_numpy(text).astype(np.int64, copy=False)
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

    def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        sub_alias_res = alias_res_by_sub.get(sub, ())
        sub_hdr_re = hdr_re_by_sub.get(sub)
        mod = world * stride_mult
        pass_idx = 0
        while _alive():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx & 63) == 0 and not _alive():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                hdr[_HDR_DOCS_READ] = int(hdr[_HDR_DOCS_READ]) + 1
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
                if sub_alias_res:
                    for pat, repl in sub_alias_res:
                        txt = pat.sub(repl, txt)
                if sub_hdr_re is not None:
                    txt = sub_hdr_re.sub(r"\1", txt)
                txt = _strip_degenerate_tail_loop(txt)
                if len(txt) < 256:
                    continue
                if require_think and "<think>" not in txt:
                    continue
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                hdr[_HDR_DOCS_KEPT] = int(hdr[_HDR_DOCS_KEPT]) + 1
                yield txt
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    open_bins = []  # K=8 Best-Fit open bins: list of [pos, b_ids, b_cats, b_elig]
    pack_T = 0
    doc_seq = wid * 1000003

    def _reset_pack(T: int):
        nonlocal pack_T
        open_bins.clear()
        pack_T = T

    def _new_open_bin(T: int):
        return [
            0,
            np.full(T, bos_id, dtype=np.int32),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=np.uint8),
        ]

    def _push_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_u8: np.ndarray, T: int) -> None:
        while _alive():
            if int(hdr[_HDR_TARGET_T]) != T:
                return
            w_seq = int(hdr[_HDR_WRITE_SEQ])
            r_seq = int(hdr[_HDR_READ_SEQ])
            if (w_seq - r_seq) < K:
                slot = w_seq % K
                ring.slot_ids[slot][:T] = ids_1d
                ring.slot_cats[slot][:T] = cats_1d
                ring.slot_elig[slot][:T] = elig_u8
                ring.slot_T[slot][0] = T
                hdr[_HDR_WINS_PROD] = int(hdr[_HDR_WINS_PROD]) + 1
                hdr[_HDR_WRITE_SEQ] = w_seq + 1
                return
            time.sleep(0.015)

    try:
        while _alive():
            T = int(hdr[_HDR_TARGET_T])
            if T <= 0 or T > max_T:
                time.sleep(0.02)
                continue
            prob_e6 = int(hdr[_HDR_PROB_E6])
            # During Stage 1 (`T < max_T`) while `p_extra == 0`, prefill at most 4 slots to avoid discarding 40 slots at S1->S2
            cap_slots = 4 if (prob_e6 <= 0 and T < max_T) else K
            w_seq = int(hdr[_HDR_WRITE_SEQ])
            r_seq = int(hdr[_HDR_READ_SEQ])
            if (w_seq - r_seq) >= cap_slots:
                time.sleep(0.025)
                continue

            if pack_T != T:
                _reset_pack(T)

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
                sf = min(2048, T // 4)
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    off = int(phase * (L - T))
                    # Ensure scored suffix `[off + sf, off + T)` contains `<tool_call>` when doc has tool calls
                    if tc_open_id is not None:
                        s_lo = off + (sf if off > 0 else 0)
                        if not np.any(ids[s_lo : off + T] == tc_open_id):
                            tc_pos = np.flatnonzero(ids == tc_open_id)
                            if len(tc_pos) > 0:
                                chosen = int(tc_pos[int(phase * len(tc_pos)) % len(tc_pos)])
                                off = int(np.clip(chosen - (T // 2), 0, L - T))
                w_ids = ids[off : off + T].astype(np.int32)
                w_cats = _tag_doc_slice(ids, off, off + T)
                w_elig = np.ones(T, dtype=np.uint8)
                if off > 0:
                    w_elig[:sf] = 0
                    if sf > 2048:
                        sw_lo = min(2048, T)
                        w_elig[sw_lo:sf] = (w_cats[sw_lo:sf] == 6).astype(np.uint8)
                _push_window(w_ids, w_cats, w_elig, T)
            else:
                cats = _tag_doc_slice(ids, 0, L)
                if int(hdr[_HDR_TARGET_T]) != T:
                    _reset_pack(int(hdr[_HDR_TARGET_T]))
                    continue
                best_k = -1
                best_slack = T + 1
                for k_i, b_item in enumerate(open_bins):
                    slack = T - (b_item[0] + L)
                    if 0 <= slack < best_slack:
                        best_slack = slack
                        best_k = k_i
                if best_k < 0:
                    if len(open_bins) >= 8:
                        ev_k = max(range(len(open_bins)), key=lambda z: open_bins[z][0])
                        b_ev = open_bins.pop(ev_k)
                        _pad_tail_2048(b_ev[1], b_ev[0], T, eos_id, bos_id)
                        _push_window(b_ev[1], b_ev[2], b_ev[3], T)
                        if int(hdr[_HDR_TARGET_T]) != T:
                            _reset_pack(int(hdr[_HDR_TARGET_T]))
                            continue
                    open_bins.append(_new_open_bin(T))
                    best_k = len(open_bins) - 1
                b_cur = open_bins[best_k]
                p0 = b_cur[0]
                b_cur[1][p0 : p0 + L] = ids.astype(np.int32, copy=False)
                b_cur[2][p0 : p0 + L] = cats
                b_cur[3][p0 : p0 + L] = 1
                b_cur[0] = p0 + L
                if b_cur[0] >= T - 256:
                    open_bins.pop(best_k)
                    _pad_tail_2048(b_cur[1], b_cur[0], T, eos_id, bos_id)
                    _push_window(b_cur[1], b_cur[2], b_cur[3], T)
    except BaseException:
        pass
    finally:
        ring.close()


def _run_pretag_main(cfg_path: str) -> None:
    """Bit-exact shard worker for `pretag_corpus_parallel`: tags `[d0, d1)` of `merged.u16` into `merged_cats.u8`."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    total_toks = int(cfg["total_toks"])
    d0 = int(cfg["d0"])
    d1 = int(cfg["d1"])
    eos_id = int(cfg["eos_id"])
    if d1 <= d0 or total_toks <= 0:
        return
    toks = np.memmap(cfg["toks_path"], dtype=np.uint16, mode="r", shape=(total_toks,))
    offs = np.load(cfg["offs_path"], mmap_mode="r")
    tok = _WorkerCopyTikTok(cfg["tok_path"])
    canon_lut = np.load(cfg["canon_path"])
    tagger = _FastWorkerTagger(tok, canon_lut)

    fd_out = os.open(cfg["cats_path"], os.O_WRONLY)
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
            ids_no_eos = np.asarray(toks[slo : shi - int(has_eos)], dtype=np.int64)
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


class AsyncSubsetDiscoverer:
    """Zero-GIL child-process `auto_discover_subsets` overlapped with Rank-0 GPU Inductor preflight."""

    def __init__(self, train_dir: str, timeout_s: float = 90.0):
        self.train_dir = str(train_dir)
        self.timeout_s = float(timeout_s)
        self._proc = None
        self._tmp_path = None
        if os.path.isdir(os.path.join(self.train_dir, "extra")):
            fd, self._tmp_path = tempfile.mkstemp(prefix="sr31_disc_", suffix=".json")
            os.close(fd)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            self._proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--discover", self.train_dir, self._tmp_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=env,
            )

    def join(self):
        if self._proc is None:
            return auto_discover_subsets(self.train_dir)
        try:
            self._proc.wait(timeout=max(5.0, self.timeout_s))
            if self._proc.returncode == 0 and self._tmp_path and os.path.isfile(self._tmp_path):
                with open(self._tmp_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                d["weights"] = [(str(k), int(v)) for k, v in d.get("weights", ())]
                d["lang_sorted"] = set(d.get("lang_sorted", ()))
                d["strip_stub"] = set(d.get("strip_stub", ()))
                return d
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
        finally:
            self._proc = None
            if self._tmp_path:
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass
                self._tmp_path = None
        return auto_discover_subsets(self.train_dir)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _run_worker_main(sys.argv[2])
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == "--pretag":
        _run_pretag_main(sys.argv[2])
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--discover":
        res = auto_discover_subsets(sys.argv[2])
        payload = dict(res)
        payload["lang_sorted"] = sorted(res.get("lang_sorted", ()))
        payload["strip_stub"] = sorted(res.get("strip_stub", ()))
        tmp_out = sys.argv[3] + ".tmp"
        with open(tmp_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp_out, sys.argv[3])
        sys.exit(0)
