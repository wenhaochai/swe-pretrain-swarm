"""Zero-GIL OS-subprocess `<train_dir>/extra/` streaming, K=6 multi-bin packing & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory in parallel, selecting only schema-isomorphic subsets (matching
  `<think>` usage and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting
  stride flags, and empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention in the training rank (`DATA_TRACK.md` v2 fix): spawned `CUDA_VISIBLE_DEVICES=""`
  OS worker subprocesses (zero `torch`/`triton` imports, ~15ms startup) fill unlinked `/tmp` `mmap` SPSC ring
  buffers (`0 B` in `/dev/shm`, auto-freed by the kernel on exit/crash) using `K=6` Best-Fit Open-Bin packing
  and `train.py`-exact `_pad_tail_2048` (`<= 16` `cu_seqlens` segments instead of `10,000+` 1-token `<eos>` docs).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import mmap
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import time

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

_HDR_BYTES = 64  # int64[8]: [write_idx, read_idx, stop_flag, target_T, docs_read, docs_kept, wins_prod, gen]
_SLOT_META_BYTES = 16  # int64[2]: [slot_T, slot_gen]


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = None) -> None:
    """Match `train.py:_pad_tail_2048` (`bos_id` fill + sparse `eos_id` every 2048 tokens, zero 1-token `<eos>` flood)."""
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

    sub_names = sorted(os.listdir(extra_dir))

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
        if info["require_think"] and prim_think_rate > 0.0:
            if not any((b"<think>" in r or b"\\u003cthink" in r) for r in lines):
                return None
        if info["require_tool_call"] and prim_tc_rate > 0.0:
            if not any((b"<tool_call>" in r or b"\\u003ctool_call" in r) for r in lines):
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

    if len(sub_names) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(sub_names))) as pool:
            probed = list(pool.map(_probe_one_sub, sub_names))
        cands = [c for c in probed if c is not None]
    else:
        cands = [c for c in (_probe_one_sub(s) for s in sub_names) if c is not None]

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
    """Torch-free worker clone of `model.CopyTikTok` (~3ms init, bit-exact `encode_to_numpy`)."""

    def __init__(self, spec: dict):
        import tiktoken

        self.pat_str = spec["pat_str"]
        self.mergeable_ranks = spec["mergeable_ranks"]
        self.special_tokens = spec["special_tokens"]
        self.system_bodies = spec["system_bodies"]
        self.bos_id = int(spec["bos_id"])
        self.eos_id = int(spec["eos_id"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_lite",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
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
    """Torch-free worker clone of `train.ToolArgsTokenTagger` (`100%` bit-exact `tag_session_slice`)."""

    def __init__(self, spec: dict):
        self.enabled = bool(spec["enabled"])
        self.sh_id = spec["sh_id"]
        self.eh_id = spec["eh_id"]
        self.eot_id = spec["eot_id"]
        self.asst_ids = spec["asst_ids"]
        self.user_ids = spec["user_ids"]
        self.sys_ids = spec["sys_ids"]
        self.pb = spec["pb"]
        self.pb_lens = spec["pb_lens"]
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


def _slot_views(mm: mmap.mmap, slot_idx: int, max_T: int):
    slot_bytes = _SLOT_META_BYTES + max_T * 6
    off0 = _HDR_BYTES + slot_idx * slot_bytes
    meta = np.ndarray((2,), dtype=np.int64, buffer=mm, offset=off0)
    off_ids = off0 + _SLOT_META_BYTES
    ids = np.ndarray((max_T,), dtype=np.int32, buffer=mm, offset=off_ids)
    off_cats = off_ids + max_T * 4
    cats = np.ndarray((max_T,), dtype=np.uint8, buffer=mm, offset=off_cats)
    off_elig = off_cats + max_T
    elig = np.ndarray((max_T,), dtype=np.uint8, buffer=mm, offset=off_elig)
    return meta, ids, cats, elig


def _run_shm_worker_main() -> None:
    """Isolated zero-Torch OS worker subprocess filling an unlinked `/tmp` SPSC mmap ring buffer."""
    mm_fd = int(sys.argv[2])
    mm_size = int(sys.argv[3])
    cap = int(sys.argv[4])
    cfg_fd = int(sys.argv[5])
    cfg_len = int(sys.argv[6])
    wid = int(sys.argv[7])
    buf_parts = []
    off_r = 0
    while off_r < cfg_len:
        chunk = os.pread(cfg_fd, cfg_len - off_r, off_r)
        if not chunk:
            break
        buf_parts.append(chunk)
        off_r += len(chunk)
    os.close(cfg_fd)
    payload = pickle.loads(b"".join(buf_parts))

    max_T = int(payload["max_T"])
    parent_pid = int(payload["parent_pid"])
    rank = int(payload["rank"])
    world = int(payload["world"])
    sched = list(payload["buckets"][wid])
    subset_paths = dict(payload["subset_paths"])
    lang_sorted_subs = set(payload["lang_sorted_subs"])
    strip_stub_subs = set(payload["strip_stub_subs"])
    lang_sorted_stride = int(payload["lang_sorted_stride"])
    require_res1 = bool(payload["require_res1"])
    require_think = bool(payload["require_think"])
    require_tc = bool(payload["require_tool_call"])
    exclude_repos = set(payload["exclude_repos"])
    n_open_bins = int(payload.get("n_open_bins", 6))

    ctok = _LiteCopyTikTok(payload["tok_spec"])
    tagger = _LiteTagger(payload["tag_spec"])
    bos_id = ctok.bos_id
    eos_id = ctok.eos_id

    mm = mmap.mmap(mm_fd, mm_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    os.close(mm_fd)
    hdr = np.ndarray((8,), dtype=np.int64, buffer=mm, offset=0)
    slots = [_slot_views(mm, s, max_T) for s in range(cap)]

    def _alive() -> bool:
        return int(hdr[2]) == 0 and os.getppid() == parent_pid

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

    def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while _alive():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if not _alive():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                hdr[4] += 1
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
                hdr[5] += 1
                yield txt
            pass_idx += 1

    def _push_slot(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_u8: np.ndarray, T_cur: int, gen_cur: int) -> bool:
        while _alive():
            w_idx = int(hdr[0])
            r_idx = int(hdr[1])
            if (w_idx - r_idx) < cap:
                meta, s_ids, s_cats, s_elig = slots[w_idx % cap]
                s_ids[:T_cur] = ids_1d[:T_cur]
                s_cats[:T_cur] = cats_1d[:T_cur]
                s_elig[:T_cur] = elig_u8[:T_cur]
                meta[0] = T_cur
                meta[1] = gen_cur
                hdr[6] += 1
                hdr[0] = w_idx + 1
                return True
            time.sleep(0.010)
        return False

    def _new_bin(T_cur: int) -> dict:
        return {
            "ids": np.full(T_cur, bos_id, dtype=np.int32),
            "cats": np.zeros(T_cur, dtype=np.uint8),
            "elig": np.zeros(T_cur, dtype=np.uint8),
            "pos": 0,
        }

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    open_bins = []
    pack_T = 0
    pack_gen = -1
    doc_seq = wid * 1000003

    try:
        while _alive():
            if (int(hdr[0]) - int(hdr[1])) >= cap:
                time.sleep(0.010)
                continue
            T = min(max_T, max(64, int(hdr[3])))
            gen = int(hdr[7])
            if T != pack_T or gen != pack_gen:
                open_bins.clear()
                pack_T = T
                pack_gen = gen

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
                    off = int(phase * (L - T))
                w_ids = ids[off : off + T].astype(np.int32, copy=True)
                w_cats = _tag_doc_slice(ids, off, off + T)
                w_elig = np.ones(T, dtype=np.uint8)
                if off > 0:
                    sf = min(2048, T // 4)
                    w_elig[:sf] = 0
                if not _push_slot(w_ids, w_cats, w_elig, T, gen):
                    break
            else:
                cats = _tag_doc_slice(ids, 0, L)
                ids_i32 = ids.astype(np.int32, copy=False)
                best_i = -1
                best_fill = -1
                for bi, b in enumerate(open_bins):
                    cand_fill = b["pos"] + L
                    if cand_fill <= T and cand_fill > best_fill:
                        best_fill = cand_fill
                        best_i = bi
                if best_i >= 0:
                    b = open_bins[best_i]
                    p0 = b["pos"]
                    b["ids"][p0 : p0 + L] = ids_i32
                    b["cats"][p0 : p0 + L] = cats
                    b["elig"][p0 : p0 + L] = 1
                    b["pos"] = p0 + L
                    if T - b["pos"] < 96:
                        _pad_tail_2048(b["ids"], b["pos"], T, eos_id, bos_id)
                        open_bins.pop(best_i)
                        if not _push_slot(b["ids"], b["cats"], b["elig"], T, gen):
                            break
                elif len(open_bins) < n_open_bins:
                    b = _new_bin(T)
                    b["ids"][:L] = ids_i32
                    b["cats"][:L] = cats
                    b["elig"][:L] = 1
                    b["pos"] = L
                    if T - L < 96:
                        _pad_tail_2048(b["ids"], L, T, eos_id, bos_id)
                        if not _push_slot(b["ids"], b["cats"], b["elig"], T, gen):
                            break
                    else:
                        open_bins.append(b)
                else:
                    full_i = max(range(len(open_bins)), key=lambda idx: open_bins[idx]["pos"])
                    b = open_bins[full_i]
                    _pad_tail_2048(b["ids"], b["pos"], T, eos_id, bos_id)
                    if not _push_slot(b["ids"], b["cats"], b["elig"], T, gen):
                        break
                    b["ids"][:] = bos_id
                    b["cats"][:] = 0
                    b["elig"][:] = 0
                    b["ids"][:L] = ids_i32
                    b["cats"][:L] = cats
                    b["elig"][:L] = 1
                    b["pos"] = L
                    if T - L < 96:
                        _pad_tail_2048(b["ids"], L, T, eos_id, bos_id)
                        open_bins.pop(full_i)
                        if not _push_slot(b["ids"], b["cats"], b["elig"], T, gen):
                            break
    finally:
        mm.close()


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
        self._max_T = max(65536, int(target_T))
        self._max_queue = max(12, int(max_queue))
        self._gen = 0
        self._rr = 0
        # Stateless SplitMix64 counter fallback + exact per-slot lockstep across all DDP ranks
        self._coin_seq = 0
        self._rng = np.random.default_rng(self.seed + 7919)

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

        self._can_shm_subproc = bool(
            hasattr(ctok, "mergeable_ranks")
            and hasattr(ctok, "pat_str")
            and hasattr(tagger, "canon_lut")
            and hasattr(tagger, "pb")
        )
        self._workers = []  # list of dicts: {proc, tmpf, mm, hdr, slots, cap}
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._threads = []
        atexit.register(self.stop)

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
        if not self.enabled or self._workers or self._threads:
            return self.enabled
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._can_shm_subproc:
            tok_spec = {
                "pat_str": self.ctok.pat_str,
                "mergeable_ranks": self.ctok.mergeable_ranks,
                "special_tokens": self.ctok.special_tokens,
                "system_bodies": getattr(self.ctok, "system_bodies", {}),
                "bos_id": self.bos_id,
                "eos_id": self.eos_id,
            }
            tag_spec = {
                "enabled": bool(self.tagger.enabled),
                "sh_id": self.tagger.sh_id,
                "eh_id": self.tagger.eh_id,
                "eot_id": self.tagger.eot_id,
                "asst_ids": list(self.tagger.asst_ids),
                "user_ids": list(self.tagger.user_ids),
                "sys_ids": list(self.tagger.sys_ids),
                "pb": self.tagger.pb,
                "pb_lens": self.tagger.pb_lens,
                "canon_lut": self.tagger.canon_lut,
            }
            cap_per_w = max(8, (self._max_queue + self._n_workers - 1) // self._n_workers)
            slot_bytes = _SLOT_META_BYTES + self._max_T * 6
            mm_size = _HDR_BYTES + cap_per_w * slot_bytes
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            script_path = os.path.abspath(__file__)

            common_payload = {
                "max_T": self._max_T,
                "parent_pid": os.getpid(),
                "rank": self.rank,
                "world": self.world,
                "buckets": buckets,
                "subset_paths": self._subset_paths,
                "lang_sorted_subs": self._lang_sorted_subs,
                "strip_stub_subs": self._strip_stub_subs,
                "lang_sorted_stride": self.lang_sorted_stride,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "exclude_repos": self.exclude_repos,
                "n_open_bins": 6,
                "tok_spec": tok_spec,
                "tag_spec": tag_spec,
            }
            cfg_bytes = pickle.dumps(common_payload, protocol=pickle.HIGHEST_PROTOCOL)
            with tempfile.TemporaryFile(dir="/tmp", prefix=f"es_cfg_r{self.rank}_") as cfg_f:
                cfg_f.write(cfg_bytes)
                cfg_f.flush()
                cfg_fd = cfg_f.fileno()
                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    tmpf = tempfile.TemporaryFile(dir="/tmp", prefix=f"es_r{self.rank}_w{wid}_")
                    tmpf.truncate(mm_size)
                    fd = tmpf.fileno()
                    mm = mmap.mmap(fd, mm_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                    hdr = np.ndarray((8,), dtype=np.int64, buffer=mm, offset=0)
                    hdr[:] = 0
                    hdr[3] = self._target_T
                    hdr[7] = self._gen
                    slots = [_slot_views(mm, s, self._max_T) for s in range(cap_per_w)]

                    proc = subprocess.Popen(
                        [
                            sys.executable, "-u", script_path, "--shm-worker",
                            str(fd), str(mm_size), str(cap_per_w), str(cfg_fd), str(len(cfg_bytes)), str(wid),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=None,
                        pass_fds=(fd, cfg_fd),
                        env=env,
                    )
                    self._workers.append({
                        "proc": proc,
                        "tmpf": tmpf,
                        "mm": mm,
                        "hdr": hdr,
                        "slots": slots,
                        "cap": cap_per_w,
                    })
            return True

        self._stop_evt.clear()
        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            t = threading.Thread(
                target=self._thread_fallback_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            self._gen += 1
            for w in self._workers:
                hdr = w["hdr"]
                hdr[3] = min(self._max_T, T)
                hdr[7] = self._gen
                hdr[1] = int(hdr[0])
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self, slot_seq=None) -> bool:
        if slot_seq is None:
            seq = self._coin_seq
            self._coin_seq = seq + 1
        else:
            seq = int(slot_seq)
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        z = ((self.seed + 7919) ^ ((seq + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z * 5.421010862427522e-20) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking Zero-GIL pop of `(ids_1d, cats_1d, elig_1d)` of exact length `T`."""
        T = int(T)
        if self._workers:
            nw = len(self._workers)
            start_rr = self._rr
            self._rr = (start_rr + 1) % nw
            for k in range(nw):
                w = self._workers[(start_rr + k) % nw]
                hdr = w["hdr"]
                slots = w["slots"]
                cap = w["cap"]
                r_idx = int(hdr[1])
                w_idx = int(hdr[0])
                while r_idx < w_idx:
                    meta, s_ids, s_cats, s_elig = slots[r_idx % cap]
                    s_T = int(meta[0])
                    s_gen = int(meta[1])
                    if s_T == T and s_gen == self._gen:
                        ids_out = s_ids[:T].astype(np.int64)
                        cats_out = s_cats[:T].copy()
                        elig_out = s_elig[:T].astype(bool)
                        hdr[1] = r_idx + 1
                        self.wins_popped += 1
                        return (ids_out, cats_out, elig_out)
                    r_idx += 1
                    hdr[1] = r_idx
            self.wins_missed += 1
            return None

        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def _sync_worker_telemetry(self) -> None:
        if self._workers:
            self.docs_read = sum(int(w["hdr"][4]) for w in self._workers)
            self.docs_kept = sum(int(w["hdr"][5]) for w in self._workers)
            self.wins_produced = sum(int(w["hdr"][6]) for w in self._workers)

    def stop(self) -> None:
        self._p_extra = 0.0
        if self._workers:
            self._sync_worker_telemetry()
            for w in self._workers:
                try:
                    w["hdr"][2] = 1
                except Exception:
                    pass
            t_dead = time.perf_counter() + 0.6
            for w in self._workers:
                proc = w["proc"]
                rem = max(0.01, t_dead - time.perf_counter())
                try:
                    proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
                try:
                    w["mm"].close()
                except Exception:
                    pass
                try:
                    w["tmpf"].close()
                except Exception:
                    pass
            self._workers = []
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads = []

    def stats_str(self) -> str:
        self._sync_worker_telemetry()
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

    def _iter_subset_docs_fb(self, sub: str):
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

    def _thread_fallback_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs_fb(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = pack_cats = pack_elig = None
        pack_pos = pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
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
                    off = 0 if L == T else int((((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0) * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        w_elig[: min(2048, T // 4)] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id, self.bos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 96:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id, self.bos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--shm-worker":
        _run_shm_worker_main()
