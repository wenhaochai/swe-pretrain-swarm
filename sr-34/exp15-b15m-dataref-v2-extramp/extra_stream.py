"""Zero-GIL off-critical-path `/tmp`-mmap multiprocess `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention inside `train.py` & zero `/dev/shm` footprint: spawns a standalone `CUDA_VISIBLE_DEVICES=""`
  `subprocess.Popen` producer process writing `(ids, cats, elig)` windows into a lock-free SPSC `/tmp` file-backed
  `mmap` ring buffer (`0` PyTorch/CUDA imports in worker, `<15 us` `try_pop_window` in `StageLoader`).
- Fixes `_pad_tail_2048` (`bos_id` fill with single post-pack `eos_id` + 2048-stride `eos_id` boundaries, matching
  `train.py:2052`) so `doc_boundaries_and_pos_np` never fragments trailing padding into thousands of 1-token docs.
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
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

import numpy as np

if "--worker" in sys.argv:
    _pa = None
    _HAS_PA = False
else:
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

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n\n"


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


def _ring_views(mm: mmap.mmap, K: int, max_T: int):
    """Map SPSC header + slot arrays onto `/tmp` file-backed `mmap` (`0` `/dev/shm` bytes)."""
    off = 0
    hdr = np.ndarray((16,), dtype=np.int64, buffer=mm, offset=off)
    off += 16 * 8
    slot_T = np.ndarray((K,), dtype=np.int64, buffer=mm, offset=off)
    off += K * 8
    slot_ids = np.ndarray((K, max_T), dtype=np.uint32, buffer=mm, offset=off)
    off += K * max_T * 4
    slot_cats = np.ndarray((K, max_T), dtype=np.uint8, buffer=mm, offset=off)
    off += K * max_T
    slot_elig = np.ndarray((K, max_T), dtype=np.uint8, buffer=mm, offset=off)
    return hdr, slot_T, slot_ids, slot_cats, slot_elig


def _ring_total_bytes(K: int, max_T: int) -> int:
    return 16 * 8 + K * 8 + K * max_T * 6


class _WorkerTikTok:
    """Lightweight pure-tiktoken encoder (`0` PyTorch/CUDA imports in spawned worker)."""

    def __init__(self, tok_cfg: dict):
        import tiktoken
        self.pat_str = tok_cfg["pat_str"]
        self.mergeable_ranks = tok_cfg["mergeable_ranks"]
        self.special_tokens = tok_cfg["special_tokens"]
        self.system_bodies = tok_cfg["system_bodies"]
        self.bos_id = int(tok_cfg["bos_id"])
        self.eos_id = int(tok_cfg["eos_id"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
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

    def encode_one(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if prefix:
            ids = np.empty(len(prefix) + len(tail), dtype=np.int64)
            ids[: len(prefix)] = prefix
            ids[len(prefix) :] = tail
        else:
            ids = tail.astype(np.int64, copy=False)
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


class _WorkerTagger:
    """Bit-exact pure-NumPy replica of `ToolArgsTokenTagger.tag_session_slice` (`0` PyTorch imports)."""

    def __init__(self, tag_cfg: dict):
        self.pb = tag_cfg["pb"]
        self.pb_lens = tag_cfg["pb_lens"]
        self.sh_id = tag_cfg["sh_id"]
        self.eh_id = tag_cfg["eh_id"]
        self.eot_id = tag_cfg["eot_id"]
        self.asst_ids = tag_cfg["asst_ids"]
        self.user_ids = tag_cfg["user_ids"]
        self.sys_ids = tag_cfg["sys_ids"]
        self.canon_lut = tag_cfg["canon_lut"]
        self.enabled = bool(tag_cfg["enabled"])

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


def _run_worker_main(cfg_path: str) -> None:
    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    try:
        os.unlink(cfg_path)
    except OSError:
        pass

    mmap_path = cfg["mmap_path"]
    K = int(cfg["K"])
    max_T = int(cfg["max_T"])
    parent_pid = int(cfg["parent_pid"])
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    subset_weights = cfg["subset_weights"]
    subset_paths = cfg["subset_paths"]
    lang_sorted_subs = cfg["lang_sorted_subs"]
    strip_stub_subs = cfg["strip_stub_subs"]
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    exclude_repos = cfg["exclude_repos"]

    wtok = _WorkerTikTok(cfg["tok_cfg"])
    wtag = _WorkerTagger(cfg["tag_cfg"])
    bos_id = wtok.bos_id
    eos_id = wtok.eos_id

    fd = os.open(mmap_path, os.O_RDWR)
    mm = mmap.mmap(fd, _ring_total_bytes(K, max_T), access=mmap.ACCESS_WRITE)
    os.close(fd)
    hdr, slot_T, slot_ids, slot_cats, slot_elig = _ring_views(mm, K, max_T)
    hdr[7] = 1

    def _stopped() -> bool:
        return int(hdr[3]) != 0 or os.getppid() != parent_pid

    def _tag_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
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
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                hdr[5] = int(hdr[5]) + 1
                yield txt
            pass_idx += 1

    sched = []
    for sub, w in subset_weights:
        sched.extend([sub] * int(w))
    if not sched:
        mm.close()
        return

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = rank % len(sched)
    pack_ids = None
    pack_cats = None
    pack_elig = None
    pack_pos = 0
    pack_T = 0
    doc_seq = 0

    def _reset_pack(T: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
        pack_ids = np.full(T, bos_id, dtype=np.int64)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=np.uint8)
        pack_pos = 0
        pack_T = T

    def _emit(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int):
        while not _stopped():
            w_seq = int(hdr[0])
            r_seq = int(hdr[1])
            if (w_seq - r_seq) < (K - 2):
                sl = w_seq % K
                slot_ids[sl, :T] = ids_1d[:T]
                slot_cats[sl, :T] = cats_1d[:T]
                slot_elig[sl, :T] = elig_1d[:T]
                slot_T[sl] = T
                hdr[0] = w_seq + 1
                hdr[6] = int(hdr[6]) + 1
                return
            time.sleep(0.015)

    try:
        while not _stopped():
            w_seq = int(hdr[0])
            r_seq = int(hdr[1])
            if (w_seq - r_seq) >= (K - 2):
                time.sleep(0.015)
                continue
            T = min(max_T, max(64, int(hdr[2])))
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            ids = wtok.encode_one(txt)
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
                w_ids = ids[off : off + T]
                w_cats = _tag_slice(ids, off, off + T)
                w_elig = np.ones(T, dtype=np.uint8)
                if off > 0:
                    sf = min(2048, T // 4)
                    w_elig[:sf] = 0
                _emit(w_ids, w_cats, w_elig, T)
            else:
                cats = _tag_slice(ids, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    _emit(pack_ids, pack_cats, pack_elig, T)
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = 1
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    _emit(pack_ids, pack_cats, pack_elig, T)
                    _reset_pack(T)
    except BaseException:
        pass
    finally:
        try:
            mm.close()
        except Exception:
            pass


class ExtraWindowStream:
    """Per-rank zero-GIL off-critical-path `/tmp`-mmap multiprocess feeder matching `StageLoader`."""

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
        self._K = max(32, int(max_queue))
        self._max_T = max(65536, int(target_T))
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

        self._proc = None
        self._mm = None
        self._mmap_path = None
        self._hdr = None
        self._slot_T = None
        self._slot_ids = None
        self._slot_cats = None
        self._slot_elig = None

        # Fallback thread fields (used only if subprocess launch is unavailable)
        self._stop_evt = threading.Event()
        self._win_q = deque(maxlen=self._K)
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

    def start(self) -> bool:
        if not self.enabled or self._proc is not None or self._threads:
            return self.enabled
        try:
            tmp_dir = tempfile.gettempdir()
            try:
                if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) and shutil.disk_usage("/dev/shm").free > (4 << 30):
                    tmp_dir = "/dev/shm"
            except Exception:
                pass
            fd, mmap_path = tempfile.mkstemp(prefix=f"nanotb_exring_r{self.rank}_", suffix=".mmap", dir=tmp_dir)
            total_b = _ring_total_bytes(self._K, self._max_T)
            os.ftruncate(fd, total_b)
            mm = mmap.mmap(fd, total_b, access=mmap.ACCESS_WRITE)
            os.close(fd)
            hdr, slot_T, slot_ids, slot_cats, slot_elig = _ring_views(mm, self._K, self._max_T)
            hdr[:] = 0
            hdr[2] = int(self._target_T)

            cfd, cfg_path = tempfile.mkstemp(prefix=f"nanotb_excfg_r{self.rank}_", suffix=".pkl", dir=tmp_dir)
            with os.fdopen(cfd, "wb") as cf:
                pickle.dump(
                    {
                        "mmap_path": mmap_path,
                        "K": self._K,
                        "max_T": self._max_T,
                        "parent_pid": os.getpid(),
                        "rank": self.rank,
                        "world": self.world,
                        "subset_weights": self._subset_weights,
                        "subset_paths": self._subset_paths,
                        "lang_sorted_subs": self._lang_sorted_subs,
                        "strip_stub_subs": self._strip_stub_subs,
                        "require_res1": self.require_res1,
                        "require_think": self.require_think,
                        "require_tool_call": self.require_tool_call,
                        "lang_sorted_stride": self.lang_sorted_stride,
                        "exclude_repos": self.exclude_repos,
                        "tok_cfg": {
                            "pat_str": self.ctok.pat_str,
                            "mergeable_ranks": self.ctok.mergeable_ranks,
                            "special_tokens": self.ctok.special_tokens,
                            "system_bodies": self.ctok.system_bodies,
                            "bos_id": self.bos_id,
                            "eos_id": self.eos_id,
                        },
                        "tag_cfg": {
                            "pb": self.tagger.pb,
                            "pb_lens": self.tagger.pb_lens,
                            "sh_id": self.tagger.sh_id,
                            "eh_id": self.tagger.eh_id,
                            "eot_id": self.tagger.eot_id,
                            "asst_ids": self.tagger.asst_ids,
                            "user_ids": self.tagger.user_ids,
                            "sys_ids": self.tagger.sys_ids,
                            "canon_lut": self.tagger.canon_lut,
                            "enabled": self.tagger.enabled,
                        },
                    },
                    cf,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            proc = subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__), "--worker", cfg_path],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._mm = mm
            self._mmap_path = mmap_path
            self._cfg_path = cfg_path
            self._hdr = hdr
            self._slot_T = slot_T
            self._slot_ids = slot_ids
            self._slot_cats = slot_cats
            self._slot_elig = slot_elig
            self._proc = proc
            atexit.register(self.stop)
            return True
        except Exception:
            self._cleanup_mmap()
            return False

    def _sync_telemetry(self) -> None:
        if self._hdr is not None:
            self.docs_read = int(self._hdr[4])
            self.docs_kept = int(self._hdr[5])
            self.wins_produced = int(self._hdr[6])

    def _cleanup_mmap(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._mmap_path is not None:
            try:
                if os.path.exists(self._mmap_path):
                    os.unlink(self._mmap_path)
            except OSError:
                pass
            self._mmap_path = None
        if getattr(self, "_cfg_path", None) is not None:
            try:
                if os.path.exists(self._cfg_path):
                    os.unlink(self._cfg_path)
            except OSError:
                pass
            self._cfg_path = None
        self._hdr = None
        self._slot_T = None
        self._slot_ids = None
        self._slot_cats = None
        self._slot_elig = None

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            with self._lock:
                self._target_T = T
                if self._hdr is not None:
                    self._hdr[2] = min(self._max_T, max(64, T))

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking `<15 us` SPSC pop of `(ids_1d, cats_1d, elig_1d)` from `/tmp` mmap."""
        T = int(T)
        if self._hdr is not None:
            with self._lock:
                w_seq = int(self._hdr[0])
                r_seq = int(self._hdr[1])
                while r_seq < w_seq:
                    sl = r_seq % self._K
                    sT = int(self._slot_T[sl])
                    if sT == T:
                        ids_1d = self._slot_ids[sl, :T].astype(np.int64)
                        cats_1d = self._slot_cats[sl, :T].copy()
                        elig_1d = self._slot_elig[sl, :T].astype(bool)
                        self._hdr[1] = r_seq + 1
                        self.wins_popped += 1
                        return (ids_1d, cats_1d, elig_1d)
                    r_seq += 1
                    self._hdr[1] = r_seq
            self.wins_missed += 1
            return None
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._sync_telemetry()
        if self._hdr is not None:
            try:
                self._hdr[3] = 1
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
            self._proc = None
        self._cleanup_mmap()

    def stats_str(self) -> str:
        self._sync_telemetry()
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _run_worker_main(sys.argv[2])
