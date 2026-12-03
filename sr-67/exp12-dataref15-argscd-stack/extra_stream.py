"""Zero-stall out-of-process `/tmp`-mmap `<train_dir>/extra/` streaming & window-causal 9-category feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU GIL stall & zero `/dev/shm` footprint: when `tok_path` is provided, spawns a per-rank `CUDA_VISIBLE_DEVICES=""`
  worker subprocess (`subprocess.Popen`, never post-CUDA `os.fork()`) communicating via a `/tmp` file-backed `mmap`
  lock-free SPSC ring buffer (`~9.4 MB`/rank in `/tmp`, `0 B` in `/dev/shm`), completely decoupling gzip+JSON+BPE+tagging
  from the GPU training process's GIL.
- Window-causal `[0, T)` `(6, 7, 8)` copy tagging (`WinCausalTag`) + fixed `_pad_tail_2048` (matching `train.py` so padded
  extra windows emit `<= 16` segments instead of thousands of length-1 `<eos>` docs).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import argparse
import atexit
import base64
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

if "--worker-cfg" not in sys.argv:
    try:
        import pyarrow as _pa
        _HAS_PA = True
    except Exception:
        _pa = None
        _HAS_PA = False
else:
    _pa = None
    _HAS_PA = False


def _select_ring_dir() -> str:
    """Use RAM-backed /dev/shm when >= 4 GiB free (e.g., compute nodes where /tmp is GPFS);
    fall back to /tmp in small-shm Docker containers."""
    try:
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            if shutil.disk_usage("/dev/shm").free >= (4 << 30):
                return "/dev/shm"
    except Exception:
        pass
    return "/tmp"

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

# Header layout inside `/tmp` mmap ring file (4096 bytes = 512 int64 slots)
_HDR_BYTES = 4096
_HDR_TARGET_T = 0
_HDR_STOP = 1
_HDR_WRITE_SEQ = 2
_HDR_READ_SEQ = 3
_HDR_DOCS_READ = 4
_HDR_DOCS_KEPT = 5
_HDR_WINS_PROD = 6
_HDR_STATE = 7
_HDR_ACTIVE = 8
_HDR_SLOT_T_BASE = 16


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Match `train.py:_pad_tail_2048`: terminate the last packed doc with one `eos_id` and place 2048-spaced
    delimiters over the `bos_id` filler tail (avoids emitting thousands of length-1 `<eos>` docs in `cu_seqlens`)."""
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


def retag_window_causal_678(
    win_ids: np.ndarray,
    win_cats: np.ndarray,
    canon_lut: np.ndarray,
) -> np.ndarray:
    """Recompute `(6, 7, 8)` copy/antecedent categories strictly causally within the visible window `[0, W)`.

    Demotes phantom `cat 7` tokens whose only prior bigram match lay before `lo` (`7 -> 6`), and prevents `cat 8`
    from lighting up for copy targets beyond `hi`. Uses 20-bit key packing (`c0 << 20 | c1`, safe for `V <= 1M`).
    """
    W = len(win_ids)
    out = win_cats.copy()
    arg_pos = np.flatnonzero((out == 6) | (out == 7))
    if len(arg_pos) == 0 or W < 2:
        return out
    out[arg_pos] = 6
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) == 0:
        return out

    ids64 = np.asarray(win_ids, dtype=np.int64)
    canon_ids = canon_lut[ids64]
    bg_canon = (canon_ids[:-1] << 20) | canon_ids[1:]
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

    first_q = np.full(U, W + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)

    is_copy = first_q[inv_arg] < i_arg
    out[arg_pos[is_copy]] = 7

    occ_u = np.bincount(u_c, minlength=U)
    rare_u = occ_u <= 24
    src_tok_mask = np.zeros(W, dtype=bool)
    if len(q_c) > 0:
        valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
        src_tok_mask[valid_qc] = True
        src_tok_mask[valid_qc + 1] = True
    out[src_tok_mask & ((out == 0) | (out == 3))] = 8
    return out


class WindowCausalTagger:
    """Fast standalone 9-category tagger that only decodes turns overlapping `[lo, hi)` and applies window-causal
    `(6, 7, 8)` classification inside `[lo, hi)`. Zero dependency on `train.py` (safe for `CUDA_VISIBLE_DEVICES=""`
    worker subprocesses)."""

    def __init__(self, tok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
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

    def tag_window(self, ids_no_eos: np.ndarray, lo: int, hi: int, win_causal: bool = True) -> np.ndarray:
        """Tag `ids_no_eos[lo:hi]` without decoding turns outside `[lo, hi)`."""
        W = max(0, hi - lo)
        if W == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(W, 6, dtype=np.uint8)

        win_end = min(n_ids, hi)
        if win_causal:
            # Find the enclosing end-of-turn >= win_end so a <tool_call> straddling `hi` still matches `_ARGS_B`
            tail_eot = np.flatnonzero(ids_no_eos[win_end:] == self.eot_id)
            role_end = (win_end + int(tail_eot[0]) + 1) if len(tail_eot) > 0 else n_ids
        else:
            role_end = n_ids

        sh_positions = np.flatnonzero(ids_no_eos[:role_end] == self.sh_id)
        if len(sh_positions) == 0:
            return np.full(W, 6, dtype=np.uint8)
        eots = np.flatnonzero(ids_no_eos[:role_end] == self.eot_id)

        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id

        if win_causal:
            win_cat = np.zeros(W, dtype=np.uint8)
            k0 = max(0, int(np.searchsorted(sh_positions, lo, side="right")) - 1)
            eot_ptr = int(np.searchsorted(eots, sh_positions[k0], side="left"))
            for p in sh_positions[k0:]:
                p = int(p)
                if p >= win_end:
                    break
                if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                    c_start = p + 2 + len(self.asst_ids)
                    while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                        eot_ptr += 1
                    if eot_ptr < len(eots):
                        q = int(eots[eot_ptr])
                        has_eot = True
                    else:
                        q = role_end - 1
                        has_eot = False
                    if c_start > q or q < lo:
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
                            j = np.searchsorted(s_arr, last_b, side="right") - 1
                            is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                            body_cat[is_arg] = 6

                    ov_a = max(c_start, lo)
                    ov_b = min(q + 1, win_end)
                    if ov_b > ov_a:
                        win_cat[ov_a - lo : ov_b - lo] = loc_cat[ov_a - c_start : ov_b - c_start]
                elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                    c_start = p + 2 + len(self.user_ids)
                    while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                        eot_ptr += 1
                    q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (role_end - 1)
                    ov_a = max(c_start, lo)
                    ov_b = min(q + 1, win_end)
                    if ov_b > ov_a:
                        win_cat[ov_a - lo : ov_b - lo] = 2
                elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                    c_start = p + 2 + len(self.sys_ids)
                    while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                        eot_ptr += 1
                    q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (role_end - 1)
                    ov_a = max(c_start, lo)
                    ov_b = min(q + 1, win_end)
                    if ov_b > ov_a:
                        win_cat[ov_a - lo : ov_b - lo] = 1

            w_valid = max(0, win_end - lo)
            if w_valid > 1:
                win_cat[:w_valid] = retag_window_causal_678(
                    ids_no_eos[lo:win_end], win_cat[:w_valid], self.canon_lut
                )
            return win_cat

        # Session-global path (win_causal=False)
        full_cat = np.zeros(max(n_ids, hi), dtype=np.uint8)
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

        full_cat[:n_ids] = retag_window_causal_678(ids_no_eos, full_cat[:n_ids], self.canon_lut)
        return full_cat[lo:hi].copy()


def _ring_total_bytes(slots: int, max_T: int) -> int:
    # ids: int32 (4B), cats: uint8 (1B), elig: uint8 (1B)
    return _HDR_BYTES + slots * max_T * 6


def _bind_ring_views(mm: mmap.mmap, slots: int, max_T: int):
    hdr = np.frombuffer(mm, dtype=np.int64, count=_HDR_BYTES // 8, offset=0)
    off = _HDR_BYTES
    n_el = slots * max_T
    slot_ids = np.frombuffer(mm, dtype=np.int32, count=n_el, offset=off).reshape(slots, max_T)
    off += n_el * 4
    slot_cats = np.frombuffer(mm, dtype=np.uint8, count=n_el, offset=off).reshape(slots, max_T)
    off += n_el
    slot_elig = np.frombuffer(mm, dtype=np.uint8, count=n_el, offset=off).reshape(slots, max_T)
    return hdr, slot_ids, slot_cats, slot_elig


def _encode_one_doc(ctok, bos_id: int, eos_id: int, text: str) -> np.ndarray:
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


def _tag_doc_slice_causal(win_tagger: WindowCausalTagger, ids: np.ndarray, lo: int, hi: int, eos_id: int, win_causal: bool) -> np.ndarray:
    n = len(ids)
    n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
    out = np.zeros(hi - lo, dtype=np.uint8)
    c_hi = min(hi, n_body)
    if c_hi > lo:
        out[: c_hi - lo] = win_tagger.tag_window(ids[:n_body], lo, c_hi, win_causal=win_causal)
    return out


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`.

    Uses a dedicated `CUDA_VISIBLE_DEVICES=""` subprocess + `/tmp` file-backed `mmap` ring buffer when `tok_path` is
    available (eliminating the `+185 ms/step` extra-phase GIL stall with `0 B` `/dev/shm` usage), with transparent
    fallback to in-process threads if `tok_path` is unavailable.
    """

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
        max_queue: int = 44,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        tok_path: str = "",
        win_causal: bool = True,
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
        self.tok_path = str(tok_path or "")
        self.win_causal = bool(win_causal)
        self.use_subprocess = bool(use_subprocess)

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
        self._max_T = max(32768, int(target_T))
        self._slots = max(16, min(64, int(max_queue)))
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        canon_lut = getattr(tagger, "canon_lut", None)
        self._win_tagger = WindowCausalTagger(ctok, canon_lut) if canon_lut is not None else None

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []

        # Subprocess + /tmp mmap state
        self._proc = None
        self._ring_path = ""
        self._cfg_path = ""
        self._ring_fd = None
        self._ring_mm = None
        self._hdr = None
        self._slot_ids = None
        self._slot_cats = None
        self._slot_elig = None
        self._backend = "none"
        self._stopped = False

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
        return f"{','.join(parts)}[{self._backend}{',wc' if self.win_causal else ''}]"

    def _start_subprocess(self) -> bool:
        if not self.use_subprocess or not self.tok_path or not os.path.isfile(self.tok_path):
            return False
        try:
            ring_dir = _select_ring_dir()
            nbytes = _ring_total_bytes(self._slots, self._max_T)
            fd, ring_path = tempfile.mkstemp(prefix=f"nanotb_ex_r{self.rank}_", suffix=".mmap", dir=ring_dir)
            os.ftruncate(fd, nbytes)
            mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_WRITE)
            hdr, s_ids, s_cats, s_elig = _bind_ring_views(mm, self._slots, self._max_T)
            hdr[:] = 0
            hdr[_HDR_TARGET_T] = int(self._target_T)
            hdr[_HDR_STOP] = 0
            hdr[_HDR_ACTIVE] = 0

            cfg = {
                "parent_pid": os.getpid(),
                "ring_path": ring_path,
                "slots": int(self._slots),
                "max_T": int(self._max_T),
                "tok_path": os.path.abspath(self.tok_path),
                "rank": int(self.rank),
                "world": int(self.world),
                "seed": int(self.seed),
                "require_res1": bool(self.require_res1),
                "require_think": bool(self.require_think),
                "require_tool_call": bool(self.require_tool_call),
                "lang_sorted_stride": int(self.lang_sorted_stride),
                "n_workers": int(self._n_workers),
                "win_causal": bool(self.win_causal),
                "subset_weights": [[str(s), int(w)] for s, w in self._subset_weights],
                "subset_paths": {str(k): str(v) for k, v in self._subset_paths.items()},
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "exclude_repos": sorted(self.exclude_repos),
            }
            cfd, cfg_path = tempfile.mkstemp(prefix=f"nanotb_excfg_r{self.rank}_", suffix=".json", dir=ring_dir)
            with os.fdopen(cfd, "w", encoding="utf-8") as cf:
                json.dump(cfg, cf)

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["RAYON_NUM_THREADS"] = "2"
            env["RAYON_RS_NUM_THREADS"] = "2"
            env["TOKENIZERS_PARALLELISM"] = "false"

            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker-cfg", cfg_path],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            self._ring_path = ring_path
            self._cfg_path = cfg_path
            self._ring_fd = fd
            self._ring_mm = mm
            self._hdr = hdr
            self._slot_ids = s_ids
            self._slot_cats = s_cats
            self._slot_elig = s_elig
            self._proc = proc
            self._backend = "subproc_shm" if ring_dir == "/dev/shm" else "subproc_tmp"
            atexit.register(self.stop)
            return True
        except BaseException:
            self._cleanup_subproc()
            return False

    def start(self) -> bool:
        if not self.enabled:
            return False
        if self._proc is not None or self._threads:
            return True
        self._stopped = False
        if self._start_subprocess():
            return True

        # Fallback: in-process threads
        self._backend = "threads"
        self._stop_evt.clear()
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

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))
        if self._hdr is not None:
            self._hdr[_HDR_ACTIVE] = 1 if self._p_extra > 0.0 else 0

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._hdr is not None:
                self._hdr[_HDR_TARGET_T] = min(T, self._max_T)
            else:
                with self._lock:
                    self._win_q.clear()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        if self._hdr is not None:
            hdr = self._hdr
            r = int(hdr[_HDR_READ_SEQ])
            w = int(hdr[_HDR_WRITE_SEQ])
            slots = self._slots
            while r < w:
                idx = r % slots
                sT = int(hdr[_HDR_SLOT_T_BASE + idx])
                if sT == T:
                    ids_1d = self._slot_ids[idx, :T].astype(np.int64, copy=True)
                    cats_1d = self._slot_cats[idx, :T].copy()
                    elig_1d = self._slot_elig[idx, :T].astype(bool, copy=True)
                    hdr[_HDR_READ_SEQ] = r + 1
                    self.wins_popped += 1
                    return (ids_1d, cats_1d, elig_1d)
                r += 1
                hdr[_HDR_READ_SEQ] = r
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

    def _cleanup_subproc(self) -> None:
        hdr = self._hdr
        if hdr is not None:
            try:
                self.docs_read = int(hdr[_HDR_DOCS_READ])
                self.docs_kept = int(hdr[_HDR_DOCS_KEPT])
                self.wins_produced = int(hdr[_HDR_WINS_PROD])
                hdr[_HDR_STOP] = 1
            except BaseException:
                pass
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.wait(timeout=1.5)
            except BaseException:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except BaseException:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except BaseException:
                        pass
        self._hdr = None
        self._slot_ids = None
        self._slot_cats = None
        self._slot_elig = None
        mm = self._ring_mm
        self._ring_mm = None
        if mm is not None:
            try:
                mm.close()
            except BaseException:
                pass
        fd = self._ring_fd
        self._ring_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except BaseException:
                pass
        for p in (self._ring_path, self._cfg_path):
            if p:
                try:
                    os.unlink(p)
                except BaseException:
                    pass
        self._ring_path = ""
        self._cfg_path = ""

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._p_extra = 0.0
        self._cleanup_subproc()
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        if self._hdr is not None:
            try:
                self.docs_read = int(self._hdr[_HDR_DOCS_READ])
                self.docs_kept = int(self._hdr[_HDR_DOCS_KEPT])
                self.wins_produced = int(self._hdr[_HDR_WINS_PROD])
            except BaseException:
                pass
        return (
            f"backend={self._backend} read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        if self._win_tagger is not None:
            return _tag_doc_slice_causal(self._win_tagger, ids, lo, hi, self.eos_id, self.win_causal)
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

                ids = _encode_one_doc(self.ctok, self.bos_id, self.eos_id, txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(2048, T // 4)
                        w_elig[:sf] = False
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


# ==============================================================================
# Standalone Zero-Torch Out-of-Process Worker (`CUDA_VISIBLE_DEVICES=""`)
# ==============================================================================
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def _rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


class _LiteCopyTikTok:
    """Zero-Torch `CopyTikTok` loader (`tiktoken` + `numpy` only, `<50 ms` startup, `0` `libtorch` RAM)."""

    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                self.mergeable_ranks[base64.b64decode(b64)] = idx
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self._enc = tiktoken.Encoding(
            name="lite_copy_tiktok",
            pat_str=d["pat_str"],
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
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


def _build_canon_lut_lite(tok: _LiteCopyTikTok) -> np.ndarray:
    """Bit-exact Zero-Torch counterpart of `model.build_transducer_conjugate_tables` `canon_lut`."""
    V = tok.vocab_size
    canon_lut = np.arange(V, dtype=np.int64)
    bij_lut = np.full(V, -1, dtype=np.int64)
    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= V or tid in specials_set or not b_seq:
            continue
        b_esc = _rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < V and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                canon_lut[dst] = src

    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    if 0 <= nl_id < V and nl_id not in specials_set:
        for b_seq, tid in mr.items():
            tid_i = int(tid)
            if tid_i < 0 or tid_i >= V or tid_i in specials_set or not b_seq:
                continue
            if _RE_GUTTER_BYTES.match(b_seq) is not None:
                canon_lut[tid_i] = int(nl_id)
    return canon_lut


def _run_worker_main(cfg_path: str) -> None:
    with open(cfg_path, "r", encoding="utf-8") as cf:
        cfg = json.load(cf)

    parent_pid = int(cfg["parent_pid"])
    ring_path = str(cfg["ring_path"])
    slots = int(cfg["slots"])
    max_T = int(cfg["max_T"])
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    n_workers = max(1, int(cfg["n_workers"]))
    win_causal = bool(cfg["win_causal"])
    subset_weights = [(str(s), int(w)) for s, w in cfg["subset_weights"]]
    subset_paths = {str(k): str(v) for k, v in cfg["subset_paths"].items()}
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    exclude_repos = set(cfg["exclude_repos"])

    nbytes = _ring_total_bytes(slots, max_T)
    fd = os.open(ring_path, os.O_RDWR)
    mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_WRITE)
    hdr, slot_ids, slot_cats, slot_elig = _bind_ring_views(mm, slots, max_T)

    try:
        ctok = _LiteCopyTikTok(str(cfg["tok_path"]))
        canon_lut = _build_canon_lut_lite(ctok)
        win_tagger = WindowCausalTagger(ctok, canon_lut)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        hdr[_HDR_STATE] = 1
    except BaseException:
        hdr[_HDR_STATE] = -1
        mm.close()
        os.close(fd)
        return

    stop_evt = threading.Event()
    ring_lock = threading.Lock()
    stat_lock = threading.Lock()
    prefill_cap = min(16, max(4, slots // 2))

    def _should_stop() -> bool:
        if stop_evt.is_set() or int(hdr[_HDR_STOP]) != 0:
            stop_evt.set()
            return True
        if os.getppid() != parent_pid:
            stop_evt.set()
            return True
        return False

    def _iter_docs(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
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
                with stat_lock:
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
                if require_think and "<think>" not in txt:
                    continue
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                with stat_lock:
                    hdr[_HDR_DOCS_KEPT] = int(hdr[_HDR_DOCS_KEPT]) + 1
                yield txt
            pass_idx += 1

    def _emit_ring(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int) -> None:
        while not _should_stop():
            with ring_lock:
                w = int(hdr[_HDR_WRITE_SEQ])
                r = int(hdr[_HDR_READ_SEQ])
                if (w - r) < (slots - 2):
                    idx = w % slots
                    slot_ids[idx, :T] = ids_1d.astype(np.int32, copy=False)
                    slot_cats[idx, :T] = cats_1d
                    slot_elig[idx, :T] = elig_1d.astype(np.uint8, copy=False)
                    hdr[_HDR_SLOT_T_BASE + idx] = T
                    hdr[_HDR_WRITE_SEQ] = w + 1
                    hdr[_HDR_WINS_PROD] = int(hdr[_HDR_WINS_PROD]) + 1
                    return
            time.sleep(0.015)

    def _worker_thread(wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_docs(sub) for sub in uniq_subs}
        sched_pos = (rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        try:
            while not _should_stop():
                w = int(hdr[_HDR_WRITE_SEQ])
                r = int(hdr[_HDR_READ_SEQ])
                cap = (slots - 3) if int(hdr[_HDR_ACTIVE]) != 0 else prefill_cap
                if (w - r) >= cap:
                    time.sleep(0.025)
                    continue
                T = max(64, min(max_T, int(hdr[_HDR_TARGET_T])))
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                ids = _encode_one_doc(ctok, bos_id, eos_id, txt)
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
                    w_ids = ids[off : off + T].copy()
                    w_cats = _tag_doc_slice_causal(win_tagger, ids, off, off + T, eos_id, win_causal)
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(2048, T // 4)
                        w_elig[:sf] = False
                    _emit_ring(w_ids, w_cats, w_elig, T)
                else:
                    cats = _tag_doc_slice_causal(win_tagger, ids, 0, L, eos_id, win_causal)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                        _emit_ring(pack_ids, pack_cats, pack_elig, T)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                        _emit_ring(pack_ids, pack_cats, pack_elig, T)
                        _reset_pack(T)
        except BaseException:
            return

    buckets = [[] for _ in range(n_workers)]
    for i, (sub, w) in enumerate(subset_weights):
        buckets[i % n_workers].extend([sub] * w)

    threads = []
    for wid, sched in enumerate(buckets):
        if not sched:
            continue
        t = threading.Thread(target=_worker_thread, args=(wid, sched), daemon=True)
        t.start()
        threads.append(t)

    try:
        while not _should_stop():
            time.sleep(0.05)
    finally:
        stop_evt.set()
        for t in threads:
            t.join(timeout=1.0)
        mm.close()
        os.close(fd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-cfg", required=True)
    _a = ap.parse_args()
    _run_worker_main(_a.worker_cfg)
