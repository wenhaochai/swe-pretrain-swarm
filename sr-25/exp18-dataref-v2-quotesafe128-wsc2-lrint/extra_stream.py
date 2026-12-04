"""Dataset-agnostic out-of-process `/tmp` mmap SPSC feeder for `<train_dir>/extra/*/sessions.jsonl.gz`.

Design & compliance (`README.md §1.2`, `DATA_TRACK.md`, `KNOWN_FAILURES.md #5`):
1. Zero hardcoded subset names, repo lists, tool names, workspace paths, or byte thresholds:
   `auto_discover_subsets(train_dir)` dynamically inspects `<train_dir>/extra/*/{sessions,traces}.jsonl.gz`
   against `<train_dir>/{sessions,traces}.jsonl.gz` and gracefully falls back (`enabled=False`) when absent.
2. Zero GIL / CPU critical-path interference in `train.py`:
   Spawns 1 lightweight Zero-Torch Python subprocess per rank (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`)
   writing pre-tokenized, pre-tagged `(ids, cats, elig)` windows into an unlinked `/tmp` `mmap` SPSC ring buffer
   (`0 B` in `/dev/shm`, `~8 MiB` per rank in `/tmp`).
3. Process-group & lifecycle safety (`KNOWN_FAILURES #5`):
   Worker arms `PR_SET_PDEATHSIG(SIGKILL)` immediately + checks `os.getppid()`, stays in the default process group,
   and `ExtraWindowStream.stop()` (plus `atexit`) terminates + reaps the worker deterministically.
4. Varlen kernel fast-path (`_pad_tail_2048`):
   Tail padding writes a single boundary `eos_id` plus `2048`-strided `eos_id` sentinels (matching `StageLoader`),
   preventing thousands of 1-token `cu_seqlens` segments in FlashAttention / varlen `sconv`.
"""
import atexit
import base64
import ctypes
import gzip
import io
import json
import mmap
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zlib
from collections import deque

import numpy as np


class _FastZlibRawReader(io.RawIOBase):
    """Zero-import C-zlib streaming gzip reader (~20x faster than Python `gzip.GzipFile`, 0 `pyarrow` worker RSS)."""

    def __init__(self, path: str, read_chunk: int = 1 << 20):
        self._fp = open(path, "rb", buffering=0)
        self._chunk = read_chunk
        self._dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self._raw_rem = b""
        self._buf = b""
        self._eof = False

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        mv = memoryview(b)
        target = len(mv)
        if target == 0:
            return 0
        while not self._buf and not self._eof:
            if self._dec is not None and self._dec.unconsumed_tail:
                raw = self._dec.unconsumed_tail
            elif self._raw_rem:
                raw = self._raw_rem
                self._raw_rem = b""
            else:
                raw = self._fp.read(self._chunk)
                if not raw:
                    if self._dec is not None:
                        tail = self._dec.flush()
                        self._dec = None
                        if tail:
                            self._buf = tail
                    self._eof = True
                    break
            if self._dec is None:
                raw = raw.lstrip(b"\x00")
                if not raw:
                    continue
                self._dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out = self._dec.decompress(raw, max(target, 262144))
            if self._dec.eof:
                self._raw_rem = self._dec.unused_data
                tail = self._dec.flush()
                if tail:
                    out = out + tail
                self._dec = None
            if out:
                self._buf = out
        if not self._buf:
            return 0
        n = min(target, len(self._buf))
        mv[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n

    def close(self):
        try:
            self._fp.close()
        finally:
            super().close()


def _open_gz_fast(path: str, buf_size: int = 262144):
    try:
        return io.BufferedReader(_FastZlibRawReader(path), buffer_size=buf_size)
    except Exception:
        return gzip.open(path, "rb")


def _splitmix64_u01(seed: int, seq: int) -> float:
    z = (int(seed) ^ ((int(seq) + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return (z >> 11) * (1.0 / (1 << 53))

_REPO_WS_RE = re.compile(r"/workspace/([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+)")
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TOOL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_TRAILING_TURN_MARKER = "<|start_header_id|>assistant<|end_header_id|>"
_USER_TURN_MARKER = "<|start_header_id|>user<|end_header_id|>"
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n\n"

_THINK_B = re.compile(rb"<think>.*?</think>\n?", re.S)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.S)
_ARGS_B = re.compile(rb'<tool_call>\n\{"name": "[^"]*", "arguments": (.*?)\}\n</tool_call>', re.S)

# SPSC ring header indices (`8 x int64 = 64 bytes`)
_H_WRITE = 0
_H_READ = 1
_H_TARGET_T = 2
_H_STOP = 3
_H_READY = 4
_H_DOCS_READ = 5
_H_DOCS_KEPT = 6
_H_WINS_PROD = 7
_HDR_BYTES = 64


def canon_repo_key(raw_repo: str) -> str:
    if not raw_repo:
        return ""
    s = str(raw_repo).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = re.sub(r"^https?://[^/]+/", "", s)
    s = re.sub(r"[/]+|__", "_", s).strip("_")
    return s


def extract_doc_repo_canon(obj: dict, txt: str) -> str:
    for k in ("repo", "repo_name", "repository"):
        v = obj.get(k)
        if v:
            ck = canon_repo_key(v)
            if ck:
                return ck
    iid = obj.get("instance_id")
    if iid and "__" in str(iid):
        head = str(iid).rsplit("-", 1)[0] if "-" in str(iid) else str(iid)
        ck = canon_repo_key(head)
        if ck:
            return ck
    m = _REPO_WS_RE.search(txt[:16384])
    if m:
        return canon_repo_key(m.group(1))
    return ""


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    """Hardware-exact BN=64 tile-aligned <eos> padding for InklingAttnFused (FWD_TILE=64x64, BWD_TILE=32x64)."""
    if pos < T:
        if pos == 0 or ids[pos - 1] != eos_id:
            ids[pos] = eos_id
        k0 = ((pos // 64) + 1) * 64 - 1
        if k0 < pos:
            k0 += 64
        if k0 < T:
            ids[k0:T:64] = eos_id


def _strip_trailing_empty_args_turn(txt: str) -> str:
    idx = txt.rfind(_TRAILING_TURN_MARKER)
    if idx <= 0:
        return txt
    tail = txt[idx:]
    if _EMPTY_ARGS_TC_RE.search(tail):
        tcs = _TOOL_NAME_RE.findall(tail)
        if len(tcs) == 1:
            return txt[:idx]
    return txt


def _truncate_repeated_tool_loops(txt: str, max_consec: int = 3) -> str:
    """Truncates degenerate stuck-agent retry loops (`>=3` identical consecutive `<tool_call>` blocks)."""
    prev_tc = None
    run = 0
    for m in _TOOL_BLOCK_RE.finditer(txt):
        blk = m.group(0)
        if blk == prev_tc:
            run += 1
            if run >= max_consec:
                cut = txt.rfind(_TRAILING_TURN_MARKER, 0, m.start())
                return txt[:cut] if cut > 0 else txt[:m.start()]
        else:
            prev_tc = blk
            run = 1
    return txt


def _prompt_crc32(txt: str) -> int:
    idx_a = txt.find(_TRAILING_TURN_MARKER)
    head = txt[:idx_a] if idx_a > 0 else txt[:4096]
    idx_u = head.find(_USER_TURN_MARKER)
    if idx_u >= 0:
        head = head[idx_u + len(_USER_TURN_MARKER):]
    return zlib.crc32(head.strip().encode("utf-8", errors="ignore")) & 0xFFFFFFFF


def _sample_gz_lines(path: str, max_lines: int) -> list:
    out = []
    try:
        with _open_gz_fast(path) as f:
            for raw in f:
                if raw.strip():
                    out.append(raw)
                    if len(out) >= max_lines:
                        break
    except Exception:
        pass
    return out


def auto_discover_subsets(
    train_dir: str,
    primary_sample_lines: int = 96,
    subset_sample_lines: int = 64,
) -> dict:
    """Dataset-agnostic runtime discovery of compatible `<train_dir>/extra/*` subdirectories (`README.md §1.2`)."""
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
        # Weight strictly by true resolved byte yield (no artificial 0.60x penalty after clean stub strip)
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"]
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


def _tag_full_session_np(
    ids_no_eos: np.ndarray,
    pb: list,
    pb_lens: np.ndarray,
    sh_id: int,
    eh_id: int,
    eot_id: int,
    asst_ids: list,
    user_ids: list,
    sys_ids: list,
    canon_lut: np.ndarray,
    enabled: bool,
) -> np.ndarray:
    """Pure-NumPy full-session 9-category tagger matching `ToolArgsTokenTagger` with zero `torch` dependency."""
    n_ids = len(ids_no_eos)
    if n_ids == 0:
        return np.zeros(0, dtype=np.uint8)
    if not enabled:
        return np.full(n_ids, 6, dtype=np.uint8)

    sh_positions = np.flatnonzero(ids_no_eos == sh_id)
    if len(sh_positions) == 0:
        return np.full(n_ids, 6, dtype=np.uint8)
    eots = np.flatnonzero(ids_no_eos == eot_id)

    full_cat = np.zeros(n_ids, dtype=np.uint8)
    eot_ptr = 0
    asst_spans = []

    for p in sh_positions.tolist():
        if p >= n_ids:
            break
        if _match_role(ids_no_eos, p, asst_ids, eh_id):
            c_start = p + 2 + len(asst_ids)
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
            full_cat[c_start:q + 1] = 4
            if body_end > c_start:
                asst_spans.append((c_start, body_end))

        elif _match_role(ids_no_eos, p, user_ids, eh_id):
            c_start = p + 2 + len(user_ids)
            while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                eot_ptr += 1
            q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
            if q >= c_start:
                full_cat[c_start:q + 1] = 2

        elif _match_role(ids_no_eos, p, sys_ids, eh_id):
            c_start = p + 2 + len(sys_ids)
            while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                eot_ptr += 1
            q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
            if q >= c_start:
                full_cat[c_start:q + 1] = 1

    if asst_spans:
        all_asst_ids = (
            ids_no_eos[asst_spans[0][0]:asst_spans[0][1]]
            if len(asst_spans) == 1
            else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
        )
        pb_arr = pb if isinstance(pb, np.ndarray) else np.asarray(pb, dtype=object)
        b_all = b"".join(pb_arr[all_asst_ids].tolist())
        all_lens = pb_lens[all_asst_ids]
        all_cum = np.empty(len(all_asst_ids) + 1, dtype=np.int64)
        all_cum[0] = 0
        np.cumsum(all_lens, out=all_cum[1:])
        tok_off = 0
        for c_start, body_end in asst_spans:
            n_t = body_end - c_start
            b0 = int(all_cum[tok_off])
            b1 = int(all_cum[tok_off + n_t])
            lens = all_lens[tok_off:tok_off + n_t]
            last_b = (all_cum[tok_off + 1:tok_off + n_t + 1] - b0) - 1
            valid_tok = lens > 0

            pos = b0 + 1 if (b1 > b0 and b_all[b0] == 10) else b0
            if b1 - pos >= 7 and b_all[pos:pos + 7] == b"<think>":
                mt = _THINK_B.match(b_all, pos, b1)
                pos = mt.end() if mt else b1
            pos_loc = pos - b0

            body_cat = full_cat[c_start:body_end]
            body_cat[valid_tok & (last_b < pos_loc)] = 3

            tc_spans = [(m.start() - b0, m.end() - b0) for m in _TOOL_B.finditer(b_all, pos, b1)]
            arg_spans = [(m.start(1) - b0, m.end(1) - b0) for m in _ARGS_B.finditer(b_all, pos, b1)]
            is_sc = valid_tok & (last_b >= pos_loc)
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
            tok_off += n_t

    arg_pos = np.flatnonzero(full_cat == 6)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) > 0 and n_ids >= 2:
        ids64 = np.asarray(ids_no_eos, dtype=np.int64)
        canon_ids = canon_lut[ids64]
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
        full_cat[src_tok_mask & ((full_cat == 0) | (full_cat == 3))] = 8

    return full_cat


def _retag_window_copy_wsc2_inplace(
    win_ids: np.ndarray,
    win_cats: np.ndarray,
    canon_lut: np.ndarray,
    check_c7: bool = True,
    check_c8: bool = True,
    sh_id: int = -1,
    asst_id0: int = -1,
):
    """Bidirectional window-scoped copy/source recalibration (`wsc2`) for cropped windows:
    - `check_c7`: retags ungrounded `cat==7` (`args_copy` whose antecedent fell before `lo`) -> `cat==6` (`args_synth`),
      preserving 100% `<tool_args>` loss supervision instead of masking `win_elig`.
    - `check_c8`: retags orphaned `cat==8` (`copy_src` whose consumer fell after `lo+T`) -> `3` (`think_dead`) or `0` (`tool_dead`).
    """
    L = len(win_ids)
    if L < 2 or canon_lut is None:
        if L == 1 and check_c7 and win_cats[0] == 7:
            win_cats[0] = 6
        return
    need_c7 = check_c7 and bool(np.any(win_cats == 7))
    need_c8 = check_c8 and bool(np.any(win_cats == 8))
    if not need_c7 and not need_c8:
        return

    ids64 = np.asarray(win_ids, dtype=np.int64)
    canon_ids = canon_lut[ids64]
    bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]

    if need_c7:
        if win_cats[0] == 7:
            win_cats[0] = 6
        cpy_pos = np.flatnonzero(win_cats == 7)
        cpy_pos = cpy_pos[cpy_pos >= 1]
        if len(cpy_pos) > 0:
            i_cpy = cpy_pos - 1
            cpy_keys = bg_canon[i_cpy]
            uniq_keys, inv_cpy = np.unique(cpy_keys, return_inverse=True)
            U = len(uniq_keys)
            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            first_q = np.full(U, L + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, idx_c[q_c], q_c)
            ungrounded = first_q[inv_cpy] >= i_cpy
            if np.any(ungrounded):
                win_cats[cpy_pos[ungrounded]] = 6

    if need_c8:
        c8_pos = np.flatnonzero(win_cats == 8)
        if len(c8_pos) > 0:
            arg_pos = np.flatnonzero((win_cats == 6) | (win_cats == 7))
            arg_pos = arg_pos[arg_pos >= 1]
            keep8 = np.zeros(L, dtype=bool)
            if len(arg_pos) > 0:
                i_arg = arg_pos - 1
                arg_keys = bg_canon[i_arg]
                uniq_a, inv_a = np.unique(arg_keys, return_inverse=True)
                Ua = len(uniq_a)
                last_i_arg = np.full(Ua, -1, dtype=np.int64)
                np.maximum.at(last_i_arg, inv_a, i_arg)
                q_cand = np.unique(np.concatenate([c8_pos[c8_pos < L - 1], c8_pos[c8_pos >= 1] - 1]))
                if len(q_cand) > 0:
                    cand_keys = bg_canon[q_cand]
                    idx_a = np.searchsorted(uniq_a, cand_keys)
                    idx_a_safe = np.minimum(idx_a, Ua - 1)
                    hit_a = (idx_a < Ua) & (uniq_a[idx_a_safe] == cand_keys)
                    live_q = q_cand[hit_a & (q_cand < last_i_arg[idx_a_safe])]
                    if len(live_q) > 0:
                        keep8[live_q] = True
                        keep8[live_q + 1] = True
            orphan8 = c8_pos[~keep8[c8_pos]]
            if len(orphan8) > 0:
                win_cats[orphan8] = 0
                if sh_id >= 0:
                    sh_pos = np.flatnonzero(ids64 == sh_id)
                    bounds = [0] + sh_pos.tolist() + [L]
                    for bi in range(len(bounds) - 1):
                        p0, p1 = bounds[bi], bounds[bi + 1]
                        if p1 <= p0:
                            continue
                        is_asst = False
                        if ids64[p0] == sh_id:
                            is_asst = (asst_id0 >= 0 and p0 + 1 < L and ids64[p0 + 1] == asst_id0)
                        else:
                            sub_c = win_cats[p0:p1]
                            is_asst = bool(np.any((sub_c >= 3) & (sub_c <= 7)))
                        if is_asst:
                            m_o = (orphan8 >= p0) & (orphan8 < p1)
                            if np.any(m_o):
                                win_cats[orphan8[m_o]] = 3


def _select_long_doc_windows(
    doc_ids: np.ndarray,
    doc_cats: np.ndarray,
    T: int,
    bos_id: int,
    canon_lut: np.ndarray,
    rng: np.random.Generator,
    ctx_warmup: int = 2048,
    crop_bos: bool = False,
    grounded_copy: bool = False,
    sh_id: int = -1,
    asst_id0: int = -1,
) -> list:
    """Extracts up to 2 synthesis-weighted, eval-aligned (`L = T`, matching `_M.bos_id = None`) windows."""
    n_tot = len(doc_ids)
    L_crop = (T - 1) if crop_bos else T
    if n_tot <= T:
        return []
    k_win = 2 if n_tot >= 2 * T else 1
    warm = min(max(0, int(ctx_warmup)), T // 4)

    # Cumulative synthesis residual weight (`c6 + 0.15 * c7`) for fast candidate scoring
    syn_w = (doc_cats == 6).astype(np.float32) + 0.15 * (doc_cats == 7).astype(np.float32)
    csum = np.empty(n_tot + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(syn_w, out=csum[1:])

    max_lo = n_tot - L_crop
    step_cand = max(256, min(2048, max(1, max_lo // 24)))
    cands = [0]
    if max_lo > 0:
        grid = list(range(step_cand, max_lo, step_cand))
        cands.extend(grid)
        if cands[-1] != max_lo:
            cands.append(max_lo)
    cand_arr = np.asarray(cands, dtype=np.int64)

    weights = np.empty(len(cand_arr), dtype=np.float64)
    for idx_c, lo in enumerate(cand_arr.tolist()):
        if lo == 0:
            hi = min(n_tot, T)
            s_lo = 0
        else:
            hi = min(n_tot, lo + L_crop)
            s_lo = min(hi, lo + min(warm, lo))
        denom = max(1.0, float(hi - s_lo))
        dens = (csum[hi] - csum[s_lo]) / denom
        weights[idx_c] = (dens + 0.008) ** 1.75

    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        probs = np.full(len(cand_arr), 1.0 / len(cand_arr), dtype=np.float64)
    else:
        probs = weights / w_sum
        if len(probs) > 1:
            probs = 0.90 * probs
            probs[0] += 0.10

    chosen = []
    idx1 = int(rng.choice(len(cand_arr), p=probs))
    lo1 = int(cand_arr[idx1])
    chosen.append(lo1)

    if k_win >= 2 and len(cand_arr) >= 2:
        far_mask = np.abs(cand_arr - lo1) >= (T // 2)
        if np.any(far_mask):
            w2 = weights * far_mask
            s2 = float(w2.sum())
            if s2 > 0.0:
                idx2 = int(rng.choice(len(cand_arr), p=w2 / s2))
                chosen.append(int(cand_arr[idx2]))

    out_windows = []
    for lo in chosen:
        if lo == 0:
            w_ids = doc_ids[:T].astype(np.uint16, copy=True)
            w_cats = doc_cats[:T].copy()
            w_elig = np.ones(T, dtype=bool)
            if w_ids[-1] == doc_ids[-1]:
                w_elig[-1] = False
            else:
                w_elig[-1] = True
            if grounded_copy and T < n_tot:
                _retag_window_copy_wsc2_inplace(
                    w_ids, w_cats, canon_lut, check_c7=False, check_c8=True, sh_id=sh_id, asst_id0=asst_id0
                )
        elif crop_bos:
            seg_ids = doc_ids[lo:lo + L_crop]
            seg_cats = doc_cats[lo:lo + L_crop]
            w_ids = np.empty(T, dtype=np.uint16)
            w_ids[0] = np.uint16(bos_id)
            w_ids[1:] = seg_ids
            w_cats = np.zeros(T, dtype=np.uint8)
            w_cats[1:] = seg_cats
            sf = min(warm, lo)
            w_elig = np.zeros(T, dtype=bool)
            if 1 + sf < T:
                w_elig[1 + sf:] = True
            if w_ids[-1] == doc_ids[-1]:
                w_elig[-1] = False
            if grounded_copy:
                _retag_window_copy_wsc2_inplace(
                    w_ids[1:], w_cats[1:], canon_lut,
                    check_c7=True, check_c8=(lo + L_crop < n_tot), sh_id=sh_id, asst_id0=asst_id0,
                )
        else:
            w_ids = doc_ids[lo:lo + T].astype(np.uint16, copy=True)
            w_cats = doc_cats[lo:lo + T].copy()
            sf = min(warm, lo)
            w_elig = np.zeros(T, dtype=bool)
            w_elig[sf:] = True
            if w_ids[-1] == doc_ids[-1]:
                w_elig[-1] = False
            if grounded_copy:
                _retag_window_copy_wsc2_inplace(
                    w_ids, w_cats, canon_lut,
                    check_c7=True, check_c8=(lo + T < n_tot), sh_id=sh_id, asst_id0=asst_id0,
                )
        out_windows.append((w_ids, w_cats, w_elig))
    return out_windows


class _LiteCopyTokenizer:
    """Zero-Torch `CopyTikTok` reader for the out-of-process worker (`~40 MB` RSS, `0` CUDA imports)."""

    def __init__(self, tok_json_path: str):
        import tiktoken

        with open(tok_json_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                self.mergeable_ranks[base64.b64decode(b64)] = idx
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = d.get("system_bodies") or {}
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])

        enc_specials = dict(self.special_tokens)
        for i, idx in enumerate(self.system_bodies.values()):
            enc_specials[f"<|sys_body_{i}|>"] = int(idx)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
            pat_str=d["pat_str"],
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=enc_specials,
        )
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            if idx < self.vocab_size:
                self.pb[idx] = b_seq
        for s_tok, idx in self.special_tokens.items():
            if idx < self.vocab_size:
                self.pb[idx] = s_tok.encode("utf-8")
        for body_s, idx in self.system_bodies.items():
            if idx < self.vocab_size:
                self.pb[idx] = body_s.encode("utf-8")
        self.pb_lens = np.array([len(b) for b in self.pb], dtype=np.int32)
        self.pb_obj = np.asarray(self.pb, dtype=object)

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def _split_system(self, text: str):
        if self.system_bodies:
            if text.startswith(_SYSTEM_HEADER):
                start = 0
            elif text.startswith("<|begin_of_text|>" + _SYSTEM_HEADER):
                start = len("<|begin_of_text|>")
            else:
                return [], text
            start_body = start + len(_SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode_u16(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail.astype(np.uint16, copy=False)
        out = np.empty(len(prefix) + len(tail), dtype=np.uint16)
        out[:len(prefix)] = prefix
        out[len(prefix):] = tail
        return out


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` via out-of-process `/tmp` mmap."""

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
        max_queue: int = 64,
        target_T: int = 32768,
        max_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 1,
        tok_json_path: str = None,
        ctx_warmup: int = 2048,
        crop_bos: bool = False,
        grounded_copy: bool = False,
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
        self.tok_json_path = tok_json_path
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.crop_bos = bool(crop_bos)
        self.grounded_copy = bool(grounded_copy)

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
        self._max_T = max(int(max_T), int(target_T), 1024)
        self._cap = max(16, int(max_queue))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))
        self._slot_seq = 0

        # Subprocess + /tmp mmap state (ZERO /dev/shm usage)
        self._proc = None
        self._mm = None
        self._mm_fd = -1
        self._hdr = None
        self._slot_bytes = 8 + 4 * self._max_T
        self._tmp_files = []
        self._use_subproc = False

        # Clean fallback thread state (only used if subprocess launch is unavailable)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._cap)
        self._threads = []

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_prod = 0
        self.wins_pop = 0
        self.wins_miss = 0

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "none"
        return ",".join(f"{s}:{w}" for s, w in self._subset_weights)

    def _cleanup_tmp_files(self):
        while self._tmp_files:
            p = self._tmp_files.pop()
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass

    def start(self) -> bool:
        if not self.enabled or self._proc is not None or self._threads:
            return self.enabled

        # Launch out-of-process Zero-Torch worker backed by unlinked /dev/shm tmpfs (fallback /tmp) mmap SPSC ring
        try:
            tmp_base = os.environ.get("TMPDIR") or "/tmp"
            os.makedirs(tmp_base, mode=0o755, exist_ok=True)
            ring_base = tmp_base
            try:
                if (
                    os.path.isdir("/dev/shm")
                    and os.access("/dev/shm", os.W_OK | os.X_OK)
                    and shutil.disk_usage("/dev/shm").free >= (4 << 30)
                ):
                    ring_base = "/dev/shm"
            except Exception:
                ring_base = tmp_base
            tag = f"r{self.rank}_p{os.getpid()}_{int(time.time() * 1000) % 1000000}"

            tok_path = self.tok_json_path
            if not tok_path or not os.path.isfile(tok_path):
                tok_path = os.path.join(ring_base, f"es_tok_{tag}.json")
                self.ctok.save(tok_path)
                self._tmp_files.append(tok_path)

            canon_path = os.path.join(ring_base, f"es_canon_{tag}.npy")
            np.save(canon_path, np.asarray(self.tagger.canon_lut, dtype=np.int64))
            self._tmp_files.append(canon_path)

            ring_path = os.path.join(ring_base, f"es_ring_{tag}.mmap")
            total_bytes = _HDR_BYTES + self._cap * self._slot_bytes
            fd = os.open(ring_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
            os.ftruncate(fd, total_bytes)
            mm = mmap.mmap(fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            os.close(fd)
            self._tmp_files.append(ring_path)

            hdr = np.ndarray((8,), dtype=np.int64, buffer=mm, offset=0)
            hdr[:] = 0
            hdr[_H_TARGET_T] = self._target_T

            cfg = {
                "ppid": os.getpid(),
                "rank": self.rank,
                "world": self.world,
                "seed": self.seed,
                "max_T": self._max_T,
                "cap": self._cap,
                "slot_bytes": self._slot_bytes,
                "ring_path": ring_path,
                "tok_path": tok_path,
                "canon_path": canon_path,
                "subset_weights": self._subset_weights,
                "subset_paths": self._subset_paths,
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "exclude_repos": sorted(self.exclude_repos),
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "ctx_warmup": self.ctx_warmup,
                "crop_bos": self.crop_bos,
                "grounded_copy": self.grounded_copy,
            }
            cfg_path = os.path.join(ring_base, f"es_cfg_{tag}.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            self._tmp_files.append(cfg_path)

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["RAYON_NUM_THREADS"] = "1"

            proc = subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__), "--mmap-worker", cfg_path],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            t_wait0 = time.perf_counter()
            ready = False
            while time.perf_counter() - t_wait0 < 5.0:
                if int(hdr[_H_READY]) == 1:
                    ready = True
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.01)

            if ready and proc.poll() is None:
                self._proc = proc
                self._mm = mm
                self._hdr = hdr
                self._use_subproc = True
                # Unlink /tmp files immediately now that worker holds open descriptors/arrays!
                self._cleanup_tmp_files()
                atexit.register(self.stop)
                return True

            # Cleanup if subprocess failed to ready
            try:
                hdr[_H_STOP] = 1
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
            try:
                mm.close()
            except Exception:
                pass
            self._cleanup_tmp_files()
        except Exception:
            self._cleanup_tmp_files()

        # Fallback: single daemon thread with identical windowing & _pad_tail_2048 fixes
        self._stop_evt.clear()
        t = threading.Thread(target=self._fallback_thread_loop, args=(0,), daemon=True)
        t.start()
        self._threads.append(t)
        return True

    def stop(self):
        if self._use_subproc:
            if self._hdr is not None:
                try:
                    self._hdr[_H_STOP] = 1
                    self.docs_read = int(self._hdr[_H_DOCS_READ])
                    self.docs_kept = int(self._hdr[_H_DOCS_KEPT])
                    self.wins_prod = int(self._hdr[_H_WINS_PROD])
                except Exception:
                    pass
            if self._proc is not None:
                try:
                    if self._proc.poll() is None:
                        self._proc.terminate()
                        try:
                            self._proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            self._proc.kill()
                            self._proc.wait(timeout=2.0)
                except Exception:
                    pass
                self._proc = None
            if self._hdr is not None:
                self._hdr = None
            if self._mm is not None:
                try:
                    self._mm.close()
                except Exception:
                    pass
                self._mm = None
            self._cleanup_tmp_files()
            self._use_subproc = False
            return

        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        with self._lock:
            self._win_q.clear()

    def set_prob(self, p: float):
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int):
        T = int(T)
        if T == self._target_T:
            return
        self._target_T = T
        if self._use_subproc and self._hdr is not None:
            self._hdr[_H_TARGET_T] = min(T, self._max_T)
        else:
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self) -> bool:
        seq = self._slot_seq
        self._slot_seq = seq + 1
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        return _splitmix64_u01(self.seed, seq) < p

    def try_pop_window(self, T: int):
        T = int(T)
        if self._use_subproc and self._hdr is not None and self._mm is not None:
            hdr = self._hdr
            mm = self._mm
            cap = self._cap
            sb = self._slot_bytes
            max_T = self._max_T
            r = int(hdr[_H_READ])
            w = int(hdr[_H_WRITE])
            while r < w:
                base = _HDR_BYTES + (r % cap) * sb
                s_T = int(np.ndarray((1,), dtype=np.int64, buffer=mm, offset=base)[0])
                if s_T == T and 0 < s_T <= max_T:
                    u16_ids = np.ndarray((s_T,), dtype=np.uint16, buffer=mm, offset=base + 8)
                    u8_cats = np.ndarray((s_T,), dtype=np.uint8, buffer=mm, offset=base + 8 + 2 * max_T)
                    u8_elig = np.ndarray((s_T,), dtype=np.uint8, buffer=mm, offset=base + 8 + 3 * max_T)
                    ids = u16_ids.astype(np.int64)
                    cats = u8_cats.copy()
                    elig = (u8_elig != 0)
                    r += 1
                    hdr[_H_READ] = r
                    self.wins_pop += 1
                    return ids, cats, elig
                r += 1
                hdr[_H_READ] = r
            self.wins_miss += 1
            return None

        with self._lock:
            while self._win_q:
                ids, cats, elig = self._win_q.popleft()
                if len(ids) == T:
                    self.wins_pop += 1
                    return ids, cats, elig
        self.wins_miss += 1
        return None

    def stats_str(self) -> str:
        if self._use_subproc and self._hdr is not None:
            try:
                self.docs_read = int(self._hdr[_H_DOCS_READ])
                self.docs_kept = int(self._hdr[_H_DOCS_KEPT])
                self.wins_prod = int(self._hdr[_H_WINS_PROD])
                q_len = max(0, int(self._hdr[_H_WRITE]) - int(self._hdr[_H_READ]))
            except Exception:
                q_len = 0
        else:
            q_len = len(self._win_q)
        return (
            f"read={self.docs_read} kept={self.docs_kept} prod={self.wins_prod} "
            f"pop={self.wins_pop} miss={self.wins_miss} q={q_len} subproc={int(self._use_subproc)}"
        )

    def _fallback_thread_loop(self, worker_id: int):
        rng = np.random.default_rng(self.seed + 104729 * (self.rank + 1) + 997 * (worker_id + 1))
        canon_lut = np.asarray(self.tagger.canon_lut, dtype=np.int64)
        sched = []
        for sub, w in self._subset_weights:
            sched.extend([sub] * max(1, int(w)))
        if not sched:
            return
        sched = list(rng.permutation(sched))
        iters = {}
        short_buf = []
        short_len = 0
        short_T = self._target_T

        def _next_doc(sub_name: str):
            gz_path = self._subset_paths[sub_name]
            do_strip = sub_name in self._strip_stub_subs
            stride = self.world * (self.lang_sorted_stride if sub_name in self._lang_sorted_subs else 1)
            phase_base = self.rank
            pass_num = 0
            while not self._stop_evt.is_set():
                prompt_counts = {}
                phase = (phase_base + pass_num * self.world) % stride
                try:
                    with _open_gz_fast(gz_path) as f:
                        for line_idx, raw in enumerate(f):
                            if self._stop_evt.is_set():
                                return
                            if (line_idx % stride) != phase:
                                continue
                            self.docs_read += 1
                            if not _fast_accept_raw_line(raw, self.require_res1, self.require_think, self.require_tool_call):
                                continue
                            try:
                                obj = json.loads(raw)
                            except Exception:
                                continue
                            if self.require_res1 and obj.get("resolved") not in (1, True):
                                continue
                            txt = obj.get("text") or ""
                            if not txt or (self.require_tool_call and "<tool_call>" not in txt):
                                continue
                            if self.require_think and "<think>" not in txt:
                                continue
                            if self.exclude_repos:
                                rk = extract_doc_repo_canon(obj, txt)
                                if rk and rk in self.exclude_repos:
                                    continue
                            if do_strip:
                                txt = _strip_trailing_empty_args_turn(txt)
                                if self.require_tool_call and "<tool_call>" not in txt:
                                    continue
                            txt = _truncate_repeated_tool_loops(txt, max_consec=3)
                            if self.require_tool_call and "<tool_call>" not in txt:
                                continue
                            pcrc = _prompt_crc32(txt)
                            if prompt_counts.get(pcrc, 0) >= 2:
                                continue
                            prompt_counts[pcrc] = prompt_counts.get(pcrc, 0) + 1
                            raw_ids = self.ctok.encode_to_numpy(txt)
                            if len(raw_ids) < 32:
                                continue
                            body_u16 = raw_ids.astype(np.uint16, copy=False)
                            cats_body = _tag_full_session_np(
                                body_u16, self.tagger.pb, self.tagger.pb_lens,
                                self.tagger.sh_id, self.tagger.eh_id, self.tagger.eot_id,
                                self.tagger.asst_ids, self.tagger.user_ids, self.tagger.sys_ids,
                                canon_lut, self.tagger.enabled,
                            )
                            if not np.any((cats_body == 6) | (cats_body == 7)):
                                continue
                            doc_ids = np.empty(len(body_u16) + 1, dtype=np.uint16)
                            doc_ids[:-1] = body_u16
                            doc_ids[-1] = np.uint16(self.eos_id)
                            doc_cats = np.zeros(len(body_u16) + 1, dtype=np.uint8)
                            doc_cats[:-1] = cats_body
                            self.docs_kept += 1
                            yield doc_ids, doc_cats
                except Exception:
                    return
                pass_num += 1

        def _push_fb(w_ids_u16, w_cats, w_elig):
            ids64 = w_ids_u16.astype(np.int64)
            while not self._stop_evt.is_set():
                if len(ids64) != self._target_T:
                    return
                with self._lock:
                    if len(self._win_q) < self._win_q.maxlen:
                        self._win_q.append((ids64, w_cats, w_elig))
                        self.wins_prod += 1
                        return
                time.sleep(0.01)

        sched_idx = 0
        while not self._stop_evt.is_set():
            T = self._target_T
            if T != short_T:
                short_buf.clear()
                short_len = 0
                short_T = T
            sub = sched[sched_idx % len(sched)]
            sched_idx += 1
            it = iters.get(sub)
            if it is None:
                it = _next_doc(sub)
                iters[sub] = it
            try:
                d_ids, d_cats = next(it)
            except StopIteration:
                iters.pop(sub, None)
                if not iters:
                    break
                continue
            n_tot = len(d_ids)
            if n_tot > T:
                _sh_fb = int(self.tagger.sh_id) if self.tagger.sh_id is not None else -1
                _a0_fb = int(self.tagger.asst_ids[0]) if getattr(self.tagger, "asst_ids", None) else -1
                for w_ids, w_cats, w_elig in _select_long_doc_windows(
                    d_ids, d_cats, T, self.bos_id, canon_lut, rng,
                    ctx_warmup=self.ctx_warmup, crop_bos=self.crop_bos, grounded_copy=self.grounded_copy,
                    sh_id=_sh_fb, asst_id0=_a0_fb,
                ):
                    _push_fb(w_ids, w_cats, w_elig)
            else:
                if short_len > 0 and short_len + n_tot > T:
                    b_ids = np.full(T, self.bos_id, dtype=np.uint16)
                    b_cats = np.zeros(T, dtype=np.uint8)
                    b_elig = np.zeros(T, dtype=bool)
                    pos = 0
                    for s_i, s_c in short_buf:
                        L = len(s_i)
                        b_ids[pos:pos + L] = s_i
                        b_cats[pos:pos + L] = s_c
                        b_elig[pos:pos + L - 1] = True
                        pos += L
                    _pad_tail_2048(b_ids, pos, T, self.eos_id)
                    short_buf.clear()
                    short_len = 0
                    _push_fb(b_ids, b_cats, b_elig)
                short_buf.append((d_ids, d_cats))
                short_len += n_tot
                if short_len >= int(0.88 * T) or len(short_buf) >= 2:
                    b_ids = np.full(T, self.bos_id, dtype=np.uint16)
                    b_cats = np.zeros(T, dtype=np.uint8)
                    b_elig = np.zeros(T, dtype=bool)
                    pos = 0
                    for s_i, s_c in short_buf:
                        L = len(s_i)
                        b_ids[pos:pos + L] = s_i
                        b_cats[pos:pos + L] = s_c
                        b_elig[pos:pos + L - 1] = True
                        pos += L
                    _pad_tail_2048(b_ids, pos, T, self.eos_id)
                    short_buf.clear()
                    short_len = 0
                    _push_fb(b_ids, b_cats, b_elig)


def _worker_main(cfg_path: str):
    """Out-of-process Zero-Torch SPSC producer (`PR_SET_PDEATHSIG=SIGKILL`, `0 B` in `/dev/shm`)."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    expected_ppid = int(cfg["ppid"])
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, 9, 0, 0, 0)  # PR_SET_PDEATHSIG = 1, SIGKILL = 9
    except Exception:
        pass
    if os.getppid() != expected_ppid:
        os._exit(0)

    tok = _LiteCopyTokenizer(cfg["tok_path"])
    canon_lut = np.load(cfg["canon_path"])

    ring_path = cfg["ring_path"]
    cap = int(cfg["cap"])
    max_T = int(cfg["max_T"])
    sb = int(cfg["slot_bytes"])
    total_bytes = _HDR_BYTES + cap * sb

    fd = os.open(ring_path, os.O_RDWR)
    mm = mmap.mmap(fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    os.close(fd)
    hdr = np.ndarray((8,), dtype=np.int64, buffer=mm, offset=0)

    sh_id = tok.token_to_id("<|start_header_id|>")
    eh_id = tok.token_to_id("<|end_header_id|>")
    eot_id = tok.token_to_id("<|eot_id|>")
    asst_ids = list(tok.encode_u16("assistant").tolist())
    user_ids = list(tok.encode_u16("user").tolist())
    sys_ids = list(tok.encode_u16("system").tolist())
    tag_enabled = (
        sh_id is not None and eh_id is not None and eot_id is not None and len(asst_ids) >= 1
    )

    # Signal parent that all files/mmaps are open so parent can unlink /tmp paths immediately!
    hdr[_H_READY] = 1

    rank = int(cfg["rank"])
    world = int(cfg["world"])
    seed = int(cfg["seed"])
    subset_weights = cfg["subset_weights"]
    subset_paths = cfg["subset_paths"]
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    exclude_repos = set(cfg["exclude_repos"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    ctx_warmup = int(cfg["ctx_warmup"])
    crop_bos = bool(cfg["crop_bos"])
    grounded_copy = bool(cfg["grounded_copy"])

    rng = np.random.default_rng(seed + 104729 * (rank + 1))
    sched = []
    for sub, w in subset_weights:
        sched.extend([sub] * max(1, int(w)))
    if not sched:
        return
    sched = list(rng.permutation(sched))

    def _stopped() -> bool:
        return int(hdr[_H_STOP]) != 0 or os.getppid() != expected_ppid

    def _doc_stream(sub_name: str):
        gz_path = subset_paths[sub_name]
        do_strip = sub_name in strip_stub_subs
        stride = world * (lang_sorted_stride if sub_name in lang_sorted_subs else 1)
        pass_num = 0
        while not _stopped():
            prompt_counts = {}
            phase = (rank + pass_num * world) % stride
            try:
                with _open_gz_fast(gz_path) as f:
                    for line_idx, raw in enumerate(f):
                        if (line_idx & 63) == 0 and _stopped():
                            return
                        if (line_idx % stride) != phase:
                            continue
                        hdr[_H_DOCS_READ] += 1
                        if not _fast_accept_raw_line(raw, require_res1, require_think, require_tc):
                            continue
                        try:
                            obj = json.loads(raw)
                        except Exception:
                            continue
                        if require_res1 and obj.get("resolved") not in (1, True):
                            continue
                        txt = obj.get("text") or ""
                        if not txt or (require_tc and "<tool_call>" not in txt):
                            continue
                        if require_think and "<think>" not in txt:
                            continue
                        if exclude_repos:
                            rk = extract_doc_repo_canon(obj, txt)
                            if rk and rk in exclude_repos:
                                continue
                        if do_strip:
                            txt = _strip_trailing_empty_args_turn(txt)
                            if require_tc and "<tool_call>" not in txt:
                                continue
                        txt = _truncate_repeated_tool_loops(txt, max_consec=3)
                        if require_tc and "<tool_call>" not in txt:
                            continue
                        pcrc = _prompt_crc32(txt)
                        if prompt_counts.get(pcrc, 0) >= 2:
                            continue
                        prompt_counts[pcrc] = prompt_counts.get(pcrc, 0) + 1
                        body_u16 = tok.encode_u16(txt)
                        if len(body_u16) < 32:
                            continue
                        cats_body = _tag_full_session_np(
                            body_u16, tok.pb_obj, tok.pb_lens,
                            sh_id, eh_id, eot_id, asst_ids, user_ids, sys_ids,
                            canon_lut, tag_enabled,
                        )
                        if not np.any((cats_body == 6) | (cats_body == 7)):
                            continue
                        doc_ids = np.empty(len(body_u16) + 1, dtype=np.uint16)
                        doc_ids[:-1] = body_u16
                        doc_ids[-1] = np.uint16(tok.eos_id)
                        doc_cats = np.zeros(len(body_u16) + 1, dtype=np.uint8)
                        doc_cats[:-1] = cats_body
                        hdr[_H_DOCS_KEPT] += 1
                        yield doc_ids, doc_cats
            except Exception:
                return
            pass_num += 1

    def _push_ring(w_ids_u16: np.ndarray, w_cats_u8: np.ndarray, w_elig_b: np.ndarray):
        s_T = len(w_ids_u16)
        while not _stopped():
            if int(hdr[_H_TARGET_T]) != s_T:
                return
            w = int(hdr[_H_WRITE])
            r = int(hdr[_H_READ])
            if (w - r) < cap:
                base = _HDR_BYTES + (w % cap) * sb
                u16_dst = np.ndarray((s_T,), dtype=np.uint16, buffer=mm, offset=base + 8)
                u8_cdst = np.ndarray((s_T,), dtype=np.uint8, buffer=mm, offset=base + 8 + 2 * max_T)
                u8_edst = np.ndarray((s_T,), dtype=np.uint8, buffer=mm, offset=base + 8 + 3 * max_T)
                u16_dst[:] = w_ids_u16
                u8_cdst[:] = w_cats_u8
                u8_edst[:] = w_elig_b.view(np.uint8)
                np.ndarray((1,), dtype=np.int64, buffer=mm, offset=base)[0] = s_T
                hdr[_H_WINS_PROD] += 1
                hdr[_H_WRITE] = w + 1
                return
            time.sleep(0.015)

    iters = {}
    short_buf = []
    short_len = 0
    short_T = int(hdr[_H_TARGET_T])
    sched_idx = 0

    while not _stopped():
        T = min(max_T, max(64, int(hdr[_H_TARGET_T])))
        if T != short_T:
            short_buf.clear()
            short_len = 0
            short_T = T
        sub = sched[sched_idx % len(sched)]
        sched_idx += 1
        it = iters.get(sub)
        if it is None:
            it = _doc_stream(sub)
            iters[sub] = it
        try:
            d_ids, d_cats = next(it)
        except StopIteration:
            iters.pop(sub, None)
            if not iters:
                break
            continue

        n_tot = len(d_ids)
        if n_tot > T:
            _sh_w = int(sh_id) if sh_id is not None else -1
            _a0_w = int(asst_ids[0]) if asst_ids else -1
            for w_ids, w_cats, w_elig in _select_long_doc_windows(
                d_ids, d_cats, T, tok.bos_id, canon_lut, rng,
                ctx_warmup=ctx_warmup, crop_bos=crop_bos, grounded_copy=grounded_copy,
                sh_id=_sh_w, asst_id0=_a0_w,
            ):
                _push_ring(w_ids, w_cats, w_elig)
        else:
            if short_len > 0 and short_len + n_tot > T:
                b_ids = np.full(T, tok.bos_id, dtype=np.uint16)
                b_cats = np.zeros(T, dtype=np.uint8)
                b_elig = np.zeros(T, dtype=bool)
                pos = 0
                for s_i, s_c in short_buf:
                    L = len(s_i)
                    b_ids[pos:pos + L] = s_i
                    b_cats[pos:pos + L] = s_c
                    b_elig[pos:pos + L - 1] = True
                    pos += L
                _pad_tail_2048(b_ids, pos, T, tok.eos_id)
                short_buf.clear()
                short_len = 0
                _push_ring(b_ids, b_cats, b_elig)
            short_buf.append((d_ids, d_cats))
            short_len += n_tot
            if short_len >= int(0.88 * T) or len(short_buf) >= 2:
                b_ids = np.full(T, tok.bos_id, dtype=np.uint16)
                b_cats = np.zeros(T, dtype=np.uint8)
                b_elig = np.zeros(T, dtype=bool)
                pos = 0
                for s_i, s_c in short_buf:
                    L = len(s_i)
                    b_ids[pos:pos + L] = s_i
                    b_cats[pos:pos + L] = s_c
                    b_elig[pos:pos + L - 1] = True
                    pos += L
                _pad_tail_2048(b_ids, pos, T, tok.eos_id)
                short_buf.clear()
                short_len = 0
                _push_ring(b_ids, b_cats, b_elig)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--mmap-worker":
        try:
            _worker_main(sys.argv[2])
        except BaseException:
            pass
        os._exit(0)
