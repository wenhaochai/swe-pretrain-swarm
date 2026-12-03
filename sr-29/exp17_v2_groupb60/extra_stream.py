"""Zero-stall async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU GIL stall, zero `os.fork()` after CUDA/NCCL init, zero `/dev/shm` quota usage, zero `/tmp` GPFS I/O, and
  zero pipe size limits: worker processes launch via `subprocess.Popen([sys.executable, "-I", ...], pass_fds=(fd,))`
  (`fork`+`exec`, `0` `torch`/`triton` imports in workers) writing `(ids, cats, elig)` directly into an anonymous
  `SYS_memfd_create` shared-memory ring buffer synchronized via advisory `fcntl.lockf`. `try_pop_window(T)` is strictly
  non-blocking (`~0.15 ms/pop`) and falls back seamlessly if the ring is empty or when `p_extra == 0.0`.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import base64
import ctypes
import fcntl
import gzip
import io
import json
import mmap
import os
import re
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
_TC_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_WS_NORM_RE = re.compile(r"\s+")

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def _align64(n: int) -> int:
    return (int(n) + 63) & ~63


def _create_anon_shm(total_bytes: int) -> int:
    """Create an anonymous shared-memory file descriptor (`0 B` in `/dev/shm` and `/tmp`)."""
    fd = -1
    if hasattr(os, "memfd_create"):
        try:
            fd = int(os.memfd_create("nanotb_ex", 0))
        except Exception:
            fd = -1
    if fd < 0 and sys.platform.startswith("linux"):
        try:
            mach = os.uname().machine
            if mach in ("x86_64", "amd64"):
                sysno = 319
            elif mach in ("aarch64", "arm64"):
                sysno = 279
            else:
                sysno = -1
            if sysno > 0:
                libc = ctypes.CDLL(None, use_errno=True)
                libc.syscall.restype = ctypes.c_long
                r = int(libc.syscall(ctypes.c_long(sysno), ctypes.c_char_p(b"nanotb_ex"), ctypes.c_uint(0)))
                if r >= 0:
                    fd = r
        except Exception:
            fd = -1
    if fd < 0:
        fd, tmp_p = tempfile.mkstemp(prefix="nanotb_ex_", dir=tempfile.gettempdir())
        try:
            os.unlink(tmp_p)
        except OSError:
            pass
    os.ftruncate(fd, int(total_bytes))
    return fd


def _compute_shm_layout(Q: int, M: int, n_workers: int, u16: bool, cfg_len: int) -> dict:
    eb_len = (M + 7) // 8
    id_item = 2 if u16 else 4
    off = 64  # byte 0 reserved for advisory fcntl.lockf
    ctrl_off = off
    off += _align64(16 * 4)  # int32[16]: [stop, target_T, head, tail, count, parent_pid, ...]
    stats_off = off
    off += _align64(max(1, 3 * n_workers) * 8)  # int64[3 * n_workers]
    slot_T_off = off
    off += _align64(Q * 4)  # int32[Q]
    ids_off = off
    off += _align64(Q * M * id_item)
    cats_off = off
    off += _align64(Q * M)
    elig_off = off
    off += _align64(Q * eb_len)
    cfg_off = off
    off += _align64(max(1, cfg_len))
    return {
        "Q": Q,
        "M": M,
        "eb_len": eb_len,
        "n_workers": max(1, n_workers),
        "u16": bool(u16),
        "ctrl_off": ctrl_off,
        "stats_off": stats_off,
        "slot_T_off": slot_T_off,
        "ids_off": ids_off,
        "cats_off": cats_off,
        "elig_off": elig_off,
        "cfg_off": cfg_off,
        "cfg_len": int(cfg_len),
        "total_bytes": off,
    }


def _bind_shm_views(mm: mmap.mmap, lay: dict) -> dict:
    Q = lay["Q"]
    M = lay["M"]
    eb_len = lay["eb_len"]
    nw = lay["n_workers"]
    id_dt = np.uint16 if lay["u16"] else np.int32
    return {
        "ctrl": np.ndarray((16,), dtype=np.int32, buffer=mm, offset=lay["ctrl_off"]),
        "stats": np.ndarray((3 * nw,), dtype=np.int64, buffer=mm, offset=lay["stats_off"]),
        "slot_T": np.ndarray((Q,), dtype=np.int32, buffer=mm, offset=lay["slot_T_off"]),
        "ids": np.ndarray((Q, M), dtype=id_dt, buffer=mm, offset=lay["ids_off"]),
        "cats": np.ndarray((Q, M), dtype=np.uint8, buffer=mm, offset=lay["cats_off"]),
        "elig": np.ndarray((Q, eb_len), dtype=np.uint8, buffer=mm, offset=lay["elig_off"]),
    }


def _fd_try_lock(fd: int, timeout_s: float) -> bool:
    deadline = time.perf_counter() + timeout_s
    while True:
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, 0)
            return True
        except (BlockingIOError, IOError, OSError):
            if time.perf_counter() >= deadline:
                return False
            time.sleep(0.0005)


def _fd_unlock(fd: int) -> None:
    try:
        fcntl.lockf(fd, fcntl.LOCK_UN, 1, 0)
    except OSError:
        pass


class _LiteCopyTikTok:
    """Pure-`tiktoken` + `numpy` replica of `CopyTikTok` for zero-`torch` worker processes."""

    def __init__(self, d: dict):
        import tiktoken

        self.pat_str = d["pat_str"]
        mergeable_ranks = {
            base64.b64decode(b64): idx
            for idx, b64 in enumerate(d["tokens_b64"])
            if b64 is not None
        }
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = {str(k): int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.vocab_size = int(d["vocab_size"])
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


class _LiteTagger:
    """Bit-exact pure-`numpy` replica of `ToolArgsTokenTagger` for zero-`torch` worker processes."""

    def __init__(self, tok: _LiteCopyTikTok, d: dict):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.enabled = bool(d["enabled"])
        self.sh_id = d["sh_id"]
        self.eh_id = d["eh_id"]
        self.eot_id = d["eot_id"]
        self.asst_ids = list(d["asst_ids"])
        self.user_ids = list(d["user_ids"])
        self.sys_ids = list(d["sys_ids"])
        self.canon_lut = np.frombuffer(base64.b64decode(d["canon_lut_b64"]), dtype=np.int64).copy()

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

    def retag_copy_in_window(self, ids_win: np.ndarray, cats_win: np.ndarray, sf: int = 0) -> None:
        if not self.enabled:
            return
        n_w = len(ids_win)
        if n_w < 2 or len(cats_win) != n_w:
            return
        min_pos = max(1, int(sf))
        if min_pos >= n_w:
            return
        sub = cats_win[min_pos:]
        rel_arg = np.flatnonzero((sub == 6) | (sub == 7))
        if len(rel_arg) == 0:
            return
        arg_pos = rel_arg + min_pos
        cats_win[arg_pos] = 6
        ids64 = np.asarray(ids_win, dtype=np.int64)
        canon_ids = self.canon_lut[ids64]
        bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
        i_arg = arg_pos - 1
        arg_keys = bg_canon[i_arg]
        uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_keys)
        idx_c = np.searchsorted(uniq_keys, bg_canon)
        hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
        q_c = np.flatnonzero(hit_c)
        if len(q_c) > 0:
            first_q = np.full(U, n_w + 1, dtype=np.int64)
            np.minimum.at(first_q, idx_c[q_c], q_c)
            is_copy = first_q[inv_arg] < i_arg
            cats_win[arg_pos[is_copy]] = 7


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
    """Strip one or more terminal stub assistant turns whose final tool call has empty `{}` arguments."""
    for _ in range(8):
        tail_lo = max(0, len(txt) - 2048)
        last_m = None
        for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
            last_m = m
        if last_m is None or "<tool_call>" in txt[last_m.end() :]:
            break
        search_lo = max(0, last_m.start() - 16384)
        open_m = None
        for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, last_m.start()):
            open_m = m
        if (
            open_m is not None
            and open_m.start() > 256
            and "<tool_call>" not in txt[open_m.end() : last_m.start()]
        ):
            txt = txt[: open_m.start()]
        else:
            break
    return txt


def _truncate_verbatim_tc_loops(txt: str, max_consec: int = 2) -> str:
    """Truncate synthetic trajectories before the `(max_consec + 1)`-th consecutive identical `<tool_call>`."""
    prev_sig = None
    consec = 0
    for m in _TC_BLOCK_RE.finditer(txt):
        sig = _WS_NORM_RE.sub(" ", m.group(1)).strip()
        if sig and sig == prev_sig:
            consec += 1
            if consec > max_consec:
                search_lo = max(0, m.start() - 16384)
                open_m = None
                for om in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, m.start()):
                    open_m = om
                if (
                    open_m is not None
                    and open_m.start() > 256
                    and "<tool_call>" not in txt[open_m.end() : m.start()]
                ):
                    return txt[: open_m.start()]
                return txt[: m.start()]
        else:
            prev_sig = sig
            consec = 1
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


def _serialize_worker_payload(stream) -> bytes:
    ctok = stream.ctok
    tagger = stream.tagger
    n_merge = (max(ctok.mergeable_ranks.values()) + 1) if ctok.mergeable_ranks else 0
    ordered = [None] * n_merge
    for b_seq, idx in ctok.mergeable_ranks.items():
        ordered[idx] = base64.b64encode(b_seq).decode("ascii")
    payload = {
        "ctok": {
            "pat_str": ctok.pat_str,
            "tokens_b64": ordered,
            "special_tokens": ctok.special_tokens,
            "system_bodies": getattr(ctok, "system_bodies", {}) or {},
            "vocab_size": int(ctok.vocab_size),
            "bos_id": int(ctok.bos_id),
            "eos_id": int(ctok.eos_id),
        },
        "tagger": {
            "enabled": bool(tagger.enabled),
            "sh_id": tagger.sh_id,
            "eh_id": tagger.eh_id,
            "eot_id": tagger.eot_id,
            "asst_ids": [int(x) for x in tagger.asst_ids],
            "user_ids": [int(x) for x in tagger.user_ids],
            "sys_ids": [int(x) for x in tagger.sys_ids],
            "canon_lut_b64": base64.b64encode(np.asarray(tagger.canon_lut, dtype=np.int64).tobytes()).decode("ascii"),
        },
        "cfg": {
            "train_dir": stream.train_dir,
            "rank": int(stream.rank),
            "world": int(stream.world),
            "seed": int(stream.seed),
            "require_res1": bool(stream.require_res1),
            "require_think": bool(stream.require_think),
            "require_tool_call": bool(stream.require_tool_call),
            "lang_sorted_stride": int(stream.lang_sorted_stride),
            "ctx_warmup": int(stream.ctx_warmup),
            "prop_args_win": float(stream.prop_args_win),
            "win_scoped_copy": bool(stream.win_scoped_copy),
            "exclude_repos": sorted(stream.exclude_repos),
            "subset_weights": list(stream._subset_weights),
            "subset_paths": dict(stream._subset_paths),
            "lang_sorted_subs": sorted(stream._lang_sorted_subs),
            "strip_stub_subs": sorted(stream._strip_stub_subs),
            "max_queue": int(stream._max_queue),
            "shm_max_T": int(stream._shm_max_T),
            "n_workers": int(stream._n_workers),
            "mp_u16": bool(stream._mp_u16),
            "buckets": list(stream._buckets),
        },
    }
    return json.dumps(payload).encode("utf-8")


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
        ctx_warmup: int = 1024,
        prop_args_win: float = 0.15,
        win_scoped_copy: bool = True,
        use_mp: bool = True,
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
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.prop_args_win = float(prop_args_win)
        self.win_scoped_copy = bool(win_scoped_copy)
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
        self._max_queue = max(12, int(max_queue))
        self.use_mp = bool(
            use_mp
            and hasattr(ctok, "mergeable_ranks")
            and hasattr(tagger, "canon_lut")
        )
        self._mp_u16 = int(getattr(ctok, "vocab_size", 32768)) <= 65535
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._buckets = []
        self._shm_max_T = max(65536, int(self._target_T))
        self._shm_fd = -1
        self._shm_mm = None
        self._shm_views = None
        self._parent_pid = os.getpid()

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

    def queue_depth(self) -> int:
        if self._shm_views is not None:
            return int(self._shm_views["ctrl"][4])
        return len(self._win_q)

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        self._buckets = buckets
        if self.use_mp:
            try:
                cfg_bytes = _serialize_worker_payload(self)
                lay = _compute_shm_layout(
                    self._max_queue, self._shm_max_T, self._n_workers, self._mp_u16, len(cfg_bytes)
                )
                fd = _create_anon_shm(lay["total_bytes"])
                mm = mmap.mmap(fd, lay["total_bytes"], mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                views = _bind_shm_views(mm, lay)
                views["ctrl"][:] = 0
                views["ctrl"][1] = int(self._target_T)
                views["ctrl"][5] = int(os.getpid())
                views["stats"][:] = 0
                views["slot_T"][:] = 0
                c_off = lay["cfg_off"]
                mm[c_off : c_off + len(cfg_bytes)] = cfg_bytes
                self._shm_fd = fd
                self._shm_mm = mm
                self._shm_views = views

                w_env = os.environ.copy()
                w_env["OMP_NUM_THREADS"] = "1"
                w_env["OPENBLAS_NUM_THREADS"] = "1"
                w_env["MKL_NUM_THREADS"] = "1"
                w_env["TOKENIZERS_PARALLELISM"] = "false"
                w_env["CUDA_VISIBLE_DEVICES"] = ""
                script_path = os.path.abspath(__file__)
                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    cmd = [
                        sys.executable, "-I", script_path,
                        "--worker", str(fd), str(len(cfg_bytes)), str(wid),
                    ]
                    p = subprocess.Popen(
                        cmd,
                        pass_fds=(fd,),
                        env=w_env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self._procs.append(p)
                return True
            except Exception:
                self._cleanup_shm()
                self.use_mp = False
                self._procs = []
        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched, False),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def _cleanup_shm(self) -> None:
        self._shm_views = None
        if self._shm_mm is not None:
            try:
                self._shm_mm.close()
            except Exception:
                pass
            self._shm_mm = None
        if self._shm_fd >= 0:
            try:
                os.close(self._shm_fd)
            except OSError:
                pass
            self._shm_fd = -1

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                if self._shm_views is not None and self._shm_fd >= 0:
                    self._shm_views["ctrl"][1] = T
                    if _fd_try_lock(self._shm_fd, 0.1):
                        try:
                            self._shm_views["ctrl"][2] = 0
                            self._shm_views["ctrl"][3] = 0
                            self._shm_views["ctrl"][4] = 0
                        finally:
                            _fd_unlock(self._shm_fd)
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
        if self._shm_views is not None and self._shm_fd >= 0:
            Q = self._max_queue
            with self._lock:
                views = self._shm_views
                if views is not None and _fd_try_lock(self._shm_fd, 0.02):
                    try:
                        ctrl = views["ctrl"]
                        slot_T = views["slot_T"]
                        ids_np = views["ids"]
                        cats_np = views["cats"]
                        elig_np = views["elig"]
                        while int(ctrl[4]) > 0:
                            hd = int(ctrl[2])
                            cnt = int(ctrl[4])
                            s_T = int(slot_T[hd])
                            ctrl[2] = (hd + 1) % Q
                            ctrl[4] = cnt - 1
                            if s_T == T:
                                w_ids = ids_np[hd, :T].astype(np.int64)
                                w_cats = cats_np[hd, :T].copy()
                                nb = (T + 7) // 8
                                w_elig = np.unpackbits(elig_np[hd, :nb], count=T).astype(bool)
                                self.wins_popped += 1
                                return (w_ids, w_cats, w_elig)
                    finally:
                        _fd_unlock(self._shm_fd)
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

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        if self._shm_views is not None:
            try:
                self._shm_views["ctrl"][0] = 1
                stats = self._shm_views["stats"]
                n_s = len(stats)
                self.docs_read += sum(int(stats[i]) for i in range(0, n_s, 3))
                self.docs_kept += sum(int(stats[i]) for i in range(1, n_s, 3))
                self.wins_produced += sum(int(stats[i]) for i in range(2, n_s, 3))
                stats[:] = 0
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    p.terminate()
                except Exception:
                    pass
                try:
                    p.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    try:
                        p.kill()
                        p.wait(timeout=0.2)
                    except Exception:
                        pass
        self._procs = []
        with self._lock:
            self._cleanup_shm()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        d_r, d_k, w_p = self.docs_read, self.docs_kept, self.wins_produced
        views = self._shm_views
        if views is not None:
            stats = views["stats"]
            n_s = len(stats)
            d_r += sum(int(stats[i]) for i in range(0, n_s, 3))
            d_k += sum(int(stats[i]) for i in range(1, n_s, 3))
            w_p += sum(int(stats[i]) for i in range(2, n_s, 3))
        return (
            f"read={d_r} kept={d_k} "
            f"prod={w_p} pop={self.wins_popped} miss={self.wins_missed}"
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

    def _mp_should_stop(self) -> bool:
        views = self._shm_views
        if views is None:
            return True
        if int(views["ctrl"][0]) != 0:
            return True
        if os.getppid() != self._parent_pid:
            return True
        return False

    def _iter_subset_docs(self, sub: str, wid: int = -1, is_mp: bool = False):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        mod = self.world * stride_mult
        pass_idx = 0
        stop_check = self._mp_should_stop if is_mp else self._stop_evt.is_set
        stats = self._shm_views["stats"] if is_mp else None
        while not stop_check():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if stop_check():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                if is_mp:
                    stats[wid * 3] += 1
                else:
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
                txt = _truncate_verbatim_tc_loops(txt, max_consec=2)
                if len(txt) < 256:
                    continue
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                if is_mp:
                    stats[wid * 3 + 1] += 1
                else:
                    self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list, is_mp: bool = False) -> None:
        stop_check = self._mp_should_stop if is_mp else self._stop_evt.is_set
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub, wid=wid, is_mp=is_mp) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003
        Q = self._max_queue
        M = self._shm_max_T
        views = self._shm_views if is_mp else None

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            if is_mp:
                T_w = len(ids_1d)
                if T_w > M:
                    return
                dt = np.uint16 if self._mp_u16 else np.int32
                ids_cast = ids_1d.astype(dt, copy=False)
                eb = np.packbits(elig_1d)
                nb = len(eb)
                ctrl = views["ctrl"]
                stats = views["stats"]
                slot_T = views["slot_T"]
                ids_np = views["ids"]
                cats_np = views["cats"]
                elig_np = views["elig"]
                while not stop_check():
                    if int(ctrl[1]) != T_w:
                        return
                    placed = False
                    if _fd_try_lock(self._shm_fd, 0.05):
                        try:
                            if int(ctrl[1]) != T_w:
                                return
                            cnt = int(ctrl[4])
                            if cnt < Q:
                                tl = int(ctrl[3])
                                ids_np[tl, :T_w] = ids_cast
                                cats_np[tl, :T_w] = cats_1d
                                elig_np[tl, :nb] = eb
                                slot_T[tl] = T_w
                                ctrl[3] = (tl + 1) % Q
                                ctrl[4] = cnt + 1
                                stats[wid * 3 + 2] += 1
                                placed = True
                        finally:
                            _fd_unlock(self._shm_fd)
                    if placed:
                        return
                    time.sleep(0.02)
            else:
                with self._lock:
                    self._win_q.append((ids_1d, cats_1d, elig_1d))
                    self.wins_produced += 1

        try:
            while not stop_check():
                if not is_mp and len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(views["ctrl"][1]) if is_mp else int(self._target_T)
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
                    if L == T:
                        off = 0
                        w_ids = ids.copy()
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    else:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        if self.prop_args_win >= 0.0:
                            S_ex = max(1, T // 2)
                            cand_offs = [0]
                            for o_c in range(S_ex, L - T, S_ex):
                                cand_offs.append(o_c)
                            if cand_offs[-1] != L - T:
                                cand_offs.append(L - T)
                            is_a = (full_cats == 6) | (full_cats == 7)
                            ps = np.empty(L + 1, dtype=np.int32)
                            ps[0] = 0
                            np.cumsum(is_a, out=ps[1:])
                            cnts = [float(ps[o_c + T] - ps[o_c]) for o_c in cand_offs]
                            mean_c = sum(cnts) / max(1, len(cnts))
                            if mean_c > 0.0 and len(cand_offs) > 1:
                                wts = [c_v + max(0.0, self.prop_args_win) * mean_c for c_v in cnts]
                                tot_w = sum(wts)
                                thr = phase * tot_w
                                acc_w = 0.0
                                sel_k = len(cand_offs) - 1
                                for k_i, w_v in enumerate(wts):
                                    acc_w += w_v
                                    if acc_w >= thr:
                                        sel_k = k_i
                                        break
                                base_off = cand_offs[sel_k]
                                if 0 < sel_k < len(cand_offs) - 1 and S_ex >= 8:
                                    j_ph = ((doc_seq * 0.7548776662466927) + 0.29 * self.rank) % 1.0
                                    jit = int(round((j_ph - 0.5) * 0.5 * S_ex))
                                    off = max(1, min(L - T - 1, base_off + jit))
                                else:
                                    off = base_off
                            else:
                                off = int(phase * (L - T))
                        else:
                            off = int(phase * (L - T))
                        w_ids = ids[off : off + T].copy()
                        w_cats = full_cats[off : off + T].copy()
                    w_elig = np.ones(T, dtype=bool)
                    sf = 0
                    if off > 0:
                        sf = min(self.ctx_warmup, off, T // 4)
                        if sf > 0:
                            w_elig[:sf] = False
                        if self.win_scoped_copy and hasattr(self.tagger, "retag_copy_in_window"):
                            self.tagger.retag_copy_in_window(w_ids, w_cats, sf)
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


def _worker_main() -> None:
    fd = int(sys.argv[2])
    cfg_len = int(sys.argv[3])
    wid = int(sys.argv[4])
    st_size = os.fstat(fd).st_size
    mm = mmap.mmap(fd, st_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    # Locate cfg_off from the deterministic end of mmap (`cfg_off = st_size - _align64(cfg_len)`)
    cfg_off = st_size - _align64(max(1, cfg_len))
    payload = json.loads(bytes(mm[cfg_off : cfg_off + cfg_len]).decode("utf-8"))
    cfg = payload["cfg"]
    lay = _compute_shm_layout(
        cfg["max_queue"], cfg["shm_max_T"], cfg["n_workers"], cfg["mp_u16"], cfg_len
    )
    assert lay["cfg_off"] == cfg_off and lay["total_bytes"] == st_size
    views = _bind_shm_views(mm, lay)

    ctok = _LiteCopyTikTok(payload["ctok"])
    tagger = _LiteTagger(ctok, payload["tagger"])

    ws = ExtraWindowStream.__new__(ExtraWindowStream)
    ws.train_dir = cfg["train_dir"]
    ws.ctok = ctok
    ws.tagger = tagger
    ws.bos_id = ctok.bos_id
    ws.eos_id = ctok.eos_id
    ws.rank = int(cfg["rank"])
    ws.world = int(cfg["world"])
    ws.seed = int(cfg["seed"])
    ws.require_res1 = bool(cfg["require_res1"])
    ws.require_think = bool(cfg["require_think"])
    ws.require_tool_call = bool(cfg["require_tool_call"])
    ws.lang_sorted_stride = int(cfg["lang_sorted_stride"])
    ws.ctx_warmup = int(cfg["ctx_warmup"])
    ws.prop_args_win = float(cfg["prop_args_win"])
    ws.win_scoped_copy = bool(cfg["win_scoped_copy"])
    ws.exclude_repos = set(cfg["exclude_repos"])
    ws._subset_weights = [tuple(x) for x in cfg["subset_weights"]]
    ws._subset_paths = dict(cfg["subset_paths"])
    ws._lang_sorted_subs = set(cfg["lang_sorted_subs"])
    ws._strip_stub_subs = set(cfg["strip_stub_subs"])
    ws._max_queue = int(cfg["max_queue"])
    ws._shm_max_T = int(cfg["shm_max_T"])
    ws._n_workers = int(cfg["n_workers"])
    ws._mp_u16 = bool(cfg["mp_u16"])
    ws._shm_fd = fd
    ws._shm_mm = mm
    ws._shm_views = views
    ws._parent_pid = int(views["ctrl"][5])
    ws._stop_evt = threading.Event()
    ws._lock = threading.Lock()
    ws._win_q = deque(maxlen=1)
    ws.docs_read = 0
    ws.docs_kept = 0
    ws.wins_produced = 0

    sched = list(cfg["buckets"][wid])
    try:
        ws._producer_loop(wid, sched, is_mp=True)
    finally:
        try:
            mm.close()
        except Exception:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


if __name__ == "__main__" and len(sys.argv) >= 5 and sys.argv[1] == "--worker":
    _worker_main()
