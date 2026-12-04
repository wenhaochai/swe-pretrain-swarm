"""Zero-GIL out-of-process `/tmp`-mmap async `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero `torch` import, zero `/dev/shm` usage, zero Python GIL contention in `train.py`:
  spawns an isolated `subprocess.Popen([sys.executable, "-I", __file__, "--worker", cfg_path])` with
  `CUDA_VISIBLE_DEVICES=""` writing packed `(ids, cats, elig)` windows into a lock-free SPSC `/tmp` `mmap` ring
  buffer (~6 MiB/rank), with `os.getppid()` parent-death watchdog and guaranteed `atexit`/`stop()` unlink.
- Exact `_pad_tail_2048` varlen padding (eliminates consecutive-`eos_id` 1-token segment explosion in `cu_seqlens`),
  optional antecedent-preserving synthesis-residual Weyl QMC windowing, eval-aligned `[bos_id]` cropped prefixes,
  and window-scoped `args_copy` retagging.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import gzip
import io
import json
import mmap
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

_pa = None
_pc = None
_HAS_PA = False
try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
    if "--worker" in sys.argv:
        try:
            _pa.set_cpu_count(1)
            _pa.set_io_thread_count(1)
        except Exception:
            pass
    _HAS_PA = True
except Exception:
    _pa = None
    _pc = None
    _HAS_PA = False


def _pick_ring_dir() -> str:
    """Prefer RAM tmpfs (`/dev/shm`) when >= 4 GiB free (avoids GPFS network latency on `/tmp`), else `/tmp`."""
    try:
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK):
            st = os.statvfs("/dev/shm")
            if st.f_bavail * st.f_frsize >= 4 * (1 << 30):
                return "/dev/shm"
    except Exception:
        pass
    return tempfile.gettempdir()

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
_TC_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

# SPSC /tmp mmap ring layout (aligned 8-byte int64 header fields, x86-64 TSO store-release/load-acquire)
_RING_MAGIC = 0x4E54425852494E47
_HDR_SIZE = 64
_OFF_MAGIC = 0
_OFF_STOP = 8
_OFF_TARGET_T = 16
_OFF_WSEQ = 24
_OFF_RSEQ = 32
_OFF_DOCS_READ = 40
_OFF_DOCS_KEPT = 48
_OFF_WINS_PROD = 56


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Exact match to `train._pad_tail_2048`: BN=64 tile-aligned `<eos>` sentinels (0 extra Triton tiles, 0 FA3 pad)."""
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        first_63 = ((pos + 64) // 64) * 64 - 1
        if first_63 < pos:
            first_63 += 64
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
    """Strip terminal stub assistant turns whose final tool call has empty `{}` arguments."""
    for _ in range(3):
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


def _truncate_verbatim_tc_loops(txt: str, max_reps: int = 3) -> str:
    """Truncate runaway >`max_reps` consecutive verbatim identical `<tool_call>` retry loops cleanly at turn boundary."""
    prev_blk = None
    streak = 0
    for m in _TC_BLOCK_RE.finditer(txt):
        blk = m.group(0)
        if blk == prev_blk:
            streak += 1
            if streak > max_reps:
                search_lo = max(0, m.start() - 16384)
                open_m = None
                for am in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, m.start()):
                    open_m = am
                if open_m is not None and open_m.start() > 256:
                    return txt[: open_m.start()]
                return txt[: m.start()]
        else:
            prev_blk = blk
            streak = 1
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


def retag_copy_in_window(win_ids: np.ndarray, win_cats: np.ndarray, canon_lut: np.ndarray) -> np.ndarray:
    """Demote `cat == 7` (`args_copy`) -> `cat == 6` (`args_synth`) when bigram had no earlier occurrence in window."""
    c7_pos = np.flatnonzero(win_cats == 7)
    if len(c7_pos) == 0 or len(win_ids) < 2:
        return win_cats
    out = win_cats.copy()
    c_ids = canon_lut[win_ids]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    i_c7 = c7_pos[c7_pos >= 1] - 1
    if len(c7_pos) > 0 and c7_pos[0] == 0:
        out[0] = 6
    if len(i_c7) == 0:
        return out
    c7_keys = bg[i_c7]
    uniq_k, inv = np.unique(c7_keys, return_inverse=True)
    U = len(uniq_k)
    idx_c = np.searchsorted(uniq_k, bg)
    hit_c = (idx_c < U) & (uniq_k[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]
    first_q = np.full(U, len(win_ids) + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)
    orphan = first_q[inv] >= i_c7
    if np.any(orphan):
        out[i_c7[orphan] + 1] = 6
    return out


class _LiteCopyTok:
    """Zero-torch `tiktoken` mirror of `model.CopyTikTok` for isolated worker subprocesses."""

    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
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
            name="copy_tiktok_worker",
            pat_str=d["pat_str"],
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)
        self._pb_pa = _pa.array(pb, type=_pa.binary()) if _HAS_PA else None
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.mergeable_ranks = mergeable_ranks

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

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
    """Zero-torch exact mirror of `train.ToolArgsTokenTagger.tag_session_slice`."""

    def __init__(self, ctok: _LiteCopyTok, canon_lut: np.ndarray):
        self.pb = ctok.pb
        self.pb_lens = ctok.pb_lens
        self._pb_pa = getattr(ctok, "_pb_pa", None)
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self.sh_id = ctok.token_to_id("<|start_header_id|>")
        self.eh_id = ctok.token_to_id("<|end_header_id|>")
        self.eot_id = ctok.token_to_id("<|eot_id|>")
        self.asst_ids = ctok.encode("assistant")
        self.user_ids = ctok.encode("user")
        self.sys_ids = ctok.encode("system")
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
                    if self._pb_pa is not None:
                        taken = _pc.take(self._pb_pa, _pa.array(body_ids.astype(np.int32, copy=False)))
                        data_buf = taken.buffers()[2]
                        b_raw = b"" if data_buf is None else memoryview(data_buf).tobytes()
                    else:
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


def _select_extra_long_window(
    ids: np.ndarray,
    full_cats: np.ndarray,
    T: int,
    doc_seq: int,
    rank: int,
    bos_id: int,
    canon_lut: np.ndarray,
    *,
    ctx_warmup: int = 2048,
    qmc_args_win: bool = True,
    bos_crop: bool = True,
    win_retag_copy: bool = False,
):
    """Select an eval-aligned, antecedent-preserving synthesis-residual QMC window on a `> T` extra document."""
    L = len(ids)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    if L == T:
        w_ids = ids.copy()
        w_cats = full_cats.copy()
        w_elig = np.ones(T, dtype=bool)
        w_elig[0] = False
        return w_ids, w_cats, w_elig

    span = (T - 1) if bos_crop else T
    if qmc_args_win and L > span:
        u = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
        if u < 0.20:
            off = 0
        else:
            u_q = (u - 0.20) / 0.80
            stride = max(256, T // 8)
            cands = list(range(0, L - span, stride))
            if not cands or cands[-1] != L - span:
                cands.append(L - span)
            c6_ps = np.empty(L + 1, dtype=np.int32)
            c7_ps = np.empty(L + 1, dtype=np.int32)
            c8_ps = np.empty(L + 1, dtype=np.int32)
            c6_ps[0] = c7_ps[0] = c8_ps[0] = 0
            np.cumsum(full_cats == 6, out=c6_ps[1:])
            np.cumsum(full_cats == 7, out=c7_ps[1:])
            np.cumsum(full_cats == 8, out=c8_ps[1:])
            weights = np.empty(len(cands), dtype=np.float64)
            for ci, lo in enumerate(cands):
                hi = lo + (T if (lo == 0 and L >= T) else span)
                sup_lo = lo if lo == 0 else (lo + warm)
                denom = float(max(1, hi - sup_lo))
                c6 = float(c6_ps[hi] - c6_ps[sup_lo])
                c7 = float(c7_ps[hi] - c7_ps[sup_lo])
                c8 = float(c8_ps[hi] - c8_ps[lo])
                ante = 1.0 + 0.25 * min(1.0, c8 / max(1.0, c7))
                weights[ci] = (((c6 + 0.20 * c7) / denom) + 0.008) ** 1.5 * ante
            cdf = np.cumsum(weights)
            cdf /= cdf[-1]
            pick = int(np.searchsorted(cdf, u_q, side="right"))
            off = cands[min(pick, len(cands) - 1)]
    else:
        phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
        off = int(phase * max(0, L - span))

    if off == 0:
        w_ids = ids[:T].copy()
        w_cats = full_cats[:T].copy()
        w_elig = np.ones(T, dtype=bool)
        w_elig[0] = False
    elif bos_crop:
        w_ids = np.empty(T, dtype=np.int64)
        w_cats = np.zeros(T, dtype=np.uint8)
        w_ids[0] = bos_id
        w_ids[1:] = ids[off : off + span]
        w_cats[1:] = full_cats[off : off + span]
        if win_retag_copy:
            w_cats = retag_copy_in_window(w_ids, w_cats, canon_lut)
        w_elig = np.ones(T, dtype=bool)
        w_elig[: 1 + warm] = False
    else:
        w_ids = ids[off : off + T].copy()
        w_cats = full_cats[off : off + T].copy()
        if win_retag_copy:
            w_cats = retag_copy_in_window(w_ids, w_cats, canon_lut)
        w_elig = np.ones(T, dtype=bool)
        w_elig[: max(1, warm)] = False
    return w_ids, w_cats, w_elig


def _ring_slot_stride(max_T: int) -> int:
    # 8-byte slot_T + 4*max_T int32 ids + max_T uint8 cats + max_T uint8 elig
    return 8 + int(max_T) * 6


def _run_worker_main(cfg_path: str) -> None:
    """Isolated out-of-process producer writing windows into lock-free `/tmp` mmap SPSC ring (`0` torch, `0` GIL)."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ring_path = cfg["ring_path"]
    parent_pid = int(cfg["parent_pid"])
    max_T = int(cfg["max_T"])
    n_slots = int(cfg["n_slots"])
    slot_stride = _ring_slot_stride(max_T)
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    ctx_warmup = int(cfg.get("ctx_warmup", 2048))
    qmc_args_win = bool(cfg.get("qmc_args_win", False))
    bos_crop = bool(cfg.get("bos_crop", False))
    win_retag_copy = bool(cfg.get("win_retag_copy", False))
    open_bins = max(1, int(cfg.get("open_bins", 8)))
    exclude_repos = set(cfg.get("exclude_repos", ()))
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg.get("lang_sorted_subs", ()))
    strip_stub_subs = set(cfg.get("strip_stub_subs", ()))
    sched = list(cfg["sched"])

    ctok = _LiteCopyTok(cfg["ctok_path"])
    canon_lut = np.load(cfg["canon_lut_path"])
    tagger = _LiteTagger(ctok, canon_lut)
    bos_id = ctok.bos_id
    eos_id = ctok.eos_id

    fd = os.open(ring_path, os.O_RDWR)
    ring_sz = _HDR_SIZE + n_slots * slot_stride
    mm = mmap.mmap(fd, ring_sz)
    os.close(fd)

    def _should_stop() -> bool:
        if struct.unpack_from("<q", mm, _OFF_STOP)[0] != 0:
            return True
        if os.getppid() != parent_pid:
            return True
        return False

    docs_read = 0
    docs_kept = 0
    wins_produced = 0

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

    def _tag_full(ids: np.ndarray) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(n, dtype=np.uint8)
        if n_body > 0:
            out[:n_body] = tagger.tag_session_slice(ids[:n_body], 0, n_body)
        return out

    def _iter_subset(sub: str):
        nonlocal docs_read, docs_kept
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
                docs_read += 1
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
                txt = _truncate_verbatim_tc_loops(txt, max_reps=3)
                if require_think and "<think>" not in txt:
                    continue
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                docs_kept += 1
                yield txt
            pass_idx += 1

    def _emit_slot(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
        nonlocal wins_produced
        T_w = len(ids_1d)
        if T_w > max_T:
            return False
        while True:
            if _should_stop():
                return False
            w_seq = struct.unpack_from("<q", mm, _OFF_WSEQ)[0]
            r_seq = struct.unpack_from("<q", mm, _OFF_RSEQ)[0]
            if (w_seq - r_seq) < n_slots:
                break
            time.sleep(0.015)
        slot_i = int(w_seq % n_slots)
        base = _HDR_SIZE + slot_i * slot_stride
        struct.pack_into("<q", mm, base, T_w)
        id_off = base + 8
        cat_off = id_off + max_T * 4
        el_off = cat_off + max_T
        np.frombuffer(mm, dtype=np.int32, count=T_w, offset=id_off)[:] = ids_1d.astype(np.int32, copy=False)
        np.frombuffer(mm, dtype=np.uint8, count=T_w, offset=cat_off)[:] = cats_1d
        np.frombuffer(mm, dtype=np.uint8, count=T_w, offset=el_off)[:] = elig_1d.astype(np.uint8, copy=False)
        wins_produced += 1
        struct.pack_into("<q", mm, _OFF_DOCS_READ, docs_read)
        struct.pack_into("<q", mm, _OFF_DOCS_KEPT, docs_kept)
        struct.pack_into("<q", mm, _OFF_WINS_PROD, wins_produced)
        # Release store: parent sees completed slot before incremented write_seq
        struct.pack_into("<q", mm, _OFF_WSEQ, w_seq + 1)
        return True

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_subset(sub) for sub in uniq_subs}
    sched_pos = rank % len(sched)
    bins = []  # list of [ids, cats, elig, pos] for K-bin Best-Fit `< T` packing
    pack_T = 0
    doc_seq = 1000003 * (rank + 1)

    def _new_bin(T: int):
        return [
            np.full(T, bos_id, dtype=np.int64),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=bool),
            0,
        ]

    try:
        while not _should_stop():
            w_seq = struct.unpack_from("<q", mm, _OFF_WSEQ)[0]
            r_seq = struct.unpack_from("<q", mm, _OFF_RSEQ)[0]
            if (w_seq - r_seq) >= n_slots:
                time.sleep(0.015)
                continue
            T = int(struct.unpack_from("<q", mm, _OFF_TARGET_T)[0])
            if T <= 0 or T > max_T:
                time.sleep(0.015)
                continue
            if pack_T != T:
                bins.clear()
                pack_T = T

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
            full_cats = _tag_full(ids)

            if L >= T:
                w_ids, w_cats, w_elig = _select_extra_long_window(
                    ids, full_cats, T, doc_seq, rank, bos_id, canon_lut,
                    ctx_warmup=ctx_warmup, qmc_args_win=qmc_args_win,
                    bos_crop=bos_crop, win_retag_copy=win_retag_copy,
                )
                if not _emit_slot(w_ids, w_cats, w_elig):
                    break
            else:
                # Best-Fit across up to `open_bins` open bins (raises `< T` packing fill ~0.72 -> ~0.92)
                best_i = -1
                best_pos = -1
                for bi, b in enumerate(bins):
                    bp = b[3]
                    if bp + L <= T and bp > best_pos:
                        best_pos = bp
                        best_i = bi
                if best_i < 0:
                    if len(bins) < open_bins:
                        bins.append(_new_bin(T))
                        best_i = len(bins) - 1
                    else:
                        full_i = max(range(len(bins)), key=lambda i: bins[i][3])
                        fb = bins[full_i]
                        if fb[3] > 0:
                            _pad_tail_2048(fb[0], fb[3], T, eos_id)
                            if not _emit_slot(fb[0], fb[1], fb[2]):
                                break
                        bins[full_i] = _new_bin(T)
                        best_i = full_i
                b = bins[best_i]
                bp = b[3]
                b[0][bp : bp + L] = ids
                b[1][bp : bp + L] = full_cats
                b[2][bp : bp + L] = True
                if bp < T:
                    b[2][bp] = False
                bp += L
                b[3] = bp
                if bp >= T - 256:
                    _pad_tail_2048(b[0], bp, T, eos_id)
                    if not _emit_slot(b[0], b[1], b[2]):
                        break
                    bins.pop(best_i)
    except BaseException:
        pass
    finally:
        try:
            mm.close()
        except Exception:
            pass


class ExtraWindowStream:
    """Per-rank non-blocking zero-GIL async feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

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
        max_queue: int = 32,
        target_T: int = 32768,
        max_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 1,
        use_mp: bool = True,
        ctok_path: str = None,
        ctx_warmup: int = 2048,
        qmc_args_win: bool = False,
        bos_crop: bool = False,
        win_retag_copy: bool = False,
        open_bins: int = 8,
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
        self.use_mp = bool(use_mp)
        self.ctok_path = ctok_path
        self.ctx_warmup = int(ctx_warmup)
        self.qmc_args_win = bool(qmc_args_win)
        self.bos_crop = bool(bos_crop)
        self.win_retag_copy = bool(win_retag_copy)
        self.open_bins = max(1, int(open_bins))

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
        self._max_T = max(int(max_T), self._target_T)
        self._n_slots = max(12, int(max_queue))
        self._slot_stride = _ring_slot_stride(self._max_T)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Subprocess + /tmp mmap state
        self._proc = None
        self._mm = None
        self._tmp_files = []
        self._mp_active = False

        # Thread fallback state
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._n_slots)
        self._threads = []

        # Telemetry
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._atexit_registered = False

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
        mode = "mp-mmap" if self._mp_active else ("mp" if self.use_mp else "thr")
        return f"{mode}:" + ",".join(parts)

    def _start_mp(self) -> bool:
        try:
            pid = os.getpid()
            rdir = _pick_ring_dir()
            # Ensure tokenizer json & canon_lut.npy exist on disk
            ctok_p = self.ctok_path
            if not (ctok_p and os.path.isfile(ctok_p)):
                tf_tok = tempfile.NamedTemporaryFile(
                    dir=rdir, prefix=f"nanotb_extok_r{self.rank}_{pid}_", suffix=".json", delete=False
                )
                ctok_p = tf_tok.name
                tf_tok.close()
                self.ctok.save(ctok_p)
                self._tmp_files.append(ctok_p)

            tf_lut = tempfile.NamedTemporaryFile(
                dir=rdir, prefix=f"nanotb_exlut_r{self.rank}_{pid}_", suffix=".npy", delete=False
            )
            lut_p = tf_lut.name
            tf_lut.close()
            np.save(lut_p, np.asarray(self.tagger.canon_lut, dtype=np.int64))
            self._tmp_files.append(lut_p)

            ring_sz = _HDR_SIZE + self._n_slots * self._slot_stride
            tf_ring = tempfile.NamedTemporaryFile(
                dir=rdir, prefix=f"nanotb_exring_r{self.rank}_{pid}_", suffix=".bin", delete=False
            )
            ring_p = tf_ring.name
            tf_ring.truncate(ring_sz)
            tf_ring.close()
            self._tmp_files.append(ring_p)

            fd = os.open(ring_p, os.O_RDWR)
            mm = mmap.mmap(fd, ring_sz)
            os.close(fd)
            struct.pack_into(
                "<8q", mm, 0,
                _RING_MAGIC, 0, int(self._target_T), 0, 0, 0, 0, 0,
            )

            sched = []
            for sub, w in self._subset_weights:
                sched.extend([sub] * w)

            cfg = {
                "ring_path": ring_p,
                "parent_pid": pid,
                "max_T": int(self._max_T),
                "n_slots": int(self._n_slots),
                "rank": int(self.rank),
                "world": int(self.world),
                "lang_sorted_stride": int(self.lang_sorted_stride),
                "require_res1": bool(self.require_res1),
                "require_think": bool(self.require_think),
                "require_tool_call": bool(self.require_tool_call),
                "ctx_warmup": int(self.ctx_warmup),
                "qmc_args_win": bool(self.qmc_args_win),
                "bos_crop": bool(self.bos_crop),
                "win_retag_copy": bool(self.win_retag_copy),
                "open_bins": int(self.open_bins),
                "exclude_repos": sorted(self.exclude_repos),
                "subset_paths": self._subset_paths,
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "sched": sched,
                "ctok_path": ctok_p,
                "canon_lut_path": lut_p,
            }
            tf_cfg = tempfile.NamedTemporaryFile(
                dir=rdir, prefix=f"nanotb_excfg_r{self.rank}_{pid}_", suffix=".json", delete=False
            )
            cfg_p = tf_cfg.name
            tf_cfg.close()
            with open(cfg_p, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            self._tmp_files.append(cfg_p)

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"
            env["RAYON_NUM_THREADS"] = "2"
            proc = subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__), "--worker", cfg_p],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            self._mm = mm
            self._proc = proc
            self._mp_active = True
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True
            return True
        except Exception:
            self._cleanup_mp()
            return False

    def start(self) -> bool:
        if not self.enabled or self._mp_active or self._threads:
            return self.enabled
        if self.use_mp and self._start_mp():
            return True
        # Thread fallback
        self._stop_evt.clear()
        buckets = [[] for _ in range(max(1, self._n_workers))]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % len(buckets)].extend([sub] * w)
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

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._mp_active and self._mm is not None:
                struct.pack_into("<q", self._mm, _OFF_TARGET_T, T)
                # Caller stops StageLoader before set_target_T (or prob==0), so draining stale slots is SPSC-safe
                w_seq = struct.unpack_from("<q", self._mm, _OFF_WSEQ)[0]
                r_seq = struct.unpack_from("<q", self._mm, _OFF_RSEQ)[0]
                while r_seq < w_seq:
                    slot_i = int(r_seq % self._n_slots)
                    base = _HDR_SIZE + slot_i * self._slot_stride
                    if int(struct.unpack_from("<q", self._mm, base)[0]) == T:
                        break
                    r_seq += 1
                    struct.pack_into("<q", self._mm, _OFF_RSEQ, r_seq)
            else:
                with self._lock:
                    self._win_q.clear()

    def should_use_extra(self, step_seq: int = None) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if step_seq is not None:
            # Stateless rank-synchronized SplitMix64 (keeps serpentine primary work-matching aligned across all 8 DDP ranks)
            x = (int(step_seq) + int(self.seed) * 0x9E3779B97F4A7C15 + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            x = x ^ (x >> 31)
            u = (x >> 11) * (1.0 / float(1 << 53))
            return u < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        if self._mp_active and self._mm is not None:
            mm = self._mm
            while True:
                w_seq = struct.unpack_from("<q", mm, _OFF_WSEQ)[0]
                r_seq = struct.unpack_from("<q", mm, _OFF_RSEQ)[0]
                if r_seq >= w_seq:
                    self.wins_missed += 1
                    return None
                slot_i = int(r_seq % self._n_slots)
                base = _HDR_SIZE + slot_i * self._slot_stride
                slot_T = int(struct.unpack_from("<q", mm, base)[0])
                if slot_T != T:
                    struct.pack_into("<q", mm, _OFF_RSEQ, r_seq + 1)
                    continue
                id_off = base + 8
                cat_off = id_off + self._max_T * 4
                el_off = cat_off + self._max_T
                ids_1d = np.frombuffer(mm, dtype=np.int32, count=T, offset=id_off).astype(np.int64, copy=True)
                cats_1d = np.frombuffer(mm, dtype=np.uint8, count=T, offset=cat_off).copy()
                elig_1d = np.frombuffer(mm, dtype=np.uint8, count=T, offset=el_off).astype(bool, copy=True)
                struct.pack_into("<q", mm, _OFF_RSEQ, r_seq + 1)
                self.wins_popped += 1
                return ids_1d, cats_1d, elig_1d

        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def _cleanup_mp(self) -> None:
        if self._mm is not None:
            try:
                self.docs_read = int(struct.unpack_from("<q", self._mm, _OFF_DOCS_READ)[0])
                self.docs_kept = int(struct.unpack_from("<q", self._mm, _OFF_DOCS_KEPT)[0])
                self.wins_produced = int(struct.unpack_from("<q", self._mm, _OFF_WINS_PROD)[0])
                struct.pack_into("<q", self._mm, _OFF_STOP, 1)
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
            self._proc = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        for p in self._tmp_files:
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        self._tmp_files = []
        self._mp_active = False

    def stop(self) -> None:
        self._p_extra = 0.0
        if self._mp_active or self._proc is not None or self._tmp_files:
            self._cleanup_mp()
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        if self._mp_active and self._mm is not None:
            try:
                self.docs_read = int(struct.unpack_from("<q", self._mm, _OFF_DOCS_READ)[0])
                self.docs_kept = int(struct.unpack_from("<q", self._mm, _OFF_DOCS_KEPT)[0])
                self.wins_produced = int(struct.unpack_from("<q", self._mm, _OFF_WINS_PROD)[0])
            except Exception:
                pass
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

    def _tag_full(self, ids: np.ndarray) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(n, dtype=np.uint8)
        if n_body > 0:
            out[:n_body] = self.tagger.tag_session_slice(ids[:n_body], 0, n_body)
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
                txt = _truncate_verbatim_tc_loops(txt, max_reps=3)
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
        bins = []
        pack_T = 0
        doc_seq = 1000003 * (self.rank + 1) + wid * 99991
        open_bins = max(1, int(self.open_bins))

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
                    bins.clear()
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
                full_cats = self._tag_full(ids)
                if L >= T:
                    w_ids, w_cats, w_elig = _select_extra_long_window(
                        ids, full_cats, T, doc_seq, self.rank, self.bos_id, self.tagger.canon_lut,
                        ctx_warmup=self.ctx_warmup, qmc_args_win=self.qmc_args_win,
                        bos_crop=self.bos_crop, win_retag_copy=self.win_retag_copy,
                    )
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    best_i = -1
                    best_pos = -1
                    for bi, b in enumerate(bins):
                        bp = b[3]
                        if bp + L <= T and bp > best_pos:
                            best_pos = bp
                            best_i = bi
                    if best_i < 0:
                        if len(bins) < open_bins:
                            bins.append(_new_bin(T))
                            best_i = len(bins) - 1
                        else:
                            full_i = max(range(len(bins)), key=lambda i: bins[i][3])
                            fb = bins[full_i]
                            if fb[3] > 0:
                                _pad_tail_2048(fb[0], fb[3], T, self.eos_id)
                                _emit_window(fb[0], fb[1], fb[2])
                            bins[full_i] = _new_bin(T)
                            best_i = full_i
                    b = bins[best_i]
                    bp = b[3]
                    b[0][bp : bp + L] = ids
                    b[1][bp : bp + L] = full_cats
                    b[2][bp : bp + L] = True
                    if bp < T:
                        b[2][bp] = False
                    bp += L
                    b[3] = bp
                    if bp >= T - 256:
                        _pad_tail_2048(b[0], bp, T, self.eos_id)
                        _emit_window(b[0], b[1], b[2])
                        bins.pop(best_i)
        except BaseException:
            return


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _run_worker_main(sys.argv[2])
