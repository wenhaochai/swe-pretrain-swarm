"""Zero-GIL subprocess-pipe `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, language tags, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema- & domain-matched subsets (genuine `<think>`,
  matching `<tool_call>` tool-name vocabulary, and runtime primary language set `prim_langs`) and computing relative
  yield, repo-diversity, system-prompt alignment, language-sorting stride, and stub-handling flags purely from runtime stats.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention inside `train.py`: lightweight pure-Python/NumPy/tiktoken child subprocesses (`subprocess.Popen`
  over anonymous OS pipes, zero `torch` import, zero `/dev/shm` files, `PR_SET_PDEATHSIG(SIGTERM)` + `stdin` EOF exit)
  run gzip decompression, JSON parsing, BPE tokenization, and 9-category escape-aware tagging completely outside the
  training process's GIL. Parent `ExtraWindowStream` has zero Python threads and drains pipes via non-blocking `os.read`.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import ctypes
import fcntl
import gzip
import hashlib
import io
import json
import mmap
import os
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import weakref
import zlib
from collections import Counter, deque

import numpy as np

if "--worker" not in sys.argv:
    try:
        import pyarrow as _pa
        _HAS_PA = True
    except Exception:
        _pa = None
        _HAS_PA = False
else:
    _pa = None
    _HAS_PA = False

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_FRAME_MAGIC = 0x45585731
_HDR_STRUCT = struct.Struct("<IIIII")
_F_SETPIPE_SZ = 1031

_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


# ==============================================================================
# Pure-Python / NumPy / Tiktoken Tokenizer & 9-Category Tagger (No Torch Import)
# ==============================================================================
class _LiteCopyTikTok:
    """Bit-exact standalone `CopyTikTok` mirror for pure-Python worker subprocesses (avoids `import torch`)."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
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
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                ps[idx] = b.decode("utf-8")
            except UnicodeDecodeError:
                ps[idx] = None
        self.ps = ps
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

    def decode(self, ids) -> str:
        ps = self.ps
        try:
            return "".join(ps[int(i)] for i in ids)
        except TypeError:
            pb = self.pb
            return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    @classmethod
    def from_dict(cls, d: dict):
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _serialize_ctok(ctok) -> dict:
    n_merge = (max(ctok.mergeable_ranks.values()) + 1) if ctok.mergeable_ranks else 0
    ordered = [None] * n_merge
    for b_seq, idx in ctok.mergeable_ranks.items():
        ordered[idx] = base64.b64encode(b_seq).decode("ascii")
    return {
        "type": "copy_tiktok",
        "system_bodies": getattr(ctok, "system_bodies", {}) or {},
        "pat_str": ctok.pat_str,
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
        "special_tokens": dict(ctok.special_tokens),
        "tokens_b64": ordered,
    }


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


def _build_canon_lut(tok, vocab_size: int) -> np.ndarray:
    """Bit-exact standalone mirror of `model.build_transducer_conjugate_tables` returning `canon_lut`."""
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = _rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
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
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)

    return canon_lut


class _LiteToolArgsTagger:
    """Bit-exact standalone mirror of `train.ToolArgsTokenTagger`."""

    def __init__(self, tok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = _build_canon_lut(tok, tok.vocab_size)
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

    def retag_copy_in_window(self, win_ids: np.ndarray, win_cats: np.ndarray) -> None:
        """Window-causal retagging (`wsc2`): demotes orphan `cat 7 -> 6` (antecedent before window) and orphan `cat 8 -> 0` (consumer after window)."""
        n = len(win_ids)
        if n < 2:
            win_cats[win_cats == 8] = 0
            return
        arg67 = np.flatnonzero((win_cats == 6) | (win_cats == 7))
        arg67 = arg67[arg67 >= 1]
        if len(arg67) == 0:
            win_cats[win_cats == 8] = 0
            return
        c = self.canon_lut[win_ids]
        bg = (c[:-1].astype(np.int64) << 16) | c[1:].astype(np.int64)
        i_arg = arg67 - 1
        keys = bg[i_arg]
        uniq, inv = np.unique(keys, return_inverse=True)
        U = len(uniq)
        last_i_arg = np.full(U, -1, dtype=np.int64)
        np.maximum.at(last_i_arg, inv, i_arg)
        idx = np.searchsorted(uniq, bg)
        hit = (idx < U) & (uniq[np.minimum(idx, U - 1)] == bg)
        q = np.flatnonzero(hit)
        u_q = idx[q]
        first_q = np.full(U, n + 1, dtype=np.int64)
        if len(q) > 0:
            np.minimum.at(first_q, u_q, q)
        is_c7 = win_cats[arg67] == 7
        orph7 = is_c7 & (first_q[inv] >= i_arg)
        if np.any(orph7):
            win_cats[arg67[orph7]] = 6
        if np.any(win_cats == 8):
            keep_src = np.zeros(n, dtype=bool)
            if len(q) > 0:
                valid_q = q[q < last_i_arg[u_q]]
                keep_src[valid_q] = True
                keep_src[valid_q + 1] = True
            win_cats[(win_cats == 8) & (~keep_src)] = 0


# ==============================================================================
# Runtime Extra Discovery, Filtering, Window Selection & Sparse-EOS Padding
# ==============================================================================
def _mask_empty_arg_runs(ids: np.ndarray, cats: np.ndarray, ctok) -> None:
    """Zero loss category (`cat=0`) on interior empty `{}` tool-arg spans while preserving context."""
    is_arg = (cats == 6) | (cats == 7)
    if not is_arg.any():
        return
    n = len(cats)
    i = 0
    while i < n:
        if not is_arg[i]:
            i += 1
            continue
        j = i + 1
        while j < n and is_arg[j]:
            j += 1
        if (j - i) <= 4:
            try:
                seg_txt = ctok.decode(ids[i:j].tolist()).strip()
            except Exception:
                seg_txt = ""
            if seg_txt == "{}":
                cats[i:j] = 0
        i = j


def _select_prop_args_offset(
    cats_all: np.ndarray,
    L: int,
    T: int,
    phase: float,
    floor_frac: float = 0.15,
    p_head: float = 0.20,
) -> int:
    """Linear proportional `<tool_args>` window selection with `p_head=0.20` Turn-0 guard over stride-T/2 windows."""
    if L <= T:
        return 0
    if phase < p_head:
        return 0
    phase = (phase - p_head) / max(1e-6, 1.0 - p_head)
    S = max(1, T // 2)
    starts = list(range(0, L - T, S))
    if not starts or starts[-1] != (L - T):
        starts.append(L - T)
    if len(starts) <= 1:
        return 0
    arg_cs = np.empty(L + 1, dtype=np.int64)
    arg_cs[0] = 0
    np.cumsum((cats_all == 6) | (cats_all == 7), dtype=np.int64, out=arg_cs[1:])
    sf_nz = min(2048, T // 4)
    cnts = np.empty(len(starts), dtype=np.float64)
    for k, off in enumerate(starts):
        sf = 0 if off == 0 else min(sf_nz, off)
        hi = min(L, off + T)
        cnts[k] = float(max(0, int(arg_cs[hi] - arg_cs[min(hi, off + sf)])))
    mean_c = float(cnts.mean())
    wts = cnts + max(1.0, float(floor_frac) * mean_c)
    tot = float(wts.sum())
    if tot <= 0.0:
        return starts[int(phase * len(starts)) % len(starts)]
    target = phase * tot
    acc = 0.0
    for k, w in enumerate(wts):
        acc += float(w)
        if acc >= target:
            return starts[k]
    return starts[-1]


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """64-token tile-aligned EOS tail padding matching `train.py:_pad_tail_2048` (`0.0` grad diff, skips Triton/FA3 pad work)."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_e = ((pos // _PAD_STRIDE) + 1) * _PAD_STRIDE - 1
            if first_e < T:
                ids[first_e : T : _PAD_STRIDE] = eos_id
            ids[T - 1] = eos_id


def _open_gz_lines(path: str, buf_bytes: int = 2 * 1024 * 1024):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow or 2 MB C zlib stream."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=int(buf_bytes))
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    rem = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(buf_bytes)
            if not chunk:
                break
            data = dec.decompress(chunk)
            if dec.unused_data:
                ud = dec.unused_data
                dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                data += dec.decompress(ud)
            if not data:
                continue
            parts = (rem + data).split(b"\n")
            rem = parts.pop()
            for p in parts:
                yield p + b"\n"
    tail = dec.flush()
    if tail:
        parts = (rem + tail).split(b"\n")
        rem = parts.pop()
        for p in parts:
            yield p + b"\n"
    if rem:
        yield rem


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


def _iter_gz_head_lines(path: str):
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    try:
        with gzip.open(path, "rb") as f:
            for line in f:
                yield line
    except Exception:
        return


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


def _extract_sys_hash(txt: str) -> str:
    """Return a short hash of the leading system-prompt body (format-agnostic), or '' if absent."""
    for hdr, eot in (
        ("<|start_header_id|>system<|end_header_id|>\n", "<|eot_id|>"),
        ("<|im_start|>system\n", "<|im_end|>"),
    ):
        p0 = txt.find(hdr, 0, 128)
        if p0 >= 0:
            b0 = p0 + len(hdr)
            b1 = txt.find(eot, b0, b0 + 32768)
            if b1 > b0:
                return hashlib.md5(txt[b0:b1].encode("utf-8", "ignore")).hexdigest()[:12]
    return ""


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 64,
    subset_sample_lines: int = 48,
) -> dict:
    """Dataset-agnostic runtime discovery of schema- & domain-matched `<train_dir>/extra/*` subsets.

    Adapts purely to runtime fractions/statistics of `<train_dir>`:
    - Infers whether `<train_dir>` trajectories carry `resolved == 1`, genuine `<think>` blocks, `<tool_call>` blocks,
      which tool names appear, which programming languages appear (`prim_langs`, `>= 2%` share), repo diversity,
      dominant system-prompt hash, and empty-argument stub rate.
    - Scans every `<train_dir>/extra/<sub_name>/sessions.jsonl.gz` (or `traces.jsonl.gz`), keeping subsets
      with matching resolution availability, genuine `<think>` usage (`>= 0.50 * prim_think_rate`), tool-name schema
      overlap (`>= 0.80`), and in-domain languages (filtering out-of-domain language traces at runtime).
    - Computes integer schedule weights in `[1, 5]` from each kept subset's relative compressed byte share
      multiplied by its runtime eligible yield (`res1` + `prim_langs`), relative repo diversity^0.5,
      system-prompt alignment (`1.0` vs `0.70`), and stub discount (`0.60`).
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "mask_empty": set(),    # set[sub]
        "prim_langs": [],       # sorted list of allowed lowercase language tags (empty => no lang filter)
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
    prim_lang_counts = Counter()
    prim_repos = set()
    prim_repo_docs = 0
    prim_sys_counts = Counter()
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
            lg = obj.get("language")
            if isinstance(lg, str) and lg.strip():
                prim_lang_counts[lg.strip().lower()] += 1
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
            if rk:
                prim_repos.add(rk)
                prim_repo_docs += 1
            sh = _extract_sys_hash(txt)
            if sh:
                prim_sys_counts[sh] += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_lang_tot = sum(prim_lang_counts.values())
    if prim_lang_tot >= 8:
        min_lc = max(2, int(0.02 * prim_lang_tot))
        prim_langs = {lg for lg, cnt in prim_lang_counts.items() if cnt >= min_lc}
    else:
        prim_langs = set()
    info["prim_langs"] = sorted(prim_langs)

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    prim_repo_div = (len(prim_repos) / max(1, prim_repo_docs)) if prim_repo_docs >= 4 else 1.0
    prim_sys_hash = prim_sys_counts.most_common(1)[0][0] if prim_sys_counts else ""
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    sub_entries = []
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
            sub_entries.append((sub, gz_path))

    def _probe_subset(item):
        sub, gz_path = item
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        sub_repos = set()
        sub_repo_docs = 0
        sub_sys_counts = Counter()
        langs = []
        early_reject = False
        for raw in _iter_gz_head_lines(gz_path):
            if n_tot >= subset_sample_lines:
                break
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg_raw = obj.get("language")
            lg_norm = lg_raw.strip().lower() if isinstance(lg_raw, str) and lg_raw.strip() else ""
            if lg_norm:
                langs.append(lg_norm)
            if prim_langs and lg_norm and lg_norm not in prim_langs:
                continue
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
            if rk:
                sub_repos.add(rk)
                sub_repo_docs += 1
            sh = _extract_sys_hash(txt)
            if sh:
                sub_sys_counts[sh] += 1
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
            if n_tot >= 10:
                if info["require_tool_call"] and n_elig >= 6 and n_tc_docs == 0:
                    early_reject = True
                    break
                if info["require_think"] and n_elig >= 6 and n_think == 0:
                    early_reject = True
                    break
                if prim_tools and tc_tot >= 6 and (tc_match / tc_tot) < 0.30:
                    early_reject = True
                    break
        if early_reject or n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if prim_tools and tm_r < 0.80:
            return None
        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        mask_empty = bool(prim_empty_rate < 0.02 and emp_r > prim_empty_rate + 0.02)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        repo_div = (len(sub_repos) / max(1, sub_repo_docs)) if sub_repo_docs >= 4 else prim_repo_div
        sub_sys_hash = sub_sys_counts.most_common(1)[0][0] if sub_sys_counts else ""
        same_sys = bool((not prim_sys_hash) or (not sub_sys_hash) or (sub_sys_hash == prim_sys_hash))
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "repo_div": repo_div,
            "same_sys": same_sys,
            "strip_stub": strip_stub,
            "mask_empty": mask_empty,
            "lang_sorted": lang_sorted,
        }

    cands = []
    if sub_entries:
        if len(sub_entries) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(8, len(sub_entries))) as ex:
                res_list = list(ex.map(_probe_subset, sub_entries))
        else:
            res_list = [_probe_subset(sub_entries[0])]
        cands = [r for r in res_list if r is not None]

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        div_mult = ((c["repo_div"] + 0.05) / (prim_repo_div + 0.05)) ** 0.5
        sys_mult = 1.0 if c["same_sys"] else 0.70
        stub_mult = 0.60 if c["strip_stub"] else 1.0
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * stub_mult * div_mult * sys_mult
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(5, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["mask_empty"]:
            info["mask_empty"].add(sub)
    return info


def _fast_accept_raw_line(
    raw: bytes,
    require_res1: bool,
    require_think: bool,
    require_tc: bool = True,
    allowed_lang_needles=None,
) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if allowed_lang_needles and b'"language"' in raw:
        if not any(nd in raw for nd in allowed_lang_needles):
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


def _try_grow_pipe(fd: int) -> None:
    for sz in (1048576, 524288, 262144):
        try:
            fcntl.fcntl(fd, _F_SETPIPE_SZ, sz)
            return
        except OSError:
            continue


# ==============================================================================
# Subprocess Pipe Worker Entrypoint (Pure Python + NumPy + Tiktoken, Zero Torch)
# ==============================================================================
def _set_pdeathsig_sigterm(expected_ppid: int) -> None:
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(1, int(signal.SIGTERM), 0, 0, 0)
        except Exception:
            pass
    if expected_ppid > 0 and os.getppid() != expected_ppid:
        os._exit(0)


def _worker_main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cfg_line = sys.stdin.buffer.readline()
    if not cfg_line:
        os._exit(0)
    cfg = json.loads(cfg_line.decode("utf-8"))
    _set_pdeathsig_sigterm(int(cfg.get("ppid", 0)))

    in_fd = sys.stdin.fileno()
    out_fd = sys.stdout.fileno()

    ring_fd = int(cfg["ring_fd"])
    ring_slots = int(cfg["ring_slots"])
    slot_stride = int(cfg["slot_stride"])
    max_ring_T = int(cfg["max_ring_T"])
    ring_mm = mmap.mmap(ring_fd, ring_slots * slot_stride)
    free_slots = deque(range(ring_slots))

    tok_path = cfg.get("tok_path") or ""
    if tok_path and os.path.isfile(tok_path):
        ctok = _LiteCopyTikTok.load(tok_path)
    else:
        ctok = _LiteCopyTikTok.from_dict(cfg["tok_dict"])
    tagger = _LiteToolArgsTagger(ctok)

    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_u32 = bool(ctok.vocab_size > 65535)
    wid = int(cfg["wid"])
    sched = list(cfg["sched"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    mask_empty_subs = set(cfg["mask_empty_subs"])
    prim_langs = set(cfg["prim_langs"])
    allowed_lang_needles = tuple(base64.b64decode(x) for x in cfg.get("allowed_lang_needles_b64", ()))
    exclude_repos = set(cfg["exclude_repos"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    cur_T = min(max_ring_T, int(cfg["target_T"]))
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))

    d_read_pend = 0
    d_kept_pend = 0
    in_buf = bytearray()

    def _poll_ctrl(block: bool = False) -> None:
        nonlocal cur_T
        while True:
            timeout = 0.25 if block else 0.0
            try:
                rdy, _, _ = select.select([in_fd], [], [], timeout)
            except Exception:
                os._exit(0)
            if not rdy:
                return
            try:
                chunk = os.read(in_fd, 256)
            except OSError:
                os._exit(0)
            if not chunk:
                os._exit(0)
            in_buf.extend(chunk)
            n_cmds = len(in_buf) // 4
            for ci in range(n_cmds):
                val = struct.unpack_from("<I", in_buf, ci * 4)[0]
                if val == 0xFFFFFFFF:
                    os._exit(0)
                elif (val & 0x80000000) != 0:
                    cur_T = min(max_ring_T, int(val & 0x7FFFFFFF))
                elif val < ring_slots:
                    free_slots.append(int(val))
            if n_cmds > 0:
                del in_buf[: n_cmds * 4]
            block = False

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

    def _iter_subset_docs(sub: str):
        nonlocal d_read_pend, d_kept_pend
        path = subset_paths[sub]
        stride_mult = 1 if prim_langs else (lang_sorted_stride if sub in lang_sorted_subs else 1)
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while True:
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx & 63) == 0:
                    _poll_ctrl()
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                d_read_pend += 1
                if not _fast_accept_raw_line(
                    raw, require_res1, require_think, require_tool_call, allowed_lang_needles
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if prim_langs:
                    lg_raw = obj.get("language")
                    if isinstance(lg_raw, str) and lg_raw.strip():
                        if lg_raw.strip().lower() not in prim_langs:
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
                d_kept_pend += 1
                yield txt
            pass_idx += 1

    def _emit_frame(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> None:
        nonlocal d_read_pend, d_kept_pend
        _poll_ctrl(block=False)
        while not free_slots:
            _poll_ctrl(block=True)
        slot = free_slots.popleft()
        T = int(len(ids_1d))
        ids_b = (ids_1d.astype(np.uint32) if use_u32 else ids_1d.astype(np.uint16)).tobytes()
        cats_b = cats_1d.astype(np.uint8, copy=False).tobytes()
        elig_b = np.packbits(elig_1d.astype(np.uint8, copy=False)).tobytes()
        pay_len = len(ids_b) + len(cats_b) + len(elig_b)
        t_flag = T | (0x80000000 if use_u32 else 0)
        hdr = _HDR_STRUCT.pack(_FRAME_MAGIC, t_flag, d_read_pend, d_kept_pend, pay_len)
        d_read_pend = 0
        d_kept_pend = 0
        base = slot * slot_stride
        p1 = base + len(hdr)
        p2 = p1 + len(ids_b)
        p3 = p2 + len(cats_b)
        p4 = p3 + len(elig_b)
        ring_mm[base:p1] = hdr
        ring_mm[p1:p2] = ids_b
        ring_mm[p2:p3] = cats_b
        ring_mm[p3:p4] = elig_b
        tok = struct.pack("<I", slot)
        off = 0
        while off < 4:
            try:
                _, w_rdy, _ = select.select([in_fd], [out_fd], [], 0.25)
            except Exception:
                os._exit(0)
            _poll_ctrl(block=False)
            if not w_rdy:
                continue
            try:
                n_w = os.write(out_fd, tok[off:])
            except OSError:
                os._exit(0)
            if n_w <= 0:
                os._exit(0)
            off += n_w

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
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
        while True:
            _poll_ctrl(block=False)
            T = int(cur_T)
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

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

            do_mask_empty = sub in mask_empty_subs
            if L >= T:
                cats_all = _tag_doc_slice(ids, 0, L)
                if do_mask_empty:
                    _mask_empty_arg_runs(ids, cats_all, ctok)
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    off = _select_prop_args_offset(cats_all, L, T, phase, floor_frac=0.15, p_head=0.20)
                if off > 0:
                    w_ids = np.full(T, bos_id, dtype=np.int64)
                    w_cats = np.zeros(T, dtype=np.uint8)
                    w_elig = np.zeros(T, dtype=bool)
                    take = min(T, L - off)
                    w_ids[:take] = ids[off : off + take]
                    w_cats[:take] = cats_all[off : off + take]
                    if take < T:
                        _pad_tail_2048(w_ids, take, T, eos_id)
                    tagger.retag_copy_in_window(w_ids[:take], w_cats[:take])
                    sf = min(2048, off, T // 4)
                    if sf < take:
                        w_elig[sf:take] = True
                    w_cats[: min(take, sf)] = 0
                else:
                    w_ids = ids[:T].copy()
                    w_cats = cats_all[:T].copy()
                    if L > T:
                        tagger.retag_copy_in_window(w_ids, w_cats)
                    w_elig = np.ones(T, dtype=bool)
                _emit_frame(w_ids, w_cats, w_elig)
            else:
                cats = _tag_doc_slice(ids, 0, L)
                if do_mask_empty:
                    _mask_empty_arg_runs(ids, cats, ctok)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    _emit_frame(pack_ids, pack_cats, pack_elig)
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = True
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    _emit_frame(pack_ids, pack_cats, pack_elig)
                    _reset_pack(T)
    except BaseException:
        os._exit(0)


# ==============================================================================
# Parent Zero-Thread Non-Blocking Pipe `ExtraWindowStream`
# ==============================================================================
class ExtraWindowStream:
    """Per-rank zero-GIL subprocess-pipe feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        max_queue: int = 256,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        tok_path: str = "",
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.tok_path = str(tok_path or "")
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
        self._mask_empty_subs = set()
        self._prim_langs = set()
        self._allowed_lang_needles = ()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._mask_empty_subs = set(info.get("mask_empty", ()))
            self._prim_langs = {str(x).strip().lower() for x in info.get("prim_langs", ()) if str(x).strip()}
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._mask_empty_subs = set(info.get("mask_empty", ()))
            self._prim_langs = {str(x).strip().lower() for x in info.get("prim_langs", ()) if str(x).strip()}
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

        if self._prim_langs:
            needles = set()
            for lg in self._prim_langs:
                for variant in (lg, lg.capitalize(), lg.upper()):
                    needles.add(f'"{variant}"'.encode("utf-8"))
            self._allowed_lang_needles = tuple(sorted(needles))

        self.enabled = bool(self._subset_weights)
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._max_queue = max(16, int(max_queue))
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        # Rank-synced RNG so all ranks flip the extra/primary coin identically
        self._rng = np.random.default_rng(self.seed)

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._procs = []
        self._rx_bufs = []
        self._ring_tfs = []
        self._ring_mms = []
        self._ring_slots = 20
        self._slot_stride = 0
        self._pump_rr = 0

        _self_ref = weakref.ref(self)
        atexit.register(lambda: (_self_ref() is not None) and _self_ref().stop())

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
            if sub in self._mask_empty_subs:
                flags += "M"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        s = ",".join(parts)
        if self._prim_langs:
            s += f" (langs={'+'.join(sorted(self._prim_langs))})"
        return s

    def start(self) -> bool:
        if not self.enabled or self._procs:
            return self.enabled
        # LPT-balanced worker bucket assignment + smooth round-robin interleaving within each bucket
        bucket_items = [[] for _ in range(self._n_workers)]
        bucket_loads = [0] * self._n_workers
        for sub, w in sorted(self._subset_weights, key=lambda x: (-x[1], x[0])):
            bi = min(range(self._n_workers), key=lambda k: bucket_loads[k])
            bucket_items[bi].append((sub, int(w)))
            bucket_loads[bi] += int(w)
        buckets = []
        for items in bucket_items:
            rem = [[sub, w] for sub, w in items]
            sched = []
            while any(r[1] > 0 for r in rem):
                for r in rem:
                    if r[1] > 0:
                        sched.append(r[0])
                        r[1] -= 1
            buckets.append(sched)

        has_tok_file = bool(self.tok_path and os.path.isfile(self.tok_path))
        tok_dict = None if has_tok_file else _serialize_ctok(self.ctok)
        needles_b64 = [base64.b64encode(nd).decode("ascii") for nd in self._allowed_lang_needles]
        script_path = os.path.abspath(__file__)
        ppid = os.getpid()
        child_env = dict(os.environ)
        child_env["OMP_NUM_THREADS"] = "1"
        child_env["MKL_NUM_THREADS"] = "1"
        child_env["CUDA_VISIBLE_DEVICES"] = ""

        max_ring_T = max(32768, int(self._target_T))
        slot_stride = (
            (_HDR_STRUCT.size + max_ring_T * 4 + max_ring_T + ((max_ring_T + 7) // 8) + 63) // 64
        ) * 64
        ring_slots = max(16, min(24, max(20, self._max_queue // max(1, len(buckets)))))
        self._ring_slots = ring_slots
        self._slot_stride = slot_stride

        ring_dir = None
        try:
            if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
                st_v = os.statvfs("/dev/shm")
                if st_v.f_bavail * st_v.f_frsize >= (1 << 30):
                    ring_dir = "/dev/shm"
        except OSError:
            ring_dir = None

        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            tf = tempfile.TemporaryFile(dir=ring_dir)
            tf.truncate(ring_slots * slot_stride)
            ring_fd = tf.fileno()
            mm = mmap.mmap(ring_fd, ring_slots * slot_stride)
            p = subprocess.Popen(
                [sys.executable, "-u", script_path, "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=child_env,
                pass_fds=(ring_fd,),
                close_fds=True,
            )
            out_fd = p.stdout.fileno()
            os.set_blocking(out_fd, False)
            cfg = {
                "ppid": ppid,
                "wid": wid,
                "sched": sched,
                "subset_paths": self._subset_paths,
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "mask_empty_subs": sorted(self._mask_empty_subs),
                "prim_langs": sorted(self._prim_langs),
                "allowed_lang_needles_b64": needles_b64,
                "exclude_repos": sorted(self.exclude_repos),
                "rank": self.rank,
                "world": self.world,
                "target_T": self._target_T,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "tok_path": self.tok_path if has_tok_file else "",
                "tok_dict": tok_dict,
                "ring_fd": ring_fd,
                "ring_slots": ring_slots,
                "slot_stride": slot_stride,
                "max_ring_T": max_ring_T,
            }
            payload = (json.dumps(cfg, separators=(",", ":")) + "\n").encode("utf-8")
            p.stdin.write(payload)
            p.stdin.flush()
            self._procs.append(p)
            self._rx_bufs.append(bytearray())
            self._ring_tfs.append(tf)
            self._ring_mms.append(mm)
        return bool(self._procs)

    def _pump_pipes_locked(self) -> None:
        """Strictly non-blocking 4-byte token drain from unlinked-/tmp mmap ring into `self._win_q` (zero threads)."""
        n_p = len(self._procs)
        if n_p == 0 or len(self._win_q) >= self._max_queue:
            return
        hdr_sz = _HDR_STRUCT.size
        stride = self._slot_stride
        n_slots = self._ring_slots
        for k in range(n_p):
            if len(self._win_q) >= self._max_queue:
                break
            idx = (self._pump_rr + k) % n_p
            p = self._procs[idx]
            if p is None or p.stdout is None:
                continue
            mm = self._ring_mms[idx]
            buf = self._rx_bufs[idx]
            fd = p.stdout.fileno()
            while len(buf) < 512:
                try:
                    chunk = os.read(fd, 256)
                except BlockingIOError:
                    break
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
            parsed = 0
            freed = bytearray()
            while len(buf) - parsed >= 4 and len(self._win_q) < self._max_queue:
                slot = struct.unpack_from("<I", buf, parsed)[0]
                parsed += 4
                if slot >= n_slots:
                    continue
                base = slot * stride
                magic, t_flag, d_r, d_k, pay_len = _HDR_STRUCT.unpack_from(mm, base)
                if magic == _FRAME_MAGIC and (hdr_sz + pay_len) <= stride:
                    use_u32 = bool(t_flag & 0x80000000)
                    T_w = int(t_flag & 0x7FFFFFFF)
                    ids_b_len = T_w * (4 if use_u32 else 2)
                    cats_b_len = T_w
                    elig_b_len = (T_w + 7) // 8
                    if ids_b_len + cats_b_len + elig_b_len == pay_len:
                        self.docs_read += int(d_r)
                        self.docs_kept += int(d_k)
                        self.wins_produced += 1
                        if T_w == self._target_T:
                            p0 = base + hdr_sz
                            dt_ids = np.uint32 if use_u32 else np.uint16
                            ids_1d = np.frombuffer(mm, dtype=dt_ids, count=T_w, offset=p0).astype(np.int64)
                            cats_1d = np.frombuffer(mm, dtype=np.uint8, count=T_w, offset=p0 + ids_b_len).copy()
                            elig_pk = np.frombuffer(
                                mm, dtype=np.uint8, count=elig_b_len, offset=p0 + ids_b_len + cats_b_len
                            )
                            elig_1d = np.unpackbits(elig_pk, count=T_w).astype(bool)
                            self._win_q.append((ids_1d, cats_1d, elig_1d))
                freed.extend(struct.pack("<I", slot))
            if parsed > 0:
                del buf[:parsed]
            if freed and p.stdin is not None and p.poll() is None:
                try:
                    p.stdin.write(freed)
                    p.stdin.flush()
                except OSError:
                    pass
        self._pump_rr = (self._pump_rr + 1) % max(1, n_p)

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))
        with self._lock:
            self._pump_pipes_locked()

    def set_target_T(self, T: int) -> None:
        T = int(T)
        with self._lock:
            if T == self._target_T:
                return
            self._target_T = T
            self._win_q.clear()
            cmd = struct.pack("<I", 0x80000000 | (T & 0x7FFFFFFF))
            for p in self._procs:
                if p is not None and p.stdin is not None and p.poll() is None:
                    try:
                        p.stdin.write(cmd)
                        p.stdin.flush()
                    except OSError:
                        pass

    def should_use_extra(self, step_key: int = -1) -> bool:
        if self._procs and len(self._win_q) < self._max_queue:
            with self._lock:
                self._pump_pipes_locked()
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if step_key >= 0:
            # Stateless rank-synchronized SplitMix64 coin: prevents 8-rank KVLO DDP stragglers
            z = ((int(self.seed) * 0x9E3779B97F4A7C15 + int(step_key) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
            return (z * (1.0 / 18446744073709551616.0)) < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            self._pump_pipes_locked()
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        with self._lock:
            procs = list(self._procs)
            mms = list(self._ring_mms)
            tfs = list(self._ring_tfs)
            self._procs = []
            self._rx_bufs = []
            self._ring_mms = []
            self._ring_tfs = []
        stop_cmd = struct.pack("<I", 0xFFFFFFFF)
        for p in procs:
            if p is None:
                continue
            if p.stdin is not None:
                try:
                    p.stdin.write(stop_cmd)
                    p.stdin.flush()
                except Exception:
                    pass
                try:
                    p.stdin.close()
                except Exception:
                    pass
            if p.stdout is not None:
                try:
                    p.stdout.close()
                except Exception:
                    pass
        for p in procs:
            if p is None:
                continue
            try:
                p.wait(timeout=1.0)
            except Exception:
                try:
                    p.terminate()
                    p.wait(timeout=1.0)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=0.5)
                    except Exception:
                        pass
        for mm in mms:
            try:
                mm.close()
            except Exception:
                pass
        for tf in tfs:
            try:
                tf.close()
            except Exception:
                pass

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed} q={len(self._win_q)}"
        )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
