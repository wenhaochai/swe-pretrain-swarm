"""Zero-GIL subprocess async `<train_dir>/extra/` streaming & 9-category window-scoped tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention: runs gzip decompression, JSON parsing, BPE tokenization, and 9-category window-scoped tagging
  in an isolated lightweight subprocess (zero `import torch`, ~45 MB RSS/rank) connected via binary-framed pipe with
  credit-based flow control and a thin parent I/O reader thread (`try_pop_window(T)` is strictly non-blocking).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import base64
import gzip
import io
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
import zlib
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
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_FRAME_MAGIC = 0x45585731  # "EXW1"
_HDR_STRUCT = struct.Struct("<IIQQ")


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, bos_id: int, eos_id: int) -> None:
    """Matches `train.py:_pad_tail_2048`: fills unused tail with `bos_id` and `eos_id` every 2048 tokens."""
    if pos < T:
        ids[pos:T] = bos_id
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def retag_window_copy(ids_seg: np.ndarray, cats_seg: np.ndarray, canon_lut: np.ndarray) -> np.ndarray:
    """Re-evaluates `cat 6 (args_synth)` vs `cat 7 (args_copy)` strictly within a truncated window."""
    if canon_lut is None:
        return cats_seg
    arg_pos = np.flatnonzero((cats_seg == 6) | (cats_seg == 7))
    if len(arg_pos) == 0:
        return cats_seg
    out = cats_seg.copy()
    out[arg_pos] = 6
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) == 0 or len(ids_seg) < 2:
        return out
    c_ids = canon_lut[np.asarray(ids_seg, dtype=np.int64)]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    i_arg = arg_pos - 1
    arg_keys = bg[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    idx_c = np.searchsorted(uniq_keys, bg)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit_c)
    first_q = np.full(U, len(ids_seg) + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    is_copy = first_q[inv_arg] < i_arg
    out[arg_pos[is_copy]] = 7
    return out


def _pick_args_prop_window(cats_full: np.ndarray, L: int, T: int, warm: int, phase: float) -> tuple:
    """Selects a `T`-length window from an `L > T` doc with probability proportional to `<tool_args>` count + 16."""
    if L <= T:
        return 0, 0
    S = max(1, T // 2)
    n_win = (L - T + S - 1) // S + 1
    is_arg = (cats_full == 6) | (cats_full == 7)
    pref = np.empty(L + 1, dtype=np.int32)
    pref[0] = 0
    np.cumsum(is_arg, dtype=np.int32, out=pref[1:])

    los = []
    sfs = []
    cnts = []
    for w in range(n_win):
        if w == 0:
            lo, sf = 0, 0
        elif w == n_win - 1:
            lo, sf = L - T, min(warm, L - T)
        else:
            lo, sf = w * S, min(warm, w * S)
        cnt = int(pref[lo + T] - pref[lo + sf])
        los.append(lo)
        sfs.append(sf)
        cnts.append(cnt)

    floor_w = max(64.0, 0.10 * (sum(cnts) / max(1, n_win)))
    wts = [float(c) + floor_w for c in cnts]
    tot_w = sum(wts)

    target = (phase % 1.0) * tot_w
    acc = 0.0
    chosen = n_win - 1
    for w, wt in enumerate(wts):
        acc += wt
        if acc >= target:
            chosen = w
            break
    return los[chosen], sfs[chosen]


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow or 2 MB C-zlib streaming."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    # Fast C-zlib streaming (zero pyarrow import / RSS in worker subprocesses)
    try:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        rem = b""
        with open(path, "rb") as f:
            while True:
                chunk = f.read(2 * 1024 * 1024)
                if not chunk:
                    break
                data = dec.decompress(chunk)
                if not data:
                    continue
                if rem:
                    data = rem + data
                lines = data.splitlines(True)
                if lines and not lines[-1].endswith(b"\n"):
                    rem = lines.pop()
                else:
                    rem = b""
                for ln in lines:
                    yield ln
                while dec.eof and dec.unused_data:
                    unused = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    data = dec.decompress(unused)
                    if data:
                        if rem:
                            data = rem + data
                        lines = data.splitlines(True)
                        if lines and not lines[-1].endswith(b"\n"):
                            rem = lines.pop()
                        else:
                            rem = b""
                        for ln in lines:
                            yield ln
        tail = rem + dec.flush()
        if tail:
            for ln in tail.splitlines(True):
                yield ln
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
    prim_tot = 0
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
        prim_tot = len(prim_objs)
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


def _read_exact(stream, n: int):
    """Reads exactly `n` bytes from a binary stream, returning `bytes` or `None` on EOF."""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            return None
        k = len(chunk)
        mv[got : got + k] = chunk
        got += k
    return bytes(buf)


# ==============================================================================
# Zero-Torch Subprocess Worker Tokenizer & 9-Category Tagger (bit-exact to train.py)
# ==============================================================================
class _WorkerCopyTikTok:
    """Pure-tiktoken loader for `custom_tok.json` (zero `import torch`, bit-exact to `model.CopyTikTok`)."""

    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.special_tokens = {str(k): int(v) for k, v in d["special_tokens"].items()}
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
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)
        self._mergeable_ranks = mergeable_ranks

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
        return self._mergeable_ranks.get(s.encode("utf-8"))


class _WorkerTagger:
    """Bit-exact standalone `ToolArgsTokenTagger` using precomputed `canon_lut.npy` (zero `import torch`)."""

    def __init__(self, tok: _WorkerCopyTikTok, canon_lut: np.ndarray):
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


def _encode_doc_with_bos_eos(ctok, text: str, bos_id: int, eos_id: int) -> np.ndarray:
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


def _tag_full_doc(tagger, ids: np.ndarray, eos_id: int) -> np.ndarray:
    n = len(ids)
    n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
    out = np.zeros(n, dtype=np.uint8)
    if n_body > 0:
        out[:n_body] = tagger.tag_session_slice(ids[:n_body], 0, n_body)
    return out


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
        max_queue: int = 48,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        ctx_warmup: int = 1024,
        tok_path: str = None,
        canon_lut_path: str = None,
        use_subprocess: bool = True,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.canon_lut = getattr(tagger, "canon_lut", None)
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
        self.ctx_warmup = max(0, int(ctx_warmup))
        self._tok_path = tok_path
        self._canon_lut_path = canon_lut_path
        self._use_subprocess = bool(use_subprocess)
        self._max_queue = max(12, int(max_queue))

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
        self._stdin_lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self.mode = "off"
        self._threads = []
        self._proc = None
        self._reader_thr = None
        self._cfg_path = None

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

    def _send_cmd(self, line: str) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            return
        with self._stdin_lock:
            try:
                proc.stdin.write(line.encode("ascii"))
                proc.stdin.flush()
            except Exception:
                pass

    def _start_subprocess(self) -> bool:
        if (
            not self._use_subprocess
            or not self._tok_path
            or not os.path.isfile(self._tok_path)
            or not self._canon_lut_path
            or not os.path.isfile(self._canon_lut_path)
            or int(self.ctok.vocab_size) > 65535
        ):
            return False
        try:
            cfg = {
                "tok_path": self._tok_path,
                "canon_lut_path": self._canon_lut_path,
                "subset_weights": self._subset_weights,
                "subset_paths": self._subset_paths,
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "exclude_repos": sorted(self.exclude_repos),
                "rank": self.rank,
                "world": self.world,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "n_workers": self._n_workers,
                "target_T": int(self._target_T),
                "init_credits": int(self._max_queue),
                "ctx_warmup": int(self.ctx_warmup),
            }
            cfg_dir = os.path.dirname(self._canon_lut_path) or "/tmp"
            cfg_path = os.path.join(cfg_dir, f"extra_worker_cfg_r{self.rank}_{os.getpid()}.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, separators=(",", ":"))
            self._cfg_path = cfg_path

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["RAYON_NUM_THREADS"] = "2"
            env["TOKENIZERS_PARALLELISM"] = "false"

            script_path = os.path.abspath(__file__)
            proc = subprocess.Popen(
                [sys.executable, "-u", script_path, "--worker", cfg_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=env,
            )
            self._proc = proc
            self.mode = "subprocess"
            rt = threading.Thread(
                target=self._subproc_reader_loop,
                name=f"extra_io_r{self.rank}",
                daemon=True,
            )
            rt.start()
            self._reader_thr = rt
            return True
        except Exception:
            self._proc = None
            return False

    def _subproc_reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        stdout = proc.stdout
        hdr_size = _HDR_STRUCT.size
        try:
            while not self._stop_evt.is_set():
                hdr = _read_exact(stdout, hdr_size)
                if hdr is None:
                    break
                magic, T, d_read, d_kept = _HDR_STRUCT.unpack(hdr)
                if magic != _FRAME_MAGIC or T <= 0 or T > (1 << 20):
                    break
                payload = _read_exact(stdout, 4 * T)
                if payload is None:
                    break
                self.docs_read = int(d_read)
                self.docs_kept = int(d_kept)
                # Keep compact u16/u8 views in deque; expand to int64 on pop
                ids_u16 = np.frombuffer(payload, dtype=np.uint16, count=T, offset=0).copy()
                cats_u8 = np.frombuffer(payload, dtype=np.uint8, count=T, offset=2 * T).copy()
                elig_b = np.frombuffer(payload, dtype=np.uint8, count=T, offset=3 * T).astype(bool, copy=True)
                if T != int(self._target_T):
                    # Stale window from before a target_T switch: discard & recycle credit immediately
                    self._send_cmd("C 1\n")
                    continue
                dropped = False
                with self._lock:
                    if len(self._win_q) >= self._win_q.maxlen:
                        dropped = True
                    self._win_q.append((ids_u16, cats_u8, elig_b))
                    self.wins_produced += 1
                if dropped:
                    self._send_cmd("C 1\n")
        except BaseException:
            return

    def start(self) -> bool:
        if not self.enabled or self._threads or self._proc is not None:
            return self.enabled
        self._stop_evt.clear()
        if self._start_subprocess():
            return True
        # Fallback: in-process threads
        self.mode = "thread"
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

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                n_cleared = len(self._win_q)
                self._win_q.clear()
            if self._proc is not None:
                self._send_cmd(f"T {T}\n")
                if n_cleared > 0:
                    self._send_cmd(f"C {n_cleared}\n")

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        popped_stale = 0
        hit = None
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    hit = w
                    break
                popped_stale += 1
        if self._proc is not None:
            grant = popped_stale + (1 if hit is not None else 0)
            if grant > 0:
                self._send_cmd(f"C {grant}\n")
        if hit is not None:
            ids_raw, cats_u8, elig_b = hit
            if ids_raw.dtype != np.int64:
                ids_raw = ids_raw.astype(np.int64)
            return (ids_raw, cats_u8, elig_b)
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        proc = self._proc
        if proc is not None:
            self._send_cmd("Q\n")
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            self._proc = None
        if self._reader_thr is not None:
            self._reader_thr.join(timeout=2.0)
            self._reader_thr = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        if self._cfg_path is not None:
            try:
                os.unlink(self._cfg_path)
            except OSError:
                pass
            self._cfg_path = None

    def stats_str(self) -> str:
        return (
            f"mode={self.mode} read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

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

                ids = _encode_doc_with_bos_eos(self.ctok, txt, self.bos_id, self.eos_id)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1
                cats_full = _tag_full_doc(self.tagger, ids, self.eos_id)

                if L >= T:
                    if L == T:
                        off, sf = 0, 0
                    else:
                        warm = min(self.ctx_warmup, T // 4)
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off, sf = _pick_args_prop_window(cats_full, L, T, warm, phase)
                    w_ids = ids[off : off + T].copy()
                    w_cats = cats_full[off : off + T].copy()
                    if off > 0 and self.canon_lut is not None:
                        w_cats = retag_window_copy(w_ids, w_cats, self.canon_lut)
                    w_elig = np.ones(T, dtype=bool)
                    if sf > 0:
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.bos_id, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats_full
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.bos_id, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


# ==============================================================================
# Isolated Subprocess Entrypoint (`python3 -u extra_stream.py --worker cfg.json`)
# ==============================================================================
def _run_worker_main(cfg_path: str) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ctok = _WorkerCopyTikTok(cfg["tok_path"])
    canon_lut = np.load(cfg["canon_lut_path"])
    tagger = _WorkerTagger(ctok, canon_lut)

    bos_id = ctok.bos_id
    eos_id = ctok.eos_id
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    exclude_repos = set(cfg["exclude_repos"])
    subset_paths = dict(cfg["subset_paths"])
    subset_weights = [(str(s), int(w)) for s, w in cfg["subset_weights"]]
    n_workers = max(1, min(int(cfg["n_workers"]), len(subset_weights)))
    ctx_warmup = max(0, int(cfg.get("ctx_warmup", 1024)))

    stop_evt = threading.Event()
    state_lock = threading.Lock()
    write_lock = threading.Lock()
    credit_cv = threading.Condition(state_lock)
    state = {
        "target_T": int(cfg["target_T"]),
        "credits": max(1, int(cfg.get("init_credits", 48))),
        "docs_read": 0,
        "docs_kept": 0,
    }
    stdout_bin = sys.stdout.buffer

    def _stdin_loop():
        try:
            for raw_ln in sys.stdin.buffer:
                ln = raw_ln.decode("ascii", errors="ignore").strip()
                if not ln:
                    continue
                if ln == "Q":
                    stop_evt.set()
                    with credit_cv:
                        credit_cv.notify_all()
                    return
                parts = ln.split()
                if len(parts) == 2 and parts[0] == "T":
                    new_T = int(parts[1])
                    with credit_cv:
                        state["target_T"] = new_T
                        credit_cv.notify_all()
                elif len(parts) == 2 and parts[0] == "C":
                    add_c = int(parts[1])
                    if add_c > 0:
                        with credit_cv:
                            state["credits"] += add_c
                            credit_cv.notify_all()
        except BaseException:
            pass
        finally:
            stop_evt.set()
            with credit_cv:
                credit_cv.notify_all()

    def _iter_docs(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not stop_evt.is_set():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                with state_lock:
                    state["docs_read"] += 1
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
                with state_lock:
                    state["docs_kept"] += 1
                yield txt
            pass_idx += 1

    def _acquire_credit_and_T():
        with credit_cv:
            while not stop_evt.is_set() and state["credits"] <= 0:
                credit_cv.wait(timeout=0.05)
            if stop_evt.is_set():
                return None
            return int(state["target_T"])

    def _emit_frame(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
        T_win = len(ids_1d)
        with credit_cv:
            while not stop_evt.is_set() and state["credits"] <= 0:
                credit_cv.wait(timeout=0.05)
            if stop_evt.is_set():
                return False
            if T_win != int(state["target_T"]):
                return True
            state["credits"] -= 1
            d_read = state["docs_read"]
            d_kept = state["docs_kept"]

        hdr = _HDR_STRUCT.pack(_FRAME_MAGIC, T_win, d_read, d_kept)
        ids_b = ids_1d.astype(np.uint16, copy=False).tobytes()
        cats_b = cats_1d.astype(np.uint8, copy=False).tobytes()
        elig_b = elig_1d.astype(np.uint8, copy=False).tobytes()
        with write_lock:
            try:
                stdout_bin.write(hdr)
                stdout_bin.write(ids_b)
                stdout_bin.write(cats_b)
                stdout_bin.write(elig_b)
                stdout_bin.flush()
            except BrokenPipeError:
                stop_evt.set()
                return False
            except OSError:
                stop_evt.set()
                return False
        return True

    def _worker_thread(wid: int, sched: list):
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
            while not stop_evt.is_set():
                T = _acquire_credit_and_T()
                if T is None:
                    break
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                ids = _encode_doc_with_bos_eos(ctok, txt, bos_id, eos_id)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1
                cats_full = _tag_full_doc(tagger, ids, eos_id)

                if L >= T:
                    if L == T:
                        off, sf = 0, 0
                    else:
                        warm = min(ctx_warmup, T // 4)
                        phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                        off, sf = _pick_args_prop_window(cats_full, L, T, warm, phase)
                    w_ids = ids[off : off + T].copy()
                    w_cats = cats_full[off : off + T].copy()
                    if off > 0:
                        w_cats = retag_window_copy(w_ids, w_cats, canon_lut)
                    w_elig = np.ones(T, dtype=bool)
                    if sf > 0:
                        w_elig[:sf] = False
                    if not _emit_frame(w_ids, w_cats, w_elig):
                        break
                else:
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, bos_id, eos_id)
                        if not _emit_frame(pack_ids, pack_cats, pack_elig):
                            break
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats_full
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, bos_id, eos_id)
                        if not _emit_frame(pack_ids, pack_cats, pack_elig):
                            break
                        _reset_pack(T)
        except BaseException:
            return

    stdin_thr = threading.Thread(target=_stdin_loop, name="extra_stdin", daemon=True)
    stdin_thr.start()

    buckets = [[] for _ in range(n_workers)]
    for i, (sub, w) in enumerate(subset_weights):
        buckets[i % n_workers].extend([sub] * w)
    workers = []
    for wid, sched in enumerate(buckets):
        if not sched:
            continue
        t = threading.Thread(target=_worker_thread, args=(wid, sched), name=f"extra_w{wid}", daemon=True)
        t.start()
        workers.append(t)

    for t in workers:
        t.join()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _run_worker_main(sys.argv[2])
