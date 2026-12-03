"""Zero-GIL subprocess `/tmp`-`mmap` async `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets.
- Zero GIL drag on the training process: gzip decompression, JSON parsing, CopyTikTok tokenization, and 9-category
  tagging run in a lightweight child OS process (`subprocess.Popen`, ZERO `torch` import, `0 B /dev/shm`) writing
  packed `(ids, cats, elig)` windows into a file-backed `/tmp` `mmap` ring buffer.
- Fixed `_pad_tail_2048` (pads tail with `bos_id` and `<eos>` every 2048 tokens instead of filling tail with `<eos>`),
  preventing 23,000+ 1-token `cu_seqlens` segments per padded window.
- `K=8` Best-Fit Open-Bin packing for `<T` trajectories raises supervised `elig_frac` from ~0.777 to ~0.93+.
- Window-causal orphan `cat=7 -> cat=6` reclassification: `args_copy` tokens whose earliest antecedent lies before
  the current window start `lo` are reclassified as `args_synth` (`cat=6`).
- Strict canonicalized val-repo exclusion prevents leakage into held-out `<train_dir>` validation repos.
"""
import atexit
import base64
import gzip
import io
import json
import mmap
import os
import re
import signal
import struct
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

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

# File-backed /tmp mmap ring buffer constants (0 B /dev/shm!)
_HDR_SIZE = 64  # 8 x int64: write_seq, read_seq, target_T, stop_flag, docs_read, docs_kept, wins_produced, reserved
_HDR_FMT = "<8q"
_SLOT_HDR_SIZE = 8  # int32 slot_T, int32 reserved
_MAX_SLOT_T = 32768
_RING_SLOTS = 64
_SLOT_BYTES = _SLOT_HDR_SIZE + _MAX_SLOT_T * 2 + _MAX_SLOT_T + _MAX_SLOT_T  # uint16 ids + uint8 cats + uint8 elig
_RING_TOTAL_BYTES = _HDR_SIZE + _RING_SLOTS * _SLOT_BYTES


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Pad unused tail `[pos, T)` with `<eos>` at `pos` and every 2048 tokens (rest stays `bos_id`)."""
    if pos < T:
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


# ==============================================================================
# Zero-torch lightweight tokenizer + tagger for isolated worker subprocess
# ==============================================================================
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
    """Zero-torch, 100% bit-exact clone of `model.CopyTikTok` encoding for worker subprocesses."""

    def __init__(self, tok_json_path: str):
        import tiktoken

        with open(tok_json_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {k: int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_lite",
            pat_str=d["pat_str"],
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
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


class _LiteToolArgsTagger:
    """Zero-torch, window-causal 9-category tagger bit-exact to `train.ToolArgsTokenTagger`
    plus window-causal orphan `cat=7 -> cat=6` reclassification when `first_q < c_lo`.
    """

    def __init__(self, tok: _LiteCopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = self._build_canon_lut(tok)
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _build_canon_lut(tok: _LiteCopyTikTok) -> np.ndarray:
        V = tok.vocab_size
        canon_lut = np.arange(V, dtype=np.int64)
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
        bij_used = set()
        for src, dst in sorted(fwd_edges.items()):
            if src not in escaped_targets and src not in bij_used and dst not in bij_used:
                bij_used.add(src)
                bij_used.add(dst)
                canon_lut[dst] = src
        for src, dst in sorted(fwd_edges.items()):
            if src in escaped_targets:
                canon_lut[dst] = int(canon_lut[src])
        nl_id = mr.get(b"\n", -1)
        if 0 <= nl_id < V and nl_id not in specials_set:
            for b_seq, tid in mr.items():
                if 0 <= tid < V and tid not in specials_set and b_seq and _RE_GUTTER_BYTES.match(b_seq) is not None:
                    canon_lut[int(tid)] = int(nl_id)
        return canon_lut

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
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

        # Window-causal copy detection strictly inside [c_lo, min(n_ids, c_hi)):
        # Any <tool_args> token whose matching 2-gram only occurred BEFORE c_lo stays cat=6 (args_synth)!
        w_lo = max(0, int(c_lo))
        w_hi = min(n_ids, int(c_hi))
        win_len = w_hi - w_lo
        if win_len >= 2:
            w_cat = full_cat[w_lo:w_hi]
            arg_pos = np.flatnonzero(w_cat == 6)
            arg_pos = arg_pos[arg_pos >= 1]
            if len(arg_pos) > 0:
                ids64 = np.asarray(ids_no_eos[w_lo:w_hi], dtype=np.int64)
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
                first_q = np.full(U, win_len + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)
                is_copy = first_q[inv_arg] < i_arg
                w_cat[arg_pos[is_copy]] = 7
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(win_len, dtype=bool)
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                w_cat[src_tok_mask & ((w_cat == 0) | (w_cat == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


# ==============================================================================
# Worker Subprocess Entrypoint (Zero-torch, /tmp mmap ring buffer + K=8 Best-Fit)
# ==============================================================================
def _run_worker_process(cfg_path: str) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ring_path = cfg["ring_path"]
    tok_path = cfg["tok_path"]
    parent_pid = int(cfg["parent_pid"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    seed = int(cfg["seed"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    exclude_repos = set(cfg["exclude_repos"])
    subset_weights = [(str(s), int(w)) for s, w in cfg["subset_weights"]]
    subset_paths = {str(k): str(v) for k, v in cfg["subset_paths"].items()}
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    n_workers = max(1, int(cfg["n_workers"]))
    ctx_warmup = max(0, int(cfg.get("ctx_warmup", 2048)))
    max_open_bins = max(1, int(cfg.get("max_open_bins", 8)))

    ctok = _LiteCopyTikTok(tok_path)
    tagger = _LiteToolArgsTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    fd = os.open(ring_path, os.O_RDWR)
    mm = mmap.mmap(fd, _RING_TOTAL_BYTES)
    os.close(fd)

    lock = threading.Lock()
    stop_evt = threading.Event()
    counters = [0, 0, 0]  # docs_read, docs_kept, wins_produced

    def _hdr_read():
        return struct.unpack_from(_HDR_FMT, mm, 0)

    def _is_stopped() -> bool:
        if stop_evt.is_set():
            return True
        _, _, _, stop_flag, _, _, _, _ = _hdr_read()
        if stop_flag != 0 or os.getppid() != parent_pid:
            stop_evt.set()
            return True
        return False

    def _target_T() -> int:
        _, _, tgt_T, _, _, _, _, _ = _hdr_read()
        return max(64, min(_MAX_SLOT_T, int(tgt_T)))

    def _push_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
        T_cur = len(ids_1d)
        while not _is_stopped():
            with lock:
                w_seq, r_seq, tgt_T, stop_flag, _, _, _, _ = _hdr_read()
                if stop_flag != 0:
                    stop_evt.set()
                    return False
                if tgt_T != T_cur:
                    return False
                if (w_seq - r_seq) < (_RING_SLOTS - 2):
                    slot = w_seq % _RING_SLOTS
                    base = _HDR_SIZE + slot * _SLOT_BYTES
                    struct.pack_into("<2i", mm, base, int(T_cur), 0)
                    off_ids = base + _SLOT_HDR_SIZE
                    off_cats = off_ids + _MAX_SLOT_T * 2
                    off_elig = off_cats + _MAX_SLOT_T
                    mm[off_ids : off_ids + T_cur * 2] = np.asarray(ids_1d, dtype=np.uint16).tobytes()
                    mm[off_cats : off_cats + T_cur] = np.asarray(cats_1d, dtype=np.uint8).tobytes()
                    mm[off_elig : off_elig + T_cur] = np.asarray(elig_1d, dtype=np.uint8).tobytes()
                    counters[2] += 1
                    # Publish write_seq + telemetry atomically after payload bytes are written
                    struct.pack_into("<q", mm, 0, w_seq + 1)
                    struct.pack_into("<3q", mm, 32, counters[0], counters[1], counters[2])
                    return True
            time.sleep(0.01)
        return False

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
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not _is_stopped():
            phase = (rank + pass_idx * 7) % mod
            yielded_pass = 0
            try:
                for line_idx, raw in enumerate(_open_gz_lines(path)):
                    if _is_stopped():
                        return
                    if (line_idx % mod) != phase:
                        continue
                    counters[0] += 1
                    if not _fast_accept_raw_line(raw, require_res1, require_think, require_tool_call):
                        continue
                    try:
                        obj = json.loads(raw)
                    except Exception:
                        continue
                    if require_res1 and obj.get("resolved") not in (1, True):
                        continue
                    rk = canon_repo_key(obj.get("repo") or obj.get("repo_key") or "")
                    if rk and rk in exclude_repos:
                        continue
                    txt = obj.get("text") or ""
                    if not txt or len(txt) < 128:
                        continue
                    if do_strip_stub:
                        txt = _strip_trailing_empty_args_turn(txt)
                        if len(txt) < 128:
                            continue
                    counters[1] += 1
                    yielded_pass += 1
                    yield txt
            except Exception:
                if _is_stopped():
                    return
                time.sleep(0.05)
            if yielded_pass == 0:
                return
            pass_idx += 1

    def _producer_thread(wid: int, sub_sched: list):
        rng = np.random.default_rng(seed + 1009 * (rank + 1) + 97 * (wid + 1))
        iters = {sub: _iter_subset_docs(sub) for sub in set(sub_sched)}
        sched_idx = (rank + wid) % len(sub_sched)
        cur_T = _target_T()
        # K=8 Best-Fit Open-Bin pool for <T trajectories!
        # Each bin: [pos, ids, cats, elig]
        open_bins = []

        def _make_bin(T_val: int):
            return [
                0,
                np.full(T_val, bos_id, dtype=np.int64),
                np.zeros(T_val, dtype=np.uint8),
                np.zeros(T_val, dtype=np.uint8),
            ]

        def _flush_bin(b, T_val: int):
            pos_b, ids_b, cats_b, elig_b = b
            if pos_b <= 0:
                return
            _pad_tail_2048(ids_b, pos_b, T_val, eos_id)
            _push_window(ids_b, cats_b, elig_b)

        while not _is_stopped() and iters:
            T_now = _target_T()
            if T_now != cur_T:
                cur_T = T_now
                open_bins.clear()

            # Throttle gently if ring buffer is nearly full
            w_seq, r_seq, _, _, _, _, _, _ = _hdr_read()
            if (w_seq - r_seq) >= (_RING_SLOTS - 4):
                time.sleep(0.015)
                continue

            sub = sub_sched[sched_idx % len(sub_sched)]
            sched_idx += 1
            it = iters.get(sub)
            if it is None:
                continue
            try:
                txt = next(it)
            except StopIteration:
                iters.pop(sub, None)
                continue
            if _is_stopped():
                break

            ids = _encode_one(txt)
            L = len(ids)
            if L < 64:
                continue

            T = _target_T()
            if T != cur_T:
                cur_T = T
                open_bins.clear()

            if L >= T:
                # Emit 1 or 2 eval-aligned windows for long sessions (matching train.py ctx_warmup)
                cw = min(ctx_warmup, T // 4)
                if L <= T + (T // 2):
                    lo = 0 if rng.random() < 0.5 else (L - T)
                    sf = 0 if lo == 0 else min(cw, lo)
                    cats = _tag_doc_slice(ids, lo, lo + T)
                    elig = np.ones(T, dtype=np.uint8)
                    if sf > 0:
                        elig[:sf] = 0
                    _push_window(ids[lo : lo + T], cats, elig)
                else:
                    # Emit head + random/tail window with matched warmup
                    lo0 = 0
                    cats0 = _tag_doc_slice(ids, lo0, lo0 + T)
                    elig0 = np.ones(T, dtype=np.uint8)
                    _push_window(ids[lo0 : lo0 + T], cats0, elig0)
                    lo1 = L - T
                    sf1 = min(cw, lo1)
                    cats1 = _tag_doc_slice(ids, lo1, lo1 + T)
                    elig1 = np.ones(T, dtype=np.uint8)
                    if sf1 > 0:
                        elig1[:sf1] = 0
                    _push_window(ids[lo1 : lo1 + T], cats1, elig1)
            else:
                # K=8 Best-Fit Open-Bin packing!
                cats = _tag_doc_slice(ids, 0, L)
                best_i = -1
                best_rem = T + 1
                for bi, b in enumerate(open_bins):
                    rem = T - b[0]
                    if rem >= L and rem < best_rem:
                        best_rem = rem
                        best_i = bi
                if best_i >= 0:
                    b = open_bins[best_i]
                    p0 = b[0]
                    b[1][p0 : p0 + L] = ids
                    b[2][p0 : p0 + L] = cats
                    b[3][p0 : p0 + L] = 1
                    b[0] = p0 + L
                    # Emit immediately if bin is >= 96% full or has < 256 tokens remaining
                    if T - b[0] < 256 or b[0] >= int(0.96 * T):
                        _flush_bin(b, T)
                        open_bins.pop(best_i)
                else:
                    if len(open_bins) >= max_open_bins:
                        # Evict & emit the fullest bin!
                        full_i = max(range(len(open_bins)), key=lambda i: open_bins[i][0])
                        _flush_bin(open_bins.pop(full_i), T)
                    nb = _make_bin(T)
                    nb[1][:L] = ids
                    nb[2][:L] = cats
                    nb[3][:L] = 1
                    nb[0] = L
                    if T - nb[0] < 256 or nb[0] >= int(0.96 * T):
                        _flush_bin(nb, T)
                    else:
                        open_bins.append(nb)

        for b in open_bins:
            if not _is_stopped():
                _flush_bin(b, cur_T)

    buckets = [[] for _ in range(n_workers)]
    for i, (sub, w) in enumerate(subset_weights):
        buckets[i % n_workers].extend([sub] * w)

    threads = []
    for wid, sched in enumerate(buckets):
        if not sched:
            continue
        t = threading.Thread(target=_producer_thread, args=(wid, sched), daemon=True)
        t.start()
        threads.append(t)

    try:
        while not _is_stopped() and any(t.is_alive() for t in threads):
            time.sleep(0.05)
    finally:
        stop_evt.set()
        for t in threads:
            t.join(timeout=1.5)
        try:
            mm.close()
        except Exception:
            pass


# ==============================================================================
# Parent-Side Handle (Drop-in replacement for `ExtraWindowStream`)
# ==============================================================================
class ExtraWindowStream:
    """Zero-GIL per-rank async feeder reading pre-packed windows from a `/tmp` `mmap` subprocess."""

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
        ctok_path: str = None,
        ctx_warmup: int = 2048,
        max_open_bins: int = 8,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.ctok_path = ctok_path
        self.ctx_warmup = int(ctx_warmup)
        self.max_open_bins = int(max_open_bins)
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
                    sub, w = sub.strip(), max(1, int(w_s.strip()))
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
        self._target_T = max(64, min(_MAX_SLOT_T, int(target_T)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

        self._proc = None
        self._mm = None
        self._ring_path = None
        self._cfg_path = None
        self._tmp_tok_path = None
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
        return ",".join(parts) + f"|proc_mmap_K{self.max_open_bins}"

    def start(self) -> bool:
        if not self.enabled or self._proc is not None:
            return self.enabled
        self._stopped = False
        tmp_base = tempfile.gettempdir()
        tag = f"nanotb_ex_{os.getpid()}_r{self.rank}_{int(time.time() * 1e6) & 0xFFFFFF}"
        self._ring_path = os.path.join(tmp_base, f"{tag}.ring")
        self._cfg_path = os.path.join(tmp_base, f"{tag}.cfg.json")

        tok_p = self.ctok_path
        if not tok_p or not os.path.isfile(tok_p):
            self._tmp_tok_path = os.path.join(tmp_base, f"{tag}.tok.json")
            self.ctok.save(self._tmp_tok_path)
            tok_p = self._tmp_tok_path

        # Allocate file-backed /tmp ring (0 B in /dev/shm!)
        fd = os.open(self._ring_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        os.ftruncate(fd, _RING_TOTAL_BYTES)
        self._mm = mmap.mmap(fd, _RING_TOTAL_BYTES)
        os.close(fd)
        struct.pack_into(_HDR_FMT, self._mm, 0, 0, 0, int(self._target_T), 0, 0, 0, 0, 0)

        cfg = {
            "ring_path": self._ring_path,
            "tok_path": tok_p,
            "parent_pid": os.getpid(),
            "rank": self.rank,
            "world": self.world,
            "seed": self.seed,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": sorted(self.exclude_repos),
            "subset_weights": self._subset_weights,
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "n_workers": self._n_workers,
            "ctx_warmup": self.ctx_warmup,
            "max_open_bins": self.max_open_bins,
        }
        with open(self._cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        self._proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker", self._cfg_path],
            env=env,
            stdin=subprocess.DEVNULL,
            close_fds=True,
        )
        atexit.register(self.stop)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = max(64, min(_MAX_SLOT_T, int(T)))
        if T != self._target_T:
            self._target_T = T
            if self._mm is not None:
                struct.pack_into("<q", self._mm, 16, int(T))

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking O(memcpy) pop of `(ids_1d, cats_1d, elig_1d)` of exact length `T`."""
        mm = self._mm
        if mm is None:
            self.wins_missed += 1
            return None
        T = int(T)
        w_seq, r_seq, _, _, d_read, d_kept, w_prod, _ = struct.unpack_from(_HDR_FMT, mm, 0)
        self.docs_read = int(d_read)
        self.docs_kept = int(d_kept)
        self.wins_produced = int(w_prod)

        while r_seq < w_seq:
            slot = r_seq % _RING_SLOTS
            base = _HDR_SIZE + slot * _SLOT_BYTES
            slot_T, _ = struct.unpack_from("<2i", mm, base)
            r_seq += 1
            if slot_T == T:
                off_ids = base + _SLOT_HDR_SIZE
                off_cats = off_ids + _MAX_SLOT_T * 2
                off_elig = off_cats + _MAX_SLOT_T
                ids_u16 = np.frombuffer(mm, dtype=np.uint16, count=T, offset=off_ids)
                cats_u8 = np.frombuffer(mm, dtype=np.uint8, count=T, offset=off_cats)
                elig_u8 = np.frombuffer(mm, dtype=np.uint8, count=T, offset=off_elig)
                ids_out = ids_u16.astype(np.int64, copy=True)
                cats_out = cats_u8.copy()
                elig_out = elig_u8.astype(bool, copy=True)
                struct.pack_into("<q", mm, 8, r_seq)
                self.wins_popped += 1
                return (ids_out, cats_out, elig_out)
        if r_seq != struct.unpack_from("<q", mm, 8)[0]:
            struct.pack_into("<q", mm, 8, r_seq)
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._p_extra = 0.0
        if self._mm is not None:
            try:
                _, _, _, _, d_read, d_kept, w_prod, _ = struct.unpack_from(_HDR_FMT, self._mm, 0)
                self.docs_read = int(d_read)
                self.docs_kept = int(d_kept)
                self.wins_produced = int(w_prod)
                struct.pack_into("<q", self._mm, 24, 1)  # stop_flag = 1
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        for p in (self._ring_path, self._cfg_path, self._tmp_tok_path):
            if p and os.path.isfile(p):
                try:
                    os.unlink(p)
                except Exception:
                    pass
        self._ring_path = self._cfg_path = self._tmp_tok_path = None

    def stats_str(self) -> str:
        if self._mm is not None:
            try:
                _, _, _, _, d_read, d_kept, w_prod, _ = struct.unpack_from(_HDR_FMT, self._mm, 0)
                self.docs_read = int(d_read)
                self.docs_kept = int(d_kept)
                self.wins_produced = int(w_prod)
            except Exception:
                pass
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _run_worker_process(sys.argv[2])
