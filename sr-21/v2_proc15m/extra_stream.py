"""GIL-free subprocess & async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention (`use_subproc=True`, default): lightweight `subprocess.Popen` workers (`0` torch/triton
  imports, `0` GPU HBM, same OS process group, instant stdin-EOF `os._exit(0)` cleanup) perform gzip decompression,
  `json.loads`, `CopyTikTok` encoding, Power-2 `<tool_args>` window selection, and 9-category tagging out-of-process,
  streaming compact binary frames over an OS pipe to a C-level `readinto` receiver thread in `train.py`.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / Power-EMA / temperature calibration.
"""
import atexit
import gzip
import io
import json
import os
import pickle
import re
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

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_FRAME_MAGIC = 0x5857494E
_HDR_STRUCT = struct.Struct("<IIIII")  # (magic, T, gen_id, docs_read_delta, docs_kept_delta)
_CTRL_STRUCT = struct.Struct("<iii")   # (stop_flag, target_T, gen_id)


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

    from concurrent.futures import ThreadPoolExecutor

    sub_targets = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                sub_targets.append((sub, p))
                break

    with ThreadPoolExecutor(max_workers=8) as pool:
        prim_fut = pool.submit(_sample_gz_lines, prim_path, primary_sample_lines) if prim_path is not None else None
        sub_futs = [
            (sub, gz_path, pool.submit(_sample_gz_lines, gz_path, subset_sample_lines))
            for sub, gz_path in sub_targets
        ]
        prim_raw = prim_fut.result() if prim_fut is not None else []
        sub_samples = [(sub, gz_path, fut.result()) for sub, gz_path, fut in sub_futs]

    prim_tools = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_raw:
        prim_objs = []
        for raw in prim_raw:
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
    for sub, gz_path, lines in sub_samples:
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


def _select_argdense_window_offset(
    cats_full: np.ndarray,
    L: int,
    T: int,
    phase: float,
    gamma: float,
    alpha: float,
) -> int:
    """Quadratic-sharpened proportional `<tool_args>` QMC window selector (`w_i = c_i^gamma + alpha * mean(c^gamma)`)."""
    if L <= T:
        return 0
    if gamma <= 0.0:
        return int(phase * (L - T))
    stride = max(1024, T // 2)
    starts = list(range(0, L - T + 1, stride))
    if starts[-1] != (L - T):
        starts.append(L - T)
    if len(starts) <= 1:
        return starts[0]
    is_arg = ((cats_full == 6) | (cats_full == 7)).astype(np.int32)
    cs = np.empty(L + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(is_arg, out=cs[1:])
    sf0 = min(128, T // 32)
    c_arr = np.empty(len(starts), dtype=np.float64)
    for idx, st in enumerate(starts):
        lo_sc = st + (sf0 if st > 0 else 0)
        c_arr[idx] = float(max(0, cs[st + T] - cs[lo_sc]))
    tot_c = float(c_arr.sum())
    if tot_c <= 0.0:
        return starts[min(len(starts) - 1, int(phase * len(starts)))]
    cg = np.power(c_arr, float(gamma))
    w = cg + float(alpha) * float(cg.mean())
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return starts[min(len(starts) - 1, int(phase * len(starts)))]
    cdf = np.cumsum(w) / w_sum
    pick = int(np.searchsorted(cdf, phase, side="right"))
    if pick >= len(starts):
        pick = len(starts) - 1
    return int(starts[pick])


class _LiteCopyTikTok:
    """Zero-torch pure-tiktoken mirror of `model.CopyTikTok` (`100%` bit-exact `encode_to_numpy`)."""

    def __init__(self, tok_state: dict):
        import tiktoken

        self.pat_str = tok_state["pat_str"]
        self.mergeable_ranks = tok_state["mergeable_ranks"]
        self.special_tokens = dict(tok_state["special_tokens"])
        self.system_bodies = {str(k): int(v) for k, v in (tok_state.get("system_bodies") or {}).items()}
        self.bos_id = int(tok_state["bos_id"])
        self.eos_id = int(tok_state["eos_id"])
        self.vocab_size = int(tok_state["vocab_size"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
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


class _LiteSliceTagger:
    """Zero-torch pure-NumPy/PyArrow mirror of `train.ToolArgsTokenTagger` (`100%` bit-exact `tag_session_slice`)."""

    def __init__(self, tag_state: dict):
        self.pb = tag_state["pb"]
        self.pb_obj = np.asarray(self.pb, dtype=object)
        self.pb_lens = tag_state["pb_lens"]
        try:
            import pyarrow as _pa
            import pyarrow.compute as _pc

            self._pa = _pa
            self._pc = _pc
            n = len(self.pb)
            offs = np.zeros(n + 1, dtype=np.int64)
            for idx, b in enumerate(self.pb):
                offs[idx + 1] = offs[idx] + len(b)
            blob = b"".join(self.pb)
            self._pa_table = _pa.Array.from_buffers(
                _pa.large_binary(), n, [None, _pa.py_buffer(offs), _pa.py_buffer(blob)]
            )
        except Exception:
            self._pa = None
            self._pc = None
            self._pa_table = None
        self.sh_id = tag_state["sh_id"]
        self.eh_id = tag_state["eh_id"]
        self.eot_id = tag_state["eot_id"]
        self.asst_ids = tag_state["asst_ids"]
        self.user_ids = tag_state["user_ids"]
        self.sys_ids = tag_state["sys_ids"]
        self.canon_lut = tag_state["canon_lut"]
        self.enabled = bool(tag_state["enabled"])

    def _gather_raw_bytes(self, body_ids: np.ndarray):
        if self._pa_table is not None:
            idx = np.ascontiguousarray(body_ids, dtype=np.uint32)
            keys = self._pa.Array.from_buffers(self._pa.uint32(), len(idx), [None, self._pa.py_buffer(idx)])
            values = self._pc.take(self._pa_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            return memoryview(data)[:end], values
        return b"".join(self.pb_obj[body_ids].tolist()), None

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
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        asst_spans = []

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
                full_cat[c_start : q + 1] = 4
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))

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

        if asst_spans:
            all_asst_ids = (
                ids_no_eos[asst_spans[0][0] : asst_spans[0][1]]
                if len(asst_spans) == 1
                else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
            )
            b_all, _keep_ref = self._gather_raw_bytes(all_asst_ids)
            all_lens = pb_lens[all_asst_ids]
            all_cum = np.empty(len(all_asst_ids) + 1, dtype=np.int64)
            all_cum[0] = 0
            np.cumsum(all_lens, out=all_cum[1:])
            tok_off = 0
            for c_start, body_end in asst_spans:
                n_t = body_end - c_start
                b0 = int(all_cum[tok_off])
                b1 = int(all_cum[tok_off + n_t])
                lens = all_lens[tok_off : tok_off + n_t]
                last_b = (all_cum[tok_off + 1 : tok_off + n_t + 1] - b0) - 1
                valid_tok = lens > 0

                pos = b0
                if b1 > b0 and b_all[b0] == 10:
                    pos = b0 + 1
                if b1 - pos >= 7 and b_all[pos : pos + 7] == b"<think>":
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
            del b_all, _keep_ref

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


def _rescope_cropped_copy_cats_inplace(
    w_ids: np.ndarray, w_cats: np.ndarray, canon_lut: np.ndarray, lo_chk: int = 0
) -> None:
    """Flips `cat=7 -> 6` on cropped windows (`off > 0`) whenever the 2-gram antecedent fell before the visible window."""
    n = len(w_ids)
    if n == 0 or canon_lut is None:
        return
    if lo_chk <= 0 and w_cats[0] == 7:
        w_cats[0] = 6
    start_p = max(1, int(lo_chk))
    if start_p >= n:
        return
    cpy_rel = np.flatnonzero(w_cats[start_p:n] == 7)
    if len(cpy_rel) == 0:
        return
    cpy_pos = cpy_rel + start_p
    canon_ids = canon_lut[np.asarray(w_ids, dtype=np.int64)]
    bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
    i_cpy = cpy_pos - 1
    cpy_keys = bg_canon[i_cpy]
    uniq_keys, inv_cpy = np.unique(cpy_keys, return_inverse=True)
    U = len(uniq_keys)
    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    first_q = np.full(U, n + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    lost_ante = first_q[inv_cpy] >= i_cpy
    if np.any(lost_ante):
        w_cats[cpy_pos[lost_ante]] = 6


class _WindowProducerCore:
    """Shared deterministic window producer used identically by in-process threads and out-of-process workers."""

    def __init__(
        self,
        ctok,
        tagger,
        *,
        bos_id: int,
        eos_id: int,
        rank: int,
        world: int,
        subset_paths: dict,
        lang_sorted_subs: set,
        strip_stub_subs: set,
        lang_sorted_stride: int,
        require_res1: bool,
        require_think: bool,
        require_tool_call: bool,
        exclude_repos: set,
        win_pow_gamma: float,
        win_pow_alpha: float,
        ctx_warmup: int,
        ctx_ramp_len: int,
        ctx_ramp_min: float,
        open_bins: int = 1,
        copy_win_scope: bool = False,
    ):
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.subset_paths = dict(subset_paths)
        self.lang_sorted_subs = set(lang_sorted_subs)
        self.strip_stub_subs = set(strip_stub_subs)
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = bool(require_tool_call)
        self.exclude_repos = set(exclude_repos)
        self.win_pow_gamma = float(win_pow_gamma)
        self.win_pow_alpha = float(win_pow_alpha)
        self.ctx_warmup = int(ctx_warmup)
        self.ctx_ramp_len = int(ctx_ramp_len)
        self.ctx_ramp_min = float(ctx_ramp_min)
        self.open_bins = max(1, int(open_bins))
        self.copy_win_scope = bool(copy_win_scope)
        self.docs_read = 0
        self.docs_kept = 0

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

    def _iter_subset_docs(self, sub: str, is_stopped_fn):
        path = self.subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self.lang_sorted_subs else 1
        do_strip_stub = sub in self.strip_stub_subs
        mod = self.world * stride_mult
        pass_idx = 0
        while not is_stopped_fn():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx & 63) == 0 and is_stopped_fn():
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

    def run_loop(self, wid: int, sched: list, get_ctrl_fn, throttle_fn, emit_fn) -> None:
        """`get_ctrl_fn() -> (stopped, T, gen_id)`, `throttle_fn() -> bool`."""
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub, lambda: get_ctrl_fn()[0]) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        open_list = []
        pack_T = 0
        pack_gen = -1
        doc_seq = wid * 1000003
        max_open = self.open_bins

        def _new_bin(T: int):
            return [
                np.full(T, self.bos_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=bool),
                np.zeros(T, dtype=np.float32),
                0,
            ]

        def _reset_all(T: int, gen_id: int):
            nonlocal open_list, pack_T, pack_gen
            open_list = []
            pack_T = T
            pack_gen = gen_id

        while True:
            stopped, T, gen_id = get_ctrl_fn()
            if stopped:
                return
            if throttle_fn():
                time.sleep(0.02)
                continue
            T = int(T)
            if pack_T != T or pack_gen != gen_id:
                _reset_all(T, gen_id)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                return

            stopped2, T2, gen2 = get_ctrl_fn()
            if stopped2:
                return
            if int(T2) != T or gen2 != gen_id:
                T = int(T2)
                gen_id = gen2
                _reset_all(T, gen_id)

            ids = self._encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            if L >= T:
                phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                if L == T:
                    off = 0
                    w_cats = self._tag_doc_slice(ids, 0, T)
                elif self.win_pow_gamma > 0.0:
                    cats_full = self._tag_doc_slice(ids, 0, L)
                    off = _select_argdense_window_offset(
                        cats_full, L, T, phase, self.win_pow_gamma, self.win_pow_alpha
                    )
                    w_cats = cats_full[off : off + T].copy()
                else:
                    off = int(phase * (L - T))
                    w_cats = self._tag_doc_slice(ids, off, off + T)
                w_ids = ids[off : off + T].copy()
                w_elig = np.ones(T, dtype=bool)
                w_mult = np.ones(T, dtype=np.float32)
                if off > 0:
                    if self.ctx_ramp_len > 0:
                        sf = min(max(0, self.ctx_warmup), T // 4)
                        if sf > 0:
                            w_elig[:sf] = False
                            w_mult[:sf] = 0.0
                        r_end = min(T, max(sf, int(self.ctx_ramp_len * (T / 32768.0))))
                        if r_end > sf:
                            w_mult[sf:r_end] = np.linspace(
                                self.ctx_ramp_min, 1.0, r_end - sf, endpoint=False, dtype=np.float32
                            )
                    else:
                        sf = min(max(0, self.ctx_warmup), min(2048, T // 4))
                        w_elig[:sf] = False
                        w_mult[:sf] = 0.0
                    if self.copy_win_scope and getattr(self.tagger, "enabled", False):
                        _rescope_cropped_copy_cats_inplace(
                            w_ids, w_cats, getattr(self.tagger, "canon_lut", None), lo_chk=sf
                        )
                emit_fn(w_ids, w_cats, w_elig, w_mult, T, gen_id)
            else:
                cats = self._tag_doc_slice(ids, 0, L)
                best_i = -1
                best_after = -1
                for bi, b in enumerate(open_list):
                    after = b[4] + L
                    if after <= T and after > best_after:
                        best_after = after
                        best_i = bi
                if best_i < 0:
                    if len(open_list) < max_open:
                        open_list.append(_new_bin(T))
                        best_i = len(open_list) - 1
                    else:
                        flush_i = max(range(len(open_list)), key=lambda k: open_list[k][4])
                        fb = open_list[flush_i]
                        if fb[4] > 0:
                            _pad_tail_2048(fb[0], fb[4], T, self.eos_id)
                            emit_fn(fb[0], fb[1], fb[2], fb[3], T, gen_id)
                        open_list[flush_i] = _new_bin(T)
                        best_i = flush_i
                tb = open_list[best_i]
                p0 = tb[4]
                tb[0][p0 : p0 + L] = ids
                tb[1][p0 : p0 + L] = cats
                tb[2][p0 : p0 + L] = True
                tb[3][p0 : p0 + L] = 1.0
                tb[4] = p0 + L
                if tb[4] >= T - 256:
                    _pad_tail_2048(tb[0], tb[4], T, self.eos_id)
                    emit_fn(tb[0], tb[1], tb[2], tb[3], T, gen_id)
                    open_list.pop(best_i)


def _read_exact_into(raw_stream, buf: bytearray) -> bool:
    view = memoryview(buf)
    got = 0
    total = len(buf)
    while got < total:
        try:
            n = raw_stream.readinto(view[got:])
        except BaseException:
            return False
        if not n:
            return False
        got += n
    return True


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d[, mult_1d])` windows."""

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
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        win_pow_gamma: float = 0.0,
        win_pow_alpha: float = 0.02,
        ctx_warmup: int = 2048,
        ctx_ramp_len: int = 0,
        ctx_ramp_min: float = 0.25,
        open_bins: int = 1,
        copy_win_scope: bool = False,
        use_subproc: bool = True,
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
        self.win_pow_gamma = float(win_pow_gamma)
        self.win_pow_alpha = float(win_pow_alpha)
        self.ctx_warmup = int(ctx_warmup)
        self.ctx_ramp_len = int(ctx_ramp_len)
        self.ctx_ramp_min = float(ctx_ramp_min)
        self.open_bins = max(1, int(open_bins))
        self.copy_win_scope = bool(copy_win_scope)

        can_subproc = (
            bool(use_subproc)
            and hasattr(ctok, "mergeable_ranks")
            and hasattr(ctok, "special_tokens")
            and hasattr(ctok, "pat_str")
            and hasattr(tagger, "canon_lut")
            and hasattr(tagger, "pb")
        )
        self.use_subproc = can_subproc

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
        self._target_gen = 0
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._ctrl_path = None
        self._state_path = None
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
        mode = "proc" if self.use_subproc else "thr"
        return f"{mode}:{','.join(parts)}"

    def _write_ctrl(self, stop_flag: int, target_T: int, gen_id: int) -> None:
        if not self._ctrl_path:
            return
        try:
            fd = os.open(self._ctrl_path, os.O_WRONLY | os.O_CREAT, 0o600)
            try:
                os.pwrite(fd, _CTRL_STRUCT.pack(int(stop_flag), int(target_T), int(gen_id)), 0)
            finally:
                os.close(fd)
        except OSError:
            pass

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        buckets = [b for b in buckets if b]
        if not buckets:
            return False

        if self.use_subproc:
            try:
                tmp_base = tempfile.gettempdir()
                os.makedirs(tmp_base, mode=0o755, exist_ok=True)
                pid = os.getpid()
                uid_tag = f"{pid}_r{self.rank}_{int(time.time() * 1000) & 0xFFFFFF}"
                self._ctrl_path = os.path.join(tmp_base, f"extra_ctrl_{uid_tag}.bin")
                self._state_path = os.path.join(tmp_base, f"extra_state_{uid_tag}.pkl")
                self._write_ctrl(0, self._target_T, self._target_gen)

                state_payload = {
                    "ctrl_path": self._ctrl_path,
                    "buckets": buckets,
                    "bos_id": self.bos_id,
                    "eos_id": self.eos_id,
                    "rank": self.rank,
                    "world": self.world,
                    "subset_paths": self._subset_paths,
                    "lang_sorted_subs": self._lang_sorted_subs,
                    "strip_stub_subs": self._strip_stub_subs,
                    "lang_sorted_stride": self.lang_sorted_stride,
                    "require_res1": self.require_res1,
                    "require_think": self.require_think,
                    "require_tool_call": self.require_tool_call,
                    "exclude_repos": self.exclude_repos,
                    "win_pow_gamma": self.win_pow_gamma,
                    "win_pow_alpha": self.win_pow_alpha,
                    "ctx_warmup": self.ctx_warmup,
                    "ctx_ramp_len": self.ctx_ramp_len,
                    "ctx_ramp_min": self.ctx_ramp_min,
                    "open_bins": self.open_bins,
                    "copy_win_scope": self.copy_win_scope,
                    "tok_state": {
                        "pat_str": self.ctok.pat_str,
                        "mergeable_ranks": self.ctok.mergeable_ranks,
                        "special_tokens": self.ctok.special_tokens,
                        "system_bodies": getattr(self.ctok, "system_bodies", None),
                        "bos_id": self.bos_id,
                        "eos_id": self.eos_id,
                        "vocab_size": int(self.ctok.vocab_size),
                    },
                    "tag_state": {
                        "pb": self.tagger.pb,
                        "pb_lens": self.tagger.pb_lens,
                        "sh_id": self.tagger.sh_id,
                        "eh_id": self.tagger.eh_id,
                        "eot_id": self.tagger.eot_id,
                        "asst_ids": list(self.tagger.asst_ids),
                        "user_ids": list(self.tagger.user_ids),
                        "sys_ids": list(self.tagger.sys_ids),
                        "canon_lut": self.tagger.canon_lut,
                        "enabled": bool(self.tagger.enabled),
                    },
                }
                with open(self._state_path, "wb") as fp:
                    pickle.dump(state_payload, fp, protocol=pickle.HIGHEST_PROTOCOL)

                child_env = dict(os.environ)
                child_env["CUDA_VISIBLE_DEVICES"] = ""
                child_env["OMP_NUM_THREADS"] = "1"
                child_env["MKL_NUM_THREADS"] = "1"
                child_env["OPENBLAS_NUM_THREADS"] = "1"
                child_env["TOKENIZERS_PARALLELISM"] = "false"
                script_path = os.path.abspath(__file__)

                for wid in range(len(buckets)):
                    proc = subprocess.Popen(
                        [sys.executable, "-B", "-u", script_path, "--_extra_subproc_worker", self._state_path, str(wid)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                        env=child_env,
                    )
                    self._procs.append(proc)
                    t = threading.Thread(
                        target=self._subproc_recv_loop,
                        args=(wid, proc),
                        name=f"extra_recv_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    t.start()
                    self._threads.append(t)

                if not self._atexit_registered:
                    atexit.register(self.stop)
                    self._atexit_registered = True
                return True
            except Exception:
                self.stop()
                self.use_subproc = False

        self._stop_evt.clear()
        for wid, sched in enumerate(buckets):
            t = threading.Thread(
                target=self._thread_producer_loop,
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
        with self._lock:
            if T != self._target_T:
                self._target_T = T
                self._target_gen += 1
                self._win_q.clear()
                gen = self._target_gen
            else:
                return
        self._write_ctrl(1 if self._stop_evt.is_set() else 0, T, gen)

    def should_use_extra(self, slot_seq=None) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if slot_seq is not None:
            x = ((self.seed ^ 0x9E3779B97F4A7C15) + int(slot_seq) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
            return (float(x >> 11) * (1.0 / 9007199254740992.0)) < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int, return_mult: bool = False):
        """Strictly non-blocking pop of `(ids_1d, cats_1d, elig_1d[, mult_1d])` of exact length `T`."""
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    if return_mult:
                        return w
                    return w[:3]
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        self._write_ctrl(1, self._target_T, self._target_gen + 1)

        procs = self._procs
        self._procs = []
        for p in procs:
            try:
                if p.stdin is not None:
                    p.stdin.close()
            except Exception:
                pass
        for p in procs:
            try:
                p.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    p.terminate()
                    p.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    try:
                        p.kill()
                        p.wait(timeout=0.5)
                    except Exception:
                        pass
                except Exception:
                    pass
            except Exception:
                pass
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass

        threads = self._threads
        self._threads = []
        for t in threads:
            if t is not threading.current_thread():
                t.join(timeout=2.0)

        for pth in (self._ctrl_path, self._state_path):
            if pth:
                try:
                    os.unlink(pth)
                except OSError:
                    pass
        self._ctrl_path = None
        self._state_path = None

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _subproc_recv_loop(self, wid: int, proc: subprocess.Popen) -> None:
        raw_out = proc.stdout
        if raw_out is None:
            return
        hdr_buf = bytearray(_HDR_STRUCT.size)
        pay_buf = bytearray()
        pay_T = 0
        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                if not _read_exact_into(raw_out, hdr_buf):
                    return
                magic, T, gen_id, d_read, d_kept = _HDR_STRUCT.unpack(hdr_buf)
                if magic != _FRAME_MAGIC or T <= 0 or T > (1 << 20):
                    return
                need_bytes = int(T) * 10  # ids_i32(4) + cats_u8(1) + elig_u8(1) + mult_f32(4)
                if pay_T != T:
                    pay_buf = bytearray(need_bytes)
                    pay_T = int(T)
                if not _read_exact_into(raw_out, pay_buf):
                    return

                off_ids = 0
                off_cats = T * 4
                off_elig = T * 5
                off_mult = T * 6
                w_ids = np.frombuffer(pay_buf, dtype=np.int32, count=T, offset=off_ids).astype(np.int64, copy=True)
                w_cats = np.frombuffer(pay_buf, dtype=np.uint8, count=T, offset=off_cats).copy()
                w_elig = (np.frombuffer(pay_buf, dtype=np.uint8, count=T, offset=off_elig) != 0).copy()
                w_mult = np.frombuffer(pay_buf, dtype=np.float32, count=T, offset=off_mult).copy()

                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                    if gen_id == self._target_gen and T == self._target_T:
                        self._win_q.append((w_ids, w_cats, w_elig, w_mult))
                        self.wins_produced += 1
        except BaseException:
            return

    def _thread_producer_loop(self, wid: int, sched: list) -> None:
        core = _WindowProducerCore(
            self.ctok,
            self.tagger,
            bos_id=self.bos_id,
            eos_id=self.eos_id,
            rank=self.rank,
            world=self.world,
            subset_paths=self._subset_paths,
            lang_sorted_subs=self._lang_sorted_subs,
            strip_stub_subs=self._strip_stub_subs,
            lang_sorted_stride=self.lang_sorted_stride,
            require_res1=self.require_res1,
            require_think=self.require_think,
            require_tool_call=self.require_tool_call,
            exclude_repos=self.exclude_repos,
            win_pow_gamma=self.win_pow_gamma,
            win_pow_alpha=self.win_pow_alpha,
            ctx_warmup=self.ctx_warmup,
            ctx_ramp_len=self.ctx_ramp_len,
            ctx_ramp_min=self.ctx_ramp_min,
            open_bins=self.open_bins,
            copy_win_scope=self.copy_win_scope,
        )
        prev_r = 0
        prev_k = 0

        def _get_ctrl():
            return (self._stop_evt.is_set(), self._target_T, self._target_gen)

        def _throttle():
            return len(self._win_q) >= (self._win_q.maxlen - 4)

        def _emit(w_ids, w_cats, w_elig, w_mult, T, gen_id):
            nonlocal prev_r, prev_k
            dr = core.docs_read - prev_r
            dk = core.docs_kept - prev_k
            prev_r = core.docs_read
            prev_k = core.docs_kept
            with self._lock:
                self.docs_read += dr
                self.docs_kept += dk
                if gen_id == self._target_gen and T == self._target_T:
                    self._win_q.append((w_ids, w_cats, w_elig, w_mult))
                    self.wins_produced += 1

        try:
            core.run_loop(wid, sched, _get_ctrl, _throttle, _emit)
        except BaseException:
            return


def _subproc_worker_entry(state_path: str, wid: int) -> None:
    """Entry point for out-of-process worker (`python3 -u extra_stream.py --_extra_subproc_worker <pkl> <wid>`)."""
    def _stdin_eof_watchdog():
        try:
            while sys.stdin.buffer.read(64):
                pass
        except BaseException:
            pass
        os._exit(0)

    wd = threading.Thread(target=_stdin_eof_watchdog, name="extra_stdin_wd", daemon=True)
    wd.start()

    ctrl_fd = -1
    try:
        with open(state_path, "rb") as fp:
            st = pickle.load(fp)
        sched = st["buckets"][wid]
        ctrl_path = st["ctrl_path"]
        ctrl_fd = os.open(ctrl_path, os.O_RDONLY)
        ctok = _LiteCopyTikTok(st["tok_state"])
        tagger = _LiteSliceTagger(st["tag_state"])
        core = _WindowProducerCore(
            ctok,
            tagger,
            bos_id=st["bos_id"],
            eos_id=st["eos_id"],
            rank=st["rank"],
            world=st["world"],
            subset_paths=st["subset_paths"],
            lang_sorted_subs=st["lang_sorted_subs"],
            strip_stub_subs=st["strip_stub_subs"],
            lang_sorted_stride=st["lang_sorted_stride"],
            require_res1=st["require_res1"],
            require_think=st["require_think"],
            require_tool_call=st["require_tool_call"],
            exclude_repos=st["exclude_repos"],
            win_pow_gamma=st["win_pow_gamma"],
            win_pow_alpha=st["win_pow_alpha"],
            ctx_warmup=st["ctx_warmup"],
            ctx_ramp_len=st["ctx_ramp_len"],
            ctx_ramp_min=st["ctx_ramp_min"],
            open_bins=st.get("open_bins", 1),
            copy_win_scope=st.get("copy_win_scope", False),
        )

        last_ctrl = [0, 32768, 0]

        def _get_ctrl():
            try:
                raw_c = os.pread(ctrl_fd, _CTRL_STRUCT.size, 0)
                if len(raw_c) == _CTRL_STRUCT.size:
                    s_f, t_v, g_v = _CTRL_STRUCT.unpack(raw_c)
                    last_ctrl[0] = s_f
                    last_ctrl[1] = t_v
                    last_ctrl[2] = g_v
                else:
                    last_ctrl[0] = 1
            except OSError:
                last_ctrl[0] = 1
            return (bool(last_ctrl[0]), int(last_ctrl[1]), int(last_ctrl[2]))

        out_fd = sys.stdout.fileno()
        prev_r = 0
        prev_k = 0

        def _write_all(mv: memoryview) -> None:
            pos = 0
            n_tot = len(mv)
            while pos < n_tot:
                w = os.write(out_fd, mv[pos:])
                if w <= 0:
                    raise BrokenPipeError()
                pos += w

        def _emit(w_ids, w_cats, w_elig, w_mult, T, gen_id):
            nonlocal prev_r, prev_k
            dr = max(0, core.docs_read - prev_r)
            dk = max(0, core.docs_kept - prev_k)
            prev_r = core.docs_read
            prev_k = core.docs_kept
            hdr = _HDR_STRUCT.pack(_FRAME_MAGIC, int(T), int(gen_id), int(dr), int(dk))
            ids_b = np.ascontiguousarray(w_ids, dtype=np.int32).tobytes()
            cats_b = np.ascontiguousarray(w_cats, dtype=np.uint8).tobytes()
            elig_b = np.ascontiguousarray(w_elig, dtype=np.uint8).tobytes()
            mult_b = np.ascontiguousarray(w_mult, dtype=np.float32).tobytes()
            frame = hdr + ids_b + cats_b + elig_b + mult_b
            _write_all(memoryview(frame))

        core.run_loop(wid, sched, _get_ctrl, lambda: False, _emit)
    except (BrokenPipeError, OSError, ValueError, EOFError):
        pass
    finally:
        if ctrl_fd >= 0:
            try:
                os.close(ctrl_fd)
            except OSError:
                pass
    os._exit(0)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--_extra_subproc_worker":
        _subproc_worker_entry(sys.argv[2], int(sys.argv[3]))
