"""Off-process zero-GIL `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory in parallel, selecting only schema-isomorphic subsets (matching
  `<think>` usage and `<tool_call>` tool-name vocabulary) and computing relative yield weights from resolved byte
  share * resolution purity (`elig_frac ** 2`), language-sorting stride flags, and empty-argument stub stripping
  purely from runtime statistics.
- Zero Python GIL contention in the training rank process: each rank spawns a lightweight pure-CPU subprocess
  (`0` `torch`/`triton` imports) writing pre-encoded & pre-tagged `(ids, cats, elig)` windows into a lock-free
  `/tmp` `np.memmap` SPSC ring buffer (`try_pop_window(T)` is a ~10 us non-blocking memcpy).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import gzip
import io
import json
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
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
    _HAS_PA = True
except Exception:
    _pa = None
    _pc = None
    _HAS_PA = False

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 1024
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


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Matches `train._pad_tail_2048`: sparse 2048-tok `<eos>` isolation without 1-token segment explosion."""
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
            with _pa.input_stream(path, compression="gzip", buffer_size=4 * 1024 * 1024) as raw:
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
            with _pa.input_stream(path, compression="gzip", buffer_size=256 * 1024) as raw:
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
    """Parallel dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets."""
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

    sub_specs = []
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
            sub_specs.append((sub, gz_path))

    if not sub_specs:
        return info

    # Sample primary + all candidate extra subsets concurrently across GPFS spindles
    n_pool = min(24, max(2, len(sub_specs) + (1 if prim_path is not None else 0)))
    with ThreadPoolExecutor(max_workers=n_pool) as pool:
        prim_fut = pool.submit(_sample_gz_lines, prim_path, primary_sample_lines) if prim_path is not None else None
        sub_futs = [(sub, gz_p, pool.submit(_sample_gz_lines, gz_p, subset_sample_lines)) for sub, gz_p in sub_specs]
        prim_lines = prim_fut.result() if prim_fut is not None else []
        sampled_subs = [(sub, gz_p, fut.result()) for sub, gz_p, fut in sub_futs]

    prim_tools = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_lines:
        prim_objs = []
        for raw in prim_lines:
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
    for sub, gz_path, lines in sampled_subs:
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
        # Weight by resolved byte share * resolution purity (`elig_frac ** 2.0`), without penalizing
        # terminal empty-arg finish-turn stripping (<0.2% of trajectory bytes).
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * (c["elig_frac"] ** 2.0)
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


class _LiteCopyTok:
    """Pure-CPU `CopyTikTok` clone (`0` `torch` imports) bit-exact to `model.CopyTikTok.encode_to_numpy`."""

    def __init__(self, st: dict):
        import tiktoken

        self.bos_id = int(st["bos_id"])
        self.eos_id = int(st["eos_id"])
        self.vocab_size = int(st["vocab_size"])
        self.system_bodies = {str(k): int(v) for k, v in (st.get("system_bodies") or {}).items()}
        self.special_tokens = dict(st["special_tokens"])
        mergeable_ranks = st["mergeable_ranks"]
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_lite",
            pat_str=st["pat_str"],
            mergeable_ranks=mergeable_ranks,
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

    def encode_doc(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        n_raw = len(prefix) + len(tail)
        if n_raw == 0:
            return np.empty(0, dtype=np.uint32)
        first_tok = int(prefix[0]) if prefix else int(tail[0])
        last_tok = int(tail[-1]) if len(tail) > 0 else int(prefix[-1])
        need_bos = first_tok != self.bos_id
        need_eos = last_tok != self.eos_id
        out = np.empty(n_raw + int(need_bos) + int(need_eos), dtype=np.uint32)
        p = 0
        if need_bos:
            out[0] = self.bos_id
            p = 1
        if prefix:
            out[p : p + len(prefix)] = prefix
            p += len(prefix)
        if len(tail) > 0:
            out[p : p + len(tail)] = tail
            p += len(tail)
        if need_eos:
            out[p] = self.eos_id
        return out


class _LiteTagger:
    """Pure-CPU 9-category tagger with exact role headers + exact in-window `[lo, hi)` copy antecedents."""

    def __init__(self, st: dict, pb: list, pb_lens: np.ndarray):
        self.enabled = bool(st["enabled"])
        self.sh_id = st["sh_id"]
        self.eh_id = st["eh_id"]
        self.eot_id = st["eot_id"]
        self.asst_ids = list(st["asst_ids"])
        self.user_ids = list(st["user_ids"])
        self.sys_ids = list(st["sys_ids"])
        self.canon_lut = np.asarray(st["canon_lut"], dtype=np.int64)
        self.pb = pb
        self.pb_lens = pb_lens
        self._pa_table = None
        if _HAS_PA and pb:
            from itertools import accumulate
            offs_pa = np.fromiter(accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._pa_table = _pa.Array.from_buffers(
                _pa.large_binary(),
                len(pb),
                [None, _pa.py_buffer(offs_pa), _pa.py_buffer(b"".join(pb))],
            )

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

    def pick_long_offset(self, ids_no_eos: np.ndarray, L_full: int, T: int, doc_seq: int, rank: int) -> int:
        """Selects an eval-aligned `S = T // 2` strided window weighted by assistant-turn token density."""
        if L_full <= T:
            return 0
        S = max(1, T // 2)
        n_win = (L_full - T + S - 1) // S + 1
        if not self.enabled or n_win <= 1:
            phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
            return int(phase * (L_full - T))

        n_body = len(ids_no_eos)
        sh_pos = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_pos) == 0:
            phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
            return int(phase * (L_full - T))

        is_asst = np.zeros(L_full, dtype=np.int32)
        eh = self.eh_id
        eot_ptr = 0
        for p in sh_pos:
            p = int(p)
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_body - 1)
                if q >= c_start:
                    is_asst[c_start : min(L_full, q + 1)] = 1

        ps = np.empty(L_full + 1, dtype=np.int64)
        ps[0] = 0
        np.cumsum(is_asst, out=ps[1:])

        sf_mid = min(2048, T // 4)
        cands = []
        w_sum = 0.0
        for j in range(n_win):
            off_j = 0 if j == 0 else (L_full - T if j == n_win - 1 else j * S)
            sf_j = 0 if off_j == 0 else sf_mid
            a_cnt = int(ps[off_j + T] - ps[off_j + sf_j])
            wj = float(a_cnt) + 128.0
            cands.append((off_j, wj))
            w_sum += wj

        u = (((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0) * w_sum
        acc = 0.0
        for off_j, wj in cands:
            acc += wj
            if u <= acc:
                return off_j
        return cands[-1][0]

    def tag_window(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        """Tags `ids_no_eos[c_lo:c_hi]` with exact turn roles and strictly in-window `[c_lo, c_hi)` copy antecedents."""
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = min(len(ids_no_eos), c_hi)
        if not self.enabled or n_ids <= c_lo:
            return np.full(out_len, 6, dtype=np.uint8)

        prefix_ids = ids_no_eos[:n_ids]
        sh_positions = np.flatnonzero(prefix_ids == self.sh_id)
        eots = np.flatnonzero(prefix_ids == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        win_cat = np.zeros(out_len, dtype=np.uint8)
        win_body_len = n_ids - c_lo
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        # Skip turns that clearly end before `c_lo`: only the last header `< c_lo` can overlap `[c_lo, n_ids)`
        idx_first = int(np.searchsorted(sh_positions, c_lo, side="right")) - 1
        start_k = max(0, idx_first)

        for p in sh_positions[start_k:]:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(prefix_ids, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if q < c_lo or c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)
                if body_end > c_start:
                    body_ids = prefix_ids[c_start:body_end]
                    if self._pa_table is not None:
                        idx_u32 = np.ascontiguousarray(body_ids, dtype=np.uint32)
                        keys_pa = _pa.Array.from_buffers(_pa.uint32(), len(idx_u32), [None, _pa.py_buffer(idx_u32)])
                        vals_pa = _pc.take(self._pa_table, keys_pa, boundscheck=False)
                        _, obuf, dbuf = vals_pa.buffers()
                        oarr = np.frombuffer(obuf, dtype=np.int64, count=len(idx_u32) + 1)
                        ends = oarr[1:]
                        valid_tok = ends > oarr[:-1]
                        last_b = ends - 1
                        tot_b_len = int(ends[-1])
                        b_raw = memoryview(dbuf)[:tot_b_len]
                    else:
                        b_raw = b"".join(pb[int(t)] for t in body_ids)
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        last_b = ends - 1
                        valid_tok = lens > 0
                        tot_b_len = len(b_raw)

                    pos = 1 if (tot_b_len >= 1 and b_raw[:1] == b"\n") else 0
                    if tot_b_len >= pos + 7 and b_raw[pos : pos + 7] == b"<think>":
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else tot_b_len

                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3

                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    if tc_spans:
                        is_sc = valid_tok & (last_b >= pos)
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])] = 5
                        arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, tc_spans[0][0])]
                        if arg_spans:
                            s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                            e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                            j = np.searchsorted(s_arr, last_b, side="right") - 1
                            body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6

                a0 = max(c_start, c_lo)
                a1 = min(q + 1, n_ids)
                if a1 > a0:
                    win_cat[a0 - c_lo : a1 - c_lo] = loc_cat[a0 - c_start : a1 - c_start]

            elif self._match_role(prefix_ids, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                a0 = max(c_start, c_lo)
                a1 = min(q + 1, n_ids)
                if a1 > a0:
                    win_cat[a0 - c_lo : a1 - c_lo] = 2

            elif self._match_role(prefix_ids, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                a0 = max(c_start, c_lo)
                a1 = min(q + 1, n_ids)
                if a1 > a0:
                    win_cat[a0 - c_lo : a1 - c_lo] = 1

        # In-window transducer-canonicalized 2-gram copy split (6 -> 7) + hindsight copy-source tag (8)
        arg_pos = np.flatnonzero(win_cat[:win_body_len] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and win_body_len >= 2:
            win_ids = np.asarray(prefix_ids[c_lo:n_ids], dtype=np.int64)
            canon_ids = self.canon_lut[win_ids]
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

            first_q = np.full(U, win_body_len + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            win_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(win_body_len, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = win_cat[:win_body_len]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return win_cat


def _run_extra_worker(cfg_path: str) -> None:
    """Standalone pure-CPU producer subprocess writing into `/tmp` SPSC mmap ring (`0` PyTorch GIL impact)."""
    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)

    ring_dir = cfg["ring_dir"]
    ppid = int(cfg["ppid"])
    cap = int(cfg["cap"])
    max_T = int(cfg["max_T"])
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    exclude_repos = set(cfg["exclude_repos"])
    subset_weights = list(cfg["subset_weights"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])

    ctrl = np.memmap(os.path.join(ring_dir, "ctrl.i64"), dtype=np.int64, mode="r+", shape=(16,))
    slot_seq = np.memmap(os.path.join(ring_dir, "slot_seq.i64"), dtype=np.int64, mode="r+", shape=(cap,))
    lens_mm = np.memmap(os.path.join(ring_dir, "lens.i32"), dtype=np.int32, mode="r+", shape=(cap,))
    ids_mm = np.memmap(os.path.join(ring_dir, "ids.u32"), dtype=np.uint32, mode="r+", shape=(cap, max_T))
    cats_mm = np.memmap(os.path.join(ring_dir, "cats.u8"), dtype=np.uint8, mode="r+", shape=(cap, max_T))
    elig_mm = np.memmap(os.path.join(ring_dir, "elig.f16"), dtype=np.float16, mode="r+", shape=(cap, max_T))

    tok = _LiteCopyTok(cfg["tok_state"])
    tagger = _LiteTagger(cfg["tagger_state"], tok.pb, tok.pb_lens)
    bos_id = tok.bos_id
    eos_id = tok.eos_id

    sched = []
    for sub, w in subset_weights:
        sched.extend([sub] * int(w))
    if not sched:
        return

    def _should_stop() -> bool:
        return int(ctrl[3]) != 0 or os.getppid() != ppid

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not _should_stop():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx & 63) == 0 and _should_stop():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                ctrl[4] += 1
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
                ctrl[5] += 1
                yield txt
            pass_idx += 1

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
        pack_ids = np.full(T, bos_id, dtype=np.uint32)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=np.float16)
        pack_pos = 0
        pack_T = T

    def _emit_slot(w_ids: np.ndarray, w_cats: np.ndarray, w_elig: np.ndarray, T: int) -> bool:
        while not _should_stop():
            w_seq = int(ctrl[0])
            r_seq = int(ctrl[1])
            if (w_seq - r_seq) < cap:
                slot = w_seq % cap
                ids_mm[slot, :T] = w_ids
                cats_mm[slot, :T] = w_cats
                elig_mm[slot, :T] = w_elig
                lens_mm[slot] = T
                slot_seq[slot] = w_seq
                ctrl[0] = w_seq + 1
                ctrl[6] += 1
                return True
            time.sleep(0.015)
        return False

    try:
        while not _should_stop():
            w_seq = int(ctrl[0])
            r_seq = int(ctrl[1])
            if (w_seq - r_seq) >= cap:
                time.sleep(0.015)
                continue
            T = min(max_T, max(64, int(ctrl[2])))
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                return

            ids = tok.encode_doc(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1
            n_body = L - 1 if int(ids[-1]) == eos_id else L
            ids_body = ids[:n_body]

            if L >= T:
                off = 0 if L == T else tagger.pick_long_offset(ids_body, L, T, doc_seq, rank)
                if off > 0 and T >= 2 and int(ids[off]) != bos_id:
                    c_len = T - 1
                    w_ids = np.empty(T, dtype=ids.dtype)
                    w_ids[0] = bos_id
                    w_ids[1:] = ids[off : off + c_len]
                    w_cats = np.zeros(T, dtype=np.uint8)
                    w_cats[1:] = tagger.tag_window(ids_body, off, off + c_len)
                    w_elig = np.ones(T, dtype=np.float16)
                    w_elig[0] = np.float16(0.0)
                    z = min(128, c_len // 8, c_len)
                    re_i = min(max(z, min(4096, off, c_len // 2)), c_len)
                    if z > 0:
                        w_elig[1 : 1 + z] = np.float16(0.0)
                    if re_i > z:
                        w_elig[1 + z : 1 + re_i] = np.linspace(
                            0.25, 1.0, re_i - z, endpoint=False, dtype=np.float32
                        ).astype(np.float16)
                else:
                    w_ids = ids[off : off + T]
                    w_cats = tagger.tag_window(ids_body, off, off + T)
                    w_elig = np.ones(T, dtype=np.float16)
                if not _emit_slot(w_ids, w_cats, w_elig, T):
                    return
            else:
                cats = tagger.tag_window(ids_body, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit_slot(pack_ids, pack_cats, pack_elig, T):
                        return
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = np.float16(1.0)
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit_slot(pack_ids, pack_cats, pack_elig, T):
                        return
                    _reset_pack(T)
    except BaseException:
        return


class ExtraWindowStream:
    """Per-rank non-blocking off-process feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        n_workers: int = 1,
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
        self._cap = max(16, int(max_queue))
        self._target_T = int(target_T)
        self._max_T = max(32768, self._target_T)
        self._p_extra = 0.0
        self._draw_seq = 0
        self._pop_lock = threading.Lock()

        # Off-process SPSC mmap state (or thread fallback for synthetic mock tokenizers)
        self._can_offproc = (
            hasattr(ctok, "pat_str")
            and hasattr(ctok, "mergeable_ranks")
            and hasattr(ctok, "special_tokens")
            and hasattr(tagger, "canon_lut")
        )
        self._proc = None
        self._ring_dir = None
        self._ctrl = None
        self._slot_seq = None
        self._lens_mm = None
        self._ids_mm = None
        self._cats_mm = None
        self._elig_mm = None

        # Fallback thread mode state
        self._stop_evt = threading.Event()
        self._win_q = deque(maxlen=self._cap)
        self._threads = []

        # Telemetry
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

    def _sync_telemetry(self) -> None:
        if self._ctrl is not None:
            try:
                self.docs_read = int(self._ctrl[4])
                self.docs_kept = int(self._ctrl[5])
                self.wins_produced = int(self._ctrl[6])
            except Exception:
                pass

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
        if not self.enabled:
            return False
        if self._proc is not None or self._threads:
            return True
        if self._can_offproc:
            ring_dir = tempfile.mkdtemp(prefix=f"nanotb_ex_r{self.rank}_", dir="/tmp")
            self._ring_dir = ring_dir
            cap = self._cap
            max_T = self._max_T

            ctrl = np.memmap(os.path.join(ring_dir, "ctrl.i64"), dtype=np.int64, mode="w+", shape=(16,))
            ctrl[:] = 0
            ctrl[2] = self._target_T
            slot_seq = np.memmap(os.path.join(ring_dir, "slot_seq.i64"), dtype=np.int64, mode="w+", shape=(cap,))
            slot_seq[:] = -1
            lens_mm = np.memmap(os.path.join(ring_dir, "lens.i32"), dtype=np.int32, mode="w+", shape=(cap,))
            lens_mm[:] = 0
            ids_mm = np.memmap(os.path.join(ring_dir, "ids.u32"), dtype=np.uint32, mode="w+", shape=(cap, max_T))
            cats_mm = np.memmap(os.path.join(ring_dir, "cats.u8"), dtype=np.uint8, mode="w+", shape=(cap, max_T))
            elig_mm = np.memmap(os.path.join(ring_dir, "elig.f16"), dtype=np.float16, mode="w+", shape=(cap, max_T))

            self._ctrl = ctrl
            self._slot_seq = slot_seq
            self._lens_mm = lens_mm
            self._ids_mm = ids_mm
            self._cats_mm = cats_mm
            self._elig_mm = elig_mm

            cfg = {
                "ring_dir": ring_dir,
                "ppid": os.getpid(),
                "cap": cap,
                "max_T": max_T,
                "rank": self.rank,
                "world": self.world,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "exclude_repos": sorted(self.exclude_repos),
                "subset_weights": list(self._subset_weights),
                "subset_paths": dict(self._subset_paths),
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "tok_state": {
                    "pat_str": self.ctok.pat_str,
                    "mergeable_ranks": self.ctok.mergeable_ranks,
                    "special_tokens": dict(self.ctok.special_tokens),
                    "system_bodies": dict(getattr(self.ctok, "system_bodies", {}) or {}),
                    "bos_id": self.bos_id,
                    "eos_id": self.eos_id,
                    "vocab_size": int(self.ctok.vocab_size),
                },
                "tagger_state": {
                    "enabled": bool(self.tagger.enabled),
                    "sh_id": self.tagger.sh_id,
                    "eh_id": self.tagger.eh_id,
                    "eot_id": self.tagger.eot_id,
                    "asst_ids": list(self.tagger.asst_ids),
                    "user_ids": list(self.tagger.user_ids),
                    "sys_ids": list(self.tagger.sys_ids),
                    "canon_lut": np.asarray(self.tagger.canon_lut, dtype=np.int64),
                },
            }
            cfg_path = os.path.join(ring_dir, "cfg.pkl")
            with open(cfg_path, "wb") as f:
                pickle.dump(cfg, f, protocol=pickle.HIGHEST_PROTOCOL)

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("OMP_NUM_THREADS", "1")
            env.setdefault("MKL_NUM_THREADS", "1")
            self._proc = subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__), "--extra-worker", cfg_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                close_fds=True,
            )
            atexit.register(self.stop)
            return True

        # Fallback for mock tokenizers in synthetic unit tests
        self._stop_evt.clear()
        sched = []
        for sub, w in self._subset_weights:
            sched.extend([sub] * int(w))
        t = threading.Thread(target=self._fallback_thread_loop, args=(sched,), daemon=True)
        t.start()
        self._threads.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T == self._target_T:
            return
        if self._ctrl is not None:
            if T > self._max_T:
                # Re-allocate ring cleanly for larger T
                was_p = self._p_extra
                self.stop()
                self._target_T = T
                self._max_T = max(32768, T)
                self.start()
                self._p_extra = was_p
                return
            self._target_T = T
            self._ctrl[2] = T
            return
        self._target_T = T
        with self._pop_lock:
            self._win_q.clear()

    def should_use_extra(self, draw_seq: int = None) -> bool:
        if draw_seq is None:
            seq = self._draw_seq
            self._draw_seq = seq + 1
        else:
            seq = int(draw_seq)
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        # Rank-synchronized SplitMix64 draw seeded ONLY by `(self.seed, seq)` so all 8 DDP ranks
        # switch between serpentine-work-matched primary steps and dense 32K extra steps in lockstep.
        z = ((self.seed & 0xFFFFFFFFFFFFFFFF) + ((seq + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u = (z >> 11) * (1.0 / 9007199254740992.0)
        return u < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking ~10 us pop of `(ids_1d, cats_1d, elig_1d)` of exact length `T`."""
        T = int(T)
        if self._ctrl is not None:
            with self._pop_lock:
                ctrl = self._ctrl
                if ctrl is None:
                    self.wins_missed += 1
                    return None
                cap = self._cap
                w_seq = int(ctrl[0])
                r_seq = int(ctrl[1])
                while r_seq < w_seq:
                    slot = r_seq % cap
                    if int(self._slot_seq[slot]) != r_seq:
                        break
                    L = int(self._lens_mm[slot])
                    if L == T:
                        ids = self._ids_mm[slot, :T].astype(np.int64)
                        cats = self._cats_mm[slot, :T].copy()
                        elig = self._elig_mm[slot, :T].copy()
                        self._slot_seq[slot] = -1
                        ctrl[1] = r_seq + 1
                        self.wins_popped += 1
                        return ids, cats, elig
                    # Stale slot from an earlier T stage -> advance read pointer cleanly
                    self._slot_seq[slot] = -1
                    r_seq += 1
                    ctrl[1] = r_seq
            self.wins_missed += 1
            return None

        with self._pop_lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._sync_telemetry()
        if self._ctrl is not None:
            try:
                self._ctrl[3] = 1
            except Exception:
                pass
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=1.5)
        self._threads = []
        with self._pop_lock:
            self._ctrl = None
            self._slot_seq = None
            self._lens_mm = None
            self._ids_mm = None
            self._cats_mm = None
            self._elig_mm = None
        if self._ring_dir is not None:
            rd = self._ring_dir
            self._ring_dir = None
            shutil.rmtree(rd, ignore_errors=True)

    def stats_str(self) -> str:
        self._sync_telemetry()
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _fallback_thread_loop(self, sched: list) -> None:
        """Fallback in-process producer used only if a unit test supplies a mock non-CopyTikTok tokenizer."""
        if not sched:
            return
        sched_pos = self.rank % len(sched)
        while not self._stop_evt.is_set():
            if len(self._win_q) >= self._cap - 2:
                time.sleep(0.02)
                continue
            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            path = self._subset_paths[sub]
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                self.docs_read += 1
                if not _fast_accept_raw_line(raw, self.require_res1, self.require_think, self.require_tool_call):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                txt = obj.get("text") or ""
                if len(txt) < 256:
                    continue
                self.docs_kept += 1
                ids = np.asarray(self.ctok.encode(txt), dtype=np.int64)
                T = int(self._target_T)
                if len(ids) >= T:
                    off = 0 if len(ids) == T else ((self.docs_kept * 16384) % max(1, len(ids) - T + 1))
                    if off > 0 and T >= 2 and int(ids[off]) != self.bos_id:
                        c_len = T - 1
                        w_ids = np.empty(T, dtype=np.int64)
                        w_ids[0] = self.bos_id
                        w_ids[1:] = ids[off : off + c_len]
                        n_b = len(ids) - (1 if int(ids[-1]) == self.eos_id else 0)
                        w_cats = np.zeros(T, dtype=np.uint8)
                        if n_b > off:
                            w_cats[1:] = self.tagger.tag_session_slice(ids[:n_b], off, off + c_len)
                        w_elig = np.ones(T, dtype=np.float16)
                        w_elig[0] = np.float16(0.0)
                    else:
                        w_ids = ids[off : off + T].copy()
                        n_b = len(w_ids) - (1 if int(w_ids[-1]) == self.eos_id else 0)
                        w_cats = np.zeros(T, dtype=np.uint8)
                        if n_b > 0:
                            w_cats[:n_b] = self.tagger.tag_session_slice(w_ids[:n_b], 0, n_b)
                        w_elig = np.ones(T, dtype=np.float16)
                    with self._pop_lock:
                        self._win_q.append((w_ids, w_cats, w_elig))
                        self.wins_produced += 1
                break


def _run_pretag_worker(cfg_path: str) -> None:
    """Pure-CPU (`0` `torch`/CUDA imports) parallel shard worker for `pretag_corpus_parallel`."""
    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    try:
        os.unlink(cfg_path)
    except OSError:
        pass
    total_toks = int(cfg["total_toks"])
    offs_sub = np.asarray(cfg["offs"], dtype=np.int64)
    if total_toks <= 0 or len(offs_sub) == 0:
        return
    toks = np.memmap(cfg["toks_path"], dtype=np.uint16, mode="r", shape=(total_toks,))
    tagger = _LiteTagger(cfg["tagger_state"], cfg["pb"], np.asarray(cfg["pb_lens"], dtype=np.int64))
    eos_id = int(cfg["eos_id"])
    fd_out = os.open(cfg["cats_path"], os.O_WRONLY)
    try:
        buf_parts = []
        buf_start = int(offs_sub[0, 0])
        buf_bytes = 0
        for i in range(len(offs_sub)):
            slo, shi = int(offs_sub[i, 0]), int(offs_sub[i, 1])
            L = shi - slo
            if L <= 0:
                continue
            if buf_parts and (buf_start + buf_bytes != slo):
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
                buf_parts.clear()
                buf_bytes = 0
            if not buf_parts:
                buf_start = slo
            has_eos = int(toks[shi - 1]) == eos_id
            ids_no_eos = np.asarray(toks[slo : shi - int(has_eos)], dtype=np.int64)
            c_arr = tagger.tag_window(ids_no_eos, 0, L)
            buf_parts.append(c_arr)
            buf_bytes += L
            if buf_bytes >= (8 << 20):
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
                buf_start += len(raw_b)
                buf_parts.clear()
                buf_bytes = 0
        if buf_parts:
            raw_b = np.concatenate(buf_parts).tobytes()
            os.pwrite(fd_out, raw_b, buf_start)
    finally:
        os.close(fd_out)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--extra-worker":
        _run_extra_worker(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--pretag-worker":
        _run_pretag_worker(sys.argv[2])
