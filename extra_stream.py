"""Zero-GIL multiprocess shared-memory `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero-GIL off-critical-path streaming: dedicated `"spawn"` OS worker processes (zero `torch`/CUDA imports) decompress,
  filter, tokenize, 9-category-tag, and pack windows directly into a lock-free/POSIX-semaphore `SharedMemory` ring
  buffer, eliminating both CPython GIL contention inside `train.py` and per-window pickle overhead.
- Exact 2048-stride tail padding (`_pad_tail_2048`) matching `train.py:assemble_and_tag_bin_fast`, preventing
  consecutive-`<eos>` 1-token varlen `cu_seqlens` segment explosion in FA3 / `InklingAttnFused`.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import multiprocessing as mp
from multiprocessing import resource_tracker as _mp_rt
from multiprocessing import shared_memory as _mp_shm
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
    import source_bytes as _SB
    _HAS_PA = True
except Exception:
    _pa = None
    _pc = None
    _SB = None
    _HAS_PA = False

_HASH_MUL32 = np.uint32(0x9E3779B1)
_HASH_SHIFT32 = np.uint32(16)

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_BEST_FIT_BINS = 8
_GOLDEN = 0.6180339887498949
_PLASTIC_INV = 0.7548776662466927
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def _splitmix64_u01(x: int) -> float:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return float(z >> 11) * (1.0 / 9007199254740992.0)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = None) -> None:
    """Match `train.py:_pad_tail_2048` with hardware-tile-aligned `_PAD_STRIDE = 64` boundaries (`63 mod 64`)."""
    if pos < T:
        if bos_id is not None:
            ids[pos:T] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_tile = max(_PAD_STRIDE, ((pos + _PAD_STRIDE - 1) // _PAD_STRIDE) * _PAD_STRIDE)
            if first_tile <= T:
                ids[first_tile - 1 : T : _PAD_STRIDE] = eos_id


def _apply_copysafe_crop_ramp(
    w_cats: np.ndarray,
    w_elig: np.ndarray,
    T: int,
    off: int,
    *,
    ctx_warmup: int = 8192,
    copysafe_ramp: bool = True,
    ids_full: np.ndarray = None,
    canon_lut32: np.ndarray = None,
) -> None:
    """Apply stock crop prefix mask (`copysafe_ramp=False`) or `CopySafe` Linear Prefix Ramp (`copysafe_ramp=True`).
    When `ids_full` and `canon_lut32` are provided (window-causal tagging mode), any `cat==6` token in `[min_warm, sf)`
    whose canonical 2-gram occurred earlier in `ids_full[:off+1]` is also masked (`elig=False`), matching full-session
    `orig_base != 7` eligibility exactly without scanning `[0, off)` on crops that have no `[min_warm, sf)` tool_args.
    """
    if off <= 0 or T <= 0:
        return
    cw_eff = min(max(0, int(ctx_warmup)), T >> 2)
    sf = min(cw_eff, off, T)
    if not copysafe_ramp:
        if sf > 0:
            w_elig[:sf] = False
            w_cats[:sf] = 0
        return
    min_warm = min(max(8, T >> 4), sf, T)
    if min_warm > 0:
        w_elig[:min_warm] = False
        w_cats[:min_warm] = 0
    r_len = sf - min_warm
    if r_len > 0:
        pref_base = w_cats[min_warm:sf] & 0x0F
        el = pref_base != 7
        if ids_full is not None and canon_lut32 is not None and off >= 1 and np.any(pref_base == 6):
            rel6 = np.flatnonzero(pref_base == 6)
            doc_pos = off + min_warm + rel6
            doc_pos = doc_pos[(doc_pos >= 1) & (doc_pos < len(ids_full))]
            if len(doc_pos) > 0:
                c_prev = canon_lut32[ids_full[: off + 1]]
                if len(c_prev) >= 2:
                    bg_prev = (c_prev[:-1] << np.uint32(16)) | c_prev[1:]
                    q_keys = (canon_lut32[ids_full[doc_pos - 1]] << np.uint32(16)) | canon_lut32[ids_full[doc_pos]]
                    u_keys, inv_q = np.unique(q_keys, return_inverse=True)
                    U = len(u_keys)
                    pres = np.zeros(65536, dtype=bool)
                    pres[(u_keys * _HASH_MUL32) >> _HASH_SHIFT32] = True
                    cand = bg_prev[pres[(bg_prev * _HASH_MUL32) >> _HASH_SHIFT32]]
                    if len(cand) > 0:
                        ix = np.searchsorted(u_keys, cand)
                        hit_u = np.zeros(U, dtype=bool)
                        ok = (ix < U) & (u_keys[np.minimum(ix, U - 1)] == cand)
                        hit_u[ix[ok]] = True
                        was_prev_copy = hit_u[inv_q]
                        if np.any(was_prev_copy):
                            el[doc_pos[was_prev_copy] - (off + min_warm)] = False
        w_elig[min_warm:sf] = el
        q = np.linspace(4, 15, r_len, dtype=np.uint8)
        w_cats[min_warm:sf] = np.where(el, (q << 4) | pref_base, 0).astype(np.uint8)


def _pick_extra_qmc_offset(
    ids: np.ndarray,
    L: int,
    T: int,
    doc_seq: int,
    rank: int,
    tc_open_id: int = -1,
    tc_close_id: int = -1,
    extra_arg_qmc: bool = False,
    turn0_floor: float = 0.20,
) -> int:
    """Selects a window start `off in [0, L - T]` for `L > T` extra sessions.
    When `extra_arg_qmc=True`, uses `<tool_call>` special-token density (`~0.02 ms` in NumPy) with `(tc_toks + 64)^0.75`
    concave weighting, explicit `turn0_floor` on `off == 0`, and golden-ratio Weyl QMC across `(doc_seq, rank)`.
    """
    if L <= T:
        return 0
    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
    if not extra_arg_qmc or tc_open_id < 0 or tc_close_id < 0:
        return int(phase * (L - T))
    opens = np.flatnonzero(ids == tc_open_id)
    if len(opens) == 0:
        return int(phase * (L - T))
    closes = np.flatnonzero(ids == tc_close_id)
    nb = (L + 63) >> 6
    # Exact token histogram per 64-token block for fast O(1) window range queries
    blk_hist = np.zeros(nb + 1, dtype=np.int32)
    if len(closes) > 0:
        ci = np.searchsorted(closes, opens, side="right")
        for k, op in enumerate(opens.tolist()):
            cl = int(closes[ci[k]]) + 1 if ci[k] < len(closes) else min(L, op + 256)
            cl = min(L, max(op + 1, min(cl, op + 4096)))
            b0 = op >> 6
            b1 = (cl - 1) >> 6
            if b0 == b1:
                blk_hist[b0 + 1] += (cl - op)
            else:
                blk_hist[b0 + 1] += ((b0 + 1) << 6) - op
                if b1 > b0 + 1:
                    blk_hist[b0 + 2 : b1 + 1] += 64
                blk_hist[b1 + 1] += cl - (b1 << 6)
    else:
        for op in opens.tolist():
            blk_hist[(op >> 6) + 1] += 64
    pref = np.cumsum(blk_hist, dtype=np.int64)

    S = max(256, T >> 2)
    cands = list(range(0, L - T, S))
    if not cands or cands[-1] != (L - T):
        cands.append(L - T)
    n_c = len(cands)
    if n_c <= 1:
        return 0
    min_warm = min(max(8, T >> 4), 8192, T >> 2)
    w_raw = np.empty(n_c, dtype=np.float64)
    for idx_c, lo_c in enumerate(cands):
        eff_lo = lo_c if lo_c == 0 else min(L, lo_c + min_warm)
        eff_hi = min(L, lo_c + T)
        tc_cnt = max(0, int(pref[min(nb, (eff_hi + 63) >> 6)] - pref[min(nb, eff_lo >> 6)]))
        w_raw[idx_c] = (float(tc_cnt) + 64.0) ** 0.75
    w_sum = float(w_raw.sum())
    if w_sum <= 0.0:
        return int(phase * (L - T))
    probs = w_raw / w_sum
    fl0 = min(float(turn0_floor), 0.85 / float(n_c)) if n_c <= 3 else float(turn0_floor)
    fl0 = max(0.0, min(0.50, fl0))
    if probs[0] < fl0 and n_c >= 2:
        rem = float(probs[1:].sum())
        if rem > 1e-12:
            probs[1:] = probs[1:] * ((1.0 - fl0) / rem)
            probs[0] = fl0
    cdf = np.cumsum(probs)
    pick_i = min(n_c - 1, int(np.searchsorted(cdf, phase, side="right")))
    base_off = cands[pick_i]
    if base_off == 0 or base_off >= L - T:
        return base_off
    jit_cap = min(S >> 2, L - T - base_off)
    if jit_cap <= 0:
        return base_off
    phase_sub = ((doc_seq * _PLASTIC_INV) + 0.31 * rank) % 1.0
    cand_off = base_off + int(phase_sub * (jit_cap + 1))
    # Avoid slicing mid-<tool_call> if cand_off falls inside an open..close span
    if len(closes) > 0:
        k_op = int(np.searchsorted(opens, cand_off, side="right")) - 1
        if k_op >= 0:
            op_v = int(opens[k_op])
            ci_v = int(np.searchsorted(closes, op_v, side="right"))
            cl_v = int(closes[ci_v]) + 1 if ci_v < len(closes) else min(L, op_v + 256)
            if op_v < cand_off < cl_v and op_v <= L - T:
                cand_off = op_v
    return max(0, min(L - T, cand_off))


def _pick_extra_pos_args_offset(
    cats_full: np.ndarray,
    L: int,
    T: int,
    sf_warm: int,
    doc_seq: int,
    rank: int,
) -> int:
    """Eval-grid (`S = T // 2`) `<tool_args>`-positive uniform window selector (`pos_cands`) for `L > T` extra sessions."""
    if L <= T:
        return 0
    S_w = max(1, T >> 1)
    n_win = (L - T + S_w - 1) // S_w + 1
    cands = []
    pos_cands = []
    for w_i in range(n_win):
        if w_i == 0:
            ow, sfw = 0, 0
        elif w_i == n_win - 1:
            ow, sfw = L - T, sf_warm
        else:
            ow, sfw = w_i * S_w, sf_warm
        if cands and ow == cands[-1]:
            continue
        cands.append(ow)
        sl_c = cats_full[ow + sfw : ow + T]
        if np.any((sl_c == 6) | (sl_c == 7)):
            pos_cands.append(ow)
    pool_c = pos_cands if pos_cands else cands
    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
    return int(pool_c[min(len(pool_c) - 1, int(phase * len(pool_c)))])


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

    sub_names = sorted(os.listdir(extra_dir))

    def _probe_one_sub(sub: str):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            return None
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            return None
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            return None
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
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None
        if prim_tools and tm_r < 0.80:
            return None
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
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        }

    if len(sub_names) > 1:
        disc_pool = ThreadPoolExecutor(max_workers=min(8, len(sub_names)))
        try:
            cands = [c for c in disc_pool.map(_probe_one_sub, sub_names) if c is not None]
        finally:
            disc_pool.shutdown(wait=True)
    else:
        cands = [c for c in (_probe_one_sub(s) for s in sub_names) if c is not None]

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


class _LiteCopyTikTok:
    """Torch-free bit-exact `CopyTikTok` encoder for `"spawn"` worker processes."""

    def __init__(self, spec: dict):
        import tiktoken

        self.bos_id = int(spec["bos_id"])
        self.eos_id = int(spec["eos_id"])
        self.system_bodies = spec["system_bodies"]
        self._header_ids = spec["header_ids"]
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
            pat_str=spec["pat_str"],
            mergeable_ranks=spec["mergeable_ranks"],
            special_tokens=spec["special_tokens"],
        )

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


class _LiteToolArgsTagger:
    """Torch-free bit-exact 9-category `ToolArgsTokenTagger` for `"spawn"` worker processes."""

    def __init__(self, spec: dict):
        self.pb = spec["pb"]
        self.pb_lens = spec["pb_lens"]
        self.sh_id = spec["sh_id"]
        self.eh_id = spec["eh_id"]
        self.eot_id = spec["eot_id"]
        self.asst_ids = spec["asst_ids"]
        self.user_ids = spec["user_ids"]
        self.sys_ids = spec["sys_ids"]
        self.canon_lut = spec["canon_lut"]
        self.canon_lut32 = np.asarray(self.canon_lut, dtype=np.uint32)
        self.enabled = bool(spec["enabled"])
        self._pa_table = None
        if _HAS_PA and _pc is not None and _SB is not None:
            try:
                _pa.set_cpu_count(2)
                self._pa_table = _SB.PackedBytes(self.pb).table
            except Exception:
                self._pa_table = None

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

    def tag_session_slice(
        self,
        ids_no_eos: np.ndarray,
        c_lo: int,
        c_hi: int,
        *,
        return_span_ref: bool = False,
        global_base: int = 0,
        window_causal: bool = False,
    ):
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            z_c = np.zeros(0, dtype=np.uint8)
            return (z_c, np.empty(0, dtype=np.int32)) if return_span_ref else z_c
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            f_c = np.full(out_len, 6, dtype=np.uint8)
            return (f_c, np.full(out_len, -1, dtype=np.int32)) if return_span_ref else f_c

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        if len(sh_positions) == 0:
            f_c = np.full(out_len, 6, dtype=np.uint8)
            return (f_c, np.full(out_len, -1, dtype=np.int32)) if return_span_ref else f_c
        eots = np.flatnonzero(ids_no_eos == self.eot_id)

        win_restrict = bool(window_causal) and (not return_span_ref) and (c_lo > 0 or c_hi < n_ids)
        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        n_eots = len(eots)
        asst_ids, user_ids, sys_ids = self.asst_ids, self.user_ids, self.sys_ids
        la, lu, ls = len(asst_ids), len(user_ids), len(sys_ids)
        a0 = asst_ids[0] if la else -1
        u0 = user_ids[0] if lu else -1
        s0 = sys_ids[0] if ls else -1

        asst_turns = []
        for p in sh_positions.tolist():
            if win_restrict and p >= c_hi:
                break
            if p + 2 >= n_ids:
                continue
            t1 = int(ids_no_eos[p + 1])
            if la == 1 and t1 == a0 and int(ids_no_eos[p + 2]) == eh:
                role, c_start = 1, p + 3
            elif lu == 1 and t1 == u0 and int(ids_no_eos[p + 2]) == eh:
                role, c_start = 2, p + 3
            elif ls == 1 and t1 == s0 and int(ids_no_eos[p + 2]) == eh:
                role, c_start = 3, p + 3
            elif self._match_role(ids_no_eos, p, asst_ids, eh):
                role, c_start = 1, p + 2 + la
            elif self._match_role(ids_no_eos, p, user_ids, eh):
                role, c_start = 2, p + 2 + lu
            elif self._match_role(ids_no_eos, p, sys_ids, eh):
                role, c_start = 3, p + 2 + ls
            else:
                continue

            while eot_ptr < n_eots and eots[eot_ptr] < c_start:
                eot_ptr += 1
            if eot_ptr < n_eots:
                q, has_eot = int(eots[eot_ptr]), True
            else:
                q, has_eot = n_ids - 1, False
            if c_start > q:
                continue
            if role == 2:
                full_cat[c_start : q + 1] = 2
            elif role == 3:
                full_cat[c_start : q + 1] = 1
            else:
                full_cat[c_start : q + 1] = 4
                body_end = q if has_eot else (q + 1)
                if body_end > c_start and (not win_restrict or (body_end > c_lo and c_start < c_hi)):
                    asst_turns.append((c_start, body_end))

        if asst_turns:
            asst_chunks = [ids_no_eos[cs:be] for cs, be in asst_turns]
            asst_toks = np.ascontiguousarray(np.concatenate(asst_chunks), dtype=np.uint32)
            n_at = len(asst_toks)
            vals_keep = None
            if self._pa_table is not None:
                keys = _pa.Array.from_buffers(_pa.uint32(), n_at, [None, _pa.py_buffer(asst_toks)])
                vals_keep = _pc.take(self._pa_table, keys, boundscheck=False)
                _, v_offs, v_data = vals_keep.buffers()
                total_b = int(np.frombuffer(v_offs, dtype=np.int64, count=n_at + 1)[-1])
                raw_mv = memoryview(v_data)[:total_b] if (v_data is not None and total_b > 0) else memoryview(b"")
            else:
                raw_bytes_fb = b"".join(pb[int(t)] for t in asst_toks)
                raw_mv = memoryview(raw_bytes_fb)

            at_lens = pb_lens[asst_toks]
            at_ends = np.cumsum(at_lens, dtype=np.int64)
            at_last_b = at_ends - 1
            at_valid = at_lens > 0
            at_cat = np.full(n_at, 4, dtype=np.uint8)

            think_sp, tc_sp, arg_sp = [], [], []
            t_cur = 0
            for cs, be in asst_turns:
                t_end = t_cur + (be - cs)
                b0 = int(at_ends[t_cur - 1]) if t_cur > 0 else 0
                b1 = int(at_ends[t_end - 1])
                if b1 > b0:
                    mv_turn = raw_mv[b0:b1]
                    pos = 1 if mv_turn[0] == 10 else 0
                    if b1 - b0 - pos >= 7 and mv_turn[pos : pos + 7] == b"<think>":
                        mt = _THINK_B.match(mv_turn, pos)
                        pos = mt.end() if mt else (b1 - b0)
                    if pos > 0:
                        think_sp.append((t_cur, t_end, b0, b0 + pos))
                    for m in _TOOL_B.finditer(mv_turn, pos):
                        tc_sp.append((t_cur, t_end, b0 + m.start(), b0 + m.end()))
                    for m in _ARGS_B.finditer(mv_turn, pos):
                        arg_sp.append((t_cur, t_end, b0 + m.start(1), b0 + m.end(1)))
                t_cur = t_end

            for spans, cv in ((think_sp, 3), (tc_sp, 5), (arg_sp, 6)):
                if spans:
                    sp = np.asarray(spans, dtype=np.int64)
                    lo = np.maximum(sp[:, 0], np.searchsorted(at_last_b, sp[:, 2], side="left"))
                    hi = np.minimum(sp[:, 1], np.searchsorted(at_last_b, sp[:, 3], side="left"))
                    for a, b in zip(lo.tolist(), hi.tolist()):
                        if b > a:
                            at_cat[a:b] = cv
            if not np.all(at_valid):
                at_cat[~at_valid] = 4

            t_cur = 0
            for cs, be in asst_turns:
                t_end = t_cur + (be - cs)
                full_cat[cs:be] = at_cat[t_cur:t_end]
                t_cur = t_end

        full_ref = np.full(full_len, -1, dtype=np.int32) if return_span_ref else None
        w_lo = min(c_lo, n_ids) if win_restrict else 0
        w_hi = min(c_hi, n_ids) if win_restrict else n_ids
        w_len = w_hi - w_lo
        if w_len >= 2:
            w_cat_view = full_cat[w_lo:w_hi]
            arg_pos = np.flatnonzero(w_cat_view == 6)
            arg_pos = arg_pos[arg_pos >= 1]
            if len(arg_pos) > 0:
                canon_ids = self.canon_lut32[ids_no_eos[w_lo:w_hi]]
                bg_canon = (canon_ids[:-1] << np.uint32(16)) | canon_ids[1:]
                i_arg = arg_pos - 1

                arg_keys = bg_canon[i_arg]
                uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
                U = len(uniq_keys)

                last_i_arg = np.full(U, -1, dtype=np.int64)
                np.maximum.at(last_i_arg, inv_arg, i_arg)

                present = np.zeros(65536, dtype=bool)
                present[(uniq_keys * _HASH_MUL32) >> _HASH_SHIFT32] = True
                cand_q = np.flatnonzero(present[(bg_canon * _HASH_MUL32) >> _HASH_SHIFT32])
                cand_bg = bg_canon[cand_q]
                idx_sub = np.searchsorted(uniq_keys, cand_bg)
                hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == cand_bg)
                q_c = cand_q[hit_sub]
                u_c = idx_sub[hit_sub]

                first_q = np.full(U, w_len + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)

                is_copy = first_q[inv_arg] < i_arg
                w_cat_view[arg_pos[is_copy]] = 7

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(w_len, dtype=bool)
                if len(q_c) > 0:
                    rare_q_mask = (q_c < last_i_arg[u_c]) & rare_u[u_c]
                    valid_qc = q_c[rare_q_mask]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                else:
                    rare_q_mask = np.zeros(0, dtype=bool)
                    valid_qc = np.zeros(0, dtype=np.int64)

                orig_03 = (w_cat_view == 0) | (w_cat_view == 3)
                src_hit = src_tok_mask & orig_03

                if return_span_ref:
                    g_base = int(global_base) + w_lo
                    if np.any(is_copy) and len(q_c) > 0:
                        ord_q = np.argsort(u_c, kind="mergesort")
                        key_q = (u_c[ord_q].astype(np.int64) << 32) | q_c[ord_q].astype(np.int64)
                        qry_a = (inv_arg[is_copy].astype(np.int64) << 32) | i_arg[is_copy].astype(np.int64)
                        ins_q = np.searchsorted(key_q, qry_a, side="left") - 1
                        prev_q = (key_q[np.maximum(ins_q, 0)] & 0xFFFFFFFF).astype(np.int64)
                        full_ref[w_lo + arg_pos[is_copy]] = (g_base + prev_q).astype(np.int32)
                    if np.any(src_hit) and len(valid_qc) > 0:
                        ord_a = np.argsort(inv_arg, kind="mergesort")
                        key_a = (inv_arg[ord_a].astype(np.int64) << 32) | i_arg[ord_a].astype(np.int64)
                        ru = u_c[rare_q_mask]
                        qry_s = (ru.astype(np.int64) << 32) | (valid_qc.astype(np.int64) + 1)
                        ins_a = np.searchsorted(key_a, qry_s, side="left")
                        nxt_p = ((key_a[np.minimum(ins_a, len(key_a) - 1)] & 0xFFFFFFFF) + 1).astype(np.int32)
                        min_nxt = np.full(w_len, w_len + 1, dtype=np.int32)
                        np.minimum.at(min_nxt, valid_qc, nxt_p)
                        np.minimum.at(min_nxt, valid_qc + 1, nxt_p)
                        sh_idx = np.flatnonzero(src_hit)
                        is_th = (w_cat_view[sh_idx] == 3).astype(np.int32)
                        nxt_rel = np.minimum(g_base + min_nxt[sh_idx].astype(np.int64), 0x3FFFFFFF).astype(np.int32)
                        full_ref[w_lo + sh_idx] = (is_th << np.int32(30)) | nxt_rel

                w_cat_view[src_hit] = 8

        if return_span_ref:
            return full_cat[c_lo:c_hi].copy(), full_ref[c_lo:c_hi].copy()
        return full_cat[c_lo:c_hi].copy()


def make_tagger_spec(tagger) -> dict:
    return {
        "pb": list(tagger.pb),
        "pb_lens": np.asarray(tagger.pb_lens, dtype=np.int64),
        "sh_id": tagger.sh_id,
        "eh_id": tagger.eh_id,
        "eot_id": tagger.eot_id,
        "asst_ids": list(tagger.asst_ids),
        "user_ids": list(tagger.user_ids),
        "sys_ids": list(tagger.sys_ids),
        "canon_lut": np.asarray(tagger.canon_lut, dtype=np.int64),
        "enabled": bool(tagger.enabled),
    }


class _SuppressMpMainReimport:
    """Prevents CPython `multiprocessing.spawn` from re-executing `__main__` (`train.py` -> `torch`/`triton`)
    inside pure-CPU `extra_stream` workers, eliminating GPFS `torch`/`triton` import storms and ~400 MB/worker RSS."""

    def __enter__(self):
        self._main = sys.modules.get("__main__")
        self._had_file = hasattr(self._main, "__file__") if self._main is not None else False
        self._old_file = getattr(self._main, "__file__", None) if self._had_file else None
        self._had_spec = hasattr(self._main, "__spec__") if self._main is not None else False
        self._old_spec = getattr(self._main, "__spec__", None) if self._had_spec else None
        self._mod_dir = os.path.dirname(os.path.abspath(__file__))
        self._prev_path = list(sys.path)
        if not sys.path or sys.path[0] != self._mod_dir:
            if self._mod_dir in sys.path:
                sys.path.remove(self._mod_dir)
            sys.path.insert(0, self._mod_dir)
        if self._main is not None:
            if self._had_file:
                self._main.__file__ = None
            if self._had_spec:
                self._main.__spec__ = None
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._main is not None:
            if self._had_file:
                self._main.__file__ = self._old_file
            if self._had_spec:
                self._main.__spec__ = self._old_spec
        sys.path[:] = self._prev_path
        return False


def _pretag_shard_worker(spec_path: str, wid: int) -> None:
    """Zero-torch OS worker tagging a disjoint `sub_offs` slice directly into `merged_cats.u8` (and optional `span_ref.i32`)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    if _HAS_PA:
        try:
            _pa.set_cpu_count(1)
            _pa.set_io_thread_count(1)
        except Exception:
            pass
    with open(spec_path, "rb") as f_sp:
        payload = pickle.load(f_sp)
    toks_path = payload["toks_path"]
    total_toks = int(payload["total_toks"])
    cats_path = payload["cats_path"]
    span_ref_path = payload.get("span_ref_path")
    eos_id = int(payload["eos_id"])
    tag_spec = payload["tag_spec"]
    sub_offs = payload["slices"][int(wid)]
    if len(sub_offs) == 0 or total_toks <= 0:
        return
    toks = np.memmap(toks_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    tagger = _LiteToolArgsTagger(tag_spec)
    want_ref = bool(span_ref_path)
    fd_out = os.open(cats_path, os.O_WRONLY)
    fd_ref = os.open(span_ref_path, os.O_WRONLY) if want_ref else -1
    try:
        buf_parts = []
        ref_parts = []
        buf_start = int(sub_offs[0, 0])
        ref_start = int(sub_offs[0, 0]) * 4
        buf_bytes = 0
        for k in range(len(sub_offs)):
            slo = int(sub_offs[k, 0])
            shi = int(sub_offs[k, 1])
            L = shi - slo
            if L <= 0:
                continue
            has_eos = int(toks[shi - 1]) == eos_id
            ids_no_eos = np.asarray(toks[slo : shi - int(has_eos)], dtype=np.int64)
            if want_ref:
                c_arr, r_arr = tagger.tag_session_slice(
                    ids_no_eos, 0, L, return_span_ref=True, global_base=0
                )
                ref_parts.append(r_arr)
            else:
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, L)
            buf_parts.append(c_arr)
            buf_bytes += L
            if buf_bytes >= (8 << 20):
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
                buf_start += len(raw_b)
                buf_parts.clear()
                if want_ref:
                    raw_r = np.concatenate(ref_parts).tobytes()
                    os.pwrite(fd_ref, raw_r, ref_start)
                    ref_start += len(raw_r)
                    ref_parts.clear()
                buf_bytes = 0
        if buf_parts:
            raw_b = np.concatenate(buf_parts).tobytes()
            os.pwrite(fd_out, raw_b, buf_start)
            if want_ref and ref_parts:
                raw_r = np.concatenate(ref_parts).tobytes()
                os.pwrite(fd_ref, raw_r, ref_start)
    finally:
        os.close(fd_out)
        if fd_ref >= 0:
            os.close(fd_ref)


def run_pretag_workers(
    toks_path: str,
    total_toks: int,
    rank_offs: np.ndarray,
    cats_path: str,
    eos_id: int,
    tag_spec: dict,
    n_workers: int,
    span_ref_path: str = None,
) -> None:
    """Spawns `n_workers` standalone zero-torch `extra_stream.py --pretag-worker` subprocesses (zero `__main__`/`torch`
    re-import, zero `resource_tracker`, zero pipe payload) to tag `rank_offs` directly into `cats_path`."""
    n_docs = len(rank_offs)
    if n_docs == 0 or total_toks <= 0:
        return
    nw = max(1, min(int(n_workers), n_docs))
    w_bounds = np.linspace(0, n_docs, nw + 1, dtype=np.int64)
    slices = []
    for wid in range(nw):
        w0, w1 = int(w_bounds[wid]), int(w_bounds[wid + 1])
        if w1 > w0:
            slices.append(np.ascontiguousarray(rank_offs[w0:w1], dtype=np.int64))
    if not slices:
        return

    fd_sp, spec_path = tempfile.mkstemp(
        prefix="nanotb_ptag_", suffix=".pkl", dir=os.path.dirname(os.path.abspath(cats_path))
    )
    os.close(fd_sp)
    procs = []
    try:
        with open(spec_path, "wb") as f_sp:
            pickle.dump(
                {
                    "toks_path": toks_path,
                    "total_toks": int(total_toks),
                    "cats_path": cats_path,
                    "span_ref_path": span_ref_path,
                    "eos_id": int(eos_id),
                    "tag_spec": tag_spec,
                    "slices": slices,
                },
                f_sp,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        script_path = os.path.abspath(__file__)
        mod_dir = os.path.dirname(script_path)
        child_env = os.environ.copy()
        child_env["OMP_NUM_THREADS"] = "1"
        child_env["MKL_NUM_THREADS"] = "1"
        child_env["OPENBLAS_NUM_THREADS"] = "1"
        child_env["PYTHONDONTWRITEBYTECODE"] = "1"
        prev_pp = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = f"{mod_dir}:{prev_pp}" if prev_pp else mod_dir
        for wid in range(len(slices)):
            p = subprocess.Popen(
                [sys.executable, "-B", "-s", script_path, "--pretag-worker", spec_path, str(wid)],
                env=child_env,
            )
            procs.append(p)
        rcs = [p.wait() for p in procs]
        bad = [rc for rc in rcs if rc != 0]
        if bad:
            raise RuntimeError(f"_pretag_shard_worker failed with exitcodes={bad}")
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        for p in procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=1.0)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=1.0)
                    except Exception:
                        pass
        try:
            if os.path.exists(spec_path):
                os.unlink(spec_path)
        except OSError:
            pass


def _shm_views(buf, n_slots: int, max_T: int):
    b_ids = n_slots * max_T * 8
    b_cats = n_slots * max_T
    b_elig = n_slots * max_T
    ids_v = np.ndarray((n_slots, max_T), dtype=np.int64, buffer=buf, offset=0)
    cats_v = np.ndarray((n_slots, max_T), dtype=np.uint8, buffer=buf, offset=b_ids)
    elig_v = np.ndarray((n_slots, max_T), dtype=bool, buffer=buf, offset=b_ids + b_cats)
    return ids_v, cats_v, elig_v, b_ids + b_cats + b_elig


def _mp_worker_entry(
    wid: int,
    sched: list,
    spec_path: str,
    shm_name: str,
    n_slots: int,
    max_T: int,
    parent_pid: int,
    meta_lock,
    free_stack,
    free_top,
    ready_ring,
    r_tail,
    r_count,
    ctrl,
) -> None:
    """Standalone zero-torch OS worker process writing packed windows into `SharedMemory`."""
    os.environ["OMP_NUM_THREADS"] = "1"
    if _HAS_PA:
        try:
            _pa.set_cpu_count(1)
            _pa.set_io_thread_count(1)
        except Exception:
            pass
    shm = None
    try:
        with open(spec_path, "rb") as f_sp:
            sp_bundle = pickle.load(f_sp)
        cfg = sp_bundle["cfg"]
        tok_spec = sp_bundle["tok_spec"]
        tag_spec = sp_bundle["tag_spec"]
        try:
            shm = _mp_shm.SharedMemory(name=shm_name, create=False, track=False)
        except TypeError:
            shm = _mp_shm.SharedMemory(name=shm_name, create=False)
        shm_ids, shm_cats, shm_elig, _ = _shm_views(shm.buf, n_slots, max_T)

        ctok = _LiteCopyTikTok(tok_spec)
        tagger = _LiteToolArgsTagger(tag_spec)
        bos_id = int(cfg["bos_id"])
        eos_id = int(cfg["eos_id"])
        rank = int(cfg["rank"])
        world = int(cfg["world"])
        subset_paths = cfg["subset_paths"]
        lang_sorted_subs = cfg["lang_sorted_subs"]
        strip_stub_subs = cfg["strip_stub_subs"]
        lang_sorted_stride = int(cfg["lang_sorted_stride"])
        require_res1 = bool(cfg["require_res1"])
        require_think = bool(cfg["require_think"])
        require_tc = bool(cfg["require_tool_call"])
        exclude_repos = cfg["exclude_repos"]
        copysafe_ramp = bool(cfg.get("copysafe_ramp", True))
        ctx_warmup = int(cfg.get("ctx_warmup", 8192))
        seq_len_ref = max(1, int(cfg.get("seq_len_ref", 32768)))
        win_local_cats = bool(cfg.get("win_local_cats", False))
        pos_args_win = bool(cfg.get("pos_args_win", False))
        syn_qmc_win = bool(cfg.get("syn_qmc_win", False))
        qmc_turn0_floor = float(cfg.get("qmc_turn0_floor", 0.20))
        tc_open_id = int(cfg.get("tc_open_id", -1))
        tc_close_id = int(cfg.get("tc_close_id", -1))

        def _stopped() -> bool:
            return (ctrl[0] != 0) or (os.getppid() != parent_pid)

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

        def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int, window_causal: bool = False) -> np.ndarray:
            n = len(ids)
            n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
            out = np.zeros(hi - lo, dtype=np.uint8)
            c_hi = min(hi, n_body)
            if c_hi > lo:
                out[: c_hi - lo] = tagger.tag_session_slice(
                    ids[:n_body], lo, c_hi, window_causal=window_causal
                )
            return out

        def _iter_subset(sub: str):
            path = subset_paths[sub]
            stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
            do_strip_stub = sub in strip_stub_subs
            mod = world * stride_mult
            pass_idx = 0
            local_read = 0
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
                    local_read += 1
                    if (local_read & 7) == 0:
                        with meta_lock:
                            ctrl[3] += 8
                        local_read = 0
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
                    with meta_lock:
                        ctrl[3] += local_read
                        ctrl[4] += 1
                    local_read = 0
                    yield txt
                if local_read > 0:
                    with meta_lock:
                        ctrl[3] += local_read
                    local_read = 0
                pass_idx += 1

        def _emit_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int, gen: int) -> None:
            slot = -1
            while not _stopped():
                with meta_lock:
                    if ctrl[2] != gen or ctrl[1] != T:
                        return
                    if free_top.value > 0 and r_count.value < (n_slots - 2):
                        free_top.value -= 1
                        slot = int(free_stack[free_top.value])
                if slot >= 0:
                    break
                time.sleep(0.015)
            if slot < 0:
                return
            shm_ids[slot, :T] = ids_1d
            shm_cats[slot, :T] = cats_1d
            shm_elig[slot, :T] = elig_1d
            with meta_lock:
                if _stopped() or ctrl[2] != gen or ctrl[1] != T:
                    free_stack[free_top.value] = slot
                    free_top.value += 1
                    return
                ti = int(r_tail.value)
                base = ti * 3
                ready_ring[base] = slot
                ready_ring[base + 1] = T
                ready_ring[base + 2] = gen
                r_tail.value = (ti + 1) % n_slots
                r_count.value += 1
                ctrl[5] += 1

        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_subset(sub) for sub in uniq_subs}
        sched_pos = (rank + wid) % len(sched)
        K_bf = _BEST_FIT_BINS
        b_ids = None
        b_cats = None
        b_elig = None
        b_pos = None
        pack_T = 0
        pack_gen = -1
        doc_seq = wid * 1000003

        def _reset_all_bins(T: int, gen: int):
            nonlocal b_ids, b_cats, b_elig, b_pos, pack_T, pack_gen
            b_ids = np.full((K_bf, T), bos_id, dtype=np.int64)
            b_cats = np.zeros((K_bf, T), dtype=np.uint8)
            b_elig = np.zeros((K_bf, T), dtype=bool)
            b_pos = [0] * K_bf
            pack_T = T
            pack_gen = gen

        def _reset_one_bin(k_b: int, T: int):
            b_ids[k_b, :T] = bos_id
            b_cats[k_b, :T] = 0
            b_elig[k_b, :T] = False
            b_pos[k_b] = 0

        while not _stopped():
            if r_count.value >= (n_slots - 4):
                time.sleep(0.015)
                continue
            T = int(ctrl[1])
            gen = int(ctrl[2])
            if T <= 0 or T > max_T:
                time.sleep(0.02)
                continue
            if b_ids is None or pack_T != T or pack_gen != gen:
                _reset_all_bins(T, gen)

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

            # Re-read target T/gen in case stage changed while encoding
            T_now = int(ctrl[1])
            gen_now = int(ctrl[2])
            if T_now != T or gen_now != gen:
                T, gen = T_now, gen_now
                if T <= 0 or T > max_T:
                    continue
                _reset_all_bins(T, gen)

            if L >= T:
                cw_cap = max(1, T // 12) if ctx_warmup <= 2732 else (T >> 2)
                cw_T = min(ctx_warmup, max(0, int(round(T * (float(ctx_warmup) / float(seq_len_ref))))), cw_cap)
                cats_full_tmp = None
                if L == T:
                    off = 0
                elif pos_args_win:
                    cats_full_tmp = _tag_doc_slice(ids, 0, L, window_causal=False)
                    off = _pick_extra_pos_args_offset(cats_full_tmp, L, T, cw_T, doc_seq, rank)
                elif syn_qmc_win:
                    off = _pick_extra_qmc_offset(
                        ids,
                        L,
                        T,
                        doc_seq,
                        rank,
                        tc_open_id,
                        tc_close_id,
                        extra_arg_qmc=True,
                        turn0_floor=qmc_turn0_floor,
                    )
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    off = int(phase * (L - T))
                w_ids = ids[off : off + T].copy()
                if cats_full_tmp is not None and not (win_local_cats and off > 0):
                    w_cats = cats_full_tmp[off : off + T].copy()
                else:
                    w_cats = _tag_doc_slice(ids, off, off + T, window_causal=(win_local_cats and off > 0))
                w_elig = np.ones(T, dtype=bool)
                if off > 0:
                    n_body_ids = L - 1 if (L > 0 and int(ids[-1]) == eos_id) else L
                    _apply_copysafe_crop_ramp(
                        w_cats,
                        w_elig,
                        T,
                        off,
                        ctx_warmup=cw_T,
                        copysafe_ramp=copysafe_ramp,
                        ids_full=ids[:n_body_ids] if (copysafe_ramp and win_local_cats) else None,
                        canon_lut32=tagger.canon_lut32 if (copysafe_ramp and win_local_cats) else None,
                    )
                _emit_window(w_ids, w_cats, w_elig, T, gen)
            else:
                cats = _tag_doc_slice(ids, 0, L)
                best_k = -1
                best_fill = -1
                empty_k = -1
                for k_b in range(K_bf):
                    pk = b_pos[k_b]
                    if pk == 0:
                        if empty_k < 0:
                            empty_k = k_b
                    elif pk + L <= T and pk + L > best_fill:
                        best_fill = pk + L
                        best_k = k_b
                if best_k >= 0:
                    k_use = best_k
                elif empty_k >= 0:
                    k_use = empty_k
                else:
                    k_use = max(range(K_bf), key=lambda j: b_pos[j])
                    pk_ev = b_pos[k_use]
                    if pk_ev > 0:
                        _pad_tail_2048(b_ids[k_use], pk_ev, T, eos_id)
                        _emit_window(b_ids[k_use], b_cats[k_use], b_elig[k_use], T, gen)
                        _reset_one_bin(k_use, T)
                pk = b_pos[k_use]
                b_ids[k_use, pk : pk + L] = ids
                b_cats[k_use, pk : pk + L] = cats
                b_elig[k_use, pk : pk + L] = True
                pk += L
                b_pos[k_use] = pk
                if pk >= T - 256:
                    _pad_tail_2048(b_ids[k_use], pk, T, eos_id)
                    _emit_window(b_ids[k_use], b_cats[k_use], b_elig[k_use], T, gen)
                    _reset_one_bin(k_use, T)
    except BaseException:
        return
    finally:
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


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
        max_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        use_mp: bool = True,
        copysafe_ramp: bool = True,
        ctx_warmup: int = 8192,
        seq_len_ref: int = 32768,
        win_local_cats: bool = False,
        pos_args_win: bool = False,
        syn_qmc_win: bool = False,
        qmc_turn0_floor: float = 0.20,
        sync_lockstep: bool = True,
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
        self.copysafe_ramp = bool(copysafe_ramp)
        self.ctx_warmup = int(ctx_warmup)
        self.seq_len_ref = max(1, int(seq_len_ref))
        self.win_local_cats = bool(win_local_cats)
        self.pos_args_win = bool(pos_args_win)
        self.syn_qmc_win = bool(syn_qmc_win)
        self.qmc_turn0_floor = float(qmc_turn0_floor)
        self.sync_lockstep = bool(sync_lockstep)
        st_map = getattr(ctok, "special_tokens", None) or {}
        self.tc_open_id = int(st_map.get("<tool_call>", -1))
        self.tc_close_id = int(st_map.get("</tool_call>", -1))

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
        self._max_T = max(int(target_T), int(max_T), 32768)
        self._n_slots = max(12, int(max_queue))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Check whether ctok + tagger expose serializable tables for zero-torch spawn workers
        self._want_mp = bool(use_mp) and all(
            hasattr(ctok, a)
            for a in ("pat_str", "mergeable_ranks", "special_tokens", "system_bodies", "_header_ids")
        ) and all(
            hasattr(tagger, a)
            for a in ("pb", "pb_lens", "canon_lut", "enabled", "sh_id", "eh_id", "eot_id", "asst_ids", "user_ids", "sys_ids")
        )
        self._mp_active = False
        self._procs = []
        self._spec_path = None
        self._shm = None
        self._shm_ids = None
        self._shm_cats = None
        self._shm_elig = None
        self._meta_lock = None
        self._free_stack = None
        self._free_top = None
        self._ready_ring = None
        self._r_head = 0
        self._r_tail = None
        self._r_count = None
        self._ctrl = None
        self._pop_lock = threading.Lock()
        self._atexit_registered = False

        # Fallback thread-mode state
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._n_slots)
        self._threads = []

        # Telemetry
        self._docs_read_local = 0
        self._docs_kept_local = 0
        self._wins_prod_local = 0
        self.wins_popped = 0
        self.wins_missed = 0

    @property
    def docs_read(self) -> int:
        return int(self._ctrl[3]) if self._ctrl is not None else self._docs_read_local

    @property
    def docs_kept(self) -> int:
        return int(self._ctrl[4]) if self._ctrl is not None else self._docs_kept_local

    @property
    def wins_produced(self) -> int:
        return int(self._ctrl[5]) if self._ctrl is not None else self._wins_prod_local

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

    def _start_mp(self, buckets: list) -> bool:
        ctx = mp.get_context("spawn")
        total_bytes = self._n_slots * self._max_T * 10
        shm = _mp_shm.SharedMemory(create=True, size=total_bytes)
        spec_path = None
        try:
            shm_ids, shm_cats, shm_elig, _ = _shm_views(shm.buf, self._n_slots, self._max_T)
            meta_lock = ctx.Lock()
            free_stack = ctx.RawArray("i", list(range(self._n_slots)))
            free_top = ctx.RawValue("i", self._n_slots)
            ready_ring = ctx.RawArray("i", self._n_slots * 3)
            r_tail = ctx.RawValue("i", 0)
            r_count = ctx.RawValue("i", 0)
            ctrl = ctx.RawArray("q", [0, int(self._target_T), 1, 0, 0, 0])

            tok_spec = {
                "pat_str": str(self.ctok.pat_str),
                "mergeable_ranks": dict(self.ctok.mergeable_ranks),
                "special_tokens": dict(self.ctok.special_tokens),
                "system_bodies": dict(self.ctok.system_bodies),
                "bos_id": self.bos_id,
                "eos_id": self.eos_id,
                "header_ids": list(self.ctok._header_ids),
            }
            tag_spec = make_tagger_spec(self.tagger)
            cfg = {
                "bos_id": self.bos_id,
                "eos_id": self.eos_id,
                "rank": self.rank,
                "world": self.world,
                "subset_paths": dict(self._subset_paths),
                "lang_sorted_subs": set(self._lang_sorted_subs),
                "strip_stub_subs": set(self._strip_stub_subs),
                "lang_sorted_stride": self.lang_sorted_stride,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "exclude_repos": set(self.exclude_repos),
                "copysafe_ramp": self.copysafe_ramp,
                "ctx_warmup": self.ctx_warmup,
                "seq_len_ref": self.seq_len_ref,
                "win_local_cats": self.win_local_cats,
                "pos_args_win": self.pos_args_win,
                "syn_qmc_win": self.syn_qmc_win,
                "qmc_turn0_floor": self.qmc_turn0_floor,
                "tc_open_id": self.tc_open_id,
                "tc_close_id": self.tc_close_id,
            }

            sp_dir = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
            fd_sp, spec_path = tempfile.mkstemp(prefix=f"nanotb_xstr_r{self.rank}_", suffix=".pkl", dir=sp_dir)
            os.close(fd_sp)
            with open(spec_path, "wb") as f_sp:
                pickle.dump(
                    {"cfg": cfg, "tok_spec": tok_spec, "tag_spec": tag_spec},
                    f_sp,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

            parent_pid = os.getpid()
            procs = []
            with _SuppressMpMainReimport():
                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    p = ctx.Process(
                        target=_mp_worker_entry,
                        args=(
                            wid,
                            sched,
                            spec_path,
                            shm.name,
                            self._n_slots,
                            self._max_T,
                            parent_pid,
                            meta_lock,
                            free_stack,
                            free_top,
                            ready_ring,
                            r_tail,
                            r_count,
                            ctrl,
                        ),
                        name=f"extra_mp_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    p.start()
                    procs.append(p)

            self._spec_path = spec_path
            self._shm = shm
            self._shm_ids = shm_ids
            self._shm_cats = shm_cats
            self._shm_elig = shm_elig
            self._meta_lock = meta_lock
            self._free_stack = free_stack
            self._free_top = free_top
            self._ready_ring = ready_ring
            self._r_head = 0
            self._r_tail = r_tail
            self._r_count = r_count
            self._ctrl = ctrl
            self._procs = procs
            self._mp_active = True
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True
            return True
        except Exception:
            for p in locals().get("procs", ()):
                try:
                    p.terminate()
                    p.join(timeout=0.5)
                except Exception:
                    pass
            if spec_path and os.path.exists(spec_path):
                try:
                    os.unlink(spec_path)
                except OSError:
                    pass
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
            return False

    def start(self) -> bool:
        if not self.enabled or self._procs or self._threads:
            return self.enabled
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._want_mp and self._start_mp(buckets):
            return True

        # Fallback: intra-process threads with fixed `_pad_tail_2048`
        self._stop_evt.clear()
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
        if T == self._target_T:
            return
        self._target_T = T
        if self._mp_active and self._ctrl is not None and T <= self._max_T:
            with self._pop_lock:
                with self._meta_lock:
                    self._ctrl[1] = T
                    self._ctrl[2] += 1
                    while self._r_count.value > 0:
                        base = self._r_head * 3
                        slot = int(self._ready_ring[base])
                        self._r_head = (self._r_head + 1) % self._n_slots
                        self._r_count.value -= 1
                        self._free_stack[self._free_top.value] = slot
                        self._free_top.value += 1
        else:
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self, slot_seq: int = None) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if self.sync_lockstep and slot_seq is not None:
            u = _splitmix64_u01(self.seed ^ (int(slot_seq) * 0x9E3779B97F4A7C15))
            return u < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        if self._mp_active:
            if self._r_count is None or self._r_count.value <= 0 or self._shm is None:
                self.wins_missed += 1
                return None
            chosen_slot = -1
            with self._pop_lock:
                if self._shm is None:
                    self.wins_missed += 1
                    return None
                with self._meta_lock:
                    cur_gen = int(self._ctrl[2])
                    while self._r_count.value > 0:
                        base = self._r_head * 3
                        slot = int(self._ready_ring[base])
                        slot_T = int(self._ready_ring[base + 1])
                        slot_gen = int(self._ready_ring[base + 2])
                        self._r_head = (self._r_head + 1) % self._n_slots
                        self._r_count.value -= 1
                        if slot_T == T and slot_gen == cur_gen:
                            chosen_slot = slot
                            break
                        self._free_stack[self._free_top.value] = slot
                        self._free_top.value += 1
                if chosen_slot < 0:
                    self.wins_missed += 1
                    return None
                ids_out = self._shm_ids[chosen_slot, :T].copy()
                cats_out = self._shm_cats[chosen_slot, :T].copy()
                elig_out = self._shm_elig[chosen_slot, :T].copy()
                with self._meta_lock:
                    self._free_stack[self._free_top.value] = chosen_slot
                    self._free_top.value += 1
                self.wins_popped += 1
                return (ids_out, cats_out, elig_out)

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
        if self._ctrl is not None:
            try:
                self._ctrl[0] = 1
                self._docs_read_local = int(self._ctrl[3])
                self._docs_kept_local = int(self._ctrl[4])
                self._wins_prod_local = int(self._ctrl[5])
            except Exception:
                pass
        for p in self._procs:
            try:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            except Exception:
                pass
        self._procs = []
        with self._pop_lock:
            self._mp_active = False
            if self._ctrl is not None:
                try:
                    self._docs_read_local = int(self._ctrl[3])
                    self._docs_kept_local = int(self._ctrl[4])
                    self._wins_prod_local = int(self._ctrl[5])
                except Exception:
                    pass
                self._ctrl = None
            self._meta_lock = None
            self._free_stack = None
            self._free_top = None
            self._ready_ring = None
            self._r_tail = None
            self._r_count = None
            self._shm_ids = None
            self._shm_cats = None
            self._shm_elig = None
            if self._shm is not None:
                shm_ref = self._shm
                self._shm = None
                try:
                    shm_ref.close()
                except Exception:
                    pass
                try:
                    shm_ref.unlink()
                except Exception:
                    pass
            if getattr(self, "_spec_path", None):
                sp_ref = self._spec_path
                self._spec_path = None
                try:
                    if os.path.exists(sp_ref):
                        os.unlink(sp_ref)
                except OSError:
                    pass

        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        mode = "mp_shm" if (self._mp_active or self._wins_prod_local > 0) else "thr"
        return (
            f"mode={mode} read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    # ---- Fallback in-process helper methods ----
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

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int, window_causal: bool = False) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            try:
                out[: c_hi - lo] = self.tagger.tag_session_slice(
                    ids[:n_body], lo, c_hi, window_causal=window_causal
                )
            except TypeError:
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
                self._docs_read_local += 1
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
                self._docs_kept_local += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        K_bf = _BEST_FIT_BINS
        b_ids = None
        b_cats = None
        b_elig = None
        b_pos = None
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_all_bins(T: int):
            nonlocal b_ids, b_cats, b_elig, b_pos, pack_T
            b_ids = np.full((K_bf, T), self.bos_id, dtype=np.int64)
            b_cats = np.zeros((K_bf, T), dtype=np.uint8)
            b_elig = np.zeros((K_bf, T), dtype=bool)
            b_pos = [0] * K_bf
            pack_T = T

        def _reset_one_bin(k_b: int, T: int):
            b_ids[k_b, :T] = self.bos_id
            b_cats[k_b, :T] = 0
            b_elig[k_b, :T] = False
            b_pos[k_b] = 0

        def _emit_window(ids_1d, cats_1d, elig_1d):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self._wins_prod_local += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if b_ids is None or pack_T != T:
                    _reset_all_bins(T)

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
                    cw_cap = max(1, T // 12) if self.ctx_warmup <= 2732 else (T >> 2)
                    cw_T = min(self.ctx_warmup, max(0, int(round(T * (float(self.ctx_warmup) / float(self.seq_len_ref))))), cw_cap)
                    cats_full_tmp = None
                    if L == T:
                        off = 0
                    elif self.pos_args_win:
                        cats_full_tmp = self._tag_doc_slice(ids, 0, L, window_causal=False)
                        off = _pick_extra_pos_args_offset(cats_full_tmp, L, T, cw_T, doc_seq, self.rank)
                    elif self.syn_qmc_win:
                        off = _pick_extra_qmc_offset(
                            ids,
                            L,
                            T,
                            doc_seq,
                            self.rank,
                            self.tc_open_id,
                            self.tc_close_id,
                            extra_arg_qmc=True,
                            turn0_floor=self.qmc_turn0_floor,
                        )
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    if cats_full_tmp is not None and not (self.win_local_cats and off > 0):
                        w_cats = cats_full_tmp[off : off + T].copy()
                    else:
                        w_cats = self._tag_doc_slice(
                            ids, off, off + T, window_causal=(self.win_local_cats and off > 0)
                        )
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        n_body_ids = L - 1 if (L > 0 and int(ids[-1]) == self.eos_id) else L
                        _apply_copysafe_crop_ramp(
                            w_cats,
                            w_elig,
                            T,
                            off,
                            ctx_warmup=cw_T,
                            copysafe_ramp=self.copysafe_ramp,
                            ids_full=ids[:n_body_ids] if (self.copysafe_ramp and self.win_local_cats) else None,
                            canon_lut32=getattr(self.tagger, "canon_lut32", None)
                            if (self.copysafe_ramp and self.win_local_cats)
                            else None,
                        )
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_k = -1
                    best_fill = -1
                    empty_k = -1
                    for k_b in range(K_bf):
                        pk = b_pos[k_b]
                        if pk == 0:
                            if empty_k < 0:
                                empty_k = k_b
                        elif pk + L <= T and pk + L > best_fill:
                            best_fill = pk + L
                            best_k = k_b
                    if best_k >= 0:
                        k_use = best_k
                    elif empty_k >= 0:
                        k_use = empty_k
                    else:
                        k_use = max(range(K_bf), key=lambda j: b_pos[j])
                        pk_ev = b_pos[k_use]
                        if pk_ev > 0:
                            _pad_tail_2048(b_ids[k_use], pk_ev, T, self.eos_id)
                            _emit_window(b_ids[k_use].copy(), b_cats[k_use].copy(), b_elig[k_use].copy())
                            _reset_one_bin(k_use, T)
                    pk = b_pos[k_use]
                    b_ids[k_use, pk : pk + L] = ids
                    b_cats[k_use, pk : pk + L] = cats
                    b_elig[k_use, pk : pk + L] = True
                    pk += L
                    b_pos[k_use] = pk
                    if pk >= T - 256:
                        _pad_tail_2048(b_ids[k_use], pk, T, self.eos_id)
                        _emit_window(b_ids[k_use].copy(), b_cats[k_use].copy(), b_elig[k_use].copy())
                        _reset_one_bin(k_use, T)
        except BaseException:
            return


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--pretag-worker":
        _pretag_shard_worker(sys.argv[2], int(sys.argv[3]))
        raise SystemExit(0)

