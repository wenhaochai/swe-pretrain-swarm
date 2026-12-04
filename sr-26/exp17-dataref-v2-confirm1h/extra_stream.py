"""Zero-stall async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import gzip
import io
import json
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

if "--worker_cfg" not in sys.argv:
    try:
        import pyarrow as _pa
        _HAS_PA = True
    except Exception:
        _pa = None
        _HAS_PA = False
else:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_BEST_FIT_BINS = 8
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, pad_bn64: bool = False) -> None:
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != int(eos_id):
            ids[pos] = eos_id
            pos += 1
        if pad_bn64:
            k0 = ((pos >> 6) + 1) * 64 - 1
            if k0 < T:
                ids[k0:T:64] = eos_id
        elif pos + _PAD_STRIDE <= T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def elide_dead_obs_1d(
    ids_1d: np.ndarray,
    cats_1d: np.ndarray,
    bos_id: int,
    eos_id: int,
    eot_id: int,
    sh_id: int,
    sliding_window: int,
) -> np.ndarray:
    """Asymmetric causal band-safe dead-observation elision.
    Preserves `keep_left = max(16, W // 4)` tokens after the start of any dead `cat==0` run and
    `keep_right = W + 8` verbatim tokens immediately before the next live token (`cat!=0`, `<|eot_id|>`,
    `<|start_header_id|>`, or 3-gram `cat==8` copy source), guaranteeing a 100% un-spliced backward
    `W`-token local receptive field (`lag = 0..W`) + `sconv` neighborhood for every live token.
    """
    L = int(len(ids_1d))
    W = max(16, int(sliding_window))
    keep_left = max(16, W // 4)
    keep_right = W + 8
    min_dead_run = keep_left + keep_right + max(32, W // 2)
    if L < min_dead_run or len(cats_1d) < L:
        return ids_1d
    dead = (cats_1d[:L] == 0) & (ids_1d != int(bos_id)) & (ids_1d != int(eos_id))
    if eot_id is not None and int(eot_id) >= 0:
        dead &= ids_1d != int(eot_id)
    if sh_id is not None and int(sh_id) >= 0:
        dead &= ids_1d != int(sh_id)
    padded = np.empty(L + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = dead
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    if len(starts) == 0:
        return ids_1d
    ends = np.flatnonzero(diff == -1)
    qual = np.flatnonzero((ends - starts) >= min_dead_run)
    if len(qual) == 0:
        return ids_1d
    keep = np.ones(L, dtype=bool)
    for idx_q in qual:
        a = int(starts[idx_q])
        b = int(ends[idx_q])
        keep[a + keep_left : b - keep_right] = False
    return ids_1d[keep]


def _mark_copy_src_3gram(
    canon_ids: np.ndarray,
    arg_pos: np.ndarray,
    full_cat: np.ndarray,
    n_ids: int,
    out_len: int,
    span_ref: np.ndarray = None,
) -> None:
    """Marks `cat=8` (`copy_src`) strictly on exact 48-bit 3-gram canonical `<tool_args>` antecedents (`occ <= 32`),
    eliminating false-positive 2-gram `cat=8` speckles inside dead `<tool_response>` dumps.
    """
    if len(arg_pos) == 0 or n_ids < 3:
        return
    arg_mask = np.zeros(n_ids, dtype=bool)
    arg_mask[arg_pos[(arg_pos >= 0) & (arg_pos < n_ids)]] = True
    i_arg3 = np.flatnonzero(arg_mask[:-2] & arg_mask[1:-1] & arg_mask[2:])
    if len(i_arg3) == 0:
        return
    c64 = canon_ids[:n_ids].astype(np.int64, copy=False)
    tg_canon = (c64[:-2] << 32) | ((c64[1:-1] & 0xFFFF) << 16) | (c64[2:] & 0xFFFF)
    arg_keys3 = tg_canon[i_arg3]
    uniq3, inv3 = np.unique(arg_keys3, return_inverse=True)
    U3 = len(uniq3)
    last_i3 = np.full(U3, -1, dtype=np.int64)
    np.maximum.at(last_i3, inv3, i_arg3)
    idx3 = np.searchsorted(uniq3, tg_canon)
    hit3 = (idx3 < U3) & (uniq3[np.minimum(idx3, U3 - 1)] == tg_canon)
    q3 = np.flatnonzero(hit3)
    if len(q3) == 0:
        return
    u3 = idx3[q3]
    occ3 = np.bincount(u3, minlength=U3)
    m_v3 = (q3 < last_i3[u3]) & (occ3[u3] <= 32)
    if not np.any(m_v3):
        return
    qv = q3[m_v3]
    cat_slice = full_cat[:n_ids]
    orig_elig = (cat_slice == 0) | (cat_slice == 3)
    if span_ref is None:
        src_mask = np.zeros(n_ids, dtype=bool)
        src_mask[qv] = True
        src_mask[qv + 1] = True
        src_mask[qv + 2] = True
        cat_slice[src_mask & orig_elig] = 8
        return
    uv = u3[m_v3]
    arg_uq3 = np.sort((inv3.astype(np.int64) << 32) | (i_arg3.astype(np.int64) & 0xFFFFFFFF))
    key_src3 = (uv.astype(np.int64) << 32) | ((qv.astype(np.int64) + 1) & 0xFFFFFFFF)
    idx_cons3 = np.minimum(len(arg_uq3) - 1, np.searchsorted(arg_uq3, key_src3, side="left"))
    min_ap3 = ((arg_uq3[idx_cons3] & 0xFFFFFFFF).astype(np.int64)) + 2
    earliest_ap = np.full(n_ids, n_ids + 1, dtype=np.int64)
    np.minimum.at(earliest_ap, qv, min_ap3)
    np.minimum.at(earliest_ap, qv + 1, min_ap3)
    np.minimum.at(earliest_ap, qv + 2, min_ap3)
    is_src = (earliest_ap <= n_ids) & orig_elig
    if np.any(is_src):
        s_pos = np.flatnonzero(is_src)
        orig_3 = (cat_slice[s_pos] == 3).astype(np.int32)
        cat_slice[s_pos] = 8
        vs = s_pos < out_len
        if np.any(vs):
            sp_v = s_pos[vs]
            lead = np.minimum(0x1FFFFFFF, earliest_ap[sp_v] - sp_v).astype(np.int32)
            span_ref[sp_v] = (lead << 1) | orig_3[vs]


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow or chunked C zlib."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    try:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        rem = b""
        with open(path, "rb", buffering=2 * 1024 * 1024) as f:
            while True:
                chunk = f.read(2 * 1024 * 1024)
                if not chunk:
                    tail = rem + dec.flush()
                    if tail:
                        for ln in tail.splitlines(keepends=True):
                            yield ln
                    return
                data = rem + dec.decompress(chunk)
                if dec.unused_data:
                    # Multi-member gzip stream support
                    rem_u = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    while rem_u:
                        data += dec.decompress(rem_u)
                        rem_u = dec.unused_data
                        if rem_u:
                            dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                nl = data.rfind(b"\n")
                if nl < 0:
                    rem = data
                else:
                    block = data[: nl + 1]
                    rem = data[nl + 1 :]
                    for ln in block.splitlines(keepends=True):
                        yield ln
    except Exception:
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
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets.

    Adapts purely to runtime fractions/statistics of `<train_dir>`:
    - Infers whether `<train_dir>` trajectories carry `resolved == 1`, `<think>` blocks, `<tool_call>` blocks,
      which tool names appear, and the baseline rate of empty-argument (`"arguments": {}`) tool calls.
    - Scans every `<train_dir>/extra/<sub_name>/sessions.jsonl.gz` (or `traces.jsonl.gz`), keeping subsets
      with matching resolution availability, reasoning tag usage (`>= 0.5 * primary_think_rate`), and tool-name
      schema overlap (`>= 0.80` when primary has tool calls).
    - Computes integer schedule weights in `[1, 4]` from each kept subset's relative compressed byte share
      multiplied by its runtime `resolved` yield (and `0.6x` discount when terminal empty-arg stub stripping applies).
    - Detects language-sorted files (`adjacent same-language rate >= 0.60`) for strided multi-language coverage.
    """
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


def _promote_window_false_copies_np(
    seg_ids: np.ndarray, seg_cats: np.ndarray, canon_lut: np.ndarray, sf: int = 0
) -> None:
    """In-place O(L) exact window-local orphan-copy promotion (`cat==7 -> cat==6`) with zero `span_ref` setup
    and zero `cat==8` dropping. Exact match to `prev_q < win_start` via `min_q >= i_arg`."""
    if canon_lut is None or len(seg_cats) < 2 or sf >= len(seg_cats):
        return
    cpy_rel = np.flatnonzero(seg_cats[sf:] == 7)
    if len(cpy_rel) == 0:
        return
    ap = cpy_rel + int(sf)
    if ap[0] == 0:
        seg_cats[0] = 6
        ap = ap[1:]
        if len(ap) == 0:
            return
    c_ids = canon_lut[np.asarray(seg_ids, dtype=np.int64)]
    i_arg = ap - 1
    arg_keys = (c_ids[i_arg] << 16) | c_ids[i_arg + 1]
    uniq_keys, inv = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    pres2 = np.zeros(len(canon_lut), dtype=np.bool_)
    pres2[uniq_keys & 0xFFFF] = True
    cand_q = np.flatnonzero(pres2[c_ids[1:]])
    if len(cand_q) == 0:
        seg_cats[ap] = 6
        return
    cand_bg = (c_ids[cand_q] << 16) | c_ids[cand_q + 1]
    idx_c = np.searchsorted(uniq_keys, cand_bg)
    hit = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == cand_bg)
    if not np.any(hit):
        seg_cats[ap] = 6
        return
    min_q = np.full(U, len(seg_ids), dtype=np.int64)
    np.minimum.at(min_q, idx_c[hit], cand_q[hit])
    orphan = min_q[inv] >= i_arg
    if np.any(orphan):
        seg_cats[ap[orphan]] = 6


def _pick_eval_aligned_pos_offset(c_full: np.ndarray, L: int, T: int, ph: float, pos_arg_win: bool = True) -> int:
    """Selects 1 eval-aligned (`stride = T // 2`) `<tool_args>`-positive window offset via Weyl phase."""
    if L <= T:
        return 0
    max_lo = L - T
    if not pos_arg_win or c_full is None or len(c_full) == 0:
        return int(ph * max_lo)
    sf = min(2730, max(1, T // 12))
    S = max(1, T // 2)
    cands = list(range(0, max_lo + 1, S))
    if cands[-1] != max_lo:
        cands.append(max_lo)
    n_body = len(c_full)
    ps = np.zeros(L + 1, dtype=np.int32)
    is_arg = ((c_full == 6) | (c_full == 7)).astype(np.int32)
    np.cumsum(is_arg, out=ps[1 : 1 + n_body])
    if n_body < L:
        ps[1 + n_body :] = ps[n_body]
    pos_cands = []
    for lo_c in cands:
        s0 = min(L, lo_c + sf if lo_c > 0 else 0)
        s1 = min(L, lo_c + T)
        if int(ps[s1]) - int(ps[s0]) > 0:
            pos_cands.append(lo_c)
    if not pos_cands:
        # Fine-grid fallback if coarse T//2 grid missed a narrow <tool_args> span
        stride_f = max(16, min(256, max(16, max_lo // 24), max(16, T // 32)))
        for lo_c in range(0, max_lo + 1, stride_f):
            s0 = min(L, lo_c + sf if lo_c > 0 else 0)
            s1 = min(L, lo_c + T)
            if int(ps[s1]) - int(ps[s0]) > 0:
                pos_cands.append(lo_c)
        if max_lo not in pos_cands:
            s0 = min(L, max_lo + sf if max_lo > 0 else 0)
            if int(ps[L]) - int(ps[s0]) > 0:
                pos_cands.append(max_lo)
    pool = pos_cands if pos_cands else cands
    idx = min(len(pool) - 1, int(float(ph) * len(pool)))
    return int(pool[idx])


def _pick_arg_qmc_offsets(c_full: np.ndarray, L: int, T: int, ph: float, pos_arg_win: bool = False) -> list:
    """Selects 1 (`L < 2T`) or 2 (`L >= 2T`) `<tool_args>`-density stratified window offsets via Weyl QMC."""
    if L <= T:
        return [0]
    sf = min(2730, max(1, T // 12))
    n_body = len(c_full)
    ps = np.zeros(L + 1, dtype=np.int32)
    if n_body > 0:
        is_arg = ((c_full == 6) | (c_full == 7)).astype(np.int32)
        np.cumsum(is_arg, out=ps[1 : 1 + n_body])
        if n_body < L:
            ps[1 + n_body :] = ps[n_body]

    if pos_arg_win:
        def _draw_pos(lo_min: int, lo_max: int, u: float):
            if lo_max <= lo_min:
                s0 = lo_min + sf if lo_min > 0 else 0
                s1 = min(L, lo_min + T)
                c0 = float(max(0, int(ps[s1]) - int(ps[min(L, s0)])))
                return int(lo_min), c0
            stride = max(16, min(256, max(16, (lo_max - lo_min) // 24), max(16, T // 32)))
            cand = np.arange(lo_min, lo_max + 1, stride, dtype=np.int64)
            if int(cand[-1]) != lo_max:
                cand = np.append(cand, lo_max)
            s_lo = np.minimum(L, np.where(cand > 0, cand + sf, 0))
            s_hi = np.minimum(L, cand + T)
            cnt = np.maximum(0, ps[s_hi] - ps[s_lo]).astype(np.float64)
            mx = float(cnt.max()) if len(cnt) > 0 else 0.0
            if mx > 0.0:
                w = np.where(cnt > 0.0, np.power(cnt, 0.75), 0.0)
            else:
                w = np.ones_like(cnt)
            cdf = np.cumsum(w)
            idx = min(len(cand) - 1, int(np.searchsorted(cdf, float(u) * float(cdf[-1]), side="left")))
            return int(cand[idx]), mx

        if L >= 2 * T:
            o1, mx1 = _draw_pos(0, L - 2 * T, ph)
            o2, mx2 = _draw_pos(o1 + T, L - T, (ph + _GOLDEN) % 1.0)
            if mx1 > 0.0 and mx2 > 0.0:
                return [o1, min(o2, L - T)]
            o_single, _ = _draw_pos(0, L - T, ph)
            return [o_single]
        o_single, _ = _draw_pos(0, L - T, ph)
        return [o_single]

    def _draw(lo_min: int, lo_max: int, u: float) -> int:
        if lo_max <= lo_min:
            return int(lo_min)
        stride = max(16, min(256, max(16, (lo_max - lo_min) // 24), max(16, T // 32)))
        cand = np.arange(lo_min, lo_max + 1, stride, dtype=np.int64)
        if int(cand[-1]) != lo_max:
            cand = np.append(cand, lo_max)
        s_lo = np.where(cand > 0, cand + sf, 0)
        s_hi = np.minimum(L, cand + T)
        cnt = np.maximum(0, ps[s_hi] - ps[s_lo]).astype(np.float64)
        cdf = np.cumsum(cnt + 8.0)
        idx = min(len(cand) - 1, int(np.searchsorted(cdf, float(u) * float(cdf[-1]), side="left")))
        return int(cand[idx])

    if L >= 2 * T:
        o1 = _draw(0, L - 2 * T, ph)
        o2 = _draw(o1 + T, L - T, (ph + _GOLDEN) % 1.0)
        return [o1, min(o2, L - T)]
    return [_draw(0, L - T, ph)]


def _slice_from_full_tag(
    c_full: np.ndarray, ref_full: np.ndarray, off: int, T: int, win_local_cats: bool
) -> np.ndarray:
    n_body = len(c_full)
    out = np.zeros(T, dtype=np.uint8)
    c_hi = min(off + T, n_body)
    L_sl = c_hi - off
    if L_sl <= 0:
        return out
    c_sub = c_full[off : off + L_sl].copy()
    if win_local_cats and ref_full is not None and (off > 0 or (off + T) < n_body):
        ref_sub = ref_full[off : off + L_sl]
        k_arr = np.arange(L_sl, dtype=np.int32)
        m7 = (c_sub == 7) & (ref_sub > k_arr)
        if np.any(m7):
            c_sub[m7] = 6
        m8 = (c_sub == 8) & (ref_sub >= 0)
        if np.any(m8):
            drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= L_sl)
            if np.any(drop8):
                c_sub[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
    out[:L_sl] = c_sub
    return out


def _apply_extra_cropped_elig(
    w_cats: np.ndarray,
    T: int,
    off: int,
    copysafe_ramp: bool = False,
    copysafe_grounded7: int = 0,
    win_local_cats: bool = False,
) -> np.ndarray:
    w_elig = np.ones(T, dtype=bool)
    if off > 0:
        sf = min(2730, max(1, T // 12))
        if not copysafe_ramp:
            w_elig[:sf] = False
        else:
            min_warm = min(max(8, T >> 4), sf)
            w_elig[:min_warm] = False
            r_len = sf - min_warm
            if r_len > 0:
                pref_base = w_cats[min_warm:sf] & 0x0F
                q = np.linspace(4, 15, r_len, dtype=np.uint8)
                if copysafe_grounded7 > 0 and win_local_cats:
                    w_elig[min_warm:sf] = True
                    if copysafe_grounded7 == 2:
                        w_cats[min_warm:sf] = np.where(pref_base == 7, 7, (q << 4) | pref_base).astype(np.uint8)
                    else:
                        w_cats[min_warm:sf] = (q << 4) | pref_base
                else:
                    m_non7 = pref_base != 7
                    w_elig[min_warm:sf] = m_non7
                    w_cats[min_warm:sf] = np.where(m_non7, (q << 4) | pref_base, 0).astype(np.uint8)
    return w_elig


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
        crop_bos_align: bool = False,
        win_local_cats: bool = False,
        max_T: int = 32768,
        off_gil_proc: bool = False,
        extra_arg_qmc: bool = False,
        copysafe_ramp: bool = False,
        copysafe_grounded7: int = 0,
        pad_bn64: bool = False,
        clean_speckle_c8: bool = False,
        causal_dead_elide: bool = False,
        sliding_window: int = 1024,
        pos_arg_win: bool = False,
        win_copy_fix: bool = False,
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
        self.crop_bos_align = bool(crop_bos_align)
        self.win_local_cats = bool(win_local_cats)
        self._max_T = max(int(target_T), int(max_T))
        self.off_gil_proc = bool(off_gil_proc)
        self.extra_arg_qmc = bool(extra_arg_qmc)
        self.copysafe_ramp = bool(copysafe_ramp)
        self.copysafe_grounded7 = int(copysafe_grounded7)
        self.pad_bn64 = bool(pad_bn64)
        self.clean_speckle_c8 = bool(clean_speckle_c8)
        self.causal_dead_elide = bool(causal_dead_elide)
        self.sliding_window = max(16, int(sliding_window))
        self.pos_arg_win = bool(pos_arg_win)
        self.win_copy_fix = bool(win_copy_fix)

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
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._ring_dir = None
        self._mm_ctrl = None
        self._mm_state = None
        self._mm_ids = None
        self._mm_cats = None
        self._mm_elig = None
        self._cap_per_w = 0
        self._r_pos = []
        self._rr_wid = 0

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

    def _start_off_gil_procs(self, buckets: list) -> bool:
        act_buckets = [b for b in buckets if b]
        if not act_buckets:
            return False
        nw = len(act_buckets)
        cap_w = max(8, (max(16, int(self._win_q.maxlen)) + nw - 1) // nw)
        T_max = int(self._max_T)
        base_tmp = "/tmp"
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            try:
                if shutil.disk_usage("/dev/shm").free > (4 << 30):
                    base_tmp = "/dev/shm"
            except OSError:
                pass
        ring_dir = f"{base_tmp}/nanotb_exring_{os.getuid()}_p{os.getpid()}_r{self.rank}_{id(self)}"
        os.makedirs(ring_dir, mode=0o755, exist_ok=True)
        self._ring_dir = ring_dir
        self._cap_per_w = cap_w
        self._r_pos = [0] * nw
        self._rr_wid = 0

        ctok_path = os.path.join(ring_dir, "ctok.json")
        self.ctok.save(ctok_path)
        tag_path = os.path.join(ring_dir, "tagger.npz")
        np.savez(
            tag_path,
            canon_lut=np.asarray(self.tagger.canon_lut, dtype=np.int64),
            sh_id=np.int64(-1 if self.tagger.sh_id is None else self.tagger.sh_id),
            eh_id=np.int64(-1 if self.tagger.eh_id is None else self.tagger.eh_id),
            eot_id=np.int64(-1 if self.tagger.eot_id is None else self.tagger.eot_id),
            asst_ids=np.asarray(self.tagger.asst_ids, dtype=np.int64),
            user_ids=np.asarray(self.tagger.user_ids, dtype=np.int64),
            sys_ids=np.asarray(self.tagger.sys_ids, dtype=np.int64),
            enabled=np.int64(1 if self.tagger.enabled else 0),
        )

        ctrl_p = os.path.join(ring_dir, "ctrl.i64")
        state_p = os.path.join(ring_dir, "state.i32")
        ids_p = os.path.join(ring_dir, "ids.i32")
        cats_p = os.path.join(ring_dir, "cats.u8")
        elig_p = os.path.join(ring_dir, "elig.u8")

        self._mm_ctrl = np.memmap(ctrl_p, dtype=np.int64, mode="w+", shape=(2 + 3 * nw,))
        self._mm_ctrl[:] = 0
        self._mm_ctrl[0] = int(self._target_T)
        self._mm_ctrl.flush()

        self._mm_state = np.memmap(state_p, dtype=np.int32, mode="w+", shape=(nw, cap_w, 2))
        self._mm_state[:] = 0
        self._mm_state.flush()

        self._mm_ids = np.memmap(ids_p, dtype=np.int32, mode="w+", shape=(nw, cap_w, T_max))
        self._mm_cats = np.memmap(cats_p, dtype=np.uint8, mode="w+", shape=(nw, cap_w, T_max))
        self._mm_elig = np.memmap(elig_p, dtype=np.uint8, mode="w+", shape=(nw, cap_w, T_max))

        cfg = {
            "ring_dir": ring_dir,
            "ctok_path": ctok_path,
            "tag_path": tag_path,
            "nw": nw,
            "cap_w": cap_w,
            "T_max": T_max,
            "rank": self.rank,
            "world": self.world,
            "seed": self.seed,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "exclude_repos": sorted(self.exclude_repos),
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "crop_bos_align": self.crop_bos_align,
            "win_local_cats": self.win_local_cats,
            "extra_arg_qmc": self.extra_arg_qmc,
            "copysafe_ramp": self.copysafe_ramp,
            "copysafe_grounded7": self.copysafe_grounded7,
            "pad_bn64": self.pad_bn64,
            "clean_speckle_c8": self.clean_speckle_c8,
            "causal_dead_elide": self.causal_dead_elide,
            "sliding_window": self.sliding_window,
            "pos_arg_win": self.pos_arg_win,
            "win_copy_fix": self.win_copy_fix,
            "buckets": act_buckets,
            "parent_pid": os.getpid(),
        }
        cfg_path = os.path.join(ring_dir, "worker_cfg.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        w_env = dict(os.environ)
        w_env.update({
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": "",
        })
        script_p = os.path.abspath(__file__)
        for wid in range(nw):
            p = subprocess.Popen(
                [sys.executable, "-I", "-B", script_p, "--worker_cfg", cfg_path, "--wid", str(wid)],
                env=w_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._procs.append(p)
        atexit.register(self.stop)
        if os.environ.get("SR26_WAIT_OFF_GIL_READY") == "1":
            t_w0 = time.perf_counter()
            while time.perf_counter() - t_w0 < 6.0:
                if int(self._mm_ctrl[4::3].sum()) >= 1:
                    break
                time.sleep(0.03)
        return True

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        if self.off_gil_proc:
            return self._start_off_gil_procs(buckets)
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
            if self._mm_ctrl is not None:
                self._mm_ctrl[0] = T
                if self._mm_state is not None:
                    cap_w = self._cap_per_w
                    for wid in range(len(self._r_pos)):
                        for _ in range(cap_w):
                            slot = self._r_pos[wid] % cap_w
                            if int(self._mm_state[wid, slot, 0]) != 1:
                                break
                            if int(self._mm_state[wid, slot, 1]) == T:
                                break
                            self._mm_state[wid, slot, 0] = 0
                            self._r_pos[wid] += 1
            else:
                with self._lock:
                    self._win_q.clear()

    def should_use_extra(self, seq_idx: int = -1) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if seq_idx >= 0:
            z = ((self.seed & 0xFFFFFFFFFFFFFFFF) + ((int(seq_idx) + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = z ^ (z >> 31)
            return ((z >> 11) * (1.0 / (1 << 53))) < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        if self._mm_state is not None:
            nw = len(self._r_pos)
            cap_w = self._cap_per_w
            for k in range(nw):
                wid = (self._rr_wid + k) % nw
                for _ in range(cap_w):
                    slot = self._r_pos[wid] % cap_w
                    if int(self._mm_state[wid, slot, 0]) != 1:
                        break
                    w_T = int(self._mm_state[wid, slot, 1])
                    if w_T == T:
                        ids = self._mm_ids[wid, slot, :T].astype(np.int64)
                        cats = self._mm_cats[wid, slot, :T].copy()
                        elig = self._mm_elig[wid, slot, :T].astype(bool)
                        self._mm_state[wid, slot, 0] = 0
                        self._r_pos[wid] += 1
                        self._rr_wid = (wid + 1) % nw
                        self.wins_popped += 1
                        return (ids, cats, elig)
                    # Stale T from previous stage: release slot immediately
                    self._mm_state[wid, slot, 0] = 0
                    self._r_pos[wid] += 1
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
        if self._mm_ctrl is not None:
            try:
                self._mm_ctrl[1] = 1
                self.docs_read = int(self._mm_ctrl[2::3].sum())
                self.docs_kept = int(self._mm_ctrl[3::3].sum())
                self.wins_produced = int(self._mm_ctrl[4::3].sum())
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
        self._procs = []
        self._mm_ctrl = None
        self._mm_state = None
        self._mm_ids = None
        self._mm_cats = None
        self._mm_elig = None
        if self._ring_dir is not None:
            shutil.rmtree(self._ring_dir, ignore_errors=True)
            self._ring_dir = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        if self._mm_ctrl is not None:
            try:
                self.docs_read = int(self._mm_ctrl[2::3].sum())
                self.docs_kept = int(self._mm_ctrl[3::3].sum())
                self.wins_produced = int(self._mm_ctrl[4::3].sum())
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

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            if self.win_local_cats and lo > 0 and hasattr(self.tagger, "tag_session_with_span_ref"):
                sh_id = getattr(self.tagger, "sh_id", None)
                if sh_id is not None and sh_id >= 0:
                    sh_pos = np.flatnonzero(ids[: lo + 1] == sh_id)
                    p0 = int(sh_pos[-1]) if len(sh_pos) > 0 else lo
                else:
                    p0 = lo
                c_loc, ref_loc = self.tagger.tag_session_with_span_ref(ids[p0:c_hi], c_hi - p0)
                s0 = lo - p0
                L_sl = c_hi - lo
                c_sub = c_loc[s0 : s0 + L_sl].copy()
                ref_sub = ref_loc[s0 : s0 + L_sl]
                k_arr = np.arange(L_sl, dtype=np.int32)
                m7 = (c_sub == 7) & (ref_sub > k_arr)
                if np.any(m7):
                    c_sub[m7] = 6
                m8 = (c_sub == 8) & (ref_sub >= 0)
                if np.any(m8):
                    drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= L_sl)
                    if np.any(drop8):
                        c_sub[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
                out[:L_sl] = c_sub
            else:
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
        open_bins = []
        pack_T = 0
        doc_seq = wid * 1000003
        canon_lut_th = getattr(self.tagger, "canon_lut", None)

        def _new_bin(T: int):
            return [
                np.full(T, self.bos_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=bool),
                0,
            ]

        def _reset_all_bins(T: int):
            nonlocal open_bins, pack_T
            open_bins = [_new_bin(T) for _ in range(_BEST_FIT_BINS)]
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
                if not open_bins or pack_T != T:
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
                if self.causal_dead_elide and L >= max(16, self.sliding_window // 4) + self.sliding_window + 8 + max(32, self.sliding_window // 2):
                    c_pre = self._tag_doc_slice(ids, 0, L)
                    ids = elide_dead_obs_1d(
                        ids, c_pre, self.bos_id, self.eos_id,
                        getattr(self.tagger, "eot_id", -1), getattr(self.tagger, "sh_id", -1),
                        self.sliding_window,
                    )
                    L = len(ids)
                    if L < 64:
                        continue
                doc_seq += 1

                if L >= T:
                    n_body_q = L - 1 if (L > 0 and int(ids[-1]) == self.eos_id) else L
                    ref_full_qmc = None
                    if self.win_local_cats and hasattr(self.tagger, "tag_session_with_span_ref"):
                        c_full_qmc, ref_full_qmc = self.tagger.tag_session_with_span_ref(ids[:n_body_q], n_body_q)
                    else:
                        c_full_qmc = self._tag_doc_slice(ids, 0, n_body_q)
                    if L == T:
                        off = 0
                    elif self.extra_arg_qmc:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = _pick_arg_qmc_offsets(c_full_qmc, L, T, phase, pos_arg_win=self.pos_arg_win)[0]
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = _pick_eval_aligned_pos_offset(c_full_qmc, L, T, phase, pos_arg_win=self.pos_arg_win)
                    if self.crop_bos_align and off > 0:
                        sh_id = getattr(self.tagger, "sh_id", None)
                        slack = min(min(256, T // 8), max(0, L - (off + T)))
                        if sh_id is not None and sh_id >= 0 and slack > 0:
                            sh_hits = np.flatnonzero(ids[off : off + slack] == sh_id)
                            if len(sh_hits) > 0:
                                off = off + int(sh_hits[0])
                    w_ids = ids[off : off + T].copy()
                    w_cats = _slice_from_full_tag(c_full_qmc, ref_full_qmc, off, T, self.win_local_cats)
                    if off > 0 and self.win_copy_fix and (not self.win_local_cats) and canon_lut_th is not None:
                        _promote_window_false_copies_np(w_ids, w_cats, canon_lut_th, sf=0)
                    w_elig = _apply_extra_cropped_elig(
                        w_cats, T, off, self.copysafe_ramp, self.copysafe_grounded7, self.win_local_cats
                    )
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_i = -1
                    best_pos = -1
                    empty_i = -1
                    for b_i, b_st in enumerate(open_bins):
                        bp = b_st[3]
                        if bp == 0:
                            if empty_i < 0:
                                empty_i = b_i
                        elif bp + L <= T and bp > best_pos:
                            best_pos = bp
                            best_i = b_i
                    if best_i < 0:
                        if empty_i >= 0:
                            best_i = empty_i
                        else:
                            full_i = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                            fb_ids, fb_cats, fb_elig, fb_pos = open_bins[full_i]
                            _pad_tail_2048(fb_ids, fb_pos, T, self.eos_id, pad_bn64=self.pad_bn64)
                            _emit_window(fb_ids, fb_cats, fb_elig)
                            open_bins[full_i] = _new_bin(T)
                            best_i = full_i
                    b_ids, b_cats, b_elig, b_pos = open_bins[best_i]
                    b_ids[b_pos : b_pos + L] = ids
                    b_cats[b_pos : b_pos + L] = cats
                    b_elig[b_pos : b_pos + L] = True
                    b_pos += L
                    open_bins[best_i][3] = b_pos
                    if b_pos >= T - 256:
                        _pad_tail_2048(b_ids, b_pos, T, self.eos_id, pad_bn64=self.pad_bn64)
                        _emit_window(b_ids, b_cats, b_elig)
                        open_bins[best_i] = _new_bin(T)
        except BaseException:
            return


# ------------------------------------ Zero-GIL standalone subprocess worker (no torch import!)
_SYSTEM_HEADER_STR = "<|start_header_id|>system<|end_header_id|>"
_THINK_B_RE = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B_RE = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B_RE = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


class _LiteCopyTikTok:
    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.vocab_size = int(d["vocab_size"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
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
        self._header_ids = self._enc.encode(_SYSTEM_HEADER_STR, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER_STR, start):
            start_body = start + len(_SYSTEM_HEADER_STR)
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
    def __init__(self, ctok: _LiteCopyTikTok, npz_path: str, clean_speckle_c8: bool = False):
        self.pb = ctok.pb
        self.pb_lens = ctok.pb_lens
        self.clean_speckle_c8 = bool(clean_speckle_c8)
        z = np.load(npz_path)
        self.canon_lut = z["canon_lut"]
        sh = int(z["sh_id"])
        eh = int(z["eh_id"])
        eot = int(z["eot_id"])
        self.sh_id = None if sh < 0 else sh
        self.eh_id = None if eh < 0 else eh
        self.eot_id = None if eot < 0 else eot
        self.asst_ids = z["asst_ids"].tolist()
        self.user_ids = z["user_ids"].tolist()
        self.sys_ids = z["sys_ids"].tolist()
        self.enabled = bool(int(z["enabled"]))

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

    def _base_turn_cats(self, ids_no_eos: np.ndarray, full_len: int):
        n_ids = len(ids_no_eos)
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return None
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
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B_RE.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B_RE.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B_RE.finditer(b_raw, pos)]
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
        return full_cat

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)
        full_cat = self._base_turn_cats(ids_no_eos, max(n_ids, c_hi))
        if full_cat is None:
            return np.full(out_len, 6, dtype=np.uint8)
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
            full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7
            if self.clean_speckle_c8:
                _mark_copy_src_3gram(canon_ids, arg_pos, full_cat, n_ids, max(n_ids, c_hi), span_ref=None)
            else:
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

    def tag_session_with_span_ref(self, ids_no_eos: np.ndarray, full_len: int = None):
        n_ids = len(ids_no_eos)
        if full_len is None:
            full_len = n_ids
        span_ref = np.full(full_len, -1, dtype=np.int32)
        if not self.enabled or n_ids == 0:
            return np.full(full_len, 6, dtype=np.uint8), span_ref
        full_cat = self._base_turn_cats(ids_no_eos, full_len)
        if full_cat is None:
            return np.full(full_len, 6, dtype=np.uint8), span_ref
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
            if len(q_c) > 0:
                uq_s = np.sort((u_c.astype(np.int64) << 32) | (q_c.astype(np.int64) & 0xFFFFFFFF))
                key_arg = (inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF)
                idx_self = np.searchsorted(uq_s, key_arg, side="left")
                has_prev = idx_self > 0
                prev_idx = np.maximum(0, idx_self - 1)
                same_u = has_prev & ((uq_s[prev_idx] >> 32) == inv_arg)
                if np.any(same_u):
                    prev_q = (uq_s[prev_idx[same_u]] & 0xFFFFFFFF).astype(np.int64)
                    ap_cpy = arg_pos[same_u]
                    full_cat[ap_cpy] = 7
                    valid_ap = ap_cpy < full_len
                    if np.any(valid_ap):
                        span_ref[ap_cpy[valid_ap]] = np.minimum(
                            0x3FFFFFFF, (ap_cpy[valid_ap] - prev_q[valid_ap])
                        ).astype(np.int32)

                if self.clean_speckle_c8:
                    _mark_copy_src_3gram(canon_ids, arg_pos, full_cat, n_ids, full_len, span_ref=span_ref)
                else:
                    occ_u = np.bincount(u_c, minlength=U)
                    rare_u = occ_u <= 24
                    m_v = (q_c < last_i_arg[u_c]) & rare_u[u_c]
                    if np.any(m_v):
                        q_v = q_c[m_v]
                        u_v = u_c[m_v]
                        arg_uq = np.sort((inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF))
                        key_src = (u_v.astype(np.int64) << 32) | ((q_v.astype(np.int64) + 1) & 0xFFFFFFFF)
                        idx_cons = np.minimum(len(arg_uq) - 1, np.searchsorted(arg_uq, key_src, side="left"))
                        min_arg_pos = ((arg_uq[idx_cons] & 0xFFFFFFFF).astype(np.int64)) + 1

                        earliest_ap = np.full(n_ids, n_ids + 1, dtype=np.int64)
                        np.minimum.at(earliest_ap, q_v, min_arg_pos)
                        np.minimum.at(earliest_ap, q_v + 1, min_arg_pos)

                        cat_slice = full_cat[:n_ids]
                        orig_elig = (cat_slice == 0) | (cat_slice == 3)
                        is_src = (earliest_ap <= n_ids) & orig_elig
                        if np.any(is_src):
                            s_pos = np.flatnonzero(is_src)
                            orig_3 = (cat_slice[s_pos] == 3).astype(np.int32)
                            cat_slice[s_pos] = 8
                            vs = s_pos < full_len
                            if np.any(vs):
                                sp_v = s_pos[vs]
                                lead = np.minimum(0x1FFFFFFF, earliest_ap[sp_v] - sp_v).astype(np.int32)
                                span_ref[sp_v] = (lead << 1) | orig_3[vs]
        return full_cat[:full_len], span_ref


def _run_off_gil_worker_main(cfg_path: str, wid: int) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ring_dir = cfg["ring_dir"]
    nw = int(cfg["nw"])
    cap_w = int(cfg["cap_w"])
    T_max = int(cfg["T_max"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    exclude_repos = set(cfg["exclude_repos"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    crop_bos_align = bool(cfg["crop_bos_align"])
    win_local_cats = bool(cfg["win_local_cats"])
    extra_arg_qmc = bool(cfg.get("extra_arg_qmc", False))
    copysafe_ramp = bool(cfg.get("copysafe_ramp", False))
    copysafe_grounded7 = int(cfg.get("copysafe_grounded7", 0))
    pad_bn64 = bool(cfg.get("pad_bn64", False))
    clean_speckle_c8 = bool(cfg.get("clean_speckle_c8", False))
    causal_dead_elide = bool(cfg.get("causal_dead_elide", False))
    sliding_window = max(16, int(cfg.get("sliding_window", 1024)))
    pos_arg_win = bool(cfg.get("pos_arg_win", False))
    win_copy_fix = bool(cfg.get("win_copy_fix", False))
    sched = list(cfg["buckets"][wid])
    parent_pid = int(cfg["parent_pid"])

    ctok = _LiteCopyTikTok(cfg["ctok_path"])
    tagger = _LiteTagger(ctok, cfg["tag_path"], clean_speckle_c8=clean_speckle_c8)

    mm_ctrl = np.memmap(os.path.join(ring_dir, "ctrl.i64"), dtype=np.int64, mode="r+", shape=(2 + 3 * nw,))
    mm_state = np.memmap(os.path.join(ring_dir, "state.i32"), dtype=np.int32, mode="r+", shape=(nw, cap_w, 2))
    mm_ids = np.memmap(os.path.join(ring_dir, "ids.i32"), dtype=np.int32, mode="r+", shape=(nw, cap_w, T_max))
    mm_cats = np.memmap(os.path.join(ring_dir, "cats.u8"), dtype=np.uint8, mode="r+", shape=(nw, cap_w, T_max))
    mm_elig = np.memmap(os.path.join(ring_dir, "elig.u8"), dtype=np.uint8, mode="r+", shape=(nw, cap_w, T_max))

    c_base = 2 + 3 * wid
    rng = np.random.default_rng(int(cfg["seed"]) + 104729 * (rank + 1) + 7919 * (wid + 1))

    def _alive() -> bool:
        if int(mm_ctrl[1]) != 0:
            return False
        if os.getppid() != parent_pid:
            return False
        return True

    def _encode_one(txt: str) -> np.ndarray:
        ids = ctok.encode_to_numpy(txt).astype(np.int64, copy=False)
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

    def _tag_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            if win_local_cats and lo > 0:
                sh_id = tagger.sh_id
                if sh_id is not None and sh_id >= 0:
                    sh_pos = np.flatnonzero(ids[: lo + 1] == sh_id)
                    p0 = int(sh_pos[-1]) if len(sh_pos) > 0 else lo
                else:
                    p0 = lo
                c_loc, ref_loc = tagger.tag_session_with_span_ref(ids[p0:c_hi], c_hi - p0)
                s0 = lo - p0
                L_sl = c_hi - lo
                c_sub = c_loc[s0 : s0 + L_sl].copy()
                ref_sub = ref_loc[s0 : s0 + L_sl]
                k_arr = np.arange(L_sl, dtype=np.int32)
                m7 = (c_sub == 7) & (ref_sub > k_arr)
                if np.any(m7):
                    c_sub[m7] = 6
                m8 = (c_sub == 8) & (ref_sub >= 0)
                if np.any(m8):
                    drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= L_sl)
                    if np.any(drop8):
                        c_sub[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
                out[:L_sl] = c_sub
            else:
                out[: c_hi - lo] = tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        is_ls = sub in lang_sorted_subs
        do_strip = sub in strip_stub_subs
        res_buf = []
        res_cap = 4 if is_ls else 1
        pass_idx = 0
        while _alive():
            target_rem = (rank + pass_idx) % world
            line_idx = 0
            for raw in _open_gz_lines(path):
                if not _alive():
                    return
                if (line_idx % world) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                mm_ctrl[c_base + 0] += 1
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
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                mm_ctrl[c_base + 1] += 1
                if res_cap <= 1:
                    yield txt
                else:
                    if len(res_buf) < res_cap:
                        res_buf.append(txt)
                    else:
                        j = int(rng.integers(res_cap))
                        out_txt = res_buf[j]
                        res_buf[j] = txt
                        yield out_txt
            while res_buf and _alive():
                j = int(rng.integers(len(res_buf)))
                yield res_buf.pop(j)
            pass_idx += 1

    w_pos = 0

    def _emit(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
        nonlocal w_pos
        T = len(ids_1d)
        slot = w_pos % cap_w
        while int(mm_state[wid, slot, 0]) != 0:
            if not _alive():
                return False
            time.sleep(0.015)
        mm_ids[wid, slot, :T] = ids_1d
        mm_cats[wid, slot, :T] = cats_1d
        mm_elig[wid, slot, :T] = elig_1d
        mm_state[wid, slot, 1] = T
        mm_state[wid, slot, 0] = 1
        w_pos += 1
        mm_ctrl[c_base + 2] += 1
        return True

    def _build_cropped_win(ids: np.ndarray, L: int, off: int, T: int, c_full=None, ref_full=None):
        if crop_bos_align and off > 0:
            sh_id = tagger.sh_id
            slack = min(min(256, T // 8), max(0, L - (off + T)))
            if sh_id is not None and sh_id >= 0 and slack > 0:
                sh_hits = np.flatnonzero(ids[off : off + slack] == sh_id)
                if len(sh_hits) > 0:
                    off = off + int(sh_hits[0])
        w_ids = ids[off : off + T].copy()
        if c_full is not None:
            w_cats = _slice_from_full_tag(c_full, ref_full, off, T, win_local_cats)
        else:
            w_cats = _tag_slice(ids, off, off + T)
        if off > 0 and win_copy_fix and (not win_local_cats) and tagger.canon_lut is not None:
            _promote_window_false_copies_np(w_ids, w_cats, tagger.canon_lut, sf=0)
        w_elig = _apply_extra_cropped_elig(
            w_cats, T, off, copysafe_ramp, copysafe_grounded7, win_local_cats
        )
        return w_ids, w_cats, w_elig

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    open_bins = []
    pack_T = 0
    doc_seq = wid * 1000003

    def _new_bin(T: int):
        return [
            np.full(T, bos_id, dtype=np.int64),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=bool),
            0,
        ]

    def _reset_all_bins(T: int):
        nonlocal open_bins, pack_T
        open_bins = [_new_bin(T) for _ in range(_BEST_FIT_BINS)]
        pack_T = T

    try:
        while _alive():
            T = min(T_max, max(64, int(mm_ctrl[0])))
            if not open_bins or pack_T != T:
                _reset_all_bins(T)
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
            if causal_dead_elide and L >= max(16, sliding_window // 4) + sliding_window + 8 + max(32, sliding_window // 2):
                c_pre = _tag_slice(ids, 0, L)
                ids = elide_dead_obs_1d(
                    ids, c_pre, bos_id, eos_id,
                    tagger.eot_id if tagger.eot_id is not None else -1,
                    tagger.sh_id if tagger.sh_id is not None else -1,
                    sliding_window,
                )
                L = len(ids)
                if L < 64:
                    continue
            doc_seq += 1
            if L >= T:
                n_body_q = L - 1 if (L > 0 and int(ids[-1]) == eos_id) else L
                ref_full_w = None
                if win_local_cats or extra_arg_qmc:
                    c_full_w, ref_full_w = tagger.tag_session_with_span_ref(ids[:n_body_q], n_body_q)
                else:
                    c_full_w = _tag_slice(ids, 0, n_body_q)
                if L == T:
                    offs_list = [0]
                elif extra_arg_qmc:
                    ph = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    offs_list = [_pick_arg_qmc_offsets(c_full_w, L, T, ph, pos_arg_win=pos_arg_win)[0]]
                else:
                    ph = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    offs_list = [_pick_eval_aligned_pos_offset(c_full_w, L, T, ph, pos_arg_win=pos_arg_win)]
                for off in offs_list:
                    cur_T = min(T_max, max(64, int(mm_ctrl[0])))
                    if cur_T != T or off + cur_T > L:
                        break
                    w_ids, w_cats, w_elig = _build_cropped_win(
                        ids, L, off, T, c_full=c_full_w, ref_full=ref_full_w
                    )
                    if not _emit(w_ids, w_cats, w_elig):
                        return
            else:
                cats = _tag_slice(ids, 0, L)
                best_i = -1
                best_pos = -1
                empty_i = -1
                for b_i, b_st in enumerate(open_bins):
                    bp = b_st[3]
                    if bp == 0:
                        if empty_i < 0:
                            empty_i = b_i
                    elif bp + L <= T and bp > best_pos:
                        best_pos = bp
                        best_i = b_i
                if best_i < 0:
                    if empty_i >= 0:
                        best_i = empty_i
                    else:
                        full_i = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                        fb_ids, fb_cats, fb_elig, fb_pos = open_bins[full_i]
                        _pad_tail_2048(fb_ids, fb_pos, T, eos_id, pad_bn64=pad_bn64)
                        if not _emit(fb_ids, fb_cats, fb_elig):
                            return
                        open_bins[full_i] = _new_bin(T)
                        best_i = full_i
                b_ids, b_cats, b_elig, b_pos = open_bins[best_i]
                b_ids[b_pos : b_pos + L] = ids
                b_cats[b_pos : b_pos + L] = cats
                b_elig[b_pos : b_pos + L] = True
                b_pos += L
                open_bins[best_i][3] = b_pos
                if b_pos >= T - 256:
                    _pad_tail_2048(b_ids, b_pos, T, eos_id, pad_bn64=pad_bn64)
                    if not _emit(b_ids, b_cats, b_elig):
                        return
                    open_bins[best_i] = _new_bin(T)
    except BaseException:
        return


if __name__ == "__main__":
    import argparse as _ap

    _p = _ap.ArgumentParser()
    _p.add_argument("--worker_cfg", type=str, required=True)
    _p.add_argument("--wid", type=int, required=True)
    _a = _p.parse_args()
    _run_off_gil_worker_main(_a.worker_cfg, _a.wid)
