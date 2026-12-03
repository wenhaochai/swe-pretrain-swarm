"""Zero-GIL out-of-process `<train_dir>/extra/` streaming, UST schema-twin curation & CopySafe 9-category QMC feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), 8-thread `auto_discover_subsets(train_dir)` inspects runtime samples of the
  primary split and every `<train_dir>/extra/*` directory, discovering native primary-tool subsets, runtime
  argument-signature schema-twin subsets (transduced online to primary tool names), and genuine-`<think>` `resolved=1`
  JSON-`<tool_call>` subsets with yield-proportional weights.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention on GPU training ranks: spawns isolated `python3 -I` `--worker` subprocesses
  (`CUDA_VISIBLE_DEVICES=""`, `0` torch/triton imports) writing `(ids_i32, cats_u8, elig_u8)` windows into `/dev/shm`
  lock-free SPSC `mmap` ring buffers; `try_pop_window(T)` in the training process is a ~20us NumPy copy.
- `K=8` Best-Fit open-bin packing on `<T` trajectories + `_PAD_STRIDE = 1024` (`= rel_extent`) `bos_id`/`eos_id` tail
  padding (eliminating consecutive-EOS `cu_seqlens` segment explosion).
- Eval-aligned `<tool_args>`-density Weyl QMC windowing (`gamma=2.0, alpha=0.02`) + exact `O(T)` window-local
  `cat=7 -> 6` / `cat=8 -> 0/3` recalibration + exact-orphan-masked `CopySafe` `uint8` (`64..255`) continuation ramp.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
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
import zlib

import numpy as np

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
    _HAS_PA = True
except Exception:
    _pa = None
    _pc = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 1024
_OPEN_BINS = 8
_GOLDEN = 0.6180339887498949
_PHI2 = 0.7548776662466927
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TR_HDR_RE = re.compile(r"<tool_response>\n?([A-Z][A-Z0-9_]{2,20}:\n)")
_TR_ALL_RE = re.compile(r"<tool_response>")
_USER_PROMPT_RE = re.compile(
    r"(?:<\|start_header_id\|>user<\|end_header_id\|>|<\|im_start\|>user\b)\s*(.*?)(?:<\|eot_id\|>|<\|im_end\|>)",
    re.DOTALL,
)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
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


def _pad_tail_1024(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = -1) -> None:
    """Fill `[pos:T]` with `bos_id` and place `eos_id` at segment end + every `_PAD_STRIDE=1024` tokens."""
    if pos < T:
        if bos_id >= 0:
            ids[pos:T] = bos_id
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        first_tile_end = ((pos // _PAD_STRIDE) + 1) * _PAD_STRIDE - 1
        if first_tile_end < T:
            ids[first_tile_end:T:_PAD_STRIDE] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                while True:
                    ln = buf.readline()
                    if not ln:
                        break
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


def _truncate_degenerate_tc_loop(txt: str, max_rep: int = 4) -> str:
    """Truncate degenerate assistant loops repeating the exact same `<tool_call>` payload `>= max_rep` times."""
    if "<tool_call>" not in txt:
        return txt
    last_norm = None
    run_len = 0
    for m in _TC_BLOCK_RE.finditer(txt):
        norm = " ".join(m.group(1).split())
        if norm == last_norm:
            run_len += 1
            if run_len >= max_rep:
                search_lo = max(0, m.start() - 8192)
                open_m = None
                for am in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, m.start()):
                    open_m = am
                cut = open_m.start() if (open_m is not None and open_m.start() > 512) else m.start()
                return txt[:cut] if cut > 512 else txt
        else:
            last_norm = norm
            run_len = 1
    return txt


def _task_prompt_crc(txt: str) -> int:
    m = _USER_PROMPT_RE.search(txt[:24576])
    if m is None:
        return 0
    body = " ".join(m.group(1).split())
    if len(body) < 32:
        return 0
    return zlib.crc32(body[:2048].encode("utf-8", errors="ignore")) & 0xFFFFFFFF


def _extract_tool_arg_sigs(txt: str) -> list:
    """Return list of `(tool_name, tuple(sorted_arg_keys))` from `<tool_call>` JSON blocks."""
    out = []
    for m in _TC_BLOCK_RE.finditer(txt):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        nm = obj.get("name")
        ag = obj.get("arguments")
        if isinstance(nm, str) and nm and isinstance(ag, dict):
            out.append((nm, tuple(sorted(str(k) for k in ag.keys()))))
    return out


def _compile_schema_transducer(tool_aliases: dict, strip_tr_hdr: str):
    alias_rules = []
    for src_nm, dst_nm in sorted((tool_aliases or {}).items()):
        if src_nm and dst_nm and src_nm != dst_nm:
            pat = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")' + re.escape(src_nm) + r'(")')
            alias_rules.append((pat, dst_nm))
    hdr_pat = (
        re.compile(r"(<tool_response>\n?)" + re.escape(strip_tr_hdr))
        if strip_tr_hdr
        else None
    )
    if not alias_rules and hdr_pat is None:
        return None

    def _apply(txt: str) -> str:
        for pat, dst_nm in alias_rules:
            txt = pat.sub(r"\g<1>" + dst_nm + r"\2", txt)
        if hdr_pat is not None:
            txt = hdr_pat.sub(r"\1", txt)
        return txt

    return _apply


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
    allow_ust_cross_tool: bool = True,
) -> dict:
    """Dataset-agnostic 8-thread runtime discovery of `<train_dir>/extra/*` subsets (§1.2 compliant)."""
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
        "tool_aliases": {},     # sub -> {src_tool: dst_prim_tool}
        "strip_tr_hdr": {},     # sub -> header string to strip if primary lacks ALL-CAPS tool_response headers
        "cross_tool": set(),    # set[sub] admitted via UST multi-tool coding-agent schema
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

    if not sub_targets:
        return info

    with ThreadPoolExecutor(max_workers=8) as pool:
        prim_fut = pool.submit(_sample_gz_lines, prim_path, primary_sample_lines) if prim_path is not None else None
        sub_futs = [(sub, gz_p, pool.submit(_sample_gz_lines, gz_p, subset_sample_lines)) for sub, gz_p in sub_targets]
        prim_lines = prim_fut.result() if prim_fut is not None else []
        sampled_subs = [(sub, gz_p, fut.result()) for sub, gz_p, fut in sub_futs]

    prim_tools = set()
    prim_sig_tools = {}
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    prim_tr_tot = 0
    prim_tr_hdr_cnt = 0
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
                for nm, sig in _extract_tool_arg_sigs(txt):
                    if sig:
                        prim_sig_tools.setdefault(sig, set()).add(nm)
            tr_all = len(_TR_ALL_RE.findall(txt))
            if tr_all > 0:
                prim_tr_tot += tr_all
                prim_tr_hdr_cnt += len(_TR_HDR_RE.findall(txt))

    unambig_sig_to_prim = {
        sig: next(iter(nms)) for sig, nms in prim_sig_tools.items() if len(nms) == 1
    }
    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    prim_tr_hdr_rate = prim_tr_hdr_cnt / max(1, prim_tr_tot) if prim_tr_tot > 0 else 0.0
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
        n_json_args_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        sub_nonprim_sigs = {}
        sub_tr_tot = 0
        sub_tr_hdrs = Counter()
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
                if '"arguments"' in txt:
                    n_json_args_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
                for nm, sig in _extract_tool_arg_sigs(txt_for_tc):
                    if prim_tools and nm not in prim_tools and sig:
                        sub_nonprim_sigs.setdefault(nm, Counter())[sig] += 1
            tr_all = len(_TR_ALL_RE.findall(txt))
            if tr_all > 0:
                sub_tr_tot += tr_all
                for hm in _TR_HDR_RE.finditer(txt):
                    sub_tr_hdrs[hm.group(1)] += 1

        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        json_args_r = n_json_args_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        # Check runtime argument-signature schema-twin aliasing for non-primary tool names
        aliases = {}
        for src_nm, sig_counts in sub_nonprim_sigs.items():
            mapped_targets = set()
            mapped_calls = 0
            tot_calls = sum(sig_counts.values())
            for sig, cnt in sig_counts.items():
                dst = unambig_sig_to_prim.get(sig)
                if dst is not None:
                    mapped_targets.add(dst)
                    mapped_calls += cnt
            if len(mapped_targets) == 1 and mapped_calls >= int(0.80 * tot_calls):
                aliases[src_nm] = next(iter(mapped_targets))

        if aliases and prim_tools:
            # Re-score tool match rate after applying discovered unambiguous aliases
            tc_match_aliased = 0
            for raw in lines:
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if info["require_res1"] and obj.get("resolved") not in (1, True):
                    continue
                txt = obj.get("text") or ""
                if "<tool_call>" not in txt:
                    continue
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                for t in _TOOL_NAME_RE.findall(txt_for_tc):
                    t_eff = aliases.get(t, t)
                    if t_eff in prim_tools:
                        tc_match_aliased += 1
            tm_r = tc_match_aliased / max(1, tc_tot)
        else:
            tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)

        is_cross_tool = False
        if prim_tools and tm_r < 0.80:
            if allow_ust_cross_tool and think_r >= 0.80 * prim_think_rate and json_args_r >= 0.80 * prim_tc_rate:
                is_cross_tool = True
            else:
                continue

        strip_hdr = ""
        if prim_tr_hdr_rate < 0.10 and sub_tr_tot >= 4 and sub_tr_hdrs:
            top_hdr, top_cnt = sub_tr_hdrs.most_common(1)[0]
            if (top_cnt / float(sub_tr_tot)) >= 0.65:
                strip_hdr = top_hdr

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
            "aliases": aliases if not is_cross_tool else {},
            "strip_hdr": strip_hdr,
            "is_cross_tool": is_cross_tool,
        })

    if not cands:
        return info

    prim_cands = [c for c in cands if not c["is_cross_tool"]]
    ref_cands = prim_cands if prim_cands else cands
    mean_sz = sum(c["sz"] for c in ref_cands) / len(ref_cands)
    for c in cands:
        schema_mult = 0.35 if c["is_cross_tool"] else 1.0
        c["eff"] = (
            (c["sz"] / max(1.0, mean_sz))
            * c["elig_frac"]
            * (0.60 if c["strip_stub"] else 1.0)
            * schema_mult
        )
    mean_eff = sum(c["eff"] for c in ref_cands) / len(ref_cands)
    for c in cands:
        sub = c["sub"]
        if c["is_cross_tool"]:
            w = 1
            info["cross_tool"].add(sub)
        else:
            w = max(1, min(4, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["aliases"]:
            info["tool_aliases"][sub] = dict(c["aliases"])
        if c["strip_hdr"]:
            info["strip_tr_hdr"][sub] = str(c["strip_hdr"])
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


def _select_extra_window_lo(
    full_cat: np.ndarray,
    L: int,
    T: int,
    sf_warm: int,
    doc_seq: int,
    rank: int,
    qmc_win: bool,
) -> int:
    """Selects window start offset `off` in `[0, L - T]` for `L > T` extra trajectories."""
    if L <= T:
        return 0
    if not qmc_win:
        phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
        return int(phase * (L - T))
    S_e = max(1, T // 2)
    n_we = (L - T + S_e - 1) // S_e + 1
    if n_we <= 1:
        return 0
    is_arg = ((full_cat[:L] == 6) | (full_cat[:L] == 7)).astype(np.int32)
    ps = np.empty(L + 1, dtype=np.int32)
    ps[0] = 0
    np.cumsum(is_arg, out=ps[1:])
    clos = [0 if w == 0 else (L - T if w == n_we - 1 else w * S_e) for w in range(n_we)]
    wts = np.empty(n_we, dtype=np.float64)
    for w_i, c in enumerate(clos):
        sf_w = 0 if c == 0 else min(sf_warm, c)
        n_arg = int(ps[c + T] - ps[c + sf_w])
        dens = n_arg / float(max(1, T - sf_w))
        wts[w_i] = (dens + 0.02) ** 2.0
    cdf = np.cumsum(wts)
    cdf /= max(1e-12, cdf[-1])
    u_e = ((doc_seq * _PHI2) + 0.13 * (rank + 1)) % 1.0
    idx = min(n_we - 1, int(np.searchsorted(cdf, u_e, side="right")))
    return clos[idx]


def _recalibrate_and_build_elig_u8(
    full_cat: np.ndarray,
    span_ref: np.ndarray,
    off: int,
    T: int,
    prefix_min_warm: int,
    prefix_ramp_end: int,
):
    """Exact window-local `cat=7->6` / `cat=8->0/3` recalibration + exact-orphan-masked CopySafe `uint8` ramp."""
    w_cats = np.asarray(full_cat[off : off + T], dtype=np.uint8).copy()
    w_ref = span_ref[off : off + T]
    w_elig = np.zeros(T, dtype=np.uint8)
    if off <= 0:
        k_arr = np.arange(0, T, dtype=np.int32)
        m8 = (w_cats == 8) & (w_ref >= 0) & ((k_arr + (w_ref >> 1)) >= T)
        if np.any(m8):
            w_cats[m8] = np.where((w_ref[m8] & 1) != 0, 3, 0).astype(np.uint8)
        w_elig[:] = 255
        return w_cats, w_elig

    w_lo = min(T, off, max(2, (int(prefix_min_warm) * T) // 32768))
    if prefix_ramp_end > 0:
        w_hi = min(T, max(w_lo, (int(prefix_ramp_end) * T) // 32768))
        if w_lo < T:
            k_tail = np.arange(w_lo, T, dtype=np.int32)
            ref_tail = w_ref[w_lo:T]
            cat_tail = w_cats[w_lo:T]
            orphan_all = (cat_tail == 7) & (ref_tail > k_tail)
            if w_hi > w_lo:
                n_r = w_hi - w_lo
                ramp = np.linspace(64.0, 255.0, n_r).round().astype(np.uint8)
                orphan_pref = orphan_all[:n_r]
                if np.any(orphan_pref):
                    ramp[orphan_pref] = 0
                w_elig[w_lo:w_hi] = ramp
            if np.any(orphan_all):
                cat_tail[orphan_all] = 6
            m8 = (cat_tail == 8) & (ref_tail >= 0) & ((k_tail + (ref_tail >> 1)) >= T)
            if np.any(m8):
                cat_tail[m8] = np.where((ref_tail[m8] & 1) != 0, 3, 0).astype(np.uint8)
        if T > w_hi:
            w_elig[w_hi:T] = 255
    else:
        if w_lo < T:
            k_tail = np.arange(w_lo, T, dtype=np.int32)
            ref_tail = w_ref[w_lo:T]
            cat_tail = w_cats[w_lo:T]
            m7 = (cat_tail == 7) & (ref_tail > k_tail)
            if np.any(m7):
                cat_tail[m7] = 6
            m8 = (cat_tail == 8) & (ref_tail >= 0) & ((k_tail + (ref_tail >> 1)) >= T)
            if np.any(m8):
                cat_tail[m8] = np.where((ref_tail[m8] & 1) != 0, 3, 0).astype(np.uint8)
            w_elig[w_lo:T] = 255
    return w_cats, w_elig


def _pick_shm_work_dir(prefix: str, tmp_dir: str = None) -> str:
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        try:
            st = os.statvfs("/dev/shm")
            if st.f_bavail * st.f_frsize >= (128 << 20):
                return tempfile.mkdtemp(prefix=prefix, dir="/dev/shm")
        except Exception:
            pass
    if tmp_dir and os.path.isdir(tmp_dir):
        return tempfile.mkdtemp(prefix=prefix, dir=tmp_dir)
    return tempfile.mkdtemp(prefix=prefix)


class _WorkerTok:
    """Torch-free CopyTikTok clone for isolated `python3 -I` extra-stream worker processes."""

    def __init__(self, st: dict):
        import tiktoken

        self.bos_id = int(st["bos_id"])
        self.eos_id = int(st["eos_id"])
        self.bos_str = str(st["bos_str"])
        self.sys_hdr = str(st["sys_hdr"])
        self.eot_str = str(st["eot_str"])
        self.system_bodies = dict(st["system_bodies"])
        self._header_ids = list(st["header_ids"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=st["pat_str"],
            mergeable_ranks=st["mergeable_ranks"],
            special_tokens=st["special_tokens"],
        )

    def _split_system(self, text: str):
        bos = self.bos_str
        start = len(bos) if (bos and text.startswith(bos)) else 0
        if self.system_bodies and self.sys_hdr and text.startswith(self.sys_hdr, start):
            start_body = start + len(self.sys_hdr)
            end = text.find(self.eot_str, start_body, start_body + 32780)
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
        n_t = len(tail)
        n_p = len(prefix)
        if n_p == 0 and n_t == 0:
            return np.empty(0, dtype=np.int64)
        first_id = int(prefix[0]) if n_p > 0 else int(tail[0])
        last_id = int(tail[-1]) if n_t > 0 else int(prefix[-1])
        need_bos = first_id != self.bos_id
        need_eos = last_id != self.eos_id
        tot = int(need_bos) + n_p + n_t + int(need_eos)
        out = np.empty(tot, dtype=np.int64)
        p = 0
        if need_bos:
            out[0] = self.bos_id
            p = 1
        if n_p > 0:
            out[p : p + n_p] = prefix
            p += n_p
        if n_t > 0:
            out[p : p + n_t] = tail
            p += n_t
        if need_eos:
            out[p] = self.eos_id
        return out


class _WorkerTagger:
    """Torch-free PyArrow `pc.take` clone of `ToolArgsTokenTagger.tag_session_with_span_ref`."""

    def __init__(self, st: dict):
        self.pb = st["pb"]
        self.pb_obj = np.asarray(self.pb, dtype=object)
        self.pb_lens = st["pb_lens"]
        self.sh_id = st["sh_id"]
        self.eh_id = st["eh_id"]
        self.eot_id = st["eot_id"]
        self.asst_ids = st["asst_ids"]
        self.user_ids = st["user_ids"]
        self.sys_ids = st["sys_ids"]
        self.canon_lut = st["canon_lut"]
        self.enabled = bool(st["tagger_enabled"])
        self.eos_id = int(st["eos_id"])
        self._pa_arr = None
        if _HAS_PA and _pc is not None:
            try:
                self._pa_arr = _pa.array(self.pb, type=_pa.binary())
            except Exception:
                self._pa_arr = None

    def _gather_raw_bytes(self, body_ids: np.ndarray):
        if self._pa_arr is not None and len(body_ids) > 0:
            idx = np.ascontiguousarray(body_ids, dtype=np.uint32)
            keys = _pa.Array.from_buffers(_pa.uint32(), len(idx), [None, _pa.py_buffer(idx)])
            vals = _pc.take(self._pa_arr, keys, boundscheck=False)
            _, offsets, data = vals.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int32, count=len(idx) + 1)[-1])
            return memoryview(data)[:end], vals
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

    def tag_full_with_span_ref(self, ids: np.ndarray):
        n = len(ids)
        span_ref = np.full(n, -1, dtype=np.int32)
        if n == 0:
            return np.zeros(0, dtype=np.uint8), span_ref
        n_ids = n - 1 if int(ids[-1]) == self.eos_id else n
        out = np.zeros(n, dtype=np.uint8)
        if n_ids == 0:
            return out, span_ref
        if not self.enabled:
            out[:n_ids] = 6
            return out, span_ref
        ids_no_eos = ids[:n_ids]
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            out[:n_ids] = 6
            return out, span_ref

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
                out[c_start : q + 1] = 4
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))
            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    out[c_start : q + 1] = 2
            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    out[c_start : q + 1] = 1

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
                tok_off += n_t

                pos = b0
                if b1 > b0 and b_all[b0] == 10:
                    pos = b0 + 1
                if b1 - pos >= 7 and b_all[pos : pos + 7] == b"<think>":
                    mt = _THINK_B.match(b_all, pos, b1)
                    pos = mt.end() if mt else b1
                pos_loc = pos - b0

                body_cat = out[c_start:body_end]
                body_cat[valid_tok & (last_b < pos_loc)] = 3

                tc_spans = [(m.start() - b0, m.end() - b0) for m in _TOOL_B.finditer(b_all, pos, b1)]
                arg_spans = [(m.start(1) - b0, m.end(1) - b0) for m in _ARGS_B.finditer(b_all, pos, b1)]
                is_sc = valid_tok & (last_b >= pos_loc)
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
            del b_all, _keep_ref

        arg_pos = np.flatnonzero(out[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            canon_ids = self.canon_lut[ids_no_eos]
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
                    out[ap_cpy] = 7
                    span_ref[ap_cpy] = np.minimum(0x3FFFFFFF, ap_cpy - prev_q).astype(np.int32)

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

                    cat_slice = out[:n_ids]
                    orig_elig = (cat_slice == 0) | (cat_slice == 3)
                    is_src = (earliest_ap <= n_ids) & orig_elig
                    if np.any(is_src):
                        s_pos = np.flatnonzero(is_src)
                        orig_3 = (cat_slice[s_pos] == 3).astype(np.int32)
                        cat_slice[s_pos] = 8
                        lead = np.minimum(0x1FFFFFFF, earliest_ap[s_pos] - s_pos).astype(np.int32)
                        span_ref[s_pos] = (lead << 1) | orig_3
        return out, span_ref


class ExtraWindowStream:
    """Per-rank zero-GIL async feeder producing `(ids_1d, cats_1d, elig_1d_u8)` windows matching `StageLoader`."""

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
        prefix_min_warm: int = 2048,
        prefix_ramp_end: int = 8192,
        qmc_win: bool = True,
        use_mp: bool = True,
        tmp_dir: str = None,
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
        self.prefix_min_warm = max(0, int(prefix_min_warm))
        self.prefix_ramp_end = max(0, int(prefix_ramp_end))
        self.qmc_win = bool(qmc_win)
        self.use_mp = bool(use_mp)
        self._parent_tmp_dir = tmp_dir

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._tool_aliases = {}
        self._strip_tr_hdr = {}
        self._cross_tool_subs = set()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_aliases = dict(info.get("tool_aliases", {}))
            self._strip_tr_hdr = dict(info.get("strip_tr_hdr", {}))
            self._cross_tool_subs = set(info.get("cross_tool", ()))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_aliases = dict(info.get("tool_aliases", {}))
            self._strip_tr_hdr = dict(info.get("strip_tr_hdr", {}))
            self._cross_tool_subs = set(info.get("cross_tool", ()))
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
        self._max_queue = max(16, int(max_queue))
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._max_T = max(32768, int(target_T))
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._mp_active = False
        self._work_dir = None
        self._ctrl_mm = None
        self._slot_T_mm = None
        self._ids_mm = None
        self._cats_mm = None
        self._elig_mm = None
        self._slots_per_w = 0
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
            if sub in self._tool_aliases:
                flags += "A"
            if sub in self._cross_tool_subs:
                flags += "U"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def _start_mp(self, buckets: list) -> bool:
        active_buckets = [b for b in buckets if b]
        if not active_buckets:
            return False
        nw = len(active_buckets)
        slots_pw = max(12, (self._max_queue + nw - 1) // nw + 2)
        max_T = self._max_T
        work_dir = _pick_shm_work_dir(f"extra_r{self.rank}_{os.getpid()}_", self._parent_tmp_dir)
        self._work_dir = work_dir
        self._slots_per_w = slots_pw

        ctrl_path = os.path.join(work_dir, "ctrl.i64")
        slot_t_path = os.path.join(work_dir, "slot_t.i32")
        ids_path = os.path.join(work_dir, "ids.i32")
        cats_path = os.path.join(work_dir, "cats.u8")
        elig_path = os.path.join(work_dir, "elig.u8")
        state_path = os.path.join(work_dir, "state.pkl")

        ctrl_mm = np.memmap(ctrl_path, dtype=np.int64, mode="w+", shape=(nw + 1, 16))
        ctrl_mm[:] = 0
        ctrl_mm[0, 1] = int(self._target_T)
        ctrl_mm.flush()

        slot_t_mm = np.memmap(slot_t_path, dtype=np.int32, mode="w+", shape=(nw, slots_pw))
        slot_t_mm[:] = 0
        slot_t_mm.flush()

        ids_mm = np.memmap(ids_path, dtype=np.int32, mode="w+", shape=(nw, slots_pw, max_T))
        cats_mm = np.memmap(cats_path, dtype=np.uint8, mode="w+", shape=(nw, slots_pw, max_T))
        elig_mm = np.memmap(elig_path, dtype=np.uint8, mode="w+", shape=(nw, slots_pw, max_T))

        bos_str = ""
        eot_str = ""
        for k_sp, v_sp in self.ctok.special_tokens.items():
            if int(v_sp) == self.bos_id:
                bos_str = str(k_sp)
            if self.tagger.eot_id is not None and int(v_sp) == int(self.tagger.eot_id):
                eot_str = str(k_sp)
        hdr_ids = list(getattr(self.ctok, "_header_ids", ()))
        sys_hdr = self.ctok.decode(hdr_ids) if hdr_ids else ""

        state_obj = {
            "ppid": os.getpid(),
            "rank": self.rank,
            "world": self.world,
            "nw": nw,
            "slots_pw": slots_pw,
            "max_T": max_T,
            "prefix_min_warm": self.prefix_min_warm,
            "prefix_ramp_end": self.prefix_ramp_end,
            "qmc_win": self.qmc_win,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": self.exclude_repos,
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": self._lang_sorted_subs,
            "strip_stub_subs": self._strip_stub_subs,
            "tool_aliases": self._tool_aliases,
            "strip_tr_hdr": self._strip_tr_hdr,
            "buckets": active_buckets,
            "ctrl_path": ctrl_path,
            "slot_t_path": slot_t_path,
            "ids_path": ids_path,
            "cats_path": cats_path,
            "elig_path": elig_path,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "bos_str": bos_str,
            "eot_str": eot_str,
            "sys_hdr": sys_hdr,
            "header_ids": hdr_ids,
            "pat_str": self.ctok.pat_str,
            "mergeable_ranks": self.ctok.mergeable_ranks,
            "special_tokens": self.ctok.special_tokens,
            "system_bodies": getattr(self.ctok, "system_bodies", {}),
            "pb": self.tagger.pb,
            "pb_lens": self.tagger.pb_lens,
            "sh_id": self.tagger.sh_id,
            "eh_id": self.tagger.eh_id,
            "eot_id": self.tagger.eot_id,
            "asst_ids": list(self.tagger.asst_ids),
            "user_ids": list(self.tagger.user_ids),
            "sys_ids": list(self.tagger.sys_ids),
            "canon_lut": self.tagger.canon_lut,
            "tagger_enabled": bool(self.tagger.enabled),
        }
        with open(state_path, "wb") as f_st:
            pickle.dump(state_obj, f_st, protocol=pickle.HIGHEST_PROTOCOL)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["ARROW_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        script_path = os.path.abspath(__file__)
        procs = []
        for wid in range(nw):
            p = subprocess.Popen(
                [sys.executable, "-I", script_path, "--worker", state_path, str(wid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                close_fds=True,
            )
            procs.append(p)

        self._ctrl_mm = ctrl_mm
        self._slot_T_mm = slot_t_mm
        self._ids_mm = ids_mm
        self._cats_mm = cats_mm
        self._elig_mm = elig_mm
        self._procs = procs
        self._mp_active = True
        atexit.register(self.stop)
        return True

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self.use_mp:
            try:
                if self._start_mp(buckets):
                    return True
            except Exception:
                self._cleanup_mp_resources()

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

    def get_prob(self) -> float:
        return self._p_extra if self.enabled else 0.0

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._mp_active and self._ctrl_mm is not None:
                self._ctrl_mm[0, 1] = min(T, self._max_T)
            else:
                with self._lock:
                    self._win_q.clear()

    def should_use_extra(self, slot_seq: int = None) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if slot_seq is not None:
            z = (((self.seed ^ 0x517CC1B727220A95) + int(slot_seq) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            u = ((z ^ (z >> 31)) >> 11) * (1.0 / float(1 << 53))
            return u < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking lock-free pop of a `(ids_1d, cats_1d, elig_1d_u8)` window of exact length `T`."""
        if self._mp_active and self._ctrl_mm is not None:
            nw = len(self._procs)
            spw = self._slots_per_w
            ctrl = self._ctrl_mm
            slot_t = self._slot_T_mm
            for off_w in range(nw):
                wid = (self._rr_wid + off_w) % nw
                w_seq = int(ctrl[wid + 1, 0])
                r_seq = int(ctrl[wid + 1, 1])
                while r_seq < w_seq:
                    slot = r_seq % spw
                    s_T = int(slot_t[wid, slot])
                    if s_T == T:
                        ids_1d = self._ids_mm[wid, slot, :T].astype(np.int64)
                        cats_1d = self._cats_mm[wid, slot, :T].copy()
                        elig_1d = self._elig_mm[wid, slot, :T].copy()
                        ctrl[wid + 1, 1] = r_seq + 1
                        self._rr_wid = (wid + 1) % nw
                        self.wins_popped += 1
                        return (ids_1d, cats_1d, elig_1d)
                    r_seq += 1
                    ctrl[wid + 1, 1] = r_seq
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

    def _sync_mp_telemetry(self) -> None:
        if self._mp_active and self._ctrl_mm is not None:
            nw = len(self._procs)
            if nw > 0:
                self.docs_read = int(self._ctrl_mm[1 : nw + 1, 2].sum())
                self.docs_kept = int(self._ctrl_mm[1 : nw + 1, 3].sum())
                self.wins_produced = int(self._ctrl_mm[1 : nw + 1, 4].sum())

    def _cleanup_mp_resources(self) -> None:
        if self._ctrl_mm is not None:
            try:
                self._ctrl_mm[0, 0] = 1
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
            except Exception:
                pass
        self._procs = []
        self._mp_active = False
        self._ctrl_mm = None
        self._slot_T_mm = None
        self._ids_mm = None
        self._cats_mm = None
        self._elig_mm = None
        if self._work_dir and os.path.isdir(self._work_dir):
            shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir = None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        if self._mp_active:
            self._sync_mp_telemetry()
            self._cleanup_mp_resources()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        self._sync_mp_telemetry()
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

    def _tag_doc_full(self, ids: np.ndarray):
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out_c = np.zeros(n, dtype=np.uint8)
        out_r = np.full(n, -1, dtype=np.int32)
        if n_body > 0:
            if hasattr(self.tagger, "tag_session_with_span_ref"):
                c_b, r_b = self.tagger.tag_session_with_span_ref(ids[:n_body], n_body)
                out_c[:n_body] = c_b
                out_r[:n_body] = r_b
            else:
                out_c[:n_body] = self.tagger.tag_session_slice(ids[:n_body], 0, n_body)
        return out_c, out_r

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        transduce_fn = _compile_schema_transducer(
            self._tool_aliases.get(sub), self._strip_tr_hdr.get(sub, "")
        )
        mod = self.world * stride_mult
        pass_idx = 0
        prompt_seen = {}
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
                if transduce_fn is not None:
                    txt = transduce_fn(txt)
                txt = _truncate_degenerate_tc_loop(txt, max_rep=4)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                pcrc = _task_prompt_crc(txt)
                if pcrc:
                    cnt = prompt_seen.get(pcrc, 0)
                    if cnt >= 2:
                        continue
                    if len(prompt_seen) > 65536:
                        prompt_seen.clear()
                    prompt_seen[pcrc] = cnt + 1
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

        def _new_bin(T: int):
            return [
                np.full(T, self.bos_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=np.uint8),
                0,
            ]

        def _emit_window(ids_1d, cats_1d, elig_1d_u8):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d_u8))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_T != T:
                    open_bins.clear()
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
                full_cat, span_ref = self._tag_doc_full(ids)

                if L >= T:
                    sf_warm = max(2, (self.prefix_min_warm * T) // 32768)
                    off = _select_extra_window_lo(full_cat, L, T, sf_warm, doc_seq, self.rank, self.qmc_win)
                    w_ids = ids[off : off + T].copy()
                    w_cats, w_elig = _recalibrate_and_build_elig_u8(
                        full_cat, span_ref, off, T, self.prefix_min_warm, self.prefix_ramp_end
                    )
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    best_i = -1
                    best_rem = T + 1
                    for bi, b in enumerate(open_bins):
                        rem = T - b[3]
                        if rem >= L and rem < best_rem:
                            best_rem = rem
                            best_i = bi
                    if best_i < 0:
                        if len(open_bins) >= _OPEN_BINS:
                            full_i = max(range(len(open_bins)), key=lambda idx: open_bins[idx][3])
                            fb = open_bins.pop(full_i)
                            _pad_tail_1024(fb[0], fb[3], T, self.eos_id, self.bos_id)
                            _emit_window(fb[0], fb[1], fb[2])
                        open_bins.append(_new_bin(T))
                        best_i = len(open_bins) - 1
                    b = open_bins[best_i]
                    pos = b[3]
                    b[0][pos : pos + L] = ids
                    b[1][pos : pos + L] = full_cat
                    b[2][pos : pos + L] = 255
                    b[3] = pos + L
                    if b[3] >= T - 256:
                        fb = open_bins.pop(best_i)
                        _pad_tail_1024(fb[0], fb[3], T, self.eos_id, self.bos_id)
                        _emit_window(fb[0], fb[1], fb[2])
        except BaseException:
            return


def _worker_main(state_path: str, wid: int) -> None:
    with open(state_path, "rb") as f_st:
        st = pickle.load(f_st)

    ppid0 = int(st["ppid"])
    rank = int(st["rank"])
    world = int(st["world"])
    nw = int(st["nw"])
    spw = int(st["slots_pw"])
    max_T = int(st["max_T"])
    prefix_min_warm = int(st["prefix_min_warm"])
    prefix_ramp_end = int(st["prefix_ramp_end"])
    qmc_win = bool(st["qmc_win"])
    require_res1 = bool(st["require_res1"])
    require_think = bool(st["require_think"])
    require_tc = bool(st["require_tool_call"])
    lang_stride = int(st["lang_sorted_stride"])
    exclude_repos = st["exclude_repos"]
    subset_paths = st["subset_paths"]
    lang_sorted_subs = st["lang_sorted_subs"]
    strip_stub_subs = st["strip_stub_subs"]
    tool_aliases = st.get("tool_aliases", {})
    strip_tr_hdr = st.get("strip_tr_hdr", {})
    sched = st["buckets"][wid]
    bos_id = int(st["bos_id"])
    eos_id = int(st["eos_id"])

    ctrl = np.memmap(st["ctrl_path"], dtype=np.int64, mode="r+", shape=(nw + 1, 16))
    slot_t = np.memmap(st["slot_t_path"], dtype=np.int32, mode="r+", shape=(nw, spw))
    ids_mm = np.memmap(st["ids_path"], dtype=np.int32, mode="r+", shape=(nw, spw, max_T))
    cats_mm = np.memmap(st["cats_path"], dtype=np.uint8, mode="r+", shape=(nw, spw, max_T))
    elig_mm = np.memmap(st["elig_path"], dtype=np.uint8, mode="r+", shape=(nw, spw, max_T))

    wtok = _WorkerTok(st)
    wtag = _WorkerTagger(st)

    def _should_stop() -> bool:
        return int(ctrl[0, 0]) != 0 or os.getppid() != ppid0

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_stride if sub in lang_sorted_subs else 1
        do_strip = sub in strip_stub_subs
        transduce_fn = _compile_schema_transducer(
            tool_aliases.get(sub), strip_tr_hdr.get(sub, "")
        )
        mod = world * stride_mult
        pass_idx = 0
        prompt_seen = {}
        while not _should_stop():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx & 15) == 0 and _should_stop():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                ctrl[wid + 1, 2] += 1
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
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                if transduce_fn is not None:
                    txt = transduce_fn(txt)
                txt = _truncate_degenerate_tc_loop(txt, max_rep=4)
                if require_think and "<think>" not in txt:
                    continue
                if require_tc and "<tool_call>" not in txt:
                    continue
                pcrc = _task_prompt_crc(txt)
                if pcrc:
                    cnt = prompt_seen.get(pcrc, 0)
                    if cnt >= 2:
                        continue
                    if len(prompt_seen) > 65536:
                        prompt_seen.clear()
                    prompt_seen[pcrc] = cnt + 1
                ctrl[wid + 1, 3] += 1
                yield txt
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    open_bins = []
    pack_T = 0
    doc_seq = wid * 1000003
    w_seq = 0

    def _new_bin(T: int):
        return [
            np.full(T, bos_id, dtype=np.int32),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=np.uint8),
            0,
        ]

    def _emit_ring(ids_1d, cats_1d, elig_1d_u8, T: int) -> bool:
        nonlocal w_seq
        while not _should_stop():
            r_seq = int(ctrl[wid + 1, 1])
            if (w_seq - r_seq) < (spw - 2):
                break
            time.sleep(0.015)
        if _should_stop():
            return False
        slot = w_seq % spw
        ids_mm[wid, slot, :T] = ids_1d
        cats_mm[wid, slot, :T] = cats_1d
        elig_mm[wid, slot, :T] = elig_1d_u8
        slot_t[wid, slot] = T
        w_seq += 1
        ctrl[wid + 1, 0] = w_seq
        ctrl[wid + 1, 4] = w_seq
        return True

    try:
        while not _should_stop():
            r_seq = int(ctrl[wid + 1, 1])
            if (w_seq - r_seq) >= (spw - 2):
                time.sleep(0.015)
                continue
            T = min(max_T, max(64, int(ctrl[0, 1])))
            if pack_T != T:
                open_bins.clear()
                pack_T = T

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            ids64 = wtok.encode_doc(txt)
            L = len(ids64)
            if L < 64:
                continue
            doc_seq += 1
            full_cat, span_ref = wtag.tag_full_with_span_ref(ids64)

            if L >= T:
                sf_warm = max(2, (prefix_min_warm * T) // 32768)
                off = _select_extra_window_lo(full_cat, L, T, sf_warm, doc_seq, rank, qmc_win)
                w_ids32 = ids64[off : off + T].astype(np.int32)
                w_cats, w_elig = _recalibrate_and_build_elig_u8(
                    full_cat, span_ref, off, T, prefix_min_warm, prefix_ramp_end
                )
                if not _emit_ring(w_ids32, w_cats, w_elig, T):
                    break
            else:
                best_i = -1
                best_rem = T + 1
                for bi, b in enumerate(open_bins):
                    rem = T - b[3]
                    if rem >= L and rem < best_rem:
                        best_rem = rem
                        best_i = bi
                if best_i < 0:
                    if len(open_bins) >= _OPEN_BINS:
                        full_i = max(range(len(open_bins)), key=lambda idx: open_bins[idx][3])
                        fb = open_bins.pop(full_i)
                        _pad_tail_1024(fb[0], fb[3], T, eos_id, bos_id)
                        if not _emit_ring(fb[0], fb[1], fb[2], T):
                            break
                    open_bins.append(_new_bin(T))
                    best_i = len(open_bins) - 1
                b = open_bins[best_i]
                pos = b[3]
                b[0][pos : pos + L] = ids64
                b[1][pos : pos + L] = full_cat
                b[2][pos : pos + L] = 255
                b[3] = pos + L
                if b[3] >= T - 256:
                    fb = open_bins.pop(best_i)
                    _pad_tail_1024(fb[0], fb[3], T, eos_id, bos_id)
                    if not _emit_ring(fb[0], fb[1], fb[2], T):
                        break
    except BaseException:
        return
    finally:
        if os.getppid() != ppid0 and wid == 0:
            shutil.rmtree(os.path.dirname(st["ctrl_path"]), ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2], int(sys.argv[3]))
