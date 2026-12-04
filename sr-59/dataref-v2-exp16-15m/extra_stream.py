"""Zero-GIL off-critical-path `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets and computing relative
  yield weights, language-sorting stride flags, and empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention inside the PyTorch GPU training process: each rank spawns lightweight standalone
  no-torch Python worker subprocesses (`<0.2s` startup, zero `torch`/`triton` import) writing ready `(ids, cats, elig)`
  windows into lock-free per-worker `/dev/shm` SPSC `mmap` ring buffers. `try_pop_window(T)` in the training process
  performs pure NumPy slice copies in `~12 us` with zero threads, zero locks, and zero `gzip`/`json`/`tiktoken` calls.
- Window-scoped copy tagging on cropped long trajectories (`off > 0`): turn-header parsing preserves straddling turns
  intact while skipping out-of-window turns (`q < lo` or `p >= hi`) and scoping `cat=7` (`args_copy`) antecedents
  strictly to `[off, off + T)`, eliminating out-of-context phantom copy labels.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import collections
import gzip
import io
import json
import mmap
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import deque
from itertools import accumulate

import numpy as np

if "--shm-worker" in sys.argv:
    _pa = None
    _pc = None
    _HAS_PA = False
else:
    try:
        import pyarrow as _pa
        import pyarrow.compute as _pc
        _HAS_PA = True
    except Exception:
        _pa = None
        _pc = None
        _HAS_PA = False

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
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TR_FIRST_LINE_RE = re.compile(r"<tool_response>([^\n]{3,32}\n)")
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_USER_HEADER = "<|start_header_id|>user<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_WS_RE = re.compile(r"\s+")

_SHM_MAX_T = 65536
_SHM_HEADER_BYTES = 64
_SHM_IDS_OFF = 8
_SHM_CATS_OFF = _SHM_IDS_OFF + _SHM_MAX_T * 4
_SHM_ELIG_OFF = _SHM_CATS_OFF + _SHM_MAX_T
_SHM_SLOT_BYTES = _SHM_ELIG_OFF + _SHM_MAX_T


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = -1) -> None:
    """Exact 64-stride `<eos>` tail padding (16x smaller dummy KV span than 1024-stride, zero consecutive-EOS explosion)."""
    if pos < T:
        if bos_id >= 0:
            ids[pos:T] = bos_id
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE - 1 < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def retag_doc_copy_cats(
    ids: np.ndarray,
    cats: np.ndarray,
    canon_lut: np.ndarray,
    eos_id: int = -1,
) -> np.ndarray:
    """Exact O(N log U) causal recomputation of categories `(6 vs 7)` and hindsight `8`/`24` on an elided doc,
    preserving `0x10` (`think_dead` origin) and `0x20` (post-cut seam) bits."""
    out = np.asarray(cats, dtype=np.uint8).copy()
    n_tot = len(ids)
    n = (n_tot - 1) if (eos_id >= 0 and n_tot > 0 and int(ids[-1]) == eos_id) else n_tot
    if n < 2:
        return out

    sub_out = out[:n]
    seam_bits = sub_out & np.uint8(0x20)
    base = sub_out & np.uint8(0x1F)
    base[base == 7] = 6
    base[base == 8] = 0
    base[base == 24] = 3
    base &= np.uint8(0x0F)

    arg_pos = np.flatnonzero(base == 6)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) > 0:
        ids64 = np.asarray(ids[:n], dtype=np.int64)
        canon_ids = canon_lut[ids64].astype(np.uint64)
        bg_canon = (canon_ids[:-1] << np.uint64(32)) | canon_ids[1:]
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

        first_q = np.full(U, n + 1, dtype=np.int64)
        if len(q_c) > 0:
            np.minimum.at(first_q, u_c, q_c)

        is_copy = first_q[inv_arg] < i_arg
        base[arg_pos[is_copy]] = 7

        occ_u = np.bincount(u_c, minlength=U)
        rare_u = occ_u <= 24
        src_tok_mask = np.zeros(n, dtype=bool)
        if len(q_c) > 0:
            valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
            src_tok_mask[valid_qc] = True
            src_tok_mask[valid_qc + 1] = True
        base[src_tok_mask & (base == 0)] = 8
        base[src_tok_mask & (base == 3)] = 24

    out[:n] = base | seam_bits
    return out


def _dilate_bool_1d(mask: np.ndarray, radius: int) -> np.ndarray:
    """O(N) 1D boolean dilation via prefix sum."""
    n = len(mask)
    if radius <= 0 or n == 0 or not np.any(mask):
        return mask.copy()
    ps = np.empty(n + 1, dtype=np.int32)
    ps[0] = 0
    np.cumsum(mask, dtype=np.int32, out=ps[1:])
    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, idx - radius)
    hi = np.minimum(n, idx + radius + 1)
    return (ps[hi] - ps[lo]) > 0


def elide_dead_obs_doc(
    ids: np.ndarray,
    cats: np.ndarray,
    canon_lut: np.ndarray,
    *,
    keep_side: int = 518,
    min_run: int = 1536,
    k: int = 4,
    max_occ: int = 2,
    eos_id: int = -1,
):
    """Band-safe (`W=1024`) rare k-gram dead `<tool_response>` observation elision (`line_align=0`).

    Only elides contiguous runs of length `>= min_run` inside dead role-0 (`tool_response`) turns,
    protecting `keep_side` (`>=518`) verbatim tokens around EVERY non-dead role boundary AND around
    EVERY rare canonicalized `k`-gram (`k=4, occ<=2`) antecedent of `<tool_args>`.
    Marks each post-cut seam token with bit `0x20` in `cats` (so `elig_tgt[seam]=False`) and
    recomputes exact `6/7/8` on the elided doc. Returns `(new_ids, new_cats, n_elided)`.
    """
    n = len(ids)
    if n < min_run + 2 * keep_side + 16:
        return ids, cats, 0

    cats_u8 = np.asarray(cats, dtype=np.uint8)
    is_tool_dead = ((cats_u8 & np.uint8(0x0F)) == 0) | ((cats_u8 & np.uint8(0x1F)) == 8)
    if int(is_tool_dead.sum()) < min_run + 2 * keep_side:
        return ids, cats, 0

    prot = ~is_tool_dead
    prot[0] = True
    prot[-1] = True
    if eos_id >= 0 and int(ids[-1]) == eos_id and n >= 2:
        prot[-2] = True

    n_body = (n - 1) if (eos_id >= 0 and int(ids[-1]) == eos_id) else n
    c_low = cats_u8[:n_body] & np.uint8(0x0F)
    arg_pos = np.flatnonzero((c_low == 6) | (c_low == 7))
    k_i = max(2, min(4, int(k)))
    arg_pos = arg_pos[arg_pos >= (k_i - 1)]
    if len(arg_pos) > 0 and n_body >= k_i:
        ids64 = np.asarray(ids[:n_body], dtype=np.int64)
        cn = canon_lut[ids64].astype(np.uint64)
        if k_i == 4:
            kg = (cn[:-3] << np.uint64(48)) | (cn[1:-2] << np.uint64(32)) | (cn[2:-1] << np.uint64(16)) | cn[3:]
        elif k_i == 3:
            kg = (cn[:-2] << np.uint64(32)) | (cn[1:-1] << np.uint64(16)) | cn[2:]
        else:
            kg = (cn[:-1] << np.uint64(32)) | cn[1:]
        i_arg = arg_pos - (k_i - 1)
        arg_keys = kg[i_arg]
        uniq_k, inv_a = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_k)
        last_a = np.full(U, -1, dtype=np.int64)
        np.maximum.at(last_a, inv_a, i_arg)

        idx_c = np.searchsorted(uniq_k, kg)
        hit_c = (idx_c < U) & (uniq_k[np.minimum(idx_c, U - 1)] == kg)
        q_c = np.flatnonzero(hit_c)
        if len(q_c) > 0:
            u_c = idx_c[q_c]
            occ_u = np.bincount(u_c, minlength=U)
            valid_qc = q_c[(q_c < last_a[u_c]) & (occ_u[u_c] <= int(max_occ))]
            for d in range(k_i):
                prot[valid_qc + d] = True

    prot_d = _dilate_bool_1d(prot, int(keep_side))
    elid = ~prot_d
    if not np.any(elid):
        return ids, cats, 0

    pad = np.empty(n + 2, dtype=np.int8)
    pad[0] = 0
    pad[1:-1] = elid
    pad[-1] = 0
    diff = np.diff(pad)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    cuts = [(a, b) for a, b in zip(starts.tolist(), ends.tolist()) if (b - a) >= min_run]
    if not cuts:
        return ids, cats, 0

    keep_parts_ids = []
    keep_parts_cats = []
    seam_positions = []
    cur = 0
    out_len = 0
    for a, b in cuts:
        if a > cur:
            keep_parts_ids.append(ids[cur:a])
            keep_parts_cats.append(cats_u8[cur:a])
            out_len += a - cur
        seam_positions.append(out_len)
        cur = b
    if cur < n:
        keep_parts_ids.append(ids[cur:n])
        keep_parts_cats.append(cats_u8[cur:n])
        out_len += n - cur

    new_ids = np.concatenate(keep_parts_ids)
    new_cats = np.concatenate(keep_parts_cats).copy()
    for sp in seam_positions:
        if 0 < sp < len(new_cats):
            new_cats[sp] |= np.uint8(0x20)

    new_cats = retag_doc_copy_cats(new_ids, new_cats, canon_lut, eos_id=eos_id)
    return new_ids, new_cats, int(n - len(new_ids))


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


def _pick_qmc_args_offset(arg_mask: np.ndarray, L: int, T_cur: int, phase: float, gamma: float = 0.75) -> int:
    """Weyl QMC args-proportional (`gamma=0.75`) window offset selector for long extra trajectories (`L > T_cur`)."""
    if L <= T_cur:
        return 0
    stride = max(2048, T_cur // 4)
    los = list(range(0, L - T_cur, stride))
    if not los or los[-1] != (L - T_cur):
        los.append(L - T_cur)
    if len(los) == 1:
        return los[0]
    n_am = len(arg_mask)
    ps = np.empty(n_am + 1, dtype=np.int32)
    ps[0] = 0
    np.cumsum(arg_mask, dtype=np.int32, out=ps[1:])
    warm_cap = min(2048, T_cur // 4)
    cnts = np.empty(len(los), dtype=np.float64)
    for k_i, lo_k in enumerate(los):
        sf_k = 0 if lo_k == 0 else min(lo_k, warm_cap)
        hi_k = min(n_am, lo_k + T_cur)
        lo_s = min(n_am, lo_k + sf_k)
        cnts[k_i] = float(max(0, int(ps[hi_k]) - int(ps[lo_s])))
    if cnts.max() <= 0.0:
        return int((phase % 1.0) * (L - T_cur))
    pw = np.power(cnts, gamma)
    wc = pw + 0.05 * float(pw.mean())
    cdf = np.cumsum(wc)
    cdf /= cdf[-1]
    idx = min(int(np.searchsorted(cdf, phase % 1.0, side="left")), len(los) - 1)
    return int(los[idx])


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


def _extract_sys_body(txt: str):
    i0 = txt.find(_SYSTEM_HEADER, 0, 256)
    if i0 < 0:
        return None
    sb = i0 + len(_SYSTEM_HEADER)
    i1 = txt.find(_EOT_STR, sb, sb + 32780)
    if i1 <= sb:
        return None
    return txt[sb:i1]


def _task_crc32(txt: str) -> int:
    u0 = txt.find(_USER_HEADER)
    if u0 < 0:
        return 0
    u0 += len(_USER_HEADER)
    u1 = txt.find(_EOT_STR, u0, u0 + 4096)
    seg = txt[u0 : (u1 if u1 > u0 else u0 + 1024)]
    norm = _WS_RE.sub(" ", seg.strip())[:768]
    if len(norm) < 24:
        return 0
    return int(zlib.crc32(norm.encode("utf-8", "ignore")) & 0xFFFFFFFF)


def _truncate_consec_antiloop(txt: str, max_consec: int = 2) -> str:
    """Truncate cleanly before the (max_consec + 1)-th verbatim repeated consecutive `<tool_call>`."""
    if max_consec < 1:
        return txt
    prev_tc = None
    run = 0
    for m in _TC_JSON_RE.finditer(txt):
        cur_tc = m.group(1).strip()
        if cur_tc == prev_tc:
            run += 1
            if run > max_consec:
                cut_lo = max(0, m.start() - 16384)
                open_m = None
                for am in _ASST_TURN_OPEN_RE.finditer(txt, cut_lo, m.start()):
                    open_m = am
                return txt[: open_m.start()] if (open_m is not None and open_m.start() > 256) else txt[: m.start()]
        else:
            prev_tc = cur_tc
            run = 1
    return txt


def _normalize_extra_text(
    txt: str,
    *,
    do_strip_stub: bool = False,
    tool_aliases: dict = None,
    tr_prefix: str = "",
    norm_sys_body: str = "",
) -> str:
    if do_strip_stub:
        txt = _strip_trailing_empty_args_turn(txt)
    if tr_prefix:
        txt = txt.replace("<tool_response>" + tr_prefix, "<tool_response>")
    if tool_aliases:
        for src_name, dst_name in tool_aliases.items():
            txt = txt.replace(f'"name": "{src_name}"', f'"name": "{dst_name}"')
            txt = txt.replace(f'"name":"{src_name}"', f'"name":"{dst_name}"')
    if norm_sys_body:
        i0 = txt.find(_SYSTEM_HEADER, 0, 256)
        if i0 >= 0:
            sb = i0 + len(_SYSTEM_HEADER)
            i1 = txt.find(_EOT_STR, sb, sb + 32780)
            if i1 > sb and txt[sb:i1] != norm_sys_body:
                txt = txt[:sb] + norm_sys_body + txt[i1:]
    return _truncate_consec_antiloop(txt, max_consec=2)


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic and 1-to-1 argument-signature schema-twin `<train_dir>/extra/*` subsets."""
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "tool_aliases": {},     # sub -> dict[src_tool, dst_tool]
        "strip_tr_prefix": {},  # sub -> str (prefix immediately after `<tool_response>`)
        "norm_sys_subs": set(), # set[sub] whose system body normalizes to prim_sys_body
        "prim_sys_body": "",    # runtime-discovered dominant primary system-prompt body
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
    prim_tool_sigs = collections.defaultdict(collections.Counter)
    prim_tool_doc_freq = collections.Counter()
    prim_tool_calls = collections.Counter()
    prim_tr_pfx = collections.Counter()
    prim_tr_tot = 0
    prim_sys_counts = collections.Counter()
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
            sb = _extract_sys_body(txt)
            if sb and len(sb) >= 128:
                prim_sys_counts[sb] += 1
            if "<think>" in txt:
                prim_think += 1
            for m_tr in _TR_FIRST_LINE_RE.finditer(txt):
                prim_tr_tot += 1
                prim_tr_pfx[m_tr.group(1)] += 1
                if prim_tr_tot >= 1024:
                    break
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                seen_doc_tools = set()
                for m_tc in _TC_JSON_RE.finditer(txt):
                    try:
                        d = json.loads(m_tc.group(1))
                        nm = d.get("name")
                        ag = d.get("arguments")
                        if isinstance(nm, str) and nm:
                            prim_tools.add(nm)
                            prim_tool_calls[nm] += 1
                            seen_doc_tools.add(nm)
                            if isinstance(ag, dict):
                                prim_tool_sigs[nm][tuple(sorted(ag.keys()))] += 1
                    except Exception:
                        pass
                for nm in seen_doc_tools:
                    prim_tool_doc_freq[nm] += 1

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)
    if prim_sys_counts:
        top_sb, top_sb_cnt = prim_sys_counts.most_common(1)[0]
        if top_sb_cnt >= max(2, int(0.50 * prim_res1)):
            info["prim_sys_body"] = top_sb

    # Primary non-empty argument-key signatures & terminal-tool candidates (strictly runtime-discovered)
    prim_sig_sets = {
        nm: {sig for sig, cnt in c.items() if len(sig) >= 1 and cnt >= 2}
        for nm, c in prim_tool_sigs.items()
    }
    prim_terminal_tools = {
        nm for nm in prim_tools
        if prim_tc_docs > 0
        and (prim_tool_doc_freq[nm] / float(prim_tc_docs)) >= 0.60
        and (prim_tool_calls[nm] / float(max(1, prim_tool_doc_freq[nm]))) <= 1.50
    }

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
        sub_tool_counts = collections.Counter()
        sub_tool_sigs = collections.defaultdict(collections.Counter)
        sub_tr_pfx = collections.Counter()
        sub_tr_tot = 0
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
            for m_tr in _TR_FIRST_LINE_RE.finditer(txt):
                sub_tr_tot += 1
                sub_tr_pfx[m_tr.group(1)] += 1
                if sub_tr_tot >= 512:
                    break
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                for m_tc in _TC_JSON_RE.finditer(txt_for_tc):
                    try:
                        d = json.loads(m_tc.group(1))
                        nm = d.get("name")
                        ag = d.get("arguments")
                        if isinstance(nm, str) and nm:
                            tc_tot += 1
                            sub_tool_counts[nm] += 1
                            if isinstance(ag, dict):
                                sub_tool_sigs[nm][tuple(sorted(ag.keys()))] += 1
                    except Exception:
                        pass
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        exact_matched = sum(cnt for nm, cnt in sub_tool_counts.items() if (not prim_tools or nm in prim_tools))
        tm_r = exact_matched / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        alias_map = {}
        if prim_tools and tm_r < 0.80:
            # Strict 1-to-1 schema-twin discovery: require >=1 exact shared primary tool
            exact_shared = set(sub_tool_counts.keys()) & prim_tools
            if len(exact_shared) < 1:
                continue
            unmatched_prim = prim_tools - exact_shared
            claimed_prim = set()
            matched_after = exact_matched
            for s_nm, s_cnt in sub_tool_counts.most_common():
                if s_nm in prim_tools:
                    continue
                s_sigs = sub_tool_sigs.get(s_nm)
                if not s_sigs:
                    continue
                top_sig, top_cnt = s_sigs.most_common(1)[0]
                if len(top_sig) == 0 and (top_cnt / max(1, sum(s_sigs.values()))) >= 0.90:
                    # Empty-args terminal stub: alias to unique unmatched primary terminal tool if present
                    term_cands = [p_nm for p_nm in unmatched_prim if p_nm not in claimed_prim and p_nm in prim_terminal_tools]
                    if len(term_cands) == 1:
                        alias_map[s_nm] = term_cands[0]
                        claimed_prim.add(term_cands[0])
                    matched_after += s_cnt
                    continue
                cands_p = [
                    p_nm for p_nm in unmatched_prim
                    if p_nm not in claimed_prim and top_sig in prim_sig_sets.get(p_nm, ())
                ]
                if len(cands_p) == 1:
                    p_nm = cands_p[0]
                    alias_map[s_nm] = p_nm
                    claimed_prim.add(p_nm)
                    matched_after += s_cnt
            if not alias_map or (matched_after / max(1, tc_tot)) < 0.90:
                continue

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)

        tr_pfx_strip = ""
        if sub_tr_tot >= 8 and sub_tr_pfx:
            top_pfx, top_pfx_cnt = sub_tr_pfx.most_common(1)[0]
            sub_rate = top_pfx_cnt / float(sub_tr_tot)
            prim_rate = prim_tr_pfx.get(top_pfx, 0) / float(max(1, prim_tr_tot))
            if sub_rate >= 0.60 and prim_rate < 0.05:
                tr_pfx_strip = top_pfx

        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        n_uniq_langs = len(set(langs))
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "n_uniq_langs": n_uniq_langs,
            "tool_aliases": alias_map,
            "strip_tr_prefix": tr_pfx_strip,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        div_boost = 1.80 if c["n_uniq_langs"] >= 3 else 1.0
        twin_scale = 0.70 if c["tool_aliases"] else 1.0
        c["eff"] = (
            (c["sz"] / max(1.0, mean_sz))
            * c["elig_frac"]
            * (0.65 if c["strip_stub"] else 1.0)
            * div_boost
            * twin_scale
        )
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w_max = 3 if c["tool_aliases"] else 4
        w = max(1, min(w_max, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["tool_aliases"]:
            info["tool_aliases"][sub] = c["tool_aliases"]
            if info["prim_sys_body"]:
                info["norm_sys_subs"].add(sub)
        if c["strip_tr_prefix"]:
            info["strip_tr_prefix"][sub] = c["strip_tr_prefix"]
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


def _build_pa_byte_table(pb: list):
    if not _HAS_PA:
        return None
    offsets = np.fromiter(accumulate(map(len, pb), initial=0), dtype=np.int64)
    return _pa.Array.from_buffers(
        _pa.large_binary(),
        len(pb),
        [None, _pa.py_buffer(offsets), _pa.py_buffer(b"".join(pb))],
    )


def _gather_raw_bytes(body_ids: np.ndarray, pa_table, pb_obj: np.ndarray):
    if pa_table is not None:
        idx = np.ascontiguousarray(body_ids, dtype=np.uint32)
        keys = _pa.Array.from_buffers(_pa.uint32(), len(idx), [None, _pa.py_buffer(idx)])
        values = _pc.take(pa_table, keys, boundscheck=False)
        _, offsets, data = values.buffers()
        end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
        return memoryview(data)[:end], values
    return b"".join(pb_obj[body_ids].tolist()), None


class _LiteCopyTikTok:
    """No-torch standalone loader for `custom_tok.json` inside off-critical-path worker subprocesses."""

    def __init__(self, tok_json_path: str):
        import tiktoken

        with open(tok_json_path, "r", encoding="utf-8") as f:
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
    """No-torch 9-category transducer-canonicalized tagger using Arrow zero-copy byte gather & window-scoped copy."""

    def __init__(self, pb: list, pb_lens: np.ndarray, canon_lut: np.ndarray, meta: dict):
        self.pb = pb
        self.pb_obj = np.asarray(pb, dtype=object)
        self.pa_table = _build_pa_byte_table(pb)
        self.pb_lens = pb_lens
        self.canon_lut = canon_lut
        self.sh_id = meta.get("sh_id")
        self.eh_id = meta.get("eh_id")
        self.eot_id = meta.get("eot_id")
        self.asst_ids = list(meta.get("asst_ids") or ())
        self.user_ids = list(meta.get("user_ids") or ())
        self.sys_ids = list(meta.get("sys_ids") or ())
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

    def arg_mask(self, ids_no_eos: np.ndarray) -> np.ndarray:
        """Fast boolean mask of `<tool_args>` tokens for QMC window selection on `L > T` trajectories."""
        n_ids = len(ids_no_eos)
        out = np.zeros(n_ids, dtype=np.uint8)
        if not self.enabled or n_ids == 0:
            return out
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return out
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
                    body_end = q
                else:
                    q = n_ids - 1
                    body_end = q + 1
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))
        if not asst_spans:
            return out
        all_asst_ids = (
            ids_no_eos[asst_spans[0][0] : asst_spans[0][1]]
            if len(asst_spans) == 1
            else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
        )
        b_all, _keep_ref = _gather_raw_bytes(all_asst_ids, self.pa_table, self.pb_obj)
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
            pos = b0 + 1 if (b1 > b0 and b_all[b0] == 10) else b0
            if b1 - pos >= 7 and b_all[pos : pos + 7] == b"<think>":
                mt = _THINK_B.match(b_all, pos, b1)
                pos = mt.end() if mt else b1
            pos_loc = pos - b0
            arg_spans = [(m.start(1) - b0, m.end(1) - b0) for m in _ARGS_B.finditer(b_all, pos, b1)]
            if arg_spans:
                is_sc = valid_tok & (last_b >= pos_loc)
                s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                j = np.searchsorted(s_arr, last_b, side="right") - 1
                out[c_start:body_end][is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 1
            tok_off += n_t
        del b_all, _keep_ref
        return out

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, *, copy_win_lo: int = 0) -> np.ndarray:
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
        pa_tbl = self.pa_table
        pb_obj = self.pb_obj
        asst_spans = []

        for p in sh_positions:
            p = int(p)
            if p >= n_ids or (copy_win_lo > 0 and p >= c_hi):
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
                if c_start > q or (copy_win_lo > 0 and q < c_lo):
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
                if q >= c_start and not (copy_win_lo > 0 and q < c_lo):
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start and not (copy_win_lo > 0 and q < c_lo):
                    full_cat[c_start : q + 1] = 1

        if asst_spans:
            all_asst_ids = (
                ids_no_eos[asst_spans[0][0] : asst_spans[0][1]]
                if len(asst_spans) == 1
                else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
            )
            b_all, _keep_ref = _gather_raw_bytes(all_asst_ids, pa_tbl, pb_obj)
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

        w_lo = max(0, min(n_ids, int(copy_win_lo)))
        w_hi = min(n_ids, int(c_hi)) if copy_win_lo > 0 else n_ids
        sub_len = w_hi - w_lo
        if sub_len >= 2:
            sub_cat = full_cat[w_lo:w_hi]
            arg_pos = np.flatnonzero(sub_cat == 6)
            arg_pos = arg_pos[arg_pos >= 1]
            if len(arg_pos) > 0:
                ids64 = np.asarray(ids_no_eos[w_lo:w_hi], dtype=np.int64)
                canon_ids = self.canon_lut[ids64].astype(np.uint64)
                bg_canon = (canon_ids[:-1] << np.uint64(32)) | canon_ids[1:]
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

                first_q = np.full(U, sub_len + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)

                is_copy = first_q[inv_arg] < i_arg
                sub_cat[arg_pos[is_copy]] = 7

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(sub_len, dtype=bool)
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                sub_cat[src_tok_mask & (sub_cat == 0)] = 8
                sub_cat[src_tok_mask & (sub_cat == 3)] = 24

        return full_cat[c_lo:c_hi].copy()


class ExtraWindowStream:
    """Per-rank zero-GIL async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        use_shm_procs: bool = True,
        elide_dead_obs: bool = True,
        elide_keep_side: int = 518,
        elide_min_run: int = 1536,
        elide_k: int = 4,
        elide_max_occ: int = 2,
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
        self._max_queue = max(12, int(max_queue))
        self._use_shm_procs = bool(use_shm_procs)
        self.elide_dead_obs = bool(elide_dead_obs)
        self.elide_keep_side = max(0, int(elide_keep_side))
        self.elide_min_run = max(64, int(elide_min_run))
        self.elide_k = max(2, min(4, int(elide_k)))
        self.elide_max_occ = max(1, int(elide_max_occ))

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._tool_aliases = {}
        self._strip_tr_prefix = {}
        self._norm_sys_subs = set()
        self._prim_sys_body = ""

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_aliases = dict(info.get("tool_aliases", {}))
            self._strip_tr_prefix = dict(info.get("strip_tr_prefix", {}))
            self._norm_sys_subs = set(info.get("norm_sys_subs", ()))
            self._prim_sys_body = str(info.get("prim_sys_body", "") or "")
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
            self._strip_tr_prefix = dict(info.get("strip_tr_prefix", {}))
            self._norm_sys_subs = set(info.get("norm_sys_subs", ()))
            self._prim_sys_body = str(info.get("prim_sys_body", "") or "")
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
        self._rings = []
        self._shm_dir = None
        self._rr = 0
        self._final_shm_counts = (0, 0, 0)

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
                flags += "T"
            if sub in self._strip_tr_prefix:
                flags += "P"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def _pick_shm_parent(self) -> str:
        for d in ("/dev/shm", tempfile.gettempdir()):
            try:
                if os.path.isdir(d) and os.access(d, os.W_OK):
                    if shutil.disk_usage(d).free > (128 << 20):
                        return d
            except OSError:
                continue
        return tempfile.gettempdir()

    def _start_shm_workers(self, active_buckets: list) -> bool:
        if not self._use_shm_procs or self._target_T > _SHM_MAX_T:
            return False
        if not hasattr(self.ctok, "save") or not hasattr(self.tagger, "canon_lut"):
            return False
        n_act = len(active_buckets)
        slots_per_ring = max(12, (self._max_queue + n_act - 1) // n_act + 4)
        ring_bytes = _SHM_HEADER_BYTES + slots_per_ring * _SHM_SLOT_BYTES
        shm_dir = None
        try:
            shm_dir = tempfile.mkdtemp(prefix=f"nanotb_es_r{self.rank}_", dir=self._pick_shm_parent())
            tok_path = os.path.join(shm_dir, "tok.json")
            lut_path = os.path.join(shm_dir, "canon_lut.npy")
            self.ctok.save(tok_path)
            np.save(lut_path, np.asarray(self.tagger.canon_lut, dtype=np.int64))

            ring_paths = []
            for wid in range(n_act):
                rp = os.path.join(shm_dir, f"ring_{wid}.bin")
                with open(rp, "wb") as rf:
                    rf.truncate(ring_bytes)
                fd = os.open(rp, os.O_RDWR)
                try:
                    mm = mmap.mmap(fd, ring_bytes, access=mmap.ACCESS_WRITE)
                finally:
                    os.close(fd)
                hdr = np.ndarray((8,), dtype=np.uint64, buffer=mm, offset=0)
                hdr[:] = 0
                hdr[2] = int(self._target_T)
                hdr[7] = int(os.getpid())
                slot_views = []
                for s_i in range(slots_per_ring):
                    base = _SHM_HEADER_BYTES + s_i * _SHM_SLOT_BYTES
                    s_t = np.ndarray((1,), dtype=np.int64, buffer=mm, offset=base)
                    s_ids = np.ndarray((_SHM_MAX_T,), dtype=np.uint32, buffer=mm, offset=base + _SHM_IDS_OFF)
                    s_cats = np.ndarray((_SHM_MAX_T,), dtype=np.uint8, buffer=mm, offset=base + _SHM_CATS_OFF)
                    s_elig = np.ndarray((_SHM_MAX_T,), dtype=np.uint8, buffer=mm, offset=base + _SHM_ELIG_OFF)
                    slot_views.append((s_t, s_ids, s_cats, s_elig))
                self._rings.append({
                    "mm": mm,
                    "hdr": hdr,
                    "slots": slot_views,
                    "n_slots": slots_per_ring,
                })
                ring_paths.append(rp)

            meta = {
                "tok_path": tok_path,
                "lut_path": lut_path,
                "ring_paths": ring_paths,
                "n_slots": slots_per_ring,
                "ring_bytes": ring_bytes,
                "rank": self.rank,
                "world": self.world,
                "bos_id": self.bos_id,
                "eos_id": self.eos_id,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "subset_paths": self._subset_paths,
                "lang_sorted_subs": sorted(self._lang_sorted_subs),
                "strip_stub_subs": sorted(self._strip_stub_subs),
                "tool_aliases": self._tool_aliases,
                "strip_tr_prefix": self._strip_tr_prefix,
                "norm_sys_subs": sorted(self._norm_sys_subs),
                "prim_sys_body": self._prim_sys_body,
                "exclude_repos": sorted(self.exclude_repos),
                "buckets": active_buckets,
                "sh_id": getattr(self.tagger, "sh_id", None),
                "eh_id": getattr(self.tagger, "eh_id", None),
                "eot_id": getattr(self.tagger, "eot_id", None),
                "asst_ids": list(getattr(self.tagger, "asst_ids", ()) or ()),
                "user_ids": list(getattr(self.tagger, "user_ids", ()) or ()),
                "sys_ids": list(getattr(self.tagger, "sys_ids", ()) or ()),
                "elide_dead_obs": self.elide_dead_obs,
                "elide_keep_side": self.elide_keep_side,
                "elide_min_run": self.elide_min_run,
                "elide_k": self.elide_k,
                "elide_max_occ": self.elide_max_occ,
            }
            meta_path = os.path.join(shm_dir, "meta.json")
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta, mf)

            w_env = dict(os.environ)
            w_env["CUDA_VISIBLE_DEVICES"] = ""
            w_env["OMP_NUM_THREADS"] = "1"
            w_env["MKL_NUM_THREADS"] = "1"
            w_env["OPENBLAS_NUM_THREADS"] = "1"
            w_env["ARROW_NUM_THREADS"] = "1"
            w_env["TOKENIZERS_PARALLELISM"] = "false"
            w_env["PYTHONDONTWRITEBYTECODE"] = "1"

            script_path = os.path.abspath(__file__)
            for wid in range(n_act):
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-B", "-u", script_path, "--shm-worker", meta_path, str(wid)],
                    env=w_env,
                    stdin=subprocess.DEVNULL,
                    close_fds=True,
                )
                self._procs.append(proc)

            self._shm_dir = shm_dir
            atexit.register(self.stop)
            return True
        except Exception:
            self._cleanup_shm_only()
            if shm_dir and os.path.exists(shm_dir):
                shutil.rmtree(shm_dir, ignore_errors=True)
            return False

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        active_buckets = [sched for sched in buckets if sched]
        if not active_buckets:
            return False
        if self._start_shm_workers(active_buckets):
            return True
        for wid, sched in enumerate(active_buckets):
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
            if self._rings:
                for rg in self._rings:
                    rg["hdr"][2] = T
            else:
                with self._lock:
                    self._win_q.clear()

    @staticmethod
    def _splitmix64(x: int) -> int:
        z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def should_use_extra(self, batch_seq: int = -1, global_slot: int = 0, global_B: int = 1) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if batch_seq >= 0 and global_B > 1:
            B_tot = int(global_B)
            W = max(1, int(self.world))
            base = ((self.seed ^ 0xD1B54A32D192ED03) + int(batch_seq) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            h0 = self._splitmix64(base)
            h1 = self._splitmix64(base ^ 0x6A09E667F3BCC909)
            u_base = (h0 >> 11) * (1.0 / 9007199254740992.0)
            if B_tot >= W and (B_tot % W) == 0:
                n_loc = B_tot // W
                r_idx = int(global_slot) // n_loc
                j_idx = int(global_slot) % n_loc
                rot_r = ((h1 & 0xFFFFFFFF) * W) >> 32
                rot_j = ((h1 >> 32) * n_loc) >> 32
                k = ((j_idx + rot_j) % n_loc) * W + ((r_idx + rot_r) % W)
            else:
                rot = (h1 * B_tot) >> 64
                k = (int(global_slot) + rot) % B_tot
            return (k + u_base) < (p * B_tot)
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking lock-free pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        if self._rings:
            n_r = len(self._rings)
            start = self._rr
            self._rr = (start + 1) % n_r
            for off_r in range(n_r):
                rg = self._rings[(start + off_r) % n_r]
                hdr = rg["hdr"]
                slots = rg["slots"]
                n_s = rg["n_slots"]
                w_seq = int(hdr[0])
                r_seq = int(hdr[1])
                while r_seq < w_seq:
                    s_t, s_ids, s_cats, s_elig = slots[r_seq % n_s]
                    win_T = int(s_t[0])
                    if win_T == T:
                        ids_out = s_ids[:T].astype(np.int64)
                        cats_out = s_cats[:T].copy()
                        elig_out = s_elig[:T].astype(bool)
                        hdr[1] = r_seq + 1
                        self.wins_popped += 1
                        return (ids_out, cats_out, elig_out)
                    r_seq += 1
                    hdr[1] = r_seq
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

    def _read_shm_totals(self):
        if not self._rings:
            return self._final_shm_counts
        dr = sum(int(rg["hdr"][4]) for rg in self._rings)
        dk = sum(int(rg["hdr"][5]) for rg in self._rings)
        wp = sum(int(rg["hdr"][6]) for rg in self._rings)
        return (dr, dk, wp)

    def _cleanup_shm_only(self) -> None:
        if self._rings:
            self._final_shm_counts = self._read_shm_totals()
            for rg in self._rings:
                try:
                    rg["hdr"][3] = 1
                except Exception:
                    pass
        for p in self._procs:
            try:
                p.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    p.kill()
                    p.wait(timeout=1.0)
                except Exception:
                    pass
            except Exception:
                pass
        self._procs = []
        for rg in self._rings:
            try:
                rg["slots"].clear()
                del rg["hdr"]
                rg["mm"].close()
            except Exception:
                pass
        self._rings = []
        if self._shm_dir and os.path.exists(self._shm_dir):
            shutil.rmtree(self._shm_dir, ignore_errors=True)
        self._shm_dir = None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        if self._procs or self._rings or self._shm_dir:
            self._cleanup_shm_only()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        dr, dk, wp = self._read_shm_totals()
        return (
            f"read={self.docs_read + dr} kept={self.docs_kept + dk} "
            f"prod={self.wins_produced + wp} pop={self.wins_popped} miss={self.wins_missed}"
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
            try:
                out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi, copy_win_lo=0)
            except TypeError:
                out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        t_aliases = self._tool_aliases.get(sub)
        tr_pfx = self._strip_tr_prefix.get(sub, "")
        ns_body = self._prim_sys_body if sub in self._norm_sys_subs else ""
        task_counts = {}
        mod = self.world * stride_mult
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            task_counts.clear()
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
                h_task = _task_crc32(txt)
                if h_task != 0:
                    c_t = task_counts.get(h_task, 0)
                    if c_t >= 2:
                        continue
                    if len(task_counts) >= 65536:
                        task_counts.clear()
                    task_counts[h_task] = c_t + 1
                txt = _normalize_extra_text(
                    txt,
                    do_strip_stub=do_strip_stub,
                    tool_aliases=t_aliases,
                    tr_prefix=tr_pfx,
                    norm_sys_body=ns_body,
                )
                if len(txt) < 256:
                    continue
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

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                full_cats = self._tag_doc_slice(ids, 0, L)
                canon_lut = getattr(self.tagger, "canon_lut", None)
                if self.elide_dead_obs and canon_lut is not None:
                    ids, full_cats, _ = elide_dead_obs_doc(
                        ids,
                        full_cats,
                        canon_lut,
                        keep_side=self.elide_keep_side,
                        min_run=self.elide_min_run,
                        k=self.elide_k,
                        max_occ=self.elide_max_occ,
                        eos_id=self.eos_id,
                    )
                    L = len(ids)
                    if L < 64:
                        continue

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        c_low = full_cats & np.uint8(0x0F)
                        am = (c_low == 6) | (c_low == 7)
                        off = _pick_qmc_args_offset(am, L, T, phase, gamma=0.75)
                    w_ids = ids[off : off + T].copy()
                    w_cats = full_cats[off : off + T].copy()
                    if L > T and canon_lut is not None:
                        w_cats = retag_doc_copy_cats(w_ids, w_cats, canon_lut, eos_id=self.eos_id)
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(off, 2048, T // 4)
                        w_elig[:sf] = False
                    seam_m = (w_cats & np.uint8(0x20)) != 0
                    if np.any(seam_m):
                        w_elig[seam_m] = False
                    w_cats &= np.uint8(0x0F)
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = full_cats.copy()
                    elig_doc = np.ones(L, dtype=bool)
                    seam_m = (cats & np.uint8(0x20)) != 0
                    if np.any(seam_m):
                        elig_doc[seam_m] = False
                    cats &= np.uint8(0x0F)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = elig_doc
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


def _run_shm_worker_main(meta_path: str, wid: int) -> None:
    with open(meta_path, "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    ctok = _LiteCopyTikTok(meta["tok_path"])
    canon_lut = np.load(meta["lut_path"])
    tagger = _LiteToolArgsTagger(ctok.pb, ctok.pb_lens, canon_lut, meta)

    ring_path = meta["ring_paths"][wid]
    ring_bytes = int(meta["ring_bytes"])
    n_slots = int(meta["n_slots"])
    fd = os.open(ring_path, os.O_RDWR)
    try:
        mm = mmap.mmap(fd, ring_bytes, access=mmap.ACCESS_WRITE)
    finally:
        os.close(fd)

    hdr = np.ndarray((8,), dtype=np.uint64, buffer=mm, offset=0)
    parent_pid = int(hdr[7])
    slots = []
    for s_i in range(n_slots):
        base = _SHM_HEADER_BYTES + s_i * _SHM_SLOT_BYTES
        s_t = np.ndarray((1,), dtype=np.int64, buffer=mm, offset=base)
        s_ids = np.ndarray((_SHM_MAX_T,), dtype=np.uint32, buffer=mm, offset=base + _SHM_IDS_OFF)
        s_cats = np.ndarray((_SHM_MAX_T,), dtype=np.uint8, buffer=mm, offset=base + _SHM_CATS_OFF)
        s_elig = np.ndarray((_SHM_MAX_T,), dtype=np.uint8, buffer=mm, offset=base + _SHM_ELIG_OFF)
        slots.append((s_t, s_ids, s_cats, s_elig))

    rank = int(meta["rank"])
    world = max(1, int(meta["world"]))
    bos_id = int(meta["bos_id"])
    eos_id = int(meta["eos_id"])
    req_res1 = bool(meta["require_res1"])
    req_think = bool(meta["require_think"])
    req_tc = bool(meta["require_tool_call"])
    stride_cfg = max(1, int(meta["lang_sorted_stride"]))
    sub_paths = dict(meta["subset_paths"])
    lang_subs = set(meta["lang_sorted_subs"])
    strip_subs = set(meta["strip_stub_subs"])
    tool_aliases_map = dict(meta.get("tool_aliases") or {})
    strip_tr_map = dict(meta.get("strip_tr_prefix") or {})
    norm_sys_subs = set(meta.get("norm_sys_subs") or ())
    prim_sys_body = str(meta.get("prim_sys_body") or "")
    excl_repos = set(meta["exclude_repos"])
    sched = list(meta["buckets"][wid])
    elide_dead_obs = bool(meta.get("elide_dead_obs", True))
    elide_keep_side = max(0, int(meta.get("elide_keep_side", 518)))
    elide_min_run = max(64, int(meta.get("elide_min_run", 1536)))
    elide_k = max(2, min(4, int(meta.get("elide_k", 4))))
    elide_max_occ = max(1, int(meta.get("elide_max_occ", 2)))

    docs_read = 0
    docs_kept = 0
    wins_prod = 0

    def _should_stop() -> bool:
        return int(hdr[3]) != 0 or os.getppid() != parent_pid

    def _iter_sub(sub: str):
        nonlocal docs_read, docs_kept
        path = sub_paths[sub]
        stride_mult = stride_cfg if sub in lang_subs else 1
        do_strip = sub in strip_subs
        t_aliases = tool_aliases_map.get(sub)
        tr_pfx = strip_tr_map.get(sub, "")
        ns_body = prim_sys_body if sub in norm_sys_subs else ""
        task_counts = {}
        mod = world * stride_mult
        pass_idx = 0
        while not _should_stop():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            task_counts.clear()
            for raw in _open_gz_lines(path):
                if (line_idx & 63) == 0 and _should_stop():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                docs_read += 1
                hdr[4] = docs_read
                if not _fast_accept_raw_line(raw, req_res1, req_think, req_tc):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if req_res1 and obj.get("resolved") not in (1, True):
                    continue
                if excl_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in excl_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                h_task = _task_crc32(txt)
                if h_task != 0:
                    c_t = task_counts.get(h_task, 0)
                    if c_t >= 2:
                        continue
                    if len(task_counts) >= 65536:
                        task_counts.clear()
                    task_counts[h_task] = c_t + 1
                txt = _normalize_extra_text(
                    txt,
                    do_strip_stub=do_strip,
                    tool_aliases=t_aliases,
                    tr_prefix=tr_pfx,
                    norm_sys_body=ns_body,
                )
                if len(txt) < 256:
                    continue
                if req_think and "<think>" not in txt:
                    continue
                if req_tc and "<tool_call>" not in txt:
                    continue
                docs_kept += 1
                hdr[5] = docs_kept
                yield txt
            pass_idx += 1

    def _encode_one(txt: str) -> np.ndarray:
        ids = ctok.encode_to_numpy(txt)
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
        return ids.astype(np.int64, copy=False)

    def _tag_full_doc(ids: np.ndarray) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(n, dtype=np.uint8)
        if n_body > 0:
            out[:n_body] = tagger.tag_session_slice(ids[:n_body], 0, n_body, copy_win_lo=0)
        return out

    def _publish(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T_cur: int) -> bool:
        nonlocal wins_prod
        while not _should_stop():
            w_seq = int(hdr[0])
            r_seq = int(hdr[1])
            if (w_seq - r_seq) < (n_slots - 2):
                s_t, s_ids, s_cats, s_elig = slots[w_seq % n_slots]
                s_ids[:T_cur] = ids_1d
                s_cats[:T_cur] = cats_1d
                s_elig[:T_cur] = elig_1d
                s_t[0] = T_cur
                wins_prod += 1
                hdr[6] = wins_prod
                hdr[0] = w_seq + 1
                return True
            time.sleep(0.01)
        return False

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    open_bins = []
    max_open = 8
    pack_T = 0
    doc_seq = wid * 1000003

    def _new_open_bin(T_cur: int):
        return [
            np.full(T_cur, bos_id, dtype=np.uint32),
            np.zeros(T_cur, dtype=np.uint8),
            np.zeros(T_cur, dtype=np.uint8),
            0,
        ]

    try:
        while not _should_stop():
            if (int(hdr[0]) - int(hdr[1])) >= (n_slots - 2):
                time.sleep(0.01)
                continue
            T_cur = int(hdr[2])
            if T_cur <= 0 or T_cur > _SHM_MAX_T:
                time.sleep(0.01)
                continue
            if pack_T != T_cur:
                open_bins.clear()
                pack_T = T_cur

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            ids = _encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            full_cats = _tag_full_doc(ids)
            if elide_dead_obs:
                ids, full_cats, _ = elide_dead_obs_doc(
                    ids,
                    full_cats,
                    tagger.canon_lut,
                    keep_side=elide_keep_side,
                    min_run=elide_min_run,
                    k=elide_k,
                    max_occ=elide_max_occ,
                    eos_id=eos_id,
                )
                L = len(ids)
                if L < 64:
                    continue

            if L >= T_cur:
                if L == T_cur:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    c_low = full_cats & np.uint8(0x0F)
                    am = (c_low == 6) | (c_low == 7)
                    off = _pick_qmc_args_offset(am, L, T_cur, phase, gamma=0.75)
                w_ids = ids[off : off + T_cur].astype(np.uint32, copy=False)
                w_cats = full_cats[off : off + T_cur].copy()
                if L > T_cur:
                    w_cats = retag_doc_copy_cats(w_ids, w_cats, tagger.canon_lut, eos_id=eos_id)
                w_elig = np.ones(T_cur, dtype=np.uint8)
                if off > 0:
                    sf = min(off, 2048, T_cur // 4)
                    w_elig[:sf] = 0
                seam_m = (w_cats & np.uint8(0x20)) != 0
                if np.any(seam_m):
                    w_elig[seam_m] = 0
                w_cats &= np.uint8(0x0F)
                if not _publish(w_ids, w_cats, w_elig, T_cur):
                    break
            else:
                cats = full_cats.copy()
                elig_doc = np.ones(L, dtype=np.uint8)
                seam_m = (cats & np.uint8(0x20)) != 0
                if np.any(seam_m):
                    elig_doc[seam_m] = 0
                cats &= np.uint8(0x0F)
                best_i = -1
                best_after = -1
                for bi, b in enumerate(open_bins):
                    after = b[3] + L
                    if after <= T_cur and after > best_after:
                        best_after = after
                        best_i = bi
                if best_i >= 0:
                    b = open_bins[best_i]
                elif len(open_bins) < max_open:
                    b = _new_open_bin(T_cur)
                    open_bins.append(b)
                    best_i = len(open_bins) - 1
                else:
                    # Flush the fullest open bin and replace it with a fresh bin
                    full_i = max(range(len(open_bins)), key=lambda idx: open_bins[idx][3])
                    fb = open_bins.pop(full_i)
                    _pad_tail_2048(fb[0], fb[3], T_cur, eos_id, bos_id)
                    if not _publish(fb[0], fb[1], fb[2], T_cur):
                        break
                    b = _new_open_bin(T_cur)
                    open_bins.append(b)
                    best_i = len(open_bins) - 1
                p0 = b[3]
                b[0][p0 : p0 + L] = ids
                b[1][p0 : p0 + L] = cats
                b[2][p0 : p0 + L] = elig_doc
                b[3] = p0 + L
                if b[3] >= T_cur - 256:
                    fb = open_bins.pop(best_i)
                    _pad_tail_2048(fb[0], fb[3], T_cur, eos_id, bos_id)
                    if not _publish(fb[0], fb[1], fb[2], T_cur):
                        break
    finally:
        slots.clear()
        del hdr
        mm.close()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--shm-worker":
        _run_shm_worker_main(sys.argv[2], int(sys.argv[3]))
        sys.exit(0)
