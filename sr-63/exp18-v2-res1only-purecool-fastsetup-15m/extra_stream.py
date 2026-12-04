"""Zero-stall Off-GIL OS-subprocess `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention in `train.py`: dedicated OS worker subprocesses (`subprocess.Popen`, zero `import torch` /
  zero `fork`-after-CUDA hazard) run `gzip + json + tiktoken + 9-category slice tagging` in separate Python GILs and
  stream compact binary `(ids_i32, cats_u8, elig_u8)` frames over OS pipes with natural kernel backpressure.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import base64
import gzip
import io
import json
import os
import re
import select
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import deque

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


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = None) -> None:
    """Pad `[pos, T)` with `bos_id` and stride-2048 `eos_id` boundaries (matching `train.py:_pad_tail_2048`)."""
    if pos < T:
        if bos_id is not None:
            ids[pos:T] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + (_PAD_STRIDE - 1) : T : _PAD_STRIDE] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib or 2 MiB C zlib streaming."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    # 2 MiB C zlib.decompressobj avoids pyarrow GPFS import (~2.5s + ~200MB RSS/worker) while staying C-speed.
    with open(path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        carry = b""
        while True:
            raw_c = fp.read(2 * 1024 * 1024)
            if not raw_c:
                tail = dec.flush()
                if tail:
                    carry += tail
                if carry:
                    for ln in carry.splitlines(keepends=True):
                        yield ln
                break
            buf_in = raw_c
            while buf_in:
                out = dec.decompress(buf_in)
                if out:
                    data = carry + out
                    last_nl = data.rfind(b"\n")
                    if last_nl >= 0:
                        for ln in data[: last_nl + 1].splitlines(keepends=True):
                            yield ln
                        carry = data[last_nl + 1 :]
                    else:
                        carry = data
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf_in = rem
                else:
                    buf_in = b""


def retag_window_causal(
    w_ids: np.ndarray,
    w_cats: np.ndarray,
    canon_lut: np.ndarray,
    *,
    preserve_src_origin: bool = False,
) -> np.ndarray:
    """Exact O(W log U) window-causal recomputation of categories `(6 vs 7)` and hindsight `8`.

    Uses `0x10`-bit `think_dead` origin encoding (`24 = 8 | 0x10`, `8 = tool_dead`-origin `cat 8`) so
    cropped windows restore exact pre-copy role tags (`7 -> 6`, `8 -> 0`, `24 -> 3`) without regex,
    and preserves any `0x20` elision-seam marker bits.
    """
    n = len(w_ids)
    out = np.asarray(w_cats, dtype=np.uint8).copy()
    if n < 2:
        if not preserve_src_origin:
            out &= np.uint8(0x2F)
        return out

    seam_bits = out & np.uint8(0x20)
    base = out & np.uint8(0x1F)
    base[base == 7] = 6
    base[base == 8] = 0
    base[base == 24] = 3
    base &= np.uint8(0x0F)

    arg_pos = np.flatnonzero(base == 6)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) > 0:
        ids64 = np.asarray(w_ids, dtype=np.int64)
        canon_ids = canon_lut[ids64].astype(np.uint64)
        bg_canon = (canon_ids[:-1] << np.uint64(16)) | canon_ids[1:]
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
        if preserve_src_origin:
            base[src_tok_mask & (base == 0)] = 8
            base[src_tok_mask & (base == 3)] = 24
        else:
            base[src_tok_mask & ((base == 0) | (base == 3))] = 8

    return base | seam_bits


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
    nl_tok_mask: np.ndarray = None,
):
    """Band-safe (`W=1024`) rare k-gram dead `<tool_response>` observation elision.

    Only elides contiguous runs of length `>= min_run` inside dead role-0 (`tool_response`) turns,
    protecting `keep_side` (`>=518`) verbatim tokens around EVERY non-dead role boundary AND around
    EVERY rare canonicalized `k`-gram (`k=4, occ<=2`) antecedent of `<tool_args>`.
    Marks each post-cut seam token with bit `0x20` in `cats` (so `elig_tgt[seam]=False`) and
    recomputes exact `6/7/8` (preserving `0x10` bit) when any tokens are elided.
    Returns `(new_ids, new_cats, n_elided)`.
    """
    n = len(ids)
    if n < min_run + 2 * keep_side + 16:
        return ids, cats, 0

    cats_u8 = np.asarray(cats, dtype=np.uint8)
    # Role-0 dead observations (includes tool_dead-origin cat 8, excludes think_dead 3 & 24, user 2, sys 1, asst 4..7)
    is_tool_dead = ((cats_u8 & np.uint8(0x0F)) == 0) | ((cats_u8 & np.uint8(0x1F)) == 8)
    if int(is_tool_dead.sum()) < min_run + 2 * keep_side:
        return ids, cats, 0

    prot = ~is_tool_dead
    prot[0] = True
    prot[-1] = True

    # Protect rare canonicalized k-gram antecedents of `<tool_args>` (`cat 6` or `cat 7`)
    c_low = cats_u8 & np.uint8(0x0F)
    arg_pos = np.flatnonzero((c_low == 6) | (c_low == 7))
    k_i = max(2, min(4, int(k)))
    arg_pos = arg_pos[arg_pos >= (k_i - 1)]
    if len(arg_pos) > 0 and n >= k_i:
        ids64 = np.asarray(ids, dtype=np.int64)
        cn = canon_lut[ids64].astype(np.uint64)
        if k_i == 4:
            kg = (cn[:-3] << np.uint64(48)) | (cn[1:-2] << np.uint64(32)) | (cn[2:-1] << np.uint64(16)) | cn[3:]
        elif k_i == 3:
            kg = (cn[:-2] << np.uint64(32)) | (cn[1:-1] << np.uint64(16)) | cn[2:]
        else:
            kg = (cn[:-1] << np.uint64(16)) | cn[1:]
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

    # Find contiguous True runs in `elid` of length >= min_run
    pad = np.empty(n + 2, dtype=np.int8)
    pad[0] = 0
    pad[1:-1] = elid
    pad[-1] = 0
    diff = np.diff(pad)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    cuts = []
    for a, b in zip(starts.tolist(), ends.tolist()):
        if b - a < min_run:
            continue
        if nl_tok_mask is not None:
            # Shrink cut inward slightly to newline-ending token boundaries when available within 96 tokens
            a_lim = min(b - min_run, a + 96)
            while a < a_lim and not bool(nl_tok_mask[int(ids[a - 1])]):
                a += 1
            b_lim = max(a + min_run, b - 96)
            while b > b_lim and not bool(nl_tok_mask[int(ids[b - 1])]):
                b -= 1
            if b - a < min_run:
                continue
        cuts.append((a, b))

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

    # Recompute exact 6/7/8 on the elided doc (excluding trailing EOS if present) preserving 0x10 & 0x20 bits
    new_cats = retag_window_causal(new_ids, new_cats, canon_lut, preserve_src_origin=True)
    return new_ids, new_cats, int(n - len(new_ids))


def select_weyl_qmc_offset(
    arg_prefix: np.ndarray,
    n: int,
    T: int,
    warm: int,
    u_qmc: float,
    *,
    p_head: float = 0.20,
    unif_alpha: float = 0.15,
) -> int:
    """`<tool_args>`-density Weyl QMC crop offset with Turn-0 head floor (`p_head=0.20`)."""
    if n <= T:
        return 0
    if u_qmc < p_head:
        return 0
    u_adj = (u_qmc - p_head) / max(1e-9, 1.0 - p_head)
    stride = max(256, T // 16)
    max_lo = n - T
    if max_lo <= stride:
        starts = np.array([0, max_lo], dtype=np.int64)
    else:
        s0 = np.arange(0, max_lo, stride, dtype=np.int64)
        starts = np.empty(len(s0) + 1, dtype=np.int64)
        starts[:-1] = s0
        starts[-1] = max_lo
    sfs = np.where(starts == 0, 0, np.minimum(warm, starts))
    cnts = arg_prefix[starts + T] - arg_prefix[starts + sfs]
    mean_c = max(1.0, float(cnts.mean()))
    w = cnts.astype(np.float64) + float(unif_alpha) * mean_c
    cdf = np.cumsum(w)
    tot = float(cdf[-1])
    if tot <= 0.0:
        return int(u_adj * max_lo)
    idx = int(np.searchsorted(cdf, u_adj * tot, side="right"))
    if idx >= len(starts):
        idx = len(starts) - 1
    return int(starts[idx])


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

    sub_names = sorted(os.listdir(extra_dir))
    cands = []
    if len(sub_names) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(8, len(sub_names))) as ex:
            for item in ex.map(_probe_one_sub, sub_names):
                if item is not None:
                    cands.append(item)
    else:
        for sub in sub_names:
            item = _probe_one_sub(sub)
            if item is not None:
                cands.append(item)

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        # `_strip_trailing_empty_args_turn` cleanly removes terminal empty-arg stubs online -> do not double-penalize yield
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


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            return b""
        L = len(chunk)
        mv[got : got + L] = chunk
        got += L
    return bytes(buf)


def _serialize_worker_cfg(
    ctok,
    tagger,
    *,
    subset_paths: dict,
    sched: list,
    lang_sorted_subs: set,
    strip_stub_subs: set,
    exclude_repos: set,
    rank: int,
    world: int,
    wid: int,
    require_res1: bool,
    require_think: bool,
    require_tool_call: bool,
    lang_sorted_stride: int,
    target_T: int,
    ctx_warmup: int = 2048,
    weyl_qmc_win: bool = True,
    scorer_bos_crop: bool = False,
    win_causal_tag: bool = True,
    elide_dead_obs: bool = False,
    elide_keep_side: int = 518,
    elide_min_run: int = 1536,
    elide_k: int = 4,
    elide_max_occ: int = 2,
    elide_line_align: bool = True,
    parent_pid: int = 0,
) -> bytes:
    n_merge = (max(ctok.mergeable_ranks.values()) + 1) if ctok.mergeable_ranks else 0
    tokens_b64 = [None] * n_merge
    for b_seq, idx in ctok.mergeable_ranks.items():
        tokens_b64[idx] = base64.b64encode(b_seq).decode("ascii")
    canon_arr = np.asarray(tagger.canon_lut, dtype=np.int64)
    payload = {
        "tok": {
            "pat_str": ctok.pat_str,
            "tokens_b64": tokens_b64,
            "special_tokens": {str(k): int(v) for k, v in ctok.special_tokens.items()},
            "system_bodies": {str(k): int(v) for k, v in getattr(ctok, "system_bodies", {}).items()},
            "vocab_size": int(ctok.vocab_size),
            "bos_id": int(ctok.bos_id),
            "eos_id": int(ctok.eos_id),
        },
        "tag": {
            "enabled": bool(tagger.enabled),
            "sh_id": None if tagger.sh_id is None else int(tagger.sh_id),
            "eh_id": None if tagger.eh_id is None else int(tagger.eh_id),
            "eot_id": None if tagger.eot_id is None else int(tagger.eot_id),
            "asst_ids": [int(x) for x in tagger.asst_ids],
            "user_ids": [int(x) for x in tagger.user_ids],
            "sys_ids": [int(x) for x in tagger.sys_ids],
            "canon_lut_b64": base64.b64encode(canon_arr.tobytes()).decode("ascii"),
        },
        "subset_paths": dict(subset_paths),
        "sched": list(sched),
        "lang_sorted_subs": sorted(lang_sorted_subs),
        "strip_stub_subs": sorted(strip_stub_subs),
        "exclude_repos": sorted(exclude_repos),
        "rank": int(rank),
        "world": int(world),
        "wid": int(wid),
        "require_res1": bool(require_res1),
        "require_think": bool(require_think),
        "require_tool_call": bool(require_tool_call),
        "lang_sorted_stride": int(lang_sorted_stride),
        "target_T": int(target_T),
        "ctx_warmup": int(ctx_warmup),
        "weyl_qmc_win": bool(weyl_qmc_win),
        "scorer_bos_crop": bool(scorer_bos_crop),
        "win_causal_tag": bool(win_causal_tag),
        "elide_dead_obs": bool(elide_dead_obs),
        "elide_keep_side": int(elide_keep_side),
        "elide_min_run": int(elide_min_run),
        "elide_k": int(elide_k),
        "elide_max_occ": int(elide_max_occ),
        "elide_line_align": bool(elide_line_align),
        "parent_pid": int(parent_pid),
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


class _StandaloneWorkerTokTagger:
    """Torch-free, bit-exact `CopyTikTok` + `ToolArgsTokenTagger` replica for Off-GIL OS worker subprocesses."""

    def __init__(self, tok_cfg: dict, tag_cfg: dict):
        import tiktoken

        mergeable_ranks = {}
        for idx, b64 in enumerate(tok_cfg["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.special_tokens = {str(k): int(v) for k, v in tok_cfg["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in tok_cfg.get("system_bodies", {}).items()}
        self.vocab_size = int(tok_cfg["vocab_size"])
        self.bos_id = int(tok_cfg["bos_id"])
        self.eos_id = int(tok_cfg["eos_id"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=tok_cfg["pat_str"],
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
        self.nl_tok_mask = np.array([b.endswith(b"\n") for b in pb], dtype=bool)
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")

        self.enabled = bool(tag_cfg["enabled"])
        self.sh_id = tag_cfg["sh_id"]
        self.eh_id = tag_cfg["eh_id"]
        self.eot_id = tag_cfg["eot_id"]
        self.asst_ids = list(tag_cfg["asst_ids"])
        self.user_ids = list(tag_cfg["user_ids"])
        self.sys_ids = list(tag_cfg["sys_ids"])
        self.canon_lut = np.frombuffer(
            base64.b64decode(tag_cfg["canon_lut_b64"]), dtype=np.int64
        ).copy()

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

    def encode_one(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if prefix:
            ids = np.empty(len(prefix) + len(tail), dtype=np.int64)
            ids[: len(prefix)] = prefix
            ids[len(prefix) :] = tail
        else:
            ids = tail.astype(np.int64, copy=False)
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
            canon_ids = self.canon_lut[ids64].astype(np.uint64)
            bg_canon = (canon_ids[:-1] << np.uint64(16)) | canon_ids[1:]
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
            cat_slice[src_tok_mask & (cat_slice == 0)] = 8
            cat_slice[src_tok_mask & (cat_slice == 3)] = 24

        return full_cat[c_lo:c_hi].copy()

    def tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tag_session_slice(ids[:n_body], lo, c_hi)
        return out


def _worker_main() -> None:
    in_buf = sys.stdin.buffer
    out_buf = sys.stdout.buffer
    in_fd = in_buf.fileno()

    hdr = _read_exact(in_buf, 4)
    if len(hdr) < 4:
        return
    (cfg_len,) = struct.unpack("<I", hdr)
    raw_cfg = _read_exact(in_buf, cfg_len)
    if len(raw_cfg) < cfg_len:
        return
    cfg = json.loads(raw_cfg.decode("utf-8"))

    tt = _StandaloneWorkerTokTagger(cfg["tok"], cfg["tag"])
    subset_paths = cfg["subset_paths"]
    sched = cfg["sched"]
    if not sched:
        return
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    exclude_repos = set(cfg["exclude_repos"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    wid = int(cfg["wid"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    target_T = int(cfg["target_T"])
    ctx_warmup = max(0, int(cfg.get("ctx_warmup", 2048)))
    weyl_qmc_win = bool(cfg.get("weyl_qmc_win", True))
    scorer_bos_crop = bool(cfg.get("scorer_bos_crop", False))
    win_causal_tag = bool(cfg.get("win_causal_tag", True))
    elide_dead_obs = bool(cfg.get("elide_dead_obs", False))
    elide_keep_side = max(0, int(cfg.get("elide_keep_side", 518)))
    elide_min_run = max(64, int(cfg.get("elide_min_run", 1536)))
    elide_k = max(2, min(4, int(cfg.get("elide_k", 4))))
    elide_max_occ = max(1, int(cfg.get("elide_max_occ", 2)))
    elide_line_align = bool(cfg.get("elide_line_align", True))
    parent_pid = int(cfg.get("parent_pid", 0))

    read_delta = 0
    kept_delta = 0
    stopped = False

    def _poll_commands() -> bool:
        nonlocal target_T, stopped
        if parent_pid > 0 and os.getppid() != parent_pid:
            stopped = True
            return False
        while True:
            r, _, _ = select.select([in_fd], [], [], 0.0)
            if not r:
                return True
            cmd = os.read(in_fd, 4)
            if not cmd or len(cmd) < 4:
                stopped = True
                return False
            (val,) = struct.unpack("<i", cmd)
            if val <= 0:
                stopped = True
                return False
            target_T = int(val)

    def _iter_sub(sub: str):
        nonlocal read_delta, kept_delta
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not stopped:
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if stopped:
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                read_delta += 1
                if (read_delta & 31) == 0 and not _poll_commands():
                    return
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
                kept_delta += 1
                yield txt
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    pack_ids = None
    pack_cats = None
    pack_elig = None
    pack_pos = 0
    pack_T = 0
    doc_seq = wid * 1000003

    def _reset_pack(T: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
        pack_ids = np.full(T, tt.bos_id, dtype=np.int64)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=np.uint8)
        pack_pos = 0
        pack_T = T

    def _send_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_u8: np.ndarray) -> bool:
        nonlocal read_delta, kept_delta
        T_w = len(ids_1d)
        ids_i32 = np.ascontiguousarray(ids_1d, dtype=np.int32)
        cats_c = np.ascontiguousarray(cats_1d, dtype=np.uint8)
        elig_c = np.ascontiguousarray(elig_u8, dtype=np.uint8)
        pkt_hdr = struct.pack("<iii", T_w, int(read_delta), int(kept_delta))
        read_delta = 0
        kept_delta = 0
        try:
            out_buf.write(pkt_hdr)
            out_buf.write(ids_i32.tobytes())
            out_buf.write(cats_c.tobytes())
            out_buf.write(elig_c.tobytes())
            out_buf.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    try:
        while not stopped:
            if not _poll_commands():
                break
            T = int(target_T)
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            if not _poll_commands():
                break
            T = int(target_T)
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

            ids = tt.encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            full_cats = tt.tag_doc_slice(ids, 0, L)
            if elide_dead_obs:
                ids, full_cats, _ = elide_dead_obs_doc(
                    ids,
                    full_cats,
                    tt.canon_lut,
                    keep_side=elide_keep_side,
                    min_run=elide_min_run,
                    k=elide_k,
                    max_occ=elide_max_occ,
                    nl_tok_mask=tt.nl_tok_mask if elide_line_align else None,
                )
                L = len(ids)
                if L < 64:
                    continue

            if L >= T:
                warm = min(ctx_warmup, T // 4)
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    if weyl_qmc_win:
                        c_low = full_cats & np.uint8(0x0F)
                        is_arg = (c_low == 6) | (c_low == 7)
                        arg_ps = np.empty(L + 1, dtype=np.int32)
                        arg_ps[0] = 0
                        np.cumsum(is_arg, dtype=np.int32, out=arg_ps[1:])
                        off = select_weyl_qmc_offset(arg_ps, L, T, warm, phase)
                    else:
                        off = int(phase * (L - T))

                if off > 0 and scorer_bos_crop:
                    w_ids = np.empty(T, dtype=np.int64)
                    w_ids[0] = tt.bos_id
                    w_ids[1:] = ids[off : off + T - 1]
                    w_cats = np.zeros(T, dtype=np.uint8)
                    w_cats[1:] = full_cats[off : off + T - 1]
                    if win_causal_tag:
                        w_cats[1:] = retag_window_causal(w_ids[1:], w_cats[1:], tt.canon_lut)
                    w_elig = np.ones(T, dtype=np.uint8)
                    sf = min(warm, off)
                    w_elig[: max(2, sf + 1)] = 0
                else:
                    w_ids = ids[off : off + T].copy()
                    w_cats = full_cats[off : off + T].copy()
                    if win_causal_tag and (off > 0 or off + T < L):
                        w_cats = retag_window_causal(w_ids, w_cats, tt.canon_lut)
                    w_elig = np.ones(T, dtype=np.uint8)
                    if off > 0:
                        sf = min(warm, off)
                        w_elig[:sf] = 0

                seam_m = (w_cats & np.uint8(0x20)) != 0
                if np.any(seam_m):
                    w_elig[seam_m] = 0
                w_cats &= np.uint8(0x0F)
                if not _send_window(w_ids, w_cats, w_elig):
                    break
            else:
                cats = full_cats.copy()
                elig_doc = np.ones(L, dtype=np.uint8)
                seam_m = (cats & np.uint8(0x20)) != 0
                if np.any(seam_m):
                    elig_doc[seam_m] = 0
                cats &= np.uint8(0x0F)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, tt.eos_id, tt.bos_id)
                    if not _send_window(pack_ids, pack_cats, pack_elig):
                        break
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = elig_doc
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, tt.eos_id, tt.bos_id)
                    if not _send_window(pack_ids, pack_cats, pack_elig):
                        break
                    _reset_pack(T)
    except BaseException:
        return


class ExtraWindowStream:
    """Per-rank non-blocking Off-GIL feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        ctx_warmup: int = 2048,
        weyl_qmc_win: bool = True,
        scorer_bos_crop: bool = False,
        win_causal_tag: bool = True,
        elide_dead_obs: bool = False,
        elide_keep_side: int = 518,
        elide_min_run: int = 1536,
        elide_k: int = 4,
        elide_max_occ: int = 2,
        elide_line_align: bool = True,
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
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.weyl_qmc_win = bool(weyl_qmc_win)
        self.scorer_bos_crop = bool(scorer_bos_crop)
        self.win_causal_tag = bool(win_causal_tag)
        self.elide_dead_obs = bool(elide_dead_obs)
        self.elide_keep_side = max(0, int(elide_keep_side))
        self.elide_min_run = max(64, int(elide_min_run))
        self.elide_k = max(2, min(4, int(elide_k)))
        self.elide_max_occ = max(1, int(elide_max_occ))
        self.elide_line_align = bool(elide_line_align)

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
        self._procs = []
        self._threads = []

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

    def _can_use_subproc(self) -> bool:
        return (
            hasattr(self.ctok, "mergeable_ranks")
            and hasattr(self.ctok, "pat_str")
            and hasattr(self.tagger, "canon_lut")
        )

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._can_use_subproc():
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["RAYON_NUM_THREADS"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            script_path = os.path.abspath(__file__)
            for wid, sched in enumerate(buckets):
                if not sched:
                    continue
                cfg_bytes = _serialize_worker_cfg(
                    self.ctok,
                    self.tagger,
                    subset_paths=self._subset_paths,
                    sched=sched,
                    lang_sorted_subs=self._lang_sorted_subs,
                    strip_stub_subs=self._strip_stub_subs,
                    exclude_repos=self.exclude_repos,
                    rank=self.rank,
                    world=self.world,
                    wid=wid,
                    require_res1=self.require_res1,
                    require_think=self.require_think,
                    require_tool_call=self.require_tool_call,
                    lang_sorted_stride=self.lang_sorted_stride,
                    target_T=self._target_T,
                    ctx_warmup=self.ctx_warmup,
                    weyl_qmc_win=self.weyl_qmc_win,
                    scorer_bos_crop=self.scorer_bos_crop,
                    win_causal_tag=self.win_causal_tag,
                    elide_dead_obs=self.elide_dead_obs,
                    elide_keep_side=self.elide_keep_side,
                    elide_min_run=self.elide_min_run,
                    elide_k=self.elide_k,
                    elide_max_occ=self.elide_max_occ,
                    elide_line_align=self.elide_line_align,
                    parent_pid=os.getpid(),
                )
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-u", script_path, "--worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                    env=env,
                )
                proc.stdin.write(cfg_bytes)
                proc.stdin.flush()
                self._procs.append(proc)
                t = threading.Thread(
                    target=self._pipe_reader_loop,
                    args=(proc,),
                    name=f"extra_ipc_r{self.rank}_w{wid}",
                    daemon=True,
                )
                t.start()
                self._threads.append(t)
            return True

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

    def _pipe_reader_loop(self, proc: subprocess.Popen) -> None:
        out_s = proc.stdout
        if out_s is None:
            return
        max_fill = self._win_q.maxlen - 2
        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= max_fill:
                    time.sleep(0.02)
                    continue
                hdr = _read_exact(out_s, 12)
                if len(hdr) < 12:
                    break
                T_w, d_read, d_kept = struct.unpack("<iii", hdr)
                if T_w <= 0 or T_w > 262144:
                    break
                n_bytes = T_w * 6
                body = _read_exact(out_s, n_bytes)
                if len(body) < n_bytes:
                    break
                b_ids = T_w * 4
                ids_1d = np.frombuffer(body, dtype=np.int32, count=T_w, offset=0).astype(np.int64)
                cats_1d = np.frombuffer(body, dtype=np.uint8, count=T_w, offset=b_ids).copy()
                elig_1d = np.frombuffer(body, dtype=np.uint8, count=T_w, offset=b_ids + T_w).astype(bool)
                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                    if T_w == self._target_T:
                        self._win_q.append((ids_1d, cats_1d, elig_1d))
                        self.wins_produced += 1
        except BaseException:
            return

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            cmd = struct.pack("<i", T)
            for p in self._procs:
                try:
                    if p.stdin is not None and p.poll() is None:
                        p.stdin.write(cmd)
                        p.stdin.flush()
                except Exception:
                    pass
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self, draw_idx: int = None) -> bool:
        """Rank-synchronized SplitMix64 coin when `draw_idx` is supplied (eliminates 8-rank KVLO stragglers)."""
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if draw_idx is None:
            return float(self._rng.random()) < p
        z = (
            ((int(self.seed) & 0xFFFFFFFFFFFFFFFF) + 0x9E3779B97F4A7C15)
            ^ ((int(draw_idx) + 1) * 0xBF58476D1CE4E5B9)
        ) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        u = ((z ^ (z >> 31)) >> 11) * (1.0 / float(1 << 53))
        return u < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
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
        stop_cmd = struct.pack("<i", -1)
        for p in self._procs:
            try:
                if p.stdin is not None:
                    try:
                        p.stdin.write(stop_cmd)
                        p.stdin.flush()
                    except Exception:
                        pass
                    p.stdin.close()
            except Exception:
                pass
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
                    p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self._procs = []
        for t in self._threads:
            t.join(timeout=1.5)
        self._threads = []

    def stats_str(self) -> str:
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
                nl_mask = getattr(self.tagger, "nl_tok_mask", None)
                if self.elide_dead_obs and canon_lut is not None:
                    ids, full_cats, _ = elide_dead_obs_doc(
                        ids,
                        full_cats,
                        canon_lut,
                        keep_side=self.elide_keep_side,
                        min_run=self.elide_min_run,
                        k=self.elide_k,
                        max_occ=self.elide_max_occ,
                        nl_tok_mask=nl_mask if self.elide_line_align else None,
                    )
                    L = len(ids)
                    if L < 64:
                        continue

                if L >= T:
                    warm = min(self.ctx_warmup, T // 4)
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        if self.weyl_qmc_win:
                            c_low = full_cats & np.uint8(0x0F)
                            is_arg = (c_low == 6) | (c_low == 7)
                            arg_ps = np.empty(L + 1, dtype=np.int32)
                            arg_ps[0] = 0
                            np.cumsum(is_arg, dtype=np.int32, out=arg_ps[1:])
                            off = select_weyl_qmc_offset(arg_ps, L, T, warm, phase)
                        else:
                            off = int(phase * (L - T))

                    if off > 0 and self.scorer_bos_crop:
                        w_ids = np.empty(T, dtype=np.int64)
                        w_ids[0] = self.bos_id
                        w_ids[1:] = ids[off : off + T - 1]
                        w_cats = np.zeros(T, dtype=np.uint8)
                        w_cats[1:] = full_cats[off : off + T - 1]
                        if self.win_causal_tag and canon_lut is not None:
                            w_cats[1:] = retag_window_causal(w_ids[1:], w_cats[1:], canon_lut)
                        w_elig = np.ones(T, dtype=bool)
                        sf = min(warm, off)
                        w_elig[: max(2, sf + 1)] = False
                    else:
                        w_ids = ids[off : off + T].copy()
                        w_cats = full_cats[off : off + T].copy()
                        if self.win_causal_tag and canon_lut is not None and (off > 0 or off + T < L):
                            w_cats = retag_window_causal(w_ids, w_cats, canon_lut)
                        w_elig = np.ones(T, dtype=bool)
                        if off > 0:
                            sf = min(warm, off)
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
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id, self.bos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = elig_doc
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id, self.bos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()
