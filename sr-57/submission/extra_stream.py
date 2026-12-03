"""Zero-GIL standalone-subprocess `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU / Python GIL stall: standalone lightweight OS worker processes (`python3 -u extra_stream.py --extra-worker`,
  with zero `torch` / `train.py` / CUDA import) run C++ `pyarrow` / `gzip -dc` decompression + `tiktoken` BPE +
  vectorized `pb_obj` byte-join 9-category tagging off the training rank's GIL, streaming framed binary windows over
  OS pipes with kernel backpressure; `try_pop_window(T)` is strictly non-blocking.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import gzip
import io
import json
import os
import pickle
import re
import shutil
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

_GZIP_BIN = shutil.which("pigz") or shutil.which("gzip")

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_PIPE_MAGIC = 0x45585731
_HDR_STRUCT = struct.Struct("<II")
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
_BOS_STR = "<|begin_of_text|>"
_EOT_STR = "<|eot_id|>"


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Match `train.py:_pad_tail_2048` so trailing pad never creates thousands of 1-token `<eos>` varlen docs."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def _read_exact(stream, mv: memoryview) -> bool:
    n = len(mv)
    off = 0
    while off < n:
        got = stream.readinto(mv[off:])
        if not got:
            return False
        off += got
    return True


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib or external `gzip -dc` pipe when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip", buffer_size=8 * 1024 * 1024) as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    if _GZIP_BIN:
        proc = None
        try:
            proc = subprocess.Popen(
                [_GZIP_BIN, "-dc", path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=4 * 1024 * 1024,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                yield line
            return
        except Exception:
            pass
        finally:
            if proc is not None:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass
                try:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=1.0)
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


def _match_role_ids(ids: np.ndarray, p: int, role_ids: list, eh_id: int) -> bool:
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


def _tag_session_slice_fast(
    ids_no_eos: np.ndarray,
    c_lo: int,
    c_hi: int,
    *,
    enabled: bool,
    pb_obj: np.ndarray,
    pb_lens: np.ndarray,
    canon_lut: np.ndarray,
    sh_id,
    eh_id,
    eot_id,
    asst_ids: list,
    user_ids: list,
    sys_ids: list,
) -> np.ndarray:
    """Bit-exact 9-category tagger matching `ToolArgsTokenTagger.tag_session_slice` with C-level `pb_obj` gather."""
    out_len = max(0, c_hi - c_lo)
    if out_len == 0:
        return np.zeros(0, dtype=np.uint8)
    n_ids = len(ids_no_eos)
    if not enabled or n_ids == 0:
        return np.full(out_len, 6, dtype=np.uint8)

    sh_positions = np.flatnonzero(ids_no_eos == sh_id)
    eots = np.flatnonzero(ids_no_eos == eot_id)
    if len(sh_positions) == 0:
        return np.full(out_len, 6, dtype=np.uint8)

    full_len = max(n_ids, c_hi)
    full_cat = np.zeros(full_len, dtype=np.uint8)
    eot_ptr = 0

    for p in sh_positions:
        p = int(p)
        if p >= n_ids:
            break
        if _match_role_ids(ids_no_eos, p, asst_ids, eh_id):
            c_start = p + 2 + len(asst_ids)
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
                b_raw = b"".join(pb_obj[body_ids].tolist())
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

        elif _match_role_ids(ids_no_eos, p, user_ids, eh_id):
            c_start = p + 2 + len(user_ids)
            while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                eot_ptr += 1
            q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
            if q >= c_start:
                full_cat[c_start : q + 1] = 2

        elif _match_role_ids(ids_no_eos, p, sys_ids, eh_id):
            c_start = p + 2 + len(sys_ids)
            while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                eot_ptr += 1
            q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
            if q >= c_start:
                full_cat[c_start : q + 1] = 1

    arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) > 0 and n_ids >= 2:
        ids64 = np.asarray(ids_no_eos, dtype=np.int64)
        canon_ids = canon_lut[ids64]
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


def _is_stuck_loop_session(ids: np.ndarray, cats: np.ndarray) -> bool:
    """Detect degenerate looping sessions (`>= 3` identical `<tool_args>` spans of `>= 4` tokens)."""
    is_a = (cats == 6) | (cats == 7)
    if not np.any(is_a):
        return True
    d = np.diff(is_a.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(d == 1)
    if len(starts) < 3:
        return False
    ends = np.flatnonzero(d == -1)
    seen = {}
    for st, en in zip(starts, ends):
        if (en - st) < 4:
            continue
        key = ids[int(st) : min(int(en), int(st) + 64)].tobytes()
        cnt = seen.get(key, 0) + 1
        if cnt >= 3:
            return True
        seen[key] = cnt
    return False


def _extra_worker_entry(wid: int, spec_path: str, ctrl_path: str, n_workers: int) -> None:
    """Standalone OS worker process invoked directly on `extra_stream.py` (zero `torch` / `train.py` import)."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"

    try:
        import tiktoken

        with open(spec_path, "rb") as f:
            payload = pickle.load(f)
        tok_spec = payload["tok_spec"]
        cfg = payload["cfg"]
        sched = payload["buckets"][wid]
        ctrl = np.memmap(ctrl_path, dtype=np.int64, mode="r+", shape=(n_workers, 8))
        ctrl[wid, 6] = 1 if ("torch" not in sys.modules) else 0
        out_buf = sys.stdout.buffer

        pat_str = tok_spec["pat_str"]
        mergeable_ranks = tok_spec["mergeable_ranks"]
        special_tokens = tok_spec["special_tokens"]
        system_bodies = tok_spec["system_bodies"]
        vocab_size = int(tok_spec["vocab_size"])
        bos_id = int(tok_spec["bos_id"])
        eos_id = int(tok_spec["eos_id"])
        header_ids = list(tok_spec["header_ids"])
        sh_id = tok_spec["sh_id"]
        eh_id = tok_spec["eh_id"]
        eot_id = tok_spec["eot_id"]
        asst_ids = list(tok_spec["asst_ids"])
        user_ids = list(tok_spec["user_ids"])
        sys_ids = list(tok_spec["sys_ids"])
        canon_lut = np.asarray(tok_spec["canon_lut"], dtype=np.int64)
        tag_enabled = bool(tok_spec["tag_enabled"])

        enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        pb = [b""] * vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s_tok, idx in special_tokens.items():
            pb[idx] = s_tok.encode("utf-8")
        for body_s, idx in system_bodies.items():
            pb[idx] = body_s.encode("utf-8")
        pb_obj = np.empty(vocab_size, dtype=object)
        pb_obj[:] = pb
        pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

        rank = int(cfg["rank"])
        world = int(cfg["world"])
        subset_paths = dict(cfg["subset_paths"])
        lang_sorted_subs = set(cfg["lang_sorted_subs"])
        strip_stub_subs = set(cfg["strip_stub_subs"])
        lang_sorted_stride = int(cfg["lang_sorted_stride"])
        require_res1 = bool(cfg["require_res1"])
        require_think = bool(cfg["require_think"])
        require_tool_call = bool(cfg["require_tool_call"])
        exclude_repos = set(cfg["exclude_repos"])
        prefix_ramp_lo = int(cfg["prefix_ramp_lo"])
        prefix_ramp_hi = int(cfg["prefix_ramp_hi"])
        prefix_ramp_min = float(cfg["prefix_ramp_min"])
        snap_turn_toks = int(cfg.get("snap_turn_toks", 512))
        filter_loops = bool(cfg.get("filter_loops", True))
        eot_i = -1 if eot_id is None else int(eot_id)

        def _stopped() -> bool:
            return int(ctrl[wid, 2]) != 0

        def _split_system(text: str):
            start = len(_BOS_STR) if text.startswith(_BOS_STR) else 0
            if system_bodies and text.startswith(_SYSTEM_HEADER, start):
                start_body = start + len(_SYSTEM_HEADER)
                end = text.find(_EOT_STR, start_body, start_body + 32780)
                if end >= 0:
                    idx = system_bodies.get(text[start_body:end])
                    if idx is not None:
                        prefix = ([bos_id] if start else []) + header_ids + [idx]
                        return prefix, text[end:]
            return [], text

        def _encode_one(text: str) -> np.ndarray:
            prefix, rest = _split_system(text)
            if hasattr(enc, "encode_to_numpy"):
                tail = enc.encode_to_numpy(rest, allowed_special="all")
            else:
                tail = np.asarray(enc.encode(rest, allowed_special="all"), dtype=np.uint32)
            if prefix:
                ids = np.empty(len(prefix) + len(tail), dtype=np.int64)
                ids[: len(prefix)] = prefix
                ids[len(prefix) :] = tail
            else:
                ids = tail.astype(np.int64, copy=False)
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

        def _tag_full(ids: np.ndarray) -> np.ndarray:
            n = len(ids)
            n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
            out = np.zeros(n, dtype=np.uint8)
            if n_body > 0:
                out[:n_body] = _tag_session_slice_fast(
                    ids[:n_body],
                    0,
                    n_body,
                    enabled=tag_enabled,
                    pb_obj=pb_obj,
                    pb_lens=pb_lens,
                    canon_lut=canon_lut,
                    sh_id=sh_id,
                    eh_id=eh_id,
                    eot_id=eot_id,
                    asst_ids=asst_ids,
                    user_ids=user_ids,
                    sys_ids=sys_ids,
                )
            return out

        def _iter_subset_docs(sub: str):
            path = subset_paths[sub]
            stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
            do_strip_stub = sub in strip_stub_subs
            mod = world * stride_mult
            pass_idx = 0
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
                    ctrl[wid, 3] += 1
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
                    ctrl[wid, 4] += 1
                    yield txt
                pass_idx += 1

        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (rank + wid) % len(sched)
        open_bins_k = 8  # K=8 best-fit open-bin packing (elig_frac ~0.82 -> ~0.96, credits sr-21@90a9377b)
        open_list = []
        pack_T = 0
        mid_pref_cache = {}
        doc_seq = wid * 1000003

        def _new_bin(T: int):
            return [
                np.full(T, bos_id, dtype=np.int32),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=np.uint8),
                0,
            ]

        def _reset_pack(T: int):
            nonlocal open_list, pack_T
            open_list = []
            pack_T = T

        def _get_mid_pref_q(T: int) -> np.ndarray:
            cached = mid_pref_cache.get(T)
            if cached is not None:
                return cached
            pq = np.full(T, 255, dtype=np.uint8)
            r_lo = min(T, min(prefix_ramp_lo, T // 16))
            r_hi = min(T, max(r_lo, min(prefix_ramp_hi, T // 4)))
            if r_lo > 0:
                pq[:r_lo] = 0
            if r_hi > r_lo:
                q_min = max(1, min(255, int(round(255.0 * prefix_ramp_min))))
                pq[r_lo:r_hi] = np.rint(np.linspace(q_min, 255.0, r_hi - r_lo, endpoint=False)).astype(np.uint8)
            mid_pref_cache[T] = pq
            return pq

        def _snap_off(ids_arr: np.ndarray, off_in: int, L_doc: int, T_win: int) -> int:
            if snap_turn_toks > 0 and eot_i >= 0 and 0 < off_in < (L_doc - T_win):
                s_lo = max(0, off_in - snap_turn_toks)
                rel = np.flatnonzero(ids_arr[s_lo : off_in + 1] == eot_i)
                if len(rel) > 0:
                    return min(L_doc - T_win, s_lo + int(rel[-1]) + 1)
            return off_in

        def _emit_window(ids_1d_i32: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
            win_len = len(ids_1d_i32)
            if _stopped() or int(ctrl[wid, 0]) != win_len:
                return not _stopped()
            ids_c = np.ascontiguousarray(ids_1d_i32, dtype=np.int32)
            cats_c = np.ascontiguousarray(cats_1d, dtype=np.uint8)
            elig_c = np.ascontiguousarray(elig_1d, dtype=np.uint8)
            try:
                out_buf.write(_HDR_STRUCT.pack(_PIPE_MAGIC, win_len))
                out_buf.write(memoryview(ids_c).cast("B"))
                out_buf.write(memoryview(cats_c))
                out_buf.write(memoryview(elig_c))
                out_buf.flush()
                ctrl[wid, 5] += 1
                return True
            except (BrokenPipeError, OSError):
                return False

        while not _stopped():
            if int(ctrl[wid, 1]) != 0:
                time.sleep(0.05)
                continue
            T = int(ctrl[wid, 0])
            if T <= 0:
                time.sleep(0.02)
                continue
            if pack_T != T:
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
            full_cats = _tag_full(ids)
            if filter_loops and _is_stuck_loop_session(ids, full_cats):
                continue
            doc_seq += 1

            if L >= T:
                if L == T:
                    off = 0
                else:
                    phase0 = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    off0 = _snap_off(ids, int(phase0 * (L - T)), L, T)
                    off1 = _snap_off(ids, int(((phase0 + 0.5) % 1.0) * (L - T)), L, T)
                    c0 = int(((full_cats[off0 : off0 + T] >= 4) & (full_cats[off0 : off0 + T] <= 7)).sum())
                    c1 = int(((full_cats[off1 : off1 + T] >= 4) & (full_cats[off1 : off1 + T] <= 7)).sum())
                    off = off1 if c1 > c0 else off0
                w_ids = ids[off : off + T].astype(np.int32, copy=True)
                w_cats = full_cats[off : off + T].copy()
                if off > 0:
                    w_elig = _get_mid_pref_q(T).copy()
                    r_hi = min(T, max(min(prefix_ramp_lo, T // 16), min(prefix_ramp_hi, T // 4)))
                    w_elig[:r_hi][w_cats[:r_hi] == 7] = 0
                else:
                    w_elig = np.full(T, 255, dtype=np.uint8)
                if not _emit_window(w_ids, w_cats, w_elig):
                    return
            else:
                best_i = -1
                best_after = -1
                for bi, b in enumerate(open_list):
                    after = b[3] + L
                    if after <= T and after > best_after:
                        best_after = after
                        best_i = bi
                if best_i < 0:
                    if len(open_list) < open_bins_k:
                        open_list.append(_new_bin(T))
                        best_i = len(open_list) - 1
                    else:
                        flush_i = max(range(len(open_list)), key=lambda k: open_list[k][3])
                        fb = open_list[flush_i]
                        if fb[3] > 0:
                            _pad_tail_2048(fb[0], fb[3], T, eos_id)
                            if not _emit_window(fb[0], fb[1], fb[2]):
                                return
                        open_list[flush_i] = _new_bin(T)
                        best_i = flush_i
                tb = open_list[best_i]
                p0 = tb[3]
                tb[0][p0 : p0 + L] = ids
                tb[1][p0 : p0 + L] = full_cats
                tb[2][p0 : p0 + L] = 255
                tb[3] = p0 + L
                if tb[3] >= T - 256:
                    _pad_tail_2048(tb[0], tb[3], T, eos_id)
                    if not _emit_window(tb[0], tb[1], tb[2]):
                        return
                    open_list.pop(best_i)
    except BaseException:
        return


class ExtraWindowStream:
    """Per-rank non-blocking out-of-process feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        snap_turn_toks: int = 512,
        filter_loops: bool = True,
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
        self.snap_turn_toks = int(snap_turn_toks)
        self.filter_loops = bool(filter_loops)

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self.prefix_ramp_lo = 256
        self.prefix_ramp_hi = 4096
        self.prefix_ramp_min = 0.25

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
        self._max_queue = max(12, int(max_queue))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self._pb_obj = np.empty(len(ctok.pb), dtype=object)
        self._pb_obj[:] = ctok.pb

        self._ipc_dir = None
        self._ctrl = None
        self._procs = []
        self._readers = []
        self._stopped = False

        self._base_read = 0
        self._base_kept = 0
        self._base_prod = 0
        self.wins_popped = 0
        self.wins_missed = 0

    @property
    def docs_read(self) -> int:
        c = self._ctrl
        return self._base_read + (int(c[:, 3].sum()) if c is not None else 0)

    @property
    def docs_kept(self) -> int:
        c = self._ctrl
        return self._base_kept + (int(c[:, 4].sum()) if c is not None else 0)

    @property
    def wins_produced(self) -> int:
        c = self._ctrl
        return self._base_prod + (int(c[:, 5].sum()) if c is not None else 0)

    @property
    def workers_torch_free(self) -> bool:
        c = self._ctrl
        return bool(c is not None and np.all(c[:, 6] == 1))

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

    def _build_tok_spec(self) -> dict:
        ctok = self.ctok
        tagger = self.tagger
        header_ids = list(getattr(ctok, "_header_ids", ()) or ctok.encode(_SYSTEM_HEADER))
        return {
            "pat_str": str(ctok.pat_str),
            "mergeable_ranks": dict(ctok.mergeable_ranks),
            "special_tokens": dict(ctok.special_tokens),
            "system_bodies": dict(getattr(ctok, "system_bodies", {}) or {}),
            "vocab_size": int(ctok.vocab_size),
            "bos_id": int(self.bos_id),
            "eos_id": int(self.eos_id),
            "header_ids": header_ids,
            "sh_id": tagger.sh_id,
            "eh_id": tagger.eh_id,
            "eot_id": tagger.eot_id,
            "asst_ids": list(tagger.asst_ids),
            "user_ids": list(tagger.user_ids),
            "sys_ids": list(tagger.sys_ids),
            "canon_lut": np.asarray(tagger.canon_lut, dtype=np.int64),
            "tag_enabled": bool(tagger.enabled),
        }

    def _pipe_reader_loop(self, wid: int, raw_pipe) -> None:
        buf = io.BufferedReader(raw_pipe, buffer_size=512 * 1024)
        hdr_buf = bytearray(_HDR_STRUCT.size)
        hdr_mv = memoryview(hdr_buf)
        try:
            while not self._stopped:
                if not _read_exact(buf, hdr_mv):
                    break
                magic, win_T = _HDR_STRUCT.unpack(hdr_mv)
                if magic != _PIPE_MAGIC or win_T <= 0 or win_T > (1 << 20):
                    break
                w_ids = np.empty(win_T, dtype=np.int32)
                w_cats = np.empty(win_T, dtype=np.uint8)
                w_elig = np.empty(win_T, dtype=np.uint8)
                if not _read_exact(buf, memoryview(w_ids).cast("B")):
                    break
                if not _read_exact(buf, memoryview(w_cats)):
                    break
                if not _read_exact(buf, memoryview(w_elig)):
                    break
                with self._cond:
                    while (
                        not self._stopped
                        and win_T == self._target_T
                        and len(self._win_q) >= self._max_queue
                    ):
                        self._cond.wait(timeout=0.2)
                    if self._stopped:
                        break
                    if win_T == self._target_T:
                        self._win_q.append((w_ids, w_cats, w_elig))
        except BaseException:
            return
        finally:
            try:
                buf.close()
            except Exception:
                pass

    def start(self) -> bool:
        if not self.enabled or self._procs:
            return self.enabled
        raw_buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            raw_buckets[i % self._n_workers].extend([sub] * w)
        buckets = [b for b in raw_buckets if b]
        if not buckets:
            return False

        nw = len(buckets)
        self._stopped = False
        self._ipc_dir = tempfile.mkdtemp(prefix=f"extra_ipc_r{self.rank}_")
        spec_path = os.path.join(self._ipc_dir, "spec.pkl")
        ctrl_path = os.path.join(self._ipc_dir, "ctrl.bin")

        tok_spec = self._build_tok_spec()
        cfg = {
            "rank": self.rank,
            "world": self.world,
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "lang_sorted_stride": self.lang_sorted_stride,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "exclude_repos": sorted(self.exclude_repos),
            "prefix_ramp_lo": int(self.prefix_ramp_lo),
            "prefix_ramp_hi": int(self.prefix_ramp_hi),
            "prefix_ramp_min": float(self.prefix_ramp_min),
            "snap_turn_toks": int(self.snap_turn_toks),
            "filter_loops": bool(self.filter_loops),
        }
        with open(spec_path, "wb") as f:
            pickle.dump({"tok_spec": tok_spec, "cfg": cfg, "buckets": buckets}, f, protocol=pickle.HIGHEST_PROTOCOL)

        ctrl = np.memmap(ctrl_path, dtype=np.int64, mode="w+", shape=(nw, 8))
        ctrl[:, 0] = int(self._target_T)
        ctrl[:, 1:] = 0
        ctrl.flush()
        self._ctrl = ctrl

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["RAYON_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        worker_script = os.path.abspath(__file__)

        for wid in range(nw):
            p = subprocess.Popen(
                [sys.executable, "-u", worker_script, "--extra-worker", str(wid), spec_path, ctrl_path, str(nw)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env=env,
            )
            self._procs.append(p)
            assert p.stdout is not None
            t = threading.Thread(
                target=self._pipe_reader_loop,
                args=(wid, p.stdout),
                name=f"extra_pipe_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._readers.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_paused(self, paused: bool) -> None:
        if self._ctrl is not None:
            self._ctrl[:, 1] = 1 if paused else 0

    def set_target_T(self, T: int) -> None:
        T = int(T)
        with self._cond:
            if T != self._target_T:
                self._target_T = T
                if self._ctrl is not None:
                    self._ctrl[:, 0] = T
                self._win_q.clear()
                self._cond.notify_all()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        T = int(T)
        with self._cond:
            while self._win_q:
                w_ids, w_cats, w_elig = self._win_q.popleft()
                if len(w_ids) == T:
                    self.wins_popped += 1
                    self._cond.notify()
                    return (w_ids.astype(np.int64, copy=False), w_cats, w_elig)
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        with self._cond:
            self._stopped = True
            if self._ctrl is not None:
                self._base_read += int(self._ctrl[:, 3].sum())
                self._base_kept += int(self._ctrl[:, 4].sum())
                self._base_prod += int(self._ctrl[:, 5].sum())
                self._ctrl[:, 1] = 1
                self._ctrl[:, 2] = 1
                self._ctrl = None
            self._win_q.clear()
            self._cond.notify_all()
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.0)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
        self._procs = []
        for t in self._readers:
            try:
                t.join(timeout=0.5)
            except Exception:
                pass
        self._readers = []
        if self._ipc_dir is not None:
            shutil.rmtree(self._ipc_dir, ignore_errors=True)
            self._ipc_dir = None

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
            out[: c_hi - lo] = _tag_session_slice_fast(
                ids[:n_body],
                lo,
                c_hi,
                enabled=bool(self.tagger.enabled),
                pb_obj=self._pb_obj,
                pb_lens=self.tagger.pb_lens,
                canon_lut=self.tagger.canon_lut,
                sh_id=self.tagger.sh_id,
                eh_id=self.tagger.eh_id,
                eot_id=self.tagger.eot_id,
                asst_ids=self.tagger.asst_ids,
                user_ids=self.tagger.user_ids,
                sys_ids=self.tagger.sys_ids,
            )
        return out


if __name__ == "__main__" and len(sys.argv) >= 6 and sys.argv[1] == "--extra-worker":
    _extra_worker_entry(int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]))
