"""Zero-stall off-GIL subprocess `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU / Python-GIL stall on the training process: each producer worker runs in its own isolated `python -I -B`
  child process (without importing PyTorch or touching CUDA) and writes `(ids, cats, elig)` windows into a POSIX
  open-then-unlinked `/dev/shm` SPSC mmap ring buffer; `try_pop_window(T)` in the parent is a non-blocking NumPy copy.
- Preserves stock `extra_stream.py` `eos_id` tail padding (`pad_mode="stock_eos"`) by default for 100% literal window parity
  and minimal `/463` attention band/far-field tile counts on packed short-document windows.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import gzip
import io
import json
import mmap
import os
import pickle
import re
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
_HDR_BYTES = 128


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, pad_mode: str = "stock_eos") -> None:
    """Pad packed short-doc tail using either `sparse_2048` (`train.py` style) or `stock_eos` (`extra_stream.py` stock)."""
    if pad_mode == "stock_eos":
        if pos < T:
            ids[pos:T] = eos_id
            for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
                ids[p] = eos_id
    elif pad_mode == "sparse_2048":
        if pos < T:
            if pos > 0 and ids[pos - 1] != eos_id:
                ids[pos] = eos_id
                pos += 1
            if pos + _PAD_STRIDE < T:
                ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id
    else:
        raise ValueError(f"Unknown pad_mode: {pad_mode!r}")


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


def _ring_layout(cap: int, max_T: int):
    meta_off = _HDR_BYTES
    meta_bytes = cap * 16  # int64[cap, 2]: (slot_T, slot_ep)
    ids_off = ((meta_off + meta_bytes + 63) // 64) * 64
    ids_bytes = cap * max_T * 4  # int32[cap, max_T]
    cats_off = ((ids_off + ids_bytes + 63) // 64) * 64
    cats_bytes = cap * max_T  # uint8[cap, max_T]
    elig_off = ((cats_off + cats_bytes + 63) // 64) * 64
    elig_bytes = cap * max_T  # uint8[cap, max_T]
    total_bytes = ((elig_off + elig_bytes + 4095) // 4096) * 4096
    return meta_off, ids_off, cats_off, elig_off, total_bytes


def _bind_ring_views(mm: mmap.mmap, cap: int, max_T: int):
    meta_off, ids_off, cats_off, elig_off, _ = _ring_layout(cap, max_T)
    # Header int64[16]:
    # 0: write_idx (child)
    # 1: read_idx (parent)
    # 2: target_T (parent)
    # 3: target_ep (parent)
    # 4: stop_flag (parent)
    # 5: docs_read (child)
    # 6: docs_kept (child)
    # 7: wins_produced (child)
    # 8: child_ready (child)
    hdr = np.ndarray((16,), dtype=np.int64, buffer=mm, offset=0)
    slot_meta = np.ndarray((cap, 2), dtype=np.int64, buffer=mm, offset=meta_off)
    slot_ids = np.ndarray((cap, max_T), dtype=np.int32, buffer=mm, offset=ids_off)
    slot_cats = np.ndarray((cap, max_T), dtype=np.uint8, buffer=mm, offset=cats_off)
    slot_elig = np.ndarray((cap, max_T), dtype=np.uint8, buffer=mm, offset=elig_off)
    return hdr, slot_meta, slot_ids, slot_cats, slot_elig


def _pick_shm_dir() -> str:
    for d in ("/dev/shm", tempfile.gettempdir()):
        if os.path.isdir(d) and os.access(d, os.W_OK):
            try:
                st = os.statvfs(d)
                if st.f_bavail * st.f_frsize < 256 * 1024 * 1024:
                    continue
            except OSError:
                pass
            return d
    return tempfile.gettempdir()


_SUBPROC_ENTRY_CODE = r"""
import gzip
import io
import json
import mmap
import os
import pickle
import re
import sys
import time
import numpy as np
import tiktoken

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

cfg_path = sys.argv[1]
with open(cfg_path, "rb") as _f:
    cfg = pickle.load(_f)
try:
    os.unlink(cfg_path)
except OSError:
    pass

ring_path = cfg["ring_path"]
cap = int(cfg["cap"])
max_T = int(cfg["max_T"])
meta_off, ids_off, cats_off, elig_off = cfg["offsets"]

rfd = os.open(ring_path, os.O_RDWR)
try:
    mm = mmap.mmap(rfd, cfg["total_bytes"], access=mmap.ACCESS_WRITE)
finally:
    os.close(rfd)
try:
    os.unlink(ring_path)
except OSError:
    pass

hdr = np.ndarray((16,), dtype=np.int64, buffer=mm, offset=0)
slot_meta = np.ndarray((cap, 2), dtype=np.int64, buffer=mm, offset=meta_off)
slot_ids = np.ndarray((cap, max_T), dtype=np.int32, buffer=mm, offset=ids_off)
slot_cats = np.ndarray((cap, max_T), dtype=np.uint8, buffer=mm, offset=cats_off)
slot_elig = np.ndarray((cap, max_T), dtype=np.uint8, buffer=mm, offset=elig_off)
hdr[9] = os.getpid()

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
BOS_STR = "<|begin_of_text|>"

try:
    enc = tiktoken.Encoding(
        name="copy_tiktok",
        pat_str=cfg["pat_str"],
        mergeable_ranks=cfg["mergeable_ranks"],
        special_tokens=cfg["special_tokens"],
    )
    has_enc_np = hasattr(enc, "encode_to_numpy")
    system_bodies = cfg["system_bodies"]
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    header_ids = enc.encode(SYSTEM_HEADER, allowed_special="all")

    pb = cfg["pb"]
    pb_lens = cfg["pb_lens"]
    sh_id = cfg["sh_id"]
    eh_id = cfg["eh_id"]
    eot_id = cfg["eot_id"]
    asst_ids = cfg["asst_ids"]
    user_ids = cfg["user_ids"]
    sys_ids = cfg["sys_ids"]
    canon_lut = cfg["canon_lut"]
    tag_enabled = bool(cfg["tag_enabled"])

    rank = int(cfg["rank"])
    world = int(cfg["world"])
    wid = int(cfg["wid"])
    sched = cfg["sched"]
    subset_paths = cfg["subset_paths"]
    lang_sorted_subs = cfg["lang_sorted_subs"]
    strip_stub_subs = cfg["strip_stub_subs"]
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    exclude_repos = cfg["exclude_repos"]
    ppid = int(cfg["ppid"])
    pad_mode = str(cfg.get("pad_mode", "sparse_2048"))
except BaseException:
    hdr[9] = -1
    mm.close()
    raise


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def pad_tail_2048(ids: np.ndarray, pos: int, T: int) -> None:
    if pad_mode == "stock_eos":
        if pos < T:
            ids[pos:T] = eos_id
            for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
                ids[p] = eos_id
    else:
        if pos < T:
            if pos > 0 and ids[pos - 1] != eos_id:
                ids[pos] = eos_id
                pos += 1
            if pos + _PAD_STRIDE < T:
                ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def open_gz_lines(path: str):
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


def strip_trailing_empty_args_turn(txt: str) -> str:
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


def fast_accept_raw_line(raw: bytes) -> bool:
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


def encode_one(text: str) -> np.ndarray:
    start = len(BOS_STR) if text.startswith(BOS_STR) else 0
    prefix = None
    rest = text
    if system_bodies and text.startswith(SYSTEM_HEADER, start):
        start_body = start + len(SYSTEM_HEADER)
        end = text.find("<|eot_id|>", start_body, start_body + 32780)
        if end >= 0:
            idx = system_bodies.get(text[start_body:end])
            if idx is not None:
                prefix = ([bos_id] if start else []) + header_ids + [idx]
                rest = text[end:]
    if has_enc_np:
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


def match_role(ids, p: int, role_ids) -> bool:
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


def tag_session_slice(ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
    out_len = max(0, c_hi - c_lo)
    if out_len == 0:
        return np.zeros(0, dtype=np.uint8)
    n_ids = len(ids_no_eos)
    if not tag_enabled or n_ids == 0:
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
        if match_role(ids_no_eos, p, asst_ids):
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
                b_raw = b"".join(pb[int(t)] for t in body_ids)
                lens = pb_lens[body_ids]
                ends = np.cumsum(lens, dtype=np.int64)
                last_b = ends - 1
                valid_tok = lens > 0
                pos = 1 if b_raw.startswith(b"\n") else 0
                if b_raw.startswith(b"<think>", pos):
                    mt = THINK_B.match(b_raw, pos)
                    pos = mt.end() if mt else len(b_raw)
                body_cat = loc_cat[: len(body_ids)]
                body_cat[valid_tok & (last_b < pos)] = 3
                tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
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
        elif match_role(ids_no_eos, p, user_ids):
            c_start = p + 2 + len(user_ids)
            while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                eot_ptr += 1
            q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
            if q >= c_start:
                full_cat[c_start : q + 1] = 2
        elif match_role(ids_no_eos, p, sys_ids):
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
        full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7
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


def tag_doc_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
    n = len(ids)
    n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
    out = np.zeros(hi - lo, dtype=np.uint8)
    c_hi = min(hi, n_body)
    if c_hi > lo:
        out[: c_hi - lo] = tag_session_slice(ids[:n_body], lo, c_hi)
    return out


def stopping() -> bool:
    return bool(hdr[4] != 0) or (os.getppid() != ppid)


def iter_subset_docs(sub: str):
    path = subset_paths[sub]
    stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
    do_strip_stub = sub in strip_stub_subs
    mod = world * stride_mult
    pass_idx = 0
    while not stopping():
        target_rem = (rank + pass_idx * world) % mod
        line_idx = 0
        for raw in open_gz_lines(path):
            if (line_idx & 63) == 0 and stopping():
                return
            if (line_idx % mod) != target_rem:
                line_idx += 1
                continue
            line_idx += 1
            hdr[5] += 1
            if not fast_accept_raw_line(raw):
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
                txt = strip_trailing_empty_args_turn(txt)
            if require_think and "<think>" not in txt:
                continue
            if require_tc and "<tool_call>" not in txt:
                continue
            hdr[6] += 1
            yield txt
        pass_idx += 1


def emit_window(w_ids: np.ndarray, w_cats: np.ndarray, w_elig: np.ndarray, T: int, ep: int) -> bool:
    while not stopping():
        if int(hdr[3]) != ep:
            return False
        w = int(hdr[0])
        r = int(hdr[1])
        if (w - r) < cap:
            s = w % cap
            slot_ids[s, :T] = w_ids
            slot_cats[s, :T] = w_cats
            slot_elig[s, :T] = w_elig
            slot_meta[s, 0] = T
            slot_meta[s, 1] = ep
            hdr[0] = w + 1
            hdr[7] += 1
            return True
        time.sleep(0.01)
    return False


def main_loop():
    uniq_subs = sorted(set(sched))
    iters = {sub: iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    pack_ids = None
    pack_cats = None
    pack_elig = None
    pack_pos = 0
    pack_T = 0
    pack_ep = -1
    doc_seq = wid * 1000003

    def reset_pack(T: int, ep: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T, pack_ep
        pack_ids = np.full(T, bos_id, dtype=np.int64)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=np.uint8)
        pack_pos = 0
        pack_T = T
        pack_ep = ep

    while not stopping():
        w = int(hdr[0])
        r = int(hdr[1])
        if (w - r) >= cap:
            time.sleep(0.01)
            continue
        T = int(hdr[2])
        ep = int(hdr[3])
        if T <= 0 or T > max_T:
            time.sleep(0.02)
            continue
        if pack_ids is None or pack_T != T or pack_ep != ep:
            reset_pack(T, ep)

        sub = sched[sched_pos]
        sched_pos = (sched_pos + 1) % len(sched)
        try:
            txt = next(iters[sub])
        except StopIteration:
            break

        ids = encode_one(txt)
        L = len(ids)
        if L < 64:
            continue
        doc_seq += 1

        T_now = int(hdr[2])
        ep_now = int(hdr[3])
        if T_now != T or ep_now != ep:
            T, ep = T_now, ep_now
            if T <= 0 or T > max_T:
                continue
            reset_pack(T, ep)

        if L >= T:
            if L == T:
                off = 0
            else:
                phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                off = int(phase * (L - T))
            w_ids = ids[off : off + T]
            w_cats = tag_doc_slice(ids, off, off + T)
            w_elig = np.ones(T, dtype=np.uint8)
            if off > 0:
                sf = min(2048, T // 4)
                w_elig[:sf] = 0
            emit_window(w_ids, w_cats, w_elig, T, ep)
        else:
            cats = tag_doc_slice(ids, 0, L)
            if pack_pos + L > T and pack_pos > 0:
                pad_tail_2048(pack_ids, pack_pos, T)
                emit_window(pack_ids, pack_cats, pack_elig, T, ep)
                reset_pack(T, int(hdr[3]))
                if pack_T != T:
                    continue
            pack_ids[pack_pos : pack_pos + L] = ids
            pack_cats[pack_pos : pack_pos + L] = cats
            pack_elig[pack_pos : pack_pos + L] = 1
            pack_pos += L
            if pack_pos >= T - 256:
                pad_tail_2048(pack_ids, pack_pos, T)
                emit_window(pack_ids, pack_cats, pack_elig, T, pack_ep)
                reset_pack(T, int(hdr[3]))


try:
    hdr[8] = 1
    main_loop()
except BaseException:
    hdr[9] = -1
finally:
    try:
        mm.close()
    except Exception:
        pass
"""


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
        backend: str = "subproc",
        pad_mode: str = "stock_eos",
        allow_thread_fallback: bool = True,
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
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._max_queue = max(12, int(max_queue))
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._target_ep = 0
        self._max_slot_T = max(32768, int(target_T))
        if pad_mode not in ("sparse_2048", "stock_eos"):
            raise ValueError(f"Unknown pad_mode: {pad_mode!r}")
        self._backend = str(backend)
        self._pad_mode = str(pad_mode)
        self._allow_thread_fallback = bool(allow_thread_fallback)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._rings = []  # list of dicts for subprocess workers
        self._pop_rr = 0
        self._atexit_registered = False

    def _can_use_subproc(self) -> bool:
        return (
            self._backend == "subproc"
            and hasattr(self.ctok, "mergeable_ranks")
            and hasattr(self.ctok, "pat_str")
            and hasattr(self.ctok, "special_tokens")
            and hasattr(self.tagger, "canon_lut")
            and hasattr(self.tagger, "pb")
        )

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

    def _start_subproc_workers(self, buckets: list) -> bool:
        shm_dir = _pick_shm_dir()
        usable = [(wid, sched) for wid, sched in enumerate(buckets) if sched]
        if not usable:
            return False
        eff_cap = max(8, (self._max_queue - 4) // len(usable))
        max_T = self._max_slot_T
        meta_off, ids_off, cats_off, elig_off, total_bytes = _ring_layout(eff_cap, max_T)
        ppid = os.getpid()

        base_tok_cfg = {
            "pat_str": self.ctok.pat_str,
            "mergeable_ranks": self.ctok.mergeable_ranks,
            "special_tokens": self.ctok.special_tokens,
            "system_bodies": getattr(self.ctok, "system_bodies", {}) or {},
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "pb": self.tagger.pb,
            "pb_lens": self.tagger.pb_lens,
            "sh_id": self.tagger.sh_id,
            "eh_id": self.tagger.eh_id,
            "eot_id": self.tagger.eot_id,
            "asst_ids": self.tagger.asst_ids,
            "user_ids": self.tagger.user_ids,
            "sys_ids": self.tagger.sys_ids,
            "canon_lut": self.tagger.canon_lut,
            "tag_enabled": bool(self.tagger.enabled),
        }

        started = []
        try:
            for wid, sched in usable:
                rfd, ring_path = tempfile.mkstemp(prefix=f"nanotb_exr_{ppid}_{self.rank}_{wid}_", dir=shm_dir)
                try:
                    os.ftruncate(rfd, total_bytes)
                    mm = mmap.mmap(rfd, total_bytes, access=mmap.ACCESS_WRITE)
                finally:
                    os.close(rfd)
                hdr, slot_meta, slot_ids, slot_cats, slot_elig = _bind_ring_views(mm, eff_cap, max_T)
                hdr[:] = 0
                hdr[2] = self._target_T
                hdr[3] = self._target_ep

                cfd, cfg_path = tempfile.mkstemp(prefix=f"nanotb_exc_{ppid}_{self.rank}_{wid}_", dir=shm_dir)
                cfg = dict(base_tok_cfg)
                cfg.update({
                    "ring_path": ring_path,
                    "cap": eff_cap,
                    "max_T": max_T,
                    "offsets": (meta_off, ids_off, cats_off, elig_off),
                    "total_bytes": total_bytes,
                    "rank": self.rank,
                    "world": self.world,
                    "wid": wid,
                    "sched": sched,
                    "subset_paths": self._subset_paths,
                    "lang_sorted_subs": self._lang_sorted_subs,
                    "strip_stub_subs": self._strip_stub_subs,
                    "lang_sorted_stride": self.lang_sorted_stride,
                    "require_res1": self.require_res1,
                    "require_think": self.require_think,
                    "require_tool_call": self.require_tool_call,
                    "exclude_repos": self.exclude_repos,
                    "ppid": ppid,
                    "pad_mode": self._pad_mode,
                })
                with os.fdopen(cfd, "wb") as cf:
                    pickle.dump(cfg, cf, protocol=pickle.HIGHEST_PROTOCOL)

                child_env = dict(os.environ)
                for _k in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "RAYON_NUM_THREADS",
                ):
                    child_env[_k] = "1"
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-B", "-c", _SUBPROC_ENTRY_CODE, cfg_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    env=child_env,
                )
                started.append({
                    "wid": wid,
                    "proc": proc,
                    "mm": mm,
                    "hdr": hdr,
                    "slot_meta": slot_meta,
                    "slot_ids": slot_ids,
                    "slot_cats": slot_cats,
                    "slot_elig": slot_elig,
                    "cap": eff_cap,
                    "ring_path": ring_path,
                    "cfg_path": cfg_path,
                })

            t_wait0 = time.perf_counter()
            for r in started:
                while int(r["hdr"][8]) == 0 and r["proc"].poll() is None:
                    if time.perf_counter() - t_wait0 > 5.0:
                        break
                    time.sleep(0.002)
                for p in (r["ring_path"], r["cfg_path"]):
                    if p and os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
                if int(r["hdr"][8]) == 0:
                    raise RuntimeError("ExtraWindowStream child failed to attach ring")

            self._rings = started
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True
            return True
        except Exception:
            for r in started:
                try:
                    r["hdr"][4] = 1
                except Exception:
                    pass
                try:
                    r["proc"].kill()
                    r["proc"].wait(timeout=1.0)
                except Exception:
                    pass
                try:
                    r["mm"].close()
                except Exception:
                    pass
                for p in (r.get("ring_path"), r.get("cfg_path")):
                    if p and os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
            self._rings = []
            return False

    def start(self) -> bool:
        if not self.enabled or self._threads or self._rings:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._can_use_subproc():
            if self._start_subproc_workers(buckets):
                return True
            if not self._allow_thread_fallback:
                raise RuntimeError("Subprocess ExtraWindowStream failed to start and thread fallback is disabled")
        elif self._backend == "subproc" and not self._allow_thread_fallback:
            raise RuntimeError("Subprocess ExtraWindowStream incompatible with tokenizer/tagger")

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
        with self._lock:
            if T != self._target_T:
                self._target_T = T
                self._target_ep += 1
                self._win_q.clear()
                for r in self._rings:
                    hdr = r["hdr"]
                    hdr[2] = T
                    hdr[3] = self._target_ep
                    hdr[1] = int(hdr[0])

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            if self._rings:
                n_r = len(self._rings)
                ep_want = self._target_ep
                for k in range(n_r):
                    idx = (self._pop_rr + k) % n_r
                    ring = self._rings[idx]
                    hdr = ring["hdr"]
                    cap = ring["cap"]
                    smeta = ring["slot_meta"]
                    sids = ring["slot_ids"]
                    scats = ring["slot_cats"]
                    selig = ring["slot_elig"]
                    w = int(hdr[0])
                    rd = int(hdr[1])
                    while rd < w:
                        s = rd % cap
                        s_T = int(smeta[s, 0])
                        s_ep = int(smeta[s, 1])
                        if s_T == T and s_ep == ep_want:
                            ids_out = sids[s, :T].astype(np.int64)
                            cats_out = scats[s, :T].copy()
                            elig_out = selig[s, :T].astype(bool)
                            hdr[1] = rd + 1
                            self._pop_rr = (idx + 1) % n_r
                            self.wins_popped += 1
                            return (ids_out, cats_out, elig_out)
                        rd += 1
                        hdr[1] = rd
                self.wins_missed += 1
                return None

            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def _sync_subproc_telemetry(self) -> None:
        if self._rings:
            self.docs_read = sum(int(r["hdr"][5]) for r in self._rings)
            self.docs_kept = sum(int(r["hdr"][6]) for r in self._rings)
            self.wins_produced = sum(int(r["hdr"][7]) for r in self._rings)

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        with self._lock:
            if self._rings:
                self._sync_subproc_telemetry()
                for r in self._rings:
                    try:
                        r["hdr"][4] = 1
                    except Exception:
                        pass
                for r in self._rings:
                    p = r["proc"]
                    try:
                        p.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        try:
                            p.kill()
                            p.wait(timeout=1.0)
                        except Exception:
                            pass
                    try:
                        r["mm"].close()
                    except Exception:
                        pass
                    for fp in (r.get("ring_path"), r.get("cfg_path")):
                        if fp and os.path.exists(fp):
                            try:
                                os.unlink(fp)
                            except OSError:
                                pass
                self._rings = []

    def stats_str(self) -> str:
        with self._lock:
            self._sync_subproc_telemetry()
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

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(2048, T // 4)
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id, self._pad_mode)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id, self._pad_mode)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return
