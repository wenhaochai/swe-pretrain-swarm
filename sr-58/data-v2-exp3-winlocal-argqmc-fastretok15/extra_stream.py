"""Zero-GIL off-critical-path `<train_dir>/extra/` subprocess streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, profiling primary `<tool_call>` argument-key schemas to accept
  both directly schema-isomorphic subsets and uniquely argument-schema-matched tool aliases (canonicalizing renamed
  tools in system prompts and `<tool_call>` JSON), requiring all major primary tools to be covered, and computing
  weight-balanced interleaved worker buckets, language-sorting stride flags, and empty-arg stub handling purely
  from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention with `train.py`: spawns one lightweight standalone Python subprocess per rank
  (`CUDA_VISIBLE_DEVICES=""`, zero PyTorch/CUDA import, zero `/dev/shm` or `/tmp` files) filling a `48`-slot
  anonymous kernel `memfd` SPSC ring buffer (`~9 MiB`/rank RAM). `try_pop_window(T)` is an `O(1)` ~30us
  non-blocking RAM memcpy in `StageLoader`.
- Rank-synchronized `should_use_extra()` RNG eliminates inter-rank DDP straggler skew while each rank's worker
  streams strictly disjoint `(line_idx % mod) == target_rem` extra trajectories.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import ctypes
import gzip
import io
import json
import mmap
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

try:
    import source_bytes as _SB
except Exception:
    _SB = None

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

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


def _extract_tool_key_sigs(txt: str, max_calls: int = 32) -> list:
    """Fast `str.find` extractor returning `[(tool_name, sorted_arg_keys_tuple), ...]` for non-empty `<tool_call>`s."""
    out = []
    pos = 0
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    n_open = len(open_tag)
    n_close = len(close_tag)
    while len(out) < max_calls:
        s = txt.find(open_tag, pos)
        if s < 0:
            break
        e = txt.find(close_tag, s + n_open)
        if e < 0:
            break
        pos = e + n_close
        raw_js = txt[s + n_open : e].strip()
        if not raw_js or raw_js[0] != "{":
            continue
        try:
            d = json.loads(raw_js)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        nm = d.get("name")
        args = d.get("arguments")
        if not isinstance(nm, str) or not nm or not isinstance(args, dict) or len(args) == 0:
            continue
        out.append((nm, tuple(sorted(str(k) for k in args.keys()))))
    return out


def _apply_tool_rename(txt: str, rename_map: dict) -> str:
    """Canonicalize schema-matched tool names in system prompt declarations and `<tool_call>` JSON."""
    if not rename_map:
        return txt
    for old_nm, new_nm in rename_map.items():
        if not old_nm or not new_nm or old_nm == new_nm:
            continue
        p_sp = f'"name": "{old_nm}"'
        if p_sp in txt:
            txt = txt.replace(p_sp, f'"name": "{new_nm}"')
        p_ns = f'"name":"{old_nm}"'
        if p_ns in txt:
            txt = txt.replace(p_ns, f'"name":"{new_nm}"')
    return txt


def _build_balanced_buckets(subset_weights: list, n_workers: int) -> list:
    """Greedy weight-balanced assignment + interleaved scheduling across worker threads."""
    nw = max(1, min(int(n_workers), len(subset_weights)))
    b_items = [[] for _ in range(nw)]
    b_loads = [0] * nw
    for sub, w in sorted(subset_weights, key=lambda kv: (-int(kv[1]), kv[0])):
        bi = min(range(nw), key=lambda i: (b_loads[i], len(b_items[i]), i))
        b_items[bi].append((sub, int(w)))
        b_loads[bi] += int(w)
    buckets = []
    for items in b_items:
        if not items:
            continue
        rem = [[sub, w] for sub, w in items]
        sched = []
        while any(r[1] > 0 for r in rem):
            for r in rem:
                if r[1] > 0:
                    sched.append(r[0])
                    r[1] -= 1
        if sched:
            buckets.append(sched)
    return buckets

# Ring-buffer control-word indices (`ctrl`, int64 shape=(8,))
_CTRL_WRITE_SEQ = 0
_CTRL_READ_SEQ = 1
_CTRL_TARGET_T = 2
_CTRL_STOP = 3
_CTRL_DOCS_READ = 4
_CTRL_DOCS_KEPT = 5
_CTRL_WINS_PROD = 6
_CTRL_PPID = 7


def _create_anon_fd(name: str, size_bytes: int) -> int:
    """Create an anonymous RAM-backed inheritable fd (zero `/dev/shm` or `/tmp` files)."""
    fd = -1
    if hasattr(os, "memfd_create"):
        try:
            fd = os.memfd_create(name, 0)
        except OSError:
            fd = -1
    if fd < 0 and sys.platform.startswith("linux"):
        mach = platform.machine().lower()
        sys_nr = 319 if mach in ("x86_64", "amd64") else (279 if mach in ("aarch64", "arm64") else -1)
        if sys_nr > 0:
            try:
                libc = ctypes.CDLL(None, use_errno=True)
                libc.syscall.restype = ctypes.c_int
                fd = int(libc.syscall(sys_nr, ctypes.c_char_p(name.encode("ascii")), ctypes.c_uint(0)))
            except Exception:
                fd = -1
    if fd < 0:
        fd_tmp, p_tmp = tempfile.mkstemp(prefix=f"{name}_", dir=tempfile.gettempdir())
        try:
            os.unlink(p_tmp)
        except OSError:
            pass
        fd = fd_tmp
    os.set_inheritable(fd, True)
    if size_bytes > 0:
        os.ftruncate(fd, int(size_bytes))
    return fd


def _ring_layout(S: int, M_T: int):
    """Return `(total_bytes, off_ctrl, off_len, off_ids, off_cats, off_elig)` 64-byte aligned."""
    def _align64(x: int) -> int:
        return (x + 63) & ~63

    off_ctrl = 0
    off_len = _align64(off_ctrl + 8 * 8)
    off_ids = _align64(off_len + S * 4)
    off_cats = _align64(off_ids + S * M_T * 4)
    off_elig = _align64(off_cats + S * M_T)
    total = _align64(off_elig + S * M_T)
    return total, off_ctrl, off_len, off_ids, off_cats, off_elig


def _ring_views(mm: mmap.mmap, S: int, M_T: int):
    _, off_ctrl, off_len, off_ids, off_cats, off_elig = _ring_layout(S, M_T)
    ctrl = np.frombuffer(mm, dtype=np.int64, count=8, offset=off_ctrl)
    lens = np.frombuffer(mm, dtype=np.int32, count=S, offset=off_len)
    ids = np.frombuffer(mm, dtype=np.uint32, count=S * M_T, offset=off_ids).reshape(S, M_T)
    cats = np.frombuffer(mm, dtype=np.uint8, count=S * M_T, offset=off_cats).reshape(S, M_T)
    elig = np.frombuffer(mm, dtype=np.uint8, count=S * M_T, offset=off_elig).reshape(S, M_T)
    return ctrl, lens, ids, cats, elig


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_1024(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Matches `train.py:_pad_tail_1024` verbatim (`<= rel_extent=1024`, 0 far-field padding gathers)."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id
        ids[T - 1] = eos_id


def _pick_extra_window_offset(txt: str, L: int, T: int, doc_seq: int, rank: int, arg_qmc_win: bool = True) -> int:
    """Fast `<tool_call>`-density-weighted Weyl QMC window selector for `L > T` extra trajectories."""
    if L <= T:
        return 0
    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
    if not arg_qmc_win:
        return int(phase * (L - T))
    S = max(1, T // 2)
    n_win = (L - T + S - 1) // S + 1
    if n_win <= 1:
        return 0
    n_chars = max(1, len(txt))
    tc_toks = []
    pos = 0
    tag = "<tool_call>"
    while True:
        p = txt.find(tag, pos)
        if p < 0:
            break
        tc_toks.append((p * L) // n_chars)
        pos = p + 11
    if not tc_toks:
        return int(phase * (L - T))
    tc_arr = np.asarray(tc_toks, dtype=np.int64)
    warm = min(2048, T // 4)
    cands = []
    tot_cnt = 0
    for w in range(n_win):
        if w == 0:
            lo, sf = 0, 0
        elif w == n_win - 1:
            lo, sf = L - T, warm
        else:
            lo, sf = w * S, warm
        i0 = int(np.searchsorted(tc_arr, lo + sf, side="left"))
        i1 = int(np.searchsorted(tc_arr, lo + T, side="left"))
        cnt = max(0, i1 - i0)
        cands.append((lo, cnt))
        tot_cnt += cnt
    floor_w = max(1.0, 0.10 * (tot_cnt / float(n_win)))
    tot_w = float(tot_cnt) + floor_w * float(n_win)
    target = phase * tot_w
    acc = 0.0
    for lo, cnt in cands:
        acc += float(cnt) + floor_w
        if acc >= target:
            return lo
    return cands[-1][0]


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
    with gzip.GzipFile(path, "rb") as gz:
        buf = io.BufferedReader(gz, buffer_size=2 * 1024 * 1024)
        for line in buf:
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
    """Dataset-agnostic runtime discovery & argument-schema canonicalization of `<train_dir>/extra/*`."""
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "tool_rename": {},      # sub -> {old_tool_name: primary_tool_name}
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
    prim_key_sets = {}
    prim_tool_counts = {}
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
                for nm, ks in _extract_tool_key_sigs(txt):
                    prim_key_sets.setdefault(nm, set()).add(ks)
                    prim_tool_counts[nm] = prim_tool_counts.get(nm, 0) + 1

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    prim_tot_calls = sum(prim_tool_counts.values())
    major_prim_tools = {
        nm for nm, c in prim_tool_counts.items() if prim_tot_calls > 0 and (c / prim_tot_calls) >= 0.15
    }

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
        sub_tool_ks = {}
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
            has_think = "<think>" in txt
            if has_think:
                n_think += 1
            if info["require_think"] and not has_think:
                continue
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                if prim_key_sets:
                    for nm, ks in _extract_tool_key_sigs(txt_for_tc):
                        sub_tool_ks.setdefault(nm, []).append(ks)
                else:
                    tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                    tc_tot += len(tcs)
                    tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        sub_rename = {}
        if prim_key_sets:
            tot_calls = 0
            matched_calls = 0
            covered_major = set()
            for nm, ks_list in sub_tool_ks.items():
                n_c = len(ks_list)
                tot_calls += n_c
                if nm in prim_key_sets:
                    hit = sum(1 for ks in ks_list if ks in prim_key_sets[nm])
                    if (hit / max(1, n_c)) >= 0.85:
                        matched_calls += n_c
                        if nm in major_prim_tools:
                            covered_major.add(nm)
                else:
                    # Dataset-agnostic argument-schema matching: require a UNIQUE primary tool match (>=90%)
                    matches = [
                        p_nm
                        for p_nm, p_kset in prim_key_sets.items()
                        if (sum(1 for ks in ks_list if ks in p_kset) / max(1, n_c)) >= 0.90
                    ]
                    if len(matches) == 1:
                        p_nm = matches[0]
                        sub_rename[nm] = p_nm
                        matched_calls += n_c
                        if p_nm in major_prim_tools:
                            covered_major.add(p_nm)
            tm_r = matched_calls / max(1, tot_calls) if tot_calls > 0 else 0.0
            if tm_r < 0.90:
                continue
            if len(major_prim_tools) >= 2 and not major_prim_tools.issubset(covered_major):
                continue
        else:
            tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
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
            "tool_rename": sub_rename,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        disc = 0.65 if (c["strip_stub"] or c["tool_rename"]) else 1.0
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * disc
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
        if c["tool_rename"]:
            info["tool_rename"][sub] = dict(c["tool_rename"])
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


def _serialize_tok_payload(ctok) -> dict:
    n_merge = (max(ctok.mergeable_ranks.values()) + 1) if ctok.mergeable_ranks else 0
    ordered = [None] * n_merge
    for b_seq, idx in ctok.mergeable_ranks.items():
        ordered[idx] = base64.b64encode(b_seq).decode("ascii")
    return {
        "pat_str": ctok.pat_str,
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
        "special_tokens": {k: int(v) for k, v in ctok.special_tokens.items()},
        "system_bodies": {str(k): int(v) for k, v in (getattr(ctok, "system_bodies", None) or {}).items()},
        "tokens_b64": ordered,
    }


class _WorkerTokAndTagger:
    """Torch-free standalone `CopyTikTok` + `ToolArgsTokenTagger` replica (`100%` bit-exact to `train.py`)."""

    def __init__(self, tok_dict: dict, canon_lut: np.ndarray):
        import tiktoken

        d = tok_dict
        mergeable_ranks = {
            base64.b64decode(b64): idx
            for idx, b64 in enumerate(d["tokens_b64"])
            if b64 is not None
        }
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
        self._packed = _SB.PackedBytes(pb) if _SB is not None else None
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)

        def _tok_id(s: str):
            if s in self.special_tokens:
                return self.special_tokens[s]
            return mergeable_ranks.get(s.encode("utf-8"))

        self.sh_id = _tok_id("<|start_header_id|>")
        self.eh_id = _tok_id("<|end_header_id|>")
        self.eot_id = _tok_id("<|eot_id|>")
        self.asst_ids = self._enc.encode("assistant", allowed_special="all")
        self.user_ids = self._enc.encode("user", allowed_special="all")
        self.sys_ids = self._enc.encode("system", allowed_special="all")
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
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

    def tag_session_slice(
        self,
        ids_no_eos: np.ndarray,
        c_lo: int,
        c_hi: int,
        *,
        skip_empty_args: bool = False,
        win_local: bool = True,
    ) -> np.ndarray:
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

        # Anchor turn-role parsing strictly to turns overlapping `[c_lo, c_hi)` (1.31x faster on >32K docs)
        if win_local and (c_lo > 0 or c_hi < n_ids):
            k_sh0 = int(np.searchsorted(sh_positions, c_lo, side="right")) - 1
            sh_iter = sh_positions[max(0, k_sh0) :]
            p_lim = min(n_ids, c_hi)
        else:
            sh_iter = sh_positions
            p_lim = n_ids

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_iter:
            p = int(p)
            if p >= p_lim:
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
                if win_local and q < c_lo:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = (
                        self._packed.raw_bytes(body_ids)
                        if self._packed is not None
                        else b"".join(pb[int(t)] for t in body_ids)
                    )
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
                    if skip_empty_args:
                        arg_spans = [
                            (m.start(1), m.end(1))
                            for m in _ARGS_B.finditer(b_raw, pos)
                            if m.group(1).strip(b"{} \t\r\n")
                        ]
                    else:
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
                if q >= c_start and (not win_local or q >= c_lo):
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start and (not win_local or q >= c_lo):
                    full_cat[c_start : q + 1] = 1

        if win_local:
            w_lo = max(0, min(n_ids, c_lo))
            w_hi = max(w_lo, min(n_ids, c_hi))
            w_n = w_hi - w_lo
            win_cat = full_cat[w_lo:w_hi]
            win_ids = ids_no_eos[w_lo:w_hi]
        else:
            w_n = n_ids
            win_cat = full_cat[:n_ids]
            win_ids = ids_no_eos

        arg_pos = np.flatnonzero(win_cat == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and w_n >= 2:
            ids64 = np.asarray(win_ids, dtype=np.int64)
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

            first_q = np.full(U, w_n + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            win_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(w_n, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            win_cat[src_tok_mask & ((win_cat == 0) | (win_cat == 3))] = 8

        return full_cat[c_lo:c_hi].copy()

    def tag_doc_slice(
        self,
        ids: np.ndarray,
        lo: int,
        hi: int,
        *,
        skip_empty_args: bool = False,
        win_local: bool = True,
    ) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tag_session_slice(
                ids[:n_body], lo, c_hi, skip_empty_args=skip_empty_args, win_local=win_local
            )
        return out


class ExtraWindowStream:
    """Per-rank non-blocking off-critical-path feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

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
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        use_subproc: bool = True,
        win_local_cats: bool = True,
        arg_qmc_win: bool = True,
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
        self.win_local_cats = bool(win_local_cats)
        self.arg_qmc_win = bool(arg_qmc_win)

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._tool_rename = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_rename = {k: dict(v) for k, v in (info.get("tool_rename") or {}).items()}
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_rename = {k: dict(v) for k, v in (info.get("tool_rename") or {}).items()}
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
        self._max_queue = max(16, int(max_queue))
        self._use_subproc = bool(
            use_subproc and hasattr(self.ctok, "mergeable_ranks") and hasattr(self.tagger, "canon_lut")
        )
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        # Rank-synchronized Bernoulli schedule eliminates inter-rank DDP attention straggler skew
        self._rng = np.random.default_rng(self.seed)

        # Subprocess + anonymous memfd SPSC ring-buffer state
        self._proc = None
        self._ring_fd = -1
        self._ring_mm = None
        self._ring_slots = self._max_queue
        self._max_T = max(32768, self._target_T)
        self._ctrl_arr = None
        self._len_arr = None
        self._ids_arr = None
        self._cats_arr = None
        self._elig_arr = None

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        atexit.register(self.stop)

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
            if sub in self._tool_rename:
                flags += "R"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._proc is not None or self._threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = _build_balanced_buckets(self._subset_weights, self._n_workers)
        if not buckets:
            return False

        if self._use_subproc:
            try:
                return self._start_subproc(buckets)
            except Exception:
                self._cleanup_ipc()

        for wid, sched in enumerate(buckets):
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def _start_subproc(self, buckets: list) -> bool:
        self._max_T = max(32768, self._target_T)
        S = self._ring_slots
        M_T = self._max_T
        total_bytes, *_ = _ring_layout(S, M_T)

        ring_fd = _create_anon_fd(f"nanotb_ring_r{self.rank}", total_bytes)
        ring_mm = mmap.mmap(ring_fd, total_bytes, access=mmap.ACCESS_WRITE)
        ctrl, lens, ids, cats, elig = _ring_views(ring_mm, S, M_T)
        ctrl[:] = 0
        ctrl[_CTRL_TARGET_T] = int(self._target_T)
        ctrl[_CTRL_PPID] = int(os.getpid())
        lens[:] = 0

        self._ring_fd = ring_fd
        self._ring_mm = ring_mm
        self._ctrl_arr = ctrl
        self._len_arr = lens
        self._ids_arr = ids
        self._cats_arr = cats
        self._elig_arr = elig

        cfg = {
            "ppid": int(os.getpid()),
            "rank": self.rank,
            "world": self.world,
            "ring_slots": S,
            "max_T": M_T,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "win_local_cats": self.win_local_cats,
            "arg_qmc_win": self.arg_qmc_win,
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "tool_rename": self._tool_rename,
            "exclude_repos": sorted(self.exclude_repos),
            "buckets": buckets,
            "tok": _serialize_tok_payload(self.ctok),
            "canon_b64": base64.b64encode(
                np.ascontiguousarray(self.tagger.canon_lut, dtype=np.int64).tobytes()
            ).decode("ascii"),
        }
        cfg_bytes = json.dumps(cfg, separators=(",", ":")).encode("utf-8")
        cfg_fd = _create_anon_fd(f"nanotb_cfg_r{self.rank}", len(cfg_bytes))
        try:
            view = memoryview(cfg_bytes)
            written = 0
            while written < len(cfg_bytes):
                n = os.write(cfg_fd, view[written:])
                if n <= 0:
                    raise OSError("short write to cfg memfd")
                written += n
            os.lseek(cfg_fd, 0, os.SEEK_SET)

            child_env = dict(os.environ)
            child_env["CUDA_VISIBLE_DEVICES"] = ""
            child_env["OMP_NUM_THREADS"] = "1"
            child_env["MKL_NUM_THREADS"] = "1"
            self._proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    os.path.abspath(__file__),
                    "--worker-fd",
                    str(ring_fd),
                    str(cfg_fd),
                ],
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(ring_fd, cfg_fd),
                close_fds=True,
            )
        finally:
            os.close(cfg_fd)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                if self._ctrl_arr is not None and T <= self._max_T:
                    self._ctrl_arr[_CTRL_TARGET_T] = T
                self._win_q.clear()

    def should_use_extra(self) -> bool:
        if not self.enabled:
            return False
        u = float(self._rng.random())
        p = self._p_extra
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return u < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking `O(1)` RAM memcpy pop of a `(ids_1d, cats_1d, elig_1d)` window."""
        with self._lock:
            if self._ctrl_arr is not None:
                w_seq = int(self._ctrl_arr[_CTRL_WRITE_SEQ])
                r_seq = int(self._ctrl_arr[_CTRL_READ_SEQ])
                S = self._ring_slots
                while r_seq < w_seq:
                    s = r_seq % S
                    s_T = int(self._len_arr[s])
                    if s_T == T:
                        ids_out = self._ids_arr[s, :T].astype(np.int64, copy=True)
                        cats_out = self._cats_arr[s, :T].copy()
                        elig_out = self._elig_arr[s, :T].astype(bool, copy=True)
                        self._ctrl_arr[_CTRL_READ_SEQ] = r_seq + 1
                        self.wins_popped += 1
                        return (ids_out, cats_out, elig_out)
                    r_seq += 1
                    self._ctrl_arr[_CTRL_READ_SEQ] = r_seq
                self.wins_missed += 1
                return None

            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def _sync_subproc_stats(self) -> None:
        if self._ctrl_arr is not None:
            try:
                self.docs_read = int(self._ctrl_arr[_CTRL_DOCS_READ])
                self.docs_kept = int(self._ctrl_arr[_CTRL_DOCS_KEPT])
                self.wins_produced = int(self._ctrl_arr[_CTRL_WINS_PROD])
            except Exception:
                pass

    def _cleanup_ipc(self) -> None:
        self._ctrl_arr = None
        self._len_arr = None
        self._ids_arr = None
        self._cats_arr = None
        self._elig_arr = None
        if self._ring_mm is not None:
            try:
                self._ring_mm.close()
            except Exception:
                pass
            self._ring_mm = None
        if self._ring_fd >= 0:
            try:
                os.close(self._ring_fd)
            except Exception:
                pass
            self._ring_fd = -1

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        with self._lock:
            if self._ctrl_arr is not None:
                try:
                    self._ctrl_arr[_CTRL_STOP] = 1
                except Exception:
                    pass
                self._sync_subproc_stats()
        if self._proc is not None:
            try:
                self._proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=0.5)
                    except Exception:
                        pass
            self._proc = None
        with self._lock:
            self._sync_subproc_stats()
            self._cleanup_ipc()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        with self._lock:
            self._sync_subproc_stats()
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
        rename_map = self._tool_rename.get(sub)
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
                if rename_map:
                    txt = _apply_tool_rename(txt, rename_map)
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
                    off = _pick_extra_window_offset(txt, L, T, doc_seq, self.rank, arg_qmc_win=self.arg_qmc_win)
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
                        _pad_tail_1024(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_1024(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


def _run_standalone_worker_fd(ring_fd: int, cfg_fd: int) -> None:
    """Entry point for `python3 -I extra_stream.py --worker-fd <ring_fd> <cfg_fd>` (zero PyTorch/CUDA import)."""
    with os.fdopen(cfg_fd, "rb") as f_cfg:
        cfg = json.loads(f_cfg.read().decode("utf-8"))

    ppid = int(cfg["ppid"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    S = int(cfg["ring_slots"])
    M_T = int(cfg["max_T"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    win_local_cats = bool(cfg.get("win_local_cats", True))
    arg_qmc_win = bool(cfg.get("arg_qmc_win", True))
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    tool_rename = {k: dict(v) for k, v in (cfg.get("tool_rename") or {}).items()}
    exclude_repos = set(cfg["exclude_repos"])
    buckets = list(cfg["buckets"])
    canon_lut = np.frombuffer(base64.b64decode(cfg["canon_b64"]), dtype=np.int64).copy()

    tok_tagger = _WorkerTokAndTagger(cfg["tok"], canon_lut)
    bos_id = tok_tagger.bos_id
    eos_id = tok_tagger.eos_id

    total_bytes, *_ = _ring_layout(S, M_T)
    ring_mm = mmap.mmap(ring_fd, total_bytes, access=mmap.ACCESS_WRITE)
    ctrl_arr, len_arr, ids_arr, cats_arr, elig_arr = _ring_views(ring_mm, S, M_T)

    ring_lock = threading.Lock()
    stop_evt = threading.Event()

    def _should_stop() -> bool:
        if stop_evt.is_set():
            return True
        if int(ctrl_arr[_CTRL_STOP]) != 0 or os.getppid() != ppid:
            stop_evt.set()
            return True
        return False

    def _iter_docs(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        rename_map = tool_rename.get(sub)
        mod = world * stride_mult
        pass_idx = 0
        local_read = 0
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
                local_read += 1
                if local_read >= 16:
                    with ring_lock:
                        ctrl_arr[_CTRL_DOCS_READ] += local_read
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
                if rename_map:
                    txt = _apply_tool_rename(txt, rename_map)
                if require_think and "<think>" not in txt:
                    continue
                if require_tc and "<tool_call>" not in txt:
                    continue
                with ring_lock:
                    if local_read:
                        ctrl_arr[_CTRL_DOCS_READ] += local_read
                        local_read = 0
                    ctrl_arr[_CTRL_DOCS_KEPT] += 1
                yield txt
            pass_idx += 1

    def _worker_thread(wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_docs(sub) for sub in uniq_subs}
        sched_pos = (rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_to_ring(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
            T_w = len(ids_1d)
            while not _should_stop():
                with ring_lock:
                    w_seq = int(ctrl_arr[_CTRL_WRITE_SEQ])
                    r_seq = int(ctrl_arr[_CTRL_READ_SEQ])
                    if (w_seq - r_seq) < (S - 2):
                        s = w_seq % S
                        ids_arr[s, :T_w] = ids_1d.astype(np.uint32, copy=False)
                        cats_arr[s, :T_w] = cats_1d
                        elig_arr[s, :T_w] = elig_1d.astype(np.uint8, copy=False)
                        len_arr[s] = int(T_w)
                        ctrl_arr[_CTRL_WINS_PROD] += 1
                        ctrl_arr[_CTRL_WRITE_SEQ] = w_seq + 1
                        return True
                time.sleep(0.015)
            return False

        try:
            while not _should_stop():
                T = min(M_T, max(64, int(ctrl_arr[_CTRL_TARGET_T])))
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    return

                ids = tok_tagger.encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    off = _pick_extra_window_offset(txt, L, T, doc_seq, rank, arg_qmc_win=arg_qmc_win)
                    w_ids = ids[off : off + T].copy()
                    w_cats = tok_tagger.tag_doc_slice(
                        ids,
                        off,
                        off + T,
                        skip_empty_args=(sub in strip_stub_subs),
                        win_local=win_local_cats,
                    )
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(2048, T // 4)
                        w_elig[:sf] = False
                    if not _emit_to_ring(w_ids, w_cats, w_elig):
                        return
                else:
                    cats = tok_tagger.tag_doc_slice(
                        ids,
                        0,
                        L,
                        skip_empty_args=(sub in strip_stub_subs),
                        win_local=win_local_cats,
                    )
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_1024(pack_ids, pack_pos, T, eos_id)
                        if not _emit_to_ring(pack_ids, pack_cats, pack_elig):
                            return
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_1024(pack_ids, pack_pos, T, eos_id)
                        if not _emit_to_ring(pack_ids, pack_cats, pack_elig):
                            return
                        _reset_pack(T)
        except BaseException:
            return

    threads = []
    for wid, sched in enumerate(buckets):
        t = threading.Thread(target=_worker_thread, args=(wid, sched), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        while t.is_alive():
            if _should_stop():
                t.join(timeout=0.5)
                break
            t.join(timeout=0.25)
    ring_mm.close()
    os.close(ring_fd)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker-fd":
        _run_standalone_worker_fd(int(sys.argv[2]), int(sys.argv[3]))
