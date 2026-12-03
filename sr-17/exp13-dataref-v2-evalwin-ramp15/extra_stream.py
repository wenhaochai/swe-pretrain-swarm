"""Zero-GIL OS-subprocess + lock-free SPSC `mmap` ring-buffer `<train_dir>/extra/` feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory concurrently, selecting only schema-isomorphic subsets (matching
  `<think>` usage and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting
  stride flags, and empty-argument stub-turn stripping purely from runtime statistics.
- Zero GIL contention inside `train.py`: each rank spawns ONE lightweight `python -I -B -u` OS worker subprocess
  (`subprocess.Popen(..., start_new_session=False)`) that streams `.jsonl.gz` via C `zlib.decompressobj(31)` 1 MiB
  chunks, tokenizes with bit-exact `_LiteCopyTikTok`, 9-category tags with bit-exact `_LiteTagger`, packs `<T`
  trajectories via K=4 Best-Fit buffers, and writes `(ids_u16, cats_u8, elig_u8)` slots into a per-rank SPSC `mmap`
  ring buffer (`N_SLOTS=224`). `try_pop_window(T)` in `train.py` is a lock-free ~25 us `mmap` slice copy.
- Process-group & leak safety: worker stays in the run's process group (`start_new_session=False`), checks both
  `ctrl[STOP_FLAG]` and `os.getppid() != ppid` every iteration, and is explicitly terminated, reaped, and unlinked
  on WSD cooldown (`stop()`), `finally:`, and `atexit`.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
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
import time
import weakref
import zlib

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

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

# SPSC mmap control indices (`int64[8]`)
_CTRL_WRITE_SEQ = 0
_CTRL_READ_SEQ = 1
_CTRL_STOP = 2
_CTRL_TARGET_T = 3
_CTRL_DOCS_READ = 4
_CTRL_DOCS_KEPT = 5
_CTRL_WINS_PROD = 6
_CTRL_READY = 7

_ACTIVE_STREAMS = weakref.WeakSet()


def cleanup_all() -> None:
    for st in list(_ACTIVE_STREAMS):
        try:
            st.stop()
        except Exception:
            pass


atexit.register(cleanup_all)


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
        ids[pos:T] = eos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id


def _open_gz_lines(path: str, chunk_bytes: int = 1 << 20):
    """Yield raw byte lines from a `.jsonl.gz` file via C `zlib.decompressobj(31)` 1 MiB chunks."""
    try:
        with open(path, "rb") as f:
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            rem = b""
            eof = False
            while not eof:
                comp = f.read(chunk_bytes)
                if not comp:
                    eof = True
                    out = decomp.flush()
                else:
                    out = decomp.decompress(comp)
                    while decomp.eof and decomp.unused_data:
                        unused = decomp.unused_data
                        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        out += decomp.decompress(unused)
                if not out and not eof:
                    continue
                data = rem + out if rem else out
                parts = data.split(b"\n")
                if eof:
                    rem = b""
                    for ln in parts:
                        if ln:
                            yield ln
                else:
                    rem = parts.pop()
                    for ln in parts:
                        if ln:
                            yield ln
        return
    except Exception:
        pass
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
    try:
        for ln in _open_gz_lines(path, chunk_bytes=256 * 1024):
            out.append(ln)
            if len(out) >= max_lines:
                return out
        if out:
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
    """Dataset-agnostic parallel runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets."""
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

    sub_jobs = []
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
            sub_jobs.append((sub, gz_path))

    # Sample primary + all subset `.jsonl.gz` headers concurrently across threads
    n_io = min(10, max(1, len(sub_jobs) + (1 if prim_path else 0)))
    with ThreadPoolExecutor(max_workers=n_io) as pool:
        prim_fut = pool.submit(_sample_gz_lines, prim_path, primary_sample_lines) if prim_path is not None else None
        sub_futs = [(sub, gz_path, pool.submit(_sample_gz_lines, gz_path, subset_sample_lines)) for sub, gz_path in sub_jobs]
        prim_lines = prim_fut.result() if prim_fut is not None else []
        sub_samples = [(sub, gz_path, fut.result()) for sub, gz_path, fut in sub_futs]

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


class _LiteCopyTikTok:
    """Zero-torch bit-exact replica of `model.CopyTikTok` for the detached worker subprocess."""

    def __init__(self, tok_cfg: dict):
        import tiktoken

        self.pat_str = tok_cfg["pat_str"]
        self.mergeable_ranks = tok_cfg["mergeable_ranks"]
        self.special_tokens = tok_cfg["special_tokens"]
        self.system_bodies = tok_cfg["system_bodies"]
        self.vocab_size = int(tok_cfg["vocab_size"])
        self.bos_id = int(tok_cfg["bos_id"])
        self.eos_id = int(tok_cfg["eos_id"])
        self.system_header = tok_cfg["system_header"]
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self._header_ids = list(tok_cfg["header_ids"])

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        hdr = self.system_header
        if self.system_bodies and text.startswith(hdr, start):
            start_body = start + len(hdr)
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
    """Zero-torch bit-exact replica of `train.ToolArgsTokenTagger` using fast `map(pb.__getitem__, tolist())`."""

    def __init__(self, tag_cfg: dict):
        self.pb = tag_cfg["pb"]
        self.pb_lens = tag_cfg["pb_lens"]
        self.sh_id = tag_cfg["sh_id"]
        self.eh_id = tag_cfg["eh_id"]
        self.eot_id = tag_cfg["eot_id"]
        self.asst_ids = tag_cfg["asst_ids"]
        self.user_ids = tag_cfg["user_ids"]
        self.sys_ids = tag_cfg["sys_ids"]
        self.canon_lut = tag_cfg["canon_lut"]
        self.enabled = bool(tag_cfg["enabled"])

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

        for p in sh_positions.tolist():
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


def _pick_shm_base_dir(explicit_dir: str = None) -> str:
    """Prefer RAM-backed `/dev/shm` (`> 2 GiB` free) to avoid network-GPFS `mmap` page-fault stalls."""
    if explicit_dir and os.path.isdir(explicit_dir) and os.access(explicit_dir, os.W_OK):
        return explicit_dir
    shm = "/dev/shm"
    try:
        if os.path.isdir(shm) and os.access(shm, os.W_OK):
            if shutil.disk_usage(shm).free > (2 << 30):
                return shm
    except Exception:
        pass
    return None


class ExtraWindowStream:
    """Per-rank detached-subprocess SPSC `/dev/shm` `mmap` feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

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
        max_queue: int = 224,
        target_T: int = 32768,
        max_T: int = 32768,
        mmap_base_dir: str = None,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        eval_aligned_win: bool = True,
        ctx_hard_warmup: int = 128,
        ctx_warmup: int = 2048,
        ctx_ramp_min: float = 0.25,
        win_qmc_pow: float = 1.25,
        win_qmc_eps: float = 0.05,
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
        self.eval_aligned_win = bool(eval_aligned_win)
        self.ctx_hard_warmup = max(0, int(ctx_hard_warmup))
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.ctx_ramp_min = float(max(0.02, min(1.0, float(ctx_ramp_min))))
        self.win_qmc_pow = float(max(0.0, float(win_qmc_pow)))
        self.win_qmc_eps = float(max(1e-4, float(win_qmc_eps)))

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
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._ring_T = max(int(target_T), int(max_T))
        self._n_workers = max(1, min(int(n_workers), max(1, len(self._subset_weights))))
        self._slots_per_worker = max(12, (max(16, int(max_queue)) + self._n_workers - 1) // self._n_workers)
        self._ids_dtype = np.uint16 if int(ctok.vocab_size) <= 65535 else np.uint32
        self._mmap_base_dir = mmap_base_dir
        self._mmap_dir = None
        self._workers = []
        self._worker_sched = [0]
        self._rr_idx = int(rank)

        # Rank-synchronized RNG so all 8 DDP ranks sample `extra` at the same steps
        # (matching sequence attention work across ranks while reading disjoint `.jsonl.gz` lines).
        self._rng = np.random.default_rng(self.seed + 7919)

        # Telemetry snapshots (preserved across `stop()`)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

        _ACTIVE_STREAMS.add(self)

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

    def _sync_telemetry(self) -> None:
        if self._workers:
            dr = dk = wp = 0
            for w in self._workers:
                ctrl = w.get("ctrl")
                if ctrl is not None:
                    try:
                        dr += int(ctrl[_CTRL_DOCS_READ])
                        dk += int(ctrl[_CTRL_DOCS_KEPT])
                        wp += int(ctrl[_CTRL_WINS_PROD])
                    except Exception:
                        pass
            self.docs_read = dr
            self.docs_kept = dk
            self.wins_produced = wp

    def _partition_subsets(self):
        """Greedy LPT partition of `(sub, weight)` across `self._n_workers` so workers read disjoint `.jsonl.gz` files."""
        k = self._n_workers
        if k <= 1:
            sched = []
            for sub, w in self._subset_weights:
                sched.extend([sub] * int(w))
            return [(sched, sum(int(w) for _, w in self._subset_weights))]
        bins = [[] for _ in range(k)]
        loads = [0] * k
        ordered = sorted(self._subset_weights, key=lambda x: (-int(x[1]), x[0]))
        for sub, w in ordered:
            bi = min(range(k), key=lambda i: (loads[i], i))
            bins[bi].append((sub, int(w)))
            loads[bi] += int(w)
        out = []
        for bi in range(k):
            if not bins[bi]:
                continue
            # Preserve original subset order within each worker's schedule
            b_map = dict(bins[bi])
            sched = []
            for sub, _ in self._subset_weights:
                if sub in b_map:
                    sched.extend([sub] * b_map[sub])
            out.append((sched, loads[bi]))
        return out

    def start(self) -> bool:
        if not self.enabled:
            return False
        if self._workers and any(w["proc"] is not None and w["proc"].poll() is None for w in self._workers):
            return True

        base_d = _pick_shm_base_dir(self._mmap_base_dir)
        self._mmap_dir = tempfile.mkdtemp(prefix=f"extra_r{self.rank}_", dir=base_d)

        sys_hdr = getattr(self.ctok, "_system_header", "<|start_header_id|>system<|end_header_id|>")
        hdr_ids = list(getattr(self.ctok, "_header_ids", ()))
        if not hdr_ids and hasattr(self.ctok, "_enc"):
            hdr_ids = list(self.ctok._enc.encode(sys_hdr, allowed_special="all"))

        shared_tok_tag = {
            "tok_cfg": {
                "pat_str": self.ctok.pat_str,
                "mergeable_ranks": self.ctok.mergeable_ranks,
                "special_tokens": self.ctok.special_tokens,
                "system_bodies": getattr(self.ctok, "system_bodies", {}),
                "vocab_size": int(self.ctok.vocab_size),
                "bos_id": self.bos_id,
                "eos_id": self.eos_id,
                "system_header": sys_hdr,
                "header_ids": hdr_ids,
            },
            "tag_cfg": {
                "pb": list(self.tagger.pb),
                "pb_lens": np.asarray(self.tagger.pb_lens, dtype=np.int64),
                "sh_id": self.tagger.sh_id,
                "eh_id": self.tagger.eh_id,
                "eot_id": self.tagger.eot_id,
                "asst_ids": list(self.tagger.asst_ids),
                "user_ids": list(self.tagger.user_ids),
                "sys_ids": list(self.tagger.sys_ids),
                "canon_lut": np.asarray(self.tagger.canon_lut, dtype=np.int64),
                "enabled": bool(self.tagger.enabled),
            },
        }
        shared_tok_path = os.path.join(self._mmap_dir, "shared_tok_tag.pkl")
        with open(shared_tok_path, "wb") as f_sh:
            pickle.dump(shared_tok_tag, f_sh, protocol=pickle.HIGHEST_PROTOCOL)

        worker_env = dict(os.environ)
        worker_env["OMP_NUM_THREADS"] = "1"
        worker_env["OPENBLAS_NUM_THREADS"] = "1"
        worker_env["MKL_NUM_THREADS"] = "1"
        worker_env["RAYON_NUM_THREADS"] = "1"

        part = self._partition_subsets()
        n_slots = self._slots_per_worker
        self._workers = []
        w_loads = []

        for wid, (w_sched, w_load) in enumerate(part):
            ctrl_path = os.path.join(self._mmap_dir, f"ctrl_w{wid}.i64")
            slot_t_path = os.path.join(self._mmap_dir, f"slot_t_w{wid}.i32")
            ids_path = os.path.join(self._mmap_dir, f"ids_w{wid}.bin")
            cats_path = os.path.join(self._mmap_dir, f"cats_w{wid}.u8")
            elig_path = os.path.join(self._mmap_dir, f"elig_w{wid}.u8")

            ctrl = np.memmap(ctrl_path, dtype=np.int64, mode="w+", shape=(8,))
            ctrl[:] = 0
            ctrl[_CTRL_TARGET_T] = self._target_T

            slot_t = np.memmap(slot_t_path, dtype=np.int32, mode="w+", shape=(n_slots,))
            slot_t[:] = 0

            ids_ring = np.memmap(ids_path, dtype=self._ids_dtype, mode="w+", shape=(n_slots, self._ring_T))
            cats_ring = np.memmap(cats_path, dtype=np.uint8, mode="w+", shape=(n_slots, self._ring_T))
            elig_ring = np.memmap(elig_path, dtype=np.uint8, mode="w+", shape=(n_slots, self._ring_T))

            w_sub_paths = {s: self._subset_paths[s] for s in set(w_sched)}
            cfg = {
                "ppid": os.getpid(),
                "wid": wid,
                "rank": self.rank,
                "world": self.world,
                "seed": self.seed,
                "n_slots": n_slots,
                "ring_T": self._ring_T,
                "ids_dtype": "u16" if self._ids_dtype == np.uint16 else "u32",
                "ctrl_path": ctrl_path,
                "slot_t_path": slot_t_path,
                "ids_path": ids_path,
                "cats_path": cats_path,
                "elig_path": elig_path,
                "sched": w_sched,
                "subset_paths": w_sub_paths,
                "lang_sorted_subs": set(self._lang_sorted_subs),
                "strip_stub_subs": set(self._strip_stub_subs),
                "exclude_repos": set(self.exclude_repos),
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "lang_sorted_stride": self.lang_sorted_stride,
                "eval_aligned_win": self.eval_aligned_win,
                "ctx_hard_warmup": self.ctx_hard_warmup,
                "ctx_warmup": self.ctx_warmup,
                "ctx_ramp_min": self.ctx_ramp_min,
                "win_qmc_pow": self.win_qmc_pow,
                "win_qmc_eps": self.win_qmc_eps,
                "shared_tok_path": shared_tok_path,
            }
            cfg_path = os.path.join(self._mmap_dir, f"worker_cfg_w{wid}.pkl")
            with open(cfg_path, "wb") as f_cfg:
                pickle.dump(cfg, f_cfg, protocol=pickle.HIGHEST_PROTOCOL)

            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-u", os.path.abspath(__file__), "--extra-worker", cfg_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=worker_env,
                start_new_session=False,
                close_fds=True,
            )
            self._workers.append(
                {
                    "proc": proc,
                    "ctrl": ctrl,
                    "slot_t": slot_t,
                    "ids_ring": ids_ring,
                    "cats_ring": cats_ring,
                    "elig_ring": elig_ring,
                    "n_slots": n_slots,
                }
            )
            w_loads.append(max(1, int(w_load)))

        if len(w_loads) == 2 and w_loads[0] == w_loads[1]:
            self._worker_sched = [0, 1]
        else:
            ws = []
            for wid, wl in enumerate(w_loads):
                ws.extend([wid] * wl)
            self._worker_sched = ws if ws else [0]
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T and T <= self._ring_T:
            self._target_T = T
            for w in self._workers:
                ctrl = w.get("ctrl")
                if ctrl is not None:
                    ctrl[_CTRL_TARGET_T] = T

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def _try_pop_from_worker(self, w: dict, T: int):
        ctrl = w.get("ctrl")
        if ctrl is None:
            return None
        n_slots = w["n_slots"]
        slot_t = w["slot_t"]
        w_seq = int(ctrl[_CTRL_WRITE_SEQ])
        r_seq = int(ctrl[_CTRL_READ_SEQ])
        while r_seq < w_seq:
            slot = r_seq % n_slots
            if int(slot_t[slot]) == T:
                ids_1d = w["ids_ring"][slot, :T].astype(np.int64)
                cats_1d = w["cats_ring"][slot, :T].copy()
                elig_1d = w["elig_ring"][slot, :T].copy()
                ctrl[_CTRL_READ_SEQ] = r_seq + 1
                self.wins_popped += 1
                return ids_1d, cats_1d, elig_1d
            r_seq += 1
            ctrl[_CTRL_READ_SEQ] = r_seq
        return None

    def try_pop_window(self, T: int):
        """Strictly non-blocking lock-free SPSC `/dev/shm` pop of `(ids_1d, cats_1d, elig_1d)` of exact length `T`."""
        nw = len(self._workers)
        if nw == 0:
            self.wins_missed += 1
            return None
        T = int(T)
        ws = self._worker_sched
        primary_wid = ws[self._rr_idx % len(ws)]
        self._rr_idx += 1
        res = self._try_pop_from_worker(self._workers[primary_wid], T)
        if res is not None:
            return res
        for off in range(1, nw):
            res = self._try_pop_from_worker(self._workers[(primary_wid + off) % nw], T)
            if res is not None:
                return res
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._sync_telemetry()
        for w in self._workers:
            ctrl = w.get("ctrl")
            if ctrl is not None:
                try:
                    ctrl[_CTRL_STOP] = 1
                except Exception:
                    pass
        for w in self._workers:
            proc = w.get("proc")
            if proc is not None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
                w["proc"] = None
        self._sync_telemetry()
        for w in self._workers:
            w["ctrl"] = None
            w["slot_t"] = None
            w["ids_ring"] = None
            w["cats_ring"] = None
            w["elig_ring"] = None
        self._workers = []
        if self._mmap_dir is not None:
            shutil.rmtree(self._mmap_dir, ignore_errors=True)
            self._mmap_dir = None

    def stats_str(self) -> str:
        self._sync_telemetry()
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )


def _worker_entry(cfg_path: str) -> None:
    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    with open(cfg["shared_tok_path"], "rb") as f_sh:
        tok_tag = pickle.load(f_sh)

    ppid = int(cfg["ppid"])
    wid = int(cfg.get("wid", 0))
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    n_slots = int(cfg["n_slots"])
    ring_T = int(cfg["ring_T"])
    ids_dtype = np.uint16 if cfg["ids_dtype"] == "u16" else np.uint32

    ctrl = np.memmap(cfg["ctrl_path"], dtype=np.int64, mode="r+", shape=(8,))
    slot_t = np.memmap(cfg["slot_t_path"], dtype=np.int32, mode="r+", shape=(n_slots,))
    ids_ring = np.memmap(cfg["ids_path"], dtype=ids_dtype, mode="r+", shape=(n_slots, ring_T))
    cats_ring = np.memmap(cfg["cats_path"], dtype=np.uint8, mode="r+", shape=(n_slots, ring_T))
    elig_ring = np.memmap(cfg["elig_path"], dtype=np.uint8, mode="r+", shape=(n_slots, ring_T))

    ctok = _LiteCopyTikTok(tok_tag["tok_cfg"])
    tagger = _LiteTagger(tok_tag["tag_cfg"])
    bos_id = ctok.bos_id
    eos_id = ctok.eos_id

    sched = list(cfg["sched"])
    if not sched:
        return
    subset_paths = cfg["subset_paths"]
    lang_sorted_subs = cfg["lang_sorted_subs"]
    strip_stub_subs = cfg["strip_stub_subs"]
    exclude_repos = cfg["exclude_repos"]
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = int(cfg["lang_sorted_stride"])

    docs_read = 0
    docs_kept = 0
    wins_prod = 0

    def _should_stop() -> bool:
        return (int(ctrl[_CTRL_STOP]) != 0) or (os.getppid() != ppid)

    def _iter_subset_docs(sub: str):
        nonlocal docs_read, docs_kept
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
                docs_read += 1
                ctrl[_CTRL_DOCS_READ] = docs_read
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
                docs_kept += 1
                ctrl[_CTRL_DOCS_KEPT] = docs_kept
                yield txt
            pass_idx += 1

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

    def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _emit_ring_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int) -> bool:
        nonlocal wins_prod
        while not _should_stop():
            w_seq = int(ctrl[_CTRL_WRITE_SEQ])
            r_seq = int(ctrl[_CTRL_READ_SEQ])
            if (w_seq - r_seq) < (n_slots - 2):
                slot = w_seq % n_slots
                ids_ring[slot, :T] = ids_1d
                cats_ring[slot, :T] = cats_1d
                elig_ring[slot, :T] = elig_1d
                slot_t[slot] = T
                wins_prod += 1
                ctrl[_CTRL_DOCS_READ] = docs_read
                ctrl[_CTRL_DOCS_KEPT] = docs_kept
                ctrl[_CTRL_WINS_PROD] = wins_prod
                ctrl[_CTRL_WRITE_SEQ] = w_seq + 1
                return True
            time.sleep(0.02)
        return False

    # K=4 Best-Fit open packing buffers to eliminate early EOS-padding waste on `<T` sessions
    K_PACK = 4
    pack_T = 0
    pack_ids = []
    pack_cats = []
    pack_elig = []
    pack_pos = [0] * K_PACK

    def _reset_one_buf(b_i: int, T: int):
        pack_ids[b_i] = np.full(T, bos_id, dtype=ids_dtype)
        pack_cats[b_i] = np.zeros(T, dtype=np.uint8)
        pack_elig[b_i] = np.zeros(T, dtype=np.uint8)
        pack_pos[b_i] = 0

    def _reset_all_bufs(T: int):
        nonlocal pack_T, pack_ids, pack_cats, pack_elig, pack_pos
        pack_T = T
        pack_ids = [None] * K_PACK
        pack_cats = [None] * K_PACK
        pack_elig = [None] * K_PACK
        pack_pos = [0] * K_PACK
        for b_i in range(K_PACK):
            _reset_one_buf(b_i, T)

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = rank % len(sched)
    doc_seq = wid * 1000003
    ctrl[_CTRL_READY] = 1

    eval_aligned_win = bool(cfg.get("eval_aligned_win", True))
    cfg_hard_warm = max(0, int(cfg.get("ctx_hard_warmup", 128)))
    cfg_warm = max(0, int(cfg.get("ctx_warmup", 2048)))
    cfg_ramp_min = float(max(0.02, min(1.0, float(cfg.get("ctx_ramp_min", 0.25)))))
    cfg_qmc_pow = float(max(0.0, float(cfg.get("win_qmc_pow", 1.25))))
    cfg_qmc_eps = float(max(1e-4, float(cfg.get("win_qmc_eps", 0.05))))
    ramp_elig_cache = {}

    def _cropped_elig_u8(T: int) -> np.ndarray:
        out = ramp_elig_cache.get(T)
        if out is not None:
            return out
        arr = np.zeros(T, dtype=np.uint8)
        h_toks = min(cfg_hard_warm, max(1, T // 8))
        r_toks = min(max(h_toks, cfg_warm), max(h_toks, T // 4))
        h_end = min(T, 1 + h_toks)
        r_end = min(T, 1 + r_toks)
        if r_end > h_end:
            arr[h_end:r_end] = np.rint(
                np.linspace(cfg_ramp_min * 255.0, 255.0, r_end - h_end, endpoint=False)
            ).astype(np.uint8)
        if r_end < T:
            arr[r_end:T] = 255
        ramp_elig_cache[T] = arr
        return arr

    try:
        while not _should_stop():
            w_seq = int(ctrl[_CTRL_WRITE_SEQ])
            r_seq = int(ctrl[_CTRL_READ_SEQ])
            if (w_seq - r_seq) >= (n_slots - 2):
                time.sleep(0.02)
                continue

            T = min(ring_T, max(64, int(ctrl[_CTRL_TARGET_T])))
            if pack_T != T or not pack_ids:
                _reset_all_bufs(T)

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

            if L >= T:
                full_cats = _tag_doc_slice(ids, 0, L)
                if L == T:
                    w_ids = ids[:T].astype(ids_dtype, copy=False)
                    w_cats = full_cats
                    w_elig = np.full(T, 255, dtype=np.uint8)
                elif not eval_aligned_win:
                    warm_leg = min(max(0, cfg_warm), T // 4)
                    stride_leg = max(1, T - warm_leg)
                    n_win = (L - T + stride_leg - 1) // stride_leg + 1
                    u0 = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    w_sel = min(n_win - 1, int(u0 * n_win))
                    lo_s = 0 if w_sel == 0 else ((L - T) if (w_sel == n_win - 1) else (w_sel * stride_leg))
                    w_ids = ids[lo_s : lo_s + T].astype(ids_dtype, copy=False)
                    w_cats = full_cats[lo_s : lo_s + T].copy()
                    w_elig = np.full(T, 255, dtype=np.uint8)
                    if w_sel > 0 and warm_leg > 0:
                        w_elig[:warm_leg] = 0
                else:
                    L_sub = max(1, T - 1)
                    S_sub = max(1, L_sub // 2)
                    n_win = (L - L_sub + S_sub - 1) // S_sub + 1
                    h_toks = min(cfg_hard_warm, max(1, T // 8))
                    if cfg_qmc_pow > 0.0:
                        ps_arg = np.empty(L + 1, dtype=np.int32)
                        ps_arg[0] = 0
                        np.cumsum(
                            (2 * (full_cats == 6) + (full_cats == 7)).astype(np.int32),
                            out=ps_arg[1:],
                        )
                        masses = np.empty(n_win, dtype=np.float64)
                        for w_i in range(n_win):
                            if w_i == 0:
                                st_i, en_i = 1, T
                            elif w_i == n_win - 1:
                                st_i, en_i = (L - L_sub) + h_toks, L
                            else:
                                lo_i = w_i * S_sub
                                st_i, en_i = lo_i + h_toks, lo_i + L_sub
                            m_i = float(ps_arg[en_i] - ps_arg[st_i]) if en_i > st_i else 0.0
                            masses[w_i] = (m_i ** cfg_qmc_pow) if m_i > 0.0 else 0.0
                        mean_m = max(1.0, float(masses.mean()))
                        probs = masses + cfg_qmc_eps * mean_m
                        probs /= probs.sum()
                        cdf = np.cumsum(probs)
                        u0 = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                        w_sel = min(n_win - 1, int(np.searchsorted(cdf, u0, side="right")))
                    else:
                        u0 = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                        w_sel = min(n_win - 1, int(u0 * n_win))
                    if w_sel == 0:
                        w_ids = ids[:T].astype(ids_dtype, copy=False)
                        w_cats = full_cats[:T].copy()
                        w_elig = np.full(T, 255, dtype=np.uint8)
                    else:
                        lo_s = (L - L_sub) if (w_sel == n_win - 1) else (w_sel * S_sub)
                        w_ids = np.empty(T, dtype=ids_dtype)
                        w_ids[0] = bos_id
                        w_ids[1:] = ids[lo_s : lo_s + L_sub]
                        w_cats = np.zeros(T, dtype=np.uint8)
                        w_cats[1:] = full_cats[lo_s : lo_s + L_sub]
                        w_elig = _cropped_elig_u8(T)
                if not _emit_ring_window(w_ids, w_cats, w_elig, T):
                    break
            else:
                cats = _tag_doc_slice(ids, 0, L)
                # Best-Fit: pick fullest buffer with `pos + L <= T`
                best_b = -1
                best_used = -1
                for b_i in range(K_PACK):
                    u = pack_pos[b_i]
                    if u + L <= T and u > best_used:
                        best_used = u
                        best_b = b_i
                if best_b < 0:
                    # All buffers would overflow -> flush the fullest buffer
                    best_b = int(np.argmax(pack_pos))
                    if pack_pos[best_b] > 0:
                        _pad_tail_2048(pack_ids[best_b], pack_pos[best_b], T, eos_id)
                        if not _emit_ring_window(pack_ids[best_b], pack_cats[best_b], pack_elig[best_b], T):
                            break
                        _reset_one_buf(best_b, T)
                p0 = pack_pos[best_b]
                pack_ids[best_b][p0 : p0 + L] = ids
                pack_cats[best_b][p0 : p0 + L] = cats
                pack_elig[best_b][p0 : p0 + L] = 255
                p1 = p0 + L
                pack_pos[best_b] = p1
                if p1 >= T - 512:
                    _pad_tail_2048(pack_ids[best_b], p1, T, eos_id)
                    if not _emit_ring_window(pack_ids[best_b], pack_cats[best_b], pack_elig[best_b], T):
                        break
                    _reset_one_buf(best_b, T)
    except BaseException:
        return


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--extra-worker":
        _worker_entry(sys.argv[2])
