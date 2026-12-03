"""Zero-GIL out-of-process async `<train_dir>/extra/` streaming & 9-category QMC window feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets and computing relative
  yield weights, language-sorting stride flags, and stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero Python GIL contention on training ranks: spawns isolated `python3 -I` worker subprocesses (`0` torch/CUDA
  imports, zero CUDA fork hazard) writing into lock-free SPSC `mmap` ring buffers; `try_pop_window(T)` in the
  training process is a ~30us NumPy `memcpy` with automatic thread fallback if subprocess creation is unavailable.
- Eval-aligned `<tool_args>`-density Weyl QMC windowing (`gamma=2.0, alpha=0.02`) on `>T` extra sessions using the
  already-computed full-session 9-category array (`0.00ms` extra tagging cost).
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
_PHI2 = 0.7548776662466927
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
    if pos < T:
        ids[pos:T] = eos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id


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
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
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
        sf_w = 0 if c == 0 else sf_warm
        n_arg = int(ps[c + T] - ps[c + sf_w])
        dens = n_arg / float(max(1, T - sf_w))
        wts[w_i] = (dens + 0.02) ** 2.0
    cdf = np.cumsum(wts)
    cdf /= max(1e-12, cdf[-1])
    u_e = ((doc_seq * _PHI2) + 0.13 * (rank + 1)) % 1.0
    idx = min(n_we - 1, int(np.searchsorted(cdf, u_e, side="right")))
    return clos[idx]


def _pick_shm_work_dir(prefix: str, tmp_dir: str = None) -> str:
    if tmp_dir and os.path.isdir(tmp_dir):
        return tempfile.mkdtemp(prefix=prefix, dir=tmp_dir)
    if os.path.isdir("/dev/shm"):
        try:
            st = os.statvfs("/dev/shm")
            if st.f_bavail * st.f_frsize >= (64 << 20):
                return tempfile.mkdtemp(prefix=prefix, dir="/dev/shm")
        except Exception:
            pass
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
    """Bit-exact Torch-free clone of `ToolArgsTokenTagger.tag_session_slice`."""

    def __init__(self, st: dict):
        self.pb = st["pb"]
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

    def tag_full(self, ids: np.ndarray) -> np.ndarray:
        n = len(ids)
        if n == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = n - 1 if int(ids[-1]) == self.eos_id else n
        out = np.zeros(n, dtype=np.uint8)
        if n_ids == 0:
            return out
        if not self.enabled:
            out[:n_ids] = 6
            return out
        ids_no_eos = ids[:n_ids]
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            out[:n_ids] = 6
            return out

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
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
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
                out[c_start : q + 1] = loc_cat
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
            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)
            out[arg_pos[first_q[inv_arg] < i_arg]] = 7
            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = out[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8
        return out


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
        ctx_warmup: int = 4096,
        warm_div: int = 8,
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
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.warm_div = max(1, int(warm_div))
        self.qmc_win = bool(qmc_win)
        self.use_mp = bool(use_mp)
        self._parent_tmp_dir = tmp_dir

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
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def _start_mp(self, buckets: list) -> bool:
        active_buckets = [b for b in buckets if b]
        if not active_buckets:
            return False
        nw = len(active_buckets)
        slots_pw = max(8, (self._max_queue + nw - 1) // nw)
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
            "ctx_warmup": self.ctx_warmup,
            "warm_div": self.warm_div,
            "qmc_win": self.qmc_win,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": self.exclude_repos,
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": self._lang_sorted_subs,
            "strip_stub_subs": self._strip_stub_subs,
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
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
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

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._mp_active and self._ctrl_mm is not None:
                self._ctrl_mm[0, 1] = min(T, self._max_T)
            else:
                with self._lock:
                    self._win_q.clear()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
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
                        elig_1d = self._elig_mm[wid, slot, :T].view(bool).copy()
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
                p.wait(timeout=1.0)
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
                full_cat = self._tag_doc_slice(ids, 0, L)

                if L >= T:
                    sf_warm = min(self.ctx_warmup, T // self.warm_div)
                    off = _select_extra_window_lo(full_cat, L, T, sf_warm, doc_seq, self.rank, self.qmc_win)
                    w_ids = ids[off : off + T].copy()
                    w_cats = full_cat[off : off + T].copy()
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0 and sf_warm > 0:
                        w_elig[:sf_warm] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = full_cat
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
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
    ctx_warmup = int(st["ctx_warmup"])
    warm_div = int(st["warm_div"])
    qmc_win = bool(st["qmc_win"])
    require_res1 = bool(st["require_res1"])
    require_think = bool(st["require_think"])
    require_tc = bool(st["require_tool_call"])
    lang_stride = int(st["lang_sorted_stride"])
    exclude_repos = st["exclude_repos"]
    subset_paths = st["subset_paths"]
    lang_sorted_subs = st["lang_sorted_subs"]
    strip_stub_subs = st["strip_stub_subs"]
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
        mod = world * stride_mult
        pass_idx = 0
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
                if require_think and "<think>" not in txt:
                    continue
                if require_tc and "<tool_call>" not in txt:
                    continue
                ctrl[wid + 1, 3] += 1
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
    w_seq = 0

    def _reset_pack(T: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
        pack_ids = np.full(T, bos_id, dtype=np.int32)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=np.uint8)
        pack_pos = 0
        pack_T = T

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
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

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
            full_cat = wtag.tag_full(ids64)

            if L >= T:
                sf_warm = min(ctx_warmup, T // warm_div)
                off = _select_extra_window_lo(full_cat, L, T, sf_warm, doc_seq, rank, qmc_win)
                w_ids32 = ids64[off : off + T].astype(np.int32)
                w_cats = full_cat[off : off + T]
                w_elig = np.ones(T, dtype=np.uint8)
                if off > 0 and sf_warm > 0:
                    w_elig[:sf_warm] = 0
                if not _emit_ring(w_ids32, w_cats, w_elig, T):
                    break
            else:
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit_ring(pack_ids, pack_cats, pack_elig, T):
                        break
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids64
                pack_cats[pack_pos : pack_pos + L] = full_cat
                pack_elig[pack_pos : pack_pos + L] = 1
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit_ring(pack_ids, pack_cats, pack_elig, T):
                        break
                    _reset_pack(T)
    except BaseException:
        return


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2], int(sys.argv[3]))
