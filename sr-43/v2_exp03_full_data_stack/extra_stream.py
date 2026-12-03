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
import ctypes
import gzip
import hashlib
import io
import json
import multiprocessing as _mp
import os
import queue as _pyqueue
import re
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
_SYS_BODY_RE = re.compile(
    r"(?:<\|start_header_id\|>system<\|end_header_id\|>|<\|im_start\|>system\b)\s*(.*?)(?:<\|eot_id\|>|<\|im_end\|>)",
    re.S,
)
_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_ACK_FOLLOW_RE = re.compile(
    r"\s*(?:<\|eot_id\|>|<\|im_end\|>)\s*"
    r"(?:<\|start_header_id\|>tool<\|end_header_id\|>|<\|im_start\|>tool\b)\s*"
    r"<tool_response>([^<]{0,160})</tool_response>\s*"
    r"(?:<\|eot_id\|>|<\|im_end\|>)\s*"
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)\s*",
    re.S,
)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def _sys_prompt_hash(txt: str) -> str:
    m = _SYS_BODY_RE.search(txt[:32768])
    if m is None:
        return ""
    body = m.group(1).strip()
    return hashlib.md5(body.encode("utf-8", errors="ignore")).hexdigest()[:12] if body else ""


def _measure_args_density(txt: str, prim_tools: set) -> float:
    if not txt or "<tool_call>" not in txt:
        return 0.0
    args_ch = 0
    for m in _TC_BLOCK_RE.finditer(txt):
        try:
            j = json.loads(m.group(1))
            nm = j.get("name", "")
            if prim_tools and nm not in prim_tools:
                continue
            ag = j.get("arguments")
            if isinstance(ag, dict) and ag:
                args_ch += len(json.dumps(ag))
        except Exception:
            continue
    return args_ch / float(max(1, len(txt)))


def _rewrite_non_primary_reasoning_tools(txt: str, rewrite_tools: set) -> str:
    """Losslessly fold non-primary single-string reasoning tool calls (+ short ack turn) into `<think>` blocks."""
    if not rewrite_tools or "<tool_call>" not in txt:
        return txt
    out = []
    pos = 0
    n = len(txt)
    changed = False
    for m in _TC_BLOCK_RE.finditer(txt):
        if m.start() < pos:
            continue
        raw_j = m.group(1)
        try:
            j = json.loads(raw_j)
        except Exception:
            continue
        nm = j.get("name", "")
        if nm not in rewrite_tools:
            continue
        ag = j.get("arguments")
        if not isinstance(ag, dict) or len(ag) != 1:
            continue
        val = next(iter(ag.values()))
        if not isinstance(val, str):
            continue
        out.append(txt[pos : m.start()])
        out.append(f"<think>\n{val.strip()}\n</think>\n")
        after = m.end()
        ack_m = _ACK_FOLLOW_RE.match(txt, after)
        if ack_m is not None:
            pos = ack_m.end()
        else:
            pos = after
        changed = True
    if not changed:
        return txt
    if pos < n:
        out.append(txt[pos:])
    return "".join(out)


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
        "has_think": set(),     # set[sub] with native <think> tags
        "rewrite_tools": {},    # sub -> set[tool_name] non-primary single-string tools folded to <think>
        "sys_matched": set(),   # set[sub] sharing primary system prompt hash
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
    prim_tool_counts = {}
    prim_tc_tot = 0
    prim_sys_hashes = set()
    prim_tot = 0
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    prim_args_dens_sum = 0.0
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
            sh = _sys_prompt_hash(txt)
            if sh:
                prim_sys_hashes.add(sh)
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                for tn in _TOOL_NAME_RE.findall(txt):
                    prim_tools.add(tn)
                    prim_tool_counts[tn] = prim_tool_counts.get(tn, 0) + 1
                    prim_tc_tot += 1
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if txt:
                prim_args_dens_sum += _measure_args_density(txt, prim_tools)

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    prim_args_dens = prim_args_dens_sum / max(1, prim_res1) if prim_res1 > 0 else 0.10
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
        n_sys_match = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        args_dens_sum = 0.0
        sub_tool_counts = {}
        sub_ack_str_counts = {}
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
            sh = _sys_prompt_hash(txt)
            if sh and sh in prim_sys_hashes:
                n_sys_match += 1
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
                for t in tcs:
                    sub_tool_counts[t] = sub_tool_counts.get(t, 0) + 1
                    if not prim_tools or t in prim_tools:
                        tc_match += 1
                if "<think>" not in txt_for_tc and info["require_think"]:
                    for m_tc in _TC_BLOCK_RE.finditer(txt_for_tc):
                        try:
                            j_tc = json.loads(m_tc.group(1))
                        except Exception:
                            continue
                        tn = j_tc.get("name", "")
                        ag = j_tc.get("arguments")
                        if tn and isinstance(ag, dict) and len(ag) == 1 and isinstance(next(iter(ag.values())), str):
                            if _ACK_FOLLOW_RE.match(txt_for_tc, m_tc.end()) is not None:
                                sub_ack_str_counts[tn] = sub_ack_str_counts.get(tn, 0) + 1
                args_dens_sum += _measure_args_density(txt_for_tc, prim_tools)
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        sys_match_r = n_sys_match / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        has_native_think = bool(think_r >= 0.50 * prim_think_rate)
        # Accept subsets with native <think> OR exact primary system prompt + tool-schema match
        if info["require_think"] and not has_native_think and sys_match_r < 0.50:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue
        if prim_tools and tm_r < 0.80:
            continue
        # Detect single-string ack-only scratchpad tools in non-native-<think> subsets dynamically
        rw_tools = set()
        if info["require_think"] and not has_native_think and tc_tot > 0:
            for tn, cnt in sub_tool_counts.items():
                if cnt < 2:
                    continue
                ack_r = sub_ack_str_counts.get(tn, 0) / float(cnt)
                sub_rate = cnt / float(tc_tot)
                prim_rate = prim_tool_counts.get(tn, 0) / float(max(1, prim_tc_tot))
                if ack_r >= 0.70 and prim_rate < 0.02 and sub_rate >= max(0.005, 2.5 * prim_rate):
                    rw_tools.add(tn)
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
        args_dens = args_dens_sum / max(1, n_elig)
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "has_think": has_native_think,
            "sys_match_r": sys_match_r,
            "args_dens": args_dens,
            "rewrite_tools": rw_tools,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        dens_mult = (max(0.01, c["args_dens"]) / max(0.01, prim_args_dens)) ** 0.65
        sys_mult = 1.25 if c["sys_match_r"] >= 0.50 else 0.80
        stub_mult = 0.75 if c["strip_stub"] else 1.0
        c["eff"] = ((c["sz"] / max(1.0, mean_sz)) ** 0.5) * c["elig_frac"] * dens_mult * sys_mult * stub_mult
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(5, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["has_think"]:
            info["has_think"].add(sub)
        if c["sys_match_r"] >= 0.50:
            info["sys_matched"].add(sub)
        if c["rewrite_tools"]:
            info["rewrite_tools"][sub] = set(c["rewrite_tools"])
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


def _mp_worker_entry(stream_obj, wid: int, sched: list, out_q, stop_flag, target_T_val) -> None:
    """Out-of-process worker entry point: zero GIL contention with main CUDA training loop."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    stream_obj._mp_worker_loop(wid, sched, out_q, stop_flag, target_T_val)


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
        use_mp: bool = True,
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
        self._has_think_subs = set()
        self._rewrite_tools = {}
        self._sys_matched_subs = set()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._has_think_subs = set(info.get("has_think", ()))
            self._rewrite_tools = {k: set(v) for k, v in (info.get("rewrite_tools") or {}).items()}
            self._sys_matched_subs = set(info.get("sys_matched", ()))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._has_think_subs = set(info.get("has_think", ()))
            self._rewrite_tools = {k: set(v) for k, v in (info.get("rewrite_tools") or {}).items()}
            self._sys_matched_subs = set(info.get("sys_matched", ()))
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
        self._use_mp = bool(use_mp)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Multiprocessing state (eliminates Python GIL contention from gzip+tokenize+tag on GPU main process)
        self._mp_procs = []
        self._mp_q = None
        self._mp_stop = None
        self._mp_target_T = None
        self._drain_thr = None

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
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
            if sub in self._rewrite_tools:
                flags += "R"
            if sub in self._sys_matched_subs:
                flags += "P"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads or self._mp_procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._use_mp:
            try:
                ctx = _mp.get_context("fork")
                self._mp_stop = ctx.Value(ctypes.c_int, 0, lock=False)
                self._mp_target_T = ctx.Value(ctypes.c_int, int(self._target_T), lock=False)
                self._mp_q = ctx.Queue(maxsize=max(16, self._max_queue // 2))
                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    p = ctx.Process(
                        target=_mp_worker_entry,
                        args=(self, wid, sched, self._mp_q, self._mp_stop, self._mp_target_T),
                        name=f"extra_mp_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    p.start()
                    self._mp_procs.append(p)
                self._drain_thr = threading.Thread(
                    target=self._mp_drain_loop,
                    name=f"extra_drain_r{self.rank}",
                    daemon=True,
                )
                self._drain_thr.start()
                return True
            except Exception:
                self._mp_procs = []
                self._mp_q = None
                self._mp_stop = None
                self._mp_target_T = None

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
            if self._mp_target_T is not None:
                self._mp_target_T.value = T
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
        if self._mp_stop is not None:
            self._mp_stop.value = 1
        for p in self._mp_procs:
            p.join(timeout=1.5)
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass
        self._mp_procs = []
        if self._drain_thr is not None:
            self._drain_thr.join(timeout=1.5)
            self._drain_thr = None
        if self._mp_q is not None:
            try:
                self._mp_q.close()
                self._mp_q.cancel_join_thread()
            except Exception:
                pass
            self._mp_q = None
        for t in self._threads:
            t.join(timeout=2.0)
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
        sub_req_think = self.require_think and (sub in self._has_think_subs)
        rw_tools = self._rewrite_tools.get(sub)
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
                    raw, self.require_res1, sub_req_think, self.require_tool_call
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
                if rw_tools:
                    txt = _rewrite_non_primary_reasoning_tools(txt, rw_tools)
                if sub_req_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _mp_drain_loop(self) -> None:
        """Lightweight receiver thread: unpacks compact `(ids_u32, cats_u8, elig_u8, dr, dk)` into `_win_q`."""
        q = self._mp_q
        if q is None:
            return
        while not self._stop_evt.is_set():
            with self._lock:
                full = len(self._win_q) >= (self._max_queue - 2)
            if full:
                time.sleep(0.015)
                continue
            try:
                pkt = q.get(timeout=0.15)
            except _pyqueue.Empty:
                continue
            except Exception:
                break
            ids_u32, cats_u8, elig_u8, d_read, d_kept = pkt
            self.docs_read += int(d_read)
            self.docs_kept += int(d_kept)
            if len(ids_u32) != int(self._target_T):
                continue
            ids_i64 = ids_u32.astype(np.int64)
            elig_b = elig_u8.view(bool)
            with self._lock:
                self._win_q.append((ids_i64, cats_u8, elig_b))
                self.wins_produced += 1

    def _mp_worker_loop(self, wid: int, sched: list, out_q, stop_flag, target_T_val) -> None:
        """Subprocess producer loop: runs gzip + regex/JSON + CopyTikTok + ToolArgsTokenTagger in separate OS process."""
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003
        last_r = 0
        last_k = 0

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.uint32)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=np.uint8)
            pack_pos = 0
            pack_T = T

        def _push_pkt(ids_u32, cats_u8, elig_u8):
            nonlocal last_r, last_k
            dr = self.docs_read - last_r
            dk = self.docs_kept - last_k
            last_r = self.docs_read
            last_k = self.docs_kept
            pkt = (ids_u32, cats_u8, elig_u8, dr, dk)
            while stop_flag.value == 0:
                try:
                    out_q.put(pkt, timeout=0.2)
                    return True
                except _pyqueue.Full:
                    if int(target_T_val.value) != len(ids_u32):
                        return False
                    continue
            return False

        try:
            while stop_flag.value == 0:
                T = int(target_T_val.value)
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
                    half_T = max(1, T // 2)
                    if L == T:
                        offs_list = [(0, 0)]
                    elif L >= T + half_T:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        max_o1 = min(L - T - half_T, half_T)
                        o1 = int(phase * max_o1) if max_o1 > 0 else 0
                        o2 = min(L - T, o1 + max(half_T, (L - T - o1) // 2))
                        if o2 - o1 < half_T:
                            o2 = L - T
                        ov = max(0, (o1 + T) - o2)
                        sf1 = min(2048, T // 4) if o1 > 0 else 0
                        sf2 = min(half_T, max(ov, min(2048, T // 4)))
                        offs_list = [(o1, sf1), (o2, sf2)]
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        o1 = int(phase * (L - T))
                        offs_list = [(o1, min(2048, T // 4) if o1 > 0 else 0)]
                    for off, sf in offs_list:
                        if stop_flag.value != 0 or int(target_T_val.value) != T:
                            break
                        w_ids = ids[off : off + T].astype(np.uint32)
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                        w_elig = np.ones(T, dtype=np.uint8)
                        if sf > 0:
                            w_elig[:sf] = 0
                        _push_pkt(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _push_pkt(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids.astype(np.uint32, copy=False)
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = 1
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _push_pkt(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return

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
                    # Eval-aligned stride-T//2 multi-window slicing for long extra docs (up to 2 windows/doc)
                    half_T = max(1, T // 2)
                    if L == T:
                        offs_list = [(0, 0)]
                    elif L >= T + half_T:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        max_o1 = min(L - T - half_T, half_T)
                        o1 = int(phase * max_o1) if max_o1 > 0 else 0
                        o2 = min(L - T, o1 + max(half_T, (L - T - o1) // 2))
                        if o2 - o1 < half_T:
                            o2 = L - T
                        ov = max(0, (o1 + T) - o2)
                        sf1 = min(2048, T // 4) if o1 > 0 else 0
                        sf2 = min(half_T, max(ov, min(2048, T // 4)))
                        offs_list = [(o1, sf1), (o2, sf2)]
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        o1 = int(phase * (L - T))
                        offs_list = [(o1, min(2048, T // 4) if o1 > 0 else 0)]
                    for off, sf in offs_list:
                        w_ids = ids[off : off + T].copy()
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                        w_elig = np.ones(T, dtype=bool)
                        if sf > 0:
                            w_elig[:sf] = False
                        _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return
