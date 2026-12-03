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
import gzip
import io
import json
import multiprocessing as _mp
import os
import re
import struct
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
_TC_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_WS_NORM_RE = re.compile(r"\s+")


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
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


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
    """Strip one or more terminal stub assistant turns whose final tool call has empty `{}` arguments."""
    for _ in range(8):
        tail_lo = max(0, len(txt) - 2048)
        last_m = None
        for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
            last_m = m
        if last_m is None or "<tool_call>" in txt[last_m.end() :]:
            break
        search_lo = max(0, last_m.start() - 16384)
        open_m = None
        for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, last_m.start()):
            open_m = m
        if (
            open_m is not None
            and open_m.start() > 256
            and "<tool_call>" not in txt[open_m.end() : last_m.start()]
        ):
            txt = txt[: open_m.start()]
        else:
            break
    return txt


def _truncate_verbatim_tc_loops(txt: str, max_consec: int = 2) -> str:
    """Truncate synthetic trajectories before the `(max_consec + 1)`-th consecutive identical `<tool_call>`."""
    prev_sig = None
    consec = 0
    for m in _TC_BLOCK_RE.finditer(txt):
        sig = _WS_NORM_RE.sub(" ", m.group(1)).strip()
        if sig and sig == prev_sig:
            consec += 1
            if consec > max_consec:
                search_lo = max(0, m.start() - 16384)
                open_m = None
                for om in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, m.start()):
                    open_m = om
                if (
                    open_m is not None
                    and open_m.start() > 256
                    and "<tool_call>" not in txt[open_m.end() : m.start()]
                ):
                    return txt[: open_m.start()]
                return txt[: m.start()]
        else:
            prev_sig = sig
            consec = 1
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
        ctx_warmup: int = 1024,
        prop_args_win: float = 0.15,
        win_scoped_copy: bool = True,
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
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.prop_args_win = float(prop_args_win)
        self.win_scoped_copy = bool(win_scoped_copy)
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
        self.use_mp = bool(use_mp) and ("fork" in _mp.get_all_start_methods())
        self._mp_u16 = int(getattr(ctok, "vocab_size", 32768)) <= 65535
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._mp_stop = None
        self._mp_target_T = None
        self._mp_stats = None
        self._shm_max_T = max(65536, int(self._target_T))
        self._shm_lock = None
        self._shm_ids = None
        self._shm_cats = None
        self._shm_elig = None
        self._shm_slot_T = None
        self._shm_meta = None
        self._shm_ids_np = None
        self._shm_cats_np = None
        self._shm_elig_np = None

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

    def queue_depth(self) -> int:
        if self._shm_meta is not None:
            return int(self._shm_meta[2])
        return len(self._win_q)

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        if self.use_mp:
            try:
                ctx = _mp.get_context("fork")
                Q = self._max_queue
                M = self._shm_max_T
                eb_len = (M + 7) // 8
                self._mp_stop = ctx.Event()
                self._mp_target_T = ctx.Value("i", int(self._target_T), lock=False)
                self._mp_stats = ctx.Array("q", 3 * self._n_workers, lock=False)
                self._shm_lock = ctx.Lock()
                self._shm_ids = ctx.RawArray("H" if self._mp_u16 else "i", Q * M)
                self._shm_cats = ctx.RawArray("B", Q * M)
                self._shm_elig = ctx.RawArray("B", Q * eb_len)
                self._shm_slot_T = ctx.RawArray("i", Q)
                self._shm_meta = ctx.RawArray("i", 3)  # [head, tail, count]
                id_dt = np.uint16 if self._mp_u16 else np.int32
                self._shm_ids_np = np.frombuffer(self._shm_ids, dtype=id_dt).reshape(Q, M)
                self._shm_cats_np = np.frombuffer(self._shm_cats, dtype=np.uint8).reshape(Q, M)
                self._shm_elig_np = np.frombuffer(self._shm_elig, dtype=np.uint8).reshape(Q, eb_len)
                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    p = ctx.Process(
                        target=self._mp_worker_entry,
                        args=(wid, sched),
                        name=f"extra_mp_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    p.start()
                    self._procs.append(p)
                return True
            except Exception:
                self.use_mp = False
                self._procs = []
                self._shm_lock = None
                self._shm_meta = None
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

    def _mp_worker_entry(self, wid: int, sched: list) -> None:
        try:
            os.environ["OMP_NUM_THREADS"] = "1"
            self._producer_loop(wid, sched, use_shm=True)
        except BaseException:
            pass
        finally:
            os._exit(0)

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._mp_target_T is not None:
                self._mp_target_T.value = T
            if self._shm_lock is not None and self._shm_meta is not None:
                if self._shm_lock.acquire(timeout=0.1):
                    try:
                        self._shm_meta[0] = 0
                        self._shm_meta[1] = 0
                        self._shm_meta[2] = 0
                    finally:
                        self._shm_lock.release()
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
        if self._shm_lock is not None and self._shm_meta is not None:
            Q = self._max_queue
            if self._shm_lock.acquire(timeout=0.02):
                try:
                    while int(self._shm_meta[2]) > 0:
                        hd = int(self._shm_meta[0])
                        cnt = int(self._shm_meta[2])
                        s_T = int(self._shm_slot_T[hd])
                        self._shm_meta[0] = (hd + 1) % Q
                        self._shm_meta[2] = cnt - 1
                        if s_T == T:
                            w_ids = self._shm_ids_np[hd, :T].astype(np.int64)
                            w_cats = self._shm_cats_np[hd, :T].copy()
                            nb = (T + 7) // 8
                            w_elig = np.unpackbits(self._shm_elig_np[hd, :nb], count=T).astype(bool)
                            self.wins_popped += 1
                            return (w_ids, w_cats, w_elig)
                finally:
                    self._shm_lock.release()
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
        if self._mp_stop is not None:
            self._mp_stop.set()
        for p in self._procs:
            p.join(timeout=1.0)
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass
                p.join(timeout=0.5)
        self._procs = []
        self._shm_lock = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        d_r, d_k, w_p = self.docs_read, self.docs_kept, self.wins_produced
        if self._mp_stats is not None:
            n_s = len(self._mp_stats)
            d_r += sum(int(self._mp_stats[i]) for i in range(0, n_s, 3))
            d_k += sum(int(self._mp_stats[i]) for i in range(1, n_s, 3))
            w_p += sum(int(self._mp_stats[i]) for i in range(2, n_s, 3))
        return (
            f"read={d_r} kept={d_k} "
            f"prod={w_p} pop={self.wins_popped} miss={self.wins_missed}"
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

    def _iter_subset_docs(self, sub: str, wid: int = -1):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        mod = self.world * stride_mult
        pass_idx = 0
        is_mp = (wid >= 0 and self._mp_stop is not None)
        stop_check = self._mp_stop.is_set if is_mp else self._stop_evt.is_set
        while not stop_check():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if stop_check():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                if is_mp:
                    self._mp_stats[wid * 3] += 1
                else:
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
                txt = _truncate_verbatim_tc_loops(txt, max_consec=2)
                if len(txt) < 256:
                    continue
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                if is_mp:
                    self._mp_stats[wid * 3 + 1] += 1
                else:
                    self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list, use_shm: bool = False) -> None:
        is_mp = bool(use_shm and self._mp_stop is not None and self._shm_lock is not None)
        stop_check = self._mp_stop.is_set if is_mp else self._stop_evt.is_set
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub, wid=wid if is_mp else -1) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003
        Q = self._max_queue
        M = self._shm_max_T

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            if is_mp:
                T_w = len(ids_1d)
                if T_w > M:
                    return
                dt = np.uint16 if self._mp_u16 else np.int32
                ids_cast = ids_1d.astype(dt, copy=False)
                eb = np.packbits(elig_1d)
                nb = len(eb)
                while not stop_check():
                    if int(self._mp_target_T.value) != T_w:
                        return
                    placed = False
                    if self._shm_lock.acquire(timeout=0.05):
                        try:
                            if int(self._mp_target_T.value) != T_w:
                                return
                            cnt = int(self._shm_meta[2])
                            if cnt < Q:
                                tl = int(self._shm_meta[1])
                                self._shm_ids_np[tl, :T_w] = ids_cast
                                self._shm_cats_np[tl, :T_w] = cats_1d
                                self._shm_elig_np[tl, :nb] = eb
                                self._shm_slot_T[tl] = T_w
                                self._shm_meta[1] = (tl + 1) % Q
                                self._shm_meta[2] = cnt + 1
                                self._mp_stats[wid * 3 + 2] += 1
                                placed = True
                        finally:
                            self._shm_lock.release()
                    if placed:
                        return
                    time.sleep(0.02)
            else:
                with self._lock:
                    self._win_q.append((ids_1d, cats_1d, elig_1d))
                    self.wins_produced += 1

        try:
            while not stop_check():
                if not is_mp and len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._mp_target_T.value) if is_mp else int(self._target_T)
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
                        w_ids = ids.copy()
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    else:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        if self.prop_args_win >= 0.0:
                            S_ex = max(1, T // 2)
                            cand_offs = [0]
                            for o_c in range(S_ex, L - T, S_ex):
                                cand_offs.append(o_c)
                            if cand_offs[-1] != L - T:
                                cand_offs.append(L - T)
                            is_a = (full_cats == 6) | (full_cats == 7)
                            ps = np.empty(L + 1, dtype=np.int32)
                            ps[0] = 0
                            np.cumsum(is_a, out=ps[1:])
                            cnts = [float(ps[o_c + T] - ps[o_c]) for o_c in cand_offs]
                            mean_c = sum(cnts) / max(1, len(cnts))
                            if mean_c > 0.0 and len(cand_offs) > 1:
                                wts = [c_v + max(0.0, self.prop_args_win) * mean_c for c_v in cnts]
                                tot_w = sum(wts)
                                thr = phase * tot_w
                                acc_w = 0.0
                                sel_k = len(cand_offs) - 1
                                for k_i, w_v in enumerate(wts):
                                    acc_w += w_v
                                    if acc_w >= thr:
                                        sel_k = k_i
                                        break
                                base_off = cand_offs[sel_k]
                                if 0 < sel_k < len(cand_offs) - 1 and S_ex >= 8:
                                    j_ph = ((doc_seq * 0.7548776662466927) + 0.29 * self.rank) % 1.0
                                    jit = int(round((j_ph - 0.5) * 0.5 * S_ex))
                                    off = max(1, min(L - T - 1, base_off + jit))
                                else:
                                    off = base_off
                            else:
                                off = int(phase * (L - T))
                        else:
                            off = int(phase * (L - T))
                        w_ids = ids[off : off + T].copy()
                        w_cats = full_cats[off : off + T].copy()
                    w_elig = np.ones(T, dtype=bool)
                    sf = 0
                    if off > 0:
                        sf = min(self.ctx_warmup, off, T // 4)
                        if sf > 0:
                            w_elig[:sf] = False
                        if self.win_scoped_copy and hasattr(self.tagger, "retag_copy_in_window"):
                            self.tagger.retag_copy_in_window(w_ids, w_cats, sf)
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
