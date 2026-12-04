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
import base64
import gzip
import io
import json
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
    _HAS_PA = True
    if "--es-worker" in sys.argv or "--pretag-worker" in sys.argv:
        try:
            _pa.set_cpu_count(1)
            _pa.set_io_thread_count(1)
        except Exception:
            pass
except Exception:
    _pa = None
    _pc = None
    _HAS_PA = False

_HASH_MUL32 = np.uint32(0x9E3779B1)
_HASH_SHIFT32 = np.uint32(16)
_HASH_MUL64 = np.uint64(0x9E3779B97F4A7C15)

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_FRAME_MAGIC = 0x45535731  # "ESW1"
_FRAME_HDR = struct.Struct("<IIII")  # magic, T, docs_read_delta, docs_kept_delta
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _is_stuck_loop(txt: str, max_repeats: int = 5) -> bool:
    """Drops degenerate trajectories repeating the exact same `<tool_call>` block >= `max_repeats` times."""
    seen = Counter()
    pos = 0
    while True:
        p0 = txt.find("<tool_call>", pos)
        if p0 < 0:
            break
        p1 = txt.find("</tool_call>", p0 + 11)
        if p1 < 0:
            break
        sig = txt[p0 + 11 : min(p1, p0 + 139)]
        seen[sig] += 1
        if seen[sig] >= max_repeats:
            return True
        pos = p1 + 12
    return False


def _splitmix64_u01(key: int) -> float:
    """Stateless 64-bit SplitMix64 uniform float in [0, 1) — lockstep identical across DDP ranks."""
    x = (int(key) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
    return (x >> 11) * (1.0 / 9007199254740992.0)


def _pad_tail_64(ids: np.ndarray, pos: int, T: int, eos_id: int, pad_id: int) -> None:
    """Tile-aligned tail padding: fills `ids[pos:T]` with `pad_id` and places `<eos>` every 64 tokens
    so `cu_seqlens` stays <= 64 tokens/segment (no 20K-segment explosion, no `SPLIT_FAR` gathers).
    """
    if pos >= T:
        return
    ids[pos:T] = pad_id
    if (T - pos) > _PAD_STRIDE:
        ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id
    ids[T - 1] = eos_id


def _open_gz_lines_zlib(path: str, chunk_bytes: int = 2 << 20):
    """Fast streaming multi-member gzip line reader via `zlib` (zero pyarrow / zero C++ thread pool)."""
    with open(path, "rb") as f:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        carry = b""
        while True:
            raw = f.read(chunk_bytes)
            if not raw:
                tail = dec.flush()
                if tail:
                    carry += tail
                if carry:
                    yield carry
                break
            buf = raw
            while buf:
                out = dec.decompress(buf)
                if out:
                    data = carry + out
                    parts = data.split(b"\n")
                    carry = parts.pop()
                    for p in parts:
                        yield p + b"\n"
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    buf = b""


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file."""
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
        yield from _open_gz_lines_zlib(path)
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

    subs_sorted = sorted(os.listdir(extra_dir))

    def _probe_sub(sub: str):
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

    if len(subs_sorted) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(subs_sorted))) as pool:
            cands = [r for r in pool.map(_probe_sub, subs_sorted) if r is not None]
    else:
        cands = [r for r in (_probe_sub(s) for s in subs_sorted) if r is not None]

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
        tok_path: str = None,
        use_mp: bool = True,
        antiloop: bool = True,
        lang_balance: bool = True,
        argdense_k: int = 3,
        orphan_ramp_frac: float = 0.125,
        orphan_ramp_lo: float = 0.25,
        arg_only_warmup: bool = False,
        open_bins: int = 8,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        pad_id = int(getattr(ctok, "pad_id", self.bos_id))
        self.pad_id = 0 if pad_id == self.eos_id else pad_id
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = set(exclude_repos_canon or ())
        self.tok_path = str(tok_path) if tok_path else None
        self.use_mp = bool(use_mp)
        self.antiloop = bool(antiloop)
        self.lang_balance = bool(lang_balance)
        self.argdense_k = max(1, int(argdense_k))
        self.orphan_ramp_frac = max(0.0, min(0.5, float(orphan_ramp_frac)))
        self.orphan_ramp_lo = max(0.0, min(1.0, float(orphan_ramp_lo)))
        self.arg_only_warmup = bool(arg_only_warmup)
        self.open_bins = max(1, int(open_bins))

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
        self._cmd_lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._proc = None
        self.mp_active = False
        self._mode_str = "thr"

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

    def _start_mp_worker(self) -> bool:
        if not self.use_mp or not self.tok_path or not os.path.isfile(self.tok_path):
            return False
        canon_lut_b64 = ""
        if hasattr(self.tagger, "canon_lut") and self.tagger.canon_lut is not None:
            lut_u16 = np.asarray(self.tagger.canon_lut, dtype=np.uint16)
            canon_lut_b64 = base64.b64encode(lut_u16.tobytes()).decode("ascii")
        cfg = {
            "tok_path": self.tok_path,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "pad_id": self.pad_id,
            "rank": self.rank,
            "world": self.world,
            "seed": self.seed,
            "target_T": self._target_T,
            "n_workers": self._n_workers,
            "max_queue": int(self._win_q.maxlen),
            "subset_weights": list(self._subset_weights),
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "lang_sorted_stride": self.lang_sorted_stride,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "exclude_repos": sorted(self.exclude_repos),
            "canon_lut_b64": canon_lut_b64,
            "antiloop": self.antiloop,
            "lang_balance": self.lang_balance,
            "argdense_k": self.argdense_k,
            "orphan_ramp_frac": self.orphan_ramp_frac,
            "orphan_ramp_lo": self.orphan_ramp_lo,
            "arg_only_warmup": self.arg_only_warmup,
            "open_bins": self.open_bins,
            "parent_pid": os.getpid(),
        }
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        try:
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--es-worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                bufsize=0,
            )
            payload = (json.dumps(cfg, separators=(",", ":")) + "\n").encode("utf-8")
            proc.stdin.write(payload)
            proc.stdin.flush()
            self._proc = proc
            self.mp_active = True
            self._mode_str = "mp"
            t = threading.Thread(
                target=self._mp_reader_loop,
                args=(proc,),
                name=f"extra_rx_r{self.rank}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
            return True
        except Exception:
            if self._proc is not None:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
                self._proc = None
            self.mp_active = False
            return False

    def _mp_reader_loop(self, proc: subprocess.Popen) -> None:
        stream = proc.stdout
        hdr_sz = _FRAME_HDR.size
        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 2):
                    time.sleep(0.01)
                    continue
                hdr_b = _read_exact(stream, hdr_sz)
                if hdr_b is None:
                    break
                magic, frame_T, d_read, d_kept = _FRAME_HDR.unpack(hdr_b)
                if magic != _FRAME_MAGIC or frame_T <= 0:
                    break
                n_bytes = 4 * frame_T
                body_b = _read_exact(stream, n_bytes)
                if body_b is None:
                    break
                self.docs_read += d_read
                self.docs_kept += d_kept
                if frame_T != self._target_T:
                    continue
                mv = memoryview(body_b)
                ids_1d = np.frombuffer(mv[: 2 * frame_T], dtype=np.uint16).astype(np.int64)
                cats_1d = np.frombuffer(mv[2 * frame_T : 3 * frame_T], dtype=np.uint8).copy()
                elig_1d = np.frombuffer(mv[3 * frame_T : 4 * frame_T], dtype=np.uint8).copy()
                with self._lock:
                    if frame_T == self._target_T:
                        self._win_q.append((ids_1d, cats_1d, elig_1d))
                        self.wins_produced += 1
        except BaseException:
            return

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        if self._start_mp_worker():
            return True
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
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
            with self._lock:
                self._win_q.clear()
            proc = self._proc
            if proc is not None and proc.stdin is not None and proc.poll() is None:
                msg = (json.dumps({"cmd": "set_T", "T": T}) + "\n").encode("utf-8")
                with self._cmd_lock:
                    try:
                        proc.stdin.write(msg)
                        proc.stdin.flush()
                    except Exception:
                        pass

    def should_use_extra(self, step_seq=None) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if step_seq is not None:
            # Stateless SplitMix64 lockstep across all DDP ranks (zero cross-rank length stragglers)
            key = (self.seed * 0x9E3779B185EBCA87) ^ (int(step_seq) * 0xC2B2AE3D27D4EB4F)
            return _splitmix64_u01(key) < p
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
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(b'{"cmd":"stop"}\n')
                        proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        self.mp_active = False

    def stats_str(self) -> str:
        return (
            f"mode={self._mode_str} read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _encode_one(self, text: str) -> np.ndarray:
        if hasattr(self.ctok, "encode_to_numpy"):
            ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        else:
            ids = np.asarray(self.ctok.encode(text), dtype=np.int64)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64)
        need_bos = (not getattr(self.ctok, "is_byte_tokenizer", False)) and (int(ids[0]) != self.bos_id)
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
        lang_counts = Counter()
        lang_tot = 0
        lang_skip_seq = 0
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
                if self.lang_balance:
                    lg = str(obj.get("language") or "").strip().lower()
                    if lg and lang_tot >= 32 and (lang_counts[lg] / float(lang_tot)) > 0.55:
                        lang_skip_seq += 1
                        if (lang_skip_seq % 3) != 0:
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
                if self.antiloop and _is_stuck_loop(txt):
                    continue
                if self.lang_balance:
                    lg = str(obj.get("language") or "").strip().lower()
                    if lg:
                        lang_counts[lg] += 1
                        lang_tot += 1
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        k_bins = max(1, int(self.open_bins))
        bins = []  # list of [ids, cats, elig_u8, pos]
        pack_T = 0
        doc_seq = wid * 1000003
        ramp_lo_u8 = int(round(255.0 * self.orphan_ramp_lo))

        def _new_bin(T: int):
            return [
                np.full(T, self.pad_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=np.uint8),
                0,
            ]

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
                if pack_T != T:
                    bins.clear()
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

                if L >= T:
                    if L == T:
                        off = 0
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    elif self.argdense_k > 1:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        if (doc_seq & 3) == 0:
                            off = 0
                        else:
                            span = L - T
                            base_u = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                            best_off = 0
                            best_cnt = -1
                            for c_i in range(self.argdense_k):
                                u = (base_u + c_i * _GOLDEN) % 1.0
                                cand = int(u * span)
                                sl = full_cats[cand : cand + T : 16]
                                cnt = int(np.count_nonzero((sl == 6) | (sl == 7)))
                                if cnt > best_cnt:
                                    best_cnt = cnt
                                    best_off = cand
                            off = best_off
                        w_cats = full_cats[off : off + T].copy()
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_ids = ids[off : off + T].copy()
                    w_elig = np.full(T, 255, dtype=np.uint8)
                    if off > 0:
                        if self.orphan_ramp_frac > 0.0:
                            r_len = min(T, max(1, int(round(self.orphan_ramp_frac * T))))
                            w_elig[:r_len] = np.linspace(ramp_lo_u8, 255, r_len, dtype=np.uint8)
                        elif self.arg_only_warmup:
                            sf = max(1, T // 12)
                            sf_all = min(T, max(sf, T // 4))
                            w_elig[:sf] = 0
                            band = w_cats[sf:sf_all]
                            w_elig[sf:sf_all] = np.where((band == 6) | (band == 7), np.uint8(255), np.uint8(0))
                        else:
                            sf = min(2048, T // 4)
                            w_elig[:sf] = 0
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_bi = -1
                    best_rem = T + 1
                    for bi, b in enumerate(bins):
                        rem = T - b[3]
                        if L <= rem and rem < best_rem:
                            best_rem = rem
                            best_bi = bi
                    if best_bi < 0:
                        if len(bins) >= k_bins:
                            fullest = max(range(len(bins)), key=lambda i: bins[i][3])
                            fb = bins.pop(fullest)
                            if fb[3] > 0:
                                _pad_tail_64(fb[0], fb[3], T, self.eos_id, self.pad_id)
                                _emit_window(fb[0], fb[1], fb[2])
                        bins.append(_new_bin(T))
                        best_bi = len(bins) - 1
                    b = bins[best_bi]
                    p0 = b[3]
                    b[0][p0 : p0 + L] = ids
                    b[1][p0 : p0 + L] = cats
                    b[2][p0 : p0 + L] = 255
                    p1 = p0 + L
                    b[3] = p1
                    if p1 >= T - 256:
                        fb = bins.pop(best_bi)
                        _pad_tail_64(fb[0], fb[3], T, self.eos_id, self.pad_id)
                        _emit_window(fb[0], fb[1], fb[2])
        except BaseException:
            return


# ============================================================================== Zero-GIL OS Subprocess Worker
def _read_exact(stream, n: int):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = stream.readinto(mv[got:])
        if not r:
            return None
        got += r
    return buf


_W_SH_B = b"<|start_header_id|>"
_W_EH_B = b"<|end_header_id|>"
_W_EOT_B = b"<|eot_id|>"
_W_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_W_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_W_ARGS_B_BYTE = re.compile(rb'"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.DOTALL)
_W_ARGS_B_COPY = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


class _LiteByteTagger:
    """Pure-NumPy bit-exact mirror of `hnet_bytes.ToolArgsByteTagger` (zero torch import)."""

    def __init__(self, bos_id: int = 256):
        self.bos_id = int(bos_id)

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        off = 1 if int(ids_no_eos[0]) == self.bos_id else 0
        if off >= n_ids:
            return np.full(out_len, 6, dtype=np.uint8)
        raw_u8 = np.clip(ids_no_eos[off:], 0, 255).astype(np.uint8, copy=False)
        raw_b = raw_u8.tobytes()
        n_b = len(raw_b)
        first_sh = raw_b.find(_W_SH_B)
        if first_sh < 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_cat = np.zeros(max(n_ids, c_hi), dtype=np.uint8)
        pos = first_sh
        len_sh = len(_W_SH_B)
        len_eh = len(_W_EH_B)
        len_eot = len(_W_EOT_B)

        while pos >= 0 and pos < n_b:
            eh_pos = raw_b.find(_W_EH_B, pos + len_sh, pos + len_sh + 32)
            if eh_pos < 0:
                pos = raw_b.find(_W_SH_B, pos + len_sh)
                continue
            role = raw_b[pos + len_sh : eh_pos]
            c_start = eh_pos + len_eh
            eot_pos = raw_b.find(_W_EOT_B, c_start)
            if eot_pos >= 0:
                body_end = eot_pos
                q_end = eot_pos + len_eot
                next_pos = raw_b.find(_W_SH_B, q_end)
            else:
                body_end = n_b
                q_end = n_b
                next_pos = -1

            if role == b"assistant":
                full_cat[off + c_start : off + q_end] = 4
                if body_end > c_start:
                    body = raw_b[c_start:body_end]
                    tpos = 1 if body.startswith(b"\n") else 0
                    if body.startswith(b"<think>", tpos):
                        mt = _W_THINK_B.match(body, tpos)
                        tpos = mt.end() if mt else len(body)
                    if tpos > 0:
                        full_cat[off + c_start : off + c_start + tpos] = 3
                    for m in _W_TOOL_B.finditer(body, tpos):
                        full_cat[off + c_start + m.start() : off + c_start + m.end()] = 5
                    for m in _W_ARGS_B_BYTE.finditer(body, tpos):
                        full_cat[off + c_start + m.start(1) : off + c_start + m.end(1)] = 6
            elif role == b"user":
                full_cat[off + c_start : off + q_end] = 2
            elif role == b"system":
                full_cat[off + c_start : off + q_end] = 1

            pos = next_pos

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= off + 7]
        if len(arg_pos) > 0 and n_b >= 8:
            k64 = np.empty(n_b - 7, dtype=np.uint64)
            for r in range(8):
                m = (n_b - r) // 8
                if m > 0:
                    k64[r : r + m * 8 : 8] = np.frombuffer(raw_u8[r : r + m * 8], dtype=np.uint64)
            i_arg = arg_pos - off - 7
            arg_keys = k64[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            if n_b >= 4096 and U <= 65536:
                shift = np.uint64(46 if U > 8192 else 48)
                tbl_sz = 1 << (64 - int(shift))
                bloom = np.zeros(tbl_sz, dtype=np.uint8)
                bloom[(uniq_keys * _HASH_MUL64) >> shift] = 1
                cand = np.flatnonzero(bloom[(k64 * _HASH_MUL64) >> shift])
                if len(cand) > 0:
                    kc = k64[cand]
                    ic = np.searchsorted(uniq_keys, kc)
                    m_hit = (ic < U) & (uniq_keys[np.minimum(ic, U - 1)] == kc)
                    q_c = cand[m_hit]
                    u_c = ic[m_hit]
                else:
                    q_c = np.empty(0, dtype=np.int64)
                    u_c = np.empty(0, dtype=np.int64)
            else:
                idx_c = np.searchsorted(uniq_keys, k64)
                hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == k64)
                q_c = np.flatnonzero(hit_c)
                u_c = idx_c[q_c]

            first_q = np.full(U, n_b + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                if len(valid_qc) > 0:
                    src_mask = np.zeros(n_b, dtype=bool)
                    for delta in range(8):
                        src_mask[valid_qc + delta] = True
                    cat_b = full_cat[off : off + n_b]
                    cat_b[src_mask & ((cat_b == 0) | (cat_b == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


class _LiteCopyTikTok:
    """Lightweight torch-free CopyTikTok loader for `--es-worker` subprocess."""

    def __init__(self, d: dict):
        import tiktoken
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {k: int(v) for k, v in (d.get("system_bodies") or {}).items()}
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        self._enc = tiktoken.Encoding(
            name="es_copy_tiktok",
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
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

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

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

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _LiteCopyTagger:
    """Bit-exact mirror of `train.ToolArgsTokenTagger` using parent's `canon_lut` (zero torch import)."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self._pa_pb = _pa.array(self.pb, type=_pa.binary()) if _HAS_PA else None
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

        full_cat = np.zeros(max(n_ids, c_hi), dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        pa_pb = self._pa_pb
        asst_chunks = [] if pa_pb is not None else None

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
                full_cat[c_start : q + 1] = 4
                if body_end > c_start:
                    if asst_chunks is not None:
                        asst_chunks.append((c_start, body_end))
                    else:
                        body_ids = ids_no_eos[c_start:body_end]
                        b_raw = b"".join(pb[int(t)] for t in body_ids)
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        last_b = ends - 1
                        valid_tok = lens > 0
                        pos = 1 if b_raw.startswith(b"\n") else 0
                        if b_raw.startswith(b"<think>", pos):
                            mt = _W_THINK_B.match(b_raw, pos)
                            pos = mt.end() if mt else len(b_raw)
                        body_cat = full_cat[c_start:body_end]
                        body_cat[valid_tok & (last_b < pos)] = 3
                        tc_spans = [(m.start(), m.end()) for m in _W_TOOL_B.finditer(b_raw, pos)]
                        arg_spans = [(m.start(1), m.end(1)) for m in _W_ARGS_B_COPY.finditer(b_raw, pos)]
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

        if asst_chunks:
            if len(asst_chunks) == 1:
                cs0, be0 = asst_chunks[0]
                asst_toks = np.asarray(ids_no_eos[cs0:be0], dtype=np.int32)
            else:
                asst_toks = np.concatenate([ids_no_eos[cs:be] for cs, be in asst_chunks]).astype(np.int32, copy=False)
            taken = _pc.take(pa_pb, _pa.array(asst_toks, type=_pa.int32()))
            bufs = taken.buffers()
            all_off = np.frombuffer(bufs[1], dtype=np.int32, count=len(asst_toks) + 1)
            all_mv = memoryview(bufs[2]) if bufs[2] is not None else memoryview(b"")
            tok_cursor = 0
            for c_start, body_end in asst_chunks:
                nt = body_end - c_start
                b0 = int(all_off[tok_cursor])
                b1 = int(all_off[tok_cursor + nt])
                b_mv = all_mv[b0:b1]
                ends = all_off[tok_cursor + 1 : tok_cursor + nt + 1].astype(np.int64) - b0
                lens = ends - (all_off[tok_cursor : tok_cursor + nt].astype(np.int64) - b0)
                tok_cursor += nt
                last_b = ends - 1
                valid_tok = lens > 0
                blen = b1 - b0
                pos = 1 if (blen >= 1 and b_mv[0] == 10) else 0
                if blen >= pos + 7 and b_mv[pos : pos + 7] == b"<think>":
                    mt = _W_THINK_B.match(b_mv, pos)
                    pos = mt.end() if mt else blen
                body_cat = full_cat[c_start:body_end]
                body_cat[valid_tok & (last_b < pos)] = 3
                tc_spans = [(m.start(), m.end()) for m in _W_TOOL_B.finditer(b_mv, pos)]
                arg_spans = [(m.start(1), m.end(1)) for m in _W_ARGS_B_COPY.finditer(b_mv, pos)]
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
            if U < 4096 and n_ids > 512:
                u32 = uniq_keys.astype(np.uint32)
                bg32 = bg_canon.astype(np.uint32)
                ht = np.zeros(65536, dtype=np.uint8)
                ht[(u32 * _HASH_MUL32) >> _HASH_SHIFT32] = 1
                cand_q = np.flatnonzero(ht[(bg32 * _HASH_MUL32) >> _HASH_SHIFT32])
                if len(cand_q) > 0:
                    bg_cand = bg_canon[cand_q]
                    idx_sub = np.searchsorted(uniq_keys, bg_cand)
                    hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == bg_cand)
                    q_c = cand_q[hit_sub]
                    u_c = idx_sub[hit_sub]
                else:
                    q_c = np.empty(0, dtype=np.int64)
                    u_c = np.empty(0, dtype=np.int64)
            else:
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


def _run_es_worker() -> None:
    """Isolated zero-GIL worker subprocess (`python extra_stream.py --es-worker`)."""
    raw_cfg = sys.stdin.buffer.readline()
    if not raw_cfg:
        return
    cfg = json.loads(raw_cfg.decode("utf-8"))
    with open(cfg["tok_path"], "r", encoding="utf-8") as f:
        tok_d = json.load(f)

    tok_type = tok_d.get("type", "")
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    pad_id = int(cfg["pad_id"])
    is_byte = (tok_type == "byte_v1")
    if is_byte:
        tagger = _LiteByteTagger(bos_id=bos_id)

        def _encode_one(txt: str) -> np.ndarray:
            raw = txt.encode("utf-8")
            n = len(raw)
            if n == 0:
                return np.empty(0, dtype=np.int64)
            out = np.empty(n + 1, dtype=np.int64)
            out[:n] = np.frombuffer(raw, dtype=np.uint8)
            out[n] = eos_id
            return out
    else:
        ctok = _LiteCopyTikTok(tok_d)
        lut_b64 = cfg.get("canon_lut_b64", "")
        if lut_b64:
            canon_lut = np.frombuffer(base64.b64decode(lut_b64), dtype=np.uint16).astype(np.int64)
        else:
            canon_lut = np.arange(ctok.vocab_size, dtype=np.int64)
        tagger = _LiteCopyTagger(ctok, canon_lut)

        def _encode_one(txt: str) -> np.ndarray:
            ids = ctok.encode_to_numpy(txt).astype(np.int64, copy=False)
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

    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    parent_pid = int(cfg["parent_pid"])
    n_workers = max(1, int(cfg["n_workers"]))
    subset_weights = [(str(s), int(w)) for s, w in cfg["subset_weights"]]
    subset_paths = {str(k): str(v) for k, v in cfg["subset_paths"].items()}
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    exclude_repos = set(cfg["exclude_repos"])
    antiloop = bool(cfg.get("antiloop", True))
    lang_balance = bool(cfg.get("lang_balance", True))
    argdense_k = max(1, int(cfg.get("argdense_k", 3)))
    orphan_ramp_frac = max(0.0, min(0.5, float(cfg.get("orphan_ramp_frac", 0.125))))
    orphan_ramp_lo = max(0.0, min(1.0, float(cfg.get("orphan_ramp_lo", 0.25))))
    arg_only_warmup = bool(cfg.get("arg_only_warmup", False))
    open_bins = max(1, int(cfg.get("open_bins", 8)))
    ramp_lo_u8 = int(round(255.0 * orphan_ramp_lo))

    target_T_box = [int(cfg["target_T"])]
    stop_evt = threading.Event()
    out_q = queue.Queue(maxsize=max(8, min(32, int(cfg.get("max_queue", 32)))))

    def _cmd_loop():
        try:
            for raw_ln in sys.stdin.buffer:
                if not raw_ln:
                    break
                try:
                    msg = json.loads(raw_ln.decode("utf-8"))
                except Exception:
                    continue
                cmd = msg.get("cmd")
                if cmd == "set_T":
                    target_T_box[0] = int(msg["T"])
                elif cmd == "stop":
                    stop_evt.set()
                    return
        except BaseException:
            pass
        stop_evt.set()

    def _iter_sub(sub: str, counters: list):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        lang_counts = Counter()
        lang_tot = 0
        lang_skip_seq = 0
        while not stop_evt.is_set():
            if os.getppid() != parent_pid:
                stop_evt.set()
                return
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines_zlib(path):
                if stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                counters[0] += 1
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
                if lang_balance:
                    lg = str(obj.get("language") or "").strip().lower()
                    if lg and lang_tot >= 32 and (lang_counts[lg] / float(lang_tot)) > 0.55:
                        lang_skip_seq += 1
                        if (lang_skip_seq % 3) != 0:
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
                if antiloop and _is_stuck_loop(txt):
                    continue
                if lang_balance:
                    lg = str(obj.get("language") or "").strip().lower()
                    if lg:
                        lang_counts[lg] += 1
                        lang_tot += 1
                counters[1] += 1
                yield txt
            pass_idx += 1

    def _worker_thread(wid: int, sched: list):
        counters = [0, 0]
        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_sub(sub, counters) for sub in uniq_subs}
        sched_pos = (rank + wid) % len(sched)
        k_bins = max(1, int(open_bins))
        bins = []
        pack_T = 0
        doc_seq = wid * 1000003

        def _new_bin(T: int):
            return [
                np.full(T, pad_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=np.uint8),
                0,
            ]

        def _push(T: int, ids_1d: np.ndarray, cats_1d: np.ndarray, elig_u8: np.ndarray):
            d_r, d_k = counters[0], counters[1]
            counters[0] = 0
            counters[1] = 0
            item = (
                T,
                ids_1d.astype(np.uint16, copy=False).tobytes(),
                cats_1d.astype(np.uint8, copy=False).tobytes(),
                elig_u8.astype(np.uint8, copy=False).tobytes(),
                d_r,
                d_k,
            )
            while not stop_evt.is_set():
                if os.getppid() != parent_pid:
                    stop_evt.set()
                    return
                if T != target_T_box[0]:
                    return
                try:
                    out_q.put(item, timeout=0.05)
                    return
                except queue.Full:
                    continue

        try:
            while not stop_evt.is_set():
                if os.getppid() != parent_pid:
                    stop_evt.set()
                    return
                T = target_T_box[0]
                if pack_T != T:
                    bins.clear()
                    pack_T = T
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
                doc_seq += 1
                if L >= T:
                    if L == T:
                        off = 0
                        w_cats = _tag_doc_slice(ids, 0, T)
                    elif argdense_k > 1:
                        full_cats = _tag_doc_slice(ids, 0, L)
                        if (doc_seq & 3) == 0:
                            off = 0
                        else:
                            span = L - T
                            base_u = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                            best_off = 0
                            best_cnt = -1
                            for c_i in range(argdense_k):
                                u = (base_u + c_i * _GOLDEN) % 1.0
                                cand = int(u * span)
                                sl = full_cats[cand : cand + T : 16]
                                cnt = int(np.count_nonzero((sl == 6) | (sl == 7)))
                                if cnt > best_cnt:
                                    best_cnt = cnt
                                    best_off = cand
                            off = best_off
                        w_cats = full_cats[off : off + T].copy()
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                        off = int(phase * (L - T))
                        w_cats = _tag_doc_slice(ids, off, off + T)
                    w_ids = ids[off : off + T]
                    w_elig = np.full(T, 255, dtype=np.uint8)
                    if off > 0:
                        if orphan_ramp_frac > 0.0:
                            r_len = min(T, max(1, int(round(orphan_ramp_frac * T))))
                            w_elig[:r_len] = np.linspace(ramp_lo_u8, 255, r_len, dtype=np.uint8)
                        elif arg_only_warmup:
                            sf = max(1, T // 12)
                            sf_all = min(T, max(sf, T // 4))
                            w_elig[:sf] = 0
                            band = w_cats[sf:sf_all]
                            w_elig[sf:sf_all] = np.where((band == 6) | (band == 7), np.uint8(255), np.uint8(0))
                        else:
                            w_elig[: min(2048, T // 4)] = 0
                    _push(T, w_ids, w_cats, w_elig)
                else:
                    cats = _tag_doc_slice(ids, 0, L)
                    best_bi = -1
                    best_rem = T + 1
                    for bi, b in enumerate(bins):
                        rem = T - b[3]
                        if L <= rem and rem < best_rem:
                            best_rem = rem
                            best_bi = bi
                    if best_bi < 0:
                        if len(bins) >= k_bins:
                            fullest = max(range(len(bins)), key=lambda i: bins[i][3])
                            fb = bins.pop(fullest)
                            if fb[3] > 0:
                                _pad_tail_64(fb[0], fb[3], T, eos_id, pad_id)
                                _push(T, fb[0], fb[1], fb[2])
                        bins.append(_new_bin(T))
                        best_bi = len(bins) - 1
                    b = bins[best_bi]
                    p0 = b[3]
                    b[0][p0 : p0 + L] = ids
                    b[1][p0 : p0 + L] = cats
                    b[2][p0 : p0 + L] = 255
                    p1 = p0 + L
                    b[3] = p1
                    if p1 >= T - 256:
                        fb = bins.pop(best_bi)
                        _pad_tail_64(fb[0], fb[3], T, eos_id, pad_id)
                        _push(T, fb[0], fb[1], fb[2])
        except BaseException:
            return

    threading.Thread(target=_cmd_loop, daemon=True).start()
    bucket_pairs = [[] for _ in range(n_workers)]
    for i, (sub, w) in enumerate(sorted(subset_weights, key=lambda kv: (-int(kv[1]), kv[0]))):
        bucket_pairs[i % n_workers].append((sub, int(w)))
    buckets = []
    for pairs in bucket_pairs:
        rem = {sub: int(w) for sub, w in pairs if int(w) > 0}
        cur = {sub: 0 for sub in rem}
        tot_w = sum(rem.values())
        sched = []
        for _ in range(tot_w):
            for s_k, w_k in rem.items():
                cur[s_k] += w_k
            best_s = max(rem.keys(), key=lambda s_k: (cur[s_k], rem[s_k], s_k))
            sched.append(best_s)
            cur[best_s] -= tot_w
        buckets.append(sched)
    for wid, sched in enumerate(buckets):
        if sched:
            threading.Thread(target=_worker_thread, args=(wid, sched), daemon=True).start()

    out_buf = sys.stdout.buffer
    try:
        while not stop_evt.is_set():
            if os.getppid() != parent_pid:
                stop_evt.set()
                break
            try:
                T, ids_b, cats_b, elig_b, d_r, d_k = out_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if T != target_T_box[0]:
                continue
            out_buf.write(_FRAME_HDR.pack(_FRAME_MAGIC, T, d_r, d_k))
            out_buf.write(ids_b)
            out_buf.write(cats_b)
            out_buf.write(elig_b)
            out_buf.flush()
    except (BrokenPipeError, OSError):
        pass
    finally:
        stop_evt.set()


def _run_pretag_worker() -> None:
    """Zero-torch, zero-GIL worker subprocess (`python extra_stream.py --pretag-worker`).

    Tags a disjoint slice `[doc_lo, doc_hi)` of `merged.u16` directly into `merged_cats.u8` via `os.pwrite`,
    supporting both `byte` (`_LiteByteTagger`) and `copy` (`_LiteCopyTagger`) modes 100% bit-exactly.
    """
    raw_cfg = sys.stdin.buffer.readline()
    if not raw_cfg:
        return
    cfg = json.loads(raw_cfg.decode("utf-8"))
    mode = cfg["mode"]
    eos_id = int(cfg["eos_id"])
    doc_lo = int(cfg["doc_lo"])
    doc_hi = int(cfg["doc_hi"])
    total_toks = int(cfg["total_toks"])

    if mode == "byte":
        tagger = _LiteByteTagger(bos_id=int(cfg["bos_id"]))
    else:
        with open(cfg["tok_path"], "r", encoding="utf-8") as f:
            tok_d = json.load(f)
        tok = _LiteCopyTikTok(tok_d)
        canon_lut = np.load(cfg["canon_path"])
        tagger = _LiteCopyTagger(tok, canon_lut)

    offs = np.load(cfg["offs_path"], mmap_mode="r")
    toks = np.memmap(cfg["toks_path"], dtype=np.uint16, mode="r", shape=(total_toks,))

    fd = os.open(cfg["cats_path"], os.O_WRONLY)
    try:
        buf = bytearray()
        buf_start = -1
        for d in range(doc_lo, doc_hi):
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            if hi <= lo:
                continue
            if buf_start < 0:
                buf_start = lo
            has_eos = int(toks[hi - 1]) == eos_id
            end_no_eos = (hi - 1) if has_eos else hi
            L = hi - lo
            c = tagger.tag_session_slice(toks[lo:end_no_eos], 0, L)
            buf.extend(c.tobytes())
            if len(buf) >= (8 << 20):
                os.pwrite(fd, buf, buf_start)
                buf.clear()
                buf_start = -1
        if buf and buf_start >= 0:
            os.pwrite(fd, buf, buf_start)
            buf.clear()
    finally:
        os.close(fd)


def run_pretag_workers(
    *,
    mode: str,
    toks_path: str,
    offs: np.ndarray,
    cats_path: str,
    total_toks: int,
    doc_lo: int,
    doc_hi: int,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    n_workers: int = 4,
    bos_id: int = 256,
    tok_path: str = "",
    canon_lut: np.ndarray = None,
) -> bool:
    """Spawns `n_workers` lightweight zero-torch `--pretag-worker` subprocesses for `[doc_lo, doc_hi)`."""
    n_docs = max(0, int(doc_hi) - int(doc_lo))
    if n_docs == 0:
        return True
    n_w = max(1, min(int(n_workers), n_docs))
    offs_tmp = os.path.join(tmp_dir, f"_pt_offs_r{rank}.npy")
    canon_tmp = os.path.join(tmp_dir, f"_pt_canon_r{rank}.npy") if mode != "byte" else ""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    script_path = os.path.abspath(__file__)
    procs = []
    try:
        np.save(offs_tmp, np.asarray(offs, dtype=np.int64))
        if mode != "byte":
            np.save(canon_tmp, np.asarray(canon_lut, dtype=np.int64))
        sub_bounds = np.linspace(doc_lo, doc_hi, n_w + 1, dtype=np.int64)
        for w in range(n_w):
            w_lo, w_hi = int(sub_bounds[w]), int(sub_bounds[w + 1])
            if w_hi <= w_lo:
                continue
            cfg = {
                "mode": mode,
                "eos_id": int(eos_id),
                "bos_id": int(bos_id),
                "doc_lo": w_lo,
                "doc_hi": w_hi,
                "total_toks": int(total_toks),
                "toks_path": toks_path,
                "offs_path": offs_tmp,
                "cats_path": cats_path,
                "tok_path": tok_path,
                "canon_path": canon_tmp,
            }
            p = subprocess.Popen(
                [sys.executable, script_path, "--pretag-worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
            )
            p.stdin.write((json.dumps(cfg) + "\n").encode("utf-8"))
            p.stdin.close()
            procs.append(p)
        ok = True
        for p in procs:
            rc = p.wait()
            stderr_b = p.stderr.read() if p.stderr is not None else b""
            if p.stderr is not None:
                p.stderr.close()
            if rc != 0:
                ok = False
                if stderr_b:
                    sys.stderr.write(stderr_b.decode("utf-8", errors="replace"))
        return ok
    except Exception:
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass
        return False
    finally:
        for fp in (offs_tmp, canon_tmp):
            if fp:
                try:
                    os.unlink(fp)
                except OSError:
                    pass


if __name__ == "__main__":
    if "--es-worker" in sys.argv:
        _run_es_worker()
    elif "--pretag-worker" in sys.argv:
        _run_pretag_worker()
