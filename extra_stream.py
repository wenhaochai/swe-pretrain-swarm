"""Zero-GIL out-of-process `<train_dir>/extra/` streaming & window-scoped 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention in `train.py` (reclaims the 618 ms -> 433 ms/step slowdown in data_ref v2):
  gzip decompression, JSON parsing, regex stub cleanup, BPE tokenization, and window-scoped 9-category tagging run
  inside an isolated `subprocess.Popen` worker (`CUDA_VISIBLE_DEVICES=""`, `close_fds=True`, zero `torch` / NCCL state).
  `train.py` receives pre-packed `(ids, cats, elig)` frames over an OS pipe via C `readinto` (GIL released, ~15 us/win),
  with natural OS pipe backpressure when the bounded local queue is full and immediate cleanup on `stop()` / EOF.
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
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

_FRAME_MAGIC = 0x45585732
_FRAME_HDR = struct.Struct("<IIQQQ")  # magic, T, docs_read, docs_kept, wins_produced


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
        if pos > 0 and int(ids[pos - 1]) != eos_id:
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


def _read_exact(stream, buf: bytearray) -> bool:
    """Read exact `len(buf)` bytes via C `readinto` (releases Python GIL while waiting/copying)."""
    mv = memoryview(buf)
    n = len(buf)
    got = 0
    while got < n:
        try:
            r = stream.readinto(mv[got:])
        except Exception:
            return False
        if not r:
            return False
        got += r
    return True


class ExtraWindowStream:
    """Per-rank zero-GIL out-of-process feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._space_evt = threading.Event()
        self._space_evt.set()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._proc = None
        self._reader_thr = None
        self._cfg_path = None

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

    def _build_worker_manifest(self) -> dict:
        tok = self.ctok
        tag = self.tagger
        tok_payload = {
            "pat_str": tok.pat_str,
            "mergeable_ranks": tok.mergeable_ranks,
            "special_tokens": dict(tok.special_tokens),
            "system_bodies": dict(getattr(tok, "system_bodies", None) or {}),
            "vocab_size": int(tok.vocab_size),
            "bos_id": int(self.bos_id),
            "eos_id": int(self.eos_id),
        }
        tag_payload = {
            "enabled": bool(getattr(tag, "enabled", False)),
            "sh_id": getattr(tag, "sh_id", None),
            "eh_id": getattr(tag, "eh_id", None),
            "eot_id": getattr(tag, "eot_id", None),
            "asst_ids": list(getattr(tag, "asst_ids", ())),
            "user_ids": list(getattr(tag, "user_ids", ())),
            "sys_ids": list(getattr(tag, "sys_ids", ())),
            "canon_lut": np.asarray(tag.canon_lut, dtype=np.int64),
        }
        return {
            "tok": tok_payload,
            "tag": tag_payload,
            "rank": self.rank,
            "world": self.world,
            "seed": self.seed,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": self.exclude_repos,
            "subset_weights": list(self._subset_weights),
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": set(self._lang_sorted_subs),
            "strip_stub_subs": set(self._strip_stub_subs),
            "n_workers": self._n_workers,
            "target_T": int(self._target_T),
        }

    def start(self) -> bool:
        if not self.enabled:
            return False
        if self._proc is not None:
            return True
        self._stop_evt.clear()
        self._space_evt.set()
        manifest = self._build_worker_manifest()
        tmp_dir = tempfile.gettempdir()
        fd, cfg_path = tempfile.mkstemp(prefix=f"nanotb_exw_r{self.rank}_", suffix=".pkl", dir=tmp_dir)
        with os.fdopen(fd, "wb") as f:
            pickle.dump(manifest, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._cfg_path = cfg_path

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"

        self._proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker", cfg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            close_fds=True,
            env=env,
        )
        self._reader_thr = threading.Thread(
            target=self._ipc_reader_loop,
            name=f"extra_ipc_r{self.rank}",
            daemon=True,
        )
        self._reader_thr.start()
        atexit.register(self.stop)
        return True

    def _ipc_reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        stream = io.BufferedReader(proc.stdout, buffer_size=512 * 1024)
        hdr_buf = bytearray(_FRAME_HDR.size)
        pay_buf = bytearray()
        max_fill = self._win_q.maxlen - 2
        try:
            while not self._stop_evt.is_set():
                while not self._stop_evt.is_set():
                    with self._lock:
                        full = len(self._win_q) >= max_fill
                        if full:
                            self._space_evt.clear()
                    if not full:
                        break
                    self._space_evt.wait(timeout=0.05)
                if self._stop_evt.is_set():
                    break
                if not _read_exact(stream, hdr_buf):
                    break
                magic, T, d_read, d_kept, w_prod = _FRAME_HDR.unpack(hdr_buf)
                if magic != _FRAME_MAGIC or T <= 0 or T > (1 << 20):
                    break
                need = int(T) * 6
                if len(pay_buf) != need:
                    pay_buf = bytearray(need)
                if not _read_exact(stream, pay_buf):
                    break
                ids_1d = np.frombuffer(pay_buf, dtype=np.uint32, count=T).astype(np.int64)
                cats_1d = np.frombuffer(pay_buf, dtype=np.uint8, offset=4 * T, count=T).copy()
                elig_1d = np.frombuffer(pay_buf, dtype=np.bool_, offset=5 * T, count=T).copy()
                with self._lock:
                    self.docs_read = int(d_read)
                    self.docs_kept = int(d_kept)
                    self.wins_produced = int(w_prod)
                    if int(T) == self._target_T:
                        self._win_q.append((ids_1d, cats_1d, elig_1d))
        except BaseException:
            return

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            with self._lock:
                self._target_T = T
                self._win_q.clear()
                self._space_evt.set()
            proc = self._proc
            if proc is not None and proc.stdin is not None and proc.poll() is None:
                try:
                    proc.stdin.write(f"T {T}\n".encode("ascii"))
                    proc.stdin.flush()
                except Exception:
                    pass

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
                self._space_evt.set()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        self._space_evt.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.write(b"STOP\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
        thr = self._reader_thr
        self._reader_thr = None
        if thr is not None:
            thr.join(timeout=1.5)
        cfg_p = self._cfg_path
        self._cfg_path = None
        if cfg_p and os.path.exists(cfg_p):
            try:
                os.unlink(cfg_p)
            except OSError:
                pass

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )


# ==============================================================================
# Isolated Out-of-Process Child Producer (Zero PyTorch / CUDA / NCCL imports)
# ==============================================================================
class _LiteTikTok:
    def __init__(self, d: dict):
        import tiktoken

        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.vocab_size = int(d["vocab_size"])
        self.mergeable_ranks = d["mergeable_ranks"]
        self.special_tokens = d["special_tokens"]
        self.system_bodies = d["system_bodies"]
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=d["pat_str"],
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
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


class _LiteWindowTagger:
    """Window-scoped 9-category tagger: assigns roles from the enclosing turn boundary and computes
    exact 2-gram `canon_lut` prequential copy-splitting strictly within `[lo, c_hi)` (A3b_win_scope_tag)."""

    def __init__(self, tok: _LiteTikTok, td: dict):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.enabled = bool(td["enabled"])
        self.sh_id = td["sh_id"]
        self.eh_id = td["eh_id"]
        self.eot_id = td["eot_id"]
        self.asst_ids = td["asst_ids"]
        self.user_ids = td["user_ids"]
        self.sys_ids = td["sys_ids"]
        self.canon_lut = np.asarray(td["canon_lut"], dtype=np.int64)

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

    def tag_window_slice(self, ids_no_eos: np.ndarray, lo: int, hi: int) -> np.ndarray:
        out_len = max(0, hi - lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_doc = len(ids_no_eos)
        if not self.enabled or n_doc == 0:
            return np.full(out_len, 6, dtype=np.uint8)
        c_hi = min(hi, n_doc)
        if c_hi <= lo:
            return np.zeros(out_len, dtype=np.uint8)

        # Start from the enclosing turn boundary at/before `lo` so straddling assistant turns get exact roles
        if lo > 0:
            prev_sh = np.flatnonzero(ids_no_eos[: lo + 1] == self.sh_id)
            base = int(prev_sh[-1]) if len(prev_sh) > 0 else 0
        else:
            base = 0
        sub_ids = ids_no_eos[base:c_hi]
        n_sub = len(sub_ids)
        sh_positions = np.flatnonzero(sub_ids == self.sh_id)
        eots = np.flatnonzero(sub_ids == self.eot_id)
        if len(sh_positions) == 0:
            out = np.zeros(out_len, dtype=np.uint8)
            out[: c_hi - lo] = 6
            return out

        role_sub = np.zeros(n_sub, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        for p in sh_positions:
            p = int(p)
            if self._match_role(sub_ids, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_sub - 1
                    has_eot = False
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)
                if body_end > c_start:
                    body_ids = sub_ids[c_start:body_end]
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
                role_sub[c_start : q + 1] = loc_cat
            elif self._match_role(sub_ids, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_sub - 1)
                if q >= c_start:
                    role_sub[c_start : q + 1] = 2
            elif self._match_role(sub_ids, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_sub - 1)
                if q >= c_start:
                    role_sub[c_start : q + 1] = 1

        # Window-scoped [lo, c_hi) 2-gram prequential copy split (6 vs 7 + hindsight 8)
        win_ids = np.asarray(ids_no_eos[lo:c_hi], dtype=np.int64)
        win_cat = role_sub[lo - base : c_hi - base].copy()
        n_win = len(win_ids)
        arg_pos = np.flatnonzero(win_cat == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_win >= 2:
            canon_ids = self.canon_lut[win_ids]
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
            first_q = np.full(U, n_win + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)
            win_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_win, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            win_cat[src_tok_mask & ((win_cat == 0) | (win_cat == 3))] = 8

        out = np.zeros(out_len, dtype=np.uint8)
        out[:n_win] = win_cat
        return out


def _run_child_worker(cfg_path: str) -> None:
    try:
        with open(cfg_path, "rb") as f:
            cfg = pickle.load(f)
    finally:
        try:
            os.unlink(cfg_path)
        except OSError:
            pass

    tok = _LiteTikTok(cfg["tok"])
    tagger = _LiteWindowTagger(tok, cfg["tag"])
    bos_id = tok.bos_id
    eos_id = tok.eos_id
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    exclude_repos = set(cfg["exclude_repos"] or ())
    subset_weights = list(cfg["subset_weights"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    n_workers = max(1, int(cfg["n_workers"]))

    state = {
        "target_T": int(cfg["target_T"]),
        "docs_read": 0,
        "docs_kept": 0,
        "wins_produced": 0,
    }
    stop_evt = threading.Event()
    out_lock = threading.Lock()
    cnt_lock = threading.Lock()
    out_stream = sys.stdout.buffer

    def _stdin_ctrl():
        try:
            while not stop_evt.is_set():
                ln = sys.stdin.buffer.readline()
                if not ln:
                    break
                cmd = ln.strip()
                if cmd == b"STOP":
                    break
                if cmd.startswith(b"T "):
                    try:
                        state["target_T"] = int(cmd[2:].strip())
                    except Exception:
                        pass
        except BaseException:
            pass
        stop_evt.set()
        os._exit(0)

    threading.Thread(target=_stdin_ctrl, daemon=True).start()

    def _encode_one(text: str) -> np.ndarray:
        ids = tok.encode_to_numpy(text).astype(np.int64, copy=False)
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
            out[: c_hi - lo] = tagger.tag_window_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not stop_evt.is_set():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                with cnt_lock:
                    state["docs_read"] += 1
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
                with cnt_lock:
                    state["docs_kept"] += 1
                yield txt
            pass_idx += 1

    def _emit_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray):
        T_w = len(ids_1d)
        ids_b = np.asarray(ids_1d, dtype=np.uint32).tobytes()
        cats_b = np.asarray(cats_1d, dtype=np.uint8).tobytes()
        elig_b = np.asarray(elig_1d, dtype=np.uint8).tobytes()
        with out_lock:
            if stop_evt.is_set():
                return
            with cnt_lock:
                state["wins_produced"] += 1
                d_r = state["docs_read"]
                d_k = state["docs_kept"]
                w_p = state["wins_produced"]
            hdr = _FRAME_HDR.pack(_FRAME_MAGIC, T_w, d_r, d_k, w_p)
            try:
                out_stream.write(hdr)
                out_stream.write(ids_b)
                out_stream.write(cats_b)
                out_stream.write(elig_b)
                out_stream.flush()
            except BaseException:
                stop_evt.set()
                os._exit(0)

    def _worker_thread(wid: int, sched: list):
        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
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

        try:
            while not stop_evt.is_set():
                T = int(state["target_T"])
                if pack_ids is None or pack_T != T:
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
                doc_seq += 1
                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = _tag_doc_slice(ids, off, off + T)
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(2048, T // 4)
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = _tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return

    buckets = [[] for _ in range(n_workers)]
    for i, (sub, w) in enumerate(subset_weights):
        buckets[i % n_workers].extend([sub] * w)
    thrs = []
    for wid, sched in enumerate(buckets):
        if sched:
            t = threading.Thread(target=_worker_thread, args=(wid, sched), daemon=True)
            t.start()
            thrs.append(t)
    for t in thrs:
        t.join()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _run_child_worker(sys.argv[2])
