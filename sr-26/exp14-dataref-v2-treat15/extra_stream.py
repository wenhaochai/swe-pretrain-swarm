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
import atexit
import base64
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zlib
from collections import deque

import numpy as np

if "--worker_cfg" not in sys.argv:
    try:
        import pyarrow as _pa
        _HAS_PA = True
    except Exception:
        _pa = None
        _HAS_PA = False
else:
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
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow or chunked C zlib."""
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
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        rem = b""
        with open(path, "rb", buffering=2 * 1024 * 1024) as f:
            while True:
                chunk = f.read(2 * 1024 * 1024)
                if not chunk:
                    tail = rem + dec.flush()
                    if tail:
                        for ln in tail.splitlines(keepends=True):
                            yield ln
                    return
                data = rem + dec.decompress(chunk)
                if dec.unused_data:
                    # Multi-member gzip stream support
                    rem_u = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    while rem_u:
                        data += dec.decompress(rem_u)
                        rem_u = dec.unused_data
                        if rem_u:
                            dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                nl = data.rfind(b"\n")
                if nl < 0:
                    rem = data
                else:
                    block = data[: nl + 1]
                    rem = data[nl + 1 :]
                    for ln in block.splitlines(keepends=True):
                        yield ln
    except Exception:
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
        crop_bos_align: bool = False,
        win_local_cats: bool = False,
        max_T: int = 32768,
        off_gil_proc: bool = False,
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
        self.crop_bos_align = bool(crop_bos_align)
        self.win_local_cats = bool(win_local_cats)
        self._max_T = max(int(target_T), int(max_T))
        self.off_gil_proc = bool(off_gil_proc)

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
        self._threads = []
        self._procs = []
        self._ring_dir = None
        self._mm_ctrl = None
        self._mm_state = None
        self._mm_ids = None
        self._mm_cats = None
        self._mm_elig = None
        self._cap_per_w = 0
        self._r_pos = []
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

    def _start_off_gil_procs(self, buckets: list) -> bool:
        act_buckets = [b for b in buckets if b]
        if not act_buckets:
            return False
        nw = len(act_buckets)
        cap_w = max(8, (max(16, int(self._win_q.maxlen)) + nw - 1) // nw)
        T_max = int(self._max_T)
        base_tmp = "/tmp"
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            try:
                if shutil.disk_usage("/dev/shm").free > (4 << 30):
                    base_tmp = "/dev/shm"
            except OSError:
                pass
        ring_dir = f"{base_tmp}/nanotb_exring_{os.getuid()}_p{os.getpid()}_r{self.rank}_{id(self)}"
        os.makedirs(ring_dir, mode=0o755, exist_ok=True)
        self._ring_dir = ring_dir
        self._cap_per_w = cap_w
        self._r_pos = [0] * nw
        self._rr_wid = 0

        ctok_path = os.path.join(ring_dir, "ctok.json")
        self.ctok.save(ctok_path)
        tag_path = os.path.join(ring_dir, "tagger.npz")
        np.savez(
            tag_path,
            canon_lut=np.asarray(self.tagger.canon_lut, dtype=np.int64),
            sh_id=np.int64(-1 if self.tagger.sh_id is None else self.tagger.sh_id),
            eh_id=np.int64(-1 if self.tagger.eh_id is None else self.tagger.eh_id),
            eot_id=np.int64(-1 if self.tagger.eot_id is None else self.tagger.eot_id),
            asst_ids=np.asarray(self.tagger.asst_ids, dtype=np.int64),
            user_ids=np.asarray(self.tagger.user_ids, dtype=np.int64),
            sys_ids=np.asarray(self.tagger.sys_ids, dtype=np.int64),
            enabled=np.int64(1 if self.tagger.enabled else 0),
        )

        ctrl_p = os.path.join(ring_dir, "ctrl.i64")
        state_p = os.path.join(ring_dir, "state.i32")
        ids_p = os.path.join(ring_dir, "ids.i32")
        cats_p = os.path.join(ring_dir, "cats.u8")
        elig_p = os.path.join(ring_dir, "elig.u8")

        self._mm_ctrl = np.memmap(ctrl_p, dtype=np.int64, mode="w+", shape=(2 + 3 * nw,))
        self._mm_ctrl[:] = 0
        self._mm_ctrl[0] = int(self._target_T)
        self._mm_ctrl.flush()

        self._mm_state = np.memmap(state_p, dtype=np.int32, mode="w+", shape=(nw, cap_w, 2))
        self._mm_state[:] = 0
        self._mm_state.flush()

        self._mm_ids = np.memmap(ids_p, dtype=np.int32, mode="w+", shape=(nw, cap_w, T_max))
        self._mm_cats = np.memmap(cats_p, dtype=np.uint8, mode="w+", shape=(nw, cap_w, T_max))
        self._mm_elig = np.memmap(elig_p, dtype=np.uint8, mode="w+", shape=(nw, cap_w, T_max))

        cfg = {
            "ring_dir": ring_dir,
            "ctok_path": ctok_path,
            "tag_path": tag_path,
            "nw": nw,
            "cap_w": cap_w,
            "T_max": T_max,
            "rank": self.rank,
            "world": self.world,
            "seed": self.seed,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "exclude_repos": sorted(self.exclude_repos),
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "crop_bos_align": self.crop_bos_align,
            "win_local_cats": self.win_local_cats,
            "buckets": act_buckets,
            "parent_pid": os.getpid(),
        }
        cfg_path = os.path.join(ring_dir, "worker_cfg.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        w_env = dict(os.environ)
        w_env.update({
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": "",
        })
        script_p = os.path.abspath(__file__)
        for wid in range(nw):
            p = subprocess.Popen(
                [sys.executable, "-I", script_p, "--worker_cfg", cfg_path, "--wid", str(wid)],
                env=w_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._procs.append(p)
        atexit.register(self.stop)
        if os.environ.get("SR26_WAIT_OFF_GIL_READY") == "1":
            t_w0 = time.perf_counter()
            while time.perf_counter() - t_w0 < 6.0:
                if int(self._mm_ctrl[4::3].sum()) >= 1:
                    break
                time.sleep(0.03)
        return True

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        if self.off_gil_proc:
            return self._start_off_gil_procs(buckets)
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
            if self._mm_ctrl is not None:
                self._mm_ctrl[0] = T
                if self._mm_state is not None:
                    cap_w = self._cap_per_w
                    for wid in range(len(self._r_pos)):
                        for _ in range(cap_w):
                            slot = self._r_pos[wid] % cap_w
                            if int(self._mm_state[wid, slot, 0]) != 1:
                                break
                            if int(self._mm_state[wid, slot, 1]) == T:
                                break
                            self._mm_state[wid, slot, 0] = 0
                            self._r_pos[wid] += 1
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
        if self._mm_state is not None:
            nw = len(self._r_pos)
            cap_w = self._cap_per_w
            for k in range(nw):
                wid = (self._rr_wid + k) % nw
                for _ in range(cap_w):
                    slot = self._r_pos[wid] % cap_w
                    if int(self._mm_state[wid, slot, 0]) != 1:
                        break
                    w_T = int(self._mm_state[wid, slot, 1])
                    if w_T == T:
                        ids = self._mm_ids[wid, slot, :T].astype(np.int64)
                        cats = self._mm_cats[wid, slot, :T].copy()
                        elig = self._mm_elig[wid, slot, :T].astype(bool)
                        self._mm_state[wid, slot, 0] = 0
                        self._r_pos[wid] += 1
                        self._rr_wid = (wid + 1) % nw
                        self.wins_popped += 1
                        return (ids, cats, elig)
                    # Stale T from previous stage: release slot immediately
                    self._mm_state[wid, slot, 0] = 0
                    self._r_pos[wid] += 1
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
        if self._mm_ctrl is not None:
            try:
                self._mm_ctrl[1] = 1
                self.docs_read = int(self._mm_ctrl[2::3].sum())
                self.docs_kept = int(self._mm_ctrl[3::3].sum())
                self.wins_produced = int(self._mm_ctrl[4::3].sum())
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
        self._procs = []
        self._mm_ctrl = None
        self._mm_state = None
        self._mm_ids = None
        self._mm_cats = None
        self._mm_elig = None
        if self._ring_dir is not None:
            shutil.rmtree(self._ring_dir, ignore_errors=True)
            self._ring_dir = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        if self._mm_ctrl is not None:
            try:
                self.docs_read = int(self._mm_ctrl[2::3].sum())
                self.docs_kept = int(self._mm_ctrl[3::3].sum())
                self.wins_produced = int(self._mm_ctrl[4::3].sum())
            except Exception:
                pass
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
            if self.win_local_cats and lo > 0 and hasattr(self.tagger, "tag_session_with_span_ref"):
                sh_id = getattr(self.tagger, "sh_id", None)
                if sh_id is not None and sh_id >= 0:
                    sh_pos = np.flatnonzero(ids[: lo + 1] == sh_id)
                    p0 = int(sh_pos[-1]) if len(sh_pos) > 0 else lo
                else:
                    p0 = lo
                c_loc, ref_loc = self.tagger.tag_session_with_span_ref(ids[p0:c_hi], c_hi - p0)
                s0 = lo - p0
                L_sl = c_hi - lo
                c_sub = c_loc[s0 : s0 + L_sl].copy()
                ref_sub = ref_loc[s0 : s0 + L_sl]
                k_arr = np.arange(L_sl, dtype=np.int32)
                m7 = (c_sub == 7) & (ref_sub > k_arr)
                if np.any(m7):
                    c_sub[m7] = 6
                m8 = (c_sub == 8) & (ref_sub >= 0)
                if np.any(m8):
                    drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= L_sl)
                    if np.any(drop8):
                        c_sub[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
                out[:L_sl] = c_sub
            else:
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
                    if self.crop_bos_align and off > 0:
                        sh_id = getattr(self.tagger, "sh_id", None)
                        slack = min(min(256, T // 8), max(0, L - (off + T)))
                        if sh_id is not None and sh_id >= 0 and slack > 0:
                            sh_hits = np.flatnonzero(ids[off : off + slack] == sh_id)
                            if len(sh_hits) > 0:
                                off = off + int(sh_hits[0])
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


# ------------------------------------ Zero-GIL standalone subprocess worker (no torch import!)
_SYSTEM_HEADER_STR = "<|start_header_id|>system<|end_header_id|>"
_THINK_B_RE = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B_RE = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B_RE = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


class _LiteCopyTikTok:
    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.vocab_size = int(d["vocab_size"])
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
        self._header_ids = self._enc.encode(_SYSTEM_HEADER_STR, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER_STR, start):
            start_body = start + len(_SYSTEM_HEADER_STR)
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
    def __init__(self, ctok: _LiteCopyTikTok, npz_path: str):
        self.pb = ctok.pb
        self.pb_lens = ctok.pb_lens
        z = np.load(npz_path)
        self.canon_lut = z["canon_lut"]
        sh = int(z["sh_id"])
        eh = int(z["eh_id"])
        eot = int(z["eot_id"])
        self.sh_id = None if sh < 0 else sh
        self.eh_id = None if eh < 0 else eh
        self.eot_id = None if eot < 0 else eot
        self.asst_ids = z["asst_ids"].tolist()
        self.user_ids = z["user_ids"].tolist()
        self.sys_ids = z["sys_ids"].tolist()
        self.enabled = bool(int(z["enabled"]))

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

    def _base_turn_cats(self, ids_no_eos: np.ndarray, full_len: int):
        n_ids = len(ids_no_eos)
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return None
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
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B_RE.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B_RE.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B_RE.finditer(b_raw, pos)]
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
        return full_cat

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)
        full_cat = self._base_turn_cats(ids_no_eos, max(n_ids, c_hi))
        if full_cat is None:
            return np.full(out_len, 6, dtype=np.uint8)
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

    def tag_session_with_span_ref(self, ids_no_eos: np.ndarray, full_len: int = None):
        n_ids = len(ids_no_eos)
        if full_len is None:
            full_len = n_ids
        span_ref = np.full(full_len, -1, dtype=np.int32)
        if not self.enabled or n_ids == 0:
            return np.full(full_len, 6, dtype=np.uint8), span_ref
        full_cat = self._base_turn_cats(ids_no_eos, full_len)
        if full_cat is None:
            return np.full(full_len, 6, dtype=np.uint8), span_ref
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
            if len(q_c) > 0:
                uq_s = np.sort((u_c.astype(np.int64) << 32) | (q_c.astype(np.int64) & 0xFFFFFFFF))
                key_arg = (inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF)
                idx_self = np.searchsorted(uq_s, key_arg, side="left")
                has_prev = idx_self > 0
                prev_idx = np.maximum(0, idx_self - 1)
                same_u = has_prev & ((uq_s[prev_idx] >> 32) == inv_arg)
                if np.any(same_u):
                    prev_q = (uq_s[prev_idx[same_u]] & 0xFFFFFFFF).astype(np.int64)
                    ap_cpy = arg_pos[same_u]
                    full_cat[ap_cpy] = 7
                    valid_ap = ap_cpy < full_len
                    if np.any(valid_ap):
                        span_ref[ap_cpy[valid_ap]] = np.minimum(
                            0x3FFFFFFF, (ap_cpy[valid_ap] - prev_q[valid_ap])
                        ).astype(np.int32)

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                m_v = (q_c < last_i_arg[u_c]) & rare_u[u_c]
                if np.any(m_v):
                    q_v = q_c[m_v]
                    u_v = u_c[m_v]
                    arg_uq = np.sort((inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF))
                    key_src = (u_v.astype(np.int64) << 32) | ((q_v.astype(np.int64) + 1) & 0xFFFFFFFF)
                    idx_cons = np.minimum(len(arg_uq) - 1, np.searchsorted(arg_uq, key_src, side="left"))
                    min_arg_pos = ((arg_uq[idx_cons] & 0xFFFFFFFF).astype(np.int64)) + 1

                    earliest_ap = np.full(n_ids, n_ids + 1, dtype=np.int64)
                    np.minimum.at(earliest_ap, q_v, min_arg_pos)
                    np.minimum.at(earliest_ap, q_v + 1, min_arg_pos)

                    cat_slice = full_cat[:n_ids]
                    orig_elig = (cat_slice == 0) | (cat_slice == 3)
                    is_src = (earliest_ap <= n_ids) & orig_elig
                    if np.any(is_src):
                        s_pos = np.flatnonzero(is_src)
                        orig_3 = (cat_slice[s_pos] == 3).astype(np.int32)
                        cat_slice[s_pos] = 8
                        vs = s_pos < full_len
                        if np.any(vs):
                            sp_v = s_pos[vs]
                            lead = np.minimum(0x1FFFFFFF, earliest_ap[sp_v] - sp_v).astype(np.int32)
                            span_ref[sp_v] = (lead << 1) | orig_3[vs]
        return full_cat[:full_len], span_ref


def _run_off_gil_worker_main(cfg_path: str, wid: int) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ring_dir = cfg["ring_dir"]
    nw = int(cfg["nw"])
    cap_w = int(cfg["cap_w"])
    T_max = int(cfg["T_max"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    exclude_repos = set(cfg["exclude_repos"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    crop_bos_align = bool(cfg["crop_bos_align"])
    win_local_cats = bool(cfg["win_local_cats"])
    sched = list(cfg["buckets"][wid])
    parent_pid = int(cfg["parent_pid"])

    ctok = _LiteCopyTikTok(cfg["ctok_path"])
    tagger = _LiteTagger(ctok, cfg["tag_path"])

    mm_ctrl = np.memmap(os.path.join(ring_dir, "ctrl.i64"), dtype=np.int64, mode="r+", shape=(2 + 3 * nw,))
    mm_state = np.memmap(os.path.join(ring_dir, "state.i32"), dtype=np.int32, mode="r+", shape=(nw, cap_w, 2))
    mm_ids = np.memmap(os.path.join(ring_dir, "ids.i32"), dtype=np.int32, mode="r+", shape=(nw, cap_w, T_max))
    mm_cats = np.memmap(os.path.join(ring_dir, "cats.u8"), dtype=np.uint8, mode="r+", shape=(nw, cap_w, T_max))
    mm_elig = np.memmap(os.path.join(ring_dir, "elig.u8"), dtype=np.uint8, mode="r+", shape=(nw, cap_w, T_max))

    c_base = 2 + 3 * wid
    rng = np.random.default_rng(int(cfg["seed"]) + 104729 * (rank + 1) + 7919 * (wid + 1))

    def _alive() -> bool:
        if int(mm_ctrl[1]) != 0:
            return False
        if os.getppid() != parent_pid:
            return False
        return True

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

    def _tag_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            if win_local_cats and lo > 0:
                sh_id = tagger.sh_id
                if sh_id is not None and sh_id >= 0:
                    sh_pos = np.flatnonzero(ids[: lo + 1] == sh_id)
                    p0 = int(sh_pos[-1]) if len(sh_pos) > 0 else lo
                else:
                    p0 = lo
                c_loc, ref_loc = tagger.tag_session_with_span_ref(ids[p0:c_hi], c_hi - p0)
                s0 = lo - p0
                L_sl = c_hi - lo
                c_sub = c_loc[s0 : s0 + L_sl].copy()
                ref_sub = ref_loc[s0 : s0 + L_sl]
                k_arr = np.arange(L_sl, dtype=np.int32)
                m7 = (c_sub == 7) & (ref_sub > k_arr)
                if np.any(m7):
                    c_sub[m7] = 6
                m8 = (c_sub == 8) & (ref_sub >= 0)
                if np.any(m8):
                    drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= L_sl)
                    if np.any(drop8):
                        c_sub[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
                out[:L_sl] = c_sub
            else:
                out[: c_hi - lo] = tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        is_ls = sub in lang_sorted_subs
        do_strip = sub in strip_stub_subs
        res_buf = []
        res_cap = 4 if is_ls else 1
        pass_idx = 0
        while _alive():
            target_rem = (rank + pass_idx) % world
            line_idx = 0
            for raw in _open_gz_lines(path):
                if not _alive():
                    return
                if (line_idx % world) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                mm_ctrl[c_base + 0] += 1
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
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                mm_ctrl[c_base + 1] += 1
                if res_cap <= 1:
                    yield txt
                else:
                    if len(res_buf) < res_cap:
                        res_buf.append(txt)
                    else:
                        j = int(rng.integers(res_cap))
                        out_txt = res_buf[j]
                        res_buf[j] = txt
                        yield out_txt
            while res_buf and _alive():
                j = int(rng.integers(len(res_buf)))
                yield res_buf.pop(j)
            pass_idx += 1

    w_pos = 0

    def _emit(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
        nonlocal w_pos
        T = len(ids_1d)
        slot = w_pos % cap_w
        while int(mm_state[wid, slot, 0]) != 0:
            if not _alive():
                return False
            time.sleep(0.015)
        mm_ids[wid, slot, :T] = ids_1d
        mm_cats[wid, slot, :T] = cats_1d
        mm_elig[wid, slot, :T] = elig_1d
        mm_state[wid, slot, 1] = T
        mm_state[wid, slot, 0] = 1
        w_pos += 1
        mm_ctrl[c_base + 2] += 1
        return True

    def _build_cropped_win(ids: np.ndarray, L: int, off: int, T: int):
        if crop_bos_align and off > 0:
            sh_id = tagger.sh_id
            slack = min(min(256, T // 8), max(0, L - (off + T)))
            if sh_id is not None and sh_id >= 0 and slack > 0:
                sh_hits = np.flatnonzero(ids[off : off + slack] == sh_id)
                if len(sh_hits) > 0:
                    off = off + int(sh_hits[0])
        w_ids = ids[off : off + T].copy()
        w_cats = _tag_slice(ids, off, off + T)
        w_elig = np.ones(T, dtype=bool)
        if off > 0:
            sf = min(2048, T // 4)
            w_elig[:sf] = False
        return w_ids, w_cats, w_elig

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
        pack_ids = np.full(T, bos_id, dtype=np.int64)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=bool)
        pack_pos = 0
        pack_T = T

    try:
        while _alive():
            T = min(T_max, max(64, int(mm_ctrl[0])))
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
                    offs_list = [0]
                elif L >= 2 * T:
                    ph = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    span = L - 2 * T
                    o1 = int(0.5 * ph * max(1, span))
                    o2 = o1 + T + int((1.0 - 0.5 * ph) * max(0, span - o1))
                    o2 = min(o2, L - T)
                    offs_list = [o1, o2]
                else:
                    ph = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    offs_list = [int(ph * (L - T))]
                for off in offs_list:
                    cur_T = min(T_max, max(64, int(mm_ctrl[0])))
                    if cur_T != T or off + cur_T > L:
                        break
                    w_ids, w_cats, w_elig = _build_cropped_win(ids, L, off, T)
                    if not _emit(w_ids, w_cats, w_elig):
                        return
            else:
                cats = _tag_slice(ids, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit(pack_ids, pack_cats, pack_elig):
                        return
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = True
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit(pack_ids, pack_cats, pack_elig):
                        return
                    _reset_pack(T)
    except BaseException:
        return


if __name__ == "__main__":
    import argparse as _ap

    _p = _ap.ArgumentParser()
    _p.add_argument("--worker_cfg", type=str, required=True)
    _p.add_argument("--wid", type=int, required=True)
    _a = _p.parse_args()
    _run_off_gil_worker_main(_a.worker_cfg, _a.wid)
