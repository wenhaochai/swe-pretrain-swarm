"""Dataset-agnostic, zero-stall, pyarrow-accelerated `/data/train/extra/` curriculum streamer.

Design invariants:
- 100% dataset-agnostic: auto-discovers `<data_dir>/train/extra/*/sessions.jsonl.gz` at runtime and
  scores every subset against `/data/train/sessions.jsonl.gz` using `<think>` rate, system-prompt
  SHA-256 match, and tool-name Jensen-Shannon divergence. Zero hardcoded subset names or prompts.
- Graceful no-op when `extra/` is absent (hidden final eval transfer safe).
- In-process C++ zlib streaming via `pyarrow.input_stream` (~160 MB/s, zero subprocesses, zero
  `fork()`-after-CUDA hazards) with `gzip.open` fallback.
- Per-rank independent streaming (`line_idx % world == rank_offset`): zero cross-rank collectives,
  zero NCCL deadlock risk, zero GPU startup stall (discovery & queue prefill overlap `torch.compile`).
- Leak-free internal holdout exclusion: skips any extra session whose `repo_key` matches `exclude_repos`.
- Bit-exact `CopyTikTok` framing (`BOS + text + EOS`, lossless `system_bodies`) + `ToolArgsTokenTagger`
  + Exact-Partition `T - warm` tiling + `cat==7 -> 9` warmup dampening matching `data_infra.py`.
"""

import gzip
import hashlib
import json
import math
import os
import queue
import re
import threading
import time

import numpy as np

try:
    import pyarrow as _PA
except Exception:
    _PA = None


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SYS_RE = re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>\s*(.*?)<\|eot_id\|>", re.DOTALL)
_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]{1,48})"')


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def parse_resolved(raw_val) -> int:
    if raw_val is None:
        return -1
    if isinstance(raw_val, bool):
        return 1 if raw_val else 0
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def encode_extra_text(text: str, ctok) -> np.ndarray:
    """Bit-exact `CopyTikTok` encoding matching `_fused_worker_pass1`."""
    has_bos = text.startswith(_BOS_STR)
    has_eos = text.endswith(_EOS_STR)
    if hasattr(ctok, "encode_np"):
        ids_body = ctok.encode_np(text)
    else:
        ids_body = np.asarray(ctok.encode(text), dtype=np.uint16)
    n_body = int(len(ids_body))
    hb = 0 if has_bos else 1
    he = 0 if has_eos else 1
    n_tot = n_body + hb + he
    arr = np.empty(n_tot, dtype=np.uint16)
    p = 0
    if hb:
        arr[0] = int(ctok.bos_id)
        p = 1
    if n_body:
        arr[p:p + n_body] = ids_body
        p += n_body
    if he:
        arr[p] = int(ctok.eos_id)
    return arr


class _GzLineReader:
    """Fast in-process gzip line reader (`pyarrow.input_stream` ~160 MB/s with `gzip.open` fallback)."""

    def __init__(self, path: str, chunk_bytes: int = 4 << 20):
        self.path = path
        self.chunk_bytes = int(chunk_bytes)
        self._buf = b""
        self._eof = False
        self._pa_stream = None
        self._gz_fh = None
        if _PA is not None:
            try:
                self._pa_stream = _PA.input_stream(path, compression="gzip", buffer_size=8 << 20)
            except Exception:
                self._pa_stream = None
        if self._pa_stream is None:
            self._gz_fh = gzip.open(path, "rb")

    def readline(self) -> bytes:
        if self._pa_stream is None:
            return self._gz_fh.readline() if self._gz_fh is not None else b""
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = self._buf[:nl + 1]
                self._buf = self._buf[nl + 1:]
                return line
            if self._eof:
                if self._buf:
                    line = self._buf
                    self._buf = b""
                    return line
                return b""
            chunk = self._pa_stream.read(self.chunk_bytes)
            if not chunk:
                self._eof = True
            else:
                self._buf += chunk

    def close(self):
        if self._pa_stream is not None:
            try:
                self._pa_stream.close()
            except Exception:
                pass
            self._pa_stream = None
        if self._gz_fh is not None:
            try:
                self._gz_fh.close()
            except Exception:
                pass
            self._gz_fh = None


def _profile_jsonl_gz(gz_path: str, n_max: int = 48) -> dict:
    rdr = _GzLineReader(gz_path, chunk_bytes=1 << 20)
    n = 0
    n_think = 0
    n_res1 = 0
    sys_hashes = {}
    tool_counts = {}
    try:
        while n < n_max:
            raw = rdr.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text", "")
            if not isinstance(txt, str) or len(txt) < 32:
                continue
            n += 1
            if "<think>" in txt:
                n_think += 1
            if parse_resolved(obj.get("resolved", -1)) == 1:
                n_res1 += 1
            m = _SYS_RE.search(txt[:16384])
            if m:
                sh = hashlib.sha256(m.group(1).strip().encode("utf-8")).hexdigest()[:8]
                sys_hashes[sh] = sys_hashes.get(sh, 0) + 1
            for tn in _TOOL_NAME_RE.findall(txt[:32768]):
                tool_counts[tn] = tool_counts.get(tn, 0) + 1
    finally:
        rdr.close()
    top_sys = max(sys_hashes.items(), key=lambda kv: kv[1])[0] if sys_hashes else ""
    return {
        "n": n,
        "think_rate": n_think / max(1, n),
        "res1_rate": n_res1 / max(1, n),
        "top_sys": top_sys,
        "tools": tool_counts,
    }


def _js_divergence(c1: dict, c2: dict) -> float:
    t1 = sum(c1.values())
    t2 = sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 1.0
    js = 0.0
    for k in set(c1.keys()) | set(c2.keys()):
        p = c1.get(k, 0) / float(t1)
        q = c2.get(k, 0) / float(t2)
        m = 0.5 * (p + q)
        if p > 0.0:
            js += 0.5 * p * math.log(p / m)
        if q > 0.0:
            js += 0.5 * q * math.log(q / m)
    return float(js)


def discover_extra_candidates(split_dir: str) -> list:
    extra_dir = os.path.join(split_dir, "extra")
    if not os.path.isdir(extra_dir):
        return []
    out = []
    for sub in sorted(os.listdir(extra_dir)):
        p = os.path.join(extra_dir, sub, "sessions.jsonl.gz")
        if os.path.isfile(p):
            out.append((sub, p))
    return out


def auto_curate_extra_tiers(split_dir: str, candidates: list):
    """Automatically rank and tier discovered `extra/*` subsets against `<split_dir>/sessions.jsonl.gz`."""
    train_gz = os.path.join(split_dir, "sessions.jsonl.gz")
    if not candidates or not os.path.isfile(train_gz):
        return [], [], {"n_cand": len(candidates), "t0": [], "t1": [], "dropped": len(candidates)}

    tr = _profile_jsonl_gz(train_gz, n_max=64)
    if tr["n"] < 4:
        return [], [], {"n_cand": len(candidates), "t0": [], "t1": [], "dropped": len(candidates)}

    t0_items = []  # (js_t, weight, name, path)
    t1_items = []
    dropped = []
    for sub, p in candidates:
        try:
            pr = _profile_jsonl_gz(p, n_max=48)
        except Exception:
            dropped.append(sub)
            continue
        if pr["n"] < 4:
            dropped.append(sub)
            continue
        think_ok = abs(pr["think_rate"] - tr["think_rate"]) <= 0.30
        if not think_ok:
            dropped.append(sub)
            continue
        js_t = _js_divergence(tr["tools"], pr["tools"])
        sys_m = bool(pr["top_sys"]) and (pr["top_sys"] == tr["top_sys"])
        if sys_m and js_t <= 0.35:
            # Give mirror-twin subsets (very low JS divergence) 2x round-robin priority
            w = 2 if js_t <= 0.12 else 1
            t0_items.append((js_t, w, sub, p))
        elif js_t <= 0.38:
            t1_items.append((js_t, 1, sub, p))
        else:
            dropped.append(sub)

    t0_items.sort(key=lambda x: x[0])
    t1_items.sort(key=lambda x: x[0])
    info = {
        "n_cand": len(candidates),
        "train_think": round(tr["think_rate"], 3),
        "train_sys": tr["top_sys"],
        "t0": [f"{sub}(w={w},js={js:.3f})" for js, w, sub, _ in t0_items],
        "t1": [f"{sub}(w={w},js={js:.3f})" for js, w, sub, _ in t1_items],
        "dropped": len(dropped),
    }
    t0_specs = [(p, w, sub) for _, w, sub, p in t0_items]
    t1_specs = [(p, w, sub) for _, w, sub, p in t1_items]
    return t0_specs, t1_specs, info


class _TierProducer:
    """Background daemon streaming weighted `sessions.jsonl.gz` sources round-robin for one rank."""

    def __init__(
        self,
        name: str,
        specs: list,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        exclude_repos: set,
        train_res1_repos: set = None,
        r2_keep_prob: float = 1.0,
        res0_prob: float = 0.0,
        unk_prob: float = 0.25,
        max_queue: int = 160,
        min_tokens: int = 64,
    ):
        self.name = name
        self.specs = list(specs)  # list of (path, weight, sub_name)
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.exclude_repos = {str(r).strip().lower().replace("/", "_") for r in (exclude_repos or ()) if r}
        self.train_res1_repos = {str(r).strip().lower().replace("/", "_") for r in (train_res1_repos or ()) if r}
        self.r2_keep_prob = float(r2_keep_prob)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.min_tokens = int(min_tokens)
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.r01_produced = 0
        self.r2_produced = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0

    @property
    def active(self) -> bool:
        return len(self.specs) > 0

    def start(self):
        if not self.specs or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra_{self.name}_r{self.rank}", daemon=True)
        self._thr.start()

    def request_stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self.request_stop()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 7717 if self.name == "t0" else 8821))
        n_src = len(self.specs)
        # Weighted round-robin schedule across sources (e.g. [0, 0, 1, 2])
        sched = []
        for idx, (_, w, _) in enumerate(self.specs):
            sched.extend([idx] * max(1, int(w)))
        sched_len = len(sched)

        readers = [None] * n_src
        line_counts = [0] * n_src
        rank_offsets = [(self.rank + i * 3) % self.world for i in range(n_src)]
        skip_res0_fast = (self.res0_prob <= 0.0)
        re_rk_fast = re.compile(rb'"repo_key"\s*:\s*"([^"\\]+)"')
        re_r_fast = re.compile(rb'"repo"\s*:\s*"([^"\\]+)"')

        try:
            for i in range(n_src):
                readers[i] = _GzLineReader(self.specs[i][0])

            sp = self.rank % sched_len
            while not self._stop_evt.is_set():
                src_i = sched[sp]
                sp = (sp + 1) % sched_len
                rdr = readers[src_i]
                raw = rdr.readline() if rdr is not None else b""
                if not raw:
                    if rdr is not None:
                        rdr.close()
                    if self._stop_evt.is_set():
                        break
                    self.loops += 1
                    line_counts[src_i] = 0
                    readers[src_i] = _GzLineReader(self.specs[src_i][0])
                    continue

                lc = line_counts[src_i]
                line_counts[src_i] = lc + 1
                if (lc % self.world) != rank_offsets[src_i]:
                    continue

                # Fast raw-byte pre-filters on header (avoids JSON parse of large `text` for rejected docs)
                head_b = raw[:512]
                if skip_res0_fast and (b'"resolved": 0' in head_b or b'"resolved":0' in head_b):
                    continue
                r2_decided = False
                is_r2 = False
                m_rk = re_rk_fast.search(head_b) or re_r_fast.search(head_b)
                if m_rk is not None:
                    rk_fast = m_rk.group(1).decode("utf-8", errors="ignore").strip().lower().replace("/", "_")
                    if rk_fast and self.exclude_repos and rk_fast in self.exclude_repos:
                        continue
                    if rk_fast and self.train_res1_repos and rk_fast in self.train_res1_repos:
                        is_r2 = True
                        r2_decided = True
                        if self.r2_keep_prob < 1.0:
                            if self.r2_keep_prob <= 0.0 or rng.random() >= self.r2_keep_prob:
                                continue
                    elif rk_fast:
                        r2_decided = True

                try:
                    obj = json.loads(raw)
                except Exception:
                    self.errors += 1
                    continue

                rk_raw = obj.get("repo_key") or obj.get("repo") or ""
                rk = str(rk_raw).strip().lower().replace("/", "_") if rk_raw else ""
                if rk and self.exclude_repos and rk in self.exclude_repos:
                    continue

                if not r2_decided:
                    is_r2 = bool(rk and self.train_res1_repos and rk in self.train_res1_repos)
                    if is_r2 and self.r2_keep_prob < 1.0:
                        if self.r2_keep_prob <= 0.0 or rng.random() >= self.r2_keep_prob:
                            continue

                res_val = parse_resolved(obj.get("resolved", -1))
                if res_val == 0:
                    if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                        continue
                elif res_val < 0:
                    if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                        continue

                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 32:
                    continue

                try:
                    ids_u16 = encode_extra_text(text, self.ctok)
                    n_i = len(ids_u16)
                    if n_i < self.min_tokens:
                        continue
                    he = 1 if int(ids_u16[-1]) == int(self.ctok.eos_id) else 0
                    ids_no_eos = np.asarray(ids_u16[:n_i - he], dtype=np.int64)
                    cats_u8 = self.tagger.tag_session_slice(ids_no_eos, 0, n_i)
                except Exception:
                    self.errors += 1
                    continue

                item = (ids_u16, cats_u8)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        self.docs_produced += 1
                        if is_r2:
                            self.r2_produced += 1
                        else:
                            self.r01_produced += 1
                        self.toks_produced += int(n_i)
                        break
                    except queue.Full:
                        continue
        finally:
            for rdr in readers:
                if rdr is not None:
                    rdr.close()


class _TierPacker:
    """Packs variable-length `(ids_u16, cats_u8)` sessions into exact-partition `T`-token bins."""

    def __init__(self, producer: _TierProducer, seed: int, pool_cap: int = 24):
        self.producer = producer
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self._cur_T = -1
        self._full_segs = []
        self._short_segs = []

    def _reset_for_T(self, T: int):
        if self._cur_T != T:
            self._full_segs.clear()
            self._short_segs.clear()
            self._cur_T = int(T)

    def _enqueue_session(self, ids_u16: np.ndarray, cats_u8: np.ndarray, T: int):
        L = int(len(ids_u16))
        if L <= 1:
            return
        if L <= T:
            if L == T:
                self._full_segs.append((ids_u16, cats_u8, 0, L, 0))
            else:
                self._short_segs.append((ids_u16, cats_u8, 0, L, 0))
            return
        warm = min(4096, T // 8)
        stride = max(1, T - warm)
        pos = 0
        cov_end = 0
        while True:
            end = min(L, pos + T)
            if end == L and end - pos < T:
                pos = max(0, L - T)
                end = L
            sf = max(0, cov_end - pos)
            if end - pos == T:
                self._full_segs.append((ids_u16, cats_u8, pos, end, sf))
            else:
                self._short_segs.append((ids_u16, cats_u8, pos, end, sf))
            cov_end = end
            if end >= L:
                break
            pos += stride

    def _refill(self, T: int):
        self._reset_for_T(T)
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int):
        self._refill(T)
        n_full = len(self._full_segs)
        n_short = len(self._short_segs)
        if n_full == 0 and n_short == 0:
            return None

        segs = []
        if n_full > 0 and (n_short == 0 or self.rng.random() < (n_full / float(n_full + max(1, n_short // 2)))):
            segs.append(self._full_segs.pop(int(self.rng.integers(0, n_full))))
        else:
            rem = T
            while rem > 0 and self._short_segs:
                best_i = -1
                n_s = len(self._short_segs)
                start_i = int(self.rng.integers(0, n_s))
                for k in range(min(n_s, 12)):
                    cand = (start_i + k) % n_s
                    _, _, lo, hi, _ = self._short_segs[cand]
                    if (hi - lo) <= rem:
                        best_i = cand
                        break
                if best_i < 0:
                    break
                seg = self._short_segs.pop(best_i)
                segs.append(seg)
                rem -= (seg[3] - seg[2])
            if not segs:
                if self._full_segs:
                    segs.append(self._full_segs.pop(int(self.rng.integers(0, len(self._full_segs)))))
                else:
                    return None

        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        for doc_ids, doc_cats, lo, hi, sf in segs:
            L = hi - lo
            ids[pos:pos + L] = doc_ids[lo:hi]
            if sf < L:
                elig_tgt[pos + sf:pos + L] = True
                cats[pos + sf:pos + L] = doc_cats[lo + sf:hi]
                if sf > 0:
                    damp_hi = min(L, 8192)
                    if damp_hi > sf:
                        sub = cats[pos + sf:pos + damp_hi]
                        sub[sub == 7] = 9
            pos += L
        _pad_tail_2048(ids, pos, T, eos_id)
        # Shift extra/ token categories 0..9 -> 10..19 for zero-overhead ExtraRoleGate
        cats = np.minimum(cats, np.uint8(9)) + np.uint8(10)
        return ids, cats, elig_tgt


class ExtraCurriculumManager:
    """Auto-curated two-tier `/data/train/extra/` curriculum with pure in-domain WSD cooldown annealing.

    Schedule over clock fraction `frac in [0, 1]`:
    - Plateau `[0.00, mid_start)`: `(p_t0, p_t1)` from Tier-0 (exact-sys mirror twins) & Tier-1 (same-harness)
    - Midtrain `[mid_start, cool_start)`: linear anneal of `(p_t0, p_t1) -> (0.0, 0.0)`
    - Pure In-Domain Cooldown `[cool_start, 1.00]`: `(0.0, 0.0)` -> 100% pure `/data/train` + non-blocking stop
    """

    def __init__(
        self,
        split_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        exclude_repos: set = None,
        train_res1_repos: set = None,
        p_t0_plateau: float = 0.40,
        p_t1_plateau: float = 0.20,
        mid_start: float = 0.68,
        cool_start: float = 0.80,
        t0_r2_keep: float = 0.25,
        t1_r2_keep: float = 0.20,
        t0_res0_prob: float = 0.0,
        t0_unk_prob: float = 0.25,
    ):
        self.split_dir = split_dir
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.exclude_repos = set(exclude_repos or ())
        self.train_res1_repos = set(train_res1_repos or ())
        self.p_t0_plateau = float(p_t0_plateau)
        self.p_t1_plateau = float(p_t1_plateau)
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.t0_r2_keep = float(t0_r2_keep)
        self.t1_r2_keep = float(t1_r2_keep)
        self.t0_res0_prob = float(t0_res0_prob)
        self.t0_unk_prob = float(t0_unk_prob)
        self.t_frac = 0.0

        self._candidates = discover_extra_candidates(split_dir)
        self._discovery_done = threading.Event()
        self._discovery_thr = None
        self._stopped = False
        self.curation_info = {"n_cand": len(self._candidates), "t0": [], "t1": [], "dropped": len(self._candidates)}
        self.prod_t0 = None
        self.prod_t1 = None
        self.pack_t0 = None
        self.pack_t1 = None
        self._mix_rng = np.random.default_rng((self.seed, self.rank, 61613))
        self._producers_stopped = False

        self.bins_train = 0
        self.bins_t0 = 0
        self.bins_t1 = 0

    @property
    def has_candidates(self) -> bool:
        return len(self._candidates) > 0 and (self.p_t0_plateau > 0.0 or self.p_t1_plateau > 0.0)

    @property
    def enabled(self) -> bool:
        return (self.prod_t0 is not None and self.prod_t0.active) or (self.prod_t1 is not None and self.prod_t1.active)

    def start(self):
        if not self.has_candidates or self._discovery_thr is not None:
            self._discovery_done.set()
            return
        self._discovery_thr = threading.Thread(
            target=self._discover_and_start, name=f"extra_disc_r{self.rank}", daemon=True
        )
        self._discovery_thr.start()

    def _discover_and_start(self):
        try:
            t0_specs, t1_specs, info = auto_curate_extra_tiers(self.split_dir, self._candidates)
            self.curation_info = info
            if self._stopped:
                return
            if t0_specs and self.p_t0_plateau > 0.0:
                p0 = _TierProducer(
                    "t0", t0_specs, self.ctok, self.tagger, self.rank, self.world, self.seed + 101,
                    exclude_repos=self.exclude_repos, train_res1_repos=self.train_res1_repos,
                    r2_keep_prob=self.t0_r2_keep,
                    res0_prob=self.t0_res0_prob, unk_prob=self.t0_unk_prob,
                    max_queue=160,
                )
                self.pack_t0 = _TierPacker(p0, seed=self.seed + 303, pool_cap=24)
                self.prod_t0 = p0
                p0.start()
            if t1_specs and self.p_t1_plateau > 0.0:
                p1 = _TierProducer(
                    "t1", t1_specs, self.ctok, self.tagger, self.rank, self.world, self.seed + 202,
                    exclude_repos=self.exclude_repos, train_res1_repos=self.train_res1_repos,
                    r2_keep_prob=self.t1_r2_keep,
                    res0_prob=0.0, unk_prob=0.25,
                    max_queue=128,
                )
                self.pack_t1 = _TierPacker(p1, seed=self.seed + 404, pool_cap=20)
                self.prod_t1 = p1
                p1.start()
        except Exception as exc:
            self.curation_info["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            self._discovery_done.set()

    def wait_discovery(self, timeout: float = 8.0):
        self._discovery_done.wait(timeout=timeout)
        return self.enabled

    def update_repos(self, exclude_repos=None, train_res1_repos=None):
        if exclude_repos is not None:
            ex = set(exclude_repos)
            self.exclude_repos = ex
            if self.prod_t0 is not None:
                self.prod_t0.exclude_repos = ex
            if self.prod_t1 is not None:
                self.prod_t1.exclude_repos = ex
        if train_res1_repos is not None:
            tr = set(train_res1_repos)
            self.train_res1_repos = tr
            if self.prod_t0 is not None:
                self.prod_t0.train_res1_repos = tr
            if self.prod_t1 is not None:
                self.prod_t1.train_res1_repos = tr

    def set_t_frac(self, tf: float):
        self.t_frac = float(tf)
        if (not self._producers_stopped) and self.t_frac >= self.cool_start:
            self._producers_stopped = True
            if self.prod_t0 is not None:
                self.prod_t0.request_stop()
            if self.prod_t1 is not None:
                self.prod_t1.request_stop()

    def mix_probs(self, tf: float = None):
        if self._producers_stopped or not self._discovery_done.is_set():
            return 0.0, 0.0
        t = self.t_frac if tf is None else float(tf)
        if t < self.mid_start:
            p0, p1 = self.p_t0_plateau, self.p_t1_plateau
        elif t < self.cool_start:
            alpha = (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            p0 = self.p_t0_plateau * (1.0 - alpha)
            p1 = self.p_t1_plateau * (1.0 - alpha)
        else:
            p0, p1 = 0.0, 0.0
        has_t0 = self.prod_t0 is not None and self.prod_t0.active
        has_t1 = self.prod_t1 is not None and self.prod_t1.active
        if not has_t0:
            p0 = 0.0
        if not has_t1:
            p1 = 0.0
        return p0, p1

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        """Return `(ids, cats, elig_tgt)` from extra tiers or `None` to draw from `/data/train`."""
        p0, p1 = self.mix_probs()
        if p0 <= 0.0 and p1 <= 0.0:
            self.bins_train += 1
            return None
        u = float(self._mix_rng.random())
        if u < p0 and self.pack_t0 is not None:
            out = self.pack_t0.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_t0 += 1
                return out
        elif u < p0 + p1 and self.pack_t1 is not None:
            out = self.pack_t1.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_t1 += 1
                return out
        self.bins_train += 1
        return None

    def stop(self):
        self._stopped = True
        self._producers_stopped = True
        if self._discovery_thr is not None:
            self._discovery_thr.join(timeout=3.0)
            self._discovery_thr = None
        if self.prod_t0 is not None:
            self.prod_t0.stop()
        if self.prod_t1 is not None:
            self.prod_t1.stop()

    def stats(self) -> dict:
        tot = max(1, self.bins_train + self.bins_t0 + self.bins_t1)
        return {
            "bins_train": int(self.bins_train),
            "bins_t0": int(self.bins_t0),
            "bins_t1": int(self.bins_t1),
            "share_train": round(self.bins_train / float(tot), 4),
            "share_t0": round(self.bins_t0 / float(tot), 4),
            "share_t1": round(self.bins_t1 / float(tot), 4),
            "t0_docs": int(self.prod_t0.docs_produced) if self.prod_t0 is not None else 0,
            "t0_r01": int(self.prod_t0.r01_produced) if self.prod_t0 is not None else 0,
            "t0_r2": int(self.prod_t0.r2_produced) if self.prod_t0 is not None else 0,
            "t1_docs": int(self.prod_t1.docs_produced) if self.prod_t1 is not None else 0,
            "t1_r01": int(self.prod_t1.r01_produced) if self.prod_t1 is not None else 0,
            "t1_r2": int(self.prod_t1.r2_produced) if self.prod_t1 is not None else 0,
            "t0_err": int(self.prod_t0.errors) if self.prod_t0 is not None else 0,
            "t1_err": int(self.prod_t1.errors) if self.prod_t1 is not None else 0,
            "t0_q": int(self.prod_t0.q.qsize()) if self.prod_t0 is not None else 0,
            "t1_q": int(self.prod_t1.q.qsize()) if self.prod_t1 is not None else 0,
        }
