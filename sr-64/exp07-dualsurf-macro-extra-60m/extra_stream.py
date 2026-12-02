"""Zero-Idle Per-Rank Tiered-R0/R1 + ExtraRoleGate WSD Streamer (`sr-64/exp06`).

Streams curated OpenHands `<think>` + `resolved==1` trajectories from `/data/train/extra/{b3,a,b4,b1}`
(hard-excluding `b2`/`b5` `0% <think>` tool-call spam) directly inside a lightweight per-rank daemon thread:
  1. Canonicalizes all repo identifiers (`repo`, workspace `org__repo__1.0`, `extra/*` `repo_key`) via
     `canon_repo_key()` so cross-corpus matching is 100% exact (`sr-27` delimiter fix).
  2. Fast 180-byte JSON header filter (~1 us/line, before `json.loads` on full text):
     - Hard-rejects 100% of `hold_repos` (zero unseen-repo SWA/TempCal holdout leakage).
     - Classifies Tier R0 (`NEW_repo`), Tier R1 (`RESCUED_res0`), and Tier R2 (`already_res1`).
     - Skips `Tier R2` in ~1 us whenever `q_r2` is full while `q_r01` wants R0/R1 repos.
     - Strides `Tier R2` Python lines (1/3) on sorted files (`b4`, `b1`) so Go/TS/JS/Rust/Java/PHP enter early.
  3. Shifts `extra/` token categories from `0..9` to `10..19` in the existing `uint8` `cat_tgt` buffer
     (zero extra H2D bytes / zero extra GPU kernels) for `ExtraRoleGate` off-policy role gating (`sr-29`).
  4. Strictly non-blocking `pop_window_nowait(T, ...)`: 0.000s startup stall and 0.000s GPU stall.
"""
import gzip
import json
import os
import queue
import re
import threading
import time

import numpy as np

from bpe_buffer import worker_encoder

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_PY_SORTED_SOURCES = frozenset({"b4", "b1", "c12"})
_EXCLUDED_SOURCES = frozenset({"b2", "b5", "c3", "c9", "c10"})
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"


def _normalize_extra_text(text: str, modal_sys_body: str = "") -> str:
    """Aligns extra/ <system> body to modal macro (1-tok compression) & strips OBSERVATION banners."""
    if modal_sys_body:
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(_SYS_HDR, start):
            sb = start + len(_SYS_HDR)
            end = text.find("<|eot_id|>", sb, sb + 32780)
            if end >= 0 and text[sb:end] != modal_sys_body:
                text = text[:sb] + modal_sys_body + text[end:]
    if "<tool_response>OBSERVATION:\n" in text:
        text = text.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    return text


def canon_repo_key(s: str) -> str:
    """Canonicalizes `/data/train` `repo` (`a/b`), workspace (`a__b__1.0`), and `extra/*` `repo_key` (`a_b`)."""
    if not s:
        return ""
    out = str(s).strip().lower()
    out = _VER_SUFFIX_RE.sub("", out)
    return out.replace("/", "_").replace("__", "_")


def build_repo_tier_sets(active_meta, train_excl_set: set):
    """Builds `(hold_repos, all_repos, res0_only_repos)` strictly from `/data/train` metadata."""
    hold_repos = set()
    all_repos = set()
    res1_repos = set()
    res0_repos = set()
    if active_meta is None:
        return hold_repos, all_repos, set()
    res_arr, repos, _ = active_meta
    n = len(repos)
    excl = train_excl_set or set()
    for i in range(n):
        rk = canon_repo_key(repos[i])
        if not rk:
            continue
        all_repos.add(rk)
        if i in excl:
            hold_repos.add(rk)
            continue
        r = int(res_arr[i]) if i < len(res_arr) else -1
        if r == 1:
            res1_repos.add(rk)
        elif r == 0:
            res0_repos.add(rk)
    res0_only_repos = (res0_repos - res1_repos) - hold_repos
    return hold_repos, all_repos, res0_only_repos


def _parse_extra_header_fast(raw_line: bytes):
    """~1 us JSON header parser reading only the ~100-180 bytes before `"text":`."""
    p_txt = raw_line.find(b'"text":')
    if p_txt <= 0 or p_txt > 1024:
        return None
    hdr_b = raw_line[:p_txt]
    if (
        (b'"resolved": 1' not in hdr_b)
        and (b'"resolved":1' not in hdr_b)
        and (b'"resolved": true' not in hdr_b)
        and (b'"resolved":true' not in hdr_b)
    ):
        return None
    if b"<think>" not in raw_line:
        return None
    trimmed = hdr_b.rstrip(b", \t\r\n")
    try:
        return json.loads(trimmed + b"}")
    except Exception:
        return None


def _pad_tail_2048_extra(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        ids[pos:T] = eos_id


class ExtraRolePool:
    """Per-rank zero-stall daemon pool feeding `Tier R0/R1` + `Tier R2` `ExtraRoleGate` (`cats 10..19`) windows."""

    def __init__(
        self,
        extra_dir: str,
        sources,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        hold_repos: set,
        all_repos: set,
        res0_only_repos: set,
        r01_frac: float = 0.70,
        q_cap: int = 24,
        max_windows_per_sess: int = 2,
    ):
        self.extra_dir = str(extra_dir or "")
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.modal_sys_body = next(iter((getattr(ctok, "system_bodies", None) or {}).keys()), "")
        self.r01_frac = float(min(max(r01_frac, 0.0), 1.0))
        self.max_windows_per_sess = max(1, int(max_windows_per_sess))

        self._tier_lock = threading.Lock()
        self._hold_repos = frozenset(hold_repos or ())
        self._all_repos = frozenset(all_repos or ())
        self._res0_only_repos = frozenset(res0_only_repos or ())

        self.source_paths = []
        if self.extra_dir and os.path.isdir(self.extra_dir):
            for s_name in sources:
                s_clean = str(s_name).strip()
                if (not s_clean) or (s_clean in _EXCLUDED_SOURCES):
                    continue
                p = os.path.join(self.extra_dir, s_clean, "sessions.jsonl.gz")
                if os.path.isfile(p):
                    self.source_paths.append((s_clean, p))
            if not self.source_paths:
                for fn in sorted(os.listdir(self.extra_dir)):
                    if fn in _EXCLUDED_SOURCES:
                        continue
                    p = os.path.join(self.extra_dir, fn, "sessions.jsonl.gz")
                    if os.path.isfile(p):
                        self.source_paths.append((fn, p))

        self.enabled = len(self.source_paths) > 0
        self.q_r01 = queue.Queue(maxsize=max(4, int(q_cap)))
        self.q_r2 = queue.Queue(maxsize=max(4, int(q_cap)))
        self._stop_evt = threading.Event()
        self._thr = None

        # Packer state (accessed ONLY by StageLoader consumer thread -> lock-free!)
        self._rng_pack = np.random.default_rng((self.seed, self.rank, 909091))
        self._pending_slices = []  # list of (ids_u16, cats_u8, sf, orphan_flag)

        self._stats_lock = threading.Lock()
        self._stats = {
            "enabled": self.enabled,
            "sources": [s for s, _ in self.source_paths],
            "lines_scanned": 0,
            "dropped_holdout": 0,
            "r0_sessions": 0,
            "r1_sessions": 0,
            "r2_sessions": 0,
            "r2_skipped_full": 0,
            "r2_py_strided": 0,
            "windows_served": 0,
            "windows_r01": 0,
            "windows_r2": 0,
            "windows_fallback_core": 0,
            "src_sessions": {s: 0 for s, _ in self.source_paths},
            "errors": 0,
        }

    def update_repo_tiers(self, hold_repos: set, all_repos: set, res0_only_repos: set):
        with self._tier_lock:
            self._hold_repos = frozenset(hold_repos or ())
            self._all_repos = frozenset(all_repos or ())
            self._res0_only_repos = frozenset(res0_only_repos or ())

    def start(self):
        if not self.enabled or self._thr is not None:
            return
        self._stop_evt.clear()
        self._thr = threading.Thread(target=self._reader_loop, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop_evt.set()
        for q in (self.q_r01, self.q_r2):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def get_stats(self) -> dict:
        with self._stats_lock:
            d = dict(self._stats)
            d["src_sessions"] = dict(self._stats["src_sessions"])
        d["q_r01_len"] = self.q_r01.qsize()
        d["q_r2_len"] = self.q_r2.qsize()
        return d

    def _encode_and_tag(self, enc, text: str):
        if text:
            text = _normalize_extra_text(text, self.modal_sys_body)
        ids_body = enc(text) if text else None
        if ids_body is None or len(ids_body) == 0:
            return None
        has_bos = (int(ids_body[0]) == self.bos_id)
        has_eos = (int(ids_body[-1]) == self.eos_id)
        n_i = len(ids_body) + int(not has_bos) + int(not has_eos)
        if n_i < 16:
            return None
        arr = np.empty(n_i, dtype=np.uint16)
        p_w = 0
        if not has_bos:
            arr[0] = self.bos_id
            p_w = 1
        arr[p_w:p_w + len(ids_body)] = ids_body
        p_w += len(ids_body)
        if not has_eos:
            arr[p_w] = self.eos_id

        ids_no_eos = np.asarray(arr[:n_i - 1], dtype=np.int64)
        c_arr = self.tagger.tag_session_slice(ids_no_eos, 0, n_i)
        # Shift 0..9 -> 10..19 for zero-overhead ExtraRoleGate!
        c_extra = np.minimum(c_arr.astype(np.uint16) + 10, 19).astype(np.uint8)
        return arr, c_extra

    def _reader_loop(self):
        enc = worker_encoder(self.ctok)
        streams = []
        for s_name, s_path in self.source_paths:
            streams.append({
                "name": s_name,
                "path": s_path,
                "fh": None,
                "line_idx": 0,
                "py_r2_ctr": 0,
            })

        def _open_stream(st):
            if st["fh"] is not None:
                try:
                    st["fh"].close()
                except Exception:
                    pass
            st["fh"] = gzip.open(st["path"], "rb")
            st["line_idx"] = 0

        try:
            for st in streams:
                _open_stream(st)

            s_cursor = self.rank % len(streams)
            while not self._stop_evt.is_set():
                r01_full = self.q_r01.full()
                r2_full = self.q_r2.full()
                if r01_full and r2_full:
                    self._stop_evt.wait(0.025)
                    continue

                with self._tier_lock:
                    hold_repos = self._hold_repos
                    all_repos = self._all_repos
                    res0_only = self._res0_only_repos

                st = streams[s_cursor]
                s_cursor = (s_cursor + 1) % len(streams)
                s_name = st["name"]

                # Scan up to 96 rank-owned lines from this stream before rotating to next source
                accepted_here = False
                for _ in range(96):
                    if self._stop_evt.is_set():
                        break
                    raw_line = st["fh"].readline()
                    if not raw_line:
                        _open_stream(st)
                        raw_line = st["fh"].readline()
                        if not raw_line:
                            break
                    l_idx = st["line_idx"]
                    st["line_idx"] = l_idx + 1
                    if self.world > 1 and (l_idx % self.world) != self.rank:
                        continue

                    with self._stats_lock:
                        self._stats["lines_scanned"] += 1

                    hdr = _parse_extra_header_fast(raw_line)
                    if hdr is None:
                        continue

                    rk = canon_repo_key(hdr.get("repo_key") or hdr.get("repo") or "")
                    if rk and rk in hold_repos:
                        with self._stats_lock:
                            self._stats["dropped_holdout"] += 1
                        continue

                    if rk and rk not in all_repos:
                        tier = 0
                    elif rk and rk in res0_only:
                        tier = 1
                    else:
                        tier = 2

                    if tier in (0, 1):
                        if self.q_r01.full():
                            continue
                    else:
                        if self.q_r2.full():
                            with self._stats_lock:
                                self._stats["r2_skipped_full"] += 1
                            continue
                        lang = str(hdr.get("language") or "").strip().lower()
                        if s_name in _PY_SORTED_SOURCES and lang == "python":
                            st["py_r2_ctr"] += 1
                            if (st["py_r2_ctr"] % 3) != 1:
                                with self._stats_lock:
                                    self._stats["r2_py_strided"] += 1
                                continue

                    try:
                        obj = json.loads(raw_line)
                        text = obj.get("text", "")
                    except Exception:
                        with self._stats_lock:
                            self._stats["errors"] += 1
                        continue
                    if not isinstance(text, str) or len(text) < 64:
                        continue

                    res = self._encode_and_tag(enc, text)
                    if res is None:
                        continue
                    arr_u16, cats_u8 = res
                    target_q = self.q_r01 if tier in (0, 1) else self.q_r2
                    try:
                        target_q.put_nowait((arr_u16, cats_u8, tier))
                        with self._stats_lock:
                            if tier == 0:
                                self._stats["r0_sessions"] += 1
                            elif tier == 1:
                                self._stats["r1_sessions"] += 1
                            else:
                                self._stats["r2_sessions"] += 1
                            self._stats["src_sessions"][s_name] = self._stats["src_sessions"].get(s_name, 0) + 1
                        accepted_here = True
                        break
                    except queue.Full:
                        break
                if not accepted_here:
                    time.sleep(0.001)
        except Exception:
            with self._stats_lock:
                self._stats["errors"] += 1
        finally:
            for st in streams:
                if st["fh"] is not None:
                    try:
                        st["fh"].close()
                    except Exception:
                        pass
                    st["fh"] = None

    def _pull_session_nowait(self):
        prefer_r01 = float(self._rng_pack.random()) < self.r01_frac
        order = (self.q_r01, self.q_r2) if prefer_r01 else (self.q_r2, self.q_r01)
        for q in order:
            try:
                return q.get_nowait()
            except queue.Empty:
                continue
        return None

    def _enqueue_session_slices(self, arr_u16: np.ndarray, cats_u8: np.ndarray, tier: int, T: int):
        n = len(arr_u16)
        if n <= T:
            self._pending_slices.append((arr_u16, cats_u8, 0, tier))
            return
        # Long session (n > T): emit prefix [0:T] + up to (max_windows_per_sess - 1) shifted tail/mid window
        self._pending_slices.append((arr_u16[:T], cats_u8[:T], 0, tier))
        if self.max_windows_per_sess >= 2 and n >= T + 256:
            max_sf = n - T
            if max_sf <= 1:
                sf = 1
            else:
                # 50% tail window (captures final tool_args fix!), 50% random interior window
                if float(self._rng_pack.random()) < 0.5:
                    sf = max_sf
                else:
                    sf = int(self._rng_pack.integers(1, max_sf + 1))
            self._pending_slices.append((arr_u16[sf:sf + T], cats_u8[sf:sf + T], sf, tier))

    def pop_window_nowait(self, T: int, orphan_damp: bool = True, orphan_prefix: int = 4096):
        """Non-blocking pack of one `(ids_1d, cats_1d, elig_1d)` window (`cats` in `10..19`), or `None`."""
        if not self.enabled or self._stop_evt.is_set():
            return None

        ids = np.empty(T, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        has_r01 = False

        while pos < T:
            if not self._pending_slices:
                item = self._pull_session_nowait()
                if item is None:
                    break
                arr_u16, cats_u8, tier = item
                self._enqueue_session_slices(arr_u16, cats_u8, tier, T)
            seg_ids, seg_cats, sf, tier = self._pending_slices.pop(0)
            L = len(seg_ids)
            rem = T - pos
            if L > rem:
                # Take prefix of `rem` tokens; if remainder is large (>= 512), keep it for next window
                take_ids = seg_ids[:rem]
                take_cats = seg_cats[:rem]
                if L - rem >= 512:
                    self._pending_slices.insert(0, (seg_ids[rem:], seg_cats[rem:], sf + rem, tier))
                L = rem
            else:
                take_ids = seg_ids
                take_cats = seg_cats

            ids[pos:pos + L] = take_ids
            if sf > 0 and orphan_damp and orphan_prefix > 0:
                c_copy = take_cats.copy()
                p_end = min(L, int(orphan_prefix))
                # Extra copy_vis is cat 17 (7 + 10) -> orphan is cat 19 (9 + 10)
                c_copy[:p_end] = np.where(c_copy[:p_end] == 17, 19, c_copy[:p_end])
                cats[pos:pos + L] = c_copy
            else:
                cats[pos:pos + L] = take_cats
            elig[pos:pos + L] = True
            if tier in (0, 1):
                has_r01 = True
            pos += L

        if pos < max(64, T // 4):
            if pos > 0:
                self._pending_slices.insert(
                    0,
                    (ids[:pos].astype(np.uint16), cats[:pos].copy(), 0, 0 if has_r01 else 2),
                )
            with self._stats_lock:
                self._stats["windows_fallback_core"] += 1
            return None

        _pad_tail_2048_extra(ids, pos, T, self.eos_id)
        with self._stats_lock:
            self._stats["windows_served"] += 1
            if has_r01:
                self._stats["windows_r01"] += 1
            else:
                self._stats["windows_r2"] += 1
        return ids, cats, elig
