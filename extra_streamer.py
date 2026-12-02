"""Zero-idle-GPU async streaming tokenizer + pre-tagger for `/data/train/extra/{a,b1..b5}`.

Spawns lightweight per-rank background subprocesses (no GIL contention, no `/tmp` disk bloat,
automatic pipe backpressure) that decompress, `val_holdout_repos`-filter, `CopyTikTok`-encode,
and `ToolArgsTokenTagger`-tag sessions into exact `(ids_u16, cats_u8)` frames bit-identical to
`/data/train` preprocessing.
"""
import collections
import json
import os
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np


_WORKER_CODE = r"""
import gzip
import json
import os
import random
import struct
import subprocess
import sys

import numpy as np

here = sys.argv[1]
tok_path = sys.argv[2]
cfg_path = sys.argv[3]
if here not in sys.path:
    sys.path.insert(0, here)

import atomic_tagger as AT
import model as M
import train as TR

with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

files = list(cfg["files"])
rank = int(cfg["rank"])
world = max(1, int(cfg["world"]))
seed = int(cfg["seed"])
only_resolved = bool(cfg.get("only_resolved", False))
res0_prob = float(cfg.get("res0_prob", 0.0))
use_atomic = bool(cfg.get("use_atomic_tagger", True))
excluded_repos = set(cfg.get("excluded_repos", []))
max_sessions = int(cfg.get("max_sessions", 0))

ctok = M.CopyTikTok.load(tok_path)
tagger = TR.FastToolArgsTokenTagger(ctok) if use_atomic else TR.ToolArgsTokenTagger(ctok)
bos_id = int(ctok.bos_id)
eos_id = int(ctok.eos_id)
out_fp = sys.stdout.buffer

def iter_raw_lines(gz_path):
    try:
        proc = subprocess.Popen(
            ["gzip", "-dc", gz_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        try:
            for line in proc.stdout:
                yield line
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.kill()
        return
    except Exception:
        pass
    with gzip.open(gz_path, "rb") as fp:
        for line in fp:
            yield line

rng = random.Random(seed + 10007 * rank)
emitted = 0
epoch = 0
try:
    while True:
        order = list(files)
        if len(order) > 1:
            rot = (rank + epoch) % len(order)
            order = order[rot:] + order[:rot]
        for gz_path in order:
            if not os.path.exists(gz_path):
                continue
            for line_idx, raw_line in enumerate(iter_raw_lines(gz_path)):
                if (line_idx % world) != rank:
                    continue
                if only_resolved and res0_prob <= 0.0:
                    if b'"resolved": 0' in raw_line[:512] or b'"resolved": false' in raw_line[:512] or b'"resolved": null' in raw_line[:512]:
                        continue
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                rk = obj.get("repo_key") or obj.get("repo") or ""
                if rk and rk in excluded_repos:
                    continue
                res = obj.get("resolved")
                is_res = (res is True) or (res == 1)
                if only_resolved and not is_res:
                    if res0_prob <= 0.0 or rng.random() >= res0_prob:
                        continue
                text = obj.get("text")
                if not text:
                    continue
                if text.startswith("<|begin_of_text|>"):
                    text = text[17:]
                if text.endswith("<|end_of_text|>"):
                    text = text[:-15]
                ids_body = ctok.encode(text)
                if not ids_body:
                    continue
                n = len(ids_body) + 2
                arr = np.empty(n, dtype=np.uint16)
                arr[0] = bos_id
                arr[1:-1] = ids_body
                arr[-1] = eos_id
                ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
                cats = tagger.tag_session_slice(ids_no_eos, 0, n)
                if cats.dtype != np.uint8:
                    cats = cats.astype(np.uint8, copy=False)
                out_fp.write(struct.pack("<I", n))
                out_fp.write(arr.tobytes())
                out_fp.write(cats.tobytes())
                out_fp.flush()
                emitted += 1
                if max_sessions > 0 and emitted >= max_sessions:
                    sys.exit(0)
        epoch += 1
        if epoch >= 1 and only_resolved and res0_prob <= 0.0:
            # Allow modest unresolved diversity only if we ever wrap >1 full resolved pass
            res0_prob = 0.20
except (BrokenPipeError, KeyboardInterrupt, SystemExit):
    pass
"""


def _read_exact(fp, n: int):
    buf = bytearray()
    while len(buf) < n:
        chunk = fp.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


class _SingleExtraStream:
    """Single bounded async session stream backed by 1 subprocess + 1 tiny reader thread."""

    def __init__(
        self,
        name: str,
        here: str,
        tok_path: str,
        files: list,
        rank: int,
        world: int,
        seed: int,
        excluded_repos: set,
        only_resolved: bool = False,
        res0_prob: float = 0.0,
        use_atomic_tagger: bool = True,
        queue_size: int = 24,
        max_sessions: int = 0,
    ):
        self.name = str(name)
        self.files = [f for f in files if os.path.exists(f)]
        self.enabled = len(self.files) > 0
        self._stop_evt = threading.Event()
        self._q = queue.Queue(maxsize=max(4, int(queue_size)))
        self._pending = collections.deque()  # (ids_u16, cats_u8, lo, hi, sf)
        self._proc = None
        self._thr = None
        self._cfg_path = None
        self.sessions_read = 0
        self.bins_served = 0
        self.fallbacks = 0

        if not self.enabled:
            return

        fd, cfg_path = tempfile.mkstemp(prefix=f"nanotb_extra_{name}_r{rank}_", suffix=".json", dir="/tmp")
        self._cfg_path = cfg_path
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "files": self.files,
                    "rank": int(rank),
                    "world": int(world),
                    "seed": int(seed),
                    "only_resolved": bool(only_resolved),
                    "res0_prob": float(res0_prob),
                    "use_atomic_tagger": bool(use_atomic_tagger),
                    "excluded_repos": sorted(str(r) for r in excluded_repos if r),
                    "max_sessions": int(max_sessions),
                },
                f,
            )

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER_CODE, here, tok_path, cfg_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 18,
            env=env,
        )
        self._thr = threading.Thread(target=self._reader, daemon=True)
        self._thr.start()

    def _reader(self):
        fp = self._proc.stdout
        try:
            while not self._stop_evt.is_set():
                hdr = _read_exact(fp, 4)
                if hdr is None:
                    break
                n = struct.unpack("<I", hdr)[0]
                if n <= 0 or n > 4_000_000:
                    break
                raw_ids = _read_exact(fp, n * 2)
                if raw_ids is None:
                    break
                raw_cats = _read_exact(fp, n)
                if raw_cats is None:
                    break
                arr_ids = np.frombuffer(raw_ids, dtype=np.uint16).copy()
                arr_cats = np.frombuffer(raw_cats, dtype=np.uint8).copy()
                self.sessions_read += 1
                while not self._stop_evt.is_set():
                    try:
                        self._q.put((arr_ids, arr_cats), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception:
            pass

    def _enqueue_session_as_segments(self, arr_ids: np.ndarray, arr_cats: np.ndarray, T: int):
        n = int(len(arr_ids))
        if n <= 0:
            return
        if n <= T:
            self._pending.append((arr_ids, arr_cats, 0, n, 0))
            return
        S = max(1, T // 2)
        lo, prev = 0, 0
        while True:
            hi = min(n, lo + T)
            sf = prev - lo
            self._pending.append((arr_ids, arr_cats, lo, hi, sf))
            if hi >= n:
                break
            prev = hi
            lo += S

    def _refill_pending(self, T: int, max_pull: int = 4) -> bool:
        pulled = False
        for _ in range(max_pull):
            try:
                arr_ids, arr_cats = self._q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session_as_segments(arr_ids, arr_cats, T)
            pulled = True
            if len(self._pending) >= 4:
                break
        return pulled

    def try_pop_bin(self, T: int, bos_id: int, eos_id: int):
        """Non-blocking `T`-token First-Fit bin assembly (`0.000 ms` stall if worker is still warming up)."""
        if not self.enabled:
            self.fallbacks += 1
            return None

        if len(self._pending) < 6:
            self._refill_pending(T, max_pull=6)
        if not self._pending:
            self.fallbacks += 1
            return None

        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0

        while pos < T:
            if not self._pending:
                if not self._refill_pending(T, max_pull=6):
                    break
            rem = T - pos
            # First-Fit search across pending segments (keeps bin utilization >90%)
            pick_idx = -1
            reslice_idx = -1
            for k, (_, _, lo_k, hi_k, _) in enumerate(self._pending):
                sl_k = hi_k - lo_k
                if sl_k > T:
                    reslice_idx = k
                    break
                if sl_k <= rem:
                    pick_idx = k
                    break
            if reslice_idx >= 0:
                arr_ids, arr_cats, lo, hi, _ = self._pending[reslice_idx]
                del self._pending[reslice_idx]
                self._enqueue_session_as_segments(arr_ids[lo:hi], arr_cats[lo:hi], T)
                continue
            if pick_idx < 0:
                # Try pulling a few more queued sessions before closing the bin
                if len(self._pending) < 16 and self._refill_pending(T, max_pull=4):
                    continue
                break

            arr_ids, arr_cats, lo, hi, sf = self._pending[pick_idx]
            del self._pending[pick_idx]
            seg_len = hi - lo
            ids[pos:pos + seg_len] = arr_ids[lo:hi]
            if sf < seg_len:
                elig[pos + sf:pos + seg_len] = True
                cats[pos + sf:pos + seg_len] = arr_cats[lo + sf:hi]
            pos += seg_len

        if pos == 0:
            self.fallbacks += 1
            return None

        _pad_tail_2048(ids, pos, T, eos_id)
        self.bins_served += 1
        return ids, cats, elig

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except Exception:
                pass
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except Exception:
                    self._proc.kill()
                    try:
                        self._proc.wait(timeout=1.0)
                    except Exception:
                        pass
            self._proc = None
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None
        if self._cfg_path and os.path.exists(self._cfg_path):
            try:
                os.unlink(self._cfg_path)
            except OSError:
                pass
            self._cfg_path = None


class ExtraCorpusStreamer:
    """Two-Phase WSD In-Distribution Cooldown async streamer for `/data/train/extra/{a,b1..b5}`."""

    def __init__(
        self,
        data_dir: str,
        here: str,
        tok_path: str,
        rank: int,
        world: int,
        seed: int,
        excluded_repos: set,
        use_atomic_tagger: bool = True,
        b_subsets: tuple = ("b1", "b4", "b5", "b2", "b3"),
        b_only_resolved: bool = True,
        p1_b: float = 0.50,
        p1_a: float = 0.25,
        p2_b: float = 0.00,
        p2_a: float = 0.25,
        cooldown_start: float = 0.68,
        queue_size: int = 24,
        max_sessions: int = 0,
    ):
        self.extra_root = os.path.join(data_dir, "extra")
        self.p1_b = float(p1_b)
        self.p1_a = float(p1_a)
        self.p2_b = float(p2_b)
        self.p2_a = float(p2_a)
        self.cooldown_start = float(cooldown_start)
        self._tok_path = tok_path

        a_files = [os.path.join(self.extra_root, "a", "sessions.jsonl.gz")]
        b_files = [os.path.join(self.extra_root, sub, "sessions.jsonl.gz") for sub in b_subsets]

        self.stream_a = _SingleExtraStream(
            name="a",
            here=here,
            tok_path=tok_path,
            files=a_files,
            rank=rank,
            world=world,
            seed=seed + 131,
            excluded_repos=excluded_repos,
            only_resolved=False,  # extra/a is already 100% resolved
            res0_prob=0.0,
            use_atomic_tagger=use_atomic_tagger,
            queue_size=queue_size,
            max_sessions=max_sessions,
        )
        self.stream_b = _SingleExtraStream(
            name="b",
            here=here,
            tok_path=tok_path,
            files=b_files,
            rank=rank,
            world=world,
            seed=seed + 277,
            excluded_repos=excluded_repos,
            only_resolved=b_only_resolved,
            res0_prob=0.0,
            use_atomic_tagger=use_atomic_tagger,
            queue_size=queue_size,
            max_sessions=max_sessions,
        )
        self.enabled = self.stream_a.enabled or self.stream_b.enabled
        self.train_bins_served = 0

    def probs_at(self, t_frac: float):
        if float(t_frac) < self.cooldown_start:
            pb = self.p1_b if self.stream_b.enabled else 0.0
            pa = self.p1_a if self.stream_a.enabled else 0.0
        else:
            pb = self.p2_b if self.stream_b.enabled else 0.0
            pa = self.p2_a if self.stream_a.enabled else 0.0
        return pb, pa

    def try_pop_bin(self, source: str, T: int, bos_id: int, eos_id: int):
        if source == "b":
            return self.stream_b.try_pop_bin(T, bos_id, eos_id)
        if source == "a":
            return self.stream_a.try_pop_bin(T, bos_id, eos_id)
        return None

    def stats(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "a_enabled": bool(self.stream_a.enabled),
            "b_enabled": bool(self.stream_b.enabled),
            "a_sessions_read": int(self.stream_a.sessions_read),
            "b_sessions_read": int(self.stream_b.sessions_read),
            "a_bins_served": int(self.stream_a.bins_served),
            "b_bins_served": int(self.stream_b.bins_served),
            "train_bins_served": int(self.train_bins_served),
            "a_fallbacks": int(self.stream_a.fallbacks),
            "b_fallbacks": int(self.stream_b.fallbacks),
            "p1": [self.p1_b, self.p1_a, round(1.0 - self.p1_b - self.p1_a, 4)],
            "p2": [self.p2_b, self.p2_a, round(1.0 - self.p2_b - self.p2_a, 4)],
            "cooldown_start": self.cooldown_start,
        }

    def stop(self):
        self.stream_a.stop()
        self.stream_b.stop()
        if self._tok_path and os.path.exists(self._tok_path) and self._tok_path.startswith("/tmp/nanotb_extra_tok_"):
            try:
                os.unlink(self._tok_path)
            except OSError:
                pass
