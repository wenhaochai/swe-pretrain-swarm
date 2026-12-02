"""Zero-Overhead Background Streaming Loader for `/data/train/extra/` Tier-1 `<think>` OpenHands subsets.

Architecture:
- Spawns ONE lightweight pure-CPU `multiprocessing` (`spawn` context -> 100% CUDA-safe, zero GIL contention)
  producer process per rank (`world` cores out of 96).
- `0.00 s` added to setup time: GPU starts training immediately on `/data/train` while the spawned
  producer warms up in ~2 s and pushes packed `(ids_u16, cats_u8, elig_u8)` chunks of length `chunk_T`
  (default 32,768) into a bounded queue (`~3 MB` RAM footprint per rank, zero disk/tmpfs).
- Non-blocking `try_pop(T)`: never stalls a GPU or desyncs NCCL; if momentarily empty, caller seamlessly
  falls back to `/data/train`.
- Rank-sharded (`doc_idx % world == rank`) with rank-rotated subset order -> ZERO duplicate docs across GPUs.
- Quality priority: streams `resolved == 1` sessions FIRST across Tier-1 `100% <think>` OpenHands subsets
  (`a`, `b4`, `b1`, `b3` -> 4.66B 100%-resolved + 4.34B remaining = 9.01B Tier-1 same-harness tokens),
  strictly skipping non-thinking (`b2`, `b5`), other-harness (`c1..c12`), and non-SWE (`d1`, `d2`) subsets.
- Exact `[bos] + encode(text) + [eos]` framing + exact `ToolArgsTokenTagger` role categories + 4K warm
  overlap masking (`elig[:warm] = 0`) on `>32K` documents, matching `/data/train` and the 32K judge.
- Deterministic clean teardown: `stop()` sets `stop_event`, drains queue, joins (and terminates if needed)
  so ZERO background processes ever outlive training.
"""
import json
import multiprocessing as mp
import os
import queue as py_queue
import threading
import time
import zlib

import numpy as np


DEFAULT_TIER1_SUBSETS = ("a", "b4", "b1", "b3")


def _iter_jsonl_gz_lines(path: str, stop_evt):
    """Stream raw UTF-8 JSONL lines from a `.jsonl.gz` file at ~40 MB/s per core."""
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip") as s:
            buf = b""
            while not stop_evt.is_set():
                chunk = s.read(1 << 20)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines[-1]
                for ln in lines[:-1]:
                    if ln:
                        yield ln
            if buf and not stop_evt.is_set():
                yield buf
        return
    except Exception:
        pass

    with open(path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = b""
        while not stop_evt.is_set():
            raw = fp.read(1 << 20)
            if not raw:
                tail = dec.flush()
                if tail:
                    buf += tail
                break
            while raw and not stop_evt.is_set():
                out = dec.decompress(raw)
                if out:
                    buf += out
                    lines = buf.split(b"\n")
                    buf = lines[-1]
                    for ln in lines[:-1]:
                        if ln:
                            yield ln
                if dec.eof:
                    raw = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    raw = b""
        if buf and not stop_evt.is_set():
            for ln in buf.split(b"\n"):
                if ln:
                    yield ln


def build_tok_spec(ctok) -> dict:
    """Serialize a `model.CopyTikTok` into a compact pickle-safe dict for spawned CPU workers."""
    return {
        "pat_str": ctok.pat_str,
        "mergeable_ranks": ctok.mergeable_ranks,
        "special_tokens": dict(ctok.special_tokens),
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
    }


def _extra_worker_main(
    tok_spec: dict,
    extra_dir: str,
    subsets: tuple,
    rank: int,
    world: int,
    chunk_T: int,
    resolved_only: bool,
    out_q,
    stop_evt,
):
    """Pure-CPU worker process: streams, tokenizes, role-tags, and packs `chunk_T`-length windows."""
    # Never touch CUDA in this pure-CPU worker
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    try:
        import model as M
        import train as T

        ctok = M.CopyTikTok(
            tok_spec["pat_str"],
            tok_spec["mergeable_ranks"],
            tok_spec["special_tokens"],
            tok_spec["vocab_size"],
            tok_spec["bos_id"],
            tok_spec["eos_id"],
        )
        tagger = T.ToolArgsTokenTagger(ctok)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        chunk_T = int(chunk_T)
        warm = max(256, chunk_T // 8)

        # Rotate subset list by rank so all 8 GPUs sample diverse subsets simultaneously
        n_sub = len(subsets)
        rot = rank % n_sub
        ordered = list(subsets[rot:]) + list(subsets[:rot])
        paths = []
        for name in ordered:
            p = os.path.join(extra_dir, name, "sessions.jsonl.gz")
            if os.path.isfile(p):
                paths.append((name, p))
        if not paths:
            return

        # Packing accumulator for short docs and long-doc tails
        buf_ids = np.empty(chunk_T, dtype=np.uint16)
        buf_cats = np.empty(chunk_T, dtype=np.uint8)
        buf_elig = np.empty(chunk_T, dtype=np.uint8)
        buf_pos = 0

        def _emit(ids_arr: np.ndarray, cats_arr: np.ndarray, elig_arr: np.ndarray) -> bool:
            payload = (ids_arr.tobytes(), cats_arr.tobytes(), elig_arr.tobytes())
            while not stop_evt.is_set():
                try:
                    out_q.put(payload, timeout=0.2)
                    return True
                except py_queue.Full:
                    continue
            return False

        def _append_segment(ids_s: np.ndarray, cats_s: np.ndarray, elig_s: np.ndarray) -> bool:
            nonlocal buf_pos
            L = int(len(ids_s))
            off = 0
            while off < L and not stop_evt.is_set():
                take = min(L - off, chunk_T - buf_pos)
                buf_ids[buf_pos:buf_pos + take] = ids_s[off:off + take]
                buf_cats[buf_pos:buf_pos + take] = cats_s[off:off + take]
                buf_elig[buf_pos:buf_pos + take] = elig_s[off:off + take]
                buf_pos += take
                off += take
                if buf_pos == chunk_T:
                    if not _emit(buf_ids, buf_cats, buf_elig):
                        return False
                    buf_pos = 0
            return not stop_evt.is_set()

        # Pass schedule: Pass 0 = resolved==1 ONLY (highest quality, 4.66B tokens);
        # Pass 1 = non-resolved sessions (if resolved_only is False); then repeat.
        pass_idx = 0
        while not stop_evt.is_set():
            want_resolved_only = True if (resolved_only or (pass_idx % 2 == 0)) else False
            want_non_resolved = (not resolved_only) and (pass_idx % 2 == 1)
            for _name, path in paths:
                if stop_evt.is_set():
                    break
                doc_idx = 0
                for raw_ln in _iter_jsonl_gz_lines(path, stop_evt):
                    if stop_evt.is_set():
                        break
                    cur_idx = doc_idx
                    doc_idx += 1
                    if (cur_idx % world) != rank:
                        continue
                    try:
                        rec = json.loads(raw_ln)
                    except Exception:
                        continue
                    res = rec.get("resolved", -1)
                    is_res = (res == 1 or res is True)
                    if want_resolved_only and not is_res:
                        continue
                    if want_non_resolved and is_res:
                        continue
                    txt = rec.get("text", "")
                    if not txt or len(txt) < 64:
                        continue

                    raw_ids = ctok.encode(txt)
                    if not raw_ids:
                        continue
                    if raw_ids[0] != bos_id:
                        raw_ids = [bos_id] + raw_ids
                    if raw_ids[-1] != eos_id:
                        raw_ids.append(eos_id)

                    ids_np = np.asarray(raw_ids, dtype=np.uint16)
                    L = int(len(ids_np))
                    if L < 16:
                        continue
                    cats_np = tagger.tag_session_slice(ids_np, 0, L)

                    if L <= chunk_T:
                        elig_np = np.ones(L, dtype=np.uint8)
                        if not _append_segment(ids_np, cats_np, elig_np):
                            return
                    else:
                        # Sliding windows of length chunk_T with warm overlap (elig[:sf] = 0), matching main StageLoader
                        lo, prev = 0, 0
                        while lo < L and not stop_evt.is_set():
                            hi = min(L, lo + chunk_T)
                            sf = max(0, prev - lo)
                            seg_len = hi - lo
                            seg_elig = np.ones(seg_len, dtype=np.uint8)
                            if sf > 0:
                                seg_elig[:sf] = 0
                            if seg_len == chunk_T:
                                if not _emit(ids_np[lo:hi], cats_np[lo:hi], seg_elig):
                                    return
                            else:
                                if not _append_segment(ids_np[lo:hi], cats_np[lo:hi], seg_elig):
                                    return
                            if hi >= L:
                                break
                            prev = hi
                            lo = max(lo + 1, prev - warm)
            pass_idx += 1
    except BaseException:
        # Quiet clean exit on stop or unexpected read error; main training loop seamlessly uses /data/train
        return


class ExtraStreamProducer:
    """Per-rank non-blocking streaming consumer for `/data/train/extra/`."""

    def __init__(
        self,
        ctok,
        extra_dir: str = "/data/train/extra",
        subsets: tuple = DEFAULT_TIER1_SUBSETS,
        rank: int = 0,
        world: int = 1,
        chunk_T: int = 32768,
        resolved_only: bool = False,
        queue_depth: int = 24,
    ):
        self.extra_dir = str(extra_dir)
        self.subsets = tuple(s.strip() for s in subsets if s.strip())
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.chunk_T = int(chunk_T)
        self.resolved_only = bool(resolved_only)

        self._ctx = mp.get_context("spawn")
        self._stop_evt = self._ctx.Event()
        self._q = self._ctx.Queue(maxsize=int(queue_depth))
        self._proc = None
        self._lock = threading.Lock()

        # Local slicing buffer for stages with T < chunk_T (e.g. T=8192 or T=16384)
        self._cur_ids = None
        self._cur_cats = None
        self._cur_elig = None
        self._cur_off = 0

        self.popped_seqs = 0
        self.miss_count = 0

        avail = [s for s in self.subsets if os.path.isfile(os.path.join(self.extra_dir, s, "sessions.jsonl.gz"))]
        self.active = len(avail) > 0
        if self.active:
            tok_spec = build_tok_spec(ctok)
            self._proc = self._ctx.Process(
                target=_extra_worker_main,
                args=(
                    tok_spec,
                    self.extra_dir,
                    tuple(avail),
                    self.rank,
                    self.world,
                    self.chunk_T,
                    self.resolved_only,
                    self._q,
                    self._stop_evt,
                ),
                daemon=False,
            )
            self._proc.start()

    def try_pop(self, T: int):
        """Non-blocking, thread-safe pop of `(ids_i64[T], cats_u8[T], elig_bool[T])`, or `None`."""
        with self._lock:
            if not self.active:
                return None
            T = int(T)
            if self._cur_ids is None or (len(self._cur_ids) - self._cur_off) < T:
                try:
                    ids_b, cats_b, elig_b = self._q.get_nowait()
                except (py_queue.Empty, ValueError, OSError):
                    self.miss_count += 1
                    return None
                self._cur_ids = np.frombuffer(ids_b, dtype=np.uint16)
                self._cur_cats = np.frombuffer(cats_b, dtype=np.uint8)
                self._cur_elig = np.frombuffer(elig_b, dtype=np.uint8)
                self._cur_off = 0
                if len(self._cur_ids) < T:
                    self.miss_count += 1
                    return None

            lo = self._cur_off
            hi = lo + T
            self._cur_off = hi
            ids_1d = self._cur_ids[lo:hi].astype(np.int64, copy=True)
            cats_1d = self._cur_cats[lo:hi].copy()
            elig_1d = self._cur_elig[lo:hi].astype(np.bool_, copy=True)
            if self._cur_off >= len(self._cur_ids):
                self._cur_ids = None
                self._cur_cats = None
                self._cur_elig = None
                self._cur_off = 0
            self.popped_seqs += 1
            return ids_1d, cats_1d, elig_1d

    def stop(self):
        with self._lock:
            self.active = False
            self._stop_evt.set()
            proc = self._proc
            self._proc = None
        if proc is not None:
            for _ in range(30):
                while True:
                    try:
                        self._q.get_nowait()
                    except Exception:
                        break
                proc.join(timeout=0.15)
                if not proc.is_alive():
                    break
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        try:
            self._q.close()
            self._q.cancel_join_thread()
        except Exception:
            pass
