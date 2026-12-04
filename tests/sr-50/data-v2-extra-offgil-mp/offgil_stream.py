"""Drop-in OffGILExtraWindowStream moving ExtraWindowStream workers to torch-free child processes."""
from collections import deque
import mmap
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import tempfile
import threading

import numpy as np

WORKER_ENTRY = Path(__file__).resolve().with_name("worker_entry.py")
HDR_BYTES = 64


def _pack_tg(T: int, gen: int) -> int:
    return (int(gen) << 32) | (int(T) & 0xFFFFFFFF)


class OffGILExtraWindowStream:
    """Same public API as extra_stream.ExtraWindowStream, zero Python producer threads in parent."""

    def __init__(
        self,
        es_mod,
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
        max_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        slots_override: int = None,
        recycle_slots: bool = True,
    ):
        self._es_mod = es_mod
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
            info = discovered_info if discovered_info is not None else es_mod.auto_discover_subsets(train_dir)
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
            info = discovered_info if discovered_info is not None else es_mod.auto_discover_subsets(train_dir)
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
        self._max_T = max(int(max_T), self._target_T)
        self._max_queue = max(12, int(max_queue))
        self._slots_override = slots_override
        self._recycle_slots = bool(recycle_slots)
        self._gen = 0
        self._lock = threading.Lock()
        self._win_q = deque()
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self._final_read = 0
        self._final_kept = 0
        self._final_prod = 0
        self._final_hygiene = []
        self.wins_popped = 0
        self.wins_missed = 0

        self._procs = []
        self._mms = []
        self._hdrs = []
        self._ctrl_ws = []
        self._ready_r = None
        self._ready_buf = bytearray()

    @property
    def docs_read(self) -> int:
        return self._final_read + sum(int(h[3]) for h in self._hdrs)

    @property
    def docs_kept(self) -> int:
        return self._final_kept + sum(int(h[4]) for h in self._hdrs)

    @property
    def wins_produced(self) -> int:
        return self._final_prod + sum(int(h[5]) for h in self._hdrs)

    def worker_hygiene_flags(self) -> list:
        if self._hdrs:
            return [int(h[6]) for h in self._hdrs]
        return list(self._final_hygiene)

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

    def _serialize_tok_and_tagger(self) -> tuple:
        tok_st = {
            "pat_str": self.ctok.pat_str,
            "mergeable_ranks": self.ctok.mergeable_ranks,
            "system_bodies": self.ctok.system_bodies,
            "special_tokens": self.ctok.special_tokens,
            "bos_id": int(self.ctok.bos_id),
            "eos_id": int(self.ctok.eos_id),
            "vocab_size": int(self.ctok.vocab_size),
        }
        tag_st = {
            "pb": self.tagger.pb,
            "pb_lens": self.tagger.pb_lens,
            "sh_id": self.tagger.sh_id,
            "eh_id": self.tagger.eh_id,
            "eot_id": self.tagger.eot_id,
            "asst_ids": self.tagger.asst_ids,
            "user_ids": self.tagger.user_ids,
            "sys_ids": self.tagger.sys_ids,
            "canon_lut": self.tagger.canon_lut,
            "enabled": bool(self.tagger.enabled),
        }
        return tok_st, tag_st

    def start(self) -> bool:
        if not self.enabled or self._procs:
            return self.enabled
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        active_buckets = [(wid, sched) for wid, sched in enumerate(buckets) if sched]
        if not active_buckets:
            return False

        # Native ExtraWindowStream pauses producers at len(_win_q) >= (maxlen - 4)
        # (36 total windows at max_queue=40; 18 per worker for n_workers=2).
        slots_per_worker = (
            int(self._slots_override)
            if self._slots_override is not None
            else max(6, (self._max_queue - 4) // len(active_buckets))
        )
        slot_bytes = 10 * self._max_T
        shm_size = HDR_BYTES + slots_per_worker * slot_bytes
        tok_st, tag_st = self._serialize_tok_and_tagger()
        es_dir = str(Path(self._es_mod.__file__).resolve().parent)

        ready_r, ready_w = os.pipe()
        os.set_blocking(ready_r, False)
        self._ready_r = ready_r
        ppid = os.getpid()
        child_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")

        try:
            for wid, sched in active_buckets:
                ctrl_r, ctrl_w = os.pipe()
                mm = None
                hdr = None
                proc = None
                try:
                    with tempfile.TemporaryFile(dir="/tmp") as tf:
                        os.ftruncate(tf.fileno(), shm_size)
                        mm = mmap.mmap(tf.fileno(), shm_size)
                        hdr = np.ndarray((8,), dtype=np.int64, buffer=mm, offset=0)
                        hdr[:] = 0
                        hdr[0] = _pack_tg(self._target_T, self._gen)
                        hdr[1] = self._gen
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-IB",
                                str(WORKER_ENTRY),
                                str(tf.fileno()),
                                str(ctrl_r),
                                str(ready_w),
                                str(shm_size),
                                str(ppid),
                            ],
                            cwd="/tmp",
                            env=child_env,
                            pass_fds=(tf.fileno(), ctrl_r, ready_w),
                            stdin=subprocess.DEVNULL,
                        )
                except BaseException:
                    for fd in (ctrl_r, ctrl_w):
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    if hdr is not None:
                        del hdr
                    if mm is not None:
                        try:
                            mm.close()
                        except Exception:
                            pass
                    raise
                try:
                    os.close(ctrl_r)
                except OSError:
                    pass
                # Register immediately so any later serialization/pipe error reclaims everything via stop().
                self._procs.append(proc)
                self._mms.append(mm)
                self._hdrs.append(hdr)
                self._ctrl_ws.append(ctrl_w)

                cfg_blob = pickle.dumps(
                    {
                        "es_dir": es_dir,
                        "tok": tok_st,
                        "tagger": tag_st,
                        "wid": wid,
                        "sched": sched,
                        "rank": self.rank,
                        "world": self.world,
                        "max_T": self._max_T,
                        "subset_paths": self._subset_paths,
                        "lang_sorted_subs": self._lang_sorted_subs,
                        "strip_stub_subs": self._strip_stub_subs,
                        "lang_sorted_stride": self.lang_sorted_stride,
                        "require_res1": self.require_res1,
                        "require_think": self.require_think,
                        "require_tool_call": self.require_tool_call,
                        "exclude_repos": self.exclude_repos,
                    },
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                init_credits = b"".join(struct.pack("<i", s) for s in range(slots_per_worker))
                payload = struct.pack("<Q", len(cfg_blob)) + cfg_blob + init_credits
                mv = memoryview(payload)
                off = 0
                while off < len(mv):
                    off += os.write(ctrl_w, mv[off:])
        except BaseException:
            try:
                os.close(ready_w)
            except OSError:
                pass
            ready_w = -1
            self.stop()
            raise
        finally:
            if ready_w >= 0:
                try:
                    os.close(ready_w)
                except OSError:
                    pass
        return True

    def _return_slot(self, wid: int, slot_idx: int) -> None:
        if not self._recycle_slots:
            return
        if 0 <= wid < len(self._ctrl_ws):
            fd = self._ctrl_ws[wid]
            if fd >= 0:
                try:
                    os.write(fd, struct.pack("<i", slot_idx))
                except OSError:
                    pass

    def _drain_ready_locked(self) -> None:
        if self._ready_r is None:
            return
        while True:
            try:
                chunk = os.read(self._ready_r, 4096)
            except BlockingIOError:
                break
            except OSError:
                break
            if not chunk:
                break
            self._ready_buf.extend(chunk)
        n_frames = len(self._ready_buf) // 16
        if n_frames == 0:
            return
        for i in range(n_frames):
            wid, slot_idx, w_T, w_gen = struct.unpack_from("<iiii", self._ready_buf, i * 16)
            if w_gen != self._gen:
                self._return_slot(wid, slot_idx)
                continue
            if len(self._win_q) >= self._max_queue:
                owid, oslot, _, _ = self._win_q.popleft()
                self._return_slot(owid, oslot)
            self._win_q.append((wid, slot_idx, w_T, w_gen))
        del self._ready_buf[: n_frames * 16]

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T > self._max_T:
            raise ValueError(f"T={T} exceeds max_T={self._max_T}")
        with self._lock:
            if T != self._target_T:
                self._target_T = T
                self._gen += 1
                packed = _pack_tg(T, self._gen)
                for h in self._hdrs:
                    h[0] = packed
                    h[1] = self._gen
                self._drain_ready_locked()
                while self._win_q:
                    wid, slot_idx, _, _ = self._win_q.popleft()
                    self._return_slot(wid, slot_idx)

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        slot_bytes = 10 * self._max_T
        with self._lock:
            self._drain_ready_locked()
            while self._win_q:
                wid, slot_idx, w_T, w_gen = self._win_q.popleft()
                if w_gen != self._gen or w_T != T:
                    self._return_slot(wid, slot_idx)
                    continue
                mm = self._mms[wid]
                base = HDR_BYTES + slot_idx * slot_bytes
                ids = np.ndarray((T,), dtype=np.int64, buffer=mm, offset=base).copy()
                cats = np.ndarray((T,), dtype=np.uint8, buffer=mm, offset=base + 8 * self._max_T).copy()
                elig = np.ndarray((T,), dtype=np.uint8, buffer=mm, offset=base + 9 * self._max_T).view(np.bool_).copy()
                self._return_slot(wid, slot_idx)
                self.wins_popped += 1
                return (ids, cats, elig)
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        with self._lock:
            for h in self._hdrs:
                h[2] = 1
            for i, fd in enumerate(self._ctrl_ws):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    self._ctrl_ws[i] = -1
        for p in self._procs:
            try:
                p.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        with self._lock:
            self._final_read += sum(int(h[3]) for h in self._hdrs)
            self._final_kept += sum(int(h[4]) for h in self._hdrs)
            self._final_prod += sum(int(h[5]) for h in self._hdrs)
            if self._hdrs:
                self._final_hygiene = [int(h[6]) for h in self._hdrs]
            self._win_q.clear()
            self._hdrs.clear()
            for mm in self._mms:
                try:
                    mm.close()
                except Exception:
                    pass
            self._mms.clear()
            if self._ready_r is not None:
                try:
                    os.close(self._ready_r)
                except OSError:
                    pass
                self._ready_r = None
            self._procs.clear()

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )
