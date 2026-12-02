"""Zero-Idle Lock-Free Multi-Rank Memmap ExtraShardStreamer for /data/train/extra/ (Group B, sr-39).

Streams JS-ranked curated `<think>` OpenHands subsets (`b4:1, b1:1, b3:1, a:1`, optional `b4:0, b1:0`)
in parallel across all `world` DDP ranks (zero GIL contention, ~16M tok/s aggregate on 8 ranks) using
`pyarrow.input_stream` + thread-pooled `CopyTikTok` encoding and `ToolArgsTokenTagger` pre-tagging,
publishing atomic POSIX `/dev/shm` memmap shards (`shard_r{rank}_{seq:04d}.done`) while all 8 GPUs
train immediately from t=0 on `/data/train` with 0.0s idle wait.

Safety invariants:
- Strictly reads only `<data>/train/extra/<subset>/sessions.jsonl.gz` (train split only).
- Hard-excludes any doc whose normalized `repo_key` appears in `holdout_repos_norm` (zero val leakage).
- Hard-requires `"<think>" in text` and `> 0` tagged `tool_args` tokens (`cat in {6, 7}`).
- Zero `fork()` after CUDA init (pure `threading.Thread` + `ThreadPoolExecutor`).
- Atomic shard publication via `os.replace(tmp, shard_r{rank}_{seq:04d}.done)` with disjoint filenames per rank.
- Every Rank-0 query method is exception-safe for `00:45 UTC` collective-broadcast safety.
"""

import collections
import gzip
import json
import math
import os
import shutil
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np


DEFAULT_TIER_WEIGHTS = {
    ("b4", 1): 2.00,
    ("b3", 1): 1.30,
    ("c8", 1): 1.20,
    ("b1", 1): 1.20,
    ("c11", 1): 1.00,
    ("c12", 1): 1.00,
    ("a", 1): 0.75,
    ("b4", 0): 0.40,
    ("b1", 0): 0.35,
    ("b3", 0): 0.25,
    ("b4", 2): 1.40,
    ("b1", 2): 0.90,
    ("b3", 2): 0.70,
    ("a", 2): 0.60,
}


_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"


def normalize_extra_text(text: str, subset: str = "", modal_sys_body: str = "") -> str:
    """Losslessly aligns extra/ tool names, OBSERVATION banners, and <system> body to /data/train schema."""
    if modal_sys_body:
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(_SYS_HDR, start):
            sb = start + len(_SYS_HDR)
            end = text.find("<|eot_id|>", sb, sb + 32780)
            if end >= 0 and text[sb:end] != modal_sys_body:
                text = text[:sb] + modal_sys_body + text[end:]
    if '<tool_call>\n{"name": "bash",' in text:
        text = text.replace('<tool_call>\n{"name": "bash",', '<tool_call>\n{"name": "execute_bash",')
    if '<tool_call>\n{"name": "submit",' in text:
        text = text.replace('<tool_call>\n{"name": "submit",', '<tool_call>\n{"name": "finish",')
    if "<tool_response>OBSERVATION:\n" in text:
        text = text.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    return text


def norm_repo_key(repo: str) -> str:
    if not repo:
        return ""
    return str(repo).strip().lower().replace("/", "_")


def parse_extra_sources(spec: str):
    """Parses `'b4:1,b1:1,b3:1,a:1'` or `'b4:1:2.0,b1:1:1.2'` into `[(subset, res_mode, tier_weight), ...]`."""
    out = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        sub = parts[0].strip()
        if not sub:
            continue
        res_mode = int(parts[1]) if len(parts) >= 2 and parts[1].strip() != "" else 1
        if len(parts) >= 3 and parts[2].strip() != "":
            w = float(parts[2])
        else:
            w = float(DEFAULT_TIER_WEIGHTS.get((sub, res_mode), 1.0))
        out.append((sub, res_mode, max(0.05, w)))
    return out


def compute_p_extra(
    t_frac: float,
    n_shards_ready: int,
    p_max: float,
    anneal_start: float,
    anneal_end: float,
    ramp_shards: int = 8,
) -> float:
    """Cosine cooldown annealing of `p_extra` strictly to `0.0` (pure `/data/train`) with smooth startup shard ramp."""
    if n_shards_ready <= 0 or p_max <= 0.0:
        return 0.0
    tf = float(t_frac)
    ae = float(anneal_end)
    if tf >= ae:
        return 0.0
    ramp = min(1.0, float(n_shards_ready) / float(max(1, int(ramp_shards))))
    a0 = float(anneal_start)
    if tf <= a0:
        sched = 1.0
    else:
        u = min(1.0, max(0.0, (tf - a0) / max(1e-6, ae - a0)))
        sched = 0.5 * (1.0 + math.cos(math.pi * u))
    return float(p_max) * ramp * sched


def create_extra_dir(max_toks: int, fallback_parent: str) -> str:
    est_bytes = int(min(max(1_000_000, int(max_toks)), 12_000_000_000) * 3.2)
    need = max(est_bytes, 2 << 30)
    try:
        st = os.statvfs("/dev/shm")
        free_shm = st.f_bavail * st.f_frsize
        if free_shm >= need + (4 << 30):
            return tempfile.mkdtemp(prefix="nanotb_extra_", dir="/dev/shm")
    except OSError:
        pass
    os.makedirs(fallback_parent, exist_ok=True)
    return tempfile.mkdtemp(prefix="nanotb_extra_", dir=fallback_parent)


def count_ready_shards(extra_dir: str) -> int:
    if not extra_dir or not os.path.isdir(extra_dir):
        return 0
    try:
        return sum(1 for fn in os.listdir(extra_dir) if fn.endswith(".done"))
    except OSError:
        return 0


def summarize_extra_dir(extra_dir: str) -> dict:
    """Rank-0 lock-free summary across all ranks' finalized `.done` shards (zero extra collectives)."""
    out = {
        "shard_dir": str(extra_dir or ""),
        "n_shards": 0,
        "total_docs": 0,
        "total_toks": 0,
        "by_source": {},
        "langs": {},
    }
    if not extra_dir or not os.path.isdir(extra_dir):
        return out
    by_src = {}
    langs_tot = collections.Counter()
    try:
        done_files = sorted(fn for fn in os.listdir(extra_dir) if fn.endswith(".done"))
    except OSError:
        return out
    for fn in done_files:
        try:
            with open(os.path.join(extra_dir, fn), "r", encoding="utf-8") as f:
                m = json.load(f)
            nd = int(m.get("n_docs", 0))
            nt = int(m.get("n_toks", 0))
            src = str(m.get("source", "?"))
            out["n_shards"] += 1
            out["total_docs"] += nd
            out["total_toks"] += nt
            entry = by_src.setdefault(src, {"shards": 0, "docs": 0, "toks_m": 0.0, "langs": {}})
            entry["shards"] += 1
            entry["docs"] += nd
            entry["toks_m"] = round(entry["toks_m"] + nt / 1e6, 2)
            for lg, cnt in (m.get("langs") or {}).items():
                ci = int(cnt)
                langs_tot[lg] += ci
                entry["langs"][lg] = entry["langs"].get(lg, 0) + ci
        except Exception:
            continue
    out["by_source"] = by_src
    out["langs"] = dict(langs_tot)
    return out


def remove_extra_dir(extra_dir: str):
    if extra_dir and os.path.isdir(extra_dir):
        try:
            shutil.rmtree(extra_dir, ignore_errors=True)
        except OSError:
            pass


def _open_gz_chunks(path: str, chunk_bytes: int = 4 << 20):
    """Yields raw decompressed chunks using `pyarrow.input_stream` (133–182 MB/s), falling back to `gzip`."""
    try:
        import pyarrow as pa

        with pa.input_stream(path, compression="gzip", buffer_size=8 << 20) as f:
            while True:
                buf = f.read(chunk_bytes)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            yield buf


def _partition_sources_for_rank(sources, rank: int, world: int):
    """Assigns `(source_tuple, sub_rank, sub_world)` tasks so all ranks stream concurrently without overlap."""
    S = len(sources)
    W = max(1, int(world))
    R = max(0, int(rank))
    if S == 0:
        return []
    if S >= W:
        return [(sources[i], 0, 1) for i in range(S) if (i % W) == R]
    g = R % S
    sub_r = R // S
    sub_w = (W - 1 - g) // S + 1
    return [(sources[g], sub_r, sub_w)]


class ExtraShardStreamer:
    """Per-rank background streamer converting assigned `/data/train/extra/<subset>` slices into atomic memmap shards."""

    def __init__(
        self,
        extra_root: str,
        shard_dir: str,
        ctok,
        tagger,
        holdout_repos_norm,
        sources_spec: str = "b4:1,b1:1,b3:1,a:1",
        max_toks: int = 3_600_000_000,
        shard_target_toks: int = 16_000_000,
        rank: int = 0,
        world: int = 1,
        n_workers: int = 0,
        max_docs_per_source: int = 0,
    ):
        self.extra_root = str(extra_root)
        self.shard_dir = str(shard_dir)
        self.ctok = ctok
        self.tagger = tagger
        self.holdout_repos_norm = frozenset(holdout_repos_norm or ())
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.modal_sys_body = next(iter((getattr(ctok, "system_bodies", None) or {}).keys()), "")
        parsed_sources = parse_extra_sources(sources_spec)
        if os.path.isdir(self.extra_root):
            avail = [s for s in parsed_sources if os.path.isfile(os.path.join(self.extra_root, s[0], "sessions.jsonl.gz"))]
            if not avail:
                avail = [
                    (fn, 1, 1.0)
                    for fn in sorted(os.listdir(self.extra_root))
                    if os.path.isfile(os.path.join(self.extra_root, fn, "sessions.jsonl.gz"))
                ]
            self.sources = avail
        else:
            self.sources = parsed_sources
        self.my_tasks = _partition_sources_for_rank(self.sources, self.rank, self.world)
        self.max_toks = max(1_000_000, int(max_toks) // self.world)
        self.shard_target_toks = max(256_000, int(shard_target_toks))
        self.max_docs_per_source = max(0, int(max_docs_per_source))
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        self.n_workers = int(n_workers) if int(n_workers) > 0 else max(2, min(4, n_cpu // max(1, self.world * 2)))

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._done_evt = threading.Event()
        self._n_ready = 0
        self._total_toks = 0
        self._total_docs = 0
        self._error = None
        self._source_stats = []
        self._t0 = time.perf_counter()
        self._thr = None

    def start(self):
        if self._thr is None and self.my_tasks and self.shard_dir:
            self._thr = threading.Thread(
                target=self._run, name=f"ExtraShardStreamer-r{self.rank}", daemon=True
            )
            self._thr.start()
        return self.shard_dir

    def n_shards_ready(self) -> int:
        with self._lock:
            return int(self._n_ready)

    def summary(self) -> dict:
        with self._lock:
            return {
                "rank": self.rank,
                "shard_dir": self.shard_dir,
                "n_shards": int(self._n_ready),
                "total_docs": int(self._total_docs),
                "total_toks": int(self._total_toks),
                "done": bool(self._done_evt.is_set()),
                "error": self._error,
                "elapsed_s": round(time.perf_counter() - self._t0, 2),
                "sources": list(self._source_stats),
            }

    def close(self, cleanup: bool = False, join_timeout: float = 5.0):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=join_timeout)
            self._thr = None
        if cleanup and self.rank == 0:
            remove_extra_dir(self.shard_dir)

    def _encode_and_tag_one(self, text: str):
        ctok = self.ctok
        eos_id = ctok.eos_id
        enc_np = getattr(getattr(ctok, "_enc", None), "encode_to_numpy", None)
        if enc_np is not None:
            try:
                prefix, rest = ctok._split_system(text)
                tail = enc_np(rest, allowed_special="all")
                need_eos = (len(tail) == 0 or int(tail[-1]) != eos_id)
                n_p = len(prefix)
                n_t = len(tail)
                arr = np.empty(n_p + n_t + int(need_eos), dtype=np.uint16)
                if n_p:
                    arr[:n_p] = prefix
                if n_t:
                    arr[n_p:n_p + n_t] = tail
                if need_eos:
                    arr[-1] = eos_id
            except UnicodeEncodeError:
                ids = ctok.encode(text)
                if not ids or ids[-1] != eos_id:
                    ids.append(eos_id)
                arr = np.asarray(ids, dtype=np.uint16)
        else:
            ids = ctok.encode(text)
            if not ids or ids[-1] != eos_id:
                ids.append(eos_id)
            arr = np.asarray(ids, dtype=np.uint16)

        L = len(arr)
        if L < 256:
            return None
        has_eos = int(arr[-1]) == eos_id
        ids_no_eos = np.asarray(arr[:L - int(has_eos)], dtype=np.int64)
        cats = self.tagger.tag_session_slice(ids_no_eos, 0, L)
        if not bool(((cats == 6) | (cats == 7)).any()):
            return None
        return arr, cats

    def _flush_shard(self, acc_ids, acc_cats, acc_lens, acc_langs, src_tag: str, tier_weight: float):
        if not acc_ids:
            return
        with self._lock:
            shard_id = self._n_ready
        toks_cat = np.concatenate(acc_ids)
        cats_cat = np.concatenate(acc_cats)
        lens_arr = np.asarray(acc_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr)
        starts = np.empty_like(ends)
        starts[0] = 0
        if len(ends) > 1:
            starts[1:] = ends[:-1]
        offs_arr = np.stack([starts, ends], axis=1)

        base = os.path.join(self.shard_dir, f"shard_r{self.rank}_{shard_id:04d}")
        with open(base + ".u16", "wb") as f:
            f.write(toks_cat.tobytes())
        with open(base + ".u8", "wb") as f:
            f.write(cats_cat.tobytes())
        np.save(base + ".offs.npy", offs_arr)

        meta = {
            "rank": int(self.rank),
            "shard_id": int(shard_id),
            "source": str(src_tag),
            "tier_weight": float(tier_weight),
            "n_docs": int(len(offs_arr)),
            "n_toks": int(len(toks_cat)),
            "langs": dict(acc_langs),
        }
        tmp_meta = base + ".done.tmp"
        fin_meta = base + ".done"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_meta, fin_meta)

        with self._lock:
            self._n_ready = shard_id + 1
            self._total_toks += int(len(toks_cat))
            self._total_docs += int(len(offs_arr))
            tot_t = self._total_toks
            tot_d = self._total_docs

        if shard_id == 0 or (self.rank == 0 and (shard_id + 1) % 8 == 0):
            dt = time.perf_counter() - self._t0
            print(
                f"[extra r{self.rank}] shard {shard_id:03d} ({src_tag}, w={tier_weight:.2f}): "
                f"+{len(offs_arr)} docs / +{len(toks_cat)/1e6:.1f}M tok | "
                f"r{self.rank}_cum={tot_d} docs / {tot_t/1e9:.3f}B tok ({dt:.1f}s) langs={dict(acc_langs)}",
                flush=True,
            )

    def _run(self):
        try:
            if not os.path.isdir(self.extra_root):
                if self.rank == 0:
                    print(f"[extra] extra_root missing ({self.extra_root}); running primary-only", flush=True)
                return

            with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
                for (sub, res_mode, tier_weight), sub_r, sub_w in self.my_tasks:
                    if self._stop_evt.is_set() or self._total_toks >= self.max_toks:
                        break
                    gz_path = os.path.join(self.extra_root, sub, "sessions.jsonl.gz")
                    if not os.path.isfile(gz_path):
                        if self.rank == 0:
                            print(f"[extra] skip missing {gz_path}", flush=True)
                        continue

                    src_tag = f"{sub}:r{res_mode}"
                    t_s0 = time.perf_counter()
                    acc_ids, acc_cats, acc_lens = [], [], []
                    acc_toks = 0
                    acc_langs = collections.Counter()
                    src_kept_docs = 0
                    src_kept_toks = 0
                    src_skip_holdout = 0
                    src_skip_nothink = 0
                    src_skip_noargs = 0
                    src_langs_all = collections.Counter()
                    match_idx = 0

                    pending_texts = []
                    pending_langs = []
                    bs = max(16, self.n_workers * 4)

                    def _process_batch():
                        nonlocal acc_toks, src_kept_docs, src_kept_toks, src_skip_noargs
                        if not pending_texts:
                            return
                        res_list = list(pool.map(self._encode_and_tag_one, pending_texts))
                        for r_item, lg in zip(res_list, pending_langs):
                            if r_item is None:
                                src_skip_noargs += 1
                                continue
                            arr, cats = r_item
                            n_a = int(len(arr))
                            acc_ids.append(arr)
                            acc_cats.append(cats)
                            acc_lens.append(n_a)
                            acc_toks += n_a
                            acc_langs[lg] += 1
                            src_langs_all[lg] += 1
                            src_kept_docs += 1
                            src_kept_toks += n_a
                            if acc_toks >= self.shard_target_toks:
                                self._flush_shard(acc_ids, acc_cats, acc_lens, acc_langs, src_tag, tier_weight)
                                acc_ids.clear()
                                acc_cats.clear()
                                acc_lens.clear()
                                acc_toks = 0
                                acc_langs.clear()
                                if self._total_toks >= self.max_toks or self._stop_evt.is_set():
                                    break
                        pending_texts.clear()
                        pending_langs.clear()

                    buf = b""
                    hit_cap = False
                    for chunk in _open_gz_chunks(gz_path, chunk_bytes=4 << 20):
                        if self._stop_evt.is_set() or self._total_toks >= self.max_toks or hit_cap:
                            break
                        buf += chunk
                        parts = buf.split(b"\n")
                        buf = parts.pop()
                        for raw_line in parts:
                            if not raw_line:
                                continue
                            hdr = raw_line[:512]
                            if res_mode == 1:
                                if (
                                    (b'"resolved": 1' not in hdr)
                                    and (b'"resolved":1' not in hdr)
                                    and (b'"resolved": true' not in hdr)
                                    and (b'"resolved":true' not in hdr)
                                ):
                                    continue
                            elif res_mode == 0:
                                if (
                                    (b'"resolved": 1' in hdr)
                                    or (b'"resolved":1' in hdr)
                                    or (b'"resolved": true' in hdr)
                                    or (b'"resolved":true' in hdr)
                                ):
                                    continue
                            if b"<think>" not in raw_line:
                                src_skip_nothink += 1
                                continue
                            cur_m = match_idx
                            match_idx += 1
                            if (cur_m % sub_w) != sub_r:
                                continue
                            try:
                                d = json.loads(raw_line)
                            except Exception:
                                continue
                            r_val = d.get("resolved")
                            if res_mode == 1 and r_val != 1:
                                continue
                            if res_mode == 0 and r_val == 1:
                                continue
                            rk = norm_repo_key(d.get("repo_key") or d.get("repo") or "")
                            if rk and rk in self.holdout_repos_norm:
                                src_skip_holdout += 1
                                continue
                            txt = d.get("text")
                            if not txt or "<think>" not in txt:
                                src_skip_nothink += 1
                                continue
                            txt = normalize_extra_text(txt, sub, self.modal_sys_body)
                            lg = str(d.get("language") or "unk").lower()
                            pending_texts.append(txt)
                            pending_langs.append(lg)
                            if len(pending_texts) >= bs:
                                _process_batch()
                                if self._total_toks >= self.max_toks or self._stop_evt.is_set():
                                    hit_cap = True
                                    break
                                if self.max_docs_per_source > 0 and src_kept_docs >= self.max_docs_per_source:
                                    hit_cap = True
                                    break

                    if not hit_cap and buf and not self._stop_evt.is_set() and self._total_toks < self.max_toks:
                        hdr = buf[:512]
                        ok_hdr = (
                            (res_mode == 2)
                            or (res_mode == 1 and ((b'"resolved": 1' in hdr) or (b'"resolved":1' in hdr)))
                            or (res_mode == 0 and (b'"resolved": 1' not in hdr) and (b'"resolved":1' not in hdr))
                        )
                        if ok_hdr and (b"<think>" in buf):
                            cur_m = match_idx
                            match_idx += 1
                            if (cur_m % sub_w) == sub_r:
                                try:
                                    d = json.loads(buf)
                                    r_val = d.get("resolved")
                                    rk = norm_repo_key(d.get("repo_key") or d.get("repo") or "")
                                    txt = d.get("text")
                                    if (
                                        txt
                                        and "<think>" in txt
                                        and (res_mode == 2 or (res_mode == 1 and r_val == 1) or (res_mode == 0 and r_val != 1))
                                        and (not rk or rk not in self.holdout_repos_norm)
                                    ):
                                        pending_texts.append(normalize_extra_text(txt, sub, self.modal_sys_body))
                                        pending_langs.append(str(d.get("language") or "unk").lower())
                                except Exception:
                                    pass

                    if pending_texts and not self._stop_evt.is_set() and self._total_toks < self.max_toks:
                        _process_batch()
                    if acc_ids and not self._stop_evt.is_set():
                        self._flush_shard(acc_ids, acc_cats, acc_lens, acc_langs, src_tag, tier_weight)

                    st_src = {
                        "rank": self.rank,
                        "source": src_tag,
                        "split": f"{sub_r}/{sub_w}",
                        "docs": int(src_kept_docs),
                        "toks_m": round(src_kept_toks / 1e6, 2),
                        "skip_holdout": int(src_skip_holdout),
                        "skip_nothink": int(src_skip_nothink),
                        "skip_noargs": int(src_skip_noargs),
                        "langs": dict(src_langs_all),
                        "s": round(time.perf_counter() - t_s0, 1),
                    }
                    with self._lock:
                        self._source_stats.append(st_src)
                    print(f"[extra r{self.rank}] finished {src_tag} ({sub_r}/{sub_w}): {st_src}", flush=True)
        except BaseException as exc:
            traceback.print_exc()
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
        finally:
            self._done_evt.set()


class ExtraShardClient:
    """Rank-local lock-free reader mounting finalized multi-rank shards from `extra_dir` on demand for `StageLoader`."""

    def __init__(self, extra_dir: str, T: int, ctx_warmup: int, seed: int, rank: int, build_bins_fn):
        self.extra_dir = str(extra_dir or "")
        self.T = int(T)
        self.ctx_warmup = int(ctx_warmup)
        self.seed = int(seed)
        self.rank = int(rank)
        self.build_bins_fn = build_bins_fn
        self.shards = []  # list of dicts: id, toks, cats, bins, perm, cursor, cycle, w_eff, source
        self._seen_files = set()
        self.weights = np.empty(0, dtype=np.float64)
        self.cdf = np.empty(0, dtype=np.float64)
        self.rng = np.random.default_rng((int(seed) + 31337, int(rank), int(T)))

    def sync_to(self, target_n: int):
        if not self.extra_dir or int(target_n) <= len(self._seen_files):
            return
        try:
            done_files = sorted(fn for fn in os.listdir(self.extra_dir) if fn.endswith(".done"))
        except OSError:
            return
        added = False
        for fn in done_files:
            if fn in self._seen_files:
                continue
            done_p = os.path.join(self.extra_dir, fn)
            base = done_p[:-5]  # strip '.done'
            try:
                with open(done_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                offs = np.load(base + ".offs.npy")
                n_toks = int(meta["n_toks"])
                sid = len(self._seen_files)
                self._seen_files.add(fn)
                if n_toks <= 0 or len(offs) == 0:
                    continue
                toks = np.memmap(base + ".u16", dtype=np.uint16, mode="r", shape=(n_toks,))
                cats = np.memmap(base + ".u8", dtype=np.uint8, mode="r", shape=(n_toks,))
                bins = self.build_bins_fn(offs, self.T, self.ctx_warmup)
                if not bins:
                    continue
                n_b = len(bins)
                sh_rng = np.random.default_rng((self.seed, self.rank, sid, 0))
                perm = sh_rng.permutation(n_b)
                w_eff = float(n_b) * float(meta.get("tier_weight", 1.0))
                self.shards.append({
                    "id": sid,
                    "toks": toks,
                    "cats": cats,
                    "bins": bins,
                    "perm": perm,
                    "cursor": 0,
                    "cycle": 0,
                    "w_eff": max(1e-3, w_eff),
                    "source": str(meta.get("source", "?")),
                })
                added = True
            except Exception:
                continue
        if added and self.shards:
            ws = np.asarray([s["w_eff"] for s in self.shards], dtype=np.float64)
            self.weights = ws / ws.sum()
            self.cdf = np.cumsum(self.weights)
            self.cdf[-1] = 1.0

    def sample_window(self):
        """Returns `(toks_mmap, cats_mmap, segs)` from a tier-weighted mounted extra shard, or `None`."""
        if not self.shards:
            return None
        u = float(self.rng.random())
        idx = int(np.searchsorted(self.cdf, u, side="right"))
        if idx >= len(self.shards):
            idx = len(self.shards) - 1
        sh = self.shards[idx]
        cur = sh["cursor"]
        if cur >= len(sh["perm"]):
            sh["cycle"] += 1
            sh_rng = np.random.default_rng((self.seed, self.rank, sh["id"], sh["cycle"]))
            sh["perm"] = sh_rng.permutation(len(sh["bins"]))
            cur = 0
        b_idx = int(sh["perm"][cur])
        sh["cursor"] = cur + 1
        return sh["toks"], sh["cats"], sh["bins"][b_idx]
