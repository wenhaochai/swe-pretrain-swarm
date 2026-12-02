"""Zero-idle parallel multi-rank streaming & curriculum mixing for `/data/train/extra/`."""

import hashlib
import json
import os
import re
import threading
import time
import traceback

import numpy as np
import pyarrow as pa
import torch
import torch.distributed as dist

_WS_REPO_RE = re.compile(r"/workspace/([A-Za-z0-9_.\-]+)")


def extract_repo_key_from_text(txt: str) -> str:
    m = _WS_REPO_RE.search(txt)
    if not m:
        return ""
    slug = m.group(1).strip().rstrip("/\"'`,;:)]}")
    parts = slug.split("__")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}".lower()
    return slug.lower()


def extract_repo_keys_parallel(src_toks, src_offs, src_dec, rank: int, world: int, use_ddp: bool, max_head_toks: int = 3500):
    """Extracts lowercase `repo_key` for every doc in `src_offs` in parallel across ranks (`~1-2s` on 8 ranks)."""
    n = len(src_offs)
    local_pairs = []
    for i in range(rank, n, world):
        lo = int(src_offs[i, 0])
        hi = min(int(src_offs[i, 1]), lo + max_head_toks)
        txt, _, _ = src_dec.decode_body(src_toks, lo, hi)
        local_pairs.append((i, extract_repo_key_from_text(txt)))
    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_pairs)
        repos = [""] * n
        for part in gathered:
            if part:
                for idx, rk in part:
                    repos[idx] = rk
        return repos
    repos = [""] * n
    for idx, rk in local_pairs:
        repos[idx] = rk
    return repos


class AsyncExtraCorpusBuilder:
    """Streams, filters (`resolved==1`, `<think>` for `b*`), tokenizes, and pre-tags one `/data/train/extra/<sub>` per rank."""

    def __init__(
        self,
        extra_dir: str,
        subsets: list,
        ctok,
        tagger_cls,
        tmp_dir: str,
        rank: int,
        world: int,
        max_toks_per_sub: int = 0,
        flush_every_toks: int = 120_000_000,
        encode_threads: int = 4,
        batch_docs: int = 32,
        smoke_mode: bool = False,
    ):
        self.extra_dir = extra_dir
        self.subsets = [s.strip() for s in subsets if s and s.strip()]
        self.ctok = ctok
        self.tagger_cls = tagger_cls
        self.tmp_dir = tmp_dir
        self.rank = int(rank)
        self.world = int(world)
        self.max_toks_per_sub = int(max_toks_per_sub)
        self.flush_every_toks = int(max(1_000_000, flush_every_toks))
        self.encode_threads = int(max(1, encode_threads))
        self.batch_docs = int(max(4, batch_docs))
        self.smoke_mode = bool(smoke_mode)

        self.sub = self.subsets[self.rank] if self.rank < len(self.subsets) else None
        self.gz_path = os.path.join(self.extra_dir, self.sub, "sessions.jsonl.gz") if self.sub else None
        if self.gz_path and not os.path.isfile(self.gz_path):
            self.sub = None
            self.gz_path = None

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._snapshot = None
        self._err = None
        self._thr = None
        if self.sub is not None:
            self._thr = threading.Thread(target=self._run, daemon=True, name=f"extra_{self.sub}_r{self.rank}")
            self._thr.start()

    def get_snapshot(self):
        with self._lock:
            return self._snapshot

    def stop(self):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=2.0)

    def _run(self):
        t0 = time.perf_counter()
        sub = self.sub
        prefix = os.path.join(self.tmp_dir, f"extra_{sub}_r{self.rank}")
        toks_path = f"{prefix}.toks.bin"
        cats_path = f"{prefix}.cats.bin"
        ver = 0
        offs_list = []
        cur_off = 0
        next_flush = 200_000 if self.smoke_mode else self.flush_every_toks
        max_toks = 400_000 if self.smoke_mode else self.max_toks_per_sub
        n_seen = 0
        n_kept = 0
        bos_id = int(self.ctok.bos_id)
        eos_id = int(self.ctok.eos_id)
        require_res1 = (sub != "a")
        require_think = sub.startswith("b")

        def _publish(f_tok, f_cat, done: bool):
            nonlocal ver
            if cur_off <= 0 or not offs_list:
                return
            f_tok.flush()
            f_cat.flush()
            ver += 1
            offs_path = f"{prefix}.offs.v{ver}.npy"
            offs_arr = np.asarray(offs_list, dtype=np.int64)
            np.save(offs_path, offs_arr)
            snap = {
                "sub": sub,
                "rank": self.rank,
                "toks_path": toks_path,
                "cats_path": cats_path,
                "offs_path": offs_path,
                "n_docs": int(len(offs_list)),
                "n_toks": int(cur_off),
                "done": bool(done),
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            with self._lock:
                self._snapshot = snap

        try:
            tagger = self.tagger_cls(self.ctok)
            batch_texts = []

            def _flush_batch(f_tok, f_cat):
                nonlocal cur_off, n_kept, next_flush
                if not batch_texts:
                    return
                enc_list = self.ctok.encode_batch(batch_texts, num_threads=self.encode_threads)
                batch_texts.clear()
                for ids_body in enc_list:
                    if not ids_body:
                        continue
                    L = len(ids_body) + 2
                    arr = np.empty(L, dtype=np.int32)
                    arr[0] = bos_id
                    arr[1:-1] = ids_body
                    arr[-1] = eos_id
                    cats = tagger.tag_session_slice(arr, 0, L)
                    f_tok.write(arr.tobytes())
                    f_cat.write(cats.tobytes())
                    offs_list.append((cur_off, cur_off + L))
                    cur_off += L
                    n_kept += 1
                if cur_off >= next_flush:
                    _publish(f_tok, f_cat, done=False)
                    next_flush = cur_off + self.flush_every_toks

            with open(toks_path, "wb") as f_tok, open(cats_path, "wb") as f_cat:
                with pa.input_stream(self.gz_path, compression="gzip") as f_in:
                    buf = b""
                    while not self._stop_evt.is_set():
                        if max_toks > 0 and cur_off >= max_toks:
                            break
                        chunk = f_in.read(1 << 20)
                        if not chunk:
                            break
                        buf += chunk
                        lines = buf.split(b"\n")
                        buf = lines.pop()
                        for ln in lines:
                            if not ln:
                                continue
                            n_seen += 1
                            try:
                                obj = json.loads(ln)
                            except Exception:
                                continue
                            if require_res1 and int(obj.get("resolved", 0) or 0) != 1:
                                continue
                            txt = obj.get("text", "")
                            if not txt or len(txt) < 256:
                                continue
                            if require_think and "<think>" not in txt:
                                continue
                            if txt.startswith("<|begin_of_text|>"):
                                txt = txt[len("<|begin_of_text|>"):]
                            if txt.endswith("<|end_of_text|>"):
                                txt = txt[:-len("<|end_of_text|>")]
                            batch_texts.append(txt)
                            if len(batch_texts) >= self.batch_docs:
                                _flush_batch(f_tok, f_cat)
                                if self._stop_evt.is_set() or (max_toks > 0 and cur_off >= max_toks):
                                    break
                    if batch_texts and not self._stop_evt.is_set():
                        _flush_batch(f_tok, f_cat)
                _publish(f_tok, f_cat, done=True)
        except Exception as e:
            self._err = f"{type(e).__name__}: {e}"
            traceback.print_exc()


def poll_extra_sources(extra_builder, core_toks, core_cats, use_ddp: bool, world: int, rank: int):
    """Deadlock-free DDP sync (`00:45 UTC` rule): gathers ready extra snapshots across all ranks and returns `(toks_sources, cats_sources, extra_entries)`."""
    try:
        local_snap = extra_builder.get_snapshot() if extra_builder is not None else None
    except Exception:
        traceback.print_exc()
        local_snap = None

    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_snap)
    else:
        gathered = [local_snap]

    valid_snaps = []
    for s in gathered:
        if isinstance(s, dict) and s.get("n_docs", 0) > 0 and s.get("n_toks", 0) > 0:
            if (
                os.path.isfile(s["toks_path"])
                and os.path.isfile(s["cats_path"])
                and os.path.isfile(s["offs_path"])
            ):
                valid_snaps.append(s)
    valid_snaps.sort(key=lambda d: (str(d["sub"]), int(d["rank"])))

    toks_sources = [core_toks]
    cats_sources = [core_cats]
    extra_entries = []
    for s in valid_snaps:
        try:
            n_toks = int(s["n_toks"])
            n_docs = int(s["n_docs"])
            t_mm = np.memmap(s["toks_path"], dtype=np.int32, mode="r", shape=(n_toks,))
            c_mm = np.memmap(s["cats_path"], dtype=np.uint8, mode="r", shape=(n_toks,))
            offs_arr = np.load(s["offs_path"])[:n_docs]
            src_id = len(toks_sources)
            toks_sources.append(t_mm)
            cats_sources.append(c_mm)
            extra_entries.append({
                "src_id": src_id,
                "sub": str(s["sub"]),
                "offs": offs_arr,
                "n_docs": int(len(offs_arr)),
                "n_toks": n_toks,
                "done": bool(s.get("done", False)),
                "wall_s": s.get("wall_s", 0.0),
            })
        except Exception:
            traceback.print_exc()
    return toks_sources, cats_sources, extra_entries


def _doc_segments_extra(s_idx: int, lo: int, hi: int, src_id: int, T: int, ctx_warmup: int, win_mode: str, one_win_per_sess: bool, rng):
    """Generates length-`<=T` 5-tuple segments `(s_idx, a_lo, a_hi, sf, src_id)` for one extra document."""
    n = hi - lo
    if n <= 1:
        return []
    if n <= T:
        return [(s_idx, lo, hi, 0, src_id)]
    if win_mode == "adaptive_jitter":
        warm_eff = min(max(0, int(ctx_warmup)), max(1, T // 8))
        stride_eff = max(1, T - warm_eff)
        max_start = n - T
        if max_start <= 0:
            return [(s_idx, lo, lo + T, 0, src_id)]
        k_win = 1 + max(0, (n - T + stride_eff // 2) // stride_eff)
        # Pick 1 jittered window per visit when one_win_per_sess, or tile evenly across the doc
        if one_win_per_sess:
            pos = int(rng.integers(0, max_start + 1))
            sf = 0 if pos == 0 else min(warm_eff, T // 4)
            return [(s_idx, lo + pos, lo + pos + T, sf, src_id)]
        out = []
        jitter = int(rng.integers(0, max(1, stride_eff)))
        starts = [0]
        cur = stride_eff + (jitter // 2)
        while cur < max_start and len(starts) < k_win:
            starts.append(cur)
            cur += stride_eff
        if starts[-1] < max_start:
            starts.append(max_start)
        for p_i, pos in enumerate(starts):
            sf = 0 if p_i == 0 else min(warm_eff, T // 4)
            out.append((s_idx, lo + pos, lo + pos + T, sf, src_id))
        return out
    # sr37-style single rotated window
    max_start = n - T
    pos = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    sf = 0 if pos == 0 else min(max(0, int(ctx_warmup)), T // 4)
    return [(s_idx, lo + pos, lo + pos + T, sf, src_id)]


def pack_extra_bins_for_phase(
    extra_entries: list,
    allowed_subs,
    T: int,
    ep: int,
    target_bins: int,
    seed: int,
    layer_windows,
    win_mode: str,
    ctx_warmup: int,
    one_win_per_sess: bool,
    cost_fn,
):
    """Packs `target_bins` fresh bins from ready `extra_entries` matching `allowed_subs` (falling back to all if empty)."""
    if not extra_entries or target_bins <= 0:
        return [], np.zeros(0, dtype=np.float32)

    if allowed_subs:
        allow_set = set(allowed_subs)
        chosen = [e for e in extra_entries if e["sub"] in allow_set]
        if not chosen:
            chosen = list(extra_entries)
    else:
        chosen = list(extra_entries)

    # Flatten `(entry_idx, doc_idx)` pool and pick a deterministic epoch slice so docs rotate without short-doc over-repetition
    rng = np.random.default_rng((int(seed), int(ep), 618033))
    pool = []
    for e_i, ent in enumerate(chosen):
        nd = ent["n_docs"]
        if nd <= 0:
            continue
        perm = rng.permutation(nd)
        # Golden-ratio offset across epochs so sequential epochs hit fresh disjoint slices first
        shift = int((ep * max(1, int(nd * 0.381966011))) % nd)
        if shift:
            perm = np.roll(perm, -shift)
        for d_idx in perm:
            pool.append((e_i, int(d_idx)))
    if not pool:
        return [], np.zeros(0, dtype=np.float32)
    rng.shuffle(pool)

    bins = []
    cur_bin = []
    cur_len = 0
    cursor = 0
    n_pool = len(pool)
    # Cap loop iterations safely even on tiny smoke pools
    max_visits = max(n_pool * 2, target_bins * 8)
    visits = 0
    while len(bins) < target_bins and visits < max_visits:
        e_i, d_idx = pool[cursor % n_pool]
        cursor += 1
        visits += 1
        ent = chosen[e_i]
        lo = int(ent["offs"][d_idx, 0])
        hi = int(ent["offs"][d_idx, 1])
        segs = _doc_segments_extra(
            d_idx, lo, hi, ent["src_id"], T, ctx_warmup, win_mode, one_win_per_sess, rng
        )
        for seg in segs:
            L = seg[2] - seg[1]
            if L <= 0:
                continue
            if cur_len + L > T and cur_bin:
                bins.append(cur_bin)
                cur_bin = []
                cur_len = 0
                if len(bins) >= target_bins:
                    break
            cur_bin.append(seg)
            cur_len += L
            if cur_len >= T:
                bins.append(cur_bin)
                cur_bin = []
                cur_len = 0
                if len(bins) >= target_bins:
                    break
    if cur_bin and len(bins) < target_bins:
        bins.append(cur_bin)

    costs = cost_fn(bins, T, layer_windows)
    return bins, costs


def mix_core_and_extra_bins(core_bins, core_shard_bounds, core_costs, extra_bins, extra_costs, seed: int, ep: int):
    """Distributes `extra_bins` proportionally across core shards so serpentine work-matching mixes core+extra uniformly."""
    if not extra_bins:
        return core_bins, core_shard_bounds, core_costs
    n_shards = max(1, len(core_shard_bounds) - 1)
    n_ex = len(extra_bins)
    rng = np.random.default_rng((int(seed), int(ep), 2718281))
    ex_order = rng.permutation(n_ex)

    out_bins = []
    out_costs = []
    out_bounds = [0]
    ex_cursor = 0
    for s_i in range(n_shards):
        lo = int(core_shard_bounds[s_i])
        hi = int(core_shard_bounds[s_i + 1])
        for bi in range(lo, hi):
            out_bins.append(core_bins[bi])
            out_costs.append(float(core_costs[bi]))
        rem_shards = n_shards - s_i
        take = (n_ex - ex_cursor + rem_shards - 1) // rem_shards
        for k in range(take):
            ei = int(ex_order[ex_cursor + k])
            out_bins.append(extra_bins[ei])
            out_costs.append(float(extra_costs[ei]))
        ex_cursor += take
        out_bounds.append(len(out_bins))
    return out_bins, out_bounds, np.asarray(out_costs, dtype=np.float32)
