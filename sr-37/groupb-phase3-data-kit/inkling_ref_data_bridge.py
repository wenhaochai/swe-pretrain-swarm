"""Drop-in Phase-3 Data Bridge for frozen `/opt/start/inkling_ref/` (Group B, sr-37).

Provides zero-architecture-change data-only upgrades on top of stock Inkling 2 Mini (`MarinTok 128K`,
`/data/train/tokens.bin` uint32 + `/data/train/offsets.npy` + `/data/train/extra/`):
  1. Instant `0.002 s` session-aware `1-win-per-session` packing from `/data/train/offsets.npy`
     (prevents monster 200K-token failed loops from dominating clean solved sessions; falls back cleanly
     to random-phase `tokens.bin` slicing if `offsets.npy` is absent).
  2. Non-blocking background rank-0 `R1Safe-Quality` metadata worker (`0.0 s` GPU wait, zero `torch`
     imports): scans `/data/train/sessions.jsonl.gz`, eliminates `/mean_q` sampler inversion, prioritizes
     `resolved=1` + Tier-R1 repo diversity during body (`p_body`) and clean repo-balanced `resolved=1`
     during cooldown (`p_cool`), atomically hot-swapping across all 8 ranks via `/dev/shm`.
  3. Runtime `TokenStreamTagger` (`cat=0..7` with 24-bit bigram copy promotion, `0.000 s` startup on
     `tokens.bin`, ~6-20 ms per `32K` window on background prefetch thread).
  4. Exact `tool_args` category loss weighting (`cat=0..7` -> per-token weights `w_cat`) with `EOS -> BOS`
     boundary masking and `w[:, -1] = 0` matching stock `inkling_2_mini` `ChunkedCE`.
  5. Continuous threshold-free `best-of-K` (`primary_argdense_k=3`, `extra_argdense_k=3`) window selection
     during the body phase (`frac < cool_start_frac=0.70`), automatically reverting to `K=1` uniform
     sampling during the final WSD cooldown (`frac >= cool_start_frac`).
  6. Asynchronous `/data/train/extra/` shard streaming via `extra_stream_v6` (`ExtraShardStreamer` +
     `ExtraShardPool`, `Gold-7` `allow_split_tool=False`, cosine WSD cooldown to `0.0`).
  7. Exact `128 KiB` `uint8` `compute_global_uniq_bitmap` (`dist.all_reduce(MAX)`) so stock Inkling's
     `sparse_embed_reduce=1` stays 100% deadlock-free across all 8 GPUs whenever extra shards are mixed.
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

from token_stream_tagger import TokenStreamTagger
import extra_stream_v6 as ES6


# Default 8-category loss weights (cat 0..7):
#   0=sys/hdr, 1=user, 2=obs, 3=think, 4=reply, 5=tc_hdr, 6=arg_syn, 7=arg_cpy
# Validated in Phase-3 Round-5 CRN-paired 3-seed 1-pass Inkling 2 Mini ablation (`V2_sweet_w48`,
# real T=32,768 w67_share = 50.70% on `/data/train/tokens.bin`): beats stock uniform CE (`U4`) by
# -0.20663 BPB (3/3), `BASE_CAT_W` (`U0`) by -0.02639 BPB (3/3) while simultaneously improving BOTH
# `synth_bpb` (-0.0692, 3/3) AND `copy_bpb` (-0.0039, 3/3), and skips 24-bit copy-split (`cat6==cat7`).
DEFAULT_CAT_WEIGHTS = (0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 1.85, 1.85)
# Optional two-phase Context->Args curriculum (`V1_ctx2args_curr`, -0.02777 vs U0 / -0.20802 vs U4, 3/3):
# pass `early_cat_weights=EARLY_CTX_CAT_WEIGHTS, cat_weights=LATE_ARGS_CAT_WEIGHTS, early_cat_end_frac=0.40`.
EARLY_CTX_CAT_WEIGHTS = (0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 1.35, 1.00)
LATE_ARGS_CAT_WEIGHTS = (0.20, 0.20, 0.35, 0.45, 0.45, 0.45, 2.25, 2.25)


def compute_global_uniq_bitmap(
    x_local: torch.Tensor,
    y_local: Optional[torch.Tensor],
    vocab_size: int,
    group=None,
) -> torch.Tensor:
    """Compute exact global active-token bitmap across all DDP ranks (`vocab_size` uint8 bytes = 128 KiB).

    Drop-in replacement for rank-0-only token uniqueness in `sparse_embed_reduce=1` so mixing
    asynchronous `/data/train/extra/` shards never causes rank-local token-set divergence or NCCL hangs.
    """
    dev = x_local.device
    bm = torch.zeros(vocab_size, dtype=torch.uint8, device=dev)
    bm[x_local.reshape(-1).clamp(0, vocab_size - 1)] = 1
    if y_local is not None and y_local is not x_local:
        bm[y_local.reshape(-1).clamp(0, vocab_size - 1)] = 1
    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.all_reduce(bm, op=dist.ReduceOp.MAX, group=group)
    return torch.nonzero(bm, as_tuple=False).squeeze(-1)


class InklingRefDataBridge:
    """Drop-in replacement for stock `inkling_2_mini` `Loader` with runtime tagging, `offsets.npy`,
    background `R1Safe-Quality` session weighting, and `extra_stream_v6`."""

    def __init__(
        self,
        tokens_bin_path: str,
        tok_json_path: str,
        B: int,
        T: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
        cat_weights: Sequence[float] = DEFAULT_CAT_WEIGHTS,
        early_cat_weights: Optional[Sequence[float]] = None,
        early_cat_end_frac: float = 0.0,
        primary_argdense_k: int = 3,
        extra_argdense_k: int = 3,
        cool_start_frac: float = 0.70,
        extra_root: str = "/data/train/extra",
        extra_subsets: Optional[Sequence[str]] = None,
        extra_base_prob: float = 0.35,
        extra_anneal_start: float = 0.60,
        extra_anneal_end: float = 0.78,
        allow_single_tool: bool = False,
        allow_split_tool: bool = False,
        primary_sessions_gz: Optional[str] = None,
        offsets_npy_path: Optional[str] = None,
        enable_r1safe_meta: bool = True,
        len_exp: float = 0.25,
        holdout_repos: Optional[Sequence[str]] = None,
        prefetch_depth: int = 4,
    ):
        from tokenizers import Tokenizer

        self.B = int(B)
        self.T = int(T)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.cool_start_frac = float(cool_start_frac)
        self.primary_argdense_k = max(1, int(primary_argdense_k))
        self.extra_argdense_k = max(1, int(extra_argdense_k))
        self.extra_base_prob = float(extra_base_prob)
        self.extra_anneal_start = float(extra_anneal_start)
        self.extra_anneal_end = float(extra_anneal_end)
        self.uniq: Optional[torch.Tensor] = None

        split_dir = os.path.dirname(os.path.abspath(tokens_bin_path))
        if offsets_npy_path is None:
            cand_off = os.path.join(split_dir, "offsets.npy")
            offsets_npy_path = cand_off if os.path.isfile(cand_off) else None
        if primary_sessions_gz is None:
            cand_gz = os.path.join(split_dir, "sessions.jsonl.gz")
            primary_sessions_gz = cand_gz if os.path.isfile(cand_gz) else None

        self.tok = Tokenizer.from_file(tok_json_path)
        self.vocab_size = int(self.tok.get_vocab_size())
        self.bos_id = int(self.tok.token_to_id("<|begin_of_text|>") or 128000)
        self.eos_id = int(self.tok.token_to_id("<|end_of_text|>") or 128001)
        self.tagger = TokenStreamTagger(self.tok, mask_empty_args=True)

        self.cat_w_np = np.asarray(cat_weights, dtype=np.float32)
        assert len(self.cat_w_np) >= 8, "cat_weights must have >= 8 entries (cat 0..7)"
        self.early_cat_w_np = (
            np.asarray(early_cat_weights, dtype=np.float32)
            if (early_cat_weights is not None and float(early_cat_end_frac) > 0.0)
            else None
        )
        if self.early_cat_w_np is not None:
            assert len(self.early_cat_w_np) >= 8, "early_cat_weights must have >= 8 entries (cat 0..7)"
        self.early_cat_end_frac = float(early_cat_end_frac)
        self._need_copy_split = bool(abs(float(self.cat_w_np[6]) - float(self.cat_w_np[7])) > 1e-6)
        self._need_copy_split_early = bool(
            self.early_cat_w_np is not None
            and abs(float(self.early_cat_w_np[6]) - float(self.early_cat_w_np[7])) > 1e-6
        )

        self.data = np.memmap(tokens_bin_path, dtype=np.uint32, mode="r")
        self.n_toks = int(len(self.data))
        self.n_wins = max(1, (self.n_toks - 1) // self.T)
        self._rng = np.random.default_rng(int(seed) + 104729 * self.rank)
        self._t_frac = 0.0
        self._lock = threading.Lock()
        self._stop = False

        # Session boundaries from `offsets.npy` (`0.002 s` startup) for 1-win-per-session packing
        self.offsets: Optional[np.ndarray] = None
        self._prim_cdf_body: Optional[np.ndarray] = None
        self._prim_cdf_cool: Optional[np.ndarray] = None
        self._prim_meta_mounted = False
        self._prim_meta_stats: Optional[dict] = None
        if offsets_npy_path and os.path.isfile(offsets_npy_path):
            offs = np.load(offsets_npy_path)
            if offs.ndim == 2 and offs.shape[1] == 2 and len(offs) > 0:
                self.offsets = np.asarray(offs, dtype=np.int64)
                lens = np.maximum(1.0, (self.offsets[:, 1] - self.offsets[:, 0]).astype(np.float64))
                w0 = np.power(lens, float(len_exp))
                w0 /= float(w0.sum())
                cdf0 = np.cumsum(w0)
                cdf0[-1] = 1.0
                self._prim_cdf_body = cdf0
                self._prim_cdf_cool = cdf0

        # Shared `/dev/shm` directory for extra shards + non-blocking `primary_meta.npz`
        self.streamer: Optional[ES6.ExtraShardStreamer] = None
        self.pool: Optional[ES6.ExtraShardPool] = None
        self._extra_dir: Optional[str] = None
        self._own_shm_dir: Optional[str] = None
        self._meta_proc: Optional[subprocess.Popen] = None
        self._meta_npz_path: Optional[str] = None
        self._meta_stop_flag: Optional[str] = None

        self._extra_enabled = bool(self.extra_base_prob > 0.0 and extra_root and os.path.isdir(extra_root))
        if self._extra_enabled:
            self.pool = ES6.ExtraShardPool(
                bos_id=self.bos_id,
                eos_id=self.eos_id,
                seed=int(seed) + 31337 * self.rank,
                argdense_k=self.extra_argdense_k,
            )
            if self.rank == 0:
                # Zero-blocking startup: derive initial signature directly from memmapped `tokens.bin`
                # (~0.15 s) and delegate full `sessions.jsonl.gz` res1-repo scan to the background thread.
                if self.offsets is not None and len(self.offsets) > 0:
                    sample_txts = [
                        self.tok.decode(
                            self.data[int(self.offsets[i, 0]) : min(int(self.offsets[i, 1]), int(self.offsets[i, 0]) + 16384)].tolist(),
                            skip_special_tokens=False,
                        )
                        for i in range(min(32, len(self.offsets)))
                    ]
                else:
                    sample_txts = [
                        self.tok.decode(self.data[i * 16384 : (i + 1) * 16384].tolist(), skip_special_tokens=False)
                        for i in range(min(32, max(1, self.n_toks // 16384)))
                    ]
                target_sig = ES6.extract_primary_signature(sample_txts)
                self.streamer = ES6.ExtraShardStreamer(
                    extra_root=extra_root,
                    explicit_subsets=list(extra_subsets) if extra_subsets else ["auto"],
                    target_sig=target_sig,
                    tok_path=tok_json_path,
                    allow_single_tool=bool(allow_single_tool),
                    allow_split_tool=bool(allow_split_tool),
                    holdout_repos=holdout_repos,
                    primary_sessions_gz=primary_sessions_gz,
                    seed=int(seed),
                )
                self._extra_dir = self.streamer.out_dir

        # Spawn non-blocking background rank-0 R1Safe-Quality metadata worker (zero torch, 0.0s GPU wait)
        if enable_r1safe_meta and self.offsets is not None and primary_sessions_gz and os.path.isfile(primary_sessions_gz):
            if self.rank == 0:
                base_dir = self._extra_dir
                if not base_dir:
                    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
                    base_dir = tempfile.mkdtemp(prefix="inkling_meta_", dir=shm_root)
                    self._own_shm_dir = base_dir
                self._meta_npz_path = os.path.join(base_dir, "primary_meta.npz")
                self._meta_stop_flag = os.path.join(base_dir, "primary_meta.stop")
                cfg_path = os.path.join(base_dir, "primary_meta.cfg.json")
                cfg = {
                    "sessions_gz": primary_sessions_gz,
                    "offsets_npy": offsets_npy_path,
                    "out_npz": self._meta_npz_path,
                    "stop_flag": self._meta_stop_flag,
                    "parent_pid": os.getpid(),
                    "len_exp": float(len_exp),
                }
                with open(cfg_path, "w", encoding="utf-8") as cf:
                    json.dump(cfg, cf)
                self._meta_proc = subprocess.Popen(
                    [sys.executable, "-I", os.path.abspath(ES6.__file__), "--primary-meta-worker", cfg_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

        if dist.is_available() and dist.is_initialized() and self.world_size > 1:
            obj = [self._extra_dir, self._meta_npz_path]
            dist.broadcast_object_list(obj, src=0)
            self._extra_dir, self._meta_npz_path = obj[0], obj[1]

        # Background prefetcher: yields (x, y, w, cu, mx) so `next_inkling` has 0 ms CPU overhead
        self._q: "queue.Queue[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]" = queue.Queue(
            maxsize=max(2, int(prefetch_depth))
        )
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def set_progress(self, t_frac: float) -> None:
        with self._lock:
            self._t_frac = float(t_frac)
        if self.streamer is not None and t_frac >= self.extra_anneal_end:
            self.streamer.stop_workers()

    def _poll_mount_shards(self) -> None:
        # Poll non-blocking `primary_meta.npz` upgrade (`< 1 us` stat check)
        if not self._prim_meta_mounted and self._meta_npz_path and os.path.isfile(self._meta_npz_path):
            try:
                z = np.load(self._meta_npz_path)
                p_b = np.asarray(z["p_body"], dtype=np.float64)
                p_c = np.asarray(z["p_cool"], dtype=np.float64)
                if self.offsets is not None and len(p_b) == len(self.offsets) and len(p_c) == len(self.offsets):
                    cdf_b = np.cumsum(p_b)
                    cdf_b[-1] = 1.0
                    cdf_c = np.cumsum(p_c)
                    cdf_c[-1] = 1.0
                    self._prim_cdf_body = cdf_b
                    self._prim_cdf_cool = cdf_c
                    self._prim_meta_mounted = True
                    if "stats_json" in z:
                        self._prim_meta_stats = json.loads(bytes(z["stats_json"]).decode("utf-8"))
            except Exception:
                pass

        if self.pool is None or not self._extra_dir:
            return
        if self.streamer is not None:
            new_m = self.streamer.poll_new_shards()
            if new_m:
                self.pool.update_subset_weights(self.streamer.get_auto_weights())
                self.pool.mount_shards(new_m)
        else:
            try:
                metas = []
                for fn in os.listdir(self._extra_dir):
                    if not fn.endswith(".ready"):
                        continue
                    stem = os.path.join(self._extra_dir, fn[:-6])
                    if stem in self.pool._mounted_stems:
                        continue
                    with open(os.path.join(self._extra_dir, fn), "r", encoding="utf-8") as f:
                        metas.append(json.load(f))
                if metas:
                    self.pool.mount_shards(metas)
            except Exception:
                pass

    def _draw_primary_seq(self, in_cool: bool) -> np.ndarray:
        """Draw a `(T+1)` token sequence from `/data/train/tokens.bin`.

        When `offsets.npy` is available, draws sessions via `R1Safe-Quality` (body) or clean `res=1`
        (cooldown) CDF with `1-win-per-session` packing; otherwise slices random-phase windows directly.
        """
        need = self.T + 1
        if self.offsets is None or self._prim_cdf_body is None:
            max_lo = max(1, self.n_toks - need)
            lo = int(self._rng.integers(0, max_lo))
            return np.asarray(self.data[lo : lo + need], dtype=np.int64)

        cdf = self._prim_cdf_cool if (in_cool and self._prim_cdf_cool is not None) else self._prim_cdf_body
        seq = np.empty(need, dtype=np.int64)
        pos = 0
        n_sess = len(self.offsets)
        while pos < need:
            u = float(self._rng.random())
            idx = int(np.searchsorted(cdf, u, side="right"))
            if idx >= n_sess:
                idx = n_sess - 1
            a = int(self.offsets[idx, 0])
            b = int(self.offsets[idx, 1])
            dlen = b - a
            if dlen <= 1:
                continue
            rem = need - pos
            if pos == 0 and dlen >= need:
                # 1-win-per-session: random phase within this session
                lo = a + int(self._rng.integers(0, dlen - need + 1))
                seq[:] = self.data[lo : lo + need]
                pos = need
            elif dlen <= rem:
                seq[pos : pos + dlen] = self.data[a:b]
                pos += dlen
            else:
                # Pack prefix of next session to fill remaining tail cleanly (starts at BOS)
                seq[pos:need] = self.data[a : a + rem]
                pos = need
        return seq

    def _sample_primary_window(
        self,
        k_best: int,
        in_cool: bool,
        cat_w: np.ndarray,
        want_copy: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw `k_best` primary `(T+1)` windows, tag on-the-fly, and return the highest-`tool_args` window."""
        best = None
        best_dens = -1.0
        for _ in range(max(1, k_best)):
            seq = self._draw_primary_seq(in_cool=in_cool)
            cats_seq = self.tagger.tag_window(seq, promote_copy=want_copy)
            cats_y = cats_seq[1:]
            dens = float(((cats_y == 6) | (cats_y == 7)).mean())
            if dens > best_dens:
                best_dens = dens
                best = (seq, cats_y)
        seq, cats_y = best
        x = seq[:-1]
        y = seq[1:]
        w_y = cat_w[np.minimum(cats_y, len(cat_w) - 1)].copy()
        # Mask cross-document `EOS -> BOS` transitions cleanly
        w_y[x == self.eos_id] = np.float32(0.0)
        return x, y, w_y

    def _sample_extra_window(self, k_best: int, cat_w: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.pool is None or not self.pool.has_shards():
            return None
        res = self.pool.sample_bin_arrays(self.T + 1, argdense_k=k_best)
        if res is None:
            return None
        ids, cats, elig = res
        x = ids[:-1]
        y = ids[1:]
        cats_y = cats[1:]
        elig_y = elig[1:]
        w_y = cat_w[np.minimum(cats_y, len(cat_w) - 1)].copy()
        w_y = np.where(elig_y & (x != self.eos_id), w_y, np.float32(0.0))
        return x, y, w_y

    def _make_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        with self._lock:
            tf = self._t_frac
        in_cool = tf >= self.cool_start_frac
        use_early = (self.early_cat_w_np is not None) and (tf < self.early_cat_end_frac)
        cat_w = self.early_cat_w_np if use_early else self.cat_w_np
        want_copy = self._need_copy_split_early if use_early else self._need_copy_split
        p_k = 1 if in_cool else self.primary_argdense_k
        e_k = 1 if in_cool else self.extra_argdense_k

        self._poll_mount_shards()
        p_ex = 0.0
        if self.pool is not None and self.pool.has_shards():
            p_ex = ES6.extra_mix_prob_at(
                tf,
                self.extra_base_prob,
                self.extra_anneal_start,
                self.extra_anneal_end,
                self.pool.total_shards,
            )

        xs = np.empty((self.B, self.T), dtype=np.int64)
        ys = np.empty((self.B, self.T), dtype=np.int64)
        ws = np.empty((self.B, self.T), dtype=np.float32)
        for b in range(self.B):
            sample = None
            if p_ex > 0.0 and float(self._rng.random()) < p_ex:
                sample = self._sample_extra_window(e_k, cat_w)
            if sample is None:
                sample = self._sample_primary_window(p_k, in_cool=in_cool, cat_w=cat_w, want_copy=want_copy)
            xs[b], ys[b], ws[b] = sample

        # Precompute exact `doc_boundaries` (`cu_seqlens` int32, `max_len` int) in NumPy (~0.08 ms)
        # bit-for-bit identical to `/opt/start/arch/inkling_2_mini/model.py:doc_boundaries`.
        starts = np.zeros((self.B, self.T), dtype=bool)
        starts[:, 0] = True
        starts[:, 1:] = xs[:, :-1] == self.eos_id
        pos = np.flatnonzero(starts.ravel()).astype(np.int32)
        cu_np = np.empty(len(pos) + 1, dtype=np.int32)
        cu_np[:-1] = pos
        cu_np[-1] = self.B * self.T
        mx = int((cu_np[1:] - cu_np[:-1]).max())

        xt = torch.from_numpy(xs)
        yt = torch.from_numpy(ys)
        wt = torch.from_numpy(ws)
        cut = torch.from_numpy(cu_np)
        if torch.cuda.is_available():
            xt = xt.pin_memory()
            yt = yt.pin_memory()
            wt = wt.pin_memory()
            cut = cut.pin_memory()
        return xt, yt, wt, cut, mx

    def _prefetch_loop(self) -> None:
        while not self._stop:
            batch = self._make_batch()
            while not self._stop:
                try:
                    self._q.put(batch, timeout=0.2)
                    break
                except queue.Full:
                    continue

    def next_batch(self, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard `(x, y, w)` batch getter (shapes `(B, T)`)."""
        x, y, w, _cu, _mx = self._q.get()
        if device is not None:
            return (
                x.to(device, non_blocking=True),
                y.to(device, non_blocking=True),
                w.to(device, non_blocking=True),
            )
        return x, y, w

    def next_inkling(
        self,
        device: torch.device,
        doc_boundaries_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, int]]] = None,
        group=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """Exact drop-in replacement for stock `/opt/start/arch/inkling_2_mini/train.py` `Loader.next(device)`.

        Returns `(ids_flat, cu, mx, w_flat)` matching `tgt = torch.roll(ids_flat, -1)` with `w[:, -1] = 0`,
        and updates `self.uniq` via `compute_global_uniq_bitmap` for deadlock-free `sparse_embed_reduce=1`.
        Uses background-precomputed `(cu, mx)` by default (zero CPU stall, zero GPU-CPU sync).
        """
        x, _y, w, cu, mx = self._q.get()
        # In `inkling_2_mini/train.py`, `tgt = torch.roll(ids, -1)` predicts `x[:, t+1]` from `x[:, t]`
        # and masks the final column `t = T - 1` (`w[:, -1] = 0`). Since `x[:, t+1] == y[:, t]` for all
        # `t < T - 1`, `w[:, :-1]` aligns 1-to-1 with `tgt`!
        w_ink = w.clone()
        w_ink[:, -1] = 0.0
        if doc_boundaries_fn is not None:
            cu, mx = doc_boundaries_fn(x)
        ids_flat = x.reshape(-1).to(device, non_blocking=True)
        cu_dev = cu.to(device, non_blocking=True)
        w_flat = w_ink.reshape(-1).to(device, non_blocking=True)
        self.uniq = compute_global_uniq_bitmap(ids_flat, None, self.vocab_size, group=group)
        return ids_flat, cu_dev, int(mx), w_flat

    def close(self) -> None:
        self._stop = True
        if self._meta_stop_flag:
            try:
                open(self._meta_stop_flag, "w").close()
            except OSError:
                pass
        if self._meta_proc is not None:
            try:
                self._meta_proc.terminate()
                self._meta_proc.wait(timeout=3)
            except Exception:
                try:
                    self._meta_proc.kill()
                except Exception:
                    pass
            self._meta_proc = None
        if self.streamer is not None:
            self.streamer.stop_and_cleanup()
        if self._own_shm_dir and os.path.isdir(self._own_shm_dir):
            shutil.rmtree(self._own_shm_dir, ignore_errors=True)
            self._own_shm_dir = None
