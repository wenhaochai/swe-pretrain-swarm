"""Drop-in Phase-3 Data Bridge for frozen `/opt/start/inkling_ref/` (Group B, sr-37).

Provides zero-architecture-change data-only upgrades on top of stock Inkling 2 Mini (`MarinTok 128K`,
`/data/train/tokens.bin` uint32 + `/data/train/extra/`):
  1. Runtime `TokenStreamTagger` (`cat=0..7` with 24-bit bigram copy promotion, `0.000s` startup on
     `tokens.bin`, ~6-20 ms per `32K` window on background prefetch thread).
  2. Exact `tool_args` category loss weighting (`cat=0..7` -> per-token weights `w_cat`) with optional
     primary-only cooldown (`frac >= cool_start`).
  3. Continuous threshold-free `best-of-K` (`primary_argdense_k`, `extra_argdense_k`) window selection
     during the body phase (`frac < cool_start`), automatically reverting to `K=1` uniform sampling
     during the final WSD cooldown (`frac >= cool_start`).
  4. Asynchronous `/data/train/extra/` shard streaming via `extra_stream_v6` (`ExtraShardStreamer` +
     `ExtraShardPool`, rank-0 discovery/workers + all-rank shard mounting + cosine WSD cooldown to 0).
  5. Exact `128 KiB` `uint8` `global_uniq_bitmap` (`dist.all_reduce(MAX)`) helper so stock Inkling's
     `sparse_embed_reduce=1` stays 100% deadlock-free across all 8 GPUs whenever extra shards are mixed.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import queue
import threading
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

from token_stream_tagger import TokenStreamTagger
import extra_stream_v6 as ES6


# Default 8-category loss weights (cat 0..7):
#   0=sys/hdr, 1=user, 2=obs, 3=think, 4=reply, 5=tc_hdr, 6=arg_syn, 7=arg_cpy
DEFAULT_CAT_WEIGHTS = (0.05, 0.05, 0.25, 0.50, 0.50, 0.50, 3.00, 3.00)


def compute_global_uniq_bitmap(
    x_local: torch.Tensor,
    y_local: torch.Tensor,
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
    bm[y_local.reshape(-1).clamp(0, vocab_size - 1)] = 1
    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.all_reduce(bm, op=dist.ReduceOp.MAX, group=group)
    return torch.nonzero(bm, as_tuple=False).squeeze(-1)


class InklingRefDataBridge:
    """Drop-in replacement for stock `inkling_2_mini` `Loader` with runtime tagging + `extra_stream_v6`."""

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
        primary_argdense_k: int = 3,
        extra_argdense_k: int = 3,
        cool_start_frac: float = 0.70,
        extra_root: str = "/data/train/extra",
        extra_subsets: Optional[Sequence[str]] = None,
        extra_base_prob: float = 0.35,
        extra_anneal_start: float = 0.60,
        extra_anneal_end: float = 0.78,
        allow_split_tool: bool = False,
        primary_sessions_gz: str = "/data/train/sessions.jsonl.gz",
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

        self.tok = Tokenizer.from_file(tok_json_path)
        self.vocab_size = int(self.tok.get_vocab_size())
        self.bos_id = int(self.tok.token_to_id("<|begin_of_text|>") or 128000)
        self.eos_id = int(self.tok.token_to_id("<|end_of_text|>") or 128001)
        self.tagger = TokenStreamTagger(self.tok, mask_empty_args=True)

        self.cat_w_np = np.asarray(cat_weights, dtype=np.float32)
        assert len(self.cat_w_np) >= 8, "cat_weights must have >= 8 entries (cat 0..7)"

        self.data = np.memmap(tokens_bin_path, dtype=np.uint32, mode="r")
        self.n_toks = int(len(self.data))
        self.n_wins = max(1, (self.n_toks - 1) // self.T)
        self._rng = np.random.default_rng(int(seed) + 104729 * self.rank)
        self._t_frac = 0.0
        self._lock = threading.Lock()
        self._stop = False

        # Extra stream setup (rank-0 spawns workers; all ranks mount shared `/dev/shm` shards)
        self.streamer: Optional[ES6.ExtraShardStreamer] = None
        self.pool: Optional[ES6.ExtraShardPool] = None
        self._extra_dir: Optional[str] = None
        self._extra_enabled = bool(self.extra_base_prob > 0.0 and extra_root and os.path.isdir(extra_root))
        if self._extra_enabled:
            self.pool = ES6.ExtraShardPool(
                bos_id=self.bos_id,
                eos_id=self.eos_id,
                seed=int(seed) + 31337 * self.rank,
                argdense_k=self.extra_argdense_k,
            )
            if self.rank == 0:
                if primary_sessions_gz and os.path.isfile(primary_sessions_gz):
                    target_sig, train_res1_repos = ES6.extract_primary_signature_from_gz(primary_sessions_gz, max_docs=120)
                else:
                    # Fallback: decode sample windows directly from tokens.bin (zero file assumptions)
                    sample_txts = [
                        self.tok.decode(self.data[i * 16384 : (i + 1) * 16384].tolist(), skip_special_tokens=False)
                        for i in range(min(32, max(1, self.n_toks // 16384)))
                    ]
                    target_sig = ES6.extract_primary_signature(sample_txts)
                    train_res1_repos = []
                self.streamer = ES6.ExtraShardStreamer(
                    extra_root=extra_root,
                    explicit_subsets=list(extra_subsets) if extra_subsets else ["auto"],
                    target_sig=target_sig,
                    tok_path=tok_json_path,
                    allow_split_tool=bool(allow_split_tool),
                    holdout_repos=holdout_repos,
                    train_res1_repos=train_res1_repos,
                    seed=int(seed),
                )
                self._extra_dir = self.streamer.out_dir
            if dist.is_available() and dist.is_initialized() and self.world_size > 1:
                obj = [self._extra_dir]
                dist.broadcast_object_list(obj, src=0)
                self._extra_dir = obj[0]

        # Background prefetcher
        self._q: "queue.Queue[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]" = queue.Queue(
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
        if self.pool is None or not self._extra_dir:
            return
        if self.streamer is not None:
            new_m = self.streamer.poll_new_shards()
            if new_m:
                self.pool.update_subset_weights(self.streamer.get_auto_weights())
                self.pool.mount_shards(new_m)
        else:
            # Non-rank-0: scan `.ready` JSONs written by rank-0 workers in shared `/dev/shm`
            try:
                metas = []
                for fn in os.listdir(self._extra_dir):
                    if not fn.endswith(".ready"):
                        continue
                    stem = os.path.join(self._extra_dir, fn[:-6])
                    if stem in self.pool._mounted_stems:
                        continue
                    with open(os.path.join(self._extra_dir, fn), "r", encoding="utf-8") as f:
                        import json
                        metas.append(json.load(f))
                if metas:
                    self.pool.mount_shards(metas)
            except Exception:
                pass

    def _sample_primary_window(self, k_best: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw `k_best` random-phase `(T+1)` windows from `tokens.bin`, tag on-the-fly, return densest."""
        max_lo = max(1, self.n_toks - self.T - 1)
        best = None
        best_dens = -1.0
        for _ in range(max(1, k_best)):
            lo = int(self._rng.integers(0, max_lo))
            seq = np.asarray(self.data[lo : lo + self.T + 1], dtype=np.int64)
            cats_seq = self.tagger.tag_window(seq, promote_copy=(k_best == 1))
            cats_y = cats_seq[1:]
            dens = float(((cats_y == 6) | (cats_y == 7)).mean())
            if dens > best_dens:
                best_dens = dens
                best = (seq, cats_y)
        seq, cats_y = best
        if k_best > 1:
            cats_y = self.tagger.tag_window(seq, promote_copy=True)[1:]
        w_y = self.cat_w_np[np.minimum(cats_y, len(self.cat_w_np) - 1)]
        return seq[:-1], seq[1:], w_y

    def _sample_extra_window(self, k_best: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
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
        w_y = self.cat_w_np[np.minimum(cats_y, len(self.cat_w_np) - 1)]
        w_y = np.where(elig_y, w_y, np.float32(0.0))
        return x, y, w_y

    def _make_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._lock:
            tf = self._t_frac
        in_cool = tf >= self.cool_start_frac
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
                sample = self._sample_extra_window(e_k)
            if sample is None:
                sample = self._sample_primary_window(p_k)
            xs[b], ys[b], ws[b] = sample
        return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(ws)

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
        x, y, w = self._q.get()
        if device is not None:
            return (
                x.to(device, non_blocking=True),
                y.to(device, non_blocking=True),
                w.to(device, non_blocking=True),
            )
        return x, y, w

    def close(self) -> None:
        self._stop = True
        if self.streamer is not None:
            self.streamer.stop_and_cleanup()
