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
  5. Verified Phase-3 Rounds 6–11 `W3 -> Y3 -> Z2 -> B6` zero-cross-session-bias sampling
     (`sampling_mode="intra_deck"`): global DDP-sharded Efraimidis–Spirakis weighted without-replacement
     epoch deck (`perm[rank::world_size]`, 100% session coverage across all 8 GPUs with zero within-epoch
     repeats) paired with intra-session `best-of-K` (`primary_argdense_k=3`, `extra_argdense_k=3`) window
     selection inside long sessions (`dlen >= T + 2048`) up to `argdense_off_frac=1.0` (`Z2`, `-0.01225`
     BPB `3/3` over `Y3` `0.85`, `-0.04491` vs `W3`, `-0.29099` vs stock unweighted CE).
     (2.75x faster real `32K` CPU batching — `11.7 ms/win` vs `32.2 ms/win`.)
  6. Asynchronous `/data/train/extra/` shard streaming via `extra_stream_v6` (`ExtraShardStreamer` +
     `ExtraShardPool` with 8-GPU global per-shard epoch disjointness `perm[rank::world_size]`,
     `Gold-7` `allow_split_tool=False`, cosine WSD cooldown to `0.0`).
  7. Exact `128 KiB` `uint8` `compute_global_uniq_bitmap` (`dist.all_reduce(MAX)`) so stock Inkling's
     `sparse_embed_reduce=1` stays 100% deadlock-free across all 8 GPUs whenever extra shards are mixed.
  8. Verified Round-11/16 `C6`/`G1` `ArgsLogOdds-LSE0` logit-prior initializer (`compute_args_logodds_lse0_prior`,
     `0.50 * (log p_args - log p_all)` shifted to `logsumexp == 0.0`, computed strictly from `/data/train`)
     paired with asymmetric `G1` loss weights `(..., 3.00, 1.20)` and cooldown non-args anneal
     (`0.70 -> 1.00`, `min=0.55`): `-0.33049` BPB vs unweighted CE (`U4`), `3/3` wins (`0.000 s` eval overhead).
  9. Verified Round-17/18 `J8` Pure-Static Post-Hoc 2-Fold Repo-Disjoint CV Exact Distributed Convex MAP
     Calibration (`calibrate_head_map_cv`, `min_{beta, db} sum CE(beta*z + db, y) + 0.5*mu*||db||^2`):
     beats raw `G1` by `-0.16062` BPB (`3/3`), unclipped `inv_tau` by `-0.05820` BPB (`3/3`), and 1-step EB
     by `-0.01948` BPB (`3/3`), folding 100% into `(lm_head.weight, head_bias)` (`0.000 s` score overhead).
"""

import json
import math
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
# Validated in Phase-3 Rounds 5–16 exact-CRN 3-seed 1-pass Inkling 2 Mini ablations (`252` runs):
#   - `SWEET_W48_CAT_WEIGHTS` (Round-5 `V2_sweet_w48`, symmetric 1.85/1.85, skips copy-split):
#       -0.20663 BPB vs uniform CE (`U4`), 3/3.
#   - `G1_CAT_WEIGHTS` (Round-16 all-time training champion `G1`, asymmetric 3.00/1.20 + cooldown
#       non-args anneal 0.70->1.00 min=0.55 + ArgsLogOdds-LSE0 scale=0.50 + Z2 intra-doc k=3):
#       -0.33049 BPB vs uniform CE (`U4`), -0.02779 vs `C6` (`V2`+logodds), 3/3 wins while improving
#       BOTH `synth` (-0.0763) AND `copy` (-0.0023) with lower `mem_gap` (+1.1327 vs +1.1621).
SWEET_W48_CAT_WEIGHTS = (0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 1.85, 1.85)
G1_CAT_WEIGHTS = (0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 3.00, 1.20)
DEFAULT_CAT_WEIGHTS = G1_CAT_WEIGHTS
# Category-aware non-args label smoothing (`cat 0..7`, Round-27 `T3_split_ls_45_20` champion):
#   Heavy smoothing (`0.45`) on pure conditioning context (`cat 0,1,2` = sys/user/obs) prevents LM-head
#   memorization of verbose tool outputs; moderate (`0.20`) on assistant non-args (`cat 3,4,5` = think/reply/tc)
#   keeps the `<think> -> <tool_call> -> <tool_args>` transition sharp; exact `0.0` on `<tool_args>` (`cat 6,7`).
T3_SPLIT_LS_WEIGHTS = (0.45, 0.45, 0.45, 0.20, 0.20, 0.20, 0.0, 0.0)
S7_UNIFORM_LS_WEIGHTS = (0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.0, 0.0)
DEFAULT_LS_WEIGHTS = T3_SPLIT_LS_WEIGHTS
# Optional two-phase Context->Args curriculum (`V1_ctx2args_curr`, -0.02777 vs U0 / -0.20802 vs U4, 3/3):
# pass `early_cat_weights=EARLY_CTX_CAT_WEIGHTS, cat_weights=LATE_ARGS_CAT_WEIGHTS, early_cat_end_frac=0.40`.
EARLY_CTX_CAT_WEIGHTS = (0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 1.35, 1.00)
LATE_ARGS_CAT_WEIGHTS = (0.20, 0.20, 0.35, 0.45, 0.45, 0.45, 2.25, 2.25)


def compute_args_logodds_lse0_from_arrays(
    tokens: np.ndarray,
    cats: np.ndarray,
    vocab_size: int,
    scale: float = 0.50,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Compute Round-11/16 `C6`/`G1` `ArgsLogOdds-LSE0` logit bias from tagged `/data/train` arrays.

    Returns `float32` tensor of shape `(vocab_size,)` equal to
    `scale * (log p_args(v) - log p_all(v))` shifted by `-logsumexp(...)` so `logsumexp(b) == 0.0`.
    """
    V = int(vocab_size)
    toks = np.asarray(tokens, dtype=np.int64).reshape(-1)
    cat = np.asarray(cats, dtype=np.uint8).reshape(-1)
    assert len(toks) == len(cat), f"Length mismatch: tokens={len(toks)} vs cats={len(cat)}"
    valid = (toks >= 0) & (toks < V)
    toks_v = toks[valid]
    cat_v = cat[valid]
    cnt_all = np.bincount(toks_v, minlength=V).astype(np.float64)
    m_args = (cat_v == 6) | (cat_v == 7)
    cnt_args = np.bincount(toks_v[m_args], minlength=V).astype(np.float64) if m_args.any() else np.zeros(V, dtype=np.float64)
    a = float(alpha)
    p_args = (cnt_args + a) / (float(cnt_args.sum()) + a * V)
    p_all = (cnt_all + a) / (float(cnt_all.sum()) + a * V)
    raw = float(scale) * (np.log(p_args) - np.log(p_all))
    m = float(np.max(raw))
    lse = m + float(np.log(np.sum(np.exp(raw - m))))
    return torch.from_numpy((raw - lse).astype(np.float32))


def compute_args_logodds_lse0_prior(
    tokens_bin_path: str,
    tok_json_path: str,
    offsets_npy_path: Optional[str] = None,
    scale: float = 0.50,
    alpha: float = 1.0,
    max_sessions: int = 512,
    win_len: int = 16384,
) -> torch.Tensor:
    """Compute Round-11 `B6` `ArgsLogOdds-LSE0` prior strictly from `/data/train/tokens.bin`.

    Strides uniformly across the full corpus (`offsets.npy` when available, else `tokens.bin`) so
    language-ordered corpora (e.g. Python lines 0..25K + MultiLang 25K..48K) are sampled evenly.
    Zero `/data/dev` access; runs in ~1-3 s on CPU.
    """
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_json_path)
    V = int(tok.get_vocab_size())
    tagger = TokenStreamTagger(tok, mask_empty_args=True)
    data = np.memmap(tokens_bin_path, dtype=np.uint32, mode="r")
    if offsets_npy_path is None:
        cand = os.path.join(os.path.dirname(os.path.abspath(tokens_bin_path)), "offsets.npy")
        offsets_npy_path = cand if os.path.isfile(cand) else None

    cnt_all = np.zeros(V, dtype=np.float64)
    cnt_args = np.zeros(V, dtype=np.float64)
    wlen = max(256, int(win_len))

    if offsets_npy_path and os.path.isfile(offsets_npy_path):
        offs = np.asarray(np.load(offsets_npy_path), dtype=np.int64)
        n_s = min(max(1, int(max_sessions)), len(offs))
        idxs = np.linspace(0, len(offs) - 1, n_s, dtype=np.int64)
        for i in idxs:
            a, b = int(offs[i, 0]), int(offs[i, 1])
            if b - a <= 2:
                continue
            end = min(b, a + wlen)
            seq = np.asarray(data[a:end], dtype=np.int64)
            cats = tagger.tag_window(seq, promote_copy=False)
            t_y = seq[1:]
            c_y = cats[1:]
            valid = (t_y >= 0) & (t_y < V)
            t_v = t_y[valid]
            c_v = c_y[valid]
            cnt_all += np.bincount(t_v, minlength=V)
            m_a = (c_v == 6) | (c_v == 7)
            if m_a.any():
                cnt_args += np.bincount(t_v[m_a], minlength=V)
    else:
        n_tot = len(data)
        n_w = min(max(1, int(max_sessions)), max(1, n_tot // wlen))
        starts = np.linspace(0, max(0, n_tot - wlen), n_w, dtype=np.int64)
        for a in starts:
            seq = np.asarray(data[int(a) : min(n_tot, int(a) + wlen)], dtype=np.int64)
            if len(seq) <= 2:
                continue
            cats = tagger.tag_window(seq, promote_copy=False)
            t_y = seq[1:]
            c_y = cats[1:]
            valid = (t_y >= 0) & (t_y < V)
            t_v = t_y[valid]
            c_v = c_y[valid]
            cnt_all += np.bincount(t_v, minlength=V)
            m_a = (c_v == 6) | (c_v == 7)
            if m_a.any():
                cnt_args += np.bincount(t_v[m_a], minlength=V)

    a = float(alpha)
    p_args = (cnt_args + a) / (float(cnt_args.sum()) + a * V)
    p_all = (cnt_all + a) / (float(cnt_all.sum()) + a * V)
    raw = float(scale) * (np.log(p_args) - np.log(p_all))
    m = float(np.max(raw))
    lse = m + float(np.log(np.sum(np.exp(raw - m))))
    return torch.from_numpy((raw - lse).astype(np.float32))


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


class _WeightedEpochDeck:
    """Global DDP-sharded Efraimidis–Spirakis weighted without-replacement epoch deck.

    Generates an exact weighted without-replacement permutation over all `probs > 0` items in ~1.5 ms
    (N=48,035) using a deterministic shared epoch seed `(seed, epoch)` and slices `perm[rank::world_size]`
    so all 8 GPUs visit 100% of active sessions globally before ANY session repeats on ANY GPU — with
    zero NCCL collectives or cross-rank synchronization.
    """

    def __init__(self, probs: np.ndarray, seed: int, rank: int = 0, world_size: int = 1):
        p = np.asarray(probs, dtype=np.float64)
        active = np.flatnonzero(p > 0.0)
        if len(active) == 0:
            active = np.arange(len(p), dtype=np.int64)
            p_act = np.full(len(active), 1.0 / max(1, len(active)), dtype=np.float64)
        else:
            p_act = p[active]
            p_act = p_act / float(p_act.sum())
        self._active = active.astype(np.int64, copy=False)
        self._p = p_act
        self._seed = int(seed)
        self._rank = int(rank)
        self._world_size = max(1, int(world_size))
        self._epoch = 0
        self._buf = np.empty(0, dtype=np.int64)
        self._pos = 0
        self._refill()

    def _refill(self) -> None:
        erng = np.random.default_rng(self._seed + 9973 * self._epoch)
        self._epoch += 1
        keys = erng.exponential(1.0, size=len(self._p)) / self._p
        perm = self._active[np.argsort(keys)]
        if self._world_size > 1 and len(perm) >= self._world_size:
            self._buf = perm[self._rank :: self._world_size]
        else:
            self._buf = perm
        self._pos = 0

    def pop_one(self) -> int:
        if self._pos >= len(self._buf):
            self._refill()
        idx = int(self._buf[self._pos])
        self._pos += 1
        return idx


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
        win_sample_mode: str = "prop_exact",
        prop_exact_alpha: float = 0.05,
        sampling_mode: str = "intra_deck",
        cool_start_frac: float = 0.70,
        argdense_off_frac: float = 1.0,
        anneal_non_args_start: float = 0.60,
        anneal_non_args_min: float = 0.25,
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
        repo_alpha: float = 0.0,
        holdout_repos: Optional[Sequence[str]] = None,
        prefetch_depth: int = 4,
    ):
        from tokenizers import Tokenizer

        self.B = int(B)
        self.T = int(T)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.cool_start_frac = float(cool_start_frac)
        self.argdense_off_frac = float(argdense_off_frac)
        self.anneal_non_args_start = float(anneal_non_args_start)
        self.anneal_non_args_min = float(anneal_non_args_min)
        self.primary_argdense_k = max(1, int(primary_argdense_k))
        self.extra_argdense_k = max(1, int(extra_argdense_k))
        if win_sample_mode not in ("prop_exact", "argdense_k"):
            raise ValueError(f"Unsupported win_sample_mode={win_sample_mode!r}; expected 'prop_exact' or 'argdense_k'")
        self.win_sample_mode = str(win_sample_mode)
        self.prop_exact_alpha = max(0.0, float(prop_exact_alpha))
        if sampling_mode not in ("intra_deck", "cross_wr"):
            raise ValueError(f"Unsupported sampling_mode={sampling_mode!r}; expected 'intra_deck' or 'cross_wr'")
        self.sampling_mode = str(sampling_mode)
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
        self._deck_body: Optional[_WeightedEpochDeck] = None
        self._deck_cool: Optional[_WeightedEpochDeck] = None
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
                self._deck_body = _WeightedEpochDeck(w0, seed=self.seed + 17, rank=self.rank, world_size=self.world_size)
                self._deck_cool = _WeightedEpochDeck(w0, seed=self.seed + 31, rank=self.rank, world_size=self.world_size)

        # Shared `/dev/shm` directory for extra shards + non-blocking `primary_meta.npz`
        self.streamer: Optional[ES6.ExtraShardStreamer] = None
        self.pool: Optional[ES6.ExtraShardPool] = None
        self._extra_dir: Optional[str] = None
        self._own_shm_dir: Optional[str] = None
        self._meta_proc: Optional[subprocess.Popen] = None
        self._meta_err_fp = None
        self._meta_npz_path: Optional[str] = None
        self._meta_stop_flag: Optional[str] = None

        self._extra_enabled = bool(self.extra_base_prob > 0.0 and extra_root and os.path.isdir(extra_root))
        if self._extra_enabled:
            self.pool = ES6.ExtraShardPool(
                bos_id=self.bos_id,
                eos_id=self.eos_id,
                seed=int(seed) + 31337 * self.rank,
                argdense_k=self.extra_argdense_k,
                intra_doc_argdense=(self.sampling_mode == "intra_deck"),
                win_sample_mode=self.win_sample_mode,
                prop_exact_alpha=self.prop_exact_alpha,
                rank=self.rank,
                world_size=self.world_size,
                deck_seed=int(seed),
            )
            if self.rank == 0:
                # Zero-blocking startup: derive initial signature directly from memmapped `tokens.bin`
                # (~0.15 s) and delegate full `sessions.jsonl.gz` res1-repo scan to the background thread.
                if self.offsets is not None and len(self.offsets) > 0:
                    # Stride uniformly across all sessions so language-ordered corpora
                    # (e.g. Python-first then MultiLang) are sampled representatively.
                    n_off = len(self.offsets)
                    samp_idxs = np.linspace(0, n_off - 1, min(48, n_off), dtype=np.int64)
                    sample_txts = [
                        self.tok.decode(
                            self.data[int(self.offsets[i, 0]) : min(int(self.offsets[i, 1]), int(self.offsets[i, 0]) + 16384)].tolist(),
                            skip_special_tokens=False,
                        )
                        for i in samp_idxs
                    ]
                else:
                    n_chunks = max(1, self.n_toks // 16384)
                    samp_idxs = np.linspace(0, n_chunks - 1, min(48, n_chunks), dtype=np.int64)
                    sample_txts = [
                        self.tok.decode(self.data[int(i) * 16384 : (int(i) + 1) * 16384].tolist(), skip_special_tokens=False)
                        for i in samp_idxs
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
                    "repo_alpha": float(repo_alpha),
                }
                with open(cfg_path, "w", encoding="utf-8") as cf:
                    json.dump(cfg, cf)
                self._meta_err_fp = open(os.path.join(base_dir, "primary_meta.err"), "wb")
                self._meta_proc = subprocess.Popen(
                    [sys.executable, os.path.abspath(ES6.__file__), "--primary-meta-worker", cfg_path],
                    stdout=subprocess.DEVNULL,
                    stderr=self._meta_err_fp,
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
                    self._deck_body = _WeightedEpochDeck(p_b, seed=self.seed + 101, rank=self.rank, world_size=self.world_size)
                    self._deck_cool = _WeightedEpochDeck(p_c, seed=self.seed + 211, rank=self.rank, world_size=self.world_size)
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

    def _draw_primary_idx(self, in_cool: bool, use_deck: bool) -> int:
        if use_deck:
            deck = self._deck_cool if (in_cool and self._deck_cool is not None) else self._deck_body
            if deck is not None:
                return deck.pop_one()
        cdf = self._prim_cdf_cool if (in_cool and self._prim_cdf_cool is not None) else self._prim_cdf_body
        n_sess = len(self.offsets)
        u = float(self._rng.random())
        idx = int(np.searchsorted(cdf, u, side="right"))
        return n_sess - 1 if idx >= n_sess else idx

    def _draw_primary_seq(self, in_cool: bool, use_deck: bool = False) -> np.ndarray:
        """Draw a `(T+1)` token sequence from `/data/train/tokens.bin`.

        When `offsets.npy` is available, draws sessions via `R1Safe-Quality` (body) or clean `res=1`
        (cooldown) weights with `1-win-per-session` packing; otherwise slices random-phase windows directly.
        """
        need = self.T + 1
        if self.offsets is None or self._prim_cdf_body is None:
            max_lo = max(1, self.n_toks - need)
            lo = int(self._rng.integers(0, max_lo))
            return np.asarray(self.data[lo : lo + need], dtype=np.int64)

        seq = np.empty(need, dtype=np.int64)
        pos = 0
        while pos < need:
            idx = self._draw_primary_idx(in_cool=in_cool, use_deck=use_deck)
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
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Draw primary `(T+1)` window, tag on-the-fly, and return `(x, y, w_y, cats_y)`.

        In default `sampling_mode="intra_deck"` + `win_sample_mode="prop_exact"` (Phase-3 Rounds 24–27):
        draws the session unbiased from the global DDP-sharded weighted without-replacement epoch deck
        FIRST, then inside long sessions (`dlen >= T + 2048`) samples start `s` with exact proportional
        arg-density `p(s) ~ n_args(s) + alpha * mean(n_args)` (or `best-of-K` when `win_sample_mode="argdense_k"`).
        """
        need = self.T + 1
        if self.sampling_mode == "intra_deck" and self.offsets is not None and self._deck_body is not None:
            idx = self._draw_primary_idx(in_cool=in_cool, use_deck=True)
            a = int(self.offsets[idx, 0])
            b = int(self.offsets[idx, 1])
            dlen = b - a
            if self.win_sample_mode == "prop_exact" and dlen >= need + 2048:
                # Cap full-session scan at 524,288 tokens for bounded CPU latency on monster sessions
                if dlen > 524288:
                    sub_off = int(self._rng.integers(0, dlen - 524288 + 1))
                    sess = np.asarray(self.data[a + sub_off : a + sub_off + 524288], dtype=np.int64)
                else:
                    sess = np.asarray(self.data[a:b], dtype=np.int64)
                slen = len(sess)
                span = slen - need
                cats_fast = self.tagger.tag_window(sess, promote_copy=False)
                is_arg = ((cats_fast == 6) | (cats_fast == 7)).astype(np.int32)
                arg_cs = np.empty(slen + 1, dtype=np.int64)
                arg_cs[0] = 0
                np.cumsum(is_arg, out=arg_cs[1:])
                grid_lo = np.arange(0, span + 1, 64, dtype=np.int64)
                counts = (arg_cs[grid_lo + need] - arg_cs[grid_lo]).astype(np.float64)
                tot = float(counts.sum())
                if tot > 0.0:
                    pw = counts + self.prop_exact_alpha * (tot / float(len(counts)))
                    cdf = np.cumsum(pw)
                    g_idx = int(np.searchsorted(cdf, float(self._rng.random()) * float(cdf[-1]), side="right"))
                    if g_idx >= len(grid_lo):
                        g_idx = len(grid_lo) - 1
                    lo_rel = min(span, int(grid_lo[g_idx]) + int(self._rng.integers(0, 64)))
                else:
                    lo_rel = int(self._rng.integers(0, span + 1))
                seq = sess[lo_rel : lo_rel + need]
                cats_y = (
                    self.tagger.tag_window(seq, promote_copy=True)[1:]
                    if want_copy
                    else cats_fast[lo_rel + 1 : lo_rel + need]
                )
            elif k_best > 1 and dlen >= need + 2048:
                best = None
                best_dens = -1.0
                slack = dlen - need + 1
                for _ in range(k_best):
                    lo = a + int(self._rng.integers(0, slack))
                    seq_c = np.asarray(self.data[lo : lo + need], dtype=np.int64)
                    cats_c = self.tagger.tag_window(seq_c, promote_copy=want_copy)[1:]
                    dens = float(((cats_c == 6) | (cats_c == 7)).mean())
                    if dens > best_dens:
                        best_dens = dens
                        best = (seq_c, cats_c)
                seq, cats_y = best
            else:
                if dlen >= need:
                    lo = a + int(self._rng.integers(0, dlen - need + 1))
                    seq = np.asarray(self.data[lo : lo + need], dtype=np.int64)
                else:
                    seq = np.empty(need, dtype=np.int64)
                    pos = 0
                    if dlen > 1:
                        seq[:dlen] = self.data[a:b]
                        pos = dlen
                    while pos < need:
                        idx2 = self._draw_primary_idx(in_cool=in_cool, use_deck=True)
                        a2 = int(self.offsets[idx2, 0])
                        b2 = int(self.offsets[idx2, 1])
                        dl2 = b2 - a2
                        if dl2 <= 1:
                            continue
                        rem = need - pos
                        if dl2 <= rem:
                            seq[pos : pos + dl2] = self.data[a2:b2]
                            pos += dl2
                        else:
                            seq[pos:need] = self.data[a2 : a2 + rem]
                            pos = need
                cats_y = self.tagger.tag_window(seq, promote_copy=want_copy)[1:]
        else:
            best = None
            best_dens = -1.0
            for _ in range(max(1, k_best)):
                seq_c = self._draw_primary_seq(in_cool=in_cool, use_deck=False)
                cats_c = self.tagger.tag_window(seq_c, promote_copy=want_copy)[1:]
                dens = float(((cats_c == 6) | (cats_c == 7)).mean())
                if dens > best_dens:
                    best_dens = dens
                    best = (seq_c, cats_c)
            seq, cats_y = best

        x = seq[:-1]
        y = seq[1:]
        cats_y_u8 = np.asarray(cats_y, dtype=np.uint8)
        w_y = cat_w[np.minimum(cats_y_u8, len(cat_w) - 1)].copy()
        # Mask cross-document `EOS -> BOS` transitions cleanly
        w_y[x == self.eos_id] = np.float32(0.0)
        return x, y, w_y, cats_y_u8

    def _sample_extra_window(self, k_best: int, cat_w: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if self.pool is None or not self.pool.has_shards():
            return None
        res = self.pool.sample_bin_arrays(self.T + 1, argdense_k=k_best)
        if res is None:
            return None
        ids, cats, elig = res
        x = ids[:-1]
        y = ids[1:]
        cats_y = np.asarray(cats[1:], dtype=np.uint8)
        elig_y = elig[1:]
        w_y = cat_w[np.minimum(cats_y, len(cat_w) - 1)].copy()
        w_y = np.where(elig_y & (x != self.eos_id), w_y, np.float32(0.0))
        return x, y, w_y, cats_y

    def _make_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        with self._lock:
            tf = self._t_frac
        in_cool = tf >= self.cool_start_frac
        use_early = (self.early_cat_w_np is not None) and (tf < self.early_cat_end_frac)
        cat_w = self.early_cat_w_np if use_early else self.cat_w_np
        if (not use_early) and (self.anneal_non_args_min < 1.0) and (tf >= self.anneal_non_args_start):
            span = max(1e-6, 1.0 - self.anneal_non_args_start)
            a_m = 1.0 - (1.0 - self.anneal_non_args_min) * min(1.0, (tf - self.anneal_non_args_start) / span)
            cat_w = cat_w.copy()
            cat_w[:6] *= np.float32(a_m)
        want_copy = self._need_copy_split_early if use_early else self._need_copy_split
        in_argdense = tf < self.argdense_off_frac
        p_k = self.primary_argdense_k if in_argdense else 1
        e_k = self.extra_argdense_k if in_argdense else 1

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
        cs = np.empty((self.B, self.T), dtype=np.uint8)
        for b in range(self.B):
            sample = None
            if p_ex > 0.0 and float(self._rng.random()) < p_ex:
                sample = self._sample_extra_window(e_k, cat_w)
            if sample is None:
                sample = self._sample_primary_window(p_k, in_cool=in_cool, cat_w=cat_w, want_copy=want_copy)
            xs[b], ys[b], ws[b], cs[b] = sample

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
        ct = torch.from_numpy(cs)
        if torch.cuda.is_available():
            xt = xt.pin_memory()
            yt = yt.pin_memory()
            wt = wt.pin_memory()
            cut = cut.pin_memory()
            ct = ct.pin_memory()
        return xt, yt, wt, cut, mx, ct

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
        x, y, w, _cu, _mx, _c = self._q.get()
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
        ids_flat, cu_dev, mx, w_flat, _cats_flat = self.next_inkling_rich(
            device, doc_boundaries_fn=doc_boundaries_fn, group=group
        )
        return ids_flat, cu_dev, mx, w_flat

    def next_inkling_rich(
        self,
        device: torch.device,
        doc_boundaries_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, int]]] = None,
        group=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """Rich drop-in returning `(ids_flat, cu, mx, w_flat, cats_flat)` where `cats_flat` (`uint8` `0..7`)
        feeds exact `is_args = (cats_flat >= 6)` (`AOG-zero`) and category-aware `nonargs_label_smoothing_term`."""
        x, _y, w, cu, mx, c = self._q.get()
        w_ink = w.clone()
        w_ink[:, -1] = 0.0
        if doc_boundaries_fn is not None:
            cu, mx = doc_boundaries_fn(x)
        ids_flat = x.reshape(-1).to(device, non_blocking=True)
        cu_dev = cu.to(device, non_blocking=True)
        w_flat = w_ink.reshape(-1).to(device, non_blocking=True)
        cats_flat = c.reshape(-1).to(device, non_blocking=True)
        self.uniq = compute_global_uniq_bitmap(ids_flat, None, self.vocab_size, group=group)
        return ids_flat, cu_dev, int(mx), w_flat, cats_flat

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
        if self._meta_err_fp is not None:
            try:
                self._meta_err_fp.close()
            except Exception:
                pass
            self._meta_err_fp = None
        if self.streamer is not None:
            self.streamer.stop_and_cleanup()
        if self._own_shm_dir and os.path.isdir(self._own_shm_dir):
            shutil.rmtree(self._own_shm_dir, ignore_errors=True)
            self._own_shm_dir = None


@torch.no_grad()
def _eval_map_obj_and_grad(
    H_local: Optional[torch.Tensor],
    Y_local: Optional[torch.Tensor],
    W: torch.Tensor,
    b0: Optional[torch.Tensor],
    beta: float,
    db: Optional[torch.Tensor],
    Z_cache: Optional[torch.Tensor] = None,
    chunk_size: int = 512,
    want_grad: bool = True,
    want_hbb: bool = False,
    group=None,
) -> Tuple[float, float, Optional[torch.Tensor], float, int]:
    """Evaluate exact distributed data NLL and gradients w.r.t. `(beta, db)` in FP64 with zero autograd."""
    device = W.device
    V = int(W.shape[0])
    n_loc = 0 if (Y_local is None) else int(Y_local.numel())
    use_cuda_mm = (device.type == "cuda") and (Z_cache is None)
    W_t = (W.to(torch.bfloat16).t() if use_cuda_mm else W.float().t()) if Z_cache is None else None
    b0_f = b0.float() if (b0 is not None and Z_cache is None) else None
    db_f = db.float() if (db is not None) else None

    nll_loc = torch.zeros((), dtype=torch.float64, device=device)
    g_beta_loc = torch.zeros((), dtype=torch.float64, device=device)
    h_bb_loc = torch.zeros((), dtype=torch.float64, device=device)
    g_db_loc = torch.zeros(V, dtype=torch.float64, device=device) if (want_grad and db is not None) else None

    if n_loc > 0:
        for c0 in range(0, n_loc, chunk_size):
            c1 = min(n_loc, c0 + chunk_size)
            yc = Y_local[c0:c1]
            if Z_cache is not None:
                zc = Z_cache[c0:c1].float()
            else:
                hc = H_local[c0:c1]
                if use_cuda_mm:
                    zc = torch.mm(hc.to(torch.bfloat16), W_t, out_dtype=torch.float32)
                else:
                    zc = hc.float() @ W_t
                if b0_f is not None:
                    zc.add_(b0_f)

            uc = zc * float(beta)
            if db_f is not None:
                uc.add_(db_f)
            lse = torch.logsumexp(uc, dim=-1)
            u_y = uc.gather(1, yc[:, None])[:, 0]
            nll_loc.add_((lse - u_y).sum(dtype=torch.float64))

            if want_grad or want_hbb:
                probs = torch.softmax(uc, dim=-1)
                ez = (probs * zc).sum(dim=-1)
                z_y = zc.gather(1, yc[:, None])[:, 0]
                if want_grad:
                    g_beta_loc.add_((ez - z_y).sum(dtype=torch.float64))
                    if g_db_loc is not None:
                        g_db_loc.add_(probs.sum(dim=0, dtype=torch.float64))
                        g_db_loc.scatter_add_(0, yc, -torch.ones_like(yc, dtype=torch.float64))
                if want_hbb:
                    ez2 = (probs * (zc * zc)).sum(dim=-1)
                    h_bb_loc.add_((ez2 - ez * ez).clamp(min=0.0).sum(dtype=torch.float64))

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    if g_db_loc is not None:
        buf = torch.empty(V + 4, dtype=torch.float64, device=device)
        buf[0] = nll_loc
        buf[1] = g_beta_loc
        buf[2] = h_bb_loc
        buf[3] = float(n_loc)
        buf[4:] = g_db_loc
        if is_dist:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(buf, src=0, group=group)
        return float(buf[0].item()), float(buf[1].item()), buf[4:], float(buf[2].item()), int(round(float(buf[3].item())))
    else:
        buf = torch.stack([nll_loc, g_beta_loc, h_bb_loc, torch.tensor(float(n_loc), dtype=torch.float64, device=device)])
        if is_dist:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(buf, src=0, group=group)
        return float(buf[0].item()), float(buf[1].item()), None, float(buf[2].item()), int(round(float(buf[3].item())))


@torch.no_grad()
def _maybe_build_logit_cache(
    H_local: Optional[torch.Tensor],
    W: torch.Tensor,
    b0: Optional[torch.Tensor],
    chunk_size: int,
    max_logit_cache_bytes: int,
) -> Optional[torch.Tensor]:
    if H_local is None or H_local.numel() == 0:
        return None
    n_loc = int(H_local.shape[0])
    V = int(W.shape[0])
    if (n_loc * V * 4) > int(max_logit_cache_bytes):
        return None
    device = W.device
    use_cuda_mm = (device.type == "cuda")
    W_t = W.to(torch.bfloat16).t() if use_cuda_mm else W.float().t()
    b0_f = b0.float() if (b0 is not None) else None
    Z_cache = torch.empty((n_loc, V), dtype=torch.float32, device=device)
    for c0 in range(0, n_loc, chunk_size):
        c1 = min(n_loc, c0 + chunk_size)
        hc = H_local[c0:c1]
        zc = torch.mm(hc.to(torch.bfloat16), W_t, out_dtype=torch.float32) if use_cuda_mm else (hc.float() @ W_t)
        if b0_f is not None:
            zc.add_(b0_f)
        Z_cache[c0:c1] = zc
    return Z_cache


@torch.no_grad()
def solve_distributed_map_tau_bias(
    H_local: Optional[torch.Tensor],
    Y_local: Optional[torch.Tensor],
    W: torch.Tensor,
    b0: Optional[torch.Tensor] = None,
    mu: Optional[float] = 2.0,
    beta_bounds: Tuple[float, float] = (0.50, 1.50),
    max_iter: int = 25,
    history_size: int = 10,
    chunk_size: int = 512,
    max_logit_cache_bytes: int = 384 * 1024 * 1024,
    Z_cache: Optional[torch.Tensor] = None,
    group=None,
) -> Tuple[float, Optional[torch.Tensor]]:
    """Solve exact globally convex distributed MAP calibration (Round-18 `J8`):
        min_{beta in beta_bounds, db in R^V} sum_t CE(beta * z_t + db, y_t) + 0.5 * mu * ||db||_2^2
    where `z_t = h_t @ W^T + b0`. If `mu is None` or `not math.isfinite(mu)`, solves 1D convex `inv_tau` only.

    Uses zero-autograd chunked exact FP64 gradients + preconditioned two-loop L-BFGS with Armijo backtracking,
    requiring only ONE `(V + 4,)` FP64 all_reduce per evaluation and producing bit-identical `(beta, db)` on all ranks.
    """
    device = W.device
    V = int(W.shape[0])
    b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])
    fit_bias = (mu is not None) and math.isfinite(float(mu)) and (float(mu) > 0.0)
    mu_f = float(mu) if fit_bias else 0.0

    # Optional local logit cache when small enough (makes every L-BFGS step < 2 ms on H100)
    if Z_cache is None:
        Z_cache = _maybe_build_logit_cache(H_local, W, b0, chunk_size, max_logit_cache_bytes)

    if not fit_bias:
        # Exact 1D damped Newton for convex CE(beta * z_t, y_t)
        beta = 1.0
        for _ in range(max_iter):
            f0, gb, _, hbb, n_tot = _eval_map_obj_and_grad(
                H_local, Y_local, W, b0, beta, None, Z_cache=Z_cache,
                chunk_size=chunk_size, want_grad=True, want_hbb=True, group=group,
            )
            if n_tot <= 0 or abs(gb) < 1e-6 * max(1.0, float(n_tot)):
                break
            step = -gb / max(1e-6, hbb)
            step = max(-0.35, min(0.35, step))
            alpha = 1.0
            accepted = False
            for _ls in range(8):
                cand = max(b_lo, min(b_hi, beta + alpha * step))
                if abs(cand - beta) < 1e-9:
                    break
                f1, _, _, _, _ = _eval_map_obj_and_grad(
                    H_local, Y_local, W, b0, cand, None, Z_cache=Z_cache,
                    chunk_size=chunk_size, want_grad=False, want_hbb=False, group=group,
                )
                if f1 <= f0 + 1e-4 * gb * (cand - beta):
                    beta = cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
            bt = torch.tensor([beta], dtype=torch.float64, device=device)
            dist.broadcast(bt, src=0, group=group)
            beta = float(bt.item())
        return float(max(b_lo, min(b_hi, beta))), None

    # Joint convex MAP `(beta, db)` via preconditioned two-loop L-BFGS in FP64
    db = torch.zeros(V, dtype=torch.float64, device=device)
    beta = 1.0
    f0, gb0, gdb0, hbb0, n_tot = _eval_map_obj_and_grad(
        H_local, Y_local, W, b0, beta, db, Z_cache=Z_cache,
        chunk_size=chunk_size, want_grad=True, want_hbb=True, group=group,
    )
    if n_tot <= 0:
        return 1.0, torch.zeros(V, dtype=torch.float32, device=device)

    # Rescale beta coordinate `beta = 1.0 + s_beta * theta_0` so curvature of theta_0 matches mu
    s_beta = math.sqrt(mu_f / max(mu_f, hbb0, 1.0))
    theta0 = 0.0
    x = torch.empty(V + 1, dtype=torch.float64, device=device)
    x[0] = theta0
    x[1:] = db

    def _f_and_g(xv: torch.Tensor) -> Tuple[float, torch.Tensor]:
        bt = max(b_lo, min(b_hi, 1.0 + s_beta * float(xv[0].item())))
        dbv = xv[1:]
        fd, gb, gdb, _, _ = _eval_map_obj_and_grad(
            H_local, Y_local, W, b0, bt, dbv, Z_cache=Z_cache,
            chunk_size=chunk_size, want_grad=True, want_hbb=False, group=group,
        )
        f_tot = fd + 0.5 * mu_f * float((dbv * dbv).sum().item())
        g = torch.empty(V + 1, dtype=torch.float64, device=device)
        g[0] = s_beta * gb
        g[1:] = gdb + mu_f * dbv
        return f_tot, g

    f_cur = f0 + 0.5 * mu_f * float((db * db).sum().item())
    g_cur = torch.empty(V + 1, dtype=torch.float64, device=device)
    g_cur[0] = s_beta * gb0
    g_cur[1:] = gdb0 + mu_f * db

    s_hist = []
    y_hist = []
    rho_hist = []
    h0_scale = 1.0 / max(mu_f, 1.0)
    tol = 1e-4 * math.sqrt(float(max(1, n_tot)))

    for _it in range(max_iter):
        gnorm = float(torch.linalg.vector_norm(g_cur).item())
        if gnorm < tol:
            break
        q = g_cur.clone()
        alphas = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_k = rho_k * float(torch.dot(s_k, q).item())
            alphas.append(a_k)
            q.add_(y_k, alpha=-a_k)
        r = q * h0_scale
        for s_k, y_k, rho_k, a_k in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b_k = rho_k * float(torch.dot(y_k, r).item())
            r.add_(s_k, alpha=(a_k - b_k))
        d = -r

        # Ensure descent direction
        dg = float(torch.dot(d, g_cur).item())
        if dg >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d = -g_cur * h0_scale
            dg = float(torch.dot(d, g_cur).item())
            if dg >= 0.0:
                break

        # Armijo backtracking with box projection on beta
        step_a = 1.0
        accepted = False
        for _ls in range(10):
            x_new = x + step_a * d
            bt_clamped = max(b_lo, min(b_hi, 1.0 + s_beta * float(x_new[0].item())))
            x_new[0] = (bt_clamped - 1.0) / s_beta
            f_new, g_new = _f_and_g(x_new)
            if f_new <= f_cur + 1e-4 * float(torch.dot(g_cur, x_new - x).item()):
                s_k = x_new - x
                y_k = g_new - g_cur
                sy = float(torch.dot(s_k, y_k).item())
                yy = float(torch.dot(y_k, y_k).item())
                if sy > 1e-12 and yy > 1e-18:
                    if len(s_hist) >= history_size:
                        s_hist.pop(0)
                        y_hist.pop(0)
                        rho_hist.pop(0)
                    s_hist.append(s_k)
                    y_hist.append(y_k)
                    rho_hist.append(1.0 / sy)
                    h0_scale = sy / yy
                x, f_cur, g_cur = x_new, f_new, g_new
                accepted = True
                break
            step_a *= 0.5
        if not accepted:
            break

    beta_out = float(max(b_lo, min(b_hi, 1.0 + s_beta * float(x[0].item()))))
    db_out = x[1:]
    db_out = (db_out - db_out.mean()).clamp(-4.0, 4.0).to(dtype=torch.float32)

    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        bt = torch.tensor([beta_out], dtype=torch.float32, device=device)
        dist.broadcast(bt, src=0, group=group)
        dist.broadcast(db_out, src=0, group=group)
        beta_out = float(bt.item())
    return beta_out, db_out


@torch.no_grad()
def calibrate_head_map_cv(
    H_A: Optional[torch.Tensor],
    Y_A: Optional[torch.Tensor],
    bytes_A_local: int,
    H_B: Optional[torch.Tensor],
    Y_B: Optional[torch.Tensor],
    bytes_B_local: int,
    W: torch.Tensor,
    b0: Optional[torch.Tensor] = None,
    mu_grid: Sequence[Optional[float]] = (None, 1.0, 2.0, 5.0, 15.0, 50.0),
    beta_bounds: Tuple[float, float] = (0.50, 1.50),
    min_gain_tau: float = 2e-5,
    min_gain_db: float = 5e-5,
    min_total_bytes: int = 2048,
    max_iter: int = 25,
    chunk_size: int = 512,
    group=None,
) -> Tuple[float, Optional[torch.Tensor], dict]:
    """Zero-leakage 2-fold repo-disjoint CV selection + full refit of Round-18 `J8` MAP `(beta*, db*)`.

    Fits each candidate `mu` in `mu_grid` on fold A -> scores on fold B, and on fold B -> scores on fold A.
    Always includes `(beta=1.0, db=None)` identity and `mu=None` (`inv_tau`-only) as strict safety gates:
    only enables `db` when 2-fold CV strictly beats `inv_tau`-only by `>= min_gain_db`, and only enables
    `beta != 1` when 2-fold CV strictly beats identity by `>= min_gain_tau`. Refits on `A + B` at `mu*`.
    """
    t0 = time.perf_counter()
    device = W.device
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    b_t = torch.tensor([float(bytes_A_local), float(bytes_B_local)], dtype=torch.float64, device=device)
    if is_dist:
        dist.all_reduce(b_t, op=dist.ReduceOp.SUM, group=group)
        dist.broadcast(b_t, src=0, group=group)
    tot_bytes = int(round(float((b_t[0] + b_t[1]).item())))
    if tot_bytes <= 0:
        return 1.0, None, {"active": False, "reason": "zero_bytes"}

    scale_bpb = 1.0 / (math.log(2.0) * float(tot_bytes))
    Z_A = _maybe_build_logit_cache(H_A, W, b0, chunk_size, 192 * 1024 * 1024)
    Z_B = _maybe_build_logit_cache(H_B, W, b0, chunk_size, 192 * 1024 * 1024)

    # Identity `(beta=1.0, db=None)` exact baseline
    nll_id_A, _, _, _, nA = _eval_map_obj_and_grad(
        H_A, Y_A, W, b0, 1.0, None, Z_cache=Z_A, chunk_size=chunk_size, want_grad=False, group=group
    )
    nll_id_B, _, _, _, nB = _eval_map_obj_and_grad(
        H_B, Y_B, W, b0, 1.0, None, Z_cache=Z_B, chunk_size=chunk_size, want_grad=False, group=group
    )
    if nA < 64 or nB < 64:
        return 1.0, None, {"active": False, "reason": "too_few_arg_toks", "nA": nA, "nB": nB, "bytes": tot_bytes}

    id_cv_bpb = (nll_id_A + nll_id_B) * scale_bpb
    cand_cv = {"id": round(id_cv_bpb, 6)}
    tau_only_bpb = id_cv_bpb
    best_mu = None
    best_bpb = id_cv_bpb
    tau_only_found = False

    for mu in mu_grid:
        tag = "tau_only" if (mu is None or not math.isfinite(float(mu))) else f"mu_{float(mu):g}"
        beta_A, db_A = solve_distributed_map_tau_bias(
            H_A, Y_A, W, b0, mu=mu, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_A, group=group,
        )
        beta_B, db_B = solve_distributed_map_tau_bias(
            H_B, Y_B, W, b0, mu=mu, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_B, group=group,
        )
        nll_on_B, _, _, _, _ = _eval_map_obj_and_grad(
            H_B, Y_B, W, b0, beta_A, db_A, Z_cache=Z_B, chunk_size=chunk_size, want_grad=False, group=group
        )
        nll_on_A, _, _, _, _ = _eval_map_obj_and_grad(
            H_A, Y_A, W, b0, beta_B, db_B, Z_cache=Z_A, chunk_size=chunk_size, want_grad=False, group=group
        )
        cv_bpb = (nll_on_A + nll_on_B) * scale_bpb
        cand_cv[tag] = round(cv_bpb, 6)
        if tag == "tau_only":
            tau_only_bpb = cv_bpb
            tau_only_found = True
        if cv_bpb < best_bpb:
            best_bpb = cv_bpb
            best_mu = mu

    # Combine local fold A + fold B tensors for full refit
    H_all = None
    Y_all = None
    Z_all = None
    parts_H = [t for t in (H_A, H_B) if (t is not None and t.numel() > 0)]
    parts_Y = [t for t in (Y_A, Y_B) if (t is not None and t.numel() > 0)]
    if parts_H and parts_Y:
        H_all = torch.cat(parts_H, dim=0)
        Y_all = torch.cat(parts_Y, dim=0)
        if Z_A is not None and Z_B is not None:
            Z_all = torch.cat([Z_A, Z_B], dim=0)
        elif Z_A is not None and (H_B is None or H_B.numel() == 0):
            Z_all = Z_A
        elif Z_B is not None and (H_A is None or H_A.numel() == 0):
            Z_all = Z_B

    info = {
        "active_tau": False,
        "active_db": False,
        "nA": nA,
        "nB": nB,
        "bytes": tot_bytes,
        "id_cv_bpb": round(id_cv_bpb, 6),
        "tau_cv_bpb": round(tau_only_bpb, 6),
        "best_cv_bpb": round(best_bpb, 6),
        "delta_vs_id": round(best_bpb - id_cv_bpb, 6),
        "delta_vs_tau": round(best_bpb - tau_only_bpb, 6),
        "chosen_mu": None,
        "cv_cands": cand_cv,
    }

    if tot_bytes < int(min_total_bytes):
        info["eval_s"] = round(time.perf_counter() - t0, 2)
        return 1.0, None, info

    # Gate 1: does MAP `(beta, db)` beat `tau_only` by >= min_gain_db AND beat identity by >= min_gain_db?
    want_db = (
        best_mu is not None
        and math.isfinite(float(best_mu))
        and best_bpb < min(id_cv_bpb, tau_only_bpb) - float(min_gain_db)
    )
    if want_db:
        beta_full, db_full = solve_distributed_map_tau_bias(
            H_all, Y_all, W, b0, mu=best_mu, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_all, group=group,
        )
        info["active_tau"] = True
        info["active_db"] = True
        info["chosen_mu"] = float(best_mu)
        info["beta_full"] = round(beta_full, 5)
        info["db_l2"] = round(float(torch.linalg.vector_norm(db_full).item()), 4)
        info["eval_s"] = round(time.perf_counter() - t0, 2)
        return beta_full, db_full, info

    # Gate 2: otherwise check `tau_only` against identity
    if tau_only_found and tau_only_bpb < id_cv_bpb - float(min_gain_tau):
        beta_full, _ = solve_distributed_map_tau_bias(
            H_all, Y_all, W, b0, mu=None, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_all, group=group,
        )
        info["active_tau"] = True
        info["chosen_mu"] = "tau_only"
        info["beta_full"] = round(beta_full, 5)
        info["eval_s"] = round(time.perf_counter() - t0, 2)
        return beta_full, None, info

    info["eval_s"] = round(time.perf_counter() - t0, 2)
    return 1.0, None, info


def nonargs_label_smoothing_term(
    h: torch.Tensor,
    W: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    is_args: Optional[torch.Tensor] = None,
    eps_nonargs: float = 0.30,
    head_bias: Optional[torch.Tensor] = None,
    denom: Optional[torch.Tensor] = None,
    min_denom: float = 1.0,
    cats: Optional[torch.Tensor] = None,
    ls_cat_weights: Optional[Sequence[float]] = None,
    args_only_hb_grad: bool = True,
) -> torch.Tensor:
    """Exact O(N*D) zero-materialization additive loss term for Round-19–27 non-args label smoothing.

    Algebraic identity:
      (1 - eps_t) * CE(z_t, y_t) + eps_t * (-mean_v log softmax(z_t)_v) == CE(z_t, y_t) + eps_t * (z_{t,y_t} - mean_v z_t)
    where z_t = h_t @ W.T + b, so z_{t,y} - mean_v z_t = <h_t, W_{y_t} - W_bar> + (b_{y_t} - b_bar).

    Supports BOTH:
      - Category-aware smoothing (Round-27 `T3_split_ls_45_20` champion): pass `cats` (`0..7`) +
        `ls_cat_weights=T3_SPLIT_LS_WEIGHTS` (`0.45` ctx `cat 0..2`, `0.20` asst `cat 3..5`, `0.0` args `cat 6..7`).
      - Uniform non-args smoothing (`S7_stack_aog0_ls30`): pass `is_args` + scalar `eps_nonargs=0.30`.

    When `args_only_hb_grad=True` (Round-23/26b `AOG-zero`), `head_bias` is detached inside this non-arg
    term so non-arg label smoothing contributes ZERO gradient to `head_bias`.
    Composes directly with stock `ChunkedCE` (zero `N x V` allocation, zero `[V, D]` FP32 weight copy).
    """
    if h.numel() == 0:
        return h.new_zeros((), dtype=torch.float32)
    h2 = h.reshape(-1, h.shape[-1]).float()
    tgt1 = tgt.reshape(-1).long()
    w1 = w.reshape(-1).float()
    if cats is not None:
        lut_vals = ls_cat_weights if ls_cat_weights is not None else DEFAULT_LS_WEIGHTS
        lut_t = torch.tensor(lut_vals, dtype=torch.float32, device=h.device)
        c1 = cats.reshape(-1).long().clamp(0, len(lut_vals) - 1)
        eps_vec = lut_t.index_select(0, c1)
        we = w1 * eps_vec
    else:
        eps = float(eps_nonargs)
        if eps <= 0.0:
            return h.new_zeros((), dtype=torch.float32)
        if is_args is None:
            raise ValueError("Provide either `cats` or `is_args` to nonargs_label_smoothing_term")
        if is_args.dtype == torch.bool:
            nonarg = (~is_args.reshape(-1)).float()
        else:
            nonarg = (1.0 - is_args.reshape(-1).float()).clamp(min=0.0)
        we = w1 * nonarg * eps
    d = denom.float().clamp(min=float(min_denom)) if denom is not None else w1.sum().clamp(min=float(min_denom))
    W_bar = W.mean(dim=0, dtype=torch.float32)
    W_y = W.index_select(0, tgt1).float()
    z_diff = (h2 * (W_y - W_bar)).sum(dim=-1)
    if head_bias is not None:
        b_f = (head_bias.detach() if args_only_hb_grad else head_bias).float()
        z_diff = z_diff + (b_f.index_select(0, tgt1) - b_f.mean())
    return (we * z_diff).sum() / d


