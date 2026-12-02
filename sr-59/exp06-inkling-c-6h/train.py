"""Group C Pure-Trunk Scaled Inkling-2-Mini Trainer (`exp05_inkling_c`).

Combines:
  - Group A: Pure-trunk Inkling-2-Mini looped 5:1 sliding/full decoder + k=4 short convs + dynamic `eos_id`
    (ZERO pointer / copy-mixer / TTT modules per Rule 1).
  - Compile-away `SurfaceEmbedding` (`lexical.py`, sr-51/layout-surface@1ab97d7) folded algebraically before SWA/save.
  - Group B anti-memorization (sr-34 #3393412):
      * Broad-data plateau (`plat_tier_a_frac=1.0, plat_res0_rel=0.55, plat_dup_rel=0.45, plat_one_win=0`)
        with per-epoch window-offset jitter on `>T` sessions.
      * Cooldown shift to resolved-aligned data (`cool_tier_a_frac=0.88, cool_res0_rel=0.22, cool_dup_rel=0.25`)
        while preserving healthy context loss (`anneal_min=0.45`).
      * Cooldown-annealed regularization (`emb_drop=0.04, mlp_drop=0.05, head_drop=0.04, loop_drop_path=0.04`,
        `wd_emb=0.05` on `embed.weight`).
      * Disjoint 32-doc unseen-repo `val_res1` vs matched seen `train_res1` memorization-gap diagnostics.
      * Dual-window Frobenius-sphere SWA (`{w10, w05} x {linear, sphere}`) strictly gated on `val_res1`.
  - Group D fast Hopper SM90 execution:
      * Pre-CUDA 64-worker fused `CopyTikTok` fit + retok + 9-cat tagging + async metadata scan.
      * Zero-one-hot `StreamingChunkedCE` (< 0.5 GB VRAM vs 4.3 GB).
      * Single FP32 cuBLAS GEMM `d_rel_proj_w` + per-layer `bmm` cross-pass messages (`32x` less VRAM on 24L).
      * Owner-sharded ZeRO-1 `ShardedMuonH` + `AdamH` + `AdamW(wd_emb)`.
      * Constant `N_per_gpu = 32,768` (`2x16K -> 1x32K`) for zero `torch.compile` recompiles.
"""
import os
import time

T_WALL_START = time.perf_counter()

# Per-rank isolated JIT caches BEFORE importing torch/triton to avoid cross-rank lock contention
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
for _jk, _jsub in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
):
    _jbase = os.environ.get(_jk)
    _jdir = f"{_jbase}_r{_local_rank_env}" if _jbase else f"{_jit_root}/{_jsub}"
    os.makedirs(_jdir, exist_ok=True)
    os.environ[_jk] = _jdir
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
import shutil
import sys
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

try:
    from nanotb import clock
    _HAS_CLOCK = True
except Exception:
    clock = None
    _HAS_CLOCK = False

import extra_streamer as ES
import lexical
import model as M
import optim_muonh as OM
import tok_utils as TU

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)

    # Architecture (defaults = [C][6h] Official-Depth 24L Inkling-2-Mini: 6+3*12+6=48 visits, 367M phys / 600M log)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--loop_start", type=int, default=6)
    ap.add_argument("--loop_end", type=int, default=18)
    ap.add_argument("--loop_num_passes", type=int, default=3)
    ap.add_argument("--attn_res_block", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=2688)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--checkpoint_loop", type=int, default=1)
    ap.add_argument("--checkpoint_ends", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)

    # Tokenizer & pre-CUDA setup
    ap.add_argument("--custom_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=1500)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=76.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--pre_cuda_workers", type=int, default=64)
    ap.add_argument("--retok_max_s", type=float, default=600.0)
    ap.add_argument("--retok_max_docs", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    ap.add_argument("--holdout_docs", type=int, default=32)

    # Constant N_per_gpu curriculum (2x16K -> 1x32K)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--n_per_gpu", type=int, default=32768)
    ap.add_argument("--stage1_frac", type=float, default=0.35)
    ap.add_argument("--grad_accum", type=int, default=1)

    # Group B multi-epoch anti-memorization data selection (TM-SARS) & regularization (~4-5 epochs in 6h)
    ap.add_argument("--repo_alpha", type=float, default=0.25)
    ap.add_argument("--plat_tier_a_frac", type=float, default=1.00)
    ap.add_argument("--plat_res0_rel", type=float, default=0.85)
    ap.add_argument("--plat_dup_rel", type=float, default=0.35)
    ap.add_argument("--plat_one_win", type=int, default=0)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.80)
    ap.add_argument("--cool_res0_rel", type=float, default=0.30)
    ap.add_argument("--cool_dup_rel", type=float, default=0.25)
    ap.add_argument("--cool_one_win", type=int, default=0)
    ap.add_argument("--cooldown_start", type=float, default=0.55)
    ap.add_argument("--window_jitter", type=int, default=1)
    ap.add_argument("--emb_drop", type=float, default=0.04)
    ap.add_argument("--mlp_drop", type=float, default=0.05)
    ap.add_argument("--head_drop", type=float, default=0.04)
    ap.add_argument("--loop_drop_path", type=float, default=0.04)
    ap.add_argument("--wd_emb", type=float, default=0.0)
    # Row-Masked Directed +1 Positive-PMI SVD Lexical Init + Horizon-Invariant Triple Contracting Frobenius Ball
    # (Wave-2 / Wave-2b S1_wd0 winner: fbt=0.85, fbh=0.80, fbe=0.85, wd_emb=0.0, cool=0.55)
    ap.add_argument("--pmi_rank", type=int, default=128)
    ap.add_argument("--pmi_max_toks", type=int, default=8000000)
    ap.add_argument("--fball_final_scale", type=float, default=0.85)
    ap.add_argument("--fball_head_scale", type=float, default=0.80)
    ap.add_argument("--fball_emb_scale", type=float, default=0.85)

    # 9-category role loss weighting (healthy context floor anneal_min=0.45)
    # Categories: 0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src
    ap.add_argument("--w_args_synth", type=float, default=1.00)
    ap.add_argument("--w_args_copy", type=float, default=0.75)
    ap.add_argument("--w_tc_shell", type=float, default=0.55)
    ap.add_argument("--w_reply", type=float, default=0.45)
    ap.add_argument("--w_copy_src", type=float, default=0.35)
    ap.add_argument("--w_ctx_base", type=float, default=0.22)
    ap.add_argument("--anneal_min", type=float, default=0.45)
    ap.add_argument("--mtp_weight", type=float, default=0.15)
    # Optional Copy-Safe Reverse-KL Confidence Penalty (skips cat==7 args_copy) + context blanking:
    # Default OFF (0.0) when LR-Integral Contracting FBall + PMI SVD Init are active (verified across
    # sr-57 #1ef4f49 and sr-59 2-seed /data/train ablation: 16/16 unseen repo-seed wins, -0.08890 BPB, faster CE).
    ap.add_argument("--conf_beta", type=float, default=0.0)
    ap.add_argument("--ctx_blank_p", type=float, default=0.0)
    # Group D (sr-71/d-inkling-attnres@79121b0): fused Triton Block AttnRes (sm_90 spill-free, saves 25-50 GiB VRAM)
    ap.add_argument("--use_fused_attnres", type=int, default=1)

    # Optimizer & schedule (MuonH + AdamH + AdamW; calibrated to 24L 48-visit sphere dynamics)
    ap.add_argument("--lr", type=float, default=0.012)
    ap.add_argument("--adam_lr", type=float, default=0.0048)
    ap.add_argument("--warmup_steps", type=int, default=60)
    ap.add_argument("--min_lr_ratio", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.95)
    ap.add_argument("--beta1", type=float, default=0.90)
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--ce_chunk", type=int, default=8192)

    # Budget, SWA, diagnostics, compile
    ap.add_argument("--budget_s", type=float, default=0.0)
    ap.add_argument("--scoring_margin_s", type=float, default=460.0)
    ap.add_argument("--swa_snaps", type=int, default=16)
    ap.add_argument("--swa_start_frac", type=float, default=0.76)
    ap.add_argument("--pema_updates", type=int, default=32)
    ap.add_argument("--probe_every_frac", type=float, default=0.25)
    ap.add_argument("--probe_max_wins", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=20)

    # Pure-static K=2 Heterogeneous Wide+Deep Ensemble (Deep24L48v_D1024 + Wide12L24v_D1536, 1.019x iso-FLOP)
    ap.add_argument("--k2", type=int, default=1)
    ap.add_argument("--k2_frac0", type=float, default=0.50)
    ap.add_argument("--k2_wide_layers", type=int, default=12)
    ap.add_argument("--k2_wide_loop_start", type=int, default=3)
    ap.add_argument("--k2_wide_loop_end", type=int, default=9)
    ap.add_argument("--k2_wide_loop_num_passes", type=int, default=3)
    ap.add_argument("--k2_wide_attn_res_block", type=int, default=3)
    ap.add_argument("--k2_wide_hidden", type=int, default=1536)
    ap.add_argument("--k2_wide_inter", type=int, default=4096)
    ap.add_argument("--k2_wide_heads", type=int, default=24)
    ap.add_argument("--k2_wide_kv_heads", type=int, default=6)
    ap.add_argument("--k2_wide_loop_gate_rank", type=int, default=48)
    ap.add_argument("--k2_wide_lr_scale", type=float, default=0.88)
    ap.add_argument("--k2_beta_geo_gate", type=float, default=1e-4)

    # Zero-Idle Async Tiered Curated `/data/train/extra/` Streamer (Tier-A `a` + Tier-B `b3,b4,b1` + normalized `c8,c12,c11`)
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_enable_b", type=int, default=1)
    ap.add_argument("--extra_enable_c", type=int, default=1)
    ap.add_argument("--extra_workers", type=int, default=4)
    ap.add_argument("--extra_shard_toks", type=int, default=16_000_000)
    ap.add_argument("--extra_max_toks_a", type=int, default=1_200_000_000)
    ap.add_argument("--extra_max_toks_b_each", type=int, default=950_000_000)
    ap.add_argument("--extra_mix_a_plat", type=float, default=0.30)
    ap.add_argument("--extra_mix_b_plat", type=float, default=0.30)
    ap.add_argument("--extra_mix_a_cool", type=float, default=0.35)
    ap.add_argument("--extra_mix_b_cool", type=float, default=0.0)
    ap.add_argument("--extra_b_anneal_frac", type=float, default=0.35)
    return ap.parse_args()


# ------------------------------------------------------------------ Group D zero-one-hot StreamingChunkedCE
def _streaming_ce_chunk(h_c, W_dt, tgt_c, w_c, inv_n):
    """Exact cross-entropy + gradient for one chunk WITHOUT allocating a one-hot `[C, V]` tensor."""
    logits = (h_c @ W_dt.t()).float()
    lse = torch.logsumexp(logits, dim=-1)
    tl = logits.gather(1, tgt_c[:, None]).squeeze(1)
    loss_c = ((lse - tl) * w_c).sum()
    p = torch.exp(logits - lse[:, None])
    neg1 = torch.full((tgt_c.shape[0], 1), -1.0, dtype=p.dtype, device=p.device)
    p.scatter_add_(1, tgt_c[:, None], neg1)
    g_c = (p * (w_c * inv_n)[:, None]).to(h_c.dtype)
    return loss_c, g_c


def _streaming_ce_conf_chunk(h_c, W_dt, tgt_c, w_c, cat_c, inv_n, conf_beta_t):
    """Exact CE + Copy-Safe Reverse-KL Confidence Penalty (`-beta * H(p)`, skipping `cat == 7` args_copy).
    `conf_beta_t` is a 0-D float32 tensor so torch.compile never recompiles during cooldown annealing.
    """
    logits = (h_c @ W_dt.t()).float()
    lse = torch.logsumexp(logits, dim=-1)
    tl = logits.gather(1, tgt_c[:, None]).squeeze(1)
    loss_c = ((lse - tl) * w_c).sum()
    logp = logits - lse[:, None]
    p = torch.exp(logp)
    ent = -(p * logp).sum(dim=-1)
    beta_tok = conf_beta_t * (cat_c != 7).float()
    g = p * (1.0 + beta_tok[:, None] * (logp + ent[:, None]))
    neg1 = torch.full((tgt_c.shape[0], 1), -1.0, dtype=g.dtype, device=g.device)
    g.scatter_add_(1, tgt_c[:, None], neg1)
    g_c = (g * (w_c * inv_n)[:, None]).to(h_c.dtype)
    return loss_c, g_c


_streaming_ce_chunk_c = _streaming_ce_chunk
_streaming_ce_conf_chunk_c = _streaming_ce_conf_chunk


class StreamingChunkedCE(torch.autograd.Function):
    """Memory-optimal chunked LM-head CE (< 0.5 GB peak VRAM vs 4.3 GB) with exact FP32 `gW` accumulation."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk: int, gW_out, accum_gW: bool, conf_beta: float = 0.0, tgt_cat=None):
        dt = h.dtype
        W_dt = W32.to(dt)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        use_conf = conf_beta > 0.0
        f = _streaming_ce_conf_chunk_c if use_conf else _streaming_ce_chunk_c
        conf_beta_t = torch.tensor(float(conf_beta), dtype=torch.float32, device=h.device) if use_conf else None
        N, D = h.shape
        gh = torch.empty((N, D), dtype=dt, device=h.device)
        gW_acc = torch.zeros_like(W32, dtype=torch.float32) if gW_out is not None else None
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            h_c = h[i:j]
            if use_conf:
                cat_c = tgt_cat[i:j] if tgt_cat is not None else torch.zeros((j - i,), dtype=torch.uint8, device=h.device)
                loss_c, g_c = f(h_c, W_dt, tgt[i:j], w[i:j], cat_c, inv_n, conf_beta_t)
            else:
                loss_c, g_c = f(h_c, W_dt, tgt[i:j], w[i:j], inv_n)
            loss = loss + loss_c
            if gW_acc is not None:
                gW_acc.add_((g_c.t() @ h_c).float())
            gh[i:j] = g_c @ W_dt
        if gW_out is not None:
            if accum_gW:
                gW_out.add_(gW_acc.to(gW_out.dtype))
            else:
                gW_out.copy_(gW_acc.to(gW_out.dtype))
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None, None, None


class MTP2Head(nn.Module):
    """Detached training-only 2-step-ahead Multi-Token Prediction head (NOT saved in `model.pt`, 0ms eval cost)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.h_norm = nn.Parameter(torch.ones(hidden))
        self.e_norm = nn.Parameter(torch.ones(hidden))
        self.proj1 = nn.Linear(2 * hidden, hidden, bias=False)
        self.proj2 = nn.Linear(hidden, hidden, bias=False)
        nn.init.normal_(self.proj1.weight, std=1.0 / math.sqrt(2 * hidden))
        nn.init.zeros_(self.proj2.weight)

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        dt = h.dtype
        hn = M.rms_norm(h, self.h_norm, self.eps).to(dt)
        en = M.rms_norm(next_emb.to(dt), self.e_norm, self.eps).to(dt)
        x = torch.cat([hn, en], dim=-1)
        x = F.silu(F.linear(x, self.proj1.weight.to(dt)))
        return (h.float() + F.linear(x, self.proj2.weight.to(dt)).float()).to(dt)


# ------------------------------------------------------------------ Dual-Regime Packed Streamer (Constant N_per_gpu)
class DualRegimeLoader:
    """Deterministic multi-epoch packed bin loader with:
      - Constant `N_per_gpu` tokens per step across Stage 1 (`2x T/2`) and Stage 2 (`1x T`),
      - Broad-data plateau -> resolved-aligned cooldown switch,
      - Per-epoch window-offset jitter on `>T` sessions.
    """

    def __init__(
        self,
        toks,
        cats,
        offs: np.ndarray,
        sess_hashes: np.ndarray,
        p_inc_plat: np.ndarray,
        p_inc_cool: np.ndarray,
        repo_ids: np.ndarray,
        holdout_set: set,
        eos_id: int,
        bos_id: int,
        n_per_gpu: int,
        rank: int,
        world: int,
        seed: int,
        plat_one_win: bool = False,
        cool_one_win: bool = False,
        window_jitter: bool = True,
        extra_shards: dict | None = None,
        extra_mix_a_plat: float = 0.30,
        extra_mix_b_plat: float = 0.30,
        extra_mix_a_cool: float = 0.35,
        extra_mix_b_cool: float = 0.0,
        extra_b_anneal_frac: float = 0.35,
    ):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.sess_hashes = sess_hashes
        self.eos_id = int(eos_id)
        self.bos_id = int(bos_id)
        self.n_per_gpu = int(n_per_gpu)
        self.rank = int(rank)
        self.world = int(world)
        self.seed = int(seed)
        self.plat_one_win = bool(plat_one_win)
        self.cool_one_win = bool(cool_one_win)
        self.window_jitter = bool(window_jitter)
        self.extra_shards = extra_shards if extra_shards is not None else {"a": [], "b": []}
        self.extra_mix_a_plat = float(extra_mix_a_plat)
        self.extra_mix_b_plat = float(extra_mix_b_plat)
        self.extra_mix_a_cool = float(extra_mix_a_cool)
        self.extra_mix_b_cool = float(extra_mix_b_cool)
        self.extra_b_anneal_frac = max(1e-3, float(extra_b_anneal_frac))
        self.extra_rng = np.random.default_rng((self.seed, self.rank, 20261202))
        self.extra_bins_used = {"a": 0, "b": 0, "primary": 0}

        self.resampler_plat = TU.GoldenEpochResampler(p_inc_plat, repo_ids, holdout_set, seed=seed)
        self.resampler_cool = TU.GoldenEpochResampler(p_inc_cool, repo_ids, holdout_set, seed=seed + 999)

        self.cur_T = None
        self.cur_regime = None
        self.epoch = 0
        self.bins = []
        self.ptr = 0
        self.total_epochs_completed = 0

    def update_resamplers(self, p_inc_plat: np.ndarray, p_inc_cool: np.ndarray, repo_ids: np.ndarray, holdout_set: set):
        """Hot-swap TM-SARS resamplers once background AsyncMetadataScanner completes (0s GPU stall)."""
        self.resampler_plat = TU.GoldenEpochResampler(p_inc_plat, repo_ids, holdout_set, seed=self.seed)
        self.resampler_cool = TU.GoldenEpochResampler(p_inc_cool, repo_ids, holdout_set, seed=self.seed + 999)
        self.bins = []
        self.ptr = 0

    def _rebuild_epoch(self, win_T: int, regime: str, epoch: int):
        resampler = self.resampler_cool if regime == "cool" else self.resampler_plat
        one_win = self.cool_one_win if regime == "cool" else self.plat_one_win
        keep = resampler.sample_mask(epoch)
        idxs = np.flatnonzero(keep)
        if len(idxs) == 0:
            idxs = np.arange(len(self.offs), dtype=np.int64)
        bins = TU.build_eval_aligned_bins(
            self.offs,
            T=win_T,
            sess_indices=idxs,
            one_win_per_sess=one_win,
            sess_hashes=self.sess_hashes,
            ctx_warmup=min(4096, max(1, win_T // 8)),
            epoch=epoch,
            window_jitter=self.window_jitter,
        )
        rng = np.random.default_rng((self.seed, 10007 * (1 if regime == "cool" else 0) + epoch, win_T))
        perm = rng.permutation(len(bins))
        self.bins = [bins[int(i)] for i in perm]
        self.ptr = 0
        self.cur_T = win_T
        self.cur_regime = regime

    def _materialize_bin(self, segs, win_T: int):
        x = np.full(win_T, self.eos_id, dtype=np.int64)
        c = np.zeros(win_T, dtype=np.uint8)
        m = np.zeros(win_T, dtype=np.float32)
        pos = 0
        for _, a_lo, a_hi, sf in segs:
            seg_len = min(win_T - pos, a_hi - a_lo)
            if seg_len <= 0:
                break
            # Exact EvalSinkBOS parity with `nanotb.bpb.plan`: continuation windows (`sf > 0`)
            # place `bos_id` at local position 0 while preserving trailing `eos_id` and exact last target token.
            if int(sf) > 0 and seg_len >= 2 and int(self.toks[a_lo]) != self.bos_id:
                x[pos] = self.bos_id
                c[pos] = 0
                x[pos + 1:pos + seg_len] = self.toks[a_lo + 1:a_lo + seg_len]
                c[pos + 1:pos + seg_len] = self.cats[a_lo + 1:a_lo + seg_len]
                start_t = max(0, int(sf) - 1)
            else:
                x[pos:pos + seg_len] = self.toks[a_lo:a_lo + seg_len]
                c[pos:pos + seg_len] = self.cats[a_lo:a_lo + seg_len]
                start_t = max(0, int(sf))
            if seg_len > start_t + 1:
                m[pos + start_t:pos + seg_len - 1] = 1.0
            pos += seg_len
        return x, c, m

    def _compute_extra_mix(self, progress: float, cooldown_start: float) -> tuple[float, float]:
        has_a = len(self.extra_shards.get("a", ())) > 0
        has_b = len(self.extra_shards.get("b", ())) > 0
        if not has_a and not has_b:
            return 0.0, 0.0
        if progress < cooldown_start:
            pa = self.extra_mix_a_plat if has_a else 0.0
            pb = self.extra_mix_b_plat if has_b else 0.0
        else:
            cool_span = max(1e-6, (1.0 - float(cooldown_start)) * self.extra_b_anneal_frac)
            u = min(1.0, max(0.0, (float(progress) - float(cooldown_start)) / cool_span))
            pa = (self.extra_mix_a_plat + u * (self.extra_mix_a_cool - self.extra_mix_a_plat)) if has_a else 0.0
            pb = (self.extra_mix_b_plat + u * (self.extra_mix_b_cool - self.extra_mix_b_plat)) if has_b else 0.0
        pa = max(0.0, pa)
        pb = max(0.0, pb)
        tot = pa + pb
        if tot > 0.85:
            sc = 0.85 / tot
            pa *= sc
            pb *= sc
        return pa, pb

    def _materialize_extra_bin(self, tier: str, win_T: int):
        shards = self.extra_shards[tier]
        x = np.full(win_T, self.eos_id, dtype=np.int64)
        c = np.zeros(win_T, dtype=np.uint8)
        m = np.zeros(win_T, dtype=np.float32)
        pos = 0
        ctx_warmup = min(4096, max(1, win_T // 8))
        if len(shards) > 1:
            w_arr = np.array([max(1, sh.n_docs) for sh in shards], dtype=np.float64)
            p_arr = w_arr / w_arr.sum()
        else:
            p_arr = None

        guard = 0
        while pos < win_T and guard < 256:
            guard += 1
            rem = win_T - pos
            if rem < 32:
                break
            sh = shards[0] if p_arr is None else shards[int(self.extra_rng.choice(len(shards), p=p_arr))]
            d = sh.next_doc(self.extra_rng)
            lo, hi = int(sh.offs[d, 0]), int(sh.offs[d, 1])
            d_len = hi - lo
            if d_len < 2:
                continue
            if d_len <= rem:
                x[pos:pos + d_len] = sh.toks[lo:hi]
                c[pos:pos + d_len] = sh.cats[lo:hi]
                m[pos:pos + d_len - 1] = 1.0
                pos += d_len
            elif pos == 0 and d_len > win_T:
                if self.window_jitter and self.extra_rng.random() < 0.5:
                    off = int(self.extra_rng.integers(0, d_len - win_T + 1))
                else:
                    off = 0
                a_lo = lo + off
                a_hi = a_lo + win_T
                if off > 0 and int(sh.toks[a_lo]) != self.bos_id:
                    x[0] = self.bos_id
                    c[0] = 0
                    x[1:win_T] = sh.toks[a_lo + 1:a_hi]
                    c[1:win_T] = sh.cats[a_lo + 1:a_hi]
                    start_t = max(0, min(ctx_warmup, win_T - 2) - 1)
                else:
                    x[0:win_T] = sh.toks[a_lo:a_hi]
                    c[0:win_T] = sh.cats[a_lo:a_hi]
                    start_t = 0
                if win_T > start_t + 1:
                    m[start_t:win_T - 1] = 1.0
                pos = win_T
            else:
                if rem < 256:
                    break
                x[pos:pos + rem] = sh.toks[lo:lo + rem]
                c[pos:pos + rem] = sh.cats[lo:lo + rem]
                m[pos:pos + rem - 1] = 1.0
                pos += rem
        return x, c, m

    def next_batch(self, win_T: int, regime: str, device: torch.device, progress: float = 0.0, cooldown_start: float = 0.55):
        win_T = int(win_T)
        assert self.n_per_gpu % win_T == 0, f"n_per_gpu={self.n_per_gpu} must be divisible by win_T={win_T}"
        bl = self.n_per_gpu // win_T
        need_global = bl * self.world

        if self.cur_T != win_T or self.cur_regime != regime or not self.bins:
            self._rebuild_epoch(win_T, regime, self.epoch)

        if self.ptr + need_global > len(self.bins):
            self.epoch += 1
            self.total_epochs_completed += 1
            self._rebuild_epoch(win_T, regime, self.epoch)

        pa, pb = self._compute_extra_mix(progress, cooldown_start)
        xs, cs, ms = [], [], []
        base = self.ptr + self.rank * bl
        n_b = len(self.bins)
        for j in range(bl):
            u = float(self.extra_rng.random()) if (pa > 0.0 or pb > 0.0) else 1.0
            if u < pa:
                x_j, c_j, m_j = self._materialize_extra_bin("a", win_T)
                self.extra_bins_used["a"] += 1
            elif u < pa + pb:
                x_j, c_j, m_j = self._materialize_extra_bin("b", win_T)
                self.extra_bins_used["b"] += 1
            else:
                segs = self.bins[(base + j) % n_b]
                x_j, c_j, m_j = self._materialize_bin(segs, win_T)
                self.extra_bins_used["primary"] += 1
            xs.append(x_j)
            cs.append(c_j)
            ms.append(m_j)
        self.ptr += need_global

        x_2d = torch.from_numpy(np.stack(xs, axis=0))           # [bl, win_T]
        c_2d = torch.from_numpy(np.stack(cs, axis=0))           # [bl, win_T]
        m_2d = torch.from_numpy(np.stack(ms, axis=0))           # [bl, win_T]
        cu, mx = M.doc_boundaries(x_2d, eos_id=self.eos_id)

        # Next-token targets & category of TARGET token (position t predicts token t+1)
        tgt_2d = torch.empty_like(x_2d)
        tgt_2d[:, :-1] = x_2d[:, 1:]
        tgt_2d[:, -1] = self.eos_id

        tgt_cat_2d = torch.zeros_like(c_2d)
        tgt_cat_2d[:, :-1] = c_2d[:, 1:]

        # Also 2-step-ahead targets for MTP-2 (position t predicts t+2)
        tgt2_2d = torch.full_like(x_2d, self.eos_id)
        m2_2d = torch.zeros_like(m_2d)
        if win_T > 2:
            tgt2_2d[:, :-2] = x_2d[:, 2:]
            m2_2d[:, :-2] = m_2d[:, :-2] * m_2d[:, 1:-1]

        nb = device.type == "cuda"
        return (
            x_2d.flatten().to(device, non_blocking=nb),
            tgt_2d.flatten().to(device, non_blocking=nb),
            tgt_cat_2d.flatten().to(device, non_blocking=nb),
            c_2d.flatten().to(device, non_blocking=nb),
            m_2d.flatten().to(device, non_blocking=nb),
            tgt2_2d.flatten().to(device, non_blocking=nb),
            m2_2d.flatten().to(device, non_blocking=nb),
            cu.to(device, non_blocking=nb),
            mx,
        )


def build_cat_weight_lut(args, progress: float, device: torch.device) -> torch.Tensor:
    """9-category target token weight LUT with healthy context floor `anneal_min` (Group B)."""
    # Smoothly shift context weight down to `anneal_min` during cooldown, never collapsing context learning
    if progress <= args.cooldown_start:
        ctx_scale = 1.0
    else:
        u = min(1.0, (progress - args.cooldown_start) / max(1e-6, 1.0 - args.cooldown_start))
        ctx_scale = 1.0 - u * (1.0 - args.anneal_min)
    w_ctx = args.w_ctx_base * ctx_scale
    lut = [
        w_ctx,                               # 0: tool_dead
        0.5 * w_ctx,                         # 1: sys
        w_ctx,                               # 2: user
        0.75 * w_ctx,                        # 3: think_dead
        args.w_reply * (0.5 + 0.5 * ctx_scale),   # 4: reply
        args.w_tc_shell,                     # 5: tc_shell
        args.w_args_synth,                   # 6: args_synth (novel tool args!)
        args.w_args_copy,                    # 7: args_copy
        args.w_copy_src,                     # 8: copy_src
    ]
    return torch.tensor(lut, dtype=torch.float32, device=device)


# ------------------------------------------------------------------ Exact Parallel AgenticBPB Probe (val_res1 vs train_res1)
@torch.no_grad()
def eval_probe_bpb(
    model: M.Inkling2Mini,
    toks,
    cats,
    offs: np.ndarray,
    pb_lens: np.ndarray,
    doc_ids: list[int],
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk: int = 4096,
    max_wins_per_doc: int = 0,
) -> tuple[float, float]:
    """Computes exact AgenticBPB (`tool_args` bits/byte on cats 6,7) and overall CE across `doc_ids` in parallel."""
    if not doc_ids:
        return float("nan"), float("nan")
    was_training = model.training
    model.eval()
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_dt = model.effective_lm_head_weight().to(dt)
    bos_id = int(model.c.get("bos_id", TU.BOS_ID))
    W_len = max(2, int(seq_len) - 1)
    S = max(1, W_len // 2)
    inv_ln2 = 1.0 / math.log(2.0)

    arg_bits = 0.0
    arg_bytes = 0.0
    all_nll = 0.0
    all_tok = 0.0

    for idx_pos in range(rank, len(doc_ids), world):
        d = int(doc_ids[idx_pos])
        slo, shi = int(offs[d, 0]), int(offs[d, 1])
        L = shi - slo
        if L < 2:
            continue
        first_id = int(toks[slo])
        lo, prev = 0, 0
        n_win_d = 0
        with M.eager_blocks():
            while True:
                hi = min(L, lo + W_len)
                prepend = not (lo == 0 and first_id == bos_id)
                off = 1 if prepend else 0
                raw_ids = np.asarray(toks[slo + lo:slo + hi], dtype=np.int64)
                raw_cats = np.asarray(cats[slo + lo:slo + hi], dtype=np.uint8)
                if prepend:
                    ids_np = np.empty(len(raw_ids) + 1, dtype=np.int64)
                    ids_np[0] = bos_id
                    ids_np[1:] = raw_ids
                else:
                    ids_np = raw_ids
                s_eff = max(prev, lo + 1 - off)
                if s_eff < hi:
                    ids_t = torch.from_numpy(ids_np).unsqueeze(0).to(device)
                    cu, mx = M.doc_boundaries(ids_t, eos_id=eos_id)
                    h = model.hidden(ids_t.flatten(), cu, mx)
                    # Bit-exact parity with `nanotb.bpb.token_bits`
                    start_p = s_eff - lo + off - 1
                    end_p = hi - lo + off - 1
                    tgt_np = raw_ids[s_eff - lo:hi - lo]
                    cat_tgt = raw_cats[s_eff - lo:hi - lo]
                    tgt_all = torch.from_numpy(tgt_np.copy()).to(device)
                    h_use = h[start_p:end_p].to(dt)
                    n_sc = end_p - start_p
                    nll_parts = []
                    for i in range(0, n_sc, chunk):
                        j = min(n_sc, i + chunk)
                        lg = (h_use[i:j] @ W_dt.t()).float()
                        lse = torch.logsumexp(lg, dim=-1)
                        tl = lg.gather(1, tgt_all[i:j, None]).squeeze(1)
                        nll_parts.append((lse - tl).cpu().numpy())
                    nll_arr = np.concatenate(nll_parts)
                    all_nll += float(nll_arr.sum())
                    all_tok += float(n_sc)
                    is_arg = (cat_tgt == 6) | (cat_tgt == 7)
                    if np.any(is_arg):
                        arg_bits += float(nll_arr[is_arg].sum()) * inv_ln2
                        arg_bytes += float(pb_lens[tgt_np[is_arg]].sum())
                n_win_d += 1
                if hi >= L or (max_wins_per_doc > 0 and n_win_d >= max_wins_per_doc):
                    break
                prev = hi
                lo += S

    vec = torch.tensor([arg_bits, arg_bytes, all_nll, all_tok], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()
    ab, aby, anll, atok = [float(x) for x in vec.tolist()]
    bpb = (ab / aby) if aby > 0.0 else float("nan")
    ce = (anll / atok) if atok > 0.0 else float("nan")
    return bpb, ce


def compute_lr_mult(step: int, progress: float, warmup_steps: int, cooldown_start: float, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if progress <= cooldown_start:
        return 1.0
    u = min(1.0, (progress - cooldown_start) / max(1e-6, 1.0 - cooldown_start))
    # Cosine-to-min cooldown (smoothly lands at min_lr_ratio)
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * u))


def compute_drop_scale(progress: float, cooldown_start: float, anneal_end: float = 1.0) -> float:
    """1.0 on plateau, linearly annealed to 0.0 by `anneal_end` (before SWA, Group B)."""
    if progress <= cooldown_start:
        return 1.0
    end_p = max(cooldown_start + 1e-6, min(1.0, float(anneal_end)))
    u = min(1.0, (progress - cooldown_start) / (end_p - cooldown_start))
    return max(0.0, 1.0 - u)


@torch.no_grad()
def collect_arg_hidden_val_res1(
    models: list,
    toks,
    cats,
    offs,
    pb_lens,
    doc_ids,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    max_wins_per_doc: int = 0,
):
    """Collects scored `<tool_args>` (cat in {6,7}) hidden states & targets across `doc_ids` sharded by `rank`."""
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    K = len(models)
    for m in models:
        m.eval()
    bos_id = int(models[0].c.get("bos_id", TU.BOS_ID))
    W_len = max(2, int(seq_len) - 1)
    S = max(1, W_len // 2)
    h_chunks = [[] for _ in range(K)]
    y_chunks = []
    local_bytes = 0.0
    with M.eager_blocks():
        for idx_pos in range(rank, len(doc_ids), world):
            d = int(doc_ids[idx_pos])
            slo, shi = int(offs[d, 0]), int(offs[d, 1])
            L = shi - slo
            if L < 2:
                continue
            first_id = int(toks[slo])
            lo, prev, n_win_d = 0, 0, 0
            while True:
                hi = min(L, lo + W_len)
                prepend = not (lo == 0 and first_id == bos_id)
                off = 1 if prepend else 0
                raw_ids = np.asarray(toks[slo + lo:slo + hi], dtype=np.int64)
                raw_cats = np.asarray(cats[slo + lo:slo + hi], dtype=np.uint8)
                s_eff = max(prev, lo + 1 - off)
                if s_eff < hi:
                    start_p = s_eff - lo + off - 1
                    cat_tgt = raw_cats[s_eff - lo:hi - lo]
                    is_arg = (cat_tgt == 6) | (cat_tgt == 7)
                    if np.any(is_arg):
                        if prepend:
                            ids_np = np.empty(len(raw_ids) + 1, dtype=np.int64)
                            ids_np[0] = bos_id
                            ids_np[1:] = raw_ids
                        else:
                            ids_np = raw_ids
                        ids_t = torch.from_numpy(ids_np).unsqueeze(0).to(device)
                        cu, mx = M.doc_boundaries(ids_t, eos_id=eos_id)
                        flat_ids = ids_t.flatten()
                        arg_idx = torch.from_numpy(np.nonzero(is_arg)[0] + start_p).to(device=device, dtype=torch.long)
                        for k, m in enumerate(models):
                            hk = m.hidden(flat_ids, cu, mx)
                            h_chunks[k].append(hk.index_select(0, arg_idx).to(dt))
                        tgt_arg = raw_ids[s_eff - lo:hi - lo][is_arg]
                        y_chunks.append(torch.from_numpy(tgt_arg.copy()).to(device=device, dtype=torch.long))
                        local_bytes += float(pb_lens[tgt_arg].sum())
                n_win_d += 1
                if hi >= L or (max_wins_per_doc > 0 and n_win_d >= max_wins_per_doc):
                    break
                prev = hi
                lo += S

    if y_chunks:
        hs = [torch.cat(hc, dim=0) for hc in h_chunks]
        y = torch.cat(y_chunks, dim=0)
    else:
        hs = [torch.empty((0, m.c["hidden"]), dtype=dt, device=device) for m in models]
        y = torch.empty((0,), dtype=torch.long, device=device)
    return hs, y, local_bytes


@torch.no_grad()
def _single_nll_dist(h: torch.Tensor, W: torch.Tensor, y: torch.Tensor, tau: float, chunk: int, device: torch.device, use_ddp: bool) -> float:
    inv_t = 1.0 / max(float(tau), 1e-4)
    nll = 0.0
    n = int(y.numel())
    step_c = max(256, min(int(chunk), 4096))
    for i in range(0, n, step_c):
        j = min(n, i + step_c)
        z = (h[i:j] @ W.t()).float().mul_(inv_t)
        nll += float(F.cross_entropy(z, y[i:j], reduction="sum").item())
    t = torch.tensor([nll], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


@torch.no_grad()
def _k2_nll_dist(
    h0: torch.Tensor,
    h1: torch.Tensor,
    W0: torch.Tensor,
    W1: torch.Tensor,
    y: torch.Tensor,
    w0: float,
    t0: float,
    t1: float,
    beta_geo: float,
    chunk: int,
    device: torch.device,
    use_ddp: bool,
) -> float:
    w0 = min(max(float(w0), 1e-4), 1.0 - 1e-4)
    w1 = 1.0 - w0
    lw0, lw1 = math.log(w0), math.log(w1)
    it0, it1 = 1.0 / max(float(t0), 1e-4), 1.0 / max(float(t1), 1e-4)
    bg = min(max(float(beta_geo), 0.0), 1.0)
    nll = 0.0
    n = int(y.numel())
    step_c = max(256, min(int(chunk), 4096))
    for i in range(0, n, step_c):
        j = min(n, i + step_c)
        z0 = (h0[i:j] @ W0.t()).float().mul_(it0)
        z1 = (h1[i:j] @ W1.t()).float().mul_(it1)
        if bg <= 0.0:
            lp = torch.logaddexp(F.log_softmax(z0, dim=-1).add_(lw0), F.log_softmax(z1, dim=-1).add_(lw1))
            nll += float(F.nll_loss(lp, y[i:j], reduction="sum").item())
        elif bg >= 1.0:
            zm = z0.mul_(w0).add_(z1, alpha=w1)
            nll += float(F.cross_entropy(zm, y[i:j], reduction="sum").item())
        else:
            lp0 = F.log_softmax(z0, dim=-1)
            lp1 = F.log_softmax(z1, dim=-1)
            lp_lin = torch.logaddexp(lp0 + lw0, lp1 + lw1)
            lp_geo = lp0.mul_(w0).add_(lp1, alpha=w1)
            zh = lp_lin.mul_(1.0 - bg).add_(lp_geo, alpha=bg)
            nll += float(F.cross_entropy(zh, y[i:j], reduction="sum").item())
    t = torch.tensor([nll], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


@torch.no_grad()
def calibrate_single_tau_val_res1(
    model,
    toks,
    cats,
    offs,
    pb_lens,
    doc_ids,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk: int = 4096,
    max_wins_per_doc: int = 0,
):
    """Unseen-repo `val_res1` OOS temperature fit (`tau` folded into `lm_head.weight` at 0ms eval cost)."""
    if not doc_ids:
        return 1.0, float("nan"), float("nan")
    hs, y, local_bytes = collect_arg_hidden_val_res1(
        [model], toks, cats, offs, pb_lens, doc_ids, seq_len, eos_id, device, rank, world, max_wins_per_doc
    )
    bt = torch.tensor([local_bytes], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(bt, op=dist.ReduceOp.SUM)
    tot_bytes = float(bt.item())
    if tot_bytes <= 0.0:
        return 1.0, float("nan"), float("nan")
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W = model.lm_head.weight.to(dt)
    h = hs[0]
    inv_ln2_b = 1.0 / (math.log(2.0) * tot_bytes)
    raw_bpb = _single_nll_dist(h, W, y, 1.0, chunk, device, use_ddp) * inv_ln2_b
    best_tau, best_bpb = 1.0, raw_bpb
    for cand in np.linspace(0.86, 1.26, 21):
        b = _single_nll_dist(h, W, y, float(cand), chunk, device, use_ddp) * inv_ln2_b
        if b < best_bpb:
            best_bpb, best_tau = b, float(cand)
    for cand in np.linspace(max(0.80, best_tau - 0.04), best_tau + 0.04, 17):
        b = _single_nll_dist(h, W, y, float(cand), chunk, device, use_ddp) * inv_ln2_b
        if b < best_bpb:
            best_bpb, best_tau = b, float(cand)
    if raw_bpb - best_bpb < 1e-4:
        return 1.0, raw_bpb, raw_bpb
    return best_tau, raw_bpb, best_bpb


@torch.no_grad()
def calibrate_k2_val_res1(
    models: list,
    toks,
    cats,
    offs,
    pb_lens,
    doc_ids,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk: int = 4096,
    max_wins_per_doc: int = 0,
    beta_geo_gate: float = 1e-4,
):
    """Joint unseen-repo `val_res1` OOS calibration of `(w0, tau0, tau1)` + holdout-gated `beta_geo`."""
    if not doc_ids:
        return dict(w0=0.5, tau0=1.0, tau1=1.0, beta_geo=0.0, bpb_k2=float("nan"), bpb_m0=float("nan"), bpb_m1=float("nan"))
    hs, y, local_bytes = collect_arg_hidden_val_res1(
        models, toks, cats, offs, pb_lens, doc_ids, seq_len, eos_id, device, rank, world, max_wins_per_doc
    )
    bt = torch.tensor([local_bytes], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(bt, op=dist.ReduceOp.SUM)
    tot_bytes = float(bt.item())
    if tot_bytes <= 0.0:
        return dict(w0=0.5, tau0=1.0, tau1=1.0, beta_geo=0.0, bpb_k2=float("nan"), bpb_m0=float("nan"), bpb_m1=float("nan"))

    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W0 = models[0].lm_head.weight.to(dt)
    W1 = models[1].lm_head.weight.to(dt)
    h0, h1 = hs[0], hs[1]
    inv_ln2_b = 1.0 / (math.log(2.0) * tot_bytes)

    # 1. Calibrate single members first (also gives strong init for (tau0, tau1))
    def fit_one(h_m, W_m):
        raw = _single_nll_dist(h_m, W_m, y, 1.0, chunk, device, use_ddp) * inv_ln2_b
        btau, bb = 1.0, raw
        for c in np.linspace(0.86, 1.26, 21):
            v = _single_nll_dist(h_m, W_m, y, float(c), chunk, device, use_ddp) * inv_ln2_b
            if v < bb:
                bb, btau = v, float(c)
        return btau, raw, bb

    t0_s, raw0, bpb_m0 = fit_one(h0, W0)
    t1_s, raw1, bpb_m1 = fit_one(h1, W1)

    def coord_fit(bg: float, init_w: float, init_t0: float, init_t1: float):
        bw, bt0, bt1 = init_w, init_t0, init_t1
        best = _k2_nll_dist(h0, h1, W0, W1, y, bw, bt0, bt1, bg, chunk, device, use_ddp) * inv_ln2_b
        for step_w, step_t in ((0.05, 0.04), (0.02, 0.015)):
            for cw in np.linspace(max(0.15, bw - 5 * step_w), min(0.85, bw + 5 * step_w), 11):
                v = _k2_nll_dist(h0, h1, W0, W1, y, float(cw), bt0, bt1, bg, chunk, device, use_ddp) * inv_ln2_b
                if v < best:
                    best, bw = v, float(cw)
            for ct in np.linspace(max(0.80, bt0 - 4 * step_t), min(1.35, bt0 + 4 * step_t), 9):
                v = _k2_nll_dist(h0, h1, W0, W1, y, bw, float(ct), bt1, bg, chunk, device, use_ddp) * inv_ln2_b
                if v < best:
                    best, bt0 = v, float(ct)
            for ct in np.linspace(max(0.80, bt1 - 4 * step_t), min(1.35, bt1 + 4 * step_t), 9):
                v = _k2_nll_dist(h0, h1, W0, W1, y, bw, bt0, float(ct), bg, chunk, device, use_ddp) * inv_ln2_b
                if v < best:
                    best, bt1 = v, float(ct)
        return bw, bt0, bt1, best

    # 2. Fit Linear Probability Mixture (beta_geo = 0.0)
    w_lin, t0_lin, t1_lin, bpb_lin = coord_fit(0.0, 0.50, t0_s, t1_s)

    # 3. Holdout-gated Hybrid Linear + PoE (`beta_geo > 0` accepted ONLY if gain > beta_geo_gate)
    best_bg, best_bg_bpb = 0.0, bpb_lin
    for cand_bg in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0):
        v = _k2_nll_dist(h0, h1, W0, W1, y, w_lin, t0_lin, t1_lin, cand_bg, chunk, device, use_ddp) * inv_ln2_b
        if v < best_bg_bpb:
            best_bg_bpb, best_bg = v, cand_bg

    if best_bg > 0.0:
        w_hyb, t0_hyb, t1_hyb, bpb_hyb = coord_fit(best_bg, w_lin, t0_lin, t1_lin)
    else:
        w_hyb, t0_hyb, t1_hyb, bpb_hyb = w_lin, t0_lin, t1_lin, bpb_lin

    if bpb_lin - bpb_hyb >= float(beta_geo_gate):
        w_f, t0_f, t1_f, bg_f, bpb_f = w_hyb, t0_hyb, t1_hyb, best_bg, bpb_hyb
    else:
        w_f, t0_f, t1_f, bg_f, bpb_f = w_lin, t0_lin, t1_lin, 0.0, bpb_lin

    return dict(
        w0=float(w_f), tau0=float(t0_f), tau1=float(t1_f), beta_geo=float(bg_f),
        bpb_k2=float(bpb_f), bpb_lin=float(bpb_lin), bpb_hyb=float(bpb_hyb), cand_bg=float(best_bg),
        bpb_m0_raw=float(raw0), bpb_m0=float(bpb_m0), tau0_single=float(t0_s),
        bpb_m1_raw=float(raw1), bpb_m1=float(bpb_m1), tau1_single=float(t1_s),
    )


def _build_member_cfg(args, ctok, wide: bool = False) -> dict:
    if wide:
        layers = int(args.k2_wide_layers)
        l_start = int(args.k2_wide_loop_start)
        l_end = int(args.k2_wide_loop_end)
        l_passes = int(args.k2_wide_loop_num_passes)
        ar_blk = int(args.k2_wide_attn_res_block)
        hidden = int(args.k2_wide_hidden)
        inter = int(args.k2_wide_inter)
        heads = int(args.k2_wide_heads)
        kv_heads = int(args.k2_wide_kv_heads)
        gate_r = int(args.k2_wide_loop_gate_rank)
    else:
        layers = int(args.layers)
        l_start = int(args.loop_start)
        l_end = int(args.loop_end)
        l_passes = int(args.loop_num_passes)
        ar_blk = int(args.attn_res_block)
        hidden = int(args.hidden)
        inter = int(args.inter)
        heads = int(args.heads)
        kv_heads = int(args.kv_heads)
        gate_r = int(args.loop_gate_rank)
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        hidden=hidden,
        inter=inter,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=int(args.head_dim),
        sliding_window_size=int(args.sliding_window),
        d_rel=int(args.d_rel),
        rel_extent=int(args.rel_extent),
        qk_l2_clip_threshold=float(2.0 * math.sqrt(args.head_dim)),
        rel_l2_clip_threshold=float(2.0 * math.sqrt(args.d_rel)),
        n_layers_per_attn_res_block=ar_blk,
        loop_start=l_start,
        loop_end=l_end,
        loop_num_passes=l_passes,
        loop_gate_rank=gate_r,
        seq_len=int(args.seq_len),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        checkpoint_loop=bool(args.checkpoint_loop),
        checkpoint_ends=bool(args.checkpoint_ends),
    )


def train_one_member(
    tag: str,
    cfg: dict,
    seed: int,
    lr_scale: float,
    member_wall_cap_s: float,
    args,
    ctx: dict,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    use_cuda: bool,
):
    """Trains one `Inkling2Mini` member with ShardedMuonH + DualRegimeLoader + Sphere-SWA + `blend_swa_final`."""
    ctok = ctx["ctok"]
    toks = ctx["toks"]
    cats = ctx["cats"]
    offs = ctx["offs"]
    prompt_hashes = ctx["prompt_hashes"]
    sess_hashes = ctx["sess_hashes"]
    holdout_pool = ctx["holdout_pool"]
    holdout_set = ctx["holdout_set"]
    blank_tok_id = ctx["blank_tok_id"]

    model = M.Inkling2Mini(cfg).to(device)
    model.init_weights(seed)
    pmi_uv = ctx.get("pmi_uv", None)
    if pmi_uv is not None:
        r_applied = TU.apply_pmi_init(model, pmi_uv[0], pmi_uv[1])
        if rank == 0:
            print(f"[{tag}] applied Directed +1 PPMI SVD init rank={r_applied} (private slice 0..{r_applied})", flush=True)

    if args.use_surface_emb and ctx["s_rows"] is not None:
        model.attach_surface_rows(ctx["s_rows"])
    if args.use_surf_head and ctx["s_rows"] is not None:
        model.attach_head_surface_rows(ctx["s_rows"])

    mtp_head = MTP2Head(cfg["hidden"], eps=cfg["eps"]).to(device) if args.mtp_weight > 0.0 else None
    extra_adam = list(mtp_head.parameters()) if mtp_head is not None else []

    opt = OM.ShardedMuonH(
        model,
        extra_adam_params=extra_adam,
        momentum=args.momentum,
        beta1=args.beta1,
        beta2=args.beta2,
        max_grad_norm=args.max_grad_norm,
        wd_emb=args.wd_emb,
        head_row_eq=float(args.head_row_eq),
        rank=rank,
        world=world,
        use_ddp=use_ddp,
    )

    if args.use_fused_attnres and use_cuda:
        import inkling_attnres
        M._BLOCK_AR = inkling_attnres.block_attn_res

    global _streaming_ce_chunk_c, _streaming_ce_conf_chunk_c
    if args.compile and use_cuda:
        M.compile_blocks()
        OM.compile_optim()
        _streaming_ce_chunk_c = torch.compile(_streaming_ce_chunk)
        if args.conf_beta > 0.0:
            _streaming_ce_conf_chunk_c = torch.compile(_streaming_ce_conf_chunk)
    else:
        _streaming_ce_chunk_c = _streaming_ce_chunk
        _streaming_ce_conf_chunk_c = _streaming_ce_conf_chunk

    # Async overlapped gradient reduction hooks (NCCL AVG or Gloo SUM/world)
    group_of = {}
    for p in opt.muon:
        group_of[p] = "muon"
    for p in opt.adam_params:
        group_of[p] = "adam"
    works = {"muon": [], "head": [], "adam": []}
    sync_grads = [True]
    use_nccl_avg = bool(use_ddp and use_cuda)
    inv_world = 1.0 / float(world)
    hook_handles = []

    if use_ddp:
        def _reduce_hook(p):
            if not sync_grads[0] or p.grad is None:
                return
            op = dist.ReduceOp.AVG if use_nccl_avg else dist.ReduceOp.SUM
            works[group_of[p]].append((p.grad, dist.all_reduce(p.grad, op=op, async_op=True)))

        for p in group_of:
            hook_handles.append(p.register_post_accumulate_grad_hook(_reduce_hook))

    def wait_group(group: str):
        if not use_ddp:
            return
        for grad_t, wk in works[group]:
            wk.wait()
            if not use_nccl_avg:
                grad_t.mul_(inv_world)
        works[group] = []

    gW_buf = torch.zeros_like(model.lm_head.weight)
    gW_surf_tmp = (
        torch.empty((model.lm_head.weight.shape[0], model.lm_head.weight.shape[1] // 4), dtype=gW_buf.dtype, device=device)
        if model.head_surface_rows is not None
        else None
    )
    pc = model.param_counts()
    fl = M.flops_per_token(cfg, seq_len=args.seq_len)
    eff_lr = float(args.lr) * float(lr_scale)
    eff_adam_lr = float(args.adam_lr) * float(lr_scale)

    if rank == 0:
        print(
            f"[{tag} model] Inkling2Mini L={cfg['layers']}({cfg['loop_start']}+{cfg['loop_num_passes']}x{cfg['loop_end']-cfg['loop_start']}+"
            f"{cfg['layers']-cfg['loop_end']}) D={cfg['hidden']} I={cfg['inter']} H={cfg['heads']}/{cfg['kv_heads']} "
            f"total={pc['total_params']/1e6:.2f}M phys_non_emb={pc['non_embed_params']/1e6:.2f}M "
            f"log_non_emb={pc['logical_non_embed_params']/1e6:.2f}M muon_mats={len(opt.muon)} "
            f"fwd_GF/tok={fl['forward_gflops_per_tok']} lr={eff_lr:.5f} seed={seed} cap={member_wall_cap_s:.0f}s",
            flush=True,
        )

    loader = DualRegimeLoader(
        toks=toks,
        cats=cats,
        offs=offs,
        sess_hashes=sess_hashes,
        p_inc_plat=ctx["p_inc_plat"],
        p_inc_cool=ctx["p_inc_cool"],
        repo_ids=ctx["repo_ids"],
        holdout_set=holdout_set,
        eos_id=ctok.eos_id,
        bos_id=ctok.bos_id,
        n_per_gpu=args.n_per_gpu,
        rank=rank,
        world=world,
        seed=seed,
        plat_one_win=bool(args.plat_one_win),
        cool_one_win=bool(args.cool_one_win),
        window_jitter=bool(args.window_jitter),
        extra_shards=ctx["extra_shards"],
        extra_mix_a_plat=args.extra_mix_a_plat,
        extra_mix_b_plat=args.extra_mix_b_plat,
        extra_mix_a_cool=args.extra_mix_a_cool,
        extra_mix_b_cool=args.extra_mix_b_cool,
        extra_b_anneal_frac=args.extra_b_anneal_frac,
    )

    swa_tracker = OM.SphereSWATracker(max_snaps=args.swa_snaps) if rank == 0 else None
    next_swa_idx = 0
    swa_marks = (
        [args.swa_start_frac + (1.0 - args.swa_start_frac) * (i + 1) / max(1, args.swa_snaps) for i in range(args.swa_snaps)]
        if args.swa_snaps > 0 else []
    )
    pema20 = OM.PowerEMATracker(gamma=1.94) if (rank == 0 and args.pema_updates > 0) else None
    pema15 = OM.PowerEMATracker(gamma=2.84) if (rank == 0 and args.pema_updates > 0) else None
    next_pema_idx = 0
    pema_marks = (
        [0.12 + 0.88 * (i + 1) / max(1, args.pema_updates) for i in range(args.pema_updates)]
        if args.pema_updates > 0 else []
    )
    next_probe_frac = float(args.probe_every_frac) if args.probe_every_frac > 0.0 else 2.0

    stage1_T = args.seq_len // 2 if (args.seq_len >= 512 and (args.n_per_gpu % (args.seq_len // 2) == 0)) else args.seq_len
    stage2_T = args.seq_len

    t_loop_start = time.perf_counter()
    step = 0
    tokens_seen = 0
    ctrl = torch.zeros(2, dtype=torch.float64, device=device)

    model.train()
    if mtp_head is not None:
        mtp_head.train()

    rank0_clk_ok = True
    while True:
        if rank == 0:
            wall_now = time.perf_counter() - T_WALL_START
            if args.max_steps > 0:
                prog = float(step) / float(args.max_steps)
                stop = (step >= args.max_steps) or (wall_now >= member_wall_cap_s) or (not rank0_clk_ok)
            else:
                train_budget_net = max(10.0, member_wall_cap_s - (t_loop_start - T_WALL_START))
                prog = min(1.0, (time.perf_counter() - t_loop_start) / train_budget_net)
                stop = (wall_now >= member_wall_cap_s) or (not rank0_clk_ok)
            ctrl[0] = 1.0 if stop else 0.0
            ctrl[1] = prog
        if use_ddp:
            dist.broadcast(ctrl, src=0)
        if float(ctrl[0].item()) > 0.5:
            break
        progress = float(ctrl[1].item())

        # Non-blocking TM-SARS metadata hot-swap (shared across members via ctx; rank-0 exception guarded)
        if ctx["meta_pending"] and (step % 16 == 0 or progress >= args.cooldown_start or progress >= next_probe_frac):
            meta_flag = torch.zeros(1, dtype=torch.int32, device=device)
            meta_full = None
            meta_s_hs, meta_err_hs = 0.0, None
            if rank == 0 and ctx["meta_scanner"] is not None:
                try:
                    meta_full, meta_s_hs, meta_err_hs, mdone = ctx["meta_scanner"].try_join(0.0)
                    if mdone:
                        meta_flag[0] = 1
                except Exception as e:
                    traceback.print_exc()
                    meta_err_hs = f"{type(e).__name__}: {e}"
                    meta_flag[0] = 1
            if use_ddp:
                dist.broadcast(meta_flag, src=0)
            if int(meta_flag.item()) == 1:
                ctx["meta_pending"] = False
                payload = None
                if rank == 0:
                    try:
                        final_doc_indices = ctx["final_doc_indices"]
                        if meta_full is not None and final_doc_indices is not None:
                            res_full, repos_full, insts_full, langs_full, srcs_full = meta_full
                            res_sub = res_full[final_doc_indices]
                            repos_sub = [repos_full[int(i)] for i in final_doc_indices]
                            insts_sub = [insts_full[int(i)] for i in final_doc_indices]
                            langs_sub = [langs_full[int(i)] for i in final_doc_indices]
                            srcs_sub = [srcs_full[int(i)] for i in final_doc_indices]
                            meta_sub = (res_sub, repos_sub, insts_sub, langs_sub, srcs_sub)
                            h_r1 = [d for d in holdout_pool if res_sub[d] == 1]
                            h_rest = [d for d in holdout_pool if res_sub[d] != 1]
                            new_holdout = sorted((h_r1 + h_rest)[:args.holdout_docs]) if args.holdout_docs > 0 else []
                            lens = offs[:, 1] - offs[:, 0]
                            min_l = int(max(512, min(args.seq_len // 2, float(np.quantile(lens, 0.15)))))
                            max_l = int(max(args.seq_len, float(np.quantile(lens, 0.90))))
                            p_r1 = [i for i in range(len(offs)) if i not in holdout_set and res_sub[i] == 1 and min_l <= lens[i] <= max_l]
                            if len(p_r1) < args.holdout_docs:
                                p_r1 = [i for i in range(len(offs)) if i not in holdout_set and min_l <= lens[i] <= max_l]
                            rng_p = np.random.default_rng((args.seed, 314159))
                            rng_p.shuffle(p_r1)
                            new_probe = sorted(int(x) for x in p_r1[:min(args.holdout_docs, len(p_r1))])
                            new_p_plat, new_rids, ps_hs = TU.compute_selection_plan(
                                offs, meta_sub, prompt_hashes, holdout_set, args.seq_len,
                                one_win_per_sess=bool(args.plat_one_win),
                                tier_a_frac=float(args.plat_tier_a_frac),
                                repo_alpha=float(args.repo_alpha),
                                res0_rel=float(args.plat_res0_rel),
                                dup_rel=float(args.plat_dup_rel),
                            )
                            new_p_cool, _, cs_hs = TU.compute_selection_plan(
                                offs, meta_sub, prompt_hashes, holdout_set, args.seq_len,
                                one_win_per_sess=bool(args.cool_one_win),
                                tier_a_frac=float(args.cool_tier_a_frac),
                                repo_alpha=float(args.repo_alpha),
                                res0_rel=float(args.cool_res0_rel),
                                dup_rel=float(args.cool_dup_rel),
                            )
                            payload = (True, new_p_plat, new_p_cool, new_rids, new_holdout, new_probe)
                            excl_repos = sorted({repos_sub[int(d)] for d in holdout_set if repos_sub[int(d)]})
                            ctx["holdout_repo_keys"] = excl_repos
                            print(
                                f"[meta-hotswap] tag={tag} step={step} wall={time.perf_counter()-T_WALL_START:.1f}s "
                                f"meta_s={meta_s_hs:.1f}s res1={int((res_sub==1).sum())} "
                                f"holdout={len(new_holdout)}(res1={sum(1 for d in new_holdout if res_sub[d]==1)} repos={len(excl_repos)}) "
                                f"plat_toks={ps_hs.get('exp_kept_B', 0.0):.3f}B cool_toks={cs_hs.get('exp_kept_B', 0.0):.3f}B",
                                flush=True,
                            )
                        else:
                            payload = (False, None, None, None, None, None)
                            print(
                                f"[meta-hotswap] tag={tag} step={step} wall={time.perf_counter()-T_WALL_START:.1f}s "
                                f"has_meta=False err={meta_err_hs}",
                                flush=True,
                            )
                    except Exception as e:
                        traceback.print_exc()
                        payload = (False, None, None, None, None, None)
                        print(
                            f"[meta-hotswap] tag={tag} step={step} wall={time.perf_counter()-T_WALL_START:.1f}s "
                            f"EXCEPTION={type(e).__name__}: {e} (keeping fallback plan)",
                            flush=True,
                        )
                    # Launch zero-idle curated `/data/train/extra/` streamer once holdout_repo_keys are known
                    if args.extra_enable and not ctx["extra_started"]:
                        ctx["extra_started"] = True
                        try:
                            ctx["extra_streamer"] = ES.AsyncExtraStreamer(
                                data_dir=ctx["train_dir"],
                                tok_path=ctx["tok_path"],
                                extra_dir=ctx["extra_dir"],
                                exclude_repos=set(ctx["holdout_repo_keys"]),
                                shard_toks=int(args.extra_shard_toks),
                                max_toks_a=int(args.extra_max_toks_a),
                                max_toks_b_each=int(args.extra_max_toks_b_each),
                                enable_b=bool(args.extra_enable_b),
                                enable_c=bool(args.extra_enable_c),
                                max_workers=int(args.extra_workers),
                            )
                            print(
                                f"[extra] launched {len(ctx['extra_streamer'].procs)} spawn workers "
                                f"(excl_repos={len(ctx['holdout_repo_keys'])} shard_toks={args.extra_shard_toks/1e6:.1f}M "
                                f"enable_b={int(bool(args.extra_enable_b))} enable_c={int(bool(args.extra_enable_c))})",
                                flush=True,
                            )
                        except Exception as e:
                            traceback.print_exc()
                            print(f"[extra] launch EXCEPTION={type(e).__name__}: {e} (continuing primary-only)", flush=True)
                            ctx["extra_streamer"] = None
                if use_ddp:
                    obj_list = [payload]
                    dist.broadcast_object_list(obj_list, src=0, device=device)
                    payload = obj_list[0]
                if payload is not None and payload[0]:
                    _, new_p_plat, new_p_cool, new_rids, new_holdout, new_probe = payload
                    ctx["p_inc_plat"] = new_p_plat
                    ctx["p_inc_cool"] = new_p_cool
                    ctx["repo_ids"] = new_rids
                    ctx["holdout_docs"] = list(new_holdout)
                    ctx["train_probe_docs"] = list(new_probe)
                    loader.update_resamplers(new_p_plat, new_p_cool, new_rids, holdout_set)

        # Non-blocking hot-mount of newly committed `/data/train/extra/` shards across all ranks
        if args.extra_enable and (step in (1, 8, 16) or step % 32 == 0):
            new_stems = []
            if rank == 0 and ctx["extra_streamer"] is not None:
                try:
                    new_stems = ctx["extra_streamer"].poll_new_shards()
                except Exception as e:
                    traceback.print_exc()
                    print(f"[extra] poll EXCEPTION={type(e).__name__}: {e}", flush=True)
                    new_stems = []
            if use_ddp:
                st_list = [new_stems]
                dist.broadcast_object_list(st_list, src=0, device=device)
                new_stems = st_list[0] or []
            if new_stems:
                for tier, stem in new_stems:
                    if tier in ctx["extra_shards"]:
                        sh = ES.MountedExtraShard(ctx["extra_dir"], tier, stem)
                        if sh.n_docs > 0:
                            ctx["extra_shards"][tier].append(sh)
                if rank == 0:
                    na = len(ctx["extra_shards"]["a"])
                    nb = len(ctx["extra_shards"]["b"])
                    ta = sum(s.n_toks for s in ctx["extra_shards"]["a"]) / 1e6
                    tb = sum(s.n_toks for s in ctx["extra_shards"]["b"]) / 1e6
                    print(
                        f"[extra-mount] tag={tag} step={step} +{len(new_stems)} shards -> "
                        f"tier_a={na}({ta:.1f}M tok) tier_b={nb}({tb:.1f}M tok) wall={time.perf_counter()-T_WALL_START:.1f}s",
                        flush=True,
                    )

        win_T = stage1_T if progress < args.stage1_frac else stage2_T
        regime = "cool" if progress >= args.cooldown_start else "plat"
        lr_m = compute_lr_mult(step, progress, args.warmup_steps, args.cooldown_start, args.min_lr_ratio)
        drop_s = compute_drop_scale(progress, args.cooldown_start, args.swa_start_frac)
        model.set_drop_rates(
            emb_drop=args.emb_drop * drop_s,
            mlp_drop=args.mlp_drop * drop_s,
            loop_drop_path=args.loop_drop_path * drop_s,
        )
        head_drop_p = args.head_drop * drop_s
        mtp_w = args.mtp_weight * drop_s if mtp_head is not None else 0.0
        conf_beta_cur = args.conf_beta * drop_s
        ctx_blank_cur = args.ctx_blank_p * drop_s
        cat_lut = build_cat_weight_lut(args, progress, device)

        if _HAS_CLOCK:
            clock.start()

        for p in model.parameters():
            p.grad = None
        if mtp_head is not None:
            for p in mtp_head.parameters():
                p.grad = None
        gW_buf.zero_()

        loss_main_val = 0.0
        loss_mtp_val = 0.0
        inv_ga = 1.0 / float(args.grad_accum)
        W_eff = model.effective_lm_head_weight().detach()

        for micro in range(args.grad_accum):
            sync_grads[0] = (micro == args.grad_accum - 1)
            ids, tgt, tgt_cat, in_cat, mask, tgt2, mask2, cu, mx = loader.next_batch(
                win_T, regime, device, progress=progress, cooldown_start=args.cooldown_start
            )
            w_tok = mask * cat_lut[tgt_cat.long()]

            if ctx_blank_cur > 0.0:
                ctx_ok = (in_cat != 5) & (in_cat != 6) & (in_cat != 7) & (ids != ctok.eos_id)
                flip = (torch.rand(ids.shape, device=device) < ctx_blank_cur) & ctx_ok
                ids_in = torch.where(flip, blank_tok_id, ids)
            else:
                ids_in = ids

            h = model.hidden(ids_in, cu, mx)
            h_head = F.dropout(h, p=head_drop_p, training=True) if head_drop_p > 0.0 else h
            loss_main = StreamingChunkedCE.apply(
                h_head, W_eff, tgt, w_tok, args.ce_chunk, gW_buf, (micro > 0), conf_beta_cur, tgt_cat
            )
            loss_tot = loss_main * inv_ga
            loss_main_val += float(loss_main.detach().item()) * inv_ga

            if mtp_w > 0.0:
                with torch.no_grad():
                    next_e = model.embed_tokens(tgt)
                h_mtp = mtp_head(h, next_e)
                w_m2 = mask2 * cat_lut[tgt_cat.long()]
                loss_mtp = StreamingChunkedCE.apply(
                    h_mtp, W_eff, tgt2, w_m2, args.ce_chunk, None, False
                )
                loss_tot = loss_tot + (mtp_w * inv_ga) * loss_mtp
                loss_mtp_val += float(loss_mtp.detach().item()) * inv_ga

            if sync_grads[0]:
                if model.head_surface_rows is not None:
                    lexical.scatter_surface_grad_(gW_buf, model.head_surface_rows, gW_surf_tmp)
                gW_buf.mul_(inv_ga)
                model.lm_head.weight.grad = gW_buf
                if use_ddp:
                    op = dist.ReduceOp.AVG if use_nccl_avg else dist.ReduceOp.SUM
                    works["head"].append((gW_buf, dist.all_reduce(gW_buf, op=op, async_op=True)))

            loss_tot.backward()

        fb_scale = OM.fball_scale_schedule(
            progress,
            final_scale=float(args.fball_final_scale),
            cooldown_start=float(args.cooldown_start),
            min_lr_ratio=float(args.min_lr_ratio),
        )
        fb_head_scale = OM.fball_scale_schedule(
            progress,
            final_scale=float(args.fball_head_scale),
            cooldown_start=float(args.cooldown_start),
            min_lr_ratio=float(args.min_lr_ratio),
        )
        fb_emb_scale = (
            OM.fball_scale_schedule(
                progress,
                final_scale=float(args.fball_emb_scale),
                cooldown_start=float(args.cooldown_start),
                min_lr_ratio=float(args.min_lr_ratio),
            )
            if float(args.fball_emb_scale) > 0.0
            else 0.0
        )
        stats = opt.step(
            lr=eff_lr * lr_m,
            adam_lr=eff_adam_lr * lr_m,
            wd_emb=args.wd_emb * drop_s,
            fball_scale=fb_scale,
            fball_head_scale=fb_head_scale,
            fball_emb_scale=fb_emb_scale,
            wait=wait_group,
        )

        clk_ok_local = clock.stop() if _HAS_CLOCK else True
        if rank == 0:
            rank0_clk_ok = bool(clk_ok_local)
        step += 1
        tokens_seen += args.n_per_gpu * world * args.grad_accum

        if rank == 0 and (step == 1 or step % args.log_every == 0):
            wall_s = time.perf_counter() - T_WALL_START
            tps = tokens_seen / max(1e-3, time.perf_counter() - t_loop_start)
            mem_str = (
                f" peak={torch.cuda.max_memory_allocated(device)/(1024**3):.1f}GiB"
                if (use_cuda and step in (1, args.log_every))
                else ""
            )
            ex_str = (
                f" ex(a={loader.extra_bins_used['a']},b={loader.extra_bins_used['b']},p={loader.extra_bins_used['primary']})"
                if args.extra_enable
                else ""
            )
            print(
                f"[{tag}] step={step:5d} wall={wall_s:6.1f}s prog={progress:4.2f} T={win_T:5d} reg={regime} "
                f"loss={loss_main_val:.4f} mtp={loss_mtp_val:.4f} lr={eff_lr*lr_m:.5f} "
                f"gn={float(stats['gnorm_muon']):.2f}/{float(stats['gnorm_head']):.2f} "
                f"tok={tokens_seen/1e9:.3f}B ({tps/1e3:.1f}k tok/s) ep={loader.epoch}{ex_str}{mem_str}",
                flush=True,
            )

        if next_pema_idx < len(pema_marks) and progress >= pema_marks[next_pema_idx]:
            if rank == 0 and pema20 is not None:
                pema20.update(model, float(step))
                pema15.update(model, float(step))
            while next_pema_idx < len(pema_marks) and progress >= pema_marks[next_pema_idx]:
                next_pema_idx += 1

        if next_swa_idx < len(swa_marks) and progress >= swa_marks[next_swa_idx]:
            if rank == 0:
                swa_tracker.add_snapshot(model)
            while next_swa_idx < len(swa_marks) and progress >= swa_marks[next_swa_idx]:
                next_swa_idx += 1

        if progress >= next_probe_frac and (len(ctx["holdout_docs"]) > 0):
            v_bpb, v_ce = eval_probe_bpb(
                model, toks, cats, offs, ctok.pb_lens, ctx["holdout_docs"], args.seq_len, ctok.eos_id,
                device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
            )
            t_bpb, t_ce = eval_probe_bpb(
                model, toks, cats, offs, ctok.pb_lens, ctx["train_probe_docs"], args.seq_len, ctok.eos_id,
                device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
            )
            if rank == 0:
                print(
                    f"[{tag} probe prog={progress:.2f} step={step}] val_res1_bpb={v_bpb:.5f} (ce={v_ce:.4f}) "
                    f"train_res1_bpb={t_bpb:.5f} (ce={t_ce:.4f}) mem_gap={v_bpb - t_bpb:+.5f}",
                    flush=True,
                )
            while next_probe_frac <= progress + 1e-9:
                next_probe_frac += float(args.probe_every_frac)

    # Remove DDP hooks, restore eager blocks, fold SurfaceEmbedding, add final snapshot
    for h_rm in hook_handles:
        h_rm.remove()
    M.uncompile_blocks()
    if rank == 0 and swa_tracker is not None:
        swa_tracker.add_snapshot(model)
    if rank == 0 and pema20 is not None:
        pema20.update(model, float(max(1, step)))
        pema15.update(model, float(max(1, step)))
    model.fold_surface_rows()
    model.eval()

    holdout_docs = ctx["holdout_docs"]
    train_probe_docs = ctx["train_probe_docs"]
    final_val_bpb, final_val_ce = eval_probe_bpb(
        model, toks, cats, offs, ctok.pb_lens, holdout_docs, args.seq_len, ctok.eos_id,
        device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
    )
    final_tr_bpb, _ = eval_probe_bpb(
        model, toks, cats, offs, ctok.pb_lens, train_probe_docs, args.seq_len, ctok.eos_id,
        device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
    )
    final_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
    best_name = "final"
    best_val_bpb = final_val_bpb
    best_val_ce = final_val_ce
    best_sd_cpu = final_sd_cpu

    if rank == 0:
        print(
            f"[{tag} final] steps={step} tok={tokens_seen/1e9:.3f}B val_res1_bpb={final_val_bpb:.5f} "
            f"(ce={final_val_ce:.4f}) train_res1_bpb={final_tr_bpb:.5f} mem_gap={final_val_bpb - final_tr_bpb:+.5f}",
            flush=True,
        )

    n_snaps_t = torch.tensor([len(swa_tracker.snaps) if rank == 0 else 0], dtype=torch.int64, device=device)
    if use_ddp:
        dist.broadcast(n_snaps_t, src=0)
    n_snaps = int(n_snaps_t.item())

    if n_snaps >= 2 and len(holdout_docs) > 0:
        cands = []
        if n_snaps >= 12:
            cands.extend([
                (f"w{n_snaps}_sph", n_snaps, 1.0), (f"w{n_snaps}_sph07", n_snaps, 0.7), (f"w{n_snaps}_lin", n_snaps, 0.0),
                ("w10_sph", 10, 1.0), ("w10_sph07", 10, 0.7), ("w10_lin", 10, 0.0),
                ("w05_sph", 5, 1.0), ("w05_sph07", 5, 0.7), ("w05_lin", 5, 0.0),
            ])
        elif n_snaps >= 5:
            cands.extend([
                ("w10_sph", min(10, n_snaps), 1.0), ("w10_sph07", min(10, n_snaps), 0.7), ("w10_lin", min(10, n_snaps), 0.0),
                ("w05_sph", 5, 1.0), ("w05_sph07", 5, 0.7), ("w05_lin", 5, 0.0),
            ])
        else:
            cands.extend([
                (f"w{n_snaps}_sph", n_snaps, 1.0), (f"w{n_snaps}_sph07", n_snaps, 0.7), (f"w{n_snaps}_lin", n_snaps, 0.0),
            ])

        best_swa_name, best_swa_bpb, best_swa_ce, best_swa_sd = None, float("inf"), float("inf"), None
        for cname, win_k, sph_a in cands:
            if rank == 0:
                avg_sd = swa_tracker.build_average(win_k, sphere_alpha=sph_a)
                model.load_state_dict(avg_sd)
            if use_ddp:
                for p in model.parameters():
                    dist.broadcast(p.data, src=0)
            c_bpb, c_ce = eval_probe_bpb(
                model, toks, cats, offs, ctok.pb_lens, holdout_docs, args.seq_len, ctok.eos_id,
                device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
            )
            if rank == 0:
                print(f"[{tag} swa {cname}] val_res1_bpb={c_bpb:.5f} (ce={c_ce:.4f}) delta={c_bpb - final_val_bpb:+.5f}", flush=True)
                better_swa = (
                    (math.isfinite(c_bpb) and (not math.isfinite(best_swa_bpb) or c_bpb < best_swa_bpb))
                    or ((not math.isfinite(c_bpb)) and (not math.isfinite(best_swa_bpb)) and math.isfinite(c_ce) and c_ce < best_swa_ce)
                )
                if better_swa:
                    best_swa_bpb, best_swa_ce, best_swa_name = c_bpb, c_ce, cname
                    best_swa_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                better = (
                    (math.isfinite(c_bpb) and (not math.isfinite(best_val_bpb) or c_bpb < best_val_bpb))
                    or ((not math.isfinite(c_bpb)) and (not math.isfinite(best_val_bpb)) and math.isfinite(c_ce) and c_ce < best_val_ce)
                )
                if better:
                    best_val_bpb, best_val_ce, best_name = c_bpb, c_ce, cname
                    best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Evaluate `blend_swa_final` (0.5 * best_swa + 0.5 * final, sphere / sph07 / linear; sr-34 6/8 & sr-28 sph07)
        has_bswa = torch.tensor([1 if (rank == 0 and best_swa_sd is not None) else 0], dtype=torch.int32, device=device)
        if use_ddp:
            dist.broadcast(has_bswa, src=0)
        if int(has_bswa.item()) == 1:
            for bname, sph_a in (
                (f"blend_{best_swa_name}_sph", 1.0),
                (f"blend_{best_swa_name}_sph07", 0.7),
                (f"blend_{best_swa_name}_lin", 0.0),
            ):
                if rank == 0:
                    bl_sd = swa_tracker.build_blend(best_swa_sd, final_sd_cpu, alpha=0.5, sphere_alpha=sph_a)
                    model.load_state_dict(bl_sd)
                if use_ddp:
                    for p in model.parameters():
                        dist.broadcast(p.data, src=0)
                b_bpb, b_ce = eval_probe_bpb(
                    model, toks, cats, offs, ctok.pb_lens, holdout_docs, args.seq_len, ctok.eos_id,
                    device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
                )
                if rank == 0:
                    print(f"[{tag} swa {bname}] val_res1_bpb={b_bpb:.5f} (ce={b_ce:.4f}) delta={b_bpb - final_val_bpb:+.5f}", flush=True)
                    better = (
                        (math.isfinite(b_bpb) and (not math.isfinite(best_val_bpb) or b_bpb < best_val_bpb))
                        or ((not math.isfinite(b_bpb)) and (not math.isfinite(best_val_bpb)) and math.isfinite(b_ce) and b_ce < best_val_ce)
                    )
                    if better:
                        best_val_bpb, best_val_ce, best_name = b_bpb, b_ce, bname
                        best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # OOS-gated EDM2 Power-EMA candidates (gamma=1.94 & gamma=2.84, full/0.7 Frobenius-sphere retracted & linear)
    n_pema_t = torch.tensor([pema20.n_updates if (rank == 0 and pema20 is not None) else 0], dtype=torch.int64, device=device)
    if use_ddp:
        dist.broadcast(n_pema_t, src=0)
    if int(n_pema_t.item()) >= 2 and len(holdout_docs) > 0:
        for pname, p_obj, sph_a in (
            ("pema20_sph", pema20, 1.0),
            ("pema20_sph07", pema20, 0.7),
            ("pema15_sph", pema15, 1.0),
            ("pema15_sph07", pema15, 0.7),
            ("pema20_lin", pema20, 0.0),
        ):
            if rank == 0:
                p_sd = p_obj.build(sphere_alpha=sph_a)
                model.load_state_dict(p_sd)
            if use_ddp:
                for p in model.parameters():
                    dist.broadcast(p.data, src=0)
            p_bpb, p_ce = eval_probe_bpb(
                model, toks, cats, offs, ctok.pb_lens, holdout_docs, args.seq_len, ctok.eos_id,
                device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
            )
            if rank == 0:
                print(f"[{tag} pema {pname}] val_res1_bpb={p_bpb:.5f} (ce={p_ce:.4f}) delta={p_bpb - final_val_bpb:+.5f}", flush=True)
                better = (
                    (math.isfinite(p_bpb) and (not math.isfinite(best_val_bpb) or p_bpb < best_val_bpb))
                    or ((not math.isfinite(p_bpb)) and (not math.isfinite(best_val_bpb)) and math.isfinite(p_ce) and p_ce < best_val_ce)
                )
                if better:
                    best_val_bpb, best_val_ce, best_name = p_bpb, p_ce, pname
                    best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    save_sd_cpu = None
    if rank == 0 and best_sd_cpu is not None:
        save_sd_cpu = {k: (v.to(torch.bfloat16) if v.ndim == 2 else v.float()).cpu() for k, v in best_sd_cpu.items()}

    info = {
        "tag": tag,
        "cfg": cfg,
        "params": pc,
        "flops": fl,
        "steps": step,
        "tokens_seen": tokens_seen,
        "selected": best_name,
        "final_val_res1_bpb": final_val_bpb if math.isfinite(final_val_bpb) else None,
        "best_val_res1_bpb": best_val_bpb if math.isfinite(best_val_bpb) else None,
        "final_train_res1_bpb": final_tr_bpb if math.isfinite(final_tr_bpb) else None,
        "member_wall_s": round(time.perf_counter() - t_loop_start, 2),
    }

    # Release all training VRAM cleanly before next member or calibration
    del opt, mtp_head, gW_buf, works, loader, swa_tracker, pema20, pema15, model, best_sd_cpu, final_sd_cpu
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    if args.compile and use_cuda:
        torch._dynamo.reset()

    return save_sd_cpu, info


def main():
    args = parse()
    pre_rank = int(os.environ.get("RANK", "0"))
    pre_world = int(os.environ.get("WORLD_SIZE", "1"))

    # 1. Pre-CUDA 64-worker fused setup BEFORE CUDA/NCCL init
    setup_info = TU.run_pre_cuda_fused_setup(args, pre_rank=pre_rank)

    # 2. Initialize distributed & device
    use_cuda = torch.cuda.is_available()
    use_ddp = pre_world > 1
    if use_ddp:
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank, world = 0, 1

    if use_cuda:
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    # Load fitted tokenizer + memory-mapped arrays
    tmp_dir = setup_info["tmp_dir"]
    ctok = TU.CopyTikTok.load(setup_info["tok_path"])
    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(setup_info["total_toks"],))
    cats = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(setup_info["total_toks"],))
    offs = np.load(os.path.join(tmp_dir, "offs.npy"))
    prompt_hashes = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
    sess_hashes = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))
    p_inc_plat = np.load(os.path.join(tmp_dir, "p_inc_plat.npy"))
    p_inc_cool = np.load(os.path.join(tmp_dir, "p_inc_cool.npy"))
    repo_ids = np.load(os.path.join(tmp_dir, "repo_ids.npy"))
    holdout_docs = list(setup_info["holdout_docs"])
    holdout_pool = list(setup_info.get("holdout_pool", holdout_docs))
    train_probe_docs = list(setup_info["train_probe_docs"])
    holdout_set = set(holdout_pool)
    meta_pending = bool(setup_info.get("meta_pending", False))
    meta_scanner = setup_info.get("_meta_scanner", None) if rank == 0 else None
    final_doc_indices = setup_info.get("_final_doc_indices", None) if rank == 0 else None

    s_rows = None
    if args.use_surface_emb or args.use_surf_head:
        canon_lut, _ = TU.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
        s_rows = lexical.surface_rows(ctok.pb, canon_lut, specials=ctok._special_id_set)

    _sp_ids = ctok.encode(" ")
    blank_tok_id = int(_sp_ids[0]) if (_sp_ids and int(_sp_ids[0]) != int(ctok.eos_id)) else (0 if int(ctok.eos_id) != 0 else 1)

    pmi_uv = None
    if args.pmi_rank > 0:
        t_pmi = time.perf_counter()
        eff_r = min(int(args.pmi_rank), int(args.hidden) // 2, int(ctok.vocab_size) - 2)
        if eff_r > 0:
            pmi_ok = torch.zeros(1, dtype=torch.int32, device=device)
            u_cpu = v_cpu = None
            if rank == 0:
                try:
                    u_cpu, v_cpu = TU.compute_directed_pmi_svd(
                        toks,
                        offs,
                        holdout_set,
                        vocab_size=int(ctok.vocab_size),
                        eos_id=int(ctok.eos_id),
                        rank=eff_r,
                        max_toks=int(args.pmi_max_toks),
                        min_count=2,
                        shift_k=1.0,
                        seed=int(args.seed),
                        device=device,
                    )
                    pmi_ok[0] = 1
                except Exception as e:
                    traceback.print_exc()
                    print(f"[pmi] EXCEPTION={type(e).__name__}: {e} (falling back to pmi_uv=None)", flush=True)
                    pmi_ok[0] = 0
            if use_ddp:
                dist.broadcast(pmi_ok, src=0)
            if int(pmi_ok.item()) == 1:
                if rank != 0:
                    u_cpu = torch.empty((int(ctok.vocab_size), eff_r), dtype=torch.float32)
                    v_cpu = torch.empty((int(ctok.vocab_size), eff_r), dtype=torch.float32)
                if use_ddp:
                    u_dev = u_cpu.to(device)
                    v_dev = v_cpu.to(device)
                    dist.broadcast(u_dev, src=0)
                    dist.broadcast(v_dev, src=0)
                    u_cpu, v_cpu = u_dev.cpu(), v_dev.cpu()
                pmi_uv = (u_cpu, v_cpu)
                if rank == 0:
                    print(
                        f"[pmi] Directed +1 PPMI SVD rank={eff_r} computed in {time.perf_counter()-t_pmi:.2f}s "
                        f"(rms_u={u_cpu.pow(2).mean().sqrt():.4f} rms_v={v_cpu.pow(2).mean().sqrt():.4f})",
                        flush=True,
                    )

    train_dir, _ = TU.resolve_train_and_tokenizer(args.data)
    extra_dir = os.path.join(tmp_dir, "extra_shards")
    holdout_repo_keys = list(setup_info.get("holdout_repo_keys", []))
    extra_streamer = None
    extra_started = False
    if args.extra_enable and (not meta_pending):
        extra_started = True
        if rank == 0:
            try:
                extra_streamer = ES.AsyncExtraStreamer(
                    data_dir=train_dir,
                    tok_path=setup_info["tok_path"],
                    extra_dir=extra_dir,
                    exclude_repos=set(holdout_repo_keys),
                    shard_toks=int(args.extra_shard_toks),
                    max_toks_a=int(args.extra_max_toks_a),
                    max_toks_b_each=int(args.extra_max_toks_b_each),
                    enable_b=bool(args.extra_enable_b),
                    enable_c=bool(args.extra_enable_c),
                    max_workers=int(args.extra_workers),
                )
                print(
                    f"[extra] launched {len(extra_streamer.procs)} spawn workers at startup "
                    f"(excl_repos={len(holdout_repo_keys)} shard_toks={args.extra_shard_toks/1e6:.1f}M "
                    f"enable_b={int(bool(args.extra_enable_b))} enable_c={int(bool(args.extra_enable_c))})",
                    flush=True,
                )
            except Exception as e:
                traceback.print_exc()
                print(f"[extra] startup launch EXCEPTION={type(e).__name__}: {e} (continuing primary-only)", flush=True)
                extra_streamer = None

    ctx = {
        "ctok": ctok,
        "tok_path": setup_info["tok_path"],
        "train_dir": train_dir,
        "toks": toks,
        "cats": cats,
        "offs": offs,
        "prompt_hashes": prompt_hashes,
        "sess_hashes": sess_hashes,
        "p_inc_plat": p_inc_plat,
        "p_inc_cool": p_inc_cool,
        "repo_ids": repo_ids,
        "holdout_docs": holdout_docs,
        "holdout_pool": holdout_pool,
        "holdout_repo_keys": holdout_repo_keys,
        "train_probe_docs": train_probe_docs,
        "holdout_set": holdout_set,
        "meta_pending": meta_pending,
        "meta_scanner": meta_scanner,
        "final_doc_indices": final_doc_indices,
        "s_rows": s_rows,
        "blank_tok_id": blank_tok_id,
        "pmi_uv": pmi_uv,
        "extra_dir": extra_dir,
        "extra_shards": {"a": [], "b": []},
        "extra_streamer": extra_streamer,
        "extra_started": extra_started,
    }

    # Budget accounting (wall-clock anchored at T_WALL_START + nanotb.clock)
    if _HAS_CLOCK:
        clock.init(args.out)
        clk_budget = float(clock.budget_seconds())
    else:
        clk_budget = float("inf")

    if args.budget_s > 0.0:
        total_budget_s = float(args.budget_s)
    elif math.isfinite(clk_budget):
        total_budget_s = clk_budget
    else:
        total_budget_s = 21580.0

    use_k2 = bool(args.k2)
    margin_s = float(args.scoring_margin_s)
    if total_budget_s <= 950.0:
        margin_s = min(margin_s, 120.0) if args.scoring_margin_s == 520.0 else max(margin_s, 95.0)
    elif total_budget_s <= 4000.0 and not use_k2:
        margin_s = min(margin_s, 200.0) if args.scoring_margin_s == 520.0 else max(margin_s, 180.0)
    elif total_budget_s >= 10000.0:
        margin_s = max(margin_s, 420.0 if use_k2 else 260.0)
    train_wall_cap_s = max(30.0, total_budget_s - margin_s)

    if rank == 0:
        print(
            f"[setup] {setup_info['setup_total_s']}s (fit={setup_info['fit_s']}s retok={setup_info['retok_s']}s "
            f"meta={setup_info['meta_s']}s has_meta={setup_info['has_meta']} meta_pending={meta_pending} "
            f"docs={setup_info['n_docs']}/{setup_info['n_total_docs']} "
            f"toks={setup_info['total_toks']/1e9:.3f}B V={ctok.vocab_size} eos={ctok.eos_id})",
            flush=True,
        )
        print(
            f"[budget] k2={int(use_k2)} total={total_budget_s:.0f}s margin={margin_s:.0f}s train_cap={train_wall_cap_s:.0f}s "
            f"N_per_gpu={args.n_per_gpu} grad_accum={args.grad_accum} B_eff={args.n_per_gpu * world * args.grad_accum:,} "
            f"holdout={len(holdout_docs)} train_probe={len(train_probe_docs)}",
            flush=True,
        )

    cfg0 = _build_member_cfg(args, ctok, wide=False)
    setup_done_s = time.perf_counter() - T_WALL_START

    if not use_k2:
        # Single-member mode (e.g., [C][15m] / [C][60m])
        sd0, info0 = train_one_member(
            "m0_deep", cfg0, args.seed, 1.0, train_wall_cap_s,
            args, ctx, device, rank, world, use_ddp, use_cuda,
        )

        # Unseen-repo `val_res1` OOS temperature calibration folded into lm_head.weight (0ms eval cost)
        m0_eval = M.Inkling2Mini(cfg0).to(device)
        if rank == 0:
            m0_eval.load_state_dict(sd0)
        if use_ddp:
            for p in m0_eval.parameters():
                dist.broadcast(p.data, src=0)
        tau0, bpb_raw, bpb_cal = calibrate_single_tau_val_res1(
            m0_eval, toks, cats, offs, ctok.pb_lens, ctx["holdout_docs"], args.seq_len, ctok.eos_id,
            device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
        )
        final_err = torch.zeros(1, dtype=torch.int32, device=device)
        if rank == 0:
            try:
                print(f"[calib m0] tau={tau0:.4f} raw_bpb={bpb_raw:.5f} cal_bpb={bpb_cal:.5f} delta={bpb_cal - bpb_raw:+.5f}", flush=True)
                if abs(tau0 - 1.0) > 1e-6:
                    with torch.no_grad():
                        m0_eval.lm_head.weight.mul_(1.0 / tau0)
                save_sd = {k: (v.to(torch.bfloat16) if v.ndim == 2 else v.float()).cpu() for k, v in m0_eval.state_dict().items()}
                torch.save(save_sd, os.path.join(args.out, "model.pt"))
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "arch": "inkling2_mini_c",
                            "model": cfg0,
                            "params": info0["params"],
                            "flops": info0["flops"],
                            "steps": info0["steps"],
                            "tokens_seen": info0["tokens_seen"],
                            "selected": info0["selected"],
                            "tau": float(tau0),
                            "final_val_res1_bpb": info0["final_val_res1_bpb"],
                            "best_val_res1_bpb": info0["best_val_res1_bpb"],
                            "cal_val_res1_bpb": bpb_cal if math.isfinite(bpb_cal) else None,
                            "final_train_res1_bpb": info0["final_train_res1_bpb"],
                            "wall_s": round(time.perf_counter() - T_WALL_START, 2),
                        },
                        f,
                        indent=2,
                    )
            except Exception as e:
                traceback.print_exc()
                print(f"[save m0] EXCEPTION={type(e).__name__}: {e}", flush=True)
                final_err[0] = 1
        del m0_eval, sd0
    else:
        # Pure-Static K=2 Heterogeneous Wide+Deep Ensemble (Deep24L48v_D1024 + Wide12L24v_D1536)
        cfg1 = _build_member_cfg(args, ctok, wide=True)
        cal_reserve_s = 35.0 if args.max_steps == 0 else 0.0
        train_end_s = max(setup_done_s + 20.0, train_wall_cap_s - cal_reserve_s)
        frac0 = min(max(float(args.k2_frac0), 0.25), 0.75)
        m0_cap_s = setup_done_s + frac0 * (train_end_s - setup_done_s) if args.max_steps == 0 else train_wall_cap_s

        sd0, info0 = train_one_member(
            "m0_deep", cfg0, args.seed, 1.0, m0_cap_s,
            args, ctx, device, rank, world, use_ddp, use_cuda,
        )
        sd1, info1 = train_one_member(
            "m1_wide", cfg1, args.seed + 1009, float(args.k2_wide_lr_scale), train_end_s,
            args, ctx, device, rank, world, use_ddp, use_cuda,
        )

        # Joint unseen-repo `val_res1` OOS calibration of (w0, tau0, tau1) + holdout-gated `beta_geo`
        m0_eval = M.Inkling2Mini(cfg0).to(device)
        m1_eval = M.Inkling2Mini(cfg1).to(device)
        if rank == 0:
            m0_eval.load_state_dict(sd0)
            m1_eval.load_state_dict(sd1)
        if use_ddp:
            for p in m0_eval.parameters():
                dist.broadcast(p.data, src=0)
            for p in m1_eval.parameters():
                dist.broadcast(p.data, src=0)

        cal = calibrate_k2_val_res1(
            [m0_eval, m1_eval], toks, cats, offs, ctok.pb_lens, ctx["holdout_docs"], args.seq_len, ctok.eos_id,
            device, rank, world, use_ddp, chunk=args.ce_chunk, max_wins_per_doc=args.probe_max_wins,
            beta_geo_gate=args.k2_beta_geo_gate,
        )
        final_err = torch.zeros(1, dtype=torch.int32, device=device)
        if rank == 0:
            try:
                print(
                    f"[calib k2] m0={cal.get('bpb_m0', float('nan')):.5f}(raw={cal.get('bpb_m0_raw', float('nan')):.5f},t={cal.get('tau0_single', 1.0):.3f}) "
                    f"m1={cal.get('bpb_m1', float('nan')):.5f}(raw={cal.get('bpb_m1_raw', float('nan')):.5f},t={cal.get('tau1_single', 1.0):.3f}) "
                    f"k2_lin={cal.get('bpb_lin', float('nan')):.5f} k2_hyb(bg={cal.get('cand_bg', 0.0):.2f})={cal.get('bpb_hyb', float('nan')):.5f} "
                    f"-> selected(w0={cal['w0']:.3f}, t0={cal['tau0']:.3f}, t1={cal['tau1']:.3f}, bg={cal['beta_geo']:.2f})={cal['bpb_k2']:.5f}",
                    flush=True,
                )
                torch.save(sd0, os.path.join(args.out, "model_0.pt"))
                torch.save(sd1, os.path.join(args.out, "model_1.pt"))
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "arch": "inkling2_mini_c_k2",
                            "ensemble": {
                                "members": [
                                    {
                                        "name": "m0_deep",
                                        "ckpt": "model_0.pt",
                                        "weight": float(cal["w0"]),
                                        "tau": float(cal["tau0"]),
                                        "model": cfg0,
                                    },
                                    {
                                        "name": "m1_wide",
                                        "ckpt": "model_1.pt",
                                        "weight": float(1.0 - cal["w0"]),
                                        "tau": float(cal["tau1"]),
                                        "model": cfg1,
                                    },
                                ],
                                "beta_geo": float(cal["beta_geo"]),
                                "seq_len": int(args.seq_len),
                            },
                            "member_info": [info0, info1],
                            "calibration": {k: (v if (isinstance(v, float) and math.isfinite(v)) else None) if isinstance(v, float) else v for k, v in cal.items()},
                            "wall_s": round(time.perf_counter() - T_WALL_START, 2),
                        },
                        f,
                        indent=2,
                    )
            except Exception as e:
                traceback.print_exc()
                print(f"[save k2] EXCEPTION={type(e).__name__}: {e}", flush=True)
                final_err[0] = 1
        del m0_eval, m1_eval, sd0, sd1

    # Clean up pre-CUDA sentinel & run Spec 8.2 self-check on rank 0 (guarded before barrier -> 0 collective hangs)
    if rank == 0 and int(final_err.item()) == 0:
        try:
            run_tag = os.environ.get("MASTER_PORT", "29500")
            sent_p = os.path.join(args.out, f".pre_cuda_setup_{run_tag}.json")
            if os.path.isfile(sent_p):
                try:
                    os.unlink(sent_p)
                except OSError:
                    pass

            m_chk = M.load(args.out, device)
            sample_s = '<|start_header_id|>assistant<|end_header_id|>\n<tool_call>{"name":"bash","arguments":{"cmd":"ls -la"}}</tool_call>'
            s_ids = m_chk.tokenize(sample_s)
            assert m_chk.detokenize(s_ids) == sample_s, "Self-check detokenize roundtrip failed!"
            t_len = min(64, max(8, len(s_ids)))
            x1 = torch.tensor([s_ids[:t_len]], dtype=torch.long, device=device)
            x2 = x1.clone()
            x2[0, t_len // 2:] = (x2[0, t_len // 2:] + 7) % cfg0["vocab"]
            y1 = m_chk.logits(x1)
            y2 = m_chk.logits(x2)
            y1b = m_chk.logits(x1)
            cau = float((y1[:, :t_len // 2] - y2[:, :t_len // 2]).abs().max().item())
            st = float((y1 - y1b).abs().max().item())
            assert torch.isfinite(y1).all(), "Self-check found non-finite logits!"
            assert cau < 1e-4, f"Self-check causality failed: cau={cau}"
            assert st == 0.0, f"Self-check statelessness failed: st={st}"
            print(
                f"[saved] k2={int(use_k2)} self_check(roundtrip=True cau={cau:.3e} st={st:.3e}) "
                f"total_wall={time.perf_counter() - T_WALL_START:.1f}s",
                flush=True,
            )
        except Exception as e:
            traceback.print_exc()
            print(f"[self-check] EXCEPTION={type(e).__name__}: {e}", flush=True)
            final_err[0] = 1

    if rank == 0 and ctx.get("extra_streamer") is not None:
        try:
            ctx["extra_streamer"].stop()
        except Exception:
            pass
    if rank == 0 and meta_scanner is not None:
        meta_scanner.close()
    if use_ddp:
        dist.broadcast(final_err, src=0)
        dist.barrier()
    if rank == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()
    if int(final_err.item()) != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
