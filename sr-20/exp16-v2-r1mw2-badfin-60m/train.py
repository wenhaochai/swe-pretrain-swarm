"""data_ref_v2 trainer: sr-16's data_ref v1 recipe (nanotb/381) on a 12-layer unlooped Inkling 2 Mini with the nanotb/463
kernels (`inkling_attn_fused` SPLIT_FAR, `inkling_attnres_v2`, `inkling_sconv`, `inkling_static_sconv`, `inkling_ckpt`)
+ `SublayerScale(2.0, 0.5)` + `<eos>`-Isolated `SmearGate` + `SystemBodyMacro` `IsoHomoCopyTikTok` + `DualSurface`
+ 396-CTA BF16 SMEM `HomoConj-CE` + `TF-MTP-{2,3}` + ZeRO-1 `ShardedInklingMuonH` (`FBall` + `RowEq-AdamH` + WSD + `Power-EMA` + `SWA` + `1/tau*`)
+ Dataset-Agnostic Pass-Gated `/data/train/extra/` Streaming (`extra_stream.py`).
"""
import os
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

# Compliance Fix #5 + RECENT_FAILURES N0: Per-rank isolated /tmp JIT + TMPDIR caches with explicit chmod 0755
# BEFORE `import torch` / `triton` / `tokenizers` (judge.py pre-sets env vars so setdefault was a no-op, and
# Apptainer fuse-overlayfs 1.16 leaves ovl_ino->mode=0 without explicit os.chmod).
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getppid()}_r{_local_rank_env}"
os.makedirs(_jit_root, mode=0o755, exist_ok=True)
try:
    os.chmod(_jit_root, 0o755)
except OSError:
    pass
for _env_k, _sub_d in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
    ("CUDA_CACHE_PATH", "nv"),
):
    _sub_p = os.path.join(_jit_root, _sub_d)
    os.makedirs(_sub_p, mode=0o755, exist_ok=True)
    try:
        os.chmod(_sub_p, 0o755)
    except OSError:
        pass
    os.environ[_env_k] = _sub_p
os.environ["TMPDIR"] = _jit_root
tempfile.tempdir = _jit_root
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_n_aff_boot = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 16)
os.environ["RAYON_NUM_THREADS"] = str(max(4, min(12, _n_aff_boot // 4)))

import argparse
import atexit as _atexit
import collections
import gc
import glob
import hashlib
import heapq
import json
import math
import pickle
import queue
import re
import shutil
import subprocess
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import cuda_kernels as CK
import lexical as LEX
import model as M
import optim_zero1 as OZ
import eval_utils as PS
import source_bytes as SB
try:
    import inkling_sconv
except ImportError:
    inkling_sconv = None
try:
    import inkling_static_sconv
except ImportError:
    inkling_static_sconv = None
try:
    import inkling_ckpt
except ImportError:
    inkling_ckpt = None
try:
    import extra_stream as ES
except ImportError:
    ES = None

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_EXIT_CODE_B = re.compile(rb"exit code\s+(-?\d+)", re.I)
_NUM_LINE_B = re.compile(rb"\n\s*\d+\t")


def _detect_tool_turn_failure(head_b: bytes, tail_b: bytes) -> bool:
    ex_m = list(_EXIT_CODE_B.finditer(tail_b))
    if ex_m:
        try:
            if int(ex_m[-1].group(1)) != 0:
                return True
        except ValueError:
            pass
    if head_b.startswith((b"<tool_response>ERROR:", b"<tool_response>\nERROR:", b"ERROR:", b"\nERROR:")):
        return True
    if (
        b"=== FAILURES ===" in tail_b
        or b"\nFAILED " in tail_b
        or b"Traceback (most recent call last):" in tail_b
    ):
        tail_end = tail_b[-320:].lower()
        if (b"passed" not in tail_end or b"failed" in tail_end) and not _NUM_LINE_B.search(head_b):
            return True
    return False


def _truncate_res0_session_text(s: str, keep_frac: float = 0.55) -> str:
    """Truncates `resolved==0` sessions cleanly at an `<|eot_id|>` boundary after the clean repo-exploration prefix,
    retaining 100% of repository diversity while stripping wrong late patches and unresolved final `finish` turns."""
    eots = []
    pos = 0
    tag = "<|eot_id|>"
    tlen = len(tag)
    while True:
        idx = s.find(tag, pos)
        if idx < 0:
            break
        eots.append(idx + tlen)
        pos = idx + tlen
    if len(eots) <= 4:
        return s
    # Keep up to `keep_frac` of turns (minimum 4 turns: sys + user + >=1 asst/tool pair; strip final wrong finish turn)
    k_turn = max(4, min(len(eots) - 1, int(round(len(eots) * keep_frac))))
    # Prefer ending on a completed `tool` turn `<|eot_id|>` if k_turn lands on assistant
    cut = eots[k_turn - 1]
    return s[:cut] if cut >= 512 else s
REPO_RE = re.compile(
    r"(?:^|\s|[\"'(/`])(?:testbed/)?([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+(?:-\d+)?)",
    re.MULTILINE,
)
CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=1024)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--window_pattern", type=str, default="SSSSSL")
    ap.add_argument("--window_schedule", type=str, default="")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--attn_res_block", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--split_checkpoint_loop", type=int, default=1)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3,
                    help="5:1 Full-32K placement: 3=BlockAttnRes l%3==0 boundaries (L3,L9,L15[,L21]), 5=stock (L5,L11,L17[,L23])")
    ap.add_argument("--use_split_band", type=int, default=1,
                    help="unused since data_ref_v2: full layers always split band/far inside inkling_attn_fused (SPLIT_FAR)")
    ap.add_argument("--use_smear", type=int, default=1,
                    help="1=enable <eos>-isolated Pre-Layer-0 SmearGate (sr-11 #07fe188)")
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1,
                    help="1=enable Post-Sublayer Decoupled Gain Rebalancing SublayerScale(2.0, 0.5) (sr-50 #5888509)")
    ap.add_argument("--attn_out_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_out_scale_init", type=float, default=0.5)
    ap.add_argument("--preflight", type=int, default=1)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=0)
    ap.add_argument("--use_ptr_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--wsd_shape", type=str, default="linear",
                    help="WSD decay curve: 'linear' (10:00 UTC owner directive default) or '1msqrt'")
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Sampler: `sr37` (within-repo PPS) or `tmsars` (target-matched stratified anti-repetition)
    ap.add_argument("--sampler_mode", type=str, default="sr37")
    ap.add_argument("--tmsars_res0_rel", type=float, default=0.80)
    ap.add_argument("--tmsars_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--tmsars_dup_rel", type=float, default=0.35)
    ap.add_argument("--tmsars_repo_alpha", type=float, default=0.25)
    ap.add_argument("--adaptive_multi_win", type=int, default=0)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--max_wins_per_sess", type=int, default=2,
                    help="Max <tool_args>-positive windows per >T session per epoch when one_win_per_sess=1 (1=single window)")
    ap.add_argument("--res1_mw_only", type=int, default=1,
                    help="1=restrict multi-window extraction (k_target > 1) strictly to resolved != 0 primary sessions")
    ap.add_argument("--mw_dedup_sf", type=int, default=1,
                    help="1=advance multi-window warmup sf >= prev_hi - lo so intra-epoch target tokens never overlap")
    ap.add_argument("--res0_loop_trunc", type=int, default=2,
                    help="Post-retok zero-GPU-wait resolved==0 loop/stagnation/bad-finish truncation (0=off, 1=v2_loop_cap50, 2=badfin)")
    ap.add_argument("--fix_val_order", type=int, default=1,
                    help="1=preserve res==1-first shuffled order in val_doc_ids instead of sorting by doc index")
    ap.add_argument("--ctx_warmup", type=int, default=2730)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--uninvert_sampler", type=int, default=1,
                    help="1=drop /mean_q[repo] inversion in compute_selection_plan so res0_rel applies to res0-only repos")
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    ap.add_argument("--sub10_proxy", type=int, default=0,
                    help="1=train strictly on canonical [B][15m-sub10] subset: sha1(repo_key).hexdigest().endswith('0')")
    # Zero-stall async /data/train/extra/ streaming with pass-gated start & WSD cooldown back to 100% /data/train
    ap.add_argument("--extra_enable", type=int, default=1,
                    help="1=enable zero-stall async /data/train/extra/ streaming with WSD anneal to 0.0 before cooldown/SWA")
    ap.add_argument("--extra_subsets", type=str, default="auto")
    ap.add_argument("--extra_start_frac", type=float, default=0.25)
    ap.add_argument("--extra_ramp_frac", type=float, default=0.05)
    ap.add_argument("--extra_p_max", type=float, default=0.30)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.76)
    ap.add_argument("--extra_workers", type=int, default=2)
    ap.add_argument("--extra_stride", type=int, default=2)
    ap.add_argument("--extra_require_res1", type=int, default=1)
    ap.add_argument("--extra_require_think", type=int, default=1)
    ap.add_argument("--extra_max_wins", type=int, default=1,
                    help="Max disjoint <tool_args>-positive windows per >T extra trajectory (1=single window)")
    ap.add_argument("--extra_dedup_sf", type=int, default=0,
                    help="1=advance multi-window warmup sf >= prev_end - off in ExtraWindowStream")
    ap.add_argument("--fball_final_scale", type=float, default=1.0,
                    help="Norm-preserving ShardedInklingMuonH final radius (1.0 per 10:00 UTC owner directive)")
    ap.add_argument("--use_in_surface", type=int, default=1,
                    help="1=enable compile-away 4-channel DualSurface input embedding (`InSurface`)")
    ap.add_argument("--use_surf_head", type=int, default=1,
                    help="1=enable compile-away 4-channel DualSurface lm_head (`SurfHead`)")
    ap.add_argument("--head_row_eq", type=float, default=0.15,
                    help="RowEq-AdamH radial restoring strength on token-private lm_head slice (0=off)")
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=4200)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--tok_pat", type=str, default="iso_homo",
                    help="iso_homo=stock M.ISO_HOMO_COPY_BPE_PAT; snake_qfix=snake_case+quote-boundary regex")
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.60)
    ap.add_argument("--anneal_end", type=float, default=1.0,
                    help="Clock fraction at which auxiliary category weight annealing finishes (1.0=end of run; 0.77=stationary before PEMA/SWA)")
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--cal_end", type=float, default=0.0,
                    help="If >0, clock fraction at which w_args_synth/w_args_copy calibration to 1.0 finishes (0.0=stage2_end+0.20)")
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    # Group B Anti-Memorization Regularization + Shard-Local Dense SWA/Dual-EMA (pure Hyperball trunk)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--h_drop", type=float, default=0.0)
    ap.add_argument("--mlp_drop", type=float, default=0.0)
    ap.add_argument("--drop_path", type=float, default=0.0)
    ap.add_argument("--drop_anneal_start", type=float, default=0.82)
    ap.add_argument("--drop_anneal_end", type=float, default=1.0,
                    help="Clock fraction at which dropout finishes annealing to 0.0 (1.0=end of run; 0.77=0 before PEMA/SWA)")
    ap.add_argument("--z_loss", type=float, default=0.0,
                    help="Fused SM90 CE Logit Z-Loss coefficient (0.0 for <=1-epoch 60m runs per DEAD_ENDS)")
    ap.add_argument("--neftune_eta", type=float, default=0.0,
                    help="Length-invariant RMS NEFTune noise scale annealed linearly to 0 at --neftune_anneal_end")
    ap.add_argument("--neftune_anneal_end", type=float, default=0.56)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--muon_wd", type=float, default=0.0)
    ap.add_argument("--head_wd", type=float, default=0.0)
    ap.add_argument("--wd_efolds_per_epoch", type=float, default=0.0)
    ap.add_argument("--wd_emb_mult", type=float, default=2.0)
    ap.add_argument("--anneal_min_dead", type=float, default=0.15)
    ap.add_argument("--win_jitter", type=int, default=0)
    ap.add_argument("--phase2_frac", type=float, default=0.0)
    ap.add_argument("--p1_tier_a_frac", type=float, default=1.0)
    ap.add_argument("--p1_res0_rel", type=float, default=0.60)
    ap.add_argument("--p1_dup_rel", type=float, default=0.45)
    ap.add_argument("--p1_repo_alpha", type=float, default=0.35)
    ap.add_argument("--p1_one_win", type=int, default=0)
    ap.add_argument("--swa_k", type=int, default=0)
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa_late_start", type=float, default=0.88)
    ap.add_argument("--ema_every", type=int, default=4)
    ap.add_argument("--ema_start", type=float, default=0.77)
    ap.add_argument("--ema_beta_fast", type=float, default=0.94)
    ap.add_argument("--ema_beta_slow", type=float, default=0.98)
    ap.add_argument("--power_ema_gamma", type=float, default=2.50,
                    help="If >0, exact finite-sample EDM2 Power-EMA weight m^gamma over post-extra cooldown snapshots")
    ap.add_argument("--gap_probe_docs", type=int, default=32)
    ap.add_argument("--eval_curve", type=int, default=0,
                    help="1=enable mid-training [0.25,0.50,0.75] gap_probe curve; 0=skip mid-run evals in speedrun")
    ap.add_argument("--fold_val_temp", type=int, default=1)
    ap.add_argument("--val_res1_only", type=int, default=1)
    ap.add_argument("--paired_suite", type=str, default="")
    ap.add_argument("--b1_layers", type=int, default=16)
    ap.add_argument("--b1_hidden", type=int, default=768)
    ap.add_argument("--b1_mlp_dim", type=int, default=1536)
    ap.add_argument("--b1_batch", type=int, default=2)
    ap.add_argument("--b1_subset_src_toks", type=int, default=54000000)
    ap.add_argument("--b1_val_docs", type=int, default=160)
    ap.add_argument("--b1_train_probe_docs", type=int, default=80)
    ap.add_argument("--b1_arm_train_s", type=float, default=490.0)
    ap.add_argument("--b1_post_reserve_s", type=float, default=150.0)
    ap.add_argument("--b1_arm_ids", type=str, default="")
    ap.add_argument("--holdout_docs", type=int, default=48)
    ap.add_argument("--val_max_wins", type=int, default=0,
                    help="If >0, override max windows per val doc in _eval_static_val_bpb (0=auto: 8 for >=2h, 4 for <2h CUDA)")
    ap.add_argument("--post_reserve_s", type=float, default=20.0)
    ap.add_argument("--score_reserve_s", type=float, default=0.0,
                    help="If >0, override score_reserve_s subtracted from clock.budget_seconds() (0.0=auto)")
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--m1_layers", type=int, default=16)
    ap.add_argument("--m1_hidden", type=int, default=0)
    ap.add_argument("--m1_mlp_dim", type=int, default=3072)
    ap.add_argument("--m1_heads", type=int, default=0)
    ap.add_argument("--m1_kv_heads", type=int, default=0)
    ap.add_argument("--m1_head_dim", type=int, default=0)
    ap.add_argument("--m1_window_schedule", type=str, default="1024,4096,-1,2048,8192,-1")
    ap.add_argument("--m1_seed_delta", type=int, default=1337)
    ap.add_argument("--m1_frac", type=float, default=0.48)
    ap.add_argument("--m1_lr_mult", type=float, default=0.0)
    ap.add_argument("--target_train_wall", type=float, default=0.0)
    ap.add_argument("--horizon_wide64", type=int, default=1)
    ap.add_argument("--shifted_bos", type=int, default=0,
                    help="0=raw shifted windows matching LoadedModel.bos_id=None in nanotb/bpb.py:31,43; 1=prepend bos_id")
    ap.add_argument("--win_copy_fix", type=int, default=1,
                    help="1=promote orphan cat 7->6 (10->9) on cropped windows whose 2-gram antecedent was cropped out")
    ap.add_argument("--warm_args_from_frac", type=float, default=0.0,
                    help="If in (0,1), unmask <tool_args> (cat in {6,7,9,10}) in [round(sf*frac), sf) of cropped windows")
    ap.add_argument("--warm_args_only", type=int, default=0,
                    help="1=supervise {6,7,9,10} on [sf, max(sf, T//4)); 2=supervise {5,6,7,8,9,10,13} (copy+shell-safe)")
    ap.add_argument("--async_cpu_prep", type=int, default=1,
                    help="1=overlap per-rank BPE fit + single-pass retok+pretag subprocesses inside _run_early_gpu_preflight")
    ap.add_argument("--force_async_prep", type=int, default=0,
                    help="1=force async --_cpu_prep_worker path even on CPU/non-preflight runs for bit-exactness verification")
    ap.add_argument("--pre_filter_res1", type=int, default=0,
                    help="1=filter primary corpus to resolved==1 before retok/pretag (#865dc39 Variant 1b)")
    ap.add_argument("--trunc_res0_lastpass", type=int, default=0,
                    help="1=truncate resolved==0 training sessions to clean exploration prefix (#865dc39 Variant 2)")
    ap.add_argument("--rec_tail8", type=int, default=0,
                    help="If >0, promote last K tokens of failed tool turns from cat 0 -> cat 8 (#393a7cc)")
    ap.add_argument("--rec_args_mult", type=float, default=1.0,
                    help="If !=1.0, multiply post-failure recovery <tool_args> weight, annealed to 1.0 (#393a7cc)")
    ap.add_argument("--rec_think_mult", type=float, default=1.0,
                    help="Multiplier on w_think for post-failure recovery <think> diagnosis turns (cat 11; 1.0=off)")
    ap.add_argument("--rec_fail_tool_mult", type=float, default=1.0,
                    help="Multiplier on w_tool for failed <tool_response> turns (cat 12; 1.0=off)")
    ap.add_argument("--rec_sess_boost", type=float, default=0.0,
                    help="Additive session-sampling boost for sessions rich in recovery <tool_args> turns (0.0=off)")
    ap.add_argument("--purified_cat8", type=int, default=0,
                    help="1=purified canonical 3-gram occ<=8 & (>=4 toks or >=14B) cat 8/13 copy_src tagging")
    ap.add_argument("--right_crop_cat8", type=int, default=0,
                    help="1=demote orphan cat 8->0 and 13->3 on right-cropped windows with no in-window consumer")
    ap.add_argument("--punct_surface_rows", type=int, default=2,
                    help="0=LEX.surface_rows; 1=L4_stem_spunct25 (1-delim stems+ops); 2=L4_trim_punct (multi/trail-delim stems+ops)")
    ap.add_argument("--piece_tau_cal", type=int, default=0,
                    help="1=4-fold repo-disjoint OOF FoldedPieceTau-{6,10} with dual (all,syn,cpy) safety gate + scalar 1/T* fallback")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, queue, re, sys, threading, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

def _skip_gz_hdr(buf, pos=0):
    n = len(buf)
    if pos + 10 > n or buf[pos] != 0x1f or buf[pos + 1] != 0x8b or buf[pos + 2] != 8:
        return -1
    flg = buf[pos + 3]
    if flg & 0xe0:
        return -1
    p = pos + 10
    if flg & 4:
        if p + 2 > n:
            return -1
        p += 2 + (buf[p] | (buf[p + 1] << 8))
    if flg & 8:
        z = buf.find(0, p)
        if z < 0:
            return -1
        p = z + 1
    if flg & 16:
        z = buf.find(0, p)
        if z < 0:
            return -1
        p = z + 1
    if flg & 2:
        p += 2
    return p if p <= n else -1

def _open_pipelined_chunks(file_path):
    q = queue.Queue(maxsize=8)
    prod_err = [None]

    def _producer():
        try:
            with open(file_path, "rb") as fp:
                cbuf = fp.read(65536)
                if not cbuf:
                    return
                off = _skip_gz_hdr(cbuf, 0)
                if off >= 0:
                    raw_mode = True
                    dec = zlib.decompressobj(-zlib.MAX_WBITS)
                    rem = cbuf[off:]
                else:
                    raw_mode = False
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    rem = cbuf
                while True:
                    while rem:
                        ubuf = dec.decompress(rem)
                        if ubuf:
                            q.put(ubuf)
                        if dec.eof:
                            if raw_mode:
                                tail = dec.unused_data
                                while len(tail) < 18:
                                    more = fp.read(65536)
                                    if not more:
                                        break
                                    tail += more
                                if len(tail) <= 8:
                                    rem = b""
                                    break
                                nxt = _skip_gz_hdr(tail, 8)
                                if nxt >= 0:
                                    dec = zlib.decompressobj(-zlib.MAX_WBITS)
                                    rem = tail[nxt:]
                                else:
                                    raw_mode = False
                                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                                    rem = tail[8:]
                            else:
                                rem = dec.unused_data
                                if not rem:
                                    rem = fp.read(65536)
                                    if not rem:
                                        break
                                dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        else:
                            rem = b""
                    nxt_buf = fp.read(8388608)
                    if not nxt_buf:
                        tail_u = dec.flush()
                        if tail_u:
                            q.put(tail_u)
                        break
                    rem = nxt_buf
        except BaseException as exc:
            prod_err[0] = exc
        finally:
            q.put(None)

    th = threading.Thread(target=_producer, daemon=True)
    th.start()
    return q, prod_err, th

q_in, prod_err, prod_th = _open_pipelined_chunks(path)
pending_chunks = []
first_line = bytearray()
eof_seen = False
while True:
    u = q_in.get()
    if u is None:
        eof_seen = True
        break
    pending_chunks.append(u)
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

if prod_err[0] is not None:
    sys.exit(4)
if not first_line:
    sys.exit(2)

def iter_stream():
    for c in pending_chunks:
        yield c
    if not eof_seen:
        while True:
            c = q_in.get()
            if c is None:
                break
            yield c
    prod_th.join(timeout=2.0)
    if prod_err[0] is not None:
        sys.exit(4)

t_idx = first_line.find(b'"text":')
if t_idx < 0:
    t_idx = first_line.find(b'"messages":')
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 1024) else first_line[:1024])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 1024)
)

rows = []
def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    ml = re_lang.search(hdr)
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lk = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ml else ""
    sk = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\t{sk}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_stream():
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        clen = len(chunk)
        while pos < clen:
            if need_hdr:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 1024:
                        need_hdr = False
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
    if hdr_buf:
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    for chunk in iter_stream():
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        while True:
            nl = chunk.find(b"\n", pos)
            if nl < 0:
                line_buf.extend(chunk[pos:])
                break
            line_buf.extend(chunk[pos:nl])
            if line_buf:
                d = json.loads(line_buf)
                rv = d.get("resolved")
                rvi = -1 if rv is None else int(bool(rv))
                rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
                ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
                lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
                sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
        sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""

class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 150.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = self._find_source()
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def join(self):
        if self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        try:
            rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                self.error = f"timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
            langs = [""] * self.expected_n
            srcs = [""] * self.expected_n
            n_read = 0
            with open(self._tmp_path, "r", encoding="utf-8") as f:
                for line in f:
                    if n_read >= self.expected_n:
                        n_read += 1
                        break
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        try:
                            res_arr[n_read] = int(parts[0])
                        except ValueError:
                            res_arr[n_read] = -1
                        repos[n_read] = parts[1]
                        insts[n_read] = parts[2]
                        if len(parts) >= 5:
                            langs[n_read] = parts[3]
                            srcs[n_read] = parts[4]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs, srcs)
            return self.result, time.perf_counter() - self._t0, None
        except Exception as exc:
            self.error = str(exc)
            return None, time.perf_counter() - self._t0, self.error
        finally:
            self.elapsed_s = time.perf_counter() - self._t0
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass


# ----------------------------------------------------------------------- runtime-adaptive CopyTikTok fitting & retok
def _set_pdeathsig_kill_local() -> None:
    if sys.platform != "linux":
        return
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, 9, 0, 0, 0)
    except Exception:
        pass


class AsyncTokenizerFitter:
    """Rank-0 isolated CPU subprocess running `auto_discover_subsets` + `fit_copy_tokenizer` overlapped with GPU preflight."""

    def __init__(self, cfg: dict):
        self._t0 = time.perf_counter()
        self.tok_out_path = str(cfg["tok_out_path"])
        self.disc_out_path = str(cfg.get("disc_out_path") or "")
        self._cfg_path = None
        self._proc = None
        self.error = None
        try:
            fd, cfg_p = tempfile.mkstemp(prefix="nanotb_tokfit_", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            self._cfg_path = cfg_p
            w_env = dict(os.environ)
            w_env["CUDA_VISIBLE_DEVICES"] = ""
            w_env["LOCAL_RANK"] = "tokfit"
            w_env["RAYON_NUM_THREADS"] = str(max(2, min(16, _n_aff_boot // 2)))
            w_env["OMP_NUM_THREADS"] = "1"
            w_env["MKL_NUM_THREADS"] = "1"
            self._proc = subprocess.Popen(
                [sys.executable, "-B", "-u", os.path.abspath(__file__), "--_fit_tok_worker", cfg_p],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                env=w_env,
            )
            _atexit.register(self.cleanup)
        except Exception as exc:
            self.error = repr(exc)
            self.cleanup()

    def cleanup(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
        if self._cfg_path and os.path.exists(self._cfg_path):
            try:
                os.unlink(self._cfg_path)
            except OSError:
                pass

    def join(self, timeout_s: float = 180.0):
        if self._proc is None:
            self.cleanup()
            return False, self.error or "not_started", time.perf_counter() - self._t0
        try:
            _, stderr_b = self._proc.communicate(timeout=max(5.0, float(timeout_s)))
            rc = int(self._proc.returncode or 0)
            if rc != 0 or not os.path.isfile(self.tok_out_path):
                err_txt = (stderr_b or b"").decode("utf-8", errors="ignore")[-600:]
                self.error = f"rc={rc} {err_txt}".strip()
                return False, self.error, time.perf_counter() - self._t0
            return True, None, time.perf_counter() - self._t0
        except Exception as exc:
            self.error = repr(exc)
            return False, self.error, time.perf_counter() - self._t0
        finally:
            self.cleanup()


ISO_SNAKE_QFIX_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"_]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"_]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\_]?_{0,4}[\p{L}][\p{L}\p{N}_]{0,31}|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}_]+|_+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
ISO_QFIX_ONLY_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"_]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"_]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\_]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}"_]+|"|_+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)


def _resolve_tok_pat(tok_pat: str) -> str:
    m = str(tok_pat or "iso_homo").strip().lower()
    if m == "snake_qfix":
        return ISO_SNAKE_QFIX_PAT
    if m == "qfix_only":
        return ISO_QFIX_ONLY_PAT
    return M.ISO_HOMO_COPY_BPE_PAT


def _run_fit_tok_worker(cfg_path: str) -> int:
    _set_pdeathsig_kill_local()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    extra_disc = None
    if bool(cfg.get("extra_enable")) and ES is not None:
        try:
            extra_disc = ES.auto_discover_subsets(cfg["train_dir"])
        except Exception:
            traceback.print_exc()
            extra_disc = None
        disc_p = str(cfg.get("disc_out_path") or "")
        if disc_p and extra_disc is not None:
            os.makedirs(os.path.dirname(disc_p), exist_ok=True)
            disc_part = f"{disc_p}.part.{os.getpid()}"
            with open(disc_part, "wb") as fd_d:
                pickle.dump(extra_disc, fd_d, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(disc_part, disc_p)
    extra_gz_paths = list((extra_disc or {}).get("paths", {}).values())
    src_toks, src_offs = load_source_tokens(cfg["train_dir"])
    src_dec = SourceDecoder(cfg["tok_src_path"])
    ctok = fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=int(cfg["target_vocab"]),
        fit_docs=int(cfg["fit_docs"]),
        seed=int(cfg["seed"]),
        pat_str=_resolve_tok_pat(cfg.get("tok_pat", "iso_homo")),
        exclude_src_set=set(),
        slice_toks=int(cfg["slice_toks"]),
        max_mb=float(cfg["max_mb"]),
        tc_frac=float(cfg["tc_frac"]),
        extra_gz_paths=extra_gz_paths,
    )
    out_p = str(cfg["tok_out_path"])
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    part_p = f"{out_p}.part.{os.getpid()}"
    ctok.save(part_p)
    os.replace(part_p, out_p)
    return 0


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class SourceDecoder:
    """Fast byte-exact decoder for the source tokens.bin + tokenizer.json (100% dataset-agnostic)."""

    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(
            max(vocab.values()) if vocab else 0,
            max(spec_b.keys()) if spec_b else 0,
        )
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self._packed = SB.PackedBytes(pb)
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        return self._packed.text(toks[lo:hi]), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    extra_gz_paths=None,
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY.

    Pass 1 accepts <=1 slice per unique path-extracted repo hash; rejected duplicates go into `overflow`
    so remaining budget up to `max_mb` fills with zero extra decoding. Samples 95% post-system contiguous
    `slice_toks` slices (5% prefixes) plus up to `tc_frac` raw `<tool_call>` spans.
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    n_dec_workers = max(2, min(12, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)))

    def _dec_slice_pair(ab):
        s_i, _, _ = src_dec.decode_body(src_toks, ab[0], ab[1])
        if not s_i:
            return "", 0
        return s_i, _extract_repo_hash_str(s_i)

    done_fit = False
    with ThreadPoolExecutor(max_workers=n_dec_workers) as dec_pool:
        for c0 in range(0, len(cand_idxs), 256):
            if done_fit:
                break
            ab_batch = []
            for k_off, idx in enumerate(cand_idxs[c0 : c0 + 256]):
                k_i = c0 + k_off
                slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
                L = shi - slo
                if L <= 2:
                    continue
                if L <= sl_toks:
                    a, b = slo, shi
                elif k_i % 20 == 0:
                    a, b = slo, slo + sl_toks
                else:
                    if src_dec.eot_id is not None:
                        h_end = min(shi, slo + max(sl_toks, L // 4))
                        eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                        sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
                    else:
                        sys_end = 0
                    sys_skip = min(sys_end, max(0, L - sl_toks))
                    max_lo = max(sys_skip, L - sl_toks)
                    off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
                    a, b = slo + off_s, slo + off_s + sl_toks
                ab_batch.append((a, b))
            if not ab_batch:
                continue
            for s, rh in dec_pool.map(_dec_slice_pair, ab_batch):
                if not s:
                    continue
                if rh == 0 or rh not in seen_repos:
                    if rh != 0:
                        seen_repos.add(rh)
                    texts.append(s)
                    raw_bytes += len(s)
                    if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                        done_fit = True
                        break
                elif len(overflow) < n_fit:
                    overflow.append(s)

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans = []
    tc_bytes = 0
    if tc_budget > 0:
        for s in texts:
            pos_tc = 0
            while tc_bytes < tc_budget:
                p0 = s.find("<tool_call>", pos_tc)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                span = s[p0:p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[:min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    # Discover repeated complete system bodies across /data/train (+ runtime-discovered extra subsets) BEFORE
    # building BPE chunks so BPE merges are not wasted on system-prompt boilerplate (pure static BPE macro, 0 cache/copy).
    from collections import Counter as _Counter
    sys_counts = _Counter()
    sys_sample_texts = []
    for idx in cand_idxs[:128]:
        lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if src_dec.eot_id is None:
            continue
        ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
        if len(ends):
            pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
            if pref.startswith(M.SYSTEM_HEADER):
                body = pref[len(M.SYSTEM_HEADER):]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < 4:
                        sys_sample_texts.append(pref + "<|eot_id|>\nhello")
    if extra_gz_paths and ES is not None:
        eot_s = "<|eot_id|>"
        hdr_s = M.SYSTEM_HEADER
        for gz_p in extra_gz_paths:
            for raw_ln in ES._sample_gz_lines(gz_p, max_lines=16):
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                txt = rec.get("text") if isinstance(rec, dict) else None
                if not isinstance(txt, str) or not txt:
                    continue
                p_hdr = txt.find(hdr_s, 0, 128)
                if p_hdr < 0:
                    continue
                b0 = p_hdr + len(hdr_s)
                b1 = txt.find(eot_s, b0, b0 + 32768)
                if b1 < 0:
                    continue
                body = txt[b0:b1]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < 6:
                        sys_sample_texts.append(hdr_s + body + eot_s + "\nhello")
    bodies = [body for body, n in sys_counts.most_common(12) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        for bd in bodies:
            if bd in sc:
                sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    for s in list(texts[:min(8, len(texts))]) + sys_sample_texts:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        ids_np = ctok.encode_to_numpy(s).tolist()
        assert ids_np == ids, "CopyTikTok encode_to_numpy mismatch!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    for base in ("/dev/shm", "/tmp", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    d = tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
                    try:
                        os.chmod(d, 0o755)
                    except OSError:
                        pass
                    return d
        except OSError:
            continue
    d = tempfile.mkdtemp(prefix="nanotb_retok_")
    try:
        os.chmod(d, 0o755)
    except OSError:
        pass
    return d


_PUNCTLEX_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_PUNCTLEX_DIGIT_RE = re.compile(rb"[0-9]")
_PUNCTLEX_HAS_ALPHA_RE = re.compile(rb"[a-z]")
_PUNCTLEX_LEAD_DELIM_GE2_RE = re.compile(rb"^([!#$%&'()*+,\-./:;<=>?@\[\]^`{|}~])([a-z0-9_]{2,})$")
_PUNCTLEX_TRIM_BYTES = b" !#$%&'()*+,-./:;<=>?@[]^`{|}~\"'\\"


def _punctlex_surface_rows(pieces, canonical, specials=(), mode: int = 1) -> torch.Tensor:
    """Delimiter-aware DualSurface row table (`P^2 == P` idempotent, `fold_diff == 0.0`, 0 `lexical.py` edits).
    mode=1 (`L4_stem_spunct25`): rescues 1-leading-delim alpha stems>=2 (.attr, /path, -flag) + non-indent operators.
    mode=2 (`L4_trim_punct`): also rescues multi/trailing-delim alpha stems>=2 (--flag, \"/path, foo\",, (self)).
    """
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if (canonical is not None and i < n_can) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _PUNCTLEX_ALNUM_RE.fullmatch(norm):
            numerical = _PUNCTLEX_DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            m = _PUNCTLEX_LEAD_DELIM_GE2_RE.match(norm) if norm else None
            if m is not None and _PUNCTLEX_HAS_ALPHA_RE.search(m.group(2)):
                stem = m.group(2)
                numerical = _PUNCTLEX_DIGIT_RE.sub(b"#", stem)
                keys = ((0, stem), (1, numerical[:3]), (2, numerical[-3:]))
            else:
                core = norm.strip(_PUNCTLEX_TRIM_BYTES) if (int(mode) >= 2 and norm) else b""
                if (
                    len(core) >= 2
                    and _PUNCTLEX_ALNUM_RE.fullmatch(core)
                    and _PUNCTLEX_HAS_ALPHA_RE.search(core)
                    and len(core.strip(b"_")) >= 2
                ):
                    numerical = _PUNCTLEX_DIGIT_RE.sub(b"#", core)
                    keys = ((0, core), (1, numerical[:3]), (2, numerical[-3:]))
                elif norm and (b"\n" not in c and b"\r" not in c and b"\t" not in c):
                    keys = ((0, norm), (1, c), (2, c))
                else:
                    keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
    raw_meta_res: np.ndarray = None,
):
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    elig_all = None
    if int(getattr(args, "pre_filter_res1", 0)) and raw_meta_res is not None and len(raw_meta_res) == n_total:
        cand_res1 = np.flatnonzero(raw_meta_res == 1)
        if len(cand_res1) >= 16:
            elig_all = cand_res1.astype(np.int64)
    if elig_all is None:
        elig_all = np.arange(n_total, dtype=np.int64)
    n_elig = len(elig_all)
    do_trunc_res0 = bool(int(getattr(args, "trunc_res0_lastpass", 0))) and (raw_meta_res is not None) and (len(raw_meta_res) == n_total)

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_elig, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_elig, 24)
            cal_idx = elig_all[np.linspace(0, n_elig - 1, cal_n, dtype=np.int64)]
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            ctok.encode_batch(cal_texts, num_threads=threads_per_rank)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_elig / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
            if est_wall_s <= args.retok_max_s:
                n_use = n_elig
            else:
                frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                n_use = min(n_elig, max(1, int(round(n_elig * frac))))
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
        meta = [tmp_dir, int(n_use), float(cal_mb_s)]
    else:
        meta = [None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

    doc_indices = (
        elig_all[np.linspace(0, n_elig - 1, n_use, dtype=np.int64)]
        if n_use < n_elig
        else elig_all
    )

    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    my_lens = []
    byte_chunks = []
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")

    if len(my_docs) > 0:
        if use_enc_np:
            chunk_sz = 32
            doc_chunks = [my_docs[i:i + chunk_sz] for i in range(0, len(my_docs), chunk_sz)]

            def _retok_chunk(batch_idx):
                parts = []
                lens = []
                for idx in batch_idx:
                    i_d = int(idx)
                    s, hb, he = src_dec.decode_body(src_toks, int(src_offs[i_d, 0]), int(src_offs[i_d, 1]))
                    if do_trunc_res0 and int(raw_meta_res[i_d]) == 0:
                        s = _truncate_res0_session_text(s)
                        he = True
                    ids = ctok.encode_to_numpy(s)
                    n_ids = len(ids)
                    n_i = n_ids + int(hb) + int(he)
                    arr = np.empty(n_i, dtype=np.uint16)
                    pos = 0
                    if hb:
                        arr[0] = bos_id
                        pos = 1
                    if n_ids > 0:
                        arr[pos:pos + n_ids] = ids
                        pos += n_ids
                    if he:
                        arr[pos] = eos_id
                    parts.append(arr)
                    lens.append(n_i)
                raw_b = np.concatenate(parts).tobytes() if parts else b""
                return raw_b, lens

            with ThreadPoolExecutor(max_workers=threads_per_rank) as enc_pool:
                for raw_b, lens in enc_pool.map(_retok_chunk, doc_chunks):
                    if raw_b:
                        byte_chunks.append(raw_b)
                    my_lens.extend(lens)
        else:
            bs_enc = 64
            for i0 in range(0, len(my_docs), bs_enc):
                batch_idx = my_docs[i0:i0 + bs_enc]
                texts = []
                flags = []
                for idx in batch_idx:
                    i_d = int(idx)
                    s, hb, he = src_dec.decode_body(src_toks, int(src_offs[i_d, 0]), int(src_offs[i_d, 1]))
                    if do_trunc_res0 and int(raw_meta_res[i_d]) == 0:
                        s = _truncate_res0_session_text(s)
                        he = True
                    texts.append(s)
                    flags.append((hb, he))
                enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
                parts = []
                for ids, (hb, he) in zip(enc_list, flags):
                    n_ids = len(ids)
                    n_i = n_ids + int(hb) + int(he)
                    arr = np.empty(n_i, dtype=np.uint16)
                    pos = 0
                    if hb:
                        arr[0] = bos_id
                        pos = 1
                    if n_ids > 0:
                        arr[pos:pos + n_ids] = ids
                        pos += n_ids
                    if he:
                        arr[pos] = eos_id
                    parts.append(arr)
                    my_lens.append(n_i)
                if parts:
                    byte_chunks.append(np.concatenate(parts).tobytes())

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_path = os.path.join(tmp_dir, "merged.u16")

    if rank == 0:
        with open(merged_path, "wb") as f_m:
            f_m.truncate(total_toks * 2)
    if use_ddp:
        dist.barrier()

    byte_off = sum(shard_toks[:rank]) * 2
    if shard_toks[rank] > 0 and byte_chunks:
        fd_out = os.open(merged_path, os.O_WRONLY)
        try:
            cur_off = byte_off
            for raw_b in byte_chunks:
                mv = memoryview(raw_b)
                off_in = 0
                n_b = len(mv)
                while off_in < n_b:
                    w = os.pwrite(fd_out, mv[off_in:off_in + (16 << 20)], cur_off)
                    if w <= 0:
                        raise OSError("os.pwrite returned <= 0 in retokenize_corpus_parallel")
                    off_in += w
                    cur_off += w
        finally:
            os.close(fd_out)
    byte_chunks.clear()

    if use_ddp:
        dist.barrier()

    flat_lens = np.concatenate([np.asarray(ls, dtype=np.int64) for ls in all_lens if ls])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    new_toks = np.memmap(merged_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    elapsed = time.perf_counter() - t0
    return new_toks, new_offs, doc_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(elapsed, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 2),
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
    }


# --------- exact 9..14-category escape-aware prequential + hindsight copy-source tagger (`merged_cats.u8`)
def _mark_purified_cat8_np(
    ids64: np.ndarray,
    canon_ids: np.ndarray,
    pb_lens_arr: np.ndarray,
    full_cat: np.ndarray,
    n_ids: int,
    pres2: np.ndarray,
) -> None:
    """Marks `cat=8` (from `cat 0`) and `cat=13` (from `cat 3`) on purified canonical 3-gram antecedents
    (`occ <= 8` AND contiguous span `>= 4` tokens OR `>= 14` bytes), eliminating 2-gram syntax speckles.
    """
    if n_ids < 3:
        return
    cat_slice = full_cat[:n_ids]
    is_arg = (cat_slice == 6) | (cat_slice == 7)
    arg3_end = np.flatnonzero(is_arg[2:] & is_arg[1:-1]) + 2
    if len(arg3_end) == 0:
        return
    c64 = np.asarray(canon_ids[:n_ids], dtype=np.int64)
    i3_arg = arg3_end - 2
    arg3_keys = (c64[i3_arg] << 32) | ((c64[i3_arg + 1] & 0xFFFF) << 16) | (c64[i3_arg + 2] & 0xFFFF)
    u3_keys, inv3_arg = np.unique(arg3_keys, return_inverse=True)
    U3 = len(u3_keys)
    last3_arg = np.full(U3, -1, dtype=np.int64)
    np.maximum.at(last3_arg, inv3_arg, i3_arg)

    u3_low = u3_keys & 0xFFFF
    pres2[u3_low] = True
    c2_low = c64[2:] if int(c64.max()) < 65536 else (c64[2:] & 0xFFFF)
    cand3 = np.flatnonzero(pres2[c2_low])
    pres2[u3_low] = False
    if len(cand3) == 0:
        return

    tg_sub = (c64[cand3] << 32) | ((c64[cand3 + 1] & 0xFFFF) << 16) | (c64[cand3 + 2] & 0xFFFF)
    idx3 = np.searchsorted(u3_keys, tg_sub)
    hit3 = (idx3 < U3) & (u3_keys[np.minimum(idx3, U3 - 1)] == tg_sub)
    if not np.any(hit3):
        return
    q3 = cand3[hit3]
    uu3 = idx3[hit3]
    rare3 = np.bincount(uu3, minlength=U3) <= 8
    vq3 = q3[(q3 < last3_arg[uu3]) & rare3[uu3]]
    if len(vq3) == 0:
        return

    src_raw = np.zeros(n_ids, dtype=bool)
    src_raw[vq3] = True
    src_raw[vq3 + 1] = True
    src_raw[vq3 + 2] = True
    src_raw &= (cat_slice == 0) | (cat_slice == 3)
    if not np.any(src_raw):
        return

    pad8 = np.empty(n_ids + 2, dtype=np.int8)
    pad8[0] = 0
    pad8[1:-1] = src_raw.view(np.int8)
    pad8[-1] = 0
    df8 = np.diff(pad8)
    rs8 = np.flatnonzero(df8 == 1)
    re8 = np.flatnonzero(df8 == -1)
    if len(rs8) == 0:
        return

    cs_b = np.empty(n_ids + 1, dtype=np.int64)
    cs_b[0] = 0
    np.cumsum(pb_lens_arr[ids64[:n_ids]], out=cs_b[1:])
    src_mask = np.zeros(n_ids, dtype=bool)
    for a8, b8 in zip(rs8.tolist(), re8.tolist()):
        if (b8 - a8) >= 4 or (cs_b[b8] - cs_b[a8]) >= 14:
            src_mask[a8:b8] = True

    cat_slice[src_mask & (cat_slice == 0)] = 8
    cat_slice[src_mask & (cat_slice == 3)] = 13


class ToolArgsTokenTagger:
    """Fast 9..14-category per-token tagger with transducer-canonicalized prequential copy split:
      0: `tool_dead` | 1: `sys` | 2: `user` | 3: `think_dead` | 4: `reply` | 5: `tc_shell`
      6: `args_synth` (novel tool_args token whose 2-gram was NOT seen earlier raw or RFC-8259-escaped)
      7: `args_copy`  (copied tool_args token whose 2-gram WAS seen earlier raw or RFC-8259-escaped)
      8: `copy_src`   (<tool_response> antecedent token matched by a strictly later tool_args span; 13 for <think>)
    """

    def __init__(
        self,
        tok: M.CopyTikTok,
        rec_tail8: int = 0,
        split_rec_args: bool = False,
        purified_cat8: bool = False,
        rec_think: bool = False,
        rec_fail_tool: bool = False,
    ):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.pb_lens_np = np.asarray(tok.pb_lens, dtype=np.int64)
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.tool_role_ids = tok.encode("tool")
        self.rec_tail8 = max(0, int(rec_tail8))
        self.split_rec_args = bool(split_rec_args)
        self.purified_cat8 = bool(purified_cat8)
        self.rec_think = bool(rec_think)
        self.rec_fail_tool = bool(rec_fail_tool)
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )
        self._tls = threading.local()
        self._pa_table = None
        if getattr(SB, "_HAS_PA", False):
            from itertools import accumulate
            offsets = np.fromiter(accumulate(map(len, self.pb), initial=0), dtype=np.int64)
            self._pa_table = SB.pa.Array.from_buffers(
                SB.pa.large_binary(),
                len(self.pb),
                [None, SB.pa.py_buffer(offsets), SB.pa.py_buffer(b"".join(self.pb))],
            )

    def _gather_bytes(self, body_ids: np.ndarray) -> bytes:
        n = len(body_ids)
        if n == 0:
            return b""
        if self._pa_table is not None and n >= 128:
            idx = np.ascontiguousarray(body_ids, dtype=np.uint32)
            keys = SB.pa.Array.from_buffers(SB.pa.uint32(), n, [None, SB.pa.py_buffer(idx)])
            values = SB.pc.take(self._pa_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=n + 1)[-1])
            return bytes(memoryview(data)[:end])
        return b"".join(map(self.pb.__getitem__, body_ids.tolist()))

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        sess_offs = None
        sess_bytes = None
        if self._pa_table is not None and n_ids >= 64:
            idx_u32 = np.ascontiguousarray(ids_no_eos, dtype=np.uint32)
            keys = SB.pa.Array.from_buffers(SB.pa.uint32(), n_ids, [None, SB.pa.py_buffer(idx_u32)])
            values = SB.pc.take(self._pa_table, keys, boundscheck=True)
            _, obuf, dbuf = values.buffers()
            sess_offs = np.frombuffer(obuf, dtype=np.int64, count=n_ids + 1)
            sess_bytes = bytes(memoryview(dbuf)[: int(sess_offs[n_ids])])

        prev_tool_failed = False
        rec_spans = []
        fail_tool_spans = []
        track_rec = (self.rec_tail8 > 0) or self.split_rec_args or self.rec_think or self.rec_fail_tool

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                is_rec_turn = prev_tool_failed
                prev_tool_failed = False
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    n_body = body_end - c_start
                    if sess_offs is not None:
                        b0 = int(sess_offs[c_start])
                        b1 = int(sess_offs[body_end])
                        last_b = sess_offs[c_start + 1 : body_end + 1] - 1
                        valid_tok = last_b >= sess_offs[c_start:body_end]
                        pos = (b0 + 1) if (b0 < b1 and sess_bytes[b0] == 10) else b0
                        if sess_bytes.startswith(b"<think>", pos, b1):
                            end_th = sess_bytes.find(b"</think>", pos + 7, b1)
                            pos = (end_th + 8) if end_th >= 0 else b1
                        body_cat = loc_cat[:n_body]
                        if pos > b0:
                            body_cat[valid_tok & (last_b < pos)] = 3
                        first_tc = sess_bytes.find(b"<tool_call>", pos, b1)
                        if first_tc >= 0:
                            tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(sess_bytes, first_tc, b1)]
                            arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(sess_bytes, first_tc, b1)]
                            is_sc = valid_tok & (last_b >= pos)
                            if tc_spans:
                                ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                                te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                                jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                                is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                                body_cat[is_tc] = 5
                            if arg_spans:
                                s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                                e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                                j = np.searchsorted(s_arr, last_b, side="right") - 1
                                is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                                body_cat[is_arg] = 6
                    else:
                        body_ids = ids_no_eos[c_start:body_end]
                        b_raw = self._gather_bytes(body_ids)
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        last_b = ends - 1
                        valid_tok = lens > 0
                        pos = 1 if b_raw.startswith(b"\n") else 0
                        if b_raw.startswith(b"<think>", pos):
                            end_th = b_raw.find(b"</think>", pos + 7)
                            pos = (end_th + 8) if end_th >= 0 else len(b_raw)
                        body_cat = loc_cat[:n_body]
                        if pos > 0:
                            body_cat[valid_tok & (last_b < pos)] = 3
                        first_tc = b_raw.find(b"<tool_call>", pos)
                        if first_tc >= 0:
                            tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, first_tc)]
                            arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, first_tc)]
                            is_sc = valid_tok & (last_b >= pos)
                            if tc_spans:
                                ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                                te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                                jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                                is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                                body_cat[is_tc] = 5
                            if arg_spans:
                                s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                                e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                                j = np.searchsorted(s_arr, last_b, side="right") - 1
                                is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                                body_cat[is_arg] = 6

                full_cat[c_start:q + 1] = loc_cat
                if is_rec_turn and (self.split_rec_args or self.rec_think):
                    rec_spans.append((c_start, q + 1))

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                prev_tool_failed = False
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                prev_tool_failed = False
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

            elif track_rec and self.tool_role_ids and self._match_role(ids_no_eos, p, self.tool_role_ids, eh):
                c_start = p + 2 + len(self.tool_role_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    body_end = q
                else:
                    q = n_ids - 1
                    body_end = q + 1
                prev_tool_failed = False
                if body_end > c_start:
                    if sess_offs is not None:
                        b0 = int(sess_offs[c_start])
                        b1 = int(sess_offs[body_end])
                        head_b = sess_bytes[b0 : min(b1, b0 + 256)]
                        tail_b = sess_bytes[max(b0, b1 - 1536) : b1]
                    else:
                        head_b = self._gather_bytes(ids_no_eos[c_start : min(body_end, c_start + 64)])[:256]
                        tail_b = self._gather_bytes(ids_no_eos[max(c_start, body_end - 384) : body_end])[-1536:]
                    if _detect_tool_turn_failure(head_b, tail_b):
                        prev_tool_failed = True
                        if self.rec_fail_tool:
                            fail_tool_spans.append((c_start, body_end))
                        if self.rec_tail8 > 0:
                            full_cat[max(c_start, body_end - self.rec_tail8) : body_end] = 8

        # Collision-free transducer-canonicalized prequential split (6 vs 7) + hindsight copy-source tag (8):
        # `canon_lut` maps single/double-escaped JSON tokens -> raw AND `cat -n` gutters (`\n    43\t`) -> `\n`,
        # matching `<tool_args>` lines copied from `cat -n` `<tool_response>` outputs with 64KB L1 `pres2` prefilter.
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            i_arg = arg_pos - 1
            arg_keys = (canon_ids[i_arg] << 16) | canon_ids[i_arg + 1]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            pres2 = getattr(self._tls, "pres2", None)
            if pres2 is None:
                pres2 = np.zeros(65536, dtype=bool)
                self._tls.pres2 = pres2
            u_low = uniq_keys & 0xFFFF
            pres2[u_low] = True
            c1_low = canon_ids[1:] if len(self.canon_lut) <= 65536 else (canon_ids[1:] & 0xFFFF)
            cand_q = np.flatnonzero(pres2[c1_low])
            pres2[u_low] = False

            if len(cand_q) > 0:
                bg_sub = (canon_ids[cand_q] << 16) | canon_ids[cand_q + 1]
                idx_sub = np.searchsorted(uniq_keys, bg_sub)
                hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == bg_sub)
                q_c = cand_q[hit_sub]
                u_c = idx_sub[hit_sub]
            else:
                q_c = np.zeros(0, dtype=np.int64)
                u_c = np.zeros(0, dtype=np.int64)

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            if self.purified_cat8:
                _mark_purified_cat8_np(ids64, canon_ids, self.pb_lens_np, full_cat, n_ids, pres2)
            else:
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(n_ids, dtype=bool)
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                cat_slice = full_cat[:n_ids]
                cat_slice[src_tok_mask & (cat_slice == 0)] = 8
                cat_slice[src_tok_mask & (cat_slice == 3)] = 13

        if self.rec_fail_tool and fail_tool_spans:
            for f0, f1 in fail_tool_spans:
                sl_f = full_cat[f0:f1]
                sl_f[sl_f == 0] = 12

        if (self.split_rec_args or self.rec_think) and rec_spans:
            for r0, r1 in rec_spans:
                sl_r = full_cat[r0:r1]
                if self.split_rec_args:
                    m_r = (sl_r == 6) | (sl_r == 7)
                    if np.any(m_r):
                        sl_r[m_r] = sl_r[m_r] + 3
                if self.rec_think:
                    sl_r[sl_r == 3] = 11

        return full_cat[c_lo:c_hi].copy()


def pretag_corpus_parallel(
    toks: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Tags all sessions in `toks` ONCE across all `world` ranks in parallel before `clock.init()`,
    writing `merged_cats.u8` (`1 byte/tok`, bit-exact to per-step `tag_session_slice`).
    """
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    if rank == 0:
        with open(cats_path, "wb") as f_c:
            f_c.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    if d1 > d0 and total_toks > 0:
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        threads_per_rank = max(2, min(12, n_cpu // max(1, world)))
        chunk_sz = 16
        ranges = [(i, min(d1, i + chunk_sz)) for i in range(d0, d1, chunk_sz)]
        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            def _tag_chunk(pair):
                a, b = pair
                parts = []
                start_off = -1
                for s_idx in range(a, b):
                    slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                    L = shi - slo
                    if L <= 0:
                        continue
                    if start_off < 0:
                        start_off = slo
                    has_eos = int(toks[shi - 1]) == eos_id
                    ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                    parts.append(tagger.tag_session_slice(ids_no_eos, 0, L))
                if parts and start_off >= 0:
                    raw_b = np.concatenate(parts).tobytes()
                    mv = memoryview(raw_b)
                    off_in = 0
                    n_b = len(mv)
                    cur_off = start_off
                    while off_in < n_b:
                        w = os.pwrite(fd_out, mv[off_in:off_in + (16 << 20)], cur_off)
                        if w <= 0:
                            raise OSError("os.pwrite returned <= 0 in pretag_corpus_parallel")
                        off_in += w
                        cur_off += w

            with ThreadPoolExecutor(max_workers=threads_per_rank) as pool:
                list(pool.map(_tag_chunk, ranges))
        finally:
            os.close(fd_out)

    if use_ddp:
        dist.barrier()
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    return cats_mmap, round(time.perf_counter() - t0, 2)


def _copy_file_to_offset(src_path: str, fd_out: int, out_off: int, chunk_bytes: int = 16 << 20):
    fd_in = os.open(src_path, os.O_RDONLY)
    try:
        in_off = 0
        while True:
            buf = os.pread(fd_in, chunk_bytes, in_off)
            if not buf:
                break
            mv = memoryview(buf)
            n_b = len(mv)
            p_in = 0
            while p_in < n_b:
                w = os.pwrite(fd_out, mv[p_in:], out_off)
                if w <= 0:
                    raise OSError("os.pwrite returned <= 0 in _copy_file_to_offset")
                p_in += w
                out_off += w
            in_off += n_b
    finally:
        os.close(fd_in)


def _run_cpu_prep_worker(cfg_path: str) -> int:
    """Zero-CUDA per-rank subprocess overlapped with `_run_early_gpu_preflight`:
    Rank 0 discovers extra subsets + fits `custom_tok.json` + calibrates `n_use`, then all `world`
    ranks run single-pass fused `retok + ToolArgsTokenTagger` into `/dev/shm` rank shards.
    """
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        rank = int(cfg["rank"])
        world = int(cfg["world"])
        ppid = int(cfg["ppid"])
        train_dir = str(cfg["train_dir"])
        tok_src_path = str(cfg["tok_src_path"])
        out_dir = str(cfg["out_dir"])
        retok_dir = str(cfg["retok_dir"])
        worker_threads = max(1, int(cfg["worker_threads"]))

        meta_path = os.path.join(retok_dir, "prep_meta.json")
        err_path = os.path.join(retok_dir, "prep_err.txt")
        disc_path = os.path.join(retok_dir, "extra_disc.pkl")

        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)
        n_total = len(src_offs)

        if rank == 0:
            try:
                t_tok0 = time.perf_counter()
                os.makedirs(out_dir, exist_ok=True)
                extra_gz_p = []
                if int(cfg["extra_enable"]) and float(cfg["extra_p_max"]) > 0.0 and ES is not None:
                    try:
                        disc = ES.auto_discover_subsets(train_dir)
                        extra_gz_p = list((disc or {}).get("paths", {}).values())
                        disc_tmp = disc_path + f".tmp.{os.getpid()}"
                        with open(disc_tmp, "wb") as fd_d:
                            pickle.dump(disc, fd_d, protocol=pickle.HIGHEST_PROTOCOL)
                        os.replace(disc_tmp, disc_path)
                    except Exception:
                        traceback.print_exc()
                        extra_gz_p = []
                ctok = fit_copy_tokenizer(
                    src_toks, src_offs, src_dec,
                    target_vocab=int(cfg["target_vocab"]),
                    fit_docs=int(cfg["tok_fit_docs"]),
                    seed=int(cfg["seed"]),
                    pat_str=_resolve_tok_pat(cfg.get("tok_pat", "iso_homo")),
                    exclude_src_set=set(),
                    slice_toks=int(cfg["tok_fit_slice_toks"]),
                    max_mb=float(cfg["tok_fit_max_mb"]),
                    tc_frac=float(cfg["tok_fit_tc_frac"]),
                    extra_gz_paths=extra_gz_p,
                )
                tok_final = os.path.join(out_dir, "custom_tok.json")
                tok_tmp = os.path.join(out_dir, f".custom_tok.json.tmp.{os.getpid()}")
                ctok.save(tok_tmp)
                os.replace(tok_tmp, tok_final)
                t_tok_fit = time.perf_counter() - t_tok0

                max_steps_c = int(cfg["max_steps"])
                seq_len_c = int(cfg["seq_len"])
                batch_c = int(cfg["batch"])
                retok_max_s_c = float(cfg["retok_max_s"])
                n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
                cal_threads = max(2, min(12, n_cpu // max(1, world)))
                if 0 < max_steps_c <= 16 and seq_len_c < 8192:
                    n_use = min(n_total, max(96, max_steps_c * batch_c * 10))
                    cal_mb_s = 0.0
                else:
                    cal_n = min(n_total, 24)
                    cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
                    cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
                    cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
                    tc0 = time.perf_counter()
                    ctok.encode_batch(cal_texts, num_threads=cal_threads)
                    tc = max(1e-3, time.perf_counter() - tc0)
                    cal_mb_s = (cal_bytes / 1e6) / tc
                    est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                    est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
                    if est_wall_s <= retok_max_s_c:
                        n_use = n_total
                    else:
                        frac = max(0.55, min(1.0, retok_max_s_c / est_wall_s))
                        n_use = min(n_total, max(1, int(round(n_total * frac))))

                meta_obj = {
                    "n_use": int(n_use),
                    "n_total": int(n_total),
                    "cal_mb_s": round(float(cal_mb_s), 2),
                    "tok_fit_s": round(float(t_tok_fit), 2),
                }
                meta_tmp = meta_path + f".tmp.{os.getpid()}"
                with open(meta_tmp, "w", encoding="utf-8") as fm:
                    json.dump(meta_obj, fm)
                os.replace(meta_tmp, meta_path)
            except BaseException as exc:
                traceback.print_exc()
                try:
                    err_tmp = err_path + f".tmp.{os.getpid()}"
                    with open(err_tmp, "w", encoding="utf-8") as fe:
                        fe.write(repr(exc))
                    os.replace(err_tmp, err_path)
                except OSError:
                    pass
                return 2
        else:
            t_wait0 = time.perf_counter()
            while not os.path.exists(meta_path):
                if os.path.exists(err_path):
                    return 3
                if os.getppid() != ppid:
                    return 4
                if (time.perf_counter() - t_wait0) > 240.0:
                    raise TimeoutError("Timed out waiting for rank-0 prep_meta.json")
                time.sleep(0.04)
            with open(meta_path, "r", encoding="utf-8") as fm:
                meta_obj = json.load(fm)
            ctok = M.CopyTikTok.load(os.path.join(out_dir, "custom_tok.json"))

        n_use = int(meta_obj["n_use"])
        doc_indices = (
            np.linspace(0, n_total - 1, n_use, dtype=np.int64)
            if n_use < n_total
            else np.arange(n_total, dtype=np.int64)
        )
        bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
        my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]

        tagger = ToolArgsTokenTagger(
            ctok,
            rec_tail8=int(cfg.get("rec_tail8", 0)),
            split_rec_args=bool(cfg.get("split_rec_args", False)),
            purified_cat8=bool(cfg.get("purified_cat8", False)),
            rec_think=bool(cfg.get("rec_think", False)),
            rec_fail_tool=bool(cfg.get("rec_fail_tool", False)),
        )
        bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
        use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
        res0_mode = int(cfg.get("res0_loop_trunc", 0))
        trunc_ctx = _build_res0_trunc_ctx(ctok) if res0_mode > 0 else None

        u16_shard = os.path.join(retok_dir, f"shard_{rank}.u16")
        cats_shard = os.path.join(retok_dir, f"shard_{rank}.cats")
        lens_shard = os.path.join(retok_dir, f"shard_{rank}_lens.npy")
        cuts_shard = os.path.join(retok_dir, f"shard_{rank}_cuts.npy")
        done_shard = os.path.join(retok_dir, f"shard_{rank}_done.json")

        t_rp0 = time.perf_counter()
        my_lens = []
        my_cuts = []
        with open(u16_shard, "wb") as f_u16, open(cats_shard, "wb") as f_cats:
            if len(my_docs) > 0:
                chunk_sz = 24
                doc_chunks = [my_docs[i:i + chunk_sz] for i in range(0, len(my_docs), chunk_sz)]

                def _fused_retok_tag_chunk(batch_idx):
                    u16_parts = []
                    cat_parts = []
                    lens = []
                    cuts = []
                    for idx in batch_idx:
                        i_d = int(idx)
                        s, hb, he = src_dec.decode_body(src_toks, int(src_offs[i_d, 0]), int(src_offs[i_d, 1]))
                        if use_enc_np:
                            ids = ctok.encode_to_numpy(s)
                        else:
                            ids = np.asarray(ctok.encode(s), dtype=np.uint16)
                        n_ids = len(ids)
                        n_i = n_ids + int(hb) + int(he)
                        arr = np.empty(n_i, dtype=np.uint16)
                        pos = 0
                        if hb:
                            arr[0] = bos_id
                            pos = 1
                        if n_ids > 0:
                            arr[pos:pos + n_ids] = ids
                            pos += n_ids
                        if he:
                            arr[pos] = eos_id
                        u16_parts.append(arr)
                        lens.append(n_i)
                        cuts.append(_compute_doc_res0_cut_len(arr, trunc_ctx, res0_mode) if trunc_ctx is not None else -1)
                        if n_i > 0:
                            has_eos = int(arr[-1]) == eos_id
                            ids_no_eos = arr[:n_i - int(has_eos)].astype(np.int64)
                            cat_parts.append(tagger.tag_session_slice(ids_no_eos, 0, n_i))
                    raw_u16 = np.concatenate(u16_parts).tobytes() if u16_parts else b""
                    raw_cat = np.concatenate(cat_parts).tobytes() if cat_parts else b""
                    return raw_u16, raw_cat, lens, cuts

                with ThreadPoolExecutor(max_workers=worker_threads) as pool:
                    for raw_u16, raw_cat, lens, cuts in pool.map(_fused_retok_tag_chunk, doc_chunks):
                        if raw_u16:
                            f_u16.write(raw_u16)
                        if raw_cat:
                            f_cats.write(raw_cat)
                        my_lens.extend(lens)
                        my_cuts.extend(cuts)

        np.save(lens_shard, np.asarray(my_lens, dtype=np.int64))
        if res0_mode > 0:
            np.save(cuts_shard, np.asarray(my_cuts, dtype=np.int32))
        dt_rp = time.perf_counter() - t_rp0
        done_tmp = done_shard + f".tmp.{os.getpid()}"
        with open(done_tmp, "w", encoding="utf-8") as fd:
            json.dump({"retok_pretag_s": round(dt_rp, 2), "threads": int(worker_threads), "n_docs": int(len(my_lens))}, fd)
        os.replace(done_tmp, done_shard)
        return 0
    finally:
        shutil.rmtree(_jit_root, ignore_errors=True)


def _spawn_async_cpu_prep(src_offs: np.ndarray, train_dir: str, tok_src_path: str, args, rank: int, world: int, use_ddp: bool):
    n_total = len(src_offs)
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        est_u16_bytes = int(int(src_offs[-1, 1]) * 2.5) if n_total else (1 << 20)
        prep_dir = _pick_retok_dir(est_u16_bytes, args.out)
        bcast = [prep_dir]
    else:
        bcast = [None]
    if use_ddp:
        dist.broadcast_object_list(bcast, src=0)
    prep_dir = str(bcast[0])

    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    worker_threads = max(2, min(10, n_cpu // max(1, world)))
    use_rec_split = (abs(float(args.rec_args_mult) - 1.0) > 1e-6) or (float(args.rec_sess_boost) > 0.0)
    use_rec_think = abs(float(args.rec_think_mult) - 1.0) > 1e-6
    use_rec_fail_tool = abs(float(args.rec_fail_tool_mult) - 1.0) > 1e-6
    cfg = {
        "rank": int(rank),
        "world": int(world),
        "ppid": int(os.getpid()),
        "train_dir": str(train_dir),
        "tok_src_path": str(tok_src_path),
        "out_dir": str(args.out),
        "retok_dir": prep_dir,
        "target_vocab": int(args.target_vocab),
        "tok_fit_docs": int(args.tok_fit_docs),
        "seed": int(args.seed),
        "tok_fit_slice_toks": int(args.tok_fit_slice_toks),
        "tok_fit_max_mb": float(args.tok_fit_max_mb),
        "tok_fit_tc_frac": float(args.tok_fit_tc_frac),
        "tok_pat": str(args.tok_pat),
        "retok_max_s": float(args.retok_max_s),
        "max_steps": int(args.max_steps),
        "seq_len": int(args.seq_len),
        "batch": int(args.batch),
        "extra_enable": int(args.extra_enable),
        "extra_p_max": float(args.extra_p_max),
        "rec_tail8": int(args.rec_tail8),
        "split_rec_args": bool(use_rec_split),
        "purified_cat8": bool(args.purified_cat8),
        "rec_think": bool(use_rec_think),
        "rec_fail_tool": bool(use_rec_fail_tool),
        "res0_loop_trunc": int(args.res0_loop_trunc),
        "worker_threads": int(worker_threads),
    }
    cfg_path = os.path.join(prep_dir, f"worker_cfg_{rank}.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    w_env = dict(os.environ)
    w_env["CUDA_VISIBLE_DEVICES"] = ""
    w_env["LOCAL_RANK"] = f"{rank}_prep"
    w_env["OMP_NUM_THREADS"] = "1"
    w_env["RAYON_NUM_THREADS"] = str(worker_threads)
    proc = subprocess.Popen(
        [sys.executable, "-B", os.path.abspath(__file__), "--_cpu_prep_worker", cfg_path],
        env=w_env,
    )
    return proc, prep_dir, time.perf_counter()


def _join_async_cpu_prep(proc: subprocess.Popen, prep_dir: str, t_spawn0: float, src_offs: np.ndarray, args, rank: int, world: int, use_ddp: bool):
    t_wait0 = time.perf_counter()
    rc = proc.wait()
    if use_ddp:
        rcs = [0] * world
        dist.all_gather_object(rcs, int(rc))
        bad_rcs = [(r_i, r_v) for r_i, r_v in enumerate(rcs) if r_v != 0]
    else:
        bad_rcs = [(0, int(rc))] if rc != 0 else []
    if bad_rcs:
        err_msg = ""
        err_p = os.path.join(prep_dir, "prep_err.txt")
        if os.path.exists(err_p):
            try:
                err_msg = open(err_p, "r", encoding="utf-8").read().strip()
            except OSError:
                pass
        raise RuntimeError(f"Async CPU prep worker failed {bad_rcs}: {err_msg}")

    t_merge0 = time.perf_counter()
    merged_u16_path = os.path.join(prep_dir, "merged.u16")
    merged_cats_path = os.path.join(prep_dir, "merged_cats.u8")

    extra_disc_pre = None
    hdr_bcast = [None, None]
    if rank == 0:
        try:
            with open(os.path.join(prep_dir, "prep_meta.json"), "r", encoding="utf-8") as fm:
                prep_meta = json.load(fm)
            with open(os.path.join(prep_dir, "shard_0_done.json"), "r", encoding="utf-8") as fd:
                r0_done = json.load(fd)
            disc_p = os.path.join(prep_dir, "extra_disc.pkl")
            if os.path.isfile(disc_p):
                try:
                    with open(disc_p, "rb") as fd_d:
                        extra_disc_pre = pickle.load(fd_d)
                except Exception:
                    extra_disc_pre = None
                try:
                    os.unlink(disc_p)
                except OSError:
                    pass
            lens_list = []
            cuts_list = []
            have_cuts = True
            shard_tok_offs = [0]
            for r_i in range(world):
                lp = os.path.join(prep_dir, f"shard_{r_i}_lens.npy")
                arr_l = np.load(lp)
                lens_list.append(arr_l)
                shard_tok_offs.append(shard_tok_offs[-1] + int(arr_l.sum()))
                try:
                    os.unlink(lp)
                except OSError:
                    pass
                cp_cut = os.path.join(prep_dir, f"shard_{r_i}_cuts.npy")
                if os.path.exists(cp_cut):
                    cuts_list.append(np.load(cp_cut))
                    try:
                        os.unlink(cp_cut)
                    except OSError:
                        pass
                else:
                    have_cuts = False
            total_toks = int(shard_tok_offs[-1])
            flat_lens = np.concatenate(lens_list) if lens_list else np.zeros(0, dtype=np.int64)
            flat_cuts = (np.concatenate(cuts_list) if cuts_list else np.zeros(0, dtype=np.int32)) if (have_cuts and len(cuts_list) == world) else None
            with open(merged_u16_path, "wb") as fu:
                fu.truncate(total_toks * 2)
            with open(merged_cats_path, "wb") as fc:
                fc.truncate(total_toks)
            hdr_bcast = [(flat_lens, flat_cuts, shard_tok_offs, prep_meta, r0_done), None]
        except BaseException as exc:
            traceback.print_exc()
            hdr_bcast = [None, repr(exc)]
    if use_ddp:
        dist.broadcast_object_list(hdr_bcast, src=0)
    if hdr_bcast[1] is not None or hdr_bcast[0] is None:
        raise RuntimeError(f"Async CPU prep merge header failed: {hdr_bcast[1]}")

    flat_lens, flat_cuts, shard_tok_offs, prep_meta, r0_done = hdr_bcast[0]
    total_toks = int(shard_tok_offs[-1])
    my_tok_off = int(shard_tok_offs[rank])
    u16_shard = os.path.join(prep_dir, f"shard_{rank}.u16")
    cats_shard = os.path.join(prep_dir, f"shard_{rank}.cats")

    if int(shard_tok_offs[rank + 1]) > my_tok_off:
        fd_u = os.open(merged_u16_path, os.O_WRONLY)
        try:
            _copy_file_to_offset(u16_shard, fd_u, my_tok_off * 2)
        finally:
            os.close(fd_u)
        fd_c = os.open(merged_cats_path, os.O_WRONLY)
        try:
            _copy_file_to_offset(cats_shard, fd_c, my_tok_off)
        finally:
            os.close(fd_c)

    for p_rm in (
        u16_shard,
        cats_shard,
        os.path.join(prep_dir, f"shard_{rank}_done.json"),
        os.path.join(prep_dir, f"worker_cfg_{rank}.json"),
    ):
        try:
            if os.path.exists(p_rm):
                os.unlink(p_rm)
        except OSError:
            pass
    if rank == 0:
        try:
            os.unlink(os.path.join(prep_dir, "prep_meta.json"))
        except OSError:
            pass

    if use_ddp:
        dist.barrier()

    ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    if len(ends) > 0:
        starts[0] = 0
        if len(ends) > 1:
            starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    n_total = len(src_offs)
    n_use = int(prep_meta["n_use"])
    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )
    toks = np.memmap(merged_u16_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(merged_cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    wait_post_pf = time.perf_counter() - t_wait0
    merge_s = time.perf_counter() - t_merge0
    retok_stats = {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(float(r0_done.get("retok_pretag_s", 0.0)), 2),
        "post_pf_wait_s": round(wait_post_pf, 2),
        "merge_s": round(merge_s, 2),
        "cal_mb_s_per_rank": float(prep_meta.get("cal_mb_s", 0.0)),
        "threads_per_rank": int(r0_done.get("threads", 0)),
        "tmp_dir": prep_dir,
        "async_overlap": True,
        "pre_doc_cuts": flat_cuts,
    }
    return (
        ctok,
        toks,
        new_offs,
        doc_indices,
        cats_mmap,
        extra_disc_pre,
        float(prep_meta.get("tok_fit_s", 0.0)),
        round(merge_s, 2),
        retok_stats,
    )


def load_source_tokens(split_dir: str):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    return toks, off


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    """9..14-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts14 = np.zeros(14, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts14 += np.bincount(cats_mmap[slo:shi], minlength=14)[:14]
    counts = counts14[:9].copy()
    counts[0] += counts14[12]
    counts[3] += counts14[11]
    counts[6] += counts14[9]
    counts[7] += counts14[10]
    counts[8] += counts14[13]
    tot = max(1, int(counts.sum()))
    args_cnt = int(counts[6] + counts[7])
    w_tc_shell, w_reply, anneal_min = args.w_tc_shell, args.w_reply, args.anneal_min
    if args_cnt / tot < 0.002:
        if counts[5] > 0:
            w_tc_shell = args.w_args
        if counts[4] > 0:
            w_reply = args.w_args
        if args_cnt == 0:
            anneal_min = 1.0
    return counts, w_tc_shell, w_reply, anneal_min


# ---------------------- Within-Repo PPS + Golden-Ratio Epoch Resampler + Unseen Holdout Split + 1-Win Serpentine FFD
def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    sh_positions = np.flatnonzero(head == tagger.sh_id)
    for p in sh_positions:
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def compute_prompt_hashes_and_shards(toks, offs: np.ndarray, tagger, n_shards: int, seed: int):
    """Computes 64-bit prompt hashes, session hashes, and antithetic shard assignments."""
    n = len(offs)
    if n == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0, 1
    eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
    prompt_hashes = np.empty(n, dtype=np.uint64)
    sess_hashes = np.empty(n, dtype=np.uint64)
    by_prompt = collections.defaultdict(list)
    for s in range(n):
        slo, shi = int(offs[s, 0]), int(offs[s, 1])
        head = np.asarray(toks[slo:min(shi, slo + 4096)])
        end_u = _find_first_asst_pos(head, tagger)
        if end_u < 0 and shi - slo > 4096:
            head = np.asarray(toks[slo:min(shi, slo + 32768)])
            end_u = _find_first_asst_pos(head, tagger)
        if end_u <= 0:
            if eot_id is not None:
                eots = np.flatnonzero(head == eot_id)
                end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
            else:
                end_u = min(len(head), 512)
        ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
        sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
        sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
        prompt_hashes[s] = np.uint64(ph)
        sess_hashes[s] = np.uint64(sh)
        by_prompt[ph].append(s)

    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return prompt_hashes, sess_hashes, np.zeros(n, dtype=np.int32), len(by_prompt), 1

    rng = np.random.default_rng((seed, 314159))
    shard_of = np.zeros(n, dtype=np.int32)
    for ph in sorted(by_prompt.keys()):
        grp = by_prompt[ph]
        k = len(grp)
        if k > 1:
            grp = list(grp)
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return prompt_hashes, sess_hashes, shard_of, len(by_prompt), eff_shards


def pick_unseen_holdout_docs(
    offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int,
    prefer_res1: bool = False,
):
    """Picks up to `k_holdout` unseen-repo (or singleton-prompt) sessions strictly from `--data/train`.
    When `prefer_res1=True` and `resolved` labels are present, prioritizes `resolved==1` sessions from
    singleton repos (matching official `heldout/dev successful only` evaluation).
    """
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    singletons = []
    has_real_repos = False
    if meta is not None:
        res_arr, repos = meta[0], meta[1]
        rc = collections.Counter(r for r in repos if r)
        has_real_repos = len(rc) >= 8
        if prefer_res1 and np.any(res_arr == 1):
            singletons = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and min_l <= lens[i] <= max_l
            ]
        if len(singletons) < k_holdout:
            seen = set(singletons)
            extra_s = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and i not in seen
            ]
            singletons.extend(extra_s)
        # If rc==1 repos are exhausted (e.g. sub10 has 27 eligible singletons), take <=1 doc from rc==2 repos
        # and NEVER fall through to rc > 2 multi-session training repos (prevents seen-repo leakage).
        if len(singletons) < k_holdout:
            seen = set(singletons)
            used_rc2 = set()
            for res_pass in ((1,) if (prefer_res1 and np.any(res_arr == 1)) else (), (None,)):
                for i in range(n):
                    if len(singletons) >= k_holdout:
                        break
                    if i in seen or not repos[i] or rc[repos[i]] != 2 or repos[i] in used_rc2:
                        continue
                    if not (min_l <= lens[i] <= max_l):
                        continue
                    if res_pass == (1,) and res_arr[i] != 1:
                        continue
                    singletons.append(i)
                    seen.add(i)
                    used_rc2.add(repos[i])

    if (not has_real_repos) and len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen = set(singletons)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen]
        singletons.extend(extra)
    if (not has_real_repos) and len(singletons) < k_holdout:
        seen = set(singletons)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in seen]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    if meta is not None and prefer_res1 and np.any(meta[0] == 1):
        res_arr = meta[0]
        r1 = [i for i in singletons if res_arr[i] == 1]
        r0 = [i for i in singletons if res_arr[i] != 1]
        rng.shuffle(r1)
        rng.shuffle(r0)
        picked = (r1 + r0)[:k_holdout]
    else:
        rng.shuffle(singletons)
        picked = singletons[:k_holdout]
    return sorted(int(x) for x in picked)


def compute_selection_plan(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    tier_a_frac: float,
    repo_alpha: float,
    res0_rel: float,
    dup_rel: float,
    sampler_mode: str = "sr37",
    tmsars_res0_rel: float = 0.80,
    tmsars_res1_dup_rel: float = 0.90,
    tmsars_dup_rel: float = 0.35,
    tmsars_repo_alpha: float = 0.25,
    adaptive_multi_win: bool = False,
    max_wins_per_sess: int = 1,
    res1_mw_only: bool = False,
    ctx_warmup: int = 8192,
    uninvert_sampler: bool = True,
    wide64_prim_toks: float = 0.0,
    rec_arg_by_doc: np.ndarray = None,
    rec_sess_boost: float = 0.0,
):
    """Within-Repo PPS (`sr37`) or Target-Matched Stratified Anti-Repetition Sampling (`tmsars`), excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    _res_for_mw = meta[0] if (meta is not None and len(meta) >= 1) else None
    if one_win_per_sess:
        if int(max_wins_per_sess) > 1:
            warm_mw = min(max(0, int(ctx_warmup)), max(1, T // 12))
            stride_mw = max(1, T - warm_mw)
            k_mw = np.where(
                lens <= T,
                1,
                np.minimum(int(max_wins_per_sess), np.maximum(1, (lens + stride_mw // 2) // stride_mw)),
            )
            if res1_mw_only and _res_for_mw is not None and len(_res_for_mw) == N:
                k_mw = np.where(_res_for_mw == 0, 1, k_mw)
            eff_L = np.where(lens <= T, lens.astype(np.float64), (k_mw * T).astype(np.float64))
        else:
            eff_L = np.minimum(lens, T).astype(np.float64)
    elif adaptive_multi_win:
        warm = min(max(0, int(ctx_warmup)), max(1, T // 12))
        stride_eff = max(1, T - warm)
        k_win = np.where(lens <= T, 1, np.maximum(1, np.rint(lens / float(stride_eff)).astype(np.int64)))
        eff_L = np.where(lens <= T, lens.astype(np.float64), (k_win * T).astype(np.float64))
    else:
        eff_L = lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta[0], meta[1], meta[2]
        langs = meta[3] if len(meta) >= 5 else [""] * N
        srcs = meta[4] if len(meta) >= 5 else [""] * N
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * max(1, N - len(holdout_set)))) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_i)) < len(non_empty_i))
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        langs = [""] * N
        srcs = [""] * N
        use_repo = False
        use_res = False
        use_inst = False

    if use_repo:
        repo_map = {}
        repo_ids = np.empty(N, dtype=np.int32)
        for i, r in enumerate(repos):
            rk = r if r else "__unknown__"
            rid = repo_map.get(rk)
            if rid is None:
                rid = len(repo_map)
                repo_map[rk] = rid
            repo_ids[i] = rid
        n_repos = len(repo_map)
    else:
        repo_ids = np.zeros(N, dtype=np.int32)
        n_repos = 1

    by_inst = collections.defaultdict(list)
    if use_inst:
        for i in range(N):
            if is_hold[i]:
                continue
            key = insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"
            by_inst[key].append(i)
    else:
        for i in range(N):
            if is_hold[i]:
                continue
            by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(
                grp,
                key=lambda idx: (
                    (1 if (use_res and res_arr[idx] == 1) else 0),
                    -abs(int(lens[idx]) - med_len),
                    -idx,
                ),
            )
            is_prim[best] = True

    mode = str(sampler_mode).strip().lower()
    if mode == "tmsars" and use_res:
        # Target-Matched Stratified Anti-Repetition Sampling (`P_target(lang, src)` estimated strictly from train `res==1`)
        strata_map = {}
        strata_ids = np.empty(N, dtype=np.int32)
        for i in range(N):
            sk = (langs[i] or "__unk__", srcs[i] or "__unk__")
            sid = strata_map.get(sk)
            if sid is None:
                sid = len(strata_map)
                strata_map[sk] = sid
            strata_ids[i] = sid
        n_strata = len(strata_map)

        repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
        if use_repo:
            pos_rt = repo_toks[repo_toks > 0]
            med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
            repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-float(tmsars_repo_alpha)), 0.20, 2.5)
        else:
            repo_w = np.ones(n_repos, dtype=np.float64)

        q_raw = np.ones(N, dtype=np.float64)
        for i in range(N):
            if is_hold[i]:
                q_raw[i] = 0.0
                continue
            r1 = (res_arr[i] == 1)
            pr = bool(is_prim[i])
            if r1 and pr:
                q_raw[i] = 1.0
            elif r1 and (not pr):
                q_raw[i] = float(tmsars_res1_dup_rel)
            elif (not r1) and pr:
                q_raw[i] = float(tmsars_res0_rel)
            else:
                q_raw[i] = float(tmsars_res0_rel) * float(tmsars_dup_rel)
        w_item = q_raw * repo_w[repo_ids]
        w_item[is_hold] = 0.0

        # Target token share per stratum from train `res==1`
        r1_mask = (~is_hold) & (res_arr == 1)
        r1_toks_by_s = np.bincount(strata_ids[r1_mask], weights=eff_L_train[r1_mask], minlength=n_strata)
        tot_r1_toks = float(r1_toks_by_s.sum())
        p_target = r1_toks_by_s / max(1.0, tot_r1_toks)
        tot_by_s = np.bincount(strata_ids, weights=eff_L_train, minlength=n_strata)
        # Largest achievable total kept tokens `M` so `M * p_target[s] <= tot_by_s[s]` for all strata with `p_target[s] > 0`
        M_max = float("inf")
        for s in range(n_strata):
            if p_target[s] > 1e-4 and tot_by_s[s] > 0:
                M_max = min(M_max, 0.99 * tot_by_s[s] / p_target[s])
        tot_eff = float(eff_L_train.sum())
        if not math.isfinite(M_max) or M_max <= 0.0:
            M_max = tot_eff
        M_budget = min(tot_eff, M_max)
        p_inc = np.zeros(N, dtype=np.float32)
        for s in range(n_strata):
            idx_s = np.where((strata_ids == s) & (~is_hold))[0]
            if len(idx_s) == 0:
                continue
            tgt_s = M_budget * p_target[s]
            if tgt_s <= 0.0:
                continue
            L_s = eff_L_train[idx_s]
            w_s = w_item[idx_s]
            if tgt_s >= 0.995 * float(L_s.sum()):
                p_inc[idx_s] = 1.0
            else:
                lo, hi = 0.0, 500.0
                for _ in range(45):
                    mid = 0.5 * (lo + hi)
                    if float(np.sum(np.minimum(1.0, mid * w_s) * L_s)) < tgt_s:
                        lo = mid
                    else:
                        hi = mid
                p_inc[idx_s] = np.minimum(1.0, 0.5 * (lo + hi) * w_s).astype(np.float32)
        p_inc[is_hold] = 0.0
        exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
        py_mask = np.array([(l.lower() == "python") for l in langs], dtype=bool)
        py_share = float(np.sum(p_inc[py_mask].astype(np.float64) * eff_L_train[py_mask])) / max(1.0, exp_kept_toks)
        r1_share = float(np.sum(p_inc[r1_mask].astype(np.float64) * eff_L_train[r1_mask])) / max(1.0, exp_kept_toks)
        stats = {
            "mode": "tmsars",
            "n_tot": int(N),
            "n_holdout": int(is_hold.sum()),
            "tot_eff_B": round(tot_eff / 1e9, 4),
            "exp_kept_B": round(exp_kept_toks / 1e9, 4),
            "exp_kept_toks": float(exp_kept_toks),
            "py_share": round(py_share, 4),
            "res1_share": round(r1_share, 4),
            "n_strata": int(n_strata),
            "use_repo": bool(use_repo),
            "use_res": bool(use_res),
            "use_inst": bool(use_inst),
            "n_repos_tot": int(n_repos),
        }
        return p_inc, repo_ids, stats

    tot_eff = float(eff_L_train.sum())
    horizon_rho = (float(wide64_prim_toks) / max(1.0, tot_eff)) if float(wide64_prim_toks) > 0.0 else 0.0
    wide64_active = False
    if (
        float(wide64_prim_toks) >= 1.15 * tot_eff
        and tot_eff > 0.0
        and use_repo
        and use_res
        and abs(float(tier_a_frac) - 0.75) < 1e-6
        and abs(float(res0_rel) - 0.16) < 1e-6
    ):
        tier_a_frac, res0_rel, dup_rel = 0.88, 0.24, 0.30
        wide64_active = True

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        unk_rid = repo_map.get("__unknown__")
        if unk_rid is not None:
            repo_w[unk_rid] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    if float(rec_sess_boost) > 0.0 and rec_arg_by_doc is not None and len(rec_arg_by_doc) == N:
        q_raw *= 1.0 + float(rec_sess_boost) * np.minimum(2.0, rec_arg_by_doc / 256.0)
    q_raw[is_hold] = 0.0

    if uninvert_sampler:
        score = repo_w[repo_ids] * q_raw
    else:
        repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
        mean_q = repo_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * (q_raw / np.maximum(mean_q[repo_ids], 1e-6))
    score[is_hold] = 0.0
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff:
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_hold] = 0.0

    exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    stats = {
        "mode": "sr37",
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(exp_kept_toks / 1e9, 4),
        "exp_kept_toks": float(exp_kept_toks),
        "eff_tier_a": round(float(tier_a_frac), 4),
        "horizon_rho": round(float(horizon_rho), 4),
        "wide64": bool(wide64_active),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int, force_one_per_repo: bool = True):
        self.N = len(p_inc)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in holdout_set and p_inc[i] > 0.0:
                by_repo[int(repo_ids[i])].append(i)

        rng = np.random.default_rng((int(seed), 424242))
        always_list = []
        rest_idx_parts, rest_cp_parts, rest_cc_parts, rest_u0_parts = [], [], [], []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            if force_one_per_repo:
                always_list.append(grp[0])
                rem_grp = grp[1:]
            else:
                rem_grp = grp
            u0 = float(rng.random())
            if len(rem_grp) > 0:
                r_idxs = np.asarray(rem_grp, dtype=np.int64)
                ps = p_inc[r_idxs].astype(np.float64)
                cc = np.cumsum(ps)
                cp = np.empty_like(cc)
                cp[0] = 0.0
                cp[1:] = cc[:-1]
                rest_idx_parts.append(r_idxs)
                rest_cp_parts.append(cp)
                rest_cc_parts.append(cc)
                rest_u0_parts.append(np.full(len(r_idxs), u0, dtype=np.float64))

        self.always_idx = np.asarray(always_list, dtype=np.int64) if always_list else np.zeros(0, dtype=np.int64)
        if rest_idx_parts:
            self.rest_idx = np.concatenate(rest_idx_parts)
            self.rest_c_prev = np.concatenate(rest_cp_parts)
            self.rest_c_curr = np.concatenate(rest_cc_parts)
            self.rest_u0 = np.concatenate(rest_u0_parts)
        else:
            self.rest_idx = np.zeros(0, dtype=np.int64)
            self.rest_c_prev = np.zeros(0, dtype=np.float64)
            self.rest_c_curr = np.zeros(0, dtype=np.float64)
            self.rest_u0 = np.zeros(0, dtype=np.float64)

    def sample_mask(self, epoch: int) -> np.ndarray:
        keep = np.zeros(self.N, dtype=bool)
        if self.N == 0:
            return keep
        if len(self.always_idx) > 0:
            keep[self.always_idx] = True
        if len(self.rest_idx) > 0:
            u = (self.rest_u0 + float(epoch) * self.PHI) % 1.0
            hit = np.floor(u + self.rest_c_curr) > np.floor(u + self.rest_c_prev)
            keep[self.rest_idx[hit]] = True
        return keep


_PAD_STRIDE = 64


class _ArgsSpanIndex:
    """Exact token-level `<tool_args>` (`cat in {6, 7}`) positivity index using a 64-token block prefix sum (`~22 MB`)."""

    __slots__ = ("cats", "n", "blk_csum")

    def __init__(self, cats_mmap: np.ndarray):
        self.cats = cats_mmap
        n = int(len(cats_mmap))
        self.n = n
        n_blk = (n + 63) >> 6
        blk_csum = np.zeros(n_blk + 1, dtype=np.int32)
        chunk_blks = 65536  # 4 MiB chunks -> L3-cache friendly, ~35 ms for 350M tokens
        acc = 0
        for b0 in range(0, n_blk, chunk_blks):
            b1 = min(n_blk, b0 + chunk_blks)
            i0 = b0 << 6
            i1 = min(n, b1 << 6)
            sl = np.asarray(cats_mmap[i0:i1], dtype=np.uint8)
            m = ((sl == 6) | (sl == 7) | (sl == 9) | (sl == 10)).astype(np.uint8)
            rem = len(m) & 63
            if rem:
                m = np.pad(m, (0, 64 - rem))
            bc = m.reshape(-1, 64).sum(axis=1, dtype=np.int32)
            cs = np.cumsum(bc, dtype=np.int32) + acc
            blk_csum[b0 + 1:b1 + 1] = cs
            acc = int(cs[-1])
        self.blk_csum = blk_csum

    def has_args(self, a: int, b: int) -> bool:
        if a >= b:
            return False
        ba = (a + 63) >> 6
        bb = b >> 6
        cats = self.cats
        if ba >= bb:
            sl = cats[a:b]
            return bool(np.any((sl == 6) | (sl == 7) | (sl == 9) | (sl == 10)))
        if int(self.blk_csum[bb]) > int(self.blk_csum[ba]):
            return True
        la = ba << 6
        if a < la:
            sl = cats[a:la]
            if np.any((sl == 6) | (sl == 7) | (sl == 9) | (sl == 10)):
                return True
        rb = bb << 6
        if rb < b:
            sl = cats[rb:b]
            if np.any((sl == 6) | (sl == 7) | (sl == 9) | (sl == 10)):
                return True
        return False


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    win_jitter: bool = False,
    adaptive_multi_win: bool = False,
    args_idx: _ArgsSpanIndex = None,
    max_wins_per_sess: int = 1,
    res_arr: np.ndarray = None,
    res1_mw_only: bool = False,
    mw_dedup_sf: bool = False,
):
    """Packs `<=T` sessions intact and `>T` sessions via Rotating Eval-Aligned FFD (`L=T, S=T//2`),
    filtering `>T` candidate windows to `<tool_args>`-positive spans when `args_idx` is supplied.
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    stride_mw = max(1, T - warm)
    mw_cap = max(1, int(max_wins_per_sess))
    full_bins = []
    short_segs = []
    ep_i = int(epoch)
    has_args_fn = args_idx.has_args if args_idx is not None else None
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        n = shi - slo
        if n <= 0:
            continue
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0))
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            eff_mw_cap = 1 if (res1_mw_only and res_arr is not None and 0 <= s_idx < len(res_arr) and int(res_arr[s_idx]) == 0) else mw_cap
            k_target = 1 if eff_mw_cap <= 1 else min(eff_mw_cap, max(1, (n + stride_mw // 2) // stride_mw))
            if k_target > 1 and n_win > 1:
                cands = []
                pos_cands = []
                for w in range(n_win):
                    if w == 0:
                        lo_w, hi_w, sf_w = slo, slo + T, 0
                    elif w == n_win - 1:
                        lo_w, hi_w, sf_w = shi - T, shi, warm
                    else:
                        lo_w = slo + w * S
                        hi_w = lo_w + T
                        sf_w = warm
                    if cands and lo_w == cands[-1][0]:
                        continue
                    c = (lo_w, hi_w, sf_w)
                    cands.append(c)
                    if has_args_fn is not None and has_args_fn(lo_w + sf_w, hi_w):
                        pos_cands.append(c)
                pool_c = pos_cands if pos_cands else cands
                m_pool = len(pool_c)
                k_emit = min(k_target, m_pool)
                if k_emit >= m_pool:
                    picks = list(pool_c)
                else:
                    picks = []
                    for j_b in range(k_emit):
                        b_lo = (j_b * m_pool) // k_emit
                        b_hi = max(b_lo + 1, ((j_b + 1) * m_pool) // k_emit)
                        bucket = pool_c[b_lo:b_hi]
                        picks.append(bucket[(ep_i + hv + j_b) % len(bucket)])
                resolved_picks = []
                for j_b, pick in enumerate(picks):
                    if ep_i * k_emit >= max(2, m_pool) and (n - T) > 1:
                        reg_lo = (j_b * (n - T)) // k_emit
                        reg_hi = max(reg_lo + 1, ((j_b + 1) * (n - T)) // k_emit)
                        for try_k in range(8):
                            z = (((hv + j_b + 1) * 0x9E3779B97F4A7C15) ^ (((ep_i * 17 + try_k + 1) + j_b * 31) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                            z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                            lo_j = 0 if (j_b == 0 and (z & 7) == 0) else (reg_lo + int((z >> 3) % max(1, reg_hi - reg_lo)))
                            sf_j = 0 if lo_j == 0 else min(warm, lo_j)
                            c_lo_j = slo + lo_j
                            c_hi_j = c_lo_j + T
                            if (not pos_cands) or has_args_fn(c_lo_j + sf_j, c_hi_j):
                                pick = (c_lo_j, c_hi_j, sf_j)
                                break
                    resolved_picks.append(pick)
                if mw_dedup_sf and len(resolved_picks) > 1:
                    resolved_picks.sort(key=lambda x: x[0])
                    prev_hi = slo
                    for j_b, (p_lo, p_hi, p_sf) in enumerate(resolved_picks):
                        if j_b > 0 and prev_hi > p_lo + p_sf:
                            p_sf = max(p_sf, prev_hi - p_lo)
                            if p_lo + p_sf >= p_hi:
                                continue
                            if pos_cands and has_args_fn is not None and not has_args_fn(p_lo + p_sf, p_hi):
                                continue
                        prev_hi = max(prev_hi, p_hi)
                        full_bins.append([(s_idx, p_lo, p_hi, p_sf)])
                else:
                    for p_lo, p_hi, p_sf in resolved_picks:
                        full_bins.append([(s_idx, p_lo, p_hi, p_sf)])
            elif win_jitter and ep_i >= 1 and (n - T) > 1:
                z = (((hv + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                if (z & 3) == 0:
                    lo = 0
                else:
                    lo = 1 + int((z >> 2) % (n - T))
                sf = 0 if lo == 0 else min(warm, lo)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
            elif has_args_fn is not None and n_win > 1:
                cands = []
                pos_cands = []
                for w in range(n_win):
                    if w == 0:
                        lo_w, hi_w, sf_w = slo, slo + T, 0
                    elif w == n_win - 1:
                        lo_w, hi_w, sf_w = shi - T, shi, warm
                    else:
                        lo_w = slo + w * S
                        hi_w = lo_w + T
                        sf_w = warm
                    if cands and lo_w == cands[-1][0]:
                        continue
                    c = (lo_w, hi_w, sf_w)
                    cands.append(c)
                    if has_args_fn(lo_w + sf_w, hi_w):
                        pos_cands.append(c)
                pool_c = pos_cands if pos_cands else cands
                pick = pool_c[(ep_i + hv) % len(pool_c)]
                if ep_i >= max(2, len(pool_c)) and (n - T) > 1:
                    for try_k in range(8):
                        z = (((hv + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i * 17 + try_k + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                        lo_j = 0 if (z & 7) == 0 else (1 + int((z >> 3) % (n - T)))
                        sf_j = 0 if lo_j == 0 else min(warm, lo_j)
                        c_lo_j = slo + lo_j
                        c_hi_j = c_lo_j + T
                        if (not pos_cands) or has_args_fn(c_lo_j + sf_j, c_hi_j):
                            pick = (c_lo_j, c_hi_j, sf_j)
                            break
                full_bins.append([(s_idx, pick[0], pick[1], pick[2])])
            else:
                w = (ep_i + hv) % n_win
                if w == 0:
                    full_bins.append([(s_idx, slo, slo + T, 0)])
                elif w == n_win - 1:
                    full_bins.append([(s_idx, shi - T, shi, warm)])
                else:
                    lo = w * S
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        elif adaptive_multi_win:
            stride_eff = max(1, T - warm)
            k_win = max(1, int(round(n / float(stride_eff))))
            if k_win == 1:
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                if win_jitter and ep_i >= 1 and (n - T) > 1:
                    z = (((hv + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                    z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                    lo = 0 if (z & 3) == 0 else int((z >> 2) % (n - T + 1))
                else:
                    lo = 0 if ((ep_i + hv) & 1) == 0 else (n - T)
                sf = 0 if lo == 0 else min(warm, lo)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
            else:
                step_span = (n - T) / float(max(1, k_win - 1))
                jit_max = max(0, int(step_span * 0.25))
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                prev_end = 0
                for j in range(k_win):
                    base_lo = int(round(j * step_span))
                    if win_jitter and ep_i >= 1 and 0 < j < k_win - 1 and jit_max > 0:
                        z = (((hv + j + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                        delta = int(z % (2 * jit_max + 1)) - jit_max
                        lo = max(0, min(n - T, base_lo + delta))
                    else:
                        lo = max(0, min(n - T, base_lo))
                    sf = 0 if j == 0 else min(warm, max(0, prev_end - lo))
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
                    prev_end = max(prev_end, lo + T)
        else:
            if win_jitter and ep_i >= 1 and (n - T) > 1:
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                z = (((hv + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                j0 = int(z % min(S, n - T))
                lo, prev = j0, j0
            else:
                lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = max(0, prev - lo)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf)])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, b_idx))

    return full_bins + packed_bins


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    """Exact L-layer causal FA3 attention-area cost (accounting for sliding-window vs global layers)."""
    if not layer_windows:
        layer_windows = [-1]
    n_layers = float(len(layer_windows))
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * n_layers)

    def _seg_area(L: int) -> float:
        lf = float(L)
        a = 0.0
        for w in layer_windows:
            if w < 0 or L <= w:
                a += 0.5 * lf * lf
            else:
                wf = float(w)
                a += wf * lf - 0.5 * wf * wf
        return a

    pad_tile_area = _seg_area(_PAD_STRIDE)
    costs = np.empty(len(bins), dtype=np.float64)
    for i, segs in enumerate(bins):
        used = 0
        area = 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        if used < T:
            pos_after_eos = min(T, used + 1)
            first_tile = min(T, ((pos_after_eos + _PAD_STRIDE - 1) // _PAD_STRIDE) * _PAD_STRIDE)
            r_first = first_tile - pos_after_eos
            if r_first > 0:
                area += _seg_area(r_first)
            rem = max(0, T - first_tile)
            if rem > 0:
                n_full = rem // _PAD_STRIDE
                r_last = rem % _PAD_STRIDE
                area += n_full * pad_tile_area + (_seg_area(r_last) if r_last > 0 else 0.0)
        costs[i] = area * inv_norm
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray,
    T: int,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    layer_windows=None,
    win_jitter: bool = False,
    adaptive_multi_win: bool = False,
    args_idx: _ArgsSpanIndex = None,
    max_wins_per_sess: int = 1,
    res_arr: np.ndarray = None,
    res1_mw_only: bool = False,
    mw_dedup_sf: bool = False,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                win_jitter=win_jitter, adaptive_multi_win=adaptive_multi_win,
                args_idx=args_idx, max_wins_per_sess=max_wins_per_sess,
                res_arr=res_arr, res1_mw_only=res1_mw_only, mw_dedup_sf=mw_dedup_sf,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        win_jitter=win_jitter, adaptive_multi_win=adaptive_multi_win,
                        args_idx=args_idx, max_wins_per_sess=max_wins_per_sess,
                        res_arr=res_arr, res1_mw_only=res1_mw_only, mw_dedup_sf=mw_dedup_sf,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    """Combines antithetic shard ordering with serpentine intra-GPU pairing + inter-GPU work-matching."""
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    parts = []
    for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]):
        if hi_s > lo_s:
            parts.append(lo_s + rng.permutation(hi_s - lo_s).astype(np.int64))
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])

    blk_target = max(2 * B, int(work_match_block) * bl)
    blk_sz = (blk_target // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b:off_b + blk_sz]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun:(c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bundles = np.stack(cols, axis=1)
                bun_work = bin_costs[bundles].sum(axis=1)
                bundles = bundles[np.argsort(bun_work, kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b:off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    """64-token tile-aligned `<eos>` tail padding (`BM = BN = 64` in `inkling_attn_fused`).
    Isolates every 64-token tail tile (`4.86x` fewer `sw_fwd`+`sw_bwd` tiles, `0` far-field dummy queries,
    `0.0e+00` hidden-state diff on real prefix tokens).
    """
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_tile = ((pos + _PAD_STRIDE - 1) // _PAD_STRIDE) * _PAD_STRIDE
            if first_tile <= T:
                ids[first_tile - 1:T:_PAD_STRIDE] = eos_id


_WIN_COPY_TLS = threading.local()


def _promote_window_false_copies_np(
    seg_ids: np.ndarray, seg_cats: np.ndarray, eos_id: int, canon_lut: np.ndarray
) -> None:
    """Promotes orphan `cat == 7 -> 6` (`10 -> 9`) on cropped windows whose 2-gram antecedent was cropped out."""
    L = len(seg_ids)
    if canon_lut is None or L == 0:
        return
    n_b = L - 1 if int(seg_ids[-1]) == eos_id else L
    if n_b <= 0:
        return
    rel = np.flatnonzero((seg_cats[:n_b] == 7) | (seg_cats[:n_b] == 10))
    if len(rel) == 0:
        return
    if rel[0] == 0:
        seg_cats[0] -= 1
        rel = rel[1:]
    if len(rel) == 0 or n_b < 2:
        return
    canon_ids = canon_lut[seg_ids[:n_b]]
    i_arg = rel - 1
    arg_keys = (canon_ids[i_arg] << 16) | canon_ids[i_arg + 1]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    pres2 = getattr(_WIN_COPY_TLS, "pres2", None)
    if pres2 is None:
        pres2 = np.zeros(65536, dtype=bool)
        _WIN_COPY_TLS.pres2 = pres2
    u_low = uniq_keys & 0xFFFF
    pres2[u_low] = True
    c1_low = canon_ids[1:] if len(canon_lut) <= 65536 else (canon_ids[1:] & 0xFFFF)
    cand_q = np.flatnonzero(pres2[c1_low])
    pres2[u_low] = False
    first_q = np.full(U, n_b + 1, dtype=np.int64)
    if len(cand_q) > 0:
        bg_sub = (canon_ids[cand_q] << 16) | canon_ids[cand_q + 1]
        idx_sub = np.searchsorted(uniq_keys, bg_sub)
        hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == bg_sub)
        if np.any(hit_sub):
            np.minimum.at(first_q, idx_sub[hit_sub], cand_q[hit_sub])
    orphan = ~(first_q[inv_arg] < i_arg)
    if np.any(orphan):
        seg_cats[rel[orphan]] -= 1


def _demote_right_crop_cat8_np(
    seg_ids: np.ndarray,
    seg_cats: np.ndarray,
    eos_id: int,
    canon_lut: np.ndarray,
    purified_cat8: bool = False,
) -> None:
    """Demotes orphan `cat=8 -> 0` and `cat=13 -> 3` on right-cropped windows whose `<tool_args>` consumer was cropped out."""
    L = len(seg_ids)
    if canon_lut is None or L == 0 or int(seg_ids[-1]) == eos_id:
        return
    src_pos = np.flatnonzero((seg_cats == 8) | (seg_cats == 13))
    if len(src_pos) == 0:
        return
    is_arg = (seg_cats == 6) | (seg_cats == 7) | (seg_cats == 9) | (seg_cats == 10)
    if purified_cat8:
        arg3_end = (np.flatnonzero(is_arg[2:] & is_arg[1:-1]) + 2) if L >= 3 else np.empty(0, dtype=np.int64)
        if len(arg3_end) == 0:
            seg_cats[src_pos] = np.where(seg_cats[src_pos] == 8, 0, 3)
            return
        c64 = canon_lut[seg_ids]
        i3_arg = arg3_end - 2
        arg3_keys = (c64[i3_arg] << 32) | ((c64[i3_arg + 1] & 0xFFFF) << 16) | (c64[i3_arg + 2] & 0xFFFF)
        u3_keys, inv3 = np.unique(arg3_keys, return_inverse=True)
        U3 = len(u3_keys)
        last3 = np.full(U3, -1, dtype=np.int64)
        np.maximum.at(last3, inv3, i3_arg)
        q_mask = np.zeros(L - 2, dtype=bool)
        for d in (0, 1, 2):
            qp = src_pos - d
            qp = qp[(qp >= 0) & (qp <= L - 3)]
            q_mask[qp] = True
        q_cand = np.flatnonzero(q_mask)
        keep_mask = np.zeros(L, dtype=bool)
        if len(q_cand) > 0:
            q_keys = (c64[q_cand] << 32) | ((c64[q_cand + 1] & 0xFFFF) << 16) | (c64[q_cand + 2] & 0xFFFF)
            idx3 = np.searchsorted(u3_keys, q_keys)
            hit3 = (idx3 < U3) & (u3_keys[np.minimum(idx3, U3 - 1)] == q_keys)
            if np.any(hit3):
                vq3 = q_cand[hit3]
                uv3 = idx3[hit3]
                vq3 = vq3[vq3 < last3[uv3]]
                if len(vq3) > 0:
                    keep_mask[vq3] = True
                    keep_mask[vq3 + 1] = True
                    keep_mask[vq3 + 2] = True
        drop_pos = src_pos[~keep_mask[src_pos]]
        if len(drop_pos) > 0:
            seg_cats[drop_pos] = np.where(seg_cats[drop_pos] == 8, 0, 3)
    else:
        arg2_pos = (np.flatnonzero(is_arg[1:]) + 1) if L >= 2 else np.empty(0, dtype=np.int64)
        if len(arg2_pos) == 0:
            seg_cats[src_pos] = np.where(seg_cats[src_pos] == 8, 0, 3)
            return
        c64 = canon_lut[seg_ids]
        i2_arg = arg2_pos - 1
        arg2_keys = (c64[i2_arg] << 16) | (c64[i2_arg + 1] & 0xFFFF)
        u2_keys, inv2 = np.unique(arg2_keys, return_inverse=True)
        U2 = len(u2_keys)
        last2 = np.full(U2, -1, dtype=np.int64)
        np.maximum.at(last2, inv2, i2_arg)
        q_mask = np.zeros(L - 1, dtype=bool)
        for d in (0, 1):
            qp = src_pos - d
            qp = qp[(qp >= 0) & (qp <= L - 2)]
            q_mask[qp] = True
        q_cand = np.flatnonzero(q_mask)
        keep_mask = np.zeros(L, dtype=bool)
        if len(q_cand) > 0:
            q_keys = (c64[q_cand] << 16) | (c64[q_cand + 1] & 0xFFFF)
            idx2 = np.searchsorted(u2_keys, q_keys)
            hit2 = (idx2 < U2) & (u2_keys[np.minimum(idx2, U2 - 1)] == q_keys)
            if np.any(hit2):
                vq2 = q_cand[hit2]
                uv2 = idx2[hit2]
                vq2 = vq2[vq2 < last2[uv2]]
                if len(vq2) > 0:
                    keep_mask[vq2] = True
                    keep_mask[vq2 + 1] = True
        drop_pos = src_pos[~keep_mask[src_pos]]
        if len(drop_pos) > 0:
            seg_cats[drop_pos] = np.where(seg_cats[drop_pos] == 8, 0, 3)


_RES0_PATH_RE = re.compile(rb'(?:"path"|"file_path"|"file"|"target_file")\s*:\s*"([^"]+)"')
_RES0_BASH_CMD_RE = re.compile(rb'"command"\s*:\s*"([^"]{1,160})')
_RES0_FINAL_RE = re.compile(rb'"name": ?"(?:finish|submit)"|<function=(?:finish|submit)>')
_RES0_REV_RE = re.compile(rb"undo_edit|git checkout --|git restore |git reset --hard", re.IGNORECASE)
_RES0_MUT_RE = re.compile(
    rb'"old_str|"new_str|"old_string|"new_string|"patch"|"diff"|"file_text"|"content"|apply_patch|write_file|edit_file|"create"|"insert"',
    re.IGNORECASE,
)
_RES0_BASH_TOOL_RE = re.compile(rb'"name": ?"(?:bash|execute_bash|Bash)"|<function=(?:bash|execute_bash)>')
_RES0_BASH_MUT_RE = re.compile(
    rb"sed -i| > | >> |cat <<|git apply|rm |mv |cp |mkdir |touch |perl -i|python -c|python3 -c",
    re.IGNORECASE,
)
_RES0_ERR_RE = re.compile(
    rb'"returncode": 1|"returncode": 2|exit code 1|exit code 2|traceback \(most recent|syntaxerror:|indentationerror:|assertionerror',
    re.IGNORECASE,
)


def _build_res0_trunc_ctx(ctok):
    sp = getattr(ctok, "special_tokens", {})
    sh_id = sp.get("<|start_header_id|>")
    eh_id = sp.get("<|end_header_id|>")
    tc_open = sp.get("<tool_call>")
    tc_close = sp.get("</tool_call>")
    if sh_id is None or eh_id is None or tc_open is None or tc_close is None:
        return None
    enc = getattr(ctok, "_enc", None)
    if enc is None:
        return None
    asst_ids = np.asarray(enc.encode_ordinary("assistant"), dtype=np.int64)
    tool_ids = np.asarray(enc.encode_ordinary("tool"), dtype=np.int64)
    la = int(len(asst_ids))
    lt = int(len(tool_ids))
    if la == 0 or lt == 0:
        return None
    pb = ctok.pb
    pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
    return (
        int(sh_id), int(eh_id), int(tc_open), int(tc_close),
        asst_ids, tool_ids, la, lt, pb, pb_lens,
    )


def _compute_doc_res0_cut_len(ids: np.ndarray, ctx, mode: int = 2) -> int:
    """Fast compiled-regex single-doc loop/stagnation/bad-finish truncation offset (`cut_tok_pos + 1`, or `-1`)."""
    if ctx is None or mode <= 0:
        return -1
    L = int(len(ids))
    if L < 512:
        return -1
    sh_id, eh_id, tc_open, tc_close, asst_ids, tool_ids, la, lt, pb, pb_lens = ctx
    sh_pos_all = np.flatnonzero(ids == sh_id)
    if len(sh_pos_all) < 3:
        return -1

    m_asst_all = (sh_pos_all + 1 + la < L) & (ids[np.minimum(L - 1, sh_pos_all + 1 + la)] == eh_id)
    for j_a in range(la):
        m_asst_all &= (ids[np.minimum(L - 1, sh_pos_all + 1 + j_a)] == int(asst_ids[j_a]))
    asst_pos_idx = np.flatnonzero(m_asst_all)
    if len(asst_pos_idx) == 0:
        return -1

    scan_hi = min(L, int(sh_pos_all[asst_pos_idx[50]]) + 2) if len(asst_pos_idx) > 50 else L
    n_sh = int(np.searchsorted(sh_pos_all, scan_hi, side="left"))
    sh_pos = sh_pos_all[:n_sh]
    m_asst = m_asst_all[:n_sh]
    m_tool = (sh_pos + 1 + lt < L) & (ids[np.minimum(L - 1, sh_pos + 1 + lt)] == eh_id)
    for j_t in range(lt):
        m_tool &= (ids[np.minimum(L - 1, sh_pos + 1 + j_t)] == int(tool_ids[j_t]))

    rc_arr = np.zeros(n_sh + 1, dtype=np.int8)
    rc_arr[:-1][m_asst] = 1
    rc_arr[:-1][m_tool] = 2
    asst_hk = np.flatnonzero(rc_arr[:-1] == 1)
    if len(asst_hk) == 0:
        return -1

    p_arr = np.empty(n_sh + 1, dtype=np.int64)
    p_arr[:-1] = sh_pos
    p_arr[-1] = L - 1
    ids_scan = ids[:scan_hi]
    tc_opens = np.flatnonzero(ids_scan == tc_open)
    tc_closes = np.flatnonzero(ids_scan == tc_close)
    csum_bytes = np.cumsum(pb_lens[ids_scan], dtype=np.int64) if L > 16000 else None

    pb_get = pb.__getitem__
    join_b = b"".join
    strip_final = (int(mode) == 1)
    strip_badfin = (int(mode) == 2)

    prev_sig = None
    seen_since_mut = collections.Counter()
    seen_mut = set()
    file_edits = collections.Counter()
    bash_runs = collections.Counter()
    consec_errs = 0
    cut_tok_pos = None
    n_asst = int(len(asst_hk))
    n_asst_orig = int(len(asst_pos_idx))

    for idx in range(1, n_asst + 1):
        hk = int(asst_hk[idx - 1])
        p_asst = int(p_arr[hk])
        p_asst_end = int(p_arr[hk + 1])
        next_asst_p = int(p_arr[int(asst_hk[idx])]) if idx < n_asst else (L - 1)
        cur_bytes = int(csum_bytes[p_asst - 1]) if (csum_bytes is not None and 0 < p_asst <= len(csum_bytes)) else 0

        if idx > 50 or (idx > 6 and cur_bytes > 175000):
            cut_tok_pos = p_asst
            break

        body_lo = p_asst + 2 + la
        oi = int(np.searchsorted(tc_opens, body_lo, side="left"))
        has_tc = (oi < len(tc_opens)) and (int(tc_opens[oi]) < p_asst_end)
        if not has_tc:
            if idx > 6 and prev_sig == b"__NO_TC__":
                cut_tok_pos = p_asst
                break
            prev_sig = b"__NO_TC__"
        else:
            t1 = int(tc_opens[oi])
            ci_hi = int(np.searchsorted(tc_closes, p_asst_end, side="left")) - 1
            t2 = int(tc_closes[ci_hi]) if (ci_hi >= 0 and int(tc_closes[ci_hi]) > t1) else p_asst_end
            tc_len = t2 - (t1 + 1)
            head_hi = min(t2, t1 + 1 + 192)
            raw_head = join_b(map(pb_get, ids[t1 + 1 : head_hi].tolist()))
            if len(raw_head) < 500 and head_hi < t2:
                head_hi2 = min(t2, t1 + 1 + 512)
                raw_head = raw_head + join_b(map(pb_get, ids[head_hi:head_hi2].tolist()))
            if idx >= 3 and (strip_final or strip_badfin) and (_RES0_FINAL_RE.search(raw_head) is not None):
                if strip_final or (not seen_mut) or consec_errs >= 1 or idx > 45:
                    cut_tok_pos = p_asst
                    break
            sig = (
                (tc_len, ids[t1 + 1 : t1 + 97].tobytes(), ids[t2 - 96 : t2].tobytes())
                if tc_len > 192
                else b" ".join(raw_head.split())
            )
            head_tc = raw_head[:500]
            is_rev = _RES0_REV_RE.search(head_tc) is not None
            is_edit = _RES0_MUT_RE.search(head_tc) is not None
            is_bash = _RES0_BASH_TOOL_RE.search(head_tc) is not None
            mut = is_rev or is_edit or (is_bash and (_RES0_BASH_MUT_RE.search(head_tc) is not None))

            if idx > 6:
                if sig == prev_sig:
                    cut_tok_pos = p_asst
                    break
                if (not mut) and seen_since_mut[sig] >= 2:
                    cut_tok_pos = p_asst
                    break
                if mut and (sig in seen_mut):
                    cut_tok_pos = p_asst
                    break
                if is_rev and sum(file_edits.values()) >= 3:
                    cut_tok_pos = p_asst
                    break

            if is_edit:
                pm = _RES0_PATH_RE.search(head_tc)
                if pm:
                    fp = pm.group(1)
                    file_edits[fp] += 1
                    if idx > 8 and file_edits[fp] >= 5:
                        cut_tok_pos = p_asst
                        break
            elif is_bash and (not mut):
                cm = _RES0_BASH_CMD_RE.search(head_tc)
                if cm:
                    cmd0 = b" ".join(cm.group(1).split())
                    bash_runs[cmd0] += 1
                    if idx > 8 and bash_runs[cmd0] >= 5:
                        cut_tok_pos = p_asst
                        break

            prev_sig = sig
            if mut:
                seen_mut.add(sig)
                seen_since_mut.clear()
            else:
                seen_since_mut[sig] += 1

        if int(rc_arr[hk + 1]) == 2:
            tr_lo = p_asst_end + 2 + lt
            tr_len = next_asst_p - tr_lo
            if tr_len > 0:
                if tr_len <= 480:
                    ht_bytes = join_b(map(pb_get, ids[tr_lo:next_asst_p].tolist()))
                else:
                    ht_bytes = (
                        join_b(map(pb_get, ids[tr_lo : tr_lo + 320].tolist()))
                        + join_b(map(pb_get, ids[next_asst_p - 160 : next_asst_p].tolist()))
                    )
                if _RES0_ERR_RE.search(ht_bytes) is not None:
                    consec_errs += 1
                    if idx > 8 and consec_errs >= 6 and idx < n_asst_orig:
                        cut_tok_pos = next_asst_p
                        break
                else:
                    consec_errs = 0

    if cut_tok_pos is not None and 64 <= cut_tok_pos < L - 1:
        return int(cut_tok_pos + 1)
    return -1


def compute_res0_trunc_offs_strided(
    toks: np.ndarray,
    offs: np.ndarray,
    ctok,
    res_arr: np.ndarray,
    holdout_set: set,
    rank: int,
    world: int,
    mode: int = 1,
) -> list:
    """Vectorized post-retok token-space loop/stagnation/bad-finish truncation strictly on `resolved == 0` train docs."""
    if mode <= 0 or res_arr is None or len(offs) == 0:
        return []
    ctx = _build_res0_trunc_ctx(ctok)
    if ctx is None:
        return []
    updates = []
    n_docs = int(len(offs))
    for s_idx in range(int(rank), n_docs, max(1, int(world))):
        if s_idx in holdout_set or s_idx >= len(res_arr) or int(res_arr[s_idx]) != 0:
            continue
        slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
        if shi - slo < 512:
            continue
        cut_len = _compute_doc_res0_cut_len(toks[slo:shi], ctx, mode=int(mode))
        if cut_len > 0:
            updates.append((s_idx, slo + cut_len))
    return updates


def assemble_and_tag_bin_fast(
    toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int,
    shifted_bos: bool = False, warm_args_from_frac: float = 0.0, warm_args_only: int = 0,
    win_copy_fix: bool = True, canon_lut: np.ndarray = None,
    right_crop_cat8: bool = False, purified_cat8: bool = False,
    trunc_hi_arr: np.ndarray = None,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`nanotb/bpb.py` raw window + causal copy)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        is_cropped = (sf > 0) or (L > 0 and int(ids[pos]) != bos_id)
        if shifted_bos and sf > 0 and L >= 2:
            ids[pos] = bos_id
        if 0.0 < warm_args_from_frac < 1.0 and sf >= 2 and s_idx >= 0:
            wa_lo = max(1, min(sf, int(round(sf * warm_args_from_frac))))
            if wa_lo < sf:
                w_sl = cats_mmap[a_lo + wa_lo : a_lo + sf]
                m_wa = (w_sl == 6) | (w_sl == 7) | (w_sl == 9) | (w_sl == 10)
                if np.any(m_wa):
                    elig_tgt[pos + wa_lo : pos + sf][m_wa] = True
                    cats[pos + wa_lo : pos + sf][m_wa] = w_sl[m_wa]
        if sf < L and s_idx >= 0:
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
            if warm_args_only and sf > 0:
                sf_all = min(L, max(sf, T // 4))
                if sf < sf_all:
                    w_sl2 = cats[pos + sf:pos + sf_all]
                    if int(warm_args_only) == 2:
                        elig_tgt[pos + sf:pos + sf_all] = (
                            (w_sl2 == 5) | (w_sl2 == 6) | (w_sl2 == 7) | (w_sl2 == 8)
                            | (w_sl2 == 9) | (w_sl2 == 10) | (w_sl2 == 13)
                        )
                    else:
                        elig_tgt[pos + sf:pos + sf_all] = (w_sl2 == 6) | (w_sl2 == 7) | (w_sl2 == 9) | (w_sl2 == 10)
                if sf_all < L:
                    elig_tgt[pos + sf_all:pos + L] = True
            else:
                elig_tgt[pos + sf:pos + L] = True
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        if canon_lut is not None and s_idx >= 0 and L >= 1:
            if win_copy_fix and is_cropped:
                _promote_window_false_copies_np(ids[pos:pos + L], cats[pos:pos + L], eos_id, canon_lut)
            if right_crop_cat8 and int(ids[pos + L - 1]) != eos_id:
                _demote_right_crop_cat8_np(
                    ids[pos:pos + L], cats[pos:pos + L], eos_id, canon_lut, purified_cat8=purified_cat8
                )
        if trunc_hi_arr is not None and s_idx >= 0 and L >= 2 and a_hi == int(trunc_hi_arr[s_idx]):
            ids[pos + L - 1] = eos_id
            cats[pos + L - 1] = 0
            elig_tgt[pos + L - 1] = False
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1)


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (`0` per-step `cudaHostAlloc` / regex tagging)."""

    RING_DEPTH = 4

    def __init__(
        self,
        toks: np.ndarray,
        cats_mmap: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        bos_id: int,
        eos_id: int,
        work_match_block: int,
        epoch_cache: dict,
        pack_fn,
        start_ep: int = 0,
        start_frac: float = 0.0,
        autostart: bool = True,
        extra_stream=None,
        shifted_bos: bool = False,
        warm_args_from_frac: float = 0.0,
        warm_args_only: int = 0,
        win_copy_fix: bool = True,
        canon_lut: np.ndarray = None,
        right_crop_cat8: bool = False,
        purified_cat8: bool = False,
        trunc_hi_arr: np.ndarray = None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.T, self.B = int(T), int(B)
        self.world = int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = rank * self.bl
        self.data_seed = int(data_seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.work_match_block = int(work_match_block)
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn
        self.extra_stream = extra_stream
        self.shifted_bos = bool(shifted_bos)
        self.warm_args_from_frac = float(warm_args_from_frac)
        self.warm_args_only = int(warm_args_only)
        self.win_copy_fix = bool(win_copy_fix)
        self.canon_lut = canon_lut
        self.right_crop_cat8 = bool(right_crop_cat8)
        self.purified_cat8 = bool(purified_cat8)
        self.trunc_hi_arr = trunc_hi_arr

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step
        self._prim_bins_done = 0
        self._consumed_prim_bins = 0

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "evt": torch.cuda.Event() if self._pin else None,
            })

        self.free_q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            self.free_q.put(s_i)
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        self._in_flight_slot = None
        self._stop_evt = threading.Event()
        self._started = False
        self._thr = None
        if autostart:
            self.start()

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            if len(self.epoch_cache) >= 8:
                for _old_k in list(self.epoch_cache.keys()):
                    if _old_k[1] != 0 and _old_k[1] < ep - 2:
                        del self.epoch_cache[_old_k]
                        if len(self.epoch_cache) < 8:
                            break
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = (bins, shard_bounds, bin_costs)
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)
        self._rank_perm = (
            self._perm[: self.n_ep_steps * self.B]
            .reshape(self.n_ep_steps, self.B)[:, self.lo : self.lo + self.bl]
            .reshape(-1)
        )

    def cursor_state(self, steps_consumed: int):
        """Computes exact `(cur_ep, ep_frac)` after primary bins ACTUALLY consumed on main thread."""
        ep = self._init_ep
        pos = self._init_ep_step
        prim_done = int(self._consumed_prim_bins)
        rem = (prim_done // max(1, self.bl)) if (prim_done > 0 or steps_consumed == 0) else int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
            n_st = max(1, n_pad // self.B)
            avail = n_st - pos
            if rem < avail:
                pos += rem
                return ep, pos / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_st = max(1, n_pad // self.B)
        return ep, pos / float(n_st)

    def start(self):
        if not self._started:
            self._init_ep = self._cur_ep
            self._init_ep_step = self.ep_step
            self._started = True
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=5.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        rank_bin_pos = self.ep_step * self.bl
        extra_seq_idx = 0
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                self._load_epoch(ep)
                prim_in_slot = 0
                for j in range(self.bl):
                    cur_seq = extra_seq_idx
                    extra_seq_idx += 1
                    w_extra = None
                    if self.extra_stream is not None and self.extra_stream.should_use_extra(cur_seq):
                        w_extra = self.extra_stream.try_pop_window(T)
                    if w_extra is not None:
                        ids_1d, cats_1d, elig_1d = w_extra
                    else:
                        if rank_bin_pos >= len(self._rank_perm):
                            ep += 1
                            rank_bin_pos = 0
                            self._load_epoch(ep)
                        b_idx = int(self._rank_perm[rank_bin_pos])
                        rank_bin_pos += 1
                        self._prim_bins_done += 1
                        prim_in_slot += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            shifted_bos=self.shifted_bos, warm_args_from_frac=self.warm_args_from_frac,
                            warm_args_only=self.warm_args_only,
                            win_copy_fix=self.win_copy_fix, canon_lut=self.canon_lut,
                            right_crop_cat8=self.right_crop_cat8, purified_cat8=self.purified_cat8,
                            trunc_hi_arr=self.trunc_hi_arr,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                # Pure NumPy writes into pre-pinned CPU slot — ZERO CUDA API calls in bg thread!
                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat

                item = (slot_idx, cu_len, mx, prim_in_slot)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
        # Recycle previous step's slot on MAIN THREAD ONLY (H2D DMA finished 1 full step ago -> 0.00ms wait)
        if self._in_flight_slot is not None:
            prev_idx = self._in_flight_slot
            self._in_flight_slot = None
            prev_sl = self._slots[prev_idx]
            if device.type == "cuda" and prev_sl["evt"] is not None:
                prev_sl["evt"].synchronize()
            self.free_q.put(prev_idx)

        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        slot_idx, cu_len, mx, prim_in_slot = item
        self._consumed_prim_bins += int(prim_in_slot)
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["pos"].to(device, non_blocking=True),
                sl["dk"].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return out
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["pos"].clone(),
            sl["dk"].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
        )
        self.free_q.put(slot_idx)
        return out




# --------------------- Clock-Fraction WSD Schedule
class _MTPHorizonHead(torch.nn.Module):
    """Lightweight Teacher-Forced Gated Bilinear Horizon Head (`k=2` or `k=3`, training-only, zero inference cost)."""

    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    """Training-only Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_end: float = 1.0,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
    wsd_shape: str = "linear",
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`) + smooth SDE critical-batch compensation
    (`R_B ** crit_batch_exp` across the `262K -> 524K` Stage-3 batch-token doubling) + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if wsd_shape == "1msqrt":
            decay_u = math.sqrt(cd_prog)
        else:
            decay_u = cd_prog
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * decay_u)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_end = max(anneal_start + 1e-6, float(anneal_end))
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / (a_end - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac


def fball_lr_integral_scale(
    t_frac: float,
    wsd_shape: str,
    wsd_decay: float,
    min_lr_frac: float,
    final_scale: float,
) -> float:
    """Exact closed-form WSD LR-integral Frobenius-ball radius schedule `S(t) = final_scale ** (F(t) / F(1))`.
    Matches integrated decoupled weight decay along the WSD LR curve: contracts smoothly with LR integral,
    reaching `final_scale` with near-zero slope during late cooldown/SWA/Power-EMA.
    """
    fs = float(final_scale)
    if fs >= 1.0 - 1e-9 or fs <= 0.0:
        return 1.0
    t = min(1.0, max(0.0, float(t_frac)))
    d = min(1.0, max(0.0, float(wsd_decay)))
    s = max(0.0, 1.0 - d)
    m = min(1.0, max(0.0, float(min_lr_frac)))

    def _decay_int(u: float) -> float:
        if wsd_shape == "1msqrt":
            return m * u + (1.0 - m) * (u - (2.0 / 3.0) * (u ** 1.5))
        return m * u + (1.0 - m) * (u - 0.5 * u * u)

    f1 = s + d * _decay_int(1.0)
    if f1 <= 1e-12:
        return fs
    if t <= s or d <= 1e-12:
        ft = t
    else:
        u = min(1.0, max(0.0, (t - s) / d))
        ft = s + d * _decay_int(u)
    return float(fs ** (ft / f1))


@torch.no_grad()
def build_head_fisher_precond(row_nu: torch.Tensor, cum_b2_head: float, prior_alpha: float = 4.0) -> torch.Tensor:
    """Computes empirical-Bayes inverse-RMS Fisher prior `rsqrt(1 + alpha * (nu / med))` from gathered `row_nu` (`[V]`)."""
    bc2 = max(1e-6, 1.0 - float(cum_b2_head))
    row_v = row_nu.detach().float() / bc2
    pos = row_v[row_v > 0]
    if pos.numel() >= 16 and prior_alpha > 0.0:
        med_v = max(float(pos.median().item()), 1e-30)
        rel = (row_v / med_v).clamp(min=0.0, max=256.0)
        phi_prior = torch.rsqrt(1.0 + float(prior_alpha) * rel)
    else:
        phi_prior = torch.ones_like(row_v)
    return phi_prior.contiguous()


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


_WS_SUB10_RE = re.compile(
    r"/workspace/([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+?)(?:__[A-Za-z0-9_.-]+)?(?:/|[\s\"'`,:;)\]}\\]|\\n)"
)


def _extract_sub10_fast_parallel(src_toks, src_offs, src_dec, rank: int, world: int, use_ddp: bool):
    """Exact ~2s parallel tokens.bin workspace-slug extractor for canonical [B][15m-sub10] (sha1(repo_key)[-1]=='0')."""
    import hashlib as _hl

    t0 = time.perf_counter()
    n_docs = len(src_offs)
    pb = src_dec.pb
    local_keep = []
    local_matched = 0
    for i in range(rank, n_docs, world):
        a = int(src_offs[i, 0])
        b = int(src_offs[i, 1])
        L = b - a
        rk = ""
        for cap in (2560, 8192, L):
            end = min(b, a + cap)
            txt = b"".join(map(pb.__getitem__, src_toks[a:end].tolist())).decode("utf-8", errors="ignore")
            m = _WS_SUB10_RE.search(txt)
            if m:
                parts = m.group(1).split("__")
                if len(parts) >= 2:
                    rk = f"{parts[0]}_{parts[1]}".lower()
                break
            if end >= b:
                break
        if rk:
            local_matched += 1
            if _hl.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
                local_keep.append((i, rk))

    if use_ddp:
        gathered_keep = [None for _ in range(world)]
        gathered_cnt = [0 for _ in range(world)]
        dist.all_gather_object(gathered_keep, local_keep)
        dist.all_gather_object(gathered_cnt, local_matched)
        all_keep = []
        for lst in gathered_keep:
            all_keep.extend(lst)
        total_matched = sum(int(x) for x in gathered_cnt)
    else:
        all_keep = local_keep
        total_matched = local_matched

    all_keep.sort(key=lambda x: x[0])
    dt = time.perf_counter() - t0
    if len(all_keep) < 32 or total_matched < max(32, n_docs // 4):
        return None, None, total_matched, dt
    idx_k = np.asarray([x[0] for x in all_keep], dtype=np.int64)
    repos_k = [x[1] for x in all_keep]
    return idx_k, repos_k, total_matched, dt


def _prep_eval_window(ids_np: np.ndarray, eval_len: int, bos_id: int, eos_id: int, device: torch.device):
    """Pads `ids_np` (length `L <= eval_len`) to constant `eval_len` with `<eos>`-isolated 64-tok tile segments.
    Because `cu_orig` ends at `L`, `build_doc_meta(cu_np, eval_len)` is 100% bit-identical on `[:L]` to unpadded `L`
    while keeping a constant `N == eval_len` tensor shape (`0` Inductor dynamic-shape recompilations!).
    """
    L = int(len(ids_np))
    cu_orig, mx_orig, _, _ = M.doc_boundaries_and_pos_np(ids_np[None, :], eos_id=eos_id)
    if L < eval_len:
        ids_buf = np.full(eval_len, bos_id, dtype=np.int64)
        ids_buf[:L] = ids_np
        first_gt = ((L // _PAD_STRIDE) + 1) * _PAD_STRIDE
        pad_ends = list(range(first_gt, eval_len, _PAD_STRIDE)) if first_gt < eval_len else []
        pad_ends.append(eval_len)
        cu_np = np.concatenate([cu_orig, np.asarray(pad_ends, dtype=np.int32)])
        mx = int((cu_np[1:] - cu_np[:-1]).max()) if len(cu_np) > 1 else int(mx_orig)
    else:
        ids_buf = ids_np
        cu_np = cu_orig
        mx = int(mx_orig)
    ids_t = torch.from_numpy(ids_buf).to(device=device, dtype=torch.long)
    cu_t = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
    return ids_t, cu_t, mx


def _run_early_gpu_preflight(args, N_pf: int, T_pf: int, rank: int, world: int, device: torch.device, use_ddp: bool):
    """Peak-HBM forward+backward+step preflight & Inductor warmup BEFORE CPU BPE/retokenization (KNOWN_FAILURES #6)."""
    t0 = time.perf_counter()
    V_pf = int(args.target_vocab)
    if not args.smem_ce and device.type == "cuda":
        CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), V_pf)] = None
    CK.verify_dense_bf16_ce(V_pf, int(args.hidden), device)
    mcfg_pf = dict(
        M.CONFIG,
        vocab=V_pf,
        layers=int(args.layers),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        seq_len=T_pf,
        sliding_window_size=int(args.sliding_window),
        d_rel=int(args.d_rel),
        rel_extent=int(args.rel_extent),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_start=max(0, min(int(args.layers), int(args.loop_start))),
        loop_end=max(0, min(int(args.layers), int(args.loop_end))),
        loop_num_passes=int(args.loop_passes),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        full_attn_every=int(args.full_attn_every),
        full_attn_offset=int(args.full_attn_offset),
        use_split_band=bool(args.use_split_band),
        use_smear=bool(args.use_smear),
        indep_head=bool(args.indep_head),
        sublayer_scale=bool(args.sublayer_scale),
        attn_out_scale_init=float(args.attn_out_scale_init),
        mlp_out_scale_init=float(args.mlp_out_scale_init),
        emb_drop=float(args.emb_drop),
    )
    mdl_pf = M.Inkling2Mini(mcfg_pf).to(device)
    mdl_pf.init_weights(int(args.seed))
    if int(args.use_in_surface) or int(args.use_surf_head):
        surf_pf = torch.arange(V_pf, device=device, dtype=torch.long).unsqueeze(1).repeat(1, 4)
        if int(args.use_in_surface):
            mdl_pf.surface_rows = surf_pf
        if int(args.use_surf_head):
            mdl_pf.head_surface_rows = surf_pf
    opt_pf = OZ.ShardedInklingMuonH(
        mdl_pf, rank=rank, world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        emb_wd=float(args.emb_wd),
        muon_wd=float(args.muon_wd),
        head_wd=float(args.head_wd),
        head_row_eq=float(args.head_row_eq),
    )
    if args.compile and device.type == "cuda":
        opt_pf.warmup_compiled_helpers()
    ce_chunk_pf = min(int(args.ce_chunk), N_pf)
    ce_ws_pf = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_pf, vocab=V_pf, hidden=int(args.hidden), device=device, world=world,
        surf_rows=mdl_pf.head_surface_rows,
    )
    ids_pf = torch.randint(4, min(V_pf, 4096), (N_pf,), device=device, dtype=torch.long)
    cu_list = list(range(0, N_pf, min(T_pf, N_pf))) + ([N_pf] if (N_pf % min(T_pf, N_pf) != 0 or N_pf == 0) else [N_pf])
    cu_pf = torch.tensor(sorted(set(cu_list)), device=device, dtype=torch.int32)
    mx_pf = int((cu_pf[1:] - cu_pf[:-1]).max().item())
    tgt_pf = torch.roll(ids_pf, -1)
    wt_pf = torch.ones(N_pf, device=device, dtype=torch.float32)
    am_pf = torch.zeros(N_pf, device=device, dtype=torch.float32)
    ws_pf = wt_pf.sum()
    hw_pf = []
    as_pf = [torch.zeros((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.float32, device=device)]
    torch.cuda.reset_peak_memory_stats(device)
    opt_pf.zero_grads()
    h_pf = mdl_pf.hidden(ids_pf, cu_pf, mx_pf)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, opt_pf.head_act, tgt_pf, wt_pf, am_pf,
        ws_pf, None, 1.0, ce_ws_pf, opt_pf.g_head_sh, hw_pf, as_pf,
        None, 0.0, True, float(args.z_loss),
    )
    loss_pf.backward()
    opt_pf.step(0.0, 0.0, ce_ws_pf.gW_fp32_pad, hw_pf)
    torch.cuda.synchronize(device)
    peak_gib = torch.cuda.max_memory_allocated(device) / float(1024 ** 3)
    dt = time.perf_counter() - t0
    del loss_pf, h_pf, ids_pf, cu_pf, tgt_pf, wt_pf, am_pf, ws_pf, hw_pf, as_pf, ce_ws_pf, opt_pf, mdl_pf
    gc.collect()
    torch.cuda.empty_cache()
    if use_ddp:
        dist.barrier()
    return peak_gib, dt


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    loader = None
    tok_fitter = None
    async_prep_proc = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if inkling_sconv is not None:
            inkling_sconv.patch(M)
        if inkling_static_sconv is not None:
            inkling_static_sconv.patch(M)
        _orig_grad_ckpt = M.grad_ckpt
        if bool(args.split_checkpoint_loop) and inkling_ckpt is not None:
            inkling_ckpt.patch(M)
        if bool(args.compile) and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        if str(args.paired_suite).strip() == "b1_8arm_15m":
            import screen_b1 as SB1
            SB1.run_b1_8arm_screen(
                sys.modules[__name__], args, clock, args.out, rank, world, device, use_ddp, t_wall0
            )
            _run_ok = True
            return

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(
            os.path.join(args.data, "tokenizer", "tokenizer.json"),
            os.path.join(args.data, "tokenizer.json"),
        )
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)
        meta_scanner = (
            AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
            if (rank == 0 and not int(args.sub10_proxy))
            else None
        )
        smoke_early = 0 < int(args.max_steps) <= 16
        use_async_prep = (
            bool(int(args.async_cpu_prep))
            and not int(args.sub10_proxy)
            and not int(args.pre_filter_res1)
            and not int(args.trunc_res0_lastpass)
            and (
                bool(int(args.force_async_prep))
                or (device.type == "cuda" and int(args.preflight) and not smoke_early)
            )
        )
        async_prep_dir = None
        async_prep_t0 = 0.0
        _extra_disc_box = [None]
        _extra_disc_thr = None
        if use_async_prep:
            async_prep_proc, async_prep_dir, async_prep_t0 = _spawn_async_cpu_prep(
                src_offs, train_dir, tok_src_path, args, rank, world, use_ddp
            )
            retok_tmp_dir = async_prep_dir
        elif (
            rank == 0
            and device.type == "cuda"
            and int(args.preflight)
            and not smoke_early
            and not int(args.sub10_proxy)
        ):
            os.makedirs(args.out, exist_ok=True)
            tok_fitter = AsyncTokenizerFitter({
                "train_dir": train_dir,
                "tok_src_path": tok_src_path,
                "tok_out_path": os.path.join(args.out, "custom_tok.json"),
                "disc_out_path": os.path.join(args.out, "_extra_disc_cache.pkl"),
                "extra_enable": bool(int(args.extra_enable) and float(args.extra_p_max) > 0.0),
                "target_vocab": int(args.target_vocab),
                "fit_docs": int(args.tok_fit_docs),
                "seed": int(args.seed),
                "slice_toks": int(args.tok_fit_slice_toks),
                "max_mb": float(args.tok_fit_max_mb),
                "tc_frac": float(args.tok_fit_tc_frac),
                "tok_pat": str(args.tok_pat),
            })
        elif rank == 0 and int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None:
            def _bg_extra_disc():
                try:
                    _extra_disc_box[0] = ES.auto_discover_subsets(train_dir)
                except Exception:
                    traceback.print_exc()

            _extra_disc_thr = threading.Thread(target=_bg_extra_disc, daemon=True)
            _extra_disc_thr.start()

        if device.type == "cuda" and int(args.preflight) and not smoke_early:
            T_pf = int(args.seq_len)
            B_pf = max(world, (int(args.batch) // world) * world)
            mult_pf = 2 if int(args.stage3_double_batch) > 0 else 1
            N_pf = max(1, (B_pf * mult_pf // world) * T_pf)

            def _try_pf():
                oom_i = 0
                pk_i = 0.0
                dt_i = 0.0
                try:
                    pk_i, dt_i = _run_early_gpu_preflight(args, N_pf, T_pf, rank, world, device, use_ddp)
                except torch.cuda.OutOfMemoryError:
                    oom_i = 1
                    gc.collect()
                    torch.cuda.empty_cache()
                if use_ddp:
                    pf_t = torch.tensor([float(oom_i), float(pk_i)], device=device, dtype=torch.float32)
                    dist.all_reduce(pf_t, op=dist.ReduceOp.MAX)
                    oom_i = int(pf_t[0].item() > 0.5)
                    pk_i = float(pf_t[1].item())
                return oom_i, pk_i, dt_i

            pf_oom, pf_peak, pf_dt = _try_pf()
            if (pf_oom or pf_peak > 66.0) and not bool(args.checkpoint_loop):
                args.checkpoint_loop = 1
                if rank == 0:
                    print(f"[preflight] no_ckpt high HBM (oom={pf_oom}, peak={pf_peak:.2f}GiB) -> split_ckpt", flush=True)
                pf_oom, pf_peak, pf_dt = _try_pf()
            if (pf_oom or pf_peak > 68.0) and bool(args.split_checkpoint_loop):
                M.grad_ckpt = _orig_grad_ckpt
                args.split_checkpoint_loop = 0
                if rank == 0:
                    print(f"[preflight] split_ckpt high HBM (oom={pf_oom}, peak={pf_peak:.2f}GiB) -> std_ckpt", flush=True)
                pf_oom, pf_peak, pf_dt = _try_pf()
            if rank == 0:
                print(
                    f"[preflight] Inkling2Mini D={args.hidden} L={args.layers}(x{args.loop_passes}) "
                    f"N_loc={N_pf} peak_hbm={pf_peak:.2f}GiB ckpt={args.checkpoint_loop} split_ckpt={args.split_checkpoint_loop} dt={pf_dt:.2f}s",
                    flush=True,
                )
            torch.manual_seed(args.seed)

        # 1. Canonical [B][15m-sub10] fast ~2s tokens.bin filter OR async streaming metadata scan on rank 0
        raw_meta_pre = None
        meta_s_pre = 0.0
        meta_err_pre = None
        if int(args.sub10_proxy):
            idx_k, repos_k, total_matched, dt_sub10 = _extract_sub10_fast_parallel(
                src_toks, src_offs, src_dec, rank, world, use_ddp
            )
            if idx_k is not None:
                src_offs = src_offs[idx_k]
                if rank == 0:
                    n_k = len(idx_k)
                    raw_meta_pre = (
                        np.full(n_k, -1, dtype=np.int8),
                        repos_k,
                        [""] * n_k,
                        [""] * n_k,
                        [""] * n_k,
                    )
                    meta_s_pre = dt_sub10
                    n_uniq = len(set(repos_k))
                    print(
                        f"[sub10_proxy] fast tokens.bin filter selected {n_k} sessions across {n_uniq} repos "
                        f"(matched={total_matched}, sha1(repo_key)[-1]=='0') in {dt_sub10:.2f}s",
                        flush=True,
                    )
            else:
                # Fallback for synthetic/non-workspace splits (e.g. unit smoke tests)
                import hashlib as _hl
                meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None
                sub_idx_bcast = [None]
                if rank == 0:
                    try:
                        raw_meta_pre, meta_s_pre, meta_err_pre = meta_scanner.join()
                        meta_scanner = None
                        if raw_meta_pre is not None:
                            res_f, repos_f, insts_f, langs_f, srcs_f = raw_meta_pre
                            keep = [
                                i for i, rk in enumerate(repos_f)
                                if rk and _hl.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                            ]
                            if len(keep) >= 32:
                                idx_fb = np.asarray(keep, dtype=np.int64)
                                raw_meta_pre = (
                                    res_f[idx_fb],
                                    [repos_f[int(i)] for i in idx_fb],
                                    [insts_f[int(i)] for i in idx_fb],
                                    [langs_f[int(i)] for i in idx_fb],
                                    [srcs_f[int(i)] for i in idx_fb],
                                )
                                sub_idx_bcast = [idx_fb]
                                print(
                                    f"[sub10_proxy] gzip fallback selected {len(keep)}/{len(src_offs)} sessions "
                                    f"(sha1(repo_key)[-1]=='0') in {meta_s_pre:.1f}s",
                                    flush=True,
                                )
                            else:
                                print(f"[sub10_proxy] WARNING: only {len(keep)} matching sessions; keeping full corpus", flush=True)
                        else:
                            print(f"[sub10_proxy] WARNING: metadata unavailable ({meta_err_pre}); keeping full corpus", flush=True)
                    except Exception:
                        traceback.print_exc()
                        sub_idx_bcast = [None]
                if use_ddp:
                    dist.broadcast_object_list(sub_idx_bcast, src=0)
                if sub_idx_bcast[0] is not None:
                    src_offs = src_offs[sub_idx_bcast[0]]

        pre_hold_src = set()
        use_rec_split = (abs(float(args.rec_args_mult) - 1.0) > 1e-6) or (float(args.rec_sess_boost) > 0.0)
        use_rec_think = abs(float(args.rec_think_mult) - 1.0) > 1e-6
        use_rec_fail_tool = abs(float(args.rec_fail_tool_mult) - 1.0) > 1e-6

        if use_async_prep:
            (
                ctok,
                toks,
                offs,
                doc_indices,
                cats_mmap,
                extra_disc_pre,
                t_tok_fit,
                pretag_s,
                retok_stats,
            ) = _join_async_cpu_prep(
                async_prep_proc, async_prep_dir, async_prep_t0, src_offs, args, rank, world, use_ddp
            )
            async_prep_proc = None
            tagger = ToolArgsTokenTagger(
                ctok,
                rec_tail8=int(args.rec_tail8),
                split_rec_args=use_rec_split,
                purified_cat8=bool(args.purified_cat8),
                rec_think=use_rec_think,
                rec_fail_tool=use_rec_fail_tool,
            )
            if rank == 0:
                print(
                    f"[async_cpu_prep] tok_fit={t_tok_fit:.2f}s retok_pretag={retok_stats['retok_s']:.2f}s "
                    f"post_pf_wait={retok_stats['post_pf_wait_s']:.2f}s merge={pretag_s:.2f}s "
                    f"docs={retok_stats['n_docs']}/{retok_stats['n_total_docs']} toks={retok_stats['total_toks']}",
                    flush=True,
                )
        else:
            # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `2800 x 4K` + `10% <tool_call>`) strictly on `--data/train`
            t_tok0 = time.perf_counter()
            extra_disc_pre = None
            tok_err_bcast = [None]
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    tok_out_tmp = os.path.join(args.out, "custom_tok.json")
                    disc_out_tmp = os.path.join(args.out, "_extra_disc_cache.pkl")
                    async_ok = False
                    if tok_fitter is not None:
                        ok_tf, err_tf, dt_tf_tot = tok_fitter.join(timeout_s=180.0)
                        tok_fitter = None
                        if ok_tf:
                            ctok = M.CopyTikTok.load(tok_out_tmp)
                            if os.path.isfile(disc_out_tmp):
                                try:
                                    with open(disc_out_tmp, "rb") as fd_d:
                                        extra_disc_pre = pickle.load(fd_d)
                                except Exception:
                                    extra_disc_pre = None
                                try:
                                    os.unlink(disc_out_tmp)
                                except OSError:
                                    pass
                            async_ok = True
                            print(
                                f"[tok_fit_async] overlapped BPE fit ready in {time.perf_counter() - t_tok0:.2f}s wait "
                                f"(worker_wall={dt_tf_tot:.2f}s)",
                                flush=True,
                            )
                        else:
                            print(f"[tok_fit_async] WARNING: worker failed ({err_tf}); falling back to sync", flush=True)
                    if not async_ok:
                        if int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None:
                            if _extra_disc_thr is not None:
                                _extra_disc_thr.join(timeout=30.0)
                                extra_disc_pre = _extra_disc_box[0]
                            if extra_disc_pre is None:
                                try:
                                    extra_disc_pre = ES.auto_discover_subsets(train_dir)
                                except Exception:
                                    traceback.print_exc()
                                    extra_disc_pre = None
                        extra_gz_p = list((extra_disc_pre or {}).get("paths", {}).values())
                        ctok = fit_copy_tokenizer(
                            src_toks, src_offs, src_dec,
                            target_vocab=args.target_vocab,
                            fit_docs=args.tok_fit_docs,
                            seed=args.seed,
                            pat_str=_resolve_tok_pat(args.tok_pat),
                            exclude_src_set=pre_hold_src,
                            slice_toks=args.tok_fit_slice_toks,
                            max_mb=args.tok_fit_max_mb,
                            tc_frac=args.tok_fit_tc_frac,
                            extra_gz_paths=extra_gz_p,
                        )
                        ctok.save(tok_out_tmp)
                except BaseException as exc:
                    traceback.print_exc()
                    tok_err_bcast = [repr(exc)]
            if use_ddp:
                dist.broadcast_object_list(tok_err_bcast, src=0)
            if tok_err_bcast[0] is not None:
                raise RuntimeError(f"Rank-0 fit_copy_tokenizer failed: {tok_err_bcast[0]}")
            if rank != 0:
                ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0

            # 3. Multi-rank parallel corpus re-tokenization + 9/11-category transducer-canonicalized pre-tagging
            raw_meta_res = None
            if int(args.pre_filter_res1) or int(args.trunc_res0_lastpass):
                if rank == 0:
                    if meta_scanner is not None:
                        raw_meta_pre, meta_s_pre, meta_err_pre = meta_scanner.join()
                        meta_scanner = None
                    if raw_meta_pre is not None:
                        raw_meta_res = np.asarray(raw_meta_pre[0], dtype=np.int8)
                if use_ddp:
                    b_res = [raw_meta_res]
                    dist.broadcast_object_list(b_res, src=0)
                    raw_meta_res = b_res[0]
            toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
                src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp, raw_meta_res=raw_meta_res
            )
            tagger = ToolArgsTokenTagger(
                ctok,
                rec_tail8=int(args.rec_tail8),
                split_rec_args=use_rec_split,
                purified_cat8=bool(args.purified_cat8),
                rec_think=use_rec_think,
                rec_fail_tool=use_rec_fail_tool,
            )
            cats_mmap, pretag_s = pretag_corpus_parallel(
                toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
            )
        args_span_idx = _ArgsSpanIndex(cats_mmap)
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + optional 8-rank post-retok res0 loop truncation + Within-Repo PPS + Unseen Holdout Split
        offs_train = offs
        trunc_hi_arr = None
        meta = None
        meta_s = 0.0
        meta_err = None
        prompt_hashes = sess_hashes = shard_of = None
        n_prompts = eff_shards = 0
        holdout_docs = []
        holdout_set = set()
        if int(args.res0_loop_trunc) > 0:
            pre_bcast = [None, None, None]
            if rank == 0:
                try:
                    if meta_scanner is not None:
                        raw_meta, meta_s, meta_err = meta_scanner.join()
                        meta_scanner = None
                    else:
                        raw_meta, meta_s, meta_err = raw_meta_pre, meta_s_pre, meta_err_pre
                    if raw_meta is not None and (len(doc_indices) != len(src_offs) or int(args.pre_filter_res1)):
                        res_full, repos_full, insts_full, langs_full, srcs_full = raw_meta
                        idx_np = np.asarray(doc_indices, dtype=np.int64)
                        meta = (
                            res_full[idx_np],
                            [repos_full[int(i)] for i in idx_np],
                            [insts_full[int(i)] for i in idx_np],
                            [langs_full[int(i)] for i in idx_np],
                            [srcs_full[int(i)] for i in idx_np],
                        )
                    else:
                        meta = raw_meta
                    prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                        toks, offs, tagger, args.stratify_shards, args.seed + 1000
                    )
                    smoke_mode = 0 < args.max_steps <= 16
                    need_holdout = bool(
                        args.swa_k > 0
                        or args.swa_every > 0
                        or args.ema_every > 0
                        or args.gap_probe_docs > 0
                        or args.ensemble > 1
                    )
                    if need_holdout:
                        k_hold = int(args.holdout_docs)
                        if int(args.sub10_proxy):
                            k_hold = min(k_hold, max(16, len(offs) // 150))
                        if smoke_mode:
                            k_hold = min(10, max(4, len(offs) // 12))
                    else:
                        k_hold = 0
                    holdout_docs = pick_unseen_holdout_docs(
                        offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len,
                        prefer_res1=bool(args.val_res1_only),
                    )
                    holdout_set = set(holdout_docs)
                    res_pre_np = np.asarray(meta[0], dtype=np.int8) if (meta is not None and len(meta) >= 1) else None
                    pre_bcast = [res_pre_np, holdout_docs, None]
                except BaseException as exc:
                    traceback.print_exc()
                    pre_bcast = [None, None, repr(exc)]
            if use_ddp:
                dist.broadcast_object_list(pre_bcast, src=0)
            if pre_bcast[2] is not None:
                raise RuntimeError(f"Rank-0 pre-truncation metadata failed: {pre_bcast[2]}")
            res_pre_np, holdout_docs_pre = pre_bcast[0], pre_bcast[1]
            t_tr0 = time.perf_counter()
            pre_doc_cuts = retok_stats.get("pre_doc_cuts") if isinstance(retok_stats, dict) else None
            if pre_doc_cuts is not None and res_pre_np is not None and len(pre_doc_cuts) == len(offs):
                h_set_pre = set(holdout_docs_pre or ())
                cand_idx = np.flatnonzero((pre_doc_cuts > 0) & (res_pre_np[:len(offs)] == 0))
                all_upd = [
                    (int(s_i), int(offs[int(s_i), 0]) + int(pre_doc_cuts[int(s_i)]))
                    for s_i in cand_idx
                    if int(s_i) not in h_set_pre
                ]
            else:
                my_upd = compute_res0_trunc_offs_strided(
                    toks, offs, ctok, res_pre_np, set(holdout_docs_pre or ()), rank, world, mode=int(args.res0_loop_trunc)
                )
                if use_ddp:
                    all_upd_lists = [[] for _ in range(world)]
                    dist.all_gather_object(all_upd_lists, my_upd)
                    all_upd = [u for sub_u in all_upd_lists for u in sub_u]
                else:
                    all_upd = my_upd
            if all_upd:
                offs_train = offs.copy()
                trunc_hi_arr = np.full(len(offs), -1, dtype=np.int64)
                saved_res0_toks = 0
                for s_i, new_hi in all_upd:
                    saved_res0_toks += max(0, int(offs_train[s_i, 1]) - int(new_hi))
                    offs_train[s_i, 1] = int(new_hi)
                    trunc_hi_arr[s_i] = int(new_hi)
                if rank == 0:
                    n_r0 = int(np.sum(res_pre_np == 0)) if res_pre_np is not None else 0
                    print(
                        f"[res0_loop_trunc] mode={args.res0_loop_trunc} cut_docs={len(all_upd)}/{n_r0} "
                        f"saved_toks={saved_res0_toks:,} dt={time.perf_counter()-t_tr0:.2f}s",
                        flush=True,
                    )

        plan_pkg = None
        plan_err = None
        if rank == 0:
            try:
                if int(args.res0_loop_trunc) <= 0:
                    if meta_scanner is not None:
                        raw_meta, meta_s, meta_err = meta_scanner.join()
                    else:
                        raw_meta, meta_s, meta_err = raw_meta_pre, meta_s_pre, meta_err_pre
                    if raw_meta is not None and (len(doc_indices) != len(src_offs) or int(args.pre_filter_res1)):
                        res_full, repos_full, insts_full, langs_full, srcs_full = raw_meta
                        idx_np = np.asarray(doc_indices, dtype=np.int64)
                        meta = (
                            res_full[idx_np],
                            [repos_full[int(i)] for i in idx_np],
                            [insts_full[int(i)] for i in idx_np],
                            [langs_full[int(i)] for i in idx_np],
                            [srcs_full[int(i)] for i in idx_np],
                        )
                    else:
                        meta = raw_meta
                    prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                        toks, offs, tagger, args.stratify_shards, args.seed + 1000
                    )
                    smoke_mode = 0 < args.max_steps <= 16
                    need_holdout = bool(
                        args.swa_k > 0
                        or args.swa_every > 0
                        or args.ema_every > 0
                        or args.gap_probe_docs > 0
                        or args.ensemble > 1
                    )
                    if need_holdout:
                        k_hold = int(args.holdout_docs)
                        if int(args.sub10_proxy):
                            # sub10 has 33 rc==1 (27 length-eligible) & 30 rc==2 repos; cap at <=24 to prevent seen-repo leakage
                            k_hold = min(k_hold, max(16, len(offs) // 150))
                        if smoke_mode:
                            k_hold = min(10, max(4, len(offs) // 12))
                    else:
                        k_hold = 0
                    holdout_docs = pick_unseen_holdout_docs(
                        offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len,
                        prefer_res1=bool(args.val_res1_only),
                    )
                    holdout_set = set(holdout_docs)
                est_wide64_prim = 0.0
                if bool(args.horizon_wide64):
                    prim_sh = (
                        max(0.50, 1.0 - 0.39 * float(args.extra_p_max))
                        if (int(args.extra_enable) and float(args.extra_p_max) > 0.0)
                        else 1.0
                    )
                    if int(args.max_steps) > 0:
                        b_eff_h = max(world, (int(args.batch) // max(1, world)) * max(1, world))
                        est_wide64_prim = float(args.max_steps) * float(b_eff_h) * float(args.seq_len) * prim_sh
                    else:
                        raw_b_env = float(clock.budget_seconds())
                        sr_est = 180.0 if raw_b_env >= 7200.0 else (72.0 if raw_b_env >= 3000.0 else 55.0)
                        hw_cap = max(60.0, raw_b_env - sr_est) if raw_b_env > 0.0 else 0.0
                        tw_est = float(args.target_train_wall) if float(args.target_train_wall) > 0.0 else hw_cap
                        if hw_cap > 0.0 and tw_est > 0.0:
                            tw_est = min(tw_est, hw_cap)
                        train_s_est = max(60.0, tw_est - 68.0 - float(args.post_reserve_s))
                        est_wide64_prim = train_s_est * 580000.0 * prim_sh
                rec_arg_by_doc = None
                if float(args.rec_sess_boost) > 0.0:
                    rec_arg_by_doc = np.zeros(len(offs_train), dtype=np.float64)
                    for _di in range(len(offs_train)):
                        _sl_c = cats_mmap[int(offs_train[_di, 0]) : int(offs_train[_di, 1])]
                        if len(_sl_c) > 0:
                            rec_arg_by_doc[_di] = float(np.count_nonzero((_sl_c == 9) | (_sl_c == 10)))
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs_train, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    sampler_mode=args.sampler_mode,
                    tmsars_res0_rel=args.tmsars_res0_rel,
                    tmsars_res1_dup_rel=args.tmsars_res1_dup_rel,
                    tmsars_dup_rel=args.tmsars_dup_rel,
                    tmsars_repo_alpha=args.tmsars_repo_alpha,
                    adaptive_multi_win=bool(args.adaptive_multi_win),
                    max_wins_per_sess=int(args.max_wins_per_sess),
                    res1_mw_only=bool(args.res1_mw_only),
                    ctx_warmup=int(args.ctx_warmup),
                    uninvert_sampler=bool(args.uninvert_sampler),
                    wide64_prim_toks=est_wide64_prim,
                    rec_arg_by_doc=rec_arg_by_doc,
                    rec_sess_boost=float(args.rec_sess_boost),
                )
                if args.phase2_frac > 0.0:
                    p_inc_p1, _, sel_stats_p1 = compute_selection_plan(
                        offs_train, meta, prompt_hashes, holdout_set,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.p1_one_win),
                        tier_a_frac=args.p1_tier_a_frac,
                        repo_alpha=args.p1_repo_alpha,
                        res0_rel=args.p1_res0_rel,
                        dup_rel=args.p1_dup_rel,
                        sampler_mode=args.sampler_mode,
                        tmsars_res0_rel=args.tmsars_res0_rel,
                        tmsars_res1_dup_rel=args.tmsars_res1_dup_rel,
                        tmsars_dup_rel=args.tmsars_dup_rel,
                        tmsars_repo_alpha=args.tmsars_repo_alpha,
                        adaptive_multi_win=bool(args.adaptive_multi_win),
                        max_wins_per_sess=int(args.max_wins_per_sess),
                        res1_mw_only=bool(args.res1_mw_only),
                        ctx_warmup=int(args.ctx_warmup),
                        uninvert_sampler=bool(args.uninvert_sampler),
                        rec_arg_by_doc=rec_arg_by_doc,
                        rec_sess_boost=float(args.rec_sess_boost),
                    )
                else:
                    p_inc_p1, sel_stats_p1 = None, None
                # Split holdout_docs into disjoint fit_doc_ids and val_doc_ids (preferring resolved=1 in val_doc_ids!)
                if len(holdout_docs) >= 2:
                    rng_h = np.random.default_rng((args.seed, 99123))
                    h_shuf = list(holdout_docs)
                    rng_h.shuffle(h_shuf)
                    if meta is not None and bool(args.val_res1_only) and np.any(meta[0] == 1):
                        res_arr_h = meta[0]
                        h_shuf = [x for x in h_shuf if res_arr_h[x] == 1] + [x for x in h_shuf if res_arr_h[x] != 1]
                    val_doc_ids = [int(x) for x in h_shuf] if bool(args.fix_val_order) else sorted(int(x) for x in h_shuf)
                    fit_doc_ids = list(val_doc_ids)
                    if not fit_doc_ids:
                        fit_doc_ids = list(val_doc_ids)
                else:
                    fit_doc_ids = list(holdout_docs)
                    val_doc_ids = list(holdout_docs)
                train_doc_ids = [i for i in range(len(offs)) if i not in holdout_set]

                # Matched in-train `resolved=1` probe docs for exact memorization-gap measurement (`val_res1 - train_res1`)
                lens_all = offs[:, 1] - offs[:, 0]
                min_lp = int(max(64 if len(offs) < 96 else 512, min(args.seq_len // 2, float(np.quantile(lens_all, 0.15)))))
                max_lp = int(max(args.seq_len, float(np.quantile(lens_all, 0.90))))
                if meta is not None and np.any(meta[0] == 1):
                    res_arr_p = meta[0]
                    t_cands = [i for i in train_doc_ids if res_arr_p[i] == 1 and min_lp <= lens_all[i] <= max_lp]
                    if not t_cands:
                        t_cands = [i for i in train_doc_ids if min_lp <= lens_all[i] <= max_lp]
                else:
                    t_cands = [i for i in train_doc_ids if min_lp <= lens_all[i] <= max_lp]
                rng_tp = np.random.default_rng((args.seed, 555123))
                rng_tp.shuffle(t_cands)
                n_tprobe = max(8, int(args.gap_probe_docs) * 2)
                if int(args.sub10_proxy) and len(val_doc_ids) > 0:
                    n_tprobe = min(n_tprobe, max(16, len(val_doc_ids) * 2))
                train_probe_ids = sorted(int(x) for x in t_cands[:n_tprobe])

                exclude_repos_canon = []
                if meta is not None and holdout_docs:
                    _canon_fn = ES.canon_repo_key if ES is not None else (lambda s: re.sub(r"[/]+|__", "_", str(s).strip().lower()).strip("_"))
                    _ex_set = set()
                    for _hd in holdout_docs:
                        if 0 <= int(_hd) < len(meta[1]):
                            _ck = _canon_fn(meta[1][int(_hd)])
                            if _ck:
                                _ex_set.add(_ck)
                    exclude_repos_canon = sorted(_ex_set)

                extra_disc_info = (
                    extra_disc_pre
                    if extra_disc_pre is not None
                    else (
                        ES.auto_discover_subsets(train_dir)
                        if (int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None)
                        else None
                    )
                )

                res_arr_bcast = np.asarray(meta[0], dtype=np.int8) if (meta is not None and len(meta) >= 1) else None
                plan_pkg = (
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_ids,
                    p_inc, p_inc_p1, repo_ids, sel_stats, sel_stats_p1, meta_s, meta_err,
                    exclude_repos_canon, extra_disc_info, res_arr_bcast,
                )
            except BaseException as exc:
                traceback.print_exc()
                plan_err = repr(exc)

        if use_ddp:
            obj_list = [plan_pkg, plan_err]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg, plan_err = obj_list[0], obj_list[1]
        if plan_err is not None or plan_pkg is None:
            raise RuntimeError(f"Rank-0 selection/metadata plan failed: {plan_err}")
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_ids,
            p_inc, p_inc_p1, repo_ids, sel_stats, sel_stats_p1, meta_s, meta_err,
            exclude_repos_canon, extra_disc_info, res_arr_bcast,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        smoke_mode = 0 < args.max_steps <= 16

        force_one_repo = (str(args.sampler_mode).strip().lower() != "tmsars")
        resampler = GoldenEpochResampler(
            p_inc, repo_ids, holdout_set, seed=args.seed + 777, force_one_per_repo=force_one_repo
        )

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x {16 or 8} (HBM-safe for L>=16!)
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                max_L_ens = max(int(args.layers), int(args.m1_layers) if int(args.ensemble) > 1 else 0)
                max_mlp_ens = max(int(args.mlp_dim), int(args.m1_mlp_dim) if int(args.ensemble) > 1 else 0)
                if int(args.stage3_double_batch) > 0:
                    B3 = B_final * 2
                elif int(args.stage3_double_batch) == 0:
                    B3 = B_final
                else:
                    B3 = (B_final * 2) if (max_L_ens <= 12 and int(args.hidden) <= 1024 and max_mlp_ens <= 2048) else B_final
            else:
                T1 = max(128, T_final // 4)
                B1 = B_final * 2
                T2 = max(256, T_final // 2)
                B2 = B_final
                T3 = T_final
                B3 = B_final
            if (T2, B2) == (T3, B3):
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T3, B3, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None

        # Shared 14-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src_tool, 9:args_synth_rec, 10:args_copy_rec, 11:rec_think, 12:fail_tool, 13:copy_src_think`)
        w_rec_think = float(args.w_think) * float(args.rec_think_mult)
        w_fail_tool = float(args.w_tool) * float(args.rec_fail_tool_mult)
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, w_rec_think, w_fail_tool, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0, 0.0, 0.0, args.w_copy_src],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_rec_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_rec_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 1.00, 1.00, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        # Context-only HomoConj (cat 6/7/9/10 <tool_args> stay 100% Bayes-calibrated; credits sr-26 #ec98d22)
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True, False, False, True, True, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = (
            float(args.anneal_min_dead)
            if float(args.anneal_min_dead) >= 0.0
            else (1.0 if anneal_min >= 0.999 else 0.25)
        )
        anneal_min_src = 1.0 if anneal_min >= 0.999 else max(0.50, float(anneal_min))

        ctok_save_err = [None]
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
            except BaseException as exc:
                traceback.print_exc()
                ctok_save_err = [repr(exc)]
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.broadcast_object_list(ctok_save_err, src=0)
        if ctok_save_err[0] is not None:
            raise RuntimeError(f"Rank-0 custom_tok save failed: {ctok_save_err[0]}")
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        reserve_s = 0.0 if smoke_mode else float(args.post_reserve_s)
        _n_ens_sr = 1 if bool(str(args.paired_suite).strip()) else max(1, min(2, int(args.ensemble)))
        score_reserve_s = 0.0 if smoke_mode else (
            float(args.score_reserve_s) if float(args.score_reserve_s) > 0.0
            else ((180.0 if _n_ens_sr >= 2 else 72.0) if raw_budget_s >= 7200.0 else (58.0 if raw_budget_s >= 3000.0 else 52.0))
        )
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())
        hard_wall_cap = max(60.0, raw_budget_s - score_reserve_s)
        eff_target_wall = (
            min(float(args.target_train_wall), hard_wall_cap)
            if float(args.target_train_wall) > 0.0
            else hard_wall_cap
        )
        total_train_budget_s = max(30.0, eff_target_wall - wall_so_far - reserve_s)
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s eff_target_wall={eff_target_wall:.1f}s "
                f"wall_so_far={wall_so_far:.1f}s reserve={reserve_s:.1f}s train_budget={total_train_budget_s:.1f}s "
                f"holdout=(fit={len(fit_doc_ids)},val={len(val_doc_ids)},train={len(train_doc_ids)}) "
                f"sampler={args.sampler_mode} exp_kept_B={sel_stats.get('exp_kept_B', 0.0)} ensemble={args.ensemble}",
                flush=True,
            )

        # Build member specifications (`1` for single model, `2` for ensemble, or paired sequential Group-B ablation suite)
        paired_suite = str(args.paired_suite).strip()
        paired_mode = bool(paired_suite)
        n_ens = 1 if paired_mode else max(1, min(2, int(args.ensemble)))
        m0_win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        base_spec = {
            "idx": 0,
            "arm_name": "m0",
            "layers": int(args.layers),
            "hidden": int(args.hidden),
            "mlp_dim": int(args.mlp_dim),
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "head_dim": int(args.head_dim),
            "window_schedule": m0_win_sched,
            "seed": int(args.seed),
            "lr_mult": float(args.lr_mult),
            "budget_s": total_train_budget_s * (1.0 - float(args.m1_frac)) if n_ens == 2 else total_train_budget_s,
            "max_steps": int(args.max_steps),
            "emb_drop": float(args.emb_drop),
            "head_drop": float(args.head_drop),
            "h_drop": float(args.h_drop),
            "mlp_drop": float(args.mlp_drop),
            "drop_path": float(args.drop_path),
            "drop_anneal_start": float(args.drop_anneal_start),
            "muon_wd": float(args.muon_wd),
            "head_wd": float(args.head_wd),
            "emb_wd": float(args.emb_wd),
        }
        if paired_suite == "b1_drop_wd_3arm":
            # 3 paired multi-epoch arms sharing setup + exact same seed/data stream/holdout; winner exported to model.pt
            arm_b = max(30.0, total_train_budget_s / 3.0)
            arm_defs = [
                ("ctrl_sr37", dict(emb_drop=0.0, head_drop=0.0, h_drop=0.0, mlp_drop=0.0, drop_path=0.0, drop_anneal_start=1.0, muon_wd=0.0, head_wd=0.0, emb_wd=0.0)),
                ("b1a_drop_dp", dict(emb_drop=0.06, head_drop=0.06, h_drop=0.06, mlp_drop=0.06, drop_path=0.12, drop_anneal_start=0.55, muon_wd=0.0, head_wd=0.0, emb_wd=0.0)),
                ("b1ab_drop_dp_wd", dict(emb_drop=0.06, head_drop=0.06, h_drop=0.06, mlp_drop=0.06, drop_path=0.12, drop_anneal_start=0.55, muon_wd=0.015, head_wd=0.015, emb_wd=0.030)),
            ]
            member_specs = []
            for a_i, (a_name, a_ov) in enumerate(arm_defs):
                sp = dict(base_spec, idx=a_i, arm_name=a_name, budget_s=arm_b)
                sp.update(a_ov)
                member_specs.append(sp)
        else:
            member_specs = [base_spec]
            if n_ens == 2:
                m1_ws = [int(x.strip()) for x in args.m1_window_schedule.split(",") if x.strip()] if args.m1_window_schedule else m0_win_sched
                member_specs.append(
                    dict(
                        base_spec,
                        idx=1,
                        arm_name="m1",
                        layers=int(args.m1_layers),
                        hidden=int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden),
                        mlp_dim=int(args.m1_mlp_dim),
                        heads=int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads),
                        kv_heads=int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else int(args.kv_heads),
                        head_dim=int(args.m1_head_dim) if int(args.m1_head_dim) > 0 else int(args.head_dim),
                        window_schedule=m1_ws,
                        seed=int(args.seed) + int(args.m1_seed_delta),
                        lr_mult=float(args.m1_lr_mult) if float(args.m1_lr_mult) > 0.0 else float(args.lr_mult),
                        budget_s=total_train_budget_s * float(args.m1_frac),
                    )
                )

        _tcal_grid = tuple(
            [round(0.86 + 0.01 * k, 4) for k in range(55)]
            + [round(1.42 + 0.02 * k, 4) for k in range(40)]
        )
        _tcal_inv = tuple(1.0 / t for t in _tcal_grid)
        _eval_rec_last = {"rec_bpb": 0.0, "nonrec_bpb": 0.0, "rec_bytes": 0.0, "tcal_sums": None}

        @torch.no_grad()
        def _eval_static_val_bpb(mdl, doc_ids_eval, want_tcal: bool = False):
            """Bit-exact `lm_head`-sliced `<tool_args>` evaluator (~10x faster, decomposes total / synth / copy / rec + optional fused 95-pt 1/tau*)."""
            if not doc_ids_eval:
                _eval_rec_last["tcal_sums"] = None
                return 0.0, 0.0, 0.0
            was_train = mdl.training
            mdl.eval()
            try:
                pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
                T_w = int(mdl.c["seq_len"])
                eval_len = max(T_w, max_local_toks)
                use_sbos = bool(args.shifted_bos)
                L_win = max(2, T_w - 1) if use_sbos else T_w
                stride = max(1, L_win // 2)
                fast_eval_smoke = bool(smoke_mode or device.type != "cuda" or raw_budget_s < 300.0)
                if int(args.val_max_wins) > 0:
                    max_wins = int(args.val_max_wins)
                else:
                    max_wins = 1 if fast_eval_smoke else (8 if raw_budget_s >= 7200.0 else 4)
                # Longest-first round-robin sharding balances GPU wall time before dist.all_reduce
                sorted_docs = sorted(list(doc_ids_eval), key=lambda d: int(offs[d, 1] - offs[d, 0]), reverse=True)
                local_docs = sorted_docs[rank::world]
                W = mdl.lm_head.weight
                if mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0:
                    W = LEX.compose_vocab(W, mdl.head_surface_rows)

                tot_nll = 0.0
                tot_b = 0.0
                syn_nll = 0.0
                syn_b = 0.0
                cpy_nll = 0.0
                cpy_b = 0.0
                rec_nll = 0.0
                rec_b = 0.0
                nrec_nll = 0.0
                nrec_b = 0.0
                n_tcal = len(_tcal_grid)
                tcal_acc = torch.zeros(n_tcal + 1, dtype=torch.float64, device=device) if want_tcal else None

                for d in local_docs:
                    lo, hi = int(offs[d, 0]), int(offs[d, 1])
                    n = hi - lo
                    if n >= 2 and int(toks[hi - 1]) == int(ctok.eos_id):
                        hi -= 1
                        n -= 1
                    if n < 2:
                        continue
                    pos = 0
                    prev = 0
                    nw = 0
                    while pos < n and nw < max_wins:
                        end = min(n, pos + L_win)
                        seg_ids = np.asarray(toks[lo + pos : lo + end], dtype=np.int64)
                        seg_cats = np.asarray(cats_mmap[lo + pos : lo + end], dtype=np.uint8)
                        prepend = use_sbos and ((pos > 0) or (int(toks[lo]) != int(ctok.bos_id)))
                        if prepend:
                            ids_np = np.empty(len(seg_ids) + 1, dtype=np.int64)
                            ids_np[0] = int(ctok.bos_id)
                            ids_np[1:] = seg_ids
                            cats_np = np.empty(len(seg_cats) + 1, dtype=np.uint8)
                            cats_np[0] = 0
                            cats_np[1:] = seg_cats
                            score_from = max(1, prev - pos + 1)
                        else:
                            ids_np = seg_ids
                            cats_np = seg_cats.copy() if (pos > 0 and bool(args.win_copy_fix)) else seg_cats
                            score_from = max(1, prev - pos)
                        if pos > 0 and bool(args.win_copy_fix) and getattr(tagger, "enabled", False):
                            _promote_window_false_copies_np(ids_np, cats_np, ctok.eos_id, tagger.canon_lut)
                        L = len(ids_np)
                        if L >= 2:
                            tgt_cats = cats_np[score_from:]
                            elig_rel = np.flatnonzero((tgt_cats == 6) | (tgt_cats == 7) | (tgt_cats == 9) | (tgt_cats == 10))
                            if len(elig_rel) > 0:
                                ids_t, cu_t, mx_w = _prep_eval_window(
                                    ids_np, eval_len, ctok.bos_id, ctok.eos_id, device
                                )
                                h = mdl.hidden(ids_t, cu_t, mx_w)
                                h_idx = torch.from_numpy(elig_rel + score_from - 1).to(device=device, dtype=torch.long)
                                y_idx = torch.from_numpy(elig_rel + score_from).to(device=device, dtype=torch.long)
                                h_sel = h.index_select(0, h_idx)
                                y_sel = ids_t.index_select(0, y_idx)
                                W_cast = W.to(h_sel.dtype)
                                nll_parts = []
                                for i0 in range(0, int(h_sel.shape[0]), 4096):
                                    logits_c = (h_sel[i0 : i0 + 4096] @ W_cast.t()).float()
                                    yy_c = y_sel[i0 : i0 + 4096]
                                    nll_parts.append(F.cross_entropy(logits_c, yy_c, reduction="none"))
                                    if want_tcal:
                                        for ti, inv_t in enumerate(_tcal_inv):
                                            tcal_acc[ti] += F.cross_entropy(logits_c * inv_t, yy_c, reduction="sum").double()
                                nll_vec = torch.cat(nll_parts, dim=0).double().cpu().numpy()
                                e_cats = tgt_cats[elig_rel]
                                e_bytes = pb_lens[ids_np[elig_rel + score_from]].astype(np.float64)
                                sum_b = float(e_bytes.sum())
                                tot_nll += float(nll_vec.sum())
                                tot_b += sum_b
                                if want_tcal:
                                    tcal_acc[n_tcal] += sum_b
                                m_syn = (e_cats == 6) | (e_cats == 9)
                                if np.any(m_syn):
                                    syn_nll += float(nll_vec[m_syn].sum())
                                    syn_b += float(e_bytes[m_syn].sum())
                                m_cpy = (e_cats == 7) | (e_cats == 10)
                                if np.any(m_cpy):
                                    cpy_nll += float(nll_vec[m_cpy].sum())
                                    cpy_b += float(e_bytes[m_cpy].sum())
                                m_rec = (e_cats == 9) | (e_cats == 10)
                                if np.any(m_rec):
                                    rec_nll += float(nll_vec[m_rec].sum())
                                    rec_b += float(e_bytes[m_rec].sum())
                                m_nrec = ~m_rec
                                if np.any(m_nrec):
                                    nrec_nll += float(nll_vec[m_nrec].sum())
                                    nrec_b += float(e_bytes[m_nrec].sum())
                        prev = end
                        nw += 1
                        if end >= n:
                            break
                        pos += stride

                base_vec = torch.tensor(
                    [tot_nll, tot_b, syn_nll, syn_b, cpy_nll, cpy_b, rec_nll, rec_b, nrec_nll, nrec_b],
                    dtype=torch.float64, device=device,
                )
                t_vec = torch.cat([base_vec, tcal_acc], dim=0) if want_tcal else base_vec
                if use_ddp and world > 1:
                    dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
                ln2 = math.log(2.0)
                b_all = float(t_vec[1].item())
                b_syn = float(t_vec[3].item())
                b_cpy = float(t_vec[5].item())
                b_rec = float(t_vec[7].item())
                b_nrec = float(t_vec[9].item())
                bpb_tot = float(t_vec[0].item()) / (b_all * ln2) if b_all > 0 else 99.0
                bpb_syn = float(t_vec[2].item()) / (b_syn * ln2) if b_syn > 0 else 99.0
                bpb_cpy = float(t_vec[4].item()) / (b_cpy * ln2) if b_cpy > 0 else 99.0
                _eval_rec_last["rec_bpb"] = float(t_vec[6].item()) / (b_rec * ln2) if b_rec > 0 else 0.0
                _eval_rec_last["nonrec_bpb"] = float(t_vec[8].item()) / (b_nrec * ln2) if b_nrec > 0 else 0.0
                _eval_rec_last["rec_bytes"] = b_rec
                _eval_rec_last["tcal_sums"] = t_vec[10:].detach().cpu().numpy() if want_tcal else None
                return bpb_tot, bpb_syn, bpb_cpy
            finally:
                if was_train:
                    mdl.train()

        def _build_piece_class_partitions() -> tuple:
            """Runtime-adaptive K=6 structural & K=10 <tool_args>-enrichment piece partitions from train_doc_ids (0 hardcoded IDs)."""
            V = int(ctok.vocab_size)
            tot_cnt = np.zeros(V, dtype=np.int64)
            arg_cnt = np.zeros(V, dtype=np.int64)
            if len(train_doc_ids) > 0:
                stride_d = max(1, len(train_doc_ids) // 1024)
                for di in train_doc_ids[::stride_d]:
                    d_lo, d_hi = int(offs[di, 0]), int(offs[di, 1])
                    if d_hi > d_lo:
                        seg = np.asarray(toks[d_lo : min(d_hi, d_lo + 32768)], dtype=np.int64)
                        c_seg = np.asarray(cats_mmap[d_lo : min(d_hi, d_lo + 32768)], dtype=np.uint8)
                        valid_m = (seg >= 0) & (seg < V)
                        if np.any(valid_m):
                            tot_cnt += np.bincount(seg[valid_m], minlength=V)
                            arg_m = valid_m & ((c_seg == 6) | (c_seg == 7) | (c_seg == 9) | (c_seg == 10))
                            if np.any(arg_m):
                                arg_cnt += np.bincount(seg[arg_m], minlength=V)
            nz = tot_cnt[tot_cnt > 0]
            q30 = float(np.quantile(nz, 0.30)) if len(nz) else 10.0
            q33 = float(np.quantile(nz, 0.33)) if len(nz) else 10.0
            q75 = float(np.quantile(nz, 0.75)) if len(nz) else 100.0
            base_rate = float(arg_cnt.sum()) / max(1.0, float(tot_cnt.sum()))
            arg_enrich = (arg_cnt.astype(np.float64) + 2.0 * base_rate) / (tot_cnt.astype(np.float64) + 2.0)
            special_ids = (
                set(int(x) for x in ctok.special_tokens.values())
                | set(int(x) for x in getattr(ctok, "system_bodies", {}).values())
                | {int(ctok.bos_id), int(ctok.eos_id)}
            )
            cls6 = np.zeros(V, dtype=np.int64)
            cls10 = np.zeros(V, dtype=np.int64)
            for v in range(V):
                b = ctok.pb[v]
                if v in special_ids:
                    cls6[v] = 0
                    cls10[v] = 0
                elif len(b) <= 1:
                    cls6[v] = 1
                    cls10[v] = 1
                else:
                    has_ws_nl = (b[0] in (9, 10, 13, 32)) or (b"\n" in b)
                    is_punct = all((c < 48 or (58 <= c <= 64) or (91 <= c <= 96) or c >= 123) for c in b)
                    is_digits = all((48 <= c <= 57) for c in b)
                    hi_arg = (base_rate > 1e-6) and (arg_enrich[v] >= 1.25 * base_rate)
                    if is_punct:
                        cls6[v] = 2
                        cls10[v] = 2 if hi_arg else 3
                    elif has_ws_nl:
                        cls6[v] = 3 if tot_cnt[v] >= q75 else 4
                        if is_digits:
                            cls10[v] = 4
                        elif tot_cnt[v] >= q75:
                            cls10[v] = 5 if hi_arg else 6
                        else:
                            cls10[v] = 7
                    else:
                        cls6[v] = 5 if tot_cnt[v] < q33 else 4
                        if is_digits:
                            cls10[v] = 4
                        elif tot_cnt[v] < q30:
                            cls10[v] = 9
                        else:
                            cls10[v] = 8
            return cls6, cls10

        @torch.no_grad()
        def _fit_and_fold_val_temp(mdl, doc_ids_eval, arm_name: str, pre_nll_sums=None):
            """Compile-away 1-parameter or 4-fold OOF FoldedPieceTau-{6,10} logit calibration on unseen-repo val docs (0.000s eval cost)."""
            if not doc_ids_eval:
                return {"enabled": False, "T": 1.0}
            t0 = time.perf_counter()
            was_train = mdl.training
            mdl.eval()
            try:
                t_grid = list(_tcal_grid)
                idx_one = t_grid.index(1.0)
                n_t = len(t_grid)
                inv_ts = _tcal_inv
                want_piece_tau = bool(int(args.piece_tau_cal) > 0 and len(doc_ids_eval) >= 4)
                if pre_nll_sums is not None and len(pre_nll_sums) == n_t + 1 and not want_piece_tau:
                    nll_np = np.asarray(pre_nll_sums, dtype=np.float64)
                    tot_b = float(nll_np[n_t])
                    if tot_b <= 0.0:
                        return {"enabled": False, "T": 1.0}
                    inv_den = 1.0 / (tot_b * math.log(2.0))
                    bpbs = [float(nll_np[ti]) * inv_den for ti in range(n_t)]
                    bpb_raw = bpbs[idx_one]
                    best_ti = int(min(range(n_t), key=lambda k: bpbs[k]))
                    best_t = float(t_grid[best_ti])
                    bpb_cal = bpbs[best_ti]
                    gain = bpb_raw - bpb_cal
                    folded = bool(gain > 5e-5 and abs(best_t - 1.0) > 1e-6)
                    if folded:
                        mdl.lm_head.weight.copy_((mdl.lm_head.weight.float() / best_t).to(mdl.lm_head.weight.dtype))
                        mdl.mark_weights_dirty()
                    info = {
                        "enabled": folded,
                        "mode": "scalar",
                        "T": round(best_t if folded else 1.0, 4),
                        "T_best": round(best_t, 4),
                        "bpb_raw": round(bpb_raw, 6),
                        "bpb_cal": round(bpb_cal, 6),
                        "gain": round(gain, 6),
                        "val_docs": len(doc_ids_eval),
                        "fit_s": round(time.perf_counter() - t0, 4),
                        "fused_with_swa": True,
                    }
                    if rank == 0:
                        print(
                            f"[temp_cal {arm_name}] T*={best_t:.2f} raw={bpb_raw:.5f} cal={bpb_cal:.5f} "
                            f"gain={gain:+.5f} folded={folded} (docs={len(doc_ids_eval)}, {info['fit_s']:.4f}s fused)",
                            flush=True,
                        )
                    return info
                pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
                T_w = int(mdl.c["seq_len"])
                eval_len = max(T_w, max_local_toks)
                use_sbos = bool(args.shifted_bos)
                L_win = max(2, T_w - 1) if use_sbos else T_w
                stride = max(1, L_win // 2)
                fast_eval_smoke = bool(smoke_mode or device.type != "cuda" or raw_budget_s < 300.0)
                if int(args.val_max_wins) > 0:
                    max_wins = int(args.val_max_wins)
                else:
                    max_wins = 1 if fast_eval_smoke else (8 if raw_budget_s >= 7200.0 else 4)
                sorted_docs = sorted(list(doc_ids_eval), key=lambda d: int(offs[d, 1] - offs[d, 0]), reverse=True)
                local_docs = sorted_docs[rank::world]
                uniq_eval_repos = sorted({str(repo_ids[d]) for d in sorted_docs})
                repo_to_fold = {rk: (idx_r % 4) for idx_r, rk in enumerate(uniq_eval_repos)}
                W = mdl.lm_head.weight
                if mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0:
                    W = LEX.compose_vocab(W, mdl.head_surface_rows)
                nll_sums = torch.zeros(n_t + 1, dtype=torch.float64, device=device)
                h_chunks, y_chunks, c_chunks, f_chunks, b_chunks = [], [], [], [], []
                kept_loc_toks = 0
                max_loc_cal_toks = 65536
                for d in local_docs:
                    lo, hi = int(offs[d, 0]), int(offs[d, 1])
                    n = hi - lo
                    if n >= 2 and int(toks[hi - 1]) == int(ctok.eos_id):
                        hi -= 1
                        n -= 1
                    if n < 2:
                        continue
                    f_id = int(repo_to_fold.get(str(repo_ids[d]), d % 4))
                    pos = 0
                    prev = 0
                    nw = 0
                    while pos < n and nw < max_wins:
                        end = min(n, pos + L_win)
                        seg_ids = np.asarray(toks[lo + pos : lo + end], dtype=np.int64)
                        seg_cats = np.asarray(cats_mmap[lo + pos : lo + end], dtype=np.uint8)
                        prepend = use_sbos and ((pos > 0) or (int(toks[lo]) != int(ctok.bos_id)))
                        if prepend:
                            ids_np = np.empty(len(seg_ids) + 1, dtype=np.int64)
                            ids_np[0] = int(ctok.bos_id)
                            ids_np[1:] = seg_ids
                            cats_np = np.empty(len(seg_cats) + 1, dtype=np.uint8)
                            cats_np[0] = 0
                            cats_np[1:] = seg_cats
                            score_from = max(1, prev - pos + 1)
                        else:
                            ids_np = seg_ids
                            cats_np = seg_cats.copy() if (pos > 0 and bool(args.win_copy_fix)) else seg_cats
                            score_from = max(1, prev - pos)
                        if pos > 0 and bool(args.win_copy_fix) and getattr(tagger, "enabled", False):
                            _promote_window_false_copies_np(ids_np, cats_np, ctok.eos_id, tagger.canon_lut)
                        L = len(ids_np)
                        if L >= 2:
                            tgt_cats = cats_np[score_from:]
                            elig_rel = np.flatnonzero((tgt_cats == 6) | (tgt_cats == 7) | (tgt_cats == 9) | (tgt_cats == 10))
                            if len(elig_rel) > 0:
                                ids_t, cu_t, mx_w = _prep_eval_window(
                                    ids_np, eval_len, ctok.bos_id, ctok.eos_id, device
                                )
                                h = mdl.hidden(ids_t, cu_t, mx_w)
                                h_idx = torch.from_numpy(elig_rel + score_from - 1).to(device=device, dtype=torch.long)
                                y_idx = torch.from_numpy(elig_rel + score_from).to(device=device, dtype=torch.long)
                                h_sel = h.index_select(0, h_idx)
                                y_sel = ids_t.index_select(0, y_idx)
                                W_cast = W.to(h_sel.dtype)
                                for i0 in range(0, int(h_sel.shape[0]), 4096):
                                    lg = (h_sel[i0 : i0 + 4096] @ W_cast.t()).float()
                                    yy = y_sel[i0 : i0 + 4096]
                                    for ti, inv_t in enumerate(inv_ts):
                                        nll_sums[ti] += F.cross_entropy(lg * inv_t, yy, reduction="sum").double()
                                y_np_elig = ids_np[elig_rel + score_from]
                                b_np_elig = pb_lens[y_np_elig]
                                nll_sums[n_t] += float(b_np_elig.sum())
                                if want_piece_tau:
                                    room = max_loc_cal_toks - kept_loc_toks
                                    if room > 0:
                                        take = min(room, int(h_sel.shape[0]))
                                        c_raw = tgt_cats[elig_rel[:take]].copy()
                                        c_raw[c_raw == 9] = 6
                                        c_raw[c_raw == 10] = 7
                                        h_chunks.append(h_sel[:take].detach())
                                        y_chunks.append(y_sel[:take].detach())
                                        c_chunks.append(torch.from_numpy(c_raw).to(device=device, dtype=torch.uint8))
                                        f_chunks.append(torch.full((take,), f_id, device=device, dtype=torch.uint8))
                                        b_chunks.append(torch.from_numpy(b_np_elig[:take].astype(np.float64)).to(device=device, dtype=torch.float64))
                                        kept_loc_toks += take
                        prev = end
                        nw += 1
                        if end >= n:
                            break
                        pos += stride
                if use_ddp and world > 1:
                    dist.all_reduce(nll_sums, op=dist.ReduceOp.SUM)
                tot_b = float(nll_sums[n_t].item())
                if tot_b <= 0.0:
                    return {"enabled": False, "T": 1.0}
                inv_den = 1.0 / (tot_b * math.log(2.0))
                bpbs = [float(nll_sums[ti].item()) * inv_den for ti in range(n_t)]
                bpb_raw = bpbs[idx_one]
                best_ti = int(min(range(n_t), key=lambda k: bpbs[k]))
                best_t = float(t_grid[best_ti])
                bpb_scalar = bpbs[best_ti]
                scalar_gain = bpb_raw - bpb_scalar
                inv_t0 = (1.0 / best_t) if (scalar_gain > 5e-5 and abs(best_t - 1.0) > 1e-6) else 1.0

                piece_accepted = False
                best_kind = 0
                best_lam = None
                alpha_star = torch.full((6,), float(inv_t0), dtype=torch.float64)
                cls_star_gpu = None
                oof_gain_piece = 0.0
                oof_bpb_best = bpb_scalar

                if want_piece_tau:
                    if rank == 0:
                        cls6_np, cls10_np = _build_piece_class_partitions()
                        cls_pair_gpu = torch.stack(
                            [torch.from_numpy(cls6_np), torch.from_numpy(cls10_np)], dim=0
                        ).to(device=device, dtype=torch.long)
                    else:
                        cls_pair_gpu = torch.empty((2, int(ctok.vocab_size)), dtype=torch.long, device=device)
                    if use_ddp and world > 1:
                        dist.broadcast(cls_pair_gpu, src=0)
                    cls6_gpu = cls_pair_gpu[0]
                    cls10_gpu = cls_pair_gpu[1]
                    cls_star_gpu = cls6_gpu
                    E_cls6 = F.one_hot(cls6_gpu, num_classes=6).to(dtype=torch.float32)
                    E_cls10 = F.one_hot(cls10_gpu, num_classes=10).to(dtype=torch.float32)

                    if h_chunks:
                        h_loc = torch.cat(h_chunks, dim=0)
                        y_loc = torch.cat(y_chunks, dim=0)
                        c_loc = torch.cat(c_chunks, dim=0)
                        f_loc = torch.cat(f_chunks, dim=0)
                        b_loc = torch.cat(b_chunks, dim=0)
                    else:
                        h_loc = torch.empty((0, W.shape[1]), dtype=W.dtype, device=device)
                        y_loc = torch.empty((0,), dtype=torch.long, device=device)
                        c_loc = torch.empty((0,), dtype=torch.uint8, device=device)
                        f_loc = torch.empty((0,), dtype=torch.uint8, device=device)
                        b_loc = torch.empty((0,), dtype=torch.float64, device=device)
                    del h_chunks, y_chunks, c_chunks, f_chunks, b_chunks

                    W_cal_src = W.to(h_loc.dtype) if h_loc.numel() > 0 else W
                    n_loc_toks = int(h_loc.shape[0])
                    z_loc_fp32 = None
                    if n_loc_toks > 0:
                        need_z_bytes = n_loc_toks * int(W.shape[0]) * 4
                        can_cache_z = (n_loc_toks <= 8192) if device.type != "cuda" else (need_z_bytes <= torch.cuda.mem_get_info(device)[0] // 3)
                        if can_cache_z:
                            z_loc_fp32 = torch.empty((n_loc_toks, int(W.shape[0])), dtype=torch.float32, device=device)
                            W_t_init = W_cal_src.t().contiguous()
                            for j0 in range(0, n_loc_toks, 4096):
                                j1 = min(n_loc_toks, j0 + 4096)
                                z_loc_fp32[j0:j1] = (h_loc[j0:j1] @ W_t_init).float()
                            del W_t_init

                    def _eval_alpha_subset(alpha_cpu: torch.Tensor, mask_loc: torch.Tensor, cur_cls_gpu: torch.Tensor):
                        acc = torch.zeros(6, dtype=torch.float64, device=device)
                        idx_m = torch.nonzero(mask_loc, as_tuple=False).squeeze(-1)
                        if idx_m.numel() > 0:
                            scale_v = alpha_cpu.to(device=device, dtype=torch.float32)[cur_cls_gpu]
                            W_scaled_t = (
                                None
                                if z_loc_fp32 is not None
                                else (W_cal_src.float() * scale_v.unsqueeze(1)).to(h_loc.dtype).t().contiguous()
                            )
                            for j0 in range(0, int(idx_m.numel()), 4096):
                                sl = idx_m[j0 : j0 + 4096]
                                if z_loc_fp32 is not None:
                                    lg_c = z_loc_fp32.index_select(0, sl) * scale_v.unsqueeze(0)
                                else:
                                    lg_c = (h_loc.index_select(0, sl) @ W_scaled_t).float()
                                yy_c = y_loc.index_select(0, sl)
                                cc_c = c_loc.index_select(0, sl)
                                bb_c = b_loc.index_select(0, sl)
                                nll_vec = F.cross_entropy(lg_c, yy_c, reduction="none").double()
                                acc[0] += nll_vec.sum()
                                acc[1] += bb_c.sum()
                                m_syn = cc_c == 6
                                if m_syn.any():
                                    acc[2] += nll_vec[m_syn].sum()
                                    acc[3] += bb_c[m_syn].sum()
                                m_cpy = cc_c == 7
                                if m_cpy.any():
                                    acc[4] += nll_vec[m_cpy].sum()
                                    acc[5] += bb_c[m_cpy].sum()
                        if use_ddp and world > 1:
                            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
                        return tuple(float(acc[q].item()) for q in range(6))

                    def _solve_newton_subset(mask_loc: torch.Tensor, lam: float, K_cur: int, cur_cls_gpu: torch.Tensor, cur_E_cls: torch.Tensor, n_iter: int = 6):
                        alpha = torch.full((K_cur,), float(inv_t0), dtype=torch.float64)
                        idx_m = torch.nonzero(mask_loc, as_tuple=False).squeeze(-1)
                        W_t = W_cal_src.t().contiguous() if (idx_m.numel() > 0 and z_loc_fp32 is None) else None
                        for _ in range(n_iter):
                            pack = torch.zeros(1 + K_cur + K_cur * K_cur, dtype=torch.float64, device=device)
                            if idx_m.numel() > 0:
                                a_dev = alpha.to(device=device, dtype=torch.float32)
                                scale_v = a_dev[cur_cls_gpu]
                                g_acc = torch.zeros(K_cur, dtype=torch.float64, device=device)
                                H_acc = torch.zeros((K_cur, K_cur), dtype=torch.float64, device=device)
                                b_sum_loc = torch.zeros((), dtype=torch.float64, device=device)
                                for j0 in range(0, int(idx_m.numel()), 2048):
                                    sl = idx_m[j0 : j0 + 2048]
                                    z = z_loc_fp32.index_select(0, sl) if z_loc_fp32 is not None else (h_loc.index_select(0, sl) @ W_t).float()
                                    yy = y_loc.index_select(0, sl)
                                    b_sum_loc += b_loc.index_select(0, sl).sum()
                                    probs = torch.softmax(z * scale_v.unsqueeze(0), dim=-1)
                                    pz = probs * z
                                    m_mat = (pz @ cur_E_cls).double()
                                    s_vec = ((pz * z) @ cur_E_cls).double().sum(dim=0)
                                    z_y = z.gather(1, yy.unsqueeze(1)).squeeze(1).double()
                                    y_cls = cur_cls_gpu.index_select(0, yy)
                                    tgt_vec = torch.zeros(K_cur, dtype=torch.float64, device=device)
                                    tgt_vec.scatter_add_(0, y_cls, z_y)
                                    g_acc += m_mat.sum(dim=0) - tgt_vec
                                    H_acc += torch.diag(s_vec) - (m_mat.t() @ m_mat)
                                pack[0] = b_sum_loc
                                pack[1 : 1 + K_cur] = g_acc
                                pack[1 + K_cur :] = H_acc.reshape(-1)
                            if use_ddp and world > 1:
                                dist.all_reduce(pack, op=dist.ReduceOp.SUM)
                            b_tot_sub = float(pack[0].item())
                            if b_tot_sub <= 0.0:
                                break
                            inv_d = 1.0 / (b_tot_sub * math.log(2.0))
                            pack_cpu = pack.cpu()
                            g_J = inv_d * pack_cpu[1 : 1 + K_cur] + lam * (alpha - float(inv_t0))
                            H_S = pack_cpu[1 + K_cur :].reshape(K_cur, K_cur)
                            H_J = inv_d * (0.5 * (H_S + H_S.t())) + (lam + 1e-6) * torch.eye(K_cur, dtype=torch.float64)
                            evals, evecs = torch.linalg.eigh(H_J)
                            step_nr = evecs @ ((evecs.t() @ g_J) / evals.clamp_min(1e-6))
                            max_st = float(step_nr.abs().max().item())
                            if max_st > 0.20:
                                step_nr = step_nr * (0.20 / max_st)
                            alpha = (alpha - step_nr).clamp(min=0.40 * float(inv_t0), max=2.20 * float(inv_t0))
                        return alpha

                    fold_counts_vec = torch.zeros(4, dtype=torch.float64, device=device)
                    for f_i in range(4):
                        fold_counts_vec[f_i] = b_loc[f_loc == f_i].sum()
                    if use_ddp and world > 1:
                        dist.all_reduce(fold_counts_vec, op=dist.ReduceOp.SUM)
                    all_folds_nonempty = bool((fold_counts_vec > 0.0).all().item()) and len(uniq_eval_repos) >= 4

                    if all_folds_nonempty:
                        ln2 = math.log(2.0)
                        full_mask = torch.ones_like(f_loc, dtype=torch.bool)
                        s_all_nll, s_all_b, s_syn_nll, s_syn_b, s_cpy_nll, s_cpy_b = _eval_alpha_subset(
                            alpha_star, full_mask, cls6_gpu
                        )
                        oof_bpb_sc = s_all_nll / (s_all_b * ln2) if s_all_b > 0 else 99.0
                        oof_syn_sc = s_syn_nll / (s_syn_b * ln2) if s_syn_b > 0 else 99.0
                        oof_cpy_sc = s_cpy_nll / (s_cpy_b * ln2) if s_cpy_b > 0 else 99.0
                        oof_bpb_best = oof_bpb_sc

                        for K_cur, cur_cls_gpu, cur_E_cls, min_improv in (
                            (6, cls6_gpu, E_cls6, 5e-5),
                            (10, cls10_gpu, E_cls10, 1e-4),
                        ):
                            for lam in (0.002, 0.008, 0.03, 0.12, 0.50):
                                tot_oof = [0.0] * 6
                                for f_i in range(4):
                                    m_tr = f_loc != f_i
                                    m_va = f_loc == f_i
                                    a_f = _solve_newton_subset(m_tr, lam, K_cur, cur_cls_gpu, cur_E_cls)
                                    vals_va = _eval_alpha_subset(a_f, m_va, cur_cls_gpu)
                                    for q in range(6):
                                        tot_oof[q] += vals_va[q]
                                cand_all = tot_oof[0] / (tot_oof[1] * ln2) if tot_oof[1] > 0 else 99.0
                                cand_syn = tot_oof[2] / (tot_oof[3] * ln2) if tot_oof[3] > 0 else oof_syn_sc
                                cand_cpy = tot_oof[4] / (tot_oof[5] * ln2) if tot_oof[5] > 0 else oof_cpy_sc
                                if (
                                    cand_all < oof_bpb_best - min_improv
                                    and cand_syn <= oof_syn_sc + 5e-4
                                    and cand_cpy <= oof_cpy_sc + 5e-4
                                ):
                                    oof_bpb_best = cand_all
                                    best_kind = K_cur
                                    best_lam = lam

                        if use_ddp and world > 1:
                            dec_vec = torch.tensor(
                                [float(best_kind), float(best_lam or 0.0), float(oof_bpb_best)],
                                dtype=torch.float64,
                                device=device,
                            )
                            dist.broadcast(dec_vec, src=0)
                            best_kind = int(round(float(dec_vec[0].item())))
                            best_lam = float(dec_vec[1].item()) if best_kind in (6, 10) else None
                            oof_bpb_best = float(dec_vec[2].item())

                        if best_kind in (6, 10) and best_lam is not None:
                            sel_cls_gpu = cls10_gpu if best_kind == 10 else cls6_gpu
                            sel_E_cls = E_cls10 if best_kind == 10 else E_cls6
                            alpha_star = _solve_newton_subset(full_mask, best_lam, best_kind, sel_cls_gpu, sel_E_cls)
                            if use_ddp and world > 1:
                                a_sync = alpha_star.to(device=device, dtype=torch.float64)
                                dist.broadcast(a_sync, src=0)
                                alpha_star = a_sync.cpu()
                            cls_star_gpu = sel_cls_gpu
                            piece_accepted = True
                            oof_gain_piece = oof_bpb_sc - oof_bpb_best

                    del z_loc_fp32, h_loc, y_loc, c_loc, f_loc, b_loc
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                if mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(mdl.lm_head.weight.data, mdl.head_surface_rows)
                    mdl.head_surface_rows = None

                if piece_accepted and cls_star_gpu is not None:
                    scale_row = alpha_star.to(device=device, dtype=torch.float32)[cls_star_gpu].unsqueeze(1)
                    mdl.lm_head.weight.copy_((mdl.lm_head.weight.float() * scale_row).to(mdl.lm_head.weight.dtype))
                    mdl.mark_weights_dirty()
                    folded = True
                    bpb_cal = oof_bpb_best
                else:
                    folded = bool(scalar_gain > 5e-5 and abs(best_t - 1.0) > 1e-6)
                    if folded:
                        mdl.lm_head.weight.copy_((mdl.lm_head.weight.float() / best_t).to(mdl.lm_head.weight.dtype))
                        mdl.mark_weights_dirty()
                    bpb_cal = bpb_scalar

                gain = bpb_raw - bpb_cal
                mode_name = f"piecetau{best_kind}" if piece_accepted else "scalar"
                alpha_list = [round(float(x), 4) for x in alpha_star.tolist()] if piece_accepted else []
                info = {
                    "enabled": folded,
                    "mode": mode_name,
                    "T": round(best_t if folded else 1.0, 4),
                    "T_best": round(best_t, 4),
                    "lam": best_lam,
                    "alpha": alpha_list,
                    "bpb_raw": round(bpb_raw, 6),
                    "bpb_scalar": round(bpb_scalar, 6),
                    "bpb_cal": round(bpb_cal, 6),
                    "oof_gain_vs_scalar": round(oof_gain_piece, 6),
                    "gain": round(gain, 6),
                    "val_docs": len(doc_ids_eval),
                    "fit_s": round(time.perf_counter() - t0, 2),
                }
                if rank == 0:
                    print(
                        f"[temp_cal {arm_name}] mode={mode_name} T*={best_t:.2f} raw={bpb_raw:.5f} -> scalar={bpb_scalar:.5f} "
                        f"-> cal={bpb_cal:.5f} (oof_gain={oof_gain_piece:+.5f}, lam={best_lam}, docs={len(doc_ids_eval)}, {info['fit_s']:.1f}s)",
                        flush=True,
                    )
                return info
            finally:
                if was_train:
                    mdl.train()

        def train_one_member(spec: dict):
            nonlocal loader
            m_idx = spec["idx"]
            arm_name = str(spec.get("arm_name", f"m{m_idx}"))
            m_layers = spec["layers"]
            m_hidden = spec["hidden"]
            m_mlp_dim = spec["mlp_dim"]
            m_heads = spec["heads"]
            m_kv_heads = spec["kv_heads"]
            m_head_dim = spec["head_dim"]
            m_win_sched = spec["window_schedule"]
            m_seed = spec["seed"]
            m_lr_mult = spec["lr_mult"]
            m_budget_s = spec["budget_s"]
            m_max_steps = spec["max_steps"]
            m_emb_drop = float(spec.get("emb_drop", args.emb_drop))
            m_head_drop = float(spec.get("head_drop", args.head_drop))
            m_h_drop = float(spec.get("h_drop", args.h_drop))
            m_mlp_drop = float(spec.get("mlp_drop", args.mlp_drop))
            m_drop_path = float(spec.get("drop_path", args.drop_path))
            m_drop_anneal_start = float(spec.get("drop_anneal_start", args.drop_anneal_start))
            m_muon_wd = float(spec.get("muon_wd", args.muon_wd))
            m_head_wd = float(spec.get("head_wd", args.head_wd))
            m_emb_wd = float(spec.get("emb_wd", args.emb_wd))

            np_ink = int(spec.get("loop_passes", args.loop_passes))
            ls_ink = max(0, min(m_layers, int(spec.get("loop_start", args.loop_start))))
            le_ink = max(ls_ink, min(m_layers, int(spec.get("loop_end", args.loop_end))))
            full_every_m = max(1, int(args.full_attn_every))
            full_off_m = int(args.full_attn_offset) % full_every_m
            visit_order = (
                list(range(m_layers))
                if np_ink == 1
                else (list(range(ls_ink)) + list(range(ls_ink, le_ink)) * np_ink + list(range(le_ink, m_layers)))
            )
            m_layer_windows = [-1 if (li % full_every_m) == full_off_m else int(args.sliding_window) for li in visit_order]

            m_resampler_p2 = GoldenEpochResampler(
                p_inc, repo_ids, holdout_set, seed=m_seed + 777, force_one_per_repo=force_one_repo
            )
            use_two_phase = (float(args.phase2_frac) > 0.0) and (p_inc_p1 is not None)
            m_resampler_p1 = (
                GoldenEpochResampler(p_inc_p1, repo_ids, holdout_set, seed=m_seed + 777, force_one_per_repo=force_one_repo)
                if use_two_phase
                else None
            )
            phase_box = {"p2": (not use_two_phase)}

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), max(1, T_stage // 12))
                use_p2 = phase_box["p2"]
                res_cur = m_resampler_p2 if use_p2 else m_resampler_p1
                ow_cur = bool(args.one_win_per_sess) if use_p2 else bool(args.p1_one_win)
                return pack_epoch_sharded_bins(
                    offs_train, T_stage, shard_of, eff_shards, res_cur, sess_hashes,
                    one_win_per_sess=ow_cur,
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=m_layer_windows,
                    win_jitter=bool(args.win_jitter),
                    adaptive_multi_win=bool(args.adaptive_multi_win),
                    args_idx=args_span_idx,
                    max_wins_per_sess=int(args.max_wins_per_sess),
                    res_arr=res_arr_bcast,
                    res1_mw_only=bool(args.res1_mw_only),
                    mw_dedup_sf=bool(args.mw_dedup_sf),
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            mcfg = dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=m_layers,
                hidden=m_hidden,
                inter=m_mlp_dim,
                heads=m_heads,
                kv_heads=m_kv_heads,
                head_dim=m_head_dim,
                seq_len=T_final,
                sliding_window_size=int(args.sliding_window),
                d_rel=int(args.d_rel),
                rel_extent=int(args.rel_extent),
                sconv_kernel_size=int(args.sconv_kernel),
                loop_start=ls_ink,
                loop_end=le_ink,
                loop_num_passes=np_ink,
                n_layers_per_attn_res_block=int(args.attn_res_block),
                loop_gate_rank=int(args.loop_gate_rank),
                checkpoint_loop=bool(spec.get("checkpoint_loop", args.checkpoint_loop)),
                full_attn_every=full_every_m,
                full_attn_offset=full_off_m,
                use_split_band=bool(args.use_split_band),
                use_smear=bool(args.use_smear),
                indep_head=bool(args.indep_head),
                sublayer_scale=bool(args.sublayer_scale),
                attn_out_scale_init=float(args.attn_out_scale_init),
                mlp_out_scale_init=float(args.mlp_out_scale_init),
                emb_drop=m_emb_drop,
            )
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(m_seed)
            surf_rows_all = None
            if int(args.use_in_surface) or int(args.use_surf_head):
                surf_specials = (
                    *ctok.special_tokens.values(),
                    *getattr(ctok, "system_bodies", {}).values(),
                    ctok.bos_id,
                    ctok.eos_id,
                )
                if int(args.punct_surface_rows) > 0:
                    surf_rows_all = _punctlex_surface_rows(
                        ctok.pb, tagger.canon_lut, specials=surf_specials, mode=int(args.punct_surface_rows)
                    ).to(device=device, dtype=torch.long)
                else:
                    surf_rows_all = LEX.surface_rows(
                        ctok.pb, tagger.canon_lut, specials=surf_specials
                    ).to(device=device, dtype=torch.long)
            if int(args.use_in_surface) and surf_rows_all is not None:
                model.surface_rows = surf_rows_all
                LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            if int(args.use_surf_head) and surf_rows_all is not None:
                model.head_surface_rows = surf_rows_all
                LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False

            base_scale = (512.0 / m_hidden) ** 0.5 * m_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale

            # Dimensionless epoch-scaled decoupled WD auto-calibration (invariant to model size, batch, and budget!)
            wd_efolds = float(spec.get("wd_efolds_per_epoch", args.wd_efolds_per_epoch))
            exp_ep_toks = float(sel_stats.get("exp_kept_toks", 0.0))
            if exp_ep_toks <= 0.0:
                exp_ep_toks = max(float(B_final * T_final), float(sel_stats.get("exp_kept_B", 0.9) * 1e9))
            steps_per_ep_est = max(1.0, exp_ep_toks / float(max(1, B_final * T_final)))
            if wd_efolds > 0.0 and m_muon_wd == 0.0:
                m_muon_wd = wd_efolds / max(1e-9, peak_lr * steps_per_ep_est)
                m_head_wd = m_muon_wd if m_head_wd == 0.0 else m_head_wd
                if m_emb_wd == 0.0:
                    m_emb_wd = float(args.wd_emb_mult) * (wd_efolds / max(1e-9, peak_adam_lr * steps_per_ep_est))

            opt = OZ.ShardedInklingMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=m_emb_wd,
                muon_wd=m_muon_wd,
                head_wd=m_head_wd,
                head_row_eq=float(args.head_row_eq),
            )
            if args.compile and device.type == "cuda" and (not int(args.preflight) or smoke_early):
                opt.warmup_compiled_helpers()

            use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
            mtp_cap = min(int(args.mtp_cap), max_local_toks)
            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
                mtp_mod.init_weights(m_seed)
                mtp_params = list(mtp_mod.parameters())
                mtp_flat_numel = sum(p.numel() for p in mtp_params)
                mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
                mtp_flat_views = []
                off_m = 0
                for p in mtp_params:
                    nm = p.numel()
                    fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
                    mtp_flat_views.append(fv)
                    p.grad = fv
                    off_m += nm

                def _make_mtp_opt():
                    return torch.optim.AdamW(
                        mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                        fused=torch.cuda.is_available(),
                    )

                mtp_opt = _make_mtp_opt()
                mtp_ws = CK.DenseBF16CEWorkspace(
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            head_works = []

            def compute_aux_schedules(t_frac: float, af_cur: float):
                if t_frac <= args.anneal_start:
                    af_dead = 1.0
                    af_src = 1.0
                else:
                    a_end = max(float(args.anneal_start) + 1e-6, float(args.anneal_end))
                    a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / (a_end - args.anneal_start)))
                    af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                    af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

                cal_span = (float(args.cal_end) - float(args.stage2_end)) if float(args.cal_end) > 0.0 else 0.20
                p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / max(1e-6, cal_span)))
                w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
                w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
                rec_m = 1.0 + (float(args.rec_args_mult) - 1.0) * (1.0 - p_cal)

                if t_frac >= args.stage2_end:
                    stg12_scale = 0.0
                elif t_frac <= args.stage1_end:
                    stg12_scale = 1.0
                else:
                    stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

                beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
                lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
                lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
                return af_dead, af_src, w6_cur, w7_cur, rec_m, beta_conj_cur, lam2_cur, lam3_cur

            def _reg_scale(t_frac: float) -> float:
                das = m_drop_anneal_start
                if das >= 1.0 or t_frac <= das:
                    return 1.0
                dae = max(das + 1e-6, float(args.drop_anneal_end))
                return max(0.0, 1.0 - (t_frac - das) / (dae - das))

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, step_idx: int = -1,
                fball_radius_scale: float = 1.0,
            ):
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
                do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
                if do_prof:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev2 = torch.cuda.Event(enable_timing=True)
                    ev3 = torch.cuda.Event(enable_timing=True)
                    ev4 = torch.cuda.Event(enable_timing=True)
                    ev0.record()

                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                af_dead, af_src, w6_cur, w7_cur, rec_m, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)
                rs_reg = _reg_scale(t_frac_cur)
                model.set_reg_rates(
                    emb_drop=m_emb_drop * rs_reg,
                    h_drop=m_h_drop * rs_reg,
                    mlp_drop=m_mlp_drop * rs_reg,
                    drop_path=m_drop_path * rs_reg,
                )
                head_drop_cur = m_head_drop * rs_reg

                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                    + (rec_m * w6_cur) * w_synth_rec_lut
                    + (rec_m * w7_cur) * w_copy_rec_lut
                )
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9) | (cat_tgt == 10)).to(torch.float32) * vf

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_tgt = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_tgt = None

                mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
                idx2 = idx3 = w2_sel = w3_sel = None
                w2_sum = torch.zeros((), dtype=torch.float32, device=device)
                w3_sum = torch.zeros((), dtype=torch.float32, device=device)
                if mtp_active:
                    N_loc = valid.shape[0]
                    if lam2_cur > 0.0 and N_loc >= 2:
                        valid2 = valid[:-1] & valid[1:]
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                        k2 = min(mtp_cap, N_loc - 1)
                        # Uniform tie-break jitter prevents torch.topk from starving late 32K turns (credits sr-26 #ec98d22)
                        _, idx2 = torch.topk(
                            w2_cand + torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32)),
                            k=k2, largest=True, sorted=False,
                        )
                        w2_sel = w2_cand.index_select(0, idx2)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                        k3 = min(mtp_cap, N_loc - 2)
                        _, idx3 = torch.topk(
                            w3_cand + torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32)),
                            k=k3, largest=True, sorted=False,
                        )
                        w3_sel = w3_cand.index_select(0, idx3)
                        w3_sum = w3_sel.sum()

                w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
                w_work = (
                    dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
                    if (use_ddp and world > 1)
                    else None
                )

                opt.zero_grads()
                if mtp_flat_buf is not None:
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                head_works.clear()

                h = model.hidden(ids, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)
                if do_prof:
                    ev1.record()

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, float(args.z_loss),
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model.surface_rows)
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        total_loss = total_loss + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        e1_3 = emb_det.index_select(0, tgt.index_select(0, idx3))
                        e2_3 = emb_det.index_select(0, tgt.index_select(0, idx3 + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        total_loss = total_loss + lam3_cur * loss3
                if do_prof:
                    ev2.record()

                total_loss.backward()
                if do_prof:
                    ev3.record()

                mtp_work = None
                if mtp_active and use_ddp and world > 1:
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            if p.grad is not None:
                                fv.copy_(p.grad)
                            p.grad = fv
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    fball_radius_scale=fball_radius_scale,
                )

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                        mtp_opt.step()

                if do_prof:
                    ev4.record()
                    ev4.synchronize()
                    print(
                        f"[prof_cuda_events m{m_idx} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                return loss_main, st

            # Unclocked kernel/allocator warmup across distinct per-rank token shapes (`N_s = (B_s // world) * T_s`)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            tag_canon_lut = tagger.canon_lut if getattr(tagger, "enabled", False) else None
            seen_N_warm = set()
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                N_s = max(1, (B_s // world) * T_s)
                if N_s in seen_N_warm:
                    continue
                seen_N_warm.add(N_s)
                n_warm = 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    shifted_bos=bool(args.shifted_bos),
                    warm_args_from_frac=float(args.warm_args_from_frac),
                    warm_args_only=int(args.warm_args_only),
                    win_copy_fix=bool(args.win_copy_fix),
                    canon_lut=tag_canon_lut,
                    right_crop_cat8=bool(args.right_crop_cat8),
                    purified_cat8=bool(args.purified_cat8),
                    trunc_hi_arr=trunc_hi_arr,
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()

            model.load_state_dict(init_sd)
            del init_sd
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict(init_mtp_sd)
                del init_mtp_sd
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            extra_stream = None
            extra_stopped = False
            if int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None:
                init_extra_T = cur_T
                if float(args.extra_start_frac) > 0.0:
                    for _st_T, _st_B, _st_end in stages:
                        init_extra_T = int(_st_T)
                        if float(args.extra_start_frac) < float(_st_end) - 1e-6:
                            break
                _es = ES.ExtraWindowStream(
                    train_dir=train_dir,
                    ctok=ctok,
                    tagger=tagger,
                    rank=rank,
                    world=world,
                    seed=m_seed + 31337,
                    subsets=str(args.extra_subsets),
                    discovered_info=extra_disc_info,
                    exclude_repos_canon=exclude_repos_canon,
                    max_queue=40,
                    target_T=init_extra_T,
                    require_res1=bool(args.extra_require_res1),
                    require_think=bool(args.extra_require_think),
                    lang_sorted_stride=int(args.extra_stride),
                    n_workers=int(args.extra_workers),
                    shifted_bos=bool(args.shifted_bos),
                    warm_args_from_frac=float(args.warm_args_from_frac),
                    warm_args_only=int(args.warm_args_only),
                    win_copy_fix=bool(args.win_copy_fix),
                    purified_cat8=bool(args.purified_cat8),
                    right_crop_cat8=bool(args.right_crop_cat8),
                    rec_think=use_rec_think,
                    rec_fail_tool=use_rec_fail_tool,
                    max_wins_per_doc=int(args.extra_max_wins),
                    extra_dedup_sf=bool(args.extra_dedup_sf),
                )
                if _es.start():
                    ex_p0 = 0.0 if float(args.extra_start_frac) > 0.0 else float(args.extra_p_max)
                    _es.set_prob(ex_p0)
                    extra_stream = _es
                    if rank == 0:
                        print(
                            f"[extra {arm_name}] started subsets={args.extra_subsets}({_es.schedule_summary()}) "
                            f"start={args.extra_start_frac} ramp={args.extra_ramp_frac} p_max={args.extra_p_max} "
                            f"anneal=[{args.extra_anneal_start},{args.extra_anneal_end}] "
                            f"workers={args.extra_workers} excl_repos={len(exclude_repos_canon)}",
                            flush=True,
                        )
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                extra_stream=extra_stream,
                shifted_bos=bool(args.shifted_bos),
                warm_args_from_frac=float(args.warm_args_from_frac),
                warm_args_only=int(args.warm_args_only),
                win_copy_fix=bool(args.win_copy_fix),
                canon_lut=tag_canon_lut,
                right_crop_cat8=bool(args.right_crop_cat8),
                purified_cat8=bool(args.purified_cat8),
                trunc_hi_arr=trunc_hi_arr,
            )
            first_batch = loader.next(device)

            if n_ens == 1 and not paired_mode and not smoke_mode:
                wall_pw_t = torch.zeros(1, dtype=torch.float32, device=device)
                if rank == 0:
                    wall_pw_t[0] = float(time.perf_counter() - t_wall0)
                if use_ddp:
                    dist.broadcast(wall_pw_t, src=0)
                wall_after_warm = float(wall_pw_t.item())
                m_budget_s = max(30.0, eff_target_wall - wall_after_warm - reserve_s)
                if rank == 0:
                    print(
                        f"[clock_post_warm] wall_after_warm={wall_after_warm:.1f}s eff_target_wall={eff_target_wall:.1f}s "
                        f"reserve={reserve_s:.1f}s m_budget_s={m_budget_s:.1f}s",
                        flush=True,
                    )

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup {arm_name}] wall={time.perf_counter()-t_wall0:.1f}s "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} H={m_heads}/{m_kv_heads} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"drop=(emb={m_emb_drop},h={m_h_drop},mlp={m_mlp_drop},head={m_head_drop},dp={m_drop_path},ann={m_drop_anneal_start}) "
                    f"wd=(ef={wd_efolds:.2f},emb={m_emb_wd:.4f},muon={m_muon_wd:.4f},head={m_head_wd:.4f}) "
                    f"swa=(every={args.swa_every},st={args.swa_start}) ema=(every={args.ema_every},st={args.ema_start}) "
                    f"sampler={args.sampler_mode} amw={args.adaptive_multi_win} jitter={args.win_jitter} p2={args.phase2_frac} "
                    f"budget={m_budget_s:.1f}s loop=({ls_ink}:{le_ink}x{np_ink},split_ckpt={args.split_checkpoint_loop}) "
                    f"triton_trunk={M._InklingTritonAttn is not None} smem_ce={smem_ok} stages={[(t, b, e) for (t, b, e) in stages]}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            if rank == 0:
                ctrl_t[0] = float(clock.total())
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            member_clock0 = float(ctrl_t.item())

            if len(member_specs) == 1 and m_max_steps == 0 and raw_budget_s >= 300.0:
                if rank == 0:
                    ctrl_t[0] = float(time.perf_counter() - t_wall0)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                wall_after_warm = float(ctrl_t.item())
                m_budget_s = max(30.0, eff_target_wall - wall_after_warm - reserve_s)
                if rank == 0:
                    print(
                        f"[clock_post_warm] wall_after_warm={wall_after_warm:.1f}s "
                        f"m_budget_s={m_budget_s:.1f}s target_wall={eff_target_wall:.1f}s reserve={reserve_s:.1f}s",
                        flush=True,
                    )

            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            head_fisher = None

            # Zero-comm shard-local FP32 Dense Cooldown SWA + Dual-Horizon Online EMA
            swa_every = max(0, int(args.swa_every))
            swa_start = float(args.swa_start)
            swa_late_start = float(args.swa_late_start)
            ema_every = max(0, int(args.ema_every))
            ema_start = float(args.ema_start)
            ema_bf = float(args.ema_beta_fast)
            ema_bs = float(args.ema_beta_slow)

            n_probe_k = 4 if smoke_mode else max(8, int(args.gap_probe_docs))
            val_probe_docs = (
                PS._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[:n_probe_k]
                if val_doc_ids else []
            )
            if not val_probe_docs and val_doc_ids:
                val_probe_docs = val_doc_ids[: min(len(val_doc_ids), n_probe_k)]
            do_train_probe = bool(paired_mode or int(args.eval_curve))
            train_probe_docs = (
                PS._filter_docs_with_args(
                    train_probe_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[:n_probe_k]
                if (do_train_probe and train_probe_ids) else []
            )
            if do_train_probe and not train_probe_docs and train_probe_ids:
                train_probe_docs = train_probe_ids[: min(len(train_probe_ids), n_probe_k)]
            curve_milestones = (
                [0.25, 0.50, 0.75]
                if (not smoke_mode and bool(int(args.eval_curve)) and bool(val_probe_docs))
                else []
            )
            curve_next_i = 0
            val_curve = []
            fball_final = float(args.fball_final_scale)
            fball_s_prev = 1.0

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if m_max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, m_max_steps))
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                    step=step,
                    t_frac=t_frac_sched,
                    peak_lr=peak_lr,
                    warmup_steps=args.warmup_steps,
                    wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac,
                    anneal_start=args.anneal_start,
                    anneal_end=args.anneal_end,
                    anneal_min=anneal_min,
                    mom_cooldown=bool(args.mom_cooldown),
                    batch_mult=cur_batch_mult,
                    stage_steps=stage_steps,
                    crit_batch_exp=args.crit_batch_exp,
                    sde_ramp_steps=args.sde_ramp_steps,
                    wsd_shape=str(args.wsd_shape),
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio
                fball_s_cur = min(
                    fball_s_prev,
                    fball_lr_integral_scale(
                        t_frac_sched, str(args.wsd_shape), float(args.wsd_decay),
                        float(args.min_lr_frac), fball_final,
                    ),
                )
                fball_s_prev = fball_s_cur

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                    step_idx=step, fball_radius_scale=fball_s_cur,
                )

                go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (swa_every > 0 and step % swa_every == 0)
                    or (ema_every > 0 and step % ema_every == 0)
                    or (not go)
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (use_two_phase and (not phase_box["p2"]) and t_frac_sched >= float(args.phase2_frac) - 0.02)
                    or (m_max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 24.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total()) - member_clock0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t.item())
                    if step > last_sync_step:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot

                    # Zero-comm shard-local Dense Cooldown SWA + Dual-Horizon EMA + Extra WSD Anneal + Gap Probe
                    t_sync_frac = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                    if extra_stream is not None and not extra_stopped:
                        ex_s0 = float(args.extra_start_frac)
                        ex_sr = max(0.0, float(args.extra_ramp_frac))
                        ex_a0 = float(args.extra_anneal_start)
                        ex_a1 = max(ex_a0 + 1e-4, float(args.extra_anneal_end))
                        if t_sync_frac >= ex_a1:
                            extra_stream.set_prob(0.0)
                            extra_stream.stop()
                            extra_stopped = True
                            if rank == 0:
                                print(
                                    f"[extra {arm_name}] cooldown reached t={t_sync_frac:.3f} step={step} -> "
                                    f"100% /data/train ({extra_stream.stats_str()})",
                                    flush=True,
                                )
                        elif t_sync_frac < ex_s0:
                            extra_stream.set_prob(0.0)
                        elif ex_sr > 1e-6 and t_sync_frac < ex_s0 + ex_sr:
                            u_r = min(1.0, max(0.0, (t_sync_frac - ex_s0) / ex_sr))
                            extra_stream.set_prob(float(args.extra_p_max) * u_r)
                        elif t_sync_frac > ex_a0:
                            u_ex = min(1.0, max(0.0, (t_sync_frac - ex_a0) / (ex_a1 - ex_a0)))
                            p_ex = float(args.extra_p_max) * 0.5 * (1.0 + math.cos(math.pi * u_ex))
                            extra_stream.set_prob(p_ex)
                        else:
                            extra_stream.set_prob(float(args.extra_p_max))
                    if swa_every > 0 and (step % swa_every == 0) and t_sync_frac >= swa_start:
                        opt.update_swa(include_late=(t_sync_frac >= swa_late_start))
                    if ema_every > 0 and (step % ema_every == 0) and t_sync_frac >= ema_start:
                        pema_g = float(args.power_ema_gamma)
                        opt.update_ema(beta_fast=ema_bf, beta_slow=ema_bs, pema_gamma=pema_g)
                    if curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i] and val_probe_docs:
                        opt.sync_fp32_to_model()
                        model.mark_weights_dirty()
                        model.eval()
                        vbpb_c, vsyn_c, vcpy_c = _eval_static_val_bpb(model, val_probe_docs)
                        tbpb_c, tsyn_c, tcpy_c = (
                            _eval_static_val_bpb(model, train_probe_docs)
                            if train_probe_docs else (0.0, 0.0, 0.0)
                        )
                        model.train()
                        pt = {
                            "frac": round(float(t_sync_frac), 3),
                            "step": int(step),
                            "tokens_b": round(total_tokens / 1e9, 3),
                            "clock_s": round(elapsed_s, 1),
                            "train_res1_bpb": round(tbpb_c, 6),
                            "val_res1_bpb": round(vbpb_c, 6),
                            "gap_bpb": round(vbpb_c - tbpb_c, 6),
                            "val_syn_bpb": round(vsyn_c, 6),
                            "val_cpy_bpb": round(vcpy_c, 6),
                        }
                        val_curve.append(pt)
                        if rank == 0:
                            print(f"[gap_probe {arm_name}] {pt}", flush=True)
                        while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                            curve_next_i += 1
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - member_clock0)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    mr, hr, er = opt.norm_ratios()
                    print(
                        f"m{m_idx} step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}) "
                        f"wr=({mr:.3f},{hr:.3f},{er:.3f})",
                        flush=True,
                    )

                stop_wall = (m_max_steps == 0 and elapsed_s >= m_budget_s)
                if not go or stop_wall or (m_max_steps > 0 and step >= m_max_steps):
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    })
                    break

                t_frac_next = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                if use_two_phase and (not phase_box["p2"]) and t_frac_next >= float(args.phase2_frac):
                    if m_max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total()) - member_clock0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, m_budget_s)
                    if t_frac_next >= float(args.phase2_frac):
                        loader.stop()
                        phase_box["p2"] = True
                        epoch_cache.clear()
                        epoch_cache[(cur_T, 0)] = pack_fn(cur_T, 0)
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 2000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=0, start_frac=0.0,
                            extra_stream=extra_stream,
                            shifted_bos=bool(args.shifted_bos),
                            warm_args_from_frac=float(args.warm_args_from_frac),
                            win_copy_fix=bool(args.win_copy_fix),
                            canon_lut=tag_canon_lut,
                            right_crop_cat8=bool(args.right_crop_cat8),
                            purified_cat8=bool(args.purified_cat8),
                            trunc_hi_arr=trunc_hi_arr,
                        )
                        if rank == 0:
                            print(
                                f"[m{m_idx} phase1->phase2] t={elapsed_s:.2f}s step={step} frac={t_frac_next:.3f} "
                                f"(switching to eval-aligned resolved=1 primary sampler)",
                                flush=True,
                            )
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if m_max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total()) - member_clock0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, m_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(stage_steps)
                        if use_ddp:
                            cur_sync_t = torch.tensor([float(ep_next), float(frac_next)], dtype=torch.float64, device=device)
                            dist.broadcast(cur_sync_t, src=0)
                            ep_next = int(round(float(cur_sync_t[0].item())))
                            frac_next = float(cur_sync_t[1].item())
                        stg_dt = max(1e-6, elapsed_s - stage_start_s)
                        stage_log.append({
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "steps": stage_steps,
                            "end_s": round(elapsed_s, 2),
                            "step_s": round(stg_dt / max(1, stage_steps), 5),
                            "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                            "handoff": (int(ep_next), round(float(frac_next), 4)),
                        })
                        prev_T, prev_B = cur_T, cur_B
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        if (cur_T, cur_B) == (prev_T, prev_B):
                            if rank == 0:
                                print(
                                    f"[m{m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                    f"bm={cur_batch_mult:.2f} (seamless_reuse cursor ep={ep_next}, frac={frac_next:.3f})",
                                    flush=True,
                                )
                        else:
                            loader.stop()
                            if extra_stream is not None and not extra_stopped:
                                extra_stream.set_target_T(cur_T)
                            loader = StageLoader(
                                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                                start_ep=ep_next, start_frac=frac_next,
                                extra_stream=extra_stream,
                                shifted_bos=bool(args.shifted_bos),
                                warm_args_from_frac=float(args.warm_args_from_frac),
                                warm_args_only=int(args.warm_args_only),
                                win_copy_fix=bool(args.win_copy_fix),
                                canon_lut=tag_canon_lut,
                                right_crop_cat8=bool(args.right_crop_cat8),
                                purified_cat8=bool(args.purified_cat8),
                                trunc_hi_arr=trunc_hi_arr,
                            )
                            if rank == 0:
                                print(
                                    f"[m{m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                    f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                    flush=True,
                                )

            loader.stop()
            loader = None
            extra_stats_str = ""
            if extra_stream is not None:
                extra_stream.stop()
                extra_stats_str = extra_stream.stats_str()
                if rank == 0:
                    print(f"[extra {arm_name}] final stats: {extra_stats_str}", flush=True)
                extra_stream = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model.eval()
            row_nu_final = opt.sync_fp32_to_model()
            model.mark_weights_dirty()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

            # Capture final weight-norm ratios; keep shard-local SWA/EMA alive during fast holdout sweep
            try:
                final_wr = tuple(round(float(x), 4) for x in opt.norm_ratios())
            except Exception:
                final_wr = (1.0, 1.0, 1.0)
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Auto-gated Shard-Local Spherical Pareto SWA / Dual-EMA check + Final Memorization-Gap & Recovery BPB (#393a7cc)
            swa_n_tot = int(opt.swa_n)
            swa_late_n_tot = int(opt.swa_late_n)
            ema_n_tot = int(opt.ema_n)
            swa_info = {"enabled": False, "n_snaps": swa_n_tot, "ema_n": ema_n_tot, "winner": "final"}
            fast_swa_smoke = bool(smoke_mode or device.type != "cuda" or raw_budget_s < 300.0)
            val_sub = (
                val_doc_ids
                if (val_doc_ids and not fast_swa_smoke)
                else (val_probe_docs if val_probe_docs else (val_doc_ids[:8] if val_doc_ids else []))
            )
            tcal_docs = (val_doc_ids if (not smoke_mode) else val_doc_ids[:8]) if (args.fold_val_temp and val_doc_ids) else []
            want_tcal_fused = bool(tcal_docs) and (val_sub == tcal_docs)
            cand_tcal = {}
            best_name = "final"
            if val_sub:
                bpb_final, syn_final, cpy_final = _eval_static_val_bpb(model, val_sub, want_tcal=want_tcal_fused)
                rec_final = float(_eval_rec_last["rec_bpb"])
                nrec_final = float(_eval_rec_last["nonrec_bpb"])
                rec_bytes_val = float(_eval_rec_last["rec_bytes"])
                if want_tcal_fused and _eval_rec_last["tcal_sums"] is not None:
                    cand_tcal["final"] = _eval_rec_last["tcal_sums"].copy()
                tbpb_final, _, _ = (
                    _eval_static_val_bpb(model, train_probe_docs)
                    if (train_probe_docs and bool(args.eval_curve)) else (0.0, 0.0, 0.0)
                )

                cand_names = []
                if swa_n_tot >= 1:
                    cand_names.extend(["swa", "swa_sph", "swa_sph07", "swa_sph05", "blend_swa_final"])
                if swa_late_n_tot >= 1:
                    cand_names.extend(["swa_late", "swa_late_sph"])
                if ema_n_tot >= 1:
                    cand_names.extend(["ema_fast", "ema_slow_sph", "ema_slow_sph075"])
                if swa_n_tot >= 1 and ema_n_tot >= 1:
                    cand_names.append("blend_swa_ema_sph")

                cand_scores = {"final": bpb_final}
                cand_syn = {"final": syn_final}
                cand_cpy = {"final": cpy_final}
                cand_rec = {"final": rec_final}
                cand_nrec = {"final": nrec_final}
                best_bpb = bpb_final
                last_loaded = "final"
                for cname in cand_names:
                    if opt.sync_avg_to_model(cname):
                        last_loaded = cname
                        cbpb, csyn, ccpy = _eval_static_val_bpb(model, val_sub, want_tcal=want_tcal_fused)
                        cand_scores[cname] = cbpb
                        cand_syn[cname] = csyn
                        cand_cpy[cname] = ccpy
                        cand_rec[cname] = float(_eval_rec_last["rec_bpb"])
                        cand_nrec[cname] = float(_eval_rec_last["nonrec_bpb"])
                        if want_tcal_fused and _eval_rec_last["tcal_sums"] is not None:
                            cand_tcal[cname] = _eval_rec_last["tcal_sums"].copy()
                        if cbpb < best_bpb - 5e-5:
                            best_bpb = cbpb
                            best_name = cname

                if best_name != last_loaded:
                    if best_name == "final":
                        opt.restore_final_to_model()
                    else:
                        opt.sync_avg_to_model(best_name)
                model.mark_weights_dirty()

                tbpb_best = (
                    tbpb_final
                    if best_name == "final"
                    else (_eval_static_val_bpb(model, train_probe_docs)[0] if (train_probe_docs and bool(args.eval_curve)) else 0.0)
                )
                swa_info = {
                    "enabled": bool(best_name != "final"),
                    "winner": str(best_name),
                    "n_snaps": swa_n_tot,
                    "swa_late_n": swa_late_n_tot,
                    "ema_n": ema_n_tot,
                    "bpb_final": round(bpb_final, 6),
                    "bpb_best": round(best_bpb, 6),
                    "bpb_swa": round(cand_scores.get("swa", bpb_final), 6),
                    "gain": round(bpb_final - best_bpb, 6),
                    "val_syn_final": round(syn_final, 6),
                    "val_cpy_final": round(cpy_final, 6),
                    "val_syn_best": round(cand_syn.get(best_name, syn_final), 6),
                    "val_cpy_best": round(cand_cpy.get(best_name, cpy_final), 6),
                    "val_rec_final": round(rec_final, 6),
                    "val_nonrec_final": round(nrec_final, 6),
                    "val_rec_best": round(cand_rec.get(best_name, rec_final), 6),
                    "val_nonrec_best": round(cand_nrec.get(best_name, nrec_final), 6),
                    "val_rec_bytes": int(round(rec_bytes_val)),
                    "train_res1_final": round(tbpb_final, 6),
                    "gap_final": round(bpb_final - tbpb_final, 6),
                    "train_res1_best": round(tbpb_best, 6),
                    "gap_best": round(best_bpb - tbpb_best, 6),
                    "candidates": {k: round(v, 6) for k, v in cand_scores.items()},
                }
                if rank == 0:
                    c_str = " ".join(f"{k}={v:.5f}" for k, v in cand_scores.items())
                    print(
                        f"[swa/ema {arm_name}] snaps=(swa={swa_n_tot},late={swa_late_n_tot},ema={ema_n_tot}) "
                        f"{c_str} -> winner={best_name} (gain={bpb_final - best_bpb:+.5f})",
                        flush=True,
                    )
                    print(
                        f"[gap_final {arm_name}] raw=(tr={tbpb_final:.5f}, val={bpb_final:.5f}, gap={bpb_final - tbpb_final:+.5f}, "
                        f"syn={syn_final:.5f}, cpy={cpy_final:.5f}, rec={rec_final:.5f}, nonrec={nrec_final:.5f}) "
                        f"best({best_name})=(tr={tbpb_best:.5f}, val={best_bpb:.5f}, gap={best_bpb - tbpb_best:+.5f}, "
                        f"syn={cand_syn.get(best_name, syn_final):.5f}, cpy={cand_cpy.get(best_name, cpy_final):.5f}, "
                        f"rec={cand_rec.get(best_name, rec_final):.5f}, nonrec={cand_nrec.get(best_name, nrec_final):.5f})",
                        flush=True,
                    )
            opt.clear_avgs()
            del opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Compile-away DualSurface fold (bit-exact `diff = 0.0`, 0.000s eval cost, linear with SWA/EMA & 1/tau*)
            with torch.no_grad():
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                    model.surface_rows = None
                if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                    model.head_surface_rows = None
                model.mark_weights_dirty()

            if args.fold_val_temp and tcal_docs:
                swa_info["temp_cal"] = _fit_and_fold_val_temp(
                    model, tcal_docs, arm_name, pre_nll_sums=cand_tcal.get(best_name)
                )

            # Save pure-static member artifacts cleanly on rank 0
            if paired_mode:
                w_file = f"arm_{m_idx}.pt"
            else:
                w_file = "model.pt" if n_ens == 1 else f"model_{m_idx}.pt"
            save_err = [None]
            if rank == 0:
                try:
                    torch.save(model.state_dict(), os.path.join(args.out, w_file))
                except BaseException as exc:
                    traceback.print_exc()
                    save_err = [repr(exc)]
            if use_ddp:
                dist.broadcast_object_list(save_err, src=0)
            if save_err[0] is not None:
                raise RuntimeError(f"Rank-0 model save failed: {save_err[0]}")

            if loader is not None:
                loader.stop()
                loader = None
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            return {
                "idx": m_idx,
                "arm_name": arm_name,
                "model": mcfg,
                "weights_file": w_file,
                "summary": {
                    "arm_name": arm_name,
                    "reg": {
                        "emb_drop": m_emb_drop, "head_drop": m_head_drop, "h_drop": m_h_drop,
                        "mlp_drop": m_mlp_drop, "drop_path": m_drop_path, "drop_anneal_start": m_drop_anneal_start,
                        "muon_wd": m_muon_wd, "head_wd": m_head_wd, "emb_wd": m_emb_wd,
                    },
                    "norm_ratios": list(final_wr),
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "stages": stage_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "swa": swa_info,
                    "extra_stats": extra_stats_str,
                    "val_curve": val_curve,
                },
            }

        # Train 1 or 2 shared-tokenizer members sequentially
        member_results = []
        for spec in member_specs:
            member_results.append(train_one_member(spec))

        # Pure-static Ensemble Calibration (if K >= 2)
        ens_weights = [1.0 / n_ens] * n_ens
        ens_temps = [1.0] * n_ens
        ens_info = {"enabled": False}

        need_runner = (n_ens >= 2 and bool(val_doc_ids))
        if need_runner:
            if rank == 0:
                print(f"[post] loading pure-static runner for ens={n_ens} (wall={time.perf_counter()-t_wall0:.1f}s)...", flush=True)
            models_inf = []
            for mr in member_results:
                m_i = M.Inkling2Mini(mr["model"]).to(device)
                m_i.load_state_dict(torch.load(os.path.join(args.out, mr["weights_file"]), map_location=device))
                m_i.eval()
                models_inf.append(m_i)

            runner = M._M(
                models_inf[0], ctok, device, T_final,
                extra_models=models_inf[1:] if len(models_inf) > 1 else None,
                ens_weights=ens_weights,
                ens_temps=ens_temps,
            )

            ens_weights, ens_temps, ens_info = PS.calibrate_ensemble_weights(
                runner, ctok, toks, cats_mmap, offs, val_doc_ids,
                rank=rank, world=world, smoke_mode=smoke_mode,
            )
            runner.ens_weights = list(ens_weights)
            runner.ens_temps = list(ens_temps)

            del runner, models_inf
            if device.type == "cuda":
                torch.cuda.empty_cache()

        fin_err = [None]
        if rank == 0:
            try:
                paired_winner_info = None
                if paired_mode and len(member_results) >= 1:
                    def _arm_score(mr):
                        sw = mr["summary"].get("swa", {})
                        v = float(sw.get("bpb_best", 99.0))
                        return v if (math.isfinite(v) and v > 0.0) else 99.0

                    best_mr = min(member_results, key=_arm_score)
                    best_src = os.path.join(args.out, best_mr["weights_file"])
                    dst_model = os.path.join(args.out, "model.pt")
                    if os.path.isfile(best_src):
                        os.replace(best_src, dst_model)
                    for mr in member_results:
                        p_rm = os.path.join(args.out, mr["weights_file"])
                        if p_rm != dst_model and os.path.isfile(p_rm):
                            try:
                                os.remove(p_rm)
                            except OSError:
                                pass
                    best_mr["weights_file"] = "model.pt"
                    m0 = best_mr
                    paired_winner_info = {
                        "suite": paired_suite,
                        "winner_arm": best_mr["arm_name"],
                        "winner_idx": int(best_mr["idx"]),
                        "winner_val_bpb": round(_arm_score(best_mr), 6),
                    }
                    print("\n=== [PAIRED_SUMMARY] Group B Controlled Multi-Epoch Arms ===", flush=True)
                    print(
                        f"{'arm':<18} {'steps':>6} {'toksB':>6} {'raw_tr':>8} {'raw_val':>8} {'raw_gap':>8} "
                        f"{'best_cand':<13} {'best_tr':>8} {'best_val':>8} {'best_gap':>8} {'wr(m,h,e)':<22}",
                        flush=True,
                    )
                    for mr in member_results:
                        sm = mr["summary"]
                        sw = sm.get("swa", {})
                        wr = sm.get("norm_ratios", [1.0, 1.0, 1.0])
                        mark = "*" if mr["idx"] == best_mr["idx"] else " "
                        print(
                            f"{mark}{mr['arm_name']:<17} {sm['steps']:>6d} {sm['total_tokens']/1e9:>6.3f} "
                            f"{sw.get('train_res1_final', 0.0):>8.5f} {sw.get('bpb_final', 99.0):>8.5f} {sw.get('gap_final', 0.0):>+8.5f} "
                            f"{str(sw.get('winner', 'final')):<13} {sw.get('train_res1_best', 0.0):>8.5f} {sw.get('bpb_best', 99.0):>8.5f} "
                            f"{sw.get('gap_best', 0.0):>+8.5f} ({wr[0]:.3f},{wr[1]:.3f},{wr[2]:.3f})",
                            flush=True,
                        )
                    print(f"=== [PAIRED_WINNER] exported {best_mr['arm_name']} -> model.pt (val_res1={_arm_score(best_mr):.5f}) ===\n", flush=True)
                    with open(os.path.join(args.out, "paired_summary.json"), "w", encoding="utf-8") as pf:
                        json.dump({"winner": paired_winner_info, "arms": [mr["summary"] for mr in member_results]}, pf, indent=2)
                else:
                    m0 = member_results[0]
                cfg_out = {
                    "model": m0["model"],
                    "tokenizer_path": tok_src_path,
                    "paired_winner": paired_winner_info,
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "tok_fit_s": round(t_tok_fit, 2),
                        "retok_s": round(retok_stats["retok_s"], 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "triton_trunk": bool(M._InklingTritonAttn is not None),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "members": [mr["summary"] for mr in member_results],
                        "ensemble_cal": ens_info,
                    },
                }
                if n_ens >= 2:
                    cfg_out["ensemble"] = {
                        "weights": [float(w) for w in ens_weights],
                        "temps": [float(t) for t in ens_temps],
                        "members": [
                            {
                                "model": mr["model"],
                                "weights_file": mr["weights_file"],
                            }
                            for mr in member_results
                        ],
                    }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                tot_steps = sum(mr["summary"]["steps"] for mr in member_results)
                tot_toks = sum(mr["summary"]["total_tokens"] for mr in member_results)
                print(
                    f"[done] ensemble={n_ens} total_steps={tot_steps} total_toks={tot_toks/1e9:.3f}B "
                    f"wall={time.perf_counter()-t_wall0:.1f}s ens={ens_info}",
                    flush=True,
                )
            except BaseException as exc:
                traceback.print_exc()
                fin_err = [repr(exc)]
        if use_ddp:
            dist.broadcast_object_list(fin_err, src=0)
        if fin_err[0] is not None:
            raise RuntimeError(f"Rank-0 finalization failed: {fin_err[0]}")
        _run_ok = True
    finally:
        if async_prep_proc is not None:
            try:
                async_prep_proc.kill()
                async_prep_proc.wait(timeout=2.0)
            except Exception:
                pass
        if tok_fitter is not None:
            tok_fitter.cleanup()
        if loader is not None:
            loader.stop()
        if device.type == "cuda":
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--_fit_tok_worker":
        raise SystemExit(_run_fit_tok_worker(sys.argv[2]))
    if len(sys.argv) == 3 and sys.argv[1] == "--_cpu_prep_worker":
        raise SystemExit(_run_cpu_prep_worker(sys.argv[2]))
    _run_main()


if __name__ == "__main__":
    main()
