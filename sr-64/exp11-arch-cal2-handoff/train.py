"""Group [C] HYBRID-W Depth+Width Diverse Pure-Static `MHGAU` K=3 (`sr-64/exp10_breakthrough`):
Auto-switched by `budget.json` (`--ensemble_mode auto`):
1. `budget_seconds <= 5400` (`60m` -> `single`):
   - Deep-24L `MHGAU` `24L x 1024D mlp=2560 16Q/16KV` (`470.1M` params, `0%` ZeRO-1 Muon pad, `HydraOut234 65K`).
2. `budget_seconds > 5400` (`6h` Group C flagship -> `hetero_k3`, `1,330.6M` physical params, `0%` Muon pad on all 3):
   - `m0` (`0.36`, Deep-24L): `24L x 1024D mlp=2560 16Q/16KV` (`470.1M`, `rope=1e6`, `holo=(0.28,0.58,0.86)`, `hydra=65536`, `mix=0.60`, `comp_k3 m0`)
   - `m1` (`0.35`, Wide-16L): `16L x 1280D mlp=3072 20Q/20KV` (`495.3M`, `rope=5e5`, `holo=(0.35,0.65,0.82)`, `hydra=65440`, `mix=0.65`, `comp_k3 m1`)
   - `m2` (`0.29`, Agile-16L): `16L x 1024D mlp=3072 16Q/16KV` (`365.2M`, `rope=7.5e5`, `holo=(0.42,0.70,0.90)`, `hydra=65344`, `mix=0.65`, `comp_k3 m2`)
Shared Custom `V=32,768` `IsoHomoCopyTikTok + SystemBodyMacro` + `DualSurface` + `RowEq-AdamH(wd_emb=0.01)` + `HydraOut234-4x (65K x 128)`
+ `ArgsOnly-LSE0 HeadMarginal(mass=12.0)` + `z_loss=2e-4` + `Unbiased-MTP` + `L3_lin55 Linear WSD (wsd=0.55, min_lr=0.015)`
+ Post-Extra `Sphere-SWA` & Dual-Profile Re-Originated `Power-EMA (3.60, 1.94)` + §1.2 General `comp_k3` Full-Weight Extra
+ Leak-Free OOS-Gated `(weights, inv_taus, beta_geo)` Hybrid Linear/PoE Calibration
(`0` external retrieval, `0` TTA, `dev_access=0`, `0` hardcoded subset names, strictly causal stateless evaluation).
"""
import os
import tempfile

# Cause N2 Compliance Fix: unconditionally force per-job/PID/rank /tmp TMPDIR & JIT caches BEFORE `import torch` / `triton`
# Prevents fuse-overlayfs PermissionError on Inductor cpp_builder and cross-rank Triton cache lock races.
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_tag = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{os.getpid()}"
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{_jit_tag}_r{_local_rank_env}"
_tmp_dir = f"{_jit_root}/tmp"
os.makedirs(_tmp_dir, exist_ok=True)
os.environ["TMPDIR"] = _tmp_dir
tempfile.tempdir = _tmp_dir
for _k_jit, _sub_jit in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
):
    _p_jit = f"{_jit_root}/{_sub_jit}"
    os.makedirs(_p_jit, exist_ok=True)
    os.environ[_k_jit] = _p_jit
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import gc
import glob
import hashlib
import heapq
import json
import math
import multiprocessing
import queue
import re
import shutil
import subprocess
import sys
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
from atomic_tagger import AtomicThinkMixin
from bpe_buffer import worker_encoder
import cuda_kernels as CK
import extra_stream as ES
import inkling_arch as INK
import lexical as LEX
import model as M
import optim_zero1 as OZ
from source_bytes import PackedBytes
from work_split import token_bounds

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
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
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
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
    ap.add_argument("--use_mhgau_hydra_out", type=int, default=1)
    ap.add_argument("--mhgau_hydra_rows", type=int, default=131072)
    ap.add_argument("--mhgau_hydra_dim", type=int, default=128)
    ap.add_argument("--mhgau_hydra_4gram", type=int, default=1)
    ap.add_argument("--mhgau_hydra_crt_k", type=int, default=4)
    ap.add_argument("--mhgau_hydra_gate_init", type=float, default=0.25)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + 1-sqrt Clock-WSD + FBall + Cooldown-b2 + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=-1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--lr_shape", type=str, default="linear")
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--cd_b2_max", type=float, default=0.990)
    ap.add_argument("--cd_b2_start", type=float, default=0.76)
    ap.add_argument("--fball_final_scale", type=float, default=1.0)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + Train-Only SystemBodyMacro
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3600)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=64.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--macro_tok", type=int, default=1)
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
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Fused Z-Loss + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--z_loss", type=float, default=2e-4)
    # Zero-Idle Per-Rank Tiered-R0/R1 + Runtime-Auto-Curated Complementary-K3 Extra WSD Streamer (`0.000s` stall)
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_dir", type=str, default="")
    ap.add_argument("--extra_sources", type=str, default="")
    ap.add_argument("--extra_mix_prob", type=float, default=0.62)
    ap.add_argument("--extra_r01_frac", type=float, default=0.70)
    ap.add_argument("--extra_decay_start", type=float, default=0.56)
    ap.add_argument("--extra_decay_end", type=float, default=0.76)
    ap.add_argument("--extra_args_scale", type=float, default=1.00)
    ap.add_argument("--extra_role_scale", type=float, default=1.00)
    ap.add_argument("--extra_ctx_scale", type=float, default=1.00)
    ap.add_argument("--extra_q_cap", type=int, default=24)
    # Single-Pass OOS-Gated Folded Temperature & Hybrid Linear/PoE Ensemble Calibration (`0.000s` eval overhead)
    ap.add_argument("--oos_temp_cal", type=int, default=1)
    # HYBRID-W 0%-Muon-Pad Depth+Width Diverse MHGAU K=3 (`24Lx1024x2560` + `16Lx1280x3072` + `16Lx1024x3072`) + Controls
    ap.add_argument(
        "--ensemble_mode",
        type=str,
        default="auto",
        choices=("auto", "tri_k3", "cross_k3", "hetero_k3", "hetero_k2", "single_inkling_unloop", "single_inkling", "single"),
    )
    ap.add_argument("--m0_frac", type=float, default=0.36)
    ap.add_argument("--m0_lr_mult", type=float, default=1.00)
    ap.add_argument("--m0_layers", type=int, default=24)
    ap.add_argument("--m0_hidden", type=int, default=1024)
    ap.add_argument("--m0_mlp_dim", type=int, default=2560)
    ap.add_argument("--m0_heads", type=int, default=16)
    ap.add_argument("--m0_kv_heads", type=int, default=16)
    ap.add_argument("--m0_rope_theta", type=float, default=1000000.0)
    ap.add_argument("--m0_holo_gammas", type=str, default="0.28,0.58,0.86")
    ap.add_argument("--m0_window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--m0_extra_family", type=str, default="comp_k3")
    ap.add_argument("--m0_extra_mix_prob", type=float, default=0.60)
    ap.add_argument("--m0_extra_sources", type=str, default="")
    ap.add_argument("--m1_frac", type=float, default=0.35)
    ap.add_argument("--m1_lr_mult", type=float, default=1.00)
    ap.add_argument("--m1_layers", type=int, default=16)
    ap.add_argument("--m1_hidden", type=int, default=1280)
    ap.add_argument("--m1_mlp_dim", type=int, default=3072)
    ap.add_argument("--m1_heads", type=int, default=20)
    ap.add_argument("--m1_kv_heads", type=int, default=20)
    ap.add_argument("--m1_rope_theta", type=float, default=500000.0)
    ap.add_argument("--m1_holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--m1_window_schedule", type=str, default="2048,4096,8192,-1")
    ap.add_argument("--m1_extra_family", type=str, default="comp_k3")
    ap.add_argument("--m1_extra_mix_prob", type=float, default=0.65)
    ap.add_argument("--m1_extra_sources", type=str, default="")
    ap.add_argument("--m2_frac", type=float, default=0.29)
    ap.add_argument("--m2_lr_mult", type=float, default=1.00)
    ap.add_argument("--m2_layers", type=int, default=16)
    ap.add_argument("--m2_hidden", type=int, default=1024)
    ap.add_argument("--m2_mlp_dim", type=int, default=3072)
    ap.add_argument("--m2_heads", type=int, default=16)
    ap.add_argument("--m2_kv_heads", type=int, default=16)
    ap.add_argument("--m2_rope_theta", type=float, default=750000.0)
    ap.add_argument("--m2_holo_gammas", type=str, default="0.42,0.70,0.90")
    ap.add_argument("--m2_window_schedule", type=str, default="512,2048,4096,8192,-1")
    ap.add_argument("--m2_extra_family", type=str, default="comp_k3")
    ap.add_argument("--m2_extra_mix_prob", type=float, default=0.65)
    ap.add_argument("--m2_extra_sources", type=str, default="")
    # 8-Kernel SM90 Deep 1-Pass Inkling 2 Mini Controls (`24L x 1024D inter=2816 16Q/4KV 5:1 block=6, 0% pad, NB<=10`)
    ap.add_argument("--ink_frac", type=float, default=0.33)
    ap.add_argument("--ink_lr_mult", type=float, default=0.92)
    ap.add_argument("--ink_layers", type=int, default=24)
    ap.add_argument("--ink_hidden", type=int, default=1024)
    ap.add_argument("--ink_inter", type=int, default=2816)
    ap.add_argument("--ink_heads", type=int, default=16)
    ap.add_argument("--ink_kv_heads", type=int, default=4)
    ap.add_argument("--ink_sliding_window", type=int, default=1024)
    ap.add_argument("--ink_d_rel", type=int, default=16)
    ap.add_argument("--ink_rel_extent", type=int, default=1024)
    ap.add_argument("--ink_full_every", type=int, default=6)
    ap.add_argument("--ink_loop_start", type=int, default=0)
    ap.add_argument("--ink_loop_end", type=int, default=24)
    ap.add_argument("--ink_loop_passes", type=int, default=1)
    ap.add_argument("--ink_ar_block", type=int, default=6)
    ap.add_argument("--ink_gate_rank", type=int, default=32)
    ap.add_argument("--ink_ckpt_loop", type=int, default=1)
    ap.add_argument("--ink_sublayer_scale", type=int, default=1)
    ap.add_argument("--ink_attn_scale", type=float, default=2.0)
    ap.add_argument("--ink_mlp_scale", type=float, default=0.5)
    ap.add_argument("--ink_k_rmsnorm", type=int, default=0)
    ap.add_argument("--ink_use_smear", type=int, default=1)
    ap.add_argument("--ink_canon_d", type=int, default=1)
    ap.add_argument("--ink_canon_q", type=int, default=0)
    ap.add_argument("--ink_canon_qd", type=int, default=0)
    ap.add_argument("--ink_q_canon_only", type=int, default=0)
    ap.add_argument("--ink_boundary_msar", type=int, default=1)
    ap.add_argument("--ink_x0_mlp", type=int, default=0)
    ap.add_argument("--ink_hydra_mem", type=int, default=0)
    ap.add_argument("--ink_hydra_fixed", type=int, default=1)
    ap.add_argument("--ink_hydra_out_gate", type=int, default=0)
    ap.add_argument("--ink_hydra_out", type=int, default=1)
    ap.add_argument("--ink_hydra_out_rows", type=int, default=131072)
    ap.add_argument("--ink_hydra_out_dim", type=int, default=96)
    ap.add_argument("--ink_hydra_out_4gram", type=int, default=1)
    ap.add_argument("--ink_hydra_out_crt_k", type=int, default=4)
    ap.add_argument("--ink_hydra_out_gate_init", type=float, default=0.25)
    ap.add_argument("--ink_hydra_rows", type=int, default=4096)
    ap.add_argument("--ink_hydra_dim", type=int, default=160)
    ap.add_argument("--ink_quiet_msg_gate", type=int, default=1)
    ap.add_argument("--ink_indep_head", type=int, default=1)
    # 8-Kernel SM90 Wide Unlooped Inkling 2 Mini Controls (`16L x 1280D inter=3840 20Q/4KV 3:1 block=4, 0% pad, unckpt <35GiB`)
    ap.add_argument("--ink_unloop_frac", type=float, default=0.34)
    ap.add_argument("--ink_unloop_lr_mult", type=float, default=0.88)
    ap.add_argument("--ink_unloop_layers", type=int, default=16)
    ap.add_argument("--ink_unloop_hidden", type=int, default=1280)
    ap.add_argument("--ink_unloop_inter", type=int, default=3840)
    ap.add_argument("--ink_unloop_heads", type=int, default=20)
    ap.add_argument("--ink_unloop_kv_heads", type=int, default=4)
    ap.add_argument("--ink_unloop_full_every", type=int, default=4)
    ap.add_argument("--ink_unloop_ar_block", type=int, default=4)
    ap.add_argument("--ink_unloop_passes", type=int, default=1)
    # Group [B]/[C] Zero-Eval-Cost Anti-Memorization & Post-Equilibration Averaging (`0.000s` inference overhead)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_mass", type=float, default=12.0)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--wd_emb", type=float, default=0.01)
    ap.add_argument("--head_dropout", type=float, default=0.0)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--swa_every", type=int, default=12)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_gamma", type=float, default=3.60)
    ap.add_argument("--pema_gammas", type=str, default="3.60,1.94")
    ap.add_argument("--pema_start", type=float, default=0.77)
    ap.add_argument("--pema_every", type=int, default=20)
    ap.add_argument("--val_docs", type=int, default=48)
    ap.add_argument("--aux_cal_docs", type=int, default=48)
    ap.add_argument("--use_2d_lp", type=int, default=1)
    ap.add_argument("--use_id_inv_tau", type=int, default=1)
    ap.add_argument("--use_readout_cal2", type=int, default=1)
    ap.add_argument("--id_inv_tau_big_buckets", type=int, default=16381)
    ap.add_argument("--cal_rcap", type=float, default=2.0)
    ap.add_argument("--use_ctx_ens_w", type=int, default=1)
    ap.add_argument("--use_post_ens_cal", type=int, default=1)
    ap.add_argument("--seen_eval_docs", type=int, default=0)
    ap.add_argument("--eval_milestones", type=str, default="")
    ap.add_argument("--target_train_wall", type=float, default=-1.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, re, shutil, subprocess, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen([gz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(4194304)
                if not buf:
                    break
                yield buf
            rc = p.wait()
            if rc == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip") as s:
            while True:
                buf = s.read(4194304)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with open(file_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            buf = fp.read(4194304)
            if not buf:
                tail = dec.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = dec.decompress(buf)
                if out:
                    yield out
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    buf = b""

first_line = bytearray()
for u in iter_chunks(path):
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

if not first_line:
    sys.exit(2)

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
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    rows.append(f"{rv}\t{rk}\t{ik}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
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
    for chunk in iter_chunks(path):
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
                rows.append(f"{rvi}\t{rk}\t{ik}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""

class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 110.0):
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

    def try_join(self, max_wait_s: float = 0.0, force_kill: bool = False):
        if self._proc is None:
            return self.result, self.elapsed_s, self.error
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                self._proc.wait()
                self._proc = None
                self.error = f"timeout>{self.timeout_s:.0f}s"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            self._proc = None
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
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
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts)
            self.elapsed_s = time.perf_counter() - self._t0
            self.cleanup_tmp()
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = str(exc)
            self.cleanup_tmp()
            return None, time.perf_counter() - self._t0, self.error

    def join(self):
        rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
        return self.try_join(max_wait_s=rem, force_kill=True)

    def cleanup_tmp(self):
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass
            self._tmp_path = None

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        self.cleanup_tmp()


# ----------------------------------------------------------------------- runtime-adaptive CopyTikTok fitting & retok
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
        self.packed = PackedBytes(pb)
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
        return self.packed.text(toks[lo:hi]), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip intrinsic repository name strictly after the system header (`path:<repo>` or `""`)."""
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return ""
    return f"path:{c.most_common(1)[0][0]}"


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    if user_start <= 0:
        eot_pos = s.find("<|eot_id|>")
        if 0 <= eot_pos < 16384:
            user_start = eot_pos + 10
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
    macro_tok: int = 1,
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
    for k_i, idx in enumerate(cand_idxs):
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
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = _extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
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

    # Train-only lossless SystemBodyMacro discovery (`sr-53/system-body-token@d0609844`, auto/171 -0.00261)
    # Run BEFORE BPE chunk extraction so recurring `/data/train` system prompt bodies are compressed to
    # 1 token each and stripped from BPE merges (`extra_stream.normalize_extra_text` maps extra sessions
    # onto the exact same primary modal system body for 100% 1-token compression).
    bodies = []
    if int(macro_tok) >= 1 and src_dec.eot_id is not None and len(cand_idxs) > 0:
        sys_counts = collections.Counter()
        for idx in cand_idxs[:min(128, len(cand_idxs))]:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
        bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        for body in bodies:
            if body in sc:
                sc = sc.replace(body, "\n")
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

    sys_body_map = {}
    for body in bodies:
        sys_body_map[body] = nxt
        nxt += 1

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=sys_body_map,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    verify_samples = list(texts[:min(8, len(texts))])
    if bodies:
        verify_samples.append(f"<|begin_of_text|>{M.SYSTEM_HEADER}{bodies[0]}<|eot_id|>hello")
    for s in verify_samples:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        try:
            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
                cal_mb_s = 0.0
            else:
                cal_n = min(n_total, 24)
                cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
                cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
                cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
                tc0 = time.perf_counter()
                ctok.encode_batch(cal_texts, num_threads=threads_per_rank)
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))
            est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = ["ok", tmp_dir, int(n_use), float(cal_mb_s), ""]
        except Exception as exc:
            traceback.print_exc()
            meta = ["failed", None, 0, 0.0, f"{type(exc).__name__}: {exc}"]
    else:
        meta = [None, None, 0, 0.0, ""]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[0] != "ok":
        raise RuntimeError(f"rank-0 build_tok_memmap setup failed: {meta[4]}")
    tmp_dir, n_use, cal_mb_s = meta[1], int(meta[2]), float(meta[3])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )

    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    with open(shard_path, "wb") as f_sh:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos:pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                parts.append(arr)
                my_lens.append(n_i)
            if parts:
                f_sh.write(np.concatenate(parts).tobytes())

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
    if shard_toks[rank] > 0:
        fd_out = os.open(merged_path, os.O_WRONLY)
        try:
            with open(shard_path, "rb") as f_in:
                cur_off = byte_off
                while True:
                    buf = f_in.read(16 << 20)
                    if not buf:
                        break
                    os.pwrite(fd_out, buf, cur_off)
                    cur_off += len(buf)
        finally:
            os.close(fd_out)
    try:
        os.unlink(shard_path)
    except OSError:
        pass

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


# --------- exact 9-category escape-aware prequential + hindsight copy-source tagger (`merged_cats.u8`)
class _BaseToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices.

    Categories (`0..8`):
      0: `tool_dead`  (<tool_response> tokens never reused in later tool_args)
      1: `sys`        (system header/prompt)
      2: `user`       (user prompt)
      3: `think_dead` (<think> tokens never reused in later tool_args)
      4: `reply`      (assistant natural-language reply outside <think>/<tool_call>)
      5: `tc_shell`   (<tool_call> JSON envelope outside arguments payload)
      6: `args_synth` (novel tool_args token whose 2-gram was NOT seen earlier raw or RFC-8259-escaped)
      7: `args_copy`  (copied tool_args token whose 2-gram WAS seen earlier raw or RFC-8259-escaped)
      8: `copy_src`   (<tool_response> or <think> antecedent token matched by a strictly later tool_args 2-gram)
    """

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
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
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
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
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[:len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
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

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        # Collision-free transducer-canonicalized prequential split (6 vs 7) + hindsight copy-source tag (8):
        # `canon_lut` maps single/double-escaped JSON tokens -> raw AND `cat -n` gutters (`\n    43\t`) -> `\n`,
        # matching `<tool_args>` lines copied from `cat -n` `<tool_response>` outputs in ONE exact `searchsorted` pass.
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


class ToolArgsTokenTagger(AtomicThinkMixin, _BaseToolArgsTokenTagger):
    pass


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
        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            buf_parts = []
            buf_start = int(offs[d0, 0])
            buf_bytes = 0
            for s_idx in range(d0, d1):
                slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                L = shi - slo
                if L <= 0:
                    continue
                has_eos = int(toks[shi - 1]) == eos_id
                ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, L)
                buf_parts.append(c_arr)
                buf_bytes += L
                if buf_bytes >= (8 << 20):
                    raw_b = np.concatenate(buf_parts).tobytes()
                    os.pwrite(fd_out, raw_b, buf_start)
                    buf_start += len(raw_b)
                    buf_parts.clear()
                    buf_bytes = 0
            if buf_parts:
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
        finally:
            os.close(fd_out)

    if use_ddp:
        dist.barrier()
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    return cats_mmap, round(time.perf_counter() - t0, 2)


def load_source_tokens(split_dir: str):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    return toks, off


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    """9-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(9, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=9)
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


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        singletons = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
    else:
        singletons = []

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in set(singletons)]
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in set(singletons)]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    return sorted(int(x) for x in singletons[:k_holdout])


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
):
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta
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

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Fix `/ mean_q[repo_ids]` inversion bug (#0c937d7): do NOT cancel `res0_rel` on res0-only repos!
    score = repo_w[repo_ids] * q_raw
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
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

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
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
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                rest_grp = grp[1:]
            else:
                rest_grp = grp
            if rest_grp:
                u0 = float(rng.random())
                r_idxs = np.asarray(rest_grp, dtype=np.int64)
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


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    full_bins = []
    short_segs = []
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
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = prev - lo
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

    pad_2048_area = _seg_area(2048)
    costs = np.empty(len(bins), dtype=np.float64)
    for i, segs in enumerate(bins):
        used = 0
        area = 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            n_full = rem // 2048
            r_last = rem % 2048
            area += n_full * pad_2048_area + (_seg_area(r_last) if r_last > 0 else 0.0)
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
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp: bool = True,
    orphan_prefix: int = 4096,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` with rotated-prefix orphan-copy damping (`cat=9`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            if orphan_damp and sf > 0 and orphan_prefix > sf:
                c_seg = np.array(cats_mmap[a_lo + sf:a_hi], dtype=np.uint8, copy=True)
                damp_end = min(len(c_seg), orphan_prefix - sf)
                if damp_end > 0:
                    pre = c_seg[:damp_end]
                    pre[pre == 7] = 9
                cats[pos + sf:pos + L] = c_seg
            else:
                cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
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
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        extra_pool=None,
        extra_prob_fn=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.extra_pool = extra_pool
        self.extra_prob_fn = extra_prob_fn
        self._extra_rng = np.random.default_rng((int(data_seed), int(rank), 777123))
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

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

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

    def cursor_state(self, steps_consumed: int):
        """Computes exact `(cur_ep, ep_frac)` after `steps_consumed` steps from initial cursor."""
        ep = self._init_ep
        pos = self._init_ep_step
        rem = int(steps_consumed)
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
            self._thr.join(timeout=2.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        prim_step = self.ep_step
        prim_j = 0
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        try:
            self._load_epoch(ep)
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

                p_ext = float(self.extra_prob_fn()) if (self.extra_pool is not None and self.extra_prob_fn is not None) else 0.0
                for j in range(self.bl):
                    win_ext = None
                    if p_ext > 0.0 and float(self._extra_rng.random()) < p_ext:
                        win_ext = self.extra_pool.pop_window_nowait(
                            T, orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix
                        )
                    if win_ext is not None:
                        ids_1d, cats_1d, elig_1d = win_ext
                    else:
                        if prim_step >= self.n_ep_steps:
                            ep += 1
                            prim_step = 0
                            prim_j = 0
                            self._load_epoch(ep)
                        b_idx = int(self._perm[prim_step * self.B + self.lo + prim_j])
                        prim_j += 1
                        if prim_j >= self.bl:
                            prim_j = 0
                            prim_step += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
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

                item = (slot_idx, cu_len, mx)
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
        slot_idx, cu_len, mx = item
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




# --------------------- Clock-Fraction WSD Schedule + Multi-Horizon MTP Adapter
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


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling + FBall Contraction
def fball_lr_integral_scale(
    t_frac: float,
    lr_shape: str = "linear",
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    final_scale: float = 0.90,
) -> float:
    """Closed-form WSD LR-integral Frobenius-ball contraction schedule (`sr-42/auto/256`)."""
    fs = float(final_scale)
    if fs >= 0.999999:
        return 1.0
    t = max(0.0, min(1.0, float(t_frac)))
    d = max(1e-6, min(1.0, float(wsd_decay)))
    s0 = max(0.0, 1.0 - d)
    m = max(0.0, min(1.0, float(min_lr_frac)))
    shape = str(lr_shape or "linear").strip().lower()

    def _int_at(x: float) -> float:
        if x <= s0:
            return x
        u = min(1.0, max(0.0, (x - s0) / d))
        if shape == "1m_sqrt":
            return s0 + d * (u - (2.0 / 3.0) * (1.0 - m) * (u ** 1.5))
        return s0 + d * (u - 0.5 * (1.0 - m) * (u * u))

    tot = max(1e-8, _int_at(1.0))
    frac = min(1.0, max(0.0, _int_at(t) / tot))
    return 1.0 - (1.0 - fs) * frac


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    lr_shape: str = "linear",
    anneal_start: float = 0.68,
    anneal_min: float = 0.20,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
):
    """Continuous clock-fraction WSD (`linear` or `1m_sqrt`) + smooth SDE critical-batch compensation
    + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if str(lr_shape or "linear").strip().lower() == "1m_sqrt":
            wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * math.sqrt(cd_prog))
        else:
            wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac


def pick_seen_eval_docs(
    offs: np.ndarray,
    p_inc: np.ndarray,
    train_excl_set: set,
    k_seen: int,
    seed: int,
    T: int,
) -> list:
    """Deterministic length-stratified subset of active training sessions (`seen_train` probe for memorization gap)."""
    if k_seen <= 0 or len(offs) == 0:
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_len = min(2048, max(64, T // 8))
    cands = [
        d for d in range(len(offs))
        if (d not in train_excl_set) and (float(p_inc[d]) > 0.0) and (int(lens[d]) >= min_len)
    ]
    if len(cands) < k_seen:
        cands = [d for d in range(len(offs)) if (d not in train_excl_set) and (int(lens[d]) >= 16)]
    if not cands:
        return []
    cands.sort(key=lambda d: (int(lens[d]), d))
    if len(cands) <= k_seen:
        return cands
    rng = np.random.default_rng((int(seed), 4242))
    order = np.linspace(0, len(cands) - 1, k_seen, dtype=np.int64)
    chosen = sorted({int(cands[int(idx)]) for idx in order})
    if len(chosen) < k_seen:
        rem = [d for d in cands if d not in set(chosen)]
        rng.shuffle(rem)
        chosen.extend(rem[: k_seen - len(chosen)])
        chosen.sort()
    return chosen[:k_seen]


def _enum_doc_windows(docs_list, offs, toks, eos_id: int, T: int):
    """Pre-enumerate `(d_ord, doc, slo, lo, prev_hi, hi)` windows across `docs_list` so DDP ranks
    shard by window (`wins[rank::world]`) rather than document, eliminating multi-window outlier-doc
    rank stragglers across `dist.all_reduce` while preserving document-level `is_fit = ((d_ord % 2) == 0)`.
    """
    S = max(1, T // 2)
    wins = []
    for d_ord, doc in enumerate(docs_list):
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            wins.append((d_ord, int(doc), slo, lo, prev_hi, hi))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    return wins


def _eval_window_hidden(
    model,
    ids_1d: torch.Tensor,
    eos_id: int,
    eot_id: int,
    rope=None,
    bf16_layer_views=None,
    w_ve_all_leaf=None,
) -> torch.Tensor:
    if model.c.get("arch") == "inkling2":
        cu, mx = INK.doc_boundaries(ids_1d[None], eos_id=eos_id)
        return model.hidden(ids_1d, cu, mx)
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids_1d[None], eos_id)
    sl = (~dk) | (ids_1d == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
    return model.hidden(
        ids_1d,
        rope[0][pos],
        rope[1][pos],
        dk,
        cu,
        len(ids_1d),
        log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
        sink_local=sl,
        bf16_layer_views=bf16_layer_views,
        w_ve_all_leaf=w_ve_all_leaf,
    )


def compute_head_marginal_bias(
    toks, cats_mmap, offs: np.ndarray, holdout_set: set, vocab: int,
    mass: float, rank: int, world: int, device: torch.device,
) -> torch.Tensor:
    """Scale-invariant `<tool_args>` (`cat in {6, 7}`) empirical log-unigram prior on non-holdout `/data/train`.

    Uses `alpha = (mass * V) / tot_a` -> `log(cnt * alpha + 1.0) - mean` (Menon et al. ICLR 2021;
    verified `-0.161 BPB` `48/48` unseen repos in `#f77b0b3` and `23/24` in `#5b57fda`), invariant to
    corpus size so unseen/rare tokens never collapse at full-corpus scale. Strictly train-only.
    """
    counts = np.zeros(int(vocab), dtype=np.int64)
    n_docs = len(offs)
    w = max(1, int(world))
    for doc_i in range(int(rank), n_docs, w):
        if doc_i in holdout_set:
            continue
        lo, hi = int(offs[doc_i, 0]), int(offs[doc_i, 1])
        if hi <= lo:
            continue
        c_sl = cats_mmap[lo:hi]
        m_a = (c_sl == 6) | (c_sl == 7)
        if np.any(m_a):
            counts += np.bincount(toks[lo:hi][m_a], minlength=int(vocab))
    t_cnt = torch.from_numpy(counts).to(device=device, dtype=torch.int64)
    if w > 1 and dist.is_initialized():
        dist.all_reduce(t_cnt, op=dist.ReduceOp.SUM)
    cnt_f = t_cnt.to(torch.float64)
    tot_a = float(cnt_f.sum().item())
    if tot_a <= 0.0:
        return torch.zeros(int(vocab), dtype=torch.float32, device=device)
    alpha = (max(0.1, float(mass)) * float(vocab)) / tot_a
    lp = torch.log(cnt_f * alpha + 1.0)
    lp = lp - torch.logsumexp(lp, dim=0)
    return lp.to(torch.float32)


@torch.no_grad()
def eval_docs_tool_args_bpb(
    model,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    bf16_layer_views=None,
    w_ve_all_leaf=None,
    head_weight: torch.Tensor = None,
) -> tuple[float, int]:
    """Exact distributed `<tool_args>` BPB (`cats in {6, 7}`) at native `T=32,768, stride=16,384` (~0.3s on 8xH100)."""
    docs_list = list(eval_docs)
    if not docs_list:
        return 99.0, 0
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        with INK.eager_eval_scope():
            T = int(model.c["seq_len"])
            rope = (
                None
                if model.c.get("arch") == "inkling2"
                else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
            )
            eot_id = ctok.token_to_id("<|eot_id|>")
            eos_id = int(ctok.eos_id)
            pb_lens = ctok.pb_lens

            if head_weight is not None:
                W = head_weight
            elif model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
            else:
                W = model.lm_head.weight
            use_fp32_mm = (device.type == "cuda")
            W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
            W_fp32_t = None if use_fp32_mm else W.float().t()
            hb_eval = getattr(model, "head_bias", None)
            hb_f32 = (
                hb_eval.detach().to(device=device, dtype=torch.float32)
                if (hb_eval is not None and hb_eval.numel() == W.shape[0])
                else None
            )

            all_wins = _enum_doc_windows(docs_list, offs, toks, eos_id, T)
            tot_nll = 0.0
            tot_bytes = 0
            for _d_ord, _doc, slo, lo, prev_hi, hi in all_wins[rank::world]:
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    dk_flat = M._doc_keep_flat_torch(ids.unsqueeze(0), eos_id)
                    scale_all = M.compute_readout_scale(model, ids, dk_flat)
                    h = _eval_window_hidden(
                        model, ids, eos_id, eot_id, rope=rope,
                        bf16_layer_views=bf16_layer_views, w_ve_all_leaf=w_ve_all_leaf,
                    )
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt = ids.index_select(0, q_ix + 1)
                    for c0 in range(0, len(q_ix), 512):
                        qc = q_ix[c0 : c0 + 512]
                        tc = tgt[c0 : c0 + 512]
                        hq = h.index_select(0, qc)
                        if use_fp32_mm:
                            logits = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                        else:
                            logits = hq.float() @ W_fp32_t
                        if hb_f32 is not None:
                            logits.add_(hb_f32)
                        if scale_all is not None:
                            logits.mul_(scale_all.index_select(0, qc).unsqueeze(-1))
                        lse = torch.logsumexp(logits, dim=-1)
                        nll = lse - logits.gather(1, tc[:, None])[:, 0]
                        tot_nll += float(nll.sum().item())
                    tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

            stats = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
            if world > 1 and dist.is_initialized():
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            all_nll = float(stats[0].item())
            all_bytes = int(round(float(stats[1].item())))
            if all_bytes <= 0:
                return 99.0, 0
            return (all_nll / math.log(2.0)) / float(all_bytes), all_bytes
    finally:
        if was_training:
            model.train()


def _build_repo_groups(docs: list, repo_ids):
    """Strictly repo-disjoint 2-fold split + bounded (`<= 64`) per-repo group IDs (zero cross-fold collision)."""
    uniq_r = sorted({int(repo_ids[d]) for d in docs}) if repo_ids is not None else []
    if len(uniq_r) >= 2:
        r_fold = {r: (i % 2) for i, r in enumerate(uniq_r)}
        if len(uniq_r) <= 64:
            r_gid = {r: i for i, r in enumerate(uniq_r)}
            n_groups = len(uniq_r)
        else:
            r_gid = {r: (((i // 2) % 32) * 2 + (i % 2)) for i, r in enumerate(uniq_r)}
            n_groups = 64
        doc_fold = {int(d): int(r_fold[int(repo_ids[d])]) for d in docs}
        doc_gid = {int(d): int(r_gid[int(repo_ids[d])]) for d in docs}
        return doc_fold, doc_gid, n_groups
    n_docs = len(docs)
    doc_fold = {int(d): (i % 2) for i, d in enumerate(docs)}
    if n_docs <= 64:
        doc_gid = {int(d): i for i, d in enumerate(docs)}
        n_groups = n_docs
    else:
        doc_gid = {int(d): (((i // 2) % 32) * 2 + (i % 2)) for i, d in enumerate(docs)}
        n_groups = 64
    return doc_fold, doc_gid, n_groups


def _compute_rcap_weights(
    chunks: list,
    key_fn,
    mask_fn,
    gid_fn,
    n_groups: int,
    n_buckets: int,
    rcap: float,
    device: torch.device,
    world: int,
):
    """Exact distributed per-(repo, key) observation capping weights `min(1.0, rcap / count[repo, key])` (`<= 8 MiB`)."""
    if rcap is None or float(rcap) <= 0.0 or n_groups <= 0 or n_buckets <= 0:
        return None
    rc = float(rcap)
    cnt = torch.zeros((n_groups, n_buckets), dtype=torch.int32, device=device)
    for ch in chunks:
        k = key_fn(ch)
        m = mask_fn(ch)
        g = int(gid_fn(ch))
        k_use = k[m] if m is not None else k
        if k_use.numel() > 0:
            cnt[g].index_add_(0, k_use, torch.ones(k_use.numel(), dtype=torch.int32, device=device))
    if world > 1 and dist.is_initialized():
        dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
    w_list = []
    for ch in chunks:
        k = key_fn(ch)
        m = mask_fn(ch)
        g = int(gid_fn(ch))
        c_val = cnt[g].index_select(0, k).float().clamp_min(1.0)
        w_c = (rc / c_val).clamp_max(1.0)
        if m is not None:
            w_c = torch.where(m, w_c, torch.zeros_like(w_c))
        w_list.append(w_c)
    del cnt
    return w_list


def _build_token_hier_maps(ctok: M.CopyTikTok, canon_lut, V_sz: int, device: torch.device):
    """Build 3-level general token hierarchy `(len_grp[V], canon_map[V])` for Hierarchical EB scale shrinkage:
    Level 1: 5 byte-length groups (`0=special/0B, 1=1B, 2=2B, 3=3-4B, 4=5+B`).
    Level 2: canonical subword equivalence class (`canon_lut[v]`, e.g. escaped JSON / gutter variants -> raw token).
    Level 3: exact token ID `v`.
    100% general (derived purely from the dataset's own tokenizer & conjugate tables; zero eval overhead).
    """
    if canon_lut is None or V_sz <= 0:
        return None
    special_ids = set(int(x) for x in getattr(ctok, "special_tokens", {}).values())
    special_ids.update(int(x) for x in getattr(ctok, "system_bodies", {}).values())
    special_ids.add(int(ctok.bos_id))
    special_ids.add(int(ctok.eos_id))
    pb_lens = ctok.pb_lens
    lg_np = np.zeros(V_sz, dtype=np.int64)
    n_pb = min(V_sz, len(pb_lens))
    for v in range(n_pb):
        if v in special_ids:
            lg_np[v] = 0
        else:
            bl = int(pb_lens[v])
            if bl <= 0:
                lg_np[v] = 0
            elif bl == 1:
                lg_np[v] = 1
            elif bl == 2:
                lg_np[v] = 2
            elif bl <= 4:
                lg_np[v] = 3
            else:
                lg_np[v] = 4
    cl_np = np.asarray(canon_lut, dtype=np.int64)
    if cl_np.shape[0] < V_sz:
        pad_c = np.arange(V_sz, dtype=np.int64)
        pad_c[: cl_np.shape[0]] = cl_np
        cl_np = pad_c
    else:
        cl_np = cl_np[:V_sz]
    cl_np = np.clip(cl_np, 0, V_sz - 1)
    len_grp = torch.from_numpy(lg_np).to(device=device, dtype=torch.long)
    canon_map = torch.from_numpy(cl_np).to(device=device, dtype=torch.long)
    return len_grp, canon_map


@torch.no_grad()
def calibrate_member_readout_oos(
    model,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    cal_docs: list,
    repo_ids: np.ndarray,
    rank: int,
    world: int,
    use_2d_lp: bool = True,
    use_id_inv_tau: bool = True,
    use_readout_cal2: bool = True,
    m0_grid=(8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0),
    n_newton: int = 6,
    cal_rcap: float = 2.0,
    canon_lut=None,
) -> dict:
    """Strictly repo-disjoint 2-fold OOS-gated Readout Calibration 2.0 on `/data/train` `cal_docs`:
    Stage 1 (`2D_LP`): exact 2D damped Newton for `(inv_tau_W, alpha_b)` folded into `lm_head.weight` & `head_bias`.
    Stage 2 (`delta_b`): diagonal Empirical-Bayes Newton target-vocab bias refinement folded into `head_bias`.
    Stage 3 (`id_inv_tau`): Empirical-Bayes Newton for static `[V]` `s1[ids[t]]`.
    Stage 4 (`id_inv_tau_l1`): Empirical-Bayes Newton for static `[V]` `s2[ids[t-1]]` (`<eos>`-masked).
    Stage 5 (`id_inv_tau_l2`): Empirical-Bayes Newton for static `[V]` `s3[ids[t-2]]` (`<eos>`-masked).
    Stage 6 (`id_inv_tau_big`): Empirical-Bayes Newton for static `[M_big]` `s_big[hash(ids[t], ids[t-1])]` (`<eos>`-masked).
    Every stage requires strict split-half OOS improvement on BOTH disjoint repo folds before modifying model state.
    """
    t0 = time.perf_counter()
    if (not use_2d_lp and not use_id_inv_tau) or len(cal_docs) < 4:
        return {"enabled": False, "reason": "disabled_or_few_docs"}
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    cached_chunks = []
    try:
        eos_id = int(ctok.eos_id)
        eot_id = ctok.token_to_id("<|eot_id|>")
        T = int(model.c["seq_len"])
        rope = (
            None
            if model.c.get("arch") == "inkling2"
            else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
        )
        pb_lens = ctok.pb_lens

        # Strictly repo-disjoint 2-fold split + bounded per-repo group IDs of `cal_docs`
        doc_fold, doc_gid, n_groups = _build_repo_groups(cal_docs, repo_ids)

        use_fp32_mm = (device.type == "cuda")
        V_sz = int(model.lm_head.weight.shape[0])
        W_t = (
            model.lm_head.weight.detach().to(device=device, dtype=torch.bfloat16).t().contiguous()
            if use_fp32_mm
            else model.lm_head.weight.detach().to(device=device, dtype=torch.float32).t().contiguous()
        )
        hb_buf = getattr(model, "head_bias", None)
        hb_f32 = (
            hb_buf.detach().to(device=device, dtype=torch.float32).clone()
            if (hb_buf is not None and hb_buf.numel() == V_sz)
            else None
        )
        id_buf = getattr(model, "id_inv_tau", None)
        has_id_buf = (id_buf is not None and id_buf.numel() == V_sz)
        id_l1_buf = getattr(model, "id_inv_tau_l1", None)
        has_l1_buf = (id_l1_buf is not None and id_l1_buf.numel() == V_sz)
        id_l2_buf = getattr(model, "id_inv_tau_l2", None)
        has_l2_buf = (id_l2_buf is not None and id_l2_buf.numel() == V_sz)
        id_big_buf = getattr(model, "id_inv_tau_big", None)
        has_big_buf = (id_big_buf is not None and id_big_buf.numel() >= 17)

        fold_bytes = [0, 0]
        all_wins = _enum_doc_windows(cal_docs, offs, toks, eos_id, T)
        with INK.eager_eval_scope():
            for _d_ord, doc, slo, lo, prev_hi, hi in all_wins[rank::world]:
                f_id = int(doc_fold.get(int(doc), 0))
                g_id = int(doc_gid.get(int(doc), 0))
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    nw = int(ids.numel())
                    s1_m = M._doc_keep_flat_torch(ids.unsqueeze(0), eos_id)
                    s2_m = (s1_m & F.pad(s1_m[:-1], (1, 0), value=False)) if nw > 1 else torch.zeros_like(s1_m)
                    t1_all = torch.where(s1_m, F.pad(ids[:-1], (1, 0), value=0), torch.zeros_like(ids)) if nw > 1 else torch.zeros_like(ids)
                    t2_all = torch.where(s2_m, F.pad(ids[:-2], (2, 0), value=0), torch.zeros_like(ids)) if nw > 2 else torch.zeros_like(ids)
                    h = _eval_window_hidden(model, ids, eos_id, eot_id, rope=rope)
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    x0_all = ids.index_select(0, q_ix)
                    x1_all = t1_all.index_select(0, q_ix)
                    x2_all = t2_all.index_select(0, q_ix)
                    m1_all = s1_m.index_select(0, q_ix)
                    m2_all = s2_m.index_select(0, q_ix)
                    tc_all = ids.index_select(0, q_ix + 1)
                    for c0 in range(0, len(q_ix), 512):
                        c1 = c0 + 512
                        qc = q_ix[c0:c1]
                        hq = h.index_select(0, qc)
                        hq_c = hq.to(torch.bfloat16).detach() if use_fp32_mm else hq.float().detach()
                        cached_chunks.append((
                            hq_c,
                            x0_all[c0:c1].detach(),
                            x1_all[c0:c1].detach(),
                            x2_all[c0:c1].detach(),
                            m1_all[c0:c1].detach(),
                            m2_all[c0:c1].detach(),
                            tc_all[c0:c1].detach(),
                            f_id,
                            g_id,
                        ))
                    fold_bytes[f_id] += int(pb_lens[ids_np[q_pos_np + 1]].sum())
                    del h

        b_t = torch.tensor([float(fold_bytes[0]), float(fold_bytes[1])], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(b_t, op=dist.ReduceOp.SUM)
        b0 = int(round(float(b_t[0].item())))
        b1 = int(round(float(b_t[1].item())))
        btot = b0 + b1
        if b0 <= 0 or b1 <= 0:
            cached_chunks.clear()
            return {"enabled": True, "reason": "zero_fold_bytes", "bytes": [b0, b1]}

        inv_ln2 = 1.0 / math.log(2.0)
        out = {"enabled": True, "bytes": [b0, b1], "n_docs": len(cal_docs), "cal_rcap": float(cal_rcap)}

        # Stage 1: 2D_LP exact 2D Newton (`inv_tau_W`, `alpha_b`) with strict 2-fold OOS split-half gate
        lp2d_info = {"enabled": bool(use_2d_lp and hb_f32 is not None), "accepted": False, "tw": 1.0, "ab": 1.0}
        if use_2d_lp and hb_f32 is not None:
            hb2_f32 = hb_f32 * hb_f32
            th = np.ones((2, 2), dtype=np.float64)
            ridge = 10.0
            for _ in range(n_newton):
                acc = torch.zeros((2, 5), dtype=torch.float64, device=device)
                for hq, _x0, _x1, _x2, _m1, _m2, tc, f_id, _g_id in cached_chunks:
                    hw = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                    tw_f, ab_f = float(th[f_id, 0]), float(th[f_id, 1])
                    z = hw * tw_f + hb_f32 * ab_f
                    p = torch.softmax(z, dim=-1)
                    del z
                    u_y = hw.gather(1, tc[:, None])[:, 0]
                    b_y = hb_f32.index_select(0, tc)
                    eb = (p * hb_f32).sum(dim=-1)
                    eb2 = (p * hb2_f32).sum(dim=-1)
                    p.mul_(hw)
                    eu = p.sum(dim=-1)
                    eub = (p * hb_f32).sum(dim=-1)
                    p.mul_(hw)
                    eu2 = p.sum(dim=-1)
                    del p, hw
                    acc[f_id, 0].add_((eu - u_y).sum(dtype=torch.float64))
                    acc[f_id, 1].add_((eb - b_y).sum(dtype=torch.float64))
                    acc[f_id, 2].add_((eu2 - eu * eu).clamp(min=0.0).sum(dtype=torch.float64))
                    acc[f_id, 3].add_((eub - eu * eb).sum(dtype=torch.float64))
                    acc[f_id, 4].add_((eb2 - eb * eb).clamp(min=0.0).sum(dtype=torch.float64))
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(acc, op=dist.ReduceOp.SUM)
                acc_np = acc.cpu().numpy()
                for f_id in (0, 1):
                    g0, g1, h00, h01, h11 = acc_np[f_id]
                    g_vec = np.array([g0 + ridge * (th[f_id, 0] - 1.0), g1 + ridge * (th[f_id, 1] - 1.0)], dtype=np.float64)
                    H_mat = np.array([[h00 + ridge, h01], [h01, h11 + ridge]], dtype=np.float64)
                    try:
                        step = np.linalg.solve(H_mat, g_vec)
                    except np.linalg.LinAlgError:
                        step = np.zeros(2, dtype=np.float64)
                    step = np.clip(step, -0.25, 0.25)
                    th[f_id, 0] = float(np.clip(th[f_id, 0] - step[0], 0.65, 1.50))
                    th[f_id, 1] = float(np.clip(th[f_id, 1] - step[1], 0.50, 1.80))

            ev = torch.zeros((2, 2), dtype=torch.float64, device=device)  # [fold, 0=base|1=oos]
            for hq, _x0, _x1, _x2, _m1, _m2, tc, f_id, _g_id in cached_chunks:
                hw = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                z0 = hw + hb_f32
                ev[f_id, 0].add_((torch.logsumexp(z0, dim=-1) - z0.gather(1, tc[:, None])[:, 0]).sum(dtype=torch.float64))
                del z0
                tw_o, ab_o = float(th[1 - f_id, 0]), float(th[1 - f_id, 1])
                zo = hw * tw_o + hb_f32 * ab_o
                ev[f_id, 1].add_((torch.logsumexp(zo, dim=-1) - zo.gather(1, tc[:, None])[:, 0]).sum(dtype=torch.float64))
                del zo, hw
            if world > 1 and dist.is_initialized():
                dist.all_reduce(ev, op=dist.ReduceOp.SUM)
            ev_np = ev.cpu().numpy()
            base_f0 = float(ev_np[0, 0] * inv_ln2 / float(b0))
            base_f1 = float(ev_np[1, 0] * inv_ln2 / float(b1))
            oos_f0 = float(ev_np[0, 1] * inv_ln2 / float(b0))
            oos_f1 = float(ev_np[1, 1] * inv_ln2 / float(b1))
            base_p = float((ev_np[0, 0] + ev_np[1, 0]) * inv_ln2 / float(btot))
            oos_p = float((ev_np[0, 1] + ev_np[1, 1]) * inv_ln2 / float(btot))
            g_f0, g_f1, g_p = float(base_f0 - oos_f0), float(base_f1 - oos_f1), float(base_p - oos_p)
            lp2d_info.update({
                "base_bpb": round(base_p, 6), "oos_bpb": round(oos_p, 6),
                "gain_f0": round(g_f0, 6), "gain_f1": round(g_f1, 6), "gain_pool": round(g_p, 6),
            })
            if g_f0 >= 1e-4 and g_f1 >= 1e-4 and g_p >= 1.5e-4:
                th_all = np.array([0.5 * (th[0, 0] + th[1, 0]), 0.5 * (th[0, 1] + th[1, 1])], dtype=np.float64)
                for _ in range(n_newton):
                    acc1 = torch.zeros(5, dtype=torch.float64, device=device)
                    tw_a, ab_a = float(th_all[0]), float(th_all[1])
                    for hq, _x0, _x1, _x2, _m1, _m2, tc, _f_id, _g_id in cached_chunks:
                        hw = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                        z = hw * tw_a + hb_f32 * ab_a
                        p = torch.softmax(z, dim=-1)
                        del z
                        u_y = hw.gather(1, tc[:, None])[:, 0]
                        b_y = hb_f32.index_select(0, tc)
                        eb = (p * hb_f32).sum(dim=-1)
                        eb2 = (p * hb2_f32).sum(dim=-1)
                        p.mul_(hw)
                        eu = p.sum(dim=-1)
                        eub = (p * hb_f32).sum(dim=-1)
                        p.mul_(hw)
                        eu2 = p.sum(dim=-1)
                        del p, hw
                        acc1[0].add_((eu - u_y).sum(dtype=torch.float64))
                        acc1[1].add_((eb - b_y).sum(dtype=torch.float64))
                        acc1[2].add_((eu2 - eu * eu).clamp(min=0.0).sum(dtype=torch.float64))
                        acc1[3].add_((eub - eu * eb).sum(dtype=torch.float64))
                        acc1[4].add_((eb2 - eb * eb).clamp(min=0.0).sum(dtype=torch.float64))
                    if world > 1 and dist.is_initialized():
                        dist.all_reduce(acc1, op=dist.ReduceOp.SUM)
                    g0, g1, h00, h01, h11 = acc1.cpu().numpy()
                    g_vec = np.array([g0 + ridge * (th_all[0] - 1.0), g1 + ridge * (th_all[1] - 1.0)], dtype=np.float64)
                    H_mat = np.array([[h00 + ridge, h01], [h01, h11 + ridge]], dtype=np.float64)
                    try:
                        step = np.linalg.solve(H_mat, g_vec)
                    except np.linalg.LinAlgError:
                        step = np.zeros(2, dtype=np.float64)
                    step = np.clip(step, -0.25, 0.25)
                    th_all[0] = float(np.clip(th_all[0] - step[0], 0.65, 1.50))
                    th_all[1] = float(np.clip(th_all[1] - step[1], 0.50, 1.80))
                tw_star, ab_star = float(th_all[0]), float(th_all[1])
                model.lm_head.weight.data.mul_(tw_star)
                hb_buf.data.mul_(ab_star)
                W_t = (
                    model.lm_head.weight.detach().to(device=device, dtype=torch.bfloat16).t().contiguous()
                    if use_fp32_mm
                    else model.lm_head.weight.detach().to(device=device, dtype=torch.float32).t().contiguous()
                )
                hb_f32.mul_(ab_star)
                lp2d_info.update({"accepted": True, "tw": round(tw_star, 5), "ab": round(ab_star, 5)})
        out["lp2d"] = lp2d_info

        # Stage 2: Target-vocab residual bias `delta_b[v]` folded into `head_bias` (`0.000s` eval overhead)
        db_info = {"enabled": bool(use_readout_cal2 and hb_f32 is not None), "accepted": False}
        if use_readout_cal2 and hb_f32 is not None:
            lam_grid = (2.0, 4.0, 8.0, 24.0, 64.0, 192.0, 512.0)
            Kl = len(lam_grid)
            w_db = _compute_rcap_weights(
                cached_chunks, lambda ch: ch[6], lambda _ch: None, lambda ch: ch[8],
                n_groups, V_sz, cal_rcap, device, world,
            )
            db_f = torch.zeros((2, Kl, V_sz), dtype=torch.float32, device=device)
            n_db_steps = max(4, min(5, n_newton))
            for _ in range(n_db_steps):
                GH_db = torch.zeros((2, 2, Kl, V_sz), dtype=torch.float32, device=device)
                for ci, (hq, _x0, _x1, _x2, _m1, _m2, tc, f_id, _g_id) in enumerate(cached_chunks):
                    z = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                    z.add_(hb_f32)
                    wc = w_db[ci] if w_db is not None else None
                    neg_w = (-wc) if wc is not None else torch.full((tc.numel(),), -1.0, dtype=torch.float32, device=device)
                    for kl in range(Kl):
                        p = torch.softmax(z + db_f[f_id, kl], dim=-1)
                        if wc is not None:
                            pw = p * wc[:, None]
                            GH_db[0, f_id, kl].add_(pw.sum(dim=0))
                            GH_db[0, f_id, kl].index_add_(0, tc, neg_w)
                            GH_db[1, f_id, kl].add_((pw * (1.0 - p)).sum(dim=0))
                            del pw
                        else:
                            GH_db[0, f_id, kl].add_(p.sum(dim=0))
                            GH_db[0, f_id, kl].index_add_(0, tc, neg_w)
                            GH_db[1, f_id, kl].add_((p * (1.0 - p)).sum(dim=0))
                        del p
                    del z
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(GH_db, op=dist.ReduceOp.SUM)
                for kl, lamv in enumerate(lam_grid):
                    g = GH_db[0, :, kl] + lamv * db_f[:, kl]
                    h_d = GH_db[1, :, kl] + lamv
                    step = (g / h_d.clamp(min=1e-6)).clamp(-0.50, 0.50)
                    db_f[:, kl] = (db_f[:, kl] - step).clamp(-2.50, 2.50)

            ev_db = torch.zeros((2, Kl + 1), dtype=torch.float64, device=device)
            for hq, _x0, _x1, _x2, _m1, _m2, tc, f_id, _g_id in cached_chunks:
                z = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                z.add_(hb_f32)
                z_y = z.gather(1, tc[:, None])[:, 0]
                ev_db[f_id, 0].add_((torch.logsumexp(z, dim=-1) - z_y).sum(dtype=torch.float64))
                for kl in range(Kl):
                    db_o = db_f[1 - f_id, kl]
                    ev_db[f_id, 1 + kl].add_((torch.logsumexp(z + db_o, dim=-1) - (z_y + db_o.index_select(0, tc))).sum(dtype=torch.float64))
                del z
            if world > 1 and dist.is_initialized():
                dist.all_reduce(ev_db, op=dist.ReduceOp.SUM)
            ev_np = ev_db.cpu().numpy()
            bpb_f0 = ev_np[0] * inv_ln2 / float(b0)
            bpb_f1 = ev_np[1] * inv_ln2 / float(b1)
            bpb_p = (ev_np[0] + ev_np[1]) * inv_ln2 / float(btot)
            best_kl = int(np.argmin(bpb_p[1:]))
            lam_star = float(lam_grid[best_kl])
            g_f0 = float(bpb_f0[0] - bpb_f0[1 + best_kl])
            g_f1 = float(bpb_f1[0] - bpb_f1[1 + best_kl])
            g_p = float(bpb_p[0] - bpb_p[1 + best_kl])
            db_info.update({
                "lam": lam_star, "base_bpb": round(float(bpb_p[0]), 6), "oos_bpb": round(float(bpb_p[1 + best_kl]), 6),
                "gain_f0": round(g_f0, 6), "gain_f1": round(g_f1, 6), "gain_pool": round(g_p, 6),
            })
            if g_f0 >= 1e-4 and g_f1 >= 1e-4 and g_p >= 1.5e-4:
                db_full = (0.5 * (db_f[0, best_kl] + db_f[1, best_kl])).clone()
                for _ in range(n_db_steps):
                    GH1 = torch.zeros((2, V_sz), dtype=torch.float32, device=device)
                    for ci, (hq, _x0, _x1, _x2, _m1, _m2, tc, _f_id, _g_id) in enumerate(cached_chunks):
                        z = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                        z.add_(hb_f32)
                        p = torch.softmax(z + db_full, dim=-1)
                        del z
                        wc = w_db[ci] if w_db is not None else None
                        if wc is not None:
                            pw = p * wc[:, None]
                            GH1[0].add_(pw.sum(dim=0))
                            GH1[0].index_add_(0, tc, -wc)
                            GH1[1].add_((pw * (1.0 - p)).sum(dim=0))
                            del pw
                        else:
                            neg_ones = torch.full((tc.numel(),), -1.0, dtype=torch.float32, device=device)
                            GH1[0].add_(p.sum(dim=0))
                            GH1[0].index_add_(0, tc, neg_ones)
                            GH1[1].add_((p * (1.0 - p)).sum(dim=0))
                        del p
                    if world > 1 and dist.is_initialized():
                        dist.all_reduce(GH1, op=dist.ReduceOp.SUM)
                    g = GH1[0] + lam_star * db_full
                    h_d = GH1[1] + lam_star
                    db_full = (db_full - (g / h_d.clamp(min=1e-6)).clamp(-0.50, 0.50)).clamp(-2.50, 2.50)
                hb_buf.data.add_(db_full)
                hb_f32.add_(db_full)
                db_info.update({
                    "accepted": True,
                    "db_min": round(float(db_full.min().item()), 4),
                    "db_max": round(float(db_full.max().item()), 4),
                    "db_std": round(float(db_full.std().item()), 4),
                })
            del db_f
        out["delta_b"] = db_info

        # Stages 3..6: Multiplicative Empirical-Bayes Newton readout scale factors (`s1`, `s2`, `s3`, `s_big`)
        # For token-ID stages (`n_buckets == V_sz`), 3-level Hierarchical EB shrinkage (`1.0 -> ByteLen(5) ->
        # CanonSubword(canon_lut) -> TokenID`) competes directly with flat `1.0` shrinkage on the 2-fold OOS split.
        cur_scales = [torch.ones(ch[6].numel(), dtype=torch.float32, device=device) for ch in cached_chunks]
        hier_maps = _build_token_hier_maps(ctok, canon_lut, V_sz, device)

        def _fit_scale_factor_stage(
            buf,
            n_buckets: int,
            idx_fn,
            mask_fn,
            m0s_stage,
            clamp_lo: float,
            clamp_hi: float,
            min_gain_f: float,
            min_gain_p: float,
        ) -> dict:
            m0s = [float(x) for x in m0s_stage]
            Km = len(m0s)
            use_hier = (hier_maps is not None and n_buckets == V_sz)
            w_sc = _compute_rcap_weights(
                cached_chunks, idx_fn, mask_fn, lambda ch: ch[8],
                n_groups, n_buckets, cal_rcap, device, world,
            )

            def _newton_prior_level(n_b: int, map_fn, prior_val, m0_v: float, steps: int, split_folds: bool):
                if split_folds:
                    s_cur = (
                        prior_val.clone()
                        if isinstance(prior_val, torch.Tensor)
                        else torch.full((2, n_b), float(prior_val), dtype=torch.float32, device=device)
                    )
                else:
                    s_cur = (
                        prior_val.clone()
                        if isinstance(prior_val, torch.Tensor)
                        else torch.full((n_b,), float(prior_val), dtype=torch.float32, device=device)
                    )
                for _ in range(steps):
                    GH_l = torch.zeros((2, 2, n_b) if split_folds else (2, n_b), dtype=torch.float32, device=device)
                    for ci, ch in enumerate(cached_chunks):
                        hq, _x0, _x1, _x2, _m1, _m2, tc, f_id, _g_id = ch
                        idx_c = idx_fn(ch)
                        msk_c = mask_fn(ch)
                        if msk_c is not None and not bool(msk_c.any().item()):
                            continue
                        z = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                        if hb_f32 is not None:
                            z.add_(hb_f32)
                        z.mul_(cur_scales[ci][:, None])
                        wc = w_sc[ci] if w_sc is not None else None
                        if msk_c is not None and not bool(msk_c.all().item()):
                            z = z[msk_c]
                            tc_m = tc[msk_c]
                            idx_m = idx_c[msk_c]
                            wc_m = wc[msk_c] if wc is not None else None
                        else:
                            tc_m = tc
                            idx_m = idx_c
                            wc_m = wc
                        if map_fn is not None:
                            idx_m = map_fn(idx_m)
                        z_y = z.gather(1, tc_m[:, None])[:, 0]
                        st = (s_cur[f_id] if split_folds else s_cur).index_select(0, idx_m)
                        p = torch.softmax(z * st[:, None], dim=-1)
                        p.mul_(z)
                        ez = p.sum(dim=-1)
                        p.mul_(z)
                        ez2 = p.sum(dim=-1)
                        del p, z
                        var_z = (ez2 - ez * ez).clamp(min=0.0)
                        g_i = ez - z_y
                        if wc_m is not None:
                            g_i = g_i * wc_m
                            var_z = var_z * wc_m
                        if split_folds:
                            GH_l[0, f_id].index_add_(0, idx_m, g_i)
                            GH_l[1, f_id].index_add_(0, idx_m, var_z)
                        else:
                            GH_l[0].index_add_(0, idx_m, g_i)
                            GH_l[1].index_add_(0, idx_m, var_z)
                    if world > 1 and dist.is_initialized():
                        dist.all_reduce(GH_l, op=dist.ReduceOp.SUM)
                    g_l = GH_l[0] + m0_v * (s_cur - prior_val)
                    h_l = GH_l[1] + m0_v
                    s_cur = (s_cur - (g_l / h_l.clamp(min=1e-6)).clamp(-0.35, 0.35)).clamp(clamp_lo, clamp_hi)
                return s_cur

            prior_hier = None
            if use_hier:
                len_grp, canon_map = hier_maps
                m0_len, m0_canon = 64.0, 24.0
                s_len_f = _newton_prior_level(
                    5, lambda ix: len_grp.index_select(0, ix), 1.0, m0_len, min(4, n_newton), True
                )
                prior_len_f = s_len_f.index_select(1, len_grp)
                s_canon_f = _newton_prior_level(
                    V_sz, lambda ix: canon_map.index_select(0, ix), prior_len_f, m0_canon, min(4, n_newton), True
                )
                prior_hier = s_canon_f.index_select(1, canon_map)
                del s_len_f, prior_len_f, s_canon_f

            K_fit = (2 * Km) if use_hier else Km
            K_eval = (2 * Km + 1) if use_hier else Km
            s_f = torch.ones((2, K_fit, n_buckets), dtype=torch.float32, device=device)
            if use_hier:
                s_f[:, Km : 2 * Km, :] = prior_hier[:, None, :]
            for _ in range(n_newton):
                GH = torch.zeros((2, 2, K_fit, n_buckets), dtype=torch.float32, device=device)
                for ci, ch in enumerate(cached_chunks):
                    hq, _x0, _x1, _x2, _m1, _m2, tc, f_id, _g_id = ch
                    idx_c = idx_fn(ch)
                    msk_c = mask_fn(ch)
                    if msk_c is not None and not bool(msk_c.any().item()):
                        continue
                    z = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                    if hb_f32 is not None:
                        z.add_(hb_f32)
                    z.mul_(cur_scales[ci][:, None])
                    wc = w_sc[ci] if w_sc is not None else None
                    if msk_c is not None and not bool(msk_c.all().item()):
                        z = z[msk_c]
                        tc_m = tc[msk_c]
                        idx_m = idx_c[msk_c]
                        wc_m = wc[msk_c] if wc is not None else None
                    else:
                        tc_m = tc
                        idx_m = idx_c
                        wc_m = wc
                    z_y = z.gather(1, tc_m[:, None])[:, 0]
                    for kc in range(K_fit):
                        st = s_f[f_id, kc].index_select(0, idx_m)
                        p = torch.softmax(z * st[:, None], dim=-1)
                        p.mul_(z)
                        ez = p.sum(dim=-1)
                        p.mul_(z)
                        ez2 = p.sum(dim=-1)
                        del p
                        var_z = (ez2 - ez * ez).clamp(min=0.0)
                        g_i = ez - z_y
                        if wc_m is not None:
                            g_i = g_i * wc_m
                            var_z = var_z * wc_m
                        GH[0, f_id, kc].index_add_(0, idx_m, g_i)
                        GH[1, f_id, kc].index_add_(0, idx_m, var_z)
                    del z
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(GH, op=dist.ReduceOp.SUM)
                for km, m0v in enumerate(m0s):
                    g = GH[0, :, km] + m0v * (s_f[:, km] - 1.0)
                    h_d = GH[1, :, km] + m0v
                    step = (g / h_d.clamp(min=1e-6)).clamp(-0.35, 0.35)
                    s_f[:, km] = (s_f[:, km] - step).clamp(clamp_lo, clamp_hi)
                    if use_hier:
                        kh = Km + km
                        gh = GH[0, :, kh] + m0v * (s_f[:, kh] - prior_hier)
                        hh = GH[1, :, kh] + m0v
                        step_h = (gh / hh.clamp(min=1e-6)).clamp(-0.35, 0.35)
                        s_f[:, kh] = (s_f[:, kh] - step_h).clamp(clamp_lo, clamp_hi)

            ev_s = torch.zeros((2, K_eval + 1), dtype=torch.float64, device=device)
            for ci, ch in enumerate(cached_chunks):
                hq, _x0, _x1, _x2, _m1, _m2, tc, f_id, _g_id = ch
                idx_c = idx_fn(ch)
                msk_c = mask_fn(ch)
                z = torch.mm(hq, W_t, out_dtype=torch.float32) if use_fp32_mm else (hq @ W_t)
                if hb_f32 is not None:
                    z.add_(hb_f32)
                z.mul_(cur_scales[ci][:, None])
                z_y = z.gather(1, tc[:, None])[:, 0]
                ev_s[f_id, 0].add_((torch.logsumexp(z, dim=-1) - z_y).sum(dtype=torch.float64))
                for kc in range(K_fit):
                    st = s_f[1 - f_id, kc].index_select(0, idx_c)
                    if msk_c is not None:
                        st = torch.where(msk_c, st, torch.ones_like(st))
                    ev_s[f_id, 1 + kc].add_((torch.logsumexp(z * st[:, None], dim=-1) - z_y * st).sum(dtype=torch.float64))
                if use_hier:
                    st_p = prior_hier[1 - f_id].index_select(0, idx_c)
                    if msk_c is not None:
                        st_p = torch.where(msk_c, st_p, torch.ones_like(st_p))
                    ev_s[f_id, 1 + K_fit].add_((torch.logsumexp(z * st_p[:, None], dim=-1) - z_y * st_p).sum(dtype=torch.float64))
                del z
            if world > 1 and dist.is_initialized():
                dist.all_reduce(ev_s, op=dist.ReduceOp.SUM)
            ev_np = ev_s.cpu().numpy()
            bpb_f0 = ev_np[0] * inv_ln2 / float(b0)
            bpb_f1 = ev_np[1] * inv_ln2 / float(b1)
            bpb_p = (ev_np[0] + ev_np[1]) * inv_ln2 / float(btot)
            best_kc = int(np.argmin(bpb_p[1:]))
            if not use_hier or best_kc < Km:
                hier_mode = "flat"
                m0_star = m0s[best_kc]
            elif best_kc < 2 * Km:
                hier_mode = "hier3"
                m0_star = m0s[best_kc - Km]
            else:
                hier_mode = "hier2"
                m0_star = float("inf")
            g_f0 = float(bpb_f0[0] - bpb_f0[1 + best_kc])
            g_f1 = float(bpb_f1[0] - bpb_f1[1 + best_kc])
            g_p = float(bpb_p[0] - bpb_p[1 + best_kc])
            best_flat_p = float(np.min(bpb_p[1 : 1 + Km]))
            info = {
                "enabled": True, "accepted": False, "hier_mode": hier_mode,
                "m0": (None if not math.isfinite(m0_star) else m0_star),
                "base_bpb": round(float(bpb_p[0]), 6), "oos_bpb": round(float(bpb_p[1 + best_kc]), 6),
                "flat_oos_bpb": round(best_flat_p, 6),
                "gain_f0": round(g_f0, 6), "gain_f1": round(g_f1, 6), "gain_pool": round(g_p, 6),
            }
            if g_f0 >= min_gain_f and g_f1 >= min_gain_f and g_p >= min_gain_p:
                if hier_mode == "flat":
                    s_full = _newton_prior_level(n_buckets, None, 1.0, m0_star, n_newton, False)
                else:
                    len_grp, canon_map = hier_maps
                    m0_len, m0_canon = 64.0, 24.0
                    s_len_full = _newton_prior_level(
                        5, lambda ix: len_grp.index_select(0, ix), 1.0, m0_len, min(4, n_newton), False
                    )
                    prior_len_full = s_len_full.index_select(0, len_grp)
                    s_canon_full = _newton_prior_level(
                        V_sz, lambda ix: canon_map.index_select(0, ix), prior_len_full, m0_canon, min(4, n_newton), False
                    )
                    prior_hier_full = s_canon_full.index_select(0, canon_map)
                    del s_len_full, prior_len_full, s_canon_full
                    if hier_mode == "hier2":
                        s_full = prior_hier_full
                    else:
                        s_full = _newton_prior_level(V_sz, None, prior_hier_full, m0_star, n_newton, False)
                    del prior_hier_full
                buf.data.copy_(s_full)
                for ci, ch in enumerate(cached_chunks):
                    st_c = s_full.index_select(0, idx_fn(ch))
                    msk_c = mask_fn(ch)
                    if msk_c is not None:
                        st_c = torch.where(msk_c, st_c, torch.ones_like(st_c))
                    cur_scales[ci] = cur_scales[ci] * st_c
                info.update({
                    "accepted": True,
                    "s_min": round(float(s_full.min().item()), 4),
                    "s_max": round(float(s_full.max().item()), 4),
                    "s_std": round(float(s_full.std().item()), 4),
                })
            del s_f
            if prior_hier is not None:
                del prior_hier
            return info

        if use_id_inv_tau and has_id_buf:
            out["id_inv_tau"] = _fit_scale_factor_stage(
                id_buf, V_sz, lambda ch: ch[1], lambda _ch: None,
                m0_grid, 0.40, 2.50, 1e-4, 2e-4,
            )
        else:
            out["id_inv_tau"] = {"enabled": False, "accepted": False}

        if use_id_inv_tau and use_readout_cal2 and has_l1_buf:
            out["id_inv_tau_l1"] = _fit_scale_factor_stage(
                id_l1_buf, V_sz, lambda ch: ch[2], lambda ch: ch[4],
                (8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0), 0.55, 1.80, 5e-5, 1e-4,
            )
        else:
            out["id_inv_tau_l1"] = {"enabled": False, "accepted": False}

        if use_id_inv_tau and use_readout_cal2 and has_l2_buf:
            out["id_inv_tau_l2"] = _fit_scale_factor_stage(
                id_l2_buf, V_sz, lambda ch: ch[3], lambda ch: ch[5],
                (16.0, 32.0, 64.0, 128.0, 256.0, 512.0), 0.65, 1.60, 5e-5, 1e-4,
            )
        else:
            out["id_inv_tau_l2"] = {"enabled": False, "accepted": False}

        if use_id_inv_tau and use_readout_cal2 and has_big_buf:
            mb_big = int(id_big_buf.numel())
            out["id_inv_tau_big"] = _fit_scale_factor_stage(
                id_big_buf, mb_big,
                lambda ch, _mb=mb_big: ((ch[1] * 1000003) ^ (ch[2] * 1000033)).remainder(_mb),
                lambda ch: ch[4],
                (8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0), 0.55, 1.80, 5e-5, 1e-4,
            )
        else:
            out["id_inv_tau_big"] = {"enabled": False, "accepted": False}

        out["eval_s"] = round(time.perf_counter() - t0, 2)
        return out
    finally:
        cached_chunks.clear()
        if was_training:
            model.train()


@torch.no_grad()
def calibrate_oos_temperature_fold(
    model, ctok, toks, cats, offs, val_docs: list, rank: int, world: int,
    grid=(0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.00, 1.01, 1.02, 1.04, 1.06, 1.08, 1.10),
    min_gain_bpb: float = 1e-4,
):
    """Single-pass OOS-gated 1D temperature calibration strictly on `/data/train` unseen holdout repos.

    Splits `val_docs` 50/50 (`cal_fit` vs `cal_verify`), evaluates all `inv_tau` grid points in ONE
    window-sharded distributed forward pass (~1s), accepts `inv_tau*` ONLY if `cal_verify` improves by
    `>= min_gain_bpb`, and folds `model.lm_head.weight.data.mul_(inv_tau*)` for `0.000s` eval cost.
    """
    t0 = time.perf_counter()
    if len(val_docs) < 4:
        return {"enabled": False, "reason": "too_few_docs", "inv_tau": 1.0, "accepted": False}
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        with INK.eager_eval_scope():
            eos_id = int(ctok.eos_id)
            eot_id = ctok.token_to_id("<|eot_id|>")
            T = int(model.c["seq_len"])
            rope = (
                None
                if model.c.get("arch") == "inkling2"
                else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
            )
            pb_lens = ctok.pb_lens
            W = model.lm_head.weight
            use_fp32_mm = (device.type == "cuda")
            W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
            W_fp32_t = None if use_fp32_mm else W.float().t()
            hb_cal = getattr(model, "head_bias", None)
            hb_f32 = (
                hb_cal.detach().to(device=device, dtype=torch.float32)
                if (hb_cal is not None and hb_cal.numel() == W.shape[0])
                else None
            )

            K = len(grid)
            grid_f = [float(x) for x in grid]
            idx_1 = min(range(K), key=lambda k: abs(grid_f[k] - 1.0))

            fit_nll = np.zeros(K, dtype=np.float64)
            ver_nll = np.zeros(K, dtype=np.float64)
            fit_bytes = 0
            ver_bytes = 0

            all_wins = _enum_doc_windows(val_docs, offs, toks, eos_id, T)
            for d_ord, _doc, slo, lo, prev_hi, hi in all_wins[rank::world]:
                is_fit = ((d_ord % 2) == 0)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    dk_flat = M._doc_keep_flat_torch(ids.unsqueeze(0), eos_id)
                    scale_all = M.compute_readout_scale(model, ids, dk_flat)
                    h = _eval_window_hidden(model, ids, eos_id, eot_id, rope=rope)
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt = ids.index_select(0, q_ix + 1)
                    acc_arr = fit_nll if is_fit else ver_nll
                    for c0 in range(0, len(q_ix), 512):
                        qc = q_ix[c0 : c0 + 512]
                        tc = tgt[c0 : c0 + 512]
                        hq = h.index_select(0, qc)
                        if use_fp32_mm:
                            logits = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                        else:
                            logits = hq.float() @ W_fp32_t
                        if hb_f32 is not None:
                            logits.add_(hb_f32)
                        if scale_all is not None:
                            logits.mul_(scale_all.index_select(0, qc).unsqueeze(-1))
                        z_t = logits.gather(1, tc[:, None])[:, 0]
                        for k_i, inv_t in enumerate(grid_f):
                            l_k = logits * inv_t
                            lse_k = torch.logsumexp(l_k, dim=-1)
                            acc_arr[k_i] += float((lse_k - z_t * inv_t).sum().item())
                    nb = int(pb_lens[ids_np[q_pos_np + 1]].sum())
                    if is_fit:
                        fit_bytes += nb
                    else:
                        ver_bytes += nb

        pack = np.concatenate([fit_nll, ver_nll, np.array([float(fit_bytes), float(ver_bytes)], dtype=np.float64)])
        t_pack = torch.from_numpy(pack).to(device=device, dtype=torch.float64)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(t_pack, op=dist.ReduceOp.SUM)
        pack_all = t_pack.cpu().numpy()
        fit_all = pack_all[:K]
        ver_all = pack_all[K : 2 * K]
        fb = int(round(float(pack_all[2 * K])))
        vb = int(round(float(pack_all[2 * K + 1])))
        if fb <= 0 or vb <= 0:
            return {"enabled": True, "inv_tau": 1.0, "accepted": False, "reason": "zero_bytes"}

        fit_bpb = (fit_all / math.log(2.0)) / float(fb)
        ver_bpb = (ver_all / math.log(2.0)) / float(vb)
        best_k = int(np.argmin(fit_bpb))
        best_inv_tau = float(grid_f[best_k])
        ver_base = float(ver_bpb[idx_1])
        ver_best = float(ver_bpb[best_k])
        gain_ver = ver_base - ver_best
        accepted = (best_k != idx_1) and (gain_ver >= float(min_gain_bpb))
        if accepted:
            model.lm_head.weight.data.mul_(best_inv_tau)
            hb_fold = getattr(model, "head_bias", None)
            if hb_fold is not None:
                hb_fold.data.mul_(best_inv_tau)
        return {
            "enabled": True,
            "inv_tau": best_inv_tau if accepted else 1.0,
            "cand_inv_tau": best_inv_tau,
            "accepted": bool(accepted),
            "fit_bpb_1": round(float(fit_bpb[idx_1]), 6),
            "fit_bpb_cand": round(float(fit_bpb[best_k]), 6),
            "ver_bpb_1": round(ver_base, 6),
            "ver_bpb_cand": round(ver_best, 6),
            "ver_gain_bpb": round(gain_ver, 6),
            "fit_bytes": fb,
            "ver_bytes": vb,
            "eval_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def calibrate_oos_ensemble_fold(
    models: list,
    ctok,
    toks,
    cats,
    offs,
    val_docs: list,
    rank: int,
    world: int,
    inv_tau_grid=(0.88, 0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.09, 1.12),
    w0_grid=(0.00, 0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85, 1.00),
    beta_geo_grid=(0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00),
    min_gain_bpb: float = 1e-4,
    use_ctx_ens_w: bool = True,
    ctx_w_out_box: list = None,
    repo_ids=None,
    cal_rcap: float = 2.0,
    use_post_ens_cal: bool = True,
    post_cal_out_box: list = None,
    canon_lut=None,
):
    """Single-pass leak-free OOS-gated `K >= 2` `(weights, inv_taus, beta_geo, ctx_w, post_ens_cal)` strictly on `/data/train` holdout.

    1) Runs ONE window-sharded distributed pass across `models` (`K=2` or `K=3`, ~3.5s on 8xH100), caching
       normalized scalar target log-probs `[mc, K, Kt]` (`< 0.5 MB`/GPU) plus BF16 query hidden chunks (`< 65 MB`/GPU).
    2) Evaluates full `K`-simplex weights (`232` points for `K=3`, `15` for `K=2`) + full `Kt^K` (`729` for `K=3`)
       temperature cube via exact alternating coordinate search on `cal_fit` (`< 10 ms`), gated on unseen `cal_verify`.
    3) Evaluates hybrid Linear / Product-of-Experts `beta_geo in [0..1]` at the selected `(weights, inv_taus)`.
    4) Fits 2-fold OOS-gated Context-Conditioned Static Ensemble Weights `w_k(ids[t])` via convex Dirichlet-EM
       with per-repo observation capping (`cal_rcap`), verified at the exact selected `beta_geo` on BOTH folds.
    5) Fits leak-free 2-fold OOS-gated Stage 4 Post-Ensemble Static Readout Calibration (`ens_delta_b`, `ens_s1`, `ens_s2`, `ens_s3`)
       with per-repo observation capping (`cal_rcap`) directly on the combined ensemble log-probabilities.
    """
    t0 = time.perf_counter()
    K = len(models)
    assert K >= 2
    unif_w = [round(1.0 / float(K), 6) for _ in range(K)]
    unif_w[-1] = round(1.0 - sum(unif_w[:-1]), 6)
    if len(val_docs) < 4:
        return {
            "enabled": False, "reason": "too_few_docs",
            "weights": list(unif_w), "inv_taus": [1.0] * K, "beta_geo": 0.0, "accepted_mode": "default_uniform",
        }
    device = models[0].embed.weight.device
    was_tr = [m.training for m in models]
    for m in models:
        m.eval()
    try:
        eos_id = int(ctok.eos_id)
        eot_id = ctok.token_to_id("<|eot_id|>")
        T = min(int(m.c["seq_len"]) for m in models)
        V_sz = int(models[0].lm_head.weight.shape[0])
        ropes = [
            None
            if m.c.get("arch") == "inkling2"
            else M.rope_tables(T, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
            for m in models
        ]
        pb_lens = ctok.pb_lens

        use_fp32_mm = (device.type == "cuda")
        W_t_list = [
            (m.lm_head.weight.to(torch.bfloat16).t().contiguous() if use_fp32_mm else m.lm_head.weight.float().t().contiguous())
            for m in models
        ]
        hb_list = [
            (
                getattr(m, "head_bias", None).detach().to(device=device, dtype=torch.float32)
                if (getattr(m, "head_bias", None) is not None and getattr(m, "head_bias", None).numel() == m.lm_head.weight.shape[0])
                else None
            )
            for m in models
        ]

        t_grid = [float(x) for x in inv_tau_grid]
        Kt = len(t_grid)
        idx_t1 = min(range(Kt), key=lambda k: abs(t_grid[k] - 1.0))

        fit_bytes = 0
        ver_bytes = 0
        cached_lp_chunks = []
        cached_q_chunks = []

        doc_fold, doc_gid, n_groups = _build_repo_groups(val_docs, repo_ids)
        all_wins = _enum_doc_windows(val_docs, offs, toks, eos_id, T)
        with INK.eager_eval_scope():
            for d_ord, doc, slo, lo, prev_hi, hi in all_wins[rank::world]:
                f_id = int(doc_fold.get(int(doc), d_ord % 2))
                is_fit = (f_id == 0)
                g_id = int(doc_gid.get(int(doc), 0))
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    nw = int(ids.numel())
                    dk_flat = M._doc_keep_flat_torch(ids.unsqueeze(0), eos_id)
                    t1_all = (
                        torch.where(dk_flat, F.pad(ids[:-1], (1, 0), value=0), torch.zeros_like(ids))
                        if nw > 1
                        else torch.zeros_like(ids)
                    )
                    m2_all_win = (
                        dk_flat & F.pad(dk_flat[:-1], (1, 0), value=False)
                        if nw > 1
                        else torch.zeros_like(dk_flat)
                    )
                    t2_all = (
                        torch.where(m2_all_win, F.pad(ids[:-2], (2, 0), value=0), torch.zeros_like(ids))
                        if nw > 2
                        else torch.zeros_like(ids)
                    )
                    scale_all_list = [M.compute_readout_scale(m, ids, dk_flat) for m in models]
                    h_list = [
                        _eval_window_hidden(m, ids, eos_id, eot_id, rope=ropes[mk])
                        for mk, m in enumerate(models)
                    ]

                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    src_ids = ids.index_select(0, q_ix)
                    x1_all = t1_all.index_select(0, q_ix)
                    m1_all = dk_flat.index_select(0, q_ix)
                    x2_all = t2_all.index_select(0, q_ix)
                    m2_all = m2_all_win.index_select(0, q_ix)
                    tgt = ids.index_select(0, q_ix + 1)
                    scale_q_list = [
                        (sc.index_select(0, q_ix) if sc is not None else None)
                        for sc in scale_all_list
                    ]
                    for c0 in range(0, len(q_ix), 512):
                        c1 = c0 + 512
                        qc = q_ix[c0:c1]
                        xc = src_ids[c0:c1]
                        tc = tgt[c0:c1]
                        mc = len(qc)
                        hq_bf16_list = []
                        sc_c_list = []
                        lp_mat = torch.empty((mc, K, Kt), dtype=torch.float32, device=device)
                        for mk in range(K):
                            hkq = h_list[mk].index_select(0, qc)
                            hkq_bf16 = hkq.to(torch.bfloat16)
                            hq_bf16_list.append(hkq_bf16.detach())
                            zk = torch.mm(hkq_bf16, W_t_list[mk], out_dtype=torch.float32) if use_fp32_mm else (hkq.float() @ W_t_list[mk])
                            if hb_list[mk] is not None:
                                zk.add_(hb_list[mk])
                            sc_mk = scale_q_list[mk][c0:c1].detach() if scale_q_list[mk] is not None else None
                            sc_c_list.append(sc_mk)
                            if sc_mk is not None:
                                zk.mul_(sc_mk.unsqueeze(-1))
                            ztk = zk.gather(1, tc[:, None])[:, 0]
                            for ti, inv_t in enumerate(t_grid):
                                lp_mat[:, mk, ti] = ztk * inv_t - torch.logsumexp(zk * inv_t, dim=-1)
                            del zk
                        cached_lp_chunks.append((lp_mat.detach(), bool(is_fit)))
                        cached_q_chunks.append((
                            tuple(hq_bf16_list),
                            tuple(sc_c_list),
                            xc.detach(),
                            x1_all[c0:c1].detach(),
                            m1_all[c0:c1].detach(),
                            tc.detach(),
                            bool(is_fit),
                            g_id,
                            x2_all[c0:c1].detach(),
                            m2_all[c0:c1].detach(),
                        ))
                    nb = int(pb_lens[ids_np[q_pos_np + 1]].sum())
                    if is_fit:
                        fit_bytes += nb
                    else:
                        ver_bytes += nb
                    del h_list

        b_cnt = torch.tensor([float(fit_bytes), float(ver_bytes)], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(b_cnt, op=dist.ReduceOp.SUM)
        fb = int(round(float(b_cnt[0].item())))
        vb = int(round(float(b_cnt[1].item())))
        if fb <= 0 or vb <= 0:
            cached_lp_chunks.clear()
            cached_q_chunks.clear()
            return {
                "enabled": True, "reason": "zero_bytes",
                "weights": list(unif_w), "inv_taus": [1.0] * K, "beta_geo": 0.0, "accepted_mode": "default_uniform",
            }

        # Build K-simplex candidate weight tuples (always including exact vertices `e_k` and uniform `1/K`)
        w_tuples = []
        if K == 2:
            for wv in w0_grid:
                w0v = round(float(wv), 6)
                w_tuples.append((w0v, round(1.0 - w0v, 6)))
        elif K == 3:
            for i0 in range(21):
                for i1 in range(21 - i0):
                    i2 = 20 - i0 - i1
                    w_tuples.append((round(i0 * 0.05, 6), round(i1 * 0.05, 6), round(i2 * 0.05, 6)))
        else:
            for mk in range(K):
                v_t = [0.0] * K
                v_t[mk] = 1.0
                w_tuples.append(tuple(v_t))
        unif_t = tuple(unif_w)
        if unif_t not in w_tuples:
            w_tuples.append(unif_t)
        for mk in range(K):
            v_t = tuple(1.0 if j == mk else 0.0 for j in range(K))
            if v_t not in w_tuples:
                w_tuples.append(v_t)
        Nw = len(w_tuples)
        idx_unif = w_tuples.index(unif_t)
        idx_verts = [w_tuples.index(tuple(1.0 if j == mk else 0.0 for j in range(K))) for mk in range(K)]

        log_W_all = torch.full((Nw, K), -1e30, dtype=torch.float32, device=device)
        for wi, wt in enumerate(w_tuples):
            for mk, wv in enumerate(wt):
                if wv > 1e-8:
                    log_W_all[wi, mk] = math.log(wv)

        def _eval_weights_at_t(t_idx_tuple):
            f_acc = torch.zeros(Nw, dtype=torch.float64, device=device)
            v_acc = torch.zeros(Nw, dtype=torch.float64, device=device)
            t_ix = torch.tensor(t_idx_tuple, dtype=torch.long, device=device)
            for lp_m, is_f in cached_lp_chunks:
                lp_sel = lp_m.gather(2, t_ix.view(1, K, 1).expand(lp_m.shape[0], K, 1)).squeeze(-1)
                lmix = torch.logsumexp(lp_sel[:, None, :] + log_W_all[None, :, :], dim=-1)
                (f_acc if is_f else v_acc).add_((-lmix).sum(dim=0, dtype=torch.float64))
            pk = torch.cat([f_acc, v_acc])
            if world > 1 and dist.is_initialized():
                dist.all_reduce(pk, op=dist.ReduceOp.SUM)
            arr = pk.cpu().numpy()
            return (arr[:Nw] / math.log(2.0)) / float(fb), (arr[Nw:] / math.log(2.0)) / float(vb)

        # Build full `Kt^K` temperature index grid (`169` for K=2, `729` for K=3)
        t_tuples = [()]
        for _ in range(K):
            t_tuples = [prev + (ti,) for prev in t_tuples for ti in range(Kt)]
        Nt = len(t_tuples)
        t_tuples_t = torch.tensor(t_tuples, dtype=torch.long, device=device)  # [Nt, K]

        def _eval_temps_at_w(w_tuple):
            f_acc = torch.zeros(Nt, dtype=torch.float64, device=device)
            v_acc = torch.zeros(Nt, dtype=torch.float64, device=device)
            lw = torch.tensor(
                [math.log(wv) if wv > 1e-8 else -1e30 for wv in w_tuple],
                dtype=torch.float32, device=device,
            ).view(1, 1, K)
            for lp_m, is_f in cached_lp_chunks:
                mc = lp_m.shape[0]
                lp_g = torch.empty((mc, Nt, K), dtype=torch.float32, device=device)
                for mk in range(K):
                    lp_g[:, :, mk] = lp_m[:, mk, :].index_select(1, t_tuples_t[:, mk])
                lmix = torch.logsumexp(lp_g + lw, dim=-1)
                (f_acc if is_f else v_acc).add_((-lmix).sum(dim=0, dtype=torch.float64))
            pk = torch.cat([f_acc, v_acc])
            if world > 1 and dist.is_initialized():
                dist.all_reduce(pk, op=dist.ReduceOp.SUM)
            arr = pk.cpu().numpy()
            return (arr[:Nt] / math.log(2.0)) / float(fb), (arr[Nt:] / math.log(2.0)) / float(vb)

        # Pass 0: all simplex weights at `inv_tau = (1, ..., 1)`
        t1_tuple = tuple([idx_t1] * K)
        w_fit0, w_ver0 = _eval_weights_at_t(t1_tuple)
        member_ver_bpbs = [float(w_ver0[iv]) for iv in idx_verts]
        base_fit = float(w_fit0[idx_unif])
        base_ver = float(w_ver0[idx_unif])
        bw_only = int(np.argmin(w_fit0))
        candw_ver = float(w_ver0[bw_only])

        # Pass A: full `Kt^K` temperature cube at uniform weights AND at `bw_only` weights
        tu_fit, tu_ver = _eval_temps_at_w(unif_t)
        bt_unif_idx = int(np.argmin(tu_fit))
        bt_unif_tuple = t_tuples[bt_unif_idx]
        cand_tu_ver = float(tu_ver[bt_unif_idx])

        tw_fit, _ = _eval_temps_at_w(w_tuples[bw_only])
        bt_joint_tuple = t_tuples[int(np.argmin(tw_fit))]

        # Pass B & C: coordinate refinement over full simplex + full `Kt^K` temperature cube
        wj_fit, wj_ver = _eval_weights_at_t(bt_joint_tuple)
        bw_joint = int(np.argmin(wj_fit))
        tj_fit, tj_ver = _eval_temps_at_w(w_tuples[bw_joint])
        bt_final_idx = int(np.argmin(tj_fit))
        bt_joint_tuple = t_tuples[bt_final_idx]
        cand_j_fit = float(tj_fit[bt_final_idx])
        cand_j_ver = float(tj_ver[bt_final_idx])

        # OOS verification gate on unseen `cal_verify`
        sel_w_tuple = unif_t
        sel_t_tuple = t1_tuple
        sel_ver = base_ver
        accepted_mode = "default_uniform"
        cands_oos = [
            ("joint_kd", w_tuples[bw_joint], bt_joint_tuple, cand_j_ver),
            ("temp_uniform", unif_t, bt_unif_tuple, cand_tu_ver),
            ("weight_only", w_tuples[bw_only], t1_tuple, candw_ver),
        ]
        for c_mode, c_w, c_t, c_ver in cands_oos:
            if (base_ver - c_ver) >= float(min_gain_bpb) and c_ver < sel_ver - 1e-6:
                sel_w_tuple = c_w
                sel_t_tuple = c_t
                sel_ver = c_ver
                accepted_mode = c_mode

        sel_weights = [float(x) for x in sel_w_tuple]
        sel_inv_taus = [float(t_grid[ti]) for ti in sel_t_tuple]
        active_ks = [mk for mk, wv in enumerate(sel_weights) if wv > 1e-6]

        # Extract scalar target log-probs at `sel_t_tuple` before clearing `cached_lp_chunks` (for Stage 3 `ctx_w`)
        lp_sel_chunks = []
        if use_ctx_ens_w and len(active_ks) >= 2:
            t_ix_sel = torch.tensor(sel_t_tuple, dtype=torch.long, device=device)
            act_ix = torch.tensor(active_ks, dtype=torch.long, device=device)
            for lp_m, is_f in cached_lp_chunks:
                lp_s = lp_m.gather(2, t_ix_sel.view(1, K, 1).expand(lp_m.shape[0], K, 1)).squeeze(-1)
                lp_sel_chunks.append((lp_s.index_select(1, act_ix).detach(), bool(is_f)))
        cached_lp_chunks.clear()

        # Stage 2: 2-fold OOS-gated hybrid Linear / Product-of-Experts `beta_geo` with 1 reusable `[mc, V]` buffer
        sel_beta_geo = 0.0
        cand_beta_geo = 0.0
        geo_ver_gain = 0.0
        b_grid = [float(x) for x in beta_geo_grid] if beta_geo_grid else [0.0]
        w_act = []
        if len(active_ks) >= 2:
            w_act_sum = sum(sel_weights[mk] for mk in active_ks)
            w_act = [sel_weights[mk] / w_act_sum for mk in active_ks]
        if len(active_ks) >= 2 and len(b_grid) > 1:
            Kb = len(b_grid)
            idx_b0 = min(range(Kb), key=lambda k: abs(b_grid[k] - 0.0))
            b_fit_nll = torch.zeros(Kb, dtype=torch.float64, device=device)
            b_ver_nll = torch.zeros(Kb, dtype=torch.float64, device=device)
            lw_act = [math.log(wv) for wv in w_act]
            for hq_tuple, sc_tuple, _xc_b, _x1_b, _m1_b, tc_b, is_fit_b, _g_b, _x2_b, _m2_b in cached_q_chunks:
                lp_lin_t = None
                z_geo = None
                for pos_a, mk in enumerate(active_ks):
                    hkq_b = hq_tuple[mk]
                    zk = torch.mm(hkq_b, W_t_list[mk], out_dtype=torch.float32) if use_fp32_mm else (hkq_b.float() @ W_t_list[mk])
                    if hb_list[mk] is not None:
                        zk.add_(hb_list[mk])
                    if sc_tuple[mk] is not None:
                        zk.mul_(sc_tuple[mk].unsqueeze(-1))
                    it_k = sel_inv_taus[mk]
                    if abs(it_k - 1.0) > 1e-6:
                        zk.mul_(it_k)
                    zk.sub_(torch.logsumexp(zk, dim=-1, keepdim=True))
                    lpk_t = zk.gather(1, tc_b[:, None])[:, 0] + lw_act[pos_a]
                    lp_lin_t = lpk_t if lp_lin_t is None else torch.logaddexp(lp_lin_t, lpk_t)
                    if z_geo is None:
                        z_geo = zk.mul_(w_act[pos_a])
                    else:
                        z_geo.add_(zk, alpha=w_act[pos_a])
                        del zk
                lse_geo = torch.logsumexp(z_geo, dim=-1)
                lp_geo_t = z_geo.gather(1, tc_b[:, None])[:, 0] - lse_geo
                del z_geo
                b_acc = b_fit_nll if is_fit_b else b_ver_nll
                for kb_i, bv in enumerate(b_grid):
                    if bv <= 1e-6:
                        b_acc[kb_i].add_((-lp_lin_t).sum(dtype=torch.float64))
                    elif bv >= 1.0 - 1e-6:
                        b_acc[kb_i].add_((-lp_geo_t).sum(dtype=torch.float64))
                    else:
                        l_bl = torch.logaddexp(lp_lin_t + math.log(1.0 - bv), lp_geo_t + math.log(bv))
                        b_acc[kb_i].add_((-l_bl).sum(dtype=torch.float64))
            b_pack = torch.cat([b_fit_nll, b_ver_nll])
            if world > 1 and dist.is_initialized():
                dist.all_reduce(b_pack, op=dist.ReduceOp.SUM)
            b_np = b_pack.cpu().numpy()
            b_fit_bpb = (b_np[:Kb] / math.log(2.0)) / float(fb)
            b_ver_bpb = (b_np[Kb:] / math.log(2.0)) / float(vb)
            best_kb = int(np.argmin(b_fit_bpb))
            cand_beta_geo = float(b_grid[best_kb])
            geo_ver_gain = float(b_ver_bpb[idx_b0] - b_ver_bpb[best_kb])
            if best_kb != idx_b0 and geo_ver_gain >= float(min_gain_bpb):
                sel_beta_geo = cand_beta_geo
                sel_ver = float(b_ver_bpb[best_kb])
                accepted_mode = f"{accepted_mode}+geo"

        # Stage 3: 2-fold OOS-gated Context-Conditioned Static Ensemble Weights `w_k(ids[t])` via convex Dirichlet-EM
        ctx_w_info = {"enabled": bool(use_ctx_ens_w and len(active_ks) >= 2), "accepted": False}
        cw_cv_sel = None
        cw_full_act_sel = None
        w_x0_ens = (
            _compute_rcap_weights(
                cached_q_chunks, lambda ch: ch[2], lambda _ch: None, lambda ch: ch[7],
                n_groups, V_sz, cal_rcap, device, world,
            )
            if (len(active_ks) >= 2 and (use_ctx_ens_w or use_post_ens_cal))
            else None
        )
        if use_ctx_ens_w and len(active_ks) >= 2 and len(lp_sel_chunks) == len(cached_q_chunks):
            Ka = len(active_ks)
            alpha_grid = (4.0, 16.0, 48.0, 128.0, 384.0, 1024.0)
            Ka_g = len(alpha_grid)
            inv_ln2 = 1.0 / math.log(2.0)
            w_prior = torch.tensor(w_act, dtype=torch.float32, device=device)
            lw_prior = torch.log(w_prior.clamp_min(1e-6))
            cw_f = w_prior.view(1, 1, 1, Ka).expand(2, Ka_g, V_sz, Ka).clone()
            for _ in range(12):
                R = torch.zeros((2, Ka_g, V_sz, Ka), dtype=torch.float32, device=device)
                for ci, ((lp_s, is_f), (_hq, _sc, xc_b, _x1, _m1, _tc, _isf, _gb, _x2, _m2)) in enumerate(zip(lp_sel_chunks, cached_q_chunks)):
                    fid = 0 if is_f else 1
                    wc_x = w_x0_ens[ci] if w_x0_ens is not None else None
                    for ai in range(Ka_g):
                        lw_c = torch.log(cw_f[fid, ai].index_select(0, xc_b).clamp_min(1e-6))
                        resp = torch.softmax(lp_s + lw_c, dim=-1)
                        if wc_x is not None:
                            resp = resp * wc_x[:, None]
                        R[fid, ai].index_add_(0, xc_b, resp)
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(R, op=dist.ReduceOp.SUM)
                for ai, av in enumerate(alpha_grid):
                    num = R[:, ai] + av * w_prior.view(1, 1, Ka)
                    w_new = (num / num.sum(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-5)
                    cw_f[:, ai] = w_new / w_new.sum(dim=-1, keepdim=True)

            ev_cw = torch.zeros((2, Ka_g + 1), dtype=torch.float64, device=device)
            for (lp_s, is_f), (_hq, _sc, xc_b, _x1, _m1, _tc, _isf, _gb, _x2, _m2) in zip(lp_sel_chunks, cached_q_chunks):
                fid = 0 if is_f else 1
                ev_cw[fid, 0].add_((-torch.logsumexp(lp_s + lw_prior.view(1, Ka), dim=-1)).sum(dtype=torch.float64))
                for ai in range(Ka_g):
                    lw_o = torch.log(cw_f[1 - fid, ai].index_select(0, xc_b).clamp_min(1e-6))
                    ev_cw[fid, 1 + ai].add_((-torch.logsumexp(lp_s + lw_o, dim=-1)).sum(dtype=torch.float64))
            if world > 1 and dist.is_initialized():
                dist.all_reduce(ev_cw, op=dist.ReduceOp.SUM)
            ev_np = ev_cw.cpu().numpy()
            bpb_f0 = ev_np[0] * inv_ln2 / float(fb)
            bpb_f1 = ev_np[1] * inv_ln2 / float(vb)
            bpb_p = (ev_np[0] + ev_np[1]) * inv_ln2 / float(fb + vb)
            best_ai = int(np.argmin(bpb_p[1:]))
            alpha_star = float(alpha_grid[best_ai])
            g_f0 = float(bpb_f0[0] - bpb_f0[1 + best_ai])
            g_f1 = float(bpb_f1[0] - bpb_f1[1 + best_ai])
            g_p = float(bpb_p[0] - bpb_p[1 + best_ai])
            base_cw_p = float(bpb_p[0])
            oos_cw_p = float(bpb_p[1 + best_ai])

            # If hybrid `sel_beta_geo > 0`, verify exact hybrid linear+PoE OOS gain on BOTH folds!
            if sel_beta_geo > 1e-6 and g_p > 0.0:
                bg = float(sel_beta_geo)
                pure_geo = (bg >= 1.0 - 1e-6)
                log_1m_bg = 0.0 if pure_geo else math.log(max(1e-12, 1.0 - bg))
                log_bg = math.log(max(1e-12, bg))
                ev_hyb = torch.zeros((2, 2), dtype=torch.float64, device=device)  # [fold, 0=global|1=ctx_w]
                lw_act_l = [math.log(wv) for wv in w_act]
                for hq_tuple, sc_tuple, xc_b, _x1_b, _m1_b, tc_b, is_fit_b, _g_b, _x2_b, _m2_b in cached_q_chunks:
                    fid = 0 if is_fit_b else 1
                    cw_o = cw_f[1 - fid, best_ai].index_select(0, xc_b)  # [mc, Ka]
                    lcw_o = torch.log(cw_o.clamp_min(1e-6))
                    lp_lin_g = None
                    lp_lin_c = None
                    z_geo_g = None
                    z_geo_c = None
                    for pos_a, mk in enumerate(active_ks):
                        hkq_b = hq_tuple[mk]
                        zk = torch.mm(hkq_b, W_t_list[mk], out_dtype=torch.float32) if use_fp32_mm else (hkq_b.float() @ W_t_list[mk])
                        if hb_list[mk] is not None:
                            zk.add_(hb_list[mk])
                        if sc_tuple[mk] is not None:
                            zk.mul_(sc_tuple[mk].unsqueeze(-1))
                        it_k = sel_inv_taus[mk]
                        if abs(it_k - 1.0) > 1e-6:
                            zk.mul_(it_k)
                        zk.sub_(torch.logsumexp(zk, dim=-1, keepdim=True))
                        lp_tk = zk.gather(1, tc_b[:, None])[:, 0]
                        lg_k = lp_tk + lw_act_l[pos_a]
                        lc_k = lp_tk + lcw_o[:, pos_a]
                        lp_lin_g = lg_k if lp_lin_g is None else torch.logaddexp(lp_lin_g, lg_k)
                        lp_lin_c = lc_k if lp_lin_c is None else torch.logaddexp(lp_lin_c, lc_k)
                        wc_k = cw_o[:, pos_a : pos_a + 1]
                        if z_geo_g is None:
                            z_geo_g = zk * w_act[pos_a]
                            z_geo_c = zk * wc_k
                        else:
                            z_geo_g.add_(zk, alpha=w_act[pos_a])
                            z_geo_c.addcmul_(zk, wc_k)
                        del zk
                    lp_geo_g = z_geo_g.gather(1, tc_b[:, None])[:, 0] - torch.logsumexp(z_geo_g, dim=-1)
                    lp_geo_c = z_geo_c.gather(1, tc_b[:, None])[:, 0] - torch.logsumexp(z_geo_c, dim=-1)
                    del z_geo_g, z_geo_c
                    if pure_geo:
                        nll_g = -lp_geo_g
                        nll_c = -lp_geo_c
                    else:
                        nll_g = -torch.logaddexp(lp_lin_g + log_1m_bg, lp_geo_g + log_bg)
                        nll_c = -torch.logaddexp(lp_lin_c + log_1m_bg, lp_geo_c + log_bg)
                    ev_hyb[fid, 0].add_(nll_g.sum(dtype=torch.float64))
                    ev_hyb[fid, 1].add_(nll_c.sum(dtype=torch.float64))
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(ev_hyb, op=dist.ReduceOp.SUM)
                eh_np = ev_hyb.cpu().numpy()
                g_f0 = float((eh_np[0, 0] - eh_np[0, 1]) * inv_ln2 / float(fb))
                g_f1 = float((eh_np[1, 0] - eh_np[1, 1]) * inv_ln2 / float(vb))
                base_cw_p = float((eh_np[0, 0] + eh_np[1, 0]) * inv_ln2 / float(fb + vb))
                oos_cw_p = float((eh_np[0, 1] + eh_np[1, 1]) * inv_ln2 / float(fb + vb))
                g_p = float(base_cw_p - oos_cw_p)

            ctx_w_info.update({
                "alpha": alpha_star,
                "base_bpb": round(base_cw_p, 6),
                "oos_bpb": round(oos_cw_p, 6),
                "gain_f0": round(g_f0, 6),
                "gain_f1": round(g_f1, 6),
                "gain_pool": round(g_p, 6),
            })
            if g_f0 >= 5e-5 and g_f1 >= 5e-5 and g_p >= 1e-4:
                cw_cv_sel = (cw_f[0, best_ai].detach().clone(), cw_f[1, best_ai].detach().clone())
                cw_full_act = (0.5 * (cw_f[0, best_ai] + cw_f[1, best_ai])).clone()
                for _ in range(12):
                    R1 = torch.zeros((V_sz, Ka), dtype=torch.float32, device=device)
                    for ci, ((lp_s, _is_f), (_hq, _sc, xc_b, _x1, _m1, _tc, _isf, _gb, _x2, _m2)) in enumerate(zip(lp_sel_chunks, cached_q_chunks)):
                        lw_c = torch.log(cw_full_act.index_select(0, xc_b).clamp_min(1e-6))
                        resp = torch.softmax(lp_s + lw_c, dim=-1)
                        if w_x0_ens is not None:
                            resp = resp * w_x0_ens[ci][:, None]
                        R1.index_add_(0, xc_b, resp)
                    if world > 1 and dist.is_initialized():
                        dist.all_reduce(R1, op=dist.ReduceOp.SUM)
                    num = R1 + alpha_star * w_prior.view(1, Ka)
                    w_new = (num / num.sum(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-5)
                    cw_full_act = w_new / w_new.sum(dim=-1, keepdim=True)
                cw_full_act_sel = cw_full_act.detach().clone()
                cw_full_k = torch.zeros((V_sz, K), dtype=torch.float32, device="cpu")
                cw_act_cpu = cw_full_act.detach().cpu()
                for pos_a, mk in enumerate(active_ks):
                    cw_full_k[:, mk] = cw_act_cpu[:, pos_a]
                if ctx_w_out_box is not None:
                    ctx_w_out_box.clear()
                    ctx_w_out_box.append(cw_full_k)
                ctx_w_info.update({
                    "accepted": True,
                    "w_std": round(float((cw_act_cpu - w_prior.cpu().view(1, Ka)).std().item()), 4),
                })
                sel_ver = float(sel_ver - g_f1)
                accepted_mode = f"{accepted_mode}+ctxw"
            del cw_f
        lp_sel_chunks.clear()

        # Stage 4: Leak-free 2-fold OOS-gated Post-Ensemble Static Readout Calibration (`ens_delta_b`, `ens_s1`, `ens_s2`)
        post_cal_info = {"enabled": bool(use_post_ens_cal and len(active_ks) >= 2), "accepted": False, "cal_rcap": float(cal_rcap)}
        if use_post_ens_cal and len(active_ks) >= 2:
            inv_ln2 = 1.0 / math.log(2.0)
            btot_e = fb + vb
            bg_e = float(sel_beta_geo)
            use_g_e = (bg_e > 1e-6)
            pure_g_e = (bg_e >= 1.0 - 1e-6)
            log_1m_e = 0.0 if pure_g_e else math.log(max(1e-12, 1.0 - bg_e))
            log_b_e = math.log(max(1e-12, bg_e))
            lw_act_e = [math.log(wv) for wv in w_act]

            def _build_ens_lp(ch, cw_mat):
                hq_t, sc_t, xc_b = ch[0], ch[1], ch[2]
                cw_c = cw_mat.index_select(0, xc_b) if cw_mat is not None else None
                lcw_c = torch.log(cw_c.clamp_min(1e-6)) if cw_c is not None else None
                acc_l = None
                acc_g = None
                for pos_a, mk in enumerate(active_ks):
                    hkq_b = hq_t[mk]
                    zk = torch.mm(hkq_b, W_t_list[mk], out_dtype=torch.float32) if use_fp32_mm else (hkq_b.float() @ W_t_list[mk])
                    if hb_list[mk] is not None:
                        zk.add_(hb_list[mk])
                    if sc_t[mk] is not None:
                        zk.mul_(sc_t[mk].unsqueeze(-1))
                    it_k = sel_inv_taus[mk]
                    if abs(it_k - 1.0) > 1e-6:
                        zk.mul_(it_k)
                    zk.sub_(torch.logsumexp(zk, dim=-1, keepdim=True))
                    if use_g_e:
                        if cw_c is not None:
                            wk_v = cw_c[:, pos_a : pos_a + 1]
                            lwk_v = lcw_c[:, pos_a : pos_a + 1]
                            if pos_a == 0:
                                acc_g = zk * wk_v
                                if not pure_g_e:
                                    acc_l = zk + lwk_v
                            else:
                                acc_g.addcmul_(zk, wk_v)
                                if not pure_g_e:
                                    torch.logaddexp(acc_l, zk + lwk_v, out=acc_l)
                        else:
                            wk_f = float(w_act[pos_a])
                            lwk_f = lw_act_e[pos_a]
                            if pos_a == 0:
                                acc_g = zk * wk_f
                                if not pure_g_e:
                                    acc_l = zk + lwk_f
                            else:
                                acc_g.add_(zk, alpha=wk_f)
                                if not pure_g_e:
                                    torch.logaddexp(acc_l, zk + lwk_f, out=acc_l)
                    else:
                        if lcw_c is not None:
                            zk.add_(lcw_c[:, pos_a : pos_a + 1])
                        else:
                            zk.add_(lw_act_e[pos_a])
                        if pos_a == 0:
                            acc_l = zk
                        else:
                            torch.logaddexp(acc_l, zk, out=acc_l)
                    del zk
                if use_g_e:
                    acc_g.sub_(torch.logsumexp(acc_g, dim=-1, keepdim=True))
                    if pure_g_e:
                        return acc_g
                    torch.logaddexp(acc_l.add_(log_1m_e), acc_g.add_(log_b_e), out=acc_l)
                    del acc_g
                return acc_l

            n_rank_toks = sum(int(ch[2].numel()) for ch in cached_q_chunks)
            can_cache_lp = (n_rank_toks * V_sz * 4 <= 2_500_000_000)
            ens_lp_cv = (
                [
                    _build_ens_lp(ch, cw_cv_sel[1 - (0 if ch[6] else 1)] if cw_cv_sel is not None else None)
                    for ch in cached_q_chunks
                ]
                if can_cache_lp
                else None
            )
            cv_db_oos = None
            cv_s1_oos = None
            cv_s2_oos = None

            def _get_cv_z(ci: int, ch):
                if ens_lp_cv is not None:
                    return ens_lp_cv[ci]
                fid = 0 if ch[6] else 1
                z = _build_ens_lp(ch, cw_cv_sel[1 - fid] if cw_cv_sel is not None else None)
                if cv_db_oos is not None:
                    z.add_(cv_db_oos[1 - fid])
                if cv_s1_oos is not None:
                    z.mul_(cv_s1_oos[1 - fid].index_select(0, ch[2]).unsqueeze(-1))
                if cv_s2_oos is not None:
                    st2 = cv_s2_oos[1 - fid].index_select(0, ch[3])
                    st2 = torch.where(ch[4], st2, torch.ones_like(st2))
                    z.mul_(st2.unsqueeze(-1))
                return z

            # Stage 4a: Post-ensemble `ens_delta_b[V]` (strictly 2-fold OOS + rcap)
            lam_grid_e = (2.0, 4.0, 8.0, 24.0, 64.0, 192.0, 512.0)
            Kl_e = len(lam_grid_e)
            w_db_e = _compute_rcap_weights(
                cached_q_chunks, lambda ch: ch[5], lambda _ch: None, lambda ch: ch[7],
                n_groups, V_sz, cal_rcap, device, world,
            )
            db_f_e = torch.zeros((2, Kl_e, V_sz), dtype=torch.float32, device=device)
            for _ in range(4):
                GH_db = torch.zeros((2, 2, Kl_e, V_sz), dtype=torch.float32, device=device)
                for ci, ch in enumerate(cached_q_chunks):
                    tc = ch[5]
                    fid = 0 if ch[6] else 1
                    z = _get_cv_z(ci, ch)
                    wc = w_db_e[ci] if w_db_e is not None else None
                    neg_w = (-wc) if wc is not None else torch.full((tc.numel(),), -1.0, dtype=torch.float32, device=device)
                    for kl in range(Kl_e):
                        p = torch.softmax(z + db_f_e[fid, kl], dim=-1)
                        if wc is not None:
                            pw = p * wc[:, None]
                            GH_db[0, fid, kl].add_(pw.sum(dim=0))
                            GH_db[0, fid, kl].index_add_(0, tc, neg_w)
                            GH_db[1, fid, kl].add_((pw * (1.0 - p)).sum(dim=0))
                            del pw
                        else:
                            GH_db[0, fid, kl].add_(p.sum(dim=0))
                            GH_db[0, fid, kl].index_add_(0, tc, neg_w)
                            GH_db[1, fid, kl].add_((p * (1.0 - p)).sum(dim=0))
                        del p
                    if ens_lp_cv is None:
                        del z
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(GH_db, op=dist.ReduceOp.SUM)
                for kl, lamv in enumerate(lam_grid_e):
                    g = GH_db[0, :, kl] + lamv * db_f_e[:, kl]
                    h_d = GH_db[1, :, kl] + lamv
                    db_f_e[:, kl] = (db_f_e[:, kl] - (g / h_d.clamp(min=1e-6)).clamp(-0.50, 0.50)).clamp(-2.50, 2.50)

            ev_dbe = torch.zeros((2, Kl_e + 1), dtype=torch.float64, device=device)
            for ci, ch in enumerate(cached_q_chunks):
                tc = ch[5]
                fid = 0 if ch[6] else 1
                z = _get_cv_z(ci, ch)
                z_y = z.gather(1, tc[:, None])[:, 0]
                ev_dbe[fid, 0].add_((torch.logsumexp(z, dim=-1) - z_y).sum(dtype=torch.float64))
                for kl in range(Kl_e):
                    db_o = db_f_e[1 - fid, kl]
                    ev_dbe[fid, 1 + kl].add_((torch.logsumexp(z + db_o, dim=-1) - (z_y + db_o.index_select(0, tc))).sum(dtype=torch.float64))
                if ens_lp_cv is None:
                    del z
            if world > 1 and dist.is_initialized():
                dist.all_reduce(ev_dbe, op=dist.ReduceOp.SUM)
            ev_np = ev_dbe.cpu().numpy()
            b0_e = ev_np[0] * inv_ln2 / float(fb)
            b1_e = ev_np[1] * inv_ln2 / float(vb)
            bp_e = (ev_np[0] + ev_np[1]) * inv_ln2 / float(btot_e)
            best_kl_e = int(np.argmin(bp_e[1:]))
            lam_star_e = float(lam_grid_e[best_kl_e])
            gdb_f0 = float(b0_e[0] - b0_e[1 + best_kl_e])
            gdb_f1 = float(b1_e[0] - b1_e[1 + best_kl_e])
            gdb_p = float(bp_e[0] - bp_e[1 + best_kl_e])
            acc_db_e = bool(gdb_f0 >= 5e-5 and gdb_f1 >= 5e-5 and gdb_p >= 1e-4)
            post_cal_info["ens_delta_b"] = {
                "accepted": acc_db_e, "lam": lam_star_e,
                "gain_f0": round(gdb_f0, 6), "gain_f1": round(gdb_f1, 6), "gain_pool": round(gdb_p, 6),
            }
            if acc_db_e:
                cv_db_oos = db_f_e[:, best_kl_e].detach().clone()
                if ens_lp_cv is not None:
                    for ci, ch in enumerate(cached_q_chunks):
                        ens_lp_cv[ci].add_(cv_db_oos[1 - (0 if ch[6] else 1)])
            del db_f_e

            hier_maps_e = _build_token_hier_maps(ctok, canon_lut, V_sz, device)

            def _newton_post_level(get_z_fn, owns_z: bool, idx_fn, mask_fn, w_sc_e, n_b: int, map_fn, prior_val, m0_v: float, steps: int, clamp_lo: float, clamp_hi: float, split_folds: bool):
                if split_folds:
                    s_cur = (
                        prior_val.clone()
                        if isinstance(prior_val, torch.Tensor)
                        else torch.full((2, n_b), float(prior_val), dtype=torch.float32, device=device)
                    )
                else:
                    s_cur = (
                        prior_val.clone()
                        if isinstance(prior_val, torch.Tensor)
                        else torch.full((n_b,), float(prior_val), dtype=torch.float32, device=device)
                    )
                for _ in range(steps):
                    GH_l = torch.zeros((2, 2, n_b) if split_folds else (2, n_b), dtype=torch.float32, device=device)
                    for ci, ch in enumerate(cached_q_chunks):
                        tc = ch[5]
                        fid = 0 if ch[6] else 1
                        idx_c = idx_fn(ch)
                        msk_c = mask_fn(ch)
                        if msk_c is not None and not bool(msk_c.any().item()):
                            continue
                        z = get_z_fn(ci, ch)
                        wc = w_sc_e[ci] if w_sc_e is not None else None
                        if msk_c is not None and not bool(msk_c.all().item()):
                            z_m = z[msk_c]
                            tc_m = tc[msk_c]
                            idx_m = idx_c[msk_c]
                            wc_m = wc[msk_c] if wc is not None else None
                        else:
                            z_m = z
                            tc_m = tc
                            idx_m = idx_c
                            wc_m = wc
                        if map_fn is not None:
                            idx_m = map_fn(idx_m)
                        z_y = z_m.gather(1, tc_m[:, None])[:, 0]
                        st = (s_cur[fid] if split_folds else s_cur).index_select(0, idx_m)
                        p = torch.softmax(z_m * st[:, None], dim=-1)
                        p.mul_(z_m)
                        ez = p.sum(dim=-1)
                        p.mul_(z_m)
                        ez2 = p.sum(dim=-1)
                        del p
                        if owns_z:
                            del z
                        var_z = (ez2 - ez * ez).clamp(min=0.0)
                        g_i = ez - z_y
                        if wc_m is not None:
                            g_i = g_i * wc_m
                            var_z = var_z * wc_m
                        if split_folds:
                            GH_l[0, fid].index_add_(0, idx_m, g_i)
                            GH_l[1, fid].index_add_(0, idx_m, var_z)
                        else:
                            GH_l[0].index_add_(0, idx_m, g_i)
                            GH_l[1].index_add_(0, idx_m, var_z)
                    if world > 1 and dist.is_initialized():
                        dist.all_reduce(GH_l, op=dist.ReduceOp.SUM)
                    g_l = GH_l[0] + m0_v * (s_cur - prior_val)
                    h_l = GH_l[1] + m0_v
                    s_cur = (s_cur - (g_l / h_l.clamp(min=1e-6)).clamp(-0.35, 0.35)).clamp(clamp_lo, clamp_hi)
                return s_cur

            def _cv_post_scale(idx_fn, mask_fn, w_sc_e, m0s_st, clamp_lo, clamp_hi):
                m0s_l = [float(x) for x in m0s_st]
                Km_e = len(m0s_l)
                use_hier_e = (hier_maps_e is not None)
                prior_hier_e = None
                if use_hier_e:
                    len_grp_e, canon_map_e = hier_maps_e
                    m0_len_e, m0_canon_e = 64.0, 24.0
                    s_len_e = _newton_post_level(
                        _get_cv_z, ens_lp_cv is None, idx_fn, mask_fn, w_sc_e,
                        5, lambda ix: len_grp_e.index_select(0, ix), 1.0, m0_len_e, 4, clamp_lo, clamp_hi, True,
                    )
                    prior_len_e = s_len_e.index_select(1, len_grp_e)
                    s_canon_e = _newton_post_level(
                        _get_cv_z, ens_lp_cv is None, idx_fn, mask_fn, w_sc_e,
                        V_sz, lambda ix: canon_map_e.index_select(0, ix), prior_len_e, m0_canon_e, 4, clamp_lo, clamp_hi, True,
                    )
                    prior_hier_e = s_canon_e.index_select(1, canon_map_e)
                    del s_len_e, prior_len_e, s_canon_e

                K_fit_e = (2 * Km_e) if use_hier_e else Km_e
                K_eval_e = (2 * Km_e + 1) if use_hier_e else Km_e
                s_f = torch.ones((2, K_fit_e, V_sz), dtype=torch.float32, device=device)
                if use_hier_e:
                    s_f[:, Km_e : 2 * Km_e, :] = prior_hier_e[:, None, :]
                for _ in range(6):
                    GH = torch.zeros((2, 2, K_fit_e, V_sz), dtype=torch.float32, device=device)
                    for ci, ch in enumerate(cached_q_chunks):
                        tc = ch[5]
                        fid = 0 if ch[6] else 1
                        idx_c = idx_fn(ch)
                        msk_c = mask_fn(ch)
                        if msk_c is not None and not bool(msk_c.any().item()):
                            continue
                        z = _get_cv_z(ci, ch)
                        wc = w_sc_e[ci] if w_sc_e is not None else None
                        if msk_c is not None and not bool(msk_c.all().item()):
                            z_m = z[msk_c]
                            tc_m = tc[msk_c]
                            idx_m = idx_c[msk_c]
                            wc_m = wc[msk_c] if wc is not None else None
                        else:
                            z_m = z
                            tc_m = tc
                            idx_m = idx_c
                            wc_m = wc
                        z_y = z_m.gather(1, tc_m[:, None])[:, 0]
                        for kc in range(K_fit_e):
                            st = s_f[fid, kc].index_select(0, idx_m)
                            p = torch.softmax(z_m * st[:, None], dim=-1)
                            p.mul_(z_m)
                            ez = p.sum(dim=-1)
                            p.mul_(z_m)
                            ez2 = p.sum(dim=-1)
                            del p
                            var_z = (ez2 - ez * ez).clamp(min=0.0)
                            g_i = ez - z_y
                            if wc_m is not None:
                                g_i = g_i * wc_m
                                var_z = var_z * wc_m
                            GH[0, fid, kc].index_add_(0, idx_m, g_i)
                            GH[1, fid, kc].index_add_(0, idx_m, var_z)
                        if ens_lp_cv is None:
                            del z
                    if world > 1 and dist.is_initialized():
                        dist.all_reduce(GH, op=dist.ReduceOp.SUM)
                    for km, m0v in enumerate(m0s_l):
                        g = GH[0, :, km] + m0v * (s_f[:, km] - 1.0)
                        h_d = GH[1, :, km] + m0v
                        s_f[:, km] = (s_f[:, km] - (g / h_d.clamp(min=1e-6)).clamp(-0.35, 0.35)).clamp(clamp_lo, clamp_hi)
                        if use_hier_e:
                            kh = Km_e + km
                            gh = GH[0, :, kh] + m0v * (s_f[:, kh] - prior_hier_e)
                            hh = GH[1, :, kh] + m0v
                            s_f[:, kh] = (s_f[:, kh] - (gh / hh.clamp(min=1e-6)).clamp(-0.35, 0.35)).clamp(clamp_lo, clamp_hi)

                ev_s = torch.zeros((2, K_eval_e + 1), dtype=torch.float64, device=device)
                for ci, ch in enumerate(cached_q_chunks):
                    tc = ch[5]
                    fid = 0 if ch[6] else 1
                    idx_c = idx_fn(ch)
                    msk_c = mask_fn(ch)
                    z = _get_cv_z(ci, ch)
                    z_y = z.gather(1, tc[:, None])[:, 0]
                    ev_s[fid, 0].add_((torch.logsumexp(z, dim=-1) - z_y).sum(dtype=torch.float64))
                    for kc in range(K_fit_e):
                        st = s_f[1 - fid, kc].index_select(0, idx_c)
                        if msk_c is not None:
                            st = torch.where(msk_c, st, torch.ones_like(st))
                        ev_s[fid, 1 + kc].add_((torch.logsumexp(z * st[:, None], dim=-1) - z_y * st).sum(dtype=torch.float64))
                    if use_hier_e:
                        st_p = prior_hier_e[1 - fid].index_select(0, idx_c)
                        if msk_c is not None:
                            st_p = torch.where(msk_c, st_p, torch.ones_like(st_p))
                        ev_s[fid, 1 + K_fit_e].add_((torch.logsumexp(z * st_p[:, None], dim=-1) - z_y * st_p).sum(dtype=torch.float64))
                    if ens_lp_cv is None:
                        del z
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(ev_s, op=dist.ReduceOp.SUM)
                ev_np_s = ev_s.cpu().numpy()
                bs0 = ev_np_s[0] * inv_ln2 / float(fb)
                bs1 = ev_np_s[1] * inv_ln2 / float(vb)
                bsp = (ev_np_s[0] + ev_np_s[1]) * inv_ln2 / float(btot_e)
                best_kc = int(np.argmin(bsp[1:]))
                if not use_hier_e or best_kc < Km_e:
                    h_mode_e = "flat"
                    m0_star = float(m0s_l[best_kc])
                elif best_kc < 2 * Km_e:
                    h_mode_e = "hier3"
                    m0_star = float(m0s_l[best_kc - Km_e])
                else:
                    h_mode_e = "hier2"
                    m0_star = float("inf")
                gs_f0 = float(bs0[0] - bs0[1 + best_kc])
                gs_f1 = float(bs1[0] - bs1[1 + best_kc])
                gs_p = float(bsp[0] - bsp[1 + best_kc])
                acc_s = bool(gs_f0 >= 5e-5 and gs_f1 >= 5e-5 and gs_p >= 1e-4)
                st_info = {
                    "accepted": acc_s, "hier_mode": h_mode_e,
                    "m0": (None if not math.isfinite(m0_star) else m0_star),
                    "gain_f0": round(gs_f0, 6), "gain_f1": round(gs_f1, 6), "gain_pool": round(gs_p, 6),
                }
                if acc_s:
                    s_best = (
                        prior_hier_e.detach().clone()
                        if h_mode_e == "hier2"
                        else s_f[:, best_kc].detach().clone()
                    )
                else:
                    s_best = None
                del s_f
                if prior_hier_e is not None:
                    del prior_hier_e
                return acc_s, m0_star, h_mode_e, s_best, st_info, gs_f1

            # Stage 4b: Post-ensemble `ens_s1[ids[t]]`
            acc_s1_e, m0_s1_e, hm_s1_e, s1_oos_e, s1_info_e, gs1_f1 = _cv_post_scale(
                lambda ch: ch[2], lambda _ch: None, w_x0_ens,
                (8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0), 0.45, 2.20,
            )
            post_cal_info["ens_s1"] = s1_info_e
            if acc_s1_e:
                cv_s1_oos = s1_oos_e
                if ens_lp_cv is not None:
                    for ci, ch in enumerate(cached_q_chunks):
                        ens_lp_cv[ci].mul_(cv_s1_oos[1 - (0 if ch[6] else 1)].index_select(0, ch[2]).unsqueeze(-1))

            # Stage 4c: Post-ensemble `ens_s2[ids[t-1]]` (`<eos>`-masked)
            w_x1_ens = _compute_rcap_weights(
                cached_q_chunks, lambda ch: ch[3], lambda ch: ch[4], lambda ch: ch[7],
                n_groups, V_sz, cal_rcap, device, world,
            )
            acc_s2_e, m0_s2_e, hm_s2_e, s2_oos_e, s2_info_e, gs2_f1 = _cv_post_scale(
                lambda ch: ch[3], lambda ch: ch[4], w_x1_ens,
                (8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0), 0.55, 1.80,
            )
            post_cal_info["ens_s2"] = s2_info_e
            if acc_s2_e:
                cv_s2_oos = s2_oos_e
                if ens_lp_cv is not None:
                    for ci, ch in enumerate(cached_q_chunks):
                        st2 = cv_s2_oos[1 - (0 if ch[6] else 1)].index_select(0, ch[3])
                        st2 = torch.where(ch[4], st2, torch.ones_like(st2))
                        ens_lp_cv[ci].mul_(st2.unsqueeze(-1))

            # Stage 4d: Post-ensemble `ens_s3[ids[t-2]]` (`<eos>`-masked)
            w_x2_ens = _compute_rcap_weights(
                cached_q_chunks, lambda ch: ch[8], lambda ch: ch[9], lambda ch: ch[7],
                n_groups, V_sz, cal_rcap, device, world,
            )
            acc_s3_e, m0_s3_e, hm_s3_e, _s3_oos_e, s3_info_e, gs3_f1 = _cv_post_scale(
                lambda ch: ch[8], lambda ch: ch[9], w_x2_ens,
                (16.0, 32.0, 64.0, 128.0, 256.0, 512.0), 0.60, 1.70,
            )
            post_cal_info["ens_s3"] = s3_info_e

            if ens_lp_cv is not None:
                ens_lp_cv.clear()
                ens_lp_cv = None

            # Final exact full-holdout refit for accepted Stage 4 components (using final `cw_full_act_sel`)
            if acc_db_e or acc_s1_e or acc_s2_e or acc_s3_e:
                ens_lp_fin = (
                    [_build_ens_lp(ch, cw_full_act_sel) for ch in cached_q_chunks]
                    if can_cache_lp
                    else None
                )
                post_dict = {}
                db_fin = None
                s1_fin = None
                s2_fin = None

                def _get_fin_z(ci: int, ch):
                    if ens_lp_fin is not None:
                        return ens_lp_fin[ci]
                    z = _build_ens_lp(ch, cw_full_act_sel)
                    if db_fin is not None:
                        z.add_(db_fin)
                    if s1_fin is not None:
                        z.mul_(s1_fin.index_select(0, ch[2]).unsqueeze(-1))
                    if s2_fin is not None:
                        st2 = s2_fin.index_select(0, ch[3])
                        st2 = torch.where(ch[4], st2, torch.ones_like(st2))
                        z.mul_(st2.unsqueeze(-1))
                    return z

                if acc_db_e:
                    db_full = torch.zeros(V_sz, dtype=torch.float32, device=device)
                    for _ in range(4):
                        GH1 = torch.zeros((2, V_sz), dtype=torch.float32, device=device)
                        for ci, ch in enumerate(cached_q_chunks):
                            tc = ch[5]
                            z = _get_fin_z(ci, ch)
                            p = torch.softmax(z + db_full, dim=-1)
                            if ens_lp_fin is None:
                                del z
                            wc = w_db_e[ci] if w_db_e is not None else None
                            if wc is not None:
                                pw = p * wc[:, None]
                                GH1[0].add_(pw.sum(dim=0))
                                GH1[0].index_add_(0, tc, -wc)
                                GH1[1].add_((pw * (1.0 - p)).sum(dim=0))
                                del pw
                            else:
                                neg_ones = torch.full((tc.numel(),), -1.0, dtype=torch.float32, device=device)
                                GH1[0].add_(p.sum(dim=0))
                                GH1[0].index_add_(0, tc, neg_ones)
                                GH1[1].add_((p * (1.0 - p)).sum(dim=0))
                            del p
                        if world > 1 and dist.is_initialized():
                            dist.all_reduce(GH1, op=dist.ReduceOp.SUM)
                        g = GH1[0] + lam_star_e * db_full
                        h_d = GH1[1] + lam_star_e
                        db_full = (db_full - (g / h_d.clamp(min=1e-6)).clamp(-0.50, 0.50)).clamp(-2.50, 2.50)
                    db_fin = db_full
                    if ens_lp_fin is not None:
                        for ci in range(len(ens_lp_fin)):
                            ens_lp_fin[ci].add_(db_fin)
                    post_dict["delta_b"] = db_fin.detach().cpu()
                    post_cal_info["ens_delta_b"]["db_std"] = round(float(db_fin.std().item()), 4)

                def _refit_post_scale(idx_fn, mask_fn, w_sc_e, m0_st, hm_st, clamp_lo, clamp_hi):
                    if hm_st == "flat" or hier_maps_e is None:
                        return _newton_post_level(
                            _get_fin_z, ens_lp_fin is None, idx_fn, mask_fn, w_sc_e,
                            V_sz, None, 1.0, m0_st, 6, clamp_lo, clamp_hi, False,
                        )
                    len_grp_e, canon_map_e = hier_maps_e
                    m0_len_e, m0_canon_e = 64.0, 24.0
                    s_len_f = _newton_post_level(
                        _get_fin_z, ens_lp_fin is None, idx_fn, mask_fn, w_sc_e,
                        5, lambda ix: len_grp_e.index_select(0, ix), 1.0, m0_len_e, 4, clamp_lo, clamp_hi, False,
                    )
                    prior_len_f = s_len_f.index_select(0, len_grp_e)
                    s_canon_f = _newton_post_level(
                        _get_fin_z, ens_lp_fin is None, idx_fn, mask_fn, w_sc_e,
                        V_sz, lambda ix: canon_map_e.index_select(0, ix), prior_len_f, m0_canon_e, 4, clamp_lo, clamp_hi, False,
                    )
                    prior_hier_f = s_canon_f.index_select(0, canon_map_e)
                    del s_len_f, prior_len_f, s_canon_f
                    if hm_st == "hier2":
                        return prior_hier_f
                    s_fin = _newton_post_level(
                        _get_fin_z, ens_lp_fin is None, idx_fn, mask_fn, w_sc_e,
                        V_sz, None, prior_hier_f, m0_st, 6, clamp_lo, clamp_hi, False,
                    )
                    del prior_hier_f
                    return s_fin

                if acc_s1_e:
                    s1_fin = _refit_post_scale(lambda ch: ch[2], lambda _ch: None, w_x0_ens, m0_s1_e, hm_s1_e, 0.45, 2.20)
                    if ens_lp_fin is not None:
                        for ci, ch in enumerate(cached_q_chunks):
                            ens_lp_fin[ci].mul_(s1_fin.index_select(0, ch[2]).unsqueeze(-1))
                    post_dict["s1"] = s1_fin.detach().cpu()
                    post_cal_info["ens_s1"]["s_std"] = round(float(s1_fin.std().item()), 4)

                if acc_s2_e:
                    s2_fin = _refit_post_scale(lambda ch: ch[3], lambda ch: ch[4], w_x1_ens, m0_s2_e, hm_s2_e, 0.55, 1.80)
                    if ens_lp_fin is not None:
                        for ci, ch in enumerate(cached_q_chunks):
                            st2 = s2_fin.index_select(0, ch[3])
                            st2 = torch.where(ch[4], st2, torch.ones_like(st2))
                            ens_lp_fin[ci].mul_(st2.unsqueeze(-1))
                    post_dict["s2"] = s2_fin.detach().cpu()
                    post_cal_info["ens_s2"]["s_std"] = round(float(s2_fin.std().item()), 4)

                if acc_s3_e:
                    s3_fin = _refit_post_scale(lambda ch: ch[8], lambda ch: ch[9], w_x2_ens, m0_s3_e, hm_s3_e, 0.60, 1.70)
                    post_dict["s3"] = s3_fin.detach().cpu()
                    post_cal_info["ens_s3"]["s_std"] = round(float(s3_fin.std().item()), 4)

                if ens_lp_fin is not None:
                    ens_lp_fin.clear()
                if post_cal_out_box is not None:
                    post_cal_out_box.clear()
                    post_cal_out_box.append(post_dict)
                post_cal_info["accepted"] = True
                post_cal_info["keys"] = sorted(post_dict.keys())
                sel_ver = float(
                    sel_ver
                    - (gdb_f1 if acc_db_e else 0.0)
                    - (gs1_f1 if acc_s1_e else 0.0)
                    - (gs2_f1 if acc_s2_e else 0.0)
                    - (gs3_f1 if acc_s3_e else 0.0)
                )
                accepted_mode = f"{accepted_mode}+postcal"

        cached_q_chunks.clear()

        for mk, it_k in enumerate(sel_inv_taus):
            if abs(it_k - 1.0) > 1e-6:
                models[mk].lm_head.weight.data.mul_(it_k)
                hb_mk = getattr(models[mk], "head_bias", None)
                if hb_mk is not None:
                    hb_mk.data.mul_(it_k)

        best_single_ver = min(member_ver_bpbs)
        out_info = {
            "enabled": True,
            "k_members": K,
            "accepted_mode": accepted_mode,
            "weights": [round(x, 6) for x in sel_weights],
            "inv_taus": [round(x, 6) for x in sel_inv_taus],
            "beta_geo": round(sel_beta_geo, 4),
            "cand_beta_geo": round(cand_beta_geo, 4),
            "geo_ver_gain_bpb": round(geo_ver_gain, 6),
            "ctx_w": ctx_w_info,
            "post_cal": post_cal_info,
            "cand_joint_weights": [round(float(x), 6) for x in w_tuples[bw_joint]],
            "cand_joint_inv_taus": [round(float(t_grid[ti]), 6) for ti in bt_joint_tuple],
            "member_ver_bpbs": [round(v, 6) for v in member_ver_bpbs],
            "m0_ver_bpb": round(member_ver_bpbs[0], 6),
            "m1_ver_bpb": round(member_ver_bpbs[1], 6),
            "ens_unif_fit_bpb": round(base_fit, 6),
            "ens_unif_ver_bpb": round(base_ver, 6),
            "cand_joint_fit_bpb": round(cand_j_fit, 6),
            "cand_joint_ver_bpb": round(cand_j_ver, 6),
            "selected_ver_bpb": round(sel_ver, 6),
            "ver_gain_vs_unif": round(base_ver - sel_ver, 6),
            "ens_gain_vs_best_single": round(best_single_ver - sel_ver, 6),
            "fit_bytes": fb,
            "ver_bytes": vb,
            "eval_s": round(time.perf_counter() - t0, 2),
        }
        if K >= 3:
            out_info["m2_ver_bpb"] = round(member_ver_bpbs[2], 6)
        return out_info
    finally:
        for mk, m in enumerate(models):
            if was_tr[mk]:
                m.train()

_FUSED_SETUP_CTX = None


def _compute_doc_hashes_arr(arr_u16: np.ndarray, tagger):
    n_t = len(arr_u16)
    if n_t == 0:
        return np.uint64(0), np.uint64(0)
    head = arr_u16[:min(n_t, 4096)]
    end_u = _find_first_asst_pos(head, tagger)
    if end_u < 0 and n_t > 4096:
        head = arr_u16[:min(n_t, 32768)]
        end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return np.uint64(ph), np.uint64(sh)


def _fused_worker_pass1(task):
    w_id, d0, d1 = task
    src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir = _FUSED_SETUP_CTX
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    tok_sh_path = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    n_slice = max(0, d1 - d0)
    lens = np.empty(n_slice, dtype=np.int64)
    phs = np.empty(n_slice, dtype=np.uint64)
    shs = np.empty(n_slice, dtype=np.uint64)
    repo_fbs = [""] * n_slice

    enc = worker_encoder(ctok)
    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_name_str(s) if s else ""
            ids_body = enc(s) if s else []
            n_i = len(ids_body) + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if len(ids_body):
                arr[p_w:p_w + len(ids_body)] = ids_body
                p_w += len(ids_body)
            if he:
                arr[p_w] = eos_id

            ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            ph, sh = _compute_doc_hashes_arr(arr, tagger)

            lens[k_loc] = n_i
            phs[k_loc] = ph
            shs[k_loc] = sh
            tok_buf.append(arr)
            cat_buf.append(c_arr)
            buf_toks += n_i
            if buf_toks >= (4 << 20):
                f_tok.write(np.concatenate(tok_buf).tobytes())
                f_cat.write(np.concatenate(cat_buf).tobytes())
                tok_buf.clear()
                cat_buf.clear()
                buf_toks = 0
        if tok_buf:
            f_tok.write(np.concatenate(tok_buf).tobytes())
            f_cat.write(np.concatenate(cat_buf).tobytes())
    return w_id, lens, phs, shs, repo_fbs


def _fused_worker_merge(task):
    w_id, tok_off_elems, tok_len_elems, tmp_dir = task
    tok_sh_path = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    merged_u16 = os.path.join(tmp_dir, "merged.u16")
    merged_u8 = os.path.join(tmp_dir, "merged_cats.u8")
    if tok_len_elems > 0:
        fd_t = os.open(merged_u16, os.O_WRONLY)
        try:
            with open(tok_sh_path, "rb") as fi:
                cur = int(tok_off_elems) * 2
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_t, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_t)
        fd_c = os.open(merged_u8, os.O_WRONLY)
        try:
            with open(cat_sh_path, "rb") as fi:
                cur = int(tok_off_elems)
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_c, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_c)
    for p in (tok_sh_path, cat_sh_path):
        try:
            os.unlink(p)
        except OSError:
            pass
    return w_id


def assign_shards_from_prompt_hashes(prompt_hashes: np.ndarray, n_shards: int, seed: int):
    n = len(prompt_hashes)
    if n == 0:
        return np.zeros(0, dtype=np.int32), 0, 1
    by_prompt = collections.defaultdict(list)
    for s_i, ph in enumerate(prompt_hashes):
        by_prompt[int(ph)].append(s_i)
    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return np.zeros(n, dtype=np.int32), len(by_prompt), 1
    rng = np.random.default_rng((int(seed), 314159))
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
    return shard_of, len(by_prompt), eff_shards


def split_and_guard_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_ptr_fit: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `ptr_fit_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_ptr_fit) + int(k_val))
        raw_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_tot, seed, seq_len)
        rng_sp = np.random.default_rng((int(seed), 88881))
        shuf = list(raw_hold)
        rng_sp.shuffle(shuf)
        val_docs = sorted(int(x) for x in shuf[:int(k_val)])
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        fit_cands = [
            int(x) for x in shuf[int(k_val):]
            if (not repos[int(x)] or repos[int(x)] not in val_repos)
            and (int(prompt_hashes[int(x)]) not in val_phs)
        ]
        fit_docs = sorted(fit_cands[:int(k_ptr_fit)])
    else:
        # Preserve Stage-1 unseen guarantee: NEVER add docs Stage 1 could have trained on!
        cand_val = [int(d) for d in prev_val if not repos[int(d)] or rc[repos[int(d)]] <= 6]
        val_docs = cand_val if len(cand_val) >= max(4, (len(prev_val) * 3) // 4) else list(prev_val)
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        cand_fit = [
            int(d) for d in prev_fit
            if (not repos[int(d)] or (rc[repos[int(d)]] <= 6 and repos[int(d)] not in val_repos))
            and (int(prompt_hashes[int(d)]) not in val_phs)
        ]
        fit_docs = cand_fit if len(cand_fit) >= max(8, len(prev_fit) // 2) else [
            int(d) for d in prev_fit
            if (not repos[int(d)] or repos[int(d)] not in val_repos)
            and (int(prompt_hashes[int(d)]) not in val_phs)
        ]

    core_hold = set(val_docs) | set(fit_docs)
    hold_repos = {repos[d] for d in core_hold if repos[d] and rc[repos[d]] <= 8}
    hold_phs = {int(prompt_hashes[d]) for d in core_hold}
    train_excl = set(core_hold)
    if hold_repos or hold_phs:
        max_extra = max(32, n // 50)
        extra = 0
        for i in range(n):
            if i in train_excl:
                continue
            if (repos[i] and repos[i] in hold_repos) or (int(prompt_hashes[i]) in hold_phs):
                train_excl.add(i)
                extra += 1
                if extra >= max_extra:
                    break
    return fit_docs, val_docs, train_excl


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        args.data,
    )
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        try:
            os.makedirs(args.out, exist_ok=True)
            if os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass

            # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

            # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores
            t_tok0 = time.perf_counter()
            pre_hold_src = set()
            if (args.val_docs > 0 or args.swa_enable) and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
            ctok = fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                exclude_src_set=pre_hold_src,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
                macro_tok=args.macro_tok,
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0

            # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
            t_retok0 = time.perf_counter()
            tagger = ToolArgsTokenTagger(ctok)
            n_total = len(src_offs)
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
            n_workers = min(64, max(1, n_cpu - 2))

            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
                cal_mb_s = 0.0
            else:
                cal_n = min(n_total, 24)
                cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
                cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
                cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
                tc0 = time.perf_counter()
                for s_cal in cal_texts:
                    ctok.encode(s_cal)
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * n_workers * 0.72)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))

            doc_indices = (
                np.linspace(0, n_total - 1, n_use, dtype=np.int64)
                if n_use < n_total
                else np.arange(n_total, dtype=np.int64)
            )
            eff_workers = min(n_workers, max(1, len(doc_indices)))
            est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

            bounds = token_bounds(src_offs, doc_indices, eff_workers)
            tasks_p1 = [(w_i, int(bounds[w_i]), int(bounds[w_i + 1])) for w_i in range(eff_workers)]
            _FUSED_SETUP_CTX = (src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir)
            try:
                if eff_workers > 1:
                    mp_ctx = multiprocessing.get_context("fork")
                    pool = mp_ctx.Pool(processes=eff_workers)
                    try:
                        res_p1 = pool.map(_fused_worker_pass1, tasks_p1)
                        res_p1.sort(key=lambda x: x[0])
                        sh_lens = [int(r[1].sum()) for r in res_p1]
                        total_toks = int(sum(sh_lens))
                        with open(os.path.join(tmp_dir, "merged.u16"), "wb") as f_m16:
                            f_m16.truncate(total_toks * 2)
                        with open(os.path.join(tmp_dir, "merged_cats.u8"), "wb") as f_m8:
                            f_m8.truncate(total_toks)
                        sh_offs = np.cumsum([0] + sh_lens[:-1])
                        tasks_p2 = [(w_i, int(sh_offs[w_i]), sh_lens[w_i], tmp_dir) for w_i in range(eff_workers)]
                        pool.map(_fused_worker_merge, tasks_p2)
                    finally:
                        pool.close()
                        pool.join()
                else:
                    res_p1 = [_fused_worker_pass1(tasks_p1[0])]
                    total_toks = int(res_p1[0][1].sum())
                    with open(os.path.join(tmp_dir, "merged.u16"), "wb") as f_m16:
                        f_m16.truncate(total_toks * 2)
                    with open(os.path.join(tmp_dir, "merged_cats.u8"), "wb") as f_m8:
                        f_m8.truncate(total_toks)
                    _fused_worker_merge((0, 0, total_toks, tmp_dir))
            finally:
                _FUSED_SETUP_CTX = None

            flat_lens = np.concatenate([r[1] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.int64)
            prompt_hashes = np.concatenate([r[2] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint64)
            sess_hashes = np.concatenate([r[3] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint64)
            repo_fb_list = []
            for r in res_p1:
                repo_fb_list.extend(r[4])

            ends = np.cumsum(flat_lens)
            starts = np.empty_like(ends)
            if len(ends) > 0:
                starts[0] = 0
                if len(ends) > 1:
                    starts[1:] = ends[:-1]
            offs = np.stack([starts, ends], axis=1) if len(ends) > 0 else np.zeros((0, 2), dtype=np.int64)
            np.save(os.path.join(tmp_dir, "offs.npy"), offs)
            np.save(os.path.join(tmp_dir, "doc_indices.npy"), doc_indices)
            np.save(os.path.join(tmp_dir, "prompt_hashes.npy"), prompt_hashes)
            np.save(os.path.join(tmp_dir, "sess_hashes.npy"), sess_hashes)

            retok_s = round(time.perf_counter() - t_retok0, 2)
            ready_info = {
                "status": "ok",
                "ts": time.time(),
                "tmp_dir": tmp_dir,
                "total_toks": int(total_toks),
                "n_docs": int(len(offs)),
                "n_total_docs": int(n_total),
                "tok_fit_s": round(t_tok_fit, 2),
                "retok_s": retok_s,
                "workers": int(eff_workers),
                "cal_mb_s_1c": round(cal_mb_s, 2),
            }
            tmp_flag = ready_flag + f".tmp.{os.getpid()}"
            with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                json.dump(ready_info, f_rf)
            os.replace(tmp_flag, ready_flag)
        except Exception as exc:
            traceback.print_exc()
            try:
                os.makedirs(args.out, exist_ok=True)
                tmp_flag = ready_flag + f".tmp.{os.getpid()}"
                with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                    json.dump({"status": "failed", "ts": time.time(), "error": f"{type(exc).__name__}: {exc}"}, f_rf)
                os.replace(tmp_flag, ready_flag)
            except Exception:
                pass
            raise
    else:
        meta_scanner = None
        repo_fb_list = None
        t_wait0 = time.perf_counter()
        ready_info = None
        while time.perf_counter() - t_wait0 < 420.0:
            if os.path.isfile(ready_flag):
                try:
                    with open(ready_flag, "r", encoding="utf-8") as f_rf:
                        cand_info = json.load(f_rf)
                    if float(cand_info.get("ts", 0.0)) >= t_start_epoch - 5.0:
                        ready_info = cand_info
                        break
                except Exception:
                    pass
            time.sleep(0.04)
        if ready_info is None:
            raise RuntimeError("Timed out waiting for rank-0 pre-CUDA setup (_setup_ready.json)")
        if ready_info.get("status") == "failed":
            raise RuntimeError(f"Rank-0 pre-CUDA setup failed: {ready_info.get('error', 'unknown')}")
        tmp_dir = str(ready_info["tmp_dir"])
        total_toks = int(ready_info["total_toks"])
        t_tok_fit = float(ready_info["tok_fit_s"])
        ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.load(os.path.join(tmp_dir, "doc_indices.npy"))
        prompt_hashes = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
        sess_hashes = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _build_member_specs(args, raw_budget_s: float = float("inf")):
    """Build sequential pure-static member specs (`auto`, `tri_k3`, `cross_k3`, `hetero_k3`, `hetero_k2`, `single_inkling_unloop`, `single_inkling`, or `single`)."""
    def _gate_groups_for(n_heads: int) -> int:
        gg = int(args.gate_groups)
        return gg if (gg > 0 and n_heads % gg == 0) else 1

    def _inkling_spec(
        idx: int,
        tag: str,
        wf: str,
        raw_frac: float,
        lr_mult: float,
        extra_family: str,
        extra_sources: str,
        seed_off: int,
        data_seed_off: int,
        extra_phase_off: int,
        *,
        layers: int | None = None,
        hidden: int | None = None,
        inter: int | None = None,
        heads: int | None = None,
        kv_heads: int | None = None,
        loop_num_passes: int | None = None,
        full_attn_every: int | None = None,
        ar_block: int | None = None,
    ):
        n_lay = int(args.ink_layers if layers is None else layers)
        n_pass = int(args.ink_loop_passes if loop_num_passes is None else loop_num_passes)
        return {
            "idx": idx,
            "arch": "inkling2",
            "tag": tag,
            "weight_file": wf,
            "raw_frac": max(0.10, float(raw_frac)),
            "lr_mult": float(lr_mult),
            "layers": n_lay,
            "hidden": int(args.ink_hidden if hidden is None else hidden),
            "mlp_dim": int(args.ink_inter if inter is None else inter),
            "heads": int(args.ink_heads if heads is None else heads),
            "kv_heads": int(args.ink_kv_heads if kv_heads is None else kv_heads),
            "gate_groups": 1,
            "rope_theta": 0.0,
            "holo_gammas": "",
            "window_schedule": "",
            "sliding_window_size": int(args.ink_sliding_window),
            "d_rel": int(args.ink_d_rel),
            "rel_extent": int(args.ink_rel_extent),
            "full_attn_every": int(args.ink_full_every if full_attn_every is None else full_attn_every),
            "loop_start": int(args.ink_loop_start) if n_pass > 1 else 0,
            "loop_end": int(args.ink_loop_end) if n_pass > 1 else n_lay,
            "loop_num_passes": n_pass,
            "n_layers_per_attn_res_block": int(args.ink_ar_block if ar_block is None else ar_block),
            "loop_gate_rank": int(args.ink_gate_rank),
            "extra_family": str(extra_family),
            "extra_sources": str(extra_sources),
            "seed_off": int(seed_off),
            "data_seed_off": int(data_seed_off),
            "extra_phase_off": int(extra_phase_off),
        }

    mode = getattr(args, "ensemble_mode", "auto")
    if mode == "auto":
        mode = "single" if (math.isfinite(raw_budget_s) and raw_budget_s <= 5400.0) else "hetero_k3"
        args.ensemble_mode = mode

    if mode == "tri_k3":
        raw_specs = [
            {
                "idx": 0,
                "arch": "mhgau",
                "tag": f"m0_mhgau{int(args.m0_layers)}L",
                "weight_file": "m0.pt",
                "raw_frac": max(0.10, float(args.m0_frac)),
                "lr_mult": float(args.m0_lr_mult),
                "layers": int(args.m0_layers),
                "hidden": int(args.m0_hidden),
                "mlp_dim": int(args.m0_mlp_dim),
                "heads": int(args.m0_heads),
                "kv_heads": int(args.m0_kv_heads),
                "gate_groups": _gate_groups_for(int(args.m0_heads)),
                "rope_theta": float(args.m0_rope_theta),
                "holo_gammas": str(args.m0_holo_gammas),
                "window_schedule": str(args.m0_window_schedule),
                "extra_family": str(args.m0_extra_family),
                "extra_sources": str(args.m0_extra_sources),
                "seed_off": 0,
                "data_seed_off": 0,
                "extra_phase_off": 0,
            },
            _inkling_spec(
                idx=1,
                tag=f"m1_inkling{int(args.ink_unloop_layers)}L_p{int(args.ink_unloop_passes)}",
                wf="m1.pt",
                raw_frac=float(args.ink_unloop_frac),
                lr_mult=float(args.ink_unloop_lr_mult),
                extra_family=str(args.m1_extra_family),
                extra_sources=str(args.m1_extra_sources),
                seed_off=101,
                data_seed_off=5003,
                extra_phase_off=3,
                layers=int(args.ink_unloop_layers),
                hidden=int(args.ink_unloop_hidden),
                inter=int(args.ink_unloop_inter),
                heads=int(args.ink_unloop_heads),
                kv_heads=int(args.ink_unloop_kv_heads),
                loop_num_passes=int(args.ink_unloop_passes),
                full_attn_every=int(args.ink_unloop_full_every),
                ar_block=int(args.ink_unloop_ar_block),
            ),
            _inkling_spec(
                idx=2,
                tag=f"m2_inkling{int(args.ink_layers)}L_p{int(args.ink_loop_passes)}",
                wf="m2.pt",
                raw_frac=float(args.ink_frac),
                lr_mult=float(args.ink_lr_mult),
                extra_family=str(args.m2_extra_family),
                extra_sources=str(args.m2_extra_sources),
                seed_off=211,
                data_seed_off=10007,
                extra_phase_off=7,
            ),
        ]
        f_sum = sum(s["raw_frac"] for s in raw_specs)
        for s in raw_specs:
            s["budget_frac"] = s.pop("raw_frac") / max(1e-6, f_sum)
        return raw_specs

    if mode in ("cross_k3", "hetero_k3", "hetero_k2"):
        raw_specs = [
            {
                "idx": 0,
                "arch": "mhgau",
                "tag": f"m0_mhgau{int(args.m0_layers)}L",
                "weight_file": "m0.pt",
                "raw_frac": max(0.10, float(args.m0_frac)),
                "lr_mult": float(args.m0_lr_mult),
                "layers": int(args.m0_layers),
                "hidden": int(args.m0_hidden),
                "mlp_dim": int(args.m0_mlp_dim),
                "heads": int(args.m0_heads),
                "kv_heads": int(args.m0_kv_heads),
                "gate_groups": _gate_groups_for(int(args.m0_heads)),
                "rope_theta": float(args.m0_rope_theta),
                "holo_gammas": str(args.m0_holo_gammas),
                "window_schedule": str(args.m0_window_schedule),
                "extra_family": str(args.m0_extra_family),
                "extra_mix_prob": float(args.m0_extra_mix_prob),
                "extra_sources": str(args.m0_extra_sources),
                "seed_off": 0,
                "data_seed_off": 0,
                "extra_phase_off": 0,
            },
            {
                "idx": 1,
                "arch": "mhgau",
                "tag": f"m1_mhgau{int(args.m1_layers)}L",
                "weight_file": "m1.pt",
                "raw_frac": max(0.10, float(args.m1_frac)),
                "lr_mult": float(args.m1_lr_mult),
                "layers": int(args.m1_layers),
                "hidden": int(args.m1_hidden),
                "mlp_dim": int(args.m1_mlp_dim),
                "heads": int(args.m1_heads),
                "kv_heads": int(args.m1_kv_heads),
                "gate_groups": _gate_groups_for(int(args.m1_heads)),
                "rope_theta": float(args.m1_rope_theta),
                "holo_gammas": str(args.m1_holo_gammas),
                "window_schedule": str(args.m1_window_schedule),
                "extra_family": str(args.m1_extra_family),
                "extra_mix_prob": float(args.m1_extra_mix_prob),
                "extra_sources": str(args.m1_extra_sources),
                "seed_off": 101,
                "data_seed_off": 5003,
                "extra_phase_off": 3,
            },
        ]
        if mode == "cross_k3":
            raw_specs.append(
                _inkling_spec(
                    idx=2,
                    tag=f"m2_inkling{int(args.ink_layers)}L",
                    wf="m2.pt",
                    raw_frac=float(args.ink_frac),
                    lr_mult=float(args.ink_lr_mult),
                    extra_family=str(args.m2_extra_family),
                    extra_sources=str(args.m2_extra_sources),
                    seed_off=211,
                    data_seed_off=10007,
                    extra_phase_off=7,
                )
            )
        elif mode == "hetero_k3":
            raw_specs.append(
                {
                    "idx": 2,
                    "arch": "mhgau",
                    "tag": f"m2_mhgau{int(args.m2_layers)}L",
                    "weight_file": "m2.pt",
                    "raw_frac": max(0.10, float(args.m2_frac)),
                    "lr_mult": float(args.m2_lr_mult),
                    "layers": int(args.m2_layers),
                    "hidden": int(args.m2_hidden),
                    "mlp_dim": int(args.m2_mlp_dim),
                    "heads": int(args.m2_heads),
                    "kv_heads": int(args.m2_kv_heads),
                    "gate_groups": _gate_groups_for(int(args.m2_heads)),
                    "rope_theta": float(args.m2_rope_theta),
                    "holo_gammas": str(args.m2_holo_gammas),
                    "window_schedule": str(args.m2_window_schedule),
                    "extra_family": str(args.m2_extra_family),
                    "extra_mix_prob": float(args.m2_extra_mix_prob),
                    "extra_sources": str(args.m2_extra_sources),
                    "seed_off": 211,
                    "data_seed_off": 10007,
                    "extra_phase_off": 7,
                }
            )
        f_sum = sum(s["raw_frac"] for s in raw_specs)
        for s in raw_specs:
            s["budget_frac"] = s.pop("raw_frac") / max(1e-6, f_sum)
        return raw_specs
    if mode == "single_inkling_unloop":
        sp = _inkling_spec(
            idx=0,
            tag=f"single_inkling{int(args.ink_unloop_layers)}L_p{int(args.ink_unloop_passes)}",
            wf="model.pt",
            raw_frac=1.0,
            lr_mult=float(args.ink_unloop_lr_mult),
            extra_family="all",
            extra_sources=str(args.extra_sources),
            seed_off=0,
            data_seed_off=0,
            extra_phase_off=0,
            layers=int(args.ink_unloop_layers),
            hidden=int(args.ink_unloop_hidden),
            inter=int(args.ink_unloop_inter),
            heads=int(args.ink_unloop_heads),
            kv_heads=int(args.ink_unloop_kv_heads),
            loop_num_passes=int(args.ink_unloop_passes),
            full_attn_every=int(args.ink_unloop_full_every),
            ar_block=int(args.ink_unloop_ar_block),
        )
        sp.pop("raw_frac", None)
        sp["budget_frac"] = 1.0
        return [sp]
    if mode == "single_inkling":
        sp = _inkling_spec(
            idx=0,
            tag=f"single_inkling{int(args.ink_layers)}L",
            wf="model.pt",
            raw_frac=1.0,
            lr_mult=float(args.ink_lr_mult),
            extra_family="all",
            extra_sources=str(args.extra_sources),
            seed_off=0,
            data_seed_off=0,
            extra_phase_off=0,
        )
        sp.pop("raw_frac", None)
        sp["budget_frac"] = 1.0
        return [sp]
    return [
        {
            "idx": 0,
            "arch": "mhgau",
            "tag": "single",
            "weight_file": "model.pt",
            "budget_frac": 1.0,
            "lr_mult": float(args.lr_mult),
            "layers": int(args.layers),
            "hidden": int(args.hidden),
            "mlp_dim": int(args.mlp_dim),
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "gate_groups": _gate_groups_for(int(args.heads)),
            "rope_theta": float(args.rope_theta),
            "holo_gammas": str(args.holo_gammas),
            "window_schedule": str(args.window_schedule),
            "extra_family": "all",
            "extra_sources": str(args.extra_sources),
            "seed_off": 0,
            "data_seed_off": 0,
            "extra_phase_off": 0,
        }
    ]


def _poll_meta_hotswap(
    shared_state: dict,
    meta_scanner,
    slice_raw_meta_fn,
    offs,
    prompt_hashes,
    args,
    k_ptr_fit: int,
    k_val_eval: int,
    k_seen_eval: int,
    rank: int,
    use_ddp: bool,
    resampler_box=None,
    epoch_cache=None,
    extra_pool=None,
    data_seed_off: int = 0,
) -> bool:
    """Non-blocking rank-0 poll + DDP broadcast for AsyncMetadataScanner hot-swap."""
    if not shared_state["meta_pending"]:
        return False
    if rank == 0:
        try:
            raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
            still_running = (meta_err2 == "running")
            if raw_m2 is not None:
                act_m2 = slice_raw_meta_fn(raw_m2)
                fit2, val2, excl2 = split_and_guard_holdout_docs(
                    offs, act_m2, prompt_hashes, k_ptr_fit, k_val_eval,
                    args.seed, args.seq_len,
                    prev_fit=shared_state["ptr_fit_docs"],
                    prev_val=shared_state["val_eval_docs"],
                )
                p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                    offs, act_m2, prompt_hashes, excl2,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                hold2, all2, res0_2 = ES.build_repo_tier_sets(act_m2, excl2)
                sel_stats2["meta_hotswapped"] = True
                sel_stats2["n_ptr_fit"] = len(fit2)
                sel_stats2["n_val_eval"] = len(val2)
                sel_stats2["n_hold_repos"] = len(hold2)
                sel_stats2["n_all_repos_canon"] = len(all2)
                sel_stats2["n_res0_only_repos"] = len(res0_2)
                hs_pkg = (
                    "swapped", fit2, val2, sorted(excl2), p_inc2, repo_ids2, sel_stats2,
                    round(meta_s2, 2), meta_err2, sorted(hold2), sorted(all2), sorted(res0_2),
                )
            elif still_running:
                hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None, None, None)
            else:
                hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None, None, None)
        except Exception as exc:
            traceback.print_exc()
            hs_pkg = ("failed", None, None, None, None, None, None, 0.0, f"{type(exc).__name__}: {exc}", None, None, None)
    else:
        hs_pkg = None
    if use_ddp:
        hs_list = [hs_pkg]
        dist.broadcast_object_list(hs_list, src=0)
        hs_pkg = hs_list[0]
    if hs_pkg[0] == "swapped":
        shared_state["meta_pending"] = False
        _, fit2, val2, excl2_l, p_inc2, repo_ids2, sel_stats2, meta_s2, meta_err2, hold2_l, all2_l, res0_2_l = hs_pkg
        excl2_set = set(excl2_l)
        hold2_set, all2_set, res0_2_set = set(hold2_l), set(all2_l), set(res0_2_l)
        shared_state["ptr_fit_docs"] = fit2
        shared_state["val_eval_docs"] = val2
        shared_state["train_excl_set"] = excl2_set
        shared_state["p_inc"] = p_inc2
        shared_state["repo_ids"] = repo_ids2
        shared_state["sel_stats"] = sel_stats2
        shared_state["meta_s"] = meta_s2
        shared_state["meta_err"] = meta_err2
        shared_state["hold_repos_set"] = hold2_set
        shared_state["all_repos_set"] = all2_set
        shared_state["res0_only_repos_set"] = res0_2_set
        shared_state["seen_eval_docs"] = pick_seen_eval_docs(
            offs, p_inc2, excl2_set, k_seen_eval, args.seed, args.seq_len
        )
        if resampler_box is not None:
            resampler_box[0] = GoldenEpochResampler(
                p_inc2, repo_ids2, excl2_set, seed=args.seed + 777 + int(data_seed_off)
            )
        if epoch_cache is not None:
            epoch_cache.clear()
        if extra_pool is not None:
            extra_pool.update_repo_tiers(hold2_set, all2_set, res0_2_set)
        if rank == 0:
            print(f"[meta_hotswap] meta_s={meta_s2:.1f}s err={meta_err2} sel={sel_stats2}", flush=True)
        return True
    if hs_pkg[0] == "failed":
        shared_state["meta_pending"] = False
        shared_state["meta_s"] = hs_pkg[7]
        shared_state["meta_err"] = hs_pkg[8]
        if rank == 0:
            print(f"[meta_hotswap] kept_intrinsic meta_s={hs_pkg[7]:.1f}s err={hs_pkg[8]}", flush=True)
    return False


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    loader = None
    extra_pool = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device)
            else:
                dist.init_process_group("gloo")
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if rank == 0:
            ready_flag = os.path.join(args.out, "_setup_ready.json")
            if os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`val_eval_docs` + `aux_cal_docs`) + Seen-Train Probe
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        want_aux_cal = bool((args.use_2d_lp or args.use_id_inv_tau) and int(args.aux_cal_docs) > 0)
        if smoke_small:
            k_ptr_fit = min(6, max(4, len(offs) // 32)) if (want_aux_cal and len(offs) >= 64) else 0
            k_val_eval = min(4, max(2, len(offs) // 32)) if (args.val_docs > 0 or args.swa_enable) else 0
            k_seen_eval = min(4, max(2, len(offs) // 32)) if args.seen_eval_docs > 0 else 0
        else:
            k_ptr_fit = min(int(args.aux_cal_docs), max(0, len(offs) // 40)) if want_aux_cal else 0
            k_val_eval = int(args.val_docs) if (args.val_docs > 0 or args.swa_enable) else 0
            k_seen_eval = int(args.seen_eval_docs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                ptr_fit_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_ptr_fit, k_val_eval, args.seed, args.seq_len
                )
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                hold_repos, all_repos, res0_only_repos = ES.build_repo_tier_sets(active_meta, train_excl_set)
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                sel_stats["n_hold_repos"] = len(hold_repos)
                sel_stats["n_all_repos_canon"] = len(all_repos)
                sel_stats["n_res0_only_repos"] = len(res0_only_repos)
                plan_pkg = (
                    "ok", shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                    sorted(hold_repos), sorted(all_repos), sorted(res0_only_repos), "",
                )
            except Exception as exc:
                traceback.print_exc()
                plan_pkg = ("failed", None, 0, 1, [], [], [], None, None, {}, 0.0, "exc", False, [], [], [], f"{type(exc).__name__}: {exc}")
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg[0] != "ok":
            raise RuntimeError(f"rank-0 initial selection plan failed: {plan_pkg[-1]}")
        (
            _, shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
            hold_repos_list, all_repos_list, res0_only_repos_list, _,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        hold_repos_set = set(hold_repos_list)
        all_repos_set = set(all_repos_list)
        res0_only_repos_set = set(res0_only_repos_list)
        seen_eval_docs = pick_seen_eval_docs(offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len)
        shared_state = {
            "ptr_fit_docs": ptr_fit_docs,
            "val_eval_docs": val_eval_docs,
            "seen_eval_docs": seen_eval_docs,
            "train_excl_set": train_excl_set,
            "p_inc": p_inc,
            "repo_ids": repo_ids,
            "sel_stats": sel_stats,
            "meta_s": meta_s,
            "meta_err": meta_err,
            "meta_pending": bool(meta_pending),
            "hold_repos_set": hold_repos_set,
            "all_repos_set": all_repos_set,
            "res0_only_repos_set": res0_only_repos_set,
        }

        head_bias_vec = None
        if bool(args.use_head_bias):
            t_hb0 = time.perf_counter()
            head_bias_vec = compute_head_marginal_bias(
                toks, cats_mmap, offs, train_excl_set, ctok.vocab_size,
                mass=float(args.head_bias_mass), rank=rank, world=world, device=device,
            )
            if rank == 0:
                print(
                    f"[head_bias] mass={float(args.head_bias_mass):.1f} "
                    f"std={float(head_bias_vec.std().item()):.4f} "
                    f"range=[{float(head_bias_vec.min().item()):.2f}, {float(head_bias_vec.max().item()):.2f}] "
                    f"wall={time.perf_counter() - t_hb0:.2f}s",
                    flush=True,
                )

        # Resolve `/data/train/extra` (supports both `--data /data` and `--data /data/train`)
        extra_dir_eff = ""
        extra_target_prof = None
        extra_discovered = []
        if args.extra_enable and args.extra_mix_prob > 0.0:
            if args.extra_dir and os.path.isdir(args.extra_dir):
                extra_dir_eff = args.extra_dir
            else:
                for _cand in (os.path.join(args.data, "train", "extra"), os.path.join(args.data, "extra")):
                    if os.path.isdir(_cand):
                        extra_dir_eff = _cand
                        break
            if extra_dir_eff:
                t_disc0 = time.perf_counter()
                modal_sys_body = next(iter((getattr(ctok, "system_bodies", None) or {}).keys()), "")
                # Rank-0 uniformly strides across the full primary corpus (excluding holdout) so
                # language-ordered corpora (e.g. Python head + MultiLang tail) are profiled without
                # head-only language skew, then broadcasts TargetProfile to all ranks.
                extra_target_prof = None
                if rank == 0:
                    prof_texts = None
                    try:
                        n_tot_docs = int(len(doc_indices))
                        if n_tot_docs > 0:
                            cand_i = [i for i in np.linspace(0, n_tot_docs - 1, min(96, n_tot_docs), dtype=np.int64).tolist()
                                      if int(i) not in train_excl_set]
                            prof_texts = []
                            for di in cand_i[:64]:
                                sidx = int(doc_indices[int(di)])
                                slo, shi = int(src_offs[sidx, 0]), int(src_offs[sidx, 1])
                                if shi > slo:
                                    s_txt, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 24576))
                                    if s_txt:
                                        prof_texts.append(s_txt)
                            if not prof_texts:
                                prof_texts = None
                    except Exception:
                        prof_texts = None
                    try:
                        extra_target_prof = ES.profile_target_corpus(
                            args.data, modal_sys_body=modal_sys_body, max_docs=64, sample_texts=prof_texts,
                        )
                    except Exception:
                        extra_target_prof = ES.TargetProfile(sys_prompt=modal_sys_body or "")
                if use_ddp and world > 1:
                    _prof_box = [extra_target_prof]
                    dist.broadcast_object_list(_prof_box, src=0)
                    extra_target_prof = _prof_box[0] if _prof_box[0] is not None else ES.TargetProfile(sys_prompt=modal_sys_body or "")
                extra_discovered = ES.discover_extra_subsets_ddp(
                    extra_dir_eff, extra_target_prof, rank=rank, world=world, dist_mod=dist if use_ddp else None,
                )
                if rank == 0:
                    _disc_brief = [
                        (
                            si.name, si.family, round(si.weight, 2), round(si.think_rate, 2),
                            round(si.cmd_4g_kl, 2), bool(si.is_lang_sorted), bool(si.has_think_tool_spam),
                        )
                        for si in extra_discovered
                    ]
                    print(
                        f"[extra_discovery] dir={extra_dir_eff} wall={time.perf_counter() - t_disc0:.2f}s "
                        f"target_think={extra_target_prof.has_think}({extra_target_prof.think_rate:.2f}) "
                        f"tools=({extra_target_prof.bash_tool},{extra_target_prof.edit_tool},{extra_target_prof.finish_tool}) "
                        f"subsets={_disc_brief}",
                        flush=True,
                    )

        # Shared DualSurface owner rows, 20-category LUTs, and HomoConj LUT across all ensemble members
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        surf_rows_all = None
        if args.use_in_surface or args.use_surf_head:
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(
                    *ctok.special_tokens.values(),
                    *getattr(ctok, "system_bodies", {}).values(),
                    ctok.bos_id,
                    ctok.eos_id,
                ),
            ).to(device=device, dtype=torch.long)

        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        ec = float(args.extra_ctx_scale)
        er = float(args.extra_role_scale)
        ea = float(args.extra_args_scale)
        w_dead_lut = torch.tensor(
            [
                args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ec * args.w_tool, 0.0, 0.0, er * args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, ec * args.w_user, 0.0, er * w_reply, er * w_tc_shell, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ea, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ea, 0.0, ea * orphan_w,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, er * 0.50, 1.00, 1.00, 0.0, orphan_w,
            ],
            dtype=torch.float32, device=device,
        )
        if args.ctx_only_conj:
            conj_cat_lut = torch.tensor(
                [
                    True, False, True, True, False, False, False, False, True, False,
                    True, False, True, True, False, False, False, False, True, False,
                ],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [
                    True, False, True, True, False, False, True, True, True, True,
                    True, False, True, True, False, False, True, True, True, True,
                ],
                dtype=torch.bool, device=device,
            )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        if not math.isfinite(raw_budget_s):
            try:
                with open(os.path.join(HERE, "budget.json"), "r", encoding="utf-8") as _fb:
                    raw_budget_s = float(json.load(_fb).get("seconds", float("inf")))
            except Exception:
                pass
        if use_ddp:
            rb_list = [raw_budget_s]
            dist.broadcast_object_list(rb_list, src=0)
            raw_budget_s = float(rb_list[0])
        member_specs = _build_member_specs(args, raw_budget_s)
        member_mcfgs = []
        member_summaries = []
        last_model = None
        last_mcfg = None
        dyn_cfg = {"enabled": False, "lr_head": 0.0}

        for m_idx, mspec in enumerate(member_specs):
            m_is_inkling = (mspec.get("arch") == "inkling2")
            m_tag = str(mspec["tag"])
            m_layers = int(mspec["layers"])
            m_hidden = int(mspec["hidden"])
            m_mlp_dim = int(mspec["mlp_dim"])
            m_heads = int(mspec["heads"])
            m_kv_heads = int(mspec["kv_heads"])
            m_gate_groups = int(mspec["gate_groups"])
            m_rope_theta = float(mspec["rope_theta"])
            m_seed = int(args.seed) + int(mspec["seed_off"])
            m_data_seed_off = int(mspec["data_seed_off"])
            m_extra_phase_off = int(mspec["extra_phase_off"])
            is_last_member = (m_idx == len(member_specs) - 1)

            if m_idx > 0 and shared_state["meta_pending"]:
                _poll_meta_hotswap(
                    shared_state, meta_scanner, _slice_raw_meta, offs, prompt_hashes,
                    args, k_ptr_fit, k_val_eval, k_seen_eval, rank, use_ddp,
                    data_seed_off=m_data_seed_off,
                )

            torch.manual_seed(m_seed)
            resampler_box = [
                GoldenEpochResampler(
                    shared_state["p_inc"], shared_state["repo_ids"], shared_state["train_excl_set"],
                    seed=args.seed + 777 + m_data_seed_off,
                )
            ]

            extra_pool = None
            if extra_dir_eff:
                raw_srcs = str(mspec.get("extra_sources") or args.extra_sources or "")
                extra_srcs = [s.strip() for s in raw_srcs.split(",") if s.strip()]
                member_sched = ES.select_member_subsets(
                    extra_discovered,
                    family_mode=str(mspec.get("extra_family", "all")),
                    member_idx=int(mspec.get("idx", m_idx)),
                    explicit_sources=extra_srcs if extra_srcs else None,
                    n_members=len(member_specs),
                )
                if rank == 0:
                    print(
                        f"[extra_schedule {m_tag}] family={mspec.get('extra_family', 'all')} "
                        f"mix_prob={float(mspec.get('extra_mix_prob', args.extra_mix_prob)):.2f} "
                        f"subsets={[(si.name, si.family) for si in member_sched]}",
                        flush=True,
                    )
                extra_pool = ES.ExtraRolePool(
                    extra_dir=extra_dir_eff,
                    sources=extra_srcs,
                    ctok=ctok,
                    tagger=tagger,
                    rank=rank,
                    world=world,
                    seed=args.seed + 5555 + m_data_seed_off,
                    hold_repos=shared_state["hold_repos_set"],
                    all_repos=shared_state["all_repos_set"],
                    res0_only_repos=shared_state["res0_only_repos_set"],
                    r01_frac=float(args.extra_r01_frac),
                    q_cap=int(args.extra_q_cap),
                    max_windows_per_sess=2,
                    phase_offset=m_extra_phase_off,
                    target_profile=extra_target_prof,
                    subset_schedule=member_sched if member_sched else None,
                )
                if not extra_pool.enabled:
                    extra_pool = None

            t_frac_box = [0.0]
            m_extra_mix_prob = float(mspec.get("extra_mix_prob", args.extra_mix_prob))

            def extra_prob_fn() -> float:
                if extra_pool is None:
                    return 0.0
                tf = float(t_frac_box[0])
                d0 = float(args.extra_decay_start)
                d1 = float(args.extra_decay_end)
                p0 = m_extra_mix_prob
                if tf >= d1:
                    return 0.0
                if tf <= d0:
                    return p0
                return p0 * max(0.0, 1.0 - (tf - d0) / max(1e-6, d1 - d0))

            # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule (OOM-proof & shape-stable!)
            T_final = int(args.seq_len)
            B_final = max(world, (int(args.batch) // world) * world)
            if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
                act_cost = float(m_layers) * (1.0 + float(m_mlp_dim) / 4096.0) * (float(m_hidden) / 1024.0)
                if int(args.stage3_double_batch) < 0:
                    s3_dbl = False if m_is_inkling else (act_cost <= 22.0)
                else:
                    s3_dbl = bool(args.stage3_double_batch)
                if T_final <= 32768:
                    T1 = max(128, T_final // 2)
                    B1 = B_final * 2
                    T2 = T_final
                    B2 = B_final
                    T3 = T_final
                    B3 = (B_final * 2) if s3_dbl else B_final
                else:
                    T1 = max(128, T_final // 4)
                    B1 = B_final * 2
                    T2 = max(256, T_final // 2)
                    B2 = B_final
                    T3 = T_final
                    B3 = B_final
                if T3 == T2 and B3 == B2:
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

            if m_is_inkling:
                holo_gammas = ()
                sw_i = int(mspec.get("sliding_window_size", args.ink_sliding_window))
                fe_i = max(1, int(mspec.get("full_attn_every", args.ink_full_every)))
                ls_i = int(mspec.get("loop_start", args.ink_loop_start))
                le_i = int(mspec.get("loop_end", args.ink_loop_end))
                nlp_i = int(mspec.get("loop_num_passes", args.ink_loop_passes))
                layer_windows = []
                for l_i in range(ls_i):
                    layer_windows.append(-1 if ((l_i + 1) % fe_i == 0) else sw_i)
                for _ in range(nlp_i):
                    for l_i in range(ls_i, le_i):
                        layer_windows.append(-1 if ((l_i + 1) % fe_i == 0) else sw_i)
                for l_i in range(le_i, m_layers):
                    layer_windows.append(-1 if ((l_i + 1) % fe_i == 0) else sw_i)
            else:
                m_win_str = str(mspec.get("window_schedule") or args.window_schedule or "")
                win_sched = [int(x.strip()) for x in m_win_str.split(",") if x.strip()] if m_win_str else None
                holo_gammas = tuple(float(x.strip()) for x in str(mspec["holo_gammas"]).split(",") if x.strip())
                layer_windows = []
                for l_i in range(m_layers):
                    if win_sched:
                        w_raw = int(win_sched[l_i % len(win_sched)])
                        layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                    else:
                        pat = args.window_pattern.upper()
                        is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                        layer_windows.append(-1 if is_long else int(args.short_window))

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            # 6. Build Member Trunk (`Inkling2Mini` + 4 H100 kernels OR `MHGAU` Gen-10 Hopper SM90)
            if m_is_inkling:
                hd_i = int(mspec.get("head_dim", args.head_dim))
                dr_i = int(mspec.get("d_rel", args.ink_d_rel))
                mcfg = dict(
                    INK.CONFIG,
                    arch="inkling2",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    layers=m_layers,
                    hidden=m_hidden,
                    inter=m_mlp_dim,
                    heads=m_heads,
                    kv_heads=m_kv_heads,
                    head_dim=hd_i,
                    qk_l2_clip_threshold=2.0 * math.sqrt(float(hd_i)),
                    sliding_window_size=int(mspec.get("sliding_window_size", args.ink_sliding_window)),
                    d_rel=dr_i,
                    rel_extent=int(mspec.get("rel_extent", args.ink_rel_extent)),
                    rel_l2_clip_threshold=2.0 * math.sqrt(float(dr_i)),
                    full_attn_every=int(mspec.get("full_attn_every", args.ink_full_every)),
                    loop_start=int(mspec.get("loop_start", args.ink_loop_start)),
                    loop_end=int(mspec.get("loop_end", args.ink_loop_end)),
                    loop_num_passes=int(mspec.get("loop_num_passes", args.ink_loop_passes)),
                    n_layers_per_attn_res_block=int(mspec.get("n_layers_per_attn_res_block", args.ink_ar_block)),
                    loop_gate_rank=int(mspec.get("loop_gate_rank", args.ink_gate_rank)),
                    checkpoint_loop=bool(args.ink_ckpt_loop),
                    sublayer_scale=bool(args.ink_sublayer_scale),
                    attn_out_scale_init=float(args.ink_attn_scale),
                    mlp_out_scale_init=float(args.ink_mlp_scale),
                    use_k_rmsnorm=bool(args.ink_k_rmsnorm),
                    use_smear=bool(args.ink_use_smear),
                    use_canon_d=bool(args.ink_canon_d),
                    use_canon_q=bool(args.ink_canon_q),
                    use_canon_qd=bool(args.ink_canon_qd),
                    q_canon_only=bool(args.ink_q_canon_only),
                    use_boundary_msar=bool(args.ink_boundary_msar),
                    use_x0_mlp=bool(args.ink_x0_mlp),
                    use_hydra_mem=bool(args.ink_hydra_mem),
                    hydra_fixed=bool(args.ink_hydra_fixed),
                    use_hydra_out_gate=bool(args.ink_hydra_out_gate),
                    use_hydra_out=bool(args.ink_hydra_out),
                    hydra_out_rows=max(128, int(args.ink_hydra_out_rows) - 256 * m_idx),
                    hydra_out_dim=int(args.ink_hydra_out_dim),
                    hydra_out_4gram=bool(args.ink_hydra_out_4gram),
                    hydra_out_crt_k=int(args.ink_hydra_out_crt_k),
                    hydra_out_gate_init=float(args.ink_hydra_out_gate_init),
                    hydra_ngram_rows=int(args.ink_hydra_rows),
                    hydra_ngram_dim=int(args.ink_hydra_dim),
                    quiet_msg_gate=bool(args.ink_quiet_msg_gate),
                    indep_head_init=bool(args.ink_indep_head),
                    use_head_bias=bool(args.use_head_bias),
                    use_id_inv_tau=bool(args.use_id_inv_tau),
                    use_readout_cal2=bool(args.use_readout_cal2),
                    id_inv_tau_big_buckets=int(args.id_inv_tau_big_buckets),
                    seq_len=T_final,
                )
                INK.apply_fast_kernels()
                if args.compile and device.type == "cuda":
                    INK.compile_blocks()
                else:
                    INK.uncompile_blocks()
                model = INK.Inkling2Mini(mcfg, init_weights=False).to(device)
                model.init_weights(m_seed)
                fa3_glob, fa3_win = False, False
            else:
                mcfg = dict(
                    M.CONFIG,
                    arch="mhgau",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eot_id=eot_id,
                    layers=m_layers,
                    hidden=m_hidden,
                    mlp_dim=m_mlp_dim,
                    heads=m_heads,
                    kv_heads=m_kv_heads,
                    gate_groups=m_gate_groups,
                    head_dim=args.head_dim,
                    rope_dim=args.rope_dim,
                    seq_len=T_final,
                    short_window=args.short_window,
                    window_pattern=args.window_pattern,
                    window_schedule=win_sched,
                    rope_theta=m_rope_theta,
                    unet_skips=bool(args.unet_skips),
                    global_shift_nope=bool(args.global_shift_nope),
                    diag_beta_low=args.diag_beta_low,
                    diag_beta_high=args.diag_beta_high,
                    use_ctw_isocopy=bool(args.use_ctw_isocopy),
                    use_holo=bool(args.use_holo),
                    use_lexmix_v=bool(args.use_lexmix_v),
                    use_ssmax=bool(args.use_ssmax),
                    use_ptr_sink=bool(args.use_ptr_sink),
                    use_recency=bool(args.use_recency),
                    use_lexsym_init=bool(args.use_lexsym_init),
                    s_iso_init=float(args.s_iso_init),
                    ctw0_diag_init=float(args.ctw0_diag_init),
                    ctw0_bias_init=float(args.ctw0_bias_init),
                    holo_gammas=holo_gammas,
                    atom_init=float(args.atom_init),
                    use_hydra_out=bool(args.use_mhgau_hydra_out),
                    hydra_rows=max(128, int(args.mhgau_hydra_rows) - 256 * m_idx),
                    hydra_dim=int(args.mhgau_hydra_dim),
                    hydra_use_4gram=bool(args.mhgau_hydra_4gram),
                    hydra_crt_k=int(args.mhgau_hydra_crt_k),
                    hydra_gate_init=float(args.mhgau_hydra_gate_init),
                    use_head_bias=bool(args.use_head_bias),
                    use_id_inv_tau=bool(args.use_id_inv_tau),
                    use_readout_cal2=bool(args.use_readout_cal2),
                    id_inv_tau_big_buckets=int(args.id_inv_tau_big_buckets),
                )
                model = M.MHGAU(mcfg).to(device)
                model.reset_parameters(m_seed)
                _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
            if head_bias_vec is not None and getattr(model, "head_bias", None) is not None:
                model.head_bias.data.copy_(head_bias_vec)
            if args.use_in_surface and surf_rows_all is not None:
                model.surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
            if args.use_surf_head and surf_rows_all is not None:
                model.head_surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False

            if args.compile and device.type == "cuda":
                OZ.compile_optim_helpers()

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                head_row_eq=float(args.head_row_eq),
                wd_emb=float(args.wd_emb),
            )
            _raw_pg = [s.strip() for s in str(getattr(args, "pema_gammas", "") or "").split(",") if s.strip()]
            pema_profiles = []
            for _s in _raw_pg:
                try:
                    _gv = float(_s)
                    if _gv > 0.0:
                        _pn = f"pema_{_gv:.2f}"
                        if all(p[0] != _pn for p in pema_profiles):
                            pema_profiles.append((_pn, _gv))
                except Exception:
                    pass
            if not pema_profiles:
                _gv = float(args.pema_gamma)
                pema_profiles = [(f"pema_{_gv:.2f}", _gv)]
            m_use_fused_leaves = bool(opt.has_fused_mhgau_leaves)
            m_use_direct_leaf = m_use_fused_leaves and use_direct_leaf
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            if m_is_inkling:
                rope_cos = rope_sin = None
            else:
                rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, m_rope_theta, device)

            # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer!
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
                surf_rows=(model.head_surface_rows if args.use_surf_head else None),
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            m_lr_mult = float(mspec.get("lr_mult", args.lr_mult))
            depth_scale = (12.0 / max(12, m_layers)) ** 0.25
            base_scale = (512.0 / m_hidden) ** 0.5 * depth_scale * m_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale
            head_works = []

            def compute_aux_schedules(t_frac: float, af_cur: float):
                if t_frac <= args.anneal_start:
                    af_dead = 1.0
                    af_src = 1.0
                else:
                    a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                    af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                    af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

                p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
                w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
                w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

                if t_frac >= args.stage2_end:
                    stg12_scale = 0.0
                elif t_frac <= args.stage1_end:
                    stg12_scale = 1.0
                else:
                    stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

                conj_end = float(args.conj_end) if args.ctx_only_conj else float(args.stage2_end)
                if t_frac >= conj_end:
                    conj_scale = 0.0
                elif t_frac <= args.stage1_end:
                    conj_scale = 1.0
                else:
                    conj_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, conj_end - args.stage1_end)

                beta_conj_cur = (args.beta_conj_max * conj_scale) if has_conj_vocab else 0.0
                lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
                lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
                return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
                do_swa_snap: bool = False, do_pema_snap: bool = False,
                b2_override: float = 0.0, fball_rad_mult: float = 1.0,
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
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)

                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = (
                    (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)
                    | (cat_tgt == 16) | (cat_tgt == 17) | (cat_tgt == 19)
                ).to(torch.float32) * vf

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
                        vf2 = valid2.to(torch.float32)
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2
                        k2 = min(mtp_cap, N_loc - 1)
                        if args.unbiased_mtp:
                            idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                            w2_sel = w2_cand.index_select(0, idx2)
                        else:
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        vf3 = valid3.to(torch.float32)
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3
                        k3 = min(mtp_cap, N_loc - 2)
                        if args.unbiased_mtp:
                            idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False).indices
                            w3_sel = w3_cand.index_select(0, idx3)
                        else:
                            w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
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

                if m_is_inkling:
                    h = model.hidden(ids, cu, mx)
                else:
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
                    if m_use_direct_leaf:
                        h = model.hidden(
                            ids, cos, sin, doc_keep, cu, mx,
                            log_pos=log_pos, sink_local=sink_local,
                            bf16_layer_views=opt.bf16_layer_views,
                            w_ve_all_leaf=opt.w_ve_all_leaf,
                        )
                    else:
                        h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                if do_prof:
                    ev1.record()

                h_ce = (
                    F.dropout(h, p=float(args.head_dropout), training=True)
                    if (float(args.head_dropout) > 0.0 and lr_cur > 0.0 and t_frac_cur < 0.90)
                    else h
                )
                hb_arg = getattr(model, "head_bias", None)
                loss_main = CK.FusedDenseBF16CE.apply(
                    h_ce, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, float(args.z_loss), hb_arg,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_raw = model.embed.weight.detach()
                    emb_det = (
                        LEX.compose_vocab(emb_raw, model.surface_rows)
                        if (model.surface_rows is not None and model.surface_rows.numel() > 0)
                        else emb_raw
                    )
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0, hb_arg,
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
                            None, 0.0, False, 0.0, hb_arg,
                        )
                        total_loss = total_loss + lam3_cur * loss3
                if do_prof:
                    ev2.record()

                total_loss.backward()
                if do_prof:
                    ev3.record()

                # Overlap zero-copy `mtp_flat_buf` async `all_reduce` under `opt.step()`!
                mtp_work = None
                if mtp_active and use_ddp and world > 1:
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            if p.grad is not None:
                                fv.copy_(p.grad)
                            p.grad = fv
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                if m_use_fused_leaves and (not m_use_direct_leaf):
                    for l_idx, blk in enumerate(model.layers):
                        w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                        g_uvqk = torch.cat(
                            [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                        )
                        w_uvqk_leaf.grad = g_uvqk
                        wo_leaf.grad = blk.w_o.weight.grad
                        if blk.mlp_dim > 0 and w_gu_leaf is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                            w_down_leaf.grad = blk.w_down.weight.grad
                    if opt.w_ve_all_leaf is not None:
                        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                    for p in opt.muon_params:
                        p.grad = None

                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    b2_override=b2_override, fball_rad_mult=fball_rad_mult,
                )
                if args.swa_enable and do_swa_snap and lr_cur > 0.0 and t_frac_cur >= float(args.swa_start):
                    opt.swa_update()
                if args.pema_enable and do_pema_snap and lr_cur > 0.0 and t_frac_cur >= float(args.pema_start):
                    u_pema = max(0.05, (t_frac_cur - float(args.pema_start)) / max(1e-4, 1.0 - float(args.pema_start)))
                    for _pn, _pg in pema_profiles:
                        opt.pema_update(u_pema, gamma=_pg, profile=_pn)

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        # AdamC (`sr-53/static-mtp-adamc`, arXiv:2506.02285): co-decay MTP weight_decay with LR schedule
                        mtp_sched = lr_cur / max(1e-12, peak_lr)
                        mtp_lr = peak_mtp_lr * mtp_sched
                        mtp_wd = float(mtp_opt.defaults.get("weight_decay", 0.01)) * mtp_sched
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                            grp["weight_decay"] = mtp_wd
                        mtp_opt.step()

                if do_prof:
                    ev4.record()
                    ev4.synchronize()
                    print(
                        f"[prof_cuda_events {m_tag} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if m_use_fused_leaves and (not m_use_direct_leaf):
                    opt.sync_fp32_to_model()
                return loss_main, st

            # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (CPU-backed `init_sd` saves ~1.1 GiB HBM)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000 + m_data_seed_off,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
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
            opt.swa_free()
            opt.swa_count = 0
            opt.pema_free()
            opt.pema_count = 0
            opt.zero_grads()

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            extra_stopped = False
            if extra_pool is not None:
                extra_pool.start()
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000 + m_data_seed_off,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                extra_pool=extra_pool, extra_prob_fn=extra_prob_fn,
            )
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup {m_tag} ({m_idx+1}/{len(member_specs)})] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={shared_state['meta_s']:.1f}s(err={shared_state['meta_err']}) V={ctok.vocab_size} "
                    f"sys_bodies={len(getattr(ctok, 'system_bodies', {}))} conj={conj_stats} "
                    f"arch=({m_layers}L x {m_hidden}D mlp={m_mlp_dim} H={m_heads}/{m_kv_heads} th={m_rope_theta:.0f} holo={holo_gammas}) "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"probe9={[int(x) for x in probe_counts.tolist()]} "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} sel={shared_state['sel_stats']}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            tw_clk = torch.tensor(
                [time.perf_counter() - t_wall0, float(clock.total())],
                dtype=torch.float32, device=device,
            )
            if use_ddp:
                dist.broadcast(tw_clk, src=0)
            wall_so_far = float(tw_clk[0].item())
            m_clock_start = float(tw_clk[1].item())

            post_ens_reserve_s = 45.0 if len(member_specs) > 1 else 8.0
            m_next_overhead_s = 32.0 * float(len(member_specs) - 1 - m_idx)
            eff_target_wall = (
                float(args.target_train_wall)
                if float(args.target_train_wall) > 0.0
                else (
                    max(120.0, raw_budget_s - max(130.0, min(300.0, raw_budget_s * 0.014 + 45.0)))
                    if (float(args.target_train_wall) < 0.0 and math.isfinite(raw_budget_s))
                    else 0.0
                )
            )
            if eff_target_wall > 0.0:
                rem_wall = max(30.0, eff_target_wall - wall_so_far - post_ens_reserve_s - m_next_overhead_s)
                rem_clock = (
                    max(30.0, raw_budget_s - m_clock_start - post_ens_reserve_s - m_next_overhead_s)
                    if math.isfinite(raw_budget_s)
                    else rem_wall
                )
                rem_total = min(rem_wall, rem_clock)
            else:
                rem_total = (
                    max(30.0, raw_budget_s - m_clock_start - post_ens_reserve_s - m_next_overhead_s)
                    if math.isfinite(raw_budget_s)
                    else raw_budget_s
                )
            rem_frac_sum = max(1e-6, sum(float(s["budget_frac"]) for s in member_specs[m_idx:]))
            rel_share = 1.0 if is_last_member else (float(mspec["budget_frac"]) / rem_frac_sum)
            budget_s = rem_total if is_last_member else max(30.0, rem_total * rel_share)
            milestone_steps = {int(x.strip()) for x in args.eval_milestones.split(",") if x.strip()}
            if smoke_small and args.max_steps > 0:
                milestone_steps = {max(1, int(args.max_steps) // 2)}
            post_cal_reserve_s = (
                15.0
                if (args.swa_enable and args.pema_enable)
                else (12.0 if (args.swa_enable or args.pema_enable) else 0.5)
            ) + (6.0 if (bool(args.use_2d_lp) or bool(args.use_id_inv_tau)) else 0.0)
            step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
            if rank == 0:
                print(
                    f"[clock {m_tag}] raw_budget={raw_budget_s:.1f}s clock_start={m_clock_start:.1f}s "
                    f"target_wall={eff_target_wall:.1f}s wall_so_far={wall_so_far:.1f}s "
                    f"member_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s "
                    f"milestones={sorted(milestone_steps)} val_docs={len(shared_state['val_eval_docs'])} "
                    f"seen_docs={len(shared_state['seen_eval_docs'])}",
                    flush=True,
                )

            # 8. Clocked Speedrun Training Loop + Seen/Unseen Memorization-Gap Milestones + Power-EMA / Sphere-SWA
            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            milestone_log = []
            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            finalized_in_clock = False
            hit_raw_budget = False
            swa_info = {
                "enabled": bool(args.swa_enable or args.pema_enable),
                "selected": "live", "swa_snapshots": 0, "pema_snapshots": 0,
            }

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                    est_tot = elapsed_s + avg_dt
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

                t_frac_box[0] = t_frac_sched
                if extra_pool is not None and (not extra_stopped) and t_frac_sched >= float(args.extra_decay_end):
                    extra_pool.stop()
                    extra_stopped = True

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                    step=step,
                    t_frac=t_frac_sched,
                    peak_lr=peak_lr,
                    warmup_steps=args.warmup_steps,
                    wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac,
                    lr_shape=args.lr_shape,
                    anneal_start=args.anneal_start,
                    anneal_min=anneal_min,
                    mom_cooldown=bool(args.mom_cooldown),
                    batch_mult=cur_batch_mult,
                    stage_steps=stage_steps,
                    crit_batch_exp=args.crit_batch_exp,
                    sde_ramp_steps=args.sde_ramp_steps,
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio

                b2_cur = 0.0
                if float(args.cd_b2_max) > 0.98 and t_frac_sched > float(args.cd_b2_start):
                    b2_prog = min(1.0, max(0.0, (t_frac_sched - float(args.cd_b2_start)) / max(1e-6, 1.0 - float(args.cd_b2_start))))
                    b2_cur = 0.98 + (float(args.cd_b2_max) - 0.98) * b2_prog

                fball_rad_mult = fball_lr_integral_scale(
                    t_frac_sched,
                    lr_shape=args.lr_shape,
                    wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac,
                    final_scale=args.fball_final_scale,
                )

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                do_swa_snap = bool(args.swa_enable) and (
                    (step % max(1, int(args.swa_every)) == 0)
                    or (args.max_steps > 0 and step >= args.max_steps - 1)
                )
                do_pema_snap = bool(args.pema_enable) and (
                    (step % max(1, int(args.pema_every)) == 0)
                    or (args.max_steps > 0 and step >= args.max_steps - 1)
                )
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                    do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap,
                    b2_override=b2_cur, fball_rad_mult=fball_rad_mult,
                )

                should_finalize_now = (not finalized_in_clock) and (
                    (args.max_steps > 0 and step >= args.max_steps)
                    or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
                )
                cur_val_docs = shared_state["val_eval_docs"]
                cur_seen_docs = shared_state["seen_eval_docs"]
                if (step in milestone_steps) and (not should_finalize_now) and (len(cur_val_docs) > 0 or len(cur_seen_docs) > 0):
                    t_ms0 = time.perf_counter()
                    lv_arg = opt.bf16_layer_views if m_use_direct_leaf else None
                    ve_arg = opt.w_ve_all_leaf if m_use_direct_leaf else None
                    seen_bpb, seen_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, cur_seen_docs, rank, world,
                        bf16_layer_views=lv_arg, w_ve_all_leaf=ve_arg, head_weight=opt.head_act,
                    )
                    unseen_bpb, unseen_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, cur_val_docs, rank, world,
                        bf16_layer_views=lv_arg, w_ve_all_leaf=ve_arg, head_weight=opt.head_act,
                    )
                    ms_rec = {
                        "tag": f"step_{step}",
                        "step": int(step),
                        "tokens": int(total_tokens),
                        "seen_train_bpb": round(seen_bpb, 6),
                        "unseen_val_bpb": round(unseen_bpb, 6),
                        "mem_gap_bpb": round(unseen_bpb - seen_bpb, 6),
                        "seen_bytes": int(seen_b),
                        "unseen_bytes": int(unseen_b),
                        "eval_s": round(time.perf_counter() - t_ms0, 2),
                    }
                    milestone_log.append(ms_rec)
                    if rank == 0:
                        print(f"[milestone {m_tag}] {ms_rec}", flush=True)

                if should_finalize_now:
                    model.eval()
                    if args.swa_enable and opt.swa_count == 0 and lr_cur > 0.0:
                        opt.swa_update()
                    if args.pema_enable and lr_cur > 0.0:
                        u_pema = max(0.05, (t_frac_sched - float(args.pema_start)) / max(1e-4, 1.0 - float(args.pema_start)))
                        for _pn, _pg in pema_profiles:
                            if opt.pema_count_of(_pn) == 0:
                                opt.pema_update(u_pema, gamma=_pg, profile=_pn)
                    opt.sync_fp32_to_model()
                    t_swa0 = time.perf_counter()
                    bpb_live, val_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, cur_val_docs, rank, world
                    )
                    cand_scores = {"live": round(bpb_live, 6)}
                    best_cand = "live"
                    best_alpha = 0.0
                    best_pema_spec = None
                    best_bpb = bpb_live
                    if (args.swa_enable or args.pema_enable) and len(cur_val_docs) > 0 and val_b > 0:
                        live_bak = None
                        if args.swa_enable and opt.swa_count >= 1:
                            alphas_try = (0.5, 1.0) if smoke_small else (0.5, 0.75, 1.0)
                            for a_try in alphas_try:
                                live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
                                bpb_a, _ = eval_docs_tool_args_bpb(
                                    model, ctok, toks, cats_mmap, offs, cur_val_docs, rank, world
                                )
                                cname = f"swa_{a_try}"
                                cand_scores[cname] = round(bpb_a, 6)
                                if bpb_a < best_bpb - 1e-5:
                                    best_bpb = bpb_a
                                    best_cand = cname
                                    best_alpha = float(a_try)
                                    best_pema_spec = None
                        if args.pema_enable:
                            for _pn, _pg in pema_profiles:
                                if opt.pema_count_of(_pn) < 1:
                                    continue
                                for sph_flag, sfx in ((True, "sph"), (False, "raw")):
                                    cname = f"{_pn}_{sfx}"
                                    live_bak = opt.sync_pema_to_model(
                                        spherical=sph_flag, live_adam_backup=live_bak, profile=_pn
                                    )
                                    bpb_p, _ = eval_docs_tool_args_bpb(
                                        model, ctok, toks, cats_mmap, offs, cur_val_docs, rank, world
                                    )
                                    cand_scores[cname] = round(bpb_p, 6)
                                    if bpb_p < best_bpb - 1e-5:
                                        best_bpb = bpb_p
                                        best_cand = cname
                                        best_alpha = -1.0
                                        best_pema_spec = (_pn, sph_flag)
                        if best_cand.startswith("swa_"):
                            opt.sync_swa_to_model(alpha=best_alpha, live_adam_backup=live_bak)
                        elif best_pema_spec is not None:
                            opt.sync_pema_to_model(
                                spherical=best_pema_spec[1], live_adam_backup=live_bak, profile=best_pema_spec[0]
                            )
                        else:
                            opt.restore_live_model(live_bak)
                        del live_bak
                    seen_fin, seen_b_fin = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, cur_seen_docs, rank, world
                    )
                    fin_rec = {
                        "tag": "final_post_swa",
                        "step": int(step),
                        "tokens": int(total_tokens),
                        "seen_train_bpb": round(seen_fin, 6),
                        "unseen_val_bpb": round(best_bpb, 6),
                        "mem_gap_bpb": round(best_bpb - seen_fin, 6),
                        "seen_bytes": int(seen_b_fin),
                        "unseen_bytes": int(val_b),
                        "selected": best_cand,
                    }
                    milestone_log.append(fin_rec)
                    swa_info = {
                        "enabled": bool(args.swa_enable or args.pema_enable),
                        "swa_snapshots": int(opt.swa_count),
                        "pema_snapshots": {pn: int(opt.pema_count_of(pn)) for pn, _ in pema_profiles},
                        "pema_gammas": [float(pg) for _, pg in pema_profiles],
                        "selected": best_cand,
                        "live_bpb": round(bpb_live, 6),
                        "selected_bpb": round(best_bpb, 6),
                        "delta_bpb": round(best_bpb - bpb_live, 6),
                        "candidates": cand_scores,
                        "val_bytes": int(val_b),
                        "eval_s": round(time.perf_counter() - t_swa0, 2),
                    }
                    opt.swa_free()
                    opt.pema_free()
                    if rank == 0:
                        print(f"[swa_select {m_tag}] {swa_info}", flush=True)
                        print(f"[milestone {m_tag}] {fin_rec}", flush=True)
                    finalized_in_clock = True

                go = clock.stop()
                if not go:
                    hit_raw_budget = True

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or should_finalize_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total())
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = max(0.0, float(ctrl_t.item()) - m_clock_start)
                    if step > last_sync_step and not should_finalize_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - m_clock_start)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"[{m_tag}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
                if finalized_in_clock or not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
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

                t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if args.max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total())
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = max(0.0, float(ctrl_t.item()) - m_clock_start)
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, step_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(stage_steps)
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
                        loader.stop()

                        # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
                        if shared_state["meta_pending"]:
                            _poll_meta_hotswap(
                                shared_state, meta_scanner, _slice_raw_meta, offs, prompt_hashes,
                                args, k_ptr_fit, k_val_eval, k_seen_eval, rank, use_ddp,
                                resampler_box=resampler_box, epoch_cache=epoch_cache,
                                extra_pool=(None if extra_stopped else extra_pool),
                                data_seed_off=m_data_seed_off,
                            )

                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000 + m_data_seed_off,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                            extra_pool=(None if extra_stopped else extra_pool),
                            extra_prob_fn=(None if extra_stopped else extra_prob_fn),
                        )
                        if rank == 0:
                            print(
                                f"[stage-> {m_tag} S{cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            extra_stats = {"enabled": False}
            if extra_pool is not None:
                if not extra_stopped:
                    extra_pool.stop()
                    extra_stopped = True
                extra_stats = extra_pool.get_stats()
                extra_pool = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            m_clock_done = max(0.0, float(clock.total()) - m_clock_start) if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if not finalized_in_clock:
                model.eval()
                opt.sync_fp32_to_model()
                opt.swa_free()
                opt.pema_free()

            # Bit-exact compile-away fold of DualSurface (`InSurface` + `SurfHead`) into standard MHGAU weights (`0.000s` eval cost!)
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                model.surface_rows = None
            if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                model.head_surface_rows = None

            # Per-member strictly repo-disjoint 2-fold OOS-gated static readout calibration (`2D_LP` + `post_id_inv_tau`)
            cal_fit_docs = shared_state["ptr_fit_docs"]
            do_readout_cal = (not hit_raw_budget) and (bool(args.use_2d_lp) or bool(args.use_id_inv_tau)) and (len(cal_fit_docs) >= 4)
            if do_readout_cal and raw_budget_s > 0.0:
                wall_left_ok = ((raw_budget_s - float(clock.total())) > 60.0) if rank == 0 else True
                if use_ddp:
                    wl_l = [bool(wall_left_ok)]
                    dist.broadcast_object_list(wl_l, src=0)
                    wall_left_ok = bool(wl_l[0])
                do_readout_cal = bool(wall_left_ok)
            if do_readout_cal:
                readout_cal_info = calibrate_member_readout_oos(
                    model, ctok, toks, cats_mmap, offs, cal_fit_docs, shared_state["repo_ids"], rank, world,
                    use_2d_lp=bool(args.use_2d_lp),
                    use_id_inv_tau=bool(args.use_id_inv_tau),
                    use_readout_cal2=bool(args.use_readout_cal2),
                    cal_rcap=float(args.cal_rcap),
                    canon_lut=tagger.canon_lut,
                )
            else:
                readout_cal_info = {"enabled": False, "reason": "skipped"}
            if rank == 0:
                print(f"[readout_cal {m_tag}] {readout_cal_info}", flush=True)

            m_mean_step_s = m_clock_done / max(1, step)
            m_tok_s = total_tokens / max(1e-6, m_clock_done)
            m_n_params = sum(p.numel() for p in model.parameters())
            m_summary = {
                "tag": m_tag,
                "weight_file": str(mspec["weight_file"]),
                "params": int(m_n_params),
                "arch": f"{m_layers}L x {m_hidden}D mlp={m_mlp_dim} H={m_heads}/{m_kv_heads}",
                "steps": int(step),
                "total_tokens": int(total_tokens),
                "clock_s": round(m_clock_done, 3),
                "mean_step_s": round(m_mean_step_s, 5),
                "tokens_per_s": int(round(m_tok_s)),
                "stages": stage_log,
                "milestones": milestone_log,
                "smem_ce": bool(smem_ok),
                "ce_chunk": int(ce_chunk_eff),
                "swa": swa_info,
                "readout_cal": readout_cal_info,
                "extra_stats_r0": extra_stats,
                "hit_raw_budget": bool(hit_raw_budget),
            }
            member_mcfgs.append(mcfg)
            member_summaries.append(m_summary)

            if rank == 0:
                print(
                    f"[member_done {m_tag}] steps={step} toks={total_tokens/1e9:.3f}B clock={m_clock_done:.2f}s "
                    f"mean_step_s={m_mean_step_s:.4f}s tok/s={m_tok_s/1e6:.2f}M swa={swa_info} extra_r0={extra_stats}",
                    flush=True,
                )

            if len(member_specs) > 1 and (not is_last_member) and (not hit_raw_budget):
                save_err = ""
                if rank == 0:
                    try:
                        os.makedirs(args.out, exist_ok=True)
                        torch.save(model.state_dict(), os.path.join(args.out, str(mspec["weight_file"])))
                    except Exception as exc:
                        traceback.print_exc()
                        save_err = f"{type(exc).__name__}: {exc}"
                if use_ddp:
                    err_l = [save_err]
                    dist.broadcast_object_list(err_l, src=0)
                    save_err = err_l[0]
                if save_err:
                    raise RuntimeError(f"rank-0 save of {mspec['weight_file']} failed: {save_err}")
                if use_ddp:
                    dist.barrier()

                # Complete GPU + Dynamo teardown between sequential heterogeneous members (`M0` -> `M1` -> `M2`)
                if m_is_inkling:
                    INK.uncompile_blocks()
                del model, opt, mtp_mod, mtp_opt, mtp_zero_amask, mtp_flat_buf, mtp_flat_views
                del rope_cos, rope_sin, epoch_cache, args_stats_out, head_works, resampler_box
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    if args.compile:
                        try:
                            torch._dynamo.reset()
                        except Exception:
                            pass
            else:
                if m_is_inkling:
                    INK.uncompile_blocks()
                last_model = model
                last_mcfg = mcfg
                del opt, mtp_mod, mtp_opt, mtp_zero_amask, mtp_flat_buf, mtp_flat_views
                del rope_cos, rope_sin, epoch_cache, args_stats_out, head_works, resampler_box
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                if hit_raw_budget:
                    break

        # 9. Post-Training Single-Pass OOS Calibration (`1D` for K=1, simplex + `Kt^K` + `beta_geo` for K>=2) & Export
        val_eval_docs_fin = shared_state["val_eval_docs"]
        t_train_done = float(clock.total()) if rank == 0 else sum(float(ms["clock_s"]) for ms in member_summaries)
        total_steps_all = sum(int(ms["steps"]) for ms in member_summaries)
        total_tokens_all = sum(int(ms["total_tokens"]) for ms in member_summaries)
        mean_step_s = t_train_done / max(1, total_steps_all)
        overall_tok_s = total_tokens_all / max(1e-6, t_train_done)

        temp_cal_info = {"enabled": False, "inv_tau": 1.0, "accepted": False}
        ens_cal_info = None
        ens_entries = None
        ens_ctx_w_file = None
        ens_post_cal_file = None
        ctx_w_out_box = []
        post_cal_out_box = []
        K_done = len(member_mcfgs)

        if K_done >= 2:
            ens_models = []
            for k in range(K_done - 1):
                mk_path = os.path.join(args.out, str(member_specs[k]["weight_file"]))
                ens_models.append(M._load_member_fast(member_mcfgs[k], mk_path, device))
            last_model.eval()
            ens_models.append(last_model)

            unif_w = [round(1.0 / float(K_done), 6) for _ in range(K_done)]
            unif_w[-1] = round(1.0 - sum(unif_w[:-1]), 6)
            if args.oos_temp_cal and len(val_eval_docs_fin) >= 4:
                ens_cal_info = calibrate_oos_ensemble_fold(
                    ens_models, ctok, toks, cats_mmap, offs, val_eval_docs_fin, rank, world,
                    use_ctx_ens_w=bool(args.use_ctx_ens_w),
                    ctx_w_out_box=ctx_w_out_box,
                    repo_ids=shared_state["repo_ids"],
                    cal_rcap=float(args.cal_rcap),
                    use_post_ens_cal=bool(args.use_post_ens_cal),
                    post_cal_out_box=post_cal_out_box,
                    canon_lut=tagger.canon_lut,
                )
            else:
                ens_cal_info = {
                    "enabled": False, "accepted_mode": "default_uniform",
                    "weights": list(unif_w), "inv_taus": [1.0] * K_done, "beta_geo": 0.0,
                }
            if rank == 0:
                print(f"[oos_ensemble_cal] {ens_cal_info}", flush=True)

            export_err = ""
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    ctok.save(os.path.join(args.out, "custom_tok.json"))
                    sel_w = [float(x) for x in ens_cal_info.get("weights", unif_w)]
                    sel_it = [float(x) for x in ens_cal_info.get("inv_taus", [1.0] * K_done)]
                    for k in range(K_done - 1):
                        if abs(sel_it[k] - 1.0) > 1e-6:
                            mk_path = os.path.join(args.out, str(member_specs[k]["weight_file"]))
                            torch.save(ens_models[k].state_dict(), mk_path)
                    last_path = os.path.join(args.out, str(member_specs[K_done - 1]["weight_file"]))
                    torch.save(ens_models[-1].state_dict(), last_path)
                    active_idx = [k for k in range(K_done) if sel_w[k] > 1e-6]
                    if not active_idx:
                        active_idx = list(range(K_done))
                        sel_w = list(unif_w)
                    w_sum = sum(sel_w[k] for k in active_idx)
                    ens_entries = [
                        {
                            "weight_file": str(member_specs[k]["weight_file"]),
                            "model": member_mcfgs[k],
                            "weight": round(sel_w[k] / w_sum, 6),
                            "temp": 1.0,
                        }
                        for k in active_idx
                    ]
                    if ctx_w_out_box and len(active_idx) >= 2:
                        cw_exp = ctx_w_out_box[0][:, active_idx].to(dtype=torch.float32).clamp_min(1e-6)
                        cw_exp = (cw_exp / cw_exp.sum(dim=-1, keepdim=True)).contiguous()
                        torch.save(cw_exp, os.path.join(args.out, "ensemble_ctx_w.pt"))
                        ens_ctx_w_file = "ensemble_ctx_w.pt"
                    if post_cal_out_box and len(active_idx) >= 2 and post_cal_out_box[0]:
                        torch.save(post_cal_out_box[0], os.path.join(args.out, "ensemble_post_cal.pt"))
                        ens_post_cal_file = "ensemble_post_cal.pt"
                except Exception as exc:
                    traceback.print_exc()
                    export_err = f"{type(exc).__name__}: {exc}"
            if use_ddp:
                err_l = [export_err]
                dist.broadcast_object_list(err_l, src=0)
                export_err = err_l[0]
            del ens_models
            if export_err:
                raise RuntimeError(f"rank-0 ensemble export failed: {export_err}")
        else:
            if args.oos_temp_cal and len(val_eval_docs_fin) >= 4:
                temp_cal_info = calibrate_oos_temperature_fold(
                    last_model, ctok, toks, cats_mmap, offs, val_eval_docs_fin, rank, world,
                )
                if rank == 0:
                    print(f"[oos_temp_cal] {temp_cal_info}", flush=True)
            export_err = ""
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    ctok.save(os.path.join(args.out, "custom_tok.json"))
                    torch.save(last_model.state_dict(), os.path.join(args.out, "model.pt"))
                except Exception as exc:
                    traceback.print_exc()
                    export_err = f"{type(exc).__name__}: {exc}"
            if use_ddp:
                err_l = [export_err]
                dist.broadcast_object_list(err_l, src=0)
                export_err = err_l[0]
            if export_err:
                raise RuntimeError(f"rank-0 single export failed: {export_err}")

        if rank == 0:
            cfg_out = {
                "model": member_mcfgs[0],
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "group_b_controls": {
                    "use_in_surface": bool(args.use_in_surface),
                    "use_surf_head": bool(args.use_surf_head),
                    "head_row_eq": float(args.head_row_eq),
                    "ctx_only_conj": bool(args.ctx_only_conj),
                    "conj_end": float(args.conj_end),
                    "unbiased_mtp": bool(args.unbiased_mtp),
                    "swa_start": float(args.swa_start),
                    "swa_every": int(args.swa_every),
                },
                "group_c_controls": {
                    "ensemble_mode": str(args.ensemble_mode),
                    "m0_frac": float(args.m0_frac),
                    "m1_frac": float(args.m1_frac),
                    "m2_frac": float(args.m2_frac),
                    "m0_lr_mult": float(args.m0_lr_mult),
                    "m1_lr_mult": float(args.m1_lr_mult),
                    "m2_lr_mult": float(args.m2_lr_mult),
                    "lr_shape": str(args.lr_shape),
                    "wsd_decay": float(args.wsd_decay),
                    "min_lr_frac": float(args.min_lr_frac),
                    "cd_b2_max": float(args.cd_b2_max),
                    "cd_b2_start": float(args.cd_b2_start),
                    "fball_final_scale": float(args.fball_final_scale),
                    "wd_emb": float(args.wd_emb),
                    "head_dropout": float(args.head_dropout),
                    "macro_tok": int(args.macro_tok),
                    "n_sys_bodies": len(getattr(ctok, "system_bodies", {})),
                    "pema_enable": bool(args.pema_enable),
                    "pema_gamma": float(args.pema_gamma),
                    "pema_gammas": str(args.pema_gammas),
                    "pema_start": float(args.pema_start),
                    "pema_every": int(args.pema_every),
                    "z_loss": float(args.z_loss),
                    "extra_enable": bool(args.extra_enable),
                    "extra_sources": str(args.extra_sources),
                    "extra_mix_prob": float(args.extra_mix_prob),
                    "m0_extra_mix_prob": float(args.m0_extra_mix_prob),
                    "m1_extra_mix_prob": float(args.m1_extra_mix_prob),
                    "m2_extra_mix_prob": float(args.m2_extra_mix_prob),
                    "extra_r01_frac": float(args.extra_r01_frac),
                    "extra_decay_start": float(args.extra_decay_start),
                    "extra_decay_end": float(args.extra_decay_end),
                    "extra_args_scale": float(args.extra_args_scale),
                    "extra_role_scale": float(args.extra_role_scale),
                    "extra_ctx_scale": float(args.extra_ctx_scale),
                    "oos_temp_cal": bool(args.oos_temp_cal),
                    "mhgau_hydra_rows": int(args.mhgau_hydra_rows),
                    "mhgau_hydra_dim": int(args.mhgau_hydra_dim),
                    "mhgau_hydra_crt_k": int(args.mhgau_hydra_crt_k),
                    "ink_hydra_out_rows": int(args.ink_hydra_out_rows),
                    "ink_hydra_out_dim": int(args.ink_hydra_out_dim),
                    "ink_hydra_out_crt_k": int(args.ink_hydra_out_crt_k),
                    "use_readout_cal2": bool(args.use_readout_cal2),
                    "id_inv_tau_big_buckets": int(args.id_inv_tau_big_buckets),
                    "cal_rcap": float(args.cal_rcap),
                    "use_ctx_ens_w": bool(args.use_ctx_ens_w),
                    "use_post_ens_cal": bool(args.use_post_ens_cal),
                },
                "train_summary": {
                    "steps": int(total_steps_all),
                    "total_tokens": int(total_tokens_all),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "stages": member_summaries[0]["stages"],
                    "milestones": member_summaries[0]["milestones"],
                    "members": member_summaries,
                    "smem_ce": bool(member_summaries[0]["smem_ce"]),
                    "ce_chunk": int(member_summaries[0]["ce_chunk"]),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "conj_stats": conj_stats,
                    "selection": shared_state["sel_stats"],
                    "swa": member_summaries[0]["swa"],
                    "extra_stats_r0": member_summaries[0]["extra_stats_r0"],
                    "oos_temp_cal": temp_cal_info,
                    "oos_ensemble_cal": ens_cal_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            if ens_entries is not None:
                cfg_out["ensemble_members"] = ens_entries
                cfg_out["ensemble_weights"] = [float(e["weight"]) for e in ens_entries]
                cfg_out["ensemble_temps"] = [float(e["temp"]) for e in ens_entries]
                cfg_out["ensemble_beta_geo"] = float(ens_cal_info.get("beta_geo", 0.0)) if ens_cal_info else 0.0
                if ens_ctx_w_file is not None:
                    cfg_out["ensemble_ctx_w_file"] = str(ens_ctx_w_file)
                if ens_post_cal_file is not None:
                    cfg_out["ensemble_post_cal_file"] = str(ens_post_cal_file)
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] mode={args.ensemble_mode} n_members={len(member_mcfgs)} steps={total_steps_all} "
                f"toks={total_tokens_all/1e9:.3f}B clock={t_train_done:.2f}s mean_step_s={mean_step_s:.4f}s "
                f"tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"ens_cal={ens_cal_info} temp_cal={temp_cal_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if extra_pool is not None:
            extra_pool.stop()
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)


def main():
    _run_main()


if __name__ == "__main__":
    main()
