"""Wide-12L x 1280D x 3840I Unlooped (`loop_num_passes=1`) `Inkling 2 Mini` + `DCT-FA3` + `SWA-512`
+ Zero-Extra-VRAM Fused `canond_swiglu_packed` (`Canon-D` + Softcapped SwiGLU) + `post_ln` `MLP-x0`
+ `HydraLexicalMemory(source0)` + `B-LexMixV` + `DualSurface` (`use_surface_emb=1, use_surf_head=1`)
+ `SqrtRepo-ArgsLSE0` `head_bias` + Stage-2/2.5 Curated `extra/` + `R1Safe` `WSD(0.78)` Cooldown (`sr-27/exp16`).
"""
import os
import time

_MODULE_T0 = time.perf_counter()

# Compliance Fix #5 + RECENT_FAILURES §N3: Force per-rank isolated /tmp JIT + TMPDIR BEFORE `import torch` / `triton`
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
_jit_tmp = f"{_jit_root}/tmp"
for _d in (_jit_tmp, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _jit_tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import copy
import datetime
import gc
import glob
import gzip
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
import tempfile
tempfile.tempdir = _jit_tmp
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
if not torch.cuda.is_available():
    torch.set_flush_denormal(True)
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F

torch._dynamo.config.cache_size_limit = 64
if hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = 64

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import extra_curated as EC
import model as M
import optim_zero1 as OZ
import trunk_eval as TE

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
    ap.add_argument("--arch", type=str, default="inkling2", choices=("inkling2", "gau"))
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1280)
    ap.add_argument("--mlp_dim", type=int, default=3840)
    ap.add_argument("--heads", type=int, default=20)
    ap.add_argument("--kv_heads", type=int, default=5)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--sliding_window_size", type=int, default=512)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=0)
    ap.add_argument("--full_attn_layers", type=str, default="")
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=512)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=16)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=6)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--use_attnres_v2", type=int, default=1)
    ap.add_argument("--embed_sqrt_scale", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--canon_d_lr_scale", type=float, default=3.0)
    ap.add_argument("--use_blex_v", type=int, default=1)
    ap.add_argument("--blex_v_every", type=int, default=3)
    ap.add_argument("--use_dense_ve", type=int, default=0)
    ap.add_argument("--use_boundary_msar", type=int, default=0)
    ap.add_argument("--msar_layer0", type=int, default=0)
    ap.add_argument("--use_hydra_lex", type=int, default=1)
    ap.add_argument("--hydra_mode", type=str, default="source0", choices=("source0", "add", "vocab", "hash"))
    ap.add_argument("--hydra_dim", type=int, default=64)
    ap.add_argument("--hydra_buckets", type=int, default=32768)
    ap.add_argument("--hydra_scales", type=str, default="2,12,3,13")
    ap.add_argument("--hydra_proj_zero", type=int, default=1)
    ap.add_argument("--wd_hydra", type=float, default=0.02)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--use_mlp_x0_anchor", type=int, default=1)
    ap.add_argument("--mlp_x0_init", type=float, default=0.08)
    ap.add_argument("--mlp_x0_mode", type=str, default="post_ln", choices=("post_ln", "pre_ln"))
    ap.add_argument("--mlp_x0_scalar", type=int, default=1)
    ap.add_argument("--ve_layers", type=str, default="")
    ap.add_argument("--ve_gate_dim", type=int, default=32)
    ap.add_argument("--use_sublayer_scale", type=int, default=1)
    ap.add_argument("--sublayer_scale_attn", type=float, default=2.0)
    ap.add_argument("--sublayer_scale_mlp", type=float, default=0.5)
    ap.add_argument("--pack_gemm", type=int, default=0)
    ap.add_argument("--ckpt_mode", type=str, default="auto", choices=("auto", "none", "half", "all", "loop"))
    ap.add_argument("--ckpt_hbm_cap_gb", type=float, default=66.0)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument(
        "--head_bias_mode",
        type=str,
        default="sqrt_repo_args_lse0",
        choices=("jm_lse0", "repo_args_lse0", "sqrt_repo_args_lse0"),
    )
    ap.add_argument("--head_bias_mpt", type=float, default=8.0)
    ap.add_argument("--head_bias_rb", type=float, default=0.50)
    ap.add_argument("--head_bias_loro", type=int, default=1)
    ap.add_argument("--head_bias_loro_s1", type=float, default=0.25)
    ap.add_argument("--head_bias_tau", type=float, default=0.50)
    ap.add_argument("--head_bias_jm", type=float, default=0.85)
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
    # 4-Stage Native-32K Curriculum + SDE Step/Beta2 Scaling + Clock-WSD(0.78) + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.58)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--air_decay", type=int, default=0)
    ap.add_argument("--air_k_over_alpha", type=float, default=8.0)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic Partition Tiling + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--ctx_warmup", type=int, default=10240)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.20)
    ap.add_argument("--s3_res0_rel", type=float, default=0.0)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--fix_sampler_q", type=int, default=1)
    ap.add_argument("--meta_timeout_s", type=float, default=300.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + Optional System-Body Macro (`sr-53`)
    ap.add_argument("--sub10", type=int, default=0)
    ap.add_argument("--sys_macro", type=int, default=1)
    ap.add_argument("--sys_macro_strip_bpe", type=int, default=0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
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
    ap.add_argument("--anneal_start", type=float, default=0.62)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=16)
    ap.add_argument("--dyn_chunk", type=int, default=128)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--ema_enable", type=int, default=1)
    ap.add_argument("--ema_start", type=float, default=0.8)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--ema_swa", type=int, default=1)
    ap.add_argument("--ema_sphere", type=int, default=1)
    ap.add_argument("--ema_force_save", type=int, default=0)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.79)
    ap.add_argument("--pema_gamma", type=float, default=2.00)
    ap.add_argument("--pema_every", type=int, default=2)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--zero_non_owner", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--wd_emb", type=float, default=0.015)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--mem_curve_toks", type=int, default=0)
    ap.add_argument("--synth_mtp", type=int, default=1)
    ap.add_argument("--mtp_flat_end", type=float, default=0.68)
    ap.add_argument("--mtp_end", type=float, default=0.94)
    ap.add_argument("--repo_disp_order", type=int, default=1)
    ap.add_argument("--word_drop", type=float, default=0.015)
    ap.add_argument("--var_drop", type=float, default=0.0)
    ap.add_argument("--drop_head", type=float, default=0.015)
    ap.add_argument("--drop_end", type=float, default=0.96)
    ap.add_argument("--z_loss", type=float, default=0.0002)
    ap.add_argument("--conf_pen_beta", type=float, default=0.0)
    ap.add_argument("--conf_pen_start", type=float, default=0.65)
    ap.add_argument("--conf_pen_end", type=float, default=0.88)
    ap.add_argument("--conf_pen_copy_safe", type=int, default=1)
    ap.add_argument("--fball_final_scale", type=float, default=1.0)
    ap.add_argument("--fball_lr_weighted", type=int, default=1)
    ap.add_argument("--wd_emb_anneal", type=int, default=2)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    ap.add_argument("--completep_alpha", type=float, default=0.5)
    ap.add_argument("--completep_ref_layers", type=float, default=24.0)
    ap.add_argument("--ptr_enable", type=int, default=0)
    ap.add_argument("--ptr_fit_docs", type=int, default=96)
    ap.add_argument("--ptr_val_docs", type=int, default=40)
    ap.add_argument("--ptr_steps", type=int, default=160)
    ap.add_argument("--ptr_force_save", type=int, default=0)
    ap.add_argument("--k2_ensemble", type=int, default=0)
    ap.add_argument("--ensemble_preset", type=str, default="b6h_k2_1344m")
    ap.add_argument("--extra_curated", type=int, default=2)
    ap.add_argument("--extra_max_toks", type=int, default=2200000000)
    ap.add_argument("--extra_mid_end", type=float, default=0.78)
    ap.add_argument("--extra_s2_f_base", type=float, default=0.48)
    ap.add_argument("--extra_s2_f_t0", type=float, default=0.34)
    ap.add_argument("--extra_s2_f_t1", type=float, default=0.18)
    ap.add_argument("--extra_s25_f_base", type=float, default=0.78)
    ap.add_argument("--extra_s25_f_t0", type=float, default=0.16)
    ap.add_argument("--extra_s25_f_t1", type=float, default=0.06)
    ap.add_argument("--extra_s3_f_base", type=float, default=1.0)
    ap.add_argument("--extra_s3_f_t0", type=float, default=0.0)
    ap.add_argument("--extra_s3_f_t1", type=float, default=0.0)
    ap.add_argument("--extra_min_s_base", type=float, default=1.0)
    ap.add_argument("--preserve_primary_cursor", type=int, default=1)
    ap.add_argument("--target_train_wall", type=float, default=3465.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def get_k2_member_specs(args, smoke_small: bool):
    """Returns single-member spec when `--k2_ensemble 0`, else K=2 heterogeneous pure-static member specs."""
    if not int(args.k2_ensemble):
        return [
            {
                "name": "m0_single",
                "seed_offset": 0,
                "start_ep": 0,
                "time_frac": 1.0,
                "max_steps": int(args.max_steps),
            }
        ]
    if smoke_small and args.hidden <= 256:
        m_steps = max(3, int(args.max_steps)) if int(args.max_steps) > 0 else 0
        L0 = max(2, (int(args.layers) // 2) * 2)
        L1 = max(4, L0 * 2)
        return [
            {
                "name": "m0_smoke_shallow",
                "layers": L0,
                "hidden": int(args.hidden),
                "mlp_dim": int(args.mlp_dim),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "head_dim": int(args.head_dim),
                "rope_dim": int(args.rope_dim),
                "window_schedule": "64,-1",
                "holo_gammas": "0.25,0.55,0.85",
                "lr_mult": float(args.lr_mult),
                "seed_offset": 0,
                "start_ep": 0,
                "time_frac": 0.50,
                "max_steps": m_steps,
            },
            {
                "name": "m1_smoke_deep",
                "layers": L1,
                "hidden": int(args.hidden),
                "mlp_dim": max(128, (int(args.mlp_dim) * 3) // 4),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "head_dim": int(args.head_dim),
                "rope_dim": int(args.rope_dim),
                "window_schedule": "128,-1",
                "holo_gammas": "0.38,0.68,0.88",
                "lr_mult": float(args.lr_mult) * 0.95,
                "seed_offset": 137,
                "start_ep": 1,
                "time_frac": 0.50,
                "max_steps": m_steps,
            },
        ]

    preset = str(args.ensemble_preset).strip().lower()
    if preset in ("sub10_k2_772m", "b60m_k2_772m"):
        # Zero-padding K=2 pure-static Deep-24L (418M) + Wide-16L (352M) = 771M total capacity:
        #   24L: 2L=48 / 3L=72 / 4L=96 -> 0 ZeRO-1 padding across 8 GPUs
        #   16L: 2L=32 / 3L=48 / 4L=64 -> 0 ZeRO-1 padding across 8 GPUs
        s_ep_b = 2 if preset == "sub10_k2_772m" else 3
        return [
            {
                "name": "m0_deep24_d1024",
                "layers": 24,
                "hidden": 1024,
                "mlp_dim": 2560,
                "heads": 16,
                "kv_heads": 16,
                "head_dim": 64,
                "rope_dim": 32,
                "window_schedule": "512,1024,2048,4096,8192,-1",
                "holo_gammas": "0.25,0.55,0.85",
                "lr_mult": 0.94,
                "seed_offset": 0,
                "start_ep": 0,
                "time_frac": 0.52,
                "max_steps": max(0, int(args.max_steps) // 2) if int(args.max_steps) > 0 else 0,
            },
            {
                "name": "m1_wide16_d1024",
                "layers": 16,
                "hidden": 1024,
                "mlp_dim": 3072,
                "heads": 16,
                "kv_heads": 16,
                "head_dim": 64,
                "rope_dim": 32,
                "window_schedule": "1024,2048,4096,8192,2048,-1",
                "holo_gammas": "0.38,0.68,0.88",
                "lr_mult": 1.00,
                "seed_offset": 137,
                "start_ep": s_ep_b,
                "time_frac": 0.48,
                "max_steps": max(0, int(args.max_steps) - int(args.max_steps) // 2) if int(args.max_steps) > 0 else 0,
            },
        ]
    if preset == "b6h_k2_990m":
        return [
            {
                "name": "m0_deep24_d1024",
                "layers": 24,
                "hidden": 1024,
                "mlp_dim": 3072,
                "heads": 16,
                "kv_heads": 16,
                "head_dim": 64,
                "rope_dim": 32,
                "window_schedule": "512,1024,2048,4096,8192,-1",
                "holo_gammas": "0.25,0.55,0.85",
                "lr_mult": 0.92,
                "seed_offset": 0,
                "start_ep": 0,
                "time_frac": 0.50,
                "max_steps": max(0, int(args.max_steps) // 2) if int(args.max_steps) > 0 else 0,
            },
            {
                "name": "m1_wide16_d1280",
                "layers": 16,
                "hidden": 1280,
                "mlp_dim": 3840,
                "heads": 20,
                "kv_heads": 20,
                "head_dim": 64,
                "rope_dim": 32,
                "window_schedule": "1024,2048,4096,8192,2048,-1",
                "holo_gammas": "0.38,0.68,0.88",
                "lr_mult": 0.94,
                "seed_offset": 137,
                "start_ep": 4,
                "time_frac": 0.50,
                "max_steps": max(0, int(args.max_steps) - int(args.max_steps) // 2) if int(args.max_steps) > 0 else 0,
            },
        ]

    # Default flagship `b6h_k2_1344m`:
    #   Member 0: Deep 24L x 1280D x 2816M (658.2M params, 2L=48/3L=72/4L=96 -> 0 ZeRO-1 padding across 8 GPUs)
    #   Member 1: Wide 16L x 1536D x 3840M (685.9M params, 2L=32/3L=48/4L=64 -> 0 ZeRO-1 padding across 8 GPUs)
    #   Complementary Golden-Ratio epoch start (`0` vs `4`), window cycles, holographic timescales, and seeds.
    return [
        {
            "name": "m0_deep24_d1280",
            "layers": 24,
            "hidden": 1280,
            "mlp_dim": 2816,
            "heads": 20,
            "kv_heads": 20,
            "head_dim": 64,
            "rope_dim": 32,
            "window_schedule": "512,1024,2048,4096,8192,-1",
            "holo_gammas": "0.25,0.55,0.85",
            "lr_mult": 0.90,
            "seed_offset": 0,
            "start_ep": 0,
            "time_frac": 0.50,
            "max_steps": max(0, int(args.max_steps) // 2) if int(args.max_steps) > 0 else 0,
        },
        {
            "name": "m1_wide16_d1536",
            "layers": 16,
            "hidden": 1536,
            "mlp_dim": 3840,
            "heads": 24,
            "kv_heads": 24,
            "head_dim": 64,
            "rope_dim": 32,
            "window_schedule": "1024,2048,4096,8192,2048,-1",
            "holo_gammas": "0.38,0.68,0.88",
            "lr_mult": 0.92,
            "seed_offset": 137,
            "start_ep": 4,
            "time_frac": 0.50,
            "max_steps": max(0, int(args.max_steps) - int(args.max_steps) // 2) if int(args.max_steps) > 0 else 0,
        },
    ]


@torch.no_grad()
def _collect_k2_arg_logits_local(
    model_a: M.MHGAU,
    model_b: M.MHGAU,
    ctok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_list_local,
    device: torch.device,
    max_rows: int = 6144,
):
    """Extracts raw `<tool_args>` (`cat in {6,7}`) logits `(Za, Zb, tgt, bytes, is_synth)` on local shard docs."""
    model_a.eval()
    if model_b is not None:
        model_b.eval()
    T_win = int(model_a.c["seq_len"])
    S_win = max(1, T_win // 2)
    eos_id = int(ctok.eos_id)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    pb_lens = ctok.pb_lens

    is_ink_a = isinstance(model_a, M.Inkling2Mini)
    has_b = model_b is not None
    is_ink_b = isinstance(model_b, M.Inkling2Mini) if has_b else False
    if not is_ink_a:
        r_dim_a = int(model_a.c.get("rope_dim", model_a.c["head_dim"] // 2))
        rope_a = M.rope_tables(T_win, r_dim_a, float(model_a.c["rope_theta"]), device)
    else:
        r_dim_a, rope_a = 0, None
    if has_b and not is_ink_b:
        r_dim_b = int(model_b.c.get("rope_dim", model_b.c["head_dim"] // 2))
        same_rope = (not is_ink_a) and (r_dim_a == r_dim_b) and (abs(float(model_a.c["rope_theta"]) - float(model_b.c["rope_theta"])) <= 1e-6)
        rope_b = rope_a if same_rope else M.rope_tables(T_win, r_dim_b, float(model_b.c["rope_theta"]), device)
    else:
        same_rope = True
        rope_b = None

    use_bf16 = device.type == "cuda"
    store_dt = torch.bfloat16 if use_bf16 else torch.float32
    Wa_t = model_a.effective_lm_head_weight().to(store_dt).t()
    Wb_t = model_b.effective_lm_head_weight().to(store_dt).t() if has_b else None
    ba_row = (
        model_a.head_bias.detach().to(device=device, dtype=torch.float32).view(1, -1)
        if getattr(model_a, "head_bias", None) is not None and model_a.head_bias.numel() > 0
        else None
    )
    bb_row = (
        model_b.head_bias.detach().to(device=device, dtype=torch.float32).view(1, -1)
        if has_b and getattr(model_b, "head_bias", None) is not None and model_b.head_bias.numel() > 0
        else None
    )

    za_parts, zb_parts, tgt_parts, bl_parts, syn_parts = [], [], [], [], []
    tot_rows = 0
    for doc in doc_list_local:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T_win)
            ids_np = np.asarray(toks[slo + lo:slo + hi], dtype=np.int64)
            cats_np = np.asarray(cats_mmap[slo + lo:slo + hi], dtype=np.uint8)
            sf = max(1, prev_hi - lo)
            c_sub = cats_np[sf:]
            m_any = (c_sub == 6) | (c_sub == 7)
            if np.any(m_any):
                q_np = np.flatnonzero(m_any) + (sf - 1)
                c_q = cats_np[q_np + 1]
                tgt_np = ids_np[q_np + 1]
                ids_2d = torch.from_numpy(ids_np[None]).to(device)
                ids_flat = ids_2d.reshape(-1)
                q_ix = torch.from_numpy(q_np).to(device=device, dtype=torch.long)

                if is_ink_a:
                    cu_a, mx_a = M.doc_boundaries(ids_2d, eos_id=eos_id)
                    h_a = model_a.hidden(ids_flat, cu_a, mx_a)
                else:
                    cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                    lp_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sl = (~dk) | (ids_flat == eot_id) if eot_id >= 0 else (~dk)
                    cos_a = rope_a[0].index_select(0, pos_ids)
                    sin_a = rope_a[1].index_select(0, pos_ids)
                    h_a = model_a.hidden(ids_flat, cos_a, sin_a, dk, cu, max(1, len(ids_np)), log_pos=lp_pos, sink_local=sl)
                za_f = (h_a.index_select(0, q_ix).to(store_dt) @ Wa_t).float()
                if ba_row is not None:
                    za_f.add_(ba_row)
                za_parts.append(za_f.to(store_dt))

                if has_b:
                    if is_ink_b:
                        cu_b, mx_b = M.doc_boundaries(ids_2d, eos_id=eos_id)
                        h_b = model_b.hidden(ids_flat, cu_b, mx_b)
                    else:
                        cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                        lp_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                        sl = (~dk) | (ids_flat == eot_id) if eot_id >= 0 else (~dk)
                        cos_b = rope_b[0].index_select(0, pos_ids)
                        sin_b = rope_b[1].index_select(0, pos_ids)
                        h_b = model_b.hidden(ids_flat, cos_b, sin_b, dk, cu, max(1, len(ids_np)), log_pos=lp_pos, sink_local=sl)
                    zb_f = (h_b.index_select(0, q_ix).to(store_dt) @ Wb_t).float()
                    if bb_row is not None:
                        zb_f.add_(bb_row)
                    zb_parts.append(zb_f.to(store_dt))

                tgt_parts.append(torch.from_numpy(tgt_np).to(device=device, dtype=torch.long))
                bl_parts.append(torch.from_numpy(pb_lens[tgt_np].astype(np.float64)).to(device=device))
                syn_parts.append(torch.from_numpy(c_q == 6).to(device=device))
                tot_rows += len(q_np)
            if hi >= n:
                break
            prev_hi = hi
            lo += S_win

    if tot_rows == 0:
        V = int(model_a.c["vocab"])
        return (
            torch.empty((0, V), dtype=store_dt, device=device),
            torch.empty((0, V), dtype=store_dt, device=device) if has_b else None,
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
            torch.empty((0,), dtype=torch.bool, device=device),
        )

    Za = torch.cat(za_parts, dim=0)
    Zb = torch.cat(zb_parts, dim=0) if has_b else None
    tgt = torch.cat(tgt_parts, dim=0)
    bl = torch.cat(bl_parts, dim=0)
    is_syn = torch.cat(syn_parts, dim=0)
    if Za.shape[0] > max_rows:
        stride_idx = torch.linspace(0, Za.shape[0] - 1, steps=max_rows, device=device).round().long()
        Za = Za.index_select(0, stride_idx)
        if has_b:
            Zb = Zb.index_select(0, stride_idx)
        tgt = tgt.index_select(0, stride_idx)
        bl = bl.index_select(0, stride_idx)
        is_syn = is_syn.index_select(0, stride_idx)
    return Za, Zb, tgt, bl, is_syn


@torch.no_grad()
def calibrate_k1_head_temp(
    model: M.MHGAU,
    ctok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    val_eval_docs,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
    smoke_small: bool,
):
    """Zero-eval-overhead post-SWA unseen-`/data/train` `lm_head` temperature `T*` fold (`1/T*` folded into `lm_head.weight`)."""
    t0 = time.perf_counter()
    local_val = val_eval_docs[rank::world] if len(val_eval_docs) > 0 else []
    Za, _, tgt, bl, is_syn = _collect_k2_arg_logits_local(
        model, None, ctok, toks, cats_mmap, offs, local_val, device,
        max_rows=512 if smoke_small else 8192,
    )
    if smoke_small and device.type != "cuda":
        tau_grid = [0.96, 1.00, 1.08, 1.18, 1.30]
    else:
        tau_grid = [0.92, 0.96, 1.00, 1.03, 1.06, 1.09, 1.12, 1.15, 1.18, 1.22, 1.26, 1.30, 1.35, 1.40]
    n_t = len(tau_grid)
    red_dev = device if (device.type == "cuda" or not use_ddp) else torch.device("cpu")
    # Slots: [0:bytes6, 1:bytes7, 2:rows] + 2*n_t ([syn_nll_k, cpy_nll_k] for each tau_k)
    stats_vec = torch.zeros(3 + 2 * n_t, dtype=torch.float64, device=red_dev)
    m_loc = Za.shape[0]
    if m_loc > 0:
        syn_mask = is_syn
        cpy_mask = ~is_syn
        stats_vec[0] = bl[syn_mask].sum().to(red_dev)
        stats_vec[1] = bl[cpy_mask].sum().to(red_dev)
        stats_vec[2] = float(m_loc)
        chk = 2048
        for k_i, tau in enumerate(tau_grid):
            inv_t = 1.0 / float(tau)
            syn_sum = 0.0
            cpy_sum = 0.0
            for s0 in range(0, m_loc, chk):
                s1 = min(m_loc, s0 + chk)
                lp = F.log_softmax(Za[s0:s1].float() * inv_t, dim=-1)
                nll = (-lp.gather(1, tgt[s0:s1, None])[:, 0]).double()
                sm = syn_mask[s0:s1]
                syn_sum += float(nll[sm].sum().item())
                cpy_sum += float(nll[~sm].sum().item())
            stats_vec[3 + 2 * k_i] = syn_sum
            stats_vec[3 + 2 * k_i + 1] = cpy_sum
    del Za
    if use_ddp and world > 1:
        dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
    sv = stats_vec.cpu().numpy()
    ln2 = math.log(2.0)
    b6, b7, tot_rows = float(sv[0]), float(sv[1]), int(round(sv[2]))
    tot_b = b6 + b7
    denom = max(1.0, tot_b * ln2)
    denom6 = max(1.0, b6 * ln2)
    denom7 = max(1.0, b7 * ln2)

    idx_1 = 0
    for k_i, tau in enumerate(tau_grid):
        if abs(tau - 1.0) < 1e-6:
            idx_1 = k_i
            break
    bpbs = [(float(sv[3 + 2 * k_i] + sv[3 + 2 * k_i + 1]) / denom) for k_i in range(n_t)]
    uncal_bpb = bpbs[idx_1]
    best_i = int(np.argmin(bpbs))
    best_tau = float(tau_grid[best_i])
    best_bpb = float(bpbs[best_i])
    applied = bool(tot_b > 0.0 and best_bpb < uncal_bpb - 1e-4 and abs(best_tau - 1.0) > 1e-6)
    if applied:
        inv_best = 1.0 / best_tau
        model.lm_head.weight.data.mul_(inv_best)
        if getattr(model, "head_bias", None) is not None and model.head_bias.numel() > 0:
            model.head_bias.data.mul_(inv_best)
    eff_i = best_i if applied else idx_1
    info = {
        "enabled": True,
        "applied": applied,
        "best_tau": round(best_tau if applied else 1.0, 4),
        "grid_best_tau": round(best_tau, 4),
        "uncal_bpb": round(uncal_bpb, 6),
        "cal_bpb": round(bpbs[eff_i], 6),
        "delta_bpb": round(bpbs[eff_i] - uncal_bpb, 6),
        "uncal_synth_bpb": round(float(sv[3 + 2 * idx_1]) / denom6, 6),
        "cal_synth_bpb": round(float(sv[3 + 2 * eff_i]) / denom6, 6),
        "uncal_copy_bpb": round(float(sv[3 + 2 * idx_1 + 1]) / denom7, 6),
        "cal_copy_bpb": round(float(sv[3 + 2 * eff_i + 1]) / denom7, 6),
        "rows": tot_rows,
        "val_bytes": int(round(tot_b)),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[temp_cal] {info}", flush=True)
    return info


@torch.no_grad()
def calibrate_k2_ensemble(
    model_a: M.MHGAU,
    model_b: M.MHGAU,
    ctok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    val_eval_docs,
    seen_train_eval_docs,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
    smoke_small: bool,
):
    """8-GPU distributed unseen-`/data/train` 4-DOF Hybrid Linear + PoE (`tau_a, tau_b, w_a, beta_geo`) calibration."""
    t0 = time.perf_counter()
    local_val = val_eval_docs[rank::world] if len(val_eval_docs) > 0 else []
    Za, Zb, tgt, bl, is_syn = _collect_k2_arg_logits_local(
        model_a, model_b, ctok, toks, cats_mmap, offs, local_val, device,
        max_rows=512 if smoke_small else 6144,
    )

    if smoke_small and device.type != "cuda":
        tau_grid = [0.97, 1.00, 1.03, 1.15]
        w_grid = [0.45, 0.50, 0.55]
        beta_grid = [0.0, 0.50, 1.00]
    else:
        tau_grid = [0.94, 0.98, 1.00, 1.04, 1.08, 1.12, 1.16, 1.21, 1.26, 1.32]
        w_grid = [0.38, 0.44, 0.48, 0.50, 0.52, 0.56, 0.62]
        beta_grid = [0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00]

    combos = [(ta, tb, wa, bg) for ta in tau_grid for tb in tau_grid for wa in w_grid for bg in beta_grid]
    n_cands = len(combos)
    # Header slots: [0:ma_nll6, 1:ma_nll7, 2:mb_nll6, 3:mb_nll7, 4:bytes6, 5:bytes7, 6:rows] + n_cands
    red_dev = device if (device.type == "cuda" or not use_ddp) else torch.device("cpu")
    stats_vec = torch.zeros(7 + n_cands, dtype=torch.float64, device=red_dev)

    m_loc = Za.shape[0]
    if m_loc > 0:
        syn_mask = is_syn
        cpy_mask = ~is_syn
        stats_vec[4] = bl[syn_mask].sum().to(red_dev)
        stats_vec[5] = bl[cpy_mask].sum().to(red_dev)
        stats_vec[6] = float(m_loc)

        lp_a1 = F.log_softmax(Za.float(), dim=-1)
        lp_b1 = F.log_softmax(Zb.float(), dim=-1)
        nll_a1 = (-lp_a1.gather(1, tgt[:, None])[:, 0]).double()
        nll_b1 = (-lp_b1.gather(1, tgt[:, None])[:, 0]).double()
        stats_vec[0] = nll_a1[syn_mask].sum().to(red_dev)
        stats_vec[1] = nll_a1[cpy_mask].sum().to(red_dev)
        stats_vec[2] = nll_b1[syn_mask].sum().to(red_dev)
        stats_vec[3] = nll_b1[cpy_mask].sum().to(red_dev)
        del lp_a1, lp_b1

        lp_a_cache = {}
        lp_b_cache = {}
        for ta in tau_grid:
            lp_f = F.log_softmax(Za.float() * (1.0 / ta), dim=-1)
            lp_a_cache[ta] = (lp_f, lp_f.gather(1, tgt[:, None])[:, 0])
        for tb in tau_grid:
            lp_f = F.log_softmax(Zb.float() * (1.0 / tb), dim=-1)
            lp_b_cache[tb] = (lp_f, lp_f.gather(1, tgt[:, None])[:, 0])

        cand_nlls = torch.zeros(n_cands, dtype=torch.float64, device=device)
        c_ptr = 0
        chk = 1024
        for ta in tau_grid:
            lpa_full, lpa_t = lp_a_cache[ta]
            for tb in tau_grid:
                lpb_full, lpb_t = lp_b_cache[tb]
                for wa in w_grid:
                    wb = 1.0 - wa
                    lp_lin_t = torch.logaddexp(lpa_t + math.log(wa), lpb_t + math.log(wb))
                    lse_geo_parts = []
                    for s0 in range(0, m_loc, chk):
                        s1 = min(m_loc, s0 + chk)
                        lse_geo_parts.append(
                            torch.logsumexp(wa * lpa_full[s0:s1] + wb * lpb_full[s0:s1], dim=-1)
                        )
                    lse_geo = torch.cat(lse_geo_parts, dim=0)
                    lp_geo_t = (wa * lpa_t + wb * lpb_t) - lse_geo
                    for bg in beta_grid:
                        if bg <= 1e-7:
                            lp_t = lp_lin_t
                        elif bg >= 1.0 - 1e-7:
                            lp_t = lp_geo_t
                        else:
                            lp_t = torch.logaddexp(
                                lp_lin_t + math.log(1.0 - bg),
                                lp_geo_t + math.log(bg),
                            )
                        cand_nlls[c_ptr] = (-lp_t).double().sum()
                        c_ptr += 1
        stats_vec[7:] = cand_nlls.to(red_dev)
        del lp_a_cache, lp_b_cache, cand_nlls

    del Za, Zb
    if use_ddp and world > 1:
        dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)

    sv = stats_vec.cpu().numpy()
    ln2 = math.log(2.0)
    b6, b7, tot_rows = float(sv[4]), float(sv[5]), int(round(sv[6]))
    tot_b = b6 + b7
    denom = max(1.0, tot_b * ln2)
    ma_bpb = float((sv[0] + sv[1]) / denom)
    mb_bpb = float((sv[2] + sv[3]) / denom)
    cand_bpbs = sv[7:] / denom

    def _find_idx(ta_q, tb_q, wa_q, bg_q):
        for idx_c, (ta, tb, wa, bg) in enumerate(combos):
            if abs(ta - ta_q) < 1e-6 and abs(tb - tb_q) < 1e-6 and abs(wa - wa_q) < 1e-6 and abs(bg - bg_q) < 1e-6:
                return idx_c
        return 0

    lin50_idx = _find_idx(1.00, 1.00, 0.50, 0.00)
    def50_idx = _find_idx(1.00, 1.00, 0.50, 0.50)
    poe50_idx = _find_idx(1.00, 1.00, 0.50, 1.00)
    lin50_bpb = float(cand_bpbs[lin50_idx])
    def50_bpb = float(cand_bpbs[def50_idx])
    poe50_bpb = float(cand_bpbs[poe50_idx])
    best_idx = int(np.argmin(cand_bpbs))
    best_bpb = float(cand_bpbs[best_idx])

    if tot_b >= 4096.0 and (def50_bpb - best_bpb) >= 5e-5:
        tau_a, tau_b, w_a, beta_geo = combos[best_idx]
        cal_bpb = best_bpb
        mode_str = "calibrated_4dof"
    elif tot_b >= 4096.0 and lin50_bpb < def50_bpb - 2e-5:
        tau_a, tau_b, w_a, beta_geo = (1.00, 1.00, 0.50, 0.00)
        cal_bpb = lin50_bpb
        mode_str = "default_lin50"
    else:
        tau_a, tau_b, w_a, beta_geo = (1.00, 1.00, 0.50, 0.50)
        cal_bpb = def50_bpb
        mode_str = "default_hyb50"

    ens_cfg = {
        "enabled": True,
        "w_a": round(float(w_a), 6),
        "beta_geo": round(float(beta_geo), 6),
        "inv_tau_a": round(1.0 / float(tau_a), 6),
        "inv_tau_b": round(1.0 / float(tau_b), 6),
        "logits_chunk": 2048,
    }

    # Evaluate final calibrated ensemble on seen_train_eval_docs (1 forward pass, zero grid search) for gap telemetry!
    local_seen = seen_train_eval_docs[rank::world] if len(seen_train_eval_docs) > 0 else []
    Za_s, Zb_s, tgt_s, bl_s, _ = _collect_k2_arg_logits_local(
        model_a, model_b, ctok, toks, cats_mmap, offs, local_seen, device,
        max_rows=512 if smoke_small else 4096,
    )
    seen_vec = torch.zeros(2, dtype=torch.float64, device=red_dev)
    if Za_s.shape[0] > 0:
        lpa_s = F.log_softmax(Za_s.float() * ens_cfg["inv_tau_a"], dim=-1)
        lpb_s = F.log_softmax(Zb_s.float() * ens_cfg["inv_tau_b"], dim=-1)
        lp_ens_s = M.blend_ensemble_logprobs(lpa_s, lpb_s, ens_cfg)
        nll_s = (-lp_ens_s.gather(1, tgt_s[:, None])[:, 0]).double().sum()
        seen_vec[0] = nll_s.to(red_dev)
        seen_vec[1] = bl_s.sum().to(red_dev)
    del Za_s, Zb_s
    if use_ddp and world > 1:
        dist.all_reduce(seen_vec, op=dist.ReduceOp.SUM)
    sv_s = seen_vec.cpu().numpy()
    seen_bpb = float(sv_s[0] / max(1.0, sv_s[1] * ln2)) if sv_s[1] > 0 else 0.0

    best_single = min(ma_bpb, mb_bpb)
    cal_info = {
        "mode": mode_str,
        "val_rows": tot_rows,
        "val_bytes": int(round(tot_b)),
        "seen_bytes": int(round(sv_s[1])),
        "m_a_bpb": round(ma_bpb, 6),
        "m_b_bpb": round(mb_bpb, 6),
        "lin50_bpb": round(lin50_bpb, 6),
        "hyb50_bpb": round(def50_bpb, 6),
        "poe50_bpb": round(poe50_bpb, 6),
        "cal_bpb": round(cal_bpb, 6),
        "seen_bpb": round(seen_bpb, 6),
        "gap_bpb": round(cal_bpb - seen_bpb, 6),
        "ens_gain_vs_best_single": round(cal_bpb - best_single, 6),
        "cal_gain_vs_lin50": round(cal_bpb - lin50_bpb, 6),
        "tau_a": round(float(tau_a), 4),
        "tau_b": round(float(tau_b), 4),
        "w_a": round(float(w_a), 4),
        "beta_geo": round(float(beta_geo), 4),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[k2_calibrate] {cal_info}", flush=True)
    return ens_cfg, cal_info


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
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(16777216)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    pigz_bin = shutil.which("pigz")
    if pigz_bin:
        p = subprocess.Popen([pigz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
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
    gz_bin = shutil.which("gzip")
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
        self.decode_pieces = None
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        self.ws_tok_ids = tuple(sorted({i for i, b in enumerate(pb) if b in (b"/workspace", b"workspace")}))

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self.decode_pieces is None:
            try:
                from source_bytes import PackedBytes
                self.decode_pieces = PackedBytes(self.pb).text
            except Exception:
                self.decode_pieces = lambda ids: b"".join(map(self.pb.__getitem__, ids.tolist())).decode("utf-8", "replace")
        return self.decode_pieces(toks[lo:hi]), has_bos, has_eos


_RE_WS_LOC = re.compile(
    r"(?:located at `/workspace/|\[Current working directory: /workspace/|<uploaded_files>\s*/workspace/)([A-Za-z0-9._-]+)"
)
_RE_WS_ANY = re.compile(r"/workspace/([A-Za-z0-9._-]+)")
_RE_VER_SUFFIX = re.compile(r"^(.+)__[0-9][A-Za-z0-9._-]*$")
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _dir_to_repo_key(name: str) -> str:
    if not name:
        return ""
    m_v = _RE_VER_SUFFIX.match(name)
    if m_v and "__" in m_v.group(1):
        base = m_v.group(1)
    elif name.count("__") >= 2:
        parts = name.split("__")
        base = f"{parts[0]}__{'__'.join(parts[1:-1])}"
    else:
        base = name
    return base.replace("__", "_", 1).lower()


def is_sub10_repo_key(rk: str) -> bool:
    """Canonical Group B `[B][15m-sub10]` predicate (`ASSIGNMENTS.md` §4): `sha1(repo_key)` hex digest ends in `'0'`."""
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip exact `repo_key` extractor on decoded session text."""
    if not s:
        return ""
    head = s[:32768]
    m = _RE_WS_LOC.search(head)
    if m:
        return _dir_to_repo_key(m.group(1))
    m2 = _RE_WS_ANY.search(head)
    if m2 and "__" in m2.group(1):
        return _dir_to_repo_key(m2.group(1))
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    c = collections.Counter()
    for m_p in _RE_REPO_PATH_STR.finditer(scan):
        name = m_p.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return ""
    return _dir_to_repo_key(c.most_common(1)[0][0])


def extract_exact_repo_key(src_toks, slo: int, shi: int, src_dec: SourceDecoder) -> str:
    """Zero-gzip 100.000% bit-exact `repo_key` extractor directly from `tokens.bin` (`48,035/48,035`, `sr-30@ff5eb012`)."""
    if shi <= slo:
        return ""
    ws_ids = src_dec.ws_tok_ids
    if not ws_ids:
        snip, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
        return _extract_repo_name_str(snip)
    mid = min(shi, slo + 8192)
    arr = src_toks[slo:mid]
    hits = (
        np.nonzero((arr == ws_ids[0]) | (arr == ws_ids[1]))[0]
        if len(ws_ids) == 2
        else np.nonzero(np.isin(arr, ws_ids))[0]
    )
    best_ws = ""
    for h in hits:
        snip, _, _ = src_dec.decode_body(src_toks, slo + max(0, int(h) - 8), min(shi, slo + int(h) + 16))
        m = _RE_WS_LOC.search(snip)
        if m:
            return _dir_to_repo_key(m.group(1))
        if not best_ws:
            m2 = _RE_WS_ANY.search(snip)
            if m2 and "__" in m2.group(1):
                best_ws = m2.group(1)
    if shi > mid:
        arr2 = src_toks[mid:shi]
        hits2 = (
            np.nonzero((arr2 == ws_ids[0]) | (arr2 == ws_ids[1]))[0]
            if len(ws_ids) == 2
            else np.nonzero(np.isin(arr2, ws_ids))[0]
        )
        for h in hits2:
            snip, _, _ = src_dec.decode_body(src_toks, mid + max(0, int(h) - 8), min(shi, mid + int(h) + 16))
            m = _RE_WS_LOC.search(snip)
            if m:
                return _dir_to_repo_key(m.group(1))
            if not best_ws:
                m2 = _RE_WS_ANY.search(snip)
                if m2 and "__" in m2.group(1):
                    best_ws = m2.group(1)
    if best_ws:
        return _dir_to_repo_key(best_ws)
    snip0, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 3072))
    return _extract_repo_name_str(snip0)


_SUB10_SCAN_CTX = None


def _sub10_scan_worker(rng_pair):
    lo_d, hi_d = rng_pair
    src_toks, src_offs, src_dec = _SUB10_SCAN_CTX
    out = []
    for idx in range(lo_d, hi_d):
        rk = extract_exact_repo_key(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]), src_dec)
        if is_sub10_repo_key(rk):
            out.append(idx)
    return out


def fast_scan_sub10_indices(src_toks, src_offs: np.ndarray, src_dec: SourceDecoder) -> np.ndarray:
    """Zero-gzip forked `tokens.bin` scan returning the exact canonical `sub10` indices (`3,709` docs in `~0.4s`)."""
    global _SUB10_SCAN_CTX
    n_docs = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_workers = min(64, max(1, n_cpu - 2), max(1, n_docs // 64))
    src_dec.decode_pieces = None
    if n_workers <= 1 or n_docs < 256:
        kept = [
            idx for idx in range(n_docs)
            if is_sub10_repo_key(extract_exact_repo_key(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]), src_dec))
        ]
        return np.asarray(kept, dtype=np.int64)
    bounds = np.linspace(0, n_docs, n_workers + 1, dtype=np.int64)
    tasks = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_workers)]
    _SUB10_SCAN_CTX = (src_toks, src_offs, src_dec)
    try:
        mp_ctx = multiprocessing.get_context("fork")
        pool = mp_ctx.Pool(processes=n_workers)
        try:
            parts = pool.map(_sub10_scan_worker, tasks)
        finally:
            pool.close()
            pool.join()
    finally:
        _SUB10_SCAN_CTX = None
    kept = []
    for p in parts:
        kept.extend(p)
    return np.asarray(sorted(kept), dtype=np.int64)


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
    sys_macro: int = 0,
    strip_bodies_in_bpe: bool = True,
    extra_root: str = "",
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

    scan_idxs = cand_idxs[:min(128, len(cand_idxs))]
    if int(sys_macro) >= 2 and len(scan_idxs) >= 16:
        # Lossless recurring non-argument `<tool_response>` bracketed scaffold lines/prefixes (`sr-53/static-macro-1620`)
        pat_br = re.compile(r"\[[^\n\[\]]{20,80}\]")
        pat_pr = re.compile(r"\[[A-Za-z][A-Za-z0-9 _-]{12,50}: ")
        br_occ, br_docs = collections.Counter(), collections.Counter()
        pr_occ, pr_docs = collections.Counter(), collections.Counter()
        tc_arg_spans = []
        n_scan = len(scan_idxs)
        for idx in scan_idxs:
            lo_m, hi_m = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            s_full, _, _ = src_dec.decode_body(src_toks, lo_m, hi_m)
            e0 = s_full.find("<|eot_id|>")
            rest = s_full[e0 + len("<|eot_id|>"):] if e0 >= 0 else s_full
            non_tc_parts = []
            pos_tc = 0
            while True:
                a_tc = rest.find("<tool_call>", pos_tc)
                if a_tc < 0:
                    non_tc_parts.append(rest[pos_tc:])
                    break
                non_tc_parts.append(rest[pos_tc:a_tc])
                b_tc = rest.find("</tool_call>", a_tc + 11)
                if b_tc < 0:
                    tc_arg_spans.append(rest[a_tc:])
                    break
                tc_arg_spans.append(rest[a_tc:b_tc + 12])
                pos_tc = b_tc + 12
            clean = "".join(non_tc_parts)
            seen_b, seen_p = set(), set()
            for m in pat_br.finditer(clean):
                st = m.group(0)
                if not any(ch in st for ch in '<>"{}') and all(sp not in st for sp in specials):
                    br_occ[st] += 1
                    if st not in seen_b:
                        seen_b.add(st)
                        br_docs[st] += 1
            for m in pat_pr.finditer(clean):
                st = m.group(0)
                if not any(ch in st for ch in '<>"{}') and all(sp not in st for sp in specials):
                    pr_occ[st] += 1
                    if st not in seen_p:
                        seen_p.add(st)
                        pr_docs[st] += 1
        min_docs = max(6, int(0.40 * n_scan))
        min_occ = max(32, int(1.15 * n_scan))
        cands_br = [
            st for st, occ in sorted(br_occ.items(), key=lambda kv: -kv[1] * len(kv[0]))
            if br_docs[st] >= min_docs and occ >= min_occ
        ][:6]
        cands_pr = [
            st for st, occ in sorted(pr_occ.items(), key=lambda kv: -kv[1] * len(kv[0]))
            if pr_docs[st] >= min_docs and occ >= min_occ and not any(st in b for b in cands_br)
        ][:2]
        tc_joined = "\n".join(tc_arg_spans)
        for st in cands_br + cands_pr:
            if st not in special_set and st not in tc_joined:
                specials.append(st)
                special_set.add(st)

    bodies = []
    if int(sys_macro) >= 1 and src_dec.eot_id is not None:
        # Lossless recurring `<system>` body macro symbols across primary + active extra pools (`sr-53/system-body-token`)
        counts = collections.Counter()
        for idx in scan_idxs:
            lo_s, hi_s = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo_s:min(hi_s, lo_s + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo_s, lo_s + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        counts[body] += 1
        if extra_root and os.path.isdir(extra_root):
            import gzip
            bos_lit = "<|begin_of_text|>"
            eot_lit = "<|eot_id|>"
            hdr_len = len(M.SYSTEM_HEADER)
            try:
                ext_subs = sorted(os.listdir(extra_root))
            except OSError:
                ext_subs = []
            for sub in ext_subs:
                gz_path = os.path.join(extra_root, str(sub), "sessions.jsonl.gz")
                if not os.path.isfile(gz_path):
                    continue
                try:
                    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f_gz:
                        for l_i, line in enumerate(f_gz):
                            if l_i >= 24:
                                break
                            try:
                                tx = json.loads(line).get("text") or ""
                            except Exception:
                                continue
                            st_off = len(bos_lit) if tx.startswith(bos_lit) else 0
                            if tx.startswith(M.SYSTEM_HEADER, st_off):
                                b0 = st_off + hdr_len
                                b1 = tx.find(eot_lit, b0, b0 + 32780)
                                if b1 >= 0:
                                    body = tx[b0:b1]
                                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                                        counts[body] += 1
                except Exception:
                    pass
        bodies = [body for body, n in counts.most_common(4) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        if strip_bodies_in_bpe:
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
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
        system_bodies=system_bodies,
    )

    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    """Picks disk-backed temp dir (evictable page cache, preventing Cause N6 cgroup RAM OOM)."""
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    cands = (tempfile.gettempdir(), fallback_parent)
    for base in cands:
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
        meta = [tmp_dir, int(n_use), float(cal_mb_s)]
    else:
        meta = [None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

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
class BaseTagger:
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

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, demote_empty_args: bool = False
    ) -> np.ndarray:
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
                        for a_sp, b_sp in arg_spans:
                            is_arg = is_sc & (last_b >= a_sp) & (last_b < b_sp)
                            if demote_empty_args and (b_sp - a_sp) <= 16 and b_raw[a_sp:b_sp].translate(None, b" \t\r\n") == b"{}":
                                body_cat[is_arg] = 1
                            else:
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
            canon_ids = self.canon_lut[ids64].astype(np.int64)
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


from atomic_tagger import AtomicThinkMixin


class ToolArgsTokenTagger(AtomicThinkMixin, BaseTagger):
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


def load_source_tokens(split_dir: str, tok_src_path: str = "", cache_dir: str = ""):
    tok_bin = os.path.join(split_dir, "tokens.bin")
    off_npy = os.path.join(split_dir, "offsets.npy")
    if os.path.isfile(tok_bin) and os.path.isfile(off_npy):
        toks = np.memmap(tok_bin, dtype=np.uint32, mode="r")
        off = np.load(off_npy)
        return toks, off
    if cache_dir:
        c_bin = os.path.join(cache_dir, "tokens.bin")
        c_off = os.path.join(cache_dir, "offsets.npy")
        if os.path.isfile(c_bin) and os.path.isfile(c_off):
            return np.memmap(c_bin, dtype=np.uint32, mode="r"), np.load(c_off)
    if not tok_src_path:
        raise FileNotFoundError(f"Missing tokens.bin/offsets.npy in {split_dir} and no tok_src_path given")
    raw_cands = ("sessions.jsonl.gz", "traces.jsonl.gz", "sessions.jsonl", "traces.jsonl")
    raw_path = ""
    for rc in raw_cands:
        cand_p = os.path.join(split_dir, rc)
        if os.path.isfile(cand_p):
            raw_path = cand_p
            break
    if not raw_path:
        for fn in sorted(os.listdir(split_dir)):
            if fn.endswith(".jsonl.gz") or fn.endswith(".jsonl"):
                raw_path = os.path.join(split_dir, fn)
                break
    if not raw_path:
        raise FileNotFoundError(f"No tokens.bin or *.jsonl[.gz] found in {split_dir}")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok_src_path)
    bos_id = tk.token_to_id("<|begin_of_text|>")
    eos_id = tk.token_to_id("<|end_of_text|>")
    bos_id = int(M.BOS_ID if bos_id is None else bos_id)
    eos_id = int(M.EOS_ID if eos_id is None else eos_id)
    out_dir = cache_dir if cache_dir else tempfile.mkdtemp(prefix="nanotb_src_fb_")
    os.makedirs(out_dir, exist_ok=True)
    tmp_bin = os.path.join(out_dir, f"tokens.bin.tmp.{os.getpid()}")
    tmp_off = os.path.join(out_dir, f"offsets.tmp.{os.getpid()}.npy")
    offs_list = []
    cur_pos = 0
    opener = gzip.open if raw_path.endswith(".gz") else open
    batch_txt = []

    def _flush_batch(f_out):
        nonlocal cur_pos
        if not batch_txt:
            return
        encs = tk.encode_batch(batch_txt, add_special_tokens=False)
        chunks = []
        for enc in encs:
            ids = enc.ids
            if not ids:
                continue
            lead = [bos_id] if ids[0] != bos_id else []
            tail = [eos_id] if ids[-1] != eos_id else []
            arr = np.asarray(lead + list(ids) + tail, dtype=np.uint32)
            nxt = cur_pos + len(arr)
            offs_list.append((cur_pos, nxt))
            cur_pos = nxt
            chunks.append(arr)
        if chunks:
            f_out.write(np.concatenate(chunks).tobytes())
        batch_txt.clear()

    with opener(raw_path, "rt", encoding="utf-8", errors="replace") as f_in, open(tmp_bin, "wb") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text") if isinstance(obj, dict) else None
            if isinstance(txt, str) and txt:
                batch_txt.append(txt)
                if len(batch_txt) >= 128:
                    _flush_batch(f_out)
        _flush_batch(f_out)
    off_arr = np.asarray(offs_list, dtype=np.int64).reshape(-1, 2) if offs_list else np.zeros((0, 2), dtype=np.int64)
    np.save(tmp_off, off_arr)
    fin_bin = os.path.join(out_dir, "tokens.bin")
    fin_off = os.path.join(out_dir, "offsets.npy")
    os.replace(tmp_bin, fin_bin)
    os.replace(tmp_off, fin_off)
    return np.memmap(fin_bin, dtype=np.uint32, mode="r"), np.load(fin_off)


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
    """Picks up to `k_holdout` strictly tier-prioritized unseen-repo (then singleton-prompt) sessions from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))

    picked = []
    seen_set = set()
    res_arr = None
    has_res1 = False
    if meta is not None:
        res_arr, repos, _ = meta
        has_res1 = bool(res_arr is not None and len(res_arr) == n and int(np.sum(res_arr == 1)) >= max(16, k_holdout))
        rc = collections.Counter(r for r in repos if r)
        t1_all = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
        t1_r1 = [i for i in t1_all if res_arr[i] == 1] if has_res1 else t1_all
        t1_r0 = [i for i in t1_all if res_arr[i] != 1] if has_res1 else []
        rng.shuffle(t1_r1)
        rng.shuffle(t1_r0)
        t1 = t1_r1 + ([] if len(t1_r1) >= k_holdout else t1_r0)
        picked.extend(t1[:k_holdout])
        seen_set.update(picked)

        # Tier 1b: Whole 2-doc repos (`rc==2`) — holding out BOTH docs keeps the entire repo 100% unseen in training!
        if len(picked) < k_holdout:
            by_r2 = collections.defaultdict(list)
            for i in range(n):
                if repos[i] and rc[repos[i]] == 2:
                    by_r2[repos[i]].append(i)
            r2_pairs = [
                grp for grp in by_r2.values()
                if len(grp) == 2 and any(min_l <= lens[j] <= max_l for j in grp) and all(lens[j] >= 512 for j in grp)
            ]
            if has_res1:
                r2_all_r1 = [grp for grp in r2_pairs if all(res_arr[j] == 1 for j in grp)]
                r2_any_r1 = [grp for grp in r2_pairs if (not all(res_arr[j] == 1 for j in grp)) and any(res_arr[j] == 1 for j in grp)]
                rng.shuffle(r2_all_r1)
                rng.shuffle(r2_any_r1)
                r2_ordered = r2_all_r1 + r2_any_r1
            else:
                rng.shuffle(r2_pairs)
                r2_ordered = r2_pairs
            for grp in r2_ordered:
                if len(picked) + 2 > k_holdout:
                    break
                for j in grp:
                    if j not in seen_set:
                        picked.append(j)
                        seen_set.add(j)

    if len(picked) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        t2_all = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen_set]
        if has_res1:
            t2_r1 = [i for i in t2_all if res_arr[i] == 1]
            t2_r0 = [i for i in t2_all if res_arr[i] != 1]
            rng.shuffle(t2_r1)
            rng.shuffle(t2_r0)
            t2 = t2_r1 + t2_r0
        else:
            rng.shuffle(t2_all)
            t2 = t2_all
        need = k_holdout - len(picked)
        picked.extend(t2[:need])
        seen_set.update(picked)

    if len(picked) < k_holdout:
        t3_all = [i for i in range(n) if lens[i] >= min_l and i not in seen_set]
        if has_res1:
            t3_r1 = [i for i in t3_all if res_arr[i] == 1]
            t3_r0 = [i for i in t3_all if res_arr[i] != 1]
            rng.shuffle(t3_r1)
            rng.shuffle(t3_r0)
            t3 = t3_r1 + t3_r0
        else:
            rng.shuffle(t3_all)
            t3 = t3_all
        need = k_holdout - len(picked)
        picked.extend(t3[:need])

    if not picked:
        return []
    return sorted(int(x) for x in picked[:k_holdout])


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
    fix_sampler_q: bool = True,
):
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    if one_win_per_sess:
        n_ch_est = np.maximum(1, lens // max(1, 3 * int(T)))
        eff_L = np.where(lens <= T, lens, n_ch_est * int(T)).astype(np.float64)
    else:
        eff_L = lens.astype(np.float64)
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

    if fix_sampler_q:
        # Decouple global `res_factor` from within-repo `dup_factor` (`@sr-39 #a9cebe1`, `@sr-32 #c0818bf`, `@sr-30`)
        res_factor = np.ones(N, dtype=np.float64)
        if use_res:
            res_factor[res_arr == 0] = float(res0_rel)
        dup_factor = np.ones(N, dtype=np.float64)
        if use_inst:
            dup_factor[~is_prim] = float(dup_rel)
        res_factor[is_hold] = 0.0
        dup_factor[is_hold] = 0.0
        repo_dup_num = np.bincount(repo_ids, weights=eff_L_train * dup_factor, minlength=n_repos)
        mean_dup = repo_dup_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * res_factor * (dup_factor / np.maximum(mean_dup[repo_ids], 1e-6))
    else:
        q_raw = np.ones(N, dtype=np.float64)
        if use_res:
            q_raw[res_arr == 0] *= float(res0_rel)
        if use_inst:
            q_raw[~is_prim] *= float(dup_rel)
        q_raw[is_hold] = 0.0
        repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
        mean_q = repo_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * (q_raw / np.maximum(mean_q[repo_ids], 1e-6))
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    active_mask = (~is_hold) & (score > 1e-12)
    active_eff = float(eff_L_train[active_mask].sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    elif active_eff <= 0.0:
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        target_t = min(float(tier_a_frac) * tot_eff, 0.995 * active_eff)
        if target_t >= 0.9949 * active_eff:
            p_inc = np.where(active_mask, 1.0, 0.0).astype(np.float32)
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


def sample_seen_train_eval_docs(
    offs: np.ndarray,
    repo_ids: np.ndarray,
    p_inc: np.ndarray,
    train_excl_set: set,
    k_docs: int,
    seed: int,
) -> list[int]:
    """Deterministic seen-train probe (`1` trajectory per distinct training repo, isolated RNG) to measure train-vs-val memorization gap."""
    k_docs = max(0, int(k_docs))
    if k_docs <= 0 or len(offs) == 0:
        return []
    rng = np.random.default_rng((int(seed), 88881))
    by_repo = collections.defaultdict(list)
    for i in range(len(offs)):
        if i in train_excl_set or p_inc[i] <= 0.0:
            continue
        n_tok = int(offs[i, 1] - offs[i, 0])
        if n_tok >= 512:
            by_repo[int(repo_ids[i])].append((float(p_inc[i]), n_tok, i))
    cand_repos = sorted(by_repo.keys())
    if not cand_repos:
        return [i for i in range(min(k_docs, len(offs))) if i not in train_excl_set][:k_docs]
    rng.shuffle(cand_repos)
    picked = []
    for r_id in cand_repos:
        grp = sorted(by_repo[r_id], key=lambda x: (-x[0], -min(x[1], 32768), x[2]))
        picked.append(int(grp[0][2]))
        if len(picked) >= k_docs:
            break
    return sorted(picked)


def _splitmix64_u64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def build_arg_block_cumsum(cats_a, cats_b=None, block_shift: int = 8) -> np.ndarray:
    """Chunked 256-token block prefix sum of `<tool_args>` tokens `(cats == 6) | (cats == 7)` across 1 or 2 memmaps."""
    blk = 1 << int(block_shift)
    n_a = len(cats_a)
    n_b = len(cats_b) if cats_b is not None else 0
    n_tot = n_a + n_b
    n_blks = (n_tot + blk - 1) >> int(block_shift)
    ps = np.zeros(n_blks + 1, dtype=np.int64)
    if n_tot == 0:
        return ps
    chunk_toks = 65536 * blk
    for b0 in range(0, n_blks, 65536):
        t0 = b0 * blk
        t1 = min(n_tot, t0 + chunk_toks)
        if cats_b is None or t1 <= n_a:
            sl = np.asarray(cats_a[t0:t1], dtype=np.uint8)
        elif t0 >= n_a:
            sl = np.asarray(cats_b[t0 - n_a : t1 - n_a], dtype=np.uint8)
        else:
            sl = np.concatenate([
                np.asarray(cats_a[t0:n_a], dtype=np.uint8),
                np.asarray(cats_b[0 : t1 - n_a], dtype=np.uint8),
            ])
        rem = (-len(sl)) % blk
        m = (sl == 6) | (sl == 7)
        if rem > 0:
            m = np.pad(m, (0, rem), mode="constant", constant_values=False)
        b_cnt = m.reshape(-1, blk).sum(axis=1, dtype=np.int64)
        b1 = b0 + len(b_cnt)
        ps[b0 + 1 : b1 + 1] = ps[b0] + np.cumsum(b_cnt, dtype=np.int64)
    return ps


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    golden_part_tile: bool = False,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    repo_ids: np.ndarray = None,
    disperse: bool = False,
    seed: int = 0,
    arg_blk_ps: np.ndarray = None,
    argdense_k: int = 1,
):
    """Packs `<=T` sessions intact and `>T` sessions via Golden-Partition or 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 2)
    phi = 0.6180339887498949
    n_sh = len(sess_hashes) if sess_hashes is not None else 0
    jit_rng = np.random.default_rng((int(seed), 77713, int(epoch))) if disperse else None
    jit_max = max(2, T // 32)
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
                jit = int(jit_rng.integers(0, jit_max)) if jit_rng is not None else 0
                short_segs.append((-(n + jit), n, s_idx, slo, shi, 0))
        elif golden_part_tile:
            # Exact Disjoint Golden-Phase Partition Tiling (`0` target overlap, `100%` session token coverage, `bpb.py`-aligned warmup)
            warm_p = min(max(128, int(ctx_warmup), T // 8), T // 2)
            full_bins.append([(s_idx, slo, slo + T, 0)])
            cur = T
            hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if s_idx < n_sh else ((s_idx * 2654435761) & 0xFFFFFFFF)
            max_shift = min(max(0, S - warm_p), max(0, n - T - warm_p))
            if int(epoch) >= 1 and max_shift > 0:
                phi_frac = ((int(epoch) * phi) + (hv / 4294967296.0)) % 1.0
                shift = min(max_shift, int(phi_frac * (max_shift + 1)))
            else:
                shift = 0
            first_cont = True
            while cur < n:
                if first_cont:
                    lo = T - warm_p - shift
                    sf = T - lo
                    first_cont = False
                else:
                    lo = cur - warm_p
                    sf = warm_p
                hi = min(n, lo + T)
                seg_len = hi - lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    jit = int(jit_rng.integers(0, jit_max)) if jit_rng is not None else 0
                    short_segs.append((-(seg_len + jit), seg_len, s_idx, slo + lo, slo + hi, sf))
                cur = hi
        elif one_win_per_sess:
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if (sess_hashes is not None and s_idx < n_sh) else s_idx
            n_chunks = max(1, n // max(1, 3 * T)) if (arg_blk_ps is not None and int(argdense_k) > 1) else 1
            for c_idx in range(n_chunks):
                if n_chunks == 1:
                    c_slo, c_shi = slo, shi
                    w0_warm = 0
                else:
                    t_lo = slo + (c_idx * n) // n_chunks
                    t_hi = slo + ((c_idx + 1) * n) // n_chunks
                    c_slo = slo if c_idx == 0 else max(slo, t_lo - warm)
                    c_shi = t_hi
                    w0_warm = 0 if c_idx == 0 else (t_lo - c_slo)
                c_n = c_shi - c_slo
                if c_n <= T:
                    if c_n == T:
                        full_bins.append([(s_idx, c_slo, c_shi, w0_warm)])
                    elif c_n > w0_warm:
                        jit = int(jit_rng.integers(0, jit_max)) if jit_rng is not None else 0
                        short_segs.append((-(c_n + jit), c_n, s_idx, c_slo, c_shi, w0_warm))
                    continue
                n_win = (c_n - T + S - 1) // S + 1
                if arg_blk_ps is not None and int(argdense_k) > 1 and n_win > 1:
                    k_cand = int(argdense_k)
                    base_h = (
                        ((int(seed) & 0xFFFFFFFF) << 32)
                        ^ ((int(epoch) & 0xFFFF) << 48)
                        ^ (((hv + c_idx * 0x517CC1B7) & 0x7FFFFFFF))
                    )
                    best_w = 0
                    best_sc = -1
                    max_bi = len(arg_blk_ps) - 1
                    for c_j in range(k_cand):
                        wc = _splitmix64_u64(base_h + c_j * 0x9E3779B97F4A7C15) % n_win
                        if wc == 0:
                            sup_lo, sup_hi = c_slo + w0_warm, c_slo + T
                        elif wc == n_win - 1:
                            sup_lo, sup_hi = c_shi - T + warm, c_shi
                        else:
                            sup_lo = c_slo + wc * S + warm
                            sup_hi = c_slo + wc * S + T
                        b0_i = min(max_bi, sup_lo >> 8)
                        b1_i = min(max_bi, max(b0_i, sup_hi >> 8))
                        sc = int(arg_blk_ps[b1_i] - arg_blk_ps[b0_i])
                        if sc > best_sc:
                            best_sc = sc
                            best_w = wc
                    w = best_w
                else:
                    w = (int(epoch) + hv + c_idx) % n_win
                if w == 0:
                    full_bins.append([(s_idx, c_slo, c_slo + T, w0_warm)])
                elif w == n_win - 1:
                    full_bins.append([(s_idx, c_shi - T, c_shi, warm)])
                else:
                    lo = w * S
                    full_bins.append([(s_idx, c_slo + lo, c_slo + lo + T, warm)])
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = prev - lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    packed_repos = [] if (disperse and repo_ids is not None) else None
    heap = []
    for _, seg_len, s_idx, a_lo, a_hi, sf in short_segs:
        r_id = int(repo_ids[s_idx]) if (packed_repos is not None and s_idx >= 0) else -1
        placed = False
        if heap and heap[0][0] + seg_len <= T:
            if packed_repos is None:
                used, b_idx = heapq.heappop(heap)
                packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
                if used + seg_len < T:
                    heapq.heappush(heap, (used + seg_len, b_idx))
                placed = True
            else:
                popped = []
                chosen = None
                while heap and heap[0][0] + seg_len <= T and len(popped) < 8:
                    cand = heapq.heappop(heap)
                    if r_id not in packed_repos[cand[1]]:
                        chosen = cand
                        break
                    popped.append(cand)
                if chosen is None and popped:
                    chosen = popped.pop(0)
                for item in popped:
                    heapq.heappush(heap, item)
                if chosen is not None:
                    used, b_idx = chosen
                    packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
                    packed_repos[b_idx].add(r_id)
                    if used + seg_len < T:
                        heapq.heappush(heap, (used + seg_len, b_idx))
                    placed = True
        if not placed:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf)])
            if packed_repos is not None:
                packed_repos.append({r_id})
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
    repo_ids: np.ndarray = None,
    disperse: bool = False,
    seed: int = 0,
    golden_part_tile: bool = False,
    arg_blk_ps: np.ndarray = None,
    argdense_k: int = 1,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    eff_sh_pack = 1 if disperse else eff_shards
    if eff_sh_pack <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                golden_part_tile=golden_part_tile,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                repo_ids=repo_ids, disperse=disperse, seed=seed,
                arg_blk_ps=arg_blk_ps, argdense_k=argdense_k,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_sh_pack):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        golden_part_tile=golden_part_tile,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        repo_ids=repo_ids, disperse=disperse, seed=seed,
                        arg_blk_ps=arg_blk_ps, argdense_k=argdense_k,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    bin_repo_ids = None
    if disperse and repo_ids is not None:
        bin_repo_ids = np.empty(len(all_bins), dtype=np.int64)
        for b_i, segs in enumerate(all_bins):
            dom_s = max(segs, key=lambda sg: sg[2] - sg[1])[0]
            bin_repo_ids[b_i] = int(repo_ids[dom_s]) if dom_s >= 0 else -1
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows), bin_repo_ids


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int,
    bin_repo_ids: np.ndarray = None, disperse: bool = False,
) -> np.ndarray:
    """Combines antithetic shard / Golden-ratio inter-repo stride ordering with serpentine intra-GPU pairing + inter-GPU work-matching."""
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    if disperse and bin_repo_ids is not None and len(bin_repo_ids) == n_bins:
        phi_2 = 0.7548776662466927
        by_r = collections.defaultdict(list)
        for b_i in range(n_bins):
            by_r[int(bin_repo_ids[b_i])].append(b_i)
        phases = np.empty(n_bins, dtype=np.float64)
        for r_id in sorted(by_r.keys()):
            b_list = list(by_r[r_id])
            if len(b_list) > 1:
                rng.shuffle(b_list)
            m_cnt = len(b_list)
            u_r = (((r_id * 2654435761 + int(seed) * 1013904223) & 0xFFFFFFFF) / 4294967296.0 + float(epoch) * phi_2) % 1.0
            for k_i, b_i in enumerate(b_list):
                jit_p = (rng.random() - 0.5) * (0.35 / float(m_cnt))
                phases[b_i] = ((float(k_i) + u_r) / float(m_cnt) + jit_p) % 1.0
        perm = np.argsort(phases, kind="mergesort").astype(np.int64)
    else:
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
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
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
            entry = self.epoch_cache[key]
        else:
            entry = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = entry
        bins, shard_bounds, bin_costs = entry[0], entry[1], entry[2]
        bin_repo_ids = entry[3] if len(entry) >= 4 else None
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep,
            bin_repo_ids=bin_repo_ids, disperse=(bin_repo_ids is not None),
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
        pos = self.ep_step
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
                if pos >= self.n_ep_steps:
                    ep += 1
                    pos = 0
                    self._load_epoch(ep)
                base = pos * self.B + self.lo
                for j in range(self.bl):
                    b_idx = int(self._perm[base + j])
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
                pos += 1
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




# --------------------- Clock-Fraction WSD Schedule + Multi-Rate 2TS/3TS Krause-RMS DynEval Calibration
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


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling + Post-Clock Multi-Rate 3TS Conjugate DynEval
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
    air_decay: bool = False,
    air_k_over_alpha: float = 8.0,
):
    """Continuous clock-fraction WSD / AIR (`arXiv:2610.40362`, `q(u)=(1+c*u)^(-1/2)`) + smooth SDE critical-batch
    compensation (`R_B ** crit_batch_exp` across the `262K -> 524K` Stage-3 batch-token doubling) + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if air_decay and air_k_over_alpha > 1e-6:
            c_air = float(air_k_over_alpha)
            q_k = (1.0 + c_air * cd_prog) ** (-0.5)
            q_end = (1.0 + c_air) ** (-0.5)
            f_air = (q_k - q_end) / max(1e-8, 1.0 - q_end)
            wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * f_air)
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


@torch.no_grad()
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


def verify_dyn_causality(model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict, head_fisher) -> float:
    """Runs exact prefix-perturbation causality check (`nanotb.bpb.causal_check` logic, including `<eos>` multi-doc boundary
    and non-chunk-aligned `cut`) with `dyn_eval` active.
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 4 + 73, 640))
    if T_chk < 16:
        return 0.0
    w_wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    diff = float((lx - ly).abs().max().item())
    return diff


def calibrate_dynamic_eval(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Strictly IN-CLOCK 8-GPU parallel calibration of Multi-Rate (`C=128 / 256`) Unified Bijective Escape-Conjugate
    & Cache-Tilted (`gamma_neg, r0_pow`) 3TS Krause-RMS Spherical DynEval on unseen `--data/train` singleton repos.
    Caches `h_static` once per window -> 0 trunk recompute, 0 autograd, <2.2s wall across 8xH100.
    """
    t0 = time.perf_counter()
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    candidates = [
        static_cfg,
        {"name": "2ts_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.22, "eta_fast": 0.24, "eta_slow": 0.10, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_tilt", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 0.72, "r0_pow": 0.90},
        {"name": "3ts_128_mid_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[4], candidates[5], candidates[7]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = max(64, int(dyn_chunk))

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)

    my_docs = list(range(rank, n_docs, world))
    cached_windows = []
    with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > seq_len * 24:
                text = text[:seq_len * 24]
            ids_list = w_helper.tokenize(text)
            if len(ids_list) <= min_doc_toks:
                continue
            offs_list = w_helper.token_offsets(text)
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            a_spans = tool_args_spans(text, tc_sp)
            a_bytes = span_bytes(text, a_spans)
            if a_bytes <= 0 or not offs_list:
                continue
            offs_np = np.asarray(offs_list, dtype=np.int64)
            a_mask = model_output_mask(text, offs_np, a_spans)
            doc_bytes[d_idx] = float(a_bytes)
            S = max(1, seq_len // 2)
            lo, prev = 0, 0
            n_tok = len(ids_list)
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids_list = ids_list[lo:hi]
                win_mask_np = a_mask[lo:hi]
                if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                    ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
                    cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                    cos_r = rope_cos.index_select(0, pos_r)
                    sin_r = rope_sin.index_select(0, pos_r)
                    ids_1d = ids_2d.reshape(-1)
                    log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                    sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                    h_static = model.hidden(
                        ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                        log_pos=log_pos_r, sink_local=sink_r,
                    )
                    w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, w_tgt, w_np, reset_np))
                if hi == n_tok:
                    break
                prev = hi
                lo += S

        for c_idx, c_cfg in enumerate(candidates):
            for (d_idx, sf, ids_1d, sel_mask, h_static, w_tgt, w_np, reset_np) in cached_windows:
                logits = M.dyn_logits_from_h_static(
                    Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                    bij_lut=w_helper._bij_lut,
                )
                T_w = ids_1d.shape[0]
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())

    del cached_windows
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if gain >= 0.00018 and wins >= 0.58 and gain > best_gain:
            best_idx = c_idx
            best_gain = gain
            best_win_rate = wins

    if smoke_mode:
        cau_smoke = max(
            verify_dyn_causality(model, ctok, device, seq_len, cand_s, head_fisher)
            for cand_s in candidates[1:]
        )
    else:
        cau_smoke = 0.0

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * shrink, 6)
        cau_diff = max(cau_smoke, verify_dyn_causality(model, ctok, device, seq_len, chosen, head_fisher))
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            chosen = static_cfg
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = static_cfg
        cau_diff = cau_smoke
        status = "kept_static"

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "base_bpb": round(base_bpb, 6),
        "best_cand_idx": int(best_idx),
        "best_cand_name": str(candidates[best_idx].get("name", best_idx)),
        "best_gain_bpb": round(best_gain, 6),
        "best_win_rate": round(best_win_rate, 3),
        "cand_scores": {str(c.get("name", i)): round(cand_bpb[i], 6) for i, c in enumerate(candidates)},
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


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

    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = extract_exact_repo_key(src_toks, slo, shi, src_dec)
            ids_body = ctok.encode_native(s) if s else ()
            n_body = len(ids_body)
            n_i = n_body + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if n_body:
                arr[p_w:p_w + n_body] = ids_body
                p_w += n_body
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
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    src_fb_dir = os.path.join(args.out, "_src_fallback")
    ready_flag = os.path.join(args.out, "_setup_ready.json")
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass
        src_toks, src_offs = load_source_tokens(train_dir, tok_src_path=tok_src_path, cache_dir=src_fb_dir)
        src_dec = SourceDecoder(tok_src_path)
    else:
        src_toks, src_offs, src_dec = None, None, None

    if rank == 0:

        # 1. Launch streaming metadata scanner IMMEDIATELY in background; optionally scan canonical `sub10` indices (~0.4s)
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
        n_total_full = len(src_offs)
        sub10_indices = None
        if args.sub10 and n_total_full >= 256:
            t_s10 = time.perf_counter()
            cand_sub10 = fast_scan_sub10_indices(src_toks, src_offs, src_dec)
            if len(cand_sub10) >= 64:
                sub10_indices = cand_sub10
                print(
                    f"[sub10] filtered {len(sub10_indices)}/{n_total_full} sessions "
                    f"({int((src_offs[sub10_indices, 1] - src_offs[sub10_indices, 0]).sum())/1e6:.2f}M src_toks) "
                    f"in {time.perf_counter()-t_s10:.2f}s",
                    flush=True,
                )

        # 2. Fit IsoHomoCopyTikTok BPE strictly on active pool (zero non-sub10 / holdout leakage)
        t_tok0 = time.perf_counter()
        active_pool = sub10_indices if sub10_indices is not None else np.arange(n_total_full, dtype=np.int64)
        pre_hold_src = set(range(n_total_full)) - set(int(x) for x in active_pool) if sub10_indices is not None else set()
        if (args.dyn_eval or args.ptr_enable or args.ema_enable or args.k2_ensemble) and len(active_pool) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(active_pool, size=min(128, max(16, len(active_pool) // 16)), replace=False)
            pre_hold_src.update(int(x) for x in cand_pool)
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            sys_macro=int(args.sys_macro),
            strip_bodies_in_bpe=bool(args.sys_macro_strip_bpe),
            extra_root=(EC.resolve_extra_root(args.data) if int(args.extra_curated) > 0 else ""),
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode_native + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(active_pool)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        elif sub10_indices is not None:
            n_use = n_total
            cal_mb_s = 0.0
        else:
            cal_n = min(n_total, 24)
            cal_pos = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_idx = active_pool[cal_pos]
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            for s_cal in cal_texts:
                ctok.encode_native(s_cal)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * n_workers * 0.72)
            if est_wall_s <= args.retok_max_s:
                n_use = n_total
            else:
                frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                n_use = min(n_total, max(1, int(round(n_total * frac))))

        sel_pos = (
            np.linspace(0, n_total - 1, n_use, dtype=np.int64)
            if n_use < n_total
            else np.arange(n_total, dtype=np.int64)
        )
        doc_indices = np.asarray(active_pool[sel_pos], dtype=np.int64)
        eff_workers = min(n_workers, max(1, len(doc_indices)))
        active_src_toks = int((src_offs[doc_indices, 1] - src_offs[doc_indices, 0]).sum()) if len(doc_indices) else 0
        est_u16_bytes = max(1 << 20, int(active_src_toks * 2.3))
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

        from work_split import token_bounds
        bounds = token_bounds(src_offs, doc_indices, eff_workers)
        src_dec.decode_pieces = None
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
        extra_builder = None
        if int(args.extra_curated) >= 1:
            smoke_extra = (0 < args.max_steps <= 16) or (len(offs) < 1024)
            extra_builder = EC.AsyncExtraCuratedBuilder(
                args.data,
                os.path.join(args.out, "custom_tok.json"),
                tmp_dir,
                args.out,
                args.target_train_wall,
                args.extra_max_toks,
                smoke_small=smoke_extra,
                is_k2=bool(args.k2_ensemble),
                mode=int(args.extra_curated),
            )
        ready_info = {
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
    else:
        meta_scanner = None
        extra_builder = None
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
        tmp_dir = str(ready_info["tmp_dir"])
        total_toks = int(ready_info["total_toks"])
        t_tok_fit = float(ready_info["tok_fit_s"])
        ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.load(os.path.join(tmp_dir, "doc_indices.npy"))
        prompt_hashes = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
        sess_hashes = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))
        if args.dyn_eval:
            src_toks, src_offs = load_source_tokens(train_dir, tok_src_path=tok_src_path, cache_dir=src_fb_dir)
            src_dec = SourceDecoder(tok_src_path)

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, extra_builder, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_main():
    t_wall0 = _MODULE_T0
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    extra_builder = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, extra_builder, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=600))
            else:
                dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=600))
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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`ptr_fit_docs` + `val_eval_docs`) + Selection Plan
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        need_val_docs = bool(args.ptr_enable or args.ema_enable or args.dyn_eval or args.k2_ensemble or args.cal_head_temp)
        if smoke_small:
            k_ptr_fit = min(8, max(2, len(offs) // 16)) if args.ptr_enable else 0
            k_val_eval = min(4, max(2, len(offs) // 32)) if need_val_docs else 0
        else:
            k_ptr_fit = int(args.ptr_fit_docs) if args.ptr_enable else 0
            k_val_eval = max(
                int(args.ptr_val_docs) if (args.ptr_enable or args.ema_enable or args.k2_ensemble or args.cal_head_temp) else 0,
                int(args.dyn_holdout_docs) if args.dyn_eval else 0,
            )
            if args.sub10 and k_val_eval > 0:
                k_val_eval = min(k_val_eval, max(16, len(offs) // 150))

        _n_src_docs = len(src_offs) if src_offs is not None else len(doc_indices)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != _n_src_docs:
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.try_join(
                    max_wait_s=(4.0 if not smoke_small else 1.5), force_kill=False
                )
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
                    one_win_per_sess=bool(args.one_win_per_sess) and (not bool(args.golden_part_tile)),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    fix_sampler_q=bool(args.fix_sampler_q),
                )
                if abs(float(args.s3_res0_rel) - float(args.res0_rel)) > 1e-6:
                    s3_base_p_inc, _, s3_sel_stats = compute_selection_plan(
                        offs, active_meta, prompt_hashes, train_excl_set,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.one_win_per_sess) and (not bool(args.golden_part_tile)),
                        tier_a_frac=args.tier_a_frac,
                        repo_alpha=args.repo_alpha,
                        res0_rel=float(args.s3_res0_rel),
                        dup_rel=args.dup_rel,
                        fix_sampler_q=bool(args.fix_sampler_q),
                    )
                    sel_stats["s3_res0_rel"] = float(args.s3_res0_rel)
                    sel_stats["s3_n_res1"] = int(s3_sel_stats.get("n_res1", 0))
                    sel_stats["s3_n_res0"] = int(s3_sel_stats.get("n_res0", 0))
                else:
                    s3_base_p_inc = p_inc

                V_hb = int(ctok.vocab_size)
                if bool(args.use_head_bias):
                    t_hb0 = time.perf_counter()
                    res_arr_hb = active_meta[0]
                    n_docs_hb = len(offs)
                    hb_mode = str(args.head_bias_mode)
                    jm_hb = min(1.0, max(0.0, float(args.head_bias_jm)))
                    tau_hb = float(args.head_bias_tau)
                    if hb_mode == "sqrt_repo_args_lse0":
                        mpt_hb = max(1e-3, float(args.head_bias_mpt))
                        by_repo_hb = collections.defaultdict(list)
                        for d_i in range(n_docs_hb):
                            if d_i in train_excl_set or int(res_arr_hb[d_i]) == 0:
                                continue
                            if int(offs[d_i, 1] - offs[d_i, 0]) < 2:
                                continue
                            by_repo_hb[int(repo_ids[d_i])].append(d_i)
                        repo_keys_hb = sorted(by_repo_hb.keys())
                        n_workers_hb = min(16, max(1, len(repo_keys_hb) // 8))

                        def _count_sqrt_repo_slice(rk_slice):
                            c_ta = np.zeros(V_hb, dtype=np.float64)
                            r_ta = np.zeros(V_hb, dtype=np.float64)
                            n_tok_ta = 0
                            for rk in rk_slice:
                                r_ta.fill(0.0)
                                r_n = 0
                                for d_i in by_repo_hb[rk]:
                                    slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                                    dct = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
                                    ta_sel = (dct == 6) | (dct == 7)
                                    if np.any(ta_sel):
                                        dtk = np.asarray(toks[slo + 1 : shi], dtype=np.int64)[ta_sel]
                                        r_ta += np.bincount(dtk, minlength=V_hb)[:V_hb]
                                        r_n += int(dtk.size)
                                if r_n > 0:
                                    c_ta += r_ta * (1.0 / math.sqrt(float(r_n)))
                                    n_tok_ta += r_n
                            return c_ta, n_tok_ta

                        cnt_ta_hb = np.zeros(V_hb, dtype=np.float64)
                        raw_ta_toks = 0
                        if n_workers_hb > 1 and len(repo_keys_hb) > 1:
                            rk_slices = [
                                repo_keys_hb[int(round(w_i * len(repo_keys_hb) / n_workers_hb)) : int(round((w_i + 1) * len(repo_keys_hb) / n_workers_hb))]
                                for w_i in range(n_workers_hb)
                            ]
                            with ThreadPoolExecutor(max_workers=n_workers_hb) as ex_hb:
                                for ct_p, nt_p in ex_hb.map(_count_sqrt_repo_slice, rk_slices):
                                    cnt_ta_hb += ct_p
                                    raw_ta_toks += int(nt_p)
                        elif repo_keys_hb:
                            cnt_ta_hb, raw_ta_toks = _count_sqrt_repo_slice(repo_keys_hb)
                        tot_raw_hb = float(cnt_ta_hb.sum())
                        if tot_raw_hb > 0.0:
                            alpha_eff = tot_raw_hb / (float(V_hb) * mpt_hb)
                            probs_hb = (cnt_ta_hb + alpha_eff) / (tot_raw_hb + float(V_hb) * alpha_eff)
                        else:
                            probs_hb = np.full(V_hb, 1.0 / float(V_hb), dtype=np.float64)
                        b_raw_hb = np.log(np.maximum(probs_hb, 1e-30))
                        b_max_hb = float(np.max(b_raw_hb))
                        lse_hb = b_max_hb + math.log(max(1e-30, float(np.sum(np.exp(b_raw_hb - b_max_hb)))))
                        head_bias_init_np = (b_raw_hb - lse_hb).astype(np.float32)
                        sel_stats["head_bias_lse0"] = {
                            "mode": hb_mode,
                            "mpt": round(mpt_hb, 3),
                            "n_repos": len(repo_keys_hb),
                            "ta_toks": int(raw_ta_toks),
                            "min": round(float(head_bias_init_np.min()), 4),
                            "max": round(float(head_bias_init_np.max()), 4),
                            "fit_s": round(time.perf_counter() - t_hb0, 3),
                        }
                    elif hb_mode == "repo_args_lse0":
                        rb_exp = max(0.0, float(args.head_bias_rb))
                        by_repo_hb = collections.defaultdict(list)
                        for d_i in range(n_docs_hb):
                            if d_i in train_excl_set:
                                continue
                            if int(offs[d_i, 1] - offs[d_i, 0]) < 2:
                                continue
                            by_repo_hb[int(repo_ids[d_i])].append(d_i)
                        repo_keys_hb = sorted(by_repo_hb.keys())
                        raw_rw_hb = {rk: (len(by_repo_hb[rk]) ** (-rb_exp)) for rk in repo_keys_hb}
                        tot_act_docs_hb = sum(len(by_repo_hb[rk]) for rk in repo_keys_hb)
                        mean_rw_hb = (
                            sum(raw_rw_hb[rk] * len(by_repo_hb[rk]) for rk in repo_keys_hb) / max(1, tot_act_docs_hb)
                            if tot_act_docs_hb > 0
                            else 1.0
                        )
                        doc_w_hb = {rk: (raw_rw_hb[rk] / max(1e-12, mean_rw_hb)) for rk in repo_keys_hb}
                        n_workers_hb = min(16, max(1, len(repo_keys_hb) // 8))

                        def _count_repo_hb_slice(rk_slice):
                            c_all = np.zeros(V_hb, dtype=np.float64)
                            c_ta = np.zeros(V_hb, dtype=np.float64)
                            df_ta = np.zeros(V_hb, dtype=np.int32)
                            r_ta = np.zeros(V_hb, dtype=np.float64)
                            for rk in rk_slice:
                                w_d = doc_w_hb[rk]
                                r_ta.fill(0.0)
                                for d_i in by_repo_hb[rk]:
                                    slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                                    dtk = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
                                    c_all += w_d * np.bincount(dtk, minlength=V_hb)[:V_hb]
                                    if int(res_arr_hb[d_i]) != 0:
                                        dct = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
                                        ta_sel = (dct == 6) | (dct == 7)
                                        if np.any(ta_sel):
                                            r_ta += w_d * np.bincount(dtk[ta_sel], minlength=V_hb)[:V_hb]
                                pos_m = r_ta > 0.0
                                if np.any(pos_m):
                                    df_ta[pos_m] += 1
                                    c_ta += r_ta
                            return c_all, c_ta, df_ta

                        cnt_all_hb = np.zeros(V_hb, dtype=np.float64)
                        cnt_ta_hb = np.zeros(V_hb, dtype=np.float64)
                        df_ta_hb = np.zeros(V_hb, dtype=np.int32)
                        if n_workers_hb > 1 and len(repo_keys_hb) > 1:
                            rk_slices = [
                                repo_keys_hb[int(round(w_i * len(repo_keys_hb) / n_workers_hb)) : int(round((w_i + 1) * len(repo_keys_hb) / n_workers_hb))]
                                for w_i in range(n_workers_hb)
                            ]
                            with ThreadPoolExecutor(max_workers=n_workers_hb) as ex_hb:
                                for ca_p, ct_p, df_p in ex_hb.map(_count_repo_hb_slice, rk_slices):
                                    cnt_all_hb += ca_p
                                    cnt_ta_hb += ct_p
                                    df_ta_hb += df_p
                        else:
                            cnt_all_hb, cnt_ta_hb, df_ta_hb = _count_repo_hb_slice(repo_keys_hb)
                        n_loro_s1 = int((df_ta_hb == 1).sum())
                        if bool(args.head_bias_loro) and len(repo_keys_hb) >= 4:
                            cnt_ta_hb = np.where(df_ta_hb == 1, cnt_ta_hb * float(args.head_bias_loro_s1), cnt_ta_hb)
                    else:
                        n_loro_s1 = 0
                        n_workers_hb = min(16, max(1, n_docs_hb // 256))

                        def _count_hb_slice(d_range):
                            d0, d1 = d_range
                            c_all = np.zeros(V_hb, dtype=np.int64)
                            c_ta = np.zeros(V_hb, dtype=np.int64)
                            for d_i in range(d0, d1):
                                if d_i in train_excl_set:
                                    continue
                                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                                if shi - slo < 2:
                                    continue
                                dtk = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
                                c_all += np.bincount(dtk, minlength=V_hb)[:V_hb]
                                if int(res_arr_hb[d_i]) != 0:
                                    dct = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
                                    ta_sel = (dct == 6) | (dct == 7)
                                    if np.any(ta_sel):
                                        c_ta += np.bincount(dtk[ta_sel], minlength=V_hb)[:V_hb]
                            return c_all, c_ta

                        hb_ranges = [
                            (int(round(w_i * n_docs_hb / n_workers_hb)), int(round((w_i + 1) * n_docs_hb / n_workers_hb)))
                            for w_i in range(n_workers_hb)
                        ]
                        cnt_all_hb = np.zeros(V_hb, dtype=np.int64)
                        cnt_ta_hb = np.zeros(V_hb, dtype=np.int64)
                        if n_workers_hb > 1:
                            with ThreadPoolExecutor(max_workers=n_workers_hb) as ex_hb:
                                for ca_part, ct_part in ex_hb.map(_count_hb_slice, hb_ranges):
                                    cnt_all_hb += ca_part
                                    cnt_ta_hb += ct_part
                        else:
                            cnt_all_hb, cnt_ta_hb = _count_hb_slice((0, n_docs_hb))
                    if hb_mode != "sqrt_repo_args_lse0":
                        p_all_hb = (cnt_all_hb.astype(np.float64) + 1.0) / max(1.0, float(cnt_all_hb.sum()) + float(V_hb))
                        if float(cnt_ta_hb.sum()) > 0.0:
                            p_ta_hb = (cnt_ta_hb.astype(np.float64) + 0.5) / max(1.0, float(cnt_ta_hb.sum()) + 0.5 * float(V_hb))
                        else:
                            p_ta_hb = p_all_hb
                        p_mix_hb = jm_hb * p_ta_hb + (1.0 - jm_hb) * p_all_hb
                        b_raw_hb = tau_hb * np.log(np.maximum(p_mix_hb, 1e-12))
                        b_max_hb = float(np.max(b_raw_hb))
                        lse_hb = b_max_hb + math.log(max(1e-30, float(np.sum(np.exp(b_raw_hb - b_max_hb)))))
                        head_bias_init_np = (b_raw_hb - lse_hb).astype(np.float32)
                        sel_stats["head_bias_lse0"] = {
                            "mode": hb_mode,
                            "tau": round(tau_hb, 3),
                            "jm": round(jm_hb, 3),
                            "loro_s1_toks": int(n_loro_s1),
                            "ta_toks": int(round(float(cnt_ta_hb.sum()))),
                            "all_toks": int(round(float(cnt_all_hb.sum()))),
                            "min": round(float(head_bias_init_np.min()), 4),
                            "max": round(float(head_bias_init_np.max()), 4),
                            "fit_s": round(time.perf_counter() - t_hb0, 3),
                        }
                else:
                    head_bias_init_np = None

                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                holdout_repo_hashes = sorted({
                    EC.hash_repo_key(active_meta[1][int(i)])
                    for i in train_excl_set
                    if 0 <= int(i) < len(active_meta[1]) and active_meta[1][int(i)]
                })
                plan_pkg = (
                    "ok", shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, s3_base_p_inc, head_bias_init_np, repo_ids, sel_stats,
                    round(meta_s, 2), meta_err, bool(meta_pending), holdout_repo_hashes,
                )
            except Exception as _r0_plan_exc:
                import traceback
                traceback.print_exc(file=sys.stderr)
                plan_pkg = ("err", f"{type(_r0_plan_exc).__name__}:{_r0_plan_exc}")
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg[0] != "ok":
            raise RuntimeError(f"rank-0 setup plan failed cleanly before collective: {plan_pkg[1]}")
        (
            _, shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc, s3_base_p_inc, head_bias_init_np, repo_ids, sel_stats,
            meta_s, meta_err, meta_pending, holdout_repo_hashes_l,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        holdout_repo_hashes = set(holdout_repo_hashes_l)
        holdout_docs = val_eval_docs
        seen_train_eval_docs = sample_seen_train_eval_docs(
            offs, repo_ids, p_inc, train_excl_set, max(len(val_eval_docs), 4 if smoke_small else 16), args.seed
        )

        # Primary-corpus anchors (`[0 .. N_base)`) preserved across zero-copy `extra/` hot-mount & WSD cooldown anneal
        base_toks, base_cats, base_offs = toks, cats_mmap, offs
        base_prompt_hashes, base_sess_hashes, base_shard_of = prompt_hashes, sess_hashes, shard_of
        base_p_inc, base_repo_ids = p_inc, repo_ids
        N_base = len(base_offs)
        extra_pending = bool(int(args.extra_curated) >= 1)
        extra_mounted = False
        extra_tiers_arr = None
        extra_rh_arr = None
        extra_summary_log = {"enabled": bool(extra_pending), "mounted": False}

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]
        repo_ids_box = [repo_ids]

        def _apply_extra_stage_plan(stg_idx: int, n_stages: int = 3, tag_prefix: str = "") -> bool:
            nonlocal p_inc, repo_ids
            if not extra_mounted or extra_tiers_arr is None:
                return False
            is_s3_cd = (stg_idx >= n_stages - 1 and stg_idx >= 2)
            if is_s3_cd:
                fb_t, f0_t, f1_t = float(args.extra_s3_f_base), float(args.extra_s3_f_t0), float(args.extra_s3_f_t1)
                phase_lbl = "s3_cooldown_exact_gen"
            elif stg_idx == 2 and n_stages >= 4:
                fb_t, f0_t, f1_t = float(args.extra_s25_f_base), float(args.extra_s25_f_t0), float(args.extra_s25_f_t1)
                phase_lbl = "s25_bridge_mix"
            else:
                fb_t, f0_t, f1_t = float(args.extra_s2_f_base), float(args.extra_s2_f_t0), float(args.extra_s2_f_t1)
                phase_lbl = f"s{stg_idx+1}_curated_mix"
            src_base_p = s3_base_p_inc if is_s3_cd else base_p_inc
            if rank == 0:
                try:
                    p_mix, r_mix, st_mix = EC.compute_tiered_extra_plan(
                        offs, N_base, src_base_p, base_repo_ids, extra_tiers_arr, extra_rh_arr,
                        train_excl_set, T=args.seq_len,
                        one_win_per_sess=bool(args.one_win_per_sess) and (not bool(args.golden_part_tile)),
                        f_base=fb_t, f_t0=f0_t, f_t1=f1_t, holdout_repo_hashes=holdout_repo_hashes,
                        min_s_base=float(args.extra_min_s_base),
                    )
                    st_mix["phase"] = phase_lbl
                    if is_s3_cd:
                        st_mix["s3_res0_rel"] = float(args.s3_res0_rel)
                    mix_pkg = ("ok", p_mix, r_mix, st_mix)
                except Exception as _mx_exc:
                    import traceback
                    traceback.print_exc(file=sys.stderr)
                    mix_pkg = ("err", None, None, {"phase": phase_lbl, "err": f"{type(_mx_exc).__name__}:{_mx_exc}"})
            else:
                mix_pkg = None
            if use_ddp:
                mx_list = [mix_pkg]
                dist.broadcast_object_list(mx_list, src=0)
                mix_pkg = mx_list[0]
            if mix_pkg[0] == "ok":
                _, p_inc, repo_ids, st_mix = mix_pkg
                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                repo_ids_box[0] = repo_ids
                extra_summary_log[phase_lbl] = st_mix
                if rank == 0:
                    print(f"{tag_prefix}[extra_plan] {st_mix}", flush=True)
                return True
            if rank == 0:
                print(f"{tag_prefix}[extra_plan_err] {mix_pkg[3]}", flush=True)
            return False

        def _stage_uses_extra(stg_idx: int, n_stages: int) -> bool:
            if stg_idx >= n_stages - 1 and stg_idx >= 2:
                return (float(args.extra_s3_f_t0) + float(args.extra_s3_f_t1)) > 1e-6
            if stg_idx == 2 and n_stages >= 4:
                return (float(args.extra_s25_f_t0) + float(args.extra_s25_f_t1)) > 1e-6
            return (float(args.extra_s2_f_t0) + float(args.extra_s2_f_t1)) > 1e-6

        holdout_texts = []
        if args.dyn_eval:
            for d_i in holdout_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                holdout_texts.append(s_txt)
        else:
            src_toks = src_offs = src_dec = repo_fb_list = None
            import gc
            gc.collect()

        # 5. Sequential Pure-Static Member Loop (`K=2` Flagship `b6h_k2_1344m` or Single-Member)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        member_specs = get_k2_member_specs(args, smoke_small=smoke_small)
        n_members = len(member_specs)

        if device.type == "cuda" and str(args.arch) == "inkling2":
            ar2_loc = 1
            if bool(args.use_attnres_v2) and getattr(M, "_ar2", None) is not None:
                try:
                    ok_ar2, _ = M._ar2.self_check(device, D=int(args.hidden))
                    ar2_loc = 1 if ok_ar2 else 0
                except Exception:
                    ar2_loc = 0
            f_loc = 1
            if int(args.fourier_rel_near) > 0 and getattr(M, "_inkling_fourier", None) is not None:
                try:
                    ok_f, _ = M._inkling_fourier.self_check(
                        device, H=int(args.heads), KV=int(args.kv_heads), HD=int(args.head_dim),
                        DR=int(args.d_rel), near_win=int(args.fourier_rel_near), nfreq=int(args.fourier_rel_freqs),
                    )
                    f_loc = 1 if ok_f else 0
                except Exception:
                    f_loc = 0
            cd_loc = 1
            if bool(args.use_canon_d) and getattr(M, "_canond_swiglu", None) is not None:
                try:
                    ok_cd, _ = M._canond_swiglu.self_check(device)
                    cd_loc = 1 if ok_cd else 0
                except Exception:
                    cd_loc = 0
            sc_vec = torch.tensor([ar2_loc, f_loc, cd_loc], dtype=torch.int32, device=device)
            if use_ddp:
                dist.all_reduce(sc_vec, op=dist.ReduceOp.MIN)
            if int(sc_vec[0].item()) == 0 and getattr(M, "_ar2", None) is not None:
                M._ar2.set_cuda_enabled(False)
                args.use_attnres_v2 = 0
                if rank == 0:
                    print("[self_check] inkling_attnres_v2 failed; falling back to FP32 BlockAttnRes", flush=True)
            if int(sc_vec[1].item()) == 0:
                args.fourier_rel_near = 0
                if rank == 0:
                    print("[self_check] inkling_attn_fourier failed; falling back to exact fused RelLag", flush=True)
            if int(sc_vec[2].item()) == 0 and getattr(M, "_canond_swiglu", None) is not None:
                M._canond_swiglu.set_cuda_enabled(False)
                if rank == 0:
                    print("[self_check] inkling_canond_swiglu failed; falling back to unit_sconv + SwiGLU", flush=True)

        if args.compile and device.type == "cuda":
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
            OZ.compile_optim_helpers()
            if str(args.arch) == "inkling2":
                M.compile_inkling_blocks()

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        ens_cal_reserve_s = 8.5 if n_members >= 2 else 0.0
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            unclocked_overhead_s = (49.0 * n_members + 4.0) if n_members >= 2 else 44.0
            max_safe_clock_s = (
                raw_budget_s - (25.0 if n_members >= 2 else 0.0)
                if (math.isfinite(raw_budget_s) and raw_budget_s > 60.0)
                else raw_budget_s
            )
            total_run_budget_s = min(
                max_safe_clock_s,
                max(30.0 * n_members, float(args.target_train_wall) - wall_so_far - unclocked_overhead_s),
            )
        else:
            total_run_budget_s = (
                raw_budget_s - 25.0
                if (n_members >= 2 and math.isfinite(raw_budget_s) and raw_budget_s > 60.0)
                else raw_budget_s
            )
        members_clock_pool_s = (
            max(15.0 * n_members, total_run_budget_s - ens_cal_reserve_s)
            if math.isfinite(total_run_budget_s)
            else total_run_budget_s
        )

        arg_blk_ps_box = [
            build_arg_block_cumsum(cats_mmap)
            if (bool(args.one_win_per_sess) and not bool(args.golden_part_tile) and int(args.argdense_k) > 1)
            else None
        ]

        member_records = []
        model_b_live = None
        single_model_live = None
        single_hf_live = None

        for m_idx, m_spec in enumerate(member_specs):
            m_args = copy.copy(args)
            for _k in (
                "layers", "hidden", "mlp_dim", "heads", "kv_heads", "gate_groups",
                "head_dim", "rope_dim", "window_schedule", "holo_gammas", "lr_mult",
            ):
                if _k in m_spec:
                    setattr(m_args, _k, m_spec[_k])
            m_args.seed = int(args.seed) + int(m_spec.get("seed_offset", int(args.seed_offset)))
            m_start_ep = int(m_spec.get("start_ep", 0))
            m_name = str(m_spec.get("name", f"m{m_idx}"))
            m_tag = f"[{m_name}] " if n_members > 1 else ""

            torch.manual_seed(m_args.seed + rank * 17)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(m_args.seed + rank * 17)

            if m_args.prog_3stage and T_final >= 512 and (m_args.max_steps == 0 or m_args.max_steps >= 6):
                act_cost = int(m_args.layers) * (2 * int(m_args.hidden) + int(m_args.mlp_dim))
                can_double_s3 = bool(m_args.stage3_double) and (act_cost <= 56000)
                if T_final <= 32768:
                    T1 = max(128, T_final // 2)
                    B1 = B_final * 2
                    T2 = T_final
                    B2 = B_final
                    T3 = T_final
                    B3 = B_final * 2 if can_double_s3 else B_final
                else:
                    T1 = max(128, T_final // 4)
                    B1 = B_final * 2
                    T2 = max(256, T_final // 2)
                    B2 = B_final
                    T3 = T_final
                    B3 = B_final
                if float(m_args.extra_mid_end) > float(m_args.stage2_end) + 0.02 and (m_args.max_steps == 0 or m_args.max_steps >= 8):
                    stages = [
                        (T1, B1, float(m_args.stage1_end)),
                        (T2, B2, float(m_args.stage2_end)),
                        (T3, B3, float(m_args.extra_mid_end)),
                        (T3, B3, 2.0),
                    ]
                else:
                    stages = [
                        (T1, B1, float(m_args.stage1_end)),
                        (T2, B2, float(m_args.stage2_end)),
                        (T3, B3, 2.0),
                    ]
            else:
                stages = [(T_final, B_final, 2.0)]

            max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

            is_inkling = (str(m_args.arch) == "inkling2")
            win_sched = [int(x.strip()) for x in m_args.window_schedule.split(",") if x.strip()] if m_args.window_schedule else None
            holo_gammas = tuple(float(x.strip()) for x in m_args.holo_gammas.split(",") if x.strip())
            layer_windows = []
            if is_inkling:
                fev = max(1, int(m_args.full_attn_every))
                foff = int(m_args.full_attn_offset)
                fl_expl = {int(x.strip()) for x in str(m_args.full_attn_layers).split(",") if x.strip()}
                for l_i in range(m_args.layers):
                    is_fl = (l_i in fl_expl) if fl_expl else (((l_i + 1 + foff) % fev) == 0)
                    layer_windows.append(-1 if is_fl else int(m_args.sliding_window_size))
            else:
                for l_i in range(m_args.layers):
                    if win_sched:
                        w_raw = int(win_sched[l_i % len(win_sched)])
                        layer_windows.append(-1 if (w_raw < 0 or l_i == m_args.layers - 1) else w_raw)
                    else:
                        pat = m_args.window_pattern.upper()
                        is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_args.layers - 1)
                        layer_windows.append(-1 if is_long else int(m_args.short_window))

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(m_args.ctx_warmup), T_stage // 2)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(m_args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                    repo_ids=repo_ids_box[0],
                    disperse=bool(m_args.repo_disp_order),
                    seed=m_args.seed + 1000,
                    golden_part_tile=bool(m_args.golden_part_tile),
                    arg_blk_ps=arg_blk_ps_box[0],
                    argdense_k=int(m_args.argdense_k),
                )

            if extra_mounted:
                _apply_extra_stage_plan(0, n_stages=len(stages), tag_prefix=m_tag)
            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, m_start_ep) not in epoch_cache:
                    epoch_cache[(T_s, m_start_ep)] = pack_fn(T_s, m_start_ep)

            # 6. Build Unlooped `Inkling 2 Mini` (`arch=="inkling2"`) or Gen-10 Hopper `MHGAU`
            eot_id_tok = ctok.token_to_id("<|eot_id|>")
            eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
            if is_inkling:
                ve_layers_parsed = [int(x.strip()) for x in str(m_args.ve_layers).split(",") if x.strip()]
                full_layers_parsed = [int(x.strip()) for x in str(m_args.full_attn_layers).split(",") if x.strip()]
                hydra_scales_parsed = [int(x.strip()) for x in str(m_args.hydra_scales).split(",") if x.strip()]
                init_ckpt_mode = "half" if str(m_args.ckpt_mode) == "auto" else str(m_args.ckpt_mode)
                mcfg = dict(
                    M.INKLING_CONFIG,
                    arch="inkling2",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eot_id=eot_id,
                    hidden=int(m_args.hidden),
                    inter=int(m_args.mlp_dim),
                    layers=int(m_args.layers),
                    heads=int(m_args.heads),
                    kv_heads=int(m_args.kv_heads),
                    head_dim=int(m_args.head_dim),
                    sliding_window_size=int(m_args.sliding_window_size),
                    full_attn_every=int(m_args.full_attn_every),
                    full_attn_offset=int(m_args.full_attn_offset),
                    full_attn_layers=full_layers_parsed,
                    d_rel=int(m_args.d_rel),
                    rel_extent=int(m_args.rel_extent),
                    fourier_rel_near=int(m_args.fourier_rel_near),
                    fourier_rel_freqs=int(m_args.fourier_rel_freqs),
                    n_layers_per_attn_res_block=int(m_args.n_layers_per_attn_res_block),
                    loop_start=int(m_args.loop_start),
                    loop_end=int(m_args.loop_end),
                    loop_num_passes=int(m_args.loop_num_passes),
                    seq_len=T_final,
                    checkpoint_loop=True,
                    ckpt_mode=init_ckpt_mode,
                    pack_gemm=bool(m_args.pack_gemm),
                    use_attnres_v2=bool(m_args.use_attnres_v2),
                    embed_sqrt_scale=bool(m_args.embed_sqrt_scale),
                    indep_head=bool(m_args.indep_head),
                    use_smear=bool(m_args.use_smear),
                    use_canon_d=bool(m_args.use_canon_d),
                    use_blex_v=bool(m_args.use_blex_v),
                    blex_v_every=int(m_args.blex_v_every),
                    use_dense_ve=bool(m_args.use_dense_ve),
                    use_boundary_msar=bool(m_args.use_boundary_msar),
                    msar_layer0=bool(m_args.msar_layer0),
                    use_hydra_lex=bool(m_args.use_hydra_lex),
                    hydra_mode=str(m_args.hydra_mode),
                    hydra_dim=int(m_args.hydra_dim),
                    hydra_buckets=int(m_args.hydra_buckets),
                    hydra_scales=hydra_scales_parsed,
                    hydra_proj_zero=bool(m_args.hydra_proj_zero),
                    ar_reset_boundary=bool(m_args.ar_reset_boundary),
                    use_mlp_x0_anchor=bool(m_args.use_mlp_x0_anchor),
                    mlp_x0_init=float(m_args.mlp_x0_init),
                    mlp_x0_mode=str(m_args.mlp_x0_mode),
                    mlp_x0_scalar=bool(m_args.mlp_x0_scalar),
                    sublayer_scale_attn=(float(m_args.sublayer_scale_attn) if m_args.use_sublayer_scale else 1.0),
                    sublayer_scale_mlp=(float(m_args.sublayer_scale_mlp) if m_args.use_sublayer_scale else 1.0),
                    use_head_bias=bool(m_args.use_head_bias),
                    ve_layers=ve_layers_parsed,
                    ve_gate_dim=int(m_args.ve_gate_dim),
                    init_seed=int(m_args.seed),
                )
                model = M.Inkling2Mini(mcfg, init_weights=False).to(device)
                model.reset_parameters(m_args.seed)
                if getattr(model, "hydra_mem", None) is not None and hasattr(model, "set_hydra_canon_lut"):
                    model.set_hydra_canon_lut(torch.as_tensor(tagger.canon_lut, dtype=torch.long, device=device))
                if bool(m_args.use_head_bias) and head_bias_init_np is not None and getattr(model, "head_bias", None) is not None:
                    model.head_bias.copy_(torch.from_numpy(head_bias_init_np).to(device=device, dtype=torch.float32))
                fa3_glob = bool(M._HAS_INKLING_TRITON and device.type == "cuda")
                fa3_win = bool(M._HAS_INKLING_TRITON and device.type == "cuda")
            else:
                m_post_ln_init = (
                    float(m_spec["post_ln_init"])
                    if m_spec.get("post_ln_init") is not None
                    else (
                        min(1.0, (float(m_args.completep_ref_layers) / max(1.0, float(m_args.layers))) ** float(m_args.completep_alpha))
                        if float(m_args.completep_alpha) > 0.0 and float(m_args.layers) > float(m_args.completep_ref_layers)
                        else 1.0
                    )
                )
                mcfg = dict(
                    M.CONFIG,
                    arch="mhgau",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eot_id=eot_id,
                    layers=m_args.layers,
                    hidden=m_args.hidden,
                    mlp_dim=m_args.mlp_dim,
                    heads=m_args.heads,
                    kv_heads=m_args.kv_heads,
                    gate_groups=m_args.gate_groups,
                    head_dim=m_args.head_dim,
                    rope_dim=m_args.rope_dim,
                    seq_len=T_final,
                    short_window=m_args.short_window,
                    window_pattern=m_args.window_pattern,
                    window_schedule=win_sched,
                    rope_theta=m_args.rope_theta,
                    unet_skips=bool(m_args.unet_skips),
                    global_shift_nope=bool(m_args.global_shift_nope),
                    diag_beta_low=m_args.diag_beta_low,
                    diag_beta_high=m_args.diag_beta_high,
                    use_ctw_isocopy=bool(m_args.use_ctw_isocopy),
                    use_holo=bool(m_args.use_holo),
                    use_lexmix_v=bool(m_args.use_lexmix_v),
                    use_ssmax=bool(m_args.use_ssmax),
                    use_ptr_sink=bool(m_args.use_ptr_sink),
                    use_recency=bool(m_args.use_recency),
                    use_lexsym_init=bool(m_args.use_lexsym_init),
                    s_iso_init=float(m_args.s_iso_init),
                    ctw0_diag_init=float(m_args.ctw0_diag_init),
                    ctw0_bias_init=float(m_args.ctw0_bias_init),
                    holo_gammas=holo_gammas,
                    atom_init=float(m_args.atom_init),
                    post_ln_init=m_post_ln_init,
                )
                model = M.MHGAU(mcfg).to(device)
                model.reset_parameters(m_args.seed)
                _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
            if m_args.use_surface_emb or m_args.use_surf_head:
                import lexical
                spec_ids = [*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id]
                s_rows = lexical.surface_rows(ctok.pb, tagger.canon_lut, spec_ids).to(device)
                if m_args.use_surface_emb:
                    model.surface_rows = s_rows
                    if m_args.zero_non_owner:
                        lexical.zero_non_owner_(model.embed.weight, s_rows)
                if m_args.use_surf_head:
                    model.head_surface_rows = s_rows
                    if m_args.zero_non_owner:
                        lexical.zero_non_owner_(model.lm_head.weight, s_rows)

            if not m_args.smem_ce and device.type == "cuda":
                CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_args.hidden, device) if m_args.smem_ce else False

            if is_inkling:
                opt = OZ.ShardedInklingMuonH(
                    model, rank=rank, world=world,
                    horizon_b2=bool(m_args.horizon_b2),
                    mom_warm_steps=200,
                    wd_emb=float(m_args.wd_emb),
                    wd_hydra=float(m_args.wd_hydra),
                    head_row_eq=float(m_args.head_row_eq),
                    canon_d_lr_scale=float(m_args.canon_d_lr_scale),
                )
                if m_args.compile and device.type == "cuda":
                    opt.warmup_compiled_helpers()
                rope_cos = rope_sin = None
            else:
                opt = OZ.ShardedSplitMuonH(
                    model, rank=rank, world=world,
                    horizon_b2=bool(m_args.horizon_b2),
                    mom_warm_steps=200,
                    wd_emb=float(m_args.wd_emb),
                    head_row_eq=float(m_args.head_row_eq),
                )
                if m_args.compile and device.type == "cuda":
                    opt.warmup_compiled_helpers()
                rope_cos, rope_sin = M.rope_tables(T_final, m_args.rope_dim, m_args.rope_theta, device)

            # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer!
            use_mtp = (m_args.mtp2_weight > 0.0 or m_args.mtp3_weight > 0.0) and int(m_args.mtp_cap) > 0
            mtp_cap = min(int(m_args.mtp_cap), max_local_toks)
            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(m_args.hidden, eps=mcfg["eps"]).to(device)
                mtp_mod.init_weights(m_args.seed)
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
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_args.hidden, device=device, world=1, alloc_wgrad=False
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            # 10-Category LUTs (`0..8` + `9:args_copy_orphan` in rotated window prefixes `sf > 0`)
            orphan_w = float(m_args.orphan_scale) if m_args.orphan_damp else 1.0
            w_dead_lut = torch.tensor(
                [m_args.w_tool, 0.0, 0.0, m_args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                dtype=torch.float32, device=device,
            )
            w_ctx_lut = torch.tensor(
                [0.0, m_args.w_sys, m_args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0],
                dtype=torch.float32, device=device,
            )
            w_src_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, m_args.w_copy_src, 0.0],
                dtype=torch.float32, device=device,
            )
            w_synth_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                dtype=torch.float32, device=device,
            )
            w_copy_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w],
                dtype=torch.float32, device=device,
            )
            if int(m_args.synth_mtp) >= 1:
                mtp_pri_lut = torch.tensor(
                    [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0, 1.0],
                    dtype=torch.float32, device=device,
                )
                mtp_cat_lut = torch.tensor(
                    [0.0, 0.0, 0.0, 0.0, 0.60, 0.50, 2.00, 0.15, 0.75, 0.15],
                    dtype=torch.float32, device=device,
                )
            else:
                mtp_pri_lut = None
                mtp_cat_lut = torch.tensor(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w],
                    dtype=torch.float32, device=device,
                )
            mtp_rng = torch.Generator(device=device)
            mtp_rng.manual_seed(int(m_args.seed) * 10007 + int(rank) * 997 + 424242)
            unk_tok_id = ctok.token_to_id("<unk>")
            if unk_tok_id is None or unk_tok_id < 0:
                sp_tok = ctok.token_to_id(" ")
                unk_tok_id = int(sp_tok) if (sp_tok is not None and sp_tok >= 0) else int(ctok.bos_id)
            max_special_id = max(int(ctok.bos_id), int(ctok.eos_id), int(eot_id), 31)
            if m_args.ctx_homo_conj:
                # RFC-8259 exact `<tool_args>` conjugate mask (`@sr-26 #ec98d22`): disable escape-conjugate smoothing on cat {6,7,9}
                conj_cat_lut = torch.tensor(
                    [True, False, True, True, False, False, False, False, True, False],
                    dtype=torch.bool, device=device,
                )
            else:
                conj_cat_lut = torch.tensor(
                    [True, False, True, True, False, False, True, True, True, True],
                    dtype=torch.bool, device=device,
                )
            phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
            n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
            conj_stats = tagger.conj_stats
            has_conj_vocab = (n_conj_pairs > 0) and (m_args.beta_conj_max > 0.0)

            ce_chunk_eff = min(int(m_args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_args.hidden, device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            base_scale = (512.0 / m_args.hidden) ** 0.5 * m_args.lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale
            head_works = []
            anneal_min_dead = 1.0 if anneal_min >= 0.999 else max(0.25, float(anneal_min))
            anneal_min_src = 1.0 if anneal_min >= 0.999 else max(0.50, float(anneal_min))

            use_direct_leaf = device.type == "cuda"

            def compute_aux_schedules(t_frac: float, af_cur: float):
                if t_frac <= m_args.anneal_start:
                    af_dead = 1.0
                    af_src = 1.0
                else:
                    a_prog = min(1.0, max(0.0, (t_frac - m_args.anneal_start) / max(1e-6, 1.0 - m_args.anneal_start)))
                    af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                    af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

                p_cal = min(1.0, max(0.0, (t_frac - m_args.stage2_end) / 0.20))
                w6_cur = (1.0 - p_cal) * m_args.w_args_synth + p_cal * m_args.w_args
                w7_cur = (1.0 - p_cal) * m_args.w_args_copy + p_cal * m_args.w_args

                conj_end_eff = float(m_args.conj_end) if float(m_args.conj_end) > 0.0 else float(m_args.stage2_end)
                if t_frac >= conj_end_eff:
                    stg12_scale = 0.0
                elif t_frac <= m_args.stage1_end:
                    stg12_scale = 1.0
                else:
                    stg12_scale = 1.0 - (t_frac - m_args.stage1_end) / max(1e-6, conj_end_eff - m_args.stage1_end)

                mtp_end_eff = float(m_args.mtp_end) if float(m_args.mtp_end) > 0.0 else float(m_args.stage2_end)
                mtp_flat_eff = float(m_args.mtp_flat_end) if float(m_args.mtp_flat_end) > 0.0 else float(m_args.stage1_end)
                mtp_flat_eff = min(mtp_flat_eff, mtp_end_eff - 0.02)
                if t_frac >= mtp_end_eff:
                    mtp_scale = 0.0
                elif t_frac <= mtp_flat_eff:
                    mtp_scale = 1.0
                else:
                    mtp_scale = 1.0 - (t_frac - mtp_flat_eff) / max(1e-6, mtp_end_eff - mtp_flat_eff)

                beta_conj_cur = (m_args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
                lam2_cur = (m_args.mtp2_weight * mtp_scale) if use_mtp else 0.0
                lam3_cur = (m_args.mtp3_weight * mtp_scale) if use_mtp else 0.0
                return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, seq_len_cur: int = 0,
                r_mult_cur: float = 1.0, wd_emb_scale_cur: float = 1.0,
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
                if m_args.conf_pen_copy_safe:
                    a_pos = ((cat_tgt == 6) | (cat_tgt == 9)).to(torch.float32)
                    a_neg = (cat_tgt == 7).to(torch.float32)
                    a_mask = (a_pos - a_neg) * vf
                else:
                    a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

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
                        c2_sub = cat_idx[1:]
                        k2 = min(mtp_cap, N_loc - 1)
                        if mtp_pri_lut is not None:
                            pri2 = mtp_pri_lut.index_select(0, c2_sub)
                            jit2 = torch.rand(pri2.shape, dtype=torch.float32, device=device, generator=mtp_rng)
                            sel2 = torch.where((pri2 > 0.0) & valid2, pri2 + 0.25 * jit2, torch.zeros_like(pri2))
                            _, idx2 = torch.topk(sel2, k=k2, largest=True, sorted=False)
                            w2_sel = (
                                mtp_cat_lut.index_select(0, c2_sub.index_select(0, idx2))
                                * valid2.index_select(0, idx2).to(torch.float32)
                            )
                        else:
                            w2_cand = mtp_cat_lut.index_select(0, c2_sub) * valid2.to(torch.float32)
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        c3_sub = cat_idx[2:]
                        k3 = min(mtp_cap, N_loc - 2)
                        if mtp_pri_lut is not None:
                            pri3 = mtp_pri_lut.index_select(0, c3_sub)
                            jit3 = torch.rand(pri3.shape, dtype=torch.float32, device=device, generator=mtp_rng)
                            sel3 = torch.where((pri3 > 0.0) & valid3, pri3 + 0.25 * jit3, torch.zeros_like(pri3))
                            _, idx3 = torch.topk(sel3, k=k3, largest=True, sorted=False)
                            w3_sel = (
                                mtp_cat_lut.index_select(0, c3_sub.index_select(0, idx3))
                                * valid3.index_select(0, idx3).to(torch.float32)
                            )
                        else:
                            w3_cand = mtp_cat_lut.index_select(0, c3_sub) * valid3.to(torch.float32)
                            w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                        w3_sum = w3_sel.sum()

                w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
                w_work = (
                    dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
                    if (use_ddp and world > 1)
                    else None
                )

                if not is_inkling:
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                else:
                    cos = sin = log_pos = None
                sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
                opt.zero_grads()
                if mtp_flat_buf is not None:
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                head_works.clear()

                drop_scale = 0.0
                if (m_args.word_drop > 0.0 or m_args.var_drop > 0.0) and lr_cur > 0.0 and t_frac_cur < float(m_args.drop_end):
                    d_start = min(float(m_args.anneal_start), float(m_args.drop_end) - 0.15)
                    if t_frac_cur <= d_start:
                        drop_scale = 1.0
                    else:
                        drop_scale = max(0.0, 1.0 - (t_frac_cur - d_start) / max(1e-6, float(m_args.drop_end) - d_start))
                p_wd_cur = float(m_args.word_drop) * drop_scale
                p_vd_cur = float(m_args.var_drop) * drop_scale
                if p_wd_cur > 0.0 and ids.numel() >= 2:
                    cat_in = torch.zeros_like(cat_tgt)
                    cat_in[1:] = cat_tgt[:-1]
                    safe_wd = (
                        doc_keep
                        & (~sink_local)
                        & (ids > max_special_id)
                        & (cat_in != 7)
                        & (cat_in != 8)
                        & (cat_in != 9)
                    )
                    wd_hit = safe_wd & (torch.rand(ids.shape, dtype=torch.float32, device=device) < p_wd_cur)
                    ids_in = torch.where(wd_hit, unk_tok_id, ids)
                else:
                    ids_in = ids

                if is_inkling:
                    h = model.hidden(
                        ids_in, cu, mx,
                        var_drop_p=p_vd_cur,
                        var_drop_seq_len=seq_len_cur,
                    )
                elif use_direct_leaf:
                    h = model.hidden(
                        ids_in, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                        var_drop_p=p_vd_cur,
                        var_drop_seq_len=seq_len_cur,
                    )
                else:
                    h = model.hidden(
                        ids_in, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        var_drop_p=p_vd_cur,
                        var_drop_seq_len=seq_len_cur,
                    )
                if do_prof:
                    ev1.record()

                beta_cp_cur = 0.0
                if float(m_args.conf_pen_beta) > 0.0 and lr_cur > 0.0 and t_frac_cur < float(m_args.conf_pen_end):
                    cp_s = float(m_args.conf_pen_start)
                    cp_e = float(m_args.conf_pen_end)
                    if t_frac_cur <= cp_s:
                        beta_cp_cur = float(m_args.conf_pen_beta)
                    else:
                        beta_cp_cur = float(m_args.conf_pen_beta) * max(0.0, 1.0 - (t_frac_cur - cp_s) / max(1e-6, cp_e - cp_s))

                h_ce = (
                    F.dropout(h, p=float(m_args.drop_head), training=True)
                    if (float(m_args.drop_head) > 0.0 and model.training)
                    else h
                )
                head_bias_arg = getattr(model, "head_bias", None)
                loss_main = CK.FusedDenseBF16CE.apply(
                    h_ce, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, beta_cp_cur, float(m_args.z_loss), head_bias_arg,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        with torch.no_grad():
                            e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0, 0.0, head_bias_arg,
                        )
                        total_loss = total_loss + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        with torch.no_grad():
                            e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                            e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0, 0.0, head_bias_arg,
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

                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    r_mult=r_mult_cur, wd_emb_scale=wd_emb_scale_cur,
                )
                if m_args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(m_args.ema_start):
                    opt.update_ema(float(m_args.ema_decay), swa_mode=bool(m_args.ema_swa))
                if (
                    m_args.pema_enable
                    and lr_cur > 0.0
                    and t_frac_cur >= float(m_args.pema_start)
                    and (opt.t % max(1, int(m_args.pema_every)) == 0)
                ):
                    opt.update_pema(t_frac_cur, gamma=float(m_args.pema_gamma))

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                        mtp_wd_scale = mtp_lr / max(1e-12, peak_mtp_lr)
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                            grp["weight_decay"] = mtp_opt.defaults["weight_decay"] * mtp_wd_scale
                        mtp_opt.step()

                if do_prof:
                    ev4.record()
                    ev4.synchronize()
                    print(
                        f"{m_tag}[prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main, st

            # 7. Deadlock-free local CUDA per-stage `ckpt_mode == "auto"` HBM probe + unclocked kernel/allocator warmup
            ckpt_by_nloc = None
            if is_inkling and str(m_args.ckpt_mode) == "auto":
                ckpt_by_nloc = {}
                unique_probes = []
                for T_u, B_u, _ in stages:
                    B_loc_u = max(1, B_u // world)
                    sh_key_u = (B_loc_u, T_u)
                    if sh_key_u not in ckpt_by_nloc:
                        ckpt_by_nloc[sh_key_u] = "none"
                        unique_probes.append((B_loc_u * T_u, B_loc_u, T_u))
                unique_probes.sort(key=lambda x: (x[0], x[2]))
                if device.type == "cuda":
                    probe_summary = []
                    for _nloc_pr, B_loc_pr, T_pr in unique_probes:
                        chosen_cm = "all"
                        chosen_peak_gb = 0.0
                        for _cand_cm in ("none", "half", "all"):
                            model.c["ckpt_mode"] = _cand_cm
                            mcfg["ckpt_mode"] = _cand_cm
                            local_fail = 0
                            peak_gb_loc = 999.0
                            ids_2d_pr = cu_pr = h_pr = h_mid_pr = loss_pr = None
                            try:
                                opt.zero_grads()
                                torch.cuda.empty_cache()
                                torch.cuda.reset_peak_memory_stats(device)
                                ids_2d_pr = torch.ones((B_loc_pr, T_pr), dtype=torch.long, device=device)
                                cu_pr, mx_pr = M.doc_boundaries(ids_2d_pr, eos_id=int(ctok.eos_id))
                                if use_mtp:
                                    h_pr, h_mid_pr = model.hidden(
                                        ids_2d_pr.reshape(-1), cu_pr, mx_pr, return_mid=True,
                                        var_drop_p=float(m_args.var_drop), var_drop_seq_len=T_pr,
                                    )
                                    loss_pr = h_pr.float().square().mean() + 0.01 * h_mid_pr.float().square().mean()
                                else:
                                    h_pr = model.hidden(
                                        ids_2d_pr.reshape(-1), cu_pr, mx_pr,
                                        var_drop_p=float(m_args.var_drop), var_drop_seq_len=T_pr,
                                    )
                                    loss_pr = h_pr.float().square().mean()
                                loss_pr.backward()
                                torch.cuda.synchronize(device)
                                peak_gb_loc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                            except torch.cuda.OutOfMemoryError:
                                local_fail = 1
                                peak_gb_loc = 999.0
                            finally:
                                del ids_2d_pr, cu_pr, h_pr, h_mid_pr, loss_pr
                                opt.zero_grads()
                                gc.collect()
                                torch.cuda.empty_cache()
                            probe_vec = torch.tensor([float(local_fail), float(peak_gb_loc)], dtype=torch.float32, device=device)
                            if use_ddp:
                                dist.all_reduce(probe_vec, op=dist.ReduceOp.MAX)
                            any_fail = float(probe_vec[0].item()) >= 0.5
                            max_peak_gb = float(probe_vec[1].item())
                            chosen_cm = _cand_cm
                            chosen_peak_gb = max_peak_gb
                            if (not any_fail) and (max_peak_gb <= float(m_args.ckpt_hbm_cap_gb) or _cand_cm == "all"):
                                break
                        ckpt_by_nloc[(B_loc_pr, T_pr)] = chosen_cm
                        probe_summary.append(f"{B_loc_pr}x{T_pr}->{chosen_cm}({chosen_peak_gb:.2f}GB)")
                    s0_cm = ckpt_by_nloc[(max(1, stages[0][1] // world), stages[0][0])]
                    model.c["ckpt_mode"] = s0_cm
                    mcfg["ckpt_mode"] = "none"
                    if rank == 0:
                        print(
                            f"{m_tag}[ckpt_auto] per_stage={probe_summary} "
                            f"(cap={float(m_args.ckpt_hbm_cap_gb):.1f}GB, s0={s0_cm!r})",
                            flush=True,
                        )
                else:
                    model.c["ckpt_mode"] = "none"
                    mcfg["ckpt_mode"] = "none"

            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            seen_warm_shapes = set()
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                if (T_s, B_s) in seen_warm_shapes:
                    continue
                seen_warm_shapes.add((T_s, B_s))
                if ckpt_by_nloc is not None:
                    model.c["ckpt_mode"] = ckpt_by_nloc[(max(1, B_s // world), T_s)]
                n_warm = 2 if (s_i == 0 and m_args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, m_args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
                    start_ep=m_start_ep, start_frac=0.0,
                    orphan_damp=bool(m_args.orphan_damp), orphan_prefix=int(m_args.orphan_prefix),
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, seq_len_cur=T_s)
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
            max_used_ep = int(m_start_ep)
            saved_prim_cursor = None
            cur_T, cur_B, cur_end_frac = stages[0]
            if ckpt_by_nloc is not None:
                model.c["ckpt_mode"] = ckpt_by_nloc[(max(1, cur_B // world), cur_T)]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_args.seed + 1000,
                ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
                start_ep=m_start_ep, start_frac=0.0,
                orphan_damp=bool(m_args.orphan_damp), orphan_prefix=int(m_args.orphan_prefix),
            )
            first_batch = loader.next(device)

            n_params = sum(p.numel() for p in model.parameters())
            n_mtp_p = sum(p.numel() for p in mtp_params)
            if rank == 0:
                print(
                    f"{m_tag}[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"probe9={[int(x) for x in probe_counts.tolist()]} "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} start_ep={m_start_ep} sel={sel_stats}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            warm_wall_t = torch.zeros(1, dtype=torch.float32, device=device)
            if rank == 0:
                ctrl_t[0] = float(clock.total())
                warm_wall_t[0] = float(time.perf_counter() - t_wall0)
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
                dist.broadcast(warm_wall_t, src=0)
            clock_base_s = float(ctrl_t.item())
            wall_after_warm_s = float(warm_wall_t.item())

            if n_members == 1:
                if args.target_train_wall > 0.0:
                    max_safe_single_s = (
                        raw_budget_s - 10.0
                        if (math.isfinite(raw_budget_s) and raw_budget_s > 60.0)
                        else raw_budget_s
                    )
                    reserve_s = 8.0 if float(args.target_train_wall) >= 60.0 else 0.0
                    floor_s = 30.0 if float(args.target_train_wall) >= 60.0 else 1.0
                    budget_s = min(
                        max_safe_single_s,
                        max(floor_s, float(args.target_train_wall) - wall_after_warm_s - reserve_s),
                    )
                else:
                    budget_s = members_clock_pool_s
            elif m_idx < n_members - 1:
                rem_frac_sum = sum(float(s.get("time_frac", 1.0 / n_members)) for s in member_specs[m_idx:])
                my_share = float(m_spec.get("time_frac", 1.0 / n_members)) / max(1e-6, rem_frac_sum)
                rem_pool = max(15.0 * (n_members - m_idx), members_clock_pool_s - clock_base_s)
                budget_s = max(12.0, rem_pool * my_share)
            else:
                budget_s = max(12.0, members_clock_pool_s - clock_base_s)

            post_cal_reserve_s = (
                (7.5 if (m_args.ptr_enable or m_args.ema_enable) else 0.0)
                + (2.5 if (m_args.cal_head_temp and n_members == 1) else 0.0)
                + (18.0 if m_args.dyn_eval else 0.0)
            )
            step_budget_s = max(8.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
            if rank == 0:
                print(
                    f"{m_tag}[clock] raw_budget={raw_budget_s:.1f}s pool={members_clock_pool_s:.1f}s "
                    f"base={clock_base_s:.1f}s member_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s "
                    f"surface_emb={bool(m_args.use_surface_emb)}",
                    flush=True,
                )

            # 8. Clocked Speedrun Training Loop + Strictly In-Clock Cooldown EMA Selection
            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            mem_curve_log = []
            next_mem_curve_tok = int(m_args.mem_curve_toks) if int(m_args.mem_curve_toks) > 0 else 0
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            finalized_in_clock = False
            dyn_cfg = {"enabled": False, "lr_head": 0.0}
            dyn_info = {"status": "disabled" if not m_args.dyn_eval else "pending"}
            ema_info = {"enabled": bool(m_args.ema_enable), "used_ema": False}
            ptr_info = {"enabled": bool(m_args.ptr_enable), "saved": False}
            temp_cal_info = {"enabled": bool(m_args.cal_head_temp and n_members == 1), "applied": False}
            head_fisher = None

            while True:
                if getattr(clock.init(), "done", False):
                    break
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if m_args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, m_args.max_steps))
                    est_tot = elapsed_s + avg_dt
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                    step=step,
                    t_frac=t_frac_sched,
                    peak_lr=peak_lr,
                    warmup_steps=m_args.warmup_steps,
                    wsd_decay=m_args.wsd_decay,
                    min_lr_frac=m_args.min_lr_frac,
                    anneal_start=m_args.anneal_start,
                    anneal_min=anneal_min,
                    mom_cooldown=bool(m_args.mom_cooldown),
                    batch_mult=cur_batch_mult,
                    stage_steps=stage_steps,
                    crit_batch_exp=m_args.crit_batch_exp,
                    sde_ramp_steps=m_args.sde_ramp_steps,
                    air_decay=bool(m_args.air_decay),
                    air_k_over_alpha=float(m_args.air_k_over_alpha),
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio

                r_mult_cur = 1.0
                if abs(float(m_args.fball_final_scale) - 1.0) > 1e-6 and lr_cur > 0.0 and t_frac_sched > float(m_args.anneal_start):
                    est_tot_steps = (
                        float(m_args.max_steps)
                        if m_args.max_steps > 0
                        else max(40.0, step_budget_s / max(0.015, avg_dt))
                    )
                    cool_steps = max(4.0, (1.0 - float(m_args.anneal_start)) * est_tot_steps)
                    if int(m_args.fball_lr_weighted):
                        stable_end = max(0.0, 1.0 - float(m_args.wsd_decay))
                        dur_cool = max(1e-6, 1.0 - float(m_args.anneal_start))
                        flat_len = max(0.0, min(1.0, stable_end) - float(m_args.anneal_start))
                        dec_len = max(0.0, dur_cool - flat_len)
                        u0 = min(1.0, max(0.0, (max(float(m_args.anneal_start), stable_end) - stable_end) / max(1e-6, float(m_args.wsd_decay))))
                        if dec_len <= 1e-9:
                            dec_mean_ratio = 1.0
                        elif bool(m_args.air_decay) and float(m_args.air_k_over_alpha) > 1e-6:
                            c_air = float(m_args.air_k_over_alpha)
                            q_end = (1.0 + c_air) ** (-0.5)
                            mean_q = (
                                (2.0 / (c_air * max(1e-6, 1.0 - u0))) * (math.sqrt(1.0 + c_air) - math.sqrt(1.0 + c_air * u0))
                                if u0 < 0.999999
                                else q_end
                            )
                            mean_f = max(0.0, (mean_q - q_end) / max(1e-8, 1.0 - q_end))
                            dec_mean_ratio = float(m_args.min_lr_frac) + (1.0 - float(m_args.min_lr_frac)) * mean_f
                        else:
                            ratio_at_start = max(float(m_args.min_lr_frac), 1.0 - (1.0 - float(m_args.min_lr_frac)) * u0)
                            dec_mean_ratio = 0.5 * (ratio_at_start + float(m_args.min_lr_frac))
                        mean_cool_ratio = max(0.05, (flat_len + dec_len * dec_mean_ratio) / dur_cool)
                        w_step = max(0.0, min(1.0, ratio)) / (mean_cool_ratio * cool_steps)
                        r_mult_cur = float(m_args.fball_final_scale) ** w_step
                    else:
                        r_mult_cur = float(m_args.fball_final_scale) ** (1.0 / cool_steps)

                wd_emb_scale_cur = 1.0
                if int(m_args.wd_emb_anneal) == 2:
                    wd_emb_scale_cur = max(0.0, min(1.0, ratio))
                elif m_args.wd_emb_anneal and t_frac_sched > float(m_args.anneal_start):
                    wd_prog = min(1.0, max(0.0, (t_frac_sched - float(m_args.anneal_start)) / max(1e-6, 1.0 - float(m_args.anneal_start))))
                    wd_emb_scale_cur = max(0.10, 1.0 - 0.90 * wd_prog)

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag, seq_len_cur=cur_T,
                    r_mult_cur=r_mult_cur, wd_emb_scale_cur=wd_emb_scale_cur,
                )

                should_finalize_now = (not finalized_in_clock) and (
                    (m_args.max_steps > 0 and step >= m_args.max_steps)
                    or (m_args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
                )
                if (
                    next_mem_curve_tok > 0
                    and total_tokens >= next_mem_curve_tok
                    and (not should_finalize_now)
                    and len(val_eval_docs) > 0
                ):
                    t_mc0 = time.perf_counter()
                    opt.sync_fp32_to_model(use_ema=False)
                    mc_val = TE.eval_trunk_bpb_breakdown(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                    )
                    mc_seen = (
                        TE.eval_trunk_bpb_breakdown(
                            model, ctok, toks, cats_mmap, offs, seen_train_eval_docs, rank, world
                        )
                        if len(seen_train_eval_docs) > 0
                        else {"bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0, "bytes": 0}
                    )
                    model.train()
                    mc_rec = {
                        "member": m_name,
                        "step": int(step),
                        "tokens_b": round(total_tokens / 1e9, 4),
                        "val_bpb": round(float(mc_val["bpb"]), 6),
                        "seen_bpb": round(float(mc_seen["bpb"]), 6),
                        "gap_bpb": round(float(mc_val["bpb"]) - float(mc_seen["bpb"]), 6),
                        "val_synth_bpb": round(float(mc_val["synth_bpb"]), 6),
                        "val_copy_bpb": round(float(mc_val["copy_bpb"]), 6),
                        "eval_s": round(time.perf_counter() - t_mc0, 2),
                    }
                    mem_curve_log.append(mc_rec)
                    if rank == 0:
                        print(f"{m_tag}[mem_curve] {mc_rec}", flush=True)
                    while next_mem_curve_tok > 0 and next_mem_curve_tok <= total_tokens:
                        next_mem_curve_tok += int(m_args.mem_curve_toks)

                if should_finalize_now:
                    model.eval()
                    row_nu_raw = opt.sync_fp32_to_model(use_ema=False)
                    has_swa = bool(m_args.ema_enable and getattr(opt, "_ema_steps", 0) > 0)
                    has_pema = bool(m_args.pema_enable and getattr(opt, "_pema_steps", 0) > 0)
                    if (has_swa or has_pema) and len(val_eval_docs) > 0:
                        t_ema0 = time.perf_counter()
                        raw_val = TE.eval_trunk_bpb_breakdown(
                            model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                        )
                        raw_seen = (
                            TE.eval_trunk_bpb_breakdown(
                                model, ctok, toks, cats_mmap, offs, seen_train_eval_docs, rank, world
                            )
                            if len(seen_train_eval_docs) > 0
                            else {"bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0, "bytes": 0}
                        )
                        bpb_raw, val_b = float(raw_val["bpb"]), int(raw_val["bytes"])
                        ema_cands = []
                        cand_bpb_map = {}

                        if has_swa:
                            if m_args.ema_sphere:
                                row_nu_sphere = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=1.0, blend_final=0.0, ema_source="swa"
                                )
                                sphere_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                row_nu_b35 = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=1.0, blend_final=0.35, ema_source="swa"
                                )
                                b35_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                row_nu_b55 = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=1.0, blend_final=0.55, ema_source="swa"
                                )
                                b55_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                ema_cands.extend([
                                    ((1.0, 0.0, "swa"), "sphere", sphere_val, row_nu_sphere),
                                    ((1.0, 0.35, "swa"), "sphere_blend35", b35_val, row_nu_b35),
                                    ((1.0, 0.55, "swa"), "sphere_blend55", b55_val, row_nu_b55),
                                ])
                                cand_bpb_map["sphere_bpb"] = round(float(sphere_val["bpb"]), 6)
                                cand_bpb_map["sphere_blend35_bpb"] = round(float(b35_val["bpb"]), 6)
                                cand_bpb_map["sphere_blend55_bpb"] = round(float(b55_val["bpb"]), 6)
                            else:
                                row_nu_chord = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=0.0, blend_final=0.0, ema_source="swa"
                                )
                                chord_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                ema_cands.append(((0.0, 0.0, "swa"), "chord", chord_val, row_nu_chord))
                                cand_bpb_map["chord_bpb"] = round(float(chord_val["bpb"]), 6)

                        if has_pema:
                            if m_args.ema_sphere:
                                row_nu_p100 = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=1.0, blend_final=0.0, ema_source="pema"
                                )
                                p100_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                row_nu_pb35 = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=1.0, blend_final=0.35, ema_source="pema"
                                )
                                pb35_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                row_nu_pb55 = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=1.0, blend_final=0.55, ema_source="pema"
                                )
                                pb55_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                ema_cands.extend([
                                    ((1.0, 0.0, "pema"), "pema_sphere100", p100_val, row_nu_p100),
                                    ((1.0, 0.35, "pema"), "pema_blend35", pb35_val, row_nu_pb35),
                                    ((1.0, 0.55, "pema"), "pema_blend55", pb55_val, row_nu_pb55),
                                ])
                                cand_bpb_map["pema_sphere100_bpb"] = round(float(p100_val["bpb"]), 6)
                                cand_bpb_map["pema_blend35_bpb"] = round(float(pb35_val["bpb"]), 6)
                                cand_bpb_map["pema_blend55_bpb"] = round(float(pb55_val["bpb"]), 6)
                            else:
                                row_nu_pc = opt.sync_fp32_to_model(
                                    use_ema=True, sphere_reproject=0.0, blend_final=0.0, ema_source="pema"
                                )
                                pc_val = TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                ema_cands.append(((0.0, 0.0, "pema"), "pema_chord", pc_val, row_nu_pc))
                                cand_bpb_map["pema_chord_bpb"] = round(float(pc_val["bpb"]), 6)

                        best_triple, best_ema_name, cand_val, cand_row_nu = min(
                            ema_cands, key=lambda x: float(x[2]["bpb"])
                        )
                        best_alpha, best_bf, best_src = best_triple

                        bpb_ema = float(cand_val["bpb"])
                        if m_args.ema_force_save:
                            use_ema_win = bool(val_b > 0 and bpb_ema <= bpb_raw + 0.005)
                        else:
                            use_ema_win = bool(val_b > 0 and bpb_ema < bpb_raw - 1e-5)
                        if use_ema_win:
                            row_nu_final = opt.sync_fp32_to_model(
                                use_ema=True, sphere_reproject=best_alpha, blend_final=best_bf, ema_source=best_src
                            )
                            win_seen = (
                                TE.eval_trunk_bpb_breakdown(
                                    model, ctok, toks, cats_mmap, offs, seen_train_eval_docs, rank, world
                                )
                                if len(seen_train_eval_docs) > 0
                                else {"bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0, "bytes": 0}
                            )
                        else:
                            row_nu_final = opt.sync_fp32_to_model(use_ema=False)
                            win_seen = raw_seen

                        ema_info = {
                            "enabled": True,
                            "member": m_name,
                            "swa": bool(m_args.ema_swa),
                            "pema": bool(m_args.pema_enable),
                            "sphere": bool(m_args.ema_sphere),
                            "ema_steps": int(getattr(opt, "_ema_steps", 0)),
                            "pema_steps": int(getattr(opt, "_pema_steps", 0)),
                            "used_ema": use_ema_win,
                            "best_mode": best_ema_name if use_ema_win else "raw",
                            "best_source": best_src if use_ema_win else "raw",
                            "best_alpha": float(best_alpha) if use_ema_win else -1.0,
                            "best_blend_final": float(best_bf) if use_ema_win else 0.0,
                            "raw_bpb": round(bpb_raw, 6),
                            **cand_bpb_map,
                            "ema_bpb": round(bpb_ema, 6),
                            "delta_bpb": round(bpb_ema - bpb_raw, 6),
                            "raw_seen_bpb": round(float(raw_seen["bpb"]), 6),
                            "win_seen_bpb": round(float(win_seen["bpb"]), 6),
                            "raw_gap_bpb": round(bpb_raw - float(raw_seen["bpb"]), 6),
                            "win_gap_bpb": round((bpb_ema if use_ema_win else bpb_raw) - float(win_seen["bpb"]), 6),
                            "raw_synth_bpb": round(float(raw_val["synth_bpb"]), 6),
                            "win_synth_bpb": round(float((cand_val if use_ema_win else raw_val)["synth_bpb"]), 6),
                            "raw_copy_bpb": round(float(raw_val["copy_bpb"]), 6),
                            "win_copy_bpb": round(float((cand_val if use_ema_win else raw_val)["copy_bpb"]), 6),
                            "val_bytes": int(val_b),
                            "seen_bytes": int(raw_seen["bytes"]),
                            "eval_s": round(time.perf_counter() - t_ema0, 2),
                        }
                        if rank == 0:
                            print(f"{m_tag}[ema_select] {ema_info}", flush=True)
                    else:
                        row_nu_final = row_nu_raw

                    if getattr(model, "surface_rows", None) is not None or getattr(model, "head_surface_rows", None) is not None:
                        model.fold_surface_rows()

                    if m_args.cal_head_temp and n_members == 1 and len(val_eval_docs) > 0:
                        temp_cal_info = calibrate_k1_head_temp(
                            model, ctok, toks, cats_mmap, offs, val_eval_docs,
                            rank=rank, world=world, device=device, use_ddp=use_ddp, smoke_small=smoke_small,
                        )

                    head_fisher = build_head_fisher_precond(
                        row_nu_final, opt.cum_b2_head, prior_alpha=m_args.fisher_prior_alpha
                    )
                    if m_args.dyn_eval and n_members == 1:
                        smoke_mode = 0 < m_args.max_steps <= 16
                        dyn_cfg, dyn_info = calibrate_dynamic_eval(
                            model, ctok, head_fisher, holdout_texts,
                            seq_len=T_final, dyn_chunk=m_args.dyn_chunk,
                            device=device, rank=rank, world=world, use_ddp=use_ddp,
                            smoke_mode=smoke_mode,
                        )
                    finalized_in_clock = True

                go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or should_finalize_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (m_args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total())
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = max(0.0, float(ctrl_t.item()) - clock_base_s)
                    if step > last_sync_step and not should_finalize_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % m_args.log_every == 0 or finalized_in_clock or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0_abs = float(clock.total())
                    tot_r0_rel = max(0.0, tot_r0_abs - clock_base_s)
                    stg_dt = max(1e-6, tot_r0_rel - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"{m_tag}step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0_rel:6.1f}s(tot={tot_r0_abs:6.1f}s) step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                stop_wall = (m_args.max_steps == 0 and elapsed_s >= budget_s)
                if finalized_in_clock or not go or stop_wall or (m_args.max_steps > 0 and step >= m_args.max_steps):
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

                t_frac_next = (step / float(max(1, m_args.max_steps))) if m_args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if m_args.max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total())
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = max(0.0, float(ctrl_t.item()) - clock_base_s)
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
                        _plan_changed = False
                        if meta_pending:
                            if rank == 0:
                                try:
                                    raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                    still_running = (meta_err2 == "running")
                                    if raw_m2 is not None:
                                        act_m2 = _slice_raw_meta(raw_m2)
                                        fit2, val2, excl2 = split_and_guard_holdout_docs(
                                            base_offs, act_m2, base_prompt_hashes, k_ptr_fit, k_val_eval,
                                            args.seed, args.seq_len, prev_fit=ptr_fit_docs, prev_val=val_eval_docs,
                                        )
                                        p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                            base_offs, act_m2, base_prompt_hashes, excl2,
                                            T=args.seq_len,
                                            one_win_per_sess=bool(args.one_win_per_sess) and (not bool(args.golden_part_tile)),
                                            tier_a_frac=args.tier_a_frac,
                                            repo_alpha=args.repo_alpha,
                                            res0_rel=args.res0_rel,
                                            dup_rel=args.dup_rel,
                                            fix_sampler_q=bool(args.fix_sampler_q),
                                        )
                                        if abs(float(args.s3_res0_rel) - float(args.res0_rel)) > 1e-6:
                                            s3_p_inc2, _, _ = compute_selection_plan(
                                                base_offs, act_m2, base_prompt_hashes, excl2,
                                                T=args.seq_len,
                                                one_win_per_sess=bool(args.one_win_per_sess) and (not bool(args.golden_part_tile)),
                                                tier_a_frac=args.tier_a_frac,
                                                repo_alpha=args.repo_alpha,
                                                res0_rel=float(args.s3_res0_rel),
                                                dup_rel=args.dup_rel,
                                                fix_sampler_q=bool(args.fix_sampler_q),
                                            )
                                        else:
                                            s3_p_inc2 = p_inc2
                                        hrh2 = sorted({
                                            EC.hash_repo_key(act_m2[1][int(i)])
                                            for i in excl2
                                            if 0 <= int(i) < len(act_m2[1]) and act_m2[1][int(i)]
                                        })
                                        sel_stats2["meta_hotswapped"] = True
                                        sel_stats2["n_ptr_fit"] = len(fit2)
                                        sel_stats2["n_val_eval"] = len(val2)
                                        hs_pkg = ("swapped", fit2, val2, sorted(excl2), p_inc2, s3_p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2, hrh2)
                                    elif still_running:
                                        hs_pkg = ("running", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None)
                                    else:
                                        hs_pkg = ("failed", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None)
                                except Exception as _hs_exc:
                                    import traceback
                                    traceback.print_exc(file=sys.stderr)
                                    hs_pkg = ("failed", None, None, None, None, None, None, None, 0.0, f"hotswap_exc:{type(_hs_exc).__name__}", None)
                            else:
                                hs_pkg = None
                            if use_ddp:
                                hs_list = [hs_pkg]
                                dist.broadcast_object_list(hs_list, src=0)
                                hs_pkg = hs_list[0]
                            if hs_pkg[0] == "swapped":
                                meta_pending = False
                                _, ptr_fit_docs, val_eval_docs, excl2_l, base_p_inc, s3_base_p_inc, base_repo_ids, sel_stats, meta_s, meta_err, hrh2_l = hs_pkg
                                train_excl_set = set(excl2_l)
                                holdout_repo_hashes = set(hrh2_l or ())
                                seen_train_eval_docs = sample_seen_train_eval_docs(
                                    base_offs, base_repo_ids, base_p_inc, train_excl_set, max(len(val_eval_docs), 4 if smoke_small else 16), args.seed
                                )
                                if not extra_mounted:
                                    p_inc, repo_ids = base_p_inc, base_repo_ids
                                    resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                                    repo_ids_box[0] = repo_ids
                                _plan_changed = True
                                epoch_cache.clear()
                                if args.dyn_eval:
                                    holdout_texts = [
                                        src_dec.decode_body(src_toks, int(src_offs[int(doc_indices[d_i]), 0]), int(src_offs[int(doc_indices[d_i]), 1]))[0]
                                        for d_i in val_eval_docs
                                    ]
                                if rank == 0:
                                    print(
                                        f"{m_tag}[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}",
                                        flush=True,
                                    )
                            elif hs_pkg[0] == "failed":
                                meta_pending = False
                                meta_s, meta_err = hs_pkg[8], hs_pkg[9]
                                if rank == 0:
                                    print(f"{m_tag}[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                        # Zero-copy hot-mount of curated `/data/train/extra/` at first extra-bearing stage (`S2.5` @ `0.54`) + Exact-Generator Cooldown Anneal (`S3` @ `0.78`)!
                        was_extra_stg = bool(extra_mounted and _stage_uses_extra(cur_stage_idx, len(stages)))
                        if not was_extra_stg:
                            saved_prim_cursor = (int(ep_next), float(frac_next))
                        max_used_ep = max(max_used_ep, int(ep_next))
                        next_stage_idx = cur_stage_idx + 1
                        if extra_pending and not extra_mounted and _stage_uses_extra(next_stage_idx, len(stages)):
                            if rank == 0:
                                try:
                                    if extra_builder is None:
                                        ext_pkg = ("failed", "no_builder")
                                    else:
                                        ext_res, ext_s, ext_err = extra_builder.try_join(
                                            max_wait_s=(8.0 if smoke_small else 1.5), force_kill=False
                                        )
                                        if ext_res is not None and int(ext_res.get("total_docs", 0)) > 0 and int(ext_res.get("total_toks", 0)) > 0:
                                            em = np.load(ext_res["meta_path"])
                                            ext_pkg = (
                                                "mounted",
                                                str(ext_res["u16_path"]),
                                                str(ext_res["u8_path"]),
                                                int(ext_res["total_toks"]),
                                                em["rel_offs"],
                                                em["prompt_hashes"],
                                                em["sess_hashes"],
                                                em["repo_hashes"],
                                                em["tiers"],
                                                ext_res,
                                            )
                                        elif ext_err == "running":
                                            ext_pkg = ("running", round(ext_s, 2))
                                        else:
                                            ext_pkg = ("failed", f"{ext_err or 'empty_extra'}@{ext_s:.1f}s")
                                except Exception as _ex_exc:
                                    import traceback
                                    traceback.print_exc(file=sys.stderr)
                                    ext_pkg = ("failed", f"mount_exc:{type(_ex_exc).__name__}:{_ex_exc}")
                            else:
                                ext_pkg = None
                            if use_ddp:
                                ex_list = [ext_pkg]
                                dist.broadcast_object_list(ex_list, src=0)
                                ext_pkg = ex_list[0]
                            if ext_pkg[0] == "mounted":
                                _, ex_u16_p, ex_u8_p, ex_tot_toks, ex_rel_offs, ex_ph, ex_sh, ex_rh, ex_tiers, ex_info = ext_pkg
                                ext_toks_mm = np.memmap(ex_u16_p, dtype=np.uint16, mode="r", shape=(int(ex_tot_toks),))
                                ext_cats_mm = np.memmap(ex_u8_p, dtype=np.uint8, mode="r", shape=(int(ex_tot_toks),))
                                toks = EC.DualCorpusView(base_toks, ext_toks_mm)
                                cats_mmap = EC.DualCorpusView(base_cats, ext_cats_mm)
                                if bool(args.one_win_per_sess) and not bool(args.golden_part_tile) and int(args.argdense_k) > 1:
                                    arg_blk_ps_box[0] = build_arg_block_cumsum(base_cats, ext_cats_mm)
                                offs = np.concatenate([base_offs, ex_rel_offs + len(base_toks)], axis=0)
                                prompt_hashes = np.concatenate([base_prompt_hashes, ex_ph])
                                sess_hashes = np.concatenate([base_sess_hashes, ex_sh])
                                ext_shard_of, _, _ = assign_shards_from_prompt_hashes(ex_ph, eff_shards, args.seed + 2027)
                                shard_of = np.concatenate([base_shard_of, ext_shard_of])
                                extra_tiers_arr = ex_tiers
                                extra_rh_arr = ex_rh
                                extra_mounted = True
                                extra_pending = False
                                extra_summary_log["mounted"] = True
                                extra_summary_log["builder"] = {
                                    k: v for k, v in ex_info.items() if k not in ("u16_path", "u8_path", "meta_path", "out_dir")
                                }
                                if rank == 0:
                                    print(f"{m_tag}[extra_mount] {extra_summary_log['builder']}", flush=True)
                            elif ext_pkg[0] == "running":
                                if rank == 0:
                                    print(f"{m_tag}[extra_mount] still_running elapsed={ext_pkg[1]}s", flush=True)
                            else:
                                extra_pending = False
                                extra_summary_log["error"] = ext_pkg[1]
                                if rank == 0:
                                    print(f"{m_tag}[extra_mount] fallback_primary reason={ext_pkg[1]}", flush=True)

                        if extra_mounted:
                            if _apply_extra_stage_plan(next_stage_idx, n_stages=len(stages), tag_prefix=m_tag):
                                _plan_changed = True
                                epoch_cache.clear()
                        elif (
                            next_stage_idx >= len(stages) - 1
                            and next_stage_idx >= 2
                            and abs(float(args.s3_res0_rel) - float(args.res0_rel)) > 1e-6
                        ):
                            p_inc = s3_base_p_inc
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            _plan_changed = True
                            epoch_cache.clear()
                            if rank == 0:
                                print(
                                    f"{m_tag}[s3_r1_cooldown] switched primary sampler res0_rel={args.res0_rel} -> {args.s3_res0_rel}",
                                    flush=True,
                                )

                        now_extra_stg = bool(extra_mounted and _stage_uses_extra(next_stage_idx, len(stages)))
                        same_prim_p = abs(float(args.s3_res0_rel) - float(args.res0_rel)) <= 1e-6
                        cur_stage_idx = next_stage_idx
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        if ckpt_by_nloc is not None:
                            model.c["ckpt_mode"] = ckpt_by_nloc[(max(1, cur_B // world), cur_T)]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        if not _plan_changed:
                            ep_handoff = int(ep_next)
                            frac_handoff = float(frac_next)
                        elif (
                            bool(m_args.preserve_primary_cursor)
                            and was_extra_stg
                            and (not now_extra_stg)
                            and same_prim_p
                            and saved_prim_cursor is not None
                            and (0.01 < saved_prim_cursor[1] < 0.98)
                        ):
                            ep_handoff, frac_handoff = saved_prim_cursor
                        else:
                            ep_handoff = max_used_ep + (1 if (float(frac_next) > 0.05 or was_extra_stg or now_extra_stg) else 0)
                            frac_handoff = 0.0
                        max_used_ep = max(max_used_ep, int(ep_handoff))
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_args.seed + 1000,
                            ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_handoff, start_frac=frac_handoff,
                            orphan_damp=bool(m_args.orphan_damp), orphan_prefix=int(m_args.orphan_prefix),
                        )
                        if rank == 0:
                            print(
                                f"{m_tag}[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} ckpt={model.c.get('ckpt_mode', 'none')} (cursor ep={ep_handoff}, frac={frac_handoff:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_member_done = max(0.0, float(clock.total()) - clock_base_s) if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if not finalized_in_clock:
                model.eval()
                row_nu_final = opt.sync_fp32_to_model(use_ema=False)
                if getattr(model, "surface_rows", None) is not None or getattr(model, "head_surface_rows", None) is not None:
                    model.fold_surface_rows()
                head_fisher = build_head_fisher_precond(
                    row_nu_final, opt.cum_b2_head, prior_alpha=m_args.fisher_prior_alpha
                )

            m_mean_step_s = t_member_done / max(1, step)
            m_tok_s = total_tokens / max(1e-6, t_member_done)
            m_summary = {
                "name": m_name,
                "params": int(n_params),
                "steps": int(step),
                "total_tokens": int(total_tokens),
                "clock_s": round(t_member_done, 3),
                "mean_step_s": round(m_mean_step_s, 5),
                "tokens_per_s": int(round(m_tok_s)),
                "stages": stage_log,
                "smem_ce": bool(smem_ok),
                "ce_chunk": int(ce_chunk_eff),
                "triton_trunk": bool(M.TK._HAS_TRITON),
                "surface_emb": bool(m_args.use_surface_emb),
                "surf_head": bool(m_args.use_surf_head),
                "ema": ema_info,
                "temp_cal": temp_cal_info,
                "mem_curve": mem_curve_log,
                "post_cal": ptr_info,
                "dyn_calibration": dyn_info,
            }
            if rank == 0:
                print(
                    f"{m_tag}[member_done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_member_done:.2f}s "
                    f"mean_step_s={m_mean_step_s:.4f}s tok/s={m_tok_s/1e6:.2f}M ema={ema_info}",
                    flush=True,
                )

            if n_members == 1:
                single_model_live = model
                single_hf_live = head_fisher
                member_records.append({
                    "name": m_name,
                    "mcfg": mcfg,
                    "sd_cpu": None,
                    "summary": m_summary,
                })
                del opt, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask, rope_cos, rope_sin, epoch_cache
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            elif m_idx < n_members - 1:
                sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                member_records.append({
                    "name": m_name,
                    "mcfg": mcfg,
                    "sd_cpu": sd_cpu,
                    "summary": m_summary,
                })
                del model, opt, head_fisher, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask, rope_cos, rope_sin, epoch_cache
                if args.compile and device.type == "cuda":
                    torch._dynamo.reset()
                    OZ.compile_optim_helpers()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                if use_ddp:
                    dist.barrier()
            else:
                sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()} if rank == 0 else None
                model_b_live = model
                model_b_live.eval()
                member_records.append({
                    "name": m_name,
                    "mcfg": mcfg,
                    "sd_cpu": sd_cpu,
                    "summary": m_summary,
                })
                del opt, head_fisher, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask, rope_cos, rope_sin, epoch_cache
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()

        # 9. Strictly In-Clock Distributed Unseen-Repo 4-DOF Hybrid Linear+PoE Calibration (`K=2`)
        ens_cfg = {"enabled": False}
        ens_cal_info = {"status": "single_member"}
        if n_members >= 2:
            if use_ddp:
                dist.barrier()
            can_clock_cal = not getattr(clock.init(), "done", False)
            if can_clock_cal:
                clock.start()
                if str(member_records[0]["mcfg"].get("arch", "")) == "inkling2":
                    model_a_live = M.Inkling2Mini(member_records[0]["mcfg"], init_weights=False).to(device)
                else:
                    model_a_live = M.MHGAU(member_records[0]["mcfg"]).to(device)
                model_a_live.load_state_dict(member_records[0]["sd_cpu"])
                model_a_live.eval()
                if rank != 0:
                    member_records[0]["sd_cpu"] = None
                ens_cfg, ens_cal_info = calibrate_k2_ensemble(
                    model_a_live, model_b_live, ctok,
                    toks, cats_mmap, offs,
                    val_eval_docs, seen_train_eval_docs,
                    rank=rank, world=world, device=device,
                    use_ddp=use_ddp, smoke_small=smoke_small,
                )
                del model_a_live, model_b_live
                model_b_live = None
                clock.stop()
            else:
                if rank != 0:
                    member_records[0]["sd_cpu"] = None
                del model_b_live
                model_b_live = None
                ens_cfg = {
                    "enabled": True,
                    "inv_tau_a": 1.0,
                    "inv_tau_b": 1.0,
                    "w_a": 0.5,
                    "beta_geo": 0.5,
                    "logits_chunk": 2048,
                }
                ens_cal_info = {"status": "clock_exhausted_default_50_50"}
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        t_train_done = float(clock.total()) if rank == 0 else 0.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        _cleanup_retok_dir(retok_tmp_dir, rank)
        _cleanup_retok_dir(os.path.join(args.out, "_src_fallback"), rank)
        retok_tmp_dir = None
        if extra_builder is not None:
            extra_builder.close(rank=rank)
            extra_builder = None

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            tot_steps_all = sum(int(r["summary"]["steps"]) for r in member_records)
            tot_toks_all = sum(int(r["summary"]["total_tokens"]) for r in member_records)
            mean_step_s = t_train_done / max(1, tot_steps_all)
            overall_tok_s = tot_toks_all / max(1e-6, t_train_done)
            if n_members == 1:
                rec0 = member_records[0]
                s0 = rec0["summary"]
                torch.save(single_model_live.state_dict(), os.path.join(args.out, "model.pt"))
                if args.dyn_eval:
                    torch.save(single_hf_live.cpu(), os.path.join(args.out, "head_fisher.pt"))
                cfg_out = {
                    "model": rec0["mcfg"],
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfg,
                    "train_summary": {
                        "steps": s0["steps"],
                        "total_tokens": s0["total_tokens"],
                        "clock_s": round(t_train_done, 3),
                        "mean_step_s": round(mean_step_s, 5),
                        "tokens_per_s": int(round(overall_tok_s)),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "stages": s0["stages"],
                        "smem_ce": s0["smem_ce"],
                        "ce_chunk": s0["ce_chunk"],
                        "triton_trunk": s0["triton_trunk"],
                        "surface_emb": s0["surface_emb"],
                        "surf_head": s0["surf_head"],
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "extra_curated": extra_summary_log,
                        "ema": s0["ema"],
                        "temp_cal": s0["temp_cal"],
                        "mem_curve": s0["mem_curve"],
                        "post_cal": s0["post_cal"],
                        "dyn_calibration": s0["dyn_calibration"],
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
            else:
                torch.save(member_records[0]["sd_cpu"], os.path.join(args.out, "model_a.pt"))
                torch.save(member_records[1]["sd_cpu"], os.path.join(args.out, "model_b.pt"))
                member_records[0]["sd_cpu"] = None
                member_records[1]["sd_cpu"] = None
                cfg_out = {
                    "model": member_records[0]["mcfg"],
                    "model_a": member_records[0]["mcfg"],
                    "model_b": member_records[1]["mcfg"],
                    "ensemble": ens_cfg,
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": {"enabled": False, "lr_head": 0.0},
                    "train_summary": {
                        "ensemble_preset": str(args.ensemble_preset),
                        "n_members": int(n_members),
                        "total_params": sum(int(r["summary"]["params"]) for r in member_records),
                        "steps": tot_steps_all,
                        "total_tokens": tot_toks_all,
                        "clock_s": round(t_train_done, 3),
                        "mean_step_s": round(mean_step_s, 5),
                        "tokens_per_s": int(round(overall_tok_s)),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "extra_curated": extra_summary_log,
                        "members": [r["summary"] for r in member_records],
                        "ensemble_calibration": ens_cal_info,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] members={n_members} steps={tot_steps_all} toks={tot_toks_all/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"ens_cal={ens_cal_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        _cleanup_retok_dir(os.path.join(args.out, "_src_fallback"), rank)
        if extra_builder is not None:
            extra_builder.close(rank=rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
