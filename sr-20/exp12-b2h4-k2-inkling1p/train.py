"""Group B Pure-Static Heterogeneous `K=2` Unlooped 1-Pass Inkling 2 Mini `[B][2.4h]` Flagship (`sr-20/exp12-b2h4-k2-inkling1p`).

Pure static neural causal LM (`test_time_adaptation=false`).
Strictly from scratch on `--data` (`/data/train` + `/data/train/extra`), strictly causal and stateless within each 32,768-token window.

Core stack (`git-bug` #a52b805 + verified swarm Inkling anchors `nanotb/447`, `439`, `438`, `449`, `399`):
  1. Sequential Heterogeneous `K`-Member (`--n_members 2` default) 1-Pass `Inkling 2 Mini` Trunk Ensemble:
     - `M0` (`wide12_1536`): `12L x 1536D` (`inter=4608, 24Q/4KV, hd=64`, `BoundFull[L3, L9]`, `blk=3`),
     - `M1` (`deep18_1024`): `18L x 1024D` (`inter=3072, 16Q/4KV, hd=64`, `BoundFull[L3, L9, L15]`, `blk=3`),
     - Both members run `DCT-FA3` (`attn_fourier=True`, `64+32`), `SWA-512` (`sliding_window=512, rel_extent=512`),
       `HoloDual` (`L0` 4-rate causal EMA), `NoReset` `AttnRes-v2` (`ar_reset_boundary=0`), `canond_swiglu_packed`,
       `x0_mlp_gates` (`0.08`), `SubScale(2.0, 0.5)`, `Boundary MSAR-12`, `BoundaryLexMixV`, `<eos>`-isolated `Smear`,
       `indep_head=1` + `emb_sqrtD=1`, and Sqrt-Repo-Balanced `ArgsLSE0` `head_bias`.
  2. Group B Data Efficiency, Member-Disjoint Extra Streaming & ArgDense QMC Cooldown:
     - Shared one-time `CopyTikTok` (`V=32,768`) + `SystemBodyMacro` + parallel retokenization/pretagging + `IBD-Mask`,
     - Member-disjoint (`member_idx`, `n_members`) Post-UST + DSIR + AntiLoop `/data/train/extra/` streaming
       (`pass_start=0.0, pass_full=0.12`, `p_a=0.22, p_b=0.20`, cosine anneal `[0.54, 0.74] -> 0.00`),
     - `ArgDense` (`argdense_power=2.0`) QMC window selection during `100%` `/data/train` cooldown (`[0.74, 1.00]`).
  3. OOS 2-Fold Repo-Disjoint Post-Hoc Calibration & Hybrid Ensemble Pooling (`0 B` inter-member GPU VRAM):
     - Per-member 13-candidate `{PEMA, Sphere-SWA, BEMA}` selection + `DualSurface` fold + `J8` `(beta*, db*)` MAP CV
       + per-token `inv_tau[v]` OOF Newton-L2 CV + CPU `bfloat16` fold-logit caching,
     - Final 2-fold OOF CV over `{uniform_log, uniform_prob, fitted_w_alpha, fitted_w_tau_alpha}` (`fit_oos_hybrid_ensemble_pool`).
"""
import os
import tempfile
import time

_T_WALL0 = time.perf_counter()

# N4 Crash Guard: Force unconditional per-rank writable /tmp dirs (0o755) BEFORE importing torch/triton/inductor.
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_tmp_root = f"{_jit_root}/tmp"
os.makedirs(_jit_root, mode=0o755, exist_ok=True)
os.makedirs(_tmp_root, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _tmp_root
tempfile.tempdir = _tmp_root
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
for _d in (
    os.environ["TRITON_CACHE_DIR"],
    os.environ["TORCHINDUCTOR_CACHE_DIR"],
    os.environ["TORCH_EXTENSIONS_DIR"],
):
    os.makedirs(_d, mode=0o755, exist_ok=True)

import argparse
import gc
import hashlib
import json
import math
import shutil
import sys
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch._inductor.codecache as _ic
    _orig_hdr = getattr(_ic, "_HEADER_DIR", None)
    if _orig_hdr and os.path.isdir(_orig_hdr) and not os.access(_orig_hdr, os.W_OK):
        _hdr_mirror = os.path.join(os.environ["TORCHINDUCTOR_CACHE_DIR"], "headers")
        if not os.path.isdir(_hdr_mirror):
            shutil.copytree(_orig_hdr, _hdr_mirror, dirs_exist_ok=True)
        _ic._HEADER_DIR = _hdr_mirror
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import cuda_kernels as CK
import data_utils as DU
import extra_stream as ES
import head_map_cal as HMC
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    # Multi-member Inkling ensemble (`--n_members 2` default for `[B][2.4h]`; `--n_members 1` for single-member)
    ap.add_argument("--n_members", type=int, default=2)
    for _mi in range(3):
        ap.add_argument(f"--m{_mi}_layers", type=int, default=0)
        ap.add_argument(f"--m{_mi}_hidden", type=int, default=0)
        ap.add_argument(f"--m{_mi}_inter", type=int, default=0)
        ap.add_argument(f"--m{_mi}_heads", type=int, default=0)
        ap.add_argument(f"--m{_mi}_kv_heads", type=int, default=0)
        ap.add_argument(f"--m{_mi}_head_dim", type=int, default=0)
        ap.add_argument(f"--m{_mi}_blk", type=int, default=0)
        ap.add_argument(f"--m{_mi}_full_every", type=int, default=0)
        ap.add_argument(f"--m{_mi}_full_offset", type=int, default=-1)
        ap.add_argument(f"--m{_mi}_swa_win", type=int, default=0)
        ap.add_argument(f"--m{_mi}_time_frac", type=float, default=0.0)
    # Single-member / fallback Inkling 2 Mini geometry & trunk upgrades
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--inter", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=512)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=512)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--loop_ckpt", type=str, default="auto", choices=["auto", "split", "full", "none"])
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=1)
    ap.add_argument("--use_pve6", type=int, default=0)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--lexmix_on_full", type=int, default=1)
    ap.add_argument("--lexmix_every", type=int, default=6)
    ap.add_argument("--lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--use_attnres_v2", type=int, default=1)
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--use_canond", type=int, default=1)
    ap.add_argument("--use_x0_mlp", type=int, default=1)
    ap.add_argument("--x0_mlp_init", type=float, default=0.08)
    ap.add_argument("--use_fourier_attn", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_freqs", type=int, default=32)
    # Canonical / Hydra / Head-Bias / Calibration / Hybrid Pool flags
    ap.add_argument("--use_q_canon", type=int, default=0)
    ap.add_argument("--use_mlp_canon", type=int, default=0)
    ap.add_argument("--canon_lr_scale", type=float, default=3.0)
    ap.add_argument("--use_hydra_mem", type=int, default=0)
    ap.add_argument("--hydra_ngram_ns", type=str, default="2,3")
    ap.add_argument("--hydra_table_sizes", type=str, default="4093,4099")
    ap.add_argument("--hydra_embed_dim", type=int, default=128)
    ap.add_argument("--hydra_canon_ids", type=int, default=1)
    ap.add_argument("--use_split_band_attn", type=int, default=0)
    ap.add_argument("--use_args_head_bias", type=int, default=1)
    ap.add_argument("--learn_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_lr_scale", type=float, default=0.50)
    ap.add_argument("--sqrt_repo_hb", type=int, default=1)
    ap.add_argument("--args_bias_mpt", type=float, default=2.0)
    ap.add_argument("--args_bias_weight", type=float, default=0.85)
    ap.add_argument("--ls_nonargs", type=float, default=0.06)
    ap.add_argument("--use_head_map_cv", type=int, default=1)
    ap.add_argument("--use_inv_tau_cv", type=int, default=1)
    ap.add_argument("--use_hybrid_pool_cv", type=int, default=1)
    ap.add_argument("--pool_min_bpb_gain", type=float, default=1e-4)
    # Optimizer & Linear WSD (`wsd_decay=0.78`) schedule
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--adam_lr_ratio", type=float, default=0.40)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage3_grad_accum", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.15)
    ap.add_argument("--stage2_end", type=float, default=0.54)
    ap.add_argument("--warmup_steps", type=int, default=25)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--decay_shape", type=str, default="linear", choices=["1-sqrt", "air", "linear", "cosine"])
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.02)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # DualSurface + Clean Regularization
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
    ap.add_argument("--neftune_eta", type=float, default=0.0)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--reg_anneal_start", type=float, default=0.50)
    ap.add_argument("--reg_anneal_end", type=float, default=0.70)
    # Member-Disjoint Post-UST + DSIR + AntiLoop `/data/train/extra/` Streaming -> 100%-Primary Cooldown
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_dir", type=str, default="", help="Defaults to <data>/extra if empty")
    ap.add_argument("--extra_a_subsets", type=str, default="auto")
    ap.add_argument("--extra_b_subsets", type=str, default="auto")
    ap.add_argument("--extra_p_a", type=float, default=0.22)
    ap.add_argument("--extra_p_b", type=float, default=0.20)
    ap.add_argument("--extra_mid_start", type=float, default=0.54)
    ap.add_argument("--extra_cool_start", type=float, default=0.74)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_pass_start", type=float, default=0.00)
    ap.add_argument("--extra_pass_full", type=float, default=0.12)
    ap.add_argument("--extra_b_res0_prob", type=float, default=0.0)
    ap.add_argument("--extra_b_unk_prob", type=float, default=0.5)
    ap.add_argument("--extra_a_r2_prob", type=float, default=0.25)
    ap.add_argument("--extra_b_r2_prob", type=float, default=0.05)
    ap.add_argument("--extra_dup_prompt_prob", type=float, default=0.25)
    ap.add_argument("--extra_antiloop_k", type=int, default=3)
    ap.add_argument("--extra_min_ust_cov", type=float, default=0.95)
    ap.add_argument("--extra_dsir_tau", type=float, default=0.30)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_args_scale", type=float, default=1.00)
    ap.add_argument("--extra_src_scale", type=float, default=1.00)
    ap.add_argument("--extra_style_scale", type=float, default=1.00)
    ap.add_argument("--extra_ctx_scale", type=float, default=1.00)
    ap.add_argument("--extra_sys_scale", type=float, default=0.00)
    # Two-Phase Anti-Memorization Curriculum + ArgDense QMC Cooldown + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.78)
    ap.add_argument("--main_one_win", type=int, default=0)
    ap.add_argument("--main_window_jitter", type=int, default=1)
    ap.add_argument("--main_tier_a_frac", type=float, default=0.94)
    ap.add_argument("--main_repo_alpha", type=float, default=0.25)
    ap.add_argument("--main_res0_rel", type=float, default=0.80)
    ap.add_argument("--main_dup_rel", type=float, default=0.35)
    ap.add_argument("--main_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--cool_one_win", type=int, default=1)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.58)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.25)
    ap.add_argument("--cool_dup_rel", type=float, default=0.15)
    ap.add_argument("--cool_res1_dup_rel", type=float, default=0.85)
    ap.add_argument("--argdense_power", type=float, default=2.0)
    ap.add_argument("--argdense_alpha", type=float, default=0.02)
    ap.add_argument("--ibd_mask", type=int, default=1)
    ap.add_argument("--w_dup_resp_mult", type=float, default=0.20)
    ap.add_argument("--w_sys_pass2", type=float, default=0.00)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # Tokenizer (`CopyTikTok` V=32,768 + SystemBodyMacro)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--compress_system_body", type=int, default=1)
    ap.add_argument("--sys_macro_strip_bpe", type=int, default=0)
    ap.add_argument("--retok_max_s", type=float, default=200.0)
    # 10-Category Loss Weights + CtxHomoConj + Unbiased-MTP
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.16)
    ap.add_argument("--anneal_start", type=float, default=0.64)
    ap.add_argument("--anneal_min", type=float, default=0.45)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Multi-Horizon Sphere-SWA + Power-EMA + BEMA
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.78)
    ap.add_argument("--swa_mid_start", type=float, default=0.85)
    ap.add_argument("--swa_tight_start", type=float, default=0.91)
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema2_start", type=float, default=0.78)
    ap.add_argument("--pema2_gamma", type=float, default=3.50)
    ap.add_argument("--pema3_start", type=float, default=0.78)
    ap.add_argument("--pema3_gamma", type=float, default=1.94)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--val_sel_docs", type=int, default=32)
    ap.add_argument("--unseen_val_docs", type=int, default=0)
    ap.add_argument("--seen_train_docs", type=int, default=0)
    ap.add_argument("--gap_eval_fracs", type=str, default="")
    ap.add_argument("--eq_step_eval", type=int, default=0)
    # Kernels & `[B][2.4h]` Fast-Lane Wall-Clock Controller (`<= 9,000 s` default slot)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=8340.0)
    ap.add_argument("--post_reserve_s", type=float, default=140.0)
    ap.add_argument("--milestone_1h_s", type=float, default=3360.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def resolve_member_specs(args) -> list[dict]:
    """Build per-member geometry & time-share specs (`K=1` uses global flags; `K>=2` uses heterogeneous presets + overrides)."""
    K = max(1, int(args.n_members))
    presets = [
        {
            "name": "m0_wide12_1536",
            "layers": 12, "hidden": 1536, "inter": 4608, "heads": 24, "kv_heads": 4, "head_dim": 64,
            "blk": 3, "full_every": 6, "full_offset": 3, "time_frac": 0.50,
        },
        {
            "name": "m1_deep18_1024",
            "layers": 18, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
            "blk": 3, "full_every": 6, "full_offset": 3, "time_frac": 0.50,
        },
        {
            "name": "m2_deep24_1024",
            "layers": 24, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
            "blk": 6, "full_every": 6, "full_offset": 3, "time_frac": 0.34,
        },
    ]
    specs = []
    for m_idx in range(K):
        if K == 1:
            base = {
                "name": f"m0_L{args.layers}_D{args.hidden}",
                "layers": int(args.layers),
                "hidden": int(args.hidden),
                "inter": int(args.inter),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "head_dim": int(args.head_dim),
                "blk": int(args.n_layers_per_attn_res_block),
                "full_every": int(args.full_attn_every),
                "full_offset": int(args.full_attn_offset),
                "time_frac": 1.0,
            }
        else:
            base = dict(presets[min(m_idx, len(presets) - 1)])
            if m_idx >= len(presets):
                base["name"] = f"m{m_idx}_deep18_1024"
        if m_idx < 3:
            for k_short, k_dst in (
                ("layers", "layers"),
                ("hidden", "hidden"),
                ("inter", "inter"),
                ("heads", "heads"),
                ("kv_heads", "kv_heads"),
                ("head_dim", "head_dim"),
                ("blk", "blk"),
                ("full_every", "full_every"),
            ):
                ov = int(getattr(args, f"m{m_idx}_{k_short}", 0))
                if ov > 0:
                    base[k_dst] = ov
            ov_off = int(getattr(args, f"m{m_idx}_full_offset", -1))
            if ov_off >= 0:
                base["full_offset"] = ov_off
            ov_tf = float(getattr(args, f"m{m_idx}_time_frac", 0.0))
            if ov_tf > 0.0:
                base["time_frac"] = ov_tf
            ov_win = int(getattr(args, f"m{m_idx}_swa_win", 0))
        else:
            ov_win = 0
        swa_w = ov_win if ov_win > 0 else int(args.sliding_window_size)
        rel_e = ov_win if ov_win > 0 else int(args.rel_extent)
        base["sliding_window_size"] = swa_w
        base["rel_extent"] = rel_e
        base["seed"] = int(args.seed) + m_idx * 1009
        base["name"] = f"m{m_idx}_L{base['layers']}_D{base['hidden']}_W{swa_w}"
        specs.append(base)
    tot_tf = sum(max(1e-6, float(s["time_frac"])) for s in specs)
    for s in specs:
        s["time_frac"] = max(1e-6, float(s["time_frac"])) / tot_tf
    return specs


def _init_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local)
            device = torch.device(f"cuda:{local}")
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        return rank, world, local, device, True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device, False


def _bcast_obj(obj, rank: int, use_ddp: bool):
    if not use_ddp:
        return obj
    box = [obj if rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _rank0_call_and_bcast(fn, rank: int, use_ddp: bool, label: str = "rank0_op"):
    """Collective-safe rank-0 wrapper (`01:20 UTC` rule): always reaches broadcast with ("ok", val) or ("failed", msg)."""
    res = ("ok", None)
    if rank == 0:
        try:
            res = ("ok", fn())
        except Exception as exc:
            traceback.print_exc()
            res = ("failed", f"{type(exc).__name__}: {exc}")
    res = _bcast_obj(res, rank, use_ddp)
    if res[0] != "ok":
        raise RuntimeError(f"Rank-0 {label} failed: {res[1]}")
    return res[1]


def build_eval_doc_slices(toks: np.ndarray, cats_mmap: np.ndarray, offs: np.ndarray, doc_indices):
    docs = []
    for s_idx in doc_indices:
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        if shi - slo >= 4:
            docs.append((
                np.array(toks[slo:shi], dtype=np.int64, copy=True),
                np.array(cats_mmap[slo:shi], dtype=np.uint8, copy=True),
            ))
    return docs


@torch.no_grad()
def eval_static_docs_bpb(
    model: M.Inkling2Mini,
    docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Exact pure-static sliding-window (`L=seq_len, S=seq_len//2`) BPB evaluation matching `nanotb.score`."""
    was_train = model.training
    model.eval()
    model.mark_weights_dirty()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    S = max(1, seq_len // 2)
    acc = torch.zeros(8, dtype=torch.float64, device=device)

    for d_i in range(rank, len(docs), max(1, world)):
        ids_np, cats_np = docs[d_i]
        n = len(ids_np)
        if n < 2:
            continue
        lo = 0
        prev_scored = 0
        while True:
            hi = min(n, lo + seq_len)
            w_ids = ids_np[lo:hi]
            w_cats = cats_np[lo:hi]
            L = len(w_ids)
            if L >= 2:
                ids_t = torch.from_numpy(w_ids).to(device=device, dtype=torch.long).unsqueeze(0)
                cu, mx = M.doc_boundaries(ids_t, eos_id=eos_id)
                ids_flat = ids_t.reshape(-1)
                with M.uncompiled_blocks():
                    h = model.hidden(ids_flat, cu, max(1, mx))

                t_start = max(1, prev_scored - lo)
                if t_start < L:
                    h_pred = h[t_start - 1 : L - 1]
                    tgt = ids_flat[t_start:L]
                    cat_t = torch.from_numpy(w_cats[t_start:L]).to(device=device, dtype=torch.uint8)
                    inp_prev = ids_flat[t_start - 1 : L - 1]
                    valid = (inp_prev != eos_id) & (tgt != eos_id)
                    nll = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
                    b_add = (
                        model.head_bias.detach().float().view(1, -1)
                        if (model.head_bias is not None and bool(model.head_bias.any().item()))
                        else None
                    )
                    for c0 in range(0, tgt.shape[0], 4096):
                        c1 = min(tgt.shape[0], c0 + 4096)
                        logits_c = (h_pred[c0:c1] @ W.t()).float()
                        if b_add is not None:
                            logits_c.add_(b_add)
                        nll[c0:c1] = F.cross_entropy(logits_c, tgt[c0:c1], reduction="none")
                    b_lens = pb_lens_gpu.index_select(0, tgt).to(torch.float64)
                    nll64 = nll.to(torch.float64)

                    m_synth = valid & (cat_t == 6)
                    m_copy = valid & (cat_t == 7)
                    m_args = m_synth | m_copy
                    m_ctx = valid & ((cat_t == 0) | (cat_t == 2) | (cat_t == 3) | (cat_t == 4) | (cat_t == 5) | (cat_t == 8))

                    acc[0] += (nll64 * m_args).sum()
                    acc[1] += (b_lens * m_args).sum()
                    acc[2] += (nll64 * m_synth).sum()
                    acc[3] += (b_lens * m_synth).sum()
                    acc[4] += (nll64 * m_copy).sum()
                    acc[5] += (b_lens * m_copy).sum()
                    acc[6] += (nll64 * m_ctx).sum()
                    acc[7] += (b_lens * m_ctx).sum()

            prev_scored = hi
            if hi >= n:
                break
            lo += S

    if use_ddp and world > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    ln2 = math.log(2.0)

    def _bpb(nll_s, b_s):
        return float(nll_s / (b_s * ln2)) if b_s > 0.0 else float("nan")

    v = acc.cpu().tolist()
    return {
        "args_bpb": _bpb(v[0], v[1]),
        "synth_bpb": _bpb(v[2], v[3]),
        "copy_bpb": _bpb(v[4], v[5]),
        "ctx_bpb": _bpb(v[6], v[7]),
        "args_bytes": int(round(v[1])),
        "synth_bytes": int(round(v[3])),
        "copy_bytes": int(round(v[5])),
    }


def _reg_decay_scale(t_frac: float, start: float, end: float) -> float:
    if t_frac <= start:
        return 1.0
    if t_frac >= end:
        return 0.0
    return max(0.0, 1.0 - (t_frac - start) / max(1e-6, end - start))


def _lookup_embed_det(model: M.Inkling2Mini, ids_1d: torch.Tensor, emb_surf_owners):
    W_e = model.embed.weight.detach()
    if emb_surf_owners is None:
        return W_e.index_select(0, ids_1d)
    D_e = W_e.shape[1]
    d0, d1, d2 = D_e // 2, D_e // 4, D_e // 8
    c1, c2 = d0 + d1, d0 + d1 + d2
    return torch.cat((
        F.embedding(ids_1d, W_e[:, :d0]),
        F.embedding(emb_surf_owners[1, ids_1d], W_e[:, d0:c1]),
        F.embedding(emb_surf_owners[2, ids_1d], W_e[:, c1:c2]),
        F.embedding(emb_surf_owners[3, ids_1d], W_e[:, c2:D_e]),
    ), dim=-1)


def compute_train_args_lse0_bias(
    toks,
    cats_mmap,
    offs: np.ndarray,
    holdout_set,
    V: int,
    eos_id: int,
    mpt: float,
    args_w: float,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    doc_weights: np.ndarray | None = None,
):
    """Runtime-adaptive Jelinek-Mercer empirical `<tool_args>` + valid all-token log-marginal head bias
    normalized to exact `logsumexp(b) == 0.0`, strictly excluding holdout docs (`val_sel` + `unseen_val`)."""
    counts = np.zeros((2, V), dtype=np.float64)
    raw_totals = np.zeros(2, dtype=np.int64)
    n_docs = len(offs)
    for d in range(rank, n_docs, max(1, world)):
        if d in holdout_set:
            continue
        s0, s1 = int(offs[d, 0]), int(offs[d, 1])
        if s1 - s0 < 2:
            continue
        w_d = float(doc_weights[d]) if (doc_weights is not None and d < len(doc_weights)) else 1.0
        if w_d <= 0.0:
            continue
        dt = np.asarray(toks[s0:s1])
        dc = np.asarray(cats_mmap[s0:s1])
        tgt = dt[1:]
        cat = dc[1:]
        inp = dt[:-1]
        valid = (inp != eos_id) & (tgt != eos_id)
        m_all = valid & (cat != 9)
        if np.any(m_all):
            bc_all = np.bincount(tgt[m_all].astype(np.int64, copy=False), minlength=V)[:V]
            counts[1] += w_d * bc_all
            raw_totals[1] += int(bc_all.sum())
            m_args = valid & ((cat == 6) | (cat == 7))
            if np.any(m_args):
                bc_args = np.bincount(tgt[m_args].astype(np.int64, copy=False), minlength=V)[:V]
                counts[0] += w_d * bc_args
                raw_totals[0] += int(bc_args.sum())
    cnt_t = torch.from_numpy(counts).to(device=device, dtype=torch.float64)
    raw_t = torch.from_numpy(raw_totals).to(device=device, dtype=torch.int64)
    if use_ddp and world > 1:
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(raw_t, op=dist.ReduceOp.SUM)
    c_args = cnt_t[0]
    c_all = cnt_t[1]
    n_args_w = float(c_args.sum().item())
    n_all_w = float(c_all.sum().item())
    if n_args_w <= 0.0 and n_all_w <= 0.0:
        return torch.zeros(V, dtype=torch.float32, device=device), 0, 0
    w_a = float(min(1.0, max(0.0, float(args_w))))
    q_all = (c_all / n_all_w) if n_all_w > 0.0 else torch.full((V,), 1.0 / float(V), dtype=torch.float64, device=device)
    q_args = (c_args / n_args_w) if n_args_w > 0.0 else q_all
    q_mix = w_a * q_args + (1.0 - w_a) * q_all
    p_hb = (1.0 + float(mpt) * float(V) * q_mix) / ((1.0 + float(mpt)) * float(V))
    log_p = torch.log(p_hb.clamp(min=1e-12))
    b = log_p - torch.logsumexp(log_p, dim=0)
    return b.to(dtype=torch.float32), int(raw_t[0].item()), int(raw_t[1].item())


def train_single_member(
    m_idx: int,
    n_members: int,
    m_spec: dict,
    rem_time_share: float,
    args,
    shared: dict,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
):
    """Train, select SWA/PEMA/BEMA, calibrate (`J8` + `inv_tau`), cache CPU `bf16` fold logits, and save one member."""
    m_seed = int(m_spec["seed"])
    m_layers = int(m_spec["layers"])
    m_hidden = int(m_spec["hidden"])
    m_inter = int(m_spec["inter"])
    m_heads = int(m_spec["heads"])
    m_kv_heads = int(m_spec["kv_heads"])
    m_hd = int(m_spec["head_dim"])
    m_blk = int(m_spec["blk"])
    m_full_every = int(m_spec["full_every"])
    m_full_offset = int(m_spec["full_offset"])
    m_swa_win = int(m_spec["sliding_window_size"])
    m_rel_ext = int(m_spec["rel_extent"])
    m_name = str(m_spec["name"])

    torch.manual_seed(m_seed)
    np.random.seed(m_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(m_seed)

    ctok = shared["ctok"]
    tagger = shared["tagger"]
    toks = shared["toks"]
    cats_mmap = shared["cats_mmap"]
    offs = shared["offs"]
    V = shared["V"]
    bos_id = shared["bos_id"]
    eos_id = shared["eos_id"]
    eot_id = shared["eot_id"]
    sess_hashes = shared["sess_hashes"]
    shard_of = shared["shard_of"]
    eff_shards = shared["eff_shards"]
    holdout_set = shared["holdout_set"]
    p_inc_main = shared["p_inc_main"]
    repo_ids_main = shared["repo_ids_main"]
    p_inc_cool = shared["p_inc_cool"]
    repo_ids_cool = shared["repo_ids_cool"]
    val_sel_docs = shared["val_sel_docs"]
    fold_a_docs = shared["fold_a_docs"]
    fold_b_docs = shared["fold_b_docs"]
    unseen_val_docs = shared["unseen_val_docs"]
    seen_train_docs = shared["seen_train_docs"]
    owners_t = shared["owners_t"]
    is_owner_t = shared["is_owner_t"]
    args_bias_init = shared["args_bias_init"]
    pb_lens_gpu = shared["pb_lens_gpu"]
    w_luts = shared["w_luts"]
    phi_lut_gpu = shared["phi_lut_gpu"]
    conj_cat_lut = shared["conj_cat_lut"]
    has_conj_vocab = shared["has_conj_vocab"]
    anneal_min = shared["anneal_min"]
    est_toks_per_ep_main = shared["est_toks_per_ep_main"]
    raw_budget_s = shared["raw_budget_s"]

    extra_mgr = None
    if bool(args.extra_enable) and shared["extra_dir"] and os.path.isdir(shared["extra_dir"]):
        extra_mgr = ES.ExtraCurriculumManager(
            extra_dir=shared["extra_dir"],
            ctok=ctok,
            tagger=tagger,
            rank=rank,
            world=world,
            seed=m_seed,
            ctx_warmup=args.ctx_warmup,
            a_subsets=args.extra_a_subsets,
            b_subsets=args.extra_b_subsets,
            p_a_plateau=args.extra_p_a,
            p_b_plateau=args.extra_p_b,
            mid_start=args.extra_mid_start,
            cool_start=args.extra_cool_start,
            cool_p_a=args.extra_cool_p_a,
            b_res0_prob=args.extra_b_res0_prob,
            b_unk_prob=args.extra_b_unk_prob,
            a_r2_prob=args.extra_a_r2_prob,
            b_r2_prob=args.extra_b_r2_prob,
            hold_repos=shared["hold_repos_b"],
            train_res1_repos=shared["train_res1_repos_b"],
            train_all_repos=shared["train_all_repos_b"],
            hold_user_hashes=shared["hold_prompt_crcs"],
            train_user_hashes=shared["train_res1_prompt_crcs"],
            dup_prompt_prob=args.extra_dup_prompt_prob,
            antiloop_k=args.extra_antiloop_k,
            extra_role_gate=bool(args.extra_role_gate),
            disc_info=shared["disc_info"],
            use_modal_pace=(device.type == "cuda"),
            pass_start=args.extra_pass_start,
            pass_full=args.extra_pass_full,
            member_idx=m_idx,
            n_members=n_members,
            argdense_power=args.argdense_power,
            argdense_alpha=args.argdense_alpha,
        )
        if extra_mgr.enabled:
            extra_mgr.start()
            if rank == 0:
                print(
                    f"[m{m_idx}:extra] started member-disjoint ({m_idx + 1}/{n_members}) Post-UST+DSIR streaming | "
                    f"a={extra_mgr.a_subsets_resolved} (p={args.extra_p_a:.2f}) "
                    f"b={extra_mgr.b_subsets_resolved} (p={args.extra_p_b:.2f}) | "
                    f"pass_gate=[{args.extra_pass_start:.2f}->{args.extra_pass_full:.2f}] "
                    f"mid={args.extra_mid_start:.2f} cool={args.extra_cool_start:.2f}",
                    flush=True,
                )
        else:
            extra_mgr = None

    if args.loop_ckpt == "auto":
        init_ckpt_mode = "none" if int(args.loop_num_passes) <= 1 else "split"
    else:
        init_ckpt_mode = str(args.loop_ckpt)

    loop_s = min(int(args.loop_start), max(0, m_layers - m_blk))
    loop_e = min(max(loop_s + m_blk, int(args.loop_end)), m_layers)
    model_cfg = {
        "arch": "inkling_2_mini",
        "vocab": V,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "eot_id": eot_id,
        "hidden": m_hidden,
        "inter": m_inter,
        "layers": m_layers,
        "heads": m_heads,
        "kv_heads": m_kv_heads,
        "head_dim": m_hd,
        "sliding_window_size": m_swa_win,
        "d_rel": int(args.d_rel),
        "rel_extent": m_rel_ext,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "qk_l2_clip_threshold": 16.0,
        "rel_l2_clip_threshold": 8.0,
        "sconv_kernel_size": int(args.sconv_kernel_size),
        "sconv_init_std": 0.02,
        "n_layers_per_attn_res_block": m_blk,
        "full_attn_every": m_full_every,
        "full_attn_offset": m_full_offset,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "loop_start": loop_s,
        "loop_end": loop_e,
        "loop_num_passes": int(args.loop_num_passes),
        "loop_gate_rank": int(args.loop_gate_rank),
        "checkpoint_loop": (init_ckpt_mode != "none"),
        "loop_ckpt_mode": init_ckpt_mode,
        "use_smear": bool(args.use_smear),
        "sublayer_scale": bool(args.sublayer_scale),
        "attn_scale_init": float(args.attn_scale_init),
        "mlp_scale_init": float(args.mlp_scale_init),
        "indep_head": bool(args.indep_head),
        "emb_sqrtD": bool(args.emb_sqrtD),
        "use_pve6": bool(args.use_pve6),
        "use_lexmix_v": bool(args.use_lexmix_v),
        "lexmix_on_full": bool(args.lexmix_on_full),
        "lexmix_every": int(args.lexmix_every),
        "lexmix_gate_dim": int(args.lexmix_gate_dim),
        "lexmix_gate_bias": float(args.lexmix_gate_bias),
        "use_boundary_msar": bool(args.use_boundary_msar),
        "ar_reset_boundary": bool(args.ar_reset_boundary),
        "use_attnres_v2": bool(args.use_attnres_v2),
        "use_holo_dual": bool(args.use_holo_dual),
        "use_canond": bool(args.use_canond),
        "use_x0_mlp": bool(args.use_x0_mlp),
        "x0_mlp_init": float(args.x0_mlp_init),
        "learn_head_bias": bool(args.learn_head_bias) and bool(args.use_args_head_bias),
        "use_q_canon": bool(args.use_q_canon),
        "use_mlp_canon": bool(args.use_mlp_canon),
        "use_hydra_mem": bool(args.use_hydra_mem),
        "hydra_ngram_ns": [int(x) for x in str(args.hydra_ngram_ns).split(",") if x.strip()],
        "hydra_table_sizes": [int(x) for x in str(args.hydra_table_sizes).split(",") if x.strip()],
        "hydra_embed_dim": int(args.hydra_embed_dim),
        "hydra_canon_ids": bool(args.hydra_canon_ids),
        "use_split_band_attn": bool(args.use_split_band_attn),
        "attn_fourier": bool(shared["use_fourier_attn"]),
        "fourier_near": int(args.fourier_near),
        "fourier_freqs": int(args.fourier_freqs),
        "eps": 1e-6,
        "seq_len": int(args.seq_len),
    }

    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config.recompile_limit, "real", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config.cache_size_limit, "real", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    model = M.Inkling2Mini(model_cfg, init_weights=True, seed=m_seed).to(device)
    if use_ddp and world > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    use_in_surf = bool(args.use_dual_surface) and bool(args.use_in_surface)
    use_head_surf = bool(args.use_dual_surface) and bool(args.use_head_surface)
    emb_surf_owners = owners_t if use_in_surf else None
    head_surf_owners = owners_t if use_head_surf else None
    emb_is_owner_4v = is_owner_t if use_in_surf else None
    head_is_owner_4v = is_owner_t if use_head_surf else None
    if use_in_surf or use_head_surf:
        model.set_surface_owners(emb_surf_owners, head_surf_owners)
    if bool(args.use_hydra_mem) and bool(args.hydra_canon_ids) and owners_t is not None:
        model.set_hydra_id_map(owners_t[1])

    use_args_head_bias = bool(args.use_args_head_bias)
    learn_hb_active = (
        use_args_head_bias
        and bool(args.learn_head_bias)
        and (model.head_bias is not None)
        and bool(model.head_bias.requires_grad)
    )
    if use_args_head_bias and args_bias_init is not None:
        model.set_head_bias(args_bias_init)

    pcounts = model.param_counts()
    n_params = int(pcounts["total_params"])
    layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
    if rank == 0:
        full_idxs = [i for i, blk in enumerate(model.layers) if not blk.is_sliding]
        print(
            f"[m{m_idx}:model] {m_name} ({m_idx + 1}/{n_members}) {m_layers}L x {m_hidden}D (inter={m_inter}, "
            f"{m_heads}Q/{m_kv_heads}KV, W={m_swa_win}) V={V} total={n_params / 1e6:.2f}M "
            f"non_emb={pcounts['non_embed_params'] / 1e6:.2f}M full={full_idxs} blk={m_blk} "
            f"holo={bool(args.use_holo_dual)} canond={bool(args.use_canond)} x0_mlp={bool(args.use_x0_mlp)} "
            f"ar_reset={bool(args.ar_reset_boundary)} emb_sqrtD={bool(args.emb_sqrtD)} fourier={model_cfg['attn_fourier']}",
            flush=True,
        )

    opt = OZ.ShardedInklingMuonH(
        model, rank=rank, world=world,
        momentum=0.95, beta1=0.90, beta2=0.98, muon_beta2=0.95,
        horizon_b2=bool(args.horizon_b2),
        eps=1e-20, max_grad_norm=1.0, mom_warm_steps=150,
        emb_wd=float(args.emb_wd),
        cooldown_b2=float(args.cooldown_b2),
        cooldown_muon_b2=float(args.cooldown_muon_b2),
        head_row_eq=float(args.head_row_eq),
        canon_lr_scale=float(args.canon_lr_scale),
        head_bias_lr_scale=float(args.head_bias_lr_scale),
    )
    if emb_is_owner_4v is not None or head_is_owner_4v is not None:
        opt.set_surface_owner_masks(emb_is_owner_4v, head_is_owner_4v)
    opt.sync_fp32_to_model()

    use_mtp = (args.mtp2_weight > 0.0) or (args.mtp3_weight > 0.0)
    mtp_mod = None
    mtp_params = []
    mtp_flat_buf = None
    mtp_flat_views = []
    mtp_opt = None
    if use_mtp:
        mtp_mod = DU.ToolCallMTPAdapter(m_hidden, eps=1e-6).to(device)
        mtp_mod.init_weights(m_seed + 777)
        if use_ddp and world > 1:
            for p in mtp_mod.parameters():
                dist.broadcast(p.data, src=0)
        mtp_params = list(mtp_mod.parameters())
        tot_mtp = sum(p.numel() for p in mtp_params)
        mtp_flat_buf = torch.zeros(tot_mtp, dtype=torch.float32, device=device)
        off_m = 0
        for p in mtp_params:
            n_p = p.numel()
            mtp_flat_views.append(mtp_flat_buf[off_m : off_m + n_p].view_as(p))
            off_m += n_p
        mtp_opt = torch.optim.AdamW(mtp_params, lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)

    # Exact width-calibrated MuonH LR scale (`1/sqrt(D)`: `0.8165x` at D=1536 vs D=1024; zero double-scaling)
    base_scale = math.sqrt(512.0 / float(m_hidden)) * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    adam_lr_ratio = float(args.adam_lr_ratio)

    ce_chunk = int(args.ce_chunk)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk, vocab=V, hidden=m_hidden, device=device, world=world, alloc_wgrad=True
    )
    mtp_cap = int(args.mtp_cap)
    mtp_ws = (
        CK.DenseBF16CEWorkspace(
            chunk=max(256, mtp_cap), vocab=V, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
        )
        if use_mtp
        else None
    )
    mtp_zero_amask = torch.zeros(max(1, mtp_cap), dtype=torch.float32, device=device)
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)

    w_dead_lut, w_ctx_lut, w_sys_lut, w_src_lut, w_synth_lut, w_copy_lut, mtp_cat_lut = w_luts

    force_one = (args.sampler_mode == "sr37")
    resampler_main = DU.GoldenEpochResampler(
        p_inc_main, repo_ids_main, holdout_set, seed=m_seed, force_one_per_repo=force_one
    )
    resampler_cool = DU.GoldenEpochResampler(
        p_inc_cool, repo_ids_cool, holdout_set, seed=m_seed + 50000, force_one_per_repo=force_one
    )
    epoch_cache_main = {}
    epoch_cache_cool = {}

    def pack_main(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_main, sess_hashes,
            one_win_per_sess=bool(args.main_one_win),
            ctx_warmup=args.ctx_warmup,
            epoch=ep,
            layer_windows=layer_windows,
            window_jitter=bool(args.main_window_jitter),
            cats_mmap=cats_mmap if bool(args.main_one_win) else None,
            argdense_power=float(args.argdense_power) if bool(args.main_one_win) else 0.0,
            argdense_alpha=float(args.argdense_alpha),
        )

    def pack_cool(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
            one_win_per_sess=bool(args.cool_one_win),
            ctx_warmup=args.ctx_warmup,
            epoch=ep,
            layer_windows=layer_windows,
            window_jitter=False,
            cats_mmap=cats_mmap if bool(args.cool_one_win) else None,
            argdense_power=float(args.argdense_power) if bool(args.cool_one_win) else 0.0,
            argdense_alpha=float(args.argdense_alpha),
        )

    base_B = max(world, int(args.batch))
    base_T = int(args.seq_len)
    s3_gacc = max(1, int(args.stage3_grad_accum)) if bool(args.stage3_double) else 1
    if bool(args.prog_3stage) and base_T >= 8192:
        if bool(args.stage3_double):
            s3_B = base_B if s3_gacc >= 2 else (base_B * 2)
            s3_acc = 2 if s3_gacc >= 2 else 1
            s3_mult = 2.0
        else:
            s3_B, s3_acc, s3_mult = base_B, 1, 1.0
        stages = [
            (base_T // 4, base_B * 4, 1, 1.0),
            (base_T // 2, base_B * 2, 1, 1.0),
            (base_T, s3_B, s3_acc, s3_mult),
        ]
    else:
        g_only = max(1, int(args.stage3_grad_accum)) if (bool(args.stage3_double) and not bool(args.prog_3stage)) else 1
        stages = [(base_T, base_B, g_only, float(g_only))]

    cur_stage = 0
    in_cool_phase = False
    cur_T, cur_B, cur_grad_accum, cur_batch_mult = stages[cur_stage]

    def make_loader(T_req, B_req, cool: bool, start_ep=0, start_frac=0.0):
        use_extra = extra_mgr if (extra_mgr is not None and (not cool or args.extra_cool_p_a > 0.0)) else None
        return DU.StageLoader(
            toks, cats_mmap, T_req, B_req, rank, world,
            data_seed=m_seed + (9000 if cool else 0),
            bos_id=bos_id, eos_id=eos_id,
            work_match_block=args.work_match_block,
            epoch_cache=epoch_cache_cool if cool else epoch_cache_main,
            pack_fn=pack_cool if cool else pack_main,
            start_ep=start_ep, start_frac=start_frac, autostart=True,
            extra_mgr=use_extra,
        )

    loader = make_loader(cur_T, cur_B, cool=False)
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else max(0.25, float(anneal_min))
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

    def compute_aux_schedules(t_frac: float, af_cur: float, pass_est: float):
        if t_frac <= args.anneal_start:
            af_dead, af_src = 1.0, 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
        p_cal = min(1.0, max(0.0, (t_frac - 0.72) / 0.20))
        w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
        w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
        w_sys_cur = float(args.w_sys_pass2) if (bool(args.ibd_mask) and pass_est >= 1.0) else float(args.w_sys)
        stg12_scale = max(0.0, 1.0 - max(0.0, (t_frac - 0.65) / 0.25))
        beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
        lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
        lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
        return af_dead, af_src, w6_cur, w7_cur, w_sys_cur, beta_conj_cur, lam2_cur, lam3_cur

    def run_step(
        micro_batches, lr_cur: float, adam_lr_cur: float, af_cur: float,
        mom_cd_cur: float, b2_cd_cur: float, t_frac_cur: float, batch_mult: float, pass_est: float,
    ):
        if not isinstance(micro_batches, list):
            micro_batches = [micro_batches]
        n_micro = len(micro_batches)
        inv_micro = 1.0 / float(n_micro)

        af_dead, af_src, w6_cur, w7_cur, w_sys_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(
            t_frac_cur, af_cur, pass_est
        )
        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + (w_sys_cur * af_cur) * w_sys_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        reg_sc = _reg_decay_scale(t_frac_cur, args.reg_anneal_start, args.reg_anneal_end)
        nef_cur = float(args.neftune_eta) * reg_sc
        tdrop_cur = float(args.noncopy_tok_drop) * reg_sc
        edrop_cur = float(args.emb_drop) * reg_sc
        hdrop_cur = float(args.head_drop) * reg_sc
        mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)

        prep = []
        w_tot_sum_acc = torch.zeros((), dtype=torch.float32, device=device)
        w2_sum_acc = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum_acc = torch.zeros((), dtype=torch.float32, device=device)

        for batch_tuple in micro_batches:
            ids, cu, mx, _, _, tgt, cat_tgt, valid, cat_in, _ = batch_tuple
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 16) | (cat_tgt == 17)).to(torch.float32) * vf

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            idx2 = idx3 = w2_sel = w3_sel = None
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap, N_loc - 1)
                    if bool(args.unbiased_mtp):
                        _, idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand), k=k2, largest=True, sorted=False)
                        w2_sel = w2_cand.index_select(0, idx2)
                    else:
                        w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum_acc = w2_sum_acc + w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    if bool(args.unbiased_mtp):
                        _, idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand), k=k3, largest=True, sorted=False)
                        w3_sel = w3_cand.index_select(0, idx3)
                    else:
                        w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum_acc = w3_sum_acc + w3_sel.sum()

            tok_drop_mask = None
            if tdrop_cur > 0.0:
                tok_drop_mask = (
                    (cat_in == 0) | (cat_in == 2) | (cat_in == 3) | (cat_in == 4) | (cat_in == 9)
                )

            w_tot_sum_acc = w_tot_sum_acc + w_tot.sum()
            prep.append((ids, cu, mx, tgt, w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel, tok_drop_mask))

        w_stats = torch.stack([w_tot_sum_acc * inv_micro, w2_sum_acc * inv_micro, w3_sum_acc * inv_micro])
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

        loss_main_sum = torch.zeros((), dtype=torch.float32, device=device)
        anll_sum = torch.zeros((), dtype=torch.float32, device=device)
        acnt_sum = torch.zeros((), dtype=torch.float32, device=device)

        hb_det = (
            model.head_bias.detach()
            if (use_args_head_bias and model.head_bias is not None and model.head_bias.numel() == V)
            else None
        )
        hb_grad_arg = model.head_bias.grad if (learn_hb_active and hb_det is not None) else None

        for m_i, (ids, cu, mx, tgt, w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel, tok_drop_mask) in enumerate(prep):
            h = model.hidden(
                ids, cu, mx,
                neftune_eta=nef_cur,
                tok_drop_p=tdrop_cur,
                tok_drop_mask=tok_drop_mask,
                emb_drop_p=edrop_cur,
            )
            h_ce = F.dropout(h, p=hdrop_cur, training=True) if hdrop_cur > 0.0 else h

            loss_main_m = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], (w_work if m_i == 0 else None), 1.0 * inv_micro,
                ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, float(args.z_loss_coeff), None, head_surf_owners,
                inv_micro, (m_i > 0), (m_i == n_micro - 1), hb_det, hb_grad_arg,
                float(args.ls_nonargs),
            )
            loss_main_sum = loss_main_sum + loss_main_m.detach()
            anll_sum = anll_sum + args_stats_out[0]
            acnt_sum = acnt_sum + args_stats_out[1]

            total_loss_m = loss_main_m
            if mtp_active:
                W_det = (
                    ce_ws.W_surf_buf.detach()
                    if (head_surf_owners is not None and ce_ws.W_surf_buf is not None)
                    else opt.head_act.detach()
                )
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = _lookup_embed_det(model, tgt.index_select(0, idx2), emb_surf_owners)
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0, None, None,
                        inv_micro, False, False, hb_det, None,
                    )
                    total_loss_m = total_loss_m + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = _lookup_embed_det(model, tgt.index_select(0, idx3), emb_surf_owners)
                    e2_3 = _lookup_embed_det(model, tgt.index_select(0, idx3 + 1), emb_surf_owners)
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0, None, None,
                        inv_micro, False, False, hb_det, None,
                    )
                    total_loss_m = total_loss_m + lam3_cur * loss3

            total_loss_m.backward()

        args_stats_out[0] = anll_sum
        args_stats_out[1] = acnt_sum

        mtp_work = None
        if mtp_active and use_ddp and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        opt.step(
            lr=lr_cur, adam_lr=adam_lr_cur,
            gW_full_or_pad=ce_ws.gW_fp32_pad,
            head_works_list=head_works,
            mom_cd_frac=mom_cd_cur,
            batch_mult=batch_mult,
            b2_cd_frac=b2_cd_cur,
        )

        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            for pg in mtp_opt.param_groups:
                pg["lr"] = max(1e-5, adam_lr_cur * 1.5)
            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
            mtp_opt.step()

        return loss_main_sum

    # ------------------------------------------------------------------ Unclocked Compile Warmup + N1/N3 Preflight Probe
    t_warm0 = time.perf_counter()
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

    fast_32k_mode = init_ckpt_mode
    stage3_64k_mode = "split" if init_ckpt_mode in ("auto", "split", "none") else init_ckpt_mode
    first_micro_batches = [loader.next(device) for _ in range(cur_grad_accum)]
    run_probe = (device.type == "cuda") or (os.environ.get("NANOTB_TEST_PROBE", "0") == "1")
    if run_probe:
        # N1 Guard: run warmup_compiled_helpers() on both CUDA and CPU (`NANOTB_TEST_PROBE=1`) smokes
        opt.warmup_compiled_helpers()

        def _make_probe_batch(n_loc: int, t_doc: int):
            # N3 Guard: uneven multi-document `cu_seqlens` across every preflight probe shape
            n_loc = max(8, int(n_loc))
            raw_cuts = [0, max(2, int(0.27 * n_loc)), max(4, int(0.68 * n_loc)), n_loc]
            if int(t_doc) < n_loc:
                t_step = max(2, int(t_doc))
                for c_pt in range(t_step, n_loc, t_step):
                    raw_cuts.append(c_pt)
            starts = sorted(set(min(n_loc, max(0, x)) for x in raw_cuts))
            if starts[0] != 0:
                starts.insert(0, 0)
            if starts[-1] != n_loc:
                starts.append(n_loc)
            clean_starts = [0]
            for x in starts[1:]:
                if x - clean_starts[-1] >= 2:
                    clean_starts.append(x)
            if clean_starts[-1] != n_loc:
                if n_loc - clean_starts[-1] >= 2:
                    clean_starts.append(n_loc)
                else:
                    clean_starts[-1] = n_loc
            p_ids = torch.randint(0, max(16, V - 32), (n_loc,), dtype=torch.int64, device=device)
            p_cu = torch.tensor(clean_starts, dtype=torch.int32, device=device)
            p_mx = int(max(b - a for a, b in zip(clean_starts[:-1], clean_starts[1:])))
            p_tgt = torch.randint(0, max(16, V - 32), (n_loc,), dtype=torch.int64, device=device)
            p_cat = torch.full((n_loc,), 6, dtype=torch.uint8, device=device)
            p_cat[::2] = 2
            p_val = torch.ones((n_loc,), dtype=torch.bool, device=device)
            p_cat_in = p_cat.clone()
            return (p_ids, p_cu, p_mx, None, None, p_tgt, p_cat, p_val, p_cat_in, None)

        # N3 Guard: ALWAYS exercise real packed multi-doc `first_micro_batches[0]` in preflight
        model.loop_ckpt_mode = init_ckpt_mode
        run_step([first_micro_batches[0]], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()

        base_nloc = max(8, (max(world, int(args.batch)) // max(1, world)) * int(args.seq_len))
        probe_b32 = _make_probe_batch(base_nloc, int(args.seq_len))
        if args.loop_ckpt == "auto" and base_nloc <= 32768:
            probe_ok = 1
            peak_gib = 0.0
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            model.loop_ckpt_mode = "none"
            try:
                run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                    if peak_gib > 62.0:
                        probe_ok = 0
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device.type == "cuda":
                    probe_ok = 0
                    opt.zero_grads()
                    torch.cuda.empty_cache()
                else:
                    raise
            probe_t = torch.tensor([float(1 - probe_ok), peak_gib], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(probe_t, op=dist.ReduceOp.MAX)
            if probe_t[0].item() < 0.5:
                fast_32k_mode = "none"
                if rank == 0:
                    print(f"[m{m_idx}:ckpt_probe] N_loc={base_nloc} 'none' fits cleanly: max_peak={probe_t[1].item():.2f} GiB", flush=True)
            else:
                fast_32k_mode = "split"
                model.loop_ckpt_mode = "split"
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if rank == 0:
                    print(f"[m{m_idx}:ckpt_probe] N_loc={base_nloc} fallback 'split' (probe peak={probe_t[1].item():.2f} GiB)", flush=True)
        else:
            model.loop_ckpt_mode = fast_32k_mode
            run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
        del probe_b32

        max_stage_nloc = max((b_s * t_s // max(1, world)) for t_s, b_s, _, _ in stages)
        if max_stage_nloc > base_nloc:
            probe_b64 = _make_probe_batch(max_stage_nloc, int(args.seq_len))
            s3_none_ok = False
            if args.loop_ckpt == "auto" and int(args.loop_num_passes) <= 1 and fast_32k_mode == "none":
                s3n_ok = 1
                s3n_peak = 0.0
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                model.loop_ckpt_mode = "none"
                try:
                    run_step([probe_b64], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        s3n_peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if s3n_peak > 60.0:
                            s3n_ok = 0
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and device.type == "cuda":
                        s3n_ok = 0
                        opt.zero_grads()
                        torch.cuda.empty_cache()
                    else:
                        raise
                s3n_t = torch.tensor([float(1 - s3n_ok), s3n_peak], dtype=torch.float32, device=device)
                if use_ddp and world > 1:
                    dist.all_reduce(s3n_t, op=dist.ReduceOp.MAX)
                if s3n_t[0].item() < 0.5:
                    stage3_64k_mode = "none"
                    s3_none_ok = True
                    if rank == 0:
                        print(f"[m{m_idx}:ckpt_probe] Stage-3 N_loc={max_stage_nloc} 'none' fits: max_peak={s3n_t[1].item():.2f} GiB", flush=True)
            if not s3_none_ok:
                s3_ok = 1
                s3_peak = 0.0
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                model.loop_ckpt_mode = "split" if init_ckpt_mode != "full" else "full"
                try:
                    run_step([probe_b64], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        s3_peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if s3_peak > 70.0 and model.loop_ckpt_mode == "split":
                            s3_ok = 0
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and model.loop_ckpt_mode == "split" and device.type == "cuda":
                        s3_ok = 0
                        opt.zero_grads()
                        torch.cuda.empty_cache()
                    else:
                        raise
                s3_t = torch.tensor([float(1 - s3_ok), s3_peak], dtype=torch.float32, device=device)
                if use_ddp and world > 1:
                    dist.all_reduce(s3_t, op=dist.ReduceOp.MAX)
                if s3_t[0].item() < 0.5:
                    stage3_64k_mode = "split" if init_ckpt_mode != "full" else "full"
                else:
                    stage3_64k_mode = "full"
                    model.loop_ckpt_mode = "full"
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    run_step([probe_b64], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
            del probe_b64
            model.loop_ckpt_mode = fast_32k_mode

        model.load_state_dict(init_sd)
        opt.reset_from_model()
        opt.zero_grads()
        if use_mtp:
            mtp_mod.load_state_dict(init_mtp_sd)
            mtp_opt = torch.optim.AdamW(mtp_params, lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)
            mtp_flat_buf.zero_()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    del init_sd, init_mtp_sd
    if use_ddp:
        dist.barrier()
    warmup_s = time.perf_counter() - t_warm0

    # ------------------------------------------------------------------ Member Clock & Wall-Clock Budget Allocation (N1 Guard: 1.0s floor)
    frac_of_rem = float(m_spec["time_frac"]) / max(1e-6, float(rem_time_share))
    frac_of_rem = min(1.0, max(0.05, frac_of_rem))
    rem_warmups = max(0, n_members - 1 - m_idx)
    total_post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
    rem_post_res = total_post_res * (float(n_members - m_idx) / float(max(1, n_members)))

    sync_tw = torch.zeros(2, dtype=torch.float32, device=device)
    if rank == 0:
        sync_tw[0] = float(clock.total())
        sync_tw[1] = float(time.perf_counter() - _T_WALL0)
    if use_ddp and world > 1:
        dist.broadcast(sync_tw, src=0)
    clock_base_s = float(sync_tw[0].item())
    wall_so_far = float(sync_tw[1].item())

    est_future_warm_s = rem_warmups * min(90.0, warmup_s) if (args.target_train_wall > 30.0 and args.max_steps == 0) else 0.0
    cands_rem_s = []
    if math.isfinite(raw_budget_s) and raw_budget_s > 0.0:
        cands_rem_s.append(max(1.0, raw_budget_s - clock_base_s - rem_post_res))
    if args.target_train_wall > 0.0 and args.max_steps == 0:
        cands_rem_s.append(max(1.0, float(args.target_train_wall) - wall_so_far - rem_post_res - est_future_warm_s))
    if not cands_rem_s:
        cands_rem_s.append(max(1.0, 3600.0 - clock_base_s - rem_post_res))
    member_budget_s = max(1.0, frac_of_rem * min(cands_rem_s))
    member_wall_deadline = wall_so_far + member_budget_s

    if rank == 0:
        print(
            f"[m{m_idx}:clock] warmup={warmup_s:.1f}s wall_so_far={wall_so_far:.1f}s clock_base={clock_base_s:.1f}s "
            f"frac_rem={frac_of_rem:.3f} rem_post={rem_post_res:.1f}s member_budget={member_budget_s:.1f}s "
            f"ckpt_32k={fast_32k_mode}",
            flush=True,
        )

    gap_eval_fracs = sorted(float(x) for x in args.gap_eval_fracs.split(",") if x.strip())
    next_gap_idx = 0
    gap_curve = []

    step = 0
    stage_steps = 0
    total_tokens = 0
    prim_toks_prev = 0
    last_sync_prim_toks = 0.0
    elapsed_s = 0.0
    avg_dt = 0.35 if int(args.loop_num_passes) <= 1 else 0.45
    last_sync_step = 0
    last_sync_tot = 0.0
    ctrl_t = torch.zeros(2, dtype=torch.float32, device=device)
    bema_anchored = False
    milestone_1h_done = False
    milestone_1h_rec = None
    t_loop0 = time.perf_counter()

    while True:
        step += 1
        stage_steps += 1
        total_tokens += cur_B * cur_T * cur_grad_accum
        if step == 1:
            micro_cur = first_micro_batches
            first_micro_batches = None
        else:
            micro_cur = [loader.next(device) for _ in range(cur_grad_accum)]

        model.loop_ckpt_mode = fast_32k_mode if ((cur_B * cur_T // max(1, world)) <= 32768) else stage3_64k_mode

        clock.start()

        if args.max_steps > 0:
            t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
        else:
            est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
            t_frac_sched = min(1.0, est_tot / max(1.0, member_budget_s))

        lr_cur, af_cur, mom_cd_cur, b2_cd_cur = DU.clock_wsd_schedule(
            step=step,
            t_frac=t_frac_sched,
            peak_lr=peak_lr,
            warmup_steps=args.warmup_steps,
            wsd_decay=args.wsd_decay,
            min_lr_frac=args.min_lr_frac,
            anneal_start=args.anneal_start,
            anneal_min=anneal_min,
            mom_cooldown=bool(args.mom_cooldown),
            batch_mult=cur_batch_mult,
            stage_steps=stage_steps,
            crit_batch_exp=args.crit_batch_exp,
            sde_ramp_steps=args.sde_ramp_steps,
            decay_shape=args.decay_shape,
        )
        adam_lr_cur = lr_cur * adam_lr_ratio
        if extra_mgr is not None:
            pa_est, pb_est = extra_mgr.mix_probs(t_frac_sched)
            prim_share_est = max(0.0, 1.0 - pa_est - pb_est)
            prim_toks_est = last_sync_prim_toks + max(0, step - last_sync_step) * (cur_B * cur_T * cur_grad_accum) * prim_share_est
            pass_est = prim_toks_est / float(est_toks_per_ep_main)
            extra_mgr.set_t_frac(t_frac_sched, pass_est=pass_est)
        else:
            pass_est = float(total_tokens) / float(est_toks_per_ep_main)

        loss_v = run_step(
            micro_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur,
            t_frac_sched, cur_batch_mult, pass_est,
        )

        if bool(args.use_swa) and (not bema_anchored) and t_frac_sched >= args.swa_mid_start:
            opt.capture_bema_anchor()
            bema_anchored = True

        if bool(args.use_swa) and (step % max(1, int(args.swa_every)) == 0):
            if t_frac_sched >= args.swa_wide_start:
                opt.update_swa("wide")
            if t_frac_sched >= args.swa_mid_start:
                opt.update_swa("mid")
            if t_frac_sched >= args.swa_tight_start:
                opt.update_swa("tight")
        if bool(args.pema_enable) and lr_cur > 0.0 and (step % max(1, int(args.pema_every)) == 0):
            if t_frac_sched >= float(args.pema_start):
                opt.update_pema(t_frac_sched, gamma=float(args.pema_gamma), bank="pema", t_origin=float(args.pema_start))
            if t_frac_sched >= float(args.pema2_start):
                opt.update_pema(t_frac_sched, gamma=float(args.pema2_gamma), bank="pema2", t_origin=float(args.pema2_start))
            if t_frac_sched >= float(args.pema3_start):
                opt.update_pema(t_frac_sched, gamma=float(args.pema3_gamma), bank="pema3", t_origin=float(args.pema3_start))

        go = clock.stop()

        need_sync = (step <= 5) or (step % 10 == 0) or (args.max_steps > 0 and step >= args.max_steps)
        if need_sync:
            if rank == 0:
                ctrl_t[0] = max(0.0, float(clock.total()) - clock_base_s)
                ctrl_t[1] = float(prim_toks_prev + loader.prim_bins_consumed * cur_T * world)
            if use_ddp and world > 1:
                dist.broadcast(ctrl_t, src=0)
            elapsed_s = float(ctrl_t[0].item())
            last_sync_prim_toks = float(ctrl_t[1].item())
            if step > last_sync_step:
                dt_win = (elapsed_s - last_sync_tot) / float(step - last_sync_step)
                if dt_win > 0.0:
                    avg_dt = 0.6 * avg_dt + 0.4 * dt_win
            last_sync_step = step
            last_sync_tot = elapsed_s

        t_frac_now = (
            float(step) / float(max(1, args.max_steps))
            if args.max_steps > 0
            else min(1.0, elapsed_s / max(1.0, member_budget_s))
        )

        want_stage = cur_stage
        if len(stages) == 3:
            if t_frac_now >= args.stage2_end:
                want_stage = 2
            elif t_frac_now >= args.stage1_end:
                want_stage = 1
        want_cool = bool(args.two_phase_curr) and (t_frac_now >= args.cool_phase_start) and (want_stage == len(stages) - 1)

        if (want_stage != cur_stage) or (want_cool != in_cool_phase):
            prim_toks_prev += int(loader.prim_bins_consumed) * cur_T * world
            ep_cur, frac_cur = loader.cursor_state(stage_steps * cur_grad_accum)
            loader.stop()
            cur_stage = want_stage
            in_cool_phase = want_cool
            cur_T, cur_B, cur_grad_accum, cur_batch_mult = stages[cur_stage]
            stage_steps = 0
            loader = make_loader(
                cur_T, cur_B, cool=in_cool_phase,
                start_ep=0 if in_cool_phase else ep_cur,
                start_frac=0.0 if in_cool_phase else frac_cur,
            )
            if rank == 0:
                print(
                    f"[m{m_idx}:curr] step={step} tf={t_frac_now:.3f} stage={cur_stage} cool={in_cool_phase} "
                    f"B={cur_B}x{cur_grad_accum} T={cur_T} passes={pass_est:.2f}",
                    flush=True,
                )

        if (
            m_idx == 0
            and float(args.milestone_1h_s) > 0.0
            and (not milestone_1h_done)
            and need_sync
            and elapsed_s >= float(args.milestone_1h_s)
            and len(val_sel_docs) > 0
            and args.max_steps == 0
        ):
            milestone_1h_done = True
            opt.sync_fp32_to_model()
            m1h = eval_static_docs_bpb(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            milestone_1h_rec = {
                "step": int(step),
                "clock_s": round(elapsed_s, 2),
                "tf": round(t_frac_now, 4),
                "tokens": int(total_tokens),
                "prim_passes": round(last_sync_prim_toks / float(est_toks_per_ep_main), 3),
                "val_sel_args_bpb": round(m1h["args_bpb"], 6),
                "val_sel_synth_bpb": round(m1h["synth_bpb"], 6),
                "val_sel_copy_bpb": round(m1h["copy_bpb"], 6),
                "val_sel_ctx_bpb": round(m1h["ctx_bpb"], 6),
            }
            if rank == 0:
                print(
                    f"[m{m_idx}:milestone_1h] step={step} clock={elapsed_s:.1f}s tf={t_frac_now:.3f} "
                    f"val_sel_args_bpb={m1h['args_bpb']:.5f} (synth={m1h['synth_bpb']:.5f} copy={m1h['copy_bpb']:.5f})",
                    flush=True,
                )

        is_eq_step = bool(args.eq_step_eval) and (step in (3349, 4959)) and (len(unseen_val_docs) > 0)
        is_frac_gap = (
            next_gap_idx < len(gap_eval_fracs)
            and t_frac_now >= gap_eval_fracs[next_gap_idx]
            and len(unseen_val_docs) > 0
            and len(seen_train_docs) > 0
            and (args.max_steps == 0 or args.max_steps >= 8)
        )
        if is_eq_step or is_frac_gap:
            target_f = gap_eval_fracs[next_gap_idx] if is_frac_gap else round(t_frac_now, 4)
            if is_frac_gap:
                next_gap_idx += 1
            opt.sync_fp32_to_model()
            m_unseen = eval_static_docs_bpb(
                model, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            m_seen = (
                eval_static_docs_bpb(
                    model, seen_train_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
                )
                if len(seen_train_docs) > 0
                else {"args_bpb": float("nan")}
            )
            gap_v = m_unseen["args_bpb"] - m_seen["args_bpb"]
            gap_curve.append({
                "step": step,
                "tf": round(t_frac_now, 4),
                "target_tf": target_f,
                "tokens": int(total_tokens),
                "passes": round(pass_est, 3),
                "seen_args_bpb": round(m_seen["args_bpb"], 6) if math.isfinite(m_seen["args_bpb"]) else None,
                "unseen_args_bpb": round(m_unseen["args_bpb"], 6),
                "gap": round(gap_v, 6) if math.isfinite(gap_v) else None,
            })

        if rank == 0 and (step == 1 or step % args.log_every == 0):
            a_sum = float(args_stats_out[0].item())
            a_cnt = max(1e-6, float(args_stats_out[1].item()))
            tps = total_tokens / max(1e-3, time.perf_counter() - t_loop0)
            extra_tag = ""
            if extra_mgr is not None:
                es = extra_mgr.stats()
                extra_tag = f" mix={es['share_train']:.2f}/{es['share_a']:.2f}/{es['share_b']:.2f}"
            print(
                f"[m{m_idx}:step {step:5d}] tf={t_frac_now:.3f} B={cur_B}x{cur_grad_accum} T={cur_T} cool={int(in_cool_phase)} "
                f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M dt={avg_dt:.3f}s m_clock={elapsed_s:.1f}s",
                flush=True,
            )

        stop_flag = False
        if args.max_steps > 0:
            stop_flag = step >= args.max_steps
        else:
            wall_now = time.perf_counter() - _T_WALL0
            wall_hit = (args.target_train_wall > 0.0) and (
                (wall_now >= member_wall_deadline)
                or (wall_now >= max(1.0, float(args.target_train_wall) - rem_post_res))
            )
            stop_flag = (not go) or (elapsed_s >= member_budget_s) or (rank == 0 and wall_hit)
        sf_t = torch.tensor([1 if stop_flag else 0], dtype=torch.int32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(sf_t, src=0)
        if int(sf_t.item()) != 0:
            break

    prim_toks_final = prim_toks_prev + int(loader.prim_bins_consumed) * cur_T * world
    loader.stop()
    extra_stats = extra_mgr.stats() if extra_mgr is not None else None
    if extra_mgr is not None:
        extra_mgr.stop()
        if rank == 0:
            print(f"[m{m_idx}:extra] final rank-0 stats: {extra_stats}", flush=True)

    # ------------------------------------------------------------------ Post-Hoc SWA/PEMA/BEMA + J8 + inv_tau + Fold-Logit Cache
    swa_clocked = not clock.init().done
    if swa_clocked:
        clock.start()
    opt.sync_fp32_to_model()
    swa_results = {}
    best_name = "final"
    best_cfg = (None, False, 0.0)
    best_val_sel = float("inf")

    if len(val_sel_docs) > 0:
        cand_list = [("final", None, False, 0.0)]
        if bool(args.use_swa) or bool(args.pema_enable):
            if bool(args.pema_enable) and opt.swa_count("pema") >= 2:
                cand_list.append(("pema_sph", "pema", True, 0.0))
                cand_list.append(("pema_85_fin_15_sph", [("pema", 0.85), (None, 0.15)], True, 0.0))
            if bool(args.pema_enable) and opt.swa_count("pema2") >= 2:
                cand_list.append(("pema2_sph", "pema2", True, 0.0))
                cand_list.append(("pema2_85_fin_15_sph", [("pema2", 0.85), (None, 0.15)], True, 0.0))
            if bool(args.pema_enable) and opt.swa_count("pema3") >= 2:
                cand_list.append(("pema3_sph", "pema3", True, 0.0))
                cand_list.append(("pema3_85_fin_15_sph", [("pema3", 0.85), (None, 0.15)], True, 0.0))
                if opt.swa_count("pema") >= 2:
                    cand_list.append(("pema_50_pema3_50_sph", [("pema", 0.50), ("pema3", 0.50)], True, 0.0))
            if bool(args.use_swa):
                for bk in ("wide", "mid", "tight"):
                    if opt.swa_count(bk) >= 2:
                        cand_list.append((f"swa_{bk}_sph", bk, True, 0.0))
                if opt.swa_count("wide") >= 2 and opt.swa_count("tight") >= 2:
                    cand_list.append(("tilt_25_60_15_sph", [("wide", 0.25), ("tight", 0.60), (None, 0.15)], True, 0.0))
                if bool(args.pema_enable) and opt.swa_count("pema") >= 2 and opt.swa_count("tight") >= 2:
                    cand_list.append(("pema_50_tight_50_sph", [("pema", 0.50), ("tight", 0.50)], True, 0.0))
                if bema_anchored and opt.swa_count("mid") >= 2:
                    cand_list.append(("bema_mid_025", "mid", True, 0.25))

        for name, bk, sph, bema_a in cand_list:
            if bk is None:
                opt.restore_final_to_model()
            elif isinstance(bk, list):
                opt.sync_swa_blend_to_model(bk, sphere_reproject=sph)
            else:
                opt.sync_swa_to_model(bank=bk, sphere_reproject=sph, bema_alpha=bema_a)
            res = eval_static_docs_bpb(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            swa_results[name] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}
            if rank == 0:
                print(
                    f"[m{m_idx}:swa_sel] {name:18s}: val_sel_args_bpb={res['args_bpb']:.5f} "
                    f"(synth={res['synth_bpb']:.5f} copy={res['copy_bpb']:.5f})",
                    flush=True,
                )
            if math.isfinite(res["args_bpb"]) and res["args_bpb"] < best_val_sel:
                best_val_sel = res["args_bpb"]
                best_name = name
                best_cfg = (bk, sph, bema_a)

        win_bk, win_sph, win_bema = best_cfg
        if win_bk is None:
            opt.restore_final_to_model()
        elif isinstance(win_bk, list):
            opt.sync_swa_blend_to_model(win_bk, sphere_reproject=win_sph)
        else:
            opt.sync_swa_to_model(bank=win_bk, sphere_reproject=win_sph, bema_alpha=win_bema)
        if rank == 0:
            print(f"[m{m_idx}:swa_sel] WINNER={best_name} val_sel_args_bpb={best_val_sel:.5f}", flush=True)

    model.fold_surface_weights_()

    best_tau = 1.0
    head_map_stats = {}
    inv_tau_stats = {}
    z_fa_cpu = None
    z_fb_cpu = None
    y_fa_cpu = None
    y_fb_cpu = None
    bytes_fa = 0.0
    bytes_fb = 0.0

    need_folds = len(val_sel_docs) >= 2 and (
        bool(args.use_head_map_cv)
        or bool(args.use_inv_tau_cv)
        or (n_members >= 2 and bool(args.use_hybrid_pool_cv))
    )
    if need_folds and fold_a_docs is not None and fold_b_docs is not None:
        with M.uncompiled_blocks():
            H_fa, y_fa, bytes_fa = HMC.collect_fold_args_hy(
                model, fold_a_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            H_fb, y_fb, bytes_fb = HMC.collect_fold_args_hy(
                model, fold_b_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
        w_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        if bool(args.use_head_map_cv):
            W_cal = model.lm_head.weight.detach().to(w_dt).contiguous()
            beta_star, db_star, head_map_stats = HMC.calibrate_head_map_cv(
                H_fa, y_fa, H_fb, y_fb, W_cal, model.head_bias,
            )
            best_tau = 1.0 / max(1e-6, float(beta_star))
            if head_map_stats.get("cv_selected", "id") != "id":
                model.apply_static_head_map_(beta_star, db_star)
            if rank == 0:
                print(
                    f"[m{m_idx}:head_map_cv] sel={head_map_stats.get('cv_selected')} beta*={beta_star:.4f} "
                    f"db_rms={head_map_stats.get('db_rms', 0.0):.4f} oof_gain={head_map_stats.get('oof_gain_nats', 0.0):+.5f} nats",
                    flush=True,
                )
        if bool(args.use_inv_tau_cv):
            W_post = model.lm_head.weight.detach().to(w_dt).contiguous()
            it_star, inv_tau_stats = HMC.calibrate_oos_post_id_inv_tau(
                H_fa, y_fa, H_fb, y_fb, W_post, model.head_bias,
            )
            if not str(inv_tau_stats.get("cv_selected", "id")).startswith("id"):
                model.apply_static_inv_tau_(it_star)
            if rank == 0:
                print(
                    f"[m{m_idx}:inv_tau_cv] sel={inv_tau_stats.get('cv_selected')} "
                    f"range=[{inv_tau_stats.get('inv_tau_min', 1.0):.3f}, {inv_tau_stats.get('inv_tau_max', 1.0):.3f}] "
                    f"oof_gain={inv_tau_stats.get('oof_gain_nats', 0.0):+.5f} nats",
                    flush=True,
                )
        if n_members >= 2 and bool(args.use_hybrid_pool_cv):
            W_eff = model.lm_head.weight.detach().to(w_dt).contiguous()
            z_fa_cpu = HMC.compute_fold_logits_cpu(H_fa, W_eff, model.head_bias)
            z_fb_cpu = HMC.compute_fold_logits_cpu(H_fb, W_eff, model.head_bias)
            y_fa_cpu = y_fa.detach().cpu()
            y_fb_cpu = y_fb.detach().cpu()
        del H_fa, y_fa, H_fb, y_fb

    final_unseen = {}
    final_seen = {}
    final_gap = float("nan")
    if len(unseen_val_docs) > 0:
        final_unseen = eval_static_docs_bpb(
            model, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
        )
        if len(seen_train_docs) > 0:
            final_seen = eval_static_docs_bpb(
                model, seen_train_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            final_gap = final_unseen["args_bpb"] - final_seen["args_bpb"]
        if rank == 0:
            print(
                f"[m{m_idx}:unseen] winner={best_name} unseen_args_bpb={final_unseen['args_bpb']:.5f} "
                f"(synth={final_unseen['synth_bpb']:.5f} copy={final_unseen['copy_bpb']:.5f})",
                flush=True,
            )

    if swa_clocked:
        clock.stop()

    if use_ddp:
        dist.barrier()

    ckpt_filename = "model.pt" if n_members == 1 else f"member_{m_idx}.pt"

    def _save_member_pt():
        os.makedirs(args.out, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.out, ckpt_filename))
        return True

    _rank0_call_and_bcast(_save_member_pt, rank, use_ddp, label=f"save_{ckpt_filename}")

    member_rec = {
        "member_idx": m_idx,
        "name": m_name,
        "file": ckpt_filename,
        "model_cfg": model_cfg,
        "steps": int(step),
        "total_tokens": int(total_tokens),
        "prim_tokens_r0_scaled": int(prim_toks_final),
        "passes_prim_est": round(float(prim_toks_final) / float(est_toks_per_ep_main), 3),
        "passes_main_est": round(float(total_tokens) / float(est_toks_per_ep_main), 3),
        "member_clock_s": round(elapsed_s, 2),
        "n_params": int(n_params),
        "param_counts": pcounts,
        "winner_swa": best_name,
        "best_val_sel_bpb": round(best_val_sel, 6) if math.isfinite(best_val_sel) else None,
        "static_temp_folded": float(best_tau),
        "head_map_cv": head_map_stats,
        "inv_tau_cv": inv_tau_stats,
        "milestone_1h": milestone_1h_rec,
        "val_sel_results": swa_results,
        "final_seen": final_seen,
        "final_unseen": final_unseen,
        "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
        "gap_curve": gap_curve,
        "extra_stats": extra_stats,
    }

    del model, opt, ce_ws, mtp_ws, mtp_mod, mtp_opt, mtp_params, mtp_flat_buf, mtp_flat_views
    if m_idx + 1 < n_members and device.type == "cuda":
        try:
            import inkling_attn_fused as _AF_MOD
            _AF_MOD._BOUNDS_CACHE.clear()
        except Exception:
            pass
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if use_ddp:
        dist.barrier()

    return member_rec, z_fa_cpu, z_fb_cpu, y_fa_cpu, y_fb_cpu, bytes_fa, bytes_fb


@torch.no_grad()
def eval_loaded_wrapper_docs_bpb(
    wrapper,
    docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Exact pure-static sliding-window (`L=seq_len, S=seq_len//2`) BPB evaluation on `M.load()` (`_M` or `_EnsembleM`)."""
    S = max(1, seq_len // 2)
    acc = torch.zeros(6, dtype=torch.float64, device=device)
    for d_i in range(rank, len(docs), max(1, world)):
        ids_np, cats_np = docs[d_i]
        n = len(ids_np)
        if n < 2:
            continue
        lo = 0
        prev_scored = 0
        while True:
            hi = min(n, lo + seq_len)
            w_ids = ids_np[lo:hi]
            w_cats = cats_np[lo:hi]
            L = len(w_ids)
            if L >= 2:
                ids_t = torch.from_numpy(w_ids).to(device=device, dtype=torch.long).unsqueeze(0)
                with M.uncompiled_blocks():
                    logits = wrapper.logits(ids_t).squeeze(0)
                t_start = max(1, prev_scored - lo)
                if t_start < L:
                    z_pred = logits[t_start - 1 : L - 1].float()
                    tgt = ids_t.squeeze(0)[t_start:L]
                    cat_t = torch.from_numpy(w_cats[t_start:L]).to(device=device, dtype=torch.uint8)
                    inp_prev = ids_t.squeeze(0)[t_start - 1 : L - 1]
                    valid = (inp_prev != eos_id) & (tgt != eos_id)
                    nll64 = F.cross_entropy(z_pred, tgt, reduction="none").to(torch.float64)
                    b_lens = pb_lens_gpu.index_select(0, tgt).to(torch.float64)
                    m_synth = valid & (cat_t == 6)
                    m_copy = valid & (cat_t == 7)
                    m_args = m_synth | m_copy
                    acc[0] += (nll64 * m_args).sum()
                    acc[1] += (b_lens * m_args).sum()
                    acc[2] += (nll64 * m_synth).sum()
                    acc[3] += (b_lens * m_synth).sum()
                    acc[4] += (nll64 * m_copy).sum()
                    acc[5] += (b_lens * m_copy).sum()
            prev_scored = hi
            if hi >= n:
                break
            lo += S
    if use_ddp and world > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    ln2 = math.log(2.0)
    v = acc.cpu().tolist()
    return {
        "args_bpb": float(v[0] / (v[1] * ln2)) if v[1] > 0.0 else float("nan"),
        "synth_bpb": float(v[2] / (v[3] * ln2)) if v[3] > 0.0 else float("nan"),
        "copy_bpb": float(v[4] / (v[5] * ln2)) if v[5] > 0.0 else float("nan"),
        "args_bytes": int(round(v[1])),
    }


def main():
    args = parse()
    rank, world, local, device, use_ddp = _init_ddp()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    if os.environ.get("NANOTB_TEST_RANK0_FAIL", "0") == "1":
        def _boom():
            raise ValueError("Simulated rank-0 failure before broadcast")
        _rank0_call_and_bcast(_boom, rank, use_ddp, label="simulated_fail_test")

    # ------------------------------------------------------------------ 1. Load source tokens + AsyncMetadataScanner (N2 Guard)
    t_setup0 = time.perf_counter()
    train_split_dir = DU.resolve_train_split_dir(args.data)
    src_toks, src_offs = DU.load_source_tokens(train_split_dir)
    n_src_docs = len(src_offs)
    meta_scanner = None
    if rank == 0:
        meta_scanner = DU.AsyncMetadataScanner(train_split_dir, expected_n=n_src_docs, timeout_s=args.meta_timeout_s)

    _data_abs = os.path.abspath(args.data)
    src_tok_path = M.resolve_tokenizer_path(
        os.path.join(_data_abs, "tokenizer.json"),
        os.path.join(_data_abs, "tokenizer", "tokenizer.json"),
        os.path.join(os.path.dirname(_data_abs), "tokenizer", "tokenizer.json"),
        os.path.join(os.path.dirname(train_split_dir), "tokenizer", "tokenizer.json"),
    )
    src_dec = DU.SourceDecoder(src_tok_path)

    # ------------------------------------------------------------------ 2. Fit CopyTikTok (rank 0) & broadcast
    t_bpe0 = time.perf_counter()
    custom_tok_path = os.path.join(args.out, "custom_tok.json")

    def _fit_and_save_tok():
        _tok_extra_dir = ""
        if bool(args.extra_enable):
            _dr = os.path.realpath(args.data)
            _ts_real = os.path.realpath(train_split_dir)
            if args.extra_dir and os.path.isdir(args.extra_dir):
                _tok_extra_dir = args.extra_dir
            else:
                for _cand in (
                    os.path.join(train_split_dir, "extra"),
                    os.path.join(_ts_real, "extra"),
                    os.path.join(_dr, "extra"),
                    os.path.join(_dr, "train", "extra"),
                ):
                    if os.path.isdir(_cand):
                        _tok_extra_dir = _cand
                        break
        ct = DU.fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            compress_system_body=bool(args.compress_system_body),
            strip_bpe_bodies=bool(args.sys_macro_strip_bpe),
            extra_dir=_tok_extra_dir,
        )
        ct.save(custom_tok_path)
        print(
            f"[setup] CopyTikTok fitted V={ct.vocab_size} sys_bodies={len(ct.system_bodies)} in {time.perf_counter() - t_bpe0:.2f}s",
            flush=True,
        )
        return True

    _rank0_call_and_bcast(_fit_and_save_tok, rank, use_ddp, label="fit_copy_tokenizer")
    ctok = M.CopyTikTok.load(custom_tok_path)

    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    eot_id_raw = ctok.token_to_id("<|eot_id|>")
    eot_id = int(eot_id_raw) if eot_id_raw is not None else -1
    V = int(ctok.vocab_size)

    # ------------------------------------------------------------------ 3. Parallel retokenize + AtomicThink + IBD-Mask pretag
    tagger = DU.ToolArgsTokenTagger(ctok, ibd_mask=bool(args.ibd_mask))
    toks, offs, doc_indices, tmp_dir, retok_stats = DU.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    cats_mmap, pretag_s = DU.pretag_corpus_parallel(
        toks, offs, tagger, eos_id, tmp_dir, rank, world, use_ddp
    )
    if rank == 0:
        print(
            f"[setup] retok={retok_stats['retok_s']:.2f}s ({retok_stats['total_toks']:,} toks, "
            f"{retok_stats['cal_mb_s_per_rank']:.1f} MB/s/r) | pretag={pretag_s:.2f}s "
            f"(ibd_mask={bool(args.ibd_mask)})",
            flush=True,
        )

    # ------------------------------------------------------------------ 4. Join AsyncMetadataScanner + Build Disjoint Splits & Plans
    meta = None
    if rank == 0:
        if meta_scanner is not None:
            meta, meta_s, meta_err = meta_scanner.join()
        else:
            meta, meta_s, meta_err = None, 0.0, "disabled"
        if meta is not None:
            if len(doc_indices) != len(meta[0]):
                res_a, rep_a, inst_a = meta[:3]
                lang_a = meta[3] if len(meta) >= 5 else [""] * len(res_a)
                src_a = meta[4] if len(meta) >= 5 else [""] * len(res_a)
                meta = (
                    res_a[doc_indices],
                    [rep_a[int(j)] for j in doc_indices],
                    [inst_a[int(j)] for j in doc_indices],
                    [lang_a[int(j)] for j in doc_indices],
                    [src_a[int(j)] for j in doc_indices],
                )
            res_arr, repos_arr, _ = meta[:3]
            langs_arr = meta[3] if len(meta) >= 5 else [""] * len(res_arr)
            srcs_arr = meta[4] if len(meta) >= 5 else [""] * len(res_arr)
            print(
                f"[setup] metadata joined in {meta_s:.2f}s: n={len(res_arr)} "
                f"res1={int((res_arr == 1).sum())} res0={int((res_arr == 0).sum())} "
                f"unique_repos={len(set(r for r in repos_arr if r))} "
                f"langs={len(set(x for x in langs_arr if x))} srcs={len(set(x for x in srcs_arr if x))}",
                flush=True,
            )
        else:
            print(f"[setup] metadata unavailable ({meta_err}); falling back to prompt-hash sharding", flush=True)

    _, w_tc_shell, w_reply, anneal_min = DU.probe_corpus_adaptation(cats_mmap, offs, args)

    def _build_split_plan():
        prompt_hashes, sess_hashes, shard_of, _, eff_shards = DU.compute_prompt_hashes_and_shards(
            toks, offs, tagger, n_shards=args.stratify_shards, seed=args.seed
        )
        n_tot_hold = int(args.val_sel_docs) + int(args.unseen_val_docs)
        all_hold = DU.pick_unseen_holdout_docs(
            offs, meta, prompt_hashes, k_holdout=n_tot_hold, seed=args.seed, seq_len=args.seq_len,
            prefer_resolved=True,
        )
        rng_split = np.random.default_rng((args.seed, 99199))
        hold_perm = list(all_hold)
        rng_split.shuffle(hold_perm)
        val_sel_idx = sorted(hold_perm[: int(args.val_sel_docs)])
        unseen_val_idx = sorted(hold_perm[int(args.val_sel_docs) : int(args.val_sel_docs) + int(args.unseen_val_docs)])
        holdout_set = set(all_hold)

        p_inc_main, repo_ids_main, plan_main_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, holdout_set, T=args.seq_len,
            one_win_per_sess=bool(args.main_one_win),
            tier_a_frac=args.main_tier_a_frac,
            repo_alpha=args.main_repo_alpha,
            res0_rel=args.main_res0_rel,
            dup_rel=args.main_dup_rel,
            sampler_mode=args.sampler_mode,
            res1_dup_rel=args.main_res1_dup_rel,
        )
        p_inc_cool, repo_ids_cool, plan_cool_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, holdout_set, T=args.seq_len,
            one_win_per_sess=bool(args.cool_one_win),
            tier_a_frac=args.cool_tier_a_frac,
            repo_alpha=args.cool_repo_alpha,
            res0_rel=args.cool_res0_rel,
            dup_rel=args.cool_dup_rel,
            sampler_mode=args.sampler_mode,
            res1_dup_rel=args.cool_res1_dup_rel,
        )

        if bool(args.sub10_proxy) and meta is not None:
            repos_arr0 = meta[1]
            keep_sub10 = np.array(
                [
                    bool(r) and hashlib.sha1(str(r).encode("utf-8")).hexdigest().endswith("0")
                    for r in repos_arr0
                ],
                dtype=bool,
            )
            p_inc_main = np.where(keep_sub10, p_inc_main, 0.0).astype(np.float32)
            p_inc_cool = np.where(keep_sub10, p_inc_cool, 0.0).astype(np.float32)

        lens = offs[:, 1] - offs[:, 0]
        min_l = int(max(512, min(args.seq_len // 2, float(np.quantile(lens, 0.15)))))
        max_l = int(max(args.seq_len, float(np.quantile(lens, 0.90))))
        if meta is not None and np.any(meta[0] == 1):
            res_a0 = meta[0]
            seen_cands = [
                i for i in range(len(offs))
                if (i not in holdout_set) and (int(res_a0[i]) == 1) and (p_inc_main[i] >= 0.99) and (min_l <= lens[i] <= max_l)
            ]
        else:
            seen_cands = []
        if len(seen_cands) < int(args.seen_train_docs):
            seen_cands = [
                i for i in range(len(offs))
                if (i not in holdout_set) and (p_inc_main[i] >= 0.99) and (min_l <= lens[i] <= max_l)
            ]
        if len(seen_cands) < int(args.seen_train_docs):
            seen_cands = [i for i in range(len(offs)) if (i not in holdout_set) and (p_inc_main[i] > 0.5)]
        rng_seen = np.random.default_rng((args.seed, 314159))
        rng_seen.shuffle(seen_cands)
        seen_train_idx = sorted(int(x) for x in seen_cands[: int(args.seen_train_docs)])

        repo_overlap = 0
        hold_repos_b = frozenset()
        train_res1_repos_b = frozenset()
        train_all_repos_b = frozenset()
        doc_repo_weights = np.ones(len(offs), dtype=np.float32)
        val_sel_repos = [f"__doc_{i}" for i in val_sel_idx]
        if meta is not None:
            res_arr0, repos_arr, _ = meta[:3]
            val_sel_repos = [str(repos_arr[i]) if repos_arr[i] else f"__doc_{i}" for i in val_sel_idx]
            from collections import Counter as _RepoCnt
            nh_repo_cnt = _RepoCnt(
                repos_arr[i] for i in range(len(offs))
                if (i not in holdout_set) and repos_arr[i]
            )
            for i in range(len(offs)):
                if i in holdout_set:
                    doc_repo_weights[i] = 0.0
                elif repos_arr[i]:
                    doc_repo_weights[i] = 1.0 / math.sqrt(float(max(1, nh_repo_cnt[repos_arr[i]])))
            hold_repos = set(repos_arr[i] for i in holdout_set if repos_arr[i])
            train_repos = set(
                repos_arr[i] for i in range(len(offs))
                if (i not in holdout_set) and (p_inc_main[i] > 0.0) and repos_arr[i]
            )
            repo_overlap = len(hold_repos & train_repos)
            hold_repos_b = frozenset(r.encode("utf-8") for r in hold_repos)
            train_res1_repos_b = frozenset(
                repos_arr[i].encode("utf-8")
                for i in range(len(offs))
                if repos_arr[i] and int(res_arr0[i]) == 1
            )
            train_all_repos_b = frozenset(
                repos_arr[i].encode("utf-8")
                for i in range(len(offs))
                if repos_arr[i]
            )

        hold_crc_list = []
        train_crc_list = []
        pb_loc = ctok.pb
        sh_tok = int(getattr(tagger, "sh_id", -1))
        eh_tok = int(getattr(tagger, "eh_id", -1))
        u_role_ids = getattr(tagger, "user_ids", ())
        has_role_toks = bool(getattr(tagger, "enabled", False)) and sh_tok >= 0 and len(u_role_ids) > 0
        for i in range(len(offs)):
            s0, s1 = int(offs[i, 0]), int(offs[i, 1])
            if s1 <= s0 + 4:
                continue
            c32 = 0
            if has_role_toks:
                scan_hi = min(s1, s0 + 8192)
                head_slice = toks[s0:scan_hi]
                for p_rel in np.flatnonzero(head_slice == sh_tok):
                    p_i = int(p_rel)
                    if tagger._match_role(head_slice, p_i, u_role_ids, eh_tok):
                        u_lo = s0 + p_i
                        u_hi = min(s1, u_lo + 1024)
                        u_txt = b"".join(pb_loc[int(t)] for t in toks[u_lo:u_hi]).decode("utf-8", "ignore")
                        c32 = ES.hash_first_user_prompt(u_txt)
                        break
            if c32 == 0:
                hi_u = min(s1, s0 + 3072)
                u_txt = b"".join(pb_loc[int(t)] for t in toks[s0:hi_u]).decode("utf-8", "ignore")
                c32 = ES.hash_first_user_prompt(u_txt)
            if c32 != 0:
                if i in holdout_set:
                    hold_crc_list.append(c32)
                else:
                    train_crc_list.append(c32)
        hold_prompt_crcs = frozenset(hold_crc_list)
        train_res1_prompt_crcs = frozenset(train_crc_list)

        print(
            f"[plan] val_sel={len(val_sel_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
            f"holdout_repo_overlap={repo_overlap} hold_prompt_crcs={len(hold_prompt_crcs)} "
            f"train_prompt_crcs={len(train_res1_prompt_crcs)}",
            flush=True,
        )
        print(
            f"[plan] main({plan_main_stats.get('mode','?')}): exp_kept={plan_main_stats['exp_kept_B']:.4f}B/{plan_main_stats['tot_eff_B']:.4f}B "
            f"| cool({plan_cool_stats.get('mode','?')}, one_win={bool(args.cool_one_win)}, argdense={args.argdense_power:.1f}): "
            f"exp_kept={plan_cool_stats['exp_kept_B']:.4f}B/{plan_cool_stats['tot_eff_B']:.4f}B",
            flush=True,
        )
        return (
            sess_hashes, shard_of, eff_shards,
            val_sel_idx, val_sel_repos, unseen_val_idx, seen_train_idx, holdout_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            doc_repo_weights,
            repo_overlap,
            hold_repos_b, train_res1_repos_b, train_all_repos_b, hold_prompt_crcs, train_res1_prompt_crcs,
        )

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, val_sel_repos, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, _,
        p_inc_cool, repo_ids_cool, _,
        doc_repo_weights,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b, hold_prompt_crcs, train_res1_prompt_crcs,
    ) = _rank0_call_and_bcast(_build_split_plan, rank, use_ddp, label="build_split_plan")

    extra_dir = ""
    disc_info = {}
    if bool(args.extra_enable):
        data_real = os.path.realpath(args.data)
        ts_real = os.path.realpath(train_split_dir)
        if args.extra_dir:
            extra_dir = args.extra_dir
        else:
            for cand_ex in (
                os.path.join(train_split_dir, "extra"),
                os.path.join(ts_real, "extra"),
                os.path.join(data_real, "extra"),
                os.path.join(data_real, "train", "extra"),
            ):
                if os.path.isdir(cand_ex):
                    extra_dir = cand_ex
                    break

        def _discover_extra():
            sample_txts = []
            has_r1 = None
            mod_lang = ""
            n_docs_src = len(src_offs)
            if meta is not None and len(meta[0]) == n_docs_src:
                res_m = meta[0]
                has_r1 = bool(np.any(res_m == 1))
                langs_m = meta[3] if len(meta) >= 5 else []
                if langs_m:
                    from collections import Counter as _Cnt
                    lc = _Cnt(
                        str(langs_m[i] or "").strip().lower()
                        for i in range(n_docs_src)
                        if ((not has_r1) or int(res_m[i]) == 1) and langs_m[i]
                    )
                    if lc:
                        mod_lang = lc.most_common(1)[0][0]
                cand_i = [i for i in range(n_docs_src) if (not has_r1) or int(res_m[i]) == 1]
            else:
                cand_i = list(range(n_docs_src))
            step_i = max(1, len(cand_i) // 48)
            for idx_s in cand_i[::step_i][:48]:
                s0, s1 = int(src_offs[idx_s, 0]), int(src_offs[idx_s, 1])
                if s1 > s0 + 4:
                    sample_txts.append(src_dec.decode_body(src_toks, s0, s1)[0])
            return ES.discover_extra_subsets(
                train_split_dir, extra_dir,
                prim_sample_texts=sample_txts,
                prim_has_res1=has_r1,
                prim_modal_lang=mod_lang,
                min_ust_cov=float(args.extra_min_ust_cov),
                dsir_tau=float(args.extra_dsir_tau),
                antiloop_k=int(args.extra_antiloop_k),
            )

        if extra_dir and os.path.isdir(extra_dir):
            disc_info = _rank0_call_and_bcast(_discover_extra, rank, use_ddp, label="discover_extra_subsets")

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)
    fold_a_docs, fold_b_docs = (
        HMC.split_val_sel_slices_two_folds(val_sel_docs, val_sel_repos)
        if len(val_sel_docs) >= 2
        else (None, None)
    )

    # Shared DualSurface owner LUTs, empirical ArgsLSE0 head_bias, and loss LUTs
    use_in_surf = bool(args.use_dual_surface) and bool(args.use_in_surface)
    use_head_surf = bool(args.use_dual_surface) and bool(args.use_head_surface)
    owners_t = None
    is_owner_t = None
    if use_in_surf or use_head_surf or (bool(args.use_hydra_mem) and bool(args.hydra_canon_ids)):
        owners_np, is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)
        owners_t = torch.from_numpy(owners_np).to(device=device, dtype=torch.long)
        is_owner_t = torch.from_numpy(is_owner_np).to(device=device, dtype=torch.bool)
        if rank == 0 and (use_in_surf or use_head_surf):
            ratios = [float(is_owner_np[c].mean()) for c in range(4)]
            print(
                f"[dual_surface] in={use_in_surf} head={use_head_surf} "
                f"unique_owner_frac=[priv={ratios[0]:.3f}, canon={ratios[1]:.3f}, pre3={ratios[2]:.3f}, suf3={ratios[3]:.3f}]",
                flush=True,
            )

    args_bias_init = None
    if bool(args.use_args_head_bias):
        t_hb0 = time.perf_counter()
        hb_doc_w = doc_repo_weights if bool(args.sqrt_repo_hb) else None
        args_bias_init, n_args_hb, n_all_hb = compute_train_args_lse0_bias(
            toks, cats_mmap, offs, holdout_set, V, eos_id,
            float(args.args_bias_mpt), float(args.args_bias_weight),
            rank, world, use_ddp, device,
            doc_weights=hb_doc_w,
        )
        if rank == 0:
            lse_chk = float(torch.logsumexp(args_bias_init.double(), dim=0).item())
            print(
                f"[head_bias] JM lse0 (non-holdout, sqrt_repo={int(bool(args.sqrt_repo_hb))}) "
                f"n_args={n_args_hb:,} n_all={n_all_hb:,} "
                f"range=[{float(args_bias_init.min()):.2f}, {float(args_bias_init.max()):.2f}] "
                f"lse={lse_chk:+.2e} ({time.perf_counter() - t_hb0:.2f}s)",
                flush=True,
            )

    use_fourier_attn = bool(args.use_fourier_attn)
    if use_fourier_attn and device.type == "cuda":
        import inkling_attn_fourier as _AF
        _f_ok, _f_err = _AF.self_check(
            device, near=int(args.fourier_near), nfreq=int(args.fourier_freqs)
        )
        _ok_t = torch.tensor(1 if _f_ok else 0, dtype=torch.int32, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(_ok_t, op=dist.ReduceOp.MIN)
        use_fourier_attn = bool(int(_ok_t.item()) == 1)
        if rank == 0:
            print(
                f"[attn] fourier_self_check ok={use_fourier_attn} local_ok={_f_ok} worst_rel_err={_f_err:.5f} "
                f"(near={args.fourier_near}, freqs={args.fourier_freqs})",
                flush=True,
            )

    eg_on = bool(args.extra_role_gate)
    eg_args = float(args.extra_args_scale) if eg_on else 1.0
    eg_src = float(args.extra_src_scale) if eg_on else 1.0
    eg_sty = float(args.extra_style_scale) if eg_on else 1.0
    eg_ctx = float(args.extra_ctx_scale) if eg_on else 1.0
    eg_sys = float(args.extra_sys_scale) if eg_on else 1.0
    w_dup = args.w_tool * args.w_dup_resp_mult
    w_luts = (
        torch.tensor(
            [
                args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup,
                args.w_tool * eg_ctx, 0.0, 0.0, args.w_think * eg_sty, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup * eg_ctx,
            ],
            dtype=torch.float32, device=device,
        ),
        torch.tensor(
            [
                0.0, 0.0, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, args.w_user * eg_ctx, 0.0, w_reply * eg_sty, w_tc_shell * eg_sty, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        ),
        torch.tensor(
            [
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, eg_sys, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        ),
        torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src * eg_src, 0.0,
            ],
            dtype=torch.float32, device=device,
        ),
        torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_args, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        ),
        torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_args, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        ),
        torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 0.30, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.45 * eg_sty, 1.0, 1.0, 0.30, 0.0,
            ],
            dtype=torch.float32, device=device,
        ),
    )

    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int((tagger.phi_arr >= 0).sum()) > 0) and (args.beta_conj_max > 0.0)
    _conj10 = (
        [True, False, True, True, False, False, False, False, True, False]
        if bool(args.ctx_homo_conj)
        else [True, False, True, True, False, False, True, True, True, False]
    )
    conj_cat_lut = torch.tensor(_conj10 + _conj10, dtype=torch.bool, device=device)
    pb_lens_gpu = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    est_toks_per_ep_main = max(
        1,
        int(round(float(np.sum(p_inc_main.astype(np.float64) * (offs[:, 1] - offs[:, 0]))))),
    )

    clock.init(args.out)
    raw_budget_s = float(clock.budget_seconds())
    if rank == 0:
        print(
            f"[setup] shared corpus setup finished in {time.perf_counter() - t_setup0:.1f}s | "
            f"n_members={args.n_members} raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s",
            flush=True,
        )

    shared = {
        "ctok": ctok,
        "tagger": tagger,
        "toks": toks,
        "cats_mmap": cats_mmap,
        "offs": offs,
        "V": V,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "eot_id": eot_id,
        "sess_hashes": sess_hashes,
        "shard_of": shard_of,
        "eff_shards": eff_shards,
        "holdout_set": holdout_set,
        "p_inc_main": p_inc_main,
        "repo_ids_main": repo_ids_main,
        "p_inc_cool": p_inc_cool,
        "repo_ids_cool": repo_ids_cool,
        "hold_repos_b": hold_repos_b,
        "train_res1_repos_b": train_res1_repos_b,
        "train_all_repos_b": train_all_repos_b,
        "hold_prompt_crcs": hold_prompt_crcs,
        "train_res1_prompt_crcs": train_res1_prompt_crcs,
        "extra_dir": extra_dir,
        "disc_info": disc_info,
        "val_sel_docs": val_sel_docs,
        "fold_a_docs": fold_a_docs,
        "fold_b_docs": fold_b_docs,
        "unseen_val_docs": unseen_val_docs,
        "seen_train_docs": seen_train_docs,
        "owners_t": owners_t,
        "is_owner_t": is_owner_t,
        "args_bias_init": args_bias_init,
        "pb_lens_gpu": pb_lens_gpu,
        "w_luts": w_luts,
        "phi_lut_gpu": phi_lut_gpu,
        "conj_cat_lut": conj_cat_lut,
        "has_conj_vocab": has_conj_vocab,
        "anneal_min": anneal_min,
        "est_toks_per_ep_main": est_toks_per_ep_main,
        "raw_budget_s": raw_budget_s,
        "use_fourier_attn": use_fourier_attn,
    }

    # ------------------------------------------------------------------ 5. Sequential Heterogeneous Inkling Member Training
    member_specs = resolve_member_specs(args)
    n_members = len(member_specs)
    member_records = []
    Z_a_cpu_list = []
    Z_b_cpu_list = []
    y_fa_ref = None
    y_fb_ref = None
    tot_bytes_fa = 0.0
    tot_bytes_fb = 0.0

    for m_idx, m_spec in enumerate(member_specs):
        rem_share = sum(float(s["time_frac"]) for s in member_specs[m_idx:])
        m_rec, z_fa, z_fb, y_fa_c, y_fb_c, b_fa, b_fb = train_single_member(
            m_idx=m_idx,
            n_members=n_members,
            m_spec=m_spec,
            rem_time_share=rem_share,
            args=args,
            shared=shared,
            rank=rank,
            world=world,
            device=device,
            use_ddp=use_ddp,
        )
        member_records.append(m_rec)
        if z_fa is not None and z_fb is not None:
            Z_a_cpu_list.append(z_fa)
            Z_b_cpu_list.append(z_fb)
            if y_fa_ref is None:
                y_fa_ref = y_fa_c
                y_fb_ref = y_fb_c
                tot_bytes_fa = float(b_fa)
                tot_bytes_fb = float(b_fb)

    # ------------------------------------------------------------------ 6. OOS Hybrid Ensemble Pool & Final Checkpoint Config Save
    pool_weights = [1.0 / float(n_members)] * n_members
    pool_taus = [1.0] * n_members
    pool_alpha = 1.0 if n_members >= 2 else 0.0
    pool_stats = {"selected": "single_member" if n_members == 1 else "default_uniform_prob"}

    if (
        n_members >= 2
        and bool(args.use_hybrid_pool_cv)
        and len(Z_a_cpu_list) == n_members
        and len(Z_b_cpu_list) == n_members
        and y_fa_ref is not None
        and y_fb_ref is not None
    ):
        pool_clocked = not clock.init().done
        if pool_clocked:
            clock.start()
        pool_weights, pool_taus, pool_alpha, pool_stats = HMC.fit_oos_hybrid_ensemble_pool(
            Z_a_cpu_list,
            y_fa_ref,
            Z_b_cpu_list,
            y_fb_ref,
            tot_bytes_fa,
            tot_bytes_fb,
            device=device,
            min_bpb_gain_for_fitted=float(args.pool_min_bpb_gain),
        )
        if pool_clocked:
            clock.stop()
        if rank == 0:
            print(
                f"[ens_pool] selected={pool_stats.get('selected')} alpha*={pool_alpha:.3f} "
                f"weights={[round(w, 4) for w in pool_weights]} taus={[round(t, 4) for t in pool_taus]} "
                f"gain_vs_best={pool_stats.get('ensemble_gain_vs_best_member_bpb', 0.0):+.5f} "
                f"oof={pool_stats.get('oof_scores', {})}",
                flush=True,
            )
    del Z_a_cpu_list, Z_b_cpu_list, y_fa_ref, y_fb_ref

    if use_ddp:
        dist.barrier()

    def _finalize_checkpoints_and_config():
        os.makedirs(args.out, exist_ok=True)
        # Fold any post-pool member temperature `1.0 / tau_m*` directly into `member_{m}.pt` (`0.000s` eval overhead)
        if n_members >= 2:
            for m_idx, tau_m in enumerate(pool_taus):
                if abs(float(tau_m) - 1.0) > 1e-6:
                    pt_p = os.path.join(args.out, member_records[m_idx]["file"])
                    sd_m = torch.load(pt_p, map_location="cpu", weights_only=True)
                    inv_tm = 1.0 / float(tau_m)
                    w_orig = sd_m["lm_head.weight"]
                    sd_m["lm_head.weight"] = (w_orig.float() * inv_tm).to(w_orig.dtype)
                    if "head_bias" in sd_m and sd_m["head_bias"] is not None:
                        b_orig = sd_m["head_bias"]
                        sd_m["head_bias"] = (b_orig.float() * inv_tm).to(b_orig.dtype)
                    torch.save(sd_m, pt_p)
                    del sd_m

        if n_members == 1:
            rec0 = member_records[0]
            cfg_out = {
                "model": rec0["model_cfg"],
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
                "winner_swa": rec0["winner_swa"],
                "static_temp_folded": rec0["static_temp_folded"],
            }
        else:
            ens_members_cfg = []
            for m_idx, rec in enumerate(member_records):
                ens_members_cfg.append({
                    "name": rec["name"],
                    "file": rec["file"],
                    "weight": float(pool_weights[m_idx]),
                    "pool_tau_folded": float(pool_taus[m_idx]),
                    "model": rec["model_cfg"],
                })
            cfg_out = {
                "model": member_records[0]["model_cfg"],
                "ensemble": {
                    "alpha": float(pool_alpha),
                    "pool_selected": pool_stats.get("selected"),
                    "members": ens_members_cfg,
                },
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
            }
        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_out, f, indent=2)
        return True

    _rank0_call_and_bcast(_finalize_checkpoints_and_config, rank, use_ddp, label="finalize_checkpoints_and_config")

    ensemble_final_unseen = {}
    if n_members >= 2 and len(unseen_val_docs) > 0:
        loaded_ens = M.load(args.out, device)
        ensemble_final_unseen = eval_loaded_wrapper_docs_bpb(
            loaded_ens, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
        )
        del loaded_ens
        if rank == 0:
            print(
                f"[ens_unseen] K={n_members} alpha={pool_alpha:.2f} unseen_args_bpb={ensemble_final_unseen['args_bpb']:.5f} "
                f"(synth={ensemble_final_unseen['synth_bpb']:.5f} copy={ensemble_final_unseen['copy_bpb']:.5f})",
                flush=True,
            )

    def _save_train_meta():
        t_tot = float(clock.total())
        tot_steps = sum(int(r["steps"]) for r in member_records)
        tot_toks = sum(int(r["total_tokens"]) for r in member_records)
        tot_params = sum(int(r["n_params"]) for r in member_records)
        rec0 = member_records[0]
        meta_out = {
            "n_members": n_members,
            "steps": tot_steps,
            "total_tokens": tot_toks,
            "clock_total_s": round(t_tot, 2),
            "wall_total_s": round(time.perf_counter() - _T_WALL0, 2),
            "n_params_total": tot_params,
            "holdout_repo_overlap": int(repo_overlap),
            "ensemble_pool": pool_stats,
            "ensemble_weights": [round(float(w), 6) for w in pool_weights],
            "ensemble_taus_folded": [round(float(t), 6) for t in pool_taus],
            "ensemble_alpha": round(float(pool_alpha), 6),
            "ensemble_final_unseen": ensemble_final_unseen if ensemble_final_unseen else rec0["final_unseen"],
            "members": member_records,
            "winner_swa": rec0["winner_swa"],
            "final_seen": rec0["final_seen"],
            "final_unseen": ensemble_final_unseen if ensemble_final_unseen else rec0["final_unseen"],
            "final_gap": rec0["final_gap"],
            "args": vars(args),
        }
        with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2)
        print(
            f"[done] saved pure-static K={n_members} checkpoint to {args.out} | total_steps={tot_steps} "
            f"toks={tot_toks:,} params={tot_params / 1e6:.2f}M clock={t_tot:.1f}s wall={time.perf_counter() - _T_WALL0:.1f}s",
            flush=True,
        )
        return True

    _rank0_call_and_bcast(_save_train_meta, rank, use_ddp, label="save_train_meta")

    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and os.path.basename(tmp_dir).startswith("nanotb_retok_"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()


