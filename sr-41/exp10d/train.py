"""Group B Pure-Static Official-Topology `24L (block=6)` Unlooped `Inkling 2 Mini` + `groupb_data_engine` Flagship Trainer (`sr-41/exp09`).

Pure static neural causal LM (`test_time_adaptation=false`).
Strictly from scratch on `--data` (`/data/train` + `<data>/extra`), strictly causal & stateless, zero external add-ons.

Core stack:
  1. Trunk (`08:00`, `13:30`, `15:40 UTC` owner directives): Scaled `D=1024, inter=3072` Unlooped `Inkling 2 Mini`
     (`layers=24, loop_num_passes=1, n_layers_per_attn_res_block=6`, `5:1` sliding-1024 : full-32K attention =
     `20` W=1024 + `4` Full-32K at `5,11,17,23`, causal `<eos>`-isolated 4-tap static/dynamic K/V + post-attn/MLP short
     convolutions, 1,024-tap input-conditioned relative-lag bias + learned sinks + L2 QK/Rel clip, 4-block `BlockAttnRes`,
     and `<eos>`-isolated Bigram `Smear`; zero padding waste across 8 MuonH ranks).
  2. Group D SM90 Exact-Equivalence 7-Module Stack:
     - `docmeta.py` (`sr-54`), `ordered_mix.py` (`sr-55`), `inkling_attnres.py` (`sr-71`), `inkling_static_sconv.py` (`sr-54`),
       `inkling_sconv.py` (`sr-71`), `inkling_attn_fused.py` (`sr-72` + step-cached `_block_bounds`), and collective-safe
       VRAM preflight (`none <= 62 GiB -> split -> full`).
  3. Optimizer & Schedule (`10:00 UTC` owner confirmation + Group-B `exp08`):
     - ZeRO-1 `ShardedInklingMuonH` (norm-preserving PolarExpress-NorMuonH across 6 canonical shape buckets +
       8x-sharded `RowEq-AdamH` with `FBall-Head(0.85)` exact analytical WSD LR-integral contraction on `lm_head` +
       LR-annealed `emb_wd=0.005` on `embed`) + Linear WSD (`0.78`).
  4. Group-B Data Engine, Loss & Post-Training:
     - `groupb_data_engine.py` (`sr-41/groupb-data-engine-v1`): `< 2 s` runtime target profiling + parallel DDP discovery
       across all compatible families (`native_oh`, `bash_json_twin`, `oh_norm_twin`), single-`\n` system-prompt alignment,
       full + truncated `output_head`/`output_tail` JSON `<tool_response>` unwrapping, `RNPM` repo-novelty priority, and
       empty-`{}` argument masking (`cat = 20`, `w = 0.0` in 21-category LUTs).
     - `R1Safe-Quality` (`q_r1_unsolved=0.65, q_r2_res0=0.20`), fused SM90 `CtxFloor(0.35, floor_temp=0.05)` + `z_loss=2e-4`
       + `CtxHomoConj` + `Unbiased-MTP`, compile-away `DualSurface`, and strictly post-extra `[0.78..1.00]`
       `{PEMA, Sphere-SWA, BEMA}` tournament + static `1/tau*` fold + `meta`-device zero-alloc `load()`.
"""
import os
import tempfile

# N2 guard (nanotb/394): force per-rank /tmp dir with `=` (NOT setdefault) so Inductor cpp_builder never hits overlayfs EPERM.
_local_rank_env = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getpid()}_r{_local_rank_env}"
os.makedirs(_jit_root, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _jit_root
tempfile.tempdir = _jit_root
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import copy
import gc
import hashlib
import json
import math
import shutil
import sys
import time
import traceback
import warnings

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
import data_utils as DU
import extra_stream as ES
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
    # Scaled Inkling 2 Mini trunk architecture (`16L 3:1 SWA:Full, block=4, 1-pass`: 4 Full-32K @ L3/7/11/15, 0 MuonH pad)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--sliding_window_pattern", type=int, default=4)
    ap.add_argument("--full_attn_offset", type=int, default=-1)
    ap.add_argument("--full_attn_min_layer", type=int, default=1)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=4)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=16)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--loop_ckpt", type=str, default="auto", choices=["auto", "split", "full", "none"])
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--mlp_down_radius_scale", type=float, default=0.408248290463863)
    ap.add_argument("--mlp_x0_scale", type=float, default=0.0)
    ap.add_argument("--mlp_x0_learnable", type=int, default=0)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--lexmix_mode", type=str, default="none", choices=["none", "all", "full"])
    ap.add_argument("--lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=0)
    ap.add_argument("--use_pve6", type=int, default=0)
    ap.add_argument("--use_dense_ve", type=int, default=0)
    ap.add_argument("--use_holo_dual", type=int, default=0)
    ap.add_argument("--use_hydra_msconv_src", type=int, default=1)
    ap.add_argument("--hydra_msconv_widths", type=str, default="4,8,12")
    ap.add_argument("--use_ngram_mem_src", type=int, default=1)
    ap.add_argument("--ngram_orders", type=str, default="2,3")
    ap.add_argument("--ngram_heads", type=int, default=2)
    ap.add_argument("--ngram_rows", type=int, default=65536)
    ap.add_argument("--ngram_head_dim", type=int, default=64)
    # Optimizer & Linear WSD schedule (`10:00 UTC` owner confirmation + `FBall-Head(0.85)` + LR-annealed `emb_wd`)
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--adam_lr_ratio", type=float, default=0.40)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--stage1_end", type=float, default=0.16)
    ap.add_argument("--stage2_end", type=float, default=0.68)
    ap.add_argument("--warmup_steps", type=int, default=25)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--decay_shape", type=str, default="linear", choices=["1-sqrt", "air", "linear", "cosine"])
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.005)
    ap.add_argument("--wd_emb_anneal", type=int, default=2, help="0=const, 1=linear_decay, 2=lr_ratio")
    ap.add_argument("--fball_head_final_scale", type=float, default=0.85)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # DualSurface + Anti-Memorization Regularizers + Fused CtxFloor
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=2e-4)
    ap.add_argument("--tau_ctx", type=float, default=0.35)
    ap.add_argument("--floor_temp", type=float, default=0.05)
    ap.add_argument("--tau_anneal_start", type=float, default=0.55)
    ap.add_argument("--tau_anneal_end", type=float, default=0.78)
    ap.add_argument("--neftune_eta", type=float, default=0.03)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--reg_anneal_start", type=float, default=0.50)
    ap.add_argument("--reg_anneal_end", type=float, default=0.70)
    # Group B: `groupb_data_engine`-backed All-Family Streaming `<data>/extra/` Pretrain -> Midtrain -> 100%-Target Cooldown
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_dir", type=str, default="", help="Defaults to <data>/extra if empty")
    ap.add_argument("--extra_families", type=str, default="all", choices=["all", "all13", "native+bash", "native", "bash_only", "none"])
    ap.add_argument("--extra_a_subsets", type=str, default="auto")
    ap.add_argument("--extra_b_subsets", type=str, default="auto")
    ap.add_argument("--extra_p_a", type=float, default=0.22)
    ap.add_argument("--extra_p_b", type=float, default=0.14)
    ap.add_argument("--extra_start_frac", type=float, default=0.25)
    ap.add_argument("--extra_mid_start", type=float, default=0.56)
    ap.add_argument("--extra_cool_start", type=float, default=0.76)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_epoch_gate", type=int, default=1)
    ap.add_argument("--extra_epoch_floor", type=float, default=0.50)
    ap.add_argument("--extra_antiloop_k", type=int, default=3)
    ap.add_argument("--extra_prompt_cap", type=int, default=2)
    ap.add_argument("--extra_argdense_k", type=int, default=3)
    ap.add_argument("--extra_argdense_mode", type=str, default="k", choices=["k", "prop"])
    ap.add_argument("--extra_b_res0_prob", type=float, default=0.0)
    ap.add_argument("--extra_b_unk_prob", type=float, default=0.5)
    ap.add_argument("--extra_a_r2_prob", type=float, default=0.25)
    ap.add_argument("--extra_b_r2_prob", type=float, default=0.05)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_args_scale", type=float, default=1.25)
    ap.add_argument("--extra_args_synth_scale", type=float, default=-1.0)
    ap.add_argument("--extra_args_copy_scale", type=float, default=-1.0)
    ap.add_argument("--extra_src_scale", type=float, default=1.15)
    ap.add_argument("--extra_style_scale", type=float, default=0.20)
    ap.add_argument("--extra_ctx_scale", type=float, default=0.30)
    ap.add_argument("--extra_sys_scale", type=float, default=0.00)
    ap.add_argument("--head_marginal", type=str, default="args_only", choices=["none", "args_only", "loss_weighted", "mix"])
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    ap.add_argument("--head_marginal_eps", type=float, default=0.20)
    ap.add_argument("--head_marginal_alpha", type=float, default=0.85)
    ap.add_argument("--head_marginal_lse0", type=int, default=1)
    ap.add_argument("--head_marginal_learn", type=int, default=0)
    ap.add_argument("--head_marginal_repo_weight", type=str, default="sqrt_repo", choices=["uniform", "sqrt_repo", "inv_repo"])
    ap.add_argument("--head_marginal_use_plan", type=int, default=0)
    ap.add_argument("--anneal_min_dead", type=float, default=0.05)
    ap.add_argument("--anneal_min_src", type=float, default=0.25)
    # Two-Phase Anti-Memorization Data Curriculum (`R1Safe-Quality`) + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.76)
    ap.add_argument("--main_one_win", type=int, default=1)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--argdense_mode", type=str, default="k", choices=["k", "prop"])
    ap.add_argument("--argdense_prop_eps", type=float, default=0.15)
    ap.add_argument("--argdense_prop_gamma", type=float, default=1.0)
    ap.add_argument("--orphan_ramp_frac", type=float, default=0.125)
    ap.add_argument("--orphan_ramp_lo", type=float, default=0.25)
    ap.add_argument("--cool_argdense_k", type=int, default=0)
    ap.add_argument("--main_window_jitter", type=int, default=1)
    ap.add_argument("--main_tier_a_frac", type=float, default=0.52)
    ap.add_argument("--main_repo_alpha", type=float, default=0.25)
    ap.add_argument("--main_res0_rel", type=float, default=0.12)
    ap.add_argument("--main_r1_unsolved_rel", type=float, default=0.45)
    ap.add_argument("--main_r2_res0_rel", type=float, default=0.10)
    ap.add_argument("--main_dup_rel", type=float, default=0.35)
    ap.add_argument("--main_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--cool_one_win", type=int, default=1)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.48)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.10)
    ap.add_argument("--cool_r1_unsolved_rel", type=float, default=0.35)
    ap.add_argument("--cool_r2_res0_rel", type=float, default=0.08)
    ap.add_argument("--cool_dup_rel", type=float, default=0.15)
    ap.add_argument("--cool_res1_dup_rel", type=float, default=0.85)
    ap.add_argument("--ibd_mask", type=int, default=1)
    ap.add_argument("--w_dup_resp_mult", type=float, default=0.20)
    ap.add_argument("--w_sys_pass2", type=float, default=0.01)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # Tokenizer (`CopyTikTok` V=32,768 + SystemBodyMacro)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--tok_fit_tc_repeat", type=int, default=1)
    ap.add_argument("--tok_fit_strip_tc_specials", type=int, default=0)
    ap.add_argument("--compress_system_body", type=int, default=1)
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
    ap.add_argument("--w_tool", type=float, default=0.18)
    ap.add_argument("--anneal_start", type=float, default=0.76)
    ap.add_argument("--anneal_min", type=float, default=0.05)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Strictly Post-Extra `[0.78..1.00]` Multi-Horizon Sphere-SWA + EDM2 Power-EMA + BEMA + Gap Tracking
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.80)
    ap.add_argument("--swa_mid_start", type=float, default=0.86)
    ap.add_argument("--swa_tight_start", type=float, default=0.92)
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=4.0)
    ap.add_argument("--pema2_start", type=float, default=0.82)
    ap.add_argument("--pema2_gamma", type=float, default=2.5)
    ap.add_argument("--pema3_start", type=float, default=0.86)
    ap.add_argument("--pema3_gamma", type=float, default=1.8)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--val_sel_docs", type=int, default=40)
    ap.add_argument("--aux_fit_docs", type=int, default=48)
    ap.add_argument("--use_id_inv_tau", type=int, default=1)
    ap.add_argument("--id_tau_rcap", type=float, default=0.0)
    ap.add_argument("--id_tau_force_smoke", type=int, default=0)
    ap.add_argument("--unseen_val_docs", type=int, default=24)
    ap.add_argument("--seen_train_docs", type=int, default=16)
    ap.add_argument("--gap_eval_fracs", type=str, default="0.50,0.90")
    # Kernels, Ensemble & Wall-Clock Controller
    ap.add_argument("--ensemble_spec", type=str, default="k2_fast",
                    help="'' = single model; 'k2_fast' = K=2 heterogeneous fast-lane (<=9000s); or JSON list")
    ap.add_argument("--ens_beta_grid", type=str, default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=8340.0)
    ap.add_argument("--post_reserve_s", type=float, default=140.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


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
    hb = model.head_bias.float() if model.head_bias is not None else None
    id_tau = (
        model.id_inv_tau.detach().float()
        if (model.id_inv_tau is not None and model.id_inv_tau.numel() > 0 and model.id_inv_tau_mode == "post_logit")
        else None
    )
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
                h = model.hidden(ids_flat, cu, max(1, mx))

                t_start = max(1, prev_scored - lo)
                if t_start < L:
                    h_pred = h[t_start - 1 : L - 1]
                    tgt = ids_flat[t_start:L]
                    cat_t = torch.from_numpy(w_cats[t_start:L]).to(device=device, dtype=torch.uint8)
                    inp_prev = ids_flat[t_start - 1 : L - 1]
                    valid = (inp_prev != eos_id) & (tgt != eos_id)
                    nll = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
                    for c0 in range(0, tgt.shape[0], 4096):
                        c1 = min(tgt.shape[0], c0 + 4096)
                        logits_c = (h_pred[c0:c1] @ W.t()).float()
                        if hb is not None:
                            logits_c.add_(hb)
                        if id_tau is not None:
                            logits_c.mul_(id_tau.index_select(0, inp_prev[c0:c1]).unsqueeze(-1))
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


@torch.no_grad()
def calibrate_static_temp_val_sel(
    model: M.Inkling2Mini,
    doc_slices,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Single-pass unseen-repo (`val_sel`) `<tool_args>` static temperature calibration folded into `lm_head.weight`."""
    tau_grid = [0.88, 0.92, 0.95, 0.98, 1.00, 1.02, 1.04, 1.06, 1.09, 1.12, 1.16, 1.20, 1.25, 1.32, 1.40]
    n_t = len(tau_grid)
    was_train = model.training
    model.eval()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    hb = model.head_bias.float() if model.head_bias is not None else None
    S = max(1, seq_len // 2)
    # Split-half (`even` vs `odd` doc index) non-regression guard prevents overfitting tau* on small val_sel sets
    nll_even = torch.zeros(n_t, dtype=torch.float64, device=device)
    nll_odd = torch.zeros(n_t, dtype=torch.float64, device=device)
    tot_even = torch.zeros(1, dtype=torch.float64, device=device)
    tot_odd = torch.zeros(1, dtype=torch.float64, device=device)

    for j in range(rank, len(doc_slices), max(1, world)):
        d_toks, d_cats = doc_slices[j]
        L_doc = len(d_toks)
        if L_doc < 2:
            continue
        is_odd = (j & 1) == 1
        nll_dst = nll_odd if is_odd else nll_even
        tot_dst = tot_odd if is_odd else tot_even
        prev = 0
        start = 0
        while True:
            end = min(L_doc, start + seq_len)
            w_toks = d_toks[start:end]
            w_cats = d_cats[start:end]
            T_w = len(w_toks)
            if T_w >= 2:
                ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
                cats_t = torch.from_numpy(w_cats).to(device=device, dtype=torch.long)
                cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(ids_t, cu, max(1, mx))
                lo_pos = max(1, prev - start)
                if lo_pos < T_w:
                    tgt_all = ids_t[lo_pos:T_w]
                    cat_all = cats_t[lo_pos:T_w]
                    inp_prev = ids_t[lo_pos - 1 : T_w - 1]
                    valid_m = (inp_prev != eos_id) & (tgt_all != eos_id)
                    idx_a = torch.nonzero(valid_m & ((cat_all == 6) | (cat_all == 7)), as_tuple=False).squeeze(-1)
                    if idx_a.numel() > 0:
                        h_a = h[lo_pos - 1 : T_w - 1].index_select(0, idx_a)
                        tgt_a = tgt_all.index_select(0, idx_a)
                        tot_dst[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                        na = tgt_a.numel()
                        for c0 in range(0, na, 4096):
                            c1 = min(na, c0 + 4096)
                            lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                            if hb is not None:
                                lg.add_(hb)
                            tc = tgt_a[c0:c1]
                            for ti, tau in enumerate(tau_grid):
                                nll_dst[ti] += F.cross_entropy(lg * (1.0 / tau), tc, reduction="sum").to(torch.float64)
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_even, op=dist.ReduceOp.SUM)
        dist.all_reduce(nll_odd, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_even, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_odd, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    tb_e = float(tot_even[0].item())
    tb_o = float(tot_odd[0].item())
    tb = tb_e + tb_o
    if tb <= 0.0:
        return 1.0, float("nan"), float("nan")
    inv_ln2 = 1.0 / math.log(2.0)
    ne = nll_even.cpu().tolist()
    no = nll_odd.cpu().tolist()
    bpbs = [(ne[i] + no[i]) * inv_ln2 / tb for i in range(n_t)]
    idx_1 = tau_grid.index(1.00)
    bpb_1 = bpbs[idx_1]
    best_i = int(np.argmin(bpbs))
    # Require improvement on full set AND non-regression on both halves when both halves have data
    if bpbs[best_i] < bpb_1 - 1e-5:
        if tb_e > 0.0 and tb_o > 0.0:
            if (ne[best_i] <= ne[idx_1]) and (no[best_i] <= no[idx_1]):
                return float(tau_grid[best_i]), float(bpbs[best_i]), float(bpb_1)
        else:
            return float(tau_grid[best_i]), float(bpbs[best_i]), float(bpb_1)
    return 1.0, float(bpb_1), float(bpb_1)


@torch.no_grad()
def fit_and_select_post_id_inv_tau(
    model: M.Inkling2Mini,
    fit_docs,
    val_docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    pseudo_ms=(24.0, 48.0, 96.0, 192.0),
    n_newton: int = 6,
    smoke_small: bool = False,
    force_accept: bool = False,
    fit_repos=None,
    rcap: float = 0.0,
):
    """Distributed 6-step exact convex Newton Empirical-Bayes `id_inv_tau[ids[t]]` (`post_logit`) solver
    strictly on repo-disjoint `/data/train` `fit_docs`, split-half OOS gated on held-out `val_docs`.
    When `rcap > 0`, caps each `(repo_id, x_id)` pair's effective observation mass to `rcap`
    (`w_i = min(1.0, rcap / count(repo_i, x_i))`, rank-invariant across all `world` sizes).
    """
    t0 = time.perf_counter()
    if hasattr(model, "mark_weights_dirty"):
        model.mark_weights_dirty()
    if not fit_docs or not val_docs:
        return None, {"accepted": False, "reason": "empty_docs", "fit_s": 0.0}

    was_train = model.training
    model.eval()
    try:
        V = int(model.c["vocab"])
        S = max(1, seq_len // 2)
        use_bf16 = (device.type == "cuda")
        W_t = model.effective_lm_head_weight(torch.bfloat16 if use_bf16 else torch.float32).contiguous().t()
        hb = model.head_bias.float() if model.head_bias is not None else None
        rcap_f = float(rcap)
        if fit_repos is not None and len(fit_repos) == len(fit_docs):
            uniq_r = {}
            doc_r_ids = []
            for rv in fit_repos:
                if rv not in uniq_r:
                    uniq_r[rv] = len(uniq_r)
                doc_r_ids.append(uniq_r[rv])
        else:
            doc_r_ids = list(range(len(fit_docs)))

        def _make_wins(d_list):
            wins = []
            for d_pos, (d_toks, d_cats) in enumerate(d_list):
                n = len(d_toks)
                if n < 2:
                    continue
                lo, prev_hi = 0, 0
                while True:
                    hi = min(n, lo + seq_len)
                    sf = max(1, prev_hi - lo)
                    wins.append((-(hi - lo), d_pos, lo, hi, sf))
                    if hi >= n:
                        break
                    prev_hi = hi
                    lo += S
            wins.sort()
            return wins

        fit_wins = _make_wins(fit_docs)
        repo_tok_cnt = None
        if rcap_f > 0.0:
            key_parts = []
            for _, d_pos, w_lo, w_hi, sf in fit_wins:
                d_toks, d_cats = fit_docs[d_pos]
                w_toks = d_toks[w_lo:w_hi]
                w_cats = d_cats[w_lo:w_hi]
                T_w = len(w_toks)
                if T_w < 2 or sf >= T_w:
                    continue
                valid = (w_toks[sf - 1 : T_w - 1] != eos_id) & (w_toks[sf:T_w] != eos_id)
                arg_m = valid & ((w_cats[sf:T_w] == 6) | (w_cats[sf:T_w] == 7))
                if not np.any(arg_m):
                    continue
                q_pos = np.flatnonzero(arg_m) + (sf - 1)
                r_id = int(doc_r_ids[d_pos])
                key_parts.append(w_toks[q_pos].astype(np.int64) + r_id * V)
            if key_parts:
                all_keys = np.concatenate(key_parts)
                uk, uc = np.unique(all_keys, return_counts=True)
                repo_tok_cnt = (uk, uc.astype(np.float32))

        my_fit_wins = fit_wins[rank::max(1, world)]
        max_rows_loc = 4096 if smoke_small else 49152
        hq_parts, in_parts, tgt_parts, w_parts = [], [], [], []
        m_loc = 0
        hq_dt = torch.bfloat16 if use_bf16 else torch.float32
        for _, d_pos, w_lo, w_hi, sf in my_fit_wins:
            if m_loc >= max_rows_loc:
                break
            d_toks, d_cats = fit_docs[d_pos]
            w_toks = d_toks[w_lo:w_hi]
            w_cats = d_cats[w_lo:w_hi]
            T_w = len(w_toks)
            if T_w < 2 or sf >= T_w:
                continue
            valid = (w_toks[sf - 1 : T_w - 1] != eos_id) & (w_toks[sf:T_w] != eos_id)
            arg_m = valid & ((w_cats[sf:T_w] == 6) | (w_cats[sf:T_w] == 7))
            if not np.any(arg_m):
                continue
            q_pos = np.flatnonzero(arg_m) + (sf - 1)
            rem = max_rows_loc - m_loc
            if len(q_pos) > rem:
                q_pos = q_pos[:rem]
            ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
            h = model.hidden(ids_t, cu, max(1, mx))
            q_ix = torch.from_numpy(q_pos).to(device=device, dtype=torch.long)
            hq_parts.append(h.index_select(0, q_ix).to(hq_dt).contiguous())
            in_parts.append(ids_t.index_select(0, q_ix))
            tgt_parts.append(ids_t.index_select(0, q_ix + 1))
            if repo_tok_cnt is not None:
                uk, uc = repo_tok_cnt
                r_id = int(doc_r_ids[d_pos])
                k_row = w_toks[q_pos].astype(np.int64) + r_id * V
                idx_k = np.searchsorted(uk, k_row)
                cnt_row = uc[np.minimum(idx_k, len(uc) - 1)]
                w_row = np.minimum(1.0, rcap_f / np.maximum(1.0, cnt_row)).astype(np.float32)
                w_parts.append(torch.from_numpy(w_row).to(device=device, dtype=torch.float32))
            m_loc += int(len(q_pos))

        cnt_t = torch.tensor([float(m_loc)], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        m_tot = int(round(float(cnt_t.item())))
        min_req = 4 if smoke_small else 64
        if m_tot < min_req:
            return None, {"accepted": False, "reason": "too_few_fit_tokens", "fit_tokens": m_tot, "fit_s": round(time.perf_counter() - t0, 2)}

        if m_loc > 0:
            hq_loc = torch.cat(hq_parts, dim=0) if len(hq_parts) > 1 else hq_parts[0]
            in_loc = torch.cat(in_parts, dim=0) if len(in_parts) > 1 else in_parts[0]
            tgt_loc = torch.cat(tgt_parts, dim=0) if len(tgt_parts) > 1 else tgt_parts[0]
            w_loc = (torch.cat(w_parts, dim=0) if len(w_parts) > 1 else w_parts[0]) if w_parts else None
        else:
            hq_loc = in_loc = tgt_loc = w_loc = None
        del hq_parts, in_parts, tgt_parts, w_parts

        g0 = 1.0
        s_lo, s_hi = 0.72, 1.38
        K = len(pseudo_ms)
        lams = torch.tensor([float(m) for m in pseudo_ms], dtype=torch.float64, device=device).unsqueeze(1)
        s_mat = torch.full((K, V), g0, dtype=torch.float64, device=device)
        gh_pack = torch.zeros((2, K, V), dtype=torch.float64, device=device)

        for _ in range(max(1, int(n_newton))):
            gh_pack.zero_()
            if m_loc > 0:
                for c0 in range(0, m_loc, 2048):
                    c1 = min(m_loc, c0 + 2048)
                    hq_c = hq_loc[c0:c1]
                    ic = in_loc[c0:c1]
                    tc = tgt_loc[c0:c1]
                    wc = w_loc[c0:c1] if w_loc is not None else None
                    logits = (hq_c @ W_t).float()
                    if hb is not None:
                        logits.add_(hb)
                    z0 = logits - logits.max(dim=-1, keepdim=True).values
                    z0_tgt = z0.gather(1, tc[:, None])[:, 0]
                    for k_i in range(K):
                        sc = s_mat[k_i].index_select(0, ic).float()
                        w = torch.exp(z0 * sc.unsqueeze(-1))
                        Z_sum = w.sum(dim=-1).clamp_min(1e-12)
                        wz = w * z0
                        mu0 = wz.sum(dim=-1) / Z_sum
                        e2 = (wz * z0).sum(dim=-1) / Z_sum
                        var = (e2 - mu0.square()).clamp_min(0.0)
                        g_row = (mu0 - z0_tgt)
                        if wc is not None:
                            g_row = g_row * wc
                            var = var * wc
                        gh_pack[0, k_i].scatter_add_(0, ic, g_row.to(torch.float64))
                        gh_pack[1, k_i].scatter_add_(0, ic, var.to(torch.float64))
            if use_ddp and world > 1:
                dist.all_reduce(gh_pack, op=dist.ReduceOp.SUM)
            step_mat = (gh_pack[0] + lams * (s_mat - g0)) / (gh_pack[1] + lams).clamp_min(1e-6)
            s_mat = (s_mat - step_mat.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)

        del hq_loc, in_loc, tgt_loc, w_loc, gh_pack

        cand_s = torch.cat(
            [torch.ones((1, V), dtype=torch.float32, device=device), s_mat.float()],
            dim=0,
        )
        n_cands = K + 1
        n_val = len(val_docs)
        doc_cand_nll = np.zeros((n_val, n_cands), dtype=np.float64)
        doc_bytes = np.zeros(n_val, dtype=np.float64)
        val_wins = _make_wins(val_docs)
        my_val_wins = val_wins[rank::max(1, world)]

        for _, d_pos, w_lo, w_hi, sf in my_val_wins:
            d_toks, d_cats = val_docs[d_pos]
            w_toks = d_toks[w_lo:w_hi]
            w_cats = d_cats[w_lo:w_hi]
            T_w = len(w_toks)
            if T_w < 2 or sf >= T_w:
                continue
            valid = (w_toks[sf - 1 : T_w - 1] != eos_id) & (w_toks[sf:T_w] != eos_id)
            arg_m = valid & ((w_cats[sf:T_w] == 6) | (w_cats[sf:T_w] == 7))
            if not np.any(arg_m):
                continue
            q_pos = np.flatnonzero(arg_m) + (sf - 1)
            ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
            h = model.hidden(ids_t, cu, max(1, mx))
            q_ix = torch.from_numpy(q_pos).to(device=device, dtype=torch.long)
            in_tok = ids_t.index_select(0, q_ix)
            tgt_tok = ids_t.index_select(0, q_ix + 1)
            w_bytes = float(pb_lens_gpu.index_select(0, tgt_tok).to(torch.float64).sum().item())
            c_acc = torch.zeros(n_cands, dtype=torch.float64, device=device)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                ic = in_tok[c0 : c0 + 512]
                tc = tgt_tok[c0 : c0 + 512]
                hq = h.index_select(0, qc).to(hq_dt)
                logits = (hq @ W_t).float()
                if hb is not None:
                    logits.add_(hb)
                tgt_logit = logits.gather(1, tc[:, None])[:, 0]
                for ci in range(n_cands):
                    sc = cand_s[ci].index_select(0, ic)
                    lse_ci = torch.logsumexp(logits * sc.unsqueeze(-1), dim=-1)
                    c_acc[ci] += (lse_ci - tgt_logit * sc).to(torch.float64).sum()
            doc_cand_nll[d_pos] += c_acc.cpu().numpy()
            doc_bytes[d_pos] += w_bytes

        val_pack = torch.zeros((n_val, n_cands + 1), dtype=torch.float64, device=device)
        val_pack[:, :n_cands] = torch.from_numpy(doc_cand_nll).to(device)
        val_pack[:, n_cands] = torch.from_numpy(doc_bytes).to(device)
        if use_ddp and world > 1:
            dist.all_reduce(val_pack, op=dist.ReduceOp.SUM)
        vp_np = val_pack.cpu().numpy()
        doc_cand_nll = vp_np[:, :n_cands]
        doc_bytes = vp_np[:, n_cands]

        ln2 = math.log(2.0)
        tot_b = float(doc_bytes.sum())
        ev_b = float(doc_bytes[0::2].sum())
        od_b = float(doc_bytes[1::2].sum())
        if tot_b <= 0.0:
            return None, {"accepted": False, "reason": "zero_val_bytes", "fit_tokens": m_tot, "fit_s": round(time.perf_counter() - t0, 2)}

        full_bpb = (doc_cand_nll.sum(axis=0) / ln2) / tot_b
        best_ci = int(np.argmin(full_bpb[1:])) + 1
        g_full = float(full_bpb[0] - full_bpb[best_ci])
        if len(doc_bytes) >= 4 and ev_b > 0.0 and od_b > 0.0:
            even_bpb = (doc_cand_nll[0::2].sum(axis=0) / ln2) / ev_b
            odd_bpb = (doc_cand_nll[1::2].sum(axis=0) / ln2) / od_b
            g_even = float(even_bpb[0] - even_bpb[best_ci])
            g_odd = float(odd_bpb[0] - odd_bpb[best_ci])
            accepted = bool(force_accept or (g_full >= 2e-4 and g_even >= 1e-4 and g_odd >= 1e-4))
        else:
            g_even = g_full
            g_odd = g_full
            accepted = bool(force_accept)

        s_best = cand_s[best_ci].detach().clone()
        info = {
            "accepted": accepted,
            "best_pseudo_m": float(pseudo_ms[best_ci - 1]),
            "base_val_bpb": round(float(full_bpb[0]), 6),
            "best_val_bpb": round(float(full_bpb[best_ci]), 6),
            "gain_full_bpb": round(g_full, 6),
            "gain_even_bpb": round(g_even, 6),
            "gain_odd_bpb": round(g_odd, 6),
            "cand_bpbs": [round(float(x), 6) for x in full_bpb.tolist()],
            "s_min": round(float(s_best.min().item()), 4),
            "s_max": round(float(s_best.max().item()), 4),
            "fit_tokens": m_tot,
            "fit_docs": len(fit_docs),
            "fit_s": round(time.perf_counter() - t0, 2),
        }
        return (s_best if accepted else None), info
    finally:
        if was_train:
            model.train()


_ENSEMBLE_PRESETS = {
    # Fast-lane (<=9,000s, zero /shared/long_run lock): K=2 maximally heterogeneous 1-pass Inkling 2 Mini ensemble
    #   - m0_wide12_holo: Wide-12L x D=1536 (458M), 5:1 BoundFull [L3, L9], block=3, ar_reset=0, HoloDual EMA, emb_sqrtD=1
    #   - m1_deep16_hydra: Deep-16L x D=1024 (319M), 3:1 Full [L3, L7, L11, L15], block=4, ar_reset=1, HydraMSConv + NgramMem
    "k2_fast": [
        {
            "name": "m0_wide12_holo",
            "layers": 12, "hidden": 1536, "inter": 4608,
            "heads": 24, "kv_heads": 4, "head_dim": 64,
            "sliding_window_pattern": 6, "full_attn_offset": 3, "full_attn_min_layer": 1,
            "n_layers_per_attn_res_block": 3,
            "loop_start": 0, "loop_end": 12, "loop_num_passes": 1,
            "ar_reset_boundary": 0,
            "use_holo_dual": 1, "use_hydra_msconv_src": 0, "use_ngram_mem_src": 0,
            "emb_sqrtD": 1, "lr_mult": 0.86,
            "seed_offset": 0,
            "extra_mid_start": 0.52, "extra_cool_start": 0.74, "cool_phase_start": 0.74, "anneal_start": 0.74,
            "swa_wide_start": 0.78, "swa_mid_start": 0.84, "swa_tight_start": 0.90,
            "pema_start": 0.78, "pema2_start": 0.82, "pema3_start": 0.86,
            "wall_frac": 0.48,
        },
        {
            "name": "m1_deep16_hydra",
            "layers": 16, "hidden": 1024, "inter": 3072,
            "heads": 16, "kv_heads": 4, "head_dim": 64,
            "sliding_window_pattern": 4, "full_attn_offset": -1, "full_attn_min_layer": 1,
            "n_layers_per_attn_res_block": 4,
            "loop_start": 0, "loop_end": 16, "loop_num_passes": 1,
            "ar_reset_boundary": 1,
            "use_holo_dual": 0, "use_hydra_msconv_src": 1, "use_ngram_mem_src": 1,
            "emb_sqrtD": 0, "lr_mult": 1.00,
            "seed_offset": 1009,
            "extra_mid_start": 0.58, "extra_cool_start": 0.78, "cool_phase_start": 0.78, "anneal_start": 0.78,
            "swa_wide_start": 0.80, "swa_mid_start": 0.86, "swa_tight_start": 0.92,
            "pema_start": 0.80, "pema2_start": 0.84, "pema3_start": 0.88,
            "wall_frac": 0.52,
        },
    ],
}


def _resolve_ensemble_specs(args):
    """Resolve `--ensemble_spec` into `[(name, m_args, wall_frac), ...]`. Empty spec -> exact single-model `K=1`."""
    raw = str(getattr(args, "ensemble_spec", "") or "").strip()
    if not raw:
        return [("m0", args, 1.0)]
    if raw in _ENSEMBLE_PRESETS:
        spec_list = _ENSEMBLE_PRESETS[raw]
    else:
        spec_list = json.loads(raw)
        if not isinstance(spec_list, list) or len(spec_list) == 0:
            raise ValueError(f"--ensemble_spec must be a preset or non-empty JSON list, got: {raw[:80]}")

    raw_fracs = [max(1e-3, float(s.get("wall_frac", 1.0 / len(spec_list)))) for s in spec_list]
    f_sum = sum(raw_fracs)
    norm_fracs = [f / f_sum for f in raw_fracs]
    K = len(spec_list)

    resolved = []
    tot_steps = int(args.max_steps)
    assigned_steps = 0
    for mi, (sp, wf) in enumerate(zip(spec_list, norm_fracs)):
        m_args = copy.deepcopy(args)
        name = str(sp.get("name", f"m{mi}"))
        for k, v in sp.items():
            if k in ("name", "wall_frac", "overrides"):
                continue
            if hasattr(m_args, k):
                setattr(m_args, k, v)
        if isinstance(sp.get("overrides"), dict):
            for k, v in sp["overrides"].items():
                if hasattr(m_args, k):
                    setattr(m_args, k, v)
        so = int(sp.get("seed_offset", mi * 1009))
        m_args.seed_offset = so
        m_args.seed = int(args.seed) + so
        if tot_steps > 0 and "max_steps" not in sp:
            if mi == K - 1:
                m_args.max_steps = max(1, tot_steps - assigned_steps)
            else:
                ms = max(1, int(round(tot_steps * wf)))
                ms = min(ms, max(1, tot_steps - assigned_steps - (K - 1 - mi)))
                m_args.max_steps = ms
                assigned_steps += ms
        resolved.append((name, m_args, wf))
    return resolved


def _build_simplex_weight_grid(K: int):
    """Deterministic simplex candidates with uniform `[1/K]*K` at index 0, plus singletons and lattice points."""
    unif = tuple(round(1.0 / K, 6) for _ in range(K))
    grid = [unif]
    seen = {tuple(round(x, 4) for x in unif)}

    def _add(w):
        s = sum(w)
        wn = tuple(float(x) / s for x in w)
        key = tuple(round(x, 4) for x in wn)
        if key not in seen:
            seen.add(key)
            grid.append(wn)

    for k in range(K):
        oh = [0.0] * K
        oh[k] = 1.0
        _add(oh)
    if K == 2:
        for w0 in (0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85):
            _add((w0, 1.0 - w0))
    elif K == 3:
        for i in range(1, 9):
            for j in range(1, 10 - i):
                k_i = 10 - i - j
                if k_i >= 1:
                    _add((i / 10.0, j / 10.0, k_i / 10.0))
    return grid


@torch.no_grad()
def calibrate_ensemble_oos(
    models,
    val_docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    beta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
    cal_chunk: int = 512,
):
    """2-fold document-disjoint OOS calibration of hybrid linear/PoE blend `(weights*, beta_geo*)` on `val_sel_docs`.
    Matches `_EnsembleM.logits()` bit-for-bit, including each member's folded `tau*`, `head_bias`, and `id_inv_tau`."""
    t0 = time.perf_counter()
    K = len(models)
    unif_w = [1.0 / K] * K
    if K < 2 or len(val_docs) < 4:
        return unif_w, 0.0, {"enabled": False, "reason": "insufficient_docs_or_members", "n_docs": int(len(val_docs))}

    T_w = min(int(seq_len), *(int(m.c["seq_len"]) for m in models))
    stride = max(1, T_w // 2)

    all_wins = []
    for d_pos, (d_toks, _) in enumerate(val_docs):
        L = len(d_toks)
        if L < 2:
            continue
        fold = int(d_pos % 2)
        if L <= T_w:
            all_wins.append((L, d_pos, 0, L, 1, fold))
        else:
            st = 0
            while st < L:
                end = min(L, st + T_w)
                sf = 1 if st == 0 else max(1, (st + stride) - st)
                all_wins.append((end - st, d_pos, st, end, sf, fold))
                if end >= L:
                    break
                st += stride
    all_wins.sort(key=lambda x: -x[0])
    my_wins = all_wins[rank::max(1, world)]

    w_grid = _build_simplex_weight_grid(K)
    betas = sorted(set(float(min(1.0, max(0.0, b))) for b in beta_grid))
    if 0.0 not in betas:
        betas = [0.0] + betas
    cands = [(w, b) for b in betas for w in w_grid]
    n_cands = len(cands)
    unif_lin_idx = 0  # `betas[0] == 0.0` and `w_grid[0] == uniform`

    W_list = []
    b_list = []
    id_tau_list = []
    for m in models:
        m.eval()
        dt_h = torch.bfloat16 if device.type == "cuda" else torch.float32
        W_list.append(m.effective_lm_head_weight(dt_h).contiguous())
        b_list.append(m.head_bias.to(device=device, dtype=torch.float32) if m.head_bias is not None else None)
        idt = m.id_inv_tau
        id_tau_list.append(
            idt.to(device=device, dtype=torch.float32)
            if (idt is not None and idt.numel() > 0 and m.id_inv_tau_mode == "post_logit")
            else None
        )

    nll_fold = np.zeros((2, n_cands), dtype=np.float64)
    bytes_fold = np.zeros(2, dtype=np.float64)
    member_nll = np.zeros(K, dtype=np.float64)

    for _, d_pos, w_lo, w_hi, sf, fold in my_wins:
        d_toks, d_cats = val_docs[d_pos]
        w_toks = d_toks[w_lo:w_hi]
        w_cats = d_cats[w_lo:w_hi]
        n_w = len(w_toks)
        if n_w < 2 or sf >= n_w:
            continue
        valid = (w_toks[sf - 1 : n_w - 1] != eos_id) & (w_toks[sf:n_w] != eos_id)
        arg_m = valid & ((w_cats[sf:n_w] == 6) | (w_cats[sf:n_w] == 7))
        if not np.any(arg_m):
            continue
        q_pos = np.flatnonzero(arg_m) + (sf - 1)
        ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
        q_ix = torch.from_numpy(q_pos).to(device=device, dtype=torch.long)
        in_tok = ids_t.index_select(0, q_ix)
        tgt_tok = ids_t.index_select(0, q_ix + 1)
        bytes_fold[fold] += float(pb_lens_gpu.index_select(0, tgt_tok).to(torch.float64).sum().item())

        h_sel = [m.hidden(ids_t, cu, max(1, mx)).index_select(0, q_ix) for m in models]
        n_q = int(q_ix.numel())
        for c0 in range(0, n_q, cal_chunk):
            c1 = min(n_q, c0 + cal_chunk)
            ic = in_tok[c0:c1]
            tc = tgt_tok[c0:c1]
            ar = torch.arange(c1 - c0, device=device)
            lp_list = []
            for mi in range(K):
                hc = h_sel[mi][c0:c1].to(W_list[mi].dtype)
                zc = F.linear(hc, W_list[mi]).float()
                if b_list[mi] is not None:
                    zc.add_(b_list[mi])
                if id_tau_list[mi] is not None:
                    zc.mul_(id_tau_list[mi].index_select(0, ic).unsqueeze(-1))
                lpk = F.log_softmax(zc, dim=-1)
                lp_list.append(lpk)
                member_nll[mi] += float((-lpk[ar, tc]).to(torch.float64).sum().item())

            for ci, (w_vec, bg) in enumerate(cands):
                log_lin = None
                log_poe = None
                for mi in range(K):
                    wi = float(w_vec[mi])
                    if wi <= 0.0:
                        continue
                    lpk = lp_list[mi]
                    lw = math.log(wi)
                    if log_lin is None:
                        log_lin = lpk + lw
                        if bg > 0.0:
                            log_poe = lpk * wi
                    else:
                        log_lin = torch.logaddexp(log_lin, lpk + lw)
                        if bg > 0.0:
                            log_poe = log_poe + lpk * wi
                if bg <= 0.0:
                    blend = log_lin
                elif bg >= 1.0:
                    blend = F.log_softmax(log_poe, dim=-1)
                else:
                    blend = F.log_softmax(log_lin * (1.0 - bg) + log_poe * bg, dim=-1)
                nll_fold[fold, ci] += float((-blend[ar, tc]).to(torch.float64).sum().item())

    pack = torch.from_numpy(np.concatenate([nll_fold.reshape(-1), bytes_fold, member_nll])).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)
    red = pack.cpu().numpy()
    nll_fold = red[: 2 * n_cands].reshape(2, n_cands)
    bytes_fold = red[2 * n_cands : 2 * n_cands + 2]
    member_nll = red[2 * n_cands + 2 :]

    tot_b = float(bytes_fold.sum())
    ln2 = math.log(2.0)
    if tot_b <= 0.0 or bytes_fold[0] <= 0.0 or bytes_fold[1] <= 0.0:
        return unif_w, 0.0, {"enabled": False, "reason": "zero_fold_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    full_nll = nll_fold[0] + nll_fold[1]
    full_bpb = (full_nll / ln2) / tot_b
    unif_lin_bpb = float(full_bpb[unif_lin_idx])
    member_bpbs = [round(float(member_nll[mi]) / (tot_b * ln2), 6) for mi in range(K)]

    # 2-fold OOS evaluation: pick on fold 0 -> eval on fold 1, pick on fold 1 -> eval on fold 0
    best_f0 = int(np.argmin(nll_fold[0]))
    best_f1 = int(np.argmin(nll_fold[1]))
    oos_nll = float(nll_fold[1, best_f0] + nll_fold[0, best_f1])
    oos_bpb = (oos_nll / ln2) / tot_b
    gain_f1_oos = float((nll_fold[1, unif_lin_idx] - nll_fold[1, best_f0]) / (bytes_fold[1] * ln2))
    gain_f0_oos = float((nll_fold[0, unif_lin_idx] - nll_fold[0, best_f1]) / (bytes_fold[0] * ln2))
    oos_gain = float(unif_lin_bpb - oos_bpb)

    best_full = int(np.argmin(full_nll))
    adopt = bool(oos_gain >= 2e-4 and gain_f0_oos > 0.0 and gain_f1_oos > 0.0)
    if adopt:
        w_star, bg_star = cands[best_full]
        w_out = [float(x) for x in w_star]
        bg_out = float(bg_star)
    else:
        w_out = unif_w
        bg_out = 0.0

    info = {
        "enabled": adopt,
        "n_docs": int(len(val_docs)),
        "member_bpbs": member_bpbs,
        "unif_linear_bpb": round(unif_lin_bpb, 6),
        "oos_tuned_bpb": round(oos_bpb, 6),
        "best_full_bpb": round(float(full_bpb[best_full]), 6),
        "oos_gain_bpb": round(oos_gain, 6),
        "fold0_oos_gain_bpb": round(gain_f0_oos, 6),
        "fold1_oos_gain_bpb": round(gain_f1_oos, 6),
        "weights": [round(float(x), 6) for x in w_out],
        "beta_geo": round(float(bg_out), 4),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return w_out, bg_out, info


@torch.no_grad()
def eval_ensemble_docs_bpb(
    models: list,
    weights: list[float],
    beta_geo: float,
    docs: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_gpu: torch.Tensor,
    max_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk_tok: int = 2048,
):
    """Exact static causal hybrid linear/PoE ensemble BPB matching `_EnsembleM.logits()`."""
    K = len(models)
    for m in models:
        m.eval()
    w_t = torch.tensor(weights, dtype=torch.float32, device=device)
    w_t = w_t / w_t.sum().clamp_min(1e-12)
    log_w = torch.log(w_t.clamp_min(1e-12))
    bg = float(beta_geo)

    W_list = [m.effective_lm_head_weight(torch.bfloat16) for m in models]
    b_list = [m.head_bias.float() if m.head_bias is not None else None for m in models]
    id_t_list = [
        m.id_inv_tau.float()
        if (getattr(m, "id_inv_tau", None) is not None and m.id_inv_tau.numel() > 0 and getattr(m, "id_inv_tau_mode", "post_logit") == "post_logit")
        else None
        for m in models
    ]

    acc = torch.zeros(8, dtype=torch.float64, device=device)
    for d_i in range(rank, len(docs), world):
        tok_arr, cat_arr = docs[d_i]
        L = len(tok_arr)
        if L < 2:
            continue
        ids_full = torch.from_numpy(tok_arr.astype(np.int64, copy=False)).to(device)
        cats_full = torch.from_numpy(cat_arr.astype(np.int64, copy=False)).to(device)
        stride = max(1, max_len // 2)
        prev_end = 0
        for start in range(0, L - 1, stride):
            end = min(L, start + max_len)
            if end <= prev_end:
                break
            ids_w = ids_full[start:end]
            cats_w = cats_full[start:end]
            n_w = int(ids_w.shape[0])
            if n_w < 2:
                break
            cu = torch.tensor([0, n_w], dtype=torch.int32, device=device)
            hs = [m.hidden(ids_w, cu, n_w) for m in models]
            s_off = max(0, prev_end - start)
            pred_n = n_w - 1 - s_off
            if pred_n > 0:
                tgt_all = ids_w[s_off + 1 : n_w]
                cat_all = cats_w[s_off + 1 : n_w]
                inp_all = ids_w[s_off : n_w - 1]
                for c0 in range(0, pred_n, chunk_tok):
                    c1 = min(pred_n, c0 + chunk_tok)
                    n_c = c1 - c0
                    tgt = tgt_all[c0:c1]
                    cat = cat_all[c0:c1]
                    inp = inp_all[c0:c1]
                    row_idx = torch.arange(n_c, device=device)
                    lps = []
                    for mi in range(K):
                        hc = hs[mi][s_off + c0 : s_off + c1]
                        lg = (hc.to(W_list[mi].dtype) @ W_list[mi].t()).float()
                        if b_list[mi] is not None:
                            lg.add_(b_list[mi])
                        if id_t_list[mi] is not None:
                            lg.mul_(id_t_list[mi].index_select(0, inp).unsqueeze(-1))
                        lps.append(lg - torch.logsumexp(lg, dim=-1, keepdim=True))
                    lp_stack = torch.stack(lps, dim=0)  # [K, n_c, V]
                    lp_lin = torch.logsumexp(lp_stack + log_w.view(K, 1, 1), dim=0)
                    if bg > 0.0:
                        lp_geo = (lp_stack * w_t.view(K, 1, 1)).sum(dim=0)
                        lp_geo = lp_geo - torch.logsumexp(lp_geo, dim=-1, keepdim=True)
                        if bg >= 1.0 - 1e-6:
                            lp_ens = lp_geo
                        else:
                            lp_ens = (1.0 - bg) * lp_lin + bg * lp_geo
                            lp_ens = lp_ens - torch.logsumexp(lp_ens, dim=-1, keepdim=True)
                    else:
                        lp_ens = lp_lin
                    nll = (-lp_ens[row_idx, tgt]).to(torch.float64)
                    byt = pb_lens_gpu.index_select(0, tgt).to(torch.float64)
                    valid = tgt != eos_id
                    m_synth = valid & (cat == 6)
                    m_copy = valid & (cat == 7)
                    m_args = m_synth | m_copy
                    m_ctx = valid & (~m_args)
                    acc[0] += nll[m_args].sum()
                    acc[1] += byt[m_args].sum()
                    acc[2] += nll[m_synth].sum()
                    acc[3] += byt[m_synth].sum()
                    acc[4] += nll[m_copy].sum()
                    acc[5] += byt[m_copy].sum()
                    acc[6] += nll[m_ctx].sum()
                    acc[7] += byt[m_ctx].sum()
            prev_end = end
            if end >= L:
                break

    if use_ddp and world > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    ln2 = math.log(2.0)
    a = acc.cpu().tolist()
    return {
        "args_bpb": (a[0] / ln2) / max(1.0, a[1]),
        "synth_bpb": (a[2] / ln2) / max(1.0, a[3]),
        "copy_bpb": (a[4] / ln2) / max(1.0, a[5]),
        "ctx_bpb": (a[6] / ln2) / max(1.0, a[7]),
        "args_bytes": int(round(a[1])),
    }


def _reg_decay_scale(t_frac: float, start: float, end: float) -> float:
    if t_frac <= start:
        return 1.0
    if t_frac >= end:
        return 0.0
    return max(0.0, 1.0 - (t_frac - start) / max(1e-6, end - start))


def _fball_head_scale_wsd(
    t_frac: float, final_scale: float, wsd_decay: float, min_lr_frac: float, decay_shape: str
) -> float:
    """Exact analytical WSD LR-integral contraction factor for `FBall-Head` (`1.0 -> final_scale`)."""
    fs = float(final_scale)
    if fs <= 0.0 or abs(fs - 1.0) < 1e-6:
        return 1.0
    t = max(0.0, min(1.0, float(t_frac)))
    se = max(0.0, 1.0 - float(wsd_decay))
    d = max(1e-6, 1.0 - se)
    m = max(0.0, min(1.0, float(min_lr_frac)))

    def _int_decay(u: float) -> float:
        if decay_shape == "linear":
            return u - 0.5 * (1.0 - m) * u * u
        if decay_shape == "1-sqrt":
            return u - (2.0 / 3.0) * (1.0 - m) * (u ** 1.5)
        if decay_shape == "cosine":
            return 0.5 * (1.0 + m) * u + 0.5 * (1.0 - m) * math.sin(math.pi * u) / math.pi
        return u - 0.5 * (1.0 - m) * u * u

    i_tot = se + d * _int_decay(1.0)
    if t <= se:
        i_cur = t
    else:
        u = (t - se) / d
        i_cur = se + d * _int_decay(u)
    prog = max(0.0, min(1.0, i_cur / max(1e-6, i_tot)))
    return 1.0 + (fs - 1.0) * prog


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


def main():
    t_wall0 = time.perf_counter()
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

    # Forced rank-0 error injection hook for local Gloo verification of collective-fallback safety (01:20 UTC rule)
    if os.environ.get("NANOTB_TEST_RANK0_FAIL", "0") == "1":
        def _boom():
            raise ValueError("Simulated rank-0 failure before broadcast")
        _rank0_call_and_bcast(_boom, rank, use_ddp, label="simulated_fail_test")

    # ------------------------------------------------------------------ 1. Load source tokens + AsyncMetadataScanner
    t_setup0 = time.perf_counter()
    _train_sub = os.path.join(args.data, "train")
    train_dir = _train_sub if os.path.isfile(os.path.join(_train_sub, "tokens.bin")) else args.data
    src_toks, src_offs = DU.load_source_tokens(train_dir)
    n_src_docs = len(src_offs)
    meta_scanner = None
    if rank == 0:
        meta_scanner = DU.AsyncMetadataScanner(train_dir, expected_n=n_src_docs, timeout_s=args.meta_timeout_s)

    _data_abs = os.path.abspath(args.data)
    _train_abs = os.path.abspath(train_dir)
    src_tok_path = M.resolve_tokenizer_path(
        os.path.join(_data_abs, "tokenizer", "tokenizer.json"),
        os.path.join(_data_abs, "tokenizer.json"),
        os.path.join(_train_abs, "tokenizer.json"),
        os.path.join(os.path.dirname(_train_abs), "tokenizer", "tokenizer.json"),
        os.path.join(os.path.dirname(_data_abs), "tokenizer", "tokenizer.json"),
    )
    src_dec = DU.SourceDecoder(src_tok_path)

    # ------------------------------------------------------------------ 2. Fit CopyTikTok (rank 0) & broadcast
    t_bpe0 = time.perf_counter()
    custom_tok_path = os.path.join(args.out, "custom_tok.json")

    def _fit_and_save_tok():
        ct = DU.fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            tc_repeat=int(args.tok_fit_tc_repeat),
            strip_tc_specials=bool(args.tok_fit_strip_tc_specials),
            compress_system_body=bool(args.compress_system_body),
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
    extra_mgr = None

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

    probe_counts, w_tc_shell, w_reply, anneal_min = DU.probe_corpus_adaptation(cats_mmap, offs, args)

    def _build_split_plan():
        prompt_hashes, sess_hashes, shard_of, _, eff_shards = DU.compute_prompt_hashes_and_shards(
            toks, offs, tagger, n_shards=args.stratify_shards, seed=args.seed
        )
        n_aux_req = int(args.aux_fit_docs) if bool(args.use_id_inv_tau) else 0
        n_tot_hold = int(args.val_sel_docs) + int(args.unseen_val_docs) + n_aux_req
        all_hold = DU.pick_unseen_holdout_docs(
            offs, meta, prompt_hashes, k_holdout=n_tot_hold, seed=args.seed, seq_len=args.seq_len,
            prefer_resolved=True,
        )
        rng_split = np.random.default_rng((args.seed, 99199))
        if n_aux_req > 0 and meta is not None:
            # Partition holdout strictly by repo so `aux_fit`, `val_sel`, and `unseen_val` are pairwise repo-disjoint
            repos_m = meta[1]
            by_repo = {}
            for d_i in all_hold:
                rk = str(repos_m[d_i] or f"__doc_{d_i}")
                by_repo.setdefault(rk, []).append(d_i)
            r_keys = list(by_repo.keys())
            rng_split.shuffle(r_keys)
            val_sel_idx, unseen_val_idx, aux_fit_idx = [], [], []
            for rk in r_keys:
                docs_r = by_repo[rk]
                if len(val_sel_idx) < int(args.val_sel_docs):
                    val_sel_idx.extend(docs_r)
                elif len(aux_fit_idx) < n_aux_req:
                    aux_fit_idx.extend(docs_r)
                else:
                    unseen_val_idx.extend(docs_r)
            val_sel_idx = sorted(val_sel_idx)
            aux_fit_idx = sorted(aux_fit_idx)
            unseen_val_idx = sorted(unseen_val_idx)
        else:
            hold_perm = list(all_hold)
            rng_split.shuffle(hold_perm)
            val_sel_idx = sorted(hold_perm[: int(args.val_sel_docs)])
            unseen_val_idx = sorted(hold_perm[int(args.val_sel_docs) : int(args.val_sel_docs) + int(args.unseen_val_docs)])
            aux_fit_idx = sorted(hold_perm[int(args.val_sel_docs) + int(args.unseen_val_docs) :]) if n_aux_req > 0 else []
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
            r1_unsolved_rel=args.main_r1_unsolved_rel,
            r2_res0_rel=args.main_r2_res0_rel,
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
            r1_unsolved_rel=args.cool_r1_unsolved_rel,
            r2_res0_rel=args.cool_r2_res0_rel,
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
            lens_s10 = offs[:, 1] - offs[:, 0]
            print(
                f"[sub10_proxy] active: {int(keep_sub10.sum()):,} sessions "
                f"({int(lens_s10[keep_sub10].sum()) / 1e6:.2f}M toks)",
                flush=True,
            )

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
        if meta is not None:
            res_arr0, repos_arr, _ = meta[:3]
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

        print(
            f"[plan] val_sel={len(val_sel_idx)} aux_fit={len(aux_fit_idx)} unseen_val={len(unseen_val_idx)} "
            f"seen_train={len(seen_train_idx)} holdout_repo_overlap={repo_overlap}",
            flush=True,
        )
        print(
            f"[plan] main({plan_main_stats.get('mode','?')}): exp_kept={plan_main_stats['exp_kept_B']:.4f}B/{plan_main_stats['tot_eff_B']:.4f}B "
            f"res1={plan_main_stats.get('res1_tok_share',-1):.3f} | "
            f"cool({plan_cool_stats.get('mode','?')}): exp_kept={plan_cool_stats['exp_kept_B']:.4f}B/{plan_cool_stats['tot_eff_B']:.4f}B "
            f"res1={plan_cool_stats.get('res1_tok_share',-1):.3f}",
            flush=True,
        )
        return (
            sess_hashes, shard_of, eff_shards,
            val_sel_idx, aux_fit_idx, unseen_val_idx, seen_train_idx, holdout_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            repo_overlap,
            hold_repos_b, train_res1_repos_b, train_all_repos_b,
        )

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, aux_fit_idx, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b,
    ) = _rank0_call_and_bcast(_build_split_plan, rank, use_ddp, label="build_split_plan")

    extra_dir = ""
    disc_info = {}
    if bool(args.extra_enable):
        data_real = os.path.realpath(args.data)
        train_real = os.path.realpath(train_dir)
        if args.extra_dir:
            extra_dir = args.extra_dir
        else:
            extra_dir = ""
            for cand_ex in (
                os.path.join(train_dir, "extra"),
                os.path.join(train_real, "extra"),
                os.path.join(data_real, "extra"),
                os.path.join(data_real, "train", "extra"),
            ):
                if os.path.isdir(cand_ex):
                    extra_dir = cand_ex
                    break
        sample_txts = []
        has_r1 = None
        mod_lang = ""
        if extra_dir and os.path.isdir(extra_dir):
            if rank == 0:
                try:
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
                except Exception:
                    traceback.print_exc()
            # Collective-safe all-rank parallel DDP discovery (`~1.2 s` on 8 ranks across all subsets)
            disc_info = ES.discover_extra_subsets(
                train_real,
                extra_dir,
                prim_sample_texts=sample_txts,
                prim_has_res1=has_r1,
                prim_modal_lang=mod_lang,
                rank=rank,
                world=world,
                dist_mod=(dist if use_ddp else None),
                families=args.extra_families,
            )
        else:
            disc_info = {}

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    aux_fit_docs = build_eval_doc_slices(toks, cats_mmap, offs, aux_fit_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)


    # Fixed Logit-Adjustment HeadMarginal prior (Menon et al. ICLR 2021) strictly from non-holdout /data/train tokens
    hb_np = None
    if str(args.head_marginal) != "none":
        hm_mode = str(args.head_marginal)
        hm_mass = max(1e-3, float(args.head_marginal_mass))
        hm_eps = max(0.0, min(0.99, float(args.head_marginal_eps)))
        hm_alpha = max(0.0, min(1.0, float(args.head_marginal_alpha)))
        hm_rw = str(args.head_marginal_repo_weight)

        def _compute_head_marginal():
            counts_ao = np.zeros(V, dtype=np.float64)
            counts_lw = np.zeros(V, dtype=np.float64)
            n_docs_used = 0
            w_cat_lw = np.array(
                [args.w_tool, args.w_sys, args.w_user, args.w_think, args.w_reply,
                 args.w_tc_shell, args.w_args_synth, args.w_args_copy, args.w_copy_src,
                 args.w_tool * args.w_dup_resp_mult],
                dtype=np.float64,
            )
            doc_weight = None
            hm_use_plan = bool(args.head_marginal_use_plan)
            if hm_rw in ("sqrt_repo", "inv_repo"):
                repo_tok_sum: dict = {}
                doc_repo_key: list = []
                for s_i in range(len(offs)):
                    if s_i in holdout_set:
                        doc_repo_key.append(None)
                        continue
                    slo, shi = int(offs[s_i, 0]), int(offs[s_i, 1])
                    if shi - slo < 2:
                        doc_repo_key.append(None)
                        continue
                    pw_i = float(p_inc_main[s_i]) if hm_use_plan else 1.0
                    if pw_i <= 0.0:
                        doc_repo_key.append(None)
                        continue
                    t_sl = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
                    c_sl = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
                    valid = (t_sl >= 0) & (t_sl < V) & (t_sl != eos_id)
                    if hm_mode in ("args_only", "mix"):
                        dm = pw_i * float(np.count_nonzero(valid & ((c_sl == 6) | (c_sl == 7))))
                    else:
                        m_sel = valid & (c_sl < 10)
                        dm = pw_i * (float(w_cat_lw[c_sl[m_sel]].sum()) if np.any(m_sel) else 0.0)
                    r_raw = int(repo_ids_main[s_i]) if repo_ids_main is not None else -1
                    rk = ("r", r_raw) if r_raw >= 0 else ("u", s_i)
                    doc_repo_key.append(rk)
                    if dm > 0.0:
                        repo_tok_sum[rk] = repo_tok_sum.get(rk, 0.0) + dm
                tot_raw = sum(repo_tok_sum.values())
                if tot_raw > 0.0:
                    if hm_rw == "sqrt_repo":
                        tot_w = sum(math.sqrt(v) for v in repo_tok_sum.values())
                        g_scale = tot_raw / max(1e-12, tot_w)
                        repo_w = {k: g_scale / math.sqrt(v) for k, v in repo_tok_sum.items()}
                    else:
                        tot_w = float(len(repo_tok_sum))
                        g_scale = tot_raw / max(1e-12, tot_w)
                        repo_w = {k: g_scale / v for k, v in repo_tok_sum.items()}
                    doc_weight = [repo_w.get(rk, 1.0) if rk is not None else 0.0 for rk in doc_repo_key]
            for s_i in range(len(offs)):
                if s_i in holdout_set:
                    continue
                slo, shi = int(offs[s_i, 0]), int(offs[s_i, 1])
                if shi - slo < 2:
                    continue
                n_docs_used += 1
                dw = (1.0 if doc_weight is None else float(doc_weight[s_i])) * (float(p_inc_main[s_i]) if hm_use_plan else 1.0)
                if dw <= 0.0:
                    continue
                t_sl = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
                c_sl = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
                valid = (t_sl >= 0) & (t_sl < V) & (t_sl != eos_id)
                if hm_mode in ("args_only", "mix"):
                    m_ao = valid & ((c_sl == 6) | (c_sl == 7))
                    if np.any(m_ao):
                        counts_ao += dw * np.bincount(t_sl[m_ao], minlength=V).astype(np.float64)
                if hm_mode in ("loss_weighted", "mix"):
                    m_lw = valid & (c_sl < 10)
                    if np.any(m_lw):
                        counts_lw += dw * np.bincount(t_sl[m_lw], weights=w_cat_lw[c_sl[m_lw]], minlength=V)
            if hm_mode == "args_only":
                tot_c = float(counts_ao.sum())
                if tot_c <= 0.0:
                    return np.zeros(V, dtype=np.float32), 0.0, n_docs_used
                p_emp = counts_ao / tot_c
            elif hm_mode == "loss_weighted":
                tot_c = float(counts_lw.sum())
                if tot_c <= 0.0:
                    return np.zeros(V, dtype=np.float32), 0.0, n_docs_used
                p_emp = counts_lw / tot_c
            else:
                tot_ao = float(counts_ao.sum())
                tot_lw = float(counts_lw.sum())
                tot_c = tot_ao
                if tot_ao <= 0.0 and tot_lw <= 0.0:
                    return np.zeros(V, dtype=np.float32), 0.0, n_docs_used
                p_ao = (counts_ao / tot_ao) if tot_ao > 0.0 else np.full(V, 1.0 / float(V), dtype=np.float64)
                p_lw = (counts_lw / tot_lw) if tot_lw > 0.0 else np.full(V, 1.0 / float(V), dtype=np.float64)
                p_emp = hm_alpha * p_ao + (1.0 - hm_alpha) * p_lw
            if hm_eps > 0.0:
                probs = (1.0 - hm_eps) * p_emp + hm_eps / float(V)
            else:
                alpha_s = hm_mass / float(V)
                probs = (p_emp * tot_c + alpha_s) / (tot_c + hm_mass)
            bias = np.log(np.maximum(probs, 1e-30))
            if bool(args.head_marginal_lse0):
                b_max = float(bias.max())
                lse = b_max + float(np.log(np.exp(bias - b_max).sum()))
                bias -= lse
            else:
                bias -= float(bias.mean())
            return bias.astype(np.float32), tot_c, n_docs_used

        hb_np, hm_tot, hm_docs = _rank0_call_and_bcast(
            _compute_head_marginal, rank, use_ddp, label="head_marginal"
        )
        if rank == 0:
            print(
                f"[head_marginal] mode={hm_mode} rw={hm_rw} eps={hm_eps:.3f} alpha={hm_alpha:.2f} mass={hm_mass:.1f} "
                f"lse0={int(bool(args.head_marginal_lse0))} docs={hm_docs} count={hm_tot:.0f} "
                f"bias=[{float(hb_np.min()):.3f}, {float(hb_np.max()):.3f}] std={float(hb_np.std()):.3f}",
                flush=True,
            )

    use_in_surf = bool(args.use_dual_surface) and bool(args.use_in_surface)
    use_head_surf = bool(args.use_dual_surface) and bool(args.use_head_surface)
    emb_surf_owners = None
    head_surf_owners = None
    emb_is_owner_4v = None
    head_is_owner_4v = None
    if use_in_surf or use_head_surf:
        owners_np, is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)
        owners_t = torch.from_numpy(owners_np).to(device=device, dtype=torch.long)
        is_owner_t = torch.from_numpy(is_owner_np).to(device=device, dtype=torch.bool)
        if use_in_surf:
            emb_surf_owners = owners_t
            emb_is_owner_4v = is_owner_t
        if use_head_surf:
            head_surf_owners = owners_t
            head_is_owner_4v = is_owner_t
        if rank == 0:
            ratios = [float(is_owner_np[c].mean()) for c in range(4)]
            print(
                f"[dual_surface] in={use_in_surf} head={use_head_surf} "
                f"unique_owner_frac=[priv={ratios[0]:.3f}, canon={ratios[1]:.3f}, pre3={ratios[2]:.3f}, suf3={ratios[3]:.3f}]",
                flush=True,
            )


    # 21-category loss weight LUTs (`0..9` = primary, `10..19` = ExtraRoleGate/PDLW, `20` = masked empty `{}` arguments)
    eg_on = bool(args.extra_role_gate)
    eg_args = float(args.extra_args_scale) if eg_on else 1.0
    eg_args_synth = (
        float(args.extra_args_synth_scale)
        if (eg_on and float(args.extra_args_synth_scale) >= 0.0)
        else eg_args
    )
    eg_args_copy = (
        float(args.extra_args_copy_scale)
        if (eg_on and float(args.extra_args_copy_scale) >= 0.0)
        else eg_args
    )
    eg_src = float(args.extra_src_scale) if eg_on else 1.0
    eg_sty = float(args.extra_style_scale) if eg_on else 1.0
    eg_ctx = float(args.extra_ctx_scale) if eg_on else 1.0
    eg_sys = float(args.extra_sys_scale) if eg_on else 1.0
    w_dup = args.w_tool * args.w_dup_resp_mult
    w_dead_lut = torch.tensor(
        [
            args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup,
            args.w_tool * eg_ctx, 0.0, 0.0, args.w_think * eg_sty, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup * eg_ctx,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_ctx_lut = torch.tensor(
        [
            0.0, 0.0, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, args.w_user * eg_ctx, 0.0, w_reply * eg_sty, w_tc_shell * eg_sty, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_sys_lut = torch.tensor(
        [
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, eg_sys, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_src_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src * eg_src, 0.0,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_synth_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_args_synth, 0.0, 0.0, 0.0,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_copy_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_args_copy, 0.0, 0.0,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )
    mtp_cat_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 0.30, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45 * eg_sty, eg_args_synth, eg_args_copy, 0.30 * eg_src, 0.0,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )
    # CtxFloor applies strictly to non-argument context categories (`0..5, 8, 9, 10..15, 18, 19`), NEVER `args` (`6, 7, 16, 17`) or masked `20`
    tau_cat_lut = torch.tensor(
        [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0,
            0.0,
        ],
        dtype=torch.float32, device=device,
    )

    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    n_conj_pairs = int((tagger.phi_arr >= 0).sum())
    has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
    _conj10 = (
        [True, False, True, True, False, False, False, False, True, False]
        if bool(args.ctx_homo_conj)
        else [True, False, True, True, False, False, True, True, True, False]
    )
    conj_cat_lut = torch.tensor(_conj10 + _conj10 + [False], dtype=torch.bool, device=device)

    pb_lens_gpu = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)


    arg_cumsum, arg_block = (None, 256)
    _cool_ak = int(args.cool_argdense_k) if int(args.cool_argdense_k) > 0 else int(args.argdense_k)
    _ad_mode = str(args.argdense_mode).strip().lower()
    if max(int(args.argdense_k), _cool_ak) > 1 or _ad_mode == "prop":
        t_ac0 = time.perf_counter()
        arg_cumsum, arg_block = DU.build_arg_block_cumsum(cats_mmap)
        if rank == 0:
            print(
                f"[setup] argdense_mode={_ad_mode} argdense_k={int(args.argdense_k)} cool_argdense_k={_cool_ak} "
                f"prop_eps={float(args.argdense_prop_eps):.2f} block={arg_block} "
                f"tot_args={int(arg_cumsum[-1]):,} built in {time.perf_counter() - t_ac0:.2f}s",
                flush=True,
            )


    doc_lens_eff = np.minimum(offs[:, 1] - offs[:, 0], int(args.seq_len)) if bool(args.main_one_win) else (offs[:, 1] - offs[:, 0])
    est_toks_per_ep_main = max(
        1,
        int(round(float(np.sum(p_inc_main.astype(np.float64) * doc_lens_eff)))),
    )

    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config.recompile_limit, "real", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config.cache_size_limit, "real", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    ens_specs = _resolve_ensemble_specs(args)
    K_ens = len(ens_specs)
    ens_beta_grid = [float(x) for x in str(args.ens_beta_grid).split(",") if x.strip()]
    if not ens_beta_grid:
        ens_beta_grid = [0.0, 0.25, 0.5, 0.75, 1.0]

    clock.init(args.out)
    raw_budget_s = float(clock.budget_seconds())
    post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
    if args.target_train_wall > 0.0 and args.max_steps == 0:
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())
        if math.isfinite(raw_budget_s) and raw_budget_s > 0.0:
            total_train_budget_s = min(
                max(2.0, raw_budget_s - post_res),
                max(2.0, float(args.target_train_wall) - wall_so_far - post_res),
            )
        else:
            total_train_budget_s = max(2.0, float(args.target_train_wall) - wall_so_far - post_res)
    else:
        total_train_budget_s = max(2.0, (raw_budget_s if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 3600.0) - post_res)

    if rank == 0:
        spec_desc = ", ".join(f"{nm}({float(wf):.2f})" for nm, _, wf in ens_specs)
        print(
            f"[clock] setup={time.perf_counter() - t_setup0:.1f}s raw_budget={raw_budget_s:.1f}s "
            f"target_wall={args.target_train_wall:.1f}s post_reserve={post_res:.1f}s "
            f"total_train_budget={total_train_budget_s:.1f}s K_ens={K_ens} [{spec_desc}]",
            flush=True,
        )

    def _train_single_member(mi: int, m_name: str, args, m_budget_s: float, is_last_member: bool):
        torch.manual_seed(int(args.seed))
        np.random.seed(int(args.seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.seed))

        extra_mgr = None
        if bool(args.extra_enable) and extra_dir and os.path.isdir(extra_dir):
            extra_mgr = ES.ExtraCurriculumManager(
                extra_dir=extra_dir,
                ctok=ctok,
                tagger=tagger,
                rank=rank,
                world=world,
                seed=args.seed,
                ctx_warmup=args.ctx_warmup,
                a_subsets=args.extra_a_subsets,
                b_subsets=args.extra_b_subsets,
                p_a_plateau=args.extra_p_a,
                p_b_plateau=args.extra_p_b,
                start_frac=args.extra_start_frac,
                mid_start=args.extra_mid_start,
                cool_start=args.extra_cool_start,
                cool_p_a=args.extra_cool_p_a,
                b_res0_prob=args.extra_b_res0_prob,
                b_unk_prob=args.extra_b_unk_prob,
                a_r2_prob=args.extra_a_r2_prob,
                b_r2_prob=args.extra_b_r2_prob,
                hold_repos=hold_repos_b,
                train_res1_repos=train_res1_repos_b,
                train_all_repos=train_all_repos_b,
                extra_role_gate=bool(args.extra_role_gate),
                disc_info=disc_info,
                use_modal_pace=(device.type == "cuda"),
                antiloop_k=int(args.extra_antiloop_k),
                prompt_cap=int(args.extra_prompt_cap),
                argdense_k=int(args.extra_argdense_k),
                argdense_mode=str(args.extra_argdense_mode),
                argdense_prop_eps=float(args.argdense_prop_eps),
                argdense_prop_gamma=float(args.argdense_prop_gamma),
                orphan_ramp_frac=float(args.orphan_ramp_frac),
                orphan_ramp_lo=float(args.orphan_ramp_lo),
            )
            if extra_mgr.enabled:
                extra_mgr.start()
                if rank == 0:
                    print(
                        f"[extra] started per-rank §1.2 auto-streaming from {extra_dir} | "
                        f"a={extra_mgr.a_subsets_resolved} (p={args.extra_p_a:.2f}) "
                        f"b={extra_mgr.b_subsets_resolved} (p={args.extra_p_b:.2f}) | "
                        f"mid={args.extra_mid_start:.2f} cool={args.extra_cool_start:.2f} cool_p_a={args.extra_cool_p_a:.2f}",
                        flush=True,
                    )
            else:
                extra_mgr = None
                if rank == 0:
                    print(f"[extra] no subsets found under {extra_dir}; running on primary split only", flush=True)


        # ------------------------------------------------------------------ 5. Build Inkling2Mini, DualSurface, MTP & ShardedInklingMuonH
        if args.loop_ckpt == "auto":
            init_ckpt_mode = "none" if int(args.loop_num_passes) <= 1 else "split"
        else:
            init_ckpt_mode = str(args.loop_ckpt)
        model_cfg = {
            "vocab": V,
            "bos_id": bos_id,
            "eos_id": eos_id,
            "eot_id": eot_id,
            "hidden": int(args.hidden),
            "inter": int(args.inter),
            "layers": int(args.layers),
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "head_dim": int(args.head_dim),
            "sliding_window_size": int(args.sliding_window_size),
            "sliding_window_pattern": int(args.sliding_window_pattern),
            "full_attn_offset": int(args.full_attn_offset),
            "full_attn_min_layer": int(args.full_attn_min_layer),
            "d_rel": int(args.d_rel),
            "rel_extent": int(args.rel_extent),
            "fourier_rel_near": int(args.fourier_rel_near),
            "fourier_rel_freqs": int(args.fourier_rel_freqs),
            "ar_reset_boundary": bool(args.ar_reset_boundary),
            "use_id_inv_tau": False,
            "id_inv_tau_mode": "post_logit",
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "qk_l2_clip_threshold": 16.0,
            "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": int(args.sconv_kernel_size),
            "sconv_init_std": 0.02,
            "n_layers_per_attn_res_block": int(args.n_layers_per_attn_res_block),
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "loop_start": int(args.loop_start),
            "loop_end": int(args.loop_end),
            "loop_num_passes": int(args.loop_num_passes),
            "loop_gate_rank": int(args.loop_gate_rank),
            "checkpoint_loop": (init_ckpt_mode != "none"),
            "loop_ckpt_mode": init_ckpt_mode,
            "use_smear": bool(args.use_smear),
            "sublayer_scale": bool(args.sublayer_scale),
            "attn_scale_init": float(args.attn_scale_init),
            "mlp_scale_init": float(args.mlp_scale_init),
            "mlp_down_radius_scale": float(args.mlp_down_radius_scale),
            "mlp_x0_scale": float(args.mlp_x0_scale),
            "mlp_x0_learnable": bool(args.mlp_x0_learnable),
            "use_xsa_full": bool(args.use_xsa_full),
            "lexmix_mode": str(args.lexmix_mode),
            "lexmix_gate_dim": int(args.lexmix_gate_dim),
            "lexmix_gate_bias": float(args.lexmix_gate_bias),
            "indep_head": bool(args.indep_head),
            "emb_sqrtD": bool(args.emb_sqrtD),
            "use_pve6": bool(args.use_pve6),
            "use_dense_ve": bool(args.use_dense_ve),
            "use_holo_dual": bool(args.use_holo_dual),
            "use_hydra_msconv_src": bool(args.use_hydra_msconv_src),
            "hydra_msconv_widths": tuple(int(x) for x in str(args.hydra_msconv_widths).split(",") if x.strip()),
            "use_ngram_mem_src": bool(args.use_ngram_mem_src),
            "ngram_orders": tuple(int(x) for x in str(args.ngram_orders).split(",") if x.strip()),
            "ngram_heads": int(args.ngram_heads),
            "ngram_rows": int(args.ngram_rows),
            "ngram_head_dim": int(args.ngram_head_dim),
            "use_head_bias": (str(args.head_marginal) != "none"),
            "head_bias_learn": bool(args.head_marginal_learn) and (str(args.head_marginal) != "none"),
            "eps": 1e-6,
            "seq_len": int(args.seq_len),
        }

        model = M.Inkling2Mini(model_cfg, init_weights=True, seed=args.seed).to(device)
        if use_ddp and world > 1:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)


        if model.head_bias is not None and hb_np is not None:
            with torch.no_grad():
                model.head_bias.copy_(torch.from_numpy(hb_np).to(device=device, dtype=torch.float32))
        if emb_surf_owners is not None or head_surf_owners is not None:
            model.set_surface_owners(emb_surf_owners, head_surf_owners)

        pcounts = model.param_counts()
        n_params = int(pcounts["total_params"])
        layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
        if rank == 0:
            print(
                f"[model] Pure-Static Inkling2Mini {args.layers}L(loop={args.loop_start}..{args.loop_end}x{args.loop_num_passes}) "
                f"x {args.hidden}D (inter={args.inter}) V={V} total={n_params / 1e6:.2f}M "
                f"non_emb={pcounts['non_embed_params'] / 1e6:.2f}M logical={pcounts['logical_non_embed_activations'] / 1e6:.2f}M "
                f"indep_head={bool(args.indep_head)} emb_sqrtD={bool(args.emb_sqrtD)} pve6={bool(args.use_pve6)}",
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
        )
        if emb_is_owner_4v is not None or head_is_owner_4v is not None:
            opt.set_surface_owner_masks(emb_is_owner_4v, head_is_owner_4v)
        opt.sync_fp32_to_model()

        # Auxiliary Sync-Free ToolCall MTP-{2,3}
        use_mtp = (args.mtp2_weight > 0.0) or (args.mtp3_weight > 0.0)
        mtp_mod = None
        mtp_params = []
        mtp_flat_buf = None
        mtp_flat_views = []
        mtp_opt = None
        if use_mtp:
            mtp_mod = DU.ToolCallMTPAdapter(args.hidden, eps=1e-6).to(device)
            mtp_mod.init_weights(args.seed + 777)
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

        # Inkling 2 Mini width-calibrated MuonH/AdamH/Adam LR scale (matching sr-10/sr-69 D=1024 winner)
        base_scale = math.sqrt(512.0 / float(args.hidden)) * float(args.lr_mult)
        peak_lr = 0.02 * base_scale
        adam_lr_ratio = float(args.adam_lr_ratio)

        ce_chunk = int(args.ce_chunk)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk, vocab=V, hidden=args.hidden, device=device, world=world, alloc_wgrad=True
        )
        mtp_cap = int(args.mtp_cap)
        mtp_ws = (
            CK.DenseBF16CEWorkspace(
                chunk=max(256, mtp_cap), vocab=V, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
            )
            if use_mtp
            else None
        )
        mtp_zero_amask = torch.zeros(max(1, mtp_cap), dtype=torch.float32, device=device)


        # ------------------------------------------------------------------ 6. Two-Phase Curriculum Loaders
        force_one = (args.sampler_mode == "sr37")
        resampler_main = DU.GoldenEpochResampler(
            p_inc_main, repo_ids_main, holdout_set, seed=args.seed, force_one_per_repo=force_one
        )
        resampler_cool = DU.GoldenEpochResampler(
            p_inc_cool, repo_ids_cool, holdout_set, seed=args.seed + 50000, force_one_per_repo=force_one
        )
        epoch_cache_main = {}
        epoch_cache_cool = {}


        _cool_ak = int(args.cool_argdense_k) if int(args.cool_argdense_k) > 0 else int(args.argdense_k)
        _ad_mode = str(args.argdense_mode).strip().lower()
        def pack_main(T_req: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, T_req, shard_of, eff_shards, resampler_main, sess_hashes,
                one_win_per_sess=bool(args.main_one_win),
                ctx_warmup=args.ctx_warmup,
                epoch=ep,
                layer_windows=layer_windows,
                window_jitter=bool(args.main_window_jitter),
                arg_cumsum=arg_cumsum,
                arg_block=arg_block,
                argdense_k=int(args.argdense_k),
                argdense_mode=_ad_mode,
                argdense_prop_eps=float(args.argdense_prop_eps),
                argdense_prop_gamma=float(args.argdense_prop_gamma),
                orphan_ramp_frac=float(args.orphan_ramp_frac),
            )

        def pack_cool(T_req: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
                one_win_per_sess=bool(args.cool_one_win),
                ctx_warmup=args.ctx_warmup,
                epoch=ep,
                layer_windows=layer_windows,
                window_jitter=False,
                arg_cumsum=arg_cumsum,
                arg_block=arg_block,
                argdense_k=_cool_ak,
                argdense_mode=_ad_mode,
                argdense_prop_eps=float(args.argdense_prop_eps),
                argdense_prop_gamma=float(args.argdense_prop_gamma),
                orphan_ramp_frac=float(args.orphan_ramp_frac),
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
            stages = [(base_T, base_B, max(1, int(args.stage3_grad_accum)) if bool(args.stage3_double) and not bool(args.prog_3stage) else 1, float(max(1, int(args.stage3_grad_accum))) if bool(args.stage3_double) and not bool(args.prog_3stage) else 1.0)]

        cur_stage = 0
        in_cool_phase = False
        cur_T, cur_B, cur_grad_accum, cur_batch_mult = stages[cur_stage]

        def make_loader(T_req, B_req, cool: bool, start_ep=0, start_frac=0.0):
            use_extra = extra_mgr if (extra_mgr is not None and (not cool or args.extra_cool_p_a > 0.0)) else None
            return DU.StageLoader(
                toks, cats_mmap, T_req, B_req, rank, world,
                data_seed=args.seed + (9000 if cool else 0),
                bos_id=bos_id, eos_id=eos_id,
                work_match_block=args.work_match_block,
                epoch_cache=epoch_cache_cool if cool else epoch_cache_main,
                pack_fn=pack_cool if cool else pack_main,
                start_ep=start_ep, start_frac=start_frac, autostart=True,
                extra_mgr=use_extra,
                orphan_ramp_frac=float(args.orphan_ramp_frac),
                orphan_ramp_lo=float(args.orphan_ramp_lo),
            )

        loader = make_loader(cur_T, cur_B, cool=False)
        head_works = []

        anneal_min_dead = (
            float(args.anneal_min_dead)
            if float(args.anneal_min_dead) >= 0.0
            else (1.0 if anneal_min >= 0.999 else max(0.25, float(anneal_min)))
        )
        anneal_min_src = (
            float(args.anneal_min_src)
            if float(args.anneal_min_src) >= 0.0
            else (1.0 if anneal_min >= 0.999 else 0.50)
        )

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
            tau_ctx_cur = (
                float(args.tau_ctx) * _reg_decay_scale(t_frac, args.tau_anneal_start, args.tau_anneal_end)
                if float(args.tau_ctx) > 0.0
                else 0.0
            )
            return af_dead, af_src, w6_cur, w7_cur, w_sys_cur, beta_conj_cur, lam2_cur, lam3_cur, tau_ctx_cur

        def run_step(
            micro_batches, lr_cur: float, adam_lr_cur: float, af_cur: float,
            mom_cd_cur: float, b2_cd_cur: float, t_frac_cur: float, batch_mult: float, pass_est: float,
        ):
            if not isinstance(micro_batches, list):
                micro_batches = [micro_batches]
            n_micro = len(micro_batches)
            inv_micro = 1.0 / float(n_micro)

            af_dead, af_src, w6_cur, w7_cur, w_sys_cur, beta_conj_cur, lam2_cur, lam3_cur, tau_ctx_cur = (
                compute_aux_schedules(t_frac_cur, af_cur, pass_est)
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
            fbh_scale_cur = _fball_head_scale_wsd(
                t_frac_cur, args.fball_head_final_scale, args.wsd_decay, args.min_lr_frac, args.decay_shape
            )
            if int(args.wd_emb_anneal) == 2:
                wd_emb_scale_cur = max(0.0, min(1.0, float(lr_cur) / max(1e-12, float(peak_lr))))
            elif int(args.wd_emb_anneal) == 1:
                wd_emb_scale_cur = max(0.0, min(1.0, 1.0 - float(t_frac_cur)))
            else:
                wd_emb_scale_cur = 1.0

            prep = []
            w_tot_sum_acc = torch.zeros((), dtype=torch.float32, device=device)
            w2_sum_acc = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum_acc = torch.zeros((), dtype=torch.float32, device=device)

            for batch_tuple in micro_batches:
                ids, cu, mx, _, _, tgt, cat_tgt, valid, cat_in, _ = batch_tuple
                vf = (valid.to(torch.float32) * (1.0 / 255.0)) if valid.dtype == torch.uint8 else valid.to(torch.float32)
                valid_b = (valid > 0) if valid.dtype == torch.uint8 else valid
                cat_idx = cat_tgt.long()
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 16) | (cat_tgt == 17)).to(torch.float32) * vf
                tau_rows = (tau_ctx_cur * tau_cat_lut.index_select(0, cat_idx)) if tau_ctx_cur > 0.0 else None

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid_b
                    conj_tgt = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_tgt = None

                idx2 = idx3 = w2_sel = w3_sel = None
                if mtp_active:
                    N_loc = valid.shape[0]
                    if lam2_cur > 0.0 and N_loc >= 2:
                        valid2 = valid_b[:-1] & valid_b[1:]
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                        k2 = min(mtp_cap, N_loc - 1)
                        if bool(args.unbiased_mtp):
                            _, idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand), k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                        else:
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum_acc = w2_sum_acc + w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid_b[:-2] & valid_b[1:-1] & valid_b[2:]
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
                prep.append((ids, cu, mx, tgt, w_tot, a_mask, tau_rows, conj_tgt, idx2, w2_sel, idx3, w3_sel, tok_drop_mask))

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

            for m_i, (ids, cu, mx, tgt, w_tot, a_mask, tau_rows, conj_tgt, idx2, w2_sel, idx3, w3_sel, tok_drop_mask) in enumerate(prep):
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
                    inv_micro, (m_i > 0), (m_i == n_micro - 1),
                    tau_rows, float(args.floor_temp), model.head_bias, opt.head_bias_grad_buf,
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
                            inv_micro, False, False,
                            None, 0.05, model.head_bias,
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
                            inv_micro, False, False,
                            None, 0.05, model.head_bias,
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
                fball_head_scale=fbh_scale_cur,
                wd_emb_scale=wd_emb_scale_cur,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                for pg in mtp_opt.param_groups:
                    pg["lr"] = max(1e-5, adam_lr_cur * 1.5)
                torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
                mtp_opt.step()

            return loss_main_sum

        # ------------------------------------------------------------------ 7. Unclocked Compile Warmup + Collective-Safe Loop-Ckpt Probe
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

        fast_32k_mode = init_ckpt_mode
        stage3_64k_mode = "split" if init_ckpt_mode in ("auto", "split", "none") else init_ckpt_mode
        first_micro_batches = [loader.next(device) for _ in range(cur_grad_accum)]
        run_probe = (device.type == "cuda") or (os.environ.get("NANOTB_TEST_PROBE", "0") == "1")
        if run_probe:
            if device.type == "cuda":
                opt.warmup_compiled_helpers()

            def _make_probe_batch(n_loc: int, t_doc: int):
                n_loc = max(4, int(n_loc))
                t_step = max(2, min(int(t_doc), n_loc))
                starts = list(range(0, n_loc, t_step))
                if starts[-1] != n_loc:
                    starts.append(n_loc)
                p_ids = torch.randint(0, max(16, V - 32), (n_loc,), dtype=torch.int64, device=device)
                p_cu = torch.tensor(starts, dtype=torch.int32, device=device)
                p_mx = int(max(b - a for a, b in zip(starts[:-1], starts[1:])))
                p_tgt = torch.randint(0, max(16, V - 32), (n_loc,), dtype=torch.int64, device=device)
                p_cat = torch.full((n_loc,), 6, dtype=torch.uint8, device=device)
                p_val = torch.ones((n_loc,), dtype=torch.bool, device=device)
                p_cat_in = torch.full((n_loc,), 6, dtype=torch.uint8, device=device)
                return (p_ids, p_cu, p_mx, None, None, p_tgt, p_cat, p_val, p_cat_in, None)

            base_nloc = max(4, (max(world, int(args.batch)) // max(1, world)) * int(args.seq_len))
            # Warm Stage-0 microbatch if its `N_loc` differs from `base_nloc`
            if int(first_micro_batches[0][0].numel()) != base_nloc:
                model.loop_ckpt_mode = init_ckpt_mode
                run_step([first_micro_batches[0]], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()

            # Collective-safe preflight VRAM probe at true `base_nloc` (`32,768` tok/GPU across all stages when `stage3_grad_accum=2`)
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
                        print(f"[ckpt_probe] N_loc={base_nloc} uncheckpointed ('none') fits cleanly: max_peak={probe_t[1].item():.2f} GiB", flush=True)
                else:
                    fast_32k_mode = "split"
                    model.loop_ckpt_mode = "split"
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    if rank == 0:
                        print(f"[ckpt_probe] N_loc={base_nloc} falling back to Group-D 'split' loop ckpt (probe peak={probe_t[1].item():.2f} GiB)", flush=True)
            else:
                model.loop_ckpt_mode = fast_32k_mode
                run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            del probe_b32

            # Collective-safe preflight VRAM probe & warmup if any stage has `N_loc > base_nloc` (e.g. `stage3_grad_accum=1`)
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
                            print(f"[ckpt_probe] Stage-3 N_loc={max_stage_nloc} uncheckpointed ('none') fits cleanly: max_peak={s3n_t[1].item():.2f} GiB", flush=True)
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
                        if rank == 0:
                            print(f"[ckpt_probe] Stage-3 N_loc={max_stage_nloc} '{stage3_64k_mode}' fits cleanly: max_peak={s3_t[1].item():.2f} GiB", flush=True)
                    else:
                        stage3_64k_mode = "full"
                        model.loop_ckpt_mode = "full"
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        run_step([probe_b64], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        if rank == 0:
                            print(f"[ckpt_probe] Stage-3 N_loc={max_stage_nloc} falling back to 'full' loop ckpt (split peak={s3_t[1].item():.2f} GiB)", flush=True)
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


        # ------------------------------------------------------------------ 8. Clocked Training Loop (member-local budget)
        if is_last_member and args.max_steps == 0:
            rem_t = torch.tensor(
                [float(clock.total()) if rank == 0 else 0.0, float(time.perf_counter() - t_wall0) if rank == 0 else 0.0],
                dtype=torch.float32, device=device,
            )
            if use_ddp and world > 1:
                dist.broadcast(rem_t, src=0)
            clk_used, wall_used = float(rem_t[0].item()), float(rem_t[1].item())
            rem_clk = (raw_budget_s - post_res - clk_used) if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 1e9
            rem_wall = (float(args.target_train_wall) - post_res - wall_used) if float(args.target_train_wall) > 0.0 else 1e9
            budget_s = max(2.0, min(rem_clk, rem_wall))
        else:
            budget_s = max(2.0, float(m_budget_s))
        mc0_t = torch.tensor([float(clock.total()) if rank == 0 else 0.0], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(mc0_t, src=0)
        member_clock0 = float(mc0_t.item())
        if rank == 0:
            print(
                f"[m{mi}:{m_name}] start train_budget={budget_s:.1f}s clock0={member_clock0:.1f}s "
                f"seed={args.seed} loop_ckpt_32k={fast_32k_mode} holo={bool(args.use_holo_dual)} "
                f"hydra={bool(args.use_hydra_msconv_src)} ngram={bool(args.use_ngram_mem_src)} "
                f"emb_sqrtD={bool(args.emb_sqrtD)} ar_reset={bool(args.ar_reset_boundary)}",
                flush=True,
            )

        gap_eval_fracs = sorted(float(x) for x in args.gap_eval_fracs.split(",") if x.strip())
        next_gap_idx = 0
        gap_curve = []

        step = 0
        stage_steps = 0
        total_tokens = 0
        cool_pure_train_tokens = 0
        elapsed_s = 0.0
        avg_dt = 0.35 if int(args.loop_num_passes) <= 1 else 0.45
        last_sync_step = 0
        last_sync_tot = 0.0
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        bema_anchored = False
        t_loop0 = time.perf_counter()

        while True:
            done_t = torch.tensor([1 if clock.init().done else 0], dtype=torch.int32, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(done_t, op=dist.ReduceOp.MAX)
            if int(done_t.item()) != 0:
                break

            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T * cur_grad_accum
            if step == 1:
                micro_cur = first_micro_batches
                first_micro_batches = None
            else:
                micro_cur = [loader.next(device) for _ in range(cur_grad_accum)]

            # Ensure loop checkpointing mode matches per-GPU microbatch token count (`fast_32k_mode` for <=32K, `stage3_64k_mode` for >32K)
            model.loop_ckpt_mode = fast_32k_mode if ((cur_B * cur_T // max(1, world)) <= 32768) else stage3_64k_mode

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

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
                extra_mgr.set_t_frac(t_frac_sched)
                if in_cool_phase and args.extra_cool_p_a <= 0.0:
                    cool_pure_train_tokens += cur_B * cur_T * cur_grad_accum
                tr_toks_est = float(extra_mgr.toks_train * world + cool_pure_train_tokens)
                pass_est = tr_toks_est / float(est_toks_per_ep_main)
            else:
                pass_est = float(total_tokens) / float(est_toks_per_ep_main)

            loss_v = run_step(
                micro_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur,
                t_frac_sched, cur_batch_mult, pass_est,
            )

            if bool(args.use_swa) and (not bema_anchored) and t_frac_sched >= args.swa_mid_start:
                opt.capture_bema_anchor()
                bema_anchored = True
                if rank == 0:
                    print(f"[bema] captured anchor at step={step} tf={t_frac_sched:.3f}", flush=True)

            if bool(args.use_swa) and (step % max(1, int(args.swa_every)) == 0):
                if t_frac_sched >= args.swa_wide_start:
                    opt.update_swa("wide")
                if t_frac_sched >= args.swa_mid_start:
                    opt.update_swa("mid")
                if t_frac_sched >= args.swa_tight_start:
                    opt.update_swa("tight")
            if bool(args.pema_enable) and lr_cur > 0.0 and (step % max(1, int(args.pema_every)) == 0):
                if t_frac_sched >= float(args.pema_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(args.pema_gamma),
                        bank="pema",
                        t_origin=float(args.pema_start),
                    )
                if t_frac_sched >= float(args.pema2_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(args.pema2_gamma),
                        bank="pema2",
                        t_origin=float(args.pema2_start),
                    )
                if t_frac_sched >= float(args.pema3_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(args.pema3_gamma),
                        bank="pema3",
                        t_origin=float(args.pema3_start),
                    )

            go = clock.stop()

            est_elapsed = last_sync_tot + (step - last_sync_step) * avg_dt
            need_sync = (
                (step <= 5)
                or (step % 10 == 0)
                or (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and est_elapsed >= (budget_s - 2.0 * max(0.05, avg_dt)))
            )
            if need_sync:
                if rank == 0:
                    ctrl_t[0] = float(clock.total())
                if use_ddp and world > 1:
                    dist.broadcast(ctrl_t, src=0)
                elapsed_s = max(0.0, float(ctrl_t.item()) - member_clock0)
                if step > last_sync_step:
                    dt_win = (elapsed_s - last_sync_tot) / float(step - last_sync_step)
                    if dt_win > 0.0:
                        avg_dt = 0.6 * avg_dt + 0.4 * dt_win
                last_sync_step = step
                last_sync_tot = elapsed_s
                if (
                    extra_mgr is not None
                    and bool(args.extra_epoch_gate)
                    and args.max_steps == 0
                    and step >= 20
                    and avg_dt > 1e-4
                ):
                    toks_per_step = float(cur_B * cur_T * cur_grad_accum)
                    rem_steps = max(0.0, (budget_s - elapsed_s) / avg_dt)
                    e_proj = (float(total_tokens) + rem_steps * toks_per_step) / max(1.0, float(est_toks_per_ep_main))
                    fl = max(0.0, min(1.0, float(args.extra_epoch_floor)))
                    ep_scale = min(1.0, max(fl, fl + (1.0 - fl) * max(0.0, e_proj - 0.85) / 1.15))
                    extra_mgr.set_epoch_scale(ep_scale)

            t_frac_now = (
                float(step) / float(max(1, args.max_steps))
                if args.max_steps > 0
                else min(1.0, elapsed_s / max(1.0, budget_s))
            )

            # Stage progression (T/4 -> T/2 -> T) with Stage-3 OOM-safe guard
            want_stage = cur_stage
            if len(stages) == 3:
                if t_frac_now >= args.stage2_end:
                    want_stage = 2
                elif t_frac_now >= args.stage1_end:
                    want_stage = 1
            want_cool = bool(args.two_phase_curr) and (t_frac_now >= args.cool_phase_start) and (want_stage == len(stages) - 1)

            if (want_stage != cur_stage) or (want_cool != in_cool_phase):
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
                        f"[curr] step={step} tf={t_frac_now:.3f} stage={cur_stage} cool={in_cool_phase} "
                        f"B={cur_B}x{cur_grad_accum} T={cur_T} ckpt={fast_32k_mode if (cur_B * cur_T // max(1, world)) <= 32768 else stage3_64k_mode} "
                        f"passes={pass_est:.2f}",
                        flush=True,
                    )

            # Live seen_train vs unseen_val memorization-gap + equal-step milestones (3349, 4959 per 08:00 UTC note)
            is_eq_step = (step in (3349, 4959)) and (len(unseen_val_docs) > 0)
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
                rec = {
                    "step": step,
                    "tf": round(t_frac_now, 4),
                    "target_tf": target_f,
                    "equal_step_milestone": bool(is_eq_step),
                    "tokens": int(total_tokens),
                    "passes": round(pass_est, 3),
                    "seen_args_bpb": round(m_seen["args_bpb"], 6) if math.isfinite(m_seen["args_bpb"]) else None,
                    "unseen_args_bpb": round(m_unseen["args_bpb"], 6),
                    "gap": round(gap_v, 6) if math.isfinite(gap_v) else None,
                    "unseen_synth_bpb": round(m_unseen["synth_bpb"], 6),
                    "unseen_copy_bpb": round(m_unseen["copy_bpb"], 6),
                }
                gap_curve.append(rec)
                if rank == 0:
                    tag = f"[eq_step={step}]" if is_eq_step else "[gap]"
                    print(
                        f"{tag} step={step} tf={t_frac_now:.3f} toks={total_tokens / 1e9:.3f}B passes={pass_est:.2f} | "
                        f"seen={m_seen['args_bpb']:.5f} unseen={m_unseen['args_bpb']:.5f} "
                        f"gap={gap_v:+.5f} (synth={m_unseen['synth_bpb']:.5f} copy={m_unseen['copy_bpb']:.5f})",
                        flush=True,
                    )

            if rank == 0 and (step == 1 or step % args.log_every == 0 or step in (3349, 4959)):
                a_sum = float(args_stats_out[0].item())
                a_cnt = max(1e-6, float(args_stats_out[1].item()))
                tps = total_tokens / max(1e-3, time.perf_counter() - t_loop0)
                extra_tag = ""
                if extra_mgr is not None:
                    es = extra_mgr.stats()
                    extra_tag = f" mix={es['share_train']:.2f}/{es['share_a']:.2f}/{es['share_b']:.2f}(q={es['q_a']}/{es['q_b']})"
                print(
                    f"[m{mi} step {step:5d}] tf={t_frac_now:.3f} B={cur_B}x{cur_grad_accum} T={cur_T} cool={int(in_cool_phase)} "
                    f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                    f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M dt={avg_dt:.3f}s wall={elapsed_s:.1f}s",
                    flush=True,
                )

            stop_flag = False
            if args.max_steps > 0:
                stop_flag = step >= args.max_steps
            else:
                wall_hit = (args.target_train_wall > 0.0) and ((time.perf_counter() - t_wall0) >= max(2.0, args.target_train_wall - post_res))
                stop_flag = (not go) or bool(clock.init().done) or (elapsed_s >= budget_s) or (rank == 0 and wall_hit)
            sf_t = torch.tensor([1 if stop_flag else 0], dtype=torch.int32, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(sf_t, op=dist.ReduceOp.MAX)
            if int(sf_t.item()) != 0:
                break

        loader.stop()
        extra_stats = extra_mgr.stats() if extra_mgr is not None else None
        if extra_mgr is not None:
            extra_mgr.stop()
            if rank == 0:
                print(f"[extra] final rank-0 stats: {extra_stats}", flush=True)


        # ------------------------------------------------------------------ 9. Multi-Horizon Sphere-SWA + BEMA Selection on `val_sel`
        swa_clocked = not clock.init().done
        if swa_clocked:
            clock.start()
        try:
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
                            f"[swa_sel] {name:18s}: val_sel_args_bpb={res['args_bpb']:.5f} "
                            f"(synth={res['synth_bpb']:.5f} copy={res['copy_bpb']:.5f} ctx={res['ctx_bpb']:.5f})",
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
                    print(f"[swa_sel] WINNER={best_name} val_sel_args_bpb={best_val_sel:.5f}", flush=True)

            # Fold DualSurface bit-exactly before static temperature calibration & checkpoint save (`0.000s` eval overhead)
            model.fold_surface_weights_()
            if hasattr(model, "mark_weights_dirty"):
                model.mark_weights_dirty()

            best_tau = 1.0
            temp_cal_val_bpb = float("nan")
            temp_cal_base_bpb = float("nan")
            if len(val_sel_docs) > 0:
                best_tau, temp_cal_val_bpb, temp_cal_base_bpb = calibrate_static_temp_val_sel(
                    model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
                )
                if best_tau != 1.0:
                    with torch.no_grad():
                        model.lm_head.weight.mul_(1.0 / best_tau)
                        if model.head_bias is not None:
                            model.head_bias.mul_(1.0 / best_tau)
                    if hasattr(model, "mark_weights_dirty"):
                        model.mark_weights_dirty()
                if rank == 0:
                    print(
                        f"[temp_cal] tau*={best_tau:.3f} folded into lm_head.weight"
                        f"{'+head_bias' if model.head_bias is not None else ''} | "
                        f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                        f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f})",
                        flush=True,
                    )

            id_tau_info = {"enabled": bool(args.use_id_inv_tau), "accepted": False}
            if bool(args.use_id_inv_tau) and len(aux_fit_docs) > 0 and len(val_sel_docs) > 0:
                smoke_small = (device.type != "cuda") or (int(args.max_steps) > 0 and int(args.max_steps) <= 200)
                aux_fit_repos = [int(repo_ids_main[i]) if i < len(repo_ids_main) else int(i) for i in aux_fit_idx]
                s_vec, id_tau_info = fit_and_select_post_id_inv_tau(
                    model, aux_fit_docs, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id,
                    device, rank, world, use_ddp,
                    smoke_small=smoke_small,
                    force_accept=bool(smoke_small and args.id_tau_force_smoke),
                    fit_repos=aux_fit_repos,
                    rcap=float(args.id_tau_rcap),
                )
                id_tau_info["enabled"] = True
                if s_vec is not None:
                    model.register_buffer("id_inv_tau", s_vec.to(device=device, dtype=torch.float32).contiguous(), persistent=True)
                    model.id_inv_tau_mode = "post_logit"
                    model.c["use_id_inv_tau"] = True
                    model.c["id_inv_tau_mode"] = "post_logit"
                    model_cfg["use_id_inv_tau"] = True
                    model_cfg["id_inv_tau_mode"] = "post_logit"
                if rank == 0:
                    print(
                        f"[id_inv_tau] accepted={id_tau_info.get('accepted')} "
                        f"m*={id_tau_info.get('best_pseudo_m')} "
                        f"val_sel={id_tau_info.get('base_val_bpb')}->{id_tau_info.get('best_val_bpb')} "
                        f"(full={id_tau_info.get('gain_full_bpb')} even={id_tau_info.get('gain_even_bpb')} "
                        f"odd={id_tau_info.get('gain_odd_bpb')}) range=[{id_tau_info.get('s_min')},{id_tau_info.get('s_max')}] "
                        f"toks={id_tau_info.get('fit_tokens')} t={id_tau_info.get('fit_s')}s",
                        flush=True,
                    )

        finally:
            if swa_clocked:
                clock.stop()

        final_unseen = {}
        final_seen = {}
        final_gap = float("nan")
        if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
            final_unseen = eval_static_docs_bpb(
                model, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            final_seen = eval_static_docs_bpb(
                model, seen_train_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            final_gap = final_unseen["args_bpb"] - final_seen["args_bpb"]
            if rank == 0:
                print(
                    f"[final_gap] winner={best_name} tau={best_tau:.3f} | seen={final_seen['args_bpb']:.5f} "
                    f"unseen={final_unseen['args_bpb']:.5f} gap={final_gap:+.5f} "
                    f"(unseen_synth={final_unseen['synth_bpb']:.5f} unseen_copy={final_unseen['copy_bpb']:.5f})",
                    flush=True,
                )

        # Save member weights to disk immediately so GPU/CPU RAM is freed before the next member
        if use_ddp:
            dist.barrier()
        ckpt_name = "model.pt" if K_ens == 1 else f"member_{mi}.pt"
        ckpt_path = os.path.join(args.out, ckpt_name)

        def _save_member_weights():
            torch.save(model.state_dict(), ckpt_path)
            print(
                f"[m{mi}:{m_name}] saved {ckpt_name} | steps={step} toks={total_tokens:,} "
                f"winner={best_name} tau={best_tau:.3f} id_tau={bool(id_tau_info.get('accepted', False))} "
                f"member_clock={elapsed_s:.1f}s total_clock={float(clock.total()):.1f}s",
                flush=True,
            )
            return True

        _rank0_call_and_bcast(_save_member_weights, rank, use_ddp, label=f"save_member_{mi}")

        member_rec = {
            "index": int(mi),
            "name": str(m_name),
            "ckpt": ckpt_name,
            "model_cfg": model_cfg,
            "steps": int(step),
            "total_tokens": int(total_tokens),
            "passes_main_est": round(float(total_tokens) / float(est_toks_per_ep_main), 3),
            "member_clock_s": round(float(elapsed_s), 2),
            "n_params": int(n_params),
            "param_counts": pcounts,
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
            "id_inv_tau_accepted": bool(id_tau_info.get("accepted", False)),
            "id_inv_tau": id_tau_info,
            "val_sel_results": swa_results,
            "final_seen": final_seen,
            "final_unseen": final_unseen,
            "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
            "gap_curve": gap_curve,
            "extra_stats": extra_stats,
            "member_args": vars(args),
        }

        # Explicit GPU & dynamo cleanup before next heterogeneous member or ensemble calibration
        del model, opt, ce_ws, mtp_ws, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views
        del loader, extra_mgr, epoch_cache_main, epoch_cache_cool, resampler_main, resampler_cool
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        if (not is_last_member) and bool(args.compile) and device.type == "cuda":
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
        return member_rec

    # ------------------------------------------------------------------ 10. Sequential Member Training + OOS Ensemble Calibration + Save
    member_recs = []
    for mi, (m_name, m_args, wf) in enumerate(ens_specs):
        is_last = (mi == K_ens - 1)
        if args.max_steps > 0:
            m_budget_s = total_train_budget_s * float(wf)
        elif not is_last:
            m_budget_s = max(2.0, total_train_budget_s * float(wf))
        else:
            # Final member receives all remaining clock/wall budget cleanly
            rem_t = torch.tensor(
                [float(clock.total()) if rank == 0 else 0.0, float(time.perf_counter() - t_wall0) if rank == 0 else 0.0],
                dtype=torch.float32, device=device,
            )
            if use_ddp and world > 1:
                dist.broadcast(rem_t, src=0)
            clk_used, wall_used = float(rem_t[0].item()), float(rem_t[1].item())
            rem_clk = (raw_budget_s - post_res - clk_used) if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 1e9
            rem_wall = (float(args.target_train_wall) - post_res - wall_used) if float(args.target_train_wall) > 0.0 else 1e9
            m_budget_s = max(2.0, min(rem_clk, rem_wall))
        rec_m = _train_single_member(mi, m_name, m_args, m_budget_s, is_last_member=is_last)
        member_recs.append(rec_m)

    if use_ddp:
        dist.barrier()

    if K_ens == 1:
        r0 = member_recs[0]

        def _save_single_meta():
            t_tot = float(clock.total())
            cfg_out = {
                "model": r0["model_cfg"],
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
                "winner_swa": r0["winner_swa"],
                "static_temp_folded": float(r0["static_temp_folded"]),
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)

            meta_out = {
                "steps": int(r0["steps"]),
                "total_tokens": int(r0["total_tokens"]),
                "passes_main_est": r0["passes_main_est"],
                "clock_total_s": round(t_tot, 2),
                "wall_total_s": round(time.perf_counter() - t_wall0, 2),
                "n_params": int(r0["n_params"]),
                "param_counts": r0["param_counts"],
                "holdout_repo_overlap": int(repo_overlap),
                "winner_swa": r0["winner_swa"],
                "static_temp_folded": float(r0["static_temp_folded"]),
                "id_inv_tau_accepted": bool(r0["id_inv_tau_accepted"]),
                "id_inv_tau": r0["id_inv_tau"],
                "val_sel_results": r0["val_sel_results"],
                "final_seen": r0["final_seen"],
                "final_unseen": r0["final_unseen"],
                "final_gap": r0["final_gap"],
                "gap_curve": r0["gap_curve"],
                "extra_stats": r0["extra_stats"],
                "args": vars(args),
            }
            with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta_out, f, indent=2)
            print(
                f"[done] saved pure-static K=1 checkpoint to {args.out} | steps={r0['steps']} "
                f"toks={r0['total_tokens']:,} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
                flush=True,
            )
            return True

        _rank0_call_and_bcast(_save_single_meta, rank, use_ddp, label="save_single_meta")
    else:
        # Reload finished K members on all ranks for 2-fold OOS hybrid linear/PoE blend calibration
        ens_weights = [1.0 / float(K_ens)] * K_ens
        ens_beta_geo = 0.0
        ens_cal_info = {"enabled": False, "n_docs": int(len(val_sel_docs))}
        ens_final_unseen = {}
        ens_final_seen = {}
        ens_final_gap = float("nan")

        if len(val_sel_docs) > 0 or (len(unseen_val_docs) > 0 and len(seen_train_docs) > 0):
            eval_models = []
            try:
                for rm in member_recs:
                    ckpt_p = os.path.join(args.out, rm["ckpt"])
                    em = M._load_inkling_member(rm["model_cfg"], ckpt_p, device, precast_bf16=(device.type == "cuda"))
                    em.eval()
                    eval_models.append(em)
                if len(val_sel_docs) > 0:
                    ens_clocked = not clock.init().done
                    if ens_clocked:
                        clock.start()
                    try:
                        ens_weights, ens_beta_geo, ens_cal_info = calibrate_ensemble_oos(
                            eval_models, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id,
                            device, rank, world, use_ddp, beta_grid=ens_beta_grid,
                        )
                    finally:
                        if ens_clocked:
                            clock.stop()
                    if rank == 0:
                        print(
                            f"[ens_cal] adopt={ens_cal_info.get('enabled')} "
                            f"w={ens_cal_info.get('weights')} beta_geo={ens_cal_info.get('beta_geo')} | "
                            f"members={ens_cal_info.get('member_bpbs')} "
                            f"unif_lin={ens_cal_info.get('unif_linear_bpb')} "
                            f"oos={ens_cal_info.get('oos_tuned_bpb')} "
                            f"(gain={ens_cal_info.get('oos_gain_bpb')} "
                            f"f0={ens_cal_info.get('fold0_oos_gain_bpb')} f1={ens_cal_info.get('fold1_oos_gain_bpb')}) "
                            f"t={ens_cal_info.get('cal_s')}s",
                            flush=True,
                        )
                if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
                    ens_final_unseen = eval_ensemble_docs_bpb(
                        eval_models, ens_weights, ens_beta_geo,
                        unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                    )
                    ens_final_seen = eval_ensemble_docs_bpb(
                        eval_models, ens_weights, ens_beta_geo,
                        seen_train_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                    )
                    ens_final_gap = ens_final_unseen["args_bpb"] - ens_final_seen["args_bpb"]
                    if rank == 0:
                        print(
                            f"[ens_final_gap] w={[round(x, 3) for x in ens_weights]} beta_geo={ens_beta_geo:.2f} | "
                            f"seen={ens_final_seen['args_bpb']:.5f} unseen={ens_final_unseen['args_bpb']:.5f} "
                            f"gap={ens_final_gap:+.5f} (synth={ens_final_unseen['synth_bpb']:.5f} copy={ens_final_unseen['copy_bpb']:.5f})",
                            flush=True,
                        )
            finally:
                del eval_models
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        def _save_ens_meta():
            t_tot = float(clock.total())
            ens_members_cfg = [
                {
                    "name": rm["name"],
                    "checkpoint": rm["ckpt"],
                    "model": rm["model_cfg"],
                    "winner_swa": rm["winner_swa"],
                    "static_temp_folded": float(rm["static_temp_folded"]),
                }
                for rm in member_recs
            ]
            cfg_out = {
                "ensemble": {
                    "members": ens_members_cfg,
                    "weights": [float(x) for x in ens_weights],
                    "beta_geo": float(ens_beta_geo),
                    "taus": [1.0] * K_ens,
                },
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)

            tot_steps = sum(int(rm["steps"]) for rm in member_recs)
            tot_tokens = sum(int(rm["total_tokens"]) for rm in member_recs)
            tot_params = sum(int(rm["n_params"]) for rm in member_recs)
            meta_out = {
                "ensemble_k": int(K_ens),
                "ensemble_spec": str(args.ensemble_spec),
                "ensemble_weights": [float(x) for x in ens_weights],
                "ensemble_beta_geo": float(ens_beta_geo),
                "ensemble_cal": ens_cal_info,
                "ens_final_seen": ens_final_seen,
                "ens_final_unseen": ens_final_unseen,
                "ens_final_gap": round(ens_final_gap, 6) if math.isfinite(ens_final_gap) else None,
                "steps_total": int(tot_steps),
                "total_tokens": int(tot_tokens),
                "clock_total_s": round(t_tot, 2),
                "wall_total_s": round(time.perf_counter() - t_wall0, 2),
                "n_params_total": int(tot_params),
                "holdout_repo_overlap": int(repo_overlap),
                "members": member_recs,
                "args": vars(args),
            }
            with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta_out, f, indent=2)
            print(
                f"[done] saved pure-static K={K_ens} ensemble checkpoint to {args.out} | "
                f"steps={tot_steps} toks={tot_tokens:,} w={[round(x, 3) for x in ens_weights]} "
                f"beta_geo={ens_beta_geo:.2f} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
                flush=True,
            )
            return True

        _rank0_call_and_bcast(_save_ens_meta, rank, use_ddp, label="save_ens_meta")

    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and tmp_dir.startswith("/tmp"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
