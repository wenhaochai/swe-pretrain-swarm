"""Group C Pure-Static Scaled `Inkling 2 Mini` + Group D 6-Kernel Stack + Extra Curriculum Flagship Trainer (`sr-67/exp07`).

Pure static neural causal LM (`test_time_adaptation=false`).
Strictly from scratch on `--data` (`/data/train` + `/data/train/extra`), strictly causal & stateless, zero copy/pointer add-ons.

Core stack:
  1. Trunk (`08:00` + `13:30 UTC` owner directives): Scaled `D=1024, inter=3072` Unlooped `Inkling 2 Mini`
     (`layers=18, loop_num_passes=1`, `5:1` sliding-1024 : full-32K attention = `15` W=1024 + `3` Full-32K at `5,11,17`,
     causal `<eos>`-isolated 4-tap static/dynamic K/V + post-attn/MLP short convolutions, 1,024-tap input-conditioned
     relative-lag bias + learned sinks + L2 QK/Rel clip, 6-block `BlockAttnRes`, and `<eos>`-isolated Bigram `Smear`;
     also supports `loop_num_passes > 1` with `MessageGate` + Split-Attention Loop Checkpointing).
  2. Group D SM90 Exact-Equivalence 7-Module Stack:
     - `docmeta.py` (`sr-54`), `ordered_mix.py` (`sr-55`), `inkling_attnres.py` (`sr-71`), `inkling_static_sconv.py` (`sr-54`),
       `inkling_sconv.py` (`sr-71`), `inkling_attn_fused.py` (`sr-72` + step-cached `_block_bounds`), and collective-safe
       Stage-2/Stage-3 VRAM preflight (`none -> split -> full`).
  3. Optimizer & Schedule (`10:00 UTC` owner confirmation):
     - ZeRO-1 `ShardedInklingMuonH` (norm-preserving PolarExpress-NorMuonH across 6 canonical shape buckets +
       8x-sharded `RowEq-AdamH` on `lm_head` + zero-copy flat Adam on `embed` & 1D/3D params) + Linear WSD (`0.78`).
  4. Data, Tokenization & Post-Training:
     - `IsoHomoCopyTikTok` (`V=32,768`) + `SystemBodyMacro` + `AtomicThinkMixin` + `IBD-Mask` + `CtxHomoConj` + `Unbiased-MTP`,
     - Two-tier `/data/train/extra/` streaming `Pretrain -> Midtrain -> 100% /data/train Cooldown` (`ExtraCurriculumManager`)
       + two-phase `tmsars` anti-memorization curriculum,
     - Compile-away `DualSurface` (`fold_surface_weights_()`) + Multi-Horizon `Sphere-SWA` / `BEMA` + static `1/tau*` fold
       + `meta`-device zero-alloc `load()`.
"""
import os
import tempfile

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
for _sub in ("tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_sub}", mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = f"{_jit_root}/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
tempfile.tempdir = f"{_jit_root}/tmp"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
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
    # Scaled Inkling 2 Mini trunk architecture (`13:30 UTC` owner direction: `loop_num_passes=1`, `18L` = 15 W1024 + 3 Full32K)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=6)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=5)
    ap.add_argument("--ar_reset_boundary", type=int, default=0, help="Reset residual stream at BlockAttnRes boundaries (0=unbroken, Wave 8/8b 3/3 winner)")
    ap.add_argument("--loop_start", type=int, default=6)
    ap.add_argument("--loop_end", type=int, default=18)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--loop_ckpt", type=str, default="auto", choices=["auto", "split", "full", "none"])
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1, help="SublayerScale(2.0, 0.5) super-additive with DCT-II Fourier-FA3 (Wave 8/8b 3/3 winner)")
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--use_holo_dual", type=int, default=1, help="HoloDual <eos>-isolated 4-rate causal EMA + 4 (D,D) Muon projs + depth src 0 (Wave 8/8b 3/3 winner)")
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=0)
    ap.add_argument("--use_pve6", type=int, default=1, help="Full-32K TokenVE on full-attention layers (Wave 9d/9e: 3/3 stacked with BoundaryLexMixV & Skip2)")
    # NextTransformer + SplitBand + Args-lse0 Head Bias modular features (exp08 — 4/5-5/5-seed unseen-repo winners ONLY)
    ap.add_argument("--use_q_canon", type=int, default=0)
    ap.add_argument("--use_mlp_canon", type=int, default=1)
    ap.add_argument("--canon_lr_scale", type=float, default=3.0)
    ap.add_argument("--use_hydra_mem", type=int, default=0)
    ap.add_argument("--hydra_ngram_ns", type=str, default="2,3")
    ap.add_argument("--hydra_table_sizes", type=str, default="4093,4099")
    ap.add_argument("--hydra_embed_dim", type=int, default=128)
    ap.add_argument("--hydra_canon_ids", type=int, default=1)
    ap.add_argument("--use_hydra_out", type=int, default=1, help="Pure-static causal hashed 2/3(/4)+skip2-gram output residual before lm_head (Wave 9b/9e: -0.0315 args, 3/3)")
    ap.add_argument("--hydra_out_primes", type=str, default="32749,32719,32717")
    ap.add_argument("--hydra_out_skip2_prime", type=int, default=32713, help="Causal skip-2-gram (tok, prev2) hash prime (Wave 9e native: -0.00543 args, 0=off)")
    ap.add_argument("--hydra_out_dim", type=int, default=64)
    ap.add_argument("--hydra_out_gate_init", type=float, default=0.25)
    ap.add_argument("--hydra_out_canon_ids", type=int, default=0)
    ap.add_argument("--hydra_out_member_diversity", type=int, default=1, help="Give K>1 ensemble members disjoint coprime HydraOut tables (m0:raw234+s2, m1:canon23+s2, m2:coprime-raw234+s2)")
    ap.add_argument("--use_split_band_attn", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64, help="Exact near-band taps for DCT-II Split-Band FA3 (0=disabled, 64=H100 optimal)")
    ap.add_argument("--fourier_rel_freqs", type=int, default=32, help="Orthonormal DCT-II cosine modes for mid-band [near, 1024) FA3 (hd_aug=64+2*32=128)")
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--lexmix_every", type=int, default=6)
    ap.add_argument("--lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--use_full_xsa", type=int, default=1, help="Exact per-head Value-Self-Exclusion on Full-32K layers (Wave 3A: 2/2 seeds, -0.00238 BPB)")
    ap.add_argument("--mlp_x0_scale", type=float, default=0.0)
    ap.add_argument("--mlp_x0_learnable", type=int, default=0)
    ap.add_argument("--use_args_head_bias", type=int, default=1)
    ap.add_argument("--args_bias_mpt", type=float, default=8.0)
    ap.add_argument("--head_bias_alpha", type=float, default=1.0, help="Args-vs-all blend for head_bias (Wave 2: 1.0 ao_s111 beats 0.85 mix85_s20 2/2 on tool_args)")
    ap.add_argument("--head_bias_eps", type=float, default=-1.0, help="Uniform proportional smoothing eps for head_bias (<0 uses ao_s111 1/(mpt+1))")
    ap.add_argument("--head_resbias_cv", type=int, default=1, help="2-fold repo-disjoint CV Empirical-Bayes residual head_bias calibration (sr-37 Round-17)")
    ap.add_argument("--temp_cal_2d", type=int, default=1, help="2D (alpha*W@h + beta*head_bias) static readout calibration folded into lm_head/head_bias (Wave 7)")
    ap.add_argument("--id_inv_tau_cv", type=int, default=1, help="2-fold repo-disjoint CV repo-capped prev-id static temperature table id_inv_tau[prev_id] (Wave 7: -0.02185 BPB K=3 ens)")
    ap.add_argument("--id_inv_tau_cap", type=float, default=4.0, help="Per-repo (doc, prev_id) evidence cap for id_inv_tau calibration")
    # Optimizer & Linear WSD schedule (matching 10:00 UTC owner confirmation & sr-69 equal-steps winner)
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
    ap.add_argument("--emb_wd", type=float, default=0.02)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # DualSurface + Anti-Memorization Regularizers
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=2e-4)
    ap.add_argument("--neftune_eta", type=float, default=0.03)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.02)
    ap.add_argument("--head_drop", type=float, default=0.02)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--reg_anneal_start", type=float, default=0.50)
    ap.add_argument("--reg_anneal_end", type=float, default=0.70)
    # Group C: Two-Tier Streaming `/data/train/extra/` Pretrain -> Midtrain -> 100%-Target Cooldown
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_dir", type=str, default="", help="Defaults to <data>/extra if empty")
    ap.add_argument("--extra_a_subsets", type=str, default="auto")
    ap.add_argument("--extra_b_subsets", type=str, default="auto")
    ap.add_argument("--extra_p_a", type=float, default=0.30)
    ap.add_argument("--extra_p_b", type=float, default=0.22)
    ap.add_argument("--extra_mid_start", type=float, default=0.62)
    ap.add_argument("--extra_cool_start", type=float, default=0.78)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_b_res0_prob", type=float, default=0.0)
    ap.add_argument("--extra_b_unk_prob", type=float, default=0.5)
    ap.add_argument("--extra_a_r2_prob", type=float, default=0.25)
    ap.add_argument("--extra_b_r2_prob", type=float, default=0.05)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_dedup_train_res1", type=int, default=1, help="Skip extra/ prompts whose CRC32 matches a resolved==1 primary train prompt (sr-35/exp13)")
    ap.add_argument("--extra_args_scale", type=float, default=1.00)
    ap.add_argument("--extra_src_scale", type=float, default=1.00)
    ap.add_argument("--extra_style_scale", type=float, default=1.00)
    ap.add_argument("--extra_ctx_scale", type=float, default=1.00)
    ap.add_argument("--extra_sys_scale", type=float, default=0.00)
    # Two-Phase Anti-Memorization Data Curriculum + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.78)
    ap.add_argument("--main_one_win", type=int, default=0)
    ap.add_argument("--main_window_jitter", type=int, default=1)
    ap.add_argument("--argdense_qmc", type=int, default=1, help="Wave 9c prop_argdense Weyl-QMC windowing (-0.1403 BPB, 3/3)")
    ap.add_argument("--argdense_gamma", type=float, default=1.5)
    ap.add_argument("--argdense_alpha", type=float, default=0.03)
    ap.add_argument("--main_tier_a_frac", type=float, default=0.94)
    ap.add_argument("--main_repo_alpha", type=float, default=0.25)
    ap.add_argument("--main_res0_rel", type=float, default=0.80)
    ap.add_argument("--main_dup_rel", type=float, default=0.35)
    ap.add_argument("--main_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--cool_one_win", type=int, default=0)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.58)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.25)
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
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.25)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Multi-Horizon Sphere-SWA + EDM2 Power-EMA + BEMA + Internal Seen/Unseen Gap Tracking
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.78)
    ap.add_argument("--swa_mid_start", type=float, default=0.84)
    ap.add_argument("--swa_tight_start", type=float, default=0.91)
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.15)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema2_start", type=float, default=0.35)
    ap.add_argument("--pema2_gamma", type=float, default=1.94)
    ap.add_argument("--pema3_start", type=float, default=0.78)
    ap.add_argument("--pema3_gamma", type=float, default=2.50)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--val_sel_docs", type=int, default=48)
    ap.add_argument("--unseen_val_docs", type=int, default=16)
    ap.add_argument("--seen_train_docs", type=int, default=16)
    ap.add_argument("--gap_eval_fracs", type=str, default="0.50,0.90")
    # Kernels, Ensemble & Wall-Clock Controller (6h = 21600s Group C Heterogeneous Inkling 2 Mini Ensemble)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument(
        "--ensemble_spec",
        type=str,
        default="12x1536x4608x24x4x64@0.34,18x1024x3072x16x4x64@0.33,24x1024x3072x16x4x64@0.33",
        help="Comma-separated LxDxIxHxKVxHD@frac heterogeneous Inkling specs (empty = single model from --layers/--hidden/...)",
    )
    ap.add_argument("--member_post_s", type=float, default=55.0, help="Estimated post-training calibration/save seconds per member")
    ap.add_argument("--ens_tau_cal", type=int, default=1, help="Sweep joint ensemble temperature tau_ens on val_sel_docs after simplex fit")
    ap.add_argument("--target_train_wall", type=float, default=21100.0)
    ap.add_argument("--post_reserve_s", type=float, default=120.0)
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
                    cat_t = torch.from_numpy(w_cats[t_start:L] & 0x0F).to(device=device, dtype=torch.uint8)
                    inp_prev = ids_flat[t_start - 1 : L - 1]
                    valid = (inp_prev != eos_id) & (tgt != eos_id)
                    nll = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
                    b_add = (
                        model.head_bias.detach().float().view(1, -1)
                        if (model.head_bias is not None and bool(model.head_bias.any().item()))
                        else None
                    )
                    s_t = getattr(model, "id_inv_tau", None)
                    id_sc = (
                        s_t.detach().float().contiguous()
                        if (s_t is not None and bool((s_t.float() - 1.0).abs().max().item() > 1e-6))
                        else None
                    )
                    for c0 in range(0, tgt.shape[0], 4096):
                        c1 = min(tgt.shape[0], c0 + 4096)
                        logits_c = (h_pred[c0:c1] @ W.t()).float()
                        if b_add is not None:
                            logits_c.add_(b_add)
                        if id_sc is not None:
                            logits_c.mul_(id_sc.index_select(0, inp_prev[c0:c1]).unsqueeze(-1))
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
def calibrate_static_2d_lp_val_sel(
    model: M.Inkling2Mini,
    doc_slices,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    use_2d: bool = True,
):
    """Single-pass unseen-repo (`val_sel`) 2D (`alpha * (W@h) + beta * head_bias`) static calibration.

    Strictly generalizes 1D temperature (`beta_rel=1.00`); folds `(alpha*, beta*)` into `lm_head.weight`
    and `head_bias` with `0.000s` inference overhead.
    """
    alphas = (0.76, 0.82, 0.88, 0.93, 0.97, 1.00, 1.04, 1.09, 1.15, 1.22)
    was_train = model.training
    model.eval()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    b_add = (
        model.head_bias.detach().float().view(1, -1)
        if (model.head_bias is not None and bool(model.head_bias.any().item()))
        else None
    )
    betas_rel = (0.0, 0.45, 0.70, 0.85, 1.00, 1.15, 1.35, 1.65) if (use_2d and b_add is not None) else (1.00,)
    n_a, n_b = len(alphas), len(betas_rel)
    S = max(1, seq_len // 2)
    nll_grid = torch.zeros((n_a, n_b), dtype=torch.float64, device=device)
    tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)

    for j in range(rank, len(doc_slices), max(1, world)):
        d_toks, d_cats = doc_slices[j]
        L_doc = len(d_toks)
        if L_doc < 2:
            continue
        prev = 0
        start = 0
        while True:
            end = min(L_doc, start + seq_len)
            w_toks = d_toks[start:end]
            w_cats = d_cats[start:end]
            T_w = len(w_toks)
            if T_w >= 2:
                ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
                cats_t = torch.from_numpy(w_cats & 0x0F).to(device=device, dtype=torch.long)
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
                        tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                        na = tgt_a.numel()
                        for c0 in range(0, na, 1024):
                            c1 = min(na, c0 + 1024)
                            base_lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                            tc = tgt_a[c0:c1]
                            for ai, a in enumerate(alphas):
                                ab = base_lg * float(a)
                                if b_add is None:
                                    nll_grid[ai, 0] += F.cross_entropy(ab, tc, reduction="sum").to(torch.float64)
                                else:
                                    for bi, br in enumerate(betas_rel):
                                        beta = float(a) * float(br)
                                        lg_ab = ab if beta == 0.0 else (ab + b_add * beta)
                                        nll_grid[ai, bi] += F.cross_entropy(lg_ab, tc, reduction="sum").to(torch.float64)
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
        dist.broadcast(nll_grid, src=0)
        dist.broadcast(tot_bytes, src=0)
    if was_train:
        model.train()

    tb = float(tot_bytes[0].item())
    if tb <= 0.0:
        return 1.0, 1.0, float("nan"), float("nan")
    inv_ln2 = 1.0 / math.log(2.0)
    bpbs = (nll_grid.cpu().numpy() * inv_ln2) / tb
    ai_1 = alphas.index(1.00)
    bi_1 = betas_rel.index(1.00)
    bpb_1 = float(bpbs[ai_1, bi_1])
    flat_i = int(np.argmin(bpbs))
    best_ai, best_bi = divmod(flat_i, n_b)
    best_bpb = float(bpbs[best_ai, best_bi])
    if best_bpb < bpb_1 - 1e-5:
        a_star = float(alphas[best_ai])
        b_star = a_star * float(betas_rel[best_bi])
        return a_star, b_star, best_bpb, bpb_1
    return 1.0, 1.0, bpb_1, bpb_1


@torch.no_grad()
def calibrate_head_resbias_cv_unseen(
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
    """2-fold repo-disjoint CV Empirical-Bayes post-hoc residual `head_bias` calibration (sr-37 Round-17).

    Evaluates `delta_b_i = alpha * ln[(O_i + lam) / (E_i + lam)]` (zero-mean centered, clamped `[-4, 4]`)
    across strictly repo-disjoint folds of `val_sel_docs`. Activates ONLY if 2-fold CV strictly improves
    over identity (`inv_tau`-only) by `>= 5e-5` BPB, refits on all `val_sel_docs`, broadcasts bit-identically
    across DDP ranks, and returns `db_full` to be folded into `model.head_bias` (`0.000s` inference overhead).
    """
    t0 = time.perf_counter()
    n_docs = len(doc_slices)
    if n_docs < 4:
        return None, {"active": False, "reason": "too_few_docs", "n_docs": n_docs}

    cands = (
        (0.0, 0.0),    # 0: identity (inv_tau only)
        (0.50, 1.0),   # 1: sr-37 Round-17 H2 winner (-0.03500 vs inv_tau, 3/3)
        (0.50, 5.0),   # 2: conservative shrinkage
        (0.35, 5.0),   # 3: damped shrinkage
        (0.50, 15.0),  # 4: strong shrinkage
        (0.75, 2.0),   # 5: stronger step for denser held-out eval
    )
    K = len(cands)
    V = int(model.lm_head.weight.shape[0])
    was_train = model.training
    model.eval()
    try:
        W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
        b_add = (
            model.head_bias.detach().float().view(1, -1)
            if (model.head_bias is not None and bool(model.head_bias.any().item()))
            else None
        )
        S = max(1, seq_len // 2)
        my_items = []
        w_eff = max(1, world)
        for idx in range(n_docs):
            if (idx % w_eff) == rank:
                fold = ((idx // w_eff) % 2) if (n_docs >= 2 * w_eff) else (idx % 2)
                my_items.append((fold, doc_slices[idx]))

        # Pass 1: accumulate FP64 (O_A, E_A) and (O_B, E_B) on <tool_args> positions
        OE = torch.zeros((4, V), dtype=torch.float64, device=device)
        for fold, (d_toks, d_cats) in my_items:
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            row_O = 0 if fold == 0 else 2
            row_E = 1 if fold == 0 else 3
            prev = 0
            start = 0
            while True:
                end = min(L_doc, start + seq_len)
                w_toks = d_toks[start:end]
                w_cats = d_cats[start:end]
                T_w = len(w_toks)
                if T_w >= 2:
                    ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
                    cats_t = torch.from_numpy(w_cats & 0x0F).to(device=device, dtype=torch.long)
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
                            na = tgt_a.numel()
                            for c0 in range(0, na, 1024):
                                c1 = min(na, c0 + 1024)
                                lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                                if b_add is not None:
                                    lg.add_(b_add)
                                tc = tgt_a[c0:c1]
                                probs = torch.softmax(lg, dim=-1)
                                OE[row_E].add_(probs.sum(dim=0, dtype=torch.float64))
                                OE[row_O].scatter_add_(0, tc, torch.ones_like(tc, dtype=torch.float64))
                prev = end
                if end >= L_doc:
                    break
                start += S

        if use_ddp and world > 1:
            dist.all_reduce(OE, op=dist.ReduceOp.SUM)
            dist.broadcast(OE, src=0)

        O_A, E_A, O_B, E_B = OE[0], OE[1], OE[2], OE[3]
        if float(O_A.sum().item()) < 64.0 or float(O_B.sum().item()) < 64.0:
            return None, {
                "active": False,
                "reason": "too_few_arg_toks",
                "nA": int(O_A.sum().item()),
                "nB": int(O_B.sum().item()),
            }

        def _make_db(O_v, E_v, alpha, lam):
            if alpha <= 0.0:
                return None
            db = float(alpha) * torch.log((O_v + float(lam)) / (E_v + float(lam)))
            db = db - db.mean()
            return db.clamp(-4.0, 4.0).to(dtype=torch.float32)

        db_A = [_make_db(O_A, E_A, a, l) for (a, l) in cands]
        db_B = [_make_db(O_B, E_B, a, l) for (a, l) in cands]

        # Pass 2: exact 2-fold repo-disjoint CV across all K candidates in one pass
        tot_nlls = torch.zeros(K, dtype=torch.float64, device=device)
        tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)
        for fold, (d_toks, d_cats) in my_items:
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            dbs = db_B if fold == 0 else db_A
            prev = 0
            start = 0
            while True:
                end = min(L_doc, start + seq_len)
                w_toks = d_toks[start:end]
                w_cats = d_cats[start:end]
                T_w = len(w_toks)
                if T_w >= 2:
                    ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
                    cats_t = torch.from_numpy(w_cats & 0x0F).to(device=device, dtype=torch.long)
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
                            tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                            na = tgt_a.numel()
                            for c0 in range(0, na, 1024):
                                c1 = min(na, c0 + 1024)
                                lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                                if b_add is not None:
                                    lg.add_(b_add)
                                tc = tgt_a[c0:c1]
                                logit_t = lg.gather(1, tc[:, None])[:, 0]
                                tot_nlls[0] += (torch.logsumexp(lg, dim=-1) - logit_t).to(torch.float64).sum()
                                for k_i in range(1, K):
                                    dbk = dbs[k_i]
                                    nll_k = torch.logsumexp(lg + dbk, dim=-1) - (logit_t + dbk.index_select(0, tc))
                                    tot_nlls[k_i] += nll_k.to(torch.float64).sum()
                prev = end
                if end >= L_doc:
                    break
                start += S

        stats = torch.cat((tot_nlls, tot_bytes), dim=0)
        if use_ddp and world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            dist.broadcast(stats, src=0)
        all_bytes = int(round(float(stats[-1].item())))
        if all_bytes <= 0:
            return None, {"active": False, "reason": "zero_bytes"}
        scale_bpb = 1.0 / (math.log(2.0) * float(all_bytes))
        cv_bpbs = [float(stats[k_i].item()) * scale_bpb for k_i in range(K)]
        base_cv = cv_bpbs[0]
        best_k = min(range(K), key=lambda k_i: cv_bpbs[k_i])
        cand_map = {f"a{a:.2f}_l{l:.0f}": round(cv_bpbs[k_i], 6) for k_i, (a, l) in enumerate(cands)}
        info = {
            "active": False,
            "n_docs": n_docs,
            "bytes": all_bytes,
            "base_cv_bpb": round(base_cv, 6),
            "best_cv_bpb": round(cv_bpbs[best_k], 6),
            "delta_cv_bpb": round(cv_bpbs[best_k] - base_cv, 6),
            "chosen": {"alpha": cands[best_k][0], "lam": cands[best_k][1]},
            "cv_cands": cand_map,
            "eval_s": round(time.perf_counter() - t0, 2),
        }
        if all_bytes >= 2048 and best_k > 0 and cv_bpbs[best_k] < base_cv - 5e-5:
            a_star, l_star = cands[best_k]
            db_full = _make_db(O_A + O_B, E_A + E_B, a_star, l_star)
            if use_ddp and world > 1:
                dist.broadcast(db_full, src=0)
            info["active"] = True
            info["db_std"] = round(float(db_full.std().item()), 4)
            info["db_max_abs"] = round(float(db_full.abs().max().item()), 4)
            return db_full, info
        return None, info
    finally:
        if was_train:
            model.train()


@torch.no_grad()
def calibrate_id_inv_tau_cv_unseen(
    model: M.Inkling2Mini,
    doc_slices,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    repo_cap: float = 4.0,
    canon_lut: torch.Tensor | None = None,
):
    """2-fold repo-disjoint CV repo-capped Empirical-Bayes prev-id temperature scaling (`id_inv_tau[prev_id]`),
    competing flat shrinkage vs 2-level hierarchical canonical-surface pooling (`canon_lut`, sr-01 #f222cdd 12/12).

    100% static, strictly causal (`prev_id = x_t`), strictly stateless (frozen `[V]` fp32 table).
    Wave 7 strictly unseen-repo ablation: `-0.02141 BPB` (6/6 single) & `-0.02185 BPB` (2/2 K=3 ens) over ResBias.
    """
    t0 = time.perf_counter()
    n_docs = len(doc_slices)
    if n_docs < 4:
        return None, {"active": False, "reason": "too_few_docs", "n_docs": n_docs}

    # Tuple: (eta, lam_tok, lam_grp, lo, hi); lam_grp <= 0 => flat EB toward 1.0, lam_grp > 0 => hierarchical EB via canon_lut
    cands = [
        (0.0, 1.0, 0.0, 1.0, 1.0),
        (0.5, 16.0, 0.0, 0.65, 1.50),
        (0.5, 32.0, 0.0, 0.65, 1.50),
        (0.8, 32.0, 0.0, 0.60, 1.65),
        (0.8, 64.0, 0.0, 0.60, 1.65),
        (1.0, 64.0, 0.0, 0.55, 1.75),
        (1.0, 128.0, 0.0, 0.55, 1.75),
    ]
    canon_dev = None
    if canon_lut is not None:
        canon_dev = torch.as_tensor(canon_lut, dtype=torch.long, device=device).reshape(-1)
        if canon_dev.numel() == int(model.lm_head.weight.shape[0]):
            cands.extend([
                (0.8, 32.0, 32.0, 0.60, 1.65),
                (0.8, 64.0, 32.0, 0.60, 1.65),
                (0.8, 64.0, 64.0, 0.60, 1.65),
                (1.0, 64.0, 32.0, 0.55, 1.75),
                (1.0, 128.0, 64.0, 0.55, 1.75),
                (1.0, 128.0, 128.0, 0.55, 1.75),
            ])
        else:
            canon_dev = None
    K = len(cands)
    V = int(model.lm_head.weight.shape[0])
    was_train = model.training
    model.eval()
    try:
        W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
        b_add = (
            model.head_bias.detach().float().view(1, -1)
            if (model.head_bias is not None and bool(model.head_bias.any().item()))
            else None
        )
        S = max(1, seq_len // 2)
        my_items = []
        w_eff = max(1, world)
        for idx in range(n_docs):
            if (idx % w_eff) == rank:
                fold = ((idx // w_eff) % 2) if (n_docs >= 2 * w_eff) else (idx % 2)
                my_items.append((fold, doc_slices[idx]))

        GH = torch.zeros((4, V), dtype=torch.float64, device=device)
        tok_counts = torch.zeros(2, dtype=torch.float64, device=device)
        for fold, (d_toks, d_cats) in my_items:
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            row_G = 0 if fold == 0 else 2
            row_H = 1 if fold == 0 else 3
            cnt_doc = torch.zeros(V, dtype=torch.float64, device=device)
            g_doc = torch.zeros(V, dtype=torch.float64, device=device)
            h_doc = torch.zeros(V, dtype=torch.float64, device=device)
            prev = 0
            start = 0
            while True:
                end = min(L_doc, start + seq_len)
                w_toks = d_toks[start:end]
                w_cats = d_cats[start:end]
                T_w = len(w_toks)
                if T_w >= 2:
                    ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
                    cats_t = torch.from_numpy(w_cats & 0x0F).to(device=device, dtype=torch.long)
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
                            inp_a = inp_prev.index_select(0, idx_a)
                            na = tgt_a.numel()
                            tok_counts[fold] += float(na)
                            for c0 in range(0, na, 1024):
                                c1 = min(na, c0 + 1024)
                                lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                                if b_add is not None:
                                    lg.add_(b_add)
                                tc = tgt_a[c0:c1]
                                pc = inp_a[c0:c1]
                                p = torch.softmax(lg, dim=-1)
                                mu = (p * lg).sum(dim=-1)
                                var = (p * (lg - mu.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp_min(0.0)
                                zy = lg.gather(1, tc[:, None])[:, 0]
                                cnt_doc.scatter_add_(0, pc, torch.ones_like(pc, dtype=torch.float64))
                                g_doc.scatter_add_(0, pc, (mu - zy).to(torch.float64))
                                h_doc.scatter_add_(0, pc, var.to(torch.float64))
                prev = end
                if end >= L_doc:
                    break
                start += S
            if repo_cap > 0.0:
                sc_doc = torch.where(
                    cnt_doc > 0.0,
                    torch.clamp(float(repo_cap) / cnt_doc.clamp_min(1.0), max=1.0),
                    torch.zeros_like(cnt_doc),
                )
                GH[row_G].add_(g_doc * sc_doc)
                GH[row_H].add_(h_doc * sc_doc)
            else:
                GH[row_G].add_(g_doc)
                GH[row_H].add_(h_doc)

        if use_ddp and world > 1:
            dist.all_reduce(GH, op=dist.ReduceOp.SUM)
            dist.all_reduce(tok_counts, op=dist.ReduceOp.SUM)
            dist.broadcast(GH, src=0)
            dist.broadcast(tok_counts, src=0)

        if float(tok_counts[0].item()) < 64.0 or float(tok_counts[1].item()) < 64.0:
            return None, {
                "active": False,
                "reason": "too_few_arg_toks",
                "nA": int(tok_counts[0].item()),
                "nB": int(tok_counts[1].item()),
            }

        G_A, H_A, G_B, H_B = GH[0], GH[1], GH[2], GH[3]

        def _make_s(G_v, H_v, eta, lam_tok, lam_grp, lo, hi):
            if eta <= 0.0:
                return None
            if lam_grp > 0.0 and canon_dev is not None:
                G_grp = torch.zeros_like(G_v)
                H_grp = torch.zeros_like(H_v)
                G_grp.scatter_add_(0, canon_dev, G_v)
                H_grp.scatter_add_(0, canon_dev, H_v)
                s_grp = (1.0 - float(eta) * (G_grp / (H_grp + float(lam_grp)))).index_select(0, canon_dev).clamp(float(lo), float(hi))
                g_res = G_v + H_v * (s_grp - 1.0)
                s = s_grp - float(eta) * (g_res / (H_v + float(lam_tok)))
            else:
                s = 1.0 - float(eta) * (G_v / (H_v + float(lam_tok)))
            return s.clamp(float(lo), float(hi)).to(dtype=torch.float32)

        s_A = [_make_s(G_A, H_A, *c) for c in cands]
        s_B = [_make_s(G_B, H_B, *c) for c in cands]

        tot_nlls = torch.zeros(K, dtype=torch.float64, device=device)
        tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)
        for fold, (d_toks, d_cats) in my_items:
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            ss = s_B if fold == 0 else s_A
            prev = 0
            start = 0
            while True:
                end = min(L_doc, start + seq_len)
                w_toks = d_toks[start:end]
                w_cats = d_cats[start:end]
                T_w = len(w_toks)
                if T_w >= 2:
                    ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
                    cats_t = torch.from_numpy(w_cats & 0x0F).to(device=device, dtype=torch.long)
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
                            inp_a = inp_prev.index_select(0, idx_a)
                            tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                            na = tgt_a.numel()
                            for c0 in range(0, na, 1024):
                                c1 = min(na, c0 + 1024)
                                lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                                if b_add is not None:
                                    lg.add_(b_add)
                                tc = tgt_a[c0:c1]
                                pc = inp_a[c0:c1]
                                tot_nlls[0] += F.cross_entropy(lg, tc, reduction="sum").to(torch.float64)
                                for k_i in range(1, K):
                                    sk = ss[k_i].index_select(0, pc).unsqueeze(-1)
                                    tot_nlls[k_i] += F.cross_entropy(lg * sk, tc, reduction="sum").to(torch.float64)
                prev = end
                if end >= L_doc:
                    break
                start += S

        stats = torch.cat((tot_nlls, tot_bytes), dim=0)
        if use_ddp and world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            dist.broadcast(stats, src=0)
        all_bytes = int(round(float(stats[-1].item())))
        if all_bytes <= 0:
            return None, {"active": False, "reason": "zero_bytes"}
        scale_bpb = 1.0 / (math.log(2.0) * float(all_bytes))
        cv_bpbs = [float(stats[k_i].item()) * scale_bpb for k_i in range(K)]
        base_cv = cv_bpbs[0]
        best_k = min(range(K), key=lambda k_i: cv_bpbs[k_i])
        cand_map = {
            (f"h_e{c[0]:.1f}_lt{c[1]:.0f}_lg{c[2]:.0f}" if c[2] > 0.0 else f"e{c[0]:.1f}_l{c[1]:.0f}"): round(cv_bpbs[k_i], 6)
            for k_i, c in enumerate(cands)
        }
        info = {
            "active": False,
            "n_docs": n_docs,
            "repo_cap": float(repo_cap),
            "bytes": all_bytes,
            "base_cv_bpb": round(base_cv, 6),
            "best_cv_bpb": round(cv_bpbs[best_k], 6),
            "delta_cv_bpb": round(cv_bpbs[best_k] - base_cv, 6),
            "chosen": {
                "eta": cands[best_k][0],
                "lam_tok": cands[best_k][1],
                "lam_grp": cands[best_k][2],
                "lo": cands[best_k][3],
                "hi": cands[best_k][4],
            },
            "cv_cands": cand_map,
            "eval_s": round(time.perf_counter() - t0, 2),
        }
        if all_bytes >= 2048 and best_k > 0 and cv_bpbs[best_k] < base_cv - 5e-5:
            s_full = _make_s(G_A + G_B, H_A + H_B, *cands[best_k])
            if use_ddp and world > 1:
                dist.broadcast(s_full, src=0)
            info["active"] = True
            info["s_min"] = round(float(s_full.min().item()), 4)
            info["s_max"] = round(float(s_full.max().item()), 4)
            info["s_std"] = round(float(s_full.std().item()), 4)
            return s_full, info
        return None, info
    finally:
        if was_train:
            model.train()


def parse_ensemble_spec(spec_str: str, args) -> list[dict]:
    """Parse `LxDxIxHxKVxHD@frac,...` into a list of member specs; empty string => single member from CLI flags."""
    s = str(spec_str or "").strip()
    if not s:
        return [{
            "name": f"m0_{args.layers}L_{args.hidden}D",
            "layers": int(args.layers),
            "hidden": int(args.hidden),
            "inter": int(args.inter),
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "head_dim": int(args.head_dim),
            "frac": 1.0,
        }]
    out = []
    for idx, tok in enumerate(x.strip() for x in s.split(",") if x.strip()):
        if "@" in tok:
            arch_s, frac_s = tok.split("@", 1)
            frac = float(frac_s)
        else:
            arch_s, frac = tok, 1.0
        parts = [int(p) for p in arch_s.lower().split("x")]
        if len(parts) != 6:
            raise ValueError(f"Bad ensemble member spec '{tok}': expected LxDxIxHxKVxHD[@frac]")
        L, D, I, H, KV, HD = parts
        assert H * HD == D and H % KV == 0, f"Invalid dims in '{tok}': H*HD={H*HD} vs D={D}, H%KV={H%KV}"
        out.append({
            "name": f"m{idx}_{L}L_{D}D",
            "layers": L,
            "hidden": D,
            "inter": I,
            "heads": H,
            "kv_heads": KV,
            "head_dim": HD,
            "frac": max(1e-3, frac),
        })
    fsum = sum(m["frac"] for m in out)
    for m in out:
        m["frac"] = m["frac"] / fsum
    return out


@torch.no_grad()
def collect_val_sel_args_logp(
    model: M.Inkling2Mini,
    doc_slices: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
):
    """Collect exact scalar log P_k(y_t | x_{<=t}) + byte_len + 2-fold doc split for every valid <tool_args>
    token on this rank's shard of `val_sel_docs` (~50 KB per member on CPU)."""
    was_train = model.training
    model.eval()
    try:
        W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32)
        b_bias = getattr(model, "head_bias", None)
        b_add = b_bias.detach().float().view(1, -1) if (b_bias is not None and bool(b_bias.any().item())) else None
        s_t = getattr(model, "id_inv_tau", None)
        id_sc = (
            s_t.detach().float().contiguous()
            if (s_t is not None and bool((s_t.float() - 1.0).abs().max().item() > 1e-6))
            else None
        )
        logp_chunks = []
        byt_chunks = []
        fold_chunks = []
        for d_idx in range(rank, len(doc_slices), max(1, world)):
            fold_id = d_idx & 1
            d_toks, d_cats = doc_slices[d_idx]
            n_t = len(d_toks)
            if n_t < 2:
                continue
            for st in range(0, n_t - 1, seq_len):
                en = min(n_t - 1, st + seq_len)
                L = en - st
                if L < 1:
                    continue
                x = torch.from_numpy(np.asarray(d_toks[st:en], dtype=np.int64)).to(device)
                y = torch.from_numpy(np.asarray(d_toks[st + 1 : en + 1], dtype=np.int64)).to(device)
                c = torch.from_numpy(np.asarray(d_cats[st + 1 : en + 1], dtype=np.uint8)).to(device)
                valid = (x != eos_id) & (y != eos_id)
                c_base = c & 0x0F
                m_args = valid & ((c_base == 6) | (c_base == 7))
                if not bool(m_args.any().item()):
                    continue
                cu = torch.tensor([0, L], dtype=torch.int32, device=device)
                h = model.hidden(x, cu, L)
                idx_a = torch.nonzero(m_args, as_tuple=False).squeeze(-1)
                h_a = h.index_select(0, idx_a)
                x_a = x.index_select(0, idx_a)
                y_a = y.index_select(0, idx_a)
                b_a = pb_lens_gpu.index_select(0, y_a).float()
                lp_out = torch.empty(idx_a.numel(), dtype=torch.float32, device=device)
                for j in range(0, idx_a.numel(), 4096):
                    lg = (h_a[j : j + 4096].to(W.dtype) @ W.t()).float()
                    if b_add is not None:
                        lg.add_(b_add)
                    if id_sc is not None:
                        lg.mul_(id_sc.index_select(0, x_a[j : j + 4096]).unsqueeze(-1))
                    lse = torch.logsumexp(lg, dim=-1)
                    yj = y_a[j : j + 4096]
                    tgt_lg = lg.gather(1, yj[:, None]).squeeze(-1)
                    lp_out[j : j + 4096] = tgt_lg - lse
                logp_chunks.append(lp_out.cpu().numpy().astype(np.float32))
                byt_chunks.append(b_a.cpu().numpy().astype(np.float32))
                fold_chunks.append(np.full(idx_a.numel(), fold_id, dtype=np.int8))
        if logp_chunks:
            return (
                np.concatenate(logp_chunks),
                np.concatenate(byt_chunks),
                np.concatenate(fold_chunks),
            )
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int8)
    finally:
        if was_train:
            model.train()


def fit_ensemble_weights_cv(
    member_logps: list[np.ndarray],
    bytes_arr: np.ndarray,
    fold_arr: np.ndarray,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    min_weight: float = 0.05,
    min_gain_bpb: float = 5e-5,
):
    """Convex probability-mixture simplex weight fitting with 2-fold repo-disjoint CV shrinkage toward uniform 1/K.
    Strictly collective-safe across all DDP ranks via synchronized scalar all_reduce."""
    K = len(member_logps)
    unif = [1.0 / float(K)] * K
    if K <= 1:
        return [1.0], {"active": False, "reason": "single_member"}

    ln2 = math.log(2.0)
    # Stack [K, N_loc] float64 log-probs on local rank
    N_loc = len(bytes_arr)
    LP = np.stack([a.astype(np.float64) for a in member_logps], axis=0) if N_loc > 0 else np.zeros((K, 0), dtype=np.float64)
    B_arr = bytes_arr.astype(np.float64)
    F_arr = fold_arr.astype(np.int8)

    def _eval_weights_split(w_vec: np.ndarray, mask: np.ndarray | None = None):
        if N_loc > 0:
            if mask is None:
                lp_m = LP
                b_m = B_arr
            else:
                lp_m = LP[:, mask]
                b_m = B_arr[mask]
            if lp_m.shape[1] > 0:
                log_w = np.log(np.maximum(w_vec, 1e-12))[:, None]
                z = lp_m + log_w
                zmax = np.max(z, axis=0)
                mix_lp = zmax + np.log(np.sum(np.exp(z - zmax[None, :]), axis=0))
                nll_loc = float(-np.sum(mix_lp))
                byt_loc = float(np.sum(b_m))
            else:
                nll_loc, byt_loc = 0.0, 0.0
        else:
            nll_loc, byt_loc = 0.0, 0.0
        t = torch.tensor([nll_loc, byt_loc], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t[0].item()), float(t[1].item())

    def _fit_mle_on_mask(mask: np.ndarray | None, n_iters: int = 35):
        """Exact convex EM / multiplicative-weights solver for min_w -sum_t log(sum_k w_k p_k(y_t))."""
        w = np.full(K, 1.0 / float(K), dtype=np.float64)
        for _ in range(n_iters):
            if N_loc > 0:
                lp_m = LP if mask is None else LP[:, mask]
                if lp_m.shape[1] > 0:
                    log_w = np.log(np.maximum(w, 1e-12))[:, None]
                    z = lp_m + log_w
                    zmax = np.max(z, axis=0)
                    ez = np.exp(z - zmax[None, :])
                    resp = ez / np.maximum(np.sum(ez, axis=0, keepdims=True), 1e-30)
                    r_sum = np.sum(resp, axis=1)
                    n_cnt = float(lp_m.shape[1])
                else:
                    r_sum = np.zeros(K, dtype=np.float64)
                    n_cnt = 0.0
            else:
                r_sum = np.zeros(K, dtype=np.float64)
                n_cnt = 0.0
            buf = torch.tensor(list(r_sum) + [n_cnt], dtype=torch.float64, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            tot_n = float(buf[K].item())
            if tot_n <= 0.0:
                break
            w_new = buf[:K].cpu().numpy() / tot_n
            w_new = np.maximum(w_new, min_weight)
            w = w_new / np.sum(w_new)
        return w

    try:
        # Individual member BPBs + uniform ensemble BPB
        indiv_bpb = []
        for k in range(K):
            wk = np.zeros(K, dtype=np.float64)
            wk[k] = 1.0
            nll_k, byt_k = _eval_weights_split(wk, None)
            indiv_bpb.append(round(nll_k / max(1.0, byt_k) / ln2, 6))
        unif_np = np.full(K, 1.0 / float(K), dtype=np.float64)
        u_nll, u_byt = _eval_weights_split(unif_np, None)
        unif_bpb = u_nll / max(1.0, u_byt) / ln2

        m0 = (F_arr == 0)
        m1 = (F_arr == 1)
        _, byt_f0 = _eval_weights_split(unif_np, m0)
        _, byt_f1 = _eval_weights_split(unif_np, m1)
        if byt_f0 < 1024.0 or byt_f1 < 1024.0:
            return unif, {
                "active": False,
                "reason": "insufficient_fold_bytes",
                "indiv_val_sel_bpb": indiv_bpb,
                "uniform_val_sel_bpb": round(unif_bpb, 6),
                "weights": [round(x, 4) for x in unif],
            }

        w_mle_0 = _fit_mle_on_mask(m0)  # fit on fold 0, evaluate on fold 1
        w_mle_1 = _fit_mle_on_mask(m1)  # fit on fold 1, evaluate on fold 0

        gammas = [0.0, 0.25, 0.50, 0.75, 1.0]
        cv_scores = {}
        best_gamma = 0.0
        best_cv = float("inf")
        base_cv = float("inf")
        for g in gammas:
            w0_g = (1.0 - g) * unif_np + g * w_mle_0
            w1_g = (1.0 - g) * unif_np + g * w_mle_1
            nll_1, b_1 = _eval_weights_split(w0_g, m1)
            nll_0, b_0 = _eval_weights_split(w1_g, m0)
            cv_bpb = (nll_0 + nll_1) / max(1.0, b_0 + b_1) / ln2
            cv_scores[f"g={g:.2f}"] = round(cv_bpb, 6)
            if g == 0.0:
                base_cv = cv_bpb
            if cv_bpb < best_cv:
                best_cv = cv_bpb
                best_gamma = g

        if best_gamma > 0.0 and (base_cv - best_cv) >= min_gain_bpb:
            w_mle_all = _fit_mle_on_mask(None)
            w_final = (1.0 - best_gamma) * unif_np + best_gamma * w_mle_all
            w_final = np.maximum(w_final, min_weight)
            w_final = w_final / np.sum(w_final)
            f_nll, f_byt = _eval_weights_split(w_final, None)
            final_bpb = f_nll / max(1.0, f_byt) / ln2
            return [float(x) for x in w_final], {
                "active": True,
                "chosen_gamma": float(best_gamma),
                "base_cv_bpb": round(base_cv, 6),
                "best_cv_bpb": round(best_cv, 6),
                "delta_cv_bpb": round(best_cv - base_cv, 6),
                "cv_grid": cv_scores,
                "indiv_val_sel_bpb": indiv_bpb,
                "uniform_val_sel_bpb": round(unif_bpb, 6),
                "fitted_val_sel_bpb": round(final_bpb, 6),
                "weights": [round(float(x), 4) for x in w_final],
            }
        return unif, {
            "active": False,
            "reason": "no_cv_gain",
            "chosen_gamma": 0.0,
            "base_cv_bpb": round(base_cv, 6),
            "best_cv_bpb": round(best_cv, 6),
            "delta_cv_bpb": round(best_cv - base_cv, 6),
            "cv_grid": cv_scores,
            "indiv_val_sel_bpb": indiv_bpb,
            "uniform_val_sel_bpb": round(unif_bpb, 6),
            "weights": [round(x, 4) for x in unif],
        }
    except Exception:
        traceback.print_exc()
        return unif, {"active": False, "reason": "exception_fallback_uniform"}


@torch.no_grad()
def eval_ensemble_docs_bpb(
    models: list[M.Inkling2Mini],
    weights: list[float],
    tau_ens: float,
    doc_slices: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    poe_alpha: float = 0.0,
):
    """Exact distributed BPB evaluation of a K-member Linear/PoE hybrid Inkling ensemble on `doc_slices`."""
    was_trains = [m.training for m in models]
    for m in models:
        m.eval()
    try:
        dt_w = torch.bfloat16 if device.type == "cuda" else torch.float32
        Ws = [m.effective_lm_head_weight(dt_w).contiguous() for m in models]
        bs = []
        id_scs = []
        for m in models:
            b = getattr(m, "head_bias", None)
            bs.append(b.detach().float().view(1, -1).contiguous() if (b is not None and bool(b.any().item())) else None)
            s_t = getattr(m, "id_inv_tau", None)
            id_scs.append(
                s_t.detach().float().contiguous()
                if (s_t is not None and bool((s_t.float() - 1.0).abs().max().item() > 1e-6))
                else None
            )
        w_sum = sum(max(1e-12, float(w)) for w in weights)
        w_norm = [max(1e-12, float(w)) / w_sum for w in weights]
        log_ws = [math.log(w) for w in w_norm]
        inv_tau = 1.0 / float(tau_ens) if (tau_ens != 1.0 and tau_ens > 0.0) else 1.0
        alpha_p = max(0.0, min(1.0, float(poe_alpha)))
        use_poe = alpha_p > 1e-6

        stats = torch.zeros(8, dtype=torch.float64, device=device)
        for d_idx in range(rank, len(doc_slices), max(1, world)):
            d_toks, d_cats = doc_slices[d_idx]
            n_t = len(d_toks)
            if n_t < 2:
                continue
            for st in range(0, n_t - 1, seq_len):
                en = min(n_t - 1, st + seq_len)
                L = en - st
                if L < 1:
                    continue
                x = torch.from_numpy(np.asarray(d_toks[st:en], dtype=np.int64)).to(device)
                y = torch.from_numpy(np.asarray(d_toks[st + 1 : en + 1], dtype=np.int64)).to(device)
                c = torch.from_numpy(np.asarray(d_cats[st + 1 : en + 1], dtype=np.uint8)).to(device)
                valid = (x != eos_id) & (y != eos_id)
                if not bool(valid.any().item()):
                    continue
                cu = torch.tensor([0, L], dtype=torch.int32, device=device)
                hs = [m.hidden(x, cu, L) for m in models]
                nll = torch.empty(L, dtype=torch.float32, device=device)
                for j in range(0, L, 4096):
                    xj = x[j : j + 4096]
                    acc = None
                    acc_poe = None
                    for k, h in enumerate(hs):
                        lg = (h[j : j + 4096].to(Ws[k].dtype) @ Ws[k].t()).float()
                        if bs[k] is not None:
                            lg.add_(bs[k])
                        if id_scs[k] is not None:
                            lg.mul_(id_scs[k].index_select(0, xj).unsqueeze(-1))
                        if inv_tau != 1.0:
                            lg.mul_(inv_tau)
                        lp_raw = F.log_softmax(lg, dim=-1)
                        if use_poe:
                            acc_poe = (lp_raw * w_norm[k]) if acc_poe is None else acc_poe.add_(lp_raw, alpha=w_norm[k])
                        lp = lp_raw + log_ws[k]
                        acc = lp if acc is None else torch.logaddexp(acc, lp)
                    yj = y[j : j + 4096]
                    if use_poe:
                        mix = acc_poe if alpha_p >= 1.0 - 1e-6 else acc.mul_(1.0 - alpha_p).add_(acc_poe, alpha=alpha_p)
                        nll[j : j + 4096] = F.cross_entropy(mix, yj, reduction="none")
                    else:
                        nll[j : j + 4096] = -acc.gather(1, yj[:, None]).squeeze(-1)

                bl = pb_lens_gpu.index_select(0, y).to(torch.float64)
                nll64 = nll.to(torch.float64)
                c_base = c & 0x0F
                m_s = valid & (c_base == 6)
                m_c = valid & (c_base == 7)
                m_a = m_s | m_c
                m_ctx = valid & (~m_a)
                stats[0] += (nll64 * m_a).sum()
                stats[1] += (bl * m_a).sum()
                stats[2] += (nll64 * m_s).sum()
                stats[3] += (bl * m_s).sum()
                stats[4] += (nll64 * m_c).sum()
                stats[5] += (bl * m_c).sum()
                stats[6] += (nll64 * m_ctx).sum()
                stats[7] += (bl * m_ctx).sum()

        if use_ddp and world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        ln2 = math.log(2.0)
        return {
            "args_bpb": float(stats[0] / stats[1].clamp_min(1.0) / ln2),
            "synth_bpb": float(stats[2] / stats[3].clamp_min(1.0) / ln2),
            "copy_bpb": float(stats[4] / stats[5].clamp_min(1.0) / ln2),
            "ctx_bpb": float(stats[6] / stats[7].clamp_min(1.0) / ln2),
            "args_bytes": int(stats[1].item()),
        }
    finally:
        for m, wt in zip(models, was_trains):
            if wt:
                m.train()


@torch.no_grad()
def calibrate_ensemble_tau_val_sel(
    models: list[M.Inkling2Mini],
    weights: list[float],
    doc_slices: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    taus: tuple[float, ...] = (0.86, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10),
    poe_alphas: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0),
    min_gain_bpb: float = 5e-5,
):
    """Single-pass 2D sweep over joint ensemble temperature `tau_ens` x Linear/PoE hybrid `poe_alpha` on `val_sel_docs`."""
    was_trains = [m.training for m in models]
    for m in models:
        m.eval()
    try:
        dt_w = torch.bfloat16 if device.type == "cuda" else torch.float32
        Ws = [m.effective_lm_head_weight(dt_w).contiguous() for m in models]
        bs = []
        id_scs = []
        for m in models:
            b = getattr(m, "head_bias", None)
            bs.append(b.detach().float().view(1, -1).contiguous() if (b is not None and bool(b.any().item())) else None)
            s_t = getattr(m, "id_inv_tau", None)
            id_scs.append(
                s_t.detach().float().contiguous()
                if (s_t is not None and bool((s_t.float() - 1.0).abs().max().item() > 1e-6))
                else None
            )
        w_sum = sum(max(1e-12, float(w)) for w in weights)
        w_norm = [max(1e-12, float(w)) / w_sum for w in weights]
        log_ws = [math.log(w) for w in w_norm]
        n_t = len(taus)
        n_a = len(poe_alphas)
        inv_taus = [1.0 / float(t) for t in taus]
        nlls = torch.zeros(n_t * n_a, dtype=torch.float64, device=device)
        tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)

        for d_idx in range(rank, len(doc_slices), max(1, world)):
            d_toks, d_cats = doc_slices[d_idx]
            n_t_doc = len(d_toks)
            if n_t_doc < 2:
                continue
            for st in range(0, n_t_doc - 1, seq_len):
                en = min(n_t_doc - 1, st + seq_len)
                L = en - st
                if L < 1:
                    continue
                x = torch.from_numpy(np.asarray(d_toks[st:en], dtype=np.int64)).to(device)
                y = torch.from_numpy(np.asarray(d_toks[st + 1 : en + 1], dtype=np.int64)).to(device)
                c = torch.from_numpy(np.asarray(d_cats[st + 1 : en + 1], dtype=np.uint8)).to(device)
                c_base = c & 0x0F
                m_a = (x != eos_id) & (y != eos_id) & ((c_base == 6) | (c_base == 7))
                if not bool(m_a.any().item()):
                    continue
                cu = torch.tensor([0, L], dtype=torch.int32, device=device)
                idx_a = torch.nonzero(m_a, as_tuple=False).squeeze(-1)
                hs_a = [m.hidden(x, cu, L).index_select(0, idx_a) for m in models]
                x_a = x.index_select(0, idx_a)
                y_a = y.index_select(0, idx_a)
                tot_bytes[0] += pb_lens_gpu.index_select(0, y_a).to(torch.float64).sum()
                na = idx_a.numel()
                for j in range(0, na, 1024):
                    xj = x_a[j : j + 1024]
                    yj = y_a[j : j + 1024]
                    base_lgs = []
                    for k, h_a in enumerate(hs_a):
                        lg = (h_a[j : j + 1024].to(Ws[k].dtype) @ Ws[k].t()).float()
                        if bs[k] is not None:
                            lg.add_(bs[k])
                        if id_scs[k] is not None:
                            lg.mul_(id_scs[k].index_select(0, xj).unsqueeze(-1))
                        base_lgs.append(lg)
                    for ti, itau in enumerate(inv_taus):
                        acc_lin = None
                        acc_poe = None
                        for k, lg in enumerate(base_lgs):
                            lg_t = lg if abs(itau - 1.0) < 1e-6 else (lg * itau)
                            lp_raw = F.log_softmax(lg_t, dim=-1)
                            acc_poe = (lp_raw * w_norm[k]) if acc_poe is None else acc_poe.add_(lp_raw, alpha=w_norm[k])
                            lp = lp_raw + log_ws[k]
                            acc_lin = lp if acc_lin is None else torch.logaddexp(acc_lin, lp)
                        for ai, alpha_p in enumerate(poe_alphas):
                            slot = ti * n_a + ai
                            if alpha_p <= 1e-6:
                                nlls[slot] += (-acc_lin.gather(1, yj[:, None]).squeeze(-1)).to(torch.float64).sum()
                            elif alpha_p >= 1.0 - 1e-6:
                                nlls[slot] += F.cross_entropy(acc_poe, yj, reduction="sum").to(torch.float64)
                            else:
                                mix = acc_lin * (1.0 - alpha_p) + acc_poe * alpha_p
                                nlls[slot] += F.cross_entropy(mix, yj, reduction="sum").to(torch.float64)

        stats = torch.cat((nlls, tot_bytes), dim=0)
        if use_ddp and world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            dist.broadcast(stats, src=0)
        tb = float(stats[-1].item())
        if tb <= 0.0:
            return 1.0, 0.0, float("nan"), float("nan"), {}
        inv_ln2 = 1.0 / (math.log(2.0) * tb)
        bpbs = [float(stats[i].item()) * inv_ln2 for i in range(n_t * n_a)]
        grid = {
            f"t{taus[ti]:.2f}_p{poe_alphas[ai]:.2f}": round(bpbs[ti * n_a + ai], 6)
            for ti in range(n_t)
            for ai in range(n_a)
        }
        base_slot = taus.index(1.00) * n_a + poe_alphas.index(0.0)
        base_bpb = bpbs[base_slot]
        best_slot = min(range(n_t * n_a), key=lambda s_i: bpbs[s_i])
        if (base_bpb - bpbs[best_slot]) < min_gain_bpb:
            return 1.0, 0.0, base_bpb, base_bpb, grid
        best_ti, best_ai = divmod(best_slot, n_a)
        return float(taus[best_ti]), float(poe_alphas[best_ai]), bpbs[best_slot], base_bpb, grid
    finally:
        for m, wt in zip(models, was_trains):
            if wt:
                m.train()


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
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    alpha: float = 0.85,
    eps: float = 0.20,
):
    """Runtime-adaptive proportionally-smoothed LSE=0 marginal head bias (`sr-35` `mix85_s20`:
    `q = (1 - eps) * (alpha * p_ao + (1 - alpha) * p_all) + eps / V`, exact `logsumexp(b) == 0.0`),
    strictly excluding holdout docs (`val_sel` + `unseen_val`) and `cat==9` (`dup_resp`) from `p_ao`."""
    counts_ao = np.zeros(V, dtype=np.int64)
    counts_all = np.zeros(V, dtype=np.int64)
    n_docs = len(offs)
    for d in range(rank, n_docs, max(1, world)):
        if d in holdout_set:
            continue
        s0, s1 = int(offs[d, 0]), int(offs[d, 1])
        if s1 - s0 < 2:
            continue
        dt = np.asarray(toks[s0:s1])
        dc = np.asarray(cats_mmap[s0:s1]) & 0x0F
        tgt = dt[1:]
        cat = dc[1:]
        inp = dt[:-1]
        m_valid = (inp != eos_id) & (tgt != eos_id)
        if np.any(m_valid):
            counts_all += np.bincount(tgt[m_valid].astype(np.int64, copy=False), minlength=V)[:V]
            m_ao = m_valid & ((cat == 6) | (cat == 7))
            if np.any(m_ao):
                counts_ao += np.bincount(tgt[m_ao].astype(np.int64, copy=False), minlength=V)[:V]
    cnt_both = torch.from_numpy(np.stack((counts_ao, counts_all), axis=0)).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(cnt_both, op=dist.ReduceOp.SUM)
    cnt_ao, cnt_all = cnt_both[0], cnt_both[1]
    tot_ao = float(cnt_ao.sum().item())
    tot_all = float(cnt_all.sum().item())
    if tot_ao <= 0.0 and tot_all <= 0.0:
        return torch.zeros(V, dtype=torch.float32, device=device), 0
    p_ao = (cnt_ao / tot_ao) if tot_ao > 0.0 else torch.full((V,), 1.0 / float(V), dtype=torch.float64, device=device)
    p_all = (cnt_all / tot_all) if tot_all > 0.0 else p_ao
    a_eff = min(1.0, max(0.0, float(alpha)))
    eps_eff = (1.0 / (float(mpt) + 1.0)) if float(eps) < 0.0 else min(1.0, max(1e-6, float(eps)))
    p_mix = a_eff * p_ao + (1.0 - a_eff) * p_all
    q = (1.0 - eps_eff) * p_mix + (eps_eff / float(V))
    b = torch.log(q.clamp_min(1e-30))
    return b.to(dtype=torch.float32), int(round(tot_ao))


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
            if args.extra_dir and os.path.isdir(args.extra_dir):
                _tok_extra_dir = args.extra_dir
            else:
                for _cand in (
                    os.path.join(train_split_dir, "extra"),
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
            one_win_per_sess=bool(args.main_one_win) or bool(args.argdense_qmc),
            tier_a_frac=args.main_tier_a_frac,
            repo_alpha=args.main_repo_alpha,
            res0_rel=args.main_res0_rel,
            dup_rel=args.main_dup_rel,
            sampler_mode=args.sampler_mode,
            res1_dup_rel=args.main_res1_dup_rel,
        )
        p_inc_cool, repo_ids_cool, plan_cool_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, holdout_set, T=args.seq_len,
            one_win_per_sess=bool(args.cool_one_win) or bool(args.argdense_qmc),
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

        train_res1_user_crcs = frozenset()
        if bool(args.extra_enable) and bool(args.extra_dedup_train_res1):
            t_crc0 = time.perf_counter()
            try:
                train_res1_user_crcs = DU.compute_train_user_crcs(
                    toks, offs, tagger, res_arr=(meta[0] if meta is not None else None)
                )
                print(
                    f"[plan] extra_dedup_train_res1: {len(train_res1_user_crcs)} unique train-res1 prompt CRCs "
                    f"({time.perf_counter() - t_crc0:.2f}s)",
                    flush=True,
                )
            except Exception:
                import traceback
                traceback.print_exc()
                train_res1_user_crcs = frozenset()

        print(
            f"[plan] val_sel={len(val_sel_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
            f"holdout_repo_overlap={repo_overlap}",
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
            val_sel_idx, unseen_val_idx, seen_train_idx, holdout_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            repo_overlap,
            hold_repos_b, train_res1_repos_b, train_all_repos_b, train_res1_user_crcs,
        )

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b, train_res1_user_crcs,
    ) = _rank0_call_and_bcast(_build_split_plan, rank, use_ddp, label="build_split_plan")

    if bool(args.extra_enable):
        data_real = os.path.realpath(args.data)
        if args.extra_dir:
            extra_dir = args.extra_dir
        else:
            extra_dir = ""
            for cand_ex in (
                os.path.join(train_split_dir, "extra"),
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
            )

        disc_info = (
            _rank0_call_and_bcast(_discover_extra, rank, use_ddp, label="discover_extra_subsets")
            if (extra_dir and os.path.isdir(extra_dir))
            else {}
        )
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
            skip_user_crcs=train_res1_user_crcs,
            extra_role_gate=bool(args.extra_role_gate),
            disc_info=disc_info,
            use_modal_pace=(device.type == "cuda"),
            argdense_gamma=(float(args.argdense_gamma) if bool(args.argdense_qmc) else 0.0),
            argdense_alpha=float(args.argdense_alpha),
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

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)

    arg_blk_psum = DU.build_arg_blk_psum(cats_mmap) if bool(args.argdense_qmc) else None
    if arg_blk_psum is not None and rank == 0:
        print(
            f"[argdense_qmc] built O(1) 256-tok block prefix sum: {len(arg_blk_psum) - 1:,} blocks, "
            f"{int(arg_blk_psum[-1]):,} <tool_args> toks (gamma={args.argdense_gamma:.2f}, alpha={args.argdense_alpha:.3f})",
            flush=True,
        )

    # ------------------------------------------------------------------ 5. Shared Setup for 1-or-K Heterogeneous Inkling 2 Mini Members
    member_specs = parse_ensemble_spec(args.ensemble_spec, args)
    n_members = len(member_specs)
    if args.loop_ckpt == "auto":
        init_ckpt_mode = "none" if int(args.loop_num_passes) <= 1 else "split"
    else:
        init_ckpt_mode = str(args.loop_ckpt)

    if rank == 0:
        spec_desc = ", ".join(
            f"{m['name']}({m['layers']}Lx{m['hidden']}D/I={m['inter']}/H={m['heads']}x{m['kv_heads']}@{m['frac']:.2f})"
            for m in member_specs
        )
        print(f"[ensemble] K={n_members} pure-static Inkling 2 Mini plan: {spec_desc}", flush=True)

    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config.recompile_limit, "real", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config.cache_size_limit, "real", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    use_in_surf = bool(args.use_dual_surface) and bool(args.use_in_surface)
    use_head_surf = bool(args.use_dual_surface) and bool(args.use_head_surface)
    emb_surf_owners = None
    head_surf_owners = None
    emb_is_owner_4v = None
    head_is_owner_4v = None
    owners_t = None
    if use_in_surf or use_head_surf or (bool(args.use_hydra_mem) and bool(args.hydra_canon_ids)):
        owners_np, is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)
        owners_t = torch.from_numpy(owners_np).to(device=device, dtype=torch.long)
        is_owner_t = torch.from_numpy(is_owner_np).to(device=device, dtype=torch.bool)
        if use_in_surf or use_head_surf:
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

    use_args_head_bias = bool(args.use_args_head_bias)
    args_bias_shared = None
    n_args_hb = 0
    if use_args_head_bias:
        t_hb0 = time.perf_counter()
        args_bias_shared, n_args_hb = compute_train_args_lse0_bias(
            toks, cats_mmap, offs, holdout_set, V, eos_id, float(args.args_bias_mpt),
            rank, world, use_ddp, device,
            alpha=float(args.head_bias_alpha),
            eps=float(args.head_bias_eps),
        )
        if rank == 0:
            lse_chk = float(torch.logsumexp(args_bias_shared.double(), dim=0).item())
            print(
                f"[head_bias] mix_lse0 (alpha={args.head_bias_alpha:.2f} eps={args.head_bias_eps:.2f}, non-holdout) "
                f"tokens={n_args_hb:,} range=[{float(args_bias_shared.min()):.2f}, {float(args_bias_shared.max()):.2f}] "
                f"lse={lse_chk:+.2e} ({time.perf_counter() - t_hb0:.2f}s)",
                flush=True,
            )

    # 20-category loss weight LUTs (`0..9` = native /data/train, `10..19` = ExtraRoleGate /data/train/extra/)
    eg_on = bool(args.extra_role_gate)
    eg_args = float(args.extra_args_scale) if eg_on else 1.0
    eg_src = float(args.extra_src_scale) if eg_on else 1.0
    eg_sty = float(args.extra_style_scale) if eg_on else 1.0
    eg_ctx = float(args.extra_ctx_scale) if eg_on else 1.0
    eg_sys = float(args.extra_sys_scale) if eg_on else 1.0
    w_dup = args.w_tool * args.w_dup_resp_mult
    w_dead_lut = torch.tensor(
        [
            args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup,
            args.w_tool * eg_ctx, 0.0, 0.0, args.w_think * eg_sty, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup * eg_ctx,
        ],
        dtype=torch.float32, device=device,
    )
    w_ctx_lut = torch.tensor(
        [
            0.0, 0.0, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, args.w_user * eg_ctx, 0.0, w_reply * eg_sty, w_tc_shell * eg_sty, 0.0, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_sys_lut = torch.tensor(
        [
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, eg_sys, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_src_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src * eg_src, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_synth_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_args, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_copy_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_args, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    mtp_cat_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 0.30, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45 * eg_sty, 1.0, 1.0, 0.30, 0.0,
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
    conj_cat_lut = torch.tensor(_conj10 + _conj10, dtype=torch.bool, device=device)

    pb_lens_gpu = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)
    est_toks_per_ep_main = max(
        1,
        int(round(float(np.sum(p_inc_main.astype(np.float64) * (offs[:, 1] - offs[:, 0]))))),
    )
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else max(0.25, float(anneal_min))
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
    use_mtp = (args.mtp2_weight > 0.0) or (args.mtp3_weight > 0.0)
    force_one = (args.sampler_mode == "sr37")
    gap_eval_fracs = sorted(float(x) for x in args.gap_eval_fracs.split(",") if x.strip())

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

    clock_inited = False
    raw_budget_s = 0.0
    total_train_budget_s = 0.0
    post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
    member_post_res = 0.0 if (args.max_steps > 0 or n_members <= 1) else float(args.member_post_s)

    member_records = []
    member_cfgs = []
    member_pt_names = []
    member_val_logps = []
    val_bytes_ref = None
    val_fold_ref = None
    grand_total_steps = 0
    grand_total_tokens = 0

    # ------------------------------------------------------------------ 6..9. Train Each Ensemble Member Sequentially
    for m_idx, m_spec in enumerate(member_specs):
        m_seed = int(args.seed) + 1009 * m_idx
        m_layers = int(m_spec["layers"])
        m_hidden = int(m_spec["hidden"])
        m_inter = int(m_spec["inter"])
        m_heads = int(m_spec["heads"])
        m_kv_heads = int(m_spec["kv_heads"])
        m_head_dim = int(m_spec["head_dim"])
        m_tag = f"[m{m_idx}/{n_members}:{m_spec['name']}]" if n_members > 1 else ""

        torch.manual_seed(m_seed)
        np.random.seed(m_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(m_seed)

        m_full_every = int(args.full_attn_every)
        m_full_off = int(3 if (n_members > 1 and m_layers == 12) else args.full_attn_offset)
        m_pve_layers = [
            i for i in range(m_layers)
            if (m_full_every > 0 and (i % m_full_every) == (m_full_off % m_full_every))
        ]
        m_skip2_prime = (
            ((32713, 32707, 32647)[m_idx % 3] if int(args.hydra_out_skip2_prime) > 0 else 0)
            if (bool(args.hydra_out_member_diversity) and n_members > 1)
            else int(args.hydra_out_skip2_prime)
        )
        model_cfg = {
            "vocab": V,
            "bos_id": bos_id,
            "eos_id": eos_id,
            "eot_id": eot_id,
            "hidden": m_hidden,
            "inter": m_inter,
            "layers": m_layers,
            "heads": m_heads,
            "kv_heads": m_kv_heads,
            "head_dim": m_head_dim,
            "sliding_window_size": int(args.sliding_window_size),
            "d_rel": int(args.d_rel),
            "rel_extent": int(args.rel_extent),
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "qk_l2_clip_threshold": 16.0,
            "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": int(args.sconv_kernel_size),
            "sconv_init_std": 0.02,
            "n_layers_per_attn_res_block": int(args.n_layers_per_attn_res_block),
            "full_attn_every": m_full_every,
            "full_attn_offset": m_full_off,
            "ar_reset_boundary": bool(args.ar_reset_boundary),
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "loop_start": min(int(args.loop_start), max(0, m_layers - 1)),
            "loop_end": min(int(args.loop_end), m_layers),
            "loop_num_passes": int(args.loop_num_passes),
            "loop_gate_rank": int(args.loop_gate_rank),
            "checkpoint_loop": (init_ckpt_mode != "none"),
            "loop_ckpt_mode": init_ckpt_mode,
            "use_smear": bool(args.use_smear),
            "sublayer_scale": bool(args.sublayer_scale),
            "attn_scale_init": float(args.attn_scale_init),
            "mlp_scale_init": float(args.mlp_scale_init),
            "use_holo_dual": bool(args.use_holo_dual),
            "indep_head": bool(args.indep_head),
            "emb_sqrtD": bool(args.emb_sqrtD),
            "use_pve6": bool(args.use_pve6),
            "pve_layers": m_pve_layers,
            "use_q_canon": bool(args.use_q_canon),
            "use_mlp_canon": bool(args.use_mlp_canon),
            "use_hydra_mem": bool(args.use_hydra_mem),
            "hydra_ngram_ns": [int(x) for x in str(args.hydra_ngram_ns).split(",") if x.strip()],
            "hydra_table_sizes": [int(x) for x in str(args.hydra_table_sizes).split(",") if x.strip()],
            "hydra_embed_dim": int(args.hydra_embed_dim),
            "hydra_canon_ids": bool(args.hydra_canon_ids),
            "use_hydra_out": bool(args.use_hydra_out),
            "hydra_out_primes": (
                ((32749, 32719, 32717), (32749, 32719), (32693, 32687, 32653))[m_idx % 3]
                if (bool(args.hydra_out_member_diversity) and n_members > 1)
                else tuple(int(x) for x in str(args.hydra_out_primes).split(",") if x.strip())
            ),
            "hydra_out_skip2_prime": m_skip2_prime,
            "hydra_out_dim": int(args.hydra_out_dim),
            "hydra_out_gate_init": float(args.hydra_out_gate_init),
            "hydra_out_canon_ids": (
                (m_idx % 3 == 1)
                if (bool(args.hydra_out_member_diversity) and n_members > 1)
                else bool(args.hydra_out_canon_ids)
            ),
            "use_split_band_attn": bool(args.use_split_band_attn),
            "fourier_rel_near": int(args.fourier_rel_near),
            "fourier_rel_freqs": int(args.fourier_rel_freqs),
            "use_lexmix_v": bool(args.use_lexmix_v),
            "lexmix_every": int(args.lexmix_every),
            "lexmix_gate_dim": int(args.lexmix_gate_dim),
            "lexmix_gate_bias": float(args.lexmix_gate_bias),
            "use_boundary_msar": bool(args.use_boundary_msar),
            "use_full_xsa": bool(args.use_full_xsa),
            "mlp_x0_scale": float(args.mlp_x0_scale),
            "mlp_x0_learnable": bool(args.mlp_x0_learnable),
            "eps": 1e-6,
            "seq_len": int(args.seq_len),
        }

        model = M.Inkling2Mini(model_cfg, init_weights=True, seed=m_seed).to(device)
        if use_ddp and world > 1:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
        if use_in_surf or use_head_surf:
            model.set_surface_owners(emb_surf_owners, head_surf_owners)
        if bool(args.use_hydra_mem) and bool(args.hydra_canon_ids) and owners_t is not None:
            model.set_hydra_id_map(owners_t[1])
        if bool(model_cfg["use_hydra_out"]) and bool(model_cfg["hydra_out_canon_ids"]) and owners_t is not None:
            model.set_hydra_out_id_map(owners_t[1])

        head_bias_arg = None
        if use_args_head_bias and args_bias_shared is not None:
            model.set_head_bias(args_bias_shared.clone())
            head_bias_arg = model.head_bias

        pcounts = model.param_counts()
        n_params = int(pcounts["total_params"])
        layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
        if rank == 0:
            full_idxs = [i for i, blk in enumerate(model.layers) if not blk.is_sliding]
            print(
                f"{m_tag}[model] Pure-Static Inkling2Mini {m_layers}L(loop={model_cfg['loop_start']}..{model_cfg['loop_end']}x{args.loop_num_passes}) "
                f"x {m_hidden}D (inter={m_inter}, H={m_heads}/KV={m_kv_heads}/hd={m_head_dim}) V={V} seed={m_seed} "
                f"total={n_params / 1e6:.2f}M non_emb={pcounts['non_embed_params'] / 1e6:.2f}M "
                f"full_layers={full_idxs} blk_sz={args.n_layers_per_attn_res_block} "
                f"holo={bool(args.use_holo_dual)} ar_reset={bool(args.ar_reset_boundary)} subscale={bool(args.sublayer_scale)}",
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
        )
        if emb_is_owner_4v is not None or head_is_owner_4v is not None:
            opt.set_surface_owner_masks(emb_is_owner_4v, head_is_owner_4v)
        opt.sync_fp32_to_model()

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

        m_lr_mult = float(args.lr_mult) * (0.86 if m_hidden >= 1536 else 1.00)
        base_scale = math.sqrt(512.0 / float(m_hidden)) * m_lr_mult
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
                arg_blk_psum=arg_blk_psum,
                argdense_gamma=(float(args.argdense_gamma) if bool(args.argdense_qmc) else 0.0),
                argdense_alpha=float(args.argdense_alpha),
            )

        def pack_cool(T_req: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
                one_win_per_sess=bool(args.cool_one_win),
                ctx_warmup=args.ctx_warmup,
                epoch=ep,
                layer_windows=layer_windows,
                window_jitter=bool(args.main_window_jitter),
                arg_blk_psum=arg_blk_psum,
                argdense_gamma=(float(args.argdense_gamma) if bool(args.argdense_qmc) else 0.0),
                argdense_alpha=float(args.argdense_alpha),
            )

        cur_stage = 0
        in_cool_phase = False
        cur_T, cur_B, cur_grad_accum, cur_batch_mult = stages[cur_stage]
        if extra_mgr is not None:
            extra_mgr.set_t_frac(0.0)
            extra_mgr.toks_train = 0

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
                canon_lut=tagger.canon_lut,
            )

        loader = make_loader(cur_T, cur_B, cool=False)
        head_works = []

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
                    inv_micro, (m_i > 0), (m_i == n_micro - 1), head_bias_arg,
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
                            inv_micro, False, False, head_bias_arg,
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
                            inv_micro, False, False, head_bias_arg,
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

        # ------------------------------------------------------------------ 7. Unclocked Compile Warmup + Collective-Safe Loop-Ckpt Probe
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

        fast_32k_mode = init_ckpt_mode
        stage3_64k_mode = "split" if init_ckpt_mode in ("auto", "split", "none") else init_ckpt_mode
        first_micro_batches = [loader.next(device) for _ in range(cur_grad_accum)]
        run_probe = (device.type == "cuda") or (os.environ.get("NANOTB_TEST_PROBE", "0") == "1")
        if run_probe:
            if device.type == "cuda" and m_idx == 0:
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
            if int(first_micro_batches[0][0].numel()) != base_nloc:
                model.loop_ckpt_mode = init_ckpt_mode
                run_step([first_micro_batches[0]], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()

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
                        print(f"{m_tag}[ckpt_probe] N_loc={base_nloc} uncheckpointed ('none') fits cleanly: max_peak={probe_t[1].item():.2f} GiB", flush=True)
                else:
                    fast_32k_mode = "split"
                    model.loop_ckpt_mode = "split"
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    if rank == 0:
                        print(f"{m_tag}[ckpt_probe] N_loc={base_nloc} falling back to 'split' loop ckpt (probe peak={probe_t[1].item():.2f} GiB)", flush=True)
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
                            print(f"{m_tag}[ckpt_probe] Stage-3 N_loc={max_stage_nloc} uncheckpointed ('none') fits cleanly: max_peak={s3n_t[1].item():.2f} GiB", flush=True)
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
                            print(f"{m_tag}[ckpt_probe] Stage-3 N_loc={max_stage_nloc} '{stage3_64k_mode}' fits cleanly: max_peak={s3_t[1].item():.2f} GiB", flush=True)
                    else:
                        stage3_64k_mode = "full"
                        model.loop_ckpt_mode = "full"
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        run_step([probe_b64], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        if rank == 0:
                            print(f"{m_tag}[ckpt_probe] Stage-3 N_loc={max_stage_nloc} falling back to 'full' loop ckpt (split peak={s3_t[1].item():.2f} GiB)", flush=True)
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

        # ------------------------------------------------------------------ 8. Clocked Training Loop for Member `m_idx`
        if not clock_inited:
            clock.init(args.out)
            clock_inited = True
            raw_budget_s = float(clock.budget_seconds())
            if args.target_train_wall > 0.0 and args.max_steps == 0:
                wall_so_far0 = time.perf_counter() - t_wall0
                tw_t = torch.tensor([wall_so_far0], dtype=torch.float32, device=device)
                if use_ddp:
                    dist.broadcast(tw_t, src=0)
                wall_so_far0 = float(tw_t.item())
                if math.isfinite(raw_budget_s) and raw_budget_s > 0.0:
                    total_train_budget_s = min(
                        max(30.0, raw_budget_s - post_res),
                        max(30.0, float(args.target_train_wall) - wall_so_far0 - post_res),
                    )
                else:
                    total_train_budget_s = max(30.0, float(args.target_train_wall) - wall_so_far0 - post_res)
            else:
                total_train_budget_s = max(
                    30.0,
                    (raw_budget_s if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 21600.0) - post_res,
                )

        m_clock0_t = torch.tensor([float(clock.total()), time.perf_counter() - t_wall0], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(m_clock0_t, src=0)
        m_clock0 = float(m_clock0_t[0].item())
        wall_now_m = float(m_clock0_t[1].item())

        rem_clock = max(30.0, total_train_budget_s - m_clock0)
        if args.target_train_wall > 0.0 and args.max_steps == 0:
            rem_wall = max(30.0, float(args.target_train_wall) - wall_now_m - post_res)
        else:
            rem_wall = rem_clock
        rem_avail = max(30.0, min(rem_clock, rem_wall) - float(n_members - m_idx) * member_post_res)
        rem_frac_sum = sum(ms["frac"] for ms in member_specs[m_idx:])
        m_budget_s = max(30.0, rem_avail * (m_spec["frac"] / max(1e-6, rem_frac_sum)))

        if rank == 0:
            print(
                f"{m_tag}[clock] wall={wall_now_m:.1f}s clock0={m_clock0:.1f}s raw_budget={raw_budget_s:.1f}s "
                f"member_budget={m_budget_s:.1f}s (frac={m_spec['frac']:.3f}/{rem_frac_sum:.3f}) "
                f"loop_ckpt_32k={fast_32k_mode}",
                flush=True,
            )

        next_gap_idx = 0
        gap_curve = []
        step = 0
        stage_steps = 0
        total_tokens = 0
        cool_pure_train_tokens = 0
        elapsed_s = m_clock0
        m_elapsed_s = 0.0
        avg_dt = 0.35 if int(args.loop_num_passes) <= 1 else 0.45
        last_sync_step = 0
        last_sync_tot = m_clock0
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        bema_anchored = False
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
                est_m_tot = max(0.0, (last_sync_tot - m_clock0) + (step - 1 - last_sync_step) * avg_dt)
                t_frac_sched = min(1.0, est_m_tot / max(1.0, m_budget_s))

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
                    print(f"{m_tag}[bema] captured anchor at step={step} tf={t_frac_sched:.3f}", flush=True)

            if bool(args.use_swa) and (step % max(1, int(args.swa_every)) == 0):
                if t_frac_sched >= args.swa_wide_start:
                    opt.update_swa("wide")
                if t_frac_sched >= args.swa_mid_start:
                    opt.update_swa("mid")
                if t_frac_sched >= args.swa_tight_start:
                    opt.update_swa("tight")
            if bool(args.pema_enable) and lr_cur > 0.0 and (step % max(1, int(args.pema_every)) == 0):
                if t_frac_sched >= float(args.pema_start):
                    opt.update_pema(t_frac_sched, gamma=float(args.pema_gamma), bank="pema", t_origin=0.0)
                if t_frac_sched >= float(args.pema2_start):
                    opt.update_pema(t_frac_sched, gamma=float(args.pema2_gamma), bank="pema2", t_origin=0.0)
                if t_frac_sched >= float(args.pema3_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(args.pema3_gamma),
                        bank="pema3",
                        t_origin=float(args.pema3_start),
                    )

            go = clock.stop()

            need_sync = (step <= 5) or (step % 10 == 0) or (args.max_steps > 0 and step >= args.max_steps)
            if need_sync:
                if rank == 0:
                    ctrl_t[0] = float(clock.total())
                if use_ddp and world > 1:
                    dist.broadcast(ctrl_t, src=0)
                elapsed_s = float(ctrl_t.item())
                m_elapsed_s = max(0.0, elapsed_s - m_clock0)
                if step > last_sync_step:
                    dt_win = (elapsed_s - last_sync_tot) / float(step - last_sync_step)
                    if dt_win > 0.0:
                        avg_dt = 0.6 * avg_dt + 0.4 * dt_win
                last_sync_step = step
                last_sync_tot = elapsed_s

            t_frac_now = (
                float(step) / float(max(1, args.max_steps))
                if args.max_steps > 0
                else min(1.0, m_elapsed_s / max(1.0, m_budget_s))
            )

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
                        f"{m_tag}[curr] step={step} tf={t_frac_now:.3f} stage={cur_stage} cool={in_cool_phase} "
                        f"B={cur_B}x{cur_grad_accum} T={cur_T} ckpt={fast_32k_mode if (cur_B * cur_T // max(1, world)) <= 32768 else stage3_64k_mode} "
                        f"passes={pass_est:.2f}",
                        flush=True,
                    )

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
                        f"{m_tag}{tag} step={step} tf={t_frac_now:.3f} toks={total_tokens / 1e9:.3f}B passes={pass_est:.2f} | "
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
                    f"{m_tag}[step {step:5d}] tf={t_frac_now:.3f} B={cur_B}x{cur_grad_accum} T={cur_T} cool={int(in_cool_phase)} "
                    f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                    f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M dt={avg_dt:.3f}s m_wall={m_elapsed_s:.1f}s",
                    flush=True,
                )

            stop_flag = False
            if args.max_steps > 0:
                stop_flag = step >= args.max_steps
            else:
                future_res = float(n_members - 1 - m_idx) * max(30.0, member_post_res)
                wall_hit = (args.target_train_wall > 0.0) and (
                    (time.perf_counter() - t_wall0) >= max(30.0, args.target_train_wall - post_res - future_res)
                )
                stop_flag = (not go) or (m_elapsed_s >= m_budget_s) or (elapsed_s >= total_train_budget_s) or (rank == 0 and wall_hit)
            sf_t = torch.tensor([1 if stop_flag else 0], dtype=torch.int32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(sf_t, src=0)
            if int(sf_t.item()) != 0:
                break

        loader.stop()
        grand_total_steps += step
        grand_total_tokens += total_tokens

        # ------------------------------------------------------------------ 9. Per-Member Sphere-SWA + PEMA + Temp + ResBias Calibration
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
                        f"{m_tag}[swa_sel] {name:18s}: val_sel_args_bpb={res['args_bpb']:.5f} "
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
                print(f"{m_tag}[swa_sel] WINNER={best_name} val_sel_args_bpb={best_val_sel:.5f}", flush=True)

        model.fold_surface_weights_()

        best_alpha, best_beta = 1.0, 1.0
        temp_cal_val_bpb = float("nan")
        temp_cal_base_bpb = float("nan")
        if len(val_sel_docs) > 0:
            best_alpha, best_beta, temp_cal_val_bpb, temp_cal_base_bpb = calibrate_static_2d_lp_val_sel(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                use_2d=bool(args.temp_cal_2d),
            )
            if best_alpha != 1.0 or best_beta != 1.0:
                with torch.no_grad():
                    model.lm_head.weight.mul_(best_alpha)
                    if model.head_bias is not None and bool(model.head_bias.any().item()):
                        model.head_bias.mul_(best_beta)
            if rank == 0:
                print(
                    f"{m_tag}[temp_cal_2d] alpha*={best_alpha:.3f} beta*={best_beta:.3f} folded into lm_head/head_bias | "
                    f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                    f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f})",
                    flush=True,
                )
        best_tau = 1.0 / max(1e-6, best_alpha)

        resbias_cv_info = {"active": False, "reason": "disabled"}
        if bool(args.head_resbias_cv) and len(val_sel_docs) >= 4:
            db_full, resbias_cv_info = calibrate_head_resbias_cv_unseen(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            if db_full is not None:
                with torch.no_grad():
                    if model.head_bias is None:
                        model.set_head_bias(db_full)
                    else:
                        model.head_bias.add_(db_full.to(device=model.head_bias.device, dtype=model.head_bias.dtype))
            if rank == 0:
                print(
                    f"{m_tag}[resbias_cv] active={resbias_cv_info.get('active')} "
                    f"base_cv={resbias_cv_info.get('base_cv_bpb')} best_cv={resbias_cv_info.get('best_cv_bpb')} "
                    f"delta={resbias_cv_info.get('delta_cv_bpb')} chosen={resbias_cv_info.get('chosen')} "
                    f"({resbias_cv_info.get('eval_s', 0)}s)",
                    flush=True,
                )

        id_inv_tau_cv_info = {"active": False, "reason": "disabled"}
        if bool(args.id_inv_tau_cv) and len(val_sel_docs) >= 4:
            s_full, id_inv_tau_cv_info = calibrate_id_inv_tau_cv_unseen(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                repo_cap=float(args.id_inv_tau_cap),
                canon_lut=(owners_t[1] if owners_t is not None else None),
            )
            if s_full is not None:
                model.set_id_inv_tau(s_full)
            if rank == 0:
                print(
                    f"{m_tag}[id_inv_tau_cv] active={id_inv_tau_cv_info.get('active')} "
                    f"base_cv={id_inv_tau_cv_info.get('base_cv_bpb')} best_cv={id_inv_tau_cv_info.get('best_cv_bpb')} "
                    f"delta={id_inv_tau_cv_info.get('delta_cv_bpb')} chosen={id_inv_tau_cv_info.get('chosen')} "
                    f"range=[{id_inv_tau_cv_info.get('s_min', 1.0)},{id_inv_tau_cv_info.get('s_max', 1.0)}] "
                    f"({id_inv_tau_cv_info.get('eval_s', 0)}s)",
                    flush=True,
                )

        m_final_unseen = {}
        m_final_seen = {}
        m_final_gap = float("nan")
        if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
            m_final_unseen = eval_static_docs_bpb(
                model, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            m_final_seen = eval_static_docs_bpb(
                model, seen_train_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            m_final_gap = m_final_unseen["args_bpb"] - m_final_seen["args_bpb"]
            if rank == 0:
                print(
                    f"{m_tag}[member_gap] winner={best_name} tau={best_tau:.3f} | seen={m_final_seen['args_bpb']:.5f} "
                    f"unseen={m_final_unseen['args_bpb']:.5f} gap={m_final_gap:+.5f} "
                    f"(unseen_synth={m_final_unseen['synth_bpb']:.5f} unseen_copy={m_final_unseen['copy_bpb']:.5f})",
                    flush=True,
                )

        if n_members > 1 and len(val_sel_docs) > 0:
            lp_m, byt_m, fld_m = collect_val_sel_args_logp(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world
            )
            member_val_logps.append(lp_m)
            if val_bytes_ref is None:
                val_bytes_ref = byt_m
                val_fold_ref = fld_m

        if swa_clocked:
            clock.stop()

        if use_ddp:
            dist.barrier()

        pt_name = "model.pt" if n_members == 1 else f"member_{m_idx}.pt"

        def _save_member_pt():
            torch.save(model.state_dict(), os.path.join(args.out, pt_name))
            return True

        _rank0_call_and_bcast(_save_member_pt, rank, use_ddp, label=f"save_{pt_name}")

        member_cfgs.append(model_cfg)
        member_pt_names.append(pt_name)
        member_records.append({
            "idx": m_idx,
            "name": m_spec["name"],
            "path": pt_name,
            "seed": m_seed,
            "steps": step,
            "total_tokens": int(total_tokens),
            "passes_main_est": round(float(total_tokens) / float(est_toks_per_ep_main), 3),
            "n_params": int(n_params),
            "param_counts": pcounts,
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
            "static_2d_lp_folded": {"alpha": float(best_alpha), "beta": float(best_beta)},
            "head_resbias_cv": resbias_cv_info,
            "id_inv_tau_cv": id_inv_tau_cv_info,
            "val_sel_results": swa_results,
            "final_seen": m_final_seen,
            "final_unseen": m_final_unseen,
            "final_gap": round(m_final_gap, 6) if math.isfinite(m_final_gap) else None,
            "gap_curve": gap_curve,
        })

        # Explicitly free full training state before next member (or final ensemble reload)
        del model, opt, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, ce_ws, mtp_ws, mtp_zero_amask
        del loader, resampler_main, resampler_cool, epoch_cache_main, epoch_cache_cool, head_works
        if hasattr(M, "_fourier_attn_mod") and hasattr(M._fourier_attn_mod, "_FourierSplitBandAttn"):
            M._fourier_attn_mod._FourierSplitBandAttn._DLOG_BUF.clear()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    extra_stats = extra_mgr.stats() if extra_mgr is not None else None
    if extra_mgr is not None:
        extra_mgr.stop()
        if rank == 0:
            print(f"[extra] final rank-0 stats: {extra_stats}", flush=True)

    # ------------------------------------------------------------------ 10. Joint Ensemble Calibration & Save Pure-Static Checkpoint
    ens_weights = [1.0 / float(n_members)] * n_members
    ens_weight_info = {"active": False, "reason": "single_member" if n_members == 1 else "no_val_sel"}
    ens_tau = 1.0
    ens_poe_alpha = 0.0
    ens_tau_info = {}
    final_unseen = member_records[0]["final_unseen"]
    final_seen = member_records[0]["final_seen"]
    final_gap = member_records[0]["final_gap"]

    if n_members > 1:
        if len(member_val_logps) == n_members and val_bytes_ref is not None:
            ens_weights, ens_weight_info = fit_ensemble_weights_cv(
                member_val_logps, val_bytes_ref, val_fold_ref, rank, world, use_ddp, device
            )
            if rank == 0:
                print(
                    f"[ens_weights] active={ens_weight_info.get('active')} weights={ens_weight_info.get('weights')} "
                    f"indiv={ens_weight_info.get('indiv_val_sel_bpb')} unif={ens_weight_info.get('uniform_val_sel_bpb')} "
                    f"delta_cv={ens_weight_info.get('delta_cv_bpb')}",
                    flush=True,
                )

        # Reload all K saved members in lightweight eval BF16 (~1.8 GiB total on CUDA) for (tau_ens, poe_alpha) sweep + final unseen gap
        eval_models = [
            M._load_single_member_meta(mcfg, os.path.join(args.out, pt_n), device)
            for mcfg, pt_n in zip(member_cfgs, member_pt_names)
        ]
        if bool(args.ens_tau_cal) and len(val_sel_docs) > 0:
            ens_tau, ens_poe_alpha, ens_tau_best, ens_tau_base, ens_tau_grid = calibrate_ensemble_tau_val_sel(
                eval_models, ens_weights, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            ens_tau_info = {
                "tau": float(ens_tau),
                "poe_alpha": float(ens_poe_alpha),
                "base_val_sel_bpb": round(float(ens_tau_base), 6) if math.isfinite(ens_tau_base) else None,
                "best_val_sel_bpb": round(float(ens_tau_best), 6) if math.isfinite(ens_tau_best) else None,
                "grid": ens_tau_grid,
            }
            if rank == 0:
                print(
                    f"[ens_tau] tau_ens*={ens_tau:.3f} poe_alpha*={ens_poe_alpha:.2f} "
                    f"val_sel={ens_tau_base:.5f} -> {ens_tau_best:.5f}",
                    flush=True,
                )

        if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
            final_unseen = eval_ensemble_docs_bpb(
                eval_models, ens_weights, ens_tau, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                poe_alpha=ens_poe_alpha,
            )
            final_seen = eval_ensemble_docs_bpb(
                eval_models, ens_weights, ens_tau, seen_train_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                poe_alpha=ens_poe_alpha,
            )
            fg = final_unseen["args_bpb"] - final_seen["args_bpb"]
            final_gap = round(fg, 6) if math.isfinite(fg) else None
            if rank == 0:
                print(
                    f"[ens_final_gap] K={n_members} weights={[round(w, 3) for w in ens_weights]} tau={ens_tau:.3f} poe={ens_poe_alpha:.2f} | "
                    f"seen={final_seen['args_bpb']:.5f} unseen={final_unseen['args_bpb']:.5f} gap={fg:+.5f} "
                    f"(unseen_synth={final_unseen['synth_bpb']:.5f} unseen_copy={final_unseen['copy_bpb']:.5f})",
                    flush=True,
                )
        del eval_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if use_ddp:
        dist.barrier()

    def _save_final_config():
        t_tot = float(clock.total())
        if n_members == 1:
            m0 = member_records[0]
            cfg_out = {
                "model": member_cfgs[0],
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
                "winner_swa": m0["winner_swa"],
                "static_temp_folded": m0["static_temp_folded"],
                "static_2d_lp_folded": m0["static_2d_lp_folded"],
                "head_resbias_cv": m0["head_resbias_cv"],
                "id_inv_tau_cv": m0["id_inv_tau_cv"],
            }
        else:
            cfg_out = {
                "ensemble": True,
                "pure_static": True,
                "test_time_adaptation": False,
                "seq_len": int(args.seq_len),
                "ensemble_tau": float(ens_tau),
                "ensemble_poe_alpha": float(ens_poe_alpha),
                "ensemble_weights_cv": ens_weight_info,
                "ensemble_tau_cal": ens_tau_info,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
                "ensemble_members": [
                    {
                        "name": rec["name"],
                        "path": pt_n,
                        "weight": float(w),
                        "model": mcfg,
                        "winner_swa": rec["winner_swa"],
                        "static_temp_folded": rec["static_temp_folded"],
                        "static_2d_lp_folded": rec["static_2d_lp_folded"],
                        "head_resbias_cv": rec["head_resbias_cv"],
                        "id_inv_tau_cv": rec["id_inv_tau_cv"],
                    }
                    for rec, pt_n, w, mcfg in zip(member_records, member_pt_names, ens_weights, member_cfgs)
                ],
            }
        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_out, f, indent=2)

        meta_out = {
            "ensemble": (n_members > 1),
            "n_members": n_members,
            "steps": grand_total_steps,
            "total_tokens": int(grand_total_tokens),
            "passes_main_est": round(float(grand_total_tokens) / float(est_toks_per_ep_main), 3),
            "clock_total_s": round(t_tot, 2),
            "wall_total_s": round(time.perf_counter() - t_wall0, 2),
            "n_params_total": int(sum(r["n_params"] for r in member_records)),
            "holdout_repo_overlap": int(repo_overlap),
            "ensemble_weights": [round(float(w), 6) for w in ens_weights],
            "ensemble_weights_cv": ens_weight_info,
            "ensemble_tau": float(ens_tau),
            "ensemble_tau_cal": ens_tau_info,
            "final_seen": final_seen,
            "final_unseen": final_unseen,
            "final_gap": final_gap,
            "members": member_records,
            "extra_stats": extra_stats,
            "args": vars(args),
        }
        with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2)
        print(
            f"[done] saved pure-static checkpoint (K={n_members}) to {args.out} | steps={grand_total_steps} "
            f"toks={grand_total_tokens:,} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
            flush=True,
        )
        return True

    _rank0_call_and_bcast(_save_final_config, rank, use_ddp, label="save_final_config")

    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and os.path.basename(tmp_dir).startswith("nanotb_retok_"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
