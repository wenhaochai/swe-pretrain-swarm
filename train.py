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
import time

_T0_PROCESS = time.perf_counter()

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_cur_tmp = os.environ.get("TMPDIR", "")
if not _cur_tmp or not (os.path.isdir(_cur_tmp) and os.access(_cur_tmp, os.W_OK | os.X_OK)):
    _cur_tmp = "/tmp" if (os.path.isdir("/tmp") and os.access("/tmp", os.W_OK | os.X_OK)) else os.getcwd()
    os.environ["TMPDIR"] = _cur_tmp
_jit_root = os.path.join(_cur_tmp, f"nanotb_jit_{os.getuid()}_r{_local_rank_env}_p{os.getpid()}")
for _ek, _sub in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
):
    _p = os.path.join(_jit_root, _sub)
    os.makedirs(_p, exist_ok=True)
    os.environ[_ek] = _p
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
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
    # Scaled Inkling 2 Mini trunk architecture (`16L x 1024D`, 4x4 AttnRes + DenseVE-b4 -> 0.00% WS=8 MuonH padding)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--swa_period", type=int, default=4)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=4)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=16)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--loop_ckpt", type=str, default="auto", choices=["auto", "split", "full", "none"])
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--mlp_down_radius_scale", type=float, default=0.408248290463863)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--x0_mlp_anchor", type=int, default=1)
    ap.add_argument("--x0_mlp_init", type=float, default=0.08)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--cal_decoupled_prior", type=int, default=1)
    ap.add_argument("--id_inv_tau_mode", type=str, default="post_logit", choices=["none", "post_logit"])
    ap.add_argument("--id_tau_aux_docs", type=int, default=24)
    ap.add_argument("--head_bias_mode", type=str, default="fixed_lse0", choices=["none", "fixed_lse0", "learn_lse0"])
    ap.add_argument("--head_bias_alpha", type=float, default=8.0,
                    help="Scale-invariant mpt (mass-per-token) smoothing for RepoSqrt ArgsOnly-LSE0: p=(mpt*emp + 1/V)/(mpt+1)")
    ap.add_argument("--logit_softcap_mode", type=str, default="post_asym23",
                    choices=["none", "pre_tanh30", "pre_tanh20", "post_asym23"])
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--ngram_inject", type=str, default="none", choices=["none", "source"])
    ap.add_argument("--ngram_canon", type=int, default=1)
    ap.add_argument("--ngram_rows", type=int, default=16384)
    ap.add_argument("--ngram_dim", type=int, default=64)
    ap.add_argument("--ngram_heads", type=int, default=2)
    ap.add_argument("--ngram_drop", type=float, default=0.10)
    ap.add_argument("--hydra_wd", type=float, default=0.06)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=0)
    ap.add_argument("--use_pve6", type=int, default=0)
    ap.add_argument("--dense_ve_mode", type=str, default="b4", choices=["none", "b3", "b4", "all", "full"])
    # Optimizer & Linear WSD schedule (Bjorck et al. 2024 arXiv:2409.19913 horizon LR scaling for 2.4h / ~4.8B toks)
    ap.add_argument("--lr_mult", type=float, default=0.88)
    ap.add_argument("--adam_lr_ratio", type=float, default=0.40)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.62)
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
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
    ap.add_argument("--ls_nonargs", type=float, default=0.25)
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
    ap.add_argument("--extra_p_a", type=float, default=0.25)
    ap.add_argument("--extra_p_b", type=float, default=0.15)
    ap.add_argument("--extra_mid_start", type=float, default=0.56)
    ap.add_argument("--extra_cool_start", type=float, default=0.75)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_b_res0_prob", type=float, default=0.0)
    ap.add_argument("--extra_b_unk_prob", type=float, default=0.5)
    ap.add_argument("--extra_a_r2_prob", type=float, default=0.25)
    ap.add_argument("--extra_b_r2_prob", type=float, default=0.05)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_args_scale", type=float, default=1.00)
    ap.add_argument("--extra_src_scale", type=float, default=1.00)
    ap.add_argument("--extra_style_scale", type=float, default=1.00)
    ap.add_argument("--extra_ctx_scale", type=float, default=1.00)
    ap.add_argument("--extra_sys_scale", type=float, default=0.00)
    ap.add_argument("--extra_min_ust_cov", type=float, default=0.88)
    ap.add_argument("--extra_antiloop", type=int, default=1)
    ap.add_argument("--extra_task_dedup_cap", type=int, default=2)
    ap.add_argument("--extra_dsir_weight", type=int, default=1)
    ap.add_argument("--extra_dsir_temp", type=float, default=2.0)
    ap.add_argument("--extra_nonthk_mode", type=str, default="none", choices=["none", "raw", "wrap"])
    ap.add_argument("--extra_nonthk_llr_margin", type=float, default=0.20)
    ap.add_argument("--extra_auto_tier_rebalance", type=int, default=1)
    ap.add_argument("--extra_argdense_k", type=int, default=3)
    ap.add_argument("--win_sample_mode", type=str, default="prop_exact", choices=["prop_exact", "argdense", "uniform"])
    ap.add_argument("--win_prop_alpha", type=float, default=0.15)
    # Two-Phase Anti-Memorization Data Curriculum + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.75)
    ap.add_argument("--main_one_win", type=int, default=1)
    ap.add_argument("--main_argdense_k", type=int, default=3)
    ap.add_argument("--main_window_jitter", type=int, default=1)
    ap.add_argument("--main_tier_a_frac", type=float, default=0.50)
    ap.add_argument("--main_repo_alpha", type=float, default=0.25)
    ap.add_argument("--main_res0_rel", type=float, default=0.12)
    ap.add_argument("--main_dup_rel", type=float, default=0.35)
    ap.add_argument("--main_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--cool_one_win", type=int, default=1)
    ap.add_argument("--cool_argdense_k", type=int, default=2)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.48)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.10)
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
    ap.add_argument("--w_args_synth", type=float, default=2.20)
    ap.add_argument("--w_args_copy", type=float, default=1.10)
    ap.add_argument("--asym_keep_cd", type=int, default=1)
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
    ap.add_argument("--swa_wide_start", type=float, default=0.80)
    ap.add_argument("--swa_mid_start", type=float, default=0.85)
    ap.add_argument("--swa_tight_start", type=float, default=0.91)
    ap.add_argument("--swa_every", type=int, default=20)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema2_start", type=float, default=0.78)
    ap.add_argument("--pema2_gamma", type=float, default=3.50)
    ap.add_argument("--pema3_start", type=float, default=0.78)
    ap.add_argument("--pema3_gamma", type=float, default=1.94)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--val_sel_docs", type=int, default=24)
    ap.add_argument("--unseen_val_docs", type=int, default=24)
    ap.add_argument("--seen_train_docs", type=int, default=16)
    ap.add_argument("--gap_eval_fracs", type=str, default="")
    # Kernels, Ensemble & Wall-Clock Controller (`2.4h` <= 9,000s short-queue Hetero-K=2 Inkling 2 Mini Pure-Static Ensemble)
    ap.add_argument("--ensemble_mode", type=str, default="heterok2", choices=["heterok3", "heterok2", "smoke_k3", "single"])
    ap.add_argument("--ens_cal_reserve_s", type=float, default=180.0)
    ap.add_argument("--ens_id_inv_tau", type=int, default=1)
    ap.add_argument("--ens_id_rcap", type=float, default=8.0)
    ap.add_argument("--ens_id_prior_n", type=float, default=64.0)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=8400.0)
    ap.add_argument("--post_reserve_s", type=float, default=70.0)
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

    with M.uncompiled_blocks():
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
                            logits_c = model.apply_calibrated_logits(
                                h_pred[c0:c1] @ W.t(),
                                prev_ids=inp_prev[c0:c1],
                                include_id_inv_tau=True,
                            )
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
    decoupled_prior: bool = True,
):
    """Single-pass unseen-repo (`val_sel`) 2-fold OOF-guarded Decoupled-Prior 2D `(1/tau_W*, alpha_b*)` readout calibration.

    Folds directly into `lm_head.weight` (`*= 1/tau_W*`) and `head_bias` (`*= alpha_b*`) with `0.000s` eval overhead
    and zero extra parameters. Compares Identity `(1, 1)` vs 1D coupled `(1/tau, 1/tau)` vs 2D decoupled `(1/tau_W, alpha_b)`
    via strict even/odd document out-of-fold cross-validation so overfit is impossible.
    """
    tau_grid = [0.86, 0.91, 0.95, 0.98, 1.00, 1.03, 1.06, 1.10, 1.15, 1.22, 1.30, 1.40]
    sc_mode = str(getattr(model, "logit_softcap_mode", "none") or "none").lower().strip()
    is_softcap = sc_mode != "none"
    # When softcap is active, 2D calibration searches post-softcap `inv_t * z_base + delta_lp * hb_cal`
    # so we NEVER fold weights before the nonlinearity! When softcap=="none", searches `inv_t * lg_w + alpha_b * hb_cal`.
    alpha_grid = (
        [-0.25, -0.15, -0.05, 0.0, 0.08, 0.16, 0.25, 0.36, 0.50, 0.65]
        if is_softcap
        else [0.75, 0.88, 0.95, 1.00, 1.06, 1.13, 1.21, 1.30, 1.42, 1.58]
    )
    n_t = len(tau_grid)
    n_a = len(alpha_grid)
    was_train = model.training
    model.eval()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    hb_cal = model.head_bias.float() if model.head_bias is not None else None
    use_2d = bool(decoupled_prior and (hb_cal is not None))
    S = max(1, seq_len // 2)
    nll_1d = torch.zeros(2, n_t, dtype=torch.float64, device=device)
    nll_2d = torch.zeros(2, n_t, n_a, dtype=torch.float64, device=device) if use_2d else None
    fold_bytes = torch.zeros(2, dtype=torch.float64, device=device)

    with M.uncompiled_blocks():
        for j in range(rank, len(doc_slices), max(1, world)):
            d_toks, d_cats = doc_slices[j]
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            f_idx = j & 1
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
                            fold_bytes[f_idx] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                            na = tgt_a.numel()
                            for c0 in range(0, na, 4096):
                                c1 = min(na, c0 + 4096)
                                lg_w = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                                tc = tgt_a[c0:c1]
                                lg_full = model.apply_base_softcap_logits(lg_w, hb_cal, sc_mode)
                                for ti, tau in enumerate(tau_grid):
                                    inv_t = 1.0 / tau
                                    lg_s = lg_full * inv_t
                                    nll_1d[f_idx, ti] += F.cross_entropy(
                                        lg_s, tc, reduction="sum"
                                    ).to(torch.float64)
                                    if use_2d:
                                        lg_base_2d = lg_s if is_softcap else (lg_w * inv_t)
                                        for ai, ab in enumerate(alpha_grid):
                                            nll_2d[f_idx, ti, ai] += F.cross_entropy(
                                                lg_base_2d + ab * hb_cal, tc, reduction="sum"
                                            ).to(torch.float64)
                prev = end
                if end >= L_doc:
                    break
                start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_1d, op=dist.ReduceOp.SUM)
        if use_2d:
            dist.all_reduce(nll_2d, op=dist.ReduceOp.SUM)
        dist.all_reduce(fold_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    fb = fold_bytes.cpu().numpy()
    tb = float(fb[0] + fb[1])
    id_alpha = 0.0 if is_softcap else 1.0
    if tb <= 0.0:
        return 1.0, id_alpha, float("nan"), float("nan"), "none"
    inv_ln2 = 1.0 / math.log(2.0)
    n1 = nll_1d.cpu().numpy()
    n1_tot = n1[0] + n1[1]
    t1_idx = tau_grid.index(1.00)
    bpb_id = float(n1_tot[t1_idx]) * inv_ln2 / tb

    has_two_folds = (fb[0] > 0.0) and (fb[1] > 0.0)
    if has_two_folds:
        # Strict 2-fold out-of-fold evaluation of 1D coupled vs 2D decoupled vs identity
        i0_1d = int(np.argmin(n1[0]))
        i1_1d = int(np.argmin(n1[1]))
        oof_1d = float(n1[1, i0_1d] + n1[0, i1_1d]) * inv_ln2 / tb
        oof_2d = float("inf")
        if use_2d:
            n2 = nll_2d.cpu().numpy()
            n2_tot = n2[0] + n2[1]
            ij0 = np.unravel_index(int(np.argmin(n2[0])), (n_t, n_a))
            ij1 = np.unravel_index(int(np.argmin(n2[1])), (n_t, n_a))
            oof_2d = float(n2[1, ij0[0], ij0[1]] + n2[0, ij1[0], ij1[1]]) * inv_ln2 / tb
        if use_2d and (oof_2d < min(bpb_id, oof_1d) - 1e-5):
            bi, ba = np.unravel_index(int(np.argmin(n2_tot)), (n_t, n_a))
            bpb_best = float(n2_tot[bi, ba]) * inv_ln2 / tb
            return float(tau_grid[bi]), float(alpha_grid[ba]), bpb_best, bpb_id, f"2d_oof({oof_2d:.5f}<1d:{oof_1d:.5f})"
        if oof_1d < bpb_id - 1e-5:
            bi = int(np.argmin(n1_tot))
            bpb_best = float(n1_tot[bi]) * inv_ln2 / tb
            tau_b = float(tau_grid[bi])
            return tau_b, (0.0 if is_softcap else (1.0 / tau_b)), bpb_best, bpb_id, f"1d_oof({oof_1d:.5f})"
        return 1.0, id_alpha, bpb_id, bpb_id, "id_oof"

    # Single-fold fallback (e.g. 1-doc smoke test)
    best_1d_i = int(np.argmin(n1_tot))
    bpb_1d = float(n1_tot[best_1d_i]) * inv_ln2 / tb
    if use_2d:
        n2_tot = (nll_2d[0] + nll_2d[1]).cpu().numpy()
        bi, ba = np.unravel_index(int(np.argmin(n2_tot)), (n_t, n_a))
        bpb_2d = float(n2_tot[bi, ba]) * inv_ln2 / tb
        if bpb_2d < min(bpb_id, bpb_1d) - 1e-5:
            return float(tau_grid[bi]), float(alpha_grid[ba]), bpb_2d, bpb_id, "2d_single"
    if bpb_1d < bpb_id - 1e-5:
        tau_b = float(tau_grid[best_1d_i])
        return tau_b, (0.0 if is_softcap else (1.0 / tau_b)), bpb_1d, bpb_id, "1d_single"
    return 1.0, id_alpha, bpb_id, bpb_id, "id_single"


@torch.no_grad()
def fit_and_select_post_id_inv_tau(
    model: M.Inkling2Mini,
    doc_slices,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    pseudo_ms=(12.0, 24.0, 48.0, 96.0, 192.0),
    n_newton: int = 6,
    s_lo: float = 0.72,
    s_hi: float = 1.38,
):
    """Orthogonal Stage-2 Empirical-Bayes per-input-token inverse temperature `id_inv_tau[ids[t]]`.

    Runs AFTER 2D_LP is folded into `lm_head.weight` and `head_bias`. Fits strictly convex damped
    1D Newton updates over `pseudo_ms` using strict 2-fold repo-disjoint OOF CV + split-half guard,
    requiring BOTH folds AND combined OOF to beat identity before accepting. Pure static, strictly
    causal (`ids[t]` scales logits predicting `ids[t+1]`), `<0.05s` dev overhead.
    """
    V = int(model.lm_head.weight.shape[0])
    ones_s = torch.ones(V, dtype=torch.float32, device=device)
    if len(doc_slices) == 0:
        return ones_s, {"accepted": False, "reason": "no_docs"}

    was_train = model.training
    model.eval()
    model.mark_weights_dirty()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    hb = model.head_bias.float() if model.head_bias is not None else None
    S = max(1, seq_len // 2)

    h_list, prev_list, tgt_list, fold_list = [], [], [], []
    fold_bytes = torch.zeros(2, dtype=torch.float64, device=device)
    with M.uncompiled_blocks():
        for j in range(rank, len(doc_slices), max(1, world)):
            d_toks, d_cats = doc_slices[j]
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            f_idx = j & 1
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
                            h_list.append(h[lo_pos - 1 : T_w - 1].index_select(0, idx_a).to(W.dtype))
                            prev_list.append(inp_prev.index_select(0, idx_a))
                            tgt_list.append(tgt_all.index_select(0, idx_a))
                            fold_list.append(torch.full((idx_a.numel(),), f_idx, dtype=torch.int8, device=device))
                            fold_bytes[f_idx] += pb_lens_gpu.index_select(0, tgt_all.index_select(0, idx_a)).to(torch.float64).sum()
                prev = end
                if end >= L_doc:
                    break
                start += S

    if use_ddp and world > 1:
        dist.all_reduce(fold_bytes, op=dist.ReduceOp.SUM)
    fb = fold_bytes.cpu().numpy()
    tb = float(fb[0] + fb[1])
    if tb <= 0.0:
        if was_train:
            model.train()
        return ones_s, {"accepted": False, "reason": "zero_bytes"}

    if h_list:
        H_loc = torch.cat(h_list, 0)
        P_loc = torch.cat(prev_list, 0)
        Y_loc = torch.cat(tgt_list, 0)
        F_loc = torch.cat(fold_list, 0)
    else:
        H_loc = torch.empty((0, W.shape[1]), dtype=W.dtype, device=device)
        P_loc = torch.empty((0,), dtype=torch.long, device=device)
        Y_loc = torch.empty((0,), dtype=torch.long, device=device)
        F_loc = torch.empty((0,), dtype=torch.int8, device=device)
    del h_list, prev_list, tgt_list, fold_list

    N_loc = int(Y_loc.numel())
    K = len(pseudo_ms)
    lams = torch.tensor([float(m) for m in pseudo_ms], dtype=torch.float64, device=device).unsqueeze(1)
    chunk_sz = 2048
    inv_ln2 = 1.0 / math.log(2.0)

    def _newton_folds(s_init_2kv: torch.Tensor, use_split_folds: bool, lams_vec: torch.Tensor):
        # s_init_2kv: [2, K_cur, V] (if use_split_folds) or [1, K_cur, V] (if full fit)
        s_cur = s_init_2kv.clone()
        n_f, k_c, _ = s_cur.shape
        buf = torch.zeros((2, n_f, k_c, V), dtype=torch.float64, device=device)
        for _ in range(int(n_newton)):
            buf.zero_()
            for c0 in range(0, N_loc, chunk_sz):
                c1 = min(N_loc, c0 + chunk_sz)
                lg = model.apply_calibrated_logits(H_loc[c0:c1] @ W.t(), prev_ids=None, include_id_inv_tau=False)
                z0 = lg - lg.max(dim=-1, keepdim=True).values
                yc = Y_loc[c0:c1]
                pc = P_loc[c0:c1]
                fc = F_loc[c0:c1]
                z0_tgt = z0.gather(1, yc.unsqueeze(1)).squeeze(1)
                for f_i in range(n_f):
                    if use_split_folds:
                        m_f = (fc == f_i)
                        if not bool(m_f.any()):
                            continue
                        z_sub = z0[m_f]
                        p_sub = pc[m_f]
                        zt_sub = z0_tgt[m_f]
                    else:
                        z_sub = z0
                        p_sub = pc
                        zt_sub = z0_tgt
                    for ki in range(k_c):
                        sc = s_cur[f_i, ki].index_select(0, p_sub).float()
                        w = torch.exp(z_sub * sc.unsqueeze(-1))
                        Zs = w.sum(dim=-1).clamp_min(1e-30)
                        wz = w * z_sub
                        mu0 = wz.sum(dim=-1) / Zs
                        e2 = (wz * z_sub).sum(dim=-1) / Zs
                        var = (e2 - mu0.square()).clamp_min(0.0)
                        buf[0, f_i, ki].scatter_add_(0, p_sub, (mu0 - zt_sub).to(torch.float64))
                        buf[1, f_i, ki].scatter_add_(0, p_sub, var.to(torch.float64))
            if use_ddp and world > 1:
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            gh0 = buf[0]
            gh1 = buf[1]
            step = (gh0 + lams_vec.unsqueeze(0) * (s_cur - 1.0)) / (gh1 + lams_vec.unsqueeze(0)).clamp_min(1e-6)
            s_cur = (s_cur - step.clamp(-0.20, 0.20)).clamp(float(s_lo), float(s_hi))
        return s_cur

    has_two_folds = (fb[0] > 0.0) and (fb[1] > 0.0)
    if has_two_folds:
        s_init = torch.ones((2, K, V), dtype=torch.float64, device=device)
        s_folds = _newton_folds(s_init, use_split_folds=True, lams_vec=lams)  # [2, K, V]
        # Strict 2-fold OOF evaluation: score fold 1 with s_folds[0], fold 0 with s_folds[1], plus identity baseline
        nll_oof = torch.zeros((2, K + 1), dtype=torch.float64, device=device)
        for c0 in range(0, N_loc, chunk_sz):
            c1 = min(N_loc, c0 + chunk_sz)
            lg = model.apply_calibrated_logits(H_loc[c0:c1] @ W.t(), prev_ids=None, include_id_inv_tau=False)
            yc = Y_loc[c0:c1]
            pc = P_loc[c0:c1]
            fc = F_loc[c0:c1]
            for f_i in (0, 1):
                m_f = (fc == f_i)
                if not bool(m_f.any()):
                    continue
                lg_sub = lg[m_f]
                y_sub = yc[m_f]
                p_sub = pc[m_f]
                nll_oof[f_i, K] += F.cross_entropy(lg_sub, y_sub, reduction="sum").to(torch.float64)
                other_f = 1 - f_i
                for ki in range(K):
                    sc = s_folds[other_f, ki].index_select(0, p_sub).float()
                    nll_oof[f_i, ki] += F.cross_entropy(lg_sub * sc.unsqueeze(-1), y_sub, reduction="sum").to(torch.float64)
        if use_ddp and world > 1:
            dist.all_reduce(nll_oof, op=dist.ReduceOp.SUM)
        no = nll_oof.cpu().numpy()
        base0 = float(no[0, K]) * inv_ln2 / float(fb[0])
        base1 = float(no[1, K]) * inv_ln2 / float(fb[1])
        base_bpb = float(no[0, K] + no[1, K]) * inv_ln2 / tb
        best_k = None
        best_oof = base_bpb - 1e-4
        oof_by_m = {}
        for ki, pm in enumerate(pseudo_ms):
            v0 = float(no[0, ki]) * inv_ln2 / float(fb[0])
            v1 = float(no[1, ki]) * inv_ln2 / float(fb[1])
            vo = float(no[0, ki] + no[1, ki]) * inv_ln2 / tb
            oof_by_m[str(pm)] = round(vo, 6)
            if (v0 < base0 - 1e-4) and (v1 < base1 - 1e-4) and (vo < best_oof):
                best_oof = vo
                best_k = ki
        if best_k is None:
            if was_train:
                model.train()
            return ones_s, {
                "accepted": False,
                "reason": "oof_guard",
                "base_bpb": round(base_bpb, 6),
                "oof_by_m": oof_by_m,
            }
        best_m = float(pseudo_ms[best_k])
        lam_best = torch.tensor([[best_m]], dtype=torch.float64, device=device)
        s_full = _newton_folds(
            torch.ones((1, 1, V), dtype=torch.float64, device=device),
            use_split_folds=False,
            lams_vec=lam_best,
        )[0, 0].float()
        if was_train:
            model.train()
        dev_abs = (s_full - 1.0).abs()
        return s_full, {
            "accepted": True,
            "mode": "2fold_oof",
            "pseudo_m": best_m,
            "base_bpb": round(base_bpb, 6),
            "oof_bpb": round(best_oof, 6),
            "oof_delta_bpb": round(best_oof - base_bpb, 6),
            "oof_by_m": oof_by_m,
            "n_docs": len(doc_slices),
            "active_toks": int((dev_abs > 1e-3).sum().item()),
            "min_s": round(float(s_full.min().item()), 4),
            "max_s": round(float(s_full.max().item()), 4),
            "std_s": round(float(s_full.std().item()), 4),
        }

    # Single-fold fallback (tiny smoke test with 1 doc): conservatively keep identity
    if was_train:
        model.train()
    return ones_s, {"accepted": False, "reason": "single_fold"}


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


def _build_member_specs(args) -> list[dict]:
    """Return heterogeneous Inkling 2 Mini member specs for the selected `--ensemble_mode`."""
    mode = str(args.ensemble_mode)
    if mode == "single":
        return [{"name": "single", "subdir": "", "wall_share": 1.0, "seed_delta": 0, "overrides": {}}]
    if mode == "smoke_k3":
        return [
            {
                "name": "smoke_m0_6l_d128_b3",
                "subdir": "member_0",
                "wall_share": 0.33,
                "seed_delta": 0,
                "overrides": {
                    "layers": 6, "hidden": 128, "inter": 384, "heads": 4, "kv_heads": 2, "head_dim": 32,
                    "swa_period": 3, "full_attn_offset": 2, "n_layers_per_attn_res_block": 3,
                    "loop_start": 3, "loop_end": 6, "dense_ve_mode": "b3",
                    "lr_mult": 0.90, "w_args_synth": 2.20, "w_args_copy": 1.10,
                },
            },
            {
                "name": "smoke_m1_8l_d128_b4",
                "subdir": "member_1",
                "wall_share": 0.34,
                "seed_delta": 101,
                "overrides": {
                    "layers": 8, "hidden": 128, "inter": 320, "heads": 4, "kv_heads": 2, "head_dim": 32,
                    "swa_period": 4, "full_attn_offset": 3, "n_layers_per_attn_res_block": 4,
                    "loop_start": 4, "loop_end": 8, "dense_ve_mode": "b4",
                    "lr_mult": 0.86, "w_args_synth": 2.30, "w_args_copy": 1.05,
                },
            },
            {
                "name": "smoke_m2_6l_d192_b3",
                "subdir": "member_2",
                "wall_share": 0.33,
                "seed_delta": 202,
                "overrides": {
                    "layers": 6, "hidden": 192, "inter": 512, "heads": 6, "kv_heads": 2, "head_dim": 32,
                    "swa_period": 3, "full_attn_offset": 2, "n_layers_per_attn_res_block": 3,
                    "loop_start": 3, "loop_end": 6, "dense_ve_mode": "b3",
                    "lr_mult": 0.84, "w_args_synth": 2.10, "w_args_copy": 1.15,
                },
            },
        ]
    if mode == "heterok2":
        # 2.4h (<=9,000s short queue) heterogeneous K=2 Inkling 2 Mini ensemble: Fast-16L + Wide-12L (both 4x Full-32K)
        return [
            {
                "name": "m0_fast16_d1024_b4",
                "subdir": "member_0",
                "wall_share": 0.46,
                "seed_delta": 0,
                "overrides": {
                    "layers": 16, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
                    "swa_period": 4, "full_attn_offset": 3, "n_layers_per_attn_res_block": 4,
                    "loop_start": 8, "loop_end": 16, "dense_ve_mode": "b4", "loop_ckpt": "auto",
                    "lr_mult": 0.96, "extra_p_a": 0.25, "extra_p_b": 0.15,
                    "w_args_synth": 2.20, "w_args_copy": 1.10,
                },
            },
            {
                "name": "m1_wide12_d1536_b3",
                "subdir": "member_1",
                "wall_share": 0.54,
                "seed_delta": 202,
                "overrides": {
                    "layers": 12, "hidden": 1536, "inter": 4608, "heads": 24, "kv_heads": 4, "head_dim": 64,
                    "swa_period": 3, "full_attn_offset": 2, "n_layers_per_attn_res_block": 3,
                    "loop_start": 6, "loop_end": 12, "dense_ve_mode": "b3", "loop_ckpt": "auto",
                    "lr_mult": 0.88, "extra_p_a": 0.22, "extra_p_b": 0.14,
                    "w_args_synth": 2.10, "w_args_copy": 1.15,
                },
            },
        ]
    # Default: `heterok3` 6-hour championship ensemble (3 maximally diverse Inkling 2 Mini topologies, all 4x Full-32K)
    return [
        {
            "name": "m0_fast16_d1024_b4",
            "subdir": "member_0",
            "wall_share": 0.30,
            "seed_delta": 0,
            "overrides": {
                "layers": 16, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
                "swa_period": 4, "full_attn_offset": 3, "n_layers_per_attn_res_block": 4,
                "loop_start": 8, "loop_end": 16, "dense_ve_mode": "b4", "loop_ckpt": "auto",
                "lr_mult": 0.90, "extra_p_a": 0.25, "extra_p_b": 0.15,
                "w_args_synth": 2.20, "w_args_copy": 1.10,
            },
        },
        {
            "name": "m1_deep24_d1024_b6",
            "subdir": "member_1",
            "wall_share": 0.36,
            "seed_delta": 101,
            "overrides": {
                "layers": 24, "hidden": 1024, "inter": 2816, "heads": 16, "kv_heads": 4, "head_dim": 64,
                "swa_period": 6, "full_attn_offset": 5, "n_layers_per_attn_res_block": 6,
                "loop_start": 12, "loop_end": 24, "dense_ve_mode": "b3", "loop_ckpt": "auto",
                "lr_mult": 0.86, "extra_p_a": 0.28, "extra_p_b": 0.16,
                "w_args_synth": 2.30, "w_args_copy": 1.05,
            },
        },
        {
            "name": "m2_wide12_d1536_b3",
            "subdir": "member_2",
            "wall_share": 0.34,
            "seed_delta": 202,
            "overrides": {
                "layers": 12, "hidden": 1536, "inter": 4608, "heads": 24, "kv_heads": 4, "head_dim": 64,
                "swa_period": 3, "full_attn_offset": 2, "n_layers_per_attn_res_block": 3,
                "loop_start": 6, "loop_end": 12, "dense_ve_mode": "b3", "loop_ckpt": "auto",
                "lr_mult": 0.84, "extra_p_a": 0.22, "extra_p_b": 0.14,
                "w_args_synth": 2.10, "w_args_copy": 1.15,
            },
        },
    ]


def _apply_member_spec(base_args, spec: dict):
    margs = copy.deepcopy(base_args)
    margs.seed = int(base_args.seed) + int(spec.get("seed_delta", 0))
    for k, v in (spec.get("overrides") or {}).items():
        setattr(margs, k, v)
    return margs


@torch.no_grad()
def _ens_mix_chunk_logprobs(
    h_list: list[torch.Tensor],
    wt_list: list[torch.Tensor],
    members: list[M.Inkling2Mini],
    ids_c: torch.Tensor,
    pos_c: torch.Tensor,
    weights: list[float],
    beta_geo: float,
    tau_ens: float,
    ens_id_inv_tau: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact chunked Hybrid Linear + PoE log-probs matching `model._EnsembleM.logits`."""
    K = len(members)
    use_lin = beta_geo < 1.0 - 1e-7
    use_poe = beta_geo > 1e-7
    log_1m_b = math.log(max(1e-12, 1.0 - beta_geo)) if (use_lin and use_poe) else 0.0
    log_b = math.log(max(1e-12, beta_geo)) if (use_lin and use_poe) else 0.0
    log_w = [math.log(max(1e-12, float(w))) for w in weights]
    lp_lin = None
    poe_acc = None
    for k in range(K):
        mk = members[k]
        hk_c = h_list[k].index_select(0, pos_c)
        raw_w = torch.mm(hk_c, wt_list[k])
        has_id = mk.id_inv_tau is not None
        z_k = mk.apply_calibrated_logits(raw_w, prev_ids=ids_c if has_id else None, include_id_inv_tau=has_id)
        lp_k = F.log_softmax(z_k, dim=-1)
        if use_poe:
            wk = float(weights[k])
            if poe_acc is None:
                poe_acc = lp_k * wk
            else:
                poe_acc.add_(lp_k, alpha=wk)
        if use_lin:
            lp_w = lp_k + log_w[k]
            if lp_lin is None:
                lp_lin = lp_w
            else:
                torch.logaddexp(lp_lin, lp_w, out=lp_lin)
    if use_lin and use_poe:
        lp_poe = F.log_softmax(poe_acc, dim=-1)
        lp_mix = torch.logaddexp(lp_lin + log_1m_b, lp_poe + log_b)
    elif use_poe:
        lp_mix = F.log_softmax(poe_acc, dim=-1)
    else:
        lp_mix = lp_lin
    need_renorm = False
    if abs(float(tau_ens) - 1.0) > 1e-6:
        lp_mix = lp_mix * (1.0 / float(tau_ens))
        need_renorm = True
    if ens_id_inv_tau is not None:
        lp_mix = lp_mix * ens_id_inv_tau.index_select(0, ids_c).float().unsqueeze(-1)
        need_renorm = True
    if need_renorm:
        lp_mix = F.log_softmax(lp_mix, dim=-1)
    return lp_mix


@torch.no_grad()
def eval_ensemble_docs_bpb(
    members: list[M.Inkling2Mini],
    weights: list[float],
    beta_geo: float,
    tau_ens: float,
    doc_slices: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_gpu: torch.Tensor,
    max_window: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk: int = 1024,
    ens_id_inv_tau: torch.Tensor | None = None,
) -> dict:
    """Distributed pure-static AgenticBPB evaluation of a K-member Hybrid Linear + PoE ensemble."""
    K = len(members)
    if K == 0 or len(doc_slices) == 0:
        return {"args_bpb": float("nan"), "synth_bpb": float("nan"), "copy_bpb": float("nan"), "args_bytes": 0.0}
    wt_list = []
    dt_h = torch.bfloat16 if device.type == "cuda" else torch.float32
    for mk in members:
        mk.eval()
        wt_list.append(mk.effective_lm_head_weight(dt_h).contiguous().t())

    # [args_nll, args_bytes, synth_nll, synth_bytes, copy_nll, copy_bytes]
    acc = torch.zeros(6, dtype=torch.float64, device=device)
    with M.uncompiled_blocks():
        for doc_i in range(rank, len(doc_slices), max(1, world)):
            t_np, c_np = doc_slices[doc_i]
            t_all = torch.from_numpy(t_np.astype(np.int64, copy=False)).to(device)
            c_all = torch.from_numpy(c_np.astype(np.int64, copy=False)).to(device)
            L = int(t_all.numel())
            if L < 2:
                continue
            stride = max(1, max_window // 2)
            pos = 0
            while pos < L - 1:
                win_end = min(L, pos + max_window)
                x_in = t_all[pos : win_end - 1]
                y_tg = t_all[pos + 1 : win_end]
                y_cat = c_all[pos + 1 : win_end]
                n_loc = int(x_in.numel())
                score_from = 0 if pos == 0 else min(n_loc, (pos + stride) - pos)
                if score_from < n_loc:
                    cu = torch.tensor([0, n_loc], dtype=torch.int32, device=device)
                    h_list = [mk.hidden(x_in, cu, n_loc) for mk in members]
                    if h_list[0].dtype != wt_list[0].dtype:
                        wt_list = [mk.effective_lm_head_weight(h_list[k].dtype).contiguous().t() for k, mk in enumerate(members)]
                    c_sc = y_cat[score_from:]
                    m_syn = (c_sc == 6)
                    m_cop = (c_sc == 7)
                    m_arg = m_syn | m_cop
                    rel_pos = torch.nonzero(m_arg, as_tuple=False).squeeze(-1)
                    if rel_pos.numel() > 0:
                        abs_pos = rel_pos + score_from
                        y_sub = y_tg.index_select(0, abs_pos)
                        ids_sub = x_in.index_select(0, abs_pos)
                        syn_sub = m_syn.index_select(0, rel_pos)
                        cop_sub = m_cop.index_select(0, rel_pos)
                        b_sub = pb_lens_gpu.index_select(0, y_sub).to(torch.float64)
                        n_m = int(abs_pos.numel())
                        for ci in range(0, n_m, chunk):
                            cj = min(n_m, ci + chunk)
                            lp_mix = _ens_mix_chunk_logprobs(
                                h_list, wt_list, members,
                                ids_sub[ci:cj], abs_pos[ci:cj],
                                weights, beta_geo, tau_ens,
                                ens_id_inv_tau=ens_id_inv_tau,
                            )
                            rows = torch.arange(cj - ci, device=device)
                            nll_c = (-lp_mix[rows, y_sub[ci:cj]]).to(torch.float64)
                            b_c = b_sub[ci:cj]
                            acc[0] += nll_c.sum()
                            acc[1] += b_c.sum()
                            ms = syn_sub[ci:cj]
                            mc = cop_sub[ci:cj]
                            if ms.any():
                                acc[2] += nll_c[ms].sum()
                                acc[3] += b_c[ms].sum()
                            if mc.any():
                                acc[4] += nll_c[mc].sum()
                                acc[5] += b_c[mc].sum()
                    del h_list
                if win_end >= L:
                    break
                pos += stride

    if use_ddp and world > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    inv_ln2 = 1.0 / math.log(2.0)
    a = acc.cpu().tolist()
    return {
        "args_bpb": (a[0] * inv_ln2 / a[1]) if a[1] > 0 else float("nan"),
        "synth_bpb": (a[2] * inv_ln2 / a[3]) if a[3] > 0 else float("nan"),
        "copy_bpb": (a[4] * inv_ln2 / a[5]) if a[5] > 0 else float("nan"),
        "args_bytes": a[1],
    }


@torch.no_grad()
def calibrate_ensemble_hybrid_oof(
    members: list[M.Inkling2Mini],
    member_val_bpbs: list[float],
    cal_docs: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_gpu: torch.Tensor,
    max_window: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk: int = 1024,
) -> tuple[list[float], float, float, dict]:
    """Single-pass chunked 2-fold OOF calibrator for Hybrid Linear + PoE + optional tau_ens.

    Exploits exact normalization of both `p_lin(y) = sum_k w_k p_k(y)` and `lp_poe = log_softmax(sum_k w_k lp_k)`:
      - `lp_lin(y)` needs ZERO `[C, V]` tensors (only scalar target probs `p_k(y)`),
      - `lp_mix(y) = logaddexp(log(1-beta) + lp_lin(y), log(beta) + lp_poe(y))` is exact at the target index,
        so sweeping all `beta_geo` values is effectively free!
    """
    K = len(members)
    unif_w = [1.0 / float(K)] * K
    if K < 2 or len(cal_docs) == 0:
        return unif_w, 0.45, 1.0, {"mode": "fallback_default"}

    # Build deduplicated candidate simplex weight vectors
    raw_ws: list[tuple[float, ...]] = [tuple(unif_w)]
    if K == 3:
        raw_ws.extend([
            (0.44, 0.28, 0.28), (0.28, 0.44, 0.28), (0.28, 0.28, 0.44),
            (0.40, 0.40, 0.20), (0.40, 0.20, 0.40), (0.20, 0.40, 0.40),
            (0.38, 0.34, 0.28), (0.28, 0.34, 0.38), (0.34, 0.38, 0.28), (0.34, 0.28, 0.38),
            (0.50, 0.25, 0.25), (0.25, 0.50, 0.25), (0.25, 0.25, 0.50),
        ])
    elif K == 2:
        raw_ws.extend([(0.65, 0.35), (0.35, 0.65), (0.60, 0.40), (0.40, 0.60)])
    if len(member_val_bpbs) == K and all(math.isfinite(x) for x in member_val_bpbs):
        b_arr = np.array(member_val_bpbs, dtype=np.float64)
        b_min = float(b_arr.min())
        for inv_t in (40.0, 120.0):
            ex = np.exp(-inv_t * (b_arr - b_min))
            w_emp = ex / ex.sum()
            raw_ws.append(tuple(round(float(x), 4) for x in w_emp))
    # Pure single members appended at the end for exact per-member calibration BPB reporting
    single_start_idx = len(raw_ws)
    for k in range(K):
        raw_ws.append(tuple(1.0 if j == k else 0.0 for j in range(K)))

    w_cands: list[tuple[float, ...]] = []
    seen_w = set()
    for w in raw_ws:
        s = sum(w)
        wn = tuple(round(float(x) / s, 4) for x in w)
        if wn not in seen_w:
            seen_w.add(wn)
            w_cands.append(wn)
    n_ens_w = sum(1 for w in w_cands if max(w) < 0.999)
    betas = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0)
    W_cnt = len(w_cands)
    B_cnt = len(betas)
    log_1m_bs = [math.log(max(1e-12, 1.0 - b)) for b in betas]
    log_bs = [math.log(max(1e-12, b)) for b in betas]

    dt_h = torch.bfloat16 if device.type == "cuda" else torch.float32
    wt_list = []
    for mk in members:
        mk.eval()
        wt_list.append(mk.effective_lm_head_weight(dt_h).contiguous().t())

    # Pass 1: Single trunk pass per member per doc over all 48 cal docs, exact 2-fold accumulation
    nll_grid = torch.zeros((2, W_cnt, B_cnt), dtype=torch.float64, device=device)
    bytes_fold = torch.zeros(2, dtype=torch.float64, device=device)

    with M.uncompiled_blocks():
        for doc_i in range(rank, len(cal_docs), max(1, world)):
            fold = doc_i & 1
            t_np, c_np = cal_docs[doc_i]
            t_all = torch.from_numpy(t_np.astype(np.int64, copy=False)).to(device)
            c_all = torch.from_numpy(c_np.astype(np.int64, copy=False)).to(device)
            L = int(t_all.numel())
            if L < 2:
                continue
            stride = max(1, max_window // 2)
            pos = 0
            while pos < L - 1:
                win_end = min(L, pos + max_window)
                x_in = t_all[pos : win_end - 1]
                y_tg = t_all[pos + 1 : win_end]
                y_cat = c_all[pos + 1 : win_end]
                n_loc = int(x_in.numel())
                score_from = 0 if pos == 0 else min(n_loc, (pos + stride) - pos)
                if score_from < n_loc:
                    c_sc = y_cat[score_from:]
                    rel_pos = torch.nonzero((c_sc == 6) | (c_sc == 7), as_tuple=False).squeeze(-1)
                    if rel_pos.numel() > 0:
                        cu = torch.tensor([0, n_loc], dtype=torch.int32, device=device)
                        h_list = [mk.hidden(x_in, cu, n_loc) for mk in members]
                        if h_list[0].dtype != wt_list[0].dtype:
                            wt_list = [mk.effective_lm_head_weight(h_list[k].dtype).contiguous().t() for k, mk in enumerate(members)]
                        abs_pos = rel_pos + score_from
                        y_sub = y_tg.index_select(0, abs_pos)
                        ids_sub = x_in.index_select(0, abs_pos)
                        bytes_fold[fold] += pb_lens_gpu.index_select(0, y_sub).to(torch.float64).sum()
                        n_m = int(abs_pos.numel())
                        for ci in range(0, n_m, chunk):
                            cj = min(n_m, ci + chunk)
                            C_len = cj - ci
                            rows = torch.arange(C_len, device=device)
                            y_c = y_sub[ci:cj]
                            ids_c = ids_sub[ci:cj]
                            pos_c = abs_pos[ci:cj]
                            lp_list = []
                            p_tgt_list = []
                            for k in range(K):
                                mk = members[k]
                                raw_w = torch.mm(h_list[k].index_select(0, pos_c), wt_list[k])
                                has_id = mk.id_inv_tau is not None
                                z_k = mk.apply_calibrated_logits(
                                    raw_w, prev_ids=ids_c if has_id else None, include_id_inv_tau=has_id
                                )
                                lp_k = F.log_softmax(z_k, dim=-1)
                                lp_list.append(lp_k)
                                p_tgt_list.append(lp_k[rows, y_c].exp())
                            # p_tgt: [K, C_len]
                            p_tgt = torch.stack(p_tgt_list, dim=0)
                            for wi, w_vec in enumerate(w_cands):
                                if max(w_vec) >= 0.999:
                                    k_solo = int(np.argmax(w_vec))
                                    nll_solo = (-lp_list[k_solo][rows, y_c]).to(torch.float64).sum()
                                    nll_grid[fold, wi, :] += nll_solo
                                    continue
                                w_t = torch.tensor(w_vec, dtype=torch.float32, device=device)
                                p_lin_y = (w_t.unsqueeze(1) * p_tgt).sum(dim=0).clamp_min(1e-30)
                                lp_lin_y = p_lin_y.log()
                                s_poe = lp_list[0] * float(w_vec[0])
                                for k in range(1, K):
                                    s_poe = s_poe + lp_list[k] * float(w_vec[k])
                                lp_poe_y = s_poe[rows, y_c] - torch.logsumexp(s_poe, dim=-1)
                                for bi, bg in enumerate(betas):
                                    if bg <= 0.0:
                                        lp_y = lp_lin_y
                                    elif bg >= 1.0:
                                        lp_y = lp_poe_y
                                    else:
                                        lp_y = torch.logaddexp(lp_lin_y + log_1m_bs[bi], lp_poe_y + log_bs[bi])
                                    nll_grid[fold, wi, bi] += (-lp_y).to(torch.float64).sum()
                            del lp_list, p_tgt_list, p_tgt
                        del h_list
                if win_end >= L:
                    break
                pos += stride

    if use_ddp and world > 1:
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(bytes_fold, op=dist.ReduceOp.SUM)

    inv_ln2 = 1.0 / math.log(2.0)
    ng = nll_grid.cpu().numpy()
    bf = bytes_fold.cpu().numpy()
    tot_b = float(bf[0] + bf[1])
    if tot_b <= 0.0:
        return unif_w, 0.45, 1.0, {"mode": "no_args_bytes"}

    # Per-member solo calibration BPBs
    solo_bpbs = {}
    for wi, w_vec in enumerate(w_cands):
        if max(w_vec) >= 0.999:
            k_solo = int(np.argmax(w_vec))
            solo_bpbs[f"m{k_solo}"] = round(float(ng[0, wi, 0] + ng[1, wi, 0]) * inv_ln2 / tot_b, 6)

    ens_indices = [wi for wi, w_vec in enumerate(w_cands) if max(w_vec) < 0.999]
    unif_idx = 0  # raw_ws[0] is uniform
    b0_idx = betas.index(0.0)
    b45_idx = betas.index(0.45)
    b1_idx = betas.index(1.0)
    unif_lin_bpb = float(ng[0, unif_idx, b0_idx] + ng[1, unif_idx, b0_idx]) * inv_ln2 / tot_b
    unif_hyb_bpb = float(ng[0, unif_idx, b45_idx] + ng[1, unif_idx, b45_idx]) * inv_ln2 / tot_b
    unif_poe_bpb = float(ng[0, unif_idx, b1_idx] + ng[1, unif_idx, b1_idx]) * inv_ln2 / tot_b

    # Strict 2-fold OOF evaluation of grid selection vs uniform hybrid baseline
    if bf[0] > 0.0 and bf[1] > 0.0:
        best_f0 = min(((wi, bi) for wi in ens_indices for bi in range(B_cnt)), key=lambda ij: ng[0, ij[0], ij[1]])
        best_f1 = min(((wi, bi) for wi in ens_indices for bi in range(B_cnt)), key=lambda ij: ng[1, ij[0], ij[1]])
        oof_nll = float(ng[1, best_f0[0], best_f0[1]] + ng[0, best_f1[0], best_f1[1]])
        oof_bpb = oof_nll * inv_ln2 / tot_b
        best_full = min(
            ((wi, bi) for wi in ens_indices for bi in range(B_cnt)),
            key=lambda ij: ng[0, ij[0], ij[1]] + ng[1, ij[0], ij[1]],
        )
        full_bpb = float(ng[0, best_full[0], best_full[1]] + ng[1, best_full[0], best_full[1]]) * inv_ln2 / tot_b
        best_unif_bi = min((b0_idx, b45_idx, b1_idx), key=lambda bi: ng[0, unif_idx, bi] + ng[1, unif_idx, bi])
        best_unif_bpb = float(ng[0, unif_idx, best_unif_bi] + ng[1, unif_idx, best_unif_bi]) * inv_ln2 / tot_b
        if oof_bpb < best_unif_bpb - 5e-5:
            sel_w = list(w_cands[best_full[0]])
            sel_beta = float(betas[best_full[1]])
            sel_mode = "2fold_oof_grid"
            sel_bpb = full_bpb
        else:
            sel_w = list(unif_w)
            sel_beta = float(betas[best_unif_bi])
            sel_mode = "uniform_guard"
            sel_bpb = best_unif_bpb
    else:
        best_full = min(
            ((wi, bi) for wi in ens_indices for bi in range(B_cnt)),
            key=lambda ij: ng[0, ij[0], ij[1]] + ng[1, ij[0], ij[1]],
        )
        sel_w = list(w_cands[best_full[0]])
        sel_beta = float(betas[best_full[1]])
        sel_mode = "single_fold"
        oof_bpb = float("nan")
        sel_bpb = float(ng[0, best_full[0], best_full[1]] + ng[1, best_full[0], best_full[1]]) * inv_ln2 / tot_b

    # Pass 2: Check optional post-mix `tau_ens` with strict split-half OOF guard
    taus = (0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06)
    T_cnt = len(taus)
    tau_nll = torch.zeros((2, T_cnt), dtype=torch.float64, device=device)
    with M.uncompiled_blocks():
        for doc_i in range(rank, len(cal_docs), max(1, world)):
            fold = doc_i & 1
            t_np, c_np = cal_docs[doc_i]
            t_all = torch.from_numpy(t_np.astype(np.int64, copy=False)).to(device)
            c_all = torch.from_numpy(c_np.astype(np.int64, copy=False)).to(device)
            L = int(t_all.numel())
            if L < 2:
                continue
            stride = max(1, max_window // 2)
            pos = 0
            while pos < L - 1:
                win_end = min(L, pos + max_window)
                x_in = t_all[pos : win_end - 1]
                y_tg = t_all[pos + 1 : win_end]
                y_cat = c_all[pos + 1 : win_end]
                n_loc = int(x_in.numel())
                score_from = 0 if pos == 0 else min(n_loc, (pos + stride) - pos)
                if score_from < n_loc:
                    c_sc = y_cat[score_from:]
                    rel_pos = torch.nonzero((c_sc == 6) | (c_sc == 7), as_tuple=False).squeeze(-1)
                    if rel_pos.numel() > 0:
                        cu = torch.tensor([0, n_loc], dtype=torch.int32, device=device)
                        h_list = [mk.hidden(x_in, cu, n_loc) for mk in members]
                        abs_pos = rel_pos + score_from
                        y_sub = y_tg.index_select(0, abs_pos)
                        ids_sub = x_in.index_select(0, abs_pos)
                        n_m = int(abs_pos.numel())
                        for ci in range(0, n_m, chunk):
                            cj = min(n_m, ci + chunk)
                            rows = torch.arange(cj - ci, device=device)
                            y_c = y_sub[ci:cj]
                            lp_mix = _ens_mix_chunk_logprobs(
                                h_list, wt_list, members,
                                ids_sub[ci:cj], abs_pos[ci:cj],
                                sel_w, sel_beta, 1.0,
                            )
                            lp_y_base = lp_mix[rows, y_c]
                            for ti, tau_v in enumerate(taus):
                                if abs(tau_v - 1.0) < 1e-6:
                                    nll_t = -lp_y_base
                                else:
                                    inv_t = 1.0 / float(tau_v)
                                    nll_t = torch.logsumexp(lp_mix * inv_t, dim=-1) - lp_y_base * inv_t
                                tau_nll[fold, ti] += nll_t.to(torch.float64).sum()
                        del h_list
                if win_end >= L:
                    break
                pos += stride

    if use_ddp and world > 1:
        dist.all_reduce(tau_nll, op=dist.ReduceOp.SUM)
    tn = tau_nll.cpu().numpy()
    t1_idx = taus.index(1.00)
    sel_tau = 1.0
    tau_accepted = False
    if bf[0] > 0.0 and bf[1] > 0.0:
        b0_base = float(tn[0, t1_idx]) * inv_ln2 / float(bf[0])
        b1_base = float(tn[1, t1_idx]) * inv_ln2 / float(bf[1])
        best_ti = t1_idx
        best_tb = float(tn[0, t1_idx] + tn[1, t1_idx]) * inv_ln2 / tot_b
        for ti, tv in enumerate(taus):
            v0 = float(tn[0, ti]) * inv_ln2 / float(bf[0])
            v1 = float(tn[1, ti]) * inv_ln2 / float(bf[1])
            vt = float(tn[0, ti] + tn[1, ti]) * inv_ln2 / tot_b
            if (v0 < b0_base - 1e-4) and (v1 < b1_base - 1e-4) and (vt < best_tb - 1e-4):
                best_ti = ti
                best_tb = vt
        if best_ti != t1_idx:
            sel_tau = float(taus[best_ti])
            tau_accepted = True
            sel_bpb = best_tb

    meta_out = {
        "mode": sel_mode,
        "weights": [round(float(w), 4) for w in sel_w],
        "beta_geo": round(float(sel_beta), 4),
        "tau_ens": round(float(sel_tau), 4),
        "tau_accepted": bool(tau_accepted),
        "solo_cal_bpb": solo_bpbs,
        "unif_lin_bpb": round(unif_lin_bpb, 6),
        "unif_hyb45_bpb": round(unif_hyb_bpb, 6),
        "unif_poe_bpb": round(unif_poe_bpb, 6),
        "oof_bpb": round(oof_bpb, 6) if math.isfinite(oof_bpb) else None,
        "selected_cal_bpb": round(sel_bpb, 6),
        "n_cal_docs": len(cal_docs),
        "n_w_cands": n_ens_w,
    }
    return sel_w, sel_beta, sel_tau, meta_out


@torch.no_grad()
def fit_and_select_ens_id_inv_tau(
    members: list[M.Inkling2Mini],
    weights: list[float],
    beta_geo: float,
    tau_ens: float,
    cal_docs: list[tuple[np.ndarray, np.ndarray]],
    doc_repo_ids: list[int],
    pb_lens_gpu: torch.Tensor,
    max_window: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk: int = 1024,
    rcap: float = 8.0,
    prior_n: float = 64.0,
    beta_min: float = 0.60,
    beta_max: float = 1.50,
    min_fold_gain: float = 1e-4,
) -> tuple[torch.Tensor | None, dict]:
    """Stage-2 Post-Ensemble Flat-EB `ens_id_inv_tau[x_t]` with repo-capped weights & strict 2-fold repo-disjoint OOS gate."""
    K = len(members)
    n_docs = len(cal_docs)
    if K < 2 or n_docs < 2:
        return None, {"accepted": False, "reason": "too_few_docs"}

    V = int(members[0].c["vocab"])
    stride = max(1, max_window // 2)

    # 1. Assign strictly repo-disjoint balanced 2-folds via greedy bin-packing on repo <tool_args> token counts
    repo_to_docs: dict[int, list[int]] = {}
    repo_arg_cnt: dict[int, int] = {}
    for d_i, (t_np, c_np) in enumerate(cal_docs):
        rid = int(doc_repo_ids[d_i]) if (doc_repo_ids is not None and d_i < len(doc_repo_ids) and int(doc_repo_ids[d_i]) >= 0) else -(d_i + 1)
        repo_to_docs.setdefault(rid, []).append(d_i)
        n_arg = int(np.sum((c_np[1:] == 6) | (c_np[1:] == 7))) if len(c_np) > 1 else 0
        repo_arg_cnt[rid] = repo_arg_cnt.get(rid, 0) + n_arg

    if len(repo_to_docs) < 2:
        return None, {"accepted": False, "reason": "single_repo"}

    fold_of = [0] * n_docs
    fold_loads = [0, 0]
    for rid in sorted(repo_to_docs.keys(), key=lambda r: (-repo_arg_cnt[r], r)):
        f_assign = 0 if fold_loads[0] <= fold_loads[1] else 1
        for d_i in repo_to_docs[rid]:
            fold_of[d_i] = f_assign
        fold_loads[f_assign] += max(1, repo_arg_cnt[rid])

    # 2. Precompute deterministic per-(fold, repo_id, x_in) counts across ALL cal_docs for exact `rcap` weighting
    fold_counts: tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]] = ({}, {})
    for d_i, (t_np, c_np) in enumerate(cal_docs):
        f_i = fold_of[d_i]
        rid = int(doc_repo_ids[d_i]) if (doc_repo_ids is not None and d_i < len(doc_repo_ids) and int(doc_repo_ids[d_i]) >= 0) else -(d_i + 1)
        cf = fold_counts[f_i]
        L = len(t_np)
        if L < 2:
            continue
        pos = 0
        while pos < L - 1:
            win_end = min(L, pos + max_window)
            n_loc = win_end - 1 - pos
            score_from = 0 if pos == 0 else min(n_loc, stride)
            if score_from < n_loc:
                c_sc = c_np[pos + 1 + score_from : win_end]
                rel = np.nonzero((c_sc == 6) | (c_sc == 7))[0]
                if rel.size > 0:
                    x_sub = t_np[pos + score_from + rel]
                    uniq, cnt = np.unique(x_sub, return_counts=True)
                    for u, c in zip(uniq.tolist(), cnt.tolist()):
                        key = (rid, int(u))
                        cf[key] = cf.get(key, 0) + int(c)
            if win_end >= L:
                break
            pos += stride

    def _obs_weights(f_i: int, rid: int, x_in_np: np.ndarray) -> torch.Tensor:
        cf = fold_counts[f_i]
        rc = float(rcap)
        w_np = np.empty(len(x_in_np), dtype=np.float32)
        for idx_i, tok_id in enumerate(x_in_np.tolist()):
            c = cf.get((rid, int(tok_id)), 1)
            w_np[idx_i] = 1.0 if c <= rc else (rc / float(c))
        return torch.from_numpy(w_np).to(device=device, dtype=torch.float64)

    def _solve_eb(g_v: torch.Tensor, h_v: torch.Tensor, tok_t: float, h_t: float) -> torch.Tensor:
        mean_h = h_t / max(1.0, tok_t)
        prior_h = max(1e-6, float(prior_n) * mean_h)
        step = g_v / (h_v + prior_h)
        return torch.clamp(1.0 - step, min=float(beta_min), max=float(beta_max)).to(torch.float32)

    dt_h = torch.bfloat16 if device.type == "cuda" else torch.float32
    wt_list = []
    for mk in members:
        mk.eval()
        wt_list.append(mk.effective_lm_head_weight(dt_h).contiguous().t())

    # 3. Pass A: Exact 1-step Newton gradient & Hessian of NLL(beta * lp_mix) w.r.t. beta at beta0=1.0
    g_buf = torch.zeros((2, V), dtype=torch.float64, device=device)
    h_buf = torch.zeros((2, V), dtype=torch.float64, device=device)
    meta_buf = torch.zeros((2, 2), dtype=torch.float64, device=device)  # [tok_tot, h_tot]

    with M.uncompiled_blocks():
        for d_i in range(rank, n_docs, max(1, world)):
            f_i = fold_of[d_i]
            rid = int(doc_repo_ids[d_i]) if (doc_repo_ids is not None and d_i < len(doc_repo_ids) and int(doc_repo_ids[d_i]) >= 0) else -(d_i + 1)
            t_np, c_np = cal_docs[d_i]
            t_all = torch.from_numpy(t_np.astype(np.int64, copy=False)).to(device)
            c_all = torch.from_numpy(c_np.astype(np.int64, copy=False)).to(device)
            L = int(t_all.numel())
            if L < 2:
                continue
            pos = 0
            while pos < L - 1:
                win_end = min(L, pos + max_window)
                x_in = t_all[pos : win_end - 1]
                y_tg = t_all[pos + 1 : win_end]
                y_cat = c_all[pos + 1 : win_end]
                n_loc = int(x_in.numel())
                score_from = 0 if pos == 0 else min(n_loc, stride)
                if score_from < n_loc:
                    c_sc = y_cat[score_from:]
                    rel_pos = torch.nonzero((c_sc == 6) | (c_sc == 7), as_tuple=False).squeeze(-1)
                    if rel_pos.numel() > 0:
                        cu = torch.tensor([0, n_loc], dtype=torch.int32, device=device)
                        h_list = [mk.hidden(x_in, cu, n_loc) for mk in members]
                        if h_list[0].dtype != wt_list[0].dtype:
                            wt_list = [mk.effective_lm_head_weight(h_list[k].dtype).contiguous().t() for k, mk in enumerate(members)]
                        abs_pos = rel_pos + score_from
                        y_sub = y_tg.index_select(0, abs_pos)
                        ids_sub = x_in.index_select(0, abs_pos)
                        ids_sub_np = ids_sub.detach().cpu().numpy()
                        w_sub = _obs_weights(f_i, rid, ids_sub_np)
                        n_m = int(abs_pos.numel())
                        for ci in range(0, n_m, chunk):
                            cj = min(n_m, ci + chunk)
                            z = _ens_mix_chunk_logprobs(
                                h_list, wt_list, members,
                                ids_sub[ci:cj], abs_pos[ci:cj],
                                weights, beta_geo, tau_ens,
                                ens_id_inv_tau=None,
                            )
                            xi = ids_sub[ci:cj]
                            yi = y_sub[ci:cj]
                            wi = w_sub[ci:cj]
                            p = z.exp()
                            ez = (p * z).sum(dim=-1)
                            zd = z - ez.unsqueeze(-1)
                            var = (p * zd * zd).sum(dim=-1).clamp_min(0.0)
                            zy = z.gather(1, yi.unsqueeze(1)).squeeze(1)
                            g_c = (ez - zy).to(torch.float64) * wi
                            h_c = var.to(torch.float64) * wi
                            g_buf[f_i].scatter_add_(0, xi, g_c)
                            h_buf[f_i].scatter_add_(0, xi, h_c)
                            meta_buf[f_i, 0] += wi.sum()
                            meta_buf[f_i, 1] += h_c.sum()
                        del h_list
                if win_end >= L:
                    break
                pos += stride

    if use_ddp and world > 1:
        dist.all_reduce(g_buf, op=dist.ReduceOp.SUM)
        dist.all_reduce(h_buf, op=dist.ReduceOp.SUM)
        dist.all_reduce(meta_buf, op=dist.ReduceOp.SUM)

    if float(meta_buf[0, 0].item()) <= 0.0 or float(meta_buf[1, 0].item()) <= 0.0:
        return None, {"accepted": False, "reason": "empty_fold"}

    tau_f = [
        _solve_eb(g_buf[f_i], h_buf[f_i], float(meta_buf[f_i, 0].item()), float(meta_buf[f_i, 1].item()))
        for f_i in (0, 1)
    ]
    tau_full = _solve_eb(
        g_buf[0] + g_buf[1], h_buf[0] + h_buf[1],
        float((meta_buf[0, 0] + meta_buf[1, 0]).item()),
        float((meta_buf[0, 1] + meta_buf[1, 1]).item()),
    )

    # 4. Pass B: Strict repo-disjoint 2-fold OOS verification
    s2_eval = torch.zeros((2, 3), dtype=torch.float64, device=device)  # [nll_pre, nll_s2, bytes]
    with M.uncompiled_blocks():
        for d_i in range(rank, n_docs, max(1, world)):
            f_i = fold_of[d_i]
            other = 1 - f_i
            t_np, c_np = cal_docs[d_i]
            t_all = torch.from_numpy(t_np.astype(np.int64, copy=False)).to(device)
            c_all = torch.from_numpy(c_np.astype(np.int64, copy=False)).to(device)
            L = int(t_all.numel())
            if L < 2:
                continue
            pos = 0
            while pos < L - 1:
                win_end = min(L, pos + max_window)
                x_in = t_all[pos : win_end - 1]
                y_tg = t_all[pos + 1 : win_end]
                y_cat = c_all[pos + 1 : win_end]
                n_loc = int(x_in.numel())
                score_from = 0 if pos == 0 else min(n_loc, stride)
                if score_from < n_loc:
                    c_sc = y_cat[score_from:]
                    rel_pos = torch.nonzero((c_sc == 6) | (c_sc == 7), as_tuple=False).squeeze(-1)
                    if rel_pos.numel() > 0:
                        cu = torch.tensor([0, n_loc], dtype=torch.int32, device=device)
                        h_list = [mk.hidden(x_in, cu, n_loc) for mk in members]
                        abs_pos = rel_pos + score_from
                        y_sub = y_tg.index_select(0, abs_pos)
                        ids_sub = x_in.index_select(0, abs_pos)
                        b_sub = pb_lens_gpu.index_select(0, y_sub).to(torch.float64)
                        n_m = int(abs_pos.numel())
                        for ci in range(0, n_m, chunk):
                            cj = min(n_m, ci + chunk)
                            rows = torch.arange(cj - ci, device=device)
                            yi = y_sub[ci:cj]
                            xi = ids_sub[ci:cj]
                            z_pre = _ens_mix_chunk_logprobs(
                                h_list, wt_list, members,
                                xi, abs_pos[ci:cj],
                                weights, beta_geo, tau_ens,
                                ens_id_inv_tau=None,
                            )
                            nll_pre = (-z_pre[rows, yi]).to(torch.float64).sum()
                            sc_oof = tau_f[other].index_select(0, xi).unsqueeze(-1)
                            z_s2 = F.log_softmax(z_pre * sc_oof, dim=-1)
                            nll_s2 = (-z_s2[rows, yi]).to(torch.float64).sum()
                            s2_eval[f_i, 0] += nll_pre
                            s2_eval[f_i, 1] += nll_s2
                            s2_eval[f_i, 2] += b_sub[ci:cj].sum()
                        del h_list
                if win_end >= L:
                    break
                pos += stride

    if use_ddp and world > 1:
        dist.all_reduce(s2_eval, op=dist.ReduceOp.SUM)

    inv_ln2 = 1.0 / math.log(2.0)
    b0 = max(1.0, float(s2_eval[0, 2].item()))
    b1 = max(1.0, float(s2_eval[1, 2].item()))
    bt = max(1.0, b0 + b1)
    pre0 = float(s2_eval[0, 0].item()) * inv_ln2 / b0
    s2_0 = float(s2_eval[0, 1].item()) * inv_ln2 / b0
    pre1 = float(s2_eval[1, 0].item()) * inv_ln2 / b1
    s2_1 = float(s2_eval[1, 1].item()) * inv_ln2 / b1
    pre_t = float((s2_eval[0, 0] + s2_eval[1, 0]).item()) * inv_ln2 / bt
    s2_t = float((s2_eval[0, 1] + s2_eval[1, 1]).item()) * inv_ln2 / bt
    g0 = pre0 - s2_0
    g1 = pre1 - s2_1
    gt = pre_t - s2_t
    accepted = (g0 >= float(min_fold_gain)) and (g1 >= float(min_fold_gain)) and (gt >= float(min_fold_gain))
    dev_abs = (tau_full - 1.0).abs()
    report = {
        "accepted": bool(accepted),
        "rcap": float(rcap),
        "prior_n": float(prior_n),
        "n_docs": int(n_docs),
        "n_repos": int(len(repo_to_docs)),
        "oof_pre_bpb": round(pre_t, 6),
        "oof_s2_bpb": round(s2_t, 6),
        "oof_gain": round(gt, 6),
        "fold0_gain": round(g0, 6),
        "fold1_gain": round(g1, 6),
        "active_toks": int((dev_abs > 1e-3).sum().item()),
        "min_s": round(float(tau_full.min().item()), 4),
        "max_s": round(float(tau_full.max().item()), 4),
        "val_bytes": int(bt),
    }
    return (tau_full if accepted else None), report


def main():
    t_wall0 = _T0_PROCESS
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
        os.path.join(train_split_dir, "tokenizer.json"),
        os.path.join(os.path.dirname(train_split_dir), "tokenizer", "tokenizer.json"),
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
        n_aux_cal = int(args.id_tau_aux_docs) if str(args.id_inv_tau_mode) == "post_logit" else 0
        n_tot_hold = int(args.val_sel_docs) + n_aux_cal + int(args.unseen_val_docs)
        all_hold = DU.pick_unseen_holdout_docs(
            offs, meta, prompt_hashes, k_holdout=n_tot_hold, seed=args.seed, seq_len=args.seq_len,
            prefer_resolved=True,
        )
        rng_split = np.random.default_rng((args.seed, 99199))
        hold_perm = list(all_hold)
        rng_split.shuffle(hold_perm)
        if len(hold_perm) >= n_tot_hold:
            n_vs = int(args.val_sel_docs)
            n_ac = n_aux_cal
            n_uv = int(args.unseen_val_docs)
        else:
            # Graceful proportional split on small smoke-test corpora
            n_h = len(hold_perm)
            n_vs = min(int(args.val_sel_docs), max(1 if n_h >= 1 else 0, (n_h * max(1, int(args.val_sel_docs))) // max(1, n_tot_hold)))
            rem = max(0, n_h - n_vs)
            n_uv = min(int(args.unseen_val_docs), rem // (2 if n_aux_cal > 0 else 1))
            n_ac = min(n_aux_cal, max(0, rem - n_uv))
        val_sel_idx = sorted(hold_perm[:n_vs])
        aux_cal_idx = sorted(hold_perm[n_vs : n_vs + n_ac])
        unseen_val_idx = sorted(hold_perm[n_vs + n_ac : n_vs + n_ac + n_uv])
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

        hold_prompt_crcs_l = []
        for h_i in holdout_set:
            src_i = int(doc_indices[int(h_i)])
            s0, s1 = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            if s1 > s0 + 4:
                h_txt = src_dec.decode_body(src_toks, s0, min(s1, s0 + 4096))[0]
                pc = ES.extract_user_prompt_crc32(h_txt)
                if pc:
                    hold_prompt_crcs_l.append(pc)
        hold_prompt_crcs = frozenset(hold_prompt_crcs_l)

        print(
            f"[plan] val_sel={len(val_sel_idx)} aux_cal={len(aux_cal_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
            f"holdout_repo_overlap={repo_overlap} hold_prompt_crcs={len(hold_prompt_crcs)}",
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
            val_sel_idx, aux_cal_idx, unseen_val_idx, seen_train_idx, holdout_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            repo_overlap,
            hold_repos_b, train_res1_repos_b, train_all_repos_b, hold_prompt_crcs,
        )

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, aux_cal_idx, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b, hold_prompt_crcs,
    ) = _rank0_call_and_bcast(_build_split_plan, rank, use_ddp, label="build_split_plan")

    extra_dir = ""
    disc_info = {}
    if bool(args.extra_enable):
        data_real = os.path.realpath(train_split_dir)
        data_arg_real = os.path.realpath(args.data)
        if args.extra_dir:
            extra_dir = args.extra_dir
        else:
            extra_dir = ""
            for cand_ex in (
                os.path.join(data_real, "extra"),
                os.path.join(data_arg_real, "extra"),
                os.path.join(data_arg_real, "train", "extra"),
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
            step_i = max(1, len(cand_i) // 96)
            for idx_s in cand_i[::step_i][:96]:
                s0, s1 = int(src_offs[idx_s, 0]), int(src_offs[idx_s, 1])
                if s1 > s0 + 4:
                    sample_txts.append(src_dec.decode_body(src_toks, s0, s1)[0])
            return ES.discover_extra_subsets(
                data_real, extra_dir,
                prim_sample_texts=sample_txts,
                prim_has_res1=has_r1,
                prim_modal_lang=mod_lang,
                min_ust_cov=float(args.extra_min_ust_cov),
                dsir_temp=float(args.extra_dsir_temp),
                use_antiloop=bool(args.extra_antiloop),
                nonthk_mode=str(args.extra_nonthk_mode),
                nonthk_llr_margin=float(args.extra_nonthk_llr_margin),
            )

        disc_info = (
            _rank0_call_and_bcast(_discover_extra, rank, use_ddp, label="discover_extra_subsets")
            if (extra_dir and os.path.isdir(extra_dir))
            else {}
        )

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    aux_cal_docs = build_eval_doc_slices(toks, cats_mmap, offs, aux_cal_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)

    # Shared precomputed tables across all ensemble members (computed ONCE)
    pb_lens_gpu = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    shared_owners_np, shared_is_owner_np = (None, None)
    if (bool(args.use_dual_surface) and (bool(args.use_in_surface) or bool(args.use_head_surface))) or (
        str(args.ngram_inject) == "source" and bool(args.ngram_canon)
    ):
        shared_owners_np, shared_is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)

    shared_head_bias_lp = None
    shared_head_bias_n = 0
    if str(args.head_bias_mode) != "none":
        def _compute_shared_args_lse0():
            mpt = max(1e-3, float(args.head_bias_alpha))
            counts = np.zeros(V, dtype=np.float64)
            repo_cnt = {}
            if repo_ids_main is not None and len(repo_ids_main) == len(offs):
                for i_doc in range(len(offs)):
                    if (i_doc in holdout_set) or (p_inc_main[i_doc] <= 0.0):
                        continue
                    r_id = int(repo_ids_main[i_doc])
                    if r_id >= 0:
                        repo_cnt[r_id] = repo_cnt.get(r_id, 0.0) + float(p_inc_main[i_doc])
            n_used = 0
            for i_doc in range(len(offs)):
                if (i_doc in holdout_set) or (p_inc_main[i_doc] <= 0.0):
                    continue
                lo_i, hi_i = int(offs[i_doc, 0]), int(offs[i_doc, 1])
                if hi_i - lo_i < 2:
                    continue
                c_sl = cats_mmap[lo_i + 1 : hi_i]
                m = (c_sl == 6) | (c_sl == 7)
                if np.any(m):
                    t_sl = toks[lo_i + 1 : hi_i][m]
                    t_sl = t_sl[(t_sl >= 0) & (t_sl < V)]
                    if t_sl.size:
                        w_doc = float(p_inc_main[i_doc])
                        if repo_cnt:
                            rc = repo_cnt.get(int(repo_ids_main[i_doc]), 0.0)
                            if rc > 1.0:
                                w_doc /= math.sqrt(rc)
                        counts += w_doc * np.bincount(t_sl, minlength=V)
                        n_used += int(t_sl.size)
            tot_raw = float(counts.sum())
            if tot_raw <= 0.0:
                probs = np.full(V, 1.0 / float(V), dtype=np.float64)
            else:
                alpha_eff = tot_raw / (float(V) * mpt)
                probs = (counts + alpha_eff) / (tot_raw + float(V) * alpha_eff)
            return np.log(probs).astype(np.float32), n_used

        shared_head_bias_lp, shared_head_bias_n = _rank0_call_and_bcast(
            _compute_shared_args_lse0, rank, use_ddp, label="compute_shared_args_lse0"
        )

    shared_arg_cs_block = 256
    need_arg_cs = (
        (str(args.win_sample_mode) == "prop_exact")
        or (int(args.main_argdense_k) > 1)
        or (int(args.cool_argdense_k) > 1)
    )
    shared_arg_cs = None
    if need_arg_cs:
        n_blk_cs = (len(cats_mmap) + shared_arg_cs_block - 1) // shared_arg_cs_block
        if rank == 0:
            shared_arg_cs = DU.build_arg_cumsum(cats_mmap, block=shared_arg_cs_block)
        else:
            shared_arg_cs = np.empty(n_blk_cs + 1, dtype=np.int64)
        if use_ddp and world > 1:
            cs_t = torch.from_numpy(shared_arg_cs).to(device)
            dist.broadcast(cs_t, src=0)
            if rank != 0:
                shared_arg_cs = cs_t.cpu().numpy()
            del cs_t
    if rank == 0 and shared_arg_cs is not None:
        print(
            f"[win_sample] shared arg_cs built (block={shared_arg_cs_block}, len={len(shared_arg_cs):,}, "
            f"mode={args.win_sample_mode}, alpha={args.win_prop_alpha:.2f})",
            flush=True,
        )

    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config.recompile_limit, "real", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config.cache_size_limit, "real", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    clock.init(args.out)
    raw_budget_s = float(clock.budget_seconds())
    member_specs = _build_member_specs(args)
    K_members = len(member_specs)
    ens_cal_res = (float(args.ens_cal_reserve_s) if (K_members >= 2 and args.max_steps == 0) else 0.0)
    post_res_each = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
    if rank == 0:
        spec_desc = ", ".join(f"{s['name']}({s['wall_share']:.2f})" for s in member_specs)
        print(
            f"[ensemble] mode={args.ensemble_mode} K={K_members} [{spec_desc}] | "
            f"setup={time.perf_counter() - t_setup0:.1f}s raw_budget={raw_budget_s:.1f}s "
            f"target_wall={args.target_train_wall:.1f}s ens_cal_res={ens_cal_res:.1f}s",
            flush=True,
        )
    def _train_member(m_idx: int, spec: dict, margs, member_budget_s: float, member_wall_deadline: float):
        if rank == 0:
            os.makedirs(margs.out, exist_ok=True)
        if use_ddp:
            dist.barrier()
        extra_mgr = None
        if bool(margs.extra_enable) and extra_dir and os.path.isdir(extra_dir):
            extra_mgr = ES.ExtraCurriculumManager(
                extra_dir=extra_dir,
                ctok=ctok,
                tagger=tagger,
                rank=rank,
                world=world,
                seed=margs.seed,
                ctx_warmup=margs.ctx_warmup,
                a_subsets=margs.extra_a_subsets,
                b_subsets=margs.extra_b_subsets,
                p_a_plateau=margs.extra_p_a,
                p_b_plateau=margs.extra_p_b,
                mid_start=margs.extra_mid_start,
                cool_start=margs.extra_cool_start,
                cool_p_a=margs.extra_cool_p_a,
                b_res0_prob=margs.extra_b_res0_prob,
                b_unk_prob=margs.extra_b_unk_prob,
                a_r2_prob=margs.extra_a_r2_prob,
                b_r2_prob=margs.extra_b_r2_prob,
                hold_repos=hold_repos_b,
                train_res1_repos=train_res1_repos_b,
                train_all_repos=train_all_repos_b,
                extra_role_gate=bool(margs.extra_role_gate),
                disc_info=disc_info,
                use_modal_pace=(device.type == "cuda"),
                use_dsir_weight=bool(margs.extra_dsir_weight),
                use_antiloop=bool(margs.extra_antiloop),
                nonthk_mode=str(margs.extra_nonthk_mode),
                auto_tier_rebalance=bool(margs.extra_auto_tier_rebalance),
                argdense_k=int(margs.extra_argdense_k),
                win_sample_mode=str(margs.win_sample_mode),
                win_prop_alpha=float(margs.win_prop_alpha),
                hold_prompt_crcs=hold_prompt_crcs,
                task_dedup_cap=int(margs.extra_task_dedup_cap),
            )
            if extra_mgr.enabled:
                extra_mgr.start()
                if rank == 0:
                    dw = disc_info.get("dsir_weights") or {}
                    dw_str = ",".join(f"{k}:{v:.2f}" for k, v in sorted(dw.items(), key=lambda kv: -kv[1])[:8])
                    print(
                        f"[m{m_idx} extra] started streaming from {extra_dir} | "
                        f"a={extra_mgr.a_subsets_resolved} (p={extra_mgr.p_a_plateau:.3f}) "
                        f"b={extra_mgr.b_subsets_resolved} (p={extra_mgr.p_b_plateau:.3f}) | "
                        f"seed={margs.seed} top_w=[{dw_str}]",
                        flush=True,
                    )
            else:
                extra_mgr = None
        # ------------------------------------------------------------------ 5. Build Inkling2Mini, DualSurface, MTP & ShardedInklingMuonH
        if margs.loop_ckpt == "auto":
            init_ckpt_mode = "none" if int(margs.loop_num_passes) <= 1 else "split"
        else:
            init_ckpt_mode = str(margs.loop_ckpt)
        model_cfg = {
            "vocab": V,
            "bos_id": bos_id,
            "eos_id": eos_id,
            "eot_id": eot_id,
            "hidden": int(margs.hidden),
            "inter": int(margs.inter),
            "layers": int(margs.layers),
            "heads": int(margs.heads),
            "kv_heads": int(margs.kv_heads),
            "head_dim": int(margs.head_dim),
            "sliding_window_size": int(margs.sliding_window_size),
            "swa_period": int(margs.swa_period),
            "full_attn_offset": int(margs.full_attn_offset),
            "d_rel": int(margs.d_rel),
            "rel_extent": int(margs.rel_extent),
            "fourier_rel_near": int(margs.fourier_rel_near),
            "fourier_rel_freqs": int(margs.fourier_rel_freqs),
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "qk_l2_clip_threshold": 16.0,
            "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": int(margs.sconv_kernel_size),
            "sconv_init_std": 0.02,
            "n_layers_per_attn_res_block": int(margs.n_layers_per_attn_res_block),
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "loop_start": int(margs.loop_start),
            "loop_end": int(margs.loop_end),
            "loop_num_passes": int(margs.loop_num_passes),
            "loop_gate_rank": int(margs.loop_gate_rank),
            "checkpoint_loop": (init_ckpt_mode != "none"),
            "loop_ckpt_mode": init_ckpt_mode,
            "use_smear": bool(margs.use_smear),
            "sublayer_scale": bool(margs.sublayer_scale),
            "attn_scale_init": float(margs.attn_scale_init),
            "mlp_scale_init": float(margs.mlp_scale_init),
            "mlp_down_radius_scale": float(margs.mlp_down_radius_scale),
            "use_boundary_msar": bool(margs.use_boundary_msar),
            "use_canon_d": bool(margs.use_canon_d),
            "x0_mlp_anchor": bool(margs.x0_mlp_anchor),
            "x0_mlp_init": float(margs.x0_mlp_init),
            "ar_reset_boundary": bool(margs.ar_reset_boundary),
            "id_inv_tau_mode": str(margs.id_inv_tau_mode),
            "head_bias_mode": str(margs.head_bias_mode),
            "logit_softcap_mode": str(margs.logit_softcap_mode),
            "post_inv_tau": 1.0,
            "post_bias_delta": 0.0,
            "use_xsa_full": bool(margs.use_xsa_full),
            "ngram_inject": str(margs.ngram_inject),
            "ngram_canon": bool(margs.ngram_canon),
            "ngram_rows": int(margs.ngram_rows),
            "ngram_dim": int(margs.ngram_dim),
            "ngram_heads": int(margs.ngram_heads),
            "ngram_drop": float(margs.ngram_drop),
            "indep_head": bool(margs.indep_head),
            "emb_sqrtD": bool(margs.emb_sqrtD),
            "use_pve6": bool(margs.use_pve6),
            "dense_ve_mode": str(margs.dense_ve_mode),
            "eps": 1e-6,
            "seq_len": int(margs.seq_len),
        }

        # Per-member compile cache reset handled by caller between heterogeneous topologies

        torch.manual_seed(margs.seed)
        np.random.seed(margs.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(margs.seed)
        model = M.Inkling2Mini(model_cfg, init_weights=True, seed=margs.seed).to(device)
        if use_ddp and world > 1:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)

        use_in_surf = bool(margs.use_dual_surface) and bool(margs.use_in_surface)
        use_head_surf = bool(margs.use_dual_surface) and bool(margs.use_head_surface)
        emb_surf_owners = None
        head_surf_owners = None
        emb_is_owner_4v = None
        head_is_owner_4v = None
        owners_np = None
        if use_in_surf or use_head_surf or (str(margs.ngram_inject) == "source" and bool(margs.ngram_canon)):
            owners_np, is_owner_np = shared_owners_np, shared_is_owner_np
            if use_in_surf or use_head_surf:
                owners_t = torch.from_numpy(owners_np).to(device=device, dtype=torch.long)
                is_owner_t = torch.from_numpy(is_owner_np).to(device=device, dtype=torch.bool)
                if use_in_surf:
                    emb_surf_owners = owners_t
                    emb_is_owner_4v = is_owner_t
                if use_head_surf:
                    head_surf_owners = owners_t
                    head_is_owner_4v = is_owner_t
                model.set_surface_owners(emb_surf_owners, head_surf_owners)
                if rank == 0:
                    ratios = [float(is_owner_np[c].mean()) for c in range(4)]
                    print(
                        f"[dual_surface] in={use_in_surf} head={use_head_surf} "
                        f"unique_owner_frac=[priv={ratios[0]:.3f}, canon={ratios[1]:.3f}, pre3={ratios[2]:.3f}, suf3={ratios[3]:.3f}]",
                        flush=True,
                    )
            if model.hydra_ngram is not None and model.hydra_ngram.canon_lut is not None:
                model.set_ngram_canon_lut_(torch.from_numpy(owners_np[1].astype(np.int32)))
                if rank == 0:
                    n_uniq_c = int(np.unique(owners_np[1]).size)
                    print(
                        f"[hydra_ngram] source=True canon=True unique_stems={n_uniq_c}/{V} "
                        f"rows={margs.ngram_rows} dim={margs.ngram_dim}x2 heads={margs.ngram_heads} drop={margs.ngram_drop}",
                        flush=True,
                    )

        if model.head_bias is not None and shared_head_bias_lp is not None:
            lp_np, n_args_used = shared_head_bias_lp, shared_head_bias_n
            model.set_head_bias_(torch.from_numpy(lp_np))
            if rank == 0:
                lse_val = float(torch.logsumexp(model.head_bias.detach().float(), dim=0).item())
                print(
                    f"[head_bias] mode={margs.head_bias_mode} alpha={margs.head_bias_alpha} "
                    f"args_toks={n_args_used} lse={lse_val:+.2e} min={float(lp_np.min()):.2f} max={float(lp_np.max()):.2f}",
                    flush=True,
                )

        pcounts = model.param_counts()
        n_params = int(pcounts["total_params"])
        layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
        if rank == 0:
            full_layers = [i for i, w in enumerate(layer_windows) if w < 0]
            print(
                f"[model] Pure-Static Inkling2Mini {margs.layers}L(loop={margs.loop_start}..{margs.loop_end}x{margs.loop_num_passes}) "
                f"x {margs.hidden}D (inter={margs.inter}) V={V} total={n_params / 1e6:.2f}M "
                f"non_emb={pcounts['non_embed_params'] / 1e6:.2f}M logical={pcounts['logical_non_embed_activations'] / 1e6:.2f}M "
                f"full@{full_layers} attn_res_blk={margs.n_layers_per_attn_res_block} "
                f"fourier_rel={margs.fourier_rel_near}/{margs.fourier_rel_freqs} "
                f"msar12={bool(margs.use_boundary_msar)} canond={bool(margs.use_canon_d)} "
                f"softcap={margs.logit_softcap_mode} wsd={margs.wsd_decay:.2f} "
                f"indep_head={bool(margs.indep_head)} dense_ve={margs.dense_ve_mode} sublayer_scale={bool(margs.sublayer_scale)}",
                flush=True,
            )

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            momentum=0.95, beta1=0.90, beta2=0.98, muon_beta2=0.95,
            horizon_b2=bool(margs.horizon_b2),
            eps=1e-20, max_grad_norm=1.0, mom_warm_steps=150,
            emb_wd=float(margs.emb_wd),
            hydra_wd=float(margs.hydra_wd),
            cooldown_b2=float(margs.cooldown_b2),
            cooldown_muon_b2=float(margs.cooldown_muon_b2),
            head_row_eq=float(margs.head_row_eq),
        )
        if emb_is_owner_4v is not None or head_is_owner_4v is not None:
            opt.set_surface_owner_masks(emb_is_owner_4v, head_is_owner_4v)
        opt.sync_fp32_to_model()

        # Auxiliary Sync-Free ToolCall MTP-{2,3}
        use_mtp = (margs.mtp2_weight > 0.0) or (margs.mtp3_weight > 0.0)
        mtp_mod = None
        mtp_params = []
        mtp_flat_buf = None
        mtp_flat_views = []
        mtp_opt = None
        if use_mtp:
            mtp_mod = DU.ToolCallMTPAdapter(margs.hidden, eps=1e-6).to(device)
            mtp_mod.init_weights(margs.seed + 777)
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
        base_scale = math.sqrt(512.0 / float(margs.hidden)) * float(margs.lr_mult)
        peak_lr = 0.02 * base_scale
        adam_lr_ratio = float(margs.adam_lr_ratio)

        ce_chunk = int(margs.ce_chunk)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk, vocab=V, hidden=margs.hidden, device=device, world=world, alloc_wgrad=True
        )
        if device.type == "cuda" and rank == 0:
            ok_ce = CK.verify_dense_bf16_ce(V, margs.hidden, device, softcap_mode=str(margs.logit_softcap_mode))
            print(f"[ce_verify] softcap={margs.logit_softcap_mode} ok={ok_ce}", flush=True)
            if not ok_ce:
                raise RuntimeError(f"FusedDenseBF16CE self-test failed for softcap_mode={margs.logit_softcap_mode}")
        mtp_cap = int(margs.mtp_cap)
        mtp_ws = (
            CK.DenseBF16CEWorkspace(
                chunk=max(256, mtp_cap), vocab=V, hidden=margs.hidden, device=device, world=1, alloc_wgrad=False
            )
            if use_mtp
            else None
        )
        mtp_zero_amask = torch.zeros(max(1, mtp_cap), dtype=torch.float32, device=device)

        # 20-category loss weight LUTs (`0..9` = native /data/train, `10..19` = ExtraRoleGate /data/train/extra/)
        eg_on = bool(margs.extra_role_gate)
        eg_args = float(margs.extra_args_scale) if eg_on else 1.0
        eg_src = float(margs.extra_src_scale) if eg_on else 1.0
        eg_sty = float(margs.extra_style_scale) if eg_on else 1.0
        eg_ctx = float(margs.extra_ctx_scale) if eg_on else 1.0
        eg_sys = float(margs.extra_sys_scale) if eg_on else 1.0
        w_dup = margs.w_tool * margs.w_dup_resp_mult
        w_dead_lut = torch.tensor(
            [
                margs.w_tool, 0.0, 0.0, margs.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup,
                margs.w_tool * eg_ctx, 0.0, 0.0, margs.w_think * eg_sty, 0.0, 0.0, 0.0, 0.0, 0.0, w_dup * eg_ctx,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, 0.0, margs.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, margs.w_user * eg_ctx, 0.0, w_reply * eg_sty, w_tc_shell * eg_sty, 0.0, 0.0, 0.0, 0.0,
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
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, margs.w_copy_src, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, margs.w_copy_src * eg_src, 0.0,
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
        has_conj_vocab = (n_conj_pairs > 0) and (margs.beta_conj_max > 0.0)
        _conj10 = (
            [True, False, True, True, False, False, False, False, True, False]
            if bool(margs.ctx_homo_conj)
            else [True, False, True, True, False, False, True, True, True, False]
        )
        conj_cat_lut = torch.tensor(_conj10 + _conj10, dtype=torch.bool, device=device)

        pb_lens_gpu = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
        args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)

        # ------------------------------------------------------------------ 6. Two-Phase Curriculum Loaders
        force_one = (margs.sampler_mode == "sr37")
        resampler_main = DU.GoldenEpochResampler(
            p_inc_main, repo_ids_main, holdout_set, seed=margs.seed, force_one_per_repo=force_one
        )
        resampler_cool = DU.GoldenEpochResampler(
            p_inc_cool, repo_ids_cool, holdout_set, seed=margs.seed + 50000, force_one_per_repo=force_one
        )
        epoch_cache_main = {}
        epoch_cache_cool = {}
        arg_cs_block = shared_arg_cs_block
        arg_cs = shared_arg_cs

        def pack_main(T_req: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, T_req, shard_of, eff_shards, resampler_main, sess_hashes,
                one_win_per_sess=bool(margs.main_one_win),
                ctx_warmup=margs.ctx_warmup,
                epoch=ep,
                layer_windows=layer_windows,
                window_jitter=bool(margs.main_window_jitter),
                arg_cs=arg_cs,
                arg_cs_block=arg_cs_block,
                argdense_k=int(margs.main_argdense_k),
                win_sample_mode=str(margs.win_sample_mode),
                win_prop_alpha=float(margs.win_prop_alpha),
            )

        def pack_cool(T_req: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
                one_win_per_sess=bool(margs.cool_one_win),
                ctx_warmup=margs.ctx_warmup,
                epoch=ep,
                layer_windows=layer_windows,
                window_jitter=False,
                arg_cs=arg_cs,
                arg_cs_block=arg_cs_block,
                argdense_k=int(margs.cool_argdense_k),
                win_sample_mode=str(margs.win_sample_mode),
                win_prop_alpha=float(margs.win_prop_alpha),
            )

        base_B = max(world, int(margs.batch))
        base_T = int(margs.seq_len)
        s3_gacc = max(1, int(margs.stage3_grad_accum)) if bool(margs.stage3_double) else 1
        if bool(margs.prog_3stage) and base_T >= 8192:
            if bool(margs.stage3_double):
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
            stages = [(base_T, base_B, max(1, int(margs.stage3_grad_accum)) if bool(margs.stage3_double) and not bool(margs.prog_3stage) else 1, float(max(1, int(margs.stage3_grad_accum))) if bool(margs.stage3_double) and not bool(margs.prog_3stage) else 1.0)]

        cur_stage = 0
        in_cool_phase = False
        cur_T, cur_B, cur_grad_accum, cur_batch_mult = stages[cur_stage]

        def make_loader(T_req, B_req, cool: bool, start_ep=0, start_frac=0.0):
            use_extra = extra_mgr if (extra_mgr is not None and (not cool or margs.extra_cool_p_a > 0.0)) else None
            return DU.StageLoader(
                toks, cats_mmap, T_req, B_req, rank, world,
                data_seed=margs.seed + (9000 if cool else 0),
                bos_id=bos_id, eos_id=eos_id,
                work_match_block=margs.work_match_block,
                epoch_cache=epoch_cache_cool if cool else epoch_cache_main,
                pack_fn=pack_cool if cool else pack_main,
                start_ep=start_ep, start_frac=start_frac, autostart=True,
                extra_mgr=use_extra,
                canon_lut=tagger.canon_lut,
            )

        loader = make_loader(cur_T, cur_B, cool=False)
        head_works = []
        est_toks_per_ep_main = max(
            1,
            int(round(float(np.sum(p_inc_main.astype(np.float64) * (offs[:, 1] - offs[:, 0]))))),
        )

        anneal_min_dead = 1.0 if anneal_min >= 0.999 else max(0.25, float(anneal_min))
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        def compute_aux_schedules(t_frac: float, af_cur: float, pass_est: float):
            if t_frac <= margs.anneal_start:
                af_dead, af_src = 1.0, 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - margs.anneal_start) / max(1e-6, 1.0 - margs.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
            p_cal = 0.0 if bool(margs.asym_keep_cd) else min(1.0, max(0.0, (t_frac - 0.72) / 0.20))
            w6_cur = (1.0 - p_cal) * margs.w_args_synth + p_cal * margs.w_args
            w7_cur = (1.0 - p_cal) * margs.w_args_copy + p_cal * margs.w_args
            w_sys_cur = float(margs.w_sys_pass2) if (bool(margs.ibd_mask) and pass_est >= 1.0) else float(margs.w_sys)
            stg12_scale = max(0.0, 1.0 - max(0.0, (t_frac - 0.65) / 0.25))
            beta_conj_cur = (margs.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (margs.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (margs.mtp3_weight * stg12_scale) if use_mtp else 0.0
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
            reg_sc = _reg_decay_scale(t_frac_cur, margs.reg_anneal_start, margs.reg_anneal_end)
            nef_cur = float(margs.neftune_eta) * reg_sc
            tdrop_cur = float(margs.noncopy_tok_drop) * reg_sc
            edrop_cur = float(margs.emb_drop) * reg_sc
            hdrop_cur = float(margs.head_drop) * reg_sc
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
                        if bool(margs.unbiased_mtp):
                            _, idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand), k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                        else:
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum_acc = w2_sum_acc + w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                        k3 = min(mtp_cap, N_loc - 2)
                        if bool(margs.unbiased_mtp):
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

            bias_bf16 = (
                model.head_bias.detach().to(opt.head_act.dtype).contiguous()
                if model.head_bias is not None
                else None
            )
            bias_fp32 = (
                model.head_bias.detach().float().contiguous()
                if model.head_bias is not None
                else None
            )
            softcap_mode_cur = str(margs.logit_softcap_mode)
            gb_fp32 = opt.head_bias_grad_buf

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
                    conj_tgt, beta_conj_cur, True, float(margs.z_loss_coeff), None, head_surf_owners,
                    inv_micro, (m_i > 0), (m_i == n_micro - 1),
                    bias_bf16, gb_fp32, float(margs.ls_nonargs),
                    softcap_mode_cur, bias_fp32,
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
                            bias_bf16, None, 0.0,
                            softcap_mode_cur, bias_fp32,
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
                            bias_bf16, None, 0.0,
                            softcap_mode_cur, bias_fp32,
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

            base_nloc = max(4, (max(world, int(margs.batch)) // max(1, world)) * int(margs.seq_len))
            # Warm Stage-0 microbatch if its `N_loc` differs from `base_nloc`
            if int(first_micro_batches[0][0].numel()) != base_nloc:
                model.loop_ckpt_mode = init_ckpt_mode
                run_step([first_micro_batches[0]], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()

            # Collective-safe preflight VRAM probe at true `base_nloc` (`32,768` tok/GPU across all stages when `stage3_grad_accum=2`)
            probe_b32 = _make_probe_batch(base_nloc, int(margs.seq_len))
            if margs.loop_ckpt == "auto" and base_nloc <= 32768:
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
                        if peak_gib > 70.0:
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
                    sp_ok = 1
                    sp_peak = 0.0
                    model.loop_ckpt_mode = "split"
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    try:
                        run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                            sp_peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                            if sp_peak > 70.0:
                                sp_ok = 0
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and device.type == "cuda":
                            sp_ok = 0
                            opt.zero_grads()
                            torch.cuda.empty_cache()
                        else:
                            raise
                    sp_t = torch.tensor([float(1 - sp_ok), sp_peak], dtype=torch.float32, device=device)
                    if use_ddp and world > 1:
                        dist.all_reduce(sp_t, op=dist.ReduceOp.MAX)
                    if sp_t[0].item() < 0.5:
                        fast_32k_mode = "split"
                        if rank == 0:
                            print(f"[ckpt_probe] N_loc={base_nloc} Group-D 'split' loop ckpt fits cleanly: max_peak={sp_t[1].item():.2f} GiB (none peak={probe_t[1].item():.2f} GiB)", flush=True)
                    else:
                        fast_32k_mode = "full"
                        model.loop_ckpt_mode = "full"
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        if rank == 0:
                            print(f"[ckpt_probe] N_loc={base_nloc} falling back to 'full' loop ckpt (split peak={sp_t[1].item():.2f} GiB)", flush=True)
            else:
                model.loop_ckpt_mode = fast_32k_mode
                run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            del probe_b32

            # Collective-safe preflight VRAM probe & warmup if any stage has `N_loc > base_nloc` (e.g. `stage3_grad_accum=1`)
            max_stage_nloc = max((b_s * t_s // max(1, world)) for t_s, b_s, _, _ in stages)
            if max_stage_nloc > base_nloc:
                probe_b64 = _make_probe_batch(max_stage_nloc, int(margs.seq_len))
                s3_none_ok = False
                if margs.loop_ckpt == "auto" and int(margs.loop_num_passes) <= 1 and fast_32k_mode == "none":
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

        # ------------------------------------------------------------------ 8. Clocked Training Loop (Per-Member Sub-Budget)
        if margs.max_steps == 0 and member_wall_deadline > 0.0:
            wall_after_warm = time.perf_counter() - t_wall0
            ww_t = torch.tensor([wall_after_warm], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(ww_t, src=0)
            wall_after_warm = float(ww_t.item())
            # Subtract this member's unclocked compile warmup + ~20s for mid-run gap evals so WSD cools cleanly to t_frac=1.000
            budget_s = max(30.0, min(float(member_budget_s), member_wall_deadline - wall_after_warm - 20.0))
        else:
            budget_s = float(member_budget_s)
        c0_t = torch.tensor([float(clock.total()) if rank == 0 else 0.0], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(c0_t, src=0)
        clock_start_m = float(c0_t.item())
        if rank == 0:
            print(
                f"[member {m_idx}:{spec['name']}] clock_start={clock_start_m:.1f}s member_budget={budget_s:.1f}s "
                f"wall_now={time.perf_counter() - t_wall0:.1f}s wall_deadline={member_wall_deadline:.1f}s "
                f"loop_ckpt_32k={fast_32k_mode}",
                flush=True,
            )

        gap_eval_fracs = sorted(float(x) for x in margs.gap_eval_fracs.split(",") if x.strip())
        next_gap_idx = 0
        gap_curve = []

        step = 0
        stage_steps = 0
        total_tokens = 0
        cool_pure_train_tokens = 0
        elapsed_s = 0.0
        avg_dt = 0.35 if int(margs.loop_num_passes) <= 1 else 0.45
        last_sync_step = 0
        last_sync_tot = 0.0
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

            # Ensure loop checkpointing mode matches per-GPU microbatch token count (`fast_32k_mode` for <=32K, `stage3_64k_mode` for >32K)
            model.loop_ckpt_mode = fast_32k_mode if ((cur_B * cur_T // max(1, world)) <= 32768) else stage3_64k_mode

            clock.start()

            if margs.max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, margs.max_steps))
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

            lr_cur, af_cur, mom_cd_cur, b2_cd_cur = DU.clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=margs.warmup_steps,
                wsd_decay=margs.wsd_decay,
                min_lr_frac=margs.min_lr_frac,
                anneal_start=margs.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(margs.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=margs.crit_batch_exp,
                sde_ramp_steps=margs.sde_ramp_steps,
                decay_shape=margs.decay_shape,
            )
            adam_lr_cur = lr_cur * adam_lr_ratio
            if extra_mgr is not None:
                extra_mgr.set_t_frac(t_frac_sched)
                if in_cool_phase and margs.extra_cool_p_a <= 0.0:
                    cool_pure_train_tokens += cur_B * cur_T * cur_grad_accum
                tr_toks_est = float(extra_mgr.toks_train * world + cool_pure_train_tokens)
                pass_est = tr_toks_est / float(est_toks_per_ep_main)
            else:
                pass_est = float(total_tokens) / float(est_toks_per_ep_main)

            loss_v = run_step(
                micro_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur,
                t_frac_sched, cur_batch_mult, pass_est,
            )

            if bool(margs.use_swa) and (not bema_anchored) and t_frac_sched >= margs.swa_mid_start:
                opt.capture_bema_anchor()
                bema_anchored = True
                if rank == 0:
                    print(f"[bema] captured anchor at step={step} tf={t_frac_sched:.3f}", flush=True)

            if bool(margs.use_swa) and (step % max(1, int(margs.swa_every)) == 0):
                if t_frac_sched >= margs.swa_wide_start:
                    opt.update_swa("wide")
                if t_frac_sched >= margs.swa_mid_start:
                    opt.update_swa("mid")
                if t_frac_sched >= margs.swa_tight_start:
                    opt.update_swa("tight")
            if bool(margs.pema_enable) and lr_cur > 0.0 and (step % max(1, int(margs.pema_every)) == 0):
                if t_frac_sched >= float(margs.pema_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(margs.pema_gamma),
                        bank="pema",
                        t_origin=float(margs.pema_start),
                    )
                if t_frac_sched >= float(margs.pema2_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(margs.pema2_gamma),
                        bank="pema2",
                        t_origin=float(margs.pema2_start),
                    )
                if t_frac_sched >= float(margs.pema3_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(margs.pema3_gamma),
                        bank="pema3",
                        t_origin=float(margs.pema3_start),
                    )

            go = clock.stop()

            need_sync = (step <= 5) or (step % 10 == 0) or (margs.max_steps > 0 and step >= margs.max_steps)
            if need_sync:
                if rank == 0:
                    ctrl_t[0] = max(0.0, float(clock.total()) - clock_start_m)
                if use_ddp and world > 1:
                    dist.broadcast(ctrl_t, src=0)
                elapsed_s = float(ctrl_t.item())
                if step > last_sync_step:
                    dt_win = (elapsed_s - last_sync_tot) / float(step - last_sync_step)
                    if dt_win > 0.0:
                        avg_dt = 0.6 * avg_dt + 0.4 * dt_win
                last_sync_step = step
                last_sync_tot = elapsed_s

            t_frac_now = (
                float(step) / float(max(1, margs.max_steps))
                if margs.max_steps > 0
                else min(1.0, elapsed_s / max(1.0, budget_s))
            )

            # Stage progression (T/4 -> T/2 -> T) with Stage-3 OOM-safe guard
            want_stage = cur_stage
            if len(stages) == 3:
                if t_frac_now >= margs.stage2_end:
                    want_stage = 2
                elif t_frac_now >= margs.stage1_end:
                    want_stage = 1
            want_cool = bool(margs.two_phase_curr) and (t_frac_now >= margs.cool_phase_start) and (want_stage == len(stages) - 1)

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
                and (margs.max_steps == 0 or margs.max_steps >= 8)
            )
            if is_eq_step or is_frac_gap:
                target_f = gap_eval_fracs[next_gap_idx] if is_frac_gap else round(t_frac_now, 4)
                if is_frac_gap:
                    next_gap_idx += 1
                opt.sync_fp32_to_model()
                m_unseen = eval_static_docs_bpb(
                    model, unseen_val_docs, pb_lens_gpu, margs.seq_len, eos_id, device, rank, world, use_ddp
                )
                m_seen = (
                    eval_static_docs_bpb(
                        model, seen_train_docs, pb_lens_gpu, margs.seq_len, eos_id, device, rank, world, use_ddp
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

            if rank == 0 and (step == 1 or step % margs.log_every == 0 or step in (3349, 4959)):
                a_sum = float(args_stats_out[0].item())
                a_cnt = max(1e-6, float(args_stats_out[1].item()))
                tps = total_tokens / max(1e-3, time.perf_counter() - t_loop0)
                extra_tag = ""
                if extra_mgr is not None:
                    es = extra_mgr.stats()
                    extra_tag = f" mix={es['share_train']:.2f}/{es['share_a']:.2f}/{es['share_b']:.2f}(q={es['q_a']}/{es['q_b']})"
                print(
                    f"[m{m_idx} step {step:5d}] tf={t_frac_now:.3f} B={cur_B}x{cur_grad_accum} T={cur_T} cool={int(in_cool_phase)} "
                    f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                    f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M dt={avg_dt:.3f}s wall={elapsed_s:.1f}s",
                    flush=True,
                )

            stop_flag = False
            if margs.max_steps > 0:
                stop_flag = step >= margs.max_steps
            else:
                wall_hit = (member_wall_deadline > 0.0) and ((time.perf_counter() - t_wall0) >= member_wall_deadline)
                stop_flag = (not go) or (elapsed_s >= budget_s) or (rank == 0 and wall_hit)
            sf_t = torch.tensor([1 if stop_flag else 0], dtype=torch.int32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(sf_t, src=0)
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
        opt.sync_fp32_to_model()
        swa_results = {}
        best_name = "final"
        best_cfg = (None, False, 0.0)
        best_val_sel = float("inf")

        if len(val_sel_docs) > 0:
            cand_list = [("final", None, False, 0.0)]
            if bool(margs.use_swa) or bool(margs.pema_enable):
                if bool(margs.pema_enable) and opt.swa_count("pema") >= 2:
                    cand_list.append(("pema_sph", "pema", True, 0.0))
                    cand_list.append(("pema_85_fin_15_sph", [("pema", 0.85), (None, 0.15)], True, 0.0))
                if bool(margs.pema_enable) and opt.swa_count("pema2") >= 2:
                    cand_list.append(("pema2_sph", "pema2", True, 0.0))
                    cand_list.append(("pema2_85_fin_15_sph", [("pema2", 0.85), (None, 0.15)], True, 0.0))
                if bool(margs.pema_enable) and opt.swa_count("pema3") >= 2:
                    cand_list.append(("pema3_sph", "pema3", True, 0.0))
                    cand_list.append(("pema3_85_fin_15_sph", [("pema3", 0.85), (None, 0.15)], True, 0.0))
                    if opt.swa_count("pema") >= 2:
                        cand_list.append(("pema_50_pema3_50_sph", [("pema", 0.50), ("pema3", 0.50)], True, 0.0))
                if bool(margs.use_swa):
                    for bk in ("wide", "mid", "tight"):
                        if opt.swa_count(bk) >= 2:
                            cand_list.append((f"swa_{bk}_sph", bk, True, 0.0))
                    if opt.swa_count("wide") >= 2 and opt.swa_count("tight") >= 2:
                        cand_list.append(("tilt_25_60_15_sph", [("wide", 0.25), ("tight", 0.60), (None, 0.15)], True, 0.0))
                    if bool(margs.pema_enable) and opt.swa_count("pema") >= 2 and opt.swa_count("tight") >= 2:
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
                    model, val_sel_docs, pb_lens_gpu, margs.seq_len, eos_id, device, rank, world, use_ddp
                )
                swa_results[name] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}
                if rank == 0:
                    print(
                        f"[m{m_idx} swa_sel] {name:18s}: val_sel_args_bpb={res['args_bpb']:.5f} "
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
                print(f"[m{m_idx} swa_sel] WINNER={best_name} val_sel_args_bpb={best_val_sel:.5f}", flush=True)

        # Fold DualSurface bit-exactly before static temperature calibration & checkpoint save (`0.000s` eval overhead)
        model.fold_surface_weights_()

        best_tau = 1.0
        sc_active = str(getattr(model, "logit_softcap_mode", "none") or "none").lower().strip() != "none"
        best_alpha_b = 0.0 if sc_active else 1.0
        cal_mode = "none"
        temp_cal_val_bpb = float("nan")
        temp_cal_base_bpb = float("nan")
        if len(val_sel_docs) > 0:
            best_tau, best_alpha_b, temp_cal_val_bpb, temp_cal_base_bpb, cal_mode = calibrate_static_temp_val_sel(
                model, val_sel_docs, pb_lens_gpu, margs.seq_len, eos_id, device, rank, world, use_ddp,
                decoupled_prior=bool(margs.cal_decoupled_prior),
            )
            if sc_active:
                # NEVER fold pre-softcap weights; apply post_inv_tau + post_bias_delta AFTER softcap!
                model.set_post_cal_(1.0 / float(best_tau), float(best_alpha_b))
                model_cfg["post_inv_tau"] = float(model.c["post_inv_tau"])
                model_cfg["post_bias_delta"] = float(model.c["post_bias_delta"])
                fold_desc = f"post-softcap (post_inv_tau={1.0 / float(best_tau):.4f}, post_bias_delta={float(best_alpha_b):+.3f})"
            else:
                with torch.no_grad():
                    if best_tau != 1.0:
                        model.lm_head.weight.mul_(1.0 / best_tau)
                    if model.head_bias is not None and best_alpha_b != 1.0:
                        model.head_bias.mul_(best_alpha_b)
                fold_desc = f"folded into lm_head/head_bias (tau_W*={best_tau:.3f}, alpha_b*={best_alpha_b:.3f})"
            if rank == 0:
                print(
                    f"[m{m_idx} temp_cal] mode={cal_mode} {fold_desc} | "
                    f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                    f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f})",
                    flush=True,
                )

        id_inv_tau_meta = {"accepted": False, "reason": "disabled"}
        if str(margs.id_inv_tau_mode) == "post_logit" and model.id_inv_tau is not None:
            id_cal_docs = val_sel_docs + aux_cal_docs
            if len(id_cal_docs) > 0:
                s_vec, id_inv_tau_meta = fit_and_select_post_id_inv_tau(
                    model, id_cal_docs, pb_lens_gpu, margs.seq_len, eos_id, device, rank, world, use_ddp,
                )
                if id_inv_tau_meta.get("accepted", False):
                    model.set_id_inv_tau_(s_vec)
                if rank == 0:
                    print(f"[m{m_idx} id_inv_tau] {id_inv_tau_meta}", flush=True)

        final_unseen = {}
        final_seen = {}
        final_gap = float("nan")
        if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
            final_unseen = eval_static_docs_bpb(
                model, unseen_val_docs, pb_lens_gpu, margs.seq_len, eos_id, device, rank, world, use_ddp
            )
            final_seen = eval_static_docs_bpb(
                model, seen_train_docs, pb_lens_gpu, margs.seq_len, eos_id, device, rank, world, use_ddp
            )
            final_gap = final_unseen["args_bpb"] - final_seen["args_bpb"]
            if rank == 0:
                print(
                    f"[m{m_idx} final_gap] winner={best_name} tau={best_tau:.3f} id_tau={id_inv_tau_meta.get('accepted', False)} | "
                    f"seen={final_seen['args_bpb']:.5f} unseen={final_unseen['args_bpb']:.5f} gap={final_gap:+.5f} "
                    f"(unseen_synth={final_unseen['synth_bpb']:.5f} unseen_copy={final_unseen['copy_bpb']:.5f})",
                    flush=True,
                )
        if swa_clocked:
            clock.stop()

        # ------------------------------------------------------------------ 10. Save Pure-Static Checkpoint
        if use_ddp:
            dist.barrier()

        def _save_final_ckpt():
            os.makedirs(margs.out, exist_ok=True)
            t_tot = max(0.0, float(clock.total()) - clock_start_m)
            cfg_out = {
                "model": model_cfg,
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
                "winner_swa": best_name,
                "static_temp_folded": float(best_tau),
                "static_bias_scale_folded": float(best_alpha_b),
                "static_cal_mode": cal_mode,
                "id_inv_tau_meta": id_inv_tau_meta,
            }
            with open(os.path.join(margs.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            torch.save(model.state_dict(), os.path.join(margs.out, "model.pt"))

            meta_out = {
                "steps": step,
                "total_tokens": int(total_tokens),
                "passes_main_est": round(float(total_tokens) / float(est_toks_per_ep_main), 3),
                "clock_total_s": round(t_tot, 2),
                "wall_total_s": round(time.perf_counter() - t_wall0, 2),
                "n_params": int(n_params),
                "param_counts": pcounts,
                "holdout_repo_overlap": int(repo_overlap),
                "winner_swa": best_name,
                "static_temp_folded": float(best_tau),
                "static_bias_scale_folded": float(best_alpha_b),
                "static_cal_mode": cal_mode,
                "id_inv_tau_meta": id_inv_tau_meta,
                "val_sel_results": swa_results,
                "final_seen": final_seen,
                "final_unseen": final_unseen,
                "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
                "gap_curve": gap_curve,
                "extra_stats": extra_stats,
                "args": vars(args),
            }
            with open(os.path.join(margs.out, "train_meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta_out, f, indent=2)
            print(
                f"[m{m_idx} done] saved {spec['name']} to {margs.out} | steps={step} "
                f"toks={total_tokens:,} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
                flush=True,
            )
            return True

        _rank0_call_and_bcast(_save_final_ckpt, rank, use_ddp, label="save_final_ckpt")
        ckpt_rel = os.path.join(spec["subdir"], "model.pt") if spec["subdir"] else "model.pt"
        val_bpb_out = float(temp_cal_val_bpb) if math.isfinite(temp_cal_val_bpb) else float(best_val_sel)
        if id_inv_tau_meta.get("accepted", False) and isinstance(id_inv_tau_meta.get("oof_bpb"), (int, float)):
            val_bpb_out = float(id_inv_tau_meta["oof_bpb"])
        return {
            "name": spec["name"],
            "subdir": spec["subdir"],
            "checkpoint": ckpt_rel,
            "model": model_cfg,
            "steps": int(step),
            "total_tokens": int(total_tokens),
            "n_params": int(n_params),
            "winner_swa": best_name,
            "val_cal_bpb": val_bpb_out,
            "final_unseen": final_unseen,
            "final_seen": final_seen,
            "id_inv_tau_meta": id_inv_tau_meta,
            "clock_done": bool(clock.init().done),
        }

    # ------------------------------------------------------------------ 11. Sequential K-Member Execution + Ensemble Calibration
    saved_members = []
    for m_idx, spec in enumerate(member_specs):
        margs = _apply_member_spec(args, spec)
        margs.out = os.path.join(args.out, spec["subdir"]) if spec["subdir"] else args.out
        if args.max_steps > 0:
            member_budget_s = 3600.0
            member_wall_deadline = 0.0
        else:
            wall_now = time.perf_counter() - t_wall0
            wn_t = torch.tensor([wall_now], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(wn_t, src=0)
            wall_now = float(wn_t.item())
            if math.isfinite(raw_budget_s) and raw_budget_s > 0.0:
                eff_cap_wall = min(raw_budget_s - 400.0, float(args.target_train_wall)) if args.target_train_wall > 0.0 else (raw_budget_s - 400.0)
            else:
                eff_cap_wall = float(args.target_train_wall) if args.target_train_wall > 0.0 else 3600.0
            rem_members = K_members - m_idx
            rem_train_pool = max(
                30.0 * rem_members,
                eff_cap_wall - wall_now - ens_cal_res - post_res_each * rem_members,
            )
            rem_share_sum = max(1e-6, sum(float(s["wall_share"]) for s in member_specs[m_idx:]))
            member_budget_s = max(30.0, rem_train_pool * (float(spec["wall_share"]) / rem_share_sum))
            member_wall_deadline = wall_now + member_budget_s

        m_res = _train_member(m_idx, spec, margs, member_budget_s, member_wall_deadline)
        saved_members.append(m_res)

        # Inter-member VRAM + Fourier/Bounds + Dynamo cache cleanup before next heterogeneous topology
        try:
            import inkling_attn_fourier as _iaf
            if hasattr(_iaf, "_FourierSplitBandAttn") and hasattr(_iaf._FourierSplitBandAttn, "_DLOG_BUF"):
                _iaf._FourierSplitBandAttn._DLOG_BUF.clear()
        except Exception:
            pass
        try:
            import inkling_attn_fused as _ia_f
            if hasattr(_ia_f, "_BOUNDS_CACHE"):
                _ia_f._BOUNDS_CACHE.clear()
        except Exception:
            pass
        gc.collect()
        if device.type == "cuda":
            if bool(args.compile) and hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
                if m_idx + 1 < K_members:
                    M.compile_blocks()
                    OZ.compile_optim_helpers()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()
        if m_res.get("clock_done", False) and (m_idx + 1 < K_members):
            if rank == 0:
                print(f"[ensemble] global clock exhausted after member {m_idx}; proceeding to ensemble calibration with K={len(saved_members)}", flush=True)
            break

    # Final Stage-11: Post-Training Hybrid Linear + PoE Calibration + Untouched Unseen Eval + Ensemble Save
    if len(saved_members) >= 2:
        t_ens0 = time.perf_counter()
        loaded_models = []
        for m_info in saved_members:
            ckpt_p = os.path.join(args.out, m_info["checkpoint"])
            with torch.device("meta"):
                mk = M.Inkling2Mini(m_info["model"], init_weights=False)
            sd = torch.load(ckpt_p, map_location=device, weights_only=True)
            mk.load_state_dict(sd, assign=True)
            mk.prepare_bf16_eval()
            mk.eval()
            mk.requires_grad_(False)
            loaded_models.append(mk)

        ens_cal_docs = val_sel_docs + aux_cal_docs
        ens_cal_idx = list(val_sel_idx) + list(aux_cal_idx)
        ens_cal_rids = [
            int(repo_ids_main[i_d]) if (repo_ids_main is not None and 0 <= i_d < len(repo_ids_main)) else -1
            for i_d in ens_cal_idx
        ]
        member_val_bpbs = [float(m_info["val_cal_bpb"]) for m_info in saved_members]
        sel_w, sel_beta, sel_tau, ens_cal_meta = calibrate_ensemble_hybrid_oof(
            loaded_models, member_val_bpbs, ens_cal_docs, pb_lens_gpu,
            args.seq_len, eos_id, device, rank, world, use_ddp, chunk=1024,
        )
        if rank == 0:
            print(f"[ens_cal] {ens_cal_meta}", flush=True)

        ens_id_inv_tau = None
        ens_s2_meta = {"accepted": False, "reason": "disabled"}
        if bool(args.ens_id_inv_tau) and len(ens_cal_docs) >= 2:
            ens_id_inv_tau, ens_s2_meta = fit_and_select_ens_id_inv_tau(
                loaded_models, sel_w, sel_beta, sel_tau,
                ens_cal_docs, ens_cal_rids, pb_lens_gpu,
                args.seq_len, eos_id, device, rank, world, use_ddp,
                chunk=1024, rcap=float(args.ens_id_rcap), prior_n=float(args.ens_id_prior_n),
            )
            if rank == 0:
                print(f"[ens_id_inv_tau] {ens_s2_meta}", flush=True)

        ens_unseen_pre = {}
        ens_unseen = {}
        if len(unseen_val_docs) > 0:
            if ens_id_inv_tau is not None:
                ens_unseen_pre = eval_ensemble_docs_bpb(
                    loaded_models, sel_w, sel_beta, sel_tau,
                    unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                    chunk=1024, ens_id_inv_tau=None,
                )
            ens_unseen = eval_ensemble_docs_bpb(
                loaded_models, sel_w, sel_beta, sel_tau,
                unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp,
                chunk=1024, ens_id_inv_tau=ens_id_inv_tau,
            )
            if rank == 0:
                solo_u = " ".join(
                    f"m{k}={m_info['final_unseen'].get('args_bpb', float('nan')):.5f}"
                    for k, m_info in enumerate(saved_members)
                )
                s2_tag = (
                    f" (pre_s2={ens_unseen_pre['args_bpb']:.5f}, delta_s2={ens_unseen['args_bpb'] - ens_unseen_pre['args_bpb']:+.5f})"
                    if ens_unseen_pre
                    else ""
                )
                print(
                    f"[ens_unseen] K={len(saved_members)} w={ens_cal_meta.get('weights')} "
                    f"beta_geo={sel_beta:.3f} tau_ens={sel_tau:.3f} ens_id_tau={ens_id_inv_tau is not None} | "
                    f"ens_unseen={ens_unseen['args_bpb']:.5f}{s2_tag} (synth={ens_unseen['synth_bpb']:.5f} copy={ens_unseen['copy_bpb']:.5f}) | "
                    f"members: {solo_u} | cal_wall={time.perf_counter() - t_ens0:.1f}s",
                    flush=True,
                )

        ens_id_inv_tau_cpu = ens_id_inv_tau.detach().cpu().to(torch.float32) if ens_id_inv_tau is not None else None
        del loaded_models, ens_id_inv_tau
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        def _save_ens_config():
            members_json = []
            for k, m_info in enumerate(saved_members):
                members_json.append({
                    "name": m_info["name"],
                    "checkpoint": m_info["checkpoint"],
                    "weight": float(sel_w[k]),
                    "model": m_info["model"],
                })
            ens_tau_file = None
            if ens_id_inv_tau_cpu is not None:
                ens_tau_file = "ens_id_inv_tau.pt"
                torch.save(ens_id_inv_tau_cpu, os.path.join(args.out, ens_tau_file))
            cfg_top = {
                "members": members_json,
                "beta_geo": float(sel_beta),
                "tau_ens": float(sel_tau),
                "ens_id_inv_tau_file": ens_tau_file,
                "context": int(args.seq_len),
                "test_time_adaptation": False,
                "pure_static": True,
                "ensemble_mode": str(args.ensemble_mode),
                "ens_cal_meta": ens_cal_meta,
                "ens_s2_meta": ens_s2_meta,
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_top, f, indent=2)
            meta_top = {
                "ensemble_mode": str(args.ensemble_mode),
                "K": len(saved_members),
                "weights": [float(w) for w in sel_w],
                "beta_geo": float(sel_beta),
                "tau_ens": float(sel_tau),
                "ens_id_inv_tau_file": ens_tau_file,
                "ens_cal_meta": ens_cal_meta,
                "ens_s2_meta": ens_s2_meta,
                "ens_unseen_pre": ens_unseen_pre,
                "ens_unseen": ens_unseen,
                "members": [
                    {
                        "name": m["name"],
                        "checkpoint": m["checkpoint"],
                        "steps": m["steps"],
                        "total_tokens": m["total_tokens"],
                        "n_params": m["n_params"],
                        "winner_swa": m["winner_swa"],
                        "val_cal_bpb": m["val_cal_bpb"],
                        "final_unseen": m["final_unseen"],
                        "id_inv_tau_meta": m["id_inv_tau_meta"],
                    }
                    for m in saved_members
                ],
                "clock_total_s": round(float(clock.total()), 2),
                "wall_total_s": round(time.perf_counter() - t_wall0, 2),
                "args": vars(args),
            }
            with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta_top, f, indent=2)
            print(
                f"[done] saved K={len(saved_members)} pure-static ensemble config to {args.out} | "
                f"total_clock={float(clock.total()):.1f}s total_wall={time.perf_counter() - t_wall0:.1f}s",
                flush=True,
            )
            return True

        _rank0_call_and_bcast(_save_ens_config, rank, use_ddp, label="save_ens_config")
    elif len(saved_members) == 1 and saved_members[0]["subdir"]:
        # Single surviving member in a subdir (e.g., clock ran out during member 0): write top-level pointer config.json
        def _save_single_ptr():
            m0 = saved_members[0]
            cfg_top = {
                "members": [{
                    "name": m0["name"],
                    "checkpoint": m0["checkpoint"],
                    "weight": 1.0,
                    "model": m0["model"],
                }],
                "context": int(args.seq_len),
                "test_time_adaptation": False,
                "pure_static": True,
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_top, f, indent=2)
            return True
        _rank0_call_and_bcast(_save_single_ptr, rank, use_ddp, label="save_single_ptr")

    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and tmp_dir.startswith("/tmp"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
