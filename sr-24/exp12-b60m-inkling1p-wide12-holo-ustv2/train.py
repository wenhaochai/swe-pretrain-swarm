"""Group B Pure-Static `Wide-12L x D=1536` `Inkling 2 Mini` + `HoloDual` + `UST-v2` Super-Merge Flagship Trainer (`sr-24/exp12`).

Pure static neural causal LM (`test_time_adaptation=false`).
Strictly from scratch on `--data` (`/data/train` + `/data/train/extra`), strictly causal & stateless, zero copy/pointer add-ons.

Core stack:
  1. Trunk (`Wide-12L x D=1536, inter=4608, heads=24, kv_heads=4, hd=64` Unlooped `Inkling 2 Mini`):
     - `12` physical = `12` visits (`5:1` SWA-1024 / Full-32K with `BoundFull [L3, L9]`, `full_attn_offset=3`),
     - Zero-pad `HoloDual` (`4` `(1536,1536)` `holo_projs` -> `40 = 5x8` `NorMuonH` shard with `0` pad) + `<eos>`-isolated 4-horizon EMA (`inkling_holo_ema.py`),
     - Unbroken `BlockAttnRes` (`ar_reset_boundary=0`, `n_layers_per_attn_res_block=3`) + `SublayerScale(2.0, 0.5)` + `Smear`,
     - Orthonormal `DCT32` `Fourier-RelLag` SM90 FA3 (`inkling_attn_fused.py`) + forward-only `_LinearEdge` WGMMA projection packing + paired K/V `static_sconv` + score-time BF16 `Linear` precast (`prepare_cuda_eval`).
  2. Group B Data-v2.6 + Anti-Memorization Priors + Trajectory Averaging (`2/2`-seed verified):
     - `UST-v2` 13-subset genuine-`<think>` `/data/train/extra/` streaming (`extra_stream.py`) with Muennighoff pass-budgeted auto-scaling (`extra_pass_scale=1`),
     - `PropExact(alpha=0.15)` arg-density window sampling + `window_retag_c7=1` + `tmsars` (`tier_a=0.50, repo_alpha=0.25, res0_rel=0.12->0.10`),
     - Compile-away `DualSurface` + `CanonHydraNgramMemory(source)` + `RepoSqrt` `ArgsOnly-LSE0(mpt=8.0)` head bias,
     - Native-32K 2-stage progressive context (`16384x16 -> 32768x8` at `t=0.18`, `stage3_double=0`, `wsd_decay=0.78`) + Multi-Horizon `Sphere-SWA` / `PEMA` + static `1/tau*` fold (`_ws_dirty=True`).
"""
import os
import tempfile as _tempfile_early
import time as _time_early

_T0_PROCESS = _time_early.perf_counter()
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_jit_tmp = f"{_jit_root}/tmp"
_jit_triton = f"{_jit_root}/triton"
_jit_inductor = f"{_jit_root}/inductor"
_jit_ext = f"{_jit_root}/torch_ext"
for _d in (_jit_tmp, _jit_triton, _jit_inductor, _jit_ext):
    os.makedirs(_d, exist_ok=True)
os.environ["TMPDIR"] = _jit_tmp
_tempfile_early.tempdir = _jit_tmp
os.environ["TRITON_CACHE_DIR"] = _jit_triton
os.environ["TORCHINDUCTOR_CACHE_DIR"] = _jit_inductor
os.environ["TORCH_EXTENSIONS_DIR"] = _jit_ext
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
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
    # Pure-Static Unlooped `Wide-12L x D=1536` Inkling 2 Mini (`12` physical = `12` visits, `BoundFull [L3, L9]`, `24Q/4KV`)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--inter", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--swa_period", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--loop_ckpt", type=str, default="auto", choices=["auto", "split", "full", "none"])
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--mlp_down_radius_scale", type=float, default=1.0)
    ap.add_argument("--use_pack_gemm", type=int, default=1)
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--fast_adam_lr_scale", type=float, default=2.0)
    ap.add_argument("--head_bias_mode", type=str, default="fixed_lse0", choices=["none", "fixed_lse0", "learn_lse0"])
    ap.add_argument("--head_bias_repo_sqrt", type=int, default=1)
    ap.add_argument("--head_bias_mpt", type=float, default=8.0)
    ap.add_argument("--head_bias_alpha", type=float, default=0.5)
    ap.add_argument("--head_bias_mass", type=float, default=2.0)
    ap.add_argument("--head_bias_args_w", type=float, default=0.85)
    ap.add_argument("--use_fourier_attn", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--ngram_inject", type=str, default="source", choices=["none", "source"])
    ap.add_argument("--ngram_canon", type=int, default=1)
    ap.add_argument("--ngram_rows", type=int, default=16384)
    ap.add_argument("--ngram_dim", type=int, default=64)
    ap.add_argument("--ngram_heads", type=int, default=2)
    ap.add_argument("--ngram_drop", type=float, default=0.10)
    ap.add_argument("--hydra_wd", type=float, default=0.06)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=1)
    ap.add_argument("--use_pve6", type=int, default=0)
    ap.add_argument("--dense_ve_mode", type=str, default="b3_9", choices=["none", "b3", "b3_9", "all", "full"])
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--use_id_inv_tau", type=int, default=0)
    ap.add_argument("--id_tau_fit_docs", type=int, default=0)
    ap.add_argument("--id_tau_newton_steps", type=int, default=8)
    # Optimizer & Native-32K Linear WSD schedule (matching nanotb/447 D=1536 width scaling & Constant-32Kx8 Stage-2)
    ap.add_argument("--lr_mult", type=float, default=0.86)
    ap.add_argument("--adam_lr_ratio", type=float, default=0.40)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--prog_2stage_32k", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--decay_shape", type=str, default="linear", choices=["1-sqrt", "air", "linear", "cosine"])
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # DualSurface + Anti-Memorization Regularizers
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
    ap.add_argument("--neftune_eta", type=float, default=0.03)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--reg_anneal_start", type=float, default=0.50)
    ap.add_argument("--reg_anneal_end", type=float, default=0.70)
    # Group C: Two-Tier Streaming `/data/train/extra/` Pretrain -> Midtrain -> 100%-Target Cooldown
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_dir", type=str, default="", help="Defaults to <data>/extra if empty")
    ap.add_argument("--extra_a_subsets", type=str, default="auto")
    ap.add_argument("--extra_b_subsets", type=str, default="auto")
    ap.add_argument("--extra_p_a", type=float, default=0.30)
    ap.add_argument("--extra_p_b", type=float, default=0.24)
    ap.add_argument("--extra_pass_scale", type=int, default=1)
    ap.add_argument("--extra_mid_start", type=float, default=0.54)
    ap.add_argument("--extra_cool_start", type=float, default=0.76)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_task_dedup_cap", type=int, default=2)
    ap.add_argument("--extra_antiloop_trunc", type=int, default=1)
    ap.add_argument("--extra_dsir_weights", type=int, default=1)
    ap.add_argument("--extra_min_ust_cov", type=float, default=0.88)
    ap.add_argument("--extra_dsir_temp", type=float, default=2.0)
    ap.add_argument("--extra_argdense_k", type=int, default=3)
    ap.add_argument("--win_sample_mode", type=str, default="prop_exact", choices=["prop_exact", "argdense", "uniform"])
    ap.add_argument("--win_prop_alpha", type=float, default=0.15)
    ap.add_argument("--extra_auto_tier_rebalance", type=int, default=1)
    ap.add_argument("--extra_warmup_passes", type=float, default=0.50)
    ap.add_argument("--extra_r_trigger", type=float, default=0.0)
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
    # Two-Phase Anti-Memorization Data Curriculum + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--window_retag_c7", type=int, default=1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.76)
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
    ap.add_argument("--meta_timeout_s", type=float, default=300.0)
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
    ap.add_argument("--swa_tight_start", type=float, default=0.90)
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema2_start", type=float, default=0.78)
    ap.add_argument("--pema2_gamma", type=float, default=3.50)
    ap.add_argument("--pema3_start", type=float, default=0.86)
    ap.add_argument("--pema3_gamma", type=float, default=1.94)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--val_sel_docs", type=int, default=24)
    ap.add_argument("--unseen_val_docs", type=int, default=24)
    ap.add_argument("--seen_train_docs", type=int, default=16)
    ap.add_argument("--gap_eval_fracs", type=str, default="")
    ap.add_argument("--eval_eq_steps", type=int, default=0)
    ap.add_argument("--eval_seen_final", type=int, default=0)
    # Kernels & Wall-Clock Controller
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=3480.0)
    ap.add_argument("--post_reserve_s", type=float, default=26.0)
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
        if os.environ.get("MASTER_ADDR") in ("127.0.0.1", "localhost"):
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
            os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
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
    id_tau = None
    if model.id_inv_tau is not None and model.id_inv_tau_mode == "post_logit":
        t_buf = model.id_inv_tau.float()
        if bool(((t_buf - 1.0).abs().max() > 1e-7).item()):
            id_tau = t_buf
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
                    for c0 in range(0, tgt.shape[0], 4096):
                        c1 = min(tgt.shape[0], c0 + 4096)
                        logits_c = (h_pred[c0:c1] @ W.t()).float()
                        if hb is not None:
                            logits_c = logits_c + hb
                        if id_tau is not None:
                            logits_c = logits_c * id_tau.index_select(0, inp_prev[c0:c1]).unsqueeze(-1)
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
    """Single-pass OOS unseen-repo `<tool_args>` static temperature calibration + synth/copy BPB breakdown."""
    tau_grid = [0.88, 0.92, 0.95, 0.98, 1.00, 1.02, 1.04, 1.06, 1.09, 1.12, 1.16, 1.20, 1.25, 1.32, 1.40]
    n_t = len(tau_grid)
    was_train = model.training
    model.eval()
    model.mark_weights_dirty()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    hb_cal = model.head_bias.float() if model.head_bias is not None else None
    S = max(1, seq_len // 2)
    nll_grid = torch.zeros(n_t, dtype=torch.float64, device=device)
    synth_grid = torch.zeros(n_t, dtype=torch.float64, device=device)
    copy_grid = torch.zeros(n_t, dtype=torch.float64, device=device)
    tot_bytes = torch.zeros(3, dtype=torch.float64, device=device)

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
                cats_t = torch.from_numpy(w_cats).to(device=device, dtype=torch.long)
                cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
                with M.uncompiled_blocks():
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
                        cat_a = cat_all.index_select(0, idx_a)
                        bl_a = pb_lens_gpu.index_select(0, tgt_a).to(torch.float64)
                        m_syn_a = (cat_a == 6)
                        m_cpy_a = (cat_a == 7)
                        tot_bytes[0] += bl_a.sum()
                        tot_bytes[1] += bl_a[m_syn_a].sum()
                        tot_bytes[2] += bl_a[m_cpy_a].sum()
                        na = tgt_a.numel()
                        for c0 in range(0, na, 4096):
                            c1 = min(na, c0 + 4096)
                            lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                            if hb_cal is not None:
                                lg = lg + hb_cal
                            tc = tgt_a[c0:c1]
                            ms_c = m_syn_a[c0:c1]
                            mc_c = m_cpy_a[c0:c1]
                            for ti, tau in enumerate(tau_grid):
                                ce_v = F.cross_entropy(lg * (1.0 / tau), tc, reduction="none").to(torch.float64)
                                nll_grid[ti] += ce_v.sum()
                                synth_grid[ti] += ce_v[ms_c].sum()
                                copy_grid[ti] += ce_v[mc_c].sum()
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(synth_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(copy_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    tb = float(tot_bytes[0].item())
    tb_syn = float(tot_bytes[1].item())
    tb_cpy = float(tot_bytes[2].item())
    if tb <= 0.0:
        return 1.0, float("nan"), float("nan"), {}
    inv_ln2 = 1.0 / math.log(2.0)
    bpbs = [float(x) * inv_ln2 / tb for x in nll_grid.cpu().tolist()]
    syn_l = synth_grid.cpu().tolist()
    cpy_l = copy_grid.cpu().tolist()
    idx_1 = tau_grid.index(1.00)
    bpb_1 = bpbs[idx_1]
    best_i = int(np.argmin(bpbs))
    sel_i = best_i if bpbs[best_i] < bpb_1 - 1e-5 else idx_1
    oos_metrics = {
        "args_bpb": float(bpbs[sel_i]),
        "args_bpb_tau1": float(bpb_1),
        "synth_bpb": (float(syn_l[sel_i]) * inv_ln2 / tb_syn) if tb_syn > 0.0 else float("nan"),
        "copy_bpb": (float(cpy_l[sel_i]) * inv_ln2 / tb_cpy) if tb_cpy > 0.0 else float("nan"),
        "args_bytes": int(round(tb)),
        "synth_bytes": int(round(tb_syn)),
        "copy_bytes": int(round(tb_cpy)),
    }
    return float(tau_grid[sel_i]), float(bpbs[sel_i]), float(bpb_1), oos_metrics


@torch.no_grad()
def fit_and_select_post_id_inv_tau(
    model: M.Inkling2Mini,
    fit_docs,
    cal_docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    base_tau: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    m0_grid=(24.0, 48.0, 96.0, 192.0),
    len_m0_grid=(32.0, 64.0, 128.0),
    grp_m0: float = 256.0,
    n_newton: int = 8,
    max_fit_toks_per_rank: int = 65536,
):
    """Single-backbone-pass separable strictly convex Newton solver for post-logit `id_inv_tau[ids[t]]`
    (`sr-03` #709459b + `sr-52` #00a02c5/#61c06b6 two-level piece-length hierarchical backoff prior),
    jointly evaluating flat shrinkage toward `g0 = 1 / base_tau`, 5-bucket byte-length group calibration
    (`0, 1, 2, 3-4, 5+` bytes), and per-ID shrinkage toward its length-group prior (so unseen/rare IDs
    inherit calibrated group scales), gated by split-half (`even/odd/full`) OOS improvement."""
    if model.id_inv_tau is None or model.id_inv_tau_mode != "post_logit":
        return False, None, {}
    was_train = model.training
    model.eval()
    model.mark_weights_dirty()
    w_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W = model.effective_lm_head_weight(w_dt).contiguous()
    hb = model.head_bias.float() if model.head_bias is not None else None
    V = int(W.shape[0])
    D = int(W.shape[1])
    S = max(1, seq_len // 2)

    def _extract_args_rows(docs_list, max_rows: int = 0):
        h_chunks, inp_chunks, tgt_chunks, cat_chunks, par_chunks = [], [], [], [], []
        tot_r = 0
        for d_i in range(rank, len(docs_list), max(1, world)):
            if max_rows > 0 and tot_r >= max_rows:
                break
            d_toks, d_cats = docs_list[d_i]
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            is_odd = bool(d_i & 1)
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
                    with M.uncompiled_blocks():
                        h = model.hidden(ids_t, cu, max(1, mx))
                    lo_pos = max(1, prev - start)
                    if lo_pos < T_w:
                        tgt_all = ids_t[lo_pos:T_w]
                        cat_all = cats_t[lo_pos:T_w]
                        inp_prev = ids_t[lo_pos - 1 : T_w - 1]
                        valid_m = (inp_prev != eos_id) & (tgt_all != eos_id)
                        idx_a = torch.nonzero(valid_m & ((cat_all == 6) | (cat_all == 7)), as_tuple=False).squeeze(-1)
                        if idx_a.numel() > 0:
                            if max_rows > 0 and tot_r + idx_a.numel() > max_rows:
                                idx_a = idx_a[: max_rows - tot_r]
                            h_chunks.append(h[lo_pos - 1 : T_w - 1].index_select(0, idx_a).to(w_dt))
                            inp_chunks.append(inp_prev.index_select(0, idx_a))
                            tgt_chunks.append(tgt_all.index_select(0, idx_a))
                            cat_chunks.append(cat_all.index_select(0, idx_a))
                            par_chunks.append(torch.full((idx_a.numel(),), is_odd, dtype=torch.bool, device=device))
                            tot_r += int(idx_a.numel())
                            if max_rows > 0 and tot_r >= max_rows:
                                break
                prev = end
                if end >= L_doc:
                    break
                start += S
        if not h_chunks:
            return (
                torch.empty((0, D), dtype=w_dt, device=device),
                torch.empty((0,), dtype=torch.long, device=device),
                torch.empty((0,), dtype=torch.long, device=device),
                torch.empty((0,), dtype=torch.long, device=device),
                torch.empty((0,), dtype=torch.bool, device=device),
            )
        return (
            torch.cat(h_chunks, dim=0),
            torch.cat(inp_chunks, dim=0),
            torch.cat(tgt_chunks, dim=0),
            torch.cat(cat_chunks, dim=0),
            torch.cat(par_chunks, dim=0),
        )

    h_fit, inp_fit, tgt_fit, _, _ = _extract_args_rows(fit_docs, max_rows=max_fit_toks_per_rank)
    h_cal, inp_cal, tgt_cal, cat_cal, par_cal = _extract_args_rows(cal_docs, max_rows=0)

    cnt_t = torch.tensor([h_fit.shape[0], h_cal.shape[0]], dtype=torch.int64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
    fit_tot = int(cnt_t[0].item())
    cal_tot = int(cnt_t[1].item())
    if fit_tot < 64 or cal_tot < 32:
        if was_train:
            model.train()
        return False, None, {"fit_toks": fit_tot, "cal_toks": cal_tot}

    g0 = 1.0 / max(1e-4, float(base_tau))
    s_lo, s_hi = 0.50 * g0, 1.65 * g0
    K_flat = len(m0_grid)
    K_len = len(len_m0_grid)
    # Candidate rows in `s_mat`: [flat_0..K_flat-1, len_grp_only, len_0..K_len-1]
    cand_names = (
        [f"flat{int(m)}" for m in m0_grid]
        + ["len_grp"]
        + [f"len{int(m)}" for m in len_m0_grid]
    )
    K = len(cand_names)
    grp_idx = torch.bucketize(
        pb_lens_gpu[:V].to(dtype=torch.long, device=device),
        torch.tensor([1, 2, 3, 5], dtype=torch.long, device=device),
    )  # 5 byte-length buckets: 0, 1, 2, 3-4, 5+
    g_grp = torch.full((5,), g0, dtype=torch.float64, device=device)
    s_mat = torch.full((K, V), g0, dtype=torch.float64, device=device)
    m0_flat_t = torch.tensor(list(m0_grid), dtype=torch.float64, device=device).unsqueeze(1)
    m0_len_t = torch.tensor(list(len_m0_grid), dtype=torch.float64, device=device).unsqueeze(1)
    v_bar = None

    n_fit_loc = int(h_fit.shape[0])
    for _ in range(max(1, int(n_newton))):
        gh_pack = torch.zeros((2, K, V), dtype=torch.float64, device=device)
        gh_grp = torch.zeros((2, 5), dtype=torch.float64, device=device)
        for c0 in range(0, n_fit_loc, 2048):
            c1 = min(n_fit_loc, c0 + 2048)
            lg = (h_fit[c0:c1] @ W.t()).float()
            if hb is not None:
                lg = lg + hb
            z0 = lg - lg.max(dim=-1, keepdim=True).values
            ic = inp_fit[c0:c1]
            tc = tgt_fit[c0:c1]
            gic = grp_idx.index_select(0, ic)
            z0_tgt = z0.gather(1, tc.unsqueeze(1)).squeeze(1)
            # Update 5-bucket piece-length group accumulators (corresponds to row `K_flat`)
            sc_g = g_grp.index_select(0, gic).float()
            wg = torch.exp(z0 * sc_g.unsqueeze(-1))
            zg_sum = wg.sum(dim=-1)
            wzg = wg * z0
            mug = wzg.sum(dim=-1) / zg_sum
            varg = ((wzg * z0).sum(dim=-1) / zg_sum - mug.square()).clamp_min(0.0)
            gh_grp[0].scatter_add_(0, gic, (mug - z0_tgt).to(torch.float64))
            gh_grp[1].scatter_add_(0, gic, varg.to(torch.float64))
            for k_i in range(K):
                if k_i == K_flat:
                    continue
                sc = s_mat[k_i].index_select(0, ic).float()
                w = torch.exp(z0 * sc.unsqueeze(-1))
                z_sum = w.sum(dim=-1)
                wz = w * z0
                mu0 = wz.sum(dim=-1) / z_sum
                e2 = (wz * z0).sum(dim=-1) / z_sum
                var = (e2 - mu0.square()).clamp_min(0.0)
                gh_pack[0, k_i].scatter_add_(0, ic, (mu0 - z0_tgt).to(torch.float64))
                gh_pack[1, k_i].scatter_add_(0, ic, var.to(torch.float64))
        if use_ddp and world > 1:
            dist.all_reduce(gh_grp, op=dist.ReduceOp.SUM)
            dist.all_reduce(gh_pack, op=dist.ReduceOp.SUM)
        if v_bar is None:
            v_bar = max(1e-4, float(gh_grp[1].sum().item()) / float(max(1, fit_tot)))
        lam_grp = float(grp_m0) * v_bar
        step_grp = (gh_grp[0] + lam_grp * (g_grp - g0)) / (gh_grp[1] + lam_grp).clamp_min(1e-6)
        g_grp = (g_grp - step_grp.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)
        prior_len = g_grp.index_select(0, grp_idx)
        s_mat[K_flat] = prior_len
        if K_flat > 0:
            lams_f = m0_flat_t * v_bar
            step_f = (gh_pack[0, :K_flat] + lams_f * (s_mat[:K_flat] - g0)) / (gh_pack[1, :K_flat] + lams_f).clamp_min(1e-6)
            s_mat[:K_flat] = (s_mat[:K_flat] - step_f.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)
        if K_len > 0:
            s_sub = s_mat[K_flat + 1 :]
            lams_l = m0_len_t * v_bar
            step_l = (gh_pack[0, K_flat + 1 :] + lams_l * (s_sub - prior_len.unsqueeze(0))) / (gh_pack[1, K_flat + 1 :] + lams_l).clamp_min(1e-6)
            s_mat[K_flat + 1 :] = (s_sub - step_l.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)

    # Evaluate scalar `g0` (idx 0) and `s_mat[0..K-1]` (idx 1..K) on `cal_docs` with split-half even/odd gating
    eval_pack = torch.zeros((4, K + 1), dtype=torch.float64, device=device)  # [even_nll, odd_nll, syn_nll, cpy_nll]
    bytes_pack = torch.zeros(4, dtype=torch.float64, device=device)  # [even_b, odd_b, syn_b, cpy_b]
    n_cal_loc = int(h_cal.shape[0])
    if n_cal_loc > 0:
        bl_cal = pb_lens_gpu.index_select(0, tgt_cal).to(torch.float64)
        m_odd = par_cal
        m_evn = ~m_odd
        m_syn = (cat_cal == 6)
        m_cpy = (cat_cal == 7)
        bytes_pack[0] += bl_cal[m_evn].sum()
        bytes_pack[1] += bl_cal[m_odd].sum()
        bytes_pack[2] += bl_cal[m_syn].sum()
        bytes_pack[3] += bl_cal[m_cpy].sum()
        for c0 in range(0, n_cal_loc, 2048):
            c1 = min(n_cal_loc, c0 + 2048)
            lg = (h_cal[c0:c1] @ W.t()).float()
            if hb is not None:
                lg = lg + hb
            ic = inp_cal[c0:c1]
            tc = tgt_cal[c0:c1]
            me = m_evn[c0:c1]
            mo = m_odd[c0:c1]
            ms = m_syn[c0:c1]
            mc = m_cpy[c0:c1]
            ce0 = F.cross_entropy(lg * float(g0), tc, reduction="none").to(torch.float64)
            eval_pack[0, 0] += ce0[me].sum()
            eval_pack[1, 0] += ce0[mo].sum()
            eval_pack[2, 0] += ce0[ms].sum()
            eval_pack[3, 0] += ce0[mc].sum()
            for k_i in range(K):
                sc = s_mat[k_i].index_select(0, ic).float().unsqueeze(-1)
                cek = F.cross_entropy(lg * sc, tc, reduction="none").to(torch.float64)
                eval_pack[0, k_i + 1] += cek[me].sum()
                eval_pack[1, k_i + 1] += cek[mo].sum()
                eval_pack[2, k_i + 1] += cek[ms].sum()
                eval_pack[3, k_i + 1] += cek[mc].sum()

    if use_ddp and world > 1:
        dist.all_reduce(eval_pack, op=dist.ReduceOp.SUM)
        dist.all_reduce(bytes_pack, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    ev_b, od_b, sy_b, cp_b = [float(x) for x in bytes_pack.cpu().tolist()]
    tot_b = ev_b + od_b
    if tot_b <= 0.0:
        return False, None, {"fit_toks": fit_tot, "cal_toks": cal_tot}

    inv_ln2 = 1.0 / math.log(2.0)
    ev_nll = eval_pack[0].cpu().tolist()
    od_nll = eval_pack[1].cpu().tolist()
    sy_nll = eval_pack[2].cpu().tolist()
    cp_nll = eval_pack[3].cpu().tolist()

    full_bpb = [(ev_nll[j] + od_nll[j]) * inv_ln2 / tot_b for j in range(K + 1)]
    even_bpb = [(ev_nll[j] * inv_ln2 / ev_b) if ev_b > 0.0 else full_bpb[j] for j in range(K + 1)]
    odd_bpb = [(od_nll[j] * inv_ln2 / od_b) if od_b > 0.0 else full_bpb[j] for j in range(K + 1)]

    best_k = -1
    best_full = full_bpb[0]
    for k_i in range(K):
        j = k_i + 1
        full_gain = full_bpb[0] - full_bpb[j]
        even_gain = (even_bpb[0] - even_bpb[j]) if ev_b > 0.0 else 0.0
        odd_gain = (odd_bpb[0] - odd_bpb[j]) if od_b > 0.0 else 0.0
        if full_gain >= 2e-4 and even_gain >= 1e-4 and odd_gain >= 1e-4 and full_bpb[j] < best_full:
            best_full = full_bpb[j]
            best_k = k_i

    info = {
        "fit_toks": fit_tot,
        "cal_toks": cal_tot,
        "base_scalar_bpb": round(full_bpb[0], 6),
        "cand_full_bpb": {cand_names[k]: round(full_bpb[k + 1], 6) for k in range(K)},
        "grp_scales": [round(float(x), 4) for x in g_grp.cpu().tolist()],
        "selected": bool(best_k >= 0),
        "selected_cand": cand_names[best_k] if best_k >= 0 else None,
        "selected_m0": cand_names[best_k] if best_k >= 0 else None,
        "args_bpb": round(full_bpb[best_k + 1 if best_k >= 0 else 0], 6),
        "synth_bpb": round((sy_nll[best_k + 1 if best_k >= 0 else 0] * inv_ln2 / sy_b), 6) if sy_b > 0.0 else float("nan"),
        "copy_bpb": round((cp_nll[best_k + 1 if best_k >= 0 else 0] * inv_ln2 / cp_b), 6) if cp_b > 0.0 else float("nan"),
    }
    if best_k >= 0:
        s_best = s_mat[best_k].to(torch.float32)
        info["s_min"] = round(float(s_best.min().item()), 4)
        info["s_max"] = round(float(s_best.max().item()), 4)
        return True, s_best, info
    return False, None, info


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
        os.path.join(train_split_dir, "tokenizer.json"),
        os.path.join(os.path.dirname(train_split_dir), "tokenizer", "tokenizer.json"),
        os.path.join(_data_abs, "tokenizer.json"),
        os.path.join(_data_abs, "tokenizer", "tokenizer.json"),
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
        req_v = int(args.val_sel_docs)
        req_u = int(args.unseen_val_docs)
        n_tot_hold = min(req_v + req_u, max(0, len(offs) // 8))
        all_hold = DU.pick_unseen_holdout_docs(
            offs, meta, prompt_hashes, k_holdout=n_tot_hold, seed=args.seed, seq_len=args.seq_len,
            prefer_resolved=True,
        )
        rng_split = np.random.default_rng((args.seed, 99199))
        hold_perm = list(all_hold)
        rng_split.shuffle(hold_perm)
        n_v = min(req_v, (len(hold_perm) + 1) // 2) if req_u > 0 else min(req_v, len(hold_perm))
        val_sel_idx = sorted(hold_perm[:n_v])
        unseen_val_idx = sorted(hold_perm[n_v : n_v + req_u])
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
        seen_set = set(seen_train_idx)
        fit_pool = [int(x) for x in seen_cands if int(x) not in seen_set]
        if len(fit_pool) < int(args.id_tau_fit_docs):
            fit_pool = [i for i in range(len(offs)) if (i not in holdout_set) and (p_inc_main[i] > 0.0) and (i not in seen_set)]
            rng_seen.shuffle(fit_pool)
        id_tau_fit_idx = sorted(int(x) for x in fit_pool[: int(args.id_tau_fit_docs)])

        repo_overlap = 0
        hold_repos_b = frozenset()
        train_res1_repos_b = frozenset()
        train_all_repos_b = frozenset()
        pcrcs = retok_stats.get("prompt_crcs")
        hold_prompt_crcs = frozenset()
        train_res1_prompt_crcs = frozenset()
        if pcrcs is not None and len(pcrcs) == len(offs):
            hold_prompt_crcs = frozenset(int(pcrcs[i]) for i in holdout_set if int(pcrcs[i]) != 0)
            if meta is not None:
                res_arr_crc = meta[0]
                train_res1_prompt_crcs = frozenset(
                    int(pcrcs[i]) for i in range(len(offs))
                    if (i not in holdout_set) and int(res_arr_crc[i]) == 1 and int(pcrcs[i]) != 0
                )
            else:
                train_res1_prompt_crcs = frozenset(
                    int(pcrcs[i]) for i in range(len(offs))
                    if (i not in holdout_set) and int(pcrcs[i]) != 0
                )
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
            f"[plan] val_sel={len(val_sel_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
            f"holdout_repo_overlap={repo_overlap} hold_crc={len(hold_prompt_crcs)} res1_crc={len(train_res1_prompt_crcs)}",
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
            val_sel_idx, unseen_val_idx, seen_train_idx, id_tau_fit_idx, holdout_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            repo_overlap,
            hold_repos_b, train_res1_repos_b, train_all_repos_b,
            hold_prompt_crcs, train_res1_prompt_crcs,
        )

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, unseen_val_idx, seen_train_idx, id_tau_fit_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b,
        hold_prompt_crcs, train_res1_prompt_crcs,
    ) = _rank0_call_and_bcast(_build_split_plan, rank, use_ddp, label="build_split_plan")

    if bool(args.extra_enable):
        data_real = os.path.realpath(args.data)
        split_real = os.path.realpath(train_split_dir)
        if args.extra_dir:
            extra_dir = args.extra_dir
        else:
            extra_dir = ""
            for cand_ex in (
                os.path.join(split_real, "extra"),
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
            step_i = max(1, len(cand_i) // 96)
            for idx_s in cand_i[::step_i][:96]:
                s0, s1 = int(src_offs[idx_s, 0]), int(src_offs[idx_s, 1])
                if s1 > s0 + 4:
                    sample_txts.append(src_dec.decode_body(src_toks, s0, s1)[0])
            return ES.discover_extra_subsets(
                split_real, extra_dir,
                prim_sample_texts=sample_txts,
                prim_has_res1=has_r1,
                prim_modal_lang=mod_lang,
                min_ust_cov=float(args.extra_min_ust_cov),
                dsir_temp=float(args.extra_dsir_temp),
            )

        disc_info = (
            _rank0_call_and_bcast(_discover_extra, rank, use_ddp, label="discover_extra_subsets")
            if (extra_dir and os.path.isdir(extra_dir))
            else {}
        )
        if isinstance(disc_info, dict) and not bool(args.extra_dsir_weights):
            disc_info = dict(disc_info)
            disc_info.pop("subset_weights", None)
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
            hold_prompt_crcs=hold_prompt_crcs,
            train_res1_prompt_crcs=train_res1_prompt_crcs,
            task_dedup_cap=int(args.extra_task_dedup_cap),
            antiloop_trunc=bool(args.extra_antiloop_trunc),
            extra_role_gate=bool(args.extra_role_gate),
            disc_info=disc_info,
            use_modal_pace=(device.type == "cuda"),
            argdense_k=int(args.extra_argdense_k),
            win_sample_mode=str(args.win_sample_mode),
            win_prop_alpha=float(args.win_prop_alpha),
            auto_tier_rebalance=bool(args.extra_auto_tier_rebalance),
            warmup_passes=float(args.extra_warmup_passes),
            r_trigger=float(args.extra_r_trigger),
        )
        if extra_mgr.enabled:
            extra_mgr.start()
            if rank == 0:
                print(
                    f"[extra] started per-rank §1.2 auto-streaming from {extra_dir} | "
                    f"a={extra_mgr.a_subsets_resolved} (p={extra_mgr.p_a_plateau:.2f}) "
                    f"b={extra_mgr.b_subsets_resolved} (p={extra_mgr.p_b_plateau:.2f}) | "
                    f"mid={args.extra_mid_start:.2f} cool={args.extra_cool_start:.2f} cool_p_a={args.extra_cool_p_a:.2f} "
                    f"dedup_cap={args.extra_task_dedup_cap} antiloop={bool(args.extra_antiloop_trunc)} "
                    f"win={args.win_sample_mode} sw={len(extra_mgr.subset_weights)}",
                    flush=True,
                )
        else:
            extra_mgr = None
            if rank == 0:
                print(f"[extra] no subsets found under {extra_dir}; running on primary split only", flush=True)

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)
    id_tau_fit_docs = build_eval_doc_slices(toks, cats_mmap, offs, id_tau_fit_idx) if bool(args.use_id_inv_tau) else []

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
        "swa_period": int(args.swa_period),
        "full_attn_offset": int(args.full_attn_offset),
        "d_rel": int(args.d_rel),
        "rel_extent": int(args.rel_extent),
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
        "use_pack_gemm": bool(args.use_pack_gemm),
        "use_holo_dual": bool(args.use_holo_dual),
        "head_bias_mode": str(args.head_bias_mode),
        "use_fourier_attn": bool(args.use_fourier_attn),
        "fourier_near": int(args.fourier_near),
        "fourier_nfreq": int(args.fourier_nfreq),
        "use_xsa_full": bool(args.use_xsa_full),
        "ngram_inject": str(args.ngram_inject),
        "ngram_canon": bool(args.ngram_canon),
        "ngram_rows": int(args.ngram_rows),
        "ngram_dim": int(args.ngram_dim),
        "ngram_heads": int(args.ngram_heads),
        "ngram_drop": float(args.ngram_drop),
        "indep_head": bool(args.indep_head),
        "emb_sqrtD": bool(args.emb_sqrtD),
        "use_pve6": bool(args.use_pve6),
        "dense_ve_mode": str(args.dense_ve_mode),
        "ar_reset_boundary": bool(args.ar_reset_boundary),
        "use_id_inv_tau": bool(args.use_id_inv_tau),
        "id_inv_tau_mode": "post_logit",
        "eps": 1e-6,
        "seq_len": int(args.seq_len),
    }

    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config.recompile_limit, "real", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config.cache_size_limit, "real", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    model = M.Inkling2Mini(model_cfg, init_weights=True, seed=args.seed).to(device)
    if use_ddp and world > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    use_in_surf = bool(args.use_dual_surface) and bool(args.use_in_surface)
    use_head_surf = bool(args.use_dual_surface) and bool(args.use_head_surface)
    emb_surf_owners = None
    head_surf_owners = None
    emb_is_owner_4v = None
    head_is_owner_4v = None
    owners_np = None
    if use_in_surf or use_head_surf or (str(args.ngram_inject) == "source" and bool(args.ngram_canon)):
        owners_np, is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)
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
                    f"rows={args.ngram_rows} dim={args.ngram_dim}x2 heads={args.ngram_heads} drop={args.ngram_drop}",
                    flush=True,
                )

    if model.head_bias is not None:
        def _compute_args_lse0():
            use_rsqrt = bool(args.head_bias_repo_sqrt)
            mpt = max(0.1, float(args.head_bias_mpt))
            alpha_b = max(1e-6, float(args.head_bias_alpha))
            mass_b = float(args.head_bias_mass)
            args_w = min(1.0, max(0.0, float(args.head_bias_args_w)))
            counts_args = np.zeros(V, dtype=np.float64) if (use_rsqrt or mass_b > 0.0) else np.full(V, alpha_b, dtype=np.float64)
            counts_all = np.zeros(V, dtype=np.float64)
            n_used = 0
            if use_rsqrt and len(repo_ids_main) == len(offs):
                n_rep = int(repo_ids_main.max()) + 1 if len(repo_ids_main) else 1
                valid_m = np.array([(i not in holdout_set) and (p_inc_main[i] > 0.0) for i in range(len(offs))], dtype=bool)
                repo_cnt = np.bincount(repo_ids_main[valid_m], minlength=n_rep) if np.any(valid_m) else np.ones(n_rep, dtype=np.int64)
            else:
                repo_cnt = None
            for i_doc in range(len(offs)):
                if (i_doc in holdout_set) or (p_inc_main[i_doc] <= 0.0):
                    continue
                lo_i, hi_i = int(offs[i_doc, 0]), int(offs[i_doc, 1])
                if hi_i - lo_i < 2:
                    continue
                t_full = toks[lo_i + 1 : hi_i]
                c_sl = cats_mmap[lo_i + 1 : hi_i]
                if (not use_rsqrt) and mass_b > 0.0:
                    tf_v = t_full[(t_full >= 0) & (t_full < V)]
                    if tf_v.size:
                        counts_all += np.bincount(tf_v, minlength=V)
                m = (c_sl == 6) | (c_sl == 7)
                if np.any(m):
                    t_sl = t_full[m]
                    t_sl = t_sl[(t_sl >= 0) & (t_sl < V)]
                    if t_sl.size:
                        if use_rsqrt:
                            r_c = int(repo_cnt[int(repo_ids_main[i_doc])]) if repo_cnt is not None else 1
                            w_d = float(p_inc_main[i_doc]) / math.sqrt(max(1.0, float(r_c)))
                            counts_args += w_d * np.bincount(t_sl, minlength=V)
                        else:
                            counts_args += np.bincount(t_sl, minlength=V)
                        n_used += int(t_sl.size)
            if use_rsqrt:
                s_arg = float(counts_args.sum())
                q_arg = (counts_args / s_arg) if s_arg > 0.0 else np.full(V, 1.0 / float(V), dtype=np.float64)
                probs = (mpt * q_arg + (1.0 / float(V))) / (mpt + 1.0)
                probs = probs / probs.sum()
            elif mass_b > 0.0:
                s_all = float(counts_all.sum())
                s_arg = float(counts_args.sum())
                q_all = (counts_all / s_all) if s_all > 0.0 else np.full(V, 1.0 / float(V), dtype=np.float64)
                q_arg = (counts_args / s_arg) if s_arg > 0.0 else q_all
                q_mix = args_w * q_arg + (1.0 - args_w) * q_all
                probs = (1.0 + mass_b * float(V) * q_mix) / ((1.0 + mass_b) * float(V))
                probs = probs / probs.sum()
            else:
                probs = counts_args / counts_args.sum()
            lp = np.log(probs).astype(np.float32)  # exact logsumexp(lp) == 0.0 (zero step-0 Z-loss!)
            return lp, n_used

        lp_np, n_args_used = _rank0_call_and_bcast(_compute_args_lse0, rank, use_ddp, label="compute_args_lse0")
        model.set_head_bias_(torch.from_numpy(lp_np))
        if rank == 0:
            lse_val = float(torch.logsumexp(model.head_bias.detach().float(), dim=0).item())
            print(
                f"[head_bias] mode={args.head_bias_mode} rsqrt={bool(args.head_bias_repo_sqrt)} mpt={args.head_bias_mpt} "
                f"mass={args.head_bias_mass} args_w={args.head_bias_args_w} "
                f"args_toks={n_args_used} lse={lse_val:+.2e} min={float(lp_np.min()):.2f} max={float(lp_np.max()):.2f}",
                flush=True,
            )

    pcounts = model.param_counts()
    n_params = int(pcounts["total_params"])
    layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
    full_layers = [idx_l for idx_l, blk in enumerate(model.layers) if not blk.is_sliding]
    if rank == 0:
        print(
            f"[model] Pure-Static Inkling2Mini {args.layers}L(loop={args.loop_start}..{args.loop_end}x{args.loop_num_passes}) "
            f"x {args.hidden}D (inter={args.inter}) V={V} total={n_params / 1e6:.2f}M "
            f"non_emb={pcounts['non_embed_params'] / 1e6:.2f}M logical={pcounts['logical_non_embed_activations'] / 1e6:.2f}M "
            f"full_attn={full_layers} res_blk={args.n_layers_per_attn_res_block} ar_reset={bool(args.ar_reset_boundary)} "
            f"holo_dual={bool(args.use_holo_dual)} pack_gemm={bool(args.use_pack_gemm)} "
            f"fourier_attn={bool(args.use_fourier_attn)}({args.fourier_near}+{args.fourier_nfreq}f) "
            f"indep_head={bool(args.indep_head)} emb_sqrtD={bool(args.emb_sqrtD)} pve6={bool(args.use_pve6)} "
            f"dense_ve={args.dense_ve_mode} attn_bias={getattr(M._attn_fused_mod.InklingAttnFused, 'BIAS_MODE', '?')} "
            f"split_far_fa3={M._attn_fused_mod.split_far_available()}",
            flush=True,
        )

    opt = OZ.ShardedInklingMuonH(
        model, rank=rank, world=world,
        momentum=0.95, beta1=0.90, beta2=0.98, muon_beta2=0.95,
        horizon_b2=bool(args.horizon_b2),
        eps=1e-20, max_grad_norm=1.0, mom_warm_steps=150,
        emb_wd=float(args.emb_wd),
        hydra_wd=float(args.hydra_wd),
        cooldown_b2=float(args.cooldown_b2),
        cooldown_muon_b2=float(args.cooldown_muon_b2),
        head_row_eq=float(args.head_row_eq),
        fast_adam_lr_scale=float(args.fast_adam_lr_scale),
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
    need_arg_cs = (
        (bool(args.main_one_win) and (str(args.win_sample_mode) == "prop_exact" or int(args.main_argdense_k) > 1))
        or (bool(args.cool_one_win) and (str(args.win_sample_mode) == "prop_exact" or int(args.cool_argdense_k) > 1))
    )
    arg_cs = DU.build_arg_cumsum(cats_mmap, block=256) if need_arg_cs else None
    canon_lut_loader = tagger.canon_lut if bool(args.window_retag_c7) else None

    def pack_main(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_main, sess_hashes,
            one_win_per_sess=bool(args.main_one_win),
            ctx_warmup=args.ctx_warmup,
            epoch=ep,
            layer_windows=layer_windows,
            window_jitter=bool(args.main_window_jitter),
            arg_cs=arg_cs,
            arg_cs_block=256,
            argdense_k=int(args.main_argdense_k),
            win_sample_mode=str(args.win_sample_mode),
            win_prop_alpha=float(args.win_prop_alpha),
        )

    def pack_cool(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
            one_win_per_sess=bool(args.cool_one_win),
            ctx_warmup=args.ctx_warmup,
            epoch=ep,
            layer_windows=layer_windows,
            window_jitter=False,
            arg_cs=arg_cs,
            arg_cs_block=256,
            argdense_k=int(args.cool_argdense_k),
            win_sample_mode=str(args.win_sample_mode),
            win_prop_alpha=float(args.win_prop_alpha),
        )

    base_B = max(world, int(args.batch))
    base_T = int(args.seq_len)
    s3_gacc = max(1, int(args.stage3_grad_accum)) if bool(args.stage3_double) else 1
    if bool(args.prog_3stage) and bool(args.prog_2stage_32k) and (not bool(args.stage3_double)) and base_T >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
        stages = [
            (max(128, base_T // 2), base_B * 2, 1, 1.0),
            (base_T, base_B, 1, 1.0),
        ]
    elif bool(args.prog_3stage) and base_T >= 8192:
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
            canon_lut=canon_lut_loader,
        )

    loader = make_loader(cur_T, cur_B, cool=False)
    head_works = []
    doc_lens_ep = offs[:, 1] - offs[:, 0]
    eff_lens_ep = np.minimum(doc_lens_ep, base_T) if bool(args.main_one_win) else doc_lens_ep
    est_toks_per_ep_main = max(
        1,
        int(round(float(np.sum(p_inc_main.astype(np.float64) * eff_lens_ep)))),
    )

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

        bias_bf16 = (
            model.head_bias.detach().to(opt.head_act.dtype).contiguous()
            if model.head_bias is not None
            else None
        )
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
                conj_tgt, beta_conj_cur, True, float(args.z_loss_coeff), None, head_surf_owners,
                inv_micro, (m_i > 0), (m_i == n_micro - 1),
                bias_bf16, gb_fp32,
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
                        bias_bf16, None,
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
                        bias_bf16, None,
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

        def _probe_fwd_bwd_collective_free(p_batch):
            p_ids, p_cu, p_mx, _, _, p_tgt, _, _, _, _ = p_batch
            n_p = int(p_ids.numel())
            w_p = torch.ones((n_p,), dtype=torch.float32, device=device)
            z_p = torch.zeros((n_p,), dtype=torch.float32, device=device)
            ws_p = torch.tensor(float(n_p), dtype=torch.float32, device=device)
            bias_p = (
                model.head_bias.detach().to(opt.head_act.dtype).contiguous()
                if model.head_bias is not None
                else None
            )
            opt.zero_grads()
            h_p = model.hidden(p_ids, p_cu, p_mx)
            loss_p = CK.FusedDenseBF16CE.apply(
                h_p, opt.head_act, p_tgt, w_p, z_p,
                ws_p, None, 1.0,
                ce_ws, None, None, None,
                None, 0.0, True, float(args.z_loss_coeff), None, head_surf_owners,
                1.0, False, False,
                bias_p, None,
            )
            loss_p.backward()

        # Collective-free preflight VRAM probe at true `base_nloc` (`32,768` tok/GPU), followed by synchronized `run_step` warmup
        probe_b32 = _make_probe_batch(base_nloc, int(args.seq_len))
        if args.loop_ckpt == "auto" and base_nloc <= 32768:
            probe_ok = 1
            peak_gib = 0.0
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            model.loop_ckpt_mode = "none"
            try:
                _probe_fwd_bwd_collective_free(probe_b32)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                    if peak_gib > 70.0:
                        probe_ok = 0
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device.type == "cuda":
                    probe_ok = 0
                else:
                    raise
            finally:
                opt.zero_grads()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            probe_t = torch.tensor([float(1 - probe_ok), peak_gib], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(probe_t, op=dist.ReduceOp.MAX)
            if probe_t[0].item() < 0.5:
                fast_32k_mode = "none"
                if rank == 0:
                    print(f"[ckpt_probe] N_loc={base_nloc} uncheckpointed ('none') fits cleanly: max_peak={probe_t[1].item():.2f} GiB", flush=True)
            else:
                fast_32k_mode = "split"
                if rank == 0:
                    print(f"[ckpt_probe] N_loc={base_nloc} falling back to Group-D 'split' loop ckpt (probe peak={probe_t[1].item():.2f} GiB)", flush=True)
        model.loop_ckpt_mode = fast_32k_mode
        run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        del probe_b32

        # Collective-free preflight VRAM probe & synchronized warmup if any stage has `N_loc > base_nloc`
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
                    _probe_fwd_bwd_collective_free(probe_b64)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        s3n_peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if s3n_peak > 60.0:
                            s3n_ok = 0
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and device.type == "cuda":
                        s3n_ok = 0
                    else:
                        raise
                finally:
                    opt.zero_grads()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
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
                    _probe_fwd_bwd_collective_free(probe_b64)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        s3_peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if s3_peak > 70.0 and model.loop_ckpt_mode == "split":
                            s3_ok = 0
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and model.loop_ckpt_mode == "split" and device.type == "cuda":
                        s3_ok = 0
                    else:
                        raise
                finally:
                    opt.zero_grads()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                s3_t = torch.tensor([float(1 - s3_ok), s3_peak], dtype=torch.float32, device=device)
                if use_ddp and world > 1:
                    dist.all_reduce(s3_t, op=dist.ReduceOp.MAX)
                if s3_t[0].item() < 0.5:
                    stage3_64k_mode = "split" if init_ckpt_mode != "full" else "full"
                    if rank == 0:
                        print(f"[ckpt_probe] Stage-3 N_loc={max_stage_nloc} '{stage3_64k_mode}' fits cleanly: max_peak={s3_t[1].item():.2f} GiB", flush=True)
                else:
                    stage3_64k_mode = "full"
                    if rank == 0:
                        print(f"[ckpt_probe] Stage-3 N_loc={max_stage_nloc} falling back to 'full' loop ckpt (split peak={s3_t[1].item():.2f} GiB)", flush=True)
            model.loop_ckpt_mode = stage3_64k_mode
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

    # ------------------------------------------------------------------ 8. Clocked Training Loop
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
            budget_s = min(
                max(30.0, raw_budget_s - post_res),
                max(30.0, float(args.target_train_wall) - wall_so_far - post_res),
            )
        else:
            budget_s = max(30.0, float(args.target_train_wall) - wall_so_far - post_res)
    else:
        budget_s = max(30.0, (raw_budget_s if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 3600.0) - post_res)

    unique_32k_toks = max(1.0, float(np.minimum(doc_lens_ep, base_T).sum()))
    _extra_pa_ceil = float(extra_mgr.p_a_plateau) if extra_mgr is not None else 0.0
    _extra_pb_ceil = float(extra_mgr.p_b_plateau) if extra_mgr is not None else 0.0

    def _rescale_extra_for_pass_budget(est_steps_tot: float, tag: str):
        if (not bool(args.extra_pass_scale)) or (extra_mgr is None):
            return
        if args.max_steps > 0 and args.max_steps < 200:
            return
        est_tot_toks = max(0.0, float(est_steps_tot)) * float(base_B * base_T)
        r_uniq = est_tot_toks / unique_32k_toks
        ex_sc = 0.0 if r_uniq <= 0.95 else (1.0 - math.exp(-(r_uniq - 0.95) / 1.35))
        extra_mgr.p_a_plateau = _extra_pa_ceil * ex_sc
        extra_mgr.p_b_plateau = _extra_pb_ceil * ex_sc
        if rank == 0:
            print(
                f"[extra_scale:{tag}] est_steps={est_steps_tot:.0f} est_toks={est_tot_toks / 1e9:.2f}B "
                f"uniq_32k={unique_32k_toks / 1e9:.3f}B r_uniq={r_uniq:.2f} scale={ex_sc:.3f} -> "
                f"p_a={extra_mgr.p_a_plateau:.3f} p_b={extra_mgr.p_b_plateau:.3f}",
                flush=True,
            )

    init_est_dt = 0.56 if int(args.loop_num_passes) <= 1 else 0.72
    init_est_steps = float(args.max_steps) if args.max_steps > 0 else (budget_s / init_est_dt)
    _rescale_extra_for_pass_budget(init_est_steps, "init")

    if rank == 0:
        print(
            f"[clock] setup={time.perf_counter() - t_setup0:.1f}s raw_budget={raw_budget_s:.1f}s "
            f"target_wall={args.target_train_wall:.1f}s post_reserve={post_res:.1f}s train_budget={budget_s:.1f}s "
            f"loop_ckpt_32k={fast_32k_mode} stages={[(t_s, b_s, g_s) for t_s, b_s, g_s, _ in stages]}",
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
            if in_cool_phase and args.extra_cool_p_a <= 0.0:
                cool_pure_train_tokens += cur_B * cur_T * cur_grad_accum
            tr_toks_est = float(extra_mgr.toks_train * world + cool_pure_train_tokens)
            pass_est = tr_toks_est / float(est_toks_per_ep_main)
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

        need_sync = (step <= 5) or (step % 10 == 0) or (args.max_steps > 0 and step >= args.max_steps)
        if need_sync:
            if rank == 0:
                ctrl_t[0] = float(clock.total())
            if use_ddp and world > 1:
                dist.broadcast(ctrl_t, src=0)
            elapsed_s = float(ctrl_t.item())
            if step > last_sync_step:
                dt_win = (elapsed_s - last_sync_tot) / float(step - last_sync_step)
                if dt_win > 0.0:
                    avg_dt = 0.6 * avg_dt + 0.4 * dt_win
            last_sync_step = step
            last_sync_tot = elapsed_s
            if step == 20 and args.max_steps == 0 and elapsed_s > 0.0:
                dt_obs = max(0.05, elapsed_s / float(step))
                _rescale_extra_for_pass_budget(budget_s / dt_obs, "step20")

        t_frac_now = (
            float(step) / float(max(1, args.max_steps))
            if args.max_steps > 0
            else min(1.0, elapsed_s / max(1.0, budget_s))
        )

        # Stage progression (`16K -> 32K` or `8K -> 16K -> 32K`) with Stage-3 OOM-safe guard
        want_stage = cur_stage
        if len(stages) == 3:
            if t_frac_now >= args.stage2_end:
                want_stage = 2
            elif t_frac_now >= args.stage1_end:
                want_stage = 1
        elif len(stages) == 2:
            if t_frac_now >= args.stage1_end:
                want_stage = 1
        want_cool = bool(args.two_phase_curr) and (t_frac_now >= args.cool_phase_start) and (want_stage == len(stages) - 1)

        if (want_stage != cur_stage) or (want_cool != in_cool_phase):
            ep_cur, frac_cur = loader.cursor_state(stage_steps * cur_grad_accum)
            loader.stop()
            cur_stage = want_stage
            in_cool_phase = want_cool
            if in_cool_phase and extra_mgr is not None and args.extra_cool_p_a <= 0.0:
                extra_mgr.stop()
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

        # Live seen_train vs unseen_val memorization-gap + optional equal-step milestones (gated behind --eval_eq_steps)
        is_eq_step = bool(args.eval_eq_steps) and (step in (3349, 4959)) and (len(unseen_val_docs) > 0)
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
                f"[step {step:5d}] tf={t_frac_now:.3f} B={cur_B}x{cur_grad_accum} T={cur_T} cool={int(in_cool_phase)} "
                f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M dt={avg_dt:.3f}s wall={elapsed_s:.1f}s",
                flush=True,
            )

        stop_flag = False
        if args.max_steps > 0:
            stop_flag = step >= args.max_steps
        else:
            wall_hit = (args.target_train_wall > 0.0) and ((time.perf_counter() - t_wall0) >= max(30.0, args.target_train_wall - post_res))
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
        if bool(args.use_swa) or bool(args.pema_enable):
            if bool(args.pema_enable) and opt.swa_count("pema") >= 2:
                cand_list.append(("pema_sph", "pema", True, 0.0))
                cand_list.append(("pema_85_fin_15_sph", [("pema", 0.85), (None, 0.15)], True, 0.0))
            if bool(args.pema_enable) and opt.swa_count("pema2") >= 2:
                cand_list.append(("pema2_sph", "pema2", True, 0.0))
            if bool(args.pema_enable) and opt.swa_count("pema3") >= 2:
                cand_list.append(("pema3_sph", "pema3", True, 0.0))
            if bool(args.use_swa):
                if opt.swa_count("wide") >= 2:
                    cand_list.append(("swa_cool_sph", "wide", True, 0.0))
                if opt.swa_count("mid") >= 2:
                    cand_list.append(("swa_mid_sph", "mid", True, 0.0))
                if opt.swa_count("tight") >= 2:
                    cand_list.append(("swa_tight_sph", "tight", True, 0.0))
                if opt.swa_count("wide") >= 2 and opt.swa_count("tight") >= 2:
                    cand_list.append(("tilt_25_60_15_sph", [("wide", 0.25), ("tight", 0.60), (None, 0.15)], True, 0.0))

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

    best_tau = 1.0
    temp_cal_val_bpb = float("nan")
    temp_cal_base_bpb = float("nan")
    final_unseen = {}
    final_seen = {}
    id_tau_info = {}
    id_tau_selected = False
    final_gap = float("nan")
    cal_docs = unseen_val_docs if len(unseen_val_docs) > 0 else val_sel_docs
    cal_split_name = "unseen_val" if len(unseen_val_docs) > 0 else "val_sel"
    if len(cal_docs) > 0:
        best_tau, temp_cal_val_bpb, temp_cal_base_bpb, oos_metrics = calibrate_static_temp_val_sel(
            model, cal_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
        )
        if len(unseen_val_docs) > 0 and oos_metrics:
            final_unseen = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in oos_metrics.items()}
        if bool(args.use_id_inv_tau) and len(id_tau_fit_docs) > 0:
            gate_docs = (val_sel_docs + unseen_val_docs) if (len(val_sel_docs) > 0 and len(unseen_val_docs) > 0) else cal_docs
            id_tau_selected, s_best_vec, id_tau_info = fit_and_select_post_id_inv_tau(
                model, id_tau_fit_docs, gate_docs, pb_lens_gpu, args.seq_len, eos_id,
                best_tau, device, rank, world, use_ddp,
                n_newton=int(args.id_tau_newton_steps),
            )
            if id_tau_selected and s_best_vec is not None:
                model.set_id_inv_tau_(s_best_vec)
                if len(unseen_val_docs) > 0:
                    u_post = eval_static_docs_bpb(
                        model, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
                    )
                    final_unseen = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in u_post.items()}
                    temp_cal_val_bpb = float(u_post["args_bpb"])
                if rank == 0:
                    print(
                        f"[id_inv_tau] SELECTED m0={id_tau_info.get('selected_m0')} "
                        f"s_range=[{id_tau_info.get('s_min')},{id_tau_info.get('s_max')}] "
                        f"gate_bpb={id_tau_info.get('base_scalar_bpb')}->{id_tau_info.get('args_bpb')} "
                        f"{cal_split_name}={temp_cal_base_bpb:.5f}->{temp_cal_val_bpb:.5f}",
                        flush=True,
                    )
            elif rank == 0:
                print(
                    f"[id_inv_tau] fallback to scalar tau*={best_tau:.3f} (info={id_tau_info})",
                    flush=True,
                )
        if (not id_tau_selected) and best_tau != 1.0:
            with torch.no_grad():
                model.lm_head.weight.mul_(1.0 / best_tau)
                if model.head_bias is not None:
                    model.head_bias.mul_(1.0 / best_tau)
            model._ws_dirty = True
        if rank == 0:
            print(
                f"[temp_cal] tau*={best_tau:.3f} id_inv_tau={id_tau_selected} ({cal_split_name}) | "
                f"{cal_split_name}={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f} synth={final_unseen.get('synth_bpb', oos_metrics.get('synth_bpb', float('nan'))):.5f} "
                f"copy={final_unseen.get('copy_bpb', oos_metrics.get('copy_bpb', float('nan'))):.5f})",
                flush=True,
            )

    if bool(args.eval_seen_final) and len(seen_train_docs) > 0 and final_unseen:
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
    if swa_clocked:
        clock.stop()

    # ------------------------------------------------------------------ 10. Save Pure-Static Checkpoint
    if use_ddp:
        dist.barrier()

    def _save_final_ckpt():
        t_tot = float(clock.total())
        cfg_out = {
            "model": model_cfg,
            "test_time_adaptation": False,
            "pure_static": True,
            "dual_surface_folded": bool(use_in_surf or use_head_surf),
            "winner_swa": best_name,
            "static_temp_folded": float(1.0 if id_tau_selected else best_tau),
            "id_inv_tau_selected": bool(id_tau_selected),
            "id_inv_tau_info": id_tau_info,
        }
        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_out, f, indent=2)
        torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))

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
            "static_temp_folded": float(1.0 if id_tau_selected else best_tau),
            "id_inv_tau_selected": bool(id_tau_selected),
            "id_inv_tau_info": id_tau_info,
            "val_sel_results": swa_results,
            "final_seen": final_seen,
            "final_unseen": final_unseen,
            "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
            "gap_curve": gap_curve,
            "extra_stats": extra_stats,
            "args": vars(args),
        }
        with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2)
        print(
            f"[done] saved pure-static checkpoint to {args.out} | steps={step} "
            f"toks={total_tokens:,} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
            flush=True,
        )
        return True

    _rank0_call_and_bcast(_save_final_ckpt, rank, use_ddp, label="save_final_ckpt")

    del toks, cats_mmap
    if use_ddp:
        dist.barrier()
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and os.path.basename(tmp_dir).startswith("nanotb_retok_"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
