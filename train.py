"""Group B `[B][60m]` Pure-Static `Inkling 2 Mini` + All-Extra Anti-Memorization Trainer (`sr-35/exp11`).

Strictly pure-static causal LM (`test_time_adaptation=false`, zero external cache/TTA modules).
Strictly from scratch on `--data` (`/data/train` + `/data/train/extra`), strictly causal & stateless.

Core `[B][60m]` features (`job 10` controlled trunk switch vs `job 9` `MHGAU`):
  1. VE-Free `D=1024` `Inkling 2 Mini` (`12L` looped `3x` = `24` visits, `231.37M` physical / `328.52M` logical non-emb)
     + Group D 4-kernel SM90 stack (`inkling_attnres`, `inkling_sconv`, `inkling_ckpt`, `inkling_attn_fused`).
  2. Zero-recompilation constant `fixed_N_loc` across `S1 -> S2 -> S3` (`8192x32 -> 16384x16 -> 32768x8`) AND
     constant-`eval_len` padded `eval_static_docs_bpb` + `calibrate_static_temp_val_sel` (`0` Dynamo recompiles).
  3. Zero-hardcoding runtime extra-data discovery (`--extra_families all`: native OpenHands + `OpenHandsBashNorm`
     + `OpenHandsNorm` + `0.0`-loss `EmptyArgsMask`) with strict 0-repo-overlap holdout blocking.
  4. `ShardedInklingMuonH` + `RowEq-AdamH(0.12)` + `emb_wd=0.0` + `SysBodyMacro` (`sr-53`) + `DualSurface`
     + `20`-cat `ExtraRoleGate` (`sr-29`) + Multi-Horizon `Sphere-SWA` + EDM2 `Power-EMA` + folded `1/tau*`.
"""
import time

_T0_WALL = time.perf_counter()

import os
import tempfile

_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_tmp_root = f"{_jit_root}/tmp"
for _d in (_tmp_root, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _tmp_root
tempfile.tempdir = _tmp_root
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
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
import extra_bash_norm as EBN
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
    # VE-Free D=1024 Inkling 2 Mini trunk architecture (16L block=4 BoundFull[3,7,11,15] + DCT-FA3 + AttnRes-v2 + HydraMem(src0))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--attn_res_block", type=int, default=4)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--no_ckpt_max_gib", type=float, default=66.0)
    ap.add_argument("--use_split_ckpt", type=int, default=1)
    ap.add_argument("--split_far", type=int, default=1)
    ap.add_argument("--full_attn_period", type=int, default=4)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--use_lexmix_v", type=int, default=0)
    ap.add_argument("--ve_every", type=int, default=3)
    ap.add_argument("--ve_bias_init", type=float, default=-3.0)
    ap.add_argument("--use_fourier", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--use_hydra_mem", type=int, default=1)
    ap.add_argument("--hydra_source0", type=int, default=1)
    ap.add_argument("--hydra_rows", type=int, default=8192)
    ap.add_argument("--hydra_head_dim", type=int, default=64)
    ap.add_argument("--hydra_heads", type=int, default=2)
    ap.add_argument("--indep_head_init", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_res_scale", type=float, default=2.0)
    ap.add_argument("--mlp_res_scale", type=float, default=0.5)
    ap.add_argument("--mlp_x0_scale", type=float, default=0.0)
    ap.add_argument("--mlp_x0_learnable", type=int, default=0)
    ap.add_argument("--v_x0_scale", type=float, default=0.0)
    ap.add_argument("--v_x0_learnable", type=int, default=0)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--eb_resbias_cal", type=int, default=1)
    ap.add_argument("--id_temp_cal", type=int, default=1)
    ap.add_argument("--head_marginal", type=str, default="args_only",
                    choices=["none", "loss_weighted", "args_only", "mix"])
    ap.add_argument("--head_marginal_alpha", type=float, default=0.85)
    ap.add_argument("--head_marginal_eps", type=float, default=0.1111111111111111)
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    ap.add_argument("--head_marginal_repo_bal", type=int, default=1)
    # Optimizer & WSD schedule
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.55)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--decay_shape", type=str, default="linear", choices=["1-sqrt", "linear", "cosine", "air"])
    ap.add_argument("--air_alpha_frac", type=float, default=0.125)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--adamc_wd", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.12)
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # Group B: Zero-Hardcoding Extra Data + OpenHandsBashNorm + OpenHandsNorm + EmptyArgsMask
    ap.add_argument("--extra_families", type=str, default="all",
                    choices=["none", "native", "native+bash", "native+bash_raw", "bash_only", "all"])
    ap.add_argument("--extra_p_max", type=float, default=0.48)
    ap.add_argument("--extra_min_pass", type=float, default=0.0)
    ap.add_argument("--extra_pass_ramp", type=float, default=0.15)
    ap.add_argument("--extra_ramp_in", type=float, default=0.06)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.78)
    ap.add_argument("--extra_slab_toks", type=int, default=2_500_000)
    ap.add_argument("--extra_max_toks", type=int, default=900_000_000)
    ap.add_argument("--extra_r2_py_stride", type=int, default=6)
    ap.add_argument("--extra_sync_every", type=int, default=48)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_args_mult", type=float, default=1.10)
    ap.add_argument("--extra_offpol_mult", type=float, default=0.20)
    ap.add_argument("--extra_ctx_mult", type=float, default=0.35)
    ap.add_argument("--extra_major_tool_min_p", type=float, default=0.10)
    ap.add_argument("--extra_major_tool_min_sup", type=float, default=0.05)
    ap.add_argument("--extra_trunc_first_term", type=int, default=0)
    ap.add_argument("--extra_dedup_train_res1", type=int, default=1)
    # Group B: DualSurface + Anti-Memorization Regularizers
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
    ap.add_argument("--neftune_eta", type=float, default=0.0)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--drop_min_frac", type=float, default=0.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--reg_anneal_start", type=float, default=0.55)
    ap.add_argument("--reg_anneal_end", type=float, default=0.72)
    # Group B: Two-Phase Anti-Memorization Data Curriculum + IBD-Mask + O(1) ArgDense-K
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.78)
    ap.add_argument("--main_one_win", type=int, default=1)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--argdense_prop_alpha", type=float, default=0.15)
    ap.add_argument("--main_window_jitter", type=int, default=1)
    ap.add_argument("--main_tier_a_frac", type=float, default=0.52)
    ap.add_argument("--main_repo_alpha", type=float, default=0.25)
    ap.add_argument("--main_res0_rel", type=float, default=0.12)
    ap.add_argument("--main_dup_rel", type=float, default=0.35)
    ap.add_argument("--main_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--cool_one_win", type=int, default=1)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.48)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.10)
    ap.add_argument("--cool_dup_rel", type=float, default=0.15)
    ap.add_argument("--cool_res1_dup_rel", type=float, default=0.85)
    ap.add_argument("--ibd_mask", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--w_dup_resp_mult", type=float, default=0.20)
    ap.add_argument("--w_sys_pass2", type=float, default=0.01)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # Tokenizer (`CopyTikTok` V=32,768 + `SysBodyMacro`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--compress_system_body", type=int, default=1)
    ap.add_argument("--sys_macro_strip_bpe", type=int, default=0)
    ap.add_argument("--retok_max_s", type=float, default=240.0)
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
    ap.add_argument("--unbiased_mtp", type=int, default=0)
    # Multi-Horizon Sphere-SWA + Post-Extra EDM2 Power-EMA + Internal Seen/Unseen Gap Tracking
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--use_bema", type=int, default=0)
    ap.add_argument("--pema_start_frac", type=float, default=0.78)
    ap.add_argument("--swa_wide_start", type=float, default=0.78)
    ap.add_argument("--swa_mid_start", type=float, default=0.84)
    ap.add_argument("--swa_tight_start", type=float, default=0.90)
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--val_sel_docs", type=int, default=16)
    ap.add_argument("--unseen_val_docs", type=int, default=16)
    ap.add_argument("--seen_train_docs", type=int, default=16)
    ap.add_argument("--gap_eval_fracs", type=str, default="0.25,0.50,0.75,0.90")
    # Kernels & Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=3465.0)
    ap.add_argument("--post_reserve_s", type=float, default=45.0)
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
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            device = torch.device(f"cuda:{local}")
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            init_m = os.environ.get("NANOTB_INIT_METHOD")
            if init_m:
                dist.init_process_group(backend=backend, init_method=init_m, rank=rank, world_size=world)
            else:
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


def _enumerate_sorted_windows(docs, seq_len: int, doc_folds=None):
    """Enumerates all sliding windows (`lo = 0, S, 2S, ...`) across `docs` sorted longest-first for DDP balance."""
    S = max(1, int(seq_len) // 2)
    all_wins = []
    for di, (ids_np, cats_np) in enumerate(docs):
        n = len(ids_np)
        if n < 2:
            continue
        f_id = int(doc_folds[di]) if doc_folds is not None else 0
        lo = 0
        prev_scored = 0
        while True:
            hi = min(n, lo + seq_len)
            L = hi - lo
            if L >= 2:
                all_wins.append((L, lo, prev_scored, ids_np[lo:hi], cats_np[lo:hi], f_id))
            prev_scored = hi
            if hi >= n:
                break
            lo += S
    all_wins.sort(key=lambda x: -x[0])
    return all_wins


@torch.no_grad()
def eval_static_docs_bpb(
    model: M.Inkling2Mini,
    docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    fixed_N_loc: int,
    bos_id: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    input_scale_gpu: torch.Tensor = None,
):
    """Constant-`eval_len` zero-recompilation pure-static sliding-window (`L=seq_len, S=seq_len//2`) BPB eval."""
    was_train = model.training
    model.eval()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    b_head = model.head_bias.float() if model.head_bias is not None else None
    eval_len = max(int(seq_len), int(fixed_N_loc))
    pad_np = np.empty(eval_len, dtype=np.int64)
    acc = torch.zeros(8, dtype=torch.float64, device=device)

    all_wins = _enumerate_sorted_windows(docs, seq_len)
    for L, lo, prev_scored, w_ids, w_cats, _ in all_wins[rank::max(1, world)]:
        t_start = max(1, prev_scored - lo)
        if t_start >= L:
            continue
        pad_np.fill(bos_id)
        pad_np[:L] = w_ids
        if L < eval_len:
            DU._pad_tail_2048(pad_np, L, eval_len, eos_id)
        ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
        h = model.hidden(ids_1d, cu, mx)

        h_pred = h[t_start - 1 : L - 1].to(W.dtype)
        tgt = ids_1d[t_start:L]
        cat_t = torch.from_numpy(w_cats[t_start:L]).to(device=device, dtype=torch.uint8)
        inp_prev = ids_1d[t_start - 1 : L - 1]
        if input_scale_gpu is not None:
            h_pred = h_pred * input_scale_gpu.index_select(0, inp_prev).to(h_pred.dtype).unsqueeze(-1)
        valid = (inp_prev != eos_id) & (tgt != eos_id)
        nll = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
        for c0 in range(0, tgt.shape[0], 4096):
            c1 = min(tgt.shape[0], c0 + 4096)
            logits_c = (h_pred[c0:c1] @ W.t()).float()
            if b_head is not None:
                logits_c = logits_c + b_head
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
def calibrate_static_stack_val_sel(
    model: M.Inkling2Mini,
    doc_slices,
    doc_rids,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    fixed_N_loc: int,
    bos_id: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    do_eb_resbias: bool = True,
    do_id_temp: bool = True,
):
    """3-step pure-static `<tool_args>` calibration on held-out `val_sel` (strictly 2-fold repo-disjoint CV):
    1) Global scalar temperature `tau*` folded into `lm_head.weight` & `head_bias`.
    2) Output-side EB residual `head_bias` `delta_b*` folded directly into `model.head_bias` (0s eval overhead).
    3) Input-side frozen per-token `input_scale[x_t]` fitted on `z_dot * g + b_eff` (matches `_M.logits()` bit-for-bit).
    """
    tau_grid = [
        0.84, 0.88, 0.92, 0.96, 1.00, 1.03, 1.06, 1.09, 1.12, 1.16, 1.20, 1.24,
        1.28, 1.32, 1.37, 1.42, 1.48, 1.54, 1.60, 1.68, 1.76, 1.85,
    ]
    V = int(model.c["vocab"])
    n_t = len(tau_grid)
    was_train = model.training
    model.eval()
    W_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    W = model.effective_lm_head_weight(W_dtype).contiguous()
    b_head = model.head_bias.float() if model.head_bias is not None else None
    eval_len = max(int(seq_len), int(fixed_N_loc))
    pad_np = np.empty(eval_len, dtype=np.int64)

    # Strictly repo-disjoint 2-fold partition over `val_sel` docs
    uniq_r = sorted(set(int(r) for r in doc_rids))
    fold0_r = set(uniq_r[::2])
    doc_folds = [0 if int(r) in fold0_r else 1 for r in doc_rids]
    has_2fold = (len(uniq_r) >= 2) and (0 in doc_folds) and (1 in doc_folds)

    nll_grid = torch.zeros(n_t, dtype=torch.float64, device=device)
    tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)
    h_chunks, tgt_chunks, prev_chunks, fold_chunks = [], [], [], []

    all_wins = _enumerate_sorted_windows(doc_slices, seq_len, doc_folds=doc_folds)
    for T_w, start, prev, w_toks, w_cats, f_id in all_wins[rank::max(1, world)]:
        lo_pos = max(1, prev - start)
        if lo_pos >= T_w:
            continue
        pad_np.fill(bos_id)
        pad_np[:T_w] = w_toks
        if T_w < eval_len:
            DU._pad_tail_2048(pad_np, T_w, eval_len, eos_id)
        ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
        cats_t = torch.from_numpy(w_cats[lo_pos:T_w]).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
        h = model.hidden(ids_1d, cu, mx)

        tgt_all = ids_1d[lo_pos:T_w]
        inp_prev = ids_1d[lo_pos - 1 : T_w - 1]
        valid = (inp_prev != eos_id) & (tgt_all != eos_id)
        idx_a = torch.nonzero(valid & ((cats_t == 6) | (cats_t == 7)), as_tuple=False).squeeze(-1)
        if idx_a.numel() > 0:
            h_a = h[lo_pos - 1 : T_w - 1].index_select(0, idx_a).to(W_dtype)
            tgt_a = tgt_all.index_select(0, idx_a)
            prev_a = inp_prev.index_select(0, idx_a)
            tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
            if has_2fold and (do_eb_resbias or do_id_temp):
                h_chunks.append(h_a)
                tgt_chunks.append(tgt_a)
                prev_chunks.append(prev_a)
                fold_chunks.append(torch.full((tgt_a.numel(),), int(f_id), dtype=torch.uint8, device=device))
            na = tgt_a.numel()
            for c0 in range(0, na, 4096):
                c1 = min(na, c0 + 4096)
                lg = (h_a[c0:c1] @ W.t()).float()
                if b_head is not None:
                    lg = lg + b_head
                tc = tgt_a[c0:c1]
                for ti, tau in enumerate(tau_grid):
                    nll_grid[ti] += F.cross_entropy(lg * (1.0 / tau), tc, reduction="sum").to(torch.float64)

    if use_ddp and world > 1:
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)

    tb = float(tot_bytes[0].item())
    info = {
        "tau": 1.0,
        "val_sel_raw_bpb": float("nan"),
        "val_sel_tau_bpb": float("nan"),
        "eb_applied": False,
        "eb_cfg": None,
        "eb_cv_bpb": float("nan"),
        "eb_cv_delta": 0.0,
        "id_applied": False,
        "id_cfg": None,
        "id_cv_bpb": float("nan"),
        "id_cv_delta": 0.0,
        "id_n_overrides": 0,
    }
    if tb <= 0.0:
        if was_train:
            model.train()
        return info, None, None

    inv_ln2 = 1.0 / math.log(2.0)
    bpbs = [float(x) * inv_ln2 / tb for x in nll_grid.cpu().tolist()]
    bpb_1 = bpbs[tau_grid.index(1.00)]
    best_i = int(np.argmin(bpbs))
    best_tau = float(tau_grid[best_i]) if (bpbs[best_i] < bpb_1 - 1e-5) else 1.0
    bpb_tau = float(bpbs[best_i]) if best_tau != 1.0 else float(bpb_1)
    info["tau"] = best_tau
    info["val_sel_raw_bpb"] = float(bpb_1)
    info["val_sel_tau_bpb"] = bpb_tau

    if best_tau != 1.0:
        inv_t = 1.0 / best_tau
        model.lm_head.weight.mul_(inv_t)
        if model.head_bias is not None:
            model.head_bias.mul_(inv_t)

    W_eff = model.effective_lm_head_weight(W_dtype).contiguous()
    b_eff = model.head_bias.float() if model.head_bias is not None else None

    if len(h_chunks) > 0:
        h_all = torch.cat(h_chunks, dim=0)
        tgt_all_c = torch.cat(tgt_chunks, dim=0)
        prev_all_c = torch.cat(prev_chunks, dim=0)
        fold_all_c = torch.cat(fold_chunks, dim=0)
        n_loc = int(tgt_all_c.numel())
    else:
        h_all = torch.empty((0, W_eff.shape[1]), dtype=W_dtype, device=device)
        tgt_all_c = torch.empty((0,), dtype=torch.long, device=device)
        prev_all_c = torch.empty((0,), dtype=torch.long, device=device)
        fold_all_c = torch.empty((0,), dtype=torch.uint8, device=device)
        n_loc = 0

    # Step 2: Output-side EB residual `head_bias` (strictly 2-fold repo-disjoint CV, folded into `model.head_bias`)
    if do_eb_resbias and has_2fold and (model.head_bias is not None):
        n_emp_f = torch.zeros((2, V), dtype=torch.float64, device=device)
        n_mod_f = torch.zeros((2, V), dtype=torch.float64, device=device)
        n_cnt_f = torch.zeros(2, dtype=torch.float64, device=device)
        for c0 in range(0, n_loc, 4096):
            c1 = min(n_loc, c0 + 4096)
            lg = (h_all[c0:c1] @ W_eff.t()).float() + b_eff
            pr = F.softmax(lg, dim=-1)
            tc = tgt_all_c[c0:c1]
            fc = fold_all_c[c0:c1]
            for f_i in (0, 1):
                mf = (fc == f_i)
                if mf.any():
                    n_cnt_f[f_i] += float(mf.sum().item())
                    n_emp_f[f_i] += torch.bincount(tc[mf], minlength=V).to(torch.float64)
                    n_mod_f[f_i] += pr[mf].sum(dim=0, dtype=torch.float64)
        if use_ddp and world > 1:
            dist.all_reduce(n_emp_f, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_mod_f, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_cnt_f, op=dist.ReduceOp.SUM)

        if float(n_cnt_f[0].item()) > 0.0 and float(n_cnt_f[1].item()) > 0.0:
            kappas = (20.0, 60.0, 150.0, 400.0)
            gammas = (0.0, 0.08, 0.15, 0.25, 0.40, 0.65, 1.00)

            def _eb_db(ne, nm, N_tot, kappa):
                p_mod = (nm / max(1.0, N_tot)).clamp_min(1e-9)
                prior = float(kappa) * p_mod
                return (torch.log((ne + prior).clamp_min(1e-9)) - torch.log((nm + prior).clamp_min(1e-9))).clamp(-1.5, 1.5).float()

            db_pair = [
                (_eb_db(n_emp_f[0], n_mod_f[0], float(n_cnt_f[0].item()), kp),
                 _eb_db(n_emp_f[1], n_mod_f[1], float(n_cnt_f[1].item()), kp))
                for kp in kappas
            ]
            cv_nll = torch.zeros((len(kappas), len(gammas)), dtype=torch.float64, device=device)
            for c0 in range(0, n_loc, 4096):
                c1 = min(n_loc, c0 + 4096)
                lg = (h_all[c0:c1] @ W_eff.t()).float() + b_eff
                tc = tgt_all_c[c0:c1]
                fc = fold_all_c[c0:c1]
                m0 = (fc == 0)
                m1 = (fc == 1)
                for ki in range(len(kappas)):
                    db0, db1 = db_pair[ki]
                    for gi, gm in enumerate(gammas):
                        if gm == 0.0:
                            if ki == 0:
                                cv_nll[ki, gi] += F.cross_entropy(lg, tc, reduction="sum").to(torch.float64)
                        else:
                            if m1.any():
                                cv_nll[ki, gi] += F.cross_entropy(lg[m1] + gm * db0, tc[m1], reduction="sum").to(torch.float64)
                            if m0.any():
                                cv_nll[ki, gi] += F.cross_entropy(lg[m0] + gm * db1, tc[m0], reduction="sum").to(torch.float64)
            if use_ddp and world > 1:
                dist.all_reduce(cv_nll, op=dist.ReduceOp.SUM)
            cv_cpu = cv_nll.cpu().numpy()
            base_cv = float(cv_cpu[0, 0]) * inv_ln2 / tb
            best_cv = base_cv
            best_kg = (0.0, kappas[0])
            for ki, kp in enumerate(kappas):
                for gi, gm in enumerate(gammas):
                    if gm == 0.0:
                        continue
                    v_bpb = float(cv_cpu[ki, gi]) * inv_ln2 / tb
                    if v_bpb < best_cv:
                        best_cv = v_bpb
                        best_kg = (float(gm), float(kp))
            info["eb_cv_bpb"] = best_cv
            info["eb_cv_delta"] = best_cv - base_cv
            if best_kg[0] > 0.0 and (base_cv - best_cv) >= 1e-4:
                db_full = best_kg[0] * _eb_db(
                    n_emp_f[0] + n_emp_f[1], n_mod_f[0] + n_mod_f[1],
                    float((n_cnt_f[0] + n_cnt_f[1]).item()), best_kg[1],
                )
                model.head_bias.add_(db_full.to(model.head_bias.dtype))
                b_eff = model.head_bias.float()
                info["eb_applied"] = True
                info["eb_cfg"] = {"gamma": best_kg[0], "kappa": best_kg[1]}

    # Step 3: Input-side frozen per-input-token scale `s[x_t]` fitted on `z_dot * g + b_eff` (matches `_M.logits()`!)
    frozen_input_scale = None
    input_scale_gpu = None
    if do_id_temp and has_2fold:
        id_grid = [0.76, 0.81, 0.86, 0.91, 0.95, 1.00, 1.05, 1.09, 1.14, 1.20, 1.26]
        g_one_idx = id_grid.index(1.00)
        G = len(id_grid)
        id_nll = torch.zeros((2, G, V), dtype=torch.float64, device=device)
        id_cnt = torch.zeros((2, V), dtype=torch.float64, device=device)
        glob_nll = torch.zeros((2, G), dtype=torch.float64, device=device)
        for c0 in range(0, n_loc, 4096):
            c1 = min(n_loc, c0 + 4096)
            z_dot = (h_all[c0:c1] @ W_eff.t()).float()
            tc = tgt_all_c[c0:c1]
            pc = prev_all_c[c0:c1]
            fc = fold_all_c[c0:c1]
            for f_i in (0, 1):
                mf = (fc == f_i)
                if not mf.any():
                    continue
                zd_f = z_dot[mf]
                tc_f = tc[mf]
                pc_f = pc[mf]
                id_cnt[f_i] += torch.bincount(pc_f, minlength=V).to(torch.float64)
                for gi, g_val in enumerate(id_grid):
                    lg_g = zd_f * g_val
                    if b_eff is not None:
                        lg_g = lg_g + b_eff
                    nll_tok = F.cross_entropy(lg_g, tc_f, reduction="none").to(torch.float64)
                    glob_nll[f_i, gi] += nll_tok.sum()
                    id_nll[f_i, gi].scatter_add_(0, pc_f, nll_tok)
        if use_ddp and world > 1:
            dist.all_reduce(id_nll, op=dist.ReduceOp.SUM)
            dist.all_reduce(id_cnt, op=dist.ReduceOp.SUM)
            dist.all_reduce(glob_nll, op=dist.ReduceOp.SUM)

        n0_tot = float(id_cnt[0].sum().item())
        n1_tot = float(id_cnt[1].sum().item())
        if n0_tot > 0.0 and n1_tot > 0.0:
            id_nll_c = id_nll.cpu()
            id_cnt_c = id_cnt.cpu()
            glob_mean_c = torch.stack([glob_nll[0].cpu() / n0_tot, glob_nll[1].cpu() / n1_tot], dim=0)
            grid_t = torch.tensor(id_grid, dtype=torch.float32)

            def _pick_gi(nll_gv, cnt_v, gmean_g, prior_n, min_cnt):
                eb = nll_gv + float(prior_n) * gmean_g[:, None]
                gi_best = eb.argmin(dim=0)
                return torch.where(cnt_v >= float(min_cnt), gi_best, torch.full_like(gi_best, g_one_idx))

            base_id_cv = float((glob_nll[0, g_one_idx] + glob_nll[1, g_one_idx]).item()) * inv_ln2 / tb
            best_p_cv = base_id_cv
            best_pm = (64.0, 8)
            for prior_n in (16.0, 32.0, 64.0, 128.0, 256.0, 512.0):
                for min_cnt in (8, 16):
                    gi0 = _pick_gi(id_nll_c[0], id_cnt_c[0], glob_mean_c[0], prior_n, min_cnt)
                    gi1 = _pick_gi(id_nll_c[1], id_cnt_c[1], glob_mean_c[1], prior_n, min_cnt)
                    ar = torch.arange(V)
                    cv_sum = float((id_nll_c[1, gi0, ar].sum() + id_nll_c[0, gi1, ar].sum()).item())
                    cv_bpb = cv_sum * inv_ln2 / tb
                    if cv_bpb < best_p_cv:
                        best_p_cv = cv_bpb
                        best_pm = (float(prior_n), int(min_cnt))

            # Verify continuous alpha shrinkage `(0.5, 0.75, 1.0)` on best `(prior_n, min_cnt)`
            prior_s, minc_s = best_pm
            m0_raw = grid_t[_pick_gi(id_nll_c[0], id_cnt_c[0], glob_mean_c[0], prior_s, minc_s)].to(device)
            m1_raw = grid_t[_pick_gi(id_nll_c[1], id_cnt_c[1], glob_mean_c[1], prior_s, minc_s)].to(device)
            alphas = (0.5, 0.75, 1.0)
            a_nll = torch.zeros(len(alphas), dtype=torch.float64, device=device)
            for c0 in range(0, n_loc, 4096):
                c1 = min(n_loc, c0 + 4096)
                z_dot = (h_all[c0:c1] @ W_eff.t()).float()
                tc = tgt_all_c[c0:c1]
                pc = prev_all_c[c0:c1]
                fc = fold_all_c[c0:c1]
                m0 = (fc == 0)
                m1 = (fc == 1)
                for ai, al in enumerate(alphas):
                    if m1.any():
                        s = (1.0 + al * (m0_raw.index_select(0, pc[m1]) - 1.0)).unsqueeze(-1)
                        lg_a = z_dot[m1] * s + (b_eff if b_eff is not None else 0.0)
                        a_nll[ai] += F.cross_entropy(lg_a, tc[m1], reduction="sum").to(torch.float64)
                    if m0.any():
                        s = (1.0 + al * (m1_raw.index_select(0, pc[m0]) - 1.0)).unsqueeze(-1)
                        lg_a = z_dot[m0] * s + (b_eff if b_eff is not None else 0.0)
                        a_nll[ai] += F.cross_entropy(lg_a, tc[m0], reduction="sum").to(torch.float64)
            if use_ddp and world > 1:
                dist.all_reduce(a_nll, op=dist.ReduceOp.SUM)
            a_bpbs = [float(x) * inv_ln2 / tb for x in a_nll.cpu().tolist()]
            best_ai = int(np.argmin(a_bpbs))
            best_id_cv = float(a_bpbs[best_ai])
            best_alpha = float(alphas[best_ai])
            info["id_cv_bpb"] = best_id_cv
            info["id_cv_delta"] = best_id_cv - base_id_cv
            if (base_id_cv - best_id_cv) >= 1e-4:
                nll_tot_c = id_nll_c[0] + id_nll_c[1]
                cnt_tot_c = id_cnt_c[0] + id_cnt_c[1]
                gmean_tot_c = (glob_nll[0].cpu() + glob_nll[1].cpu()) / (n0_tot + n1_tot)
                gi_full = _pick_gi(nll_tot_c, cnt_tot_c, gmean_tot_c, prior_s, minc_s)
                scale_full = (1.0 + best_alpha * (grid_t[gi_full] - 1.0)).clamp(0.75, 1.26)
                overrides = [
                    [int(tid), round(float(val), 5)]
                    for tid, val in enumerate(scale_full.tolist())
                    if abs(float(val) - 1.0) >= 1e-4
                ]
                if overrides:
                    frozen_input_scale = {"base": 1.0, "overrides": overrides}
                    tbl = torch.ones(V, dtype=torch.float32)
                    for tid, val in overrides:
                        tbl[tid] = val
                    input_scale_gpu = tbl.to(device)
                    info["id_applied"] = True
                    info["id_cfg"] = {"alpha": best_alpha, "prior_n": prior_s, "min_cnt": minc_s}
                    info["id_n_overrides"] = len(overrides)

    if was_train:
        model.train()
    return info, frozen_input_scale, input_scale_gpu


def compute_head_marginal_bias(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    holdout_set,
    V: int,
    eos_id: int,
    mode: str,
    cat_weights: np.ndarray,
    alpha: float = 0.85,
    eps: float = 0.111111,
    prior_mass: float = 8.0,
    max_docs: int = 4096,
    seed: int = 0,
    repos_arr=None,
    repo_bal: bool = False,
) -> np.ndarray:
    """Computes corpus-size-invariant LSE=0 smoothed log-marginal prior over non-holdout `/data/train` (`< 0.2s`).
    For `mode == 'mix'`: `q = (1 - eps) * ((1 - alpha) * p_lw + alpha * p_ao) + eps / V`, shifted to `logsumexp == 0`.
    """
    n_sess = int(offs.shape[0])
    cand = [i for i in range(n_sess) if i not in holdout_set and int(offs[i, 1] - offs[i, 0]) >= 4]
    if not cand:
        return np.zeros(V, dtype=np.float32)
    if len(cand) > max_docs:
        rng = np.random.default_rng(int(seed) + 4242)
        pick = np.sort(rng.choice(len(cand), size=max_docs, replace=False))
        cand = [cand[int(j)] for j in pick]

    if repo_bal and repos_arr is not None:
        from collections import Counter
        rc = Counter(str(repos_arr[i]) for i in cand if repos_arr[i])
        doc_weights = [
            (1.0 / math.sqrt(max(1, rc.get(str(repos_arr[i]), 1)))) if repos_arr[i] else 1.0
            for i in cand
        ]
    else:
        doc_weights = [1.0] * len(cand)

    need_lw = mode in ("loss_weighted", "mix")
    need_ao = mode in ("args_only", "mix")
    counts_lw = np.zeros(V, dtype=np.float64) if need_lw else None
    counts_ao = np.zeros(V, dtype=np.float64) if need_ao else None
    w_lut = np.asarray(cat_weights, dtype=np.float64)
    for s_idx, dw in zip(cand, doc_weights):
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        ids_s = np.asarray(toks[slo:shi], dtype=np.int64)
        tgt = ids_s[1:]
        valid = (ids_s[:-1] != eos_id) & (tgt != eos_id) & (tgt >= 0) & (tgt < V)
        if not np.any(valid):
            continue
        ct = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.int64)
        if need_ao:
            m_ao = valid & ((ct == 6) | (ct == 7))
            if np.any(m_ao):
                counts_ao += dw * np.bincount(tgt[m_ao], minlength=V)
        if need_lw:
            t_v = tgt[valid]
            c_v = np.clip(ct[valid], 0, len(w_lut) - 1)
            w_v = w_lut[c_v] * dw
            m_pos = w_v > 0.0
            if np.any(m_pos):
                counts_lw += np.bincount(t_v[m_pos], weights=w_v[m_pos], minlength=V)

    eps_c = max(0.0, min(1.0, float(eps)))
    if mode == "mix":
        tot_lw = float(counts_lw.sum())
        tot_ao = float(counts_ao.sum())
        if tot_lw <= 0.0 and tot_ao <= 0.0:
            return np.full(V, -math.log(max(1, V)), dtype=np.float32)
        p_lw = (counts_lw / tot_lw) if tot_lw > 0.0 else np.full(V, 1.0 / float(V), dtype=np.float64)
        p_ao = (counts_ao / tot_ao) if tot_ao > 0.0 else p_lw
        a_c = max(0.0, min(1.0, float(alpha)))
        p_emp = (1.0 - a_c) * p_lw + a_c * p_ao
        probs = (1.0 - eps_c) * p_emp + eps_c / float(V)
    else:
        counts = counts_ao if mode == "args_only" else counts_lw
        tot = float(counts.sum())
        if tot <= 0.0:
            return np.full(V, -math.log(max(1, V)), dtype=np.float32)
        if eps_c > 0.0:
            probs = (1.0 - eps_c) * (counts / tot) + eps_c / float(V)
        else:
            pm = max(1e-6, float(prior_mass))
            probs = (counts + pm / float(V)) / (tot + pm)

    bias = np.log(np.maximum(probs, 1e-12))
    # Shift so logsumexp(bias) == 0.0 exactly (aligned with z_loss minimum at LSE=0)
    m_b = float(bias.max())
    lse_b = m_b + float(np.log(np.sum(np.exp(bias - m_b))))
    bias -= lse_b
    return bias.astype(np.float32)


def _reg_decay_scale(t_frac: float, start: float, end: float, min_frac: float = 0.0) -> float:
    mf = float(min_frac)
    if t_frac <= start:
        return 1.0
    if t_frac >= end:
        return mf
    p = max(0.0, min(1.0, (t_frac - start) / max(1e-6, end - start)))
    return mf + (1.0 - mf) * (1.0 - p)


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
    t_wall0 = _T0_WALL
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

    # ------------------------------------------------------------------ 1. Load source tokens + AsyncMetadataScanner
    t_setup0 = time.perf_counter()
    train_dir = DU.resolve_train_dir(args.data)
    src_toks, src_offs = DU.load_source_tokens(train_dir)
    n_src_docs = len(src_offs)
    src_tok_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
    )
    src_dec = DU.SourceDecoder(src_tok_path)

    n_orig_docs = n_src_docs
    meta_scanner = None
    if rank == 0:
        _meta_to = min(float(args.meta_timeout_s), 45.0) if bool(args.sub10_proxy) else float(args.meta_timeout_s)
        meta_scanner = DU.AsyncMetadataScanner(train_dir, expected_n=n_orig_docs, timeout_s=_meta_to)

    sub10_idx_sel = None
    sub10_fast_repos = None
    if bool(args.sub10_proxy):
        t_s10 = time.perf_counter()
        sub10_pkg = None
        if rank == 0:
            all_rk = DU.extract_exact_repo_keys_parallel(src_toks, src_offs, src_dec, max_workers=16)
            sub10_idx = np.array(
                [i for i, r in enumerate(all_rk) if r and hashlib.sha1(r.encode("utf-8")).hexdigest().endswith("0")],
                dtype=np.int64,
            )
            if len(sub10_idx) >= 32:
                sub10_repos = [all_rk[int(i)] for i in sub10_idx]
                sub10_toks_n = int(np.sum(src_offs[sub10_idx, 1] - src_offs[sub10_idx, 0]))
                print(
                    f"[sub10_proxy] Step-0 exact tokens.bin filter in {time.perf_counter() - t_s10:.2f}s: "
                    f"{len(sub10_idx):,}/{n_src_docs:,} sessions ({sub10_toks_n / 1e6:.2f}M toks, "
                    f"{len(set(sub10_repos))} unique repos)",
                    flush=True,
                )
                sub10_pkg = (sub10_idx, sub10_repos)
            else:
                print(
                    f"[sub10_proxy] <32 matching /workspace/ repo docs ({len(sub10_idx)}/{n_src_docs}); "
                    f"keeping full synthetic/small corpus",
                    flush=True,
                )
        sub10_pkg = _bcast_obj(sub10_pkg, rank, use_ddp)
        if sub10_pkg is not None:
            sub10_idx_sel, sub10_fast_repos = sub10_pkg
            src_offs = src_offs[sub10_idx_sel].copy()
            n_src_docs = len(src_offs)

    # ------------------------------------------------------------------ 2. Fit CopyTikTok (rank 0) & broadcast
    t_bpe0 = time.perf_counter()
    custom_tok_path = os.path.join(args.out, "custom_tok.json")
    if rank == 0:
        ctok = DU.fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            compress_system_body=bool(args.compress_system_body),
            strip_sys_bpe=bool(args.sys_macro_strip_bpe),
        )
        ctok.save(custom_tok_path)
        print(
            f"[setup] CopyTikTok fitted V={ctok.vocab_size} sys_bodies={len(ctok.system_bodies)} in {time.perf_counter() - t_bpe0:.2f}s",
            flush=True,
        )
    if use_ddp:
        dist.barrier()
    ctok = M.CopyTikTok.load(custom_tok_path)

    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    eot_id_raw = ctok.token_to_id("<|eot_id|>")
    eot_id = int(eot_id_raw) if eot_id_raw is not None else -1
    V = int(ctok.vocab_size)

    # ------------------------------------------------------------------ 3. Parallel retokenize + AtomicThink + IBD-Mask pretag
    toks, offs, doc_indices, tmp_dir, retok_stats = DU.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    tagger = DU.ToolArgsTokenTagger(ctok, ibd_mask=bool(args.ibd_mask))
    cats_mmap, pretag_s = DU.pretag_corpus_parallel(
        toks, offs, tagger, eos_id, tmp_dir, rank, world, use_ddp
    )
    arg_blk_shift = 8 if int(args.seq_len) >= 1024 else 4
    arg_blk_ps = (
        DU.build_arg_blk_ps(cats_mmap, blk=(1 << arg_blk_shift))
        if (int(args.argdense_k) > 1 or float(args.argdense_prop_alpha) > 0.0)
        and (bool(args.main_one_win) or bool(args.cool_one_win))
        else None
    )
    if rank == 0:
        print(
            f"[setup] retok={retok_stats['retok_s']:.2f}s ({retok_stats['total_toks']:,} toks, "
            f"{retok_stats['cal_mb_s_per_rank']:.1f} MB/s/r) | pretag={pretag_s:.2f}s (ibd_mask={bool(args.ibd_mask)})",
            flush=True,
        )

    # ------------------------------------------------------------------ 4. Join AsyncMetadataScanner + Build Disjoint Splits & Plans
    meta = None
    if rank == 0:
        meta, meta_s, meta_err = meta_scanner.join() if meta_scanner is not None else (None, 0.0, "disabled")
        if meta is not None and sub10_idx_sel is not None:
            res_a, rep_a, inst_a = meta[:3]
            lang_a = meta[3] if len(meta) >= 5 else [""] * len(res_a)
            src_a = meta[4] if len(meta) >= 5 else [""] * len(res_a)
            if len(res_a) > int(np.max(sub10_idx_sel)):
                rep_sub = [
                    (rep_a[int(j)] or (sub10_fast_repos[k] if sub10_fast_repos is not None else ""))
                    for k, j in enumerate(sub10_idx_sel)
                ]
                meta = (
                    res_a[sub10_idx_sel], rep_sub,
                    [inst_a[int(j)] for j in sub10_idx_sel],
                    [lang_a[int(j)] for j in sub10_idx_sel],
                    [src_a[int(j)] for j in sub10_idx_sel],
                )
            else:
                meta = None
        if meta is None and sub10_fast_repos is not None:
            n_sub = len(sub10_fast_repos)
            meta = (np.full(n_sub, -1, dtype=np.int8), sub10_fast_repos, [""] * n_sub, [""] * n_sub, [""] * n_sub)
            meta_err = None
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

    if rank == 0:
        prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DU.compute_prompt_hashes_and_shards(
            toks, offs, tagger, n_shards=args.stratify_shards, seed=args.seed
        )
        n_tot_hold = int(args.val_sel_docs) + int(args.unseen_val_docs)
        all_hold = DU.pick_unseen_holdout_docs(
            offs, meta, prompt_hashes, k_holdout=n_tot_hold, seed=args.seed, seq_len=args.seq_len,
            prefer_resolved=True, strict_rc2_cap=bool(args.sub10_proxy),
        )
        rng_split = np.random.default_rng((args.seed, 99199))
        hold_perm = list(all_hold)
        rng_split.shuffle(hold_perm)
        val_sel_idx = sorted(hold_perm[: int(args.val_sel_docs)])
        unseen_val_idx = sorted(hold_perm[int(args.val_sel_docs) : int(args.val_sel_docs) + int(args.unseen_val_docs)])
        holdout_set = set(all_hold)
        if meta is not None:
            hold_repos_set = {meta[1][i] for i in holdout_set if meta[1][i]}
            train_exclude_set = set(holdout_set) | {i for i, r in enumerate(meta[1]) if r and r in hold_repos_set}
        else:
            train_exclude_set = set(holdout_set)

        p_inc_main, repo_ids_main, plan_main_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, train_exclude_set, T=args.seq_len,
            one_win_per_sess=bool(args.main_one_win), tier_a_frac=args.main_tier_a_frac,
            repo_alpha=args.main_repo_alpha, res0_rel=args.main_res0_rel,
            dup_rel=args.main_dup_rel, sampler_mode=args.sampler_mode, res1_dup_rel=args.main_res1_dup_rel,
        )
        p_inc_cool, repo_ids_cool, plan_cool_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, train_exclude_set, T=args.seq_len,
            one_win_per_sess=bool(args.cool_one_win), tier_a_frac=args.cool_tier_a_frac,
            repo_alpha=args.cool_repo_alpha, res0_rel=args.cool_res0_rel,
            dup_rel=args.cool_dup_rel, sampler_mode=args.sampler_mode, res1_dup_rel=args.cool_res1_dup_rel,
        )

        if bool(args.sub10_proxy) and (sub10_fast_repos is None) and (meta is not None):
            repos_arr0 = meta[1]
            keep_sub10 = np.array(
                [bool(r) and hashlib.sha1(str(r).encode("utf-8")).hexdigest().endswith("0") for r in repos_arr0],
                dtype=bool,
            )
            if int(keep_sub10.sum()) >= 32:
                p_inc_main = np.where(keep_sub10, p_inc_main, 0.0).astype(np.float32)
                p_inc_cool = np.where(keep_sub10, p_inc_cool, 0.0).astype(np.float32)

        lens = offs[:, 1] - offs[:, 0]
        min_l = int(max(512, min(args.seq_len // 2, float(np.quantile(lens, 0.15)))))
        max_l = int(max(args.seq_len, float(np.quantile(lens, 0.90))))
        if meta is not None and np.any(meta[0] == 1):
            res_a0 = meta[0]
            seen_cands = [
                i for i in range(len(offs))
                if (i not in train_exclude_set) and (int(res_a0[i]) == 1) and (p_inc_main[i] >= 0.99) and (min_l <= lens[i] <= max_l)
            ]
        else:
            seen_cands = []
        if len(seen_cands) < int(args.seen_train_docs):
            seen_cands = [
                i for i in range(len(offs))
                if (i not in train_exclude_set) and (p_inc_main[i] >= 0.99) and (min_l <= lens[i] <= max_l)
            ]
        if len(seen_cands) < int(args.seen_train_docs):
            seen_cands = [i for i in range(len(offs)) if (i not in train_exclude_set) and (p_inc_main[i] > 0.5)]
        rng_seen = np.random.default_rng((args.seed, 314159))
        rng_seen.shuffle(seen_cands)
        seen_train_idx = sorted(int(x) for x in seen_cands[: int(args.seen_train_docs)])

        repo_overlap = 0
        hold_repos_canon = set()
        train_all_repos_canon = set()
        train_res0_only_canon = set()
        if meta is not None:
            res_arr_m, repos_arr, _ = meta[:3]
            hold_repos = set(repos_arr[i] for i in holdout_set if repos_arr[i])
            train_repos = set(
                repos_arr[i] for i in range(len(offs))
                if (i not in train_exclude_set) and (p_inc_main[i] > 0.0) and repos_arr[i]
            )
            repo_overlap = len(hold_repos & train_repos)
            hold_repos_canon = {EBN.canon_repo(r) for r in hold_repos if r}
            hold_repos_canon.discard("")
            res1_c = set()
            all_c = set()
            for i_m, r_m in enumerate(repos_arr):
                if not r_m:
                    continue
                cr = EBN.canon_repo(r_m)
                if not cr:
                    continue
                all_c.add(cr)
                if int(res_arr_m[i_m]) == 1:
                    res1_c.add(cr)
            train_all_repos_canon = all_c
            train_res0_only_canon = all_c - res1_c

        t_uc0 = time.perf_counter()
        if bool(args.extra_dedup_train_res1) and args.extra_families != "none" and args.extra_p_max > 0.0:
            res_for_crc = meta[0] if (meta is not None and np.any(meta[0] == 1)) else None
            train_res1_user_crcs = DU.compute_train_user_crcs(toks, offs, tagger, res_arr=res_for_crc)
            print(
                f"[extra] train_res1_user_crcs={len(train_res1_user_crcs):,} in {time.perf_counter() - t_uc0:.2f}s",
                flush=True,
            )
        else:
            train_res1_user_crcs = np.zeros(0, dtype=np.uint32)

        split_pkg = (
            sess_hashes, shard_of, eff_shards,
            val_sel_idx, unseen_val_idx, seen_train_idx, train_exclude_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            repo_overlap,
            sorted(hold_repos_canon), sorted(train_all_repos_canon), sorted(train_res0_only_canon),
            train_res1_user_crcs,
        )
        print(
            f"[plan] val_sel={len(val_sel_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
            f"excluded={len(train_exclude_set)} holdout_repo_overlap={repo_overlap}",
            flush=True,
        )
        print(
            f"[plan] main({plan_main_stats.get('mode','?')}): exp_kept={plan_main_stats['exp_kept_B']:.4f}B/{plan_main_stats['tot_eff_B']:.4f}B "
            f"res1={plan_main_stats.get('res1_tok_share',-1):.3f} | "
            f"cool({plan_cool_stats.get('mode','?')}): exp_kept={plan_cool_stats['exp_kept_B']:.4f}B/{plan_cool_stats['tot_eff_B']:.4f}B",
            flush=True,
        )
    else:
        split_pkg = None

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_canon_list, train_all_repos_canon_list, train_res0_only_canon_list,
        train_res1_user_crcs,
    ) = _bcast_obj(split_pkg, rank, use_ddp)
    hold_repos_canon = set(hold_repos_canon_list)
    train_all_repos_canon = set(train_all_repos_canon_list)
    train_res0_only_canon = set(train_res0_only_canon_list)

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    val_sel_rids = [
        (int(repo_ids_main[s_idx]) if int(repo_ids_main[s_idx]) >= 0 else -(int(s_idx) + 1))
        for s_idx in val_sel_idx
        if int(offs[s_idx, 1] - offs[s_idx, 0]) >= 4
    ]
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)

    # ------------------------------------------------------------------ 5. Build Inkling 2 Mini + Group D Kernels + DualSurface + MuonH
    hd = int(args.head_dim)
    d_rel = int(args.d_rel)
    model_cfg = dict(
        M.CONFIG,
        vocab=int(V),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        eot_id=int(eot_id),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=hd,
        seq_len=int(args.seq_len),
        sliding_window_size=int(args.sliding_window),
        d_rel=d_rel,
        rel_extent=int(args.rel_extent),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        loop_num_passes=int(args.loop_passes),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        indep_head_init=bool(args.indep_head_init),
        use_smear=bool(args.use_smear),
        sublayer_scale=bool(args.sublayer_scale),
        attn_res_scale=float(args.attn_res_scale),
        mlp_res_scale=float(args.mlp_res_scale),
        mlp_x0_scale=float(args.mlp_x0_scale),
        mlp_x0_learnable=bool(args.mlp_x0_learnable),
        v_x0_scale=float(args.v_x0_scale),
        v_x0_learnable=bool(args.v_x0_learnable),
        ar_reset_boundary=bool(args.ar_reset_boundary),
        full_attn_period=int(args.full_attn_period),
        full_attn_offset=int(args.full_attn_offset),
        use_lexmix_v=bool(args.use_lexmix_v),
        ve_every=int(args.ve_every),
        ve_bias_init=float(args.ve_bias_init),
        use_fourier=bool(args.use_fourier),
        fourier_near=int(args.fourier_near),
        fourier_nfreq=int(args.fourier_nfreq),
        use_hydra_mem=bool(args.use_hydra_mem),
        hydra_source0=bool(args.hydra_source0),
        hydra_rows=int(args.hydra_rows),
        hydra_head_dim=int(args.hydra_head_dim),
        hydra_heads=int(args.hydra_heads),
        use_head_bias=(args.head_marginal != "none"),
        eps=1e-6,
    )

    M.patch_train_kernels(use_split_ckpt=bool(args.use_split_ckpt), split_far=bool(args.split_far))
    if device.type == "cuda":
        if getattr(M, "_AR2", None) is None:
            raise RuntimeError("CUDA training requires inkling_attnres_v2 (_AR2)")
        if bool(args.use_fourier) and getattr(M, "_FOURIER_ATTN", None) is None:
            raise RuntimeError("CUDA Fourier attention requires inkling_attn_fourier (_FOURIER_ATTN)")
    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    model = M.Inkling2Mini(model_cfg).to(device)
    model.init_weights(seed=args.seed, indep_head=bool(args.indep_head_init))
    if args.head_marginal != "none" and model.head_bias is not None:
        t_hm0 = time.perf_counter()
        if rank == 0:
            hm_w = np.array([
                args.w_tool, args.w_sys, args.w_user, args.w_think, w_reply, w_tc_shell,
                args.w_args_synth, args.w_args_copy, args.w_copy_src, args.w_tool * args.w_dup_resp_mult,
            ], dtype=np.float64)
            hb_np = compute_head_marginal_bias(
                toks, cats_mmap, offs, train_exclude_set, V, eos_id,
                mode=args.head_marginal, cat_weights=hm_w,
                alpha=float(args.head_marginal_alpha),
                eps=float(args.head_marginal_eps),
                prior_mass=float(args.head_marginal_mass), seed=args.seed,
                repos_arr=(meta[1] if meta is not None else None),
                repo_bal=bool(args.head_marginal_repo_bal),
            )
            model.head_bias.copy_(torch.from_numpy(hb_np).to(device=device, dtype=torch.float32))
            print(
                f"[head_marginal] mode={args.head_marginal} alpha={args.head_marginal_alpha:.2f} "
                f"eps={args.head_marginal_eps:.4f} "
                f"range=[{float(hb_np.min()):.2f}, {float(hb_np.max()):.2f}] std={float(hb_np.std()):.2f} "
                f"in {time.perf_counter() - t_hm0:.2f}s",
                flush=True,
            )
        if use_ddp and world > 1:
            dist.broadcast(model.head_bias, src=0)
    if use_ddp and world > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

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
        model.set_surface_owners(emb_surf_owners, head_surf_owners)
        if rank == 0:
            ratios = [float(is_owner_np[c].mean()) for c in range(4)]
            print(
                f"[dual_surface] in={use_in_surf} head={use_head_surf} "
                f"unique_owner_frac=[priv={ratios[0]:.3f}, canon={ratios[1]:.3f}, pre3={ratios[2]:.3f}, suf3={ratios[3]:.3f}]",
                flush=True,
            )

    p_counts = model.param_counts()
    n_params = int(p_counts["total_params"])
    layer_windows = model.logical_windows()
    if rank == 0:
        print(
            f"[model] VE-Free Inkling 2 Mini {args.layers}L (loop [{args.loop_start}:{args.loop_end}]x{args.loop_passes} "
            f"= {len(layer_windows)} visits) x {args.hidden}D (inter={args.mlp_dim}) V={V} "
            f"phys={n_params / 1e6:.2f}M logical_non_emb={p_counts['logical_non_embed_activations'] / 1e6:.2f}M "
            f"attn_s={args.attn_res_scale:.2f} mlp_s={args.mlp_res_scale:.2f} "
            f"mlp_x0={args.mlp_x0_scale:.2f}(learn={int(bool(args.mlp_x0_learnable))}) "
            f"v_x0={args.v_x0_scale:.2f}(learn={int(bool(args.v_x0_learnable))}) "
            f"ar_reset={int(bool(args.ar_reset_boundary))} "
            f"windows={layer_windows[:6]}...",
            flush=True,
        )

    opt = OZ.ShardedInklingMuonH(
        model, rank=rank, world=world,
        momentum=0.95, beta1=0.90, beta2=0.98, muon_beta2=0.95,
        horizon_b2=bool(args.horizon_b2),
        eps=1e-8, max_grad_norm=1.0, mom_warm_steps=150,
        emb_wd=float(args.emb_wd),
        adamc_wd=bool(args.adamc_wd),
        cooldown_b2=float(args.cooldown_b2),
        cooldown_muon_b2=float(args.cooldown_muon_b2),
        head_row_eq=float(args.head_row_eq),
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

    # Inkling 2 Mini width-aware MuonH/AdamW LR scaling (`sqrt(512/D)` from reference `0.02 / 0.008` at `D=512`)
    base_scale = math.sqrt(512.0 / float(args.hidden)) * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    adam_lr_ratio = 0.40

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

    # 20-category lookup tables on GPU (`0..9` = /data/train, `10..19` = extra/ with ExtraRoleGate + EmptyArgsMask)
    ex_rg = bool(args.extra_role_gate)
    ex_arg = float(args.extra_args_mult) if ex_rg else 1.0
    ex_off = float(args.extra_offpol_mult) if ex_rg else 1.0
    ex_ctx = float(args.extra_ctx_mult) if ex_rg else 1.0
    ex_sys = 0.0 if ex_rg else 1.0
    ex_mtp_tc = 0.10 if ex_rg else 0.45

    w_dead_lut = torch.tensor(
        [
            args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_tool * args.w_dup_resp_mult,
            args.w_tool * ex_ctx, 0.0, 0.0, args.w_think * ex_off, 0.0, 0.0, 0.0, 0.0, 0.0,
            args.w_tool * args.w_dup_resp_mult * ex_ctx,
        ],
        dtype=torch.float32, device=device,
    )
    w_ctx_lut = torch.tensor(
        [
            0.0, 0.0, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, args.w_user * ex_ctx, 0.0, w_reply * ex_off, w_tc_shell * ex_off, 0.0, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_sys_lut = torch.tensor(
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_sys, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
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
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_arg, 0.0, 0.0, 0.0],
        dtype=torch.float32, device=device,
    )
    w_copy_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_arg, 0.0, 0.0],
        dtype=torch.float32, device=device,
    )
    mtp_cat_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 0.30, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, ex_mtp_tc, 1.0, 1.0, 0.30, 0.0,
        ],
        dtype=torch.float32, device=device,
    )

    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    n_conj_pairs = int((tagger.phi_arr >= 0).sum())
    has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
    if bool(args.ctx_homo_conj):
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True, False] * 2,
            dtype=torch.bool, device=device,
        )
    else:
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True, False] * 2,
            dtype=torch.bool, device=device,
        )

    pb_lens_gpu = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------ 6. Two-Phase Curriculum Loaders + Constant fixed_N_loc
    force_one = (args.sampler_mode == "sr37")
    resampler_main = DU.GoldenEpochResampler(
        p_inc_main, repo_ids_main, holdout_set, seed=args.seed, force_one_per_repo=force_one
    )
    resampler_cool = DU.GoldenEpochResampler(
        p_inc_cool, repo_ids_cool, holdout_set, seed=args.seed + 50000, force_one_per_repo=force_one
    )
    epoch_cache_main = {}
    epoch_cache_cool = {}

    def pack_main(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_main, sess_hashes,
            one_win_per_sess=bool(args.main_one_win), ctx_warmup=args.ctx_warmup,
            epoch=ep, layer_windows=layer_windows, window_jitter=bool(args.main_window_jitter),
            golden_part_tile=bool(args.golden_part_tile),
            arg_blk_ps=arg_blk_ps, argdense_k=int(args.argdense_k), arg_blk_shift=arg_blk_shift,
            argdense_prop_alpha=float(args.argdense_prop_alpha),
        )

    def pack_cool(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
            one_win_per_sess=bool(args.cool_one_win), ctx_warmup=args.ctx_warmup,
            epoch=ep, layer_windows=layer_windows, window_jitter=False,
            golden_part_tile=bool(args.golden_part_tile),
            arg_blk_ps=arg_blk_ps, argdense_k=int(args.argdense_k), arg_blk_shift=arg_blk_shift,
            argdense_prop_alpha=float(args.argdense_prop_alpha),
        )

    base_B = max(world, int(args.batch))
    base_T = int(args.seq_len)
    fixed_N_loc = max(base_T, (base_B // max(1, world)) * base_T)
    if bool(args.prog_3stage) and base_T >= 8192:
        stages = [
            (base_T // 4, base_B * 4, 1.0),
            (base_T // 2, base_B * 2, 1.0),
            (base_T, base_B * (2 if args.stage3_double else 1), 2.0 if args.stage3_double else 1.0),
        ]
    else:
        stages = [(base_T, base_B, 1.0)]

    cur_stage = 0
    in_cool_phase = False
    cur_T, cur_B, cur_batch_mult = stages[cur_stage]

    # Zero-Idle Runtime Extra-Data Discovery + Multi-Rank Streamer (lazy when extra_min_pass > 0)
    extra_streamer = None
    extra_subsets_meta = []
    extra_started = False
    extra_root = os.path.join(train_dir, "extra")
    extra_eligible = (args.extra_families != "none") and (args.extra_p_max > 0.0) and os.path.isdir(extra_root)

    def _maybe_start_extra_streamer(reason: str = "setup"):
        nonlocal extra_streamer, extra_subsets_meta, extra_started
        if extra_started or (not extra_eligible):
            return
        extra_started = True
        t_ex0 = time.perf_counter()
        target_prof = None
        if rank == 0:
            try:
                target_prof = EBN.profile_target_corpus(train_dir)
            except Exception as exc:
                print(f"[extra] warning: profile_target_corpus failed ({exc}); skipping extra stream", flush=True)
                target_prof = None
        target_prof = _bcast_obj(target_prof, rank, use_ddp)
        kept_subs = (
            EBN.discover_extra_subsets_ddp(
                extra_root, target_prof, rank=rank, world=world,
                dist_mod=(dist if use_ddp else None), families=args.extra_families,
                major_tool_min_p=float(args.extra_major_tool_min_p),
                major_tool_min_sup=float(args.extra_major_tool_min_sup),
            )
            if target_prof is not None else []
        )
        if kept_subs:
            slab_dir = ""
            if rank == 0:
                try:
                    shm_free = shutil.disk_usage("/dev/shm").free if os.path.isdir("/dev/shm") else 0
                    need_shm = int(args.extra_max_toks) * 4 + (2 << 30)
                    base_root = "/dev/shm" if shm_free >= need_shm else "/tmp"
                    slab_dir = os.path.join(base_root, f"nanotb_extra_{os.getpid()}_{args.seed}")
                    os.makedirs(slab_dir, exist_ok=True)
                except Exception as exc:
                    print(f"[extra] warning: slab_dir creation failed ({exc}); skipping extra stream", flush=True)
                    slab_dir = ""
            slab_dir = _bcast_obj(slab_dir, rank, use_ddp)
        else:
            slab_dir = ""
        if kept_subs and slab_dir:
            extra_streamer = EBN.ExtraShardStreamer(
                subsets=kept_subs, prof=target_prof, tok=ctok, tagger=tagger,
                hold_repos_canon=hold_repos_canon, train_all_repos_canon=train_all_repos_canon,
                train_res0_only_canon=train_res0_only_canon, slab_dir=slab_dir,
                rank=rank, world=world, seed=args.seed,
                apply_bash_norm=(args.extra_families != "native+bash_raw"),
                slab_target_toks=int(args.extra_slab_toks), max_total_toks=int(args.extra_max_toks),
                r2_py_stride=int(args.extra_r2_py_stride), role_gate=bool(args.extra_role_gate),
                ctx_warmup=int(args.ctx_warmup),
                trunc_first_empty_term=bool(args.extra_trunc_first_term),
                skip_user_crcs=train_res1_user_crcs,
                dedup_extra_prompts=bool(args.extra_dedup_train_res1),
            )
            extra_streamer.start()
            extra_subsets_meta = [
                {"name": s.name, "family": s.family, "weight": round(s.weight, 4), "kl": round(s.cmd_4g_kl, 4)}
                for s in kept_subs
            ]
            if rank == 0:
                print(
                    f"[extra] started ({reason}) {len(kept_subs)} subsets in {time.perf_counter() - t_ex0:.2f}s "
                    f"(families={args.extra_families}, p_max={args.extra_p_max:.2f}, "
                    f"min_pass={args.extra_min_pass:.2f}, anneal={args.extra_anneal_start:.2f}->{args.extra_anneal_end:.2f}, "
                    f"hold_blocked_set={len(hold_repos_canon)}): "
                    + ", ".join(f"{s.name}({s.family[:4]}:w={s.weight:.2f})" for s in kept_subs),
                    flush=True,
                )

    if extra_eligible and float(args.extra_min_pass) <= 0.0:
        _maybe_start_extra_streamer(reason="setup")
    elif extra_eligible and rank == 0:
        print(
            f"[extra] pass-gated lazy mode: deferred until primary pass_est >= {max(0.0, float(args.extra_min_pass) - 0.10):.2f} "
            f"(ramp {float(args.extra_min_pass):.2f}+{float(args.extra_pass_ramp):.2f}, zero <1-epoch dilution)",
            flush=True,
        )

    def make_loader(T_req, B_req, cool: bool, start_ep=0, start_frac=0.0, extra_prob: float = 0.0):
        return DU.StageLoader(
            toks, cats_mmap, T_req, B_req, rank, world,
            data_seed=args.seed + (9000 if cool else 0),
            bos_id=bos_id, eos_id=eos_id, work_match_block=args.work_match_block,
            epoch_cache=epoch_cache_cool if cool else epoch_cache_main,
            pack_fn=pack_cool if cool else pack_main,
            start_ep=start_ep, start_frac=start_frac, autostart=True,
            extra_streamer=(None if cool else extra_streamer),
            extra_prob=(0.0 if cool else float(extra_prob)),
            canon_lut=tagger.canon_lut,
            offs=offs,
        )

    loader = make_loader(cur_T, cur_B, cool=False)
    head_works = []
    est_toks_per_ep_main = max(
        1, int(round(float(np.sum(p_inc_main.astype(np.float64) * (offs[:, 1] - offs[:, 0])))))
    )

    anneal_min_dead = 1.0 if anneal_min >= 0.999 else float(anneal_min)
    anneal_min_src = (
        1.0 if anneal_min >= 0.999
        else (0.50 if float(anneal_min) >= 0.25 else min(0.50, max(0.25, float(anneal_min) * 1.5)))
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
        return af_dead, af_src, w6_cur, w7_cur, w_sys_cur, beta_conj_cur, lam2_cur, lam3_cur

    def run_step(
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float,
        mom_cd_cur: float, b2_cd_cur: float, t_frac_cur: float, batch_mult: float, pass_est: float,
    ):
        ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid, cat_in, _blk_tgt = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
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
        reg_sc = _reg_decay_scale(t_frac_cur, args.reg_anneal_start, args.reg_anneal_end, 0.0)
        drop_sc = _reg_decay_scale(t_frac_cur, args.reg_anneal_start, args.reg_anneal_end, float(args.drop_min_frac))
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 16) | (cat_tgt == 17)).to(torch.float32) * vf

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
                if bool(args.unbiased_mtp):
                    _, idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand), k=k2, largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                else:
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                w2_sum = w2_sel.sum()
            if lam3_cur > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                k3 = min(mtp_cap, N_loc - 2)
                if bool(args.unbiased_mtp):
                    _, idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand), k=k3, largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
                else:
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                w3_sum = w3_sel.sum()

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum, a_mask.sum()])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

        nef_cur = float(args.neftune_eta) * reg_sc
        tdrop_cur = float(args.noncopy_tok_drop) * reg_sc
        edrop_cur = float(args.emb_drop) * drop_sc
        hdrop_cur = float(args.head_drop) * drop_sc
        tok_drop_mask = None
        if tdrop_cur > 0.0:
            cat_in_b = cat_in % 10
            tok_drop_mask = (cat_in_b == 0) | (cat_in_b == 2) | (cat_in_b == 3) | (cat_in_b == 4) | (cat_in_b == 9)

        opt.zero_grads()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()

        h = model.hidden(
            ids, cu, mx,
            neftune_eta=nef_cur, tok_drop_p=tdrop_cur,
            tok_drop_mask=tok_drop_mask, emb_drop_p=edrop_cur,
        )
        h_ce = F.dropout(h, p=hdrop_cur, training=True) if hdrop_cur > 0.0 else h

        loss_main = CK.FusedDenseBF16CE.apply(
            h_ce, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True, float(args.z_loss_coeff), None, head_surf_owners,
            model.head_bias,
        )
        total_loss = loss_main

        if mtp_active:
            if head_surf_owners is not None:
                W_det = (
                    ce_ws.W_surf_buf
                    if ce_ws.W_surf_buf is not None
                    else CK.compose_surface_matrix(opt.head_act.detach(), head_surf_owners)
                )
            else:
                W_det = opt.head_act.detach()
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                h2_in = h.index_select(0, idx2)
                e1_2 = _lookup_embed_det(model, tgt.index_select(0, idx2), emb_surf_owners)
                z2 = mtp_mod.head2(h2_in, e1_2)
                tgt2 = tgt.index_select(0, idx2 + 1)
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False, 0.0, None, None, model.head_bias,
                )
                total_loss = total_loss + lam2_cur * loss2
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                h3_in = h.index_select(0, idx3)
                e1_3 = _lookup_embed_det(model, tgt.index_select(0, idx3), emb_surf_owners)
                e2_3 = _lookup_embed_det(model, tgt.index_select(0, idx3 + 1), emb_surf_owners)
                z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                tgt3 = tgt.index_select(0, idx3 + 2)
                loss3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False, 0.0, None, None, model.head_bias,
                )
                total_loss = total_loss + lam3_cur * loss3

        total_loss.backward()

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
            gW_full_or_pad=ce_ws.gW_fp32_pad, head_works_list=head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
            b2_cd_frac=b2_cd_cur, lr_frac=(lr_cur / max(1e-12, peak_lr)),
        )

        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            for pg in mtp_opt.param_groups:
                pg["lr"] = max(1e-5, adam_lr_cur * 1.5)
            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
            mtp_opt.step()

        return loss_main.detach()

    # ------------------------------------------------------------------ 7. Unclocked Compile Warmup + S3 HBM Preflight + Clean State Reset
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
    s3_preflight_peak_gib = 0.0

    first_batch = loader.next(device)
    if device.type == "cuda":
        opt.warmup_compiled_helpers()
        # Collective-free worst-case Stage-3 (1 x fixed_N_loc) HBM preflight when checkpoint_loop=False;
        # auto-falls back to split_ckpt=1 if any rank OOMs or exceeds no_ckpt_max_gib (zero NCCL hang risk).
        if not bool(model.c["checkpoint_loop"]):
            ids_p = first_batch[0]
            tgt_p = first_batch[5]
            N_p = int(ids_p.numel())
            cu_p = torch.tensor([0, N_p], dtype=torch.int32, device=device)
            w_p = torch.ones((N_p,), dtype=torch.float32, device=device)
            z_p = torch.zeros((N_p,), dtype=torch.float32, device=device)
            ws_p = torch.tensor(float(N_p), dtype=torch.float32, device=device)
            opt.zero_grads()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            oom_local = 0
            peak_local = 0.0
            try:
                h_p = model.hidden(ids_p, cu_p, N_p)
                loss_p = CK.FusedDenseBF16CE.apply(
                    h_p, opt.head_act, tgt_p, w_p, z_p,
                    ws_p, None, 1.0, ce_ws, None, None, None,
                    None, 0.0, True, float(args.z_loss_coeff), None, head_surf_owners,
                    model.head_bias,
                )
                loss_p.backward()
                torch.cuda.synchronize()
                peak_local = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
                del h_p, loss_p
            except torch.cuda.OutOfMemoryError:
                oom_local = 1
                peak_local = 999.0
            opt.zero_grads()
            del cu_p, w_p, z_p, ws_p
            torch.cuda.empty_cache()
            chk_t = torch.tensor([float(oom_local), float(peak_local)], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(chk_t, op=dist.ReduceOp.MAX)
            s3_preflight_peak_gib = float(chk_t[1].item())
            if float(chk_t[0].item()) > 0.5 or s3_preflight_peak_gib > float(args.no_ckpt_max_gib):
                model.c["checkpoint_loop"] = True
                if rank == 0:
                    print(
                        f"[preflight] no_ckpt FALLBACK -> split_ckpt=1 "
                        f"(S3 peak={s3_preflight_peak_gib:.2f} GiB > {float(args.no_ckpt_max_gib):.1f} GiB or OOM={int(chk_t[0].item())})",
                        flush=True,
                    )
            else:
                if rank == 0:
                    print(
                        f"[preflight] no_ckpt PASS: S3 (1x{N_p}) peak={s3_preflight_peak_gib:.2f} GiB "
                        f"<= {float(args.no_ckpt_max_gib):.1f} GiB (0 activation-checkpoint replays!)",
                        flush=True,
                    )
        run_step(first_batch, 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        # Warm up constant-`eval_len` eval forward graph once outside clock so step-time gap/SWA eval has 0 compile stall
        eval_len_w = max(int(args.seq_len), int(fixed_N_loc))
        with torch.no_grad():
            model.eval()
            w_ids_0 = torch.full((eval_len_w,), bos_id, dtype=torch.long, device=device)
            cu_0, mx_0 = M.doc_boundaries(w_ids_0.view(1, eval_len_w), eos_id=eos_id)
            _ = model.hidden(w_ids_0, cu_0, mx_0)
            model.train()
        torch.cuda.synchronize()
        model.load_state_dict(init_sd)
        opt.reset_from_model()
        if use_mtp:
            mtp_mod.load_state_dict(init_mtp_sd)
            mtp_opt = torch.optim.AdamW(mtp_params, lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)
        torch.cuda.synchronize()
    del init_sd, init_mtp_sd
    if use_ddp:
        dist.barrier()

    # ------------------------------------------------------------------ 8. Clocked Training Loop
    clock.init(args.out)
    raw_budget_s = float(clock.budget_seconds())
    post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
    if args.target_train_wall > 0.0:
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())
        if raw_budget_s > 0.0:
            budget_s = min(
                max(30.0, raw_budget_s - post_res),
                max(30.0, float(args.target_train_wall) - wall_so_far - post_res),
            )
        else:
            budget_s = max(30.0, float(args.target_train_wall) - wall_so_far - post_res)
    else:
        budget_s = max(30.0, (raw_budget_s if raw_budget_s > 0.0 else 3600.0) - post_res)

    if rank == 0:
        print(
            f"[clock] setup={time.perf_counter() - t_setup0:.1f}s raw_budget={raw_budget_s:.1f}s "
            f"target_wall={args.target_train_wall:.1f}s post_reserve={post_res:.1f}s "
            f"train_budget={budget_s:.1f}s fixed_N_loc={fixed_N_loc}",
            flush=True,
        )

    gap_eval_fracs = sorted(float(x) for x in args.gap_eval_fracs.split(",") if x.strip())
    next_gap_idx = 0
    gap_curve = []

    step = 0
    stage_steps = 0
    total_tokens = 0
    train_tokens_est = 0.0
    p_ex_cur = 0.0
    elapsed_s = 0.0
    avg_dt = 0.16
    last_sync_step = 0
    last_sync_tot = 0.0
    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    bema_anchored = False
    t_loop0 = time.perf_counter()

    while True:
        step += 1
        stage_steps += 1
        total_tokens += cur_B * cur_T
        ex_active = (
            extra_streamer is not None
            and (not in_cool_phase)
            and p_ex_cur > 0.0
            and extra_streamer.stats_summary()[0] > 0
        )
        train_tokens_est += float(cur_B * cur_T) * (1.0 - (p_ex_cur if ex_active else 0.0))
        batch_cur = first_batch if step == 1 else loader.next(device)
        if step == 1:
            first_batch = None

        clock.start()

        if args.max_steps > 0:
            t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
        else:
            est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
            t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

        lr_cur, af_cur, mom_cd_cur, b2_cd_cur = DU.clock_wsd_schedule(
            step=step, t_frac=t_frac_sched, peak_lr=peak_lr,
            warmup_steps=args.warmup_steps, wsd_decay=args.wsd_decay,
            min_lr_frac=args.min_lr_frac, anneal_start=args.anneal_start,
            anneal_min=anneal_min, mom_cooldown=bool(args.mom_cooldown),
            batch_mult=cur_batch_mult, stage_steps=stage_steps,
            crit_batch_exp=args.crit_batch_exp, sde_ramp_steps=args.sde_ramp_steps,
            decay_shape=args.decay_shape, air_alpha_frac=args.air_alpha_frac,
        )
        adam_lr_cur = lr_cur * adam_lr_ratio
        pass_est = float(train_tokens_est) / float(est_toks_per_ep_main)

        loss_v = run_step(
            batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur,
            t_frac_sched, cur_batch_mult, pass_est,
        )

        if bool(args.use_swa) and bool(args.use_bema) and (not bema_anchored) and t_frac_sched >= args.swa_mid_start:
            opt.capture_bema_anchor()
            bema_anchored = True

        if bool(args.use_swa) and (step % max(1, int(args.swa_every)) == 0):
            if t_frac_sched >= float(args.pema_start_frac):
                t_rel = max(
                    0.04,
                    (t_frac_sched - float(args.pema_start_frac)) / max(1e-3, 1.0 - float(args.pema_start_frac)),
                )
                opt.update_pema("pema_010", t_rel, 6.94)
                opt.update_pema("pema_020", t_rel, 1.94)
            if t_frac_sched >= args.swa_wide_start:
                opt.update_swa("wide")
            if t_frac_sched >= args.swa_mid_start:
                opt.update_swa("mid")
            if t_frac_sched >= args.swa_tight_start:
                opt.update_swa("tight")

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

        t_frac_now = (
            float(step) / float(max(1, args.max_steps))
            if args.max_steps > 0
            else min(1.0, elapsed_s / max(1.0, budget_s))
        )

        pass_est_sync = float(total_tokens) / float(est_toks_per_ep_main)
        if (
            extra_eligible
            and (not extra_started)
            and float(args.extra_min_pass) > 0.0
            and (not in_cool_phase)
            and (t_frac_now < float(args.extra_anneal_end))
            and (pass_est_sync >= max(0.0, float(args.extra_min_pass) - 0.10))
        ):
            _maybe_start_extra_streamer(reason=f"step={step},pass={pass_est_sync:.2f}")
            if extra_streamer is not None:
                loader._extra_streamer = extra_streamer

        if extra_streamer is not None:
            p_ex_sched = EBN.compute_extra_mix_prob(
                t_frac_now, p_max=float(args.extra_p_max), ramp_in_end=float(args.extra_ramp_in),
                anneal_start=float(args.extra_anneal_start), anneal_end=float(args.extra_anneal_end),
            )
            if float(args.extra_min_pass) > 0.0:
                pass_gate = max(
                    0.0,
                    min(1.0, (pass_est_sync - float(args.extra_min_pass)) / max(1e-3, float(args.extra_pass_ramp))),
                )
            else:
                pass_gate = 1.0
            p_ex_cur = p_ex_sched * pass_gate
            loader.set_extra_prob(0.0 if in_cool_phase else p_ex_cur)
            if t_frac_now >= float(args.extra_anneal_end):
                extra_streamer.stop()
            elif (step == 2) or (step % max(1, int(args.extra_sync_every)) == 0):
                extra_streamer.sync_slabs(dist if (use_ddp and world > 1) else None)
                if rank == 0 and (step == 2 or step % max(1, int(args.extra_sync_every) * 4) == 0):
                    ns, nd, nt = extra_streamer.stats_summary()
                    print(
                        f"[extra] step={step} tf={t_frac_now:.3f} pass={pass_est_sync:.2f} p_extra={p_ex_cur:.3f} "
                        f"slabs={ns} docs={nd:,} toks={nt/1e6:.1f}M "
                        f"dup_skip_r0={extra_streamer.total_local_dup_skipped} "
                        f"bins_drawn(ex/tr)={loader.extra_bins_drawn}/{loader.train_bins_drawn}",
                        flush=True,
                    )

        want_stage = cur_stage
        if len(stages) == 3:
            if t_frac_now >= args.stage2_end:
                want_stage = 2
            elif t_frac_now >= args.stage1_end:
                want_stage = 1
        want_cool = bool(args.two_phase_curr) and (t_frac_now >= args.cool_phase_start) and (want_stage == len(stages) - 1)

        if (want_stage != cur_stage) or (want_cool != in_cool_phase):
            ep_cur, frac_cur = loader.cursor_state(stage_steps)
            if use_ddp and world > 1:
                cur_sync = [int(ep_cur), float(frac_cur)]
                dist.broadcast_object_list(cur_sync, src=0)
                ep_cur, frac_cur = int(cur_sync[0]), float(cur_sync[1])
            loader.stop()
            cur_stage = want_stage
            in_cool_phase = want_cool
            cur_T, cur_B, cur_batch_mult = stages[cur_stage]
            stage_steps = 0
            loader = make_loader(
                cur_T, cur_B, cool=in_cool_phase,
                start_ep=0 if in_cool_phase else ep_cur,
                start_frac=0.0 if in_cool_phase else frac_cur,
                extra_prob=(0.0 if in_cool_phase else p_ex_cur),
            )
            if rank == 0:
                print(
                    f"[curr] step={step} tf={t_frac_now:.3f} stage={cur_stage} cool={in_cool_phase} "
                    f"B={cur_B} T={cur_T} passes={pass_est:.2f}",
                    flush=True,
                )

        if (
            next_gap_idx < len(gap_eval_fracs)
            and t_frac_now >= gap_eval_fracs[next_gap_idx]
            and len(unseen_val_docs) > 0
            and len(seen_train_docs) > 0
            and (args.max_steps == 0 or args.max_steps >= 8)
        ):
            target_f = gap_eval_fracs[next_gap_idx]
            next_gap_idx += 1
            opt.sync_fp32_to_model()
            m_unseen = eval_static_docs_bpb(
                model, unseen_val_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
                bos_id, eos_id, device, rank, world, use_ddp,
            )
            m_seen = eval_static_docs_bpb(
                model, seen_train_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
                bos_id, eos_id, device, rank, world, use_ddp,
            )
            gap_v = m_unseen["args_bpb"] - m_seen["args_bpb"]
            rec = {
                "step": step, "tf": round(t_frac_now, 4), "target_tf": target_f,
                "tokens": int(total_tokens), "passes": round(pass_est, 3),
                "seen_args_bpb": round(m_seen["args_bpb"], 6),
                "unseen_args_bpb": round(m_unseen["args_bpb"], 6),
                "gap": round(gap_v, 6),
                "unseen_synth_bpb": round(m_unseen["synth_bpb"], 6),
                "unseen_copy_bpb": round(m_unseen["copy_bpb"], 6),
            }
            gap_curve.append(rec)
            if rank == 0:
                print(
                    f"[gap] step={step} tf={t_frac_now:.3f} passes={pass_est:.2f} | "
                    f"seen={m_seen['args_bpb']:.5f} unseen={m_unseen['args_bpb']:.5f} "
                    f"gap={gap_v:+.5f} (synth={m_unseen['synth_bpb']:.5f} copy={m_unseen['copy_bpb']:.5f})",
                    flush=True,
                )

        if rank == 0 and (step == 1 or step % args.log_every == 0):
            a_sum = float(args_stats_out[0].item())
            a_cnt = max(1e-6, float(args_stats_out[1].item()))
            tps = total_tokens / max(1e-3, time.perf_counter() - t_loop0)
            print(
                f"[step {step:5d}] tf={t_frac_now:.3f} B={cur_B} T={cur_T} cool={int(in_cool_phase)} "
                f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                f"lr={lr_cur:.5f} passes={pass_est:.2f} tok/s={tps / 1e6:.2f}M wall={elapsed_s:.1f}s",
                flush=True,
            )

        stop_flag = False
        if args.max_steps > 0:
            stop_flag = step >= args.max_steps
        else:
            wall_hit = (args.target_train_wall > 0.0) and (
                (time.perf_counter() - t_wall0) >= max(30.0, args.target_train_wall - post_res)
            )
            stop_flag = (not go) or (elapsed_s >= budget_s) or (rank == 0 and wall_hit)
        sf_t = torch.tensor([1 if stop_flag else 0], dtype=torch.int32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(sf_t, src=0)
        if int(sf_t.item()) != 0:
            break

    loader.stop()
    if extra_streamer is not None:
        extra_streamer.stop()

    # ------------------------------------------------------------------ 9. Multi-Horizon Sphere-SWA + Power-EMA Selection on `val_sel`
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
        if bool(args.use_swa):
            for bk in ("wide", "mid", "tight", "pema_010", "pema_020"):
                if opt.swa_count(bk) >= 2:
                    lbl = bk if bk.startswith("pema_") else f"swa_{bk}"
                    cand_list.append((lbl, bk, False, 0.0))
                    cand_list.append((f"{lbl}_sph", bk, True, 0.0))
            if opt.swa_count("wide") >= 2 and opt.swa_count("tight") >= 2:
                cand_list.append(("tilt_25_60_15_sph", [("wide", 0.25), ("tight", 0.60), (None, 0.15)], True, 0.0))
            if opt.swa_count("mid") >= 2 and opt.swa_count("tight") >= 2:
                cand_list.append(("blend_50m_50t_sph", [("mid", 0.50), ("tight", 0.50)], True, 0.0))

        for name, bk, sph, bema_a in cand_list:
            if bk is None:
                opt.restore_final_to_model()
            elif isinstance(bk, list):
                opt.sync_swa_blend_to_model(bk, sphere_reproject=sph)
            else:
                opt.sync_swa_to_model(bank=bk, sphere_reproject=sph, bema_alpha=bema_a)
            res = eval_static_docs_bpb(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
                bos_id, eos_id, device, rank, world, use_ddp,
            )
            swa_results[name] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}
            if rank == 0:
                print(
                    f"[swa_sel] {name:16s}: val_sel_args_bpb={res['args_bpb']:.5f} "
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

    model.fold_surface_weights_()

    pre_cal_unseen = {}
    if len(unseen_val_docs) > 0:
        pre_cal_unseen = eval_static_docs_bpb(
            model, unseen_val_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
            bos_id, eos_id, device, rank, world, use_ddp,
        )

    cal_info = {"tau": 1.0}
    frozen_input_scale = None
    input_scale_gpu = None
    if len(val_sel_docs) > 0:
        cal_info, frozen_input_scale, input_scale_gpu = calibrate_static_stack_val_sel(
            model, val_sel_docs, val_sel_rids, pb_lens_gpu, args.seq_len, fixed_N_loc,
            bos_id, eos_id, device, rank, world, use_ddp,
            do_eb_resbias=bool(args.eb_resbias_cal),
            do_id_temp=bool(args.id_temp_cal),
        )
        if rank == 0:
            print(
                f"[static_cal] tau*={cal_info['tau']:.3f} (val_sel {cal_info['val_sel_raw_bpb']:.5f} -> {cal_info['val_sel_tau_bpb']:.5f}) | "
                f"EB={cal_info['eb_applied']}({cal_info['eb_cfg']}, cv_d={cal_info['eb_cv_delta']:+.5f}) | "
                f"ID={cal_info['id_applied']}({cal_info['id_cfg']}, n={cal_info['id_n_overrides']}, cv_d={cal_info['id_cv_delta']:+.5f})",
                flush=True,
            )
    best_tau = float(cal_info["tau"])

    final_unseen = {}
    final_seen = {}
    final_gap = float("nan")
    if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
        final_unseen = eval_static_docs_bpb(
            model, unseen_val_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
            bos_id, eos_id, device, rank, world, use_ddp,
            input_scale_gpu=input_scale_gpu,
        )
        final_seen = eval_static_docs_bpb(
            model, seen_train_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
            bos_id, eos_id, device, rank, world, use_ddp,
            input_scale_gpu=input_scale_gpu,
        )
        final_gap = final_unseen["args_bpb"] - final_seen["args_bpb"]
        if rank == 0:
            if any(b.mlp_x0_gate is not None for b in model.layers):
                gx = [round(float(b.mlp_x0_gate.item()), 3) for b in model.layers if b.mlp_x0_gate is not None]
                print(f"[mlpx0] learned_gates min={min(gx):.3f} mean={sum(gx)/len(gx):.3f} max={max(gx):.3f} vals={gx}", flush=True)
            if any(b.v_x0_gate is not None for b in model.layers):
                vx = [round(float(b.v_x0_gate.item()), 3) for b in model.layers if b.v_x0_gate is not None]
                print(f"[vx0] learned_gates min={min(vx):.3f} mean={sum(vx)/len(vx):.3f} max={max(vx):.3f} vals={vx}", flush=True)
            pre_u = pre_cal_unseen.get("args_bpb", float("nan"))
            print(
                f"[final_gap] winner={best_name} tau={best_tau:.3f} | seen={final_seen['args_bpb']:.5f} "
                f"unseen={final_unseen['args_bpb']:.5f} (pre_cal={pre_u:.5f}, cal_d={final_unseen['args_bpb']-pre_u:+.5f}) "
                f"gap={final_gap:+.5f} (unseen_synth={final_unseen['synth_bpb']:.5f} unseen_copy={final_unseen['copy_bpb']:.5f})",
                flush=True,
            )
    if swa_clocked:
        clock.stop()

    # ------------------------------------------------------------------ 10. Save Pure-Static Checkpoint
    if use_ddp:
        dist.barrier()

    if rank == 0:
        t_tot = float(clock.total())
        cfg_out = {
            "model": model_cfg,
            "test_time_adaptation": False,
            "dual_surface_folded": bool(use_in_surf or use_head_surf),
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
        }
        if frozen_input_scale is not None:
            cfg_out["frozen_input_scale"] = frozen_input_scale
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(cfg_out, f, indent=2)
        torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))

        meta_out = {
            "steps": step,
            "total_tokens": int(total_tokens),
            "passes_main_est": round(float(total_tokens) / float(est_toks_per_ep_main), 3),
            "clock_total_s": round(t_tot, 2),
            "wall_total_s": round(time.perf_counter() - t_wall0, 2),
            "n_params": int(n_params),
            "logical_non_embed_params": int(p_counts["logical_non_embed_activations"]),
            "holdout_repo_overlap": int(repo_overlap),
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
            "static_cal": cal_info,
            "pre_cal_unseen": pre_cal_unseen,
            "val_sel_results": swa_results,
            "final_seen": final_seen,
            "final_unseen": final_unseen,
            "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
            "gap_curve": gap_curve,
            "sub10_fast_active": bool(sub10_fast_repos is not None),
            "no_ckpt_active": (not bool(model.c["checkpoint_loop"])),
            "s3_preflight_peak_gib": round(float(s3_preflight_peak_gib), 3),
            "extra_subsets": extra_subsets_meta,
            "extra_slabs_stats": (extra_streamer.stats_summary() if extra_streamer is not None else (0, 0, 0)),
            "args": vars(args),
        }
        with open(os.path.join(args.out, "train_meta.json"), "w") as f:
            json.dump(meta_out, f, indent=2)
        print(
            f"[done] saved pure-static Inkling2Mini checkpoint to {args.out} | steps={step} "
            f"toks={total_tokens:,} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
            flush=True,
        )

    if use_ddp:
        dist.barrier()
    if extra_streamer is not None:
        extra_streamer.cleanup()
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and (tmp_dir.startswith("/tmp") or tmp_dir.startswith("/dev/shm")):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
