"""Group B `[B][15m-sub10]` Pure-Static Anti-Memorization Trainer (`sr-35/exp10e`).

Strictly pure-static causal LM (`test_time_adaptation=false`, zero external cache modules).
Strictly from scratch on `--data` (`/data/train`), strictly causal & stateless.

Core `[B][15m-sub10]` Group B features:
  1. Fast exact Step-0 `sub10` repo-subset extraction directly from `tokens.bin` (`48,035/48,035` GT parity,
     `3,709` sessions, `215` repos, `145M` tokens) in `~2-4s` — eliminates `125s` `sessions.jsonl.gz` stall
     and prevents non-`sub10` BPE/tokenizer leakage.
  2. Exact zero-VRAM `ChunkedArgsKL` + `Zero1MuonH`-aware `EMATeacher` (`EMA-PSKD` self-distillation on
     `<tool_args>` tokens, updating both hidden states AND `lm_head` / `SurfHead` with exact gradients).
  3. Pluggable `a4` cooldown-annealed high context-token loss (`anneal_min_dead` un-clamped to `anneal_min`)
     and persistent cooldown `emb_drop`/`head_drop` (`--drop_min_frac`).
  4. Exact-partition tiling (`--ctx_warmup -1`), multi-horizon Sphere-SWA (`0.56/0.72/0.86`) + BEMA,
     widened `[0.84..1.85]` unseen-repo static temperature folding, and strict 0-repo-overlap seen/unseen gap.
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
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
    # Pure-static MHGAU trunk architecture
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,2048,8192,-1")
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
    # Optimizer & WSD schedule
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.55)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.70)
    ap.add_argument("--decay_shape", type=str, default="1-sqrt", choices=["1-sqrt", "linear", "cosine", "air"])
    ap.add_argument("--air_alpha_frac", type=float, default=0.125,
                    help="AIR decay alpha/K fraction (arXiv 2610.40362, default 1/8 = 0.125).")
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--adamc_wd", type=int, default=1,
                    help="AdamC schedule-scaled decoupled weight decay (lambda_t = lambda * eta_t / eta_max, arXiv 2506.02285).")
    ap.add_argument("--head_row_eq", type=float, default=0.12,
                    help="RowEq-AdamH radial restoring strength on token-private lm_head columns (sr-26/nanotb/213).")
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # Group B: Zero-Hardcoding Extra Data + OpenHandsBashNorm(c5+c4) + Pure-Target WSD Cooldown
    ap.add_argument("--extra_families", type=str, default="all",
                    choices=["none", "native", "native+bash", "native+bash_raw", "bash_only", "all"],
                    help="Runtime auto-classified /data/train/extra families (`native+bash` adds OpenHandsBashNorm c4+c5).")
    ap.add_argument("--extra_p_max", type=float, default=0.65)
    ap.add_argument("--extra_ramp_in", type=float, default=0.04)
    ap.add_argument("--extra_anneal_start", type=float, default=0.68)
    ap.add_argument("--extra_anneal_end", type=float, default=0.85)
    ap.add_argument("--extra_slab_toks", type=int, default=2_500_000)
    ap.add_argument("--extra_max_toks", type=int, default=450_000_000)
    ap.add_argument("--extra_r2_py_stride", type=int, default=4)
    ap.add_argument("--extra_sync_every", type=int, default=48)
    ap.add_argument("--extra_role_gate", type=int, default=1,
                    help="Zero-overhead 20-cat ExtraRoleGate (sr-29): full grounded args/copy_src, downweight off-policy think/tc_shell/reply/sys.")
    ap.add_argument("--extra_args_mult", type=float, default=1.10)
    ap.add_argument("--extra_offpol_mult", type=float, default=0.20)
    ap.add_argument("--extra_ctx_mult", type=float, default=0.35)
    # Group B: DualSurface + Anti-Memorization Regularizers (pluggable exp06 winners)
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=2e-4)
    ap.add_argument("--neftune_eta", type=float, default=0.06)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.04)
    ap.add_argument("--head_drop", type=float, default=0.04)
    ap.add_argument("--drop_min_frac", type=float, default=0.0)
    ap.add_argument("--ema_pskd_lam", type=float, default=0.0)
    ap.add_argument("--ema_pskd_temp", type=float, default=2.0)
    ap.add_argument("--ema_pskd_decay", type=float, default=0.995)
    ap.add_argument("--ema_pskd_start_pass", type=float, default=0.80)
    ap.add_argument("--ema_pskd_every", type=int, default=2)
    ap.add_argument("--memgate", type=int, default=0)
    ap.add_argument("--memgate_u_min", type=float, default=0.45)
    ap.add_argument("--memgate_ratio", type=float, default=0.65)
    ap.add_argument("--memgate_floor", type=float, default=0.25)
    ap.add_argument("--memgate_sync_every", type=int, default=256)
    ap.add_argument("--sub10_proxy", type=int, default=1)
    ap.add_argument("--reg_anneal_start", type=float, default=0.55)
    ap.add_argument("--reg_anneal_end", type=float, default=0.72)
    # Group B: Two-Phase Anti-Memorization Data Curriculum + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.85)
    ap.add_argument("--main_one_win", type=int, default=0)
    ap.add_argument("--main_window_jitter", type=int, default=1)
    ap.add_argument("--main_tier_a_frac", type=float, default=0.94)
    ap.add_argument("--main_repo_alpha", type=float, default=0.25)
    ap.add_argument("--main_res0_rel", type=float, default=0.80)
    ap.add_argument("--main_dup_rel", type=float, default=0.35)
    ap.add_argument("--main_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--cool_one_win", type=int, default=0)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.58)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.05)
    ap.add_argument("--cool_dup_rel", type=float, default=0.15)
    ap.add_argument("--cool_res1_dup_rel", type=float, default=0.85)
    ap.add_argument("--ibd_mask", type=int, default=1)
    ap.add_argument("--w_dup_resp_mult", type=float, default=0.20)
    ap.add_argument("--w_sys_pass2", type=float, default=0.01)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # Tokenizer (`CopyTikTok` V=32,768)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--compress_system_body", type=int, default=1,
                    help="Persist up to 4 frequent verbatim /data/train system prompt bodies as single macro token IDs (sr-53/system-body-token).")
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
    # Multi-Horizon Sphere-SWA + EDM2 Power-EMA + Internal Seen/Unseen Gap Tracking
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--use_bema", type=int, default=0,
                    help="Anchor-retracted BEMA (falsified on 8xH100 sub10 nanotb/268; off by default).")
    ap.add_argument("--swa_wide_start", type=float, default=0.56)
    ap.add_argument("--swa_mid_start", type=float, default=0.72)
    ap.add_argument("--swa_tight_start", type=float, default=0.86)
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--val_sel_docs", type=int, default=12)
    ap.add_argument("--unseen_val_docs", type=int, default=12)
    ap.add_argument("--seen_train_docs", type=int, default=12)
    ap.add_argument("--gap_eval_fracs", type=str, default="0.25,0.50,0.75,0.90")
    # Kernels & Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=820.0)
    ap.add_argument("--post_reserve_s", type=float, default=40.0)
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
    """Extracts pre-tokenized `(ids_np, cats_np)` slices for fast zero-retok holdout evaluation."""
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
    model: M.MHGAU,
    docs,
    pb_lens_gpu: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    seq_len: int,
    eos_id: int,
    eot_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Exact pure-static sliding-window (`L=seq_len, S=seq_len//2`) BPB evaluation matching `nanotb.score`.

    Distributed round-robin across `world` ranks and all-reduced for fast (`~0.8s`) SWA/gap readouts.
    Returns dict with `args_bpb`, `synth_bpb`, `copy_bpb`, `ctx_bpb`, and byte counts.
    """
    was_train = model.training
    model.eval()
    model.mark_weights_dirty()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    S = max(1, seq_len // 2)

    # Accumulators: [args_nll, args_bytes, synth_nll, synth_bytes, copy_nll, copy_bytes, ctx_nll, ctx_bytes]
    acc = torch.zeros(8, dtype=torch.float64, device=device)

    for d_i in range(rank, len(docs), max(1, world)):
        ids_np, cats_np = docs[d_i]
        n = len(ids_np)
        if n < 2:
            continue
        # Match nanotb.score sliding window: [0..L], [S..S+L], ..., scoring [prev..hi)
        lo = 0
        prev_scored = 0
        while True:
            hi = min(n, lo + seq_len)
            w_ids = ids_np[lo:hi]
            w_cats = cats_np[lo:hi]
            L = len(w_ids)
            if L >= 2:
                ids_t = torch.from_numpy(w_ids).to(device=device, dtype=torch.long).unsqueeze(0)
                cu, mx, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_t, eos_id=eos_id)
                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                ids_flat = ids_t.reshape(-1)
                lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sl = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
                h = model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, mx), log_pos=lp, sink_local=sl)

                # Predict position j+1 from hidden[j], for target positions j+1 in [score_start..L-1]
                # where score_start = max(1, prev_scored - lo)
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
    model: M.MHGAU,
    doc_slices,
    pb_lens_gpu: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    seq_len: int,
    eos_id: int,
    eot_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Single-pass unseen-repo (`val_sel`) exact `<tool_args>` static temperature calibration
    (folded directly into `lm_head.weight` -> 0.000s inference overhead, 100% pure-static, zero dev-split access)."""
    tau_grid = [
        0.84, 0.88, 0.92, 0.96, 1.00, 1.03, 1.06, 1.09, 1.12, 1.16, 1.20, 1.24,
        1.28, 1.32, 1.37, 1.42, 1.48, 1.54, 1.60, 1.68, 1.76, 1.85,
    ]
    n_t = len(tau_grid)
    was_train = model.training
    model.eval()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    S = max(1, seq_len // 2)
    nll_grid = torch.zeros(n_t, dtype=torch.float64, device=device)
    tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)

    for j in range(rank, len(doc_slices), world):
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
                cu, _, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_t.unsqueeze(0), eos_id=eos_id)
                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sink_local = (~doc_keep) | (ids_t == eot_id) if eot_id >= 0 else (~doc_keep)
                h = model.hidden(
                    ids_t, cos, sin, doc_keep, cu, max(1, T_w),
                    log_pos=log_pos, sink_local=sink_local,
                )
                lo_pos = max(1, prev - start)
                if lo_pos < T_w:
                    tgt_all = ids_t[lo_pos:T_w]
                    cat_all = cats_t[lo_pos:T_w]
                    idx_a = torch.nonzero((cat_all == 6) | (cat_all == 7), as_tuple=False).squeeze(-1)
                    if idx_a.numel() > 0:
                        h_a = h[lo_pos - 1 : T_w - 1].index_select(0, idx_a)
                        tgt_a = tgt_all.index_select(0, idx_a)
                        tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                        na = tgt_a.numel()
                        for c0 in range(0, na, 4096):
                            c1 = min(na, c0 + 4096)
                            lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                            tc = tgt_a[c0:c1]
                            for ti, tau in enumerate(tau_grid):
                                nll_grid[ti] += F.cross_entropy(lg * (1.0 / tau), tc, reduction="sum").to(torch.float64)
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    tb = float(tot_bytes[0].item())
    if tb <= 0.0:
        return 1.0, float("nan"), float("nan")
    inv_ln2 = 1.0 / math.log(2.0)
    bpbs = [float(x) * inv_ln2 / tb for x in nll_grid.cpu().tolist()]
    bpb_1 = bpbs[tau_grid.index(1.00)]
    best_i = int(np.argmin(bpbs))
    if bpbs[best_i] < bpb_1 - 1e-5:
        return float(tau_grid[best_i]), float(bpbs[best_i]), float(bpb_1)
    return 1.0, float(bpb_1), float(bpb_1)


def _reg_decay_scale(t_frac: float, start: float, end: float, min_frac: float = 0.0) -> float:
    mf = float(min_frac)
    if t_frac <= start:
        return 1.0
    if t_frac >= end:
        return mf
    p = max(0.0, min(1.0, (t_frac - start) / max(1e-6, end - start)))
    return mf + (1.0 - mf) * (1.0 - p)


class MemGate64:
    """Zero-FLOP DDP-exact Pass-1 Unseen-NLL 64-Token Block Memorization Gating (Toneva 2019 / Carlini 2023)."""

    SCALE = 20.0

    def __init__(
        self,
        n_blocks: int,
        device: torch.device,
        u_min_nats: float = 0.45,
        ratio_thr: float = 0.65,
        w_floor: float = 0.25,
        min_block_toks: int = 8,
    ):
        self.n_blocks = max(1, int(n_blocks))
        self.device = device
        self.u_min_q = int(round(u_min_nats * self.SCALE))
        self.ratio_thr = float(ratio_thr)
        self.w_floor = float(w_floor)
        self.min_block_toks = int(min_block_toks)
        self.blk_unseen = torch.zeros(self.n_blocks + 1, dtype=torch.uint8, device=device)
        self.blk_min_nll = torch.full((self.n_blocks + 1,), 255, dtype=torch.uint8, device=device)
        self.blk_passes = torch.zeros(self.n_blocks + 1, dtype=torch.uint8, device=device)
        self._damped_acc = torch.zeros((), dtype=torch.int64, device=device)
        self._valid_acc = torch.zeros((), dtype=torch.int64, device=device)

    @property
    def total_damped_toks(self) -> int:
        return int(self._damped_acc.item())

    @property
    def total_valid_toks(self) -> int:
        return int(self._valid_acc.item())

    @torch.no_grad()
    def reset(self):
        self.blk_unseen.zero_()
        self.blk_min_nll.fill_(255)
        self.blk_passes.zero_()
        self._damped_acc.zero_()
        self._valid_acc.zero_()

    @torch.no_grad()
    def sync_ddp(self):
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(self.blk_unseen[:self.n_blocks], op=dist.ReduceOp.MAX)
            dist.all_reduce(self.blk_min_nll[:self.n_blocks], op=dist.ReduceOp.MIN)
            dist.all_reduce(self.blk_passes[:self.n_blocks], op=dist.ReduceOp.MAX)

    @torch.no_grad()
    def compute_weights(self, blk_tgt: torch.Tensor, valid: torch.Tensor, reg_sc: float = 1.0):
        if reg_sc <= 0.0:
            return None
        m_blk = valid & (blk_tgt >= 0) & (blk_tgt < self.n_blocks)
        bid = blk_tgt.clamp(0, self.n_blocks - 1).long()
        p = self.blk_passes.index_select(0, bid)
        u = self.blk_unseen.index_select(0, bid)
        c = self.blk_min_nll.index_select(0, bid)
        u_f = u.float()
        c_f = c.float()
        thr = self.ratio_thr * u_f
        is_mem = m_blk & (p >= 1) & (u >= self.u_min_q) & (c < 255) & (c_f < thr)
        mg = torch.where(is_mem, (c_f / thr.clamp(min=1.0)).clamp(min=self.w_floor, max=1.0), 1.0)
        if reg_sc < 1.0:
            mg = 1.0 - float(reg_sc) * (1.0 - mg)
        self._damped_acc.add_(is_mem.sum(dtype=torch.int64))
        self._valid_acc.add_(m_blk.sum(dtype=torch.int64))
        return mg

    @torch.no_grad()
    def update(self, blk_tgt: torch.Tensor, valid: torch.Tensor, raw_nll: torch.Tensor):
        if blk_tgt.numel() == 0:
            return
        m_blk = valid & (blk_tgt >= 0) & (blk_tgt < self.n_blocks) & torch.isfinite(raw_nll)
        bid = torch.where(m_blk, blk_tgt.clamp(0, self.n_blocks - 1).long(), -1)
        order = torch.argsort(bid)
        b_s = bid.index_select(0, order)
        n_s = torch.where(m_blk, raw_nll.float(), 0.0).index_select(0, order)
        m_s = m_blk.float().index_select(0, order)
        is_new = torch.ones_like(b_s, dtype=torch.bool)
        if b_s.numel() > 1:
            is_new[1:] = b_s[1:] != b_s[:-1]
        seg = is_new.cumsum(0) - 1
        b_sum = torch.zeros_like(n_s)
        b_cnt = torch.zeros_like(m_s)
        b_sum.scatter_add_(0, seg, n_s)
        b_cnt.scatter_add_(0, seg, m_s)
        seg_bid = torch.full_like(b_s, self.n_blocks)
        seg_bid.scatter_(0, seg, torch.where(b_s >= 0, b_s, self.n_blocks))
        keep = (b_cnt >= float(self.min_block_toks)) & (seg_bid < self.n_blocks)
        dst = torch.where(keep, seg_bid, self.n_blocks)
        b_mean_q = (b_sum / b_cnt.clamp(min=1.0) * self.SCALE).clamp(1.0, 254.0).round().to(torch.uint8)
        prev_p = self.blk_passes.index_select(0, dst)
        prev_u = self.blk_unseen.index_select(0, dst)
        prev_min = self.blk_min_nll.index_select(0, dst)
        upd_u = torch.where(keep & (prev_p == 0), b_mean_q, prev_u)
        upd_min = torch.where(keep, torch.minimum(prev_min, b_mean_q), prev_min)
        upd_p = torch.where(keep, (prev_p.to(torch.int32) + 1).clamp(max=255).to(torch.uint8), prev_p)
        self.blk_unseen.index_copy_(0, dst, upd_u)
        self.blk_min_nll.index_copy_(0, dst, upd_min)
        self.blk_passes.index_copy_(0, dst, upd_p)


def _lookup_embed_det(model: M.MHGAU, ids_1d: torch.Tensor, emb_surf_owners):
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


class ChunkedArgsKL(torch.autograd.Function):
    """Exact zero-VRAM-bloat chunked KL(softmax(z_t/T) || softmax(z_s/T)) on `<tool_args>` tokens.

    Computes exact `loss = (lam * T^2 / denom) * sum KL(p_t || p_s)` and exact `dL/dh_s` plus optional
    exact `dL/dW_s` (accumulated into `kd_gW_pad` with DualSurface `SurfHead` folding) without saving
    any `[M, V]` logits tensor for backward.
    """

    @staticmethod
    def forward(
        ctx,
        h_s_sel: torch.Tensor,
        h_t_sel: torch.Tensor,
        W_s: torch.Tensor,
        W_t: torch.Tensor,
        denom_t: torch.Tensor,
        T_kd: float,
        kd_lam: float,
        chunk_size: int,
        kd_gW_pad,
        head_surf_owners,
    ):
        M_tok, D = h_s_sel.shape
        V = W_s.shape[0]
        dev = h_s_sel.device
        inv_T = 1.0 / float(T_kd)
        inv_denom = 1.0 / denom_t.to(torch.float32).clamp(min=1.0)
        grad_sc = (float(kd_lam) * float(T_kd)) * inv_denom
        loss_sc = (float(kd_lam) * float(T_kd) * float(T_kd)) * inv_denom

        gh = torch.zeros_like(h_s_sel)
        loss_acc = torch.zeros((), dtype=torch.float32, device=dev)
        if kd_gW_pad is not None:
            kd_gW_pad.zero_()

        hs_det = h_s_sel.detach().to(W_s.dtype)
        ht_det = h_t_sel.detach().to(W_t.dtype)
        cs = max(64, int(chunk_size))

        for c0 in range(0, M_tok, cs):
            c1 = min(M_tok, c0 + cs)
            hs_c = hs_det[c0:c1]
            ht_c = ht_det[c0:c1]
            ls = (hs_c @ W_s.t()).float() * inv_T
            lt = (ht_c @ W_t.t()).float() * inv_T
            log_ps = F.log_softmax(ls, dim=-1)
            log_pt = F.log_softmax(lt, dim=-1)
            pt = log_pt.exp()
            ps = log_ps.exp()
            loss_acc = loss_acc + (pt * (log_pt - log_ps)).sum()
            dl = ((ps - pt) * grad_sc).to(W_s.dtype)
            gh[c0:c1] = torch.mm(dl, W_s).to(gh.dtype)
            if kd_gW_pad is not None:
                kd_gW_pad[:V].add_(torch.mm(dl.t(), hs_c).float())

        if kd_gW_pad is not None and head_surf_owners is not None:
            d0, d1, d2 = D // 2, D // 4, D // 8
            c1_s, c2_s = d0 + d1, d0 + d1 + d2
            surf_tmp = torch.zeros((V, D - d0), dtype=torch.float32, device=dev)
            surf_tmp[:, :d1].index_add_(0, head_surf_owners[1], kd_gW_pad[:V, d0:c1_s])
            surf_tmp[:, d1:d1 + d2].index_add_(0, head_surf_owners[2], kd_gW_pad[:V, c1_s:c2_s])
            surf_tmp[:, d1 + d2:].index_add_(0, head_surf_owners[3], kd_gW_pad[:V, c2_s:D])
            kd_gW_pad[:V, d0:D].copy_(surf_tmp)

        ctx.save_for_backward(gh)
        return loss_acc * loss_sc

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return (gh * go.to(gh.dtype), None, None, None, None, None, None, None, None, None)


class EMATeacher:
    """`Zero1MuonH`-aware BF16/FP32 EMA shadow teacher for online self-distillation (`EMA-PSKD`).

    On CUDA (`use_direct_leaf=True`), `ShardedSplitMuonH.step()` updates `opt.bf16_layer_views`,
    `opt.w_ve_all_leaf`, `opt.head_act`, and `opt.adam_params` directly rather than `model.layers[i].*.weight`.
    `EMATeacher` mirrors those exact live leaf tensors via grouped `torch._foreach_lerp_` (zero NCCL traffic,
    `<0.15ms/step`), and passes `ema_layer_views`/`ema_ve_leaf` into `ema_model.hidden(...)` under `no_grad`.
    """

    def __init__(
        self,
        model_cfg: dict,
        student_model: M.MHGAU,
        opt: OZ.ShardedSplitMuonH,
        device: torch.device,
        decay: float = 0.995,
        emb_surf_owners=None,
        head_surf_owners=None,
    ):
        self.decay = float(decay)
        self.n_updates = 0
        self.use_direct_leaf = (device.type == "cuda") and (opt.bf16_layer_views is not None)
        self.ema_model = M.MHGAU(model_cfg).to(device)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        if emb_surf_owners is not None or head_surf_owners is not None:
            self.ema_model.set_surface_owners(emb_surf_owners, head_surf_owners)

        self.ema_layer_views = None
        self.ema_ve_leaf = None
        self.ema_head_act = None
        self._fp32_pairs = ([], [])
        self._bf16_triples = []  # (fp32_shadow, bf16_dst, bf16_src) to prevent BF16 ULP stagnation
        self._bf16_dirty = False
        self._build_pairs(student_model, opt)

    @torch.no_grad()
    def _build_pairs(self, student_model: M.MHGAU, opt: OZ.ShardedSplitMuonH):
        self.ema_model.load_state_dict(student_model.state_dict())
        pairs = []
        ema_named = dict(self.ema_model.named_parameters())

        if self.use_direct_leaf:
            adam_ids = {id(p) for p in opt.adam_params}
            for name, p_s in student_model.named_parameters():
                if id(p_s) in adam_ids:
                    pairs.append((ema_named[name].data, p_s.data))
            self.ema_layer_views = []
            for lv in opt.bf16_layer_views:
                ema_lv = []
                for t in lv:
                    if t is not None:
                        et = t.detach().clone()
                        ema_lv.append(et)
                        pairs.append((et, t.detach()))
                    else:
                        ema_lv.append(None)
                self.ema_layer_views.append(tuple(ema_lv))
            if opt.w_ve_all_leaf is not None:
                self.ema_ve_leaf = opt.w_ve_all_leaf.detach().clone()
                pairs.append((self.ema_ve_leaf, opt.w_ve_all_leaf.detach()))
            else:
                self.ema_ve_leaf = None
            self.ema_head_act = opt.head_act.detach().clone()
            pairs.append((self.ema_head_act, opt.head_act.detach()))
        else:
            for name, p_s in student_model.named_parameters():
                pairs.append((ema_named[name].data, p_s.data))
            self.ema_head_act = opt.head_act.detach().clone()
            if opt.head_act.data_ptr() != student_model.lm_head.weight.data_ptr():
                pairs.append((self.ema_head_act, opt.head_act.detach()))
            else:
                self.ema_head_act = self.ema_model.lm_head.weight.data

        fp32_dsts, fp32_srcs = [], []
        bf16_triples = []
        for dst, src in pairs:
            if dst.dtype == torch.float32:
                fp32_dsts.append(dst)
                fp32_srcs.append(src)
            else:
                bf16_triples.append((dst.float(), dst, src))
        self._fp32_pairs = (fp32_dsts, fp32_srcs)
        self._bf16_triples = bf16_triples
        self._bf16_dirty = False

    @torch.no_grad()
    def reset_from_student(self, student_model: M.MHGAU, opt: OZ.ShardedSplitMuonH):
        self.n_updates = 0
        self.ema_model.load_state_dict(student_model.state_dict())
        fp32_dsts, fp32_srcs = self._fp32_pairs
        if fp32_dsts:
            torch._foreach_copy_(fp32_dsts, fp32_srcs)
        for sh, dst, src in self._bf16_triples:
            sh.copy_(src)
            dst.copy_(src)
        self._bf16_dirty = False

    @torch.no_grad()
    def update(self):
        self.n_updates += 1
        eff_decay = min(self.decay, (1.0 + self.n_updates) / (10.0 + self.n_updates))
        alpha = 1.0 - eff_decay
        fp32_dsts, fp32_srcs = self._fp32_pairs
        if fp32_dsts:
            torch._foreach_lerp_(fp32_dsts, fp32_srcs, alpha)
        if self._bf16_triples:
            for sh, _dst, src in self._bf16_triples:
                sh.lerp_(src.float(), alpha)
            self._bf16_dirty = True

    @torch.no_grad()
    def sync_bf16(self):
        if self._bf16_dirty and self._bf16_triples:
            for sh, dst, _src in self._bf16_triples:
                dst.copy_(sh)
            self._bf16_dirty = False

    @torch.no_grad()
    def hidden(self, ids, cos, sin, doc_keep, cu, mx, log_pos, sink_local):
        self.sync_bf16()
        return self.ema_model.hidden(
            ids, cos, sin, doc_keep, cu, mx,
            log_pos=log_pos, sink_local=sink_local,
            bf16_layer_views=self.ema_layer_views if self.use_direct_leaf else None,
            w_ve_all_leaf=self.ema_ve_leaf if self.use_direct_leaf else None,
        )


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

    # ------------------------------------------------------------------ 1. Load source tokens + fast Step-0 sub10 or AsyncMetadataScanner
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
                [
                    i for i, r in enumerate(all_rk)
                    if r and hashlib.sha1(r.encode("utf-8")).hexdigest().endswith("0")
                ],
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
                    res_a[sub10_idx_sel],
                    rep_sub,
                    [inst_a[int(j)] for j in sub10_idx_sel],
                    [lang_a[int(j)] for j in sub10_idx_sel],
                    [src_a[int(j)] for j in sub10_idx_sel],
                )
            else:
                meta = None
        if meta is None and sub10_fast_repos is not None:
            n_sub = len(sub10_fast_repos)
            meta = (
                np.full(n_sub, -1, dtype=np.int8),
                sub10_fast_repos,
                [""] * n_sub,
                [""] * n_sub,
                [""] * n_sub,
            )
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
            res_arr, repos_arr, insts_arr = meta[:3]
            langs_arr = meta[3] if len(meta) >= 5 else [""] * len(res_arr)
            srcs_arr = meta[4] if len(meta) >= 5 else [""] * len(res_arr)
            n_repos_u = len(set(r for r in repos_arr if r))
            n_langs_u = len(set(x for x in langs_arr if x))
            n_srcs_u = len(set(x for x in srcs_arr if x))
            print(
                f"[setup] metadata joined in {meta_s:.2f}s: n={len(res_arr)} "
                f"res1={int((res_arr == 1).sum())} res0={int((res_arr == 0).sum())} "
                f"unique_repos={n_repos_u} langs={n_langs_u} srcs={n_srcs_u}",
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
            prefer_resolved=True,
            strict_rc2_cap=bool(args.sub10_proxy),
        )
        rng_split = np.random.default_rng((args.seed, 99199))
        hold_perm = list(all_hold)
        rng_split.shuffle(hold_perm)
        val_sel_idx = sorted(hold_perm[: int(args.val_sel_docs)])
        unseen_val_idx = sorted(hold_perm[int(args.val_sel_docs) : int(args.val_sel_docs) + int(args.unseen_val_docs)])
        holdout_set = set(all_hold)
        if meta is not None:
            hold_repos_set = {meta[1][i] for i in holdout_set if meta[1][i]}
            train_exclude_set = set(holdout_set) | {
                i for i, r in enumerate(meta[1]) if r and r in hold_repos_set
            }
        else:
            train_exclude_set = set(holdout_set)

        p_inc_main, repo_ids_main, plan_main_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, train_exclude_set, T=args.seq_len,
            one_win_per_sess=bool(args.main_one_win),
            tier_a_frac=args.main_tier_a_frac,
            repo_alpha=args.main_repo_alpha,
            res0_rel=args.main_res0_rel,
            dup_rel=args.main_dup_rel,
            sampler_mode=args.sampler_mode,
            res1_dup_rel=args.main_res1_dup_rel,
        )
        p_inc_cool, repo_ids_cool, plan_cool_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, train_exclude_set, T=args.seq_len,
            one_win_per_sess=bool(args.cool_one_win),
            tier_a_frac=args.cool_tier_a_frac,
            repo_alpha=args.cool_repo_alpha,
            res0_rel=args.cool_res0_rel,
            dup_rel=args.cool_dup_rel,
            sampler_mode=args.sampler_mode,
            res1_dup_rel=args.cool_res1_dup_rel,
        )

        # Fallback sub10 filter only if Step-0 filter did not trigger (e.g. metadata came from sessions.jsonl.gz)
        if bool(args.sub10_proxy) and (sub10_fast_repos is None) and (meta is not None):
            repos_arr0 = meta[1]
            keep_sub10 = np.array(
                [
                    bool(r) and hashlib.sha1(str(r).encode("utf-8")).hexdigest().endswith("0")
                    for r in repos_arr0
                ],
                dtype=bool,
            )
            if int(keep_sub10.sum()) >= 32:
                p_inc_main = np.where(keep_sub10, p_inc_main, 0.0).astype(np.float32)
                p_inc_cool = np.where(keep_sub10, p_inc_cool, 0.0).astype(np.float32)
                lens_s10 = offs[:, 1] - offs[:, 0]
                print(
                    f"[sub10_proxy] post-filter active: {int(keep_sub10.sum()):,} sessions "
                    f"({int(lens_s10[keep_sub10].sum()) / 1e6:.2f}M toks), "
                    f"main_exp={float(np.sum(p_inc_main.astype(np.float64) * lens_s10)) / 1e6:.2f}M toks",
                    flush=True,
                )

        # Pick length- & resolved=1-matched seen_train docs guaranteed included in main training (`p_inc_main >= 0.99`)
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

        # Audit 0 repo overlap between holdout (val_sel + unseen_val) and seen_train / training pool
        repo_overlap = 0
        hold_repos_canon = set()
        train_all_repos_canon = set()
        train_res0_only_canon = set()
        if meta is not None:
            res_arr_m, repos_arr, _ = meta[:3]
            hold_repos = set(repos_arr[i] for i in holdout_set if repos_arr[i])
            train_repos = set(repos_arr[i] for i in range(len(offs)) if (i not in train_exclude_set) and (p_inc_main[i] > 0.0) and repos_arr[i])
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

        split_pkg = (
            sess_hashes, shard_of, eff_shards,
            val_sel_idx, unseen_val_idx, seen_train_idx, train_exclude_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            repo_overlap,
            sorted(hold_repos_canon), sorted(train_all_repos_canon), sorted(train_res0_only_canon),
        )
        print(
            f"[plan] val_sel={len(val_sel_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
            f"excluded={len(train_exclude_set)} holdout_repo_overlap={repo_overlap}",
            flush=True,
        )
        print(
            f"[plan] main({plan_main_stats.get('mode','?')}): exp_kept={plan_main_stats['exp_kept_B']:.4f}B/{plan_main_stats['tot_eff_B']:.4f}B "
            f"res1={plan_main_stats.get('res1_tok_share',-1):.3f} py={plan_main_stats.get('python_tok_share',-1):.3f} "
            f"rj={plan_main_stats.get('rust_java_tok_share',-1):.4f} "
            f"(one_win={bool(args.main_one_win)}, jitter={bool(args.main_window_jitter)}, "
            f"tierA={args.main_tier_a_frac:.2f}, alpha={args.main_repo_alpha:.2f})",
            flush=True,
        )
        print(
            f"[plan] cool({plan_cool_stats.get('mode','?')}): exp_kept={plan_cool_stats['exp_kept_B']:.4f}B/{plan_cool_stats['tot_eff_B']:.4f}B "
            f"res1={plan_cool_stats.get('res1_tok_share',-1):.3f} py={plan_cool_stats.get('python_tok_share',-1):.3f} "
            f"rj={plan_cool_stats.get('rust_java_tok_share',-1):.4f} "
            f"(one_win={bool(args.cool_one_win)}, tierA={args.cool_tier_a_frac:.2f}, alpha={args.cool_repo_alpha:.2f})",
            flush=True,
        )
        cat_tot = max(1, int(probe_counts.sum()))
        print(
            f"[cats] args_synth={probe_counts[6]/cat_tot:.4f} args_copy={probe_counts[7]/cat_tot:.4f} "
            f"copy_src={probe_counts[8]/cat_tot:.4f} dup_resp={probe_counts[9]/cat_tot:.4f} "
            f"sys={probe_counts[1]/cat_tot:.4f}",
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
    ) = _bcast_obj(split_pkg, rank, use_ddp)
    hold_repos_canon = set(hold_repos_canon_list)
    train_all_repos_canon = set(train_all_repos_canon_list)
    train_res0_only_canon = set(train_res0_only_canon_list)

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)

    # ------------------------------------------------------------------ 5. Build Model, DualSurface, MTP & ShardedSplitMuonH
    holo_gammas = [float(x) for x in args.holo_gammas.split(",") if x.strip()]
    win_sched = [int(x) for x in args.window_schedule.split(",") if x.strip()]
    model_cfg = {
        "vocab": V,
        "hidden": int(args.hidden),
        "mlp_dim": int(args.mlp_dim),
        "layers": int(args.layers),
        "heads": int(args.heads),
        "kv_heads": int(args.kv_heads),
        "gate_groups": int(args.gate_groups),
        "head_dim": int(args.head_dim),
        "rope_dim": int(args.rope_dim),
        "rope_theta": float(args.rope_theta),
        "seq_len": int(args.seq_len),
        "short_window": int(args.short_window),
        "window_pattern": str(args.window_pattern),
        "window_schedule": win_sched,
        "unet_skips": bool(args.unet_skips),
        "global_shift_nope": bool(args.global_shift_nope),
        "diag_beta_low": float(args.diag_beta_low),
        "diag_beta_high": float(args.diag_beta_high),
        "use_ctw_isocopy": bool(args.use_ctw_isocopy),
        "use_holo": bool(args.use_holo),
        "use_lexmix_v": bool(args.use_lexmix_v),
        "use_ssmax": bool(args.use_ssmax),
        "use_ptr_sink": bool(args.use_ptr_sink),
        "use_recency": bool(args.use_recency),
        "use_lexsym_init": bool(args.use_lexsym_init),
        "s_iso_init": float(args.s_iso_init),
        "ctw0_diag_init": float(args.ctw0_diag_init),
        "ctw0_bias_init": float(args.ctw0_bias_init),
        "holo_gammas": holo_gammas,
        "atom_init": float(args.atom_init),
        "eps": 1e-6,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "eot_id": eot_id,
    }

    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    model = M.MHGAU(model_cfg).to(device)
    model.reset_parameters(seed=args.seed)
    if use_ddp and world > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    # DualSurface (InSurface + SurfHead) morphological 4-channel owner LUTs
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
                f"unique_owner_frac=[priv={ratios[0]:.3f}, canon={ratios[1]:.3f}, "
                f"pre3={ratios[2]:.3f}, suf3={ratios[3]:.3f}]",
                flush=True,
            )

    n_params = sum(p.numel() for p in model.parameters())
    layer_windows = [int(blk.window) for blk in model.layers]
    if rank == 0:
        print(
            f"[model] Pure-Static MHGAU {args.layers}L x {args.hidden}D (mlp={args.mlp_dim}) "
            f"V={V} params={n_params / 1e6:.2f}M windows={layer_windows[:6]}...",
            flush=True,
        )

    # Optimizer: ZeRO-1 ShardedSplitMuonH + emb_wd + RowEq-AdamH + cooldown_b2 + Multi-Horizon Sphere SWA/BEMA
    opt = OZ.ShardedSplitMuonH(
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

    # LR scaling matching exp04 proven MuonH scale
    base_lr = 0.015 * float(args.lr_mult) * math.sqrt(768.0 / float(args.hidden))
    peak_lr = base_lr
    adam_lr_ratio = 0.35

    # Fused Dense BF16 CE workspaces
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

    # 20-category lookup tables on GPU (`0..9` = /data/train, `10..19` = extra/ with ExtraRoleGate)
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
        [
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, ex_sys, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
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
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_arg, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_copy_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_arg, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    # MTP prioritizes `<tool_args>` (`6,7,16,17`) > `tc_shell` (`5`) > `copy_src` (`8,18`)
    mtp_cat_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 0.30, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, ex_mtp_tc, 1.0, 1.0, 0.30, 0.0,
        ],
        dtype=torch.float32, device=device,
    )

    # CtxHomoConj: exclude scored `<tool_args>` (`6, 7, 16, 17`) when `--ctx_homo_conj 1` so eval logits stay Bayes-calibrated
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
    rope_cos, rope_sin = M.rope_tables(args.seq_len, args.rope_dim, args.rope_theta, device)
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)

    ema_teacher = None
    kd_gW_pad = None
    kd_g_head_sh = None
    if float(args.ema_pskd_lam) > 0.0:
        ema_teacher = EMATeacher(
            model_cfg=model_cfg,
            student_model=model,
            opt=opt,
            device=device,
            decay=float(args.ema_pskd_decay),
            emb_surf_owners=emb_surf_owners,
            head_surf_owners=head_surf_owners,
        )
        kd_gW_pad = torch.zeros_like(ce_ws.gW_fp32_pad)
        if use_ddp and world > 1 and dist.get_backend() != "gloo":
            kd_g_head_sh = torch.zeros_like(opt.g_head_sh)
        if rank == 0:
            print(
                f"[ema_pskd] enabled: lam={args.ema_pskd_lam} T={args.ema_pskd_temp} "
                f"decay={args.ema_pskd_decay} start_pass={args.ema_pskd_start_pass} "
                f"every={args.ema_pskd_every} direct_leaf={ema_teacher.use_direct_leaf}",
                flush=True,
            )

    memgate = (
        MemGate64(
            n_blocks=max(1, (int(len(toks)) + 63) // 64),
            device=device,
            u_min_nats=args.memgate_u_min,
            ratio_thr=args.memgate_ratio,
            w_floor=args.memgate_floor,
        )
        if bool(args.memgate)
        else None
    )
    raw_nll_buf = None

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

    def pack_main(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_main, sess_hashes,
            one_win_per_sess=bool(args.main_one_win),
            ctx_warmup=args.ctx_warmup,
            epoch=ep,
            layer_windows=layer_windows,
            window_jitter=bool(args.main_window_jitter),
        )

    def pack_cool(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
            one_win_per_sess=bool(args.cool_one_win),
            ctx_warmup=args.ctx_warmup,
            epoch=ep,
            layer_windows=layer_windows,
            window_jitter=False,
        )

    # Progressive 3-stage sequence-length curriculum: T/4 -> T/2 -> T (constant tokens/step = B*T)
    base_B = max(world, int(args.batch))
    base_T = int(args.seq_len)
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

    # Zero-Idle Runtime Extra-Data Discovery + OpenHandsBashNorm(c5+c4) Multi-Rank Streamer
    extra_streamer = None
    extra_subsets_meta = []
    extra_root = os.path.join(train_dir, "extra")
    if args.extra_families != "none" and args.extra_p_max > 0.0 and os.path.isdir(extra_root):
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
                dist_mod=(dist if use_ddp else None),
                families=args.extra_families,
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
                subsets=kept_subs,
                prof=target_prof,
                tok=ctok,
                tagger=tagger,
                hold_repos_canon=hold_repos_canon,
                train_all_repos_canon=train_all_repos_canon,
                train_res0_only_canon=train_res0_only_canon,
                slab_dir=slab_dir,
                rank=rank,
                world=world,
                seed=args.seed,
                apply_bash_norm=(args.extra_families != "native+bash_raw"),
                slab_target_toks=int(args.extra_slab_toks),
                max_total_toks=int(args.extra_max_toks),
                r2_py_stride=int(args.extra_r2_py_stride),
                role_gate=bool(args.extra_role_gate),
            )
            extra_streamer.start()
            extra_subsets_meta = [
                {"name": s.name, "family": s.family, "weight": round(s.weight, 4), "kl": round(s.cmd_4g_kl, 4)}
                for s in kept_subs
            ]
            if rank == 0:
                print(
                    f"[extra] discovered {len(kept_subs)} subsets in {time.perf_counter() - t_ex0:.2f}s "
                    f"(families={args.extra_families}, bash_norm={args.extra_families != 'native+bash_raw'}, "
                    f"p_max={args.extra_p_max:.2f}, anneal={args.extra_anneal_start:.2f}->{args.extra_anneal_end:.2f}, "
                    f"hold_blocked_set={len(hold_repos_canon)}): "
                    + ", ".join(f"{s.name}({s.family[:4]}:w={s.weight:.2f})" for s in kept_subs),
                    flush=True,
                )

    def make_loader(T_req, B_req, cool: bool, start_ep=0, start_frac=0.0, extra_prob: float = 0.0):
        return DU.StageLoader(
            toks, cats_mmap, T_req, B_req, rank, world,
            data_seed=args.seed + (9000 if cool else 0),
            bos_id=bos_id, eos_id=eos_id,
            work_match_block=args.work_match_block,
            epoch_cache=epoch_cache_cool if cool else epoch_cache_main,
            pack_fn=pack_cool if cool else pack_main,
            start_ep=start_ep, start_frac=start_frac, autostart=True,
            extra_streamer=(None if cool else extra_streamer),
            extra_prob=(0.0 if cool else float(extra_prob)),
        )

    loader = make_loader(cur_T, cur_B, cool=False)
    use_direct_leaf = (device.type == "cuda") and (opt.bf16_layer_views is not None)
    head_works = []
    est_toks_per_ep_main = max(
        1,
        int(round(float(np.sum(p_inc_main.astype(np.float64) * (offs[:, 1] - offs[:, 0]))))),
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

    last_kd_loss_t = torch.zeros((), dtype=torch.float32, device=device)
    kd_steps_run = 0

    def run_step(
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float,
        mom_cd_cur: float, b2_cd_cur: float, t_frac_cur: float, batch_mult: float, pass_est: float,
        step_idx: int = 0,
    ):
        nonlocal last_kd_loss_t, kd_steps_run
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, cat_in, blk_tgt = batch_tuple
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
        if memgate is not None:
            mg_w = memgate.compute_weights(blk_tgt, valid, reg_sc=reg_sc)
            if mg_w is not None:
                w_tot = w_tot * mg_w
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
        w_work = (
            dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
            if (use_ddp and world > 1)
            else None
        )

        # Annealed input/head regularizers (NEFTune + Copy-Safe Context Token Dropout + Emb/Head Dropout)
        nef_cur = float(args.neftune_eta) * reg_sc
        tdrop_cur = float(args.noncopy_tok_drop) * reg_sc
        edrop_cur = float(args.emb_drop) * drop_sc
        hdrop_cur = float(args.head_drop) * drop_sc
        tok_drop_mask = None
        if tdrop_cur > 0.0:
            cat_in_b = cat_in % 10
            tok_drop_mask = (
                (cat_in_b == 0) | (cat_in_b == 2) | (cat_in_b == 3) | (cat_in_b == 4) | (cat_in_b == 9)
            )

        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

        opt.zero_grads()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()

        h = model.hidden(
            ids, cos, sin, doc_keep, cu, mx,
            log_pos=log_pos, sink_local=sink_local,
            bf16_layer_views=opt.bf16_layer_views if use_direct_leaf else None,
            w_ve_all_leaf=opt.w_ve_all_leaf if use_direct_leaf else None,
            neftune_eta=nef_cur,
            tok_drop_p=tdrop_cur,
            tok_drop_mask=tok_drop_mask,
            emb_drop_p=edrop_cur,
        )
        h_ce = F.dropout(h, p=hdrop_cur, training=True) if hdrop_cur > 0.0 else h

        nonlocal raw_nll_buf
        if memgate is not None:
            if raw_nll_buf is None or raw_nll_buf.shape[0] != tgt.shape[0]:
                raw_nll_buf = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
            tok_nll_arg = raw_nll_buf
        else:
            tok_nll_arg = None

        loss_main = CK.FusedDenseBF16CE.apply(
            h_ce, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True, float(args.z_loss_coeff), tok_nll_arg, head_surf_owners,
        )
        if memgate is not None and tok_nll_arg is not None:
            memgate.update(blk_tgt, valid, tok_nll_arg)

        total_loss = loss_main

        kd_active = (
            (ema_teacher is not None)
            and (step_idx > 0)
            and (pass_est >= float(args.ema_pskd_start_pass))
            and (step_idx % max(1, int(args.ema_pskd_every)) == 0)
        )
        W_det = None
        if kd_active or mtp_active:
            W_det = (
                CK.compose_surface_matrix(opt.head_act.detach(), head_surf_owners)
                if head_surf_owners is not None
                else opt.head_act.detach()
            )

        kd_head_work = None
        if kd_active:
            h_t_all = ema_teacher.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos, sink_local)
            idx_a = torch.nonzero(a_mask > 0.5, as_tuple=False).reshape(-1)
            h_s_sel = h_ce.index_select(0, idx_a)
            h_t_sel = h_t_all.index_select(0, idx_a)
            W_t = (
                CK.compose_surface_matrix(ema_teacher.ema_head_act, head_surf_owners)
                if head_surf_owners is not None
                else ema_teacher.ema_head_act
            )
            loss_kd = ChunkedArgsKL.apply(
                h_s_sel, h_t_sel, W_det, W_t,
                w_stats[3], float(args.ema_pskd_temp), float(args.ema_pskd_lam),
                1024, kd_gW_pad, head_surf_owners,
            )
            total_loss = total_loss + loss_kd
            last_kd_loss_t = loss_kd.detach()
            kd_steps_run += 1
            if use_ddp and world > 1:
                if kd_g_head_sh is not None and dist.get_backend() != "gloo":
                    kd_head_work = dist.reduce_scatter_tensor(
                        kd_g_head_sh, kd_gW_pad, op=dist.ReduceOp.AVG, async_op=True
                    )
                else:
                    kd_head_work = dist.all_reduce(kd_gW_pad, op=dist.ReduceOp.AVG, async_op=True)

        if mtp_active:
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                h2_in = h.index_select(0, idx2)
                e1_2 = _lookup_embed_det(model, tgt.index_select(0, idx2), emb_surf_owners)
                z2 = mtp_mod.head2(h2_in, e1_2)
                tgt2 = tgt.index_select(0, idx2 + 1)
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False, 0.0, None, None,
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
                    None, 0.0, False, 0.0, None, None,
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

        if kd_active:
            if head_works:
                for wk in head_works:
                    wk.wait()
                head_works.clear()
            if kd_head_work is not None:
                kd_head_work.wait()
            if use_ddp and world > 1 and kd_g_head_sh is not None and dist.get_backend() != "gloo":
                opt.g_head_sh.add_(kd_g_head_sh)
            else:
                ce_ws.gW_fp32_pad.add_(kd_gW_pad)

        opt.step(
            lr=lr_cur, adam_lr=adam_lr_cur,
            gW_full_or_pad=ce_ws.gW_fp32_pad,
            head_works_list=head_works,
            mom_cd_frac=mom_cd_cur,
            batch_mult=batch_mult,
            b2_cd_frac=b2_cd_cur,
            lr_frac=(lr_cur / max(1e-12, peak_lr)),
        )

        if ema_teacher is not None:
            ema_teacher.update()

        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            for pg in mtp_opt.param_groups:
                pg["lr"] = max(1e-5, adam_lr_cur * 1.5)
            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
            mtp_opt.step()

        return loss_main.detach()

    # ------------------------------------------------------------------ 7. Unclocked Compile Warmup + Clean State Reset
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

    first_batch = loader.next(device)
    if device.type == "cuda":
        opt.warmup_compiled_helpers()
        run_step(first_batch, 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, step_idx=0)
        torch.cuda.synchronize()
        model.load_state_dict(init_sd)
        opt.reset_from_model()
        if ema_teacher is not None:
            ema_teacher.reset_from_student(model, opt)
            last_kd_loss_t.zero_()
            kd_steps_run = 0
        if memgate is not None:
            memgate.reset()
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
            f"target_wall={args.target_train_wall:.1f}s post_reserve={post_res:.1f}s train_budget={budget_s:.1f}s",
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
    avg_dt = 0.12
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
            air_alpha_frac=args.air_alpha_frac,
        )
        adam_lr_cur = lr_cur * adam_lr_ratio
        pass_est = float(train_tokens_est) / float(est_toks_per_ep_main)

        loss_v = run_step(
            batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur,
            t_frac_sched, cur_batch_mult, pass_est, step_idx=step,
        )
        if memgate is not None and use_ddp and world > 1 and (step % max(1, int(args.memgate_sync_every)) == 0):
            memgate.sync_ddp()

        # Optional BEMA anchor capture (off by default after nanotb/268 falsification)
        if bool(args.use_swa) and bool(args.use_bema) and (not bema_anchored) and t_frac_sched >= args.swa_mid_start:
            opt.capture_bema_anchor()
            bema_anchored = True
            if rank == 0:
                print(f"[bema] captured anchor at step={step} tf={t_frac_sched:.3f}", flush=True)

        # Multi-horizon shard-local SWA + EDM2 Power-EMA banks (`wide`, `mid`, `tight`, `pema_010`, `pema_020`)
        if bool(args.use_swa) and (step % max(1, int(args.swa_every)) == 0):
            if t_frac_sched >= 0.15:
                opt.update_pema("pema_010", t_frac_sched, 6.94)
                opt.update_pema("pema_020", t_frac_sched, 1.94)
            if t_frac_sched >= args.swa_wide_start:
                opt.update_swa("wide")
            if t_frac_sched >= args.swa_mid_start:
                opt.update_swa("mid")
            if t_frac_sched >= args.swa_tight_start:
                opt.update_swa("tight")

        go = clock.stop()

        # Periodic clock sync + stage/phase transitions + live seen/unseen gap checkpoints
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

        # Extra-data slab sync + smooth p_extra(t_frac) -> 0.00 pure `/data/train` WSD cooldown
        if extra_streamer is not None:
            p_ex_cur = EBN.compute_extra_mix_prob(
                t_frac_now,
                p_max=float(args.extra_p_max),
                ramp_in_end=float(args.extra_ramp_in),
                anneal_start=float(args.extra_anneal_start),
                anneal_end=float(args.extra_anneal_end),
            )
            loader.set_extra_prob(0.0 if in_cool_phase else p_ex_cur)
            if t_frac_now >= float(args.extra_anneal_end):
                extra_streamer.stop()
            elif (step == 2) or (step % max(1, int(args.extra_sync_every)) == 0):
                n_slabs = extra_streamer.sync_slabs(dist if (use_ddp and world > 1) else None)
                if rank == 0 and (step == 2 or step % max(1, int(args.extra_sync_every) * 4) == 0):
                    ns, nd, nt = extra_streamer.stats_summary()
                    print(
                        f"[extra] step={step} tf={t_frac_now:.3f} p_extra={p_ex_cur:.3f} "
                        f"slabs={ns} docs={nd:,} toks={nt/1e6:.1f}M "
                        f"bins_drawn(ex/tr)={loader.extra_bins_drawn}/{loader.train_bins_drawn}",
                        flush=True,
                    )

        # Stage progression (T/4 -> T/2 -> T)
        want_stage = cur_stage
        if len(stages) == 3:
            if t_frac_now >= args.stage2_end:
                want_stage = 2
            elif t_frac_now >= args.stage1_end:
                want_stage = 1
        want_cool = bool(args.two_phase_curr) and (t_frac_now >= args.cool_phase_start) and (want_stage == len(stages) - 1)

        if (want_stage != cur_stage) or (want_cool != in_cool_phase):
            ep_cur, frac_cur = loader.cursor_state(stage_steps)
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

        # Live seen_train vs unseen_val memorization-gap checkpoint (read-only diagnostic eval, outside clock)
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
                model, unseen_val_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
            )
            m_seen = eval_static_docs_bpb(
                model, seen_train_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
            )
            gap_v = m_unseen["args_bpb"] - m_seen["args_bpb"]
            rec = {
                "step": step,
                "tf": round(t_frac_now, 4),
                "target_tf": target_f,
                "tokens": int(total_tokens),
                "passes": round(pass_est, 3),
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
            kd_s = f" kd={float(last_kd_loss_t.item()):.4f}({kd_steps_run})" if ema_teacher is not None else ""
            print(
                f"[step {step:5d}] tf={t_frac_now:.3f} B={cur_B} T={cur_T} cool={int(in_cool_phase)} "
                f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f}{kd_s} "
                f"lr={lr_cur:.5f} passes={pass_est:.2f} tok/s={tps / 1e6:.2f}M wall={elapsed_s:.1f}s",
                flush=True,
            )

        # Stopping condition (synchronized across all ranks)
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
    if extra_streamer is not None:
        extra_streamer.stop()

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
            if bema_anchored:
                if opt.swa_count("mid") >= 2:
                    cand_list.append(("bema_mid_025", "mid", True, 0.25))
                    cand_list.append(("bema_mid_050", "mid", True, 0.50))
                if opt.swa_count("tight") >= 2:
                    cand_list.append(("bema_tight_025", "tight", True, 0.25))

        for name, bk, sph, bema_a in cand_list:
            if bk is None:
                opt.restore_final_to_model()
            elif isinstance(bk, list):
                opt.sync_swa_blend_to_model(bk, sphere_reproject=sph)
            else:
                opt.sync_swa_to_model(bank=bk, sphere_reproject=sph, bema_alpha=bema_a)
            res = eval_static_docs_bpb(
                model, val_sel_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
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

        # Apply winning candidate to model
        win_bk, win_sph, win_bema = best_cfg
        if win_bk is None:
            opt.restore_final_to_model()
        elif isinstance(win_bk, list):
            opt.sync_swa_blend_to_model(win_bk, sphere_reproject=win_sph)
        else:
            opt.sync_swa_to_model(bank=win_bk, sphere_reproject=win_sph, bema_alpha=win_bema)
        if rank == 0:
            print(f"[swa_sel] WINNER={best_name} val_sel_args_bpb={best_val_sel:.5f}", flush=True)

    # Fold DualSurface bit-exactly before static temperature calibration & final gap readout
    model.fold_surface_weights_()

    # Single-pass unseen-repo (`val_sel`) static temperature calibration folded directly into `lm_head.weight`
    best_tau = 1.0
    temp_cal_val_bpb = float("nan")
    temp_cal_base_bpb = float("nan")
    if len(val_sel_docs) > 0:
        best_tau, temp_cal_val_bpb, temp_cal_base_bpb = calibrate_static_temp_val_sel(
            model, val_sel_docs, pb_lens_gpu, rope_cos, rope_sin,
            args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
        )
        if best_tau != 1.0:
            with torch.no_grad():
                model.lm_head.weight.mul_(1.0 / best_tau)
        if rank == 0:
            print(
                f"[temp_cal] tau*={best_tau:.3f} folded into lm_head.weight | "
                f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f})",
                flush=True,
            )

    # Final unbiased memorization gap readout on strictly disjoint `unseen_val` vs `seen_train`
    final_unseen = {}
    final_seen = {}
    final_gap = float("nan")
    if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
        final_unseen = eval_static_docs_bpb(
            model, unseen_val_docs, pb_lens_gpu, rope_cos, rope_sin,
            args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
        )
        final_seen = eval_static_docs_bpb(
            model, seen_train_docs, pb_lens_gpu, rope_cos, rope_sin,
            args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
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

    if rank == 0:
        t_tot = float(clock.total())
        cfg_out = {
            "model": model_cfg,
            "test_time_adaptation": False,
            "dual_surface_folded": bool(use_in_surf or use_head_surf),
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
        }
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
            "holdout_repo_overlap": int(repo_overlap),
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
            "val_sel_results": swa_results,
            "final_seen": final_seen,
            "final_unseen": final_unseen,
            "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
            "gap_curve": gap_curve,
            "kd_steps_run": int(kd_steps_run),
            "sub10_fast_active": bool(sub10_fast_repos is not None),
            "extra_subsets": extra_subsets_meta,
            "extra_slabs_stats": (extra_streamer.stats_summary() if extra_streamer is not None else (0, 0, 0)),
            "args": vars(args),
        }
        with open(os.path.join(args.out, "train_meta.json"), "w") as f:
            json.dump(meta_out, f, indent=2)
        print(
            f"[done] saved pure-static checkpoint to {args.out} | steps={step} "
            f"toks={total_tokens:,} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
            flush=True,
        )

    if use_ddp:
        dist.barrier()
    if extra_streamer is not None:
        extra_streamer.cleanup()
    # Clean up temporary retok/pretag mmap dir on rank 0
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and (tmp_dir.startswith("/tmp") or tmp_dir.startswith("/dev/shm")):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
