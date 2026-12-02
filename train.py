"""Group B Pure-Static Anti-Memorization Flagship Trainer (`sr-35/exp07`).

Zero pointer / zero copy-mixer / zero test-time-adaptation (`test_time_adaptation=false`).
Strictly from scratch on `--data` (`/data/train`), strictly causal & stateless.

Core Group B stack:
  1. Fast non-blocking setup: `pyarrow` 16MB AsyncMetadataScanner + `sr-56/span-role-tagger` (`AtomicThinkMixin`).
  2. Zero-cost bug fixes: `CtxHomoConj` (context-only conjugate supervision; scored `<tool_args>` stays
     Bayes-calibrated) + `Unbiased-MTP` (random tie-break jitter for uniform cross-bin coverage).
  3. Compile-away `DualSurface` (`InSurface` + `SurfHead`): 4-channel morphological sharing
     (`D/2` private, `D/4` canonical stem, `D/8` prefix3, `D/8` suffix3) on both `embed` and `lm_head`,
     bit-exact folded via `model.fold_surface_weights_()` before checkpoint save (`0.000s` eval overhead).
  4. Two-phase anti-memorization data curriculum:
     - Main phase (`tf < cool_phase_start`): `one_win_per_sess=False` + per-epoch deterministic `window_jitter`
       + broad `resampler_main` (`tier_a_frac=0.92, res0_rel=0.65, dup_rel=0.50, repo_alpha=0.35`) -> ~1.48B
       tok/epoch (~40% fewer passes over `/data/train`).
     - Cooldown phase (`tf >= cool_phase_start`): `one_win_per_sess=True` + tightened `resampler_cool`
       (`tier_a_frac=0.75, res0_rel=0.35, dup_rel=0.25, repo_alpha=0.50`) matching exact 32K eval geometry.
  5. `IBD-Mask`: intra-session duplicate `<tool_response>` lines (`cat=9`, occurrence #2+) damped to `0.20x`
     of `w_tool` (preserving occurrence #1 and `copy_src` `cat=8`) + system prompt (`cat=1`) damping after pass 1.
  6. Optimizer & regularization: `1-sqrt` WSD straight-to-zero cooldown (`min_lr_frac=0.015`), cooldown `beta2`
     ramp (`0.98->0.992` Adam/AdamH, `0.95->0.985` NorMuonH), decoupled `emb_wd=0.03` on `embed.weight`,
     plus pluggable `exp06` H100 winners (`--z_loss_coeff`, `--neftune_eta`, `--noncopy_tok_drop`).
  7. Multi-horizon Frobenius-sphere SWA (`wide/mid/tight`) + lag-free BEMA extrapolation, selected on disjoint
     unseen-repo `val_sel` (32 docs), with live & final unbiased memorization gap tracked on disjoint
     `seen_train` (16 docs) vs `unseen_val` (24 docs).
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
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
    # Pure-static MHGAU trunk architecture
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2048)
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
    ap.add_argument("--lr_mult", type=float, default=0.85)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.55)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.62)
    ap.add_argument("--decay_shape", type=str, default="1-sqrt", choices=["1-sqrt", "linear", "cosine"])
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--head_row_eq", type=float, default=0.15,
                    help="RowEq-AdamH radial norm equalization on lm_head private slice (sr-26/exp04).")
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # Group C: Pure-Static K=2 Heterogeneous Ensemble (`Deep 24L x 1024D` + `Wide 16L x 1280D`)
    ap.add_argument("--ensemble_k", type=int, default=2, choices=[1, 2])
    ap.add_argument("--member0_frac", type=float, default=0.50)
    ap.add_argument("--m1_layers", type=int, default=16)
    ap.add_argument("--m1_hidden", type=int, default=1280)
    ap.add_argument("--m1_mlp_dim", type=int, default=3072)
    ap.add_argument("--m1_heads", type=int, default=20)
    ap.add_argument("--m1_kv_heads", type=int, default=20)
    ap.add_argument("--m1_seed_delta", type=int, default=1337)
    ap.add_argument("--m1_extra_b_subsets", type=str, default="c8,b3,c11,c12")
    ap.add_argument("--m1_extra_p_a", type=float, default=0.28)
    ap.add_argument("--m1_extra_p_b", type=float, default=0.32)
    ap.add_argument("--m1_extra_b_res0_prob", type=float, default=0.10)
    ap.add_argument("--m1_extra_b_r2_prob", type=float, default=0.22)
    # Group B: DualSurface + Anti-Memorization Regularizers (pluggable exp06 winners)
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=2e-4)
    ap.add_argument("--neftune_eta", type=float, default=0.03)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.02)
    ap.add_argument("--head_drop", type=float, default=0.02)
    ap.add_argument("--memgate", type=int, default=0)
    ap.add_argument("--memgate_u_min", type=float, default=0.45)
    ap.add_argument("--memgate_ratio", type=float, default=0.65)
    ap.add_argument("--memgate_floor", type=float, default=0.25)
    ap.add_argument("--memgate_sync_every", type=int, default=256)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--reg_anneal_start", type=float, default=0.50)
    ap.add_argument("--reg_anneal_end", type=float, default=0.70)
    # Group C: Zero-Stall Two-Tier Streaming `/data/train/extra/` Pretrain -> Midtrain -> 100%-Target Cooldown
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_dir", type=str, default="", help="Defaults to <data>/extra if empty")
    ap.add_argument("--extra_a_subsets", type=str, default="b4,b1,a")
    ap.add_argument("--extra_b_subsets", type=str, default="b3,c8,c12")
    ap.add_argument("--extra_p_a", type=float, default=0.32)
    ap.add_argument("--extra_p_b", type=float, default=0.28)
    ap.add_argument("--extra_mid_start", type=float, default=0.72)
    ap.add_argument("--extra_cool_start", type=float, default=0.84)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_b_res0_prob", type=float, default=0.10)
    ap.add_argument("--extra_b_unk_prob", type=float, default=0.50)
    ap.add_argument("--extra_a_r2_prob", type=float, default=0.60)
    ap.add_argument("--extra_b_r2_prob", type=float, default=0.18)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_args_scale", type=float, default=1.25)
    ap.add_argument("--extra_src_scale", type=float, default=1.15)
    ap.add_argument("--extra_style_scale", type=float, default=0.20)
    ap.add_argument("--extra_ctx_scale", type=float, default=0.30)
    ap.add_argument("--extra_sys_scale", type=float, default=0.00)
    # Group B: Two-Phase Anti-Memorization Data Curriculum + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.84)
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
    ap.add_argument("--cool_res0_rel", type=float, default=0.25)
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
    # Multi-Horizon Sphere-SWA + BEMA + Internal Seen/Unseen Gap Tracking
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.68)
    ap.add_argument("--swa_mid_start", type=float, default=0.82)
    ap.add_argument("--swa_tight_start", type=float, default=0.90)
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--val_sel_docs", type=int, default=32)
    ap.add_argument("--unseen_val_docs", type=int, default=32)
    ap.add_argument("--seen_train_docs", type=int, default=24)
    ap.add_argument("--gap_eval_fracs", type=str, default="0.25,0.50,0.75,0.90")
    # Kernels & Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=21150.0)
    ap.add_argument("--post_reserve_s", type=float, default=240.0)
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
    (folded directly into `lm_head.weight` -> 0.000s inference overhead, 100% pure-static, zero /data/dev access)."""
    tau_grid = [0.88, 0.92, 0.95, 0.98, 1.00, 1.02, 1.04, 1.06, 1.09, 1.12, 1.16, 1.20, 1.25, 1.32, 1.40]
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


@torch.no_grad()
def calibrate_ensemble_val_sel(
    models,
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
    """Single-pass distributed OOS `(w0*, t_ens*)` calibration for K=2 pure-static `_EnsembleM` on `val_sel`.

    Matches `model._EnsembleM.forward` bit-exactly:
      `log_p_mix(v) = logaddexp(log_softmax(lg0 / t_ens)[v] + log(w0), log_softmax(lg1 / t_ens)[v] + log(1 - w0))`
    Because `sum_v exp(log_p_mix(v)) == 1`, exact token NLL is `-log_p_mix[tgt]` using only 1D target log-probs.
    """
    assert len(models) == 2
    w0_grid = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    t_grid = [0.92, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.10]
    n_w, n_t = len(w0_grid), len(t_grid)
    lw0_t = torch.tensor([math.log(w) for w in w0_grid], dtype=torch.float32, device=device)
    lw1_t = torch.tensor([math.log(1.0 - w) for w in w0_grid], dtype=torch.float32, device=device)

    for m in models:
        m.eval()
        m.mark_weights_dirty()
    dt_w = torch.bfloat16 if device.type == "cuda" else torch.float32
    Ws = [m.effective_lm_head_weight(dt_w).contiguous() for m in models]
    S = max(1, seq_len // 2)

    nll_grid = torch.zeros((n_t, n_w), dtype=torch.float64, device=device)
    nll_indiv = torch.zeros(2, dtype=torch.float64, device=device)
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
                cats_t = torch.from_numpy(w_cats).to(device=device, dtype=torch.long)
                cu, mx, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_t.unsqueeze(0), eos_id=eos_id)
                lo_pos = max(1, prev - start)
                if lo_pos < T_w:
                    tgt_all = ids_t[lo_pos:T_w]
                    cat_all = cats_t[lo_pos:T_w]
                    inp_prev = ids_t[lo_pos - 1 : T_w - 1]
                    valid_a = (inp_prev != eos_id) & (tgt_all != eos_id) & ((cat_all == 6) | (cat_all == 7))
                    idx_a = torch.nonzero(valid_a, as_tuple=False).squeeze(-1)
                    if idx_a.numel() > 0:
                        cos = rope_cos.index_select(0, pos_ids)
                        sin = rope_sin.index_select(0, pos_ids)
                        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                        sink_local = (~doc_keep) | (ids_t == eot_id) if eot_id >= 0 else (~doc_keep)
                        hs_a = []
                        for m in models:
                            h = m.hidden(
                                ids_t, cos, sin, doc_keep, cu, max(1, mx),
                                log_pos=log_pos, sink_local=sink_local,
                            )
                            hs_a.append(h[lo_pos - 1 : T_w - 1].index_select(0, idx_a))
                            del h
                        tgt_a = tgt_all.index_select(0, idx_a)
                        tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                        na = tgt_a.numel()
                        for c0 in range(0, na, 2048):
                            c1 = min(na, c0 + 2048)
                            tc = tgt_a[c0:c1]
                            lg0 = (hs_a[0][c0:c1].to(dt_w) @ Ws[0].t()).float()
                            lg1 = (hs_a[1][c0:c1].to(dt_w) @ Ws[1].t()).float()
                            for ti, tau in enumerate(t_grid):
                                inv_t = 1.0 / tau
                                lp0 = F.log_softmax(lg0 * inv_t, dim=-1).gather(-1, tc[:, None]).squeeze(-1)
                                lp1 = F.log_softmax(lg1 * inv_t, dim=-1).gather(-1, tc[:, None]).squeeze(-1)
                                if tau == 1.00:
                                    nll_indiv[0] -= lp0.to(torch.float64).sum()
                                    nll_indiv[1] -= lp1.to(torch.float64).sum()
                                mix_lp = torch.logaddexp(lp0[:, None] + lw0_t[None, :], lp1[:, None] + lw1_t[None, :])
                                nll_grid[ti] -= mix_lp.to(torch.float64).sum(dim=0)
                            del lg0, lg1
                        del hs_a
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(nll_indiv, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)

    tb = float(tot_bytes[0].item())
    if tb <= 0.0:
        return 0.5, 1.0, float("nan"), float("nan"), [float("nan"), float("nan")]
    inv_ln2 = 1.0 / math.log(2.0)
    bpbs = (nll_grid.cpu().numpy() * inv_ln2) / tb
    indiv_bpbs = [float(x) * inv_ln2 / tb for x in nll_indiv.cpu().tolist()]
    i_t1 = t_grid.index(1.00)
    i_w50 = w0_grid.index(0.50)
    bpb_eq = float(bpbs[i_t1, i_w50])
    flat_best = int(np.argmin(bpbs))
    bt, bw = divmod(flat_best, n_w)
    bpb_best = float(bpbs[bt, bw])
    if bpb_best < bpb_eq - 1e-5:
        return float(w0_grid[bw]), float(t_grid[bt]), bpb_best, bpb_eq, indiv_bpbs
    return 0.50, 1.00, bpb_eq, bpb_eq, indiv_bpbs


@torch.no_grad()
def eval_ensemble_docs_bpb(
    models,
    weights,
    temps,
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
    """Exact distributed sliding-window BPB evaluation for `_EnsembleM` on `docs`."""
    for m in models:
        m.eval()
        m.mark_weights_dirty()
    dt_w = torch.bfloat16 if device.type == "cuda" else torch.float32
    Ws = [m.effective_lm_head_weight(dt_w).contiguous() for m in models]
    log_ws = [math.log(max(1e-12, float(w))) for w in weights]
    inv_ts = [1.0 / max(1e-6, float(t)) for t in temps]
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
                cu, mx, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_t, eos_id=eos_id)
                ids_flat = ids_t.reshape(-1)
                t_start = max(1, prev_scored - lo)
                if t_start < L:
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sl = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
                    hs_pred = []
                    for m in models:
                        h = m.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, mx), log_pos=lp, sink_local=sl)
                        hs_pred.append(h[t_start - 1 : L - 1])
                        del h
                    tgt = ids_flat[t_start:L]
                    cat_t = torch.from_numpy(w_cats[t_start:L]).to(device=device, dtype=torch.uint8)
                    inp_prev = ids_flat[t_start - 1 : L - 1]
                    valid = (inp_prev != eos_id) & (tgt != eos_id)
                    nll = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
                    for c0 in range(0, tgt.shape[0], 2048):
                        c1 = min(tgt.shape[0], c0 + 2048)
                        tc = tgt[c0:c1]
                        acc_lp = None
                        for hp, W, lw, it in zip(hs_pred, Ws, log_ws, inv_ts):
                            lg = (hp[c0:c1].to(dt_w) @ W.t()).float()
                            lp_t = F.log_softmax(lg * it, dim=-1).gather(-1, tc[:, None]).squeeze(-1) + lw
                            acc_lp = lp_t if acc_lp is None else torch.logaddexp(acc_lp, lp_t)
                            del lg
                        nll[c0:c1] = -acc_lp
                    del hs_pred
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
    }


def _reg_decay_scale(t_frac: float, start: float, end: float) -> float:
    if t_frac <= start:
        return 1.0
    if t_frac >= end:
        return 0.0
    return max(0.0, 1.0 - (t_frac - start) / max(1e-6, end - start))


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


def _make_extra_mgr(
    args, ctok, tagger, rank: int, world: int, seed: int,
    b_subsets: str, p_a: float, p_b: float, b_res0_prob: float,
    a_r2_prob: float = 0.60, b_r2_prob: float = 0.18,
    hold_repos=None, train_res1_repos=None, train_all_repos=None,
    tag: str = "extra",
):
    if not bool(args.extra_enable):
        return None
    extra_dir = args.extra_dir if args.extra_dir else os.path.join(args.data, "extra")
    mgr = ES.ExtraCurriculumManager(
        extra_dir=extra_dir,
        ctok=ctok,
        tagger=tagger,
        rank=rank,
        world=world,
        seed=seed,
        ctx_warmup=args.ctx_warmup,
        a_subsets=args.extra_a_subsets,
        b_subsets=b_subsets,
        p_a_plateau=p_a,
        p_b_plateau=p_b,
        mid_start=args.extra_mid_start,
        cool_start=args.extra_cool_start,
        cool_p_a=args.extra_cool_p_a,
        b_res0_prob=b_res0_prob,
        b_unk_prob=args.extra_b_unk_prob,
        a_r2_prob=a_r2_prob,
        b_r2_prob=b_r2_prob,
        hold_repos=hold_repos,
        train_res1_repos=train_res1_repos,
        train_all_repos=train_all_repos,
        extra_role_gate=bool(args.extra_role_gate),
    )
    if mgr.enabled:
        mgr.start()
        if rank == 0:
            n_h = len(hold_repos) if hold_repos else 0
            n_r1 = len(train_res1_repos) if train_res1_repos else 0
            n_all = len(train_all_repos) if train_all_repos else 0
            print(
                f"[{tag}] started per-rank streaming from {extra_dir} | "
                f"a={args.extra_a_subsets} (p={p_a:.2f}, r2={a_r2_prob:.2f}) "
                f"b={b_subsets} (p={p_b:.2f}, r2={b_r2_prob:.2f}, res0={b_res0_prob:.2f}, unk={args.extra_b_unk_prob:.2f}) | "
                f"role_gate={bool(args.extra_role_gate)} hold_excl={n_h} res1_repos={n_r1} all_repos={n_all} | "
                f"mid={args.extra_mid_start:.2f} cool={args.extra_cool_start:.2f} cool_p_a={args.extra_cool_p_a:.2f}",
                flush=True,
            )
        return mgr
    if rank == 0:
        print(f"[{tag}] no subsets found under {extra_dir}; running on /data/train only", flush=True)
    return None


def _train_one_member(
    member_idx: int,
    spec: dict,
    shared: dict,
    args,
    prestarted_extra_mgr=None,
):
    """Train one pure-static MHGAU member (DualSurface + RowEq-AdamH + ExtraStream -> 100%-target WSD + SWA/BEMA),
    fold DualSurface & static temp calibration, save weights to disk, and release GPU memory cleanly."""
    tag = f"m{member_idx}:{spec['name']}"
    rank = shared["rank"]
    world = shared["world"]
    device = shared["device"]
    use_ddp = shared["use_ddp"]
    ctok = shared["ctok"]
    tagger = shared["tagger"]
    toks = shared["toks"]
    cats_mmap = shared["cats_mmap"]
    offs = shared["offs"]
    sess_hashes = shared["sess_hashes"]
    shard_of = shared["shard_of"]
    eff_shards = shared["eff_shards"]
    val_sel_docs = shared["val_sel_docs"]
    unseen_val_docs = shared["unseen_val_docs"]
    seen_train_docs = shared["seen_train_docs"]
    holdout_set = shared["holdout_set"]
    p_inc_main = shared["p_inc_main"]
    repo_ids_main = shared["repo_ids_main"]
    p_inc_cool = shared["p_inc_cool"]
    repo_ids_cool = shared["repo_ids_cool"]
    w_tc_shell = shared["w_tc_shell"]
    w_reply = shared["w_reply"]
    anneal_min = shared["anneal_min"]
    pb_lens_gpu = shared["pb_lens_gpu"]
    rope_cos = shared["rope_cos"]
    rope_sin = shared["rope_sin"]
    bos_id = shared["bos_id"]
    eos_id = shared["eos_id"]
    eot_id = shared["eot_id"]
    V = shared["V"]
    t_wall0 = shared["t_wall0"]
    est_toks_per_ep_main = shared["est_toks_per_ep_main"]
    emb_surf_owners = shared["emb_surf_owners"]
    head_surf_owners = shared["head_surf_owners"]
    emb_is_owner_4v = shared["emb_is_owner_4v"]
    head_is_owner_4v = shared["head_is_owner_4v"]

    m_seed = int(spec["seed"])
    m_hidden = int(spec["hidden"])
    m_mlp = int(spec["mlp_dim"])
    m_layers = int(spec["layers"])
    m_heads = int(spec["heads"])
    m_kv_heads = int(spec["kv_heads"])
    m_budget_s = float(spec["budget_s"])
    m_wall_deadline = float(spec["wall_deadline"])
    weight_file = str(spec["weight_file"])

    # Launch member-specific ExtraCurriculumManager BEFORE model build/compile warmup so queues fill with 0s stall
    extra_mgr = prestarted_extra_mgr
    if extra_mgr is None:
        extra_mgr = _make_extra_mgr(
            args, ctok, tagger, rank, world,
            seed=m_seed,
            b_subsets=str(spec["extra_b_subsets"]),
            p_a=float(spec["extra_p_a"]),
            p_b=float(spec["extra_p_b"]),
            b_res0_prob=float(spec["extra_b_res0_prob"]),
            a_r2_prob=float(spec.get("extra_a_r2_prob", args.extra_a_r2_prob)),
            b_r2_prob=float(spec.get("extra_b_r2_prob", args.extra_b_r2_prob)),
            hold_repos=shared.get("hold_repos_b"),
            train_res1_repos=shared.get("train_res1_repos_b"),
            train_all_repos=shared.get("train_all_repos_b"),
            tag=f"{tag}/extra",
        )

    holo_gammas = [float(x) for x in args.holo_gammas.split(",") if x.strip()]
    win_sched = [int(x) for x in args.window_schedule.split(",") if x.strip()]
    model_cfg = {
        "vocab": V,
        "hidden": m_hidden,
        "mlp_dim": m_mlp,
        "layers": m_layers,
        "heads": m_heads,
        "kv_heads": m_kv_heads,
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

    torch.manual_seed(m_seed)
    np.random.seed(m_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(m_seed)

    model = M.MHGAU(model_cfg).to(device)
    model.reset_parameters(seed=m_seed)
    if use_ddp and world > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    if emb_surf_owners is not None or head_surf_owners is not None:
        model.set_surface_owners(emb_surf_owners, head_surf_owners)

    n_params = sum(p.numel() for p in model.parameters())
    layer_windows = [int(blk.window) for blk in model.layers]
    if rank == 0:
        print(
            f"[{tag}] Pure-Static MHGAU {m_layers}L x {m_hidden}D (mlp={m_mlp}, H={m_heads}) "
            f"V={V} params={n_params / 1e6:.2f}M row_eq={args.head_row_eq:.2f} "
            f"budget={m_budget_s:.1f}s windows={layer_windows[:6]}...",
            flush=True,
        )

    opt = OZ.ShardedSplitMuonH(
        model, rank=rank, world=world,
        momentum=0.95, beta1=0.90, beta2=0.98, muon_beta2=0.95,
        horizon_b2=bool(args.horizon_b2),
        eps=1e-8, max_grad_norm=1.0, mom_warm_steps=150,
        emb_wd=float(args.emb_wd),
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

    base_lr = 0.015 * float(args.lr_mult) * math.sqrt(768.0 / float(m_hidden))
    peak_lr = base_lr
    adam_lr_ratio = 0.35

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

    w_dead_lut = shared["w_dead_lut"]
    w_ctx_lut = shared["w_ctx_lut"]
    w_sys_lut = shared["w_sys_lut"]
    w_src_lut = shared["w_src_lut"]
    w_synth_lut = shared["w_synth_lut"]
    w_copy_lut = shared["w_copy_lut"]
    mtp_cat_lut = shared["mtp_cat_lut"]
    phi_lut_gpu = shared["phi_lut_gpu"]
    has_conj_vocab = shared["has_conj_vocab"]
    conj_cat_lut = shared["conj_cat_lut"]

    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)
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
    use_direct_leaf = (device.type == "cuda") and (opt.bf16_layer_views is not None)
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
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float,
        mom_cd_cur: float, b2_cd_cur: float, t_frac_cur: float, batch_mult: float, pass_est: float,
    ):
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
        reg_sc = _reg_decay_scale(t_frac_cur, args.reg_anneal_start, args.reg_anneal_end)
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

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
        w_work = (
            dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
            if (use_ddp and world > 1)
            else None
        )

        nef_cur = float(args.neftune_eta) * reg_sc
        tdrop_cur = float(args.noncopy_tok_drop) * reg_sc
        edrop_cur = float(args.emb_drop) * reg_sc
        hdrop_cur = float(args.head_drop) * reg_sc
        tok_drop_mask = None
        if tdrop_cur > 0.0:
            tok_drop_mask = (
                (cat_in == 0) | (cat_in == 2) | (cat_in == 3) | (cat_in == 4) | (cat_in == 9)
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
        if mtp_active:
            W_det = (
                CK.compose_surface_matrix(opt.head_act.detach(), head_surf_owners)
                if head_surf_owners is not None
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

        return loss_main.detach()

    # Unclocked compile warmup + clean state reset
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

    first_batch = loader.next(device)
    if device.type == "cuda":
        opt.warmup_compiled_helpers()
        run_step(first_batch, 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        torch.cuda.synchronize()
        model.load_state_dict(init_sd)
        opt.reset_from_model()
        if memgate is not None:
            memgate.reset()
        if use_mtp:
            mtp_mod.load_state_dict(init_mtp_sd)
            mtp_opt = torch.optim.AdamW(mtp_params, lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)
        torch.cuda.synchronize()
    del init_sd, init_mtp_sd
    if use_ddp:
        dist.barrier()

    # Synchronize member-local clock origin
    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    if rank == 0:
        ctrl_t[0] = float(clock.total())
    if use_ddp and world > 1:
        dist.broadcast(ctrl_t, src=0)
    clock_base_s = float(ctrl_t.item())

    gap_eval_fracs = sorted(float(x) for x in args.gap_eval_fracs.split(",") if x.strip())
    next_gap_idx = 0
    gap_curve = []

    step = 0
    stage_steps = 0
    total_tokens = 0
    cool_pure_train_tokens = 0
    elapsed_s = 0.0
    avg_dt = 0.12
    last_sync_step = 0
    last_sync_tot = 0.0
    bema_anchored = False
    t_loop0 = time.perf_counter()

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
        else:
            est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
            t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))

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
                cool_pure_train_tokens += cur_B * cur_T
            tr_toks_est = float(extra_mgr.toks_train * world + cool_pure_train_tokens)
            pass_est = tr_toks_est / float(est_toks_per_ep_main)
        else:
            pass_est = float(total_tokens) / float(est_toks_per_ep_main)

        loss_v = run_step(
            batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur,
            t_frac_sched, cur_batch_mult, pass_est,
        )
        if memgate is not None and use_ddp and world > 1 and (step % max(1, int(args.memgate_sync_every)) == 0):
            memgate.sync_ddp()

        if bool(args.use_swa) and (not bema_anchored) and t_frac_sched >= args.swa_mid_start:
            opt.capture_bema_anchor()
            bema_anchored = True
            if rank == 0:
                print(f"[{tag}][bema] captured anchor at step={step} tf={t_frac_sched:.3f}", flush=True)

        if bool(args.use_swa) and (step % max(1, int(args.swa_every)) == 0):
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
                ctrl_t[0] = float(clock.total()) - clock_base_s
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
            else min(1.0, elapsed_s / max(1.0, m_budget_s))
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
            loader.stop()
            cur_stage = want_stage
            in_cool_phase = want_cool
            cur_T, cur_B, cur_batch_mult = stages[cur_stage]
            stage_steps = 0
            loader = make_loader(
                cur_T, cur_B, cool=in_cool_phase,
                start_ep=0 if in_cool_phase else ep_cur,
                start_frac=0.0 if in_cool_phase else frac_cur,
            )
            if rank == 0:
                print(
                    f"[{tag}][curr] step={step} tf={t_frac_now:.3f} stage={cur_stage} cool={in_cool_phase} "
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
                model, unseen_val_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
            )
            m_seen = eval_static_docs_bpb(
                model, seen_train_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
            )
            gap_v = m_unseen["args_bpb"] - m_seen["args_bpb"]
            gap_curve.append({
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
            })
            if rank == 0:
                print(
                    f"[{tag}][gap] step={step} tf={t_frac_now:.3f} passes={pass_est:.2f} | "
                    f"seen={m_seen['args_bpb']:.5f} unseen={m_unseen['args_bpb']:.5f} "
                    f"gap={gap_v:+.5f} (synth={m_unseen['synth_bpb']:.5f} copy={m_unseen['copy_bpb']:.5f})",
                    flush=True,
                )

        if rank == 0 and (step == 1 or step % args.log_every == 0):
            a_sum = float(args_stats_out[0].item())
            a_cnt = max(1e-6, float(args_stats_out[1].item()))
            tps = total_tokens / max(1e-3, time.perf_counter() - t_loop0)
            extra_tag = ""
            if extra_mgr is not None:
                es = extra_mgr.stats()
                extra_tag = f" mix={es['share_train']:.2f}/{es['share_a']:.2f}/{es['share_b']:.2f}(q={es['q_a']}/{es['q_b']})"
            print(
                f"[{tag}][step {step:5d}] tf={t_frac_now:.3f} B={cur_B} T={cur_T} cool={int(in_cool_phase)} "
                f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M m_clk={elapsed_s:.1f}s",
                flush=True,
            )

        stop_flag = False
        if args.max_steps > 0:
            stop_flag = step >= args.max_steps
        else:
            wall_hit = (m_wall_deadline > 0.0) and ((time.perf_counter() - t_wall0) >= m_wall_deadline)
            stop_flag = (not go) or (elapsed_s >= m_budget_s) or (rank == 0 and wall_hit)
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
            print(f"[{tag}][extra] final rank-0 stats: {extra_stats}", flush=True)

    # Multi-Horizon Sphere-SWA + BEMA Selection on `val_sel` + Folded Static Temp Cal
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
            for bk in ("wide", "mid", "tight"):
                if opt.swa_count(bk) >= 2:
                    cand_list.append((f"swa_{bk}", bk, False, 0.0))
                    cand_list.append((f"swa_{bk}_sph", bk, True, 0.0))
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
                    f"[{tag}][swa_sel] {name:16s}: val_sel_args_bpb={res['args_bpb']:.5f} "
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
            print(f"[{tag}][swa_sel] WINNER={best_name} val_sel_args_bpb={best_val_sel:.5f}", flush=True)

    model.fold_surface_weights_()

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
                f"[{tag}][temp_cal] tau*={best_tau:.3f} folded into lm_head.weight | "
                f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f})",
                flush=True,
            )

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
                f"[{tag}][final_gap] winner={best_name} tau={best_tau:.3f} | seen={final_seen['args_bpb']:.5f} "
                f"unseen={final_unseen['args_bpb']:.5f} gap={final_gap:+.5f} "
                f"(unseen_synth={final_unseen['synth_bpb']:.5f} unseen_copy={final_unseen['copy_bpb']:.5f})",
                flush=True,
            )
    if swa_clocked:
        clock.stop()

    # Save member checkpoint on rank 0 with Collective-Safe try/except + broadcast
    save_err = None
    if rank == 0:
        try:
            torch.save(model.state_dict(), os.path.join(args.out, weight_file))
        except Exception as exc:
            traceback.print_exc()
            save_err = f"{type(exc).__name__}: {exc}"
    save_err = _bcast_obj(save_err, rank, use_ddp)
    if save_err is not None:
        raise RuntimeError(f"Rank-0 save of {weight_file} failed: {save_err}")

    summary = {
        "name": spec["name"],
        "weight_file": weight_file,
        "steps": step,
        "total_tokens": int(total_tokens),
        "passes_main_est": round(float(total_tokens) / float(est_toks_per_ep_main), 3),
        "member_clock_s": round(elapsed_s, 2),
        "n_params": int(n_params),
        "winner_swa": best_name,
        "static_temp_folded": float(best_tau),
        "val_sel_results": swa_results,
        "final_seen": final_seen,
        "final_unseen": final_unseen,
        "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
        "gap_curve": gap_curve,
        "extra_stats": extra_stats,
    }

    # Release GPU memory completely before next member / ensemble calibration
    del model, opt, ce_ws, mtp_ws, mtp_mod, mtp_opt, mtp_params, mtp_flat_buf, mtp_flat_views
    del loader, epoch_cache_main, epoch_cache_cool, resampler_main, resampler_cool, memgate, raw_nll_buf
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return model_cfg, weight_file, summary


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

    # ------------------------------------------------------------------ 1. Load source tokens + launch AsyncMetadataScanner
    t_setup0 = time.perf_counter()
    src_toks, src_offs = DU.load_source_tokens(args.data)
    n_src_docs = len(src_offs)
    meta_scanner = None
    if rank == 0:
        meta_scanner = DU.AsyncMetadataScanner(args.data, expected_n=n_src_docs, timeout_s=args.meta_timeout_s)

    src_tok_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"))
    src_dec = DU.SourceDecoder(src_tok_path)

    # ------------------------------------------------------------------ 2. Fit CopyTikTok (rank 0) & broadcast
    t_bpe0 = time.perf_counter()
    custom_tok_path = os.path.join(args.out, "custom_tok.json")
    bpe_err = None
    if rank == 0:
        try:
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
        except Exception as exc:
            traceback.print_exc()
            bpe_err = f"{type(exc).__name__}: {exc}"
    bpe_err = _bcast_obj(bpe_err, rank, use_ddp)
    if bpe_err is not None:
        raise RuntimeError(f"Rank-0 CopyTikTok fit failed: {bpe_err}")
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

    split_err = None
    if rank == 0:
        try:
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DU.compute_prompt_hashes_and_shards(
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

            # Optional owner-standard Group B 10% subset proxy: sha1(repo_key) hex digest ends in "0"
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

            # Audit 0 repo overlap between holdout (val_sel + unseen_val) and seen_train / training pool
            # + build repo-tier filter sets for ExtraCurriculumManager (0% holdout leak, R0+R1 priority)
            repo_overlap = 0
            hold_repos_b = frozenset()
            train_res1_repos_b = frozenset()
            train_all_repos_b = frozenset()
            if meta is not None:
                res_arr0, repos_arr, _ = meta[:3]
                hold_repos = set(repos_arr[i] for i in holdout_set if repos_arr[i])
                train_repos = set(repos_arr[i] for i in range(len(offs)) if (i not in holdout_set) and (p_inc_main[i] > 0.0) and repos_arr[i])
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

            split_pkg = (
                "ok",
                sess_hashes, shard_of, eff_shards,
                val_sel_idx, unseen_val_idx, seen_train_idx, holdout_set,
                p_inc_main, repo_ids_main, plan_main_stats,
                p_inc_cool, repo_ids_cool, plan_cool_stats,
                repo_overlap,
                hold_repos_b, train_res1_repos_b, train_all_repos_b,
            )
            print(
                f"[plan] val_sel={len(val_sel_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
                f"holdout_repo_overlap={repo_overlap}",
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
        except Exception as exc:
            traceback.print_exc()
            split_pkg = ("failed", f"{type(exc).__name__}: {exc}")
    else:
        split_pkg = None

    split_pkg = _bcast_obj(split_pkg, rank, use_ddp)
    if not isinstance(split_pkg, tuple) or split_pkg[0] != "ok":
        if extra_mgr is not None:
            extra_mgr.stop()
        raise RuntimeError(f"Rank-0 split plan failed: {split_pkg}")
    (
        _,
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b,
    ) = split_pkg

    # Pre-start Member 0 ExtraStream right after split_pkg broadcast (0% holdout contamination + warms during compile!)
    extra_mgr = _make_extra_mgr(
        args, ctok, tagger, rank, world,
        seed=args.seed,
        b_subsets=args.extra_b_subsets,
        p_a=args.extra_p_a,
        p_b=args.extra_p_b,
        b_res0_prob=args.extra_b_res0_prob,
        a_r2_prob=args.extra_a_r2_prob,
        b_r2_prob=args.extra_b_r2_prob,
        hold_repos=hold_repos_b,
        train_res1_repos=train_res1_repos_b,
        train_all_repos=train_all_repos_b,
        tag=f"m0:deep{args.layers}/extra",
    )

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)

    # ------------------------------------------------------------------ 5. Shared Compile, DualSurface LUTs, Loss LUTs & Global Budget
    if bool(args.compile) and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
        M.compile_blocks()
        OZ.compile_optim_helpers()

    use_in_surf = bool(args.use_dual_surface) and bool(args.use_in_surface)
    use_head_surf = bool(args.use_dual_surface) and bool(args.use_head_surface)
    emb_surf_owners = head_surf_owners = emb_is_owner_4v = head_is_owner_4v = None
    if use_in_surf or use_head_surf:
        owners_np, is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)
        owners_t = torch.from_numpy(owners_np).to(device=device, dtype=torch.long)
        is_owner_t = torch.from_numpy(is_owner_np).to(device=device, dtype=torch.bool)
        if use_in_surf:
            emb_surf_owners, emb_is_owner_4v = owners_t, is_owner_t
        if use_head_surf:
            head_surf_owners, head_is_owner_4v = owners_t, is_owner_t
        if rank == 0:
            ratios = [float(is_owner_np[c].mean()) for c in range(4)]
            print(
                f"[dual_surface] in={use_in_surf} head={use_head_surf} "
                f"unique_owner_frac=[priv={ratios[0]:.3f}, canon={ratios[1]:.3f}, "
                f"pre3={ratios[2]:.3f}, suf3={ratios[3]:.3f}]",
                flush=True,
            )

    # 20-category lookup tables on GPU (`0..9` = native /data/train, `10..19` = ExtraRoleGate /data/train/extra/)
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
    has_conj_vocab = (int((tagger.phi_arr >= 0).sum()) > 0) and (args.beta_conj_max > 0.0)
    _conj10 = (
        [True, False, True, True, False, False, False, False, True, False]
        if bool(args.ctx_homo_conj)
        else [True, False, True, True, False, False, True, True, True, False]
    )
    conj_cat_lut = torch.tensor(_conj10 + _conj10, dtype=torch.bool, device=device)

    pb_lens_gpu = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    rope_cos, rope_sin = M.rope_tables(args.seq_len, args.rope_dim, args.rope_theta, device)
    est_toks_per_ep_main = max(
        1,
        int(round(float(np.sum(p_inc_main.astype(np.float64) * (offs[:, 1] - offs[:, 0]))))),
    )

    # Initialize global training clock once and compute synchronized per-member budgets
    clock.init(args.out)
    raw_budget_s = float(clock.budget_seconds())
    post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
    wall_so_far = time.perf_counter() - t_wall0
    tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
    if use_ddp and world > 1:
        dist.broadcast(tw_t, src=0)
    wall_so_far = float(tw_t.item())

    if args.target_train_wall > 0.0:
        wall_avail = max(30.0, float(args.target_train_wall) - wall_so_far - post_res)
        tot_train_budget_s = min(max(30.0, raw_budget_s - post_res), wall_avail) if math.isfinite(raw_budget_s) and raw_budget_s > 0.0 else wall_avail
    else:
        base_b = raw_budget_s if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 21600.0
        tot_train_budget_s = max(30.0, base_b - post_res)

    K = int(args.ensemble_k)
    if rank == 0:
        print(
            f"[clock] setup={time.perf_counter() - t_setup0:.1f}s K={K} raw_budget={raw_budget_s:.1f}s "
            f"target_wall={args.target_train_wall:.1f}s post_reserve={post_res:.1f}s tot_train_budget={tot_train_budget_s:.1f}s",
            flush=True,
        )

    shared = {
        "rank": rank, "world": world, "device": device, "use_ddp": use_ddp,
        "ctok": ctok, "tagger": tagger, "toks": toks, "cats_mmap": cats_mmap, "offs": offs,
        "sess_hashes": sess_hashes, "shard_of": shard_of, "eff_shards": eff_shards,
        "val_sel_docs": val_sel_docs, "unseen_val_docs": unseen_val_docs,
        "seen_train_docs": seen_train_docs, "holdout_set": holdout_set,
        "p_inc_main": p_inc_main, "repo_ids_main": repo_ids_main,
        "p_inc_cool": p_inc_cool, "repo_ids_cool": repo_ids_cool,
        "w_tc_shell": w_tc_shell, "w_reply": w_reply, "anneal_min": anneal_min,
        "pb_lens_gpu": pb_lens_gpu, "rope_cos": rope_cos, "rope_sin": rope_sin,
        "bos_id": bos_id, "eos_id": eos_id, "eot_id": eot_id, "V": V,
        "t_wall0": t_wall0, "est_toks_per_ep_main": est_toks_per_ep_main,
        "emb_surf_owners": emb_surf_owners, "head_surf_owners": head_surf_owners,
        "emb_is_owner_4v": emb_is_owner_4v, "head_is_owner_4v": head_is_owner_4v,
        "w_dead_lut": w_dead_lut, "w_ctx_lut": w_ctx_lut, "w_sys_lut": w_sys_lut,
        "w_src_lut": w_src_lut, "w_synth_lut": w_synth_lut, "w_copy_lut": w_copy_lut,
        "mtp_cat_lut": mtp_cat_lut, "phi_lut_gpu": phi_lut_gpu,
        "has_conj_vocab": has_conj_vocab, "conj_cat_lut": conj_cat_lut,
        "hold_repos_b": hold_repos_b,
        "train_res1_repos_b": train_res1_repos_b,
        "train_all_repos_b": train_all_repos_b,
    }

    # ------------------------------------------------------------------ 6. Train K=1 or K=2 Heterogeneous Pure-Static Members
    m0_frac = 1.0 if K == 1 else max(0.25, min(0.75, float(args.member0_frac)))
    m0_budget_s = tot_train_budget_s * m0_frac
    m0_wall_deadline = (
        (wall_so_far + m0_budget_s + 45.0)
        if (K >= 2 and args.target_train_wall > 0.0)
        else (max(30.0, float(args.target_train_wall) - post_res) if args.target_train_wall > 0.0 else 0.0)
    )
    m0_spec = {
        "name": f"deep{args.layers}",
        "layers": int(args.layers),
        "hidden": int(args.hidden),
        "mlp_dim": int(args.mlp_dim),
        "heads": int(args.heads),
        "kv_heads": int(args.kv_heads),
        "seed": int(args.seed),
        "budget_s": m0_budget_s,
        "wall_deadline": m0_wall_deadline,
        "weight_file": "model.pt" if K == 1 else "m0.pt",
        "extra_b_subsets": str(args.extra_b_subsets),
        "extra_p_a": float(args.extra_p_a),
        "extra_p_b": float(args.extra_p_b),
        "extra_b_res0_prob": float(args.extra_b_res0_prob),
        "extra_a_r2_prob": float(args.extra_a_r2_prob),
        "extra_b_r2_prob": float(args.extra_b_r2_prob),
    }

    trained_members = []
    m0_cfg, m0_wf, m0_sum = _train_one_member(0, m0_spec, shared, args, prestarted_extra_mgr=extra_mgr)
    extra_mgr = None
    trained_members.append({"model_cfg": m0_cfg, "weight_file": m0_wf, "summary": m0_sum})

    if K >= 2 and (args.max_steps > 0 or not clock.init().done):
        # Compute exact remaining budget for Member 1 from synchronized wall + clock
        w_now = time.perf_counter() - t_wall0
        c_now = float(clock.total())
        rem_t = torch.tensor([w_now, c_now], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(rem_t, src=0)
        w_now, c_now = float(rem_t[0].item()), float(rem_t[1].item())
        m1_post_res = 0.0 if args.max_steps > 0 else max(90.0, post_res * 0.70)
        m1_clk_avail = max(30.0, (raw_budget_s - c_now - m1_post_res)) if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else (tot_train_budget_s - m0_budget_s)
        m1_wall_avail = max(30.0, float(args.target_train_wall) - w_now - m1_post_res) if args.target_train_wall > 0.0 else m1_clk_avail
        m1_budget_s = min(m1_clk_avail, m1_wall_avail)
        m1_wall_deadline = max(30.0, float(args.target_train_wall) - m1_post_res) if args.target_train_wall > 0.0 else 0.0

        m1_spec = {
            "name": f"wide{args.m1_layers}",
            "layers": int(args.m1_layers),
            "hidden": int(args.m1_hidden),
            "mlp_dim": int(args.m1_mlp_dim),
            "heads": int(args.m1_heads),
            "kv_heads": int(args.m1_kv_heads),
            "seed": int(args.seed) + int(args.m1_seed_delta),
            "budget_s": m1_budget_s,
            "wall_deadline": m1_wall_deadline,
            "weight_file": "m1.pt",
            "extra_b_subsets": str(args.m1_extra_b_subsets),
            "extra_p_a": float(args.m1_extra_p_a),
            "extra_p_b": float(args.m1_extra_p_b),
            "extra_b_res0_prob": float(args.m1_extra_b_res0_prob),
            "extra_a_r2_prob": float(args.extra_a_r2_prob),
            "extra_b_r2_prob": float(args.m1_extra_b_r2_prob),
        }
        m1_cfg, m1_wf, m1_sum = _train_one_member(1, m1_spec, shared, args, prestarted_extra_mgr=None)
        trained_members.append({"model_cfg": m1_cfg, "weight_file": m1_wf, "summary": m1_sum})

    # ------------------------------------------------------------------ 7. Distributed OOS Ensemble Calibration & Checkpoint Finalization
    if use_ddp:
        dist.barrier()

    ens_info = None
    if len(trained_members) >= 2:
        ens_clocked = not clock.init().done
        if ens_clocked:
            clock.start()
        loaded_models = []
        for tm in trained_members:
            mm = M.MHGAU(tm["model_cfg"]).to(device)
            sd = torch.load(os.path.join(args.out, tm["weight_file"]), map_location=device, weights_only=True)
            mm.load_state_dict(sd, strict=True)
            mm.eval()
            loaded_models.append(mm)
            del sd

        w0_star, t_ens_star, ens_val_bpb, eq_val_bpb, indiv_val_bpbs = 0.50, 1.00, float("nan"), float("nan"), [float("nan"), float("nan")]
        if len(val_sel_docs) > 0:
            w0_star, t_ens_star, ens_val_bpb, eq_val_bpb, indiv_val_bpbs = calibrate_ensemble_val_sel(
                loaded_models, val_sel_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
            )
            if rank == 0:
                best_ind = min(indiv_val_bpbs)
                print(
                    f"[ens_cal] K=2 val_sel: m0={indiv_val_bpbs[0]:.5f} m1={indiv_val_bpbs[1]:.5f} | "
                    f"50/50={eq_val_bpb:.5f} -> w*=[{w0_star:.2f},{1.0-w0_star:.2f}] t_ens*={t_ens_star:.2f}: "
                    f"ens={ens_val_bpb:.5f} (gain vs best_single={ens_val_bpb - best_ind:+.5f})",
                    flush=True,
                )

        ens_weights = [float(w0_star), float(1.0 - w0_star)]
        ens_temps = [float(t_ens_star), float(t_ens_star)]
        ens_unseen = {}
        ens_seen = {}
        ens_gap = float("nan")
        if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
            ens_unseen = eval_ensemble_docs_bpb(
                loaded_models, ens_weights, ens_temps, unseen_val_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
            )
            ens_seen = eval_ensemble_docs_bpb(
                loaded_models, ens_weights, ens_temps, seen_train_docs, pb_lens_gpu, rope_cos, rope_sin,
                args.seq_len, eos_id, eot_id, device, rank, world, use_ddp,
            )
            ens_gap = ens_unseen["args_bpb"] - ens_seen["args_bpb"]
            if rank == 0:
                m0_u = trained_members[0]["summary"]["final_unseen"].get("args_bpb", float("nan"))
                m1_u = trained_members[1]["summary"]["final_unseen"].get("args_bpb", float("nan"))
                print(
                    f"[ens_gap] K=2 unseen={ens_unseen['args_bpb']:.5f} (m0={m0_u:.5f}, m1={m1_u:.5f}, "
                    f"ens_gain={ens_unseen['args_bpb'] - min(m0_u, m1_u):+.5f}) | "
                    f"seen={ens_seen['args_bpb']:.5f} gap={ens_gap:+.5f}",
                    flush=True,
                )

        if ens_clocked:
            clock.stop()
        del loaded_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ens_info = {
            "weights": ens_weights,
            "temps": ens_temps,
            "val_sel_indiv": indiv_val_bpbs,
            "val_sel_eq": eq_val_bpb,
            "val_sel_opt": ens_val_bpb,
            "final_unseen": ens_unseen,
            "final_seen": ens_seen,
            "final_gap": round(ens_gap, 6) if math.isfinite(ens_gap) else None,
        }

    # Save config.json and train_meta.json on rank 0 with Collective-Safe try/except + broadcast
    cfg_err = None
    if rank == 0:
        try:
            t_tot = float(clock.total())
            if len(trained_members) >= 2 and ens_info is not None:
                cfg_out = {
                    "ensemble_members": [
                        {"weight_file": tm["weight_file"], "model": tm["model_cfg"]}
                        for tm in trained_members
                    ],
                    "ensemble_weights": ens_info["weights"],
                    "ensemble_temps": ens_info["temps"],
                    "test_time_adaptation": False,
                    "pointer_enabled": False,
                    "pure_static": True,
                    "dual_surface_folded": bool(use_in_surf or use_head_surf),
                    "head_row_eq": float(args.head_row_eq),
                }
            else:
                tm0 = trained_members[0]
                if tm0["weight_file"] != "model.pt":
                    os.replace(os.path.join(args.out, tm0["weight_file"]), os.path.join(args.out, "model.pt"))
                cfg_out = {
                    "model": tm0["model_cfg"],
                    "test_time_adaptation": False,
                    "pointer_enabled": False,
                    "pure_static": True,
                    "dual_surface_folded": bool(use_in_surf or use_head_surf),
                    "head_row_eq": float(args.head_row_eq),
                    "winner_swa": tm0["summary"]["winner_swa"],
                    "static_temp_folded": float(tm0["summary"]["static_temp_folded"]),
                }
            with open(os.path.join(args.out, "config.json"), "w") as f:
                json.dump(cfg_out, f, indent=2)

            tot_steps = sum(tm["summary"]["steps"] for tm in trained_members)
            tot_toks = sum(tm["summary"]["total_tokens"] for tm in trained_members)
            meta_out = {
                "ensemble_k": len(trained_members),
                "total_steps": tot_steps,
                "total_tokens": tot_toks,
                "clock_total_s": round(t_tot, 2),
                "wall_total_s": round(time.perf_counter() - t_wall0, 2),
                "holdout_repo_overlap": int(repo_overlap),
                "members": [tm["summary"] for tm in trained_members],
                "ensemble": ens_info,
                "args": vars(args),
            }
            with open(os.path.join(args.out, "train_meta.json"), "w") as f:
                json.dump(meta_out, f, indent=2)
            print(
                f"[done] saved pure-static K={len(trained_members)} checkpoint to {args.out} | "
                f"steps={tot_steps} toks={tot_toks:,} clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
                flush=True,
            )
        except Exception as exc:
            traceback.print_exc()
            cfg_err = f"{type(exc).__name__}: {exc}"
    cfg_err = _bcast_obj(cfg_err, rank, use_ddp)
    if cfg_err is not None:
        raise RuntimeError(f"Rank-0 final config save failed: {cfg_err}")

    if use_ddp:
        dist.barrier()
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and tmp_dir.startswith("/tmp"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
