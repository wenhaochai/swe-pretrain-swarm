"""Group C Pure-Static Unlooped Scaled `Inkling 2 Mini` Super-Merge & Heterogeneous Ensemble Trainer (`sr-66/exp09`).

Pure static neural causal LM (`test_time_adaptation=false`).
Strictly from scratch on `--data` (`/data/train` + `/data/train/extra`), strictly causal & stateless.

Core stack:
  1. Trunk (`15:40` + `16:10 UTC` owner directives): Unlooped `loop_num_passes=1` `Inkling 2 Mini`
     (default `24L x 1024D, I=3072, H=16/KV=4, block=6 [NB=4 aligned with 5:1 Full-32K at L5,L11,L17,L23]`),
     VE-free & Smear-free + `SublayerScale(2.0, 0.5)` (`6/6` unlooped seeds `-0.0345..-0.0508` BPB) +
     `indep_head=True` + `emb_sqrtD=False`. Supports both single-model `60m` (`exp09a`, `K=1`) and
     sequential `6h` `1.25B` heterogeneous `K=3` ensemble (`exp09b`, `--ensemble_specs hetero3`).
  2. Group D Exact-Equivalence SM90 Kernel Stack:
     - `SplitBandInklingAttn` (`sr-48` + `sr-72`: SM90 Triton near-band + packed varlen CUDA FlashAttention far-band),
     - `inkling_attnres.py` (`sr-52`, `NB<=8` zero-spill), `docmeta.py`, `ordered_mix.py`, `inkling_static_sconv.py`,
       `inkling_sconv.py`, and collective-safe VRAM preflight (`none -> split -> full`).
  3. Optimizer & Post-Training (`10:00 UTC` confirmation):
     - ZeRO-1 `ShardedInklingMuonH` + Linear WSD (`0.78`) + fixed `DualSurface` `FusedDenseBF16CE`,
     - Runtime `SystemBodyMacro` + `ExtraCurriculumManager` (`README §1.2` compliant) + `tmsars`,
     - Post-extra `EDM2 Power-EMA` + `Sphere-SWA` + `2D embed.weight` Frobenius norm restoration +
       OOS `val_sel` static `1/tau*` fold + OOS `beta_geo` Hybrid Simplex/PoE ensemble calibration.
"""
import os
import time

_T0_PROCESS = time.perf_counter()

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
for _env_k, _sub in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
):
    _cur = os.environ.get(_env_k)
    _use_fallback = not _cur
    if _cur:
        try:
            os.makedirs(_cur, exist_ok=True)
            _use_fallback = not os.access(_cur, os.W_OK | os.X_OK)
        except OSError:
            _use_fallback = True
    if _use_fallback:
        _dst = f"{_jit_root}/{_sub}"
        os.makedirs(_dst, exist_ok=True)
        os.environ[_env_k] = _dst
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
    # Scaled Unlooped Inkling 2 Mini trunk (`15:40` + `16:10 UTC` directives + 15-arm ablation winner)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=512)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=512)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=6)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=24)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--loop_ckpt", type=str, default="auto", choices=["auto", "split", "full", "none"])
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=0)
    ap.add_argument("--use_pve6", type=int, default=1)
    ap.add_argument("--x0_mlp_anchor", type=int, default=1)
    ap.add_argument("--x0_mlp_init", type=float, default=0.08)
    ap.add_argument("--ensemble_specs", type=str, default="hetero3", help="Empty for K=1, 'hetero3' for 6h K=3, or JSON list")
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
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--cooldown_b2", type=float, default=0.992)
    ap.add_argument("--cooldown_muon_b2", type=float, default=0.985)
    # DualSurface + Pre-Bias tanh30 Logit Softcap + Anti-Memorization Regularizers
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_mode", type=str, default="args", choices=["args", "lossw"])
    ap.add_argument("--logit_softcap", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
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
    ap.add_argument("--extra_p_a", type=float, default=0.22)
    ap.add_argument("--extra_p_b", type=float, default=0.14)
    ap.add_argument("--extra_mid_start", type=float, default=0.58)
    ap.add_argument("--extra_cool_start", type=float, default=0.75)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_b_res0_prob", type=float, default=0.0)
    ap.add_argument("--extra_b_unk_prob", type=float, default=0.5)
    ap.add_argument("--extra_a_r2_prob", type=float, default=0.25)
    ap.add_argument("--extra_b_r2_prob", type=float, default=0.05)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_args_scale", type=float, default=1.25)
    ap.add_argument("--extra_src_scale", type=float, default=1.15)
    ap.add_argument("--extra_style_scale", type=float, default=0.20)
    ap.add_argument("--extra_ctx_scale", type=float, default=0.30)
    ap.add_argument("--extra_sys_scale", type=float, default=0.00)
    # Two-Phase Anti-Memorization Data Curriculum + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--cool_phase_start", type=float, default=0.80)
    ap.add_argument("--main_one_win", type=int, default=0)
    ap.add_argument("--main_window_jitter", type=int, default=1)
    ap.add_argument("--main_tier_a_frac", type=float, default=0.94)
    ap.add_argument("--main_repo_alpha", type=float, default=0.25)
    ap.add_argument("--main_res0_rel", type=float, default=0.20)
    ap.add_argument("--main_dup_rel", type=float, default=0.35)
    ap.add_argument("--main_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--cool_one_win", type=int, default=0)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.58)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.12)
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
    ap.add_argument("--max_system_bodies", type=int, default=12)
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
    ap.add_argument("--pema2_start", type=float, default=0.76)
    ap.add_argument("--pema2_gamma", type=float, default=3.50)
    ap.add_argument("--pema3_start", type=float, default=0.80)
    ap.add_argument("--pema3_gamma", type=float, default=1.94)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--val_sel_docs", type=int, default=24)
    ap.add_argument("--unseen_val_docs", type=int, default=24)
    ap.add_argument("--seen_train_docs", type=int, default=16)
    ap.add_argument("--gap_eval_fracs", type=str, default="0.50,0.90")
    # Kernels & Wall-Clock Controller
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=20650.0)
    ap.add_argument("--post_reserve_s", type=float, default=80.0)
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
    hb = (
        model.head_bias.to(device=device, dtype=torch.float32).contiguous()
        if getattr(model, "head_bias", None) is not None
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
                    use_sc_ev = bool(model.c.get("logit_softcap", False))
                    inv_lt_ev = 1.0 / max(1e-3, float(model.c.get("logit_temp", 1.0)))
                    for c0 in range(0, tgt.shape[0], 4096):
                        c1 = min(tgt.shape[0], c0 + 4096)
                        logits_c = (h_pred[c0:c1] @ W.t()).float()
                        if use_sc_ev:
                            M.apply_logit_softcap_(logits_c)
                        if hb is not None:
                            logits_c = logits_c + hb
                        if inv_lt_ev != 1.0:
                            logits_c.mul_(inv_lt_ev)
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
    hb = (
        model.head_bias.to(device=device, dtype=torch.float32).contiguous()
        if getattr(model, "head_bias", None) is not None
        else None
    )
    S = max(1, seq_len // 2)
    nll_grid = torch.zeros(n_t, dtype=torch.float64, device=device)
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
                        use_sc_cal = bool(model.c.get("logit_softcap", False))
                        for c0 in range(0, na, 4096):
                            c1 = min(na, c0 + 4096)
                            lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                            if use_sc_cal:
                                M.apply_logit_softcap_(lg)
                            if hb is not None:
                                lg = lg + hb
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


def resolve_ensemble_specs(args):
    """Returns list of per-member override dicts (`K=1` when `--ensemble_specs` is empty)."""
    raw = str(getattr(args, "ensemble_specs", "") or "").strip()
    if not raw:
        return [{"name": "single", "seed_offset": 0, "budget_frac": 1.0}]
    if raw.lower() == "hetero2":
        return [
            {
                "name": "fast16_d1024",
                "layers": 16, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
                "n_layers_per_attn_res_block": 4, "sliding_window_size": 512, "rel_extent": 512,
                "full_attn_every": 4, "full_attn_offset": 3,
                "loop_start": 0, "loop_end": 16, "loop_num_passes": 1,
                "extra_mid_start": 0.55, "extra_cool_start": 0.73,
                "seed_offset": 0, "budget_frac": 0.50,
            },
            {
                "name": "wide12_d1536",
                "layers": 12, "hidden": 1536, "inter": 4608, "heads": 24, "kv_heads": 6, "head_dim": 64,
                "n_layers_per_attn_res_block": 4, "sliding_window_size": 512, "rel_extent": 512,
                "full_attn_every": 4, "full_attn_offset": 3,
                "loop_start": 0, "loop_end": 12, "loop_num_passes": 1,
                "emb_sqrtD": 1, "lr_mult": 0.86,
                "extra_mid_start": 0.60, "extra_cool_start": 0.78,
                "pema2_start": 0.80, "pema3_start": 0.84,
                "seed_offset": 101, "budget_frac": 0.50,
            },
        ]
    if raw.lower() == "hetero3":
        return [
            {
                "name": "fast16_d1024",
                "layers": 16, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
                "n_layers_per_attn_res_block": 4, "sliding_window_size": 512, "rel_extent": 512,
                "full_attn_every": 4, "full_attn_offset": 3,
                "loop_start": 0, "loop_end": 16, "loop_num_passes": 1,
                "extra_mid_start": 0.54, "extra_cool_start": 0.72,
                "seed_offset": 0, "budget_frac": 0.333,
            },
            {
                "name": "deep24_d1024",
                "layers": 24, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
                "n_layers_per_attn_res_block": 6, "sliding_window_size": 512, "rel_extent": 512,
                "full_attn_every": 6, "full_attn_offset": 3,
                "loop_start": 0, "loop_end": 24, "loop_num_passes": 1,
                "extra_mid_start": 0.58, "extra_cool_start": 0.76,
                "seed_offset": 101, "budget_frac": 0.333,
            },
            {
                "name": "wide12_d1536",
                "layers": 12, "hidden": 1536, "inter": 4608, "heads": 24, "kv_heads": 6, "head_dim": 64,
                "n_layers_per_attn_res_block": 4, "sliding_window_size": 512, "rel_extent": 512,
                "full_attn_every": 4, "full_attn_offset": 3,
                "loop_start": 0, "loop_end": 12, "loop_num_passes": 1,
                "emb_sqrtD": 1, "lr_mult": 0.86,
                "extra_mid_start": 0.62, "extra_cool_start": 0.80,
                "pema2_start": 0.80, "pema3_start": 0.84,
                "seed_offset": 202, "budget_frac": 0.334,
            },
        ]
    parsed = json.loads(raw)
    assert isinstance(parsed, list) and len(parsed) >= 1, "--ensemble_specs must be a non-empty JSON list"
    out = []
    for i, item in enumerate(parsed):
        d = dict(item)
        d.setdefault("name", f"m{i}")
        d.setdefault("seed_offset", i * 101)
        d.setdefault("budget_frac", 1.0 / len(parsed))
        out.append(d)
    return out


def _build_simplex_candidates(K: int):
    """Simplex weight grid guaranteed to include uniform + all K single-member corners."""
    cands = []
    seen = set()

    def _add(w):
        s = sum(w)
        if s <= 0.0:
            return
        wn = tuple(round(x / s, 6) for x in w)
        if wn not in seen:
            seen.add(wn)
            cands.append(list(wn))

    _add([1.0 / K] * K)
    for k in range(K):
        e = [0.0] * K
        e[k] = 1.0
        _add(e)
    if K == 2:
        for i in range(1, 10):
            _add([i / 10.0, (10 - i) / 10.0])
    elif K == 3:
        # Step-0.15 / 0.20 interior & edge simplex grid (27 clean points)
        for a in (0, 2, 3, 4, 5, 6, 8):
            for b in (0, 2, 3, 4, 5, 6, 8):
                c = 10 - a - b
                if c >= 0:
                    _add([a / 10.0, b / 10.0, c / 10.0])
    else:
        for k in range(K):
            w = [0.5 / (K - 1)] * K
            w[k] = 0.5
            _add(w)
    return cands


@torch.no_grad()
def _combine_lps(lps, weights, beta_geo: float, inv_temp: float):
    active = [(lp, w) for lp, w in zip(lps, weights) if w > 1e-6]
    if len(active) == 1:
        return active[0][0] * inv_temp
    if beta_geo <= 1e-6:
        lp_lin = torch.logsumexp(
            torch.stack([lp + math.log(w) for lp, w in active], dim=0), dim=0
        )
        return lp_lin * inv_temp
    poe = torch.zeros_like(active[0][0])
    for lp, w in active:
        poe.add_(lp, alpha=w)
    if beta_geo >= 1.0 - 1e-6:
        return poe * inv_temp
    lp_lin = torch.logsumexp(
        torch.stack([lp + math.log(w) for lp, w in active], dim=0), dim=0
    )
    lp_poe = F.log_softmax(poe * inv_temp, dim=-1)
    return (1.0 - beta_geo) * lp_lin + beta_geo * lp_poe


@torch.no_grad()
def eval_ensemble_docs_bpb(
    models: list,
    weights: list[float],
    beta_geo: float,
    ens_temp: float,
    docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Exact sliding-window BPB evaluation matching `_EnsembleM` and `nanotb.score`."""
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    Ws = []
    hbs = []
    scs = []
    inv_lts = []
    for m in models:
        m.eval()
        m.mark_weights_dirty()
        Ws.append(m.effective_lm_head_weight(dt).contiguous())
        hb_raw = getattr(m, "head_bias", None)
        hbs.append(hb_raw.to(device=device, dtype=torch.float32).contiguous() if hb_raw is not None else None)
        scs.append(bool(m.c.get("logit_softcap", False)))
        inv_lts.append(1.0 / max(1e-3, float(m.c.get("logit_temp", 1.0))))
    S = max(1, seq_len // 2)
    acc = torch.zeros(8, dtype=torch.float64, device=device)
    inv_t = 1.0 / max(1e-3, float(ens_temp))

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
                hs = [m.hidden(ids_flat, cu, max(1, mx)) for m in models]

                t_start = max(1, prev_scored - lo)
                if t_start < L:
                    tgt = ids_flat[t_start:L]
                    cat_t = torch.from_numpy(w_cats[t_start:L]).to(device=device, dtype=torch.uint8)
                    inp_prev = ids_flat[t_start - 1 : L - 1]
                    valid = (inp_prev != eos_id) & (tgt != eos_id)
                    nll = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
                    for c0 in range(0, tgt.shape[0], 2048):
                        c1 = min(tgt.shape[0], c0 + 2048)
                        lps = []
                        for h, W, hb, sc, inv_lt in zip(hs, Ws, hbs, scs, inv_lts):
                            lg = (h[t_start - 1 + c0 : t_start - 1 + c1] @ W.t()).float()
                            if sc:
                                M.apply_logit_softcap_(lg)
                            if hb is not None:
                                lg = lg + hb
                            if inv_lt != 1.0:
                                lg.mul_(inv_lt)
                            lps.append(F.log_softmax(lg, dim=-1))
                        comb = _combine_lps(lps, weights, beta_geo, inv_t)
                        nll[c0:c1] = F.cross_entropy(comb, tgt[c0:c1], reduction="none")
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


@torch.no_grad()
def calibrate_ensemble_val_sel(
    models: list,
    doc_slices,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Single-pass OOS calibration of `(weights, beta_geo, ens_temp)` on `val_sel_docs`."""
    K = len(models)
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    Ws = []
    hbs = []
    scs = []
    inv_lts = []
    for m in models:
        m.eval()
        m.mark_weights_dirty()
        Ws.append(m.effective_lm_head_weight(dt).contiguous())
        hb_raw = getattr(m, "head_bias", None)
        hbs.append(hb_raw.to(device=device, dtype=torch.float32).contiguous() if hb_raw is not None else None)
        scs.append(bool(m.c.get("logit_softcap", False)))
        inv_lts.append(1.0 / max(1e-3, float(m.c.get("logit_temp", 1.0))))

    w_grid = _build_simplex_candidates(K)
    beta_grid = (0.0, 0.25, 0.45, 0.65, 0.85, 1.0)
    combos = [(w, b) for w in w_grid for b in beta_grid]
    n_c = len(combos)
    nll_grid_fit = torch.zeros(n_c, dtype=torch.float64, device=device)
    nll_grid_ver = torch.zeros(n_c, dtype=torch.float64, device=device)
    tot_bytes = torch.zeros(2, dtype=torch.float64, device=device)
    S = max(1, seq_len // 2)

    # Pass 1: joint (weights, beta_geo) search at ens_temp=1.0 with 2-half OOS gating (even=fit, odd=ver)
    for j in range(rank, len(doc_slices), max(1, world)):
        d_toks, d_cats = doc_slices[j]
        L_doc = len(d_toks)
        if L_doc < 2:
            continue
        is_ver = (j % 2 == 1)
        nll_dst = nll_grid_ver if is_ver else nll_grid_fit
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
                hs = [m.hidden(ids_t, cu, max(1, mx)) for m in models]
                lo_pos = max(1, prev - start)
                if lo_pos < T_w:
                    tgt_all = ids_t[lo_pos:T_w]
                    cat_all = cats_t[lo_pos:T_w]
                    inp_prev = ids_t[lo_pos - 1 : T_w - 1]
                    valid_m = (inp_prev != eos_id) & (tgt_all != eos_id)
                    idx_a = torch.nonzero(valid_m & ((cat_all == 6) | (cat_all == 7)), as_tuple=False).squeeze(-1)
                    if idx_a.numel() > 0:
                        ha_list = [h[lo_pos - 1 : T_w - 1].index_select(0, idx_a) for h in hs]
                        tgt_a = tgt_all.index_select(0, idx_a)
                        tot_bytes[1 if is_ver else 0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                        na = tgt_a.numel()
                        for c0 in range(0, na, 2048):
                            c1 = min(na, c0 + 2048)
                            lps = []
                            for ha, W, hb, sc, inv_lt in zip(ha_list, Ws, hbs, scs, inv_lts):
                                lg = (ha[c0:c1].to(W.dtype) @ W.t()).float()
                                if sc:
                                    M.apply_logit_softcap_(lg)
                                if hb is not None:
                                    lg = lg + hb
                                if inv_lt != 1.0:
                                    lg.mul_(inv_lt)
                                lps.append(F.log_softmax(lg, dim=-1))
                            tc = tgt_a[c0:c1]
                            for ci, (w_vec, b_val) in enumerate(combos):
                                comb = _combine_lps(lps, w_vec, b_val, 1.0)
                                nll_dst[ci] += F.cross_entropy(comb, tc, reduction="sum").to(torch.float64)
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_grid_fit, op=dist.ReduceOp.SUM)
        dist.all_reduce(nll_grid_ver, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)

    tb_fit = float(tot_bytes[0].item())
    tb_ver = float(tot_bytes[1].item())
    tb = tb_fit + tb_ver
    if tb <= 0.0:
        return [1.0 / K] * K, 0.0, 1.0, float("nan"), {}

    inv_ln2 = 1.0 / math.log(2.0)
    nll_all = (nll_grid_fit + nll_grid_ver).cpu().tolist()
    bpbs = [float(x) * inv_ln2 / tb for x in nll_all]
    u_vec = [1.0 / K] * K

    def _find_idx(wv, bv):
        for ci, (cw, cb) in enumerate(combos):
            if abs(cb - bv) < 1e-6 and max(abs(a - b) for a, b in zip(cw, wv)) < 1e-4:
                return ci
        return 0

    unif_idxs = [_find_idx(u_vec, bv) for bv in beta_grid]
    unif_b0_ci = unif_idxs[0]

    # 2-half OOS gating (matching job 7 #1 recipe): accept beta_geo then non-uniform weights only if OOS verify improves
    diag = {"fit_bytes": int(round(tb_fit)), "ver_bytes": int(round(tb_ver))}
    if tb_fit > 0.0 and tb_ver > 0.0:
        fit_bpbs = [float(x) * inv_ln2 / tb_fit for x in nll_grid_fit.cpu().tolist()]
        ver_bpbs = [float(x) * inv_ln2 / tb_ver for x in nll_grid_ver.cpu().tolist()]
        best_u_ci = min(unif_idxs, key=lambda ci: fit_bpbs[ci])
        if ver_bpbs[best_u_ci] < ver_bpbs[unif_b0_ci] - 1e-5:
            acc_ci = best_u_ci
            diag["beta_oos_accepted"] = True
        else:
            acc_ci = unif_b0_ci
            diag["beta_oos_accepted"] = False
        cand_ci = int(np.argmin(fit_bpbs))
        if cand_ci != acc_ci and ver_bpbs[cand_ci] < ver_bpbs[acc_ci] - 1e-4:
            best_ci = cand_ci
            diag["weights_oos_accepted"] = True
        else:
            best_ci = acc_ci
            diag["weights_oos_accepted"] = False
        diag["cand_w"] = [round(x, 4) for x in combos[cand_ci][0]]
        diag["cand_beta"] = combos[cand_ci][1]
        diag["ver_base_bpb"] = round(ver_bpbs[unif_b0_ci], 6)
        diag["ver_sel_bpb"] = round(ver_bpbs[best_ci], 6)
    else:
        best_ci = int(np.argmin(bpbs))
        diag["oos_gated"] = False
    best_w, best_beta = combos[best_ci]
    best_bpb = bpbs[best_ci]

    # Record per-member single-corner val_sel BPBs + uniform linear/PoE for diagnostics
    for k in range(K):
        e = [1.0 if i == k else 0.0 for i in range(K)]
        for ci, (wv, bv) in enumerate(combos):
            if bv == 0.0 and max(abs(a - b) for a, b in zip(wv, e)) < 1e-4:
                diag[f"member_{k}"] = round(bpbs[ci], 6)
                break
    for bv in (0.0, 0.45, 1.0):
        for ci, (wv, bvv) in enumerate(combos):
            if abs(bvv - bv) < 1e-6 and max(abs(a - b) for a, b in zip(wv, u_vec)) < 1e-4:
                diag[f"unif_beta{bv:.2f}"] = round(bpbs[ci], 6)
                break

    # Pass 2: ens_temp refinement on winning (best_w, best_beta) with 2-half OOS gate
    temp_grid = (0.94, 0.97, 1.00, 1.03, 1.06)
    nll_t_fit = torch.zeros(len(temp_grid), dtype=torch.float64, device=device)
    nll_t_ver = torch.zeros(len(temp_grid), dtype=torch.float64, device=device)
    for j in range(rank, len(doc_slices), max(1, world)):
        d_toks, d_cats = doc_slices[j]
        L_doc = len(d_toks)
        if L_doc < 2:
            continue
        nll_t_dst = nll_t_ver if (j % 2 == 1) else nll_t_fit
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
                hs = [m.hidden(ids_t, cu, max(1, mx)) for m in models]
                lo_pos = max(1, prev - start)
                if lo_pos < T_w:
                    tgt_all = ids_t[lo_pos:T_w]
                    cat_all = cats_t[lo_pos:T_w]
                    inp_prev = ids_t[lo_pos - 1 : T_w - 1]
                    valid_m = (inp_prev != eos_id) & (tgt_all != eos_id)
                    idx_a = torch.nonzero(valid_m & ((cat_all == 6) | (cat_all == 7)), as_tuple=False).squeeze(-1)
                    if idx_a.numel() > 0:
                        ha_list = [h[lo_pos - 1 : T_w - 1].index_select(0, idx_a) for h in hs]
                        tgt_a = tgt_all.index_select(0, idx_a)
                        na = tgt_a.numel()
                        for c0 in range(0, na, 2048):
                            c1 = min(na, c0 + 2048)
                            lps = []
                            for ha, W, hb, sc, inv_lt in zip(ha_list, Ws, hbs, scs, inv_lts):
                                lg = (ha[c0:c1].to(W.dtype) @ W.t()).float()
                                if sc:
                                    M.apply_logit_softcap_(lg)
                                if hb is not None:
                                    lg = lg + hb
                                if inv_lt != 1.0:
                                    lg.mul_(inv_lt)
                                lps.append(F.log_softmax(lg, dim=-1))
                            tc = tgt_a[c0:c1]
                            for ti, tv in enumerate(temp_grid):
                                comb = _combine_lps(lps, best_w, best_beta, 1.0 / tv)
                                nll_t_dst[ti] += F.cross_entropy(comb, tc, reduction="sum").to(torch.float64)
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(nll_t_fit, op=dist.ReduceOp.SUM)
        dist.all_reduce(nll_t_ver, op=dist.ReduceOp.SUM)
    t_bpbs = [float(x) * inv_ln2 / tb for x in (nll_t_fit + nll_t_ver).cpu().tolist()]
    t1_idx = temp_grid.index(1.00)
    if tb_fit > 0.0 and tb_ver > 0.0:
        tf_bpbs = [float(x) * inv_ln2 / tb_fit for x in nll_t_fit.cpu().tolist()]
        tv_bpbs = [float(x) * inv_ln2 / tb_ver for x in nll_t_ver.cpu().tolist()]
        best_ti = int(np.argmin(tf_bpbs))
        if tv_bpbs[best_ti] < tv_bpbs[t1_idx] - 1e-5:
            best_temp = float(temp_grid[best_ti])
            best_bpb = float(t_bpbs[best_ti])
        else:
            best_temp = 1.0
            best_bpb = float(t_bpbs[t1_idx])
    else:
        best_ti = int(np.argmin(t_bpbs))
        if t_bpbs[best_ti] < t_bpbs[t1_idx] - 1e-5:
            best_temp = float(temp_grid[best_ti])
            best_bpb = float(t_bpbs[best_ti])
        else:
            best_temp = 1.0
            best_bpb = float(t_bpbs[t1_idx])

    return list(best_w), float(best_beta), best_temp, best_bpb, diag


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
    if not os.path.isfile(os.path.join(args.data, "tokens.bin")) and os.path.isfile(os.path.join(args.data, "train", "tokens.bin")):
        args.data = os.path.join(args.data, "train")
    src_toks, src_offs = DU.load_source_tokens(args.data)
    n_src_docs = len(src_offs)
    meta_scanner = None
    if rank == 0:
        meta_scanner = DU.AsyncMetadataScanner(args.data, expected_n=n_src_docs, timeout_s=args.meta_timeout_s)

    _data_abs = os.path.abspath(args.data)
    src_tok_path = M.resolve_tokenizer_path(
        os.path.join(_data_abs, "tokenizer.json"),
        os.path.join(_data_abs, "tokenizer", "tokenizer.json"),
        os.path.join(os.path.dirname(_data_abs), "tokenizer", "tokenizer.json"),
    )
    src_dec = DU.SourceDecoder(src_tok_path)

    # ------------------------------------------------------------------ 2. Fit CopyTikTok (rank 0) & broadcast
    t_bpe0 = time.perf_counter()
    custom_tok_path = os.path.join(args.out, "custom_tok.json")
    _data_real_tok = os.path.realpath(args.data)
    extra_dir_resolved = ""
    if bool(args.extra_enable):
        if args.extra_dir:
            extra_dir_resolved = args.extra_dir
        else:
            for cand_ex in (os.path.join(_data_real_tok, "extra"), os.path.join(_data_real_tok, "train", "extra")):
                if os.path.isdir(cand_ex):
                    extra_dir_resolved = cand_ex
                    break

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
            extra_dir=extra_dir_resolved,
            max_system_bodies=int(args.max_system_bodies),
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
            hold_repos_b, train_res1_repos_b, train_all_repos_b,
        )

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b,
    ) = _rank0_call_and_bcast(_build_split_plan, rank, use_ddp, label="build_split_plan")

    # ------------------------------------------------------------------ 4b. Fixed LSE=0 HeadMarginal Prior (`ArgsOnly-LSE0`)
    head_bias_t = None
    if bool(args.use_head_bias):
        def _compute_head_bias():
            t_hb0 = time.perf_counter()
            mode = str(args.head_bias_mode)
            cands = [i for i in range(len(offs)) if (i not in holdout_set) and (float(p_inc_main[i]) > 0.0)]
            if not cands:
                cands = [i for i in range(len(offs)) if i not in holdout_set]
            if len(cands) > 4096:
                stride = max(1, len(cands) // 4096)
                cands = cands[::stride][:4096]
            counts = np.zeros(V, dtype=np.float64)
            counts_all = np.zeros(V, dtype=np.float64)
            n_tok_used = 0
            if mode == "lossw":
                w_dup_hb = float(args.w_tool) * float(args.w_dup_resp_mult)
                w_cat = np.array(
                    [
                        float(args.w_tool), float(args.w_sys), float(args.w_user), float(args.w_think),
                        float(w_reply), float(w_tc_shell), float(args.w_args_synth), float(args.w_args_copy),
                        float(args.w_copy_src), w_dup_hb,
                    ],
                    dtype=np.float64,
                )
            else:
                w_cat = None

            for idx_s in cands:
                s0, s1 = int(offs[idx_s, 0]), int(offs[idx_s, 1])
                if s1 - s0 < 2:
                    continue
                pw = float(p_inc_main[idx_s]) if float(p_inc_main[idx_s]) > 0.0 else 1.0
                seq = np.asarray(toks[s0:s1], dtype=np.int64)
                cat = np.asarray(cats_mmap[s0:s1], dtype=np.uint8)
                valid_m = (seq[:-1] != eos_id) & (seq[1:] != eos_id)
                if not np.any(valid_m):
                    continue
                tgt_s = seq[1:][valid_m]
                cat_s = cat[1:][valid_m]
                if mode == "lossw":
                    ws = w_cat[np.minimum(cat_s, 9)] * pw
                    counts += np.bincount(tgt_s, weights=ws, minlength=V)
                    n_tok_used += int(tgt_s.size)
                else:
                    am = (cat_s == 6) | (cat_s == 7)
                    if np.any(am):
                        t_a = tgt_s[am]
                        counts += np.bincount(t_a, minlength=V).astype(np.float64) * pw
                        n_tok_used += int(t_a.size)
                    if n_tok_used < 2048:
                        counts_all += np.bincount(tgt_s, minlength=V).astype(np.float64) * pw

            tot = float(counts.sum())
            used_fallback = False
            if tot < 1024.0 and float(counts_all.sum()) > 0.0:
                counts = counts_all
                tot = float(counts.sum())
                used_fallback = True
            if tot > 0.0:
                m_ref = 8.0 * float(V)
                p = (counts * (m_ref / tot) + 1.0) / (m_ref + float(V))
                b = np.log(np.maximum(p, 1e-12))
                b_max = float(b.max())
                lse = b_max + math.log(float(np.exp(b - b_max).sum()))
                b = (b - lse).astype(np.float32)
            else:
                b = np.zeros(V, dtype=np.float32)
            b_lse = float(b.max()) + math.log(float(np.exp(b.astype(np.float64) - float(b.max())).sum()))
            print(
                f"[head_bias] mode={mode}{'(fallback)' if used_fallback else ''} sessions={len(cands)} "
                f"toks={n_tok_used:,} min={float(b.min()):.3f} max={float(b.max()):.3f} "
                f"std={float(b.std()):.3f} lse={b_lse:+.2e} in {time.perf_counter() - t_hb0:.2f}s",
                flush=True,
            )
            return b

        hb_np = _rank0_call_and_bcast(_compute_head_bias, rank, use_ddp, label="compute_head_bias")
        head_bias_t = torch.from_numpy(np.asarray(hb_np, dtype=np.float32)).to(device=device, dtype=torch.float32).contiguous()

    if bool(args.extra_enable):
        data_real = _data_real_tok
        extra_dir = extra_dir_resolved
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
                data_real, extra_dir,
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
            extra_role_gate=bool(args.extra_role_gate),
            disc_info=disc_info,
            use_modal_pace=(device.type == "cuda"),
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

    # ------------------------------------------------------------------ 5. Shared Compile, DualSurface LUTs & Member Spec Setup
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

    clock.init(args.out)
    raw_budget_s = float(clock.budget_seconds())
    member_specs = resolve_ensemble_specs(args)
    K = len(member_specs)
    if rank == 0 and K > 1:
        print(f"[ensemble] sequential K={K} members across world={world}: {[s['name'] for s in member_specs]}", flush=True)

    def _train_member(m_idx: int, spec: dict, rem_frac: float, args):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        extra_toks_train0 = 0
        if extra_mgr is not None:
            extra_mgr.mid_start = float(args.extra_mid_start)
            extra_mgr.cool_start = float(args.extra_cool_start)
            extra_mgr.set_t_frac(0.0, allow_stop=False)
            extra_toks_train0 = int(extra_mgr.toks_train)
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
            "d_rel": int(args.d_rel),
            "rel_extent": int(args.rel_extent),
            "fourier_rel_near": int(args.fourier_rel_near),
            "fourier_rel_freqs": int(args.fourier_rel_freqs),
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "qk_l2_clip_threshold": 16.0,
            "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": int(args.sconv_kernel_size),
            "sconv_init_std": 0.02,
            "n_layers_per_attn_res_block": int(args.n_layers_per_attn_res_block),
            "full_attn_every": int(args.full_attn_every),
            "full_attn_offset": int(args.full_attn_offset),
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
            "use_boundary_msar": bool(args.use_boundary_msar),
            "use_canon_d": bool(args.use_canon_d),
            "indep_head": bool(args.indep_head),
            "emb_sqrtD": bool(args.emb_sqrtD),
            "use_pve6": bool(args.use_pve6),
            "pve_layers": list(range(2, int(args.layers), 3)),
            "x0_mlp_anchor": bool(args.x0_mlp_anchor),
            "x0_mlp_init": float(args.x0_mlp_init),
            "use_head_bias": bool(args.use_head_bias),
            "logit_softcap": bool(args.logit_softcap),
            "logit_temp": 1.0,
            "eps": 1e-6,
            "seq_len": int(args.seq_len),
        }


        model = M.Inkling2Mini(model_cfg, init_weights=True, seed=args.seed).to(device)
        if use_ddp and world > 1:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
        if model.head_bias is not None and head_bias_t is not None:
            with torch.no_grad():
                model.head_bias.copy_(head_bias_t)
        head_bias_act = (
            model.head_bias.to(
                dtype=(torch.float32 if (bool(args.logit_softcap) or device.type != "cuda") else torch.bfloat16)
            ).contiguous()
            if model.head_bias is not None
            else None
        )

        if use_in_surf or use_head_surf:
            model.set_surface_owners(emb_surf_owners, head_surf_owners)

        pcounts = model.param_counts()
        n_params = int(pcounts["total_params"])
        layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
        if rank == 0:
            print(
                f"[model] Pure-Static Inkling2Mini {args.layers}L(loop={args.loop_start}..{args.loop_end}x{args.loop_num_passes}) "
                f"x {args.hidden}D (inter={args.inter}) V={V} total={n_params / 1e6:.2f}M "
                f"non_emb={pcounts['non_embed_params'] / 1e6:.2f}M logical={pcounts['logical_non_embed_activations'] / 1e6:.2f}M "
                f"fourier=({args.fourier_rel_near},{args.fourier_rel_freqs}) sw={args.sliding_window_size} "
                f"indep_head={bool(args.indep_head)} emb_sqrtD={bool(args.emb_sqrtD)} pve6={bool(args.use_pve6)} "
                f"x0_mlp={bool(args.x0_mlp_anchor)} softcap={bool(args.logit_softcap)} z_loss={float(args.z_loss_coeff):g} wsd_decay={args.wsd_decay:.2f}",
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
                    inv_micro, (m_i > 0), (m_i == n_micro - 1), head_bias_act, bool(args.logit_softcap),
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
                            inv_micro, False, False, head_bias_act, bool(args.logit_softcap),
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
                            inv_micro, False, False, head_bias_act, bool(args.logit_softcap),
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
                ce_ok = CK.select_verified_dense_ce(
                    True, V, int(args.hidden), device, use_softcap=bool(args.logit_softcap)
                )
                if rank == 0:
                    print(
                        f"[ce_gate] smem_bf16_ce_verified={ce_ok} (V={V}, D={int(args.hidden)}, softcap={bool(args.logit_softcap)})",
                        flush=True,
                    )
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

            def _probe_ckpt_mode_local(probe_batch, candidates, max_gib_by_mode, tag: str):
                """Deadlock-free collective VRAM probe: ZERO NCCL collectives inside try/except.

                Each rank tests local fwd+bwd (including FusedDenseBF16CE without reduce_scatter),
                catches OOM locally, clears grads/cache, and synchronizes via a single MAX all_reduce.
                """
                ids_p, cu_p, mx_p, _, _, tgt_p, _, val_p, _, _ = probe_batch
                vf_p = val_p.to(torch.float32)
                w_den_p = vf_p.sum().clamp_min(1.0)
                a_m_p = vf_p
                inject_oom = os.environ.get("NANOTB_INJECT_PROBE_OOM", "")
                chosen = candidates[-1]
                for mode_cand in candidates:
                    if mode_cand == candidates[-1]:
                        chosen = mode_cand
                        break
                    ok_loc = 1
                    peak_loc = 0.0
                    opt.zero_grads()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    model.loop_ckpt_mode = mode_cand
                    try:
                        if inject_oom == f"{rank}:{mode_cand}":
                            raise RuntimeError("CUDA out of memory (injected fault test)")
                        h_p = model.hidden(ids_p, cu_p, mx_p)
                        loss_p = CK.FusedDenseBF16CE.apply(
                            h_p, opt.head_act, tgt_p, vf_p, a_m_p,
                            w_den_p, None, 1.0,
                            ce_ws, None, None, args_stats_out,
                            None, 0.0, True, float(args.z_loss_coeff), None, head_surf_owners,
                            1.0, False, True, head_bias_act, bool(args.logit_softcap),
                        )
                        loss_p.backward()
                        del h_p, loss_p
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                            peak_loc = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                            if peak_loc > float(max_gib_by_mode.get(mode_cand, 62.0)):
                                ok_loc = 0
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower():
                            ok_loc = 0
                        else:
                            raise
                    finally:
                        opt.zero_grads()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    probe_t = torch.tensor([float(1 - ok_loc), peak_loc], dtype=torch.float32, device=device)
                    if use_ddp and world > 1:
                        dist.all_reduce(probe_t, op=dist.ReduceOp.MAX)
                    if probe_t[0].item() < 0.5:
                        chosen = mode_cand
                        if rank == 0:
                            print(
                                f"[ckpt_probe] {tag} mode='{chosen}' verified cleanly: max_peak={probe_t[1].item():.2f} GiB",
                                flush=True,
                            )
                        return chosen
                    if rank == 0:
                        print(
                            f"[ckpt_probe] {tag} mode='{mode_cand}' rejected (max_peak={probe_t[1].item():.2f} GiB); trying next tier",
                            flush=True,
                        )
                if rank == 0:
                    print(f"[ckpt_probe] {tag} falling back to final tier mode='{chosen}'", flush=True)
                return chosen

            base_nloc = max(4, (max(world, int(args.batch)) // max(1, world)) * int(args.seq_len))
            # Collective-safe, deadlock-free preflight VRAM probe at true `base_nloc` (`32,768` tok/GPU)
            probe_b32 = _make_probe_batch(base_nloc, int(args.seq_len))
            if args.loop_ckpt == "auto" and base_nloc <= 32768:
                cands_32k = ("none", "split", "full") if int(args.loop_num_passes) <= 1 else ("split", "full")
                fast_32k_mode = _probe_ckpt_mode_local(
                    probe_b32, cands_32k, {"none": 66.0, "split": 72.0}, f"N_loc={base_nloc}"
                )
            model.loop_ckpt_mode = fast_32k_mode
            # Warm Stage-0 microbatch if its `N_loc` differs from `base_nloc` (using already-verified safe ckpt mode)
            if int(first_micro_batches[0][0].numel()) != base_nloc:
                run_step([first_micro_batches[0]], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            # Full distributed warmup (NCCL + MuonH + MTP) under already-verified `fast_32k_mode`
            run_step([probe_b32], 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if rank == 0 and int(args.fourier_rel_near) > 0:
                try:
                    _fcache = getattr(M._fourier_attn_mod, "_BAND_FLASH_SPEC_CACHE", {})
                    _fsum = {f"H{k[1]}_KV{k[2]}_v{k[3]}_qk{k[4]}_{'win' if k[5] else 'full'}": v[0] for k, v in _fcache.items()}
                    print(f"[fourier_fa3] specs={_fsum}", flush=True)
                except Exception:
                    pass
            del probe_b32

            # Collective-safe, deadlock-free preflight VRAM probe & warmup if any stage has `N_loc > base_nloc`
            max_stage_nloc = max((b_s * t_s // max(1, world)) for t_s, b_s, _, _ in stages)
            if max_stage_nloc > base_nloc:
                probe_b64 = _make_probe_batch(max_stage_nloc, int(args.seq_len))
                if args.loop_ckpt == "auto":
                    cands_64k = (
                        ("none", "split", "full")
                        if (int(args.loop_num_passes) <= 1 and fast_32k_mode == "none")
                        else ("split", "full")
                    )
                    stage3_64k_mode = _probe_ckpt_mode_local(
                        probe_b64, cands_64k, {"none": 64.0, "split": 72.0}, f"Stage-3 N_loc={max_stage_nloc}"
                    )
                else:
                    stage3_64k_mode = init_ckpt_mode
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
        post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
        mt_t = torch.tensor([float(clock.total()), float(time.perf_counter() - t_wall0)], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(mt_t, src=0)
        member_t0_clk = float(mt_t[0].item())
        member_t0_wall = float(mt_t[1].item())
        frac_share = float(spec.get("budget_frac", 1.0)) / max(1e-6, float(rem_frac))
        rem_members = K - m_idx
        ens_res = 45.0 if (K > 1 and args.max_steps == 0) else 0.0
        rem_post = post_res * rem_members + ens_res
        if args.target_train_wall > 0.0 and args.max_steps == 0:
            rem_wall = max(30.0, float(args.target_train_wall) - member_t0_wall - rem_post)
            if math.isfinite(raw_budget_s) and raw_budget_s > 0.0:
                rem_clk = max(30.0, raw_budget_s - member_t0_clk - rem_post)
                budget_s = min(rem_wall, rem_clk) * frac_share
            else:
                budget_s = rem_wall * frac_share
        elif args.max_steps == 0 and math.isfinite(raw_budget_s) and raw_budget_s > 0.0:
            auto_wall_margin = 145.0 if raw_budget_s <= 4000.0 else (850.0 if K > 1 else 300.0)
            eff_target_wall = max(120.0, raw_budget_s - auto_wall_margin)
            rem_wall = max(30.0, eff_target_wall - member_t0_wall - rem_post)
            rem_clk = max(30.0, raw_budget_s - member_t0_clk - rem_post)
            budget_s = min(rem_wall, rem_clk) * frac_share
        else:
            rem_clk = max(30.0, (raw_budget_s if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 3600.0) - member_t0_clk - rem_post)
            budget_s = rem_clk * frac_share

        if rank == 0:
            print(
                f"[clock][m{m_idx}/{K}:{spec['name']}] setup={time.perf_counter() - t_setup0:.1f}s raw_budget={raw_budget_s:.1f}s "
                f"target_wall={args.target_train_wall:.1f}s post_reserve={post_res:.1f}s member_budget={budget_s:.1f}s "
                f"loop_ckpt_32k={fast_32k_mode}",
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
            if clock.init().done:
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
                extra_mgr.set_t_frac(t_frac_sched, allow_stop=(m_idx == K - 1))
                if in_cool_phase and args.extra_cool_p_a <= 0.0:
                    cool_pure_train_tokens += cur_B * cur_T * cur_grad_accum
                tr_toks_est = float(max(0, extra_mgr.toks_train - extra_toks_train0) * world + cool_pure_train_tokens)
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
                    ctrl_t[0] = max(0.0, float(clock.total()) - member_t0_clk)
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
                    f"[step {step:5d}] tf={t_frac_now:.3f} B={cur_B}x{cur_grad_accum} T={cur_T} cool={int(in_cool_phase)} "
                    f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                    f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M dt={avg_dt:.3f}s wall={elapsed_s:.1f}s",
                    flush=True,
                )

            stop_flag = False
            if args.max_steps > 0:
                stop_flag = step >= args.max_steps
            else:
                wall_m = (time.perf_counter() - t_wall0) - member_t0_wall
                wall_hit = (wall_m >= budget_s) or (
                    (args.target_train_wall > 0.0) and ((time.perf_counter() - t_wall0) >= max(30.0, args.target_train_wall - rem_post))
                )
                stop_flag = (not go) or (elapsed_s >= budget_s) or (rank == 0 and wall_hit)
            sf_t = torch.tensor([1 if stop_flag else 0], dtype=torch.int32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(sf_t, src=0)
            if int(sf_t.item()) != 0:
                break

        loader.stop()
        extra_stats = extra_mgr.stats() if extra_mgr is not None else None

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

        best_tau = 1.0
        temp_cal_val_bpb = float("nan")
        temp_cal_base_bpb = float("nan")
        if len(val_sel_docs) > 0:
            best_tau, temp_cal_val_bpb, temp_cal_base_bpb = calibrate_static_temp_val_sel(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            if best_tau != 1.0:
                if bool(model.c.get("logit_softcap", False)):
                    model.c["logit_temp"] = float(best_tau)
                    model_cfg["logit_temp"] = float(best_tau)
                else:
                    with torch.no_grad():
                        model.lm_head.weight.mul_(1.0 / best_tau)
                        if model.head_bias is not None:
                            model.head_bias.mul_(1.0 / best_tau)
            if rank == 0:
                cal_dst = "model.c['logit_temp']" if bool(model.c.get("logit_softcap", False)) else (
                    "lm_head.weight+head_bias" if model.head_bias is not None else "lm_head.weight"
                )
                print(
                    f"[temp_cal] tau*={best_tau:.3f} applied to {cal_dst} | "
                    f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                    f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f})",
                    flush=True,
                )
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

        if use_ddp:
            dist.barrier()

        weights_file = "model.pt" if K == 1 else f"model_{m_idx}.pt"

        def _save_member_weights():
            torch.save(model.state_dict(), os.path.join(args.out, weights_file))
            print(
                f"[member {m_idx}/{K}:{spec['name']}] saved {weights_file} | steps={step} "
                f"toks={total_tokens:,} winner={best_name} tau={best_tau:.3f} val_sel={best_val_sel:.5f}",
                flush=True,
            )
            return True

        _rank0_call_and_bcast(_save_member_weights, rank, use_ddp, label=f"save_member_{m_idx}")

        return {
            "name": spec["name"],
            "weights_file": weights_file,
            "model_cfg": model_cfg,
            "steps": step,
            "total_tokens": int(total_tokens),
            "passes_main_est": round(float(total_tokens) / float(est_toks_per_ep_main), 3),
            "n_params": int(n_params),
            "param_counts": pcounts,
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
            "val_sel_best_bpb": round(best_val_sel, 6) if math.isfinite(best_val_sel) else None,
            "val_sel_results": swa_results,
            "final_seen": final_seen,
            "final_unseen": final_unseen,
            "final_gap": round(final_gap, 6) if math.isfinite(final_gap) else None,
            "gap_curve": gap_curve,
            "extra_stats": extra_stats,
        }


    # ------------------------------------------------------------------ 10. Run K Member(s), Ensemble Calibration & Save Checkpoint
    base_args = args
    member_results = []
    for m_idx, spec in enumerate(member_specs):
        m_args = copy.copy(base_args)
        for k_s, v_s in spec.items():
            if k_s in ("name", "budget_frac", "seed_offset"):
                continue
            if hasattr(m_args, k_s):
                setattr(m_args, k_s, v_s)
        m_args.seed = int(base_args.seed) + int(spec.get("seed_offset", 0))
        if int(m_args.loop_num_passes) <= 1:
            if "loop_start" not in spec:
                m_args.loop_start = 0
            if "loop_end" not in spec:
                m_args.loop_end = int(m_args.layers)
        rem_frac = sum(float(s.get("budget_frac", 1.0)) for s in member_specs[m_idx:])
        m_res = _train_member(m_idx, spec, rem_frac, m_args)
        member_results.append(m_res)
        M._fourier_attn_mod.clear_scratch()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    extra_stats_final = extra_mgr.stats() if extra_mgr is not None else None
    if extra_mgr is not None:
        extra_mgr.stop()
        if rank == 0:
            print(f"[extra] final rank-0 stats: {extra_stats_final}", flush=True)

    pb_lens_gpu_final = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    ens_cal_meta = {}
    ens_final_unseen = {}
    ens_final_seen = {}
    ens_final_gap = float("nan")

    if K > 1:
        ens_clocked = not clock.init().done
        if ens_clocked:
            clock.start()
        ens_models = []
        for mr in member_results:
            with torch.device("meta"):
                mk = M.Inkling2Mini(mr["model_cfg"], init_weights=False)
            sd_k = torch.load(os.path.join(base_args.out, mr["weights_file"]), map_location=device, weights_only=True)
            mk.load_state_dict(sd_k, assign=True)
            mk.eval()
            ens_models.append(mk)

        if len(val_sel_docs) > 0:
            ens_w, ens_beta, ens_temp, ens_val_bpb, ens_diag = calibrate_ensemble_val_sel(
                ens_models, val_sel_docs, pb_lens_gpu_final, base_args.seq_len, eos_id, device, rank, world, use_ddp
            )
        else:
            ens_w, ens_beta, ens_temp, ens_val_bpb, ens_diag = [1.0 / K] * K, 0.0, 1.0, float("nan"), {}

        ens_cal_meta = {
            "weights": [round(float(x), 6) for x in ens_w],
            "beta_geo": float(ens_beta),
            "ens_temp": float(ens_temp),
            "val_sel_args_bpb": round(float(ens_val_bpb), 6) if math.isfinite(ens_val_bpb) else None,
            "diagnostics": ens_diag,
        }
        if rank == 0:
            print(
                f"[ens_cal] K={K} w={ens_cal_meta['weights']} beta_geo={ens_beta:.2f} ens_temp={ens_temp:.3f} "
                f"val_sel_args_bpb={ens_val_bpb:.5f} diag={ens_diag}",
                flush=True,
            )
        if ens_clocked:
            clock.stop()

        if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
            ens_final_unseen = eval_ensemble_docs_bpb(
                ens_models, ens_w, ens_beta, ens_temp,
                unseen_val_docs, pb_lens_gpu_final, base_args.seq_len, eos_id, device, rank, world, use_ddp
            )
            ens_final_seen = eval_ensemble_docs_bpb(
                ens_models, ens_w, ens_beta, ens_temp,
                seen_train_docs, pb_lens_gpu_final, base_args.seq_len, eos_id, device, rank, world, use_ddp
            )
            ens_final_gap = ens_final_unseen["args_bpb"] - ens_final_seen["args_bpb"]
            if rank == 0:
                print(
                    f"[ens_final_gap] seen={ens_final_seen['args_bpb']:.5f} unseen={ens_final_unseen['args_bpb']:.5f} "
                    f"gap={ens_final_gap:+.5f} (synth={ens_final_unseen['synth_bpb']:.5f} copy={ens_final_unseen['copy_bpb']:.5f})",
                    flush=True,
                )
        del ens_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if use_ddp:
        dist.barrier()

    def _save_final_ckpt():
        t_tot = float(clock.total())
        if K == 1:
            mr0 = member_results[0]
            cfg_out = {
                "model": mr0["model_cfg"],
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
                "winner_swa": mr0["winner_swa"],
                "static_temp_folded": mr0["static_temp_folded"],
            }
            meta_out = {
                "steps": mr0["steps"],
                "total_tokens": mr0["total_tokens"],
                "passes_main_est": mr0["passes_main_est"],
                "clock_total_s": round(t_tot, 2),
                "wall_total_s": round(time.perf_counter() - t_wall0, 2),
                "n_params": mr0["n_params"],
                "param_counts": mr0["param_counts"],
                "holdout_repo_overlap": int(repo_overlap),
                "winner_swa": mr0["winner_swa"],
                "static_temp_folded": mr0["static_temp_folded"],
                "val_sel_results": mr0["val_sel_results"],
                "final_seen": mr0["final_seen"],
                "final_unseen": mr0["final_unseen"],
                "final_gap": mr0["final_gap"],
                "gap_curve": mr0["gap_curve"],
                "extra_stats": extra_stats_final,
                "args": vars(base_args),
            }
        else:
            cfg_out = {
                "model": member_results[0]["model_cfg"],
                "test_time_adaptation": False,
                "pure_static": True,
                "dual_surface_folded": bool(use_in_surf or use_head_surf),
                "ensemble": {
                    "members": [
                        {
                            "name": mr["name"],
                            "weights_file": mr["weights_file"],
                            "model": mr["model_cfg"],
                            "winner_swa": mr["winner_swa"],
                            "static_temp_folded": mr["static_temp_folded"],
                        }
                        for mr in member_results
                    ],
                    "weights": ens_cal_meta["weights"],
                    "beta_geo": ens_cal_meta["beta_geo"],
                    "ens_temp": ens_cal_meta["ens_temp"],
                },
            }
            meta_out = {
                "ensemble_K": K,
                "total_params": sum(int(mr["n_params"]) for mr in member_results),
                "total_steps": sum(int(mr["steps"]) for mr in member_results),
                "total_tokens": sum(int(mr["total_tokens"]) for mr in member_results),
                "clock_total_s": round(t_tot, 2),
                "wall_total_s": round(time.perf_counter() - t_wall0, 2),
                "holdout_repo_overlap": int(repo_overlap),
                "ensemble_calibration": ens_cal_meta,
                "final_seen": ens_final_seen,
                "final_unseen": ens_final_unseen,
                "final_gap": round(ens_final_gap, 6) if math.isfinite(ens_final_gap) else None,
                "members": member_results,
                "extra_stats": extra_stats_final,
                "args": vars(base_args),
            }
        with open(os.path.join(base_args.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_out, f, indent=2)
        with open(os.path.join(base_args.out, "train_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2)
        print(
            f"[done] saved pure-static checkpoint (K={K}) to {base_args.out} | "
            f"clock={t_tot:.1f}s wall={time.perf_counter() - t_wall0:.1f}s",
            flush=True,
        )
        return True

    _rank0_call_and_bcast(_save_final_ckpt, rank, use_ddp, label="save_final_ckpt")

    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and tmp_dir.startswith("/tmp"):
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass
    if use_ddp and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


if __name__ == "__main__":
    main()
