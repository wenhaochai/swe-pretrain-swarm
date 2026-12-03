"""Group B (`sr-22/exp15`) Pure-Static `Wide-12L x D=1536` `1p` `Inkling 2 Mini`
(`ckpt=0` + `DCT-FA3(64+32)` + `BoundFull[3,9]` + `HoloDual` + `NoReset-AR` + `CanonD-SwiGLU-Packed` + `x0_mlp_anchor`
+ `indep_head=1` + `emb_sqrtD=1`) + Power-Law QMC `<tool_args>` Windowing + Stage-Cursor-Exact `UST-13`
+ Single-Pass 4-Fold Repo-Disjoint OOF `2D_LP + 3-Level HierResBias + Predecessor id_inv_tau`.

Pure static neural causal LM trained strictly from scratch on `--data` (`/data/train` + `/data/train/extra`),
strictly causal & stateless (`test_time_adaptation=false`, zero copy/pointer modules).
"""
import time as _early_time
_T0_PROCESS = _early_time.perf_counter()

import atexit
import os
import shutil
import tempfile

_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_job_tag_env = os.environ.get("SLURM_JOB_ID", os.environ.get("MASTER_PORT", str(os.getppid())))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{_job_tag_env}_p{os.getpid()}_r{_local_rank_env}"
os.makedirs(f"{_jit_root}/tmp", mode=0o755, exist_ok=True)
os.makedirs(f"{_jit_root}/triton/r{_local_rank_env}", mode=0o755, exist_ok=True)
os.makedirs(f"{_jit_root}/inductor/r{_local_rank_env}", mode=0o755, exist_ok=True)
os.makedirs(f"{_jit_root}/torch_ext/r{_local_rank_env}", mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = f"{_jit_root}/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton/r{_local_rank_env}"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor/r{_local_rank_env}"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext/r{_local_rank_env}"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = f"{_jit_root}/tmp"
atexit.register(shutil.rmtree, _jit_root, True)

import argparse
import hashlib
import json
import math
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
import extra_engine as EE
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
    # Scaled Wide-12L x D=1536 1-pass Inkling 2 Mini trunk (`nanotb/447` + `nanotb/438,439,441` verified recipe)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--inter", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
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
    # HoloDual + NoReset-AR + CanonD-SwiGLU-Packed + x0-MLP-Anchor + DCT-FA3 + ArgsLSE0 modular features
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--holo_decays", type=str, default="0.0,0.50,0.85,0.96")
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--use_q_canon", type=int, default=0)
    ap.add_argument("--use_mlp_canon", type=int, default=1)
    ap.add_argument("--use_canond_swiglu", type=int, default=1)
    ap.add_argument("--mlp_x0_scale", type=float, default=0.08)
    ap.add_argument("--mlp_x0_learnable", type=int, default=1)
    ap.add_argument("--use_boundary_msar12", type=int, default=0)
    ap.add_argument("--canon_lr_scale", type=float, default=3.0)
    ap.add_argument("--use_hydra_mem", type=int, default=0)
    ap.add_argument("--hydra_ngram_ns", type=str, default="2,3")
    ap.add_argument("--hydra_table_sizes", type=str, default="4093,4099")
    ap.add_argument("--hydra_embed_dim", type=int, default=128)
    ap.add_argument("--hydra_canon_ids", type=int, default=1)
    ap.add_argument("--use_split_band_attn", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--use_blexmixv", type=int, default=0)
    ap.add_argument("--blex_every", type=int, default=3)
    ap.add_argument("--blex_gate_dim", type=int, default=32)
    ap.add_argument("--blex_gate_bias", type=float, default=-1.5)
    ap.add_argument("--use_args_head_bias", type=int, default=1)
    ap.add_argument("--args_bias_mpt", type=float, default=4.0)
    ap.add_argument("--args_bias_repo_balance", type=int, default=1)
    ap.add_argument("--learnable_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_lr_scale", type=float, default=0.15)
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
    # DualSurface + Calibrated Low-Epoch Regularizers
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
    ap.add_argument("--neftune_eta", type=float, default=0.02)
    ap.add_argument("--noncopy_tok_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--reg_anneal_start", type=float, default=0.50)
    ap.add_argument("--reg_anneal_end", type=float, default=0.70)
    # Group B (`UST-13`): Pass-Gated Zero-Hardcoding Universal Schema Transducer -> 100%-Target Cooldown
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_dir", type=str, default="", help="Defaults to <train_dir>/extra if empty")
    ap.add_argument("--extra_p", type=float, default=0.36)
    ap.add_argument("--extra_min_pass", type=float, default=0.85)
    ap.add_argument("--extra_ramp_passes", type=float, default=0.20)
    ap.add_argument("--extra_p_max", type=float, default=0.52)
    ap.add_argument("--extra_mid_start", type=float, default=0.58)
    ap.add_argument("--extra_cool_start", type=float, default=0.76)
    ap.add_argument("--extra_cool_p", type=float, default=0.0)
    ap.add_argument("--extra_cool_p_a", type=float, default=0.0)
    ap.add_argument("--extra_max_reservoir_docs", type=int, default=384)
    ap.add_argument("--extra_overlap_keep_prob", type=float, default=0.20)
    ap.add_argument("--extra_probe_lines", type=int, default=24)
    ap.add_argument("--extra_allow_think_wrap", type=int, default=0)
    ap.add_argument("--extra_antiloop_k", type=int, default=3)
    ap.add_argument("--extra_lang_rebalance", type=int, default=1)
    ap.add_argument("--extra_argdense_k", type=int, default=3)
    ap.add_argument("--extra_prop_prefix", type=float, default=0.15)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_args_scale", type=float, default=1.15)
    ap.add_argument("--extra_src_scale", type=float, default=1.10)
    ap.add_argument("--extra_style_scale", type=float, default=0.35)
    ap.add_argument("--extra_ctx_scale", type=float, default=0.45)
    ap.add_argument("--extra_sys_scale", type=float, default=0.00)
    # Two-Phase Anti-Memorization Data Curriculum (`argdense_k=3` + `83-85% res==1`) + IBD-Mask
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--ctx_warmup", type=int, default=-1)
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
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.58)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.14)
    ap.add_argument("--cool_dup_rel", type=float, default=0.25)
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
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.25)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Post-Extra `[0.77, 1.00]` Multi-Horizon Sphere-SWA + Re-Origined EDM2 Power-EMA + BEMA
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.77)
    ap.add_argument("--swa_mid_start", type=float, default=0.84)
    ap.add_argument("--swa_tight_start", type=float, default=0.91)
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.77)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema2_start", type=float, default=0.77)
    ap.add_argument("--pema2_gamma", type=float, default=1.94)
    ap.add_argument("--pema3_start", type=float, default=0.84)
    ap.add_argument("--pema3_gamma", type=float, default=2.50)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--val_sel_docs", type=int, default=24)
    ap.add_argument("--unseen_val_docs", type=int, default=24)
    ap.add_argument("--seen_train_docs", type=int, default=16)
    ap.add_argument("--gap_eval_fracs", type=str, default="0.40,0.76,0.92")
    ap.add_argument("--oof_cal", type=int, default=1)
    ap.add_argument("--oof_folds", type=int, default=4)
    ap.add_argument("--oof_resbias", type=int, default=1)
    ap.add_argument("--oof_id_tau", type=int, default=1)
    ap.add_argument("--oof_repo_cap", type=float, default=3.0)
    ap.add_argument("--oof_prev_cap", type=float, default=6.0)
    # Kernels & Wall-Clock Controller (`2.4h` = `8,460s` train inside `<=9,000s` fast-lane `budget.json`)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=8460.0)
    ap.add_argument("--post_reserve_s", type=float, default=45.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def _init_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        try:
            if os.path.isdir("/sys/class/net") and os.listdir("/sys/class/net") == ["lo"]:
                os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
                os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        except Exception:
            pass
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
    b_add = (
        model.head_bias.detach().float().view(1, -1)
        if (model.head_bias is not None and bool(model.head_bias.any().item()))
        else None
    )
    id_sc = (
        model.id_inv_tau.detach().float().contiguous()
        if (
            getattr(model, "id_inv_tau", None) is not None
            and bool(((model.id_inv_tau - 1.0).abs().max() > 1e-6).item())
        )
        else None
    )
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
    b_add = (
        model.head_bias.detach().float().view(1, -1)
        if (model.head_bias is not None and bool(model.head_bias.any().item()))
        else None
    )
    S = max(1, seq_len // 2)
    nll_grid = torch.zeros(n_t, dtype=torch.float64, device=device)
    tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)

    with M.uncompiled_blocks():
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
                            for c0 in range(0, na, 4096):
                                c1 = min(na, c0 + 4096)
                                lg = (h_a[c0:c1].to(W.dtype) @ W.t()).float()
                                if b_add is not None:
                                    lg.add_(b_add)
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
def fit_oof_readout_val_sel(
    model: M.Inkling2Mini,
    doc_slices,
    doc_repo_keys,
    pb_lens_gpu: torch.Tensor,
    canon_lut_np: np.ndarray,
    seq_len: int,
    eos_id: int,
    bos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    n_folds: int = 4,
    enable_resbias: bool = True,
    enable_id_tau: bool = True,
    repo_cap: float = 3.0,
    prev_cap: float = 6.0,
) -> dict:
    """Single-pass uncompiled 4-Fold Repo-Disjoint OOF Readout Calibration strictly on `val_sel`
    (`unseen_val` never touched):
      - Stage A: 2D Decoupled Logit+Prior (`alpha_W * z + beta_b * b_0`) gated on OOF BPB + >=75% fold wins.
      - Stage B: 3-Level Hierarchical Empirical-Bayes Repo-Capped Residual Bias
        (`ByteLen 1..10+ -> DualSurface CanonStem -> TokenID`, positive boosts gated on `df_repo >= 2`
        and repo-capped occurrence support `min(c_{r,v}, repo_cap)`), folded into `head_bias` (0.000 ms score cost).
      - Stage C: 1-Step Repo-Capped Damped-Newton Predecessor `id_inv_tau[prev_id]` gated on OOF BPB + >=75% fold wins.
    """
    t0 = time.perf_counter()
    n_docs = len(doc_slices)
    if n_docs == 0:
        return {"active": False, "reason": "empty_val_sel"}

    rk_clean = [
        (str(doc_repo_keys[j]).strip() if (j < len(doc_repo_keys) and str(doc_repo_keys[j]).strip()) else f"doc_{j}")
        for j in range(n_docs)
    ]
    uniq_repos = sorted(set(rk_clean))
    R = len(uniq_repos)
    repo_map = {rk: ri for ri, rk in enumerate(uniq_repos)}
    doc_repo_idx = [repo_map[rk] for rk in rk_clean]
    repo_approx_len = [0] * R
    for j, (dtoks, _) in enumerate(doc_slices):
        repo_approx_len[doc_repo_idx[j]] += int(len(dtoks))

    K = min(max(1, int(n_folds)), R)
    if K < 2:
        tau, cal_bpb, base_bpb = calibrate_static_temp_val_sel(
            model, doc_slices, pb_lens_gpu, seq_len, eos_id, device, rank, world, use_ddp
        )
        if tau != 1.0:
            model.lm_head.weight.mul_(1.0 / tau)
            if model.head_bias is not None and bool(model.head_bias.any().item()):
                model.head_bias.mul_(1.0 / tau)
        return {
            "active": tau != 1.0,
            "mode": "1d_fallback",
            "alpha_W": round(1.0 / tau, 5),
            "beta_b": round(1.0 / tau, 5),
            "base_val_sel_bpb": round(base_bpb, 6) if math.isfinite(base_bpb) else None,
            "final_val_sel_bpb": round(cal_bpb, 6) if math.isfinite(cal_bpb) else None,
        }

    # Greedy load-balanced deterministic repo -> fold assignment (100% repo-disjoint across all K folds)
    repo_order = sorted(range(R), key=lambda r: (-repo_approx_len[r], uniq_repos[r]))
    fold_loads = [0] * K
    repo_fold = [0] * R
    for r in repo_order:
        f_best = min(range(K), key=lambda f: (fold_loads[f], f))
        repo_fold[r] = f_best
        fold_loads[f_best] += repo_approx_len[r]
    repo_fold_np = np.asarray(repo_fold, dtype=np.int64)

    was_train = model.training
    model.eval()
    dt_h = torch.bfloat16 if device.type == "cuda" else torch.float32
    W0 = model.lm_head.weight.detach().to(dt_h).contiguous()
    V, D = W0.shape
    b0 = (
        model.head_bias.detach().float().clone()
        if model.head_bias is not None
        else torch.zeros(V, dtype=torch.float32, device=device)
    )
    has_b0 = bool((b0.abs().max() > 1e-6).item())

    S = max(1, seq_len // 2)
    h_parts = []
    tgt_parts = []
    prev_parts = []
    doc_parts = []
    repo_parts = []
    fold_parts = []
    doc_ntoks = torch.zeros(n_docs, dtype=torch.float64, device=device)
    fold_bytes = torch.zeros(K, dtype=torch.float64, device=device)

    with M.uncompiled_blocks():
        for j in range(rank, n_docs, max(1, world)):
            d_toks, d_cats = doc_slices[j]
            L_doc = len(d_toks)
            if L_doc < 2:
                continue
            r_j = int(doc_repo_idx[j])
            f_j = int(repo_fold[r_j])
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
                        na = int(idx_a.numel())
                        if na > 0:
                            tgt_a = tgt_all.index_select(0, idx_a)
                            prev_a = inp_prev.index_select(0, idx_a)
                            h_a = h[lo_pos - 1 : T_w - 1].index_select(0, idx_a).to(dt_h).contiguous()
                            h_parts.append(h_a)
                            tgt_parts.append(tgt_a)
                            prev_parts.append(prev_a)
                            doc_parts.append(torch.full((na,), j, dtype=torch.long, device=device))
                            repo_parts.append(torch.full((na,), r_j, dtype=torch.long, device=device))
                            fold_parts.append(torch.full((na,), f_j, dtype=torch.long, device=device))
                            doc_ntoks[j] += float(na)
                            fold_bytes[f_j] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                prev = end
                if end >= L_doc:
                    break
                start += S

    if use_ddp and world > 1:
        dist.all_reduce(doc_ntoks, op=dist.ReduceOp.SUM)
        dist.all_reduce(fold_bytes, op=dist.ReduceOp.SUM)

    fold_bytes_np = fold_bytes.cpu().numpy()
    tot_bytes = float(fold_bytes_np.sum())
    active_folds = [f for f in range(K) if fold_bytes_np[f] > 0.0]
    if tot_bytes <= 0.0 or len(active_folds) < 2:
        if was_train:
            model.train()
        return {"active": False, "reason": "insufficient_fold_bytes", "tot_bytes": tot_bytes}

    if len(h_parts) > 0:
        h_loc = torch.cat(h_parts, dim=0)
        tgt_loc = torch.cat(tgt_parts, dim=0)
        prev_loc = torch.cat(prev_parts, dim=0)
        doc_loc = torch.cat(doc_parts, dim=0)
        repo_loc = torch.cat(repo_parts, dim=0)
        fold_loc = torch.cat(fold_parts, dim=0)
    else:
        h_loc = torch.empty((0, D), dtype=dt_h, device=device)
        tgt_loc = torch.empty((0,), dtype=torch.long, device=device)
        prev_loc = torch.empty((0,), dtype=torch.long, device=device)
        doc_loc = torch.empty((0,), dtype=torch.long, device=device)
        repo_loc = torch.empty((0,), dtype=torch.long, device=device)
        fold_loc = torch.empty((0,), dtype=torch.long, device=device)
    del h_parts, tgt_parts, prev_parts, doc_parts, repo_parts, fold_parts

    N_loc = int(h_loc.shape[0])
    N_tot = float(doc_ntoks.sum().item())
    # Doc-balanced position weights `w_i = 1 / sqrt(max(32, n_args[doc_i]))`, normalized so global mean == 1.0
    doc_w_lut = 1.0 / torch.clamp(doc_ntoks, min=32.0).sqrt()
    w_raw_loc = doc_w_lut.index_select(0, doc_loc) if N_loc > 0 else torch.empty((0,), dtype=torch.float64, device=device)
    w_sum_t = torch.tensor([float(w_raw_loc.sum().item())], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(w_sum_t, op=dist.ReduceOp.SUM)
    w_norm_scale = (N_tot / max(1e-9, float(w_sum_t[0].item()))) if N_tot > 0.0 else 1.0
    w_loc = (w_raw_loc * w_norm_scale).to(torch.float32)

    ln2 = math.log(2.0)
    req_fold_wins = max(2, int(math.ceil(0.75 * len(active_folds))))

    # ---------------- Stage A: 4-Fold Repo-Disjoint OOF 2D Decoupled Logit+Prior (alpha_W, beta_b) ----------------
    a_grid = [0.86, 0.90, 0.93, 0.96, 0.98, 1.00, 1.02, 1.04, 1.07, 1.10, 1.14]
    b_grid = [0.76, 0.86, 0.93, 0.97, 1.00, 1.03, 1.07, 1.14, 1.24] if has_b0 else [1.00]
    pairs_2d = [(a, b) for a in a_grid for b in b_grid]
    idx_id = pairs_2d.index((1.00, 1.00))
    idx_1d = [pi for pi, (a, b) in enumerate(pairs_2d) if (not has_b0) or abs(a - b) < 1e-6]
    if not has_b0 or len(idx_1d) < 3:
        # Also include tied `b == a` 1D pairs explicitly so 1D fallback is exact
        extra_1d = [(a, a) for a in a_grid if (a, a) not in pairs_2d]
        pairs_2d.extend(extra_1d)
        idx_1d = [pi for pi, (a, b) in enumerate(pairs_2d) if (not has_b0) or abs(a - b) < 1e-6]

    n_pairs = len(pairs_2d)
    fold_nll_a = torch.zeros((n_pairs, K), dtype=torch.float64, device=device)
    b0_row = b0.view(1, -1)
    for c0 in range(0, N_loc, 2048):
        c1 = min(N_loc, c0 + 2048)
        z_c = (h_loc[c0:c1] @ W0.t()).float()
        tc = tgt_loc[c0:c1]
        fc = fold_loc[c0:c1]
        for pi, (a_v, b_v) in enumerate(pairs_2d):
            lg = (z_c * a_v).add_(b0_row, alpha=b_v) if has_b0 else (z_c * a_v)
            ce = F.cross_entropy(lg, tc, reduction="none").to(torch.float64)
            fold_nll_a[pi].scatter_add_(0, fc, ce)
    if use_ddp and world > 1:
        dist.all_reduce(fold_nll_a, op=dist.ReduceOp.SUM)
    fn_a = fold_nll_a.cpu().numpy()
    tot_a = fn_a.sum(axis=1)
    base_bpb = float(tot_a[idx_id] / (tot_bytes * ln2))

    oof_2d_nll = 0.0
    wins_2d = 0
    for fk in active_folds:
        tr_nll = tot_a - fn_a[:, fk]
        bk = int(np.argmin(tr_nll))
        oof_2d_nll += float(fn_a[bk, fk])
        if fn_a[bk, fk] < fn_a[idx_id, fk] - 1e-9:
            wins_2d += 1
    oof_2d_bpb = float(oof_2d_nll / (tot_bytes * ln2))

    oof_1d_nll = 0.0
    wins_1d = 0
    arr_1d = np.asarray(idx_1d, dtype=np.int64)
    for fk in active_folds:
        tr_nll_1d = tot_a[arr_1d] - fn_a[arr_1d, fk]
        bk_1d = int(arr_1d[int(np.argmin(tr_nll_1d))])
        oof_1d_nll += float(fn_a[bk_1d, fk])
        if fn_a[bk_1d, fk] < fn_a[idx_id, fk] - 1e-9:
            wins_1d += 1
    oof_1d_bpb = float(oof_1d_nll / (tot_bytes * ln2))

    alpha_star, beta_star = 1.0, 1.0
    stage_a_mode = "identity"
    if oof_2d_bpb < base_bpb - 1e-5 and wins_2d >= req_fold_wins and oof_2d_bpb <= oof_1d_bpb + 1e-6:
        best_full = int(np.argmin(tot_a))
        a_raw, b_raw = pairs_2d[best_full]
        alpha_star = 1.0 + 0.90 * (a_raw - 1.0)
        beta_star = (1.0 + 0.90 * (b_raw - 1.0)) if has_b0 else 1.0
        stage_a_mode = "2d_lp"
    elif oof_1d_bpb < base_bpb - 1e-5 and wins_1d >= req_fold_wins:
        best_1d = int(arr_1d[int(np.argmin(tot_a[arr_1d]))])
        a_raw, b_raw = pairs_2d[best_1d]
        alpha_star = 1.0 + 0.90 * (a_raw - 1.0)
        beta_star = alpha_star if has_b0 else 1.0
        stage_a_mode = "1d_tau"

    W_cal = (W0.float() * float(alpha_star)).to(dt_h).contiguous()
    b_cal = (b0 * float(beta_star)).contiguous()

    # --------- Stage B: 4-Fold OOF 3-Level Empirical-Bayes Repo-Capped Residual Bias (`delta_b[v]`) ---------
    oof_rb_bpb = float("nan")
    stage_b_accepted = False
    rb_cfg_win = None
    bl_np = np.clip(pb_lens_gpu.detach().cpu().numpy().astype(np.int64), 1, 10) - 1  # 0..9 for 1..10+ bytes
    canon_np = np.clip(np.asarray(canon_lut_np[:V], dtype=np.int64), 0, V - 1)
    special_ids = {int(eos_id)}
    if int(bos_id) >= 0:
        special_ids.add(int(bos_id))

    if enable_resbias and len(active_folds) >= 3:
        obs_rv = torch.zeros((R, V), dtype=torch.float32, device=device)
        exp_rv = torch.zeros((R, V), dtype=torch.float32, device=device)
        cnt_rv = torch.zeros((R, V), dtype=torch.float32, device=device)
        ones_f32 = torch.ones((2048,), dtype=torch.float32, device=device)
        b_cal_row = b_cal.view(1, -1)
        for c0 in range(0, N_loc, 2048):
            c1 = min(N_loc, c0 + 2048)
            nb = c1 - c0
            lg = (h_loc[c0:c1] @ W_cal.t()).float().add_(b_cal_row)
            probs = F.softmax(lg, dim=-1)
            rc = repo_loc[c0:c1]
            tc = tgt_loc[c0:c1]
            wc = w_loc[c0:c1]
            exp_rv.index_add_(0, rc, probs * wc.unsqueeze(-1))
            lin_idx = rc * V + tc
            obs_rv.view(-1).scatter_add_(0, lin_idx, wc)
            cnt_rv.view(-1).scatter_add_(0, lin_idx, ones_f32[:nb])
        if use_ddp and world > 1:
            dist.all_reduce(obs_rv, op=dist.ReduceOp.SUM)
            dist.all_reduce(exp_rv, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt_rv, op=dist.ReduceOp.SUM)

        obs_rv_np = obs_rv.cpu().numpy().astype(np.float64)
        exp_rv_np = exp_rv.cpu().numpy().astype(np.float64)
        cnt_rv_np = cnt_rv.cpu().numpy().astype(np.float64)
        del obs_rv, exp_rv, cnt_rv

        valid_voc = np.ones(V, dtype=bool)
        for sid in special_ids:
            if 0 <= sid < V:
                valid_voc[sid] = False

        def _fit_hier_delta(repo_mask_bool: np.ndarray, m3: float, eta: float) -> np.ndarray:
            O = obs_rv_np[repo_mask_bool].sum(axis=0)
            E = exp_rv_np[repo_mask_bool].sum(axis=0)
            C_sub = cnt_rv_np[repo_mask_bool]
            df_v = (C_sub > 0.5).sum(axis=0)
            s_cap_v = np.minimum(C_sub, float(repo_cap)).sum(axis=0)

            # Level 1: ByteLen bucket (1..10+ bytes)
            O1 = np.bincount(bl_np[valid_voc], weights=O[valid_voc], minlength=10)
            E1 = np.bincount(bl_np[valid_voc], weights=E[valid_voc], minlength=10)
            S1 = np.bincount(bl_np[valid_voc], weights=s_cap_v[valid_voc], minlength=10)
            mu1_b = np.log((O1 + 20.0) / (E1 + 20.0)) * (S1 / (S1 + 30.0))
            mu1_v = mu1_b[bl_np]

            # Level 2: DualSurface CanonStem owner (`canon_np[v]`)
            O2 = np.bincount(canon_np[valid_voc], weights=O[valid_voc], minlength=V)
            E2 = np.bincount(canon_np[valid_voc], weights=E[valid_voc], minlength=V)
            C_stem = np.zeros((C_sub.shape[0], V), dtype=np.float64)
            for rr in range(C_sub.shape[0]):
                C_stem[rr] = np.bincount(canon_np[valid_voc], weights=C_sub[rr, valid_voc], minlength=V)
            df_stem = (C_stem > 0.5).sum(axis=0)
            s_stem = np.minimum(C_stem, 2.0 * float(repo_cap)).sum(axis=0)
            gate2 = (df_stem >= 2).astype(np.float64) * (s_stem / (s_stem + 6.0))
            O2_g = np.where(O2 > E2, E2 + (O2 - E2) * gate2, O2)
            m2 = 8.0
            mu2_stem = np.log((O2_g + m2 * np.exp(mu1_v)) / (E2 + m2))
            mu2_v = mu2_stem[canon_np]

            # Level 3: Leaf Token v (positive excess strictly gated on `df_v >= 2` + repo-capped support)
            gate3 = (df_v >= 2).astype(np.float64) * (s_cap_v / (s_cap_v + 2.0 * float(repo_cap)))
            O3_g = np.where(O > E, E + (O - E) * gate3, O)
            mu3_v = np.log((O3_g + float(m3) * np.exp(mu2_v)) / (E + float(m3)))
            delta = np.clip(float(eta) * mu3_v, -0.75, 0.75)
            delta[~valid_voc] = 0.0
            e_sum = float(E[valid_voc].sum())
            if e_sum > 1e-9:
                delta[valid_voc] -= float(np.dot(E[valid_voc] / e_sum, delta[valid_voc]))
            return delta.astype(np.float32)

        rb_cands = [
            (12.0, 0.00),
            (12.0, 0.35),
            (12.0, 0.55),
            (12.0, 0.80),
            (24.0, 0.45),
            (24.0, 0.70),
            (6.0, 0.45),
        ]
        n_rb = len(rb_cands)
        # Precompute [K, n_rb, V] OOF residual biases (each fold k fitted strictly on repos with fold != k)
        delta_oof_kf = np.zeros((K, n_rb, V), dtype=np.float32)
        for fk in active_folds:
            tr_rmask = repo_fold_np != fk
            if not np.any(tr_rmask):
                continue
            for ci, (m3_c, eta_c) in enumerate(rb_cands):
                if eta_c > 0.0:
                    delta_oof_kf[fk, ci] = _fit_hier_delta(tr_rmask, m3_c, eta_c)
        delta_oof_gpu = torch.from_numpy(delta_oof_kf).to(device=device, dtype=torch.float32)

        fold_nll_rb = torch.zeros((n_rb, K), dtype=torch.float64, device=device)
        b_cal_row = b_cal.view(1, -1)
        for c0 in range(0, N_loc, 2048):
            c1 = min(N_loc, c0 + 2048)
            z_base = (h_loc[c0:c1] @ W_cal.t()).float().add_(b_cal_row)
            tc = tgt_loc[c0:c1]
            fc = fold_loc[c0:c1]
            for ci in range(n_rb):
                if ci == 0:
                    ce = F.cross_entropy(z_base, tc, reduction="none").to(torch.float64)
                else:
                    d_tok = delta_oof_gpu[fc, ci]
                    ce = F.cross_entropy(z_base + d_tok, tc, reduction="none").to(torch.float64)
                fold_nll_rb[ci].scatter_add_(0, fc, ce)
        del delta_oof_gpu
        if use_ddp and world > 1:
            dist.all_reduce(fold_nll_rb, op=dist.ReduceOp.SUM)
        fn_rb = fold_nll_rb.cpu().numpy()
        rb_base_bpb = float(fn_rb[0].sum() / (tot_bytes * ln2))

        # Nested leave-one-fold-out hyperparameter selection across active folds
        oof_rb_nll = 0.0
        wins_rb = 0
        for fk in active_folds:
            inner_scores = fn_rb.sum(axis=1) - fn_rb[:, fk]
            ci_k = int(np.argmin(inner_scores))
            oof_rb_nll += float(fn_rb[ci_k, fk])
            if fn_rb[ci_k, fk] < fn_rb[0, fk] - 1e-9:
                wins_rb += 1
        oof_rb_bpb = float(oof_rb_nll / (tot_bytes * ln2))
        if oof_rb_bpb < rb_base_bpb - 2e-5 and wins_rb >= req_fold_wins:
            best_rb_ci = int(np.argmin(fn_rb.sum(axis=1)))
            if best_rb_ci > 0:
                m3_win, eta_win = rb_cands[best_rb_ci]
                delta_full = _fit_hier_delta(np.ones(R, dtype=bool), m3_win, 0.90 * eta_win)
                b_cal = (b_cal + torch.from_numpy(delta_full).to(device=device, dtype=torch.float32)).contiguous()
                stage_b_accepted = True
                rb_cfg_win = {"m3": m3_win, "eta": round(0.90 * eta_win, 4), "oof_wins": f"{wins_rb}/{len(active_folds)}"}

    # --------- Stage C: 4-Fold OOF 1-Step Repo-Capped Predecessor `id_inv_tau[prev_id]` ---------
    oof_tau_bpb = float("nan")
    stage_c_accepted = False
    tau_cfg_win = None
    gamma_final = torch.ones(V, dtype=torch.float32, device=device)

    if enable_id_tau and len(active_folds) >= 3:
        G_ru = torch.zeros((R, V), dtype=torch.float32, device=device)
        V_ru = torch.zeros((R, V), dtype=torch.float32, device=device)
        C_ru = torch.zeros((R, V), dtype=torch.float32, device=device)
        ones_f32 = torch.ones((2048,), dtype=torch.float32, device=device)
        b_cal_row = b_cal.view(1, -1)
        for c0 in range(0, N_loc, 2048):
            c1 = min(N_loc, c0 + 2048)
            nb = c1 - c0
            lg = (h_loc[c0:c1] @ W_cal.t()).float().add_(b_cal_row)
            probs = F.softmax(lg, dim=-1)
            ez = (probs * lg).sum(dim=-1)
            ez2 = (probs * lg.square()).sum(dim=-1)
            var_z = (ez2 - ez.square()).clamp_min(0.0)
            zt = lg.gather(1, tgt_loc[c0:c1].unsqueeze(-1)).squeeze(-1)
            wc = w_loc[c0:c1]
            g_i = (ez - zt) * wc
            v_i = var_z * wc
            lin_prev = repo_loc[c0:c1] * V + prev_loc[c0:c1]
            G_ru.view(-1).scatter_add_(0, lin_prev, g_i)
            V_ru.view(-1).scatter_add_(0, lin_prev, v_i)
            C_ru.view(-1).scatter_add_(0, lin_prev, ones_f32[:nb])
        if use_ddp and world > 1:
            dist.all_reduce(G_ru, op=dist.ReduceOp.SUM)
            dist.all_reduce(V_ru, op=dist.ReduceOp.SUM)
            dist.all_reduce(C_ru, op=dist.ReduceOp.SUM)

        G_np = G_ru.cpu().numpy().astype(np.float64)
        V_np = V_ru.cpu().numpy().astype(np.float64)
        C_np = C_ru.cpu().numpy().astype(np.float64)
        del G_ru, V_ru, C_ru

        def _fit_prev_gamma(repo_mask_bool: np.ndarray, lam: float, step_s: float) -> np.ndarray:
            G_u = G_np[repo_mask_bool].sum(axis=0)
            V_u = V_np[repo_mask_bool].sum(axis=0)
            C_sub = C_np[repo_mask_bool]
            df_u = (C_sub > 0.5).sum(axis=0)
            s_u = np.minimum(C_sub, float(prev_cap)).sum(axis=0)
            gate_u = (df_u >= 2).astype(np.float64) * (s_u / (s_u + float(prev_cap)))
            gam = 1.0 - float(step_s) * gate_u * (G_u / (V_u + float(lam)))
            gam = np.clip(gam, 0.84, 1.18)
            for sid in special_ids:
                if 0 <= sid < V:
                    gam[sid] = 1.0
            return gam.astype(np.float32)

        tau_cands = [
            (40.0, 0.00),
            (25.0, 0.50),
            (25.0, 0.80),
            (60.0, 0.65),
            (120.0, 0.80),
        ]
        n_tc = len(tau_cands)
        gam_oof_kf = np.ones((K, n_tc, V), dtype=np.float32)
        for fk in active_folds:
            tr_rmask = repo_fold_np != fk
            if not np.any(tr_rmask):
                continue
            for ci, (lam_c, ss_c) in enumerate(tau_cands):
                if ss_c > 0.0:
                    gam_oof_kf[fk, ci] = _fit_prev_gamma(tr_rmask, lam_c, ss_c)
        gam_oof_gpu = torch.from_numpy(gam_oof_kf).to(device=device, dtype=torch.float32)

        fold_nll_tc = torch.zeros((n_tc, K), dtype=torch.float64, device=device)
        b_cal_row = b_cal.view(1, -1)
        for c0 in range(0, N_loc, 2048):
            c1 = min(N_loc, c0 + 2048)
            z_base = (h_loc[c0:c1] @ W_cal.t()).float().add_(b_cal_row)
            tc = tgt_loc[c0:c1]
            pc = prev_loc[c0:c1]
            fc = fold_loc[c0:c1]
            for ci in range(n_tc):
                if ci == 0:
                    ce = F.cross_entropy(z_base, tc, reduction="none").to(torch.float64)
                else:
                    g_scale = gam_oof_gpu[fc, ci, pc].unsqueeze(-1)
                    ce = F.cross_entropy(z_base * g_scale, tc, reduction="none").to(torch.float64)
                fold_nll_tc[ci].scatter_add_(0, fc, ce)
        del gam_oof_gpu
        if use_ddp and world > 1:
            dist.all_reduce(fold_nll_tc, op=dist.ReduceOp.SUM)
        fn_tc = fold_nll_tc.cpu().numpy()
        tc_base_bpb = float(fn_tc[0].sum() / (tot_bytes * ln2))

        oof_tc_nll = 0.0
        wins_tc = 0
        for fk in active_folds:
            inner_tc = fn_tc.sum(axis=1) - fn_tc[:, fk]
            ci_k = int(np.argmin(inner_tc))
            oof_tc_nll += float(fn_tc[ci_k, fk])
            if fn_tc[ci_k, fk] < fn_tc[0, fk] - 1e-9:
                wins_tc += 1
        oof_tau_bpb = float(oof_tc_nll / (tot_bytes * ln2))
        if oof_tau_bpb < tc_base_bpb - 2e-5 and wins_tc >= req_fold_wins:
            best_tc_ci = int(np.argmin(fn_tc.sum(axis=1)))
            if best_tc_ci > 0:
                lam_win, ss_win = tau_cands[best_tc_ci]
                gam_full = _fit_prev_gamma(np.ones(R, dtype=bool), lam_win, 0.90 * ss_win)
                gamma_final = torch.from_numpy(gam_full).to(device=device, dtype=torch.float32)
                stage_c_accepted = True
                tau_cfg_win = {"lam": lam_win, "step": round(0.90 * ss_win, 4), "oof_wins": f"{wins_tc}/{len(active_folds)}"}

    # Recenter `b_cal` to `logsumexp == 0` (exact softmax invariance; only executed when Stage C is inactive so gamma*b stays exact)
    if not stage_c_accepted and bool(b_cal.any().item()):
        lse_b = float(torch.logsumexp(b_cal.double(), dim=0).item())
        b_cal = (b_cal - lse_b).contiguous()

    # Compute exact post-calibration `val_sel` BPB from cached `h_loc` and broadcast exact scalars/vectors from rank 0
    alpha_t = torch.tensor([float(alpha_star)], dtype=torch.float32, device=device)
    if use_ddp and world > 1:
        dist.broadcast(alpha_t, src=0)
        dist.broadcast(b_cal, src=0)
        dist.broadcast(gamma_final, src=0)
    alpha_apply = float(alpha_t[0].item())

    model.lm_head.weight.mul_(alpha_apply)
    model.set_head_bias(b_cal)
    model.set_id_inv_tau(gamma_final if stage_c_accepted else None)
    model.mark_weights_dirty()

    post_nll_t = torch.zeros(1, dtype=torch.float64, device=device)
    W_fin = model.lm_head.weight.detach().to(dt_h).contiguous()
    b_fin_row = model.head_bias.detach().float().view(1, -1)
    use_gam = stage_c_accepted and bool(((gamma_final - 1.0).abs().max() > 1e-6).item())
    for c0 in range(0, N_loc, 2048):
        c1 = min(N_loc, c0 + 2048)
        lg = (h_loc[c0:c1] @ W_fin.t()).float().add_(b_fin_row)
        if use_gam:
            lg.mul_(gamma_final.index_select(0, prev_loc[c0:c1]).unsqueeze(-1))
        post_nll_t[0] += F.cross_entropy(lg, tgt_loc[c0:c1], reduction="sum").to(torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(post_nll_t, op=dist.ReduceOp.SUM)
    final_val_sel_bpb = float(post_nll_t[0].item() / (tot_bytes * ln2))

    if was_train:
        model.train()

    return {
        "active": (stage_a_mode != "identity") or stage_b_accepted or stage_c_accepted,
        "folds": int(K),
        "repos": int(R),
        "tokens": int(round(N_tot)),
        "stage_a_mode": stage_a_mode,
        "alpha_W": round(alpha_apply, 5),
        "beta_b": round(float(beta_star), 5),
        "oof_2d_bpb": round(oof_2d_bpb, 6),
        "oof_1d_bpb": round(oof_1d_bpb, 6),
        "stage_b_resbias": rb_cfg_win if stage_b_accepted else None,
        "oof_resbias_bpb": round(oof_rb_bpb, 6) if math.isfinite(oof_rb_bpb) else None,
        "stage_c_id_tau": tau_cfg_win if stage_c_accepted else None,
        "oof_id_tau_bpb": round(oof_tau_bpb, 6) if math.isfinite(oof_tau_bpb) else None,
        "base_val_sel_bpb": round(base_bpb, 6),
        "final_val_sel_bpb": round(final_val_sel_bpb, 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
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
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    repo_ids=None,
    repo_balance: bool = True,
):
    """Runtime-adaptive empirical `<tool_args>` (`cats in {6, 7}` ONLY, never `9=dup_resp`) log-marginal head bias
    normalized to exact `logsumexp(b) == 0.0`, strictly excluding holdout docs (`val_sel` + `unseen_val`).
    With `repo_balance=True`, weights each known-repo document by `1 / sqrt(max(1, repo_args_tokens[r]))` so large
    multi-hundred-trajectory training repos cannot dominate the unseen-repo static `<tool_args>` marginal prior."""
    n_docs = len(offs)
    use_rb = bool(repo_balance) and (repo_ids is not None) and (len(repo_ids) == n_docs)
    repo_w = None
    if use_rb:
        r_arr = np.asarray(repo_ids, dtype=np.int64)
        max_r = int(r_arr.max()) if n_docs > 0 else -1
        if max_r >= 0:
            r_mass = np.zeros(max_r + 1, dtype=np.float64)
            for d in range(rank, n_docs, max(1, world)):
                if d in holdout_set:
                    continue
                r_i = int(r_arr[d])
                if r_i < 0:
                    continue
                s0, s1 = int(offs[d, 0]), int(offs[d, 1])
                if s1 - s0 < 2:
                    continue
                dt = np.asarray(toks[s0:s1])
                dc = np.asarray(cats_mmap[s0:s1])
                tgt = dt[1:]
                cat = dc[1:]
                inp = dt[:-1]
                n_m = int(np.count_nonzero(((cat == 6) | (cat == 7)) & (inp != eos_id) & (tgt != eos_id)))
                if n_m > 0:
                    r_mass[r_i] += float(n_m)
            rm_t = torch.from_numpy(r_mass).to(device=device, dtype=torch.float64)
            if use_ddp and world > 1:
                dist.all_reduce(rm_t, op=dist.ReduceOp.SUM)
            rm_np = rm_t.cpu().numpy()
            repo_w = 1.0 / np.sqrt(np.maximum(1.0, rm_np))

    counts = np.zeros(V, dtype=np.float64)
    raw_tot_loc = 0
    for d in range(rank, n_docs, max(1, world)):
        if d in holdout_set:
            continue
        s0, s1 = int(offs[d, 0]), int(offs[d, 1])
        if s1 - s0 < 2:
            continue
        dt = np.asarray(toks[s0:s1])
        dc = np.asarray(cats_mmap[s0:s1])
        tgt = dt[1:]
        cat = dc[1:]
        inp = dt[:-1]
        m = ((cat == 6) | (cat == 7)) & (inp != eos_id) & (tgt != eos_id)
        if np.any(m):
            bc = np.bincount(tgt[m].astype(np.int64, copy=False), minlength=V)[:V]
            raw_tot_loc += int(bc.sum())
            w_d = 1.0
            if repo_w is not None:
                r_i = int(repo_ids[d])
                if 0 <= r_i < len(repo_w):
                    w_d = float(repo_w[r_i])
            counts += w_d * bc
    pack_t = torch.empty(V + 1, dtype=torch.float64, device=device)
    pack_t[:V].copy_(torch.from_numpy(counts))
    pack_t[V] = float(raw_tot_loc)
    if use_ddp and world > 1:
        dist.all_reduce(pack_t, op=dist.ReduceOp.SUM)
    cnt_t = pack_t[:V]
    raw_tot = int(round(float(pack_t[V].item())))
    tot = float(cnt_t.sum().item())
    if tot <= 0.0:
        return torch.zeros(V, dtype=torch.float32, device=device), 0
    scaled = cnt_t * ((float(mpt) * float(V)) / tot)
    b = torch.log(scaled + 1.0) - math.log((float(mpt) + 1.0) * float(V))
    return b.to(dtype=torch.float32), raw_tot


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
    train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
    src_toks, src_offs = DU.load_source_tokens(train_dir)
    n_src_docs = len(src_offs)
    meta_scanner = None
    if rank == 0:
        meta_scanner = DU.AsyncMetadataScanner(train_dir, expected_n=n_src_docs, timeout_s=args.meta_timeout_s)

    _data_abs = os.path.abspath(train_dir)
    src_tok_path = M.resolve_tokenizer_path(
        os.path.join(_data_abs, "tokenizer.json"),
        os.path.join(_data_abs, "tokenizer", "tokenizer.json"),
        os.path.join(os.path.dirname(_data_abs), "tokenizer", "tokenizer.json"),
    )
    src_dec = DU.SourceDecoder(src_tok_path)

    # ------------------------------------------------------------------ 2. Fit CopyTikTok (rank 0) & broadcast
    t_bpe0 = time.perf_counter()
    custom_tok_path = os.path.join(args.out, "custom_tok.json")

    def _fit_and_save_tok():
        _tok_extra_dir = ""
        if bool(args.extra_enable):
            _cand_ex = args.extra_dir if args.extra_dir else os.path.join(train_dir, "extra")
            if _cand_ex and os.path.isdir(_cand_ex):
                _tok_extra_dir = _cand_ex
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
            strip_system_body_bpe=bool(args.sys_macro_strip_bpe),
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
    if rank == 0 and tmp_dir and "nanotb_retok_" in os.path.basename(tmp_dir):
        atexit.register(shutil.rmtree, tmp_dir, True)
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
        modal_lang_b = b""
        target_nonmodal_share = 0.0
        res1_nonhold_idxs = []
        if meta is not None:
            res_arr0, repos_arr, _ = meta[:3]
            langs_arr0 = meta[3] if len(meta) >= 5 else [""] * len(res_arr0)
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
            res1_nonhold_idxs = [
                int(i) for i in range(len(offs))
                if (i not in holdout_set) and int(res_arr0[i]) == 1
            ]
            lang_tok_cnt = {}
            for i in res1_nonhold_idxs:
                lg = str(langs_arr0[i]).strip().lower()
                if lg:
                    lang_tok_cnt[lg] = lang_tok_cnt.get(lg, 0) + int(lens[i])
            tot_lg_toks = sum(lang_tok_cnt.values())
            if tot_lg_toks > 0:
                modal_lg = max(lang_tok_cnt.items(), key=lambda kv: kv[1])[0]
                modal_lang_b = modal_lg.encode("utf-8", "ignore")
                target_nonmodal_share = float(tot_lg_toks - lang_tok_cnt[modal_lg]) / float(tot_lg_toks)
        else:
            res1_nonhold_idxs = [int(i) for i in range(len(offs)) if i not in holdout_set]

        if meta is not None:
            _, repos_arr_vs, _ = meta[:3]
            val_sel_repo_keys = [
                (str(repos_arr_vs[i]).strip() if str(repos_arr_vs[i]).strip() else f"ph_{int(prompt_hashes[i]):016x}")
                for i in val_sel_idx
            ]
        else:
            val_sel_repo_keys = [f"ph_{int(prompt_hashes[i]):016x}" for i in val_sel_idx]

        print(
            f"[plan] val_sel={len(val_sel_idx)} unseen_val={len(unseen_val_idx)} seen_train={len(seen_train_idx)} "
            f"holdout_repo_overlap={repo_overlap} nonmodal_share={target_nonmodal_share:.3f}",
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
            val_sel_idx, val_sel_repo_keys, unseen_val_idx, seen_train_idx, holdout_set,
            p_inc_main, repo_ids_main, plan_main_stats,
            p_inc_cool, repo_ids_cool, plan_cool_stats,
            repo_overlap,
            hold_repos_b, train_res1_repos_b, train_all_repos_b,
            modal_lang_b, target_nonmodal_share, np.asarray(res1_nonhold_idxs, dtype=np.int32),
        )

    (
        sess_hashes, shard_of, eff_shards,
        val_sel_idx, val_sel_repo_keys, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, plan_main_stats,
        p_inc_cool, repo_ids_cool, plan_cool_stats,
        repo_overlap,
        hold_repos_b, train_res1_repos_b, train_all_repos_b,
        modal_lang_b, target_nonmodal_share, res1_nonhold_arr,
    ) = _rank0_call_and_bcast(_build_split_plan, rank, use_ddp, label="build_split_plan")

    arg_blk_cs = None
    if max(int(args.main_argdense_k), int(args.cool_argdense_k)) >= 2:
        t_acs0 = time.perf_counter()
        arg_blk_cs = DU.build_arg_block_cumsum(cats_mmap, block=256)
        if rank == 0:
            print(
                f"[argdense] block-256 cumsum built in {time.perf_counter() - t_acs0:.2f}s "
                f"(total_args={int(arg_blk_cs[-1]):,}, main_k={args.main_argdense_k}, cool_k={args.cool_argdense_k})",
                flush=True,
            )

    if bool(args.extra_enable):
        extra_dir = args.extra_dir if args.extra_dir else os.path.join(train_dir, "extra")
        if extra_dir and os.path.isdir(extra_dir):
            # Parallel 8-rank user-turn fingerprint extraction on non-holdout primary res==1 docs (`<0.15s`)
            loc_pfps = []
            pb_tbl = getattr(ctok, "pb", None)
            for idx_pos in range(rank, len(res1_nonhold_arr), max(1, world)):
                d_idx = int(res1_nonhold_arr[idx_pos])
                slo_d, shi_d = int(offs[d_idx, 0]), int(offs[d_idx, 1])
                if shi_d <= slo_d + 2:
                    continue
                sub_d = np.asarray(toks[slo_d : min(shi_d, slo_d + 2048)])
                if eot_id >= 0:
                    eots = np.flatnonzero(sub_d == eot_id)
                    u_lo = max(0, int(eots[0]) - 2) if len(eots) >= 1 else 0
                    u_hi = min(len(sub_d), (int(eots[1]) + 1) if len(eots) >= 2 else (u_lo + 512))
                else:
                    u_lo, u_hi = 0, min(len(sub_d), 1024)
                if u_hi <= u_lo:
                    continue
                if pb_tbl is not None:
                    txt_u = b"".join(pb_tbl[int(t)] for t in sub_d[u_lo:u_hi]).decode("utf-8", "ignore")
                else:
                    txt_u = ctok.decode(sub_d[u_lo:u_hi].tolist())
                fp_u = EE.compute_user_prompt_fp(txt_u)
                if fp_u != 0:
                    loc_pfps.append(int(fp_u))
            loc_pfp_arr = np.asarray(loc_pfps, dtype=np.uint64)
            if use_ddp and world > 1:
                gathered_pfps = [None] * world
                dist.all_gather_object(gathered_pfps, loc_pfp_arr)
                prim_res1_prompt_fps = set(int(x) for g in gathered_pfps if g is not None for x in g.tolist())
            else:
                prim_res1_prompt_fps = set(int(x) for x in loc_pfp_arr.tolist())

            def _profile_primary_and_holdout():
                prof = EE.profile_primary_corpus(
                    toks, offs, ctok, excl_set=holdout_set, max_docs=96, seed=args.seed
                )
                prof.modal_lang = modal_lang_b
                prof.target_nonmodal_share = float(target_nonmodal_share)
                hold_fps = set()
                for h_i in sorted(holdout_set):
                    slo_h, shi_h = int(offs[int(h_i), 0]), int(offs[int(h_i), 1])
                    hi_h = min(shi_h, slo_h + 4096)
                    if hi_h > slo_h + 2:
                        fp_h = EE.compute_user_prompt_fp(ctok.decode(toks[slo_h:hi_h].tolist()))
                        if fp_h != 0:
                            hold_fps.add(int(fp_h))
                hold_canon = {EE.canon_repo_key(r.decode("utf-8", "ignore")) for r in hold_repos_b if r}
                hold_canon.discard("")
                prim_canon = {EE.canon_repo_key(r.decode("utf-8", "ignore")) for r in train_all_repos_b if r}
                prim_canon.discard("")
                return prof, hold_fps, hold_canon, prim_canon

            prim_prof, hold_prompt_fps, hold_canon_repos, prim_canon_repos = _rank0_call_and_bcast(
                _profile_primary_and_holdout, rank, use_ddp, label="profile_primary_corpus"
            )
            ust_specs, disc_info = EE.discover_extra_subsets_ddp(
                train_dir,
                prim_prof,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                probe_lines=int(args.extra_probe_lines),
                extra_dir=extra_dir,
            )
            cool_p_eff = max(float(args.extra_cool_p), float(args.extra_cool_p_a))
            if ust_specs and (float(args.extra_p) > 0.0 or cool_p_eff > 0.0):
                extra_eng = EE.ExtraStreamEngine(
                    specs=ust_specs,
                    prof=prim_prof,
                    ctok=ctok,
                    tagger=tagger,
                    holdout_canon_repos=hold_canon_repos,
                    holdout_prompt_fps=hold_prompt_fps,
                    primary_canon_repos=prim_canon_repos,
                    rank=rank,
                    world=world,
                    seed=args.seed,
                    max_reservoir_docs=int(args.extra_max_reservoir_docs),
                    overlap_keep_prob=float(args.extra_overlap_keep_prob),
                    ctx_warmup=int(args.ctx_warmup),
                    primary_res1_prompt_fps=prim_res1_prompt_fps,
                    allow_think_wrap=bool(args.extra_allow_think_wrap),
                    antiloop_k=int(args.extra_antiloop_k),
                    lang_rebalance=bool(args.extra_lang_rebalance),
                    extra_argdense_k=int(args.extra_argdense_k),
                    prop_prefix=float(args.extra_prop_prefix),
                )
                extra_mgr = EE.USTExtraCurriculumAdapter(
                    engine=extra_eng,
                    p_plateau=float(args.extra_p),
                    mid_start=float(args.extra_mid_start),
                    cool_start=float(args.extra_cool_start),
                    cool_p=cool_p_eff,
                    extra_role_gate=bool(args.extra_role_gate),
                    rank=rank,
                    seed=args.seed,
                    min_pass=float(args.extra_min_pass),
                    ramp_passes=float(args.extra_ramp_passes),
                    p_max=float(args.extra_p_max),
                )
                extra_mgr.start()
                if rank == 0:
                    sub_summ = [f"{sp.name}:{sp.family}(w={sp.sampling_weight:.2f})" for sp in ust_specs]
                    print(
                        f"[extra:UST-13] started §1.2 universal schema transduction from {extra_dir} | "
                        f"kept={len(ust_specs)} ({disc_info.get('probe_s', 0.0):.2f}s) p={args.extra_p:.2f} "
                        f"min_pass={args.extra_min_pass:.2f} mid={args.extra_mid_start:.2f} cool={args.extra_cool_start:.2f} "
                        f"prim_pfps={len(prim_res1_prompt_fps):,} | subsets={sub_summ}",
                        flush=True,
                    )
            else:
                extra_mgr = None
                if rank == 0:
                    print(f"[extra:UST-13] 0 eligible subsets under {extra_dir} ({disc_info}); primary split only", flush=True)
        else:
            extra_mgr = None
            if rank == 0:
                print(f"[extra:UST-13] extra_dir absent ({extra_dir}); clean no-op on primary split only", flush=True)

    val_sel_docs = build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    unseen_val_docs = build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)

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
        "d_rel": int(args.d_rel),
        "rel_extent": int(args.rel_extent),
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
        "loop_start": min(int(args.loop_start), int(args.layers)),
        "loop_end": min(int(args.loop_end), int(args.layers)),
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
        "use_q_canon": bool(args.use_q_canon),
        "use_mlp_canon": bool(args.use_mlp_canon),
        "use_canond_swiglu": bool(args.use_canond_swiglu),
        "mlp_x0_scale": float(args.mlp_x0_scale),
        "mlp_x0_learnable": bool(args.mlp_x0_learnable),
        "use_holo_dual": bool(args.use_holo_dual),
        "holo_decays": [float(x) for x in str(args.holo_decays).split(",") if x.strip()],
        "ar_reset_boundary": bool(args.ar_reset_boundary),
        "use_boundary_msar12": bool(args.use_boundary_msar12),
        "learnable_head_bias": bool(args.use_args_head_bias and args.learnable_head_bias),
        "use_hydra_mem": bool(args.use_hydra_mem),
        "hydra_ngram_ns": [int(x) for x in str(args.hydra_ngram_ns).split(",") if x.strip()],
        "hydra_table_sizes": [int(x) for x in str(args.hydra_table_sizes).split(",") if x.strip()],
        "hydra_embed_dim": int(args.hydra_embed_dim),
        "hydra_canon_ids": bool(args.hydra_canon_ids),
        "use_split_band_attn": bool(args.use_split_band_attn),
        "fourier_rel_near": int(args.fourier_rel_near),
        "fourier_rel_freqs": int(args.fourier_rel_freqs),
        "use_blexmixv": bool(args.use_blexmixv),
        "blex_every": int(args.blex_every),
        "blex_gate_dim": int(args.blex_gate_dim),
        "blex_gate_bias": float(args.blex_gate_bias),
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
            model.set_surface_owners(emb_surf_owners, head_surf_owners)
            if rank == 0:
                ratios = [float(is_owner_np[c].mean()) for c in range(4)]
                print(
                    f"[dual_surface] in={use_in_surf} head={use_head_surf} "
                    f"unique_owner_frac=[priv={ratios[0]:.3f}, canon={ratios[1]:.3f}, pre3={ratios[2]:.3f}, suf3={ratios[3]:.3f}]",
                    flush=True,
                )
        if bool(args.use_hydra_mem) and bool(args.hydra_canon_ids):
            model.set_hydra_id_map(owners_t[1])

    use_args_head_bias = bool(args.use_args_head_bias)
    head_bias_arg = None
    if use_args_head_bias:
        t_hb0 = time.perf_counter()
        args_bias_t, n_args_hb = compute_train_args_lse0_bias(
            toks, cats_mmap, offs, holdout_set, V, eos_id, float(args.args_bias_mpt),
            rank, world, use_ddp, device,
            repo_ids=repo_ids_main,
            repo_balance=bool(args.args_bias_repo_balance),
        )
        model.set_head_bias(args_bias_t)
        head_bias_arg = model.head_bias
        if rank == 0:
            lse_chk = float(torch.logsumexp(args_bias_t.double(), dim=0).item())
            print(
                f"[head_bias] args-only lse0 (cats 6|7, non-holdout, repo_bal={bool(args.args_bias_repo_balance)}) "
                f"tokens={n_args_hb:,} mpt={args.args_bias_mpt:.1f} "
                f"range=[{float(args_bias_t.min()):.2f}, {float(args_bias_t.max()):.2f}] "
                f"lse={lse_chk:+.2e} ({time.perf_counter() - t_hb0:.2f}s)",
                flush=True,
            )

    pcounts = model.param_counts()
    n_params = int(pcounts["total_params"])
    layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
    if rank == 0:
        full_idxs = [i for i, blk in enumerate(model.layers) if not blk.is_sliding]
        blex_idxs = [i for i, blk in enumerate(model.layers) if blk.has_blex]
        print(
            f"[model] Pure-Static Inkling2Mini {args.layers}L(loop={args.loop_start}..{args.loop_end}x{args.loop_num_passes}) "
            f"x {args.hidden}D (inter={args.inter}) V={V} total={n_params / 1e6:.2f}M "
            f"non_emb={pcounts['non_embed_params'] / 1e6:.2f}M logical={pcounts['logical_non_embed_activations'] / 1e6:.2f}M "
            f"full_layers={full_idxs} blex_layers={blex_idxs} blk_sz={args.n_layers_per_attn_res_block} "
            f"indep_head={bool(args.indep_head)} emb_sqrtD={bool(args.emb_sqrtD)} "
            f"subscale={bool(args.sublayer_scale)}({args.attn_scale_init:.1f},{args.mlp_scale_init:.1f}) "
            f"holo_dual={bool(args.use_holo_dual)}({args.holo_decays},ar_rst={bool(args.ar_reset_boundary)}) "
            f"mlp_canon={bool(args.use_mlp_canon)}(fused={bool(args.use_canond_swiglu)},x0={args.mlp_x0_scale:.2f}) "
            f"smear={bool(args.use_smear)} blexmixv={bool(args.use_blexmixv)} q_canon={bool(args.use_q_canon)} "
            f"msar12={bool(args.use_boundary_msar12)} split_band={bool(args.use_split_band_attn)} "
            f"args_bias={use_args_head_bias}(learn={bool(args.learnable_head_bias)})",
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
            arg_blk_cs=arg_blk_cs,
            argdense_k=int(args.main_argdense_k),
        )

    def pack_cool(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shard_of, eff_shards, resampler_cool, sess_hashes,
            one_win_per_sess=bool(args.cool_one_win),
            ctx_warmup=args.ctx_warmup,
            epoch=ep,
            layer_windows=layer_windows,
            window_jitter=False,
            arg_blk_cs=arg_blk_cs,
            argdense_k=int(args.cool_argdense_k),
        )

    base_B = max(world, int(args.batch))
    base_T = int(args.seq_len)
    s3_gacc = max(1, int(args.stage3_grad_accum)) if bool(args.stage3_double) else 1
    if bool(args.prog_3stage) and base_T >= 256:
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
        cool_p_any = max(float(args.extra_cool_p), float(args.extra_cool_p_a))
        use_extra = extra_mgr if (extra_mgr is not None and (not cool or cool_p_any > 0.0)) else None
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
    raw_doc_lens = np.maximum(0, offs[:, 1] - offs[:, 0])
    eff_doc_lens_main = np.minimum(raw_doc_lens, base_T) if bool(args.main_one_win) else raw_doc_lens
    est_toks_per_ep_main = max(
        1,
        int(round(float(np.sum(p_inc_main.astype(np.float64) * eff_doc_lens_main)))),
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
                hb_det = head_bias_arg.detach() if head_bias_arg is not None else None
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
                        inv_micro, False, False, hb_det,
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
                        inv_micro, False, False, hb_det,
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
                max(30.0, raw_budget_s - wall_so_far - post_res),
                max(30.0, float(args.target_train_wall) - wall_so_far - post_res),
            )
        else:
            budget_s = max(30.0, float(args.target_train_wall) - wall_so_far - post_res)
    else:
        budget_s = max(30.0, (raw_budget_s if (math.isfinite(raw_budget_s) and raw_budget_s > 0.0) else 3600.0) - post_res)

    if rank == 0:
        print(
            f"[clock] setup={time.perf_counter() - t_setup0:.1f}s raw_budget={raw_budget_s:.1f}s "
            f"target_wall={args.target_train_wall:.1f}s post_reserve={post_res:.1f}s train_budget={budget_s:.1f}s "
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
    sync_tr_toks = 0.0
    stage_start_sync_tr_toks = 0.0
    elapsed_s = 0.0
    avg_dt = 0.35 if int(args.loop_num_passes) <= 1 else 0.45
    ctrl_t = torch.zeros(3, dtype=torch.float64, device=device)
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
            est_tot = elapsed_s + 0.5 * avg_dt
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
        proj_steps = float(args.max_steps) if args.max_steps > 0 else (budget_s / max(0.20, avg_dt))
        proj_passes = (proj_steps * float(base_B * base_T)) / float(est_toks_per_ep_main)
        if extra_mgr is not None:
            if in_cool_phase and max(float(args.extra_cool_p), float(args.extra_cool_p_a)) <= 0.0:
                cool_pure_train_tokens += cur_B * cur_T * cur_grad_accum
            pass_est = sync_tr_toks / float(est_toks_per_ep_main)
            extra_mgr.set_progress(t_frac_sched, pass_est, proj_passes)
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
            pema_orig = float(args.extra_cool_start) if (extra_mgr is not None and args.pema_start >= args.extra_cool_start) else 0.0
            pema2_orig = float(args.extra_cool_start) if (extra_mgr is not None and args.pema2_start >= args.extra_cool_start) else 0.0
            if t_frac_sched >= float(args.pema_start):
                opt.update_pema(t_frac_sched, gamma=float(args.pema_gamma), bank="pema", t_origin=pema_orig)
            if t_frac_sched >= float(args.pema2_start):
                opt.update_pema(t_frac_sched, gamma=float(args.pema2_gamma), bank="pema2", t_origin=pema2_orig)
            if t_frac_sched >= float(args.pema3_start):
                opt.update_pema(
                    t_frac_sched,
                    gamma=float(args.pema3_gamma),
                    bank="pema3",
                    t_origin=float(args.pema3_start),
                )

        go = clock.stop()

        if rank == 0:
            if args.target_train_wall > 0.0 and args.max_steps == 0:
                now_el = max(float(clock.total()), float(time.perf_counter() - t_loop0))
            else:
                now_el = float(clock.total())
            if args.max_steps > 0:
                stop_r0 = step >= args.max_steps
            else:
                wall_hit = (args.target_train_wall > 0.0) and (
                    (time.perf_counter() - t_wall0) >= max(30.0, args.target_train_wall - post_res)
                )
                stop_r0 = (not go) or (now_el >= budget_s) or wall_hit
            r0_tr_toks = (
                float(extra_mgr.toks_train * world + cool_pure_train_tokens)
                if extra_mgr is not None
                else float(total_tokens)
            )
            ctrl_t[0] = 1.0 if stop_r0 else 0.0
            ctrl_t[1] = now_el
            ctrl_t[2] = r0_tr_toks
        if use_ddp and world > 1:
            dist.broadcast(ctrl_t, src=0)
        stop_v, new_el, sync_tr_toks = ctrl_t.tolist()
        dt_step = float(new_el) - elapsed_s
        if dt_step > 0.0:
            avg_dt = 0.85 * avg_dt + 0.15 * dt_step
        elapsed_s = float(new_el)
        stop_flag = stop_v >= 0.5
        if extra_mgr is not None:
            pass_est = sync_tr_toks / float(est_toks_per_ep_main)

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

        if (not stop_flag) and ((want_stage != cur_stage) or (want_cool != in_cool_phase)):
            if extra_mgr is not None:
                prim_micro_steps = max(
                    0,
                    int(round(max(0.0, float(sync_tr_toks) - float(stage_start_sync_tr_toks)) / float(max(1, cur_B * cur_T)))),
                )
            else:
                prim_micro_steps = stage_steps * cur_grad_accum
            ep_cur, frac_cur = loader.cursor_state(prim_micro_steps)
            loader.stop()
            cur_stage = want_stage
            in_cool_phase = want_cool
            cur_T, cur_B, cur_grad_accum, cur_batch_mult = stages[cur_stage]
            stage_steps = 0
            stage_start_sync_tr_toks = float(sync_tr_toks)
            loader = make_loader(
                cur_T, cur_B, cool=in_cool_phase,
                start_ep=0 if in_cool_phase else ep_cur,
                start_frac=0.0 if in_cool_phase else frac_cur,
            )
            if rank == 0:
                print(
                    f"[curr] step={step} tf={t_frac_now:.3f} stage={cur_stage} cool={in_cool_phase} "
                    f"B={cur_B}x{cur_grad_accum} T={cur_T} ep={ep_cur} frac={frac_cur:.3f} "
                    f"ckpt={fast_32k_mode if (cur_B * cur_T // max(1, world)) <= 32768 else stage3_64k_mode} "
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
                ex_frac = float(es.get("extra_bin_frac", 0.0))
                extra_tag = f" mix={1.0 - ex_frac:.2f}/{ex_frac:.2f}(res={es.get('reservoir', 0)}/{es.get('accepted_docs', 0)})"
            print(
                f"[step {step:5d}] tf={t_frac_now:.3f} B={cur_B}x{cur_grad_accum} T={cur_T} cool={int(in_cool_phase)} "
                f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} "
                f"lr={lr_cur:.5f} tr_pass={pass_est:.2f}{extra_tag} tok/s={tps / 1e6:.2f}M dt={avg_dt:.3f}s wall={elapsed_s:.1f}s",
                flush=True,
            )

        if stop_flag:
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

    # Fold DualSurface bit-exactly and recenter `head_bias` to `lse=0` before OOF static readout calibration
    model.fold_surface_weights_()
    if model.head_bias is not None and bool(model.head_bias.any().item()):
        with torch.no_grad():
            lse_hb = float(torch.logsumexp(model.head_bias.detach().double(), dim=0).item())
            model.head_bias.sub_(lse_hb)

    pre_cal_unseen = {}
    if len(unseen_val_docs) > 0 and len(val_sel_docs) > 0 and bool(args.oof_cal):
        pre_cal_unseen = eval_static_docs_bpb(
            model, unseen_val_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
        )

    best_tau = 1.0
    temp_cal_val_bpb = float("nan")
    temp_cal_base_bpb = float("nan")
    oof_cal_stats = {"active": False}
    if len(val_sel_docs) > 0:
        if bool(args.oof_cal):
            oof_cal_stats = fit_oof_readout_val_sel(
                model=model,
                doc_slices=val_sel_docs,
                doc_repo_keys=val_sel_repo_keys,
                pb_lens_gpu=pb_lens_gpu,
                canon_lut_np=tagger.canon_lut,
                seq_len=args.seq_len,
                eos_id=eos_id,
                bos_id=bos_id,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                n_folds=int(args.oof_folds),
                enable_resbias=bool(args.oof_resbias),
                enable_id_tau=bool(args.oof_id_tau),
                repo_cap=float(args.oof_repo_cap),
                prev_cap=float(args.oof_prev_cap),
            )
            alpha_w = float(oof_cal_stats.get("alpha_W", 1.0))
            best_tau = round(1.0 / max(1e-6, alpha_w), 5)
            temp_cal_base_bpb = float(oof_cal_stats.get("base_val_sel_bpb") or float("nan"))
            temp_cal_val_bpb = float(oof_cal_stats.get("final_val_sel_bpb") or float("nan"))
            if rank == 0:
                print(
                    f"[oof_cal] active={oof_cal_stats.get('active')} mode={oof_cal_stats.get('stage_a_mode', oof_cal_stats.get('mode', 'off'))} "
                    f"aW={oof_cal_stats.get('alpha_W', 1.0):.4f} bb={oof_cal_stats.get('beta_b', 1.0):.4f} "
                    f"resbias={oof_cal_stats.get('stage_b_resbias')} id_tau={oof_cal_stats.get('stage_c_id_tau')} | "
                    f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                    f"({temp_cal_val_bpb - temp_cal_base_bpb:+.5f}, {oof_cal_stats.get('elapsed_s', 0.0):.2f}s)",
                    flush=True,
                )
        else:
            best_tau, temp_cal_val_bpb, temp_cal_base_bpb = calibrate_static_temp_val_sel(
                model, val_sel_docs, pb_lens_gpu, args.seq_len, eos_id, device, rank, world, use_ddp
            )
            if best_tau != 1.0:
                with torch.no_grad():
                    model.lm_head.weight.mul_(1.0 / best_tau)
                    if model.head_bias is not None and bool(model.head_bias.any().item()):
                        model.head_bias.mul_(1.0 / best_tau)
            if rank == 0:
                print(
                    f"[temp_cal] tau*={best_tau:.3f} folded into lm_head.weight | "
                    f"val_sel={temp_cal_base_bpb:.5f} -> {temp_cal_val_bpb:.5f} "
                    f"(delta={temp_cal_val_bpb - temp_cal_base_bpb:+.5f})",
                    flush=True,
                )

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
            pre_tag = ""
            if pre_cal_unseen and math.isfinite(pre_cal_unseen.get("args_bpb", float("nan"))):
                duv = final_unseen["args_bpb"] - pre_cal_unseen["args_bpb"]
                pre_tag = f" [unseen_cal_delta={duv:+.5f} from {pre_cal_unseen['args_bpb']:.5f}]"
            print(
                f"[final_gap] winner={best_name} tau_eq={best_tau:.4f} | seen={final_seen['args_bpb']:.5f} "
                f"unseen={final_unseen['args_bpb']:.5f} gap={final_gap:+.5f}{pre_tag} "
                f"(unseen_synth={final_unseen['synth_bpb']:.5f} unseen_copy={final_unseen['copy_bpb']:.5f})",
                flush=True,
            )
    if swa_clocked:
        clock.stop()

    # ------------------------------------------------------------------ 10. Save Pure-Static Checkpoint
    if use_ddp:
        dist.barrier()

    def _save_final_ckpt():
        if step <= 0:
            raise RuntimeError(f"Refusing to save untrained checkpoint (steps={step})!")
        t_tot = float(clock.total())
        cfg_out = {
            "model": model_cfg,
            "pure_static": True,
            "dual_surface_folded": bool(use_in_surf or use_head_surf),
            "winner_swa": best_name,
            "static_temp_folded": float(best_tau),
            "oof_cal": oof_cal_stats,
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
            "static_temp_folded": float(best_tau),
            "oof_cal": oof_cal_stats,
            "val_sel_results": swa_results,
            "pre_cal_unseen": pre_cal_unseen,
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

    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and "nanotb_retok_" in os.path.basename(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
