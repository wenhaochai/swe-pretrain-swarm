"""Group B `[B][140m/6h]` Pure-Static Cross-Family Ensemble (`Inkling 2 Mini + MHGAU`, `sr-35/exp17`).

Strictly pure-static causal LM (`test_time_adaptation=false`, zero external cache/TTA modules).
Strictly from scratch on `--data` (`/data/train` + `/data/train/extra`), strictly causal & stateless.
Satisfies the 02:45 UTC Inkling-Only Mandate ("or an Inkling ensemble member") while combining
cross-family `Inkling 2 Mini` (DCT-FA3 + AttnRes-v2 + HydraLexicalMemory(src0)) and `MHGAU`
(U-Net skips + CTW-IsoCopy + Holo + LexMix-V) under one shared `CopyTikTok` + 0-repo-overlap setup
and exact 2-fold repo-disjoint OOF probability-mixture + post-blend static `EB_resbias` / `ID_temp`.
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
import json
import math
import shutil
import sys
import warnings

import numpy as np
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import data_utils as DU
import ensemble_cal as EC
import extra_bash_norm as EBN
import inkling_model as IM
import member_trainer as MT

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def _member_presets(mode: str):
    if mode == "k2_fast":
        return [
            {
                "subdir": "m0_inkling", "arch": "inkling", "wall_frac": 0.50, "seed_delta": 42,
                "layers": 16, "hidden": 1024, "mlp_dim": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
                "attn_res_block": 4, "loop_start": 4, "loop_end": 12, "loop_passes": 1,
                "full_attn_period": 4, "full_attn_offset": 3, "use_fourier": True, "use_hydra_mem": True,
                "checkpoint_loop": False, "lr_mult": 1.00,
                "extra_p_max": 0.48, "extra_anneal_start": 0.58, "extra_anneal_end": 0.78,
                "prop_alpha": 0.15, "wsd_decay": 0.78, "decay_shape": "linear", "cool_res1_dup_rel": 0.85,
            },
            {
                "subdir": "m1_mhgau", "arch": "mhgau", "wall_frac": 0.50, "seed_delta": 137,
                "layers": 24, "hidden": 1024, "mlp_dim": 2048, "heads": 16, "kv_heads": 16,
                "gate_groups": 2, "head_dim": 64, "rope_dim": 32,
                "window_schedule": [1024, 2048, 4096, 2048, 8192, -1], "lr_mult": 0.85,
                "extra_p_max": 0.54, "extra_anneal_start": 0.54, "extra_anneal_end": 0.74,
                "prop_alpha": 0.20, "wsd_decay": 0.78, "decay_shape": "1-sqrt", "cool_res1_dup_rel": 0.88,
            },
        ]
    if mode == "k3_6h":
        return [
            {
                "subdir": "m0_inkling", "arch": "inkling", "wall_frac": 0.34, "seed_delta": 42,
                "layers": 16, "hidden": 1024, "mlp_dim": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
                "attn_res_block": 4, "loop_start": 4, "loop_end": 12, "loop_passes": 1,
                "full_attn_period": 4, "full_attn_offset": 3, "use_fourier": True, "use_hydra_mem": True,
                "checkpoint_loop": False, "lr_mult": 1.00,
                "extra_p_max": 0.48, "extra_anneal_start": 0.58, "extra_anneal_end": 0.78,
                "prop_alpha": 0.15, "wsd_decay": 0.78, "decay_shape": "linear", "cool_res1_dup_rel": 0.85,
            },
            {
                "subdir": "m1_mhgau_deep", "arch": "mhgau", "wall_frac": 0.33, "seed_delta": 137,
                "layers": 24, "hidden": 1024, "mlp_dim": 2048, "heads": 16, "kv_heads": 16,
                "gate_groups": 2, "head_dim": 64, "rope_dim": 32,
                "window_schedule": [1024, 2048, 4096, 2048, 8192, -1], "lr_mult": 0.85,
                "extra_p_max": 0.54, "extra_anneal_start": 0.54, "extra_anneal_end": 0.74,
                "prop_alpha": 0.20, "wsd_decay": 0.78, "decay_shape": "1-sqrt", "cool_res1_dup_rel": 0.88,
            },
            {
                "subdir": "m2_mhgau_wide", "arch": "mhgau", "wall_frac": 0.33, "seed_delta": 314,
                "layers": 16, "hidden": 1280, "mlp_dim": 2560, "heads": 20, "kv_heads": 20,
                "gate_groups": 2, "head_dim": 64, "rope_dim": 32,
                "window_schedule": [1024, 2048, 4096, 2048, 8192, -1], "lr_mult": 0.85,
                "extra_p_max": 0.42, "extra_anneal_start": 0.62, "extra_anneal_end": 0.82,
                "prop_alpha": 0.10, "wsd_decay": 0.76, "decay_shape": "linear", "cool_res1_dup_rel": 0.80,
            },
        ]
    if mode == "smoke_k2":
        return [
            {
                "subdir": "m0_inkling", "arch": "inkling", "wall_frac": 0.50, "seed_delta": 11,
                "layers": 4, "hidden": 128, "mlp_dim": 256, "heads": 4, "kv_heads": 2, "head_dim": 32,
                "d_rel": 8, "rel_extent": 64, "sliding_window": 64, "attn_res_block": 2,
                "loop_start": 2, "loop_end": 4, "loop_passes": 1, "loop_gate_rank": 16,
                "full_attn_period": 2, "full_attn_offset": 1, "use_fourier": False, "use_hydra_mem": True,
                "hydra_rows": 256, "hydra_head_dim": 32, "hydra_heads": 2, "checkpoint_loop": False, "lr_mult": 1.0,
                "extra_p_max": 0.0, "extra_anneal_start": 0.5, "extra_anneal_end": 0.7,
                "prop_alpha": 0.15, "wsd_decay": 0.78, "decay_shape": "linear", "cool_res1_dup_rel": 0.85,
            },
            {
                "subdir": "m1_mhgau", "arch": "mhgau", "wall_frac": 0.50, "seed_delta": 29,
                "layers": 4, "hidden": 128, "mlp_dim": 256, "heads": 4, "kv_heads": 4,
                "gate_groups": 2, "head_dim": 32, "rope_dim": 16,
                "window_schedule": [64, 128, -1], "lr_mult": 0.85,
                "extra_p_max": 0.0, "extra_anneal_start": 0.5, "extra_anneal_end": 0.7,
                "prop_alpha": 0.20, "wsd_decay": 0.78, "decay_shape": "1-sqrt", "cool_res1_dup_rel": 0.85,
            },
        ]
    raise ValueError(f"Unknown --ensemble_mode: {mode}")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ensemble_mode", type=str, default="k2_fast", choices=["k2_fast", "k3_6h", "smoke_k2"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--no_ckpt_max_gib", type=float, default=66.0)
    # Head marginal prior & post-blend static calibration
    ap.add_argument("--head_marginal", type=str, default="args_only", choices=["none", "loss_weighted", "args_only", "mix"])
    ap.add_argument("--head_marginal_alpha", type=float, default=0.85)
    ap.add_argument("--head_marginal_eps", type=float, default=0.1111111111111111)
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    ap.add_argument("--head_marginal_repo_bal", type=int, default=1)
    ap.add_argument("--eb_resbias_cal", type=int, default=1)
    ap.add_argument("--id_temp_cal", type=int, default=1)
    # Optimizer & WSD schedule defaults
    ap.add_argument("--prog_3stage", type=int, default=1)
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
    # Group B: Zero-Hardcoding Extra Data + DualSurface + Anti-Memorization Curriculum
    ap.add_argument("--extra_families", type=str, default="all",
                    choices=["none", "native", "native+bash", "native+bash_raw", "bash_only", "all"])
    ap.add_argument("--extra_p_max", type=float, default=0.52)
    ap.add_argument("--extra_ramp_in", type=float, default=0.04)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.78)
    ap.add_argument("--extra_slab_toks", type=int, default=2_500_000)
    ap.add_argument("--extra_max_toks", type=int, default=1_800_000_000)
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
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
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
    ap.add_argument("--w_tc_shell", type=float, default=0.45)
    ap.add_argument("--w_reply", type=float, default=0.25)
    ap.add_argument("--w_user", type=float, default=0.20)
    ap.add_argument("--w_sys", type=float, default=0.06)
    ap.add_argument("--w_think", type=float, default=0.08)
    ap.add_argument("--w_tool", type=float, default=0.08)
    ap.add_argument("--anneal_start", type=float, default=0.42)
    ap.add_argument("--anneal_min", type=float, default=0.30)
    ap.add_argument("--beta_conj_max", type=float, default=0.04)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--mtp2_weight", type=float, default=0.14)
    ap.add_argument("--mtp3_weight", type=float, default=0.05)
    ap.add_argument("--mtp_cap", type=int, default=2048)
    ap.add_argument("--ce_chunk", type=int, default=4096)
    # SWA / PEMA & Evaluation splits
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--use_bema", type=int, default=1)
    ap.add_argument("--swa_every", type=int, default=4)
    ap.add_argument("--pema_start_frac", type=float, default=0.78)
    ap.add_argument("--swa_wide_start", type=float, default=0.80)
    ap.add_argument("--swa_mid_start", type=float, default=0.86)
    ap.add_argument("--swa_tight_start", type=float, default=0.93)
    ap.add_argument("--val_sel_docs", type=int, default=256)
    ap.add_argument("--unseen_val_docs", type=int, default=256)
    ap.add_argument("--seen_train_docs", type=int, default=256)
    # Runtime & wall targets
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--target_train_wall", type=float, default=8400.0)
    ap.add_argument("--post_reserve_s", type=float, default=140.0)
    return ap.parse_args()


def _init_ddp():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if use_ddp and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return rank, world, local, device, use_ddp


def _bcast_obj(obj, rank: int, use_ddp: bool):
    if not use_ddp:
        return obj
    box = [obj if rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _build_eval_doc_slices(toks, cats_mmap, offs, doc_indices):
    out = []
    for s_idx in doc_indices:
        lo, hi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
        if hi - lo >= 4:
            out.append((np.asarray(toks[lo:hi], dtype=np.int32).copy(), np.asarray(cats_mmap[lo:hi], dtype=np.uint8).copy()))
    return out


def _compute_head_marginal_bias(toks, cats_mmap, offs, exclude_set, V, eos_id, args, w_tc_shell, w_reply, repos_arr):
    cand = [i for i in range(len(offs)) if i not in exclude_set]
    if not cand:
        return np.full(V, -math.log(max(1, V)), dtype=np.float32)
    rng = np.random.default_rng((args.seed, 202607))
    if len(cand) > 6000:
        cand = sorted(int(cand[j]) for j in rng.choice(len(cand), size=6000, replace=False))
    if bool(args.head_marginal_repo_bal) and repos_arr is not None:
        rc = {}
        for i in cand:
            r = repos_arr[i] or f"__doc_{i}"
            rc[r] = rc.get(r, 0) + 1
        dws = [1.0 / math.sqrt(float(rc[repos_arr[i] or f"__doc_{i}"])) for i in cand]
    else:
        dws = [1.0] * len(cand)
    counts = np.zeros(V, dtype=np.float64)
    for s_idx, dw in zip(cand, dws):
        lo, hi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
        ids_s = np.asarray(toks[lo:hi], dtype=np.int64)
        tgt = ids_s[1:]
        valid = (ids_s[:-1] != eos_id) & (tgt != eos_id) & (tgt >= 0) & (tgt < V)
        if not np.any(valid):
            continue
        ct = np.asarray(cats_mmap[lo + 1 : hi], dtype=np.int64)
        m_ao = valid & ((ct == 6) | (ct == 7))
        if np.any(m_ao):
            counts += dw * np.bincount(tgt[m_ao], minlength=V)
    tot = float(counts.sum())
    if tot <= 0.0:
        return np.full(V, -math.log(max(1, V)), dtype=np.float32)
    eps = max(0.0, min(1.0, float(args.head_marginal_eps)))
    probs = (1.0 - eps) * (counts / tot) + eps / float(V)
    bias = np.log(np.maximum(probs, 1e-12))
    mb = float(bias.max())
    bias -= mb + float(np.log(np.sum(np.exp(bias - mb))))
    return bias.astype(np.float32)


def main():
    t_wall0 = _T0_WALL
    args = parse()
    rank, world, local, device, use_ddp = _init_ddp()
    member_specs = _member_presets(args.ensemble_mode)
    if args.ensemble_mode == "k3_6h" and args.target_train_wall == 8400.0:
        args.target_train_wall = 20850.0
        args.post_reserve_s = 180.0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if bool(args.compile) and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    # 1. Shared one-time setup: source tokens + AsyncMetadataScanner + CopyTikTok + /tmp retok + pretag
    t_setup0 = time.perf_counter()
    train_dir = DU.resolve_train_dir(args.data)
    src_toks, src_offs = DU.load_source_tokens(train_dir)
    src_tok_path = IM.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
    )
    src_dec = DU.SourceDecoder(src_tok_path)
    meta_scanner = DU.AsyncMetadataScanner(train_dir, expected_n=len(src_offs), timeout_s=float(args.meta_timeout_s)) if rank == 0 else None

    custom_tok_path = os.path.join(args.out, "custom_tok.json")
    if rank == 0:
        ctok = DU.fit_copy_tokenizer(
            src_toks, src_offs, src_dec, target_vocab=args.target_vocab, fit_docs=args.tok_fit_docs,
            seed=args.seed, slice_toks=args.tok_fit_slice_toks, max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac, compress_system_body=bool(args.compress_system_body),
            strip_sys_bpe=bool(args.sys_macro_strip_bpe),
        )
        ctok.save(custom_tok_path)
        print(f"[setup] CopyTikTok V={ctok.vocab_size} sys_bodies={len(ctok.system_bodies)}", flush=True)
    if use_ddp:
        dist.barrier()
    ctok = IM.CopyTikTok.load(custom_tok_path)

    bos_id, eos_id, V = int(ctok.bos_id), int(ctok.eos_id), int(ctok.vocab_size)
    eot_raw = ctok.token_to_id("<|eot_id|>")
    eot_id = int(eot_raw) if eot_raw is not None else -1

    toks, offs, doc_indices, tmp_dir, retok_stats = DU.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    tagger = DU.ToolArgsTokenTagger(ctok, ibd_mask=bool(args.ibd_mask))
    cats_mmap, pretag_s = DU.pretag_corpus_parallel(toks, offs, tagger, eos_id, tmp_dir, rank, world, use_ddp)
    arg_blk_shift = 8 if int(args.seq_len) >= 1024 else 4
    arg_blk_ps = (
        DU.build_arg_blk_ps(cats_mmap, blk=(1 << arg_blk_shift))
        if (int(args.argdense_k) > 1 or float(args.argdense_prop_alpha) > 0.0) else None
    )

    meta = None
    if rank == 0:
        meta, meta_s, meta_err = meta_scanner.join() if meta_scanner is not None else (None, 0.0, "disabled")
        if meta is not None and len(doc_indices) != len(meta[0]):
            res_a, rep_a, inst_a = meta[:3]
            lang_a = meta[3] if len(meta) >= 5 else [""] * len(res_a)
            src_a = meta[4] if len(meta) >= 5 else [""] * len(res_a)
            meta = (
                res_a[doc_indices], [rep_a[int(j)] for j in doc_indices],
                [inst_a[int(j)] for j in doc_indices], [lang_a[int(j)] for j in doc_indices],
                [src_a[int(j)] for j in doc_indices],
            )
    probe_counts, w_tc_shell, w_reply, anneal_min = DU.probe_corpus_adaptation(cats_mmap, offs, args)

    # 2. Strict 0-repo-overlap train/val_sel/unseen_val/seen_train splits
    split_pkg = None
    if rank == 0:
        prompt_hashes, sess_hashes, shard_of, _, eff_shards = DU.compute_prompt_hashes_and_shards(
            toks, offs, tagger, n_shards=args.stratify_shards, seed=args.seed
        )
        all_hold = DU.pick_unseen_holdout_docs(
            offs, meta, prompt_hashes, k_holdout=int(args.val_sel_docs) + int(args.unseen_val_docs),
            seed=args.seed, seq_len=args.seq_len, prefer_resolved=True, strict_rc2_cap=False,
        )
        rng_sp = np.random.default_rng((args.seed, 99199))
        hp = list(all_hold)
        rng_sp.shuffle(hp)
        val_sel_idx = sorted(hp[: int(args.val_sel_docs)])
        unseen_val_idx = sorted(hp[int(args.val_sel_docs) : int(args.val_sel_docs) + int(args.unseen_val_docs)])
        holdout_set = set(all_hold)
        if meta is not None:
            hold_r = {meta[1][i] for i in holdout_set if meta[1][i]}
            train_excl = set(holdout_set) | {i for i, r in enumerate(meta[1]) if r and r in hold_r}
        else:
            train_excl = set(holdout_set)

        p_inc_main, repo_ids_main, _ = DU.compute_selection_plan(
            offs, meta, prompt_hashes, train_excl, T=args.seq_len,
            one_win_per_sess=bool(args.main_one_win), tier_a_frac=args.main_tier_a_frac,
            repo_alpha=args.main_repo_alpha, res0_rel=args.main_res0_rel,
            dup_rel=args.main_dup_rel, sampler_mode=args.sampler_mode, res1_dup_rel=args.main_res1_dup_rel,
        )
        p_inc_cool, repo_ids_cool, _ = DU.compute_selection_plan(
            offs, meta, prompt_hashes, train_excl, T=args.seq_len,
            one_win_per_sess=bool(args.cool_one_win), tier_a_frac=args.cool_tier_a_frac,
            repo_alpha=args.cool_repo_alpha, res0_rel=args.cool_res0_rel,
            dup_rel=args.cool_dup_rel, sampler_mode=args.sampler_mode, res1_dup_rel=args.cool_res1_dup_rel,
        )

        lens = offs[:, 1] - offs[:, 0]
        min_l = int(max(512, min(args.seq_len // 2, float(np.quantile(lens, 0.15)))))
        max_l = int(max(args.seq_len, float(np.quantile(lens, 0.90))))
        seen_cands = [i for i in range(len(offs)) if (i not in train_excl) and (p_inc_main[i] >= 0.99) and (min_l <= lens[i] <= max_l)]
        if len(seen_cands) < int(args.seen_train_docs):
            seen_cands = [i for i in range(len(offs)) if (i not in train_excl) and (p_inc_main[i] > 0.5)]
        rng_sn = np.random.default_rng((args.seed, 314159))
        rng_sn.shuffle(seen_cands)
        seen_train_idx = sorted(int(x) for x in seen_cands[: int(args.seen_train_docs)])

        repo_overlap = 0
        hold_canon, all_canon, res0_canon = set(), set(), set()
        if meta is not None:
            res_m, rep_m = meta[0], meta[1]
            hold_repos = {rep_m[i] for i in holdout_set if rep_m[i]}
            train_repos = {rep_m[i] for i in range(len(offs)) if (i not in train_excl) and (p_inc_main[i] > 0.0) and rep_m[i]}
            repo_overlap = len(hold_repos & train_repos)
            hold_canon = {EBN.canon_repo(r) for r in hold_repos if r}
            hold_canon.discard("")
            res1_c = set()
            for i_m, r_m in enumerate(rep_m):
                cr = EBN.canon_repo(r_m) if r_m else ""
                if cr:
                    all_canon.add(cr)
                    if int(res_m[i_m]) == 1:
                        res1_c.add(cr)
            res0_canon = all_canon - res1_c

        user_crcs = (
            DU.compute_train_user_crcs(toks, offs, tagger, res_arr=(meta[0] if meta is not None and np.any(meta[0] == 1) else None))
            if (bool(args.extra_dedup_train_res1) and args.extra_families != "none" and args.extra_p_max > 0.0)
            else np.zeros(0, dtype=np.uint32)
        )
        hb_np = (
            _compute_head_marginal_bias(toks, cats_mmap, offs, train_excl, V, eos_id, args, w_tc_shell, w_reply, (meta[1] if meta is not None else None))
            if args.head_marginal != "none" else None
        )
        split_pkg = (
            prompt_hashes, sess_hashes, shard_of, eff_shards,
            val_sel_idx, unseen_val_idx, seen_train_idx, train_excl,
            p_inc_main, repo_ids_main, p_inc_cool, repo_ids_cool, repo_overlap,
            sorted(hold_canon), sorted(all_canon), sorted(res0_canon), user_crcs, hb_np,
        )
        print(
            f"[plan] mode={args.ensemble_mode} K={len(member_specs)} val_sel={len(val_sel_idx)} "
            f"unseen={len(unseen_val_idx)} seen={len(seen_train_idx)} overlap={repo_overlap}",
            flush=True,
        )

    (
        prompt_hashes, sess_hashes, shard_of, eff_shards,
        val_sel_idx, unseen_val_idx, seen_train_idx, holdout_set,
        p_inc_main, repo_ids_main, p_inc_cool, repo_ids_cool, repo_overlap,
        hold_canon_l, all_canon_l, res0_canon_l, user_crcs, head_bias_np,
    ) = _bcast_obj(split_pkg, rank, use_ddp)

    val_sel_docs = _build_eval_doc_slices(toks, cats_mmap, offs, val_sel_idx)
    val_sel_rids = [
        (int(repo_ids_main[s]) if int(repo_ids_main[s]) >= 0 else -(int(s) + 1))
        for s in val_sel_idx if int(offs[s, 1] - offs[s, 0]) >= 4
    ]
    unseen_val_docs = _build_eval_doc_slices(toks, cats_mmap, offs, unseen_val_idx)
    seen_train_docs = _build_eval_doc_slices(toks, cats_mmap, offs, seen_train_idx)

    # 3. Shared DualSurface LUTs + shared ExtraShardStreamer (strictly in /tmp per N3)
    emb_surf_owners = head_surf_owners = emb_is_owner_4v = head_is_owner_4v = None
    if bool(args.use_dual_surface):
        owners_np, is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)
        emb_surf_owners = head_surf_owners = torch.from_numpy(owners_np).to(device=device, dtype=torch.long)
        emb_is_owner_4v = head_is_owner_4v = torch.from_numpy(is_owner_np).to(device=device, dtype=torch.bool)

    extra_streamer = None
    slab_dir = ""
    extra_root = os.path.join(train_dir, "extra")
    if args.extra_families != "none" and any(float(m.get("extra_p_max", 0.0)) > 0.0 for m in member_specs) and os.path.isdir(extra_root):
        target_prof = None
        if rank == 0:
            try:
                target_prof = EBN.profile_target_corpus(train_dir)
            except Exception as exc:
                print(f"[extra] warning: profile_target_corpus failed ({exc})", flush=True)
        target_prof = _bcast_obj(target_prof, rank, use_ddp)
        kept_subs = (
            EBN.discover_extra_subsets_ddp(
                extra_root, target_prof, rank=rank, world=world, dist_mod=(dist if use_ddp else None),
                families=args.extra_families, major_tool_min_p=float(args.extra_major_tool_min_p),
                major_tool_min_sup=float(args.extra_major_tool_min_sup),
            ) if target_prof is not None else []
        )
        if kept_subs:
            slab_dir = _bcast_obj(
                os.path.join("/tmp", f"nanotb_extra_{os.getpid()}_{args.seed}") if rank == 0 else "",
                rank, use_ddp,
            )
            if rank == 0:
                os.makedirs(slab_dir, exist_ok=True)
            if use_ddp:
                dist.barrier()
            extra_streamer = EBN.ExtraShardStreamer(
                subsets=kept_subs, prof=target_prof, tok=ctok, tagger=tagger,
                hold_repos_canon=set(hold_canon_l), train_all_repos_canon=set(all_canon_l),
                train_res0_only_canon=set(res0_canon_l), slab_dir=slab_dir,
                rank=rank, world=world, seed=args.seed,
                apply_bash_norm=(args.extra_families != "native+bash_raw"),
                slab_target_toks=int(args.extra_slab_toks), max_total_toks=int(args.extra_max_toks),
                r2_py_stride=int(args.extra_r2_py_stride), role_gate=bool(args.extra_role_gate),
                ctx_warmup=int(args.ctx_warmup), trunc_first_empty_term=bool(args.extra_trunc_first_term),
                skip_user_crcs=user_crcs, dedup_extra_prompts=bool(args.extra_dedup_train_res1),
            )
            extra_streamer.start()
            if rank == 0:
                print(f"[extra] shared streamer started ({len(kept_subs)} subsets in /tmp)", flush=True)

    # Shared GPU loss LUTs
    ex_rg = bool(args.extra_role_gate)
    ex_arg = float(args.extra_args_mult) if ex_rg else 1.0
    ex_off = float(args.extra_offpol_mult) if ex_rg else 1.0
    ex_ctx = float(args.extra_ctx_mult) if ex_rg else 1.0
    ex_sys = 0.0 if ex_rg else 1.0
    ex_mtp = 0.10 if ex_rg else 0.45

    shared = {
        "V": V, "bos_id": bos_id, "eos_id": eos_id, "eot_id": eot_id,
        "toks": toks, "offs": offs, "cats_mmap": cats_mmap, "tagger": tagger,
        "arg_blk_ps": arg_blk_ps, "arg_blk_shift": arg_blk_shift,
        "meta": meta, "prompt_hashes": prompt_hashes, "sess_hashes": sess_hashes,
        "shard_of": shard_of, "eff_shards": eff_shards, "holdout_set": holdout_set,
        "p_inc_main": p_inc_main, "repo_ids_main": repo_ids_main,
        "p_inc_cool": p_inc_cool, "repo_ids_cool": repo_ids_cool,
        "val_sel_docs": val_sel_docs, "unseen_val_docs": unseen_val_docs, "seen_train_docs": seen_train_docs,
        "pb_lens_gpu": torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device),
        "head_bias_np": head_bias_np,
        "emb_surf_owners": emb_surf_owners, "head_surf_owners": head_surf_owners,
        "emb_is_owner_4v": emb_is_owner_4v, "head_is_owner_4v": head_is_owner_4v,
        "extra_streamer": extra_streamer, "anneal_min": anneal_min,
        "w_dead_lut": torch.tensor([
            args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_tool * args.w_dup_resp_mult,
            args.w_tool * ex_ctx, 0.0, 0.0, args.w_think * ex_off, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_tool * args.w_dup_resp_mult * ex_ctx,
        ], dtype=torch.float32, device=device),
        "w_ctx_lut": torch.tensor([
            0.0, 0.0, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, args.w_user * ex_ctx, 0.0, w_reply * ex_off, w_tc_shell * ex_off, 0.0, 0.0, 0.0, 0.0,
        ], dtype=torch.float32, device=device),
        "w_sys_lut": torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_sys] + [0.0] * 8, dtype=torch.float32, device=device),
        "w_src_lut": torch.tensor([0.0] * 8 + [args.w_copy_src, 0.0] + [0.0] * 8 + [args.w_copy_src, 0.0], dtype=torch.float32, device=device),
        "w_synth_lut": torch.tensor([0.0] * 6 + [1.0, 0.0, 0.0, 0.0] + [0.0] * 6 + [ex_arg, 0.0, 0.0, 0.0], dtype=torch.float32, device=device),
        "w_copy_lut": torch.tensor([0.0] * 7 + [1.0, 0.0, 0.0] + [0.0] * 7 + [ex_arg, 0.0, 0.0], dtype=torch.float32, device=device),
        "mtp_cat_lut": torch.tensor([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 0.30, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, ex_mtp, 1.0, 1.0, 0.30, 0.0,
        ], dtype=torch.float32, device=device),
        "phi_lut_gpu": torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long),
        "has_conj_vocab": (int((tagger.phi_arr >= 0).sum()) > 0) and (args.beta_conj_max > 0.0),
        "conj_cat_lut": torch.tensor(
            ([True, False, True, True, False, False, False, False, True, False] if bool(args.ctx_homo_conj)
             else [True, False, True, True, False, False, True, True, True, False]) * 2,
            dtype=torch.bool, device=device,
        ),
    }

    # 4. Budget split & sequential member training
    clock.init(args.out)
    raw_budget_s = float(clock.budget_seconds())
    post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
    wall_so_far = time.perf_counter() - t_wall0
    tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
    if use_ddp and world > 1:
        dist.broadcast(tw_t, src=0)
    wall_so_far = float(tw_t.item())

    if args.target_train_wall > 0.0:
        eff_wall_cap = float(args.target_train_wall)
        if raw_budget_s > 0.0:
            total_budget_s = min(max(60.0, raw_budget_s - post_res), max(60.0, eff_wall_cap - wall_so_far - post_res))
        else:
            total_budget_s = max(60.0, eff_wall_cap - wall_so_far - post_res)
        overall_deadline = t_wall0 + max(60.0, eff_wall_cap - post_res)
    else:
        total_budget_s = max(60.0, (raw_budget_s if raw_budget_s > 0.0 else 8400.0) - post_res)
        overall_deadline = 0.0

    if rank == 0:
        print(
            f"[clock] setup={time.perf_counter() - t_setup0:.1f}s raw_budget={raw_budget_s:.1f}s "
            f"target_wall={args.target_train_wall:.1f}s total_train_budget={total_budget_s:.1f}s K={len(member_specs)}",
            flush=True,
        )

    member_summaries = []
    for mi, spec in enumerate(member_specs):
        m_budget_s = total_budget_s * float(spec["wall_frac"])
        rem_frac = sum(float(s["wall_frac"]) for s in member_specs[mi + 1 :])
        m_deadline = (overall_deadline - rem_frac * total_budget_s * 0.85) if overall_deadline > 0.0 else 0.0
        m_sum = MT.train_one_member(
            m_idx=mi, n_members=len(member_specs), spec=spec,
            m_out_dir=os.path.join(args.out, spec["subdir"]),
            m_budget_s=m_budget_s, hard_wall_deadline=m_deadline,
            shared=shared, args=args, rank=rank, world=world, device=device, use_ddp=use_ddp,
        )
        member_summaries.append(m_sum)

    if extra_streamer is not None:
        extra_streamer.stop()

    # 5. Joint 2-fold repo-disjoint OOF probability-mixture + post-blend EB/ID calibration
    cal_clocked = not clock.init().done
    if cal_clocked:
        clock.start()

    ens_final, weights, inv_taus, eb_resbias, id_inv_tau, cal_info = EC.fit_ensemble_post_cal(
        member_specs=member_specs, out_dir=args.out, tok=ctok,
        val_sel_docs=val_sel_docs, val_sel_rids=val_sel_rids,
        pb_lens_gpu=shared["pb_lens_gpu"], seq_len=args.seq_len, eos_id=eos_id,
        device=device, rank=rank, world=world, use_ddp=use_ddp,
        do_eb_resbias=bool(args.eb_resbias_cal), do_id_temp=bool(args.id_temp_cal),
    )

    final_unseen = EC.eval_ensemble_docs_bpb(
        ens_final, unseen_val_docs, shared["pb_lens_gpu"], args.seq_len, eos_id, device, rank, world, use_ddp
    ) if len(unseen_val_docs) > 0 else {}
    final_seen = EC.eval_ensemble_docs_bpb(
        ens_final, seen_train_docs, shared["pb_lens_gpu"], args.seq_len, eos_id, device, rank, world, use_ddp
    ) if len(seen_train_docs) > 0 else {}

    if cal_clocked:
        clock.stop()

    # 6. Save root ensemble config.json, cal.pt, train_meta.json & clean up /tmp staging
    if rank == 0:
        root_cfg = {
            "ensemble": True,
            "ensemble_mode": args.ensemble_mode,
            "vocab": int(V),
            "context": int(args.seq_len),
            "bos_id": int(bos_id),
            "eos_id": int(eos_id),
            "eot_id": int(eot_id),
            "blend_inv_tau": 1.0,
            "members": [
                {"subdir": sp["subdir"], "arch": sp["arch"], "weight": float(w), "inv_tau": float(it)}
                for sp, w, it in zip(member_specs, weights, inv_taus)
            ],
        }
        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(root_cfg, f, indent=2)

        if eb_resbias is not None or id_inv_tau is not None:
            cal_obj = {}
            if eb_resbias is not None:
                cal_obj["eb_resbias"] = eb_resbias.detach().cpu().float()
            if id_inv_tau is not None:
                cal_obj["id_inv_tau"] = id_inv_tau.detach().cpu().float()
            torch.save(cal_obj, os.path.join(args.out, "cal.pt"))

        gap_v = float(final_unseen.get("args_bpb", float("nan"))) - float(final_seen.get("args_bpb", float("nan")))
        meta_out = {
            "ensemble_mode": args.ensemble_mode,
            "members": member_summaries,
            "weights": weights,
            "member_inv_taus": inv_taus,
            "calibration": cal_info,
            "holdout_repo_overlap": int(repo_overlap),
            "final_seen": {k: round(v, 6) if isinstance(v, float) else v for k, v in final_seen.items()},
            "final_unseen": {k: round(v, 6) if isinstance(v, float) else v for k, v in final_unseen.items()},
            "final_gap": round(gap_v, 6) if math.isfinite(gap_v) else None,
            "wall_total_s": round(time.perf_counter() - t_wall0, 2),
        }
        with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2)
        print(
            f"[FINAL ENSEMBLE {args.ensemble_mode}] weights={weights} inv_taus={inv_taus} | "
            f"cal={cal_info} | seen={final_seen.get('args_bpb', float('nan')):.5f} "
            f"unseen={final_unseen.get('args_bpb', float('nan')):.5f} gap={gap_v:+.5f} "
            f"wall={time.perf_counter() - t_wall0:.1f}s",
            flush=True,
        )

    if use_ddp:
        dist.barrier()
    if rank == 0:
        for d in (tmp_dir, slab_dir):
            if d and os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
