"""exp18_xfamily_v2: Pure-Static Cross-Family Inkling 2 Mini Wide-12L + MHGAU Softcap Ensemble.

Group B Data-v4 + Cross-Family Pure-Static Architecture (`test_time_adaptation = false`):
  - m0: Pure-Static `Wide-12L x D=1536` Inkling 2 Mini (Zero-Pad HoloDual, unbroken BlockAttnRes,
        BoundFull [L3,L9], DCT32 Fourier mid-band, SublayerScale(2.0, 0.5), Smear, Non-Decayed
        ArgsOnly-LSE0 HeadMarginal + Repo-Dispersion Clamp, Re-Origined Post-Extra Power-EMA + SWA).
        Satisfies the 02:45 UTC Inkling-Only Mandate.
  - m1: Pure-Static `Deep-24L x D=1024 x M=2560` MHGAU Softcap (SM90 [0,23] asymmetric sigmoid
        logit softcap, Holo-PPM*, IsoCTW, DualSurface, Re-Origined Post-Extra Power-EMA + SWA).
  - m2 (in `k3_6h`): Pure-Static `Wide-16L x D=1024 x M=4096` MHGAU Softcap (`2048,4096,8192,-1`).
  - Shared one-time IsoHomoCopyTikTok + SystemBodyMacro + strictly /tmp retok + 0-repo-overlap
    holdout guard + runtime-discovered `ExtraDocStreamBuffer` (OpenHandsBashNorm + stub-finish strip)
    + optional Group B Smooth Linear Mid-Doc Prefix Ramp (`--prefix_ramp`).
  - Distributed 3-Stage 2-Fold Repo-Disjoint OOF Calibration:
        (w_k, inv_tau_k) -> Hybrid Linear + PoE (`beta_geo`) -> post-blend `id_inv_tau` + `eb_resbias`.
"""
import time

_T0_WALL = time.perf_counter()

import os
import tempfile

# N4 Crash Guard: Force per-rank isolated /tmp caches BEFORE `import torch` / `triton`
_LOCAL_RANK_ENV = os.environ.get("LOCAL_RANK", "0")
_JIT_ROOT = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_LOCAL_RANK_ENV}"
os.makedirs(_JIT_ROOT, exist_ok=True)
for _sub in ("tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(f"{_JIT_ROOT}/{_sub}", exist_ok=True)
os.environ["TMPDIR"] = f"{_JIT_ROOT}/tmp"
tempfile.tempdir = f"{_JIT_ROOT}/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_JIT_ROOT}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_JIT_ROOT}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_JIT_ROOT}/torch_ext"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import datetime
import json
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

try:
    from nanotb import clock
except Exception:
    class _DummyClock:
        def init(self, _out): pass
        def start(self): pass
        def budget_seconds(self): return 86400.0
    clock = _DummyClock()

import data_shared as DS
import ensemble_cal as EC
from extra_stream import discover_extra_subsets, partition_subsets_for_member
import lexical as LEX
import member_trainers as MT
import mhgau_model as MM

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def _preset_member_specs(preset: str, seed: int) -> tuple[list[dict], list[float]]:
    if preset == "k3_6h":
        specs = [
            {
                "subdir": "m0_inkling",
                "arch": "inkling_wide12",
                "seed": seed,
                "layers": 12,
                "hidden": 1536,
                "mlp_dim": 4608,
                "heads": 24,
                "kv_heads": 4,
                "head_dim": 64,
                "sliding_window": 1024,
                "d_rel": 16,
                "rel_extent": 1024,
                "sconv_kernel": 4,
                "loop_passes": 1,
                "loop_start": 3,
                "loop_end": 9,
                "attn_res_block": 3,
                "full_attn_every": 6,
                "full_attn_offset": 3,
                "ar_reset_boundary": False,
                "fourier_rel_near": 64,
                "fourier_rel_freqs": 32,
                "use_holo_dual": True,
                "use_pack_gemm": True,
                "use_smear": True,
                "use_sublayer_scale": True,
                "attn_scale_init": 2.0,
                "mlp_scale_init": 0.5,
                "use_head_bias": True,
                "use_head_marginal": True,
                "disp_mode": "pos_excess",
                "fast_adam_lr_scale": 2.0,
                "lr_mult": 0.86,
                "extra_mix_prob": 0.58,
                "extra_ramp_start": 0.54,
                "extra_ramp_end": 0.74,
            },
            {
                "subdir": "m1_mhgau_deep24",
                "arch": "mhgau_softcap",
                "seed": seed + 1007,
                "layers": 24,
                "hidden": 1024,
                "mlp_dim": 2560,
                "heads": 16,
                "kv_heads": 16,
                "gate_groups": 2,
                "head_dim": 64,
                "rope_dim": 32,
                "short_window": 1024,
                "window_schedule": "1024,2048,4096,8192,2048,-1",
                "lr_mult": 1.0,
                "extra_mix_prob": 0.62,
                "extra_ramp_start": 0.56,
                "extra_ramp_end": 0.76,
            },
            {
                "subdir": "m2_mhgau_wide16",
                "arch": "mhgau_softcap",
                "seed": seed + 2029,
                "layers": 16,
                "hidden": 1024,
                "mlp_dim": 4096,
                "heads": 16,
                "kv_heads": 16,
                "gate_groups": 2,
                "head_dim": 64,
                "rope_dim": 32,
                "short_window": 2048,
                "window_schedule": "2048,4096,8192,-1",
                "lr_mult": 1.0,
                "extra_mix_prob": 0.65,
                "extra_ramp_start": 0.52,
                "extra_ramp_end": 0.72,
            },
        ]
        return specs, [0.28, 0.37, 0.35]

    if preset == "smoke_k2":
        specs = [
            {
                "subdir": "m0_inkling",
                "arch": "inkling_wide12",
                "seed": seed,
                "layers": 4,
                "hidden": 128,
                "mlp_dim": 256,
                "heads": 4,
                "kv_heads": 2,
                "head_dim": 32,
                "sliding_window": 128,
                "d_rel": 8,
                "rel_extent": 128,
                "sconv_kernel": 4,
                "loop_passes": 1,
                "loop_start": 1,
                "loop_end": 3,
                "attn_res_block": 1,
                "full_attn_every": 2,
                "full_attn_offset": 1,
                "ar_reset_boundary": False,
                "fourier_rel_near": 32,
                "fourier_rel_freqs": 8,
                "use_holo_dual": False,
                "use_pack_gemm": False,
                "use_smear": True,
                "use_sublayer_scale": True,
                "attn_scale_init": 2.0,
                "mlp_scale_init": 0.5,
                "use_head_bias": True,
                "use_head_marginal": True,
                "disp_mode": "pos_excess",
                "fast_adam_lr_scale": 2.0,
                "lr_mult": 0.86,
                "extra_mix_prob": 0.0,
                "extra_ramp_start": 0.54,
                "extra_ramp_end": 0.74,
            },
            {
                "subdir": "m1_mhgau",
                "arch": "mhgau_softcap",
                "seed": seed + 1007,
                "layers": 4,
                "hidden": 128,
                "mlp_dim": 256,
                "heads": 4,
                "kv_heads": 4,
                "gate_groups": 2,
                "head_dim": 32,
                "rope_dim": 16,
                "short_window": 128,
                "window_schedule": "128,-1",
                "lr_mult": 1.0,
                "extra_mix_prob": 0.0,
                "extra_ramp_start": 0.56,
                "extra_ramp_end": 0.76,
            },
        ]
        return specs, [0.50, 0.50]

    # Default: `k2_fast` (fast-lane <= 9,000s, target_train_wall=8400s)
    specs = [
        {
            "subdir": "m0_inkling",
            "arch": "inkling_wide12",
            "seed": seed,
            "layers": 12,
            "hidden": 1536,
            "mlp_dim": 4608,
            "heads": 24,
            "kv_heads": 4,
            "head_dim": 64,
            "sliding_window": 1024,
            "d_rel": 16,
            "rel_extent": 1024,
            "sconv_kernel": 4,
            "loop_passes": 1,
            "loop_start": 3,
            "loop_end": 9,
            "attn_res_block": 3,
            "full_attn_every": 6,
            "full_attn_offset": 3,
            "ar_reset_boundary": False,
            "fourier_rel_near": 64,
            "fourier_rel_freqs": 32,
            "use_holo_dual": True,
            "use_pack_gemm": True,
            "use_smear": True,
            "use_sublayer_scale": True,
            "attn_scale_init": 2.0,
            "mlp_scale_init": 0.5,
            "use_head_bias": True,
            "use_head_marginal": True,
            "disp_mode": "pos_excess",
            "fast_adam_lr_scale": 2.0,
            "lr_mult": 0.86,
            "extra_mix_prob": 0.58,
            "extra_ramp_start": 0.54,
            "extra_ramp_end": 0.74,
        },
        {
            "subdir": "m1_mhgau_deep24",
            "arch": "mhgau_softcap",
            "seed": seed + 1007,
            "layers": 24,
            "hidden": 1024,
            "mlp_dim": 2560,
            "heads": 16,
            "kv_heads": 16,
            "gate_groups": 2,
            "head_dim": 64,
            "rope_dim": 32,
            "short_window": 1024,
            "window_schedule": "1024,2048,4096,8192,2048,-1",
            "lr_mult": 1.0,
            "extra_mix_prob": 0.62,
            "extra_ramp_start": 0.56,
            "extra_ramp_end": 0.76,
        },
    ]
    return specs, [0.42, 0.58]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", type=str, default="auto", choices=["auto", "k2_fast", "k3_6h", "smoke_k2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Schedule (WSD 0.78 + stage3_double_batch=0)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Group B Data-v4 + Smooth Linear Mid-Doc Prefix Ramp
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--prefix_ramp", type=int, default=0)
    ap.add_argument("--ramp_min", type=float, default=0.25)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.17)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # Tokenizer (`IsoHomoCopyTikTok` + `SystemBodyMacro`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3200)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=56.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_macro_enable", type=int, default=1)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 20-category loss weights + HomoConj-CE + TF-MTP-{2,3}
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
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # CE / Architecture / Anti-Memorization
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--head_bias_wd", type=float, default=0.02)
    ap.add_argument("--head_bias_lr_scale", type=float, default=1.0)
    ap.add_argument("--disp_d0", type=float, default=2.0)
    ap.add_argument("--disp_kappa", type=float, default=3.0)
    ap.add_argument("--head_marginal_mpt", type=float, default=8.0)
    ap.add_argument("--head_marginal_eps", type=float, default=0.0)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--head_dropout", type=float, default=0.03)
    ap.add_argument("--logit_softcap", type=int, default=1)
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--mhgau_heads", type=int, default=16)
    ap.add_argument("--mhgau_kv_heads", type=int, default=16)
    ap.add_argument("--mhgau_gate_groups", type=int, default=2)
    ap.add_argument("--mhgau_head_dim", type=int, default=64)
    ap.add_argument("--mhgau_rope_dim", type=int, default=32)
    # Extra stream + PEMA / SWA + Eval + Calibration
    ap.add_argument("--extra_mix_prob", type=float, default=0.60)
    ap.add_argument("--extra_ramp_start", type=float, default=0.56)
    ap.add_argument("--extra_ramp_end", type=float, default=0.76)
    ap.add_argument("--extra_py_stride", type=int, default=3)
    ap.add_argument("--extra_role_gate", type=int, default=0)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--ink_swa_every", type=int, default=8)
    ap.add_argument("--mhgau_swa_every", type=int, default=20)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.77)
    ap.add_argument("--ink_pema_every", type=int, default=4)
    ap.add_argument("--ink_pema_gamma", type=float, default=3.50)
    ap.add_argument("--mhgau_pema_every", type=int, default=20)
    ap.add_argument("--val_docs", type=int, default=48)
    ap.add_argument("--seen_eval_docs", type=int, default=12)
    ap.add_argument("--eval_milestones", type=str, default="4000,10000")
    ap.add_argument("--target_train_wall", type=float, default=-1.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--cal_stage3", type=int, default=1)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    if args.preset == "smoke_k2":
        if args.seq_len == 32768:
            args.seq_len = 512
        if args.batch == 8:
            args.batch = 2
        if args.target_vocab == 32768:
            args.target_vocab = 2048
        if args.tok_fit_docs == 3200:
            args.tok_fit_docs = 64
        if args.tok_fit_max_mb == 56.0:
            args.tok_fit_max_mb = 2.0
        if args.val_docs == 48:
            args.val_docs = 6
        if args.seen_eval_docs == 12:
            args.seen_eval_docs = 4
        if args.max_steps == 0:
            args.max_steps = 3
        args.prog_3stage = 0
        args.compile = 0
        args.smem_ce = 0
        args.log_every = 1
    if args.target_train_wall < 0.0 and args.preset != "auto":
        if args.preset == "k3_6h":
            args.target_train_wall = 20850.0
        elif args.preset == "smoke_k2":
            args.target_train_wall = 0.0
        else:
            args.target_train_wall = 8520.0
    return args


def _sync_wall(device: torch.device, use_ddp: bool) -> float:
    el = time.perf_counter() - _T0_WALL
    if use_ddp and dist.is_initialized():
        t = torch.tensor([el], dtype=torch.float64, device=device)
        dist.broadcast(t, src=0)
        return float(t.item())
    return float(el)


def _run_main():
    t_start_epoch = time.time()
    args = parse()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world > 1

    # 1. Shared one-time pre-CUDA fused setup BEFORE CUDA/NCCL init (safe fork for CPU workers!)
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    retok_tmp_dir = None
    meta_scanner = None
    try:
        (
            tok_src_path, _src_toks, src_offs, _src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, _ready_info,
        ) = DS.run_pre_cuda_fused_setup(args, rank=rank, world=world, t_start_epoch=t_start_epoch)
        n_src_docs = len(src_offs) if src_offs is not None else len(offs)

        # Initialize CUDA + NCCL/Gloo AFTER forked CPU workers have cleanly exited
        has_cuda = torch.cuda.is_available()
        if use_ddp:
            if has_cuda:
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(minutes=30))
            else:
                dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=30))
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            if has_cuda:
                torch.cuda.set_device(local_rank)
                device = torch.device(f"cuda:{local_rank}")
            else:
                device = torch.device("cpu")

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        try:
            torch._dynamo.config.cache_size_limit = 64
        except Exception:
            pass
        torch.manual_seed(args.seed)

        if rank == 0:
            ready_flag = os.path.join(args.out, "_setup_ready.json")
            if os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass

        # 2. Corpus adaptation + zero-wait metadata + 0-repo-overlap holdout + runtime extra discovery
        _probe_counts, w_tc_shell, w_reply, anneal_min = DS.probe_corpus_adaptation(cats_mmap, offs, args)
        smoke_small = (args.preset == "smoke_k2") or (0 < int(args.max_steps) <= 16) or (len(offs) < 1024)
        k_val_eval = min(6, max(2, len(offs) // 16)) if smoke_small else int(args.val_docs)
        k_seen_eval = min(4, max(2, len(offs) // 16)) if smoke_small else int(args.seen_eval_docs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        if rank == 0:
            from extra_stream import extract_oh_sys_block as _extract_oh_sys, norm_repo_key as _norm_repo_key
            shard_of, _n_prompts, eff_shards = DS.assign_shards_from_prompt_hashes(
                prompt_hashes, args.stratify_shards, args.seed + 1000
            )
            raw_meta, _meta_s, _meta_err = (
                meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                if meta_scanner is not None
                else (None, 0.0, "none")
            )
            if raw_meta is not None:
                active_meta = _slice_raw_meta(raw_meta)
            else:
                active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

            _cal_hold_docs, val_eval_docs, train_excl_set = DS.split_and_guard_holdout_docs(
                offs, active_meta, prompt_hashes, 0, k_val_eval, args.seed, args.seq_len
            )
            if (not val_eval_docs) and smoke_small and len(offs) >= 8:
                val_eval_docs = list(range(len(offs) - min(k_val_eval, len(offs) // 4), len(offs)))
                train_excl_set = set(train_excl_set) | set(val_eval_docs)
            p_inc, repo_ids, _sel_stats = DS.compute_selection_plan(
                offs, active_meta, prompt_hashes, train_excl_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            hold_repos_l = sorted({
                _norm_repo_key(active_meta[1][int(d)])
                for d in (set(val_eval_docs) | set(train_excl_set))
                if _norm_repo_key(active_meta[1][int(d)])
            })
            train_res1_repos_l = sorted({
                _norm_repo_key(active_meta[1][int(d)])
                for d in range(len(offs))
                if int(active_meta[0][int(d)]) == 1 and _norm_repo_key(active_meta[1][int(d)])
            })
            oh_sys_block = ""
            if getattr(ctok, "system_bodies", None):
                first_body = next(iter(ctok.system_bodies.keys()))
                oh_sys_block = MM.SYSTEM_HEADER + first_body + "<|eot_id|>"
            if not oh_sys_block:
                for d_sample in range(min(32, len(offs))):
                    lo_s, hi_s = int(offs[d_sample, 0]), min(int(offs[d_sample, 1]), int(offs[d_sample, 0]) + 4096)
                    if hi_s > lo_s:
                        txt_s = ctok.decode(np.asarray(toks[lo_s:hi_s], dtype=np.int64))
                        oh_sys_block = _extract_oh_sys(txt_s)
                        if oh_sys_block:
                            break
            extra_disc = (
                discover_extra_subsets(DS.resolve_train_dir(args.data))
                if (not smoke_small and float(args.extra_mix_prob) > 0.0)
                else {}
            )
            plan_pkg = (
                shard_of, eff_shards, val_eval_docs, sorted(train_excl_set),
                p_inc, repo_ids, hold_repos_l, train_res1_repos_l, oh_sys_block, extra_disc,
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, eff_shards, val_eval_docs, train_excl_list,
            p_inc, repo_ids, hold_repos_l, train_res1_repos_l, oh_sys_block, extra_disc,
        ) = plan_pkg
        hold_repos_set = set(hold_repos_l)
        train_res1_repos_set = set(train_res1_repos_l)
        train_excl_set = set(train_excl_list)
        seen_eval_docs = DS.pick_seen_eval_docs(
            offs, p_inc, train_excl_set, k_seen_eval, int(args.seed) + 4242, int(args.seq_len)
        )

        # 3. Progressive stages (`stage3_double_batch = 0`: S1 16K x 2B -> S2 32K x B)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if bool(args.prog_3stage) and T_final >= 16384 and (int(args.max_steps) == 0 or int(args.max_steps) >= 6):
            T1 = max(2048, T_final // 2)
            B1 = max(world, B_final * 2)
            base_stages = [(T1, B1, float(args.stage1_end)), (T_final, B_final, 2.0)]
        else:
            base_stages = [(T_final, B_final, 2.0)]

        # 4. Shared DualSurface row map + extra doc tagger
        surf_rows_all = None
        if bool(args.use_in_surface) or bool(args.use_surf_head):
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(
                    *ctok.special_tokens.values(),
                    *getattr(ctok, "system_bodies", {}).values(),
                    ctok.bos_id,
                    ctok.eos_id,
                ),
            ).to(device=device, dtype=torch.long)

        def tag_extra_doc(ids_u16: np.ndarray) -> np.ndarray:
            n = len(ids_u16)
            has_eos = (n > 0) and (int(ids_u16[-1]) == int(ctok.eos_id))
            body = ids_u16[:-1] if has_eos else ids_u16
            return tagger.tag_session_slice(body.astype(np.int64, copy=False), 0, n)

        if rank == 0:
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            print(
                f"[exp18_xfamily_v2] preset={args.preset} world={world} vocab={ctok.vocab_size} "
                f"docs={len(offs)} val_docs={len(val_eval_docs)} seen_docs={len(seen_eval_docs)} "
                f"hold_repos={len(hold_repos_set)} extra_subsets={len(extra_disc.get('subsets', ()))} "
                f"prefix_ramp={bool(args.prefix_ramp)} setup_wall={time.perf_counter()-_T0_WALL:.1f}s",
                flush=True,
            )

        if use_ddp:
            dist.barrier()

        # 5. Clock init & dynamic budget partitioning across heterogeneous members
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        resolved_preset = args.preset
        if resolved_preset == "auto":
            resolved_preset = "k3_6h" if raw_budget_s >= 15000.0 else "k2_fast"
        if float(args.target_train_wall) < 0.0:
            if resolved_preset == "k3_6h":
                target_wall_s = 20850.0
            elif resolved_preset == "smoke_k2":
                target_wall_s = 0.0
            else:
                target_wall_s = 8520.0
        else:
            target_wall_s = float(args.target_train_wall)
        if rank == 0 and args.preset == "auto":
            print(
                f"[exp18_xfamily_v2] auto preset -> {resolved_preset} "
                f"(clock_budget={raw_budget_s:.0f}s target_wall={target_wall_s:.0f}s)",
                flush=True,
            )
        specs, shares = _preset_member_specs(resolved_preset, int(args.seed))
        K = len(specs)
        is_smoke = smoke_small or (int(args.max_steps) > 0)
        cal_reserve_s = 0.0 if is_smoke else (120.0 if K >= 2 else 20.0)

        if target_wall_s > 0.0:
            total_cap_s = min(raw_budget_s, target_wall_s)
        else:
            total_cap_s = raw_budget_s

        member_cfgs = []
        member_summaries = []
        for m_i, spec in enumerate(specs):
            wall_now = _sync_wall(device, use_ddp)
            rem_s = max(30.0, total_cap_s - wall_now - cal_reserve_s)
            rem_share = sum(shares[m_i:])
            m_budget_s = rem_s * (shares[m_i] / max(1e-6, rem_share))
            m_extra_dirs = (
                partition_subsets_for_member(extra_disc, member_idx=m_i, n_members=K)
                if (extra_disc and extra_disc.get("subsets") and not is_smoke)
                else []
            )
            out_sub = os.path.join(args.out, spec["subdir"])
            if spec["arch"] == "inkling_wide12":
                mcfg, msum = MT.train_inkling_wide12_member(
                    member_idx=m_i, spec=spec, args=args, ctok=ctok, tagger=tagger,
                    toks=toks, cats_mmap=cats_mmap, offs=offs, p_inc=p_inc, repo_ids=repo_ids,
                    shard_of=shard_of, eff_shards=eff_shards, sess_hashes=sess_hashes,
                    train_excl_set=train_excl_set, hold_repos_set=hold_repos_set,
                    train_res1_repos_set=train_res1_repos_set, oh_sys_block=oh_sys_block,
                    val_eval_docs=val_eval_docs, seen_eval_docs=seen_eval_docs,
                    base_stages=base_stages, w_reply=w_reply, w_tc_shell=w_tc_shell,
                    anneal_min=anneal_min, surf_rows_all=surf_rows_all,
                    tag_extra_fn=tag_extra_doc, extra_dirs=m_extra_dirs,
                    extra_disc=extra_disc, n_members=K,
                    member_budget_s=m_budget_s, member_max_steps=int(args.max_steps),
                    out_subdir=out_sub, rank=rank, world=world, device=device, clock_mod=clock,
                )
            else:
                mcfg, msum = MT.train_mhgau_softcap_member(
                    member_idx=m_i, spec=spec, args=args, ctok=ctok, tagger=tagger,
                    toks=toks, cats_mmap=cats_mmap, offs=offs, p_inc=p_inc, repo_ids=repo_ids,
                    shard_of=shard_of, eff_shards=eff_shards, sess_hashes=sess_hashes,
                    train_excl_set=train_excl_set, hold_repos_set=hold_repos_set,
                    train_res1_repos_set=train_res1_repos_set, oh_sys_block=oh_sys_block,
                    val_eval_docs=val_eval_docs, seen_eval_docs=seen_eval_docs,
                    base_stages=base_stages, w_reply=w_reply, w_tc_shell=w_tc_shell,
                    anneal_min=anneal_min, surf_rows_all=surf_rows_all,
                    tag_extra_fn=tag_extra_doc, extra_dirs=m_extra_dirs,
                    extra_disc=extra_disc, n_members=K,
                    member_budget_s=m_budget_s, member_max_steps=int(args.max_steps),
                    out_subdir=out_sub, rank=rank, world=world, device=device, clock_mod=clock,
                )
            member_cfgs.append({"subdir": spec["subdir"], "arch": spec["arch"]})
            member_summaries.append(msum)
            if use_ddp:
                dist.barrier()
            if msum.get("clock_exhausted"):
                break

        # 6. Distributed 3-Stage 2-Fold Repo-Disjoint OOF Ensemble Calibration
        val_repo_ids = [int(repo_ids[d]) if d < len(repo_ids) else int(d) for d in val_eval_docs]
        cal_summary, _cal_tensors = EC.fit_3stage_oof_calibration(
            out_dir=args.out,
            member_specs=member_cfgs,
            ctok=ctok,
            toks=toks,
            cats_mmap=cats_mmap,
            offs=offs,
            val_eval_docs=val_eval_docs,
            doc_repos=val_repo_ids,
            rank=rank,
            world=world,
            device=device,
            enable_stage3=bool(args.cal_stage3),
        )

        if rank == 0:
            cfg_out = {
                "preset": resolved_preset,
                "context": int(T_final),
                "tokenizer_path": tok_src_path,
                "members": member_cfgs,
                "ensemble": {
                    "weights": cal_summary["weights"],
                    "inv_taus": cal_summary["inv_taus"],
                    "beta_geo": cal_summary["beta_geo"],
                },
                "calibration": cal_summary,
                "train_summary": member_summaries,
                "total_wall_s": round(time.perf_counter() - _T0_WALL, 2),
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[exp18_xfamily_v2 DONE] wall={time.perf_counter()-_T0_WALL:.1f}s "
                f"weights={cal_summary['weights']} inv_taus={cal_summary['inv_taus']} "
                f"beta_geo={cal_summary['beta_geo']}",
                flush=True,
            )
        if use_ddp:
            dist.barrier()
    finally:
        if meta_scanner is not None:
            try:
                meta_scanner.close()
            except Exception:
                pass
        if retok_tmp_dir is not None:
            DS._cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


def main():
    _run_main()


if __name__ == "__main__":
    main()
