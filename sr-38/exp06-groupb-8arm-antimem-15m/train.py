"""Group B Pure-Static Anti-Memorization Trainer (`sr-38/exp06`).

Supports two clean pure-static modes (ZERO copy/pointer/RenderCopy/TTA, `0.0s` eval overhead):
  1. `--groupb_8arm_screen 1` (default for `[B][15m]`): runs 8 orthogonal Group B arms in parallel
     across 8xH100 (`world=1` per GPU) on an identical zero-leakage repo-stratified `/data/train`
     subset (~20M CopyTikTok tokens -> ~6.5 epochs in 420s), reports matched-epoch AND equal-wall
     results + paired repo-level bootstrap 95% CIs, and exports the winning pure-static checkpoint.
  2. `--groupb_8arm_screen 0` (for `[B][60m]` & `[B][unlimited]`): full-corpus 8xH100 DDP training
     of pure-static Hybrid GAU+SwiGLU (`24L x 1024D`) with the winning Group B anti-memorization
     stack (`RepoSlug-Equiv`, `DropVal`, `Logit Soft-Capping + ZClip`, `Active Spherical-PMA`,
     `Top-Down LLRD + Head Soft S&P`) + Cooldown SWA.
"""
import os

# Per-rank isolated /tmp JIT caches BEFORE importing torch/triton to avoid GPFS lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
import shutil
import sys
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist

try:
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.recompile_limit = 64
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

import cuda_kernels as CK
import data_utils as DU
import groupb_antimem as GB
import model as M
import optim_zero1 as OZ
import screen_groupb as SG

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)

    # Mode switch: 1 = `[B][15m]` 8-arm parallel-GPU screen; 0 = full-corpus 8xH100 DDP
    ap.add_argument("--groupb_8arm_screen", type=int, default=1)
    ap.add_argument("--arm_id", type=int, default=0)

    # `[B][15m]` 8-Arm Screen hyperparameters (16L x 768D ~182M params, 1 GPU/arm, ~6.5 epochs in 420s)
    ap.add_argument("--screen_layers", type=int, default=16)
    ap.add_argument("--screen_hidden", type=int, default=768)
    ap.add_argument("--screen_mlp_dim", type=int, default=1536)
    ap.add_argument("--screen_heads", type=int, default=12)
    ap.add_argument(
        "--screen_window_schedule",
        type=str,
        default="1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,2048,4096,8192,-1",
    )
    ap.add_argument("--screen_seq_len", type=int, default=8192)
    ap.add_argument("--screen_batch", type=int, default=4)
    ap.add_argument("--screen_ce_chunk", type=int, default=8192)
    ap.add_argument("--screen_eval_seq_len", type=int, default=32768)
    ap.add_argument("--screen_subset_src_toks", type=int, default=40_000_000)
    ap.add_argument("--screen_val_docs", type=int, default=160)
    ap.add_argument("--screen_seen_docs", type=int, default=80)
    ap.add_argument("--screen_tok_fit_docs", type=int, default=1600)
    ap.add_argument("--screen_train_secs", type=float, default=420.0)
    ap.add_argument("--screen_swa_start", type=float, default=0.78)
    ap.add_argument("--screen_hard_cap_s", type=float, default=660.0)

    # Full-corpus 8xH100 DDP architecture & Group B flags (used when `--groupb_8arm_screen 0`)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument(
        "--window_schedule",
        type=str,
        default="1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,2048,4096,8192,-1",
    )
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=24)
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

    # Group B anti-memorization knobs for full-corpus DDP runs
    ap.add_argument("--slug_p", type=float, default=0.0)
    ap.add_argument("--slug_start_ep", type=int, default=1)
    ap.add_argument("--slug_stop_t", type=float, default=0.78)
    ap.add_argument("--dropval_p", type=float, default=0.0)
    ap.add_argument("--dropval_anneal_start", type=float, default=0.60)
    ap.add_argument("--dropval_anneal_end", type=float, default=0.90)
    ap.add_argument("--logit_softcap", type=float, default=0.0)
    ap.add_argument("--zclip_z", type=float, default=0.0)
    ap.add_argument("--zclip_alpha", type=float, default=0.97)
    ap.add_argument("--zclip_warmup", type=int, default=20)
    ap.add_argument("--use_pma", type=int, default=0)
    ap.add_argument("--pma_max_snaps", type=int, default=3)
    ap.add_argument("--pma_mom_damp", type=float, default=0.50)
    ap.add_argument("--pma_stop_t", type=float, default=0.78)
    ap.add_argument("--topdown_llrd", type=int, default=0)
    ap.add_argument("--llrd_min_mul", type=float, default=0.50)
    ap.add_argument("--llrd_head_mul", type=float, default=0.50)
    ap.add_argument("--llrd_embed_mul", type=float, default=0.50)
    ap.add_argument("--head_sp_alpha", type=float, default=0.0)

    # Shared schedule, tokenizer, and loss weighting flags
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--wsd_decay", type=float, default=0.75)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.02)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--tier_a_frac", type=float, default=0.88)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--fix_res0_norm", type=int, default=1)
    ap.add_argument("--meta_timeout_s", type=float, default=120.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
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
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--train_seconds", type=float, default=2800.0)
    return ap.parse_args()


def _run_full_ddp(args, rank: int, world: int, device: torch.device):
    """Full-corpus 8xH100 DDP pure-static trainer (`--groupb_8arm_screen 0`, for `[B][60m]`/`[B][unlimited]`)."""
    t0_all = time.perf_counter()
    use_ddp = dist.is_initialized() and world > 1
    T = int(args.seq_len)
    B = int(args.batch)
    bl = max(1, B // world)
    N_loc = bl * T
    w_sched = [int(x) for x in args.window_schedule.split(",") if x.strip()]

    # Step 0: Synthetic 1-step peak `(T, B)` OOM/kernel smoke BEFORE CPU tokenization (KNOWN_FAILURES #7)
    if device.type == "cuda":
        smoke_cfg = {
            "vocab": int(args.target_vocab), "hidden": int(args.hidden), "layers": int(args.layers),
            "heads": int(args.heads), "kv_heads": int(args.kv_heads), "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim), "rope_dim": int(args.rope_dim), "rope_theta": float(args.rope_theta),
            "mlp_dim": int(args.mlp_dim), "eps": 1e-6, "seq_len": T, "eos_id": 0, "bos_id": 1, "eot_id": -1,
            "window_pattern": args.window_pattern, "short_window": int(args.short_window), "window_schedule": w_sched,
            "unet_skips": bool(args.unet_skips), "global_shift_nope": bool(args.global_shift_nope),
            "diag_beta_low": float(args.diag_beta_low), "diag_beta_high": float(args.diag_beta_high),
            "use_ctw_isocopy": bool(args.use_ctw_isocopy), "use_holo": bool(args.use_holo),
            "use_lexmix_v": bool(args.use_lexmix_v), "use_ssmax": bool(args.use_ssmax),
            "use_ptr_sink": bool(args.use_ptr_sink), "use_recency": bool(args.use_recency),
            "use_lexsym_init": bool(args.use_lexsym_init), "s_iso_init": float(args.s_iso_init),
            "ctw0_diag_init": float(args.ctw0_diag_init), "ctw0_bias_init": float(args.ctw0_bias_init),
            "holo_gammas": [float(x) for x in args.holo_gammas.split(",") if x.strip()],
            "atom_init": float(args.atom_init), "dropval_p": float(args.dropval_p),
            "logit_softcap": float(args.logit_softcap),
        }
        sm = M.MHGAU(smoke_cfg).to(device)
        sopt = OZ.ShardedSplitMuonH(sm, rank=rank, world=world, zclip_z=float(args.zclip_z))
        sws = CK.DenseBF16CEWorkspace(min(int(args.ce_chunk), N_loc), int(args.target_vocab), int(args.hidden), device, world=world)
        rc, rs = M.rope_tables(T, int(args.rope_dim), float(args.rope_theta), device)
        s_ids = torch.randint(2, int(args.target_vocab), (N_loc,), device=device)
        s_tgt = torch.randint(2, int(args.target_vocab), (N_loc,), device=device)
        s_cu = torch.arange(0, N_loc + 1, T, dtype=torch.int32, device=device)
        s_dk = torch.ones(N_loc, dtype=torch.bool, device=device); s_dk[::T] = False
        s_pos = torch.arange(T, device=device).repeat(bl)
        s_w = torch.ones(N_loc, dtype=torch.float32, device=device)
        s_hw = []
        sopt.zero_grads()
        sh = sm.hidden(s_ids, rc.index_select(0, s_pos), rs.index_select(0, s_pos), s_dk, s_cu, T,
                       bf16_layer_views=sopt.bf16_layer_views, w_ve_all_leaf=sopt.w_ve_all_leaf)
        sloss = CK.FusedDenseBF16CE.apply(
            sh, sopt.head_act, s_tgt, s_w, s_w, s_w.sum(), None, 1.0, sws, sopt.g_head_sh, s_hw,
            torch.zeros(2, device=device), None, 0.0, True, float(args.logit_softcap),
        )
        sloss.backward()
        sopt.step(0.0, 0.0, sws.gW_fp32_pad, s_hw)
        torch.cuda.synchronize(device)
        del sm, sopt, sws, rc, rs, s_ids, s_tgt, s_cu, s_dk, s_pos, s_w, sh, sloss
        gc.collect()
        torch.cuda.empty_cache()
        if rank == 0:
            print(f"[ddp] peak (T={T}, bl={bl}) 1-step synthetic smoke PASSED in {time.perf_counter()-t0_all:.1f}s", flush=True)

    # Step 1: Fit CopyTikTok + parallel retokenization + pretagging on `/data/train`
    src_toks, src_offs = DU.load_source_tokens(args.data)
    src_dec = DU.SourceDecoder(M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json")))
    meta_scanner = DU.AsyncMetadataScanner(args.data, len(src_offs), timeout_s=float(args.meta_timeout_s)) if rank == 0 else None

    if rank == 0:
        ctok = DU.fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=int(args.target_vocab),
            fit_docs=int(args.tok_fit_docs),
            seed=int(args.seed),
            slice_toks=int(args.tok_fit_slice_toks),
            max_mb=float(args.tok_fit_max_mb),
            tc_frac=float(args.tok_fit_tc_frac),
        )
        os.makedirs(args.out, exist_ok=True)
        ctok.save(os.path.join(args.out, "custom_tok.json"))
    if use_ddp:
        dist.barrier()
    ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))

    toks, offs, doc_indices, retok_dir, retok_info = DU.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    eos_id, bos_id = int(ctok.eos_id), int(ctok.bos_id)
    eot_id = int(ctok.token_to_id("<|eot_id|>") or -1)
    V = int(ctok.vocab_size)
    tagger_local = DU.ToolArgsTokenTagger(ctok)
    phi_arr = tagger_local.phi_arr
    cats_mmap, pretag_s = DU.pretag_corpus_parallel(
        toks, offs, tagger_local, eos_id, retok_dir, rank, world, use_ddp
    )

    if rank == 0:
        meta_raw, ms, merr = meta_scanner.join()
        print(f"[ddp] metadata scan: {ms:.1f}s ok={meta_raw is not None} err={merr}; pretag={pretag_s:.1f}s", flush=True)
        if meta_raw is not None and len(doc_indices) < len(src_offs):
            r_all, rp_all, in_all = meta_raw
            meta_obj = (
                r_all[doc_indices],
                [rp_all[int(i)] for i in doc_indices],
                [in_all[int(i)] for i in doc_indices],
            )
        else:
            meta_obj = meta_raw
    else:
        meta_obj = None

    if use_ddp:
        box = [meta_obj]
        dist.broadcast_object_list(box, src=0)
        meta_obj = box[0]

    try:
        prompt_hashes, sess_hashes, shard_ids, n_uniq_prompts, eff_shards = DU.compute_prompt_hashes_and_shards(
            toks, offs, tagger_local, n_shards=int(args.stratify_shards), seed=int(args.seed)
        )
        holdout_docs = DU.pick_unseen_holdout_docs(offs, meta_obj, prompt_hashes, k_holdout=160, seed=int(args.seed), seq_len=T)
        holdout_set = set(holdout_docs)
        p_inc, repo_ids, sel_stats = DU.compute_selection_plan(
            offs, meta_obj, prompt_hashes, holdout_set,
            T=T, one_win_per_sess=bool(args.one_win_per_sess),
            tier_a_frac=float(args.tier_a_frac), repo_alpha=float(args.repo_alpha),
            res0_rel=float(args.res0_rel), dup_rel=float(args.dup_rel),
            fix_res0_norm=bool(args.fix_res0_norm),
        )
        resampler = DU.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=int(args.seed))
        repo_slug_equiv = GB.RepoSlugEquiv(ctok, toks, eos_id=eos_id) if float(args.slug_p) > 0.0 else None
        if rank == 0 and repo_slug_equiv is not None:
            print(f"[ddp] {repo_slug_equiv.summary()}", flush=True)

        epoch_cache = {}
        def _pack_fn(cur_T: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, cur_T, shard_ids, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess), ctx_warmup=0, epoch=ep, layer_windows=w_sched,
            )

        loader = DU.StageLoader(
            toks, cats_mmap, T=T, B=B, rank=rank, world=world,
            data_seed=int(args.seed), bos_id=bos_id, eos_id=eos_id,
            work_match_block=int(args.work_match_block),
            epoch_cache=epoch_cache, pack_fn=_pack_fn,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            repo_slug_equiv=repo_slug_equiv, slug_p=float(args.slug_p), slug_start_ep=int(args.slug_start_ep),
        )

        torch.manual_seed(int(args.seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.seed))

        model_cfg = {
            "vocab": V, "hidden": int(args.hidden), "layers": int(args.layers),
            "heads": int(args.heads), "kv_heads": int(args.kv_heads), "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim), "rope_dim": int(args.rope_dim), "rope_theta": float(args.rope_theta),
            "mlp_dim": int(args.mlp_dim), "eps": 1e-6, "seq_len": T, "eos_id": eos_id, "bos_id": bos_id, "eot_id": eot_id,
            "window_pattern": args.window_pattern, "short_window": int(args.short_window), "window_schedule": w_sched,
            "unet_skips": bool(args.unet_skips), "global_shift_nope": bool(args.global_shift_nope),
            "diag_beta_low": float(args.diag_beta_low), "diag_beta_high": float(args.diag_beta_high),
            "use_ctw_isocopy": bool(args.use_ctw_isocopy), "use_holo": bool(args.use_holo),
            "use_lexmix_v": bool(args.use_lexmix_v), "use_ssmax": bool(args.use_ssmax),
            "use_ptr_sink": bool(args.use_ptr_sink), "use_recency": bool(args.use_recency),
            "use_lexsym_init": bool(args.use_lexsym_init), "s_iso_init": float(args.s_iso_init),
            "ctw0_diag_init": float(args.ctw0_diag_init), "ctw0_bias_init": float(args.ctw0_bias_init),
            "holo_gammas": [float(x) for x in args.holo_gammas.split(",") if x.strip()],
            "atom_init": float(args.atom_init), "dropval_p": 0.0,
            "logit_softcap": float(args.logit_softcap),
        }
        model = M.MHGAU(model_cfg).to(device)
        opt = OZ.ShardedSplitMuonH(
            model, rank=rank, world=world,
            momentum=0.95, beta1=0.9, beta2=0.98, muon_beta2=0.95,
            horizon_b2=bool(args.horizon_b2), max_grad_norm=1.0, mom_warm_steps=200,
            wd_emb=float(args.wd_emb), zclip_z=float(args.zclip_z),
            zclip_alpha=float(args.zclip_alpha), zclip_warmup=int(args.zclip_warmup),
        )
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()
            opt.warmup_compiled_helpers()

        ce_ws = CK.DenseBF16CEWorkspace(min(int(args.ce_chunk), N_loc), V, int(args.hidden), device, world=world)
        rope_cos, rope_sin = M.rope_tables(T, int(args.rope_dim), float(args.rope_theta), device)
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, args.w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
        has_conj = (int(np.sum(phi_arr >= 0)) > 0) and (float(args.beta_conj_max) > 0.0)

        base_scale = (512.0 / float(args.hidden)) ** 0.5 * float(args.lr_mult)
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
        logit_softcap = float(args.logit_softcap)

        pma = GB.SphericalPMAManager(int(args.pma_max_snaps), float(args.pma_mom_damp)) if args.use_pma else None
        swa = GB.CooldownSWA(spherical_2d=True)
        last_swa_t = -1.0
        swa_start_t = float(args.swa_start)
        swa_interval = (1.0 - swa_start_t) / 12.0
        applied_llrd = False
        applied_sp_eps = set()
        recorded_pma_marks = set()
        llrd_muls = None
        if args.topdown_llrd:
            L = int(args.layers)
            top_start = (2 * L) // 3
            llrd_muls = [
                1.0 if l < top_start else 1.0 - (1.0 - float(args.llrd_min_mul)) * float(l - top_start + 1) / float(max(1, L - top_start))
                for l in range(L)
            ]

        t_loop0 = time.perf_counter()
        train_budget_s = float(args.train_seconds)
        max_steps = int(args.max_steps) if int(args.max_steps) > 0 else 10_000_000
        step = 0
        args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)
        head_works = []
        ep_steps_est = max(1, loader.n_ep_steps)
        prev_ep_int = 0

        try:
            while step < max_steps:
                elapsed = time.perf_counter() - t_loop0
                if use_ddp:
                    el_t = torch.tensor([elapsed], dtype=torch.float64, device=device)
                    dist.broadcast(el_t, src=0)
                    elapsed = float(el_t.item())
                if elapsed >= train_budget_s:
                    break
                t_frac = min(1.0, elapsed / max(1.0, train_budget_s))
                ep_float = float(step) / float(ep_steps_est)
                ep_int = int(ep_float)

                if repo_slug_equiv is not None:
                    loader.slug_active_flag[0] = (t_frac < float(args.slug_stop_t))

                if ep_int > prev_ep_int:
                    prev_ep_int = ep_int
                    if pma is not None and ep_int >= 2 and t_frac < float(args.pma_stop_t):
                        pma.record_snapshot(model, opt)
                        pma.merge_into_live(model, opt)
                    if args.topdown_llrd and (not applied_llrd) and ep_int >= 1:
                        opt.set_layer_lr_scales(llrd_muls, float(args.llrd_head_mul), float(args.llrd_embed_mul))
                        applied_llrd = True
                    if float(args.head_sp_alpha) > 0.0 and ep_int in (2, 3, 4) and ep_int not in applied_sp_eps and t_frac < 0.78:
                        opt.apply_head_shrink_perturb(alpha=float(args.head_sp_alpha), seed=int(args.seed) + 5000 + ep_int)
                        applied_sp_eps.add(ep_int)

                if pma is not None and ep_float >= 1.50 and t_frac < float(args.pma_stop_t):
                    ep_rem = ep_float - ep_int
                    for q in (0.50, 0.75):
                        if ep_rem >= q and (ep_int, q) not in recorded_pma_marks:
                            recorded_pma_marks.add((ep_int, q))
                            pma.record_snapshot(model, opt)

                lr_cur, af_cur, mom_cd_cur = DU.clock_wsd_schedule(
                    step, t_frac, peak_lr, warmup_steps=int(args.warmup_steps),
                    wsd_decay=float(args.wsd_decay), min_lr_frac=float(args.min_lr_frac),
                    anneal_start=float(args.anneal_start), anneal_min=float(args.anneal_min),
                    mom_cooldown=bool(args.mom_cooldown),
                )
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

                if float(args.dropval_p) > 0.0:
                    a0, a1 = float(args.dropval_anneal_start), float(args.dropval_anneal_end)
                    model.dropval_p = (
                        float(args.dropval_p) if t_frac <= a0
                        else (0.0 if t_frac >= a1 else float(args.dropval_p) * (1.0 - (t_frac - a0) / max(1e-6, a1 - a0)))
                    )
                else:
                    model.dropval_p = 0.0

                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = loader.next(device)
                if t_frac <= args.anneal_start:
                    af_dead, af_src = 1.0, 1.0
                else:
                    ap = min(1.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start))
                    af_dead = 1.0 - 0.75 * ap
                    af_src = 1.0 - 0.50 * ap
                p_cal = min(1.0, max(0.0, (t_frac - args.wsd_decay) / max(1e-6, 1.0 - args.wsd_decay)))
                w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
                w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
                beta_conj_cur = float(args.beta_conj_max) * (1.0 - p_cal) if has_conj else 0.0

                c_idx = cat_tgt.long()
                vf = valid.to(torch.float32)
                w_tot = (
                    af_dead * w_dead_lut.index_select(0, c_idx)
                    + af_cur * w_ctx_lut.index_select(0, c_idx)
                    + af_src * w_src_lut.index_select(0, c_idx)
                    + w6_cur * w_synth_lut.index_select(0, c_idx)
                    + w7_cur * w_copy_lut.index_select(0, c_idx)
                ) * vf
                w_sum = w_tot.sum()
                w_work = dist.all_reduce(w_sum, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf
                conj_tgt = None
                if beta_conj_cur > 0.0:
                    c_phi = phi_lut_gpu.index_select(0, tgt)
                    c_elig = valid & conj_cat_lut.index_select(0, c_idx) & (c_phi >= 0)
                    conj_tgt = torch.where(c_elig, c_phi, torch.full_like(c_phi, -1))

                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

                model.train()
                opt.zero_grads()
                head_works.clear()
                if use_direct_leaf:
                    h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local,
                                     bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_leaf)
                else:
                    h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                loss = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask, w_sum, w_work, 1.0,
                    ce_ws, opt.g_head_sh, head_works, args_stats_out, conj_tgt, beta_conj_cur, True, logit_softcap,
                )
                loss.backward()
                if not use_direct_leaf:
                    for l_idx, blk in enumerate(model.layers):
                        w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                        w_uvqk_leaf.grad = torch.cat([blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0)
                        wo_leaf.grad = blk.w_o.weight.grad
                        if blk.mlp_dim > 0 and w_gu_leaf is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                            w_down_leaf.grad = blk.w_down.weight.grad
                    if opt.w_ve_all_leaf is not None:
                        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                    for p in opt.muon_params:
                        p.grad = None
                opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=1.0)
                step += 1

                if t_frac >= swa_start_t and (last_swa_t < 0.0 or (t_frac - last_swa_t) >= swa_interval):
                    last_swa_t = t_frac
                    swa.update(model, opt)

                if rank == 0 and (step % max(1, int(args.log_every)) == 0 or step == 1):
                    print(f"[ddp] step={step:5d} ep={ep_float:4.2f} t={t_frac:4.2f} el={elapsed:6.1f}s loss={float(loss.detach().item()):.4f}", flush=True)
        finally:
            loader.stop()

        opt.sync_fp32_to_model()
        final_sd = SG._state_dict_compact(model) if rank == 0 else None
        if swa.n >= 2:
            swa.apply_to_model(model)
        swa_sd = SG._state_dict_compact(model) if (rank == 0 and swa.n >= 2) else None

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if use_ddp:
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            # Internal unseen-repo resolved=1 holdout gate: pick better of `final` vs `Cooldown SWA`
            tok_byte_len = np.zeros(V, dtype=np.uint16)
            for tid in range(V):
                if tid == eos_id or tid == bos_id:
                    tok_byte_len[tid] = 0
                else:
                    try:
                        tok_byte_len[tid] = min(65535, len(ctok.decode([tid]).encode("utf-8", "ignore")))
                    except Exception:
                        tok_byte_len[tid] = 1

            def _mk_eval_docs(idx_list, max_n):
                out_d = []
                for s_i in idx_list[:max_n]:
                    a, b = int(offs[s_i, 0]), int(offs[s_i, 1])
                    if b - a < 16:
                        continue
                    arr = np.asarray(toks[a:b], dtype=np.int32)
                    cats = np.asarray(cats_mmap[a:b], dtype=np.uint8)
                    r_name = meta_obj[1][s_i] if (meta_obj is not None and meta_obj[1][s_i]) else f"doc_{s_i}"
                    out_d.append({"ids": arr, "cats": cats, "bytes": tok_byte_len[arr], "repo": r_name})
                return out_d

            if meta_obj is not None:
                u_cands = [i for i in holdout_docs if int(meta_obj[0][i]) == 1] or list(holdout_docs)
                s_cands = [i for i in range(len(offs)) if i not in holdout_set and int(meta_obj[0][i]) == 1]
            else:
                u_cands = list(holdout_docs)
                s_cands = [i for i in range(len(offs)) if i not in holdout_set]

            max_ev = 2 if (int(args.max_steps) > 0 and int(args.max_steps) <= 8 and device.type != "cuda") else 120
            u_docs = _mk_eval_docs(u_cands, max_ev)
            s_docs = _mk_eval_docs(s_cands[:: max(1, len(s_cands) // max(1, min(60, max_ev)))], min(60, max_ev))

            chosen_tag = "final"
            chosen_sd = final_sd
            holdout_report = {"steps": int(step), "swa_n": int(swa.n)}
            if u_docs:
                model.load_state_dict(final_sd, strict=True)
                u_fin = GB.decomposed_eval_docs(model, u_docs, device, max_seq=T, chunk_toks=4096, logit_softcap=logit_softcap)
                s_fin = GB.decomposed_eval_docs(model, s_docs, device, max_seq=T, chunk_toks=4096, logit_softcap=logit_softcap) if s_docs else None
                holdout_report["final"] = {
                    "unseen_args_bpb": u_fin["args_bpb"], "unseen_synth_bpb": u_fin["args_synth_bpb"],
                    "unseen_copy_bpb": u_fin["args_copy_bpb"],
                    "seen_args_bpb": s_fin["args_bpb"] if s_fin else float("nan"),
                    "gap": (u_fin["args_bpb"] - s_fin["args_bpb"]) if s_fin else float("nan"),
                }
                print(
                    f"[ddp] holdout FINAL: unseen={u_fin['args_bpb']:.5f} (syn={u_fin['args_synth_bpb']:.5f} cpy={u_fin['args_copy_bpb']:.5f}) "
                    f"seen={holdout_report['final']['seen_args_bpb']:.5f} gap={holdout_report['final']['gap']:+.5f}",
                    flush=True,
                )
                if swa_sd is not None:
                    model.load_state_dict(swa_sd, strict=True)
                    u_swa = GB.decomposed_eval_docs(model, u_docs, device, max_seq=T, chunk_toks=4096, logit_softcap=logit_softcap)
                    s_swa = GB.decomposed_eval_docs(model, s_docs, device, max_seq=T, chunk_toks=4096, logit_softcap=logit_softcap) if s_docs else None
                    holdout_report["swa"] = {
                        "unseen_args_bpb": u_swa["args_bpb"], "unseen_synth_bpb": u_swa["args_synth_bpb"],
                        "unseen_copy_bpb": u_swa["args_copy_bpb"],
                        "seen_args_bpb": s_swa["args_bpb"] if s_swa else float("nan"),
                        "gap": (u_swa["args_bpb"] - s_swa["args_bpb"]) if s_swa else float("nan"),
                    }
                    print(
                        f"[ddp] holdout SWA(n={swa.n}): unseen={u_swa['args_bpb']:.5f} (delta={u_swa['args_bpb']-u_fin['args_bpb']:+.5f}) "
                        f"seen={holdout_report['swa']['seen_args_bpb']:.5f} gap={holdout_report['swa']['gap']:+.5f}",
                        flush=True,
                    )
                    if u_swa["args_bpb"] < u_fin["args_bpb"]:
                        chosen_tag = "swa"
                        chosen_sd = swa_sd
            holdout_report["chosen"] = chosen_tag

            os.makedirs(args.out, exist_ok=True)
            torch.save(chosen_sd, os.path.join(args.out, "model.pt"))
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model": model_cfg,
                        "dyn_eval": {"enabled": False, "lr_head": 0.0},
                        "pointer": "",
                        "rc_bonus": "",
                    },
                    f,
                    indent=2,
                )
            with open(os.path.join(args.out, "ddp_holdout_report.json"), "w", encoding="utf-8") as f:
                json.dump(holdout_report, f, indent=2)
            print(f"[ddp] saved pure-static ({chosen_tag}) checkpoint -> {args.out} (steps={step}, total {time.perf_counter()-t0_all:.1f}s)", flush=True)
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if rank == 0 and retok_dir:
            DU._cleanup_retok_dir(retok_dir, rank)


def main():
    args = parse()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if world > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        kw = {"timeout": datetime.timedelta(seconds=600)}
        if backend == "nccl":
            kw["device_id"] = device
        dist.init_process_group(backend, **kw)

    if int(args.groupb_8arm_screen) == 1:
        SG.run_groupb_8arm_screen(args, rank, world, device)
    else:
        _run_full_ddp(args, rank, world, device)


if __name__ == "__main__":
    main()
