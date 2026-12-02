"""Group B (`sr-25`) Pure-Static Data-Efficiency & Control-Conditioning Trainer (`[B][15m-sub10] -> [B][60m] -> [B][6h]`):
- Trunk: Pure-static Gen-10 Hopper SM90 Parallel-Scan `Holo-PPM*` + `AtomBridge` + `LexMix-V` + `IsoCTW` U-GAU (`0.0 s` extra eval cost)
- Pillar 1 (`AgentBOS-CTRL` + `InteriorSinkBOS` + `EvalSinkBOS`): Compile-away 8-slot outcome/source/scaffold BOS sink conditioning (`[V..V+7]`)
- Pillar 2 (Dynamic `RankExtraPool`): Zero-hardcode `extra/` scaffold/tool-schema compatibility tiering + command-alias canonicalization + annealed `p_extra(t)`
- Pillar 3 (`orphan_damp` + `lexical` surface rows + `emb_drop` + `emb_wd` + Cooldown SWA): Anti-memorization & folded inference calibration
- Instrumentation: Equal-token (`--eval_at_mtoks`) + equal-wall `mem_gap_bpb = val_unseen_bpb - train_seen_bpb` on `resolved=1` `/data/train` splits
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import cuda_kernels as CK
import eval_utils as EU
import extra_stream as ES
import lexical
import model as M
import optim_zero1 as OZ
import packing_loader as PL
import repo_cpe as RC
import setup_fast as SF

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="dev")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--seed_offset", type=int, default=0)
    # Pure-Static Trunk (`Deep-24L`: `L=24, D=1024, mlp_dim=2560` `457M` zero-pad SM90 sharding for `[B][60m] <= 3600s`)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2560)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", default="SSSL")
    ap.add_argument("--window_schedule", default="1024,2048,4096,2048,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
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
    ap.add_argument("--ctw0_diag_init", type=float, default=0.50)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # Schedule & Optimizer
    ap.add_argument("--lr_mult", type=float, default=0.85)
    ap.add_argument("--lr_schedule", default="linear", choices=("linear", "air"))
    ap.add_argument("--air_k", type=float, default=8.0)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--swa_start", type=float, default=0.72)
    ap.add_argument("--swa_every", type=int, default=4)
    ap.add_argument("--pema_start", type=float, default=0.15)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--pema_gammas", default="1.94,6.94")
    # Tokenizer & Selection
    ap.add_argument("--fit_vocab", type=int, default=32768)
    ap.add_argument("--fit_docs", type=int, default=3600)
    ap.add_argument("--fit_slice_toks", type=int, default=4096)
    ap.add_argument("--fit_max_mb", type=float, default=64.0)
    ap.add_argument("--fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_body_macros", type=int, default=8)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--work_match_block", type=int, default=64)
    # Base Category Weights + HomoConj + TF-MTP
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
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Group B Anti-Memorization + `AgentBOS-CTRL` + Dynamic `ExtraStream` Stack
    ap.add_argument("--extra_stream", type=int, default=1)
    ap.add_argument("--extra_p_max", type=float, default=-1.0)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.78)
    ap.add_argument("--extra_reservoir", type=int, default=512)
    ap.add_argument("--agent_bos_ctrl", type=int, default=1)
    ap.add_argument("--n_ctrl_bos", type=int, default=8)
    ap.add_argument("--interior_sink_bos", type=int, default=1)
    ap.add_argument("--eval_sink_bos", type=int, default=1)
    ap.add_argument("--use_repocpe", type=int, default=0)
    ap.add_argument("--cpe_kappa_same", type=float, default=2.0)
    ap.add_argument("--cpe_alpha_same", type=float, default=0.50)
    ap.add_argument("--cpe_r0", type=int, default=3)
    ap.add_argument("--cpe_kappa_cross", type=float, default=24.0)
    ap.add_argument("--cpe_alpha_cross", type=float, default=0.30)
    ap.add_argument("--cpe_floor_copy", type=float, default=0.85)
    ap.add_argument("--cpe_floor_synth", type=float, default=0.25)
    ap.add_argument("--cpe_floor_ctx", type=float, default=0.10)
    ap.add_argument("--use_selfrho", type=int, default=0)
    ap.add_argument("--beta_cp", type=float, default=0.0)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--surface_embed", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--surface_variant", type=int, default=0)
    ap.add_argument("--emb_drop", type=float, default=0.04)
    ap.add_argument("--emb_drop_off", type=float, default=1.0)
    ap.add_argument("--emb_wd", type=float, default=0.015)
    ap.add_argument("--adamc", type=int, default=1)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    # Memorization-Gap Probes, `[B][60m]` Full-Corpus Default (`--sub10_proxy 0`), & Wall-Clock Controller (`3440s` + `~42s` score)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    ap.add_argument("--holdout_docs", type=int, default=48)
    ap.add_argument("--seen_probe_docs", type=int, default=24)
    ap.add_argument("--eval_at_mtoks", default="500,1000,1500,2000,2350")
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=3440.0)
    ap.add_argument("--post_reserve_s", type=float, default=26.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=250)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def main():
    t_wall0 = time.perf_counter()
    args = parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world > 1
    smoke_mode = (0 < args.max_steps <= 16 and args.seq_len < 8192)

    # Launch Rank-0 C++ Arrow streaming metadata scan BEFORE `dist.init_process_group` so NCCL + compile overlap with gzip!
    train_dir = os.path.join(args.data, "train")
    meta_scanner = None
    src_toks_pre = None
    src_offs_pre = None
    if rank == 0:
        src_toks_pre, src_offs_pre = SF.load_source_tokens(train_dir)
        scan_max_lines = (
            min(len(src_offs_pre), max(256, args.max_steps * args.batch * 12))
            if smoke_mode
            else len(src_offs_pre)
        )
        meta_scanner = SF.AsyncMetadataScanner(
            train_dir, len(src_offs_pre), timeout_s=float(args.meta_timeout_s), max_lines=scan_max_lines
        )

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if use_ddp:
            dist.init_process_group(
                "nccl", device_id=device, timeout=datetime.timedelta(seconds=360)
            )
    else:
        device = torch.device("cpu")
        if use_ddp:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=360))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.compile and device.type == "cuda":
        OZ.compile_optim_helpers()
    M.get_fa3_caps(args.heads, args.kv_heads, args.head_dim)

    env_budget = float(
        os.environ.get("NANOTB_TRAIN_SECONDS")
        or os.environ.get("NANOTB_BUDGET_SECONDS")
        or 0.0
    )
    eff_target_wall = float(args.target_train_wall)
    if env_budget > 0.0:
        eff_target_wall = min(eff_target_wall, max(45.0, env_budget - 105.0))

    tmp_retok_dir = None
    active_loader = None
    extra_pool = None
    cpe_obj = None
    srho_obj = None
    cpe_shm_path = None
    srho_shm_path = None
    clean_finish = False

    try:
        # 1. Source corpus strictly from `--data/train` (never read any non-train split)
        src_tok_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer"), train_dir)
        src_dec = SF.SourceDecoder(src_tok_path)
        src_toks, src_offs = (src_toks_pre, src_offs_pre) if rank == 0 else SF.load_source_tokens(train_dir)

        k_hold = min(6, max(2, len(src_offs) // 16)) if smoke_mode else int(args.holdout_docs)
        k_seen = min(6, max(2, len(src_offs) // 16)) if smoke_mode else int(args.seen_probe_docs)

        # Optional owner 20:00 UTC `[B][15m-sub10]` proxy: restrict BPE fit + retok + training strictly to `sha1(repo_key)` ending in `'0'`
        sub10_active = False
        sub10_idx_np = None
        unseen_raw_idxs = None
        unseen_holdout_repos = []
        prejoined_meta = None
        meta_s = 0.0
        meta_err = None
        if bool(args.sub10_proxy):
            if rank == 0:
                try:
                    raw_meta, meta_s, meta_err = meta_scanner.join(
                        max_wait_s=(12.0 if smoke_mode else float(args.meta_timeout_s))
                    )
                    if raw_meta is not None:
                        res_full, repos_full, insts_full = raw_meta
                        sub10_list = [i for i, rk in enumerate(repos_full) if PL.is_sub10_repo(rk)]
                        min_sub10 = 8 if smoke_mode else 32
                        if len(sub10_list) >= min_sub10:
                            sub10_active = True
                            sub10_idx_np = np.asarray(sub10_list, dtype=np.int64)
                            unseen_raw_idxs = PL.pick_disjoint_non_sub10_unseen_docs(
                                src_offs, raw_meta, k_hold, args.seed, args.seq_len
                            )
                            unseen_holdout_repos = sorted({
                                str(repos_full[int(r_i)]) for r_i in (unseen_raw_idxs or []) if repos_full[int(r_i)]
                            })
                            prejoined_meta = (
                                res_full[sub10_idx_np],
                                [repos_full[int(i)] for i in sub10_idx_np],
                                [insts_full[int(i)] for i in sub10_idx_np],
                            )
                        else:
                            prejoined_meta = raw_meta
                    sub10_pkg = (True, "", sub10_active, sub10_idx_np, unseen_raw_idxs, unseen_holdout_repos, meta_s, meta_err)
                except BaseException as exc:
                    traceback.print_exc()
                    sub10_pkg = (False, repr(exc), False, None, None, [], 0.0, repr(exc))
            else:
                sub10_pkg = None
            if use_ddp:
                box_s10 = [sub10_pkg]
                dist.broadcast_object_list(box_s10, src=0)
                sub10_pkg = box_s10[0]
            if not sub10_pkg[0]:
                raise RuntimeError(f"Rank-0 sub10 setup failed: {sub10_pkg[1]}")
            _, _, sub10_active, sub10_idx_np, unseen_raw_idxs, unseen_holdout_repos, meta_s, meta_err = sub10_pkg

        src_offs_work = src_offs[sub10_idx_np] if sub10_active else src_offs

        # 2. Fit lossless `IsoHomoCopy` BPE tokenizer on rank 0 (strictly on `src_offs_work`), broadcast to all ranks
        t_fit0 = time.perf_counter()
        if rank == 0:
            try:
                fit_docs_eff = min(args.fit_docs, 64) if smoke_mode else args.fit_docs
                ctok = SF.fit_copy_tokenizer(
                    src_toks, src_offs_work, src_dec,
                    target_vocab=args.fit_vocab, fit_docs=fit_docs_eff, seed=args.seed,
                    pat_str=M.ISO_HOMO_COPY_BPE_PAT, slice_toks=args.fit_slice_toks,
                    max_mb=args.fit_max_mb, tc_frac=args.fit_tc_frac,
                    sys_body_macros=args.sys_body_macros,
                )
                tok_pkg = (True, "", ctok.to_config_dict())
            except BaseException as exc:
                traceback.print_exc()
                tok_pkg = (False, repr(exc), None)
        else:
            tok_pkg = None
        if use_ddp:
            obj_list = [tok_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            tok_pkg = obj_list[0]
        if not tok_pkg[0]:
            raise RuntimeError(f"Rank-0 tokenizer fit failed: {tok_pkg[1]}")
        tok_cfg = tok_pkg[2]
        if rank != 0:
            ctok = M.CopyTikTok.from_config_dict(tok_cfg)
        fit_s = round(time.perf_counter() - t_fit0, 2)

        # 3. 8-rank parallel retokenization + `AtomicThinkMixin` 9-category pre-tagging
        toks, offs, doc_indices, tmp_retok_dir, retok_stats = SF.retokenize_corpus_parallel(
            src_toks, src_offs_work, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = SF.ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = SF.pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, tmp_retok_dir, rank, world, use_ddp
        )
        cat_counts, w_tc_shell, w_reply, anneal_min = SF.probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Metadata alignment + Within-Repo PPS + `AgentBOS-CTRL` + Dynamic `ExtraStream` discovery
        if rank == 0:
            try:
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                if sub10_active and prejoined_meta is not None:
                    res_s, repos_s, insts_s = prejoined_meta
                    meta = (res_s[idx_np], [repos_s[int(i)] for i in idx_np], [insts_s[int(i)] for i in idx_np])
                else:
                    raw_meta = prejoined_meta
                    if raw_meta is None and meta_scanner is not None and not bool(args.sub10_proxy):
                        raw_meta, meta_s, meta_err = meta_scanner.join(
                            max_wait_s=(12.0 if smoke_mode else min(float(args.meta_timeout_s), 90.0))
                        )
                    if raw_meta is not None:
                        res_full, repos_full, insts_full = raw_meta
                        if int(idx_np.max()) < len(res_full) if len(idx_np) > 0 else True:
                            meta = (
                                res_full[idx_np],
                                [repos_full[int(i)] for i in idx_np],
                                [insts_full[int(i)] for i in idx_np],
                            )
                        else:
                            fb_repos = SF.extract_repo_fallbacks(src_toks, src_offs_work, src_dec, doc_indices)
                            meta = (np.full(len(offs), -1, dtype=np.int8), fb_repos, [""] * len(offs))
                    else:
                        fb_repos = SF.extract_repo_fallbacks(src_toks, src_offs_work, src_dec, doc_indices)
                        meta = (np.full(len(offs), -1, dtype=np.int8), fb_repos, [""] * len(offs))

                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = PL.compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                if sub10_active:
                    holdout_docs = []
                else:
                    k_hold_eff = min(6, max(2, len(offs) // 16)) if smoke_mode else int(args.holdout_docs)
                    holdout_docs = PL.pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold_eff, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                p_inc, repo_ids, sel_stats = PL.compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len, one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac, repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel, dup_rel=args.dup_rel,
                    golden_part_tile=bool(args.golden_part_tile),
                )
                sel_stats["sub10_active"] = bool(sub10_active)
                sel_stats["sub10_docs"] = int(len(offs)) if sub10_active else 0
                sel_stats["sys_macros"] = int(len(ctok.system_bodies))
                k_seen_eff = min(6, max(2, len(offs) // 8)) if smoke_mode else int(args.seen_probe_docs)
                seen_docs = PL.pick_seen_train_probe_docs(
                    offs, meta, p_inc, holdout_set, k_seen_eff, args.seed, args.seq_len
                )
                cpe_rids = PL.compute_cpe_repo_ids(offs, meta)

                # `AgentBOS-CTRL` per-document control token (`bos_id` = primary res=1; `V+0` = primary res=0)
                doc_ctrl_ids = np.full(len(offs), int(ctok.bos_id), dtype=np.int64)
                if bool(args.agent_bos_ctrl) and int(args.n_ctrl_bos) > 0:
                    doc_ctrl_ids[np.asarray(meta[0]) == 0] = int(ctok.vocab_size + 0)

                if sub10_active:
                    holdout_repo_keys = sorted(set(unseen_holdout_repos))
                else:
                    holdout_repo_keys = sorted({str(meta[1][int(d_i)]) for d_i in holdout_docs if meta[1][int(d_i)]})

                primary_res1_repos = sorted({
                    str(meta[1][i])
                    for i in range(len(offs))
                    if (i not in holdout_set) and int(meta[0][i]) == 1 and meta[1][i]
                })
                primary_res1_toks = int(sum(
                    int(offs[i, 1] - offs[i, 0])
                    for i in range(len(offs))
                    if (i not in holdout_set) and int(meta[0][i]) != 0
                ))
                if primary_res1_toks <= 0:
                    primary_res1_toks = int(len(toks))

                if bool(args.extra_stream):
                    pri_modal_sys = next(iter(ctok.system_bodies.keys()), "") if ctok.system_bodies else ""
                    extra_cfg = ES.discover_extra_corpora(
                        train_dir, src_toks, src_offs_work, src_dec,
                        bos_id=ctok.bos_id, base_vocab=ctok.vocab_size,
                        n_ctrl_bos=int(args.n_ctrl_bos), agent_bos_ctrl=bool(args.agent_bos_ctrl),
                        seed=args.seed, probe_lines=(12 if smoke_mode else 40),
                        pri_modal_sys=pri_modal_sys,
                    )
                else:
                    extra_cfg = {"enabled": False, "reason": "flag_disabled", "sources": [], "rejected": [], "discover_s": 0.0}

                sel_stats["extra_enabled"] = bool(extra_cfg.get("enabled", False))
                sel_stats["extra_sources"] = [
                    {
                        k: src[k]
                        for k in (
                            "name", "tier", "weight", "compat", "ctrl_slot",
                            "unwrap_json_tr", "mask_empty_args", "alias_map",
                        )
                        if k in src
                    }
                    for src in extra_cfg.get("sources", [])
                ]
                sel_stats["extra_rejected"] = list(extra_cfg.get("rejected", []))
                sel_stats["agent_bos_ctrl"] = bool(args.agent_bos_ctrl)
                sel_stats["interior_sink_bos"] = bool(args.interior_sink_bos)
                sel_stats["eval_sink_bos"] = bool(args.eval_sink_bos)

                plan_pkg = (
                    True, "",
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, seen_docs, p_inc, repo_ids, cpe_rids,
                    doc_ctrl_ids, holdout_repo_keys, primary_res1_repos, primary_res1_toks,
                    extra_cfg, sel_stats, meta_s, meta_err,
                )
            except BaseException as exc:
                traceback.print_exc()
                plan_pkg = (False, repr(exc),) + (None,) * 17
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if not plan_pkg[0]:
            raise RuntimeError(f"Rank-0 selection/extra plan failed: {plan_pkg[1]}")
        (
            _, _,
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, seen_docs, p_inc, repo_ids, cpe_rids,
            doc_ctrl_ids, holdout_repo_keys, primary_res1_repos, primary_res1_toks,
            extra_cfg, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        resampler = PL.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        p_extra_peak = 0.0
        _d_sc = float(args.hidden) / 1024.0
        _m_sc = float(args.mlp_dim) / 1024.0
        _flop_ratio = max(0.15, (float(args.layers) * (10.0 * _d_sc * _d_sc + 3.0 * _d_sc * _m_sc)) / 192.0)
        est_tok_s_depth = 1.52e6 / _flop_ratio
        if bool(extra_cfg.get("enabled", False)):
            p_extra_peak = ES.choose_adaptive_p_extra_peak(
                primary_res1_toks, eff_target_wall,
                explicit_p_max=float(args.extra_p_max),
                est_tok_per_s=est_tok_s_depth,
            )
            extra_pool = ES.RankExtraPool(
                extra_cfg["sources"], ctok, tagger,
                holdout_repo_keys=set(holdout_repo_keys),
                primary_res1_repos=set(primary_res1_repos),
                rank=rank, world=world, seed=args.seed,
                max_docs=(64 if smoke_mode else int(args.extra_reservoir)),
            )

        # Pre-encode window-sharded `val_unseen` & `train_seen` probes once before `clock.init()`
        def _decode_work_docs(d_list):
            out_txt = []
            for d_i in d_list:
                w_i = int(doc_indices[d_i])
                out_txt.append(src_dec.decode_body(src_toks, int(src_offs_work[w_i, 0]), int(src_offs_work[w_i, 1]))[0])
            return out_txt

        def _decode_raw_docs(raw_list):
            out_txt = []
            for r_i in raw_list:
                idx = int(r_i)
                out_txt.append(src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))[0])
            return out_txt

        unseen_txts = _decode_raw_docs(unseen_raw_idxs or []) if sub10_active else _decode_work_docs(holdout_docs)
        unseen_wins, unseen_bytes = EU.encode_eval_windows(
            unseen_txts, ctok, args.seq_len, smoke_mode=smoke_mode, eval_sink_bos=bool(args.eval_sink_bos)
        )
        seen_wins, seen_bytes = EU.encode_eval_windows(
            _decode_work_docs(seen_docs), ctok, args.seq_len, smoke_mode=smoke_mode, eval_sink_bos=bool(args.eval_sink_bos)
        )

        # 5. Initialize `/dev/shm` `SharedRepoCPE` + `SharedTokenSelfRHO` (only when enabled)
        barrier_fn = dist.barrier if use_ddp else None
        total_toks = int(len(toks))
        if bool(args.use_repocpe) or bool(args.use_selfrho):
            shm_base = RC.pick_shm_dir((136 << 20) + total_toks, tmp_retok_dir)
            if rank == 0:
                run_tag = f"sr25_{os.getpid()}_{int(time.time() * 1000) % 1000000}"
            else:
                run_tag = None
            if use_ddp:
                tag_box = [run_tag]
                dist.broadcast_object_list(tag_box, src=0)
                run_tag = tag_box[0]
        else:
            shm_base = None
            run_tag = None

        if bool(args.use_repocpe):
            cpe_shm_path = os.path.join(shm_base, f"{run_tag}_cpe.u16")
            cpe_obj = RC.SharedRepoCPE(
                cpe_shm_path,
                create_zero=(rank == 0),
                barrier_fn=barrier_fn,
                kappa_same=args.cpe_kappa_same,
                alpha_same=args.cpe_alpha_same,
                r0=args.cpe_r0,
                kappa_cross=args.cpe_kappa_cross,
                alpha_cross=args.cpe_alpha_cross,
                floor_copy=args.cpe_floor_copy,
                floor_synth=args.cpe_floor_synth,
                floor_ctx=args.cpe_floor_ctx,
            )
        if bool(args.use_selfrho):
            srho_shm_path = os.path.join(shm_base, f"{run_tag}_srho.u8")
            srho_obj = RC.SharedTokenSelfRHO(
                srho_shm_path, total_toks=total_toks, create_init=(rank == 0), barrier_fn=barrier_fn
            )

        # 6. Build OOM-proof 2-stage (`16Kx16 -> 32Kx8`, constant `32K` local tokens/GPU) schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1, B1 = max(128, T_final // 2), B_final * 2
            if bool(args.stage3_double):
                stages = [(T1, B1, float(args.stage1_end)), (T_final, B_final, float(args.stage2_end)), (T_final, B_final * 2, 2.0)]
            else:
                stages = [(T1, B1, float(args.stage1_end)), (T_final, B_final, 2.0)]
        else:
            stages = [(T_final, B_final, 2.0)]
        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        layer_windows = []
        for l_i in range(args.layers):
            if win_sched:
                w_raw = int(win_sched[l_i % len(win_sched)])
                layer_windows.append(-1 if (w_raw < 0 or l_i == args.layers - 1) else w_raw)
            else:
                pat = args.window_pattern.upper()
                is_long = (pat[l_i % len(pat)] == "L") or (l_i == args.layers - 1)
                layer_windows.append(-1 if is_long else int(args.short_window))

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return PL.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess), ctx_warmup=cw, epoch=ep,
                layer_windows=layer_windows, golden_part_tile=bool(args.golden_part_tile),
                interior_sink_bos=bool(args.interior_sink_bos),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 7. Instantiate Pure-Static `MHGAU` + `AgentBOS-CTRL` + `lexical` Surface Rows + `ShardedSplitMuonH`
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        n_ctrl_eff = max(0, int(args.n_ctrl_bos)) if bool(args.agent_bos_ctrl) else 0
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            n_ctrl_bos=n_ctrl_eff,
            eval_sink_bos=bool(args.eval_sink_bos),
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            layers=args.layers,
            hidden=args.hidden,
            mlp_dim=args.mlp_dim,
            heads=args.heads,
            kv_heads=args.kv_heads,
            gate_groups=args.gate_groups,
            head_dim=args.head_dim,
            rope_dim=args.rope_dim,
            seq_len=T_final,
            short_window=args.short_window,
            window_pattern=args.window_pattern,
            window_schedule=win_sched,
            rope_theta=args.rope_theta,
            unet_skips=bool(args.unet_skips),
            global_shift_nope=bool(args.global_shift_nope),
            diag_beta_low=args.diag_beta_low,
            diag_beta_high=args.diag_beta_high,
            use_ctw_isocopy=bool(args.use_ctw_isocopy),
            use_holo=bool(args.use_holo),
            use_lexmix_v=bool(args.use_lexmix_v),
            use_ssmax=bool(args.use_ssmax),
            use_ptr_sink=bool(args.use_ptr_sink),
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            s_iso_init=float(args.s_iso_init),
            ctw0_diag_init=float(args.ctw0_diag_init),
            ctw0_bias_init=float(args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        surf_rows = None
        if bool(args.surface_embed) or bool(args.use_surf_head):
            lex_specials = tuple(ctok.special_tokens.values()) + tuple(ctok.system_bodies.values())
            surf_rows = lexical.surface_rows(
                ctok.pb, tagger.canon_lut, lex_specials, variant=args.surface_variant
            )
        if bool(args.surface_embed) and surf_rows is not None:
            model.attach_surface_rows(surf_rows, variant=args.surface_variant)
            lexical.zero_non_owner_(model.embed.weight, model._surface_rows, variant=args.surface_variant)
        if bool(args.use_surf_head) and surf_rows is not None:
            lexical.zero_non_owner_(model.lm_head.weight, surf_rows, variant=args.surface_variant)
            model.attach_head_surface_rows(surf_rows, variant=args.surface_variant)
        model.set_emb_drop(float(args.emb_drop))

        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size, "groupb_v2")] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        pema_gammas = tuple(float(x.strip()) for x in args.pema_gammas.split(",") if x.strip())
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()
        opt = OZ.ShardedSplitMuonH(
            model, rank=rank, world=world, horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200, emb_wd=float(args.emb_wd),
            adamc=bool(args.adamc), pema_gammas=pema_gammas,
            head_row_eq=float(args.head_row_eq),
        )
        if (args.compile and device.type == "cuda") or smoke_mode:
            opt.warmup_compiled_helpers()
        rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

        # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3}
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = EU.ToolCallMTPAdapter(args.hidden, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_numel = sum(p.numel() for p in mtp_params)
            mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
            mtp_flat_views = []
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
                mtp_flat_views.append(fv)
                p.grad = fv
                off_m += nm
            mtp_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=torch.cuda.is_available(),
            )
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        # 11-Category LUTs (`0..8`, `9: orphan_copy`, `10: zero-weight masked extra/stub tokens`)
        orphan_sc = float(args.orphan_scale)
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_sc, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 1.00, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True, False, False]
            if bool(args.ctx_only_conj)
            else [True, False, True, True, False, False, True, True, True, True, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world,
            surf_rows=(model._head_surface_rows if bool(args.use_surf_head) else None),
            surf_variant=args.surface_variant,
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        # Double-buffered async D2H `new_q8` scatter for `SharedTokenSelfRHO` (`0.00 ms` stall)
        pin_q8 = torch.cuda.is_available()
        new_q8_gpu = torch.empty(max_local_toks, dtype=torch.uint8, device=device)
        srho_pin = [
            torch.empty(max_local_toks, dtype=torch.uint8, pin_memory=pin_q8),
            torch.empty(max_local_toks, dtype=torch.uint8, pin_memory=pin_q8),
        ]
        srho_evt = [torch.cuda.Event() if pin_q8 else None, torch.cuda.Event() if pin_q8 else None]
        srho_pending = [None, None]

        def flush_srho_slot(slot_i: int):
            corp_np = srho_pending[slot_i]
            if corp_np is None:
                return
            srho_pending[slot_i] = None
            if srho_obj is None:
                return
            if device.type == "cuda" and srho_evt[slot_i] is not None:
                srho_evt[slot_i].synchronize()
            srho_obj.scatter_pass1_q8(corp_np, srho_pin[slot_i].numpy()[:len(corp_np)])

        def flush_all_srho():
            flush_srho_slot(0)
            flush_srho_slot(1)

        base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        head_works = []
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        def compute_aux_schedules(t_frac: float):
            if t_frac <= args.anneal_start:
                af_dead, af_src = 1.0, 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

            if t_frac >= args.stage2_end:
                stg12_scale = 0.0
            elif t_frac <= args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

            # `B-ConfPen` annealed linearly from `beta_cp` at `anneal_start` to `0.0` at `swa_start`
            if args.beta_cp <= 0.0 or t_frac >= args.swa_start:
                beta_cp_cur = 0.0
            elif t_frac <= args.anneal_start:
                beta_cp_cur = float(args.beta_cp)
            else:
                cp_prog = (t_frac - args.anneal_start) / max(1e-6, args.swa_start - args.anneal_start)
                beta_cp_cur = float(args.beta_cp) * max(0.0, 1.0 - cp_prog)

            # `emb_drop` decayed linearly to `0.0` at `swa_start` so SWA weights see clean embeddings
            if args.emb_drop <= 0.0 or t_frac >= args.swa_start:
                emb_drop_cur = 0.0
            else:
                emb_drop_cur = float(args.emb_drop) * max(0.0, 1.0 - t_frac / max(1e-6, args.swa_start))

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, beta_cp_cur, emb_drop_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0,
            selfrho_active: bool = False, srho_slot: int = -1,
        ):
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, cpe_mult, prev_q8, corp_tgt_np = batch_tuple
            N_loc = int(valid.shape[0])
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            (
                af_dead, af_src, w6_cur, w7_cur,
                beta_conj_cur, beta_cp_cur, emb_drop_cur, lam2_cur, lam3_cur,
            ) = compute_aux_schedules(t_frac_cur)
            model.set_emb_drop(emb_drop_cur if lr_cur > 0.0 else 0.0)

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * cpe_mult * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf
            cp_mask = ((valid) & (cat_tgt != 7) & (cat_tgt != 9)).to(torch.float32) if beta_cp_cur > 0.0 else None
            row_cats_rho = torch.where(cat_tgt == 9, torch.full_like(cat_tgt, 6), cat_tgt) if selfrho_active else None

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
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap, N_loc - 1)
                    if bool(args.unbiased_mtp):
                        w2_score = torch.where(w2_cand > 0.0, w2_cand + 1e-4 * torch.rand_like(w2_cand), w2_cand)
                        _, idx2 = torch.topk(w2_score, k=k2, largest=True, sorted=False)
                        w2_sel = w2_cand.index_select(0, idx2)
                    else:
                        w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    if bool(args.unbiased_mtp):
                        w3_score = torch.where(w3_cand > 0.0, w3_cand + 1e-4 * torch.rand_like(w3_cand), w3_cand)
                        _, idx3 = torch.topk(w3_score, k=k3, largest=True, sorted=False)
                        w3_sel = w3_cand.index_select(0, idx3)
                    else:
                        w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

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

            if use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)

            nq_slice = new_q8_gpu[:N_loc] if (selfrho_active and srho_slot >= 0) else None
            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
                prev_q8 if selfrho_active else None,
                row_cats_rho,
                cp_mask,
                beta_cp_cur,
                bool(selfrho_active),
                nq_slice,
                float(args.z_loss),
            )
            if selfrho_active and srho_slot >= 0 and srho_obj is not None:
                flush_srho_slot(srho_slot)
                srho_pin[srho_slot][:N_loc].copy_(nq_slice, non_blocking=True)
                if device.type == "cuda" and srho_evt[srho_slot] is not None:
                    srho_evt[srho_slot].record(torch.cuda.current_stream(device))
                srho_pending[srho_slot] = corp_tgt_np

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                emb_raw = model.embed.weight.detach()
                emb_det = (
                    lexical.compose_vocab(emb_raw, model._surface_rows, variant=model._surface_variant)
                    if model._surface_rows is not None
                    else emb_raw
                )
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_det.index_select(0, tgt.index_select(0, idx3))
                    e2_3 = emb_det.index_select(0, tgt.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False,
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

            if not use_direct_leaf:
                for l_idx, blk in enumerate(model.layers):
                    w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                    w_uvqk_leaf.grad = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    )
                    wo_leaf.grad = blk.w_o.weight.grad
                    if blk.mlp_dim > 0 and w_gu_leaf is not None:
                        w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                        w_down_leaf.grad = blk.w_down.weight.grad
                if opt.w_ve_all_leaf is not None:
                    opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                for p in opt.muon_params:
                    p.grad = None

            lr_ratio_cur = max(0.0, min(1.0, lr_cur / max(1e-12, peak_lr)))
            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, lr_ratio=lr_ratio_cur,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * lr_ratio_cur
                    mtp_wd_cur = 0.01 * (lr_ratio_cur if bool(args.adamc) else 1.0)
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = mtp_wd_cur
                    mtp_opt.step()

            if not use_direct_leaf:
                opt.sync_fp32_to_model()
            return loss_main, st, cpe_mult, valid

        # 8. Unclocked kernel/allocator warmup across distinct stage shapes (`cpe=None, srho=None`; CPU `init_sd` saves 1.8 GiB VRAM)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 1 else 0.80
            warm_loader = PL.StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                cpe=None, cpe_rids=None, cpe_do_update=False, srho=None, orphan_prefix=args.orphan_prefix,
                doc_ctrl_ids=doc_ctrl_ids, extra_pool=None, p_extra_fn=None,
                interior_sink_bos=bool(args.interior_sink_bos), ctx_warmup=args.ctx_warmup,
            )
            for _ in range(n_warm):
                b_warm = warm_loader.next(device)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, selfrho_active=False, srho_slot=-1)
            warm_loader.stop()

        model.load_state_dict(init_sd)
        model.set_emb_drop(float(args.emb_drop))
        opt.reset_from_model()
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            mtp_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=torch.cuda.is_available(),
            )
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        # 9. Start Stage-0 loader (`AgentBOS-CTRL` + `RankExtraPool` live) and initialize official clock
        cur_stage = 0
        T_cur, B_cur, stage_end_frac = stages[0]
        base_btoks = stages[0][0] * stages[0][1]
        setup_s_pre = time.perf_counter() - t_wall0
        est_loop_s = max(10.0, eff_target_wall - float(args.post_reserve_s) - setup_s_pre)
        est_loop_tok_s = 1.58e6 / _flop_ratio
        est_total_steps = (
            float(args.max_steps)
            if args.max_steps > 0
            else max(32.0, (est_loop_s * est_loop_tok_s) / float(max(1, base_btoks)))
        )

        _live_t_frac = [0.0]

        def p_extra_step_fn(g_step: int) -> float:
            tf_est = max(float(_live_t_frac[0]), min(1.0, float(g_step) / float(max(1.0, est_total_steps))))
            return ES.compute_extra_p_schedule(
                tf_est, p_extra_peak,
                anneal_start=float(args.extra_anneal_start),
                anneal_end=float(args.extra_anneal_end),
            )

        active_loader = PL.StageLoader(
            toks, cats_mmap, T_cur, B_cur, rank, world, args.seed + 2000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            cpe=cpe_obj, cpe_rids=cpe_rids, cpe_do_update=True,
            srho=srho_obj, orphan_prefix=args.orphan_prefix,
            doc_ctrl_ids=doc_ctrl_ids, extra_pool=extra_pool, p_extra_fn=p_extra_step_fn,
            step_offset=0, interior_sink_bos=bool(args.interior_sink_bos), ctx_warmup=args.ctx_warmup,
            start_ep=0, start_frac=0.0,
        )
        stage_steps = 0

        milestones_mtok = sorted(
            float(x.strip()) for x in args.eval_at_mtoks.split(",") if x.strip()
        ) if args.eval_at_mtoks else []
        next_ms_idx = 0
        mem_gap_history = []

        setup_s = round(time.perf_counter() - t_wall0, 2)
        if rank == 0:
            ex_names = [f"{s['name']}(t{s['tier']},w={s['weight']},c={s['ctrl_slot']})" for s in extra_cfg.get("sources", [])]
            print(
                f"[setup] wall={setup_s}s sub10={sub10_active} fit={fit_s}s retok={retok_stats['retok_s']}s pretag={pretag_s}s "
                f"meta={round(meta_s, 2)}s docs={len(offs)} toks={total_toks:,} vocab={ctok.vocab_size}+{n_ctrl_eff} "
                f"sys_macros={len(ctok.system_bodies)} ctrl={bool(args.agent_bos_ctrl)} "
                f"sink=({bool(args.interior_sink_bos)},{bool(args.eval_sink_bos)}) "
                f"p_extra_peak={p_extra_peak:.2f} extra_srcs={len(ex_names)}:{ex_names[:8]} "
                f"holdout_wins={len(unseen_wins)}({len(holdout_repo_keys)}r) seen_wins={len(seen_wins)} "
                f"fa3=({fa3_glob},{fa3_win}) smem_ce={smem_ok} target_wall={eff_target_wall}s",
                flush=True,
            )

        try:
            clock.init(args.out)
            clk_pkg = [True, ""]
        except BaseException as exc:
            traceback.print_exc()
            clk_pkg = [False, repr(exc)]
        if use_ddp:
            dist.broadcast_object_list(clk_pkg, src=0)
        if not clk_pkg[0]:
            raise RuntimeError(f"Rank-0 clock.init failed: {clk_pkg[1]}")
        t_loop0 = time.perf_counter()
        loop_budget_s = max(5.0, (t_wall0 + eff_target_wall - float(args.post_reserve_s)) - t_loop0)
        sync_clk = torch.zeros(2, dtype=torch.float64, device=device)
        shared_elapsed = 0.0
        total_trained_toks = 0
        step = 0
        ln2 = math.log(2.0)

        clock_go = True

        while True:
            if args.max_steps > 0 and step >= args.max_steps:
                break
            if step % 4 == 0 or not clock_go:
                loc_el = time.perf_counter() - t_loop0
                loc_stop = 1.0 if ((args.max_steps == 0 and loc_el >= loop_budget_s) or not clock_go) else 0.0
                if use_ddp:
                    sync_clk[0] = loc_el
                    sync_clk[1] = loc_stop
                    dist.all_reduce(sync_clk, op=dist.ReduceOp.MAX)
                    shared_elapsed = float(sync_clk[0].item())
                    if float(sync_clk[1].item()) >= 0.5:
                        break
                else:
                    shared_elapsed = loc_el
                    if loc_stop >= 0.5:
                        break
            else:
                shared_elapsed += 0.16 * _flop_ratio

            if args.max_steps > 0:
                t_frac = min(1.0, float(step) / float(max(1, args.max_steps)))
            else:
                t_frac = min(1.0, shared_elapsed / max(1.0, loop_budget_s))
            _live_t_frac[0] = float(t_frac)

            if cur_stage + 1 < len(stages) and t_frac >= stage_end_frac:
                flush_all_srho()
                prim_done = active_loader.primary_steps_consumed
                cur_ep, cur_frac = active_loader.cursor_state(prim_done)
                active_loader.stop()
                cur_stage += 1
                T_cur, B_cur, stage_end_frac = stages[cur_stage]
                active_loader = PL.StageLoader(
                    toks, cats_mmap, T_cur, B_cur, rank, world, args.seed + 2000 + cur_stage * 100,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    cpe=cpe_obj, cpe_rids=cpe_rids, cpe_do_update=True,
                    srho=srho_obj, orphan_prefix=args.orphan_prefix,
                    doc_ctrl_ids=doc_ctrl_ids, extra_pool=extra_pool, p_extra_fn=p_extra_step_fn,
                    step_offset=step, interior_sink_bos=bool(args.interior_sink_bos), ctx_warmup=args.ctx_warmup,
                    start_ep=cur_ep, start_frac=cur_frac,
                )
                stage_steps = 0
                if rank == 0:
                    ex_st = extra_pool.stats_dict() if extra_pool is not None else {}
                    print(
                        f"[stage->{cur_stage}] step={step} t_frac={t_frac:.3f} T={T_cur} B={B_cur} "
                        f"ep={cur_ep} ep_frac={cur_frac:.3f} prim_steps={prim_done} ex={ex_st}",
                        flush=True,
                    )

            batch_mult = float(T_cur * B_cur) / float(max(1, base_btoks))
            lr_cur, af_cur, mom_cd_cur = EU.clock_wsd_schedule(
                step + 1, t_frac, peak_lr,
                warmup_steps=args.warmup, wsd_decay=args.wsd_decay, min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start, anneal_min=anneal_min,
                mom_cooldown=bool(args.mom_cooldown),
                batch_mult=batch_mult, stage_steps=stage_steps + 1,
                crit_batch_exp=args.crit_batch_exp, sde_ramp_steps=args.sde_ramp_steps,
                lr_schedule=str(args.lr_schedule), air_k=float(args.air_k),
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            if args.emb_drop > 0.0 and float(args.emb_drop_off) < 1.0:
                ed_off = float(args.emb_drop_off)
                ed_lo = max(0.0, ed_off - 0.15)
                if t_frac >= ed_off:
                    model.set_emb_drop(0.0)
                elif t_frac <= ed_lo:
                    model.set_emb_drop(float(args.emb_drop))
                else:
                    model.set_emb_drop(float(args.emb_drop) * (ed_off - t_frac) / max(1e-6, ed_off - ed_lo))
            srho_on_now = (srho_obj is not None) and (step >= min(args.warmup, 16) or args.max_steps > 0)

            b_cur = active_loader.next(device)
            clock.start()
            loss_t, st, cpe_t, val_t = run_step(
                b_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac, batch_mult=batch_mult,
                selfrho_active=srho_on_now, srho_slot=(step & 1) if srho_on_now else -1,
            )
            clock_go = clock.stop()
            step += 1
            stage_steps += 1
            total_trained_toks += T_cur * B_cur

            if t_frac >= args.swa_start and (step % max(1, int(args.swa_every)) == 0):
                opt.update_swa()
            if pema_gammas and t_frac >= float(args.pema_start) and (step % max(1, int(args.pema_every)) == 0):
                opt.update_pema()

            tok_m = total_trained_toks / 1e6
            if next_ms_idx < len(milestones_mtok) and tok_m >= milestones_mtok[next_ms_idx]:
                ms_target = milestones_mtok[next_ms_idx]
                while next_ms_idx < len(milestones_mtok) and tok_m >= milestones_mtok[next_ms_idx]:
                    next_ms_idx += 1
                if unseen_wins and seen_wins and (shared_elapsed < loop_budget_s - 5.0 or args.max_steps > 0):
                    t_ev0 = time.perf_counter()
                    bv_u = EU.eval_windows_fast_bf16(
                        model, unseen_wins, unseen_bytes, rope_cos, rope_sin,
                        opt.bf16_layer_views if use_direct_leaf else None,
                        opt.w_ve_all_leaf if use_direct_leaf else None,
                        opt.head_act, device, rank, world, use_ddp,
                    )
                    bv_s = EU.eval_windows_fast_bf16(
                        model, seen_wins, seen_bytes, rope_cos, rope_sin,
                        opt.bf16_layer_views if use_direct_leaf else None,
                        opt.w_ve_all_leaf if use_direct_leaf else None,
                        opt.head_act, device, rank, world, use_ddp,
                    )
                    ev_ms = (time.perf_counter() - t_ev0) * 1000.0
                    gap_bpb = bv_u - bv_s
                    cov_rho = srho_obj.coverage_fraction() if srho_obj is not None else 0.0
                    cpe_avg = float(cpe_t[val_t].mean().item()) if bool(val_t.any()) else 1.0
                    rec = {
                        "tag": f"mtok_{ms_target:g}",
                        "step": int(step),
                        "tok_M": round(tok_m, 2),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "train_seen_bpb": round(bv_s, 5),
                        "val_unseen_bpb": round(bv_u, 5),
                        "mem_gap_bpb": round(gap_bpb, 5),
                        "srho_cov": round(cov_rho, 4),
                        "cpe_mean": round(cpe_avg, 4),
                        "eval_ms": round(ev_ms, 1),
                    }
                    mem_gap_history.append(rec)
                    if rank == 0:
                        print(
                            f"[mem_gap] tag={rec['tag']} step={step} tok_M={tok_m:.1f} wall={rec['wall_s']:.1f}s "
                            f"train_seen={bv_s:.5f} val_unseen={bv_u:.5f} mem_gap={gap_bpb:+.5f} "
                            f"srho_cov={cov_rho:.3f} cpe_mean={cpe_avg:.3f} ({ev_ms:.0f}ms)",
                            flush=True,
                        )

            if rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0):
                el_wall = time.perf_counter() - t_wall0
                el_loop = max(1e-3, time.perf_counter() - t_loop0)
                tok_s = total_trained_toks / el_loop
                a_nll = float(args_stats_out[0].item())
                a_cnt = max(1.0, float(args_stats_out[1].item()))
                a_bits = (a_nll / a_cnt) / ln2
                ex_bins = extra_pool.sampled_bins if extra_pool is not None else 0
                ex_acc = extra_pool.accepted_docs if extra_pool is not None else 0
                print(
                    f"[step {step:5d}] wall={el_wall:6.1f}s tf={t_frac:.3f} T={T_cur} B={B_cur} "
                    f"tok_M={tok_m:7.1f} tok/s={tok_s / 1e6:.2f}M lr={lr_cur:.5f} "
                    f"loss={float(loss_t.item()):.4f} args_bpt={a_bits:.4f} "
                    f"ex_docs={ex_acc} ex_bins={ex_bins} swa_n={opt.swa_n} pema_n={opt.pema_n}",
                    flush=True,
                )

        # 10. Clean stop of active loader & `RankExtraPool` + flush pending SelfRHO scatters + SWA/PEMA vs Final gate
        flush_all_srho()
        if active_loader is not None:
            active_loader.stop()
            active_loader = None
        extra_final_stats = extra_pool.stats_dict() if extra_pool is not None else {}
        if extra_pool is not None:
            extra_pool.stop()
            extra_pool = None

        model.set_emb_drop(0.0)
        opt.sync_fp32_to_model()
        final_unseen = EU.eval_windows_wrapper_bpb(
            model, ctok, unseen_wins, unseen_bytes, T_final, device, rank, world, use_ddp
        )
        final_seen = EU.eval_windows_wrapper_bpb(
            model, ctok, seen_wins, seen_bytes, T_final, device, rank, world, use_ddp
        )
        chosen_tag = "final"
        chosen_unseen, chosen_seen = final_unseen, final_seen
        chosen_spec = ("final", -1, 0.0, False)
        swa_arms = {"final": round(final_unseen, 5) if math.isfinite(final_unseen) else None}

        if (opt.swa_n >= 2 or opt.pema_n >= 2) and unseen_wins:
            cand_specs = []
            if opt.swa_n >= 2:
                cand_specs.extend([
                    (f"sph_all_0.50(n={opt.swa_n})", "swa", -1, 0.50, True),
                    (f"sph_all_0.70(n={opt.swa_n})", "swa", -1, 0.70, True),
                    (f"sph_all_0.85(n={opt.swa_n})", "swa", -1, 0.85, True),
                    (f"sph_all_1.00(n={opt.swa_n})", "swa", -1, 1.0, True),
                    (f"chord_1.00(n={opt.swa_n})", "swa", -1, 1.0, False),
                ])
            if opt.pema_n >= 2:
                for g_i, g_val in enumerate(pema_gammas):
                    g_lbl = f"{g_val:g}"
                    if g_i == 0:
                        cand_specs.append((f"pema_{g_lbl}_sph_0.75(n={opt.pema_n})", "pema", g_i, 0.75, True))
                    cand_specs.append((f"pema_{g_lbl}_sph_1.00(n={opt.pema_n})", "pema", g_i, 1.0, True))
                    cand_specs.append((f"pema_{g_lbl}_chord_1.00(n={opt.pema_n})", "pema", g_i, 1.0, False))

            swa_unseen = float("inf")
            for a_tag, a_kind, a_slot, a_alpha, a_sphere in cand_specs:
                if a_kind == "swa":
                    opt.sync_swa_to_model(alpha=a_alpha, sphere=a_sphere)
                else:
                    opt.sync_pema_to_model(slot_idx=a_slot, alpha=a_alpha, sphere=a_sphere)
                u_bpb = EU.eval_windows_wrapper_bpb(
                    model, ctok, unseen_wins, unseen_bytes, T_final, device, rank, world, use_ddp
                )
                swa_arms[a_tag] = round(u_bpb, 5) if math.isfinite(u_bpb) else None
                if u_bpb < swa_unseen:
                    swa_unseen = u_bpb
                if u_bpb <= chosen_unseen:
                    chosen_tag = a_tag
                    chosen_unseen = u_bpb
                    chosen_spec = (a_kind, a_slot, a_alpha, a_sphere)

            if chosen_spec[0] == "final":
                opt.restore_final_to_model()
            elif chosen_spec[0] == "swa":
                opt.sync_swa_to_model(alpha=chosen_spec[2], sphere=chosen_spec[3])
                chosen_seen = EU.eval_windows_wrapper_bpb(
                    model, ctok, seen_wins, seen_bytes, T_final, device, rank, world, use_ddp
                )
            else:
                opt.sync_pema_to_model(slot_idx=chosen_spec[1], alpha=chosen_spec[2], sphere=chosen_spec[3])
                chosen_seen = EU.eval_windows_wrapper_bpb(
                    model, ctok, seen_wins, seen_bytes, T_final, device, rank, world, use_ddp
                )
        else:
            swa_unseen = float("nan")
        opt.clear_swa()

        # Fold factorized lexical surface channels + strip training-only `AgentBOS-CTRL` rows (`0.0 s` inference cost!)
        model.fold_surface_rows()
        model.strip_ctrl_embed_rows()
        mcfg["n_ctrl_bos"] = 0

        # Zero-FLOP folded `lm_head` temperature calibration on `unseen_wins` (`0.0 s` inference cost!)
        cal_tau, pre_cal_unseen, post_cal_unseen, cal_applied = (1.0, chosen_unseen, chosen_unseen, False)
        if bool(args.cal_head_temp) and unseen_wins and unseen_bytes > 0.0:
            cal_tau, pre_cal_unseen, post_cal_unseen, cal_applied = EU.calibrate_folded_head_temp(
                model, ctok, unseen_wins, unseen_bytes, T_final, device, rank, world, use_ddp
            )
            if cal_applied:
                chosen_unseen = post_cal_unseen
                chosen_seen = EU.eval_windows_wrapper_bpb(
                    model, ctok, seen_wins, seen_bytes, T_final, device, rank, world, use_ddp
                )

        if rank == 0:
            try:
                causal_diff, stateless_diff = EU.verify_static_causality_and_stateless(
                    model, ctok, device, min(T_final, 2048)
                )
                assert causal_diff <= 1e-3, f"Causality check failed: {causal_diff}"
                assert stateless_diff <= 1e-3, f"Stateless check failed: {stateless_diff}"

                tot_wall = time.perf_counter() - t_wall0
                final_gap = chosen_unseen - chosen_seen
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                cfg_out = {
                    "model": mcfg,
                    "group_b": {
                        "sub10_active": bool(sub10_active),
                        "agent_bos_ctrl": bool(args.agent_bos_ctrl),
                        "interior_sink_bos": bool(args.interior_sink_bos),
                        "eval_sink_bos": bool(args.eval_sink_bos),
                        "lr_schedule": str(args.lr_schedule),
                        "adamc": bool(args.adamc),
                        "emb_wd": round(float(args.emb_wd), 5),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": round(float(args.head_row_eq), 4),
                        "z_loss": float(args.z_loss),
                        "ctx_only_conj": bool(args.ctx_only_conj),
                        "unbiased_mtp": bool(args.unbiased_mtp),
                        "p_extra_peak": round(float(p_extra_peak), 4),
                        "extra_rank0": extra_final_stats,
                        "chosen": chosen_tag,
                        "steps": int(step),
                        "total_tokens": int(total_trained_toks),
                        "clock_s": round(float(clock.total()), 3),
                        "wall_s": round(tot_wall, 2),
                        "final_unseen_bpb": round(final_unseen, 5) if math.isfinite(final_unseen) else None,
                        "swa_unseen_bpb": round(swa_unseen, 5) if math.isfinite(swa_unseen) else None,
                        "swa_arms": swa_arms,
                        "cal_tau": round(float(cal_tau), 4),
                        "cal_applied": bool(cal_applied),
                        "pre_cal_unseen_bpb": round(pre_cal_unseen, 5) if math.isfinite(pre_cal_unseen) else None,
                        "chosen_seen_bpb": round(chosen_seen, 5) if math.isfinite(chosen_seen) else None,
                        "chosen_unseen_bpb": round(chosen_unseen, 5) if math.isfinite(chosen_unseen) else None,
                        "mem_gap_bpb": round(final_gap, 5) if math.isfinite(final_gap) else None,
                        "mem_gap_history": mem_gap_history,
                        "selection": sel_stats,
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))

                print(
                    f"[done] sub10={sub10_active} ctrl={bool(args.agent_bos_ctrl)} p_ex={p_extra_peak:.2f} "
                    f"chosen={chosen_tag} cal_tau={cal_tau:.2f}({cal_applied}) "
                    f"steps={step} tok_M={total_trained_toks / 1e6:.1f} "
                    f"clock={clock.total():.2f}s wall={tot_wall:.2f}s "
                    f"arms={swa_arms} "
                    f"chosen_seen={chosen_seen:.5f} chosen_unseen={chosen_unseen:.5f} mem_gap={final_gap:+.5f} "
                    f"causal={causal_diff:.2e} stateless={stateless_diff:.2e}",
                    flush=True,
                )
                save_pkg = [True, ""]
            except BaseException as exc:
                traceback.print_exc()
                save_pkg = [False, repr(exc)]
        else:
            save_pkg = [True, ""]

        if use_ddp:
            dist.broadcast_object_list(save_pkg, src=0)
        if not save_pkg[0]:
            raise RuntimeError(f"Rank-0 export/save failed: {save_pkg[1]}")
        clean_finish = True

    finally:
        if active_loader is not None:
            try:
                active_loader.stop()
            except Exception:
                pass
        if extra_pool is not None:
            try:
                extra_pool.stop()
            except Exception:
                pass
        if meta_scanner is not None:
            try:
                meta_scanner.close()
            except Exception:
                pass
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if clean_finish and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if cpe_obj is not None:
            try:
                cpe_obj.close(unlink=(rank == 0))
            except Exception:
                pass
        if srho_obj is not None:
            try:
                srho_obj.close(unlink=(rank == 0))
            except Exception:
                pass
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        if rank == 0 and tmp_retok_dir and os.path.isdir(tmp_retok_dir):
            shutil.rmtree(tmp_retok_dir, ignore_errors=True)


if __name__ == "__main__":
    main()



