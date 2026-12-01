"""Exp01 Speedrun Trainer: Open-Track Hybrid Copy-Transformer (`CopyTransformer-294M`) at Native 32K
+ Fast `IsoHomoCopyTikTok` BPE (`V=32,768`, 28MB fit)
+ 9-Category Transducer-Canonicalized Copy/Hindsight Loss + `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 3-Bucket ZeRO-1 `ShardedSplitMuonH` + Wall-Clock WSD Schedule.
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import shutil
import sys
import time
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

import cuda_kernels as CK
import data_pipe as DP
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    # CopyTransformer-294M architecture
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=2560)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # Schedule
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.72)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Data curation & packing
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=75.0)
    # Fast IsoHomoCopyTikTok BPE fit (V=32,768)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=1800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=28.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=90.0)
    # 9-Category loss weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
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
    ap.add_argument("--anneal_min", type=float, default=0.30)
    ap.add_argument("--stage1_end", type=float, default=0.16)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Kernels & loop
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--save_reserve_s", type=float, default=30.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


def _cleanup_dir(path):
    if path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    if use_ddp:
        if torch.cuda.is_available():
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wall_budget = float(os.environ.get("NANOTB_BUDGET_SECONDS", os.environ.get("NANOTB_TRAIN_SECONDS", "660")))
    save_reserve = min(float(args.save_reserve_s), max(5.0, wall_budget * 0.15))

    retok_tmp_dir = None
    loader = None
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = DP.load_source_tokens(train_dir)
        src_dec = DP.SourceDecoder(tok_src_path)

        # 1. Start async metadata scan on rank 0 while BPE fit + parallel retok run
        meta_scanner = DP.AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        # 2. Fast IsoHomoCopyTikTok BPE fit strictly on --data/train
        t_tok0 = time.perf_counter()
        tok_path = os.path.join(args.out, "copy_tokenizer.json")
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok = DP.fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
            )
            ctok.save(tok_path)
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(tok_path)
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Parallel retokenization + 9-category escape-aware pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = DP.retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = DP.ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = DP.pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = DP.probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join metadata scan + Within-Repo PPS selection plan
        if rank == 0:
            raw_meta, meta_s, meta_err = meta_scanner.join()
            if raw_meta is not None and len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_meta
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            else:
                meta = raw_meta
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DP.compute_prompt_hashes_and_shards(
                toks, offs, tagger, args.stratify_shards, args.seed + 1000
            )
            p_inc, repo_ids, sel_stats = DP.compute_selection_plan(
                offs, meta, prompt_hashes, set(),
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            plan_pkg = (sess_hashes, shard_of, n_prompts, eff_shards, p_inc, repo_ids, sel_stats, meta_s, meta_err)
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        sess_hashes, shard_of, n_prompts, eff_shards, p_inc, repo_ids, sel_stats, meta_s, meta_err = plan_pkg
        resampler = DP.GoldenEpochResampler(p_inc, repo_ids, set(), seed=args.seed + 777)

        # 5. Native 32K single-stage eval-aligned bin packing
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        local_toks = (B_final // world) * T_final

        win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()]
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        layer_windows = [win_sched[i % len(win_sched)] for i in range(args.layers)]
        if layer_windows and all(w > 0 for w in layer_windows):
            layer_windows[-1] = -1

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return DP.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
            )

        epoch_cache = {(T_final, 0): pack_fn(T_final, 0)}

        # 6. Build CopyTransformer-294M
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            layers=args.layers,
            hidden=args.hidden,
            inter=args.inter,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            rope_dim=args.rope_dim,
            seq_len=T_final,
            window_schedule=win_sched,
            rope_theta=args.rope_theta,
            unet_skips=bool(args.unet_skips),
            use_holo=bool(args.use_holo),
            use_lexmix_v=bool(args.use_lexmix_v),
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
        )
        model = M.CopyTransformer(mcfg).to(device)
        model.init_weights(args.seed)
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            M.compile_blocks(dynamic=False)
            OZ.compile_optim_helpers()

        def make_opt():
            return OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
            )

        opt = make_opt()
        rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

        # Sync-Free Detached-Head TF-MTP-{2,3}
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), local_toks)
        if use_mtp:
            mtp_mod = DP.ToolCallMTPAdapter(args.hidden, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
            mtp_flat_views = []
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
                mtp_flat_views.append(fv)
                p.grad = fv
                off_m += nm

            def make_mtp_opt():
                return torch.optim.AdamW(
                    mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                    fused=torch.cuda.is_available(),
                )

            mtp_opt = make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        # 9-Category LUTs
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        head_works = []
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        def compute_aux_schedules(t_frac: float):
            if t_frac <= args.anneal_start:
                af_dead = af_src = 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
            p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
            if t_frac >= args.stage2_end:
                stg_s = 0.0
            elif t_frac <= args.stage1_end:
                stg_s = 1.0
            else:
                stg_s = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
            beta_conj_cur = (args.beta_conj_max * stg_s) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg_s) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg_s) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cur: float, t_frac_cur: float, do_prof: bool = False):
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
            if do_prof and device.type == "cuda":
                ev0, ev1, ev2, ev3, ev4 = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                ev0.record()

            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur)

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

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
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            opt.zero_grad()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            if opt.use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos,
                    bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_bf16,
                )
            else:
                h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos)
            if do_prof and device.type == "cuda":
                ev1.record()

            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_bf16_view, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.head_sh_g, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_bf16_view.detach()
                emb_det = model.embed.weight.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    z3 = mtp_mod.head3(
                        h.index_select(0, idx3),
                        emb_det.index_select(0, tgt.index_select(0, idx3)),
                        emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                    )
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam3_cur * loss3
            if do_prof and device.type == "cuda":
                ev2.record()

            total_loss.backward()
            if do_prof and device.type == "cuda":
                ev3.record()

            mtp_work = None
            if mtp_active and use_ddp and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            head_w = head_works[0] if head_works else None
            opt.step(lr_cur, adam_lr_cur, head_g_sh=opt.head_sh_g, head_work=head_w, mom_override=mom_cur)

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            if do_prof and device.type == "cuda":
                ev4.record()
                ev4.synchronize()
                if rank == 0:
                    print(
                        f"[prof_cuda_events] fwd={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
            return loss_main

        # 7. Fast compile/allocator warmup (zero weight leak)
        if args.compile and device.type == "cuda":
            init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            warm_loader = DP.StageLoader(
                toks, cats_mmap, T_final, B_final, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            )
            for _ in range(2):
                run_step(warm_loader.next(device), 0.0, 0.0, 1.0, 0.85, 0.05)
            warm_loader.stop()
            model.load_state_dict(init_sd)
            del init_sd
            opt = make_opt()
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict(init_mtp_sd)
                del init_mtp_sd
                mtp_opt = make_mtp_opt()
                mtp_flat_buf.zero_()

        loader = DP.StageLoader(
            toks, cats_mmap, T_final, B_final, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        )
        first_batch = loader.next(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        t_loop0 = time.perf_counter()
        train_end_wall = t_wall0 + max(10.0, wall_budget - save_reserve)
        loop_span_est = max(1.0, train_end_wall - t_loop0)

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            n_trunk = sum(p.numel() for p in model.layers.parameters())
            print(
                f"[setup] wall={t_loop0 - t_wall0:.1f}s budget={wall_budget:.0f}s loop_est={loop_span_est:.1f}s "
                f"tok_fit={t_tok_fit:.1f}s retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} "
                f"params={n_params/1e6:.2f}M(trunk={n_trunk/1e6:.2f}M) "
                f"L={args.layers} D={args.hidden} I={args.inter} H={args.heads} T={T_final} B={B_final} "
                f"FA3=(glob={fa3_glob},win={fa3_win}) smem_ce={smem_ok} windows={layer_windows}",
                flush=True,
            )

        # 8. Wall-Clock Speedrun Training Loop
        step = 0
        total_tokens = 0
        ctrl = torch.zeros(2, dtype=torch.float32, device=device)
        t_last_log = t_loop0
        last_log_step = 0

        while True:
            step += 1
            total_tokens += B_final * T_final
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            if rank == 0:
                now = time.perf_counter()
                if args.max_steps > 0:
                    tf = min(1.0, (step - 0.5) / float(max(1, args.max_steps)))
                    stop = 1.0 if step > args.max_steps else 0.0
                else:
                    tf = min(1.0, max(0.0, (now - t_loop0) / loop_span_est))
                    stop = 1.0 if now >= train_end_wall else 0.0
                ctrl[0] = tf
                ctrl[1] = stop
            if use_ddp:
                dist.broadcast(ctrl, src=0)
            t_frac_cur = float(ctrl[0].item())
            if float(ctrl[1].item()) >= 0.5 and step > 1:
                step -= 1
                total_tokens -= B_final * T_final
                break

            lr_cur, af_cur, mom_cd_cur = DP.clock_wsd_schedule(
                step, t_frac_cur, peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(args.mom_cooldown),
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            mom_base = 0.85 + 0.10 * min(1.0, step / 200.0)
            mom_cur = mom_base * (1.0 - 0.5 * mom_cd_cur) + 0.85 * (0.5 * mom_cd_cur)

            loss_t = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cur, t_frac_cur,
                do_prof=(step == 10),
            )

            if rank == 0 and (step == 1 or step % args.log_every == 0 or (args.max_steps > 0 and step == args.max_steps)):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                dt_log = max(1e-6, now - t_last_log)
                ds = max(1, step - last_log_step)
                ms_step = 1000.0 * dt_log / ds
                tok_s = (ds * B_final * T_final) / dt_log
                ta_cnt = max(1.0, float(args_stats_out[1].item()))
                ta_nll = float(args_stats_out[0].item()) / ta_cnt
                print(
                    f"step={step:5d} wall={now-t_wall0:6.1f}s tf={t_frac_cur:.3f} "
                    f"ms/step={ms_step:6.1f} tok/s={tok_s/1e6:.2f}M "
                    f"loss={float(loss_t.item()):.4f} ta_nll={ta_nll:.4f} lr={lr_cur:.5f}",
                    flush=True,
                )
                t_last_log = now
                last_log_step = step

            if args.max_steps > 0 and step >= args.max_steps:
                break

        # 9. Sync FP32 master weights back to model & save checkpoint
        if device.type == "cuda":
            torch.cuda.synchronize()
        opt.sync_to_model()
        if use_ddp:
            dist.barrier()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            cfg_out = {
                "model": mcfg,
                "train": {
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "wall_seconds": round(time.perf_counter() - t_wall0, 2),
                    "setup_seconds": round(t_loop0 - t_wall0, 2),
                    "loop_seconds": round(time.perf_counter() - t_loop0, 2),
                    "seed": int(args.seed),
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(sd, os.path.join(args.out, "model.pt"))
            print(
                f"[done] steps={step} tokens={total_tokens/1e9:.3f}B wall={time.perf_counter()-t_wall0:.1f}s",
                flush=True,
            )

        if use_ddp:
            dist.barrier()
    finally:
        if loader is not None:
            loader.stop()
        if use_ddp:
            dist.barrier()
        if rank == 0:
            _cleanup_dir(retok_tmp_dir)
        if use_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
