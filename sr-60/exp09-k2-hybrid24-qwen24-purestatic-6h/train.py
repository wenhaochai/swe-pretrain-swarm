"""Pure-Static Cross-Family K=2 6h Flagship Orchestrator (`exp09_k2_purestatic_6h`).

100% Pure-Static (ZERO hand-built copy/pointer modules, ZERO logit bonuses, ZERO TTA):
  - Shared pre-CUDA setup ONCE: CopyTikTok (V=32,768 + dynamic system_bodies) + retok + pretag
    + async metadata + repo-disjoint unseen `val_docs` holdout.
  - Member 0 (`m0`, Family A): 24L x 1024D CompleteP Hybrid Copy-GAU+SwiGLU (419.76M) +
    4-tap <eos>-isolated Pre-Attn K/V ShortConv + Bilateral DualSurface + RowEq-AdamH(0.15) +
    NEFTune(0.06->0) + emb_drop(0.05) + wd_emb(0.04) + Auto-Curated ExtraRoleGate +
    Sphere-SWA + Zero-FLOP Folded 1/tau* lm_head.
  - Member 1 (`m1`, Family B): 24L x 1024D Qwen3-Plus (360.9M) + 5 Untied Value Embeddings +
    4-tap <eos>-isolated Pre-Attn K/V ShortConv + 3:1 SWA-2048:Full-32K Native Hopper FA3 +
    396-CTA SM90 Asymmetric Sigmoid Softcap + InSurface + NEFTune + Auto-Curated ExtraRoleGate +
    Partial-Sphere SWA + Post-Softcap head_tau.
  - Joint Cross-Family Pure-Static Log-Prob Mixture (`ensemble.json`): exact 21-point `w0` sweep
    on token-aligned unseen-repo `val_docs` target log-probs via `dist.all_reduce`.
"""
import argparse
import datetime
import gc
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_infra as DI
import model as ENS_M
import train_hybrid as TH
import train_qwen as TQ


def parse():
    ap = argparse.ArgumentParser()
    # Core I/O & Wall Budget (6h flagship: 21,600s total including ~85s scoring)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total_wall_s", type=float, default=21350.0)
    ap.add_argument("--reserve_end_s", type=float, default=120.0)
    ap.add_argument("--m0_frac", type=float, default=0.50)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--num_models", type=int, default=2)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--verify_at_end", type=int, default=1)

    # Shared Tokenizer & Corpus (matches train_qwen.py verbatim)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--fit_docs", type=int, default=2200)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--work_match_block", type=int, default=128)

    # Member 0 (Family A: 24L CompleteP Hybrid Copy-GAU+KVsconv, 419.76M)
    ap.add_argument("--hybrid_layers", type=int, default=24)
    ap.add_argument("--hybrid_hidden", type=int, default=1024)
    ap.add_argument("--hybrid_mlp_dim", type=int, default=2048)
    ap.add_argument("--hybrid_heads", type=int, default=16)
    ap.add_argument("--hybrid_kv_heads", type=int, default=16)
    ap.add_argument("--hybrid_head_dim", type=int, default=64)
    ap.add_argument("--hybrid_rope_dim", type=int, default=32)
    ap.add_argument("--hybrid_lr_mult", type=float, default=0.88)
    ap.add_argument("--hybrid_head_row_eq", type=float, default=0.15)
    ap.add_argument("--hybrid_wd_emb", type=float, default=0.04)
    ap.add_argument("--hybrid_emb_drop", type=float, default=0.05)
    ap.add_argument("--hybrid_neftune", type=float, default=0.06)
    ap.add_argument("--hybrid_stage1_t", type=int, default=16384)
    ap.add_argument("--hybrid_stage2_t", type=int, default=32768)
    ap.add_argument("--hybrid_stage1_end", type=float, default=0.18)
    ap.add_argument("--hybrid_stage2_end", type=float, default=0.72)
    ap.add_argument("--hybrid_swa_start", type=float, default=0.76)
    ap.add_argument("--hybrid_swa_every", type=int, default=16)
    ap.add_argument("--hybrid_extra_p_t0", type=float, default=0.38)
    ap.add_argument("--hybrid_extra_p_t1", type=float, default=0.16)
    ap.add_argument("--extra_role_w", type=float, default=0.55)

    # Member 1 (Family B: 24L Qwen3-Plus, 360.9M — exact exp06_qwen3_plus CLI)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=2560)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_theta", type=float, default=500000.0)
    ap.add_argument("--sliding_window", type=int, default=2048)
    ap.add_argument("--global_every", type=int, default=4)
    ap.add_argument("--use_kv_sconv", type=int, default=1)
    ap.add_argument("--sconv_init_std", type=float, default=0.02)
    ap.add_argument("--use_value_embeds", type=int, default=1)
    ap.add_argument("--num_ve_tables", type=int, default=5)
    ap.add_argument("--ve_gate_dim", type=int, default=32)
    ap.add_argument("--ve_gate_init_bias", type=float, default=-2.2)
    ap.add_argument("--use_logit_softcap", type=int, default=1)
    ap.add_argument("--softcap_scale", type=float, default=23.0)
    ap.add_argument("--softcap_shift", type=float, default=5.0)
    ap.add_argument("--softcap_div", type=float, default=7.5)
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surface_head", type=int, default=1)
    ap.add_argument("--tokens_per_gpu", type=int, default=32768)
    ap.add_argument("--stage1_t", type=int, default=8192)
    ap.add_argument("--stage2_t", type=int, default=16384)
    ap.add_argument("--stage3_t", type=int, default=32768)
    ap.add_argument("--stage2_frac", type=float, default=0.52)
    ap.add_argument("--stage3_frac", type=float, default=0.72)
    ap.add_argument("--ce_chunk", type=int, default=2048)
    ap.add_argument("--use_smem_ce", type=int, default=1)
    ap.add_argument("--lr_muon", type=float, default=0.012)
    ap.add_argument("--lr_adam", type=float, default=0.0040)
    ap.add_argument("--lr_ve_scale", type=float, default=1.0)
    ap.add_argument("--wd_emb", type=float, default=0.0)
    ap.add_argument("--wd_ve", type=float, default=0.01)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--cooldown_frac", type=float, default=0.28)
    ap.add_argument("--min_lr_frac", type=float, default=0.01)
    ap.add_argument("--cooldown_power", type=float, default=1.5)
    ap.add_argument("--beta2_base", type=float, default=0.98)
    ap.add_argument("--beta2_cool", type=float, default=0.99)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--p1_tier_a", type=float, default=0.85)
    ap.add_argument("--p1_res0_rel", type=float, default=0.55)
    ap.add_argument("--p1_dup_rel", type=float, default=0.45)
    ap.add_argument("--p1_max_wins", type=int, default=3)
    ap.add_argument("--p2_tier_a", type=float, default=0.75)
    ap.add_argument("--p2_res0_rel", type=float, default=0.16)
    ap.add_argument("--p2_dup_rel", type=float, default=0.22)
    ap.add_argument("--p2_max_wins", type=int, default=1)
    ap.add_argument("--repo_alpha", type=float, default=0.35)
    ap.add_argument("--emb_drop", type=float, default=0.04)
    ap.add_argument("--mlp_drop", type=float, default=0.04)
    ap.add_argument("--head_drop", type=float, default=0.04)
    ap.add_argument("--drop_anneal_start", type=float, default=0.72)
    ap.add_argument("--emb_drop_anneal", type=int, default=0)
    ap.add_argument("--neftune_eta", type=float, default=0.06)
    ap.add_argument("--neftune_anneal_start", type=float, default=0.55)
    ap.add_argument("--neftune_anneal_end", type=float, default=0.72)
    ap.add_argument("--w_ctx_min", type=float, default=0.15)
    ap.add_argument("--loss_floor_s", type=float, default=0.0)
    ap.add_argument("--tau_synth", type=float, default=0.08)
    ap.add_argument("--tau_ctx", type=float, default=0.12)
    ap.add_argument("--floor_anneal_start", type=float, default=0.72)
    ap.add_argument("--floor_anneal_end", type=float, default=0.90)
    ap.add_argument("--k_val_probe", type=int, default=32)
    ap.add_argument("--k_train_probe", type=int, default=32)
    ap.add_argument("--probe_max_wins", type=int, default=0)
    ap.add_argument("--swa_start_frac", type=float, default=0.70)
    ap.add_argument("--swa_short_frac", type=float, default=0.88)
    ap.add_argument("--swa_max_snaps", type=int, default=80)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_p_t0", type=float, default=0.40)
    ap.add_argument("--extra_p_t1", type=float, default=0.20)
    ap.add_argument("--extra_mid_start", type=float, default=0.68)
    ap.add_argument("--extra_cool_start", type=float, default=0.80)
    ap.add_argument("--extra_t0_r2_keep", type=float, default=0.25)
    ap.add_argument("--extra_t1_r2_keep", type=float, default=0.20)
    ap.add_argument("--extra_t0_res0_prob", type=float, default=0.0)
    ap.add_argument("--extra_t0_unk_prob", type=float, default=0.25)
    ap.add_argument("--extra_soften_reg", type=int, default=1)
    ap.add_argument("--extra_role_gate", type=int, default=1)

    return ap.parse_args()


def _verify_k2_causality_and_stateless(out_dir: str, device: torch.device, log0):
    try:
        m = ENS_M.load(out_dir, device)
        T = min(64, m.context)
        ids = torch.randint(4, min(256, m.tok.vocab_size), (1, T), dtype=torch.long, device=device)
        lg1 = m.logits(ids)
        lg2 = m.logits(ids)
        stateless_diff = float((lg1 - lg2).abs().max().item())
        ids_pert = ids.clone()
        mid = T // 2
        ids_pert[0, mid:] = (ids_pert[0, mid:] + 7) % max(8, m.tok.vocab_size - 8) + 4
        lg_pert = m.logits(ids_pert)
        causal_diff = float((lg1[:, :mid] - lg_pert[:, :mid]).abs().max().item())
        log0(f"[verify_k2] causal_max_diff={causal_diff:.3e} stateless_max_diff={stateless_diff:.3e}")
        del m
    except Exception as e:
        log0(f"[verify_k2] warning: {e}")


def main():
    t_proc_start = time.perf_counter()
    args = parse()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # 1. Shared Pre-CUDA Fused Setup ONCE (shared CopyTikTok + retok + pretag + metadata)
    ctok, toks, cats, offs, phs, shs, meta, setup_info = DI.run_pre_cuda_fused_setup(
        data_dir=args.data, out_dir=args.out, vocab=args.vocab, fit_docs=args.fit_docs,
        seed=args.seed, rank=rank, world=world, max_docs=args.max_docs, workers=args.workers,
    )
    tmp_dir = setup_info["tmp_dir"]

    try:
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            device = torch.device("cpu")

        if world > 1:
            backend = "nccl" if use_cuda else "gloo"
            dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))

        def log0(msg: str):
            if rank == 0:
                print(f"[{time.perf_counter() - t_proc_start:6.1f}s] {msg}", flush=True)

        log0(
            f"[K=2 Cross-Family Setup] {setup_info['setup_s']:.1f}s "
            f"(bpe={setup_info['bpe_s']}s retok+tag={setup_info['retok_s']}s meta={setup_info['meta_s']}s ok={setup_info['meta_ok']}) | "
            f"docs={setup_info['n_docs']} toks={setup_info['total_toks']:,} V={ctok.vocab_size} "
            f"sys_bodies={len(ctok.system_bodies)} eos={ctok.eos_id}"
        )

        # Shared repo-disjoint unseen holdout (never trained on by either member!)
        val_docs, train_probe_docs, train_excl = DI.pick_matched_probe_docs(
            offs, meta, phs, k_val=args.k_val_probe, k_train=args.k_train_probe,
            seed=args.seed, pre_excl=setup_info.get("pre_excl"),
        )
        shard_of, _, eff_shards = DI.assign_shards_from_prompt_hashes(phs, args.n_shards, args.seed)
        p_inc_p1, st_p1 = DI.compute_selection_plan(
            offs, meta, args.p1_tier_a, args.p1_res0_rel, args.p1_dup_rel, args.repo_alpha, exclude_docs=train_excl
        )
        p_inc_p2, st_p2 = DI.compute_selection_plan(
            offs, meta, args.p2_tier_a, args.p2_res0_rel, args.p2_dup_rel, args.repo_alpha, exclude_docs=train_excl
        )
        log0(f"Probe: val_res1={len(val_docs)} train_res1={len(train_probe_docs)} excl={len(train_excl)} | P1={st_p1} | P2={st_p2}")

        split_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        holdout_repos = {meta[1][int(i)] for i in train_excl if int(i) < len(meta[1]) and meta[1][int(i)]}
        train_res1_repos = {
            meta[1][i] for i in range(min(len(meta[0]), len(meta[1])))
            if int(meta[0][i]) == 1 and meta[1][i]
        }

        # Synchronize wall budget across ranks before Member 0
        rem_t = torch.tensor(
            [max(20.0, float(args.total_wall_s) - (time.perf_counter() - t_proc_start) - float(args.reserve_end_s))],
            dtype=torch.float32, device=device,
        )
        if world > 1:
            dist.broadcast(rem_t, src=0)
        rem_total_s = float(rem_t.item())
        m0_budget_s = rem_total_s * max(0.25, min(0.75, float(args.m0_frac)))

        # 2. Train Member 0 (Family A: 24L CompleteP Hybrid Copy-GAU + 4-tap K/V ShortConv)
        seed_m0 = args.seed
        resamp_p1_m0 = DI.GoldenEpochResampler(p_inc_p1, seed=seed_m0 + 11)
        resamp_p2_m0 = DI.GoldenEpochResampler(p_inc_p2, seed=seed_m0 + 22)
        sd_m0, lps_m0, vb_m0, info_m0 = TH.train_hybrid_member(
            0, seed_m0, m0_budget_s, args,
            ctok, toks, cats, offs, shs, shard_of, eff_shards,
            resamp_p1_m0, resamp_p2_m0, val_docs, train_probe_docs,
            rank, world, device, use_cuda, t_proc_start, log0,
            do_compile=bool(args.compile),
            split_dir=split_dir, holdout_repos=holdout_repos, train_res1_repos=train_res1_repos,
        )

        # Save Member 0 immediately on rank 0 and free CPU state before Member 1
        if rank == 0:
            m0_dir = os.path.join(args.out, "m0")
            os.makedirs(m0_dir, exist_ok=True)
            with open(os.path.join(m0_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(info_m0["config"], f, indent=2)
            tmp_w = os.path.join(m0_dir, "weights.pt.tmp")
            torch.save(sd_m0, tmp_w)
            os.replace(tmp_w, os.path.join(m0_dir, "weights.pt"))
        del sd_m0
        gc.collect()
        if bool(args.compile) and hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        if use_cuda:
            torch.cuda.empty_cache()

        # Re-measure exact remaining wall budget for Member 1 so zero seconds are wasted
        rem1_t = torch.tensor(
            [max(10.0, float(args.total_wall_s) - (time.perf_counter() - t_proc_start) - float(args.reserve_end_s))],
            dtype=torch.float32, device=device,
        )
        if world > 1:
            dist.broadcast(rem1_t, src=0)
        m1_budget_s = float(rem1_t.item())

        # 3. Train Member 1 (Family B: 24L Qwen3-Plus — independent seed & data permutation!)
        seed_m1 = args.seed + 1009
        resamp_p1_m1 = DI.GoldenEpochResampler(p_inc_p1, seed=seed_m1 + 11)
        resamp_p2_m1 = DI.GoldenEpochResampler(p_inc_p2, seed=seed_m1 + 22)
        sd_m1, lps_m1, vb_m1, info_m1 = TQ.train_one_member(
            1, seed_m1, m1_budget_s, args,
            ctok, toks, cats, offs, shs, shard_of, eff_shards,
            resamp_p1_m1, resamp_p2_m1, val_docs, train_probe_docs,
            rank, world, device, use_cuda, t_proc_start, log0,
            do_compile=bool(args.compile),
            split_dir=split_dir, holdout_repos=holdout_repos, train_res1_repos=train_res1_repos,
        )

        if rank == 0:
            m1_dir = os.path.join(args.out, "m1")
            os.makedirs(m1_dir, exist_ok=True)
            with open(os.path.join(m1_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(info_m1["config"], f, indent=2)
            tmp_w = os.path.join(m1_dir, "weights.pt.tmp")
            torch.save(sd_m1, tmp_w)
            os.replace(tmp_w, os.path.join(m1_dir, "weights.pt"))
        del sd_m1
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        # 4. Exact Joint Pure-Static Cross-Family Calibration on aligned unseen-repo val_docs
        best_w0 = 0.50
        best_ens_bpb = float("nan")
        bpb_m0_cal = float("nan")
        bpb_m1_cal = float("nan")
        alphas = tuple(round(0.05 * k, 2) for k in range(21))
        if val_docs and lps_m0 is not None and lps_m1 is not None and lps_m0.numel() == lps_m1.numel():
            cand_bits = torch.zeros(len(alphas), dtype=torch.float64, device=device)
            if lps_m0.numel() > 0:
                lp0 = lps_m0.to(device=device, dtype=torch.float64)
                lp1 = lps_m1.to(device=device, dtype=torch.float64)
                ln2 = math.log(2.0)
                for ai, a in enumerate(alphas):
                    if a <= 0.0:
                        mix = lp1
                    elif a >= 1.0:
                        mix = lp0
                    else:
                        mix = torch.logaddexp(lp0 + math.log(a), lp1 + math.log(1.0 - a))
                    cand_bits[ai] = -mix.sum() / ln2
            if world > 1:
                dist.all_reduce(cand_bits, op=dist.ReduceOp.SUM)
            vb = float(vb_m0 if vb_m0 > 0 else vb_m1)
            if rank == 0 and vb > 0.0:
                bpb_m1_cal = float(cand_bits[0].item()) / vb
                bpb_m0_cal = float(cand_bits[-1].item()) / vb
                best_ens_bpb = float("inf")
                for ai, a in enumerate(alphas):
                    bpb_a = float(cand_bits[ai].item()) / vb
                    if bpb_a < best_ens_bpb:
                        best_ens_bpb = bpb_a
                        best_w0 = float(a)
                best_single = min(bpb_m0_cal, bpb_m1_cal)
                log0(
                    f"[K=2 Cross-Family Cal] m0(Hybrid)={bpb_m0_cal:.5f} m1(Qwen3)={bpb_m1_cal:.5f} "
                    f"ens={best_ens_bpb:.5f} (gain={best_ens_bpb - best_single:+.5f}) w=[{best_w0:.2f}, {1.0-best_w0:.2f}]"
                )

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "copy_tokenizer.json"))
            ens_doc = {
                "kind": "cross_family_k2_pure_static",
                "seq_len": int(args.stage3_t),
                "weights": [round(best_w0, 4), round(1.0 - best_w0, 4)],
                "members": [
                    {"family": "hybrid_gau", "dir": "m0", "weight": round(best_w0, 4)},
                    {"family": "qwen3_plus", "dir": "m1", "weight": round(1.0 - best_w0, 4)},
                ],
                "calibration": {
                    "val_bpb_m0_hybrid": round(bpb_m0_cal, 6) if math.isfinite(bpb_m0_cal) else None,
                    "val_bpb_m1_qwen3": round(bpb_m1_cal, 6) if math.isfinite(bpb_m1_cal) else None,
                    "val_bpb_ens": round(best_ens_bpb, 6) if math.isfinite(best_ens_bpb) else None,
                    "val_bytes": int(vb_m0),
                },
                "member_infos": [
                    {k: v for k, v in info_m0.items() if k != "config"},
                    {k: v for k, v in info_m1.items() if k != "config"},
                ],
                "wall_s": round(time.perf_counter() - t_proc_start, 2),
            }
            with open(os.path.join(args.out, "ensemble.json"), "w", encoding="utf-8") as f:
                json.dump(ens_doc, f, indent=2)
            log0(f"[K=2 DONE] saved {args.out}/ensemble.json wall={time.perf_counter()-t_proc_start:.1f}s")
            if bool(args.verify_at_end):
                _verify_k2_causality_and_stateless(args.out, device, log0)

        if world > 1:
            dist.barrier()
    finally:
        DI.cleanup_retok_dir(tmp_dir, rank)
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
