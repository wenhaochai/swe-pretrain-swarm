"""sr-36 Group B [B][60m] / [B][6h] Full-Corpus Pure-Static Anti-Memorization Trainer.

Builds-on: sr-35/exp04-scaled420m-hybrid-swigluttt-2h (0.11979 NEW #1 OVERALL, 24L x 1024D x 2048M, pure static SWA).
Rule-1 compliant: 100% pure static causal LM (static weights only).
Claim issue: #091f5fa (zero overlap across Group B).

Supports all 6 claimed Group B axes via clean CLI toggles + live train_seen_res1 vs val_unseen_res1 gap logging:
  - Axis B1: --turncrop_prob (TurnCrop-Aug on epoch >= 1, off in cooldown t >= 0.80)
  - Axis B2: --ctx_reg_floor (retain context-loss floor + Agent-FLAN tc_shell split)
  - Axis B3: --lookahead_k / --lookahead_alpha (online Lookahead with Hyperball norm preservation)
  - Axis B4: --late_batch_ramp_frac (2x grad_accum late-epoch batch ramp + lr*2^0.35, DDP-safe)
  - Axis B5: --sam_every / --sam_rho (Periodic-SAM with adaptive weight-norm perturbation, DDP-safe)
  - Axis B6: --k_members 2 / --bag_drop_frac 0.15 (pure-static equal-compute K=2 ensemble / complementary repo-bagging)
"""
import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import timedelta

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import extra_streamer as ES
import lexical as LEX
import model as M
import optim_zero1 as OZ
import prep_utils as PU


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1337)
    # exp07c [B][60m] Pure-Static Deep24 (457.4M, 0% Muon pad, 6 global 32K layers)
    # + Bilateral Compile-Away DualSurface + RowEq-AdamH + SystemBodyMacro + x0-MLP(0.1)
    # + Full-Core-Tool Runtime Curated Extra Ring Buffer ([0.56..0.76]->0.00) + FBall(0.85) + Live-Sphere Cooldown PEMA/SWA:
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2560)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)  # Global batch at Stage 3 (world=8 -> 1 seq/GPU = 262,144 tok/step)
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")  # Strictly monotonic SSSL (6 full-32K global layers @3,7,11,15,19,23)
    ap.add_argument("--m1_window_schedule", type=str, default="1024,2048,8192,-1")  # Monotonic ascending 4-cycle (Wide16: 4 global layers @3,7,11,15)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--m1_holo_gammas", type=str, default="0.38,0.68,0.88")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--m1_rope_theta", type=float, default=500000.0)
    ap.add_argument("--lr_mult", type=float, default=0.85)
    # Budget: [B][60m] <= 3600s (train_budget_s=3495s -> ~3498s train_wall + ~42s 8xH100 K=1 score = ~3540s <= 3600s!)
    ap.add_argument("--train_budget_s", type=float, default=3495.0)
    ap.add_argument("--retok_max_s", type=float, default=95.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    # Schedule & loss weights (10:00 UTC owner directive: linear WSD + norm-preserving MuonH; pure-cooldown SWA/PEMA + FBall)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--seq_switch_frac", type=float, default=0.18)  # Switch 16K->32K at t=0.18 so 6 global 32K layers train 82% of run!
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--lr_shape", type=str, default="linear")  # 2026-12-02 10:00 UTC directive: linear WSD beats AIR/MuonC
    ap.add_argument("--cd_b2_max", type=float, default=0.992)
    ap.add_argument("--cd_b2_start", type=float, default=0.76)
    ap.add_argument("--swa_start", type=float, default=0.80)  # Wide pure-target SWA window (strictly post-extra cooldown)
    ap.add_argument("--swa2_start", type=float, default=0.88)  # Tight late-cooldown pure-target SWA window
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)  # Pure post-extra cooldown Power-EMA (0% off-domain extra contamination)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--fball_final_scale", type=float, default=0.85)  # Kosson et al. 2026 LR-weighted Frobenius sphere contraction
    ap.add_argument("--fball_start", type=float, default=0.58)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--one_win_per_sess", type=int, default=1)  # 1-win rotating eval-aligned FFD on /data/train (avoids MultipassFullWin +0.01120 copy regression)
    ap.add_argument("--ctx_warmup", type=int, default=8192)  # 4096 at 16K, 8192 at 32K for non-initial rotating windows w>0
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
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
    ap.add_argument("--anneal_start", type=float, default=0.58)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=2048)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    # Group B Anti-Memorization Axes & Compile-Away DualSurface
    ap.add_argument("--turncrop_prob", type=float, default=0.0)
    ap.add_argument("--turncrop_off_frac", type=float, default=0.80)
    ap.add_argument("--ctx_reg_floor", type=int, default=0)
    ap.add_argument("--lookahead_k", type=int, default=0)
    ap.add_argument("--lookahead_alpha", type=float, default=0.50)
    ap.add_argument("--late_batch_ramp_frac", type=float, default=1.01)
    ap.add_argument("--sam_every", type=int, default=0)
    ap.add_argument("--sam_rho", type=float, default=0.05)
    ap.add_argument("--k_members", type=int, default=1)
    ap.add_argument("--bag_drop_frac", type=float, default=0.0)
    ap.add_argument("--member_specs", type=str, default="24:1024:2560:16:16")  # Deep24 (457.4M, 0% Muon pad, +458 steps in 60m)
    ap.add_argument("--eval_temp_cal", type=int, default=1)  # Single-pass unseen-repo static tau folded into lm_head.weight
    ap.add_argument("--sub10", type=int, default=0)  # Full /data/train corpus (0 = full, 1 = sub10 proxy)
    ap.add_argument("--fix_repo_norm", type=int, default=1)  # 1: remove /mean_q res0-only repo inflation (credit @sr-43/@sr-39)
    ap.add_argument("--use_in_surface", type=int, default=1)  # Compile-away 4-channel subword input surface (credit @sr-26)
    ap.add_argument("--use_surf_head", type=int, default=1)  # Compile-away 4-channel subword output head surface (credit @sr-26)
    ap.add_argument("--head_row_eq", type=float, default=0.15)  # RowEq-AdamH radial restoring force on private slice :D//2
    ap.add_argument("--emb_drop", type=float, default=0.0)  # 0.0 per DEAD_ENDS.md §1.4 (<1.5 epoch sub-saturation regime)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--drop_anneal_start", type=float, default=0.45)
    ap.add_argument("--drop_anneal_end", type=float, default=0.67)
    ap.add_argument("--emb_wd", type=float, default=0.005)  # Schedule-coupled AdamC wd_emb = emb_wd * (lr / peak_lr) (credit @sr-27)
    ap.add_argument("--logit_zloss", type=float, default=0.0)  # 0.0 on fixed-sphere Hyperball AdamH (avoids z_loss entropy floor; matches 0.19859 exp07a)
    ap.add_argument("--neftune_rel", type=float, default=0.0)
    ap.add_argument("--use_mlp_x0", type=int, default=1)  # Zero-cost pre-SwiGLU x0 surface anchor inside _GGPostPreFusedFn (credit @sr-05 #9cc7e6e)
    ap.add_argument("--mlp_x0_init", type=float, default=0.1)  # +0.1 breaks RMSNorm sign-symmetry saddle (4-seed -0.02330 BPB OOS win)
    # Train-Score Alignment & Packing Efficiency Upgrades
    ap.add_argument("--golden_part_tile", type=int, default=0)  # 0 on primary /data/train (uses 1-win rotating FFD; extra/ uses golden_part_tile=1)
    ap.add_argument("--orphan_damp", type=int, default=1)  # Retag continuation-prefix ungrounded copy tokens (cat 7->9 in [sf, orphan_prefix))
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)  # Dampen ungrounded orphan-copy loss weight relative to w7_cur
    ap.add_argument("--ctx_only_conj", type=int, default=1)  # Apply conjugate smoothing strictly to context cats {0,2,3,8}, never evaluated tool_args {6,7,9}
    ap.add_argument("--conj_end", type=float, default=0.92)  # Sustain context-only conjugate smoothing through t=0.92
    ap.add_argument("--unbiased_mtp", type=int, default=0)  # 0 per #28ffad2 4-seed single-factor readout (unbiased_mtp=1 regressed OOS copy +0.00328)
    # Zero-Wait Async Curated Extra Corpus Streaming & Bounded <=2.4GB /dev/shm Rolling-Eviction Ring Buffer
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_a_subsets", type=str, default="auto")  # §1.2 runtime subset discovery (zero hardcoded subset names)
    ap.add_argument("--extra_a_r0_only", type=int, default=1)  # Filter extra/a to repo_key NOT in train_res1_repos!
    ap.add_argument("--extra_b_subsets", type=str, default="auto")
    ap.add_argument("--extra_c_subsets", type=str, default="auto")
    ap.add_argument("--extra_oh_norm", type=int, default=1)
    ap.add_argument("--extra_prob_main", type=float, default=0.36)
    ap.add_argument("--extra_prob_end", type=float, default=0.00)
    ap.add_argument("--extra_a_share", type=float, default=0.18)
    ap.add_argument("--extra_c_share", type=float, default=0.34)
    ap.add_argument("--extra_anneal_start", type=float, default=0.56)
    ap.add_argument("--extra_anneal_end", type=float, default=0.76)
    ap.add_argument("--extra_shard_tokens", type=int, default=12000000)
    ap.add_argument("--extra_max_live_shards", type=int, default=20)  # <= 20 shards/tier * 36MB * 3 tiers = <= 2.16GB /dev/shm!
    ap.add_argument("--extra_max_tokens_a", type=int, default=2600000000)
    ap.add_argument("--extra_max_tokens_b", type=int, default=5500000000)
    ap.add_argument("--extra_max_tokens_c", type=int, default=4500000000)
    ap.add_argument("--extra_scale_by_budget", type=int, default=1)  # Auto-calibrate crc32 pre-thinning volume to wall budget
    ap.add_argument("--extra_max_per_repo", type=int, default=100)
    # Memorization-gap unseen-repo probe
    ap.add_argument("--eval_gap", type=int, default=1)
    ap.add_argument("--mid_evals", type=int, default=1)  # 1: single @76% checkpoint gap check (~6s); 0: post-loop only
    ap.add_argument("--n_holdout_repos", type=int, default=24)
    ap.add_argument("--n_seen_eval", type=int, default=32)
    ap.add_argument("--n_unseen_eval", type=int, default=48)
    # Smoke / debug controls
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    return ap.parse_args()


def _parse_member_specs(args, k_mem: int):
    raw = str(getattr(args, "member_specs", "") or "").strip()
    if not raw:
        return [
            {
                "layers": int(args.layers),
                "hidden": int(args.hidden),
                "mlp_dim": int(args.mlp_dim),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
            }
            for _ in range(k_mem)
        ]
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    specs = []
    for p in parts:
        toks = [int(x) for x in p.split(":")]
        if len(toks) == 4:
            L, D, M_d, H = toks
            KV = H
        elif len(toks) == 5:
            L, D, M_d, H, KV = toks
        else:
            raise ValueError(f"Invalid member_spec '{p}': expected L:D:M:H[:KV]")
        specs.append({"layers": L, "hidden": D, "mlp_dim": M_d, "heads": H, "kv_heads": KV})
    while len(specs) < k_mem:
        specs.append(dict(specs[-1]))
    return specs[:k_mem]


def _build_model_cfg(args, ctok: M.CopyTikTok, eot_id: int, spec: dict = None, member_idx: int = 0):
    m1_ws = str(getattr(args, "m1_window_schedule", "") or "").strip()
    ws_str = m1_ws if (member_idx == 1 and m1_ws) else str(args.window_schedule)
    w_sched = tuple(int(x) for x in ws_str.split(",") if x.strip())
    m1_hg = str(getattr(args, "m1_holo_gammas", "") or "").strip()
    hg_str = m1_hg if (member_idx == 1 and m1_hg) else str(getattr(args, "holo_gammas", "0.35,0.65,0.82"))
    h_gammas = tuple(float(x) for x in hg_str.split(",") if x.strip())
    m1_rt = float(getattr(args, "m1_rope_theta", 0.0) or 0.0)
    r_theta = m1_rt if (member_idx == 1 and m1_rt > 0.0) else float(args.rope_theta)
    L = int(spec["layers"]) if spec is not None else int(args.layers)
    D = int(spec["hidden"]) if spec is not None else int(args.hidden)
    M_d = int(spec["mlp_dim"]) if spec is not None else int(args.mlp_dim)
    H = int(spec["heads"]) if spec is not None else int(args.heads)
    KV = int(spec["kv_heads"]) if spec is not None else int(args.kv_heads)
    head_dim = D // H if spec is not None else int(args.head_dim)
    cfg = dict(M.CONFIG)
    cfg.update(
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=int(eot_id),
        hidden=D,
        mlp_dim=M_d,
        layers=L,
        heads=H,
        kv_heads=KV,
        gate_groups=int(args.gate_groups),
        emb_drop=float(getattr(args, "emb_drop", 0.0)),
        neftune_rel=float(getattr(args, "neftune_rel", 0.0)),
        use_mlp_x0=bool(int(getattr(args, "use_mlp_x0", 1))),
        mlp_x0_init=float(getattr(args, "mlp_x0_init", 0.1)),
        head_dim=head_dim,
        rope_dim=min(int(args.rope_dim), head_dim),
        ve_gate_dim=min(32, head_dim),
        unet_skips=True,
        global_shift_nope=True,
        diag_beta_low=0.05,
        diag_beta_high=0.80,
        use_ctw_isocopy=True,
        use_holo=True,
        use_lexmix_v=True,
        use_ssmax=False,
        use_attn_sink=False,
        use_recency=True,
        use_lexsym_init=True,
        s_iso_init=0.25,
        ctw0_diag_init=0.5,
        ctw0_bias_init=-2.0,
        holo_gammas=h_gammas,
        atom_init=0.25,
        window_schedule=w_sched,
        window_pattern="SSSL",
        short_window=2048,
        rope_theta=r_theta,
        eps=1e-5,
        seq_len=int(args.seq_len),
    )
    return cfg


def _build_eval_windows(eval_docs: list, seq_len: int):
    """Build deterministic FLOP-sorted `(doc, lo, hi, sf)` window list + exact `tot_bytes` across valid docs."""
    S = max(1, seq_len // 2)
    sorted_docs = sorted(eval_docs, key=lambda d: len(d["ids"]), reverse=True)
    windows = []
    tot_bytes = 0.0
    for doc in sorted_docs:
        ids_np = doc["ids"]
        a_mask = doc["a_mask"]
        n_tok = len(ids_np)
        if n_tok < 2 or doc["a_bytes"] <= 0:
            continue
        tot_bytes += float(doc["a_bytes"])
        lo, prev = 0, 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            if hi - lo > sf and bool(a_mask[lo:hi][sf:].any()):
                windows.append((doc, lo, hi, sf))
            if hi == n_tok:
                break
            prev = hi
            lo += S
    windows.sort(key=lambda w: (w[2] - w[1]), reverse=True)
    return windows, tot_bytes


@torch.no_grad()
def eval_premasked_docs_ddp(
    models, weights, eval_docs: list, ctok: M.CopyTikTok, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool,
):
    """Window-sharded multi-GPU exact AgenticBPB evaluation (K=1 or K>=2 static ensemble)."""
    if isinstance(models, M.MHGAU):
        models = [models]
    for m in models:
        m.eval()
    wrapper = M._M(models, weights, ctok, device, seq_len)
    ln2 = math.log(2.0)

    windows, tot_bytes = _build_eval_windows(eval_docs, seq_len)
    acc = torch.zeros(6, dtype=torch.float64, device=device)  # bits, bytes, s_bits, s_bytes, c_bits, c_bytes
    if rank == 0:
        acc[1] = tot_bytes
    for doc, lo, hi, sf in windows[rank::world]:
        ids_np = doc["ids"]
        cats_np = doc["cats"]
        a_mask = doc["a_mask"]
        tok_blen = doc["tok_blen"]
        ids_2d = torch.from_numpy(ids_np[lo:hi].astype(np.int64)).unsqueeze(0).to(device)
        logits = wrapper.logits(ids_2d)[0]
        T_w = hi - lo
        sel_np = a_mask[lo:hi][sf:T_w]
        sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
        nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_2d[0, sf:T_w], reduction="none") / ln2
        acc[0] += nll_bits[sel_t].double().sum()

        cats_w = cats_np[lo + sf:hi]
        blen_w = tok_blen[lo + sf:hi]
        m6 = sel_np & (cats_w == 6)
        m7 = sel_np & (cats_w == 7)
        if m6.any():
            m6_t = torch.from_numpy(m6).to(device=device, dtype=torch.bool)
            acc[2] += nll_bits[m6_t].double().sum()
            acc[3] += float(blen_w[m6].sum())
        if m7.any():
            m7_t = torch.from_numpy(m7).to(device=device, dtype=torch.bool)
            acc[4] += nll_bits[m7_t].double().sum()
            acc[5] += float(blen_w[m7].sum())

    if use_ddp:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    v = acc.cpu().tolist()
    return {
        "bpb": (v[0] / v[1]) if v[1] > 0 else float("inf"),
        "synth_bpb": (v[2] / v[3]) if v[3] > 0 else float("inf"),
        "copy_bpb": (v[4] / v[5]) if v[5] > 0 else float("inf"),
    }


@torch.no_grad()
def eval_temp_grid_ddp(
    model: M.MHGAU, eval_docs: list, ctok: M.CopyTikTok, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool,
    taus=(0.86, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.08, 1.10, 1.12, 1.15),
):
    """Window-sharded single-pass static temperature grid search on unseen-repo holdout."""
    model.eval()
    wrapper = M._M([model], [1.0], ctok, device, seq_len)
    ln2 = math.log(2.0)
    n_t = len(taus)
    windows, tot_bytes = _build_eval_windows(eval_docs, seq_len)
    acc = torch.zeros(n_t + 1, dtype=torch.float64, device=device)  # [bits_tau_0..n_t-1, bytes]
    if rank == 0:
        acc[n_t] = tot_bytes
    for doc, lo, hi, sf in windows[rank::world]:
        ids_np = doc["ids"]
        a_mask = doc["a_mask"]
        ids_2d = torch.from_numpy(ids_np[lo:hi].astype(np.int64)).unsqueeze(0).to(device)
        logits = wrapper.logits(ids_2d)[0]
        T_w = hi - lo
        sel_np = a_mask[lo:hi][sf:T_w]
        sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
        l_sel = logits[sf - 1:T_w - 1][sel_t]
        y_sel = ids_2d[0, sf:T_w][sel_t]
        for ti, tau in enumerate(taus):
            acc[ti] += (F.cross_entropy(l_sel * (1.0 / float(tau)), y_sel, reduction="sum") / ln2).double()
    if use_ddp:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    v = acc.cpu().tolist()
    tot_b = v[n_t]
    if tot_b <= 0.0:
        return 1.0, 0.0, 0.0
    bpbs = [v[i] / tot_b for i in range(n_t)]
    idx_1 = min(range(n_t), key=lambda i: abs(taus[i] - 1.0))
    best_i = int(min(range(n_t), key=lambda i: bpbs[i]))
    return float(taus[best_i]), float(bpbs[best_i]), float(bpbs[idx_1])


@torch.no_grad()
def eval_ens_weights_ddp(
    models: list, eval_docs: list, ctok: M.CopyTikTok, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool,
):
    """Window-sharded 2-fold OOS-gated static (w0, beta_geo, alpha_poe) Hybrid Linear+PoE calibration on unseen-repo holdout."""
    k_m = len(models)
    if k_m <= 1 or not eval_docs:
        return [1.0 / max(1, k_m)] * max(1, k_m), 0.0, 1.0, 0.0, 0.0, "single_or_empty"

    for m in models:
        m.eval()
    wrappers = [M._M([m], [1.0], ctok, device, seq_len) for m in models]
    ln2 = math.log(2.0)

    if k_m == 2:
        w0_grid = (0.35, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 0.65)
        bg_pos_grid = (0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
        ap_grid = (1.00, 1.03, 1.06, 1.10)
        cands = []
        cand_map = {}
        for wi, w0 in enumerate(w0_grid):
            cand_map[(wi, 0.0, 1.00)] = len(cands)
            cands.append((w0, 0.0, 1.00))
            for ap in ap_grid:
                for bg in bg_pos_grid:
                    cand_map[(wi, bg, ap)] = len(cands)
                    cands.append((w0, bg, ap))
        n_cand = len(cands)
        docs_sorted = sorted(eval_docs, key=lambda d: len(d["ids"]))
        fit_docs = docs_sorted[0::2]
        ver_docs = docs_sorted[1::2]
        fit_wins, fit_bytes = _build_eval_windows(fit_docs, seq_len)
        ver_wins, ver_bytes = _build_eval_windows(ver_docs, seq_len)
        if fit_bytes > 0.0 and ver_bytes > 0.0:
            tagged_wins = (
                [(d, lo, hi, sf, 0) for (d, lo, hi, sf) in fit_wins]
                + [(d, lo, hi, sf, 1) for (d, lo, hi, sf) in ver_wins]
            )
            acc = torch.zeros(2 * n_cand + 2, dtype=torch.float64, device=device)
            if rank == 0:
                acc[2 * n_cand] = fit_bytes
                acc[2 * n_cand + 1] = ver_bytes
            chunk = 4096
            for doc, lo, hi, sf, fold_id in tagged_wins[rank::world]:
                ids_np = doc["ids"]
                a_mask = doc["a_mask"]
                ids_2d = torch.from_numpy(ids_np[lo:hi].astype(np.int64)).unsqueeze(0).to(device)
                T_w = hi - lo
                sel_np = a_mask[lo:hi][sf:T_w]
                if not np.any(sel_np):
                    continue
                sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
                y_sel = ids_2d[0, sf:T_w][sel_t]
                n_sel = int(y_sel.numel())
                if n_sel == 0:
                    continue
                lg0_all = wrappers[0].logits(ids_2d)[0][sf - 1:T_w - 1][sel_t]
                lg1_all = wrappers[1].logits(ids_2d)[0][sf - 1:T_w - 1][sel_t]
                base_off = fold_id * n_cand
                for s in range(0, n_sel, chunk):
                    e = min(n_sel, s + chunk)
                    lp0 = F.log_softmax(lg0_all[s:e].float(), dim=-1)
                    lp1 = F.log_softmax(lg1_all[s:e].float(), dim=-1)
                    y_c = y_sel[s:e].unsqueeze(1)
                    lp0_y = lp0.gather(1, y_c).squeeze(1).double()
                    lp1_y = lp1.gather(1, y_c).squeeze(1).double()
                    buf_base = torch.empty_like(lp0)
                    buf_ap = torch.empty_like(lp0)
                    for wi, w0 in enumerate(w0_grid):
                        w1 = 1.0 - w0
                        lp_lin_y = torch.logaddexp(lp0_y + math.log(w0), lp1_y + math.log(w1))
                        acc[base_off + cand_map[(wi, 0.0, 1.00)]] += (-lp_lin_y.sum() / ln2)
                        torch.mul(lp0, w0, out=buf_base)
                        buf_base.add_(lp1, alpha=w1)
                        lp_base_y = w0 * lp0_y + w1 * lp1_y
                        for ap in ap_grid:
                            if abs(ap - 1.0) <= 1e-8:
                                lse_poe = torch.logsumexp(buf_base, dim=-1).double()
                                lp_poe_y = lp_base_y - lse_poe
                            else:
                                torch.mul(buf_base, ap, out=buf_ap)
                                lse_poe = torch.logsumexp(buf_ap, dim=-1).double()
                                lp_poe_y = ap * lp_base_y - lse_poe
                            for bg in bg_pos_grid:
                                ci = cand_map[(wi, bg, ap)]
                                if bg >= 1.0 - 1e-7:
                                    lp_c = lp_poe_y
                                else:
                                    lp_c = torch.logaddexp(
                                        lp_lin_y + math.log(1.0 - bg),
                                        lp_poe_y + math.log(bg),
                                    )
                                acc[base_off + ci] += (-lp_c.sum() / ln2)
            if use_ddp:
                dist.all_reduce(acc, op=dist.ReduceOp.SUM)
            v = acc.cpu().tolist()
            tot_fit = v[2 * n_cand]
            tot_ver = v[2 * n_cand + 1]
            tot_all = tot_fit + tot_ver
            if tot_fit > 0.0 and tot_ver > 0.0:
                fit_bpb = [v[i] / tot_fit for i in range(n_cand)]
                ver_bpb = [v[n_cand + i] / tot_ver for i in range(n_cand)]
                all_bpb = [(v[i] + v[n_cand + i]) / tot_all for i in range(n_cand)]
                w50_i = min(range(len(w0_grid)), key=lambda i: abs(w0_grid[i] - 0.50))
                unif_ci = cand_map[(w50_i, 0.0, 1.00)]
                hyb50_sh_ci = cand_map[(w50_i, 0.50, 1.03)]
                hyb50_ci = cand_map[(w50_i, 0.50, 1.00)]
                best_fit_ci = int(min(range(n_cand), key=lambda i: fit_bpb[i]))
                oos_margin = 1e-4
                if (
                    (fit_bpb[unif_ci] - fit_bpb[best_fit_ci]) >= oos_margin
                    and (ver_bpb[unif_ci] - ver_bpb[best_fit_ci]) >= oos_margin
                ):
                    chosen_ci = best_fit_ci
                    mode = f"oos_grid(fit_d={fit_bpb[best_fit_ci]-fit_bpb[unif_ci]:+.5f},ver_d={ver_bpb[best_fit_ci]-ver_bpb[unif_ci]:+.5f})"
                elif (
                    (fit_bpb[unif_ci] - fit_bpb[hyb50_sh_ci]) >= oos_margin
                    and (ver_bpb[unif_ci] - ver_bpb[hyb50_sh_ci]) >= oos_margin
                ):
                    chosen_ci = hyb50_sh_ci
                    mode = f"oos_hyb50_ap103(fit_d={fit_bpb[hyb50_sh_ci]-fit_bpb[unif_ci]:+.5f},ver_d={ver_bpb[hyb50_sh_ci]-ver_bpb[unif_ci]:+.5f})"
                elif (
                    (fit_bpb[unif_ci] - fit_bpb[hyb50_ci]) >= oos_margin
                    and (ver_bpb[unif_ci] - ver_bpb[hyb50_ci]) >= oos_margin
                ):
                    chosen_ci = hyb50_ci
                    mode = f"oos_hyb50(fit_d={fit_bpb[hyb50_ci]-fit_bpb[unif_ci]:+.5f},ver_d={ver_bpb[hyb50_ci]-ver_bpb[unif_ci]:+.5f})"
                else:
                    chosen_ci = unif_ci
                    mode = f"unif_lin_fallback(cand_ver_d={ver_bpb[best_fit_ci]-ver_bpb[unif_ci]:+.5f})"
                c_w0, c_bg, c_ap = cands[chosen_ci]
                return [float(c_w0), round(1.0 - float(c_w0), 6)], float(c_bg), float(c_ap), float(all_bpb[chosen_ci]), float(all_bpb[unif_ci]), mode

    if k_m == 3:
        grid = []
        for a in (0.20, 0.25, 0.30, 0.33, 0.38, 0.44):
            for b in (0.20, 0.25, 0.30, 0.33, 0.38, 0.44):
                c = round(1.0 - a - b, 4)
                if 0.16 <= c <= 0.50:
                    grid.append((a, b, c))
        grid.append((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
    else:
        grid = [(w0, 1.0 - w0) for w0 in (0.35, 0.45, 0.50, 0.55, 0.65)] if k_m == 2 else [tuple([1.0 / k_m] * k_m)]

    n_g = len(grid)
    windows, tot_bytes = _build_eval_windows(eval_docs, seq_len)
    acc = torch.zeros(n_g + 1, dtype=torch.float64, device=device)
    if rank == 0:
        acc[n_g] = tot_bytes
    for doc, lo, hi, sf in windows[rank::world]:
        ids_np = doc["ids"]
        a_mask = doc["a_mask"]
        ids_2d = torch.from_numpy(ids_np[lo:hi].astype(np.int64)).unsqueeze(0).to(device)
        T_w = hi - lo
        sel_np = a_mask[lo:hi][sf:T_w]
        if not np.any(sel_np):
            continue
        sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
        y_sel = ids_2d[0, sf:T_w][sel_t]
        lp_true = []
        for w_m in wrappers:
            lg = w_m.logits(ids_2d)[0][sf - 1:T_w - 1][sel_t]
            lp_true.append((-F.cross_entropy(lg, y_sel, reduction="none")).double())
        lp_mat = torch.stack(lp_true, dim=0)
        for gi, ws in enumerate(grid):
            lw = torch.tensor([math.log(max(1e-12, float(x))) for x in ws], dtype=torch.float64, device=device).unsqueeze(1)
            mix_lp = torch.logsumexp(lp_mat + lw, dim=0)
            acc[gi] += (-mix_lp.sum() / ln2)
    if use_ddp:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    v = acc.cpu().tolist()
    tot_b = v[n_g]
    if tot_b <= 0.0:
        return [1.0 / k_m] * k_m, 0.0, 1.0, 0.0, 0.0, "empty_fallback"
    bpbs = [v[i] / tot_b for i in range(n_g)]
    unif_i = min(range(n_g), key=lambda i: sum((x - 1.0 / k_m) ** 2 for x in grid[i]))
    best_i = int(min(range(n_g), key=lambda i: bpbs[i]))
    return [float(x) for x in grid[best_i]], 0.0, 1.0, float(bpbs[best_i]), float(bpbs[unif_i]), "lin_grid"


def _clone_state_dict_cpu_bf16(model: M.MHGAU) -> dict:
    out = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.ndim >= 2:
            out[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).clone()
        else:
            out[k] = v.detach().to(device="cpu").clone()
    return out


def _extract_turn_offsets(toks_mmap, offs: np.ndarray, hdr_id: int):
    if hdr_id < 0:
        return [np.zeros(0, dtype=np.int32) for _ in range(len(offs))]
    out = []
    for i in range(len(offs)):
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        pos = np.flatnonzero(toks_mmap[lo:hi] == hdr_id).astype(np.int32)
        out.append(pos)
    return out


def train_member(
    args,
    member_idx: int,
    member_spec: dict,
    seed: int,
    member_budget_s: float,
    ctok: M.CopyTikTok,
    toks_mmap,
    cats_mmap,
    offs: np.ndarray,
    turn_offs,
    meta_aligned,
    holdout_set: set,
    eval_seen_docs: list,
    eval_unseen_docs: list,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    meta_scanner=None,
    doc_indices=None,
    meta_state: dict = None,
    extra_streamer=None,
    holdout_repos: set = None,
):
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tagger = PU.ToolArgsTokenTagger(ctok)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eot_id = int(eot_id) if eot_id is not None else -1

    prompt_hashes, sess_hashes, shard_of, _n_p, eff_shards = PU.compute_prompt_hashes_and_shards(
        toks_mmap, offs, tagger, n_shards=int(args.stratify_shards), seed=seed
    )
    active_meta = meta_state["aligned"] if (meta_state is not None and meta_state.get("aligned") is not None) else meta_aligned
    p_inc, repo_ids, p_stats = PU.compute_selection_plan(
        offs, active_meta, prompt_hashes, holdout_set,
        T=int(args.seq_len),
        one_win_per_sess=bool(args.one_win_per_sess),
        tier_a_frac=float(args.tier_a_frac),
        repo_alpha=float(args.repo_alpha),
        res0_rel=float(args.res0_rel),
        dup_rel=float(args.dup_rel),
        fix_repo_norm=bool(int(args.fix_repo_norm)),
    )
    resampler_box = [PU.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=seed)]

    m_cfg = _build_model_cfg(args, ctok, eot_id, spec=member_spec, member_idx=member_idx)
    m_hidden = int(m_cfg["hidden"])
    m_rope_dim = int(m_cfg["rope_dim"])
    model = M.MHGAU(m_cfg).to(device)
    model.train()
    layer_windows = [int(blk.window) for blk in model.layers]

    use_in_surf = bool(int(getattr(args, "use_in_surface", 0))) and (m_hidden % 8 == 0)
    use_surf_head = bool(int(getattr(args, "use_surf_head", 0))) and (m_hidden % 8 == 0)
    surf_rows_t = None
    if use_in_surf or use_surf_head:
        surf_rows_t = LEX.surface_rows(
            ctok.pb, tagger.phi_arr,
            specials=list(ctok.special_tokens.values()) + list(getattr(ctok, "system_bodies", {}).values()),
        ).to(device=device)
        if use_in_surf:
            model.surface_rows = surf_rows_t
            LEX.zero_non_owner_(model.embed.weight, surf_rows_t)
        if use_surf_head:
            model.head_surface_rows = surf_rows_t
            LEX.zero_non_owner_(model.lm_head.weight, surf_rows_t)
        if rank == 0:
            n_st = int((surf_rows_t[:, 0] == torch.arange(surf_rows_t.shape[0], device=device)).sum().item())
            n_pr = int((surf_rows_t[:, 1] == torch.arange(surf_rows_t.shape[0], device=device)).sum().item())
            n_sf = int((surf_rows_t[:, 2] == torch.arange(surf_rows_t.shape[0], device=device)).sum().item())
            print(
                f"[m{member_idx} surf] DualSurface in={int(use_in_surf)} head={int(use_surf_head)} "
                f"row_eq={float(getattr(args, 'head_row_eq', 0.0)):.2f} | "
                f"owners stem={n_st} pre3={n_pr} suf3={n_sf} / V={surf_rows_t.shape[0]}",
                flush=True,
            )

    use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
    opt = OZ.ShardedSplitMuonH(
        model, rank=rank, world=world, momentum=0.95, beta1=0.9, beta2=0.98,
        muon_beta2=0.95, horizon_b2=True, max_grad_norm=1.0,
        mom_warm_steps=(4 if args.smoke else 200),
        emb_wd=float(getattr(args, "emb_wd", 0.0)),
        head_row_eq=float(getattr(args, "head_row_eq", 0.0)),
    )
    if device.type == "cuda":
        opt.warmup_compiled_helpers()

    T3 = int(args.seq_len)
    B3 = max(world, int(args.batch))
    if B3 % world != 0:
        B3 = ((B3 + world - 1) // world) * world
    bl3 = B3 // world
    toks_per_micro_rank = T3 * bl3
    T12 = max(128, T3 // 2)
    B12 = B3 * 2
    assert T12 * (B12 // world) == toks_per_micro_rank

    mtp_mod = PU.ToolCallMTPAdapter(m_hidden, eps=1e-5).to(device)
    mtp_params = list(mtp_mod.parameters())
    mtp_opt = torch.optim.AdamW(mtp_params, lr=0.003, betas=(0.9, 0.95), weight_decay=0.0)
    mtp_cap = min(int(args.mtp_cap), max(16, toks_per_micro_rank // 2))
    mtp_ws = CK.DenseBF16CEWorkspace(chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1)
    mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(args.ce_chunk), toks_per_micro_rank)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world,
        surf_rows=(surf_rows_t if use_surf_head else None),
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    rope_cos, rope_sin = M.rope_tables(T3, m_rope_dim, float(m_cfg["rope_theta"]), device)

    is_ctx_floor = bool(args.ctx_reg_floor)
    use_golden_tile = bool(int(getattr(args, "golden_part_tile", 1)))
    use_orphan_damp = bool(int(getattr(args, "orphan_damp", 1)))
    orphan_pref = int(getattr(args, "orphan_prefix", 4096))
    orphan_sc = float(getattr(args, "orphan_scale", 0.42)) if use_orphan_damp else 1.0
    use_ctx_only_conj = bool(int(getattr(args, "ctx_only_conj", 1)))
    conj_end_frac = float(getattr(args, "conj_end", 0.92))
    use_unbiased_mtp = bool(int(getattr(args, "unbiased_mtp", 1)))

    # 11-category LUTs (cat 0..8 standard + cat 9 continuation-prefix ungrounded orphan-copy + cat 10 zero-weight empty-args)
    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    if is_ctx_floor:
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_shell_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, args.w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        anneal_min_ctx, anneal_min_dead, anneal_min_src, anneal_min_shell = 0.55, 0.60, 0.75, 0.15
    else:
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, args.w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_shell_lut = None
        anneal_min_ctx = float(args.anneal_min)
        anneal_min_dead = min(0.25, float(args.anneal_min))
        anneal_min_src, anneal_min_shell = 0.50, float(args.anneal_min)

    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_sc, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_sc, 0.0], dtype=torch.float32, device=device)
    if use_ctx_only_conj:
        # Smooth strictly context cats {0:tool_out, 2:user, 3:think, 8:copy_src}; NEVER smooth evaluated tool_args {6,7,9,10}!
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, False, False], dtype=torch.bool, device=device)
    else:
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True, False], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (float(args.beta_conj_max) > 0.0)

    turncrop_state = {"active": float(args.turncrop_prob) > 0.0}
    epoch_cache_12 = {}
    epoch_cache_3 = {}

    def pack_fn(T_cur: int, ep: int):
        return PU.pack_epoch_sharded_bins(
            offs, T_cur, shard_of, eff_shards, resampler_box[0], sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=min(int(args.ctx_warmup), T_cur // 4),
            epoch=ep,
            layer_windows=layer_windows,
            turncrop_prob=float(args.turncrop_prob),
            turn_offs=turn_offs if float(args.turncrop_prob) > 0.0 else None,
            turncrop_seed=seed,
            turncrop_active=bool(turncrop_state["active"]),
            golden_part_tile=use_golden_tile,
        )

    loader_12 = PU.StageLoader(
        toks_mmap, cats_mmap, T12, B12, rank=rank, world=world, data_seed=seed,
        bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
        epoch_cache=epoch_cache_12, pack_fn=pack_fn, start_ep=0, start_frac=0.0, autostart=True,
        orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
    )
    loader_3 = None
    cur_loader = loader_12
    in_stage3 = False
    turncrop_turned_off = False

    extra_mixer = None
    if int(getattr(args, "extra_enable", 0)) and (extra_streamer is not None or use_ddp):
        k_tot_m = max(1, int(args.k_members))
        max_live_sh = int(getattr(args, "extra_max_live_shards", 0))
        if int(args.smoke):
            max_live_sh = min(max_live_sh, 3) if max_live_sh > 0 else 3
        extra_mixer = ES.ExtraCurriculumMixer(
            streamer=extra_streamer,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            ctx_warmup=int(args.ctx_warmup),
            layer_windows=layer_windows,
            seed=seed,
            holdout_repos=holdout_repos or set(),
            extra_prob_main=float(args.extra_prob_main),
            extra_prob_end=float(args.extra_prob_end),
            extra_a_share=float(args.extra_a_share),
            extra_c_share=float(args.extra_c_share),
            extra_anneal_start=float(args.extra_anneal_start),
            extra_anneal_end=float(args.extra_anneal_end),
            poll_every=(5 if int(args.smoke) else 20),
            max_live_shards=max_live_sh,
            stop_streamer_on_anneal=(member_idx == k_tot_m - 1),
            golden_part_tile=True,
            orphan_damp=use_orphan_damp,
            orphan_prefix=orphan_pref,
        )

    base_scale = (512.0 / float(m_hidden)) ** 0.5 * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale

    def _compute_aux(t_frac: float):
        a_prog = 0.0 if t_frac <= args.anneal_start else min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
        af_ctx = 1.0 - (1.0 - anneal_min_ctx) * a_prog
        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
        af_shell = 1.0 - (1.0 - anneal_min_shell) * a_prog
        p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
        w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
        w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
        if t_frac >= args.stage2_end:
            stg12_scale = 0.0
        elif t_frac <= args.stage1_end:
            stg12_scale = 1.0
        else:
            stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
        conj_end_eff = conj_end_frac if use_ctx_only_conj else float(args.stage2_end)
        if t_frac >= conj_end_eff:
            conj_scale = 0.0
        elif t_frac <= args.stage1_end:
            conj_scale = 1.0
        else:
            conj_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, conj_end_eff - args.stage1_end)
        return (
            af_ctx, af_dead, af_src, af_shell, w6_cur, w7_cur,
            (args.beta_conj_max * conj_scale if has_conj_vocab else 0.0),
            args.mtp2_weight * stg12_scale,
            args.mtp3_weight * stg12_scale,
        )

    mtp_phase = [0]

    def _select_mtp_targets(w_cand: torch.Tensor, cap: int, phase: int):
        if use_unbiased_mtp:
            pos = torch.nonzero(w_cand > 0.0, as_tuple=False).squeeze(-1)
            n_pos = int(pos.numel())
            if n_pos == 0:
                return None, None, torch.zeros((), dtype=torch.float32, device=device)
            if n_pos <= cap:
                w_s = w_cand.index_select(0, pos)
                return w_s, pos, w_s.sum()
            off = (phase * 131) % max(1, n_pos // cap)
            lin = ((torch.arange(cap, device=device, dtype=torch.long) * n_pos + off) % n_pos)
            idx_s = pos.index_select(0, lin)
            w_s = w_cand.index_select(0, idx_s)
            return w_s, idx_s, w_s.sum()
        w_s, idx_s = torch.topk(w_cand, k=min(cap, int(w_cand.numel())), largest=True, sorted=False)
        return w_s, idx_s, w_s.sum()

    def _fwd_bwd_micro(batch_tuple, t_frac_cur: float, loss_scale: float, head_works_list):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_ctx, af_dead, af_src, af_shell, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = _compute_aux(t_frac_cur)

        w_lut_cur = af_dead * w_dead_lut + af_ctx * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        if w_shell_lut is not None:
            w_lut_cur = w_lut_cur + af_shell * w_shell_lut
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

        if beta_conj_cur > 0.0:
            raw_phi = phi_lut_gpu.index_select(0, tgt)
            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
            conj_tgt = torch.where(use_conj, raw_phi, -1)
        else:
            conj_tgt = None

        mtp_active = (lam2_cur > 0.0) or (lam3_cur > 0.0)
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        if mtp_active:
            mtp_phase[0] += 1
            ph = mtp_phase[0]
            N_loc = valid.shape[0]
            if lam2_cur > 0.0 and N_loc >= 2:
                valid2 = valid[:-1] & valid[1:]
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                w2_sel, idx2, w2_sum = _select_mtp_targets(w2_cand, mtp_cap, ph)
            if lam3_cur > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                w3_sel, idx3, w3_sum = _select_mtp_targets(w3_cand, mtp_cap, ph + 37)

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
        if use_ddp:
            dist.all_reduce(w_stats, op=dist.ReduceOp.SUM)

        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

        drop_st = float(getattr(args, "drop_anneal_start", 0.45))
        drop_en = float(getattr(args, "drop_anneal_end", 0.67))
        if t_frac_cur <= drop_st:
            drop_scale = 1.0
        elif t_frac_cur >= drop_en:
            drop_scale = 0.0
        else:
            drop_scale = 1.0 - (t_frac_cur - drop_st) / max(1e-6, drop_en - drop_st)
        model.c["emb_drop"] = float(getattr(args, "emb_drop", 0.0)) * drop_scale

        if use_direct_leaf:
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=opt.bf16_layer_views,
                w_ve_all_leaf=opt.w_ve_all_leaf,
            )
        else:
            h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)

        head_drop_p = float(getattr(args, "head_drop", 0.0)) * drop_scale
        h_ce = torch.nn.functional.dropout(h, p=head_drop_p, training=True) if (model.training and head_drop_p > 0.0) else h
        loss_main = CK.FusedDenseBF16CE.apply(
            h_ce, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], None, float(world), ce_ws, opt.g_head_sh, head_works_list, args_stats_out,
            conj_tgt, beta_conj_cur, True, float(getattr(args, "logit_zloss", 0.0)),
        )
        total_loss = loss_main
        if mtp_active:
            W_det = opt.head_act.detach()
            emb_det = model.embed.weight.detach()
            sr_det = model.surface_rows
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                t2_ids = tgt.index_select(0, idx2)
                e2 = LEX.embed(t2_ids, emb_det, sr_det) if sr_det is not None else emb_det.index_select(0, t2_ids)
                z2 = mtp_mod.head2(h.index_select(0, idx2), e2)
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, float(world) * 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam2_cur * loss2
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                t3a = tgt.index_select(0, idx3)
                t3b = tgt.index_select(0, idx3 + 1)
                e3a = LEX.embed(t3a, emb_det, sr_det) if sr_det is not None else emb_det.index_select(0, t3a)
                e3b = LEX.embed(t3b, emb_det, sr_det) if sr_det is not None else emb_det.index_select(0, t3b)
                z3 = mtp_mod.head3(h.index_select(0, idx3), e3a, e3b)
                loss3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, float(world) * 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam3_cur * loss3

        (total_loss * float(loss_scale)).backward()
        return mtp_active

    def _copy_non_direct_grads():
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

    def _bcast_clock(raw_elapsed: float, cur_opt_steps: int):
        # Compute ALL loop-control & schedule-branching scalars solely on Rank 0 and broadcast
        # in one 3-float collective so ranks can NEVER diverge at stage2_end/swa_start/eval_gap/exit.
        if rank == 0:
            stop = (raw_elapsed >= member_budget_s) or (args.max_steps > 0 and cur_opt_steps >= int(args.max_steps))
            tf = min(1.0, max(0.0, raw_elapsed / max(1.0, member_budget_s)))
            if args.max_steps > 0:
                tf = max(tf, cur_opt_steps / float(max(1, int(args.max_steps))))
            vals = [float(raw_elapsed), float(tf), 1.0 if stop else 0.0]
        else:
            vals = [0.0, 0.0, 0.0]
        if use_ddp:
            t_clk = torch.tensor(vals, dtype=torch.float64, device=device)
            dist.broadcast(t_clk, src=0)
            return float(t_clk[0].item()), float(t_clk[1].item()), (float(t_clk[2].item()) > 0.5)
        return vals[0], vals[1], (vals[2] > 0.5)

    n_mid = int(getattr(args, "mid_evals", 1))
    if args.smoke or not args.eval_gap or not eval_unseen_docs or n_mid <= 0:
        eval_fracs = []
    elif n_mid == 1:
        eval_fracs = [0.76]
    else:
        eval_fracs = [0.25, 0.50, 0.76]
    gap_logs = []
    tokens_seen = 0
    opt_steps = 0
    micro_steps = 0
    train_stage12_micros = 0
    train_stage3_micros = 0
    la_initialized = False
    la_counter = 0
    accum2_steps = 0
    eval_wall_acc = 0.0

    # Precompute exact continuous-time LR integral over `[fball_start, 1.0]` for Kosson et al. 2026 FBall schedule
    fb_scale = float(getattr(args, "fball_final_scale", 1.0))
    fb_start = max(0.0, min(0.99, float(getattr(args, "fball_start", 0.58))))
    stable_end = max(0.0, 1.0 - float(args.wsd_decay))
    min_lr_f = float(args.min_lr_frac)
    def _lin_lr_ratio_at(u: float) -> float:
        if u <= stable_end:
            return 1.0
        cd = min(1.0, max(0.0, (u - stable_end) / max(1e-6, float(args.wsd_decay))))
        if str(args.lr_shape) == "1m_sqrt":
            return min_lr_f + (1.0 - min_lr_f) * max(0.0, 1.0 - math.sqrt(cd))
        return min_lr_f + (1.0 - min_lr_f) * (1.0 - cd)
    # 64-point midpoint quadrature of `_lin_lr_ratio_at` on `[fb_start, 1.0]` (exact for linear & smooth for 1-sqrt)
    _fb_span = max(1e-6, 1.0 - fb_start)
    _fb_integral = max(1e-6, sum(_lin_lr_ratio_at(fb_start + (i + 0.5) / 64.0 * _fb_span) for i in range(64)) * (_fb_span / 64.0))
    prev_fb_t = fb_start

    def _pull_micro(t_frac_cur: float):
        nonlocal train_stage12_micros, train_stage3_micros
        T_cur = T3 if in_stage3 else T12
        B_cur = B3 if in_stage3 else B12
        if extra_mixer is not None:
            batch, src = extra_mixer.next_micro(cur_loader, device, t_frac_cur, T_cur, B_cur)
        else:
            batch, src = cur_loader.next(device), "train"
        if src == "train":
            if in_stage3:
                train_stage3_micros += 1
            else:
                train_stage12_micros += 1
        return batch

    try:
        while True:
            train_elapsed, t_frac, should_stop = _bcast_clock(time.perf_counter() - t_start, opt_steps)
            if should_stop:
                break

            if extra_mixer is not None:
                T_cur = T3 if in_stage3 else T12
                B_cur = B3 if in_stage3 else B12
                n_mnt = extra_mixer.poll_and_mount(opt_steps, T_cur, B_cur, force=(opt_steps == 0))
                if n_mnt > 0 and rank == 0:
                    pt, pa, pb, pc = extra_mixer.current_probs(t_frac)
                    print(
                        f"[m{member_idx} extra] +{n_mnt} shard(s) @step={opt_steps} t={t_frac:.2f} | "
                        f"probs=(tr={pt:.2f},a={pa:.2f},b={pb:.2f},c={pc:.2f}) | {extra_mixer.summary_str()}",
                        flush=True,
                    )

            if (
                meta_state is not None
                and (not meta_state.get("ready", True))
                and (opt_steps > 0)
                and (opt_steps % 20 == 0)
            ):
                done_flag = [False]
                if rank == 0 and meta_scanner is not None:
                    try:
                        if meta_scanner.is_done():
                            done_flag[0] = True
                    except Exception:
                        traceback.print_exc(file=sys.stderr)
                        done_flag[0] = False
                if use_ddp:
                    dist.broadcast_object_list(done_flag, src=0)
                if done_flag[0]:
                    hs_box = [None]
                    if rank == 0:
                        try:
                            m_res, m_s, _m_err = meta_scanner.join()
                            if m_res is not None and doc_indices is not None:
                                r_all_h, rep_all_h, ins_all_h = m_res
                                r_h = r_all_h[doc_indices]
                                rep_h = [rep_all_h[int(i)] or f"unk_{int(i) % 256}" for i in doc_indices]
                                ins_h = [ins_all_h[int(i)] for i in doc_indices]
                                hs_box[0] = (r_h, rep_h, ins_h)
                                print(f"[m{member_idx}] Hot-swapped exact metadata at step {opt_steps} (t={t_frac:.2f}, meta_s={m_s:.1f}s, 0s GPU wait)", flush=True)
                            else:
                                print(f"[m{member_idx}] AsyncMetadataScanner finished without result ({_m_err}); keeping fast repo keys", flush=True)
                        except Exception:
                            traceback.print_exc(file=sys.stderr)
                            hs_box[0] = None
                    if use_ddp:
                        dist.broadcast_object_list(hs_box, src=0)
                    meta_state["ready"] = True
                    if hs_box[0] is not None:
                        meta_state["aligned"] = hs_box[0]
                        p_inc_h, repo_ids_h, p_stats = PU.compute_selection_plan(
                            offs, hs_box[0], prompt_hashes, holdout_set,
                            T=int(args.seq_len),
                            one_win_per_sess=bool(args.one_win_per_sess),
                            tier_a_frac=float(args.tier_a_frac),
                            repo_alpha=float(args.repo_alpha),
                            res0_rel=float(args.res0_rel),
                            dup_rel=float(args.dup_rel),
                            fix_repo_norm=bool(int(args.fix_repo_norm)),
                        )
                        resampler_box[0] = PU.GoldenEpochResampler(p_inc_h, repo_ids_h, holdout_set, seed=seed)
                        if in_stage3 and loader_3 is not None:
                            cur_ep, cur_ef = loader_3.cursor_state(train_stage3_micros)
                            loader_3.stop()
                            epoch_cache_3.clear()
                            loader_3 = PU.StageLoader(
                                toks_mmap, cats_mmap, T3, B3, rank=rank, world=world, data_seed=seed + 41,
                                bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                                epoch_cache=epoch_cache_3, pack_fn=pack_fn,
                                start_ep=cur_ep, start_frac=cur_ef, autostart=True,
                                orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
                            )
                            train_stage3_micros = 0
                            cur_loader = loader_3
                        else:
                            cur_ep, cur_ef = loader_12.cursor_state(train_stage12_micros)
                            loader_12.stop()
                            epoch_cache_12.clear()
                            loader_12 = PU.StageLoader(
                                toks_mmap, cats_mmap, T12, B12, rank=rank, world=world, data_seed=seed + 43,
                                bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                                epoch_cache=epoch_cache_12, pack_fn=pack_fn,
                                start_ep=cur_ep, start_frac=cur_ef, autostart=True,
                                orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
                            )
                            train_stage12_micros = 0
                            cur_loader = loader_12

            seq_sw = float(getattr(args, "seq_switch_frac", args.stage1_end))
            if (not in_stage3) and (t_frac >= seq_sw):
                cur_ep, cur_ef = loader_12.cursor_state(train_stage12_micros)
                loader_12.stop()
                loader_3 = PU.StageLoader(
                    toks_mmap, cats_mmap, T3, B3, rank=rank, world=world, data_seed=seed + 17,
                    bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                    epoch_cache=epoch_cache_3, pack_fn=pack_fn,
                    start_ep=cur_ep, start_frac=cur_ef, autostart=True,
                    orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
                )
                train_stage3_micros = 0
                cur_loader = loader_3
                in_stage3 = True

            if float(args.turncrop_prob) > 0.0 and (not turncrop_turned_off) and t_frac >= float(args.turncrop_off_frac):
                turncrop_state["active"] = False
                turncrop_turned_off = True
                if in_stage3 and loader_3 is not None:
                    cur_ep, cur_ef = loader_3.cursor_state(train_stage3_micros)
                    loader_3.stop()
                    epoch_cache_3.clear()
                    loader_3 = PU.StageLoader(
                        toks_mmap, cats_mmap, T3, B3, rank=rank, world=world, data_seed=seed + 31,
                        bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                        epoch_cache=epoch_cache_3, pack_fn=pack_fn,
                        start_ep=cur_ep, start_frac=cur_ef, autostart=True,
                        orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
                    )
                    train_stage3_micros = 0
                    cur_loader = loader_3

            use_accum2 = t_frac >= float(args.late_batch_ramp_frac)
            b_mult = 2.0 if use_accum2 else 1.0
            accum2_steps = (accum2_steps + 1) if use_accum2 else 0

            lr_cur, _, mom_cd_cur = PU.clock_wsd_schedule(
                opt_steps + 1, t_frac, peak_lr,
                warmup_steps=int(args.warmup_steps),
                wsd_decay=float(args.wsd_decay),
                min_lr_frac=float(args.min_lr_frac),
                anneal_start=float(args.anneal_start),
                anneal_min=float(anneal_min_ctx),
                mom_cooldown=True,
                batch_mult=b_mult,
                stage_steps=max(1, accum2_steps),
                crit_batch_exp=0.35,
                lr_shape=str(args.lr_shape),
            )
            lr_ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * lr_ratio
            b2_override = 0.0
            if float(args.cd_b2_max) > float(opt.b2) and t_frac >= float(args.cd_b2_start):
                b2_prog = min(1.0, (t_frac - float(args.cd_b2_start)) / max(1e-6, 1.0 - float(args.cd_b2_start)))
                b2_override = float(opt.b2) + (float(args.cd_b2_max) - float(opt.b2)) * b2_prog

            do_sam = (int(args.sam_every) > 0) and (t_frac >= 0.25) and ((opt_steps + 1) % int(args.sam_every) == 0)

            opt.zero_grads()
            mtp_opt.zero_grad(set_to_none=True)
            head_works = []

            if use_accum2:
                b0 = _pull_micro(t_frac)
                mtp0 = _fwd_bwd_micro(b0, t_frac, 0.5, None)
                gW_acc = ce_ws.gW_fp32_pad.clone()
                b1 = _pull_micro(t_frac)
                mtp1 = _fwd_bwd_micro(b1, t_frac, 0.5, None)
                ce_ws.gW_fp32_pad.add_(gW_acc).mul_(0.5)
                if use_ddp and device.type == "cuda":
                    head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, ce_ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True))
                elif use_ddp:
                    head_works.append(dist.all_reduce(ce_ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True))
                else:
                    opt.g_head_sh.copy_(ce_ws.gW_fp32_pad[:opt.g_head_sh.shape[0]])
                mtp_active = mtp0 or mtp1
                micro_steps += 2
                tokens_seen += 2 * toks_per_micro_rank * world
            elif do_sam:
                b0 = _pull_micro(t_frac)
                _fwd_bwd_micro(b0, t_frac, 1.0, None)
                _copy_non_direct_grads()
                if use_ddp:
                    # Sync local gradients before SAM ascent so all ranks perturb identically!
                    for _, _, _, v_leaf in opt.leaf_records:
                        if v_leaf.grad is not None:
                            dist.all_reduce(v_leaf.grad, op=dist.ReduceOp.AVG)
                    dist.all_reduce(ce_ws.gW_fp32_pad, op=dist.ReduceOp.AVG)
                    for p in opt.adam_params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                saved = opt.sam_perturb_and_save(ce_ws.gW_fp32_pad, rho=float(args.sam_rho), use_direct_leaf=use_direct_leaf)
                opt.zero_grads()
                mtp_opt.zero_grad(set_to_none=True)
                mtp_active = _fwd_bwd_micro(b0, t_frac, 1.0, head_works if (use_ddp and device.type == "cuda") else [])
                opt.sam_restore(saved)
                micro_steps += 1
                tokens_seen += toks_per_micro_rank * world
            else:
                b0 = _pull_micro(t_frac)
                mtp_active = _fwd_bwd_micro(b0, t_frac, 1.0, head_works if (use_ddp and device.type == "cuda") else [])
                micro_steps += 1
                tokens_seen += toks_per_micro_rank * world

            r_mult_cur = 1.0
            if abs(fb_scale - 1.0) > 1e-6 and t_frac > fb_start:
                t_clamped = min(1.0, t_frac)
                dt_fb = max(0.0, t_clamped - prev_fb_t)
                prev_fb_t = max(prev_fb_t, t_clamped)
                if dt_fb > 0.0:
                    w_fb = min(0.05, max(0.0, lr_ratio * dt_fb / _fb_integral))
                    r_mult_cur = fb_scale ** w_fb
            wd_emb_scale_cur = max(0.0, min(1.0, lr_ratio))

            _copy_non_direct_grads()
            opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=b_mult, b2_override=b2_override,
                r_mult=r_mult_cur, wd_emb_scale=wd_emb_scale_cur,
            )
            if mtp_active:
                if use_ddp:
                    for p in mtp_params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                for pg in mtp_opt.param_groups:
                    pg["lr"] = peak_mtp_lr * lr_ratio
                torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
                mtp_opt.step()
            opt_steps += 1

            if int(args.lookahead_k) > 0 and 0.20 <= t_frac <= 0.92:
                if not la_initialized:
                    opt.lookahead_init()
                    la_initialized = True
                    la_counter = 0
                else:
                    la_counter += 1
                    if la_counter >= int(args.lookahead_k):
                        opt.lookahead_sync(alpha=float(args.lookahead_alpha))
                        la_counter = 0

            swa_ev = max(1, int(args.swa_every))
            if t_frac >= float(args.swa_start) and (opt_steps % swa_ev == 0):
                opt.update_swa()
            swa2_st = float(getattr(args, "swa2_start", 0.88))
            if t_frac >= swa2_st and (opt_steps % swa_ev == 0):
                opt.update_swa2()
            pema_st = float(args.pema_start)
            if int(args.pema_enable) and t_frac >= pema_st and (opt_steps % max(1, int(args.pema_every)) == 0):
                opt.update_pema(t_frac, gammas=(3.5, 6.94))

            if eval_fracs and t_frac >= eval_fracs[0]:
                ef = eval_fracs.pop(0)
                t_ev0 = time.perf_counter()
                opt.sync_fp32_to_model()
                ev_s = eval_premasked_docs_ddp(model, [1.0], eval_seen_docs, ctok, T3, device, rank, world, use_ddp)
                ev_u = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp)
                model.train()
                eval_wall_acc += (time.perf_counter() - t_ev0)
                rec = {
                    "t_frac": ef, "tokens_B": round(tokens_seen / 1e9, 4), "steps": opt_steps,
                    "seen": round(ev_s["bpb"], 5), "unseen": round(ev_u["bpb"], 5),
                    "gap": round(ev_u["bpb"] - ev_s["bpb"], 5),
                    "unseen_synth": round(ev_u["synth_bpb"], 5), "unseen_copy": round(ev_u["copy_bpb"], 5),
                }
                gap_logs.append(rec)
                if rank == 0:
                    print(
                        f"[m{member_idx} gap @{int(ef*100)}%] {rec['tokens_B']:.3f}B tok | "
                        f"seen={rec['seen']:.5f} unseen={rec['unseen']:.5f} gap={rec['gap']:+.5f} "
                        f"(synth={rec['unseen_synth']:.5f} copy={rec['unseen_copy']:.5f})",
                        flush=True,
                    )
    finally:
        loader_12.stop()
        if loader_3 is not None:
            loader_3.stop()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    train_wall = (time.perf_counter() - t_start) - eval_wall_acc
    opt.sync_fp32_to_model()
    pre_u = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp) if eval_unseen_docs else {"bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0}
    pre_s = eval_premasked_docs_ddp(model, [1.0], eval_seen_docs, ctok, T3, device, rank, world, use_ddp) if eval_seen_docs else {"bpb": 0.0}

    best_name = "final"
    best_u = pre_u
    best_s = pre_s
    swa_cands = {}
    swa_specs = (
        ("swa_wide_sph", True, 0.0),
        ("swa_wide_sph75", True, 0.25),
    )
    swa2_specs = (
        ("swa_tight_sph", True, 0.0),
        ("swa_tight_sph75", True, 0.25),
    )
    pema_specs = (
        ("pema_g35_sph", 3.5, True, 0.0),
        ("pema_g35_sph75", 3.5, True, 0.25),
        ("pema_g7_sph", 6.94, True, 0.0),
        ("pema_g7_sph75", 6.94, True, 0.25),
    )
    evaluated_any = False
    if opt.swa_n > 0:
        evaluated_any = True
        for cname, sph, bf in swa_specs:
            opt.sync_swa_to_model(sphere_project=sph, blend_final=bf)
            cu = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp) if eval_unseen_docs else pre_u
            swa_cands[cname] = round(float(cu["bpb"]), 5)
            if (not eval_unseen_docs and cname == "swa_wide_sph") or (eval_unseen_docs and cu["bpb"] < best_u["bpb"]):
                best_name = cname
                best_u = cu
    if opt.swa2_n > 0:
        evaluated_any = True
        for cname, sph, bf in swa2_specs:
            if opt.sync_swa2_to_model(sphere_project=sph, blend_final=bf):
                cu = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp) if eval_unseen_docs else pre_u
                swa_cands[cname] = round(float(cu["bpb"]), 5)
                if eval_unseen_docs and cu["bpb"] < best_u["bpb"]:
                    best_name = cname
                    best_u = cu
    if opt.pema_states:
        evaluated_any = True
        for cname, g_val, sph, bf in pema_specs:
            if opt.sync_pema_to_model(g_val, sphere_project=sph, blend_final=bf):
                cu = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp) if eval_unseen_docs else pre_u
                swa_cands[cname] = round(float(cu["bpb"]), 5)
                if eval_unseen_docs and cu["bpb"] < best_u["bpb"]:
                    best_name = cname
                    best_u = cu
    if evaluated_any:
        if use_ddp:
            bn_box = [best_name if rank == 0 else None]
            dist.broadcast_object_list(bn_box, src=0)
            best_name = bn_box[0]
        swa_map = {c: (s, b) for c, s, b in swa_specs}
        swa2_map = {c: (s, b) for c, s, b in swa2_specs}
        pema_map = {c: (g, s, b) for c, g, s, b in pema_specs}
        if best_name in swa_map:
            sph_b, bf_b = swa_map[best_name]
            opt.sync_swa_to_model(sphere_project=sph_b, blend_final=bf_b)
        elif best_name in swa2_map:
            sph_b, bf_b = swa2_map[best_name]
            opt.sync_swa2_to_model(sphere_project=sph_b, blend_final=bf_b)
        elif best_name in pema_map:
            g_b, sph_b, bf_b = pema_map[best_name]
            opt.sync_pema_to_model(g_b, sphere_project=sph_b, blend_final=bf_b)
        else:
            opt.restore_final_to_model()
        if best_name != "final" and eval_seen_docs:
            best_s = eval_premasked_docs_ddp(model, [1.0], eval_seen_docs, ctok, T3, device, rank, world, use_ddp)

    # Compile away Bilateral DualSurface (InSurface + SurfHead) bit-exactly into embed.weight & lm_head.weight (0.000s eval cost)
    if model.surface_rows is not None or model.head_surface_rows is not None:
        with torch.no_grad():
            if model.surface_rows is not None:
                LEX.fold_surface_rows_(model.embed.weight, model.surface_rows)
                model.surface_rows = None
            if model.head_surface_rows is not None:
                LEX.fold_surface_rows_(model.lm_head.weight, model.head_surface_rows)
                model.head_surface_rows = None
            model.mark_weights_dirty()

    # Single-pass static temperature calibration on unseen-repo holdout folded directly into lm_head.weight (0.000s scoring cost)
    cal_tau = 1.0
    cal_bpb = float(best_u["bpb"])
    if int(args.eval_temp_cal) and eval_unseen_docs:
        tau_best, bpb_tau, bpb_t1 = eval_temp_grid_ddp(model, eval_unseen_docs, ctok, T3, device, rank, world, use_ddp)
        cal_box = [
            (bool(abs(tau_best - 1.0) > 1e-6 and (bpb_tau < bpb_t1 - 1e-5)), float(tau_best), float(bpb_tau))
            if rank == 0 else None
        ]
        if use_ddp:
            dist.broadcast_object_list(cal_box, src=0)
        do_fold, tau_best, bpb_tau = cal_box[0]
        if do_fold:
            with torch.no_grad():
                model.lm_head.weight.copy_((model.lm_head.weight.float() * (1.0 / tau_best)).to(model.lm_head.weight.dtype))
                model.mark_weights_dirty()
            cal_tau = float(tau_best)
            cal_bpb = float(bpb_tau)

    best_sd = _clone_state_dict_cpu_bf16(model) if rank == 0 else None

    keep_swa = (best_name != "final")
    post_u = dict(best_u)
    post_u["cal_tau"] = round(cal_tau, 4)
    post_u["cal_bpb"] = round(cal_bpb, 5)
    if rank == 0:
        ex_str = f" | extra: {extra_mixer.summary_str()}" if extra_mixer is not None else ""
        print(
            f"[m{member_idx}] DONE ({m_cfg['layers']}L x {m_cfg['hidden']}D x {m_cfg['mlp_dim']}M) "
            f"{tokens_seen/1e9:.3f}B tok in {train_wall:.1f}s (steps={opt_steps}, swa_n={opt.swa_n}) | "
            f"final={pre_u['bpb']:.5f} swa_cands={swa_cands} -> best={best_name} ({best_u['bpb']:.5f}) "
            f"tau={cal_tau:.3f}->{cal_bpb:.5f} | seen={best_s['bpb']:.5f} gap={best_u['bpb'] - best_s['bpb']:+.5f}{ex_str}",
            flush=True,
        )

    if extra_mixer is not None:
        extra_mixer.close_mmaps()
    del model, opt, mtp_mod, mtp_opt, ce_ws, mtp_ws, extra_mixer
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "m_cfg": m_cfg,
        "sd_cpu": best_sd,
        "tokens_seen": int(tokens_seen),
        "opt_steps": int(opt_steps),
        "train_wall_s": round(train_wall, 2),
        "keep_swa": bool(keep_swa),
        "best_ckpt": best_name,
        "cal_tau": float(cal_tau),
        "pre_unseen": pre_u,
        "post_unseen": post_u,
        "gap_logs": gap_logs,
    }


def main():
    t_job0 = time.perf_counter()
    args = parse()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    use_ddp = world > 1

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch._dynamo.config.cache_size_limit = 64
        except Exception:
            pass
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if use_ddp:
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))

    smoke = bool(args.smoke)
    data_train = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
    if not os.path.isfile(os.path.join(data_train, "tokens.bin")):
        raise FileNotFoundError(f"Could not find tokens.bin in {args.data} or {data_train}")
    src_toks, src_offs = PU.load_source_tokens(data_train)
    n_all = len(src_offs)
    src_tok_json = M.resolve_tokenizer_path(
        os.path.join(data_train, "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
    )
    src_dec = PU.SourceDecoder(src_tok_json)

    os.makedirs(args.out, exist_ok=True)
    ctok_path = os.path.join(args.out, "custom_tok.json")

    meta_scanner = None
    extra_streamer = None
    sub10_mode = bool(int(args.sub10)) and not smoke
    sub10_orig_idx = None
    sub10_fast_repos = None
    non_sub10_orig_idx = None
    ctok_ok = [True, ""]
    if rank == 0:
        try:
            meta_scanner = PU.AsyncMetadataScanner(data_train, expected_n=n_all, timeout_s=4.0 if smoke else 260.0)
            excl_tok = None
            if sub10_mode:
                t_s10 = time.perf_counter()
                sub10_orig_idx, sub10_fast_repos, non_sub10_orig_idx = PU.fast_sub10_prefilter(
                    src_toks, src_offs, src_dec
                )
                dt_s10 = time.perf_counter() - t_s10
                if not sub10_orig_idx:
                    raise RuntimeError("--sub10 1 fast_sub10_prefilter returned 0 docs")
                sub10_set_0 = set(sub10_orig_idx)
                excl_tok = set(range(n_all)) - sub10_set_0
                print(
                    f"[sub10] fast tokens.bin prefilter: {len(sub10_orig_idx)}/{n_all} sessions "
                    f"({len(set(sub10_fast_repos))} repos, {100.0*len(sub10_orig_idx)/max(1,n_all):.2f}%) "
                    f"in {dt_s10:.2f}s (overlapped with AsyncMetadataScanner)",
                    flush=True,
                )
            ctok = PU.fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=(min(2048, int(args.target_vocab)) if smoke else int(args.target_vocab)),
                fit_docs=(64 if smoke else int(args.tok_fit_docs)),
                seed=int(args.seed),
                exclude_src_set=excl_tok,
                slice_toks=int(args.tok_fit_slice_toks),
                max_mb=(2.0 if smoke else float(args.tok_fit_max_mb)),
                tc_frac=float(args.tok_fit_tc_frac),
            )
            ctok.save(ctok_path)
            if int(getattr(args, "extra_enable", 0)):
                extra_root = os.path.join(data_train, "extra")
                if os.path.isdir(extra_root):
                    tier_specs = []
                    a_subs = [s.strip() for s in str(args.extra_a_subsets).split(",") if s.strip()]
                    b_subs = [s.strip() for s in str(args.extra_b_subsets).split(",") if s.strip()]
                    c_subs = [s.strip() for s in str(args.extra_c_subsets).split(",") if s.strip()]
                    sh_toks = (60_000 if smoke else int(args.extra_shard_tokens))
                    max_live_sh = (3 if smoke else int(getattr(args, "extra_max_live_shards", 0)))
                    b_scale = min(1.0, max(0.06, float(args.train_budget_s) / 21580.0)) if int(getattr(args, "extra_scale_by_budget", 1)) else 1.0
                    max_tok_a = 360_000 if smoke else max(220_000_000, int(float(args.extra_max_tokens_a) * b_scale))
                    max_tok_b = 360_000 if smoke else max(380_000_000, int(float(args.extra_max_tokens_b) * b_scale))
                    max_tok_c = 360_000 if smoke else max(320_000_000, int(float(args.extra_max_tokens_c) * b_scale))
                    if a_subs and float(args.extra_a_share) > 0.0:
                        tier_specs.append({
                            "tier": "a", "subsets": a_subs,
                            "require_resolved1": True, "require_think": True,
                            "shard_tokens": sh_toks,
                            "max_tokens": max_tok_a,
                            "max_per_repo": int(args.extra_max_per_repo), "enc_threads": 2,
                            "oh_norm": bool(int(args.extra_oh_norm)), "parallel_streams": 1,
                            "exclude_train_res1": bool(int(getattr(args, "extra_a_r0_only", 1))),
                            "max_live_shards": max_live_sh,
                        })
                    if b_subs:
                        tier_specs.append({
                            "tier": "b_ml", "subsets": b_subs,
                            "require_resolved1": True, "require_think": True,
                            "shard_tokens": sh_toks,
                            "max_tokens": max_tok_b,
                            "max_per_repo": int(args.extra_max_per_repo), "enc_threads": 4,
                            "oh_norm": False, "parallel_streams": 2,
                            "max_live_shards": max_live_sh,
                        })
                    if c_subs and float(args.extra_c_share) > 0.0:
                        tier_specs.append({
                            "tier": "c_think", "subsets": c_subs,
                            "require_resolved1": True, "require_think": True,
                            "shard_tokens": sh_toks,
                            "max_tokens": max_tok_c,
                            "max_per_repo": int(args.extra_max_per_repo), "enc_threads": 4,
                            "oh_norm": bool(int(args.extra_oh_norm)), "parallel_streams": 2,
                            "max_live_shards": max_live_sh,
                        })
                    if tier_specs:
                        extra_streamer = ES.AsyncExtraCorpusStreamer(
                            extra_root=extra_root, ctok_path=ctok_path, tier_specs=tier_specs,
                            tag="sr36", data_root=data_train,
                        )
                        print(
                            f"[extra] Launched zero-wait AsyncExtraCorpusStreamer tiers={extra_streamer.active_tiers} "
                            f"oh_norm={int(args.extra_oh_norm)} max_live={max_live_sh} root={extra_streamer.out_root} "
                            f"(shard={sh_toks/1e6:.2f}M tok)",
                            flush=True,
                        )
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            ctok_ok[0] = False
            ctok_ok[1] = repr(exc)
    if use_ddp:
        dist.broadcast_object_list(ctok_ok, src=0)
    if not ctok_ok[0]:
        raise RuntimeError(f"Rank-0 tokenizer/prep failed: {ctok_ok[1]}")
    ctok = M.CopyTikTok.load(ctok_path)
    tagger = PU.ToolArgsTokenTagger(ctok)

    if smoke:
        # Tiny subset retokenization in smoke mode for sub-10s CPU verification
        sub_idx = list(range(min(24, n_all)))
        tmp_dir = os.path.join(args.out, "_smoke_tmp")
        if rank == 0:
            t_arr, c_arr, o_arr, turn_offs = PU.retokenize_and_tag_subset(
                data_train, src_tok_json, ctok, src_offs, sub_idx, tmp_dir, n_workers=2, max_chars_smoke=24000
            )
            np.save(os.path.join(tmp_dir, "toks.npy"), t_arr)
            np.save(os.path.join(tmp_dir, "cats.npy"), c_arr)
            np.save(os.path.join(tmp_dir, "offs.npy"), o_arr)
        if use_ddp:
            dist.barrier()
        toks_mmap = np.load(os.path.join(tmp_dir, "toks.npy"), mmap_mode="r")
        cats_mmap = np.load(os.path.join(tmp_dir, "cats.npy"), mmap_mode="r")
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.asarray(sub_idx, dtype=np.int64)
        turn_offs = _extract_turn_offsets(toks_mmap, offs, int(ctok.token_to_id("<|start_header_id|>") or -1))
    else:
        toks_mmap, offs, doc_indices, tmp_dir, retok_stats = PU.retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp,
            forced_doc_indices=sub10_orig_idx,
        )
        cats_mmap, pretag_s = PU.pretag_corpus_parallel(
            toks_mmap, offs, tagger, ctok.eos_id, tmp_dir, rank, world, use_ddp
        )
        hdr_id = ctok.token_to_id("<|start_header_id|>")
        turn_offs = _extract_turn_offsets(toks_mmap, offs, int(hdr_id) if hdr_id is not None else -1) if float(args.turncrop_prob) > 0.0 else None
        if rank == 0:
            print(f"[prep] Corpus ready (sub10={int(sub10_mode)}): {retok_stats} | pretag={pretag_s}s", flush=True)

    # Collect metadata on Rank 0 (non-blocking in sub10_mode so GPU training starts with 0s idle wait)
    # Strictly wrapped in try/except before collective per 2026-12-02 00:45 UTC directive.
    meta_bundle = [None]
    meta_ready_init = True
    if rank == 0:
        n_doc = len(offs)
        try:
            if sub10_mode and meta_scanner is not None and (not meta_scanner.is_done()):
                meta_res, meta_s, meta_err = None, 0.0, "async_pending"
                meta_ready_init = False
            else:
                meta_res, meta_s, meta_err = meta_scanner.join() if meta_scanner is not None else (None, 0.0, "none")
                meta_ready_init = True
            r_all = None
            rep_all = None
            if meta_res is not None:
                r_all, rep_all, ins_all = meta_res
                res_sub = r_all[doc_indices]
                rep_sub = [rep_all[int(i)] or f"unk_{int(i) % 256}" for i in doc_indices]
                ins_sub = [ins_all[int(i)] for i in doc_indices]
            elif sub10_mode and sub10_fast_repos is not None and len(sub10_fast_repos) == n_doc:
                res_sub = np.ones(n_doc, dtype=np.int8)
                rep_sub = list(sub10_fast_repos)
                ins_sub = [f"inst_{i}" for i in range(n_doc)]
            else:
                res_sub = np.ones(n_doc, dtype=np.int8)
                rep_sub = [f"bucket_{i % 200}" for i in range(n_doc)]
                ins_sub = [f"inst_{i}" for i in range(n_doc)]

            # Build disjoint unseen-repo holdout (<=1.2% of corpus; in sub10 mode drawn from non-sub10 repos so 100% of sub10 trains)
            repo_to_loc = {}
            for loc_i, rk in enumerate(rep_sub):
                repo_to_loc.setdefault(rk, []).append(loc_i)
            rng = np.random.default_rng(int(args.seed) + 99)
            repos_shuf = sorted(repo_to_loc.keys())
            rng.shuffle(repos_shuf)

            holdout_repos = set()
            holdout_set = set()
            unseen_orig = []
            seen_orig = []
            if args.eval_gap and not smoke:
                lens_loc = (offs[:, 1] - offs[:, 0]).astype(np.int64)
                if sub10_mode and non_sub10_orig_idx:
                    src_lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
                    u_short = [int(i) for i in non_sub10_orig_idx if (r_all is None or r_all[i] == 1) and src_lens[i] <= 32768]
                    u_long = [int(i) for i in non_sub10_orig_idx if (r_all is None or r_all[i] == 1) and src_lens[i] > 32768]
                    rng.shuffle(u_short); rng.shuffle(u_long)
                    nu2 = int(args.n_unseen_eval) // 2
                    unseen_orig = u_short[:nu2] + u_long[:int(args.n_unseen_eval) - nu2]
                    if rep_all is not None:
                        for ui in unseen_orig:
                            if rep_all[ui]:
                                holdout_repos.add(rep_all[ui].lower())
                    else:
                        for ui in unseen_orig:
                            slo, shi = int(src_offs[ui, 0]), int(src_offs[ui, 1])
                            s_u, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
                            rk_u = PU._extract_exact_sub10_repo_key(s_u) if s_u else ""
                            if rk_u:
                                holdout_repos.add(rk_u.lower())
                else:
                    for rk in repos_shuf:
                        if len(holdout_repos) >= int(args.n_holdout_repos):
                            break
                        locs = repo_to_loc[rk]
                        if len(locs) > 12:
                            continue  # avoid holding out a huge repo
                        res1_locs = [l for l in locs if res_sub[l] == 1]
                        if len(res1_locs) >= 2:
                            holdout_repos.add(rk)
                            for l in locs:
                                holdout_set.add(l)
                    u_short = [int(doc_indices[l]) for l in sorted(holdout_set) if res_sub[l] == 1 and lens_loc[l] <= 32768]
                    u_long = [int(doc_indices[l]) for l in sorted(holdout_set) if res_sub[l] == 1 and lens_loc[l] > 32768]
                    rng.shuffle(u_short); rng.shuffle(u_long)
                    nu2 = int(args.n_unseen_eval) // 2
                    unseen_orig = u_short[:nu2] + u_long[:int(args.n_unseen_eval) - nu2]

                s_short = [int(doc_indices[l]) for l in range(n_doc) if l not in holdout_set and res_sub[l] == 1 and lens_loc[l] <= 32768]
                s_long = [int(doc_indices[l]) for l in range(n_doc) if l not in holdout_set and res_sub[l] == 1 and lens_loc[l] > 32768]
                rng.shuffle(s_short); rng.shuffle(s_long)
                ns2 = int(args.n_seen_eval) // 2
                seen_orig = s_short[:ns2] + s_long[:int(args.n_seen_eval) - ns2]

            eval_seen_docs = PU.prepare_eval_docs_parallel(data_train, src_tok_json, ctok, src_offs, seen_orig, tmp_dir, n_workers=16) if seen_orig else []
            eval_unseen_docs = PU.prepare_eval_docs_parallel(data_train, src_tok_json, ctok, src_offs, unseen_orig, tmp_dir, n_workers=16) if unseen_orig else []

            # Complementary repo bags if k_members >= 2 and bag_drop_frac > 0
            train_repos = [r for r in repos_shuf if r not in holdout_repos]
            n_drop = int(round(float(args.bag_drop_frac) * len(train_repos))) if int(args.k_members) >= 2 else 0
            bag_holdouts = []
            for m_i in range(int(args.k_members)):
                drop_r = set(train_repos[m_i * n_drop:(m_i + 1) * n_drop]) if n_drop > 0 else set()
                h_i = set(holdout_set)
                for rk in drop_r:
                    for l in repo_to_loc[rk]:
                        h_i.add(l)
                bag_holdouts.append(h_i)

            print(
                f"[prep] Metadata ok={meta_res is not None} ({meta_s:.1f}s, ready={meta_ready_init}) | holdout={len(holdout_set)} docs ({len(holdout_repos)} repos) | "
                f"eval_seen={len(eval_seen_docs)} eval_unseen={len(eval_unseen_docs)}",
                flush=True,
            )
            meta_bundle[0] = ((res_sub, rep_sub, ins_sub), bag_holdouts, eval_seen_docs, eval_unseen_docs, meta_ready_init, holdout_repos)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            fb_res = np.ones(n_doc, dtype=np.int8)
            fb_rep = [f"bucket_{i % 200}" for i in range(n_doc)]
            fb_ins = [f"inst_{i}" for i in range(n_doc)]
            meta_bundle[0] = ((fb_res, fb_rep, fb_ins), [set() for _ in range(int(args.k_members))], [], [], True, set())

    if use_ddp:
        dist.broadcast_object_list(meta_bundle, src=0)
    meta_aligned, bag_holdouts, eval_seen_docs, eval_unseen_docs, meta_ready_init, holdout_repos = meta_bundle[0]
    meta_state = {"ready": bool(meta_ready_init), "aligned": meta_aligned}
    # Free source corpus mmap + SourceDecoder across all 8 ranks right after setup (~900 MiB host RSS saved)
    del src_dec, src_toks, src_offs
    gc.collect()

    prep_elapsed = time.perf_counter() - t_job0
    k_mem = max(1, int(args.k_members))
    if float(args.train_budget_s) <= 1200.0:
        per_mem_res, k2_res = 22.0, 12.0
    elif float(args.train_budget_s) <= 3700.0:
        per_mem_res, k2_res = 38.0, 18.0
    else:
        per_mem_res, k2_res = 55.0, 28.0
    post_reserve_s = 0.0 if smoke else (per_mem_res * k_mem + (k2_res if k_mem >= 2 else 0.0))
    rem_budget = max(30.0, float(args.train_budget_s) - prep_elapsed - post_reserve_s)
    member_specs = _parse_member_specs(args, k_mem)
    per_mem_budget = rem_budget / float(k_mem)
    if use_ddp:
        t_bud = torch.tensor([per_mem_budget], dtype=torch.float64, device=device)
        dist.broadcast(t_bud, src=0)
        per_mem_budget = float(t_bud.item())

    member_results = []
    try:
        for m_i in range(k_mem):
            res_m = train_member(
                args, m_i, member_specs[m_i], int(args.seed) + m_i * 1000, per_mem_budget,
                ctok, toks_mmap, cats_mmap, offs, turn_offs, meta_aligned,
                bag_holdouts[m_i], eval_seen_docs, eval_unseen_docs,
                device, rank, world, use_ddp,
                meta_scanner=meta_scanner, doc_indices=doc_indices, meta_state=meta_state,
                extra_streamer=extra_streamer, holdout_repos=holdout_repos,
            )
            member_results.append(res_m)
    finally:
        if rank == 0 and extra_streamer is not None:
            extra_streamer.stop_and_cleanup()

    if rank == 0 and meta_scanner is not None and not meta_state.get("ready", True):
        if getattr(meta_scanner, "_proc", None) is not None and meta_scanner._proc.poll() is None:
            try:
                meta_scanner._proc.kill()
                meta_scanner._proc.wait(timeout=2.0)
            except Exception:
                pass
        if getattr(meta_scanner, "_tmp_path", None) and os.path.exists(meta_scanner._tmp_path):
            try:
                os.unlink(meta_scanner._tmp_path)
            except OSError:
                pass

    # Save member weights on Rank 0 first so all ranks can load & calibrate static ensemble weights cleanly
    ens_files = []
    save_ok = [True, ""]
    if rank == 0:
        try:
            if k_mem == 1:
                torch.save(member_results[0]["sd_cpu"], os.path.join(args.out, "model.pt"))
            else:
                for m_i, r in enumerate(member_results):
                    fn = f"model_{m_i}.pt"
                    torch.save(r["sd_cpu"], os.path.join(args.out, fn))
                    ens_files.append(fn)
                m0_src = os.path.join(args.out, "model_0.pt")
                m_dst = os.path.join(args.out, "model.pt")
                if os.path.exists(m_dst):
                    os.unlink(m_dst)
                try:
                    os.link(m0_src, m_dst)
                except OSError:
                    shutil.copyfile(m0_src, m_dst)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            save_ok[0] = False
            save_ok[1] = repr(exc)
    if use_ddp:
        dist.broadcast_object_list(save_ok, src=0)
    if not save_ok[0]:
        raise RuntimeError(f"Rank-0 checkpoint save failed: {save_ok[1]}")

    ens_weights = [1.0 / k_mem] * k_mem
    ens_beta_geo = 0.0
    ens_alpha_poe = 1.0
    ens_cal_bpb = None
    ens_cal_mode = "default"
    if k_mem >= 2 and eval_unseen_docs:
        ens_models = []
        for m_i, r in enumerate(member_results):
            m_tmp = M._load_mhgau_fast(r["m_cfg"], os.path.join(args.out, f"model_{m_i}.pt"), device)
            ens_models.append(m_tmp)
        w_best, bg_best, ap_best, ens_bpb_best, ens_bpb_unif, ens_cal_mode = eval_ens_weights_ddp(
            ens_models, eval_unseen_docs, ctok, int(args.seq_len), device, rank, world, use_ddp
        )
        ens_weights = w_best
        ens_beta_geo = float(bg_best)
        ens_alpha_poe = float(ap_best)
        ens_cal_bpb = round(ens_bpb_best, 5)
        if rank == 0:
            print(
                f"[ens] K={k_mem} unseen holdout ({ens_cal_mode}): unif_lin={ens_bpb_unif:.5f} -> cal={ens_bpb_best:.5f} "
                f"weights={[round(x, 4) for x in ens_weights]} beta_geo={ens_beta_geo:.3f} alpha_poe={ens_alpha_poe:.3f}",
                flush=True,
            )
        del ens_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cfg_ok = [True, ""]
    if rank == 0:
        try:
            m_cfg = member_results[0]["m_cfg"]
            cfg_out = {
                "model": m_cfg,
                "k_members": k_mem,
                "members": [
                    {
                        "spec": member_specs[i],
                        "tokens_seen": r["tokens_seen"],
                        "opt_steps": r["opt_steps"],
                        "train_wall_s": r["train_wall_s"],
                        "keep_swa": r["keep_swa"],
                        "best_ckpt": r["best_ckpt"],
                        "cal_tau": r["cal_tau"],
                        "pre_unseen": r["pre_unseen"],
                        "post_unseen": r["post_unseen"],
                        "gap_logs": r["gap_logs"],
                    }
                    for i, r in enumerate(member_results)
                ],
            }
            if k_mem >= 2:
                cfg_out["ensemble_ckpts"] = ens_files
                cfg_out["ensemble_weights"] = ens_weights
                cfg_out["ensemble_beta_geo"] = ens_beta_geo
                cfg_out["ensemble_alpha_poe"] = ens_alpha_poe
                cfg_out["ensemble_cal_mode"] = ens_cal_mode
                cfg_out["ensemble_model_cfgs"] = [r["m_cfg"] for r in member_results]
                if ens_cal_bpb is not None:
                    cfg_out["ensemble_unseen_bpb"] = ens_cal_bpb
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            if os.path.isdir(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"[done] Exported {args.out} (k={k_mem}) in {time.perf_counter()-t_job0:.1f}s total wall", flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            cfg_ok[0] = False
            cfg_ok[1] = repr(exc)

    if use_ddp:
        dist.broadcast_object_list(cfg_ok, src=0)
        dist.barrier()
        dist.destroy_process_group()
    if not cfg_ok[0]:
        raise RuntimeError(f"Rank-0 config export failed: {cfg_ok[1]}")


if __name__ == "__main__":
    main()
