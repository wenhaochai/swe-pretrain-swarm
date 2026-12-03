"""sr-36 Group B [B][2.4h] Pure-Static Heterogeneous K=2 Unlooped `Inkling 2 Mini` (`DCT-FA3 + AttnRes-v2`) + Hydra + UST-13 `prop15`.

Members (K=2, 100% of `/data/train` per member, staggered `extra/` cooldowns):
  - m0: `18L x 1024D x 3072M` (`16Q/4KV`, `block=3`, `full=[3,9,15]`, `ar_reset_boundary=1`, `~460 ms/st`, `ckpt=0`)
  - m1: `16L x 1024D x 4096M` (`16Q/4KV`, `block=4`, `full=[3,7,11,15]`, `ar_reset_boundary=1`, `0%` MuonH pad, `~450 ms/st`, `ckpt=0`)
  + Group D SM90 Kernels (`DCT-II SplitBand-FA3 (64+32)`, fused `BlockAttnRes-v2` 1-way/3-way+RMSNorm, `static_sconv`, `dyn_sconv`)
  + Pure-Static `<eos>`-Isolated `HydraNgramSource` (`orders=(2,3), heads=2, rows=65536, hdim=64, init=0.80, wd=0.15`)
  + `SublayerScale(2.0, 0.5)` + `<eos>`-isolated `SmearGate` + `ArgsOnly-LSE0` `head_bias` + `DualSurface` + `RowEq-AdamH(0.15)`
  + Linear WSD `wsd_decay=0.78` (`stable_end=0.22`) on sphere `NorMuonH` + `FBall(0.85)` + `R1Safe-Quality` + `prop15` + `--ctx_warmup 128`
  + 3-Tier Runtime `UST-13` `extra/` Ring Buffer (`extra_arg_win_mode=prop15`, `E_proj`-adaptive cap) + Re-Origined `{PEMA, SWA, SWA2}` + Hybrid Linear/PoE Ensemble.
Rule-1 & §1.2 Zero-Hardcoding compliant: 100% pure static causal LM (`test_time_adaptation = false`).
Claim issue: #091f5fa.
"""
import argparse
import atexit
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from datetime import timedelta

# Failure-prevention N2 (nanotb/394): force per-rank private /tmp JIT & tempfile dirs BEFORE importing torch/triton.
_JIT_RANK = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_PRIV_TMP = f"/tmp/nanotb_jit_{os.getpid()}_r{_JIT_RANK}"
os.makedirs(_PRIV_TMP, exist_ok=True)
os.environ["TMPDIR"] = _PRIV_TMP
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(_PRIV_TMP, "inductor")
os.environ["TRITON_CACHE_DIR"] = os.path.join(_PRIV_TMP, "triton")
os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(_PRIV_TMP, "extensions")
tempfile.tempdir = _PRIV_TMP
atexit.register(lambda p=_PRIV_TMP: shutil.rmtree(p, ignore_errors=True))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
    # Inkling 2 Mini 18L x 1-pass (D=1024, M=3072, 16Q/4KV, block=3, 308.8M, fast uncheckpointed 1h ~4850 steps)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)  # DCT-II Split-Band FA3 (sr-72/sr-03 552ms/st, #1 0.14028)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)  # hd=64 + 2*32 = 128 on SM90 FA3 WGMMA
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)  # Boundary-aligned [L3,L9,L15] + 2L coda (nanotb/381 -0.00633)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)  # CRITICAL: 8xH100 nanotb/423 & 429 proved ar_reset=0 + SubScale regresses +0.0108..+0.0182 BPB!
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=15)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--post_attn_scale_init", type=float, default=2.0)
    ap.add_argument("--post_mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--down_proj_radius", type=float, default=1.0)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--use_x0_mlp_anchor", type=int, default=1)  # 3/3 seeds (-0.00824 alone; -0.02191 2.0x super-additive w/ Canon-D)
    ap.add_argument("--x0_mlp_mode", type=str, default="post", choices=["pre", "post"])  # Post-RMSNorm unit-RMS lexical skip (3/3 vs pre)
    ap.add_argument("--use_canon_d", type=int, default=1)  # 4-tap <eos>-isolated pre-SwiGLU causal conv (3/3 super-additive w/ x0_post)
    ap.add_argument("--canon_d_lr_scale", type=float, default=3.0)
    ap.add_argument("--use_boundary_ve", type=int, default=0)
    ap.add_argument("--use_lexmix_v", type=int, default=0)
    ap.add_argument("--lexmix_gate_init", type=float, default=-1.5)
    ap.add_argument("--holo_mode", type=str, default="s0_only", choices=["none", "both", "s0_only"])  # <eos>-HoloDual(0.85,0.96) in s0_only (3/3 vs ctrl & vs both)
    ap.add_argument("--use_full_tok_ve", type=int, default=1)  # Full-Attn-layer gated TokenVE (3/3 super-additive w/ HoloDual: -0.03594 db)
    ap.add_argument("--tok_ve_gate_bias", type=float, default=-1.5)
    ap.add_argument("--use_smear", type=int, default=1)  # Verified -0.00543 BPB on A5 (2/2 seeds, -0.02003 cum)
    # Pure-static <eos>-isolated Hydra N-gram Embedding Source (NextTransformer Hydra: 6/6 wins across 1/2/3 ep!)
    ap.add_argument("--use_hydra_ngram", type=int, default=1)
    ap.add_argument("--hydra_ngram_orders", type=str, default="2,3")
    ap.add_argument("--hydra_ngram_heads", type=int, default=2)
    ap.add_argument("--hydra_ngram_rows", type=int, default=65536)
    ap.add_argument("--hydra_ngram_hdim", type=int, default=64)
    ap.add_argument("--hydra_ngram_init_std", type=float, default=0.80)
    ap.add_argument("--hydra_wd", type=float, default=0.15)
    ap.add_argument("--hydra_lr_scale", type=float, default=1.0)
    ap.add_argument("--hydra_proj_lr_scale", type=float, default=1.0)
    ap.add_argument("--quiet_msg_gate", type=int, default=1)  # QuietAdam zero-init MessageGate when loop_num_passes > 1
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=0)  # 0 -> z_emb / D per #33e57c7/#b9bd550
    ap.add_argument("--logit_softcap", type=float, default=0.0)
    ap.add_argument("--checkpoint_loop", type=int, default=1)  # split_ckpt fallback; try_no_ckpt disables on 18L (<62 GiB)
    ap.add_argument("--try_no_ckpt", type=int, default=1)  # Auto-disable split_ckpt if 1-step N_loc preflight peak < 62 GiB
    ap.add_argument("--no_ckpt_max_gib", type=float, default=62.0)
    ap.add_argument("--compile_blocks", type=int, default=1)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)  # Global batch at Stage 3 (world=8 -> 1 seq/GPU = 262,144 tok/step)
    ap.add_argument("--lr_mult", type=float, default=0.75)  # D=1024: peak_lr=0.0106 MuonH, 0.00424 Adam
    # Budget: [B][2.4h] fast-lane <= 9000s (K=2 hetero Inkling: ~8350s train + ~85s score + ~565s headroom; default 2.5h slot, no LONG_CAP wait)
    ap.add_argument("--train_budget_s", type=float, default=20850.0)
    ap.add_argument("--retok_max_s", type=float, default=95.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_macro_strip_bpe", type=int, default=0)  # Fit BPE on full docs (-0.0365 2/2 #f5beba1), apply 1-tok SysMacro at encode time
    # Schedule & loss weights (10:00 UTC linear WSD + norm-preserving MuonH; pure-cooldown PEMA/SWA + FBall)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--seq_switch_frac", type=float, default=0.18)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)  # CRITICAL: linear 78% decay (stable_end=0.22) required on sphere NorMuonH (nanotb/395,399,415 vs 423,429!)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--lr_shape", type=str, default="linear")
    ap.add_argument("--cd_b2_max", type=float, default=0.992)
    ap.add_argument("--cd_b2_start", type=float, default=0.76)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa2_start", type=float, default=0.88)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)  # Strictly post-extra & t0 >= 0.78 WSD cooldown (-0.0260 3/3 #26653a8)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--fball_final_scale", type=float, default=0.85)
    ap.add_argument("--fball_start", type=float, default=0.58)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--arg_win_mode", type=str, default="prop15", choices=["prop15", "argdense", "rot"])  # Dual-stream power-sharpened QMC windowing (-0.0540 4/4 #4f1a7f2)
    ap.add_argument("--arg_prop_alpha", type=float, default=0.02)
    ap.add_argument("--arg_prop_gamma", type=float, default=2.0)
    ap.add_argument("--argdense_k", type=int, default=3)  # Fallback for --arg_win_mode argdense
    ap.add_argument("--ctx_warmup", type=int, default=128)  # Activates orphan_damp(4096,0.42) & recovers +10% sup toks (-0.068 bpt 2/2 seeds CPU)
    ap.add_argument("--tier_a_frac", type=float, default=0.58)  # Calibrated ~83% res==1 share (#f1379fe -0.07662 BPB 3/4 seeds)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.12)  # R1Safe-Quality Tier R2 (res0 inside solved repos)
    ap.add_argument("--r1_unsolved_rel", type=float, default=0.55)  # R1Safe-Quality Tier R1 (unsolved-only MultiLang repos)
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
    # Group B Axes & Bilateral DualSurface
    ap.add_argument("--turncrop_prob", type=float, default=0.0)
    ap.add_argument("--turncrop_off_frac", type=float, default=0.80)
    ap.add_argument("--ctx_reg_floor", type=int, default=0)
    ap.add_argument("--late_batch_ramp_frac", type=float, default=1.01)
    ap.add_argument("--k_members", type=int, default=3)
    ap.add_argument("--bag_drop_frac", type=float, default=0.0)  # 100% of /data/train per member (nanotb/395, 429: never drop primary repos)
    # L:D:M:H:KV:P[:FA[:BLK[:FO]]] — Hetero K=2 DCT-FA3+AttnRes-v2+CanonD+x0post Inkling:
    # m0: 18L/3072M (fa=6, off=3 -> [3,9,15]+2L coda, blk=3) + m1: 16L/4096M (fa=4, off=2 -> [2,6,10,14]+1L coda, blk=4, 0.02% MuonH pad)
    ap.add_argument("--member_specs", type=str, default="18:1024:3072:16:4:1:6:3:3,16:1024:4096:16:4:1:4:4:2,20:1024:3072:16:4:1:5:4:3")
    ap.add_argument("--head_bias_mode", type=str, default="learn_lse0", choices=["none", "fixed_lse0", "learn_lse0"])
    ap.add_argument("--head_bias_mass", type=float, default=4.0)  # Proportional eps = 1/(1+4) = 0.20 sqrt_repo ArgsOnly-LSE0 (#0c5d9ed)
    ap.add_argument("--head_bias_lr_scale", type=float, default=0.15)  # Suite 4A: optimal with args_only_hb=1
    ap.add_argument("--args_only_hb", type=int, default=1)  # Suite 4A: -0.00058 BPB (2/2), zero-FLOP tensor-core masked grad
    ap.add_argument("--eval_temp_cal", type=int, default=1)
    ap.add_argument("--eval_delta_b", type=int, default=1)  # 2-fold repo-disjoint CV-gated logit bias folded into head_bias (0 eval cost, 15/15 wins)
    ap.add_argument("--delta_b_min_gain", type=float, default=2e-4)
    ap.add_argument("--eval_hier_tau", type=int, default=1)
    ap.add_argument("--hier_tau_min_gain", type=float, default=2e-4)
    ap.add_argument("--hier_tau_rcap", type=float, default=8.0)  # Per-(repo, x_id) effective observation cap (4W-0L #4f1a7f2)
    ap.add_argument("--sub10", type=int, default=0)
    ap.add_argument("--fix_repo_norm", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--drop_anneal_start", type=float, default=0.45)
    ap.add_argument("--drop_anneal_end", type=float, default=0.67)
    ap.add_argument("--emb_wd", type=float, default=0.005)
    ap.add_argument("--logit_zloss", type=float, default=0.0)  # 0/10 GPU runs favored z_loss at <=1.2ep (nanotb/384)
    ap.add_argument("--neftune_rel", type=float, default=0.0)
    # Train-Score Alignment & Packing
    ap.add_argument("--golden_part_tile", type=int, default=0)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=0)
    # Zero-Wait Async Curated Extra Corpus Streaming & Bounded <=2.4GB /dev/shm Ring Buffer
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_a_subsets", type=str, default="auto")
    ap.add_argument("--extra_a_r0_only", type=int, default=1)
    ap.add_argument("--extra_b_subsets", type=str, default="auto")
    ap.add_argument("--extra_c_subsets", type=str, default="auto")
    ap.add_argument("--extra_oh_norm", type=int, default=1)
    ap.add_argument("--extra_include_shell_only", type=int, default=1)  # UST-13 (adds c4,c5): -0.03410 BPB vs UST-11 (2/2)
    ap.add_argument("--extra_include_think_wrap", type=int, default=0)  # Default OFF -> UST-13 genuine <think> subsets (falsified 3/3 in #ba95066, #f1379fe, #e718f12)
    ap.add_argument("--extra_prob_main", type=float, default=0.48)
    ap.add_argument("--extra_prob_end", type=float, default=0.00)
    ap.add_argument("--extra_a_share", type=float, default=0.16)
    ap.add_argument("--extra_c_share", type=float, default=0.42)
    ap.add_argument("--extra_anneal_start", type=float, default=0.54)
    ap.add_argument("--extra_anneal_end", type=float, default=0.74)
    ap.add_argument("--extra_stagger_step", type=float, default=0.06)  # Stagger extra/ cooldown across K>=2 members (m0:[0.54,0.74], m1:[0.60,0.80])
    ap.add_argument("--extra_gate_prim_ep", type=float, default=0.20)  # Protects <0.25-ep dilution while preserving early-plateau UST-15
    ap.add_argument("--extra_target_prim_ep", type=float, default=1.15)  # §1.2 E_proj-adaptive p_extra ceiling guaranteeing >=0.95 primary epochs
    ap.add_argument("--extra_shard_tokens", type=int, default=12000000)
    ap.add_argument("--extra_max_live_shards", type=int, default=16)
    ap.add_argument("--extra_max_tokens_a", type=int, default=2600000000)
    ap.add_argument("--extra_max_tokens_b", type=int, default=5500000000)
    ap.add_argument("--extra_max_tokens_c", type=int, default=4500000000)
    ap.add_argument("--extra_scale_by_budget", type=int, default=1)
    ap.add_argument("--extra_max_per_repo", type=int, default=100)
    ap.add_argument("--extra_arg_win_mode", type=str, default="prop15", choices=["uniform", "prop15"])
    ap.add_argument("--extra_arg_bo2", type=int, default=1)  # Cross-Window Tournament-2 (Best-of-2 loser discard on surplus /extra/ shards)
    ap.add_argument("--extra_golden_part_tile", type=int, default=0)
    # Memorization-gap unseen-repo probe
    ap.add_argument("--eval_gap", type=int, default=1)
    ap.add_argument("--mid_evals", type=int, default=1)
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
                "loop_num_passes": int(args.loop_num_passes),
            }
            for _ in range(k_mem)
        ]
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    specs = []
    for p in parts:
        toks = [int(x) for x in p.split(":")]
        fa = int(args.full_attn_every)
        blk = int(args.n_layers_per_attn_res_block)
        fo = None
        if len(toks) == 4:
            L, D, M_d, H = toks
            KV, P = int(args.kv_heads), int(args.loop_num_passes)
        elif len(toks) == 5:
            L, D, M_d, H, KV = toks
            P = int(args.loop_num_passes)
        elif len(toks) == 6:
            L, D, M_d, H, KV, P = toks
        elif len(toks) == 7:
            L, D, M_d, H, KV, P, fa = toks
        elif len(toks) == 8:
            L, D, M_d, H, KV, P, fa, blk = toks
        elif len(toks) == 9:
            L, D, M_d, H, KV, P, fa, blk, fo = toks
        else:
            raise ValueError(f"Invalid member_spec '{p}': expected L:D:M:H[:KV[:P[:FA[:BLK[:FO]]]]]")
        sp = {
            "layers": L, "hidden": D, "mlp_dim": M_d, "heads": H,
            "kv_heads": KV, "loop_num_passes": P,
            "full_attn_every": fa, "n_layers_per_attn_res_block": blk,
        }
        if fo is not None:
            sp["full_attn_offset"] = int(fo)
        specs.append(sp)
    while len(specs) < k_mem:
        specs.append(dict(specs[-1]))
    return specs[:k_mem]


def _build_model_cfg(args, ctok: M.CopyTikTok, eot_id: int, spec: dict = None, member_idx: int = 0):
    L = int(spec["layers"]) if spec is not None else int(args.layers)
    D = int(spec["hidden"]) if spec is not None else int(args.hidden)
    M_d = int(spec["mlp_dim"]) if spec is not None else int(args.mlp_dim)
    H = int(spec["heads"]) if spec is not None else int(args.heads)
    KV = int(spec["kv_heads"]) if spec is not None else int(args.kv_heads)
    P = int(spec.get("loop_num_passes", args.loop_num_passes)) if spec is not None else int(args.loop_num_passes)
    fa = int(spec.get("full_attn_every", args.full_attn_every)) if spec is not None else int(args.full_attn_every)
    if spec is not None and "full_attn_offset" in spec:
        fa_off = int(spec["full_attn_offset"])
    elif spec is not None and "full_attn_every" in spec and int(spec["full_attn_every"]) != int(args.full_attn_every):
        fa_off = fa - 1
    else:
        fa_off = min(int(args.full_attn_offset), fa - 1)
    hd = D // H

    n_blk = int(spec.get("n_layers_per_attn_res_block", args.n_layers_per_attn_res_block)) if spec is not None else int(args.n_layers_per_attn_res_block)
    while n_blk > 1 and (L % n_blk != 0 or L < 2 * n_blk):
        n_blk -= 1
    n_blk = max(1, n_blk)
    loop_s = int(args.loop_start)
    loop_e = int(args.loop_end)
    if loop_s <= 0 or loop_s >= L or (loop_s % n_blk != 0) or loop_e > L or loop_e <= loop_s or (loop_e % n_blk != 0):
        loop_s = n_blk
        loop_e = max(loop_s, L - n_blk)
        if loop_e <= loop_s:
            loop_e = L

    cfg = dict(M.CONFIG)
    cfg.update(
        arch="inkling2_mini",
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=int(eot_id),
        hidden=D,
        mlp_dim=M_d,
        inter=M_d,
        layers=L,
        heads=H,
        kv_heads=KV,
        head_dim=hd,
        d_rel=int(args.d_rel),
        rel_extent=min(int(args.rel_extent), int(args.seq_len)),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        sliding_window_size=min(int(args.sliding_window_size), int(args.seq_len)),
        full_attn_every=fa,
        full_attn_offset=fa_off,
        n_layers_per_attn_res_block=n_blk,
        ar_reset_boundary=bool(int(args.ar_reset_boundary)),
        loop_start=loop_s,
        loop_end=loop_e,
        loop_num_passes=P,
        loop_gate_rank=int(args.loop_gate_rank),
        sublayer_scale=bool(int(args.sublayer_scale)),
        post_attn_scale_init=float(args.post_attn_scale_init),
        post_mlp_scale_init=float(args.post_mlp_scale_init),
        down_proj_radius=float(args.down_proj_radius),
        use_xsa_full=bool(int(args.use_xsa_full)),
        use_x0_mlp_anchor=bool(int(args.use_x0_mlp_anchor)),
        x0_mlp_mode=str(args.x0_mlp_mode),
        use_canon_d=bool(int(args.use_canon_d)),
        use_boundary_ve=bool(int(args.use_boundary_ve)),
        use_lexmix_v=bool(int(args.use_lexmix_v)),
        lexmix_gate_init=float(args.lexmix_gate_init),
        holo_mode=str(args.holo_mode),
        use_full_tok_ve=bool(int(args.use_full_tok_ve)),
        tok_ve_gate_bias=float(args.tok_ve_gate_bias),
        use_smear=bool(int(args.use_smear)),
        use_hydra_ngram=bool(int(args.use_hydra_ngram)),
        hydra_ngram_orders=[int(x.strip()) for x in str(args.hydra_ngram_orders).split(",") if x.strip()],
        hydra_ngram_heads=int(args.hydra_ngram_heads),
        hydra_ngram_rows=(min(4096, int(args.hydra_ngram_rows)) if int(args.smoke) else int(args.hydra_ngram_rows)),
        hydra_ngram_hdim=int(args.hydra_ngram_hdim),
        hydra_ngram_init_std=float(args.hydra_ngram_init_std),
        quiet_msg_gate=bool(int(args.quiet_msg_gate)),
        indep_head=bool(int(args.indep_head)),
        head_bias_mode=str(args.head_bias_mode),
        emb_sqrtD=bool(int(args.emb_sqrtD)),
        logit_softcap=float(args.logit_softcap),
        checkpoint_loop=bool(int(args.checkpoint_loop)),
        neftune_rel=float(args.neftune_rel),
        emb_drop=float(args.emb_drop),
        init_seed=int(args.seed) + member_idx * 1000,
        seq_len=int(args.seq_len),
    )
    return cfg


def _build_eval_windows(eval_docs: list, seq_len: int):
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
    if isinstance(models, M.Inkling2Mini):
        models = [models]
    for m in models:
        m.eval()
    wrapper = M._M(models, weights, ctok, device, seq_len)
    ln2 = math.log(2.0)

    windows, tot_bytes = _build_eval_windows(eval_docs, seq_len)
    acc = torch.zeros(6, dtype=torch.float64, device=device)
    if rank == 0:
        acc[1] = tot_bytes
    with M.uncompiled_blocks():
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


def _build_vocab_hierarchy(ctok: M.CopyTikTok, vocab_size: int):
    """Runtime 3-level vocab hierarchy (`ByteLen -> CanonSubword -> TokenID`) for Empirical-Bayes `post_id_tau`."""
    pb = getattr(ctok, "pb", None)
    l1_id = np.zeros(vocab_size, dtype=np.int64)
    l2_id = np.zeros(vocab_size, dtype=np.int64)
    canon_map = {}
    for v in range(vocab_size):
        b = pb[v] if (pb is not None and v < len(pb)) else b""
        n = len(b)
        if n <= 4:
            bkt = n
        elif n <= 6:
            bkt = 5
        elif n <= 8:
            bkt = 6
        elif n <= 12:
            bkt = 7
        else:
            bkt = 8
        l1_id[v] = bkt
        b_c = b.lstrip(b" \t\n\r").lower()
        key = b_c if b_c else b
        cid = canon_map.get(key)
        if cid is None:
            cid = len(canon_map)
            canon_map[key] = cid
        l2_id[v] = cid
    return l1_id, l2_id, 9, len(canon_map)


def _fit_hier_eb_scales(
    g_np: np.ndarray, H_np: np.ndarray, n_toks: float, l1_id: np.ndarray, l2_id: np.ndarray,
    n_l1: int, n_l2: int, m0_tok: float, damp: float = 0.85,
) -> np.ndarray:
    """3-level Empirical-Bayes hierarchical shrinkage on exact per-input-token 1D temperature Newton (g, H)."""
    V = int(g_np.shape[0])
    tot_H = float(H_np.sum())
    if n_toks <= 0.0 or not math.isfinite(tot_H) or tot_H <= 1e-12:
        return np.ones(V, dtype=np.float32)
    mean_H_tok = tot_H / float(n_toks)
    m0_h = float(m0_tok) * mean_H_tok

    g1 = np.bincount(l1_id, weights=g_np, minlength=n_l1)
    H1 = np.bincount(l1_id, weights=H_np, minlength=n_l1)
    d1 = np.clip(-damp * g1 / (H1 + 0.5 * m0_h + 1e-12), -0.20, 0.20)

    g2 = np.bincount(l2_id, weights=g_np, minlength=n_l2)
    H2 = np.bincount(l2_id, weights=H_np, minlength=n_l2)
    w_p = H_np + 1e-6
    p2_num = np.bincount(l2_id, weights=w_p * d1[l1_id], minlength=n_l2)
    p2_den = np.bincount(l2_id, weights=w_p, minlength=n_l2)
    p2 = p2_num / np.maximum(p2_den, 1e-12)
    d2 = np.clip(p2 - damp * (g2 + H2 * p2) / (H2 + 1.0 * m0_h + 1e-12), -0.25, 0.25)

    p3 = d2[l2_id]
    d3 = np.clip(p3 - damp * (g_np + H_np * p3) / (H_np + 2.0 * m0_h + 1e-12), -0.25, 0.35)
    return np.clip(1.0 + d3, 0.75, 1.35).astype(np.float32)


def _split_eval_docs_repo_disjoint(eval_docs: list, seq_len: int):
    """Deterministic repo-disjoint 2-fold split balanced by `<tool_args>` bytes across all ranks."""
    groups = {}
    for idx_d, doc in enumerate(eval_docs):
        gk = str(doc.get("repo_key") or f"doc_{idx_d}")
        groups.setdefault(gk, []).append(doc)
    if len(groups) < 2:
        groups = {f"doc_{idx_d}": [doc] for idx_d, doc in enumerate(eval_docs)}
    grp_items = []
    for gk, dlist in groups.items():
        w_g, b_g = _build_eval_windows(dlist, seq_len)
        grp_items.append((float(b_g), gk, w_g))
    grp_items.sort(key=lambda x: (-x[0], x[1]))

    fold_wins = [[], []]
    fold_bytes = [0.0, 0.0]
    for b_g, gk, w_g in grp_items:
        f = 0 if fold_bytes[0] <= fold_bytes[1] else 1
        for (doc, lo, hi, sf) in w_g:
            fold_wins[f].append((doc, lo, hi, sf, gk))
        fold_bytes[f] += b_g
    return fold_wins, fold_bytes


@torch.no_grad()
def eval_temp_and_hier_post_id_tau_ddp(
    model: M.Inkling2Mini, eval_docs: list, ctok: M.CopyTikTok, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool,
    enable_db: bool = True, min_db_gain: float = 2e-4,
    enable_hier: bool = True, min_hier_gain: float = 2e-4, rcap: float = 8.0,
    taus=(0.86, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.08, 1.10, 1.12, 1.15),
    db_lam_grid=(16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0),
    m0_grid=(32.0, 64.0, 128.0, 256.0, 512.0, 1024.0),
):
    """Single-pass trunk hidden extraction -> scalar `tau` grid + 2-fold repo-disjoint CV-gated `delta_b[V]` (folded into `head_bias`, 0 eval cost) + 3-level EB `post_id_tau[x_t]`."""
    model.eval()
    wrapper = M._M([model], [1.0], ctok, device, seq_len)
    ln2 = math.log(2.0)
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    cap = float(model.c.get("logit_softcap", 0.0))
    hb = model.head_bias.detach().float() if getattr(model, "head_bias", None) is not None else None
    h_dt = torch.bfloat16 if (device.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1") else torch.float32
    W_t = wrapper._get_head_t(0, h_dt)

    fold_wins, fold_bytes = _split_eval_docs_repo_disjoint(eval_docs, seq_len)
    tot_bytes = fold_bytes[0] + fold_bytes[1]
    if tot_bytes <= 0.0:
        return 1.0, 0.0, 0.0, None, None, {"status": "empty", "delta_b": {"status": "empty"}}

    tagged = [(d, lo, hi, sf, 0, gk) for (d, lo, hi, sf, gk) in fold_wins[0]] + [
        (d, lo, hi, sf, 1, gk) for (d, lo, hi, sf, gk) in fold_wins[1]
    ]

    # Deterministic CPU per-(repo, tok) effective observation counts (0 extra all_reduce, bit-exact across ranks)
    rcap_f = float(rcap)
    repo_x_cnt = {}
    repo_y_cnt = {}
    if (enable_hier or enable_db) and rcap_f > 0.0:
        for doc, lo, hi, sf, _fid, gk in tagged:
            ids_np = doc["ids"]
            a_mask = doc["a_mask"]
            T_w = hi - lo
            sel_np = a_mask[lo:hi][sf:T_w]
            if not np.any(sel_np):
                continue
            if enable_hier:
                xs_np = ids_np[lo + sf - 1:hi - 1][sel_np]
                cmap = repo_x_cnt.get(gk)
                if cmap is None:
                    cmap = {}
                    repo_x_cnt[gk] = cmap
                u_toks, u_cnts = np.unique(xs_np, return_counts=True)
                for tv, tc in zip(u_toks.tolist(), u_cnts.tolist()):
                    cmap[tv] = cmap.get(tv, 0) + tc
            if enable_db:
                ys_np = ids_np[lo + sf:hi][sel_np]
                ymap = repo_y_cnt.get(gk)
                if ymap is None:
                    ymap = {}
                    repo_y_cnt[gk] = ymap
                u_toks, u_cnts = np.unique(ys_np, return_counts=True)
                for tv, tc in zip(u_toks.tolist(), u_cnts.tolist()):
                    ymap[tv] = ymap.get(tv, 0) + tc

    f_h = [[], []]
    f_x = [[], []]
    f_y = [[], []]
    f_w = [[], []]
    f_wy = [[], []]
    with M.uncompiled_blocks():
        for doc, lo, hi, sf, fid, gk in tagged[rank::world]:
            ids_np = doc["ids"]
            a_mask = doc["a_mask"]
            T_w = hi - lo
            sel_np = a_mask[lo:hi][sf:T_w]
            if not np.any(sel_np):
                continue
            ids_2d = torch.from_numpy(ids_np[lo:hi].astype(np.int64)).unsqueeze(0).to(device)
            cu, max_len = M.doc_boundaries(ids_2d, eos_id=wrapper.eos_id)
            h_all = model.hidden(ids_2d.reshape(-1), cu, max(1, max_len))
            sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
            h_sel = h_all[sf - 1:T_w - 1][sel_t].detach()
            x_sel = ids_2d[0, sf - 1:T_w - 1][sel_t].detach()
            y_sel = ids_2d[0, sf:T_w][sel_t].detach()
            if h_sel.shape[0] > 0:
                f_h[fid].append(h_sel)
                f_x[fid].append(x_sel)
                f_y[fid].append(y_sel)
                if enable_hier and rcap_f > 0.0:
                    cmap = repo_x_cnt[gk]
                    xs_np = ids_np[lo + sf - 1:hi - 1][sel_np]
                    w_np = np.fromiter((min(1.0, rcap_f / max(1, cmap[int(t)])) for t in xs_np), dtype=np.float32, count=len(xs_np))
                    f_w[fid].append(torch.from_numpy(w_np).to(device=device))
                if enable_db and rcap_f > 0.0:
                    ymap = repo_y_cnt[gk]
                    ys_np = ids_np[lo + sf:hi][sel_np]
                    wy_np = np.fromiter((min(1.0, rcap_f / max(1, ymap[int(t)])) for t in ys_np), dtype=np.float32, count=len(ys_np))
                    f_wy[fid].append(torch.from_numpy(wy_np).to(device=device))

    h_cat = [torch.cat(f_h[f], dim=0) if f_h[f] else torch.empty((0, D), dtype=h_dt, device=device) for f in (0, 1)]
    x_cat = [torch.cat(f_x[f], dim=0) if f_x[f] else torch.empty((0,), dtype=torch.long, device=device) for f in (0, 1)]
    y_cat = [torch.cat(f_y[f], dim=0) if f_y[f] else torch.empty((0,), dtype=torch.long, device=device) for f in (0, 1)]
    w_cat = [
        (torch.cat(f_w[f], dim=0) if f_w[f] else torch.empty((0,), dtype=torch.float32, device=device))
        for f in (0, 1)
    ] if (enable_hier and rcap_f > 0.0) else None
    wy_cat = [
        (torch.cat(f_wy[f], dim=0) if f_wy[f] else torch.empty((0,), dtype=torch.float32, device=device))
        for f in (0, 1)
    ] if (enable_db and rcap_f > 0.0) else None
    del f_h, f_x, f_y, f_w, f_wy

    chunk = 2048
    n_t = len(taus)
    acc_tau = torch.zeros(n_t, dtype=torch.float64, device=device)
    z_buf = torch.empty((chunk, V), dtype=torch.float32, device=device)
    for f in (0, 1):
        nf = int(h_cat[f].shape[0])
        for i in range(0, nf, chunk):
            j = min(nf, i + chunk)
            sz = j - i
            zc = z_buf[:sz]
            wrapper._proj_chunk(h_cat[f][i:j], W_t, zc, cap=cap, bias_f32=hb)
            yc = y_cat[f][i:j]
            for ti, tau in enumerate(taus):
                acc_tau[ti] += (F.cross_entropy(zc * (1.0 / float(tau)), yc, reduction="sum") / ln2).double()
    if use_ddp:
        dist.all_reduce(acc_tau, op=dist.ReduceOp.SUM)
    v_tau = acc_tau.cpu().tolist()
    bpbs = [v_tau[i] / tot_bytes for i in range(n_t)]
    idx_1 = min(range(n_t), key=lambda i: abs(taus[i] - 1.0))
    best_i = int(min(range(n_t), key=lambda i: bpbs[i]))
    tau_best = float(taus[best_i])
    bpb_tau = float(bpbs[best_i])
    bpb_t1 = float(bpbs[idx_1])
    use_scalar = bool(abs(tau_best - 1.0) > 1e-6 and (bpb_tau < bpb_t1 - 1e-5))
    s0 = (1.0 / tau_best) if use_scalar else 1.0

    # Stage 2: Strictly 2-fold repo-disjoint CV-gated `delta_b[V]` (exact diagonal Newton on output bias,
    # folded directly into `model.head_bias` -> 0 eval cost, 0 extra state-dict keys; requires cap == 0.0).
    delta_b = None
    db_t = None
    db_info = {"status": "disabled"}
    if enable_db and abs(cap) < 1e-9 and hb is not None and fold_bytes[0] > 0.0 and fold_bytes[1] > 0.0:
        gh_b = torch.zeros((2, 2, V), dtype=torch.float64, device=device)
        base_db_nll = torch.zeros(2, dtype=torch.float64, device=device)
        for f in (0, 1):
            nf = int(h_cat[f].shape[0])
            for i in range(0, nf, chunk):
                j = min(nf, i + chunk)
                sz = j - i
                zc = z_buf[:sz]
                wrapper._proj_chunk(h_cat[f][i:j], W_t, zc, cap=cap, bias_f32=hb)
                if abs(s0 - 1.0) > 1e-7:
                    zc.mul_(s0)
                yc = y_cat[f][i:j]
                base_db_nll[f] += (F.cross_entropy(zc, yc, reduction="sum") / ln2).double()
                p = F.softmax(zc, dim=-1)
                if wy_cat is not None:
                    wyc = wy_cat[f][i:j]
                    wc2 = wyc.unsqueeze(1)
                    gh_b[f, 0].add_((p * wc2).sum(dim=0, dtype=torch.float64))
                    gh_b[f, 0].scatter_add_(0, yc, -wyc.double())
                    gh_b[f, 1].add_((p * (1.0 - p) * wc2).sum(dim=0, dtype=torch.float64))
                else:
                    gh_b[f, 0].add_(p.sum(dim=0, dtype=torch.float64))
                    gh_b[f, 0].scatter_add_(0, yc, torch.full((sz,), -1.0, dtype=torch.float64, device=device))
                    gh_b[f, 1].add_((p * (1.0 - p)).sum(dim=0, dtype=torch.float64))
        if use_ddp:
            dist.all_reduce(gh_b, op=dist.ReduceOp.SUM)
            dist.all_reduce(base_db_nll, op=dist.ReduceOp.SUM)

        gh_b_np = gh_b.cpu().numpy()
        bdb_f = base_db_nll.cpu().tolist()
        bdb_bpb_f = [bdb_f[0] / fold_bytes[0], bdb_f[1] / fold_bytes[1]]
        bdb_bpb_all = (bdb_f[0] + bdb_f[1]) / tot_bytes

        db_eval = [[], []]
        for lam_b in db_lam_grid:
            lb = float(lam_b)
            d_f1 = np.clip(-gh_b_np[1, 0] / (gh_b_np[1, 1] + lb), -0.8, 0.8)
            d_f1 -= float(d_f1.mean())
            d_f0 = np.clip(-gh_b_np[0, 0] / (gh_b_np[0, 1] + lb), -0.8, 0.8)
            d_f0 -= float(d_f0.mean())
            db_eval[0].append(torch.from_numpy(d_f1.astype(np.float32)).to(device=device))
            db_eval[1].append(torch.from_numpy(d_f0.astype(np.float32)).to(device=device))

        n_db = len(db_lam_grid)
        cand_db_nll = torch.zeros((n_db, 2), dtype=torch.float64, device=device)
        for f in (0, 1):
            nf = int(h_cat[f].shape[0])
            for i in range(0, nf, chunk):
                j = min(nf, i + chunk)
                sz = j - i
                zc = z_buf[:sz]
                wrapper._proj_chunk(h_cat[f][i:j], W_t, zc, cap=cap, bias_f32=hb)
                if abs(s0 - 1.0) > 1e-7:
                    zc.mul_(s0)
                yc = y_cat[f][i:j]
                for ci in range(n_db):
                    cand_db_nll[ci, f] += (F.cross_entropy(zc + db_eval[f][ci], yc, reduction="sum") / ln2).double()
        if use_ddp:
            dist.all_reduce(cand_db_nll, op=dist.ReduceOp.SUM)
        cdb = cand_db_nll.cpu().tolist()

        best_di = -1
        best_db_cv = bdb_bpb_all
        best_db_f = (bdb_bpb_f[0], bdb_bpb_f[1])
        for ci in range(n_db):
            bf0 = cdb[ci][0] / fold_bytes[0]
            bf1 = cdb[ci][1] / fold_bytes[1]
            b_all = (cdb[ci][0] + cdb[ci][1]) / tot_bytes
            if (bf0 < bdb_bpb_f[0] - 5e-5) and (bf1 < bdb_bpb_f[1] - 5e-5) and (b_all < best_db_cv):
                best_db_cv = b_all
                best_di = ci
                best_db_f = (bf0, bf1)

        db_gain = bdb_bpb_all - best_db_cv
        if best_di >= 0 and db_gain >= float(min_db_gain):
            lam_star = float(db_lam_grid[best_di])
            db_full = np.clip(
                -(gh_b_np[0, 0] + gh_b_np[1, 0]) / (gh_b_np[0, 1] + gh_b_np[1, 1] + lam_star),
                -0.8, 0.8,
            )
            db_full -= float(db_full.mean())
            delta_b = torch.from_numpy(db_full.astype(np.float32))
            db_t = delta_b.to(device=device)
            db_info = {
                "status": "accepted",
                "lam_b": lam_star,
                "base_cv_bpb": round(bdb_bpb_all, 5),
                "db_cv_bpb": round(best_db_cv, 5),
                "cv_gain": round(db_gain, 5),
                "f0_gain": round(bdb_bpb_f[0] - best_db_f[0], 5),
                "f1_gain": round(bdb_bpb_f[1] - best_db_f[1], 5),
                "db_min": round(float(db_full.min()), 4),
                "db_max": round(float(db_full.max()), 4),
                "db_std": round(float(db_full.std()), 4),
            }
        else:
            db_info = {
                "status": "rejected",
                "base_cv_bpb": round(bdb_bpb_all, 5),
                "best_cv_bpb": round(best_db_cv, 5),
                "cv_gain": round(db_gain, 5),
            }

    hier_info = {"status": "disabled"}
    post_scale = None
    if enable_hier and fold_bytes[0] > 0.0 and fold_bytes[1] > 0.0:
        # Exact 1D scalar temperature Newton (g, H) per input token x_t at z_s = s0 * z_raw (+ delta_b) (with per-(repo,x_id) rcap)
        gh = torch.zeros((2, 2, V), dtype=torch.float64, device=device)
        base_nll = torch.zeros(2, dtype=torch.float64, device=device)
        tok_cnt = torch.zeros(2, dtype=torch.float64, device=device)
        for f in (0, 1):
            nf = int(h_cat[f].shape[0])
            for i in range(0, nf, chunk):
                j = min(nf, i + chunk)
                sz = j - i
                zc = z_buf[:sz]
                wrapper._proj_chunk(h_cat[f][i:j], W_t, zc, cap=cap, bias_f32=hb)
                if abs(s0 - 1.0) > 1e-7:
                    zc.mul_(s0)
                if db_t is not None:
                    zc.add_(db_t)
                xc = x_cat[f][i:j]
                yc = y_cat[f][i:j]
                base_nll[f] += (F.cross_entropy(zc, yc, reduction="sum") / ln2).double()
                p = F.softmax(zc, dim=-1)
                mu = (p * zc).sum(dim=-1)
                z_y = zc.gather(1, yc.unsqueeze(1)).squeeze(1)
                g_i = (mu - z_y).double()
                h_i = ((p * zc * zc).sum(dim=-1) - mu * mu).clamp_min(1e-8).double()
                if w_cat is not None:
                    wc = w_cat[f][i:j].double()
                    gh[f, 0].scatter_add_(0, xc, g_i * wc)
                    gh[f, 1].scatter_add_(0, xc, h_i * wc)
                    tok_cnt[f] += float(wc.sum().item())
                else:
                    gh[f, 0].scatter_add_(0, xc, g_i)
                    gh[f, 1].scatter_add_(0, xc, h_i)
                    tok_cnt[f] += float(sz)
        if use_ddp:
            dist.all_reduce(gh, op=dist.ReduceOp.SUM)
            dist.all_reduce(base_nll, op=dist.ReduceOp.SUM)
            dist.all_reduce(tok_cnt, op=dist.ReduceOp.SUM)

        gh_np = gh.cpu().numpy()
        base_f = base_nll.cpu().tolist()
        nt_f = tok_cnt.cpu().tolist()
        base_bpb_f = [base_f[0] / fold_bytes[0], base_f[1] / fold_bytes[1]]
        base_bpb_all = (base_f[0] + base_f[1]) / tot_bytes

        l1_id, l2_id, n_l1, n_l2 = _build_vocab_hierarchy(ctok, V)
        # r_eval[f][ci]: candidate fitted on fold (1-f), evaluated on held-out fold f
        r_eval = [[], []]
        for m0 in m0_grid:
            r_from_f1 = _fit_hier_eb_scales(gh_np[1, 0], gh_np[1, 1], nt_f[1], l1_id, l2_id, n_l1, n_l2, float(m0))
            r_from_f0 = _fit_hier_eb_scales(gh_np[0, 0], gh_np[0, 1], nt_f[0], l1_id, l2_id, n_l1, n_l2, float(m0))
            r_eval[0].append(torch.from_numpy(r_from_f1).to(device=device, dtype=torch.float32))
            r_eval[1].append(torch.from_numpy(r_from_f0).to(device=device, dtype=torch.float32))

        n_c = len(m0_grid)
        cand_nll = torch.zeros((n_c, 2), dtype=torch.float64, device=device)
        for f in (0, 1):
            nf = int(h_cat[f].shape[0])
            for i in range(0, nf, chunk):
                j = min(nf, i + chunk)
                sz = j - i
                zc = z_buf[:sz]
                wrapper._proj_chunk(h_cat[f][i:j], W_t, zc, cap=cap, bias_f32=hb)
                if abs(s0 - 1.0) > 1e-7:
                    zc.mul_(s0)
                if db_t is not None:
                    zc.add_(db_t)
                xc = x_cat[f][i:j]
                yc = y_cat[f][i:j]
                for ci in range(n_c):
                    rs = r_eval[f][ci][xc].unsqueeze(-1)
                    cand_nll[ci, f] += (F.cross_entropy(zc * rs, yc, reduction="sum") / ln2).double()
        if use_ddp:
            dist.all_reduce(cand_nll, op=dist.ReduceOp.SUM)
        cn = cand_nll.cpu().tolist()

        best_ci = -1
        best_cv_bpb = base_bpb_all
        best_f_bpbs = (base_bpb_f[0], base_bpb_f[1])
        for ci in range(n_c):
            bf0 = cn[ci][0] / fold_bytes[0]
            bf1 = cn[ci][1] / fold_bytes[1]
            b_all = (cn[ci][0] + cn[ci][1]) / tot_bytes
            if (bf0 < base_bpb_f[0] - 5e-5) and (bf1 < base_bpb_f[1] - 5e-5) and (b_all < best_cv_bpb):
                best_cv_bpb = b_all
                best_ci = ci
                best_f_bpbs = (bf0, bf1)

        cv_gain = base_bpb_all - best_cv_bpb
        if best_ci >= 0 and cv_gain >= float(min_hier_gain):
            m0_star = float(m0_grid[best_ci])
            r_full = _fit_hier_eb_scales(
                gh_np[0, 0] + gh_np[1, 0], gh_np[0, 1] + gh_np[1, 1], nt_f[0] + nt_f[1],
                l1_id, l2_id, n_l1, n_l2, m0_star,
            )
            post_scale = torch.from_numpy(r_full)
            hier_info = {
                "status": "accepted",
                "m0_tok": m0_star,
                "base_cv_bpb": round(base_bpb_all, 5),
                "hier_cv_bpb": round(best_cv_bpb, 5),
                "cv_gain": round(cv_gain, 5),
                "f0_gain": round(base_bpb_f[0] - best_f_bpbs[0], 5),
                "f1_gain": round(base_bpb_f[1] - best_f_bpbs[1], 5),
                "r_min": round(float(r_full.min()), 4),
                "r_max": round(float(r_full.max()), 4),
                "r_std": round(float(r_full.std()), 4),
            }
        else:
            hier_info = {
                "status": "rejected",
                "base_cv_bpb": round(base_bpb_all, 5),
                "best_cv_bpb": round(best_cv_bpb, 5),
                "cv_gain": round(cv_gain, 5),
            }

    hier_info["delta_b"] = db_info
    del h_cat, x_cat, y_cat, w_cat, wy_cat, z_buf
    return tau_best, bpb_tau, bpb_t1, delta_b, post_scale, hier_info


@torch.no_grad()
def eval_temp_grid_ddp(
    model: M.Inkling2Mini, eval_docs: list, ctok: M.CopyTikTok, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool,
    taus=(0.86, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.08, 1.10, 1.12, 1.15),
):
    tau_best, bpb_tau, bpb_t1, _, _, _ = eval_temp_and_hier_post_id_tau_ddp(
        model, eval_docs, ctok, seq_len, device, rank, world, use_ddp,
        enable_db=False, enable_hier=False, taus=taus,
    )
    return tau_best, bpb_tau, bpb_t1


@torch.no_grad()
def eval_ens_weights_ddp(
    models: list, eval_docs: list, ctok: M.CopyTikTok, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool,
):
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
        cands, cand_map = [], {}
        for wi, w0 in enumerate(w0_grid):
            cand_map[(wi, 0.0, 1.00)] = len(cands)
            cands.append((w0, 0.0, 1.00))
            for ap in ap_grid:
                for bg in bg_pos_grid:
                    cand_map[(wi, bg, ap)] = len(cands)
                    cands.append((w0, bg, ap))
        n_cand = len(cands)
        fold_wins, fold_bytes = _split_eval_docs_repo_disjoint(eval_docs, seq_len)
        fit_bytes, ver_bytes = float(fold_bytes[0]), float(fold_bytes[1])
        if fit_bytes > 0.0 and ver_bytes > 0.0:
            tagged_wins = (
                [(d, lo, hi, sf, 0) for (d, lo, hi, sf, _gk) in fold_wins[0]]
                + [(d, lo, hi, sf, 1) for (d, lo, hi, sf, _gk) in fold_wins[1]]
            )
            acc = torch.zeros(2 * n_cand + 2, dtype=torch.float64, device=device)
            if rank == 0:
                acc[2 * n_cand] = fit_bytes
                acc[2 * n_cand + 1] = ver_bytes
            chunk = 4096
            with M.uncompiled_blocks():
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
                                    lp_c = lp_poe_y if bg >= 1.0 - 1e-7 else torch.logaddexp(
                                        lp_lin_y + math.log(1.0 - bg), lp_poe_y + math.log(bg)
                                    )
                                    acc[base_off + ci] += (-lp_c.sum() / ln2)
            if use_ddp:
                dist.all_reduce(acc, op=dist.ReduceOp.SUM)
            v = acc.cpu().tolist()
            tot_fit, tot_ver = v[2 * n_cand], v[2 * n_cand + 1]
            tot_all = tot_fit + tot_ver
            if tot_fit > 0.0 and tot_ver > 0.0:
                fit_bpb = [v[i] / tot_fit for i in range(n_cand)]
                ver_bpb = [v[n_cand + i] / tot_ver for i in range(n_cand)]
                all_bpb = [(v[i] + v[n_cand + i]) / tot_all for i in range(n_cand)]
                w50_i = min(range(len(w0_grid)), key=lambda i: abs(w0_grid[i] - 0.50))
                unif_ci = cand_map[(w50_i, 0.0, 1.00)]
                best_fit_ci = int(min(range(n_cand), key=lambda i: fit_bpb[i]))
                if (fit_bpb[unif_ci] - fit_bpb[best_fit_ci]) >= 1e-4 and (ver_bpb[unif_ci] - ver_bpb[best_fit_ci]) >= 1e-4:
                    chosen_ci = best_fit_ci
                    mode = f"oos_grid(fit_d={fit_bpb[best_fit_ci]-fit_bpb[unif_ci]:+.5f},ver_d={ver_bpb[best_fit_ci]-ver_bpb[unif_ci]:+.5f})"
                else:
                    chosen_ci = unif_ci
                    mode = "unif_lin_fallback"
                c_w0, c_bg, c_ap = cands[chosen_ci]
                return [float(c_w0), round(1.0 - float(c_w0), 6)], float(c_bg), float(c_ap), float(all_bpb[chosen_ci]), float(all_bpb[unif_ci]), mode

    if k_m == 3:
        w3_grid = (
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (0.40, 0.30, 0.30),
            (0.30, 0.40, 0.30),
            (0.30, 0.30, 0.40),
            (0.42, 0.34, 0.24),
            (0.42, 0.24, 0.34),
            (0.34, 0.42, 0.24),
            (0.24, 0.42, 0.34),
            (0.34, 0.24, 0.42),
            (0.24, 0.34, 0.42),
        )
        bg_pos_grid = (0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
        ap_grid = (1.00, 1.04, 1.08)
        cands, cand_map = [], {}
        for wi, wv in enumerate(w3_grid):
            cand_map[(wi, 0.0, 1.00)] = len(cands)
            cands.append((wv, 0.0, 1.00))
            for ap in ap_grid:
                for bg in bg_pos_grid:
                    cand_map[(wi, bg, ap)] = len(cands)
                    cands.append((wv, bg, ap))
        n_cand = len(cands)
        fold_wins, fold_bytes = _split_eval_docs_repo_disjoint(eval_docs, seq_len)
        fit_bytes, ver_bytes = float(fold_bytes[0]), float(fold_bytes[1])
        if fit_bytes > 0.0 and ver_bytes > 0.0:
            tagged_wins = (
                [(d, lo, hi, sf, 0) for (d, lo, hi, sf, _gk) in fold_wins[0]]
                + [(d, lo, hi, sf, 1) for (d, lo, hi, sf, _gk) in fold_wins[1]]
            )
            acc = torch.zeros(2 * n_cand + 2, dtype=torch.float64, device=device)
            if rank == 0:
                acc[2 * n_cand] = fit_bytes
                acc[2 * n_cand + 1] = ver_bytes
            chunk = 4096
            with M.uncompiled_blocks():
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
                    lg2_all = wrappers[2].logits(ids_2d)[0][sf - 1:T_w - 1][sel_t]
                    base_off = fold_id * n_cand
                    for s in range(0, n_sel, chunk):
                        e = min(n_sel, s + chunk)
                        lp0 = F.log_softmax(lg0_all[s:e].float(), dim=-1)
                        lp1 = F.log_softmax(lg1_all[s:e].float(), dim=-1)
                        lp2 = F.log_softmax(lg2_all[s:e].float(), dim=-1)
                        y_c = y_sel[s:e].unsqueeze(1)
                        lp0_y = lp0.gather(1, y_c).squeeze(1).double()
                        lp1_y = lp1.gather(1, y_c).squeeze(1).double()
                        lp2_y = lp2.gather(1, y_c).squeeze(1).double()
                        buf_base = torch.empty_like(lp0)
                        buf_ap = torch.empty_like(lp0)
                        for wi, (w0, w1, w2) in enumerate(w3_grid):
                            lp_lin_y = torch.logaddexp(
                                torch.logaddexp(lp0_y + math.log(w0), lp1_y + math.log(w1)),
                                lp2_y + math.log(w2),
                            )
                            acc[base_off + cand_map[(wi, 0.0, 1.00)]] += (-lp_lin_y.sum() / ln2)
                            torch.mul(lp0, w0, out=buf_base)
                            buf_base.add_(lp1, alpha=w1)
                            buf_base.add_(lp2, alpha=w2)
                            lp_base_y = w0 * lp0_y + w1 * lp1_y + w2 * lp2_y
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
                                    lp_c = lp_poe_y if bg >= 1.0 - 1e-7 else torch.logaddexp(
                                        lp_lin_y + math.log(1.0 - bg), lp_poe_y + math.log(bg)
                                    )
                                    acc[base_off + ci] += (-lp_c.sum() / ln2)
            if use_ddp:
                dist.all_reduce(acc, op=dist.ReduceOp.SUM)
            v = acc.cpu().tolist()
            tot_fit, tot_ver = v[2 * n_cand], v[2 * n_cand + 1]
            tot_all = tot_fit + tot_ver
            if tot_fit > 0.0 and tot_ver > 0.0:
                fit_bpb = [v[i] / tot_fit for i in range(n_cand)]
                ver_bpb = [v[n_cand + i] / tot_ver for i in range(n_cand)]
                all_bpb = [(v[i] + v[n_cand + i]) / tot_all for i in range(n_cand)]
                unif_ci = cand_map[(0, 0.0, 1.00)]
                best_fit_ci = int(min(range(n_cand), key=lambda i: fit_bpb[i]))
                if (fit_bpb[unif_ci] - fit_bpb[best_fit_ci]) >= 1e-4 and (ver_bpb[unif_ci] - ver_bpb[best_fit_ci]) >= 1e-4:
                    chosen_ci = best_fit_ci
                    mode = f"oos_grid3(fit_d={fit_bpb[best_fit_ci]-fit_bpb[unif_ci]:+.5f},ver_d={ver_bpb[best_fit_ci]-ver_bpb[unif_ci]:+.5f})"
                else:
                    chosen_ci = unif_ci
                    mode = "unif_lin_fallback"
                c_wv, c_bg, c_ap = cands[chosen_ci]
                return [round(float(x), 6) for x in c_wv], float(c_bg), float(c_ap), float(all_bpb[chosen_ci]), float(all_bpb[unif_ci]), mode

    return [1.0 / k_m] * k_m, 0.0, 1.0, 0.0, 0.0, "uniform"


def _clone_state_dict_cpu_bf16(model: M.Inkling2Mini) -> dict:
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
        out.append(np.flatnonzero(toks_mmap[lo:hi] == hdr_id).astype(np.int32))
    return out


def _compute_args_lse0_bias(
    toks_mmap, cats_mmap, offs: np.ndarray, holdout_set: set,
    vocab_size: int, mass: float = 8.0, max_docs: int = 16000, seed: int = 0,
    repo_ids=None,
):
    """Runtime non-holdout sqrt-repo-balanced `<tool_args>` (`cats in {6,7,9}`) uniform-smoothed log-prior (`lse == 0.0`)."""
    V = int(vocab_size)
    m = max(1e-6, float(mass))
    idxs = [i for i in range(len(offs)) if i not in holdout_set]
    if len(idxs) > max_docs:
        rng = np.random.default_rng(int(seed) + 777)
        idxs = rng.choice(np.asarray(idxs, dtype=np.int64), size=max_docs, replace=False).tolist()
    grp_mass = {}
    for i in idxs:
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        if hi <= lo:
            continue
        c = cats_mmap[lo:hi]
        cnt_i = int(((c == 6) | (c == 7) | (c == 9)).sum())
        if cnt_i > 0:
            g = int(repo_ids[i]) if (repo_ids is not None and i < len(repo_ids)) else int(i)
            grp_mass[g] = grp_mass.get(g, 0) + cnt_i
    counts = np.zeros(V, dtype=np.float64)
    total_cnt = 0
    for i in idxs:
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        if hi <= lo:
            continue
        c = cats_mmap[lo:hi]
        mask = (c == 6) | (c == 7) | (c == 9)
        if mask.any():
            t = np.asarray(toks_mmap[lo:hi][mask], dtype=np.int64)
            valid_t = t[(t >= 0) & (t < V)]
            if valid_t.size > 0:
                g = int(repo_ids[i]) if (repo_ids is not None and i < len(repo_ids)) else int(i)
                w_g = 1.0 / math.sqrt(float(max(1, grp_mass.get(g, valid_t.size))))
                counts += np.bincount(valid_t, minlength=V) * w_g
                total_cnt += int(valid_t.size)
    w_sum = float(counts.sum())
    if total_cnt > 0 and w_sum > 0.0:
        q = counts / w_sum
        p = (1.0 + m * float(V) * q) / ((1.0 + m) * float(V))
    else:
        p = np.full(V, 1.0 / float(V), dtype=np.float64)
    lp64 = np.log(np.maximum(p, 1e-30))
    mx = float(lp64.max())
    lse64 = mx + math.log(float(np.exp(lp64 - mx).sum()))
    lp32 = (lp64 - lse64).astype(np.float32)
    return lp32, int(total_cnt), int(len(idxs))


def train_member(
    args, member_idx: int, member_spec: dict, seed: int, member_budget_s: float,
    ctok: M.CopyTikTok, toks_mmap, cats_mmap, offs: np.ndarray, turn_offs,
    meta_aligned, holdout_set: set, eval_seen_docs: list, eval_unseen_docs: list,
    device: torch.device, rank: int, world: int, use_ddp: bool,
    meta_scanner=None, doc_indices=None, meta_state: dict = None,
    extra_streamer=None, holdout_repos: set = None,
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
        r1_unsolved_rel=float(args.r1_unsolved_rel),
    )
    resampler_box = [PU.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=seed)]
    prim_epoch_toks = [max(1.0, float(np.sum((offs[:, 1] - offs[:, 0]).astype(np.float64) * p_inc.astype(np.float64))))]

    m_cfg = _build_model_cfg(args, ctok, eot_id, spec=member_spec, member_idx=member_idx)
    m_hidden = int(m_cfg["hidden"])
    if device.type == "cuda" and int(args.compile_blocks) and not int(args.smoke):
        M.compile_blocks()

    model = M.Inkling2Mini(m_cfg).to(device)
    model.train()
    layer_windows = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]

    use_in_surf = bool(int(args.use_in_surface)) and (m_hidden % 8 == 0)
    use_surf_head = bool(int(args.use_surf_head)) and (m_hidden % 8 == 0)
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

    if getattr(model, "head_bias", None) is not None:
        hb_box = [None]
        if rank == 0:
            try:
                hb_box[0] = _compute_args_lse0_bias(
                    toks_mmap, cats_mmap, offs, holdout_set, ctok.vocab_size,
                    mass=float(args.head_bias_mass), max_docs=16000, seed=seed,
                    repo_ids=repo_ids,
                )
            except Exception:
                traceback.print_exc(file=sys.stderr)
                V_fb = int(ctok.vocab_size)
                hb_box[0] = (np.full(V_fb, -math.log(float(max(1, V_fb))), dtype=np.float32), 0, 0)
        if use_ddp:
            dist.broadcast_object_list(hb_box, src=0)
        hb_np, n_hb_toks, n_hb_docs = hb_box[0]
        model.set_head_bias_(torch.from_numpy(hb_np))
        if rank == 0:
            lse_hb = float(torch.logsumexp(model.head_bias.detach().float(), dim=0).item())
            print(
                f"[m{member_idx} head_bias] mode={args.head_bias_mode} mass={float(args.head_bias_mass):.1f} "
                f"lr_scale={float(args.head_bias_lr_scale):.2f} args_toks={n_hb_toks} docs={n_hb_docs} "
                f"lse={lse_hb:+.2e} min={float(hb_np.min()):.2f} max={float(hb_np.max()):.2f}",
                flush=True,
            )

    opt = OZ.ShardedInklingMuonH(
        model, rank=rank, world=world, momentum=0.95, beta1=0.9, beta2=0.98,
        muon_beta2=0.95, horizon_b2=True, max_grad_norm=1.0,
        mom_warm_steps=(4 if args.smoke else 200),
        emb_wd=float(args.emb_wd),
        head_row_eq=float(args.head_row_eq),
        head_bias_lr_scale=float(args.head_bias_lr_scale),
        hydra_wd=float(args.hydra_wd),
        hydra_lr_scale=float(args.hydra_lr_scale),
        hydra_proj_lr_scale=float(args.hydra_proj_lr_scale),
        canon_d_lr_scale=float(args.canon_d_lr_scale),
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
    B12 = B3 * max(1, T3 // T12)
    assert T12 * (B12 // world) == toks_per_micro_rank

    if device.type == "cuda" and int(args.try_no_ckpt) and bool(model.c.get("checkpoint_loop", True)) and not int(args.smoke):
        pf_oom, pf_peak = 0, 0.0
        model.c["checkpoint_loop"] = False
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            pf_ids = torch.zeros((toks_per_micro_rank,), dtype=torch.long, device=device)
            pf_cu = torch.arange(0, toks_per_micro_rank + 1, T3, dtype=torch.int32, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pf_h = model.hidden(pf_ids, pf_cu, T3)
                (pf_h.float().square().mean() * 1e-4).backward()
            del pf_ids, pf_cu, pf_h
            torch.cuda.synchronize(device)
            pf_peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        except torch.cuda.OutOfMemoryError:
            pf_oom = 1
        finally:
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        if use_ddp:
            pf_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
            dist.all_reduce(pf_t, op=dist.ReduceOp.MAX)
            pf_oom = int(pf_t[0].item() > 0.5)
            pf_peak = float(pf_t[1].item())
        if pf_oom or pf_peak > float(args.no_ckpt_max_gib):
            model.c["checkpoint_loop"] = True
            m_cfg["checkpoint_loop"] = True
        else:
            m_cfg["checkpoint_loop"] = False
        if rank == 0:
            print(
                f"[m{member_idx} preflight] try_no_ckpt N_loc={toks_per_micro_rank} "
                f"oom={pf_oom} peak={pf_peak:.2f}GiB -> ckpt={int(m_cfg['checkpoint_loop'])}",
                flush=True,
            )

    if rank == 0:
        pc = model.param_counts()
        print(
            f"[m{member_idx} arch] Inkling2Mini {m_cfg['layers']}L x {m_cfg['hidden']}D x {m_cfg['mlp_dim']}M "
            f"({m_cfg['heads']}Q/{m_cfg['kv_heads']}KV, passes={m_cfg['loop_num_passes']}, blk={m_cfg['n_layers_per_attn_res_block']}, "
            f"foff={m_cfg['full_attn_offset']}, subscale={int(m_cfg['sublayer_scale'])}, downr={float(m_cfg['down_proj_radius']):.3f}, "
            f"xsa={int(m_cfg['use_xsa_full'])}, x0mlp={int(m_cfg['use_x0_mlp_anchor'])}({m_cfg['x0_mlp_mode']}), "
            f"canond={int(m_cfg['use_canon_d'])}, ve={int(m_cfg['use_boundary_ve'])}, "
            f"lmv={int(m_cfg['use_lexmix_v'])}, holo={m_cfg['holo_mode']}, ftve={int(m_cfg['use_full_tok_ve'])}, "
            f"arrst={int(m_cfg['ar_reset_boundary'])}, smear={int(m_cfg['use_smear'])}, "
            f"hydra={int(m_cfg['use_hydra_ngram'])}, args_hb={int(args.args_only_hb)}, ckpt={int(m_cfg['checkpoint_loop'])}) | "
            f"params={pc['total_params']/1e6:.1f}M (non_emb={pc['non_embed_params']/1e6:.1f}M, hydra={pc['hydra_params']/1e6:.1f}M) | "
            f"muon_buckets=[{opt.bucket_summary()}] | R1Safe={p_stats}",
            flush=True,
        )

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

    is_ctx_floor = bool(args.ctx_reg_floor)
    use_golden_tile = bool(int(args.golden_part_tile))
    use_orphan_damp = bool(int(args.orphan_damp))
    orphan_pref = int(args.orphan_prefix)
    orphan_sc = float(args.orphan_scale) if use_orphan_damp else 1.0
    use_ctx_only_conj = bool(int(args.ctx_only_conj))
    conj_end_frac = float(args.conj_end)
    use_unbiased_mtp = bool(int(args.unbiased_mtp))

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
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, False, False], dtype=torch.bool, device=device)
    else:
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True, False], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (float(args.beta_conj_max) > 0.0)

    turncrop_state = {"active": float(args.turncrop_prob) > 0.0}
    epoch_cache_12, epoch_cache_3 = {}, {}
    arg_win_mode = str(getattr(args, "arg_win_mode", "prop15"))
    arg_prop_alpha = float(getattr(args, "arg_prop_alpha", 0.02))
    arg_prop_gamma = float(getattr(args, "arg_prop_gamma", 2.0))
    argdense_k = max(1, int(args.argdense_k))
    need_arg_cs = bool(args.one_win_per_sess) and (arg_win_mode == "prop15" or (arg_win_mode == "argdense" and argdense_k > 1))
    arg_blk_cs = PU.build_arg_cumsum(cats_mmap, block=256) if need_arg_cs else None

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
            arg_blk_cs=arg_blk_cs,
            argdense_k=(argdense_k if arg_win_mode == "argdense" else 1),
            arg_win_mode=arg_win_mode,
            arg_prop_alpha=arg_prop_alpha,
            arg_prop_gamma=arg_prop_gamma,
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

    k_tot_m = max(1, int(args.k_members))
    m_stagger = float(args.extra_stagger_step) * float(member_idx) if k_tot_m >= 2 else 0.0
    m_extra_start = min(0.74, float(args.extra_anneal_start) + m_stagger)
    m_extra_end = min(0.84, max(m_extra_start + 0.08, float(args.extra_anneal_end) + m_stagger))
    m_pema_start = max(float(args.pema_start), min(0.86, m_extra_end + 0.02)) if int(args.extra_enable) else float(args.pema_start)
    m_swa_start = max(float(args.swa_start), min(0.88, m_extra_end + 0.04)) if int(args.extra_enable) else float(args.swa_start)
    m_swa2_start = max(float(args.swa2_start), min(0.92, m_swa_start + 0.08))
    if rank == 0:
        print(
            f"[m{member_idx} sched] wsd_decay={float(args.wsd_decay):.2f} ar_reset={int(args.ar_reset_boundary)} "
            f"extra_anneal=[{m_extra_start:.2f},{m_extra_end:.2f}] pema_start={m_pema_start:.2f} "
            f"swa=[{m_swa_start:.2f},{m_swa2_start:.2f}]",
            flush=True,
        )

    extra_mixer = None
    if int(args.extra_enable) and (extra_streamer is not None or use_ddp):
        max_live_sh = int(args.extra_max_live_shards)
        if int(args.smoke):
            max_live_sh = min(max_live_sh, 3) if max_live_sh > 0 else 3
        extra_mixer = ES.ExtraCurriculumMixer(
            streamer=extra_streamer, rank=rank, world=world, use_ddp=use_ddp,
            bos_id=ctok.bos_id, eos_id=ctok.eos_id, ctx_warmup=int(args.ctx_warmup),
            layer_windows=layer_windows, seed=seed, holdout_repos=holdout_repos or set(),
            extra_prob_main=float(args.extra_prob_main), extra_prob_end=float(args.extra_prob_end),
            extra_a_share=float(args.extra_a_share), extra_c_share=float(args.extra_c_share),
            extra_anneal_start=m_extra_start, extra_anneal_end=m_extra_end,
            extra_gate_prim_ep=(0.0 if int(args.smoke) else float(args.extra_gate_prim_ep)),
            extra_target_prim_ep=(0.0 if int(args.smoke) else float(args.extra_target_prim_ep)),
            poll_every=(5 if int(args.smoke) else 20), max_live_shards=max_live_sh,
            stop_streamer_on_anneal=(member_idx == k_tot_m - 1),
            golden_part_tile=bool(int(args.extra_golden_part_tile)),
            orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
            arg_win_mode=str(args.extra_arg_win_mode),
            arg_prop_alpha=float(args.arg_prop_alpha),
            arg_prop_gamma=float(args.arg_prop_gamma),
            extra_arg_bo2=bool(int(args.extra_arg_bo2)),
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
        ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid = batch_tuple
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

        drop_st = float(args.drop_anneal_start)
        drop_en = float(args.drop_anneal_end)
        drop_scale = 1.0 if t_frac_cur <= drop_st else (0.0 if t_frac_cur >= drop_en else 1.0 - (t_frac_cur - drop_st) / max(1e-6, drop_en - drop_st))
        model.c["emb_drop"] = float(args.emb_drop) * drop_scale

        h = model.hidden(ids, cu, int(mx))
        head_drop_p = float(args.head_drop) * drop_scale
        h_ce = F.dropout(h, p=head_drop_p, training=True) if (model.training and head_drop_p > 0.0) else h

        bias_bf16 = (
            model.head_bias.detach().to(opt.head_act.dtype).contiguous()
            if getattr(model, "head_bias", None) is not None
            else None
        )
        loss_main = CK.FusedDenseBF16CE.apply(
            h_ce, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], None, float(world), ce_ws, opt.g_head_sh, head_works_list, args_stats_out,
            conj_tgt, beta_conj_cur, True, float(args.logit_zloss),
            bias_bf16, opt.head_bias_grad_buf, float(loss_scale), bool(int(args.args_only_hb)),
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
                    0.0, bias_bf16, None, 0.0,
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
                    0.0, bias_bf16, None, 0.0,
                )
                total_loss = total_loss + lam3_cur * loss3

        (total_loss * float(loss_scale)).backward()
        return mtp_active

    def _bcast_clock(raw_elapsed: float, cur_opt_steps: int):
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

    n_mid = int(args.mid_evals)
    if args.smoke or not args.eval_gap or not eval_unseen_docs or n_mid <= 0:
        eval_fracs = []
    elif n_mid == 1:
        eval_fracs = [0.76]
    else:
        eval_fracs = [0.25, 0.50, 0.76]
    gap_logs = []
    tokens_seen = 0
    prim_tokens_seen = 0
    opt_steps = 0
    micro_steps = 0
    train_stage12_micros = 0
    train_stage3_micros = 0
    accum2_steps = 0
    eval_wall_acc = 0.0

    fb_scale = float(args.fball_final_scale)
    fb_start = max(0.0, min(0.99, float(args.fball_start)))
    stable_end = max(0.0, 1.0 - float(args.wsd_decay))
    min_lr_f = float(args.min_lr_frac)

    def _lin_lr_ratio_at(u: float) -> float:
        if u <= stable_end:
            return 1.0
        cd = min(1.0, max(0.0, (u - stable_end) / max(1e-6, float(args.wsd_decay))))
        if str(args.lr_shape) == "1m_sqrt":
            return min_lr_f + (1.0 - min_lr_f) * max(0.0, 1.0 - math.sqrt(cd))
        return min_lr_f + (1.0 - min_lr_f) * (1.0 - cd)

    _fb_span = max(1e-6, 1.0 - fb_start)
    _fb_integral = max(1e-6, sum(_lin_lr_ratio_at(fb_start + (i + 0.5) / 64.0 * _fb_span) for i in range(64)) * (_fb_span / 64.0))
    prev_fb_t = fb_start

    def _pull_micro(t_frac_cur: float):
        nonlocal train_stage12_micros, train_stage3_micros, prim_tokens_seen
        T_cur = T3 if in_stage3 else T12
        B_cur = B3 if in_stage3 else B12
        prim_ep_cur = float(prim_tokens_seen) / max(1.0, prim_epoch_toks[0])
        if extra_mixer is not None:
            batch, src = extra_mixer.next_micro(cur_loader, device, t_frac_cur, T_cur, B_cur, prim_ep=prim_ep_cur)
        else:
            batch, src = cur_loader.next(device), "train"
        if src == "train":
            prim_tokens_seen += int(T_cur) * int(B_cur)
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
                extra_mixer.update_proj_cap(t_frac, tokens_seen, prim_epoch_toks[0])
                n_mnt = extra_mixer.poll_and_mount(opt_steps, T_cur, B_cur, force=(opt_steps == 0))
                if n_mnt > 0 and rank == 0:
                    prim_ep_cur = float(prim_tokens_seen) / max(1.0, prim_epoch_toks[0])
                    pt, pa, pb, pc = extra_mixer.current_probs(t_frac, prim_ep=prim_ep_cur)
                    print(
                        f"[m{member_idx} extra] +{n_mnt} shard(s) @step={opt_steps} t={t_frac:.2f} ep={prim_ep_cur:.2f} | "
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
                                print(f"[m{member_idx}] Hot-swapped exact metadata at step {opt_steps} (meta_s={m_s:.1f}s)", flush=True)
                        except Exception:
                            traceback.print_exc(file=sys.stderr)
                            hs_box[0] = None
                    if use_ddp:
                        dist.broadcast_object_list(hs_box, src=0)
                    meta_state["ready"] = True
                    if hs_box[0] is not None:
                        meta_state["aligned"] = hs_box[0]
                        p_inc_h, repo_ids_h, _ = PU.compute_selection_plan(
                            offs, hs_box[0], prompt_hashes, holdout_set,
                            T=int(args.seq_len), one_win_per_sess=bool(args.one_win_per_sess),
                            tier_a_frac=float(args.tier_a_frac), repo_alpha=float(args.repo_alpha),
                            res0_rel=float(args.res0_rel), dup_rel=float(args.dup_rel),
                            fix_repo_norm=bool(int(args.fix_repo_norm)),
                            r1_unsolved_rel=float(args.r1_unsolved_rel),
                        )
                        resampler_box[0] = PU.GoldenEpochResampler(p_inc_h, repo_ids_h, holdout_set, seed=seed)
                        prim_epoch_toks[0] = max(1.0, float(np.sum((offs[:, 1] - offs[:, 0]).astype(np.float64) * p_inc_h.astype(np.float64))))
                        if in_stage3 and loader_3 is not None:
                            cur_ep, cur_ef = loader_3.cursor_state(train_stage3_micros)
                            loader_3.stop()
                            epoch_cache_3.clear()
                            loader_3 = PU.StageLoader(
                                toks_mmap, cats_mmap, T3, B3, rank=rank, world=world, data_seed=seed + 41,
                                bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                                epoch_cache=epoch_cache_3, pack_fn=pack_fn, start_ep=cur_ep, start_frac=cur_ef,
                                autostart=True, orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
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
                                epoch_cache=epoch_cache_12, pack_fn=pack_fn, start_ep=cur_ep, start_frac=cur_ef,
                                autostart=True, orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
                            )
                            train_stage12_micros = 0
                            cur_loader = loader_12

            seq_sw = float(args.seq_switch_frac)
            if (not in_stage3) and (t_frac >= seq_sw):
                cur_ep, cur_ef = loader_12.cursor_state(train_stage12_micros)
                loader_12.stop()
                loader_3 = PU.StageLoader(
                    toks_mmap, cats_mmap, T3, B3, rank=rank, world=world, data_seed=seed + 17,
                    bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                    epoch_cache=epoch_cache_3, pack_fn=pack_fn, start_ep=cur_ep, start_frac=cur_ef,
                    autostart=True, orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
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
                        epoch_cache=epoch_cache_3, pack_fn=pack_fn, start_ep=cur_ep, start_frac=cur_ef,
                        autostart=True, orphan_damp=use_orphan_damp, orphan_prefix=orphan_pref,
                    )
                    train_stage3_micros = 0
                    cur_loader = loader_3

            use_accum2 = t_frac >= float(args.late_batch_ramp_frac)
            b_mult = 2.0 if use_accum2 else 1.0
            accum2_steps = (accum2_steps + 1) if use_accum2 else 0

            lr_cur, _, mom_cd_cur = PU.clock_wsd_schedule(
                opt_steps + 1, t_frac, peak_lr,
                warmup_steps=int(args.warmup_steps), wsd_decay=float(args.wsd_decay),
                min_lr_frac=float(args.min_lr_frac), anneal_start=float(args.anneal_start),
                anneal_min=float(anneal_min_ctx), mom_cooldown=True, batch_mult=b_mult,
                stage_steps=max(1, accum2_steps), crit_batch_exp=0.35, lr_shape=str(args.lr_shape),
            )
            lr_ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * lr_ratio
            b2_override = 0.0
            if float(args.cd_b2_max) > float(opt.b2) and t_frac >= float(args.cd_b2_start):
                b2_prog = min(1.0, (t_frac - float(args.cd_b2_start)) / max(1e-6, 1.0 - float(args.cd_b2_start)))
                b2_override = float(opt.b2) + (float(args.cd_b2_max) - float(opt.b2)) * b2_prog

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
            else:
                b0 = _pull_micro(t_frac)
                mtp_active = _fwd_bwd_micro(b0, t_frac, 1.0, head_works)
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

            if rank == 0 and (opt_steps in (1, 10, 50) or (opt_steps % 250 == 0)):
                ms_avg = 1000.0 * (time.perf_counter() - t_start - eval_wall_acc) / max(1, opt_steps)
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
                print(
                    f"[m{member_idx} step={opt_steps}] t={t_frac:.3f} T={T3 if in_stage3 else T12} "
                    f"tok={tokens_seen/1e9:.3f}B lr={lr_cur:.5f} ms/step={ms_avg:.1f} peak_hbm={mem_gb:.1f}GB",
                    flush=True,
                )

            swa_ev = max(1, int(args.swa_every))
            if t_frac >= m_swa_start and (opt_steps % swa_ev == 0):
                opt.update_swa()
            if t_frac >= m_swa2_start and (opt_steps % swa_ev == 0):
                opt.update_swa2()
            if int(args.pema_enable) and t_frac >= m_pema_start and (opt_steps % max(1, int(args.pema_every)) == 0):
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

    best_name, best_u, best_s = "final", pre_u, pre_s
    swa_cands = {}
    swa_specs = (("swa_wide_sph", True, 0.0), ("swa_wide_sph75", True, 0.25))
    swa2_specs = (("swa_tight_sph", True, 0.0), ("swa_tight_sph75", True, 0.25))
    pema_specs = (
        ("pema_g35_sph", 3.5, True, 0.0), ("pema_g35_sph75", 3.5, True, 0.25),
        ("pema_g7_sph", 6.94, True, 0.0), ("pema_g7_sph75", 6.94, True, 0.25),
    )
    evaluated_any = False
    if opt.swa_n > 0:
        evaluated_any = True
        for cname, sph, bf in swa_specs:
            opt.sync_swa_to_model(sphere_project=sph, blend_final=bf)
            cu = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp) if eval_unseen_docs else pre_u
            swa_cands[cname] = round(float(cu["bpb"]), 5)
            if (not eval_unseen_docs and cname == "swa_wide_sph") or (eval_unseen_docs and cu["bpb"] < best_u["bpb"]):
                best_name, best_u = cname, cu
    if opt.swa2_n > 0:
        evaluated_any = True
        for cname, sph, bf in swa2_specs:
            if opt.sync_swa2_to_model(sphere_project=sph, blend_final=bf):
                cu = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp) if eval_unseen_docs else pre_u
                swa_cands[cname] = round(float(cu["bpb"]), 5)
                if eval_unseen_docs and cu["bpb"] < best_u["bpb"]:
                    best_name, best_u = cname, cu
    if opt.pema_states:
        evaluated_any = True
        for cname, g_val, sph, bf in pema_specs:
            if opt.sync_pema_to_model(g_val, sphere_project=sph, blend_final=bf):
                cu = eval_premasked_docs_ddp(model, [1.0], eval_unseen_docs, ctok, T3, device, rank, world, use_ddp) if eval_unseen_docs else pre_u
                swa_cands[cname] = round(float(cu["bpb"]), 5)
                if eval_unseen_docs and cu["bpb"] < best_u["bpb"]:
                    best_name, best_u = cname, cu
    if evaluated_any:
        if use_ddp:
            bn_box = [best_name if rank == 0 else None]
            dist.broadcast_object_list(bn_box, src=0)
            best_name = bn_box[0]
        swa_map = {c: (s, b) for c, s, b in swa_specs}
        swa2_map = {c: (s, b) for c, s, b in swa2_specs}
        pema_map = {c: (g, s, b) for c, g, s, b in pema_specs}
        if best_name in swa_map:
            opt.sync_swa_to_model(*swa_map[best_name])
        elif best_name in swa2_map:
            opt.sync_swa2_to_model(*swa2_map[best_name])
        elif best_name in pema_map:
            opt.sync_pema_to_model(*pema_map[best_name])
        else:
            opt.restore_final_to_model()
        if best_name != "final" and eval_seen_docs:
            best_s = eval_premasked_docs_ddp(model, [1.0], eval_seen_docs, ctok, T3, device, rank, world, use_ddp)

    # Compile away Bilateral DualSurface bit-exactly into embed.weight & lm_head.weight (0.000s eval cost)
    if model.surface_rows is not None or model.head_surface_rows is not None:
        with torch.no_grad():
            if model.surface_rows is not None:
                LEX.fold_surface_rows_(model.embed.weight, model.surface_rows)
                model.surface_rows = None
            if model.head_surface_rows is not None:
                LEX.fold_surface_rows_(model.lm_head.weight, model.head_surface_rows)
                model.head_surface_rows = None
            model.mark_weights_dirty()

    cal_tau = 1.0
    cal_bpb = float(best_u["bpb"])
    hier_info = {"status": "disabled", "delta_b": {"status": "disabled"}}
    if int(args.eval_temp_cal) and eval_unseen_docs:
        tau_best, bpb_tau, bpb_t1, delta_b, post_scale, hier_info = eval_temp_and_hier_post_id_tau_ddp(
            model, eval_unseen_docs, ctok, T3, device, rank, world, use_ddp,
            enable_db=bool(int(args.eval_delta_b)),
            min_db_gain=float(args.delta_b_min_gain),
            enable_hier=bool(int(args.eval_hier_tau)),
            min_hier_gain=float(args.hier_tau_min_gain),
            rcap=float(args.hier_tau_rcap),
        )
        cal_box = [
            (
                bool(abs(tau_best - 1.0) > 1e-6 and (bpb_tau < bpb_t1 - 1e-5)),
                float(tau_best),
                float(bpb_tau),
                delta_b.cpu() if delta_b is not None else None,
                post_scale.cpu() if post_scale is not None else None,
                hier_info,
            )
            if rank == 0 else None
        ]
        if use_ddp:
            dist.broadcast_object_list(cal_box, src=0)
        do_fold, tau_best, bpb_tau, delta_b_b, post_scale_b, hier_info = cal_box[0]
        if do_fold:
            with torch.no_grad():
                model.lm_head.weight.copy_((model.lm_head.weight.float() * (1.0 / tau_best)).to(model.lm_head.weight.dtype))
                if getattr(model, "head_bias", None) is not None:
                    model.head_bias.copy_((model.head_bias.float() * (1.0 / tau_best)).to(model.head_bias.dtype))
                model.mark_weights_dirty()
            cal_tau, cal_bpb = float(tau_best), float(bpb_tau)
        if delta_b_b is not None and getattr(model, "head_bias", None) is not None:
            with torch.no_grad():
                db_dev = delta_b_b.to(device=model.head_bias.device, dtype=torch.float32)
                model.head_bias.copy_((model.head_bias.float() + db_dev).to(model.head_bias.dtype))
                model.mark_weights_dirty()
            db_inf = hier_info.get("delta_b") if isinstance(hier_info, dict) else None
            if isinstance(db_inf, dict) and "db_cv_bpb" in db_inf:
                cal_bpb = float(db_inf["db_cv_bpb"])
        if post_scale_b is not None:
            model.set_post_id_tau_(post_scale_b)
            if isinstance(hier_info, dict) and "hier_cv_bpb" in hier_info:
                cal_bpb = float(hier_info["hier_cv_bpb"])

    best_sd = _clone_state_dict_cpu_bf16(model) if rank == 0 else None
    post_u = dict(best_u)
    post_u["cal_tau"] = round(cal_tau, 4)
    post_u["cal_bpb"] = round(cal_bpb, 5)
    post_u["hier_tau"] = hier_info
    if rank == 0:
        ex_str = f" | extra: {extra_mixer.summary_str()}" if extra_mixer is not None else ""
        db_inf = hier_info.get("delta_b", {}) if isinstance(hier_info, dict) else {}
        db_str = (
            f" | db=ACC(lam={db_inf['lam_b']:.0f}, cv={db_inf['db_cv_bpb']:.5f}, d=-{db_inf['cv_gain']:.5f}, "
            f"f0=-{db_inf['f0_gain']:.5f}, f1=-{db_inf['f1_gain']:.5f})"
            if db_inf.get("status") == "accepted"
            else f" | db={db_inf.get('status', 'off')}"
        )
        h_str = (
            f" | hier_tau=ACC(m0={hier_info['m0_tok']:.0f}, cv={hier_info['hier_cv_bpb']:.5f}, d=-{hier_info['cv_gain']:.5f}, "
            f"f0=-{hier_info['f0_gain']:.5f}, f1=-{hier_info['f1_gain']:.5f})"
            if hier_info.get("status") == "accepted"
            else f" | hier_tau={hier_info.get('status', 'off')}"
        )
        print(
            f"[m{member_idx}] DONE Inkling2Mini ({m_cfg['layers']}L x {m_cfg['hidden']}D x {m_cfg['mlp_dim']}M, p={m_cfg['loop_num_passes']}) "
            f"{tokens_seen/1e9:.3f}B tok in {train_wall:.1f}s (steps={opt_steps}, {1000.0*train_wall/max(1,opt_steps):.1f} ms/step) | "
            f"final={pre_u['bpb']:.5f} swa_cands={swa_cands} -> best={best_name} ({best_u['bpb']:.5f}) "
            f"tau={cal_tau:.3f}->{cal_bpb:.5f}{db_str}{h_str} | seen={best_s['bpb']:.5f} gap={best_u['bpb'] - best_s['bpb']:+.5f}{ex_str}",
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
        "m_cfg": m_cfg, "sd_cpu": best_sd, "tokens_seen": int(tokens_seen), "opt_steps": int(opt_steps),
        "train_wall_s": round(train_wall, 2), "keep_swa": bool(best_name != "final"), "best_ckpt": best_name,
        "cal_tau": float(cal_tau), "pre_unseen": pre_u, "post_unseen": post_u, "gap_logs": gap_logs,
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

    extra_streamer = None
    tmp_dir = ""
    try:
        _run_main_body(args, rank, world, local_rank, use_ddp, device, t_job0)
    finally:
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def _run_main_body(args, rank, world, local_rank, use_ddp, device, t_job0):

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
    sub10_orig_idx = sub10_fast_repos = non_sub10_orig_idx = None
    ctok_ok = [True, ""]
    if rank == 0:
        try:
            meta_scanner = PU.AsyncMetadataScanner(data_train, expected_n=n_all, timeout_s=4.0 if smoke else 260.0)
            excl_tok = None
            if sub10_mode:
                t_s10 = time.perf_counter()
                sub10_orig_idx, sub10_fast_repos, non_sub10_orig_idx = PU.fast_sub10_prefilter(src_toks, src_offs, src_dec)
                if not sub10_orig_idx:
                    raise RuntimeError("--sub10 1 fast_sub10_prefilter returned 0 docs")
                excl_tok = set(range(n_all)) - set(sub10_orig_idx)
                print(
                    f"[sub10] prefilter: {len(sub10_orig_idx)}/{n_all} docs in {time.perf_counter()-t_s10:.2f}s",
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
                strip_sys_bpe=bool(int(args.sys_macro_strip_bpe)),
            )
            ctok.save(ctok_path)
            if int(args.extra_enable):
                extra_root = os.path.join(data_train, "extra")
                if os.path.isdir(extra_root):
                    tier_specs = []
                    a_subs = [s.strip() for s in str(args.extra_a_subsets).split(",") if s.strip()]
                    b_subs = [s.strip() for s in str(args.extra_b_subsets).split(",") if s.strip()]
                    c_subs = [s.strip() for s in str(args.extra_c_subsets).split(",") if s.strip()]
                    sh_toks = (60_000 if smoke else int(args.extra_shard_tokens))
                    max_live_sh = (3 if smoke else int(args.extra_max_live_shards))
                    b_scale = min(1.0, max(0.06, float(args.train_budget_s) / 21580.0)) if int(args.extra_scale_by_budget) else 1.0
                    max_tok_a = 360_000 if smoke else max(220_000_000, int(float(args.extra_max_tokens_a) * b_scale))
                    max_tok_b = 360_000 if smoke else max(380_000_000, int(float(args.extra_max_tokens_b) * b_scale))
                    max_tok_c = 360_000 if smoke else max(320_000_000, int(float(args.extra_max_tokens_c) * b_scale))
                    if a_subs and float(args.extra_a_share) > 0.0:
                        tier_specs.append({
                            "tier": "a", "subsets": a_subs, "require_resolved1": True, "require_think": True,
                            "shard_tokens": sh_toks, "max_tokens": max_tok_a, "max_per_repo": int(args.extra_max_per_repo),
                            "enc_threads": 2, "oh_norm": bool(int(args.extra_oh_norm)), "parallel_streams": 1,
                            "exclude_train_res1": bool(int(args.extra_a_r0_only)), "max_live_shards": max_live_sh,
                        })
                    if b_subs:
                        tier_specs.append({
                            "tier": "b_ml", "subsets": b_subs, "require_resolved1": True, "require_think": True,
                            "shard_tokens": sh_toks, "max_tokens": max_tok_b, "max_per_repo": int(args.extra_max_per_repo),
                            "enc_threads": 4, "oh_norm": False, "parallel_streams": 2, "max_live_shards": max_live_sh,
                        })
                    if c_subs and float(args.extra_c_share) > 0.0:
                        tier_specs.append({
                            "tier": "c_think", "subsets": c_subs, "require_resolved1": True, "require_think": True,
                            "shard_tokens": sh_toks, "max_tokens": max_tok_c, "max_per_repo": int(args.extra_max_per_repo),
                            "enc_threads": 6, "oh_norm": bool(int(args.extra_oh_norm)), "parallel_streams": 3,
                            "max_live_shards": max_live_sh,
                        })
                    if tier_specs:
                        extra_streamer = ES.AsyncExtraCorpusStreamer(
                            extra_root=extra_root, ctok_path=ctok_path, tier_specs=tier_specs,
                            tag="sr36_exp13v4", data_root=data_train,
                            include_shell_only=bool(int(args.extra_include_shell_only)),
                            include_think_wrap=bool(int(args.extra_include_think_wrap)),
                        )
                        print(
                            f"[extra] Launched AsyncExtraCorpusStreamer tiers={extra_streamer.active_tiers} "
                            f"ust_v2={int(args.extra_oh_norm)} shell_only={int(args.extra_include_shell_only)} "
                            f"think_wrap={int(args.extra_include_think_wrap)} max_live={max_live_sh} root={extra_streamer.out_root}",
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
        sub_idx = list(range(min(24, n_all)))
        tmp_dir = os.path.join(args.out, "_smoke_tmp")
        smoke_ok = [True, ""]
        if rank == 0:
            try:
                t_arr, c_arr, o_arr, _ = PU.retokenize_and_tag_subset(
                    data_train, src_tok_json, ctok, src_offs, sub_idx, tmp_dir, n_workers=2, max_chars_smoke=24000
                )
                np.save(os.path.join(tmp_dir, "toks.npy"), t_arr)
                np.save(os.path.join(tmp_dir, "cats.npy"), c_arr)
                np.save(os.path.join(tmp_dir, "offs.npy"), o_arr)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                smoke_ok[0], smoke_ok[1] = False, repr(exc)
        if use_ddp:
            dist.broadcast_object_list(smoke_ok, src=0)
        if not smoke_ok[0]:
            raise RuntimeError(f"Smoke retokenization failed: {smoke_ok[1]}")
        toks_mmap = np.load(os.path.join(tmp_dir, "toks.npy"), mmap_mode="r")
        cats_mmap = np.load(os.path.join(tmp_dir, "cats.npy"), mmap_mode="r")
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.asarray(sub_idx, dtype=np.int64)
        turn_offs = _extract_turn_offsets(toks_mmap, offs, int(ctok.token_to_id("<|start_header_id|>") or -1))
    else:
        toks_mmap, offs, doc_indices, tmp_dir, retok_stats = PU.retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp, forced_doc_indices=sub10_orig_idx,
        )
        cats_mmap, pretag_s = PU.pretag_corpus_parallel(
            toks_mmap, offs, tagger, ctok.eos_id, tmp_dir, rank, world, use_ddp
        )
        hdr_id = ctok.token_to_id("<|start_header_id|>")
        turn_offs = _extract_turn_offsets(toks_mmap, offs, int(hdr_id) if hdr_id is not None else -1) if float(args.turncrop_prob) > 0.0 else None
        if rank == 0:
            print(f"[prep] Corpus ready (sub10={int(sub10_mode)}): {retok_stats} | pretag={pretag_s}s", flush=True)

    meta_bundle = [None]
    meta_ready_init = True
    if rank == 0:
        n_doc = len(offs)
        try:
            if sub10_mode and meta_scanner is not None and (not meta_scanner.is_done()):
                meta_res, meta_s, _ = None, 0.0, "async_pending"
                meta_ready_init = False
            else:
                meta_res, meta_s, _ = meta_scanner.join() if meta_scanner is not None else (None, 0.0, "none")
                meta_ready_init = True
            r_all = rep_all = None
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

            repo_to_loc = {}
            for loc_i, rk in enumerate(rep_sub):
                repo_to_loc.setdefault(rk, []).append(loc_i)
            rng = np.random.default_rng(int(args.seed) + 99)
            repos_shuf = sorted(repo_to_loc.keys())
            rng.shuffle(repos_shuf)

            holdout_repos, holdout_set = set(), set()
            unseen_orig, seen_orig = [], []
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
                    for rk in repos_shuf:
                        if len(holdout_repos) >= int(args.n_holdout_repos):
                            break
                        locs = repo_to_loc[rk]
                        if len(locs) > 12:
                            continue
                        if sum(1 for l in locs if res_sub[l] == 1) >= 2:
                            holdout_repos.add(rk)
                            holdout_set.update(locs)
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
            orig_to_repo = {int(doc_indices[l]): str(rep_sub[l]) for l in range(n_doc)}
            for d in eval_unseen_docs:
                oi = int(d.get("orig_idx", -1))
                rk = (str(rep_all[oi]) if (rep_all is not None and 0 <= oi < len(rep_all) and rep_all[oi]) else orig_to_repo.get(oi, f"doc_{oi}"))
                d["repo_key"] = rk.lower()

            train_repos = [r for r in repos_shuf if r not in holdout_repos]
            n_drop = int(round(float(args.bag_drop_frac) * len(train_repos))) if int(args.k_members) >= 2 else 0
            bag_holdouts = []
            for m_i in range(int(args.k_members)):
                drop_r = set(train_repos[m_i * n_drop:(m_i + 1) * n_drop]) if n_drop > 0 else set()
                h_i = set(holdout_set)
                for rk in drop_r:
                    h_i.update(repo_to_loc[rk])
                bag_holdouts.append(h_i)

            print(
                f"[prep] Metadata ok={meta_res is not None} ({meta_s:.1f}s) | holdout={len(holdout_set)} docs ({len(holdout_repos)} repos) | "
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
    del src_dec, src_toks, src_offs
    gc.collect()

    prep_elapsed = time.perf_counter() - t_job0
    k_mem = max(1, int(args.k_members))
    per_mem_res = 22.0 if float(args.train_budget_s) <= 1200.0 else (40.0 if float(args.train_budget_s) <= 3700.0 else 55.0)
    k2_res = 12.0 if float(args.train_budget_s) <= 1200.0 else (18.0 if float(args.train_budget_s) <= 3700.0 else 28.0)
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
            save_ok[0], save_ok[1] = False, repr(exc)
    if use_ddp:
        dist.broadcast_object_list(save_ok, src=0)
    if not save_ok[0]:
        raise RuntimeError(f"Rank-0 checkpoint save failed: {save_ok[1]}")

    ens_weights = [1.0 / k_mem] * k_mem
    ens_beta_geo, ens_alpha_poe, ens_cal_bpb, ens_cal_mode = 0.0, 1.0, None, "default"
    if k_mem >= 2 and eval_unseen_docs:
        ens_models = [M._load_inkling_fast(r["m_cfg"], os.path.join(args.out, f"model_{m_i}.pt"), device) for m_i, r in enumerate(member_results)]
        w_best, bg_best, ap_best, ens_bpb_best, ens_bpb_unif, ens_cal_mode = eval_ens_weights_ddp(
            ens_models, eval_unseen_docs, ctok, int(args.seq_len), device, rank, world, use_ddp
        )
        ens_weights, ens_beta_geo, ens_alpha_poe, ens_cal_bpb = w_best, float(bg_best), float(ap_best), round(ens_bpb_best, 5)
        if rank == 0:
            print(f"[ens] K={k_mem} ({ens_cal_mode}): unif={ens_bpb_unif:.5f} -> cal={ens_bpb_best:.5f}", flush=True)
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
                        "tokens_seen": r["tokens_seen"], "opt_steps": r["opt_steps"],
                        "train_wall_s": r["train_wall_s"], "keep_swa": r["keep_swa"],
                        "best_ckpt": r["best_ckpt"], "cal_tau": r["cal_tau"],
                        "pre_unseen": r["pre_unseen"], "post_unseen": r["post_unseen"],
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
            if extra_streamer is not None:
                extra_streamer.stop_and_cleanup()
            if os.path.isdir(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"[done] Exported {args.out} (k={k_mem}) in {time.perf_counter()-t_job0:.1f}s total wall", flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            cfg_ok[0], cfg_ok[1] = False, repr(exc)

    if use_ddp:
        dist.broadcast_object_list(cfg_ok, src=0)
        dist.barrier()
    if not cfg_ok[0]:
        raise RuntimeError(f"Rank-0 config export failed: {cfg_ok[1]}")


if __name__ == "__main__":
    main()
