import os
import time as _early_time

_T0_PROCESS = _early_time.perf_counter()

"""Group B (`sr-25`) Pure-Static Data-Efficiency + `18L x 1024D` 1-Pass `Inkling 2 Mini` + `DCT-II Split-Band FA3` + `UST-13` Trainer (`[B][60m]`):
- Trunk: `Inkling 2 Mini` (`18L x 1024D, inter=3072, 16Q/4KV hd=64, block=3, off=3 [L3,L9,L15], loop_num_passes=1, SublayerScale(2.0,0.5), indep_head=1`)
  + `BoundaryLexMixV` (`12` active layers, batch-hoisted `ve_cat` WGMMA GEMM) + saddle-free post-`embed_norm` `<eos>`-isolated `SmearGate`
- Kernels: Group D SM90 stack (`inkling_attn_fourier` + `inkling_split_band_attn` orthonormal DCT-II Split-Band FA3 `near=64, freqs=32`,
  `inkling_attnres`, `inkling_static_sconv`, `inkling_sconv`, `FusedDenseBF16CE` 396-CTA SMEM CE + non-`<tool_args>` LS + async `lm_head` RS,
  `ShardedInklingMuonH` PolarExpress ZeRO-1) + WGMMA packed `QKVRS`/`MLP` + paired KV `static_sconv`
- Group B Data & Loss Stack:
  1. `IsoHomoCopy` `V=32,768` lossless BPE + cross-corpus `sys_body_macros=6` + `one_win_per_sess=1, golden_part_tile=0, argdense_k=3, ctx_warmup=1024`
  2. `UST-13` dynamic `extra/` discovery + 8-rank `RankExtraPool` (`4 MiB` PyArrow chunked gzip + single-member `stride` EOF-thinning + primary prompt dedup + `<tool_call>` `k >= 3` anti-loop mask + pass-gated `p_extra: [0.14,0.22]->0.38->[0.58,0.78]->0.0`)
  3. Bilateral `DualSurface` + frozen `Sqrt-Repo-Balanced ArgsOnly-LSE0` (`z_loss=0.0`) + `ls_nonargs=0.04` + `orphan_damp` + `HomoConj` + detached `TF-MTP-{2,3}` + `AdamC`
  4. Post-extra (`t >= 0.80`) Split-Half OOS `Sphere-SWA` & `PEMA` gate + 2-fold repo-disjoint CV `J8` MAP / `1/tau*` head calibration
"""

import tempfile as _early_tempfile

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
for _sub in ("tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_sub}", mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = f"{_jit_root}/tmp"
_early_tempfile.tempdir = os.environ["TMPDIR"]
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
import shutil
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist

try:
    torch._dynamo.config.cache_size_limit = max(256, int(torch._dynamo.config.cache_size_limit))
    torch._dynamo.config.accumulated_cache_size_limit = max(512, int(torch._dynamo.config.accumulated_cache_size_limit))
except Exception:
    pass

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
    # Unified `#1+#2` 1-Pass `Inkling 2 Mini` Trunk (`18L x 1024D, block=3, off=3, SublayerScale(2.0,0.5), indep_head=1`)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=6)
    ap.add_argument("--loop_end", type=int, default=18)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_blexmixv", type=int, default=1)
    ap.add_argument("--ve_gate_init_bias", type=float, default=-1.5)
    ap.add_argument("--use_canon_d", type=int, default=0)
    ap.add_argument("--head_bias_mode", choices=("none", "fixed_lse0", "learn_lse0"), default="fixed_lse0")
    ap.add_argument("--head_bias_alpha", type=float, default=1.0)
    ap.add_argument("--head_bias_temp", type=float, default=1.0)
    ap.add_argument("--head_bias_repo_sqrt", type=int, default=1)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--mlp_down_radius_scale", type=float, default=1.0)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=1)
    ap.add_argument("--use_holo_dual", type=int, default=0)
    ap.add_argument("--ar_reset_boundary", type=int, default=-1)
    ap.add_argument("--use_x0_mlp_anchor", type=int, default=1)
    ap.add_argument("--x0_mlp_init", type=float, default=0.08)
    # Schedule & Optimizer (`MuonH` + `linear` WSD `wsd_decay=0.78 -> stable_end=0.22` + schedule-coupled `AdamC`)
    ap.add_argument("--lr_mult", type=float, default=0.88)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.68)
    ap.add_argument("--swa_mid_start", type=float, default=0.80)
    ap.add_argument("--swa_late_start", type=float, default=0.88)
    ap.add_argument("--swa_every", type=int, default=4)
    ap.add_argument("--pema_start", type=float, default=0.80)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--pema_gammas", default="3.50,6.94")
    # Tokenizer & Selection (`sys_body_macros=6` + cross-corpus `extra/` scan)
    ap.add_argument("--fit_vocab", type=int, default=32768)
    ap.add_argument("--fit_docs", type=int, default=3600)
    ap.add_argument("--fit_slice_toks", type=int, default=4096)
    ap.add_argument("--fit_max_mb", type=float, default=64.0)
    ap.add_argument("--fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_body_macros", type=int, default=6)
    ap.add_argument("--retok_max_s", type=float, default=120.0)
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.10)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=0)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--argdense_mode", choices=("off", "bestk", "qmc_prop"), default="qmc_prop")
    ap.add_argument("--argdense_alpha", type=float, default=0.02)
    ap.add_argument("--argdense_gamma", type=float, default=2.0)
    ap.add_argument("--ctx_warmup", type=int, default=1024)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--work_match_block", type=int, default=64)
    # Category Weights + Context-Only `HomoConj` + Non-`<tool_args>` LS + Detached `TF-MTP-{2,3}`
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
    ap.add_argument("--ls_nonargs", type=float, default=0.04)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Group B Persistent `ExtraStream` (`UST-13` + `stride` EOF-thinning) + Pass-Gated Mix + `DualSurface`
    ap.add_argument("--extra_stream", type=int, default=1)
    ap.add_argument("--extra_p_max", type=float, default=-1.0)
    ap.add_argument("--extra_ramp_start", type=float, default=0.14)
    ap.add_argument("--extra_ramp_end", type=float, default=0.22)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.78)
    ap.add_argument("--extra_reservoir", type=int, default=768)
    ap.add_argument("--extra_stride_offset", type=int, default=0)
    ap.add_argument("--est_tok_per_s", type=float, default=475000.0)
    ap.add_argument("--use_pdlw", type=int, default=0)
    ap.add_argument("--pdlw_tc_scale", type=float, default=0.30)
    ap.add_argument("--pdlw_synth_near", type=float, default=0.72)
    ap.add_argument("--pdlw_synth_far", type=float, default=0.35)
    ap.add_argument("--use_res1_cooldown", type=int, default=1)
    ap.add_argument("--res1_cd_start", type=float, default=0.78)
    ap.add_argument("--cd_res0_rel", type=float, default=0.08)
    ap.add_argument("--cd_tier_a_frac", type=float, default=0.85)
    ap.add_argument("--agent_bos_ctrl", type=int, default=0)
    ap.add_argument("--n_ctrl_bos", type=int, default=0)
    ap.add_argument("--interior_sink_bos", type=int, default=0)
    ap.add_argument("--eval_sink_bos", type=int, default=0)
    ap.add_argument("--use_repocpe", type=int, default=0)
    ap.add_argument("--cpe_kappa_same", type=float, default=2.0)
    ap.add_argument("--cpe_alpha_same", type=float, default=0.50)
    ap.add_argument("--cpe_r0", type=int, default=3)
    ap.add_argument("--cpe_kappa_cross", type=float, default=24.0)
    ap.add_argument("--cpe_alpha_cross", type=float, default=0.30)
    ap.add_argument("--cpe_floor_copy", type=float, default=0.85)
    ap.add_argument("--cpe_floor_synth", type=float, default=0.25)
    ap.add_argument("--cpe_floor_ctx", type=float, default=0.10)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--surface_embed", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--surface_variant", type=int, default=0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop_off", type=float, default=0.82)
    ap.add_argument("--emb_wd", type=float, default=0.03)
    ap.add_argument("--adamc", type=int, default=1)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    # Holdout Probes (`0` mid-run evals by default) & `[B][60m] <= 3600s` Wall-Clock Controller
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    ap.add_argument("--holdout_docs", type=int, default=48)
    ap.add_argument("--seen_probe_docs", type=int, default=20)
    ap.add_argument("--eval_at_mtoks", default="")
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--ensemble_preset", choices=("single", "k2_2h30m", "k3_6h"), default="k2_2h30m")
    ap.add_argument("--ens_step", type=float, default=0.05)
    ap.add_argument("--target_train_wall", type=float, default=8520.0)
    ap.add_argument("--post_reserve_s", type=float, default=55.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def build_member_specs(args, eff_target_wall: float) -> list:
    preset = str(args.ensemble_preset)
    if preset != "single" and int(args.max_steps) == 0 and float(eff_target_wall) < 2400.0:
        preset = "single"
    tiny_smoke = (int(args.hidden) < 256 or int(args.seq_len) < 2048)
    x0_on = bool(args.use_x0_mlp_anchor)
    x0_init = float(args.x0_mlp_init)
    if preset == "single":
        l_n = int(args.layers)
        holo_on = bool(args.use_holo_dual)
        ar_rst = (not holo_on) if int(args.ar_reset_boundary) < 0 else bool(args.ar_reset_boundary)
        return [{
            "name": f"m0_{l_n}l{int(args.hidden)}",
            "ckpt": "model.pt",
            "frac": 1.0,
            "layers": l_n,
            "hidden": int(args.hidden),
            "inter": int(args.inter),
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "head_dim": int(args.head_dim),
            "d_rel": int(args.d_rel),
            "rel_extent": int(args.rel_extent),
            "fourier_rel_near": int(args.fourier_rel_near),
            "fourier_rel_freqs": int(args.fourier_rel_freqs),
            "sliding_window_size": int(args.sliding_window_size),
            "full_attn_every": int(args.full_attn_every),
            "full_attn_offset": int(args.full_attn_offset),
            "n_layers_per_attn_res_block": int(args.n_layers_per_attn_res_block),
            "loop_start": min(l_n, max(0, int(args.loop_start))),
            "loop_end": min(l_n, max(int(args.loop_start), int(args.loop_end))),
            "use_canon_d": bool(args.use_canon_d),
            "use_holo_dual": holo_on,
            "ar_reset_boundary": ar_rst,
            "use_x0_mlp_anchor": x0_on,
            "x0_mlp_init": x0_init,
            "lr_mult": float(args.lr_mult),
            "seed_off": 0,
            "stride_offset": int(args.extra_stride_offset),
            "start_ep": 0,
        }]
    if tiny_smoke:
        w0 = min(128, max(64, int(args.seq_len) // 4))
        w1 = min(256, max(64, int(args.seq_len) // 2))
        specs = [
            {
                "name": "m0_tiny_4l128_holodual",
                "ckpt": "member_0.pt",
                "frac": 0.54 if preset == "k2_2h30m" else 0.38,
                "layers": 4, "hidden": 128, "inter": 384, "heads": 4, "kv_heads": 2, "head_dim": 32,
                "d_rel": 32, "rel_extent": w0, "fourier_rel_near": min(32, w0 // 2), "fourier_rel_freqs": 8,
                "sliding_window_size": w0, "full_attn_every": 2, "full_attn_offset": 1,
                "n_layers_per_attn_res_block": 2, "loop_start": 2, "loop_end": 4,
                "use_canon_d": False, "use_holo_dual": True, "ar_reset_boundary": False,
                "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
                "lr_mult": float(args.lr_mult),
                "seed_off": 0, "stride_offset": 0, "start_ep": 0,
            },
            {
                "name": "m1_tiny_6l192_canond_blk3",
                "ckpt": "member_1.pt",
                "frac": 0.46 if preset == "k2_2h30m" else 0.33,
                "layers": 6, "hidden": 192, "inter": 512, "heads": 6, "kv_heads": 3, "head_dim": 32,
                "d_rel": 32, "rel_extent": w1, "fourier_rel_near": min(32, w1 // 2), "fourier_rel_freqs": 8,
                "sliding_window_size": w1, "full_attn_every": 3, "full_attn_offset": 2,
                "n_layers_per_attn_res_block": 3, "loop_start": 3, "loop_end": 6,
                "use_canon_d": True, "use_holo_dual": False, "ar_reset_boundary": True,
                "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
                "lr_mult": float(args.lr_mult),
                "seed_off": 101, "stride_offset": 1, "start_ep": 1,
            },
        ]
        if preset == "k3_6h":
            specs.append({
                "name": "m2_tiny_6l160_canond",
                "ckpt": "member_2.pt",
                "frac": 0.29,
                "layers": 6, "hidden": 160, "inter": 480, "heads": 5, "kv_heads": 1, "head_dim": 32,
                "d_rel": 32, "rel_extent": w1, "fourier_rel_near": min(32, w1 // 2), "fourier_rel_freqs": 8,
                "sliding_window_size": w1, "full_attn_every": 3, "full_attn_offset": 2,
                "n_layers_per_attn_res_block": 3, "loop_start": 3, "loop_end": 6,
                "use_canon_d": True, "use_holo_dual": False, "ar_reset_boundary": True,
                "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
                "lr_mult": float(args.lr_mult),
                "seed_off": 202, "stride_offset": 2, "start_ep": 2,
            })
        return specs
    if preset == "k2_2h30m":
        return [
            {
                "name": "m0_12l1536_holodual_noreset",
                "ckpt": "member_0.pt",
                "frac": 0.54,
                "layers": 12, "hidden": 1536, "inter": 4096, "heads": 24, "kv_heads": 8, "head_dim": 64,
                "d_rel": 32, "rel_extent": 1024, "fourier_rel_near": 64, "fourier_rel_freqs": 32,
                "sliding_window_size": 1024, "full_attn_every": 4, "full_attn_offset": 3,
                "n_layers_per_attn_res_block": 2, "loop_start": 4, "loop_end": 12,
                "use_canon_d": False, "use_holo_dual": True, "ar_reset_boundary": False,
                "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
                "lr_mult": float(args.lr_mult),
                "seed_off": 0, "stride_offset": int(args.extra_stride_offset), "start_ep": 0,
            },
            {
                "name": "m1_12l1280_canond_blk6_w2048",
                "ckpt": "member_1.pt",
                "frac": 0.46,
                "layers": 12, "hidden": 1280, "inter": 3840, "heads": 20, "kv_heads": 5, "head_dim": 64,
                "d_rel": 32, "rel_extent": 2048, "fourier_rel_near": 128, "fourier_rel_freqs": 32,
                "sliding_window_size": 2048, "full_attn_every": 6, "full_attn_offset": 5,
                "n_layers_per_attn_res_block": 6, "loop_start": 6, "loop_end": 12,
                "use_canon_d": True, "use_holo_dual": False, "ar_reset_boundary": True,
                "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
                "lr_mult": float(args.lr_mult),
                "seed_off": 101, "stride_offset": int(args.extra_stride_offset) + 1, "start_ep": 3,
            },
        ]
    return [
        {
            "name": "m0_12l1536_holodual_noreset",
            "ckpt": "member_0.pt",
            "frac": 0.38,
            "layers": 12, "hidden": 1536, "inter": 4096, "heads": 24, "kv_heads": 8, "head_dim": 64,
            "d_rel": 32, "rel_extent": 1024, "fourier_rel_near": 64, "fourier_rel_freqs": 32,
            "sliding_window_size": 1024, "full_attn_every": 4, "full_attn_offset": 3,
            "n_layers_per_attn_res_block": 2, "loop_start": 4, "loop_end": 12,
            "use_canon_d": False, "use_holo_dual": True, "ar_reset_boundary": False,
            "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
            "lr_mult": float(args.lr_mult),
            "seed_off": 0, "stride_offset": int(args.extra_stride_offset), "start_ep": 0,
        },
        {
            "name": "m1_12l1280_canond_blk6_w2048",
            "ckpt": "member_1.pt",
            "frac": 0.33,
            "layers": 12, "hidden": 1280, "inter": 3840, "heads": 20, "kv_heads": 5, "head_dim": 64,
            "d_rel": 32, "rel_extent": 2048, "fourier_rel_near": 128, "fourier_rel_freqs": 32,
            "sliding_window_size": 2048, "full_attn_every": 6, "full_attn_offset": 5,
            "n_layers_per_attn_res_block": 6, "loop_start": 6, "loop_end": 12,
            "use_canon_d": True, "use_holo_dual": False, "ar_reset_boundary": True,
            "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
            "lr_mult": float(args.lr_mult),
            "seed_off": 101, "stride_offset": int(args.extra_stride_offset) + 1, "start_ep": 3,
        },
        {
            "name": "m2_18l1024_canond_blk3_boundfull",
            "ckpt": "member_2.pt",
            "frac": 0.29,
            "layers": 18, "hidden": 1024, "inter": 3072, "heads": 16, "kv_heads": 4, "head_dim": 64,
            "d_rel": 32, "rel_extent": 1024, "fourier_rel_near": 64, "fourier_rel_freqs": 32,
            "sliding_window_size": 1024, "full_attn_every": 6, "full_attn_offset": 5,
            "n_layers_per_attn_res_block": 3, "loop_start": 6, "loop_end": 18,
            "use_canon_d": True, "use_holo_dual": False, "ar_reset_boundary": True,
            "use_x0_mlp_anchor": x0_on, "x0_mlp_init": x0_init,
            "lr_mult": float(args.lr_mult),
            "seed_off": 202, "stride_offset": int(args.extra_stride_offset) + 2, "start_ep": 6,
        },
    ]


def main():
    t_wall0 = _T0_PROCESS
    args = parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world > 1
    smoke_mode = (0 < args.max_steps <= 16 and args.seq_len < 8192)

    # Launch Rank-0 C++ Arrow/streaming metadata scan BEFORE `dist.init_process_group` to overlap with NCCL + compile
    train_cand = os.path.join(args.data, "train")
    if os.path.isfile(os.path.join(args.data, "tokens.bin")):
        train_dir = args.data
    elif os.path.isdir(train_cand):
        train_dir = train_cand
    else:
        train_dir = args.data
    data_root = os.path.dirname(train_dir) if os.path.basename(train_dir) == "train" else args.data
    src_tok_path = M.resolve_tokenizer_path(
        os.path.join(data_root, "tokenizer", "tokenizer.json"),
        os.path.join(data_root, "tokenizer.json"),
        os.path.join(args.data, "tokenizer"),
        train_dir,
    )
    has_prebuilt_tokens = (
        os.path.isfile(os.path.join(train_dir, "tokens.bin"))
        and os.path.isfile(os.path.join(train_dir, "offsets.npy"))
    )
    meta_scanner = None
    src_toks_pre = None
    src_offs_pre = None
    if rank == 0 and has_prebuilt_tokens:
        src_toks_pre, src_offs_pre = SF.load_source_tokens(train_dir, src_tok_path=src_tok_path)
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
        M.compile_blocks()
        OZ.compile_optim_helpers()

    env_budget = float(
        os.environ.get("NANOTB_TRAIN_SECONDS")
        or os.environ.get("NANOTB_BUDGET_SECONDS")
        or 0.0
    )
    eff_target_wall = float(args.target_train_wall)
    if env_budget > 0.0:
        env_res = 180.0 if env_budget >= 3600.0 else 95.0
        eff_target_wall = min(eff_target_wall, max(45.0, env_budget - env_res))

    tmp_raw_src_dir = None
    tmp_retok_dir = None
    active_loader = None
    extra_pool = None
    cpe_obj = None
    clean_finish = False

    try:
        # 1. Source corpus strictly from `--data/train` (never read any non-train split)
        src_dec = SF.SourceDecoder(src_tok_path)
        if has_prebuilt_tokens:
            src_toks, src_offs = (
                (src_toks_pre, src_offs_pre)
                if rank == 0
                else SF.load_source_tokens(train_dir, src_tok_path=src_tok_path)
            )
        else:
            if rank == 0:
                try:
                    shm_raw_base = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
                    tmp_raw_src_dir = tempfile.mkdtemp(prefix="nanotb_rawsrc_", dir=shm_raw_base)
                    SF.build_raw_jsonl_token_cache(train_dir, src_tok_path, out_cache_dir=tmp_raw_src_dir)
                    raw_src_pkg = [True, "", tmp_raw_src_dir]
                except BaseException as exc:
                    traceback.print_exc()
                    raw_src_pkg = [False, repr(exc), ""]
            else:
                raw_src_pkg = [False, "", ""]
            if use_ddp:
                dist.broadcast_object_list(raw_src_pkg, src=0)
            if not raw_src_pkg[0]:
                raise RuntimeError(f"Rank-0 raw JSONL token cache build failed: {raw_src_pkg[1]}")
            tmp_raw_src_dir = str(raw_src_pkg[2])
            src_toks, src_offs = SF.load_source_tokens(tmp_raw_src_dir, src_tok_path=src_tok_path)
            if rank == 0:
                scan_max_lines = (
                    min(len(src_offs), max(256, args.max_steps * args.batch * 12))
                    if smoke_mode
                    else len(src_offs)
                )
                meta_scanner = SF.AsyncMetadataScanner(
                    train_dir, len(src_offs), timeout_s=float(args.meta_timeout_s), max_lines=scan_max_lines
                )

        k_hold = min(6, max(2, len(src_offs) // 16)) if smoke_mode else int(args.holdout_docs)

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

        # 2. Fit lossless `IsoHomoCopy` BPE tokenizer (`sys_body_macros=6`) on rank 0, broadcast to all ranks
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
                    extra_dir=(os.path.join(train_dir, "extra") if bool(args.extra_stream) else ""),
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
                p_inc, p_inc_cd, repo_ids, sel_stats = PL.compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len, one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac, repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel, dup_rel=args.dup_rel,
                    golden_part_tile=bool(args.golden_part_tile),
                    cd_res0_rel=float(args.cd_res0_rel),
                    cd_tier_a_frac=float(args.cd_tier_a_frac),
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
                            "unwrap_json_tr", "mask_empty_args", "path_mode", "sub_root_dir",
                            "replace_any_sys", "alias_map",
                        )
                        if k in src
                    }
                    | (
                        {"ust_roles": [r["role"] for r in src["role_trans"]["rules"]]}
                        if src.get("role_trans")
                        else {}
                    )
                    for src in extra_cfg.get("sources", [])
                ]
                sel_stats["extra_rejected"] = list(extra_cfg.get("rejected", []))
                sel_stats["agent_bos_ctrl"] = bool(args.agent_bos_ctrl)
                sel_stats["interior_sink_bos"] = bool(args.interior_sink_bos)
                sel_stats["eval_sink_bos"] = bool(args.eval_sink_bos)

                plan_pkg = (
                    True, "",
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, seen_docs, p_inc, p_inc_cd, repo_ids, cpe_rids,
                    doc_ctrl_ids, holdout_repo_keys, primary_res1_repos, primary_res1_toks,
                    extra_cfg, sel_stats, meta_s, meta_err,
                )
            except BaseException as exc:
                traceback.print_exc()
                plan_pkg = (False, repr(exc),) + (None,) * 18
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
            holdout_docs, seen_docs, p_inc, p_inc_cd, repo_ids, cpe_rids,
            doc_ctrl_ids, holdout_repo_keys, primary_res1_repos, primary_res1_toks,
            extra_cfg, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        if bool(extra_cfg.get("enabled", False)):
            local_pfps = sorted(ES.build_primary_prompt_fps(toks, offs, ctok, max_head_toks=4096, rank=rank, world=world))
            if use_ddp:
                gathered_pfps = [None] * world
                dist.all_gather_object(gathered_pfps, local_pfps)
                primary_prompt_fps = {fp for sub in gathered_pfps if sub for fp in sub}
            else:
                primary_prompt_fps = set(local_pfps)
            sel_stats["primary_prompt_fps"] = int(len(primary_prompt_fps))
            extra_pool = ES.RankExtraPool(
                extra_cfg["sources"], ctok, tagger,
                holdout_repo_keys=set(holdout_repo_keys),
                primary_res1_repos=set(primary_res1_repos),
                rank=rank, world=world, seed=args.seed,
                max_docs=(64 if smoke_mode else int(args.extra_reservoir)),
                use_pdlw=bool(args.use_pdlw),
                primary_prompt_fps=primary_prompt_fps,
                stride_offset=int(args.extra_stride_offset),
                argdense_alpha=(float(args.argdense_alpha) if args.argdense_mode != "off" else -1.0),
                argdense_gamma=float(args.argdense_gamma),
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
        unseen_doc_rids = (
            list(range(len(unseen_raw_idxs or [])))
            if sub10_active
            else [int(repo_ids[int(d_i)]) if int(d_i) < len(repo_ids) else int(d_i) for d_i in holdout_docs]
        )
        unseen_wins, unseen_bytes, unseen_split_bytes = EU.encode_eval_windows(
            unseen_txts, ctok, args.seq_len, smoke_mode=smoke_mode,
            eval_sink_bos=bool(args.eval_sink_bos), return_split_bytes=True,
            doc_repo_ids=unseen_doc_rids,
        )
        seen_wins, seen_bytes = EU.encode_eval_windows(
            _decode_work_docs(seen_docs), ctok, args.seq_len, smoke_mode=smoke_mode, eval_sink_bos=bool(args.eval_sink_bos)
        )

        # 5. Optional `/dev/shm` `SharedRepoCPE`
        barrier_fn = dist.barrier if use_ddp else None
        total_toks = int(len(toks))
        if bool(args.use_repocpe):
            shm_base = RC.pick_shm_dir((136 << 20), tmp_retok_dir)
            run_tag = f"sr25_{os.getpid()}_{int(time.time() * 1000) % 1000000}" if rank == 0 else None
            if use_ddp:
                tag_box = [run_tag]
                dist.broadcast_object_list(tag_box, src=0)
                run_tag = tag_box[0]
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

        # 7. Shared One-Time Setup (`DualSurface` rows, `arg_blk_psum`, `ArgsOnly-LSE0` `hb_vec`, 14-Cat LUTs, `clock.init`)
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        n_ctrl_eff = max(0, int(args.n_ctrl_bos)) if bool(args.agent_bos_ctrl) else 0
        surf_rows = None
        if bool(args.surface_embed) or bool(args.use_surf_head):
            lex_specials = tuple(ctok.special_tokens.values()) + tuple(ctok.system_bodies.values())
            surf_rows = lexical.surface_rows(
                ctok.pb, tagger.canon_lut, lex_specials, variant=args.surface_variant
            )
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        pema_gammas = tuple(float(x.strip()) for x in args.pema_gammas.split(",") if x.strip())

        need_arg_psum = (
            (int(args.argdense_k) > 1 or str(args.argdense_mode) != "off")
            and bool(args.one_win_per_sess)
            and not bool(args.golden_part_tile)
        )
        arg_blk_psum = PL.build_arg_block_prefix_sum(cats_mmap) if need_arg_psum else None

        hb_active_vocab = 0
        hb_vec = None
        if str(args.head_bias_mode) in ("fixed_lse0", "learn_lse0"):
            hb_ok = torch.zeros(1, dtype=torch.int64, device=device)
            hb_vec = torch.zeros(ctok.vocab_size, dtype=torch.float32, device=device)
            hb_err = [""]
            if rank == 0:
                try:
                    V_hb = int(ctok.vocab_size)
                    doc_slices = []
                    repo_tot = {}
                    raw_tot = 0
                    for d_i in range(len(offs)):
                        if d_i in holdout_set:
                            continue
                        s_d, e_d = int(offs[d_i, 0]), int(offs[d_i, 1])
                        if e_d - s_d <= 1:
                            continue
                        t_doc = toks[s_d + 1 : e_d]
                        c_doc = cats_mmap[s_d + 1 : e_d]
                        m_doc = (
                            (c_doc == 6) | (c_doc == 7) | (c_doc == 9) | (c_doc == 12) | (c_doc == 13)
                        )
                        if not np.any(m_doc):
                            continue
                        a_toks = np.asarray(t_doc[m_doc], dtype=np.int64)
                        a_toks = a_toks[(a_toks >= 0) & (a_toks < V_hb)]
                        if a_toks.size == 0:
                            continue
                        r_id = int(repo_ids[d_i]) if d_i < len(repo_ids) else d_i
                        n_a = int(a_toks.size)
                        raw_tot += n_a
                        repo_tot[r_id] = repo_tot.get(r_id, 0) + n_a
                        doc_slices.append((r_id, a_toks))
                    cnts = np.zeros(V_hb, dtype=np.float64)
                    if bool(args.head_bias_repo_sqrt) and doc_slices:
                        w_sum = 0.0
                        for r_id, a_toks in doc_slices:
                            wr = 1.0 / math.sqrt(max(256.0, float(repo_tot[r_id])))
                            cnts += wr * np.bincount(a_toks, minlength=V_hb)
                            w_sum += wr * float(a_toks.size)
                        if w_sum > 0.0 and raw_tot > 0:
                            cnts *= (float(raw_tot) / w_sum)
                    else:
                        for _r_id, a_toks in doc_slices:
                            cnts += np.bincount(a_toks, minlength=V_hb)
                    hb_active_vocab = int((cnts > 0.0).sum())
                    alpha_hb = max(1e-6, float(args.head_bias_alpha))
                    tot_hb = max(1.0, float(cnts.sum()))
                    lp = np.log((cnts + alpha_hb) / (tot_hb + alpha_hb * V_hb))
                    if abs(float(args.head_bias_temp) - 1.0) > 1e-6:
                        lp = lp * float(args.head_bias_temp)
                    lp_max = float(lp.max())
                    lse0 = lp_max + math.log(float(np.exp(lp - lp_max).sum()))
                    lp = lp - lse0
                    hb_vec.copy_(torch.from_numpy(lp.astype(np.float32)).to(device=device))
                    hb_ok[0] = 1
                except BaseException as exc:
                    traceback.print_exc()
                    hb_err[0] = repr(exc)
            if use_ddp:
                dist.broadcast(hb_ok, src=0)
                if int(hb_ok[0].item()) == 1:
                    dist.broadcast(hb_vec, src=0)
                else:
                    dist.broadcast_object_list(hb_err, src=0)
            if int(hb_ok[0].item()) != 1:
                raise RuntimeError(f"Rank-0 ArgsOnly-LSE0 head_bias init failed: {hb_err[0]}")

        # 14-Category `PDLW` LUTs (`0..8` core, `9` orphan_copy, `10` masked extra/stub, `11` PDLW tc/prose, `12..13` PDLW synth near/far)
        orphan_sc = float(args.orphan_scale)
        pdlw_tc = float(args.pdlw_tc_scale) * w_tc_shell
        pdlw_sn = float(args.pdlw_synth_near)
        pdlw_sf = float(args.pdlw_synth_far)
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0, pdlw_tc, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, pdlw_sn, pdlw_sf],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_sc, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 1.00, 0.0, 0.20, 0.55, 0.25],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True, False, False, False, False, False]
            if bool(args.ctx_only_conj)
            else [True, False, True, True, False, False, True, True, True, True, False, False, True, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        milestones_mtok = sorted(
            float(x.strip()) for x in args.eval_at_mtoks.split(",") if x.strip()
        ) if args.eval_at_mtoks else []
        eff_emb_wd = float(args.emb_wd) if bool(args.adamc) else 0.0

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

            if args.emb_drop <= 0.0 or t_frac >= float(args.emb_drop_off):
                emb_drop_cur = 0.0
            else:
                emb_drop_cur = float(args.emb_drop) * max(0.0, 1.0 - t_frac / max(1e-6, float(args.emb_drop_off)))

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, emb_drop_cur, lam2_cur, lam3_cur

        def _pack_save_sd(mdl, dev):
            out_sd = {}
            for k_s, v_s in mdl.state_dict().items():
                t_s = v_s.detach()
                if dev.type == "cuda" and t_s.is_floating_point() and t_s.ndim == 2 and not k_s.endswith("rel_proj.weight"):
                    out_sd[k_s] = t_s.to(dtype=torch.bfloat16).cpu()
                elif t_s.is_floating_point():
                    out_sd[k_s] = t_s.to(dtype=torch.float32).cpu()
                else:
                    out_sd[k_s] = t_s.cpu()
            return out_sd

        member_specs = build_member_specs(args, eff_target_wall)
        n_members = len(member_specs)
        setup_s = round(time.perf_counter() - t_wall0, 2)
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ex_names = [f"{s['name']}(t{s['tier']},w={s['weight']},c={s['ctrl_slot']})" for s in extra_cfg.get("sources", [])]
            spec_str = ",".join(
                f"{sp['name']}:{sp['layers']}Lx{sp['hidden']}D("
                f"f={sp['frac']:.2f},cd={sp['use_canon_d']},holo={sp.get('use_holo_dual', False)},"
                f"rst={sp.get('ar_reset_boundary', True)},w={sp['sliding_window_size']})"
                for sp in member_specs
            )
            print(
                f"[setup] wall={setup_s}s preset={args.ensemble_preset}(K={n_members}:[{spec_str}]) "
                f"wsd_decay={args.wsd_decay} argdense={args.argdense_mode}@{args.argdense_alpha}^g{args.argdense_gamma} "
                f"hb={args.head_bias_mode}[{hb_active_vocab}] ls_na={args.ls_nonargs} "
                f"sub10={sub10_active} fit={fit_s}s retok={retok_stats['retok_s']}s pretag={pretag_s}s "
                f"meta={round(meta_s, 2)}s docs={len(offs)} toks={total_toks:,} vocab={ctok.vocab_size}+{n_ctrl_eff} "
                f"sys_macros={len(ctok.system_bodies)} ctrl={bool(args.agent_bos_ctrl)} pdlw={bool(args.use_pdlw)} "
                f"res1_cd={bool(args.use_res1_cooldown)}@{args.res1_cd_start} "
                f"extra_srcs={len(ex_names)}:{ex_names[:8]} "
                f"holdout_wins={len(unseen_wins)}({len(holdout_repo_keys)}r) seen_wins={len(seen_wins)} "
                f"target_wall={eff_target_wall}s",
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

        # 8. Train Member(s) Sequentially (`K=1` single or `K>=2` Heterogeneous `1-Pass Inkling 2 Mini` Ensemble)
        resampler = PL.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
        member_reports = []
        member_entries = []
        member_lp_caches = []
        global_clock_go = True
        ln2 = math.log(2.0)
        sync_clk = torch.zeros(2, dtype=torch.float64, device=device)
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        per_member_post_s = 2.0 if smoke_mode else max(18.0, float(args.post_reserve_s) * 0.40)
        final_export_s = 2.0 if smoke_mode else 16.0

        for m_idx, spec in enumerate(member_specs):
            if not global_clock_go:
                break
            t_mem0 = time.perf_counter()
            m_seed = int(args.seed) + int(spec["seed_off"])
            m_stride_off = int(spec["stride_offset"])
            m_start_ep = int(spec["start_ep"])
            m_layers = int(spec["layers"])
            m_hidden = int(spec["hidden"])
            m_inter = int(spec["inter"])
            m_heads = int(spec["heads"])
            m_kv_heads = int(spec["kv_heads"])
            m_head_dim = int(spec["head_dim"])
            m_d_rel = int(spec["d_rel"])
            m_block = int(spec["n_layers_per_attn_res_block"])
            m_sw = int(spec["sliding_window_size"])
            m_rel_ext = int(spec["rel_extent"])
            m_near = int(spec["fourier_rel_near"])
            m_freqs = int(spec["fourier_rel_freqs"])
            m_canon_d = bool(spec["use_canon_d"])
            m_holo = bool(spec.get("use_holo_dual", False))
            m_ar_reset = bool(spec.get("ar_reset_boundary", not m_holo))
            m_x0_mlp = bool(spec.get("use_x0_mlp_anchor", bool(args.use_x0_mlp_anchor)))
            m_x0_init = float(spec.get("x0_mlp_init", float(args.x0_mlp_init)))
            m_full_every = max(1, int(spec["full_attn_every"]))
            m_full_offset = int(spec["full_attn_offset"]) % m_full_every
            m_lr_mult = float(spec["lr_mult"])
            m_ckpt_name = "model.pt" if n_members == 1 else str(spec["ckpt"])

            torch.manual_seed(m_seed + rank)
            np.random.seed((m_seed + rank) % (2**32 - 1))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(m_seed + rank)

            resampler.set_probs(p_inc)
            if extra_pool is not None:
                extra_pool.set_member(
                    m_stride_off,
                    argdense_alpha=(float(args.argdense_alpha) if args.argdense_mode != "off" else -1.0),
                    argdense_gamma=float(args.argdense_gamma),
                )

            layer_windows = [
                (-1 if ((l_i % m_full_every) == m_full_offset) else m_sw)
                for l_i in range(m_layers)
            ]
            m_ep_offset = m_start_ep * 31

            def pack_fn(T_stage: int, ep: int, _lw=layer_windows, _epo=m_ep_offset):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return PL.pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess), ctx_warmup=cw, epoch=ep + _epo,
                    layer_windows=_lw, golden_part_tile=bool(args.golden_part_tile),
                    interior_sink_bos=bool(args.interior_sink_bos),
                    argdense_k=int(args.argdense_k), arg_blk_psum=arg_blk_psum,
                    argdense_mode=str(args.argdense_mode), argdense_alpha=float(args.argdense_alpha),
                    argdense_gamma=float(args.argdense_gamma),
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            m_loop_start = int(spec.get("loop_start", m_block))
            if m_loop_start <= 0 or (m_loop_start % m_block) != 0 or m_loop_start > m_layers:
                m_loop_start = m_block
            m_loop_end = int(spec.get("loop_end", m_layers))
            if m_loop_end < m_loop_start or (m_loop_end % m_block) != 0 or m_loop_end > m_layers:
                m_loop_end = max(m_loop_start, (m_layers // m_block) * m_block)
            mcfg = dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                n_ctrl_bos=n_ctrl_eff,
                eval_sink_bos=bool(args.eval_sink_bos),
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=m_layers,
                hidden=m_hidden,
                inter=m_inter,
                heads=m_heads,
                kv_heads=m_kv_heads,
                head_dim=m_head_dim,
                d_rel=m_d_rel,
                qk_l2_clip_threshold=2.0 * math.sqrt(float(m_head_dim)),
                rel_l2_clip_threshold=2.0 * math.sqrt(float(m_d_rel)),
                rel_extent=m_rel_ext,
                fourier_rel_near=m_near,
                fourier_rel_freqs=m_freqs,
                sliding_window_size=m_sw,
                full_attn_every=m_full_every,
                full_attn_offset=m_full_offset,
                loop_num_passes=int(args.loop_num_passes),
                loop_start=m_loop_start,
                loop_end=m_loop_end,
                n_layers_per_attn_res_block=m_block,
                checkpoint_loop=bool(args.checkpoint_loop),
                use_smear=bool(args.use_smear),
                use_blexmixv=bool(args.use_blexmixv),
                ve_gate_init_bias=float(args.ve_gate_init_bias),
                use_canon_d=m_canon_d,
                use_holo_dual=m_holo,
                ar_reset_boundary=m_ar_reset,
                use_x0_mlp_anchor=m_x0_mlp,
                x0_mlp_init=m_x0_init,
                head_bias_mode=str(args.head_bias_mode),
                use_xsa_full=bool(args.use_xsa_full),
                sublayer_scale=bool(args.sublayer_scale),
                attn_scale_init=float(args.attn_scale_init),
                mlp_scale_init=float(args.mlp_scale_init),
                mlp_down_radius_scale=float(args.mlp_down_radius_scale),
                indep_head=bool(args.indep_head),
                emb_sqrtD=bool(args.emb_sqrtD),
                seq_len=T_final,
            )
            model = M.Inkling2Mini(mcfg, skip_init=True).to(device)
            model.init_weights(m_seed)
            if hb_vec is not None:
                model.set_head_bias_(hb_vec)

            emb_is_owner = None
            head_is_owner = None
            if bool(args.surface_embed) and surf_rows is not None:
                emb_is_owner = model.attach_surface_rows(surf_rows, variant=args.surface_variant)
                lexical.zero_non_owner_(model.embed.weight, model._surface_rows, variant=args.surface_variant)
            if bool(args.use_surf_head) and surf_rows is not None:
                lexical.zero_non_owner_(model.lm_head.weight, surf_rows, variant=args.surface_variant)
                head_is_owner = model.attach_head_surface_rows(surf_rows, variant=args.surface_variant)
            model.set_emb_drop(float(args.emb_drop))

            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False
            opt = OZ.ShardedInklingMuonH(
                model,
                rank=rank,
                world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=eff_emb_wd,
                head_row_eq=float(args.head_row_eq),
            )
            if emb_is_owner is not None or head_is_owner is not None:
                opt.set_surface_owner_masks(emb_is_owner_4v=emb_is_owner, head_is_owner_4v=head_is_owner)
            if (args.compile and device.type == "cuda") or smoke_mode:
                opt.warmup_compiled_helpers()

            if use_mtp:
                mtp_mod = EU.ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
                mtp_mod.init_weights(m_seed)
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
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world, alloc_wgrad=True
            )

            base_scale = (512.0 / float(m_hidden)) ** 0.5 * m_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale
            head_works = []

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0,
            ):
                ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid, cpe_mult, _prev_q8, _corp_tgt_np = batch_tuple
                N_loc = int(valid.shape[0])
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                (
                    af_dead, af_src, w6_cur, w7_cur,
                    beta_conj_cur, emb_drop_cur, lam2_cur, lam3_cur,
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
                a_mask = (
                    (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9) | (cat_tgt == 12) | (cat_tgt == 13)
                ).to(torch.float32) * vf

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

                opt.zero_grads()
                if mtp_flat_buf is not None:
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                head_works.clear()

                h = model.hidden(ids, cu, mx)
                surf_owners_head = model.head_surf_owners
                hb_param = model.head_bias
                bias_act = hb_param.detach().to(dtype=opt.head_act.dtype) if hb_param is not None else None
                gb_buf = opt.head_bias_grad_buf if (hb_param is not None and isinstance(hb_param, torch.nn.Parameter)) else None

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
                    float(args.z_loss), None, surf_owners_head,
                    1.0, False, True, bias_act, gb_buf, float(args.ls_nonargs),
                )

                total_loss = loss_main
                if mtp_active:
                    if ce_ws.W_surf_buf is not None and surf_owners_head is not None:
                        W_det = ce_ws.W_surf_buf.detach()
                        mtp_surf_owners = None
                    else:
                        W_det = opt.head_act.detach()
                        mtp_surf_owners = surf_owners_head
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
                            0.0, None, mtp_surf_owners,
                            1.0, False, True, bias_act, None,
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
                            0.0, None, mtp_surf_owners,
                            1.0, False, True, bias_act, None,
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

                lr_ratio_cur = max(0.0, min(1.0, lr_cur / max(1e-12, peak_lr)))
                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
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

                return loss_main, st, cpe_mult, valid

            # Unclocked kernel/allocator warmup (`init_sd` freed immediately after reset) + collective 68 GiB HBM seatbelt
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 1 else 0.80
                warm_loader = PL.StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    cpe=None, cpe_rids=None, cpe_do_update=False, srho=None, orphan_prefix=args.orphan_prefix,
                    doc_ctrl_ids=doc_ctrl_ids, extra_pool=None, p_extra_fn=None,
                    interior_sink_bos=bool(args.interior_sink_bos), ctx_warmup=args.ctx_warmup,
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                if device.type == "cuda" and not bool(model.c.get("checkpoint_loop", False)):
                    torch.cuda.synchronize(device)
                    loc_hi = 1 if int(torch.cuda.max_memory_allocated(device)) > (68 << 30) else 0
                    if use_ddp:
                        hi_t = torch.tensor([loc_hi], dtype=torch.int64, device=device)
                        dist.all_reduce(hi_t, op=dist.ReduceOp.MAX)
                        loc_hi = int(hi_t.item())
                    if loc_hi > 0:
                        model.c["checkpoint_loop"] = True
                        mcfg["checkpoint_loop"] = True
                        torch.cuda.empty_cache()
                        b_warm = warm_loader.next(device)
                        run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()

            model.load_state_dict(init_sd)
            del init_sd
            model.set_emb_drop(float(args.emb_drop))
            opt.reset_from_model()
            if emb_is_owner is not None or head_is_owner is not None:
                opt.set_surface_owner_masks(emb_is_owner_4v=emb_is_owner, head_is_owner_4v=head_is_owner)
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict(init_mtp_sd)
                del init_mtp_sd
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

            pc = model.param_counts()
            t_loop0 = time.perf_counter()
            warm_s = max(1.0, t_loop0 - t_mem0)
            rem_frac = sum(float(sp["frac"]) for sp in member_specs[m_idx:])
            share_ratio = float(spec["frac"]) / max(1e-6, rem_frac)
            rem_members_after = n_members - 1 - m_idx
            rem_total_wall = (t_wall0 + eff_target_wall - final_export_s) - t_loop0
            est_future_overhead = float(rem_members_after) * (warm_s + per_member_post_s)
            avail_all_loops = max(4.0, rem_total_wall - per_member_post_s - est_future_overhead)
            loop_budget_s = max(2.5, avail_all_loops * share_ratio)

            clk_bgt = clock.budget_seconds()
            if clk_bgt is not None and math.isfinite(float(clk_bgt)):
                rem_clk = max(0.0, float(clk_bgt) - float(clock.total()) - 4.0 * float(rem_members_after + 1))
                loop_budget_s = min(loop_budget_s, max(2.0, rem_clk * share_ratio))

            p_extra_peak = 0.0
            m_tok_rate_scale = (
                ((12.0 / float(max(1, m_layers))) ** 0.55)
                * ((1024.0 / float(max(256, m_hidden))) ** 0.55)
            )
            if bool(extra_cfg.get("enabled", False)):
                p_extra_peak = ES.choose_adaptive_p_extra_peak(
                    primary_res1_toks, max(60.0, loop_budget_s),
                    explicit_p_max=float(args.extra_p_max),
                    est_tok_per_s=float(args.est_tok_per_s) * m_tok_rate_scale,
                )

            if rank == 0:
                print(
                    f"[member {m_idx + 1}/{n_members}:{spec['name']}] warm={warm_s:.1f}s loop_bgt={loop_budget_s:.1f}s "
                    f"arch=Inkling2Mini({m_layers}Lx{m_hidden}D,inter={m_inter},{m_heads}Q/{m_kv_heads}KV,"
                    f"block={m_block},passes={args.loop_num_passes},sw={m_sw},dct={m_near}/{m_freqs}/d{m_d_rel},"
                    f"blexmixv={model.num_ve},canond={m_canon_d},holo={m_holo},ar_rst={m_ar_reset},"
                    f"x0={m_x0_mlp},ckpt={bool(mcfg['checkpoint_loop'])}) "
                    f"params={pc['total_params'] / 1e6:.1f}M(non_emb={pc['non_embed_params'] / 1e6:.1f}M) "
                    f"lr_mult={m_lr_mult:.2f} p_ex={p_extra_peak:.2f} stride_off={m_stride_off} smem_ce={smem_ok}",
                    flush=True,
                )

            cur_stage = 0
            T_cur, B_cur, stage_end_frac = stages[0]
            base_btoks = stages[0][0] * stages[0][1]
            _live_t_frac = [0.0]

            def p_extra_step_fn(g_step: int, _p_pk=p_extra_peak) -> float:
                if args.max_steps > 0:
                    tf_est = min(1.0, float(g_step) / float(max(1, args.max_steps)))
                else:
                    tf_est = float(_live_t_frac[0])
                return ES.compute_extra_p_schedule(
                    tf_est, _p_pk,
                    anneal_start=float(args.extra_anneal_start),
                    anneal_end=float(args.extra_anneal_end),
                    ramp_start=float(args.extra_ramp_start),
                    ramp_end=float(args.extra_ramp_end),
                )

            active_loader = PL.StageLoader(
                toks, cats_mmap, T_cur, B_cur, rank, world, m_seed + 2000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                cpe=cpe_obj, cpe_rids=cpe_rids, cpe_do_update=True,
                srho=None, orphan_prefix=args.orphan_prefix,
                doc_ctrl_ids=doc_ctrl_ids, extra_pool=extra_pool, p_extra_fn=p_extra_step_fn,
                step_offset=0, interior_sink_bos=bool(args.interior_sink_bos), ctx_warmup=args.ctx_warmup,
                start_ep=int(spec.get("start_ep", 0)), start_frac=0.0,
            )

            clock_go = True
            stage_steps = 0
            next_ms_idx = 0
            mem_gap_history = []
            cd_switched = False
            shared_elapsed = 0.0
            est_step_s = float(base_btoks) / max(50000.0, float(args.est_tok_per_s))
            total_trained_toks = 0
            step = 0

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
                    if step > 0:
                        est_step_s = shared_elapsed / float(step)
                else:
                    shared_elapsed += est_step_s

                if args.max_steps > 0:
                    t_frac = min(1.0, float(step) / float(max(1, args.max_steps)))
                else:
                    t_frac = min(1.0, shared_elapsed / max(1.0, loop_budget_s))
                _live_t_frac[0] = float(t_frac)

                if bool(args.use_res1_cooldown) and (not cd_switched) and (t_frac >= float(args.res1_cd_start)):
                    resampler.set_probs(p_inc_cd)
                    epoch_cache.clear()
                    cd_switched = True
                    if rank == 0:
                        print(
                            f"[{spec['name']}:res1_cd] step={step} t_frac={t_frac:.3f} switched to resolved=1 cooldown plan",
                            flush=True,
                        )

                if cur_stage + 1 < len(stages) and t_frac >= stage_end_frac:
                    prim_done = active_loader.primary_steps_consumed
                    cur_ep, cur_frac = active_loader.cursor_state(prim_done)
                    active_loader.stop()
                    cur_stage += 1
                    T_cur, B_cur, stage_end_frac = stages[cur_stage]
                    active_loader = PL.StageLoader(
                        toks, cats_mmap, T_cur, B_cur, rank, world, m_seed + 2000 + cur_stage * 100,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        cpe=cpe_obj, cpe_rids=cpe_rids, cpe_do_update=True,
                        srho=None, orphan_prefix=args.orphan_prefix,
                        doc_ctrl_ids=doc_ctrl_ids, extra_pool=extra_pool, p_extra_fn=p_extra_step_fn,
                        step_offset=step, interior_sink_bos=bool(args.interior_sink_bos), ctx_warmup=args.ctx_warmup,
                        start_ep=cur_ep, start_frac=cur_frac,
                    )
                    stage_steps = 0
                    if rank == 0:
                        ex_st = extra_pool.stats_dict() if extra_pool is not None else {}
                        print(
                            f"[{spec['name']}:stage->{cur_stage}] step={step} t_frac={t_frac:.3f} T={T_cur} B={B_cur} "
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
                )
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

                b_cur = active_loader.next(device)
                clock.start()
                loss_t, st, cpe_t, val_t = run_step(
                    b_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac, batch_mult=batch_mult,
                )
                clock_go = clock.stop()
                if not clock_go:
                    global_clock_go = False
                step += 1
                stage_steps += 1
                total_trained_toks += T_cur * B_cur

                # Clean post-extra (`t >= 0.78`) SWA (`mid`, `late`) & PEMA (`t_origin = pema_start`) banks
                if t_frac >= float(args.swa_mid_start) and (step % max(1, int(args.swa_every)) == 0):
                    opt.update_swa(bank="mid")
                if t_frac >= float(args.swa_late_start) and (step % max(1, int(args.swa_every)) == 0):
                    opt.update_swa(bank="late")
                if pema_gammas and t_frac >= float(args.pema_start) and (step % max(1, int(args.pema_every)) == 0):
                    for g_val in pema_gammas:
                        opt.update_pema(
                            t_frac, gamma=float(g_val), bank=f"pema_{g_val:g}", t_origin=float(args.pema_start)
                        )

                tok_m = total_trained_toks / 1e6
                if next_ms_idx < len(milestones_mtok) and tok_m >= milestones_mtok[next_ms_idx]:
                    ms_target = milestones_mtok[next_ms_idx]
                    while next_ms_idx < len(milestones_mtok) and tok_m >= milestones_mtok[next_ms_idx]:
                        next_ms_idx += 1
                    if unseen_wins and seen_wins and (shared_elapsed < loop_budget_s - 6.0 or args.max_steps > 0):
                        t_ev0 = time.perf_counter()
                        bv_u = EU.eval_windows_fast_bf16(
                            model, unseen_wins, unseen_bytes, opt.head_act, device, rank, world, use_ddp
                        )
                        bv_s = EU.eval_windows_fast_bf16(
                            model, seen_wins, seen_bytes, opt.head_act, device, rank, world, use_ddp
                        )
                        ev_ms = (time.perf_counter() - t_ev0) * 1000.0
                        gap_bpb = bv_u - bv_s
                        rec = {
                            "tag": f"mtok_{ms_target:g}",
                            "step": int(step),
                            "tok_M": round(tok_m, 2),
                            "wall_s": round(time.perf_counter() - t_wall0, 2),
                            "train_seen_bpb": round(bv_s, 5),
                            "val_unseen_bpb": round(bv_u, 5),
                            "mem_gap_bpb": round(gap_bpb, 5),
                            "eval_ms": round(ev_ms, 1),
                        }
                        mem_gap_history.append(rec)
                        if rank == 0:
                            print(
                                f"[{spec['name']}:mem_gap] tag={rec['tag']} step={step} tok_M={tok_m:.1f} "
                                f"wall={rec['wall_s']:.1f}s train_seen={bv_s:.5f} val_unseen={bv_u:.5f} "
                                f"mem_gap={gap_bpb:+.5f} ({ev_ms:.0f}ms)",
                                flush=True,
                            )

                if rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0):
                    el_wall = time.perf_counter() - t_wall0
                    el_loop = max(1e-3, time.perf_counter() - t_loop0)
                    tok_s = total_trained_toks / el_loop
                    ms_step = (el_loop * 1000.0) / float(max(1, step))
                    a_nll = float(args_stats_out[0].item())
                    a_cnt = max(1.0, float(args_stats_out[1].item()))
                    a_bits = (a_nll / a_cnt) / ln2
                    ex_bins = extra_pool.sampled_bins if extra_pool is not None else 0
                    ex_acc = extra_pool.accepted_docs if extra_pool is not None else 0
                    n_mid = opt.bank_count("mid")
                    n_late = opt.bank_count("late")
                    n_pema = opt.bank_count(f"pema_{pema_gammas[0]:g}") if pema_gammas else 0
                    print(
                        f"[{spec['name']} step {step:5d}] wall={el_wall:6.1f}s tf={t_frac:.3f} T={T_cur} B={B_cur} "
                        f"ms/step={ms_step:6.1f} tok_M={tok_m:7.1f} tok/s={tok_s / 1e3:6.1f}K lr={lr_cur:.5f} "
                        f"loss={float(loss_t.item()):.4f} args_bpt={a_bits:.4f} "
                        f"ex_docs={ex_acc} ex_bins={ex_bins} swa=({n_mid},{n_late}) pema={n_pema}",
                        flush=True,
                    )

            if active_loader is not None:
                active_loader.stop()
                active_loader = None
            extra_member_stats = extra_pool.stats_dict() if extra_pool is not None else {}
            if (m_idx + 1 >= n_members or not global_clock_go) and extra_pool is not None:
                extra_pool.stop()
                extra_pool = None

            # Per-member Post-Extra Holdout SWA/PEMA Gate + Fold `DualSurface` + Strip `AgentBOS-CTRL` + `J8` MAP Calibration
            model.set_emb_drop(0.0)
            opt.sync_fp32_to_model()
            final_unseen, final_a, final_b = EU.eval_windows_wrapper_bpb(
                model, ctok, unseen_wins, unseen_bytes, T_final, device, rank, world, use_ddp,
                split_bytes=unseen_split_bytes,
            )
            has_two_splits = (float(unseen_split_bytes[0]) > 0.0 and float(unseen_split_bytes[1]) > 0.0)
            chosen_tag = "final"
            chosen_unseen = final_unseen
            chosen_fn = None
            swa_arms = {
                "final": round(final_unseen, 5) if math.isfinite(final_unseen) else None,
                "final_split_a": round(final_a, 5) if math.isfinite(final_a) else None,
                "final_split_b": round(final_b, 5) if math.isfinite(final_b) else None,
            }

            cand_list = []
            if opt.bank_count("mid") >= 2:
                cand_list.append((
                    f"sph_mid_1.00(n={opt.bank_count('mid')})",
                    lambda _opt=opt: _opt.sync_swa_to_model(bank="mid", sphere_reproject=True),
                ))
            if opt.bank_count("late") >= 2:
                cand_list.append((
                    f"sph_late_1.00(n={opt.bank_count('late')})",
                    lambda _opt=opt: _opt.sync_swa_to_model(bank="late", sphere_reproject=True),
                ))
                cand_list.append((
                    f"sph_late_0.75(n={opt.bank_count('late')})",
                    lambda _opt=opt: _opt.sync_swa_blend_to_model([("late", 0.75), (None, 0.25)], sphere_reproject=True),
                ))
                cand_list.append((
                    f"sph_late_0.50(n={opt.bank_count('late')})",
                    lambda _opt=opt: _opt.sync_swa_blend_to_model([("late", 0.50), (None, 0.50)], sphere_reproject=True),
                ))
            for g_val in pema_gammas:
                bk = f"pema_{g_val:g}"
                nb = opt.bank_count(bk)
                if nb >= 2:
                    cand_list.append((
                        f"{bk}_sph(n={nb})",
                        lambda b=bk, _opt=opt: _opt.sync_swa_to_model(bank=b, sphere_reproject=True),
                    ))
                    cand_list.append((
                        f"{bk}_chord(n={nb})",
                        lambda b=bk, _opt=opt: _opt.sync_swa_to_model(bank=b, sphere_reproject=False),
                    ))

            best_swa_unseen = float("inf")
            if cand_list and unseen_wins:
                for c_tag, c_apply in cand_list:
                    c_apply()
                    u_bpb, u_a, u_b = EU.eval_windows_wrapper_bpb(
                        model, ctok, unseen_wins, unseen_bytes, T_final, device, rank, world, use_ddp,
                        split_bytes=unseen_split_bytes,
                    )
                    swa_arms[c_tag] = round(u_bpb, 5) if math.isfinite(u_bpb) else None
                    if u_bpb < best_swa_unseen:
                        best_swa_unseen = u_bpb
                    split_ok = (
                        ((final_a - u_a) >= 1.0e-4 and (final_b - u_b) >= 1.0e-4)
                        if has_two_splits
                        else True
                    )
                    if split_ok and (u_bpb <= chosen_unseen - 1.5e-4):
                        chosen_tag = c_tag
                        chosen_unseen = u_bpb
                        chosen_fn = c_apply

                if chosen_fn is None:
                    opt.restore_final_to_model()
                else:
                    chosen_fn()
            opt.clear_swa()

            model.fold_surface_rows()
            model.strip_ctrl_embed_rows()
            mcfg["n_ctrl_bos"] = 0

            cal_tau, pre_cal_unseen, post_cal_unseen, cal_applied = (1.0, chosen_unseen, chosen_unseen, False)
            if bool(args.cal_head_temp) and unseen_wins and unseen_bytes > 0.0:
                cal_tau, pre_cal_unseen, post_cal_unseen, cal_applied = EU.calibrate_folded_head_temp(
                    model, ctok, unseen_wins, unseen_bytes, T_final, device, rank, world, use_ddp,
                    split_bytes=unseen_split_bytes,
                )
                if cal_applied:
                    chosen_unseen = post_cal_unseen
            mcfg["head_bias_mode"] = str(model.c.get("head_bias_mode", mcfg["head_bias_mode"]))
            mcfg["has_id_inv_tau"] = bool(getattr(model, "id_inv_tau", None) is not None)

            chosen_seen = EU.eval_windows_wrapper_bpb(
                model, ctok, seen_wins, seen_bytes, T_final, device, rank, world, use_ddp
            )
            m_gap = chosen_unseen - chosen_seen

            if n_members >= 2 and unseen_wins and unseen_bytes > 0.0:
                lp_f16 = EU.cache_sharded_member_logprobs(
                    model, ctok, unseen_wins, T_final, device, rank=rank, world=world
                )
                member_lp_caches.append(lp_f16)

            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    sd_save = _pack_save_sd(model, device)
                    torch.save(sd_save, os.path.join(args.out, m_ckpt_name))
                    del sd_save
                    m_save_pkg = [True, ""]
                except BaseException as exc:
                    traceback.print_exc()
                    m_save_pkg = [False, repr(exc)]
            else:
                m_save_pkg = [True, ""]
            if use_ddp:
                dist.broadcast_object_list(m_save_pkg, src=0)
            if not m_save_pkg[0]:
                raise RuntimeError(f"Rank-0 member checkpoint save failed ({m_ckpt_name}): {m_save_pkg[1]}")

            mem_rep = {
                "name": str(spec["name"]),
                "ckpt": m_ckpt_name,
                "layers": m_layers,
                "hidden": m_hidden,
                "inter": m_inter,
                "heads": m_heads,
                "kv_heads": m_kv_heads,
                "sliding_window_size": m_sw,
                "fourier_rel_near": m_near,
                "fourier_rel_freqs": m_freqs,
                "d_rel": m_d_rel,
                "n_layers_per_attn_res_block": m_block,
                "use_canon_d": m_canon_d,
                "use_holo_dual": m_holo,
                "ar_reset_boundary": m_ar_reset,
                "use_x0_mlp_anchor": m_x0_mlp,
                "num_ve": int(model.num_ve),
                "total_params": int(pc["total_params"]),
                "non_embed_params": int(pc["non_embed_params"]),
                "steps_total": int(step),
                "total_tokens": int(total_trained_toks),
                "p_extra_peak": round(float(p_extra_peak), 4),
                "res1_cd_switched": bool(cd_switched),
                "extra_rank0": extra_member_stats,
                "chosen": chosen_tag,
                "cal_tau": round(float(cal_tau), 4),
                "cal_applied": bool(cal_applied),
                "has_id_inv_tau": bool(mcfg["has_id_inv_tau"]),
                "pre_cal_unseen_bpb": round(pre_cal_unseen, 5) if math.isfinite(pre_cal_unseen) else None,
                "final_unseen_bpb": round(final_unseen, 5) if math.isfinite(final_unseen) else None,
                "best_swa_unseen_bpb": round(best_swa_unseen, 5) if math.isfinite(best_swa_unseen) else None,
                "swa_arms": swa_arms,
                "chosen_seen_bpb": round(chosen_seen, 5) if math.isfinite(chosen_seen) else None,
                "chosen_unseen_bpb": round(chosen_unseen, 5) if math.isfinite(chosen_unseen) else None,
                "mem_gap_bpb": round(m_gap, 5) if math.isfinite(m_gap) else None,
                "mem_gap_history": mem_gap_history,
            }
            member_reports.append(mem_rep)
            member_entries.append({
                "name": str(spec["name"]),
                "ckpt": m_ckpt_name,
                "weight": 1.0,
                "model": dict(mcfg),
            })
            if rank == 0:
                print(
                    f"[member_done {m_idx + 1}/{n_members}:{spec['name']}] ckpt={m_ckpt_name} chosen={chosen_tag} "
                    f"cal_tau={cal_tau:.2f}({cal_applied}) steps={step} tok_M={total_trained_toks / 1e6:.1f} "
                    f"seen={chosen_seen:.5f} unseen={chosen_unseen:.5f} gap={m_gap:+.5f} swa_arms={swa_arms}",
                    flush=True,
                )

            # Explicitly release 100% of member GPU memory before next member or OOS ensemble calibration
            del model, opt, ce_ws, mtp_mod, mtp_opt, mtp_ws, mtp_zero_amask, mtp_flat_buf, mtp_flat_views, mtp_params
            del run_step, pack_fn, epoch_cache, cand_list
            gc.collect()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()

        if extra_pool is not None:
            extra_pool.stop()
            extra_pool = None
        if not member_entries:
            raise RuntimeError("No ensemble members completed training.")

        # 9. 2-Fold Session/Repo-Disjoint OOS Hybrid Linear/PoE `(weights, beta_geo)` + `ens_id_inv_tau` Calibration (`K >= 2`)
        n_done = len(member_entries)
        ens_cal = None
        ens_id_inv_tau_cpu = None
        if n_done >= 2 and len(member_lp_caches) == n_done and unseen_wins and unseen_bytes > 0.0:
            cal_res = EU.calibrate_ensemble_2fold_oos(
                member_lp_caches, unseen_wins, unseen_split_bytes,
                device=device, rank=rank, world=world, use_ddp=use_ddp,
                step=float(args.ens_step),
            )
            ens_weights = list(cal_res["weights"])
            ens_beta_geo = float(cal_res["beta_geo"])
            ens_oos_bpb = float(cal_res["oos_bpb"])
            unif_bpb = float(cal_res["unif_bpb"])
            ens_id_inv_tau_cpu = cal_res.get("ens_id_inv_tau")
            ens_applied = bool(
                math.isfinite(unif_bpb)
                and math.isfinite(ens_oos_bpb)
                and (unif_bpb - ens_oos_bpb) >= 5e-5
            )
            for k_i, w_k in enumerate(ens_weights):
                member_entries[k_i]["weight"] = round(float(w_k), 6)
                member_reports[k_i]["ens_weight"] = round(float(w_k), 6)
            ens_cal = {
                "weights": [round(float(x), 6) for x in ens_weights],
                "beta_geo": round(float(ens_beta_geo), 4),
                "oos_unseen_bpb": round(float(ens_oos_bpb), 5) if math.isfinite(ens_oos_bpb) else None,
                "unif_bpb": cal_res["unif_bpb"],
                "full_bpb": cal_res["full_bpb"],
                "member_bpbs": cal_res["member_bpbs"],
                "s2_id_inv_tau": cal_res.get("s2_report"),
                "applied": ens_applied,
            }
            if rank == 0:
                print(
                    f"[ensemble_cal] K={n_done} weights={[round(x, 4) for x in ens_weights]} "
                    f"beta_geo={ens_beta_geo:.2f} unif={unif_bpb:.5f} oos_unseen={ens_oos_bpb:.5f} "
                    f"member_bpbs={cal_res['member_bpbs']} applied={ens_applied}",
                    flush=True,
                )
        del member_lp_caches
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 10. Rank-0 Checkpoint Manifest Export + `M.load` Roundtrip / Causality / Statelessness Gate
        if rank == 0:
            try:
                tot_wall = time.perf_counter() - t_wall0
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                primary_mcfg = dict(member_entries[0]["model"])
                tot_steps_all = sum(int(r["steps_total"]) for r in member_reports)
                tot_toks_all = sum(int(r["total_tokens"]) for r in member_reports)
                summary_unseen = (
                    ens_cal["oos_unseen_bpb"]
                    if (ens_cal is not None and ens_cal.get("oos_unseen_bpb") is not None)
                    else member_reports[0]["chosen_unseen_bpb"]
                )
                cfg_out = {
                    "model": primary_mcfg,
                    "group_b": {
                        "arch": (
                            f"inkling_2_mini_1pass_k{n_done}_ens_dctfa3_blexmixv_argslse0_ust"
                            if n_done >= 2
                            else "inkling_2_mini_1pass_dctfa3_blexmixv_argslse0_ust"
                        ),
                        "ensemble_preset": str(args.ensemble_preset),
                        "num_members": int(n_done),
                        "wsd_decay": round(float(args.wsd_decay), 4),
                        "argdense_mode": str(args.argdense_mode),
                        "argdense_alpha": round(float(args.argdense_alpha), 4),
                        "argdense_gamma": round(float(args.argdense_gamma), 4),
                        "argdense_k": int(args.argdense_k),
                        "res0_rel": round(float(args.res0_rel), 4),
                        "emb_sqrtD": bool(args.emb_sqrtD),
                        "use_x0_mlp_anchor": bool(args.use_x0_mlp_anchor),
                        "ls_nonargs": round(float(args.ls_nonargs), 4),
                        "use_blexmixv": bool(args.use_blexmixv),
                        "head_bias_mode": str(args.head_bias_mode),
                        "head_bias_repo_sqrt": bool(args.head_bias_repo_sqrt),
                        "indep_head": bool(args.indep_head),
                        "one_win_per_sess": bool(args.one_win_per_sess),
                        "ctx_warmup": int(args.ctx_warmup),
                        "sub10_active": bool(sub10_active),
                        "agent_bos_ctrl": bool(args.agent_bos_ctrl),
                        "use_pdlw": bool(args.use_pdlw),
                        "use_res1_cooldown": bool(args.use_res1_cooldown),
                        "interior_sink_bos": bool(args.interior_sink_bos),
                        "eval_sink_bos": bool(args.eval_sink_bos),
                        "adamc": bool(args.adamc),
                        "emb_wd": round(float(eff_emb_wd), 5),
                        "surface_embed": bool(args.surface_embed),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": round(float(args.head_row_eq), 4),
                        "z_loss": float(args.z_loss),
                        "ctx_only_conj": bool(args.ctx_only_conj),
                        "unbiased_mtp": bool(args.unbiased_mtp),
                        "steps_total": int(tot_steps_all),
                        "total_tokens": int(tot_toks_all),
                        "clock_s": round(float(clock.total()), 3),
                        "wall_s": round(tot_wall, 2),
                        "chosen_unseen_bpb": summary_unseen,
                        "ensemble_calibration": ens_cal,
                        "members": member_reports,
                        "selection": sel_stats,
                    },
                }
                if n_done >= 2:
                    ens_dict = {
                        "weights": [round(float(m_e.get("weight", 1.0 / n_done)), 6) for m_e in member_entries],
                        "beta_geo": (float(ens_cal["beta_geo"]) if ens_cal is not None else 0.0),
                        "members": member_entries,
                    }
                    if ens_id_inv_tau_cpu is not None:
                        torch.save(ens_id_inv_tau_cpu, os.path.join(args.out, "ens_id_inv_tau.pt"))
                        ens_dict["id_inv_tau_ckpt"] = "ens_id_inv_tau.pt"
                    cfg_out["ensemble"] = ens_dict
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)

                loaded_chk = M.load(args.out, device)
                rt_txt = '<|system|>\nTest<|eot_id|>\n<|assistant|>\n<tool_call>{"k":"v"}</tool_call>'
                assert loaded_chk.detokenize(loaded_chk.tokenize(rt_txt)) == rt_txt, "Roundtrip check failed on M.load"
                causal_diff, stateless_diff = EU.verify_loaded_causality_and_stateless(
                    loaded_chk, device, min(T_final, 512 if device.type == "cuda" else 256)
                )
                del loaded_chk
                assert causal_diff <= 1e-3, f"Causality check failed: {causal_diff}"
                assert stateless_diff <= 1e-3, f"Stateless check failed: {stateless_diff}"

                print(
                    f"[done] K={n_done} preset={args.ensemble_preset} steps={tot_steps_all} "
                    f"tok_M={tot_toks_all / 1e6:.1f} clock={clock.total():.2f}s wall={tot_wall:.2f}s "
                    f"unseen={summary_unseen} ens_cal={ens_cal} "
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
        if rank == 0 and tmp_retok_dir and os.path.isdir(tmp_retok_dir):
            try:
                shutil.rmtree(tmp_retok_dir, ignore_errors=True)
            except Exception:
                pass
        if rank == 0 and tmp_raw_src_dir and os.path.isdir(tmp_raw_src_dir):
            try:
                shutil.rmtree(tmp_raw_src_dir, ignore_errors=True)
            except Exception:
                pass
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
