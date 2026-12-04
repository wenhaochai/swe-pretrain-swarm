"""data_ref_v2 trainer: sr-16's data_ref v1 recipe (nanotb/381) on a 12-layer unlooped Inkling 2 Mini with the nanotb/463
kernels (`inkling_attn_fused` SPLIT_FAR, `inkling_attnres_v2`, `inkling_sconv`, `inkling_static_sconv`, `inkling_ckpt`)
+ `SublayerScale(2.0, 0.5)` + `<eos>`-Isolated `SmearGate` + `SystemBodyMacro` `IsoHomoCopyTikTok` + `DualSurface`
+ 396-CTA BF16 SMEM `HomoConj-CE` + `TF-MTP-{2,3}` + ZeRO-1 `ShardedInklingMuonH` (`FBall` + `RowEq-AdamH` + WSD + `Power-EMA` + `SWA` + `1/tau*`)
+ Dataset-Agnostic Pass-Gated `/data/train/extra/` Streaming (`extra_stream.py`).
"""
import os

# Compliance Fix #5: Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton` to avoid GPFS lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Cap Rayon threads before `tokenizers` import to avoid 96-core thrashing during Rust BPE fit
os.environ.setdefault("RAYON_NUM_THREADS", str(min(16, max(2, os.cpu_count() or 8))))

import argparse
import collections
import gc
import glob
import hashlib
import heapq
import json
import math
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor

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
import lexical as LEX
import model as M
import optim_zero1 as OZ
import eval_utils as PS
import source_bytes as SB
try:
    import inkling_sconv
except ImportError:
    inkling_sconv = None
try:
    import inkling_static_sconv
except ImportError:
    inkling_static_sconv = None
try:
    import inkling_ckpt
except ImportError:
    inkling_ckpt = None
try:
    import extra_stream as ES
except ImportError:
    ES = None

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
REPO_RE = re.compile(
    r"(?:^|\s|[\"'(/`])(?:testbed/)?([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+(?:-\d+)?)",
    re.MULTILINE,
)
CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=1024)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--window_pattern", type=str, default="SSSSSL")
    ap.add_argument("--window_schedule", type=str, default="")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--attn_res_block", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--split_checkpoint_loop", type=int, default=1)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3,
                    help="5:1 Full-32K placement: 3=BlockAttnRes l%3==0 boundaries (L3,L9,L15[,L21]), 5=stock (L5,L11,L17[,L23])")
    ap.add_argument("--use_split_band", type=int, default=1,
                    help="unused since data_ref_v2: full layers always split band/far inside inkling_attn_fused (SPLIT_FAR)")
    ap.add_argument("--use_smear", type=int, default=1,
                    help="1=enable <eos>-isolated Pre-Layer-0 SmearGate (sr-11 #07fe188)")
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1,
                    help="1=enable Post-Sublayer Decoupled Gain Rebalancing SublayerScale(2.0, 0.5) (sr-50 #5888509)")
    ap.add_argument("--attn_out_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_out_scale_init", type=float, default=0.5)
    ap.add_argument("--preflight", type=int, default=1)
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
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--wsd_shape", type=str, default="linear",
                    help="WSD decay curve: 'linear' (10:00 UTC owner directive default) or '1msqrt'")
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Sampler: `sr37` (within-repo PPS) or `tmsars` (target-matched stratified anti-repetition)
    ap.add_argument("--sampler_mode", type=str, default="sr37")
    ap.add_argument("--tmsars_res0_rel", type=float, default=0.80)
    ap.add_argument("--tmsars_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--tmsars_dup_rel", type=float, default=0.35)
    ap.add_argument("--tmsars_repo_alpha", type=float, default=0.25)
    ap.add_argument("--adaptive_multi_win", type=int, default=0)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--arg_qmc_win", type=int, default=1,
                    help="1=Weyl QMC <tool_args>-density >T windowing on one_win_per_sess")
    ap.add_argument("--win_local_cats", type=int, default=1,
                    help="1=window-local cat==7/cat==8 recalibration via merged_span_ref.i32")
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--prefix_min_warm", type=int, default=2048,
                    help="Continuation-window hard-zero prefix tokens at 32K (scaled by T/32768)")
    ap.add_argument("--prefix_ramp_end", type=int, default=8192,
                    help="Continuation-window CopySafe linear 0.25->1.00 ramp end at 32K (0=legacy hard sf mask)")
    ap.add_argument("--conj_vocab_complete", type=int, default=1,
                    help="1=Bidirectional 1st+2nd-order RFC-8259 conjugate BPE completion + <tool_call> special strip")
    ap.add_argument("--elide_dead_obs", type=int, default=1,
                    help="1=band-safe 4-gram dead <tool_response> elision on primary train docs (holdout & extra stay 100%% raw)")
    ap.add_argument("--elide_keep_side", type=int, default=1028,
                    help="Token protection radius around non-dead & rare 4-gram antecedents (> rel_extent=1024)")
    ap.add_argument("--elide_min_run", type=int, default=1024,
                    help="Minimum contiguous protected-interior dead run to elide")
    ap.add_argument("--elide_k", type=int, default=4)
    ap.add_argument("--elide_max_occ", type=int, default=2)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.94)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.25)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--pre_retok_res1_first", type=int, default=1,
                    help="1=join overlapped metadata before retok/pretag to keep all res==1 + diverse res==0 reserve")
    ap.add_argument("--pre_retok_res0_ratio", type=float, default=0.12,
                    help="Max res==0 token budget as fraction of res==1 tokens (uncovered repos first, then target-lang clean)")
    ap.add_argument("--uninvert_sampler", type=int, default=1,
                    help="1=drop /mean_q[repo] inversion in compute_selection_plan so res0_rel applies to res0-only repos")
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    ap.add_argument("--sub10_proxy", type=int, default=0,
                    help="1=train strictly on canonical [B][15m-sub10] subset: sha1(repo_key).hexdigest().endswith('0')")
    # Zero-stall async /data/train/extra/ streaming with pass-gated start & WSD cooldown back to 100% /data/train
    ap.add_argument("--extra_enable", type=int, default=1,
                    help="1=enable zero-stall async /data/train/extra/ streaming with WSD anneal to 0.0 before cooldown/SWA")
    ap.add_argument("--extra_subsets", type=str, default="auto")
    ap.add_argument("--extra_start_frac", type=float, default=0.12)
    ap.add_argument("--extra_ramp_frac", type=float, default=0.06)
    ap.add_argument("--extra_p_max", type=float, default=0.40)
    ap.add_argument("--extra_anneal_start", type=float, default=0.70)
    ap.add_argument("--extra_anneal_end", type=float, default=0.77)
    ap.add_argument("--extra_workers", type=int, default=2)
    ap.add_argument("--extra_stride", type=int, default=2)
    ap.add_argument("--extra_require_res1", type=int, default=1)
    ap.add_argument("--extra_require_think", type=int, default=1)
    ap.add_argument("--fball_final_scale", type=float, default=1.0,
                    help="Norm-preserving ShardedInklingMuonH final radius (1.0 per 10:00 UTC owner directive)")
    ap.add_argument("--use_in_surface", type=int, default=1,
                    help="1=enable compile-away 4-channel DualSurface input embedding (`InSurface`)")
    ap.add_argument("--use_surf_head", type=int, default=1,
                    help="1=enable compile-away 4-channel DualSurface lm_head (`SurfHead`)")
    ap.add_argument("--head_row_eq", type=float, default=0.15,
                    help="RowEq-AdamH radial restoring strength on token-private lm_head slice (0=off)")
    # True Copy-Homomorphic Repo-Dispersed SuperBPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--superbpe_t", type=float, default=0.85,
                    help="Stage-1 pretokenized vocab fraction for True Copy-Homomorphic SuperBPE (0<t<1 enables; >=1 off)")
    ap.add_argument("--superbpe_s2_mb", type=float, default=2.2,
                    help="Stage-2 repo-dispersed SuperBPE text budget in MB")
    ap.add_argument("--superbpe_repo_df", type=int, default=3,
                    help="Minimum distinct repos per Stage-1 token eligible for Stage-2 superword merges")
    ap.add_argument("--superbpe_repo_cap", type=int, default=2,
                    help="Per-repo duplicate segment cap in Stage-2 SuperBPE corpus")
    ap.add_argument("--superbpe_max_bytes", type=int, default=20,
                    help="Max UTF-8 byte length of Stage-2 superword tokens")
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.50)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.08)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.04)
    ap.add_argument("--anneal_start", type=float, default=0.60)
    ap.add_argument("--anneal_end", type=float, default=0.77)
    ap.add_argument("--anneal_min", type=float, default=0.03)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    # Group B Anti-Memorization Regularization + Shard-Local Dense SWA/Dual-EMA (pure Hyperball trunk)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--h_drop", type=float, default=0.0)
    ap.add_argument("--mlp_drop", type=float, default=0.0)
    ap.add_argument("--drop_path", type=float, default=0.0)
    ap.add_argument("--drop_anneal_start", type=float, default=0.82)
    ap.add_argument("--z_loss", type=float, default=0.0,
                    help="Fused SM90 CE Logit Z-Loss coefficient (0.0 for <=1-epoch 60m runs per DEAD_ENDS)")
    ap.add_argument("--neftune_eta", type=float, default=0.0,
                    help="Length-invariant RMS NEFTune noise scale annealed linearly to 0 at --neftune_anneal_end")
    ap.add_argument("--neftune_anneal_end", type=float, default=0.56)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--muon_wd", type=float, default=0.0)
    ap.add_argument("--head_wd", type=float, default=0.0)
    ap.add_argument("--wd_efolds_per_epoch", type=float, default=0.0)
    ap.add_argument("--wd_emb_mult", type=float, default=2.0)
    ap.add_argument("--anneal_min_dead", type=float, default=0.02)
    ap.add_argument("--anneal_min_src", type=float, default=0.05)
    ap.add_argument("--win_jitter", type=int, default=0)
    ap.add_argument("--phase2_frac", type=float, default=0.0)
    ap.add_argument("--p1_tier_a_frac", type=float, default=1.0)
    ap.add_argument("--p1_res0_rel", type=float, default=0.60)
    ap.add_argument("--p1_dup_rel", type=float, default=0.45)
    ap.add_argument("--p1_repo_alpha", type=float, default=0.35)
    ap.add_argument("--p1_one_win", type=int, default=0)
    ap.add_argument("--swa_k", type=int, default=0)
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa_late_start", type=float, default=0.88)
    ap.add_argument("--ema_every", type=int, default=4)
    ap.add_argument("--ema_start", type=float, default=0.77)
    ap.add_argument("--ema_beta_fast", type=float, default=0.94)
    ap.add_argument("--ema_beta_slow", type=float, default=0.98)
    ap.add_argument("--power_ema_gamma", type=float, default=2.50,
                    help="If >0, exact finite-sample EDM2 Power-EMA weight m^gamma over post-extra cooldown snapshots")
    ap.add_argument("--gap_probe_docs", type=int, default=48)
    ap.add_argument("--eval_curve", type=int, default=0,
                    help="1=enable mid-training [0.25,0.50,0.75] gap_probe curve; 0=skip mid-run evals in speedrun")
    ap.add_argument("--fold_val_temp", type=int, default=1)
    ap.add_argument("--val_res1_only", type=int, default=1)
    ap.add_argument("--paired_suite", type=str, default="")
    ap.add_argument("--b1_layers", type=int, default=16)
    ap.add_argument("--b1_hidden", type=int, default=768)
    ap.add_argument("--b1_mlp_dim", type=int, default=1536)
    ap.add_argument("--b1_batch", type=int, default=2)
    ap.add_argument("--b1_subset_src_toks", type=int, default=54000000)
    ap.add_argument("--b1_val_docs", type=int, default=160)
    ap.add_argument("--b1_train_probe_docs", type=int, default=80)
    ap.add_argument("--b1_arm_train_s", type=float, default=490.0)
    ap.add_argument("--b1_post_reserve_s", type=float, default=150.0)
    ap.add_argument("--b1_arm_ids", type=str, default="")
    ap.add_argument("--holdout_docs", type=int, default=160)
    ap.add_argument("--post_reserve_s", type=float, default=28.0)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--m1_layers", type=int, default=16)
    ap.add_argument("--m1_hidden", type=int, default=0)
    ap.add_argument("--m1_mlp_dim", type=int, default=3072)
    ap.add_argument("--m1_heads", type=int, default=0)
    ap.add_argument("--m1_kv_heads", type=int, default=0)
    ap.add_argument("--m1_head_dim", type=int, default=0)
    ap.add_argument("--m1_window_schedule", type=str, default="1024,4096,-1,2048,8192,-1")
    ap.add_argument("--m1_seed_delta", type=int, default=1337)
    ap.add_argument("--m1_frac", type=float, default=0.48)
    ap.add_argument("--m1_lr_mult", type=float, default=0.0)
    ap.add_argument("--target_train_wall", type=float, default=790.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, re, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=8<<20) as s:
            while True:
                buf = s.read(8<<20)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with open(file_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            buf = fp.read(4194304)
            if not buf:
                tail = dec.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = dec.decompress(buf)
                if out:
                    yield out
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    buf = b""

first_line = bytearray()
for u in iter_chunks(path):
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

if not first_line:
    sys.exit(2)

t_idx = first_line.find(b'"text":')
if t_idx < 0:
    t_idx = first_line.find(b'"messages":')
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 1024) else first_line[:1024])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 1024)
)

rows = []
def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    ml = re_lang.search(hdr)
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lk = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ml else ""
    sk = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\t{sk}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        clen = len(chunk)
        while pos < clen:
            if need_hdr:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 1024:
                        need_hdr = False
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
    if hdr_buf:
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        while True:
            nl = chunk.find(b"\n", pos)
            if nl < 0:
                line_buf.extend(chunk[pos:])
                break
            line_buf.extend(chunk[pos:nl])
            if line_buf:
                d = json.loads(line_buf)
                rv = d.get("resolved")
                rvi = -1 if rv is None else int(bool(rv))
                rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
                ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
                lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
                sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
        sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""

class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 150.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = self._find_source()
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def join(self):
        if self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        try:
            rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                self.error = f"timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
            langs = [""] * self.expected_n
            srcs = [""] * self.expected_n
            n_read = 0
            with open(self._tmp_path, "r", encoding="utf-8") as f:
                for line in f:
                    if n_read >= self.expected_n:
                        n_read += 1
                        break
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        try:
                            res_arr[n_read] = int(parts[0])
                        except ValueError:
                            res_arr[n_read] = -1
                        repos[n_read] = parts[1]
                        insts[n_read] = parts[2]
                        if len(parts) >= 5:
                            langs[n_read] = parts[3]
                            srcs[n_read] = parts[4]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs, srcs)
            return self.result, time.perf_counter() - self._t0, None
        except Exception as exc:
            self.error = str(exc)
            return None, time.perf_counter() - self._t0, self.error
        finally:
            self.elapsed_s = time.perf_counter() - self._t0
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass


# ----------------------------------------------------------------------- runtime-adaptive CopyTikTok fitting & retok
def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class SourceDecoder:
    """Fast byte-exact decoder for the source tokens.bin + tokenizer.json (100% dataset-agnostic)."""

    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(
            max(vocab.values()) if vocab else 0,
            max(spec_b.keys()) if spec_b else 0,
        )
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self._packed = SB.PackedBytes(pb)
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        return self._packed.text(toks[lo:hi]), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


# True Copy-Homomorphic Stage-1 (CamelCase + single-digit + isolated `{`, zero indent/quote swallowing)
# and Stage-2 SuperBPE regexes (100% compatible with frozen `model.py` CopyTikTok `pat_str`).
TRUE_ISO_CAMEL_S1_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|'
    r'(?:\\\\["\'\\])+|(?:\\["\'\\])+|\\u[0-9a-fA-F]{4}|'
    r'\{|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\{\p{L}\p{N}\\]?[\p{Lu}][\p{Ll}]+|'
    r'[^\r\n\t"\{\p{L}\p{N}\\]?[\p{Ll}]+|'
    r'[^\r\n\t"\{\p{L}\p{N}\\]?[\p{Lu}]+|'
    r'[^\r\n\t"\{\p{L}\p{N}\\]?\p{L}+|'
    r'\p{N}|'
    r' ?[^\s\\\p{L}\p{N}"\{]+|["\\]+|[\r\n]+|\t+| +|\s+'
)
TRUE_ISO_SUPERBPE_LBRACE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|'
    r'(?:\\\\["\'\\])+|(?:\\["\'\\])+|\\u[0-9a-fA-F]{4}|'
    r'\{|'
    r'["\\]+|[\r\n]+|\t+|[^\r\n\t"\\\{]{1,256}'
)
_TRUE_SUPERBPE_BARRIER_RE = re.compile(
    r'(?:[\r\n]+ *[0-9]{1,6}\t|(?:\\\\[nrt])+|(?:\\[nrt])+|'
    r'(?:\\\\["\'\\])+|(?:\\["\'\\])+|\\u[0-9a-fA-F]{4}|'
    r'\{|["\\]+|[\r\n]+|\t+)'
)
_SUPERBPE_FORBID_BYTES = frozenset((9, 10, 13, 34, 92, 123))


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    extra_gz_paths=None,
    extra_tool_renames=None,
    conj_complete: bool = True,
    superbpe_t: float = 0.85,
    superbpe_s2_mb: float = 2.2,
    superbpe_repo_df: int = 3,
    superbpe_repo_cap: int = 2,
    superbpe_max_bytes: int = 20,
) -> M.CopyTikTok:
    """Fits a lossless True Copy-Homomorphic Repo-Dispersed SuperBPE tokenizer strictly on `--data/train` ONLY.

    Pass 1 accepts <=1 slice per unique path-extracted repo hash; rejected duplicates go into `overflow`
    so remaining budget up to `max_mb` fills with zero extra decoding. Samples 95% post-system contiguous
    `slice_toks` slices (5% prefixes) plus up to `tc_frac` raw `<tool_call>` spans.
    When `0 < superbpe_t < 1`, Stage 1 runs CamelCase+d1 + bidirectional 1st/2nd-order RFC-8259 conjugate
    completion up to `t * n_bpe`, and Stage 2 adds repo-dispersed (`repo_df >= 3`) cross-word superwords
    strictly inside copy-homomorphic barriers (`TRUE_ISO_SUPERBPE_LBRACE_PAT`).
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts = []
    text_repos = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif k_i % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
            else:
                sys_end = 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = _extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            text_repos.append(rh)
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append((s, rh))

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s, rh in overflow:
            texts.append(s)
            text_repos.append(rh)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans = []
    tc_span_repos = []
    tc_bytes = 0
    if tc_budget > 0:
        for s, rh in zip(texts, text_repos):
            pos_tc = 0
            while tc_bytes < tc_budget:
                p0 = s.find("<tool_call>", pos_tc)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                span = s[p0:p1 + 12]
                tc_spans.append(span)
                tc_span_repos.append(rh)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[:min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    # Discover repeated complete system bodies across /data/train (+ runtime-discovered extra subsets) BEFORE
    # building BPE chunks so BPE merges are not wasted on system-prompt boilerplate (pure static BPE macro, 0 cache/copy).
    from collections import Counter as _Counter
    sys_counts = _Counter()
    sys_sample_texts = []
    for idx in cand_idxs[:128]:
        lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if src_dec.eot_id is None:
            continue
        ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
        if len(ends):
            pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
            if pref.startswith(M.SYSTEM_HEADER):
                body = pref[len(M.SYSTEM_HEADER):]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < 4:
                        sys_sample_texts.append(pref + "<|eot_id|>\nhello")
    if extra_gz_paths and ES is not None:
        eot_s = "<|eot_id|>"
        hdr_s = M.SYSTEM_HEADER
        renames_by_path = extra_tool_renames or {}
        for gz_p in extra_gz_paths:
            rmap = renames_by_path.get(gz_p)
            for raw_ln in ES._sample_gz_lines(gz_p, max_lines=16):
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                txt = rec.get("text") if isinstance(rec, dict) else None
                if not isinstance(txt, str) or not txt:
                    continue
                if rmap:
                    txt = ES._apply_tool_rename(txt, rmap)
                p_hdr = txt.find(hdr_s, 0, 128)
                if p_hdr < 0:
                    continue
                b0 = p_hdr + len(hdr_s)
                b1 = txt.find(eot_s, b0, b0 + 32768)
                if b1 < 0:
                    continue
                body = txt[b0:b1]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < 8:
                        sys_sample_texts.append(hdr_s + body + eot_s + "\nhello")
    bodies = [body for body, n in sys_counts.most_common(8) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        for bd in bodies:
            if bd in sc:
                sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        if conj_complete:
            sc = span
            for bd in bodies:
                if bd in sc:
                    sc = sc.replace(bd, "\n")
            for st in specials:
                if st in sc:
                    sc = sc.replace(st, "\n")
            if sc:
                chunks.append(sc)
        else:
            chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    use_superbpe = bool(0.0 < float(superbpe_t) < 0.999 and n_bpe >= 1024)
    s1_pat = TRUE_ISO_CAMEL_S1_PAT if use_superbpe else pat_str
    v1_target = max(512, min(n_bpe - 256, int(round(n_bpe * float(superbpe_t))))) if use_superbpe else n_bpe
    conj_reserve = (min(512, max(64, (v1_target - 256) // 32)) if (conj_complete and v1_target >= 512) else 0)
    n_bpe_train = min(n_bpe + conj_reserve, v1_target + conj_reserve + 512) if use_superbpe else (n_bpe + conj_reserve)
    n_bpe_init = max(256, v1_target - conj_reserve)

    pre_split = pre_tokenizers.Split(Regex(s1_pat), behavior="isolated", invert=False)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_split,
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe_train,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    merges_all = rt["model"]["merges"]
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    m_cursor = 0
    while m_cursor < len(merges_all) and nxt < n_bpe_init:
        m = merges_all[m_cursor]
        m_cursor += 1
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    if conj_reserve > 0 and nxt < v1_target:
        # Bidirectional 1st+2nd-order RFC-8259 conjugate BPE synthesis (credits sr-24 #b4c15558)
        def _rfc8259_unescape(b_in: bytes):
            if 92 not in b_in:
                return None
            out = bytearray()
            i_c, n_c, chg = 0, len(b_in), False
            while i_c < n_c:
                ch = b_in[i_c]
                if ch == 92 and i_c + 1 < n_c:
                    nx = b_in[i_c + 1]
                    if nx == 92:
                        out.append(92); i_c += 2; chg = True; continue
                    if nx == 34:
                        out.append(34); i_c += 2; chg = True; continue
                    if nx == 110:
                        out.append(10); i_c += 2; chg = True; continue
                    if nx == 114:
                        out.append(13); i_c += 2; chg = True; continue
                    if nx == 116:
                        out.append(9); i_c += 2; chg = True; continue
                out.append(ch)
                i_c += 1
            if not chg:
                return None
            raw_out = bytes(out)
            return raw_out if M.rfc8259_escape_bytes(raw_out) == b_in else None

        def _bpe_piece_local(piece: bytes, ranks: dict) -> list:
            parts = [bytes([b]) for b in piece]
            while len(parts) > 1:
                best_r = 1 << 30
                best_i = -1
                for i_p in range(len(parts) - 1):
                    r_p = ranks.get(parts[i_p] + parts[i_p + 1])
                    if r_p is not None and r_p < best_r:
                        best_r = r_p
                        best_i = i_p
                if best_i < 0:
                    break
                parts[best_i] = parts[best_i] + parts[best_i + 1]
                del parts[best_i + 1]
            return parts

        def _try_synth_conj(target_b: bytes, cur_nxt: int) -> int:
            if not target_b or target_b in mergeable_ranks or len(target_b) > 48:
                return cur_nxt
            try:
                s_tgt = target_b.decode("utf-8")
            except UnicodeDecodeError:
                return cur_nxt
            if len(pre_split.pre_tokenize_str(s_tgt)) != 1:
                return cur_nxt
            parts = _bpe_piece_local(target_b, mergeable_ranks)
            if len(parts) < 2 or cur_nxt + (len(parts) - 1) > v1_target:
                return cur_nxt
            cur_b = parts[0]
            for p_b in parts[1:]:
                cur_b = cur_b + p_b
                if cur_b not in mergeable_ranks:
                    mergeable_ranks[cur_b] = cur_nxt
                    cur_nxt += 1
            return cur_nxt

        base_items = sorted(mergeable_ranks.items(), key=lambda kv: kv[1])
        for raw_b, _ in base_items:
            if nxt >= v1_target:
                break
            if len(raw_b) < 1 or len(raw_b) > 32 or M._RE_GUTTER_BYTES.match(raw_b) is not None:
                continue
            if 92 in raw_b:
                pre_b = _rfc8259_unescape(raw_b)
                if pre_b is not None and M._RE_GUTTER_BYTES.match(pre_b) is None:
                    nxt = _try_synth_conj(pre_b, nxt)
            if any(c in raw_b for c in (9, 10, 13, 34, 92)):
                b_esc = M.rfc8259_escape_bytes(raw_b)
                if b_esc != raw_b:
                    nxt = _try_synth_conj(b_esc, nxt)

        if nxt < v1_target:
            cur_items = sorted(mergeable_ranks.items(), key=lambda kv: kv[1])
            for b_seq, _ in cur_items:
                if nxt >= v1_target:
                    break
                if len(b_seq) < 1 or len(b_seq) > 24 or M._RE_GUTTER_BYTES.match(b_seq) is not None:
                    continue
                b_esc1 = M.rfc8259_escape_bytes(b_seq)
                if b_esc1 != b_seq and b_esc1 in mergeable_ranks:
                    b_esc2 = M.rfc8259_escape_bytes(b_esc1)
                    if b_esc2 != b_esc1:
                        nxt = _try_synth_conj(b_esc2, nxt)

    while m_cursor < len(merges_all) and nxt < v1_target:
        m = merges_all[m_cursor]
        m_cursor += 1
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ba = bytes(u2b[c] for c in a)
        bb = bytes(u2b[c] for c in b)
        ab = ba + bb
        if ba in mergeable_ranks and bb in mergeable_ranks and ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    eff_pat_str = s1_pat
    n_sw_added = 0
    if use_superbpe and nxt < n_bpe:
        # Stage-2 Repo-Dispersed Copy-Safe SuperBPE via Plane-2 Unicode (`0x20000 + tid`) in Rust `tokenizers.BPE`
        s2_budget = int(max(0.25, float(superbpe_s2_mb)) * 1024 * 1024)
        s2_tc_budget = int(s2_budget * 0.35)
        s2_cap = max(1, int(superbpe_repo_cap))
        s2_max_b = max(8, int(superbpe_max_bytes))

        s2_segs = []  # list[(seg_str, repo_hash)]
        repo_seg_cnt = {}
        s2_bytes = 0
        for s, rh in zip(texts, text_repos):
            if s2_bytes >= s2_budget:
                break
            sc = s
            for bd in bodies:
                if bd in sc:
                    sc = sc.replace(bd, "\n")
            for st in specials:
                if st in sc:
                    sc = sc.replace(st, "\n")
            for seg in _TRUE_SUPERBPE_BARRIER_RE.split(sc):
                if len(seg) < 4:
                    continue
                if len(seg) > 256:
                    seg = seg[:256]
                if rh != 0:
                    key = (rh, seg)
                    c_k = repo_seg_cnt.get(key, 0)
                    if c_k >= s2_cap:
                        continue
                    repo_seg_cnt[key] = c_k + 1
                s2_segs.append((seg, rh))
                s2_bytes += len(seg)
                if s2_bytes >= s2_budget:
                    break

        s2_tc_bytes = 0
        for span, rh in zip(tc_spans, tc_span_repos):
            if s2_tc_bytes >= s2_tc_budget:
                break
            sc = span
            for bd in bodies:
                if bd in sc:
                    sc = sc.replace(bd, "\n")
            for st in specials:
                if st in sc:
                    sc = sc.replace(st, "\n")
            for seg in _TRUE_SUPERBPE_BARRIER_RE.split(sc):
                if len(seg) < 4:
                    continue
                if len(seg) > 256:
                    seg = seg[:256]
                s2_segs.append((seg, rh))
                s2_tc_bytes += len(seg)
                if s2_tc_bytes >= s2_tc_budget:
                    break

        if len(s2_segs) >= 32:
            import tiktoken as _tk
            seg_repo_w = {}
            for idx_seg, (seg, rh) in enumerate(s2_segs):
                r_key = rh if rh != 0 else (-(idx_seg + 1))
                d_r = seg_repo_w.get(seg)
                if d_r is None:
                    seg_repo_w[seg] = {r_key: 1}
                else:
                    d_r[r_key] = d_r.get(r_key, 0) + 1
            all_segs = list(seg_repo_w.keys())
            enc_s1 = _tk.Encoding(
                name="s1_superbpe",
                pat_str=s1_pat,
                mergeable_ranks=dict(mergeable_ranks),
                special_tokens={},
            )
            n_tk_thr = min(16, max(2, os.cpu_count() or 4))
            seqs_s1 = enc_s1.encode_ordinary_batch(all_segs, num_threads=n_tk_thr)
            inv_s1 = {r: b for b, r in mergeable_ranks.items()}
            tok_repos = {}
            uniq_s2_repos = set()
            for seg, ids_s in zip(all_segs, seqs_s1):
                if len(ids_s) < 2:
                    continue
                r_keys = seg_repo_w[seg].keys()
                uniq_s2_repos.update(r_keys)
                for tid in set(ids_s):
                    if tid < nxt:
                        s_r = tok_repos.get(tid)
                        if s_r is None:
                            tok_repos[tid] = set(r_keys)
                        elif len(s_r) < int(superbpe_repo_df):
                            s_r.update(r_keys)

            eff_df = int(superbpe_repo_df) if len(uniq_s2_repos) >= max(4, 2 * int(superbpe_repo_df)) else 1
            elig_tids = {
                tid for tid, s_r in tok_repos.items()
                if len(s_r) >= eff_df
                and tid in inv_s1
                and not any(c in _SUPERBPE_FORBID_BYTES for c in inv_s1[tid])
            }
            if len(elig_tids) >= 64:
                p2_runs = []
                p2_alpha = set()
                for seg, ids_s in zip(all_segs, seqs_s1):
                    if len(ids_s) < 2:
                        continue
                    fw = sum(seg_repo_w[seg].values())
                    parts = []
                    cur_run = []
                    for tid in ids_s:
                        if tid in elig_tids:
                            ch = chr(0x20000 + tid)
                            cur_run.append(ch)
                            p2_alpha.add(ch)
                        else:
                            if len(cur_run) >= 2:
                                parts.append("".join(cur_run))
                            cur_run = []
                    if len(cur_run) >= 2:
                        parts.append("".join(cur_run))
                    if parts:
                        ln = " ".join(parts)
                        for _ in range(fw):
                            p2_runs.append(ln)

                if len(p2_runs) >= 32:
                    n_s2_need = n_bpe - nxt
                    tok2 = Tokenizer(models.BPE())
                    tok2.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
                    tr2 = trainers.BpeTrainer(
                        vocab_size=len(p2_alpha) + n_s2_need + 512,
                        min_frequency=3,
                        special_tokens=[],
                        initial_alphabet=sorted(p2_alpha),
                        show_progress=False,
                    )
                    tok2.train_from_iterator(p2_runs, trainer=tr2)
                    rt2 = json.loads(tok2.to_str())
                    p2_merges = rt2["model"]["merges"]
                    sym_to_bytes = {chr(0x20000 + tid): inv_s1[tid] for tid in elig_tids}
                    for m in p2_merges:
                        if nxt >= n_bpe:
                            break
                        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
                        ba = sym_to_bytes.get(a)
                        bb = sym_to_bytes.get(b)
                        if ba is None or bb is None:
                            continue
                        ab = ba + bb
                        if len(ab) > s2_max_b:
                            continue
                        if any(c in _SUPERBPE_FORBID_BYTES for c in ab):
                            continue
                        if ba in mergeable_ranks and bb in mergeable_ranks and ab not in mergeable_ranks:
                            mergeable_ranks[ab] = nxt
                            sym_to_bytes[a + b] = ab
                            nxt += 1
                            n_sw_added += 1
                    if n_sw_added > 0:
                        eff_pat_str = TRUE_ISO_SUPERBPE_LBRACE_PAT

    while m_cursor < len(merges_all) and nxt < n_bpe:
        m = merges_all[m_cursor]
        m_cursor += 1
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ba = bytes(u2b[c] for c in a)
        bb = bytes(u2b[c] for c in b)
        ab = ba + bb
        if ba in mergeable_ranks and bb in mergeable_ranks and ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=eff_pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )
    if use_superbpe:
        print(
            f"[SuperBPE] t={superbpe_t:.2f} v1={v1_target} sw_added={n_sw_added} "
            f"sys_macros={len(bodies)} vocab={vocab_size} pat={'LBRACE_SUPER' if n_sw_added > 0 else 'CAMEL_S1'}",
            flush=True,
        )

    for s in list(texts[:min(8, len(texts))]) + sys_sample_texts:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        ids_np = ctok.encode_to_numpy(s).tolist()
        assert ids_np == ids, "CopyTikTok encode_to_numpy mismatch!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 4.5) + (4 << 30)  # room for merged.u16 + elided.u16 + merged_cats.u8 + span_ref.i32
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def _select_pre_retok_res1_first(src_offs: np.ndarray, raw_meta, res0_ratio: float = 0.12):
    """Data-only runtime pre-retokenization quality filter (Section 1.2 compliant, zero hardcoded constants).

    Keeps 100% of `resolved==1` sessions plus a capped diverse `resolved==0` reserve (default 12% of `res==1`
    token mass): Priority A preserves 100% repo breadth (1 shortest clean `res==0` per zero-`res==1` repo),
    Priority B fills remaining reserve matching empirical `P(lang | res==1)` with clean non-bloated unique
    instances. Gracefully no-ops if metadata is unavailable or `resolved==1` share is outside (0.05, 0.95).
    """
    n_tot = len(src_offs)
    if n_tot < 16 or raw_meta is None:
        return None, {"applied": False}
    lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    res_f, repos_f, insts_f, langs_f, _ = raw_meta
    if len(res_f) != n_tot:
        return None, {"applied": False}
    valid_m = (res_f >= 0)
    p_r1 = float(np.mean(res_f[valid_m] == 1)) if np.any(valid_m) else 0.0
    if int(valid_m.sum()) < int(0.5 * n_tot) or not (0.05 < p_r1 < 0.95):
        return None, {"applied": False}

    r1_idx = [i for i in range(n_tot) if res_f[i] == 1]
    if len(r1_idx) < 8:
        return None, {"applied": False}
    r1_toks = int(lens[r1_idx].sum())
    r1_repos = {repos_f[i] for i in r1_idx if repos_f[i]}
    r1_insts = {insts_f[i] for i in r1_idx if insts_f[i]}

    by_inst_r0 = {}
    no_inst_r0 = []
    for i in range(n_tot):
        if res_f[i] != 0:
            continue
        inst = insts_f[i]
        if inst:
            if inst in r1_insts:
                continue
            prev = by_inst_r0.get(inst)
            if prev is None or lens[i] < lens[prev]:
                by_inst_r0[inst] = i
        else:
            no_inst_r0.append(i)
    r0_cands = list(by_inst_r0.values()) + no_inst_r0

    tok_budget = int(round(max(0.0, float(res0_ratio)) * float(r1_toks)))
    kept_r0 = []
    used_toks = 0
    used_set = set()

    # Priority A: 1 shortest clean res==0 doc for each repo with zero res==1 docs
    by_uncov_repo = {}
    for i in r0_cands:
        rk = repos_f[i]
        if rk and rk not in r1_repos:
            prev = by_uncov_repo.get(rk)
            if prev is None or lens[i] < lens[prev]:
                by_uncov_repo[rk] = i
    uncov_list = sorted(by_uncov_repo.values(), key=lambda i: int(lens[i]))
    for i in uncov_list:
        if used_toks >= tok_budget:
            break
        kept_r0.append(i)
        used_set.add(i)
        used_toks += int(lens[i])

    # Priority B: fill remaining res==0 reserve matching P(lang | res==1), preferring clean non-bloated trajectories
    if used_toks < tok_budget:
        r1_lang_toks = collections.Counter()
        for i in r1_idx:
            r1_lang_toks[langs_f[i] or "__unk__"] += int(lens[i])
        tot_l = max(1, sum(r1_lang_toks.values()))
        rem_by_lang = collections.defaultdict(list)
        for i in r0_cands:
            if i not in used_set:
                rem_by_lang[langs_f[i] or "__unk__"].append(i)
        med_r1 = float(np.median(lens[r1_idx]))
        target_len = 0.75 * med_r1
        for lst in rem_by_lang.values():
            lst.sort(key=lambda i: (abs(float(lens[i]) - target_len), i))
        rem_budget = tok_budget - used_toks
        for lg, ltok in r1_lang_toks.most_common():
            lg_bud = int(round(rem_budget * (ltok / tot_l)))
            lg_used = 0
            for i in rem_by_lang.get(lg, []):
                if lg_used >= lg_bud or used_toks >= tok_budget:
                    break
                kept_r0.append(i)
                used_set.add(i)
                lg_used += int(lens[i])
                used_toks += int(lens[i])

    keep_idx = np.sort(np.asarray(r1_idx + kept_r0, dtype=np.int64))
    all_repos = {r for r in repos_f if r}
    kept_repos = {repos_f[i] for i in keep_idx if repos_f[i]}
    tot_orig = max(1, int(lens.sum()))
    tot_kept = max(1, int(lens[keep_idx].sum()))
    return keep_idx, {
        "applied": True,
        "n_orig": int(n_tot),
        "n_kept": int(len(keep_idx)),
        "n_r1": int(len(r1_idx)),
        "n_r0": int(len(kept_r0)),
        "tok_orig_B": round(tot_orig / 1e9, 4),
        "tok_kept_B": round(tot_kept / 1e9, 4),
        "retok_frac": round(tot_kept / tot_orig, 4),
        "r1_tok_share": round(r1_toks / tot_kept, 4),
        "repos_kept": int(len(kept_repos)),
        "repos_orig": int(len(all_repos)),
    }


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_total, 24)
            cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            ctok.encode_batch(cal_texts, num_threads=threads_per_rank)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
            if est_wall_s <= args.retok_max_s:
                n_use = n_total
            else:
                frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                n_use = min(n_total, max(1, int(round(n_total * frac))))
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
        meta = [tmp_dir, int(n_use), float(cal_mb_s)]
    else:
        meta = [None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )

    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 128
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    enc_pool = None
    if SB._HAS_PA and SB.pa is not None:
        try:
            if SB.pa.cpu_count() < threads_per_rank:
                SB.pa.set_cpu_count(threads_per_rank)
        except Exception:
            pass
    if use_enc_np:
        from concurrent.futures import ThreadPoolExecutor
        enc_pool = ThreadPoolExecutor(max_workers=threads_per_rank)
        def _dec_enc_one_np(doc_idx):
            s, hb, he = src_dec.decode_body(src_toks, int(src_offs[doc_idx, 0]), int(src_offs[doc_idx, 1]))
            return ctok.encode_to_numpy(s), hb, he

    try:
        with open(shard_path, "wb") as f_sh:
            for i0 in range(0, len(my_docs), bs_enc):
                batch_idx = my_docs[i0:i0 + bs_enc]
                if use_enc_np:
                    dec_enc_list = list(enc_pool.map(_dec_enc_one_np, batch_idx))
                else:
                    texts = []
                    flags = []
                    for idx in batch_idx:
                        s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                        texts.append(s)
                        flags.append((hb, he))
                    enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
                    dec_enc_list = [(ids, hb, he) for ids, (hb, he) in zip(enc_list, flags)]
                parts = []
                for ids, hb, he in dec_enc_list:
                    n_ids = len(ids)
                    n_i = n_ids + int(hb) + int(he)
                    arr = np.empty(n_i, dtype=np.uint16)
                    pos = 0
                    if hb:
                        arr[0] = bos_id
                        pos = 1
                    if n_ids > 0:
                        arr[pos:pos + n_ids] = ids
                        pos += n_ids
                    if he:
                        arr[pos] = eos_id
                    parts.append(arr)
                    my_lens.append(n_i)
                if parts:
                    f_sh.write(np.concatenate(parts).tobytes())
    finally:
        if enc_pool is not None:
            enc_pool.shutdown(wait=True)

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_path = os.path.join(tmp_dir, "merged.u16")

    if rank == 0:
        with open(merged_path, "wb") as f_m:
            f_m.truncate(total_toks * 2)
    if use_ddp:
        dist.barrier()

    byte_off = sum(shard_toks[:rank]) * 2
    if shard_toks[rank] > 0:
        fd_out = os.open(merged_path, os.O_WRONLY)
        try:
            with open(shard_path, "rb") as f_in:
                cur_off = byte_off
                while True:
                    buf = f_in.read(16 << 20)
                    if not buf:
                        break
                    os.pwrite(fd_out, buf, cur_off)
                    cur_off += len(buf)
        finally:
            os.close(fd_out)
    try:
        os.unlink(shard_path)
    except OSError:
        pass

    if use_ddp:
        dist.barrier()

    flat_lens = np.concatenate([np.asarray(ls, dtype=np.int64) for ls in all_lens if ls])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    new_toks = np.memmap(merged_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    elapsed = time.perf_counter() - t0
    return new_toks, new_offs, doc_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(elapsed, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 2),
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
    }


# --------- exact 9-category escape-aware prequential + hindsight copy-source tagger (`merged_cats.u8`)
_TC_PROBE_B = re.compile(rb"<tool_call>")


class ToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices.

    Categories (`0..8`):
      0: `tool_dead`  (<tool_response> tokens never reused in later tool_args)
      1: `sys`        (system header/prompt)
      2: `user`       (user prompt)
      3: `think_dead` (<think> tokens never reused in later tool_args)
      4: `reply`      (assistant natural-language reply outside <think>/<tool_call>)
      5: `tc_shell`   (<tool_call> JSON envelope outside arguments payload)
      6: `args_synth` (novel tool_args token whose 2-gram was NOT seen earlier raw or RFC-8259-escaped)
      7: `args_copy`  (copied tool_args token whose 2-gram WAS seen earlier raw or RFC-8259-escaped)
      8: `copy_src`   (<tool_response> or <think> antecedent token matched by a strictly later tool_args 2-gram)
    """

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_obj = np.asarray(tok.pb, dtype=object)
        self.pb_lens = tok.pb_lens
        try:
            import pyarrow as _pa
            import pyarrow.compute as _pc
            self._pa = _pa
            self._pc = _pc
            self._pa_table = SB.PackedBytes(self.pb).table
        except Exception:
            self._pa = None
            self._pc = None
            self._pa_table = None
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    def _gather_raw_bytes(self, body_ids: np.ndarray):
        if self._pa_table is not None:
            idx = np.ascontiguousarray(body_ids, dtype=np.uint32)
            keys = self._pa.Array.from_buffers(self._pa.uint32(), len(idx), [None, self._pa.py_buffer(idx)])
            values = self._pc.take(self._pa_table, keys, boundscheck=False)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            return memoryview(data)[:end], values
        return b"".join(self.pb_obj[body_ids].tolist()), None

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True

    def _tag_turns_fast(self, ids_no_eos: np.ndarray, alloc_len: int) -> np.ndarray:
        n_ids = len(ids_no_eos)
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return None
        full_cat = np.zeros(alloc_len, dtype=np.uint8)
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        asst_spans = []

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                full_cat[c_start:q + 1] = 4
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))
            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2
            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        if asst_spans:
            all_asst_ids = (
                ids_no_eos[asst_spans[0][0]:asst_spans[0][1]]
                if len(asst_spans) == 1
                else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
            )
            b_all, _keep_ref = self._gather_raw_bytes(all_asst_ids)
            all_lens = pb_lens[all_asst_ids]
            all_cum = np.empty(len(all_asst_ids) + 1, dtype=np.int64)
            all_cum[0] = 0
            np.cumsum(all_lens, out=all_cum[1:])
            all_last_b = all_cum[1:] - 1
            all_valid = all_lens > 0

            tc_starts = []
            tc_ends = []
            arg_starts = []
            arg_ends = []
            tok_off = 0
            for c_start, body_end in asst_spans:
                n_t = body_end - c_start
                b0 = int(all_cum[tok_off])
                b1 = int(all_cum[tok_off + n_t])
                pos = b0
                if b1 > b0 and b_all[b0] == 10:
                    pos = b0 + 1
                if b1 - pos >= 7 and b_all[pos:pos + 7] == b"<think>":
                    mt = THINK_B.match(b_all, pos, b1)
                    pos = mt.end() if mt else b1
                if pos > b0:
                    last_b = all_last_b[tok_off:tok_off + n_t]
                    valid_tok = all_valid[tok_off:tok_off + n_t]
                    full_cat[c_start:body_end][valid_tok & (last_b < pos)] = 3
                if b1 - pos >= 11 and _TC_PROBE_B.search(b_all, pos, b1) is not None:
                    for m in TOOL_B.finditer(b_all, pos, b1):
                        tc_starts.append(m.start())
                        tc_ends.append(m.end())
                    for m in ARGS_B.finditer(b_all, pos, b1):
                        arg_starts.append(m.start(1))
                        arg_ends.append(m.end(1))
                tok_off += n_t

            if tc_starts:
                asst_cat = np.full(len(all_asst_ids), 255, dtype=np.uint8)
                ts_arr = np.array(tc_starts, dtype=np.int64)
                te_arr = np.array(tc_ends, dtype=np.int64)
                jt = np.searchsorted(ts_arr, all_last_b, side="right") - 1
                m_tc = all_valid & (jt >= 0) & (all_last_b < te_arr[np.clip(jt, 0, None)])
                asst_cat[m_tc] = 5
                if arg_starts:
                    s_arr = np.array(arg_starts, dtype=np.int64)
                    e_arr = np.array(arg_ends, dtype=np.int64)
                    ja = np.searchsorted(s_arr, all_last_b, side="right") - 1
                    m_ag = all_valid & (ja >= 0) & (all_last_b < e_arr[np.clip(ja, 0, None)])
                    asst_cat[m_ag] = 6
                tok_off = 0
                for c_start, body_end in asst_spans:
                    n_t = body_end - c_start
                    ac = asst_cat[tok_off:tok_off + n_t]
                    upd = ac != 255
                    if np.any(upd):
                        full_cat[c_start:body_end][upd] = ac[upd]
                    tok_off += n_t
        return full_cat

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_cat = self._tag_turns_fast(ids_no_eos, max(n_ids, c_hi))
        if full_cat is None:
            return np.full(out_len, 6, dtype=np.uint8)

        # Collision-free transducer-canonicalized prequential split (6 vs 7) + hindsight copy-source tag (8)
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            canon_ids = np.asarray(self.canon_lut[ids_no_eos], dtype=np.uint32)
            bg_canon = (canon_ids[:-1] << np.uint32(16)) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()

    def tag_session_with_span_ref(self, ids_no_eos: np.ndarray, full_len: int = None):
        """Exact 9-category tagger + per-token window-local distance metadata `span_ref` (`int32`).
        - For `cat==7` (`args_copy`): `span_ref[p] = p - prev_q` (backward lag to nearest antecedent 2-gram).
        - For `cat==8` (`copy_src`): `span_ref[p] = ((earliest_ap - p) << 1) | orig_is_think` (forward lead to consumer).
        """
        n_ids = len(ids_no_eos)
        out_len = n_ids if full_len is None else int(full_len)
        span_ref = np.full(out_len, -1, dtype=np.int32)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8), span_ref
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8), span_ref

        full_cat = self._tag_turns_fast(ids_no_eos, max(n_ids, out_len))
        if full_cat is None:
            return np.full(out_len, 6, dtype=np.uint8), span_ref

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            canon_ids = np.asarray(self.canon_lut[ids_no_eos], dtype=np.uint32)
            bg_canon = (canon_ids[:-1] << np.uint32(16)) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            if len(q_c) > 0:
                uq_s = np.sort((u_c.astype(np.int64) << 32) | (q_c.astype(np.int64) & 0xFFFFFFFF))
                key_arg = (inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF)
                idx_self = np.searchsorted(uq_s, key_arg, side="left")
                has_prev = idx_self > 0
                prev_idx = np.maximum(0, idx_self - 1)
                same_u = has_prev & ((uq_s[prev_idx] >> 32) == inv_arg)
                if np.any(same_u):
                    prev_q = (uq_s[prev_idx[same_u]] & 0xFFFFFFFF).astype(np.int64)
                    ap_cpy = arg_pos[same_u]
                    full_cat[ap_cpy] = 7
                    valid_ap = ap_cpy < out_len
                    if np.any(valid_ap):
                        span_ref[ap_cpy[valid_ap]] = np.minimum(
                            0x3FFFFFFF, (ap_cpy[valid_ap] - prev_q[valid_ap])
                        ).astype(np.int32)

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                m_v = (q_c < last_i_arg[u_c]) & rare_u[u_c]
                if np.any(m_v):
                    q_v = q_c[m_v]
                    u_v = u_c[m_v]
                    arg_uq = np.sort((inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF))
                    key_src = (u_v.astype(np.int64) << 32) | ((q_v.astype(np.int64) + 1) & 0xFFFFFFFF)
                    idx_cons = np.minimum(len(arg_uq) - 1, np.searchsorted(arg_uq, key_src, side="left"))
                    min_arg_pos = ((arg_uq[idx_cons] & 0xFFFFFFFF).astype(np.int64)) + 1

                    earliest_ap = np.full(n_ids, n_ids + 1, dtype=np.int64)
                    np.minimum.at(earliest_ap, q_v, min_arg_pos)
                    np.minimum.at(earliest_ap, q_v + 1, min_arg_pos)

                    cat_slice = full_cat[:n_ids]
                    orig_elig = (cat_slice == 0) | (cat_slice == 3)
                    is_src = (earliest_ap <= n_ids) & orig_elig
                    if np.any(is_src):
                        s_pos = np.flatnonzero(is_src)
                        orig_3 = (cat_slice[s_pos] == 3).astype(np.int32)
                        cat_slice[s_pos] = 8
                        vs = s_pos < out_len
                        if np.any(vs):
                            sp_v = s_pos[vs]
                            lead = np.minimum(0x1FFFFFFF, earliest_ap[sp_v] - sp_v).astype(np.int32)
                            span_ref[sp_v] = (lead << 1) | orig_3[vs]

        return full_cat[:out_len].copy(), span_ref


def recalibrate_window_cats(
    c_sub: np.ndarray, ref_sub: np.ndarray, sf: int = 0, L: int = None
) -> np.ndarray:
    """O(L) exact window-local recalibration of `cat=7` (`args_copy -> args_synth`) and `cat=8` (`copy_src -> 0/3`)."""
    out = np.asarray(c_sub, dtype=np.uint8).copy()
    if len(out) == 0:
        return out
    if L is None:
        L = int(sf) + len(out)
    k_arr = np.arange(int(sf), int(sf) + len(out), dtype=np.int32)
    m7 = (out == 7) & (ref_sub > k_arr)
    if np.any(m7):
        out[m7] = 6
    m8 = (out == 8) & (ref_sub >= 0)
    if np.any(m8):
        drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= int(L))
        if np.any(drop8):
            out[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
    return out


def _dilate_bool_1d(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or len(mask) == 0:
        return mask.copy()
    n = len(mask)
    cs = np.empty(n + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(mask.astype(np.int64), out=cs[1:])
    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, idx - radius)
    hi = np.minimum(n, idx + radius + 1)
    return (cs[hi] - cs[lo]) > 0


def _elide_dead_obs_one_doc(
    d_ids: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    build_span_ref: bool,
    keep_side: int = 1028,
    min_run: int = 1024,
    k: int = 4,
    max_occ: int = 2,
    sconv_k: int = 4,
):
    """Band-safe (`keep_side > rel_extent=1024`) rare k-gram dead `<tool_response>` (`cat==0`) elision.
    Marks post-cut `sconv_k` interior tokens with `0x80` seam-mask bit on `cats` (`elig_tgt=0`).
    """
    n = len(d_ids)
    if n <= 0:
        return d_ids, np.zeros(0, dtype=np.uint8), (np.zeros(0, dtype=np.int32) if build_span_ref else None), 0
    has_eos = int(d_ids[-1]) == eos_id
    ids_no_eos = d_ids[:-1] if has_eos else d_ids
    if build_span_ref:
        cats, refs = tagger.tag_session_with_span_ref(ids_no_eos, n)
    else:
        cats = tagger.tag_session_slice(ids_no_eos, 0, n)
        refs = None

    if n < min_run + 2 * keep_side + 16:
        return d_ids, cats, refs, 0
    is_dead0 = cats == 0
    if int(is_dead0.sum()) < min_run + 2 * keep_side:
        return d_ids, cats, refs, 0

    prot = ~is_dead0
    prot[0] = True
    prot[-1] = True

    n_body = len(ids_no_eos)
    arg_pos = np.flatnonzero((cats[:n_body] == 6) | (cats[:n_body] == 7))
    arg_pos = arg_pos[arg_pos >= (k - 1)]
    if len(arg_pos) > 0 and n_body >= k:
        cn = np.asarray(tagger.canon_lut[ids_no_eos], dtype=np.uint64)
        if k == 4:
            kg = (cn[:-3] << np.uint64(48)) | (cn[1:-2] << np.uint64(32)) | (cn[2:-1] << np.uint64(16)) | cn[3:]
        elif k == 3:
            kg = (cn[:-2] << np.uint64(32)) | (cn[1:-1] << np.uint64(16)) | cn[2:]
        else:
            kg = (cn[:-1] << np.uint64(16)) | cn[1:]
        i_arg = arg_pos - (k - 1)
        uniq_k, inv_a = np.unique(kg[i_arg], return_inverse=True)
        U = len(uniq_k)
        last_a = np.full(U, -1, dtype=np.int64)
        np.maximum.at(last_a, inv_a, i_arg)
        idx_c = np.searchsorted(uniq_k, kg)
        hit_c = (idx_c < U) & (uniq_k[np.minimum(idx_c, U - 1)] == kg)
        q_c = np.flatnonzero(hit_c)
        if len(q_c) > 0:
            u_c = idx_c[q_c]
            occ_u = np.bincount(u_c, minlength=U)
            valid_qc = q_c[(q_c < last_a[u_c]) & (occ_u[u_c] <= max_occ)]
            if len(valid_qc) > 0:
                for d_off in range(k):
                    prot[valid_qc + d_off] = True

    prot_d = _dilate_bool_1d(prot, keep_side)
    elid = ~prot_d
    if not np.any(elid):
        return d_ids, cats, refs, 0

    pad = np.empty(n + 2, dtype=np.int8)
    pad[0] = 0
    pad[1:-1] = elid
    pad[-1] = 0
    diff = np.diff(pad)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    cuts = [(int(a), int(b)) for a, b in zip(starts.tolist(), ends.tolist()) if (b - a) >= min_run]
    if not cuts:
        return d_ids, cats, refs, 0

    parts = []
    seams = []
    cur = 0
    out_len = 0
    for a, b in cuts:
        if a > cur:
            parts.append(d_ids[cur:a])
            out_len += a - cur
        seams.append(out_len)
        cur = b
    if cur < n:
        parts.append(d_ids[cur:n])
    new_ids = np.ascontiguousarray(np.concatenate(parts), dtype=np.uint16)
    m_len = len(new_ids)
    new_no_eos = new_ids[:-1] if (has_eos and m_len > 0) else new_ids
    if build_span_ref:
        new_cats, new_refs = tagger.tag_session_with_span_ref(new_no_eos, m_len)
    else:
        new_cats = tagger.tag_session_slice(new_no_eos, 0, m_len)
        new_refs = None
    body_lim = m_len - int(has_eos)
    for sp in seams:
        if 0 < sp < body_lim:
            hi_sp = min(body_lim, sp + max(1, sconv_k))
            new_cats[sp:hi_sp] |= np.uint8(0x80)
    return new_ids, new_cats, new_refs, int(n - m_len)


def pretag_corpus_parallel(
    toks: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
    build_span_ref: bool = False,
    elide_dead_obs: bool = False,
    raw_keep_set=None,
    elide_keep_side: int = 1028,
    elide_min_run: int = 1024,
    elide_k: int = 4,
    elide_max_occ: int = 2,
):
    """Tags all sessions in `toks` ONCE across all `world` ranks x `threads_per_rank` threads before `clock.init()`,
    optionally applying single-pass band-safe dead-observation elision on training docs (`s_idx not in raw_keep_set`)
    while keeping `raw_keep_set` (`holdout_docs`) 100% raw un-elided.
    """
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    ref_path = os.path.join(tmp_dir, "merged_span_ref.i32") if build_span_ref else None
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(1, min(8, n_cpu // max(1, world)))
    if SB._HAS_PA and SB.pa is not None:
        try:
            if SB.pa.cpu_count() < threads_per_rank:
                SB.pa.set_cpu_count(threads_per_rank)
        except Exception:
            pass

    if elide_dead_obs and n_docs > 0 and total_toks > 0:
        keep_raw = set(raw_keep_set) if raw_keep_set else set()
        bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
        d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
        sh_tok_p = os.path.join(tmp_dir, f"elide_tok_r{rank}.u16")
        sh_cat_p = os.path.join(tmp_dir, f"elide_cat_r{rank}.u8")
        sh_ref_p = os.path.join(tmp_dir, f"elide_ref_r{rank}.i32") if build_span_ref else None
        my_lens = []
        loc_ed = 0
        loc_et = 0

        def _proc_doc_elide(s_idx: int):
            slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
            L = shi - slo
            if L <= 0:
                return (
                    np.zeros(0, dtype=np.uint16),
                    np.zeros(0, dtype=np.uint8),
                    (np.zeros(0, dtype=np.int32) if build_span_ref else None),
                    0,
                )
            d_ids = np.asarray(toks[slo:shi], dtype=np.uint16)
            if s_idx in keep_raw:
                has_eos = int(d_ids[-1]) == eos_id
                ids_no_eos = d_ids[:-1] if has_eos else d_ids
                if build_span_ref:
                    c_arr, r_arr = tagger.tag_session_with_span_ref(ids_no_eos, L)
                    return d_ids, c_arr, r_arr, 0
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, L)
                return d_ids, c_arr, None, 0
            return _elide_dead_obs_one_doc(
                d_ids, tagger, eos_id, build_span_ref,
                keep_side=int(elide_keep_side), min_run=int(elide_min_run),
                k=max(2, min(4, int(elide_k))), max_occ=max(1, int(elide_max_occ)),
            )

        tag_pool = ThreadPoolExecutor(max_workers=threads_per_rank) if (threads_per_rank > 1 and d1 > d0) else None
        f_r = open(sh_ref_p, "wb") if sh_ref_p is not None else None
        try:
            with open(sh_tok_p, "wb") as f_t, open(sh_cat_p, "wb") as f_c:
                bs_tag = 128
                for i0 in range(d0, d1, bs_tag):
                    batch_rng = range(i0, min(d1, i0 + bs_tag))
                    res_list = (
                        list(tag_pool.map(_proc_doc_elide, batch_rng))
                        if tag_pool is not None
                        else [_proc_doc_elide(s_idx) for s_idx in batch_rng]
                    )
                    t_parts = []
                    c_parts = []
                    r_parts = []
                    for new_ids, new_cats, new_refs, n_del in res_list:
                        m_len = int(len(new_ids))
                        my_lens.append(m_len)
                        if n_del > 0:
                            loc_ed += 1
                            loc_et += int(n_del)
                        if m_len > 0:
                            t_parts.append(new_ids)
                            c_parts.append(new_cats)
                            if new_refs is not None:
                                r_parts.append(new_refs)
                    if t_parts:
                        f_t.write(np.concatenate(t_parts).tobytes())
                        f_c.write(np.concatenate(c_parts).tobytes())
                        if f_r is not None and r_parts:
                            f_r.write(np.concatenate(r_parts).tobytes())
        finally:
            if tag_pool is not None:
                tag_pool.shutdown(wait=True)
            if f_r is not None:
                f_r.close()

        if use_ddp:
            all_meta = [None] * world
            dist.all_gather_object(all_meta, (my_lens, int(loc_ed), int(loc_et)))
        else:
            all_meta = [(my_lens, int(loc_ed), int(loc_et))]

        shard_toks = [int(sum(m[0])) for m in all_meta]
        new_total_toks = max(1, int(sum(shard_toks)))
        tot_ed = sum(int(m[1]) for m in all_meta)
        tot_et = sum(int(m[2]) for m in all_meta)

        flat_lens = [ln for m in all_meta for ln in m[0]]
        new_offs = np.zeros((n_docs, 2), dtype=np.int64)
        if flat_lens:
            cs_l = np.cumsum(np.asarray(flat_lens, dtype=np.int64))
            new_offs[1:, 0] = cs_l[:-1]
            new_offs[:, 1] = cs_l

        # Release raw merged.u16 before allocating merged_elided.u16 to minimize /dev/shm peak footprint
        raw_merged_p = os.path.join(tmp_dir, "merged.u16")
        del toks
        if use_ddp:
            dist.barrier()
        if rank == 0:
            try:
                if os.path.exists(raw_merged_p):
                    os.unlink(raw_merged_p)
            except OSError:
                pass
            elided_path = os.path.join(tmp_dir, "merged_elided.u16")
            with open(elided_path, "wb") as f_m:
                f_m.truncate(new_total_toks * 2)
            with open(cats_path, "wb") as f_c:
                f_c.truncate(new_total_toks)
            if ref_path is not None:
                with open(ref_path, "wb") as f_r0:
                    f_r0.truncate(new_total_toks * 4)
        else:
            elided_path = os.path.join(tmp_dir, "merged_elided.u16")
        if use_ddp:
            dist.barrier()

        tok_off = sum(shard_toks[:rank])
        if shard_toks[rank] > 0:
            def _copy_shard(src_p: str, dst_p: str, byte_off: int):
                fd_d = os.open(dst_p, os.O_WRONLY)
                try:
                    with open(src_p, "rb") as f_s:
                        cur_b = byte_off
                        while True:
                            buf = f_s.read(16 << 20)
                            if not buf:
                                break
                            os.pwrite(fd_d, buf, cur_b)
                            cur_b += len(buf)
                finally:
                    os.close(fd_d)

            _copy_shard(sh_tok_p, elided_path, tok_off * 2)
            _copy_shard(sh_cat_p, cats_path, tok_off)
            if sh_ref_p is not None and ref_path is not None:
                _copy_shard(sh_ref_p, ref_path, tok_off * 4)

        for _sp in (sh_tok_p, sh_cat_p, sh_ref_p):
            if _sp:
                try:
                    os.unlink(_sp)
                except OSError:
                    pass

        if use_ddp:
            dist.barrier()
        new_toks = np.memmap(elided_path, dtype=np.uint16, mode="r", shape=(new_total_toks,))
        cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(new_total_toks,))
        ref_mmap = (
            np.memmap(ref_path, dtype=np.int32, mode="r", shape=(new_total_toks,))
            if ref_path is not None
            else None
        )
        dt = round(time.perf_counter() - t0, 2)
        kept_pct = round(100.0 * sum(shard_toks) / max(1, total_toks), 2)
        return new_toks, new_offs, cats_mmap, ref_mmap, dt, {
            "applied": True,
            "elided_docs": int(tot_ed),
            "elided_toks": int(tot_et),
            "orig_toks": int(total_toks),
            "kept_toks": int(sum(shard_toks)),
            "kept_pct": kept_pct,
        }

    if rank == 0:
        with open(cats_path, "wb") as f_c:
            f_c.truncate(total_toks)
        if ref_path is not None:
            with open(ref_path, "wb") as f_r:
                f_r.truncate(total_toks * 4)
    if use_ddp:
        dist.barrier()

    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    if d1 > d0 and total_toks > 0:
        def _tag_one_doc(s_idx: int):
            slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
            L = shi - slo
            if L <= 0:
                return None
            has_eos = int(toks[shi - 1]) == eos_id
            ids_no_eos = toks[slo:shi - int(has_eos)]
            if build_span_ref:
                c_arr, r_arr = tagger.tag_session_with_span_ref(ids_no_eos, L)
                return c_arr, r_arr, L
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, L)
            return c_arr, None, L

        fd_out = os.open(cats_path, os.O_WRONLY)
        fd_ref = os.open(ref_path, os.O_WRONLY) if ref_path is not None else -1
        tag_pool = ThreadPoolExecutor(max_workers=threads_per_rank) if threads_per_rank > 1 else None
        try:
            buf_parts = []
            ref_parts = []
            buf_start = int(offs[d0, 0])
            buf_bytes = 0
            bs_tag = 128
            for i0 in range(d0, d1, bs_tag):
                batch_rng = range(i0, min(d1, i0 + bs_tag))
                tagged_batch = (
                    list(tag_pool.map(_tag_one_doc, batch_rng))
                    if tag_pool is not None
                    else [_tag_one_doc(s_idx) for s_idx in batch_rng]
                )
                for res in tagged_batch:
                    if res is None:
                        continue
                    c_arr, r_arr, L = res
                    buf_parts.append(c_arr)
                    if r_arr is not None:
                        ref_parts.append(r_arr)
                    buf_bytes += L
                    if buf_bytes >= (8 << 20):
                        raw_b = np.concatenate(buf_parts).tobytes()
                        os.pwrite(fd_out, raw_b, buf_start)
                        if fd_ref >= 0:
                            raw_r = np.concatenate(ref_parts).tobytes()
                            os.pwrite(fd_ref, raw_r, buf_start * 4)
                            ref_parts.clear()
                        buf_start += len(raw_b)
                        buf_parts.clear()
                        buf_bytes = 0
            if buf_parts:
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
                if fd_ref >= 0:
                    raw_r = np.concatenate(ref_parts).tobytes()
                    os.pwrite(fd_ref, raw_r, buf_start * 4)
        finally:
            if tag_pool is not None:
                tag_pool.shutdown(wait=True)
            os.close(fd_out)
            if fd_ref >= 0:
                os.close(fd_ref)

    if use_ddp:
        dist.barrier()
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    ref_mmap = (
        np.memmap(ref_path, dtype=np.int32, mode="r", shape=(total_toks,))
        if ref_path is not None and total_toks > 0
        else None
    )
    return toks, offs, cats_mmap, ref_mmap, round(time.perf_counter() - t0, 2), {"applied": False}


_ARG_BLK_SHIFT = 6  # 64-token resolution prefix sum (~55 MB for 890M toks, <0.05s across 8 ranks)


def build_arg_blk_pref(cats_mmap: np.ndarray, rank: int, world: int, use_ddp: bool, device: torch.device) -> np.ndarray:
    total_toks = int(len(cats_mmap))
    n_blk = (total_toks + 63) >> _ARG_BLK_SHIFT
    if n_blk == 0:
        return np.zeros(1, dtype=np.int64)
    blk_bounds = np.linspace(0, n_blk, world + 1, dtype=np.int64)
    b0, b1 = int(blk_bounds[rank]), int(blk_bounds[rank + 1])
    loc_cnt = np.zeros(n_blk, dtype=np.int32)
    if b1 > b0:
        t0 = b0 << _ARG_BLK_SHIFT
        t1 = min(total_toks, b1 << _ARG_BLK_SHIFT)
        sl = np.asarray(cats_mmap[t0:t1], dtype=np.uint8) & np.uint8(0x7F)
        is_a = np.where(sl == 6, 10, np.where(sl == 7, 2, 0)).astype(np.uint8)
        rem = (b1 - b0) * 64 - len(is_a)
        if rem > 0:
            is_a = np.pad(is_a, (0, rem))
        loc_cnt[b0:b1] = is_a.reshape(b1 - b0, 64).sum(axis=1, dtype=np.int32)
    if use_ddp and world > 1:
        t_cnt = torch.from_numpy(loc_cnt).to(device=device)
        dist.all_reduce(t_cnt, op=dist.ReduceOp.SUM)
        loc_cnt = t_cnt.cpu().numpy()
    pref = np.empty(n_blk + 1, dtype=np.int64)
    pref[0] = 0
    np.cumsum(loc_cnt, dtype=np.int64, out=pref[1:])
    return pref


def load_source_tokens(split_dir: str):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    return toks, off


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    """9-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(9, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(np.asarray(cats_mmap[slo:shi], dtype=np.uint8) & np.uint8(0x7F), minlength=9)[:9]
    tot = max(1, int(counts.sum()))
    args_cnt = int(counts[6] + counts[7])
    w_tc_shell, w_reply, anneal_min = args.w_tc_shell, args.w_reply, args.anneal_min
    if args_cnt / tot < 0.002:
        if counts[5] > 0:
            w_tc_shell = args.w_args
        if counts[4] > 0:
            w_reply = args.w_args
        if args_cnt == 0:
            anneal_min = 1.0
    return counts, w_tc_shell, w_reply, anneal_min


# ---------------------- Within-Repo PPS + Golden-Ratio Epoch Resampler + Unseen Holdout Split + 1-Win Serpentine FFD
def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    sh_positions = np.flatnonzero(head == tagger.sh_id)
    for p in sh_positions:
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def compute_prompt_hashes_and_shards(toks, offs: np.ndarray, tagger, n_shards: int, seed: int):
    """Computes 64-bit prompt hashes, session hashes, and antithetic shard assignments."""
    n = len(offs)
    if n == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0, 1
    eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
    prompt_hashes = np.empty(n, dtype=np.uint64)
    sess_hashes = np.empty(n, dtype=np.uint64)
    by_prompt = collections.defaultdict(list)
    for s in range(n):
        slo, shi = int(offs[s, 0]), int(offs[s, 1])
        head = np.asarray(toks[slo:min(shi, slo + 4096)])
        end_u = _find_first_asst_pos(head, tagger)
        if end_u < 0 and shi - slo > 4096:
            head = np.asarray(toks[slo:min(shi, slo + 32768)])
            end_u = _find_first_asst_pos(head, tagger)
        if end_u <= 0:
            if eot_id is not None:
                eots = np.flatnonzero(head == eot_id)
                end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
            else:
                end_u = min(len(head), 512)
        ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
        sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
        sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
        prompt_hashes[s] = np.uint64(ph)
        sess_hashes[s] = np.uint64(sh)
        by_prompt[ph].append(s)

    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return prompt_hashes, sess_hashes, np.zeros(n, dtype=np.int32), len(by_prompt), 1

    rng = np.random.default_rng((seed, 314159))
    shard_of = np.zeros(n, dtype=np.int32)
    for ph in sorted(by_prompt.keys()):
        grp = by_prompt[ph]
        k = len(grp)
        if k > 1:
            grp = list(grp)
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return prompt_hashes, sess_hashes, shard_of, len(by_prompt), eff_shards


def pick_unseen_holdout_docs(
    offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int,
    prefer_res1: bool = False,
):
    """Picks up to `k_holdout` unseen-repo (or singleton-prompt) sessions strictly from `--data/train`.
    When `prefer_res1=True` and `resolved` labels are present, prioritizes `resolved==1` sessions from
    singleton repos (matching official `heldout/dev successful only` evaluation).
    """
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    singletons = []
    has_real_repos = False
    if meta is not None:
        res_arr, repos = meta[0], meta[1]
        rc = collections.Counter(r for r in repos if r)
        has_real_repos = len(rc) >= 8
        if prefer_res1 and np.any(res_arr == 1):
            singletons = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and min_l <= lens[i] <= max_l
            ]
        sing_r1_n = len(singletons)
        sing_all_n = sum(
            1 for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l
        )
        if has_real_repos and sing_all_n >= 16:
            # Preserve >=75% of rare singleton (rc==1) repositories in training and keep holdout 100% pure rc==1
            sing_pool_n = sing_r1_n if (prefer_res1 and sing_r1_n >= 16) else sing_all_n
            cap_unseen = max(min(24, sing_pool_n // 2), sing_pool_n // 4)
            k_holdout = min(k_holdout, cap_unseen)
        if len(singletons) < k_holdout:
            seen = set(singletons)
            extra_s = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and i not in seen
            ]
            singletons.extend(extra_s)
        # If rc==1 repos are exhausted (e.g. sub10 has 27 eligible singletons), take <=1 doc from rc==2 repos
        # and NEVER fall through to rc > 2 multi-session training repos (prevents seen-repo leakage).
        if len(singletons) < k_holdout:
            seen = set(singletons)
            used_rc2 = set()
            for res_pass in ((1,) if (prefer_res1 and np.any(res_arr == 1)) else (), (None,)):
                for i in range(n):
                    if len(singletons) >= k_holdout:
                        break
                    if i in seen or not repos[i] or rc[repos[i]] != 2 or repos[i] in used_rc2:
                        continue
                    if not (min_l <= lens[i] <= max_l):
                        continue
                    if res_pass == (1,) and res_arr[i] != 1:
                        continue
                    singletons.append(i)
                    seen.add(i)
                    used_rc2.add(repos[i])

    if (not has_real_repos) and len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen = set(singletons)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen]
        singletons.extend(extra)
    if (not has_real_repos) and len(singletons) < k_holdout:
        seen = set(singletons)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in seen]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    if meta is not None and prefer_res1 and np.any(meta[0] == 1):
        res_arr = meta[0]
        r1 = [i for i in singletons if res_arr[i] == 1]
        r0 = [i for i in singletons if res_arr[i] != 1]
        rng.shuffle(r1)
        rng.shuffle(r0)
        picked = (r1 + r0)[:k_holdout]
    else:
        rng.shuffle(singletons)
        picked = singletons[:k_holdout]
    return sorted(int(x) for x in picked)


def compute_selection_plan(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    tier_a_frac: float,
    repo_alpha: float,
    res0_rel: float,
    dup_rel: float,
    sampler_mode: str = "sr37",
    tmsars_res0_rel: float = 0.80,
    tmsars_res1_dup_rel: float = 0.90,
    tmsars_dup_rel: float = 0.35,
    tmsars_repo_alpha: float = 0.25,
    adaptive_multi_win: bool = False,
    ctx_warmup: int = 8192,
    uninvert_sampler: bool = True,
):
    """Within-Repo PPS (`sr37`) or Target-Matched Stratified Anti-Repetition Sampling (`tmsars`), excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    if one_win_per_sess:
        eff_L = np.minimum(lens, T).astype(np.float64)
    elif adaptive_multi_win:
        warm = min(max(0, int(ctx_warmup)), T // 4)
        stride_eff = max(1, T - warm)
        k_win = np.where(lens <= T, 1, np.maximum(1, np.rint(lens / float(stride_eff)).astype(np.int64)))
        eff_L = np.where(lens <= T, lens.astype(np.float64), (k_win * T).astype(np.float64))
    else:
        eff_L = lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta[0], meta[1], meta[2]
        langs = meta[3] if len(meta) >= 5 else [""] * N
        srcs = meta[4] if len(meta) >= 5 else [""] * N
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * max(1, N - len(holdout_set)))) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_i)) < len(non_empty_i))
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        langs = [""] * N
        srcs = [""] * N
        use_repo = False
        use_res = False
        use_inst = False

    if use_repo:
        repo_map = {}
        repo_ids = np.empty(N, dtype=np.int32)
        for i, r in enumerate(repos):
            rk = r if r else "__unknown__"
            rid = repo_map.get(rk)
            if rid is None:
                rid = len(repo_map)
                repo_map[rk] = rid
            repo_ids[i] = rid
        n_repos = len(repo_map)
    else:
        repo_ids = np.zeros(N, dtype=np.int32)
        n_repos = 1

    by_inst = collections.defaultdict(list)
    if use_inst:
        for i in range(N):
            if is_hold[i]:
                continue
            key = insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"
            by_inst[key].append(i)
    else:
        for i in range(N):
            if is_hold[i]:
                continue
            by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(
                grp,
                key=lambda idx: (
                    (1 if (use_res and res_arr[idx] == 1) else 0),
                    -abs(int(lens[idx]) - med_len),
                    -idx,
                ),
            )
            is_prim[best] = True

    mode = str(sampler_mode).strip().lower()
    if mode == "tmsars" and use_res:
        # Target-Matched Stratified Anti-Repetition Sampling (`P_target(lang, src)` estimated strictly from train `res==1`)
        strata_map = {}
        strata_ids = np.empty(N, dtype=np.int32)
        for i in range(N):
            sk = (langs[i] or "__unk__", srcs[i] or "__unk__")
            sid = strata_map.get(sk)
            if sid is None:
                sid = len(strata_map)
                strata_map[sk] = sid
            strata_ids[i] = sid
        n_strata = len(strata_map)

        repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
        if use_repo:
            pos_rt = repo_toks[repo_toks > 0]
            med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
            repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-float(tmsars_repo_alpha)), 0.20, 2.5)
        else:
            repo_w = np.ones(n_repos, dtype=np.float64)

        q_raw = np.ones(N, dtype=np.float64)
        for i in range(N):
            if is_hold[i]:
                q_raw[i] = 0.0
                continue
            r1 = (res_arr[i] == 1)
            pr = bool(is_prim[i])
            if r1 and pr:
                q_raw[i] = 1.0
            elif r1 and (not pr):
                q_raw[i] = float(tmsars_res1_dup_rel)
            elif (not r1) and pr:
                q_raw[i] = float(tmsars_res0_rel)
            else:
                q_raw[i] = float(tmsars_res0_rel) * float(tmsars_dup_rel)
        w_item = q_raw * repo_w[repo_ids]
        w_item[is_hold] = 0.0

        # Target token share per stratum from train `res==1`
        r1_mask = (~is_hold) & (res_arr == 1)
        r1_toks_by_s = np.bincount(strata_ids[r1_mask], weights=eff_L_train[r1_mask], minlength=n_strata)
        tot_r1_toks = float(r1_toks_by_s.sum())
        p_target = r1_toks_by_s / max(1.0, tot_r1_toks)
        tot_by_s = np.bincount(strata_ids, weights=eff_L_train, minlength=n_strata)
        # Largest achievable total kept tokens `M` so `M * p_target[s] <= tot_by_s[s]` for all strata with `p_target[s] > 0`
        M_max = float("inf")
        for s in range(n_strata):
            if p_target[s] > 1e-4 and tot_by_s[s] > 0:
                M_max = min(M_max, 0.99 * tot_by_s[s] / p_target[s])
        tot_eff = float(eff_L_train.sum())
        if not math.isfinite(M_max) or M_max <= 0.0:
            M_max = tot_eff
        M_budget = min(tot_eff, M_max)
        p_inc = np.zeros(N, dtype=np.float32)
        for s in range(n_strata):
            idx_s = np.where((strata_ids == s) & (~is_hold))[0]
            if len(idx_s) == 0:
                continue
            tgt_s = M_budget * p_target[s]
            if tgt_s <= 0.0:
                continue
            L_s = eff_L_train[idx_s]
            w_s = w_item[idx_s]
            if tgt_s >= 0.995 * float(L_s.sum()):
                p_inc[idx_s] = 1.0
            else:
                lo, hi = 0.0, 500.0
                for _ in range(45):
                    mid = 0.5 * (lo + hi)
                    if float(np.sum(np.minimum(1.0, mid * w_s) * L_s)) < tgt_s:
                        lo = mid
                    else:
                        hi = mid
                p_inc[idx_s] = np.minimum(1.0, 0.5 * (lo + hi) * w_s).astype(np.float32)
        p_inc[is_hold] = 0.0
        exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
        py_mask = np.array([(l.lower() == "python") for l in langs], dtype=bool)
        py_share = float(np.sum(p_inc[py_mask].astype(np.float64) * eff_L_train[py_mask])) / max(1.0, exp_kept_toks)
        r1_share = float(np.sum(p_inc[r1_mask].astype(np.float64) * eff_L_train[r1_mask])) / max(1.0, exp_kept_toks)
        stats = {
            "mode": "tmsars",
            "n_tot": int(N),
            "n_holdout": int(is_hold.sum()),
            "tot_eff_B": round(tot_eff / 1e9, 4),
            "exp_kept_B": round(exp_kept_toks / 1e9, 4),
            "exp_kept_toks": float(exp_kept_toks),
            "py_share": round(py_share, 4),
            "res1_share": round(r1_share, 4),
            "n_strata": int(n_strata),
            "use_repo": bool(use_repo),
            "use_res": bool(use_res),
            "use_inst": bool(use_inst),
            "n_repos_tot": int(n_repos),
        }
        return p_inc, repo_ids, stats

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        unk_rid = repo_map.get("__unknown__")
        if unk_rid is not None:
            repo_w[unk_rid] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    if uninvert_sampler:
        score = repo_w[repo_ids] * q_raw
    else:
        repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
        mean_q = repo_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * (q_raw / np.maximum(mean_q[repo_ids], 1e-6))
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff:
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_hold] = 0.0

    exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    stats = {
        "mode": "sr37",
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(exp_kept_toks / 1e9, 4),
        "exp_kept_toks": float(exp_kept_toks),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int, force_one_per_repo: bool = True):
        self.N = len(p_inc)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in holdout_set and p_inc[i] > 0.0:
                by_repo[int(repo_ids[i])].append(i)

        rng = np.random.default_rng((int(seed), 424242))
        always_list = []
        rest_idx_parts, rest_cp_parts, rest_cc_parts, rest_u0_parts = [], [], [], []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            if force_one_per_repo:
                always_list.append(grp[0])
                rem_grp = grp[1:]
            else:
                rem_grp = grp
            u0 = float(rng.random())
            if len(rem_grp) > 0:
                r_idxs = np.asarray(rem_grp, dtype=np.int64)
                ps = p_inc[r_idxs].astype(np.float64)
                cc = np.cumsum(ps)
                cp = np.empty_like(cc)
                cp[0] = 0.0
                cp[1:] = cc[:-1]
                rest_idx_parts.append(r_idxs)
                rest_cp_parts.append(cp)
                rest_cc_parts.append(cc)
                rest_u0_parts.append(np.full(len(r_idxs), u0, dtype=np.float64))

        self.always_idx = np.asarray(always_list, dtype=np.int64) if always_list else np.zeros(0, dtype=np.int64)
        if rest_idx_parts:
            self.rest_idx = np.concatenate(rest_idx_parts)
            self.rest_c_prev = np.concatenate(rest_cp_parts)
            self.rest_c_curr = np.concatenate(rest_cc_parts)
            self.rest_u0 = np.concatenate(rest_u0_parts)
        else:
            self.rest_idx = np.zeros(0, dtype=np.int64)
            self.rest_c_prev = np.zeros(0, dtype=np.float64)
            self.rest_c_curr = np.zeros(0, dtype=np.float64)
            self.rest_u0 = np.zeros(0, dtype=np.float64)

    def sample_mask(self, epoch: int) -> np.ndarray:
        keep = np.zeros(self.N, dtype=bool)
        if self.N == 0:
            return keep
        if len(self.always_idx) > 0:
            keep[self.always_idx] = True
        if len(self.rest_idx) > 0:
            u = (self.rest_u0 + float(epoch) * self.PHI) % 1.0
            hit = np.floor(u + self.rest_c_curr) > np.floor(u + self.rest_c_prev)
            keep[self.rest_idx[hit]] = True
        return keep


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    win_jitter: bool = False,
    adaptive_multi_win: bool = False,
    arg_qmc_win: bool = False,
    arg_blk_pref: np.ndarray = None,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`).
    When `arg_qmc_win=True`, `one_win_per_sess` selects windows via `<tool_args>`-weighted golden-ratio Weyl QMC.
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    pref_max = (len(arg_blk_pref) - 1) if (arg_blk_pref is not None and len(arg_blk_pref) > 1) else 0
    full_bins = []
    short_segs = []
    ep_i = int(epoch)
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        n = shi - slo
        if n <= 0:
            continue
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0))
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if arg_qmc_win and arg_blk_pref is not None and pref_max > 0:
                cand_los = []
                cand_sfs = []
                raw_wts = []
                jit_cap = max(0, S // 4)
                for w_i in range(n_win):
                    if w_i == 0:
                        lo_c = 0
                    elif w_i == n_win - 1:
                        lo_c = max(1, n - T)
                    else:
                        base_c = min(max(1, n - T), w_i * S)
                        if win_jitter and ep_i >= 1 and jit_cap > 0 and (n - T) > 1:
                            z = (((hv + w_i + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                            z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                            dj = int(z % (2 * jit_cap + 1)) - jit_cap
                            lo_c = max(1, min(n - T, base_c + dj))
                        else:
                            lo_c = base_c
                    sf_c = 0 if lo_c == 0 else min(warm, lo_c)
                    b0 = min(pref_max, (slo + lo_c + sf_c) >> _ARG_BLK_SHIFT)
                    b1 = min(pref_max, (slo + lo_c + T + 63) >> _ARG_BLK_SHIFT)
                    syn_equiv = 0.1 * max(0, int(arg_blk_pref[b1]) - int(arg_blk_pref[b0]))
                    if w_i == 0 or syn_equiv > 0.0:
                        wt_c = (syn_equiv + 16.0) ** 0.35
                    else:
                        wt_c = 0.0
                    cand_los.append(lo_c)
                    cand_sfs.append(sf_c)
                    raw_wts.append(wt_c)
                if n_win > 1:
                    rem_wt = sum(raw_wts[1:])
                    if rem_wt > 0.0:
                        raw_wts[0] = max(raw_wts[0], rem_wt / float(n_win - 1))
                cand_wts = []
                tot_wt = 0.0
                for wt_c in raw_wts:
                    tot_wt += wt_c
                    cand_wts.append(tot_wt)
                u0 = (((hv * 2654435761) & 0xFFFFFFFF) + 0.5) / 4294967296.0
                target_w = ((u0 + ep_i * 0.6180339887498949) % 1.0) * tot_wt
                pick_i = 0
                for w_i, cw_v in enumerate(cand_wts):
                    if raw_wts[w_i] > 0.0 and cw_v >= target_w:
                        pick_i = w_i
                        break
                lo_p = cand_los[pick_i]
                full_bins.append([(s_idx, slo + lo_p, slo + lo_p + T, cand_sfs[pick_i])])
            elif win_jitter and ep_i >= 1 and (n - T) > 1:
                z = (((hv + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                if (z & 3) == 0:
                    lo = 0
                else:
                    lo = 1 + int((z >> 2) % (n - T))
                sf = 0 if lo == 0 else min(warm, lo)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
            else:
                w = (ep_i + hv) % n_win
                if w == 0:
                    full_bins.append([(s_idx, slo, slo + T, 0)])
                elif w == n_win - 1:
                    full_bins.append([(s_idx, shi - T, shi, warm)])
                else:
                    lo = w * S
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        elif adaptive_multi_win:
            stride_eff = max(1, T - warm)
            k_win = max(1, int(round(n / float(stride_eff))))
            if k_win == 1:
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                if win_jitter and ep_i >= 1 and (n - T) > 1:
                    z = (((hv + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                    z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                    lo = 0 if (z & 3) == 0 else int((z >> 2) % (n - T + 1))
                else:
                    lo = 0 if ((ep_i + hv) & 1) == 0 else (n - T)
                sf = 0 if lo == 0 else min(warm, lo)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
            else:
                step_span = (n - T) / float(max(1, k_win - 1))
                jit_max = max(0, int(step_span * 0.25))
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                prev_end = 0
                for j in range(k_win):
                    base_lo = int(round(j * step_span))
                    if win_jitter and ep_i >= 1 and 0 < j < k_win - 1 and jit_max > 0:
                        z = (((hv + j + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                        delta = int(z % (2 * jit_max + 1)) - jit_max
                        lo = max(0, min(n - T, base_lo + delta))
                    else:
                        lo = max(0, min(n - T, base_lo))
                    sf = 0 if j == 0 else min(warm, max(0, prev_end - lo))
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
                    prev_end = max(prev_end, lo + T)
        else:
            if win_jitter and ep_i >= 1 and (n - T) > 1:
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                z = (((hv + 1) * 0x9E3779B97F4A7C15) ^ ((ep_i + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                j0 = int(z % min(S, n - T))
                lo, prev = j0, j0
            else:
                lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = max(0, prev - lo)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf)])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, b_idx))

    return full_bins + packed_bins


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    """Exact L-layer causal FA3 attention-area cost (accounting for sliding-window vs global layers)."""
    if not layer_windows:
        layer_windows = [-1]
    n_layers = float(len(layer_windows))
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * n_layers)

    def _seg_area(L: int) -> float:
        lf = float(L)
        a = 0.0
        for w in layer_windows:
            if w < 0 or L <= w:
                a += 0.5 * lf * lf
            else:
                wf = float(w)
                a += wf * lf - 0.5 * wf * wf
        return a

    pad_2048_area = _seg_area(2048)
    costs = np.empty(len(bins), dtype=np.float64)
    for i, segs in enumerate(bins):
        used = 0
        area = 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            n_full = rem // 2048
            r_last = rem % 2048
            area += n_full * pad_2048_area + (_seg_area(r_last) if r_last > 0 else 0.0)
        costs[i] = area * inv_norm
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray,
    T: int,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    layer_windows=None,
    win_jitter: bool = False,
    adaptive_multi_win: bool = False,
    arg_qmc_win: bool = False,
    arg_blk_pref: np.ndarray = None,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                win_jitter=win_jitter, adaptive_multi_win=adaptive_multi_win,
                arg_qmc_win=arg_qmc_win, arg_blk_pref=arg_blk_pref,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        win_jitter=win_jitter, adaptive_multi_win=adaptive_multi_win,
                        arg_qmc_win=arg_qmc_win, arg_blk_pref=arg_blk_pref,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    """Combines antithetic shard ordering with serpentine intra-GPU pairing + inter-GPU work-matching."""
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    parts = []
    for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]):
        if hi_s > lo_s:
            parts.append(lo_s + rng.permutation(hi_s - lo_s).astype(np.int64))
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])

    blk_target = max(2 * B, int(work_match_block) * bl)
    blk_sz = (blk_target // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b:off_b + blk_sz]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun:(c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bundles = np.stack(cols, axis=1)
                bun_work = bin_costs[bundles].sum(axis=1)
                bundles = bundles[np.argsort(bun_work, kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b:off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        first_tile_end = ((pos // 64) + 1) * 64 - 1
        if first_tile_end < T:
            ids[first_tile_end:T:64] = eos_id


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    prefix_min_warm: int = 2048,
    prefix_ramp_end: int = 8192,
    span_ref_mmap: np.ndarray = None,
    offs: np.ndarray = None,
):
    """Zero-regex O(memcpy) bin assembly with window-local category recalibration + exact-orphan-masked CopySafe prefix ramp."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=np.uint8)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = min(a_hi - a_lo, T - pos)
        if L <= 0 or pos >= T:
            continue
        # Eval-Isomorphic Cropped-BOS (`/task/nanotb/bpb.py:40,73`): prepend `bos_id` at pos 0 on
        # continuation windows (`a_lo > offs[s_idx, 0]`) so every training window matches scorer eval.
        prepend_bos = (
            pos == 0
            and s_idx >= 0
            and offs is not None
            and a_lo > int(offs[s_idx, 0])
            and int(toks[a_lo]) != bos_id
            and L >= 2
        )
        if prepend_bos:
            ids[0] = bos_id
            cats[0] = 0
            elig_tgt[0] = 0
            dst_p = 1
            Lb = L - 1
        else:
            dst_p = pos
            Lb = L
        ids[dst_p:dst_p + Lb] = toks[a_lo:a_lo + Lb]
        if s_idx >= 0:
            raw_u8 = np.asarray(cats_mmap[a_lo:a_lo + Lb], dtype=np.uint8)
            seam_m = (raw_u8 & np.uint8(0x80)) != 0
            raw_c = (raw_u8 & np.uint8(0x7F)).copy()
            is_cropped = (
                span_ref_mmap is not None
                and offs is not None
                and (a_lo > int(offs[s_idx, 0]) or (a_lo + Lb) < int(offs[s_idx, 1]))
            )
            if sf <= 0:
                if is_cropped:
                    raw_c = recalibrate_window_cats(raw_c, span_ref_mmap[a_lo:a_lo + Lb], sf=0, L=Lb)
                cats[dst_p:dst_p + Lb] = raw_c
                elig_tgt[dst_p:dst_p + Lb] = 255
            elif prefix_ramp_end > 0:
                w_lo = min(Lb, sf, max(2, (int(prefix_min_warm) * T) // 32768))
                w_hi = min(Lb, max(w_lo, (int(prefix_ramp_end) * T) // 32768))
                if is_cropped and w_lo < Lb:
                    ref_sl = span_ref_mmap[a_lo + w_lo:a_lo + Lb]
                    orphan_pref = None
                    if w_hi > w_lo:
                        k_pref = np.arange(w_lo, w_hi, dtype=np.int32)
                        orphan_pref = (raw_c[w_lo:w_hi] == 7) & (ref_sl[:w_hi - w_lo] > k_pref)
                    raw_c[w_lo:Lb] = recalibrate_window_cats(raw_c[w_lo:Lb], ref_sl, sf=w_lo, L=Lb)
                    if w_hi > w_lo:
                        ramp = np.linspace(64.0, 255.0, w_hi - w_lo).round().astype(np.uint8)
                        if orphan_pref is not None and np.any(orphan_pref):
                            ramp[orphan_pref] = 0
                        elig_tgt[dst_p + w_lo:dst_p + w_hi] = ramp
                else:
                    if w_hi > w_lo:
                        ramp = np.linspace(64.0, 255.0, w_hi - w_lo).round().astype(np.uint8)
                        ramp[raw_c[w_lo:w_hi] == 7] = 0
                        elig_tgt[dst_p + w_lo:dst_p + w_hi] = ramp
                if Lb > w_hi:
                    elig_tgt[dst_p + w_hi:dst_p + Lb] = 255
                cats[dst_p:dst_p + Lb] = raw_c
            else:
                if is_cropped and sf < Lb:
                    raw_c[sf:Lb] = recalibrate_window_cats(raw_c[sf:Lb], span_ref_mmap[a_lo + sf:a_lo + Lb], sf=sf, L=Lb)
                cats[dst_p:dst_p + Lb] = raw_c
                if sf < Lb:
                    elig_tgt[dst_p + sf:dst_p + Lb] = 255
            if np.any(seam_m):
                elig_tgt[dst_p:dst_p + Lb][seam_m] = 0
        else:
            cats[dst_p:dst_p + Lb] = 6
            if sf <= 0:
                elig_tgt[dst_p:dst_p + Lb] = 255
            elif sf < Lb:
                elig_tgt[dst_p + sf:dst_p + Lb] = 255
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    valid_u8 = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id)
    boundary[:, -1] = True
    valid_u8[boundary] = 0
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid_u8.reshape(-1)


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (`0` per-step `cudaHostAlloc` / regex tagging)."""

    RING_DEPTH = 4

    def __init__(
        self,
        toks: np.ndarray,
        cats_mmap: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        bos_id: int,
        eos_id: int,
        work_match_block: int,
        epoch_cache: dict,
        pack_fn,
        start_ep: int = 0,
        start_frac: float = 0.0,
        autostart: bool = True,
        extra_stream=None,
        prefix_min_warm: int = 2048,
        prefix_ramp_end: int = 8192,
        span_ref_mmap: np.ndarray = None,
        offs: np.ndarray = None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.span_ref_mmap = span_ref_mmap
        self.offs = offs
        self.T, self.B = int(T), int(B)
        self.world = int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = rank * self.bl
        self.data_seed = int(data_seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.work_match_block = int(work_match_block)
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn
        self.extra_stream = extra_stream
        self.prefix_min_warm = int(prefix_min_warm)
        self.prefix_ramp_end = int(prefix_ramp_end)

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "evt": torch.cuda.Event() if self._pin else None,
            })

        self.free_q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            self.free_q.put(s_i)
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        self._in_flight_slot = None
        self._stop_evt = threading.Event()
        self._started = False
        self._thr = None
        if autostart:
            self.start()

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = (bins, shard_bounds, bin_costs)
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)

    def cursor_state(self, steps_consumed: int):
        """Computes exact `(cur_ep, ep_frac)` after `steps_consumed` steps from initial cursor."""
        ep = self._init_ep
        pos = self._init_ep_step
        rem = int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
            n_st = max(1, n_pad // self.B)
            avail = n_st - pos
            if rem < avail:
                pos += rem
                return ep, pos / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_st = max(1, n_pad // self.B)
        return ep, pos / float(n_st)

    def start(self):
        if not self._started:
            self._init_ep = self._cur_ep
            self._init_ep_step = self.ep_step
            self._started = True
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=5.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
        T = self.T
        slot_seq = 0
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=np.uint8)
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                # Stateless SplitMix64 rank-synchronized extra gating: zero cumulative drift across ranks
                # even under RING_DEPTH=4 prefetch; preserves serpentine work-matching and non-skipping primary cursor.
                use_extra_step = False
                if self.extra_stream is not None:
                    p_ex = self.extra_stream.get_prob()
                    if p_ex > 0.0:
                        z = ((self.data_seed ^ 0x517CC1B727220A95) + slot_seq * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                        u_ex = ((z ^ (z >> 31)) >> 11) * (1.0 / float(1 << 53))
                        use_extra_step = (u_ex < p_ex)
                slot_seq += 1

                used_primary = False
                if use_extra_step:
                    extra_wins = []
                    for _ in range(self.bl):
                        w_extra = self.extra_stream.try_pop_window(T)
                        if w_extra is None:
                            break
                        extra_wins.append(w_extra)
                    if len(extra_wins) == self.bl:
                        for j in range(self.bl):
                            ids_1d, cats_1d, elig_1d = extra_wins[j]
                            ids_2d[j] = ids_1d
                            cats_2d[j] = cats_1d
                            elig_2d[j] = elig_1d
                    else:
                        # Fallback to primary for any unfilled slots; advance primary cursor
                        self._load_epoch(ep)
                        if pos >= self.n_ep_steps:
                            ep += 1
                            pos = 0
                            self._load_epoch(ep)
                        base = pos * self.B + self.lo
                        for j in range(self.bl):
                            if j < len(extra_wins):
                                ids_1d, cats_1d, elig_1d = extra_wins[j]
                            else:
                                b_idx = int(self._perm[base + j])
                                ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                                    self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                                    prefix_min_warm=self.prefix_min_warm, prefix_ramp_end=self.prefix_ramp_end,
                                    span_ref_mmap=self.span_ref_mmap, offs=self.offs,
                                )
                            ids_2d[j] = ids_1d
                            cats_2d[j] = cats_1d
                            elig_2d[j] = elig_1d
                        used_primary = True
                else:
                    self._load_epoch(ep)
                    if pos >= self.n_ep_steps:
                        ep += 1
                        pos = 0
                        self._load_epoch(ep)
                    base = pos * self.B + self.lo
                    for j in range(self.bl):
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            prefix_min_warm=self.prefix_min_warm, prefix_ramp_end=self.prefix_ramp_end,
                            span_ref_mmap=self.span_ref_mmap, offs=self.offs,
                        )
                        ids_2d[j] = ids_1d
                        cats_2d[j] = cats_1d
                        elig_2d[j] = elig_1d
                    used_primary = True
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                # Pure NumPy writes into pre-pinned CPU slot — ZERO CUDA API calls in bg thread!
                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat

                item = (slot_idx, cu_len, mx)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if used_primary:
                    pos += 1
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
        # Recycle previous step's slot on MAIN THREAD ONLY (H2D DMA finished 1 full step ago -> 0.00ms wait)
        if self._in_flight_slot is not None:
            prev_idx = self._in_flight_slot
            self._in_flight_slot = None
            prev_sl = self._slots[prev_idx]
            if device.type == "cuda" and prev_sl["evt"] is not None:
                prev_sl["evt"].synchronize()
            self.free_q.put(prev_idx)

        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        slot_idx, cu_len, mx = item
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["pos"].to(device, non_blocking=True),
                sl["dk"].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return out
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["pos"].clone(),
            sl["dk"].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
        )
        self.free_q.put(slot_idx)
        return out




# --------------------- Clock-Fraction WSD Schedule
class _MTPHorizonHead(torch.nn.Module):
    """Lightweight Teacher-Forced Gated Bilinear Horizon Head (`k=2` or `k=3`, training-only, zero inference cost)."""

    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    """Training-only Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_end: float = 0.77,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
    wsd_shape: str = "linear",
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`) + smooth SDE critical-batch compensation
    (`R_B ** crit_batch_exp` across the `262K -> 524K` Stage-3 batch-token doubling) + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if wsd_shape == "1msqrt":
            decay_u = math.sqrt(cd_prog)
        else:
            decay_u = cd_prog
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * decay_u)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_span = max(1e-6, float(anneal_end) - float(anneal_start))
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / a_span))
        af = 1.0 - (1.0 - anneal_min) * a_prog

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac


def fball_lr_integral_scale(
    t_frac: float,
    wsd_shape: str,
    wsd_decay: float,
    min_lr_frac: float,
    final_scale: float,
) -> float:
    """Exact closed-form WSD LR-integral Frobenius-ball radius schedule `S(t) = final_scale ** (F(t) / F(1))`.
    Matches integrated decoupled weight decay along the WSD LR curve: contracts smoothly with LR integral,
    reaching `final_scale` with near-zero slope during late cooldown/SWA/Power-EMA.
    """
    fs = float(final_scale)
    if fs >= 1.0 - 1e-9 or fs <= 0.0:
        return 1.0
    t = min(1.0, max(0.0, float(t_frac)))
    d = min(1.0, max(0.0, float(wsd_decay)))
    s = max(0.0, 1.0 - d)
    m = min(1.0, max(0.0, float(min_lr_frac)))

    def _decay_int(u: float) -> float:
        if wsd_shape == "1msqrt":
            return m * u + (1.0 - m) * (u - (2.0 / 3.0) * (u ** 1.5))
        return m * u + (1.0 - m) * (u - 0.5 * u * u)

    f1 = s + d * _decay_int(1.0)
    if f1 <= 1e-12:
        return fs
    if t <= s or d <= 1e-12:
        ft = t
    else:
        u = min(1.0, max(0.0, (t - s) / d))
        ft = s + d * _decay_int(u)
    return float(fs ** (ft / f1))


@torch.no_grad()
def build_head_fisher_precond(row_nu: torch.Tensor, cum_b2_head: float, prior_alpha: float = 4.0) -> torch.Tensor:
    """Computes empirical-Bayes inverse-RMS Fisher prior `rsqrt(1 + alpha * (nu / med))` from gathered `row_nu` (`[V]`)."""
    bc2 = max(1e-6, 1.0 - float(cum_b2_head))
    row_v = row_nu.detach().float() / bc2
    pos = row_v[row_v > 0]
    if pos.numel() >= 16 and prior_alpha > 0.0:
        med_v = max(float(pos.median().item()), 1e-30)
        rel = (row_v / med_v).clamp(min=0.0, max=256.0)
        phi_prior = torch.rsqrt(1.0 + float(prior_alpha) * rel)
    else:
        phi_prior = torch.ones_like(row_v)
    return phi_prior.contiguous()


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


_WS_SUB10_RE = re.compile(
    r"/workspace/([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+?)(?:__[A-Za-z0-9_.-]+)?(?:/|[\s\"'`,:;)\]}\\]|\\n)"
)


def _extract_sub10_fast_parallel(src_toks, src_offs, src_dec, rank: int, world: int, use_ddp: bool):
    """Exact ~2s parallel tokens.bin workspace-slug extractor for canonical [B][15m-sub10] (sha1(repo_key)[-1]=='0')."""
    import hashlib as _hl

    t0 = time.perf_counter()
    n_docs = len(src_offs)
    pb = src_dec.pb
    local_keep = []
    local_matched = 0
    for i in range(rank, n_docs, world):
        a = int(src_offs[i, 0])
        b = int(src_offs[i, 1])
        L = b - a
        rk = ""
        for cap in (2560, 8192, L):
            end = min(b, a + cap)
            txt = b"".join(map(pb.__getitem__, src_toks[a:end].tolist())).decode("utf-8", errors="ignore")
            m = _WS_SUB10_RE.search(txt)
            if m:
                parts = m.group(1).split("__")
                if len(parts) >= 2:
                    rk = f"{parts[0]}_{parts[1]}".lower()
                break
            if end >= b:
                break
        if rk:
            local_matched += 1
            if _hl.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
                local_keep.append((i, rk))

    if use_ddp:
        gathered_keep = [None for _ in range(world)]
        gathered_cnt = [0 for _ in range(world)]
        dist.all_gather_object(gathered_keep, local_keep)
        dist.all_gather_object(gathered_cnt, local_matched)
        all_keep = []
        for lst in gathered_keep:
            all_keep.extend(lst)
        total_matched = sum(int(x) for x in gathered_cnt)
    else:
        all_keep = local_keep
        total_matched = local_matched

    all_keep.sort(key=lambda x: x[0])
    dt = time.perf_counter() - t0
    if len(all_keep) < 32 or total_matched < max(32, n_docs // 4):
        return None, None, total_matched, dt
    idx_k = np.asarray([x[0] for x in all_keep], dtype=np.int64)
    repos_k = [x[1] for x in all_keep]
    return idx_k, repos_k, total_matched, dt


def _prep_eval_window(ids_np: np.ndarray, eval_len: int, bos_id: int, eos_id: int, device: torch.device):
    """Pads `ids_np` (length `L <= eval_len`) to constant `eval_len` with `<eos>`-isolated 2048-tok segments.
    Because `cu_orig` ends at `L`, `build_doc_meta(cu_np, eval_len)` is 100% bit-identical on `[:L]` to unpadded `L`
    while keeping a constant `N == eval_len` tensor shape (`0` Inductor dynamic-shape recompilations!).
    """
    L = int(len(ids_np))
    cu_orig, mx_orig, _, _ = M.doc_boundaries_and_pos_np(ids_np[None, :], eos_id=eos_id)
    if L < eval_len:
        ids_buf = np.full(eval_len, bos_id, dtype=np.int64)
        ids_buf[:L] = ids_np
        pad_ends = list(range(L + 2048, eval_len, 2048))
        pad_ends.append(eval_len)
        cu_np = np.concatenate([cu_orig, np.asarray(pad_ends, dtype=np.int32)])
        mx = max(int(mx_orig), min(2048, eval_len - L))
    else:
        ids_buf = ids_np
        cu_np = cu_orig
        mx = int(mx_orig)
    ids_t = torch.from_numpy(ids_buf).to(device=device, dtype=torch.long)
    cu_t = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
    return ids_t, cu_t, mx


def _run_early_gpu_preflight(args, N_pf: int, T_pf: int, rank: int, world: int, device: torch.device, use_ddp: bool):
    """Peak-HBM forward+backward+step preflight & Inductor warmup BEFORE CPU BPE/retokenization (KNOWN_FAILURES #6)."""
    t0 = time.perf_counter()
    V_pf = int(args.target_vocab)
    if not args.smem_ce and device.type == "cuda":
        CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), V_pf)] = None
    CK.verify_dense_bf16_ce(V_pf, int(args.hidden), device)
    mcfg_pf = dict(
        M.CONFIG,
        vocab=V_pf,
        layers=int(args.layers),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        seq_len=T_pf,
        sliding_window_size=int(args.sliding_window),
        d_rel=int(args.d_rel),
        rel_extent=int(args.rel_extent),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_start=max(0, min(int(args.layers), int(args.loop_start))),
        loop_end=max(0, min(int(args.layers), int(args.loop_end))),
        loop_num_passes=int(args.loop_passes),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        full_attn_every=int(args.full_attn_every),
        full_attn_offset=int(args.full_attn_offset),
        use_split_band=bool(args.use_split_band),
        use_smear=bool(args.use_smear),
        indep_head=bool(args.indep_head),
        sublayer_scale=bool(args.sublayer_scale),
        attn_out_scale_init=float(args.attn_out_scale_init),
        mlp_out_scale_init=float(args.mlp_out_scale_init),
        emb_drop=float(args.emb_drop),
    )
    mdl_pf = M.Inkling2Mini(mcfg_pf).to(device)
    mdl_pf.init_weights(int(args.seed))
    if int(args.use_in_surface) or int(args.use_surf_head):
        surf_pf = torch.arange(V_pf, device=device, dtype=torch.long).unsqueeze(1).repeat(1, 4)
        if int(args.use_in_surface):
            mdl_pf.surface_rows = surf_pf
        if int(args.use_surf_head):
            mdl_pf.head_surface_rows = surf_pf
    opt_pf = OZ.ShardedInklingMuonH(
        mdl_pf, rank=rank, world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        emb_wd=float(args.emb_wd),
        muon_wd=float(args.muon_wd),
        head_wd=float(args.head_wd),
        head_row_eq=float(args.head_row_eq),
    )
    if args.compile and device.type == "cuda":
        opt_pf.warmup_compiled_helpers()
    ce_chunk_pf = min(int(args.ce_chunk), N_pf)
    ce_ws_pf = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_pf, vocab=V_pf, hidden=int(args.hidden), device=device, world=world,
        surf_rows=mdl_pf.head_surface_rows,
    )
    ids_pf = torch.randint(4, min(V_pf, 4096), (N_pf,), device=device, dtype=torch.long)
    cu_list = list(range(0, N_pf, min(T_pf, N_pf))) + ([N_pf] if (N_pf % min(T_pf, N_pf) != 0 or N_pf == 0) else [N_pf])
    cu_pf = torch.tensor(sorted(set(cu_list)), device=device, dtype=torch.int32)
    mx_pf = int((cu_pf[1:] - cu_pf[:-1]).max().item())
    tgt_pf = torch.roll(ids_pf, -1)
    wt_pf = torch.ones(N_pf, device=device, dtype=torch.float32)
    am_pf = torch.zeros(N_pf, device=device, dtype=torch.float32)
    ws_pf = wt_pf.sum()
    hw_pf = []
    as_pf = [torch.zeros((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.float32, device=device)]
    torch.cuda.reset_peak_memory_stats(device)
    opt_pf.zero_grads()
    h_pf = mdl_pf.hidden(ids_pf, cu_pf, mx_pf)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, opt_pf.head_act, tgt_pf, wt_pf, am_pf,
        ws_pf, None, 1.0, ce_ws_pf, opt_pf.g_head_sh, hw_pf, as_pf,
        None, 0.0, True, float(args.z_loss),
    )
    loss_pf.backward()
    opt_pf.step(0.0, 0.0, ce_ws_pf.gW_fp32_pad, hw_pf)
    torch.cuda.synchronize(device)
    peak_gib = torch.cuda.max_memory_allocated(device) / float(1024 ** 3)
    dt = time.perf_counter() - t0
    del loss_pf, h_pf, ids_pf, cu_pf, tgt_pf, wt_pf, am_pf, ws_pf, hw_pf, as_pf, ce_ws_pf, opt_pf, mdl_pf
    gc.collect()
    torch.cuda.empty_cache()
    if use_ddp:
        dist.barrier()
    return peak_gib, dt


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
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

    retok_tmp_dir = None
    loader = None
    extra_stream = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if inkling_sconv is not None:
            inkling_sconv.patch(M)
        if inkling_static_sconv is not None:
            inkling_static_sconv.patch(M)
        _orig_grad_ckpt = M.grad_ckpt
        if bool(args.split_checkpoint_loop) and inkling_ckpt is not None:
            inkling_ckpt.patch(M)
        if bool(args.compile) and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        if str(args.paired_suite).strip() == "b1_8arm_15m":
            import screen_b1 as SB1
            SB1.run_b1_8arm_screen(
                sys.modules[__name__], args, clock, args.out, rank, world, device, use_ddp, t_wall0
            )
            _run_ok = True
            return

        smoke_early = 0 < int(args.max_steps) <= 16
        if device.type == "cuda" and int(args.preflight) and not smoke_early:
            T_pf = int(args.seq_len)
            B_pf = max(world, (int(args.batch) // world) * world)
            mult_pf = 2 if int(args.stage3_double_batch) > 0 else 1
            N_pf = max(1, (B_pf * mult_pf // world) * T_pf)

            def _try_pf():
                oom_i = 0
                pk_i = 0.0
                dt_i = 0.0
                try:
                    pk_i, dt_i = _run_early_gpu_preflight(args, N_pf, T_pf, rank, world, device, use_ddp)
                except torch.cuda.OutOfMemoryError:
                    oom_i = 1
                    gc.collect()
                    torch.cuda.empty_cache()
                if use_ddp:
                    pf_t = torch.tensor([float(oom_i), float(pk_i)], device=device, dtype=torch.float32)
                    dist.all_reduce(pf_t, op=dist.ReduceOp.MAX)
                    oom_i = int(pf_t[0].item() > 0.5)
                    pk_i = float(pf_t[1].item())
                return oom_i, pk_i, dt_i

            pf_oom, pf_peak, pf_dt = _try_pf()
            if (pf_oom or pf_peak > 66.0) and not bool(args.checkpoint_loop):
                args.checkpoint_loop = 1
                if rank == 0:
                    print(f"[preflight] no_ckpt high HBM (oom={pf_oom}, peak={pf_peak:.2f}GiB) -> split_ckpt", flush=True)
                pf_oom, pf_peak, pf_dt = _try_pf()
            if (pf_oom or pf_peak > 68.0) and bool(args.split_checkpoint_loop):
                M.grad_ckpt = _orig_grad_ckpt
                args.split_checkpoint_loop = 0
                if rank == 0:
                    print(f"[preflight] split_ckpt high HBM (oom={pf_oom}, peak={pf_peak:.2f}GiB) -> std_ckpt", flush=True)
                pf_oom, pf_peak, pf_dt = _try_pf()
            if rank == 0:
                print(
                    f"[preflight] Inkling2Mini D={args.hidden} L={args.layers}(x{args.loop_passes}) "
                    f"N_loc={N_pf} peak_hbm={pf_peak:.2f}GiB ckpt={args.checkpoint_loop} split_ckpt={args.split_checkpoint_loop} dt={pf_dt:.2f}s",
                    flush=True,
                )
            torch.manual_seed(args.seed)

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(
            os.path.join(args.data, "tokenizer", "tokenizer.json"),
            os.path.join(args.data, "tokenizer.json"),
        )
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Canonical [B][15m-sub10] fast ~2s tokens.bin filter OR async streaming metadata scan on rank 0
        meta_scanner = None
        raw_meta_pre = None
        meta_s_pre = 0.0
        meta_err_pre = None
        if int(args.sub10_proxy):
            idx_k, repos_k, total_matched, dt_sub10 = _extract_sub10_fast_parallel(
                src_toks, src_offs, src_dec, rank, world, use_ddp
            )
            if idx_k is not None:
                src_offs = src_offs[idx_k]
                if rank == 0:
                    n_k = len(idx_k)
                    raw_meta_pre = (
                        np.full(n_k, -1, dtype=np.int8),
                        repos_k,
                        [""] * n_k,
                        [""] * n_k,
                        [""] * n_k,
                    )
                    meta_s_pre = dt_sub10
                    n_uniq = len(set(repos_k))
                    print(
                        f"[sub10_proxy] fast tokens.bin filter selected {n_k} sessions across {n_uniq} repos "
                        f"(matched={total_matched}, sha1(repo_key)[-1]=='0') in {dt_sub10:.2f}s",
                        flush=True,
                    )
            else:
                # Fallback for synthetic/non-workspace splits (e.g. unit smoke tests)
                import hashlib as _hl
                meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None
                sub_idx_bcast = [None]
                if rank == 0:
                    try:
                        raw_meta_pre, meta_s_pre, meta_err_pre = meta_scanner.join()
                        meta_scanner = None
                        if raw_meta_pre is not None:
                            res_f, repos_f, insts_f, langs_f, srcs_f = raw_meta_pre
                            keep = [
                                i for i, rk in enumerate(repos_f)
                                if rk and _hl.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                            ]
                            if len(keep) >= 32:
                                idx_fb = np.asarray(keep, dtype=np.int64)
                                raw_meta_pre = (
                                    res_f[idx_fb],
                                    [repos_f[int(i)] for i in idx_fb],
                                    [insts_f[int(i)] for i in idx_fb],
                                    [langs_f[int(i)] for i in idx_fb],
                                    [srcs_f[int(i)] for i in idx_fb],
                                )
                                sub_idx_bcast = [idx_fb]
                                print(
                                    f"[sub10_proxy] gzip fallback selected {len(keep)}/{len(src_offs)} sessions "
                                    f"(sha1(repo_key)[-1]=='0') in {meta_s_pre:.1f}s",
                                    flush=True,
                                )
                            else:
                                print(f"[sub10_proxy] WARNING: only {len(keep)} matching sessions; keeping full corpus", flush=True)
                        else:
                            print(f"[sub10_proxy] WARNING: metadata unavailable ({meta_err_pre}); keeping full corpus", flush=True)
                    except Exception:
                        traceback.print_exc()
                        sub_idx_bcast = [None]
                if use_ddp:
                    dist.broadcast_object_list(sub_idx_bcast, src=0)
                if sub_idx_bcast[0] is not None:
                    src_offs = src_offs[sub_idx_bcast[0]]
        else:
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        pre_hold_src = set()

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `4200 x 4K` + `10% <tool_call>`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        extra_disc_pre = None
        tok_err_bcast = [None]
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                if int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None:
                    try:
                        extra_disc_pre = ES.auto_discover_subsets(train_dir)
                    except Exception:
                        traceback.print_exc()
                        extra_disc_pre = None
                extra_paths_map = (extra_disc_pre or {}).get("paths", {})
                extra_renames_map = (extra_disc_pre or {}).get("tool_rename", {})
                extra_gz_p = list(extra_paths_map.values())
                extra_renames_by_path = {
                    extra_paths_map[s_k]: r_v
                    for s_k, r_v in extra_renames_map.items()
                    if s_k in extra_paths_map
                }
                tok_out_tmp = os.path.join(args.out, "custom_tok.json")
                ctok = fit_copy_tokenizer(
                    src_toks, src_offs, src_dec,
                    target_vocab=args.target_vocab,
                    fit_docs=args.tok_fit_docs,
                    seed=args.seed,
                    exclude_src_set=pre_hold_src,
                    slice_toks=args.tok_fit_slice_toks,
                    max_mb=args.tok_fit_max_mb,
                    tc_frac=args.tok_fit_tc_frac,
                    extra_gz_paths=extra_gz_p,
                    extra_tool_renames=extra_renames_by_path,
                    conj_complete=bool(args.conj_vocab_complete),
                    superbpe_t=float(args.superbpe_t),
                    superbpe_s2_mb=float(args.superbpe_s2_mb),
                    superbpe_repo_df=int(args.superbpe_repo_df),
                    superbpe_repo_cap=int(args.superbpe_repo_cap),
                    superbpe_max_bytes=int(args.superbpe_max_bytes),
                )
                ctok.save(tok_out_tmp)
            except BaseException as exc:
                traceback.print_exc()
                tok_err_bcast = [repr(exc)]
        if use_ddp:
            dist.broadcast_object_list(tok_err_bcast, src=0)
        if tok_err_bcast[0] is not None:
            raise RuntimeError(f"Rank-0 fit_copy_tokenizer failed: {tok_err_bcast[0]}")
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 2b. Pre-retok resolved-first quality filter (overlapped metadata already scanned during tokenizer fit)
        if not int(args.sub10_proxy) and int(args.pre_retok_res1_first):
            pr_bcast = [None]
            if rank == 0 and meta_scanner is not None:
                t_mw0 = time.perf_counter()
                try:
                    raw_meta_pre, meta_s_pre, meta_err_pre = meta_scanner.join()
                    meta_scanner = None
                    meta_wait_s = time.perf_counter() - t_mw0
                    if raw_meta_pre is not None:
                        keep_idx, pr_info = _select_pre_retok_res1_first(
                            src_offs, raw_meta_pre, res0_ratio=float(args.pre_retok_res0_ratio)
                        )
                        if pr_info.get("applied") and keep_idx is not None and len(keep_idx) < len(src_offs):
                            res_f, repos_f, insts_f, langs_f, srcs_f = raw_meta_pre
                            raw_meta_pre = (
                                res_f[keep_idx],
                                [repos_f[int(i)] for i in keep_idx],
                                [insts_f[int(i)] for i in keep_idx],
                                [langs_f[int(i)] for i in keep_idx],
                                [srcs_f[int(i)] for i in keep_idx],
                            )
                            pr_bcast = [keep_idx]
                            print(
                                f"[pre_retok_res1] kept={pr_info['n_kept']}/{pr_info['n_orig']} "
                                f"(r1={pr_info['n_r1']}, r0={pr_info['n_r0']}) "
                                f"toks={pr_info['tok_kept_B']:.3f}B/{pr_info['tok_orig_B']:.3f}B "
                                f"({100.0*pr_info['retok_frac']:.1f}%) r1_tok={100.0*pr_info['r1_tok_share']:.1f}% "
                                f"repos={pr_info['repos_kept']}/{pr_info['repos_orig']} "
                                f"meta_s={meta_s_pre:.1f}s wait_s={meta_wait_s:.2f}s",
                                flush=True,
                            )
                except Exception:
                    traceback.print_exc()
                    pr_bcast = [None]
            if use_ddp:
                dist.broadcast_object_list(pr_bcast, src=0)
            if pr_bcast[0] is not None:
                src_offs = src_offs[pr_bcast[0]]

        # 3. Multi-rank parallel corpus re-tokenization + unseen holdout split + band-safe dead-obs elision + pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)

        # 3b. Determine unseen-repo holdout & probe docs BEFORE elision so validation/probe docs stay 100% raw un-elided
        pre_hold_pkg = None
        pre_hold_err = None
        if rank == 0:
            try:
                if meta_scanner is not None:
                    raw_meta, meta_s, meta_err = meta_scanner.join()
                else:
                    raw_meta, meta_s, meta_err = raw_meta_pre, meta_s_pre, meta_err_pre
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full, langs_full, srcs_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta_rank0 = (
                        res_full[idx_np],
                        [repos_full[int(i)] for i in idx_np],
                        [insts_full[int(i)] for i in idx_np],
                        [langs_full[int(i)] for i in idx_np],
                        [srcs_full[int(i)] for i in idx_np],
                    )
                else:
                    meta_rank0 = raw_meta
                prompt_hashes_r0, sess_hashes_r0, shard_of_r0, n_prompts_r0, eff_shards_r0 = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                smoke_mode = 0 < args.max_steps <= 16
                need_holdout = bool(
                    args.swa_k > 0
                    or args.swa_every > 0
                    or args.ema_every > 0
                    or args.gap_probe_docs > 0
                    or args.ensemble > 1
                )
                if need_holdout:
                    k_hold = int(args.holdout_docs)
                    if int(args.sub10_proxy):
                        k_hold = min(k_hold, max(16, len(offs) // 150))
                    if smoke_mode:
                        k_hold = min(10, max(4, len(offs) // 12))
                else:
                    k_hold = 0
                holdout_docs_r0 = pick_unseen_holdout_docs(
                    offs, meta_rank0, prompt_hashes_r0, k_hold, args.seed, args.seq_len,
                    prefer_res1=bool(args.val_res1_only),
                )
                holdout_set_r0 = set(holdout_docs_r0)
                if len(holdout_docs_r0) >= 2:
                    rng_h = np.random.default_rng((args.seed, 99123))
                    h_shuf = list(holdout_docs_r0)
                    rng_h.shuffle(h_shuf)
                    if meta_rank0 is not None and bool(args.val_res1_only) and np.any(meta_rank0[0] == 1):
                        res_arr_h = meta_rank0[0]
                        h_shuf = [x for x in h_shuf if res_arr_h[x] == 1] + [x for x in h_shuf if res_arr_h[x] != 1]
                    val_doc_ids_r0 = sorted(int(x) for x in h_shuf)
                    fit_doc_ids_r0 = list(val_doc_ids_r0)
                else:
                    fit_doc_ids_r0 = list(holdout_docs_r0)
                    val_doc_ids_r0 = list(holdout_docs_r0)
                train_doc_ids_r0 = [i for i in range(len(offs)) if i not in holdout_set_r0]

                lens_all_r0 = offs[:, 1] - offs[:, 0]
                min_lp = int(max(64 if len(offs) < 96 else 512, min(args.seq_len // 2, float(np.quantile(lens_all_r0, 0.15)))))
                max_lp = int(max(args.seq_len, float(np.quantile(lens_all_r0, 0.90))))
                if meta_rank0 is not None and np.any(meta_rank0[0] == 1):
                    res_arr_p = meta_rank0[0]
                    t_cands = [i for i in train_doc_ids_r0 if res_arr_p[i] == 1 and min_lp <= lens_all_r0[i] <= max_lp]
                    if not t_cands:
                        t_cands = [i for i in train_doc_ids_r0 if min_lp <= lens_all_r0[i] <= max_lp]
                else:
                    t_cands = [i for i in train_doc_ids_r0 if min_lp <= lens_all_r0[i] <= max_lp]
                rng_tp = np.random.default_rng((args.seed, 555123))
                rng_tp.shuffle(t_cands)
                n_tprobe = max(8, int(args.gap_probe_docs) * 2)
                if int(args.sub10_proxy) and len(val_doc_ids_r0) > 0:
                    n_tprobe = min(n_tprobe, max(16, len(val_doc_ids_r0) * 2))
                train_probe_ids_r0 = sorted(int(x) for x in t_cands[:n_tprobe])
                pre_hold_pkg = (holdout_docs_r0, train_probe_ids_r0)
            except BaseException as exc:
                traceback.print_exc()
                pre_hold_err = repr(exc)

        if use_ddp:
            ph_list = [pre_hold_pkg, pre_hold_err]
            dist.broadcast_object_list(ph_list, src=0)
            pre_hold_pkg, pre_hold_err = ph_list[0], ph_list[1]
        if pre_hold_err is not None or pre_hold_pkg is None:
            raise RuntimeError(f"Rank-0 pre-elision holdout split failed: {pre_hold_err}")
        raw_keep_set = set(pre_hold_pkg[0]) | set(pre_hold_pkg[1])

        toks, offs, cats_mmap, span_ref_mmap, pretag_s, elide_stats = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp,
            build_span_ref=bool(args.win_local_cats),
            elide_dead_obs=bool(args.elide_dead_obs),
            raw_keep_set=raw_keep_set,
            elide_keep_side=int(args.elide_keep_side),
            elide_min_run=int(args.elide_min_run),
            elide_k=int(args.elide_k),
            elide_max_occ=int(args.elide_max_occ),
        )
        if rank == 0 and elide_stats.get("applied"):
            print(
                f"[elide_dead_obs] elided_docs={elide_stats['elided_docs']} "
                f"elided_toks={elide_stats['elided_toks']:,} "
                f"kept={elide_stats['kept_toks']:,}/{elide_stats['orig_toks']:,} "
                f"({elide_stats['kept_pct']:.2f}%) raw_keep={len(raw_keep_set)} dt={pretag_s:.2f}s",
                flush=True,
            )
        arg_blk_pref = (
            build_arg_blk_pref(cats_mmap, rank, world, use_ddp, device)
            if int(args.arg_qmc_win)
            else None
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Within-Repo PPS selection plan on post-elision `offs`
        plan_pkg = None
        plan_err = None
        if rank == 0:
            try:
                meta = meta_rank0
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = (
                    prompt_hashes_r0, sess_hashes_r0, shard_of_r0, n_prompts_r0, eff_shards_r0
                )
                holdout_docs = holdout_docs_r0
                fit_doc_ids = fit_doc_ids_r0
                val_doc_ids = val_doc_ids_r0
                train_doc_ids = train_doc_ids_r0
                train_probe_ids = train_probe_ids_r0
                holdout_set = holdout_set_r0
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    sampler_mode=args.sampler_mode,
                    tmsars_res0_rel=args.tmsars_res0_rel,
                    tmsars_res1_dup_rel=args.tmsars_res1_dup_rel,
                    tmsars_dup_rel=args.tmsars_dup_rel,
                    tmsars_repo_alpha=args.tmsars_repo_alpha,
                    adaptive_multi_win=bool(args.adaptive_multi_win),
                    ctx_warmup=int(args.ctx_warmup),
                    uninvert_sampler=bool(args.uninvert_sampler),
                )
                if args.phase2_frac > 0.0:
                    p_inc_p1, _, sel_stats_p1 = compute_selection_plan(
                        offs, meta, prompt_hashes, holdout_set,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.p1_one_win),
                        tier_a_frac=args.p1_tier_a_frac,
                        repo_alpha=args.p1_repo_alpha,
                        res0_rel=args.p1_res0_rel,
                        dup_rel=args.p1_dup_rel,
                        sampler_mode=args.sampler_mode,
                        tmsars_res0_rel=args.tmsars_res0_rel,
                        tmsars_res1_dup_rel=args.tmsars_res1_dup_rel,
                        tmsars_dup_rel=args.tmsars_dup_rel,
                        tmsars_repo_alpha=args.tmsars_repo_alpha,
                        adaptive_multi_win=bool(args.adaptive_multi_win),
                        ctx_warmup=int(args.ctx_warmup),
                        uninvert_sampler=bool(args.uninvert_sampler),
                    )
                else:
                    p_inc_p1, sel_stats_p1 = None, None

                exclude_repos_canon = []
                if meta is not None and holdout_docs:
                    _canon_fn = ES.canon_repo_key if ES is not None else (lambda s: re.sub(r"[/]+|__", "_", str(s).strip().lower()).strip("_"))
                    _ex_set = set()
                    for _hd in holdout_docs:
                        if 0 <= int(_hd) < len(meta[1]):
                            _ck = _canon_fn(meta[1][int(_hd)])
                            if _ck:
                                _ex_set.add(_ck)
                    exclude_repos_canon = sorted(_ex_set)

                extra_disc_info = (
                    extra_disc_pre
                    if extra_disc_pre is not None
                    else (
                        ES.auto_discover_subsets(train_dir)
                        if (int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None)
                        else None
                    )
                )

                plan_pkg = (
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_ids,
                    p_inc, p_inc_p1, repo_ids, sel_stats, sel_stats_p1, meta_s, meta_err,
                    exclude_repos_canon, extra_disc_info,
                )
            except BaseException as exc:
                traceback.print_exc()
                plan_err = repr(exc)

        if use_ddp:
            obj_list = [plan_pkg, plan_err]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg, plan_err = obj_list[0], obj_list[1]
        if plan_err is not None or plan_pkg is None:
            raise RuntimeError(f"Rank-0 selection/metadata plan failed: {plan_err}")
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_ids,
            p_inc, p_inc_p1, repo_ids, sel_stats, sel_stats_p1, meta_s, meta_err,
            exclude_repos_canon, extra_disc_info,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        smoke_mode = 0 < args.max_steps <= 16

        force_one_repo = (str(args.sampler_mode).strip().lower() != "tmsars")
        resampler = GoldenEpochResampler(
            p_inc, repo_ids, holdout_set, seed=args.seed + 777, force_one_per_repo=force_one_repo
        )

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x {16 or 8} (HBM-safe for L>=16!)
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                max_L_ens = max(int(args.layers), int(args.m1_layers) if int(args.ensemble) > 1 else 0)
                max_mlp_ens = max(int(args.mlp_dim), int(args.m1_mlp_dim) if int(args.ensemble) > 1 else 0)
                if int(args.stage3_double_batch) > 0:
                    B3 = B_final * 2
                elif int(args.stage3_double_batch) == 0:
                    B3 = B_final
                else:
                    B3 = (B_final * 2) if (max_L_ens <= 12 and int(args.hidden) <= 1024 and max_mlp_ens <= 2048) else B_final
            else:
                T1 = max(128, T_final // 4)
                B1 = B_final * 2
                T2 = max(256, T_final // 2)
                B2 = B_final
                T3 = T_final
                B3 = B_final
            if (T3, B3) == (T2, B2):
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T3, B3, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None

        # Shared 9-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src`)
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0],
            dtype=torch.float32, device=device,
        )
        # Context-only HomoConj (cat 6/7 <tool_args> stay 100% Bayes-calibrated; credits sr-26 #ec98d22)
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = (
            float(args.anneal_min_dead)
            if float(args.anneal_min_dead) >= 0.0
            else (1.0 if anneal_min >= 0.999 else 0.25)
        )
        anneal_min_src = (
            1.0
            if anneal_min >= 0.999
            else (float(args.anneal_min_src) if float(args.anneal_min_src) >= 0.0 else max(0.50, float(anneal_min)))
        )

        ctok_save_err = [None]
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
            except BaseException as exc:
                traceback.print_exc()
                ctok_save_err = [repr(exc)]
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.broadcast_object_list(ctok_save_err, src=0)
        if ctok_save_err[0] is not None:
            raise RuntimeError(f"Rank-0 custom_tok save failed: {ctok_save_err[0]}")
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        reserve_s = 0.0 if smoke_mode else float(args.post_reserve_s)
        score_reserve_s = 0.0 if smoke_mode else (180.0 if raw_budget_s >= 7200.0 else 65.0)
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())
        hard_wall_cap = max(60.0, raw_budget_s - score_reserve_s)
        eff_target_wall = (
            min(float(args.target_train_wall), hard_wall_cap)
            if float(args.target_train_wall) > 0.0
            else hard_wall_cap
        )
        total_train_budget_s = max(30.0, eff_target_wall - wall_so_far - reserve_s)
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s eff_target_wall={eff_target_wall:.1f}s "
                f"wall_so_far={wall_so_far:.1f}s reserve={reserve_s:.1f}s train_budget={total_train_budget_s:.1f}s "
                f"holdout=(fit={len(fit_doc_ids)},val={len(val_doc_ids)},train={len(train_doc_ids)}) "
                f"sampler={args.sampler_mode} exp_kept_B={sel_stats.get('exp_kept_B', 0.0)} ensemble={args.ensemble}",
                flush=True,
            )

        # Build member specifications (`1` for single model, `2` for ensemble, or paired sequential Group-B ablation suite)
        paired_suite = str(args.paired_suite).strip()
        paired_mode = bool(paired_suite)
        n_ens = 1 if paired_mode else max(1, min(2, int(args.ensemble)))
        m0_win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        base_spec = {
            "idx": 0,
            "arm_name": "m0",
            "layers": int(args.layers),
            "hidden": int(args.hidden),
            "mlp_dim": int(args.mlp_dim),
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "head_dim": int(args.head_dim),
            "window_schedule": m0_win_sched,
            "seed": int(args.seed),
            "lr_mult": float(args.lr_mult),
            "budget_s": total_train_budget_s * (1.0 - float(args.m1_frac)) if n_ens == 2 else total_train_budget_s,
            "max_steps": int(args.max_steps),
            "emb_drop": float(args.emb_drop),
            "head_drop": float(args.head_drop),
            "h_drop": float(args.h_drop),
            "mlp_drop": float(args.mlp_drop),
            "drop_path": float(args.drop_path),
            "drop_anneal_start": float(args.drop_anneal_start),
            "muon_wd": float(args.muon_wd),
            "head_wd": float(args.head_wd),
            "emb_wd": float(args.emb_wd),
        }
        if paired_suite == "b1_drop_wd_3arm":
            # 3 paired multi-epoch arms sharing setup + exact same seed/data stream/holdout; winner exported to model.pt
            arm_b = max(30.0, total_train_budget_s / 3.0)
            arm_defs = [
                ("ctrl_sr37", dict(emb_drop=0.0, head_drop=0.0, h_drop=0.0, mlp_drop=0.0, drop_path=0.0, drop_anneal_start=1.0, muon_wd=0.0, head_wd=0.0, emb_wd=0.0)),
                ("b1a_drop_dp", dict(emb_drop=0.06, head_drop=0.06, h_drop=0.06, mlp_drop=0.06, drop_path=0.12, drop_anneal_start=0.55, muon_wd=0.0, head_wd=0.0, emb_wd=0.0)),
                ("b1ab_drop_dp_wd", dict(emb_drop=0.06, head_drop=0.06, h_drop=0.06, mlp_drop=0.06, drop_path=0.12, drop_anneal_start=0.55, muon_wd=0.015, head_wd=0.015, emb_wd=0.030)),
            ]
            member_specs = []
            for a_i, (a_name, a_ov) in enumerate(arm_defs):
                sp = dict(base_spec, idx=a_i, arm_name=a_name, budget_s=arm_b)
                sp.update(a_ov)
                member_specs.append(sp)
        else:
            member_specs = [base_spec]
            if n_ens == 2:
                m1_ws = [int(x.strip()) for x in args.m1_window_schedule.split(",") if x.strip()] if args.m1_window_schedule else m0_win_sched
                member_specs.append(
                    dict(
                        base_spec,
                        idx=1,
                        arm_name="m1",
                        layers=int(args.m1_layers),
                        hidden=int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden),
                        mlp_dim=int(args.m1_mlp_dim),
                        heads=int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads),
                        kv_heads=int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else int(args.kv_heads),
                        head_dim=int(args.m1_head_dim) if int(args.m1_head_dim) > 0 else int(args.head_dim),
                        window_schedule=m1_ws,
                        seed=int(args.seed) + int(args.m1_seed_delta),
                        lr_mult=float(args.m1_lr_mult) if float(args.m1_lr_mult) > 0.0 else float(args.lr_mult),
                        budget_s=total_train_budget_s * float(args.m1_frac),
                    )
                )

        @torch.no_grad()
        def _eval_static_val_bpb(mdl, doc_ids_eval):
            """Bit-exact `lm_head`-sliced `<tool_args>` evaluator (~10x faster, decomposes total / synth / copy)."""
            if not doc_ids_eval:
                return 0.0, 0.0, 0.0
            was_train = mdl.training
            mdl.eval()
            try:
                pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
                T_w = int(mdl.c["seq_len"])
                eval_len = max(T_w, max_local_toks)
                stride = max(1, T_w // 2)
                max_wins = 1 if smoke_mode else 2
                # Longest-first round-robin sharding balances GPU wall time before dist.all_reduce
                sorted_docs = sorted(list(doc_ids_eval), key=lambda d: int(offs[d, 1] - offs[d, 0]), reverse=True)
                local_docs = sorted_docs[rank::world]
                W = mdl.lm_head.weight
                if mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0:
                    W = LEX.compose_vocab(W, mdl.head_surface_rows)

                tot_nll = 0.0
                tot_b = 0.0
                syn_nll = 0.0
                syn_b = 0.0
                cpy_nll = 0.0
                cpy_b = 0.0

                for d in local_docs:
                    lo, hi = int(offs[d, 0]), int(offs[d, 1])
                    n = hi - lo
                    if n < 2:
                        continue
                    pos = 0
                    prev = 0
                    nw = 0
                    while pos < n and nw < max_wins:
                        end = min(n, pos + T_w)
                        ids_np = np.asarray(toks[lo + pos : lo + end], dtype=np.int64)
                        cats_np = np.asarray(cats_mmap[lo + pos : lo + end], dtype=np.uint8)
                        L = len(ids_np)
                        if L >= 2:
                            score_from = max(1, prev - pos)
                            tgt_cats = cats_np[score_from:]
                            elig_rel = np.flatnonzero((tgt_cats == 6) | (tgt_cats == 7))
                            if len(elig_rel) > 0:
                                ids_t, cu_t, mx_w = _prep_eval_window(
                                    ids_np, eval_len, ctok.bos_id, ctok.eos_id, device
                                )
                                h = mdl.hidden(ids_t, cu_t, mx_w)
                                h_idx = torch.from_numpy(elig_rel + score_from - 1).to(device=device, dtype=torch.long)
                                y_idx = torch.from_numpy(elig_rel + score_from).to(device=device, dtype=torch.long)
                                h_sel = h.index_select(0, h_idx)
                                y_sel = ids_t.index_select(0, y_idx)
                                W_cast = W.to(h_sel.dtype)
                                nll_parts = []
                                for i0 in range(0, int(h_sel.shape[0]), 4096):
                                    logits_c = (h_sel[i0 : i0 + 4096] @ W_cast.t()).float()
                                    nll_parts.append(F.cross_entropy(logits_c, y_sel[i0 : i0 + 4096], reduction="none"))
                                nll_vec = torch.cat(nll_parts, dim=0).double().cpu().numpy()
                                e_cats = tgt_cats[elig_rel]
                                e_bytes = pb_lens[ids_np[elig_rel + score_from]].astype(np.float64)
                                tot_nll += float(nll_vec.sum())
                                tot_b += float(e_bytes.sum())
                                m_syn = (e_cats == 6)
                                if np.any(m_syn):
                                    syn_nll += float(nll_vec[m_syn].sum())
                                    syn_b += float(e_bytes[m_syn].sum())
                                m_cpy = (e_cats == 7)
                                if np.any(m_cpy):
                                    cpy_nll += float(nll_vec[m_cpy].sum())
                                    cpy_b += float(e_bytes[m_cpy].sum())
                        prev = end
                        nw += 1
                        if end >= n:
                            break
                        pos += stride

                t_vec = torch.tensor([tot_nll, tot_b, syn_nll, syn_b, cpy_nll, cpy_b], dtype=torch.float64, device=device)
                if use_ddp and world > 1:
                    dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
                ln2 = math.log(2.0)
                b_all = float(t_vec[1].item())
                b_syn = float(t_vec[3].item())
                b_cpy = float(t_vec[5].item())
                bpb_tot = float(t_vec[0].item()) / (b_all * ln2) if b_all > 0 else 99.0
                bpb_syn = float(t_vec[2].item()) / (b_syn * ln2) if b_syn > 0 else 99.0
                bpb_cpy = float(t_vec[4].item()) / (b_cpy * ln2) if b_cpy > 0 else 99.0
                return bpb_tot, bpb_syn, bpb_cpy
            finally:
                if was_train:
                    mdl.train()

        @torch.no_grad()
        def _fit_and_fold_val_temp(mdl, doc_ids_eval, arm_name: str):
            """Compile-away 1-parameter static logit temperature scaling on unseen-repo val docs (0.000s eval cost)."""
            if not doc_ids_eval:
                return {"enabled": False, "T": 1.0}
            t0 = time.perf_counter()
            was_train = mdl.training
            mdl.eval()
            try:
                t_grid = (
                    [round(0.86 + 0.02 * k, 4) for k in range(7)]     # 0.86 .. 0.98 (step 0.02)
                    + [round(1.00 + 0.01 * k, 4) for k in range(41)]  # 1.00 .. 1.40 (step 0.01; 1.00 at idx 7)
                    + [round(1.42 + 0.02 * k, 4) for k in range(40)]  # 1.42 .. 2.20 (step 0.02; multi-epoch sub10 range)
                )
                idx_one = t_grid.index(1.0)
                n_t = len(t_grid)
                inv_ts = [1.0 / t for t in t_grid]
                pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
                T_w = int(mdl.c["seq_len"])
                eval_len = max(T_w, max_local_toks)
                stride = max(1, T_w // 2)
                max_wins = 1 if smoke_mode else 2
                sorted_docs = sorted(list(doc_ids_eval), key=lambda d: int(offs[d, 1] - offs[d, 0]), reverse=True)
                local_docs = sorted_docs[rank::world]
                W = mdl.lm_head.weight
                if mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0:
                    W = LEX.compose_vocab(W, mdl.head_surface_rows)
                nll_sums = torch.zeros(n_t + 1, dtype=torch.float64, device=device)
                for d in local_docs:
                    lo, hi = int(offs[d, 0]), int(offs[d, 1])
                    n = hi - lo
                    if n < 2:
                        continue
                    pos = 0
                    prev = 0
                    nw = 0
                    while pos < n and nw < max_wins:
                        end = min(n, pos + T_w)
                        ids_np = np.asarray(toks[lo + pos : lo + end], dtype=np.int64)
                        cats_np = np.asarray(cats_mmap[lo + pos : lo + end], dtype=np.uint8)
                        L = len(ids_np)
                        if L >= 2:
                            score_from = max(1, prev - pos)
                            tgt_cats = cats_np[score_from:]
                            elig_rel = np.flatnonzero((tgt_cats == 6) | (tgt_cats == 7))
                            if len(elig_rel) > 0:
                                ids_t, cu_t, mx_w = _prep_eval_window(
                                    ids_np, eval_len, ctok.bos_id, ctok.eos_id, device
                                )
                                h = mdl.hidden(ids_t, cu_t, mx_w)
                                h_idx = torch.from_numpy(elig_rel + score_from - 1).to(device=device, dtype=torch.long)
                                y_idx = torch.from_numpy(elig_rel + score_from).to(device=device, dtype=torch.long)
                                h_sel = h.index_select(0, h_idx)
                                y_sel = ids_t.index_select(0, y_idx)
                                W_cast = W.to(h_sel.dtype)
                                for i0 in range(0, int(h_sel.shape[0]), 4096):
                                    lg = (h_sel[i0 : i0 + 4096] @ W_cast.t()).float()
                                    yy = y_sel[i0 : i0 + 4096]
                                    for ti, inv_t in enumerate(inv_ts):
                                        nll_sums[ti] += F.cross_entropy(lg * inv_t, yy, reduction="sum").double()
                                nll_sums[n_t] += float(pb_lens[ids_np[elig_rel + score_from]].sum())
                        prev = end
                        nw += 1
                        if end >= n:
                            break
                        pos += stride
                if use_ddp and world > 1:
                    dist.all_reduce(nll_sums, op=dist.ReduceOp.SUM)
                tot_b = float(nll_sums[n_t].item())
                if tot_b <= 0.0:
                    return {"enabled": False, "T": 1.0}
                inv_den = 1.0 / (tot_b * math.log(2.0))
                bpbs = [float(nll_sums[ti].item()) * inv_den for ti in range(n_t)]
                bpb_raw = bpbs[idx_one]
                best_ti = int(min(range(n_t), key=lambda k: bpbs[k]))
                best_t = float(t_grid[best_ti])
                bpb_cal = bpbs[best_ti]
                gain = bpb_raw - bpb_cal
                folded = bool(gain > 5e-5 and abs(best_t - 1.0) > 1e-6)
                if folded:
                    mdl.lm_head.weight.copy_((mdl.lm_head.weight.float() / best_t).to(mdl.lm_head.weight.dtype))
                    mdl.mark_weights_dirty()
                info = {
                    "enabled": folded,
                    "T": round(best_t if folded else 1.0, 4),
                    "T_best": round(best_t, 4),
                    "bpb_raw": round(bpb_raw, 6),
                    "bpb_cal": round(bpb_cal, 6),
                    "gain": round(gain, 6),
                    "val_docs": len(doc_ids_eval),
                    "fit_s": round(time.perf_counter() - t0, 2),
                }
                if rank == 0:
                    print(
                        f"[temp_cal {arm_name}] T*={best_t:.2f} raw={bpb_raw:.5f} -> cal={bpb_cal:.5f} "
                        f"(gain={gain:+.5f}, folded={folded}, docs={len(doc_ids_eval)}, {info['fit_s']:.1f}s)",
                        flush=True,
                    )
                return info
            finally:
                if was_train:
                    mdl.train()

        def train_one_member(spec: dict):
            nonlocal loader
            m_idx = spec["idx"]
            arm_name = str(spec.get("arm_name", f"m{m_idx}"))
            m_layers = spec["layers"]
            m_hidden = spec["hidden"]
            m_mlp_dim = spec["mlp_dim"]
            m_heads = spec["heads"]
            m_kv_heads = spec["kv_heads"]
            m_head_dim = spec["head_dim"]
            m_win_sched = spec["window_schedule"]
            m_seed = spec["seed"]
            m_lr_mult = spec["lr_mult"]
            m_budget_s = spec["budget_s"]
            m_max_steps = spec["max_steps"]
            m_emb_drop = float(spec.get("emb_drop", args.emb_drop))
            m_head_drop = float(spec.get("head_drop", args.head_drop))
            m_h_drop = float(spec.get("h_drop", args.h_drop))
            m_mlp_drop = float(spec.get("mlp_drop", args.mlp_drop))
            m_drop_path = float(spec.get("drop_path", args.drop_path))
            m_drop_anneal_start = float(spec.get("drop_anneal_start", args.drop_anneal_start))
            m_muon_wd = float(spec.get("muon_wd", args.muon_wd))
            m_head_wd = float(spec.get("head_wd", args.head_wd))
            m_emb_wd = float(spec.get("emb_wd", args.emb_wd))

            np_ink = int(spec.get("loop_passes", args.loop_passes))
            ls_ink = max(0, min(m_layers, int(spec.get("loop_start", args.loop_start))))
            le_ink = max(ls_ink, min(m_layers, int(spec.get("loop_end", args.loop_end))))
            full_every_m = max(1, int(args.full_attn_every))
            full_off_m = int(args.full_attn_offset) % full_every_m
            visit_order = (
                list(range(m_layers))
                if np_ink == 1
                else (list(range(ls_ink)) + list(range(ls_ink, le_ink)) * np_ink + list(range(le_ink, m_layers)))
            )
            m_layer_windows = [-1 if (li % full_every_m) == full_off_m else int(args.sliding_window) for li in visit_order]

            m_resampler_p2 = GoldenEpochResampler(
                p_inc, repo_ids, holdout_set, seed=m_seed + 777, force_one_per_repo=force_one_repo
            )
            use_two_phase = (float(args.phase2_frac) > 0.0) and (p_inc_p1 is not None)
            m_resampler_p1 = (
                GoldenEpochResampler(p_inc_p1, repo_ids, holdout_set, seed=m_seed + 777, force_one_per_repo=force_one_repo)
                if use_two_phase
                else None
            )
            phase_box = {"p2": (not use_two_phase)}

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                use_p2 = phase_box["p2"]
                res_cur = m_resampler_p2 if use_p2 else m_resampler_p1
                ow_cur = bool(args.one_win_per_sess) if use_p2 else bool(args.p1_one_win)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, res_cur, sess_hashes,
                    one_win_per_sess=ow_cur,
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=m_layer_windows,
                    win_jitter=bool(args.win_jitter),
                    adaptive_multi_win=bool(args.adaptive_multi_win),
                    arg_qmc_win=bool(args.arg_qmc_win),
                    arg_blk_pref=arg_blk_pref,
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            mcfg = dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=m_layers,
                hidden=m_hidden,
                inter=m_mlp_dim,
                heads=m_heads,
                kv_heads=m_kv_heads,
                head_dim=m_head_dim,
                seq_len=T_final,
                sliding_window_size=int(args.sliding_window),
                d_rel=int(args.d_rel),
                rel_extent=int(args.rel_extent),
                sconv_kernel_size=int(args.sconv_kernel),
                loop_start=ls_ink,
                loop_end=le_ink,
                loop_num_passes=np_ink,
                n_layers_per_attn_res_block=int(args.attn_res_block),
                loop_gate_rank=int(args.loop_gate_rank),
                checkpoint_loop=bool(spec.get("checkpoint_loop", args.checkpoint_loop)),
                full_attn_every=full_every_m,
                full_attn_offset=full_off_m,
                use_split_band=bool(args.use_split_band),
                use_smear=bool(args.use_smear),
                indep_head=bool(args.indep_head),
                sublayer_scale=bool(args.sublayer_scale),
                attn_out_scale_init=float(args.attn_out_scale_init),
                mlp_out_scale_init=float(args.mlp_out_scale_init),
                emb_drop=m_emb_drop,
            )
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(m_seed)
            surf_rows_all = None
            if int(args.use_in_surface) or int(args.use_surf_head):
                surf_specials = (
                    *ctok.special_tokens.values(),
                    *getattr(ctok, "system_bodies", {}).values(),
                    ctok.bos_id,
                    ctok.eos_id,
                )
                surf_rows_all = LEX.surface_rows(
                    ctok.pb, tagger.canon_lut, specials=surf_specials
                ).to(device=device, dtype=torch.long)
            if int(args.use_in_surface) and surf_rows_all is not None:
                model.surface_rows = surf_rows_all
                LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            if int(args.use_surf_head) and surf_rows_all is not None:
                model.head_surface_rows = surf_rows_all
                LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False

            base_scale = (512.0 / m_hidden) ** 0.5 * m_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale

            # Dimensionless epoch-scaled decoupled WD auto-calibration (invariant to model size, batch, and budget!)
            wd_efolds = float(spec.get("wd_efolds_per_epoch", args.wd_efolds_per_epoch))
            exp_ep_toks = float(sel_stats.get("exp_kept_toks", 0.0))
            if exp_ep_toks <= 0.0:
                exp_ep_toks = max(float(B_final * T_final), float(sel_stats.get("exp_kept_B", 0.9) * 1e9))
            steps_per_ep_est = max(1.0, exp_ep_toks / float(max(1, B_final * T_final)))
            if wd_efolds > 0.0 and m_muon_wd == 0.0:
                m_muon_wd = wd_efolds / max(1e-9, peak_lr * steps_per_ep_est)
                m_head_wd = m_muon_wd if m_head_wd == 0.0 else m_head_wd
                if m_emb_wd == 0.0:
                    m_emb_wd = float(args.wd_emb_mult) * (wd_efolds / max(1e-9, peak_adam_lr * steps_per_ep_est))

            opt = OZ.ShardedInklingMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=m_emb_wd,
                muon_wd=m_muon_wd,
                head_wd=m_head_wd,
                head_row_eq=float(args.head_row_eq),
            )
            if args.compile and device.type == "cuda" and (not int(args.preflight) or smoke_early):
                opt.warmup_compiled_helpers()

            use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
            mtp_cap = min(int(args.mtp_cap), max_local_toks)
            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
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

                def _make_mtp_opt():
                    return torch.optim.AdamW(
                        mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                        fused=torch.cuda.is_available(),
                    )

                mtp_opt = _make_mtp_opt()
                mtp_ws = CK.DenseBF16CEWorkspace(
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            head_works = []

            def compute_aux_schedules(t_frac: float, af_cur: float):
                if t_frac <= args.anneal_start:
                    af_dead = 1.0
                    af_src = 1.0
                else:
                    a_span = max(1e-6, float(args.anneal_end) - float(args.anneal_start))
                    a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / a_span))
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

                beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
                lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
                lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
                return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

            def _reg_scale(t_frac: float) -> float:
                das = m_drop_anneal_start
                if das >= 1.0 or t_frac <= das:
                    return 1.0
                return max(0.0, 1.0 - (t_frac - das) / max(1e-6, 1.0 - das))

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, step_idx: int = -1,
                fball_radius_scale: float = 1.0,
            ):
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
                do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
                if do_prof:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev2 = torch.cuda.Event(enable_timing=True)
                    ev3 = torch.cuda.Event(enable_timing=True)
                    ev4 = torch.cuda.Event(enable_timing=True)
                    ev0.record()

                valid_b = valid > 0
                vf = valid.to(torch.float32) / 255.0
                cat_idx = cat_tgt.long()
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)
                rs_reg = _reg_scale(t_frac_cur)
                model.set_reg_rates(
                    emb_drop=m_emb_drop * rs_reg,
                    h_drop=m_h_drop * rs_reg,
                    mlp_drop=m_mlp_drop * rs_reg,
                    drop_path=m_drop_path * rs_reg,
                )
                head_drop_cur = m_head_drop * rs_reg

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
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid_b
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
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * (valid_b[:-1].to(torch.float32) * vf[1:])
                        k2 = min(mtp_cap, N_loc - 1)
                        # Uniform tie-break jitter prevents torch.topk from starving late 32K turns (credits sr-26 #ec98d22)
                        _, idx2 = torch.topk(
                            w2_cand + torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32)),
                            k=k2, largest=True, sorted=False,
                        )
                        w2_sel = w2_cand.index_select(0, idx2)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * ((valid_b[:-2] & valid_b[1:-1]).to(torch.float32) * vf[2:])
                        k3 = min(mtp_cap, N_loc - 2)
                        _, idx3 = torch.topk(
                            w3_cand + torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32)),
                            k=k3, largest=True, sorted=False,
                        )
                        w3_sel = w3_cand.index_select(0, idx3)
                        w3_sum = w3_sel.sum()

                w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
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

                h = model.hidden(ids, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)
                if do_prof:
                    ev1.record()

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, float(args.z_loss),
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model.surface_rows)
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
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
                            None, 0.0, False, 0.0,
                        )
                        total_loss = total_loss + lam3_cur * loss3
                if do_prof:
                    ev2.record()

                total_loss.backward()
                if do_prof:
                    ev3.record()

                mtp_work = None
                if mtp_active and use_ddp and world > 1:
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            if p.grad is not None:
                                fv.copy_(p.grad)
                            p.grad = fv
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    fball_radius_scale=fball_radius_scale,
                )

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

                if do_prof:
                    ev4.record()
                    ev4.synchronize()
                    print(
                        f"[prof_cuda_events m{m_idx} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                return loss_main, st

            # Unclocked kernel/allocator warmup across distinct per-rank token shapes (`N_s = (B_s // world) * T_s`)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            seen_N_warm = set()
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                N_s = max(1, (B_s // world) * T_s)
                if N_s in seen_N_warm:
                    continue
                seen_N_warm.add(N_s)
                n_warm = 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    prefix_min_warm=args.prefix_min_warm, prefix_ramp_end=args.prefix_ramp_end,
                    span_ref_mmap=span_ref_mmap, offs=offs,
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()

            model.load_state_dict(init_sd)
            del init_sd
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict(init_mtp_sd)
                del init_mtp_sd
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            extra_stream = None
            extra_stopped = False
            ex_init_T = cur_T
            ex_s0_init = float(args.extra_start_frac)
            for _st_T, _st_B, _st_end in stages:
                ex_init_T = _st_T
                if _st_end > ex_s0_init + 1e-6:
                    break
            ex_cur_T = ex_init_T
            if int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None:
                _es = ES.ExtraWindowStream(
                    train_dir=train_dir,
                    ctok=ctok,
                    tagger=tagger,
                    rank=rank,
                    world=world,
                    seed=m_seed + 31337,
                    subsets=str(args.extra_subsets),
                    discovered_info=extra_disc_info,
                    exclude_repos_canon=exclude_repos_canon,
                    max_queue=64,
                    target_T=ex_init_T,
                    require_res1=bool(args.extra_require_res1),
                    require_think=bool(args.extra_require_think),
                    lang_sorted_stride=int(args.extra_stride),
                    n_workers=int(args.extra_workers),
                    prefix_min_warm=int(args.prefix_min_warm),
                    prefix_ramp_end=int(args.prefix_ramp_end),
                )
                if _es.start():
                    ex_p0 = 0.0 if float(args.extra_start_frac) > 0.0 else float(args.extra_p_max)
                    _es.set_prob(ex_p0)
                    extra_stream = _es
                    if rank == 0:
                        print(
                            f"[extra {arm_name}] started subsets={args.extra_subsets}({_es.schedule_summary()}) "
                            f"init_T={ex_init_T} start={args.extra_start_frac} ramp={args.extra_ramp_frac} p_max={args.extra_p_max} "
                            f"anneal=[{args.extra_anneal_start},{args.extra_anneal_end}] "
                            f"workers={args.extra_workers} excl_repos={len(exclude_repos_canon)}",
                            flush=True,
                        )
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                extra_stream=extra_stream,
                prefix_min_warm=args.prefix_min_warm, prefix_ramp_end=args.prefix_ramp_end,
                span_ref_mmap=span_ref_mmap, offs=offs,
            )
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup {arm_name}] wall={time.perf_counter()-t_wall0:.1f}s "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} H={m_heads}/{m_kv_heads} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"drop=(emb={m_emb_drop},h={m_h_drop},mlp={m_mlp_drop},head={m_head_drop},dp={m_drop_path},ann={m_drop_anneal_start}) "
                    f"wd=(ef={wd_efolds:.2f},emb={m_emb_wd:.4f},muon={m_muon_wd:.4f},head={m_head_wd:.4f}) "
                    f"swa=(every={args.swa_every},st={args.swa_start}) ema=(every={args.ema_every},st={args.ema_start}) "
                    f"sampler={args.sampler_mode} amw={args.adaptive_multi_win} jitter={args.win_jitter} p2={args.phase2_frac} "
                    f"budget={m_budget_s:.1f}s loop=({ls_ink}:{le_ink}x{np_ink},split_ckpt={args.split_checkpoint_loop}) "
                    f"triton_trunk={M._InklingTritonAttn is not None} smem_ce={smem_ok} stages={[(t, b, e) for (t, b, e) in stages]}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            if rank == 0:
                ctrl_t[0] = float(clock.total())
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            member_clock0 = float(ctrl_t.item())

            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            head_fisher = None

            # Zero-comm shard-local FP32 Dense Cooldown SWA + Dual-Horizon Online EMA
            swa_every = max(0, int(args.swa_every))
            swa_start = float(args.swa_start)
            swa_late_start = float(args.swa_late_start)
            ema_every = max(0, int(args.ema_every))
            ema_start = float(args.ema_start)
            ema_bf = float(args.ema_beta_fast)
            ema_bs = float(args.ema_beta_slow)

            n_probe_k = 4 if smoke_mode else max(8, int(args.gap_probe_docs))
            val_probe_docs = (
                PS._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[:n_probe_k]
                if val_doc_ids else []
            )
            if not val_probe_docs and val_doc_ids:
                val_probe_docs = val_doc_ids[: min(len(val_doc_ids), n_probe_k)]
            do_train_probe = bool(paired_mode or int(args.eval_curve))
            train_probe_docs = (
                PS._filter_docs_with_args(
                    train_probe_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[:n_probe_k]
                if (do_train_probe and train_probe_ids) else []
            )
            if do_train_probe and not train_probe_docs and train_probe_ids:
                train_probe_docs = train_probe_ids[: min(len(train_probe_ids), n_probe_k)]
            curve_milestones = (
                [0.25, 0.50, 0.75]
                if (not smoke_mode and bool(int(args.eval_curve)) and bool(val_probe_docs))
                else []
            )
            curve_next_i = 0
            val_curve = []
            fball_final = float(args.fball_final_scale)
            fball_s_prev = 1.0

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if m_max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, m_max_steps))
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                    step=step,
                    t_frac=t_frac_sched,
                    peak_lr=peak_lr,
                    warmup_steps=args.warmup_steps,
                    wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac,
                    anneal_start=args.anneal_start,
                    anneal_end=args.anneal_end,
                    anneal_min=anneal_min,
                    mom_cooldown=bool(args.mom_cooldown),
                    batch_mult=cur_batch_mult,
                    stage_steps=stage_steps,
                    crit_batch_exp=args.crit_batch_exp,
                    sde_ramp_steps=args.sde_ramp_steps,
                    wsd_shape=str(args.wsd_shape),
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio
                fball_s_cur = min(
                    fball_s_prev,
                    fball_lr_integral_scale(
                        t_frac_sched, str(args.wsd_shape), float(args.wsd_decay),
                        float(args.min_lr_frac), fball_final,
                    ),
                )
                fball_s_prev = fball_s_cur

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                    step_idx=step, fball_radius_scale=fball_s_cur,
                )

                go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (swa_every > 0 and step % swa_every == 0)
                    or (ema_every > 0 and step % ema_every == 0)
                    or (not go)
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (use_two_phase and (not phase_box["p2"]) and t_frac_sched >= float(args.phase2_frac) - 0.02)
                    or (m_max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 24.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total()) - member_clock0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t.item())
                    if step > last_sync_step:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot

                    # Zero-comm shard-local Dense Cooldown SWA + Dual-Horizon EMA + Extra WSD Anneal + Gap Probe
                    t_sync_frac = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                    if extra_stream is not None and not extra_stopped:
                        ex_s0 = float(args.extra_start_frac)
                        ex_sr = max(0.0, float(args.extra_ramp_frac))
                        ex_a0 = float(args.extra_anneal_start)
                        ex_a1 = max(ex_a0 + 1e-4, float(args.extra_anneal_end))
                        if t_sync_frac >= ex_a1:
                            extra_stream.set_prob(0.0)
                            extra_stream.stop()
                            extra_stopped = True
                            if rank == 0:
                                print(
                                    f"[extra {arm_name}] cooldown reached t={t_sync_frac:.3f} step={step} -> "
                                    f"100% /data/train ({extra_stream.stats_str()})",
                                    flush=True,
                                )
                        elif t_sync_frac < ex_s0:
                            extra_stream.set_prob(0.0)
                        elif ex_sr > 1e-6 and t_sync_frac < ex_s0 + ex_sr:
                            u_r = min(1.0, max(0.0, (t_sync_frac - ex_s0) / ex_sr))
                            extra_stream.set_prob(float(args.extra_p_max) * u_r)
                        elif t_sync_frac > ex_a0:
                            u_ex = min(1.0, max(0.0, (t_sync_frac - ex_a0) / (ex_a1 - ex_a0)))
                            p_ex = float(args.extra_p_max) * 0.5 * (1.0 + math.cos(math.pi * u_ex))
                            extra_stream.set_prob(p_ex)
                        else:
                            extra_stream.set_prob(float(args.extra_p_max))
                    if swa_every > 0 and (step % swa_every == 0) and t_sync_frac >= swa_start:
                        opt.update_swa(include_late=(t_sync_frac >= swa_late_start))
                    if ema_every > 0 and (step % ema_every == 0) and t_sync_frac >= ema_start:
                        pema_g = float(args.power_ema_gamma)
                        opt.update_ema(beta_fast=ema_bf, beta_slow=ema_bs, pema_gamma=pema_g)
                    if curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i] and val_probe_docs:
                        opt.sync_fp32_to_model()
                        model.mark_weights_dirty()
                        model.eval()
                        vbpb_c, vsyn_c, vcpy_c = _eval_static_val_bpb(model, val_probe_docs)
                        tbpb_c, tsyn_c, tcpy_c = (
                            _eval_static_val_bpb(model, train_probe_docs)
                            if train_probe_docs else (0.0, 0.0, 0.0)
                        )
                        model.train()
                        pt = {
                            "frac": round(float(t_sync_frac), 3),
                            "step": int(step),
                            "tokens_b": round(total_tokens / 1e9, 3),
                            "clock_s": round(elapsed_s, 1),
                            "train_res1_bpb": round(tbpb_c, 6),
                            "val_res1_bpb": round(vbpb_c, 6),
                            "gap_bpb": round(vbpb_c - tbpb_c, 6),
                            "val_syn_bpb": round(vsyn_c, 6),
                            "val_cpy_bpb": round(vcpy_c, 6),
                        }
                        val_curve.append(pt)
                        if rank == 0:
                            print(f"[gap_probe {arm_name}] {pt}", flush=True)
                        while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                            curve_next_i += 1
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - member_clock0)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    mr, hr, er = opt.norm_ratios()
                    print(
                        f"m{m_idx} step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}) "
                        f"wr=({mr:.3f},{hr:.3f},{er:.3f})",
                        flush=True,
                    )

                stop_wall = (m_max_steps == 0 and elapsed_s >= m_budget_s)
                if not go or stop_wall or (m_max_steps > 0 and step >= m_max_steps):
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    })
                    break

                t_frac_next = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                if use_two_phase and (not phase_box["p2"]) and t_frac_next >= float(args.phase2_frac):
                    if m_max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total()) - member_clock0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, m_budget_s)
                    if t_frac_next >= float(args.phase2_frac):
                        loader.stop()
                        phase_box["p2"] = True
                        epoch_cache.clear()
                        epoch_cache[(cur_T, 0)] = pack_fn(cur_T, 0)
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 2000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=0, start_frac=0.0,
                            extra_stream=extra_stream,
                            prefix_min_warm=args.prefix_min_warm, prefix_ramp_end=args.prefix_ramp_end,
                            span_ref_mmap=span_ref_mmap, offs=offs,
                        )
                        if rank == 0:
                            print(
                                f"[m{m_idx} phase1->phase2] t={elapsed_s:.2f}s step={step} frac={t_frac_next:.3f} "
                                f"(switching to eval-aligned resolved=1 primary sampler)",
                                flush=True,
                            )
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if m_max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total()) - member_clock0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, m_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(stage_steps)
                        stg_dt = max(1e-6, elapsed_s - stage_start_s)
                        stage_log.append({
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "steps": stage_steps,
                            "end_s": round(elapsed_s, 2),
                            "step_s": round(stg_dt / max(1, stage_steps), 5),
                            "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                            "handoff": (int(ep_next), round(float(frac_next), 4)),
                        })
                        loader.stop()
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        if extra_stream is not None and not extra_stopped and cur_T != ex_cur_T:
                            extra_stream.set_target_T(cur_T)
                            ex_cur_T = cur_T
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            extra_stream=extra_stream,
                            prefix_min_warm=args.prefix_min_warm, prefix_ramp_end=args.prefix_ramp_end,
                            span_ref_mmap=span_ref_mmap, offs=offs,
                        )
                        if rank == 0:
                            print(
                                f"[m{m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            extra_stats_str = ""
            if extra_stream is not None:
                extra_stream.stop()
                extra_stats_str = extra_stream.stats_str()
                if rank == 0:
                    print(f"[extra {arm_name}] final stats: {extra_stats_str}", flush=True)
                extra_stream = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model.eval()
            row_nu_final = opt.sync_fp32_to_model()
            model.mark_weights_dirty()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

            # Capture final weight-norm ratios; keep shard-local SWA/EMA alive during fast holdout sweep
            try:
                final_wr = tuple(round(float(x), 4) for x in opt.norm_ratios())
            except Exception:
                final_wr = (1.0, 1.0, 1.0)
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Auto-gated Shard-Local Dense SWA / Dual-EMA check + Final Memorization-Gap Measurement on `val_probe_docs`
            swa_n_tot = int(opt.swa_n)
            swa_late_n_tot = int(opt.swa_late_n)
            ema_n_tot = int(opt.ema_n)
            swa_info = {"enabled": False, "n_snaps": swa_n_tot, "ema_n": ema_n_tot, "winner": "final"}
            val_sub = val_probe_docs if val_probe_docs else (val_doc_ids[:8] if val_doc_ids else [])
            if val_sub:
                bpb_final, syn_final, cpy_final = _eval_static_val_bpb(model, val_sub)
                tbpb_final, _, _ = (
                    _eval_static_val_bpb(model, train_probe_docs)
                    if train_probe_docs else (0.0, 0.0, 0.0)
                )

                cand_names = []
                if swa_n_tot >= 1:
                    cand_names.append("swa")
                    cand_names.append("swa_sph")
                    cand_names.append("swa_sph07")
                    cand_names.append("swa_sph05")
                    cand_names.append("blend_swa_final")
                if swa_late_n_tot >= 1:
                    cand_names.append("swa_late")
                    cand_names.append("swa_late_sph")
                if ema_n_tot >= 1:
                    cand_names.append("ema_fast")
                    cand_names.append("ema_slow")
                    cand_names.append("ema_slow_sph")
                    cand_names.append("ema_slow_sph075")
                    if swa_n_tot >= 1:
                        cand_names.append("blend_swa_ema")
                        cand_names.append("blend_swa_ema_sph")

                cand_scores = {"final": bpb_final}
                cand_syn = {"final": syn_final}
                cand_cpy = {"final": cpy_final}
                best_name = "final"
                best_bpb = bpb_final
                last_loaded = "final"
                for cname in cand_names:
                    if opt.sync_avg_to_model(cname):
                        last_loaded = cname
                        cbpb, csyn, ccpy = _eval_static_val_bpb(model, val_sub)
                        cand_scores[cname] = cbpb
                        cand_syn[cname] = csyn
                        cand_cpy[cname] = ccpy
                        if cbpb < best_bpb - 5e-5:
                            best_bpb = cbpb
                            best_name = cname

                if best_name != last_loaded:
                    if best_name == "final":
                        opt.restore_final_to_model()
                    else:
                        opt.sync_avg_to_model(best_name)
                model.mark_weights_dirty()

                tbpb_best = (
                    tbpb_final
                    if best_name == "final"
                    else (_eval_static_val_bpb(model, train_probe_docs)[0] if train_probe_docs else 0.0)
                )
                swa_info = {
                    "enabled": bool(best_name != "final"),
                    "winner": str(best_name),
                    "n_snaps": swa_n_tot,
                    "swa_late_n": swa_late_n_tot,
                    "ema_n": ema_n_tot,
                    "bpb_final": round(bpb_final, 6),
                    "bpb_best": round(best_bpb, 6),
                    "bpb_swa": round(cand_scores.get("swa", bpb_final), 6),
                    "gain": round(bpb_final - best_bpb, 6),
                    "val_syn_final": round(syn_final, 6),
                    "val_cpy_final": round(cpy_final, 6),
                    "val_syn_best": round(cand_syn.get(best_name, syn_final), 6),
                    "val_cpy_best": round(cand_cpy.get(best_name, cpy_final), 6),
                    "train_res1_final": round(tbpb_final, 6),
                    "gap_final": round(bpb_final - tbpb_final, 6),
                    "train_res1_best": round(tbpb_best, 6),
                    "gap_best": round(best_bpb - tbpb_best, 6),
                    "candidates": {k: round(v, 6) for k, v in cand_scores.items()},
                }
                if rank == 0:
                    c_str = " ".join(f"{k}={v:.5f}" for k, v in cand_scores.items())
                    print(
                        f"[swa/ema {arm_name}] snaps=(swa={swa_n_tot},late={swa_late_n_tot},ema={ema_n_tot}) "
                        f"{c_str} -> winner={best_name} (gain={bpb_final - best_bpb:+.5f})",
                        flush=True,
                    )
                    print(
                        f"[gap_final {arm_name}] raw=(tr={tbpb_final:.5f}, val={bpb_final:.5f}, gap={bpb_final - tbpb_final:+.5f}, syn={syn_final:.5f}, cpy={cpy_final:.5f}) "
                        f"best({best_name})=(tr={tbpb_best:.5f}, val={best_bpb:.5f}, gap={best_bpb - tbpb_best:+.5f}, "
                        f"syn={cand_syn.get(best_name, syn_final):.5f}, cpy={cand_cpy.get(best_name, cpy_final):.5f})",
                        flush=True,
                    )
            opt.clear_avgs()
            del opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Compile-away DualSurface fold (bit-exact `diff = 0.0`, 0.000s eval cost, linear with SWA/EMA & 1/tau*)
            with torch.no_grad():
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                    model.surface_rows = None
                if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                    model.head_surface_rows = None
                model.mark_weights_dirty()

            if args.fold_val_temp and val_doc_ids:
                tcal_docs = val_doc_ids if (not smoke_mode) else val_doc_ids[:8]
                swa_info["temp_cal"] = _fit_and_fold_val_temp(model, tcal_docs, arm_name)

            # Save pure-static member artifacts cleanly on rank 0
            if paired_mode:
                w_file = f"arm_{m_idx}.pt"
            else:
                w_file = "model.pt" if n_ens == 1 else f"model_{m_idx}.pt"
            save_err = [None]
            if rank == 0:
                try:
                    torch.save(model.state_dict(), os.path.join(args.out, w_file))
                except BaseException as exc:
                    traceback.print_exc()
                    save_err = [repr(exc)]
            if use_ddp:
                dist.broadcast_object_list(save_err, src=0)
            if save_err[0] is not None:
                raise RuntimeError(f"Rank-0 model save failed: {save_err[0]}")

            if loader is not None:
                loader.stop()
                loader = None
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            return {
                "idx": m_idx,
                "arm_name": arm_name,
                "model": mcfg,
                "weights_file": w_file,
                "summary": {
                    "arm_name": arm_name,
                    "reg": {
                        "emb_drop": m_emb_drop, "head_drop": m_head_drop, "h_drop": m_h_drop,
                        "mlp_drop": m_mlp_drop, "drop_path": m_drop_path, "drop_anneal_start": m_drop_anneal_start,
                        "muon_wd": m_muon_wd, "head_wd": m_head_wd, "emb_wd": m_emb_wd,
                    },
                    "norm_ratios": list(final_wr),
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "stages": stage_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "swa": swa_info,
                    "extra_stats": extra_stats_str,
                    "val_curve": val_curve,
                },
            }

        # Train 1 or 2 shared-tokenizer members sequentially
        member_results = []
        for spec in member_specs:
            member_results.append(train_one_member(spec))

        # Pure-static Ensemble Calibration (if K >= 2)
        ens_weights = [1.0 / n_ens] * n_ens
        ens_temps = [1.0] * n_ens
        ens_info = {"enabled": False}

        need_runner = (n_ens >= 2 and bool(val_doc_ids))
        if need_runner:
            if rank == 0:
                print(f"[post] loading pure-static runner for ens={n_ens} (wall={time.perf_counter()-t_wall0:.1f}s)...", flush=True)
            models_inf = []
            for mr in member_results:
                m_i = M.Inkling2Mini(mr["model"]).to(device)
                m_i.load_state_dict(torch.load(os.path.join(args.out, mr["weights_file"]), map_location=device))
                m_i.eval()
                models_inf.append(m_i)

            runner = M._M(
                models_inf[0], ctok, device, T_final,
                extra_models=models_inf[1:] if len(models_inf) > 1 else None,
                ens_weights=ens_weights,
                ens_temps=ens_temps,
            )

            ens_weights, ens_temps, ens_info = PS.calibrate_ensemble_weights(
                runner, ctok, toks, cats_mmap, offs, val_doc_ids,
                rank=rank, world=world, smoke_mode=smoke_mode,
            )
            runner.ens_weights = list(ens_weights)
            runner.ens_temps = list(ens_temps)

            del runner, models_inf
            if device.type == "cuda":
                torch.cuda.empty_cache()

        fin_err = [None]
        if rank == 0:
            try:
                paired_winner_info = None
                if paired_mode and len(member_results) >= 1:
                    def _arm_score(mr):
                        sw = mr["summary"].get("swa", {})
                        v = float(sw.get("bpb_best", 99.0))
                        return v if (math.isfinite(v) and v > 0.0) else 99.0

                    best_mr = min(member_results, key=_arm_score)
                    best_src = os.path.join(args.out, best_mr["weights_file"])
                    dst_model = os.path.join(args.out, "model.pt")
                    if os.path.isfile(best_src):
                        os.replace(best_src, dst_model)
                    for mr in member_results:
                        p_rm = os.path.join(args.out, mr["weights_file"])
                        if p_rm != dst_model and os.path.isfile(p_rm):
                            try:
                                os.remove(p_rm)
                            except OSError:
                                pass
                    best_mr["weights_file"] = "model.pt"
                    m0 = best_mr
                    paired_winner_info = {
                        "suite": paired_suite,
                        "winner_arm": best_mr["arm_name"],
                        "winner_idx": int(best_mr["idx"]),
                        "winner_val_bpb": round(_arm_score(best_mr), 6),
                    }
                    print("\n=== [PAIRED_SUMMARY] Group B Controlled Multi-Epoch Arms ===", flush=True)
                    print(
                        f"{'arm':<18} {'steps':>6} {'toksB':>6} {'raw_tr':>8} {'raw_val':>8} {'raw_gap':>8} "
                        f"{'best_cand':<13} {'best_tr':>8} {'best_val':>8} {'best_gap':>8} {'wr(m,h,e)':<22}",
                        flush=True,
                    )
                    for mr in member_results:
                        sm = mr["summary"]
                        sw = sm.get("swa", {})
                        wr = sm.get("norm_ratios", [1.0, 1.0, 1.0])
                        mark = "*" if mr["idx"] == best_mr["idx"] else " "
                        print(
                            f"{mark}{mr['arm_name']:<17} {sm['steps']:>6d} {sm['total_tokens']/1e9:>6.3f} "
                            f"{sw.get('train_res1_final', 0.0):>8.5f} {sw.get('bpb_final', 99.0):>8.5f} {sw.get('gap_final', 0.0):>+8.5f} "
                            f"{str(sw.get('winner', 'final')):<13} {sw.get('train_res1_best', 0.0):>8.5f} {sw.get('bpb_best', 99.0):>8.5f} "
                            f"{sw.get('gap_best', 0.0):>+8.5f} ({wr[0]:.3f},{wr[1]:.3f},{wr[2]:.3f})",
                            flush=True,
                        )
                    print(f"=== [PAIRED_WINNER] exported {best_mr['arm_name']} -> model.pt (val_res1={_arm_score(best_mr):.5f}) ===\n", flush=True)
                    with open(os.path.join(args.out, "paired_summary.json"), "w", encoding="utf-8") as pf:
                        json.dump({"winner": paired_winner_info, "arms": [mr["summary"] for mr in member_results]}, pf, indent=2)
                else:
                    m0 = member_results[0]
                cfg_out = {
                    "model": m0["model"],
                    "tokenizer_path": tok_src_path,
                    "paired_winner": paired_winner_info,
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "tok_fit_s": round(t_tok_fit, 2),
                        "retok_s": round(retok_stats["retok_s"], 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "triton_trunk": bool(M._InklingTritonAttn is not None),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "members": [mr["summary"] for mr in member_results],
                        "ensemble_cal": ens_info,
                    },
                }
                if n_ens >= 2:
                    cfg_out["ensemble"] = {
                        "weights": [float(w) for w in ens_weights],
                        "temps": [float(t) for t in ens_temps],
                        "members": [
                            {
                                "model": mr["model"],
                                "weights_file": mr["weights_file"],
                            }
                            for mr in member_results
                        ],
                    }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                tot_steps = sum(mr["summary"]["steps"] for mr in member_results)
                tot_toks = sum(mr["summary"]["total_tokens"] for mr in member_results)
                print(
                    f"[done] ensemble={n_ens} total_steps={tot_steps} total_toks={tot_toks/1e9:.3f}B "
                    f"wall={time.perf_counter()-t_wall0:.1f}s ens={ens_info}",
                    flush=True,
                )
            except BaseException as exc:
                traceback.print_exc()
                fin_err = [repr(exc)]
        if use_ddp:
            dist.broadcast_object_list(fin_err, src=0)
        if fin_err[0] is not None:
            raise RuntimeError(f"Rank-0 finalization failed: {fin_err[0]}")
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_stream is not None:
            try:
                extra_stream.stop()
            except Exception:
                pass
        if device.type == "cuda":
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
