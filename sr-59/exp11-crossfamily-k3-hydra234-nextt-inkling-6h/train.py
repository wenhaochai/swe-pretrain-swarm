"""Group [C][6h] Cross-Family K=3 Heterogeneous Flagship Trainer
(`sr-59/exp11-crossfamily-k3-hydra234-nextt-inkling-6h`):
  - M0 (460.7M, 34% wall): Zero-Pad MHGAU Deep-24L (`24L x 1024D x 2560M`, `HydraOut234PerNorm` primes `16381,16369,16363`)
  - M1 (406.1M, 32% wall): Zero-Pad MHGAU Wide-16L (`16L x 1024D x 4096M`, `HydraOut234PerNorm` primes `16349,16339,16333`)
  - M2 (317.3M, 34% wall): 1-Pass NextT Inkling 2 Mini (`18L x 1024D x 3072I`, `16Q/4KV`, `BoundFull [L3,L9,L15]`,
    `Canon-D`, `XSA(all)`, `Smear`, `Canon-Emb`, `SublayerScale(2.0, 0.5)`, `BoundaryLexMixV (use_x0_ve=1)`,
    `x0_gates`, `SplitBand-FA3`, `HydraOut234PerNorm` primes `16319,16301,16273`)
  - Shared verified stack: Disjoint-Prime `HydraOut234PerNorm` + `1-sqrt(0.65)` WSD + `ArgsOnly-LSE0(mpt=8.0)` +
    `SystemBodyMacro` + `OpenHandsBashNorm` + Non-Skipping `StageLoader` + Strictly Post-Extra Re-Origined
    Power-EMA (`0.77`) / Sphere-SWA (`0.84`) + OOS-Gated 50/50 Hybrid Linear+PoE Calibration (`0` TTA).
"""
import os
import tempfile

# Cause N2 Hardening: Per-PID, per-rank writable /tmp JIT caches + TMPDIR BEFORE `import torch` / `triton`
# to avoid overlayfs EPERM in Inductor cpp_builder (nanotb/394) and GPFS lock races.
if not os.environ.get("_NANOTB_JIT_INIT"):
    _local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    _jit_root = f"/tmp/nanotb_jit_{os.getpid()}_r{_local_rank_env}"
    for _sub in ("tmp", "triton", "inductor", "torch_ext"):
        os.makedirs(f"{_jit_root}/{_sub}", mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_jit_root}/tmp"
    tempfile.tempdir = f"{_jit_root}/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["_NANOTB_JIT_INIT"] = "1"

import argparse
import collections
import copy
import gc
import glob
import hashlib
import heapq
import json
import math
import multiprocessing
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch._dynamo as _dyn
    _dyn.config.cache_size_limit = max(64, int(getattr(_dyn.config, "cache_size_limit", 8)))
    if hasattr(_dyn.config, "recompile_limit"):
        _dyn.config.recompile_limit = max(64, int(_dyn.config.recompile_limit))
    if hasattr(_dyn.config, "accumulated_cache_size_limit"):
        _dyn.config.accumulated_cache_size_limit = max(256, int(_dyn.config.accumulated_cache_size_limit))
except Exception:
    pass

# Disjoint prime table triples per ensemble member (`M0/M1/M2`): eliminates shared n-gram hash
# collisions across ensemble members for 0 extra FLOPs and 0 extra parameters.
_HYDRA_PRIME_TRIPLES = (
    (16381, 16369, 16363),
    (16349, 16339, 16333),
    (16319, 16301, 16273),
)
_HYDRA_PRIME_TRIPLES_SMOKE = (
    (1021, 1019, 1013),
    (1009, 997, 991),
    (983, 977, 971),
)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
from atomic_tagger import AtomicThinkMixin
from bpe_buffer import worker_encoder
import cuda_kernels as CK
import extra_streamer as ES
import lexical as LEX
import model as M
import optim_zero1 as OZ
from source_bytes import PackedBytes
from work_split import token_bounds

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
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,2048,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2560)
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
    ap.add_argument("--use_k_ro_bias", type=int, default=1)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.65)
    ap.add_argument("--min_lr_frac", type=float, default=0.05)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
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
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    # Group [C] Deep-24 Scale + Asymmetric [0,23] Softcap (MHGAU) / Uncapped (Inkling) + Pre-Cooldown Extra Anneal + RNPM/OpenHandsBashNorm/OpenHandsNorm/ExtraANorm
    ap.add_argument("--logit_softcap", type=int, default=1)
    ap.add_argument("--ink_logit_softcap", type=int, default=0)
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--neftune_eta", type=float, default=0.0)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_enable_b", type=int, default=1)
    ap.add_argument("--extra_enable_c", type=int, default=1)
    ap.add_argument("--extra_mix_prob", type=float, default=0.58)
    ap.add_argument("--extra_cd_start", type=float, default=0.56)
    ap.add_argument("--extra_cd_end", type=float, default=0.76)
    ap.add_argument("--extra_shard_toks", type=int, default=12000000)
    ap.add_argument("--extra_max_toks_scale", type=float, default=1.6)
    ap.add_argument("--extra_workers", type=int, default=6)
    ap.add_argument("--extra_role_gate", type=int, default=0)
    ap.add_argument("--extra_args_scale", type=float, default=1.00)
    ap.add_argument("--extra_off_scale", type=float, default=0.85)
    ap.add_argument("--sub10", type=int, default=0)
    # Group [B] Zero-Eval-Cost Anti-Memorization + Power-EMA / Sphere-SWA + AdamC Controls (`0.000s` inference overhead)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    ap.add_argument("--adamc_wd", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--drop_head", type=float, default=0.03)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.77)
    ap.add_argument("--pema_gamma", type=float, default=1.94)
    ap.add_argument("--val_docs", type=int, default=48)
    ap.add_argument("--seen_eval_docs", type=int, default=16)
    ap.add_argument("--eval_milestones", type=str, default="2500,5000,7500")
    ap.add_argument("--target_train_wall", type=float, default=20880.0)
    # Group [C][6h] Cross-Family K=3 Heterogeneous Flagship (`1.184B` total):
    #   M0 (460.7M, 34% wall): Zero-Pad MHGAU Deep-24L (24x1024x2560, asym23, HydraOut234PerNorm)
    #   M1 (406.1M, 32% wall): Zero-Pad MHGAU Wide-16L (16x1024x4096, asym23, HydraOut234PerNorm)
    #   M2 (317.3M, 34% wall): 1-Pass NextT Inkling 2 Mini (18x1024x3072, BoundaryLexMixV, x0_gates, HydraOut234PerNorm)
    ap.add_argument("--arch", type=str, default="mhgau", choices=["mhgau", "inkling_2_mini"])
    ap.add_argument(
        "--ensemble_mode",
        type=str,
        default="cross_family_k3",
        choices=["inkling_hetero_k3", "custom", "single_inkling24", "cross_family_k3", "mhgau_k3"],
    )
    ap.add_argument("--m0_arch", type=str, default="mhgau")
    ap.add_argument("--m1_arch", type=str, default="mhgau")
    ap.add_argument("--m2_arch", type=str, default="inkling_2_mini")
    ap.add_argument("--ink_inter", type=int, default=3072)
    ap.add_argument("--ink_kv_heads", type=int, default=4)
    ap.add_argument("--ink_window", type=int, default=1024)
    ap.add_argument("--ink_rel_ext", type=int, default=1024)
    ap.add_argument("--ink_d_rel", type=int, default=16)
    ap.add_argument("--ink_fourier_rel_near", type=int, default=64)
    ap.add_argument("--ink_fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--ink_block_size", type=int, default=3)
    ap.add_argument("--ink_full_every", type=int, default=6)
    ap.add_argument("--ink_full_offset", type=int, default=3)
    ap.add_argument("--ink_loop_passes", type=int, default=1)
    ap.add_argument("--ink_loop_start", type=int, default=3)
    ap.add_argument("--ink_loop_end", type=int, default=15)
    ap.add_argument("--ink_eval_passes", type=int, default=0)
    ap.add_argument("--ink_canon_d", type=int, default=1)
    ap.add_argument("--ink_xsa_mode", type=str, default="all", choices=["none", "all", "full"])
    ap.add_argument("--ink_depth_heads", type=int, default=1)
    ap.add_argument("--ink_unit_sconv", type=int, default=0)
    ap.add_argument("--ink_q_sconv", type=int, default=0)
    ap.add_argument("--ink_canon_emb", type=int, default=1)
    ap.add_argument("--ink_smear", type=int, default=1)
    ap.add_argument("--ink_sublayer_scale", type=int, default=1)
    ap.add_argument("--ink_indep_head", type=int, default=1)
    ap.add_argument("--ink_x0_ve", type=int, default=1)
    ap.add_argument("--ink_ckpt_every", type=int, default=1)
    ap.add_argument("--ink_split_ckpt", type=int, default=1)
    ap.add_argument("--ink_auto_ckpt", type=int, default=1)
    ap.add_argument("--ink_auto_ckpt_max_gib", type=float, default=66.0)
    ap.add_argument("--head_marginal_mass", type=float, default=1.0)
    ap.add_argument("--head_marginal_mpt", type=float, default=8.0)
    ap.add_argument("--use_hydra_out", type=int, default=1)
    ap.add_argument("--hydra_dim", type=int, default=64)
    ap.add_argument("--hydra_per_norm", type=int, default=1)
    ap.add_argument("--hydra_gate_init", type=float, default=0.25)
    ap.add_argument("--ink_x0_gates", type=int, default=1)
    ap.add_argument("--ink_x0_gate_init", type=float, default=0.25)
    ap.add_argument("--wsd_shape", type=str, default="1sqrt", choices=["linear", "1sqrt"])
    ap.add_argument("--ensemble_k", type=int, default=3)
    ap.add_argument("--m0_wall_frac", type=float, default=0.34)
    ap.add_argument("--m1_wall_frac", type=float, default=0.32)
    ap.add_argument("--m2_wall_frac", type=float, default=0.34)
    ap.add_argument("--m1_layers", type=int, default=16)
    ap.add_argument("--m1_mlp_dim", type=int, default=4096)
    ap.add_argument("--m1_lr_mult", type=float, default=0.88)
    ap.add_argument("--m1_short_window", type=int, default=1024)
    ap.add_argument("--m1_window_schedule", type=str, default="1024,2048,4096,8192,-1")
    ap.add_argument("--m1_holo_gammas", type=str, default="0.30,0.60,0.85")
    ap.add_argument("--m1_rope_theta", type=float, default=750000.0)
    ap.add_argument("--m1_seed_offset", type=int, default=1007)
    ap.add_argument("--m1_extra_mix_prob", type=float, default=0.62)
    ap.add_argument("--m1_extra_cd_start", type=float, default=0.56)
    ap.add_argument("--m1_extra_cd_end", type=float, default=0.76)
    ap.add_argument("--m1_neftune_eta", type=float, default=0.0)
    ap.add_argument("--m2_layers", type=int, default=18)
    ap.add_argument("--m2_mlp_dim", type=int, default=3072)
    ap.add_argument("--m2_lr_mult", type=float, default=0.90)
    ap.add_argument("--m2_short_window", type=int, default=1024)
    ap.add_argument("--m2_window_schedule", type=str, default="1024,2048,4096,-1")
    ap.add_argument("--m2_holo_gammas", type=str, default="0.38,0.68,0.88")
    ap.add_argument("--m2_rope_theta", type=float, default=500000.0)
    ap.add_argument("--m2_seed_offset", type=int, default=2027)
    ap.add_argument("--m2_extra_mix_prob", type=float, default=0.44)
    ap.add_argument("--m2_extra_cd_start", type=float, default=0.52)
    ap.add_argument("--m2_extra_cd_end", type=float, default=0.70)
    ap.add_argument("--m2_neftune_eta", type=float, default=0.0)
    ap.add_argument("--m2_one_win_per_sess", type=int, default=0)
    ap.add_argument("--m2_golden_part_tile", type=int, default=1)
    ap.add_argument("--m2_ctx_warmup", type=int, default=8192)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, re, shutil, subprocess, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen([gz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(4194304)
                if not buf:
                    break
                yield buf
            rc = p.wait()
            if rc == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip") as s:
            while True:
                buf = s.read(4194304)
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
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    rows.append(f"{rv}\t{rk}\t{ik}\n")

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
                rows.append(f"{rvi}\t{rk}\t{ik}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""

class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 110.0):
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

    def try_join(self, max_wait_s: float = 0.0, force_kill: bool = False):
        if self._proc is None:
            return self.result, self.elapsed_s, self.error
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                self._proc.wait()
                self._proc = None
                self.error = f"timeout>{self.timeout_s:.0f}s"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            self._proc = None
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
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
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts)
            self.elapsed_s = time.perf_counter() - self._t0
            self.cleanup_tmp()
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = str(exc)
            self.cleanup_tmp()
            return None, time.perf_counter() - self._t0, self.error

    def join(self):
        rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
        return self.try_join(max_wait_s=rem, force_kill=True)

    def cleanup_tmp(self):
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass
            self._tmp_path = None

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        self.cleanup_tmp()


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
        self.packed = PackedBytes(pb)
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
        return self.packed.text(toks[lo:hi]), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip intrinsic repository name strictly after the system header (`path:<repo>` or `""`)."""
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return ""
    return f"path:{c.most_common(1)[0][0]}"


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    if user_start <= 0:
        eot_pos = s.find("<|eot_id|>")
        if 0 <= eot_pos < 16384:
            user_start = eot_pos + 10
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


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
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY.

    Pass 1 accepts <=1 slice per unique path-extracted repo hash; rejected duplicates go into `overflow`
    so remaining budget up to `max_mb` fills with zero extra decoding. Samples 95% post-system contiguous
    `slice_toks` slices (5% prefixes) plus up to `tc_frac` raw `<tool_call>` spans.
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
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append(s)

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans = []
    tc_bytes = 0
    if tc_budget > 0:
        for s in texts:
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

    chunks = []
    for s in texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    sys_counts = collections.Counter()
    if src_dec.eot_id is not None:
        for idx in cand_idxs[:128]:
            lo_s, hi_s = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo_s:min(hi_s, lo_s + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo_s, lo_s + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
    sys_bodies_list = [body for body, n in sys_counts.most_common(4) if n >= 4]

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_bodies_list))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    system_bodies = {body: nxt + j for j, body in enumerate(sys_bodies_list)}
    nxt += len(sys_bodies_list)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    # 100% /tmp staging (0 bytes in shared memory tmpfs so NCCL/CUDA IPC shm never exhausts; nanotb/379)
    bases = (tempfile.gettempdir(), fallback_parent)
    for base in bases:
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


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
    bs_enc = 64

    with open(shard_path, "wb") as f_sh:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos:pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                parts.append(arr)
                my_lens.append(n_i)
            if parts:
                f_sh.write(np.concatenate(parts).tobytes())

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
class _BaseToolArgsTokenTagger:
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
        self.pb_lens = tok.pb_lens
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

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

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
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[:len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = 6

                full_cat[c_start:q + 1] = loc_cat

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

        # Collision-free transducer-canonicalized prequential split (6 vs 7) + hindsight copy-source tag (8):
        # `canon_lut` maps single/double-escaped JSON tokens -> raw AND `cat -n` gutters (`\n    43\t`) -> `\n`,
        # matching `<tool_args>` lines copied from `cat -n` `<tool_response>` outputs in ONE exact `searchsorted` pass.
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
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


class ToolArgsTokenTagger(AtomicThinkMixin, _BaseToolArgsTokenTagger):
    pass


def pretag_corpus_parallel(
    toks: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Tags all sessions in `toks` ONCE across all `world` ranks in parallel before `clock.init()`,
    writing `merged_cats.u8` (`1 byte/tok`, bit-exact to per-step `tag_session_slice`).
    """
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    if rank == 0:
        with open(cats_path, "wb") as f_c:
            f_c.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    if d1 > d0 and total_toks > 0:
        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            buf_parts = []
            buf_start = int(offs[d0, 0])
            buf_bytes = 0
            for s_idx in range(d0, d1):
                slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                L = shi - slo
                if L <= 0:
                    continue
                has_eos = int(toks[shi - 1]) == eos_id
                ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, L)
                buf_parts.append(c_arr)
                buf_bytes += L
                if buf_bytes >= (8 << 20):
                    raw_b = np.concatenate(buf_parts).tobytes()
                    os.pwrite(fd_out, raw_b, buf_start)
                    buf_start += len(raw_b)
                    buf_parts.clear()
                    buf_bytes = 0
            if buf_parts:
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
        finally:
            os.close(fd_out)

    if use_ddp:
        dist.barrier()
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    return cats_mmap, round(time.perf_counter() - t0, 2)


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
            counts += np.bincount(cats_mmap[slo:shi], minlength=9)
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


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        singletons = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
    else:
        singletons = []

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in set(singletons)]
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in set(singletons)]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    return sorted(int(x) for x in singletons[:k_holdout])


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
):
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta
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

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Fixed sampler (no `/ mean_q[repo_ids]` inversion that canceled `res0_rel` on `res0`-only repos)
    score = repo_w[repo_ids] * q_raw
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

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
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
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                rest_grp = grp[1:]
            else:
                rest_grp = grp
            if rest_grp:
                u0 = float(rng.random())
                r_idxs = np.asarray(rest_grp, dtype=np.int64)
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
    golden_part_tile: bool = False,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions via Golden-Partition / 1-Window Rotating FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    phi = 0.6180339887498949
    full_bins = []
    short_segs = []
    n_sh = len(sess_hashes) if sess_hashes is not None else 0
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
        elif golden_part_tile:
            warm_p = min(max(128, int(ctx_warmup), T // 8), T // 4)
            full_bins.append([(s_idx, slo, slo + T, 0)])
            cur = T
            hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if s_idx < n_sh else ((s_idx * 2654435761) & 0xFFFFFFFF)
            max_shift = min(max(0, S - warm_p), max(0, n - T - warm_p))
            if int(epoch) >= 1 and max_shift > 0:
                phi_frac = ((int(epoch) * phi) + (hv / 4294967296.0)) % 1.0
                shift = min(max_shift, int(phi_frac * (max_shift + 1)))
            else:
                shift = 0
            first_cont = True
            while cur < n:
                if first_cont:
                    lo = T - warm_p - shift
                    sf = T - lo
                    first_cont = False
                else:
                    lo = cur - warm_p
                    sf = warm_p
                hi = min(n, lo + T)
                seg_len = hi - lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                cur = hi
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = prev - lo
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
    golden_part_tile: bool = False,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                golden_part_tile=golden_part_tile,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        golden_part_tile=golden_part_tile,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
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
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp: bool = True,
    orphan_prefix: int = 4096,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` with rotated-prefix orphan-copy damping (`cat=9`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            if orphan_damp and sf > 0 and orphan_prefix > sf:
                c_seg = np.array(cats_mmap[a_lo + sf:a_hi], dtype=np.uint8, copy=True)
                damp_end = min(len(c_seg), orphan_prefix - sf)
                if damp_end > 0:
                    pre = c_seg[:damp_end]
                    pre[pre == 7] = 9
                cats[pos + sf:pos + L] = c_seg
            else:
                cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1)


class ExtraPool:
    """Thread-safe hot-mounted `/data/train/extra/` shard pool with RNPM tier weights + 20-cat ExtraRoleGate."""

    TIER_WEIGHTS = {
        "n0": 0.34, "n1": 0.30, "bj": 0.20, "oh": 0.16,
        "a": 0.34, "b3": 0.25, "c": 0.20, "b": 0.15,
    }

    def __init__(
        self,
        extra_dir: str,
        role_gate: bool = True,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        ctx_warmup: int = 8192,
    ):
        self.extra_dir = extra_dir
        self.role_gate = bool(role_gate)
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.ctx_warmup = int(ctx_warmup)
        self.lock = threading.Lock()
        self.shards_by_tier: dict[str, list[ES.MountedExtraShard]] = {}
        self.mounted_stems: set[str] = set()
        self._carry: dict[str, collections.deque] = {}
        self.p_extra: float = 0.0
        self.total_toks: int = 0

    def mount_shards(self, new_specs: list[tuple[str, str]]) -> int:
        added = 0
        for tier, stem in new_specs:
            if stem in self.mounted_stems:
                continue
            try:
                sh = ES.MountedExtraShard(self.extra_dir, tier, stem)
            except Exception:
                continue
            if sh.n_docs <= 0:
                continue
            with self.lock:
                self.shards_by_tier.setdefault(tier, []).append(sh)
                self.mounted_stems.add(stem)
                self._carry.setdefault(stem, collections.deque(maxlen=64))
                self.total_toks += sh.n_toks
                added += 1
        return added

    def has_shards(self) -> bool:
        return len(self.mounted_stems) > 0

    def set_p_extra(self, p: float):
        self.p_extra = max(0.0, min(1.0, float(p)))

    def reset_cursors(self):
        with self.lock:
            for sl in self.shards_by_tier.values():
                for sh in sl:
                    sh.perm = None
                    sh.cursor = 0
            for dq in self._carry.values():
                dq.clear()

    def _pop_doc(self, sh: ES.MountedExtraShard, rng: np.random.Generator) -> int:
        with self.lock:
            dq = self._carry.get(sh.stem)
            if dq:
                return int(dq.popleft())
            return sh.next_doc(rng)

    def _stash_doc(self, sh: ES.MountedExtraShard, d: int):
        with self.lock:
            dq = self._carry.setdefault(sh.stem, collections.deque(maxlen=64))
            if len(dq) < 64:
                dq.append(int(d))

    def sample_bin(self, T: int, bos_id: int, eos_id: int, rng: np.random.Generator):
        with self.lock:
            avail_tiers = [t for t, lst in self.shards_by_tier.items() if lst]
            if not avail_tiers:
                return None
            weights = np.array([self.TIER_WEIGHTS.get(t, 0.15) for t in avail_tiers], dtype=np.float64)
            weights /= weights.sum()
            tier = avail_tiers[int(rng.choice(len(avail_tiers), p=weights))]
            sh_list = self.shards_by_tier[tier]
            sh = sh_list[int(rng.integers(0, len(sh_list)))]

        ids_1d = np.full(T, bos_id, dtype=np.int64)
        cats_1d = np.zeros(T, dtype=np.uint8)
        elig_1d = np.zeros(T, dtype=bool)
        warm_ex = min(max(128, int(self.ctx_warmup)), max(1, T // 4)) if T >= 512 else 0
        pos = 0
        guard = 0
        miss_streak = 0
        while pos < T and guard < 64:
            rem = T - pos
            if pos > 0 and rem < min(2048, max(256, T // 8)):
                break
            guard += 1
            d = self._pop_doc(sh, rng)
            slo, shi = int(sh.offs[d, 0]), int(sh.offs[d, 1])
            d_len = shi - slo
            if d_len <= 1:
                continue
            if d_len <= rem:
                ids_1d[pos : pos + d_len] = sh.toks[slo:shi]
                cats_1d[pos : pos + d_len] = sh.cats[slo:shi]
                elig_1d[pos : pos + d_len] = True
                pos += d_len
                miss_streak = 0
            elif pos == 0:
                # Long extra doc (`d_len > T`): 45% eval-aligned head window (`sf=0`, full SystemBody + issue)
                # + 55% causal-warmed continuation (`sf > 0`, zero-loss `elig_1d[:warm_ex] = False` warmup)
                max_sf = d_len - T
                if rng.random() < 0.45 or max_sf <= 0:
                    sf = 0
                else:
                    sf = int(rng.integers(1, max_sf + 1))
                ids_1d[:] = sh.toks[slo + sf : slo + sf + T]
                c_sl = np.asarray(sh.cats[slo + sf : slo + sf + T], dtype=np.uint8).copy()
                if sf > 0:
                    if warm_ex > 0:
                        elig_1d[:warm_ex] = False
                        elig_1d[warm_ex:] = True
                    else:
                        elig_1d[:] = True
                    if self.orphan_damp:
                        op_end = min(T, warm_ex + self.orphan_prefix)
                        c_sl[warm_ex:op_end][c_sl[warm_ex:op_end] == 7] = 9
                else:
                    elig_1d[:] = True
                cats_1d[:] = c_sl
                pos = T
            else:
                # Non-empty bin (`pos > 0`) and `d_len > rem`: never chop a tiny system-prompt prefix or discard `d`!
                miss_streak += 1
                if miss_streak >= 6:
                    if rem > T // 2:
                        # `rem > T // 2` (>16K tokens at 32K): large enough for a multi-turn head slice (`sf=0`)
                        ids_1d[pos:T] = sh.toks[slo : slo + rem]
                        cats_1d[pos:T] = sh.cats[slo : slo + rem]
                        elig_1d[pos:T] = True
                        pos = T
                    else:
                        self._stash_doc(sh, d)
                    break
                self._stash_doc(sh, d)
        _pad_tail_2048(ids_1d, pos, T, eos_id)
        if self.role_gate and pos > 0:
            cats_1d[:pos] = cats_1d[:pos] + np.uint8(10)
        return ids_1d, cats_1d, elig_1d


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
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        extra_pool: ExtraPool | None = None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.extra_pool = extra_pool
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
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

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step
        self._last_cursor = (int(self._cur_ep), float(self.ep_step) / float(max(1, self.n_ep_steps)))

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
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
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
        """Returns exact primary `(cur_ep, ep_frac)` after consumed microbatches (0% primary bins skipped under +extra/)."""
        if self._started and self._last_cursor is not None:
            return self._last_cursor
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
            self._last_cursor = (int(self._cur_ep), float(self.ep_step) / float(max(1, self.n_ep_steps)))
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
            self._thr.join(timeout=2.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        prim_step = self.ep_step
        prim_j = 0
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        extra_rng = np.random.default_rng((self.data_seed, 7919, self.lo, T))
        try:
            self._load_epoch(ep)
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

                p_ex = self.extra_pool.p_extra if (self.extra_pool is not None and self.extra_pool.has_shards()) else 0.0
                for j in range(self.bl):
                    ex_res = None
                    if p_ex > 0.0 and extra_rng.random() < p_ex:
                        ex_res = self.extra_pool.sample_bin(T, self.bos_id, self.eos_id, extra_rng)
                    if ex_res is not None:
                        ids_1d, cats_1d, elig_1d = ex_res
                    else:
                        if prim_step >= self.n_ep_steps:
                            ep += 1
                            prim_step = 0
                            prim_j = 0
                            self._load_epoch(ep)
                        b_idx = int(self._perm[prim_step * self.B + self.lo + prim_j])
                        prim_j += 1
                        if prim_j >= self.bl:
                            prim_j = 0
                            prim_step += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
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

                item = (slot_idx, cu_len, mx, ep, prim_step, self.n_ep_steps)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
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
        slot_idx, cu_len, mx, cur_ep, cur_pstep, cur_nst = item
        self._last_cursor = (int(cur_ep), float(cur_pstep) / float(max(1, cur_nst)))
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




# --------------------- Training-Only Detached-Head `<tool_call>` Multi-Horizon MTP Adapter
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


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling Schedule
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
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
        dec_u = math.sqrt(cd_prog) if str(wsd_shape) == "1sqrt" else cd_prog
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * dec_u)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac


def pick_seen_eval_docs(
    offs: np.ndarray,
    p_inc: np.ndarray,
    train_excl_set: set,
    k_seen: int,
    seed: int,
    T: int,
) -> list:
    """Deterministic length-stratified subset of active training sessions (`seen_train` probe for memorization gap)."""
    if k_seen <= 0 or len(offs) == 0:
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_len = min(2048, max(64, T // 8))
    cands = [
        d for d in range(len(offs))
        if (d not in train_excl_set) and (float(p_inc[d]) > 0.0) and (int(lens[d]) >= min_len)
    ]
    if len(cands) < k_seen:
        cands = [d for d in range(len(offs)) if (d not in train_excl_set) and (int(lens[d]) >= 16)]
    if not cands:
        return []
    cands.sort(key=lambda d: (int(lens[d]), d))
    if len(cands) <= k_seen:
        return cands
    rng = np.random.default_rng((int(seed), 4242))
    order = np.linspace(0, len(cands) - 1, k_seen, dtype=np.int64)
    chosen = sorted({int(cands[int(idx)]) for idx in order})
    if len(chosen) < k_seen:
        rem = [d for d in cands if d not in set(chosen)]
        rng.shuffle(rem)
        chosen.extend(rem[: k_seen - len(chosen)])
        chosen.sort()
    return chosen[:k_seen]


@torch.no_grad()
def eval_docs_tool_args_bpb(
    model,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    bf16_layer_views=None,
    w_ve_all_leaf=None,
    head_weight: torch.Tensor = None,
) -> tuple[float, int]:
    """Exact distributed `<tool_args>` BPB (`cats in {6, 7}`) at native `T=32,768, stride=16,384` (~0.3s on 8xH100)."""
    docs_list = list(eval_docs)
    if not docs_list:
        return 99.0, 0
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        is_ink = isinstance(model, M.Inkling2Mini)
        T = int(model.c["seq_len"])
        S = max(1, T // 2)
        rope = (
            None
            if is_ink
            else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
        )
        eot_id = ctok.token_to_id("<|eot_id|>")
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens

        if head_weight is not None:
            W = head_weight
        elif model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t()
        hb = getattr(model, "head_bias", None)
        hb_f32 = hb.float() if (hb is not None and hb.numel() == W.shape[0] and bool((hb != 0).any())) else None
        ink_eval_passes = int(model.c.get("eval_passes", model.c.get("loop_num_passes", 1))) if is_ink else 1

        my_docs = docs_list[rank::world]
        tot_nll = 0.0
        tot_bytes = 0
        for doc in my_docs:
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while True:
                hi = min(n, lo + T)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    if is_ink:
                        cu, mx_d = M.doc_boundaries(ids[None], eos_id)
                        h = model.hidden(ids, cu, mx_d, num_passes=ink_eval_passes)
                    else:
                        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                        sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
                        h = model.hidden(
                            ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                            log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                            sink_local=sl,
                            bf16_layer_views=bf16_layer_views,
                            w_ve_all_leaf=w_ve_all_leaf,
                        )
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt = ids.index_select(0, q_ix + 1)
                    for c0 in range(0, len(q_ix), 512):
                        qc = q_ix[c0 : c0 + 512]
                        tc = tgt[c0 : c0 + 512]
                        hq = h.index_select(0, qc)
                        if use_fp32_mm:
                            logits = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                        else:
                            logits = hq.float() @ W_fp32_t
                        if hb_f32 is not None:
                            logits.add_(hb_f32)
                        if bool(model.c.get("logit_softcap", False)):
                            M.apply_logit_softcap_(logits)
                        lse = torch.logsumexp(logits, dim=-1)
                        nll = lse - logits.gather(1, tc[:, None])[:, 0]
                        tot_nll += float(nll.sum().item())
                    tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

        stats = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        all_nll = float(stats[0].item())
        all_bytes = int(round(float(stats[1].item())))
        if all_bytes <= 0:
            return 99.0, 0
        return (all_nll / math.log(2.0)) / float(all_bytes), all_bytes
    finally:
        if was_training:
            model.train()

_FUSED_SETUP_CTX = None


def _compute_doc_hashes_arr(arr_u16: np.ndarray, tagger):
    n_t = len(arr_u16)
    if n_t == 0:
        return np.uint64(0), np.uint64(0)
    head = arr_u16[:min(n_t, 4096)]
    end_u = _find_first_asst_pos(head, tagger)
    if end_u < 0 and n_t > 4096:
        head = arr_u16[:min(n_t, 32768)]
        end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return np.uint64(ph), np.uint64(sh)


def _fused_worker_pass1(task):
    w_id, d0, d1 = task
    src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir = _FUSED_SETUP_CTX
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    tok_sh_path = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    n_slice = max(0, d1 - d0)
    lens = np.empty(n_slice, dtype=np.int64)
    phs = np.empty(n_slice, dtype=np.uint64)
    shs = np.empty(n_slice, dtype=np.uint64)
    repo_fbs = [""] * n_slice

    enc = worker_encoder(ctok)
    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_name_str(s) if s else ""
            ids_body = enc(s) if s else []
            n_i = len(ids_body) + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if len(ids_body):
                arr[p_w:p_w + len(ids_body)] = ids_body
                p_w += len(ids_body)
            if he:
                arr[p_w] = eos_id

            ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            ph, sh = _compute_doc_hashes_arr(arr, tagger)

            lens[k_loc] = n_i
            phs[k_loc] = ph
            shs[k_loc] = sh
            tok_buf.append(arr)
            cat_buf.append(c_arr)
            buf_toks += n_i
            if buf_toks >= (4 << 20):
                f_tok.write(np.concatenate(tok_buf).tobytes())
                f_cat.write(np.concatenate(cat_buf).tobytes())
                tok_buf.clear()
                cat_buf.clear()
                buf_toks = 0
        if tok_buf:
            f_tok.write(np.concatenate(tok_buf).tobytes())
            f_cat.write(np.concatenate(cat_buf).tobytes())
    return w_id, lens, phs, shs, repo_fbs


def _fused_worker_merge(task):
    w_id, tok_off_elems, tok_len_elems, tmp_dir = task
    tok_sh_path = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    merged_u16 = os.path.join(tmp_dir, "merged.u16")
    merged_u8 = os.path.join(tmp_dir, "merged_cats.u8")
    if tok_len_elems > 0:
        fd_t = os.open(merged_u16, os.O_WRONLY)
        try:
            with open(tok_sh_path, "rb") as fi:
                cur = int(tok_off_elems) * 2
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_t, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_t)
        fd_c = os.open(merged_u8, os.O_WRONLY)
        try:
            with open(cat_sh_path, "rb") as fi:
                cur = int(tok_off_elems)
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_c, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_c)
    for p in (tok_sh_path, cat_sh_path):
        try:
            os.unlink(p)
        except OSError:
            pass
    return w_id


def assign_shards_from_prompt_hashes(prompt_hashes: np.ndarray, n_shards: int, seed: int):
    n = len(prompt_hashes)
    if n == 0:
        return np.zeros(0, dtype=np.int32), 0, 1
    by_prompt = collections.defaultdict(list)
    for s_i, ph in enumerate(prompt_hashes):
        by_prompt[int(ph)].append(s_i)
    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return np.zeros(n, dtype=np.int32), len(by_prompt), 1
    rng = np.random.default_rng((int(seed), 314159))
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
    return shard_of, len(by_prompt), eff_shards


def split_and_guard_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_ptr_fit: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `ptr_fit_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_ptr_fit) + int(k_val))
        raw_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_tot, seed, seq_len)
        rng_sp = np.random.default_rng((int(seed), 88881))
        shuf = list(raw_hold)
        rng_sp.shuffle(shuf)
        val_docs = sorted(int(x) for x in shuf[:int(k_val)])
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        fit_cands = [
            int(x) for x in shuf[int(k_val):]
            if (not repos[int(x)] or repos[int(x)] not in val_repos)
            and (int(prompt_hashes[int(x)]) not in val_phs)
        ]
        fit_docs = sorted(fit_cands[:int(k_ptr_fit)])
    else:
        # Preserve Stage-1 unseen guarantee: NEVER add docs Stage 1 could have trained on!
        cand_val = [int(d) for d in prev_val if not repos[int(d)] or rc[repos[int(d)]] <= 6]
        val_docs = cand_val if len(cand_val) >= max(4, (len(prev_val) * 3) // 4) else list(prev_val)
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        cand_fit = [
            int(d) for d in prev_fit
            if (not repos[int(d)] or (rc[repos[int(d)]] <= 6 and repos[int(d)] not in val_repos))
            and (int(prompt_hashes[int(d)]) not in val_phs)
        ]
        fit_docs = cand_fit if len(cand_fit) >= max(8, len(prev_fit) // 2) else [
            int(d) for d in prev_fit
            if (not repos[int(d)] or repos[int(d)] not in val_repos)
            and (int(prompt_hashes[int(d)]) not in val_phs)
        ]

    core_hold = set(val_docs) | set(fit_docs)
    hold_repos = {repos[d] for d in core_hold if repos[d] and rc[repos[d]] <= 8}
    hold_phs = {int(prompt_hashes[d]) for d in core_hold}
    train_excl = set(core_hold)
    if hold_repos or hold_phs:
        max_extra = max(32, n // 50)
        extra = 0
        for i in range(n):
            if i in train_excl:
                continue
            if (repos[i] and repos[i] in hold_repos) or (int(prompt_hashes[i]) in hold_phs):
                train_excl.add(i)
                extra += 1
                if extra >= max_extra:
                    break
    return fit_docs, val_docs, train_excl


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
    )
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass

        # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

        # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores
        t_tok0 = time.perf_counter()
        pre_hold_src = set()
        if (args.val_docs > 0 or args.swa_enable) and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_total, 24)
            cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            for s_cal in cal_texts:
                ctok.encode(s_cal)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * n_workers * 0.72)
            if est_wall_s <= args.retok_max_s:
                n_use = n_total
            else:
                frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                n_use = min(n_total, max(1, int(round(n_total * frac))))

        doc_indices = (
            np.linspace(0, n_total - 1, n_use, dtype=np.int64)
            if n_use < n_total
            else np.arange(n_total, dtype=np.int64)
        )
        eff_workers = min(n_workers, max(1, len(doc_indices)))
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

        # Runtime extraction of exact `/data/train` OpenHands system prompt block (Rule 3 compliant)
        # Prefer top-1 discovered SystemBodyMacro body so ExtraANorm/OpenHandsNorm always hit the 1-token macro!
        oh_sys_block = ""
        if ctok.system_bodies:
            oh_sys_block = M.SYSTEM_HEADER + next(iter(ctok.system_bodies.keys())) + "<|eot_id|>"
        else:
            for _si in range(min(32, n_total)):
                _s0 = src_dec.decode_body(src_toks, int(src_offs[_si, 0]), int(src_offs[_si, 1]))[0]
                if _s0.startswith("<|start_header_id|>system<|end_header_id|>"):
                    _ep = _s0.find("<|eot_id|>")
                    if 0 < _ep < 32768:
                        oh_sys_block = _s0[: _ep + len("<|eot_id|>")]
                        break
        with open(os.path.join(tmp_dir, "_oh_sys_prompt.txt"), "w", encoding="utf-8") as _f_oh:
            _f_oh.write(oh_sys_block)

        bounds = token_bounds(src_offs, doc_indices, eff_workers)
        tasks_p1 = [(w_i, int(bounds[w_i]), int(bounds[w_i + 1])) for w_i in range(eff_workers)]
        _FUSED_SETUP_CTX = (src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir)
        try:
            if eff_workers > 1:
                mp_ctx = multiprocessing.get_context("fork")
                pool = mp_ctx.Pool(processes=eff_workers)
                try:
                    res_p1 = pool.map(_fused_worker_pass1, tasks_p1)
                    res_p1.sort(key=lambda x: x[0])
                    sh_lens = [int(r[1].sum()) for r in res_p1]
                    total_toks = int(sum(sh_lens))
                    with open(os.path.join(tmp_dir, "merged.u16"), "wb") as f_m16:
                        f_m16.truncate(total_toks * 2)
                    with open(os.path.join(tmp_dir, "merged_cats.u8"), "wb") as f_m8:
                        f_m8.truncate(total_toks)
                    sh_offs = np.cumsum([0] + sh_lens[:-1])
                    tasks_p2 = [(w_i, int(sh_offs[w_i]), sh_lens[w_i], tmp_dir) for w_i in range(eff_workers)]
                    pool.map(_fused_worker_merge, tasks_p2)
                finally:
                    pool.close()
                    pool.join()
            else:
                res_p1 = [_fused_worker_pass1(tasks_p1[0])]
                total_toks = int(res_p1[0][1].sum())
                with open(os.path.join(tmp_dir, "merged.u16"), "wb") as f_m16:
                    f_m16.truncate(total_toks * 2)
                with open(os.path.join(tmp_dir, "merged_cats.u8"), "wb") as f_m8:
                    f_m8.truncate(total_toks)
                _fused_worker_merge((0, 0, total_toks, tmp_dir))
        finally:
            _FUSED_SETUP_CTX = None

        flat_lens = np.concatenate([r[1] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.int64)
        prompt_hashes = np.concatenate([r[2] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint64)
        sess_hashes = np.concatenate([r[3] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint64)
        repo_fb_list = []
        for r in res_p1:
            repo_fb_list.extend(r[4])

        ends = np.cumsum(flat_lens)
        starts = np.empty_like(ends)
        if len(ends) > 0:
            starts[0] = 0
            if len(ends) > 1:
                starts[1:] = ends[:-1]
        offs = np.stack([starts, ends], axis=1) if len(ends) > 0 else np.zeros((0, 2), dtype=np.int64)
        np.save(os.path.join(tmp_dir, "offs.npy"), offs)
        np.save(os.path.join(tmp_dir, "doc_indices.npy"), doc_indices)
        np.save(os.path.join(tmp_dir, "prompt_hashes.npy"), prompt_hashes)
        np.save(os.path.join(tmp_dir, "sess_hashes.npy"), sess_hashes)

        retok_s = round(time.perf_counter() - t_retok0, 2)
        ready_info = {
            "ts": time.time(),
            "tmp_dir": tmp_dir,
            "total_toks": int(total_toks),
            "n_docs": int(len(offs)),
            "n_total_docs": int(n_total),
            "tok_fit_s": round(t_tok_fit, 2),
            "retok_s": retok_s,
            "workers": int(eff_workers),
            "cal_mb_s_1c": round(cal_mb_s, 2),
        }
        tmp_flag = ready_flag + f".tmp.{os.getpid()}"
        with open(tmp_flag, "w", encoding="utf-8") as f_rf:
            json.dump(ready_info, f_rf)
        os.replace(tmp_flag, ready_flag)
    else:
        meta_scanner = None
        repo_fb_list = None
        t_wait0 = time.perf_counter()
        ready_info = None
        while time.perf_counter() - t_wait0 < 420.0:
            if os.path.isfile(ready_flag):
                try:
                    with open(ready_flag, "r", encoding="utf-8") as f_rf:
                        cand_info = json.load(f_rf)
                    if float(cand_info.get("ts", 0.0)) >= t_start_epoch - 5.0:
                        ready_info = cand_info
                        break
                except Exception:
                    pass
            time.sleep(0.04)
        if ready_info is None:
            raise RuntimeError("Timed out waiting for rank-0 pre-CUDA setup (_setup_ready.json)")
        tmp_dir = str(ready_info["tmp_dir"])
        total_toks = int(ready_info["total_toks"])
        t_tok_fit = float(ready_info["tok_fit_s"])
        ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.load(os.path.join(tmp_dir, "doc_indices.npy"))
        prompt_hashes = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
        sess_hashes = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


@torch.no_grad()
def calibrate_ensemble_oos(
    out_dir: str,
    member_records: list[dict],
    ctok: M.CopyTikTok,
    toks,
    cats_mmap,
    offs: np.ndarray,
    val_eval_docs: list[int],
    device: torch.device,
    rank: int = 0,
    world: int = 1,
) -> dict:
    """Distributed 50/50 split OOS-gated general-K Hybrid Linear + PoE (`weights, inv_taus, beta_geo`) calibration.

    Splits unseen `val_eval_docs` into interleaved 50% OOS fit (`d_i % 2 == 0`) and 50% disjoint OOS verify
    (`d_i % 2 == 1`) halves across `world` ranks, synchronizes per-member fit-optimal temperatures across ranks,
    evaluates simplex weights + temperatures + `beta_geo` on `fit`, and accepts calibrated parameters ONLY if
    beating equal-weight `(1/K, ..., 1/K, tau=1.0, beta_geo=0.0)` on BOTH fit and disjoint verify splits by >= 1e-4 BPB.
    """
    K = len(member_records)
    eq_w = [1.0 / max(1, K)] * K
    eq_it = [1.0] * K
    if K < 2 or len(val_eval_docs) < 4:
        return {
            "accepted": False,
            "weights": eq_w,
            "inv_taus": eq_it,
            "beta_geo": 0.0,
            "alpha_poe": 1.0,
            "reason": "skip_small",
        }

    t0 = time.perf_counter()
    if device.type == "cuda":
        taus = (0.94, 0.98, 1.00, 1.04, 1.08, 1.12, 1.16, 1.22, 1.28)
        beta_grid = (0.0, 0.25, 0.50, 0.75, 1.0)
        alpha_poe_grid = (1.00, 1.03, 1.06, 1.10)
        max_rows = 8192
        store_dtype = torch.bfloat16
    else:
        taus = (0.96, 1.00, 1.08)
        beta_grid = (0.0, 0.50, 1.0)
        alpha_poe_grid = (1.00, 1.04)
        max_rows = 512
        store_dtype = torch.float32

    n_t = len(taus)
    inv_taus_grid = tuple(1.0 / t for t in taus)
    idx_t1 = min(range(n_t), key=lambda i: abs(taus[i] - 1.0))
    bg_ap_pairs: list[tuple[float, float]] = []
    for bg in beta_grid:
        if bg <= 1e-7:
            bg_ap_pairs.append((0.0, 1.0))
        else:
            for ap in alpha_poe_grid:
                bg_ap_pairs.append((float(bg), float(ap)))
    idx_bg0 = min(range(len(bg_ap_pairs)), key=lambda i: abs(bg_ap_pairs[i][0] - 0.0))
    idx_bg50 = min(
        range(len(bg_ap_pairs)),
        key=lambda i: abs(bg_ap_pairs[i][0] - 0.50) + abs(bg_ap_pairs[i][1] - 1.0),
    )

    n_fit_docs = len(val_eval_docs[0::2])
    n_ver_docs = len(val_eval_docs[1::2])
    pb_lens = np.asarray([len(b) for b in ctok.pb], dtype=np.int32)

    local_docs = [
        (d_i, doc_idx)
        for d_i, doc_idx in enumerate(val_eval_docs)
        if ((d_i // 2) % max(1, world)) == rank
    ]

    member_Z: list[torch.Tensor] = []
    tgt_all: torch.Tensor | None = None
    fit_mask_all: torch.Tensor | None = None
    byte_all: torch.Tensor | None = None

    for k, rec in enumerate(member_records):
        m_cfg = rec["model"]
        V = int(m_cfg["vocab"])
        m_net = M._load_model_fast(m_cfg, os.path.join(out_dir, rec["path"]), device)
        m_wrap = M._M(m_net, ctok, device, int(m_cfg["seq_len"]), num_passes=m_cfg.get("eval_passes"))
        T_eval = int(m_cfg["seq_len"])
        stride = max(1, T_eval // 2)

        z_parts: list[torch.Tensor] = []
        t_parts: list[np.ndarray] = []
        f_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        rows_fit_acc = 0
        rows_ver_acc = 0
        half_cap = max(1, max_rows // 2)
        n_loc_fit = max(1, sum(1 for d_i, _ in local_docs if (d_i % 2) == 0))
        n_loc_ver = max(1, sum(1 for d_i, _ in local_docs if (d_i % 2) != 0))
        doc_cap_fit = max(64, (half_cap + n_loc_fit - 1) // n_loc_fit)
        doc_cap_ver = max(64, (half_cap + n_loc_ver - 1) // n_loc_ver)

        for d_i, doc_idx in local_docs:
            is_fit_doc = ((d_i % 2) == 0)
            split_rem = (half_cap - rows_fit_acc) if is_fit_doc else (half_cap - rows_ver_acc)
            if split_rem <= 0:
                continue
            doc_rem = min(split_rem, doc_cap_fit if is_fit_doc else doc_cap_ver)
            s0, s1 = int(offs[doc_idx, 0]), int(offs[doc_idx, 1])
            n_tok = s1 - s0
            if n_tok < 2:
                continue
            d_toks = np.asarray(toks[s0:s1], dtype=np.int64)
            d_cats = np.asarray(cats_mmap[s0:s1], dtype=np.uint8)
            pos = 0
            while pos < n_tok - 1 and doc_rem > 0:
                w_end = min(n_tok, pos + T_eval)
                w_start = max(0, w_end - T_eval)
                score_from = 0 if pos == 0 else (pos - w_start)
                inp = torch.from_numpy(d_toks[w_start:w_end - 1]).to(device=device, dtype=torch.long).unsqueeze(0)
                tgt = d_toks[w_start + 1:w_end]
                cats_w = d_cats[w_start + 1:w_end]
                is_arg = (cats_w == 6) | (cats_w == 7) | (cats_w == 9)
                if score_from > 0:
                    is_arg[:score_from] = False
                arg_pos = np.nonzero(is_arg)[0]
                if len(arg_pos) > 0:
                    if len(arg_pos) > doc_rem:
                        arg_pos = arg_pos[:doc_rem]
                    h = m_wrap._hidden_for_ids(inp)
                    idx_t = torch.from_numpy(arg_pos).to(device=device, dtype=torch.long)
                    h_sel = h.index_select(0, idx_t)
                    out_sel = torch.empty((len(arg_pos), V), dtype=torch.float32, device=device)
                    for ci in range(0, len(arg_pos), 2048):
                        cj = min(len(arg_pos), ci + 2048)
                        m_wrap._logits_chunk(h_sel[ci:cj], out_sel[ci:cj])
                    z_parts.append(out_sel.to(store_dtype))
                    if k == 0:
                        t_sel = tgt[arg_pos]
                        t_parts.append(t_sel)
                        f_parts.append(np.full(len(arg_pos), is_fit_doc, dtype=np.bool_))
                        b_parts.append(pb_lens[t_sel].astype(np.float64))
                    doc_rem -= len(arg_pos)
                    if is_fit_doc:
                        rows_fit_acc += len(arg_pos)
                    else:
                        rows_ver_acc += len(arg_pos)
                if w_end >= n_tok:
                    break
                pos += stride

        if z_parts:
            member_Z.append(torch.cat(z_parts, dim=0))
        else:
            member_Z.append(torch.empty((0, V), dtype=store_dtype, device=device))
        if k == 0:
            if t_parts:
                tgt_all = torch.from_numpy(np.concatenate(t_parts)).to(device=device, dtype=torch.long)
                fit_mask_all = torch.from_numpy(np.concatenate(f_parts)).to(device=device, dtype=torch.bool)
                byte_all = torch.from_numpy(np.concatenate(b_parts)).to(device=device, dtype=torch.float64)
            else:
                tgt_all = torch.empty((0,), dtype=torch.long, device=device)
                fit_mask_all = torch.empty((0,), dtype=torch.bool, device=device)
                byte_all = torch.empty((0,), dtype=torch.float64, device=device)
        del m_wrap, m_net
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Pass 1: Synchronized per-member temperature sweep (`[2, K, n_t]` + `[fit_bytes, ver_bytes]`)
    m_loc = int(member_Z[0].shape[0])
    indiv_vec = torch.zeros(2 * K * n_t + 2, dtype=torch.float64, device=device)
    chk = 2048
    if m_loc > 0 and tgt_all is not None and fit_mask_all is not None and byte_all is not None:
        ver_mask = ~fit_mask_all
        indiv_vec[2 * K * n_t + 0] = byte_all[fit_mask_all].sum()
        indiv_vec[2 * K * n_t + 1] = byte_all[ver_mask].sum()
        for k in range(K):
            Zk = member_Z[k]
            for t_i, itau in enumerate(inv_taus_grid):
                f_acc = 0.0
                v_acc = 0.0
                for s0 in range(0, m_loc, chk):
                    s1 = min(m_loc, s0 + chk)
                    zc = Zk[s0:s1].float() if abs(itau - 1.0) < 1e-6 else (Zk[s0:s1].float() * itau)
                    lse_c = torch.logsumexp(zc, dim=-1)
                    zt_c = zc.gather(1, tgt_all[s0:s1, None])[:, 0]
                    nll_c = (lse_c - zt_c).double()
                    fm_c = fit_mask_all[s0:s1]
                    f_acc += float(nll_c[fm_c].sum().item())
                    v_acc += float(nll_c[~fm_c].sum().item())
                indiv_vec[(0 * K + k) * n_t + t_i] = f_acc
                indiv_vec[(1 * K + k) * n_t + t_i] = v_acc

    if world > 1 and dist.is_initialized():
        dist.all_reduce(indiv_vec, op=dist.ReduceOp.SUM)

    iv_np = indiv_vec.cpu().numpy()
    fit_bytes = float(iv_np[2 * K * n_t + 0])
    ver_bytes = float(iv_np[2 * K * n_t + 1])
    if fit_bytes <= 0.0 or ver_bytes <= 0.0:
        del member_Z
        return {
            "accepted": False,
            "weights": eq_w,
            "inv_taus": eq_it,
            "beta_geo": 0.0,
            "alpha_poe": 1.0,
            "reason": "zero_bytes",
        }

    indiv_fit = iv_np[: K * n_t].reshape(K, n_t)
    indiv_ver = iv_np[K * n_t : 2 * K * n_t].reshape(K, n_t)
    bt = [int(np.argmin(indiv_fit[k])) for k in range(K)]

    # Build deterministic rank-identical `tau_tuples` and `weight_tuples` (index 0 = uniform baseline!)
    tau_tuples: list[tuple[int, ...]] = []
    seen_tt: set[tuple[int, ...]] = set()

    def _add_tt(tt: tuple[int, ...]):
        if tt not in seen_tt:
            seen_tt.add(tt)
            tau_tuples.append(tt)

    _add_tt((idx_t1,) * K)
    if K == 2:
        for t0_i in range(n_t):
            for t1_i in range(n_t):
                _add_tt((t0_i, t1_i))
    else:
        _add_tt(tuple(bt))
        for t_i in range(n_t):
            _add_tt((t_i,) * K)
        for k in range(K):
            for dt in (-2, -1, 1, 2):
                nt_k = max(0, min(n_t - 1, bt[k] + dt))
                cand_bt = list(bt)
                cand_bt[k] = nt_k
                _add_tt(tuple(cand_bt))

    weight_tuples: list[tuple[float, ...]] = [tuple(eq_w)]
    seen_wt = {tuple(round(x, 5) for x in eq_w)}

    def _add_wt(wt: tuple[float, ...]):
        key = tuple(round(x, 5) for x in wt)
        if key not in seen_wt:
            seen_wt.add(key)
            weight_tuples.append(wt)

    if K == 2:
        w0_grid = (0.38, 0.44, 0.48, 0.50, 0.52, 0.56, 0.62) if device.type == "cuda" else (0.45, 0.50, 0.55)
        for w0 in w0_grid:
            _add_wt((float(w0), float(1.0 - w0)))
    elif K == 3:
        if device.type == "cuda":
            for w0 in (0.24, 0.30, 0.34, 0.38, 0.42, 0.48):
                for w1 in (0.24, 0.30, 0.33, 0.36, 0.42):
                    w2 = round(1.0 - w0 - w1, 6)
                    if 0.20 <= w2 <= 0.48:
                        _add_wt((float(w0), float(w1), float(w2)))
        else:
            for wt in ((0.40, 0.32, 0.28), (0.30, 0.36, 0.34), (0.35, 0.35, 0.30)):
                _add_wt(wt)

    combos = [
        (tt_i, wt_i, ba_i)
        for tt_i in range(len(tau_tuples))
        for wt_i in range(len(weight_tuples))
        for ba_i in range(len(bg_ap_pairs))
    ]
    n_cands = len(combos)
    stats_vec = torch.zeros(2 * n_cands, dtype=torch.float64, device=device)

    if m_loc > 0 and tgt_all is not None and fit_mask_all is not None:
        ver_mask = ~fit_mask_all
        c_ptr = 0
        for tt in tau_tuples:
            lp_full_k = []
            lp_tgt_k = []
            for k in range(K):
                itau = inv_taus_grid[tt[k]]
                zk_s = member_Z[k].float() if abs(itau - 1.0) < 1e-6 else (member_Z[k].float() * itau)
                lpk = F.log_softmax(zk_s, dim=-1)
                lp_full_k.append(lpk)
                lp_tgt_k.append(lpk.gather(1, tgt_all[:, None])[:, 0])
                del zk_s

            for wt in weight_tuples:
                log_ws = [math.log(max(1e-12, w_k)) for w_k in wt]
                lp_lin_t = lp_tgt_k[0] + log_ws[0]
                for k in range(1, K):
                    lp_lin_t = torch.logaddexp(lp_lin_t, lp_tgt_k[k] + log_ws[k])

                w_lp_tgt = wt[0] * lp_tgt_k[0]
                for k in range(1, K):
                    w_lp_tgt = w_lp_tgt + wt[k] * lp_tgt_k[k]

                lse_by_ap: dict[float, list[torch.Tensor]] = {float(ap): [] for ap in alpha_poe_grid}
                for s0 in range(0, m_loc, chk):
                    s1 = min(m_loc, s0 + chk)
                    acc_geo = wt[0] * lp_full_k[0][s0:s1]
                    for k in range(1, K):
                        acc_geo = acc_geo + wt[k] * lp_full_k[k][s0:s1]
                    for ap in alpha_poe_grid:
                        ap_f = float(ap)
                        if abs(ap_f - 1.0) <= 1e-8:
                            lse_by_ap[ap_f].append(torch.logsumexp(acc_geo, dim=-1))
                        else:
                            lse_by_ap[ap_f].append(torch.logsumexp(acc_geo * ap_f, dim=-1))
                lp_geo_by_ap = {
                    float(ap): (float(ap) * w_lp_tgt - torch.cat(lse_by_ap[float(ap)], dim=0))
                    for ap in alpha_poe_grid
                }

                for bg, ap in bg_ap_pairs:
                    if bg <= 1e-7:
                        lp_t = lp_lin_t
                    elif bg >= 1.0 - 1e-7:
                        lp_t = lp_geo_by_ap[float(ap)]
                    else:
                        lp_t = torch.logaddexp(
                            lp_lin_t + math.log(1.0 - bg),
                            lp_geo_by_ap[float(ap)] + math.log(bg),
                        )
                    nll_d = (-lp_t).double()
                    stats_vec[c_ptr] = nll_d[fit_mask_all].sum()
                    stats_vec[n_cands + c_ptr] = nll_d[ver_mask].sum()
                    c_ptr += 1
            del lp_full_k, lp_tgt_k
    del member_Z

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)

    sv = stats_vec.cpu().numpy()
    ln2 = math.log(2.0)
    fit_bpbs = sv[:n_cands] / (ln2 * fit_bytes)
    ver_bpbs = sv[n_cands : 2 * n_cands] / (ln2 * ver_bytes)
    member_ver_bpbs = [float(indiv_ver[k, idx_t1] / (ln2 * ver_bytes)) for k in range(K)]

    n_ba = len(bg_ap_pairs)
    idx_lin_eq = 0 * len(weight_tuples) * n_ba + 0 * n_ba + idx_bg0
    idx_hyb_eq = 0 * len(weight_tuples) * n_ba + 0 * n_ba + idx_bg50
    eq_fit_bpb = float(fit_bpbs[idx_lin_eq])
    eq_ver_bpb = float(ver_bpbs[idx_lin_eq])
    hyb50_fit_bpb = float(fit_bpbs[idx_hyb_eq])
    hyb50_ver_bpb = float(ver_bpbs[idx_hyb_eq])

    best_idx = int(np.argmin(fit_bpbs))
    b_tt_i, b_wt_i, b_ba_i = combos[best_idx]
    cal_fit_bpb = float(fit_bpbs[best_idx])
    cal_ver_bpb = float(ver_bpbs[best_idx])

    if (cal_fit_bpb <= eq_fit_bpb - 1e-4) and (cal_ver_bpb <= eq_ver_bpb - 1e-4):
        accepted = True
        mode_str = f"calibrated_k{K}"
        sel_w = list(weight_tuples[b_wt_i])
        sel_it = [inv_taus_grid[t_i] for t_i in tau_tuples[b_tt_i]]
        sel_bg, sel_ap = bg_ap_pairs[b_ba_i]
        sel_ver_bpb = cal_ver_bpb
    elif (hyb50_fit_bpb <= eq_fit_bpb - 1e-4) and (hyb50_ver_bpb <= eq_ver_bpb - 1e-4):
        accepted = True
        mode_str = "oos_hyb50"
        sel_w = list(eq_w)
        sel_it = list(eq_it)
        sel_bg, sel_ap = bg_ap_pairs[idx_bg50]
        sel_ver_bpb = hyb50_ver_bpb
    else:
        accepted = False
        mode_str = "default_eq_lin"
        sel_w = list(eq_w)
        sel_it = list(eq_it)
        sel_bg = 0.0
        sel_ap = 1.0
        sel_ver_bpb = eq_ver_bpb

    return {
        "accepted": bool(accepted),
        "mode": mode_str,
        "weights": [round(float(x), 4) for x in sel_w],
        "inv_taus": [round(float(x), 6) for x in sel_it],
        "beta_geo": round(float(sel_bg), 4),
        "alpha_poe": round(float(sel_ap), 4),
        "member_ver_bpbs": [round(x, 6) for x in member_ver_bpbs],
        "eq_ver_bpb": round(eq_ver_bpb, 6),
        "hyb50_ver_bpb": round(hyb50_ver_bpb, 6),
        "cal_ver_bpb": round(cal_ver_bpb, 6),
        "selected_ver_bpb": round(sel_ver_bpb, 6),
        "ens_gain_vs_best_member": round(sel_ver_bpb - min(member_ver_bpbs), 6),
        "n_candidates": int(n_cands),
        "fit_docs": int(n_fit_docs),
        "ver_docs": int(n_ver_docs),
        "fit_bytes": int(round(fit_bytes)),
        "ver_bytes": int(round(ver_bytes)),
        "cal_s": round(time.perf_counter() - t0, 2),
    }


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    extra_tmp_dir = None
    extra_streamer = None
    extra_pool = None
    meta_scanner = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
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
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if rank == 0:
            ready_flag = os.path.join(args.out, "_setup_ready.json")
            if os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`val_eval_docs`) + Seen-Train Probe (`seen_eval_docs`)
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        k_ptr_fit = 0
        if smoke_small:
            k_val_eval = min(4, max(2, len(offs) // 32)) if (args.val_docs > 0 or args.swa_enable) else 0
            k_seen_eval = min(4, max(2, len(offs) // 32)) if args.seen_eval_docs > 0 else 0
        else:
            k_val_eval = int(args.val_docs) if (args.val_docs > 0 or args.swa_enable) else 0
            k_seen_eval = int(args.seen_eval_docs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        plan_err_msg = ""
        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                ptr_fit_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_ptr_fit, k_val_eval, args.seed, args.seq_len
                )
                # Extract canonicalized held-out repo keys (strict val hygiene) + `/data/train` repo counts (for RNPM)
                excl_extra_repos: set[str] = set()
                train_repo_counts: dict[str, int] = {}
                _repos_m = active_meta[1]
                for _di in range(len(offs)):
                    _rk = ES.canon_repo_key(_repos_m[_di])
                    if not _rk:
                        continue
                    if _di in train_excl_set:
                        excl_extra_repos.add(_rk)
                    else:
                        train_repo_counts[_rk] = train_repo_counts.get(_rk, 0) + 1
                if args.sub10:
                    sub10_excl = set(train_excl_set)
                    for _di in range(len(offs)):
                        if _di in sub10_excl:
                            continue
                        _rk = str(_repos_m[_di] or "").strip() or f"doc_{_di}"
                        if hashlib.sha1(_rk.encode("utf-8")).hexdigest()[-1] != "0":
                            sub10_excl.add(_di)
                    train_excl_set = sub10_excl

                p_inc_gt, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=False,
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                p_inc_1w, _, _ = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=True,
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                p_inc = p_inc_1w if bool(args.one_win_per_sess) else p_inc_gt
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                sel_stats["sub10"] = bool(args.sub10)
                _has_extra_dir = (
                    os.path.isdir(os.path.join(args.data, "train", "extra"))
                    or os.path.isdir(os.path.join(args.data, "extra"))
                )
                extra_enabled = (
                    bool(args.use_extra)
                    and (not bool(args.sub10))
                    and (float(args.extra_mix_prob) > 0.0)
                    and _has_extra_dir
                )
                if extra_enabled:
                    extra_tmp_dir = tempfile.mkdtemp(prefix="nanotb_extra_", dir=tempfile.gettempdir())
                else:
                    extra_tmp_dir = ""
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc_gt, p_inc_1w, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending), extra_tmp_dir,
                )
            except Exception as e:
                traceback.print_exc()
                plan_pkg = None
                plan_err_msg = repr(e)
                excl_extra_repos = set()
                train_repo_counts = {}
        else:
            plan_pkg = None
            excl_extra_repos = set()
            train_repo_counts = {}

        if use_ddp:
            obj_list = [plan_pkg, plan_err_msg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg, plan_err_msg = obj_list[0], obj_list[1]
        if plan_pkg is None:
            raise RuntimeError(f"rank-0 selection plan failed: {plan_err_msg}")
        (
            shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc_gt, p_inc_1w, repo_ids, sel_stats, meta_s, meta_err, meta_pending, extra_tmp_dir,
        ) = plan_pkg
        p_inc = p_inc_1w if bool(args.one_win_per_sess) else p_inc_gt
        train_excl_set = set(train_excl_list)
        seen_eval_docs = pick_seen_eval_docs(offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len)
        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        if extra_tmp_dir:
            extra_pool = ExtraPool(
                extra_tmp_dir,
                role_gate=bool(args.extra_role_gate),
                orphan_damp=bool(args.orphan_damp),
                orphan_prefix=int(args.orphan_prefix),
                ctx_warmup=int(args.ctx_warmup),
            )
            extra_pool.set_p_extra(float(args.extra_mix_prob))
            if rank == 0:
                oh_sys_block = ""
                _oh_p = os.path.join(retok_tmp_dir, "_oh_sys_prompt.txt")
                if os.path.isfile(_oh_p):
                    with open(_oh_p, "r", encoding="utf-8") as _f_oh:
                        oh_sys_block = _f_oh.read()
                extra_streamer = ES.AsyncExtraStreamer(
                    data_dir=args.data,
                    tok_path=os.path.join(args.out, "custom_tok.json"),
                    canon_lut=tagger.canon_lut,
                    oh_sys_block=oh_sys_block,
                    extra_dir=extra_tmp_dir,
                    exclude_repos=excl_extra_repos,
                    train_repo_counts=train_repo_counts,
                    shard_toks=int(args.extra_shard_toks),
                    max_toks_scale=float(args.extra_max_toks_scale),
                    enable_b=bool(args.extra_enable_b),
                    enable_c=bool(args.extra_enable_c),
                    max_workers=int(args.extra_workers),
                )

        # Build heterogeneous K-member plan (`inkling_hetero_k3`, `single_inkling24`, `cross_family_k3`, `mhgau_k3`, or `custom`)
        base_args = args
        ens_mode = str(getattr(base_args, "ensemble_mode", "inkling_hetero_k3"))
        if ens_mode == "inkling_hetero_k3":
            k_eff = max(1, min(3, int(base_args.ensemble_k)))
            full_scale = (int(base_args.layers) >= 12 and int(base_args.hidden) >= 512)
            # M0: 18L x 1024D x 3072I (16Q/4KV, block_size=3, GoldenPartTile)
            m0_args = copy.copy(base_args)
            m0_args.arch = "inkling_2_mini"
            if full_scale:
                m0_args.layers = 18
                m0_args.hidden = 1024
                m0_args.heads = 16
                m0_args.ink_kv_heads = 4
                m0_args.head_dim = 64
                m0_args.ink_inter = 3072
                m0_args.mlp_dim = 3072
                m0_args.ink_block_size = 3
            member_args_list = [m0_args]
            if k_eff >= 2:
                # M1: Deep-24L x 1024D x 3072I (16Q/4KV, block_size=6, GoldenPartTile, calmer LR)
                m1_args = copy.copy(base_args)
                m1_args.arch = "inkling_2_mini"
                if full_scale:
                    m1_args.layers = 24
                    m1_args.hidden = 1024
                    m1_args.heads = 16
                    m1_args.ink_kv_heads = 4
                    m1_args.head_dim = 64
                    m1_args.ink_inter = 3072
                    m1_args.mlp_dim = 3072
                    m1_args.ink_block_size = 6
                    m1_args.lr_mult = 0.86
                else:
                    m1_args.layers = int(base_args.layers) + max(2, int(base_args.ink_block_size))
                    m1_args.ink_block_size = max(1, int(base_args.ink_block_size))
                    m1_args.lr_mult = float(base_args.lr_mult) * 0.96
                m1_args.seed = int(base_args.seed) + int(base_args.m1_seed_offset)
                m1_args.extra_mix_prob = 0.38
                m1_args.extra_cd_start = 0.55
                m1_args.extra_cd_end = 0.74
                member_args_list.append(m1_args)
            if k_eff >= 3:
                # M2: Wide-18L x 1280D x 3840I (20Q/4KV GQA=5, block_size=6, 1-Win Antithetic FFD)
                m2_args = copy.copy(base_args)
                m2_args.arch = "inkling_2_mini"
                if full_scale:
                    m2_args.layers = 18
                    m2_args.hidden = 1280
                    m2_args.heads = 20
                    m2_args.ink_kv_heads = 4
                    m2_args.head_dim = 64
                    m2_args.ink_inter = 3840
                    m2_args.mlp_dim = 3840
                    m2_args.ink_block_size = 6
                    m2_args.lr_mult = 0.88
                else:
                    h_m2 = int(base_args.heads) + int(base_args.ink_kv_heads)
                    d_m2 = h_m2 * int(base_args.head_dim)
                    i_base = int(base_args.ink_inter) if int(base_args.ink_inter) > 0 else int(base_args.mlp_dim)
                    i_m2 = max(64, int(round(i_base * h_m2 / max(1, int(base_args.heads)))))
                    m2_args.layers = int(base_args.layers)
                    m2_args.hidden = d_m2
                    m2_args.heads = h_m2
                    m2_args.ink_kv_heads = int(base_args.ink_kv_heads)
                    m2_args.head_dim = int(base_args.head_dim)
                    m2_args.ink_inter = i_m2
                    m2_args.mlp_dim = i_m2
                    m2_args.ink_block_size = max(1, int(base_args.ink_block_size))
                    m2_args.lr_mult = float(base_args.lr_mult) * 0.98
                m2_args.seed = int(base_args.seed) + int(base_args.m2_seed_offset)
                m2_args.extra_mix_prob = 0.34
                m2_args.extra_cd_start = 0.54
                m2_args.extra_cd_end = 0.73
                m2_args.one_win_per_sess = int(base_args.m2_one_win_per_sess)
                m2_args.golden_part_tile = int(base_args.m2_golden_part_tile)
                m2_args.ctx_warmup = int(base_args.m2_ctx_warmup)
                member_args_list.append(m2_args)
        elif ens_mode == "single_inkling24":
            base_args.ensemble_k = 1
            m0_args = copy.copy(base_args)
            m0_args.arch = "inkling_2_mini"
            member_args_list = [m0_args]
        elif ens_mode == "cross_family_k3":
            base_args.ensemble_k = max(2, int(base_args.ensemble_k))
            m0_args = copy.copy(base_args)
            m0_args.arch = str(base_args.m0_arch or "mhgau")
            if m0_args.arch == "inkling_2_mini":
                m0_args.logit_softcap = int(base_args.ink_logit_softcap)
                if int(base_args.ink_inter) > 0:
                    m0_args.mlp_dim = int(base_args.ink_inter)
            member_args_list = [m0_args]
            if int(base_args.ensemble_k) >= 2:
                m1_args = copy.copy(base_args)
                m1_args.arch = str(base_args.m1_arch or "mhgau")
                if m1_args.arch == "inkling_2_mini":
                    m1_l = int(base_args.m1_layers)
                    m1_args.layers = m1_l if (m1_l % int(base_args.ink_block_size) == 0) else int(base_args.layers)
                    m1_args.mlp_dim = int(base_args.ink_inter) if int(base_args.ink_inter) > 0 else int(base_args.m1_mlp_dim)
                    m1_args.logit_softcap = int(base_args.ink_logit_softcap)
                else:
                    m1_args.layers = int(base_args.m1_layers)
                    m1_args.mlp_dim = int(base_args.m1_mlp_dim)
                m1_args.lr_mult = float(base_args.m1_lr_mult)
                m1_args.short_window = int(base_args.m1_short_window)
                m1_args.window_schedule = str(base_args.m1_window_schedule)
                m1_args.holo_gammas = str(base_args.m1_holo_gammas)
                m1_args.rope_theta = float(base_args.m1_rope_theta)
                m1_args.seed = int(base_args.seed) + int(base_args.m1_seed_offset)
                m1_args.extra_mix_prob = float(base_args.m1_extra_mix_prob)
                m1_args.extra_cd_start = float(base_args.m1_extra_cd_start)
                m1_args.extra_cd_end = float(base_args.m1_extra_cd_end)
                m1_args.neftune_eta = float(base_args.m1_neftune_eta)
                member_args_list.append(m1_args)
            if int(base_args.ensemble_k) >= 3:
                m2_args = copy.copy(base_args)
                m2_args.arch = str(base_args.m2_arch or "inkling_2_mini")
                if m2_args.arch == "inkling_2_mini":
                    m2_l = int(base_args.m2_layers)
                    m2_args.layers = m2_l if (m2_l % int(base_args.ink_block_size) == 0) else 18
                    m2_args.mlp_dim = int(base_args.ink_inter) if int(base_args.ink_inter) > 0 else int(base_args.m2_mlp_dim)
                    m2_args.logit_softcap = int(base_args.ink_logit_softcap)
                else:
                    m2_args.layers = int(base_args.m2_layers)
                    m2_args.mlp_dim = int(base_args.m2_mlp_dim)
                m2_args.lr_mult = float(base_args.m2_lr_mult)
                m2_args.short_window = int(base_args.m2_short_window)
                m2_args.window_schedule = str(base_args.m2_window_schedule)
                m2_args.holo_gammas = str(base_args.m2_holo_gammas)
                m2_args.rope_theta = float(base_args.m2_rope_theta)
                m2_args.seed = int(base_args.seed) + int(base_args.m2_seed_offset)
                m2_args.extra_mix_prob = float(base_args.m2_extra_mix_prob)
                m2_args.extra_cd_start = float(base_args.m2_extra_cd_start)
                m2_args.extra_cd_end = float(base_args.m2_extra_cd_end)
                m2_args.neftune_eta = float(base_args.m2_neftune_eta)
                m2_args.one_win_per_sess = int(base_args.m2_one_win_per_sess)
                m2_args.golden_part_tile = int(base_args.m2_golden_part_tile)
                m2_args.ctx_warmup = int(base_args.m2_ctx_warmup)
                member_args_list.append(m2_args)
        else:
            m0_args = copy.copy(base_args)
            if base_args.m0_arch:
                m0_args.arch = str(base_args.m0_arch)
            member_args_list = [m0_args]
            if int(base_args.ensemble_k) >= 2:
                m1_args = copy.copy(base_args)
                if base_args.m1_arch:
                    m1_args.arch = str(base_args.m1_arch)
                m1_args.layers = int(base_args.m1_layers)
                m1_args.mlp_dim = int(base_args.m1_mlp_dim)
                m1_args.lr_mult = float(base_args.m1_lr_mult)
                m1_args.short_window = int(base_args.m1_short_window)
                m1_args.window_schedule = str(base_args.m1_window_schedule)
                m1_args.holo_gammas = str(base_args.m1_holo_gammas)
                m1_args.rope_theta = float(base_args.m1_rope_theta)
                m1_args.seed = int(base_args.seed) + int(base_args.m1_seed_offset)
                m1_args.extra_mix_prob = float(base_args.m1_extra_mix_prob)
                m1_args.extra_cd_start = float(base_args.m1_extra_cd_start)
                m1_args.extra_cd_end = float(base_args.m1_extra_cd_end)
                m1_args.neftune_eta = float(base_args.m1_neftune_eta)
                member_args_list.append(m1_args)
            if int(base_args.ensemble_k) >= 3:
                m2_args = copy.copy(base_args)
                if base_args.m2_arch:
                    m2_args.arch = str(base_args.m2_arch)
                m2_args.layers = int(base_args.m2_layers)
                m2_args.mlp_dim = int(base_args.m2_mlp_dim)
                m2_args.lr_mult = float(base_args.m2_lr_mult)
                m2_args.short_window = int(base_args.m2_short_window)
                m2_args.window_schedule = str(base_args.m2_window_schedule)
                m2_args.holo_gammas = str(base_args.m2_holo_gammas)
                m2_args.rope_theta = float(base_args.m2_rope_theta)
                m2_args.seed = int(base_args.seed) + int(base_args.m2_seed_offset)
                m2_args.extra_mix_prob = float(base_args.m2_extra_mix_prob)
                m2_args.extra_cd_start = float(base_args.m2_extra_cd_start)
                m2_args.extra_cd_end = float(base_args.m2_extra_cd_end)
                m2_args.neftune_eta = float(base_args.m2_neftune_eta)
                m2_args.one_win_per_sess = int(base_args.m2_one_win_per_sess)
                m2_args.golden_part_tile = int(base_args.m2_golden_part_tile)
                m2_args.ctx_warmup = int(base_args.m2_ctx_warmup)
                member_args_list.append(m2_args)

        # Runtime-computed rank-sharded full-corpus `<tool_args>` `ArgsOnly-LSE0(mpt=8.0)` `head_bias` prior
        # from non-excluded `/data/train` targets (Rule 3 compliant, 0 eval cost, 3.7x finer BF16 ULP vs mean0;
        # validated 2/2 on repo-disjoint I16: -0.00611 BPB, credit sr-06/sr-15/sr-08).
        head_bias_prior = None
        if float(base_args.head_marginal_mass) > 0.0:
            hb_counts = torch.zeros(ctok.vocab_size, dtype=torch.float64, device=device)
            try:
                loc_counts = np.zeros(ctok.vocab_size, dtype=np.float64)
                n_docs_tot = len(offs)
                for di in range(rank, n_docs_tot, max(1, world)):
                    if di in train_excl_set:
                        continue
                    s0, s1 = int(offs[di, 0]), int(offs[di, 1])
                    if s1 > s0 + 1:
                        c_d = np.asarray(cats_mmap[s0 + 1 : s1], dtype=np.uint8)
                        m_a = (c_d == 6) | (c_d == 7)
                        if np.any(m_a):
                            t_d = np.asarray(toks[s0 + 1 : s1], dtype=np.int64)[m_a]
                            loc_counts += np.bincount(t_d, minlength=ctok.vocab_size)[:ctok.vocab_size]
                hb_counts.copy_(torch.from_numpy(loc_counts).to(device))
            except Exception:
                traceback.print_exc()
                hb_counts.zero_()
            if use_ddp and dist.is_initialized():
                dist.all_reduce(hb_counts, op=dist.ReduceOp.SUM)
            mpt = max(1e-6, float(getattr(base_args, "head_marginal_mpt", 8.0)))
            tot_a = float(hb_counts.sum().item())
            if tot_a > 0.0:
                lp = torch.log(hb_counts + mpt)
                lp = (lp - torch.logsumexp(lp, dim=0)) * float(base_args.head_marginal_mass)
                head_bias_prior = lp.to(dtype=torch.float32).contiguous()
                if rank == 0:
                    print(
                        f"[head_bias] ArgsOnly-LSE0(mpt={mpt:.1f}, mass={float(base_args.head_marginal_mass):.2f}) "
                        f"on {tot_a/1e6:.2f}M train <tool_args> toks: "
                        f"min={float(head_bias_prior.min()):.3f} max={float(head_bias_prior.max()):.3f} "
                        f"lse={float(torch.logsumexp(head_bias_prior, 0)):.2e}",
                        flush=True,
                    )

        if len(member_args_list) == 1:
            member_wall_fracs = [1.0]
        elif len(member_args_list) == 2:
            w0_f = min(0.85, max(0.15, float(base_args.m0_wall_frac)))
            member_wall_fracs = [w0_f, 1.0 - w0_f]
        else:
            raw_wf = [
                max(0.05, float(base_args.m0_wall_frac)),
                max(0.05, float(base_args.m1_wall_frac)),
                max(0.05, float(base_args.m2_wall_frac)),
            ]
            while len(raw_wf) < len(member_args_list):
                raw_wf.append(raw_wf[-1])
            raw_wf = raw_wf[: len(member_args_list)]
            wf_s = sum(raw_wf)
            member_wall_fracs = [x / wf_s for x in raw_wf]

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()
        clock.init(base_args.out)
        raw_budget_s = float(clock.budget_seconds())
        member_records = []
        extra_stopped = False

        for member_idx, args in enumerate(member_args_list):
            is_last_member = (member_idx == len(member_args_list) - 1)
            p_inc_cur = p_inc_1w if bool(args.one_win_per_sess) else p_inc_gt
            resampler_box = [GoldenEpochResampler(p_inc_cur, repo_ids, train_excl_set, seed=args.seed + 777)]
            if extra_pool is not None:
                extra_pool.ctx_warmup = int(args.ctx_warmup)
                extra_pool.reset_cursors()
                extra_pool.set_p_extra(float(args.extra_mix_prob))
            if rank == 0:
                print(
                    f"[member {member_idx}/{len(member_args_list)}] arch={args.arch} L={args.layers} D={args.hidden} mlp={args.mlp_dim} "
                    f"win={args.window_schedule} holo={args.holo_gammas} rope={args.rope_theta:.0f} seed={args.seed} "
                    f"p_ex={args.extra_mix_prob} cd={args.extra_cd_start}->{args.extra_cd_end} neftune={args.neftune_eta} "
                    f"tile={bool(args.golden_part_tile)} 1win={bool(args.one_win_per_sess)} cwarm={args.ctx_warmup}",
                    flush=True,
                )
            # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
            T_final = int(args.seq_len)
            B_final = max(world, (int(args.batch) // world) * world)
            if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
                if T_final <= 32768:
                    # Native 32K stages: 16K x 2B -> 32K x B -> 32K x (2B if stage3_double else B)
                    # OOM guard: 24L x 1024D keeps constant 32K local tokens/GPU when stage3_double=0!
                    T1 = max(128, T_final // 2)
                    B1 = B_final * 2
                    T2 = T_final
                    B2 = B_final
                    T3 = T_final
                    B3 = (B_final * 2) if bool(args.stage3_double) else B_final
                else:
                    T1 = max(128, T_final // 4)
                    B1 = B_final * 2
                    T2 = max(256, T_final // 2)
                    B2 = B_final
                    T3 = T_final
                    B3 = B_final
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T3, B3, 2.0),
                ]
            else:
                stages = [(T_final, B_final, 2.0)]

            max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

            is_ink = (str(getattr(args, "arch", "mhgau")) == "inkling_2_mini")
            win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
            holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
            layer_windows = []
            if is_ink:
                fe = max(1, int(args.ink_full_every))
                fo_raw = int(args.ink_full_offset)
                fo = (fe - 1) if fo_raw < 0 else (fo_raw % fe)
                for l_i in range(args.layers):
                    layer_windows.append(-1 if (l_i % fe == fo) else int(args.ink_window))
            else:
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
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                    golden_part_tile=bool(args.golden_part_tile),
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            # 6. Build member architecture (`Inkling2Mini` 1-Pass + Canon-D + XSA vs Gen-10 Hopper SM90 `MHGAU`)
            eot_id_tok = ctok.token_to_id("<|eot_id|>")
            eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
            if is_ink:
                ink_inter_eff = int(args.ink_inter) if int(args.ink_inter) > 0 else int(args.mlp_dim)
                ink_eval_p = int(args.ink_eval_passes) if int(args.ink_eval_passes) > 0 else int(args.ink_loop_passes)
                ink_blk_sz = int(args.ink_block_size)
                if int(args.layers) % ink_blk_sz != 0:
                    ink_blk_sz = 2 if (int(args.layers) % 2 == 0) else 1
                if int(args.ink_loop_passes) <= 1:
                    ink_ls, ink_le = 0, int(args.layers)
                else:
                    ink_ls = int(args.ink_loop_start)
                    ink_le = min(int(args.layers), int(args.ink_loop_end))
                mcfg = dict(
                    M.INKLING_CONFIG,
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    layers=int(args.layers),
                    hidden=int(args.hidden),
                    inter=ink_inter_eff,
                    heads=int(args.heads),
                    kv_heads=int(args.ink_kv_heads),
                    head_dim=int(args.head_dim),
                    seq_len=T_final,
                    sliding_window_size=int(args.ink_window),
                    rel_extent=int(args.ink_rel_ext),
                    d_rel=int(args.ink_d_rel),
                    fourier_rel_near=(
                        min(int(args.ink_fourier_rel_near), max(0, int(args.ink_rel_ext) // 2))
                        if smoke_small
                        else int(args.ink_fourier_rel_near)
                    ),
                    fourier_rel_freqs=(
                        min(int(args.ink_fourier_rel_freqs), max(1, (int(args.ink_rel_ext) - min(int(args.ink_fourier_rel_near), max(0, int(args.ink_rel_ext) // 2))) // 2))
                        if smoke_small
                        else int(args.ink_fourier_rel_freqs)
                    ),
                    n_layers_per_attn_res_block=ink_blk_sz,
                    full_every=int(args.ink_full_every),
                    full_offset=int(args.ink_full_offset),
                    loop_num_passes=int(args.ink_loop_passes),
                    loop_start=ink_ls,
                    loop_end=ink_le,
                    eval_passes=ink_eval_p,
                    ckpt_every=int(args.ink_ckpt_every),
                    split_ckpt=bool(args.ink_split_ckpt),
                    use_canon_d=bool(args.ink_canon_d),
                    xsa_mode=str(args.ink_xsa_mode),
                    depth_heads=int(args.ink_depth_heads),
                    use_unit_sconv=bool(args.ink_unit_sconv),
                    use_q_sconv=bool(args.ink_q_sconv),
                    use_canon_emb=bool(args.ink_canon_emb),
                    use_smear=bool(args.ink_smear),
                    sublayer_scale=bool(args.ink_sublayer_scale),
                    indep_head=bool(args.ink_indep_head),
                    use_x0_ve=bool(args.ink_x0_ve),
                    logit_softcap=bool(args.logit_softcap),
                    use_hydra_out=bool(args.use_hydra_out),
                    hydra_dim=min(int(args.hydra_dim), 32) if smoke_small else int(args.hydra_dim),
                    hydra_primes=(
                        _HYDRA_PRIME_TRIPLES_SMOKE[member_idx % len(_HYDRA_PRIME_TRIPLES_SMOKE)]
                        if smoke_small
                        else _HYDRA_PRIME_TRIPLES[member_idx % len(_HYDRA_PRIME_TRIPLES)]
                    ),
                    hydra_per_norm=bool(args.hydra_per_norm),
                    hydra_gate_init=float(args.hydra_gate_init),
                    use_x0_gates=bool(args.ink_x0_gates),
                    x0_gate_init=float(args.ink_x0_gate_init),
                )
                model = M.Inkling2Mini(mcfg, init_weights=False).to(device)
                model.reset_parameters(args.seed)
                fa3_glob, fa3_win = False, False
            else:
                mcfg = dict(
                    M.CONFIG,
                    vocab=ctok.vocab_size,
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
                    logit_softcap=bool(args.logit_softcap),
                    s_iso_init=float(args.s_iso_init),
                    ctw0_diag_init=float(args.ctw0_diag_init),
                    ctw0_bias_init=float(args.ctw0_bias_init),
                    holo_gammas=holo_gammas,
                    atom_init=float(args.atom_init),
                    use_k_ro_bias=bool(args.use_k_ro_bias),
                    use_hydra_out=bool(args.use_hydra_out),
                    hydra_dim=min(int(args.hydra_dim), 32) if smoke_small else int(args.hydra_dim),
                    hydra_primes=(
                        _HYDRA_PRIME_TRIPLES_SMOKE[member_idx % len(_HYDRA_PRIME_TRIPLES_SMOKE)]
                        if smoke_small
                        else _HYDRA_PRIME_TRIPLES[member_idx % len(_HYDRA_PRIME_TRIPLES)]
                    ),
                    hydra_per_norm=bool(args.hydra_per_norm),
                    hydra_gate_init=float(args.hydra_gate_init),
                )
                model = M.MHGAU(mcfg, init_weights=False).to(device)
                model.reset_parameters(args.seed)
                _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

            if head_bias_prior is not None and hasattr(model, "head_bias"):
                model.head_bias.copy_(head_bias_prior)
            surf_rows_all = None
            if args.use_in_surface or args.use_surf_head:
                surf_rows_all = LEX.surface_rows(
                    ctok.pb,
                    tagger.canon_lut,
                    specials=(*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id),
                ).to(device=device, dtype=torch.long)
            if args.use_in_surface:
                model.surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
            if args.use_surf_head:
                model.head_surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

            if not args.smem_ce and device.type == "cuda":
                CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size, int(bool(args.logit_softcap)))] = None
            smem_ok = (
                CK.verify_dense_bf16_ce(
                    ctok.vocab_size, args.hidden, device,
                    use_softcap=bool(args.logit_softcap), z_loss_weight=float(args.z_loss),
                )
                if args.smem_ce
                else False
            )

            if args.compile and device.type == "cuda":
                OZ.compile_optim_helpers()
                if is_ink:
                    M.compile_inkling_blocks()

            if is_ink:
                opt = OZ.ShardedInklingMuonH(
                    model, rank=rank, world=world,
                    horizon_b2=bool(args.horizon_b2),
                    mom_warm_steps=200,
                    head_row_eq=float(args.head_row_eq),
                    wd_emb=float(args.wd_emb),
                )
                rope_cos, rope_sin = None, None
            else:
                opt = OZ.ShardedSplitMuonH(
                    model, rank=rank, world=world,
                    horizon_b2=bool(args.horizon_b2),
                    mom_warm_steps=200,
                    head_row_eq=float(args.head_row_eq),
                    wd_emb=float(args.wd_emb),
                )
                rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()

            # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer!
            use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
            mtp_cap = min(int(args.mtp_cap), max_local_toks)
            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(args.hidden, eps=mcfg["eps"]).to(device)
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

                def _make_mtp_opt():
                    return torch.optim.AdamW(
                        mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                        fused=torch.cuda.is_available(),
                    )

                mtp_opt = _make_mtp_opt()
                mtp_ws = CK.DenseBF16CEWorkspace(
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            # 20-Category LUTs (`0..9` native `/data/train` + `10..19` ExtraRoleGate for `/data/train/extra/`)
            orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
            ea = float(args.extra_args_scale) if bool(args.extra_role_gate) else 1.0
            eo = float(args.extra_off_scale) if bool(args.extra_role_gate) else 1.0
            ex_sys = 0.0 if bool(args.extra_role_gate) else float(args.w_sys)
            w_dead_lut = torch.tensor(
                [
                    args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    args.w_tool * eo, 0.0, 0.0, args.w_think * eo, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                dtype=torch.float32, device=device,
            )
            w_ctx_lut = torch.tensor(
                [
                    0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                    0.0, ex_sys, args.w_user * eo, 0.0, w_reply * eo, w_tc_shell * eo, 0.0, 0.0, 0.0, 0.0,
                ],
                dtype=torch.float32, device=device,
            )
            w_src_lut = torch.tensor(
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src * ea, 0.0,
                ],
                dtype=torch.float32, device=device,
            )
            w_synth_lut = torch.tensor(
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ea, 0.0, 0.0, 0.0,
                ],
                dtype=torch.float32, device=device,
            )
            w_copy_lut = torch.tensor(
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ea, 0.0, orphan_w * ea,
                ],
                dtype=torch.float32, device=device,
            )
            mtp_cat_lut = torch.tensor(
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.25, ea, ea, 0.0, orphan_w * ea,
                ],
                dtype=torch.float32, device=device,
            )
            if args.ctx_only_conj:
                _conj_base = [True, False, True, True, False, False, False, False, True, False]
            else:
                _conj_base = [True, False, True, True, False, False, True, True, True, True]
            conj_cat_lut = torch.tensor(_conj_base + _conj_base, dtype=torch.bool, device=device)
            phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
            n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
            conj_stats = tagger.conj_stats
            has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world,
                surf_rows=(model.head_surface_rows if args.use_surf_head else None),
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

            use_direct_leaf = (not is_ink) and ((device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON))
            use_head_bias = (head_bias_prior is not None) and hasattr(model, "head_bias")

            def compute_aux_schedules(t_frac: float, af_cur: float):
                if t_frac <= args.anneal_start:
                    af_dead = 1.0
                    af_src = 1.0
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

                conj_end = float(args.conj_end) if args.ctx_only_conj else float(args.stage2_end)
                if t_frac >= conj_end:
                    conj_scale = 0.0
                elif t_frac <= args.stage1_end:
                    conj_scale = 1.0
                else:
                    conj_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, conj_end - args.stage1_end)

                beta_conj_cur = (args.beta_conj_max * conj_scale) if has_conj_vocab else 0.0
                lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
                lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
                return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, do_swa_snap: bool = False,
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

                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)

                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = (
                    (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)
                    | (cat_tgt == 16) | (cat_tgt == 17) | (cat_tgt == 19)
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
                    N_loc = valid.shape[0]
                    if lam2_cur > 0.0 and N_loc >= 2:
                        valid2 = valid[:-1] & valid[1:]
                        vf2 = valid2.to(torch.float32)
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2
                        k2 = min(mtp_cap, N_loc - 1)
                        if args.unbiased_mtp:
                            idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                            w2_sel = w2_cand.index_select(0, idx2)
                        else:
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        vf3 = valid3.to(torch.float32)
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3
                        k3 = min(mtp_cap, N_loc - 2)
                        if args.unbiased_mtp:
                            idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False).indices
                            w3_sel = w3_cand.index_select(0, idx3)
                        else:
                            w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                        w3_sum = w3_sel.sum()

                w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
                w_work = (
                    dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
                    if (use_ddp and world > 1)
                    else None
                )

                if not is_ink:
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

                if args.neftune_eta > 0.0 and lr_cur > 0.0:
                    if t_frac_cur <= args.wsd_decay:
                        neftune_cur = float(args.neftune_eta)
                    else:
                        cd_p = min(1.0, max(0.0, (t_frac_cur - args.wsd_decay) / max(1e-6, 1.0 - args.wsd_decay)))
                        neftune_cur = float(args.neftune_eta) * (1.0 - cd_p)
                else:
                    neftune_cur = 0.0

                if is_ink:
                    h = model.hidden(ids, cu, mx, neftune_eta=neftune_cur)
                elif use_direct_leaf:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                        neftune_eta=neftune_cur,
                    )
                else:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        neftune_eta=neftune_cur,
                    )
                if do_prof:
                    ev1.record()

                use_sc = bool(args.logit_softcap)
                z_loss_w = float(args.z_loss)
                hb_cur = model.head_bias if use_head_bias else None
                h_ce = (
                    F.dropout(h, p=float(args.drop_head), training=True)
                    if (float(args.drop_head) > 0.0 and model.training and lr_cur > 0.0 and t_frac_cur < 0.90)
                    else h
                )
                loss_main = CK.FusedDenseBF16CE.apply(
                    h_ce, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, use_sc, z_loss_w, hb_cur,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_raw = model.embed.weight.detach()
                    emb_det = (
                        LEX.compose_vocab(emb_raw, model.surface_rows)
                        if (model.surface_rows is not None and model.surface_rows.numel() > 0)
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
                            None, 0.0, False, use_sc, 0.0, hb_cur,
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
                            None, 0.0, False, use_sc, 0.0, hb_cur,
                        )
                        total_loss = total_loss + lam3_cur * loss3
                if do_prof:
                    ev2.record()

                total_loss.backward()
                if do_prof:
                    ev3.record()

                # Overlap zero-copy `mtp_flat_buf` async `all_reduce` under `opt.step()`!
                mtp_work = None
                if mtp_active and use_ddp and world > 1:
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            if p.grad is not None:
                                fv.copy_(p.grad)
                            p.grad = fv
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                if (not is_ink) and (not use_direct_leaf):
                    for l_idx, blk in enumerate(model.layers):
                        w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                        g_uvqk = torch.cat(
                            [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                        )
                        w_uvqk_leaf.grad = g_uvqk
                        wo_leaf.grad = blk.w_o.weight.grad
                        if blk.mlp_dim > 0 and w_gu_leaf is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                            w_down_leaf.grad = blk.w_down.weight.grad
                    if opt.w_ve_all_leaf is not None:
                        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                    for p in opt.muon_params:
                        p.grad = None

                wd_scale_cur = (lr_cur / max(1e-12, peak_lr)) if bool(args.adamc_wd) else 1.0
                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, wd_scale=wd_scale_cur,
                )
                if args.swa_enable and do_swa_snap and lr_cur > 0.0 and t_frac_cur >= float(args.swa_start):
                    opt.swa_update()
                if args.pema_enable and do_swa_snap and lr_cur > 0.0 and t_frac_cur >= float(args.pema_start):
                    opt.pema_update(gamma=float(args.pema_gamma))

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        lr_ratio_mtp = lr_cur / max(1e-12, peak_lr)
                        mtp_lr = peak_mtp_lr * lr_ratio_mtp
                        base_mtp_wd = float(mtp_opt.defaults.get("weight_decay", 0.01))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                            grp["weight_decay"] = base_mtp_wd * lr_ratio_mtp
                        mtp_opt.step()

                if do_prof:
                    ev4.record()
                    ev4.synchronize()
                    print(
                        f"[prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if (not is_ink) and (not use_direct_leaf):
                    opt.sync_fp32_to_model()
                return loss_main, st

            # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

            if is_ink and bool(args.ink_auto_ckpt) and device.type == "cuda" and int(model.c.get("loop_num_passes", 1)) == 1:
                T_p, B_p = max(((int(t_), int(b_)) for t_, b_, _ in stages), key=lambda tb: tb[0] * tb[1])
                loc_b_p = max(1, B_p // max(1, world))
                n_p_toks = T_p * loc_b_p
                ids_p = torch.full((n_p_toks,), int(ctok.bos_id), dtype=torch.long, device=device)
                cu_p = torch.arange(0, n_p_toks + 1, T_p, dtype=torch.int32, device=device)
                max_gib_lim = float(args.ink_auto_ckpt_max_gib)
                cands = [
                    (False, 1, True, "no_ckpt"),
                    (True, 2, True, "ckpt_every=2,split"),
                    (True, 1, True, "ckpt_every=1,split"),
                ]
                chosen_tag = "ckpt_every=1,split"
                chosen_peak = 0.0
                for ck_loop, ck_ev, ck_sp, tag in cands:
                    model.c["checkpoint_loop"] = ck_loop
                    model.c["ckpt_every"] = ck_ev
                    model.c["split_ckpt"] = ck_sp
                    opt.zero_grads()
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    ok_loc = 0
                    peak_gib = 999.0
                    h_p = None
                    g_p = None
                    try:
                        h_p = model.hidden(ids_p, cu_p, T_p)
                        g_p = torch.zeros_like(h_p)
                        g_p.fill_(1e-4)
                        h_p.backward(g_p)
                        h_p = None
                        g_p = None
                        torch.cuda.synchronize(device)
                        peak_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
                        if peak_gib <= max_gib_lim:
                            ok_loc = 1
                    except torch.cuda.OutOfMemoryError:
                        ok_loc = 0
                        peak_gib = 999.0
                    except Exception:
                        ok_loc = 0
                        peak_gib = 999.0
                    finally:
                        h_p = None
                        g_p = None
                    opt.zero_grads()
                    torch.cuda.empty_cache()
                    ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=device)
                    pk_t = torch.tensor([peak_gib], dtype=torch.float32, device=device)
                    if use_ddp and dist.is_initialized():
                        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                        dist.all_reduce(pk_t, op=dist.ReduceOp.MAX)
                    if int(ok_t.item()) == 1:
                        chosen_tag = tag
                        chosen_peak = float(pk_t.item())
                        break
                    chosen_peak = float(pk_t.item())
                del ids_p, cu_p
                torch.cuda.empty_cache()
                if rank == 0:
                    print(
                        f"[ink_auto_ckpt] selected={chosen_tag} peak_hbm={chosen_peak:.2f}GiB "
                        f"(limit={max_gib_lim:.1f}GiB, probe_shape={T_p}x{loc_b_p}/rank)",
                        flush=True,
                    )

            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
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
            opt.swa_free()
            opt.swa_count = 0
            opt.pema_count = 0
            opt.zero_grads()

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                extra_pool=extra_pool,
            )
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"L={args.layers} softcap={bool(args.logit_softcap)} z_loss={args.z_loss} neftune={args.neftune_eta} "
                    f"extra={bool(extra_tmp_dir)}(p={args.extra_mix_prob},gate={bool(args.extra_role_gate)},cd={args.extra_cd_start}->{args.extra_cd_end}) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"probe9={[int(x) for x in probe_counts.tolist()]} "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            wall_so_far = time.perf_counter() - t_wall0
            m_clock_start_local = float(clock.total())
            tw_t = torch.tensor([wall_so_far, m_clock_start_local], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t[0].item())
            m_clock_start = float(tw_t[1].item())
            rem_members = len(member_args_list) - member_idx
            rem_save_cushions = sum(15.0 if ma.layers >= 18 else 8.0 for ma in member_args_list[member_idx:])
            ens_cal_reserve_s = 80.0 if len(member_args_list) >= 3 else (45.0 if len(member_args_list) == 2 else 0.0)
            rem_frac_sum = max(1e-6, sum(member_wall_fracs[member_idx:]))
            my_share = 1.0 if is_last_member else (member_wall_fracs[member_idx] / rem_frac_sum)
            rem_raw = (raw_budget_s - m_clock_start) if math.isfinite(raw_budget_s) else raw_budget_s
            avail_pool_raw = (
                max(30.0 * rem_members, rem_raw - ens_cal_reserve_s - rem_save_cushions)
                if math.isfinite(rem_raw)
                else rem_raw
            )
            if base_args.target_train_wall > 0.0:
                avail_pool_wall = max(
                    30.0 * rem_members,
                    float(base_args.target_train_wall) - wall_so_far - ens_cal_reserve_s - rem_save_cushions,
                )
                budget_s = min(avail_pool_raw, avail_pool_wall) * my_share
            else:
                budget_s = avail_pool_raw * my_share
            milestone_steps = {int(x.strip()) for x in args.eval_milestones.split(",") if x.strip()}
            if smoke_small and args.max_steps > 0:
                milestone_steps = {max(1, int(args.max_steps) // 2)}
            has_avg_bank = bool(args.swa_enable) or bool(args.pema_enable)
            post_cal_reserve_s = (8.5 if args.layers >= 18 else 5.5) if has_avg_bank else 1.0
            step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
            if rank == 0:
                print(
                    f"[clock] member={member_idx}/{len(member_args_list)}(share={my_share:.3f}) "
                    f"raw_budget={raw_budget_s:.1f}s target_wall={base_args.target_train_wall:.1f}s "
                    f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s "
                    f"milestones={sorted(milestone_steps)} val_docs={len(val_eval_docs)} seen_docs={len(seen_eval_docs)}",
                    flush=True,
                )

            # 8. Clocked Speedrun Training Loop + Seen/Unseen Memorization-Gap Milestones + Frobenius Sphere-SWA
            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            milestone_log = []
            # 00:45 UTC collective-hang guard: [elapsed_s, stop_from_r0, n_new_extra_shards] broadcast identically
            ctrl_t = torch.zeros(3, dtype=torch.float32, device=device)
            elapsed_s = 0.0
            avg_dt = 0.16 if args.layers >= 18 else 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            finalized_in_clock = False
            dyn_cfg = {"enabled": False, "lr_head": 0.0}
            swa_info = {"enabled": bool(args.swa_enable), "selected_alpha": 0.0, "swa_snapshots": 0}

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                    est_tot = elapsed_s + avg_dt
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

                # Update dynamic p_extra schedule: flat extra_mix_prob -> linear cooldown -> 100% pure /data/train
                if extra_pool is not None:
                    if t_frac_sched <= args.extra_cd_start:
                        p_ex_cur = float(args.extra_mix_prob)
                    elif t_frac_sched >= args.extra_cd_end:
                        p_ex_cur = 0.0
                    else:
                        cd_f = (t_frac_sched - args.extra_cd_start) / max(1e-6, args.extra_cd_end - args.extra_cd_start)
                        p_ex_cur = float(args.extra_mix_prob) * (1.0 - cd_f)
                    extra_pool.set_p_extra(p_ex_cur)
                    if is_last_member and (not extra_stopped) and p_ex_cur <= 0.0 and extra_streamer is not None:
                        extra_streamer.stop()
                        extra_stopped = True

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                    step=step,
                    t_frac=t_frac_sched,
                    peak_lr=peak_lr,
                    warmup_steps=args.warmup_steps,
                    wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac,
                    anneal_start=args.anneal_start,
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

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                do_swa_snap = (bool(args.swa_enable) or bool(args.pema_enable)) and (
                    (step % max(1, int(args.swa_every)) == 0)
                    or (args.max_steps > 0 and step >= args.max_steps - 1)
                )
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                    do_swa_snap=do_swa_snap,
                )

                should_finalize_now = (not finalized_in_clock) and (
                    (args.max_steps > 0 and step >= args.max_steps)
                    or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
                )
                if (step in milestone_steps) and (not should_finalize_now) and (len(val_eval_docs) > 0 or len(seen_eval_docs) > 0):
                    t_ms0 = time.perf_counter()
                    lv_arg = opt.bf16_layer_views if use_direct_leaf else None
                    ve_arg = opt.w_ve_all_leaf if use_direct_leaf else None
                    seen_bpb, seen_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world,
                        bf16_layer_views=lv_arg, w_ve_all_leaf=ve_arg, head_weight=opt.head_act,
                    )
                    unseen_bpb, unseen_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                        bf16_layer_views=lv_arg, w_ve_all_leaf=ve_arg, head_weight=opt.head_act,
                    )
                    ms_rec = {
                        "tag": f"step_{step}",
                        "step": int(step),
                        "tokens": int(total_tokens),
                        "seen_train_bpb": round(seen_bpb, 6),
                        "unseen_val_bpb": round(unseen_bpb, 6),
                        "mem_gap_bpb": round(unseen_bpb - seen_bpb, 6),
                        "seen_bytes": int(seen_b),
                        "unseen_bytes": int(unseen_b),
                        "eval_s": round(time.perf_counter() - t_ms0, 2),
                    }
                    milestone_log.append(ms_rec)
                    if rank == 0:
                        print(f"[milestone] {ms_rec}", flush=True)

                if should_finalize_now:
                    model.eval()
                    if args.swa_enable and opt.swa_count == 0 and lr_cur > 0.0:
                        opt.swa_update()
                    if args.pema_enable and opt.pema_count == 0 and lr_cur > 0.0:
                        opt.pema_update(gamma=float(args.pema_gamma))
                    opt.sync_fp32_to_model()
                    t_swa0 = time.perf_counter()
                    bpb_live, val_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                    )
                    cand_scores = {"live:0.0": round(bpb_live, 6)}
                    best_bank = "live"
                    best_alpha = 0.0
                    best_bpb = bpb_live
                    if len(val_eval_docs) > 0 and val_b > 0 and (
                        (args.swa_enable and opt.swa_count >= 1) or (args.pema_enable and opt.pema_count >= 1)
                    ):
                        live_bak = None
                        if args.swa_enable and opt.swa_count >= 1:
                            alphas_swa = (0.5, 1.0) if smoke_small else (0.5, 0.75, 1.0)
                            for a_try in alphas_swa:
                                live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
                                bpb_a, _ = eval_docs_tool_args_bpb(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                cand_scores[f"swa:{a_try}"] = round(bpb_a, 6)
                                if bpb_a < best_bpb - 1e-5:
                                    best_bpb = bpb_a
                                    best_bank = "swa"
                                    best_alpha = float(a_try)
                        if args.pema_enable and opt.pema_count >= 1:
                            alphas_pema = (1.0,) if smoke_small else (0.75, 1.0)
                            for a_try in alphas_pema:
                                live_bak = opt.sync_pema_to_model(alpha=a_try, live_adam_backup=live_bak)
                                bpb_a, _ = eval_docs_tool_args_bpb(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                cand_scores[f"pema:{a_try}"] = round(bpb_a, 6)
                                if bpb_a < best_bpb - 1e-5:
                                    best_bpb = bpb_a
                                    best_bank = "pema"
                                    best_alpha = float(a_try)
                        if best_bank == "swa" and best_alpha > 0.0:
                            opt.sync_swa_to_model(alpha=best_alpha, live_adam_backup=live_bak)
                        elif best_bank == "pema" and best_alpha > 0.0:
                            opt.sync_pema_to_model(alpha=best_alpha, live_adam_backup=live_bak)
                        elif live_bak is not None:
                            opt.restore_live_model(live_bak)
                        del live_bak
                    seen_fin, seen_b_fin = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world
                    )
                    fin_rec = {
                        "tag": "final_post_swa",
                        "step": int(step),
                        "tokens": int(total_tokens),
                        "seen_train_bpb": round(seen_fin, 6),
                        "unseen_val_bpb": round(best_bpb, 6),
                        "mem_gap_bpb": round(best_bpb - seen_fin, 6),
                        "seen_bytes": int(seen_b_fin),
                        "unseen_bytes": int(val_b),
                        "selected_bank": best_bank,
                        "selected_alpha": best_alpha,
                    }
                    milestone_log.append(fin_rec)
                    swa_info = {
                        "enabled": bool(args.swa_enable or args.pema_enable),
                        "swa_snapshots": int(opt.swa_count),
                        "pema_snapshots": int(opt.pema_count),
                        "pema_gamma": float(args.pema_gamma),
                        "selected_bank": best_bank,
                        "selected_alpha": best_alpha,
                        "live_bpb": round(bpb_live, 6),
                        "selected_bpb": round(best_bpb, 6),
                        "delta_bpb": round(best_bpb - bpb_live, 6),
                        "candidates": cand_scores,
                        "val_bytes": int(val_b),
                        "eval_s": round(time.perf_counter() - t_swa0, 2),
                    }
                    opt.swa_free()
                    if rank == 0:
                        print(f"[swa_select] {swa_info}", flush=True)
                        print(f"[milestone] {fin_rec}", flush=True)
                    finalized_in_clock = True

                go_local = clock.stop()

                # 00:45 UTC guard: near_boundary uses ONLY rank-synchronized scalars (never rank-local `go_local`!)
                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or should_finalize_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
                )
                stop_from_r0 = False
                if near_boundary:
                    pending_new_shards = []
                    if rank == 0:
                        try:
                            if extra_streamer is not None and (not extra_stopped) and (step <= 4 or step % 16 == 0):
                                pending_new_shards = extra_streamer.poll_new_shards()
                            ctrl_t[0] = max(0.0, float(clock.total()) - m_clock_start)
                            ctrl_t[1] = 0.0 if go_local else 1.0
                            ctrl_t[2] = float(len(pending_new_shards))
                        except Exception:
                            traceback.print_exc()
                            ctrl_t[0] = max(0.0, float(clock.total()) - m_clock_start)
                            ctrl_t[1] = 0.0 if go_local else 1.0
                            ctrl_t[2] = 0.0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t[0].item())
                    stop_from_r0 = float(ctrl_t[1].item()) > 0.5
                    n_new_ex = int(round(float(ctrl_t[2].item())))
                    if n_new_ex > 0 and extra_pool is not None:
                        if use_ddp:
                            ex_pkg = [pending_new_shards if rank == 0 else None]
                            dist.broadcast_object_list(ex_pkg, src=0)
                            pending_new_shards = ex_pkg[0] or []
                        n_added = extra_pool.mount_shards(pending_new_shards)
                        if rank == 0 and n_added > 0:
                            print(
                                f"[extra_mount] step={step} +{n_added} shards "
                                f"(total={len(extra_pool.mounted_stems)} shards, {extra_pool.total_toks/1e6:.1f}M toks, "
                                f"p_extra={extra_pool.p_extra:.3f})",
                                flush=True,
                            )
                    if step > last_sync_step and not should_finalize_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or stop_from_r0):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - m_clock_start)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    ex_str = (
                        f" ex={extra_pool.p_extra:.2f}({len(extra_pool.mounted_stems)})"
                        if extra_pool is not None
                        else ""
                    )
                    print(
                        f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f}"
                        f"{ex_str} gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
                if finalized_in_clock or stop_from_r0 or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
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

                t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if args.max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = max(0.0, float(clock.total()) - m_clock_start)
                            ctrl_t[1] = 0.0 if go_local else 1.0
                            ctrl_t[2] = 0.0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t[0].item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, step_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(stage_steps)
                        if use_ddp:
                            _cur_pkt = [int(ep_next), float(frac_next)]
                            dist.broadcast_object_list(_cur_pkt, src=0)
                            ep_next, frac_next = int(_cur_pkt[0]), float(_cur_pkt[1])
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

                        # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`, exception-guarded)!
                        if meta_pending:
                            if rank == 0:
                                try:
                                    raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                    still_running = (meta_err2 == "running")
                                    if raw_m2 is not None:
                                        act_m2 = _slice_raw_meta(raw_m2)
                                        fit2, val2, excl2 = split_and_guard_holdout_docs(
                                            offs, act_m2, prompt_hashes, k_ptr_fit, k_val_eval,
                                            args.seed, args.seq_len, prev_fit=ptr_fit_docs, prev_val=val_eval_docs,
                                        )
                                        if args.sub10:
                                            _rm2 = act_m2[1]
                                            for _di in range(len(offs)):
                                                if _di not in excl2:
                                                    _rk = str(_rm2[_di] or "").strip() or f"doc_{_di}"
                                                    if hashlib.sha1(_rk.encode("utf-8")).hexdigest()[-1] != "0":
                                                        excl2.add(_di)
                                        p_inc2_gt, repo_ids2, sel_stats2 = compute_selection_plan(
                                            offs, act_m2, prompt_hashes, excl2,
                                            T=args.seq_len,
                                            one_win_per_sess=False,
                                            tier_a_frac=args.tier_a_frac,
                                            repo_alpha=args.repo_alpha,
                                            res0_rel=args.res0_rel,
                                            dup_rel=args.dup_rel,
                                        )
                                        p_inc2_1w, _, _ = compute_selection_plan(
                                            offs, act_m2, prompt_hashes, excl2,
                                            T=args.seq_len,
                                            one_win_per_sess=True,
                                            tier_a_frac=args.tier_a_frac,
                                            repo_alpha=args.repo_alpha,
                                            res0_rel=args.res0_rel,
                                            dup_rel=args.dup_rel,
                                        )
                                        sel_stats2["meta_hotswapped"] = True
                                        sel_stats2["n_ptr_fit"] = len(fit2)
                                        sel_stats2["n_val_eval"] = len(val2)
                                        hs_pkg = ("swapped", fit2, val2, sorted(excl2), p_inc2_gt, p_inc2_1w, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2)
                                    elif still_running:
                                        hs_pkg = ("running", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                    else:
                                        hs_pkg = ("failed", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                except Exception as exc:
                                    traceback.print_exc()
                                    hs_pkg = ("failed", None, None, None, None, None, None, None, 0.0, f"exc:{exc}")
                            else:
                                hs_pkg = None
                            if use_ddp:
                                hs_list = [hs_pkg]
                                dist.broadcast_object_list(hs_list, src=0)
                                hs_pkg = hs_list[0]
                            if hs_pkg[0] == "swapped":
                                meta_pending = False
                                _, ptr_fit_docs, val_eval_docs, excl2_l, p_inc_gt, p_inc_1w, repo_ids, sel_stats, meta_s, meta_err = hs_pkg
                                p_inc_cur = p_inc_1w if bool(args.one_win_per_sess) else p_inc_gt
                                train_excl_set = set(excl2_l)
                                seen_eval_docs = pick_seen_eval_docs(
                                    offs, p_inc_cur, train_excl_set, k_seen_eval, args.seed, args.seq_len
                                )
                                resampler_box[0] = GoldenEpochResampler(p_inc_cur, repo_ids, train_excl_set, seed=args.seed + 777)
                                epoch_cache.clear()
                                if rank == 0:
                                    print(
                                        f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}",
                                        flush=True,
                                    )
                            elif hs_pkg[0] == "failed":
                                meta_pending = False
                                meta_s, meta_err = hs_pkg[8], hs_pkg[9]
                                if rank == 0:
                                    print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                            extra_pool=extra_pool,
                        )
                        if rank == 0:
                            print(
                                f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - m_clock_start) if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if not finalized_in_clock:
                model.eval()
                opt.sync_fp32_to_model()
                opt.swa_free()

            # Bit-exact compile-away fold of DualSurface (`InSurface` + `SurfHead`) into standard MHGAU weights (`0.000s` eval cost!)
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                model.surface_rows = None
            if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                model.head_surface_rows = None

            m_fname = "model.pt" if len(member_args_list) == 1 else f"model_{member_idx}.pt"
            m_save_ok = [True, ""]
            m_summary = {}
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    ctok.save(os.path.join(args.out, "custom_tok.json"))
                    torch.save(model.state_dict(), os.path.join(args.out, m_fname))
                    mean_step_s = t_train_done / max(1, step)
                    overall_tok_s = total_tokens / max(1e-6, t_train_done)
                    m_summary = {
                        "member_idx": int(member_idx),
                        "arch": str(mcfg.get("arch", "mhgau")),
                        "path": m_fname,
                        "layers": int(args.layers),
                        "hidden": int(args.hidden),
                        "heads": int(args.heads),
                        "kv_heads": int(mcfg.get("kv_heads", args.kv_heads)),
                        "block_size": int(mcfg.get("n_layers_per_attn_res_block", 0)) if is_ink else 0,
                        "mlp_dim": int(mcfg.get("inter", args.mlp_dim) if is_ink else args.mlp_dim),
                        "short_window": int(args.short_window),
                        "window_schedule": str(args.window_schedule),
                        "holo_gammas": str(args.holo_gammas),
                        "rope_theta": float(args.rope_theta),
                        "seed": int(args.seed),
                        "steps": step,
                        "total_tokens": int(total_tokens),
                        "clock_s": round(t_train_done, 3),
                        "mean_step_s": round(mean_step_s, 5),
                        "tokens_per_s": int(round(overall_tok_s)),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "stages": stage_log,
                        "milestones": milestone_log,
                        "smem_ce": bool(smem_ok),
                        "ce_chunk": int(ce_chunk_eff),
                        "triton_trunk": bool(M.TK._HAS_TRITON),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "swa": swa_info,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    }
                    print(
                        f"[member {member_idx} done] path={m_fname} L={args.layers} mlp={args.mlp_dim} win={args.window_schedule} "
                        f"steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                        f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                        f"swa={swa_info}",
                        flush=True,
                    )
                except Exception as e:
                    traceback.print_exc()
                    m_save_ok = [False, repr(e)]
            if use_ddp and dist.is_initialized():
                dist.broadcast_object_list(m_save_ok, src=0)
            if not m_save_ok[0]:
                raise RuntimeError(f"rank-0 member {member_idx} save failed: {m_save_ok[1]}")
            member_records.append({
                "path": m_fname,
                "model": mcfg,
                "weight": 1.0 / len(member_args_list),
                "inv_tau": 1.0,
                "summary": m_summary,
            })
            del model, opt, run_step, rope_cos, rope_sin
            if is_ink:
                M.reset_inkling_compile()
            if use_mtp:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask, mtp_params
            gc.collect()
            if hasattr(torch, "_dynamo"):
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()
        args = base_args
        if extra_streamer is not None and (not extra_stopped):
            extra_streamer.stop()
            extra_stopped = True

        cal_info = {
            "accepted": False,
            "weights": [r["weight"] for r in member_records],
            "inv_taus": [1.0] * len(member_records),
            "beta_geo": 0.0,
        }
        if len(member_records) >= 2:
            cal_ok = [True, ""]
            try:
                cal_info = calibrate_ensemble_oos(
                    args.out, member_records, ctok, toks, cats_mmap, offs, val_eval_docs, device,
                    rank=rank, world=world,
                )
                for k_i in range(len(member_records)):
                    member_records[k_i]["weight"] = float(cal_info["weights"][k_i])
                    member_records[k_i]["inv_tau"] = float(cal_info["inv_taus"][k_i])
            except Exception as e:
                traceback.print_exc()
                cal_ok = [False, repr(e)]
            if use_ddp and dist.is_initialized():
                dist.broadcast_object_list(cal_ok, src=0)
            if rank == 0:
                print(f"[ensemble_oos_cal] {cal_info}", flush=True)

        final_save_ok = [True, ""]
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                if len(member_records) >= 2:
                    m0_src = os.path.join(args.out, member_records[0]["path"])
                    m_dst = os.path.join(args.out, "model.pt")
                    if os.path.isfile(m0_src) and os.path.abspath(m0_src) != os.path.abspath(m_dst):
                        if os.path.exists(m_dst):
                            os.unlink(m_dst)
                        try:
                            os.link(m0_src, m_dst)
                        except OSError:
                            shutil.copyfile(m0_src, m_dst)
                    ens_payload = {
                        "context": int(args.seq_len),
                        "beta_geo": float(cal_info.get("beta_geo", 0.0)),
                        "alpha_poe": float(cal_info.get("alpha_poe", 1.0)),
                        "calibration": cal_info,
                        "members": [
                            {
                                "path": r["path"],
                                "model": r["model"],
                                "weight": float(r["weight"]),
                                "inv_tau": float(r["inv_tau"]),
                            }
                            for r in member_records
                        ],
                    }
                    with open(os.path.join(args.out, "ensemble.json"), "w", encoding="utf-8") as f:
                        json.dump(ens_payload, f, indent=2)
                cfg_out = {
                    "model": member_records[0]["model"],
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": {"enabled": False, "lr_head": 0.0},
                    "ensemble_k": int(len(member_records)),
                    "ensemble_calibration": cal_info,
                    "group_b_controls": {
                        "use_k_ro_bias": bool(args.use_k_ro_bias),
                        "use_in_surface": bool(args.use_in_surface),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": float(args.head_row_eq),
                        "wd_emb": float(args.wd_emb),
                        "drop_head": float(args.drop_head),
                        "ctx_only_conj": bool(args.ctx_only_conj),
                        "conj_end": float(args.conj_end),
                        "unbiased_mtp": bool(args.unbiased_mtp),
                        "adamc_wd": bool(args.adamc_wd),
                        "swa_start": float(args.swa_start),
                        "swa_every": int(args.swa_every),
                        "pema_enable": bool(args.pema_enable),
                        "pema_start": float(args.pema_start),
                        "pema_gamma": float(args.pema_gamma),
                    },
                    "group_c_controls": {
                        "ensemble_k": int(len(member_records)),
                        "member_wall_fracs": [round(float(x), 4) for x in member_wall_fracs],
                        "member_specs": [
                            {
                                "arch": str(getattr(ma, "arch", "mhgau")),
                                "layers": int(ma.layers),
                                "mlp_dim": int(ma.mlp_dim),
                                "window_schedule": str(ma.window_schedule),
                                "holo_gammas": str(ma.holo_gammas),
                                "rope_theta": float(ma.rope_theta),
                            }
                            for ma in member_args_list
                        ],
                        "stage3_double": bool(args.stage3_double),
                        "logit_softcap": bool(args.logit_softcap),
                        "z_loss": float(args.z_loss),
                        "neftune_eta": float(args.neftune_eta),
                        "use_extra": bool(extra_tmp_dir),
                        "extra_discovered": extra_streamer.discovered_summary if extra_streamer is not None else [],
                        "extra_role_gate": bool(args.extra_role_gate),
                        "extra_mounted_shards": len(extra_pool.mounted_stems) if extra_pool is not None else 0,
                        "extra_mounted_toks": int(extra_pool.total_toks) if extra_pool is not None else 0,
                    },
                    "members": [r["summary"] for r in member_records],
                    "total_wall_s": round(time.perf_counter() - t_wall0, 2),
                    "total_clock_s": round(float(clock.total()), 3),
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done_all] K={len(member_records)} total_clock={float(clock.total()):.2f}s "
                    f"total_wall={time.perf_counter()-t_wall0:.1f}s cal={cal_info}",
                    flush=True,
                )
            except Exception as e:
                traceback.print_exc()
                final_save_ok = [False, repr(e)]
        if use_ddp and dist.is_initialized():
            dist.broadcast_object_list(final_save_ok, src=0)
        if not final_save_ok[0]:
            raise RuntimeError(f"rank-0 final save failed: {final_save_ok[1]}")
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_streamer is not None:
            extra_streamer.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        _cleanup_retok_dir(extra_tmp_dir, rank)


def main():
    _run_main()


if __name__ == "__main__":
    main()
