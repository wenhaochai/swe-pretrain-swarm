"""Pure 1-Pass Inkling 2 Mini Depth-x-Width K=2 (`Deep-24L x 1024D` + `Wide-18L x 1280D`, `loop_num_passes=1`)
+ `SublayerScale(2.0, 0.5)` + `indep_head` + `<eos>`-isolated `Smear` + Untied `BoundaryLexMixV` + `DualSurface`
+ 5 Group D SM90 Triton Kernels (`inkling_split_band_attn`, `inkling_static_sconv`, `inkling_sconv`, `inkling_attnres`, `split_checkpoint_block`)
+ Runtime-Adaptive 9-Subset `OpenHandsBashNorm` + `res0_extra_rel=0.16` `/data/train/extra/` Streaming + Pure In-Domain Cooldown
+ Split-Half OOS Multi-Geometry SWA / Power-EMA (`fit_doc_ids`) + Calibrated Pure-Static Hybrid Mixture (`val_doc_ids`).
"""
import os

# Compliance Fix #5 + RECENT_FAILURES N2 (nanotb/394): Hard-override per-PID/per-rank /tmp JIT + TMPDIR
# BEFORE `import tempfile, torch` so Inductor cpp_builder never hits fuse-overlayfs EPERM on header_CxxBuild.
import tempfile as _tempfile_early
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
try:
    for _sub in ("", "tmp", "triton", "inductor", "torch_ext"):
        os.makedirs(os.path.join(_jit_root, _sub) if _sub else _jit_root, mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_jit_root}/tmp"
    _tempfile_early.tempdir = f"{_jit_root}/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
except OSError:
    os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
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
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import extra_streamer as ES
import model as M
import optim_zero1 as OZ
import eval_utils as EU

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
    ap.add_argument("--lr_mult", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,2048,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2688)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    # Inkling 2 Mini trunk topology & verified architectural stack (`15:10 UTC` owner directive: 100% pure Inkling)
    ap.add_argument("--m0_arch", type=str, default="inkling2_mini")
    ap.add_argument("--m0_loop_passes", type=int, default=1)
    ap.add_argument("--m0_loop_start", type=int, default=3)
    ap.add_argument("--m0_loop_end", type=int, default=15)
    ap.add_argument("--m0_attn_res_block", type=int, default=3)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_out_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_out_scale_init", type=float, default=0.5)
    ap.add_argument("--mlp_down_radius_scale", type=float, default=0.40824829)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--lexmix_mode", type=str, default="none")
    ap.add_argument("--ve_mode", type=str, default="none")
    # exp16 Group B + NextTransformer extensions (zero-overhead fixed RepoSqrt ArgsOnly-LSE0 head_bias + Canonical-Surface Hydra depth memory)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_alpha", type=float, default=1.0)
    ap.add_argument("--head_bias_repo_sqrt", type=int, default=1)
    ap.add_argument("--hydra_mem", type=int, default=1)
    ap.add_argument("--hydra_buckets", type=int, default=32749)
    ap.add_argument("--hydra_dim", type=int, default=32)
    ap.add_argument("--hydra_ngrams", type=str, default="2,3")
    ap.add_argument("--hydra_canon", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--use_q_sconv", type=int, default=0)
    ap.add_argument("--use_fourier_fa3", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--ckpt_above_nloc_18l", type=int, default=32768)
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
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_mlp_x0", type=int, default=1)
    ap.add_argument("--mlp_x0_init", type=float, default=0.1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (pure fraction, zero split-fitted constants)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--argdense_mode", type=str, default="prop", choices=["off", "bestk", "prop"])
    ap.add_argument("--argdense_alpha", type=float, default=0.02)
    ap.add_argument("--argdense_power", type=float, default=2.0)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--argdense_block", type=int, default=256)
    ap.add_argument("--extra_prop_bins", type=int, default=1)
    ap.add_argument("--exact_part_tile", type=int, default=0)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--fix_sampler_inversion", type=int, default=1)
    ap.add_argument("--extra_admit_thinkwrap", type=int, default=1)
    ap.add_argument("--meta_timeout_s", type=float, default=280.0)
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
    # Multi-Epoch Regularization + Pure-Static SWA / Power-EMA + Shared-Tok Ensemble
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.005)
    # Group B DualSurface + RowEq-AdamH + CtxHomoConj + Unbiased-MTP (sr-26/exp04 #1 pure-static 0.15143)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    ap.add_argument("--fball_final_scale", type=float, default=0.90)
    ap.add_argument("--swa_k", type=int, default=16)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--swa_start", type=float, default=0.85)
    ap.add_argument("--swa_geom", type=str, default="auto", choices=["auto", "chord", "sphere", "sph07", "sph05", "rowgeo"])
    ap.add_argument("--completep_depth_scale", type=int, default=1)
    ap.add_argument("--holdout_docs", type=int, default=48)
    ap.add_argument("--post_reserve_s", type=float, default=150.0)
    # Group B (Data Efficiency — pure static, zero scoring cost, bit-identical control when disabled)
    ap.add_argument("--subdedup", type=int, default=0)
    ap.add_argument("--subdedup_c0", type=float, default=2.0)
    ap.add_argument("--subdedup_gamma", type=float, default=0.75)
    ap.add_argument("--subdedup_gamma_in", type=float, default=0.75)
    ap.add_argument("--subdedup_hard_tf", type=int, default=500)
    ap.add_argument("--subdedup_hard", type=int, default=0)
    ap.add_argument("--subdedup_renorm", type=int, default=0)
    ap.add_argument("--subdedup_min_toks", type=int, default=4)
    ap.add_argument("--subdedup_cms_bits", type=int, default=24)
    ap.add_argument("--subdedup_start_frac", type=float, default=0.45)
    ap.add_argument("--rare_head_floor", type=float, default=0.0)
    ap.add_argument("--rare_head_p0", type=float, default=4e-5)
    ap.add_argument("--rare_head_beta", type=float, default=0.5)
    ap.add_argument("--causal_match_weight", type=int, default=0)
    ap.add_argument("--cm_w_lo", type=float, default=1.30)
    ap.add_argument("--cm_w_hi", type=float, default=0.85)
    ap.add_argument("--cm_anneal_start", type=float, default=0.85)
    # Annealed reverse-KL ConfPenalty-CE + H100-verified 0%-overhead Z-Loss & NEFTune (disabled at <=1 primary epoch per DEAD_ENDS §1.4)
    ap.add_argument("--conf_pen_beta", type=float, default=0.0)
    ap.add_argument("--conf_pen_anneal_start", type=float, default=0.70)
    ap.add_argument("--conf_pen_anneal_end", type=float, default=0.85)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0)
    ap.add_argument("--neftune_eta", type=float, default=0.0)
    ap.add_argument("--neftune_anneal_start", type=float, default=0.65)
    ap.add_argument("--neftune_anneal_end", type=float, default=0.80)
    # Copy-safe context-only input blanking (Xie et al. 2017; preserves cat>=5 incl. copy_src & specials)
    ap.add_argument("--ctx_blank_p", type=float, default=0.0)
    ap.add_argument("--ctx_blank_anneal_start", type=float, default=0.70)
    ap.add_argument("--ctx_blank_anneal_end", type=float, default=0.85)
    ap.add_argument("--train_repo_frac", type=float, default=1.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    ap.add_argument("--cal_id_inv_tau", type=int, default=1)
    ap.add_argument("--cal_id_prior_n", type=float, default=64.0)
    ap.add_argument("--cal_id_rcap", type=float, default=8.0)
    # Zero-idle runtime-auto-curated `/data/train/extra/` streaming + pure in-domain WSD cooldown annealing (`p_extra -> 0.00` by `0.76`/`0.82`)
    ap.add_argument("--extra_data", type=int, default=1)
    ap.add_argument("--extra_sources", type=str, default="auto")
    ap.add_argument("--extra_p_max", type=float, default=0.42)
    ap.add_argument("--extra_epoch_gate", type=int, default=0)
    ap.add_argument("--extra_epoch_lo", type=float, default=1.0)
    ap.add_argument("--extra_epoch_hi", type=float, default=2.2)
    ap.add_argument("--extra_res0_rel", type=float, default=0.16)
    ap.add_argument("--extra_anneal_start", type=float, default=0.56)
    ap.add_argument("--extra_anneal_end", type=float, default=0.76)
    ap.add_argument("--m1_extra_anneal_start", type=float, default=0.62)
    ap.add_argument("--m1_extra_anneal_end", type=float, default=0.82)
    ap.add_argument("--m1_pema_start", type=float, default=0.83)
    ap.add_argument("--extra_ramp_shards", type=int, default=8)
    ap.add_argument("--extra_max_toks_b", type=float, default=5.0)
    ap.add_argument("--extra_shard_toks_m", type=float, default=16.0)
    # Lossless train-only macro tokens: 0=off, 1=system_bodies (sr-53), 2=+frequent bracketed scaffold specials
    ap.add_argument("--macro_tok", type=int, default=2)
    ap.add_argument("--mem_gap_probe", type=int, default=1)
    ap.add_argument("--ensemble", type=int, default=2)
    ap.add_argument("--m1_arch", type=str, default="inkling2_mini")
    ap.add_argument("--m1_layers", type=int, default=12)
    ap.add_argument("--m1_hidden", type=int, default=1280)
    ap.add_argument("--m1_mlp_dim", type=int, default=3840)
    ap.add_argument("--m1_heads", type=int, default=20)
    ap.add_argument("--m1_kv_heads", type=int, default=5)
    ap.add_argument("--m1_head_dim", type=int, default=64)
    ap.add_argument("--m1_loop_passes", type=int, default=1)
    ap.add_argument("--m1_loop_start", type=int, default=0)
    ap.add_argument("--m1_loop_end", type=int, default=12)
    ap.add_argument("--m1_attn_res_block", type=int, default=6)
    ap.add_argument("--m1_window_schedule", type=str, default="1024,2048,4096,2048,8192,-1")
    ap.add_argument("--m1_seed_delta", type=int, default=1337)
    ap.add_argument("--m1_frac", type=float, default=0.50)
    ap.add_argument("--m1_lr_mult", type=float, default=0.0)
    ap.add_argument("--target_train_wall", type=float, default=8250.0)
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

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(16777216)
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
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 2048:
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

_RE_SUB10_SLUG_DELIM = re.compile(r"/(?:workspace|testbed|repo|app)/([A-Za-z0-9_.\-+]{3,128})(?=[/\s\"'`),;:\]}])")
_SUB10_FAST_CTX = None


def _extract_exact_sub10_repo_key(s: str) -> str:
    """Delimiter-guarded exact `<owner>_<repo>` extractor (lower-cased; avoids slice-boundary truncation)."""
    for m in _RE_SUB10_SLUG_DELIM.finditer(s):
        slug = m.group(1)
        if "__" in slug:
            parts = slug.split("__")
            if len(parts) >= 2 and parts[0] and parts[1]:
                return f"{parts[0]}_{parts[1]}".lower()
    return ""


def _sub10_fast_worker(bounds):
    i0, i1 = bounds
    toks, offs, dec = _SUB10_FAST_CTX
    out = []
    for i in range(i0, i1):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        s, _, _ = dec.decode_body(toks, slo, min(shi, slo + 2200))
        rk = _extract_exact_sub10_repo_key(s) if s else ""
        if (not rk) and (shi - slo > 2000):
            s2, _, _ = dec.decode_body(toks, slo + 2000, min(shi, slo + 6144))
            rk = _extract_exact_sub10_repo_key(s2) if s2 else ""
        if (not rk) and (shi - slo > 6000):
            s3, _, _ = dec.decode_body(toks, slo + 6000, min(shi, slo + 16384))
            rk = _extract_exact_sub10_repo_key(s3) if s3 else ""
        if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
            out.append((i, rk))
    return out


def _fast_sub10_prefilter(src_toks, src_offs: np.ndarray, src_dec):
    """~1.0s exact Rule-4 sub10 prefilter on random-access tokens.bin (verified 3709/3709, sym_diff=0 vs sessions.jsonl.gz)."""
    import multiprocessing as _mp
    global _SUB10_FAST_CTX
    n = len(src_offs)
    if n <= 0:
        return [], []
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_w = min(32, max(1, n_cpu - 2), max(1, n // 128))
    _SUB10_FAST_CTX = (src_toks, src_offs, src_dec)
    try:
        if n_w <= 1:
            pairs = _sub10_fast_worker((0, n))
        else:
            bounds = np.linspace(0, n, n_w + 1, dtype=np.int64)
            tasks = [(int(bounds[k]), int(bounds[k + 1])) for k in range(n_w)]
            pool = _mp.get_context("fork").Pool(processes=n_w)
            try:
                parts = pool.map(_sub10_fast_worker, tasks)
            finally:
                pool.close()
                pool.join()
            pairs = [p for part in parts for p in part]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    finally:
        _SUB10_FAST_CTX = None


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
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts)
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
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        # Group-D native PyArrow gather table (sr-54 PackedBytes; 4.18x faster bit-exact decode)
        self._pa_tbl = None
        try:
            from itertools import accumulate
            import pyarrow as pa
            import pyarrow.compute as pc

            _offs = np.fromiter(accumulate(map(len, pb), initial=0), dtype=np.int64)
            _raw_blob = b"".join(pb)
            self._pa_offs_keep = _offs
            self._pa_blob_keep = _raw_blob
            self._pa_tbl = pa.Array.from_buffers(
                pa.large_binary(),
                len(pb),
                [None, pa.py_buffer(_offs), pa.py_buffer(_raw_blob)],
            )
            self._pa = pa
            self._pc = pc
        except Exception:
            self._pa_tbl = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._pa_tbl is not None:
            pa = self._pa
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
            values = self._pc.take(self._pa_tbl, keys, boundscheck=True)
            _, boffs, data = values.buffers()
            end = int(np.frombuffer(boffs, dtype=np.int64, count=len(idx) + 1)[-1])
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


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
    macro_tok: int = 2,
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

    # Train-only lossless macro discovery:
    #   macro_tok >= 1: recurring exact system prompt bodies (sr-53/system-body-token@d0609844)
    #   macro_tok >= 2: recurring non-argument bracketed scaffold status lines/prefixes (0 hits in <tool_args>)
    bodies = []
    scaf_macros = []
    scan_idxs = cand_idxs[:min(128, len(cand_idxs))]
    if int(macro_tok) >= 1 and src_dec.eot_id is not None and scan_idxs:
        sys_counts = collections.Counter()
        for idx in scan_idxs:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
        bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    if int(macro_tok) >= 2 and len(scan_idxs) >= 16:
        pat_br = re.compile(r"\[[^\n\[\]]{20,80}\]")
        pat_pr = re.compile(r"\[[A-Za-z][A-Za-z0-9 _-]{12,50}: ")
        br_occ, br_docs = collections.Counter(), collections.Counter()
        pr_occ, pr_docs = collections.Counter(), collections.Counter()
        tc_arg_spans = []
        n_scan = len(scan_idxs)
        for idx in scan_idxs:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            s_full, _, _ = src_dec.decode_body(src_toks, lo, hi)
            e0 = s_full.find("<|eot_id|>")
            rest = s_full[e0 + len("<|eot_id|>"):] if e0 >= 0 else s_full
            non_tc_parts = []
            pos_tc = 0
            while True:
                a_tc = rest.find("<tool_call>", pos_tc)
                if a_tc < 0:
                    non_tc_parts.append(rest[pos_tc:])
                    break
                non_tc_parts.append(rest[pos_tc:a_tc])
                b_tc = rest.find("</tool_call>", a_tc + 11)
                if b_tc < 0:
                    tc_arg_spans.append(rest[a_tc:])
                    break
                tc_arg_spans.append(rest[a_tc:b_tc + 12])
                pos_tc = b_tc + 12
            clean = "".join(non_tc_parts)
            seen_b, seen_p = set(), set()
            for m in pat_br.finditer(clean):
                st = m.group(0)
                if not any(ch in st for ch in '<>"{}') and all(sp not in st for sp in specials):
                    br_occ[st] += 1
                    if st not in seen_b:
                        seen_b.add(st)
                        br_docs[st] += 1
            for m in pat_pr.finditer(clean):
                st = m.group(0)
                if not any(ch in st for ch in '<>"{}') and all(sp not in st for sp in specials):
                    pr_occ[st] += 1
                    if st not in seen_p:
                        seen_p.add(st)
                        pr_docs[st] += 1
        min_docs = max(6, int(0.40 * n_scan))
        min_occ = max(32, int(1.15 * n_scan))
        cands_br = [
            st for st, occ in sorted(br_occ.items(), key=lambda kv: -kv[1] * len(kv[0]))
            if br_docs[st] >= min_docs and occ >= min_occ
        ][:6]
        cands_pr = [
            st for st, occ in sorted(pr_occ.items(), key=lambda kv: -kv[1] * len(kv[0]))
            if pr_docs[st] >= min_docs and occ >= min_occ and not any(st in b for b in cands_br)
        ][:2]
        tc_joined = "\n".join(tc_arg_spans)
        for st in cands_br + cands_pr:
            if st not in special_set and st not in tc_joined:
                specials.append(st)
                special_set.add(st)
                scaf_macros.append(st)

    chunks = []
    for s in texts:
        sc = s
        for b_sys in bodies:
            if b_sys in sc:
                sc = sc.replace(b_sys, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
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

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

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

    verify_texts = list(texts[:min(8, len(texts))])
    if bodies:
        verify_texts.append("<|begin_of_text|>" + M.SYSTEM_HEADER + bodies[0] + "<|eot_id|>\nuser")
        verify_texts.append(M.SYSTEM_HEADER + bodies[0] + "<|eot_id|>\nuser")
    for s in verify_texts:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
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
        _src_tot_toks = int(np.sum(src_offs[:, 1] - src_offs[:, 0])) if n_total else 0
        est_u16_bytes = int(_src_tot_toks * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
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
    _enc_np = getattr(getattr(ctok, "_enc", None), "encode_to_numpy", None)

    def _encode_one_parts(text: str):
        if _enc_np is not None:
            try:
                prefix, rest = ctok._split_system(text)
                return prefix, _enc_np(rest, allowed_special="all")
            except UnicodeEncodeError:
                pass
        return (), ctok.encode(text)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, int(threads_per_rank))) as _enc_pool, open(shard_path, "wb") as f_sh:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = list(_enc_pool.map(_encode_one_parts, texts))
            parts = []
            for (prefix, tail), (hb, he) in zip(enc_list, flags):
                n_p = len(prefix)
                n_t = len(tail)
                n_i = n_p + n_t + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if n_p:
                    arr[pos:pos + n_p] = prefix
                    pos += n_p
                if n_t:
                    arr[pos:pos + n_t] = tail
                    pos += n_t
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
# Integrates Group D `sr-56/atomic-role-tagger` (`AtomicThinkMixin`, 1.47x faster CPU role tagging, bitwise identical).
from atomic_tagger import AtomicThinkMixin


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
            bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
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
            counts += np.bincount(cats_mmap[slo:shi] & 0x0F, minlength=9)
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


# ---------------------- Group B: Zero-RAM Upper-Nibble Metadata (`B-SubDedup`, `B-RareHead`, `B-CausalMatch`)
_DEDUP_W_LEVELS = np.array(
    [1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.42, 0.35, 0.28, 0.22, 0.17, 0.13, 0.10, 0.075, 0.05, 0.0],
    dtype=np.float32,
)


def _hash_doc_lines_vec(d_toks: np.ndarray, canon_lut: np.ndarray, has_nl: np.ndarray, is_gutter: np.ndarray,
                        h0_tbl: np.ndarray, h1_tbl: np.ndarray, min_toks: int):
    """Fully vectorized O(n) gutter-stripped directed-bigram line hasher (zero Python token/line loops)."""
    n = len(d_toks)
    if n < min_toks:
        return None
    c_toks = canon_lut[d_toks].astype(np.int64, copy=False)
    nls = np.flatnonzero(has_nl[d_toks])
    starts = np.empty(len(nls) + 1, dtype=np.int64)
    ends = np.empty(len(nls) + 1, dtype=np.int64)
    starts[0] = 0
    if len(nls) > 0:
        starts[1:] = nls + 1
        ends[:-1] = nls + 1
    ends[-1] = n
    # Drop trailing empty line if doc ended on newline
    if starts[-1] >= n:
        starts = starts[:-1]
        ends = ends[:-1]
    if len(starts) == 0:
        return None
    # Strip up to 4 leading line-number gutter tokens (e.g. "  ", "42", "|", " ")
    s2 = starts.copy()
    for _ in range(4):
        idx_c = np.minimum(s2, n - 1)
        ok = (s2 < ends) & is_gutter[d_toks[idx_c]]
        if not bool(ok.any()):
            break
        s2 += ok
    # Strip trailing newline+next-indent token from line body before hashing (so identical lines match
    # regardless of next-line indentation, e.g. b'\n  ' vs b'\n   '!), while keeping full [starts, ends) span!
    e_body = ends - has_nl[d_toks[ends - 1]].astype(np.int64)
    line_lens = e_body - s2
    valid = line_lens >= min_toks
    if not bool(valid.any()):
        return starts, ends, valid, np.zeros(0, dtype=np.uint64)

    # Vectorized directed-bigram cumsum hash over canon_ids
    with np.errstate(over="ignore"):
        edges = (h0_tbl[c_toks[:-1]] * np.uint64(0x9E3779B97F4A7C15)) ^ h1_tbl[c_toks[1:]]
        pref = np.empty(n + 1, dtype=np.uint64)
        pref[0] = np.uint64(0)
        if n > 1:
            np.cumsum(edges, out=pref[1:n])
            pref[n] = pref[n - 1]
        else:
            pref[1] = np.uint64(0)
        vs2 = s2[valid]
        ve = e_body[valid]
        vlen = line_lens[valid].astype(np.uint64)
        h = (pref[ve - 1] - pref[vs2]) ^ h0_tbl[c_toks[vs2]] ^ (
            h1_tbl[c_toks[ve - 1]] * np.uint64(0xBF58476D1CE4E5B9)
        ) ^ (vlen * np.uint64(0x94D049BB133111EB))
        # SplitMix64 finalizer
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
    return starts, ends, valid, h


def _causal_prefix_match_buckets_doc(d_toks: np.ndarray, arg_pos: np.ndarray, canon_lut: np.ndarray) -> np.ndarray:
    """Strictly-causal prefix canonical match depth bucket in {0..4} for each target index `arg_pos`.

    Uses ONLY `canon_ids[0 .. arg_pos - 1]` (NEVER `d_toks[arg_pos]`), guaranteeing zero target bias.
    Uses a 2-slot exact-key-verified O(N) reverse-assignment hash table (0% false positives, 99.3% exact).
      0: L_match < 2, 1: 2..3, 2: 4..5, 3: 6..7, 4: >= 8.
    """
    m = len(arg_pos)
    out = np.zeros(m, dtype=np.uint8)
    n = len(d_toks)
    if m == 0 or n < 3:
        return out
    cids = canon_lut[d_toks].astype(np.uint64, copy=False)
    active_e = np.arange(m, dtype=np.int64)
    t_bits = min(18, max(12, int(math.ceil(math.log2(max(16, 4 * n))))))
    t_size = 1 << t_bits
    t_shift = np.uint64(64 - t_bits)
    C1 = np.uint64(0x9E3779B97F4A7C15)
    C2 = np.uint64(0xBF58476D1CE4E5B9)
    tab1 = np.empty(t_size, dtype=np.int32)
    tab2 = np.empty(t_size, dtype=np.int32)
    pos_all = np.arange(n, dtype=np.int32)
    with np.errstate(over="ignore"):
        g2 = (cids[:-1] << np.uint64(16)) | cids[1:]
        g4 = ((g2[:-2] << np.uint64(32)) | g2[2:]) if n >= 4 else None
        for k, bval in ((2, 1), (4, 2), (6, 3), (8, 4)):
            if n <= k or len(active_e) == 0:
                break
            ap_sub = arg_pos[active_e]
            elig = ap_sub >= k
            if not bool(elig.any()):
                break
            active_e = active_e[elig]
            j_arg = arg_pos[active_e] - k  # start of k-gram ending at prefix token (arg_pos - 1)
            max_j = int(j_arg.max())
            if max_j <= 0:
                break
            L_g = n - k + 1
            if k == 2:
                gh = g2
            elif k == 4:
                gh = g4
            elif k == 6:
                gh = (g4[:-2] * C1) ^ (g2[4:] * C2)
            else:
                gh = (g4[:-4] * C1) ^ (g4[4:] * C2)
            h1 = ((gh[:max_j] * C1) >> t_shift).astype(np.intp)
            h2 = ((gh[:max_j] * C2) >> t_shift).astype(np.intp)
            tab1.fill(n)
            tab2.fill(n)
            rev_p = pos_all[max_j - 1 :: -1]
            tab1[h1[::-1]] = rev_p
            tab2[h2[::-1]] = rev_p
            q_k = gh[j_arg]
            qh1 = ((q_k * C1) >> t_shift).astype(np.intp)
            qh2 = ((q_k * C2) >> t_shift).astype(np.intp)
            p1 = tab1[qh1]
            p2 = tab2[qh2]
            hit1 = (p1 < j_arg) & (gh[np.minimum(p1, L_g - 1)] == q_k)
            hit2 = (p2 < j_arg) & (gh[np.minimum(p2, L_g - 1)] == q_k)
            matched = hit1 | hit2
            if not bool(matched.any()):
                break
            active_e = active_e[matched]
            out[active_e] = bval
    return out


def apply_groupb_metadata_parallel(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    ctok: M.CopyTikTok,
    active_train_doc_ids,
    all_eval_doc_ids,
    retok_tmp_dir: str,
    args,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    repo_ids=None,
):
    """Compute train-only rare-in-args LUT, RepoSqrt head_bias histogram, SubDedup upper nibble, and CausalMatch upper nibble.

    Zero extra RAM/H2D traffic: packs `q_dedup in 0..15` into upper 4 bits of `merged_cats.u8` for context cats
    `{0,1,2,3,4,8}` and `b_match in 0..4` into upper 4 bits for `<tool_args>` cats `{6,7}` (100% disjoint!).
    Never peeks at `holdout_docs` / `val_doc_ids` for corpus frequency statistics (`f_args`, Count-Min sketch).
    """
    t0 = time.perf_counter()
    V = int(ctok.vocab_size)
    do_subdedup = bool(args.subdedup)
    do_rare = (float(args.rare_head_floor) > 0.0) or bool(args.mem_gap_probe) or bool(args.use_head_bias)
    do_cm_train = bool(args.causal_match_weight)
    do_cm_eval = bool(args.causal_match_weight) or bool(args.mem_gap_probe)

    if not (do_subdedup or do_rare or do_cm_eval):
        z_i = np.zeros(V, dtype=np.int64)
        return cats_mmap, z_i, z_i.astype(np.float64), np.ones(5, dtype=np.int64), {"enabled": False, "s": 0.0}

    pb = ctok.pb
    canon_lut = tagger.canon_lut
    has_nl = np.array([b"\n" in b for b in pb], dtype=bool)
    is_gutter = np.array(
        [len(b) > 0 and all(c in b"0123456789 \t|:" for c in b) for b in pb],
        dtype=bool,
    )
    rng_h = np.random.default_rng(13371337)
    h0_tbl = rng_h.integers(1, np.uint64(0xFFFFFFFFFFFFFFFF), size=V, dtype=np.uint64)
    h1_tbl = rng_h.integers(1, np.uint64(0xFFFFFFFFFFFFFFFF), size=V, dtype=np.uint64)

    active_train_arr = np.asarray(active_train_doc_ids, dtype=np.int64)
    my_train_docs = active_train_arr[rank::world]
    n_thr = min(4, max(1, (os.cpu_count() or 4) // max(1, world)))

    # RepoSqrt doc weights: weight each repo's <tool_args> token counts by 1/sqrt(repo_toks) so giant repos
    # cannot skew the ArgsOnly-LSE0 head_bias prior (verified 2/2 in #c5a6ffd, #df04771, #b16ad5b & nanotb/386).
    use_repo_sqrt_hb = bool(getattr(args, "head_bias_repo_sqrt", 1)) and (repo_ids is not None) and do_rare
    doc_rs_w = None
    if use_repo_sqrt_hb and len(active_train_arr) > 0:
        r_ids_arr = np.asarray(repo_ids, dtype=np.int64)
        active_r = r_ids_arr[active_train_arr]
        active_lens = np.maximum(1, (offs[active_train_arr, 1] - offs[active_train_arr, 0])).astype(np.float64)
        valid_r = active_r >= 0
        if bool(valid_r.any()):
            n_repos_max = int(active_r[valid_r].max()) + 1
            repo_tok_sum = np.bincount(active_r[valid_r], weights=active_lens[valid_r], minlength=n_repos_max)
            doc_rs_w = np.ones(len(offs), dtype=np.float64)
            doc_rs_w[active_train_arr[valid_r]] = 1.0 / np.sqrt(np.maximum(1.0, repo_tok_sum[active_r[valid_r]]))

    # Pass 1: train-only `f_args[V]` + RepoSqrt `f_args_rs[V]` + optional 2-row Count-Min sketch of context line hashes.
    # Parallelized across `n_thr` threads per rank; caches `(starts, ends, valid_l, hv)` so Pass 2 avoids
    # re-hashing every training session (~400 MB/rank on 2.07B tokens, freed immediately after Pass 2).
    cms_bits = max(16, min(25, int(args.subdedup_cms_bits)))
    cms_size = 1 << cms_bits
    cms_mask = np.uint64(cms_size - 1)
    min_toks = max(2, int(args.subdedup_min_toks))

    def _pass1_chunk(doc_chunk):
        loc_args = []
        loc_args_w = []
        loc_hvs = []
        loc_cache = {}
        for d_i in doc_chunk:
            d_i_int = int(d_i)
            slo, shi = int(offs[d_i_int, 0]), int(offs[d_i_int, 1])
            if shi - slo < 4:
                continue
            d_toks = toks[slo:shi]
            if do_rare:
                d_cats = cats_mmap[slo:shi] & 0x0F
                am = (d_cats == 6) | (d_cats == 7)
                if bool(am.any()):
                    t_am = d_toks[am]
                    loc_args.append(t_am)
                    if doc_rs_w is not None:
                        loc_args_w.append(np.full(len(t_am), float(doc_rs_w[d_i_int]), dtype=np.float64))
            if do_subdedup:
                lh = _hash_doc_lines_vec(d_toks, canon_lut, has_nl, is_gutter, h0_tbl, h1_tbl, min_toks)
                if lh is not None and len(lh[3]) > 0:
                    starts, ends, valid_l, hv = lh
                    loc_cache[d_i_int] = (starts.astype(np.int32), ends.astype(np.int32), valid_l, hv)
                    loc_hvs.append(hv)
        if loc_args:
            cat_args = np.concatenate(loc_args)
            f_loc = np.bincount(cat_args, minlength=V).astype(np.int64)
            if doc_rs_w is not None and loc_args_w:
                f_rs_loc = np.bincount(cat_args, weights=np.concatenate(loc_args_w), minlength=V).astype(np.float64)
            else:
                f_rs_loc = f_loc.astype(np.float64)
        else:
            f_loc = np.zeros(V, dtype=np.int64)
            f_rs_loc = np.zeros(V, dtype=np.float64)
        hv_loc = np.concatenate(loc_hvs) if loc_hvs else np.zeros(0, dtype=np.uint64)
        return f_loc, f_rs_loc, hv_loc, loc_cache

    f_args = np.zeros(V, dtype=np.int64)
    f_args_rs = np.zeros(V, dtype=np.float64)
    cached_lh = {}
    hv_parts = []
    if n_thr > 1 and len(my_train_docs) >= 16:
        p1_chunks = [my_train_docs[t::n_thr] for t in range(n_thr)]
        with ThreadPoolExecutor(max_workers=n_thr) as ex:
            for fl, frl, hvl, cl in ex.map(_pass1_chunk, p1_chunks):
                f_args += fl
                f_args_rs += frl
                if len(hvl) > 0:
                    hv_parts.append(hvl)
                if cl:
                    cached_lh.update(cl)
    else:
        fl, frl, hvl, cl = _pass1_chunk(my_train_docs)
        f_args += fl
        f_args_rs += frl
        if len(hvl) > 0:
            hv_parts.append(hvl)
        cached_lh = cl

    if do_subdedup:
        if hv_parts:
            hcat = np.concatenate(hv_parts) if len(hv_parts) > 1 else hv_parts[0]
            cms0 = np.bincount((hcat & cms_mask).astype(np.intp), minlength=cms_size).astype(np.int32)
            cms1 = np.bincount(((hcat >> np.uint64(cms_bits)) & cms_mask).astype(np.intp), minlength=cms_size).astype(np.int32)
            del hcat
        else:
            cms0 = np.zeros(cms_size, dtype=np.int32)
            cms1 = np.zeros(cms_size, dtype=np.int32)
        del hv_parts
    else:
        cms0 = None
        cms1 = None

    if use_ddp and world > 1:
        fa_t = torch.from_numpy(f_args).to(device=device)
        dist.all_reduce(fa_t, op=dist.ReduceOp.SUM)
        f_args = fa_t.cpu().numpy()
        frs_t = torch.from_numpy(f_args_rs).to(device=device)
        dist.all_reduce(frs_t, op=dist.ReduceOp.SUM)
        f_args_rs = frs_t.cpu().numpy()
        if do_subdedup:
            chunk_n = 1 << 22  # 16 MB per chunk for fast, low-HBM NVLink all-reduce
            for arr in (cms0, cms1):
                for lo_c in range(0, cms_size, chunk_n):
                    hi_c = min(cms_size, lo_c + chunk_n)
                    buf = torch.from_numpy(arr[lo_c:hi_c]).to(device=device)
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    arr[lo_c:hi_c] = buf.cpu().numpy()

    if doc_rs_w is not None and float(f_args_rs.sum()) > 0.0 and float(f_args.sum()) > 0.0:
        f_args_hb = f_args_rs * (float(f_args.sum()) / float(f_args_rs.sum()))
    else:
        f_args_hb = f_args.astype(np.float64)

    # Pass 2: write upper 4 bits into `merged_cats.u8` in parallel across disjoint rank doc slices
    need_write = do_subdedup or do_cm_eval
    cm_counts = np.zeros(5, dtype=np.int64)
    dedup_ctx_toks = 0
    dedup_boiler_toks = 0
    dedup_w_sum = 0.0

    if need_write:
        cats_path = os.path.join(retok_tmp_dir, "merged_cats.u8")
        total_toks = int(len(toks))
        if use_ddp:
            dist.barrier()
        cats_rw = np.memmap(cats_path, dtype=np.uint8, mode="r+", shape=(total_toks,))

        n_tr_docs = max(1, len(active_train_arr))
        hard_tf_eff = max(12, int(round(float(args.subdedup_hard_tf) * (n_tr_docs / 48000.0))))
        c0 = float(args.subdedup_c0)
        gamma = float(args.subdedup_gamma)
        gamma_in = float(args.subdedup_gamma_in)
        active_set = set(int(x) for x in active_train_arr.tolist())
        eval_set = set(int(x) for x in all_eval_doc_ids)
        # Keep each rank's train slice aligned with Pass 1 so `cached_lh` hits 100% of train docs!
        eval_only_docs = sorted(eval_set - active_set)
        if do_subdedup or do_cm_train:
            my_work_docs = [int(x) for x in my_train_docs.tolist()] + eval_only_docs[rank::world]
        else:
            my_work_docs = sorted(eval_set)[rank::world]

        # Precompute ascending levels for fast np.searchsorted quantization onto `_DEDUP_W_LEVELS[:15]`
        levels_asc = _DEDUP_W_LEVELS[:15][::-1]  # ascending 0.05 .. 1.0
        use_hard_boiler = bool(args.subdedup_hard)

        def _pass2_chunk(doc_chunk):
            loc_ctx = 0
            loc_boil = 0
            loc_wsum = 0.0
            loc_cm = np.zeros(5, dtype=np.int64)
            for d_i in doc_chunk:
                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                n = shi - slo
                if n < 4:
                    continue
                d_cats = np.asarray(cats_rw[slo:shi], dtype=np.uint8) & 0x0F
                hi_nib = np.zeros(n, dtype=np.uint8)

                is_tr = d_i in active_set
                if do_subdedup and is_tr:
                    lh = cached_lh.get(d_i)
                    if lh is not None:
                        starts, ends, valid_l, hv = lh
                        m = len(hv)
                        tf = np.minimum(
                            cms0[(hv & cms_mask).astype(np.intp)],
                            cms1[((hv >> np.uint64(cms_bits)) & cms_mask).astype(np.intp)],
                        ).astype(np.float32)
                        order = np.argsort(hv, kind="stable")
                        sh = hv[order]
                        idx_arr = np.arange(m, dtype=np.int32)
                        is_new = np.empty(m, dtype=bool)
                        is_new[0] = True
                        if m > 1:
                            is_new[1:] = sh[1:] != sh[:-1]
                        grp_start = np.maximum.accumulate(np.where(is_new, idx_arr, 0))
                        within_k = np.empty(m, dtype=np.float32)
                        within_k[order] = (idx_arr - grp_start + 1).astype(np.float32)

                        w_cross = np.minimum(1.0, (c0 / np.maximum(1.0, tf)) ** gamma)
                        w_in = within_k ** (-gamma_in)
                        w_val = w_cross * w_in

                        idx_asc = np.searchsorted(levels_asc, w_val)
                        idx_asc = np.clip(idx_asc, 0, 14)
                        q_valid = (14 - idx_asc).astype(np.uint8)
                        if use_hard_boiler:
                            q_valid[tf >= float(hard_tf_eff)] = 15

                        line_q = np.zeros(len(starts), dtype=np.uint8)
                        line_q[valid_l] = q_valid
                        tok_q = np.repeat(line_q, ends - starts)
                        ctx_m = (d_cats <= 4)
                        hi_nib[ctx_m] = tok_q[ctx_m]
                        if bool(ctx_m.any()):
                            q_sub = tok_q[ctx_m]
                            loc_ctx += int(q_sub.size)
                            loc_boil += int((q_sub == 15).sum())
                            loc_wsum += float(_DEDUP_W_LEVELS[q_sub].sum())

                if (do_cm_train and is_tr) or (do_cm_eval and (d_i in eval_set)):
                    arg_pos = np.flatnonzero((d_cats == 6) | (d_cats == 7))
                    if len(arg_pos) > 0:
                        d_toks = np.asarray(toks[slo:shi], dtype=np.int64)
                        bm = _causal_prefix_match_buckets_doc(d_toks, arg_pos, canon_lut)
                        hi_nib[arg_pos] = bm
                        if is_tr:
                            loc_cm += np.bincount(bm, minlength=5)

                cats_rw[slo:shi] = d_cats | (hi_nib << np.uint8(4))
            return loc_ctx, loc_boil, loc_wsum, loc_cm

        if n_thr > 1 and len(my_work_docs) >= 16:
            chunks = [my_work_docs[t::n_thr] for t in range(n_thr)]
            with ThreadPoolExecutor(max_workers=n_thr) as ex:
                for lc, lb, lw, lcm in ex.map(_pass2_chunk, chunks):
                    dedup_ctx_toks += lc
                    dedup_boiler_toks += lb
                    dedup_w_sum += lw
                    cm_counts += lcm
        else:
            lc, lb, lw, lcm = _pass2_chunk(my_work_docs)
            dedup_ctx_toks += lc
            dedup_boiler_toks += lb
            dedup_w_sum += lw
            cm_counts += lcm

        del cached_lh
        cats_rw.flush()
        del cats_rw
        if use_ddp:
            dist.barrier()
        cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))

    if use_ddp and world > 1:
        st_t = torch.tensor(
            [float(dedup_ctx_toks), float(dedup_boiler_toks), float(dedup_w_sum)],
            dtype=torch.float64, device=device,
        )
        dist.all_reduce(st_t, op=dist.ReduceOp.SUM)
        dedup_ctx_toks, dedup_boiler_toks, dedup_w_sum = int(st_t[0].item()), int(st_t[1].item()), float(st_t[2].item())
        cm_t = torch.from_numpy(cm_counts).to(device=device)
        dist.all_reduce(cm_t, op=dist.ReduceOp.SUM)
        cm_counts = cm_t.cpu().numpy()

    p_args = f_args.astype(np.float64) / max(1.0, float(f_args.sum()))
    rare_vocab_n = int((p_args < float(args.rare_head_p0)).sum())
    stats = {
        "enabled": True,
        "s": round(time.perf_counter() - t0, 2),
        "subdedup": bool(do_subdedup),
        "rare_head_floor": float(args.rare_head_floor),
        "causal_match_weight": bool(args.causal_match_weight),
        "n_train_args_toks": int(f_args.sum()),
        "head_bias_repo_sqrt": bool(doc_rs_w is not None),
        "rare_vocab_toks": rare_vocab_n,
        "dedup_ctx_toks": int(dedup_ctx_toks),
        "dedup_boiler_frac": round(dedup_boiler_toks / max(1, dedup_ctx_toks), 4) if do_subdedup else 0.0,
        "dedup_mean_w": round(dedup_w_sum / max(1, dedup_ctx_toks), 4) if do_subdedup else 1.0,
        "cm_bucket_counts": [int(x) for x in cm_counts.tolist()],
    }
    return cats_mmap, f_args, f_args_hb, cm_counts, stats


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
    """Picks up to `k_holdout` strictly repo-disjoint sessions (1 per small repo, rc==1 first then rc<=2..8) from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    rng = np.random.default_rng((seed, 271828))
    picked = []
    picked_repos = set()

    if meta is not None:
        res_arr, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        by_repo = collections.defaultdict(list)
        for i in range(n):
            if repos[i] and min_l <= lens[i] <= max_l:
                by_repo[repos[i]].append(i)
        # Prefer rc==1 first, then rc<=2, rc<=4, rc<=8 (1 doc per repo; siblings excluded from training plan!)
        for max_rc in (1, 2, 4, 8):
            if len(picked) >= k_holdout:
                break
            cands_r = sorted(r for r, docs in by_repo.items() if rc[r] <= max_rc and r not in picked_repos)
            if not cands_r:
                continue
            rng.shuffle(cands_r)
            for r in cands_r:
                docs = by_repo[r]
                res1_docs = [d for d in docs if int(res_arr[d]) == 1]
                pool = res1_docs if res1_docs else docs
                picked.append(int(pool[int(rng.integers(0, len(pool)))]))
                picked_repos.add(r)
                if len(picked) >= k_holdout:
                    break

    if len(picked) < k_holdout:
        picked_set = set(picked)
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in picked_set]
        rng.shuffle(extra)
        need = k_holdout - len(picked)
        picked.extend(int(x) for x in extra[:need])
    if len(picked) < k_holdout:
        picked_set = set(picked)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in picked_set]
        rng.shuffle(extra2)
        need = k_holdout - len(picked)
        picked.extend(int(x) for x in extra2[:need])
    if not picked:
        return []
    return sorted(int(x) for x in picked[:k_holdout])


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
    fix_sampler_inversion: bool = True,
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

    if fix_sampler_inversion:
        # Preserve res0_rel / dup_rel suppression on res0-only repos (avoids /mean_q cancellation)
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

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int, force_one_per_repo: bool = False):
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
                rem = grp[1:]
            else:
                rem = grp
            u0 = float(rng.random())
            if len(rem) > 0:
                r_idxs = np.asarray(rem, dtype=np.int64)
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


def build_arg_block_prefix(cats_mmap: np.ndarray, block: int = 256) -> np.ndarray:
    """Single-pass vectorized O(N) block-level prefix sum of scored `<tool_args>` tokens (`cat in {6,7}`)."""
    blk = max(1, int(block))
    n = int(len(cats_mmap))
    nb = (n + blk - 1) // blk
    b_counts = np.zeros(nb, dtype=np.int32)
    chunk_blks = 16384  # 16384 * 256 = 4M uint8 bytes (~4 MiB scratch)
    for b0 in range(0, nb, chunk_blks):
        b1 = min(nb, b0 + chunk_blks)
        t0 = b0 * blk
        t1 = min(n, b1 * blk)
        sl = np.asarray(cats_mmap[t0:t1], dtype=np.uint8) & 0x0F
        is_a = (sl == 6) | (sl == 7)
        need = (b1 - b0) * blk
        if len(is_a) < need:
            buf = np.zeros(need, dtype=np.uint8)
            buf[: len(is_a)] = is_a
            b_counts[b0:b1] = buf.reshape(b1 - b0, blk).sum(axis=1, dtype=np.int32)
        else:
            b_counts[b0:b1] = is_a.reshape(b1 - b0, blk).sum(axis=1, dtype=np.int32)
    pf = np.zeros(nb + 1, dtype=np.int32)
    np.cumsum(b_counts, out=pf[1:])
    return pf


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    exact_part_tile: bool = False,
    arg_block_prefix: np.ndarray = None,
    arg_block_size: int = 256,
    argdense_k: int = 1,
    argdense_mode: str = "bestk",
    argdense_alpha: float = 0.02,
    argdense_power: float = 2.0,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (with O(W) exact proportional arg-dense `prop` or O(1) `bestk` sampling) or Exact-Partition Tiling."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    full_bins = []
    short_segs = []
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
            if argdense_mode == "prop" and arg_block_prefix is not None and n_win > 1:
                # Exact proportional arg-dense window sampling p(w) ~ n_args(w) + alpha * mean(n_args)
                # with deterministic Golden-Ratio QMC per-epoch phase (identical across all DDP ranks).
                blk_sz = max(1, int(arg_block_size))
                pf_max = len(arg_block_prefix) - 1
                cnts = []
                tot_c = 0
                for wi in range(n_win):
                    if wi == 0:
                        glo, ghi, sf_i = slo, slo + T, 0
                    elif wi == n_win - 1:
                        glo, ghi, sf_i = shi - T, shi, warm
                    else:
                        glo = slo + wi * S
                        ghi, sf_i = glo + T, warm
                    b0 = min(pf_max, max(0, (glo + sf_i) // blk_sz))
                    b1 = min(pf_max, max(b0, (ghi + blk_sz - 1) // blk_sz))
                    c_i = int(arg_block_prefix[b1] - arg_block_prefix[b0])
                    cnts.append(c_i)
                    tot_c += c_i
                u_int = ((hv * 2654435761 + int(epoch) * 1327217885) & 0x7FFFFFFF)
                if tot_c <= 0:
                    w = u_int % n_win
                else:
                    pw = float(argdense_power)
                    if abs(pw - 1.0) > 1e-6:
                        wts_c = [float(c_i) ** pw for c_i in cnts]
                        mean_c = sum(wts_c) / float(n_win)
                        floor_w = float(argdense_alpha) * mean_c
                        tot_w = sum(wts_c) + float(n_win) * floor_w
                        u_target = (u_int / 2147483648.0) * tot_w
                        acc = 0.0
                        w = n_win - 1
                        for wi, w_i in enumerate(wts_c):
                            acc += w_i + floor_w
                            if acc >= u_target:
                                w = wi
                                break
                    else:
                        mean_c = tot_c / float(n_win)
                        floor_w = float(argdense_alpha) * mean_c
                        tot_w = float(tot_c) + float(n_win) * floor_w
                        u_target = (u_int / 2147483648.0) * tot_w
                        acc = 0.0
                        w = n_win - 1
                        for wi, c_i in enumerate(cnts):
                            acc += float(c_i) + floor_w
                            if acc >= u_target:
                                w = wi
                                break
            elif argdense_mode == "bestk" and int(argdense_k) > 1 and arg_block_prefix is not None and n_win > 1:
                k_eff = min(int(argdense_k), n_win)
                blk_sz = max(1, int(arg_block_size))
                pf_max = len(arg_block_prefix) - 1
                best_w = -1
                best_cnt = -1
                for j in range(k_eff):
                    wj = ((hv * 2654435761 + (int(epoch) * k_eff + j) * 1013904223) & 0x7FFFFFFF) % n_win
                    if wj == 0:
                        glo, ghi, sf_j = slo, slo + T, 0
                    elif wj == n_win - 1:
                        glo, ghi, sf_j = shi - T, shi, warm
                    else:
                        glo = slo + wj * S
                        ghi, sf_j = glo + T, warm
                    b0 = min(pf_max, max(0, (glo + sf_j) // blk_sz))
                    b1 = min(pf_max, max(b0, (ghi + blk_sz - 1) // blk_sz))
                    cnt = int(arg_block_prefix[b1] - arg_block_prefix[b0])
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_w = wj
                w = best_w
            else:
                w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        elif exact_part_tile:
            # Exact-partition tiling with stride = T - warm and deterministic Golden-phase per-epoch boundary jitter
            # (0 gaps, 0 duplicates, >= warm left context, uniform ~1x coverage across short and >T sessions).
            full_bins.append([(s_idx, slo, slo + T, 0)])
            prev = T
            stride = max(1, T - warm)
            if int(epoch) > 0 and stride >= 4:
                hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
                j_span = max(1, min(S // 2, stride // 2))
                j = ((hv * 2654435761 + int(epoch) * 1013904223) & 0x7FFFFFFF) % j_span
                lo = max(1, T - warm - j)
            else:
                lo = max(1, T - warm)
            while prev < n:
                hi = lo + T
                if hi >= n:
                    lo_f = max(0, n - T)
                    sf = max(0, prev - lo_f)
                    full_bins.append([(s_idx, slo + lo_f, slo + n, sf)])
                    break
                sf = max(0, prev - lo)
                full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                prev = hi
                lo = prev - warm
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
    exact_part_tile: bool = False,
    arg_block_prefix: np.ndarray = None,
    arg_block_size: int = 256,
    argdense_k: int = 1,
    argdense_mode: str = "bestk",
    argdense_alpha: float = 0.02,
    argdense_power: float = 2.0,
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
                exact_part_tile=exact_part_tile,
                arg_block_prefix=arg_block_prefix,
                arg_block_size=arg_block_size,
                argdense_k=argdense_k,
                argdense_mode=argdense_mode,
                argdense_alpha=argdense_alpha,
                argdense_power=argdense_power,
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
                        exact_part_tile=exact_part_tile,
                        arg_block_prefix=arg_block_prefix,
                        arg_block_size=arg_block_size,
                        argdense_k=argdense_k,
                        argdense_mode=argdense_mode,
                        argdense_alpha=argdense_alpha,
                        argdense_power=argdense_power,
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
    canon_lut: np.ndarray | None = None,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap`, with window-scoped `cat=7 -> cat=6`
    antecedent-consistent re-tagging on continuation segments (`sf > 0`; preserves upper 4-bit `q_dedup` nibble).
    """
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
            if sf > 0 and canon_lut is not None and L >= 2:
                seg_cats = cats[pos:pos + L]
                copy_rel = np.flatnonzero((seg_cats[sf:] & 0x0F) == 7) + sf
                copy_rel = copy_rel[copy_rel >= 1]
                if len(copy_rel) > 0:
                    c_ids = canon_lut[ids[pos:pos + L]]
                    bg = (c_ids[:-1] << 24) | c_ids[1:]
                    i_c = copy_rel - 1
                    uniq_k, inv_c = np.unique(bg[i_c], return_inverse=True)
                    U = len(uniq_k)
                    idx_w = np.searchsorted(uniq_k, bg)
                    hit_w = (idx_w < U) & (uniq_k[np.minimum(idx_w, U - 1)] == bg)
                    q_w = np.flatnonzero(hit_w)
                    first_q = np.full(U, L + 1, dtype=np.int64)
                    if len(q_w) > 0:
                        np.minimum.at(first_q, idx_w[q_w], q_w)
                    no_ant = first_q[inv_c] >= i_c
                    if no_ant.any():
                        retag = copy_rel[no_ant]
                        seg_cats[retag] = (seg_cats[retag] & 0xF0) | 6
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
        extra_dir: str = "",
        extra_ctx_warmup: int = 8192,
        init_n_extra: int = 0,
        init_p_extra: float = 0.0,
        canon_lut: np.ndarray | None = None,
        extra_prop_bins: bool = True,
        extra_argdense_alpha: float = 0.02,
        extra_argdense_power: float = 2.0,
        extra_argdense_block: int = 256,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.canon_lut = canon_lut
        self.T, self.B = int(T), int(B)
        self.rank = int(rank)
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

        self._extra_dir = str(extra_dir or "")
        self._extra_lock = threading.Lock()
        self._target_n_extra = int(init_n_extra)
        self._p_extra = float(init_p_extra)
        self._extra_wins = 0
        self._prim_wins = 0
        _ex_blk = max(1, int(extra_argdense_block))
        _ex_alpha = float(extra_argdense_alpha)
        _ex_pow = float(extra_argdense_power)
        self._extra_client = (
            ES.ExtraShardClient(
                self._extra_dir,
                self.T,
                min(int(extra_ctx_warmup), self.T // 4),
                self.data_seed,
                self.rank,
                (
                    lambda o, t_sh, cw, pf, cyc: build_eval_aligned_bins(
                        o, t_sh, None, one_win_per_sess=True, ctx_warmup=cw, epoch=cyc,
                        arg_block_prefix=pf, arg_block_size=_ex_blk,
                        argdense_mode="prop", argdense_alpha=_ex_alpha, argdense_power=_ex_pow,
                    )
                )
                if bool(extra_prop_bins)
                else (
                    lambda o, t_sh, cw: build_eval_aligned_bins(
                        o, t_sh, None, one_win_per_sess=False, ctx_warmup=cw, epoch=0
                    )
                ),
                build_pf_fn=(lambda c: build_arg_block_prefix(c, block=_ex_blk)) if bool(extra_prop_bins) else None,
            )
            if self._extra_dir
            else None
        )
        self._mix_rng = np.random.default_rng((self.data_seed + 9187, self.rank, self.T))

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
            self._thr.join(timeout=2.0)
            self._thr = None

    def set_extra_state(self, n_ready: int, p_extra: float):
        with self._extra_lock:
            self._target_n_extra = max(self._target_n_extra, int(n_ready))
            self._p_extra = max(0.0, min(1.0, float(p_extra)))

    def extra_counts(self):
        with self._extra_lock:
            return int(self._prim_wins), int(self._extra_wins)

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
        sub = 0
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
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

                if self._extra_client is not None:
                    with self._extra_lock:
                        t_n_ex = self._target_n_extra
                        p_ex = self._p_extra
                    self._extra_client.sync_to(t_n_ex)
                else:
                    p_ex = 0.0

                n_prim_step = 0
                n_extra_step = 0
                for j in range(self.bl):
                    use_ex = (
                        self._extra_client is not None
                        and p_ex > 0.0
                        and bool(self._extra_client.shards)
                        and float(self._mix_rng.random()) < p_ex
                    )
                    if use_ex:
                        ex_pick = self._extra_client.sample_window()
                    else:
                        ex_pick = None

                    if ex_pick is not None:
                        ex_toks, ex_cats, ex_segs = ex_pick
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            ex_toks, ex_cats, ex_segs, T, self.bos_id, self.eos_id, canon_lut=self.canon_lut
                        )
                        n_extra_step += 1
                    else:
                        self._load_epoch(ep)
                        if pos >= self.n_ep_steps:
                            ep += 1
                            pos = 0
                            sub = 0
                            self._load_epoch(ep)
                        b_idx = int(self._perm[pos * self.B + self.lo + sub])
                        sub += 1
                        if sub >= self.bl:
                            sub = 0
                            pos += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id, canon_lut=self.canon_lut
                        )
                        n_prim_step += 1
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                if n_prim_step or n_extra_step:
                    with self._extra_lock:
                        self._prim_wins += n_prim_step
                        self._extra_wins += n_extra_step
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




# --------------------- Clock-Fraction WSD Schedule + Training-Only MTP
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
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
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
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)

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


def wsd_fball_scale(t_frac: float, wsd_decay: float, min_lr_frac: float, final_scale: float) -> float:
    """Exact closed-form WSD LR-integral Frobenius-ball contraction schedule (`@sr-34 #3393412#3`, `@sr-40 #8b49e46`):
    `fball_scale(p) = final_scale ** (F(p) / F(1.0))` where `F(p) = int_0^p wsd(u) du` for linear WSD.
    Returns `1.0` (exact Hyperball control) when `final_scale >= 1.0` or `<= 0.0`.
    """
    fs = float(final_scale)
    if fs <= 0.0 or fs >= 1.0 - 1e-7:
        return 1.0
    p = max(0.0, min(1.0, float(t_frac)))
    d = max(1e-6, min(1.0, float(wsd_decay)))
    s = max(0.0, 1.0 - d)
    m = max(0.0, min(1.0, float(min_lr_frac)))
    f_tot = s + 0.5 * d * (1.0 + m)
    if p <= s:
        f_p = p
    else:
        dp = p - s
        f_p = s + dp - 0.5 * (1.0 - m) * (dp * dp) / d
    return float(fs ** (f_p / max(1e-9, f_tot)))



def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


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
    extra_streamer = None
    extra_dir = ""
    loader = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        # Optional Rule-4 `[B][15m-sub10]` proxy: filter strictly to `sha1(repo_key).hexdigest().endswith("0")`
        # BEFORE BPE fit, retokenization, pretagging, and SubDedup (zero leakage from non-sub10 repos!).
        # Uses ~1.0s random-access `tokens.bin` delimiter-guarded prefilter (verified 3,709/3,709 sym_diff=0)
        # while keeping `meta_scanner` overlapped in background for exact `resolved` labels!
        raw_meta_pre = None
        meta_s_pre = 0.0
        meta_err_pre = ""
        sub10_orig_idx = None
        sub10_fast_repos = None
        if bool(args.sub10_proxy):
            sub10_bcast = [None]
            if rank == 0:
                smoke_sub10 = 0 < args.max_steps <= 16
                t_s10 = time.perf_counter()
                fast_idx, fast_repos = _fast_sub10_prefilter(src_toks, src_offs, src_dec)
                dt_s10 = time.perf_counter() - t_s10
                if fast_idx:
                    sub10_idx = fast_idx
                    sub10_orig_idx = np.asarray(sub10_idx, dtype=np.int64)
                    sub10_fast_repos = fast_repos
                    n_s10_repos = len(set(fast_repos))
                    n_s10_toks = int(np.sum(src_offs[sub10_orig_idx, 1] - src_offs[sub10_orig_idx, 0]))
                    print(
                        f"[sub10] fast prefilter {len(src_offs)} -> {len(sub10_idx)} docs "
                        f"({n_s10_repos} repos, {n_s10_toks/1e6:.2f}M src toks) "
                        f"in {dt_s10:.2f}s (overlapped with async metadata scan)",
                        flush=True,
                    )
                else:
                    raw_meta_full, meta_s_pre, meta_err_pre = meta_scanner.join()
                    meta_scanner = None
                    if raw_meta_full is None:
                        if smoke_sub10:
                            sub10_idx = list(range(len(src_offs)))
                            print(f"[sub10] smoke fallback (no metadata): keeping all {len(src_offs)} docs", flush=True)
                        else:
                            raise RuntimeError(f"--sub10_proxy 1 requires metadata scan, but failed: {meta_err_pre}")
                    else:
                        res_full, repos_full, insts_full = raw_meta_full
                        sub10_idx = [
                            i for i, rk in enumerate(repos_full)
                            if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                        ]
                        if not sub10_idx:
                            if smoke_sub10:
                                sub10_idx = list(range(len(src_offs)))
                                raw_meta_pre = raw_meta_full
                                print(f"[sub10] smoke fallback (0 matching sha1..0 repos): keeping all {len(src_offs)} docs", flush=True)
                            else:
                                raise RuntimeError("--sub10_proxy 1 matched 0 sessions with sha1(repo_key) ending in '0'")
                        else:
                            idx_np_s10 = np.asarray(sub10_idx, dtype=np.int64)
                            raw_meta_pre = (
                                res_full[idx_np_s10],
                                [repos_full[i] for i in sub10_idx],
                                [insts_full[i] for i in sub10_idx],
                            )
                            n_s10_repos = len({repos_full[i] for i in sub10_idx})
                            n_s10_res1 = int((res_full[idx_np_s10] == 1).sum())
                            n_s10_toks = int(np.sum(src_offs[idx_np_s10, 1] - src_offs[idx_np_s10, 0]))
                            print(
                                f"[sub10] filtered {len(src_offs)} -> {len(sub10_idx)} docs "
                                f"({n_s10_repos} repos, {n_s10_res1} res1, {n_s10_toks/1e6:.2f}M src toks) "
                                f"in {meta_s_pre:.1f}s (sha1(repo_key) endswith '0')",
                                flush=True,
                            )
                sub10_bcast[0] = sub10_idx
            if use_ddp:
                dist.broadcast_object_list(sub10_bcast, src=0)
            src_offs = src_offs[np.asarray(sub10_bcast[0], dtype=np.int64)]

        pre_hold_src = set()

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `4200 x 4K` + `10% <tool_call>`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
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
                macro_tok=args.macro_tok,
            )
            ctok.save(tok_out_tmp)
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Within-Repo PPS (pure fraction) + Unseen Holdout Split
        if rank == 0:
            if meta_scanner is not None:
                raw_meta, meta_s, meta_err = meta_scanner.join()
                if sub10_orig_idx is not None:
                    if raw_meta is not None:
                        res_f, repos_f, insts_f = raw_meta
                        raw_meta = (
                            res_f[sub10_orig_idx],
                            [repos_f[int(i)] for i in sub10_orig_idx],
                            [insts_f[int(i)] for i in sub10_orig_idx],
                        )
                        n_res1_s10 = int((raw_meta[0] == 1).sum())
                        print(f"[sub10] overlapped metadata joined in {meta_s:.1f}s: {n_res1_s10}/{len(sub10_orig_idx)} res1", flush=True)
                    elif sub10_fast_repos is not None:
                        raw_meta = (
                            np.full(len(sub10_orig_idx), -1, dtype=np.int8),
                            sub10_fast_repos,
                            [""] * len(sub10_orig_idx),
                        )
                        print(f"[sub10] metadata fallback ({meta_err}); using exact fast_sub10 repos", flush=True)
            else:
                raw_meta, meta_s, meta_err = raw_meta_pre, meta_s_pre, meta_err_pre
            if raw_meta is not None and len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_meta
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            else:
                meta = raw_meta
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                toks, offs, tagger, args.stratify_shards, args.seed + 1000
            )
            smoke_mode = 0 < args.max_steps <= 16
            need_holdout = bool(
                args.swa_k > 0
                or args.ensemble > 1
                or args.mem_gap_probe
            )
            if need_holdout:
                k_hold = int(args.holdout_docs)
                if bool(args.sub10_proxy) and not smoke_mode:
                    k_hold = min(k_hold, 24)
                if smoke_mode:
                    k_hold = min(10, max(4, len(offs) // 12))
            else:
                k_hold = 0
            holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
            holdout_set = set(holdout_docs)
            # Optional DataDecide multi-epoch proxy: restrict training to a deterministic fraction of non-holdout repos
            # while keeping `holdout_docs` / `val_doc_ids` 100% identical across `train_repo_frac` settings!
            exclude_for_plan = set(holdout_set)
            if meta is not None and holdout_docs:
                _, repos_m_h, _ = meta
                rc_h = collections.Counter(r for r in repos_m_h if r)
                h_repos = {repos_m_h[i] for i in holdout_docs if repos_m_h[i]}
                max_extra_sib = max(128, len(offs) // 20)
                sib_added = 0
                for i in range(len(offs)):
                    if i not in exclude_for_plan and repos_m_h[i] in h_repos and rc_h[repos_m_h[i]] <= 8:
                        if sib_added < max_extra_sib:
                            exclude_for_plan.add(i)
                            sib_added += 1
                tr_repos_chk = {repos_m_h[i] for i in range(len(offs)) if i not in exclude_for_plan and repos_m_h[i]}
                n_ov = len(h_repos & tr_repos_chk)
                print(
                    f"[holdout] docs={len(holdout_docs)} repos={len(h_repos)} excl_sib={sib_added} overlap_repos={n_ov}",
                    flush=True,
                )
            if 0.0 < float(args.train_repo_frac) < 0.9999:
                rng_rf = np.random.default_rng((args.seed, 424242))
                if meta is not None:
                    _, repos_m, _ = meta
                    tr_repos = sorted({repos_m[i] for i in range(len(offs)) if i not in holdout_set and repos_m[i]})
                    if len(tr_repos) >= 4:
                        rng_rf.shuffle(tr_repos)
                        k_keep = max(2, int(round(len(tr_repos) * float(args.train_repo_frac))))
                        keep_r = set(tr_repos[:k_keep])
                        for i in range(len(offs)):
                            if i not in holdout_set and repos_m[i] and repos_m[i] not in keep_r:
                                exclude_for_plan.add(i)
                    else:
                        tr_all = [i for i in range(len(offs)) if i not in holdout_set]
                        rng_rf.shuffle(tr_all)
                        k_keep = max(4, int(round(len(tr_all) * float(args.train_repo_frac))))
                        for i in tr_all[k_keep:]:
                            exclude_for_plan.add(i)
                else:
                    tr_all = [i for i in range(len(offs)) if i not in holdout_set]
                    rng_rf.shuffle(tr_all)
                    k_keep = max(4, int(round(len(tr_all) * float(args.train_repo_frac))))
                    for i in tr_all[k_keep:]:
                        exclude_for_plan.add(i)
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta, prompt_hashes, exclude_for_plan,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess) and not bool(args.exact_part_tile),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
                fix_sampler_inversion=bool(args.fix_sampler_inversion),
            )
            sel_stats["train_repo_frac"] = float(args.train_repo_frac)
            # Split holdout_docs into strictly disjoint Split A fit_doc_ids (50%, for SWA/PEMA candidate selection)
            # and Split B val_doc_ids (50%, for OOS standalone AB + ensemble calibration) when ensemble >= 2.
            need_fit_split = bool(args.ensemble > 1)
            if need_fit_split and len(holdout_docs) >= 2:
                rng_h = np.random.default_rng((args.seed, 99123))
                h_shuf = list(holdout_docs)
                rng_h.shuffle(h_shuf)
                n_val = max(1, min(32, int(round(len(h_shuf) * 0.6))))
                if len(h_shuf) >= 4:
                    n_val = max(2, min(len(h_shuf) - 1, n_val))
                val_doc_ids = sorted(int(x) for x in h_shuf[:n_val])
                fit_doc_ids = sorted(int(x) for x in h_shuf[n_val:])
                if not fit_doc_ids:
                    fit_doc_ids = list(val_doc_ids)
            else:
                val_doc_ids = sorted(int(x) for x in holdout_docs)
                fit_doc_ids = list(val_doc_ids)
            train_doc_ids = [i for i in range(len(offs)) if i not in exclude_for_plan]
            # Pick deterministic matched seen-train probe docs (preferring resolved=1 with active p_inc > 0)
            active_tr_cands = [i for i in train_doc_ids if p_inc[i] > 0.0]
            if meta is not None and active_tr_cands:
                res_m = meta[0]
                res1_cands = [i for i in active_tr_cands if int(res_m[i]) == 1]
                if len(res1_cands) >= 16:
                    active_tr_cands = res1_cands
            rng_tp = np.random.default_rng((args.seed, 77331))
            tr_shuf = list(active_tr_cands)
            rng_tp.shuffle(tr_shuf)
            train_probe_pool = sorted(int(x) for x in tr_shuf[:48])
            # Prepare shared `/dev/shm` extra shard directory, holdout repo blocklist, RNPM primary-repo sets, and DSIR discovery on Rank 0
            extra_dir = ""
            h_repos_list = []
            prim_all_repos_list = []
            prim_solved_repos_list = []
            extra_discovered = None
            if bool(args.extra_data) and float(args.extra_p_max) > 0.0:
                try:
                    extra_root = os.path.join(train_dir, "extra")
                    if os.path.isdir(extra_root):
                        h_repos_norm = set()
                        p_all_norm = set()
                        p_solved_norm = set()
                        if meta is not None:
                            res_m_ex, repos_m_ex, _ = meta
                            for hi in holdout_docs:
                                rk = ES.norm_repo_key(repos_m_ex[hi])
                                if rk:
                                    h_repos_norm.add(rk)
                            for di in train_doc_ids:
                                rk = ES.norm_repo_key(repos_m_ex[di])
                                if rk and rk not in h_repos_norm:
                                    p_all_norm.add(rk)
                                    if int(res_m_ex[di]) == 1:
                                        p_solved_norm.add(rk)
                        h_repos_list = sorted(h_repos_norm)
                        prim_all_repos_list = sorted(p_all_norm)
                        prim_solved_repos_list = sorted(p_solved_norm)
                        max_toks_ex = 12_000_000 if smoke_mode else int(round(float(args.extra_max_toks_b) * 1e9))
                        extra_dir = ES.create_extra_dir(max_toks_ex, retok_tmp_dir or args.out)
                        if not ES.parse_extra_sources(str(args.extra_sources)):
                            t_dsir0 = time.perf_counter()
                            # Uniform full-corpus primary reference sample across train_doc_ids (zero holdout overlap;
                            # prevents language-ordered sessions.jsonl.gz head bias toward Python-only subsets).
                            prim_dsir_texts = []
                            _n_tr_dsir = len(train_doc_ids)
                            if _n_tr_dsir > 0:
                                _k_dsir = min(96, _n_tr_dsir)
                                for _p in np.linspace(0, _n_tr_dsir - 1, _k_dsir, dtype=np.int64):
                                    _di = int(train_doc_ids[int(_p)])
                                    _orig_di = int(doc_indices[_di]) if len(doc_indices) == len(offs) else _di
                                    if 0 <= _orig_di < len(src_offs):
                                        _slo, _shi = int(src_offs[_orig_di, 0]), int(src_offs[_orig_di, 1])
                                        _txt, _, _ = src_dec.decode_body(src_toks, _slo, min(_shi, _slo + 16384))
                                        if _txt:
                                            prim_dsir_texts.append(_txt)
                            dsir_avail, dsir_tw, dsir_diag = ES.discover_extra_sources_dsir(
                                extra_root,
                                train_dir,
                                max_probe_docs=16,
                                probe_stride=2,
                                res0_extra_rel=float(args.extra_res0_rel),
                                admit_thinkwrap_same_harness=bool(args.extra_admit_thinkwrap),
                                primary_texts=prim_dsir_texts if prim_dsir_texts else None,
                            )
                            extra_discovered = (dsir_avail, sorted(dsir_tw))
                            print(
                                f"[extra] DSIR auto-discovery ({time.perf_counter() - t_dsir0:.2f}s, "
                                f"prim_ref={len(prim_dsir_texts)} uniform train docs): "
                                f"kept={dsir_avail} thinkwrap={sorted(dsir_tw)}",
                                flush=True,
                            )
                    else:
                        print(f"[extra] {extra_root} not found; continuing primary-only", flush=True)
                except BaseException:
                    traceback.print_exc()
                    extra_dir = ""
                    h_repos_list = []
                    prim_all_repos_list = []
                    prim_solved_repos_list = []
                    extra_discovered = None
            plan_pkg = (
                sess_hashes, shard_of, n_prompts, eff_shards,
                holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_pool,
                p_inc, repo_ids, sel_stats, meta_s, meta_err, extra_dir, h_repos_list,
                prim_all_repos_list, prim_solved_repos_list, extra_discovered,
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_pool,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, extra_dir, h_repos_list,
            prim_all_repos_list, prim_solved_repos_list, extra_discovered,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        smoke_mode = 0 < args.max_steps <= 16

        # Start Zero-Idle Lock-Free Multi-Rank ExtraShardStreamer across all ranks (zero GIL contention!)
        if extra_dir:
            try:
                extra_root = os.path.join(train_dir, "extra")
                extra_streamer = ES.ExtraShardStreamer(
                    extra_root=extra_root,
                    shard_dir=extra_dir,
                    ctok=ctok,
                    tagger=tagger,
                    holdout_repos_norm=h_repos_list,
                    sources_spec=str(args.extra_sources),
                    max_toks=12_000_000 if smoke_mode else int(round(float(args.extra_max_toks_b) * 1e9)),
                    shard_target_toks=500_000 if smoke_mode else int(round(float(args.extra_shard_toks_m) * 1e6)),
                    rank=rank,
                    world=world,
                    max_docs_per_source=16 if smoke_mode else 0,
                    res0_extra_rel=float(args.extra_res0_rel),
                    primary_all_repos_norm=prim_all_repos_list,
                    primary_solved_repos_norm=prim_solved_repos_list,
                    pre_discovered=extra_discovered,
                )
                extra_streamer.start()
                if rank == 0:
                    if smoke_mode:
                        t_w0 = time.perf_counter()
                        while ES.count_ready_shards(extra_dir) < 1 and (time.perf_counter() - t_w0) < 12.0:
                            time.sleep(0.1)
                    print(
                        f"[extra] started {world}-rank parallel ExtraShardStreamer -> {extra_dir} "
                        f"(sources={args.extra_sources}, res0_rel={args.extra_res0_rel}, max_toks_b={args.extra_max_toks_b}, "
                        f"shard_m={args.extra_shard_toks_m}, p_max={args.extra_p_max}, "
                        f"anneal=[{args.extra_anneal_start},{args.extra_anneal_end}], "
                        f"excl_holdout_repos={len(h_repos_list)})",
                        flush=True,
                    )
            except BaseException:
                traceback.print_exc()
                extra_streamer = None

        # 4b. Group B train-only frequency LUTs + upper-nibble SubDedup/CausalMatch packing (zero leakage from val!)
        cats_mmap, f_args_train, f_args_hb_train, cm_bucket_counts, groupb_stats = apply_groupb_metadata_parallel(
            toks, cats_mmap, offs, tagger, ctok,
            train_doc_ids, list(val_doc_ids) + list(train_probe_pool),
            retok_tmp_dir, args, device, rank, world, use_ddp,
            repo_ids=repo_ids,
        )
        if rank == 0 and groupb_stats.get("enabled"):
            print(f"[group_b] {groupb_stats}", flush=True)

        arg_block_prefix = None
        _need_arg_pf = (str(args.argdense_mode) == "prop") or (str(args.argdense_mode) == "bestk" and int(args.argdense_k) > 1)
        if _need_arg_pf and bool(args.one_win_per_sess) and not bool(args.exact_part_tile):
            t_abp = time.perf_counter()
            arg_block_prefix = build_arg_block_prefix(cats_mmap, block=int(args.argdense_block))
            if rank == 0:
                print(
                    f"[group_b] arg_block_prefix built ({time.perf_counter() - t_abp:.2f}s, "
                    f"mode={str(args.argdense_mode)}, alpha={float(args.argdense_alpha):.2f}, "
                    f"blk={int(args.argdense_block)}, k={int(args.argdense_k)}, "
                    f"arg_toks={int(arg_block_prefix[-1]):,})",
                    flush=True,
                )

        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777, force_one_per_repo=not bool(args.fix_sampler_inversion))
        # Effective primary corpus token mass (resolved-weighted, excluding holdout) for runtime epoch-gated +extra/ mixing
        _tr_mask_eff = np.ones(len(offs), dtype=bool)
        if holdout_set:
            for _hi in holdout_set:
                if 0 <= _hi < len(offs):
                    _tr_mask_eff[_hi] = False
        _doc_lens_eff = (offs[:, 1] - offs[:, 0]).astype(np.float64)
        if bool(args.one_win_per_sess):
            _doc_lens_eff = np.minimum(_doc_lens_eff, float(args.seq_len))
        prim_eff_toks = float(np.sum(_doc_lens_eff[_tr_mask_eff] * np.asarray(p_inc, dtype=np.float64)[_tr_mask_eff]))
        prim_eff_toks = max(1.0, prim_eff_toks)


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
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()
            M.compile_inkling_blocks()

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
        # Group B GPU LUTs (tiny: 64B + 128KB + 20B; zero step overhead when disabled!)
        dedup_levels_eff = _DEDUP_W_LEVELS.copy()
        if bool(args.subdedup) and bool(args.subdedup_renorm):
            _dm = max(0.05, float(groupb_stats.get("dedup_mean_w", 1.0)))
            dedup_levels_eff = dedup_levels_eff / _dm
        dedup_w_lut_gpu = torch.from_numpy(dedup_levels_eff).to(device=device, dtype=torch.float32)
        p_args_train = f_args_train.astype(np.float64) / max(1.0, float(f_args_train.sum()))
        is_rare_tok_np = p_args_train < float(args.rare_head_p0)
        is_rare_tok_gpu = torch.from_numpy(is_rare_tok_np).to(device=device, dtype=torch.bool)
        if float(args.rare_head_floor) > 0.0:
            rare_curve = np.clip(
                (float(args.rare_head_p0) / (p_args_train + 1e-12)) ** float(args.rare_head_beta),
                0.0, 1.0,
            )
            rare_floor_lut_gpu = torch.from_numpy(
                (float(args.rare_head_floor) * rare_curve).astype(np.float32)
            ).to(device=device)
        else:
            rare_floor_lut_gpu = None
        if bool(args.causal_match_weight):
            cm_raw = np.array(
                [
                    float(args.cm_w_lo),
                    0.5 * (float(args.cm_w_lo) + 1.0),
                    1.05,
                    0.95,
                    float(args.cm_w_hi),
                ],
                dtype=np.float64,
            )
            cm_tot = max(1.0, float(cm_bucket_counts.sum()))
            cm_mean = float(np.dot(cm_raw, cm_bucket_counts.astype(np.float64)) / cm_tot)
            cm_norm = (cm_raw / max(1e-6, cm_mean)).astype(np.float32)
            cm_w_lut_gpu = torch.from_numpy(cm_norm).to(device=device)
            if rank == 0:
                print(f"[group_b] cm_w_lut_norm={[round(float(x), 4) for x in cm_norm.tolist()]}", flush=True)
        else:
            cm_w_lut_gpu = None
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0],
            dtype=torch.float32, device=device,
        )
        if args.ctx_only_conj:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, False, False, True],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, True, True, True],
                dtype=torch.bool, device=device,
            )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        reserve_s = 0.0 if smoke_mode else float(args.post_reserve_s)
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            total_train_budget_s = min(
                max(30.0, raw_budget_s - reserve_s),
                max(30.0, float(args.target_train_wall) - wall_so_far - reserve_s),
            )
        else:
            total_train_budget_s = max(30.0, raw_budget_s - reserve_s)
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"reserve={reserve_s:.1f}s train_budget={total_train_budget_s:.1f}s "
                f"holdout=(fit={len(fit_doc_ids)},val={len(val_doc_ids)},train={len(train_doc_ids)}) "
                f"ensemble={args.ensemble}",
                flush=True,
            )

        # Build member specifications (`1` for single model, `2` for shared-tokenizer complementary-topology ensemble)
        n_ens = max(1, min(2, int(args.ensemble)))
        m0_win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        member_specs = [
            {
                "idx": 0,
                "arch": str(args.m0_arch),
                "layers": int(args.layers),
                "hidden": int(args.hidden),
                "mlp_dim": int(args.mlp_dim),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "head_dim": int(args.head_dim),
                "loop_num_passes": int(args.m0_loop_passes),
                "loop_start": int(args.m0_loop_start),
                "loop_end": int(args.m0_loop_end),
                "n_layers_per_attn_res_block": int(args.m0_attn_res_block),
                "window_schedule": m0_win_sched,
                "seed": int(args.seed),
                "lr_mult": float(args.lr_mult),
                "budget_s": total_train_budget_s * (1.0 - float(args.m1_frac)) if n_ens == 2 else total_train_budget_s,
                "max_steps": int(args.max_steps),
            }
        ]
        if n_ens == 2:
            m1_ws = [int(x.strip()) for x in args.m1_window_schedule.split(",") if x.strip()] if args.m1_window_schedule else m0_win_sched
            member_specs.append(
                {
                    "idx": 1,
                    "arch": str(args.m1_arch),
                    "layers": int(args.m1_layers),
                    "hidden": int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden),
                    "mlp_dim": int(args.m1_mlp_dim),
                    "heads": int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads),
                    "kv_heads": int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else int(args.kv_heads),
                    "head_dim": int(args.m1_head_dim) if int(args.m1_head_dim) > 0 else int(args.head_dim),
                    "loop_num_passes": int(args.m1_loop_passes),
                    "loop_start": int(args.m1_loop_start),
                    "loop_end": int(args.m1_loop_end),
                    "n_layers_per_attn_res_block": int(args.m1_attn_res_block),
                    "window_schedule": m1_ws,
                    "seed": int(args.seed) + int(args.m1_seed_delta),
                    "lr_mult": float(args.m1_lr_mult) if float(args.m1_lr_mult) > 0.0 else float(args.lr_mult),
                    "budget_s": total_train_budget_s * float(args.m1_frac),
                    "max_steps": int(args.max_steps),
                }
            )

        @torch.no_grad()
        def _eval_static_val_bpb(mdl, rope_cos, rope_sin, doc_ids_eval):
            if not doc_ids_eval:
                return 0.0
            pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
            T_w = int(mdl.c["seq_len"])
            stride = max(1, T_w // 2)
            local_docs = list(doc_ids_eval)[rank::world]
            is_ink = isinstance(mdl, M.Inkling2Mini)

            def _run_st(ids_1d):
                with torch.no_grad():
                    cu, max_len, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                    if is_ink:
                        h = mdl.hidden(ids_1d, cu, max(1, int(max_len)))
                    else:
                        cos = rope_cos.index_select(0, pos_ids)
                        sin = rope_sin.index_select(0, pos_ids)
                        lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                        sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                        h = mdl.hidden(ids_1d, cos, sin, dk, cu, max(1, int(ids_1d.numel())), log_pos=lp, sink_local=sloc)
                    W = mdl.get_lm_head_weight().to(h.dtype)
                    hb = getattr(mdl, "head_bias", None)
                    hb_f = hb.float() if (hb is not None and hb.numel() > 0) else None
                    out = torch.empty((int(ids_1d.numel()), W.shape[0]), dtype=torch.float32, device=device)
                    for i in range(0, int(ids_1d.numel()), 4096):
                        blk_o = (h[i : i + 4096] @ W.t()).float()
                        if hb_f is not None:
                            blk_o.add_(hb_f)
                        out[i : i + 4096] = blk_o
                    return out, h

            tot_nll, tot_b = 0.0, 0
            for d in local_docs:
                lo, hi = int(offs[d, 0]), int(offs[d, 1])
                nll, nb = EU._eval_doc_sliding(
                    _run_st, toks, cats_mmap, lo, hi, T_w, stride, pb_lens, device,
                    max_windows=1 if smoke_mode else 2,
                )
                tot_nll += nll
                tot_b += nb
            t_vec = torch.tensor([tot_nll, float(tot_b)], dtype=torch.float64, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
            b_all = float(t_vec[1].item())
            return float(t_vec[0].item()) / (b_all * math.log(2.0)) if b_all > 0 else 99.0

        @torch.no_grad()
        def _calibrate_and_fold_head_temp(mdl, rope_cos, rope_sin, doc_ids_eval):
            """Single-pass unseen-repo temperature calibration folded bit-exactly into untied lm_head.weight (Guo et al. 2017)."""
            taus = [
                0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03,
                1.04, 1.05, 1.06, 1.07, 1.08, 1.09, 1.10, 1.12, 1.14, 1.16,
                1.18, 1.20, 1.24, 1.28,
            ]
            idx_one = taus.index(1.00)
            if not doc_ids_eval:
                return {"enabled": False, "tau": 1.0, "bpb_before": 0.0, "bpb_after": 0.0, "gain": 0.0}
            pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
            T_w = int(mdl.c["seq_len"])
            stride = max(1, T_w // 2)
            local_docs = list(doc_ids_eval)[rank::world]
            max_w = 1 if smoke_mode else 2
            nll_grid = np.zeros(len(taus), dtype=np.float64)
            tot_bytes = 0.0
            W = mdl.get_lm_head_weight()
            hb = getattr(mdl, "head_bias", None)
            hb_f = hb.float() if (hb is not None and hb.numel() > 0) else None
            for d in local_docs:
                lo, hi = int(offs[d, 0]), int(offs[d, 1])
                n_w = 0
                for w_lo, w_hi, sc_start in EU._iter_doc_windows(lo, hi, T_w, stride):
                    if n_w >= max_w:
                        break
                    ids_1d = torch.from_numpy(np.asarray(toks[w_lo:w_hi], dtype=np.int64)).to(device)
                    cats_w = np.asarray(cats_mmap[w_lo:w_hi], dtype=np.uint8)
                    T = int(ids_1d.numel())
                    if T < 2:
                        continue
                    tgt_cats = cats_w[1:T] & 0x0F
                    mask_np = (tgt_cats == 6) | (tgt_cats == 7)
                    if sc_start > 0:
                        mask_np[: max(0, sc_start - 1)] = False
                    if bool(mask_np.any()):
                        cu, max_len, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                        if isinstance(mdl, M.Inkling2Mini):
                            h = mdl.hidden(ids_1d, cu, max(1, int(max_len)))
                        else:
                            cos = rope_cos.index_select(0, pos_ids)
                            sin = rope_sin.index_select(0, pos_ids)
                            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                            sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                            h = mdl.hidden(ids_1d, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sloc)
                        pos = torch.from_numpy(np.flatnonzero(mask_np)).to(device=device, dtype=torch.long)
                        tgt = ids_1d[pos + 1]
                        h_s = h.index_select(0, pos)
                        W_dt = W.to(h_s.dtype)
                        logits_s = torch.empty((int(pos.numel()), W_dt.shape[0]), dtype=torch.float32, device=device)
                        for i0 in range(0, int(pos.numel()), 4096):
                            blk_l = (h_s[i0 : i0 + 4096] @ W_dt.t()).float()
                            if hb_f is not None:
                                blk_l.add_(hb_f)
                            logits_s[i0 : i0 + 4096] = blk_l
                        tot_bytes += float(pb_lens[tgt.detach().cpu().numpy()].sum())
                        for ti, tau in enumerate(taus):
                            nll_grid[ti] += float(
                                F.cross_entropy(logits_s * (1.0 / tau), tgt, reduction="sum").item()
                            )
                    n_w += 1
            vec = torch.zeros(len(taus) + 1, dtype=torch.float64, device=device)
            vec[: len(taus)] = torch.from_numpy(nll_grid).to(device)
            vec[len(taus)] = tot_bytes
            if use_ddp and world > 1:
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            b_all = float(vec[len(taus)].item())
            if b_all <= 0.0:
                return {"enabled": False, "tau": 1.0, "bpb_before": 0.0, "bpb_after": 0.0, "gain": 0.0}
            bpbs = (vec[: len(taus)].cpu().numpy()) / (b_all * math.log(2.0))
            bpb_1 = float(bpbs[idx_one])
            best_i = int(np.argmin(bpbs))
            tau_best = float(taus[best_i])
            bpb_best = float(bpbs[best_i])
            gain = bpb_1 - bpb_best
            apply_tau = (gain > 0.00015) and (abs(tau_best - 1.0) >= 0.005)
            if apply_tau:
                if rank == 0:
                    try:
                        w_f32 = mdl.lm_head.weight.data.float().mul_(1.0 / tau_best)
                        mdl.lm_head.weight.data.copy_(w_f32.to(mdl.lm_head.weight.dtype))
                        if hb is not None and hb.numel() > 0:
                            hb.data.mul_(1.0 / tau_best)
                    except BaseException:
                        traceback.print_exc()
                if use_ddp and world > 1:
                    dist.broadcast(mdl.lm_head.weight.data, src=0)
                    if hb is not None and hb.numel() > 0:
                        dist.broadcast(hb.data, src=0)
                mdl.mark_weights_dirty()
            return {
                "enabled": bool(apply_tau),
                "tau": round(tau_best if apply_tau else 1.0, 4),
                "tau_raw": round(tau_best, 4),
                "bpb_before": round(bpb_1, 6),
                "bpb_after": round(bpb_best if apply_tau else bpb_1, 6),
                "gain": round(gain if apply_tau else 0.0, 6),
                "n_bytes": int(round(b_all)),
            }

        @torch.no_grad()
        def _eval_static_decomposed(mdl, rope_cos, rope_sin, doc_ids_eval):
            if not doc_ids_eval:
                return {"bpb": 0.0, "rare_bpb": 0.0, "lo_bpb": 0.0, "hi_bpb": 0.0}
            pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
            T_w = int(mdl.c["seq_len"])
            stride = max(1, T_w // 2)
            local_docs = list(doc_ids_eval)[rank::world]
            is_ink = isinstance(mdl, M.Inkling2Mini)

            def _run_st(ids_1d):
                with torch.no_grad():
                    cu, max_len, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                    if is_ink:
                        h = mdl.hidden(ids_1d, cu, max(1, int(max_len)))
                    else:
                        cos = rope_cos.index_select(0, pos_ids)
                        sin = rope_sin.index_select(0, pos_ids)
                        lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                        sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                        h = mdl.hidden(ids_1d, cos, sin, dk, cu, max(1, int(ids_1d.numel())), log_pos=lp, sink_local=sloc)
                    W = mdl.get_lm_head_weight().to(h.dtype)
                    hb = getattr(mdl, "head_bias", None)
                    hb_f = hb.float() if (hb is not None and hb.numel() > 0) else None
                    out = torch.empty((int(ids_1d.numel()), W.shape[0]), dtype=torch.float32, device=device)
                    for i in range(0, int(ids_1d.numel()), 4096):
                        blk_o = (h[i : i + 4096] @ W.t()).float()
                        if hb_f is not None:
                            blk_o.add_(hb_f)
                        out[i : i + 4096] = blk_o
                    return out, h

            acc = [0.0] * 8
            for d in local_docs:
                lo, hi = int(offs[d, 0]), int(offs[d, 1])
                r = EU._eval_doc_sliding_decomposed(
                    _run_st, toks, cats_mmap, lo, hi, T_w, stride, pb_lens, device,
                    is_rare_tok_np=is_rare_tok_np,
                    max_windows=1 if smoke_mode else 2,
                )
                for k_i in range(8):
                    acc[k_i] += r[k_i]
            t_vec = torch.tensor(acc, dtype=torch.float64, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
            v = t_vec.tolist()
            ln2 = math.log(2.0)
            def _bpb(nll, nb):
                return round(nll / (nb * ln2), 6) if nb > 0 else 0.0
            return {
                "bpb": _bpb(v[0], v[1]),
                "rare_bpb": _bpb(v[2], v[3]),
                "lo_bpb": _bpb(v[4], v[5]),
                "hi_bpb": _bpb(v[6], v[7]),
            }

        @torch.no_grad()
        def _rare_head_norm_ratio(mdl) -> float:
            hw = mdl.lm_head.weight.detach().float().norm(dim=1)
            r_cnt = int(is_rare_tok_gpu.sum().item())
            c_cnt = int((~is_rare_tok_gpu).sum().item())
            if r_cnt == 0 or c_cnt == 0:
                return 1.0
            r_m = float(hw[is_rare_tok_gpu].mean().item())
            c_m = float(hw[~is_rare_tok_gpu].mean().item())
            return round(r_m / max(1e-8, c_m), 4)

        def train_one_member(spec: dict):
            nonlocal loader
            m_idx = spec["idx"]
            m_arch = str(spec.get("arch", "inkling2_mini"))
            is_inkling = M.is_inkling_cfg({"arch": m_arch})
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

            m_layer_windows = []
            if is_inkling:
                for l_i in range(m_layers):
                    m_layer_windows.append(-1 if ((l_i + 1) % 6 == 0) else 1024)
            else:
                for l_i in range(m_layers):
                    if m_win_sched:
                        w_raw = int(m_win_sched[l_i % len(m_win_sched)])
                        m_layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                    else:
                        pat = args.window_pattern.upper()
                        is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                        m_layer_windows.append(-1 if is_long else int(args.short_window))

            m_resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=m_seed + 777, force_one_per_repo=not bool(args.fix_sampler_inversion))

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, m_resampler, sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess) and not bool(args.exact_part_tile),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=m_layer_windows,
                    exact_part_tile=bool(args.exact_part_tile),
                    arg_block_prefix=arg_block_prefix,
                    arg_block_size=int(args.argdense_block),
                    argdense_k=int(args.argdense_k),
                    argdense_mode=str(args.argdense_mode),
                    argdense_alpha=float(args.argdense_alpha),
                    argdense_power=float(args.argdense_power),
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            if is_inkling:
                mcfg = dict(
                    M.INKLING_CONFIG,
                    arch="inkling2_mini",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eot_id=eot_id,
                    layers=m_layers,
                    hidden=m_hidden,
                    inter=m_mlp_dim,
                    mlp_dim=m_mlp_dim,
                    heads=m_heads,
                    kv_heads=m_kv_heads,
                    head_dim=m_head_dim,
                    seq_len=T_final,
                    loop_num_passes=int(spec.get("loop_num_passes", 1)),
                    loop_start=int(spec.get("loop_start", 3)),
                    loop_end=int(spec.get("loop_end", m_layers - 3)),
                    n_layers_per_attn_res_block=int(spec.get("n_layers_per_attn_res_block", 3)),
                    full_attn_offset=int(args.full_attn_offset),
                    ar_reset_boundary=bool(args.ar_reset_boundary),
                    sublayer_scale=bool(args.sublayer_scale),
                    attn_out_scale_init=float(args.attn_out_scale_init),
                    mlp_out_scale_init=float(args.mlp_out_scale_init),
                    mlp_down_radius_scale=float(args.mlp_down_radius_scale),
                    indep_head=bool(args.indep_head),
                    use_smear=bool(args.use_smear),
                    lexmix_mode=str(args.lexmix_mode),
                    ve_mode=str(args.ve_mode),
                    emb_drop=float(args.emb_drop),
                    use_head_bias=bool(args.use_head_bias),
                    use_hydra=bool(args.hydra_mem),
                    hydra_R=int(args.hydra_buckets),
                    hydra_d=int(args.hydra_dim),
                    use_canon_d=bool(args.use_canon_d),
                    use_xsa_full=bool(args.use_xsa_full),
                    use_q_sconv=bool(args.use_q_sconv),
                    use_fourier_fa3=bool(args.use_fourier_fa3),
                    fourier_near=int(args.fourier_near),
                    fourier_nfreq=int(args.fourier_nfreq),
                    ckpt_above_nloc=(
                        int(args.ckpt_above_nloc_18l)
                        if (m_layers <= 18 and m_hidden <= 1280 and int(spec.get("loop_num_passes", 1)) == 1)
                        else 0
                    ),
                )
                model = M.build_member(mcfg, init_weights=False).to(device)
                model.init_weights(m_seed)
                if bool(args.use_head_bias) and getattr(model, "head_bias", None) is not None:
                    f_np = np.asarray(f_args_hb_train, dtype=np.float64)
                    if float(f_np.sum()) > 0.0:
                        alpha_hb = max(1e-6, float(args.head_bias_alpha))
                        p_hb = (f_np + alpha_hb) / float(f_np.sum() + alpha_hb * len(f_np))
                        lp_hb = np.log(p_hb)
                        lp_hb = lp_hb - float(np.log(np.exp(lp_hb - lp_hb.max()).sum()) + lp_hb.max())
                        model.head_bias.copy_(torch.from_numpy(lp_hb.astype(np.float32)).to(device=device))
                        if rank == 0:
                            hb_mode = "RepoSqrt-ArgsOnly-LSE0" if bool(groupb_stats.get("head_bias_repo_sqrt")) else "ArgsOnly-LSE0"
                            print(
                                f"[head_bias m{m_idx}] {hb_mode} fixed prior initialized "
                                f"(alpha={alpha_hb}, range=[{lp_hb.min():.2f}, {lp_hb.max():.2f}], std={lp_hb.std():.3f})",
                                flush=True,
                            )
                fa3_glob, fa3_win = True, True
            else:
                mcfg = dict(
                    M.CONFIG,
                    arch="mhgau",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eot_id=eot_id,
                    layers=m_layers,
                    hidden=m_hidden,
                    mlp_dim=m_mlp_dim,
                    heads=m_heads,
                    kv_heads=m_kv_heads,
                    gate_groups=args.gate_groups,
                    head_dim=m_head_dim,
                    rope_dim=args.rope_dim,
                    seq_len=T_final,
                    short_window=args.short_window,
                    window_pattern=args.window_pattern,
                    window_schedule=m_win_sched,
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
                    use_mlp_x0=bool(args.use_mlp_x0),
                    mlp_x0_init=float(args.mlp_x0_init),
                    s_iso_init=float(args.s_iso_init),
                    ctw0_diag_init=float(args.ctw0_diag_init),
                    ctw0_bias_init=float(args.ctw0_bias_init),
                    holo_gammas=holo_gammas,
                    atom_init=float(args.atom_init),
                    emb_drop=float(args.emb_drop),
                    post_ln_init=(
                        float((16.0 / float(m_layers)) ** 0.5)
                        if (bool(args.completep_depth_scale) and m_layers > 16)
                        else 1.0
                    ),
                )
                model = M.MHGAU(mcfg).to(device)
                model.reset_parameters(m_seed)
                _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
            need_srows = (
                bool(args.use_surface_emb)
                or bool(args.use_surf_head)
                or (bool(args.hydra_canon) and getattr(model, "hydra_canon_lut", None) is not None)
            )
            if need_srows:
                import lexical as LEX
                sp_ids = (
                    set(ctok.special_tokens.values())
                    | set(getattr(ctok, "system_bodies", {}).values())
                    | {ctok.bos_id, ctok.eos_id}
                )
                s_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, sp_ids).to(device=device, dtype=torch.long)
                if bool(args.hydra_canon) and getattr(model, "hydra_canon_lut", None) is not None and model.hydra_canon_lut.numel() == int(ctok.vocab_size):
                    model.hydra_canon_lut.copy_(s_rows[:, 0].to(device=device, dtype=torch.int32))
                if bool(args.use_surface_emb):
                    model.surface_rows = s_rows.clone()
                    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
                if bool(args.use_surf_head):
                    model.head_surface_rows = s_rows.clone()
                    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
                if rank == 0:
                    print(
                        f"[lexical m{m_idx}] DualSurface(in={int(bool(args.use_surface_emb))},head={int(bool(args.use_surf_head))},"
                        f"hydra_canon={int(bool(args.hydra_canon) and getattr(model, 'hydra_canon_lut', None) is not None)}) "
                        f"row cardinalities {[int(torch.unique(s_rows[:, i]).numel()) for i in range(3)]}",
                        flush=True,
                    )
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False
            use_direct_leaf_m = (not is_inkling) and use_direct_leaf

            opt = OZ.build_sharded_optimizer(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=float(args.emb_wd),
                head_row_eq=float(args.head_row_eq),
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = (None, None) if is_inkling else M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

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
                surf_rows=(model.head_surface_rows if bool(args.use_surf_head) else None),
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            base_scale = (512.0 / m_hidden) ** 0.5 * m_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale
            _sp_enc = ctok.encode(" ")
            blank_tok_id = int(_sp_enc[0]) if _sp_enc else 0
            head_works = []

            def compute_aux_schedules(t_frac: float, af_cur: float):
                if t_frac <= args.anneal_start:
                    af_dead = 1.0
                    af_src = 1.0
                else:
                    a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                    af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                    af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

                p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
                if bool(args.causal_match_weight):
                    # Eliminate target-dependent (w6!=w7) bias when strictly-causal B-CausalMatch is active!
                    w6_cur = args.w_args
                    w7_cur = args.w_args
                else:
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
                if args.conf_pen_beta > 0.0:
                    if t_frac <= args.conf_pen_anneal_start:
                        beta_cp_cur = float(args.conf_pen_beta)
                    elif t_frac >= args.conf_pen_anneal_end:
                        beta_cp_cur = 0.0
                    else:
                        beta_cp_cur = float(args.conf_pen_beta) * (
                            1.0 - (t_frac - args.conf_pen_anneal_start) / max(1e-6, args.conf_pen_anneal_end - args.conf_pen_anneal_start)
                        )
                else:
                    beta_cp_cur = 0.0
                lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
                lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
                return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, beta_cp_cur, lam2_cur, lam3_cur

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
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
                cat_lo = cat_tgt & 0x0F
                code_hi = (cat_tgt >> 4).long()
                cat_idx = cat_lo.long()
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, beta_cp_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)

                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                if bool(args.subdedup) and t_frac_cur >= float(args.subdedup_start_frac):
                    is_dedup_ctx = (cat_lo <= 4)
                    w_dedup = dedup_w_lut_gpu.index_select(0, code_hi)
                    w_tot = torch.where(is_dedup_ctx, w_tot * w_dedup, w_tot)
                if rare_floor_lut_gpu is not None:
                    w_rare = rare_floor_lut_gpu.index_select(0, tgt)
                    is_rare_ctx = ((cat_lo == 0) | (cat_lo == 2) | (cat_lo == 3) | (cat_lo == 4) | (cat_lo == 8)) & (code_hi < 15)
                    w_tot = torch.where(is_rare_ctx, torch.maximum(w_tot, w_rare * vf), w_tot)
                if cm_w_lut_gpu is not None:
                    cm_s = (
                        1.0
                        if t_frac_cur <= args.cm_anneal_start
                        else max(0.0, (1.0 - t_frac_cur) / max(1e-6, 1.0 - args.cm_anneal_start))
                    )
                    cm_w = 1.0 + cm_s * (cm_w_lut_gpu.index_select(0, code_hi.clamp(max=4)) - 1.0)
                    is_args_pos = (cat_lo == 6) | (cat_lo == 7)
                    w_tot = torch.where(is_args_pos, w_tot * cm_w, w_tot)
                a_mask = ((cat_lo == 6) | (cat_lo == 7)).to(torch.float32) * vf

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
                            idx2 = torch.topk(
                                w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False
                            ).indices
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
                            idx3 = torch.topk(
                                w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False
                            ).indices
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

                if not is_inkling:
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
                else:
                    cos = sin = log_pos = sink_local = None
                ids_in = ids
                if args.ctx_blank_p > 0.0 and model.training:
                    if t_frac_cur <= args.ctx_blank_anneal_start:
                        bp_cur = float(args.ctx_blank_p)
                    elif t_frac_cur >= args.ctx_blank_anneal_end:
                        bp_cur = 0.0
                    else:
                        bp_cur = float(args.ctx_blank_p) * (
                            1.0 - (t_frac_cur - args.ctx_blank_anneal_start) / max(1e-6, args.ctx_blank_anneal_end - args.ctx_blank_anneal_start)
                        )
                    if bp_cur > 0.0:
                        prev_cat = torch.cat([torch.full((1,), 5, dtype=cat_lo.dtype, device=device), cat_lo[:-1]])
                        can_blank = doc_keep & (prev_cat <= 4) & (ids != ctok.bos_id) & (ids != ctok.eos_id)
                        if eot_id >= 0:
                            can_blank = can_blank & (ids != eot_id)
                        blank_mask = (torch.rand(ids.shape, device=device) < bp_cur) & can_blank
                        ids_in = torch.where(blank_mask, blank_tok_id, ids)
                opt.zero_grads()
                if mtp_flat_buf is not None:
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                head_works.clear()

                if args.neftune_eta > 0.0 and model.training:
                    if t_frac_cur <= args.neftune_anneal_start:
                        nef_cur = float(args.neftune_eta)
                    elif t_frac_cur >= args.neftune_anneal_end:
                        nef_cur = 0.0
                    else:
                        nef_cur = float(args.neftune_eta) * (
                            1.0 - (t_frac_cur - args.neftune_anneal_start) / max(1e-6, args.neftune_anneal_end - args.neftune_anneal_start)
                        )
                else:
                    nef_cur = 0.0

                drop_scale = (
                    1.0
                    if t_frac_cur <= 0.65
                    else (0.0 if t_frac_cur >= 0.80 else (0.80 - t_frac_cur) / 0.15)
                )
                model.emb_drop = float(args.emb_drop) * drop_scale
                if is_inkling:
                    h = model.hidden(ids_in, cu, mx, neftune_eta=nef_cur)
                elif use_direct_leaf_m:
                    h = model.hidden(
                        ids_in, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                        neftune_eta=nef_cur,
                    )
                else:
                    h = model.hidden(
                        ids_in, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        neftune_eta=nef_cur,
                    )
                h_drop_cur = float(args.head_drop) * drop_scale
                if h_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=h_drop_cur, training=True)
                if do_prof:
                    ev1.record()

                z_loss_cur = max(0.0, float(args.z_loss_coeff))
                hb_cur = getattr(model, "head_bias", None)
                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, beta_cp_cur, z_loss_cur, hb_cur,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_raw = model.embed.weight.detach()
                    if getattr(model, "surface_rows", None) is not None and model.surface_rows.numel() > 0:
                        import lexical as LEX
                        emb_det = LEX.compose_vocab(emb_raw, model.surface_rows)
                    else:
                        emb_det = emb_raw
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0, 0.0, hb_cur,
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
                            None, 0.0, False, 0.0, 0.0, hb_cur,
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

                if (not is_inkling) and (not use_direct_leaf_m):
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

                fball_cur = wsd_fball_scale(t_frac_cur, args.wsd_decay, args.min_lr_frac, args.fball_final_scale)
                emb_wd_s = (
                    max(0.0, 1.0 - float(t_frac_cur) / max(1e-6, float(args.swa_start)))
                    if (0.0 < float(args.fball_final_scale) < 1.0 - 1e-7)
                    else 1.0
                )
                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    fball_scale=fball_cur, emb_wd_scale=emb_wd_s,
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
                if (not is_inkling) and (not use_direct_leaf_m):
                    opt.sync_fp32_to_model()
                return loss_main, st

            # Unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (CPU backup avoids 1.83GB GPU clone)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    canon_lut=tagger.canon_lut,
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
            extra_ramp_eff = 1 if smoke_mode else max(1, int(args.extra_ramp_shards))
            m_ex_start = float(args.m1_extra_anneal_start) if (m_idx >= 1 and float(args.m1_extra_anneal_start) >= 0.0) else float(args.extra_anneal_start)
            m_ex_end = float(args.m1_extra_anneal_end) if (m_idx >= 1 and float(args.m1_extra_anneal_end) >= 0.0) else float(args.extra_anneal_end)
            ctrl_t = torch.zeros(3, dtype=torch.float64, device=device)
            if rank == 0:
                try:
                    n_ex0 = ES.count_ready_shards(extra_dir) if extra_dir else 0
                    # When extra_epoch_gate=1 (non-smoke), start at p_extra=0 until step 16 measures steady-state tok/s
                    # so <1.0-epoch runs never dilute fresh in-domain primary tokens (nanotb/377, 378).
                    _p_max0 = 0.0 if (bool(args.extra_epoch_gate) and not smoke_mode) else float(args.extra_p_max)
                    p_ex0 = ES.compute_p_extra(
                        0.0, n_ex0, _p_max0,
                        m_ex_start, m_ex_end, extra_ramp_eff,
                    ) if extra_dir else 0.0
                    ctrl_t[0] = float(clock.total())
                    ctrl_t[1] = float(n_ex0)
                    ctrl_t[2] = float(p_ex0)
                except BaseException:
                    traceback.print_exc()
                    ctrl_t[0] = float(clock.total())
                    ctrl_t[1] = 0.0
                    ctrl_t[2] = 0.0
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            last_n_extra = int(ctrl_t[1].item())
            last_p_extra = float(ctrl_t[2].item())
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                extra_dir=extra_dir, extra_ctx_warmup=int(args.ctx_warmup),
                init_n_extra=last_n_extra, init_p_extra=last_p_extra,
                canon_lut=tagger.canon_lut,
                extra_prop_bins=bool(args.extra_prop_bins) and (str(args.argdense_mode) == "prop"),
                extra_argdense_alpha=float(args.argdense_alpha),
                extra_argdense_power=float(args.argdense_power),
                extra_argdense_block=int(args.argdense_block),
            )
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                loop_str = (
                    f" arch=inkling2_mini(passes={mcfg['loop_num_passes']},loop={mcfg['loop_start']}..{mcfg['loop_end']},"
                    f"blk={mcfg['n_layers_per_attn_res_block']},sub={int(mcfg['sublayer_scale'])},"
                    f"ihead={int(mcfg['indep_head'])},lex={mcfg['lexmix_mode']})"
                    if is_inkling
                    else " arch=mhgau"
                )
                print(
                    f"[setup m{m_idx}] wall={time.perf_counter()-t_wall0:.1f}s{loop_str} "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} H={m_heads}/{m_kv_heads} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"drop=(emb={args.emb_drop},head={args.head_drop}) emb_wd={args.emb_wd} swa_k={args.swa_k} "
                    f"budget={m_budget_s:.1f}s FA3=(glob={fa3_glob},win={fa3_win}) "
                    f"triton_trunk={M.TK._HAS_TRITON} smem_ce={smem_ok} extra=(on={bool(extra_dir)},esh={last_n_extra},pe={last_p_extra:.2f}) "
                    f"stages={[(t, b, e) for (t, b, e) in stages]}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            if rank == 0:
                try:
                    ctrl_t[0] = float(clock.total())
                except BaseException:
                    traceback.print_exc()
                    ctrl_t[0] = 0.0
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            member_clock0 = float(ctrl_t[0].item())

            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0

            # Cooldown SWA + Post-Extra Pure-Cooldown Power-EMA milestones (triggered strictly inside `if near_boundary:` for bit-identical DDP sync!)
            swa_k = max(0, int(args.swa_k))
            swa_milestones = (
                [float(args.swa_start) + (0.985 - float(args.swa_start)) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
                if swa_k >= 2
                else ([float(args.swa_start)] if swa_k == 1 else [])
            )
            swa_next_i = 0
            swa_acc = None
            swa_n = 0
            # Post-Extra Pure In-Domain Cooldown Power-EMA (starts at >= m_ex_end so 0% extra-data weights contaminate EMA)
            _raw_pema_s = float(args.m1_pema_start) if (m_idx >= 1 and float(args.m1_pema_start) >= 0.0) else max(float(args.pema_start), m_ex_end + 0.01)
            pema_start = max(0.15, min(0.96, _raw_pema_s))
            pema_k = 16 if swa_k >= 2 else 0
            pema_gamma = 3.50
            pema6_gamma = 6.94
            pema_milestones = (
                [pema_start + (0.985 - pema_start) * (i / max(1, pema_k - 1)) for i in range(pema_k)]
                if pema_k >= 2
                else []
            )
            pema_next_i = 0
            pema_acc = None
            pema6_acc = None
            pema_last_t = 0.0
            pema_n = 0
            extra_gate_logged = False
            extra_gate_t0 = None
            extra_gate_tok0 = 0.0
            curve_milestones = [0.25, 0.50, 0.75] if (not smoke_mode and bool(val_doc_ids) and not bool(args.mem_gap_probe)) else []
            _tok_ms_list = (
                [100_000_000, 200_000_000, 300_000_000, 400_000_000, 500_000_000, 600_000_000, 750_000_000, 900_000_000]
                if bool(args.sub10_proxy)
                else [1_000_000_000, 2_200_000_000, 6_000_000_000, 12_000_000_000]
            )
            tok_milestones = _tok_ms_list if (not smoke_mode and bool(val_doc_ids) and bool(args.mem_gap_probe)) else []
            curve_next_i = 0
            tok_next_i = 0
            val_curve = []
            _curve_k = 16 if bool(args.sub10_proxy) else 8
            val_curve_docs = (
                EU._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2), max_windows=2,
                )[:_curve_k]
                if (curve_milestones or tok_milestones) else []
            )
            train_curve_docs = (
                EU._filter_docs_with_args(
                    train_probe_pool, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2), max_windows=2,
                )[:_curve_k]
                if (bool(args.mem_gap_probe) and bool(train_probe_pool)) else []
            )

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
                    anneal_min=anneal_min,
                    mom_cooldown=bool(args.mom_cooldown),
                    batch_mult=cur_batch_mult,
                    stage_steps=stage_steps,
                    crit_batch_exp=args.crit_batch_exp,
                    sde_ramp_steps=args.sde_ramp_steps,
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                )


                go = clock.stop()

                next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                    or (tok_next_i < len(tok_milestones) and total_tokens >= tok_milestones[tok_next_i])
                    or (m_max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 24.0))
                )
                if near_boundary:
                    if rank == 0:
                        try:
                            el_r0 = float(clock.total()) - member_clock0
                            n_ex_r0 = ES.count_ready_shards(extra_dir) if extra_dir else 0
                            tf_r0 = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (el_r0 / max(1.0, m_budget_s))
                            if extra_dir:
                                p_max_eff = float(args.extra_p_max)
                                if bool(args.extra_epoch_gate) and not smoke_mode:
                                    if step == 4 and extra_gate_t0 is None:
                                        extra_gate_t0 = el_r0
                                        extra_gate_tok0 = float(total_tokens)
                                    if step < 16 or el_r0 <= 1.0:
                                        p_max_eff = 0.0
                                    else:
                                        if m_max_steps > 0:
                                            proj_tot_toks = float(total_tokens) * (float(m_max_steps) / float(max(1, step)))
                                        else:
                                            if extra_gate_t0 is not None and (el_r0 - extra_gate_t0) >= 0.5 and float(total_tokens) > extra_gate_tok0:
                                                steady_tps = (float(total_tokens) - extra_gate_tok0) / (el_r0 - extra_gate_t0)
                                            else:
                                                steady_tps = float(total_tokens) / max(1e-3, el_r0)
                                            proj_tot_toks = float(total_tokens) + steady_tps * max(0.0, float(m_budget_s) - el_r0)
                                        e_proj = proj_tot_toks / max(1.0, prim_eff_toks)
                                        e_lo = float(args.extra_epoch_lo)
                                        e_span = max(0.1, float(args.extra_epoch_hi) - e_lo)
                                        epoch_gate = max(0.0, min(1.0, (e_proj - e_lo) / e_span))
                                        p_max_eff = float(args.extra_p_max) * epoch_gate
                                        if not extra_gate_logged:
                                            extra_gate_logged = True
                                            print(
                                                f"[extra_gate m{m_idx}] step={step} proj_toks={proj_tot_toks/1e9:.2f}B "
                                                f"prim_eff={prim_eff_toks/1e9:.2f}B E_proj={e_proj:.2f} "
                                                f"gate={epoch_gate:.2f} p_max_eff={p_max_eff:.3f}",
                                                flush=True,
                                            )
                                p_ex_r0 = ES.compute_p_extra(
                                    tf_r0, n_ex_r0, p_max_eff,
                                    m_ex_start, m_ex_end, extra_ramp_eff,
                                )
                            else:
                                p_ex_r0 = 0.0
                            ctrl_t[0] = el_r0
                            ctrl_t[1] = float(n_ex_r0)
                            ctrl_t[2] = float(p_ex_r0)
                        except BaseException:
                            traceback.print_exc()
                            ctrl_t[0] = float(last_sync_tot)
                            ctrl_t[1] = float(last_n_extra)
                            ctrl_t[2] = 0.0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t[0].item())
                    last_n_extra = int(ctrl_t[1].item())
                    last_p_extra = float(ctrl_t[2].item())
                    if extra_dir:
                        loader.set_extra_state(last_n_extra, last_p_extra)
                    if step > last_sync_step:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot

                    # DDP-synchronized Cooldown SWA + continuous EDM2 Power-EMA snapshot accumulation on CPU FP32
                    t_sync_frac = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                    hit_swa = swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]
                    hit_pema = pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i]
                    if hit_swa or hit_pema:
                        opt.sync_fp32_to_model()
                        if rank == 0:
                            sd_cpu = {
                                k: (v.detach().float().cpu() if (v.is_floating_point() and k != "head_bias") else v.detach().cpu().clone())
                                for k, v in model.state_dict().items()
                            }
                            if hit_swa:
                                if swa_acc is None:
                                    swa_acc = {k: v.clone() for k, v in sd_cpu.items()}
                                else:
                                    for k, v in sd_cpu.items():
                                        if v.is_floating_point() and k != "head_bias":
                                            swa_acc[k].add_(v)
                            if hit_pema:
                                # Re-origin Power-EMA time to [0.04, 1.0] over the post-extra cooldown window
                                # (eliminates the pema_start^(gamma+1) = 32.7% Dirac weight frozen on snapshot 0; #d71f0f5)
                                t_cur = max(0.04, (float(t_sync_frac) - pema_start) / max(1e-6, 1.0 - pema_start))
                                if pema_acc is None:
                                    pema_acc = {k: v.clone() for k, v in sd_cpu.items()}
                                    pema6_acc = {k: v.clone() for k, v in sd_cpu.items()}
                                else:
                                    r_t = min(pema_last_t, t_cur) / t_cur
                                    beta_k = r_t ** (pema_gamma + 1.0)
                                    w_new = 1.0 - beta_k
                                    beta6_k = r_t ** (pema6_gamma + 1.0)
                                    w6_new = 1.0 - beta6_k
                                    for k, v in sd_cpu.items():
                                        if v.is_floating_point() and k != "head_bias":
                                            pema_acc[k].mul_(beta_k).add_(v, alpha=w_new)
                                            pema6_acc[k].mul_(beta6_k).add_(v, alpha=w6_new)
                                pema_last_t = t_cur
                        if hit_swa:
                            swa_n += 1
                            while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                                swa_next_i += 1
                        if hit_pema:
                            pema_n += 1
                            while pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i]:
                                pema_next_i += 1
                    hit_frac_curve = curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]
                    hit_tok_curve = tok_next_i < len(tok_milestones) and total_tokens >= tok_milestones[tok_next_i]
                    if (hit_frac_curve or hit_tok_curve) and val_curve_docs:
                        opt.sync_fp32_to_model()
                        model.mark_weights_dirty()
                        model.eval()
                        if bool(args.mem_gap_probe):
                            vd = _eval_static_decomposed(model, rope_cos, rope_sin, val_curve_docs)
                            td = _eval_static_decomposed(model, rope_cos, rope_sin, train_curve_docs) if train_curve_docs else {"bpb": 0.0, "rare_bpb": 0.0, "lo_bpb": 0.0, "hi_bpb": 0.0}
                            pt = {
                                "milestone_toks_b": round(tok_milestones[tok_next_i] / 1e9, 2) if hit_tok_curve else None,
                                "frac": round(float(t_sync_frac), 3),
                                "step": int(step),
                                "tokens_b": round(total_tokens / 1e9, 3),
                                "clock_s": round(elapsed_s, 1),
                                "val_bpb": vd["bpb"],
                                "train_bpb": td["bpb"],
                                "gap_bpb": round(vd["bpb"] - td["bpb"], 6) if td["bpb"] > 0 else 0.0,
                                "val_rare_bpb": vd["rare_bpb"],
                                "val_lo_bpb": vd["lo_bpb"],
                                "val_hi_bpb": vd["hi_bpb"],
                                "rare_head_norm_ratio": _rare_head_norm_ratio(model),
                            }
                        else:
                            vbpb_c = _eval_static_val_bpb(model, rope_cos, rope_sin, val_curve_docs)
                            pt = {
                                "frac": round(float(t_sync_frac), 3),
                                "step": int(step),
                                "tokens_b": round(total_tokens / 1e9, 3),
                                "clock_s": round(elapsed_s, 1),
                                "val_bpb": round(vbpb_c, 6),
                            }
                        model.train()
                        val_curve.append(pt)
                        if rank == 0:
                            print(f"[curve m{m_idx}] {pt}", flush=True)
                        while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                            curve_next_i += 1
                        while tok_next_i < len(tok_milestones) and total_tokens >= tok_milestones[tok_next_i]:
                            tok_next_i += 1
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - member_clock0)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    ex_str = f" esh={last_n_extra} pe={last_p_extra:.2f}" if extra_dir else ""
                    print(
                        f"m{m_idx} step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}){ex_str}",
                        flush=True,
                    )

                stop_wall = (m_max_steps == 0 and elapsed_s >= m_budget_s)
                if not go or stop_wall or (m_max_steps > 0 and step >= m_max_steps):
                    pw_f, ew_f = loader.extra_counts() if extra_dir else (stage_steps * loader.bl, 0)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "prim_wins": int(pw_f),
                        "extra_wins": int(ew_f),
                    })
                    break

                t_frac_next = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if m_max_steps == 0 and not near_boundary:
                        if rank == 0:
                            try:
                                ctrl_t[0] = float(clock.total()) - member_clock0
                            except BaseException:
                                traceback.print_exc()
                                ctrl_t[0] = float(last_sync_tot)
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t[0].item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, m_budget_s)
                    if t_frac_next >= cur_end_frac:
                        if extra_dir:
                            pw_s, ew_s = loader.extra_counts()
                            prim_steps_eff = max(1, pw_s // max(1, loader.bl))
                        else:
                            pw_s, ew_s = stage_steps * loader.bl, 0
                            prim_steps_eff = stage_steps
                        ep_next, frac_next = loader.cursor_state(prim_steps_eff)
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
                            "prim_wins": int(pw_s),
                            "extra_wins": int(ew_s),
                        })
                        loader.stop()
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000 + 7919 * cur_stage_idx,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            extra_dir=extra_dir, extra_ctx_warmup=int(args.ctx_warmup),
                            init_n_extra=last_n_extra, init_p_extra=last_p_extra,
                            canon_lut=tagger.canon_lut,
                            extra_prop_bins=bool(args.extra_prop_bins) and (str(args.argdense_mode) == "prop"),
                            extra_argdense_alpha=float(args.argdense_alpha),
                            extra_argdense_power=float(args.argdense_power),
                            extra_argdense_block=int(args.argdense_block),
                        )
                        if rank == 0:
                            print(
                                f"[m{m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f}, "
                                f"pw={pw_s}, ew={ew_s}, esh={last_n_extra}, pe={last_p_extra:.2f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model.eval()
            opt.sync_fp32_to_model()
            model.mark_weights_dirty()

            # Free ZeRO-1 optimizer buffers before post-stack calibration to maximize HBM headroom
            del opt
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Auto-gated Multi-Geometry Cooldown SWA + EDM2 Power-EMA check on Split A (`fit_doc_ids`, strictly disjoint from `val_doc_ids`)
            # Compares final vs chord / sphere / rowgeo / pema / sph_pema (all zero eval FLOPs, strictly OOS-gated)
            swa_info = {"enabled": False, "n_snaps": int(swa_n), "pema_snaps": int(pema_n), "geom": "final"}
            swa_doc_pool = fit_doc_ids if fit_doc_ids else val_doc_ids
            if (swa_n >= 1 or pema_n >= 1) and swa_doc_pool:
                val_sub = EU._filter_docs_with_args(
                    swa_doc_pool, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[: (4 if smoke_mode else 20)]
                if not val_sub:
                    val_sub = swa_doc_pool[:8]
                bpb_final = _eval_static_val_bpb(model, rope_cos, rope_sin, val_sub)
                final_sd_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None

                cand_names = []
                if swa_n >= 1:
                    cand_names.extend(
                        ["chord", "sphere", "sph07", "sph05", "rowgeo"]
                        if str(args.swa_geom) == "auto"
                        else [str(args.swa_geom)]
                    )
                if pema_n >= 1 and str(args.swa_geom) == "auto":
                    cand_names.extend(["pema", "sph_pema", "pema6", "sph_pema6"])
                cands_sd = {}
                def _is_avg_t(k_t: str, v_t: torch.Tensor) -> bool:
                    return v_t.is_floating_point() and k_t != "head_bias"

                def _is_sph_2d(k_t: str, v_t: torch.Tensor) -> bool:
                    return _is_avg_t(k_t, v_t) and v_t.ndim == 2 and k_t != "embed.weight" and not k_t.startswith("hydra_")

                if rank == 0 and swa_acc is not None:
                    try:
                        for k, v in model.state_dict().items():
                            if _is_avg_t(k, v):
                                swa_acc[k].add_(v.detach().float().cpu())
                        swa_n_tot = swa_n + 1
                        chord_sd = {
                            k: ((v / float(swa_n_tot)) if _is_avg_t(k, v) else v.clone())
                            for k, v in swa_acc.items()
                        }
                        if "chord" in cand_names:
                            cands_sd["chord"] = chord_sd
                        if any(nm in cand_names for nm in ("sphere", "sph07", "sph05")):
                            sph_sd = {}
                            for k, v_avg in chord_sd.items():
                                if _is_sph_2d(k, v_avg):
                                    vf = final_sd_backup[k].float()
                                    fn_f = float(vf.norm())
                                    fn_a = float(v_avg.norm())
                                    sph_sd[k] = v_avg * (fn_f / max(fn_a, 1e-12)) if fn_a > 1e-12 else v_avg
                                else:
                                    sph_sd[k] = v_avg
                            if "sphere" in cand_names:
                                cands_sd["sphere"] = sph_sd
                            for nm, alpha in (("sph07", 0.70), ("sph05", 0.50)):
                                if nm in cand_names:
                                    blend_sd = {}
                                    for k, vs in sph_sd.items():
                                        if not _is_avg_t(k, vs):
                                            blend_sd[k] = vs
                                            continue
                                        vf = final_sd_backup[k].float()
                                        vb = (1.0 - alpha) * vf + alpha * vs
                                        if _is_sph_2d(k, vb):
                                            fn_f = float(vf.norm())
                                            fn_b = float(vb.norm())
                                            blend_sd[k] = vb * (fn_f / max(fn_b, 1e-12)) if fn_b > 1e-12 else vb
                                        else:
                                            blend_sd[k] = vb
                                    cands_sd[nm] = blend_sd
                        if "rowgeo" in cand_names:
                            rg_sd = {}
                            has_surf = getattr(model, "surface_rows", None) is not None
                            has_head_surf = getattr(model, "head_surface_rows", None) is not None
                            for k, v_avg in chord_sd.items():
                                if not _is_avg_t(k, v_avg):
                                    rg_sd[k] = v_avg
                                    continue
                                vf = final_sd_backup[k].float()
                                if ((k == "lm_head.weight" and not has_head_surf) or (k == "embed.weight" and not has_surf)) and v_avg.ndim == 2:
                                    rn_f = vf.norm(dim=-1, keepdim=True)
                                    rn_a = v_avg.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                                    rg_sd[k] = v_avg * (rn_f / rn_a)
                                elif _is_sph_2d(k, v_avg):
                                    fn_f = float(vf.norm())
                                    fn_a = float(v_avg.norm())
                                    rg_sd[k] = v_avg * (fn_f / max(fn_a, 1e-12)) if fn_a > 1e-12 else v_avg
                                else:
                                    rg_sd[k] = v_avg
                            cands_sd["rowgeo"] = rg_sd
                    except BaseException:
                        traceback.print_exc()
                if rank == 0 and pema_acc is not None and any(nm in cand_names for nm in ("pema", "sph_pema", "pema6", "sph_pema6")):
                    try:
                        t_end = max(1.0, pema_last_t)
                        r_end = min(pema_last_t, t_end) / t_end
                        beta_end = r_end ** (pema_gamma + 1.0)
                        w_end = 1.0 - beta_end
                        beta6_end = r_end ** (pema6_gamma + 1.0)
                        w6_end = 1.0 - beta6_end
                        if w_end > 0.0:
                            for k, v in final_sd_backup.items():
                                if _is_avg_t(k, v):
                                    vf = v.float()
                                    pema_acc[k].mul_(beta_end).add_(vf, alpha=w_end)
                                    if pema6_acc is not None:
                                        pema6_acc[k].mul_(beta6_end).add_(vf, alpha=w6_end)
                        for p_nm, sp_nm, acc_d in (("pema", "sph_pema", pema_acc), ("pema6", "sph_pema6", pema6_acc)):
                            if acc_d is None:
                                continue
                            if p_nm in cand_names:
                                cands_sd[p_nm] = acc_d
                            if sp_nm in cand_names:
                                sp_sd = {}
                                for k, v_avg in acc_d.items():
                                    if _is_sph_2d(k, v_avg):
                                        vf = final_sd_backup[k].float()
                                        fn_f = float(vf.norm())
                                        fn_a = float(v_avg.norm())
                                        sp_sd[k] = v_avg * (fn_f / max(fn_a, 1e-12)) if fn_a > 1e-12 else v_avg
                                    else:
                                        sp_sd[k] = v_avg
                                cands_sd[sp_nm] = sp_sd
                    except BaseException:
                        traceback.print_exc()

                cand_scores = {"final": bpb_final}
                best_name = "final"
                best_bpb = bpb_final
                for cname in cand_names:
                    if rank == 0:
                        try:
                            csd = cands_sd.get(cname, final_sd_backup)
                            model.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in csd.items()})
                        except BaseException:
                            traceback.print_exc()
                    if use_ddp and world > 1:
                        for p in model.parameters():
                            dist.broadcast(p.data, src=0)
                    model.mark_weights_dirty()
                    b_c = _eval_static_val_bpb(model, rope_cos, rope_sin, val_sub)
                    cand_scores[cname] = b_c
                    if b_c < best_bpb - 1e-4:
                        best_bpb = b_c
                        best_name = cname

                use_swa = best_name != "final"
                if cand_names and best_name != cand_names[-1]:
                    if rank == 0:
                        try:
                            tgt_sd = final_sd_backup if best_name == "final" else cands_sd.get(best_name, final_sd_backup)
                            model.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in tgt_sd.items()})
                        except BaseException:
                            traceback.print_exc()
                    if use_ddp and world > 1:
                        for p in model.parameters():
                            dist.broadcast(p.data, src=0)
                    model.mark_weights_dirty()

                swa_info = {
                    "enabled": bool(use_swa),
                    "geom": str(best_name),
                    "n_snaps": int(swa_n + 1),
                    "pema_snaps": int(pema_n + (1 if pema_n > 0 else 0)),
                    "bpb_final": round(bpb_final, 6),
                    "bpb_swa": round(best_bpb, 6),
                    "gain": round(bpb_final - best_bpb, 6),
                    "candidates": {k: round(v, 6) for k, v in cand_scores.items()},
                }
                if rank == 0:
                    c_str = " ".join(f"{k}={v:.5f}" for k, v in cand_scores.items())
                    print(
                        f"[swa m{m_idx}] {c_str} -> picked={best_name} (gain={bpb_final - best_bpb:+.5f})",
                        flush=True,
                    )
                del swa_acc, pema_acc, pema6_acc, cands_sd, final_sd_backup

            # Compile-away DualSurface: fold shared spelling/prefix/suffix channels into embed & lm_head (0 eval FLOPs, max_diff=0.0)
            if getattr(model, "surface_rows", None) is not None or getattr(model, "head_surface_rows", None) is not None:
                model.fold_surface_rows()
                model.mark_weights_dirty()

            # Zero-FLOP static lm_head temperature folding on unseen-repo holdout (single-model pure-static; Guo et al. 2017)
            temp_info = {"enabled": False, "tau": 1.0, "bpb_before": 0.0, "bpb_after": 0.0, "gain": 0.0}
            if bool(args.cal_head_temp) and int(args.ensemble) == 1 and val_doc_ids:
                val_sub_t = EU._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[: (6 if smoke_mode else 32)]
                temp_info = _calibrate_and_fold_head_temp(model, rope_cos, rope_sin, val_sub_t)
                if rank == 0:
                    print(
                        f"[head_temp m{m_idx}] enabled={temp_info['enabled']} tau={temp_info['tau']:.4f} "
                        f"(raw={temp_info.get('tau_raw', 1.0):.4f}) bpb {temp_info['bpb_before']:.5f} -> "
                        f"{temp_info['bpb_after']:.5f} (gain={temp_info['gain']:+.5f}, bytes={temp_info.get('n_bytes', 0)})",
                        flush=True,
                    )

            # Post-SWA final train-vs-val memorization-gap probe (decomposed: overall, rare-in-args, lo/hi causal match)
            final_mem_gap = {}
            if bool(args.mem_gap_probe) and val_doc_ids:
                val_sub_g = EU._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[: (4 if smoke_mode else 16)]
                tr_sub_g = EU._filter_docs_with_args(
                    train_probe_pool, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[: (4 if smoke_mode else 16)] if train_probe_pool else []
                vd_f = _eval_static_decomposed(model, rope_cos, rope_sin, val_sub_g)
                td_f = _eval_static_decomposed(model, rope_cos, rope_sin, tr_sub_g) if tr_sub_g else {"bpb": 0.0, "rare_bpb": 0.0, "lo_bpb": 0.0, "hi_bpb": 0.0}
                final_mem_gap = {
                    "val_bpb": vd_f["bpb"],
                    "train_bpb": td_f["bpb"],
                    "gap_bpb": round(vd_f["bpb"] - td_f["bpb"], 6) if td_f["bpb"] > 0 else 0.0,
                    "val_rare_bpb": vd_f["rare_bpb"],
                    "train_rare_bpb": td_f["rare_bpb"],
                    "val_lo_bpb": vd_f["lo_bpb"],
                    "val_hi_bpb": vd_f["hi_bpb"],
                    "rare_head_norm_ratio": _rare_head_norm_ratio(model),
                }
                if rank == 0:
                    print(f"[mem_gap m{m_idx}] {final_mem_gap}", flush=True)

            # Save member artifacts cleanly on rank 0 (wrapped in try/except before collective per Rule N7)
            w_file = "model.pt" if n_ens == 1 else f"model_{m_idx}.pt"
            if rank == 0:
                try:
                    torch.save(model.state_dict(), os.path.join(args.out, w_file))
                except BaseException:
                    traceback.print_exc()

            del model, rope_cos, rope_sin
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            return {
                "idx": m_idx,
                "model": mcfg,
                "weights_file": w_file,
                "summary": {
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "stages": stage_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "swa": swa_info,
                    "head_temp": temp_info,
                    "val_curve": val_curve,
                    "final_mem_gap": final_mem_gap,
                },
            }

        # Train 1 or 2 shared-tokenizer members sequentially
        member_results = []
        for spec in member_specs:
            member_results.append(train_one_member(spec))

        # Pure-static ensemble calibration on unseen-repo Split B (`val_doc_ids`, strictly disjoint from `fit_doc_ids`)
        ens_weights = [1.0 / n_ens] * n_ens
        ens_temps = [1.0] * n_ens
        ens_beta_geom = 0.0
        ens_info = {"enabled": False}
        id_inv_tau_file = ""
        id_inv_tau_info = {"enabled": False}

        if n_ens >= 2 and bool(val_doc_ids):
            if rank == 0:
                print(f"[post] calibrating pure-static ensemble (K={n_ens}, wall={time.perf_counter()-t_wall0:.1f}s)...", flush=True)
            models_inf = []
            for mr in member_results:
                m_i = M._load_member_fast(mr["model"], os.path.join(args.out, mr["weights_file"]), device)
                models_inf.append(m_i)

            runner = M._M(
                models_inf[0], ctok, device, T_final,
                extra_models=models_inf[1:],
                ens_weights=ens_weights,
                ens_temps=ens_temps,
                ens_beta_geom=ens_beta_geom,
            )
            ens_weights, ens_temps, ens_beta_geom, ens_info = EU.calibrate_ensemble_weights(
                runner, ctok, toks, cats_mmap, offs, val_doc_ids,
                rank=rank, world=world, smoke_mode=smoke_mode,
            )
            if bool(args.cal_id_inv_tau):
                cal_m_it, cal_e_it, id_inv_tau_info = EU.calibrate_dual_id_inv_tau(
                    runner, ctok, toks, cats_mmap, offs, val_doc_ids,
                    ens_weights=ens_weights,
                    ens_temps=ens_temps,
                    ens_beta_geom=ens_beta_geom,
                    rank=rank,
                    world=world,
                    repo_ids=repo_ids,
                    prior_n=float(args.cal_id_prior_n),
                    rcap=float(args.cal_id_rcap),
                    smoke_mode=smoke_mode,
                )
                if cal_m_it is not None or cal_e_it is not None:
                    id_inv_tau_file = "id_inv_tau.pt"
                    if rank == 0:
                        try:
                            torch.save(
                                {
                                    "member_id_inv_tau": cal_m_it,
                                    "ens_id_inv_tau": cal_e_it,
                                    "prior_n": float(args.cal_id_prior_n),
                                },
                                os.path.join(args.out, id_inv_tau_file),
                            )
                        except BaseException:
                            traceback.print_exc()
                            id_inv_tau_file = ""
            del runner, models_inf
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if rank == 0:
            try:
                m0 = member_results[0]
                cfg_out = {
                    "model": m0["model"],
                    "tokenizer_path": tok_src_path,
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "tok_fit_s": round(t_tok_fit, 2),
                        "retok_s": round(retok_stats["retok_s"], 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "triton_trunk": bool(M.TK._HAS_TRITON),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "group_b": groupb_stats,
                        "extra_data": (
                            {
                                **ES.summarize_extra_dir(extra_dir),
                                "rank0_error": extra_streamer.summary().get("error") if extra_streamer is not None else None,
                            }
                            if extra_dir
                            else {"enabled": False}
                        ),
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "members": [mr["summary"] for mr in member_results],
                        "ensemble_cal": ens_info,
                        "id_inv_tau_cal": id_inv_tau_info,
                    },
                }
                if n_ens >= 2:
                    cfg_out["ensemble"] = {
                        "weights": [float(w) for w in ens_weights],
                        "temps": [float(t) for t in ens_temps],
                        "beta_geom": float(ens_beta_geom),
                        "members": [
                            {
                                "model": mr["model"],
                                "weights_file": mr["weights_file"],
                            }
                            for mr in member_results
                        ],
                    }
                    if id_inv_tau_file:
                        cfg_out["ensemble"]["id_inv_tau_file"] = id_inv_tau_file
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                tot_steps = sum(mr["summary"]["steps"] for mr in member_results)
                tot_toks = sum(mr["summary"]["total_tokens"] for mr in member_results)
                print(
                    f"[done] ensemble={n_ens} total_steps={tot_steps} total_toks={tot_toks/1e9:.3f}B "
                    f"wall={time.perf_counter()-t_wall0:.1f}s ens={ens_info}",
                    flush=True,
                )
            except BaseException:
                traceback.print_exc()
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_streamer is not None:
            extra_streamer.close(cleanup=False)
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if rank == 0 and extra_dir:
            ES.remove_extra_dir(extra_dir)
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
