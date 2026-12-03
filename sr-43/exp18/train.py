"""Inkling 2 Mini (1-pass unlooped) + Fourier-FA3 + Block AttnRes + SublayerScale + Boundary8 LexMix
+ `IsoHomoCopyTikTok` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ ZeRO-1 `ShardedInklingMuonH` + DualSurface + RowEq-AdamH + GoldenPartTile + WSD + AdamC + Readout-Side `HydraOut234` (`sr-43/exp17`).
"""
import os

# Compliance Fix #5 (#8d593a2): Unconditionally isolate per-rank /tmp JIT caches BEFORE `import torch` / `triton`
# (`judge.py` pre-sets shared paths, so `setdefault` is a no-op!)
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
for _ek, _sub in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
):
    _prev = os.environ.get(_ek, "").strip()
    if _prev:
        os.environ[_ek] = os.path.join(_prev, f"r{_local_rank_env}")
    else:
        os.environ[_ek] = f"{_jit_root}/{_sub}"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")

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
import extra_stream as ES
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
    ap.add_argument("--lr_mult", type=float, default=0.86)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,-1,1024,2048,4096,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--arch", type=str, default="inkling_2_mini", choices=["inkling_2_mini"])
    ap.add_argument("--num_passes", type=int, default=1)
    ap.add_argument("--core_start", type=int, default=3)
    ap.add_argument("--core_end", type=int, default=9)
    ap.add_argument("--attn_res_block", type=int, default=6)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--attn_mode", type=str, default="fourier", choices=["split_band", "fourier"])
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--use_sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--canon_d_lr_scale", type=float, default=3.0)
    ap.add_argument("--full_attn_offset", type=int, default=5)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--use_hydra_out", type=int, default=1)
    ap.add_argument("--hydra_dim", type=int, default=64)
    ap.add_argument("--hydra_gate_init", type=float, default=0.25)
    ap.add_argument("--hydra_canon_ids", type=int, default=1)
    ap.add_argument("--lexmix_mode", type=str, default="none")
    ap.add_argument("--lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--repo_norm_q", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--mlp_dim", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=6)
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
    # Within-Repo PPS (`sr37`) or Target-Matched Stratified Anti-Repetition Sampling (`tmsars`) + Proportional ArgDense Windowing
    ap.add_argument("--sampler_mode", type=str, default="tmsars", choices=["tmsars", "sr37"])
    ap.add_argument("--win_mode", type=str, default="prop_argdense", choices=["auto", "sr37", "adaptive_jitter", "golden_part", "argdense", "prop_argdense"])
    ap.add_argument("--arg_prop_gamma", type=float, default=2.0)
    ap.add_argument("--arg_prop_alpha", type=float, default=0.02)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--tmsars_res0_rel", type=float, default=0.12)
    ap.add_argument("--tmsars_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--tmsars_dup_rel", type=float, default=0.35)
    ap.add_argument("--tmsars_repo_alpha", type=float, default=0.25)
    ap.add_argument("--tmsars_bottleneck_cap", type=float, default=0.92)
    ap.add_argument("--tmsars_ctx_warmup", type=int, default=4096)
    ap.add_argument("--tmsars_cooldown_frac", type=float, default=0.78)
    ap.add_argument("--tmsars_cooldown_res0", type=float, default=0.10)
    ap.add_argument("--tmsars_cooldown_scale", type=float, default=0.58)
    ap.add_argument("--holdout_res1_only", type=int, default=1)
    ap.add_argument("--sub10_repo_filter", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=300.0)
    # Zero-Idle Parallel Curated `/data/train/extra/` Curriculum (2026-12-02)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_subsets", type=str, default="auto")
    ap.add_argument("--extra_s3_subsets", type=str, default="auto")
    ap.add_argument("--extra_tier_weights", type=str, default="auto")
    ap.add_argument("--extra_sub_strides", type=str, default="auto")
    ap.add_argument("--extra_oh_norm", type=int, default=1)
    ap.add_argument("--extra_max_toks_per_sub", type=int, default=240000000)
    ap.add_argument("--extra_flush_toks", type=int, default=20000000)
    ap.add_argument("--extra_frac_s2", type=float, default=0.52)
    ap.add_argument("--extra_frac_s3", type=float, default=0.20)
    ap.add_argument("--extra_frac_s4", type=float, default=0.00)
    ap.add_argument("--extra_phase2_frac", type=float, default=0.22)
    ap.add_argument("--extra_phase3_frac", type=float, default=0.58)
    ap.add_argument("--extra_phase4_frac", type=float, default=0.75)
    ap.add_argument("--extra_epoch_gate", type=int, default=1)
    ap.add_argument("--extra_epoch_floor", type=float, default=1.00)
    ap.add_argument("--extra_epoch_full", type=float, default=2.20)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_macro_k", type=int, default=4)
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
    # Group B Pure-Static Anti-Memorization + DualSurface + AIR + AdamC Defaults (test_time_adaptation=false)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.02)
    ap.add_argument("--surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_mass", type=float, default=4.0)
    ap.add_argument("--head_bias_repo_balance", type=int, default=1)
    ap.add_argument("--lr_sched", type=str, default="wsd", choices=["wsd", "air"])
    ap.add_argument("--air_alpha", type=float, default=0.125)
    ap.add_argument("--adamc", type=int, default=1)
    ap.add_argument("--extra_excl_nonsub10", type=int, default=0)
    ap.add_argument("--extra_mask_empty_args", type=int, default=1)
    ap.add_argument("--extra_prompt_dedup", type=int, default=1)
    ap.add_argument("--extra_drop_tc_loops", type=int, default=1)
    ap.add_argument("--temp_cal", type=int, default=1)
    ap.add_argument("--eb_id_tau", type=int, default=1)
    ap.add_argument("--eb_rcap", type=float, default=8.0)
    ap.add_argument("--eb_prior_n", type=float, default=64.0)
    ap.add_argument("--eb_beta_min", type=float, default=0.45)
    ap.add_argument("--eb_beta_max", type=float, default=1.65)
    ap.add_argument("--swa_k", type=int, default=64)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--swa_tail_start", type=float, default=0.92)
    ap.add_argument("--pema_k", type=int, default=64)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=4.50)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--post_reserve_s", type=float, default=60.0)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--m1_layers", type=int, default=18)
    ap.add_argument("--m1_hidden", type=int, default=1280)
    ap.add_argument("--m1_mlp_dim", type=int, default=3840)
    ap.add_argument("--m1_heads", type=int, default=20)
    ap.add_argument("--m1_kv_heads", type=int, default=4)
    ap.add_argument("--m1_head_dim", type=int, default=64)
    ap.add_argument("--m1_attn_res_block", type=int, default=-1)
    ap.add_argument("--m1_full_attn_offset", type=int, default=-1)
    ap.add_argument("--m1_checkpoint_loop", type=int, default=-1)
    ap.add_argument("--m1_window_schedule", type=str, default="1024,4096,-1,2048,8192,-1")
    ap.add_argument("--m1_seed_delta", type=int, default=1337)
    ap.add_argument("--m1_frac", type=float, default=0.333)
    ap.add_argument("--m1_lr_mult", type=float, default=0.0)
    ap.add_argument("--m2_arch", type=str, default="inkling_2_mini", choices=["inkling_2_mini"])
    ap.add_argument("--m2_layers", type=int, default=16)
    ap.add_argument("--m2_hidden", type=int, default=1280)
    ap.add_argument("--m2_mlp_dim", type=int, default=3840)
    ap.add_argument("--m2_heads", type=int, default=20)
    ap.add_argument("--m2_kv_heads", type=int, default=4)
    ap.add_argument("--m2_head_dim", type=int, default=64)
    ap.add_argument("--m2_num_passes", type=int, default=1)
    ap.add_argument("--m2_core_start", type=int, default=0)
    ap.add_argument("--m2_core_end", type=int, default=0)
    ap.add_argument("--m2_attn_res_block", type=int, default=4)
    ap.add_argument("--m2_full_attn_offset", type=int, default=3)
    ap.add_argument("--m2_checkpoint_loop", type=int, default=0)
    ap.add_argument("--m2_sliding_window", type=int, default=1024)
    ap.add_argument("--m2_window_schedule", type=str, default="")
    ap.add_argument("--m2_seed_delta", type=int, default=2777)
    ap.add_argument("--m2_frac", type=float, default=0.333)
    ap.add_argument("--m2_lr_mult", type=float, default=0.0)
    ap.add_argument("--target_train_wall", type=float, default=8400.0)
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
        with pa.input_stream(file_path, compression="gzip") as s:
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
    ml = re_lang.search(hdr)
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lg = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ").lower() if ml else ""
    ts = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ").lower() if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lg}\t{ts}\n")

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
                lg = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").lower()
                ts = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ").lower()
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\t{ts}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lg = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").lower()
        ts = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ").lower()
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\t{ts}\n")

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
    sys_macro_k: int = 4,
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

    # Compress up to `sys_macro_k` exact frequent system prompt bodies (sr-53/system-body-token@d0609844)
    bodies = []
    if int(sys_macro_k) > 0 and src_dec.eot_id is not None:
        sys_counts = collections.Counter()
        for idx in cand_idxs[:128]:
            lo, hi = map(int, src_offs[idx])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
        bodies = [body for body, n in sys_counts.most_common(int(sys_macro_k)) if n >= 4]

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
    # Cause N8 guard: only use `/dev/shm` for tiny <=512 MiB sub10 runs; full-corpus retok goes to disk-backed `/tmp`
    cands = ("/dev/shm", tempfile.gettempdir(), fallback_parent) if est_bytes <= (512 << 20) else (tempfile.gettempdir(), fallback_parent)
    for base in cands:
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
        try:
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
            total_src_toks = int(np.sum(src_offs[:, 1] - src_offs[:, 0])) if n_total else 0
            est_u16_bytes = int(total_src_toks * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = ["ok", tmp_dir, int(n_use), float(cal_mb_s)]
        except BaseException as exc_rt:
            import traceback as _tb_rt
            _tb_rt.print_exc()
            meta = [f"failed:{exc_rt!r}", None, 0, 0.0]
    else:
        meta = ["ok", None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[0] != "ok":
        raise RuntimeError(f"Rank-0 retokenize calibration failed: {meta[0]}")
    tmp_dir, n_use, cal_mb_s = meta[1], int(meta[2]), float(meta[3])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )

    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    my_prompt_hashes = set()
    collect_prompt_hashes = bool(getattr(args, "extra_prompt_dedup", 1))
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
                if collect_prompt_hashes:
                    h_u = ES.extract_first_user_prompt_crc32(s)
                    if h_u:
                        my_prompt_hashes.add(h_u)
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
        if collect_prompt_hashes:
            all_ph = [None] * world
            dist.all_gather_object(all_ph, list(my_prompt_hashes))
            train_prompt_hashes = set()
            for ph_part in all_ph:
                if ph_part:
                    train_prompt_hashes.update(ph_part)
        else:
            train_prompt_hashes = set()
    else:
        all_lens = [my_lens]
        train_prompt_hashes = my_prompt_hashes if collect_prompt_hashes else set()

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
        "n_prompt_hashes": int(len(train_prompt_hashes)),
    }, train_prompt_hashes


# --------- exact 9-category escape-aware prequential + hindsight copy-source tagger (`merged_cats.u8`)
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

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, mask_empty_args: bool = False) -> np.ndarray:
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
                    if mask_empty_args:
                        arg_spans = [
                            (m.start(1), m.end(1))
                            for m in ARGS_B.finditer(b_raw, pos)
                            if b_raw[m.start(1):m.end(1)].strip() != b"{}"
                        ]
                    else:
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


def _unpack_meta(meta, N: int):
    if meta is None:
        return np.full(N, -1, dtype=np.int8), [""] * N, [""] * N, [""] * N, [""] * N
    if len(meta) >= 5:
        return meta[0], meta[1], meta[2], meta[3], meta[4]
    return meta[0], meta[1], meta[2], [""] * N, [""] * N


def pick_unseen_holdout_docs(
    offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int,
    res1_only: bool = True,
):
    """Picks up to `k_holdout` singleton-repo (preferring `resolved=1` when `res1_only`) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    singletons = []
    if meta is not None:
        res_arr, repos, _, _, _ = _unpack_meta(meta, n)
        rc = collections.Counter(r for r in repos if r)
        if res1_only and np.any(res_arr == 1):
            singletons = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and int(res_arr[i]) == 1 and min_l <= lens[i] <= max_l
            ]
        if len(singletons) < k_holdout:
            # Hold out whole small repos (2 <= count <= 4) preferring resolved=1 repos so train & holdout remain 100% repo-disjoint
            seen = set(singletons)
            by_repo = collections.defaultdict(list)
            for i in range(n):
                r = repos[i]
                if r and 2 <= rc[r] <= 4:
                    by_repo[r].append(i)
            rng_r = np.random.default_rng((seed, 271829))
            small_repos = sorted(by_repo.keys())
            rng_r.shuffle(small_repos)
            small_repos.sort(
                key=lambda r: (
                    -sum(1 for j in by_repo[r] if int(res_arr[j]) == 1 and min_l <= lens[j] <= max_l),
                    rc[r],
                )
            )
            picked = list(singletons)
            for r in small_repos:
                if len(picked) >= k_holdout:
                    break
                docs_r = by_repo[r]
                if len(picked) + len(docs_r) <= k_holdout + 2:
                    for j in docs_r:
                        if j not in seen:
                            seen.add(j)
                            picked.append(j)
            if len(picked) >= k_holdout:
                return sorted(int(x) for x in picked)
            singletons = picked
        if len(singletons) < k_holdout:
            seen = set(singletons)
            more = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and i not in seen
            ]
            singletons.extend(more)

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen = set(singletons)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen]
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        seen = set(singletons)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in seen]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    return sorted(int(x) for x in singletons[:k_holdout])


def pick_matched_train_probe_docs(
    offs: np.ndarray, meta, holdout_set: set, k_probe: int, seed: int, seq_len: int,
):
    """Picks `k_probe` seen-training `resolved=1` docs length-matched to holdout for paired train-vs-val memorization tracking."""
    n = len(offs)
    if k_probe <= 0 or n < 8:
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    res_arr, _, _, _, _ = _unpack_meta(meta, n)
    has_res1 = bool(np.any(res_arr == 1))
    cands = [
        i for i in range(n)
        if i not in holdout_set and min_l <= lens[i] <= max_l and ((not has_res1) or int(res_arr[i]) == 1)
    ]
    if len(cands) < k_probe:
        seen = set(cands)
        cands.extend(i for i in range(n) if i not in holdout_set and i not in seen and lens[i] >= min_l)
    if not cands:
        return []
    rng = np.random.default_rng((seed, 314159))
    rng.shuffle(cands)
    return sorted(int(x) for x in cands[:k_probe])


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
        res_arr, repos, insts, _, _ = _unpack_meta(meta, N)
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

    repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
    mean_q = repo_num / np.maximum(repo_toks, 1.0)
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
        "mode": "sr37",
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


def _effective_doc_tokens(lens: np.ndarray, T: int, win_mode: str, one_win_per_sess: bool, ctx_warmup: int) -> np.ndarray:
    if win_mode == "golden_part":
        return np.maximum(lens.astype(np.float64), 1.0)
    if win_mode == "adaptive_jitter":
        warm_eff = min(max(0, int(ctx_warmup)), max(1, T // 8))
        stride_eff = max(1, T - warm_eff)
        eff = np.empty(len(lens), dtype=np.float64)
        for i, n in enumerate(lens):
            ni = int(n)
            if ni <= T:
                eff[i] = float(max(1, ni))
            else:
                k_win = 1 + max(0, (ni - T + stride_eff // 2) // stride_eff)
                eff[i] = float(k_win * T)
        return eff
    if one_win_per_sess:
        return np.maximum(np.minimum(lens, T).astype(np.float64), 1.0)
    return np.maximum(lens.astype(np.float64), 1.0)


def compute_selection_plan_tmsars(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    win_mode: str,
    one_win_per_sess: bool,
    ctx_warmup: int,
    res0_rel: float,
    res1_dup_rel: float,
    dup_rel: float,
    repo_alpha: float,
    bottleneck_cap: float,
    epoch_scale: float = 1.0,
):
    """Target-Matched Stratified Anti-Repetition Sampling (`TM-SARS`), strictly on `/data/train` non-holdout docs."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"mode": "tmsars", "n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = _effective_doc_tokens(lens, T, win_mode, one_win_per_sess, ctx_warmup)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)
    n_train = max(1, N - int(is_hold.sum()))

    res_arr, repos, insts, langs, srcs = _unpack_meta(meta, N)
    non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
    use_repo = (len(non_empty_r) >= int(0.5 * n_train)) and (len(set(non_empty_r)) >= 4)
    valid_r = (res_arr >= 0) & (~is_hold)
    p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
    use_res = (int(valid_r.sum()) >= int(0.5 * n_train)) and (0.05 < p_res1 < 0.95)
    non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
    use_inst = (len(non_empty_i) >= int(0.5 * n_train)) and (len(set(non_empty_i)) < len(non_empty_i))
    non_empty_l = [x for i, x in enumerate(langs) if x and not is_hold[i]]
    use_lang = (len(non_empty_l) >= int(0.5 * n_train)) and (len(set(non_empty_l)) >= 2)
    non_empty_s = [x for i, x in enumerate(srcs) if x and not is_hold[i]]
    use_src = (len(non_empty_s) >= int(0.5 * n_train)) and (len(set(non_empty_s)) >= 2)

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

    # Deduplicate same instance_id (prefer resolved=1 and median-length trajectory as primary)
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
        use_inst = len(by_inst) < n_train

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

    # Build (language, task_source) strata
    strata = collections.defaultdict(list)
    for i in range(N):
        if is_hold[i]:
            continue
        lk = langs[i] if (use_lang and langs[i]) else "__all__"
        sk = srcs[i] if (use_src and srcs[i]) else "__all__"
        strata[(lk, sk)].append(i)

    # Empirical target distribution T_s from resolved=1 sessions (strictly on /data/train non-holdout)
    res1_toks_s = {}
    avail_toks_s = {}
    for skey, idxs in strata.items():
        idx_a = np.asarray(idxs, dtype=np.int64)
        avail_toks_s[skey] = float(eff_L_train[idx_a].sum())
        if use_res:
            r1_mask = (res_arr[idx_a] == 1)
            res1_toks_s[skey] = float(eff_L_train[idx_a[r1_mask]].sum())
        else:
            res1_toks_s[skey] = avail_toks_s[skey]

    tot_res1 = sum(res1_toks_s.values())
    if tot_res1 <= 0.0:
        T_s = {skey: avail_toks_s[skey] / max(1.0, sum(avail_toks_s.values())) for skey in strata}
    else:
        T_s = {skey: res1_toks_s[skey] / tot_res1 for skey in strata}

    # Closed-form bottleneck epoch sizing using major strata (T_s >= 0.02) so tiny rare strata cannot starve Python
    cap = float(np.clip(bottleneck_cap, 0.25, 0.995))
    major_ratios = [cap * avail_toks_s[skey] / ts for skey, ts in T_s.items() if ts >= 0.02 and avail_toks_s[skey] > 0.0]
    if not major_ratios:
        major_ratios = [cap * avail_toks_s[skey] / ts for skey, ts in T_s.items() if ts > 0.0 and avail_toks_s[skey] > 0.0]
    E_target = (min(major_ratios) if major_ratios else float(eff_L_train.sum())) * float(np.clip(epoch_scale, 0.10, 1.0))

    # Within-stratum gentle repo de-concentration + quality score (NO division by mean_q[repo]!)
    p_inc = np.zeros(N, dtype=np.float32)
    for skey, idxs in strata.items():
        ts = T_s.get(skey, 0.0)
        avail_s = avail_toks_s[skey]
        if ts <= 0.0 or avail_s <= 0.0:
            continue
        target_s = min(E_target * ts, cap * avail_s)
        idx_a = np.asarray(idxs, dtype=np.int64)
        eff_s = eff_L_train[idx_a]

        q_s = np.ones(len(idx_a), dtype=np.float64)
        if use_res:
            is_r0 = (res_arr[idx_a] == 0)
            q_s[is_r0] *= float(res0_rel)
            if use_inst:
                is_dup = ~is_prim[idx_a]
                q_s[is_dup & (~is_r0)] *= float(res1_dup_rel)
                q_s[is_dup & is_r0] *= float(dup_rel)
        elif use_inst:
            q_s[~is_prim[idx_a]] *= float(dup_rel)

        if use_repo and repo_alpha > 0.0:
            rids_s = repo_ids[idx_a]
            uniq_r, inv_r = np.unique(rids_s, return_inverse=True)
            rt_s = np.bincount(inv_r, weights=eff_s, minlength=len(uniq_r))
            med_rt_s = float(np.median(rt_s[rt_s > 0])) if np.any(rt_s > 0) else 1.0
            rw_s = np.clip((np.maximum(rt_s, 1.0) / max(1.0, med_rt_s)) ** (-float(repo_alpha)), 0.35, 2.0)
            score_s = q_s * rw_s[inv_r]
        else:
            score_s = q_s

        if target_s >= 0.995 * avail_s:
            p_s = np.ones(len(idx_a), dtype=np.float64)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score_s) * eff_s)) < target_s:
                    lo = mid
                else:
                    hi = mid
            p_s = np.minimum(1.0, 0.5 * (lo + hi) * score_s)
        p_inc[idx_a] = p_s.astype(np.float32)

    p_inc[is_hold] = 0.0
    exp_toks = p_inc.astype(np.float64) * eff_L_train
    tot_exp = max(1.0, float(exp_toks.sum()))
    lang_real = collections.defaultdict(float)
    src_real = collections.defaultdict(float)
    for i in range(N):
        if is_hold[i]:
            continue
        lang_real[langs[i] or "__all__"] += float(exp_toks[i])
        src_real[srcs[i] or "__all__"] += float(exp_toks[i])
    res1_real = float(exp_toks[(~is_hold) & (res_arr == 1)].sum()) / tot_exp if use_res else 1.0

    stats = {
        "mode": "tmsars",
        "win_mode": str(win_mode),
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(float(eff_L_train.sum()) / 1e9, 4),
        "exp_kept_B": round(tot_exp / 1e9, 4),
        "res1_tok_share": round(res1_real, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "use_lang": bool(use_lang),
        "use_src": bool(use_src),
        "n_strata": int(len(strata)),
        "n_repos_tot": int(n_repos),
        "lang_shares": {k: round(v / tot_exp, 4) for k, v in sorted(lang_real.items(), key=lambda kv: -kv[1])[:8]},
        "src_shares": {k: round(v / tot_exp, 4) for k, v in sorted(src_real.items(), key=lambda kv: -kv[1])[:4]},
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(
        self,
        p_inc: np.ndarray,
        repo_ids: np.ndarray,
        holdout_set: set,
        seed: int,
        force_one_per_repo: bool = True,
    ):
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
            u0 = float(rng.random())
            if force_one_per_repo:
                always_list.append(grp[0])
                rem_grp = grp[1:]
            else:
                rem_grp = grp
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


def build_arg_block_psum(cats_mmap: np.ndarray, block: int = 256) -> np.ndarray:
    """Fast chunked block-256 prefix sum of `<tool_args>` (`cats 6|7`) for O(1) ArgDense window scoring."""
    n = int(len(cats_mmap))
    n_blk = (n + block - 1) // block
    blk_cnt = np.zeros(n_blk, dtype=np.int32)
    chunk_blks = 65536
    chunk_toks = chunk_blks * block
    for off in range(0, n, chunk_toks):
        hi = min(n, off + chunk_toks)
        ch = np.asarray(cats_mmap[off:hi], dtype=np.uint8)
        m = (ch == 6) | (ch == 7)
        b0 = off // block
        full = (len(m) // block) * block
        if full > 0:
            nb = full // block
            blk_cnt[b0:b0 + nb] = m[:full].reshape(nb, block).sum(axis=1, dtype=np.int32)
            b0 += nb
        if full < len(m):
            blk_cnt[b0] = int(m[full:].sum())
    psum = np.empty(n_blk + 1, dtype=np.int32)
    psum[0] = 0
    np.cumsum(blk_cnt, out=psum[1:])
    return psum


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    win_mode: str = "sr37",
    arg_blk_psum: np.ndarray = None,
    argdense_k: int = 3,
    arg_prop_gamma: float = 2.0,
    arg_prop_alpha: float = 0.02,
):
    """Packs `<=T` sessions intact and `>T` sessions via power-sharpened Weyl QMC `prop_argdense`, `argdense`, `golden_part`, `adaptive_jitter`, or `sr37`."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    warm_aj = min(max(0, int(ctx_warmup)), max(1, T // 8))
    stride_aj = max(1, T - warm_aj)
    k_ad = max(1, int(argdense_k))
    gamma_p = max(0.0, float(arg_prop_gamma))
    alpha_p = max(0.0, float(arg_prop_alpha))
    phi_qmc = 0.6180339887498949
    n_psum = int(len(arg_blk_psum)) - 1 if arg_blk_psum is not None else 0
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
        elif win_mode == "prop_argdense":
            max_lo = n - T
            hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if sess_hashes is not None else ((s_idx * 2654435761) & 0xFFFFFFFF)
            warm_ad = min(max(0, int(ctx_warmup)), T // 4)
            h_mix1 = ((hv ^ ((int(epoch) * 2246822519 + 3266489917) & 0xFFFFFFFF)) * 2654435761) & 0xFFFFFFFF
            if arg_blk_psum is not None and n_psum > 0 and max_lo > 0:
                cands = np.arange(0, max_lo + 1, 256, dtype=np.int64)
                if int(cands[-1]) < max_lo:
                    cands = np.append(cands, max_lo)
                sf_arr = np.where(cands == 0, 0, np.minimum(cands, warm_ad))
                b_a = np.minimum(n_psum, (slo + cands + sf_arr) >> 8)
                b_b = np.minimum(n_psum, (slo + cands + T) >> 8)
                n_args = (arg_blk_psum[b_b] - arg_blk_psum[b_a]).astype(np.float64)
                if gamma_p == 1.0:
                    w_raw = n_args
                elif gamma_p == 2.0:
                    w_raw = n_args * n_args
                else:
                    w_raw = np.power(np.maximum(0.0, n_args), gamma_p)
                mean_w = float(w_raw.mean())
                if mean_w > 0.0:
                    w = w_raw + alpha_p * mean_w
                    cdf = np.cumsum(w)
                    h_base = ((hv ^ 0x9E3779B9) * 2654435761) & 0xFFFFFFFF
                    u0 = float(h_base) / 4294967296.0
                    u_qmc = (u0 + float(int(epoch)) * phi_qmc) % 1.0
                    u = u_qmc * float(cdf[-1])
                    pick_i = min(len(cands) - 1, int(np.searchsorted(cdf, u, side="right")))
                else:
                    pick_i = int((h_mix1 * len(cands)) >> 32)
                base_lo = int(cands[pick_i])
                jit_hi = min(255, max_lo - base_lo)
                if jit_hi > 0:
                    h_mix2 = ((h_mix1 ^ 0x9E3779B9) * 2246822519) & 0xFFFFFFFF
                    lo = base_lo + int((h_mix2 * (jit_hi + 1)) >> 32)
                else:
                    lo = base_lo
            else:
                lo = int((h_mix1 * (max_lo + 1)) >> 32)
            sf = 0 if lo == 0 else min(lo, warm_ad)
            full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
        elif win_mode == "argdense":
            max_lo = n - T
            hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if sess_hashes is not None else ((s_idx * 2654435761) & 0xFFFFFFFF)
            warm_ad = min(max(0, int(ctx_warmup)), T // 4)
            best_lo = 0
            best_sf = 0
            best_score = -1
            for j in range(k_ad):
                h_mix = ((hv ^ ((int(epoch) * 2246822519 + j * 3266489917) & 0xFFFFFFFF)) * 2654435761) & 0xFFFFFFFF
                lo = int((h_mix * (max_lo + 1)) >> 32)
                sf = 0 if lo == 0 else min(lo, warm_ad)
                if arg_blk_psum is not None and n_psum > 0:
                    b_a = min(n_psum, (slo + lo + sf) >> 8)
                    b_b = min(n_psum, (slo + lo + T) >> 8)
                    sc = int(arg_blk_psum[b_b]) - int(arg_blk_psum[b_a])
                else:
                    sc = 0
                if sc > best_score:
                    best_score = sc
                    best_lo = lo
                    best_sf = sf
            full_bins.append([(s_idx, slo + best_lo, slo + best_lo + T, best_sf)])
        elif win_mode == "golden_part":
            warm_p = min(max(128, int(ctx_warmup), T // 8), T // 4)
            full_bins.append([(s_idx, slo, slo + T, 0)])
            cur = T
            hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if sess_hashes is not None else ((s_idx * 2654435761) & 0xFFFFFFFF)
            max_shift = min(max(0, S - warm_p), max(0, n - T - warm_p))
            if int(epoch) >= 1 and max_shift > 0:
                phi_frac = ((int(epoch) * GoldenEpochResampler.PHI) + (hv / 4294967296.0)) % 1.0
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
        elif win_mode == "adaptive_jitter":
            k_win = 1 + max(0, (n - T + stride_aj // 2) // stride_aj)
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            u_ep = ((float(hv) * GoldenEpochResampler.PHI) + float(epoch) * GoldenEpochResampler.PHI) % 1.0
            max_lo = n - T
            if k_win == 1:
                lo = 0 if (epoch == 0 and (hv % 2 == 0)) else int(round(u_ep * max_lo))
                sf = 0 if lo == 0 else min(lo, warm_aj)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
            else:
                jitter_span = max(0, min(stride_aj // 3, max_lo // max(2, k_win)))
                for j in range(k_win):
                    base_lo = int(round(j * (float(max_lo) / float(k_win - 1))))
                    if epoch > 0 and 0 < j < k_win - 1 and jitter_span > 0:
                        u_j = (u_ep + float(j) * GoldenEpochResampler.PHI) % 1.0
                        lo = max(0, min(max_lo, base_lo + int(round((u_j - 0.5) * 2.0 * jitter_span))))
                    else:
                        lo = base_lo
                    sf = 0 if lo == 0 else min(lo, warm_aj)
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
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
        for seg in segs:
            L = seg[2] - seg[1]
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
    win_mode: str = "sr37",
    arg_blk_psum: np.ndarray = None,
    argdense_k: int = 3,
    arg_prop_gamma: float = 2.0,
    arg_prop_alpha: float = 0.02,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch, win_mode=win_mode,
                arg_blk_psum=arg_blk_psum, argdense_k=argdense_k,
                arg_prop_gamma=arg_prop_gamma, arg_prop_alpha=arg_prop_alpha,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch, win_mode=win_mode,
                        arg_blk_psum=arg_blk_psum, argdense_k=argdense_k,
                        arg_prop_gamma=arg_prop_gamma, arg_prop_alpha=arg_prop_alpha,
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


def assemble_and_tag_bin_fast(toks_sources, cats_sources, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) multi-source bin assembly reading pre-tagged `cats_sources` (`100%` bit-exact)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    multi = isinstance(toks_sources, (list, tuple))
    pos = 0
    for seg in segs:
        if len(seg) == 5:
            s_idx, a_lo, a_hi, sf, src_id = seg
        else:
            s_idx, a_lo, a_hi, sf = seg
            src_id = 0
        t_arr = toks_sources[src_id] if multi else toks_sources
        c_arr = cats_sources[src_id] if multi else cats_sources
        L = a_hi - a_lo
        ids[pos:pos + L] = t_arr[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = c_arr[a_lo + sf:a_hi]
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
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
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

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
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

                self._load_epoch(ep)
                if pos >= self.n_ep_steps:
                    ep += 1
                    pos = 0
                    self._load_epoch(ep)
                base = pos * self.B + self.lo
                for j in range(self.bl):
                    b_idx = int(self._perm[base + j])
                    ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                        self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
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

                item = (slot_idx, cu_len, mx)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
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




# --------------------- Clock-Fraction WSD / Geodesic-Integral-Matched AIR LR Schedule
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


# --------------------- Clock-Fraction WSD / Geodesic AIR + SDE Critical-Batch Scaling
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
    lr_sched: str = "wsd",
    air_alpha: float = 0.125,
):
    """Continuous clock-fraction WSD or Affine Inverse-square-Root (`AIR`, arXiv:2610.40362) LR decay
    (`q(u) = (1 + u / alpha)^(-1/2)`) + smooth SDE critical-batch compensation + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if lr_sched == "air":
            alpha_a = max(1e-4, float(air_alpha))
            q_u = (1.0 + cd_prog / alpha_a) ** (-0.5)
            q_1 = (1.0 + 1.0 / alpha_a) ** (-0.5)
            f_air = (q_u - q_1) / max(1e-8, 1.0 - q_1)
            wsd_f = min_lr_frac + (1.0 - min_lr_frac) * f_air
        else:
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
    extra_cache_dir = None
    loader = None
    extra_builder = None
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

        # 1. Fast `~1.5s` parallel `tokens.bin` repo extractor for `sub10` (100% parity with `sessions.jsonl.gz`),
        #    OR async streaming metadata scan on rank 0 overlapped with BPE fit + parallel retok on full `/data/train`
        pre_meta_result = None
        if args.sub10_repo_filter:
            t_sub0 = time.perf_counter()
            repos_f = ES.extract_repo_keys_parallel(src_toks, src_offs, src_dec, rank, world, use_ddp)
            n_full_src = len(src_offs)
            sub_idx = np.asarray(
                [
                    i for i, rk in enumerate(repos_f)
                    if rk and hashlib.sha1(str(rk).encode("utf-8")).hexdigest().endswith("0")
                ],
                dtype=np.int64,
            )
            if n_full_src >= 1000:
                assert len(sub_idx) >= 64, f"sub10_repo_filter matched only {len(sub_idx)}/{n_full_src} docs"
            elif len(sub_idx) < 32:
                sub_idx = np.arange(n_full_src, dtype=np.int64)
            sub_repos = [repos_f[int(i)] for i in sub_idx]
            sub_meta = (
                np.ones(len(sub_idx), dtype=np.int8),
                sub_repos,
                [""] * len(sub_idx),
                [""] * len(sub_idx),
                [""] * len(sub_idx),
            )
            meta_s_pre = time.perf_counter() - t_sub0
            pre_meta_result = (sub_meta, meta_s_pre, None)
            if rank == 0:
                n_sub_repos = len(set(r for r in sub_repos if r))
                sub_llama_m = float(np.sum(src_offs[sub_idx, 1] - src_offs[sub_idx, 0])) / 1e6
                print(
                    f"[sub10] fast tokens.bin sha1(repo_key) ends in '0': kept {len(sub_idx)}/{n_full_src} docs "
                    f"({100.0 * len(sub_idx) / max(1, n_full_src):.2f}%), {n_sub_repos} repos, "
                    f"{sub_llama_m:.2f}M src_toks (extract_s={meta_s_pre:.2f}s)",
                    flush=True,
                )
            src_offs = np.ascontiguousarray(src_offs[sub_idx])
            meta_scanner = None
        else:
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        pre_hold_src = set()

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `4200 x 4K` + `10% <tool_call>`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        tok_status = "ok"
        if rank == 0:
            try:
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
                    sys_macro_k=args.sys_macro_k,
                )
                ctok.save(tok_out_tmp)
            except BaseException as exc_tk:
                import traceback as _tb_tk
                _tb_tk.print_exc()
                tok_status = f"failed:{exc_tk!r}"
        if use_ddp:
            tk_box = [tok_status]
            dist.broadcast_object_list(tk_box, src=0)
            tok_status = tk_box[0]
        if tok_status != "ok":
            raise RuntimeError(f"Rank-0 tokenizer fit failed: {tok_status}")
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats, train_prompt_hashes = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Selection Plan (`tmsars` or `sr37`) + Unseen Holdout Split
        eff_win_mode = ("prop_argdense" if args.sampler_mode == "tmsars" else "sr37") if args.win_mode == "auto" else args.win_mode
        eff_ctx_warmup = int(args.tmsars_ctx_warmup) if eff_win_mode in ("adaptive_jitter", "golden_part", "argdense", "prop_argdense") else int(args.ctx_warmup)
        arg_blk_psum = build_arg_block_psum(cats_mmap, block=256) if eff_win_mode in ("argdense", "prop_argdense") else None
        force_one_per_repo = (args.sampler_mode == "sr37")

        if rank == 0:
            try:
                if pre_meta_result is not None:
                    raw_meta, meta_s, meta_err = pre_meta_result
                else:
                    raw_meta, meta_s, meta_err = meta_scanner.join()
                full_all_repos = set()
                full_res1_repos = set()
                if raw_meta is not None:
                    res_f0, repos_f0, _, _, _ = _unpack_meta(raw_meta, len(src_offs))
                    for d_f in range(len(repos_f0)):
                        rk_f = str(repos_f0[d_f]).lower() if repos_f0[d_f] else ""
                        if rk_f:
                            full_all_repos.add(rk_f)
                            if res_f0 is not None and d_f < len(res_f0) and int(res_f0[d_f]) == 1:
                                full_res1_repos.add(rk_f)
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full, langs_full, srcs_full = _unpack_meta(raw_meta, len(src_offs))
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (
                        res_full[idx_np],
                        [repos_full[int(i)] for i in idx_np],
                        [insts_full[int(i)] for i in idx_np],
                        [langs_full[int(i)] for i in idx_np],
                        [srcs_full[int(i)] for i in idx_np],
                    )
                else:
                    meta = raw_meta
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                smoke_mode = 0 < args.max_steps <= 16
                need_holdout = bool(args.swa_k > 0 or args.pema_k > 0 or args.ensemble > 1 or args.holdout_docs > 0)
                if need_holdout:
                    k_hold = int(args.holdout_docs)
                    if args.sub10_repo_filter:
                        k_hold = min(k_hold, 24)
                    if smoke_mode:
                        k_hold = min(10, max(4, len(offs) // 12))
                else:
                    k_hold = 0
                holdout_docs = pick_unseen_holdout_docs(
                    offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len,
                    res1_only=bool(args.holdout_res1_only),
                )
                holdout_set = set(holdout_docs)
                train_probe_docs = pick_matched_train_probe_docs(
                    offs, meta, holdout_set,
                    k_probe=(4 if smoke_mode else 32),
                    seed=args.seed,
                    seq_len=args.seq_len,
                )
                if args.sampler_mode == "tmsars":
                    p_inc, repo_ids, sel_stats = compute_selection_plan_tmsars(
                        offs, meta, prompt_hashes, holdout_set,
                        T=args.seq_len,
                        win_mode=eff_win_mode,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        ctx_warmup=eff_ctx_warmup,
                        res0_rel=args.tmsars_res0_rel,
                        res1_dup_rel=args.tmsars_res1_dup_rel,
                        dup_rel=args.tmsars_dup_rel,
                        repo_alpha=args.tmsars_repo_alpha,
                        bottleneck_cap=args.tmsars_bottleneck_cap,
                    )
                    if 0.0 < float(args.tmsars_cooldown_frac) < 1.0:
                        p_inc_cd, _, sel_stats_cd = compute_selection_plan_tmsars(
                            offs, meta, prompt_hashes, holdout_set,
                            T=args.seq_len,
                            win_mode=eff_win_mode,
                            one_win_per_sess=bool(args.one_win_per_sess),
                            ctx_warmup=eff_ctx_warmup,
                            res0_rel=args.tmsars_cooldown_res0,
                            res1_dup_rel=args.tmsars_res1_dup_rel,
                            dup_rel=args.tmsars_dup_rel,
                            repo_alpha=args.tmsars_repo_alpha,
                            bottleneck_cap=args.tmsars_bottleneck_cap,
                            epoch_scale=args.tmsars_cooldown_scale,
                        )
                        sel_stats["cooldown"] = {
                            "frac": float(args.tmsars_cooldown_frac),
                            "exp_kept_B": sel_stats_cd["exp_kept_B"],
                            "res1_tok_share": sel_stats_cd["res1_tok_share"],
                        }
                    else:
                        p_inc_cd = None
                else:
                    p_inc, repo_ids, sel_stats = compute_selection_plan(
                        offs, meta, prompt_hashes, holdout_set,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        tier_a_frac=args.tier_a_frac,
                        repo_alpha=args.repo_alpha,
                        res0_rel=args.res0_rel,
                        dup_rel=args.dup_rel,
                    )
                    sel_stats["win_mode"] = str(eff_win_mode)
                    p_inc_cd = None
                fit_doc_ids = list(holdout_docs)
                val_doc_ids = list(holdout_docs)
                train_doc_ids = [i for i in range(len(offs)) if i not in holdout_set]
                holdout_repos = []
                train_all_repos = []
                train_res1_repos = []
                if meta is not None and len(meta) >= 2 and meta[1] is not None:
                    hold_set_r = {str(meta[1][d]).lower() for d in holdout_docs if d < len(meta[1]) and meta[1][d]}
                    kept_r = {str(r).lower() for r in meta[1] if r}
                    if bool(args.sub10_repo_filter) and bool(args.extra_excl_nonsub10) and full_all_repos:
                        nonsub10_r = full_all_repos - kept_r
                        hold_set_r |= nonsub10_r
                        sel_stats["n_excl_nonsub10_repos"] = int(len(nonsub10_r))
                    holdout_repos = sorted(hold_set_r)
                    train_all_repos = sorted(full_all_repos if full_all_repos else kept_r)
                    train_res1_repos = sorted(full_res1_repos)
                plan_pkg = (
                    "ok", sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_docs,
                    p_inc, p_inc_cd, repo_ids, sel_stats, meta_s, meta_err,
                    holdout_repos, train_all_repos, train_res1_repos,
                )
            except BaseException as exc:
                import traceback as _tb_p
                _tb_p.print_exc()
                plan_pkg = ("failed", repr(exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if not plan_pkg or plan_pkg[0] != "ok":
            raise RuntimeError(f"Rank-0 setup plan failed: {plan_pkg[1] if plan_pkg else 'None'}")
        (
            _, sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, train_probe_docs,
            p_inc, p_inc_cd, repo_ids, sel_stats, meta_s, meta_err,
            holdout_repos, train_all_repos, train_res1_repos,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        holdout_repo_set = set(holdout_repos or ())
        train_all_repo_set = set(train_all_repos or ())
        train_res1_repo_set = set(train_res1_repos or ())
        smoke_mode = 0 < args.max_steps <= 16
        if rank == 0:
            print(
                f"[selection] sampler={args.sampler_mode} win={eff_win_mode} force_one_per_repo={force_one_per_repo} "
                f"stats={sel_stats} meta_s={meta_s:.1f}s meta_err={meta_err}",
                flush=True,
            )

        # 4b. Spawn zero-idle parallel multi-rank `/data/train/extra/` background stream+OpenHandsNorm+encode+tag workers
        resolved_extra_s3_subs = None
        resolved_extra_tier_w = None
        if int(args.use_extra):
            extra_dir = os.path.join(train_dir, "extra")
            ex_sub_modes = {}
            ex_discover_rep = []
            if str(args.extra_subsets).strip().lower() == "auto":
                if rank == 0:
                    try:
                        _auto_pack = ES.discover_extra_subsets(extra_dir, max_subsets=max(1, world))
                    except Exception:
                        import traceback as _tb
                        _tb.print_exc()
                        _auto_pack = ([], {}, {}, {}, [])
                else:
                    _auto_pack = None
                if use_ddp and world > 1:
                    _abox = [_auto_pack]
                    dist.broadcast_object_list(_abox, src=0)
                    _auto_pack = _abox[0] or ([], {}, {}, {}, [])
                ex_subs, _auto_tw, _auto_st, ex_sub_modes, ex_discover_rep = _auto_pack
                resolved_extra_s3_subs = (
                    list(ex_subs)
                    if str(args.extra_s3_subsets).strip().lower() == "auto"
                    else [s.strip() for s in str(args.extra_s3_subsets).split(",") if s.strip()]
                )
                resolved_extra_tier_w = (
                    dict(_auto_tw)
                    if str(args.extra_tier_weights).strip().lower() == "auto"
                    else ES.parse_kv_spec(args.extra_tier_weights, cast_fn=float)
                )
                sub_strides = (
                    dict(_auto_st)
                    if str(args.extra_sub_strides).strip().lower() == "auto"
                    else ES.parse_kv_spec(args.extra_sub_strides, cast_fn=int)
                )
            else:
                ex_subs = [s.strip() for s in str(args.extra_subsets).split(",") if s.strip()]
                resolved_extra_s3_subs = [s.strip() for s in str(args.extra_s3_subsets).split(",") if s.strip()]
                resolved_extra_tier_w = ES.parse_kv_spec(args.extra_tier_weights, cast_fn=float)
                sub_strides = ES.parse_kv_spec(args.extra_sub_strides, cast_fn=int)
            if os.path.isdir(extra_dir) and ex_subs:
                extra_cache_dir = ES.make_extra_cache_dir(args.out, rank, use_ddp, world)
                oh_sys_header = ""
                if int(args.extra_oh_norm):
                    try:
                        oh_sys_header = ES.extract_openhands_sys_header(src_toks, src_offs, src_dec) if rank == 0 else ""
                    except Exception:
                        import traceback as _tb
                        _tb.print_exc()
                        oh_sys_header = ""
                    if use_ddp and world > 1:
                        _hdr_box = [oh_sys_header]
                        dist.broadcast_object_list(_hdr_box, src=0)
                        oh_sys_header = _hdr_box[0] or ""
                extra_builder = ES.AsyncExtraCorpusBuilder(
                    extra_dir=extra_dir,
                    subsets=ex_subs,
                    ctok=ctok,
                    tagger_cls=ToolArgsTokenTagger,
                    tmp_dir=extra_cache_dir,
                    rank=rank,
                    world=world,
                    max_toks_per_sub=int(args.extra_max_toks_per_sub),
                    flush_every_toks=int(args.extra_flush_toks),
                    oh_norm=bool(args.extra_oh_norm),
                    oh_sys_header=oh_sys_header,
                    sub_strides=sub_strides,
                    holdout_repos=holdout_repo_set,
                    train_all_repos=train_all_repo_set,
                    train_res1_repos=train_res1_repo_set,
                    mask_empty_args=bool(args.extra_mask_empty_args),
                    smoke_mode=smoke_mode,
                    sub_modes=ex_sub_modes,
                    train_prompt_hashes=(train_prompt_hashes if bool(args.extra_prompt_dedup) else None),
                    drop_tc_loops=bool(args.extra_drop_tc_loops),
                )
                if rank == 0:
                    print(
                        f"[extra] spawned async builders dir={extra_dir} cache={extra_cache_dir} subsets={ex_subs} "
                        f"s3_subsets={resolved_extra_s3_subs} tier_w={resolved_extra_tier_w} r2_strides={sub_strides} "
                        f"auto_rep={ex_discover_rep} "
                        f"oh_norm={bool(args.extra_oh_norm)}(hdr={len(oh_sys_header)}B) holdout_excl={len(holdout_repo_set)} "
                        f"core_repos=(all={len(train_all_repo_set)},res1={len(train_res1_repo_set)}) "
                        f"frac=(s2={args.extra_frac_s2},s3={args.extra_frac_s3},s4={args.extra_frac_s4}) "
                        f"phases=(p2={args.extra_phase2_frac},p3={args.extra_phase3_frac},p4={args.extra_phase4_frac}) "
                        f"max_toks_per_sub={args.extra_max_toks_per_sub} flush={args.extra_flush_toks}",
                        flush=True,
                    )
            elif rank == 0:
                print(f"[extra] skipped: dir={extra_dir} missing or subsets empty", flush=True)

        resampler = GoldenEpochResampler(
            p_inc, repo_ids, holdout_set, seed=args.seed + 777, force_one_per_repo=force_one_per_repo
        )


        # Cause N8: release raw source tokens.bin mmap + decoder immediately after retokenization & header extraction
        src_toks = None
        src_offs = None
        src_dec = None
        gc.collect()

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
        use_direct_leaf = (device.type == "cuda")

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

        # Build member specifications (`1` single Inkling2Mini model, or multi-member Inkling2Mini ensemble)
        n_ens = max(1, min(3, int(args.ensemble)))
        if n_ens == 1:
            ens_fracs = [1.0]
        elif n_ens == 2:
            f1 = min(0.85, max(0.15, float(args.m1_frac)))
            ens_fracs = [1.0 - f1, f1]
        else:
            f1 = max(0.10, float(args.m1_frac))
            f2 = max(0.10, float(args.m2_frac))
            f0 = max(0.10, 1.0 - f1 - f2)
            f_sum = f0 + f1 + f2
            ens_fracs = [f0 / f_sum, f1 / f_sum, f2 / f_sum]

        m0_win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        member_specs = [
            {
                "idx": 0,
                "arch": str(args.arch),
                "layers": int(args.layers),
                "hidden": int(args.hidden),
                "mlp_dim": int(args.mlp_dim),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "head_dim": int(args.head_dim),
                "num_passes": int(args.num_passes),
                "core_start": int(args.core_start),
                "core_end": int(args.core_end),
                "attn_res_block": int(args.attn_res_block),
                "checkpoint_loop": bool(args.checkpoint_loop),
                "sliding_window": int(args.sliding_window),
                "attn_mode": str(args.attn_mode),
                "fourier_near": int(args.fourier_near),
                "fourier_nfreq": int(args.fourier_nfreq),
                "use_xsa_full": bool(args.use_xsa_full),
                "use_sublayer_scale": bool(args.use_sublayer_scale),
                "attn_scale_init": float(args.attn_scale_init),
                "mlp_scale_init": float(args.mlp_scale_init),
                "use_canon_d": bool(args.use_canon_d),
                "full_attn_offset": int(args.full_attn_offset),
                "ar_reset_boundary": bool(args.ar_reset_boundary),
                "use_hydra_out": bool(args.use_hydra_out),
                "hydra_dim": int(args.hydra_dim),
                "hydra_gate_init": float(args.hydra_gate_init),
                "lexmix_mode": str(args.lexmix_mode),
                "lexmix_gate_dim": int(args.lexmix_gate_dim),
                "lexmix_gate_bias": float(args.lexmix_gate_bias),
                "window_schedule": m0_win_sched,
                "seed": int(args.seed),
                "lr_mult": float(args.lr_mult),
                "frac": ens_fracs[0],
                "budget_s": total_train_budget_s * ens_fracs[0],
                "max_steps": int(args.max_steps),
            }
        ]
        if n_ens >= 2:
            m1_ws = [int(x.strip()) for x in args.m1_window_schedule.split(",") if x.strip()] if args.m1_window_schedule else m0_win_sched
            member_specs.append(
                {
                    "idx": 1,
                    "arch": "inkling_2_mini",
                    "layers": int(args.m1_layers),
                    "hidden": int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden),
                    "mlp_dim": int(args.m1_mlp_dim),
                    "heads": int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads),
                    "kv_heads": int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else int(args.kv_heads),
                    "head_dim": int(args.m1_head_dim) if int(args.m1_head_dim) > 0 else int(args.head_dim),
                    "num_passes": int(args.num_passes),
                    "core_start": int(args.core_start),
                    "core_end": int(args.core_end),
                    "attn_res_block": int(args.m1_attn_res_block) if int(args.m1_attn_res_block) > 0 else int(args.attn_res_block),
                    "checkpoint_loop": bool(args.m1_checkpoint_loop) if int(args.m1_checkpoint_loop) >= 0 else bool(args.checkpoint_loop),
                    "sliding_window": int(args.sliding_window),
                    "attn_mode": str(args.attn_mode),
                    "fourier_near": int(args.fourier_near),
                    "fourier_nfreq": int(args.fourier_nfreq),
                    "use_xsa_full": bool(args.use_xsa_full),
                    "use_sublayer_scale": bool(args.use_sublayer_scale),
                    "attn_scale_init": float(args.attn_scale_init),
                    "mlp_scale_init": float(args.mlp_scale_init),
                    "use_canon_d": bool(args.use_canon_d),
                    "full_attn_offset": int(args.m1_full_attn_offset) if int(args.m1_full_attn_offset) >= 0 else int(args.full_attn_offset),
                    "ar_reset_boundary": bool(args.ar_reset_boundary),
                    "use_hydra_out": bool(args.use_hydra_out),
                    "hydra_dim": int(args.hydra_dim),
                    "hydra_gate_init": float(args.hydra_gate_init),
                    "lexmix_mode": str(args.lexmix_mode),
                    "lexmix_gate_dim": int(args.lexmix_gate_dim),
                    "lexmix_gate_bias": float(args.lexmix_gate_bias),
                    "window_schedule": m1_ws,
                    "seed": int(args.seed) + int(args.m1_seed_delta),
                    "lr_mult": float(args.m1_lr_mult) if float(args.m1_lr_mult) > 0.0 else float(args.lr_mult),
                    "frac": ens_fracs[1],
                    "budget_s": total_train_budget_s * ens_fracs[1],
                    "max_steps": int(args.max_steps),
                }
            )
        if n_ens >= 3:
            m2_ws = [int(x.strip()) for x in args.m2_window_schedule.split(",") if x.strip()] if args.m2_window_schedule else m0_win_sched
            member_specs.append(
                {
                    "idx": 2,
                    "arch": str(args.m2_arch),
                    "layers": int(args.m2_layers),
                    "hidden": int(args.m2_hidden) if int(args.m2_hidden) > 0 else int(args.hidden),
                    "mlp_dim": int(args.m2_mlp_dim),
                    "heads": int(args.m2_heads) if int(args.m2_heads) > 0 else int(args.heads),
                    "kv_heads": int(args.m2_kv_heads) if int(args.m2_kv_heads) > 0 else int(args.kv_heads),
                    "head_dim": int(args.m2_head_dim) if int(args.m2_head_dim) > 0 else int(args.head_dim),
                    "num_passes": int(args.m2_num_passes),
                    "core_start": int(args.m2_core_start),
                    "core_end": int(args.m2_core_end),
                    "attn_res_block": int(args.m2_attn_res_block),
                    "checkpoint_loop": bool(args.m2_checkpoint_loop),
                    "sliding_window": int(args.m2_sliding_window),
                    "attn_mode": str(args.attn_mode),
                    "fourier_near": int(args.fourier_near),
                    "fourier_nfreq": int(args.fourier_nfreq),
                    "use_xsa_full": bool(args.use_xsa_full),
                    "use_sublayer_scale": bool(args.use_sublayer_scale),
                    "attn_scale_init": float(args.attn_scale_init),
                    "mlp_scale_init": float(args.mlp_scale_init),
                    "use_canon_d": bool(args.use_canon_d),
                    "full_attn_offset": int(args.m2_full_attn_offset) if int(args.m2_full_attn_offset) >= 0 else int(args.full_attn_offset),
                    "ar_reset_boundary": bool(args.ar_reset_boundary),
                    "use_hydra_out": bool(args.use_hydra_out),
                    "hydra_dim": int(args.hydra_dim),
                    "hydra_gate_init": float(args.hydra_gate_init),
                    "lexmix_mode": str(args.lexmix_mode),
                    "lexmix_gate_dim": int(args.lexmix_gate_dim),
                    "lexmix_gate_bias": float(args.lexmix_gate_bias),
                    "window_schedule": m2_ws,
                    "seed": int(args.seed) + int(args.m2_seed_delta),
                    "lr_mult": float(args.m2_lr_mult) if float(args.m2_lr_mult) > 0.0 else float(args.lr_mult),
                    "frac": ens_fracs[2],
                    "budget_s": total_train_budget_s * ens_fracs[2],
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

            def _run_st(ids_1d):
                with torch.no_grad():
                    if getattr(mdl, "is_inkling", False):
                        import inkling_trunk as _it_ev
                        cu, mx = _it_ev.inkling_doc_boundaries(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                        h = mdl.hidden(ids_1d, cu, max(1, mx))
                    else:
                        cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                        cos = rope_cos.index_select(0, pos_ids)
                        sin = rope_sin.index_select(0, pos_ids)
                        lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                        sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                        h = mdl.hidden(ids_1d, cos, sin, dk, cu, max(1, int(ids_1d.numel())), log_pos=lp, sink_local=sloc)
                    W_raw = mdl.lm_head.weight
                    h_sr = getattr(mdl, "head_surface_rows", None)
                    if h_sr is not None and h_sr.numel() > 0:
                        import lexical as _lex_ev
                        W_raw = _lex_ev.compose_vocab(W_raw, h_sr)
                    W = W_raw.to(h.dtype)
                    hb_ev = getattr(mdl, "head_bias", None)
                    hb_f = hb_ev.detach().float() if hb_ev is not None else None
                    out = torch.empty((int(ids_1d.numel()), W.shape[0]), dtype=torch.float32, device=device)
                    for i in range(0, int(ids_1d.numel()), 4096):
                        chunk_l = (h[i : i + 4096] @ W.t()).float()
                        if hb_f is not None:
                            chunk_l.add_(hb_f)
                        out[i : i + 4096] = chunk_l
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
        def _eval_static_temp_grid(mdl, rope_cos, rope_sin, doc_ids_eval, temps):
            n_t = len(temps)
            if not doc_ids_eval or n_t == 0:
                return [99.0] * n_t, 0
            pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
            T_w = int(mdl.c["seq_len"])
            stride = max(1, T_w // 2)
            max_w = 1 if smoke_mode else 2
            local_docs = list(doc_ids_eval)[rank::world]
            nll_acc = np.zeros(n_t, dtype=np.float64)
            tot_b = 0
            W_head = mdl.lm_head.weight
            hb_tg = getattr(mdl, "head_bias", None)
            hb_tg_f = hb_tg.detach().float() if hb_tg is not None else None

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
                        n_w += 1
                        continue
                    tgt_cats = cats_w[1:T]
                    mask_np = (tgt_cats == 6) | (tgt_cats == 7)
                    if sc_start > 0:
                        mask_np[: max(0, sc_start - 1)] = False
                    if bool(mask_np.any()):
                        if getattr(mdl, "is_inkling", False):
                            import inkling_trunk as _it_tg
                            cu, mx = _it_tg.inkling_doc_boundaries(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                            h = mdl.hidden(ids_1d, cu, max(1, mx))
                        else:
                            cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                            cos = rope_cos.index_select(0, pos_ids)
                            sin = rope_sin.index_select(0, pos_ids)
                            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                            sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                            h = mdl.hidden(ids_1d, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sloc)
                        W = W_head.to(h.dtype)
                        pos = torch.from_numpy(np.flatnonzero(mask_np)).to(device=device, dtype=torch.long)
                        tgt = ids_1d[pos + 1]
                        tot_b += int(pb_lens[tgt.detach().cpu().numpy()].sum())
                        n_pos = int(pos.numel())
                        for c0 in range(0, n_pos, 1024):
                            p_c = pos[c0 : c0 + 1024]
                            y_c = tgt[c0 : c0 + 1024]
                            lg_c = (h.index_select(0, p_c) @ W.t()).float()
                            if hb_tg_f is not None:
                                lg_c.add_(hb_tg_f)
                            y_lg = lg_c.gather(1, y_c.unsqueeze(1)).squeeze(1)
                            for ti, tv in enumerate(temps):
                                inv_t = 1.0 / float(tv)
                                z = lg_c * inv_t
                                nll_c = torch.logsumexp(z, dim=-1) - y_lg * inv_t
                                nll_acc[ti] += float(nll_c.sum().item())
                    n_w += 1

            t_vec = torch.tensor(list(nll_acc) + [float(tot_b)], dtype=torch.float64, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
            b_all = float(t_vec[-1].item())
            if b_all <= 0:
                return [99.0] * n_t, 0
            denom = b_all * math.log(2.0)
            return [float(t_vec[i].item()) / denom for i in range(n_t)], int(round(b_all))

        def train_one_member(spec: dict):
            nonlocal loader
            m_idx = spec["idx"]
            m_arch = "inkling_2_mini"
            is_inkling = True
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
                sw_ink = int(spec.get("sliding_window", 1024))
                for l_i in range(m_layers):
                    fao = int(spec.get("full_attn_offset", 5)) % 6
                    m_layer_windows.append(-1 if (l_i % 6 == fao or l_i == m_layers - 1) else sw_ink)
            else:
                for l_i in range(m_layers):
                    if m_win_sched:
                        w_raw = int(m_win_sched[l_i % len(m_win_sched)])
                        m_layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                    else:
                        pat = args.window_pattern.upper()
                        is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                        m_layer_windows.append(-1 if is_long else int(args.short_window))

            m_resampler = GoldenEpochResampler(
                p_inc, repo_ids, holdout_set, seed=m_seed + 777, force_one_per_repo=force_one_per_repo
            )
            m_resampler_cd = (
                GoldenEpochResampler(
                    p_inc_cd, repo_ids, holdout_set, seed=m_seed + 1777, force_one_per_repo=force_one_per_repo
                )
                if p_inc_cd is not None else None
            )
            cd_state = {"active": False}
            extra_s3_list = (
                list(resolved_extra_s3_subs)
                if resolved_extra_s3_subs is not None
                else [s.strip() for s in str(args.extra_s3_subsets).split(",") if s.strip()]
            )
            extra_tier_weights = (
                dict(resolved_extra_tier_w)
                if resolved_extra_tier_w is not None
                else ES.parse_kv_spec(args.extra_tier_weights, cast_fn=float)
            )
            _doc_lens_prim = (offs[:, 1] - offs[:, 0]).astype(np.int64)
            _eff_lens_prim = _effective_doc_tokens(
                _doc_lens_prim, T_final, eff_win_mode, bool(args.one_win_per_sess), eff_ctx_warmup
            )
            _inc_mask_prim = np.ones(len(_doc_lens_prim), dtype=np.float64)
            for _hi in holdout_set:
                if 0 <= _hi < len(_inc_mask_prim):
                    _inc_mask_prim[_hi] = 0.0
            prim_eff_toks = max(1.0, float(np.sum(_eff_lens_prim * np.asarray(p_inc, dtype=np.float64) * _inc_mask_prim)))
            extra_state = {
                "phase": 1,
                "toks_sources": [toks],
                "cats_sources": [cats_mmap],
                "entries": [],
                "last_toks": 0,
                "events": [],
                "epoch_scale": 1.0,
                "proj_epochs": None,
            }

            def _extra_frac_for_phase(ph: int) -> float:
                sc = float(extra_state.get("epoch_scale", 1.0))
                if ph == 2:
                    return float(args.extra_frac_s2) * sc
                if ph == 3:
                    return float(args.extra_frac_s3) * sc
                if ph == 4:
                    return float(args.extra_frac_s4) * sc
                return 0.0

            def pack_fn(T_stage: int, ep: int):
                cw = min(eff_ctx_warmup, T_stage // 4)
                active_resampler = m_resampler_cd if (cd_state["active"] and m_resampler_cd is not None) else m_resampler
                c_bins, c_bounds, c_costs = pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, active_resampler, sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=m_layer_windows,
                    win_mode=eff_win_mode,
                    arg_blk_psum=arg_blk_psum,
                    argdense_k=int(args.argdense_k),
                    arg_prop_gamma=float(args.arg_prop_gamma),
                    arg_prop_alpha=float(args.arg_prop_alpha),
                )
                if int(args.use_extra) and extra_state["phase"] >= 2 and extra_state["entries"] and c_bins:
                    p_ex = max(0.0, min(0.95, _extra_frac_for_phase(extra_state["phase"])))
                    if p_ex > 0.0:
                        allowed_subs = None if extra_state["phase"] == 2 else (extra_s3_list or None)
                        n_ex = max(1, int(round(len(c_bins) * p_ex / max(0.05, 1.0 - p_ex))))
                        ex_bins, ex_costs = ES.pack_extra_bins_for_phase(
                            extra_entries=extra_state["entries"],
                            allowed_subs=allowed_subs,
                            T=T_stage,
                            ep=ep,
                            target_bins=n_ex,
                            seed=m_seed + 31337,
                            layer_windows=m_layer_windows,
                            win_mode=eff_win_mode,
                            ctx_warmup=cw,
                            one_win_per_sess=bool(args.one_win_per_sess),
                            cost_fn=compute_bin_costs,
                            tier_weights=extra_tier_weights,
                            arg_prop_gamma=float(args.arg_prop_gamma),
                            arg_prop_alpha=float(args.arg_prop_alpha),
                        )
                        if ex_bins:
                            return ES.mix_core_and_extra_bins(
                                c_bins, c_bounds, c_costs, ex_bins, ex_costs, seed=m_seed + 4141, ep=ep
                            )
                return c_bins, c_bounds, c_costs

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            if is_inkling:
                import inkling_trunk as IT
                n_passes_m = int(spec.get("num_passes", 3))
                c_start_m = int(spec.get("core_start", 3))
                c_end_m = int(spec.get("core_end", 9))
                ar_blk_m = int(spec.get("attn_res_block", 3))
                ckpt_loop_m = bool(spec.get("checkpoint_loop", True))
                sw_m = int(spec.get("sliding_window", 1024))
                mcfg = dict(
                    IT.CONFIG_INKLING,
                    arch="inkling_2_mini",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eot_id=eot_id,
                    layers=m_layers,
                    hidden=m_hidden,
                    inter=m_mlp_dim,
                    intermediate=m_mlp_dim,
                    heads=m_heads,
                    kv_heads=m_kv_heads,
                    head_dim=m_head_dim,
                    seq_len=T_final,
                    loop_num_passes=n_passes_m,
                    num_passes=n_passes_m,
                    loop_start=c_start_m,
                    core_start=c_start_m,
                    loop_end=c_end_m,
                    core_end=c_end_m,
                    n_layers_per_attn_res_block=ar_blk_m,
                    checkpoint_loop=ckpt_loop_m,
                    sliding_window_size=sw_m,
                    sliding_window=sw_m,
                    attn_mode=str(spec.get("attn_mode", "split_band")),
                    fourier_near=int(spec.get("fourier_near", 64)),
                    fourier_nfreq=int(spec.get("fourier_nfreq", 32)),
                    use_xsa_full=bool(spec.get("use_xsa_full", False)),
                    use_sublayer_scale=bool(spec.get("use_sublayer_scale", False)),
                    attn_scale_init=float(spec.get("attn_scale_init", 2.0)),
                    mlp_scale_init=float(spec.get("mlp_scale_init", 0.5)),
                    use_canon_d=bool(spec.get("use_canon_d", False)),
                    full_attn_offset=int(spec.get("full_attn_offset", 5)),
                    ar_reset_boundary=bool(spec.get("ar_reset_boundary", False)),
                    use_hydra_out=bool(spec.get("use_hydra_out", False)),
                    hydra_dim=int(spec.get("hydra_dim", 64)),
                    hydra_gate_init=float(spec.get("hydra_gate_init", 0.25)),
                    lexmix_mode=str(spec.get("lexmix_mode", "none")),
                    lexmix_gate_dim=int(spec.get("lexmix_gate_dim", 32)),
                    lexmix_gate_bias=float(spec.get("lexmix_gate_bias", -1.5)),
                    use_head_bias=bool(args.use_head_bias),
                    emb_drop=float(args.emb_drop),
                    split_ckpt_core=True,
                )
                model = IT.Inkling2Mini(mcfg).to(device)
                model.reset_parameters(m_seed)
            else:
                raise ValueError(f"Unsupported arch={m_arch!r}; only inkling_2_mini is supported.")
            surf_rows_head = None
            if bool(args.surface_emb) or bool(args.use_surf_head):
                import lexical
                surf_spec = list(ctok.special_tokens.values()) + list(getattr(ctok, "system_bodies", {}).values())
                s_rows = lexical.surface_rows(ctok.pb, tagger.canon_lut, surf_spec).to(device)
                if bool(args.surface_emb):
                    model.surface_rows = s_rows
                    lexical.zero_non_owner_(model.embed.weight, s_rows)
                if bool(args.use_surf_head):
                    model.head_surface_rows = s_rows
                    lexical.zero_non_owner_(model.lm_head.weight, s_rows)
                    surf_rows_head = s_rows
                if bool(args.use_hydra_out) and bool(args.hydra_canon_ids) and hasattr(model, "set_hydra_id_map"):
                    model.set_hydra_id_map(s_rows[:, 0])
                if rank == 0:
                    print(
                        f"[lexical m{m_idx}] DualSurface(in={bool(args.surface_emb)},head={bool(args.use_surf_head)},"
                        f"hydra_canon={bool(args.use_hydra_out and args.hydra_canon_ids)},"
                        f"row_eq={args.head_row_eq}) cardinalities="
                        f"{[int(torch.unique(s_rows[:, j]).numel()) for j in range(3)]}",
                        flush=True,
                    )
            head_bias_info = {"enabled": False}
            if bool(args.use_head_bias):
                t_hb0 = time.perf_counter()
                if hasattr(model, "enable_head_bias"):
                    model.enable_head_bias()
                elif getattr(model, "head_bias", None) is None:
                    model.register_buffer("head_bias", torch.zeros(ctok.vocab_size, dtype=torch.float32, device=device))
                use_hb_rbal = bool(args.head_bias_repo_balance) and (repo_ids is not None) and (len(repo_ids) == len(offs))
                repo_hb_w = None
                if use_hb_rbal:
                    n_hb_repos = int(np.max(repo_ids)) + 1 if len(repo_ids) > 0 else 1
                    local_r_args = np.zeros(n_hb_repos, dtype=np.int64)
                    for di in train_doc_ids[rank::world]:
                        slo, shi = int(offs[di, 0]), int(offs[di, 1])
                        if shi - slo < 2:
                            continue
                        tgt_hb = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
                        c_hb = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
                        n_m = int(np.count_nonzero(((c_hb == 6) | (c_hb == 7)) & (tgt_hb != ctok.eos_id) & (tgt_hb < ctok.vocab_size)))
                        if n_m > 0:
                            local_r_args[int(repo_ids[di])] += n_m
                    r_args_t = torch.from_numpy(local_r_args).to(device=device, dtype=torch.float64)
                    if use_ddp and world > 1:
                        dist.all_reduce(r_args_t, op=dist.ReduceOp.SUM)
                    r_args_np = r_args_t.cpu().numpy()
                    repo_hb_w = 1.0 / np.sqrt(np.maximum(1.0, r_args_np))
                local_hb = np.zeros(ctok.vocab_size, dtype=np.float64)
                n_hb_docs = 0
                n_hb_raw_toks = 0
                for di in train_doc_ids[rank::world]:
                    slo, shi = int(offs[di, 0]), int(offs[di, 1])
                    if shi - slo < 2:
                        continue
                    tgt_hb = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
                    c_hb = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
                    m_hb = ((c_hb == 6) | (c_hb == 7)) & (tgt_hb != ctok.eos_id) & (tgt_hb < ctok.vocab_size)
                    if np.any(m_hb):
                        bc = np.bincount(tgt_hb[m_hb], minlength=ctok.vocab_size)
                        n_hb_raw_toks += int(bc.sum())
                        if repo_hb_w is not None:
                            local_hb += bc.astype(np.float64) * float(repo_hb_w[int(repo_ids[di])])
                        else:
                            local_hb += bc.astype(np.float64)
                    n_hb_docs += 1
                cnt_hb = torch.from_numpy(local_hb).to(device=device, dtype=torch.float64)
                doc_hb = torch.tensor([float(n_hb_docs), float(n_hb_raw_toks)], device=device, dtype=torch.float64)
                if use_ddp and world > 1:
                    dist.all_reduce(cnt_hb, op=dist.ReduceOp.SUM)
                    dist.all_reduce(doc_hb, op=dist.ReduceOp.SUM)
                tot_hb = float(cnt_hb.sum().item())
                V_hb = float(ctok.vocab_size)
                mass_hb = max(0.0, float(args.head_bias_mass))
                if tot_hb > 0.0:
                    q_hb = cnt_hb / tot_hb
                    p_hb = (1.0 + mass_hb * V_hb * q_hb) / ((1.0 + mass_hb) * V_hb)
                    b_hb = torch.log(p_hb.clamp(min=1e-30))
                    b_hb = b_hb - torch.logsumexp(b_hb, dim=0)
                    model.head_bias.copy_(b_hb.to(dtype=torch.float32))
                else:
                    model.head_bias.fill_(-math.log(max(1.0, V_hb)))
                head_bias_info = {
                    "enabled": True,
                    "repo_balance": bool(use_hb_rbal),
                    "mass": float(mass_hb),
                    "n_docs": int(round(float(doc_hb[0].item()))),
                    "n_arg_toks": int(round(float(doc_hb[1].item()))),
                    "lse": round(float(torch.logsumexp(model.head_bias.float(), dim=0).item()), 6),
                    "min": round(float(model.head_bias.min().item()), 4),
                    "max": round(float(model.head_bias.max().item()), 4),
                    "fit_s": round(time.perf_counter() - t_hb0, 3),
                }
                if rank == 0:
                    print(f"[head_bias m{m_idx}] args_lse0 {head_bias_info}", flush=True)
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device, has_head_bias=bool(args.use_head_bias)) if args.smem_ce else False

            if is_inkling:
                if args.compile and device.type == "cuda":
                    try:
                        import torch._dynamo as _tdyn
                        _tdyn.config.cache_size_limit = max(64, int(getattr(_tdyn.config, "cache_size_limit", 8)))
                        if hasattr(_tdyn.config, "accumulated_cache_size_limit"):
                            _tdyn.config.accumulated_cache_size_limit = max(256, int(_tdyn.config.accumulated_cache_size_limit))
                    except Exception:
                        pass
                    IT.compile_inkling_blocks()
                opt = OZ.ShardedInklingMuonH(
                    model, rank=rank, world=world,
                    horizon_b2=bool(args.horizon_b2),
                    mom_warm_steps=200,
                    emb_wd=float(args.emb_wd),
                    head_row_eq=float(args.head_row_eq),
                    canon_d_lr_scale=float(args.canon_d_lr_scale),
                )
                rope_cos, rope_sin = None, None
            else:
                raise ValueError(f"Unsupported arch={m_arch!r}; only inkling_2_mini is supported.")
            if args.compile and device.type == "cuda":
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
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False,
                    head_bias=getattr(model, "head_bias", None),
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world,
                surf_rows=surf_rows_head, head_bias=getattr(model, "head_bias", None),
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            base_scale = (512.0 / m_hidden) ** 0.5 * m_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale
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

                if is_inkling:
                    h = model.hidden(ids, cu, mx)
                else:
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
                    if use_direct_leaf:
                        h = model.hidden(
                            ids, cos, sin, doc_keep, cu, mx,
                            log_pos=log_pos, sink_local=sink_local,
                            bf16_layer_views=opt.bf16_layer_views,
                            w_ve_all_leaf=opt.w_ve_all_leaf,
                        )
                    else:
                        h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                if args.head_drop > 0.0 and model.training:
                    h = F.dropout(h, p=float(args.head_drop), training=True)
                if do_prof:
                    ev1.record()

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    if getattr(model, "surface_rows", None) is not None:
                        import lexical as _lex_mtp
                        emb_det = _lex_mtp.compose_vocab(model.embed.weight.detach(), model.surface_rows)
                    else:
                        emb_det = model.embed.weight.detach()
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

                if not is_inkling and not use_direct_leaf:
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

                lr_ratio_cur = lr_cur / max(1e-12, peak_lr)
                wd_scale_cur = lr_ratio_cur if bool(args.adamc) else 1.0
                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    wd_scale=wd_scale_cur,
                )

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr * lr_ratio_cur
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                            grp["weight_decay"] = 0.01 * wd_scale_cur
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
                if not is_inkling and not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main, st

            # Unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (keep clones on CPU — Cause N5 guard)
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
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()

            model.load_state_dict({k: v.to(device=device) for k, v in init_sd.items()})
            del init_sd
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict({k: v.to(device=device) for k, v in init_mtp_sd.items()})
                del init_mtp_sd
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = StageLoader(
                extra_state["toks_sources"], extra_state["cats_sources"], cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
            )
            first_batch = loader.next(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            # Post-compile hard total-wall guard: recompute remaining wall budget AFTER compile + warmup so runs NEVER timeout
            ctrl_t = torch.zeros(3, dtype=torch.float32, device=device)
            if rank == 0:
                ctrl_t[0] = float(clock.total())
                ctrl_t[1] = float(time.perf_counter() - t_wall0)
                ctrl_t[2] = 1.0
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            go_synced = True
            member_clock0 = float(ctrl_t[0].item())
            wall_post_compile = float(ctrl_t[1].item())
            hard_wall_s = (float(args.target_train_wall) - reserve_s) if (args.target_train_wall > 0.0 and not smoke_mode) else 0.0
            if hard_wall_s > 0.0:
                rem_wall_s = max(20.0, hard_wall_s - wall_post_compile)
                subseq_overhead_s = max(0.0, float(n_ens - 1 - m_idx) * 75.0) if not smoke_mode else 0.0
                avail_s = max(20.0, rem_wall_s - subseq_overhead_s)
                rem_frac_sum = max(1e-6, sum(float(s["frac"]) for s in member_specs[m_idx:]))
                m_budget_s = min(m_budget_s, avail_s * (float(spec["frac"]) / rem_frac_sum))

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup m{m_idx}] arch={m_arch} wall={wall_post_compile:.1f}s "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} H={m_heads}/{m_kv_heads} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"drop=(emb={args.emb_drop},head={args.head_drop}) emb_wd={args.emb_wd} swa_k={args.swa_k} "
                    f"budget={m_budget_s:.1f}s hard_wall={hard_wall_s:.1f}s FA3=(glob={fa3_glob},win={fa3_win}) "
                    f"inkling_fa3={(fa3_glob, fa3_win)} smem_ce={smem_ok} stages={[(t, b, e) for (t, b, e) in stages]}",
                    flush=True,
                )

            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            elapsed_s = 0.0
            total_wall_s = wall_post_compile
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0


            # Cooldown SWA milestones (triggered strictly inside `if near_boundary:` for bit-identical DDP sync!)
            swa_k = max(0, int(args.swa_k))
            swa_milestones = (
                [float(args.swa_start) + (0.985 - float(args.swa_start)) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
                if swa_k >= 2
                else ([float(args.swa_start)] if swa_k == 1 else [])
            )
            swa_next_i = 0
            swa_acc = None
            swa_norm_acc = None
            swa_n = 0
            swa_tail_acc = None
            swa_tail_norm_acc = None
            swa_tail_n = 0
            swa_tail_start = max(float(args.swa_start), float(args.swa_tail_start))
            pema_k = max(0, int(args.pema_k))
            pema_start = float(args.pema_start)
            pema_gamma = float(args.pema_gamma)
            pema_milestones = (
                [pema_start + (0.985 - pema_start) * (i / max(1, pema_k - 1)) for i in range(pema_k)]
                if pema_k >= 2
                else ([pema_start] if pema_k == 1 else [])
            )
            pema_next_i = 0
            pema_acc = None
            pema_norm_acc = None
            pema_w_sum = 0.0
            pema_n = 0
            curve_milestones = [0.20, 0.40, 0.60, 0.80] if (not smoke_mode and bool(val_doc_ids)) else []
            curve_next_i = 0
            val_curve = []
            val_curve_docs = (
                EU._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2), max_windows=2,
                )[:16]
                if curve_milestones else []
            )
            train_curve_docs = (
                EU._filter_docs_with_args(
                    train_probe_docs, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2), max_windows=2,
                )[:16]
                if (curve_milestones and train_probe_docs) else []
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
                    lr_sched=args.lr_sched,
                    air_alpha=args.air_alpha,
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                )

                should_cal_now = False

                go = clock.stop()

                next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
                next_pema_frac = pema_milestones[pema_next_i] if pema_next_i < len(pema_milestones) else 2.0
                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or should_cal_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                    or (pema_next_i < len(pema_milestones) and t_frac_sched >= next_pema_frac - 0.015)
                    or (m_max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 24.0))
                    or (hard_wall_s > 0.0 and (total_wall_s + (step - last_sync_step) * avg_dt) >= max(0.0, hard_wall_s - 24.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total()) - member_clock0
                        ctrl_t[1] = float(time.perf_counter() - t_wall0)
                        ctrl_t[2] = 1.0 if go else 0.0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t[0].item())
                    total_wall_s = float(ctrl_t[1].item())
                    go_synced = bool(ctrl_t[2].item() > 0.5)
                    if step > last_sync_step and not should_cal_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot

                    # DDP-synchronized Dual-Window Full-Cooldown Frobenius Sphere-SWA + EDM2 Power-EMA accumulation on CPU FP32
                    t_sync_frac = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                    do_swa_now = (swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i])
                    do_pema_now = (pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i])
                    if do_swa_now or do_pema_now:
                        opt.sync_fp32_to_model()
                        in_tail = (t_sync_frac >= swa_tail_start)
                        u_pema = max(1e-3, (float(t_sync_frac) - pema_start) / max(1e-6, 1.0 - pema_start))
                        pw_cur = (u_pema ** pema_gamma) if do_pema_now else 0.0
                        if rank == 0:
                            for k, v in model.state_dict().items():
                                if not v.is_floating_point():
                                    continue
                                vf = v.detach().float().cpu()
                                vnorm = float(vf.norm().item()) if vf.ndim >= 2 else 0.0
                                if do_swa_now:
                                    if swa_acc is None:
                                        swa_acc = {}
                                        swa_norm_acc = {}
                                    if k not in swa_acc:
                                        swa_acc[k] = vf.clone()
                                        if vf.ndim >= 2:
                                            swa_norm_acc[k] = vnorm
                                    else:
                                        swa_acc[k].add_(vf)
                                        if vf.ndim >= 2:
                                            swa_norm_acc[k] += vnorm
                                    if in_tail:
                                        if swa_tail_acc is None:
                                            swa_tail_acc = {}
                                            swa_tail_norm_acc = {}
                                        if k not in swa_tail_acc:
                                            swa_tail_acc[k] = vf.clone()
                                            if vf.ndim >= 2:
                                                swa_tail_norm_acc[k] = vnorm
                                        else:
                                            swa_tail_acc[k].add_(vf)
                                            if vf.ndim >= 2:
                                                swa_tail_norm_acc[k] += vnorm
                                if do_pema_now:
                                    if pema_acc is None:
                                        pema_acc = {}
                                        pema_norm_acc = {}
                                    if k not in pema_acc:
                                        pema_acc[k] = vf * pw_cur
                                        if vf.ndim >= 2:
                                            pema_norm_acc[k] = vnorm * pw_cur
                                    else:
                                        pema_acc[k].add_(vf, alpha=pw_cur)
                                        if vf.ndim >= 2:
                                            pema_norm_acc[k] += vnorm * pw_cur
                        if do_swa_now:
                            swa_n += 1
                            if in_tail:
                                swa_tail_n += 1
                            while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                                swa_next_i += 1
                        if do_pema_now:
                            pema_w_sum += pw_cur
                            pema_n += 1
                            while pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i]:
                                pema_next_i += 1
                    if curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i] and val_curve_docs:
                        opt.sync_fp32_to_model()
                        model.mark_weights_dirty()
                        model.eval()
                        vbpb_c = _eval_static_val_bpb(model, rope_cos, rope_sin, val_curve_docs)
                        tbpb_c = _eval_static_val_bpb(model, rope_cos, rope_sin, train_curve_docs) if train_curve_docs else 0.0
                        model.train()
                        pt = {
                            "frac": round(float(t_sync_frac), 3),
                            "step": int(step),
                            "tokens_b": round(total_tokens / 1e9, 3),
                            "clock_s": round(elapsed_s, 1),
                            "val_bpb": round(vbpb_c, 6),
                            "train_bpb": round(tbpb_c, 6),
                            "gap_bpb": round(vbpb_c - tbpb_c, 6) if train_curve_docs else None,
                        }
                        val_curve.append(pt)
                        if rank == 0:
                            print(f"[curve m{m_idx}] {pt}", flush=True)
                        while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                            curve_next_i += 1
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go_synced):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - member_clock0)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"m{m_idx} step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                stop_wall = (
                    (m_max_steps == 0 and elapsed_s >= m_budget_s)
                    or (hard_wall_s > 0.0 and total_wall_s >= hard_wall_s)
                )
                if (not go_synced) or stop_wall or (m_max_steps > 0 and step >= m_max_steps):
                    if rank == 0 and hard_wall_s > 0.0 and total_wall_s >= hard_wall_s:
                        print(
                            f"[hard-wall-stop m{m_idx}] step={step} wall={total_wall_s:.1f}s >= hard_wall={hard_wall_s:.1f}s "
                            f"(target={args.target_train_wall:.1f}s reserve={reserve_s:.1f}s)",
                            flush=True,
                        )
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
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if m_max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total()) - member_clock0
                            ctrl_t[1] = float(time.perf_counter() - t_wall0)
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t[0].item())
                        total_wall_s = float(ctrl_t[1].item())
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
                        loader = StageLoader(
                            extra_state["toks_sources"], extra_state["cats_sources"], cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                        )
                        if rank == 0:
                            print(
                                f"[m{m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

                if (
                    m_resampler_cd is not None
                    and (not cd_state["active"])
                    and t_frac_next >= float(args.tmsars_cooldown_frac)
                ):
                    cd_state["active"] = True
                    epoch_cache.clear()
                    loader.stop()
                    loader = StageLoader(
                        extra_state["toks_sources"], extra_state["cats_sources"], cur_T, cur_B, rank, world, m_seed + 2000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=0, start_frac=0.0,
                    )
                    if rank == 0:
                        print(
                            f"[m{m_idx} tmsars->cooldown] t={elapsed_s:.2f}s step={step} t_frac={t_frac_next:.3f} "
                            f"res0_rel={args.tmsars_cooldown_res0} scale={args.tmsars_cooldown_scale}",
                            flush=True,
                        )

                # Zero-Idle 4-Phase Curated `/data/train/extra/` Curriculum Transitions (DDP lockstep on `near_boundary`!)
                if int(args.use_extra) and extra_builder is not None and near_boundary:
                    if smoke_mode:
                        want_ex_phase = 4 if step >= 4 else (3 if step >= 3 else (2 if step >= 2 else 1))
                    elif t_frac_next >= float(args.extra_phase4_frac):
                        want_ex_phase = 4
                    elif t_frac_next >= float(args.extra_phase3_frac):
                        want_ex_phase = 3
                    elif t_frac_next >= float(args.extra_phase2_frac):
                        want_ex_phase = 2
                    else:
                        want_ex_phase = 1
                    if (
                        int(args.extra_epoch_gate)
                        and (not smoke_mode)
                        and want_ex_phase in (2, 3)
                        and extra_state["proj_epochs"] is None
                    ):
                        _stg_dt_g = max(1e-3, float(elapsed_s) - float(stage_start_s))
                        _cur_tps = (
                            (stage_steps * cur_B * cur_T) / _stg_dt_g
                            if stage_steps >= 8
                            else (total_tokens / max(1e-3, float(elapsed_s)))
                        )
                        _proj_toks = float(total_tokens) + max(0.0, float(m_budget_s) - float(elapsed_s)) * float(_cur_tps)
                        _e_proj = _proj_toks / prim_eff_toks
                        _lo = float(args.extra_epoch_floor)
                        _hi = max(_lo + 1e-3, float(args.extra_epoch_full))
                        _sc = max(0.0, min(1.0, (_e_proj - _lo) / (_hi - _lo)))
                        extra_state["proj_epochs"] = round(float(_e_proj), 3)
                        extra_state["epoch_scale"] = float(_sc)
                        if rank == 0:
                            print(
                                f"[m{m_idx} extra_epoch_gate] step={step} t_frac={t_frac_next:.3f} "
                                f"proj_toks={_proj_toks/1e9:.3f}B prim_eff={prim_eff_toks/1e9:.3f}B "
                                f"E_proj={_e_proj:.3f} scale={_sc:.3f} "
                                f"eff_frac=(s2={float(args.extra_frac_s2)*_sc:.3f},s3={float(args.extra_frac_s3)*_sc:.3f})",
                                flush=True,
                            )
                    p_want = _extra_frac_for_phase(want_ex_phase)
                    need_poll = (
                        (want_ex_phase != extra_state["phase"])
                        or (p_want > 0.0 and not extra_state["entries"] and (step % 32 == 0 or smoke_mode))
                        or (
                            p_want > 0.0
                            and any(not e.get("done", False) for e in extra_state["entries"])
                            and (step % 200 == 0)
                        )
                    )
                    if need_poll:
                        if p_want <= 0.0:
                            # Pure in-domain `/data/train` cooldown (phase 4): no extra bins needed
                            if want_ex_phase != extra_state["phase"]:
                                extra_state["phase"] = want_ex_phase
                                extra_state["toks_sources"] = [toks]
                                extra_state["cats_sources"] = [cats_mmap]
                                epoch_cache.clear()
                                loader.stop()
                                loader = StageLoader(
                                    extra_state["toks_sources"], extra_state["cats_sources"], cur_T, cur_B, rank, world,
                                    m_seed + 3000 + want_ex_phase * 100 + step,
                                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                                    start_ep=0, start_frac=0.0,
                                )
                                ev = {
                                    "step": int(step),
                                    "t_frac": round(float(t_frac_next), 3),
                                    "phase": int(want_ex_phase),
                                    "p_extra": 0.0,
                                    "subsets": "pure_core_cooldown",
                                }
                                extra_state["events"].append(ev)
                                if rank == 0:
                                    print(f"[m{m_idx} extra->phase{want_ex_phase}] {ev}", flush=True)
                        else:
                            t_srcs, c_srcs, ex_ents = ES.poll_extra_sources(
                                extra_builder, toks, cats_mmap, use_ddp, world, rank
                            )
                            tot_ex_toks = sum(int(e["n_toks"]) for e in ex_ents)
                            phase_changed = (want_ex_phase != extra_state["phase"]) and bool(ex_ents)
                            grew_enough = bool(ex_ents) and (
                                (not extra_state["entries"])
                                or (tot_ex_toks >= int(extra_state["last_toks"] * 1.25))
                            )
                            if phase_changed or grew_enough:
                                extra_state["phase"] = want_ex_phase
                                extra_state["toks_sources"] = t_srcs
                                extra_state["cats_sources"] = c_srcs
                                extra_state["entries"] = ex_ents
                                extra_state["last_toks"] = tot_ex_toks
                                epoch_cache.clear()
                                loader.stop()
                                loader = StageLoader(
                                    extra_state["toks_sources"], extra_state["cats_sources"], cur_T, cur_B, rank, world,
                                    m_seed + 3000 + want_ex_phase * 100 + step,
                                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                                    start_ep=0, start_frac=0.0,
                                )
                                ev = {
                                    "step": int(step),
                                    "t_frac": round(float(t_frac_next), 3),
                                    "phase": int(want_ex_phase),
                                    "p_extra": float(p_want),
                                    "subsets": {
                                        e["sub"]: {
                                            "docs": int(e["n_docs"]),
                                            "r0": int(e.get("n_r0", 0)),
                                            "r1": int(e.get("n_r1", 0)),
                                            "toks_m": round(e["n_toks"] / 1e6, 2),
                                            "done": bool(e["done"]),
                                        }
                                        for e in ex_ents
                                    },
                                }
                                extra_state["events"].append(ev)
                                if rank == 0:
                                    print(f"[m{m_idx} extra->phase{want_ex_phase}] {ev}", flush=True)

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

            # Auto-gated Dual-Window Full-Cooldown Frobenius Sphere-SWA ({final, swa_full, swa_tail, blend50}) on unseen-repo val_doc_ids
            val_sub = []
            if val_doc_ids:
                val_sub = EU._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2),
                    max_windows=1 if smoke_mode else 2,
                )[: (4 if smoke_mode else 32)]
                if not val_sub:
                    val_sub = val_doc_ids[:8]

            swa_info = {"enabled": False, "n_snaps": int(swa_n), "n_tail_snaps": int(swa_tail_n), "n_pema_snaps": int(pema_n), "chosen": "final"}
            if (swa_n >= 1 or pema_n >= 1) and val_sub:
                has_swa = (swa_n >= 1)
                has_tail = (swa_tail_n >= 1 and swa_tail_n < swa_n)
                has_pema = (pema_n >= 1)
                if rank == 0 and (swa_acc is not None or pema_acc is not None):
                    swa_n_tot = swa_n + 1
                    swa_tail_tot = swa_tail_n + 1
                    pema_w_tot = pema_w_sum + 1.0
                    swa_sd_cpu = {} if (has_swa and swa_acc is not None) else None
                    swa_tail_sd_cpu = {} if (has_tail and swa_tail_acc is not None) else None
                    blend_sd_cpu = {} if (has_swa and swa_acc is not None) else None
                    pema_sd_cpu = {} if (has_pema and pema_acc is not None) else None
                    for k, v in model.state_dict().items():
                        if not v.is_floating_point():
                            continue
                        vf = v.detach().float().cpu()
                        fin_norm = float(vf.norm().item()) if vf.ndim >= 2 else 0.0
                        if swa_sd_cpu is not None:
                            swa_acc[k].add_(vf)
                            avg = swa_acc[k] / float(swa_n_tot)
                            if vf.ndim >= 2:
                                r_mean = (swa_norm_acc[k] + fin_norm) / float(swa_n_tot)
                                cur_norm = float(avg.norm().item())
                                sph = avg * (r_mean / max(cur_norm, 1e-12))
                                b50 = 0.5 * vf + 0.5 * sph
                                b50_norm = float(b50.norm().item())
                                b50 = b50 * (0.5 * (fin_norm + r_mean) / max(b50_norm, 1e-12))
                                swa_sd_cpu[k] = sph
                                blend_sd_cpu[k] = b50
                            else:
                                swa_sd_cpu[k] = avg
                                blend_sd_cpu[k] = 0.5 * vf + 0.5 * avg
                        if swa_tail_sd_cpu is not None:
                            swa_tail_acc[k].add_(vf)
                            tavg = swa_tail_acc[k] / float(swa_tail_tot)
                            if vf.ndim >= 2:
                                tr_mean = (swa_tail_norm_acc[k] + fin_norm) / float(swa_tail_tot)
                                t_norm = float(tavg.norm().item())
                                swa_tail_sd_cpu[k] = tavg * (tr_mean / max(t_norm, 1e-12))
                            else:
                                swa_tail_sd_cpu[k] = tavg
                        if pema_sd_cpu is not None:
                            pema_acc[k].add_(vf, alpha=1.0)
                            pavg = pema_acc[k] / float(pema_w_tot)
                            if vf.ndim >= 2:
                                pr_mean = (pema_norm_acc[k] + fin_norm) / float(pema_w_tot)
                                p_norm = float(pavg.norm().item())
                                pema_sd_cpu[k] = pavg * (pr_mean / max(p_norm, 1e-12))
                            else:
                                pema_sd_cpu[k] = pavg
                else:
                    swa_sd_cpu = None
                    swa_tail_sd_cpu = None
                    blend_sd_cpu = None
                    pema_sd_cpu = None

                bpb_final = _eval_static_val_bpb(model, rope_cos, rope_sin, val_sub)
                tbpb_final = _eval_static_val_bpb(model, rope_cos, rope_sin, train_curve_docs) if train_curve_docs else 0.0
                final_sd_backup = (
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
                    if rank == 0
                    else None
                )

                def _restore_state_inplace(cand_sd):
                    if rank == 0 and cand_sd is not None:
                        sd_cur = model.state_dict()
                        with torch.no_grad():
                            for k, v in cand_sd.items():
                                dst = sd_cur.get(k)
                                if dst is not None and dst.is_floating_point():
                                    dst.copy_(v.to(device=dst.device, dtype=dst.dtype))
                    if use_ddp and world > 1:
                        for p in model.parameters():
                            dist.broadcast(p.data, src=0)
                        for b in model.buffers():
                            if b.is_floating_point():
                                dist.broadcast(b.data, src=0)
                    model.mark_weights_dirty()

                def _load_and_eval_cand(cand_sd):
                    _restore_state_inplace(cand_sd)
                    vb = _eval_static_val_bpb(model, rope_cos, rope_sin, val_sub)
                    tb = _eval_static_val_bpb(model, rope_cos, rope_sin, train_curve_docs) if train_curve_docs else 0.0
                    return vb, tb

                cands = [("final", bpb_final, tbpb_final, final_sd_backup)]
                last_loaded = "final"
                bpb_swa = None
                bpb_b50 = None
                bpb_tail = None
                bpb_pema = None
                if has_swa:
                    bpb_swa, tbpb_swa = _load_and_eval_cand(swa_sd_cpu)
                    cands.append(("swa_full", bpb_swa, tbpb_swa, swa_sd_cpu))
                    last_loaded = "swa_full"
                if has_tail:
                    bpb_tail, tbpb_tail = _load_and_eval_cand(swa_tail_sd_cpu)
                    cands.append(("swa_tail", bpb_tail, tbpb_tail, swa_tail_sd_cpu))
                    last_loaded = "swa_tail"
                if has_swa:
                    bpb_b50, tbpb_b50 = _load_and_eval_cand(blend_sd_cpu)
                    cands.append(("blend50", bpb_b50, tbpb_b50, blend_sd_cpu))
                    last_loaded = "blend50"
                if has_pema:
                    bpb_pema, tbpb_pema = _load_and_eval_cand(pema_sd_cpu)
                    cands.append(("pema", bpb_pema, tbpb_pema, pema_sd_cpu))
                    last_loaded = "pema"

                best_name, best_bpb, best_tbpb, best_sd = min(cands, key=lambda x: x[1])
                if best_name != "final" and best_bpb >= bpb_final - 1e-4:
                    best_name, best_bpb, best_tbpb, best_sd = "final", bpb_final, tbpb_final, final_sd_backup
                if best_name != last_loaded:
                    _restore_state_inplace(best_sd)
                use_swa = (best_name != "final")
                swa_info = {
                    "enabled": bool(use_swa),
                    "chosen": str(best_name),
                    "n_snaps": int(swa_n + 1) if has_swa else 0,
                    "n_tail_snaps": int(swa_tail_n + 1) if has_tail else 0,
                    "n_pema_snaps": int(pema_n + 1) if has_pema else 0,
                    "bpb_final": round(bpb_final, 6),
                    "bpb_swa_full": round(bpb_swa, 6) if bpb_swa is not None else None,
                    "bpb_swa_tail": round(bpb_tail, 6) if bpb_tail is not None else None,
                    "bpb_blend50": round(bpb_b50, 6) if bpb_b50 is not None else None,
                    "bpb_pema": round(bpb_pema, 6) if bpb_pema is not None else None,
                    "bpb_best": round(best_bpb, 6),
                    "gain": round(bpb_final - best_bpb, 6),
                    "train_bpb_final": round(tbpb_final, 6),
                    "train_bpb_best": round(best_tbpb, 6),
                    "gap_final": round(bpb_final - tbpb_final, 6) if train_curve_docs else None,
                    "gap_best": round(best_bpb - best_tbpb, 6) if train_curve_docs else None,
                }
                if rank == 0:
                    swa_s = f" swa_full({swa_n+1})={bpb_swa:.5f}" if bpb_swa is not None else ""
                    tail_s = f" swa_tail({swa_tail_n+1})={bpb_tail:.5f}" if bpb_tail is not None else ""
                    b50_s = f" blend50={bpb_b50:.5f}" if bpb_b50 is not None else ""
                    pema_s = f" pema({pema_n+1},g={pema_gamma:.2f})={bpb_pema:.5f}" if bpb_pema is not None else ""
                    print(
                        f"[swa m{m_idx}] final={bpb_final:.5f} (tr={tbpb_final:.5f} gap={bpb_final-tbpb_final:+.5f})"
                        f"{swa_s}{tail_s}{b50_s}{pema_s} "
                        f"-> chosen={best_name} best={best_bpb:.5f} (tr={best_tbpb:.5f} gap={best_bpb-best_tbpb:+.5f}) "
                        f"gain={bpb_final - best_bpb:+.5f}",
                        flush=True,
                    )
                del swa_acc, swa_norm_acc, swa_tail_acc, swa_tail_norm_acc, pema_acc, pema_norm_acc
                del swa_sd_cpu, swa_tail_sd_cpu, blend_sd_cpu, pema_sd_cpu, final_sd_backup

            # Compile away SurfaceEmbedding into standard `model.embed.weight` (zero inference overhead)
            model.fold_surface_rows()

            # Single-pass pure-static folded logit temperature calibration on unseen-repo val_sub (0 inference overhead)
            temp_cal_info = {"enabled": False, "temp": 1.0}
            if bool(args.temp_cal) and val_sub:
                t_grid = [0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.14, 1.16, 1.18, 1.20, 1.24, 1.28]
                bpbs_t, n_cal_bytes = _eval_static_temp_grid(model, rope_cos, rope_sin, val_sub, t_grid)
                idx_1 = t_grid.index(1.00)
                bpb_t1 = bpbs_t[idx_1]
                best_ti = int(np.argmin(bpbs_t))
                best_t = float(t_grid[best_ti])
                bpb_tbest = float(bpbs_t[best_ti])
                applied_t = 1.0
                if best_t != 1.0 and bpb_tbest < bpb_t1 - 1e-4:
                    applied_t = best_t
                    with torch.no_grad():
                        model.lm_head.weight.data.mul_(1.0 / applied_t)
                        if getattr(model, "head_bias", None) is not None:
                            model.head_bias.data.mul_(1.0 / applied_t)
                    model.mark_weights_dirty()
                temp_cal_info = {
                    "enabled": bool(applied_t != 1.0),
                    "temp": float(applied_t),
                    "best_grid_temp": float(best_t),
                    "bpb_t1": round(bpb_t1, 6),
                    "bpb_best": round(bpb_tbest, 6),
                    "gain": round(bpb_t1 - (bpb_tbest if applied_t != 1.0 else bpb_t1), 6),
                    "cal_bytes": int(n_cal_bytes),
                }
                if rank == 0:
                    print(
                        f"[temp_cal m{m_idx}] T=1.00->{applied_t:.2f} (grid_best={best_t:.2f}) "
                        f"bpb={bpb_t1:.5f}->{bpb_tbest:.5f} gain={temp_cal_info['gain']:+.5f} bytes={n_cal_bytes}",
                        flush=True,
                    )

            w_file = "model.pt" if n_ens == 1 else f"model_{m_idx}.pt"
            save_status = "ok"
            if rank == 0:
                try:
                    torch.save(model.state_dict(), os.path.join(args.out, w_file))
                except BaseException as exc_sv:
                    import traceback as _tb_sv
                    _tb_sv.print_exc()
                    save_status = f"failed:{exc_sv!r}"
            del model, rope_cos, rope_sin
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                sv_list = [save_status]
                dist.broadcast_object_list(sv_list, src=0)
                save_status = sv_list[0]
            if save_status != "ok":
                raise RuntimeError(f"Rank-0 checkpoint save failed: {save_status}")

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
                    "lr_sched": str(args.lr_sched),
                    "wsd_decay": float(args.wsd_decay),
                    "air_alpha": float(args.air_alpha),
                    "adamc": bool(args.adamc),
                    "emb_wd": float(args.emb_wd),
                    "win_mode": str(eff_win_mode),
                    "dual_surface": bool(args.surface_emb and args.use_surf_head),
                    "head_row_eq": float(args.head_row_eq),
                    "head_bias": head_bias_info,
                    "swa": swa_info,
                    "temp_cal": temp_cal_info,
                    "val_curve": val_curve,
                    "extra_events": extra_state["events"],
                },
            }

        # Train 1 or 2 shared-tokenizer members sequentially
        member_results = []
        for spec in member_specs:
            member_results.append(train_one_member(spec))

        ens_weights = [1.0 / n_ens] * n_ens
        ens_temps = [1.0] * n_ens
        ens_beta_geom = 0.0
        ens_info = {"enabled": False}
        id_tau_info = {"enabled": False}
        id_tau_file = None
        member_id_inv_tau = [None] * n_ens
        ens_id_inv_tau = None
        if val_doc_ids and (n_ens >= 2 or bool(args.eb_id_tau)):
            if rank == 0:
                print(
                    f"[post] calibrating K={n_ens} pure-static post-cal (eb_id_tau={bool(args.eb_id_tau)}, wall={time.perf_counter()-t_wall0:.1f}s)...",
                    flush=True,
                )
            models_inf = []
            for mr in member_results:
                sd_mr = torch.load(os.path.join(args.out, mr["weights_file"]), map_location=device)
                m_i = M.build_member_model(mr["model"], device, state_dict=sd_mr)
                models_inf.append(m_i)
            runner = M._M(
                models_inf[0], ctok, device, T_final,
                extra_models=models_inf[1:] if len(models_inf) > 1 else None,
                ens_weights=ens_weights,
                ens_temps=ens_temps,
            )
            if n_ens >= 2:
                ens_weights, ens_temps, ens_info = EU.calibrate_ensemble_weights(
                    runner, ctok, toks, cats_mmap, offs, val_doc_ids,
                    rank=rank, world=world, smoke_mode=smoke_mode,
                )
            if bool(args.eb_id_tau):
                member_id_inv_tau, ens_id_inv_tau, ens_beta_geom, id_tau_info = EU.calibrate_dual_id_inv_tau(
                    runner, ctok, toks, cats_mmap, offs, val_doc_ids, repo_ids,
                    ens_weights, ens_temps,
                    rank=rank, world=world, smoke_mode=smoke_mode,
                    rcap=float(args.eb_rcap), prior_n=float(args.eb_prior_n),
                    beta_min=float(args.eb_beta_min), beta_max=float(args.eb_beta_max),
                )
                has_tau = any(t is not None for t in member_id_inv_tau) or (ens_id_inv_tau is not None)
                if has_tau:
                    id_tau_file = "id_inv_tau.pt"
                    tau_status = "ok"
                    if rank == 0:
                        try:
                            torch.save(
                                {
                                    "member_id_inv_tau": member_id_inv_tau,
                                    "ens_id_inv_tau": ens_id_inv_tau,
                                },
                                os.path.join(args.out, id_tau_file),
                            )
                        except BaseException as exc_tau:
                            import traceback as _tb_tau
                            _tb_tau.print_exc()
                            tau_status = f"failed:{exc_tau!r}"
                    if use_ddp:
                        ts_list = [tau_status]
                        dist.broadcast_object_list(ts_list, src=0)
                        tau_status = ts_list[0]
                    if tau_status != "ok":
                        raise RuntimeError(f"Rank-0 id_inv_tau save failed: {tau_status}")
            del runner, models_inf
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if rank == 0:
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
                    "inkling_trunk": True,
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                    "members": [mr["summary"] for mr in member_results],
                    "ensemble_cal": ens_info,
                    "id_inv_tau": id_tau_info,
                },
            }
            if id_tau_file is not None:
                cfg_out["id_inv_tau_file"] = id_tau_file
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
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            tot_steps = sum(mr["summary"]["steps"] for mr in member_results)
            tot_toks = sum(mr["summary"]["total_tokens"] for mr in member_results)
            print(
                f"[done] ensemble={n_ens} total_steps={tot_steps} total_toks={tot_toks/1e9:.3f}B "
                f"wall={time.perf_counter()-t_wall0:.1f}s ens={ens_info} id_tau={id_tau_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_builder is not None:
            try:
                extra_builder.stop()
            except Exception:
                pass
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        try:
            _cleanup_retok_dir(retok_tmp_dir, rank)
        except Exception:
            pass
        if extra_cache_dir is not None and extra_cache_dir != retok_tmp_dir:
            try:
                _cleanup_retok_dir(extra_cache_dir, rank)
            except Exception:
                pass
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
