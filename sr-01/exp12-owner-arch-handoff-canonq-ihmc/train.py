"""Group A (`sr-01/exp11-inkling2-unloop16-canond-lsna-dsir-60m`): Unlooped 16L x 1024D (3:1) Inkling 2 Mini + UST/DSIR + CanonD + NonArgs-LS + 2D-LP/OOS-id_llr `60m` Static Trunk Trainer.

Pure static causal neural LM trained from scratch on `/data/train` (+ `/data/train/extra/`) ONLY with:
  - Uncheckpointed `16L x 1024D` Inkling 2 Mini (`inter=3072`, `H=16`, `KV=4`, `hd=64`, `loop_num_passes=1`, `attn_res_block=4`, `3:1` sliding-1024:full-32K at `[3, 7, 11, 15]`)
  - Native Hopper SM90 WGMMA `FA3-CarrierRelLag` + Exact `(out_tot, lse_tot)` Sink Override + Partial 50% NoPE on Full-32K + `KeyRMSNorm` + `SublayerScale(2.0, 0.5)` + `NorMuonH DenseVE`
  - `<eos>`-isolated `Smear` + Case-Sensitive `HydraLex(hydra_canon=0)` + `HydraMSConv(proj=True)` + `BoundaryMSAR12(mode="l0_append")` + Fused `Canon-D` Pre-SwiGLU Depthwise Conv1d (`k=4`)
  - Runtime `/data/train` Universal Schema Transducer (`UST`) + `<tool_args>` Byte-4gram `DSIR` + Zero-Skip Primary `StageLoader` + `prop_exact(0.15)` Eval-Support Windowing
  - Asymmetric Synthesis/Repeat `<tool_args>` Weighting (`1.20 : 0.90` kept through cooldown) + Non-Args Label Smoothing (`ls_nonargs=0.25`, `z_loss=0.0`) + 2-Stage OOF `2D-LP + hier_post_id_tau`
  - Zero hand-built external lookup tables/bonuses, zero test-time adaptation, and strict train-split-only data access.
"""
import atexit
import os
import shutil
import tempfile
import time

_PROCESS_T0 = time.perf_counter()

# Unconditional per-rank + PID isolated `/tmp` JIT caches BEFORE `import torch` / `triton` (prevents `header_CxxBuild` races & N2 overlayfs EPERM)
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_parent_jit_root = os.environ.get("NANOTB_RANK_JIT_ROOT", "")
if _parent_jit_root and os.environ.get("NANOTB_RANK_JIT_RANK", "") == _local_rank_env:
    _jit_root = _parent_jit_root
    _jit_owner_pid = -1
else:
    _jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
    _jit_owner_pid = os.getpid()
    os.makedirs(_jit_root, mode=0o755, exist_ok=True)
    os.environ["NANOTB_RANK_JIT_ROOT"] = _jit_root
    os.environ["NANOTB_RANK_JIT_RANK"] = _local_rank_env

    def _cleanup_train_jit():
        if os.getpid() == _jit_owner_pid:
            shutil.rmtree(_jit_root, ignore_errors=True)

    atexit.register(_cleanup_train_jit)

os.environ["TMPDIR"] = "/tmp"
tempfile.tempdir = "/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
from datetime import timedelta
import hashlib
import heapq
import json
import math
import multiprocessing
import queue
import traceback
import re
import subprocess
import sys
import threading
import warnings

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F

# KNOWN_FAILURES.md #7: raise Dynamo cache_size_limit & recompile_limit well above distinct Block AttnRes depth counts
torch._dynamo.config.cache_size_limit = 64
if hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = 64

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
from bpe_buffer import worker_encoder
import cuda_kernels as CK
import extra_data as ED
import lexical as LEX
import model as M
import optim_zero1 as OZ
from work_split import token_bounds

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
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
    # Unlooped 16L x 1024D (3:1) Inkling 2 Mini + SM90 FA3-CarrierRelLag + BoundaryMSAR12 + HydraMSConv(proj) + NorMuonH DenseVE
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--sliding_window_pattern", type=int, default=4)
    ap.add_argument("--full_attn_offset", type=int, default=0)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--attn_res_block", type=int, default=4)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--no_ckpt_max_gib", type=float, default=58.0)
    ap.add_argument("--split_checkpoint_loop", type=int, default=1)
    ap.add_argument("--attn_mode", type=str, default="fa3_carrier")
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--fourier_rope_full", type=int, default=0)
    ap.add_argument("--use_ar2", type=int, default=1)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--carrier_partial_nope_full", type=int, default=1)
    ap.add_argument("--rope_theta_sliding", type=float, default=10000.0)
    ap.add_argument("--rope_theta_full", type=float, default=500000.0)
    ap.add_argument("--use_key_rmsnorm", type=int, default=1)
    ap.add_argument("--use_sublayer_scale", type=int, default=1)
    ap.add_argument("--sublayer_attn_init", type=float, default=2.0)
    ap.add_argument("--sublayer_mlp_init", type=float, default=0.5)
    ap.add_argument("--mlp_down_radius_scale", type=float, default=1.0)
    ap.add_argument("--pack_proj", type=int, default=1)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--use_dense_ve", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--smear_cap", type=float, default=0.20)
    ap.add_argument("--smear_bias_init", type=float, default=-2.0)
    ap.add_argument("--use_hydra_lex", type=int, default=1)
    ap.add_argument("--hydra_vocab", type=int, default=8192)
    ap.add_argument("--hydra_heads", type=int, default=2)
    ap.add_argument("--hydra_orders", type=str, default="2,3")
    ap.add_argument("--hydra_dim", type=int, default=64)
    ap.add_argument("--hydra_canon", type=int, default=0)
    ap.add_argument("--hydra_l0_attn", type=int, default=0)
    ap.add_argument("--use_hydra_msconv", type=int, default=1)
    ap.add_argument("--hydra_msconv_widths", type=str, default="4,8,12")
    ap.add_argument("--hydra_msconv_proj", type=int, default=1)
    ap.add_argument("--use_holo_dual", type=int, default=0)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--boundary_msar_mode", type=str, default="l0_append", choices=["l0_append", "append", "replace"])
    ap.add_argument("--use_mlp_x0_gate", type=int, default=1)
    ap.add_argument("--mlp_x0_init", type=float, default=0.0)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--use_canon_q", type=int, default=1)
    ap.add_argument("--canon_q_mode", type=str, default="all", choices=["all", "slide", "full"])
    ap.add_argument("--muon_hydra_proj", type=int, default=1)
    ap.add_argument("--use_head_marginal", type=int, default=1)
    ap.add_argument("--use_learn_head_bias", type=int, default=0)
    ap.add_argument("--head_prior_mpt", type=float, default=8.0)
    ap.add_argument("--head_prior_args_only", type=int, default=1)
    ap.add_argument("--head_prior_repo_weight", type=str, default="sqrt_repo", choices=["uniform", "sqrt_repo"])
    ap.add_argument("--head_bias_wd", type=float, default=0.02)
    ap.add_argument("--head_bias_lr_scale", type=float, default=1.0)
    ap.add_argument("--calib_tau", type=int, default=1)
    ap.add_argument("--calib_id_llr", type=int, default=1)
    ap.add_argument("--id_llr_force", type=int, default=0)
    ap.add_argument("--indep_head", type=int, default=1)
    # Constant-N_loc Progressive Schedule (`ga=1` throughout: 2x cooldown updates vs `ga=2`!) + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage3_grad_accum", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Runtime-Invariant `/data/train/extra` Pool
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--prop_exact_alpha", type=float, default=0.15)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--repo_norm_q", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=95.0)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_mode", type=str, default="ab_anneal")
    ap.add_argument("--extra_s1", type=str, default="0.68,0.19,0.13")
    ap.add_argument("--extra_s2", type=str, default="0.68,0.19,0.13")
    ap.add_argument("--extra_anneal_start", type=float, default=0.50)
    ap.add_argument("--extra_anneal_end", type=float, default=0.72)
    ap.add_argument("--extra_epoch_gate", type=int, default=0)
    ap.add_argument("--extra_epoch_lo", type=float, default=0.85)
    ap.add_argument("--extra_epoch_hi", type=float, default=1.85)
    ap.add_argument("--extra_max_docs_per_shard", type=int, default=0)
    ap.add_argument("--extra_max_toks_per_shard", type=int, default=150000000)
    ap.add_argument("--dsir_tau", type=float, default=0.30)
    ap.add_argument("--antiloop_k", type=int, default=3)
    # CustomTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + system_bodies macros across train + extra
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--use_system_macros", type=int, default=1)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 10-Category Role/Hindsight Weights + Orphan Damp + Context-Only HomoConj + Unbiased TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.20)
    ap.add_argument("--w_args_rep", type=float, default=0.90)
    ap.add_argument("--asym_keep_cd", type=int, default=1)
    ap.add_argument("--w_rep_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=512)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.08)
    ap.add_argument("--anneal_min_dead", type=float, default=0.08)
    ap.add_argument("--anneal_min_src", type=float, default=0.30)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # 4-Ch LEX DualSurface + RowEq-AdamH + Non-Args Label Smoothing + Sphere-SWA/PEMA + Wall-Clock Controller
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--ls_nonargs", type=float, default=0.25)
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--swa_k", type=int, default=8)
    ap.add_argument("--swa_start", type=float, default=0.78)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=3.00)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--curve_equal_step", type=int, default=0)
    ap.add_argument("--post_reserve_s", type=float, default=22.0)
    ap.add_argument("--target_train_wall", type=float, default=3530.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--step_wall_cap", type=float, default=8400.0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--preflight", type=int, default=1)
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

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 90.0):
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


# --------------------------------------------------------------------- runtime-adaptive CustomTikTok fitting & retok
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
        from source_bytes import PackedBytes
        self._packed = PackedBytes(pb)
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


def _extract_repo_name_str(s: str, user_start: int = 0) -> str:
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    return c.most_common(1)[0][0] if c else ""


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    nm = _extract_repo_name_str(s, user_start=user_start)
    return _hash64_nonzero(nm.encode("utf-8")) if nm else 0


def fit_custom_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_BPE_PAT,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
    use_system_macros: bool = True,
    extra_root: str = "",
    use_extra: bool = False,
) -> M.CustomTikTok:
    """Fits a lossless byte-level BPE tokenizer + system-header macros strictly on `--data/train` (+ `train/extra`)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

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

    ex_texts, ex_sys_bodies = [], []
    if use_extra and extra_root and os.path.isdir(extra_root):
        ex_max_d = 4 if int(fit_docs) <= 256 else 24
        ex_texts, ex_sys_bodies = ED.sample_extra_texts_for_tok_fit(
            extra_root, max_docs_per_subdir=ex_max_d, seed=seed
        )
        ex_budget = max(256 * 1024, raw_budget // 4)
        ex_used = 0
        for s_ex in ex_texts:
            if ex_used >= ex_budget:
                break
            sc_ex = s_ex
            for st in specials:
                if st in sc_ex:
                    sc_ex = sc_ex.replace(st, "\n")
            for j in range(0, len(sc_ex), 4096):
                chunks.append(sc_ex[j:j + 4096])
            ex_used += len(s_ex)

    bodies = []
    if use_system_macros and src_dec.eot_id is not None:
        counts_sys = collections.Counter()
        for idx in cand_idxs[:160]:
            slo_b, shi_b = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[slo_b:min(shi_b, slo_b + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, slo_b, slo_b + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        counts_sys[body] += 1
        for body_ex in ex_sys_bodies:
            if 128 <= len(body_ex) <= 32768 and all(st not in body_ex for st in specials):
                counts_sys[body_ex] += 1
        bodies = [body for body, n in counts_sys.most_common(8) if n >= 3]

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
    ctok = M.CustomTikTok(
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
        assert ctok.decode(ids) == s, "CustomTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CustomTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CustomTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in (tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def _cleanup_retok_dir(tmp_dir, rank: int):
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CustomTikTok,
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


# --------- exact 9-category escape-aware prequential + hindsight repeat-source tagger (`merged_cats.u8`)
from atomic_tagger import AtomicThinkMixin


class _BaseToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CustomTikTok uint16 slices."""

    def __init__(self, tok: M.CustomTikTok):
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

            is_rep = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_rep]] = 7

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
    n_probe = min(len(offs), 64)
    counts = np.zeros(10, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=10)[:10]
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
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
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
    repo_norm_q: bool = False,
):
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

    if repo_norm_q:
        repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
        mean_q = repo_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * (q_raw / np.maximum(mean_q[repo_ids], 1e-6))
    else:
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
            always_list.append(grp[0])
            u0 = float(rng.random())
            if len(grp) > 1:
                r_idxs = np.asarray(grp[1:], dtype=np.int64)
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


def build_arg_block_cumsum(cats_mmap: np.ndarray, block: int = 0):
    n = int(len(cats_mmap))
    blk = int(block) if int(block) > 0 else (256 if n >= 131072 else 32)
    n_blk = (n + blk - 1) // blk
    cs = np.zeros(n_blk + 1, dtype=np.int64)
    if n == 0:
        return cs, blk
    chunk_blks = 262144  # 64M tokens at blk=256 (<=64MB transient boolean buffer)
    chunk_toks = chunk_blks * blk
    pos = 0
    b_idx = 1
    while pos < n:
        end = min(n, pos + chunk_toks)
        sub = cats_mmap[pos:end]
        is_arg = (sub == 6) | (sub == 7)
        m = len(is_arg)
        full_m = (m // blk) * blk
        if full_m > 0:
            cnts = is_arg[:full_m].reshape(-1, blk).sum(axis=1, dtype=np.int64)
            cs[b_idx : b_idx + len(cnts)] = cnts
            b_idx += len(cnts)
        if full_m < m:
            cs[b_idx] = int(is_arg[full_m:].sum())
            b_idx += 1
        pos = end
    np.cumsum(cs, out=cs)
    return cs, blk


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    arg_cumsum: np.ndarray = None,
    arg_block: int = 256,
    argdense_k: int = 1,
    prop_exact_alpha: float = 0.15,
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    use_argdense = (arg_cumsum is not None) and (int(argdense_k) > 1) and (int(arg_block) > 0)
    cs_max_idx = (len(arg_cumsum) - 1) if use_argdense else 0
    k_cand = max(1, int(argdense_k))
    blk = max(1, int(arg_block))
    pe_alpha = max(0.0, min(1.0, float(prop_exact_alpha)))
    ep_i = int(epoch)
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
            h_pe = ((hv * 1664525 + ep_i * 1013904223 + T * 374761393) ^ 0x5BD1E995) & 0x7FFFFFFF
            h_pe = ((h_pe ^ (h_pe >> 15)) * 2246822519) & 0x7FFFFFFF
            if n_win > 1 and pe_alpha > 0.0 and (h_pe / 2147483648.0) < pe_alpha:
                w = ((h_pe >> 7) + ep_i) % n_win
            elif use_argdense and n_win > 1:
                best_w, best_cnt = 0, -1
                for c_i in range(k_cand):
                    h_c = ((hv * 2654435761) ^ ((ep_i * 2246822519) + (c_i * 3266489917))) & 0x7FFFFFFF
                    h_c = ((h_c ^ (h_c >> 15)) * 2246822519) & 0x7FFFFFFF
                    wc = h_c % n_win
                    if wc == 0:
                        c_lo, c_hi, c_sf = slo, slo + T, 0
                    elif wc == n_win - 1:
                        c_lo, c_hi, c_sf = shi - T, shi, warm
                    else:
                        off_w = wc * S
                        c_lo, c_hi, c_sf = slo + off_w, slo + off_w + T, warm
                    b_lo = min(cs_max_idx, (c_lo + c_sf) // blk)
                    b_hi = min(cs_max_idx, (c_hi + blk - 1) // blk)
                    cnt = int(arg_cumsum[max(b_lo, b_hi)] - arg_cumsum[b_lo])
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_w = wc
                w = best_w
            else:
                w = (ep_i + hv) % n_win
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
    arg_cumsum: np.ndarray = None,
    arg_block: int = 256,
    argdense_k: int = 1,
    prop_exact_alpha: float = 0.15,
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
                arg_cumsum=arg_cumsum, arg_block=arg_block, argdense_k=argdense_k,
                prop_exact_alpha=prop_exact_alpha,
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
                        arg_cumsum=arg_cumsum, arg_block=arg_block, argdense_k=argdense_k,
                        prop_exact_alpha=prop_exact_alpha,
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
    orphan_prefix: int = 512,
):
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    eff_orph = min(int(orphan_prefix), max(128, T // 16))
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            seg_cats = cats_mmap[a_lo + sf:a_hi]
            if orphan_damp and sf > 0 and eff_orph > sf:
                seg_cats = np.array(seg_cats, dtype=np.uint8, copy=True)
                pre = seg_cats[:min(len(seg_cats), eff_orph - int(sf))]
                pre[pre == 7] = 9
            cats[pos + sf:pos + L] = seg_cats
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
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (cleanly stopped & joined before exit)."""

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
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        extra_pool=None,
        autostart: bool = True,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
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
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.extra_pool = extra_pool

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, self.n_ep_steps)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self.p_idx = min(max(1, len(self._my_perm)) - 1, self.ep_step * self.bl)
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step
        self._init_p_idx = self.p_idx
        self.prim_items_consumed = 0

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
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
        if self.world * self.bl == self.B:
            self._my_perm = (
                self._perm[: self.n_ep_steps * self.B]
                .reshape(self.n_ep_steps, self.world, self.bl)[:, self.rank, :]
                .reshape(-1)
            )
        else:
            self._my_perm = np.asarray(
                [self._perm[s * self.B + (self.lo + j) % self.B] for s in range(self.n_ep_steps) for j in range(self.bl)],
                dtype=np.int64,
            )

    def cursor_state_primary(self):
        """Exact primary `/data/train` cursor `(ep, frac)` advancing ONLY on non-extra primary items consumed."""
        ep = self._init_ep
        p_i = self._init_p_idx
        rem = int(self.prim_items_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
            n_st = max(1, n_pad // self.B)
            n_items = max(1, n_st * self.bl)
            avail = max(0, n_items - p_i)
            if rem < avail:
                p_i += rem
                return ep, p_i / float(n_items)
            rem -= avail
            ep += 1
            p_i = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_st = max(1, n_pad // self.B)
        n_items = max(1, n_st * self.bl)
        return ep, p_i / float(n_items)

    def cursor_state(self, steps_consumed: int):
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
            self._init_p_idx = self.p_idx
            self.prim_items_consumed = 0
            self._started = True
            self._thr = threading.Thread(target=self._run, daemon=False)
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
        p_idx = self.p_idx
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        rng_ex = np.random.default_rng((self.data_seed, 271828, self.rank, T))
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.1)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                self._load_epoch(ep)
                prim_used = 0
                for j in range(self.bl):
                    used_extra = False
                    if self.extra_pool is not None and self.extra_pool.enabled:
                        p_tr, p_a, p_b = self.extra_pool.mix_probs()
                        if (p_a + p_b) > 1e-6:
                            u_ex = float(rng_ex.random())
                            if u_ex >= p_tr:
                                grp_ex = "a" if u_ex < (p_tr + p_a) else "b"
                                ex_bin = self.extra_pool.sample_bin(
                                    grp_ex, T, rng_ex,
                                    orphan_damp=self.orphan_damp,
                                    orphan_prefix=self.orphan_prefix,
                                )
                                if ex_bin is not None:
                                    ids_1d, cats_1d, elig_1d = ex_bin
                                    used_extra = True
                    if not used_extra:
                        if p_idx >= len(self._my_perm):
                            ep += 1
                            p_idx = 0
                            self._load_epoch(ep)
                        b_idx = int(self._my_perm[p_idx])
                        p_idx += 1
                        prim_used += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat

                item = (slot_idx, cu_len, mx, prim_used)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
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
        slot_idx, cu_len, mx, prim_used = item
        self.prim_items_consumed += int(prim_used)
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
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
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
        )
        self.free_q.put(slot_idx)
        return out


# --------------------- Training-Only Detached `<tool_call>` Multi-Token Prediction + Clock-WSD Schedule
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
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


# sr-69: step mode reproduces the clock-fraction schedule of the GAU control auto/153 (sr-30/exp01-abl-noptr-900s) step
# by step. That run's stage switches at clock fractions 0.20 / 0.70 fell at ~24.5% / ~81.8% of its steps (sr-30 #4d468e5:
# S1 822, S2 1920, S3 612 steps; S3 steps hold 2x the tokens). Mapping step fractions through these knots puts every
# clock-fraction knob (stages, WSD, anneal, MTP fade, SWA) on the same step as in the control.
CONTROL_STEP_KNOTS = ((0.0, 0.0), (822 / 3354, 0.20), (2742 / 3354, 0.70), (1.0, 1.0))


def step_clock_frac(s_frac: float) -> float:
    s_frac = min(1.0, max(0.0, s_frac))
    for (s0, c0), (s1, c1) in zip(CONTROL_STEP_KNOTS, CONTROL_STEP_KNOTS[1:]):
        if s_frac <= s1:
            return c0 + (c1 - c0) * (s_frac - s0) / (s1 - s0)
    return 1.0


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
):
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


def _filter_docs_with_args(doc_ids, cats_mmap: np.ndarray, offs: np.ndarray, T_w: int, stride: int, max_windows: int = 2):
    kept = []
    for d in doc_ids:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 8:
            continue
        lim = min(L, T_w + max(0, max_windows - 1) * stride)
        c = cats_mmap[lo:lo + lim]
        if int(np.sum((c == 6) | (c == 7))) >= 8:
            kept.append(int(d))
    return kept


def compute_args_marginal_prior(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    vocab_size: int,
    mpt: float = 8.0,
    args_only: bool = True,
    max_scan_docs: int = 0,
    repo_ids=None,
    repo_weight: str = "sqrt_repo",
) -> tuple[torch.Tensor, dict]:
    """Compute leak-free LSE0 (`logsumexp(prior) == 0.0`) marginal log-prior strictly on non-holdout `/data/train`."""
    V = int(vocab_size)
    n_docs = len(offs)
    train_docs = [d for d in range(n_docs) if d not in holdout_set]
    if max_scan_docs > 0 and len(train_docs) > max_scan_docs:
        sel = np.linspace(0, len(train_docs) - 1, max_scan_docs, dtype=np.int64)
        train_docs = [train_docs[int(i)] for i in sel]

    doc_w = None
    n_repos_used = 0
    if repo_weight == "sqrt_repo" and repo_ids is not None:
        repo_tok_sum: dict = {}
        doc_rkeys = []
        for d in train_docs:
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            if hi <= lo:
                doc_rkeys.append(None)
                continue
            if args_only:
                c_sl = cats_mmap[lo:hi]
                dm = int(np.count_nonzero((c_sl == 6) | (c_sl == 7)))
            else:
                dm = int(hi - lo)
            r_raw = int(repo_ids[d]) if d < len(repo_ids) else -1
            rk = ("r", r_raw) if r_raw >= 0 else ("u", d)
            doc_rkeys.append(rk)
            if dm > 0:
                repo_tok_sum[rk] = repo_tok_sum.get(rk, 0.0) + float(dm)
        tot_raw = sum(repo_tok_sum.values())
        n_repos_used = len(repo_tok_sum)
        if tot_raw > 0.0:
            tot_sqrt = sum(math.sqrt(v) for v in repo_tok_sum.values())
            g_scale = tot_raw / max(1e-12, tot_sqrt)
            rw_map = {k: g_scale / math.sqrt(v) for k, v in repo_tok_sum.items()}
            doc_w = [rw_map.get(rk, 0.0) if rk is not None else 0.0 for rk in doc_rkeys]

    cnt = np.zeros(V, dtype=np.float64)
    tot_args = 0
    for idx_d, d in enumerate(train_docs):
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        if hi <= lo:
            continue
        dw = 1.0 if doc_w is None else float(doc_w[idx_d])
        if dw <= 0.0 and doc_w is not None:
            continue
        t_sl = toks[lo:hi]
        if args_only:
            c_sl = cats_mmap[lo:hi]
            m = (c_sl == 6) | (c_sl == 7)
            if np.any(m):
                sub = np.asarray(t_sl[m], dtype=np.int64)
                tot_args += int(sub.size)
                cnt += dw * np.bincount(sub, minlength=V)[:V].astype(np.float64)
        else:
            sub = np.asarray(t_sl, dtype=np.int64)
            tot_args += int(sub.size)
            cnt += dw * np.bincount(sub, minlength=V)[:V].astype(np.float64)
    used_fallback = False
    if args_only and tot_args < 64:
        used_fallback = True
        cnt.fill(0.0)
        tot_args = 0
        for d in train_docs:
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            if hi > lo:
                sub = np.asarray(toks[lo:hi], dtype=np.int64)
                tot_args += int(sub.size)
                cnt += np.bincount(sub, minlength=V)[:V].astype(np.float64)
    eff_tot = float(cnt.sum())
    alpha = max(1.0, eff_tot / max(1.0, float(V) * max(1e-6, float(mpt))))
    lp = torch.from_numpy(np.log(cnt + alpha))
    prior = (lp - torch.logsumexp(lp, dim=0)).to(torch.float32)
    info = {
        "scanned_docs": int(len(train_docs)),
        "counted_toks": int(tot_args),
        "eff_mass": round(eff_tot, 1),
        "alpha": round(alpha, 3),
        "args_only": bool(args_only and not used_fallback),
        "repo_weight": str(repo_weight if doc_w is not None else "uniform"),
        "repos": int(n_repos_used),
        "mpt": float(mpt),
        "nonzero_vocab": int(np.sum(cnt > 0.0)),
        "prior_min": round(float(prior.min().item()), 4),
        "prior_max": round(float(prior.max().item()), 4),
    }
    return prior, info


_TAU_GRID = (0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08)


@torch.no_grad()
def eval_static_val_bpb(
    mdl: M.Inkling2Mini,
    ctok: M.CustomTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_eval,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    max_windows: int = 2,
    return_tau_cal: bool = False,
):
    """Evaluates unseen-repo `dev_bpb_tool_args` proxy at constant `fixed_N_loc` (zero `torch.compile` recompilations!)."""
    if not doc_ids_eval:
        return (0.0, 1.0, {}) if return_tau_cal else 0.0
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    # KNOWN_FAILURES.md #2: build flat window list sorted longest-first and shard by WINDOW across DDP ranks
    all_windows = []
    for d_ord, d in enumerate(doc_ids_eval):
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 4:
            continue
        pos = 0
        prev_end = 0
        w_cnt = 0
        half_id = int(d_ord & 1)
        while pos < L and w_cnt < max_windows:
            end = min(L, pos + T_w)
            w_len = end - pos
            sf = max(1, prev_end - pos)
            if sf < w_len:
                w_cats = cats_mmap[lo + pos:lo + end]
                arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                if len(arg_rel) > 0:
                    all_windows.append((w_len, int(lo + pos), int(lo + end), arg_rel, half_id))
            if end >= L:
                break
            prev_end = end
            pos += stride
            w_cnt += 1
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    pad_np = np.empty(eval_len, dtype=np.int64)
    tot_nll = 0.0
    tot_bytes = 0
    n_taus = len(_TAU_GRID)
    half_nll = np.zeros((2, n_taus), dtype=np.float64) if return_tau_cal else None
    half_bytes = np.zeros(2, dtype=np.float64) if return_tau_cal else None
    W_bf16 = mdl.effective_head_weight().to(torch.bfloat16 if device.type == "cuda" else torch.float32)
    eff_b = mdl.effective_head_bias()
    b_f32 = eff_b.detach().float().to(device) if eff_b is not None else None

    with M.uncompiled_blocks():
        for w_len, a_lo, a_hi, arg_rel, half_id in local_windows:
            pad_np.fill(bos_id)
            pad_np[:w_len] = toks[a_lo:a_hi]
            _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
            ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
            h = mdl.hidden(ids_1d, cu, mx)

            pred_idx = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
            tgt_np = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
            tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
            h_arg = h.index_select(0, pred_idx)
            logits_arg = F.linear(h_arg, W_bf16).float()
            if b_f32 is not None:
                logits_arg = logits_arg + b_f32.unsqueeze(0)
            w_bytes = int(pb_lens[tgt_np].sum())
            tot_nll += float(F.cross_entropy(logits_arg, tgt_t, reduction="sum").item())
            tot_bytes += w_bytes
            if return_tau_cal:
                half_bytes[half_id] += float(w_bytes)
                for ti, tau_v in enumerate(_TAU_GRID):
                    sc_logits = logits_arg if tau_v == 1.0 else (logits_arg * (1.0 / tau_v))
                    half_nll[half_id, ti] += float(F.cross_entropy(sc_logits, tgt_t, reduction="sum").item())

    if not return_tau_cal:
        t_vec = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
        b_all = float(t_vec[1].item())
        return float(t_vec[0].item()) / (b_all * math.log(2.0)) if b_all > 0 else 99.0

    pack = np.concatenate([[tot_nll, float(tot_bytes)], half_bytes, half_nll.reshape(-1)])
    t_vec = torch.from_numpy(pack).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    arr = t_vec.cpu().numpy()
    b_all = float(arr[1])
    base_bpb = float(arr[0]) / (b_all * math.log(2.0)) if b_all > 0 else 99.0
    hb = arr[2:4]
    hn = arr[4:].reshape(2, n_taus)
    tau_star = 1.0
    cal_info = {"tau_star": 1.0, "accepted": False, "base_bpb": round(base_bpb, 6)}
    if hb[0] > 0 and hb[1] > 0:
        ln2 = math.log(2.0)
        bpb_a = hn[0] / (hb[0] * ln2)
        bpb_b = hn[1] / (hb[1] * ln2)
        bpb_full = (hn[0] + hn[1]) / ((hb[0] + hb[1]) * ln2)
        idx_1 = _TAU_GRID.index(1.00)
        ia = int(np.argmin(bpb_a))
        ib = int(np.argmin(bpb_b))
        ifull = int(np.argmin(bpb_full))
        ok_oos = (
            (bpb_a[ib] < bpb_a[idx_1] - 1e-4)
            and (bpb_b[ia] < bpb_b[idx_1] - 1e-4)
            and (bpb_full[ifull] < bpb_full[idx_1] - 2e-4)
        )
        if ok_oos:
            tau_star = float(_TAU_GRID[ifull])
        cal_info = {
            "tau_star": tau_star,
            "accepted": bool(ok_oos and tau_star != 1.0),
            "tau_a": float(_TAU_GRID[ia]),
            "tau_b": float(_TAU_GRID[ib]),
            "tau_full": float(_TAU_GRID[ifull]),
            "base_bpb": round(float(bpb_full[idx_1]), 6),
            "cal_bpb": round(float(bpb_full[ifull if ok_oos else idx_1]), 6),
            "gain": round(float(bpb_full[idx_1] - bpb_full[ifull if ok_oos else idx_1]), 6),
        }
    return float(cal_info.get("cal_bpb", base_bpb)), tau_star, cal_info


_RHO_GRID = (0.76, 0.84, 0.92, 1.00, 1.08, 1.16, 1.24)  # prior-to-LLR ratio `rho = alpha_b / s_W` (idx 3 == 1.00)
_ID_LLR_SCALES = tuple(round(0.76 + 0.02 * k, 2) for k in range(25))  # 0.76 .. 1.24 (idx 12 == 1.00)
_ID_LLR_GRID = (
    (32.0, 0.0), (64.0, 0.0), (128.0, 0.0),
    (16.0, 32.0), (32.0, 32.0), (64.0, 32.0),
    (16.0, 64.0), (32.0, 64.0), (64.0, 64.0),
    (16.0, 128.0), (32.0, 128.0), (64.0, 128.0),
)


def _select_post_id_scales(
    tn_fit: np.ndarray,
    tc_fit: np.ndarray,
    m_tok: float,
    m_grp: float,
    canon_arr: np.ndarray | None,
) -> np.ndarray:
    """Empirical-Bayes token scale selector with optional canonical-surface group shrinkage (`hier_post_id_tau`)."""
    n_sc, V = tn_fit.shape
    cnt_tot = float(max(1, int(tc_fit.sum())))
    mean_c = tn_fit.sum(axis=1, keepdims=True) / cnt_tot  # [S, 1]
    g_best = int(np.argmin(mean_c[:, 0]))
    if m_grp <= 0.0 or canon_arr is None:
        ch = np.argmin(m_tok * mean_c + tn_fit, axis=0)
        ch[tc_fit == 0] = g_best
        return ch
    grp_cnt = np.bincount(canon_arr, weights=tc_fit.astype(np.float64), minlength=V)
    grp_nll = np.zeros((n_sc, V), dtype=np.float64)
    for si in range(n_sc):
        grp_nll[si] = np.bincount(canon_arr, weights=tn_fit[si], minlength=V)
    grp_prior = (grp_nll + m_grp * mean_c) / np.maximum(1.0, grp_cnt[None, :] + m_grp)
    tok_prior = grp_prior[:, canon_arr]
    ch = np.argmin(m_tok * tok_prior + tn_fit, axis=0)
    unseen_both = (tc_fit == 0) & (grp_cnt[canon_arr] <= 0.0)
    ch[unseen_both] = g_best
    return ch


@torch.no_grad()
def fit_oos_id_llr(
    mdl: M.Inkling2Mini,
    ctok: M.CustomTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_eval,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    canon_lut: np.ndarray | None = None,
    max_windows: int = 3,
    enable_tau: bool = True,
    enable_id_llr: bool = True,
    force_apply: bool = False,
) -> dict:
    """Exact distributed 2-fold repo-disjoint out-of-fold 2-stage `2D-LP (s_W, alpha_b)` + `hier_post_id_tau` selector."""
    if not doc_ids_eval or len(doc_ids_eval) < 2:
        return {
            "accepted_tau": False,
            "accepted_2dlp": False,
            "accepted_id_llr": False,
            "s_global": 1.0,
            "rho_star": 1.0,
            "reason": "too_few_docs",
        }

    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    V = int(mdl.c["vocab"])
    n_rho = len(_RHO_GRID)
    n_sc = len(_ID_LLR_SCALES)
    idx_r1 = _RHO_GRID.index(1.00)
    idx_1 = _ID_LLR_SCALES.index(1.00)
    canon_arr = (
        np.clip(np.asarray(canon_lut, dtype=np.int64)[:V], 0, max(0, V - 1))
        if (canon_lut is not None and len(canon_lut) >= V)
        else None
    )

    all_windows = []
    for d_ord, d in enumerate(doc_ids_eval):
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 4:
            continue
        pos, prev_end, w_cnt = 0, 0, 0
        half_id = int(d_ord & 1)
        while pos < L and w_cnt < max_windows:
            end = min(L, pos + T_w)
            w_len = end - pos
            sf = max(1, prev_end - pos)
            if sf < w_len:
                w_cats = cats_mmap[lo + pos:lo + end]
                arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                if len(arg_rel) > 0:
                    all_windows.append((w_len, int(lo + pos), int(lo + end), arg_rel, half_id))
            if end >= L:
                break
            prev_end = end
            pos += stride
            w_cnt += 1
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    mat_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_mat = mdl.effective_head_weight().detach().to(device=device, dtype=mat_dt)
    eff_b = mdl.effective_head_bias()
    has_nonzero_b = eff_b is not None and bool((eff_b.detach().abs().max() > 1e-8).item())
    b_f32 = eff_b.detach().float().to(device) if eff_b is not None else torch.zeros(V, device=device, dtype=torch.float32)

    pad_np = np.empty(eval_len, dtype=np.int64)
    half_bytes = np.zeros(2, dtype=np.float64)
    full_nll_half = np.zeros((2, n_rho, n_sc), dtype=np.float64)
    cached_chunks = []

    # Pass A: 1 uncompiled forward pass over local windows; collect compact `(h_arg, prev_t, tgt_t, half_id)` rows
    with M.uncompiled_blocks():
        for w_len, a_lo, a_hi, arg_rel, half_id in local_windows:
            pad_np.fill(bos_id)
            pad_np[:w_len] = toks[a_lo:a_hi]
            _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
            ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
            h = mdl.hidden(ids_1d, cu, mx)

            pred_idx = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
            prev_t = ids_1d.index_select(0, pred_idx)
            tgt_np = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
            tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
            h_arg = h.index_select(0, pred_idx).to(mat_dt)
            half_bytes[half_id] += float(pb_lens[tgt_np].sum())
            cached_chunks.append((h_arg, prev_t, tgt_t, half_id))

    if cached_chunks:
        h_all = torch.cat([c[0] for c in cached_chunks], dim=0)
        p_all = torch.cat([c[1] for c in cached_chunks], dim=0)
        y_all = torch.cat([c[2] for c in cached_chunks], dim=0)
        hid_all = torch.cat(
            [torch.full((c[0].shape[0],), int(c[3]), device=device, dtype=torch.long) for c in cached_chunks],
            dim=0,
        )
        del cached_chunks
    else:
        h_all = p_all = y_all = hid_all = None

    # Stage 1 (`2D-LP`: `(rho, s)` where `z = s * (h @ W^T + rho * b)`) evaluated in 2048-row chunks
    if h_all is not None:
        m_tot = int(h_all.shape[0])
        active_rhos = range(n_rho) if has_nonzero_b else (idx_r1,)
        for st in range(0, m_tot, 2048):
            ed = min(m_tot, st + 2048)
            llr_c = F.linear(h_all[st:ed], W_mat).float()
            y_c = y_all[st:ed]
            hid_c = hid_all[st:ed]
            m0 = hid_c == 0
            m1 = hid_c == 1
            has0 = bool(m0.any().item())
            has1 = bool(m1.any().item())
            for ri in active_rhos:
                rho = _RHO_GRID[ri]
                base_c = llr_c + (b_f32 if rho == 1.0 else (b_f32 * rho)).unsqueeze(0)
                for si, sc in enumerate(_ID_LLR_SCALES):
                    sc_c = base_c if sc == 1.0 else (base_c * sc)
                    ce_c = F.cross_entropy(sc_c, y_c, reduction="none")
                    if has0:
                        full_nll_half[0, ri, si] += float(ce_c[m0].sum().item())
                    if has1:
                        full_nll_half[1, ri, si] += float(ce_c[m1].sum().item())
        if not has_nonzero_b:
            for ri in range(n_rho):
                if ri != idx_r1:
                    full_nll_half[:, ri, :] = full_nll_half[:, idx_r1, :]

    pack_a = np.concatenate([half_bytes, full_nll_half.reshape(-1)])
    t_pack_a = torch.from_numpy(pack_a).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(t_pack_a, op=dist.ReduceOp.SUM)
    arr_a = t_pack_a.cpu().numpy()
    hb = arr_a[:2]
    fn = arr_a[2:].reshape(2, n_rho, n_sc)
    ln2 = math.log(2.0)
    tot_b = float(hb[0] + hb[1])
    if tot_b <= 0.0:
        return {
            "accepted_tau": False,
            "accepted_2dlp": False,
            "accepted_id_llr": False,
            "s_global": 1.0,
            "rho_star": 1.0,
            "reason": "zero_bytes",
        }

    uncal_bpb = float((fn[0, idx_r1, idx_1] + fn[1, idx_r1, idx_1]) / (tot_b * ln2))
    s_global = 1.0
    rho_star = 1.0
    ri_ref = idx_r1
    si_ref = idx_1
    rho_oof_0, si_oof_0 = 1.0, idx_1
    rho_oof_1, si_oof_1 = 1.0, idx_1
    accepted_tau = False
    accepted_2dlp = False
    oof_stage1_bpb = uncal_bpb

    if enable_tau and hb[0] > 0.0 and hb[1] > 0.0:
        bpb_0 = fn[0] / (hb[0] * ln2)
        bpb_1 = fn[1] / (hb[1] * ln2)
        bpb_f = (fn[0] + fn[1]) / (tot_b * ln2)

        # 1D `(rho=1.0, s)` OOF check
        ig0 = int(np.argmin(bpb_0[idx_r1]))
        ig1 = int(np.argmin(bpb_1[idx_r1]))
        igf = int(np.argmin(bpb_f[idx_r1]))
        oof_1d = float((fn[0, idx_r1, ig1] + fn[1, idx_r1, ig0]) / (tot_b * ln2))
        ok_1d = (
            (bpb_0[idx_r1, ig1] < bpb_0[idx_r1, idx_1] - 1e-4)
            and (bpb_1[idx_r1, ig0] < bpb_1[idx_r1, idx_1] - 1e-4)
            and (bpb_f[idx_r1, igf] < bpb_f[idx_r1, idx_1] - 2e-4)
        )

        # 2D `(rho, s)` OOF check against BOTH uncalibrated `(1, 1)` and 1D `(1, s)`
        ir0, is0 = (int(x) for x in np.unravel_index(int(np.argmin(bpb_0)), (n_rho, n_sc)))
        ir1, is1 = (int(x) for x in np.unravel_index(int(np.argmin(bpb_1)), (n_rho, n_sc)))
        irf, isf = (int(x) for x in np.unravel_index(int(np.argmin(bpb_f)), (n_rho, n_sc)))
        oof_2d = float((fn[0, ir1, is1] + fn[1, ir0, is0]) / (tot_b * ln2))
        ref_1d_0 = min(bpb_0[idx_r1, idx_1], bpb_0[idx_r1, ig1] if ok_1d else bpb_0[idx_r1, idx_1])
        ref_1d_1 = min(bpb_1[idx_r1, idx_1], bpb_1[idx_r1, ig0] if ok_1d else bpb_1[idx_r1, idx_1])
        ref_1d_oof = min(uncal_bpb, oof_1d if ok_1d else uncal_bpb)
        ok_2d = (
            has_nonzero_b
            and (bpb_0[ir1, is1] < ref_1d_0 - 5e-5)
            and (bpb_1[ir0, is0] < ref_1d_1 - 5e-5)
            and (oof_2d < ref_1d_oof - 1e-4)
            and (bpb_f[irf, isf] < uncal_bpb - 2e-4)
        )

        if ok_2d and (irf != idx_r1 or isf != idx_1):
            rho_star = float(_RHO_GRID[irf])
            s_global = float(_ID_LLR_SCALES[isf])
            ri_ref, si_ref = irf, isf
            rho_oof_0, si_oof_0 = float(_RHO_GRID[ir1]), is1
            rho_oof_1, si_oof_1 = float(_RHO_GRID[ir0]), is0
            accepted_tau = True
            accepted_2dlp = (irf != idx_r1)
            oof_stage1_bpb = oof_2d
        elif ok_1d and igf != idx_1:
            rho_star = 1.0
            s_global = float(_ID_LLR_SCALES[igf])
            ri_ref, si_ref = idx_r1, igf
            rho_oof_0, si_oof_0 = 1.0, ig1
            rho_oof_1, si_oof_1 = 1.0, ig0
            accepted_tau = True
            accepted_2dlp = False
            oof_stage1_bpb = oof_1d

    ref_bpb_full = float((fn[0, ri_ref, si_ref] + fn[1, ri_ref, si_ref]) / (tot_b * ln2))
    info = {
        "accepted_tau": bool(accepted_tau),
        "accepted_2dlp": bool(accepted_2dlp),
        "accepted_id_llr": False,
        "mode": "2d_lp" if accepted_2dlp else "post_logit",
        "s_global": round(float(s_global), 4),
        "rho_star": round(float(rho_star), 4),
        "alpha_b": round(float(s_global * rho_star), 4),
        "tau_star": round(1.0 / float(s_global), 6),
        "uncal_bpb": round(uncal_bpb, 6),
        "oof_stage1_bpb": round(oof_stage1_bpb, 6),
        "global_tau_bpb": round(ref_bpb_full, 6),
    }

    if not (enable_id_llr or force_apply):
        return info

    # Pass B: strictly out-of-fold Stage-1 base logits (`rho_oof_0` on fold 0, `rho_oof_1` on fold 1) -> `[2, S, V]`
    tok_nll_half = torch.zeros((2, n_sc, V), device=device, dtype=torch.float64)
    tok_cnt_half = torch.zeros((2, V), device=device, dtype=torch.int64)
    b_row_0 = (b_f32 if rho_oof_0 == 1.0 else (b_f32 * rho_oof_0)).unsqueeze(0)
    b_row_1 = (b_f32 if rho_oof_1 == 1.0 else (b_f32 * rho_oof_1)).unsqueeze(0)

    if h_all is not None:
        m_tot = int(h_all.shape[0])
        for st in range(0, m_tot, 2048):
            ed = min(m_tot, st + 2048)
            llr_c = F.linear(h_all[st:ed], W_mat).float()
            p_c = p_all[st:ed]
            y_c = y_all[st:ed]
            hid_c = hid_all[st:ed]
            m0 = hid_c == 0
            m1 = hid_c == 1
            has0 = bool(m0.any().item())
            has1 = bool(m1.any().item())
            if has0:
                p0 = p_c[m0]
                y0 = y_c[m0]
                full0 = llr_c[m0] + b_row_0
                tok_cnt_half[0].index_add_(0, p0, torch.ones_like(p0, dtype=torch.int64))
                for si, sc in enumerate(_ID_LLR_SCALES):
                    sc0 = full0 if sc == 1.0 else (full0 * sc)
                    ce0 = F.cross_entropy(sc0, y0, reduction="none").to(torch.float64)
                    tok_nll_half[0, si].index_add_(0, p0, ce0)
            if has1:
                p1 = p_c[m1]
                y1 = y_c[m1]
                full1 = llr_c[m1] + b_row_1
                tok_cnt_half[1].index_add_(0, p1, torch.ones_like(p1, dtype=torch.int64))
                for si, sc in enumerate(_ID_LLR_SCALES):
                    sc1 = full1 if sc == 1.0 else (full1 * sc)
                    ce1 = F.cross_entropy(sc1, y1, reduction="none").to(torch.float64)
                    tok_nll_half[1, si].index_add_(0, p1, ce1)

    if use_ddp and world > 1:
        dist.all_reduce(tok_nll_half, op=dist.ReduceOp.SUM)
        dist.all_reduce(tok_cnt_half, op=dist.ReduceOp.SUM)

    tn = tok_nll_half.cpu().numpy()
    tc = tok_cnt_half.cpu().numpy()
    del tok_nll_half, tok_cnt_half

    cnt0 = int(tc[0].sum())
    cnt1 = int(tc[1].sum())
    cnt_full = cnt0 + cnt1
    if cnt_full <= 0 or ((not force_apply) and (hb[0] <= 0.0 or hb[1] <= 0.0 or cnt0 <= 0 or cnt1 <= 0)):
        info["reason"] = "insufficient_half_counts"
        return info

    v_idx = np.arange(V, dtype=np.int64)
    best_cv_bpb = 999.0
    best_m_prior = 32.0
    best_m_grp = 64.0 if canon_arr is not None else 0.0
    best_oos_0 = 999.0
    best_oos_1 = 999.0
    flat_cv_bpb = 999.0
    hier_cv_bpb = 999.0
    if hb[0] > 0.0 and hb[1] > 0.0 and cnt0 > 0 and cnt1 > 0:
        for m_pr, m_gp in _ID_LLR_GRID:
            if m_gp > 0.0 and canon_arr is None:
                continue
            ch0 = _select_post_id_scales(tn[0], tc[0], m_pr, m_gp, canon_arr)
            ch1 = _select_post_id_scales(tn[1], tc[1], m_pr, m_gp, canon_arr)
            nll_oos_1 = float(tn[1, ch0, v_idx].sum())
            nll_oos_0 = float(tn[0, ch1, v_idx].sum())
            cv_bpb = (nll_oos_0 + nll_oos_1) / (tot_b * ln2)
            if m_gp <= 0.0:
                flat_cv_bpb = min(flat_cv_bpb, cv_bpb)
            else:
                hier_cv_bpb = min(hier_cv_bpb, cv_bpb)
            if cv_bpb < best_cv_bpb:
                best_cv_bpb = cv_bpb
                best_m_prior = float(m_pr)
                best_m_grp = float(m_gp)
                best_oos_0 = nll_oos_0 / (hb[0] * ln2)
                best_oos_1 = nll_oos_1 / (hb[1] * ln2)

        ref_0 = float(tn[0, si_oof_0].sum()) / (hb[0] * ln2)
        ref_1 = float(tn[1, si_oof_1].sum()) / (hb[1] * ln2)
        ref_f = float(tn[0, si_oof_0].sum() + tn[1, si_oof_1].sum()) / (tot_b * ln2)
        ok_id_llr = (
            (best_oos_0 < ref_0 - 1e-4)
            and (best_oos_1 < ref_1 - 1e-4)
            and (best_cv_bpb < ref_f - 2e-4)
        )
        info.update({
            "mode": ("2d_lp+" if accepted_2dlp else "") + ("hier_post_id_tau" if best_m_grp > 0.0 else "post_id_tau"),
            "prior_m": float(best_m_prior),
            "group_m": float(best_m_grp),
            "flat_cv_bpb": round(float(flat_cv_bpb), 6),
            "hier_cv_bpb": round(float(hier_cv_bpb), 6) if hier_cv_bpb < 900.0 else None,
            "ref_bpb_0": round(float(ref_0), 6),
            "ref_bpb_1": round(float(ref_1), 6),
            "oos_bpb_0": round(float(best_oos_0), 6),
            "oos_bpb_1": round(float(best_oos_1), 6),
            "oos_cv_bpb": round(float(best_cv_bpb), 6),
            "oos_gain_vs_tau": round(float(ref_f - best_cv_bpb), 6),
            "oos_gain_vs_uncal": round(float(uncal_bpb - best_cv_bpb), 6),
        })
    else:
        ok_id_llr = False

    if ok_id_llr or force_apply:
        if abs(rho_oof_0 - rho_star) < 1e-9 and abs(rho_oof_1 - rho_star) < 1e-9:
            tn_full = tn[0] + tn[1]
        else:
            tn_star_t = torch.zeros((n_sc, V), device=device, dtype=torch.float64)
            b_row_s = (b_f32 if rho_star == 1.0 else (b_f32 * rho_star)).unsqueeze(0)
            if h_all is not None:
                m_tot = int(h_all.shape[0])
                for st in range(0, m_tot, 2048):
                    ed = min(m_tot, st + 2048)
                    full_s = F.linear(h_all[st:ed], W_mat).float() + b_row_s
                    p_c = p_all[st:ed]
                    y_c = y_all[st:ed]
                    for si, sc in enumerate(_ID_LLR_SCALES):
                        sc_s = full_s if sc == 1.0 else (full_s * sc)
                        ce_s = F.cross_entropy(sc_s, y_c, reduction="none").to(torch.float64)
                        tn_star_t[si].index_add_(0, p_c, ce_s)
            if use_ddp and world > 1:
                dist.all_reduce(tn_star_t, op=dist.ReduceOp.SUM)
            tn_full = tn_star_t.cpu().numpy()
            del tn_star_t
        tc_full = tc[0] + tc[1]
        ch_full = _select_post_id_scales(tn_full, tc_full, best_m_prior, best_m_grp, canon_arr)
        s_vec = np.asarray(_ID_LLR_SCALES, dtype=np.float32)[ch_full]
        if force_apply and float(np.max(np.abs(s_vec - float(s_global)))) < 1e-6:
            # Ensure non-trivial buffer exercise during `--id_llr_force 1` smoke verification
            s_vec[0] = float(s_global) * 0.98
        info["accepted_id_llr"] = True
        info["forced"] = bool(force_apply and not ok_id_llr)
        info["n_active_toks"] = int(np.count_nonzero(tc_full > 0))
        info["s_vec"] = s_vec
    return info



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


def run_pre_cuda_fused_setup(args, rank: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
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
        meta_scanner = None
        tmp_dir = None
        try:
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

            t_tok0 = time.perf_counter()
            extra_fit_dir = os.path.join(train_dir, "extra")
            ctok = fit_custom_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=(64 if (0 < args.max_steps <= 16 and args.seq_len < 8192) else args.tok_fit_docs),
                seed=args.seed,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
                use_system_macros=bool(args.use_system_macros),
                extra_root=extra_fit_dir,
                use_extra=bool(args.use_extra),
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0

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
                "error": None,
                "tmp_dir": tmp_dir,
                "total_toks": int(total_toks),
                "n_docs": int(len(offs)),
                "n_total_docs": int(n_total),
                "tok_fit_s": round(t_tok_fit, 2),
                "retok_s": retok_s,
                "workers": int(eff_workers),
                "cal_mb_s_1c": round(cal_mb_s, 2),
                "n_system_macros": int(len(ctok.system_bodies)),
            }
            tmp_flag = ready_flag + f".tmp.{os.getpid()}"
            with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                json.dump(ready_info, f_rf)
            os.replace(tmp_flag, ready_flag)
        except BaseException as exc:
            traceback.print_exc()
            if meta_scanner is not None:
                try:
                    meta_scanner.cleanup_tmp()
                except Exception:
                    pass
            if tmp_dir and os.path.isdir(tmp_dir):
                try:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                except Exception:
                    pass
            try:
                err_flag = ready_flag + f".err.{os.getpid()}"
                with open(err_flag, "w", encoding="utf-8") as f_ef:
                    json.dump({"ts": time.time(), "error": repr(exc), "tmp_dir": tmp_dir}, f_ef)
                os.replace(err_flag, ready_flag)
            except Exception:
                pass
            raise
    else:
        meta_scanner = None
        repo_fb_list = None
        t_wait0 = time.perf_counter()
        ready_info = None
        while time.perf_counter() - t_wait0 < 480.0:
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
        if ready_info.get("error"):
            raise RuntimeError(f"rank-0 pre-CUDA setup failed: {ready_info['error']}")
        tmp_dir = str(ready_info["tmp_dir"])
        total_toks = int(ready_info["total_toks"])
        t_tok_fit = float(ready_info["tok_fit_s"])
        ctok = M.CustomTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.load(os.path.join(tmp_dir, "doc_indices.npy"))
        prompt_hashes = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
        sess_hashes = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, tmp_dir, ready_info, ready_flag,
    )


def _build_inkling_cfg(args, vocab_size: int, bos_id: int, eos_id: int, seq_len: int, eot_id: int = -1) -> dict:
    hd = int(args.head_dim)
    d_rel = int(args.d_rel)
    return dict(
        M.CONFIG,
        vocab=int(vocab_size),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        eot_id=int(eot_id),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(args.sliding_window),
        sliding_window_pattern=int(args.sliding_window_pattern),
        full_attn_offset=int(args.full_attn_offset),
        d_rel=d_rel,
        rel_extent=int(args.rel_extent),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_num_passes=int(args.loop_passes),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_gate_rank=int(args.loop_gate_rank),
        attn_mode=str(args.attn_mode),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        fourier_rope_full=bool(args.fourier_rope_full),
        use_ar2=bool(args.use_ar2),
        ar_reset_boundary=bool(args.ar_reset_boundary),
        carrier_partial_nope_full=bool(args.carrier_partial_nope_full),
        rope_theta_sliding=float(args.rope_theta_sliding),
        rope_theta_full=float(args.rope_theta_full),
        use_key_rmsnorm=bool(args.use_key_rmsnorm),
        use_sublayer_scale=bool(args.use_sublayer_scale),
        sublayer_attn_init=float(args.sublayer_attn_init),
        sublayer_mlp_init=float(args.sublayer_mlp_init),
        mlp_down_radius_scale=float(args.mlp_down_radius_scale),
        pack_proj=bool(args.pack_proj),
        use_xsa_full=bool(args.use_xsa_full),
        use_dense_ve=bool(args.use_dense_ve),
        use_smear=bool(args.use_smear),
        smear_cap=float(args.smear_cap),
        smear_bias_init=float(args.smear_bias_init),
        use_hydra_lex=bool(args.use_hydra_lex),
        hydra_vocab=int(args.hydra_vocab),
        hydra_heads=int(args.hydra_heads),
        hydra_orders=tuple(int(x.strip()) for x in str(args.hydra_orders).split(",") if x.strip()),
        hydra_dim=int(args.hydra_dim),
        hydra_canon=bool(args.hydra_canon),
        hydra_l0_attn=bool(args.hydra_l0_attn),
        use_hydra_msconv=bool(args.use_hydra_msconv),
        hydra_msconv_widths=tuple(int(x.strip()) for x in str(args.hydra_msconv_widths).split(",") if x.strip()),
        hydra_msconv_proj=bool(args.hydra_msconv_proj),
        use_holo_dual=bool(args.use_holo_dual),
        use_boundary_msar=bool(args.use_boundary_msar),
        boundary_msar_mode=str(args.boundary_msar_mode),
        use_mlp_x0_gate=bool(args.use_mlp_x0_gate),
        mlp_x0_init=float(args.mlp_x0_init),
        use_canon_d=bool(args.use_canon_d),
        use_canon_q=bool(args.use_canon_q),
        canon_q_mode=str(args.canon_q_mode),
        use_head_bias=bool(args.use_head_marginal),
        use_learn_head_bias=bool(args.use_head_marginal and args.use_learn_head_bias),
        indep_head=bool(args.indep_head),
        checkpoint_loop=bool(args.checkpoint_loop),
        split_checkpoint_loop=bool(args.split_checkpoint_loop),
        emb_drop=float(args.emb_drop),
    )


def _build_norm_swa_state_dict(plain_swa_sd: dict, raw_final_sd: dict) -> dict:
    """Projects 2D non-embedding matrices of `plain_swa_sd` back onto their `raw_final_sd` Frobenius spheres."""
    out = {}
    for k, v_avg in plain_swa_sd.items():
        v_fin = raw_final_sd[k]
        if v_avg.ndim == 2 and k != "embed.weight":
            fin_norm = float(torch.linalg.matrix_norm(v_fin.float()).item())
            avg_norm = float(torch.linalg.matrix_norm(v_avg.float()).item())
            if avg_norm > 1e-12 and fin_norm > 0.0:
                out[k] = v_avg * (fin_norm / avg_norm)
            else:
                out[k] = v_avg.clone()
        else:
            out[k] = v_avg.clone()
    return out


def run_peak_gpu_preflight(args, max_local_toks: int, T_final: int, device: torch.device, rank: int, world: int, use_ddp: bool):
    """KNOWN_FAILURES.md #6: runs a peak-shape `(N_loc = max_local_toks)` fwd+CE+bwd BEFORE CPU BPE/retok setup,
    both verifying HBM headroom in `<10s` and pre-compiling Inductor/Triton graphs outside `clock`.
    """
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    V_pf = int(args.target_vocab)
    bos_pf, eos_pf = V_pf - 12, V_pf - 11
    pf_cfg = _build_inkling_cfg(args, V_pf, bos_pf, eos_pf, T_final)
    pf_model = M.Inkling2Mini(pf_cfg).to(device)
    pf_model.train()

    N_loc = int(max_local_toks)
    B_loc = max(1, N_loc // max(1, T_final))
    # Worst-case `max_seqlen == T_final` (zero mid-window `<eos>` resets) to bound full-32K attention + activation HBM
    ids_pf = torch.randint(0, max(2, V_pf - 16), (B_loc, T_final), device=device, dtype=torch.long)
    cu_pf, mx_pf = M.doc_boundaries(ids_pf, eos_id=eos_pf)
    tgt_pf = torch.randint(0, max(2, V_pf - 16), (N_loc,), device=device, dtype=torch.long)
    w_pf = torch.ones(N_loc, device=device, dtype=torch.float32)
    am_pf = torch.ones(N_loc, device=device, dtype=torch.float32)
    w_sum_pf = torch.tensor(float(N_loc), device=device, dtype=torch.float32)
    ce_chunk_pf = min(int(args.ce_chunk), N_loc)
    ce_ws_pf = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_pf, vocab=V_pf, hidden=int(args.hidden), device=device, world=1, alloc_wgrad=True
    )
    W_pf = pf_model.lm_head.weight.detach().to(torch.bfloat16).requires_grad_(True)
    b_pf = pf_model.effective_head_bias()
    b_pf_act = b_pf.detach() if b_pf is not None else None
    gb_pf = torch.zeros(V_pf, device=device, dtype=torch.float32) if pf_model.b_delta is not None else None

    h_pf = pf_model.hidden(ids_pf.reshape(-1), cu_pf, mx_pf)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, W_pf, tgt_pf, w_pf, am_pf, w_sum_pf, None, 1.0, ce_ws_pf, None, None, None,
        None, 0.0, True, 1.0, False, True, float(args.z_loss), b_pf_act, gb_pf, float(args.ls_nonargs),
    )
    loss_pf.backward()
    torch.cuda.synchronize(device)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    res_gb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)

    del loss_pf, h_pf, W_pf, ce_ws_pf, ids_pf, cu_pf, tgt_pf, w_pf, am_pf, pf_model
    torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[preflight] peak N_loc={N_loc} (B_loc={B_loc}xT={T_final}, ckpt={int(bool(args.checkpoint_loop))},"
            f"split_ckpt={int(bool(args.split_checkpoint_loop))}) "
            f"fwd+bwd OK in {dt:.2f}s | peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB",
            flush=True,
        )
    return peak_gb, res_gb


def _run_main():
    t_wall0 = _PROCESS_T0
    t_start_epoch = time.time()
    args = parse()
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    rank_env = int(os.environ.get("RANK", "0"))
    use_ddp = world_env > 1

    retok_tmp_dir = None
    loader = None
    extra_pool = None
    meta_scanner = None
    try:
        # 0. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or initializing process group
        (
            tok_src_path, src_toks, src_offs, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, ready_info, ready_flag,
        ) = run_pre_cuda_fused_setup(args, rank_env, t_start_epoch)
        t_tok_fit = float(ready_info["tok_fit_s"])
        retok_stats = ready_info
        pretag_s = 0.0

        # 1. Initialize CUDA + DDP with >= 600s collective timeout (`KNOWN_FAILURES.md`)
        if use_ddp:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group(backend="nccl", timeout=timedelta(seconds=900), device_id=device)
            else:
                device = torch.device("cpu")
                dist.init_process_group(backend="gloo", timeout=timedelta(seconds=900))
            rank = dist.get_rank()
            world = dist.get_world_size()
            dist.barrier()
            if rank == 0 and os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass
        else:
            rank, world = 0, 1
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        smoke_mode = 0 < args.max_steps <= 16
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        # Constant-N_loc (`32,768` tok/GPU) 3-stage schedule:
        # S1: (16384, 16, 1) -> N_loc=32768, global=262,144 tok/step
        # S2: (32768,  8, 1) -> N_loc=32768, global=262,144 tok/step
        # S3: (32768,  8, 2) -> N_loc=32768, global=524,288 tok/step (0 OOM, 0 recompiles!)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            T2 = T_final
            B2 = B_final
            s3_ga = max(1, int(args.stage3_grad_accum)) if int(args.stage3_double_batch) > 0 else 1
            if s3_ga > 1:
                stages = [
                    (T1, B1, 1, float(args.stage1_end)),
                    (T2, B2, 1, float(args.stage2_end)),
                    (T_final, B_final, s3_ga, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, 1, float(args.stage1_end)),
                    (T2, B2, 1, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 1, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), int(ctok.vocab_size))] = None
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        # 2. Peak-shape GPU preflight + Inductor/Triton kernel pre-compilation outside `clock`
        if device.type == "cuda" and args.preflight and not smoke_mode:
            try:
                pf_oom = 0
                pf_peak = 0.0
                try:
                    pf_peak, _ = run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                except torch.cuda.OutOfMemoryError:
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                    pf_oom = 1
                if use_ddp:
                    oom_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
                    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                    pf_oom = int(oom_t[0].item() > 0.5)
                    pf_peak = float(oom_t[1].item())
                if (not bool(args.checkpoint_loop)) and (pf_oom or pf_peak > float(args.no_ckpt_max_gib)):
                    if rank == 0:
                        print(
                            f"[preflight] checkpoint_loop=0 hit oom={pf_oom} peak={pf_peak:.2f}GiB "
                            f"(cap={args.no_ckpt_max_gib:.1f}GiB); enabling split_checkpoint_loop synchronously across all ranks",
                            flush=True,
                        )
                    args.checkpoint_loop = 1
                    pf_oom = 0
                    pf_peak = 0.0
                    try:
                        pf_peak, _ = run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                    except torch.cuda.OutOfMemoryError:
                        traceback.print_exc()
                        torch.cuda.empty_cache()
                        pf_oom = 1
                    if use_ddp:
                        oom_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
                        dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                        pf_oom = int(oom_t[0].item() > 0.5)
                        pf_peak = float(oom_t[1].item())
                if pf_oom:
                    raise RuntimeError(f"GPU preflight OOM at N_loc={max_local_toks} (peak={pf_peak:.2f}GiB)")
            except Exception as pf_exc:
                if args.compile and "Compiler" in repr(pf_exc):
                    if rank == 0:
                        print(f"[warn] Inductor C++ compiler unavailable ({pf_exc}); falling back to eager+Triton", flush=True)
                    M._SLIDE_PRE = M._sliding_attn_pre
                    M._FULL_PRE = M._full_attn_pre
                    M._ATTN_POST = M._attn_out_and_sconv
                    M._MLP_POST = M._mlp_and_sconv
                    M._MSG_GATE = M._msg_gate_fn
                    OZ._muon_shard_c_row = OZ._muon_shard_step_row
                    OZ._muon_shard_c_col = OZ._muon_shard_step_col
                    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                    args.compile = 0
                    run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                else:
                    raise

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 3. Join overlapped metadata scan + Within-Repo PPS + Unseen-Repo Holdout Split (rank-0 exception safe!)
        if rank == 0:
            try:
                raw_meta, meta_s, meta_err = meta_scanner.join() if meta_scanner is not None else (None, 0.0, "no_scanner")
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
                else:
                    meta = raw_meta
                if meta is not None and repo_fb_list:
                    res_m, repos_m, insts_m = meta
                    repos_merged = [r if r else fb for r, fb in zip(repos_m, repo_fb_list)]
                    meta = (res_m, repos_merged, insts_m)
                elif meta is None and repo_fb_list:
                    meta = (np.full(len(offs), -1, dtype=np.int8), list(repo_fb_list), [""] * len(offs))

                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                k_hold = int(args.holdout_docs) if int(args.holdout_docs) > 0 else 0
                if smoke_mode and k_hold > 0:
                    k_hold = min(10, max(4, len(offs) // 12))
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    repo_norm_q=bool(args.repo_norm_q),
                )
                holdout_canon_set = set()
                holdout_crc_set = set()
                for _di in holdout_set:
                    if meta is not None and 0 <= int(_di) < len(meta[1]):
                        _ck = ED.canon_repo_key(meta[1][int(_di)])
                        if _ck:
                            holdout_canon_set.add(_ck)
                    if repo_fb_list is not None and 0 <= int(_di) < len(repo_fb_list):
                        _ck2 = ED.canon_repo_key(repo_fb_list[int(_di)])
                        if _ck2:
                            holdout_canon_set.add(_ck2)
                    _slo, _shi = int(offs[int(_di), 0]), int(offs[int(_di), 1])
                    if _shi > _slo:
                        _crc = ED.extract_norm_prompt_crc32(ctok.decode(toks[_slo:min(_shi, _slo + 32768)].tolist()))
                        if _crc:
                            holdout_crc_set.add(int(_crc))
                val_doc_ids = list(holdout_docs)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards,
                    holdout_docs, val_doc_ids, sorted(holdout_canon_set), sorted(holdout_crc_set),
                    p_inc, repo_ids, sel_stats, meta_s, meta_err,
                )
            except BaseException as exc:
                traceback.print_exc()
                n_d = len(offs)
                shard_of = np.zeros(n_d, dtype=np.int32)
                holdout_docs = []
                val_doc_ids = []
                p_inc = np.ones(n_d, dtype=np.float32)
                repo_ids = np.zeros(n_d, dtype=np.int32)
                plan_pkg = (
                    shard_of, 1, 1,
                    holdout_docs, val_doc_ids, [], [], p_inc, repo_ids,
                    {"fallback": True}, 0.0, f"plan_fallback:{exc!r}",
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, n_prompts, eff_shards,
            holdout_docs, val_doc_ids, holdout_canon_list, holdout_crc_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        extra_root = os.path.join(args.data, "train", "extra")
        if bool(args.use_extra) and os.path.isdir(extra_root):
            s1_p = tuple(float(x.strip()) for x in args.extra_s1.split(","))
            s2_p = tuple(float(x.strip()) for x in args.extra_s2.split(","))
            ex_max_docs = int(args.extra_max_docs_per_shard)
            ex_max_toks = int(args.extra_max_toks_per_shard)
            if smoke_mode and ex_max_docs <= 0:
                ex_max_docs = 6
            extra_pool = ED.ExtraCorpusPool(
                extra_root=extra_root,
                ctok=ctok,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                device=device,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                enabled=True,
                mode=args.extra_mode,
                s1_probs=s1_p,
                s2_probs=s2_p,
                anneal_start=float(args.extra_anneal_start),
                anneal_end=float(args.extra_anneal_end),
                holdout_repos=holdout_canon_list,
                holdout_prompt_crcs=holdout_crc_list,
                max_docs_per_shard=ex_max_docs,
                max_toks_per_shard=ex_max_toks,
                chunk_toks=200_000 if smoke_mode else 20_000_000,
                max_workers=2 if smoke_mode else 6,
                threads_per_worker=1 if smoke_mode else 2,
                argdense_k=int(args.argdense_k),
                prop_exact_alpha=float(args.prop_exact_alpha),
                dsir_tau=float(args.dsir_tau),
                antiloop_k=int(args.antiloop_k),
                log_fn=(lambda msg: print(msg, flush=True)),
            )
            extra_pool.set_frac(0.0)
            extra_pool.poll_ready()

        # 4. Build logical 24-layer attention-area cost model (`5:1` sliding-1024 : full-32K) + StageLoader cache
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id_cfg = -1 if eot_id_tok is None else int(eot_id_tok)
        mcfg = _build_inkling_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final, eot_id=eot_id_cfg)
        sw = int(mcfg["sliding_window_size"])
        sw_pat = max(1, int(mcfg["sliding_window_pattern"]))
        full_off = int(mcfg.get("full_attn_offset", 0))

        def _win_for_layer(l_i: int) -> int:
            if full_off > 0:
                is_full = (l_i >= full_off) and ((l_i - full_off) % sw_pat == 0)
            else:
                is_full = ((l_i + 1) % sw_pat == 0)
            return -1 if is_full else sw

        ls_i, le_i, n_lp = int(mcfg["loop_start"]), int(mcfg["loop_end"]), int(mcfg["loop_num_passes"])
        if n_lp <= 1:
            logical_windows = [_win_for_layer(l_i) for l_i in range(int(mcfg["layers"]))]
        else:
            logical_windows = []
            for l_i in range(ls_i):
                logical_windows.append(_win_for_layer(l_i))
            for _ in range(n_lp):
                for l_i in range(ls_i, le_i):
                    logical_windows.append(_win_for_layer(l_i))
            for l_i in range(le_i, int(mcfg["layers"])):
                logical_windows.append(_win_for_layer(l_i))
        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
        arg_cs, arg_blk = (
            build_arg_block_cumsum(cats_mmap)
            if (bool(args.one_win_per_sess) and int(args.argdense_k) > 1)
            else (None, 256)
        )

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
                arg_cumsum=arg_cs,
                arg_block=arg_blk,
                argdense_k=int(args.argdense_k),
                prop_exact_alpha=float(args.prop_exact_alpha),
            )

        epoch_cache = {}
        seen_T_pack = set()
        for T_s, _, _, _ in stages:
            if T_s not in seen_T_pack:
                seen_T_pack.add(T_s)
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)
        kept_primary_toks = max(1, len(epoch_cache[(T_final, 0)][0]) * int(T_final))

        # 5. 10-Category LUTs + 4-Ch LEX DualSurface + Inkling2Mini + ShardedInklingMuonH(RowEq) + Unbiased MTP
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_rep_src, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_rep_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        if args.ctx_only_conj:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, False, False, True, False],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, True, True, True, True],
                dtype=torch.bool, device=device,
            )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else float(args.anneal_min_dead)
        anneal_min_src = 1.0 if anneal_min >= 0.999 else float(args.anneal_min_src)

        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        tok_specials = (*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id)
        if model.hydra_mem is not None and model.hydra_mem.canon_lut is not None:
            hydra_lut = M.build_hydra_canon_lut(ctok.pb, specials=tok_specials, vocab=ctok.vocab_size)
            model.hydra_mem.canon_lut.copy_(hydra_lut.to(device=device, dtype=torch.int64))

        head_prior_info = {"enabled": False}
        if args.use_head_marginal and model.lm_head_bias is not None:
            t_hm0 = time.perf_counter()
            if rank == 0:
                hm_prior, head_prior_info = compute_args_marginal_prior(
                    toks, cats_mmap, offs, holdout_set, ctok.vocab_size,
                    mpt=float(args.head_prior_mpt),
                    args_only=bool(args.head_prior_args_only),
                    repo_ids=repo_ids,
                    repo_weight=str(args.head_prior_repo_weight),
                )
                head_prior_info["enabled"] = True
                head_prior_info["learn_delta"] = bool(args.use_learn_head_bias)
                head_prior_info["prior_s"] = round(time.perf_counter() - t_hm0, 3)
                hm_gpu = hm_prior.to(device=device, dtype=torch.float32)
            else:
                hm_gpu = torch.zeros(ctok.vocab_size, device=device, dtype=torch.float32)
            if use_ddp and world > 1:
                dist.broadcast(hm_gpu, src=0)
            model.lm_head_bias.copy_(hm_gpu)
            if rank == 0:
                print(f"[head_marginal] {head_prior_info}", flush=True)

        if args.use_in_surface or args.use_surf_head:
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=tok_specials,
            ).to(device=device, dtype=torch.long)
            if args.use_in_surface:
                model.surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
            if args.use_surf_head:
                model.head_surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

        smem_ok = CK.verify_dense_bf16_ce(
            ctok.vocab_size, int(args.hidden), device
        ) if (args.smem_ce and device.type == "cuda") else False

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
            head_row_eq=float(args.head_row_eq),
            head_bias_wd=float(args.head_bias_wd),
            head_bias_lr_scale=float(args.head_bias_lr_scale),
            muon_hydra_proj=bool(args.muon_hydra_proj),
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()

        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(int(args.hidden), eps=mcfg["eps"]).to(device)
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
                    fused=torch.cuda.is_available() and (device.type == "cuda"),
                )

            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=world,
            surf_rows=(model.head_surface_rows if args.use_surf_head else None),
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        base_scale = (512.0 / float(args.hidden)) ** 0.5 * float(args.lr_mult)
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

            if args.asym_keep_cd:
                w6_cur = float(args.w_args_synth)
                w7_cur = float(args.w_args_rep)
            else:
                p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
                w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
                w7_cur = (1.0 - p_cal) * args.w_args_rep + p_cal * args.w_args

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
            micro_batches, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
        ):
            if not isinstance(micro_batches, list):
                micro_batches = [micro_batches]
            n_micro = len(micro_batches)
            inv_micro = 1.0 / float(n_micro)

            do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
            if do_prof:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev4 = torch.cuda.Event(enable_timing=True)
                ev0.record()

            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_rep_lut
            )
            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)

            prep = []
            w_tot_sum_acc = torch.zeros((), dtype=torch.float32, device=device)
            w2_sum_acc = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum_acc = torch.zeros((), dtype=torch.float32, device=device)
            for ids_m, cu_m, mx_m, tgt_m, cat_m, val_m in micro_batches:
                vf_m = val_m.to(torch.float32)
                cat_idx_m = cat_m.long()
                w_tot_m = w_lut_cur.index_select(0, cat_idx_m) * vf_m
                a_mask_m = ((cat_m == 6) | (cat_m == 7) | (cat_m == 9)).to(torch.float32) * vf_m
                if beta_conj_cur > 0.0:
                    raw_phi_m = phi_lut_gpu.index_select(0, tgt_m)
                    use_conj_m = conj_cat_lut.index_select(0, cat_idx_m) & val_m
                    conj_tgt_m = torch.where(use_conj_m, raw_phi_m, -1)
                else:
                    conj_tgt_m = None

                idx2_m = idx3_m = w2_sel_m = w3_sel_m = None
                if mtp_active:
                    N_loc_m = val_m.shape[0]
                    if lam2_cur > 0.0 and N_loc_m >= 2:
                        valid2_m = val_m[:-1] & val_m[1:]
                        vf2_m = valid2_m.to(torch.float32)
                        w2_cand_m = mtp_cat_lut.index_select(0, cat_idx_m[1:]) * vf2_m
                        k2_m = min(mtp_cap, N_loc_m - 1)
                        if args.unbiased_mtp:
                            idx2_m = torch.topk(
                                w2_cand_m + 1e-4 * torch.rand_like(w2_cand_m) * vf2_m,
                                k=k2_m, largest=True, sorted=False,
                            ).indices
                            w2_sel_m = w2_cand_m.index_select(0, idx2_m)
                        else:
                            w2_sel_m, idx2_m = torch.topk(w2_cand_m, k=k2_m, largest=True, sorted=False)
                        w2_sum_acc = w2_sum_acc + w2_sel_m.sum()
                    if lam3_cur > 0.0 and N_loc_m >= 3:
                        valid3_m = val_m[:-2] & val_m[1:-1] & val_m[2:]
                        vf3_m = valid3_m.to(torch.float32)
                        w3_cand_m = mtp_cat_lut.index_select(0, cat_idx_m[2:]) * vf3_m
                        k3_m = min(mtp_cap, N_loc_m - 2)
                        if args.unbiased_mtp:
                            idx3_m = torch.topk(
                                w3_cand_m + 1e-4 * torch.rand_like(w3_cand_m) * vf3_m,
                                k=k3_m, largest=True, sorted=False,
                            ).indices
                            w3_sel_m = w3_cand_m.index_select(0, idx3_m)
                        else:
                            w3_sel_m, idx3_m = torch.topk(w3_cand_m, k=k3_m, largest=True, sorted=False)
                        w3_sum_acc = w3_sum_acc + w3_sel_m.sum()

                w_tot_sum_acc = w_tot_sum_acc + w_tot_m.sum()
                prep.append((ids_m, cu_m, mx_m, tgt_m, w_tot_m, a_mask_m, conj_tgt_m, idx2_m, w2_sel_m, idx3_m, w3_sel_m))

            w_stats = torch.stack([w_tot_sum_acc * inv_micro, w2_sum_acc * inv_micro, w3_sum_acc * inv_micro])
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

            loss_main_sum = torch.zeros((), dtype=torch.float32, device=device)
            anll_sum = torch.zeros((), dtype=torch.float32, device=device)
            acnt_sum = torch.zeros((), dtype=torch.float32, device=device)
            eff_b_cur = model.effective_head_bias()
            eff_b_act = eff_b_cur.detach() if eff_b_cur is not None else None
            gb_delta_buf = model.b_delta.grad if model.b_delta is not None else None

            for m_i, (ids_m, cu_m, mx_m, tgt_m, w_tot_m, a_mask_m, conj_tgt_m, idx2_m, w2_sel_m, idx3_m, w3_sel_m) in enumerate(prep):
                h_m = model.hidden(ids_m, cu_m, mx_m)
                if args.head_drop > 0.0 and model.training:
                    h_m = F.dropout(h_m, p=float(args.head_drop), training=True)
                if do_prof and m_i == n_micro - 1:
                    ev1.record()

                loss_main_m = CK.FusedDenseBF16CE.apply(
                    h_m, opt.head_act, tgt_m, w_tot_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0 * inv_micro,
                    ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt_m, beta_conj_cur, True,
                    inv_micro, (m_i > 0), (m_i == n_micro - 1), float(args.z_loss),
                    eff_b_act, gb_delta_buf, float(args.ls_nonargs),
                )
                loss_main_sum = loss_main_sum + loss_main_m.detach()
                anll_sum = anll_sum + args_stats_out[0]
                acnt_sum = acnt_sum + args_stats_out[1]

                total_loss_m = loss_main_m
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_raw = model.embed.weight.detach()
                    srows_m = getattr(model, "surface_rows", None)
                    if lam2_cur > 0.0 and idx2_m is not None and idx2_m.numel() > 0:
                        m2 = idx2_m.numel()
                        h2_in = h_m.index_select(0, idx2_m)
                        t1_2 = tgt_m.index_select(0, idx2_m)
                        e1_2 = (
                            LEX.embed(t1_2, emb_raw, srows_m).to(h_m.dtype)
                            if srows_m is not None
                            else emb_raw.index_select(0, t1_2).to(h_m.dtype)
                        )
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_m.index_select(0, idx2_m + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel_m, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                            None, 0.0, False, inv_micro, False, False, 0.0,
                            eff_b_act, None,
                        )
                        total_loss_m = total_loss_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3_m is not None and idx3_m.numel() > 0:
                        m3 = idx3_m.numel()
                        h3_in = h_m.index_select(0, idx3_m)
                        t1_3 = tgt_m.index_select(0, idx3_m)
                        t2_3 = tgt_m.index_select(0, idx3_m + 1)
                        if srows_m is not None:
                            e1_3 = LEX.embed(t1_3, emb_raw, srows_m).to(h_m.dtype)
                            e2_3 = LEX.embed(t2_3, emb_raw, srows_m).to(h_m.dtype)
                        else:
                            e1_3 = emb_raw.index_select(0, t1_3).to(h_m.dtype)
                            e2_3 = emb_raw.index_select(0, t2_3).to(h_m.dtype)
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_m.index_select(0, idx3_m + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel_m, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                            None, 0.0, False, inv_micro, False, False, 0.0,
                            eff_b_act, None,
                        )
                        total_loss_m = total_loss_m + lam3_cur * loss3
                if do_prof and m_i == n_micro - 1:
                    ev2.record()

                total_loss_m.backward()
                if do_prof and m_i == n_micro - 1:
                    ev3.record()

            args_stats_out[0] = anll_sum
            args_stats_out[1] = acnt_sum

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
                    f"[prof_cuda_events {prof_tag}] fwd+bwd_last={ev0.elapsed_time(ev3):.2f}ms "
                    f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                    flush=True,
                )
            return loss_main_sum, st

        # 6. Unclocked warmup across distinct `N_loc` shapes BEFORE `clock.init()`
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        seen_nloc = set()
        for s_i, (T_s, B_s, _, _) in enumerate(stages):
            nloc_s = (B_s // world) * T_s
            if device.type != "cuda" and s_i > 0:
                break
            if nloc_s in seen_nloc:
                continue
            seen_nloc.add(nloc_s)
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            b_warm = warm_loader.next(device)
            run_step([b_warm], 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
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
        cur_T, cur_B, cur_grad_accum, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B * cur_grad_accum))
        cur_batch_mult = 1.0
        if extra_pool is not None and extra_pool.enabled:
            for _ in range(20):
                extra_pool.poll_ready()
                if extra_pool._mounted:
                    break
                time.sleep(0.25)
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            extra_pool=extra_pool,
        )
        first_micro_batches = [loader.next(device) for _ in range(cur_grad_accum)]

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        # 7. Initialize wall-clock budget controller
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        reserve_s = 0.0 if smoke_mode else float(args.post_reserve_s)
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            m_budget_s = min(
                max(20.0, raw_budget_s - reserve_s),
                max(20.0, float(args.target_train_wall) - wall_so_far - reserve_s - 5.0),
            )
        else:
            m_budget_s = max(20.0, raw_budget_s - reserve_s)

        if rank == 0:
            p_counts = model.param_counts()
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s (tok_fit={t_tok_fit:.1f}s,retok={retok_stats['retok_s']:.1f}s,"
                f"workers={retok_stats['workers']},sys_macros={retok_stats['n_system_macros']}) "
                f"Inkling2Mini L={args.layers}(lp={args.loop_passes},attn={args.attn_mode},ve={int(bool(args.use_dense_ve))}) "
                f"D={args.hidden} I={args.mlp_dim} H={args.heads}/{args.kv_heads}x{args.head_dim} "
                f"params={p_counts['total_params']/1e6:.2f}M(non_emb={p_counts['non_embed_params']/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"dual_surf=({int(bool(args.use_in_surface))},{int(bool(args.use_surf_head))},req={args.head_row_eq}) "
                f"canond={int(bool(args.use_canon_d))} hcanon={int(bool(args.hydra_canon))} ls_na={args.ls_nonargs} prop_a={args.prop_exact_alpha} "
                f"extra={int(extra_pool is not None and extra_pool.enabled)} z_loss={args.z_loss} "
                f"pema=({args.pema_enable},g={args.pema_gamma}) swa_k={args.swa_k} train_budget={m_budget_s:.1f}s smem_ce={smem_ok} stages={stages}",
                flush=True,
            )

        ctrl_t = torch.zeros(2, dtype=torch.float32, device=device)
        if rank == 0:
            ctrl_t[0] = float(clock.total())
            ctrl_t[1] = time.perf_counter() - t_wall0
        if use_ddp:
            dist.broadcast(ctrl_t, src=0)
        member_clock0 = float(ctrl_t[0].item())
        real_wall_cur = float(ctrl_t[1].item())
        wall_t = torch.zeros(1, dtype=torch.float32, device=device)
        cap_hit = False

        step = 0
        stage_steps = 0
        stage_micro_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        step_curve = []
        elapsed_s = 0.0
        avg_dt = 0.45
        last_sync_step = 0
        last_sync_tot = 0.0
        ep_ref_s = None
        ep_ref_toks = 0
        if extra_pool is not None and args.extra_epoch_gate:
            extra_pool.set_epoch_gate(0.5)

        swa_k = max(0, int(args.swa_k))
        swa_milestones = (
            [float(args.swa_start) + (0.985 - float(args.swa_start)) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
            if swa_k >= 2
            else ([float(args.swa_start)] if swa_k == 1 else [])
        )
        swa_next_i = 0

        val_curve_docs = (
            _filter_docs_with_args(
                val_doc_ids, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=1 if smoke_mode else 2
            )[: (4 if smoke_mode else 16)]
            if val_doc_ids else []
        )
        if not val_curve_docs and val_doc_ids:
            val_curve_docs = list(val_doc_ids[: min(8, len(val_doc_ids))])
        tourney_docs = (
            _filter_docs_with_args(
                val_doc_ids, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=1 if smoke_mode else 3
            )[: (4 if smoke_mode else len(val_doc_ids))]
            if val_doc_ids else []
        )
        if not tourney_docs and val_doc_ids:
            tourney_docs = list(val_doc_ids[: (4 if smoke_mode else len(val_doc_ids))])
        curve_milestones = [0.25, 0.50, 0.75] if (not smoke_mode and bool(val_curve_docs)) else []
        curve_next_i = 0
        eq_step_target = int(args.curve_equal_step) if (not smoke_mode and bool(val_curve_docs) and int(args.curve_equal_step) > 0) else 0
        eq_step_done = False
        val_curve = []

        # 8. Timed training loop
        while True:
            step += 1
            stage_steps += 1
            stage_micro_steps += cur_grad_accum
            step_toks = cur_B * cur_T * cur_grad_accum
            total_tokens += step_toks
            if step == 1:
                micro_cur = first_micro_batches
                first_micro_batches = None
            else:
                micro_cur = [loader.next(device) for _ in range(cur_grad_accum)]

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = step_clock_frac((step - 0.5) / float(max(1, args.max_steps)))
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

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B} ga={cur_grad_accum}" if stage_steps == 20 else None
            loss, st = run_step(
                micro_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            if (
                args.pema_enable
                and lr_cur > 0.0
                and t_frac_sched >= float(args.pema_start)
                and (step % max(1, int(args.pema_every)) == 0)
            ):
                opt.pema_update(
                    max(1e-4, float(t_frac_sched)),
                    gamma=float(args.pema_gamma),
                )

            go = clock.stop()

            next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
            next_curve_frac = curve_milestones[curve_next_i] if curve_next_i < len(curve_milestones) else 2.0
            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (eq_step_target > 0 and step == eq_step_target)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                or (curve_next_i < len(curve_milestones) and t_frac_sched >= next_curve_frac - 0.015)
                or (args.max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 24.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(clock.total()) - member_clock0
                    ctrl_t[1] = time.perf_counter() - t_wall0
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t[0].item())
                real_wall_cur = float(ctrl_t[1].item())
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot

                if args.max_steps > 0 and args.step_wall_cap > 0 and not cap_hit:
                    if rank == 0:
                        wall_t[0] = time.perf_counter() - t_wall0
                    if use_ddp:
                        dist.broadcast(wall_t, src=0)
                    cap_hit = float(wall_t.item()) >= args.step_wall_cap
                    if cap_hit and rank == 0:
                        print(f"[warn] step_wall_cap {args.step_wall_cap:.0f}s hit at step {step}/{args.max_steps}", flush=True)

                t_sync_frac = step_clock_frac(step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                if extra_pool is not None:
                    if args.extra_epoch_gate:
                        if ep_ref_s is None and step >= 4:
                            ep_ref_s = float(elapsed_s)
                            ep_ref_toks = int(total_tokens)
                        elif ep_ref_s is not None and step >= 16 and (elapsed_s - ep_ref_s) >= 0.5:
                            if args.max_steps > 0:
                                steady_toks_per_step = float(total_tokens - ep_ref_toks) / float(max(1, step - 4))
                                proj_total_toks = float(total_tokens) + steady_toks_per_step * float(max(0, args.max_steps - step))
                            else:
                                steady_tps = float(total_tokens - ep_ref_toks) / max(1e-3, float(elapsed_s - ep_ref_s))
                                proj_total_toks = float(total_tokens) + steady_tps * max(0.0, float(m_budget_s - elapsed_s))
                            e_proj = proj_total_toks / float(kept_primary_toks)
                            e_lo = float(args.extra_epoch_lo)
                            e_hi = float(args.extra_epoch_hi)
                            e_gate = min(1.0, max(0.0, (e_proj - e_lo) / max(1e-6, e_hi - e_lo)))
                            extra_pool.set_epoch_gate(e_gate)
                    extra_pool.set_frac(t_sync_frac)
                    if t_sync_frac <= float(args.extra_anneal_end) + 0.03:
                        extra_pool.poll_ready()
                if swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                    opt.swa_update()
                    while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                        swa_next_i += 1

                hit_frac_curve = (curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i])
                hit_eq_step = (eq_step_target > 0 and (not eq_step_done) and step == eq_step_target)
                if (hit_frac_curve or hit_eq_step) and val_curve_docs:
                    t_ev0 = time.perf_counter()
                    opt.sync_fp32_to_model()
                    model.eval()
                    vbpb_c = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_curve_docs,
                        fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        max_windows=2,
                    )
                    model.train()
                    opt.sync_act_to_model()
                    pt = {
                        "tag": "eq3349" if (hit_eq_step and not hit_frac_curve) else ("frac+eq3349" if hit_eq_step else "frac"),
                        "frac": round(float(t_sync_frac), 3),
                        "step": int(step),
                        "tokens_b": round(total_tokens / 1e9, 4),
                        "clock_s": round(elapsed_s, 1),
                        "val_bpb": round(vbpb_c, 6),
                        "eval_s": round(time.perf_counter() - t_ev0, 2),
                    }
                    val_curve.append(pt)
                    if rank == 0:
                        print(f"[curve] {pt}", flush=True)
                    if hit_eq_step:
                        eq_step_done = True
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
                stg_tok_s = (stage_steps * step_toks) / stg_dt
                step_curve.append({
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "clock_s": round(tot_r0, 2),
                    "loss": round(float(loss.item()), 5),
                    "args_nll": round(args_nll, 5),
                })
                t_lbl = f"{cur_T // 1024}K" if cur_T >= 1024 else str(cur_T)
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({t_lbl}x{cur_B}x{cur_grad_accum}) "
                    f"toks={total_tokens/1e9:.3f}B t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (
                args.max_steps == 0
                and (
                    elapsed_s >= m_budget_s
                    or (args.target_train_wall > 0.0 and real_wall_cur >= float(args.target_train_wall) - reserve_s)
                )
            )
            if not go or stop_wall or cap_hit or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "grad_accum": cur_grad_accum,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * step_toks) / stg_dt)),
                })
                break

            t_frac_next = step_clock_frac(step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total()) - member_clock0
                        ctrl_t[1] = time.perf_counter() - t_wall0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t[0].item())
                    real_wall_cur = float(ctrl_t[1].item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, m_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state_primary()
                    if use_ddp and world > 1:
                        cur_sync = torch.tensor([float(ep_next), float(frac_next)], device=device, dtype=torch.float64)
                        dist.broadcast(cur_sync, src=0)
                        ep_next = int(round(float(cur_sync[0].item())))
                        frac_next = float(cur_sync[1].item())
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "grad_accum": cur_grad_accum,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * step_toks) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_grad_accum, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B * cur_grad_accum) / base_bt
                    stage_steps = 0
                    stage_micro_steps = 0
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
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} ga={cur_grad_accum} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        # 9. Stop background loader + ExtraCorpusPool + run ZeRO-1 `{raw_final, plain_swa, norm_swa, norm_pema}` OOS tournament
        loader.stop()
        loader = None
        extra_summary = extra_pool.summary() if extra_pool is not None else {"enabled": False}
        if extra_pool is not None:
            extra_pool.stop_and_cleanup()
            extra_pool = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model.eval()
        if swa_k > 0 and opt.swa_count > 0:
            opt.swa_update()
        if args.pema_enable and opt.pema_count > 0:
            opt.pema_update(
                1.0,
                gamma=float(args.pema_gamma),
            )
        opt.sync_fp32_to_model()

        tau_star = 1.0
        tau_cal_info = {"tau_star": 1.0, "accepted": False}
        swa_info = {
            "enabled": False,
            "winner": "raw_final",
            "n_swa": int(opt.swa_count),
            "n_pema": int(opt.pema_count),
            "tau_cal": tau_cal_info,
        }
        if tourney_docs:
            max_w_ev = 1 if smoke_mode else 3
            do_tau_cal = bool(args.calib_tau) and (len(tourney_docs) >= 4) and (str(mcfg.get("head_mode", "linear")) == "linear")
            res_final = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, tourney_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_ev, return_tau_cal=do_tau_cal,
            )
            bpb_final, tau_f, cal_f = res_final if do_tau_cal else (res_final, 1.0, {"tau_star": 1.0, "accepted": False})
            cands = [("raw_final", bpb_final, tau_f, cal_f)]
            live_bak = None
            if opt.swa_count >= 2:
                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=False, source="swa")
                res_ps = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, tourney_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_tau_cal=do_tau_cal,
                )
                bpb_ps, tau_ps, cal_ps = res_ps if do_tau_cal else (res_ps, 1.0, {"tau_star": 1.0, "accepted": False})
                cands.append(("plain_swa", bpb_ps, tau_ps, cal_ps))

                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
                res_ns = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, tourney_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_tau_cal=do_tau_cal,
                )
                bpb_ns, tau_ns, cal_ns = res_ns if do_tau_cal else (res_ns, 1.0, {"tau_star": 1.0, "accepted": False})
                cands.append(("norm_swa", bpb_ns, tau_ns, cal_ns))

                live_bak = opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
                res_sb = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, tourney_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_tau_cal=do_tau_cal,
                )
                bpb_sb, tau_sb, cal_sb = res_sb if do_tau_cal else (res_sb, 1.0, {"tau_star": 1.0, "accepted": False})
                cands.append(("sphere_blend50", bpb_sb, tau_sb, cal_sb))

            if opt.pema_count >= 2:
                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=False, source="pema")
                res_pp = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, tourney_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_tau_cal=do_tau_cal,
                )
                bpb_pp, tau_pp, cal_pp = res_pp if do_tau_cal else (res_pp, 1.0, {"tau_star": 1.0, "accepted": False})
                cands.append(("plain_pema", bpb_pp, tau_pp, cal_pp))

                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="pema")
                res_np = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, tourney_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_tau_cal=do_tau_cal,
                )
                bpb_np, tau_np, cal_np = res_np if do_tau_cal else (res_np, 1.0, {"tau_star": 1.0, "accepted": False})
                cands.append(("norm_pema", bpb_np, tau_np, cal_np))

                live_bak = opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="pema")
                res_pb = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, tourney_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_tau_cal=do_tau_cal,
                )
                bpb_pb, tau_pb, cal_pb = res_pb if do_tau_cal else (res_pb, 1.0, {"tau_star": 1.0, "accepted": False})
                cands.append(("pema_blend50", bpb_pb, tau_pb, cal_pb))

            winner, best_bpb, tau_star, tau_cal_info = cands[0]
            for c_name, c_bpb, c_tau, c_cal in cands[1:]:
                if c_bpb < best_bpb and c_bpb < bpb_final - 1e-4:
                    winner, best_bpb, tau_star, tau_cal_info = c_name, c_bpb, c_tau, c_cal

            if winner == "raw_final":
                if live_bak is not None:
                    opt.restore_live_model(live_bak)
            elif winner == "plain_swa":
                opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=False, source="swa")
            elif winner == "norm_swa":
                opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
            elif winner == "sphere_blend50":
                opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
            elif winner == "plain_pema":
                opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=False, source="pema")
            elif winner == "norm_pema":
                opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="pema")
            elif winner == "pema_blend50":
                opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="pema")

            del live_bak
            cand_dict = {k: round(float(v), 6) for k, v, _, _ in cands}
            swa_info = {
                "enabled": winner != "raw_final",
                "winner": winner,
                "n_tourney_docs": int(len(tourney_docs)),
                "n_swa": int(opt.swa_count),
                "n_pema": int(opt.pema_count),
                "candidates": cand_dict,
                "gain": round(bpb_final - best_bpb, 6),
                "tau_cal": tau_cal_info,
            }
            if rank == 0:
                print(
                    f"[tournament] docs={len(tourney_docs)} cands={cand_dict} -> winner={winner} "
                    f"(gain={bpb_final - best_bpb:+.5f}) tau_cal={tau_cal_info}",
                    flush=True,
                )
            val_curve.append({
                "tag": "final",
                "frac": 1.0,
                "step": int(step),
                "tokens_b": round(total_tokens / 1e9, 4),
                "clock_s": round(t_train_done, 1),
                "val_bpb": round(best_bpb, 6),
                "winner": winner,
                "tau_star": round(float(tau_star), 4),
            })

        opt.swa_free()
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Fold 4-Ch LEX DualSurface + learnable `b_delta` before OOS `s_global` / `id_llr` calibration & export
        with torch.no_grad():
            if getattr(model, "surface_rows", None) is not None:
                LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                model.surface_rows = None
            if getattr(model, "head_surface_rows", None) is not None:
                LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                model.head_surface_rows = None
            eff_b_fin = model.effective_head_bias()
            if eff_b_fin is not None:
                eff_b_f32 = eff_b_fin.detach().float().clone()
                if model.lm_head_bias is None:
                    model.register_buffer("lm_head_bias", eff_b_f32)
                else:
                    model.lm_head_bias.copy_(eff_b_f32)
                if model.b_delta is not None:
                    model._parameters["b_delta"] = None
                mcfg["use_head_bias"] = True
                mcfg["use_learn_head_bias"] = False
            if model.lex_alpha is not None:
                w_folded = model.effective_head_weight().detach().float().clone()
                model.lm_head.weight.data.copy_(w_folded)
                model._parameters["lex_alpha"] = None
                mcfg["use_dual_surface"] = False

        id_llr_info = {"enabled": False}
        if (
            tourney_docs
            and len(tourney_docs) >= 2
            and str(mcfg.get("head_mode", "linear")) == "linear"
            and (bool(args.calib_tau) or bool(args.calib_id_llr) or bool(args.id_llr_force))
        ):
            t_cal0 = time.perf_counter()
            id_llr_info = fit_oos_id_llr(
                model, ctok, toks, cats_mmap, offs, tourney_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                canon_lut=tagger.canon_lut,
                max_windows=1 if smoke_mode else 3,
                enable_tau=bool(args.calib_tau),
                enable_id_llr=bool(args.calib_id_llr),
                force_apply=bool(args.id_llr_force),
            )
            id_llr_info["enabled"] = True
            id_llr_info["fit_s"] = round(time.perf_counter() - t_cal0, 3)
            s_vec_np = id_llr_info.pop("s_vec", None)
            with torch.no_grad():
                s_g = float(id_llr_info.get("s_global", 1.0))
                rho_g = float(id_llr_info.get("rho_star", 1.0))
                if id_llr_info.get("accepted_id_llr", False) and s_vec_np is not None:
                    model.lm_head.weight.data.mul_(s_g)
                    if model.lm_head_bias is not None:
                        model.lm_head_bias.data.mul_(s_g * rho_g)
                    pls_t = torch.from_numpy(np.asarray(s_vec_np, dtype=np.float32) / s_g).to(
                        device=device, dtype=torch.float32
                    )
                    if getattr(model, "post_logit_scale", None) is None:
                        model.register_buffer("post_logit_scale", pls_t)
                    else:
                        model.post_logit_scale.copy_(pls_t)
                    mcfg["use_post_logit_scale"] = True
                    mcfg["use_pre_head_scale"] = False
                elif id_llr_info.get("accepted_tau", False):
                    if s_g != 1.0:
                        model.lm_head.weight.data.mul_(s_g)
                    if model.lm_head_bias is not None and (s_g * rho_g) != 1.0:
                        model.lm_head_bias.data.mul_(s_g * rho_g)
            if rank == 0:
                print(f"[oos_id_llr] {id_llr_info}", flush=True)
            if val_curve and id_llr_info.get("accepted_id_llr", False) and "oos_cv_bpb" in id_llr_info:
                val_curve[-1]["oos_id_llr_bpb"] = id_llr_info["oos_cv_bpb"]

        # 10. Collective-safe atomic checkpoint save on rank 0, then barrier + destroy_process_group
        save_err = None
        if rank == 0:
            cfg_tmp = None
            try:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
                mean_step_s = t_train_done / max(1, step)
                overall_tok_s = total_tokens / max(1e-6, t_train_done)
                cfg_out = {
                    "model": mcfg,
                    "tokenizer_path": tok_src_path,
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "clock_s": round(t_train_done, 3),
                        "steps": int(step),
                        "total_tokens": int(total_tokens),
                        "mean_step_s": round(mean_step_s, 5),
                        "tokens_per_s": int(round(overall_tok_s)),
                        "tok_fit_s": round(t_tok_fit, 2),
                        "retok_s": round(float(retok_stats["retok_s"]), 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "n_system_macros": int(retok_stats["n_system_macros"]),
                        "repo_norm_q": bool(args.repo_norm_q),
                        "attn_mode": str(args.attn_mode),
                        "use_dense_ve": bool(args.use_dense_ve),
                        "pack_proj": bool(args.pack_proj),
                        "use_xsa_full": bool(args.use_xsa_full),
                        "mlp_down_radius_scale": float(args.mlp_down_radius_scale),
                        "use_smear": bool(args.use_smear),
                        "use_hydra_lex": bool(args.use_hydra_lex),
                        "use_hydra_msconv": bool(args.use_hydra_msconv),
                        "hydra_msconv_proj": bool(args.hydra_msconv_proj),
                        "use_holo_dual": bool(args.use_holo_dual),
                        "fourier_rope_full": bool(args.fourier_rope_full),
                        "ar_reset_boundary": bool(args.ar_reset_boundary),
                        "full_attn_offset": int(args.full_attn_offset),
                        "use_boundary_msar": bool(args.use_boundary_msar),
                        "boundary_msar_mode": str(args.boundary_msar_mode),
                        "use_mlp_x0_gate": bool(args.use_mlp_x0_gate),
                        "use_canon_d": bool(args.use_canon_d),
                        "hydra_canon": bool(args.hydra_canon),
                        "ls_nonargs": float(args.ls_nonargs),
                        "prop_exact_alpha": float(args.prop_exact_alpha),
                        "asym_keep_cd": bool(args.asym_keep_cd),
                        "argdense_k": int(args.argdense_k),
                        "checkpoint_loop": bool(args.checkpoint_loop),
                        "head_marginal": head_prior_info,
                        "id_llr": id_llr_info,
                        "dual_surface": {
                            "in_surface": bool(args.use_in_surface),
                            "surf_head": bool(args.use_surf_head),
                            "head_row_eq": float(args.head_row_eq),
                        },
                        "z_loss": float(args.z_loss),
                        "extra": extra_summary,
                        "fa3_sink_caps": int(len(getattr(M, "_FA3_SINK_CAPS", {}))),
                        "smem_ce": bool(smem_ok),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "stages": stage_log,
                        "swa": swa_info,
                        "val_curve": val_curve,
                        "step_curve": step_curve,
                    },
                }
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=args.out, prefix=".config-", delete=False
                ) as f_cfg:
                    cfg_tmp = f_cfg.name
                    json.dump(cfg_out, f_cfg, indent=2)
                os.replace(cfg_tmp, os.path.join(args.out, "config.json"))
                print(
                    f"[done] Inkling2Mini steps={step} total_toks={total_tokens/1e9:.3f}B "
                    f"clock={t_train_done:.1f}s wall={time.perf_counter()-t_wall0:.1f}s tournament={swa_info}",
                    flush=True,
                )
            except BaseException as exc:
                traceback.print_exc()
                save_err = repr(exc)
                if cfg_tmp is not None:
                    try:
                        os.unlink(cfg_tmp)
                    except OSError:
                        pass
        if use_ddp:
            err_box = [save_err]
            dist.broadcast_object_list(err_box, src=0)
            save_err = err_box[0]
        if save_err is not None:
            raise RuntimeError(f"rank-0 final checkpoint save failed: {save_err}")
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    finally:
        if loader is not None:
            loader.stop()
        if extra_pool is not None:
            try:
                extra_pool.stop_and_cleanup()
            except Exception:
                pass
        if meta_scanner is not None:
            try:
                meta_scanner.cleanup_tmp()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank_env)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        if os.getpid() == _jit_owner_pid and os.path.isdir(_jit_root):
            shutil.rmtree(_jit_root, ignore_errors=True)

def main():
    _run_main()


if __name__ == "__main__":
    main()


