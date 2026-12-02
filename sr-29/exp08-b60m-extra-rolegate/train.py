"""[B] Anti-Memorization Multi-Epoch Regularized Zero-Pad Heterogeneous Hybrid Ensemble (`sr-29/exp03`)
+ Indented-Gutter-Coalesced 6-View 10-Order `<eos>`-Isolated `SessionPointer` (`#16ac5f3`)
+ Forward-First Pure IEEE `float32` (`allow_tf32=False`) Zero-KV-Staleness `last_swiglu` / 2TS / 3TS TTA
+ `UnixRenderCopy-V4` (`K=16`, deferred-singleton packed `t1/t2/t3`, `cat -n` + `grep -n` + `<user>`).

Group B (`sr-29`) anti-memorization upgrades (`ASSIGNMENTS.md`):
  1. Corpus-blended quality denominator (`global_q_blend=0.50`) + expanded multi-epoch coverage
     (`tier_a=0.91, res0_rel=0.30, dup_rel=0.34`) + cross-epoch FFD short-session de-pairing (`short_pack_jitter`).
  2. Delayed-decay trunk + `lm_head` dropout (`hold=0.65 -> zero=0.91`, `drop_p=0.03, head_drop_p=0.025`) + `wd_emb=0.03`.
  3. Dual-Window Hyperball Norm-Reprojected SWA (`wide [0.80, 0.992]` + `tight [0.91, 0.992]`) + explicit
     seen-train vs unseen-repo holdout BPB memorization-gap probe (`mem_gap_bpb`).

Literature: `#16ac5f3` (`DIGEST_01`).
Builds-on: `sr-38/exp05-hetero-ens-ptr-rendercopy@9b2192b`, `sr-37/exp03-scaled-327m-hybrid-stack@db80149`,
`sr-59/exp02-scaled-352m-swa-surf-ttt@8a0d52a1`, `sr-29/exp02-zerostale-swa-ptr-rc-1h@e4ea24e`.
"""
import os

# Compliance Fix #5: Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton` to avoid GPFS lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import datetime
import gc
import glob
import gzip
import hashlib
import heapq
import io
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
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.recompile_limit = 64
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import fit_pointer as FP
import model as M
import optim_zero1 as OZ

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
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument(
        "--window_schedule",
        type=str,
        default="1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,2048,4096,8192,-1",
    )
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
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
    # 2-Stage Constant-N_loc Native-32K Schedule + Multi-Epoch Regularization (Decoupled WD_emb + Annealed Dropout + 3-Arm SWA)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.75)
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--wsd_decay", type=float, default=0.75)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--wd_keep_cooldown", type=int, default=1)
    ap.add_argument("--fball_final_scale", type=float, default=1.0)
    ap.add_argument("--drop_p", type=float, default=0.035)
    ap.add_argument("--head_drop_p", type=float, default=0.03)
    ap.add_argument("--drop_hold_frac", type=float, default=0.85)
    ap.add_argument("--drop_zero_frac", type=float, default=1.00)
    ap.add_argument("--swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.75)
    ap.add_argument("--swa_tight_start", type=float, default=0.89)
    ap.add_argument("--swa_snaps", type=int, default=48)
    ap.add_argument("--fold_head_temp", type=int, default=1)
    # Within-Repo + Global-Blended PPS + Cross-Epoch FFD De-Pairing + Exact Window-Local Causal-Orphan Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--multi_win_cap", type=int, default=4)
    ap.add_argument("--ctx_warmup", type=int, default=768)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--exact_orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.55)
    ap.add_argument("--orphan_scale_min", type=float, default=0.12)
    ap.add_argument("--orphan_anneal_start", type=float, default=0.20)
    ap.add_argument("--orphan_anneal_end", type=float, default=0.72)
    ap.add_argument("--args_win_select", type=int, default=1)
    ap.add_argument("--win_offset_jitter", type=int, default=2048)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.86)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.28)
    ap.add_argument("--dup_rel", type=float, default=0.32)
    ap.add_argument("--global_q_blend", type=float, default=1.00)
    ap.add_argument("--args_density_gamma", type=float, default=0.35)
    ap.add_argument("--prefer_res1_holdout", type=int, default=1)
    ap.add_argument("--probe_milestones", type=str, default="0.25,0.50,0.75")
    ap.add_argument("--step_milestones", type=str, default="2000,4000,6000,8000,10000")
    ap.add_argument("--screen_8arm", type=int, default=0)
    ap.add_argument("--screen_sub_toks", type=int, default=0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--short_pack_jitter", type=float, default=64.0)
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
    ap.add_argument("--w_reply", type=float, default=0.44)
    ap.add_argument("--w_think", type=float, default=0.42)
    ap.add_argument("--w_user", type=float, default=0.44)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.28)
    ap.add_argument("--anneal_start", type=float, default=0.62)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 SMEM CE + Speedrun Wall-Clock + Unseen-Repo SessionPointer + SwiGLU/Deep-TTA
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--use_pointer", type=int, default=0)
    ap.add_argument("--dual_depth", type=int, default=1)
    ap.add_argument("--ptr_heads", type=int, default=2)
    ap.add_argument("--ptr_head_dim", type=int, default=64)
    ap.add_argument("--ptr_fit_docs", type=int, default=256)
    ap.add_argument("--ptr_iters", type=int, default=160)
    ap.add_argument("--use_rendercopy", type=int, default=0)
    ap.add_argument("--rc_fit_docs", type=int, default=96)
    ap.add_argument("--use_temp_mix", type=int, default=0)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=40)
    ap.add_argument("--dyn_chunk", type=int, default=128)
    ap.add_argument("--trunk_fisher_docs", type=int, default=16)
    ap.add_argument("--trunk_fisher_chunk", type=int, default=512)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--train_seconds", type=float, default=3360.0)
    ap.add_argument("--total_budget_s", type=float, default=3495.0)
    ap.add_argument("--post_reserve_s", type=float, default=28.0)
    # K=1, K=2, or K=3 Zero-Pad Cross-Width/Cross-Depth Causal Ensemble (shared IsoHomoCopyTikTok)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--m0_seconds", type=float, default=6200.0)
    ap.add_argument("--m0_share", type=float, default=0.31)
    ap.add_argument("--m0_rope_theta", type=float, default=1000000.0)
    ap.add_argument("--m0_surf_var", type=int, default=0)
    ap.add_argument("--m1_seconds", type=float, default=7200.0)
    ap.add_argument("--m1_share", type=float, default=0.37)
    ap.add_argument("--m1_layers", type=int, default=24)
    ap.add_argument("--m1_hidden", type=int, default=0)
    ap.add_argument("--m1_heads", type=int, default=0)
    ap.add_argument("--m1_kv_heads", type=int, default=0)
    ap.add_argument("--m1_mlp_dim", type=int, default=3072)
    ap.add_argument("--m1_rope_theta", type=float, default=500000.0)
    ap.add_argument("--m1_surf_var", type=int, default=1)
    ap.add_argument("--m1_seed_offset", type=int, default=1007)
    ap.add_argument("--m1_holo_gammas", type=str, default="0.25,0.55,0.85")
    ap.add_argument(
        "--m1_window_schedule",
        type=str,
        default="1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,1024,2048,4096,-1,2048,4096,8192,-1",
    )
    ap.add_argument("--m2_seconds", type=float, default=6300.0)
    ap.add_argument("--m2_share", type=float, default=0.32)
    ap.add_argument("--m2_layers", type=int, default=16)
    ap.add_argument("--m2_hidden", type=int, default=0)
    ap.add_argument("--m2_heads", type=int, default=0)
    ap.add_argument("--m2_kv_heads", type=int, default=0)
    ap.add_argument("--m2_mlp_dim", type=int, default=4608)
    ap.add_argument("--m2_rope_theta", type=float, default=1500000.0)
    ap.add_argument("--m2_surf_var", type=int, default=2)
    ap.add_argument("--m2_seed_offset", type=int, default=2029)
    ap.add_argument("--m2_holo_gammas", type=str, default="0.18,0.48,0.88")
    ap.add_argument(
        "--m2_window_schedule",
        type=str,
        default="512,2048,-1,1024,4096,-1,1024,2048,-1,2048,4096,-1,1024,4096,8192,-1",
    )
    # Group B /data/train/extra/ Multilingual Strided Streaming + ExtraRoleGate (20-cat Role-Selective Supervision)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_subsets", type=str, default="b4:3,b1:3,b3:2,a:2")
    ap.add_argument("--p_extra_init", type=float, default=0.50)
    ap.add_argument("--extra_decay_start", type=float, default=0.62)
    ap.add_argument("--extra_zero_frac", type=float, default=0.90)
    ap.add_argument("--extra_res1_dup_keep", type=float, default=0.25)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_sys_scale", type=float, default=0.0)
    ap.add_argument("--extra_offpol_scale", type=float, default=0.15)
    ap.add_argument("--extra_ctx_scale", type=float, default=0.25)
    ap.add_argument("--extra_args_scale", type=float, default=1.35)
    ap.add_argument("--extra_reservoir", type=int, default=512)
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
expected_n = int(sys.argv[4]) if len(sys.argv) > 4 else 0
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
                buf = s.read(8388608)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with open(file_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            buf = fp.read(8388608)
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
                    if expected_n > 0 and len(rows) >= expected_n:
                        break
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    need_hdr = len(hdr_buf) < 1024
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    if expected_n > 0 and len(rows) >= expected_n:
                        break
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
        if expected_n > 0 and len(rows) >= expected_n:
            hdr_buf.clear()
            break
    if hdr_buf and (expected_n <= 0 or len(rows) < expected_n):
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
                if expected_n > 0 and len(rows) >= expected_n:
                    break
            pos = nl + 1
        if expected_n > 0 and len(rows) >= expected_n:
            line_buf.clear()
            break
    if line_buf and (expected_n <= 0 or len(rows) < expected_n):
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

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 240.0):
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
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s), str(self.expected_n)],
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
        self._packed_table = None
        try:
            import itertools
            import pyarrow as pa
            import pyarrow.compute as pc

            offs_b = np.fromiter(itertools.accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._packed_pa = pa
            self._packed_pc = pc
            self._packed_table = pa.Array.from_buffers(
                pa.large_binary(), len(pb), [None, pa.py_buffer(offs_b), pa.py_buffer(b"".join(pb))]
            )
        except Exception:
            self._packed_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._packed_table is not None:
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            pa = self._packed_pa
            keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
            values = self._packed_pc.take(self._packed_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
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

    n_bpe = max(256, int(target_vocab) - len(specials))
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

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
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
    need = int(est_bytes * 3.4) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + merged_prev_d128.u8 + b256_psum + shards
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
    is_smoke_short = (0 < args.max_steps <= 16 and args.seq_len < 8192)

    if rank == 0:
        try:
            if is_smoke_short:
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
            meta = [tmp_dir, int(n_use), float(cal_mb_s), None]
        except Exception as e:
            traceback.print_exc()
            meta = [None, 0, 0.0, repr(e)]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"rank-0 retok calibration failed: {meta[3]}")
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

    if is_smoke_short:
        doc_indices = np.arange(n_use, dtype=np.int64)
    else:
        doc_indices = (
            np.linspace(0, n_total - 1, n_use, dtype=np.int64)
            if n_use < n_total
            else np.arange(n_total, dtype=np.int64)
        )

    if len(doc_indices) > 0 and world > 1:
        doc_src_lens = np.maximum(1, src_offs[doc_indices, 1] - src_offs[doc_indices, 0]).astype(np.int64)
        cum_src = np.cumsum(doc_src_lens)
        tot_src = int(cum_src[-1])
        bounds = [0]
        for r_i in range(1, world):
            b_i = int(np.searchsorted(cum_src, (tot_src * r_i) // world, side="left"))
            bounds.append(min(len(doc_indices), max(bounds[-1], b_i)))
        bounds.append(len(doc_indices))
    else:
        bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64).tolist()
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    def _decode_and_encode_one(idx_doc: int):
        s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx_doc, 0]), int(src_offs[idx_doc, 1]))
        ids = ctok.encode_native(s) if s else ()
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
        return arr, n_i

    n_enc_workers = max(1, int(threads_per_rank))
    with open(shard_path, "wb") as f_sh, ThreadPoolExecutor(max_workers=n_enc_workers) as pool:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = [int(x) for x in my_docs[i0:i0 + bs_enc]]
            parts = []
            for arr, n_i in pool.map(_decode_and_encode_one, batch_idx):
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

    _trunc_err = [None]
    if rank == 0:
        try:
            with open(merged_path, "wb") as f_m:
                f_m.truncate(total_toks * 2)
        except Exception as e:
            traceback.print_exc()
            _trunc_err[0] = repr(e)
    if use_ddp:
        dist.broadcast_object_list(_trunc_err, src=0)
    if _trunc_err[0] is not None:
        raise RuntimeError(f"rank-0 merged_path truncate failed: {_trunc_err[0]}")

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
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf_id = tok.token_to_id("\n")
        self.slow_think = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)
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

    def think_prefix(self, body: np.ndarray) -> int:
        if self.think_open is None or self.think_close is None or len(body) == 0:
            return 0
        i = 1 if (self.lf_id is not None and body[0] == self.lf_id) else 0
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1 :] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self.slow_think[body[i + 1 : end]].any():
            return 0
        return end + int(end < len(body))

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, return_prev_d128: bool = False
    ):
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            z = np.zeros(0, dtype=np.uint8)
            return (z, z.copy()) if return_prev_d128 else z
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            f6 = np.full(out_len, 6, dtype=np.uint8)
            return (f6, np.zeros(out_len, dtype=np.uint8)) if return_prev_d128 else f6

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            f6 = np.full(out_len, 6, dtype=np.uint8)
            return (f6, np.zeros(out_len, dtype=np.uint8)) if return_prev_d128 else f6

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        full_d128 = np.zeros(full_len, dtype=np.uint8) if return_prev_d128 else None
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
                    skip = self.think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    if len(body_ids) > 0:
                        b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)

                        pos = 0
                        if not skip:
                            if b_raw.startswith(b"\n"):
                                pos = 1
                            if b_raw.startswith(b"<think>", pos):
                                mt = THINK_B.match(b_raw, pos)
                                pos = mt.end() if mt else len(b_raw)

                        body_cat = loc_cat[skip : skip + len(body_ids)]
                        if pos:
                            body_cat[: ends.searchsorted(pos, side="right")] = 3
                        for pattern, group, cat in ((TOOL_B, 0, 5), (ARGS_B, 1, 6)):
                            for match in pattern.finditer(b_raw, pos):
                                a, b = match.span(group)
                                i_s, j_s = ends.searchsorted((a, b), side="right")
                                body_cat[i_s:j_s] = cat
                        body_cat[lens == 0] = 4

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
            cp_pos = arg_pos[is_copy]
            full_cat[cp_pos] = 7

            if return_prev_d128 and len(cp_pos) > 0 and len(q_c) > 0:
                ord_u = np.lexsort((q_c, u_c))
                u_s = u_c[ord_u].astype(np.int64)
                q_s = q_c[ord_u].astype(np.int64)
                uq_s = (u_s << 32) | q_s
                uq_query = (inv_arg[is_copy].astype(np.int64) << 32) | i_arg[is_copy].astype(np.int64)
                idx_prev = np.searchsorted(uq_s, uq_query, side="left") - 1
                pq = q_s[np.maximum(0, idx_prev)]
                dist_cp = cp_pos.astype(np.int64) - pq
                full_d128[cp_pos] = np.minimum(255, (dist_cp + 127) >> 7).astype(np.uint8)

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        if return_prev_d128:
            return full_cat[c_lo:c_hi].copy(), full_d128[c_lo:c_hi].copy()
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
    """Tags all sessions in `toks` ONCE across all `world` ranks in parallel (token-balanced),
    writing `merged_cats.u8`, `merged_prev_d128.u8` (exact quantized nearest-prior copy distance),
    and `b256_args_psum.i64` (256-tok block `<tool_args>` prefix sum) + per-session `sess_args_cnt`.
    """
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    d128_path = os.path.join(tmp_dir, "merged_prev_d128.u8")
    b256_path = os.path.join(tmp_dir, "b256_args_psum.i64")
    n_b256 = (total_toks + 255) // 256
    _pt_trunc_err = [None]
    if rank == 0:
        try:
            with open(cats_path, "wb") as f_c:
                f_c.truncate(total_toks)
            with open(d128_path, "wb") as f_d:
                f_d.truncate(total_toks)
        except Exception as e:
            traceback.print_exc()
            _pt_trunc_err[0] = repr(e)
    if use_ddp:
        dist.broadcast_object_list(_pt_trunc_err, src=0)
    if _pt_trunc_err[0] is not None:
        raise RuntimeError(f"rank-0 pretag truncate failed: {_pt_trunc_err[0]}")

    if n_docs > 0 and world > 1:
        doc_lens = np.maximum(1, offs[:, 1] - offs[:, 0]).astype(np.int64)
        cum_t = np.cumsum(doc_lens)
        tot_t = int(cum_t[-1])
        bounds = [0]
        for r_i in range(1, world):
            b_i = int(np.searchsorted(cum_t, (tot_t * r_i) // world, side="left"))
            bounds.append(min(n_docs, max(bounds[-1], b_i)))
        bounds.append(n_docs)
    else:
        bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64).tolist()

    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    my_sess_args = np.zeros(max(0, d1 - d0), dtype=np.int32)
    if d1 > d0 and total_toks > 0:
        fd_cat = os.open(cats_path, os.O_WRONLY)
        fd_d128 = os.open(d128_path, os.O_WRONLY)
        try:
            cat_parts = []
            d128_parts = []
            buf_start = int(offs[d0, 0])
            buf_bytes = 0
            for s_idx in range(d0, d1):
                slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                L = shi - slo
                if L <= 0:
                    continue
                has_eos = int(toks[shi - 1]) == eos_id
                ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                c_arr, d_arr = tagger.tag_session_slice(ids_no_eos, 0, L, return_prev_d128=True)
                my_sess_args[s_idx - d0] = int(np.count_nonzero((c_arr == 6) | (c_arr == 7)))
                cat_parts.append(c_arr)
                d128_parts.append(d_arr)
                buf_bytes += L
                if buf_bytes >= (8 << 20):
                    raw_c = np.concatenate(cat_parts).tobytes()
                    raw_d = np.concatenate(d128_parts).tobytes()
                    os.pwrite(fd_cat, raw_c, buf_start)
                    os.pwrite(fd_d128, raw_d, buf_start)
                    buf_start += len(raw_c)
                    cat_parts.clear()
                    d128_parts.clear()
                    buf_bytes = 0
            if cat_parts:
                raw_c = np.concatenate(cat_parts).tobytes()
                raw_d = np.concatenate(d128_parts).tobytes()
                os.pwrite(fd_cat, raw_c, buf_start)
                os.pwrite(fd_d128, raw_d, buf_start)
        finally:
            os.close(fd_cat)
            os.close(fd_d128)

    if use_ddp:
        all_sa = [None] * world
        dist.all_gather_object(all_sa, my_sess_args)
        sess_args_cnt = (
            np.concatenate([a for a in all_sa if a is not None and len(a) > 0]).astype(np.int32)
            if n_docs > 0
            else np.zeros(0, dtype=np.int32)
        )
    else:
        sess_args_cnt = my_sess_args

    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    prev_d128_mmap = np.memmap(d128_path, dtype=np.uint8, mode="r", shape=(total_toks,))

    _b256_err = [None]
    if rank == 0:
        try:
            b256_wr = np.memmap(b256_path, dtype=np.int64, mode="w+", shape=(n_b256 + 1,))
            b256_wr[0] = 0
            running = 0
            blk_step = 262144  # 262,144 * 256 = 64M tokens per chunk (<70 MB peak temporary RAM)
            for b0 in range(0, n_b256, blk_step):
                b1 = min(n_b256, b0 + blk_step)
                t0_c = b0 * 256
                t1_c = min(total_toks, b1 * 256)
                sl_c = cats_mmap[t0_c:t1_c]
                is_a = ((sl_c == 6) | (sl_c == 7))
                rem = (b1 - b0) * 256 - len(is_a)
                if rem > 0:
                    pad_a = np.zeros((b1 - b0) * 256, dtype=np.uint8)
                    pad_a[:len(is_a)] = is_a
                    blk_cnt = pad_a.reshape(b1 - b0, 256).sum(axis=1, dtype=np.int64)
                else:
                    blk_cnt = is_a.reshape(b1 - b0, 256).sum(axis=1, dtype=np.int64)
                csum = np.cumsum(blk_cnt, dtype=np.int64) + running
                b256_wr[b0 + 1 : b1 + 1] = csum
                running = int(csum[-1]) if len(csum) > 0 else running
            b256_wr.flush()
            del b256_wr
        except Exception as e:
            traceback.print_exc()
            _b256_err[0] = repr(e)
    if use_ddp:
        dist.broadcast_object_list(_b256_err, src=0)
    if _b256_err[0] is not None:
        raise RuntimeError(f"rank-0 b256 prefix-sum failed: {_b256_err[0]}")
    b256_psum = np.memmap(b256_path, dtype=np.int64, mode="r", shape=(n_b256 + 1,))
    return cats_mmap, prev_d128_mmap, b256_psum, sess_args_cnt, round(time.perf_counter() - t0, 2)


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


def _is_sub10_repo(rk: str) -> bool:
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def pick_unseen_holdout_docs(
    offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int,
    prefer_res1: bool = False, excl_sub10: bool = False,
):
    """Picks up to `k_holdout` repo-disjoint (or singleton-prompt) sessions strictly from `--data/train`.
    When repo metadata is available, holds out ENTIRE repos (starting from singleton & small repos, prioritizing
    `resolved == 1` repos when `prefer_res1=True`) so zero repos overlap between trunk training and the holdout set.
    """
    n = len(offs)
    if k_holdout <= 0 or n < 16:
        return []
    k_eff = min(int(k_holdout), max(2, n // 6))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(128, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.92))))

    rng = np.random.default_rng((seed, 271828))
    chosen = []
    chosen_set = set()

    if meta is not None:
        res_arr, repos, _ = meta
        has_res1 = bool(prefer_res1) and bool(np.any(res_arr == 1))
        by_repo = collections.defaultdict(list)
        for i in range(n):
            if repos[i] and not (excl_sub10 and _is_sub10_repo(repos[i])):
                by_repo[repos[i]].append(i)
        # Prefer singleton repos first (and all-resolved=1 repos when prefer_res1=True), taking whole repos
        small_repos = []
        for r, idxs in by_repo.items():
            if len(idxs) <= 8 and any(min_l <= lens[i] <= max_l for i in idxs):
                all_r1 = 1 if (has_res1 and all(int(res_arr[i]) == 1 for i in idxs)) else 0
                any_r1 = 1 if (has_res1 and any(int(res_arr[i]) == 1 for i in idxs)) else 0
                small_repos.append((-all_r1, -any_r1, len(idxs), r, idxs))
        rng.shuffle(small_repos)
        small_repos.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, _, _, _, idxs in small_repos:
            if len(chosen) >= k_eff:
                break
            if len(chosen) + len(idxs) <= k_eff + 4:
                for i in idxs:
                    if i not in chosen_set:
                        chosen.append(i)
                        chosen_set.add(i)

    if len(chosen) < k_eff:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        res_arr = meta[0] if meta is not None else None
        has_res1 = bool(prefer_res1) and (res_arr is not None) and bool(np.any(res_arr == 1))
        extra = [
            i for i in range(n)
            if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in chosen_set
        ]
        rng.shuffle(extra)
        if has_res1:
            extra.sort(key=lambda idx: -(1 if int(res_arr[idx]) == 1 else 0))
        for i in extra[: k_eff - len(chosen)]:
            chosen.append(i)
            chosen_set.add(i)

    if len(chosen) < k_eff:
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in chosen_set]
        rng.shuffle(extra2)
        for i in extra2[: k_eff - len(chosen)]:
            chosen.append(i)
            chosen_set.add(i)

    return sorted(int(x) for x in chosen[:k_eff])


def split_holdout_ptr_cal(holdout_docs: list, meta, k_cal: int, seed: int, need_ptr: bool = True):
    """Splits repo-disjoint `holdout_docs` into mutually repo-disjoint `(ptr_fit_docs, cal_eval_docs)`."""
    if not holdout_docs:
        return [], []
    if not need_ptr:
        return [], sorted(int(x) for x in holdout_docs[: max(1, int(k_cal))]) if k_cal > 0 else []
    if k_cal <= 0 or len(holdout_docs) <= 1:
        return list(holdout_docs), list(holdout_docs)
    k_cal_eff = min(int(k_cal), max(1, len(holdout_docs) // 2))
    rng = np.random.default_rng((seed, 88421))
    if meta is not None:
        _, repos, _ = meta
        groups = collections.defaultdict(list)
        for d in holdout_docs:
            rk = repos[d] if repos[d] else f"__doc_{d}"
            groups[rk].append(d)
        grp_list = list(groups.values())
        rng.shuffle(grp_list)
        cal_docs, ptr_docs = [], []
        for g in grp_list:
            if len(cal_docs) < k_cal_eff:
                cal_docs.extend(g)
            else:
                ptr_docs.extend(g)
        if not ptr_docs:
            ptr_docs = list(cal_docs)
        return sorted(ptr_docs), sorted(cal_docs)
    perm = list(holdout_docs)
    rng.shuffle(perm)
    cal_docs = sorted(perm[:k_cal_eff])
    ptr_docs = sorted(perm[k_cal_eff:]) if len(perm) > k_cal_eff else list(cal_docs)
    return ptr_docs, cal_docs


def _effective_session_toks(lens: np.ndarray, T: int, one_win_per_sess: bool, multi_win_cap: int = 1) -> np.ndarray:
    if not one_win_per_sess:
        return lens.astype(np.float64)
    w_cap = max(1, int(multi_win_cap))
    if w_cap <= 1:
        return np.minimum(lens, T).astype(np.float64)
    S = max(1, int(T) // 2)
    n_win_arr = (np.maximum(lens - T, 0) + S - 1) // S + 1
    k_est = np.where(
        lens <= T,
        1,
        np.minimum(w_cap, np.minimum(n_win_arr, np.maximum(1, (lens + S) // max(1, int(T))))),
    )
    return np.where(lens <= T, lens, k_est * int(T)).astype(np.float64)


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
    global_q_blend: float = 0.50,
    sess_args_cnt: np.ndarray = None,
    args_density_gamma: float = 0.0,
    multi_win_cap: int = 1,
):
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = _effective_session_toks(lens, T, one_win_per_sess, multi_win_cap=multi_win_cap)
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

    use_dens = (sess_args_cnt is not None) and (len(sess_args_cnt) == N) and (float(args_density_gamma) > 0.0)
    if use_dens:
        dens = sess_args_cnt.astype(np.float64) / np.maximum(lens.astype(np.float64), 1.0)
        pos_d = dens[(~is_hold) & (dens > 0.002)]
        if len(pos_d) >= 16:
            med_d = float(np.median(pos_d))
            dens_w = np.clip((np.maximum(dens, 1e-4) / max(1e-4, med_d)) ** float(args_density_gamma), 0.60, 1.50)
            q_raw *= dens_w
        else:
            use_dens = False
    q_raw[is_hold] = 0.0

    repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
    mean_q = repo_num / np.maximum(repo_toks, 1.0)
    tot_eff_q = float(eff_L_train.sum())
    global_mean_q = float((eff_L_train * q_raw).sum() / max(1.0, tot_eff_q))
    gb = min(1.0, max(0.0, float(global_q_blend)))
    denom_q = (1.0 - gb) * mean_q[repo_ids] + gb * global_mean_q
    score = repo_w[repo_ids] * (q_raw / np.maximum(denom_q, 1e-6))
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    if (not use_repo) and (not use_res) and (not use_inst) and (not use_dens):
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

    exp_kept_raw = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(exp_kept_raw / 1e9, 4),
        "exp_kept_M": round(exp_kept_raw / 1e6, 3),
        "exp_kept_toks": round(exp_kept_raw, 1),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "use_dens": bool(use_dens),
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
            rest_grp = []
            for idx in grp:
                if float(p_inc[idx]) >= 0.999:
                    always_list.append(idx)
                else:
                    rest_grp.append(idx)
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
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 768,
    epoch: int = 0,
    short_pack_jitter: float = 0.0,
    b256_psum: np.ndarray = None,
    args_win_select: bool = False,
    win_offset_jitter: int = 0,
    multi_win_cap: int = 1,
):
    """Packs `<=T` sessions intact and `>T` sessions via `<tool_args>`-Yield-Aware Disjoint-Lattice Rotating FFD."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    j_max = min(max(0, int(win_offset_jitter)), S // 4)
    w_cap = max(1, int(multi_win_cap))
    use_aw = bool(args_win_select) and (b256_psum is not None) and (len(b256_psum) > 1)
    max_b_idx = (len(b256_psum) - 1) if use_aw else 0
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
            if use_aw and n_win > 1:
                y_list = []
                for w_i in range(n_win):
                    if w_i == 0:
                        sup_lo, sup_hi = slo, slo + T
                    elif w_i == n_win - 1:
                        sup_lo, sup_hi = shi - T + warm, shi
                    else:
                        sup_lo, sup_hi = slo + w_i * S + warm, slo + w_i * S + T
                    b_lo = min(max_b_idx, sup_lo >> 8)
                    b_hi = min(max_b_idx, (sup_hi + 128) >> 8)
                    y_list.append(int(b256_psum[b_hi] - b256_psum[b_lo]))
                y_max = max(y_list)
                min_y = max(64, T // 128)
                if y_max >= min_y:
                    thr = max(min_y // 2, y_max // 4)
                    cand_ws = [w_i for w_i, y_w in enumerate(y_list) if y_w >= thr]
                else:
                    cand_ws = list(range(n_win))
            else:
                cand_ws = list(range(n_win))
            m_win = len(cand_ws)
            k_emit = 1 if w_cap <= 1 else min(w_cap, m_win, max(1, (n + T // 2) // T))
            # Non-adjacent parity window rotation across `<tool_args>`-bearing windows
            n_even = (m_win + 1) // 2
            for j_emit in range(k_emit):
                k_step = (int(epoch) * k_emit + j_emit + hv) % m_win
                sel_idx = 2 * k_step if k_step < n_even else 2 * (k_step - n_even) + 1
                w = cand_ws[sel_idx]
                if w == 0:
                    full_bins.append([(s_idx, slo, slo + T, 0)])
                else:
                    base_lo = (n - T) if (w == n_win - 1) else (w * S)
                    if epoch > 0 and j_max > 0:
                        hj = ((hv * 1103515245 + int(epoch) * 1234567 + w * 99991 + j_emit * 65537) >> 8) & 0x7FFFFFFF
                        dj = (hj % (2 * j_max + 1)) - j_max
                        lo = min(n - T, max(1, base_lo + dj))
                    else:
                        lo = base_lo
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

    if epoch > 0 and short_pack_jitter > 0.0 and len(short_segs) > 1:
        rng_j = np.random.default_rng((int(epoch), 718281, len(short_segs)))
        jit = rng_j.uniform(-float(short_pack_jitter), float(short_pack_jitter), size=len(short_segs))
        order_j = np.argsort(np.array([s[0] for s in short_segs], dtype=np.float64) + jit, kind="mergesort")
        short_segs = [short_segs[int(k)] for k in order_j]
    else:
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
    short_pack_jitter: float = 0.0,
    b256_psum: np.ndarray = None,
    args_win_select: bool = False,
    win_offset_jitter: int = 0,
    multi_win_cap: int = 1,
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
                short_pack_jitter=short_pack_jitter,
                b256_psum=b256_psum, args_win_select=args_win_select, win_offset_jitter=win_offset_jitter,
                multi_win_cap=multi_win_cap,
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
                        short_pack_jitter=short_pack_jitter,
                        b256_psum=b256_psum, args_win_select=args_win_select, win_offset_jitter=win_offset_jitter,
                        multi_win_cap=multi_win_cap,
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
    prev_d128_mmap: np.ndarray = None,
    exact_orphan_damp: bool = False,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` with exact window-local causal-orphan damping (`cat=9`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            if orphan_damp and sf > 0:
                if exact_orphan_damp and prev_d128_mmap is not None:
                    c_seg = np.array(cats_mmap[a_lo + sf:a_hi], dtype=np.uint8, copy=True)
                    d_seg = prev_d128_mmap[a_lo + sf:a_hi]
                    rel_p = np.arange(sf, L, dtype=np.int32)
                    # Zero-false-positive exact causal-orphan test (`pq < a_lo`):
                    # `128 * d_seg >= rel_p + 128 => dist_cp >= 128 * d_seg - 127 >= rel_p + 1 => pq < a_lo`
                    is_orph = (c_seg == 7) & ((d_seg.astype(np.int32) << 7) >= (rel_p + 128))
                    c_seg[is_orph] = 9
                    cats[pos + sf:pos + L] = c_seg
                elif orphan_prefix > sf:
                    c_seg = np.array(cats_mmap[a_lo + sf:a_hi], dtype=np.uint8, copy=True)
                    damp_end = min(len(c_seg), orphan_prefix - sf)
                    if damp_end > 0:
                        pre = c_seg[:damp_end]
                        pre[pre == 7] = 9
                    cats[pos + sf:pos + L] = c_seg
                else:
                    cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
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


def _canon_repo_key(r) -> str:
    if not r:
        return ""
    s = str(r).strip().lower()
    if "__" in s and "/" not in s:
        parts = s.split("__", 1)
        s = f"{parts[0]}_{parts[1]}"
    return s.replace("/", "_")


def _open_gz_reader(path: str):
    try:
        import pyarrow as pa
        return io.BufferedReader(pa.input_stream(path, compression="gzip"), buffer_size=1 << 20)
    except Exception:
        return gzip.open(path, "rb")


def discover_extra_streams(data_dir: str, preferred_spec: str) -> list:
    """Schema-adaptive discovery of OpenHands `<think>+<tool_call>` `.jsonl.gz` streams under `<data_dir>/extra`.
    Honors preferred subset weights when matching directories exist and cleanly falls back to auto-probed
    compatible streams (or `[]` when `<data_dir>/extra` is absent in `--mode final`).
    """
    extra_root = os.path.join(data_dir, "extra")
    if not os.path.isdir(extra_root):
        return []

    pref_weights = {}
    pref_order = []
    for tok_s in str(preferred_spec or "").split(","):
        tok_s = tok_s.strip()
        if not tok_s:
            continue
        if ":" in tok_s:
            nm, wt_s = tok_s.split(":", 1)
            nm = nm.strip()
            try:
                wt = max(0, int(wt_s.strip()))
            except ValueError:
                wt = 1
        else:
            nm, wt = tok_s, 1
        if nm and wt > 0:
            pref_weights[nm] = wt
            pref_order.append(nm)

    candidates = []
    root_gz = os.path.join(extra_root, "sessions.jsonl.gz")
    if os.path.isfile(root_gz):
        candidates.append(("extra_root", root_gz))
    try:
        sub_names = sorted(os.listdir(extra_root))
    except OSError:
        sub_names = []
    # Probe preferred subsets first so `/data/train/extra` finishes in ~15 ms without touching `c1..c12`/`d1..d2`
    ordered_subs = [nm for nm in pref_order if nm in sub_names]
    if not ordered_subs:
        ordered_subs = sub_names
    else:
        for nm in sub_names:
            if nm not in pref_weights and len(ordered_subs) < 8 and not os.path.isfile(os.path.join(extra_root, pref_order[0], "sessions.jsonl.gz")):
                ordered_subs.append(nm)

    def _probe_stream(sub_nm: str, gz_p: str):
        n_ok = 0
        has_res = False
        try:
            f = _open_gz_reader(gz_p)
            try:
                for _ in range(64):
                    ln = f.readline()
                    if not ln:
                        break
                    if b"\"resolved\"" in ln:
                        has_res = True
                    if (b"<|start_header_id|>" in ln) and (b"<tool_call>" in ln) and (b"<think>" in ln):
                        n_ok += 1
                        if n_ok >= 2:
                            break
            finally:
                f.close()
        except Exception:
            return None
        if n_ok == 0:
            return None
        return (sub_nm, gz_p, has_res)

    probed = {}
    for sub_nm in ordered_subs:
        gz_p = os.path.join(extra_root, sub_nm, "sessions.jsonl.gz")
        if os.path.isfile(gz_p):
            res_p = _probe_stream(sub_nm, gz_p)
            if res_p is not None:
                probed[sub_nm] = res_p
    for sub_nm, gz_p in candidates:
        if sub_nm not in probed:
            res_p = _probe_stream(sub_nm, gz_p)
            if res_p is not None:
                probed[sub_nm] = res_p

    # If preferred names didn't match (e.g. differently named subdirectories in `--mode final`), probe all subdirs
    if not probed and sub_names:
        for sub_nm in sub_names:
            gz_p = os.path.join(extra_root, sub_nm, "sessions.jsonl.gz")
            if os.path.isfile(gz_p):
                res_p = _probe_stream(sub_nm, gz_p)
                if res_p is not None:
                    probed[sub_nm] = res_p

    specs = []
    for nm in pref_order:
        if nm in probed:
            _, gz_p, has_res = probed[nm]
            specs.append((nm, gz_p, int(pref_weights[nm]), bool(has_res)))
    if not specs:
        for nm in sorted(probed.keys()):
            _, gz_p, has_res = probed[nm]
            specs.append((nm, gz_p, 2, bool(has_res)))
    return specs


class ExtraStreamPool:
    """All-8-Rank Strided Zero-Idle `/data/train/extra/` Multilingual Streamer (`2.43M tok/s/rank`).
    Streams `resolved==1` + `<think>` + `<tool_call>` sessions strided `line_idx % world == rank`,
    canonicalizes `repo_key` to prevent unseen-holdout leakage, shifts token categories `0..9 -> 10..19`
    for `ExtraRoleGate`, and emits deterministic block-shuffled sessions into a bounded FIFO queue.
    """

    def __init__(
        self,
        stream_specs: list,
        ctok: M.CopyTikTok,
        tagger: ToolArgsTokenTagger,
        holdout_repo_keys: set,
        train_res1_repos: set,
        rank: int,
        world: int,
        seed: int,
        dup_keep: float = 0.25,
        reservoir_size: int = 512,
        smoke_mode: bool = False,
    ):
        self.stream_specs = list(stream_specs or [])
        self.ctok = ctok
        self.tagger = tagger
        self.holdout_repo_keys = set(holdout_repo_keys or ())
        self.train_res1_repos = set(train_res1_repos or ())
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.dup_keep = min(1.0, max(0.0, float(dup_keep)))
        self.dup_thresh = int(round(self.dup_keep * 4294967296.0))
        self.reservoir_size = max(32, int(reservoir_size))
        self.shuf_block = 6 if smoke_mode else 48
        self.doc_q = queue.Queue(maxsize=self.reservoir_size)
        self._seg_buf = []
        self._rng_pack = np.random.default_rng((self.seed + 991, self.rank))
        self._stop_evt = threading.Event()
        self._thr = None
        self._started = False
        self.docs_produced = 0
        self.toks_produced = 0
        self.holdout_skipped = 0
        self.dup_skipped = 0

        # Deterministic interleaved round-robin schedule across weighted subsets (e.g. a:3,b3:3,b4:2,b1:2)
        self._sched = []
        if self.stream_specs:
            rem = [max(1, int(sp[2])) for sp in self.stream_specs]
            tot_w = sum(rem)
            cur = [0] * len(self.stream_specs)
            for _ in range(tot_w):
                best_i = 0
                best_v = -10**9
                for idx_s, w_s in enumerate(rem):
                    cur[idx_s] += w_s
                    if cur[idx_s] > best_v:
                        best_v = cur[idx_s]
                        best_i = idx_s
                cur[best_i] -= tot_w
                self._sched.append(best_i)

    @property
    def active(self) -> bool:
        return len(self.stream_specs) > 0

    def start(self):
        if self.active and not self._started:
            self._started = True
            self._thr = threading.Thread(target=self._worker, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.doc_q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=1.5)
            self._thr = None
        self._seg_buf.clear()

    def _encode_and_tag(self, s: str):
        if s.startswith("<|begin_of_text|>"):
            s = s[17:]
        if s.endswith("<|end_of_text|>"):
            s = s[:-15]
        if not s:
            return None
        body_ids = self.ctok.encode_native(s)
        n_b = len(body_ids)
        if n_b < 8:
            return None
        L = n_b + 2
        arr = np.empty(L, dtype=np.uint16)
        arr[0] = self.ctok.bos_id
        arr[1 : 1 + n_b] = body_ids
        arr[1 + n_b] = self.ctok.eos_id
        c_raw, d_arr = self.tagger.tag_session_slice(arr[:-1].astype(np.int64), 0, L, return_prev_d128=True)
        n_args = int(np.count_nonzero((c_raw == 6) | (c_raw == 7)))
        if n_args <= 0:
            return None
        c_arr = (c_raw + 10).astype(np.uint8)
        return (arr, c_arr, d_arr)

    def _worker(self):
        readers = []
        line_idxs = []
        pass_idxs = []
        dead = []
        for nm, gz_p, _, _ in self.stream_specs:
            try:
                readers.append(_open_gz_reader(gz_p))
                line_idxs.append(0)
                pass_idxs.append(0)
                dead.append(False)
            except Exception:
                readers.append(None)
                line_idxs.append(0)
                pass_idxs.append(0)
                dead.append(True)

        blk_buf = []
        blk_idx = 0
        sched_pos = 0
        n_sched = len(self._sched)
        try:
            while not self._stop_evt.is_set() and n_sched > 0 and not all(dead):
                s_idx = self._sched[sched_pos]
                sched_pos = (sched_pos + 1) % n_sched
                if dead[s_idx]:
                    continue
                sub_nm, gz_p, _, has_res = self.stream_specs[s_idx]

                # Advance this stream until we find 1 kept session for this rank (or hit EOF and wrap)
                tries = 0
                while not self._stop_evt.is_set() and tries < 512:
                    tries += 1
                    rdr = readers[s_idx]
                    if rdr is None:
                        dead[s_idx] = True
                        break
                    try:
                        ln = rdr.readline()
                    except Exception:
                        ln = b""
                    if not ln:
                        try:
                            rdr.close()
                        except Exception:
                            pass
                        try:
                            readers[s_idx] = _open_gz_reader(gz_p)
                            line_idxs[s_idx] = 0
                            pass_idxs[s_idx] += 1
                            continue
                        except Exception:
                            readers[s_idx] = None
                            dead[s_idx] = True
                            break

                    li = line_idxs[s_idx]
                    line_idxs[s_idx] = li + 1
                    if (li % self.world) != self.rank:
                        continue
                    if has_res:
                        hdr = ln[:512]
                        if not (
                            (b"\"resolved\": 1" in hdr)
                            or (b"\"resolved\":1" in hdr)
                            or (b"\"resolved\": true" in hdr)
                            or (b"\"resolved\":true" in hdr)
                            or (b"\"resolved\": 1" in ln[-256:])
                            or (b"\"resolved\": true" in ln[-256:])
                        ):
                            continue
                    if (b"<tool_call>" not in ln) or (b"<think>" not in ln):
                        continue
                    try:
                        d = json.loads(ln)
                    except Exception:
                        continue
                    if has_res and d.get("resolved") not in (1, True):
                        continue
                    rk = _canon_repo_key(d.get("repo_key") or d.get("repo"))
                    if rk and rk in self.holdout_repo_keys:
                        self.holdout_skipped += 1
                        continue
                    if self.dup_keep < 0.9999 and rk and (rk in self.train_res1_repos):
                        key_b = f"{sub_nm}:{pass_idxs[s_idx]}:{li}".encode("ascii")
                        if (zlib.crc32(key_b) & 0xFFFFFFFF) >= self.dup_thresh:
                            self.dup_skipped += 1
                            continue
                    item = self._encode_and_tag(d.get("text") or "")
                    if item is None:
                        continue

                    blk_buf.append(item)
                    self.docs_produced += 1
                    self.toks_produced += int(len(item[0]))
                    if len(blk_buf) >= self.shuf_block:
                        rng_b = np.random.default_rng((self.seed, self.rank, blk_idx))
                        blk_idx += 1
                        order = rng_b.permutation(len(blk_buf))
                        for o_i in order:
                            doc_it = blk_buf[int(o_i)]
                            while not self._stop_evt.is_set():
                                try:
                                    self.doc_q.put(doc_it, timeout=0.2)
                                    break
                                except queue.Full:
                                    continue
                        blk_buf.clear()
                    break
        finally:
            for rdr in readers:
                if rdr is not None:
                    try:
                        rdr.close()
                    except Exception:
                        pass

    def _slice_doc_into_segs(self, doc_item, T: int, ctx_warmup: int, multi_win_cap: int):
        arr, c_arr, d_arr = doc_item
        L = len(arr)
        if L <= T:
            self._seg_buf.append((arr, c_arr, d_arr, 0, L, 0))
            return
        # Multi-window `<tool_args>`-guided slicing matching primary `pack_epoch_bins`
        stride = max(1024, T - max(0, int(ctx_warmup)))
        cand_wins = []
        a_lo = 0
        while a_lo < L:
            a_hi = min(L, a_lo + T)
            if a_hi - a_lo < min(1024, T // 2) and a_lo > 0:
                a_lo = max(0, L - T)
                a_hi = L
            sf = 0 if a_lo == 0 else min(int(ctx_warmup), (a_hi - a_lo) // 2)
            sl_c = c_arr[a_lo + sf : a_hi]
            acnt = int(np.count_nonzero((sl_c == 16) | (sl_c == 17)))
            if acnt > 0:
                cand_wins.append((acnt, a_lo, a_hi, sf))
            if a_hi >= L:
                break
            a_lo += stride
        if not cand_wins:
            self._seg_buf.append((arr, c_arr, d_arr, 0, T, 0))
            return
        cap = max(1, int(multi_win_cap))
        if len(cand_wins) > cap:
            cand_wins.sort(key=lambda x: x[0], reverse=True)
            cand_wins = cand_wins[:cap]
            cand_wins.sort(key=lambda x: x[1])
        for _, w_lo, w_hi, w_sf in cand_wins:
            self._seg_buf.append((arr, c_arr, d_arr, w_lo, w_hi, w_sf))

    def next_packed_window(
        self,
        T: int,
        bos_id: int,
        eos_id: int,
        ctx_warmup: int = 8192,
        multi_win_cap: int = 2,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        exact_orphan_damp: bool = True,
    ):
        while len(self._seg_buf) < 20:
            try:
                doc_it = self.doc_q.get(timeout=0.025) if len(self._seg_buf) == 0 else self.doc_q.get_nowait()
            except queue.Empty:
                break
            self._slice_doc_into_segs(doc_it, T, ctx_warmup, multi_win_cap)

        if not self._seg_buf:
            return None

        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        # First segment in FIFO order + Best-Fit fill of remaining capacity from staging buffer
        picked = [self._seg_buf.pop(0)]
        rem_cap = T - (picked[0][4] - picked[0][3])
        while rem_cap >= 256 and self._seg_buf:
            best_k = -1
            best_len = -1
            for k_i, seg_k in enumerate(self._seg_buf):
                lk = seg_k[4] - seg_k[3]
                if lk <= rem_cap and lk > best_len:
                    best_len = lk
                    best_k = k_i
            if best_k < 0:
                break
            picked.append(self._seg_buf.pop(best_k))
            rem_cap -= best_len

        for arr, c_arr, d_arr, a_lo, a_hi, sf in picked:
            L = a_hi - a_lo
            ids[pos : pos + L] = arr[a_lo:a_hi]
            if sf < L:
                elig_tgt[pos + sf : pos + L] = True
                if orphan_damp and sf > 0:
                    c_seg = np.array(c_arr[a_lo + sf : a_hi], dtype=np.uint8, copy=True)
                    if exact_orphan_damp and d_arr is not None:
                        d_seg = d_arr[a_lo + sf : a_hi]
                        rel_p = np.arange(sf, L, dtype=np.int32)
                        is_orph = (c_seg == 17) & ((d_seg.astype(np.int32) << 7) >= (rel_p + 128))
                        c_seg[is_orph] = 19
                    elif orphan_prefix > sf:
                        damp_end = min(len(c_seg), orphan_prefix - sf)
                        if damp_end > 0:
                            pre = c_seg[:damp_end]
                            pre[pre == 17] = 19
                    cats[pos + sf : pos + L] = c_seg
                else:
                    cats[pos + sf : pos + L] = c_arr[a_lo + sf : a_hi]
            pos += L
        _pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (`0` per-step `cudaHostAlloc` / regex tagging)
    with deterministic cross-rank interleaved `/data/train/extra/` slot scheduling and exact bin-cursor handoff.
    """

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
        prev_d128_mmap: np.ndarray = None,
        exact_orphan_damp: bool = False,
        extra_pool: ExtraStreamPool = None,
        extra_sched: tuple = None,
        ctx_warmup: int = 8192,
        multi_win_cap: int = 2,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.prev_d128_mmap = prev_d128_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.exact_orphan_damp = bool(exact_orphan_damp)
        self.ctx_warmup = int(ctx_warmup)
        self.multi_win_cap = int(multi_win_cap)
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
        self.extra_pool = extra_pool
        self.extra_sched = extra_sched
        self.has_extra = (
            extra_pool is not None
            and extra_pool.active
            and extra_sched is not None
            and float(extra_sched[0]) > 0.0
        )

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_perm = max(1, len(self._perm))
        self.bin_pos = min(n_perm - 1, max(0, int(round(float(start_frac) * n_perm))))
        self._init_ep = self._cur_ep
        self._init_bin_pos = self.bin_pos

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

    def _p_extra_for_stage_step(self, s: int) -> float:
        if not self.has_extra:
            return 0.0
        p_init, d_start, d_zero, st_t0, st_t1, est_st_steps = self.extra_sched
        if p_init <= 0.0:
            return 0.0
        t_est = st_t0 + ((s + 0.5) / float(max(1, est_st_steps))) * max(0.0, st_t1 - st_t0)
        if t_est <= d_start:
            return float(p_init)
        if t_est >= d_zero:
            return 0.0
        u = (t_est - d_start) / max(1e-6, d_zero - d_start)
        return float(p_init) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, u))))

    def _k_extra_for_step(self, s: int, acc: float):
        p_ex = self._p_extra_for_stage_step(s)
        if p_ex <= 1e-9 or not self.has_extra:
            return 0, 0.0
        want = acc + self.B * p_ex
        k_ex = min(self.B, max(0, int(math.floor(want + 0.5))))
        return k_ex, (want - k_ex)

    def prim_bins_consumed(self, steps_consumed: int) -> int:
        if not self.has_extra:
            return int(steps_consumed) * self.B
        tot_p = 0
        acc = 0.0
        for s in range(max(0, int(steps_consumed))):
            k_ex, acc = self._k_extra_for_step(s, acc)
            tot_p += (self.B - k_ex)
        return tot_p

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
        """Computes exact `(cur_ep, ep_frac)` after `steps_consumed` steps from initial bin cursor."""
        ep = self._init_ep
        bpos = self._init_bin_pos
        rem_bins = self.prim_bins_consumed(steps_consumed)
        while rem_bins > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_pad = max(1, ((max(self.B, n_b) + self.B - 1) // self.B) * self.B)
            avail = n_pad - bpos
            if rem_bins < avail:
                bpos += rem_bins
                return ep, bpos / float(n_pad)
            rem_bins -= avail
            ep += 1
            bpos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = max(1, ((max(self.B, n_b) + self.B - 1) // self.B) * self.B)
        return ep, bpos / float(n_pad)

    def start(self):
        if not self._started:
            self._init_ep = self._cur_ep
            self._init_bin_pos = self.bin_pos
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
        bpos = self.bin_pos
        T = self.T
        st_step = 0
        extra_acc = 0.0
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
                if not self.has_extra:
                    if bpos + self.B > len(self._perm):
                        ep += 1
                        bpos = 0
                        self._load_epoch(ep)
                    base = bpos + self.lo
                    for j in range(self.bl):
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                            prev_d128_mmap=self.prev_d128_mmap, exact_orphan_damp=self.exact_orphan_damp,
                        )
                        ids_2d[j] = ids_1d
                        cats_2d[j] = cats_1d
                        elig_2d[j] = elig_1d
                    bpos += self.B
                else:
                    k_ex, extra_acc = self._k_extra_for_step(st_step, extra_acc)
                    k_prim = self.B - k_ex
                    slot_prim = {}
                    for i_p in range(k_prim):
                        self._load_epoch(ep)
                        if bpos >= len(self._perm):
                            ep += 1
                            bpos = 0
                            self._load_epoch(ep)
                        b_idx = int(self._perm[bpos])
                        g_slot = (st_step * 3 + i_p) % self.B
                        slot_prim[g_slot] = self.bins[b_idx]
                        bpos += 1
                    for j in range(self.bl):
                        g_slot = self.lo + j
                        if g_slot in slot_prim:
                            ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                                self.toks, self.cats_mmap, slot_prim[g_slot], T, self.bos_id, self.eos_id,
                                orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                                prev_d128_mmap=self.prev_d128_mmap, exact_orphan_damp=self.exact_orphan_damp,
                            )
                        else:
                            ex_win = self.extra_pool.next_packed_window(
                                T, self.bos_id, self.eos_id,
                                ctx_warmup=self.ctx_warmup, multi_win_cap=self.multi_win_cap,
                                orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                                exact_orphan_damp=self.exact_orphan_damp,
                            )
                            if ex_win is not None:
                                ids_1d, cats_1d, elig_1d = ex_win
                            else:
                                self._load_epoch(ep)
                                fb_idx = int(self._perm[(bpos + g_slot) % len(self._perm)])
                                ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                                    self.toks, self.cats_mmap, self.bins[fb_idx], T, self.bos_id, self.eos_id,
                                    orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                                    prev_d128_mmap=self.prev_d128_mmap, exact_orphan_damp=self.exact_orphan_damp,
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
                st_step += 1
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




# --------------------- Clock-Fraction WSD Schedule + Multi-Rate 2TS/3TS Krause-RMS DynEval Calibration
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


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling + Post-Clock Multi-Rate 3TS Conjugate DynEval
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
    """Throughput-invariant WSD LR-integral Frobenius-ball contraction schedule (`@sr-34 #3393412#3`):
    `fball_scale(p) = final_scale ** (F(p) / F(1.0))` where `F(p) = int_0^p wsd(u) du`.
    """
    fs = float(final_scale)
    if fs <= 0.0 or abs(fs - 1.0) < 1e-6:
        return 1.0
    p = min(1.0, max(0.0, float(t_frac)))
    d = max(0.0, min(1.0, float(wsd_decay)))
    s_end = max(0.0, 1.0 - d)
    m = float(min_lr_frac)

    def _F(q: float) -> float:
        if q <= s_end or d <= 1e-8:
            return q
        u = min(1.0, max(0.0, (q - s_end) / d))
        return s_end + d * (u - 0.5 * (1.0 - m) * u * u)

    denom = max(1e-8, _F(1.0))
    return float(fs ** (_F(p) / denom))


@torch.no_grad()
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


def verify_dyn_causality(
    model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict,
    head_fisher=None, trunk_fisher=None, pointer=None,
) -> float:
    """Runs exact prefix-perturbation causality check (`nanotb.bpb.causal_check` logic, including `<eos>` multi-doc boundary,
    non-chunk-aligned `cut`, and active `SessionPointer`) across `head`, `last_swiglu`, and `deep_tta` modes.
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 2 + 73, 512))
    if T_chk < 16:
        return 0.0
    w_wrap = M._M(
        model, ctok, device, seq_len, dyn_cfg=dyn_cfg,
        head_fisher=head_fisher, trunk_fisher=trunk_fisher, pointer=pointer,
    )
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    tc_enter = ctok.token_to_id("<tool_call>")
    if tc_enter is not None and T_chk > 64:
        x[0, T_chk // 4] = int(tc_enter)
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    diff = float((lx - ly).abs().max().item())
    # Also test short prefix cut < chunk to verify T <= chunk uses identical numerical path!
    if cut > c_sz and c_sz > 32:
        short_cut = c_sz // 2 + 7
        ls = w_wrap.logits(x[:, :short_cut])
        diff = max(diff, float((lx[:, :short_cut] - ls).abs().max().item()))
    return diff


def prepare_static_eval_pack(
    ctok: M.CopyTikTok, tagger: ToolArgsTokenTagger, texts: list, seq_len: int,
    rank: int, world: int, smoke_mode: bool = False,
) -> dict:
    """Pre-tokenizes & tags `texts` ONCE on CPU and LPT-shards 32K sliding windows across DDP ranks,
    enabling zero-tokenization, zero-allocation live milestone BPB probes (`total`, `synth`, `copy`).
    """
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id_h = -1 if eot_tok is None else int(eot_tok)
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    windows = []
    tot_bytes = 0.0
    synth_bytes = 0.0
    copy_bytes = 0.0
    S = max(1, int(seq_len) // 2)
    for d_idx, text in enumerate(texts):
        if not text:
            continue
        ids_list = ctok.encode(text)
        if len(ids_list) < 16:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        ids_np = np.asarray(ids_list, dtype=np.int64)
        c_full = tagger.tag_session_slice(ids_np, 0, len(ids_np))
        copy_m = a_mask & (c_full == 7)
        synth_m = a_mask & (c_full != 7)
        if not smoke_mode:
            tot_bytes += float(a_bytes)
        lo, prev = 0, 0
        n_tok = len(ids_np)
        n_w_doc = 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_np[lo:hi]
            win_m = a_mask[lo:hi]
            win_cp = copy_m[lo:hi]
            win_sy = synth_m[lo:hi]
            if len(win_ids) > sf and bool(win_m[sf:].any()):
                if smoke_mode:
                    tot_bytes += float(pb_lens[win_ids[sf:][win_m[sf:]]].sum())
                synth_bytes += float(pb_lens[win_ids[sf:][win_sy[sf:]]].sum())
                copy_bytes += float(pb_lens[win_ids[sf:][win_cp[sf:]]].sum())
                windows.append((len(win_ids), d_idx, sf, win_ids, win_m, win_cp))
                n_w_doc += 1
                if smoke_mode and n_w_doc >= 2:
                    break
            if hi == n_tok:
                break
            prev = hi
            lo += S
    windows.sort(key=lambda x: -x[0])
    return {
        "my_wins": windows[rank::world],
        "tot_bytes": float(tot_bytes),
        "synth_bytes": float(synth_bytes),
        "copy_bytes": float(copy_bytes),
        "seq_len": int(seq_len),
        "eos_id": eos_id,
        "eot_id": eot_id_h,
    }


@torch.no_grad()
def eval_static_pack_bpb(
    model, eval_pack: dict, rope_cos: torch.Tensor, rope_sin: torch.Tensor,
    device: torch.device, use_ddp: bool, opt=None, use_direct_leaf: bool = False,
):
    """Evaluates pre-built `eval_pack` returning `(bpb_total, bpb_synth, bpb_copy)` with zero GPU workspace
    allocation during mid-training milestone probes when `opt` + `use_direct_leaf` are supplied.
    """
    if not eval_pack or eval_pack.get("tot_bytes", 0.0) <= 0.0:
        return 0.0, 0.0, 0.0
    eos_id = int(eval_pack["eos_id"])
    eot_id_h = int(eval_pack["eot_id"])
    ln2 = math.log(2.0)
    use_opt_leaves = (opt is not None) and bool(use_direct_leaf)
    W_dt = opt.head_act.detach() if use_opt_leaves else model.lm_head.weight.detach()

    prev_drop = float(getattr(model, "drop_p", 0.0))
    was_train = bool(model.training)
    model.drop_p = 0.0
    model.eval()
    try:
        stats_loc = torch.zeros(3, dtype=torch.float64, device=device)
        for _, _, sf, win_ids, win_m, win_cp in eval_pack["my_wins"]:
            ids_2d = torch.from_numpy(win_ids).to(device=device, dtype=torch.long).unsqueeze(0)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            if use_opt_leaves:
                h = model.hidden(
                    ids_1d, rope_cos.index_select(0, pos_r), rope_sin.index_select(0, pos_r),
                    dk_r, cu_r, max(1, len(win_ids)),
                    log_pos=lp_r, sink_local=sl_r,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h = model.hidden(
                    ids_1d, rope_cos.index_select(0, pos_r), rope_sin.index_select(0, pos_r),
                    dk_r, cu_r, max(1, len(win_ids)),
                    log_pos=lp_r, sink_local=sl_r,
                )
            sel = torch.from_numpy(win_m[sf : len(win_ids)]).to(device=device, dtype=torch.bool)
            cp_sub = torch.from_numpy(win_cp[sf : len(win_ids)][win_m[sf : len(win_ids)]]).to(device=device, dtype=torch.bool)
            h_sel = h[sf - 1 : len(win_ids) - 1][sel]
            t_sel = ids_1d[sf : len(win_ids)][sel]
            logits_sel = (h_sel @ W_dt.to(h.dtype).t()).float()
            nll_vec = F.cross_entropy(logits_sel, t_sel, reduction="none") / ln2
            tot_b = float(nll_vec.double().sum().item())
            cp_b = float(nll_vec[cp_sub].double().sum().item()) if bool(cp_sub.any()) else 0.0
            stats_loc[0] += tot_b
            stats_loc[1] += (tot_b - cp_b)
            stats_loc[2] += cp_b
    finally:
        model.drop_p = prev_drop
        if was_train:
            model.train()

    if use_ddp:
        dist.all_reduce(stats_loc, op=dist.ReduceOp.SUM)
    bpb_tot = float(stats_loc[0].item() / max(1.0, eval_pack["tot_bytes"]))
    bpb_syn = float(stats_loc[1].item() / max(1.0, eval_pack["synth_bytes"])) if eval_pack["synth_bytes"] > 0 else 0.0
    bpb_cpy = float(stats_loc[2].item() / max(1.0, eval_pack["copy_bytes"])) if eval_pack["copy_bytes"] > 0 else 0.0
    return bpb_tot, bpb_syn, bpb_cpy


@torch.no_grad()
def calibrate_folded_head_temp(
    model, eval_pack: dict, rope_cos: torch.Tensor, rope_sin: torch.Tensor,
    device: torch.device, use_ddp: bool, arm_rank: int = 0,
):
    """Zero-FLOP post-SWA folded `lm_head` inverse-temperature calibration on unseen-repo `cal_eval_pack`.
    Evaluates exact BF16-quantized `(W_fp32 * (1/tau)).to(h_dt)` matching `M._M.logits` bit-for-bit,
    and folds `1/best_tau` in-place ONLY if `bpb(best_tau) <= bpb(1.0) - 1e-5`.
    """
    if not eval_pack or eval_pack.get("tot_bytes", 0.0) <= 0.0:
        return 0.0, 0.0, 0.0, {"enabled": False, "picked_tau": 1.0, "delta": 0.0}
    t0 = time.perf_counter()
    eos_id = int(eval_pack["eos_id"])
    eot_id_h = int(eval_pack["eot_id"])
    ln2 = math.log(2.0)
    tau_grid = [0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.00, 1.01, 1.02, 1.04, 1.06, 1.08, 1.12]
    idx_base = tau_grid.index(1.00)
    n_tau = len(tau_grid)

    prev_drop = float(getattr(model, "drop_p", 0.0))
    was_train = bool(model.training)
    model.drop_p = 0.0
    model.eval()
    h_list, t_list, cp_list = [], [], []
    h_dt = None
    try:
        for _, _, sf, win_ids, win_m, win_cp in eval_pack["my_wins"]:
            ids_2d = torch.from_numpy(win_ids).to(device=device, dtype=torch.long).unsqueeze(0)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            h = model.hidden(
                ids_1d, rope_cos.index_select(0, pos_r), rope_sin.index_select(0, pos_r),
                dk_r, cu_r, max(1, len(win_ids)),
                log_pos=lp_r, sink_local=sl_r,
            )
            h_dt = h.dtype
            sel = torch.from_numpy(win_m[sf : len(win_ids)]).to(device=device, dtype=torch.bool)
            cp_sub = torch.from_numpy(win_cp[sf : len(win_ids)][win_m[sf : len(win_ids)]]).to(device=device, dtype=torch.bool)
            h_sel = h[sf - 1 : len(win_ids) - 1][sel]
            t_sel = ids_1d[sf : len(win_ids)][sel]
            if t_sel.numel() > 0:
                h_list.append(h_sel)
                t_list.append(t_sel)
                cp_list.append(cp_sub)
    finally:
        model.drop_p = prev_drop
        if was_train:
            model.train()

    stats_loc = torch.zeros((n_tau, 3), dtype=torch.float64, device=device)
    if h_list:
        h_cat = torch.cat(h_list, dim=0)
        t_cat = torch.cat(t_list, dim=0)
        cp_cat = torch.cat(cp_list, dim=0)
        del h_list, t_list, cp_list
        W_fp32 = model.lm_head.weight.detach().float()
        dt_eval = h_cat.dtype if h_dt is None else h_dt
        n_tok_sel = int(t_cat.shape[0])
        for ti, tau_v in enumerate(tau_grid):
            W_scaled = (W_fp32 if abs(tau_v - 1.0) < 1e-9 else (W_fp32 * (1.0 / float(tau_v)))).to(dt_eval)
            tot_b = 0.0
            cp_b = 0.0
            for i0 in range(0, n_tok_sel, 4096):
                i1 = min(i0 + 4096, n_tok_sel)
                lg_c = (h_cat[i0:i1] @ W_scaled.t()).float()
                nll_c = F.cross_entropy(lg_c, t_cat[i0:i1], reduction="none") / ln2
                tot_b += float(nll_c.double().sum().item())
                cp_m = cp_cat[i0:i1]
                if bool(cp_m.any()):
                    cp_b += float(nll_c[cp_m].double().sum().item())
            stats_loc[ti, 0] = tot_b
            stats_loc[ti, 1] = tot_b - cp_b
            stats_loc[ti, 2] = cp_b
        del h_cat, t_cat, cp_cat, W_fp32

    if use_ddp:
        dist.all_reduce(stats_loc, op=dist.ReduceOp.SUM)
    tot_bytes = max(1.0, float(eval_pack["tot_bytes"]))
    syn_bytes = float(eval_pack["synth_bytes"])
    cpy_bytes = float(eval_pack["copy_bytes"])
    bpb_tots = [float(stats_loc[i, 0].item() / tot_bytes) for i in range(n_tau)]
    bpb_syns = [float(stats_loc[i, 1].item() / syn_bytes) if syn_bytes > 0 else 0.0 for i in range(n_tau)]
    bpb_cpys = [float(stats_loc[i, 2].item() / cpy_bytes) if cpy_bytes > 0 else 0.0 for i in range(n_tau)]

    pick_t = torch.tensor([idx_base], dtype=torch.int32, device=device)
    if arm_rank == 0:
        base_bpb = bpb_tots[idx_base]
        best_idx = min(range(n_tau), key=lambda i: bpb_tots[i])
        if best_idx != idx_base and bpb_tots[best_idx] <= base_bpb - 1e-5:
            pick_t[0] = int(best_idx)
    if use_ddp:
        dist.broadcast(pick_t, src=0)
    picked_idx = int(pick_t[0].item())
    picked_tau = float(tau_grid[picked_idx])
    if picked_idx != idx_base:
        model.lm_head.weight.data.mul_(1.0 / picked_tau)
    info = {
        "enabled": True,
        "base_bpb": round(bpb_tots[idx_base], 6),
        "picked_bpb": round(bpb_tots[picked_idx], 6),
        "picked_tau": round(picked_tau, 4),
        "delta": round(bpb_tots[picked_idx] - bpb_tots[idx_base], 6),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return bpb_tots[picked_idx], bpb_syns[picked_idx], bpb_cpys[picked_idx], info


@torch.no_grad()
def eval_static_unseen_bpb(
    model, ctok: M.CopyTikTok, holdout_texts: list, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool, smoke_mode: bool = False,
) -> float:
    """Computes exact tool-args BPB on unseen `cal_eval_docs` for paired `final` vs `swa` selection,
    load-balanced at the flattened 32K-window level across all DDP ranks.
    """
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return 0.0
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False})
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    W_dt = model.lm_head.weight.detach()

    # Build flat window list across all docs, then LPT-shard across ranks (zero rank imbalance!)
    windows = []
    tot_bytes = 0.0
    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        ids_list = w_helper.tokenize(text)
        if len(ids_list) < 16:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        tot_bytes += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        n_w_doc = 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_m = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_m[sf:].any()):
                windows.append((len(win_ids), d_idx, sf, win_ids, win_m))
                n_w_doc += 1
                if smoke_mode and n_w_doc >= 2:
                    break
            if hi == n_tok:
                break
            prev = hi
            lo += S
    windows.sort(key=lambda x: -x[0])

    bits_loc = torch.zeros(1, dtype=torch.float64, device=device)
    for _, _, sf, win_ids, win_m in windows[rank::world]:
        ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        ids_1d = ids_2d.reshape(-1)
        h = model.hidden(
            ids_1d, rope_cos.index_select(0, pos_r), rope_sin.index_select(0, pos_r),
            dk_r, cu_r, max(1, len(win_ids)),
            log_pos=torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0)),
            sink_local=(~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r),
        )
        sel = torch.from_numpy(win_m[sf : len(win_ids)]).to(device=device, dtype=torch.bool)
        h_sel = h[sf - 1 : len(win_ids) - 1][sel]
        t_sel = ids_1d[sf : len(win_ids)][sel]
        logits_sel = (h_sel @ W_dt.to(h.dtype).t()).float()
        bits_loc[0] += float((F.cross_entropy(logits_sel, t_sel, reduction="sum") / ln2).item())
    if use_ddp:
        dist.all_reduce(bits_loc, op=dist.ReduceOp.SUM)
    return float(bits_loc[0].item() / max(1.0, tot_bytes))


def estimate_trunk_fisher(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    seq_len: int,
    start_layer: int,
    n_docs: int,
    chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
) -> dict:
    """8-GPU parallel diagonal per-row empirical Fisher estimator over layers `start_layer..L-1`
    (ALL GAU matrices + SwiGLU `w_gate, w_up, w_down`) + `lm_head`, strictly on non-holdout `--data/train` docs.
    """
    t0 = time.perf_counter()
    L = len(model.layers)
    n_enc = L // 2
    start_layer = max(0, min(int(start_layer), L))
    D = int(model.c["hidden"])
    eps = float(model.c["eps"])
    eos_id = int(model.c["eos_id"])
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    role_tbl = M.build_vocab_role_tables(ctok, int(model.c["vocab"]), model.c.get("bos_id", M.BOS_ID), eos_id)
    eot_id_h = int(model.c.get("eot_id", -1))
    if eot_id_h < 0:
        eot_id_h = int(role_tbl.get("eot_id", -1))

    train_pool = [i for i in range(len(offs)) if i not in holdout_set and int(offs[i, 1] - offs[i, 0]) > max(128, chunk)]
    if not train_pool:
        train_pool = [i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) > 16]
    rng = np.random.default_rng((seed, 77113))
    rng.shuffle(train_pool)
    chosen = train_pool[: max(1, min(int(n_docs), len(train_pool)))]

    fish_sum = {}
    for l in range(start_layer, L):
        blk = model.layers[l]
        for attr in M._ADAPT_LIN_ATTRS_GAU:
            w = getattr(blk, attr).weight
            fish_sum[f"L{l}.{attr}"] = torch.zeros(w.shape[0], dtype=torch.float64, device=device)
        if blk.mlp_dim > 0:
            for attr in M._ADAPT_LIN_ATTRS_SWIGLU:
                w = getattr(blk, attr).weight
                fish_sum[f"L{l}.{attr}"] = torch.zeros(w.shape[0], dtype=torch.float64, device=device)
    fish_sum["lm_head"] = torch.zeros(model.lm_head.weight.shape[0], dtype=torch.float64, device=device)
    n_chunks = torch.zeros(1, dtype=torch.float64, device=device)

    for doc in chosen[rank::world]:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > seq_len:
            lo = hi - seq_len
        ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
        T_w = len(ids_np)
        if T_w <= chunk:
            continue
        ids_1d = torch.from_numpy(ids_np).to(device)
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
        cos = rope_cos.index_select(0, pos)
        sin = rope_sin.index_select(0, pos)
        lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
        sl = (~dk) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk)
        w_np, reset_np = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, profile="all_code")
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

        x_pre, x0, enc_outs, dk_flat, lp_flat, sink_global, sink_loc = model.hidden_prefix(
            ids_1d, cos, sin, dk, cu, max(1, T_w), stop_layer=start_layer, log_pos=lp, sink_local=sl,
        )
        dt = x_pre.dtype
        dk_np = dk_flat.detach().cpu().numpy()
        starts_np = ~dk_np
        starts_np[0] = True
        pos_s = np.flatnonzero(starts_np)
        doc_start_np = pos_s[np.cumsum(starts_np) - 1]

        K_cache = {l: torch.empty((T_w, model.layers[l].KV, model.layers[l].hd), dtype=dt, device=device) for l in range(start_layer, L)}
        V_cache = {l: torch.empty((T_w, model.layers[l].KV, model.layers[l].hd), dtype=dt, device=device) for l in range(start_layer, L)}
        holo_states = {l: None for l in range(start_layer, L)}

        sched = M._precompute_deep_sched(w_np, reset_np, T_w, chunk)
        for (a, b, has_reset, w_sum, _) in sched:
            is_last = b >= T_w
            need_grad = (not is_last) and (not has_reset) and (w_sum > 1e-6)
            with (torch.enable_grad() if need_grad else torch.no_grad()):
                w_leaf = {}
                for l in range(start_layer, L):
                    blk = model.layers[l]
                    for attr in M._ADAPT_LIN_ATTRS_GAU:
                        w = getattr(blk, attr).weight.detach().to(dt)
                        if need_grad:
                            w = w.requires_grad_(True)
                        w_leaf[f"L{l}.{attr}"] = w
                    if blk.mlp_dim > 0:
                        for attr in M._ADAPT_LIN_ATTRS_SWIGLU:
                            w = getattr(blk, attr).weight.detach().to(dt)
                            if need_grad:
                                w = w.requires_grad_(True)
                            w_leaf[f"L{l}.{attr}"] = w
                wh = model.lm_head.weight.detach().to(dt)
                if need_grad:
                    wh = wh.requires_grad_(True)
                w_leaf["lm_head"] = wh

                x_c = x_pre[a:b]
                x0_c = x0[a:b]
                cos_c, sin_c = cos[a:b], sin[a:b]
                dk_c, lp_c = dk_flat[a:b], lp_flat[a:b]
                sg_c, sl_c = sink_global[a:b], sink_loc[a:b]
                chunk_enc = {lp_i: t_p[a:b] for lp_i, t_p in enc_outs.items()}

                for l in range(start_layer, L):
                    blk = model.layers[l]
                    sk_c = chunk_enc.get(L - 1 - l) if blk.use_skip else None
                    sk_mask_c = sg_c if blk.window < 0 else sl_c
                    u_c, v_c, q_c, k_c, holo_states[l] = M.gau_pre_chunk(
                        x_c, x0_c, sk_c,
                        blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
                        w_leaf[f"L{l}.w_u"], w_leaf[f"L{l}.w_v"], w_leaf[f"L{l}.w_q"],
                        w_leaf[f"L{l}.w_k"], w_leaf[f"L{l}.w_ve"],
                        blk.ve_gate, blk.q_norm, blk.k_norm,
                        blk.ss_gain, blk.rec_lin, blk.rec_log,
                        blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                        cos_c, sin_c, dk_c, lp_c, sk_mask_c,
                        blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
                        blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
                        holo_state=holo_states[l],
                    )
                    av_c = M.gau_chunk_attn(q_c, k_c, v_c, K_cache[l], V_cache[l], a, dk_c, doc_start_np, blk.window)
                    x_c = M.gau_post(
                        x_c, u_c, av_c, v_c, blk.diag_beta, w_leaf[f"L{l}.w_o"],
                        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    )
                    if blk.mlp_dim > 0:
                        hm_c = F.rms_norm(x_c.float(), (D,), weight=blk.mlp_layernorm, eps=blk.eps).to(dt)
                        g_c = F.linear(hm_c, w_leaf[f"L{l}.w_gate"])
                        up_c = F.linear(hm_c, w_leaf[f"L{l}.w_up"])
                        act_c = (F.silu(g_c.float()) * up_c.float()).to(dt)
                        o_mlp_c = F.linear(act_c, w_leaf[f"L{l}.w_down"])
                        x_c = x_c + F.rms_norm(o_mlp_c.float(), (D,), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
                    if l < n_enc:
                        chunk_enc[l] = x_c

                if need_grad:
                    h_c = F.rms_norm(x_c.float(), (D,), weight=model.norm, eps=eps).to(dt)
                    logits_c = (h_c @ w_leaf["lm_head"].t()).float()
                    tgt_c = ids_1d[a + 1 : b + 1]
                    w_c = w_tgt[a + 1 : b + 1]
                    loss = (F.cross_entropy(logits_c, tgt_c, reduction="none") * w_c).sum() / (w_sum + 32.0)
                    loss.backward()
                    with torch.no_grad():
                        for k, leaf in w_leaf.items():
                            if leaf.grad is not None:
                                fish_sum[k].add_(leaf.grad.float().square().mean(dim=1).double())
                        n_chunks += 1.0
            del w_leaf

    if use_ddp:
        dist.all_reduce(n_chunks, op=dist.ReduceOp.SUM)
        for k in sorted(fish_sum.keys()):
            dist.all_reduce(fish_sum[k], op=dist.ReduceOp.SUM)
    denom = max(1.0, float(n_chunks.item()))
    out_fish = {k: (v / denom).float().cpu() for k, v in fish_sum.items()}
    out_fish["_meta_chunk"] = float(chunk)
    if rank == 0:
        print(
            f"[trunk_fisher] start_layer={start_layer}..{L-1} docs={len(chosen)} chunks={int(denom)} "
            f"chunk_sz={chunk} keys={len(out_fish)-1} wall={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
    return out_fish


def calibrate_deep_tta_with_pointer(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    trunk_fisher: dict,
    pointer,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """8-GPU paired calibration of `static`, `3TS head`, `last_swiglu` (zero-KV-staleness fast SwiGLU + lm_head),
    and `deep_tta` (`swiglu_only` / `non_stale` / `all`) WITH `SessionPointer` ACTIVE on unseen `cal_eval_docs`.
    """
    t0 = time.perf_counter()
    L = len(model.layers)
    has_mlp = L > 0 and model.layers[-1].mlp_dim > 0
    static_cfg = {
        "name": "static",
        "enabled": False,
        "mode": "head",
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "lr_head": 0.0,
        "lr_trunk": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    s4 = max(0, L - 4)
    s2 = max(0, L - 2)
    candidates = [
        static_cfg,
        {"name": "3ts_head_c512", "enabled": True, "mode": "head", "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.24, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.45, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_head_c256", "enabled": True, "mode": "head", "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_head_c128", "enabled": True, "mode": "head", "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.30, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if has_mlp:
        candidates.extend([
            {"name": "last_swiglu_c256_mid", "enabled": True, "mode": "last_swiglu", "chunk": 256, "lr_trunk": 0.0012, "lr_head": 0.0025, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "all_code"},
            {"name": "last_swiglu_c512_mid", "enabled": True, "mode": "last_swiglu", "chunk": 512, "lr_trunk": 0.0015, "lr_head": 0.0030, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "all_code"},
            {"name": "last_swiglu_c512_hi", "enabled": True, "mode": "last_swiglu", "chunk": 512, "lr_trunk": 0.0025, "lr_head": 0.0040, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "all_code"},
            {"name": "last_swiglu_c512_tc", "enabled": True, "mode": "last_swiglu", "chunk": 512, "lr_trunk": 0.0015, "lr_head": 0.0030, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "tc_focus"},
            {"name": f"deep_top{L-s4}_swiglu_c1024", "enabled": True, "mode": "deep_tta", "start_layer": s4, "mat_subset": "swiglu_only", "chunk": 1024, "lr_trunk": 0.0012, "lr_head": 0.0030, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "all_code"},
        ])
    candidates.extend([
        {"name": f"deep_top{L-s4}_nonstale_c1024", "enabled": True, "mode": "deep_tta", "start_layer": s4, "mat_subset": "non_stale", "chunk": 1024, "lr_trunk": 0.0008, "lr_head": 0.0030, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "all_code"},
        {"name": f"deep_top{L-s4}_all_c1024", "enabled": True, "mode": "deep_tta", "start_layer": s4, "mat_subset": "all", "chunk": 1024, "lr_trunk": 0.0008, "lr_head": 0.0030, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "all_code"},
        {"name": f"deep_top{L-s2}_nonstale_c512", "enabled": True, "mode": "deep_tta", "start_layer": s2, "mat_subset": "non_stale", "chunk": 512, "lr_trunk": 0.0010, "lr_head": 0.0030, "dec_trunk": 0.04, "dec_head": 0.04, "profile": "all_code"},
    ])
    if smoke_mode:
        candidates = [candidates[0], candidates[1]] + ([candidates[3]] if has_mlp else []) + [candidates[-1]]
        for c in candidates:
            if c.get("enabled"):
                c["chunk"] = min(int(c["chunk"]), max(64, seq_len // 4))

    n_cand = len(candidates)
    w_helper = M._M(
        model, ctok, device, seq_len, dyn_cfg=static_cfg,
        head_fisher=head_fisher, trunk_fisher=trunk_fisher, pointer=pointer,
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = max(64, min(int(dyn_chunk), seq_len // 2))

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes_np = np.zeros((n_docs,), dtype=np.float64)
    cand_wall = np.zeros(n_cand, dtype=np.float64)

    need_prefix_layers = sorted(set(
        int(c["start_layer"]) for c in candidates if c.get("enabled") and c.get("mode") == "deep_tta"
    ))
    need_last_mlp = any(c.get("enabled") and c.get("mode") == "last_swiglu" for c in candidates)

    # Flatten all 32K windows across all `cal_eval_docs` and LPT-shard across ranks (eliminates doc-length skew!)
    flat_windows = []
    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        doc_bytes_np[d_idx] = float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        n_w_doc = 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                flat_windows.append((len(win_ids_list), d_idx, sf, win_ids_list, win_mask_np))
                n_w_doc += 1
                if smoke_mode and n_w_doc >= 2:
                    break
            if hi == n_tok:
                break
            prev = hi
            lo += S
    flat_windows.sort(key=lambda x: -x[0])
    if rank == 0:
        print(
            f"[tta_cal] sharding {len(flat_windows)} flattened windows across {world} ranks "
            f"(~{len(flat_windows) / max(1, world):.1f} win/rank)",
            flush=True,
        )

    for _, d_idx, sf, win_ids_list, win_mask_np in flat_windows[rank::world]:
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        T_w = int(ids_1d.shape[0])
        log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        sel_mask = torch.from_numpy(win_mask_np[sf:T_w]).to(device=device, dtype=torch.bool)

        with torch.no_grad():
            h_static = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                log_pos=log_pos_r, sink_local=sink_r,
            )
            pre_mlp_cache = (
                model.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                    log_pos=log_pos_r, sink_local=sink_r, return_pre_last_mlp=True,
                )
                if (need_last_mlp and has_mlp)
                else None
            )
            prefix_cache = {
                sl_i: model.hidden_prefix(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                    stop_layer=sl_i, log_pos=log_pos_r, sink_local=sink_r,
                )
                for sl_i in need_prefix_layers
            }

        role_cache = {}
        for prof in ("default", "all_code", "tc_focus"):
            w_np_p, rst_np_p = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl, profile=prof)
            role_cache[prof] = (w_np_p, rst_np_p, torch.from_numpy(w_np_p).to(device=device, dtype=torch.float32))

        for c_idx, c_cfg in enumerate(candidates):
            tc0 = time.perf_counter()
            cmode = str(c_cfg.get("mode", "head"))
            if not c_cfg.get("enabled", False):
                with torch.no_grad():
                    W_dt = Wh0.to(h_static.dtype)
                    logits = torch.empty((T_w, Wh0.shape[0]), dtype=torch.float32, device=device)
                    for i_c in range(0, T_w, 4096):
                        logits[i_c : i_c + 4096] = (h_static[i_c : i_c + 4096] @ W_dt.t()).float()
            elif cmode == "last_swiglu" and pre_mlp_cache is not None:
                prof = str(c_cfg.get("profile", "all_code"))
                w_np_p, rst_np_p, w_tgt_p = role_cache[prof]
                logits = M.last_swiglu_tta_logits_row(
                    model, ids_1d, cos_r, sin_r, dk_r, cu_r, log_pos_r, sink_r,
                    w_tgt_p, w_np_p, rst_np_p, c_cfg, trunk_fisher=trunk_fisher,
                    precomputed_pre_mlp=pre_mlp_cache,
                )
            elif cmode == "deep_tta":
                prof = str(c_cfg.get("profile", "all_code"))
                w_np_p, rst_np_p, w_tgt_p = role_cache[prof]
                sl_i = int(c_cfg.get("start_layer", s4))
                logits = M.deep_tta_logits_row(
                    model, ids_1d, cos_r, sin_r, dk_r, cu_r, log_pos_r, sink_r,
                    w_tgt_p, w_np_p, rst_np_p, c_cfg, trunk_fisher=trunk_fisher,
                    precomputed_prefix=prefix_cache[sl_i],
                )
            else:
                w_np_p, rst_np_p, w_tgt_p = role_cache["default"]
                with torch.no_grad():
                    logits = M.dyn_logits_from_h_static(
                        Wh0, h_static, ids_1d, w_tgt_p, w_np_p, rst_np_p,
                        head_fisher, c_cfg, bij_lut=w_helper._bij_lut,
                    )
            if pointer is not None:
                with torch.no_grad():
                    w_helper._apply_pointer_row(ids_1d, h_static, logits)
            with torch.no_grad():
                nll_bits = F.cross_entropy(logits[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())
            cand_wall[c_idx] += time.perf_counter() - tc0
        del h_static, pre_mlp_cache, prefix_cache

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
    doc_bytes = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_eff_gain = 0.0
    best_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        # Slight speed-preference penalty (0.0004 BPB) for heavier multi-layer deep_tta vs fast last_swiglu/head
        mode_pen = 0.0004 if str(candidates[c_idx].get("mode", "head")) == "deep_tta" else 0.0
        eff_gain = gain - mode_pen
        if rank == 0:
            print(
                f"[tta_cal] {candidates[c_idx]['name']:28s} bpb={cand_bpb[c_idx]:.5f} "
                f"gain={gain:+.5f} win={wins:.2f} r0_wall={cand_wall[c_idx]:.2f}s",
                flush=True,
            )
        if gain >= 0.00025 and wins >= 0.60 and eff_gain > best_eff_gain:
            best_idx = c_idx
            best_eff_gain = eff_gain
            best_gain = gain
            best_win_rate = wins

    cau_smoke = 0.0
    if smoke_mode:
        cau_smoke = max(
            verify_dyn_causality(model, ctok, device, seq_len, cs, head_fisher, trunk_fisher, pointer)
            for cs in candidates[1:]
        )

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "lr_trunk"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * shrink, 6)
        cau_diff = max(
            cau_smoke,
            verify_dyn_causality(model, ctok, device, seq_len, chosen, head_fisher, trunk_fisher, pointer),
        )
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            chosen = static_cfg
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = static_cfg
        cau_diff = cau_smoke
        status = "kept_static"

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "base_bpb": round(base_bpb, 6),
        "best_cand_idx": int(best_idx),
        "best_cand_name": str(candidates[best_idx].get("name", best_idx)),
        "best_gain_bpb": round(best_gain, 6),
        "best_win_rate": round(best_win_rate, 3),
        "cand_scores": {str(c.get("name", i)): round(cand_bpb[i], 6) for i, c in enumerate(candidates)},
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


@torch.no_grad()
def calibrate_ensemble_mix(
    models: list, ctok: M.CopyTikTok, holdout_texts: list, seq_len: int,
    device: torch.device, rank: int, world: int, use_ddp: bool, smoke_mode: bool = False,
):
    """Fits optimal probability-space ensemble weights `ens_w` and shared temperature `tau`
    strictly on unseen-repo `cal_eval_docs`, load-balanced at the flattened 32K-window level.
    """
    K = len(models)
    if K <= 1 or len(holdout_texts) == 0:
        return [1.0] * K, [1.0] * K, 0.0, {"status": "single_model"}
    t0 = time.perf_counter()
    w_helper = M._M(models[0], ctok, device, seq_len, dyn_cfg={"enabled": False})
    ropes = [M.rope_tables(seq_len, int(m.c["rope_dim"]), float(m.c["rope_theta"]), device) for m in models]
    eos_id = int(models[0].c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)

    windows = []
    tot_bytes = 0.0
    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        ids_list = w_helper.tokenize(text)
        if len(ids_list) < 16:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        tot_bytes += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, n_tok, n_w_doc = 0, 0, len(ids_list), 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_m = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_m[sf:].any()):
                windows.append((len(win_ids), d_idx, sf, win_ids, win_m))
                n_w_doc += 1
                if smoke_mode and n_w_doc >= 2:
                    break
            if hi == n_tok:
                break
            prev = hi
            lo += S
    windows.sort(key=lambda x: -x[0])
    if tot_bytes <= 0 or len(windows) == 0:
        return [1.0 / K] * K, [1.0] * K, 0.0, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    # General K-member simplex grid (step 0.05) x 5 shared temperatures x 5 hybrid MoE+PoE beta_geo weights
    tau_grid = [0.94, 0.98, 1.00, 1.02, 1.06]
    beta_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    w_tuples = []
    # First K entries are pure singletons at (tau=1.0, beta_geo=0.0)
    for k in range(K):
        w_vec = [0.0] * K
        w_vec[k] = 1.0
        w_tuples.append(tuple(w_vec))
    # Simplex grid over K members with step 0.05
    if K == 2:
        grid_ws = [(round(i * 0.05, 4), round(1.0 - i * 0.05, 4)) for i in range(1, 20)]
    elif K == 3:
        grid_ws = []
        for i in range(0, 21):
            for j in range(0, 21 - i):
                r = 20 - i - j
                if max(i, j, r) < 20:
                    grid_ws.append((round(i * 0.05, 4), round(j * 0.05, 4), round(r * 0.05, 4)))
    else:
        grid_ws = [tuple([1.0 / K] * K)]
    wt_pairs = [(w, tau) for tau in tau_grid for w in grid_ws]
    combos = [(w, 1.0, 0.0) for w in w_tuples] + [
        (w, tau, bg) for (w, tau) in wt_pairs for bg in beta_grid
    ]
    n_c = len(combos)
    bits_loc = torch.zeros(n_c, dtype=torch.float64, device=device)

    for _, _, sf, win_ids, win_m in windows[rank::world]:
        ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        ids_1d = ids_2d.reshape(-1)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        sel = torch.from_numpy(win_m[sf : len(win_ids)]).to(device=device, dtype=torch.bool)
        t_sel = ids_1d[sf : len(win_ids)][sel]
        if t_sel.numel() == 0:
            continue

        logits_sel = []
        for mk, rk in zip(models, ropes):
            hk = mk.hidden(
                ids_1d, rk[0].index_select(0, pos_r), rk[1].index_select(0, pos_r),
                dk_r, cu_r, max(1, len(win_ids)), log_pos=lp_r, sink_local=sl_r,
            )
            h_sel = hk[sf - 1 : len(win_ids) - 1][sel]
            Wk = mk.lm_head.weight.to(hk.dtype)
            logits_sel.append((h_sel @ Wk.t()).float())

        # Cache per-tau target log-probs [K, N_sel] for all K members
        lp_cache = {}
        for tau in tau_grid:
            lp_cache[tau] = torch.stack(
                [F.log_softmax(lk / tau, dim=-1).gather(1, t_sel[:, None])[:, 0] for lk in logits_sel],
                dim=0,
            )

        # Singletons (indices 0..K-1)
        lp_tau1 = lp_cache[1.0]
        for k_i in range(K):
            bits_loc[k_i] += float(((-lp_tau1[k_i]).double().sum() / ln2).item())

        # Convex mixtures across (w, tau) x beta_geo, chunked over N_sel to cap peak HBM
        n_sel = int(t_sel.numel())
        base_ci = K
        for tau in tau_grid:
            lp_k = lp_cache[tau]
            full_lps_tau = [F.log_softmax(lk / tau, dim=-1) for lk in logits_sel]
            for w_vec in grid_ws:
                lp_arith = None
                lp_geo_num = None
                for k_i, wk in enumerate(w_vec):
                    if wk <= 1e-9:
                        continue
                    term = lp_k[k_i] + math.log(wk)
                    lp_arith = term if lp_arith is None else torch.logaddexp(lp_arith, term)
                    g_term = lp_k[k_i] * wk
                    lp_geo_num = g_term if lp_geo_num is None else (lp_geo_num + g_term)
                lse_parts = []
                for c0 in range(0, n_sel, 512):
                    c1 = min(n_sel, c0 + 512)
                    g_blk = None
                    for k_i, wk in enumerate(w_vec):
                        if wk <= 1e-9:
                            continue
                        b_k = full_lps_tau[k_i][c0:c1] * wk
                        g_blk = b_k if g_blk is None else g_blk.add_(b_k)
                    lse_parts.append(torch.logsumexp(g_blk, dim=-1))
                lp_geo = lp_geo_num - torch.cat(lse_parts, dim=0)
                for bg in beta_grid:
                    if bg <= 1e-6:
                        lp_hyb = lp_arith
                    elif bg >= 1.0 - 1e-6:
                        lp_hyb = lp_geo
                    else:
                        lp_hyb = torch.logaddexp(
                            lp_arith + math.log(1.0 - bg), lp_geo + math.log(bg)
                        )
                    bits_loc[base_ci] += float(((-lp_hyb).double().sum() / ln2).item())
                    base_ci += 1
            del full_lps_tau

    if use_ddp:
        dist.all_reduce(bits_loc, op=dist.ReduceOp.SUM)
    bpbs = (bits_loc / max(1.0, tot_bytes)).cpu().tolist()
    bpb_members = [round(bpbs[k], 6) for k in range(K)]
    best_i = int(np.argmin(bpbs))
    best_w, best_tau, best_bg = combos[best_i]
    # Strict improvement gate for beta_geo > 0 vs pure probability-space mixture (beta_geo = 0)
    if best_bg > 0.0:
        best_bg0_i = min(
            (ci for ci, c in enumerate(combos) if c[2] == 0.0),
            key=lambda ci: bpbs[ci],
        )
        if bpbs[best_i] >= bpbs[best_bg0_i] - 1e-5:
            best_i = best_bg0_i
            best_w, best_tau, best_bg = combos[best_i]
    ens_w = [float(x) for x in best_w]
    ens_tau = [float(best_tau)] * K
    ens_beta_geo = float(best_bg)
    best_single = min(bpbs[:K])
    info = {
        "bpb_members": bpb_members,
        "bpb_ens": round(bpbs[best_i], 6),
        "ens_gain_vs_best": round(best_single - bpbs[best_i], 6),
        "ens_w": ens_w,
        "ens_tau": ens_tau,
        "ens_beta_geo": ens_beta_geo,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(
            f"[ens_mix K={K}] members={bpb_members} -> ens={bpbs[best_i]:.5f} "
            f"(gain={best_single - bpbs[best_i]:+.5f}, w={ens_w}, tau={best_tau:.2f}, beta_geo={ens_beta_geo:.2f}) in {info['cal_s']}s",
            flush=True,
        )
    return ens_w, ens_tau, ens_beta_geo, info


@torch.no_grad()
def verify_ens_causality(
    models: list, ctok: M.CopyTikTok, device: torch.device, seq_len: int,
    dyn_cfg: dict, head_fishers: list, trunk_fishers: list,
    ens_w: list, ens_tau: list, pointer, sample_ids: list | None = None,
    rc_bonus=None, dual_depth: bool = False, temp_cfg=None, beta_geo: float = 0.0,
) -> float:
    members = [
        M._M(mk, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=hfk, trunk_fisher=tfk, pointer=None)
        for mk, hfk, tfk in zip(models, head_fishers, trunk_fishers)
    ]
    w_ens = M._EnsembleM(
        members, ctok, device, seq_len, ens_w=ens_w, ens_tau=ens_tau,
        pointer=pointer, rc_bonus=rc_bonus, dual_depth=dual_depth, temp_cfg=temp_cfg, beta_geo=beta_geo,
    )
    c_sz = max(32, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(seq_len, max(512, c_sz * 3 + 37))
    V = int(models[0].c["vocab"])
    g = torch.Generator().manual_seed(2026)
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    tc_enter = ctok.token_to_id("<tool_call>")
    if tc_enter is not None and T_chk > 64:
        x[0, T_chk // 4] = int(tc_enter)
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_ens.logits(x)[:, :cut]
    ly = w_ens.logits(y)[:, :cut]
    diff = float((lx - ly).abs().max().item())
    # Also test mid-chunk future <eos> injection (guards against reset-dependent BF16/grad-mode drift!)
    if cut + 4 < T_chk:
        y_eos = y.clone()
        y_eos[0, cut + 3] = int(models[0].c["eos_id"])
        ly_eos = w_ens.logits(y_eos)[:, :cut]
        diff = max(diff, float((lx - ly_eos).abs().max().item()))
    if cut > c_sz and c_sz > 32:
        short_cut = c_sz // 2 + 7
        ls = w_ens.logits(x[:, :short_cut])
        diff = max(diff, float((lx[:, :short_cut] - ls).abs().max().item()))
    # Also test causality on a real unseen holdout doc slice (high-magnitude trained logits,
    # guards against Hopper BF16 rounding cliffs per sr-34 #5b6ef1a).
    if sample_ids is not None and len(sample_ids) >= max(256, c_sz + 32):
        T_real = min(seq_len, 2048, len(sample_ids))
        xr = torch.tensor([sample_ids[:T_real]], dtype=torch.long)
        yr = xr.clone()
        rcut = T_real // 2 + 17
        yr[:, rcut:] = torch.randint(0, max(2, V - 8), (1, T_real - rcut), generator=g, dtype=torch.long)
        lrx = w_ens.logits(xr)[:, :rcut]
        lry = w_ens.logits(yr)[:, :rcut]
        diff = max(diff, float((lrx - lry).abs().max().item()))
    return diff


def calibrate_ensemble_tta_with_pointer(
    models: list, ctok: M.CopyTikTok, head_fishers: list, trunk_fishers: list,
    ens_w: list, ens_tau: list, pointer, holdout_texts: list,
    seq_len: int, dyn_chunk: int, device: torch.device,
    rank: int, world: int, use_ddp: bool, smoke_mode: bool = False,
):
    """Window-level LPT-sharded causal TTA calibration jointly across ALL ensemble members
    WITH the joint 5-view `SessionPointer` active on unseen-repo `cal_eval_docs`.
    """
    t0 = time.perf_counter()
    K = len(models)
    static_cfg = {
        "name": "static", "enabled": False, "mode": "head", "head_mode": "sph_multits",
        "chunk": int(dyn_chunk), "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0,
        "lr_head": 0.0, "lr_trunk": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout", "cal_s": 0.0}

    has_mlp = all(m.layers[-1].mlp_dim > 0 for m in models)
    c_hd = int(dyn_chunk)
    candidates = [
        static_cfg,
        # Clean 2-timescale spherical head TTA (no ultra / no conjugate; includes xlow arm for sub-0.11 ensembles)
        {
            "name": "2ts_head_c512_xlow", "enabled": True, "mode": "head", "head_mode": "sph_multits",
            "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.14, "eta_slow": 0.05,
            "dec_ultra": 0.28, "dec_fast": 0.10, "dec_slow": 0.010,
            "max_rel_tan": 0.22, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0,
        },
        {
            "name": "2ts_head_c512_low", "enabled": True, "mode": "head", "head_mode": "sph_multits",
            "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.22, "eta_slow": 0.08,
            "dec_ultra": 0.28, "dec_fast": 0.09, "dec_slow": 0.008,
            "max_rel_tan": 0.26, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0,
        },
        {
            "name": "2ts_head_c512_mid", "enabled": True, "mode": "head", "head_mode": "sph_multits",
            "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.12,
            "dec_ultra": 0.28, "dec_fast": 0.085, "dec_slow": 0.006,
            "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0,
        },
        {
            "name": "2ts_head_c256_low", "enabled": True, "mode": "head", "head_mode": "sph_multits",
            "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.24, "eta_slow": 0.08,
            "dec_ultra": 0.28, "dec_fast": 0.09, "dec_slow": 0.008,
            "max_rel_tan": 0.26, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0,
        },
        # 3-timescale spherical head TTA (includes xlow arm for sub-0.11 ensembles)
        {
            "name": "3ts_head_c512_xlow", "enabled": True, "mode": "head", "head_mode": "sph_multits",
            "chunk": 512, "eta_ultra": 0.10, "eta_fast": 0.15, "eta_slow": 0.06,
            "dec_ultra": 0.45, "dec_fast": 0.14, "dec_slow": 0.012,
            "max_rel_tan": 0.24, "gamma_conj": 0.05, "gamma_neg": 1.0, "r0_pow": 1.0,
        },
        {
            "name": "3ts_head_c512_low", "enabled": True, "mode": "head", "head_mode": "sph_multits",
            "chunk": 512, "eta_ultra": 0.16, "eta_fast": 0.24, "eta_slow": 0.09,
            "dec_ultra": 0.45, "dec_fast": 0.14, "dec_slow": 0.012,
            "max_rel_tan": 0.28, "gamma_conj": 0.08, "gamma_neg": 1.0, "r0_pow": 1.0,
        },
        {
            "name": "3ts_head_c512_mid", "enabled": True, "mode": "head", "head_mode": "sph_multits",
            "chunk": 512, "eta_ultra": 0.24, "eta_fast": 0.34, "eta_slow": 0.14,
            "dec_ultra": 0.45, "dec_fast": 0.14, "dec_slow": 0.012,
            "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0,
        },
    ]
    if has_mlp:
        candidates.extend([
            {
                "name": "last_swiglu_c512_xlow", "enabled": True, "mode": "last_swiglu", "profile": "all_code",
                "chunk": 512, "lr_trunk": 0.00028, "lr_head": 0.0014, "dec_trunk": 0.04, "dec_head": 0.04,
                "alpha_loc": 0.25, "beta_acc": 0.85, "damp_trunk": 0.25, "damp_head": 0.50,
                "max_rel_trunk": 0.04, "max_rel_head": 0.08, "denom_floor": 32.0,
            },
            {
                "name": "last_swiglu_c512_low", "enabled": True, "mode": "last_swiglu", "profile": "all_code",
                "chunk": 512, "lr_trunk": 0.0005, "lr_head": 0.0022, "dec_trunk": 0.04, "dec_head": 0.04,
                "alpha_loc": 0.25, "beta_acc": 0.85, "damp_trunk": 0.25, "damp_head": 0.50,
                "max_rel_trunk": 0.05, "max_rel_head": 0.10, "denom_floor": 32.0,
            },
            {
                "name": "last_swiglu_c512_mid", "enabled": True, "mode": "last_swiglu", "profile": "all_code",
                "chunk": 512, "lr_trunk": 0.0010, "lr_head": 0.0036, "dec_trunk": 0.04, "dec_head": 0.04,
                "alpha_loc": 0.25, "beta_acc": 0.85, "damp_trunk": 0.25, "damp_head": 0.50,
                "max_rel_trunk": 0.06, "max_rel_head": 0.12, "denom_floor": 32.0,
            },
            {
                "name": "last_swiglu_c256_low", "enabled": True, "mode": "last_swiglu", "profile": "all_code",
                "chunk": 256, "lr_trunk": 0.00045, "lr_head": 0.0018, "dec_trunk": 0.03, "dec_head": 0.03,
                "alpha_loc": 0.25, "beta_acc": 0.85, "damp_trunk": 0.25, "damp_head": 0.50,
                "max_rel_trunk": 0.05, "max_rel_head": 0.10, "denom_floor": 24.0,
            },
        ])
    if smoke_mode:
        sw_cands = [c for c in candidates if c.get("mode") == "last_swiglu"]
        candidates = [candidates[0], candidates[1]] + (sw_cands[:1] if sw_cands else [])
        for c in candidates:
            if c.get("enabled"):
                c["chunk"] = min(int(c["chunk"]), max(64, seq_len // 4))

    n_cand = len(candidates)
    members_h = [
        M._M(mk, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=hfk, trunk_fisher=tfk, pointer=None)
        for mk, hfk, tfk in zip(models, head_fishers, trunk_fishers)
    ]
    ens_helper = M._EnsembleM(members_h, ctok, device, seq_len, ens_w=ens_w, ens_tau=ens_tau, pointer=pointer)
    ropes = [M.rope_tables(seq_len, int(m.c["rope_dim"]), float(m.c["rope_theta"]), device) for m in models]
    eos_id = int(models[0].c["eos_id"])
    eot_id_h = int(members_h[0].eot_id)
    ln2 = math.log(2.0)
    min_doc_toks = 32 if smoke_mode else max(256, int(dyn_chunk) * 2)

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes_np = np.zeros((n_docs,), dtype=np.float64)
    cand_wall = np.zeros(n_cand, dtype=np.float64)
    need_last_mlp = any(c.get("enabled") and c.get("mode") == "last_swiglu" for c in candidates)

    flat_windows = []
    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        ids_list = members_h[0].tokenize(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = members_h[0].token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        doc_bytes_np[d_idx] = float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, n_tok, n_w_doc = 0, 0, len(ids_list), 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_m = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_m[sf:].any()):
                flat_windows.append((len(win_ids), d_idx, sf, win_ids, win_m))
                n_w_doc += 1
                if smoke_mode and n_w_doc >= 2:
                    break
            if hi == n_tok:
                break
            prev = hi
            lo += S
    flat_windows.sort(key=lambda x: -x[0])
    if rank == 0:
        print(
            f"[ens_tta_cal] sharding {len(flat_windows)} flattened windows across {world} ranks "
            f"(~{len(flat_windows)/max(1,world):.1f} win/rank, K={K})",
            flush=True,
        )

    Wh0s = [mk.lm_head.weight.detach().float() for mk in models]
    for _, d_idx, sf, win_ids, win_m in flat_windows[rank::world]:
        ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        ids_1d = ids_2d.reshape(-1)
        T_w = int(ids_1d.shape[0])
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        sel_mask = torch.from_numpy(win_m[sf:T_w]).to(device=device, dtype=torch.bool)

        with torch.no_grad():
            h_statics = []
            pre_mlp_caches = []
            for mk, rk in zip(models, ropes):
                cos_r = rk[0].index_select(0, pos_r)
                sin_r = rk[1].index_select(0, pos_r)
                h_statics.append(mk.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w), log_pos=lp_r, sink_local=sl_r))
                pre_mlp_caches.append(
                    mk.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w), log_pos=lp_r, sink_local=sl_r, return_pre_last_mlp=True)
                    if (need_last_mlp and has_mlp) else None
                )
            h_cat = h_statics[0] if K == 1 else torch.cat(h_statics, dim=-1)

        role_cache = {}
        for prof in ("default", "all_code"):
            w_np_p, rst_np_p = M.compute_causal_role_and_reset(win_ids, members_h[0]._role_tbl, profile=prof)
            role_cache[prof] = (w_np_p, rst_np_p, torch.from_numpy(w_np_p).to(device=device, dtype=torch.float32))

        for c_idx, c_cfg in enumerate(candidates):
            tc0 = time.perf_counter()
            cmode = str(c_cfg.get("mode", "head"))
            log_p_ens = None
            for k in range(K):
                wk = float(ens_w[k])
                if wk <= 1e-9:
                    continue
                tk = float(ens_tau[k])
                if not c_cfg.get("enabled", False):
                    with torch.no_grad():
                        W_dt = Wh0s[k].to(h_statics[k].dtype)
                        lk = torch.empty((T_w, Wh0s[k].shape[0]), dtype=torch.float32, device=device)
                        for i_c in range(0, T_w, 4096):
                            lk[i_c : i_c + 4096] = (h_statics[k][i_c : i_c + 4096] @ W_dt.t()).float()
                elif cmode == "last_swiglu" and pre_mlp_caches[k] is not None:
                    w_np_p, rst_np_p, w_tgt_p = role_cache[str(c_cfg.get("profile", "all_code"))]
                    cos_r = ropes[k][0].index_select(0, pos_r)
                    sin_r = ropes[k][1].index_select(0, pos_r)
                    lk = M.last_swiglu_tta_logits_row(
                        models[k], ids_1d, cos_r, sin_r, dk_r, cu_r, lp_r, sl_r,
                        w_tgt_p, w_np_p, rst_np_p, c_cfg, trunk_fisher=trunk_fishers[k],
                        precomputed_pre_mlp=pre_mlp_caches[k],
                    )
                else:
                    w_np_p, rst_np_p, w_tgt_p = role_cache["default"]
                    with torch.no_grad():
                        lk = M.dyn_logits_from_h_static(
                            Wh0s[k], h_statics[k], ids_1d, w_tgt_p, w_np_p, rst_np_p,
                            head_fishers[k], c_cfg, bij_lut=members_h[k]._bij_lut,
                        )
                with torch.no_grad():
                    if abs(tk - 1.0) > 1e-4:
                        lk = lk / tk
                    lpk = F.log_softmax(lk, dim=-1) + math.log(wk)
                    log_p_ens = lpk if log_p_ens is None else torch.logaddexp(log_p_ens, lpk)
                    del lk, lpk
            if pointer is not None:
                with torch.no_grad():
                    ens_helper._apply_pointer_row(ids_1d, h_cat, log_p_ens)
            with torch.no_grad():
                nll_bits = F.cross_entropy(log_p_ens[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())
            cand_wall[c_idx] += time.perf_counter() - tc0
        del h_statics, pre_mlp_caches, h_cat

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
    doc_bytes = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)
    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx, best_gain, best_win_rate = 0, 0.0, 0.0
    ranked_wins = []
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if rank == 0:
            print(
                f"[ens_tta_cal] {candidates[c_idx]['name']:26s} bpb={cand_bpb[c_idx]:.5f} "
                f"gain={gain:+.5f} win={wins:.2f} r0_wall={cand_wall[c_idx]:.2f}s",
                flush=True,
            )
        if gain >= 0.00025 and wins >= 0.60:
            ranked_wins.append((gain, wins, c_idx))
            if gain > best_gain:
                best_idx, best_gain, best_win_rate = c_idx, gain, wins
    ranked_wins.sort(key=lambda t_x: -t_x[0])

    sample_real_ids = flat_windows[0][3] if flat_windows else None
    cau_smoke = 0.0
    if smoke_mode:
        cau_smoke = max(
            verify_ens_causality(
                models, ctok, device, seq_len, cs, head_fishers, trunk_fishers, ens_w, ens_tau, pointer,
                sample_ids=sample_real_ids,
            )
            for cs in candidates[1:]
        )

    if ranked_wins:
        chosen = static_cfg
        cau_diff = cau_smoke
        status = "rejected_causality_all"
        for gain_c, wins_c, idx_c in ranked_wins:
            cand_try = dict(candidates[idx_c])
            shrink = 0.94
            for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "lr_trunk"):
                if k_lr in cand_try and float(cand_try[k_lr]) > 0.0:
                    cand_try[k_lr] = round(float(cand_try[k_lr]) * shrink, 6)
            cd_try = max(
                cau_smoke,
                verify_ens_causality(
                    models, ctok, device, seq_len, cand_try, head_fishers, trunk_fishers, ens_w, ens_tau, pointer,
                    sample_ids=sample_real_ids,
                ),
            )
            cau_diff = cd_try
            if math.isfinite(cd_try) and cd_try <= 1e-4:
                chosen = cand_try
                best_idx, best_gain, best_win_rate = idx_c, gain_c, wins_c
                status = f"enabled:{chosen.get('name', idx_c)}"
                break
    else:
        chosen = static_cfg
        cau_diff = cau_smoke
        status = "kept_static"

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "base_bpb": round(base_bpb, 6),
        "best_cand_idx": int(best_idx),
        "best_cand_name": str(candidates[best_idx].get("name", best_idx)),
        "best_gain_bpb": round(best_gain, 6),
        "best_win_rate": round(best_win_rate, 3),
        "cand_scores": {str(c.get("name", i)): round(cand_bpb[i], 6) for i, c in enumerate(candidates)},
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


def fit_ensemble_rendercopy(
    models: list, ctok: M.CopyTikTok, head_fishers: list, trunk_fishers: list,
    ens_w: list, ens_tau: list, pointer, dyn_cfg: dict,
    fit_texts: list, val_texts: list,
    seq_len: int, device: torch.device, rank: int, world: int, use_ddp: bool,
    out_dir: str, save_name: str = "rendercopy_ens.pt", smoke_mode: bool = False,
    dual_depth: bool = False,
):
    """Fits `<eos>`-safe `rendercopy.Bonus` (577 params) strictly on unseen-repo `fit_texts`
    ON TOP OF the final `(Ensemble + TTA + Post-TTA Dual-Depth SessionPointer)` log-probs,
    and gates it 100% out-of-sample on disjoint unseen-repo `val_texts` (`val_gain_bpb >= 1e-4` & `causal <= 1e-4`).
    """
    import rendercopy as R
    t0 = time.perf_counter()
    if not fit_texts or not val_texts:
        return None, {"status": "no_docs", "wall_s": 0.0}

    members = [
        M._M(mk, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=hfk, trunk_fisher=tfk, pointer=None)
        for mk, hfk, tfk in zip(models, head_fishers, trunk_fishers)
    ]
    w_ens = M._EnsembleM(
        members, ctok, device, seq_len, ens_w=ens_w, ens_tau=ens_tau,
        pointer=pointer, rc_bonus=None, dual_depth=dual_depth,
    )
    eos_id = int(models[0].c["eos_id"])
    S = max(1, seq_len // 2)
    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    sample_real_ids = None

    with torch.no_grad():
        for part, texts in ((0, fit_texts), (1, val_texts)):
            for d in range(rank, len(texts), world):
                txt = texts[d]
                if not txt:
                    continue
                ids = ctok.encode(txt)
                if len(ids) < 32:
                    continue
                if sample_real_ids is None and part == 1:
                    sample_real_ids = ids
                asst_sp = assistant_spans(txt)
                tc_sp = tool_call_spans(txt, asst_sp)
                a_sp = tool_args_spans(txt, tc_sp)
                ab = span_bytes(txt, a_sp)
                if ab <= 0:
                    continue
                offs_l = ctok.token_offsets(txt)
                if not offs_l:
                    continue
                mask = model_output_mask(txt, np.asarray(offs_l, dtype=np.int64), a_sp)
                totals[part, 1] += float(ab)
                prev = 0
                n_w = 0
                for lo in range(0, len(ids), S):
                    hi = min(lo + seq_len, len(ids))
                    y = ids[lo:hi]
                    idx = np.nonzero(mask[lo + 1:hi])[0]
                    idx = idx[idx + lo + 1 >= prev]
                    prev = hi
                    if len(idx) > 0:
                        y_t = torch.as_tensor(y, device=device, dtype=torch.long)
                        logits = w_ens.logits(y_t[None])[0]
                        p, c, f = R.candidates(y, ctok, eos_id=eos_id)
                        if len(p) > 0:
                            sel = np.isin(p, idx)
                            p, c, f = p[sel], c[sel], f[sel]
                        for i in range(0, len(idx), 256):
                            z = torch.as_tensor(idx[i:i + 256], device=device)
                            lg = logits.index_select(0, z)
                            totals[part, 0] += F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
                        for i in range(0, len(p), 512):
                            z = torch.as_tensor(p[i:i + 512], device=device)
                            ck = torch.as_tensor(c[i:i + 512], device=device)
                            fk = torch.as_tensor(f[i:i + 512], device=device)
                            lg = logits.index_select(0, z)
                            g, lse, _ = R.enrich(lg, ck, fk)
                            tgt = y_t[z + 1, None]
                            ll = lg.gather(1, tgt) - lse
                            hit = (ck == tgt) & (fk[:, :, 0] != 0)
                            samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
                        del logits
                        n_w += 1
                        if smoke_mode and n_w >= 2:
                            break
                    if hi == len(ids):
                        break

    def _flat(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local = (_flat(samples[0]), _flat(samples[1]), totals)
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    rc_sd = None
    info = {"status": "no_candidates", "wall_s": round(time.perf_counter() - t0, 2)}
    if rank == 0:
        tr = _flat([s[0] for s in allparts if s[0] is not None])
        va = _flat([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if tr is not None and va is not None and len(tr[0]) >= 32 and raw[1, 1] > 0:
            data = tuple(v.to(device) for v in tr)
            valid = tuple(v.to(device) for v in va)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=1e-3)
            n_steps = 20 if smoke_mode else 450
            bsz = min(512, len(data[0]))

            def _cost(feat, ll, hit):
                b = net(feat)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            with torch.enable_grad():
                for _ in range(n_steps):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = _cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                gain_nats = -sum(
                    _cost(*(v[i:i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            base_bpb = float(raw[1, 0]) / float(raw[1, 1]) / math.log(2.0)
            gain_bpb = float(gain_nats) / float(raw[1, 1]) / math.log(2.0)
            cau_diff = verify_ens_causality(
                models, ctok, device, seq_len, dyn_cfg, head_fishers, trunk_fishers,
                ens_w, ens_tau, pointer, sample_ids=sample_real_ids, rc_bonus=net,
                dual_depth=dual_depth,
            )
            keep = (gain_bpb >= 0.0001) and math.isfinite(cau_diff) and (cau_diff <= 1e-4)
            info = {
                "status": ("enabled" if keep else "rejected"),
                "fit_docs": len(fit_texts),
                "val_docs": len(val_texts),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "val_base_bpb": round(base_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "causal_max_diff": float(cau_diff),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            print(f"[rendercopy_ens] {info}", flush=True)
            if keep:
                rc_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                os.makedirs(out_dir, exist_ok=True)
                torch.save(rc_sd, os.path.join(out_dir, save_name))
        else:
            info = {
                "status": "insufficient_data",
                "fit_docs": len(fit_texts),
                "val_docs": len(val_texts),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            print(f"[rendercopy_ens] {info}", flush=True)

    if use_ddp:
        pkg = [rc_sd, info]
        dist.broadcast_object_list(pkg, src=0)
        rc_sd, info = pkg
    rc_bonus = None
    if rc_sd is not None:
        rc_bonus = R.Bonus().to(device)
        rc_bonus.load_state_dict({k: v.to(device) for k, v in rc_sd.items()})
        rc_bonus.eval()
    return rc_bonus, info


@torch.no_grad()
def calibrate_post_stack_temp(
    models: list, ctok: M.CopyTikTok, head_fishers: list, trunk_fishers: list,
    ens_w: list, ens_tau: list, pointer, rc_bonus, dyn_cfg: dict,
    val_texts: list, seq_len: int, device: torch.device,
    rank: int, world: int, use_ddp: bool, smoke_mode: bool = False,
    dual_depth: bool = False,
):
    """Stage 4: Strictly-causal `<eos>`-isolated post-stack temperature & Bayesian fixed-share
    confidence calibration on top of `(Ensemble + TTA + Dual-Depth Pointer + RenderCopy+User+t2)`.
    Evaluates a fixed zero-free-parameter candidate bank on unseen-repo `cal_eval_docs` with zero
    `[T, V]` tensor cloning and accepts ONLY if `gain >= 1e-4` BPB, `win_rate >= 0.60`, and
    `verify_ens_causality <= 1e-4`.
    """
    from pointer import call_positions
    t0 = time.perf_counter()
    identity_cfg = {"name": "identity", "mode": "none"}
    if not val_texts:
        return identity_cfg, {"status": "no_docs", "cal_s": 0.0}

    candidates = [
        identity_cfg,
        {"name": "fixed_094", "mode": "fixed", "beta": 0.94},
        {"name": "fixed_097", "mode": "fixed", "beta": 0.97},
        {"name": "fixed_103", "mode": "fixed", "beta": 1.03},
        {"name": "fixed_106", "mode": "fixed", "beta": 1.06},
        {
            "name": "bayes_narrow", "mode": "bayes_fs",
            "betas": [0.92, 1.00, 1.08], "prior": [0.20, 0.60, 0.20], "alpha_fs": 0.015,
        },
        {
            "name": "bayes_wide", "mode": "bayes_fs",
            "betas": [0.86, 1.00, 1.14], "prior": [0.20, 0.60, 0.20], "alpha_fs": 0.015,
        },
    ]
    unique_betas = sorted({
        1.0,
        *[float(c["beta"]) for c in candidates if c["mode"] == "fixed"],
        *[float(b) for c in candidates if c["mode"] == "bayes_fs" for b in c["betas"]],
    })
    beta_to_idx = {b: i for i, b in enumerate(unique_betas)}

    members = [
        M._M(mk, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=hfk, trunk_fisher=tfk, pointer=None)
        for mk, hfk, tfk in zip(models, head_fishers, trunk_fishers)
    ]
    w_ens = M._EnsembleM(
        members, ctok, device, seq_len, ens_w=ens_w, ens_tau=ens_tau,
        pointer=pointer, rc_bonus=rc_bonus, dual_depth=dual_depth, temp_cfg=None,
    )
    eos_id = int(models[0].c["eos_id"])
    en_id = members[0]._tc_enter
    ex_id = members[0]._tc_leave
    et_id = members[0].eot_id
    S = max(1, seq_len // 2)
    ln2 = math.log(2.0)

    n_docs = len(val_texts)
    n_cand = len(candidates)
    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes_np = np.zeros(n_docs, dtype=np.float64)
    sample_real_ids = None

    for d_idx in range(n_docs):
        txt = val_texts[d_idx]
        if not txt:
            continue
        asst_sp = assistant_spans(txt)
        tc_sp = tool_call_spans(txt, asst_sp)
        a_sp = tool_args_spans(txt, tc_sp)
        ab = span_bytes(txt, a_sp)
        if ab <= 0:
            continue
        doc_bytes_np[d_idx] = float(ab)
        if d_idx % world != rank:
            continue
        ids = ctok.encode(txt)
        if len(ids) < 32:
            continue
        if sample_real_ids is None:
            sample_real_ids = ids
        offs_l = ctok.token_offsets(txt)
        if not offs_l:
            continue
        mask = model_output_mask(txt, np.asarray(offs_l, dtype=np.int64), a_sp)
        prev = 0
        n_w = 0
        for lo in range(0, len(ids), S):
            hi = min(lo + seq_len, len(ids))
            y = ids[lo:hi]
            idx = np.nonzero(mask[lo + 1 : hi])[0]
            idx = idx[idx + lo + 1 >= prev]
            prev = hi
            if len(idx) > 0:
                T_w = len(y)
                y_t = torch.as_tensor(y, device=device, dtype=torch.long)
                logits = w_ens.logits(y_t[None])[0]
                pos = call_positions(y_t, en_id, ex_id, et_id, eos_id=eos_id)
                pos_np = pos.cpu().numpy()
                Q = int(pos.numel())

                # Exact base NLL for any scored arg token NOT in `<tool_call>` positions (unchanged by temp_cfg)
                tc_set = set(pos_np.tolist())
                non_tc = np.asarray([int(p_i) for p_i in idx if int(p_i) not in tc_set], dtype=np.int64)
                base_non_tc_bits = 0.0
                if len(non_tc) > 0:
                    z_nt = torch.as_tensor(non_tc, device=device, dtype=torch.long)
                    lg_nt = logits.index_select(0, z_nt).float()
                    base_non_tc_bits = float(
                        F.cross_entropy(lg_nt, y_t.index_select(0, z_nt + 1), reduction="sum").item() / ln2
                    )
                for c_i in range(n_cand):
                    doc_bits[c_i, d_idx] += base_non_tc_bits

                if Q > 0:
                    idx_set = set(idx.tolist())
                    is_scored = np.asarray([int(p_i) in idx_set for p_i in pos_np], dtype=np.bool_)
                    valid_next = (pos_np + 1) < T_w
                    next_ids = y_t.index_select(0, (pos + 1).clamp_max(T_w - 1))

                    # Precompute exact scalar log-likelihoods ll_all[Q, len(unique_betas)] once (zero [T, V] copy!)
                    ll_all = np.empty((Q, len(unique_betas)), dtype=np.float64)
                    for c0 in range(0, Q, 512):
                        c1 = min(Q, c0 + 512)
                        pc = pos[c0:c1]
                        nc = next_ids[c0:c1]
                        lp_c = logits.index_select(0, pc).float()
                        for bi, b_val in enumerate(unique_betas):
                            lpe = F.log_softmax(lp_c * b_val, dim=-1)
                            ll_all[c0:c1, bi] = lpe.gather(1, nc[:, None])[:, 0].cpu().numpy()

                    doc_start = np.zeros(T_w, dtype=np.bool_)
                    doc_start[0] = True
                    if T_w > 1 and eos_id >= 0:
                        doc_start[1:] = np.asarray(y[:-1], dtype=np.int64) == eos_id
                    seg_pos = (np.cumsum(doc_start.astype(np.int64)) - 1)[pos_np]

                    for c_i, cfg in enumerate(candidates):
                        mode = cfg["mode"]
                        if mode == "none":
                            sel_ll = ll_all[is_scored, beta_to_idx[1.0]]
                        elif mode == "fixed":
                            sel_ll = ll_all[is_scored, beta_to_idx[float(cfg["beta"])]]
                        else:
                            b_idxs = [beta_to_idx[float(b)] for b in cfg["betas"]]
                            prior = np.asarray(cfg["prior"], dtype=np.float64)
                            prior = prior / max(1e-12, float(prior.sum()))
                            alpha_fs = float(cfg["alpha_fs"])
                            w = prior.copy()
                            scored_lls = []
                            for q in range(Q):
                                if q > 0 and seg_pos[q] != seg_pos[q - 1]:
                                    w = prior.copy()
                                ll_q = ll_all[q, b_idxs]
                                if is_scored[q]:
                                    # Exact logaddexp(ll_q + log(w)) matches apply_causal_temp_mix bit-for-bit
                                    terms = ll_q + np.log(np.maximum(w, 1e-30))
                                    m_t = float(terms.max())
                                    scored_lls.append(m_t + math.log(float(np.exp(terms - m_t).sum())))
                                if valid_next[q]:
                                    lw = np.log(np.maximum(w, 1e-30)) + ll_q
                                    lw -= lw.max()
                                    p = np.exp(lw)
                                    p /= p.sum()
                                    w = (1.0 - alpha_fs) * p + alpha_fs * prior
                            sel_ll = np.asarray(scored_lls, dtype=np.float64)
                        if sel_ll.size > 0:
                            doc_bits[c_i, d_idx] += float((-sel_ll).sum() / ln2)
                del logits
                n_w += 1
                if smoke_mode and n_w >= 2:
                    break
            if hi == len(ids):
                break

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
    doc_bytes = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)
    valid_d = doc_bytes > 0
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if int(valid_d.sum().item()) == 0 or total_bytes <= 0:
        return identity_cfg, {"status": "zero_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win = 0.0
    for c_i in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_i]
        wins = float(np.mean(per_doc_bpb[c_i] < per_doc_bpb[0] - 1e-6))
        if rank == 0:
            print(
                f"[temp_cal] {candidates[c_i]['name']:14s} bpb={cand_bpb[c_i]:.5f} "
                f"gain={gain:+.5f} win={wins:.2f}",
                flush=True,
            )
        if gain > best_gain and gain >= 0.00010 and wins >= 0.60:
            best_gain = gain
            best_idx = c_i
            best_win = wins

    chosen = dict(candidates[best_idx])
    cau_diff = 0.0
    status = "rejected_identity"
    if best_idx > 0:
        cau_diff = verify_ens_causality(
            models, ctok, device, seq_len, dyn_cfg, head_fishers, trunk_fishers,
            ens_w, ens_tau, pointer, sample_ids=sample_real_ids, rc_bonus=rc_bonus,
            dual_depth=dual_depth, temp_cfg=chosen,
        )
        if not math.isfinite(cau_diff) or cau_diff > 1e-4:
            if rank == 0:
                print(f"[temp_cal] REJECTED by causality diff={cau_diff:.6g}", flush=True)
            chosen = dict(identity_cfg)
            status = "rejected_causality"
        else:
            status = "enabled"

    if use_ddp:
        pkg = [chosen, status, cau_diff]
        dist.broadcast_object_list(pkg, src=0)
        chosen, status, cau_diff = pkg

    info = {
        "status": status,
        "base_bpb": round(base_bpb, 6),
        "chosen": chosen["name"],
        "best_gain_bpb": round(best_gain, 6),
        "best_win_rate": round(best_win, 3),
        "cand_scores": {candidates[i]["name"]: round(cand_bpb[i], 6) for i in range(n_cand)},
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[temp_cal] {info}", flush=True)
    return chosen, info


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def build_screen_8arm_specs(args) -> list:
    """8-arm factorial + synergy Group B multi-pass screen (100% matched model, seed, and GPU FLOPs/step)."""
    base = {
        "ctx_warmup": 8192,
        "orphan_damp": 1,
        "exact_orphan_damp": 0,
        "orphan_scale": 0.42,
        "orphan_scale_min": 0.42,
        "short_pack_jitter": 0.0,
        "args_win_select": 0,
        "win_offset_jitter": 0,
        "tier_a_frac": 0.91,
        "res0_rel": 0.30,
        "dup_rel": 0.34,
        "global_q_blend": 0.50,
        "args_density_gamma": 0.0,
    }
    b29a = {"args_win_select": 1, "win_offset_jitter": 2048}
    b29b = {
        "tier_a_frac": 0.82,
        "res0_rel": 0.28,
        "dup_rel": 0.32,
        "global_q_blend": 0.70,
        "args_density_gamma": 0.35,
    }
    b29c_orph = {"exact_orphan_damp": 1, "orphan_scale": 0.55, "orphan_scale_min": 0.12}
    b29c_full = {**b29c_orph, "ctx_warmup": 768, "short_pack_jitter": 64.0}
    return [
        {"name": "r0_ctrl", **base},
        {"name": "r1_b29c_orph", **base, **b29c_orph},
        {"name": "r2_b29c_full", **base, **b29c_full},
        {"name": "r3_b29a_win", **base, **b29a},
        {"name": "r4_b29b_pps", **base, **b29b},
        {"name": "r5_b29ac_hyg", **base, **b29a, **b29c_full},
        {"name": "r6_b29abc_std", **base, **b29a, **b29b, **b29c_full},
        {
            "name": "r7_b29abc_mp",
            **base,
            "ctx_warmup": 512,
            "orphan_damp": 1,
            "exact_orphan_damp": 1,
            "orphan_scale": 0.50,
            "orphan_scale_min": 0.04,
            "short_pack_jitter": 96.0,
            "args_win_select": 1,
            "win_offset_jitter": 3072,
            "tier_a_frac": 0.75,
            "res0_rel": 0.25,
            "dup_rel": 0.28,
            "global_q_blend": 0.75,
            "args_density_gamma": 0.45,
        },
    ]


def select_screen_subcorpus(
    offs: np.ndarray,
    meta,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    target_sub_toks: int,
    seed: int,
    prefer_sub10: bool = True,
    multi_win_cap: int = 1,
):
    """Draws a deterministic repo-proportionally stratified training pool hitting ~target_sub_toks effective tokens.
    When `prefer_sub10=True` and enough `sha1(repo_key).endswith('0')` sessions exist (ASSIGNMENTS.md [B][15m-sub10]),
    draws strictly from `sub10` repositories so 100% of training stays within the standardized 10% subset proxy.
    """
    N = len(offs)
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = _effective_session_toks(lens, T, one_win_per_sess, multi_win_cap=multi_win_cap)
    repos = meta[1] if (meta is not None and len(meta[1]) == N) else None
    all_cands = [i for i in range(N) if (i not in holdout_set) and (lens[i] >= 32)]
    cands = all_cands
    if prefer_sub10 and repos is not None:
        sub10_cands = [i for i in all_cands if _is_sub10_repo(repos[i])]
        sub10_toks = float(eff_L[sub10_cands].sum()) if sub10_cands else 0.0
        if len(sub10_cands) >= 32 and (target_sub_toks <= 0 or sub10_toks >= float(target_sub_toks)):
            cands = sub10_cands
    tot_cand_toks = float(eff_L[cands].sum()) if cands else 0.0
    if target_sub_toks <= 0 or tot_cand_toks <= float(target_sub_toks) or len(cands) <= 32:
        return sorted(cands), max(1.0, tot_cand_toks)
    by_repo = collections.defaultdict(list)
    for idx in cands:
        rk = repos[idx] if (repos is not None and repos[idx]) else "__no_repo__"
        by_repo[rk].append(idx)

    rng = np.random.default_rng((int(seed), 8808))
    scored = []
    for rk in sorted(by_repo.keys()):
        grp = list(by_repo[rk])
        rng.shuffle(grp)
        m_grp = float(max(1, len(grp)))
        u0 = float(rng.random())
        for j, d_idx in enumerate(grp):
            scored.append(((u0 + float(j)) / m_grp, d_idx))
    scored.sort(key=lambda x: x[0])

    picked = []
    acc = 0.0
    tgt_f = float(target_sub_toks)
    for _, d_idx in scored:
        picked.append(int(d_idx))
        acc += float(eff_L[d_idx])
        if acc >= tgt_f and len(picked) >= 32:
            break
    picked.sort()
    return picked, max(1.0, acc)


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
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=1800))
        else:
            dist.init_process_group("gloo")
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    loader = None
    extra_pool = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        is_smoke_short = (0 < args.max_steps <= 16 and args.seq_len < 8192)
        meta_scan_n = min(len(src_offs), max(96, args.max_steps * args.batch * 10)) if is_smoke_short else len(src_offs)
        meta_scanner = AsyncMetadataScanner(train_dir, meta_scan_n, timeout_s=args.meta_timeout_s) if rank == 0 else None

        pre_hold_src = set()
        if (args.dyn_eval or args.use_pointer) and len(src_offs) >= 64:
            rng_h = np.random.default_rng((args.seed, 9911))
            k_pre = int(args.ptr_fit_docs if args.use_pointer else 0) + int(args.dyn_holdout_docs if args.dyn_eval else 0)
            cand_pool = rng_h.choice(len(src_offs), size=min(max(16, k_pre), len(src_offs) // 6), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `4200 x 4K` + `10% <tool_call>`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        _tok_err = [None]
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
                )
                ctok.save(tok_out_tmp)
            except Exception as e:
                traceback.print_exc()
                _tok_err[0] = repr(e)
        if use_ddp:
            dist.broadcast_object_list(_tok_err, src=0)
        if _tok_err[0] is not None:
            raise RuntimeError(f"rank-0 fit_copy_tokenizer failed: {_tok_err[0]}")
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, prev_d128_mmap, b256_psum, sess_args_cnt, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Repo-Disjoint Holdout Split (`ptr_fit_docs` | `cal_eval_docs`)
        smoke_mode = 0 < args.max_steps <= 16
        screen_mode = bool(args.screen_8arm)
        raw_ms = [float(x.strip()) for x in str(args.probe_milestones).split(",") if x.strip()]
        probe_milestones = sorted(x for x in raw_ms if 0.01 <= x <= 0.96)
        raw_step_ms = [int(x.strip()) for x in str(args.step_milestones).split(",") if x.strip()]
        step_milestones = sorted(x for x in raw_step_ms if x >= 1)
        need_eval_probe = bool(
            args.dyn_eval or args.swa or int(args.ensemble) >= 2
            or len(probe_milestones) > 0 or len(step_milestones) > 0 or screen_mode
        )
        screen_arms = build_screen_8arm_specs(args) if screen_mode else []
        if rank == 0:
            try:
                raw_meta, meta_s, meta_err = meta_scanner.join()
                if raw_meta is not None and len(doc_indices) != len(raw_meta[0]):
                    res_full, repos_full, insts_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    if int(idx_np.max()) < len(res_full):
                        meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
                    else:
                        meta = None
                else:
                    meta = raw_meta
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                k_ptr = int(args.ptr_fit_docs) if args.use_pointer else 0
                k_cal = int(args.dyn_holdout_docs) if (need_eval_probe or args.use_pointer) else 0
                if smoke_mode:
                    k_ptr = min(4, max(2, len(offs) // 16)) if args.use_pointer else 0
                    k_cal = min(4, max(2, len(offs) // 16)) if (need_eval_probe or args.use_pointer) else 0
                use_sub10 = bool(args.sub10_proxy) and (
                    meta is not None
                    and len(meta[1]) == len(offs)
                    and sum(1 for r in meta[1] if _is_sub10_repo(r)) >= 32
                )
                holdout_docs = pick_unseen_holdout_docs(
                    offs, meta, prompt_hashes, k_ptr + k_cal, args.seed, args.seq_len,
                    prefer_res1=bool(args.prefer_res1_holdout), excl_sub10=use_sub10,
                )
                ptr_fit_docs, cal_eval_docs = split_holdout_ptr_cal(
                    holdout_docs, meta, k_cal, args.seed, need_ptr=bool(args.use_pointer)
                )
                holdout_set = set(holdout_docs)

                if screen_mode:
                    screen_train_docs, sub_eff_toks = select_screen_subcorpus(
                        offs, meta, holdout_set, args.seq_len,
                        bool(args.one_win_per_sess), int(args.screen_sub_toks), args.seed,
                        prefer_sub10=use_sub10, multi_win_cap=int(args.multi_win_cap),
                    )
                    screen_train_set = set(screen_train_docs)
                    train_excl_set = set(range(len(offs))) - screen_train_set
                    train_excl_list = sorted(train_excl_set)
                elif use_sub10:
                    screen_train_docs, sub_eff_toks = select_screen_subcorpus(
                        offs, meta, holdout_set, args.seq_len,
                        bool(args.one_win_per_sess), 0, args.seed,
                        prefer_sub10=True, multi_win_cap=int(args.multi_win_cap),
                    )
                    screen_train_set = set(screen_train_docs)
                    train_excl_set = set(range(len(offs))) - screen_train_set
                    train_excl_list = sorted(train_excl_set)
                else:
                    screen_train_set = None
                    sub_eff_toks = 0.0
                    train_excl_set = holdout_set
                    train_excl_list = sorted(holdout_set)

                tr_probe_docs = []
                if k_cal > 0:
                    min_tr_l = min(4096, int(args.seq_len) // 2)
                    res_arr_m = meta[0] if meta is not None else None
                    has_r1_tr = bool(args.prefer_res1_holdout) and (res_arr_m is not None) and bool(np.any(res_arr_m == 1))
                    seen_cands = [
                        d_i for d_i in range(len(offs))
                        if (d_i not in train_excl_set)
                        and (int(offs[d_i, 1] - offs[d_i, 0]) >= min_tr_l)
                        and ((not has_r1_tr) or int(res_arr_m[d_i]) == 1)
                    ]
                    if not seen_cands:
                        seen_cands = [
                            d_i for d_i in range(len(offs))
                            if (d_i not in train_excl_set) and (int(offs[d_i, 1] - offs[d_i, 0]) >= min_tr_l)
                        ]
                    if not seen_cands:
                        seen_cands = [d_i for d_i in range(len(offs)) if d_i not in train_excl_set]
                    if seen_cands:
                        n_tr_probe = min(len(seen_cands), 2 if smoke_mode else 16)
                        rng_trp = np.random.default_rng((int(args.seed), 7723))
                        tr_probe_docs = sorted(int(x) for x in rng_trp.choice(seen_cands, size=n_tr_probe, replace=False))

                if screen_mode:
                    arm_plans = []
                    for arm_d in screen_arms:
                        pa_i, rids_i, st_i = compute_selection_plan(
                            offs, meta, prompt_hashes, train_excl_set,
                            T=args.seq_len,
                            one_win_per_sess=bool(args.one_win_per_sess),
                            tier_a_frac=float(arm_d["tier_a_frac"]),
                            repo_alpha=args.repo_alpha,
                            res0_rel=float(arm_d["res0_rel"]),
                            dup_rel=float(arm_d["dup_rel"]),
                            global_q_blend=float(arm_d["global_q_blend"]),
                            sess_args_cnt=sess_args_cnt,
                            args_density_gamma=float(arm_d["args_density_gamma"]),
                            multi_win_cap=int(arm_d.get("multi_win_cap", args.multi_win_cap)),
                        )
                        st_i["n_ptr_fit"] = len(ptr_fit_docs)
                        st_i["n_cal_eval"] = len(cal_eval_docs)
                        st_i["n_tr_probe"] = len(tr_probe_docs)
                        st_i["n_sub_train_docs"] = len(screen_train_docs)
                        st_i["sub_eff_M"] = round(sub_eff_toks / 1e6, 3)
                        arm_plans.append((pa_i, rids_i, st_i))
                    p_inc, repo_ids, sel_stats = arm_plans[0]
                else:
                    arm_plans = None
                    p_inc, repo_ids, sel_stats = compute_selection_plan(
                        offs, meta, prompt_hashes, train_excl_set,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        tier_a_frac=args.tier_a_frac,
                        repo_alpha=args.repo_alpha,
                        res0_rel=args.res0_rel,
                        dup_rel=args.dup_rel,
                        global_q_blend=args.global_q_blend,
                        sess_args_cnt=sess_args_cnt,
                        args_density_gamma=float(args.args_density_gamma),
                        multi_win_cap=int(args.multi_win_cap),
                    )
                    sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                    sel_stats["n_cal_eval"] = len(cal_eval_docs)
                    sel_stats["n_tr_probe"] = len(tr_probe_docs)
                    if screen_train_set is not None:
                        sel_stats["n_sub_train_docs"] = len(screen_train_set)
                        sel_stats["sub_eff_M"] = round(sub_eff_toks / 1e6, 3)

                extra_stream_specs = []
                holdout_repo_keys = set()
                train_res1_repos = set()
                if bool(args.use_extra) and float(args.p_extra_init) > 0.0 and not screen_mode:
                    extra_stream_specs = discover_extra_streams(train_dir, args.extra_subsets)
                    if extra_stream_specs and meta is not None and len(meta[1]) == len(offs):
                        res_m_ex, repos_m_ex = meta[0], meta[1]
                        for d_i in holdout_docs:
                            ck = _canon_repo_key(repos_m_ex[d_i])
                            if ck:
                                holdout_repo_keys.add(ck)
                        for d_i in range(len(offs)):
                            if d_i not in train_excl_set and int(res_m_ex[d_i]) == 1:
                                ck = _canon_repo_key(repos_m_ex[d_i])
                                if ck:
                                    train_res1_repos.add(ck)
                sel_stats["extra_streams"] = [f"{sp[0]}:{sp[2]}" for sp in extra_stream_specs]
                sel_stats["n_holdout_repo_keys"] = len(holdout_repo_keys)
                sel_stats["n_train_res1_repos"] = len(train_res1_repos)

                plan_pkg = (
                    "ok",
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, ptr_fit_docs, cal_eval_docs, tr_probe_docs,
                    p_inc, repo_ids, sel_stats, meta_s, meta_err,
                    arm_plans, sub_eff_toks, train_excl_list,
                    extra_stream_specs, holdout_repo_keys, train_res1_repos,
                )
            except Exception as e:
                traceback.print_exc()
                plan_pkg = ("failed", repr(e))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if not plan_pkg or plan_pkg[0] == "failed":
            raise RuntimeError(f"rank-0 selection plan failed: {plan_pkg}")
        (
            _,
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, ptr_fit_docs, cal_eval_docs, tr_probe_docs,
            p_inc, repo_ids, sel_stats, meta_s, meta_err,
            arm_plans, sub_eff_toks, train_excl_list,
            extra_stream_specs, holdout_repo_keys, train_res1_repos,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        if extra_stream_specs and not screen_mode:
            extra_pool = ExtraStreamPool(
                extra_stream_specs,
                ctok=ctok,
                tagger=tagger,
                holdout_repo_keys=holdout_repo_keys,
                train_res1_repos=train_res1_repos,
                rank=rank,
                world=world,
                seed=args.seed + 4242,
                dup_keep=float(args.extra_res1_dup_keep),
                reservoir_size=int(args.extra_reservoir),
                smoke_mode=smoke_mode,
            )
            extra_pool.start()
        if screen_mode:
            my_arm_idx = rank % len(screen_arms)
            my_arm_cfg = screen_arms[my_arm_idx]
            p_inc, repo_ids, sel_stats = arm_plans[my_arm_idx]
            eff_excl_set = set(train_excl_list)
        else:
            my_arm_idx = 0
            my_arm_cfg = None
            eff_excl_set = set(train_excl_list)

        cal_texts = []
        train_probe_texts = []
        if need_eval_probe:
            for d_i in cal_eval_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                cal_texts.append(s_txt)
            for d_i in tr_probe_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                train_probe_texts.append(s_txt)
        if not args.use_pointer:
            src_toks = None
            src_offs = None
            src_dec = None
            gc.collect()

        # 5. Build Stage Schedule & Member Specifications (K=1/2/3 Zero-Pad D=1024 sharing IsoHomoCopyTikTok!)
        T_final = int(args.seq_len)
        eval_rank = 0 if screen_mode else rank
        eval_world = 1 if screen_mode else world
        cal_eval_pack = (
            prepare_static_eval_pack(ctok, tagger, cal_texts, T_final, eval_rank, eval_world, smoke_mode=smoke_mode)
            if len(cal_texts) > 0 else {"tot_bytes": 0.0}
        )
        train_probe_pack = (
            prepare_static_eval_pack(ctok, tagger, train_probe_texts, T_final, eval_rank, eval_world, smoke_mode=smoke_mode)
            if len(train_probe_texts) > 0 else {"tot_bytes": 0.0}
        )
        train_world = 1 if screen_mode else world
        B_final = max(train_world, (int(args.batch) // train_world) * train_world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T_final, B_final, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // train_world) * T_s for (T_s, B_s, _) in stages)

        eff_total_budget_s = float(args.total_budget_s)
        env_b_raw = os.environ.get("NANOTB_BUDGET_SECONDS", "").strip()
        if env_b_raw:
            try:
                env_b_val = float(env_b_raw)
                if env_b_val > 0.0:
                    eff_total_budget_s = (
                        min(eff_total_budget_s, env_b_val) if eff_total_budget_s > 0.0 else env_b_val
                    )
            except ValueError:
                pass

        if screen_mode:
            member_specs = [
                {
                    "name": str(my_arm_cfg["name"]),
                    "layers": int(args.layers),
                    "mlp_dim": int(args.mlp_dim),
                    "window_schedule": args.window_schedule,
                    "holo_gammas": args.holo_gammas,
                    "rope_theta": float(args.rope_theta),
                    "surf_var": int(args.m0_surf_var),
                    "seed": int(args.seed),
                    "train_seconds": float(args.train_seconds),
                    "share": 1.0,
                    "arm_cfg": my_arm_cfg,
                },
            ]
        elif int(args.ensemble) >= 3:
            member_specs = [
                {
                    "name": "m0_wide16",
                    "layers": int(args.layers),
                    "mlp_dim": int(args.mlp_dim),
                    "window_schedule": args.window_schedule,
                    "holo_gammas": args.holo_gammas,
                    "rope_theta": float(args.m0_rope_theta),
                    "surf_var": int(args.m0_surf_var),
                    "seed": int(args.seed),
                    "train_seconds": float(args.m0_seconds),
                    "share": float(args.m0_share),
                },
                {
                    "name": "m1_deep24",
                    "layers": int(args.m1_layers),
                    "hidden": int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden),
                    "heads": int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads),
                    "kv_heads": int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else int(args.kv_heads),
                    "mlp_dim": int(args.m1_mlp_dim),
                    "window_schedule": args.m1_window_schedule,
                    "holo_gammas": args.m1_holo_gammas,
                    "rope_theta": float(args.m1_rope_theta),
                    "surf_var": int(args.m1_surf_var),
                    "seed": int(args.seed) + int(args.m1_seed_offset),
                    "train_seconds": float(args.m1_seconds),
                    "share": float(args.m1_share),
                },
                {
                    "name": "m2_wide16_5g",
                    "layers": int(args.m2_layers),
                    "hidden": int(args.m2_hidden) if int(args.m2_hidden) > 0 else int(args.hidden),
                    "heads": int(args.m2_heads) if int(args.m2_heads) > 0 else int(args.heads),
                    "kv_heads": int(args.m2_kv_heads) if int(args.m2_kv_heads) > 0 else int(args.kv_heads),
                    "mlp_dim": int(args.m2_mlp_dim),
                    "window_schedule": args.m2_window_schedule,
                    "holo_gammas": args.m2_holo_gammas,
                    "rope_theta": float(args.m2_rope_theta),
                    "surf_var": int(args.m2_surf_var),
                    "seed": int(args.seed) + int(args.m2_seed_offset),
                    "train_seconds": float(args.m2_seconds),
                    "share": float(args.m2_share),
                },
            ]
        elif int(args.ensemble) == 2:
            member_specs = [
                {
                    "name": "m0_wide",
                    "layers": int(args.layers),
                    "hidden": int(args.hidden),
                    "heads": int(args.heads),
                    "kv_heads": int(args.kv_heads),
                    "mlp_dim": int(args.mlp_dim),
                    "window_schedule": args.window_schedule,
                    "holo_gammas": args.holo_gammas,
                    "rope_theta": float(args.m0_rope_theta),
                    "surf_var": int(args.m0_surf_var),
                    "seed": int(args.seed),
                    "train_seconds": float(args.m0_seconds),
                    "share": float(args.m0_share),
                },
                {
                    "name": "m1_deep",
                    "layers": int(args.m1_layers),
                    "hidden": int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden),
                    "heads": int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads),
                    "kv_heads": int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else int(args.kv_heads),
                    "mlp_dim": int(args.m1_mlp_dim),
                    "window_schedule": args.m1_window_schedule,
                    "holo_gammas": args.m1_holo_gammas,
                    "rope_theta": float(args.m1_rope_theta),
                    "surf_var": int(args.m1_surf_var),
                    "seed": int(args.seed) + int(args.m1_seed_offset),
                    "train_seconds": float(args.m1_seconds),
                    "share": float(args.m1_share),
                },
            ]
        else:
            member_specs = [
                {
                    "name": "m0_single",
                    "layers": int(args.layers),
                    "mlp_dim": int(args.mlp_dim),
                    "window_schedule": args.window_schedule,
                    "holo_gammas": args.holo_gammas,
                    "rope_theta": float(args.rope_theta),
                    "surf_var": int(args.m0_surf_var),
                    "seed": int(args.seed),
                    "train_seconds": float(args.train_seconds),
                    "share": 1.0,
                },
            ]

        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()
        rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

        # Shared 20-Category LUTs (`0..9` primary `/data/train`, `10..19` `/data/train/extra/` under `ExtraRoleGate`)
        # With `--extra_role_gate 0`, `w_lut[10:20] == w_lut[0:10]`, `mtp_lut[10:20] == mtp_lut[0:10]`, `conj_lut[10:20] == conj_lut[0:10]` bit-for-bit.
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        use_rg = bool(args.extra_role_gate)
        ex_sys_m = float(args.extra_sys_scale) if use_rg else 1.0
        ex_off_m = float(args.extra_offpol_scale) if use_rg else 1.0
        ex_ctx_m = float(args.extra_ctx_scale) if use_rg else 1.0
        ex_arg_m = float(args.extra_args_scale) if use_rg else 1.0
        ex_mtp_sh_m = 0.0 if use_rg else 1.0

        w_dead_lut = torch.tensor(
            [
                args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                args.w_tool * ex_ctx_m, 0.0, 0.0, args.w_think * ex_off_m, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                0.0, args.w_sys * ex_sys_m, args.w_user * ex_ctx_m, 0.0, w_reply * ex_off_m, w_tc_shell * ex_off_m, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src * ex_arg_m, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_arg_m, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy_vis_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_arg_m, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_orphan_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ex_arg_m,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50 * ex_mtp_sh_m, 1.00, 1.00, 0.0, orphan_w,
            ],
            dtype=torch.float32, device=device,
        )
        # Apply escape-conjugate co-supervision strictly on unscored raw context (cats 0,2,3,8 and 10,12,13,18);
        # keep scored <tool_args> (cats 6,7,9 and 16,17,19) 100% Bayes-calibrated RFC-8259 JSON from step 1.
        conj_cat_lut = torch.tensor(
            [
                True, False, True, True, False, False, False, False, True, False,
                True, False, True, True, False, False, False, False, True, False,
            ],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)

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

            if not args.orphan_damp:
                orphan_w_cur = 1.0
            else:
                o_hi = float(args.orphan_scale)
                o_lo = float(args.orphan_scale_min)
                if o_lo >= o_hi - 1e-6 or t_frac <= float(args.orphan_anneal_start):
                    orphan_w_cur = o_hi
                elif t_frac >= float(args.orphan_anneal_end):
                    orphan_w_cur = o_lo
                else:
                    op = (t_frac - float(args.orphan_anneal_start)) / max(
                        1e-6, float(args.orphan_anneal_end) - float(args.orphan_anneal_start)
                    )
                    orphan_w_cur = o_lo + 0.5 * (o_hi - o_lo) * (1.0 + math.cos(math.pi * min(1.0, max(0.0, op))))

            if t_frac >= args.stage2_end:
                stg12_scale = 0.0
            elif t_frac <= args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, orphan_w_cur, beta_conj_cur, lam2_cur, lam3_cur

        if rank == 0:
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                f"ensemble={len(member_specs)} smem_ce={smem_ok}(chunk={ce_chunk_eff}) "
                f"probe9={[int(x) for x in probe_counts.tolist()]} sel={sel_stats}",
                flush=True,
            )

        def _train_one_member(m_idx: int, m_spec: dict):
            nonlocal loader
            m_name = str(m_spec["name"])
            arm_cfg = m_spec.get("arm_cfg") or {
                "ctx_warmup": int(args.ctx_warmup),
                "orphan_damp": int(args.orphan_damp),
                "exact_orphan_damp": int(args.exact_orphan_damp),
                "orphan_scale": float(args.orphan_scale),
                "orphan_scale_min": float(args.orphan_scale_min),
                "short_pack_jitter": float(args.short_pack_jitter),
                "args_win_select": int(args.args_win_select),
                "win_offset_jitter": int(args.win_offset_jitter),
                "tier_a_frac": float(args.tier_a_frac),
                "res0_rel": float(args.res0_rel),
                "dup_rel": float(args.dup_rel),
                "global_q_blend": float(args.global_q_blend),
                "args_density_gamma": float(args.args_density_gamma),
                "multi_win_cap": int(args.multi_win_cap),
            }
            arm_rank = 0 if screen_mode else rank
            arm_world = 1 if screen_mode else world
            arm_ddp = False if screen_mode else use_ddp
            log_main = True if screen_mode else (rank == 0)
            tag_m = f"r{rank}:{m_name}" if screen_mode else m_name

            arm_orphan_w = float(arm_cfg["orphan_scale"]) if int(arm_cfg["orphan_damp"]) else 1.0
            arm_mtp_lut = torch.tensor(
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, arm_orphan_w,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.50 * ex_mtp_sh_m, 1.00, 1.00, 0.0, arm_orphan_w,
                ],
                dtype=torch.float32, device=device,
            )

            def arm_compute_aux_schedules(t_frac: float, af_cur: float):
                af_dead, af_src, w6_cur, w7_cur, _, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(
                    t_frac, af_cur
                )
                if not int(arm_cfg["orphan_damp"]):
                    orphan_w_cur = 1.0
                else:
                    o_hi = float(arm_cfg["orphan_scale"])
                    o_lo = float(arm_cfg["orphan_scale_min"])
                    if o_lo >= o_hi - 1e-6 or t_frac <= float(args.orphan_anneal_start):
                        orphan_w_cur = o_hi
                    elif t_frac >= float(args.orphan_anneal_end):
                        orphan_w_cur = o_lo
                    else:
                        op = (t_frac - float(args.orphan_anneal_start)) / max(
                            1e-6, float(args.orphan_anneal_end) - float(args.orphan_anneal_start)
                        )
                        orphan_w_cur = o_lo + 0.5 * (o_hi - o_lo) * (1.0 + math.cos(math.pi * min(1.0, max(0.0, op))))
                return af_dead, af_src, w6_cur, w7_cur, orphan_w_cur, beta_conj_cur, lam2_cur, lam3_cur

            m_layers = int(m_spec["layers"])
            m_hidden = int(m_spec.get("hidden", args.hidden))
            m_heads = int(m_spec.get("heads", args.heads))
            m_kv_heads = int(m_spec.get("kv_heads", args.kv_heads))
            m_mlp_dim = int(m_spec["mlp_dim"])
            m_seed = int(m_spec["seed"])
            m_rope_theta = float(m_spec.get("rope_theta", args.rope_theta))
            m_surf_var = int(m_spec.get("surf_var", 0))
            base_scale_m = (512.0 / m_hidden) ** 0.5 * args.lr_mult
            peak_lr_m = 0.02 * base_scale_m
            peak_adam_lr_m = 0.008 * base_scale_m
            peak_mtp_lr_m = 0.003 * base_scale_m
            budget_s = max(1.0, float(m_spec["train_seconds"]))
            win_sched_s = str(m_spec["window_schedule"])
            win_sched = [int(x.strip()) for x in win_sched_s.split(",") if x.strip()] if win_sched_s else None
            holo_gammas = tuple(float(x.strip()) for x in str(m_spec["holo_gammas"]).split(",") if x.strip())
            rope_cos_m, rope_sin_m = M.rope_tables(T_final, args.rope_dim, m_rope_theta, device)

            layer_windows = []
            for l_i in range(m_layers):
                if win_sched:
                    w_raw = int(win_sched[l_i % len(win_sched)])
                    layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                else:
                    pat = args.window_pattern.upper()
                    is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                    layer_windows.append(-1 if is_long else int(args.short_window))

            m_resampler = GoldenEpochResampler(p_inc, repo_ids, eff_excl_set, seed=m_seed + 777)

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(arm_cfg["ctx_warmup"]), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, m_resampler, sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                    short_pack_jitter=float(arm_cfg["short_pack_jitter"]),
                    b256_psum=b256_psum,
                    args_win_select=bool(arm_cfg["args_win_select"]),
                    win_offset_jitter=int(arm_cfg["win_offset_jitter"]),
                    multi_win_cap=int(arm_cfg.get("multi_win_cap", args.multi_win_cap)),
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
                mlp_dim=m_mlp_dim,
                heads=m_heads,
                kv_heads=m_kv_heads,
                gate_groups=args.gate_groups,
                head_dim=args.head_dim,
                rope_dim=args.rope_dim,
                seq_len=T_final,
                short_window=args.short_window,
                window_pattern=args.window_pattern,
                window_schedule=win_sched,
                rope_theta=m_rope_theta,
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
                s_iso_init=float(args.s_iso_init),
                ctw0_diag_init=float(args.ctw0_diag_init),
                ctw0_bias_init=float(args.ctw0_bias_init),
                holo_gammas=holo_gammas,
                atom_init=float(args.atom_init),
            )
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)
            from lexical import surface_rows as build_surface_rows
            _surf_rows = build_surface_rows(
                ctok.pb, tagger.canon_lut, ctok.special_tokens.values(), variant=m_surf_var
            )
            model.surface_rows = _surf_rows.to(device)
            if rank == 0:
                print(
                    f"[{tag_m} lexical] variant={m_surf_var} rope_theta={m_rope_theta:.0f} "
                    f"compile-away surface rows cardinalities={[int(torch.unique(_surf_rows[:, i]).numel()) for i in range(3)]}",
                    flush=True,
                )
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

            opt = OZ.ShardedSplitMuonH(
                model, rank=arm_rank, world=arm_world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                wd_emb=float(args.wd_emb),
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()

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

            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=arm_world
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]
            head_works = []

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, head_drop_cur: float = 0.0,
                fball_scale_cur: float = 1.0, wd_emb_scale_cur: float = 1.0,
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
                af_dead, af_src, w6_cur, w7_cur, orphan_w_cur, beta_conj_cur, lam2_cur, lam3_cur = arm_compute_aux_schedules(
                    t_frac_cur, af_cur
                )

                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_vis_lut
                    + (w7_cur * orphan_w_cur) * w_orphan_lut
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
                        w2_cand = arm_mtp_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                        k2 = min(mtp_cap, N_loc - 1)
                        _, idx2 = torch.topk(
                            w2_cand + torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32)),
                            k=k2, largest=True, sorted=False,
                        )
                        w2_sel = w2_cand.index_select(0, idx2)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_cand = arm_mtp_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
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
                    if (arm_ddp and arm_world > 1)
                    else None
                )

                cos = rope_cos_m.index_select(0, pos_ids)
                sin = rope_sin_m.index_select(0, pos_ids)
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
                opt.zero_grads()
                if mtp_flat_buf is not None:
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                head_works.clear()

                if use_direct_leaf:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                    )
                else:
                    h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                if do_prof:
                    ev1.record()

                h_ce = F.dropout(h, p=head_drop_cur, training=True) if head_drop_cur > 0.0 else h
                loss_main = CK.FusedDenseBF16CE.apply(
                    h_ce, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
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
                if mtp_active and arm_ddp and arm_world > 1:
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            if p.grad is not None:
                                fv.copy_(p.grad)
                            p.grad = fv
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                if not use_direct_leaf:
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

                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    fball_scale=fball_scale_cur if lr_cur > 0.0 else 1.0,
                    wd_emb_scale=wd_emb_scale_cur if lr_cur > 0.0 else 0.0,
                )

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr_m * (lr_cur / max(1e-12, peak_lr_m))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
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
                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main, st

            # Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes
            init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, arm_rank, arm_world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(arm_cfg["orphan_damp"]), orphan_prefix=int(args.orphan_prefix),
                    prev_d128_mmap=prev_d128_mmap, exact_orphan_damp=bool(arm_cfg["exact_orphan_damp"]),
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

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            # Re-anchor exact remaining wall budget right after torch.compile warmup so t_loop0 + budget_s
            # hits eff_total_budget_s - eff_reserve_s deterministically on 15m/60m/6h runs.
            if len(member_specs) == 1 and args.max_steps == 0 and eff_total_budget_s > 0.0:
                b_re = torch.zeros(1, dtype=torch.float32, device=device)
                if rank == 0:
                    b_re[0] = float(max(15.0, (eff_total_budget_s - eff_reserve_s) - (time.perf_counter() - t_wall0)))
                if use_ddp:
                    dist.broadcast(b_re, src=0)
                budget_s = float(b_re.item())

            def _make_stage_extra_sched(st_t0: float, st_end: float, rem_steps_hint: int):
                if extra_pool is None or not extra_pool.active or not bool(args.use_extra) or float(args.p_extra_init) <= 0.0:
                    return None
                st_t1 = min(1.0, float(st_end))
                return (
                    float(args.p_extra_init),
                    float(args.extra_decay_start),
                    float(args.extra_zero_frac),
                    float(st_t0),
                    float(st_t1),
                    max(1, int(rem_steps_hint)),
                )

            s0_t1 = min(1.0, float(cur_end_frac))
            if args.max_steps > 0:
                est_s0_steps = max(1, int(round(float(args.max_steps) * s0_t1)))
            else:
                est_s0_steps = max(8, int(round((budget_s * s0_t1) / 0.205)))
            s0_ex_sched = _make_stage_extra_sched(0.0, s0_t1, est_s0_steps)

            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, arm_rank, arm_world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                orphan_damp=bool(arm_cfg["orphan_damp"]), orphan_prefix=int(args.orphan_prefix),
                prev_d128_mmap=prev_d128_mmap, exact_orphan_damp=bool(arm_cfg["exact_orphan_damp"]),
                extra_pool=extra_pool, extra_sched=s0_ex_sched,
                ctx_warmup=int(arm_cfg["ctx_warmup"]), multi_win_cap=int(arm_cfg["multi_win_cap"]),
            )
            first_batch = loader.next(device)

            if log_main:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                ex_tag = (
                    f"extra=(p0={args.p_extra_init:.2f},dec={args.extra_decay_start:.2f}->{args.extra_zero_frac:.2f},"
                    f"rg={int(bool(args.extra_role_gate))},q={extra_pool.doc_q.qsize() if extra_pool is not None else 0})"
                )
                print(
                    f"[{tag_m}] wall={time.perf_counter()-t_wall0:.1f}s params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} seed={m_seed} budget_s={budget_s:.1f}s "
                    f"drop_p={args.drop_p:.3f} swa={bool(args.swa)}({args.swa_start:.2f}x{args.swa_snaps}) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) stages={[(t, b, e) for (t, b, e) in stages]} "
                    f"exp_kept={sel_stats.get('exp_kept_M', sel_stats.get('exp_kept_B', 0.0)*1e3):.2f}M {ex_tag}",
                    flush=True,
                )

            swa_targets = []
            swa_tight_lo = min(0.98, max(0.55, float(args.swa_tight_start)))
            if args.swa and args.swa_snaps >= 2:
                if smoke_mode:
                    swa_targets = [0.45, 0.85]
                    swa_tight_lo = 0.70
                else:
                    lo_s = min(0.96, max(0.50, float(args.swa_start)))
                    swa_targets = [
                        lo_s + (0.992 - lo_s) * (i / float(args.swa_snaps - 1))
                        for i in range(int(args.swa_snaps))
                    ]
            swa_next_idx = 0
            swa_sum = None
            swa_n = 0
            swa_lin_sum = None
            swa_lin_wsum = 0.0
            swa_tight_sum = None
            swa_tight_n = 0

            ms_targets = (
                ([0.50] if smoke_mode else list(probe_milestones))
                if (len(probe_milestones) > 0 and cal_eval_pack.get("tot_bytes", 0.0) > 0.0)
                else []
            )
            ms_next_idx = 0
            milestone_log = []
            step_ms_targets = (
                ([max(1, args.max_steps // 2)] if smoke_mode else list(step_milestones))
                if (len(step_milestones) > 0 and cal_eval_pack.get("tot_bytes", 0.0) > 0.0)
                else []
            )
            step_ms_idx = 0
            step_milestone_log = []
            exp_epoch_toks_m = max(
                1.0, float(sel_stats.get("exp_kept_toks", float(sel_stats.get("exp_kept_B", 0.0)) * 1e9))
            )

            t_loop0 = time.perf_counter()
            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            prim_tokens_prev = 0
            stage_log = []
            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            elapsed_s = 0.0
            avg_dt = 0.14
            last_sync_step = 0
            last_sync_tot = 0.0
            drop_hold = min(0.95, max(0.0, float(args.drop_hold_frac)))
            drop_zero = min(1.0, max(drop_hold + 0.02, float(args.drop_zero_frac)))

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                if args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

                if t_frac_sched <= drop_hold:
                    drop_mult = 1.0
                elif t_frac_sched >= drop_zero:
                    drop_mult = 0.0
                else:
                    cd_d = (t_frac_sched - drop_hold) / max(1e-6, drop_zero - drop_hold)
                    drop_mult = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, cd_d))))
                model.drop_p = float(args.drop_p) * drop_mult if args.drop_p > 0.0 else 0.0
                head_drop_cur = float(args.head_drop_p) * drop_mult if args.head_drop_p > 0.0 else 0.0

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                    step=step,
                    t_frac=t_frac_sched,
                    peak_lr=peak_lr_m,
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
                ratio = lr_cur / max(1e-12, peak_lr_m)
                adam_lr_cur = peak_adam_lr_m * ratio
                fball_scale_cur = wsd_fball_scale(
                    t_frac=t_frac_sched,
                    wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac,
                    final_scale=args.fball_final_scale,
                )
                if bool(args.wd_keep_cooldown):
                    wd_emb_scale_cur = 1.0 if args.wd_emb > 0.0 else 0.0
                else:
                    wd_zero_frac = min(1.0, max(0.05, float(args.swa_start))) if args.swa else 1.0
                    wd_emb_scale_cur = max(0.0, 1.0 - (t_frac_sched / wd_zero_frac)) if args.wd_emb > 0.0 else 0.0

                prof_tag = f"{m_name}_S{cur_stage_idx+1}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                    head_drop_cur=head_drop_cur,
                    fball_scale_cur=fball_scale_cur,
                    wd_emb_scale_cur=wd_emb_scale_cur,
                )

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (swa_next_idx < len(swa_targets) and t_frac_sched >= swa_targets[swa_next_idx] - 0.008)
                    or (ms_next_idx < len(ms_targets) and t_frac_sched >= ms_targets[ms_next_idx] - 0.008)
                    or (step_ms_idx < len(step_ms_targets) and step >= step_ms_targets[step_ms_idx])
                    or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 20.0))
                )
                if near_boundary:
                    if arm_rank == 0:
                        ctrl_t[0] = float(time.perf_counter() - t_loop0)
                    if arm_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t.item())
                    if step > last_sync_step:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                t_frac_post = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, budget_s))

                if step_ms_idx < len(step_ms_targets) and step >= step_ms_targets[step_ms_idx]:
                    t_sms0 = time.perf_counter()
                    if not use_direct_leaf:
                        opt.sync_fp32_to_model()
                    u_bpb, u_syn, u_cpy = eval_static_pack_bpb(
                        model, cal_eval_pack, rope_cos_m, rope_sin_m, device, arm_ddp,
                        opt=opt, use_direct_leaf=use_direct_leaf,
                    )
                    if train_probe_pack.get("tot_bytes", 0.0) > 0.0:
                        s_bpb, s_syn, s_cpy = eval_static_pack_bpb(
                            model, train_probe_pack, rope_cos_m, rope_sin_m, device, arm_ddp,
                            opt=opt, use_direct_leaf=use_direct_leaf,
                        )
                    else:
                        s_bpb = s_syn = s_cpy = 0.0
                    dt_sms = time.perf_counter() - t_sms0
                    prim_tok_cur = prim_tokens_prev + loader.prim_bins_consumed(stage_steps) * cur_T
                    passes_cur = float(prim_tok_cur) / exp_epoch_toks_m
                    sms_rec = {
                        "target_step": int(step_ms_targets[step_ms_idx]),
                        "step": int(step),
                        "tokens_M": round(float(total_tokens) / 1e6, 3),
                        "passes": round(passes_cur, 3),
                        "t_s": round(elapsed_s, 2),
                        "probe_s": round(dt_sms, 2),
                        "seen_bpb": round(s_bpb, 6),
                        "unseen_bpb": round(u_bpb, 6),
                        "mem_gap_bpb": round(u_bpb - s_bpb, 6),
                        "unseen_synth_bpb": round(u_syn, 6),
                        "unseen_copy_bpb": round(u_cpy, 6),
                        "seen_copy_bpb": round(s_cpy, 6),
                    }
                    step_milestone_log.append(sms_rec)
                    if log_main:
                        print(
                            f"[{tag_m} step_ms@{step_ms_targets[step_ms_idx]}] step={step} tok={total_tokens/1e6:.2f}M "
                            f"passes~={passes_cur:.2f} seen={s_bpb:.5f}(cp={s_cpy:.5f}) "
                            f"unseen={u_bpb:.5f}(syn={u_syn:.5f},cp={u_cpy:.5f}) "
                            f"gap={u_bpb - s_bpb:+.5f} ({dt_sms:.2f}s)",
                            flush=True,
                        )
                    while step_ms_idx < len(step_ms_targets) and step >= step_ms_targets[step_ms_idx]:
                        step_ms_idx += 1

                if ms_next_idx < len(ms_targets) and t_frac_post >= ms_targets[ms_next_idx]:
                    t_ms0 = time.perf_counter()
                    if not use_direct_leaf:
                        opt.sync_fp32_to_model()
                    u_bpb, u_syn, u_cpy = eval_static_pack_bpb(
                        model, cal_eval_pack, rope_cos_m, rope_sin_m, device, arm_ddp,
                        opt=opt, use_direct_leaf=use_direct_leaf,
                    )
                    if train_probe_pack.get("tot_bytes", 0.0) > 0.0:
                        s_bpb, s_syn, s_cpy = eval_static_pack_bpb(
                            model, train_probe_pack, rope_cos_m, rope_sin_m, device, arm_ddp,
                            opt=opt, use_direct_leaf=use_direct_leaf,
                        )
                    else:
                        s_bpb = s_syn = s_cpy = 0.0
                    dt_ms = time.perf_counter() - t_ms0
                    prim_tok_cur = prim_tokens_prev + loader.prim_bins_consumed(stage_steps) * cur_T
                    passes_cur = float(prim_tok_cur) / exp_epoch_toks_m
                    ms_rec = {
                        "target_frac": round(float(ms_targets[ms_next_idx]), 3),
                        "step": int(step),
                        "tokens_B": round(float(total_tokens) / 1e9, 4),
                        "passes": round(passes_cur, 3),
                        "t_s": round(elapsed_s, 2),
                        "probe_s": round(dt_ms, 2),
                        "seen_bpb": round(s_bpb, 6),
                        "unseen_bpb": round(u_bpb, 6),
                        "mem_gap_bpb": round(u_bpb - s_bpb, 6),
                        "unseen_synth_bpb": round(u_syn, 6),
                        "unseen_copy_bpb": round(u_cpy, 6),
                        "seen_copy_bpb": round(s_cpy, 6),
                    }
                    milestone_log.append(ms_rec)
                    if log_main:
                        print(
                            f"[{tag_m} milestone@{ms_targets[ms_next_idx]:.2f}] step={step} tok={total_tokens/1e9:.3f}B "
                            f"passes~={passes_cur:.2f} seen={s_bpb:.5f}(cp={s_cpy:.5f}) "
                            f"unseen={u_bpb:.5f}(syn={u_syn:.5f},cp={u_cpy:.5f}) "
                            f"gap={u_bpb - s_bpb:+.5f} ({dt_ms:.2f}s)",
                            flush=True,
                        )
                    while ms_next_idx < len(ms_targets) and t_frac_post >= ms_targets[ms_next_idx]:
                        ms_next_idx += 1

                if swa_next_idx < len(swa_targets) and t_frac_post >= swa_targets[swa_next_idx]:
                    opt.sync_fp32_to_model()
                    if arm_rank == 0:
                        cur_sd_fp32 = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                        if swa_sum is None:
                            swa_sum = {k: v.clone() for k, v in cur_sd_fp32.items()}
                        else:
                            for k, v in cur_sd_fp32.items():
                                swa_sum[k].add_(v)
                        swa_n += 1
                        w_lin_cur = float(swa_n)
                        if swa_lin_sum is None:
                            swa_lin_sum = {k: v * w_lin_cur for k, v in cur_sd_fp32.items()}
                        else:
                            for k, v in cur_sd_fp32.items():
                                swa_lin_sum[k].add_(v, alpha=w_lin_cur)
                        swa_lin_wsum += w_lin_cur
                        if t_frac_post >= swa_tight_lo - 1e-6:
                            if swa_tight_sum is None:
                                swa_tight_sum = {k: v.clone() for k, v in cur_sd_fp32.items()}
                            else:
                                for k, v in cur_sd_fp32.items():
                                    swa_tight_sum[k].add_(v)
                            swa_tight_n += 1
                        del cur_sd_fp32
                        if log_main:
                            print(
                                f"[{tag_m} swa] snap wide={swa_n}/{len(swa_targets)} tight={swa_tight_n} "
                                f"at step={step} t={elapsed_s:.1f}s frac={t_frac_post:.3f}",
                                flush=True,
                            )
                    while swa_next_idx < len(swa_targets) and t_frac_post >= swa_targets[swa_next_idx]:
                        swa_next_idx += 1

                stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
                stop_now = stop_wall or (args.max_steps > 0 and step >= args.max_steps)

                if log_main and (step == 1 or (step % (args.log_every * (2 if screen_mode else 1)) == 0) or stop_now):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = time.perf_counter() - t_loop0
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"[{tag_m}] step={step:5d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} dp={model.drop_p:.3f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                if stop_now:
                    prim_tokens_prev += loader.prim_bins_consumed(stage_steps) * cur_T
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

                if cur_stage_idx + 1 < len(stages) and t_frac_post >= cur_end_frac:
                    if args.max_steps == 0 and not near_boundary:
                        if arm_rank == 0:
                            ctrl_t[0] = float(time.perf_counter() - t_loop0)
                        if arm_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_post = elapsed_s / max(1.0, budget_s)
                    if t_frac_post >= cur_end_frac:
                        prim_tokens_prev += loader.prim_bins_consumed(stage_steps) * cur_T
                        ep_next, frac_next = loader.cursor_state(stage_steps)
                        stg_dt = max(1e-6, elapsed_s - stage_start_s)
                        prev_step_s = stg_dt / max(1, stage_steps)
                        stage_log.append({
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "steps": stage_steps,
                            "end_s": round(elapsed_s, 2),
                            "step_s": round(prev_step_s, 5),
                            "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                            "handoff": (int(ep_next), round(float(frac_next), 4)),
                        })
                        loader.stop()
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        sn_t0 = min(0.98, float(t_frac_post))
                        sn_t1 = min(1.0, float(cur_end_frac))
                        if args.max_steps > 0:
                            est_sn_steps = max(1, int(round(max(1, args.max_steps - step) * ((sn_t1 - sn_t0) / max(1e-6, 1.0 - sn_t0)))))
                        else:
                            rem_wall_s = max(1.0, (budget_s * sn_t1) - elapsed_s)
                            est_sn_steps = max(8, int(round(rem_wall_s / max(1e-3, 1.05 * prev_step_s))))
                        sn_ex_sched = _make_stage_extra_sched(sn_t0, sn_t1, est_sn_steps)
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, arm_rank, arm_world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(arm_cfg["orphan_damp"]), orphan_prefix=int(args.orphan_prefix),
                            prev_d128_mmap=prev_d128_mmap, exact_orphan_damp=bool(arm_cfg["exact_orphan_damp"]),
                            extra_pool=extra_pool, extra_sched=sn_ex_sched,
                            ctx_warmup=int(arm_cfg["ctx_warmup"]), multi_win_cap=int(arm_cfg["multi_win_cap"]),
                        )
                        if log_main:
                            print(
                                f"[{tag_m} stage->{cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if (m_idx + 1 >= len(member_specs)) and extra_pool is not None:
                extra_pool.stop()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = float(time.perf_counter() - t_loop0)

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model.drop_p = 0.0
            model.eval()
            row_nu_final = opt.sync_fp32_to_model()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

            swa_info = {"enabled": bool(args.swa), "snaps": 0, "picked": "final"}
            has_swa_t = torch.tensor(
                [
                    1 if (arm_rank == 0 and swa_sum is not None and swa_n >= 2) else 0,
                    1 if (arm_rank == 0 and swa_tight_sum is not None and swa_tight_n >= 1) else 0,
                ],
                dtype=torch.int32, device=device,
            )
            if arm_ddp:
                dist.broadcast(has_swa_t, src=0)
            has_wide_swa = int(has_swa_t[0].item()) == 1
            has_tight_swa = int(has_swa_t[1].item()) == 1
            best_cal_bpb = None
            if has_wide_swa and len(cal_texts) > 0:
                cand_sds_cpu = {}
                _swa_prep_err = [None]
                if arm_rank == 0:
                    try:
                        final_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        for k, v in final_sd_cpu.items():
                            swa_sum[k].add_(v.float())
                        swa_n += 1
                        if swa_lin_sum is not None:
                            w_lin_fin = float(swa_n)
                            for k, v in final_sd_cpu.items():
                                swa_lin_sum[k].add_(v.float(), alpha=w_lin_fin)
                            swa_lin_wsum += w_lin_fin
                        if has_tight_swa and swa_tight_sum is not None:
                            for k, v in final_sd_cpu.items():
                                swa_tight_sum[k].add_(v.float())
                            swa_tight_n += 1

                        def _make_hyperball_blend(sum_dict: dict, count_n: float, alpha: float) -> dict:
                            sd_out = {}
                            inv_cnt = 1.0 / max(1e-8, float(count_n))
                            for k, vf in final_sd_cpu.items():
                                avg_swa = sum_dict[k] * inv_cnt
                                w_cur = (1.0 - alpha) * vf.float() + alpha * avg_swa
                                # Hyperball Frobenius norm reprojection for 2D MuonH & AdamH (lm_head) matrices (prevents chord shrinkage!)
                                if vf.ndim == 2 and vf.is_floating_point() and ("embed" not in k):
                                    n_avg = float(w_cur.norm().item())
                                    n_fin = float(vf.float().norm().item())
                                    if n_avg > 1e-8 and n_fin > 1e-8:
                                        w_cur = w_cur * (n_fin / n_avg)
                                sd_out[k] = w_cur.to(vf.dtype)
                            return sd_out

                        cand_sds_cpu["final"] = final_sd_cpu
                        cand_sds_cpu["wide_50"] = _make_hyperball_blend(swa_sum, swa_n, 0.50)
                        cand_sds_cpu["wide_70"] = _make_hyperball_blend(swa_sum, swa_n, 0.70)
                        cand_sds_cpu["wide_100"] = _make_hyperball_blend(swa_sum, swa_n, 1.00)
                        del swa_sum
                        swa_sum = None
                        if swa_lin_sum is not None and swa_lin_wsum > 0.0:
                            cand_sds_cpu["lin_100"] = _make_hyperball_blend(swa_lin_sum, swa_lin_wsum, 1.00)
                            del swa_lin_sum
                            swa_lin_sum = None
                        if has_tight_swa and swa_tight_sum is not None:
                            cand_sds_cpu["tight_75"] = _make_hyperball_blend(swa_tight_sum, swa_tight_n, 0.75)
                            cand_sds_cpu["tight_100"] = _make_hyperball_blend(swa_tight_sum, swa_tight_n, 1.00)
                            del swa_tight_sum
                            swa_tight_sum = None
                    except Exception as e:
                        traceback.print_exc()
                        _swa_prep_err[0] = repr(e)
                if arm_ddp:
                    dist.broadcast_object_list(_swa_prep_err, src=0)
                if _swa_prep_err[0] is not None:
                    if log_main:
                        print(f"[{tag_m} swa_warn] fallback to final: {_swa_prep_err[0]}", flush=True)
                    best_cal_bpb, best_u_syn, best_u_cpy = eval_static_pack_bpb(
                        model, cal_eval_pack, rope_cos_m, rope_sin_m, device, arm_ddp
                    )
                    swa_info = {"enabled": False, "error": _swa_prep_err[0], "picked": "final"}
                else:
                    arm_order = ["wide_50", "wide_70", "wide_100", "lin_100"] + (["tight_75", "tight_100"] if has_tight_swa else [])
                    bpb_final, u_syn_fin, u_cpy_fin = eval_static_pack_bpb(
                        model, cal_eval_pack, rope_cos_m, rope_sin_m, device, arm_ddp
                    )
                    arms = [("final", bpb_final, u_syn_fin, u_cpy_fin)]
                    for arm_name in arm_order:
                        if arm_rank == 0:
                            model.load_state_dict(cand_sds_cpu[arm_name])
                        if arm_ddp:
                            for t_p in model.state_dict().values():
                                dist.broadcast(t_p, src=0)
                        model._ws_dirty = True
                        bpb_arm, u_syn_arm, u_cpy_arm = eval_static_pack_bpb(
                            model, cal_eval_pack, rope_cos_m, rope_sin_m, device, arm_ddp
                        )
                        arms.append((arm_name, bpb_arm, u_syn_arm, u_cpy_arm))

                    best_arm, best_bpb, best_u_syn, best_u_cpy = min(arms, key=lambda x: x[1])
                    if best_arm != "final" and best_bpb >= bpb_final - 1e-5:
                        best_arm, best_bpb, best_u_syn, best_u_cpy = "final", bpb_final, u_syn_fin, u_cpy_fin
                    last_loaded = arm_order[-1]
                    if best_arm != last_loaded:
                        if arm_rank == 0:
                            model.load_state_dict(cand_sds_cpu[best_arm])
                        if arm_ddp:
                            for t_p in model.state_dict().values():
                                dist.broadcast(t_p, src=0)
                        model._ws_dirty = True
                    if arm_rank == 0:
                        cand_sds_cpu.clear()
                    best_cal_bpb = best_bpb
                    arm_dict = {f"bpb_{nm}": round(val, 6) for (nm, val, _, _) in arms}
                    swa_info = {
                        "enabled": True,
                        "snaps_wide": int(swa_n) if arm_rank == 0 else 0,
                        "snaps_tight": int(swa_tight_n) if arm_rank == 0 else 0,
                        **arm_dict,
                        "delta": round(best_bpb - bpb_final, 6),
                        "picked": best_arm,
                    }
                    if log_main:
                        arm_str = " ".join(f"{nm}={val:.5f}" for (nm, val, _, _) in arms)
                        print(
                            f"[{tag_m} swa_select] wide={swa_n} tight={swa_tight_n} {arm_str} "
                            f"(delta={best_bpb - bpb_final:+.5f}) -> picked={best_arm}",
                            flush=True,
                        )
            elif cal_eval_pack.get("tot_bytes", 0.0) > 0.0:
                best_cal_bpb, best_u_syn, best_u_cpy = eval_static_pack_bpb(
                    model, cal_eval_pack, rope_cos_m, rope_sin_m, device, arm_ddp
                )
            else:
                best_u_syn = best_u_cpy = 0.0

            # Zero-FLOP Post-SWA Folded lm_head Inverse-Temperature Calibration (single-member static models)
            head_temp_info = {"enabled": False, "picked_tau": 1.0, "delta": 0.0}
            if bool(args.fold_head_temp) and len(member_specs) == 1 and cal_eval_pack.get("tot_bytes", 0.0) > 0.0:
                best_cal_bpb, best_u_syn, best_u_cpy, head_temp_info = calibrate_folded_head_temp(
                    model, cal_eval_pack, rope_cos_m, rope_sin_m, device, arm_ddp, arm_rank=arm_rank
                )
                if log_main:
                    print(
                        f"[{tag_m} head_temp] base={head_temp_info['base_bpb']:.5f} "
                        f"picked={head_temp_info['picked_bpb']:.5f} tau={head_temp_info['picked_tau']:.2f} "
                        f"(delta={head_temp_info['delta']:+.5f}, {head_temp_info['cal_s']:.2f}s)",
                        flush=True,
                    )

            # Group B Memorization-Gap Probe: unseen-repo holdout BPB vs seen-train sessions BPB (with synth/copy split)
            mem_probe_info = {}
            if best_cal_bpb is not None and train_probe_pack.get("tot_bytes", 0.0) > 0.0:
                train_seen_bpb, s_syn_fin, s_cpy_fin = eval_static_pack_bpb(
                    model, train_probe_pack, rope_cos_m, rope_sin_m, device, arm_ddp
                )
                mem_gap = best_cal_bpb - train_seen_bpb
                approx_passes = float(total_tokens) / exp_epoch_toks_m
                mem_probe_info = {
                    "train_seen_bpb": round(train_seen_bpb, 6),
                    "unseen_holdout_bpb": round(best_cal_bpb, 6),
                    "mem_gap_bpb": round(mem_gap, 6),
                    "seen_synth_bpb": round(s_syn_fin, 6),
                    "seen_copy_bpb": round(s_cpy_fin, 6),
                    "unseen_synth_bpb": round(best_u_syn, 6),
                    "unseen_copy_bpb": round(best_u_cpy, 6),
                    "copy_gap_bpb": round(best_u_cpy - s_cpy_fin, 6),
                    "synth_gap_bpb": round(best_u_syn - s_syn_fin, 6),
                    "approx_passes": round(approx_passes, 3),
                }
                if log_main:
                    print(
                        f"[{tag_m} mem_probe] passes~={approx_passes:.2f} "
                        f"train_seen={train_seen_bpb:.5f}(syn={s_syn_fin:.5f},cp={s_cpy_fin:.5f}) "
                        f"unseen_holdout={best_cal_bpb:.5f}(syn={best_u_syn:.5f},cp={best_u_cpy:.5f}) "
                        f"mem_gap={mem_gap:+.5f}(syn_gap={best_u_syn - s_syn_fin:+.5f},cp_gap={best_u_cpy - s_cpy_fin:+.5f})",
                        flush=True,
                    )

            # Materialize compile-away surface embeddings losslessly into standard embed.weight (0 inference ops)
            model.fold_surface_rows()

            del opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

            trunk_fisher = None
            if args.dyn_eval and not screen_mode:
                trunk_fisher = estimate_trunk_fisher(
                    model, ctok, toks, offs, holdout_set, T_final,
                    start_layer=max(0, m_layers - 1),
                    n_docs=(2 if smoke_mode else int(args.trunk_fisher_docs)),
                    chunk=(min(128, int(args.trunk_fisher_chunk)) if smoke_mode else int(args.trunk_fisher_chunk)),
                    device=device, rank=rank, world=world, use_ddp=use_ddp, seed=m_seed,
                )

            w_file = f"model_{m_idx}.pt" if len(member_specs) > 1 else "model.pt"
            hf_file = f"head_fisher_{m_idx}.pt" if len(member_specs) > 1 else "head_fisher.pt"
            tf_file = f"trunk_fisher_{m_idx}.pt" if len(member_specs) > 1 else "trunk_fisher.pt"
            saved_cpu_sd = None
            saved_hf_cpu = None
            if screen_mode:
                saved_cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                saved_hf_cpu = head_fisher.detach().cpu().clone()
            else:
                _save_err = [None]
                if rank == 0:
                    try:
                        os.makedirs(args.out, exist_ok=True)
                        torch.save(model.state_dict(), os.path.join(args.out, w_file))
                        torch.save(head_fisher.cpu(), os.path.join(args.out, hf_file))
                        if trunk_fisher is not None:
                            torch.save(trunk_fisher, os.path.join(args.out, tf_file))
                    except Exception as e:
                        traceback.print_exc()
                        _save_err[0] = repr(e)
                if use_ddp:
                    dist.broadcast_object_list(_save_err, src=0)
                if _save_err[0] is not None:
                    raise RuntimeError(f"rank-0 checkpoint save failed: {_save_err[0]}")

            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            m_summary = {
                "name": m_name,
                "rank": int(rank),
                "arm_cfg": dict(arm_cfg),
                "selection": dict(sel_stats),
                "unseen_bpb": round(float(best_cal_bpb), 6) if best_cal_bpb is not None else None,
                "model": mcfg,
                "weights": w_file,
                "head_fisher": hf_file,
                "trunk_fisher": tf_file if trunk_fisher is not None else "",
                "steps": int(step),
                "total_tokens": int(total_tokens),
                "primary_tokens": int(prim_tokens_prev),
                "extra_tokens": int(max(0, total_tokens - prim_tokens_prev)),
                "primary_passes": round(float(prim_tokens_prev) / exp_epoch_toks_m, 4),
                "extra_role_gate": int(bool(args.extra_role_gate)),
                "extra_pool_stats": (
                    {
                        "docs_r0": int(extra_pool.docs_produced),
                        "toks_r0": int(extra_pool.toks_produced),
                        "holdout_skipped_r0": int(extra_pool.holdout_skipped),
                        "dup_skipped_r0": int(extra_pool.dup_skipped),
                    }
                    if extra_pool is not None else {}
                ),
                "train_loop_s": round(t_train_done, 3),
                "mean_step_s": round(mean_step_s, 5),
                "tokens_per_s": int(round(overall_tok_s)),
                "swa": swa_info,
                "head_temp": head_temp_info,
                "mem_probe": mem_probe_info,
                "milestones": milestone_log,
                "step_milestones": step_milestone_log,
                "stages": stage_log,
            }
            if screen_mode:
                m_summary["_cpu_sd"] = saved_cpu_sd
                m_summary["_hf_cpu"] = saved_hf_cpu
            del model, head_fisher, trunk_fisher
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
            if device.type == "cuda":
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()
            return m_summary

        member_records = []
        eff_reserve_s = min(float(args.post_reserve_s), 0.35 * max(0.0, eff_total_budget_s))
        for m_idx, m_spec in enumerate(member_specs):
            if args.max_steps == 0 and eff_total_budget_s > 0.0:
                rem_shares = sum(max(1e-6, float(s.get("share", 1.0))) for s in member_specs[m_idx:])
                cur_share = max(1e-6, float(m_spec.get("share", 1.0)))
                per_m_overhead_s = 70.0 * float(max(0, len(member_specs) - 1 - m_idx))
                b_ctrl = torch.zeros(1, dtype=torch.float32, device=device)
                if rank == 0:
                    elapsed_wall = float(time.perf_counter() - t_wall0)
                    avail_train_s = max(
                        30.0, (eff_total_budget_s - eff_reserve_s - per_m_overhead_s) - elapsed_wall
                    )
                    b_ctrl[0] = float(max(15.0, avail_train_s * (cur_share / rem_shares)))
                if use_ddp:
                    dist.broadcast(b_ctrl, src=0)
                m_spec = dict(m_spec, train_seconds=float(b_ctrl.item()))
            member_records.append(_train_one_member(m_idx, m_spec))

        screen_8arm_results = None
        if screen_mode:
            if use_ddp:
                dist.barrier()
            rec_self = member_records[0]
            arm_rec_clean = {
                k: v for k, v in rec_self.items() if k not in ("model", "_cpu_sd", "_hf_cpu")
            }
            if use_ddp:
                gathered_arms = [None for _ in range(world)]
                dist.all_gather_object(gathered_arms, arm_rec_clean)
            else:
                gathered_arms = [arm_rec_clean]

            def _arm_sort_key(a_rec: dict):
                ub = a_rec.get("unseen_bpb")
                return (float(ub) if ub is not None else 1e9, int(a_rec.get("rank", 0)))

            winner_arm = min(gathered_arms, key=_arm_sort_key)
            winner_rank = int(winner_arm["rank"])
            ctrl_arm = gathered_arms[0]
            ctrl_ub = ctrl_arm.get("unseen_bpb")
            if rank == 0:
                print("\n=== [screen_8arm] EQUAL-STEP / EQUAL-TOKEN MILESTONE COMPARISON ===", flush=True)
                all_s_tgts = sorted({
                    int(sm["target_step"])
                    for ar in gathered_arms
                    for sm in ar.get("step_milestones", [])
                })
                for s_tgt in all_s_tgts:
                    c_sm = next((x for x in ctrl_arm.get("step_milestones", []) if int(x["target_step"]) == s_tgt), None)
                    c_su = float(c_sm["unseen_bpb"]) if c_sm is not None else None
                    parts_s = []
                    for ar in gathered_arms:
                        a_sm = next((x for x in ar.get("step_milestones", []) if int(x["target_step"]) == s_tgt), None)
                        if a_sm is not None:
                            du = (float(a_sm["unseen_bpb"]) - c_su) if c_su is not None else 0.0
                            parts_s.append(
                                f"{ar['name']}:u={a_sm['unseen_bpb']:.5f}({du:+.5f},"
                                f"syn={a_sm['unseen_synth_bpb']:.4f},cp={a_sm['unseen_copy_bpb']:.4f},"
                                f"gap={a_sm['mem_gap_bpb']:+.4f},p={a_sm['passes']:.2f})"
                            )
                    tok_m_s = c_sm["tokens_M"] if c_sm is not None else 0.0
                    print(f"[step={s_tgt} tok={tok_m_s:.1f}M] " + " | ".join(parts_s), flush=True)

                print("\n=== [screen_8arm] EQUAL-WALL-TIME POST-SWA LEADERBOARD ===", flush=True)
                for ar in sorted(gathered_arms, key=_arm_sort_key):
                    ub = ar.get("unseen_bpb")
                    du = (float(ub) - float(ctrl_ub)) if (ub is not None and ctrl_ub is not None) else 0.0
                    mp = ar.get("mem_probe", {})
                    sw = ar.get("swa", {})
                    print(
                        f"  r{ar['rank']} {ar['name']:15s} unseen={ub if ub is not None else -1.0:.5f} "
                        f"(vs_ctrl={du:+.5f}) syn={mp.get('unseen_synth_bpb', 0.0):.5f} "
                        f"cp={mp.get('unseen_copy_bpb', 0.0):.5f} seen={mp.get('train_seen_bpb', 0.0):.5f} "
                        f"gap={mp.get('mem_gap_bpb', 0.0):+.5f} cp_gap={mp.get('copy_gap_bpb', 0.0):+.5f} "
                        f"steps={ar['steps']} passes={mp.get('approx_passes', 0.0):.2f} swa={sw.get('picked', 'none')}",
                        flush=True,
                    )
                print(
                    f"=== [screen_8arm WINNER] r{winner_rank}:{winner_arm['name']} "
                    f"unseen_bpb={winner_arm.get('unseen_bpb')} ===\n",
                    flush=True,
                )

            if rank == winner_rank:
                os.makedirs(args.out, exist_ok=True)
                torch.save(rec_self["_cpu_sd"], os.path.join(args.out, rec_self["weights"]))
                torch.save(rec_self["_hf_cpu"], os.path.join(args.out, rec_self["head_fisher"]))
            rec_self.pop("_cpu_sd", None)
            rec_self.pop("_hf_cpu", None)
            if use_ddp:
                dist.barrier()

            member_records = [
                {
                    **winner_arm,
                    "model": rec_self["model"],
                    "weights": rec_self["weights"],
                    "head_fisher": rec_self["head_fisher"],
                    "trunk_fisher": "",
                }
            ]
            sel_stats = winner_arm.get("selection", sel_stats)
            screen_8arm_results = {
                "winner_rank": winner_rank,
                "winner_name": winner_arm["name"],
                "winner_unseen_bpb": winner_arm.get("unseen_bpb"),
                "ctrl_unseen_bpb": ctrl_ub,
                "sub_eff_M": round(sub_eff_toks / 1e6, 3),
                "arms": gathered_arms,
            }

        def _has_post_time(min_rem_s: float) -> bool:
            if args.max_steps > 0 or eff_total_budget_s <= 0.0:
                return True
            ok_t = torch.zeros(1, dtype=torch.int32, device=device)
            if rank == 0:
                rem_w = eff_total_budget_s - float(time.perf_counter() - t_wall0)
                ok_t[0] = 1 if rem_w >= float(min_rem_s) else 0
            if use_ddp:
                dist.broadcast(ok_t, src=0)
            return int(ok_t.item()) == 1

        # 10. Reload lightweight BF16 eval models ONLY when K > 1 or post-training modules are enabled
        need_post_eval = (len(member_records) > 1) or bool(
            args.dyn_eval or args.use_pointer or args.use_rendercopy or args.use_temp_mix
        )
        models_eval = []
        head_fishers = []
        trunk_fishers = []
        if need_post_eval:
            for rec in member_records:
                mk = M.MHGAU(rec["model"]).to(device)
                mk.load_state_dict(
                    torch.load(os.path.join(args.out, rec["weights"]), map_location=device, weights_only=True)
                )
                mk.eval()
                models_eval.append(mk)
                head_fishers.append(
                    torch.load(os.path.join(args.out, rec["head_fisher"]), map_location=device, weights_only=True)
                )
                tf_p = os.path.join(args.out, rec["trunk_fisher"]) if rec["trunk_fisher"] else ""
                trunk_fishers.append(
                    torch.load(tf_p, map_location="cpu", weights_only=True) if (tf_p and os.path.isfile(tf_p)) else None
                )
            ens_w, ens_tau, ens_beta_geo, ens_mix_info = calibrate_ensemble_mix(
                models_eval, ctok, cal_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
            )
        else:
            ens_w, ens_tau, ens_beta_geo, ens_mix_info = [1.0], [1.0], 0.0, {"status": "single_member"}

        # Stage 1b: Joint Ensemble Zero-Staleness Last-SwiGLU / 2TS / 3TS-Head TTA Calibration
        # (Run BEFORE Pointer fitting so SessionPointer trains on exact post-TTA probabilities!)
        dyn_cfg = {"enabled": False, "mode": "head", "lr_head": 0.0}
        dyn_info = {"status": "disabled"}
        if args.dyn_eval and _has_post_time(420.0):
            dyn_cfg, dyn_info = calibrate_ensemble_tta_with_pointer(
                models_eval, ctok, head_fishers, trunk_fishers, ens_w, ens_tau, None, cal_texts,
                seq_len=T_final, dyn_chunk=args.dyn_chunk,
                device=device, rank=rank, world=world, use_ddp=use_ddp,
                smoke_mode=smoke_mode,
            )
        elif args.dyn_eval:
            dyn_info = {"status": "skipped_wall_guard"}

        # Stage 2: Fit Post-TTA 2-Head Dual-Depth 6-View 10-Order `<eos>`-Isolated SessionPointer
        use_dual_depth = bool(args.dual_depth)
        ptr_heads = int(args.ptr_heads)
        ptr_head_dim = int(args.ptr_head_dim)
        ptr_norm_chunk = int(member_records[0]["model"]["hidden"])
        ptr_in_dim = sum(int(rec["model"]["hidden"]) for rec in member_records) * (2 if use_dual_depth else 1)

        pointer = None
        ptr_info = {"status": "disabled"}
        ptr_file = "pointer_ens.pt" if len(member_records) > 1 else "pointer.pt"
        if args.use_pointer and _has_post_time(320.0):
            t_ptr0 = time.perf_counter()
            members_m_tta = [
                M._M(mk, ctok, device, T_final, dyn_cfg=dyn_cfg, head_fisher=hfk, trunk_fisher=tfk, pointer=None)
                for mk, hfk, tfk in zip(models_eval, head_fishers, trunk_fishers)
            ]
            pointer, ptr_info = FP.fit(
                members_m_tta, ctok, toks, cats_mmap, offs, tagger, rank, world, args.seed,
                holdout=cal_eval_docs, out=args.out,
                ptr_fit_docs=ptr_fit_docs,
                n_iters=(4 if smoke_mode else int(args.ptr_iters)),
                ens_w=ens_w, ens_tau=ens_tau, save_name=ptr_file,
                dual_depth=use_dual_depth, n_heads=ptr_heads, head_dim=ptr_head_dim,
            )
            del members_m_tta
            if pointer is not None:
                cau_ptr = verify_ens_causality(
                    models_eval, ctok, device, T_final, dyn_cfg, head_fishers, trunk_fishers,
                    ens_w, ens_tau, pointer, sample_ids=None, rc_bonus=None, dual_depth=use_dual_depth,
                    beta_geo=ens_beta_geo,
                )
                ptr_info["causal_diff"] = round(float(cau_ptr), 8)
                if cau_ptr > 1e-4:
                    if rank == 0:
                        print(f"[pointer] REJECTED by causality check diff={cau_ptr:.6g}!", flush=True)
                        p_rm = os.path.join(args.out, ptr_file)
                        if os.path.isfile(p_rm):
                            os.remove(p_rm)
                    pointer = None
                    ptr_info["keep"] = False
            if rank == 0:
                print(f"[pointer] done in {time.perf_counter() - t_ptr0:.2f}s info={ptr_info}", flush=True)
        elif args.use_pointer:
            ptr_info = {"status": "skipped_wall_guard"}

        # Stage 3: `<eos>`-Safe RenderCopy+User+t2 Bonus Residual on top of (Ensemble + TTA + Post-TTA Pointer)
        rc_bonus = None
        rc_info = {"status": "disabled"}
        rc_file = "rendercopy_ens.pt" if len(member_records) > 1 else "rendercopy.pt"
        if args.use_rendercopy and ptr_fit_docs and cal_texts and _has_post_time(260.0):
            rc_fit_lim = 4 if smoke_mode else max(16, int(args.rc_fit_docs))
            rc_fit_texts = []
            for d_i in ptr_fit_docs[:rc_fit_lim]:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                rc_fit_texts.append(s_txt)
            rc_bonus, rc_info = fit_ensemble_rendercopy(
                models_eval, ctok, head_fishers, trunk_fishers, ens_w, ens_tau, pointer, dyn_cfg,
                fit_texts=rc_fit_texts, val_texts=cal_texts,
                seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                out_dir=args.out, save_name=rc_file, smoke_mode=smoke_mode,
                dual_depth=use_dual_depth,
            )
        elif args.use_rendercopy:
            rc_info = {"status": "skipped_wall_guard"}

        # Stage 4: Strictly-Gated Post-Stack Causal Temperature / Bayesian Fixed-Share Confidence Mixing
        temp_cfg = {"name": "identity", "mode": "none"}
        temp_info = {"status": "disabled"}
        if args.use_temp_mix and cal_texts and _has_post_time(220.0):
            temp_cfg, temp_info = calibrate_post_stack_temp(
                models_eval, ctok, head_fishers, trunk_fishers, ens_w, ens_tau, pointer, rc_bonus, dyn_cfg,
                val_texts=cal_texts, seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                smoke_mode=smoke_mode, dual_depth=use_dual_depth,
            )
        elif args.use_temp_mix:
            temp_info = {"status": "skipped_wall_guard"}

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            if len(member_records) > 1:
                ens_out = {
                    "seq_len": T_final,
                    "tokenizer_path": tok_src_path,
                    "ens_w": ens_w,
                    "ens_tau": ens_tau,
                    "ens_beta_geo": ens_beta_geo,
                    "dual_depth": use_dual_depth,
                    "ptr_heads": ptr_heads,
                    "ptr_head_dim": ptr_head_dim,
                    "ptr_in_dim": ptr_in_dim,
                    "ptr_norm_chunk": ptr_norm_chunk,
                    "pointer": (ptr_file if pointer is not None else ""),
                    "rc_bonus": (rc_file if rc_bonus is not None else ""),
                    "temp_cfg": temp_cfg,
                    "dyn_eval": dyn_cfg,
                    "members": [
                        {
                            "name": rec["name"],
                            "model": rec["model"],
                            "weights": rec["weights"],
                            "head_fisher": rec["head_fisher"],
                            "trunk_fisher": rec["trunk_fisher"],
                            "dyn_eval": dyn_cfg,
                        }
                        for rec in member_records
                    ],
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "selection": sel_stats,
                        "members": [
                            {k: v for k, v in rec.items() if k != "model"}
                            for rec in member_records
                        ],
                        "ensemble_mix": ens_mix_info,
                        "dyn_calibration": dyn_info,
                        "pointer": ptr_info,
                        "rendercopy": rc_info,
                        "temp_calibration": temp_info,
                    },
                }
                with open(os.path.join(args.out, "ensemble.json"), "w", encoding="utf-8") as f:
                    json.dump(ens_out, f, indent=2)
                print(
                    f"[done ENSEMBLE K={len(member_records)}] wall={time.perf_counter()-t_wall0:.1f}s "
                    f"ens_mix={ens_mix_info} dyn_cal={dyn_info} ptr={ptr_info} rc={rc_info} temp={temp_info} dyn_cfg={dyn_cfg}",
                    flush=True,
                )
            else:
                rec0 = member_records[0]
                cfg_out = {
                    "model": rec0["model"],
                    "tokenizer_path": tok_src_path,
                    "dual_depth": use_dual_depth,
                    "ptr_heads": ptr_heads,
                    "ptr_head_dim": ptr_head_dim,
                    "ptr_in_dim": ptr_in_dim,
                    "ptr_norm_chunk": ptr_norm_chunk,
                    "pointer": (ptr_file if pointer is not None else ""),
                    "rc_bonus": (rc_file if rc_bonus is not None else ""),
                    "temp_cfg": temp_cfg,
                    "dyn_eval": dyn_cfg,
                    "train_summary": {
                        "steps": rec0["steps"],
                        "total_tokens": rec0["total_tokens"],
                        "train_loop_s": rec0["train_loop_s"],
                        "mean_step_s": rec0["mean_step_s"],
                        "tokens_per_s": rec0["tokens_per_s"],
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "stages": rec0["stages"],
                        "swa": rec0["swa"],
                        "head_temp": rec0.get("head_temp", {}),
                        "mem_probe": rec0.get("mem_probe", {}),
                        "milestones": rec0.get("milestones", []),
                        "step_milestones": rec0.get("step_milestones", []),
                        "selection": sel_stats,
                        "screen_8arm": screen_8arm_results,
                        "dyn_calibration": dyn_info,
                        "pointer": ptr_info,
                        "rendercopy": rc_info,
                        "temp_calibration": temp_info,
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done SINGLE] wall={time.perf_counter()-t_wall0:.1f}s "
                    f"swa={rec0['swa']} head_temp={rec0.get('head_temp', {})} mem_probe={rec0.get('mem_probe', {})} "
                    f"dyn_cal={dyn_info} ptr={ptr_info} rc={rc_info} temp={temp_info}",
                    flush=True,
                )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_pool is not None:
            extra_pool.stop()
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
