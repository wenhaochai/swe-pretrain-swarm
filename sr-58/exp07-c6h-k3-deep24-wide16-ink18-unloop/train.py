"""Group [B] Zero-Eval-Cost Anti-Memorization Trainer (`sr-26/exp04-dualsurf-roweq-static-900s`):
Compile-Away 4-Channel `DualSurface` (`InSurface` + `SurfHead` + Composed `TF-MTP-{2,3}`)
+ `RowEq-AdamH` Private-Slice Norm Equalization + `CtxHomoConj` (`<tool_args>`-Safe Escape Co-Supervision)
+ `Unbiased-MTP` + Frobenius `Sphere-SWA` + Seen-vs-Unseen `<tool_args>` Memorization-Gap Curve.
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
from atomic_tagger import AtomicThinkMixin
from bpe_buffer import worker_encoder
import cuda_kernels as CK
import extra_stream as ES
import inkling_leg as IL
import inkling_model as IM
import lexical as LEX
import model as M
import optim_zero1 as OZ
from source_bytes import PackedBytes
from work_split import token_bounds

# KNOWN_FAILURES.md Item 7: raise Inductor/Dynamo cache limits for multi-leg cross-family runs
try:
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64
except Exception:
    pass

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
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--repo_norm_q", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + Lossless SystemBodyMacro
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--use_sys_macro", type=int, default=1)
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
    # Group [B] Zero-Eval-Cost Anti-Memorization Controls (`0.000s` inference overhead)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--drop_head", type=float, default=0.03)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--fball_head_final_scale", type=float, default=0.85)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.85)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=3.0)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--head_temp_cal", type=int, default=1, help="Zero-FLOP folded 1/tau* lm_head temperature calibration (sr-19 nanotb/241)")
    ap.add_argument("--val_docs", type=int, default=48)
    ap.add_argument("--seen_eval_docs", type=int, default=0)
    ap.add_argument("--eval_milestones", type=str, default="")
    ap.add_argument("--target_train_wall", type=float, default=20850.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    # K=3 Cross-Family Pure-Static Bayes Probability-Mixture Ensemble ([C][6h]: MHGAU-24L + MHGAU-16L-4xMLP + Inkling2Mini-12L/24v)
    ap.add_argument("--num_legs", type=int, default=3)
    ap.add_argument("--leg_archs", type=str, default="mhgau,mhgau,inkling2")
    ap.add_argument("--leg_fracs", type=str, default="0.34,0.31,0.35")
    ap.add_argument("--leg1_frac", type=float, default=0.50)
    ap.add_argument("--leg2_layers", type=int, default=16)
    ap.add_argument("--leg2_mlp_dim", type=int, default=4096)
    ap.add_argument("--leg2_lr_mult", type=float, default=1.0)
    ap.add_argument("--leg2_window_schedule", type=str, default="512,1024,2048,4096,8192,-1")
    ap.add_argument("--leg2_rope_theta", type=float, default=500000.0)
    ap.add_argument("--leg2_seed_delta", type=int, default=7919)
    ap.add_argument("--leg3_seed_delta", type=int, default=16127)
    # Fast 5-Kernel-Fused True-RelLag Unlooped 18Lx1p Inkling 2 Mini Leg Controls (Owner 08:00, 10:00, 15:40 UTC Directives)
    ap.add_argument("--ink_hidden", type=int, default=1280)
    ap.add_argument("--ink_inter", type=int, default=3584)
    ap.add_argument("--ink_layers", type=int, default=18)
    ap.add_argument("--ink_heads", type=int, default=20)
    ap.add_argument("--ink_kv_heads", type=int, default=5)
    ap.add_argument("--ink_head_dim", type=int, default=64)
    ap.add_argument("--ink_d_rel", type=int, default=16)
    ap.add_argument("--ink_rel_extent", type=int, default=1024)
    ap.add_argument("--ink_sliding_window", type=int, default=1024)
    ap.add_argument("--ink_loop_start", type=int, default=12)
    ap.add_argument("--ink_loop_end", type=int, default=18)
    ap.add_argument("--ink_loop_passes", type=int, default=1)
    ap.add_argument("--ink_attn_res_block", type=int, default=6)
    ap.add_argument("--ink_sublayer_scale", type=int, default=0)
    ap.add_argument("--ink_post_attn_scale", type=float, default=2.0)
    ap.add_argument("--ink_post_mlp_scale", type=float, default=0.5)
    ap.add_argument("--ink_use_smear", type=int, default=1)
    ap.add_argument("--ink_lexmix_mode", type=str, default="boundary8")
    ap.add_argument("--ink_lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--ink_lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--ink_lr_mult", type=float, default=1.0)
    ap.add_argument("--ink_lr", type=float, default=0.020)
    ap.add_argument("--ink_adam_lr", type=float, default=0.008)
    ap.add_argument("--ink_wd_emb", type=float, default=0.04)
    ap.add_argument("--ink_cooldown_start", type=float, default=0.78)
    ap.add_argument("--ink_aux_fade_start", type=float, default=0.58)
    ap.add_argument("--ink_role_anneal_start", type=float, default=0.68)
    ap.add_argument("--ink_min_lr_ratio", type=float, default=0.015)
    ap.add_argument("--ink_swa_start", type=float, default=0.85)
    ap.add_argument("--ink_pema_start", type=float, default=0.78)
    ap.add_argument("--ink_swa_snaps", type=int, default=16)
    ap.add_argument("--ink_pema_updates", type=int, default=32)
    ap.add_argument("--ink_mtp_weight", type=float, default=0.14)
    ap.add_argument("--ink_stage1_end", type=float, default=0.22)
    ap.add_argument("--ink_grad_accum", type=int, default=1)
    ap.add_argument("--ink_emb_drop", type=float, default=0.02)
    ap.add_argument("--ink_mlp_drop", type=float, default=0.02)
    ap.add_argument("--ink_head_drop", type=float, default=0.03)
    ap.add_argument("--ink_loop_drop_path", type=float, default=0.02)
    ap.add_argument("--ink_fball_scale", type=float, default=1.0)
    ap.add_argument("--ink_fball_head_scale", type=float, default=0.85)
    ap.add_argument("--ink_fball_emb_scale", type=float, default=0.0)
    # Zero-Idle Async Curated `/data/train/extra/` Streaming + OpenHandsNorm + WSD Cooldown Anneal
    ap.add_argument("--extra_subsets", type=str, default="b4,b3,b1,a,c8,c12,c11")
    ap.add_argument("--extra_mix_prob", type=float, default=0.55)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.80)
    ap.add_argument("--extra_oh_norm", type=int, default=1)
    ap.add_argument("--extra_py_stride", type=int, default=2)
    ap.add_argument("--extra_shard_toks", type=int, default=10000000)
    ap.add_argument("--extra_max_toks_per_sub", type=int, default=800000000)
    ap.add_argument("--extra_poll_every", type=int, default=32)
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
    use_sys_macro: bool = True,
    extra_root: str = "",
    extra_subdirs=(),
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

    # Lossless SystemBodyMacro discovery on `--data/train` AND `--data/train/extra` prefixes
    # (~2,200-9,500-char boilerplate system prompts -> 1 macro token each; stripped from BPE chunks!)
    bodies = []
    if use_sys_macro:
        body_counts = collections.Counter()
        sys_hdr = M.SYSTEM_HEADER
        hdr_len = len(sys_hdr)
        eot_s = "<|eot_id|>"
        for idx in cand_idxs[:min(128, len(cand_idxs))]:
            slo_b, shi_b = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi_b - slo_b <= 8:
                continue
            s_pre, _, _ = src_dec.decode_body(src_toks, slo_b, min(shi_b, slo_b + 3072))
            if s_pre.startswith(sys_hdr):
                end_e = s_pre.find(eot_s, hdr_len, hdr_len + 32780)
                if end_e >= hdr_len + 64:
                    body_sb = s_pre[hdr_len:end_e]
                    if len(body_sb) <= 32768 and all(st not in body_sb for st in specials):
                        body_counts[body_sb] += 1
        if extra_root and os.path.isdir(extra_root) and extra_subdirs:
            import gzip
            bos_lit = "<|begin_of_text|>"
            for sub in extra_subdirs:
                gz_path = os.path.join(extra_root, str(sub), "sessions.jsonl.gz")
                if not os.path.isfile(gz_path):
                    continue
                try:
                    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f_gz:
                        for l_i, line in enumerate(f_gz):
                            if l_i >= 24:
                                break
                            try:
                                tx = json.loads(line).get("text") or ""
                            except Exception:
                                continue
                            st_off = len(bos_lit) if tx.startswith(bos_lit) else 0
                            if tx.startswith(sys_hdr, st_off):
                                b0 = st_off + hdr_len
                                b1 = tx.find(eot_s, b0, b0 + 32780)
                                if b1 >= b0 + 128:
                                    body_sb = tx[b0:b1]
                                    if len(body_sb) <= 32768 and all(st not in body_sb for st in specials):
                                        body_counts[body_sb] += 1
                except Exception:
                    pass
        bodies = [b for b, cnt in body_counts.most_common(16) if cnt >= 2]

    chunks = []
    for s in texts:
        sc = s
        for body_sb in bodies:
            if body_sb in sc:
                sc = sc.replace(body_sb, "\n")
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

    system_bodies = {}
    for b in bodies:
        system_bodies[b] = nxt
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
        system_bodies=system_bodies,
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
    # Cause N6/N8 safeguard: cap /dev/shm usage strictly to <= 512 MiB; multi-GB retokenized corpora go to /tmp!
    need = int(est_bytes * 2.6) + (2 << 30)
    cands = [tempfile.gettempdir(), fallback_parent]
    if int(est_bytes * 2.6) <= (384 << 20):
        cands.insert(0, "/dev/shm")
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
                    arg_spans = []
                    empty_tc_spans = []
                    for m in ARGS_B.finditer(b_raw, pos):
                        if m.group(1).strip() == b"{}":
                            empty_tc_spans.append((m.start(), m.end()))
                        else:
                            arg_spans.append((m.start(1), m.end(1)))
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if empty_tc_spans:
                        es_arr = np.array([x[0] for x in empty_tc_spans], dtype=np.int64)
                        ee_arr = np.array([x[1] for x in empty_tc_spans], dtype=np.int64)
                        je = np.searchsorted(es_arr, last_b, side="right") - 1
                        is_emp = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                        body_cat[is_emp] = 1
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
        # Scope antecedent search strictly to `[w_lo, w_hi)` so `pos > 0` slices never tag out-of-window copies as `cat=7`.
        w_lo = max(0, int(c_lo))
        w_hi = min(n_ids, int(c_hi))
        arg_pos = np.flatnonzero(full_cat[w_lo:w_hi] == 6) + w_lo
        arg_pos = arg_pos[arg_pos >= (w_lo + 1)]
        if len(arg_pos) > 0 and (w_hi - w_lo) >= 2:
            ids64 = np.asarray(ids_no_eos[w_lo:w_hi], dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
            i_arg = (arg_pos - w_lo) - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, (w_hi - w_lo) + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(w_hi - w_lo, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[w_lo:w_hi]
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
    repo_norm_q: bool = False,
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
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`)."""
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
        extra_pool=None,
        extra_prob_box=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.extra_pool = extra_pool
        self.extra_prob_box = extra_prob_box
        self._extra_rng = np.random.default_rng((int(data_seed), 49157, int(rank), int(T)))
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
                p_ex = float(self.extra_prob_box[0]) if (self.extra_prob_box is not None and self.extra_pool is not None and self.extra_pool.has_shards()) else 0.0
                for j in range(self.bl):
                    if p_ex > 0.0 and float(self._extra_rng.random()) < p_ex:
                        ids_1d, cats_1d, elig_1d = self.extra_pool.sample_bin_arrays(T)
                    else:
                        b_idx = int(self._perm[base + j])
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


def _enumerate_scored_windows(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    docs_list: list,
    T: int,
    eos_id: int,
) -> list:
    """Pre-enumerates scored `(doc_pos, doc, slo_w, shi_w, score_from)` windows containing `<tool_args>`,
    sorted longest-first (`KNOWN_FAILURES.md` Item 2) so `windows[rank::world]` balances work across all GPUs.
    """
    S = max(1, int(T) // 2)
    wins = []
    for doc_pos, doc in enumerate(docs_list):
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            score_from = max(1, prev_hi - lo)
            cats_sl = cats[slo + lo + score_from : slo + hi]
            if len(cats_sl) > 0 and np.any((cats_sl == 6) | (cats_sl == 7)):
                wins.append((hi - lo, doc_pos, int(doc), slo + lo, slo + hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    wins.sort(key=lambda x: (-x[0], x[1], x[3]))
    return wins


def _eval_model_hidden(
    model,
    ids: torch.Tensor,
    eos_id: int,
    eot_id,
    rope=None,
    bf16_layer_views=None,
    w_ve_all_leaf=None,
) -> torch.Tensor:
    if getattr(model, "_is_inkling2", False):
        cu_ink, mx_ink = IM.doc_boundaries(ids[None], eos_id)
        with IM.eager_blocks():
            return model.hidden(ids, cu_ink, max(1, mx_ink))
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
    sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
    return model.hidden(
        ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
        log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
        sink_local=sl,
        bf16_layer_views=bf16_layer_views,
        w_ve_all_leaf=w_ve_all_leaf,
    )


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
    """Exact window-sharded `<tool_args>` BPB (`cats in {6, 7}`) supporting both `MHGAU` and `Inkling2Mini`."""
    docs_list = list(eval_docs)
    if not docs_list:
        return 99.0, 0
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
        is_ink = getattr(model, "_is_inkling2", False)
        rope = None if is_ink else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
        eot_id = ctok.token_to_id("<|eot_id|>")
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens

        if head_weight is not None:
            W = head_weight
        elif getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t()

        wins = _enumerate_scored_windows(toks, cats, offs, docs_list, T, eos_id)
        my_wins = wins[rank::world]
        tot_nll = 0.0
        tot_bytes = 0
        for _, _, _, w_slo, w_shi, score_from in my_wins:
            ids_np = np.asarray(toks[w_slo:w_shi], dtype=np.int64)
            cats_np = np.asarray(cats[w_slo:w_shi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            ids = torch.from_numpy(ids_np).to(device)
            h = _eval_model_hidden(model, ids, eos_id, eot_id, rope, bf16_layer_views, w_ve_all_leaf)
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
                lse = torch.logsumexp(logits, dim=-1)
                nll = lse - logits.gather(1, tc[:, None])[:, 0]
                tot_nll += float(nll.sum().item())
            tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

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


def calibrate_head_temperature(
    model,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
) -> dict:
    """Single-pass window-sharded 1D head-temperature calibration on unseen `val_eval_docs` (`MHGAU` & `Inkling2Mini`)."""
    taus = [0.84, 0.88, 0.91, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.09, 1.12, 1.16, 1.20, 1.25, 1.32]
    idx_one = taus.index(1.00)
    docs_list = list(eval_docs)
    if not docs_list:
        return {"enabled": False, "tau_star": 1.0, "bpb_1": 99.0, "bpb_star": 99.0, "delta_bpb": 0.0, "val_bytes": 0}
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    t0 = time.perf_counter()
    try:
        T = int(model.c["seq_len"])
        is_ink = getattr(model, "_is_inkling2", False)
        rope = None if is_ink else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
        eot_id = ctok.token_to_id("<|eot_id|>")
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens

        if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t()

        inv_taus = [1.0 / t for t in taus]
        nll_sums = torch.zeros(len(taus), dtype=torch.float64, device=device)
        tot_bytes = 0
        wins = _enumerate_scored_windows(toks, cats, offs, docs_list, T, eos_id)
        my_wins = wins[rank::world]
        with torch.no_grad():
            for _, _, _, w_slo, w_shi, score_from in my_wins:
                ids_np = np.asarray(toks[w_slo:w_shi], dtype=np.int64)
                cats_np = np.asarray(cats[w_slo:w_shi], dtype=np.uint8)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if not np.any(arg_mask):
                    continue
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                ids = torch.from_numpy(ids_np).to(device)
                h = _eval_model_hidden(model, ids, eos_id, eot_id, rope)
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
                    tgt_z = logits.gather(1, tc[:, None])[:, 0]
                    for ti, inv_t in enumerate(inv_taus):
                        if inv_t == 1.0:
                            lse = torch.logsumexp(logits, dim=-1)
                            nll_sums[ti] += (lse - tgt_z).sum().to(torch.float64)
                        else:
                            lse = torch.logsumexp(logits * inv_t, dim=-1)
                            nll_sums[ti] += (lse - tgt_z * inv_t).sum().to(torch.float64)
                tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

        stats = torch.cat([nll_sums, torch.tensor([float(tot_bytes)], dtype=torch.float64, device=device)])
        if world > 1 and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        all_bytes = int(round(float(stats[-1].item())))
        if all_bytes <= 0:
            return {"enabled": False, "tau_star": 1.0, "bpb_1": 99.0, "bpb_star": 99.0, "delta_bpb": 0.0, "val_bytes": 0}
        bpbs = [float(stats[i].item()) / (math.log(2.0) * float(all_bytes)) for i in range(len(taus))]
        bpb_1 = bpbs[idx_one]
        best_i = int(np.argmin(bpbs))
        tau_star = float(taus[best_i]) if (bpbs[best_i] < bpb_1 - 1e-4) else 1.0
        bpb_star = float(bpbs[best_i]) if tau_star != 1.0 else bpb_1
        return {
            "enabled": True,
            "tau_star": round(tau_star, 4),
            "bpb_1": round(bpb_1, 6),
            "bpb_star": round(bpb_star, 6),
            "delta_bpb": round(bpb_star - bpb_1, 6),
            "val_bytes": all_bytes,
            "cal_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        if was_training:
            model.train()


def _simplex_grid(k: int, step: float = 0.05, min_w: float = 0.15) -> list[list[float]]:
    """Generates exact `k`-simplex weight vectors with `w_i >= min_w` on a discrete `step` lattice."""
    units = max(2, int(round(1.0 / step)))
    min_u = max(0, min(units // max(1, k), int(round(min_w * units))))
    out = []

    def _rec(idx: int, rem: int, cur: list[int]):
        if idx == k - 1:
            if rem >= min_u:
                out.append([(u / float(units)) for u in (cur + [rem])])
            return
        max_here = rem - min_u * (k - 1 - idx)
        for u in range(min_u, max_here + 1):
            _rec(idx + 1, rem - u, cur + [u])

    _rec(0, units, [])
    unif = [1.0 / float(k)] * k
    if unif not in out:
        out.append(unif)
    return out


@torch.no_grad()
def calibrate_k_ensemble(
    models: list,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs: list,
    rank: int,
    world: int,
) -> dict:
    """Window-sharded cross-family (`MHGAU` + `Inkling2Mini`) Bayes probability-mixture calibration for arbitrary `K >= 2`.

    Collects compact `[N_arg, K, |taus|]` target-token log-probabilities (`~2 MB` total across all ranks) and fits
    simplex weights (`w_k >= 0.15`) + residual per-leg temperatures `tau_k` with a 50/50 OOS `fit / check` doc gate
    across `{uniform, w_only, tau_only, joint}` so ensemble calibration NEVER overfits.
    """
    K = len(models)
    assert K >= 2
    unif_w = [round(1.0 / float(K), 6) for _ in range(K)]
    unif_w[-1] = round(1.0 - sum(unif_w[:-1]), 6)
    docs_list = list(eval_docs)
    if not docs_list:
        return {
            "enabled": False, "mode": "uniform_empty", "weights": unif_w, "taus": [1.0] * K,
            "leg_bpbs": [99.0] * K, "bpb_uniform": 99.0, "bpb_ens": 99.0, "val_bytes": 0,
        }
    taus = [0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10, 1.15]
    inv_taus = [1.0 / t for t in taus]
    n_t = len(taus)
    idx_t1 = taus.index(1.00)
    device = models[0].embed.weight.device
    for m in models:
        m.eval()
    t0 = time.perf_counter()

    T = min(int(m.c["seq_len"]) for m in models)
    ropes = [
        None if getattr(m, "_is_inkling2", False)
        else M.rope_tables(T, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    use_fp32_mm = (device.type == "cuda")
    W_ts = []
    for m in models:
        W = m.lm_head.weight
        W_ts.append(W.to(torch.bfloat16).t().contiguous() if use_fp32_mm else W.float().t().contiguous())

    wins = _enumerate_scored_windows(toks, cats, offs, docs_list, T, eos_id)
    my_wins = wins[rank::world]
    lp_chunks = []
    byte_chunks = []
    check_chunks = []

    for _, doc_pos, _, w_slo, w_shi, score_from in my_wins:
        ids_np = np.asarray(toks[w_slo:w_shi], dtype=np.int64)
        cats_np = np.asarray(cats[w_slo:w_shi], dtype=np.uint8)
        arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
        if not np.any(arg_mask):
            continue
        q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
        ids = torch.from_numpy(ids_np).to(device)
        hs = [_eval_model_hidden(m, ids, eos_id, eot_id, ropes[k]) for k, m in enumerate(models)]
        q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
        tgt = ids.index_select(0, q_ix + 1)
        n_q = len(q_pos_np)
        lp_win = np.empty((n_q, K, n_t), dtype=np.float32)
        for c0 in range(0, n_q, 512):
            c1 = min(n_q, c0 + 512)
            qc = q_ix[c0:c1]
            tc = tgt[c0:c1]
            for k in range(K):
                hq = hs[k].index_select(0, qc)
                if use_fp32_mm:
                    z = torch.mm(hq.to(torch.bfloat16), W_ts[k], out_dtype=torch.float32)
                else:
                    z = hq.float() @ W_ts[k]
                zt = z.gather(1, tc[:, None])[:, 0]
                for ti, inv_t in enumerate(inv_taus):
                    if inv_t == 1.0:
                        lp_t = zt - torch.logsumexp(z, dim=-1)
                    else:
                        lp_t = zt * inv_t - torch.logsumexp(z * inv_t, dim=-1)
                    lp_win[c0:c1, k, ti] = lp_t.detach().cpu().numpy()
        lp_chunks.append(lp_win)
        byte_chunks.append(np.asarray(pb_lens[ids_np[q_pos_np + 1]], dtype=np.int32))
        check_chunks.append(np.full(n_q, (doc_pos % 2 == 1), dtype=bool))

    if lp_chunks:
        loc_pkg = (np.concatenate(lp_chunks, axis=0), np.concatenate(byte_chunks, axis=0), np.concatenate(check_chunks, axis=0))
    else:
        loc_pkg = (np.zeros((0, K, n_t), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=bool))

    if world > 1 and dist.is_initialized():
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, loc_pkg)
    else:
        gathered = [loc_pkg]

    res_pkg = None
    if rank == 0:
        try:
            lp_all = np.concatenate([g[0] for g in gathered if len(g[0]) > 0], axis=0) if any(len(g[0]) > 0 for g in gathered) else np.zeros((0, K, n_t), dtype=np.float32)
            b_all = np.concatenate([g[1] for g in gathered if len(g[1]) > 0], axis=0) if len(lp_all) > 0 else np.zeros((0,), dtype=np.int32)
            chk_all = np.concatenate([g[2] for g in gathered if len(g[2]) > 0], axis=0) if len(lp_all) > 0 else np.zeros((0,), dtype=bool)
            all_bytes = int(b_all.sum())
            if all_bytes <= 0 or len(lp_all) == 0:
                res_pkg = {
                    "enabled": False, "mode": "uniform_no_bytes", "weights": unif_w, "taus": [1.0] * K,
                    "leg_bpbs": [99.0] * K, "bpb_uniform": 99.0, "bpb_ens": 99.0, "val_bytes": 0,
                }
            else:
                p_all = np.exp(np.clip(lp_all.astype(np.float64), -80.0, 0.0))  # [N_arg, K, n_t]
                has_split = bool(np.any(chk_all) and np.any(~chk_all))
                fit_m = (~chk_all) if has_split else np.ones(len(lp_all), dtype=bool)
                chk_m = chk_all if has_split else np.ones(len(lp_all), dtype=bool)
                fit_denom = max(1.0, float(b_all[fit_m].sum()) * math.log(2.0))
                chk_denom = max(1.0, float(b_all[chk_m].sum()) * math.log(2.0))
                all_denom = max(1.0, float(all_bytes) * math.log(2.0))

                def _bpb_of(w_vec, t_idxs, mask_arr, denom_val: float) -> float:
                    p_mix = np.zeros(int(mask_arr.sum()), dtype=np.float64)
                    for k_i in range(K):
                        wk = float(w_vec[k_i])
                        if wk > 0.0:
                            p_mix += wk * p_all[mask_arr, k_i, int(t_idxs[k_i])]
                    return float(-np.log(np.maximum(p_mix, 1e-30)).sum() / denom_val)

                leg_bpbs = []
                for k_i in range(K):
                    ek = [1.0 if j == k_i else 0.0 for j in range(K)]
                    leg_bpbs.append(_bpb_of(ek, [idx_t1] * K, np.ones(len(lp_all), dtype=bool), all_denom))

                t1_vec = [idx_t1] * K
                w_unif = [1.0 / float(K)] * K
                bpb_unif_all = _bpb_of(w_unif, t1_vec, np.ones(len(lp_all), dtype=bool), all_denom)
                bpb_unif_chk = _bpb_of(w_unif, t1_vec, chk_m, chk_denom)

                # Candidate 1: w_only on simplex (`w_k >= 0.15`)
                w_grid = _simplex_grid(K, step=0.05, min_w=(0.15 if K <= 4 else 0.10))
                best_w_only = min(w_grid, key=lambda wv: _bpb_of(wv, t1_vec, fit_m, fit_denom))

                # Candidate 2: tau_only (coordinate descent / exact for small K) with uniform weights
                best_t_only = list(t1_vec)
                for _ in range(3):
                    for k_i in range(K):
                        best_ti = min(
                            range(n_t),
                            key=lambda ti: _bpb_of(w_unif, best_t_only[:k_i] + [ti] + best_t_only[k_i + 1 :], fit_m, fit_denom),
                        )
                        best_t_only[k_i] = int(best_ti)

                # Candidate 3: joint alternating `(w, tau)` optimization on `fit_m`
                best_w_j = list(best_w_only)
                best_t_j = list(best_t_only)
                for _ in range(3):
                    for k_i in range(K):
                        best_ti = min(
                            range(n_t),
                            key=lambda ti: _bpb_of(best_w_j, best_t_j[:k_i] + [ti] + best_t_j[k_i + 1 :], fit_m, fit_denom),
                        )
                        best_t_j[k_i] = int(best_ti)
                    best_w_j = min(w_grid, key=lambda wv: _bpb_of(wv, best_t_j, fit_m, fit_denom))

                cands = [
                    ("uniform", w_unif, t1_vec),
                    ("w_only", best_w_only, t1_vec),
                    ("tau_only", w_unif, best_t_only),
                    ("joint", best_w_j, best_t_j),
                ]
                chosen_mode, chosen_w, chosen_t = "uniform", w_unif, t1_vec
                best_chk = bpb_unif_chk
                mode_chk_scores = {}
                for m_name, wv, tv in cands:
                    sc_chk = _bpb_of(wv, tv, chk_m, chk_denom)
                    mode_chk_scores[m_name] = round(sc_chk, 6)
                    if m_name != "uniform" and sc_chk < best_chk - 1e-4:
                        best_chk = sc_chk
                        chosen_mode, chosen_w, chosen_t = m_name, wv, tv

                w_norm = [round(float(x), 6) for x in chosen_w]
                w_norm[-1] = round(1.0 - sum(w_norm[:-1]), 6)
                t_stars = [round(float(taus[int(ti)]), 4) for ti in chosen_t]
                bpb_ens_all = _bpb_of(w_norm, chosen_t, np.ones(len(lp_all), dtype=bool), all_denom)
                res_pkg = {
                    "enabled": True,
                    "mode": chosen_mode,
                    "weights": w_norm,
                    "taus": t_stars,
                    "leg_bpbs": [round(x, 6) for x in leg_bpbs],
                    "bpb_uniform": round(bpb_unif_all, 6),
                    "bpb_ens": round(bpb_ens_all, 6),
                    "delta_vs_best_leg": round(bpb_ens_all - min(leg_bpbs), 6),
                    "delta_vs_uniform": round(bpb_ens_all - bpb_unif_all, 6),
                    "oos_check_bpbs": mode_chk_scores,
                    "val_bytes": all_bytes,
                    "cal_s": round(time.perf_counter() - t0, 2),
                }
        except Exception as _exc_cal:
            traceback.print_exc()
            res_pkg = {
                "enabled": False, "mode": f"fallback:{_exc_cal}", "weights": unif_w, "taus": [1.0] * K,
                "leg_bpbs": [99.0] * K, "bpb_uniform": 99.0, "bpb_ens": 99.0, "val_bytes": 0,
            }

    if world > 1 and dist.is_initialized():
        box = [res_pkg]
        dist.broadcast_object_list(box, src=0)
        res_pkg = box[0]
    return res_pkg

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
        args.data,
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
            use_sys_macro=bool(args.use_sys_macro),
            extra_root=os.path.join(train_dir, "extra"),
            extra_subdirs=("a", "b1", "b3", "b4", "c8", "c11", "c12"),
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


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    extra_streamer = None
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

        holdout_repos_canon = set()
        train_res1_repos_canon = set()
        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.try_join(
                    max_wait_s=(0.05 if smoke_small else 4.0), force_kill=False
                )
                meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                ptr_fit_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_ptr_fit, k_val_eval, args.seed, args.seq_len
                )
                res_arr_m, repos_m, _ = active_meta
                for d_i in train_excl_set:
                    if 0 <= int(d_i) < len(repos_m) and repos_m[int(d_i)]:
                        holdout_repos_canon.add(ES.canon_repo_key(repos_m[int(d_i)]))
                for d_i in range(len(repos_m)):
                    if int(res_arr_m[d_i]) == 1 and repos_m[d_i]:
                        train_res1_repos_canon.add(ES.canon_repo_key(repos_m[d_i]))

                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    repo_norm_q=bool(args.repo_norm_q),
                )
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                )
            except Exception as _exc_plan:
                traceback.print_exc()
                n_d = len(offs)
                plan_pkg = (
                    np.zeros(n_d, dtype=np.int64), 1, 1, [], [], [],
                    np.ones(n_d, dtype=np.float64), np.zeros(n_d, dtype=np.int64),
                    {"plan_fallback": str(_exc_plan)}, 0.0, "fallback", False,
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        seen_eval_docs = pick_seen_eval_docs(offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len)
        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        # 4b. Zero-Idle Async Curated `/data/train/extra/` Streamer (0.0s GPU startup wait!)
        extra_pool = ES.ExtraShardPool(
            rank=rank, seed=args.seed + 31337, bos_id=ctok.bos_id, eos_id=ctok.eos_id, ctx_warmup=args.ctx_warmup
        )
        extra_prob_box = [0.0]
        extra_subs = [s.strip() for s in str(args.extra_subsets).split(",") if s.strip()]
        extra_root = os.path.join(args.data, "train", "extra")
        if not os.path.isdir(extra_root):
            extra_root = os.path.join(args.data, "extra")
        if rank == 0 and extra_subs and float(args.extra_mix_prob) > 0.0 and os.path.isdir(extra_root):
            try:
                oh_sys_block = ES.extract_openhands_sys_block(src_toks, src_offs, src_dec)
                extra_streamer = ES.ExtraShardStreamer(
                    extra_root=extra_root,
                    subsets=extra_subs,
                    tok_path=os.path.join(args.out, "custom_tok.json"),
                    holdout_repos=holdout_repos_canon,
                    train_res1_repos=train_res1_repos_canon,
                    oh_sys_block=oh_sys_block,
                    oh_norm=bool(args.extra_oh_norm),
                    only_res1=True,
                    require_think=True,
                    py_stride=int(args.extra_py_stride),
                    shard_toks=int(args.extra_shard_toks),
                    max_toks_per_subset=int(args.extra_max_toks_per_sub),
                )
            except Exception:
                traceback.print_exc()
                extra_streamer = None

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x 16 (524K)
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                B3 = B_final * 2
            else:
                T1 = max(128, T_final // 4)
                B1 = B_final * 2
                T2 = max(256, T_final // 2)
                B2 = B_final
                T3 = T_final
                B3 = B_final
            raw_stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            raw_stages = [(T_final, B_final, 2.0)]

        # Cap per-microbatch local tokens at `max(T_final, (B_final // world) * T_final)` (32,768 on 8xH100)
        # via exact gradient accumulation (`B_eff = B_micro * ga`). Avoids 79.22 GiB H100 OOM on Stage 3
        # (`T=32768, B=16 -> B_micro=8, ga=2`) across both 32L Leg 0 (~59.9 GiB) and 20L Leg 1 (~43.4 GiB).
        max_local_micro_toks = max(T_final, (B_final // world) * T_final)
        stages = []
        for (T_s, B_s, end_f) in raw_stages:
            B_m, ga_s = B_s, 1
            while (B_m // world) * T_s > max_local_micro_toks and (B_m % (2 * world) == 0):
                B_m //= 2
                ga_s *= 2
            stages.append((T_s, B_m, ga_s, end_f))

        max_local_toks = max((B_m // world) * T_s for (T_s, B_m, _, _) in stages)

        # Build K-leg Cross-Family pure-static ensemble specification ([C][6h]: MHGAU-24L + MHGAU-16L-4xMLP + Inkling2Mini-12L/24v)
        n_legs_req = max(1, int(args.num_legs))
        raw_archs = [a.strip().lower() for a in str(args.leg_archs).split(",") if a.strip()]
        if not raw_archs:
            raw_archs = ["mhgau"]
        while len(raw_archs) < n_legs_req:
            raw_archs.append(raw_archs[-1])
        leg_archs = raw_archs[:n_legs_req]

        if n_legs_req == 1:
            leg_fracs = [1.0]
        elif n_legs_req == 2 and str(args.leg_fracs).count(",") != 1:
            f0 = max(0.2, min(0.8, float(args.leg1_frac)))
            leg_fracs = [f0, 1.0 - f0]
        else:
            parsed_f = [max(0.05, float(x.strip())) for x in str(args.leg_fracs).split(",") if x.strip()]
            if len(parsed_f) != n_legs_req:
                parsed_f = [1.0 / float(n_legs_req)] * n_legs_req
            f_sum = max(1e-9, sum(parsed_f))
            leg_fracs = [x / f_sum for x in parsed_f]

        seed_deltas = [0, int(args.leg2_seed_delta), int(args.leg3_seed_delta)]
        while len(seed_deltas) < n_legs_req:
            seed_deltas.append(seed_deltas[-1] + 9973)

        leg_specs = []
        mhgau_seen = 0
        for l_idx in range(n_legs_req):
            arch_i = leg_archs[l_idx]
            seed_i = int(args.seed) + int(seed_deltas[l_idx])
            frac_i = float(leg_fracs[l_idx])
            if arch_i == "inkling2":
                _ink_vis = int(args.ink_layers) + max(0, int(args.ink_loop_end) - int(args.ink_loop_start)) * max(0, int(args.ink_loop_passes) - 1)
                leg_specs.append({
                    "arch": "inkling2",
                    "name": f"leg{l_idx}_inkling2_{args.ink_layers}L_{_ink_vis}v_D{args.ink_hidden}",
                    "layers": int(args.ink_layers),
                    "hidden": int(args.ink_hidden),
                    "inter": int(args.ink_inter),
                    "heads": int(args.ink_heads),
                    "kv_heads": int(args.ink_kv_heads),
                    "head_dim": int(args.ink_head_dim),
                    "d_rel": int(args.ink_d_rel),
                    "rel_extent": int(args.ink_rel_extent),
                    "sliding_window": int(args.ink_sliding_window),
                    "loop_start": int(args.ink_loop_start),
                    "loop_end": int(args.ink_loop_end),
                    "loop_num_passes": int(args.ink_loop_passes),
                    "attn_res_block": int(args.ink_attn_res_block),
                    "sublayer_scale": bool(args.ink_sublayer_scale),
                    "post_attn_scale_init": float(args.ink_post_attn_scale),
                    "post_mlp_scale_init": float(args.ink_post_mlp_scale),
                    "seed": seed_i,
                    "frac": frac_i,
                })
            else:
                if mhgau_seen == 0:
                    L_m, mlp_m, ws_m, lrm_m, rt_m, tag_m = int(args.layers), int(args.mlp_dim), str(args.window_schedule), float(args.lr_mult), float(args.rope_theta), "deep"
                else:
                    L_m, mlp_m, ws_m, lrm_m, rt_m, tag_m = int(args.leg2_layers), int(args.leg2_mlp_dim), str(args.leg2_window_schedule), float(args.leg2_lr_mult), float(args.leg2_rope_theta), "widemlp"
                mhgau_seen += 1
                leg_specs.append({
                    "arch": "mhgau",
                    "name": f"leg{l_idx}_mhgau_{L_m}L_{tag_m}",
                    "layers": L_m,
                    "mlp_dim": mlp_m,
                    "lr_mult": lrm_m,
                    "window_schedule": ws_m,
                    "rope_theta": rt_m,
                    "seed": seed_i,
                    "frac": frac_i,
                })

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        post_legs_reserve_s = (2.0 if smoke_small else 45.0) if len(leg_specs) > 1 else (1.0 if smoke_small else 7.5)
        train_wall_deadline = (
            max(20.0, float(args.target_train_wall) - post_legs_reserve_s)
            if args.target_train_wall > 0.0
            else float("inf")
        )
        total_budget_s = (
            min(max(20.0, raw_budget_s - post_legs_reserve_s), train_wall_deadline)
            if math.isfinite(raw_budget_s) or math.isfinite(train_wall_deadline)
            else float("inf")
        )

        leg_results = []
        dyn_cfg = {"enabled": False, "lr_head": 0.0}

        for leg_idx, leg_spec in enumerate(leg_specs):
            try:
                torch._dynamo.reset()
            except Exception:
                pass
            rem_frac_sum = max(1e-6, sum(float(s["frac"]) for s in leg_specs[leg_idx:]))
            rem_share = 1.0 if leg_idx == len(leg_specs) - 1 else min(1.0, float(leg_spec["frac"]) / rem_frac_sum)
            now_wall = time.perf_counter() - t_wall0
            now_t = torch.tensor([now_wall], dtype=torch.float64, device=device)
            if use_ddp:
                dist.broadcast(now_t, src=0)
            now_wall = float(now_t.item())
            leg_wall_deadline = (
                now_wall + max(10.0, train_wall_deadline - now_wall) * rem_share
                if math.isfinite(train_wall_deadline)
                else float("inf")
            )

            if leg_spec["arch"] == "inkling2":
                lr_ink = IL.run_inkling_leg(
                    leg_idx=leg_idx,
                    leg_spec=leg_spec,
                    num_legs=len(leg_specs),
                    args=args,
                    ctok=ctok,
                    tagger=tagger,
                    toks=toks,
                    cats_mmap=cats_mmap,
                    offs=offs,
                    shard_of=shard_of,
                    eff_shards=eff_shards,
                    sess_hashes=sess_hashes,
                    p_inc=p_inc,
                    repo_ids=repo_ids,
                    train_excl_set=train_excl_set,
                    val_eval_docs=val_eval_docs,
                    seen_eval_docs=seen_eval_docs,
                    sel_stats=sel_stats,
                    probe_counts=probe_counts,
                    w_tc_shell=w_tc_shell,
                    w_reply=w_reply,
                    anneal_min=anneal_min,
                    extra_pool=extra_pool,
                    extra_prob_box=extra_prob_box,
                    extra_streamer=extra_streamer,
                    extra_subs=extra_subs,
                    t_wall0=t_wall0,
                    leg_wall_deadline=leg_wall_deadline,
                    total_budget_s=total_budget_s,
                    raw_budget_s=raw_budget_s,
                    device=device,
                    rank=rank,
                    world=world,
                    use_ddp=use_ddp,
                    StageLoaderCls=StageLoader,
                    GoldenEpochResamplerCls=GoldenEpochResampler,
                    pack_epoch_sharded_bins_fn=pack_epoch_sharded_bins,
                    eval_docs_bpb_fn=eval_docs_tool_args_bpb,
                    calibrate_head_temp_fn=calibrate_head_temperature,
                )
                leg_results.append(lr_ink)
                continue

            leg_layers = int(leg_spec["layers"])
            leg_mlp_dim = int(leg_spec["mlp_dim"])
            leg_lr_mult = float(leg_spec.get("lr_mult", args.lr_mult))
            leg_seed = int(leg_spec["seed"])
            leg_win_str = str(leg_spec["window_schedule"])
            torch.manual_seed(leg_seed)
            if leg_idx > 0:
                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=leg_seed + 777)
                extra_pool._rng = np.random.default_rng((leg_seed + 31337, 88123, rank))
            win_sched = [int(x.strip()) for x in leg_win_str.split(",") if x.strip()] if leg_win_str else None
            holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
            layer_windows = []
            for l_i in range(leg_layers):
                if win_sched:
                    w_raw = int(win_sched[l_i % len(win_sched)])
                    layer_windows.append(-1 if (w_raw < 0 or l_i == leg_layers - 1) else w_raw)
                else:
                    pat = args.window_pattern.upper()
                    is_long = (pat[l_i % len(pat)] == "L") or (l_i == leg_layers - 1)
                    layer_windows.append(-1 if is_long else int(args.short_window))

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                )

            epoch_cache = {}
            for (T_s, _, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            # 6. Build Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW U-GAU
            eot_id_tok = ctok.token_to_id("<|eot_id|>")
            eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
            mcfg = dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=leg_layers,
                hidden=args.hidden,
                mlp_dim=leg_mlp_dim,
                heads=args.heads,
                kv_heads=args.kv_heads,
                gate_groups=args.gate_groups,
                head_dim=args.head_dim,
                rope_dim=args.rope_dim,
                seq_len=T_final,
                short_window=args.short_window,
                window_pattern=args.window_pattern,
                window_schedule=win_sched,
                rope_theta=float(leg_spec.get("rope_theta", args.rope_theta)),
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
            model.reset_parameters(leg_seed)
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
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

            if not args.smem_ce and device.type == "cuda":
                CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

            if args.compile and device.type == "cuda":
                OZ.compile_optim_helpers()

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                wd_emb=float(args.wd_emb),
                head_row_eq=float(args.head_row_eq),
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, float(mcfg["rope_theta"]), device)

            # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer!
            use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
            mtp_cap = min(int(args.mtp_cap), max_local_toks)
            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(args.hidden, eps=mcfg["eps"]).to(device)
                mtp_mod.init_weights(leg_seed)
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

            # 10-Category LUTs (`0..8` + `9:args_copy_orphan` in rotated window prefixes `sf > 0`)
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
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0],
                dtype=torch.float32, device=device,
            )
            w_synth_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                dtype=torch.float32, device=device,
            )
            w_copy_lut = torch.tensor(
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

            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world,
                surf_rows=(model.head_surface_rows if args.use_surf_head else None),
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            base_scale = (512.0 / args.hidden) ** 0.5 * leg_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale
            head_works = []
            anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
            anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

            use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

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
                batches, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
                do_swa_snap: bool = False, do_pema_snap: bool = False, fball_head_scale: float = 1.0,
            ):
                mb_list = batches if isinstance(batches, list) else [batches]
                ga = len(mb_list)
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
                    + w7_cur * w_copy_lut
                )
                mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
                mtp_cap_mb = max(1, mtp_cap // max(1, ga))

                w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                w2_sum = torch.zeros((), dtype=torch.float32, device=device)
                w3_sum = torch.zeros((), dtype=torch.float32, device=device)
                mb_aux = []
                for batch_tuple in mb_list:
                    _, _, _, _, _, tgt, cat_tgt, valid = batch_tuple
                    vf = valid.to(torch.float32)
                    cat_idx = cat_tgt.long()
                    w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                    a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf
                    w_tot_sum = w_tot_sum + w_tot.sum()

                    if beta_conj_cur > 0.0:
                        raw_phi = phi_lut_gpu.index_select(0, tgt)
                        use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                        conj_tgt = torch.where(use_conj, raw_phi, -1)
                    else:
                        conj_tgt = None

                    idx2 = idx3 = w2_sel = w3_sel = None
                    if mtp_active:
                        N_loc = valid.shape[0]
                        if lam2_cur > 0.0 and N_loc >= 2:
                            valid2 = valid[:-1] & valid[1:]
                            vf2 = valid2.to(torch.float32)
                            w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2
                            k2 = min(mtp_cap_mb, N_loc - 1)
                            if args.unbiased_mtp:
                                idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                                w2_sel = w2_cand.index_select(0, idx2)
                            else:
                                w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                            w2_sum = w2_sum + w2_sel.sum()
                        if lam3_cur > 0.0 and N_loc >= 3:
                            valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                            vf3 = valid3.to(torch.float32)
                            w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3
                            k3 = min(mtp_cap_mb, N_loc - 2)
                            if args.unbiased_mtp:
                                idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False).indices
                                w3_sel = w3_cand.index_select(0, idx3)
                            else:
                                w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                            w3_sum = w3_sum + w3_sel.sum()
                    mb_aux.append((w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel))

                w_stats = torch.stack([w_tot_sum, w2_sum, w3_sum])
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

                loss_main_tot = torch.zeros((), dtype=torch.float32, device=device)
                for mb_idx, (batch_tuple, aux_tuple) in enumerate(zip(mb_list, mb_aux)):
                    ids, cu, mx, pos_ids, doc_keep, tgt, _, _ = batch_tuple
                    w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel = aux_tuple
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
                    if do_prof and mb_idx == ga - 1:
                        ev1.record()

                    h_ce = (
                        F.dropout(h, p=float(args.drop_head), training=True)
                        if (float(args.drop_head) > 0.0 and model.training)
                        else h
                    )
                    loss_main_mb = CK.FusedDenseBF16CE.apply(
                        h_ce, opt.head_act, tgt, w_tot, a_mask,
                        w_stats[0], (w_work if mb_idx == 0 else None), 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                        conj_tgt, beta_conj_cur, True, (mb_idx > 0), (mb_idx == ga - 1),
                    )
                    loss_main_tot = loss_main_tot + loss_main_mb.detach()

                    total_loss = loss_main_mb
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
                    if do_prof and mb_idx == ga - 1:
                        ev2.record()

                    total_loss.backward()
                    del h, total_loss, loss_main_mb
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
                    fball_head_scale=fball_head_scale,
                )
                if args.swa_enable and do_swa_snap and lr_cur > 0.0 and t_frac_cur >= float(args.swa_start):
                    opt.swa_update()
                if args.pema_enable and do_pema_snap and lr_cur > 0.0 and t_frac_cur >= float(args.pema_start):
                    opt.pema_update(gamma=float(args.pema_gamma))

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
                        f"[prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main_tot, st

            # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_m, ga_s)` shapes
            # Keep `init_sd` on CPU (~2.5 GiB VRAM freed during 32L warmup!)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            for s_i, (T_s, B_m, ga_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_m, rank, world, leg_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
                for _ in range(n_warm):
                    b_warm = [warm_loader.next(device) for _ in range(ga_s)]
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
            if device.type == "cuda":
                torch.cuda.empty_cache()

            cur_stage_idx = 0
            cur_T, cur_B_micro, cur_ga, cur_end_frac = stages[0]
            cur_B = cur_B_micro * cur_ga
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B_micro, rank, world, leg_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                extra_pool=extra_pool, extra_prob_box=extra_prob_box,
            )
            first_batches = [loader.next(device) for _ in range(cur_ga)]

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup][leg{leg_idx}] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"probe9={[int(x) for x in probe_counts.tolist()]} "
                    f"stages={[(t, bm, ga, e) for (t, bm, ga, e) in stages]} sel={sel_stats}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            lc_t = torch.zeros(2, dtype=torch.float64, device=device)
            if rank == 0:
                lc_t[0] = float(clock.total())
                lc_t[1] = time.perf_counter() - t_wall0
            if use_ddp:
                dist.broadcast(lc_t, src=0)
            leg_clock_start = float(lc_t[0].item())
            wall_at_leg_start = float(lc_t[1].item())
            rem_clk = max(10.0, total_budget_s - leg_clock_start) if math.isfinite(total_budget_s) else float("inf")
            rem_w_leg = max(10.0, leg_wall_deadline - wall_at_leg_start) if math.isfinite(leg_wall_deadline) else float("inf")
            if leg_idx == len(leg_specs) - 1:
                budget_s = min(rem_clk, rem_w_leg)
            else:
                budget_s = min(rem_clk * rem_share, rem_w_leg)
            milestone_steps = {int(x.strip()) for x in args.eval_milestones.split(",") if x.strip()}
            if smoke_small and args.max_steps > 0:
                milestone_steps = {max(1, int(args.max_steps) // 2)}
            post_cal_reserve_s = 3.5 if args.swa_enable else 0.5
            step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
            if rank == 0:
                print(
                    f"[clock][leg{leg_idx}] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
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
            ctrl_go_t = torch.zeros(2, dtype=torch.float64, device=device)
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            finalized_in_clock = False
            dyn_cfg = {"enabled": False, "lr_head": 0.0}
            swa_info = {"enabled": bool(args.swa_enable), "selected_alpha": 0.0, "swa_snapshots": 0}

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batches_cur = first_batches if step == 1 else [loader.next(device) for _ in range(cur_ga)]
                if step == 1:
                    first_batches = None

                clock.start()

                if args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                    est_tot = elapsed_s + avg_dt
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

                # Non-blocking DDP-safe poll for newly committed `/data/train/extra/` shards + WSD anneal
                if extra_subs and float(args.extra_mix_prob) > 0.0 and (step % max(1, int(args.extra_poll_every)) == 0):
                    new_sh = []
                    if rank == 0 and extra_streamer is not None:
                        try:
                            new_sh = extra_streamer.poll_new_shards()
                        except Exception:
                            traceback.print_exc()
                            new_sh = []
                    if use_ddp:
                        sh_box = [new_sh]
                        dist.broadcast_object_list(sh_box, src=0)
                        new_sh = sh_box[0]
                    if new_sh:
                        added = extra_pool.mount_shards(new_sh)
                        if rank == 0 and added > 0:
                            print(
                                f"[extra_mount] step={step} +{added} shards -> total_shards={extra_pool.n_shards} "
                                f"docs={extra_pool.total_docs} toks={extra_pool.total_toks/1e6:.1f}M "
                                f"subsets={sorted(extra_pool.subset_keys)}",
                                flush=True,
                            )
                extra_prob_box[0] = ES.extra_mix_prob_at(
                    t_frac_sched,
                    float(args.extra_mix_prob),
                    float(args.extra_anneal_start),
                    float(args.extra_anneal_end),
                    extra_pool.n_shards,
                )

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

                # Analytical WSD LR-integral head-only Frobenius contraction (`lm_head.weight` -> `fball_head_final_scale`)
                fbh_final = float(args.fball_head_final_scale)
                if fbh_final < 0.9999:
                    d_w = max(1e-6, float(args.wsd_decay))
                    t0_w = max(0.0, 1.0 - d_w)
                    f_min_w = float(args.min_lr_frac)
                    a_tot_w = t0_w + 0.5 * d_w * (1.0 + f_min_w)
                    tf_c = max(0.0, min(1.0, float(t_frac_sched)))
                    if tf_c <= t0_w:
                        a_cur_w = tf_c
                    else:
                        u_d = (tf_c - t0_w) / d_w
                        lr_rel_w = 1.0 - (1.0 - f_min_w) * u_d
                        a_cur_w = t0_w + (tf_c - t0_w) * 0.5 * (1.0 + lr_rel_w)
                    u_lr_int = max(0.0, min(1.0, a_cur_w / max(1e-9, a_tot_w)))
                    fbh_scale_cur = 1.0 - (1.0 - fbh_final) * u_lr_int
                else:
                    fbh_scale_cur = 1.0

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B} ga={cur_ga}" if stage_steps == 25 else None
                do_swa_snap = bool(args.swa_enable) and (
                    (opt.swa_count == 0)
                    or (step % max(1, int(args.swa_every)) == 0)
                    or (args.max_steps > 0 and step >= args.max_steps - 1)
                )
                do_pema_snap = bool(args.pema_enable) and (
                    (opt.pema_count == 0)
                    or (step % max(1, int(args.pema_every)) == 0)
                    or (args.max_steps > 0 and step >= args.max_steps - 1)
                )
                loss, st = run_step(
                    batches_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                    do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap, fball_head_scale=fbh_scale_cur,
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
                    cand_scores = {"0.0": round(bpb_live, 6)}
                    best_cand = "0.0"
                    best_alpha = 0.0
                    best_bpb = bpb_live
                    has_avg_cands = (
                        (bool(args.swa_enable) and opt.swa_count >= 1)
                        or (bool(args.pema_enable) and opt.pema_count >= 1)
                    )
                    if has_avg_cands and len(val_eval_docs) > 0 and val_b > 0:
                        live_bak = None
                        if bool(args.swa_enable) and opt.swa_count >= 1:
                            alphas_try = (0.5, 1.0) if smoke_small else (0.5, 0.7, 0.85, 1.0)
                            for a_try in alphas_try:
                                live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
                                bpb_a, _ = eval_docs_tool_args_bpb(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                cand_scores[str(a_try)] = round(bpb_a, 6)
                                if bpb_a < best_bpb - 1e-5:
                                    best_bpb = bpb_a
                                    best_alpha = float(a_try)
                                    best_cand = str(a_try)
                        if bool(args.pema_enable) and opt.pema_count >= 1:
                            for p_tag, p_a in (("sph_pema", 1.0),) if smoke_small else (("sph_pema_0.85", 0.85), ("sph_pema", 1.0)):
                                live_bak = opt.sync_pema_to_model(alpha=p_a, live_adam_backup=live_bak)
                                bpb_p, _ = eval_docs_tool_args_bpb(
                                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                                )
                                cand_scores[p_tag] = round(bpb_p, 6)
                                if bpb_p < best_bpb - 1e-5:
                                    best_bpb = bpb_p
                                    best_alpha = float(p_a)
                                    best_cand = p_tag
                        if best_cand.startswith("sph_pema"):
                            opt.sync_pema_to_model(alpha=best_alpha, live_adam_backup=live_bak)
                        elif best_alpha > 0.0:
                            opt.sync_swa_to_model(alpha=best_alpha, live_adam_backup=live_bak)
                        else:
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
                        "selected": best_cand,
                        "selected_alpha": best_alpha,
                    }
                    milestone_log.append(fin_rec)
                    swa_info = {
                        "enabled": bool(args.swa_enable or args.pema_enable),
                        "swa_snapshots": int(opt.swa_count),
                        "pema_updates": int(opt.pema_count),
                        "selected": best_cand,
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
                        print(f"[swa_select][leg{leg_idx}] {swa_info}", flush=True)
                        print(f"[milestone] {fin_rec}", flush=True)
                    finalized_in_clock = True

                go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or should_finalize_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
                )
                if near_boundary:
                    if rank == 0:
                        clk_el = max(0.0, float(clock.total()) - leg_clock_start)
                        wall_el = max(0.0, (time.perf_counter() - t_wall0) - wall_at_leg_start)
                        ctrl_go_t[0] = max(clk_el, wall_el)
                        ctrl_go_t[1] = 1.0 if bool(go) else 0.0
                    if use_ddp:
                        dist.broadcast(ctrl_go_t, src=0)
                    new_tot = float(ctrl_go_t[0].item())
                    go_all = float(ctrl_go_t[1].item()) > 0.5
                    if step > last_sync_step and not should_finalize_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    go_all = True
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go_all):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - leg_clock_start)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"[mhgau][leg{leg_idx}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
                if finalized_in_clock or not go_all or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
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
                            clk_el = max(0.0, float(clock.total()) - leg_clock_start)
                            wall_el = max(0.0, (time.perf_counter() - t_wall0) - wall_at_leg_start)
                            ctrl_go_t[0] = max(clk_el, wall_el)
                        if use_ddp:
                            dist.broadcast(ctrl_go_t, src=0)
                        elapsed_s = float(ctrl_go_t[0].item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, step_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(stage_steps * cur_ga)
                        stg_dt = max(1e-6, elapsed_s - stage_start_s)
                        stage_log.append({
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "ga": cur_ga,
                            "steps": stage_steps,
                            "end_s": round(elapsed_s, 2),
                            "step_s": round(stg_dt / max(1, stage_steps), 5),
                            "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                            "handoff": (int(ep_next), round(float(frac_next), 4)),
                        })
                        loader.stop()

                        # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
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
                                        p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                            offs, act_m2, prompt_hashes, excl2,
                                            T=args.seq_len,
                                            one_win_per_sess=bool(args.one_win_per_sess),
                                            tier_a_frac=args.tier_a_frac,
                                            repo_alpha=args.repo_alpha,
                                            res0_rel=args.res0_rel,
                                            dup_rel=args.dup_rel,
                                            repo_norm_q=bool(args.repo_norm_q),
                                        )
                                        sel_stats2["meta_hotswapped"] = True
                                        sel_stats2["n_ptr_fit"] = len(fit2)
                                        sel_stats2["n_val_eval"] = len(val2)
                                        hs_pkg = ("swapped", fit2, val2, sorted(excl2), p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2)
                                    elif still_running:
                                        hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                    else:
                                        hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                except Exception as _exc_hs:
                                    traceback.print_exc()
                                    hs_pkg = ("failed", None, None, None, None, None, None, 0.0, f"exc:{_exc_hs}")
                            else:
                                hs_pkg = None
                            if use_ddp:
                                hs_list = [hs_pkg]
                                dist.broadcast_object_list(hs_list, src=0)
                                hs_pkg = hs_list[0]
                            if hs_pkg[0] == "swapped":
                                meta_pending = False
                                _, ptr_fit_docs, val_eval_docs, excl2_l, p_inc, repo_ids, sel_stats, meta_s, meta_err = hs_pkg
                                train_excl_set = set(excl2_l)
                                seen_eval_docs = pick_seen_eval_docs(
                                    offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len
                                )
                                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                                epoch_cache.clear()
                                if rank == 0:
                                    print(
                                        f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}",
                                        flush=True,
                                    )
                            elif hs_pkg[0] == "failed":
                                meta_pending = False
                                meta_s, meta_err = hs_pkg[7], hs_pkg[8]
                                if rank == 0:
                                    print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                        cur_stage_idx += 1
                        cur_T, cur_B_micro, cur_ga, cur_end_frac = stages[cur_stage_idx]
                        cur_B = cur_B_micro * cur_ga
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B_micro, rank, world, leg_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                            extra_pool=extra_pool, extra_prob_box=extra_prob_box,
                        )
                        if rank == 0:
                            print(
                                f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"(B_micro={cur_B_micro}xga={cur_ga}) bm={cur_batch_mult:.2f} "
                                f"(cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - leg_clock_start) if rank == 0 else elapsed_s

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

            # Zero-FLOP folded `1/tau*` lm_head temperature calibration (strictly inside `clock` per nanotb.clock spec!)
            temp_cal_info = {"enabled": False, "tau_star": 1.0}
            if args.head_temp_cal and len(val_eval_docs) > 0:
                clock.start()
                temp_cal_info = calibrate_head_temperature(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                )
                tau_star = float(temp_cal_info.get("tau_star", 1.0))
                if abs(tau_star - 1.0) > 1e-6:
                    model.lm_head.weight.data.mul_(1.0 / tau_star)
                clock.stop()
                if rank == 0:
                    print(f"[head_temp_cal][leg{leg_idx}] {temp_cal_info}", flush=True)

            leg_model_file = "model.pt" if len(leg_specs) == 1 else f"leg{leg_idx}.pt"
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            leg_summary = {
                "leg": leg_idx,
                "arch": "mhgau",
                "name": leg_spec["name"],
                "layers": leg_layers,
                "hidden": args.hidden,
                "mlp_dim": leg_mlp_dim,
                "seed": leg_seed,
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
                "temp_cal": temp_cal_info,
                "extra": {
                    "n_shards": int(extra_pool.n_shards),
                    "total_docs": int(extra_pool.total_docs),
                    "total_toks": int(extra_pool.total_toks),
                    "bins_sampled_r0": int(extra_pool.extra_bins_sampled),
                    "subsets": sorted(extra_pool.subset_keys),
                },
                "probe_counts": [int(x) for x in probe_counts.tolist()],
            }
            leg_results.append({
                "arch": "mhgau",
                "model": mcfg,
                "model_path": leg_model_file,
                "weight": 1.0 / float(len(leg_specs)),
                "summary": leg_summary,
            })
            if rank == 0:
                os.makedirs(args.out, exist_ok=True)
                if leg_idx == 0:
                    ctok.save(os.path.join(args.out, "custom_tok.json"))
                torch.save(model.state_dict(), os.path.join(args.out, leg_model_file))
                print(
                    f"[done][leg{leg_idx}] file={leg_model_file} L={leg_layers} mlp={leg_mlp_dim} steps={step} "
                    f"toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s mean_step_s={mean_step_s:.4f}s "
                    f"tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                    f"swa={swa_info} temp_cal={temp_cal_info} extra_shards={extra_pool.n_shards}",
                    flush=True,
                )

            del model, opt
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

        # Joint window-sharded Cross-Family Bayes probability-mixture calibration for K >= 2 + final config.json export
        ens_cal_info = {"enabled": False, "weights": [1.0]}
        if len(leg_results) >= 2:
            if extra_streamer is not None:
                extra_streamer.stop_and_cleanup()
                extra_streamer = None
            ens_models = []
            for lr_item in leg_results:
                arch_k = str(lr_item.get("arch", "mhgau")).lower()
                if arch_k == "inkling2":
                    em = IM.Inkling2Mini(lr_item["model"]).to(device)
                else:
                    em = M.MHGAU(lr_item["model"]).to(device)
                esd = torch.load(os.path.join(args.out, lr_item["model_path"]), map_location=device, weights_only=True)
                em.load_state_dict(esd)
                em.eval()
                ens_models.append(em)
            K_ens = len(ens_models)
            unif_ws = [round(1.0 / float(K_ens), 6) for _ in range(K_ens)]
            unif_ws[-1] = round(1.0 - sum(unif_ws[:-1]), 6)
            if len(val_eval_docs) > 0:
                clock.start()
                ens_cal_info = calibrate_k_ensemble(
                    ens_models, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                )
                clock.stop()
            else:
                ens_cal_info = {"enabled": False, "weights": unif_ws, "taus": [1.0] * K_ens}
            if rank == 0:
                print(f"[k{K_ens}_ensemble_cal] {ens_cal_info}", flush=True)
                ws = list(ens_cal_info.get("weights", unif_ws))
                ts = list(ens_cal_info.get("taus", [1.0] * K_ens))
                members_out = []
                for k_i, (lr_item, wk, tk) in enumerate(zip(leg_results, ws, ts)):
                    if abs(float(tk) - 1.0) > 1e-6:
                        ens_models[k_i].lm_head.weight.data.mul_(1.0 / float(tk))
                        torch.save(ens_models[k_i].state_dict(), os.path.join(args.out, lr_item["model_path"]))
                    if float(wk) > 1e-6:
                        members_out.append({
                            "arch": str(lr_item.get("arch", "mhgau")),
                            "model": lr_item["model"],
                            "model_path": lr_item["model_path"],
                            "weight": round(float(wk), 6),
                        })
                if not members_out:
                    members_out = [
                        {
                            "arch": str(lr_item.get("arch", "mhgau")),
                            "model": lr_item["model"],
                            "model_path": lr_item["model_path"],
                            "weight": round(1.0 / float(K_ens), 6),
                        }
                        for lr_item in leg_results
                    ]
                cfg_out = {
                    "seq_len": T_final,
                    "members": members_out,
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfg,
                    "ensemble_cal": ens_cal_info,
                    "legs": [lr_item["summary"] for lr_item in leg_results],
                    "group_b_controls": {
                        "use_in_surface": bool(args.use_in_surface),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": float(args.head_row_eq),
                        "ctx_only_conj": bool(args.ctx_only_conj),
                        "conj_end": float(args.conj_end),
                        "unbiased_mtp": bool(args.unbiased_mtp),
                        "swa_start": float(args.swa_start),
                        "swa_every": int(args.swa_every),
                        "head_temp_cal": bool(args.head_temp_cal),
                        "use_sys_macro": bool(args.use_sys_macro),
                        "repo_norm_q": bool(args.repo_norm_q),
                        "extra_subsets": str(args.extra_subsets),
                        "extra_mix_prob": float(args.extra_mix_prob),
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done_k{K_ens}] members={len(members_out)} archs={[m['arch'] for m in members_out]} "
                    f"weights={[m['weight'] for m in members_out]} ens_cal={ens_cal_info} "
                    f"total_wall={time.perf_counter()-t_wall0:.1f}s",
                    flush=True,
                )
            del ens_models
            if device.type == "cuda":
                torch.cuda.empty_cache()
        elif rank == 0:
            lr0 = leg_results[0]
            cfg_out = {
                "arch": str(lr0.get("arch", "mhgau")),
                "model": lr0["model"],
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "group_b_controls": {
                    "use_in_surface": bool(args.use_in_surface),
                    "use_surf_head": bool(args.use_surf_head),
                    "head_row_eq": float(args.head_row_eq),
                    "ctx_only_conj": bool(args.ctx_only_conj),
                    "conj_end": float(args.conj_end),
                    "unbiased_mtp": bool(args.unbiased_mtp),
                    "swa_start": float(args.swa_start),
                    "swa_every": int(args.swa_every),
                    "head_temp_cal": bool(args.head_temp_cal),
                    "use_sys_macro": bool(args.use_sys_macro),
                    "repo_norm_q": bool(args.repo_norm_q),
                    "extra_subsets": str(args.extra_subsets),
                    "extra_mix_prob": float(args.extra_mix_prob),
                },
                "train_summary": lr0["summary"],
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_streamer is not None:
            extra_streamer.stop_and_cleanup()
        if meta_scanner is not None:
            meta_scanner.close()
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
