"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + Horizon-b2 SDE Critical-Batch
+ Strictly In-Clock Unified Bijective-Conjugate / Cache-Tilted 3TS Krause-RMS DynEval (`nanotb-16/exp10`).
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
import gc
import glob
import gzip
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
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import extra_stream as ES
import lexical as LEX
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
    r"(?:^|\s|[\"'(/`])(?:[A-Za-z0-9_.-]+/)?([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+(?:-\d+)?)",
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


# Group B [B][15m-sub10] Fast-Proxy Pure-Static MHGAU Defaults (verified 1-line-diff toggles)
DEFAULT_SUB10_PROXY = 0
DEFAULT_TARGET_TRAIN_WALL = 3505.0
DEFAULT_MACRO_TOK = 2
DEFAULT_CTX_BAL = 0
DEFAULT_REG_PROFILE = "none"
DEFAULT_BETA_CONF_MAX = 0.0
DEFAULT_FBALL_HEAD_FINAL_SCALE = 0.85
DEFAULT_BPE_UNMERGE_P = 0.0
DEFAULT_NEFTUNE_REL = 0.0
DEFAULT_USE_PEMA = 1
DEFAULT_PEMA_START = 0.78
DEFAULT_PEMA_GAMMA = 1.94
DEFAULT_PEMA_GAMMA2 = 3.50
DEFAULT_TEMP_CAL = 1
DEFAULT_EXTRA_MODE = "auto_full60m"
DEFAULT_LAYERS = 24
DEFAULT_MLP_DIM = 2560
DEFAULT_LR_MULT = 0.85
DEFAULT_WINDOW_SCHEDULE = "1024,2048,4096,2048,8192,-1"
DEFAULT_STAGE3_DOUBLE = 0
DEFAULT_WSD_DECAY = 0.78
DEFAULT_SWA_START = 0.82
DEFAULT_POST_RESERVE_S = 18.0
DEFAULT_Z_LOSS = 2e-4
DEFAULT_USE_IN_SURFACE = 1
DEFAULT_USE_SURF_HEAD = 1
DEFAULT_HEAD_ROW_EQ = 0.15
DEFAULT_DROP_HEAD = 0.03
DEFAULT_WD_EMB = 0.04


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=DEFAULT_LR_MULT)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default=DEFAULT_WINDOW_SCHEDULE)
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=DEFAULT_MLP_DIM)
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
    ap.add_argument("--use_kv_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # 2-Stage OOM-Proof Native-32K Curriculum + Multi-Epoch WSD + MomCooldown + Cooldown SWA
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=DEFAULT_STAGE3_DOUBLE)
    ap.add_argument("--stage1_end", type=float, default=0.15)
    ap.add_argument("--stage2_end", type=float, default=0.68)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=DEFAULT_WSD_DECAY)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=DEFAULT_SWA_START)
    ap.add_argument("--swa_every", type=int, default=5)
    ap.add_argument("--use_pema", type=int, default=DEFAULT_USE_PEMA)
    ap.add_argument("--pema_start", type=float, default=DEFAULT_PEMA_START)
    ap.add_argument("--pema_gamma", type=float, default=DEFAULT_PEMA_GAMMA)
    ap.add_argument("--pema_gamma2", type=float, default=DEFAULT_PEMA_GAMMA2)
    ap.add_argument("--pema_every", type=int, default=5)
    ap.add_argument("--temp_cal", type=int, default=DEFAULT_TEMP_CAL)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (pure fraction, zero split-fitted constants)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=360.0)
    ap.add_argument("--sub10_proxy", type=int, default=DEFAULT_SUB10_PROXY)
    ap.add_argument("--extra_mode", type=str, default=DEFAULT_EXTRA_MODE)
    ap.add_argument("--extra_dir", type=str, default="")
    ap.add_argument("--extra_sub10_match", type=int, default=0)
    # Compile-away 4-channel DualSurface + RowEq-AdamH (credit: sr-26/exp04-dualsurf-roweq-static-900s, 0.000s eval cost)
    ap.add_argument("--use_in_surface", type=int, default=DEFAULT_USE_IN_SURFACE)
    ap.add_argument("--use_surf_head", type=int, default=DEFAULT_USE_SURF_HEAD)
    ap.add_argument("--head_row_eq", type=float, default=DEFAULT_HEAD_ROW_EQ)
    ap.add_argument("--max_docs", type=int, default=0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + Lossless SysBodyMacro (`macro_tok`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--macro_tok", type=int, default=DEFAULT_MACRO_TOK)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
    ap.add_argument("--ctx_bal", type=int, default=DEFAULT_CTX_BAL)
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
    # Group B Anti-Memorization: Reg Profile, Head-Only FBall-Head, Copy-Safe ConfPenalty-CE, Win-BPE-Unmerge, NEFTune
    ap.add_argument("--reg_profile", type=str, default=DEFAULT_REG_PROFILE, choices=("none", "a1_010"))
    ap.add_argument("--drop_emb", type=float, default=-1.0)
    ap.add_argument("--drop_head", type=float, default=DEFAULT_DROP_HEAD)
    ap.add_argument("--wd_emb", type=float, default=DEFAULT_WD_EMB)
    ap.add_argument("--neftune_rel", type=float, default=DEFAULT_NEFTUNE_REL)
    ap.add_argument("--fball_head_final_scale", type=float, default=DEFAULT_FBALL_HEAD_FINAL_SCALE)
    ap.add_argument("--z_loss", type=float, default=DEFAULT_Z_LOSS)
    ap.add_argument("--beta_conf_max", type=float, default=DEFAULT_BETA_CONF_MAX)
    ap.add_argument("--copy_safe_conf", type=int, default=1)
    ap.add_argument("--conf_anneal_start", type=float, default=0.70)
    ap.add_argument("--conf_anneal_end", type=float, default=0.88)
    ap.add_argument(
        "--sand_scope",
        type=str,
        default="none",
        choices=("none", "lex", "head", "trunk", "trunk_head", "all"),
    )
    ap.add_argument("--sand_gamma", type=float, default=1.0)
    ap.add_argument("--sand_floor", type=float, default=0.15)
    ap.add_argument("--sand_start_frac", type=float, default=0.15)
    ap.add_argument("--sand_anneal_start", type=float, default=0.75)
    ap.add_argument("--sand_anneal_end", type=float, default=0.92)
    ap.add_argument("--bpe_unmerge_p", type=float, default=DEFAULT_BPE_UNMERGE_P)
    ap.add_argument("--bpe_unmerge_rec", type=int, default=2)
    ap.add_argument("--bpe_unmerge_end_frac", type=float, default=0.72)
    ap.add_argument("--repo_disjoint_ranks", type=int, default=0)
    ap.add_argument("--measure_mem_gap", type=int, default=0)
    ap.add_argument("--mem_gap_docs", type=int, default=24)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller (Rule-1 pure-static defaults)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=24)
    ap.add_argument("--dyn_chunk", type=int, default=128)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--target_train_wall", type=float, default=DEFAULT_TARGET_TRAIN_WALL)
    ap.add_argument("--post_reserve_s", type=float, default=DEFAULT_POST_RESERVE_S)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    if bool(args.ctx_bal):
        args.w_tool = 0.33
        args.w_think = 0.50
        args.w_user = 0.50
        args.w_reply = 0.50
        args.w_tc_shell = 0.50
        args.anneal_start = 0.60
        args.anneal_min = 0.15
    reg_def = 0.10 if args.reg_profile == "a1_010" else 0.0
    if args.drop_emb < 0.0:
        args.drop_emb = reg_def
    if args.drop_head < 0.0:
        args.drop_head = reg_def
    if args.wd_emb < 0.0:
        args.wd_emb = reg_def
    if args.sand_scope != "none":
        args.repo_disjoint_ranks = 1
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import itertools, json, re, shutil, subprocess, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def _iter_subproc(exe, file_path):
    proc = subprocess.Popen([exe, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=4194304)
    try:
        while True:
            buf = proc.stdout.read(4194304)
            if not buf:
                break
            yield buf
    finally:
        proc.stdout.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{exe} rc={proc.returncode}")

def iter_chunks(file_path):
    if shutil.which("pigz"):
        try:
            yield from _iter_subproc("pigz", file_path)
            return
        except Exception:
            pass
    try:
        import pyarrow as pa
        try:
            s = pa.input_stream(file_path, compression="gzip", buffer_size=16 * 1024 * 1024)
        except TypeError:
            s = pa.input_stream(file_path, compression="gzip")
        with s:
            while True:
                buf = s.read(4194304)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    if shutil.which("gzip"):
        try:
            yield from _iter_subproc("gzip", file_path)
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

stream = iter_chunks(path)
init_chunks = []
first_line = bytearray()
for u in stream:
    init_chunks.append(u)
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

all_chunks = itertools.chain(init_chunks, stream)
if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in all_chunks:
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
    for chunk in all_chunks:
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
                self.elapsed_s = time.perf_counter() - self._t0
                self.error = f"timeout>{self.timeout_s:.0f}s"
                self.cleanup_tmp()
                return None, self.elapsed_s, self.error
            rc = self._proc.returncode
            self._proc = None
            if rc != 0:
                self.elapsed_s = time.perf_counter() - self._t0
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                self.cleanup_tmp()
                return None, self.elapsed_s, self.error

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
                self.elapsed_s = time.perf_counter() - self._t0
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                self.cleanup_tmp()
                return None, self.elapsed_s, self.error
            self.result = (res_arr, repos, insts)
            self.elapsed_s = time.perf_counter() - self._t0
            self.cleanup_tmp()
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.elapsed_s = time.perf_counter() - self._t0
            self.error = str(exc)
            self.cleanup_tmp()
            return None, self.elapsed_s, self.error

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


_RE_WS_REPO_EXACT = re.compile(
    rb'(?:testbed|workspace)/([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+)(?:[/\s"\'`.,:;)\]>])'
)
_FAST_REPO_SCAN_CTX = None


def _fast_repo_scan_worker(rng_tuple):
    src_toks, src_offs, pb = _FAST_REPO_SCAN_CTX
    lo_d, hi_d = rng_tuple
    out = []
    get = pb.__getitem__
    pat = _RE_WS_REPO_EXACT
    for i in range(lo_d, hi_d):
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        rk = ""
        for lim in (1024, 3072, 12288, shi - slo):
            end = min(shi, slo + lim)
            chunk = b"".join(map(get, src_toks[slo:end].tolist()))
            m = pat.search(chunk)
            if m:
                slug = m.group(1).decode("ascii", errors="ignore")
                parts = slug.split("__")
                rk = (parts[0] + "_" + parts[1]).lower() if len(parts) >= 2 else slug.lower()
                break
            if end >= shi:
                break
        out.append(rk)
    return out


def fast_scan_repo_keys_tokens_bin(src_toks, src_offs: np.ndarray, src_dec: SourceDecoder) -> list:
    """Zero-gzip ~5s exact `repo_key` scanner directly on `tokens.bin` (`48,035/48,035` parity -> 3,709 sub10 docs)."""
    global _FAST_REPO_SCAN_CTX
    n_docs = len(src_offs)
    if n_docs == 0:
        return []
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_w = min(64, max(1, n_cpu - 1), max(1, n_docs // 64))
    _FAST_REPO_SCAN_CTX = (src_toks, src_offs, src_dec.pb)
    try:
        if n_w > 1:
            bounds = np.linspace(0, n_docs, n_w + 1, dtype=np.int64)
            tasks = [(int(bounds[k]), int(bounds[k + 1])) for k in range(n_w)]
            with multiprocessing.get_context("fork").Pool(processes=n_w) as pool:
                parts = pool.map(_fast_repo_scan_worker, tasks)
            return [rk for p in parts for rk in p]
        return _fast_repo_scan_worker((0, n_docs))
    finally:
        _FAST_REPO_SCAN_CTX = None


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
    macro_tok: int = 0,
    extra_root: str = "",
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

    # Train-only lossless scaffold-macro discovery (zero dev reads, KEEP sr-40/exp07-sub10-arm4-macro2):
    #   macro_tok >= 1: recurring exact system prompt bodies
    #   macro_tok >= 2: recurring non-argument bracketed scaffold status lines/prefixes
    bodies = []
    scan_idxs = cand_idxs[:min(128, len(cand_idxs))]
    if int(macro_tok) >= 1 and src_dec.eot_id is not None and scan_idxs:
        sys_counts = collections.Counter()
        for idx in scan_idxs:
            lo_m, hi_m = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo_m:min(hi_m, lo_m + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo_m, lo_m + int(ends[0]))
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
            lo_m, hi_m = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            s_full, _, _ = src_dec.decode_body(src_toks, lo_m, hi_m)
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

    sys_map = {}
    for b_sys in bodies:
        sys_map[b_sys] = nxt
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
        system_bodies=sys_map or None,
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
    # Never write multi-GB shards to unevictable tmpfs (counts against container cgroup RAM -> OOM).
    # File-backed disk (/tmp or args.out) uses evictable Linux page cache at full RAM speed.
    for base in (fallback_parent, tempfile.gettempdir()):
        try:
            if base and os.path.isdir(base) and os.access(base, os.W_OK):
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

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, demote_empty_args: bool = False
    ) -> np.ndarray:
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
                    if demote_empty_args:
                        arg_spans = []
                        empty_tc_spans = []
                        for m in ARGS_B.finditer(b_raw, pos):
                            if m.group(1)[1:-1].strip():
                                arg_spans.append((m.start(1), m.end(1)))
                            else:
                                empty_tc_spans.append((m.start(0), m.end(0)))
                    else:
                        arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                        empty_tc_spans = []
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
                    if empty_tc_spans:
                        es_arr = np.array([x[0] for x in empty_tc_spans], dtype=np.int64)
                        ee_arr = np.array([x[1] for x in empty_tc_spans], dtype=np.int64)
                        je = np.searchsorted(es_arr, last_b, side="right") - 1
                        is_empty_tc = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                        body_cat[is_empty_tc] = 1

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


def pick_matched_seen_docs(
    offs: np.ndarray,
    holdout_docs: list,
    p_inc: np.ndarray,
    k_seen: int,
    seed: int,
) -> list:
    """Picks up to `k_seen` trained-on sessions strictly from `--data/train`, length-matched to `holdout_docs`."""
    n = len(offs)
    if k_seen <= 0 or n == 0:
        return []
    hold_set = set(int(x) for x in holdout_docs)
    lens = offs[:, 1] - offs[:, 0]
    if holdout_docs:
        h_lens = lens[np.asarray(holdout_docs, dtype=np.int64)]
        min_l = int(max(256, np.quantile(h_lens, 0.10)))
        max_l = int(max(min_l + 1, np.quantile(h_lens, 0.90)))
    else:
        min_l = int(max(256, np.quantile(lens, 0.15)))
        max_l = int(max(min_l + 1, np.quantile(lens, 0.90)))
    cands = [
        i for i in range(n)
        if (i not in hold_set) and (float(p_inc[i]) >= 0.50) and (min_l <= int(lens[i]) <= max_l)
    ]
    if len(cands) < k_seen:
        cands_set = set(cands)
        extra = [i for i in range(n) if (i not in hold_set) and (float(p_inc[i]) > 0.0) and (i not in cands_set)]
        cands.extend(extra)
    if not cands:
        return []
    rng = np.random.default_rng((int(seed), 654321))
    rng.shuffle(cands)
    return sorted(int(x) for x in cands[:k_seen])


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

    # Direct repo_w * q_raw (fixes within-repo `/ mean_q` sampler inversion on res=0-only repos)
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
            u = (int(epoch) + (hv & 0x7FFF)) % n_win
            par = (hv >> 15) & 1
            if n_win <= 2:
                w = (u ^ par) if n_win == 2 else 0
            elif n_win == 4:
                w = (2, 0, 3, 1)[u] if par == 0 else (1, 3, 0, 2)[u]
            else:
                n_ev = (n_win + 1) // 2
                n_od = n_win // 2
                if par == 0:
                    w = (2 * u) if (u < n_ev) else (2 * (u - n_ev) + 1)
                else:
                    w = (2 * u + 1) if (u < n_od) else (2 * (u - n_od))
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


def assign_repo_disjoint_ranks(
    offs: np.ndarray,
    repo_ids: np.ndarray,
    keep_mask: np.ndarray,
    world: int,
    T: int,
    one_win_per_sess: bool,
    seed: int,
    epoch: int,
):
    """LPT greedy token-balanced bin-packing of active `repo_ids` across `world` disjoint DDP ranks."""
    world = max(1, int(world))
    active = np.flatnonzero(keep_mask)
    if world <= 1 or len(active) == 0:
        return None, {}
    n_repos_arr = int(repo_ids.max()) + 1 if len(repo_ids) else 0
    lens = (offs[active, 1] - offs[active, 0]).astype(np.int64)
    eff_l = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    rids_act = repo_ids[active]
    repo_toks = np.bincount(rids_act, weights=eff_l, minlength=n_repos_arr)
    active_repos = np.flatnonzero(repo_toks > 0)
    if len(active_repos) < world:
        return None, {"fallback": "too_few_repos", "n_active_repos": int(len(active_repos))}

    # Small per-epoch jitter (±2%) breaks ties & rotates rank partitions across epochs while keeping <1% imbalance.
    rng = np.random.default_rng((int(seed), 777123, int(epoch)))
    jitter = rng.uniform(0.98, 1.02, size=len(active_repos))
    order = active_repos[np.argsort(-(repo_toks[active_repos] * jitter), kind="mergesort")]
    rank_loads = np.zeros(world, dtype=np.float64)
    repo_to_rank = np.full(n_repos_arr, -1, dtype=np.int32)
    for rid in order:
        r_min = int(np.argmin(rank_loads))
        repo_to_rank[int(rid)] = r_min
        rank_loads[r_min] += float(repo_toks[int(rid)])

    min_l = float(rank_loads.min())
    max_l = float(rank_loads.max())
    stats = {
        "n_active_repos": int(len(active_repos)),
        "min_rank_toks": int(round(min_l)),
        "max_rank_toks": int(round(max_l)),
        "imbalance_ratio": round(max_l / max(1.0, min_l), 4),
    }
    return repo_to_rank, stats


def pack_epoch_repo_disjoint_bins(
    offs: np.ndarray,
    T: int,
    repo_ids: np.ndarray,
    world: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    seed: int,
    layer_windows=None,
):
    """Packs each rank's LPT-assigned disjoint repos independently into `all_bins` with `rank_bounds`."""
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    repo_to_rank, _ = assign_repo_disjoint_ranks(
        offs, repo_ids, keep_mask, world, T, one_win_per_sess, seed, epoch
    )
    if repo_to_rank is None:
        return None
    all_bins = []
    rank_bounds = [0]
    for r in range(world):
        s_idx = np.flatnonzero(keep_mask & (repo_to_rank[repo_ids] == r))
        if len(s_idx) > 0:
            all_bins.extend(
                build_eval_aligned_bins(
                    offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                    sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                )
            )
        rank_bounds.append(len(all_bins))
    if any(rank_bounds[r + 1] <= rank_bounds[r] for r in range(world)):
        return None
    return all_bins, rank_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_repo_disjoint_workmatched_perm(
    rank_bounds, bin_costs: np.ndarray, B: int, bl: int, world: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    """Builds a step-aligned permutation where rank `r` ONLY draws from `rank_bounds[r]:rank_bounds[r+1]`
    (100% repo-disjoint across ranks at every step) while aligning attention-work quantiles across GPUs."""
    B = max(1, int(B))
    bl = max(1, int(bl))
    world = max(1, int(world))
    assert len(rank_bounds) == world + 1 and B == world * bl
    rng = np.random.default_rng((int(seed), 99991, int(epoch)))
    counts = [int(rank_bounds[r + 1] - rank_bounds[r]) for r in range(world)]
    n_steps = max(1, max((c + bl - 1) // bl for c in counts))
    need_per_rank = n_steps * bl

    rank_bundles = []
    for r in range(world):
        lo_r, hi_r = int(rank_bounds[r]), int(rank_bounds[r + 1])
        n_r = hi_r - lo_r
        idx_r = lo_r + rng.permutation(n_r).astype(np.int64)
        if n_r < need_per_rank:
            pad_r = need_per_rank - n_r
            extra = lo_r + rng.integers(0, n_r, size=pad_r, dtype=np.int64)
            idx_r = np.concatenate([idx_r, extra])
        jitter = rng.uniform(0.0, 0.008, size=need_per_rank)
        sc = idx_r[np.argsort(bin_costs[idx_r] + jitter, kind="mergesort")]
        if bl > 1:
            cols = []
            for c_i in range(bl):
                sl = sc[c_i * n_steps:(c_i + 1) * n_steps]
                cols.append(sl if (c_i % 2 == 0) else sl[::-1])
            bundles = np.stack(cols, axis=1)
            bun_work = bin_costs[bundles].sum(axis=1)
            bundles = bundles[np.argsort(bun_work, kind="mergesort")]
        else:
            bundles = sc.reshape(n_steps, 1)
        rank_bundles.append(bundles)

    # Align equal work-quantile bundles across all ranks at every step, then shuffle steps globally!
    grid = np.stack(rank_bundles, axis=1).reshape(n_steps, B)
    step_perm = rng.permutation(n_steps)
    return grid[step_perm].reshape(-1)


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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact to `assemble_and_tag_bin`)."""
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


def build_bpe_unmerge_tables(ctok: M.CopyTikTok):
    """Builds byte-exact canonical BPE parent split tables `(split_l, split_r, can_split)` in O(V * L_tok)."""
    V = int(ctok.vocab_size)
    split_l = np.full(V, -1, dtype=np.int32)
    split_r = np.full(V, -1, dtype=np.int32)
    can_split = np.zeros(V, dtype=bool)
    ranks = ctok.mergeable_ranks
    special_ids = (
        set(ctok.special_tokens.values())
        | set(getattr(ctok, "system_bodies", {}).values())
        | {int(ctok.bos_id), int(ctok.eos_id)}
    )
    for b_seq, tid in ranks.items():
        if tid in special_ids or len(b_seq) < 2 or tid >= V:
            continue
        best = None
        for k in range(1, len(b_seq)):
            a = ranks.get(b_seq[:k])
            if a is None or a >= tid:
                continue
            b = ranks.get(b_seq[k:])
            if b is None or b >= tid:
                continue
            score = (max(a, b), min(a, b), k)
            if best is None or score < best[0]:
                best = (score, a, b)
        if best is not None:
            split_l[tid] = best[1]
            split_r[tid] = best[2]
            can_split[tid] = True
    return split_l, split_r, can_split


def _apply_window_consistent_unmerge_1d(
    ids_1d: np.ndarray,
    cats_1d: np.ndarray,
    elig_1d: np.ndarray,
    T: int,
    split_l: np.ndarray,
    split_r: np.ndarray,
    can_split: np.ndarray,
    p_unmerge: float,
    rec_depth: int,
    rng: np.random.Generator,
):
    """Vectorized O(T) Window-Consistent Copy-Preserving BPE-Unmerge: identical vocab mask across entire window."""
    V = len(can_split)
    mask_v = can_split & (rng.random(V) < p_unmerge)
    if not mask_v.any():
        return ids_1d, cats_1d, elig_1d
    orig_idx = None
    ids_cur = ids_1d
    for _ in range(max(1, int(rec_depth))):
        spl = mask_v[ids_cur]
        if not spl.any():
            break
        reps = spl.astype(np.int8) + 1
        end_pos = np.cumsum(reps, dtype=np.int32)
        src_n = int(np.searchsorted(end_pos, T, side="left")) + 1
        src_n = min(src_n, len(ids_cur))
        reps_s = reps[:src_n]
        ids_s = ids_cur[:src_n]
        spl_s = spl[:src_n]
        end_s = end_pos[:src_n]
        idx = np.repeat(np.arange(src_n, dtype=np.int32), reps_s)
        out_ids = ids_s[idx]
        e_spl = end_s[spl_s]
        s_toks = ids_s[spl_s]
        out_ids[e_spl - 2] = split_l[s_toks]
        out_ids[e_spl - 1] = split_r[s_toks]
        ids_cur = out_ids[:T]
        idx_t = idx[:T]
        orig_idx = idx_t if orig_idx is None else orig_idx[idx_t]
    if orig_idx is not None:
        cats_1d = cats_1d[orig_idx]
        elig_1d = elig_1d[orig_idx]
    return ids_cur, cats_1d, elig_1d


def compute_extra_probs(extra_mode: str, t_frac: float):
    """Pure progress-fraction `(p_t0, p_t1, p_t2)` curriculum over dynamically discovered `extra/` tiers.

    Finishes extra cosine-anneal at `p_extra = 0.00` by `t_frac = 0.78` (`100%` pure primary `/data/train`
    across the entire `[0.78, 1.00]` origin-shifted Power-EMA / SWA cooldown window).
    - `auto_sub10`: `t0=0.46, t1=0.16, t2=0.08` plateau -> cosine `0.00` over `[0.56, 0.78]`.
    - `auto_t0_sub10`: `t0=0.70, t1=0.00, t2=0.00` plateau -> cosine `0.00` over `[0.56, 0.78]`.
    - `auto_full60m`: `t0=0.36, t1=0.15, t2=0.07` plateau -> cosine `0.00` over `[0.56, 0.78]`.
    - `auto_t0_full60m`: `t0=0.50, t1=0.00, t2=0.00` plateau -> cosine `0.00` over `[0.56, 0.78]`.
    """
    m = str(extra_mode or "none").lower()
    if m == "none":
        return 0.0, 0.0, 0.0
    tf = max(0.0, min(1.0, float(t_frac)))
    if m == "auto_sub10":
        if tf <= 0.56:
            return 0.46, 0.16, 0.08
        if tf >= 0.78:
            return 0.0, 0.0, 0.0
        c = 0.5 * (1.0 + math.cos(math.pi * (tf - 0.56) / 0.22))
        return 0.46 * c, 0.16 * c, 0.08 * c
    if m == "auto_t0_sub10":
        if tf <= 0.56:
            return 0.70, 0.0, 0.0
        if tf >= 0.78:
            return 0.0, 0.0, 0.0
        c = 0.5 * (1.0 + math.cos(math.pi * (tf - 0.56) / 0.22))
        return 0.70 * c, 0.0, 0.0
    if m == "auto_full60m":
        if tf <= 0.56:
            return 0.36, 0.15, 0.07
        if tf >= 0.78:
            return 0.0, 0.0, 0.0
        c = 0.5 * (1.0 + math.cos(math.pi * (tf - 0.56) / 0.22))
        return 0.36 * c, 0.15 * c, 0.07 * c
    if m == "auto_t0_full60m":
        if tf <= 0.56:
            return 0.50, 0.0, 0.0
        if tf >= 0.78:
            return 0.0, 0.0, 0.0
        c = 0.5 * (1.0 + math.cos(math.pi * (tf - 0.56) / 0.22))
        return 0.50 * c, 0.0, 0.0
    return 0.0, 0.0, 0.0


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
        bpe_tables=None,
        bpe_unmerge_p: float = 0.0,
        bpe_unmerge_rec: int = 2,
        extra_pool=None,
        p_t0: float = 0.0,
        p_t1: float = 0.0,
        p_t2: float = 0.0,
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
        self.bpe_tables = bpe_tables
        self.bpe_unmerge_p = float(bpe_unmerge_p)
        self.bpe_unmerge_rec = int(bpe_unmerge_rec)
        self._bpe_rng = np.random.default_rng((self.data_seed, int(rank), int(T), 4242))
        self.extra_pool = extra_pool
        self.p_t0 = float(p_t0)
        self.p_t1 = float(p_t1)
        self.p_t2 = float(p_t2)
        self._extra_rng = np.random.default_rng((self.data_seed, int(rank), int(T), 9091))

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

    def _unpack_epoch(self, raw):
        if len(raw) == 4:
            return raw
        return raw[0], raw[1], raw[2], False

    def _epoch_n_steps(self, raw) -> int:
        bins, bounds, _, is_rd = self._unpack_epoch(raw)
        if is_rd and len(bounds) == self.world + 1:
            counts = [int(bounds[r + 1] - bounds[r]) for r in range(self.world)]
            return max(1, max((c + self.bl - 1) // self.bl for c in counts))
        n_b = len(bins)
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        return max(1, n_pad // self.B)

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        bins, shard_bounds, bin_costs, is_rd = self._unpack_epoch(self.epoch_cache[key])
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        if is_rd and len(shard_bounds) == self.world + 1:
            self._perm = build_repo_disjoint_workmatched_perm(
                shard_bounds, bin_costs, self.B, self.bl, self.world, self.work_match_block, self.data_seed, ep
            )
        else:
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
            n_st = self._epoch_n_steps(self.epoch_cache[key])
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
        n_st = self._epoch_n_steps(self.epoch_cache[key])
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
        self._slots = []
        self._perm = None
        self.bins = None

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
                p_unm = float(self.bpe_unmerge_p)
                btbl = self.bpe_tables
                epool = self.extra_pool
                pt0 = float(self.p_t0)
                pt1 = float(self.p_t1)
                pt2 = float(self.p_t2)
                for j in range(self.bl):
                    got_ex = None
                    if epool is not None and (pt0 > 0.0 or pt1 > 0.0 or pt2 > 0.0):
                        u_ex = float(self._extra_rng.random())
                        if u_ex < pt0:
                            got_ex = epool.sample_bin("t0", T)
                        elif u_ex < pt0 + pt1:
                            got_ex = epool.sample_bin("t1", T)
                        elif u_ex < pt0 + pt1 + pt2:
                            got_ex = epool.sample_bin("t2", T)
                    if got_ex is not None:
                        ids_1d, cats_1d, elig_1d = got_ex
                    else:
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                        )
                    if p_unm > 0.0 and btbl is not None:
                        ids_1d, cats_1d, elig_1d = _apply_window_consistent_unmerge_1d(
                            ids_1d, cats_1d, elig_1d, T, btbl[0], btbl[1], btbl[2],
                            p_unm, self.bpe_unmerge_rec, self._bpe_rng,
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


def verify_dyn_causality(model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict, head_fisher) -> float:
    """Runs exact prefix-perturbation causality check (`nanotb.bpb.causal_check` logic, including `<eos>` multi-doc boundary
    and non-chunk-aligned `cut`) with `dyn_eval` active.
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 4 + 73, 640))
    if T_chk < 16:
        return 0.0
    w_wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    diff = float((lx - ly).abs().max().item())
    return diff


@torch.no_grad()
def eval_static_holdout_bpb(
    model,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> float:
    """8-GPU parallel exact `tool_args` BPB evaluation for gating Cooldown SWA vs Final FP32 weights."""
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return float("inf")
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    ln2 = math.log(2.0)
    tot_bits = torch.zeros(2, dtype=torch.float64, device=device)
    order = sorted(range(n_docs), key=lambda i: len(holdout_texts[i]), reverse=True)
    for d_idx in order[rank::world]:
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 24, 24000):
            text = text[:max(seq_len * 24, 24000)]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) < 8:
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
        tot_bits[1] += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, n_tok = 0, 0, len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                logits = w_helper.logits(ids_2d)[0]
                T_w = len(win_ids)
                sel = torch.from_numpy(win_mask[sf:T_w]).to(device=device, dtype=torch.bool)
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_2d[0, sf:T_w], reduction="none") / ln2
                tot_bits[0] += float(nll_bits[sel].double().sum().item())
            if hi == n_tok:
                break
            prev = hi
            lo += S
    if use_ddp:
        dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
    if float(tot_bits[1].item()) <= 0.0:
        return float("inf")
    return float(tot_bits[0].item() / tot_bits[1].item())


@torch.no_grad()
def calibrate_temperature_static(
    model,
    ctok: M.CopyTikTok,
    cal_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> dict:
    """Single-pass static temperature calibration (`T in 0.80..1.22`, folded into `lm_head.weight` -> 0.00s eval overhead)."""
    if not cal_texts:
        return {"applied": False, "reason": "no_cal_texts"}
    t_grid = [round(0.80 + 0.02 * i, 2) for i in range(22)]
    inv_t = [1.0 / t for t in t_grid]
    idx_one = t_grid.index(1.0)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    ln2 = math.log(2.0)
    acc = torch.zeros(len(t_grid) + 1, dtype=torch.float64, device=device)
    order = sorted(range(len(cal_texts)), key=lambda i: len(cal_texts[i]), reverse=True)
    for d_idx in order[rank::world]:
        text = cal_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 24, 24000):
            text = text[:max(seq_len * 24, 24000)]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) < 8:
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
        acc[-1] += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, n_tok = 0, 0, len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                logits = w_helper.logits(ids_2d)[0]
                T_w = len(win_ids)
                sel = torch.from_numpy(win_mask[sf:T_w]).to(device=device, dtype=torch.bool)
                lg_sel = logits[sf - 1:T_w - 1][sel].float()
                tg_sel = ids_2d[0, sf:T_w][sel]
                for gi, inv in enumerate(inv_t):
                    nll_bits = F.cross_entropy(lg_sel * inv, tg_sel, reduction="sum") / ln2
                    acc[gi] += nll_bits.double()
            if hi == n_tok:
                break
            prev = hi
            lo += S
    if use_ddp:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    tot_bytes = float(acc[-1].item())
    if tot_bytes <= 0.0:
        return {"applied": False, "reason": "zero_bytes"}
    bpbs = [float(acc[gi].item() / tot_bytes) for gi in range(len(t_grid))]
    bpb_1 = bpbs[idx_one]
    best_gi = int(min(range(len(t_grid)), key=lambda i: bpbs[i]))
    best_t = float(t_grid[best_gi])
    best_bpb = float(bpbs[best_gi])
    gain = bpb_1 - best_bpb
    applied = False
    if best_t != 1.0 and gain > 1e-4:
        model.lm_head.weight.mul_(1.0 / best_t)
        applied = True
    return {
        "applied": applied,
        "best_t": best_t,
        "bpb_t1": round(bpb_1, 6),
        "bpb_best": round(best_bpb, 6),
        "gain_bpb": round(gain, 6),
        "n_docs": len(cal_texts),
    }


@torch.no_grad()
def verify_stack_causality(
    model,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher,
) -> float:
    """Strict prefix-perturbation causality & statelessness check on the pure-static stack."""
    c_sz = max(64, int((dyn_cfg or {}).get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 4 + 73, 640))
    if T_chk < 32:
        return 0.0
    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
    )
    g = torch.Generator().manual_seed(7171)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    tok_resp = ctok.token_to_id("<tool_response>")
    tok_endresp = ctok.token_to_id("</tool_response>")
    tok_call = ctok.token_to_id("<tool_call>")
    tok_endcall = ctok.token_to_id("</tool_call>")
    if tok_resp is not None and tok_endresp is not None and T_chk > 160:
        x[0, 12] = int(tok_resp)
        x[0, 96] = int(tok_endresp)
    if tok_call is not None and tok_endcall is not None and T_chk > 240:
        x[0, 120] = int(tok_call)
        # Repeat a short sequence from tool_response inside tool_call to exercise in-context attention copying.
        x[0, 130:146] = x[0, 20:36].clone()
        x[0, T_chk - 20] = int(tok_endcall)
    cut = min(T_chk - 16, max(160, T_chk // 2 + 17))
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    # Also check statelessness (2nd identical call on x == 1st call on x)
    lx2 = w_wrap.logits(x)[:, :cut]
    diff_cau = float((lx - ly).abs().max().item())
    diff_stateless = float((lx - lx2).abs().max().item())
    return max(diff_cau, diff_stateless)


def calibrate_dynamic_eval(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Strictly IN-CLOCK 8-GPU parallel calibration of Multi-Rate (`C=128 / 256`) Unified Bijective Escape-Conjugate
    & Cache-Tilted (`gamma_neg, r0_pow`) 3TS Krause-RMS Spherical DynEval on unseen `--data/train` singleton repos.
    Caches `h_static` once per window -> 0 trunk recompute, 0 autograd, <2.2s wall across 8xH100.
    """
    t0 = time.perf_counter()
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    candidates = [
        static_cfg,
        {"name": "2ts_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": "3ts_128_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": "3ts_128_mid_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90, "eta_mlp": 0.0},
        {"name": "3ts_128_conj_mlp_down", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.012, "dec_mlp": 0.03, "mlp_mode": "down"},
        {"name": "3ts_128_conj_mlp_soft", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.004, "dec_mlp": 0.03, "mlp_mode": "full"},
        {"name": "3ts_128_conj_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.008, "dec_mlp": 0.03, "mlp_mode": "full"},
        {"name": "3ts_128_conj_mlp_strong", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.016, "dec_mlp": 0.04, "mlp_mode": "full"},
        {"name": "3ts_128_tilt_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90, "eta_mlp": 0.008, "dec_mlp": 0.03, "mlp_mode": "full"},
        {"name": "3ts_256_conj_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.010, "dec_mlp": 0.04, "mlp_mode": "full"},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[3], candidates[5], candidates[7]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = max(64, int(dyn_chunk))

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)

    my_docs = list(range(rank, n_docs, world))
    cached_windows = []
    with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > max(seq_len * 24, 24000):
                text = text[:max(seq_len * 24, 24000)]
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
            doc_bytes[d_idx] = float(a_bytes)
            S = max(1, seq_len // 2)
            lo, prev = 0, 0
            n_tok = len(ids_list)
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids_list = ids_list[lo:hi]
                win_mask_np = a_mask[lo:hi]
                if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                    ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
                    cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                    cos_r = rope_cos.index_select(0, pos_r)
                    sin_r = rope_sin.index_select(0, pos_r)
                    ids_1d = ids_2d.reshape(-1)
                    log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                    sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                    has_last_mlp = model.layers[-1].mlp_dim > 0
                    if has_last_mlp:
                        x_mid, h_mlp = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r, return_pre_last_mlp=True,
                        )
                        h_static = model.finish_last_mlp(x_mid, h_mlp)
                    else:
                        x_mid, h_mlp = None, None
                        h_static = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r,
                        )
                    w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, x_mid, h_mlp, w_tgt, w_np, reset_np))
                if hi == n_tok:
                    break
                prev = hi
                lo += S

        for c_idx, c_cfg in enumerate(candidates):
            use_c_mlp = float(c_cfg.get("eta_mlp", 0.0)) > 0.0 and (model.layers[-1].mlp_dim > 0)
            for (d_idx, sf, ids_1d, sel_mask, h_static, x_mid, h_mlp, w_tgt, w_np, reset_np) in cached_windows:
                if use_c_mlp and x_mid is not None:
                    logits = M.dyn_logits_from_pre_mlp(
                        model, x_mid, h_mlp, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                        bij_lut=w_helper._bij_lut, return_h=False,
                    )
                else:
                    logits = M.dyn_logits_from_h_static(
                        Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                T_w = ids_1d.shape[0]
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())

    del cached_windows
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if gain >= 0.00018 and wins >= 0.58 and gain > best_gain:
            best_idx = c_idx
            best_gain = gain
            best_win_rate = wins

    if smoke_mode:
        cau_smoke = max(
            verify_dyn_causality(model, ctok, device, seq_len, cand_s, head_fisher)
            for cand_s in candidates[1:]
        )
    else:
        cau_smoke = 0.0

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "eta_mlp"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * shrink, 6)
        cau_diff = max(cau_smoke, verify_dyn_causality(model, ctok, device, seq_len, chosen, head_fisher))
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

    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_name_str(s) if s else ""
            ids_body = ctok.encode(s) if s else []
            n_i = len(ids_body) + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if ids_body:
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


def refine_holdout_on_hotswap(offs: np.ndarray, meta, prompt_hashes: np.ndarray, prev_holdout: list):
    """Preserve Stage-1 unseen guarantee: NEVER add docs Stage 1 could have trained on; expand repo/prompt excl."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)
    cand = [int(d) for d in prev_holdout if not repos[int(d)] or rc[repos[int(d)]] <= 8]
    hold_docs = cand if len(cand) >= max(4, (len(prev_holdout) * 3) // 4) else list(prev_holdout)
    hold_set = set(hold_docs)
    hold_repos = {repos[d] for d in hold_docs if repos[d] and rc[repos[d]] <= 8}
    hold_phs = {int(prompt_hashes[d]) for d in hold_docs}
    train_excl = set(hold_set)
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
    return hold_docs, train_excl


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float, need_holdout: bool):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    if rank == 0:
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)
    else:
        src_toks, src_offs, src_dec = None, None, None
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass

        # 1. Launch async streaming metadata scanner IMMEDIATELY in background (non-blocking!)
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

        # Zero-leakage ~5s exact `tokens.bin` `--sub10_proxy 1` pre-filter BEFORE BPE fit & retokenization!
        # Saves ~114s vs blocking `sessions.jsonl.gz` decompression with 48,035/48,035 parity (3,709 sub10 docs, 215 repos).
        sub10_doc_indices = None
        sub10_fast_repos = None
        sub10_pre_hold_local = []
        sub10_scan_s = 0.0
        pre_hold_src = set()
        if bool(getattr(args, "sub10_proxy", 0)):
            t_sc0 = time.perf_counter()
            repos_all = fast_scan_repo_keys_tokens_bin(src_toks, src_offs, src_dec)
            sub10_scan_s = round(time.perf_counter() - t_sc0, 2)
            sub10_src_mask = np.array(
                [bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0") for rk in repos_all],
                dtype=bool,
            )
            sub10_idx = np.flatnonzero(sub10_src_mask)
            if len(sub10_idx) >= 16:
                if int(getattr(args, "max_docs", 0)) > 0 and len(sub10_idx) > int(args.max_docs):
                    sub10_idx = sub10_idx[np.linspace(0, len(sub10_idx) - 1, int(args.max_docs), dtype=np.int64)]
                sub10_doc_indices = np.sort(sub10_idx)
                sub10_fast_repos = [repos_all[int(i)] for i in sub10_doc_indices]
                # Pure-sub10 zero-leakage holdout: strictly rc==1 singleton repos INSIDE sub10 (zero non-sub10 contact!)
                pre_hold_src = set(int(x) for x in range(len(src_offs))) - set(int(x) for x in sub10_doc_indices)
                if need_holdout and int(args.dyn_holdout_docs) > 0:
                    rc_sub = collections.Counter(r for r in sub10_fast_repos if r)
                    k_h_tgt = min(int(args.dyn_holdout_docs), max(4, len(sub10_doc_indices) // 8))
                    if 0 < args.max_steps <= 16:
                        k_h_tgt = min(8, k_h_tgt)
                    singles = [
                        li for li, rk in enumerate(sub10_fast_repos)
                        if rk and rc_sub[rk] == 1 and int(src_offs[int(sub10_doc_indices[li]), 1] - src_offs[int(sub10_doc_indices[li]), 0]) >= 512
                    ]
                    if len(singles) < k_h_tgt:
                        singles = [
                            li for li, rk in enumerate(sub10_fast_repos)
                            if rk and rc_sub[rk] <= 2 and int(src_offs[int(sub10_doc_indices[li]), 1] - src_offs[int(sub10_doc_indices[li]), 0]) >= 512
                        ]
                    if len(singles) >= k_h_tgt:
                        singles.sort(key=lambda li: int(src_offs[int(sub10_doc_indices[li]), 1] - src_offs[int(sub10_doc_indices[li]), 0]))
                        pick_pos = np.linspace(0, len(singles) - 1, k_h_tgt, dtype=np.int64)
                        sub10_pre_hold_local = sorted(set(int(singles[p]) for p in pick_pos))
                    else:
                        sub10_pre_hold_local = sorted(singles)
                    for li in sub10_pre_hold_local:
                        pre_hold_src.add(int(sub10_doc_indices[li]))
                print(
                    f"[sub10-fast] scan={sub10_scan_s:.2f}s docs={len(sub10_doc_indices)} "
                    f"repos={len(set(r for r in sub10_fast_repos if r))} "
                    f"singleton_holdout={len(sub10_pre_hold_local)} (zero non-sub10 contact)",
                    flush=True,
                )

        # 2. Fit IsoHomoCopyTikTok BPE across all CPU cores (strictly excluding holdout & non-sub10 docs)
        t_tok0 = time.perf_counter()
        if (not pre_hold_src) and need_holdout and args.dyn_holdout_docs > 0 and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(
                len(src_offs), size=min(max(64, int(args.dyn_holdout_docs) * 2), len(src_offs) // 8), replace=False
            )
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
            macro_tok=int(args.macro_tok),
            extra_root=(
                (args.extra_dir if args.extra_dir else os.path.join(train_dir, "extra"))
                if str(getattr(args, "extra_mode", "none")) != "none"
                else ""
            ),
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if sub10_doc_indices is not None:
            doc_indices = sub10_doc_indices
            n_use = len(doc_indices)
            cal_mb_s = 0.0
        else:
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

            if int(getattr(args, "max_docs", 0)) > 0:
                n_use = min(n_use, int(args.max_docs))

            doc_indices = (
                np.linspace(0, n_total - 1, n_use, dtype=np.int64)
                if n_use < n_total
                else np.arange(n_total, dtype=np.int64)
            )
        eff_workers = min(n_workers, max(1, len(doc_indices)))
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

        bounds = np.linspace(0, len(doc_indices), eff_workers + 1, dtype=np.int64)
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
        if sub10_fast_repos is not None and len(sub10_fast_repos) == len(doc_indices):
            repo_fb_list = sub10_fast_repos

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
            "sub10_scan_s": float(sub10_scan_s),
            "sub10_holdout_local": list(sub10_pre_hold_local),
            "n_sys_macros": len(getattr(ctok, "system_bodies", {})),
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

    need_holdout = bool(
        args.dyn_eval or args.use_swa or args.use_pema or args.temp_cal
        or args.measure_mem_gap
    )
    train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
    retok_tmp_dir = None
    extra_shard_dir = None
    meta_scanner = None
    extra_proc = None
    extra_pool = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch, need_holdout)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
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

        n_src_docs = int(retok_stats.get("n_total_docs", len(offs)))

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        # 4. Non-blocking metadata check + Within-Repo PPS + Unseen Holdout Split (hot-swaps on Stage 1->2!)
        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                use_sub10 = bool(getattr(args, "sub10_proxy", 0))
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    meta = _slice_raw_meta(raw_meta)
                else:
                    meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))
                sub10_hold_pre = list(retok_stats.get("sub10_holdout_local", []))
                k_hold = int(args.dyn_holdout_docs) if need_holdout else 0
                if 0 < args.max_steps <= 16 and need_holdout:
                    k_hold = min(8, max(4, len(offs) // 16))
                if use_sub10 and sub10_hold_pre:
                    holdout_docs = [int(i) for i in sub10_hold_pre if 0 <= int(i) < len(offs)]
                    holdout_set = set(holdout_docs)
                    hold_repos = {meta[1][d] for d in holdout_docs if meta[1][d]}
                    excl_set = set(holdout_set)
                    for i in range(len(offs)):
                        if meta[1][i] and meta[1][i] in hold_repos:
                            excl_set.add(i)
                else:
                    holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                    holdout_set = set(holdout_docs)
                    excl_set = holdout_set
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                if use_sub10:
                    sub10_toks_m = float((offs[:, 1] - offs[:, 0]).sum()) / 1e6
                    n_train_sub = len(offs) - len(excl_set)
                    print(
                        f"[sub10] ACTIVE (pure-sub10): train_docs={n_train_sub}/{len(offs)} "
                        f"({sub10_toks_m:.1f}M toks) singleton_holdout={len(holdout_docs)} "
                        f"scan_s={retok_stats.get('sub10_scan_s', 0.0):.2f}s meta_pending={meta_pending}",
                        flush=True,
                    )
                k_seen = int(args.mem_gap_docs) if bool(args.measure_mem_gap) else 0
                if 0 < args.max_steps <= 16 and k_seen > 0:
                    k_seen = min(4, max(2, len(offs) // 16))
                seen_eval_docs = pick_matched_seen_docs(offs, list(excl_set), p_inc, k_seen, args.seed)
                holdout_texts_r0 = []
                if need_holdout:
                    for d_i in holdout_docs:
                        src_i = int(doc_indices[d_i])
                        slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                        s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                        holdout_texts_r0.append(s_txt)
                seen_eval_texts_r0 = []
                if bool(args.measure_mem_gap) and seen_eval_docs:
                    for d_i in seen_eval_docs:
                        src_i = int(doc_indices[d_i])
                        slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                        s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                        seen_eval_texts_r0.append(s_txt)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, holdout_docs, seen_eval_docs, excl_set,
                    p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
                    holdout_texts_r0, seen_eval_texts_r0,
                )
            except Exception as _plan_exc:
                print(f"[plan_init] rank-0 exception caught before broadcast: {_plan_exc!r}", flush=True)
                traceback.print_exc()
                n_fb = len(offs)
                plan_pkg = (
                    np.zeros(n_fb, dtype=np.int32), 0, 1, [], [], set(),
                    np.ones(n_fb, dtype=np.float32), np.zeros(n_fb, dtype=np.int32),
                    {"use_repo": False, "fallback": True}, 0.0, f"exc:{type(_plan_exc).__name__}", False,
                    [], [],
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, n_prompts, eff_shards, holdout_docs, seen_eval_docs, excl_set,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
            holdout_texts, seen_eval_texts,
        ) = plan_pkg
        holdout_set = excl_set

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)]
        repo_ids_box = [repo_ids]

        # 4b. Zero-Stall Async §1.2-Compliant `/data/train/extra/` Auto-Discovery Producer
        extra_mode = str(getattr(args, "extra_mode", "none") or "none").lower()
        extra_root = args.extra_dir if args.extra_dir else os.path.join(train_dir, "extra")
        if extra_mode != "none" and os.path.isdir(extra_root):
            # Place streaming extra shards on disk (args.out), NEVER in unevictable tmpfs (cgroup RAM OOM protection).
            extra_shard_dir = os.path.join(args.out, "_extra_shards")
            if rank == 0:
                try:
                    os.makedirs(extra_shard_dir, exist_ok=True)
                    excl_rk = set()
                    for s_ht in holdout_texts:
                        m_rk = _RE_WS_REPO_EXACT.search(s_ht.encode("utf-8", errors="ignore"))
                        if m_rk:
                            crk = ES.canon_repo(m_rk.group(1).decode("ascii", errors="ignore"))
                            if crk:
                                excl_rk.add(crk)
                    if len(repo_fb_list) == len(offs):
                        for d_i in holdout_docs:
                            crk = ES.canon_repo(repo_fb_list[int(d_i)])
                            if crk:
                                excl_rk.add(crk)
                    # Build runtime target profile strictly from primary `/data/train` (zero hardcoded subset names/hashes)
                    all_tr_rk = set()
                    res1_tr_rk = set()
                    res_meta_arr = meta[0] if (meta is not None and len(meta) >= 2) else None
                    repo_meta_list = meta[1] if (meta is not None and len(meta) >= 2) else repo_fb_list
                    has_res_flags = (res_meta_arr is not None and len(res_meta_arr) == len(offs) and bool(np.any(res_meta_arr == 1)))
                    if len(repo_meta_list) == len(offs):
                        for d_i in range(len(offs)):
                            crk = ES.canon_repo(repo_meta_list[d_i])
                            if crk:
                                all_tr_rk.add(crk)
                                if (not has_res_flags) or int(res_meta_arr[d_i]) == 1:
                                    res1_tr_rk.add(crk)
                    sample_prof_texts = []
                    rng_prof = np.random.default_rng(args.seed + 4242)
                    cand_prof = [
                        i for i in range(len(offs))
                        if (i not in holdout_set) and ((not has_res_flags) or int(res_meta_arr[i]) == 1)
                    ]
                    if not cand_prof:
                        cand_prof = [i for i in range(len(offs)) if i not in holdout_set]
                    if cand_prof:
                        pick_n = min(96, len(cand_prof))
                        pick_idx = rng_prof.choice(cand_prof, size=pick_n, replace=False)
                        for d_i in pick_idx:
                            src_i = int(doc_indices[int(d_i)])
                            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                            sample_prof_texts.append(s_txt)
                    prof_obj = ES.build_target_profile(sample_prof_texts, all_tr_rk, res1_tr_rk, excl_rk)
                    prof_json = os.path.join(extra_shard_dir, "target_profile.json")
                    with open(prof_json, "w", encoding="utf-8") as f_pr:
                        json.dump(prof_obj, f_pr)

                    tok_saved = os.path.join(args.out, "custom_tok.json")
                    if os.path.isfile(tok_saved):
                        stream_script = os.path.join(HERE, "extra_stream.py")
                        is_full60 = ("full60m" in extra_mode)
                        docs_per_sh = 16 if (0 < args.max_steps <= 16) else 192
                        max_sh_t0 = 4 if (0 < args.max_steps <= 16) else (420 if is_full60 else 180)
                        max_sh_t1 = (
                            0 if ("_t0_" in extra_mode)
                            else (4 if (0 < args.max_steps <= 16) else (240 if is_full60 else 100))
                        )
                        max_sh_t2 = (
                            0 if ("_t0_" in extra_mode)
                            else (4 if (0 < args.max_steps <= 16) else (120 if is_full60 else 48))
                        )
                        cmd_ex = [
                            sys.executable, stream_script,
                            "--tok_path", tok_saved,
                            "--out_dir", extra_shard_dir,
                            "--auto_discover_dir", extra_root,
                            "--target_profile_json", prof_json,
                            "--docs_per_shard", str(docs_per_sh),
                            "--max_shards_t0", str(max_sh_t0),
                            "--max_shards_t1", str(max_sh_t1),
                            "--max_shards_t2", str(max_sh_t2),
                            "--t0_r2_keep", "1.0",
                            "--t1_r2_keep", "0.25",
                            "--t2_r2_keep", "0.20",
                            "--repo_pps_cap", "8",
                            "--sub10_match", str(int(getattr(args, "extra_sub10_match", 0))),
                            "--parent_pid", str(os.getpid()),
                            "--seed", str(args.seed + 919),
                        ]
                        env_ex = dict(os.environ)
                        env_ex["CUDA_VISIBLE_DEVICES"] = ""
                        ex_log_f = open(os.path.join(extra_shard_dir, "extra_stream.log"), "w", encoding="utf-8")
                        extra_proc = subprocess.Popen(
                            cmd_ex, stdout=ex_log_f, stderr=ex_log_f, env=env_ex
                        )
                        print(
                            f"[extra_stream] launched mode={extra_mode} auto_dir={extra_root} "
                            f"prof_docs={prof_obj['n_valid']} think={prof_obj['think_rate']:.2f} "
                            f"empty_args={prof_obj.get('empty_args_rate', 1.0):.4f} "
                            f"tools={prof_obj['top_tools']} excl={len(excl_rk)} "
                            f"max_sh=({max_sh_t0},{max_sh_t1},{max_sh_t2}) "
                            f"sub10_match={int(getattr(args, 'extra_sub10_match', 0))} dir={extra_shard_dir}",
                            flush=True,
                        )
                except Exception as _ex_err:
                    print(f"[extra_stream] launch failed (continuing on core): {_ex_err!r}", flush=True)
            extra_pool = ES.ExtraShardPool(
                extra_shard_dir, rank, world, ctok.bos_id, ctok.eos_id, seed=args.seed + 3030
            )

        # Free setup-only source token mmaps / decoder / raw metadata before model init & training (N3 RAM safety).
        src_toks = None
        src_offs = None
        src_dec = None
        meta = None
        repo_fb_list = None
        gc.collect()

        # 5. Build OOM-Proof 2-Stage (or optional 3-Stage) Native-32K Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                est_act_kib_per_tok = (
                    float(args.layers)
                    * (32.6 + 6.0 + 0.006 * float(args.mlp_dim))
                    * (float(args.hidden) / 1024.0)
                )
                est_act_64k_gib = (65536.0 * est_act_kib_per_tok) / (1024.0 * 1024.0)
                if bool(args.stage3_double) and (device.type != "cuda" or (args.layers < 20 and est_act_64k_gib <= 62.0)):
                    stages = [
                        (T1, B1, float(args.stage1_end)),
                        (T2, B2, float(args.stage2_end)),
                        (T_final, B_final * 2, 2.0),
                    ]
                else:
                    if bool(args.stage3_double) and rank == 0:
                        print(
                            f"[vram-guard] capping Stage 3 to 32K/GPU: est_act_64k={est_act_64k_gib:.1f}GiB "
                            f"(L={args.layers} D={args.hidden} M={args.mlp_dim})",
                            flush=True,
                        )
                    # Constant 32K local tokens/GPU (16Kx16 -> 32Kx8): OOM-proof for L>=20 D=1024!
                    stages = [
                        (T1, B1, float(args.stage1_end)),
                        (T2, B2, 2.0),
                    ]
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

        win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        layer_windows = []
        for l_i in range(args.layers):
            if win_sched:
                w_raw = int(win_sched[l_i % len(win_sched)])
                layer_windows.append(-1 if (w_raw < 0 or l_i == args.layers - 1) else w_raw)
            else:
                pat = args.window_pattern.upper()
                is_long = (pat[l_i % len(pat)] == "L") or (l_i == args.layers - 1)
                layer_windows.append(-1 if is_long else int(args.short_window))

        rd_active_box = [bool(args.repo_disjoint_ranks) and (world > 1) and bool(sel_stats.get("use_repo", False))]
        rd_stats_box = [{}]
        if rd_active_box[0]:
            _, rd_stats_box[0] = assign_repo_disjoint_ranks(
                offs, repo_ids_box[0], resampler_box[0].sample_mask(0), world, T_final,
                bool(args.one_win_per_sess), args.seed + 505, 0,
            )

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            if rd_active_box[0]:
                rd_pack = pack_epoch_repo_disjoint_bins(
                    offs, T_stage, repo_ids_box[0], world, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    seed=args.seed + 505,
                    layer_windows=layer_windows,
                )
                if rd_pack is not None:
                    return (rd_pack[0], rd_pack[1], rd_pack[2], True)
            bins, sb, bc = pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
            )
            return (bins, sb, bc, False)

        epoch_cache = {}
        for (T_s, _, _) in stages:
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
            use_kv_sink=bool(args.use_kv_sink),
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            s_iso_init=float(args.s_iso_init),
            ctw0_diag_init=float(args.ctw0_diag_init),
            ctw0_bias_init=float(args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
            drop_emb=float(args.drop_emb),
            neftune_rel=float(args.neftune_rel),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        surf_rows_all = None
        if int(args.use_in_surface) or int(args.use_surf_head):
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(*ctok.special_tokens.values(), ctok.bos_id, ctok.eos_id),
            ).to(device=device, dtype=torch.long)
        if int(args.use_in_surface):
            model.surface_rows = surf_rows_all.clone()
            LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
        if int(args.use_surf_head):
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
            sand_scope=args.sand_scope,
            wd_emb=float(args.wd_emb),
            head_row_eq=float(args.head_row_eq),
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()
        rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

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

        # 9-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src`)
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
        del tagger
        tagger = None
        gc.collect()

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world,
            surf_rows=(model.head_surface_rows if int(args.use_surf_head) else None),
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

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0

            if args.beta_conf_max > 0.0:
                if t_frac <= args.conf_anneal_start:
                    beta_conf_cur = float(args.beta_conf_max)
                elif t_frac >= args.conf_anneal_end:
                    beta_conf_cur = 0.0
                else:
                    c_prog = (t_frac - args.conf_anneal_start) / max(1e-6, args.conf_anneal_end - args.conf_anneal_start)
                    beta_conf_cur = float(args.beta_conf_max) * (1.0 - c_prog)
            else:
                beta_conf_cur = 0.0

            if args.sand_scope != "none":
                if t_frac < args.sand_start_frac or t_frac >= args.sand_anneal_end:
                    sand_lam_cur = 0.0
                elif t_frac <= args.sand_anneal_start:
                    sand_lam_cur = 1.0
                else:
                    s_prog = (t_frac - args.sand_anneal_start) / max(1e-6, args.sand_anneal_end - args.sand_anneal_start)
                    sand_lam_cur = 1.0 - s_prog
            else:
                sand_lam_cur = 0.0

            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, beta_conf_cur, sand_lam_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
            fball_head_scale: float = 1.0,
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
            (
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur,
                beta_conf_cur, sand_lam_cur,
            ) = compute_aux_schedules(t_frac_cur, af_cur)

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            if bool(getattr(args, "copy_safe_conf", 1)):
                a_mask = ((cat_tgt == 6).to(torch.float32) + 2.0 * (cat_tgt == 7).to(torch.float32)) * vf
            else:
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

            sand_head_buf = (
                opt.sand_head_s_sh
                if (sand_lam_cur > 0.0 and opt.sand_head_s_sh is not None and use_ddp and world > 1)
                else None
            )
            h_ce = (
                F.dropout(h, p=float(args.drop_head), training=True)
                if (float(args.drop_head) > 0.0 and model.training)
                else h
            )
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, beta_conf_cur, sand_head_buf, float(args.z_loss),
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
                        None, 0.0, False, 0.0, None, 0.0,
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
                        None, 0.0, False, 0.0, None, 0.0,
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
                sand_strength=sand_lam_cur,
                sand_gamma=args.sand_gamma,
                sand_floor=args.sand_floor,
                sW_full_or_pad=ce_ws.sW_bf16_pad,
                fball_head_scale=fball_head_scale,
            )
            st["beta_conf"] = beta_conf_cur
            st["sand_lam"] = sand_lam_cur
            st["fbh"] = fball_head_scale

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    mtp_wd = mtp_opt.defaults["weight_decay"] * (mtp_lr / max(1e-12, peak_mtp_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = mtp_wd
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

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            )
            for _ in range(n_warm):
                b_warm = warm_loader.next(device)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
            warm_loader.stop()
            del warm_loader

        model.load_state_dict(init_sd)
        del init_sd
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        gc.collect()

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        bpe_tables = build_bpe_unmerge_tables(ctok) if float(args.bpe_unmerge_p) > 0.0 else None
        p_t0_init, p_t1_init, p_t2_init = compute_extra_probs(extra_mode, 0.0)
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            bpe_tables=bpe_tables,
            bpe_unmerge_p=float(args.bpe_unmerge_p),
            bpe_unmerge_rec=int(args.bpe_unmerge_rec),
            extra_pool=extra_pool,
            p_t0=p_t0_init,
            p_t1=p_t1_init,
            p_t2=p_t2_init,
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
                f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                f"probe9={[int(x) for x in probe_counts.tolist()]} "
                f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats} "
                f"groupb=(beta_conf={args.beta_conf_max}@{args.conf_anneal_start}..{args.conf_anneal_end},"
                f"sand={args.sand_scope}:g{args.sand_gamma}:f{args.sand_floor}@{args.sand_start_frac}..{args.sand_anneal_start}..{args.sand_anneal_end},"
                f"rd={rd_active_box[0]}:{rd_stats_box[0]})",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        smoke_mode = 0 < args.max_steps <= 16
        post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            budget_s = min(
                max(30.0, raw_budget_s - post_res),
                max(30.0, float(args.target_train_wall) - wall_so_far - post_res),
            )
        else:
            budget_s = max(30.0, raw_budget_s - post_res)
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"post_reserve={post_res:.1f}s train_budget={budget_s:.1f}s",
                flush=True,
            )

        # 8. Clocked 900.0s Training Loop + Strictly In-Clock Unified 3TS DynEval Calibration
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        dyn_calibrated = False
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        dyn_info = {"status": "disabled" if not args.dyn_eval else "pending"}
        head_fisher = None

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
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))
            if bpe_tables is not None:
                loader.bpe_unmerge_p = float(args.bpe_unmerge_p) if t_frac_sched < float(args.bpe_unmerge_end_frac) else 0.0
            if extra_pool is not None:
                loader.p_t0, loader.p_t1, loader.p_t2 = compute_extra_probs(extra_mode, t_frac_sched)
                if rank == 0 and (not smoke_mode) and t_frac_sched >= 0.79 and extra_proc is not None:
                    try:
                        if extra_proc.poll() is None:
                            extra_proc.terminate()
                    except Exception:
                        pass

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

            # Exact analytical WSD LR-integral head-only Frobenius contraction (`lm_head.weight` ONLY; trunk fixed at 1.00)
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

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                fball_head_scale=fbh_scale_cur,
            )

            # Zero-comm ZeRO-1 Shard-Local Cooldown SWA (`t_frac >= swa_start`) + Spherical Power-EMA (`t_frac >= pema_start`)
            swa_start_eff = min(float(args.swa_start), 0.50) if smoke_mode else float(args.swa_start)
            if bool(args.use_swa) and t_frac_sched >= swa_start_eff:
                swa_int = 1 if smoke_mode else max(1, int(args.swa_every))
                if (opt.swa_n == 0) or (step % swa_int == 0):
                    opt.update_swa()
            pema_start_eff = min(float(args.pema_start), 0.50) if smoke_mode else float(args.pema_start)
            if bool(args.use_pema) and t_frac_sched >= pema_start_eff:
                pema_int = 1 if smoke_mode else max(1, int(args.pema_every))
                if (opt.pema_n == 0) or (step % pema_int == 0):
                    opt.update_pema(gamma=float(args.pema_gamma))
                    if float(args.pema_gamma2) > 0.0:
                        opt.update_pema2(gamma=float(args.pema_gamma2))

            should_cal_now = False
            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or should_cal_now
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 24.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(clock.total())
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not should_cal_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = clock.total()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                gb_str = ""
                if float(st.get("beta_conf", 0.0)) > 0.0 or float(st.get("sand_lam", 0.0)) > 0.0 or float(st.get("fbh", 1.0)) < 0.9999:
                    parts_gb = []
                    if args.beta_conf_max > 0.0:
                        parts_gb.append(f"bc={float(st.get('beta_conf', 0.0)):.3f}")
                    if float(args.fball_head_final_scale) < 0.9999:
                        parts_gb.append(f"fbh={float(st.get('fbh', 1.0)):.3f}")
                    if args.sand_scope != "none":
                        ah = float(st["sand_agr_head"].item()) if "sand_agr_head" in st else 0.0
                        ae = float(st["sand_agr_emb"].item()) if "sand_agr_emb" in st else 0.0
                        parts_gb.append(f"sand={float(st.get('sand_lam', 0.0)):.2f}(h={ah:.2f},e={ae:.2f})")
                    gb_str = " " + " ".join(parts_gb)
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}){gb_str}",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
            if not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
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

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total())
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, budget_s)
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

                    # Hot-swap completed background `AsyncMetadataScanner` plan at Stage 1->2 boundary (`~2ms`)!
                    if meta_pending:
                        if rank == 0:
                            try:
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    hold2, excl2 = refine_holdout_on_hotswap(offs, act_m2, prompt_hashes, holdout_docs)
                                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                        offs, act_m2, prompt_hashes, excl2,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                    )
                                    sel_stats2["meta_hotswapped"] = True
                                    k_seen2 = int(args.mem_gap_docs) if bool(args.measure_mem_gap) else 0
                                    if 0 < args.max_steps <= 16 and k_seen2 > 0:
                                        k_seen2 = min(4, max(2, len(offs) // 16))
                                    seen2 = pick_matched_seen_docs(offs, hold2, p_inc2, k_seen2, args.seed)
                                    hold_tx2, seen_tx2 = [], []
                                    if need_holdout or (bool(args.measure_mem_gap) and seen2):
                                        _st_hs, _so_hs = load_source_tokens(train_dir)
                                        _sd_hs = SourceDecoder(tok_src_path)
                                        if need_holdout:
                                            hold_tx2 = [
                                                _sd_hs.decode_body(_st_hs, int(_so_hs[int(doc_indices[d_i]), 0]), int(_so_hs[int(doc_indices[d_i]), 1]))[0]
                                                for d_i in hold2
                                            ]
                                        if bool(args.measure_mem_gap) and seen2:
                                            seen_tx2 = [
                                                _sd_hs.decode_body(_st_hs, int(_so_hs[int(doc_indices[d_i]), 0]), int(_so_hs[int(doc_indices[d_i]), 1]))[0]
                                                for d_i in seen2
                                            ]
                                        del _st_hs, _so_hs, _sd_hs
                                        gc.collect()
                                    hs_pkg = ("swapped", hold2, sorted(excl2), seen2, p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2, hold_tx2, seen_tx2)
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, [], [])
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, [], [])
                            except Exception as _hs_exc:
                                print(f"[meta_hotswap] rank-0 exception caught before broadcast: {_hs_exc!r}", flush=True)
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, None, 0.0, f"exc:{type(_hs_exc).__name__}", [], [])
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            _, holdout_docs, excl2_l, seen_eval_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err, hold_tx2, seen_tx2 = hs_pkg
                            holdout_set = set(excl2_l)
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
                            repo_ids_box[0] = repo_ids
                            rd_active_box[0] = bool(args.repo_disjoint_ranks) and (world > 1) and bool(sel_stats.get("use_repo", False))
                            if rd_active_box[0]:
                                _, rd_stats_box[0] = assign_repo_disjoint_ranks(
                                    offs, repo_ids_box[0], resampler_box[0].sample_mask(0), world, T_final,
                                    bool(args.one_win_per_sess), args.seed + 505, 0,
                                )
                            epoch_cache.clear()
                            if need_holdout:
                                holdout_texts = hold_tx2
                            if bool(args.measure_mem_gap) and seen_eval_docs:
                                seen_eval_texts = seen_tx2
                            if rank == 0:
                                print(
                                    f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats} "
                                    f"rd={rd_active_box[0]}:{rd_stats_box[0]}",
                                    flush=True,
                                )
                        elif hs_pkg[0] == "failed":
                            meta_pending = False
                            meta_s, meta_err = hs_pkg[7], hs_pkg[8]
                            if rank == 0:
                                print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    p_t0_st, p_t1_st, p_t2_st = compute_extra_probs(extra_mode, t_frac_sched)
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        bpe_tables=bpe_tables,
                        bpe_unmerge_p=(float(args.bpe_unmerge_p) if t_frac_sched < float(args.bpe_unmerge_end_frac) else 0.0),
                        bpe_unmerge_rec=int(args.bpe_unmerge_rec),
                        extra_pool=extra_pool,
                        p_t0=p_t0_st,
                        p_t1=p_t1_st,
                        p_t2=p_t2_st,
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
        t_train_done = float(clock.total()) if rank == 0 else elapsed_s

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Strictly IN-CLOCK post-trunk pipeline: SWA/PEMA Gate -> Static TempCal -> MemGap -> Optional DynEval -> Causality Gate
        in_post_clock = False
        if not clock.init().done:
            clock.start()
            in_post_clock = True

        model.eval()
        row_nu_final = opt.sync_fp32_to_model()
        head_fisher = build_head_fisher_precond(
            row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
        )

        # Split unseen holdout docs into 2 disjoint halves:
        #   Split A (`cal_texts`): SWA/PEMA vs Final gate + optional DynEval calibration
        #   Split B (`stack_texts`): Static Temperature Calibration
        n_hold = len(holdout_texts)
        n_split = max(1, n_hold // 2) if n_hold >= 2 else n_hold
        cal_texts = holdout_texts[:n_split]
        stack_texts = holdout_texts[n_split:] if n_hold >= 2 else holdout_texts

        # A. OOS Gate on unseen Split A: {Final FP32, SWA, Sph-SWA, SphereBlend50, Sph-PEMA(1.94), Sph-PEMA(3.50)}
        swa_info = {
            "enabled": bool(args.use_swa or args.use_pema),
            "swa_n": int(opt.swa_n),
            "pema_n": int(opt.pema_n),
            "pema2_n": int(opt.pema2_n),
            "chosen": "final",
        }
        has_swa = bool(args.use_swa) and opt.swa_n >= 2
        has_pema = bool(args.use_pema) and opt.pema_n >= 2
        has_pema2 = bool(args.use_pema) and opt.pema2_n >= 2
        if (has_swa or has_pema or has_pema2) and len(cal_texts) > 0:
            bpb_final = eval_static_holdout_bpb(
                model, ctok, cal_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
            )
            cands = [("final", bpb_final)]
            bpb_swa = float("inf")
            bpb_sph_swa = float("inf")
            bpb_sph_blend50 = float("inf")
            if has_swa:
                opt.sync_swa_to_model(spherical=False)
                bpb_swa = eval_static_holdout_bpb(
                    model, ctok, cal_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
                )
                cands.append(("swa", bpb_swa))
                opt.sync_swa_to_model(spherical=True)
                bpb_sph_swa = eval_static_holdout_bpb(
                    model, ctok, cal_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
                )
                cands.append(("sph_swa", bpb_sph_swa))
                opt.sync_swa_blend_to_model(alpha=0.50, spherical=True)
                bpb_sph_blend50 = eval_static_holdout_bpb(
                    model, ctok, cal_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
                )
                cands.append(("sphere_blend50", bpb_sph_blend50))
            bpb_pema = float("inf")
            if has_pema:
                opt.sync_pema_to_model(spherical=True)
                bpb_pema = eval_static_holdout_bpb(
                    model, ctok, cal_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
                )
                cands.append(("sph_pema", bpb_pema))
            bpb_pema2 = float("inf")
            if has_pema2:
                opt.sync_pema2_to_model(spherical=True)
                bpb_pema2 = eval_static_holdout_bpb(
                    model, ctok, cal_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
                )
                cands.append(("sph_pema_sharp", bpb_pema2))
            best_name, best_bpb = min(cands, key=lambda kv: kv[1] if math.isfinite(kv[1]) else float("inf"))
            if best_name == "final":
                opt.restore_final_to_model()
            elif best_name == "swa":
                opt.sync_swa_to_model(spherical=False)
            elif best_name == "sph_swa":
                opt.sync_swa_to_model(spherical=True)
            elif best_name == "sphere_blend50":
                opt.sync_swa_blend_to_model(alpha=0.50, spherical=True)
            elif best_name == "sph_pema":
                opt.sync_pema_to_model(spherical=True)
            elif best_name == "sph_pema_sharp":
                opt.sync_pema2_to_model(spherical=True)
            swa_info.update({
                "chosen": best_name,
                "bpb_final": round(bpb_final, 6) if math.isfinite(bpb_final) else None,
                "bpb_swa": round(bpb_swa, 6) if math.isfinite(bpb_swa) else None,
                "bpb_sph_swa": round(bpb_sph_swa, 6) if math.isfinite(bpb_sph_swa) else None,
                "bpb_sphere_blend50": round(bpb_sph_blend50, 6) if math.isfinite(bpb_sph_blend50) else None,
                "bpb_pema": round(bpb_pema, 6) if math.isfinite(bpb_pema) else None,
                "bpb_pema_sharp": round(bpb_pema2, 6) if math.isfinite(bpb_pema2) else None,
                "gain_bpb": round(bpb_final - best_bpb, 6) if (math.isfinite(bpb_final) and math.isfinite(best_bpb)) else None,
            })
            if rank == 0:
                print(f"[swa-pema-gate] {swa_info}", flush=True)
        opt.clear_swa()
        opt.clear_pema()
        opt.clear_pema2()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Bit-exact compile-away fold of DualSurface (`InSurface` + `SurfHead`) into standard MHGAU weights (`0.000s` eval cost!)
        if getattr(model, "surface_rows", None) is not None and model.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
            model.surface_rows = None
        if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
            model.head_surface_rows = None
        model.mark_weights_dirty()

        # A1. Single-Pass Static Temperature Calibration (`0.80..1.22`, folded into `lm_head.weight` -> 0.00s eval overhead)
        # Strictly on disjoint unseen Split B (`stack_texts`) so Split A selection & Split B calibration never overlap!
        temp_cal_info = {"enabled": bool(args.temp_cal), "applied": False}
        if bool(args.temp_cal) and len(stack_texts) > 0:
            t_tc0 = time.perf_counter()
            tc_res = calibrate_temperature_static(
                model, ctok, stack_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
            )
            tc_res["eval_s"] = round(time.perf_counter() - t_tc0, 2)
            temp_cal_info.update(tc_res)
            if rank == 0:
                print(f"[temp-cal] {temp_cal_info}", flush=True)

        # A2. Group B Memorization-Gap Telemetry: matched `seen_train` vs `unseen_repo_holdout` (strictly `/data/train`)
        mem_gap_info = {"enabled": bool(args.measure_mem_gap)}
        if bool(args.measure_mem_gap) and len(seen_eval_texts) > 0 and len(holdout_texts) > 0:
            t_mg0 = time.perf_counter()
            unseen_bpb = eval_static_holdout_bpb(
                model, ctok, holdout_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
            )
            seen_bpb = eval_static_holdout_bpb(
                model, ctok, seen_eval_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
            )
            mem_gap_info.update({
                "n_seen": len(seen_eval_texts),
                "n_unseen": len(holdout_texts),
                "seen_bpb": round(seen_bpb, 6) if math.isfinite(seen_bpb) else None,
                "unseen_bpb": round(unseen_bpb, 6) if math.isfinite(unseen_bpb) else None,
                "mem_gap": round(unseen_bpb - seen_bpb, 6) if (math.isfinite(unseen_bpb) and math.isfinite(seen_bpb)) else None,
                "eval_s": round(time.perf_counter() - t_mg0, 2),
            })
            if rank == 0:
                print(f"[mem-gap] {mem_gap_info}", flush=True)

        # B. Optional Spherical Head DynEval calibration on unseen Split A (disabled for pure-static runs)
        if bool(args.dyn_eval) and len(cal_texts) > 0:
            dyn_cfg, dyn_info = calibrate_dynamic_eval(
                model, ctok, head_fisher, cal_texts,
                seq_len=T_final, dyn_chunk=args.dyn_chunk,
                device=device, rank=rank, world=world, use_ddp=use_ddp,
                smoke_mode=smoke_mode,
            )
            if rank == 0:
                print(f"[dyn-cal] {dyn_info}", flush=True)

        # C. Strict Causality + Statelessness Gate (rank 0)
        stack_cau = 0.0
        if rank == 0:
            stack_cau = verify_stack_causality(
                model, ctok, device, T_final, dyn_cfg, head_fisher
            )
            if not (math.isfinite(stack_cau) and stack_cau <= 1e-4):
                print(f"[stack-causality] WARN diff={stack_cau:.3e}, disabling dyn_eval...", flush=True)
                if dyn_cfg.get("enabled"):
                    dyn_cfg = {"enabled": False, "lr_head": 0.0}
                    dyn_info["status"] = f"rejected_causality:{stack_cau:.3e}"
                    stack_cau = verify_stack_causality(
                        model, ctok, device, T_final, dyn_cfg, head_fisher
                    )
            print(
                f"[stack-causality] final_max_diff={stack_cau:.3e} dyn={bool(dyn_cfg.get('enabled'))}",
                flush=True,
            )

        if in_post_clock:
            clock.stop()

        t_train_done = float(clock.total()) if rank == 0 else elapsed_s

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            torch.save(head_fisher.cpu(), os.path.join(args.out, "head_fisher.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "train_summary": {
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "stages": stage_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "groupb_cfg": {
                        "sub10_proxy": bool(args.sub10_proxy),
                        "extra_mode": str(extra_mode),
                        "extra_bins_r0": dict(extra_pool.bins_served) if extra_pool is not None else {"t0": 0, "t1": 0, "t2": 0},
                        "macro_tok": int(args.macro_tok),
                        "n_sys_macros": int(retok_stats.get("n_sys_macros", 0)),
                        "ctx_bal": bool(args.ctx_bal),
                        "reg_profile": str(args.reg_profile),
                        "drop_emb": float(args.drop_emb),
                        "drop_head": float(args.drop_head),
                        "wd_emb": float(args.wd_emb),
                        "neftune_rel": float(args.neftune_rel),
                        "fball_head_final_scale": float(args.fball_head_final_scale),
                        "use_pema": bool(args.use_pema),
                        "pema_start": float(args.pema_start),
                        "pema_gamma": float(args.pema_gamma),
                        "pema_gamma2": float(args.pema_gamma2),
                        "temp_cal": bool(args.temp_cal),
                        "beta_conf_max": float(args.beta_conf_max),
                        "copy_safe_conf": bool(args.copy_safe_conf),
                        "conf_anneal_start": float(args.conf_anneal_start),
                        "conf_anneal_end": float(args.conf_anneal_end),
                        "sand_scope": str(args.sand_scope),
                        "sand_gamma": float(args.sand_gamma),
                        "sand_floor": float(args.sand_floor),
                        "sand_start_frac": float(args.sand_start_frac),
                        "sand_anneal_start": float(args.sand_anneal_start),
                        "sand_anneal_end": float(args.sand_anneal_end),
                        "bpe_unmerge_p": float(args.bpe_unmerge_p),
                        "bpe_unmerge_rec": int(args.bpe_unmerge_rec),
                        "bpe_unmerge_end_frac": float(args.bpe_unmerge_end_frac),
                        "repo_disjoint_ranks": bool(rd_active_box[0]),
                        "repo_disjoint_stats": rd_stats_box[0],
                    },
                    "swa_info": swa_info,
                    "temp_cal_info": temp_cal_info,
                    "mem_gap_info": mem_gap_info,
                    "dyn_calibration": dyn_info,
                    "stack_causal_max_diff": float(stack_cau),
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} swa={swa_info} temp={temp_cal_info} dyn_cal={dyn_info} cau={stack_cau:.3e}",
                flush=True,
            )
        _run_ok = True
    finally:
        if meta_scanner is not None:
            meta_scanner.close()
        if extra_proc is not None:
            try:
                extra_proc.terminate()
                extra_proc.wait(timeout=3.0)
            except Exception:
                try:
                    extra_proc.kill()
                except Exception:
                    pass
            if rank == 0 and extra_shard_dir:
                try:
                    _elog = os.path.join(extra_shard_dir, "extra_stream.log")
                    if os.path.isfile(_elog):
                        print("[extra_stream.log]\n" + open(_elog, "r", encoding="utf-8", errors="replace").read(4096), flush=True)
                except Exception:
                    pass
        if loader is not None:
            loader.stop()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if rank == 0 and extra_shard_dir and os.path.isdir(extra_shard_dir):
            shutil.rmtree(extra_shard_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
