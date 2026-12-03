"""Group B (`sr-18/exp08`): Data-Efficient 1-Pass Inkling 2 Mini (`18L x 1024D`, `[B][2.4h]`) Trainer.

Pure-static causal language model (stateless across calls and windows) trained strictly from scratch on `/data/train`
(including `/data/train/extra` when present, strictly train-split-only):
  - 1-pass Inkling 2 Mini (`18L x 1024D`, `I=3072`, `H16/KV4`, `hd=64`, `loop_num_passes=1`, `canon_q=False`,
    `indep_head=False`, `SublayerScale(2.0, 0.5)`, `DenseVE-b3` at `[L0, L3, L6, L9, L12, L15]`,
    `swa_period=6, full_attn_offset=3` -> `Full@[L3, L9, L15]`, all-`18L` Orthonormal DCT-II Split-Band FA3
    `fourier_rel_near=64, fourier_rel_freqs=32`, `n_layers_per_attn_res_block=3`, `ar_reset_boundary=True`,
    `<eos>`-isolated `SmearGate`, `KP=8` In-Slot Boundary `MSAR-12`, SMEM `FusedDenseBF16CE`)
  - Compile-away 4-channel subword `DualSurface` + `RowEq(0.15)` (folded into `embed` & `lm_head` before save)
  - `SystemBodyMacro` BPE (`V=32,768`, `sys_macro_strip_bpe=0`) + Sqrt-Repo-Balanced `<tool_args>` `lse=0` Readout Prior
  - `UST-14` zero-hardcoding `<think>`-resolved `extra/` discovery + `mask_unmapped_and_loop_cats(loop_k=3)` +
    primary-epoch (`>= 0.85`) gate + `PropExact(alpha=0.10)` `<tool_args>`-proportional window sampling
  - `--wsd_decay 0.78` (`22%` peak-LR plateau + `78%` linear cooldown matching `[0.78, 1.00]` PEMA/SWA valley) +
    post-tournament `1/tau*` & 6-step exact convex-Newton `post_logit` `id_inv_tau[ids[t]]` calibration.
"""
import atexit
import os
import shutil
import tempfile
import time

T0 = time.perf_counter()

# Forced per-rank isolated JIT/temp dirs BEFORE `import torch` / `triton` (`nanotb/394` & shared-FS lock safety)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_rank_env_early = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
def _has_usable_shm(min_free_bytes: int = 24 << 30) -> bool:
    try:
        return (
            os.path.isdir("/dev/shm")
            and os.access("/dev/shm", os.W_OK)
            and shutil.disk_usage("/dev/shm").free >= min_free_bytes
        )
    except Exception:
        return False


_jit_parent = "/dev/shm" if _has_usable_shm() else "/tmp"
_jit_root = f"{_jit_parent}/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_rank_env_early}"
for _sub in ("", "tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(os.path.join(_jit_root, _sub) if _sub else _jit_root, exist_ok=True)
os.environ["TMPDIR"] = os.path.join(_jit_root, "tmp")
os.environ["TRITON_CACHE_DIR"] = os.path.join(_jit_root, "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(_jit_root, "inductor")
os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(_jit_root, "torch_ext")
tempfile.tempdir = os.environ["TMPDIR"]


def _cleanup_jit_root(path: str):
    if path and os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_jit_root, _jit_root)

import argparse
import collections
import dataclasses
from datetime import timedelta
import hashlib
import heapq
import json
import math
import multiprocessing
import queue
import re
import struct
import subprocess
import sys
import threading
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

if torch.cuda.is_available():
    import torch._dynamo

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

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
from bpe_buffer import worker_encoder
import cuda_kernels as CK
import group_b_data_engine as gb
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


def _resolve_data_paths(data_arg: str):
    """Accepts either `--data /data` (containing `train/` and `tokenizer/`) or `--data /data/train` directly."""
    d_abs = os.path.abspath(data_arg)
    cand_train = os.path.join(d_abs, "train")
    if os.path.isdir(cand_train) and (
        os.path.isfile(os.path.join(cand_train, "tokens.bin"))
        or os.path.isdir(os.path.join(cand_train, "shards"))
    ):
        return d_abs, cand_train
    if os.path.isfile(os.path.join(d_abs, "tokens.bin")) or os.path.isdir(os.path.join(d_abs, "shards")):
        parent = os.path.dirname(d_abs) if os.path.basename(d_abs) == "train" else d_abs
        return parent, d_abs
    return d_abs, cand_train


def _read_run_budget_seconds(out_dir: str, default_s: float = 9000.0) -> float:
    """Self-contained budget reader (`nanotb/391` & `nanotb/409` safe)."""
    for env_k in ("NANOTB_BUDGET_SECONDS", "TRAIN_BUDGET_SECONDS"):
        v_env = os.environ.get(env_k)
        if v_env:
            try:
                val = float(v_env)
                if val > 0.0:
                    return val
            except ValueError:
                pass
    for p_cand in (
        os.path.join(out_dir, "budget.json") if out_dir else "",
        os.path.join(HERE, "budget.json"),
    ):
        if p_cand and os.path.isfile(p_cand):
            try:
                with open(p_cand, "r", encoding="utf-8") as f:
                    bj = json.load(f)
                for k in ("train_seconds", "budget_seconds", "wall_seconds", "seconds"):
                    if k in bj and bj[k] is not None and float(bj[k]) > 0.0:
                        return float(bj[k])
            except Exception:
                pass
    return float(default_s)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Unlooped 1-Pass Inkling 2 Mini (`18L x 1024D`, `I=3072`, `H16/KV4 x 64`, DCT-II Split-Band FA3, Smear + Boundary MSAR-12)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--swa_period", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--canon_q", type=int, default=0)
    ap.add_argument("--indep_head", type=int, default=0)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--dense_ve_mode", type=str, default="b3")
    ap.add_argument("--pack_proj", type=int, default=0)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_msar", type=int, default=1)
    ap.add_argument("--dual_surface", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--tau_calibrate", type=int, default=1)
    ap.add_argument("--post_id_inv_tau", type=int, default=1)
    ap.add_argument("--post_tau_steps", type=int, default=6)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=18)
    ap.add_argument("--loop_end", type=int, default=18)
    ap.add_argument("--attn_res_block", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--split_checkpoint_loop", type=int, default=0)
    # Constant-N_loc 3-Stage Progressive Schedule + `wsd_decay=0.78` (`78%` Linear Cooldown into PEMA/SWA) + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage3_grad_accum", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.16)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Group B Data Engine v3: MP-OSC + `PropExact` Window Sampling + `UST-13` `extra/` Streaming
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--max_wins_per_sess", type=int, default=2)
    ap.add_argument("--win_sample_mode", type=str, default="prop_exact", choices=("rot", "prop_exact"))
    ap.add_argument("--prop_exact_alpha", type=float, default=0.10)
    ap.add_argument("--ctx_warmup", type=int, default=2048)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--res0_rel_stage3", type=float, default=0.10)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--repo_norm_q", type=int, default=0)
    ap.add_argument("--mp_osc", type=int, default=1)
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_prob_max", type=float, default=0.45)
    ap.add_argument("--extra_plateau_frac", type=float, default=0.58)
    ap.add_argument("--extra_end_frac", type=float, default=0.76)
    ap.add_argument("--extra_min_primary_epochs", type=float, default=0.85)
    ap.add_argument("--extra_probe_lines", type=int, default=128)
    ap.add_argument("--extra_timeout_s", type=float, default=95.0)
    ap.add_argument("--extra_loop_k", type=int, default=3)
    ap.add_argument("--meta_timeout_s", type=float, default=95.0)
    # CustomTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + system_bodies macros (`strip_sys_bpe=0`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--use_system_macros", type=int, default=1)
    ap.add_argument("--sys_macro_strip_bpe", type=int, default=0)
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
    ap.add_argument("--w_tool", type=float, default=0.22)
    ap.add_argument("--ls_nonargs", type=float, default=0.15)
    ap.add_argument("--args_prior_scale", type=float, default=0.25)
    ap.add_argument("--args_prior_repo_bal", type=int, default=1)
    ap.add_argument("--anneal_start", type=float, default=0.72)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # SMEM CE + Regularization + Hyperball SWA/PEMA + Clock-Free `[B][2.4h]` Wall Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--swa_k", type=int, default=6)
    ap.add_argument("--swa_start", type=float, default=0.78)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--curve_equal_step", type=int, default=3349)
    ap.add_argument("--telemetry_1h_s", type=float, default=3420.0)
    ap.add_argument("--post_reserve_s", type=float, default=55.0)
    ap.add_argument("--target_train_wall", type=float, default=8460.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--step_wall_cap", type=float, default=8700.0)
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
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')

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
    ml = re_lang.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lk = ml.group(1).decode("utf-8", "ignore").strip().lower().replace("\t", " ").replace("\n", " ") if ml else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\n")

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
                lk = str(d.get("language") or "").strip().lower().replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").strip().lower().replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\n")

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

    def cleanup_tmp(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass
        self._tmp_path = None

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
                        if len(parts) >= 4:
                            langs[n_read] = parts[3]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs)
            return self.result, time.perf_counter() - self._t0, None
        except Exception as exc:
            self.error = str(exc)
            return None, time.perf_counter() - self._t0, self.error
        finally:
            self.elapsed_s = time.perf_counter() - self._t0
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


_OS_SYS_ROOTS = frozenset({
    "usr", "bin", "sbin", "lib", "lib64", "etc", "var", "tmp", "proc", "sys", "dev", "opt", "run", "boot", "mnt",
})
_RE_GENERIC_POSIX_DIR = re.compile(
    r"(?:^|[\s\"'=(])/(?!/)([a-zA-Z0-9_.\-]{2,32})/([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str, user_start: int = 0) -> str:
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_GENERIC_POSIX_DIR.finditer(scan):
        root_seg = m.group(1).lower()
        if root_seg in _OS_SYS_ROOTS:
            continue
        name = m.group(2).lower()
        if name not in _OS_SYS_ROOTS and name not in ("venv", "conda", "include", "share", "local", "cache"):
            c[name] += 1
    return c.most_common(1)[0][0] if c else ""


_RE_EXT_HINT_STR = re.compile(r"\b[\w.\-/]{1,80}\.([a-zA-Z0-9]{1,8})\b")
_IGNORE_EXTS = frozenset({
    "json", "jsonl", "md", "txt", "rst", "yml", "yaml", "toml", "ini", "cfg",
    "lock", "log", "csv", "tsv", "xml", "svg", "png", "jpg", "gz", "tar",
    "bak", "orig", "rej", "patch", "diff", "out", "err", "tmp", "env",
})


def _extract_ext_hint_str(s: str) -> str:
    scan = s[:16384]
    c = collections.Counter()
    for m in _RE_EXT_HINT_STR.finditer(scan):
        ext = m.group(1).lower()
        if ext not in _IGNORE_EXTS and not ext.isdigit():
            c[ext] += 1
    return f"ext:{c.most_common(1)[0][0]}" if c else ""


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    nm = _extract_repo_name_str(s, user_start=user_start)
    return _hash64_nonzero(nm.encode("utf-8")) if nm else 0


def fit_copy_tokenizer(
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
    strip_sys_bpe: bool = True,
) -> M.CustomTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer strictly on `--data/train`."""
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

    bodies = []
    if use_system_macros and src_dec.eot_id is not None:
        counts_sys = collections.Counter()
        n_sys_scan = min(512 if strip_sys_bpe else 128, len(cand_idxs))
        for idx in cand_idxs[:n_sys_scan]:
            slo_b, shi_b = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[slo_b:min(shi_b, slo_b + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, slo_b, slo_b + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        counts_sys[body] += 1
        max_macros = 12 if strip_sys_bpe else 4
        min_macro_cnt = 3 if strip_sys_bpe else 4
        bodies = [body for body, n in counts_sys.most_common(max_macros) if n >= min_macro_cnt]

    sys_prefixes = [M.SYSTEM_HEADER + b_sys for b_sys in bodies] if (strip_sys_bpe and bodies) else []
    chunks = []
    for s in texts:
        sc = s
        if sys_prefixes:
            for sp in sys_prefixes:
                if sc.startswith(sp):
                    sc = sc[len(sp):]
                    break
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
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in (tempfile.gettempdir(), fallback_parent):
        try:
            if base and os.path.isdir(base) and os.access(base, os.W_OK):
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


# --------- exact 9-category escape-aware prequential + hindsight copy-source tagger (`merged_cats.u8`)
from atomic_tagger import AtomicThinkMixin


class _BaseToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices."""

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

    def tag_session_slice(
        self,
        ids_no_eos: np.ndarray,
        c_lo: int,
        c_hi: int,
        mask_empty_args: bool = False,
        foreign_eof_b: bytes = b"",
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
                    arg_matches = list(ARGS_B.finditer(b_raw, pos))
                    arg_spans = []
                    empty_spans = []
                    for m in arg_matches:
                        s_a, e_a = m.start(1), m.end(1)
                        if mask_empty_args and b_raw[s_a + 1:e_a - 1].strip() == b"":
                            empty_spans.append((m.start(), m.end()))
                        else:
                            arg_spans.append((s_a, e_a))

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
                    if empty_spans:
                        es_arr = np.array([x[0] for x in empty_spans], dtype=np.int64)
                        ee_arr = np.array([x[1] for x in empty_spans], dtype=np.int64)
                        je = np.searchsorted(es_arr, last_b, side="right") - 1
                        is_emp = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                        body_cat[is_emp] = 10
                    if foreign_eof_b:
                        fe_idx = b_raw.find(foreign_eof_b)
                        if fe_idx >= 0:
                            tok_starts = ends - lens
                            loc_cat[:len(body_ids)][valid_tok & (ends > fe_idx)] = 10
                            if has_eot and fe_idx <= len(b_raw):
                                loc_cat[-1] = 10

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
    counts = np.zeros(12, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=12)[:12]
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
        repos = meta[1]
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
    repo_norm_q: bool = True,
    max_wins_per_sess: int = 2,
    mp_osc: bool = True,
):
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    if one_win_per_sess:
        mw = max(1, int(max_wins_per_sess))
        if mw > 1:
            eff_L = np.where(lens >= 2 * T, np.minimum(lens, mw * T), np.minimum(lens, T)).astype(np.float64)
        else:
            eff_L = np.minimum(lens, T).astype(np.float64)
    else:
        eff_L = lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr = meta[0]
        repos = meta[1]
        insts = meta[2]
        langs = meta[3] if len(meta) >= 4 else ([""] * N)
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
        r1_lens = lens[(res_arr == 1) & (~is_hold)]
        med_r1 = float(np.median(r1_lens)) if len(r1_lens) >= 8 else float(max(1, med_len))
        len_damp = np.where(
            (res_arr == 0) & (lens > med_r1),
            (med_r1 / np.maximum(lens.astype(np.float64), med_r1)) ** 0.35,
            1.0,
        )
        q_raw[res_arr == 0] *= float(res0_rel)
        q_raw *= len_damp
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
    n_strata = 1
    mp_max_drift = 0.0
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff or tot_eff <= 0.0:
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        elif mp_osc:
            strat_toks = collections.Counter()
            for i in range(N):
                if not is_hold[i]:
                    sk = langs[i] if langs[i] else "__unk__"
                    strat_toks[sk] += eff_L_train[i]
            min_strat_mass = max(float(T) * 2.0, 0.0005 * tot_eff)
            valid_strata = {k for k, v in strat_toks.items() if k != "__unk__" and v >= min_strat_mass}
            by_stratum = collections.defaultdict(list)
            for i in range(N):
                if not is_hold[i]:
                    sk = langs[i] if (langs[i] in valid_strata) else "__other__"
                    by_stratum[sk].append(i)
            n_strata = len(by_stratum)
            p_inc_f64 = np.zeros(N, dtype=np.float64)
            for grp_idxs in by_stratum.values():
                idx_a = np.asarray(grp_idxs, dtype=np.int64)
                el_g = eff_L_train[idx_a]
                sc_g = score[idx_a]
                tot_g = float(el_g.sum())
                tgt_g = float(tier_a_frac) * tot_g
                if tot_g <= 0.0:
                    continue
                if tgt_g >= 0.999 * tot_g or float(np.sum((sc_g > 0.0) * el_g)) <= tgt_g:
                    p_inc_f64[idx_a] = np.where(sc_g > 0.0, 1.0, 0.0)
                else:
                    max_pos_sc = float(np.min(sc_g[sc_g > 0.0])) if np.any(sc_g > 0.0) else 1.0
                    lo_g, hi_g = 0.0, max(256.0, 2.0 / max(1e-9, max_pos_sc))
                    for _ in range(52):
                        mid_g = 0.5 * (lo_g + hi_g)
                        if float(np.sum(np.minimum(1.0, mid_g * sc_g) * el_g)) < tgt_g:
                            lo_g = mid_g
                        else:
                            hi_g = mid_g
                    p_inc_f64[idx_a] = np.minimum(1.0, 0.5 * (lo_g + hi_g) * sc_g)
            kept_tot = max(1.0, float(np.sum(p_inc_f64 * eff_L_train)))
            for grp_idxs in by_stratum.values():
                idx_a = np.asarray(grp_idxs, dtype=np.int64)
                p_orig = float(eff_L_train[idx_a].sum()) / tot_eff
                p_kept = float(np.sum(p_inc_f64[idx_a] * eff_L_train[idx_a])) / kept_tot
                mp_max_drift = max(mp_max_drift, abs(p_kept - p_orig))
            p_inc = p_inc_f64.astype(np.float32)
            p_inc[is_hold] = 0.0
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
        "mp_osc": bool(mp_osc),
        "n_strata": int(n_strata),
        "mp_max_drift": float(f"{mp_max_drift:.3e}"),
        "res0_rel": float(res0_rel),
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


def build_arg_block_cumsum(cats_mmap: np.ndarray, block: int = 256) -> np.ndarray:
    """Fast chunked `O(N)` builder for `int32` block-256 cumulative `<tool_args>` counts (`~26 MB` for `1.7B` toks)."""
    n_tot = int(len(cats_mmap))
    blk = max(1, int(block))
    n_blk = (n_tot + blk - 1) // blk
    cs = np.zeros(n_blk + 1, dtype=np.int64)
    if n_tot == 0:
        return cs
    chunk_blks = 65536  # 16M uint8 tokens per sequential read
    pos_b = 0
    acc = 0
    while pos_b < n_blk:
        end_b = min(n_blk, pos_b + chunk_blks)
        lo_t = pos_b * blk
        hi_t = min(n_tot, end_b * blk)
        sl = np.asarray(cats_mmap[lo_t:hi_t], dtype=np.uint8)
        is_arg = ((sl == 6) | (sl == 7)).astype(np.uint8)
        rem = (end_b - pos_b) * blk - len(is_arg)
        if rem > 0:
            is_arg = np.pad(is_arg, (0, rem), mode="constant")
        blk_cnts = is_arg.reshape(end_b - pos_b, blk).sum(axis=1, dtype=np.int64)
        c_loc = np.cumsum(blk_cnts, dtype=np.int64) + acc
        cs[pos_b + 1:end_b + 1] = c_loc
        acc = int(c_loc[-1])
        pos_b = end_b
    return cs


def _approx_arg_count(arg_blk_cs: np.ndarray, a_lo: int, a_hi: int, block: int = 256) -> float:
    if a_hi <= a_lo or arg_blk_cs is None or len(arg_blk_cs) <= 1:
        return 0.0
    b0 = max(0, int(a_lo) // block)
    b1 = min(len(arg_blk_cs) - 1, (int(a_hi) + block - 1) // block)
    return float(max(0, int(arg_blk_cs[b1]) - int(arg_blk_cs[b0])))


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    max_wins_per_sess: int = 2,
    win_sample_mode: str = "rot",
    prop_exact_alpha: float = 0.10,
    arg_blk_cs: np.ndarray = None,
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    mw = max(1, int(max_wins_per_sess))
    use_prop = (str(win_sample_mode) == "prop_exact") and (arg_blk_cs is not None)
    alpha_pe = max(1e-4, float(prop_exact_alpha))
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
            k_emit = min(mw, max(1, n_win // 2)) if (mw > 1 and n >= 2 * T and n_win >= 3) else 1
            seen_w = set()
            if use_prop and n_win > k_emit:
                w_spans = []
                w_cnts = np.empty(n_win, dtype=np.float64)
                for w_i in range(n_win):
                    if w_i == 0:
                        w_lo, w_hi, w_sf = slo, slo + T, 0
                    elif w_i == n_win - 1:
                        w_lo, w_hi, w_sf = shi - T, shi, warm
                    else:
                        off_w = w_i * S
                        w_lo, w_hi, w_sf = slo + off_w, slo + off_w + T, warm
                    w_spans.append((w_lo, w_hi, w_sf))
                    w_cnts[w_i] = _approx_arg_count(arg_blk_cs, w_lo + w_sf, w_hi)
                mean_c = float(w_cnts.mean())
                wts = w_cnts + alpha_pe * max(1.0, mean_c)
                wt_sum = float(wts.sum())
                if wt_sum > 0.0:
                    cdf = np.cumsum(wts) / wt_sum
                    cdf[-1] = 1.0
                    u_base = ((hv * 0.6180339887498949) + float(epoch) * 0.3819660112501051) % 1.0
                    for j_w in range(k_emit):
                        q_u = (u_base + (j_w + 0.5) / float(k_emit)) % 1.0
                        w = min(n_win - 1, max(0, int(np.searchsorted(cdf, q_u, side="right"))))
                        tries = 0
                        while w in seen_w and tries < n_win:
                            w = (w + 1) % n_win
                            tries += 1
                        if w in seen_w:
                            continue
                        seen_w.add(w)
                        w_lo, w_hi, w_sf = w_spans[w]
                        full_bins.append([(s_idx, w_lo, w_hi, w_sf)])
                    continue

            step_w = max(2, n_win // k_emit) if k_emit > 1 else 1
            for j_w in range(k_emit):
                w = (int(epoch) * k_emit + hv + j_w * step_w) % n_win
                if w in seen_w:
                    continue
                seen_w.add(w)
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
    max_wins_per_sess: int = 2,
    win_sample_mode: str = "rot",
    prop_exact_alpha: float = 0.10,
    arg_blk_cs: np.ndarray = None,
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
                max_wins_per_sess=max_wins_per_sess,
                win_sample_mode=win_sample_mode, prop_exact_alpha=prop_exact_alpha, arg_blk_cs=arg_blk_cs,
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
                        max_wins_per_sess=max_wins_per_sess,
                        win_sample_mode=win_sample_mode, prop_exact_alpha=prop_exact_alpha, arg_blk_cs=arg_blk_cs,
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
    offs: np.ndarray = None,
    canon_lut: np.ndarray = None,
):
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            loc_cats = cats_mmap[a_lo + sf:a_hi].copy()
            # Antecedent-consistent `cat=7 -> cat=6` re-tagging when window starts mid-session (`a_lo > slo`)
            if offs is not None and canon_lut is not None and a_lo > int(offs[s_idx, 0]) and L >= 2:
                copy_rel = np.flatnonzero(loc_cats == 7) + sf
                copy_rel = copy_rel[copy_rel >= 1]
                if len(copy_rel) > 0:
                    c_ids = canon_lut[ids[pos:pos + L]]
                    bg_win = (c_ids[:-1] << 16) | c_ids[1:]
                    i_cp = copy_rel - 1
                    cp_keys = bg_win[i_cp]
                    uniq_k, inv_k = np.unique(cp_keys, return_inverse=True)
                    Uk = len(uniq_k)
                    idx_w = np.searchsorted(uniq_k, bg_win)
                    hit_w = (idx_w < Uk) & (uniq_k[np.minimum(idx_w, Uk - 1)] == bg_win)
                    q_w = np.flatnonzero(hit_w)
                    u_w = idx_w[q_w]
                    first_w = np.full(Uk, L + 1, dtype=np.int64)
                    if len(q_w) > 0:
                        np.minimum.at(first_w, u_w, q_w)
                    lost_ant = first_w[inv_k] >= i_cp
                    if np.any(lost_ant):
                        loc_cats[copy_rel[lost_ant] - sf] = 6
            cats[pos + sf:pos + L] = loc_cats
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


_EXTRA_DISCOVERY_WORKER_CODE = r"""
import dataclasses, json, os, sys
here, train_dir, extra_dir, out_json, probe_lines = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
sys.path.insert(0, here)
import group_b_data_engine as gb

meta_max = 256 if probe_lines <= 64 else 600
probe_full = 32 if probe_lines <= 64 else 64
probe_ex = 16 if probe_lines <= 64 else 24
prof = gb.discover_primary_profile(train_dir, probe_full_docs=probe_full, meta_max_docs=meta_max)
all_sigs = gb.discover_extra_subsets(extra_dir, prof, probe_docs=probe_ex, meta_scan_docs=probe_lines)
admitted = [s for s in all_sigs if s.admitted]
rejected = [s for s in all_sigs if not s.admitted]

prof_d = dataclasses.asdict(prof)
prof_d["primary_tools"] = {k: sorted(v) for k, v in prof.primary_tools.items()}
for _sk in ("primary_obs_prefixes", "primary_eof_markers", "r2_repos", "r1_deficit_repos", "all_primary_repos"):
    prof_d[_sk] = sorted(prof_d.get(_sk, ()))
sigs_d = [dataclasses.asdict(s) for s in admitted]

with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"profile": prof_d, "admitted": sigs_d, "n_rejected": len(rejected)}, f)
"""


class AsyncExtraDiscovery:
    """Rank-0 pre-CUDA spawned `python3 -I` structural `extra/` discovery overlapped 100% with NCCL + Inductor preflight."""

    def __init__(self, train_dir: str, probe_lines: int = 256, timeout_s: float = 35.0):
        self.timeout_s = float(timeout_s)
        self._t0 = time.perf_counter()
        self.elapsed_s = 0.0
        self.error = None
        self.result = None
        self._proc = None
        self._tmp_path = None
        extra_dir = os.path.join(train_dir, "extra")
        train_gz = os.path.join(train_dir, "sessions.jsonl.gz")
        if not os.path.isfile(train_gz):
            train_gz = os.path.join(train_dir, "traces.jsonl.gz")
        if os.path.isdir(extra_dir) and os.path.isfile(train_gz):
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_extra_disc_", suffix=".json")
            os.close(fd)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _EXTRA_DISCOVERY_WORKER_CODE, HERE, train_dir, extra_dir, self._tmp_path, str(int(probe_lines))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
            )

    def cleanup_tmp(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass
        self._tmp_path = None

    def join(self):
        if self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return None, self.elapsed_s, None
        try:
            rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                self.error = f"extra_disc_timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            if self._proc.returncode != 0:
                self.error = f"extra_disc_rc={self._proc.returncode}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                return None, time.perf_counter() - self._t0, self.error
            with open(self._tmp_path, "r", encoding="utf-8") as f:
                self.result = json.load(f)
            return self.result, time.perf_counter() - self._t0, None
        except Exception as exc:
            self.error = repr(exc)
            return None, time.perf_counter() - self._t0, self.error
        finally:
            self.elapsed_s = time.perf_counter() - self._t0
            self.cleanup_tmp()


def _retag_extra_slice_copy(ids_sl: np.ndarray, cats_sl: np.ndarray, sf_sl: int, canon_lut: np.ndarray) -> np.ndarray:
    L_s = len(ids_sl)
    if sf_sl >= L_s or L_s < 2:
        return cats_sl
    copy_rel = np.flatnonzero(cats_sl[sf_sl:] == 7) + sf_sl
    copy_rel = copy_rel[copy_rel >= 1]
    if len(copy_rel) == 0:
        return cats_sl
    c_ids = canon_lut[np.asarray(ids_sl, dtype=np.int64)]
    bg_win = (c_ids[:-1] << 16) | c_ids[1:]
    i_cp = copy_rel - 1
    cp_keys = bg_win[i_cp]
    uniq_k, inv_k = np.unique(cp_keys, return_inverse=True)
    Uk = len(uniq_k)
    idx_w = np.searchsorted(uniq_k, bg_win)
    hit_w = (idx_w < Uk) & (uniq_k[np.minimum(idx_w, Uk - 1)] == bg_win)
    q_w = np.flatnonzero(hit_w)
    u_w = idx_w[q_w]
    first_w = np.full(Uk, L_s + 1, dtype=np.int64)
    if len(q_w) > 0:
        np.minimum.at(first_w, u_w, q_w)
    lost = first_w[inv_k] >= i_cp
    if np.any(lost):
        cats_sl = cats_sl.copy()
        cats_sl[copy_rel[lost]] = 6
    return cats_sl


class ExtraWindowStreamer:
    """Zero-import-stall per-rank daemon thread streaming C `gzip -dc` `extra/` subsets with GIL-free Rust BPE + UST-13 tagging."""

    def __init__(
        self,
        ctok,
        tagger,
        disc_result: dict,
        holdout_repos,
        rank: int,
        world: int,
        seed: int,
        max_T: int,
        loop_k: int = 3,
        win_sample_mode: str = "prop_exact",
        prop_exact_alpha: float = 0.10,
    ):
        self.max_T = int(max_T)
        self.seg_q = queue.Queue(maxsize=8)
        self._leftover = collections.deque()
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thr = None
        self.bins_served = 0
        admitted = disc_result.get("admitted", []) if disc_result else []
        if not admitted or ctok is None or tagger is None:
            return
        pd = dict(disc_result["profile"])
        pd["primary_tools"] = {k: set(v) for k, v in pd.get("primary_tools", {}).items()}
        for _sk in ("primary_obs_prefixes", "primary_eof_markers", "r2_repos", "r1_deficit_repos", "all_primary_repos"):
            pd[_sk] = set(pd.get(_sk, ()))
        valid_prof_keys = {f.name for f in dataclasses.fields(gb.PrimaryProfile)}
        self._prof = gb.PrimaryProfile(**{k: v for k, v in pd.items() if k in valid_prof_keys})
        valid_sig_keys = {f.name for f in dataclasses.fields(gb.ExtraSubsetSignature)}
        self._sigs = [
            gb.ExtraSubsetSignature(**{k: v for k, v in dict(sd).items() if k in valid_sig_keys})
            for sd in admitted
        ]
        self._holdout_canon = {gb.canon_repo_key(r) for r in (holdout_repos or []) if r}
        self._holdout_canon.discard("")
        self._dom_stratum = (
            max(self._prof.stratum_token_share.items(), key=lambda kv: kv[1])[0]
            if self._prof.stratum_token_share
            else ""
        )
        self._enc = worker_encoder(ctok)
        self._pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
        self._tagger = tagger
        self._bos_id = int(ctok.bos_id)
        self._eos_id = int(ctok.eos_id)
        self._rank = int(rank)
        self._world = int(world)
        self._seed = int(seed)
        self._loop_k = int(loop_k)
        self._win_sample_mode = str(win_sample_mode)
        self._prop_exact_alpha = max(1e-4, float(prop_exact_alpha))
        self._thr = threading.Thread(target=self._producer_loop, daemon=True)
        self._thr.start()

    def _put_seg(self, arr_u16: np.ndarray, cats_u8: np.ndarray, sf_val: int) -> bool:
        item = (arr_u16, cats_u8, int(sf_val))
        while not self._stop_evt.is_set():
            try:
                self.seg_q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _producer_loop(self):
        sigs = self._sigs
        if not sigs:
            return
        prof = self._prof
        hold = self._holdout_canon
        dom_stratum = self._dom_stratum
        enc = self._enc
        pb_lens = self._pb_lens
        tagger = self._tagger
        canon_lut = tagger.canon_lut
        bos_id, eos_id = self._bos_id, self._eos_id
        max_T = self.max_T
        S_ex = max(1, max_T // 2)
        warm = min(2048, max(64, max_T // 4))
        char_cap = max(131072, max_T * 10)
        loop_k = self._loop_k
        use_prop_ex = self._win_sample_mode == "prop_exact"
        alpha_ex = self._prop_exact_alpha

        weights = np.array([max(0.05, float(s.mixture_weight)) for s in sigs], dtype=np.float64)
        weights /= weights.sum()
        quota = np.maximum(1, np.round(weights * 12.0)).astype(np.int64)
        rng = np.random.default_rng((self._seed, self._rank, 88883))
        pass_idx = 0

        try:
            while not self._stop_evt.is_set():
                raw_gens = []
                iters = []
                alive = []
                for s in sigs:
                    if os.path.isfile(s.path):
                        gen = gb._iter_jsonl_gz_fast(s.path, max_lines=0)
                        raw_gens.append(gen)
                        iters.append(enumerate(gen))
                        alive.append(True)
                    else:
                        iters.append(iter(()))
                        alive.append(False)
                if not any(alive):
                    break
                try:
                    order = rng.permutation(len(sigs))
                    while any(alive) and not self._stop_evt.is_set():
                        progressed = False
                        for si in order:
                            if not alive[si] or self._stop_evt.is_set():
                                continue
                            sig = sigs[si]
                            fe_b = sig.foreign_eof_marker.encode("utf-8") if sig.foreign_eof_marker else b""
                            emitted_here = 0
                            target_q = int(quota[si])
                            while emitted_here < target_q and not self._stop_evt.is_set():
                                try:
                                    l_idx, raw_line = next(iters[si])
                                except StopIteration:
                                    alive[si] = False
                                    break
                                if (l_idx + pass_idx) % self._world != self._rank:
                                    continue
                                progressed = True
                                meta = gb._fast_header_meta(raw_line)
                                if sig.has_resolved_labels and meta.get("resolved") != 1:
                                    continue
                                rk = gb.canon_repo_key(meta.get("repo") or meta.get("repo_key"))
                                if rk and rk in hold:
                                    continue
                                g_doc = gb.infer_stratum_from_doc(meta, prof.ext_to_stratum)
                                is_priority = (
                                    (rk in prof.r1_deficit_repos)
                                    or (bool(rk) and rk not in prof.r2_repos)
                                    or (bool(dom_stratum) and g_doc != dom_stratum)
                                )
                                if (not is_priority) and float(rng.random()) > 0.35:
                                    continue
                                try:
                                    doc = json.loads(raw_line)
                                except Exception:
                                    continue
                                norm_s = gb.normalize_extra_text(doc, sig, prof)
                                if not norm_s:
                                    continue
                                if len(norm_s) > char_cap:
                                    norm_s = norm_s[:char_cap]
                                ids_body = enc(norm_s)
                                if len(ids_body) < 32:
                                    continue
                                n_i = len(ids_body) + 2
                                arr = np.empty(n_i, dtype=np.uint16)
                                arr[0] = bos_id
                                arr[1:n_i - 1] = ids_body
                                arr[n_i - 1] = eos_id
                                ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
                                cats = tagger.tag_session_slice(
                                    ids_no_eos, 0, n_i, mask_empty_args=True, foreign_eof_b=fe_b
                                )
                                cats = gb.mask_unmapped_and_loop_cats(
                                    norm_s, ids_body, cats, pb_lens, prof, bos_offset=1, loop_k=loop_k
                                )
                                is_arg_tok = (cats == 6) | (cats == 7)
                                if not np.any(is_arg_tok):
                                    continue
                                if n_i <= max_T:
                                    if not self._put_seg(arr, cats, 0):
                                        break
                                elif use_prop_ex:
                                    n_win = (n_i - max_T + S_ex - 1) // S_ex + 1
                                    k_ex = 2 if (n_i >= 2 * max_T and n_win >= 2) else 1
                                    w_spans = []
                                    w_cnts = np.empty(n_win, dtype=np.float64)
                                    for w_i in range(n_win):
                                        if w_i == 0:
                                            w_lo, w_hi, w_sf = 0, max_T, 0
                                        elif w_i == n_win - 1:
                                            w_lo, w_hi, w_sf = n_i - max_T, n_i, warm
                                        else:
                                            off_w = w_i * S_ex
                                            w_lo, w_hi, w_sf = off_w, off_w + max_T, warm
                                        w_spans.append((w_lo, w_hi, w_sf))
                                        w_cnts[w_i] = float(np.sum(is_arg_tok[w_lo + w_sf:w_hi]))
                                    wts = w_cnts + alpha_ex * max(1.0, float(w_cnts.mean()))
                                    probs = wts / max(1e-12, float(wts.sum()))
                                    chosen = (
                                        rng.choice(n_win, size=k_ex, replace=False, p=probs)
                                        if n_win > k_ex
                                        else np.arange(n_win, dtype=np.int64)
                                    )
                                    stop_outer = False
                                    for w_sel in sorted(int(x) for x in chosen):
                                        w_lo, w_hi, w_sf = w_spans[w_sel]
                                        sl_arr = arr[w_lo:w_hi]
                                        sl_cats = (
                                            _retag_extra_slice_copy(sl_arr, cats[w_lo:w_hi], w_sf, canon_lut)
                                            if w_lo > 0
                                            else cats[w_lo:w_hi]
                                        )
                                        if not self._put_seg(sl_arr, sl_cats, w_sf):
                                            stop_outer = True
                                            break
                                    if stop_outer:
                                        break
                                else:
                                    if not self._put_seg(arr[:max_T], cats[:max_T], 0):
                                        break
                                    if n_i >= 2 * max_T:
                                        sl_arr = arr[n_i - max_T:]
                                        sl_cats = _retag_extra_slice_copy(sl_arr, cats[n_i - max_T:], warm, canon_lut)
                                        if not self._put_seg(sl_arr, sl_cats, warm):
                                            break
                                emitted_here += 1
                                if self.seg_q.qsize() >= 2:
                                    time.sleep(0.002)
                        if not progressed:
                            break
                finally:
                    for gen in raw_gens:
                        close_fn = getattr(gen, "close", None)
                        if close_fn is not None:
                            try:
                                close_fn()
                            except Exception:
                                pass
                pass_idx += 1
        except Exception:
            pass

    def pop_packed_bin(self, T: int, bos_id: int, eos_id: int):
        if self._stop_evt.is_set() or self._thr is None:
            return None
        with self._lock:
            segs = []
            used = 0
            warm = min(2048, max(64, T // 4))
            while used < T:
                if self._leftover:
                    arr_u16, cats_u8, sf_val = self._leftover.popleft()
                else:
                    try:
                        if self.bins_served == 0 and used == 0:
                            arr_u16, cats_u8, sf_val = self.seg_q.get(timeout=0.60)
                        else:
                            arr_u16, cats_u8, sf_val = self.seg_q.get_nowait()
                    except queue.Empty:
                        break
                L = len(arr_u16)
                if L > T:
                    if used == 0:
                        segs.append((arr_u16[:T], cats_u8[:T], min(sf_val, T)))
                        rem_lo = max(0, T - warm)
                        if L - rem_lo >= warm + 64:
                            self._leftover.appendleft((arr_u16[rem_lo:], cats_u8[rem_lo:], warm))
                        used = T
                        break
                    else:
                        self._leftover.appendleft((arr_u16, cats_u8, sf_val))
                        break
                elif used + L <= T:
                    segs.append((arr_u16, cats_u8, sf_val))
                    used += L
                    if T - used < 256:
                        break
                else:
                    self._leftover.appendleft((arr_u16, cats_u8, sf_val))
                    break
            if not segs:
                return None
            ids = np.full(T, bos_id, dtype=np.int64)
            cats = np.zeros(T, dtype=np.uint8)
            elig_tgt = np.zeros(T, dtype=bool)
            pos = 0
            for arr_u16, cats_u8, sf_val in segs:
                L = len(arr_u16)
                ids[pos:pos + L] = arr_u16
                if sf_val < L:
                    elig_tgt[pos + sf_val:pos + L] = True
                    cats[pos + sf_val:pos + L] = cats_u8[sf_val:L]
                pos += L
            _pad_tail_2048(ids, pos, T, eos_id)
            self.bins_served += 1
            return ids, cats, elig_tgt

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.seg_q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None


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
        autostart: bool = True,
        offs: np.ndarray = None,
        canon_lut: np.ndarray = None,
        extra_streamer: ExtraWindowStreamer = None,
        extra_prob_ref=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.offs = offs
        self.canon_lut = canon_lut
        self.extra_streamer = extra_streamer
        self.extra_prob_ref = extra_prob_ref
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
        self._rank_bins = None
        self.prim_bins_consumed = 0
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
        n_full = self.n_ep_steps * self.B
        perm_2d = self._perm[:n_full].reshape(self.n_ep_steps, self.B)
        self._rank_bins = np.ascontiguousarray(perm_2d[:, self.lo : self.lo + self.bl].reshape(-1))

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
        main_ptr = self.ep_step * self.bl
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        rng_ex = np.random.default_rng((self.data_seed, self.lo, 71717))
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
                p_ex = float(self.extra_prob_ref[0]) if (self.extra_prob_ref is not None and self.extra_streamer is not None) else 0.0
                prim_used = 0
                for j in range(self.bl):
                    ex_pack = None
                    if p_ex > 0.0 and rng_ex.random() < p_ex:
                        ex_pack = self.extra_streamer.pop_packed_bin(T, self.bos_id, self.eos_id)
                    if ex_pack is not None:
                        ids_1d, cats_1d, elig_1d = ex_pack
                    else:
                        if main_ptr >= len(self._rank_bins):
                            ep += 1
                            main_ptr = 0
                            self._load_epoch(ep)
                        b_idx = int(self._rank_bins[main_ptr])
                        main_ptr += 1
                        prim_used += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            offs=self.offs, canon_lut=self.canon_lut,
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
        self.prim_bins_consumed += int(prim_used)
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

    # Decouple Muon momentum cooldown to the final 25% of training independent of wsd_decay
    tail_cd = min(1.0, max(0.0, (t_frac - 0.75) / 0.25))
    mom_cd_frac = tail_cd if mom_cooldown else 0.0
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


def _split_holdout_repo_disjoint(
    holdout_docs,
    meta,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    T_w: int,
    smoke_mode: bool,
):
    """Partitions unseen-repo `holdout_docs` into strictly repo-disjoint `(val_curve_docs, aux_fit_docs)`."""
    if not holdout_docs:
        return [], [], {"n_val": 0, "n_aux": 0, "repo_overlap": 0}
    max_w = 1 if smoke_mode else 2
    filt = _filter_docs_with_args(holdout_docs, cats_mmap, offs, T_w, max(1, T_w // 2), max_windows=max_w)
    if len(filt) < 4:
        filt = [int(d) for d in holdout_docs]

    by_repo = collections.defaultdict(list)
    repos_arr = meta[1] if (meta is not None and len(meta) >= 2 and meta[1] is not None) else None
    for d in filt:
        rk = ""
        if repos_arr is not None and 0 <= d < len(repos_arr) and repos_arr[d]:
            rk = str(repos_arr[d]).strip().lower()
        if not rk:
            rk = f"__doc_{int(d)}"
        by_repo[rk].append(int(d))

    groups = sorted(by_repo.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    val_cap = 4 if smoke_mode else 24
    aux_cap = 4 if smoke_mode else 32
    val_docs = []
    aux_docs = []
    val_repos = set()
    aux_repos = set()
    for rk, g_docs in groups:
        if not val_docs:
            take = g_docs[:val_cap]
            if take:
                val_docs.extend(take)
                val_repos.add(rk)
            continue
        if len(groups) >= 2 and not aux_docs and len(aux_docs) < aux_cap:
            take = g_docs[:aux_cap]
            if take:
                aux_docs.extend(take)
                aux_repos.add(rk)
            continue
        v_fill = len(val_docs) / float(max(1, val_cap))
        a_fill = len(aux_docs) / float(max(1, aux_cap))
        if len(val_docs) < val_cap and (v_fill <= a_fill or len(aux_docs) >= aux_cap):
            rem = val_cap - len(val_docs)
            val_docs.extend(g_docs[:rem])
            val_repos.add(rk)
        elif len(aux_docs) < aux_cap:
            rem = aux_cap - len(aux_docs)
            aux_docs.extend(g_docs[:rem])
            aux_repos.add(rk)

    overlap = len(val_repos & aux_repos)
    assert overlap == 0, f"Repo-disjoint holdout split violated: overlap={overlap}"
    return val_docs, aux_docs, {
        "n_holdout": int(len(holdout_docs)),
        "n_filtered": int(len(filt)),
        "n_val": int(len(val_docs)),
        "n_aux": int(len(aux_docs)),
        "n_val_repos": int(len(val_repos)),
        "n_aux_repos": int(len(aux_repos)),
        "repo_overlap": int(overlap),
    }


def _head_weight_fp32_eval(mdl: M.Inkling2Mini, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    w = mdl.effective_head_weight()
    w_f32 = w.to(torch.bfloat16).float() if device.type == "cuda" else w.float()
    return w_f32, mdl.head_bias.float()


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
) -> float:
    """Evaluates unseen-repo `dev_bpb_tool_args` proxy at constant `fixed_N_loc` matching `_M.logits` FP32 readout."""
    if not doc_ids_eval:
        return 0.0
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    # KNOWN_FAILURES.md #2: build flat window list sorted longest-first and shard by WINDOW across DDP ranks
    all_windows = []
    for d in doc_ids_eval:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 4:
            continue
        pos = 0
        prev_end = 0
        w_cnt = 0
        while pos < L and w_cnt < max_windows:
            end = min(L, pos + T_w)
            w_len = end - pos
            sf = max(1, prev_end - pos)
            if sf < w_len:
                w_cats = cats_mmap[lo + pos:lo + end]
                arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                if len(arg_rel) > 0:
                    all_windows.append((w_len, int(lo + pos), int(lo + end), arg_rel))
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
    W_f32, hb_f32 = _head_weight_fp32_eval(mdl, device)
    id_tau = mdl.id_inv_tau
    id_tau_mode = getattr(mdl, "id_inv_tau_mode", "post_logit")

    with M.uncompiled_blocks():
        for w_len, a_lo, a_hi, arg_rel in local_windows:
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
            if id_tau is not None and id_tau.numel() > 0 and id_tau_mode == "pre_head":
                x_idx = ids_1d.index_select(0, pred_idx)
                h_arg = h_arg * id_tau.index_select(0, x_idx).to(h_arg.dtype).unsqueeze(-1)
            logits_arg = F.linear(h_arg.float(), W_f32, hb_f32)
            if id_tau is not None and id_tau.numel() > 0 and id_tau_mode == "post_logit":
                x_idx = ids_1d.index_select(0, pred_idx)
                logits_arg = logits_arg * id_tau.index_select(0, x_idx).float().unsqueeze(-1)
            tot_nll += float(F.cross_entropy(logits_arg, tgt_t, reduction="sum").item())
            tot_bytes += int(pb_lens[tgt_np].sum())

    t_vec = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    b_all = float(t_vec[1].item())
    return float(t_vec[0].item()) / (b_all * math.log(2.0)) if b_all > 0 else 99.0


@torch.no_grad()
def calibrate_readout_tau(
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
    taus: tuple = (0.90, 0.94, 0.97, 1.00, 1.03, 1.06),
):
    """Single-forward 6-point readout temperature `1/tau*` calibration on unseen-repo `val_curve_docs`."""
    if not doc_ids_eval:
        return 1.0, 99.0, 99.0, {}
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    all_windows = []
    for d in doc_ids_eval:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 4:
            continue
        pos = 0
        prev_end = 0
        w_cnt = 0
        while pos < L and w_cnt < max_windows:
            end = min(L, pos + T_w)
            w_len = end - pos
            sf = max(1, prev_end - pos)
            if sf < w_len:
                w_cats = cats_mmap[lo + pos:lo + end]
                arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                if len(arg_rel) > 0:
                    all_windows.append((w_len, int(lo + pos), int(lo + end), arg_rel))
            if end >= L:
                break
            prev_end = end
            pos += stride
            w_cnt += 1
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    n_t = len(taus)
    nll_sums = [0.0] * n_t
    tot_bytes = 0
    pad_np = np.empty(eval_len, dtype=np.int64)
    W_f32, hb_f32 = _head_weight_fp32_eval(mdl, device)

    with M.uncompiled_blocks():
        for w_len, a_lo, a_hi, arg_rel in local_windows:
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
            base_logits = F.linear(h_arg.float(), W_f32, hb_f32)
            for t_i, tau in enumerate(taus):
                scaled = base_logits if abs(tau - 1.0) < 1e-9 else (base_logits * (1.0 / float(tau)))
                nll_sums[t_i] += float(F.cross_entropy(scaled, tgt_t, reduction="sum").item())
            tot_bytes += int(pb_lens[tgt_np].sum())

    t_vec = torch.tensor([*nll_sums, float(tot_bytes)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    b_all = float(t_vec[-1].item())
    if b_all <= 0.0:
        return 1.0, 99.0, 99.0, {}
    denom = b_all * math.log(2.0)
    bpbs = [float(t_vec[i].item()) / denom for i in range(n_t)]
    tau_dict = {f"{tau:.2f}": round(bpb, 6) for tau, bpb in zip(taus, bpbs)}
    idx_1 = taus.index(1.00) if 1.00 in taus else 0
    bpb_1 = bpbs[idx_1]
    best_i = int(np.argmin(bpbs))
    return float(taus[best_i]), float(bpb_1), float(bpbs[best_i]), tau_dict


@torch.no_grad()
def fit_and_select_post_id_inv_tau(
    mdl: M.Inkling2Mini,
    ctok: M.CustomTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    aux_fit_docs,
    val_eval_docs,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    max_windows: int = 2,
    pseudo_ms: tuple = (24.0, 48.0, 96.0, 192.0),
    n_newton: int = 6,
    min_count: int = 3,
    alpha_min: float = 0.55,
    alpha_max: float = 1.85,
    max_step: float = 0.25,
    min_gain_full: float = 2e-4,
    min_gain_half: float = 1e-4,
):
    """Fits exact separable convex-Newton `post_logit` `id_inv_tau[ids[t]]` on unseen-repo `aux_fit_docs`
    with empirical-Bayes Fisher-curvature shrinkage `0.5 * (m * H_bar) * (alpha_v - 1)^2` and selects `m`
    via split-half OOS gating on repo-disjoint unseen-repo `val_eval_docs`.
    """
    if not aux_fit_docs or not val_eval_docs or int(n_newton) <= 0:
        return False, None, {"enabled": False, "reason": "no_docs_or_steps"}

    t0 = time.perf_counter()
    V = int(ctok.vocab_size)
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    W_f32, hb_f32 = _head_weight_fp32_eval(mdl, device)

    def _collect_windows(doc_list, with_parity: bool = False):
        wins = []
        for d_ord, d in enumerate(doc_list):
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            L = hi - lo
            if L < 4:
                continue
            pos = 0
            prev_end = 0
            w_cnt = 0
            while pos < L and w_cnt < max_windows:
                end = min(L, pos + T_w)
                w_len = end - pos
                sf = max(1, prev_end - pos)
                if sf < w_len:
                    w_cats = cats_mmap[lo + pos:lo + end]
                    arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                    if len(arg_rel) > 0:
                        if with_parity:
                            wins.append((w_len, int(d_ord & 1), int(lo + pos), int(lo + end), arg_rel))
                        else:
                            wins.append((w_len, int(lo + pos), int(lo + end), arg_rel))
                if end >= L:
                    break
                prev_end = end
                pos += stride
                w_cnt += 1
        wins.sort(key=lambda x: -x[0])
        return wins

    fit_windows = _collect_windows(aux_fit_docs, with_parity=False)
    val_windows = _collect_windows(val_eval_docs, with_parity=True)
    if not fit_windows or not val_windows:
        return False, None, {"enabled": False, "reason": "empty_windows"}

    local_fit = fit_windows[rank::world]
    pad_np = np.empty(eval_len, dtype=np.int64)
    h_chunks = []
    x_chunks = []
    y_chunks = []
    with M.uncompiled_blocks():
        for w_len, a_lo, a_hi, arg_rel in local_fit:
            pad_np.fill(bos_id)
            pad_np[:w_len] = toks[a_lo:a_hi]
            _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
            ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
            h = mdl.hidden(ids_1d, cu, mx)
            pred_idx = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
            tgt_np = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
            h_chunks.append(h.index_select(0, pred_idx).float())
            x_chunks.append(ids_1d.index_select(0, pred_idx))
            y_chunks.append(torch.from_numpy(tgt_np).to(device=device, dtype=torch.long))

    D = int(mdl.c["hidden"])
    if h_chunks:
        H_loc = torch.cat(h_chunks, dim=0)
        x_loc = torch.cat(x_chunks, dim=0)
        y_loc = torch.cat(y_chunks, dim=0)
    else:
        H_loc = torch.empty((0, D), dtype=torch.float32, device=device)
        x_loc = torch.empty((0,), dtype=torch.long, device=device)
        y_loc = torch.empty((0,), dtype=torch.long, device=device)
    del h_chunks, x_chunks, y_chunks

    # Step 0 at alpha = 1.0: exact token counts, gradients g0, and Fisher curvatures h0
    stat0 = torch.zeros((3, V), dtype=torch.float64, device=device)
    chunk_n = 1024
    for i in range(0, H_loc.shape[0], chunk_n):
        j = min(H_loc.shape[0], i + chunk_n)
        xc = x_loc[i:j]
        yc = y_loc[i:j]
        z = F.linear(H_loc[i:j], W_f32, hb_f32)
        p = torch.softmax(z, dim=-1)
        ez = (p * z).sum(dim=-1)
        var_z = ((p * z.square()).sum(dim=-1) - ez.square()).clamp(min=0.0)
        zy = z.gather(1, yc.unsqueeze(1)).squeeze(1)
        stat0[0].index_add_(0, xc, torch.ones_like(ez, dtype=torch.float64))
        stat0[1].index_add_(0, xc, (ez - zy).to(torch.float64))
        stat0[2].index_add_(0, xc, var_z.to(torch.float64))
    if use_ddp and world > 1:
        dist.all_reduce(stat0, op=dist.ReduceOp.SUM)

    cnt_v = stat0[0]
    n_fit_toks = float(cnt_v.sum().item())
    act_v = cnt_v >= float(max(1, int(min_count)))
    n_act_ids = int(act_v.sum().item())
    if n_fit_toks < 16.0 or n_act_ids == 0:
        return False, None, {
            "enabled": False,
            "reason": "insufficient_fit_tokens",
            "fit_toks": int(n_fit_toks),
            "active_ids": int(n_act_ids),
        }

    h_bar = max(1e-4, float(stat0[2].sum().item()) / n_fit_toks)
    K = len(pseudo_ms)
    ms_t = torch.tensor([float(m) for m in pseudo_ms], dtype=torch.float64, device=device).unsqueeze(1)
    prior_prec = ms_t * h_bar  # [K, 1]
    alpha_mat = torch.ones((K, V), dtype=torch.float64, device=device)

    # Newton iteration 0 uses stat0 directly
    g0_mat = stat0[1].unsqueeze(0).expand(K, V)
    h0_mat = stat0[2].unsqueeze(0).expand(K, V)
    step0 = (g0_mat / (h0_mat + prior_prec).clamp(min=1e-6)).clamp(min=-max_step, max=max_step)
    alpha_mat = torch.where(act_v.unsqueeze(0), (alpha_mat - step0).clamp(min=alpha_min, max=alpha_max), 1.0)

    if H_loc.shape[0] > 0:
        row_act = act_v.index_select(0, x_loc)
        H_act = H_loc[row_act]
        x_act = x_loc[row_act]
        y_act = y_loc[row_act]
    else:
        H_act = H_loc
        x_act = x_loc
        y_act = y_loc
    del H_loc, x_loc, y_loc

    gh_buf = torch.empty((2, K, V), dtype=torch.float64, device=device)
    for _ in range(1, int(n_newton)):
        gh_buf.zero_()
        alpha_f32 = alpha_mat.float()
        for i in range(0, H_act.shape[0], chunk_n):
            j = min(H_act.shape[0], i + chunk_n)
            xc = x_act[i:j]
            yc = y_act[i:j]
            z = F.linear(H_act[i:j], W_f32, hb_f32)
            zy = z.gather(1, yc.unsqueeze(1)).squeeze(1)
            for k_i in range(K):
                ak = alpha_f32[k_i].index_select(0, xc).unsqueeze(1)
                p = torch.softmax(z * ak, dim=-1)
                ez = (p * z).sum(dim=-1)
                var_z = ((p * z.square()).sum(dim=-1) - ez.square()).clamp(min=0.0)
                gh_buf[0, k_i].index_add_(0, xc, (ez - zy).to(torch.float64))
                gh_buf[1, k_i].index_add_(0, xc, var_z.to(torch.float64))
        if use_ddp and world > 1:
            dist.all_reduce(gh_buf, op=dist.ReduceOp.SUM)
        grad_m = gh_buf[0] + prior_prec * (alpha_mat - 1.0)
        hess_m = (gh_buf[1] + prior_prec).clamp(min=1e-6)
        delta_m = (grad_m / hess_m).clamp(min=-max_step, max=max_step)
        alpha_mat = torch.where(act_v.unsqueeze(0), (alpha_mat - delta_m).clamp(min=alpha_min, max=alpha_max), 1.0)
    del H_act, x_act, y_act, gh_buf

    # Single-forward split-half OOS evaluation on repo-disjoint unseen-repo `val_eval_docs`
    local_val = val_windows[rank::world]
    nll_par = torch.zeros((2, K + 1), dtype=torch.float64, device=device)
    bytes_par = torch.zeros((2,), dtype=torch.float64, device=device)
    alpha_ev = alpha_mat.float()
    with M.uncompiled_blocks():
        for w_len, d_par, a_lo, a_hi, arg_rel in local_val:
            pad_np.fill(bos_id)
            pad_np[:w_len] = toks[a_lo:a_hi]
            _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
            ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
            h = mdl.hidden(ids_1d, cu, mx)
            pred_idx = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
            x_idx = ids_1d.index_select(0, pred_idx)
            tgt_np = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
            tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
            base_z = F.linear(h.index_select(0, pred_idx).float(), W_f32, hb_f32)
            nll_par[d_par, 0] += float(F.cross_entropy(base_z, tgt_t, reduction="sum").item())
            for k_i in range(K):
                ak = alpha_ev[k_i].index_select(0, x_idx).unsqueeze(1)
                nll_par[d_par, k_i + 1] += float(F.cross_entropy(base_z * ak, tgt_t, reduction="sum").item())
            bytes_par[d_par] += float(pb_lens[tgt_np].sum())

    ev_pack = torch.cat([nll_par.reshape(-1), bytes_par], dim=0)
    if use_ddp and world > 1:
        dist.all_reduce(ev_pack, op=dist.ReduceOp.SUM)
    nll_all = ev_pack[: 2 * (K + 1)].view(2, K + 1)
    b_even = float(ev_pack[-2].item())
    b_odd = float(ev_pack[-1].item())
    b_tot = b_even + b_odd
    if b_tot <= 0.0:
        return False, None, {"enabled": False, "reason": "zero_val_bytes"}

    ln2 = math.log(2.0)
    base_full = float((nll_all[0, 0] + nll_all[1, 0]).item()) / (b_tot * ln2)
    base_even = float(nll_all[0, 0].item()) / (b_even * ln2) if b_even > 0.0 else base_full
    base_odd = float(nll_all[1, 0].item()) / (b_odd * ln2) if b_odd > 0.0 else base_full

    m_grid = {}
    best_k = -1
    best_gain = 0.0
    best_bpb = base_full
    for k_i, m_val in enumerate(pseudo_ms):
        c_full = float((nll_all[0, k_i + 1] + nll_all[1, k_i + 1]).item()) / (b_tot * ln2)
        c_even = float(nll_all[0, k_i + 1].item()) / (b_even * ln2) if b_even > 0.0 else c_full
        c_odd = float(nll_all[1, k_i + 1].item()) / (b_odd * ln2) if b_odd > 0.0 else c_full
        g_full = base_full - c_full
        g_even = base_even - c_even
        g_odd = base_odd - c_odd
        a_act = alpha_ev[k_i][act_v]
        m_grid[f"{int(round(m_val))}"] = {
            "bpb": round(c_full, 6),
            "g_full": round(g_full, 6),
            "g_even": round(g_even, 6),
            "g_odd": round(g_odd, 6),
            "a_min": round(float(a_act.min().item()), 4),
            "a_max": round(float(a_act.max().item()), 4),
        }
        pass_even = (b_even <= 0.0) or (g_even >= min_gain_half)
        pass_odd = (b_odd <= 0.0) or (g_odd >= min_gain_half)
        if g_full >= min_gain_full and pass_even and pass_odd and g_full > best_gain:
            best_k = k_i
            best_gain = g_full
            best_bpb = c_full

    dt_s = round(time.perf_counter() - t0, 2)
    if best_k >= 0:
        best_alpha = alpha_ev[best_k].contiguous()
        a_act = best_alpha[act_v]
        return True, best_alpha, {
            "enabled": True,
            "m": float(pseudo_ms[best_k]),
            "base_bpb": round(base_full, 6),
            "best_bpb": round(best_bpb, 6),
            "gain": round(best_gain, 6),
            "fit_toks": int(round(n_fit_toks)),
            "active_ids": int(n_act_ids),
            "h_bar": round(h_bar, 4),
            "a_range": [round(float(a_act.min().item()), 4), round(float(a_act.max().item()), 4)],
            "fit_s": dt_s,
            "grid": m_grid,
        }
    return False, None, {
        "enabled": False,
        "base_bpb": round(base_full, 6),
        "fit_toks": int(round(n_fit_toks)),
        "active_ids": int(n_act_ids),
        "h_bar": round(h_bar, 4),
        "fit_s": dt_s,
        "grid": m_grid,
    }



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
    ext_fbs = [""] * n_slice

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
            ext_fbs[k_loc] = _extract_ext_hint_str(s) if s else ""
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
    return w_id, lens, phs, shs, repo_fbs, ext_fbs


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
    data_root, train_dir = _resolve_data_paths(args.data)
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(data_root, "tokenizer", "tokenizer.json"),
        os.path.join(data_root, "tokenizer.json"),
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
        meta_scanner = None
        tmp_dir = None
        try:
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

            t_tok0 = time.perf_counter()
            ctok = fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
                use_system_macros=bool(args.use_system_macros),
                strip_sys_bpe=bool(args.sys_macro_strip_bpe),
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
            ext_fb_list = []
            for r in res_p1:
                repo_fb_list.extend(r[4])
                ext_fb_list.extend(r[5])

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
        ext_fb_list = None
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
        repo_fb_list, ext_fb_list, meta_scanner, tmp_dir, ready_info, ready_flag,
    )


def _build_inkling_cfg(args, vocab_size: int, bos_id: int, eos_id: int, seq_len: int) -> dict:
    hd = int(args.head_dim)
    d_rel = int(args.d_rel)
    return dict(
        M.CONFIG,
        vocab=int(vocab_size),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(args.sliding_window),
        swa_period=int(args.swa_period),
        full_attn_offset=int(args.full_attn_offset),
        d_rel=d_rel,
        rel_extent=int(args.rel_extent),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        canon_q=bool(args.canon_q),
        indep_head=bool(args.indep_head),
        sublayer_scale=bool(args.sublayer_scale),
        attn_scale_init=float(args.attn_scale_init),
        mlp_scale_init=float(args.mlp_scale_init),
        dense_ve_mode=str(args.dense_ve_mode),
        pack_proj=bool(args.pack_proj),
        ar_reset_boundary=bool(args.ar_reset_boundary),
        use_smear=bool(args.use_smear),
        use_msar=bool(args.use_msar),
        use_id_inv_tau=False,
        id_inv_tau_mode="post_logit",
        loop_num_passes=int(args.loop_passes),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_gate_rank=int(args.loop_gate_rank),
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
    both verifying HBM headroom in `<10s` and pre-compiling Inductor/Triton graphs before the timed training loop.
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
    ids_pf = torch.randint(0, max(2, V_pf - 16), (B_loc, T_final), device=device, dtype=torch.long)
    if T_final >= 4096:
        ids_pf[:, T_final // 2] = eos_pf
    cu_pf, mx_pf = M.doc_boundaries(ids_pf, eos_id=eos_pf)
    tgt_pf = torch.randint(0, max(2, V_pf - 16), (N_loc,), device=device, dtype=torch.long)
    w_pf = torch.ones(N_loc, device=device, dtype=torch.float32)
    am_pf = torch.ones(N_loc, device=device, dtype=torch.float32)
    w_sum_pf = torch.tensor(float(N_loc), device=device, dtype=torch.float32)
    ce_chunk_pf = min(int(args.ce_chunk), N_loc)
    pf_surf = None
    if int(args.dual_surface) > 0:
        pf_surf = torch.arange(V_pf, device=device, dtype=torch.long).unsqueeze(1).repeat(1, 3)
        pf_model.embed_surface_rows = pf_surf
        pf_model.head_surface_rows = pf_surf
    ce_ws_pf = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_pf, vocab=V_pf, hidden=int(args.hidden), device=device, world=1, alloc_wgrad=True, surf_rows=pf_surf
    )
    W_pf = pf_model.effective_head_weight().detach().to(torch.bfloat16).requires_grad_(True)

    h_pf = pf_model.hidden(ids_pf.reshape(-1), cu_pf, mx_pf)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, W_pf, tgt_pf, w_pf, am_pf, w_sum_pf, None, 1.0, ce_ws_pf, None, None, None, None, 0.0, True,
        1.0, False, True, pf_model.head_bias, float(args.ls_nonargs),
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
            f"[preflight] peak N_loc={N_loc} (B_loc={B_loc}xT={T_final}, split_ckpt={int(bool(args.split_checkpoint_loop))}) "
            f"fwd+bwd OK in {dt:.2f}s | peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB",
            flush=True,
        )
    return peak_gb, res_gb


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    rank_env = int(os.environ.get("RANK", "0"))
    use_ddp = world_env > 1

    retok_tmp_dir = None
    loader = None
    meta_scanner = None
    extra_disc = None
    extra_streamer = None
    try:
        # 0. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or initializing process group
        (
            tok_src_path, src_toks, src_offs, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, ext_fb_list, meta_scanner, retok_tmp_dir, ready_info, ready_flag,
        ) = run_pre_cuda_fused_setup(args, rank_env, t_start_epoch)
        atexit.register(_cleanup_retok_dir, retok_tmp_dir, rank_env)
        t_tok_fit = float(ready_info["tok_fit_s"])
        retok_stats = ready_info
        pretag_s = 0.0
        smoke_mode = 0 < args.max_steps <= 16

        # 0b. Launch Rank-0 runtime `extra/` structural discovery BEFORE CUDA init (100% overlapped with NCCL + preflight!)
        if rank_env == 0 and int(args.extra_enable) > 0:
            ex_probe = min(64, int(args.extra_probe_lines)) if smoke_mode else int(args.extra_probe_lines)
            _, train_dir_main = _resolve_data_paths(args.data)
            extra_disc = AsyncExtraDiscovery(
                train_dir_main, probe_lines=ex_probe, timeout_s=float(args.extra_timeout_s)
            )
            atexit.register(extra_disc.cleanup_tmp)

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
        # S3: (32768,  8, 1) -> N_loc=32768, global=262,144 tok/step (0 OOM, 0 recompiles!)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            T2 = T_final
            B2 = B_final
            s3_ga = max(1, int(args.stage3_grad_accum)) if int(args.stage3_double_batch) > 0 else 1
            stages = [
                (T1, B1, 1, float(args.stage1_end)),
                (T2, B2, 1, float(args.stage2_end)),
                (T_final, B_final, s3_ga, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 1, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)

        if device.type == "cuda" and not M._HAS_TRITON:
            raise RuntimeError("Triton is required on CUDA for Inkling 2 Mini split-band attention")
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), int(ctok.vocab_size))] = None
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        # 2. Peak-shape GPU preflight + Inductor/Triton kernel pre-compilation outside timed loop
        if device.type == "cuda" and args.preflight and not smoke_mode:
            try:
                pf_oom = 0
                pf_peak = 0.0
                try:
                    pf_peak, _ = run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                except torch.cuda.OutOfMemoryError:
                    traceback.print_exc()
                    pf_oom = 1
                if use_ddp:
                    oom_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
                    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                    pf_oom = int(oom_t[0].item() > 0.5)
                    pf_peak = float(oom_t[1].item())
                if pf_oom or pf_peak > 70.0:
                    raise RuntimeError(
                        f"GPU preflight OOM or HBM ceiling (>70GiB) at N_loc={max_local_toks} (oom={pf_oom}, peak={pf_peak:.2f}GiB)"
                    )
            except Exception as pf_exc:
                if args.compile and "Compiler" in repr(pf_exc):
                    if rank == 0:
                        print(f"[warn] Inductor C++ compiler unavailable ({pf_exc}); falling back to eager+Triton", flush=True)
                    M._SLIDE_PRE = M._sliding_attn_pre
                    M._FULL_PRE = M._full_attn_pre
                    M._ATTN_POST = M._attn_out_and_sconv
                    M._MLP_POST = M._mlp_and_sconv
                    M._MSG_GATE = M._msg_gate_fn
                    M._SMEAR = M._smear_fn
                    M._MSAR_BOUND = M._msar_bound_fn
                    OZ._muon_shard_c_row = OZ._muon_shard_step_row
                    OZ._muon_shard_c_col = OZ._muon_shard_step_col
                    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                    args.compile = 0
                    run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                else:
                    raise

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 3. Join overlapped metadata scan + MP-OSC + Overlapped `extra/` discovery (rank-0 exception safe!)
        if rank == 0:
            try:
                raw_meta, meta_s, meta_err = meta_scanner.join() if meta_scanner is not None else (None, 0.0, "no_scanner")
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full, langs_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (
                        res_full[idx_np],
                        [repos_full[int(i)] for i in idx_np],
                        [insts_full[int(i)] for i in idx_np],
                        [langs_full[int(i)] for i in idx_np],
                    )
                else:
                    meta = raw_meta
                if meta is not None and (repo_fb_list or ext_fb_list):
                    res_m, repos_m, insts_m, langs_m = meta
                    repos_merged = [r if r else fb for r, fb in zip(repos_m, repo_fb_list or ([""] * len(offs)))]
                    langs_merged = [l if l else fb for l, fb in zip(langs_m, ext_fb_list or ([""] * len(offs)))]
                    meta = (res_m, repos_merged, insts_m, langs_merged)
                elif meta is None and (repo_fb_list or ext_fb_list):
                    meta = (
                        np.full(len(offs), -1, dtype=np.int8),
                        list(repo_fb_list or ([""] * len(offs))),
                        [""] * len(offs),
                        list(ext_fb_list or ([""] * len(offs))),
                    )

                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                k_hold = int(args.holdout_docs) if int(args.holdout_docs) > 0 else 0
                if smoke_mode and k_hold > 0:
                    k_hold = min(10, max(4, len(offs) // 12))
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                holdout_repo_keys = (
                    sorted({meta[1][i].strip().lower() for i in holdout_docs if meta is not None and meta[1][i]})
                    if holdout_docs else []
                )
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    repo_norm_q=bool(args.repo_norm_q),
                    max_wins_per_sess=int(args.max_wins_per_sess),
                    mp_osc=bool(args.mp_osc),
                )
                p_inc_s3, _, sel_stats_s3 = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel_stage3,
                    dup_rel=args.dup_rel,
                    repo_norm_q=bool(args.repo_norm_q),
                    max_wins_per_sess=int(args.max_wins_per_sess),
                    mp_osc=bool(args.mp_osc),
                )
                sel_stats["stage3_mp_max_drift"] = sel_stats_s3.get("mp_max_drift", 0.0)
                val_curve_docs, aux_fit_docs, holdout_split_stats = _split_holdout_repo_disjoint(
                    holdout_docs, meta, cats_mmap, offs, args.seq_len, smoke_mode
                )
                sel_stats["holdout_split"] = holdout_split_stats
                extra_disc_res, extra_disc_s, extra_disc_err = (
                    extra_disc.join() if extra_disc is not None else (None, 0.0, None)
                )
                val_doc_ids = list(holdout_docs)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards,
                    holdout_docs, holdout_repo_keys, val_doc_ids, val_curve_docs, aux_fit_docs,
                    p_inc, p_inc_s3, repo_ids, sel_stats, meta_s, meta_err,
                    extra_disc_res, extra_disc_s, extra_disc_err,
                )
            except BaseException as exc:
                traceback.print_exc()
                n_d = len(offs)
                shard_of = np.zeros(n_d, dtype=np.int32)
                holdout_docs = []
                val_doc_ids = []
                p_inc = np.ones(n_d, dtype=np.float32)
                p_inc_s3 = np.ones(n_d, dtype=np.float32)
                repo_ids = np.zeros(n_d, dtype=np.int32)
                plan_pkg = (
                    shard_of, 1, 1,
                    holdout_docs, [], val_doc_ids, [], [],
                    p_inc, p_inc_s3, repo_ids,
                    {"fallback": True}, 0.0, f"plan_fallback:{exc!r}",
                    None, 0.0, None,
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, n_prompts, eff_shards,
            holdout_docs, holdout_repo_keys, val_doc_ids, val_curve_docs, aux_fit_docs,
            p_inc, p_inc_s3, repo_ids, sel_stats, meta_s, meta_err,
            extra_disc_res, extra_disc_s, extra_disc_err,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        # 4. Build logical attention-area cost model (`5:1` sliding-1024 : full-32K at `[L3, L9, L15]`) + StageLoader cache + ExtraWindowStreamer
        mcfg = _build_inkling_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
        logical_windows = []
        sw = int(mcfg["sliding_window_size"])
        swa_p = max(1, int(mcfg["swa_period"]))
        raw_fo = int(mcfg["full_attn_offset"])
        full_off = (swa_p - 1) if raw_fo < 0 else (raw_fo % swa_p)
        ls_i, le_i, n_lp = int(mcfg["loop_start"]), int(mcfg["loop_end"]), int(mcfg["loop_num_passes"])
        if n_lp > 1 and le_i > ls_i:
            for l_i in range(ls_i):
                logical_windows.append(-1 if ((l_i % swa_p) == full_off) else sw)
            for _ in range(n_lp):
                for l_i in range(ls_i, le_i):
                    logical_windows.append(-1 if ((l_i % swa_p) == full_off) else sw)
            for l_i in range(le_i, int(mcfg["layers"])):
                logical_windows.append(-1 if ((l_i % swa_p) == full_off) else sw)
        else:
            for l_i in range(int(mcfg["layers"])):
                logical_windows.append(-1 if ((l_i % swa_p) == full_off) else sw)

        arg_blk_cs = build_arg_block_cumsum(cats_mmap) if str(args.win_sample_mode) == "prop_exact" else None
        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
        resampler_s3 = GoldenEpochResampler(p_inc_s3, repo_ids, holdout_set, seed=args.seed + 1777)

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
                max_wins_per_sess=int(args.max_wins_per_sess),
                win_sample_mode=str(args.win_sample_mode),
                prop_exact_alpha=float(args.prop_exact_alpha),
                arg_blk_cs=arg_blk_cs,
            )

        def pack_fn_s3(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_s3, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
                max_wins_per_sess=int(args.max_wins_per_sess),
                win_sample_mode=str(args.win_sample_mode),
                prop_exact_alpha=float(args.prop_exact_alpha),
                arg_blk_cs=arg_blk_cs,
            )

        epoch_cache = {}
        epoch_cache_s3 = {}
        seen_T_pack = set()
        for T_s, _, _, _ in stages:
            if T_s not in seen_T_pack:
                seen_T_pack.add(T_s)
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)
        if len(stages) >= 3:
            epoch_cache_s3[(stages[-1][0], 0)] = pack_fn_s3(stages[-1][0], 0)
        ep0_T = stages[0][0]
        primary_ep_toks = max(1, len(epoch_cache[(ep0_T, 0)]) * int(ep0_T))

        n_extra_admitted = len(extra_disc_res.get("admitted", [])) if extra_disc_res else 0
        want_extra = (int(args.extra_enable) > 0) and (n_extra_admitted > 0) and (float(args.extra_prob_max) > 0.0)
        init_extra_p = float(args.extra_prob_max) if (want_extra and (smoke_mode or float(args.extra_min_primary_epochs) <= 0.0)) else 0.0
        extra_prob_ref = [init_extra_p]
        if want_extra:
            extra_streamer = ExtraWindowStreamer(
                ctok,
                tagger,
                extra_disc_res,
                holdout_repo_keys,
                rank=rank,
                world=world,
                seed=args.seed,
                max_T=T_final,
                loop_k=int(args.extra_loop_k),
                win_sample_mode=str(args.win_sample_mode),
                prop_exact_alpha=float(args.prop_exact_alpha),
            )
            atexit.register(extra_streamer.stop)

        # 5. Length-12 Category LUTs (`cat=10` masked empty-arg / foreign-EOF -> exact `0.0` weight) + Inkling2Mini + MuonH
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True, False, False, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)

        surf_rows = None
        surf_stats = {"enabled": False}
        if int(args.dual_surface) > 0:
            surf_specials = (
                list(ctok.special_tokens.values())
                + list(ctok.system_bodies.values())
                + [int(ctok.bos_id), int(ctok.eos_id)]
            )
            surf_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=surf_specials).to(
                device=device, dtype=torch.long
            )
            LEX.zero_non_owner_(model.embed.weight, surf_rows)
            LEX.zero_non_owner_(model.lm_head.weight, surf_rows)
            model.embed_surface_rows = surf_rows
            model.head_surface_rows = surf_rows
            sr_cpu = surf_rows.cpu().numpy()
            surf_stats = {
                "enabled": True,
                "n_lemma_owners": int(len(np.unique(sr_cpu[:, 0]))),
                "n_pref3_owners": int(len(np.unique(sr_cpu[:, 1]))),
                "n_suff3_owners": int(len(np.unique(sr_cpu[:, 2]))),
            }

        # 5b. Sqrt-Repo-Balanced `<tool_args>` `lse=0` Readout Prior (`head_bias`, non-holdout `/data/train` only)
        args_prior_active = False
        args_prior_lse = 0.0
        args_prior_toks = 0
        has_chat_headers = int(probe_counts[1] + probe_counts[2] + probe_counts[4] + probe_counts[5]) > 0
        if float(args.args_prior_scale) > 0.0 and has_chat_headers:
            hb_gpu = torch.zeros(ctok.vocab_size, dtype=torch.float32, device=device)
            prior_meta = [False, 0]
            if rank == 0:
                try:
                    n_d_tot = len(offs)
                    stride_p = max(1, n_d_tot // 4096)
                    cand_p = [d_p for d_p in range(0, n_d_tot, stride_p) if d_p not in holdout_set]
                    if cand_p:
                        if int(args.args_prior_repo_bal) > 0 and len(repo_ids) == n_d_tot:
                            r_sub = np.asarray([int(repo_ids[d_p]) for d_p in cand_p], dtype=np.int64)
                            _, r_inv, r_cnts = np.unique(r_sub, return_inverse=True, return_counts=True)
                            doc_w = 1.0 / np.sqrt(np.maximum(1.0, r_cnts[r_inv].astype(np.float64)))
                            doc_w = doc_w / max(1e-12, float(doc_w.mean()))
                        else:
                            doc_w = np.ones(len(cand_p), dtype=np.float64)
                        arg_wcnt = np.zeros(ctok.vocab_size, dtype=np.float64)
                        raw_arg_toks = 0
                        for w_d, d_p in zip(doc_w, cand_p):
                            lo_p, hi_p = int(offs[d_p, 0]), int(offs[d_p, 1])
                            if hi_p - lo_p < 2:
                                continue
                            c_p = cats_mmap[lo_p + 1:hi_p]
                            m_p = (c_p == 6) | (c_p == 7)
                            if np.any(m_p):
                                t_p = np.asarray(toks[lo_p + 1:hi_p][m_p], dtype=np.int64)
                                raw_arg_toks += int(len(t_p))
                                arg_wcnt += float(w_d) * np.bincount(t_p, minlength=ctok.vocab_size)
                        tot_w_p = float(arg_wcnt.sum())
                        if raw_arg_toks >= 64 and tot_w_p > 0.0:
                            sm_p = 8.0
                            p_u = (arg_wcnt + sm_p) / float(tot_w_p + sm_p * ctok.vocab_size)
                            hb_raw = torch.from_numpy(np.log(p_u).astype(np.float32)) * float(args.args_prior_scale)
                            hb_f32 = hb_raw - torch.logsumexp(hb_raw, dim=0)
                            hb_gpu.copy_(hb_f32.to(device=device))
                            prior_meta = [True, raw_arg_toks]
                except BaseException as exc_p:
                    print(f"[warn] args_prior fallback to zeros: {exc_p!r}", flush=True)
            if use_ddp:
                dist.broadcast_object_list(prior_meta, src=0)
                dist.broadcast(hb_gpu, src=0)
            if prior_meta[0]:
                model.head_bias.copy_(hb_gpu)
                args_prior_active = True
                args_prior_toks = int(prior_meta[1])
                args_prior_lse = float(torch.logsumexp(model.head_bias.float(), dim=0).item())
                if rank == 0:
                    print(
                        f"[args_prior] scale={args.args_prior_scale:.3f} repo_bal={int(bool(args.args_prior_repo_bal))} "
                        f"toks={args_prior_toks:,} lse={args_prior_lse:+.3e} "
                        f"range=[{float(model.head_bias.min().item()):+.3f}, {float(model.head_bias.max().item()):+.3f}]",
                        flush=True,
                    )

        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, int(args.hidden), device) if (args.smem_ce and device.type == "cuda") else False

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
            head_row_eq=float(args.head_row_eq),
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
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=world, surf_rows=surf_rows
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

        has_args_cats = int(probe_counts[6] + probe_counts[7]) > 0
        ls_nonargs_eff = float(args.ls_nonargs) if (has_args_cats and float(args.ls_nonargs) > 0.0) else 0.0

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
                + w7_cur * w_copy_lut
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
                a_mask_m = ((cat_m == 6) | (cat_m == 7)).to(torch.float32) * vf_m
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
                        w2_cand_m = mtp_cat_lut.index_select(0, cat_idx_m[1:]) * valid2_m.to(torch.float32)
                        k2_m = min(mtp_cap, N_loc_m - 1)
                        w2_sel_m, idx2_m = torch.topk(w2_cand_m, k=k2_m, largest=True, sorted=False)
                        w2_sum_acc = w2_sum_acc + w2_sel_m.sum()
                    if lam3_cur > 0.0 and N_loc_m >= 3:
                        valid3_m = val_m[:-2] & val_m[1:-1] & val_m[2:]
                        w3_cand_m = mtp_cat_lut.index_select(0, cat_idx_m[2:]) * valid3_m.to(torch.float32)
                        k3_m = min(mtp_cap, N_loc_m - 2)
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
                    inv_micro, (m_i > 0), (m_i == n_micro - 1),
                    model.head_bias, ls_nonargs_eff,
                )
                loss_main_sum = loss_main_sum + loss_main_m.detach()
                anll_sum = anll_sum + args_stats_out[0]
                acnt_sum = acnt_sum + args_stats_out[1]

                total_loss_m = loss_main_m
                if mtp_active:
                    W_det = opt.head_act.detach()
                    if surf_rows is not None:
                        emb_det = LEX.compose_vocab(model.embed.weight.detach(), surf_rows).to(h_m.dtype)
                    else:
                        emb_det = model.embed.weight.detach().to(h_m.dtype)
                    if lam2_cur > 0.0 and idx2_m is not None and idx2_m.numel() > 0:
                        m2 = idx2_m.numel()
                        h2_in = h_m.index_select(0, idx2_m)
                        e1_2 = emb_det.index_select(0, tgt_m.index_select(0, idx2_m))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_m.index_select(0, idx2_m + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel_m, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                            None, 0.0, False, inv_micro, False, False,
                            model.head_bias, 0.0,
                        )
                        total_loss_m = total_loss_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3_m is not None and idx3_m.numel() > 0:
                        m3 = idx3_m.numel()
                        h3_in = h_m.index_select(0, idx3_m)
                        e1_3 = emb_det.index_select(0, tgt_m.index_select(0, idx3_m))
                        e2_3 = emb_det.index_select(0, tgt_m.index_select(0, idx3_m + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_m.index_select(0, idx3_m + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel_m, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                            None, 0.0, False, inv_micro, False, False,
                            model.head_bias, 0.0,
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

        # 6. Warmup across distinct `N_loc` shapes before training timer starts (CPU `init_sd` saves ~1.4 GiB HBM!)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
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
                offs=offs, canon_lut=tagger.canon_lut,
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
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            offs=offs, canon_lut=tagger.canon_lut,
            extra_streamer=extra_streamer, extra_prob_ref=extra_prob_ref,
        )
        first_micro_batches = [loader.next(device) for _ in range(cur_grad_accum)]

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        # 7. Initialize clock-free `[B][2.4h]` wall-time budget controller (uses line-1 `T0` + `budget.json`)
        raw_budget_s = _read_run_budget_seconds(args.out, default_s=9000.0)
        eff_total_wall_s = (
            min(raw_budget_s, float(args.target_train_wall))
            if float(args.target_train_wall) > 0.0
            else raw_budget_s
        )
        reserve_s = 0.0 if smoke_mode else min(float(args.post_reserve_s), 0.25 * eff_total_wall_s)
        tw_t = torch.zeros(1, dtype=torch.float32, device=device)
        if rank == 0:
            tw_t[0] = float(time.perf_counter() - T0)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())
        m_budget_s = max(0.5, eff_total_wall_s - wall_so_far - reserve_s)

        if not val_curve_docs and val_doc_ids:
            val_curve_docs = _filter_docs_with_args(
                val_doc_ids, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=1 if smoke_mode else 2
            )[: (4 if smoke_mode else 16)]
            if not val_curve_docs:
                val_curve_docs = list(val_doc_ids[: min(8, len(val_doc_ids))])

        if rank == 0:
            p_counts = model.param_counts()
            n_mtp_p = sum(p.numel() for p in mtp_params)
            admitted_names = [s["name"] for s in extra_disc_res.get("admitted", [])] if extra_disc_res else []
            print(
                f"[setup] wall={time.perf_counter()-T0:.1f}s (tok_fit={t_tok_fit:.1f}s,retok={retok_stats['retok_s']:.1f}s,"
                f"extra_disc={extra_disc_s:.1f}s[{len(admitted_names)}],workers={retok_stats['workers']},sys_macros={retok_stats['n_system_macros']}) "
                f"Inkling2Mini L={args.layers}x{args.loop_passes}p D={args.hidden} I={args.mlp_dim} H={args.heads}/{args.kv_heads}x{args.head_dim} "
                f"canon_q={int(bool(args.canon_q))} params={p_counts['total_params']/1e6:.2f}M(non_emb={p_counts['non_embed_params']/1e6:.2f}M,"
                f"logical={p_counts['logical_non_embed_activations']/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"mp_osc=({int(bool(args.mp_osc))},strata={sel_stats.get('n_strata', 1)},drift={sel_stats.get('mp_max_drift', 0.0):.1e},"
                f"holdout_val={len(val_curve_docs)},holdout_aux={len(aux_fit_docs)}) "
                f"extra_p0={extra_prob_ref[0]:.2f} prim_ep_toks={primary_ep_toks/1e6:.1f}M "
                f"train_budget={m_budget_s:.1f}s(tot={eff_total_wall_s:.0f}s) smem_ce={smem_ok} stages={stages}",
                flush=True,
            )

        loop_t0 = time.perf_counter()
        ctrl_t = torch.zeros(3, dtype=torch.float32, device=device)
        if rank == 0:
            ctrl_t[0] = 0.0
            ctrl_t[1] = float(time.perf_counter() - T0)
            ctrl_t[2] = 0.0
        if use_ddp:
            dist.broadcast(ctrl_t, src=0)
        real_wall_cur = float(ctrl_t[1].item())
        wall_t = torch.zeros(1, dtype=torch.float32, device=device)
        cap_hit = False

        step = 0
        stage_steps = 0
        stage_micro_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        primary_toks_seen = 0.0
        stage_log = []
        step_curve = []
        elapsed_s = 0.0
        avg_dt = 0.45
        last_sync_step = 0
        last_sync_tot = 0.0
        rb_snap = None
        n_rollbacks = 0

        swa_k = max(0, int(args.swa_k))
        swa_milestones = (
            [float(args.swa_start) + (0.985 - float(args.swa_start)) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
            if swa_k >= 2
            else ([float(args.swa_start)] if swa_k == 1 else [])
        )
        swa_next_i = 0

        curve_milestones = [0.25, 0.50, 0.75] if (not smoke_mode and bool(val_curve_docs)) else []
        curve_next_i = 0
        eq_step_target = int(args.curve_equal_step) if (not smoke_mode and bool(val_curve_docs) and int(args.curve_equal_step) > 0) else 0
        eq_step_done = False
        telemetry_1h_target = float(args.telemetry_1h_s) if (not smoke_mode and bool(val_curve_docs) and float(args.telemetry_1h_s) > 0.0) else 0.0
        telemetry_1h_done = False
        val_curve = []

        # 8. Timed training loop
        while True:
            step += 1
            stage_steps += 1
            stage_micro_steps += cur_grad_accum
            step_toks = cur_B * cur_T * cur_grad_accum
            total_tokens += step_toks
            primary_toks_seen += float(step_toks) * max(0.0, 1.0 - float(extra_prob_ref[0]))
            if step == 1:
                micro_cur = first_micro_batches
                first_micro_batches = None
            else:
                micro_cur = [loader.next(device) for _ in range(cur_grad_accum)]

            if args.max_steps > 0:
                t_frac_sched = step_clock_frac((step - 0.5) / float(max(1, args.max_steps)))
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1e-3, m_budget_s))

            if extra_streamer is not None and int(args.extra_enable) > 0:
                ex_end = max(1e-4, float(args.extra_end_frac))
                ex_plat = min(ex_end - 1e-4, max(0.0, float(args.extra_plateau_frac)))
                prim_ep_cur = primary_toks_seen / float(primary_ep_toks)
                min_prim_ep = 0.0 if smoke_mode else max(0.0, float(args.extra_min_primary_epochs))
                if t_frac_sched >= ex_end or prim_ep_cur < min_prim_ep:
                    extra_prob_ref[0] = 0.0
                else:
                    ramp_in = (
                        1.0
                        if min_prim_ep <= 0.0
                        else min(1.0, max(0.05, (prim_ep_cur - min_prim_ep) / 0.15))
                    )
                    if t_frac_sched <= ex_plat:
                        decay_out = 1.0
                    else:
                        decay_out = max(0.0, 1.0 - (t_frac_sched - ex_plat) / max(1e-6, ex_end - ex_plat))
                    extra_prob_ref[0] = float(args.extra_prob_max) * ramp_in * decay_out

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
                opt.pema_update(t_frac_sched, gamma=float(args.pema_gamma), t0=float(args.pema_start))

            est_elapsed_after = last_sync_tot + (step - last_sync_step) * avg_dt
            est_real_wall = wall_so_far + est_elapsed_after
            next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
            next_curve_frac = curve_milestones[curve_next_i] if curve_next_i < len(curve_milestones) else 2.0
            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (eq_step_target > 0 and step == eq_step_target)
                or (telemetry_1h_target > 0.0 and (not telemetry_1h_done) and est_real_wall >= telemetry_1h_target - 15.0)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                or (curve_next_i < len(curve_milestones) and t_frac_sched >= next_curve_frac - 0.015)
                or (args.max_steps == 0 and est_elapsed_after >= max(0.0, m_budget_s - 24.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(time.perf_counter() - loop_t0)
                    ctrl_t[1] = float(time.perf_counter() - T0)
                    ctrl_t[2] = 0.0 if math.isfinite(float(loss.item())) else 1.0
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t[0].item())
                real_wall_cur = float(ctrl_t[1].item())
                bad_loss = float(ctrl_t[2].item()) > 0.5
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot

                if bad_loss and rb_snap is not None and n_rollbacks < 3:
                    p_snap, h_snap, a_snap, rb_step = rb_snap
                    with torch.no_grad():
                        for k_g, v_g in p_snap.items():
                            opt.P_sh[k_g].copy_(v_g.to(device=device))
                            opt.buf_sh[k_g].zero_()
                        opt.head_sh.copy_(h_snap.to(device=device))
                        opt.h_mu_sh.zero_()
                        for p_dst, p_src in zip(opt.adam_params, a_snap):
                            p_dst.copy_(p_src.to(device=device))
                        opt.sync_fp32_to_model()
                        opt.writeback_act_to_model()
                    n_rollbacks += 1
                    if rank == 0:
                        print(f"[warn] non-finite loss at step={step}; rolled back to step={rb_step} (#{n_rollbacks})", flush=True)
                elif (not bad_loss) and (not smoke_mode) and (step % 250 == 0):
                    rb_snap = (
                        {k_g: v_g.detach().cpu().clone() for k_g, v_g in opt.P_sh.items()},
                        opt.head_sh.detach().cpu().clone(),
                        [p_a.detach().cpu().clone() for p_a in opt.adam_params],
                        int(step),
                    )

                if args.max_steps > 0 and args.step_wall_cap > 0 and not cap_hit:
                    if rank == 0:
                        wall_t[0] = float(time.perf_counter() - T0)
                    if use_ddp:
                        dist.broadcast(wall_t, src=0)
                    cap_hit = float(wall_t.item()) >= args.step_wall_cap
                    if cap_hit and rank == 0:
                        print(f"[warn] step_wall_cap {args.step_wall_cap:.0f}s hit at step {step}/{args.max_steps}", flush=True)

                t_sync_frac = step_clock_frac(step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1e-3, m_budget_s))
                if (not bad_loss) and swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                    opt.swa_update()
                    while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                        swa_next_i += 1

                hit_frac_curve = (curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i])
                hit_eq_step = (eq_step_target > 0 and (not eq_step_done) and step == eq_step_target)
                hit_1h_wall = (telemetry_1h_target > 0.0 and (not telemetry_1h_done) and real_wall_cur >= telemetry_1h_target)
                if (not bad_loss) and (hit_frac_curve or hit_eq_step or hit_1h_wall) and val_curve_docs:
                    t_ev0 = time.perf_counter()
                    opt.sync_fp32_to_model()
                    model.eval()
                    vbpb_c = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_curve_docs,
                        fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        max_windows=2,
                    )
                    model.train()
                    opt.writeback_act_to_model()
                    tags_hit = []
                    if hit_frac_curve:
                        tags_hit.append("frac")
                    if hit_eq_step:
                        tags_hit.append("eq3349")
                    if hit_1h_wall:
                        tags_hit.append("wall_1h")
                    pt = {
                        "tag": "+".join(tags_hit),
                        "frac": round(float(t_sync_frac), 3),
                        "step": int(step),
                        "tokens_b": round(total_tokens / 1e9, 4),
                        "prim_ep": round(primary_toks_seen / float(primary_ep_toks), 3),
                        "clock_s": round(elapsed_s, 1),
                        "wall_s": round(real_wall_cur, 1),
                        "val_bpb": round(vbpb_c, 6),
                        "eval_s": round(time.perf_counter() - t_ev0, 2),
                    }
                    val_curve.append(pt)
                    if rank == 0:
                        print(f"[curve] {pt}", flush=True)
                    if hit_eq_step:
                        eq_step_done = True
                    if hit_1h_wall:
                        telemetry_1h_done = True
                    while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                        curve_next_i += 1
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt
                real_wall_cur = wall_so_far + elapsed_s

            stop_wall = (
                args.max_steps == 0
                and (
                    elapsed_s >= m_budget_s
                    or real_wall_cur >= eff_total_wall_s - reserve_s
                )
            )

            if rank == 0 and (step == 1 or step % args.log_every == 0 or stop_wall):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = max(0.0, float(time.perf_counter() - loop_t0))
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * step_toks) / stg_dt
                step_curve.append({
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "clock_s": round(tot_r0, 2),
                    "loss": round(float(loss.item()), 5),
                    "args_nll": round(args_nll, 5),
                    "extra_p": round(float(extra_prob_ref[0]), 3),
                })
                t_lbl = f"{cur_T // 1024}K" if cur_T >= 1024 else str(cur_T)
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({t_lbl}x{cur_B}x{cur_grad_accum}) "
                    f"toks={total_tokens/1e9:.3f}B(ep={primary_toks_seen/primary_ep_toks:.2f},ex={extra_prob_ref[0]:.2f}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            if stop_wall or cap_hit or (args.max_steps > 0 and step >= args.max_steps):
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

            t_frac_next = step_clock_frac(step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1e-3, m_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(time.perf_counter() - loop_t0)
                        ctrl_t[1] = float(time.perf_counter() - T0)
                        ctrl_t[2] = 0.0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t[0].item())
                    real_wall_cur = float(ctrl_t[1].item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1e-3, m_budget_s)
                if t_frac_next >= cur_end_frac:
                    if loader.extra_streamer is not None:
                        prim_b_t = torch.tensor([int(loader.prim_bins_consumed)], dtype=torch.int64, device=device)
                        if use_ddp and world > 1:
                            dist.all_reduce(prim_b_t, op=dist.ReduceOp.SUM)
                        prim_steps_cur = int((int(prim_b_t.item()) + cur_B // 2) // max(1, cur_B))
                        ep_next, frac_next = loader.cursor_state(prim_steps_cur)
                    else:
                        ep_next, frac_next = loader.cursor_state(stage_micro_steps)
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
                    is_final_cooldown_stage = (len(stages) >= 3) and (cur_stage_idx == len(stages) - 1)
                    stop_extra_on_s3 = is_final_cooldown_stage and (cur_end_frac >= 2.0) and (float(args.extra_end_frac) <= float(args.stage2_end) + 1e-6)
                    if stop_extra_on_s3 and extra_streamer is not None:
                        extra_prob_ref[0] = 0.0
                        extra_streamer.stop()
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block,
                        (epoch_cache_s3 if is_final_cooldown_stage else epoch_cache),
                        (pack_fn_s3 if is_final_cooldown_stage else pack_fn),
                        start_ep=ep_next, start_frac=frac_next,
                        offs=offs, canon_lut=tagger.canon_lut,
                        extra_streamer=(None if stop_extra_on_s3 else extra_streamer),
                        extra_prob_ref=extra_prob_ref,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} ga={cur_grad_accum} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        # 9. Stop background loader & extra streamer + run ZeRO-1 `{raw_final, plain_swa, norm_swa, norm_pema}` OOS tournament
        rb_snap = None
        loader.stop()
        loader = None
        extra_bins_local = int(extra_streamer.bins_served) if extra_streamer is not None else 0
        if extra_streamer is not None:
            extra_streamer.stop()
            extra_streamer = None
        ex_bins_t = torch.tensor([extra_bins_local], dtype=torch.int64, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(ex_bins_t, op=dist.ReduceOp.SUM)
        extra_bins_total = int(ex_bins_t.item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = max(0.0, float(time.perf_counter() - loop_t0)) if rank == 0 else elapsed_s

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
            opt.pema_update(1.0, gamma=float(args.pema_gamma), t0=float(args.pema_start))
        opt.sync_fp32_to_model()

        swa_info = {
            "enabled": False,
            "winner": "raw_final",
            "n_swa": int(opt.swa_count),
            "n_pema": int(opt.pema_count),
        }
        if val_curve_docs:
            max_w_ev = 1 if smoke_mode else 2
            bpb_final = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, val_curve_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_ev,
            )
            cands = [("raw_final", bpb_final)]
            cand_specs = {}
            live_bak = None
            alphas_try = (1.0,) if smoke_mode else (0.5, 0.75, 1.0)
            if opt.swa_count >= 2:
                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=False, source="swa")
                bpb_plain_swa = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev,
                )
                cands.append(("plain_swa", bpb_plain_swa))
                cand_specs["plain_swa"] = (1.0, False, "swa")

                for a_try in alphas_try:
                    c_nm = "norm_swa" if a_try >= 1.0 else f"norm_swa_{int(round(a_try * 100))}"
                    live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
                    bpb_c = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_curve_docs,
                        fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        max_windows=max_w_ev,
                    )
                    cands.append((c_nm, bpb_c))
                    cand_specs[c_nm] = (a_try, True, "swa")

            if opt.pema_count >= 2:
                for a_try in alphas_try:
                    c_nm = "norm_pema" if a_try >= 1.0 else f"norm_pema_{int(round(a_try * 100))}"
                    live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak, sphere_reproject=True, source="pema")
                    bpb_c = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_curve_docs,
                        fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        max_windows=max_w_ev,
                    )
                    cands.append((c_nm, bpb_c))
                    cand_specs[c_nm] = (a_try, True, "pema")

            winner, best_bpb = "raw_final", bpb_final
            for c_name, c_bpb in cands[1:]:
                if c_bpb < best_bpb and c_bpb < bpb_final - 1e-4:
                    winner, best_bpb = c_name, c_bpb

            if winner == "raw_final":
                if live_bak is not None:
                    opt.restore_live_model(live_bak)
            else:
                w_alpha, w_sphere, w_src = cand_specs[winner]
                opt.sync_swa_to_model(alpha=w_alpha, live_adam_backup=live_bak, sphere_reproject=w_sphere, source=w_src)

            del live_bak
            cand_dict = {k: round(float(v), 6) for k, v in cands}
            swa_info = {
                "enabled": winner != "raw_final",
                "winner": winner,
                "n_swa": int(opt.swa_count),
                "n_pema": int(opt.pema_count),
                "candidates": cand_dict,
                "gain": round(bpb_final - best_bpb, 6),
            }
            if rank == 0:
                print(
                    f"[tournament] cands={cand_dict} -> winner={winner} (gain={bpb_final - best_bpb:+.5f})",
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
            })

        opt.swa_free()
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 9b. Zero-cost DualSurface fold FIRST, then scalar `1/tau*` + 6-step convex-Newton `post_logit` `id_inv_tau`
        if surf_rows is not None:
            with torch.no_grad(), M.uncompiled_blocks():
                probe_len = min(64, int(mcfg["seq_len"]))
                probe_ids = torch.arange(probe_len, device=device, dtype=torch.long) % int(ctok.vocab_size)
                probe_cu = torch.tensor([0, probe_len], device=device, dtype=torch.int32)
                h_pre = model.hidden(probe_ids, probe_cu, probe_len)
                W_pre, hb_pre = _head_weight_fp32_eval(model, device)
                log_pre = F.linear(h_pre.float(), W_pre, hb_pre)

                LEX.fold_surface_rows_(model.embed.weight, surf_rows)
                LEX.fold_surface_rows_(model.lm_head.weight, surf_rows)
                model.embed_surface_rows = None
                model.head_surface_rows = None

                h_post = model.hidden(probe_ids, probe_cu, probe_len)
                W_post, hb_post = _head_weight_fp32_eval(model, device)
                log_post = F.linear(h_post.float(), W_post, hb_post)
                fold_diff = float((log_pre - log_post).abs().max().item())
                surf_stats["fold_max_abs_diff"] = fold_diff
                if fold_diff > 1e-3:
                    raise RuntimeError(f"DualSurface fold mismatch: max_abs_diff={fold_diff}")
                if rank == 0:
                    print(f"[dual_surface] folded into embed & lm_head | stats={surf_stats}", flush=True)

        tau_info = {"enabled": False, "tau": 1.0, "gain": 0.0}
        if int(args.tau_calibrate) > 0 and val_curve_docs:
            max_w_tau = 1 if smoke_mode else 2
            best_tau, bpb_tau1, best_tau_bpb, tau_grid = calibrate_readout_tau(
                model, ctok, toks, cats_mmap, offs, val_curve_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_tau,
            )
            tau_gain = bpb_tau1 - best_tau_bpb
            if abs(best_tau - 1.0) > 1e-6 and tau_gain >= 1e-4:
                with torch.no_grad():
                    inv_tau = 1.0 / float(best_tau)
                    model.lm_head.weight.mul_(inv_tau)
                    model.head_bias.mul_(inv_tau)
                    hb_lse = torch.logsumexp(model.head_bias.float(), dim=0)
                    model.head_bias.sub_(hb_lse.to(model.head_bias.dtype))
                tau_info = {
                    "enabled": True,
                    "tau": round(float(best_tau), 4),
                    "gain": round(float(tau_gain), 6),
                    "grid": tau_grid,
                }
            else:
                tau_info = {
                    "enabled": False,
                    "tau": 1.0,
                    "gain": 0.0,
                    "grid": tau_grid,
                }
            if rank == 0:
                print(f"[tau_cal] {tau_info}", flush=True)

        id_tau_info = {"enabled": False}
        if int(args.post_id_inv_tau) > 0 and int(args.post_tau_steps) > 0 and aux_fit_docs and val_curve_docs:
            max_w_it = 1 if smoke_mode else 2
            accepted_it, best_alpha_it, id_tau_info = fit_and_select_post_id_inv_tau(
                model, ctok, toks, cats_mmap, offs,
                aux_fit_docs=aux_fit_docs,
                val_eval_docs=val_curve_docs,
                fixed_N_loc=max_local_toks,
                device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_it,
                n_newton=int(args.post_tau_steps),
            )
            if accepted_it and best_alpha_it is not None:
                mcfg["use_id_inv_tau"] = True
                mcfg["id_inv_tau_mode"] = "post_logit"
                model.c["use_id_inv_tau"] = True
                model.c["id_inv_tau_mode"] = "post_logit"
                model.id_inv_tau_mode = "post_logit"
                model.register_buffer("id_inv_tau", best_alpha_it.to(device=device, dtype=torch.float32), persistent=True)
                val_curve.append({
                    "tag": "post_id_inv_tau",
                    "frac": 1.0,
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "clock_s": round(t_train_done, 1),
                    "val_bpb": id_tau_info["best_bpb"],
                    "m": id_tau_info["m"],
                    "gain": id_tau_info["gain"],
                })
            if rank == 0:
                print(f"[post_id_inv_tau] {id_tau_info}", flush=True)

        # 10. Collective-safe atomic checkpoint save on rank 0, then barrier + destroy_process_group
        save_err = None
        if rank == 0:
            cfg_tmp = None
            pt_tmp = None
            try:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=args.out, prefix=".model-", suffix=".pt", delete=False
                ) as f_pt:
                    pt_tmp = f_pt.name
                torch.save(model.state_dict(), pt_tmp)
                os.replace(pt_tmp, os.path.join(args.out, "model.pt"))
                pt_tmp = None

                mean_step_s = t_train_done / max(1, step)
                overall_tok_s = total_tokens / max(1e-6, t_train_done)
                cfg_out = {
                    "model": mcfg,
                    "tokenizer_path": tok_src_path,
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - T0, 2),
                        "clock_s": round(t_train_done, 3),
                        "steps": int(step),
                        "total_tokens": int(total_tokens),
                        "primary_epochs": round(primary_toks_seen / float(primary_ep_toks), 4),
                        "mean_step_s": round(mean_step_s, 5),
                        "tokens_per_s": int(round(overall_tok_s)),
                        "tok_fit_s": round(t_tok_fit, 2),
                        "retok_s": round(float(retok_stats["retok_s"]), 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "n_system_macros": int(retok_stats["n_system_macros"]),
                        "repo_norm_q": bool(args.repo_norm_q),
                        "win_sample_mode": str(args.win_sample_mode),
                        "ls_nonargs": float(ls_nonargs_eff),
                        "triton_attn": bool(M._HAS_TRITON),
                        "smem_ce": bool(smem_ok),
                        "n_rollbacks": int(n_rollbacks),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "extra_admitted": [s["name"] for s in extra_disc_res.get("admitted", [])] if extra_disc_res else [],
                        "extra_disc_s": round(float(extra_disc_s), 2),
                        "extra_bins_total": int(extra_bins_total),
                        "args_prior": {
                            "scale": float(args.args_prior_scale),
                            "active": bool(args_prior_active),
                            "toks": int(args_prior_toks),
                            "lse": round(float(args_prior_lse), 8),
                        },
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "dual_surface": surf_stats,
                        "tau_calibration": tau_info,
                        "post_id_inv_tau": id_tau_info,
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
                cfg_tmp = None
                print(
                    f"[done] Inkling2Mini steps={step} total_toks={total_tokens/1e9:.3f}B "
                    f"clock={t_train_done:.1f}s wall={time.perf_counter()-T0:.1f}s tournament={swa_info} "
                    f"tau={tau_info.get('tau', 1.0)} id_tau={id_tau_info.get('enabled', False)}",
                    flush=True,
                )
            except BaseException as exc:
                traceback.print_exc()
                save_err = repr(exc)
                for p_clean in (pt_tmp, cfg_tmp):
                    if p_clean is not None:
                        try:
                            os.unlink(p_clean)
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
        if extra_streamer is not None:
            try:
                extra_streamer.stop()
            except Exception:
                pass
        if extra_disc is not None:
            try:
                extra_disc.cleanup_tmp()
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

def main():
    _run_main()


if __name__ == "__main__":
    main()


