"""Group A (`sr-11/exp08-a60m-inkling2-unloop18-msar-lexmix-lse0`): Unlooped 18L Inkling 2 Mini (`D=1024`, `18L x 1p`) Trainer.

Faithful full-width Inkling 2 Mini (`/opt/start/arch/inkling_2_mini`, Apache-2.0) unlooped to `18` unique physical layers
(`loop_num_passes = 1`, `6` Block-AttnRes blocks of `3` at `[L0, L3, L6, L9, L12, L15]`, `15` sliding-1024 + `3` boundary-aligned full-32K layers at `[L3, L9, L15]`)
on `/data/train` (and dynamic `/data/train/extra/` via 2-tier Trajectory-DSIR when present):
  - Group-D exact-equivalence SM90 kernel stack (`inkling_attn_fourier` `near=64, freqs=32` + Hopper FA3 `SPLIT_FAR` +
    per-step `_split_band_pack` metadata reuse, `inkling_canond_swiglu` packed zero-extra-VRAM Canon-D, `inkling_static_sconv`,
    `inkling_sconv`, `inkling_attnres` `KP=8`, compiled `_MLP_POST` RMSNorm fusion, adaptive `68 GiB` uncheckpointed preflight guard, and CUDA BF16 precast `load()`)
  - Multi-seed + 8xH100-validated (`nanotb/399` vs `nanotb/423` & `nanotb/429`) `exp08` trunk + readout stack:
    * Boundary-aligned `Full-32K` at `[L3, L9, L15]` (`full_attn_offset=3`, `attn_res_block=3`, `reset_boundary=1`)
    * Boundary `MSAR-12` at `[L0, L3, L6, L9, L12, L15]` (`+73.7K` params, `<eos>`-isolated 12-tap block-source mixer) + `Canon-D` (`use_canon_d=1`)
    * `Full-32K`-only `BoundaryLexMixV` at `[L3, L9, L15]` (`+0.786M` params, zero-init V residual pre-`v_conv`)
    * Per-layer `SublayerScale(attn=2.0, mlp=0.5)` + `<eos>`-isolated `Smear` + compile-away `DualSurface`
    * Non-holdout `<tool_args>` `ArgsOnly-LSE0` `head_prior_bias` (`c + 8.0`, `linear_mb`) + `head_row_eq=0.15` + repo-disjoint 6-step Newton post-logit `id_inv_tau[ids[t]]`
  - Pre-CUDA 64-worker forked fused setup (`PackedBytes` + `worker_encoder` + `AtomicThinkMixin` + `token_bounds`) +
    dual-corpus `system_bodies` prefix macros (`sr-53`) + `/mean_q` sampler fix (`sr-58`, `repo_norm_q=1`) + active `ExtraDSIRPool` (`p_max=0.36`, annealing `[0.58 -> 0.78]` to `0%`)
  - Constant-`N_loc` (`32,768`) 2-Stage schedule (`stage1_end=0.12`, `16Kx16x1 -> 32Kx8x1`, `wsd_decay=0.78`, `lr_mult=0.90`) + 8x ZeRO-1 `ShardedInklingMuonH(head_row_eq=0.15)` +
    split-half-gated re-origined `PEMA(0.78, g=2.50)` tournament + `1/tau*` + post-logit `id_inv_tau` calibration.
  - Zero external lookup bonuses, zero test-time adaptation, and strict train-split-only data access.
"""
import atexit
import os
import shutil
import tempfile
import time

_T0_PROCESS = time.perf_counter()

# Force PID+rank isolated /tmp JIT + temp dirs (`=`, NOT `setdefault`) BEFORE `import torch` / `triton`:
# sandbox GPU nodes preset `TMPDIR` / `TORCHINDUCTOR_CACHE_DIR` onto fuse-overlayfs (`EPERM` on CxxBuild chmod).
_uid_env = os.getuid() if hasattr(os, "getuid") else 0
_init_pid = os.getpid()
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{_uid_env}_{_init_pid}_r{_local_rank_env}"
for _sub_dir, _env_key in (
    ("tmp", "TMPDIR"),
    ("tmp", "TEMP"),
    ("tmp", "TMP"),
    ("triton", "TRITON_CACHE_DIR"),
    ("inductor", "TORCHINDUCTOR_CACHE_DIR"),
    ("torch_ext", "TORCH_EXTENSIONS_DIR"),
):
    _dir_path = f"{_jit_root}/{_sub_dir}"
    os.makedirs(_dir_path, exist_ok=True)
    os.environ[_env_key] = _dir_path
tempfile.tempdir = f"{_jit_root}/tmp"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _cleanup_train_jit_root():
    if os.getpid() == _init_pid:
        shutil.rmtree(_jit_root, ignore_errors=True)


atexit.register(_cleanup_train_jit_root)

import argparse
import collections
from datetime import timedelta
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
import traceback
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
import dsir_extra as DSIR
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
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Unlooped 18L Full-Width Inkling 2 Mini (`D=1024`, 18 physical layers x 1 pass, Full-32K at `[L3, L9, L15]`)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=0)
    ap.add_argument("--attn_res_block", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--ckpt_start", type=int, default=0)
    ap.add_argument("--ckpt_end", type=int, default=0)
    ap.add_argument("--split_checkpoint_loop", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--smear_cap", type=float, default=0.20)
    ap.add_argument("--smear_bias_init", type=float, default=-2.0)
    ap.add_argument("--reset_boundary", type=int, default=1)
    ap.add_argument("--use_hydra_source", type=int, default=0)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--lexmix_every", type=int, default=0)
    ap.add_argument("--lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--lexmix_bias_init", type=float, default=-1.5)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--canon_d_gain", type=float, default=3.0)
    ap.add_argument("--use_q_canon", type=int, default=0)
    ap.add_argument("--use_sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--use_dualsurf", type=int, default=1)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_head_prior_bias", type=int, default=1)
    ap.add_argument("--prior_mode", type=str, default="args_lse0", choices=("jm_mean0", "args_lse0"))
    ap.add_argument("--prior_pseudocount", type=float, default=8.0)
    ap.add_argument("--prior_ta_alpha", type=float, default=0.95)
    ap.add_argument("--readout_mode", type=str, default="linear_mb", choices=("linear_mb", "tanh30"))
    ap.add_argument("--readout_softcap", type=float, default=30.0)
    ap.add_argument("--use_extra_dsir", type=int, default=1)
    ap.add_argument("--extra_min_prim_passes", type=float, default=0.0)
    ap.add_argument("--extra_start_frac", type=float, default=0.06)
    ap.add_argument("--extra_ramp_frac", type=float, default=0.04)
    ap.add_argument("--extra_max_p", type=float, default=0.36)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.78)
    ap.add_argument("--oos_tau_sweep", type=int, default=1)
    ap.add_argument("--use_id_inv_tau", type=int, default=1)
    ap.add_argument("--aux_fit_docs", type=int, default=48)
    # Constant-N_loc Progressive Schedule + Bit-Exact Stage-3 grad_accum=2 + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (pure fraction, zero split-fitted constants)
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
    ap.add_argument("--repo_norm_q", type=int, default=1)
    ap.add_argument("--meta_timeout_s", type=float, default=95.0)
    # CustomTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + system_bodies macros
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--use_system_macros", type=int, default=1)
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
    # SMEM CE + Regularization + Hyperball SWA + Wall-Clock Controller (`[A][15m]` defaults matched to `sr-30` control)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--swa_k", type=int, default=8)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=2.50)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--holdout_docs", type=int, default=48)
    ap.add_argument("--eval_curve", type=int, default=0)
    ap.add_argument("--curve_equal_step", type=int, default=0)
    ap.add_argument("--post_reserve_s", type=float, default=26.0)
    ap.add_argument("--target_train_wall", type=float, default=3475.0)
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
    train_dir: str | None = None,
) -> M.CustomTikTok:
    """Fits a lossless byte-level BPE tokenizer (`CustomTikTok`) strictly on `--data/train`."""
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
    if use_system_macros:
        counts_sys = collections.Counter()
        if src_dec.eot_id is not None:
            for idx in cand_idxs[:128]:
                slo_b, shi_b = int(src_offs[idx, 0]), int(src_offs[idx, 1])
                ends = np.flatnonzero(src_toks[slo_b:min(shi_b, slo_b + 16384)] == src_dec.eot_id)
                if len(ends):
                    pref, _, _ = src_dec.decode_body(src_toks, slo_b, slo_b + int(ends[0]))
                    if pref.startswith(M.SYSTEM_HEADER):
                        body = pref[len(M.SYSTEM_HEADER):]
                        if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                            counts_sys[body] += 1
        if train_dir:
            extra_root = os.path.join(train_dir, "extra")
            if os.path.isdir(extra_root):
                import gzip
                for ent in sorted(os.listdir(extra_root)):
                    gz_p = os.path.join(extra_root, ent, "sessions.jsonl.gz")
                    if not os.path.isfile(gz_p):
                        continue
                    try:
                        with gzip.open(gz_p, "rt", encoding="utf-8", errors="replace") as gf:
                            for l_i, line in enumerate(gf):
                                if l_i >= 16:
                                    break
                                obj = json.loads(line)
                                raw_t = obj.get("text")
                                if not isinstance(raw_t, str) or not raw_t:
                                    continue
                                s_ex, _, _ = DSIR.strip_bos_eos_framing(raw_t)
                                if s_ex.startswith(M.SYSTEM_HEADER):
                                    sb0 = len(M.SYSTEM_HEADER)
                                    eot_p = s_ex.find("<|eot_id|>", sb0, sb0 + 32780)
                                    if eot_p >= 0:
                                        body_ex = s_ex[sb0:eot_p]
                                        if 128 <= len(body_ex) <= 32768 and all(st not in body_ex for st in specials):
                                            counts_sys[body_ex] += 1
                    except Exception:
                        pass
        bodies = [body for body, n in counts_sys.most_common(8) if n >= 4]
    body_set = set(bodies)

    chunks = []
    for s in texts:
        sc = s
        if body_set and sc.startswith(M.SYSTEM_HEADER):
            sb0 = len(M.SYSTEM_HEADER)
            eot_p = sc.find("<|eot_id|>", sb0, sb0 + 32780)
            if eot_p >= 0 and sc[sb0:eot_p] in body_set:
                sc = sc[eot_p:]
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
        assert ctok.decode(ids) == s, "CustomTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CustomTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CustomTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)
    shm_dir = os.path.join(os.sep, "dev", "shm")
    for base in (tempfile.gettempdir(), shm_dir, fallback_parent):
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
            est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = [tmp_dir, int(n_use), float(cal_mb_s), None]
        except BaseException as exc:
            traceback.print_exc()
            meta = [None, 0, 0.0, repr(exc)]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"rank-0 retokenize_corpus_parallel setup failed: {meta[3]}")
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


def split_and_guard_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_aux_fit: int,
    k_val: int,
    seed: int,
    seq_len: int,
):
    """Selects strictly repo-disjoint and prompt-disjoint `aux_fit_docs`, `val_docs`, and `train_excl` from `/data/train`."""
    n = len(offs)
    k_aux_fit = max(0, int(k_aux_fit))
    k_val = max(0, int(k_val))
    k_tot = k_aux_fit + k_val
    if k_tot <= 0 or n < 8:
        return [], [], set()

    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)
    raw_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_tot, seed, seq_len)
    if not raw_hold:
        return [], [], set()

    rng_sp = np.random.default_rng((int(seed), 88881))
    shuf = list(raw_hold)
    rng_sp.shuffle(shuf)
    if k_val > 0 and k_aux_fit > 0 and len(shuf) < k_tot:
        n_val_eff = max(1, min(len(shuf) - 1, (len(shuf) * k_val) // max(1, k_tot))) if len(shuf) >= 2 else len(shuf)
    else:
        n_val_eff = min(len(shuf), k_val)
    val_docs = sorted(int(x) for x in shuf[:n_val_eff])
    val_repos = {repos[d] for d in val_docs if repos[d]}
    val_phs = {int(prompt_hashes[d]) for d in val_docs}
    fit_cands = [
        int(x) for x in shuf[n_val_eff:]
        if (not repos[int(x)] or repos[int(x)] not in val_repos)
        and (int(prompt_hashes[int(x)]) not in val_phs)
    ]
    fit_docs = sorted(fit_cands[:k_aux_fit])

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


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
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
        extra_pool=None,
        p_extra_box=None,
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
        self.extra_pool = extra_pool
        self.p_extra_box = p_extra_box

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
        pos = self.ep_step
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        rng_ex = np.random.default_rng((self.data_seed, 7919, self.lo))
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
                if pos >= self.n_ep_steps:
                    ep += 1
                    pos = 0
                    self._load_epoch(ep)
                base = pos * self.B + self.lo
                p_ex = (
                    float(self.p_extra_box[0])
                    if (self.p_extra_box is not None and self.extra_pool is not None and self.extra_pool.enabled)
                    else 0.0
                )
                for j in range(self.bl):
                    sampled_ex = (
                        self.extra_pool.sample_bin(T, rng_ex)
                        if (p_ex > 0.0 and float(rng_ex.random()) < p_ex)
                        else None
                    )
                    if sampled_ex is not None:
                        ids_1d, cats_1d, elig_1d = sampled_ex
                    else:
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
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

                item = (slot_idx, cu_len, mx)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                pos += 1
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
        slot_idx, cu_len, mx = item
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
    scan_w = max(16, 4 * max(1, int(max_windows)))
    for d in doc_ids:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 8:
            continue
        lim = min(L, T_w + max(0, scan_w - 1) * stride)
        c = cats_mmap[lo:lo + lim]
        if int(np.sum((c == 6) | (c == 7))) >= 4:
            kept.append(int(d))
    return kept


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
    taus=None,
    return_split_half: bool = False,
):
    """Evaluates unseen-repo `dev_bpb_tool_args` proxy at constant `fixed_N_loc` (zero `torch.compile` recompilations!)."""
    doc_list = list(doc_ids_eval)
    if not doc_list:
        z = [0.0 for _ in taus] if taus is not None else 0.0
        return (z, z, z) if return_split_half else z
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    # KNOWN_FAILURES.md #2: build flat window list sorted longest-first and shard by WINDOW across DDP ranks
    all_windows = []
    for d_pos, d in enumerate(doc_list):
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        has_eos = (hi > lo) and (int(toks[hi - 1]) == eos_id)
        hi_ne = hi - int(has_eos)
        L = hi_ne - lo
        if L < 4:
            continue
        pos = 0
        prev_end = 0
        w_cnt = 0
        scan_cnt = 0
        scan_cap = max(16, 4 * max(1, int(max_windows)))
        while pos < L and w_cnt < max_windows and scan_cnt < scan_cap:
            end = min(L, pos + T_w)
            w_len = end - pos
            sf = max(1, prev_end - pos)
            if sf < w_len:
                w_cats = cats_mmap[lo + pos:lo + end]
                arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                if len(arg_rel) > 0:
                    all_windows.append((w_len, d_pos, int(lo + pos), int(lo + end), arg_rel))
                    w_cnt += 1
            if end >= L:
                break
            prev_end = end
            pos += stride
            scan_cnt += 1
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    pad_np = np.empty(eval_len, dtype=np.int64)
    tau_list = [1.0] if taus is None else [float(t) for t in taus]
    n_taus = len(tau_list)
    n_docs = len(doc_list)
    doc_nlls = np.zeros((n_docs, n_taus), dtype=np.float64)
    doc_bytes = np.zeros(n_docs, dtype=np.float64)
    w_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_eval = (
        LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows).to(w_dt).contiguous()
        if mdl.head_surface_rows is not None
        else mdl.lm_head.weight.to(w_dt).contiguous()
    )
    W_eval_t = W_eval.t() if w_dt == torch.bfloat16 else None
    b_eval = mdl.head_prior_bias.to(device=device, dtype=torch.float32).contiguous() if mdl.head_prior_bias is not None else None
    use_tanh_eval = (str(mdl.c.get("readout_mode", "linear_mb")) == "tanh30")
    cap_eval = float(mdl.c.get("readout_softcap", 30.0))
    inv_cap_eval = 1.0 / cap_eval
    lscale_eval = float(mdl.logit_scale.item())

    for w_len, d_pos, a_lo, a_hi, arg_rel in local_windows:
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
        if W_eval_t is not None and h_arg.dtype == torch.bfloat16:
            logits_arg = torch.mm(h_arg, W_eval_t, out_dtype=torch.float32)
        else:
            logits_arg = F.linear(h_arg.float(), W_eval.float())
        if use_tanh_eval:
            logits_arg = cap_eval * torch.tanh(logits_arg * inv_cap_eval)
        if b_eval is not None:
            logits_arg = logits_arg + b_eval
        if abs(lscale_eval - 1.0) > 1e-6:
            logits_arg = logits_arg * lscale_eval
        for t_i, tau_v in enumerate(tau_list):
            sc_logits = logits_arg if abs(tau_v - 1.0) < 1e-6 else (logits_arg * (1.0 / tau_v))
            doc_nlls[d_pos, t_i] += float(F.cross_entropy(sc_logits, tgt_t, reduction="sum").item())
        doc_bytes[d_pos] += float(int(pb_lens[tgt_np].sum()))

    pack_t = torch.zeros((n_docs, n_taus + 1), dtype=torch.float64, device=device)
    pack_t[:, :n_taus] = torch.from_numpy(doc_nlls).to(device=device)
    pack_t[:, n_taus] = torch.from_numpy(doc_bytes).to(device=device)
    if use_ddp and world > 1:
        dist.all_reduce(pack_t, op=dist.ReduceOp.SUM)
    pack_np = pack_t.cpu().numpy()
    doc_nlls = pack_np[:, :n_taus]
    doc_bytes = pack_np[:, n_taus]
    ln2 = math.log(2.0)

    def _to_bpb(nll_2d: np.ndarray, b_1d: np.ndarray):
        b_tot = float(b_1d.sum())
        arr = [float(nll_2d[:, i].sum()) / (b_tot * ln2) if b_tot > 0.0 else 99.0 for i in range(n_taus)]
        return arr if taus is not None else arr[0]

    full_res = _to_bpb(doc_nlls, doc_bytes)
    if not return_split_half:
        return full_res
    if n_docs >= 2 and float(doc_bytes[0::2].sum()) > 0.0 and float(doc_bytes[1::2].sum()) > 0.0:
        even_res = _to_bpb(doc_nlls[0::2], doc_bytes[0::2])
        odd_res = _to_bpb(doc_nlls[1::2], doc_bytes[1::2])
    else:
        even_res = full_res
        odd_res = full_res
    return full_res, even_res, odd_res


@torch.no_grad()
def fit_and_select_post_id_inv_tau(
    mdl: M.Inkling2Mini,
    ctok: M.CustomTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    fit_docs,
    val_docs,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    base_tau: float = 1.0,
    pseudo_ms=(24.0, 48.0, 96.0, 192.0),
    n_newton: int = 6,
    max_windows: int = 2,
    smoke_small: bool = False,
):
    """Distributed 6-step exact-Newton Empirical-Bayes `id_inv_tau[ids[t]]` (`post_logit`) solver on repo-disjoint
    `/data/train` `fit_docs` at constant `fixed_N_loc` (zero `torch.compile` recompilations!), gated by split-half
    (`full >= 2e-4`, `even >= 1e-4`, `odd >= 1e-4`) improvement on separate unseen-repo `val_docs`.
    """
    t0 = time.perf_counter()
    fit_list = list(fit_docs)
    val_list = list(val_docs)
    if not fit_list or not val_list:
        return None, {"accepted": False, "reason": "empty_docs", "fit_s": 0.0}

    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    V = int(mdl.c["vocab"])
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)

    w_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_eval = (
        LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows).to(w_dt).contiguous()
        if mdl.head_surface_rows is not None
        else mdl.lm_head.weight.to(w_dt).contiguous()
    )
    use_fp32_mm = (device.type == "cuda")
    W_bf16_t = W_eval.t() if use_fp32_mm else None
    W_fp32_t = None if use_fp32_mm else W_eval.float().t()
    b_eval = mdl.head_prior_bias.to(device=device, dtype=torch.float32).contiguous() if mdl.head_prior_bias is not None else None
    use_tanh_eval = (str(mdl.c.get("readout_mode", "linear_mb")) == "tanh30")
    cap_eval = float(mdl.c.get("readout_softcap", 30.0))
    inv_cap_eval = 1.0 / cap_eval
    lscale_eval = float(mdl.logit_scale.item())

    def _build_wins(d_list):
        wins = []
        scan_cap = max(16, 4 * max(1, int(max_windows)))
        for d_pos, d in enumerate(d_list):
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            has_eos = (hi > lo) and (int(toks[hi - 1]) == eos_id)
            hi_ne = hi - int(has_eos)
            L = hi_ne - lo
            if L < 4:
                continue
            pos, prev_end, w_cnt, scan_cnt = 0, 0, 0, 0
            while pos < L and w_cnt < max_windows and scan_cnt < scan_cap:
                end = min(L, pos + T_w)
                w_len = end - pos
                sf = max(1, prev_end - pos)
                if sf < w_len:
                    w_cats = cats_mmap[lo + pos:lo + end]
                    arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                    if len(arg_rel) > 0:
                        wins.append((w_len, d_pos, int(lo + pos), int(lo + end), arg_rel))
                        w_cnt += 1
                if end >= L:
                    break
                prev_end = end
                pos += stride
                scan_cnt += 1
        wins.sort(key=lambda x: -x[0])
        return wins

    def _base_logits(hq_chunk: torch.Tensor) -> torch.Tensor:
        if use_fp32_mm:
            lg = torch.mm(hq_chunk.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
        else:
            lg = hq_chunk.float() @ W_fp32_t
        if use_tanh_eval:
            lg = cap_eval * torch.tanh(lg * inv_cap_eval)
        if b_eval is not None:
            lg = lg + b_eval
        if abs(lscale_eval - 1.0) > 1e-6:
            lg = lg * lscale_eval
        return lg

    pad_np = np.empty(eval_len, dtype=np.int64)
    fit_wins = _build_wins(fit_list)
    my_fit_wins = fit_wins[rank::world]
    max_rows_loc = 4096 if smoke_small else 49152
    hq_parts, in_parts, tgt_parts = [], [], []
    m_loc = 0
    hq_dt = torch.bfloat16 if use_fp32_mm else torch.float32
    for w_len, _dp, a_lo, a_hi, arg_rel in my_fit_wins:
        if m_loc >= max_rows_loc:
            break
        rem = max_rows_loc - m_loc
        if len(arg_rel) > rem:
            arg_rel = arg_rel[:rem]
        pad_np.fill(bos_id)
        pad_np[:w_len] = toks[a_lo:a_hi]
        _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
        ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
        h = mdl.hidden(ids_1d, cu, mx)
        q_ix = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
        hq_parts.append(h.index_select(0, q_ix).to(hq_dt).contiguous())
        in_parts.append(ids_1d.index_select(0, q_ix))
        tgt_parts.append(ids_1d.index_select(0, q_ix + 1))
        m_loc += int(len(arg_rel))

    cnt_t = torch.tensor([float(m_loc)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
    m_tot = int(round(float(cnt_t.item())))
    min_req = 4 if smoke_small else 64
    if m_tot < min_req:
        return None, {
            "accepted": False,
            "reason": "too_few_fit_tokens",
            "fit_tokens": m_tot,
            "fit_s": round(time.perf_counter() - t0, 2),
        }

    if m_loc > 0:
        hq_loc = torch.cat(hq_parts, dim=0) if len(hq_parts) > 1 else hq_parts[0]
        in_loc = torch.cat(in_parts, dim=0) if len(in_parts) > 1 else in_parts[0]
        tgt_loc = torch.cat(tgt_parts, dim=0) if len(tgt_parts) > 1 else tgt_parts[0]
    else:
        hq_loc = in_loc = tgt_loc = None
    del hq_parts, in_parts, tgt_parts

    g0 = 1.0 / max(1e-4, float(base_tau))
    s_lo = 0.72 * g0
    s_hi = 1.38 * g0
    K = len(pseudo_ms)
    lams = torch.tensor([float(m) for m in pseudo_ms], dtype=torch.float64, device=device).unsqueeze(1)
    s_mat = torch.full((K, V), g0, dtype=torch.float64, device=device)
    gh_pack = torch.zeros((2, K, V), dtype=torch.float64, device=device)

    for _ in range(max(1, int(n_newton))):
        gh_pack.zero_()
        if m_loc > 0:
            for c0 in range(0, m_loc, 2048):
                c1 = min(m_loc, c0 + 2048)
                logits = _base_logits(hq_loc[c0:c1])
                ic = in_loc[c0:c1]
                tc = tgt_loc[c0:c1]
                z0 = logits - logits.max(dim=-1, keepdim=True).values
                z0_tgt = z0.gather(1, tc[:, None])[:, 0]
                for k_i in range(K):
                    sc = s_mat[k_i].index_select(0, ic).float()
                    w = torch.exp(z0 * sc.unsqueeze(-1))
                    Z_sum = w.sum(dim=-1)
                    wz = w * z0
                    mu0 = wz.sum(dim=-1) / Z_sum
                    e2 = (wz * z0).sum(dim=-1) / Z_sum
                    var = (e2 - mu0.square()).clamp_min(0.0)
                    gh_pack[0, k_i].scatter_add_(0, ic, (mu0 - z0_tgt).to(torch.float64))
                    gh_pack[1, k_i].scatter_add_(0, ic, var.to(torch.float64))
        if use_ddp and world > 1:
            dist.all_reduce(gh_pack, op=dist.ReduceOp.SUM)
        step_mat = (gh_pack[0] + lams * (s_mat - g0)) / (gh_pack[1] + lams).clamp_min(1e-6)
        s_mat = (s_mat - step_mat.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)

    del hq_loc, in_loc, tgt_loc, gh_pack

    cand_s = torch.cat(
        [torch.full((1, V), g0, dtype=torch.float32, device=device), s_mat.float()],
        dim=0,
    )
    n_cands = K + 1
    n_val = len(val_list)
    doc_cand_nll = np.zeros((n_val, n_cands), dtype=np.float64)
    doc_bytes = np.zeros(n_val, dtype=np.float64)
    val_wins = _build_wins(val_list)
    my_val_wins = val_wins[rank::world]

    for w_len, d_pos, a_lo, a_hi, arg_rel in my_val_wins:
        pad_np.fill(bos_id)
        pad_np[:w_len] = toks[a_lo:a_hi]
        _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
        ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
        h = mdl.hidden(ids_1d, cu, mx)
        q_ix = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
        in_tok = ids_1d.index_select(0, q_ix)
        tgt_np = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
        tgt_tok = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
        w_bytes = int(pb_lens[tgt_np].sum())
        c_acc = torch.zeros(n_cands, dtype=torch.float64, device=device)
        for c0 in range(0, len(q_ix), 512):
            c1 = min(len(q_ix), c0 + 512)
            logits = _base_logits(h.index_select(0, q_ix[c0:c1]))
            ic = in_tok[c0:c1]
            tc = tgt_tok[c0:c1]
            tgt_logit = logits.gather(1, tc[:, None])[:, 0]
            for ci in range(n_cands):
                sc = cand_s[ci].index_select(0, ic)
                lse_ci = torch.logsumexp(logits * sc.unsqueeze(-1), dim=-1)
                c_acc[ci] += (lse_ci - tgt_logit * sc).to(torch.float64).sum()
        doc_cand_nll[d_pos] += c_acc.cpu().numpy()
        doc_bytes[d_pos] += float(w_bytes)

    val_pack = torch.zeros((n_val, n_cands + 1), dtype=torch.float64, device=device)
    val_pack[:, :n_cands] = torch.from_numpy(doc_cand_nll).to(device=device)
    val_pack[:, n_cands] = torch.from_numpy(doc_bytes).to(device=device)
    if use_ddp and world > 1:
        dist.all_reduce(val_pack, op=dist.ReduceOp.SUM)
    vp_np = val_pack.cpu().numpy()
    doc_cand_nll = vp_np[:, :n_cands]
    doc_bytes = vp_np[:, n_cands]

    ln2 = math.log(2.0)
    tot_b = float(doc_bytes.sum())
    ev_b = float(doc_bytes[0::2].sum())
    od_b = float(doc_bytes[1::2].sum())
    if tot_b <= 0.0:
        return None, {
            "accepted": False,
            "reason": "zero_val_bytes",
            "fit_tokens": m_tot,
            "fit_s": round(time.perf_counter() - t0, 2),
        }

    full_bpb = (doc_cand_nll.sum(axis=0) / ln2) / tot_b
    best_ci = int(np.argmin(full_bpb[1:])) + 1
    g_full = float(full_bpb[0] - full_bpb[best_ci])
    if len(doc_bytes) >= 4 and ev_b > 0.0 and od_b > 0.0:
        even_bpb = (doc_cand_nll[0::2].sum(axis=0) / ln2) / ev_b
        odd_bpb = (doc_cand_nll[1::2].sum(axis=0) / ln2) / od_b
        g_even = float(even_bpb[0] - even_bpb[best_ci])
        g_odd = float(odd_bpb[0] - odd_bpb[best_ci])
        accepted = bool(g_full >= 2e-4 and g_even >= 1e-4 and g_odd >= 1e-4)
    else:
        g_even = g_full
        g_odd = g_full
        accepted = False

    s_best = cand_s[best_ci].detach().clone()
    info = {
        "accepted": accepted,
        "best_pseudo_m": float(pseudo_ms[best_ci - 1]),
        "base_tau": round(float(base_tau), 4),
        "base_val_bpb": round(float(full_bpb[0]), 6),
        "best_val_bpb": round(float(full_bpb[best_ci]), 6),
        "gain_full_bpb": round(g_full, 6),
        "gain_even_bpb": round(g_even, 6),
        "gain_odd_bpb": round(g_odd, 6),
        "cand_bpbs": [round(float(x), 6) for x in full_bpb.tolist()],
        "s_min": round(float(s_best.min().item()), 4),
        "s_max": round(float(s_best.max().item()), 4),
        "fit_tokens": m_tot,
        "fit_docs": len(fit_list),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    return (s_best if accepted else None), info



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
    if os.path.isfile(os.path.join(args.data, "tokens.bin")):
        train_dir = args.data
        data_root = os.path.dirname(os.path.abspath(args.data))
    else:
        train_dir = os.path.join(args.data, "train")
        data_root = args.data
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(data_root, "tokenizer", "tokenizer.json"),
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
            ctok = fit_custom_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
                use_system_macros=bool(args.use_system_macros),
                train_dir=train_dir,
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0

            t_retok0 = time.perf_counter()
            tagger = ToolArgsTokenTagger(ctok)
            n_total = len(src_offs)
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
            n_workers = min(64, max(1, n_cpu - 2))

            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_workers = min(4, n_workers)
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

            if bool(args.use_extra_dsir):
                extra_plan = DSIR.probe_extra_dsir_plan(
                    train_dir, src_toks, src_offs, src_dec, doc_indices=doc_indices, seed=args.seed
                )
            else:
                extra_plan = {"enabled": False, "reason": "disabled_by_flag", "probe_s": 0.0, "admitted": []}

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
                "extra_plan": extra_plan,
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
        full_attn_offset=int(args.full_attn_offset),
        d_rel=d_rel,
        rel_extent=int(args.rel_extent),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_num_passes=int(args.loop_passes),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        split_checkpoint_loop=bool(args.split_checkpoint_loop),
        ckpt_start=int(args.ckpt_start),
        ckpt_end=int(args.ckpt_end),
        emb_drop=float(args.emb_drop),
        use_smear=bool(args.use_smear),
        smear_cap=float(args.smear_cap),
        smear_bias_init=float(args.smear_bias_init),
        reset_boundary=bool(args.reset_boundary),
        use_hydra_source=bool(args.use_hydra_source),
        use_boundary_msar=bool(args.use_boundary_msar),
        use_lexmix_v=bool(args.use_lexmix_v),
        lexmix_every=int(args.lexmix_every),
        lexmix_gate_dim=int(args.lexmix_gate_dim),
        lexmix_bias_init=float(args.lexmix_bias_init),
        use_canon_d=bool(args.use_canon_d),
        canon_d_gain=float(args.canon_d_gain),
        use_q_canon=bool(args.use_q_canon),
        use_sublayer_scale=bool(args.use_sublayer_scale),
        attn_scale_init=float(args.attn_scale_init),
        mlp_scale_init=float(args.mlp_scale_init),
        use_head_prior_bias=bool(args.use_head_prior_bias),
        indep_head=bool(args.indep_head),
        readout_mode=str(args.readout_mode),
        readout_softcap=float(args.readout_softcap),
        use_id_inv_tau=bool(args.use_id_inv_tau),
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
    CK.select_verified_dense_ce(bool(args.smem_ce), V_pf, int(args.hidden), device)
    bos_pf, eos_pf = V_pf - 12, V_pf - 11
    pf_cfg = _build_inkling_cfg(args, V_pf, bos_pf, eos_pf, T_final)
    pf_model = M.Inkling2Mini(pf_cfg).to(device)
    if bool(args.use_dualsurf):
        srows_pf = torch.arange(V_pf, device=device, dtype=torch.long).unsqueeze(1).expand(V_pf, 3).contiguous()
        pf_model.set_surface_rows(srows_pf)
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
    ce_ws_pf = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_pf, vocab=V_pf, hidden=int(args.hidden), device=device, world=1,
        alloc_wgrad=True, surf_rows=pf_model.head_surface_rows,
    )
    W_pf = (
        LEX.compose_vocab(pf_model.lm_head.weight.detach(), pf_model.head_surface_rows).to(torch.bfloat16)
        if pf_model.head_surface_rows is not None
        else pf_model.lm_head.weight.detach().to(torch.bfloat16)
    ).requires_grad_(True)

    pf_sc_mode = (
        (2 if pf_model.head_prior_bias is not None else 1)
        if str(args.readout_mode) == "tanh30"
        else (3 if pf_model.head_prior_bias is not None else 0)
    )
    h_pf = pf_model.hidden(ids_pf.reshape(-1), cu_pf, mx_pf)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, W_pf, tgt_pf, w_pf, am_pf, w_sum_pf, None, 1.0, ce_ws_pf, None, None, None,
        None, 0.0, True, 1.0, False, True, pf_model.head_prior_bias, pf_sc_mode,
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
            f"[preflight] peak N_loc={N_loc} (B_loc={B_loc}xT={T_final}, ckpt=({args.ckpt_start},{args.ckpt_end}), loop_ckpt={int(bool(args.checkpoint_loop))}) "
            f"fwd+bwd OK in {dt:.2f}s | peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB",
            flush=True,
        )
    return peak_gb, res_gb


def _run_main():
    t_wall0 = _T0_PROCESS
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
        extra_plan = ready_info.get("extra_plan") or {"enabled": False, "reason": "none", "probe_s": 0.0, "admitted": []}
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

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        # 2. Peak-shape GPU preflight + Inductor/Triton kernel pre-compilation outside `clock`
        if device.type == "cuda" and args.preflight and not smoke_mode:
            def _sync_pf_attempt():
                loc_oom = 0
                loc_peak = 0.0
                try:
                    loc_peak, _ = run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                except torch.cuda.OutOfMemoryError:
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                    loc_oom = 1
                if use_ddp:
                    oom_t = torch.tensor([float(loc_oom), float(loc_peak)], device=device, dtype=torch.float32)
                    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                    loc_oom = int(oom_t[0].item() > 0.5)
                    loc_peak = float(oom_t[1].item())
                return loc_oom, loc_peak

            try:
                pf_oom, pf_peak = _sync_pf_attempt()
                if (pf_oom or pf_peak > 68.0) and int(args.ckpt_end) <= int(args.ckpt_start) and not bool(args.checkpoint_loop):
                    args.ckpt_start = int(args.layers) // 4
                    args.ckpt_end = int(args.layers) - (int(args.layers) // 4)
                    if rank == 0:
                        print(
                            f"[preflight] peak={pf_peak:.2f}GiB oom={pf_oom}; auto-enabling split-ckpt [{args.ckpt_start},{args.ckpt_end})",
                            flush=True,
                        )
                    pf_oom, pf_peak = _sync_pf_attempt()
                if pf_oom and not bool(args.checkpoint_loop):
                    args.checkpoint_loop = 1
                    if rank == 0:
                        print("[preflight] split-ckpt still OOM; auto-enabling full checkpoint_loop=1", flush=True)
                    pf_oom, pf_peak = _sync_pf_attempt()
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
                    pf_oom, pf_peak = _sync_pf_attempt()
                    if pf_oom:
                        raise RuntimeError(f"Eager GPU preflight OOM at N_loc={max_local_toks}")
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
                k_fit = int(args.aux_fit_docs) if (bool(args.use_id_inv_tau) and int(args.aux_fit_docs) > 0) else 0
                if smoke_mode:
                    if k_hold > 0:
                        k_hold = min(10, max(4, len(offs) // 12))
                    if k_fit > 0:
                        k_fit = min(10, max(4, len(offs) // 12))
                aux_fit_docs, val_doc_ids, train_excl = split_and_guard_holdout_docs(
                    offs, meta, prompt_hashes, k_fit, k_hold, args.seed, args.seq_len
                )
                holdout_docs = sorted(train_excl)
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
                if meta is not None:
                    res_meta_arr, repos_meta_arr, _ = meta
                    holdout_repos = sorted({r for d_i, r in enumerate(repos_meta_arr) if r and d_i in holdout_set})
                    train_res1_repos = sorted(
                        {r for d_i, r in enumerate(repos_meta_arr) if r and (d_i not in holdout_set) and int(res_meta_arr[d_i]) == 1}
                    )
                    train_all_repos = sorted({r for d_i, r in enumerate(repos_meta_arr) if r and (d_i not in holdout_set)})
                else:
                    holdout_repos, train_res1_repos, train_all_repos = [], [], []
                plan_pkg = (
                    shard_of, n_prompts, eff_shards,
                    holdout_docs, val_doc_ids, aux_fit_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err,
                    holdout_repos, train_res1_repos, train_all_repos,
                )
            except BaseException as exc:
                traceback.print_exc()
                n_d = len(offs)
                shard_of = np.zeros(n_d, dtype=np.int32)
                holdout_docs = []
                val_doc_ids = []
                aux_fit_docs = []
                p_inc = np.ones(n_d, dtype=np.float32)
                repo_ids = np.zeros(n_d, dtype=np.int32)
                plan_pkg = (
                    shard_of, 1, 1,
                    holdout_docs, val_doc_ids, aux_fit_docs, p_inc, repo_ids,
                    {"fallback": True}, 0.0, f"plan_fallback:{exc!r}",
                    [], [], [],
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, n_prompts, eff_shards,
            holdout_docs, val_doc_ids, aux_fit_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err,
            holdout_repos, train_res1_repos, train_all_repos,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        # 3b. Collective-free ExtraDSIRPool (disables cleanly in 0.000s if /data/train/extra/ is absent; thread started lazily if active)
        p_extra_box = [0.0]
        doc_lens_arr = (offs[:, 1] - offs[:, 0]).astype(np.float64) if len(offs) > 0 else np.zeros(0, dtype=np.float64)
        primary_eff_toks = float(max(1.0, float((p_inc.astype(np.float64) * doc_lens_arr).sum())))
        if bool(args.use_extra_dsir) and extra_plan.get("enabled", False):
            extra_pool = DSIR.ExtraDSIRPool(
                extra_plan, ctok, tagger, T_final, rank, world, args.seed,
                boot_docs=(4 if smoke_mode else 64),
                reservoir_docs=(16 if smoke_mode else 560),
                max_bins=(64 if smoke_mode else 1536),
                orphan_damp=bool(args.orphan_damp),
                orphan_prefix=int(args.orphan_prefix),
            )
            extra_pool.update_repo_sets(holdout_repos, train_res1_repos, train_all_repos)
        else:
            extra_pool = None

        # 3c. Non-holdout `<tool_args>` prior bias `log_ta` (`jm_mean0` or `args_lse0`, strictly non-holdout, sharded across DDP)
        V_vocab = int(ctok.vocab_size)
        log_ta = None
        if bool(args.use_head_prior_bias):
            cnt_all_np = np.zeros(V_vocab, dtype=np.int64)
            cnt_ta_np = np.zeros(V_vocab, dtype=np.int64)
            is_lse0 = (str(args.prior_mode) == "args_lse0")
            try:
                non_hold_docs = [d_i for d_i in range(len(offs)) if d_i not in holdout_set]
                tok_acc = []
                cat_acc = []
                acc_len = 0
                for d_i in non_hold_docs[rank::world]:
                    lo_d, hi_d = int(offs[d_i, 0]), int(offs[d_i, 1])
                    if is_lse0:
                        lo_d = lo_d + 1
                    if hi_d <= lo_d:
                        continue
                    tok_acc.append(toks[lo_d:hi_d])
                    cat_acc.append(cats_mmap[lo_d:hi_d])
                    acc_len += (hi_d - lo_d)
                    if acc_len >= (4 << 20):
                        t_ch = np.concatenate(tok_acc)
                        c_ch = np.concatenate(cat_acc)
                        if not is_lse0:
                            cnt_all_np += np.bincount(t_ch, minlength=V_vocab)[:V_vocab]
                        ta_ch = t_ch[(c_ch == 6) | (c_ch == 7)]
                        if len(ta_ch):
                            cnt_ta_np += np.bincount(ta_ch, minlength=V_vocab)[:V_vocab]
                        tok_acc.clear()
                        cat_acc.clear()
                        acc_len = 0
                if tok_acc:
                    t_ch = np.concatenate(tok_acc)
                    c_ch = np.concatenate(cat_acc)
                    if not is_lse0:
                        cnt_all_np += np.bincount(t_ch, minlength=V_vocab)[:V_vocab]
                    ta_ch = t_ch[(c_ch == 6) | (c_ch == 7)]
                    if len(ta_ch):
                        cnt_ta_np += np.bincount(ta_ch, minlength=V_vocab)[:V_vocab]
            except Exception:
                traceback.print_exc()
            if is_lse0:
                if 0 <= int(ctok.bos_id) < V_vocab:
                    cnt_ta_np[int(ctok.bos_id)] = 0
                if 0 <= int(ctok.eos_id) < V_vocab:
                    cnt_ta_np[int(ctok.eos_id)] = 0
            counts_prior_t = torch.zeros((2, V_vocab), dtype=torch.float64, device=device)
            counts_prior_t[0].copy_(torch.from_numpy(cnt_all_np).to(dtype=torch.float64))
            counts_prior_t[1].copy_(torch.from_numpy(cnt_ta_np).to(dtype=torch.float64))
            if use_ddp and world > 1:
                dist.all_reduce(counts_prior_t, op=dist.ReduceOp.SUM)
            if is_lse0:
                mpt = max(0.5, float(args.prior_pseudocount))
                tot_ta_p = float(counts_prior_t[1].sum().item())
                p_ta_only = (counts_prior_t[1] + mpt) / max(1.0, tot_ta_p + mpt * float(V_vocab))
                log_p = torch.log(p_ta_only.clamp(min=1e-15))
                log_ta = (log_p - torch.logsumexp(log_p, dim=0)).to(torch.float32)
            else:
                tot_all_p = float(counts_prior_t[0].sum().item())
                tot_ta_p = float(counts_prior_t[1].sum().item())
                p_all_v = (counts_prior_t[0] + 1.0) / max(1.0, tot_all_p + float(V_vocab))
                if tot_ta_p > 0.0:
                    p_ta_v = (counts_prior_t[1] + 1.0) / (tot_ta_p + float(V_vocab))
                    a_ta = float(args.prior_ta_alpha)
                    p_mix_v = a_ta * p_ta_v + (1.0 - a_ta) * p_all_v
                else:
                    p_mix_v = p_all_v
                p_smooth_v = 0.98 * p_mix_v + 0.02 * (1.0 / float(V_vocab))
                log_ta = torch.log(p_smooth_v.clamp(min=1e-12)).to(torch.float32)
                log_ta = log_ta - log_ta.mean()

        # 4. Build logical attention-area cost model (`5:1` sliding-1024 : full-32K) + StageLoader cache
        mcfg = _build_inkling_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
        logical_windows = []
        sw = int(mcfg["sliding_window_size"])
        full_off = int(mcfg.get("full_attn_offset", 3)) % 6
        ls_i, le_i, n_lp = int(mcfg["loop_start"]), int(mcfg["loop_end"]), int(mcfg["loop_num_passes"])
        for l_i in range(ls_i):
            logical_windows.append(-1 if (l_i % 6 == full_off) else sw)
        for _ in range(n_lp):
            for l_i in range(ls_i, le_i):
                logical_windows.append(-1 if (l_i % 6 == full_off) else sw)
        for l_i in range(le_i, int(mcfg["layers"])):
            logical_windows.append(-1 if (l_i % 6 == full_off) else sw)
        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
            )

        epoch_cache = {}
        seen_T_pack = set()
        for T_s, _, _, _ in stages:
            if T_s not in seen_T_pack:
                seen_T_pack.add(T_s)
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 5. 10-Category LUTs (`0..8` + `9:args_copy_orphan` in continuation windows) + Transducer Conjugate Tables
        orphan_w = float(args.orphan_scale) if bool(args.orphan_damp) else 1.0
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
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed, indep_head=bool(args.indep_head))
        if log_ta is not None and model.head_prior_bias is not None:
            model.head_prior_bias.copy_(log_ta)
        if bool(args.use_dualsurf):
            specials_ds = (
                set(int(v) for v in ctok.special_tokens.values())
                | set(int(v) for v in ctok.system_bodies.values())
                | {int(ctok.bos_id), int(ctok.eos_id)}
            )
            srows = LEX.surface_rows(ctok.pb, getattr(ctok, "canonical", None), specials=specials_ds).to(device=device)
            LEX.zero_non_owner_(model.embed.weight.data, srows)
            LEX.zero_non_owner_(model.lm_head.weight.data, srows)
            model.set_surface_rows(srows)
        smem_ok = CK.select_verified_dense_ce(bool(args.smem_ce), ctok.vocab_size, int(args.hidden), device)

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
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=world,
            surf_rows=model.head_surface_rows,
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
                cat_idx_m = cat_m.long().clamp(0, 9)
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

                ce_sc_mode = (
                    (2 if model.head_prior_bias is not None else 1)
                    if str(args.readout_mode) == "tanh30"
                    else (3 if model.head_prior_bias is not None else 0)
                )
                loss_main_m = CK.FusedDenseBF16CE.apply(
                    h_m, opt.head_act, tgt_m, w_tot_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0 * inv_micro,
                    ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt_m, beta_conj_cur, True,
                    inv_micro, (m_i > 0), (m_i == n_micro - 1),
                    model.head_prior_bias, ce_sc_mode,
                )
                loss_main_sum = loss_main_sum + loss_main_m.detach()
                anll_sum = anll_sum + args_stats_out[0]
                acnt_sum = acnt_sum + args_stats_out[1]

                total_loss_m = loss_main_m
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_w_det = model.embed.weight.detach()
                    srows_emb = model.surface_rows
                    if lam2_cur > 0.0 and idx2_m is not None and idx2_m.numel() > 0:
                        m2 = idx2_m.numel()
                        h2_in = h_m.index_select(0, idx2_m)
                        t1_2 = tgt_m.index_select(0, idx2_m)
                        e1_2 = (
                            LEX.embed(t1_2, emb_w_det, srows_emb).to(h_m.dtype)
                            if srows_emb is not None
                            else emb_w_det.to(h_m.dtype).index_select(0, t1_2)
                        )
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_m.index_select(0, idx2_m + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel_m, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                            None, 0.0, False, inv_micro, False, False,
                            model.head_prior_bias, ce_sc_mode,
                        )
                        total_loss_m = total_loss_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3_m is not None and idx3_m.numel() > 0:
                        m3 = idx3_m.numel()
                        h3_in = h_m.index_select(0, idx3_m)
                        t1_3 = tgt_m.index_select(0, idx3_m)
                        t2_3 = tgt_m.index_select(0, idx3_m + 1)
                        if srows_emb is not None:
                            e1_3 = LEX.embed(t1_3, emb_w_det, srows_emb).to(h_m.dtype)
                            e2_3 = LEX.embed(t2_3, emb_w_det, srows_emb).to(h_m.dtype)
                        else:
                            emb_det = emb_w_det.to(h_m.dtype)
                            e1_3 = emb_det.index_select(0, t1_3)
                            e2_3 = emb_det.index_select(0, t2_3)
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_m.index_select(0, idx3_m + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel_m, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0 * inv_micro, mtp_ws, None, None, None,
                            None, 0.0, False, inv_micro, False, False,
                            model.head_prior_bias, ce_sc_mode,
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
            start_ep=0, start_frac=0.0, extra_pool=extra_pool, p_extra_box=p_extra_box,
        )
        first_micro_batches = [loader.next(device) for _ in range(cur_grad_accum)]

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        # 7. Initialize wall-clock budget controller (broadcast rank-0 `raw_budget_s` + `wall_so_far` across DDP)
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([raw_budget_s, wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        raw_budget_s = float(tw_t[0].item())
        wall_so_far = float(tw_t[1].item())
        reserve_s = 0.0 if smoke_mode else float(args.post_reserve_s)
        if args.target_train_wall > 0.0:
            m_budget_s = min(
                max(20.0, raw_budget_s - reserve_s),
                max(20.0, float(args.target_train_wall) - wall_so_far - reserve_s),
            )
        else:
            m_budget_s = max(20.0, raw_budget_s - reserve_s)

        if extra_pool is not None and extra_pool.enabled:
            if args.max_steps > 0:
                est_budget_toks = float(args.max_steps * B_final * T_final)
                if smoke_mode:
                    est_budget_toks = max(est_budget_toks, primary_eff_toks * 3.5)
            else:
                est_tok_per_s = 475_000.0 / float(max(1, int(args.loop_passes)))
                est_budget_toks = m_budget_s * est_tok_per_s
            extra_sched = DSIR.compute_extra_schedule(
                primary_eff_toks, est_budget_toks,
                max_p_extra=float(args.extra_max_p),
                min_prim_passes=float(args.extra_min_prim_passes),
                start_frac=(0.0 if smoke_mode else float(args.extra_start_frac)),
                ramp_frac=(0.0 if smoke_mode else float(args.extra_ramp_frac)),
                anneal_start=float(args.extra_anneal_start),
                anneal_end=float(args.extra_anneal_end),
            )
            if not extra_sched.get("active", False):
                extra_pool.stop()
                extra_pool.tok_bins = None
                extra_pool.cat_bins = None
                extra_pool.elig_bins = None
                p_extra_box[0] = 0.0
            else:
                extra_pool.start()
                p_extra_box[0] = DSIR.eval_p_extra(extra_sched, 0.0)
        else:
            extra_sched = {
                "active": False,
                "p_plateau": 0.0,
                "start_frac": float(args.extra_start_frac),
                "ramp_frac": float(args.extra_ramp_frac),
                "anneal_start": float(args.extra_anneal_start),
                "anneal_end": float(args.extra_anneal_end),
            }
            p_extra_box[0] = 0.0

        if rank == 0:
            p_counts = model.param_counts()
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s (tok_fit={t_tok_fit:.1f}s,retok={retok_stats['retok_s']:.1f}s,"
                f"workers={retok_stats['workers']},sys_macros={retok_stats['n_system_macros']}) "
                f"Inkling2Mini L={args.layers}x{args.loop_passes}p D={args.hidden} I={args.mlp_dim} H={args.heads}/{args.kv_heads}x{args.head_dim} "
                f"params={p_counts['total_params']/1e6:.2f}M(non_emb={p_counts['non_embed_params']/1e6:.2f}M,"
                f"logical={p_counts['logical_non_embed_activations']/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"subscale={int(bool(args.use_sublayer_scale))} smear={int(bool(args.use_smear))} dualsurf={int(bool(args.use_dualsurf))} "
                f"msar={int(bool(args.use_boundary_msar))} canond={int(bool(args.use_canon_d))} hydra={int(bool(args.use_hydra_source))} "
                f"lexmix={int(bool(args.use_lexmix_v))} qcanon={int(bool(args.use_q_canon))} rst_b={int(bool(args.reset_boundary))} "
                f"prior={args.prior_mode}({int(bool(args.use_head_prior_bias))}) readout={args.readout_mode} head_eq={args.head_row_eq:.2f} "
                f"wsd={args.wsd_decay:.2f} extra_p0={extra_sched.get('p_plateau', 0.0):.3f} "
                f"repo_norm_q={int(bool(args.repo_norm_q))} pema=({args.pema_enable},g={args.pema_gamma}) "
                f"swa_k={args.swa_k} train_budget={m_budget_s:.1f}s smem_ce={smem_ok} stages={stages}",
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
            )[: (4 if smoke_mode else 24)]
            if val_doc_ids else []
        )
        if not val_curve_docs and val_doc_ids:
            val_curve_docs = list(val_doc_ids[: min(8, len(val_doc_ids))])
        aux_fit_eval_docs = (
            _filter_docs_with_args(
                aux_fit_docs, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=1 if smoke_mode else 2
            )[: (4 if smoke_mode else max(4, int(args.aux_fit_docs)))]
            if aux_fit_docs else []
        )
        if not aux_fit_eval_docs and aux_fit_docs:
            aux_fit_eval_docs = list(aux_fit_docs[: min(8, len(aux_fit_docs))])
        curve_milestones = [0.25, 0.50, 0.75] if (bool(args.eval_curve) and not smoke_mode and bool(val_curve_docs)) else []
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

            if extra_sched.get("active", False):
                p_ex_cur = DSIR.eval_p_extra(extra_sched, t_frac_sched)
                p_extra_box[0] = p_ex_cur
                if p_ex_cur <= 0.0 and t_frac_sched >= float(args.extra_anneal_end) and extra_pool is not None:
                    extra_pool.stop()
            else:
                p_extra_box[0] = 0.0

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
                    t_frac_sched,
                    gamma=float(args.pema_gamma),
                    t_origin=float(args.pema_start),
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
                    if opt._param_copy_dsts:
                        torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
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
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next, extra_pool=extra_pool, p_extra_box=p_extra_box,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} ga={cur_grad_accum} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        # 9. Stop background loader + run ZeRO-1 `{raw_final, plain_swa, norm_swa, norm_pema}` OOS tournament
        loader.stop()
        loader = None
        if extra_pool is not None:
            extra_pool.stop()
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
                max(float(args.pema_start) + 1e-4, min(1.0, t_sync_frac if "t_sync_frac" in locals() else 1.0)),
                gamma=float(args.pema_gamma),
                t_origin=float(args.pema_start),
            )
        opt.sync_fp32_to_model()

        prim_passes_done = float(total_tokens) / max(1.0, primary_eff_toks)
        allow_swa_eval = bool(opt.swa_count >= 2 and (smoke_mode or prim_passes_done >= 1.35))
        swa_info = {
            "enabled": False,
            "winner": "raw_final",
            "n_swa": int(opt.swa_count),
            "n_pema": int(opt.pema_count),
            "prim_passes_done": round(prim_passes_done, 4),
            "swa_skipped_sub1p4ep": bool(opt.swa_count >= 2 and not allow_swa_eval),
        }
        inv_tau = 1.0
        best_tau_val = 1.0
        tau_info = {"best_tau": 1.0, "inv_tau": 1.0}
        id_tau_info = {"enabled": bool(args.use_id_inv_tau), "accepted": False}
        id_tau_vec = None
        if val_curve_docs:
            max_w_ev = 1 if smoke_mode else 2
            use_sh_gate = (len(val_curve_docs) >= 4) and (not smoke_mode)
            bpb_final, ev_final, od_final = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, val_curve_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_ev, return_split_half=True,
            )
            cands = [("raw_final", bpb_final, ev_final, od_final)]
            live_bak = None
            if allow_swa_eval:
                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=False, source="swa")
                bpb_plain_swa, ev_ps, od_ps = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_split_half=True,
                )
                cands.append(("plain_swa", bpb_plain_swa, ev_ps, od_ps))

                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
                bpb_norm_swa, ev_ns, od_ns = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_split_half=True,
                )
                cands.append(("norm_swa", bpb_norm_swa, ev_ns, od_ns))

                live_bak = opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
                bpb_norm_swa05, ev_ns5, od_ns5 = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_split_half=True,
                )
                cands.append(("norm_swa05", bpb_norm_swa05, ev_ns5, od_ns5))

            if opt.pema_count >= 2:
                live_bak = opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="pema")
                bpb_norm_pema, ev_np, od_np = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_split_half=True,
                )
                cands.append(("norm_pema", bpb_norm_pema, ev_np, od_np))

                live_bak = opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="pema")
                bpb_norm_pema05, ev_np5, od_np5 = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, return_split_half=True,
                )
                cands.append(("norm_pema05", bpb_norm_pema05, ev_np5, od_np5))

            winner, best_bpb = "raw_final", bpb_final
            for c_name, c_bpb, c_ev, c_od in cands[1:]:
                sh_ok = (
                    ((bpb_final - c_bpb) >= 2e-4 and (ev_final - c_ev) >= 1e-4 and (od_final - c_od) >= 1e-4)
                    if use_sh_gate
                    else ((bpb_final - c_bpb) >= 1e-4)
                )
                if c_bpb < best_bpb and sh_ok:
                    winner, best_bpb = c_name, c_bpb

            if winner == "raw_final":
                if live_bak is not None:
                    opt.restore_live_model(live_bak)
            elif winner == "plain_swa":
                opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=False, source="swa")
            elif winner == "norm_swa":
                opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
            elif winner == "norm_swa05":
                opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="swa")
            elif winner == "norm_pema":
                opt.sync_swa_to_model(alpha=1.0, live_adam_backup=live_bak, sphere_reproject=True, source="pema")
            elif winner == "norm_pema05":
                opt.sync_swa_to_model(alpha=0.5, live_adam_backup=live_bak, sphere_reproject=True, source="pema")

            del live_bak

            if bool(args.oos_tau_sweep):
                tau_grid = (0.92, 0.95, 0.98, 1.00, 1.02, 1.05)
                tau_bpbs, tau_evs, tau_ods = eval_static_val_bpb(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev, taus=tau_grid, return_split_half=True,
                )
                idx1 = tau_grid.index(1.00)
                bpb_tau1, ev_tau1, od_tau1 = tau_bpbs[idx1], tau_evs[idx1], tau_ods[idx1]
                best_tau = 1.0
                best_tau_bpb = bpb_tau1
                for tv, tb, tev, tod in zip(tau_grid, tau_bpbs, tau_evs, tau_ods):
                    tau_ok = (
                        ((bpb_tau1 - tb) >= 2e-4 and (ev_tau1 - tev) >= 1e-4 and (od_tau1 - tod) >= 1e-4)
                        if use_sh_gate
                        else ((bpb_tau1 - tb) >= 1e-4)
                    )
                    if tb < best_tau_bpb and tau_ok:
                        best_tau, best_tau_bpb = float(tv), float(tb)
                best_tau_val = best_tau
                inv_tau = 1.0 / best_tau
                best_bpb = best_tau_bpb
                tau_info = {
                    "best_tau": round(best_tau, 4),
                    "inv_tau": round(inv_tau, 6),
                    "grid": {f"{tv:.2f}": round(float(tb), 6) for tv, tb in zip(tau_grid, tau_bpbs)},
                }
                if rank == 0:
                    print(f"[oos_tau] best_tau={best_tau:.2f} inv_tau={inv_tau:.5f} bpb={best_tau_bpb:.6f}", flush=True)

            if bool(args.use_id_inv_tau) and aux_fit_eval_docs:
                id_tau_vec, id_tau_info = fit_and_select_post_id_inv_tau(
                    model, ctok, toks, cats_mmap, offs,
                    fit_docs=aux_fit_eval_docs,
                    val_docs=val_curve_docs,
                    fixed_N_loc=max_local_toks,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    base_tau=best_tau_val,
                    pseudo_ms=(24.0, 48.0, 96.0, 192.0),
                    n_newton=6,
                    max_windows=max_w_ev,
                    smoke_small=smoke_mode,
                )
                id_tau_info["enabled"] = True
                if rank == 0:
                    print(f"[post_id_inv_tau] {id_tau_info}", flush=True)
                if id_tau_vec is not None and model.id_inv_tau is not None:
                    model.id_inv_tau.copy_(id_tau_vec.to(device=model.id_inv_tau.device, dtype=torch.float32))
                    best_bpb = float(id_tau_info.get("best_val_bpb", best_bpb))

            cand_dict = {k: round(float(v), 6) for k, v, _ev, _od in cands}
            swa_info = {
                "enabled": winner != "raw_final",
                "winner": winner,
                "n_swa": int(opt.swa_count),
                "n_pema": int(opt.pema_count),
                "prim_passes_done": round(prim_passes_done, 4),
                "swa_skipped_sub1p4ep": bool(opt.swa_count >= 2 and not allow_swa_eval),
                "candidates": cand_dict,
                "gain": round(bpb_final - best_bpb, 6),
                "tau": tau_info,
                "post_id_inv_tau": id_tau_info,
            }
            if rank == 0:
                print(
                    f"[tournament] cands={cand_dict} -> winner={winner} inv_tau={inv_tau:.4f} "
                    f"id_tau_acc={bool(id_tau_vec is not None)} (gain={bpb_final - best_bpb:+.5f})",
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
                "inv_tau": round(inv_tau, 5),
                "id_inv_tau_accepted": bool(id_tau_vec is not None),
            })

        opt.swa_free()
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if int(step) <= 0:
            raise RuntimeError(f"Training loop exited at step={step} (raw_budget_s={raw_budget_s:.1f}s)")

        # Fold compile-away DualSurface slices; if `id_inv_tau` was accepted, `s_best` already includes `1/best_tau`,
        # so bake `1.0` into `lm_head.weight`/`head_prior_bias` (preventing double `inv_tau` scaling).
        bake_inv_tau = 1.0 if (id_tau_vec is not None and model.id_inv_tau is not None) else inv_tau
        model.fold_dualsurf_and_bake_tau_(bake_inv_tau)

        # 10. Collective-safe atomic checkpoint save on rank 0, then barrier + destroy_process_group
        save_err = None
        if rank == 0:
            cfg_tmp = None
            try:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
                mean_step_s = t_train_done / max(1e-6, max(1, step))
                overall_tok_s = total_tokens / max(1e-6, t_train_done)
                extra_summary = {
                    "plan_enabled": bool(extra_plan.get("enabled", False)),
                    "plan_reason": extra_plan.get("reason", "none"),
                    "probe_s": extra_plan.get("probe_s", 0.0),
                    "n_admitted": len(extra_plan.get("admitted", [])),
                    "schedule": extra_sched,
                    "rank0_stats": dict(extra_pool.stats) if extra_pool is not None else None,
                }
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
                        "inv_tau": round(float(inv_tau), 6),
                        "bake_inv_tau": round(float(bake_inv_tau), 6),
                        "post_id_inv_tau": id_tau_info,
                        "extra": extra_summary,
                        "triton_attn": bool(M._HAS_TRITON),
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
            extra_pool.stop()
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


