"""Unified Pure-Static Group B Trainer (`sr-32/exp08`):
  - Single-Member `[B][60m]` 1-Pass `Inkling 2 Mini` (`18L x 1024D x 3072M`, `loop_num_passes=1`, `5:1` sliding-1024:full-32K,
    K/V causal short-conv, input-conditioned relative-lag bias, `6`-block `BlockAttnRes`, `SublayerScale(2.0, 0.5)`)
  - Cross-Family `[B][6h]` `K=3` Inkling-Majority Ensemble (`1-Pass 18L Inkling 2 Mini` + `1-Pass 16L Inkling 2 Mini` +
    `Deep-24L MHGAU`, `70%` Inkling + `<eos>`-isolated `BoundaryMSAR12` + Full-Corpus `mpt=8.0` `ArgsOnly-LSE0`)
    with In-Clock Unseen-Repo OOS Simplex + Hybrid Geometric/Mixture Log-Pool Calibration (`w*, beta_geo*, inv_tau*`)
  - Full §1.2-Compliant Group B Stack: Unified Primary/Extra `SystemBodyMacro` + `IsoHomoCopyTikTok` (`V=32,768`) +
    Dynamic Schema-Importance Resampled Extra Streaming (`DSIR-Extra`, `dsir_uniform`) + `DualSurface` + `RowEq-AdamH` +
    `ShardedInklingMuonH` / `ShardedSplitMuonH` + Post-Extra `Sphere-SWA` & `Power-EMA` + `EvalSinkBOS` + `TempCal`.
"""
import os
import gc

# Compliance Fix #5: Force per-process + per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton`
# (overrides any container-inherited shared TORCHINDUCTOR_CACHE_DIR to prevent `nanotb/394` CxxBuild PermissionError)
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_p{os.getpid()}_r{_local_rank_env}"
for _jit_sub in ("triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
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
from nanotb.bpb import plan as bpb_plan
from atomic_tagger import AtomicThinkMixin
from balanced import token_bounds
import cuda_kernels as CK
import dsir_extra as DE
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
    ap.add_argument("--arch", type=str, default="mhgau", choices=["mhgau", "inkling_2_mini"])
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=4)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--sliding_window_every_n", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--attn_sublayer_scale", type=float, default=2.0)
    ap.add_argument("--mlp_sublayer_scale", type=float, default=0.5)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--attn_fourier", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--num_members", type=int, default=3)
    ap.add_argument("--member_specs", type=str, default="inkling18_1024,inkling16_1024,deep24_mhgau")
    ap.add_argument("--member_budget_fracs", type=str, default="")
    ap.add_argument("--ens_cal_reserve_s", type=float, default=6.0)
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
    ap.add_argument("--use_mlp_x0", type=int, default=1)
    ap.add_argument("--mlp_x0_init", type=float, default=0.1)
    ap.add_argument("--use_k_ro_bias", type=int, default=1)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--wsd_decay", type=float, default=0.22)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--fball_trunk", type=float, default=1.0)
    ap.add_argument("--fball_head", type=float, default=0.85)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--sub10", type=int, default=0)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--window_prop_alpha", type=float, default=0.15)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--fix_sampler_inversion", type=int, default=1)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=280.0)
    ap.add_argument("--eval_sink_bos", type=int, default=1)
    ap.add_argument("--causal_ground_ramp", type=int, default=1)
    ap.add_argument("--ground_ramp_toks", type=int, default=6144)
    ap.add_argument("--ground_min_scale", type=float, default=0.30)
    # Compile-Away Subword DualSurface (`InSurface` + `SurfHead`) + RowEq-AdamH (`sr-26` #e20c92a)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--head_dropout", type=float, default=0.03)
    # DSIR-Extra + Prior-Decoupled Loss Weighting (`PDLW`)
    ap.add_argument("--extra_mode", type=str, default="dsir_uniform", choices=["none", "dsir_uniform", "dsir_pdlw"])
    ap.add_argument("--extra_target_tokens", type=int, default=3200000000)
    ap.add_argument("--extra_workers", type=int, default=32)
    ap.add_argument("--extra_p_max", type=float, default=0.55)
    ap.add_argument("--extra_min_prim_epochs", type=float, default=1.25)
    ap.add_argument("--extra_cool_start", type=float, default=0.56)
    ap.add_argument("--extra_cool_end", type=float, default=0.76)
    ap.add_argument("--extra_max_js", type=float, default=0.15)
    ap.add_argument("--extra_temp", type=float, default=0.04)
    ap.add_argument("--extra_max_scan_s", type=float, default=135.0)
    ap.add_argument("--pdlw_tc_scale", type=float, default=0.30)
    ap.add_argument("--pdlw_synth_near", type=float, default=0.72)
    ap.add_argument("--pdlw_synth_far", type=float, default=0.35)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + Runtime `SystemBodyMacro`
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--system_body_macro", type=int, default=1)
    ap.add_argument("--max_sys_macros", type=int, default=16)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=56.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 16-Category Transducer-Canonicalized Copy/Hindsight + PDLW Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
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
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--z_loss", type=float, default=2e-4)
    ap.add_argument("--args_prior_alpha", type=float, default=0.75)
    ap.add_argument("--args_prior_mpt", type=float, default=8.0)
    ap.add_argument("--args_prior_repo_sqrt", type=int, default=1)
    ap.add_argument("--args_prior_smooth", type=float, default=64.0)
    ap.add_argument("--ema_enable", type=int, default=1)
    ap.add_argument("--ema_start", type=float, default=0.85)
    ap.add_argument("--ema_decay", type=float, default=0.992)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=2.50)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--sphere_swa", type=int, default=1)
    ap.add_argument("--temp_cal", type=int, default=1)
    ap.add_argument("--val_eval_docs", type=int, default=64)
    ap.add_argument("--seen_eval_docs", type=int, default=0)
    ap.add_argument("--equal_step_eval", type=int, default=0)
    ap.add_argument("--mem_curve_milestones", type=str, default="")
    ap.add_argument("--target_train_wall", type=float, default=21000.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--test_force_r0_hotswap_err", type=int, default=0)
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
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=8388608) as s:
            while True:
                buf = s.read(4194304)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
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
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 2048) else first_line[:2048])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 2048)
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
    in_line = False
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        clen = len(chunk)
        while pos < clen:
            nl = chunk.find(b"\n", pos)
            if nl >= 0:
                rem = 2048 - len(hdr_buf)
                if rem > 0:
                    hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                if hdr_buf or in_line:
                    emit_hdr(bytes(hdr_buf))
                hdr_buf.clear()
                in_line = False
                pos = nl + 1
            else:
                rem = 2048 - len(hdr_buf)
                if rem > 0:
                    hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                in_line = True
                break
    if hdr_buf or in_line:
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


_RE_EXACT_WS = re.compile(
    r"/workspace/([A-Za-z0-9._-]+?)__([A-Za-z0-9._-]+?)(?:__[^\s/\[\]\"'`<>():,;]+)?(?=[/\s\[\]\"'`<>():,;]|$)"
)


class SourceDecoder:
    """Fast PyArrow PackedBytes decoder + zero-gzip exact repo_key extractor (100% dataset-agnostic)."""

    def __init__(self, tok_path: str):
        from source_bytes import PackedBytes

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
        ws_ids = [i for i, b in enumerate(pb) if b and b"workspace" in b]
        ws_lut = np.zeros(max_id + 2, dtype=bool)
        if ws_ids:
            ws_lut[np.asarray(ws_ids, dtype=np.int64)] = True
        self.ws_lut = ws_lut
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

    def extract_exact_repo_key(self, toks, slo: int, shi: int) -> str:
        if shi <= slo:
            return ""
        pb = self.pb
        ws_lut = self.ws_lut
        mid = min(shi, slo + 8192)
        for seg_lo, seg_hi in ((slo, mid), (mid, shi)):
            if seg_hi <= seg_lo:
                continue
            hits = np.flatnonzero(ws_lut[toks[seg_lo:seg_hi]])
            for h in hits:
                p = seg_lo + int(h)
                a, b = max(slo, p - 3), min(shi, p + 32)
                s = b"".join(pb[int(t)] for t in toks[a:b]).decode("utf-8", "replace")
                m = _RE_EXACT_WS.search(s)
                if m:
                    return f"{m.group(1)}_{m.group(2)}".lower()
        return ""


_SUB10_SCAN_CTX = None


def _sub10_scan_worker(bounds):
    d0, d1 = bounds
    src_toks, src_offs, src_dec = _SUB10_SCAN_CTX
    out = []
    for i in range(d0, d1):
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        out.append(src_dec.extract_exact_repo_key(src_toks, slo, shi))
    return out


def fast_scan_sub10_docs(src_toks, src_offs: np.ndarray, src_dec: SourceDecoder, meta_scanner, n_workers: int):
    """Zero-gzip parallel `tokens.bin` scan for exact `sha1(repo_key).hexdigest().endswith('0')` subset (`<0.8s`),
    with automatic dataset-agnostic fallback to `AsyncMetadataScanner` or deterministic hash if non-workspace corpus.
    """
    global _SUB10_SCAN_CTX
    t0 = time.perf_counter()
    n_tot = len(src_offs)
    if n_tot == 0:
        return np.zeros(0, dtype=np.int64), [], 0.0, "empty"

    eff_w = min(max(1, int(n_workers)), max(1, n_tot // 16))
    _SUB10_SCAN_CTX = (src_toks, src_offs, src_dec)
    try:
        if eff_w > 1:
            bds = np.linspace(0, n_tot, eff_w + 1, dtype=np.int64)
            tasks = [(int(bds[w]), int(bds[w + 1])) for w in range(eff_w)]
            with multiprocessing.get_context("fork").Pool(processes=eff_w) as pool:
                parts = pool.map(_sub10_scan_worker, tasks)
            rks = [x for p in parts for x in p]
        else:
            rks = _sub10_scan_worker((0, n_tot))
    finally:
        _SUB10_SCAN_CTX = None

    n_found = sum(1 for r in rks if r)
    src_mode = "tokens_ws"
    if n_found < int(0.85 * n_tot) and meta_scanner is not None:
        raw_m, _, _ = meta_scanner.join()
        if raw_m is not None:
            rks_m = raw_m[1]
            if sum(1 for r in rks_m if r) > n_found:
                rks = list(rks_m)
                n_found = sum(1 for r in rks if r)
                src_mode = "meta_gz"

    if n_found >= max(1, int(0.5 * n_tot)):
        keep = [
            i for i, rk in enumerate(rks)
            if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
        ]
    else:
        src_mode = "fallback_hash"
        keep = []
        for i in range(n_tot):
            slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
            hb = src_toks[slo:min(shi, slo + 256)].tobytes()
            if hashlib.sha1(hb).hexdigest().endswith("0"):
                keep.append(i)
                rks[i] = f"__fb_{i // 4}"

    if len(keep) < min(16, n_tot):
        keep = list(range(min(n_tot, max(16, n_tot // 10))))
        src_mode += "_minpad"

    idx_arr = np.asarray(keep, dtype=np.int64)
    sub_rks = [rks[int(i)] for i in idx_arr]
    return idx_arr, sub_rks, round(time.perf_counter() - t0, 3), src_mode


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
    system_body_macro: bool = True,
    max_sys_macros: int = 16,
    extra_root: str = "",
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer (+ §1.2-compliant runtime `SystemBodyMacro`)
    across full repo breadth on `--data/train` ONLY.
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    # §1.2-compliant dynamic discovery of recurring system prompt bodies strictly inside `--data/train` (`<0.05s`)
    sys_macros_list = []
    prim_macros_list = []
    macro_sample_docs = []
    if system_body_macro and int(max_sys_macros) > 0 and n_avail >= 4:
        n_hdr = min(n_avail, 512)
        hdr_pick = [avail[int(ci)] for ci in rng.choice(n_avail, size=n_hdr, replace=False)] if n_hdr < n_avail else list(avail)
        sys_counts = collections.Counter()
        pfx = M._SYS_MACRO_PREFIX
        plen = len(pfx)
        sfx = M._SYS_MACRO_END
        for d_idx in hdr_pick:
            slo, shi = int(src_offs[d_idx, 0]), int(src_offs[d_idx, 1])
            if shi - slo <= 4:
                continue
            h_hi = min(shi, slo + 4096)
            if src_dec.eot_id is not None:
                eots_0 = np.flatnonzero(src_toks[slo:h_hi] == src_dec.eot_id)
                if len(eots_0) > 0:
                    h_hi = slo + int(eots_0[0]) + 1
            s_hdr, _, _ = src_dec.decode_body(src_toks, slo, h_hi)
            if not s_hdr:
                continue
            p0 = s_hdr.find(pfx)
            if p0 >= 0:
                b0 = p0 + plen
                b1 = s_hdr.find(sfx, b0)
                if b1 > b0 and 128 <= (b1 - b0) <= 32768:
                    sys_counts[s_hdr[b0:b1]] += 1
                    if len(macro_sample_docs) < 4:
                        s_full, hb_f, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 6144))
                        if s_full:
                            macro_sample_docs.append(("<|begin_of_text|>" + s_full) if hb_f else s_full)
        cands_sys = [(cnt * len(body), cnt, body) for body, cnt in sys_counts.items() if cnt >= 2]
        cands_sys.sort(key=lambda x: (-x[0], -x[1], x[2]))
        prim_macros_list = [body for _, _, body in cands_sys[:int(max_sys_macros)]]
        sys_macros_list = list(prim_macros_list)
        if extra_root and os.path.isdir(extra_root) and len(sys_macros_list) < int(max_sys_macros):
            ex_sys_counts = collections.Counter()
            ex_samples = {}
            try:
                for sub_name in sorted(os.listdir(extra_root)):
                    fp_gz = os.path.join(extra_root, sub_name, "sessions.jsonl.gz")
                    if not os.path.isfile(fp_gz):
                        continue
                    with gzip.open(fp_gz, "rt", encoding="utf-8", errors="ignore") as f_gz:
                        for _ in range(6):
                            ln = f_gz.readline()
                            if not ln:
                                break
                            try:
                                obj_s = json.loads(ln)
                            except Exception:
                                continue
                            txt_s = obj_s.get("text")
                            if not isinstance(txt_s, str):
                                continue
                            p0 = txt_s.find(pfx, 0, 1024)
                            if p0 >= 0:
                                b0 = p0 + plen
                                b1 = txt_s.find(sfx, b0, b0 + 34000)
                                if b1 > b0 and 128 <= (b1 - b0) <= 32768:
                                    body_ex = txt_s[b0:b1]
                                    ex_sys_counts[body_ex] += 1
                                    if body_ex not in ex_samples:
                                        ex_samples[body_ex] = txt_s[:min(len(txt_s), b1 + 2048)]
            except Exception:
                pass
            if ex_sys_counts:
                prim_set = set(sys_macros_list)
                ex_cands = [
                    (cnt * len(body), cnt, body)
                    for body, cnt in ex_sys_counts.items()
                    if cnt >= 2 and body not in prim_set
                ]
                ex_cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
                rem_slots = int(max_sys_macros) - len(sys_macros_list)
                for _, _, body_ex in ex_cands[:rem_slots]:
                    sys_macros_list.append(body_ex)
                    if body_ex in ex_samples and len(macro_sample_docs) < 8:
                        macro_sample_docs.append(ex_samples[body_ex])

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
    sys_macro_set = set(sys_macros_list)
    seen_macro_once = set()
    for s in texts:
        sc = s
        if sys_macro_set and M._SYS_MACRO_PREFIX in sc:
            p0 = sc.find(M._SYS_MACRO_PREFIX)
            if p0 >= 0:
                b0 = p0 + len(M._SYS_MACRO_PREFIX)
                b1 = sc.find(M._SYS_MACRO_END, b0)
                if b1 > b0 and sc[b0:b1] in sys_macro_set:
                    body_m = sc[b0:b1]
                    if body_m in seen_macro_once:
                        sc = sc[:b0] + "\n" + sc[b1:]
                    else:
                        seen_macro_once.add(body_m)
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for body_m in prim_macros_list:
        if body_m not in seen_macro_once:
            for j in range(0, len(body_m), 4096):
                chunks.append(body_m[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_macros_list))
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

    system_macro_map = {}
    for body_m in sys_macros_list:
        if body_m not in special_map and body_m.encode("utf-8") not in mergeable_ranks:
            system_macro_map[body_m] = nxt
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
        system_macros=system_macro_map,
    )

    check_samples = list(macro_sample_docs) + list(texts[:min(8, len(texts))])
    for s in check_samples:
        ids = ctok.encode(s)
        ids_np = ctok.encode_np(s).tolist()
        assert ids == ids_np, "CopyTikTok encode vs encode_np mismatch!"
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards on NVMe
    for base in (tempfile.gettempdir(), fallback_parent):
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

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, demote_empty_args: bool = False) -> np.ndarray:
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
                    arg_spans = [(m.start(1), m.end(1)) for m in arg_matches]
                    empty_tc_spans = []
                    if demote_empty_args and tc_spans and arg_matches:
                        empty_arg_starts = [m.start(1) for m in arg_matches if m.group(1).strip() == b"{}"]
                        if empty_arg_starts:
                            for ts, te in tc_spans:
                                if any(ts <= eas < te for eas in empty_arg_starts):
                                    empty_tc_spans.append((ts, te))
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
                        ets_arr = np.array([x[0] for x in empty_tc_spans], dtype=np.int64)
                        ete_arr = np.array([x[1] for x in empty_tc_spans], dtype=np.int64)
                        je = np.searchsorted(ets_arr, last_b, side="right") - 1
                        is_empty_tc = is_sc & (je >= 0) & (last_b < ete_arr[np.clip(je, 0, None)])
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
    """Group D exact fast-path role/span tagger (`sr-56/span-role-tagger@7614aa51`, 1.894x faster, bit-exact)."""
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
    """Picks up to `k_holdout` 1-per-small-repo sessions strictly from `--data/train` so holdout is 100% repo-disjoint."""
    n = len(offs)
    if k_holdout <= 0 or n < max(32, k_holdout * 4):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))

    chosen = []
    used_set = set()
    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        by_repo = collections.defaultdict(list)
        for i in range(n):
            r = repos[i]
            if r and rc[r] <= 6 and min_l <= lens[i] <= max_l:
                by_repo[r].append(i)
        # Prefer count==1 singleton repos first, then count==2..6 (at most 1 doc per repo!)
        for cap in range(1, 7):
            tier_repos = [r for r, docs in by_repo.items() if rc[r] == cap]
            if not tier_repos:
                continue
            tier_repos.sort()
            rng.shuffle(tier_repos)
            for r in tier_repos:
                docs = by_repo[r]
                pick_i = int(docs[int(rng.integers(0, len(docs)))])
                chosen.append(pick_i)
                used_set.add(pick_i)
                if len(chosen) >= k_holdout:
                    break
            if len(chosen) >= k_holdout:
                break

    if len(chosen) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [
            i for i in range(n)
            if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in used_set
        ]
        rng.shuffle(extra)
        for x in extra:
            chosen.append(int(x))
            used_set.add(int(x))
            if len(chosen) >= k_holdout:
                break
    if len(chosen) < k_holdout:
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in used_set]
        rng.shuffle(extra2)
        chosen.extend(int(x) for x in extra2[:k_holdout - len(chosen)])
    if not chosen:
        return []
    return sorted(int(x) for x in chosen[:k_holdout])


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

    if fix_sampler_inversion:
        res_w = np.ones(N, dtype=np.float64)
        if use_res:
            res_w[res_arr == 0] = float(res0_rel)
        dup_w = np.ones(N, dtype=np.float64)
        if use_inst:
            dup_w[~is_prim] = float(dup_rel)
        dup_w[is_hold] = 0.0
        repo_dup_num = np.bincount(repo_ids, weights=eff_L_train * dup_w, minlength=n_repos)
        mean_dup = repo_dup_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * res_w * (dup_w / np.maximum(mean_dup[repo_ids], 1e-6))
        score[is_hold] = 0.0
    else:
        q_raw = np.ones(N, dtype=np.float64)
        if use_res:
            q_raw[res_arr == 0] *= float(res0_rel)
        if use_inst:
            q_raw[~is_prim] *= float(dup_rel)
        q_raw[is_hold] = 0.0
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
            n_alw = 0
            for idx in grp:
                if float(p_inc[idx]) >= 0.999:
                    n_alw += 1
                else:
                    break
            if n_alw > 0:
                always_list.extend(grp[:n_alw])
            rest_grp = grp[n_alw:]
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


def build_arg_block_prefix(cats_arr: np.ndarray, block: int = 256) -> np.ndarray:
    """Chunked block-256 `<tool_args>` prefix sum (`< 8 MB` peak workspace) for `O(1)` proportional window scoring."""
    n_tot = int(len(cats_arr))
    n_blk = (n_tot + block - 1) // block
    cs = np.zeros(n_blk + 1, dtype=np.int64)
    if n_tot == 0:
        return cs
    chunk_blks = 16384
    chunk_toks = chunk_blks * block
    for b0 in range(0, n_blk, chunk_blks):
        lo = b0 * block
        hi = min(n_tot, lo + chunk_toks)
        c_sub = np.asarray(cats_arr[lo:hi], dtype=np.uint8)
        m_sub = ((c_sub == 6) | (c_sub == 7) | (c_sub == 11) | (c_sub == 12))
        rem = len(m_sub) % block
        if rem != 0:
            m_pad = np.zeros(len(m_sub) + (block - rem), dtype=np.uint8)
            m_pad[:len(m_sub)] = m_sub
        else:
            m_pad = m_sub.view(np.uint8)
        blk_cnt = m_pad.reshape(-1, block).sum(axis=1, dtype=np.int64)
        cs[b0 + 1:b0 + 1 + len(blk_cnt)] = blk_cnt
    np.cumsum(cs, out=cs)
    return cs


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    eval_sink_bos: bool = True,
    arg_block_cs: np.ndarray = None,
    window_prop_alpha: float = -1.0,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD.
    When `window_prop_alpha >= 0` and `arg_block_cs` is provided, candidate windows `w` on `>T` sessions
    are sampled via Golden-Ratio QMC proportional to `n_args(w) + window_prop_alpha * mean_args(sess)`.
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    L_rot = max(2, T - 1) if eval_sink_bos else T
    S = max(1, L_rot // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    use_prop = (arg_block_cs is not None) and (float(window_prop_alpha) >= 0.0)
    max_arg_blk = (len(arg_block_cs) - 1) if use_prop else 0
    alpha_p = float(window_prop_alpha)
    phi_ep = (int(epoch) * 0.6180339887498949) % 1.0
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
            n_win = (n - L_rot + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if use_prop and n_win >= 2:
                cs_w = []
                c_tot = 0.0
                for u_w in range(n_win):
                    if u_w == 0:
                        a_sc, b_sc = slo, slo + T
                    elif u_w == n_win - 1:
                        a_sc, b_sc = shi - L_rot + warm, shi
                    else:
                        lo_u = slo + u_w * S
                        a_sc, b_sc = lo_u + warm, lo_u + L_rot
                    bi_a = min(max_arg_blk, max(0, (a_sc + 128) >> 8))
                    bi_b = min(max_arg_blk, max(bi_a, (b_sc + 128) >> 8))
                    c_u = float(max(0, int(arg_block_cs[bi_b] - arg_block_cs[bi_a])))
                    cs_w.append(c_u)
                    c_tot += c_u
                if c_tot > 0.0:
                    floor_w = alpha_p * (c_tot / float(n_win))
                    denom_w = c_tot + float(n_win) * floor_w
                    u_qmc = ((((hv * 2654435761) & 0xFFFFFFFF) / 4294967296.0) + phi_ep) % 1.0
                    thresh = u_qmc * denom_w
                    acc_w = 0.0
                    w = n_win - 1
                    for u_w, c_u in enumerate(cs_w):
                        acc_w += c_u + floor_w
                        if acc_w > thresh:
                            w = u_w
                            break
                else:
                    w = (int(epoch) + hv) % n_win
            else:
                w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - L_rot, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + L_rot, warm)])
        else:
            lo, prev = 0, 0
            while True:
                win_cap = T if lo == 0 else L_rot
                hi = min(n, lo + win_cap)
                occ_len = (hi - lo) + (1 if (eval_sink_bos and lo > 0) else 0)
                sf = prev - lo
                if occ_len >= T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-occ_len, s_idx, slo + lo, slo + hi, sf))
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


def compute_bin_costs(bins, T: int, offs: np.ndarray = None, eval_sink_bos: bool = True, layer_windows=None) -> np.ndarray:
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
        for s_idx, a_lo, a_hi, _ in segs:
            extra_bos = 1 if (eval_sink_bos and offs is not None and s_idx >= 0 and a_lo > int(offs[s_idx, 0])) else 0
            L = min(T - used, (a_hi - a_lo) + extra_bos)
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
    eval_sink_bos: bool = True,
    layer_windows=None,
    arg_block_cs: np.ndarray = None,
    window_prop_alpha: float = -1.0,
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
                eval_sink_bos=eval_sink_bos,
                arg_block_cs=arg_block_cs, window_prop_alpha=window_prop_alpha,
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
                        eval_sink_bos=eval_sink_bos,
                        arg_block_cs=arg_block_cs, window_prop_alpha=window_prop_alpha,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(
        all_bins, T, offs=offs, eval_sink_bos=eval_sink_bos, layer_windows=layer_windows
    )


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


def assemble_into_slot(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    end_us: np.ndarray,
    segs,
    ids_row: np.ndarray,
    cats_row: np.ndarray,
    elig_row: np.ndarray,
    g_row: np.ndarray,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp: bool = True,
    orphan_prefix: int = 4096,
    eval_sink_bos: bool = True,
    causal_ground_ramp: bool = True,
    ground_ramp_toks: int = 6144,
    ground_min_scale: float = 0.30,
):
    """Zero-copy slot bin assembly (`sr-56/sr43-aligned-slots@e5ac09c9` pattern) with `EvalSinkBOS`
    (`[bos_id] + seg` on `w >= 1` continuation windows) and `Prompt-Scrolled CausalGroundRamp`.
    """
    cats_row[:] = 0
    elig_row[:] = False
    g_row[:] = np.float16(1.0)
    pos = 0
    g_ramp_cap = min(int(ground_ramp_toks), max(64, (T * 3) // 16))
    min_sc = float(ground_min_scale)

    for s_idx, a_lo, a_hi, sf in segs:
        L_src = a_hi - a_lo
        if L_src <= 0 or pos >= T:
            continue
        slo = int(offs[s_idx, 0]) if (offs is not None and s_idx >= 0) else a_lo
        need_bos = bool(eval_sink_bos and s_idx >= 0 and a_lo > slo and int(toks[a_lo]) != bos_id)
        off_b = 1 if need_bos else 0
        max_src = T - pos - off_b
        if max_src <= 0:
            break
        if L_src > max_src:
            L_src = max_src
            a_hi = a_lo + L_src
        L_tot = off_b + L_src
        if need_bos:
            ids_row[pos] = bos_id
        ids_row[pos + off_b:pos + L_tot] = toks[a_lo:a_hi]

        if sf < L_src and s_idx >= 0:
            t_start = pos + off_b + sf
            t_end = pos + L_tot
            elig_row[t_start:t_end] = True
            if orphan_damp and sf > 0 and orphan_prefix > sf:
                c_seg = np.array(cats_mmap[a_lo + sf:a_hi], dtype=np.uint8, copy=True)
                damp_end = min(len(c_seg), orphan_prefix - sf)
                if damp_end > 0:
                    pre = c_seg[:damp_end]
                    pre[pre == 7] = 9
            else:
                c_seg = cats_mmap[a_lo + sf:a_hi]
            cats_row[t_start:t_end] = c_seg

            # Prompt-Scrolled CausalGroundRamp: active ONLY when `<user>` task specification has scrolled out!
            if causal_ground_ramp and sf > 0 and end_us is not None:
                end_u_doc = int(end_us[s_idx])
                if (a_lo - slo) >= end_u_doc and g_ramp_cap > (sf + off_b):
                    m_len = len(c_seg)
                    if m_len > 0:
                        rel = (sf + off_b) + np.arange(m_len, dtype=np.float32)
                        denom = float(max(1, g_ramp_cap - (sf + off_b)))
                        ramp = np.clip(min_sc + (1.0 - min_sc) * ((rel - float(sf + off_b)) / denom), min_sc, 1.0)
                        is_tc_arg = (
                            (c_seg == 5) | (c_seg == 6) | (c_seg == 7) | (c_seg == 9)
                            | (c_seg == 10) | (c_seg == 11) | (c_seg == 12)
                        )
                        if np.any(is_tc_arg):
                            g_seg = np.ones(m_len, dtype=np.float32)
                            g_seg[is_tc_arg] = ramp[is_tc_arg]
                            is_arg = (
                                (c_seg == 6) | (c_seg == 7) | (c_seg == 9)
                                | (c_seg == 11) | (c_seg == 12)
                            )
                            if int(is_arg.sum()) >= 8:
                                mean_g = float(g_seg[is_arg].mean())
                                if mean_g > 1e-4:
                                    g_seg[is_tc_arg] *= min(1.60, 1.0 / mean_g)
                            g_row[t_start:t_end] = g_seg.astype(np.float16)
        elif sf < L_src:
            elig_row[pos + off_b + sf:pos + L_tot] = True
            cats_row[pos + off_b + sf:pos + L_tot] = 6
        pos += L_tot

    if pos < T:
        ids_row[pos:T] = bos_id
        _pad_tail_2048(ids_row, pos, T, eos_id)


def build_dense_targets(
    ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, g_2d: np.ndarray, eos_id: int
):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    g_tgt = np.roll(g_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1), g_tgt.reshape(-1)


def compute_p_extra(
    t_frac: float, extra_ready: bool, p_max: float, cool_start: float, cool_end: float
) -> float:
    """Curriculum schedule `p_extra(t)`: constant `p_max` on `[0, cool_start]`, cosine decay
    `p_max -> 0` over `[cool_start, cool_end]`, and `0.0` (`100%` target distribution) over `[cool_end, 1]`.
    """
    if (not extra_ready) or p_max <= 0.0 or t_frac >= cool_end:
        return 0.0
    if t_frac <= cool_start:
        return float(p_max)
    u = (float(t_frac) - float(cool_start)) / max(1e-6, float(cool_end) - float(cool_start))
    return float(0.5 * p_max * (1.0 + math.cos(math.pi * min(1.0, max(0.0, u)))))


def compute_epoch_capped_p_max(
    t_frac: float,
    rem_toks: float,
    prim_done: float,
    prim_ep_toks: float,
    p_max_base: float,
    min_prim_epochs: float,
    cool_start: float,
    cool_end: float,
) -> float:
    """Runtime token-conservation cap on `p_max`: guarantees at least `min_prim_epochs` packed
    primary passes per member before spending remaining token throughput on `+extra/`, adapting
    dynamically to actual GPU step speed and primary corpus size (100% §1.2-compliant).
    """
    if p_max_base <= 0.0 or min_prim_epochs <= 0.0 or prim_ep_toks <= 0.0:
        return max(0.0, float(p_max_base))
    t_f = min(1.0, max(0.0, float(t_frac)))
    if t_f >= float(cool_end) or rem_toks <= 0.0:
        return max(0.0, float(p_max_base))
    c_st = float(cool_start)
    c_end = float(cool_end)
    w = max(1e-6, c_end - c_st)
    u0 = min(1.0, max(0.0, (t_f - c_st) / w))
    rem_area = max(0.0, c_st - t_f) + 0.5 * w * ((1.0 - u0) - math.sin(math.pi * u0) / math.pi)
    rem_frac = max(1e-6, 1.0 - t_f)
    ex_unit = float(rem_toks) * (rem_area / rem_frac)
    if ex_unit <= 1e-6:
        return max(0.0, float(p_max_base))
    prim_target = float(min_prim_epochs) * float(prim_ep_toks)
    prim_need = max(0.0, prim_target - float(prim_done))
    ex_allow = max(0.0, float(rem_toks) - prim_need)
    return float(min(float(p_max_base), max(0.0, ex_allow / ex_unit)))


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` with Golden-Ratio Weyl `DSIR-Extra` Interleaving."""

    RING_DEPTH = 4
    GOLDEN_WEYL = 0.6180339887498949

    def __init__(
        self,
        toks: np.ndarray,
        cats_mmap: np.ndarray,
        offs: np.ndarray,
        end_us: np.ndarray,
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
        eval_sink_bos: bool = True,
        causal_ground_ramp: bool = True,
        ground_ramp_toks: int = 6144,
        ground_min_scale: float = 0.30,
        extra_bundle: dict = None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.offs = offs
        self.end_us = end_us
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.eval_sink_bos = bool(eval_sink_bos)
        self.causal_ground_ramp = bool(causal_ground_ramp)
        self.ground_ramp_toks = int(ground_ramp_toks)
        self.ground_min_scale = float(ground_min_scale)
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
        self.prim_steps_consumed = 0
        self.extra_steps_consumed = 0
        self.mix_steps_consumed = 0
        self.last_p_extra = 0.0

        self._ex_ready = False
        self._ex_toks = None
        self._ex_cats = None
        self._ex_offs = None
        self._ex_cache = None
        self._ex_pack_fn = None
        self._ex_cur_ep = -1
        self.ex_ep_step = 0
        self._ex_init_ep = 0
        self._ex_init_ep_step = 0
        self._ex_sched = (0.0, 0.0, 0.0, 0.56, 0.75)
        self._ex_waypoints = [(0, 0.0, 0.0, 0.0, 0.56, 0.75)]
        if extra_bundle is not None and extra_bundle.get("ready", False):
            self._configure_extra(extra_bundle)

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
                "g_scale": torch.ones(self.N_loc, dtype=torch.float16, pin_memory=self._pin),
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

    def _configure_extra(self, extra_bundle: dict):
        self._ex_toks = extra_bundle["toks"]
        self._ex_cats = extra_bundle["cats"]
        self._ex_offs = extra_bundle["offs"]
        self._ex_cache = extra_bundle["cache"]
        self._ex_pack_fn = extra_bundle["pack_fn"]
        self._ex_sched = tuple(extra_bundle["sched"])
        self.mix_steps_consumed = int(extra_bundle.get("mix_step_init", 0))
        t0_s, dt_s, pm_s, cs_s, ce_s = self._ex_sched
        t_anchor_s = float(extra_bundle.get("sched_t_anchor", float(t0_s) + self.mix_steps_consumed * float(dt_s)))
        self._ex_waypoints = [
            (int(self.mix_steps_consumed), t_anchor_s, float(dt_s), float(pm_s), float(cs_s), float(ce_s))
        ]
        self._ex_cur_ep = -1
        self._load_extra_epoch(int(extra_bundle.get("start_ep", 0)))
        n_ex_st = max(1, len(self._ex_perm) // self.B)
        self.ex_ep_step = min(
            n_ex_st - 1, max(0, int(round(float(extra_bundle.get("start_frac", 0.0)) * n_ex_st)))
        )
        self._ex_init_ep = self._ex_cur_ep
        self._ex_init_ep_step = self.ex_ep_step
        self.extra_steps_consumed = 0
        self._ex_ready = True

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

    def _load_extra_epoch(self, ex_ep: int):
        if ex_ep == self._ex_cur_ep:
            return
        key = (self.T, ex_ep)
        if key in self._ex_cache:
            bins, shard_bounds, bin_costs = self._ex_cache[key]
        else:
            bins, shard_bounds, bin_costs = self._ex_pack_fn(self.T, ex_ep)
            self._ex_cache[key] = (bins, shard_bounds, bin_costs)
        self.ex_bins = bins
        self.ex_shard_bounds = shard_bounds
        self.ex_bin_costs = bin_costs
        self._ex_perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed + 31337, ex_ep
        )
        self._ex_cur_ep = ex_ep
        self.n_ex_ep_steps = max(1, len(self._ex_perm) // self.B)

    def _generic_cursor_state(self, init_ep: int, init_pos: int, steps_consumed: int, cache: dict, p_fn):
        ep = int(init_ep)
        pos = int(init_pos)
        rem = int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in cache:
                cache[key] = p_fn(self.T, ep)
            n_b = len(cache[key][0])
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
        if key not in cache:
            cache[key] = p_fn(self.T, ep)
        n_b = len(cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_st = max(1, n_pad // self.B)
        return ep, pos / float(n_st)

    def cursor_state(self, steps_consumed: int = None):
        """Computes exact primary `(cur_ep, ep_frac)` after `prim_steps_consumed` primary steps."""
        st_used = self.prim_steps_consumed if steps_consumed is None else int(steps_consumed)
        return self._generic_cursor_state(
            self._init_ep, self._init_ep_step, st_used, self.epoch_cache, self.pack_fn
        )

    def extra_cursor_state(self, steps_consumed: int = None):
        if not self._ex_ready:
            return 0, 0.0
        st_used = self.extra_steps_consumed if steps_consumed is None else int(steps_consumed)
        return self._generic_cursor_state(
            self._ex_init_ep, self._ex_init_ep_step, st_used, self._ex_cache, self._ex_pack_fn
        )

    def attach_extra(self, extra_bundle: dict):
        """Synchronized 1-time hot-attach across all ranks: preserves exact primary cursor and `_in_flight_slot`."""
        prim_ep_cur, prim_frac_cur = self.cursor_state()
        self.stop()
        while True:
            try:
                self.free_q.get_nowait()
            except queue.Empty:
                break
        for s_i in range(self.RING_DEPTH):
            if s_i != self._in_flight_slot:
                self.free_q.put(s_i)
        self._cur_ep = -1
        self._load_epoch(prim_ep_cur)
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(prim_frac_cur) * n_ep_steps))))
        self.prim_steps_consumed = 0
        self._configure_extra(extra_bundle)
        self._stop_evt.clear()
        self._started = False
        self.start()

    def schedule_extra_waypoint(
        self, m_eff: int, t_eff: float, dt_f: float, p_max_eff: float, cool_start: float, cool_end: float
    ):
        """Appends a future schedule waypoint at `m_step >= m_eff` (`m_eff >= mix_steps_consumed + RING_DEPTH + 1`)
        so all DDP ranks apply identical `(t_f, p_ex, is_ex)` transitions ahead of the prefetch ring."""
        if not self._ex_ready:
            return
        last_m = self._ex_waypoints[-1][0] if self._ex_waypoints else -1
        if int(m_eff) > int(last_m):
            self._ex_waypoints.append(
                (int(m_eff), float(t_eff), float(dt_f), float(p_max_eff), float(cool_start), float(cool_end))
            )

    def start(self):
        if not self._started:
            self._init_ep = self._cur_ep
            self._init_ep_step = self.ep_step
            self._ex_init_ep = self._ex_cur_ep
            self._ex_init_ep_step = self.ex_ep_step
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
        ex_ep = self._ex_cur_ep
        ex_pos = self.ex_ep_step
        m_step = int(self.mix_steps_consumed)
        ex_ready = bool(self._ex_ready)
        wp_idx = 0
        T = self.T
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        g_2d = np.empty((self.bl, T), dtype=np.float16)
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

                wps = self._ex_waypoints
                while wp_idx + 1 < len(wps) and m_step >= wps[wp_idx + 1][0]:
                    wp_idx += 1
                m_base, t0_f, dt_f, p_max, c_st, c_end = wps[wp_idx]
                p_ex = compute_p_extra(t0_f + (m_step - m_base) * dt_f, ex_ready, p_max, c_st, c_end)
                is_ex = bool(ex_ready and p_ex > 1e-6 and (((m_step * self.GOLDEN_WEYL) % 1.0) < p_ex))
                m_step += 1

                sl = self._slots[slot_idx]
                ids_2d = sl["ids"].numpy().reshape(self.bl, T)
                if is_ex:
                    self._load_extra_epoch(ex_ep)
                    if ex_pos >= self.n_ex_ep_steps:
                        ex_ep += 1
                        ex_pos = 0
                        self._load_extra_epoch(ex_ep)
                    base = ex_pos * self.B + self.lo
                    for j in range(self.bl):
                        b_idx = int(self._ex_perm[base + j])
                        assemble_into_slot(
                            self._ex_toks, self._ex_cats, self._ex_offs, None, self.ex_bins[b_idx],
                            ids_2d[j], cats_2d[j], elig_2d[j], g_2d[j],
                            T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp,
                            orphan_prefix=self.orphan_prefix,
                            eval_sink_bos=self.eval_sink_bos,
                            causal_ground_ramp=False,
                            ground_ramp_toks=self.ground_ramp_toks,
                            ground_min_scale=self.ground_min_scale,
                        )
                    ex_pos += 1
                else:
                    self._load_epoch(ep)
                    if pos >= self.n_ep_steps:
                        ep += 1
                        pos = 0
                        self._load_epoch(ep)
                    base = pos * self.B + self.lo
                    for j in range(self.bl):
                        b_idx = int(self._perm[base + j])
                        assemble_into_slot(
                            self.toks, self.cats_mmap, self.offs, self.end_us, self.bins[b_idx],
                            ids_2d[j], cats_2d[j], elig_2d[j], g_2d[j],
                            T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp,
                            orphan_prefix=self.orphan_prefix,
                            eval_sink_bos=self.eval_sink_bos,
                            causal_ground_ramp=self.causal_ground_ramp,
                            ground_ramp_toks=self.ground_ramp_toks,
                            ground_min_scale=self.ground_min_scale,
                        )
                    pos += 1

                tgt_flat, cat_tgt_flat, valid_flat, g_tgt_flat = build_dense_targets(
                    ids_2d, cats_2d, elig_2d, g_2d, self.eos_id
                )
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                # Pure NumPy writes into pre-pinned CPU slot — ZERO CUDA API calls in bg thread!
                cu_len = len(cu_np)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat
                sl["g_scale"].numpy()[:] = g_tgt_flat

                item = (slot_idx, cu_len, mx, is_ex, p_ex)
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
        slot_idx, cu_len, mx, is_ex, p_ex = item
        self.mix_steps_consumed += 1
        self.last_p_extra = float(p_ex)
        if is_ex:
            self.extra_steps_consumed += 1
        else:
            self.prim_steps_consumed += 1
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
                sl["g_scale"].to(device, non_blocking=True),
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
            sl["g_scale"].clone(),
        )
        self.free_q.put(slot_idx)
        return out




# --------------------- Multi-Horizon Detached `<tool_call>` MTP Adapter (`k=2, 3`, training-only)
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
    wsd_decay: float = 0.22,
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


def wsd_lr_integral_progress(t_frac: float, wsd_decay: float, min_lr_frac: float) -> float:
    """Exact cumulative WSD step-size integral fraction in `[0, 1]` matching effective weight travel."""
    tf = min(1.0, max(0.0, float(t_frac)))
    s = max(0.0, 1.0 - float(wsd_decay))
    m = float(min_lr_frac)
    total_area = s + 0.5 * (1.0 + m) * (1.0 - s)
    if total_area <= 1e-9:
        return tf
    if tf <= s:
        area = tf
    else:
        u = (tf - s) / max(1e-6, 1.0 - s)
        area = s + (tf - s) * (1.0 - 0.5 * (1.0 - m) * u)
    return min(1.0, max(0.0, area / total_area))


_FUSED_SETUP_CTX = None


def _compute_doc_hashes_arr(arr_u16: np.ndarray, tagger):
    n_t = len(arr_u16)
    if n_t == 0:
        return np.uint64(0), np.uint64(0), np.int32(0)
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
    return np.uint64(ph), np.uint64(sh), np.int32(end_u)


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
    end_us = np.empty(n_slice, dtype=np.int32)
    pcrcs = np.empty(n_slice, dtype=np.uint32)
    repo_fbs = [""] * n_slice

    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            pcrcs[k_loc] = DE.first_user_prompt_crc32_str(s) if s else 0
            rk_exact = src_dec.extract_exact_repo_key(src_toks, slo, shi)
            repo_fbs[k_loc] = rk_exact if rk_exact else (_extract_repo_name_str(s) if s else "")
            ids_body = ctok.encode_np(s) if s else np.empty(0, dtype=np.uint32)
            n_body = int(len(ids_body))
            n_i = n_body + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if n_body > 0:
                arr[p_w:p_w + n_body] = ids_body
                p_w += n_body
            if he:
                arr[p_w] = eos_id

            ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            ph, sh, eu = _compute_doc_hashes_arr(arr, tagger)

            lens[k_loc] = n_i
            phs[k_loc] = ph
            shs[k_loc] = sh
            end_us[k_loc] = eu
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
    return w_id, lens, phs, shs, end_us, repo_fbs, pcrcs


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
    k_aux_hold: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `aux_hold_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_aux_hold) + int(k_val))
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
        fit_docs = sorted(fit_cands[:int(k_aux_hold)])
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
        max_extra = max(192, n // 15)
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
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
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

        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
        meta_scanner = AsyncMetadataScanner(train_dir, n_total, timeout_s=args.meta_timeout_s)

        # 1b. If `--sub10 1`, run zero-gzip parallel `tokens.bin` scan (`<0.8s`) for exact `sha1(repo_key)[-1]=='0'`
        if bool(args.sub10) and n_total > 0:
            sub10_idx, sub10_rks, sub10_scan_s, sub10_mode = fast_scan_sub10_docs(
                src_toks, src_offs, src_dec, meta_scanner, n_workers
            )
            sub10_set = set(int(x) for x in sub10_idx)
            non_sub10_set = set(range(n_total)) - sub10_set
            rc_sub = collections.Counter(r for r in sub10_rks if r)
            small_sub_src = [
                int(sub10_idx[j]) for j, r in enumerate(sub10_rks) if r and rc_sub[r] <= 4
            ]
            rng_h = np.random.default_rng((args.seed, 9911))
            if len(small_sub_src) > 64:
                small_sub_src = [int(x) for x in rng_h.choice(small_sub_src, size=64, replace=False)]
            pre_hold_src = non_sub10_set | set(small_sub_src)
        else:
            sub10_idx = None
            sub10_rks = None
            sub10_scan_s = 0.0
            sub10_mode = "full"
            pre_hold_src = set()
            if (args.ema_enable or args.temp_cal) and n_total >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(n_total, size=min(128, n_total // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit IsoHomoCopyTikTok BPE + Runtime SystemBodyMacro across CPU cores strictly on eligible training subset
        t_tok0 = time.perf_counter()
        tok_extra_root = (
            (
                os.path.join(args.data, "extra")
                if os.path.isfile(os.path.join(args.data, "tokens.bin"))
                else os.path.join(args.data, "train", "extra")
            )
            if str(args.extra_mode) != "none"
            else ""
        )
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            system_body_macro=bool(args.system_body_macro),
            max_sys_macros=int(args.max_sys_macros),
            extra_root=tok_extra_root,
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)

        if sub10_idx is not None:
            n_sub = len(sub10_idx)
            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_use = min(n_sub, max(96, args.max_steps * args.batch * 10))
                doc_indices = sub10_idx[np.linspace(0, n_sub - 1, n_use, dtype=np.int64)] if n_use < n_sub else sub10_idx
            else:
                n_use = n_sub
                doc_indices = sub10_idx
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
                    ctok.encode_np(s_cal)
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
        src_doc_lens = (src_offs[doc_indices, 1] - src_offs[doc_indices, 0]).astype(np.int64)
        extra_est_bytes = (int(args.extra_target_tokens) * 3) if str(args.extra_mode) != "none" else 0
        est_u16_bytes = (
            int(max(1, int(src_doc_lens.sum())) * 2.3) + extra_est_bytes
            if len(src_doc_lens)
            else ((1 << 20) + extra_est_bytes)
        )
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
        bounds = (
            token_bounds(src_doc_lens, eff_workers)
            if len(doc_indices) >= eff_workers >= 1
            else np.linspace(0, len(doc_indices), eff_workers + 1, dtype=np.int64)
        )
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
        end_us = np.concatenate([r[4] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.int32)
        prompt_crcs = np.concatenate([r[6] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint32)
        repo_fb_list = []
        for r in res_p1:
            repo_fb_list.extend(r[5])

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
        np.save(os.path.join(tmp_dir, "end_us.npy"), end_us)
        np.save(os.path.join(tmp_dir, "prompt_crcs.npy"), prompt_crcs)

        retok_s = round(time.perf_counter() - t_retok0, 2)
        ready_info = {
            "ts": time.time(),
            "tmp_dir": tmp_dir,
            "total_toks": int(total_toks),
            "n_docs": int(len(offs)),
            "n_total_docs": int(n_total),
            "sub10": bool(args.sub10),
            "sub10_scan_s": float(sub10_scan_s),
            "sub10_mode": str(sub10_mode),
            "tok_fit_s": round(t_tok_fit, 2),
            "n_sys_macros": len(ctok.system_macros),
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
        if ready_info.get("error"):
            raise RuntimeError(f"Rank-0 pre-CUDA setup failed:\n{ready_info['error']}")
        tmp_dir = str(ready_info["tmp_dir"])
        total_toks = int(ready_info["total_toks"])
        t_tok_fit = float(ready_info["tok_fit_s"])
        ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.load(os.path.join(tmp_dir, "doc_indices.npy"))
        prompt_hashes = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
        sess_hashes = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))
        end_us = np.load(os.path.join(tmp_dir, "end_us.npy"))

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes, end_us,
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def pick_seen_eval_docs(
    offs: np.ndarray,
    p_inc: np.ndarray,
    train_excl_set: set,
    val_eval_docs: list,
    k_seen: int,
    seed: int,
) -> list:
    """Selects `k_seen` length-matched `train` sessions (`p_inc >= 0.50`, outside `train_excl_set`)
    so `mem_gap_bpb = unseen_bpb - seen_bpb` directly measures repo-generalization vs memorization.
    """
    n_docs = len(offs)
    if k_seen <= 0 or n_docs == 0:
        return []
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    cand = [
        i for i in range(n_docs)
        if (i not in train_excl_set) and float(p_inc[i]) >= 0.50 and int(lens[i]) >= 256
    ]
    if not cand:
        cand = [i for i in range(n_docs) if i not in train_excl_set and int(lens[i]) >= 16]
    if not cand:
        return []
    if len(cand) <= k_seen:
        return sorted(cand)

    rng = np.random.default_rng(int(seed))
    cand_arr = np.asarray(cand, dtype=np.int64)
    rng.shuffle(cand_arr)
    cand_lens = lens[cand_arr]
    order = np.argsort(cand_lens, kind="mergesort")
    cand_sorted = cand_arr[order]
    lens_sorted = cand_lens[order]

    if val_eval_docs:
        target_lens = np.sort(np.asarray([int(lens[int(d)]) for d in val_eval_docs], dtype=np.int64))
        if len(target_lens) != k_seen:
            q_idx = np.linspace(0, len(target_lens) - 1, k_seen).round().astype(np.int64)
            target_lens = target_lens[q_idx]
    else:
        q_idx = np.linspace(0, len(lens_sorted) - 1, k_seen).round().astype(np.int64)
        target_lens = lens_sorted[q_idx]

    used = np.zeros(len(cand_sorted), dtype=bool)
    chosen = []
    for tl in target_lens:
        pos = int(np.searchsorted(lens_sorted, int(tl)))
        best_j = -1
        for delta in range(len(cand_sorted)):
            for j in (pos - delta, pos + delta):
                if 0 <= j < len(cand_sorted) and not used[j]:
                    best_j = j
                    break
            if best_j >= 0:
                break
        if best_j >= 0:
            used[best_j] = True
            chosen.append(int(cand_sorted[best_j]))
    return sorted(chosen)


@torch.no_grad()
def eval_trunk_bpb(
    model,
    ctok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    eval_docs: list,
    rank: int,
    world: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eval_sink_bos: bool = True,
    return_split: bool = False,
):
    """Exact `nanotb.bpb.plan`-aligned `tool_args` (`cat in {6, 7}`) BPB evaluator sharded across DDP ranks."""
    dev = next(model.parameters()).device
    if not eval_docs:
        return (0.0, 0, 0.0, 0.0) if return_split else (0.0, 0)
    T_ctx = int(model.c["seq_len"])
    eos_id = int(ctok.eos_id)
    bos_id = int(ctok.bos_id)
    eot_id = int(model.c.get("eot_id", -1))
    bos_arg = bos_id if eval_sink_bos else None
    L_win = max(2, T_ctx - (1 if bos_arg is not None else 0))

    win_tasks = []
    for d_i in eval_docs:
        d_i = int(d_i)
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if shi > slo and int(toks[shi - 1]) == eos_id:
            shi -= 1
        n = shi - slo
        if n <= 1:
            continue
        first_id = int(toks[slo])
        for lo, hi, s, prepend in bpb_plan(n, L_win, bos_arg, first_id):
            off = 1 if prepend else 0
            s_eff = max(s, lo + 1 - off)
            if s_eff >= hi:
                continue
            c_sc = cats_mmap[slo + s_eff:slo + hi]
            if not np.any((c_sc == 6) | (c_sc == 7)):
                continue
            win_len = (hi - lo) + off
            win_tasks.append((win_len, slo, lo, hi, s_eff, bool(prepend)))

    if not win_tasks:
        return (0.0, 0, 0.0, 0.0) if return_split else (0.0, 0)

    # Longest-Processing-Time (LPT) greedy window balancing across `world` ranks
    win_tasks.sort(key=lambda x: -x[0])
    if dev.type != "cuda":
        win_tasks = win_tasks[:max(4, int(world) * 2)]
    rank_loads = [0] * max(1, int(world))
    my_tasks = []
    for task in win_tasks:
        r_min = min(range(len(rank_loads)), key=rank_loads.__getitem__)
        rank_loads[r_min] += task[0] * task[0]
        if r_min == int(rank):
            my_tasks.append(task)

    ln2 = math.log(2.0)
    h_rows = getattr(model, "head_surface_rows", None)
    W_head = LEX.compose_vocab(model.lm_head.weight, h_rows) if h_rows is not None else model.lm_head.weight
    bits_s = 0.0
    bytes_s = 0.0
    bits_c = 0.0
    bytes_c = 0.0
    pb_lens = ctok.pb_lens

    for win_len, slo, lo, hi, s_eff, prepend in my_tasks:
        off = 1 if prepend else 0
        x_np = np.empty((1, win_len), dtype=np.int64)
        if prepend:
            x_np[0, 0] = bos_id
        x_np[0, off:] = toks[slo + lo:slo + hi]
        x_2d = torch.from_numpy(x_np).to(device=dev, dtype=torch.long)
        cu, max_len, pos_ids, doc_keep = M.doc_boundaries_and_pos(x_2d, eos_id=eos_id)
        ids_flat = x_2d.reshape(-1)
        if getattr(model, "is_inkling", False):
            h = model.hidden(ids_flat, cu, max_seqlen=max(1, max_len))
        else:
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
            h = model.hidden(
                ids_flat, cos, sin, doc_keep, cu, max(1, win_len),
                log_pos=log_pos, sink_local=sink_local,
            )

        c_sc = cats_mmap[slo + s_eff:slo + hi]
        arg_rel = np.flatnonzero((c_sc == 6) | (c_sc == 7))
        if len(arg_rel) == 0:
            continue
        cat_arg = c_sc[arg_rel]
        is_s_np = (cat_arg == 6)
        tgt_np = np.asarray(toks[slo + s_eff:slo + hi], dtype=np.int64)[arg_rel]
        pos_np = (s_eff - lo + off - 1) + arg_rel
        pos_t = torch.from_numpy(pos_np).to(device=dev, dtype=torch.long)
        tgt_t = torch.from_numpy(tgt_np).to(device=dev, dtype=torch.long)
        is_s_t = torch.from_numpy(is_s_np).to(device=dev, dtype=torch.bool)
        W_dt = W_head.to(h.dtype)
        eff_b = model.effective_bias() if hasattr(model, "effective_bias") else model.lm_head.bias
        bf_head = eff_b.float() if eff_b is not None else None

        for a in range(0, len(arg_rel), 2048):
            b = min(len(arg_rel), a + 2048)
            h_c = h.index_select(0, pos_t[a:b])
            lg = (h_c @ W_dt.t()).float()
            if bf_head is not None:
                lg = lg + bf_head
            lse = torch.logsumexp(lg, dim=-1)
            tl = lg.gather(1, tgt_t[a:b, None])[:, 0]
            nll_b = (lse - tl).double() / ln2
            sm = is_s_t[a:b]
            if bool(sm.any()):
                bits_s += float(nll_b[sm].sum().item())
            if bool((~sm).any()):
                bits_c += float(nll_b[~sm].sum().item())
        bl = pb_lens[tgt_np]
        bytes_s += float(bl[is_s_np].sum())
        bytes_c += float(bl[~is_s_np].sum())

    if dist.is_initialized() and world > 1:
        acc = torch.tensor([bits_s, bytes_s, bits_c, bytes_c], dtype=torch.float64, device=dev)
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        bits_s, bytes_s, bits_c, bytes_c = [float(acc[k].item()) for k in range(4)]

    bytes_sum = bytes_s + bytes_c
    if bytes_sum <= 0.0:
        return (0.0, 0, 0.0, 0.0) if return_split else (0.0, 0)
    bpb_tot = (bits_s + bits_c) / bytes_sum
    if return_split:
        bpb_s = (bits_s / bytes_s) if bytes_s > 0.0 else 0.0
        bpb_c = (bits_c / bytes_c) if bytes_c > 0.0 else 0.0
        return bpb_tot, int(round(bytes_sum)), bpb_s, bpb_c
    return bpb_tot, int(round(bytes_sum))


@torch.no_grad()
def calibrate_head_temperature(
    model,
    ctok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    eval_docs: list,
    rank: int,
    world: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eval_sink_bos: bool = True,
):
    """Strictly IN-CLOCK 1-pass unseen-repo temperature calibration (`<0.9s` on 8xH100, `0` inference overhead):
    evaluates 13 static temperatures on cached L2 logits and folds `1/tau*` directly into `model.lm_head.weight`.
    """
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    taus = (0.97, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.13, 1.16, 1.20, 1.25, 1.30, 1.38)
    idx_one = taus.index(1.00)
    if not eval_docs:
        return {"enabled": True, "applied": False, "tau": 1.0, "cal_s": 0.0}

    T_ctx = int(model.c["seq_len"])
    eos_id = int(ctok.eos_id)
    bos_id = int(ctok.bos_id)
    eot_id = int(model.c.get("eot_id", -1))
    bos_arg = bos_id if eval_sink_bos else None
    L_win = max(2, T_ctx - (1 if bos_arg is not None else 0))

    win_tasks = []
    for d_i in eval_docs:
        d_i = int(d_i)
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if shi > slo and int(toks[shi - 1]) == eos_id:
            shi -= 1
        n = shi - slo
        if n <= 1:
            continue
        first_id = int(toks[slo])
        for lo, hi, s, prepend in bpb_plan(n, L_win, bos_arg, first_id):
            off = 1 if prepend else 0
            s_eff = max(s, lo + 1 - off)
            if s_eff >= hi:
                continue
            c_sc = cats_mmap[slo + s_eff:slo + hi]
            if not np.any((c_sc == 6) | (c_sc == 7)):
                continue
            win_len = (hi - lo) + off
            win_tasks.append((win_len, slo, lo, hi, s_eff, bool(prepend)))

    if not win_tasks:
        return {"enabled": True, "applied": False, "tau": 1.0, "cal_s": 0.0}

    win_tasks.sort(key=lambda x: -x[0])
    if dev.type != "cuda":
        win_tasks = win_tasks[:max(4, int(world) * 2)]
    rank_loads = [0] * max(1, int(world))
    my_tasks = []
    for task in win_tasks:
        r_min = min(range(len(rank_loads)), key=rank_loads.__getitem__)
        rank_loads[r_min] += task[0] * task[0]
        if r_min == int(rank):
            my_tasks.append(task)

    ln2 = math.log(2.0)
    h_rows = getattr(model, "head_surface_rows", None)
    W_head = LEX.compose_vocab(model.lm_head.weight, h_rows) if h_rows is not None else model.lm_head.weight
    bits_tau = np.zeros(len(taus), dtype=np.float64)
    bytes_tot = 0.0
    bytes_s = 0.0
    bytes_c = 0.0
    bits_s_tau = np.zeros(len(taus), dtype=np.float64)
    bits_c_tau = np.zeros(len(taus), dtype=np.float64)
    pb_lens = ctok.pb_lens

    for win_len, slo, lo, hi, s_eff, prepend in my_tasks:
        off = 1 if prepend else 0
        x_np = np.empty((1, win_len), dtype=np.int64)
        if prepend:
            x_np[0, 0] = bos_id
        x_np[0, off:] = toks[slo + lo:slo + hi]
        x_2d = torch.from_numpy(x_np).to(device=dev, dtype=torch.long)
        cu, max_len, pos_ids, doc_keep = M.doc_boundaries_and_pos(x_2d, eos_id=eos_id)
        ids_flat = x_2d.reshape(-1)
        if getattr(model, "is_inkling", False):
            h = model.hidden(ids_flat, cu, max_seqlen=max(1, max_len))
        else:
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
            h = model.hidden(
                ids_flat, cos, sin, doc_keep, cu, max(1, win_len),
                log_pos=log_pos, sink_local=sink_local,
            )

        c_sc = cats_mmap[slo + s_eff:slo + hi]
        arg_rel = np.flatnonzero((c_sc == 6) | (c_sc == 7))
        if len(arg_rel) == 0:
            continue
        is_s_np = (c_sc[arg_rel] == 6)
        tgt_np = np.asarray(toks[slo + s_eff:slo + hi], dtype=np.int64)[arg_rel]
        pos_np = (s_eff - lo + off - 1) + arg_rel
        pos_t = torch.from_numpy(pos_np).to(device=dev, dtype=torch.long)
        tgt_t = torch.from_numpy(tgt_np).to(device=dev, dtype=torch.long)
        is_s_t = torch.from_numpy(is_s_np).to(device=dev, dtype=torch.bool)
        W_dt = W_head.to(h.dtype)
        eff_b = model.effective_bias() if hasattr(model, "effective_bias") else model.lm_head.bias
        bf_head = eff_b.float() if eff_b is not None else None

        for a in range(0, len(arg_rel), 2048):
            b = min(len(arg_rel), a + 2048)
            h_c = h.index_select(0, pos_t[a:b])
            lg_base = (h_c @ W_dt.t()).float()
            if bf_head is not None:
                lg_base = lg_base + bf_head
            tl_base = lg_base.gather(1, tgt_t[a:b, None])[:, 0]
            sm = is_s_t[a:b]
            has_s = bool(sm.any())
            has_c = bool((~sm).any())
            for ti, tau in enumerate(taus):
                inv_t = 1.0 / float(tau)
                lse = torch.logsumexp(lg_base * inv_t, dim=-1)
                nll_b = (lse - tl_base * inv_t).double() / ln2
                bits_tau[ti] += float(nll_b.sum().item())
                if has_s:
                    bits_s_tau[ti] += float(nll_b[sm].sum().item())
                if has_c:
                    bits_c_tau[ti] += float(nll_b[~sm].sum().item())
        bl = pb_lens[tgt_np]
        bytes_tot += float(bl.sum())
        bytes_s += float(bl[is_s_np].sum())
        bytes_c += float(bl[~is_s_np].sum())

    if dist.is_initialized() and world > 1:
        vec = np.concatenate([bits_tau, bits_s_tau, bits_c_tau, np.array([bytes_tot, bytes_s, bytes_c], dtype=np.float64)])
        acc = torch.from_numpy(vec).to(device=dev, dtype=torch.float64)
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        vec = acc.cpu().numpy()
        K = len(taus)
        bits_tau = vec[:K]
        bits_s_tau = vec[K:2 * K]
        bits_c_tau = vec[2 * K:3 * K]
        bytes_tot, bytes_s, bytes_c = float(vec[3 * K]), float(vec[3 * K + 1]), float(vec[3 * K + 2])

    if bytes_tot <= 0.0:
        return {"enabled": True, "applied": False, "tau": 1.0, "cal_s": round(time.perf_counter() - t0, 2)}

    bpbs = bits_tau / bytes_tot
    base_bpb = float(bpbs[idx_one])
    best_idx = int(np.argmin(bpbs))
    best_bpb = float(bpbs[best_idx])
    best_tau = float(taus[best_idx])
    applied = False
    if best_idx != idx_one and (base_bpb - best_bpb) >= 5e-5:
        model.lm_head.weight.mul_(1.0 / best_tau)
        if getattr(model.lm_head, "bias", None) is not None:
            model.lm_head.bias.mul_(1.0 / best_tau)
        if getattr(model, "_has_head_bias_buf", False) and getattr(model, "head_bias_buf", None) is not None:
            model.head_bias_buf.mul_(1.0 / best_tau)
        applied = True
    else:
        best_idx = idx_one
        best_tau = 1.0
        best_bpb = base_bpb

    info = {
        "enabled": True,
        "applied": bool(applied),
        "tau": round(best_tau, 4),
        "base_bpb": round(base_bpb, 6),
        "post_bpb": round(best_bpb, 6),
        "delta_bpb": round(best_bpb - base_bpb, 6),
        "post_synth_bpb": round(float(bits_s_tau[best_idx] / bytes_s), 6) if bytes_s > 0 else None,
        "post_copy_bpb": round(float(bits_c_tau[best_idx] / bytes_c), 6) if bytes_c > 0 else None,
        "grid_bpb": {f"{taus[i]:.2f}": round(float(bpbs[i]), 6) for i in range(len(taus))},
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return info


@torch.no_grad()
def extract_member_val_logprobs(
    model, ctok, toks: np.ndarray, cats_mmap: np.ndarray, offs: np.ndarray,
    eval_docs: list, rank: int, world: int, rope_cos: torch.Tensor | None, rope_sin: torch.Tensor | None,
    max_window: int = 32768, eval_sink_bos: bool = True, max_rows_per_rank: int = 6144,
):
    """Extracts exact `bpb_plan`-aligned post-calibration `log_softmax` (`[M_loc, V]` float32 on CPU) at `tool_args`
    (`cat in {6,7}`) positions on LPT-sharded `eval_docs` (`0` model reloads needed for OOS ensemble calibration).
    """
    dev = next(model.parameters()).device
    T_ctx = int(model.c.get("seq_len", max_window))
    if dev.type != "cuda":
        T_ctx = min(T_ctx, 512)
        max_rows_per_rank = min(max_rows_per_rank, 128)
    V = ctok.vocab_size
    if not eval_docs:
        empty_lp = torch.zeros((0, V), dtype=torch.float32, device="cpu")
        empty_i64 = torch.zeros((0,), dtype=torch.long, device="cpu")
        empty_f32 = torch.zeros((0,), dtype=torch.float32, device="cpu")
        empty_b = torch.zeros((0,), dtype=torch.bool, device="cpu")
        return empty_lp, empty_i64, empty_f32, empty_b, empty_i64

    eos_val = int(ctok.eos_id)
    bos_val = int(ctok.bos_id)
    bos_arg = bos_val if eval_sink_bos else None
    L_win = max(2, T_ctx - (1 if bos_arg is not None else 0))

    win_tasks = []
    for d_i in eval_docs:
        d_i = int(d_i)
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if shi > slo and int(toks[shi - 1]) == eos_val:
            shi -= 1
        n = shi - slo
        if n <= 1:
            continue
        first_id = int(toks[slo])
        for lo, hi, s, prepend in bpb_plan(n, L_win, bos_arg, first_id):
            off = 1 if prepend else 0
            s_eff = max(s, lo + 1 - off)
            if s_eff >= hi:
                continue
            c_sc = cats_mmap[slo + s_eff : slo + hi]
            if not np.any((c_sc == 6) | (c_sc == 7)):
                continue
            win_len = (hi - lo) + off
            win_tasks.append((win_len, d_i, slo, lo, hi, s_eff, bool(prepend)))

    if not win_tasks:
        empty_lp = torch.zeros((0, V), dtype=torch.float32, device="cpu")
        empty_i64 = torch.zeros((0,), dtype=torch.long, device="cpu")
        empty_f32 = torch.zeros((0,), dtype=torch.float32, device="cpu")
        empty_b = torch.zeros((0,), dtype=torch.bool, device="cpu")
        return empty_lp, empty_i64, empty_f32, empty_b, empty_i64

    win_tasks.sort(key=lambda x: -x[0])
    if dev.type != "cuda":
        win_tasks = win_tasks[: max(4, int(world) * 2)]
    rank_loads = [0] * max(1, int(world))
    my_tasks = []
    for task in win_tasks:
        r_min = min(range(len(rank_loads)), key=rank_loads.__getitem__)
        rank_loads[r_min] += task[0] * task[0]
        if r_min == int(rank):
            my_tasks.append(task)

    is_inkling = isinstance(model, M.Inkling2Mini)
    if (not is_inkling) and (rope_cos is None or rope_cos.shape[0] < T_ctx):
        rope_cos, rope_sin = M.rope_tables(
            T_ctx, max(2, int(model.c["rope_dim"])), float(model.c["rope_theta"]), dev
        )
    if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
        W_head_f = M.LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
    else:
        W_head_f = model.lm_head.weight
    eff_bias = model.effective_bias() if hasattr(model, "effective_bias") else getattr(model.lm_head, "bias", None)
    b_head_f32 = eff_bias.float() if eff_bias is not None else None
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    use_mm_fp32 = (dev.type == "cuda") and hasattr(torch, "mm")
    W_t_cache = {}

    lp_list, tgt_list, bl_list, synth_list, doc_list = [], [], [], [], []
    rows_collected = 0
    for win_len, d_i, slo, lo, hi, s_eff, prepend in my_tasks:
        if rows_collected >= max_rows_per_rank:
            break
        c_sc = cats_mmap[slo + s_eff : slo + hi]
        arg_rel = np.flatnonzero((c_sc == 6) | (c_sc == 7))
        if len(arg_rel) == 0:
            continue
        rem_cap = max_rows_per_rank - rows_collected
        if len(arg_rel) > rem_cap:
            arg_rel = arg_rel[:rem_cap]

        off = 1 if prepend else 0
        x_np = np.empty((1, win_len), dtype=np.int64)
        if prepend:
            x_np[0, 0] = bos_val
        x_np[0, off:] = toks[slo + lo : slo + hi]
        x_2d = torch.from_numpy(x_np).to(device=dev, dtype=torch.long)
        cu, mx, pos_ids, doc_keep = M.doc_boundaries_and_pos(x_2d, eos_id=eos_val)
        ids_flat = x_2d.reshape(-1)
        if is_inkling:
            h = model.hidden(ids_flat, cu, max_seqlen=max(1, mx))
        else:
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            lp_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sk_loc = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
            h = model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, win_len), log_pos=lp_pos, sink_local=sk_loc)

        tgt_np = np.asarray(toks[slo + s_eff : slo + hi], dtype=np.int64)[arg_rel]
        is_s_np = (c_sc[arg_rel] == 6)
        bl_np = ctok.pb_lens[tgt_np].astype(np.float32)
        pos_np = (s_eff - lo + off - 1) + arg_rel
        pos_t = torch.from_numpy(pos_np).to(device=dev, dtype=torch.long)
        h_sub = h.index_select(0, pos_t)
        W_t = W_t_cache.get(h_sub.dtype)
        if W_t is None:
            W_t = W_head_f.to(h_sub.dtype).t().contiguous()
            W_t_cache[h_sub.dtype] = W_t
        M_rows = h_sub.shape[0]
        logits = torch.empty((M_rows, W_t.shape[1]), dtype=torch.float32, device=dev)
        if use_mm_fp32 and h_sub.dtype in (torch.bfloat16, torch.float16):
            torch.mm(h_sub, W_t, out_dtype=torch.float32, out=logits)
        else:
            logits.copy_((h_sub @ W_t).float())
        if b_head_f32 is not None:
            logits.add_(b_head_f32)
        lp_sub = F.log_softmax(logits, dim=-1).cpu()
        lp_list.append(lp_sub)
        tgt_list.append(torch.from_numpy(tgt_np.astype(np.int64, copy=True)))
        bl_list.append(torch.from_numpy(bl_np))
        synth_list.append(torch.from_numpy(is_s_np.copy()))
        doc_list.append(torch.full((M_rows,), int(d_i), dtype=torch.long))
        rows_collected += M_rows

    if not lp_list:
        empty_lp = torch.zeros((0, V), dtype=torch.float32, device="cpu")
        empty_i64 = torch.zeros((0,), dtype=torch.long, device="cpu")
        empty_f32 = torch.zeros((0,), dtype=torch.float32, device="cpu")
        empty_b = torch.zeros((0,), dtype=torch.bool, device="cpu")
        return empty_lp, empty_i64, empty_f32, empty_b, empty_i64
    return (
        torch.cat(lp_list, dim=0),
        torch.cat(tgt_list, dim=0),
        torch.cat(bl_list, dim=0),
        torch.cat(synth_list, dim=0),
        torch.cat(doc_list, dim=0),
    )


@torch.no_grad()
def calibrate_ensemble_oos(
    member_lps: list[torch.Tensor],
    tgt_cpu: torch.Tensor,
    bl_cpu: torch.Tensor,
    synth_cpu: torch.Tensor,
    device: torch.device,
    world: int,
    doc_id_cpu: torch.Tensor | None = None,
):
    """Strictly in-clock 2-fold document-level OOS calibration of `_EnsembleM` `(weights, beta_geo, inv_tau)`
    on unseen-repo `tool_args`. Exact bit-for-bit match to `_EnsembleM.logits` (`ga = sum w_k lp_k`,
    `ma = logsumexp(lp_k + log w_k)`, `out = inv_tau * (beta_geo * ga + (1 - beta_geo) * ma)`),
    with zero per-spec CUDA syncs (`< 0.2s` on 8xH100).
    """
    t0 = time.perf_counter()
    K = len(member_lps)
    unif_w = [round(1.0 / K, 6) for _ in range(K)]
    unif_w[-1] = round(1.0 - sum(unif_w[:-1]), 6)
    default_cal = {"weights": unif_w, "beta_geo": 0.5, "inv_tau": 1.0}
    if K < 2:
        return default_cal, {"enabled": False, "reason": "single_member"}

    loc_ok = (
        len(member_lps) == K
        and all(lp.shape == member_lps[0].shape for lp in member_lps)
        and tgt_cpu.shape[0] == member_lps[0].shape[0]
    )
    ok_t = torch.tensor([1 if loc_ok else 0], dtype=torch.int32, device=device)
    if dist.is_initialized() and world > 1:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    if int(ok_t.item()) == 0:
        return default_cal, {"enabled": True, "applied": False, "reason": "shape_mismatch"}

    M_loc = int(tgt_cpu.shape[0])
    if doc_id_cpu is not None and doc_id_cpu.shape[0] == M_loc:
        f0_cpu = ((doc_id_cpu * 2654435761) & 1) == 0
    else:
        f0_cpu = (torch.arange(M_loc, dtype=torch.long) & 1) == 0
    bytes_f0_loc = float(bl_cpu[f0_cpu].double().sum().item()) if M_loc > 0 else 0.0
    bytes_f1_loc = float(bl_cpu[~f0_cpu].double().sum().item()) if M_loc > 0 else 0.0
    bytes_s_loc = float(bl_cpu[synth_cpu].double().sum().item()) if M_loc > 0 else 0.0
    bytes_c_loc = float(bl_cpu[~synth_cpu].double().sum().item()) if M_loc > 0 else 0.0

    # Build simplex candidates: corners (diagnostic) + interior simplex (selection)
    corners = [[1.0 if j == k else 0.0 for j in range(K)] for k in range(K)]
    interior_w = [list(unif_w)]
    if K == 2:
        for w0 in (0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80):
            cand = [round(w0, 4), round(1.0 - w0, 4)]
            if cand not in interior_w:
                interior_w.append(cand)
    elif K == 3:
        step_grid = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80) if device.type == "cuda" else (0.20, 0.35, 0.50, 0.60)
        for w0 in step_grid:
            for w1 in step_grid:
                w2 = round(1.0 - w0 - w1, 4)
                if w2 >= 0.0999:
                    cand = [round(w0, 4), round(w1, 4), round(max(0.0, w2), 4)]
                    s_c = sum(cand)
                    cand = [round(x / s_c, 6) for x in cand]
                    if cand not in interior_w:
                        interior_w.append(cand)
    betas = (0.0, 0.25, 0.50, 0.75, 1.0) if device.type == "cuda" else (0.0, 0.50, 1.0)

    phase1_specs = []
    for cw in corners:
        phase1_specs.append((cw, 1.0, False))
    for iw in interior_w:
        for bg in betas:
            phase1_specs.append((iw, float(bg), True))

    n_p1 = len(phase1_specs)
    bits_p1_f_gpu = torch.zeros((n_p1, 2), dtype=torch.float64, device=device)
    inv_ln2 = 1.0 / math.log(2.0)
    chunk_rows = 1024 if device.type == "cuda" else 256

    for r0 in range(0, M_loc, chunk_rows):
        r1 = min(M_loc, r0 + chunk_rows)
        m_ch = r1 - r0
        lps_d = [lp[r0:r1].to(device=device, dtype=torch.float32) for lp in member_lps]
        tgt_d = tgt_cpu[r0:r1].to(device=device, dtype=torch.long).unsqueeze(1)
        f0_d = f0_cpu[r0:r1].to(device=device, dtype=torch.float64)
        f1_d = 1.0 - f0_d
        V_cur = lps_d[0].shape[1]
        ga_buf = torch.empty((m_ch, V_cur), dtype=torch.float32, device=device)
        ma_buf = torch.empty((m_ch, V_cur), dtype=torch.float32, device=device)
        tmp_buf = torch.empty((m_ch, V_cur), dtype=torch.float32, device=device)

        cur_w_key = None
        for s_idx, (w_vec, bg, _) in enumerate(phase1_specs):
            w_key = tuple(w_vec)
            if w_key != cur_w_key:
                first = True
                for k_i, wk in enumerate(w_vec):
                    if wk <= 0.0:
                        continue
                    lwk = math.log(max(1e-12, wk))
                    if first:
                        ga_buf.copy_(lps_d[k_i]).mul_(wk)
                        ma_buf.copy_(lps_d[k_i]).add_(lwk)
                        first = False
                    else:
                        ga_buf.add_(lps_d[k_i], alpha=wk)
                        tmp_buf.copy_(lps_d[k_i]).add_(lwk)
                        torch.logaddexp(ma_buf, tmp_buf, out=ma_buf)
                cur_w_key = w_key

            if bg >= 0.999999:
                comb = ga_buf
            elif bg <= 1e-6:
                comb = ma_buf
            else:
                torch.mul(ga_buf, bg, out=tmp_buf)
                tmp_buf.add_(ma_buf, alpha=(1.0 - bg))
                comb = tmp_buf
            lse = torch.logsumexp(comb, dim=-1)
            z_t = comb.gather(1, tgt_d).squeeze(1)
            b_row = (lse - z_t).double() * inv_ln2
            bits_p1_f_gpu[s_idx, 0] += (b_row * f0_d).sum()
            bits_p1_f_gpu[s_idx, 1] += (b_row * f1_d).sum()

    meta_gpu = torch.tensor([bytes_f0_loc, bytes_f1_loc, bytes_s_loc, bytes_c_loc], dtype=torch.float64, device=device)
    vec1_gpu = torch.cat([bits_p1_f_gpu.reshape(-1), meta_gpu], dim=0)
    if dist.is_initialized() and world > 1:
        dist.all_reduce(vec1_gpu, op=dist.ReduceOp.SUM)
    vec1 = vec1_gpu.cpu().numpy()
    bits_p1_f = vec1[: 2 * n_p1].reshape(n_p1, 2)
    bits_p1 = bits_p1_f[:, 0] + bits_p1_f[:, 1]
    bytes_f0, bytes_f1, bytes_s, bytes_c = [float(vec1[2 * n_p1 + j]) for j in range(4)]
    bytes_tot = bytes_f0 + bytes_f1
    if bytes_tot <= 0.0:
        return default_cal, {"enabled": True, "applied": False, "reason": "zero_val_bytes"}

    bpbs_p1 = bits_p1 / bytes_tot
    single_bpbs = [round(float(bpbs_p1[k]), 6) for k in range(K)]

    unif_idx = K
    for s_idx in range(K, n_p1):
        if phase1_specs[s_idx][0] == list(unif_w) and abs(phase1_specs[s_idx][1] - 0.50) < 1e-6:
            unif_idx = s_idx
            break
    unif_bpb = float(bpbs_p1[unif_idx])

    def _pick_reg_best(bpb_arr: np.ndarray) -> int:
        b_idx = unif_idx
        b_obj = float(bpb_arr[unif_idx])
        for s_i in range(K, n_p1):
            w_v, _, sel = phase1_specs[s_i]
            if not sel:
                continue
            l2_p = 2.0e-4 * sum((wk - 1.0 / K) ** 2 for wk in w_v)
            obj_i = float(bpb_arr[s_i]) + l2_p
            if obj_i < b_obj - 1e-6:
                b_obj = obj_i
                b_idx = s_i
        return b_idx

    best_p1_idx = _pick_reg_best(bpbs_p1)
    best_w = list(phase1_specs[best_p1_idx][0])
    best_bg = float(phase1_specs[best_p1_idx][1])
    cv_oos_bpb = None
    cv_shrunk = False
    if bytes_f0 > 0.0 and bytes_f1 > 0.0:
        idx_f0 = _pick_reg_best(bits_p1_f[:, 0] / bytes_f0)
        idx_f1 = _pick_reg_best(bits_p1_f[:, 1] / bytes_f1)
        cv_oos_bpb = float((bits_p1_f[idx_f0, 1] + bits_p1_f[idx_f1, 0]) / bytes_tot)
        if cv_oos_bpb > unif_bpb + 2e-5 and best_p1_idx != unif_idx:
            best_w = [round(0.5 * bw + 0.5 * uw, 6) for bw, uw in zip(best_w, unif_w)]
            s_bw = sum(best_w)
            best_w = [round(x / s_bw, 6) for x in best_w]
            best_bg = round(0.5 * best_bg + 0.25, 4)
            cv_shrunk = True
    p1_bpb = float(bpbs_p1[best_p1_idx])

    # Phase 2: fine `inv_tau` grid on `(best_w, best_bg)`
    inv_taus = (0.94, 0.97, 0.99, 1.00, 1.01, 1.03, 1.05, 1.08, 1.12)
    idx_tau1 = inv_taus.index(1.00)
    n_p2 = len(inv_taus)
    acc_p2_gpu = torch.zeros((4, n_p2), dtype=torch.float64, device=device)

    for r0 in range(0, M_loc, chunk_rows):
        r1 = min(M_loc, r0 + chunk_rows)
        m_ch = r1 - r0
        lps_d = [lp[r0:r1].to(device=device, dtype=torch.float32) for lp in member_lps]
        tgt_d = tgt_cpu[r0:r1].to(device=device, dtype=torch.long).unsqueeze(1)
        is_s_d = synth_cpu[r0:r1].to(device=device, dtype=torch.float64)
        is_c_d = 1.0 - is_s_d
        f0_d = f0_cpu[r0:r1].to(device=device, dtype=torch.float64)
        f1_d = 1.0 - f0_d
        V_cur = lps_d[0].shape[1]
        ga_buf = torch.empty((m_ch, V_cur), dtype=torch.float32, device=device)
        ma_buf = torch.empty((m_ch, V_cur), dtype=torch.float32, device=device)
        tmp_buf = torch.empty((m_ch, V_cur), dtype=torch.float32, device=device)
        first = True
        for k_i, wk in enumerate(best_w):
            if wk <= 0.0:
                continue
            lwk = math.log(max(1e-12, wk))
            if first:
                ga_buf.copy_(lps_d[k_i]).mul_(wk)
                ma_buf.copy_(lps_d[k_i]).add_(lwk)
                first = False
            else:
                ga_buf.add_(lps_d[k_i], alpha=wk)
                tmp_buf.copy_(lps_d[k_i]).add_(lwk)
                torch.logaddexp(ma_buf, tmp_buf, out=ma_buf)
        if best_bg >= 0.999999:
            base_comb = ga_buf
        elif best_bg <= 1e-6:
            base_comb = ma_buf
        else:
            base_comb = best_bg * ga_buf + (1.0 - best_bg) * ma_buf
        z_t_base = base_comb.gather(1, tgt_d).squeeze(1)
        for t_i, itau in enumerate(inv_taus):
            lse = torch.logsumexp(base_comb * itau, dim=-1)
            b_row = (lse - z_t_base * itau).double() * inv_ln2
            acc_p2_gpu[0, t_i] += (b_row * f0_d).sum()
            acc_p2_gpu[1, t_i] += (b_row * f1_d).sum()
            acc_p2_gpu[2, t_i] += (b_row * is_s_d).sum()
            acc_p2_gpu[3, t_i] += (b_row * is_c_d).sum()

    if dist.is_initialized() and world > 1:
        dist.all_reduce(acc_p2_gpu, op=dist.ReduceOp.SUM)
    acc_p2 = acc_p2_gpu.cpu().numpy()
    bits_p2_f0, bits_p2_f1, bits_s_p2, bits_c_p2 = acc_p2[0], acc_p2[1], acc_p2[2], acc_p2[3]
    bits_p2 = bits_p2_f0 + bits_p2_f1

    bpbs_p2 = bits_p2 / bytes_tot
    best_t_idx = int(np.argmin(bpbs_p2))
    tau_cv_ok = True
    if bytes_f0 > 0.0 and bytes_f1 > 0.0:
        t_f0 = int(np.argmin(bits_p2_f0 / bytes_f0))
        t_f1 = int(np.argmin(bits_p2_f1 / bytes_f1))
        cv_tau_bpb = float((bits_p2_f1[t_f0] + bits_p2_f0[t_f1]) / bytes_tot)
        tau_cv_ok = cv_tau_bpb <= float(bpbs_p2[idx_tau1]) + 1e-5
    if best_t_idx != idx_tau1 and tau_cv_ok and (float(bpbs_p2[idx_tau1]) - float(bpbs_p2[best_t_idx])) >= 3e-5:
        best_inv_tau = float(inv_taus[best_t_idx])
        final_bpb = float(bpbs_p2[best_t_idx])
    else:
        best_t_idx = idx_tau1
        best_inv_tau = 1.0
        final_bpb = float(bpbs_p2[idx_tau1])

    cal_dict = {
        "weights": [round(float(x), 6) for x in best_w],
        "beta_geo": round(float(best_bg), 4),
        "inv_tau": round(float(best_inv_tau), 4),
    }
    ens_info = {
        "enabled": True,
        "applied": True,
        "num_members": K,
        "single_member_bpb": single_bpbs,
        "best_single_bpb": round(min(single_bpbs), 6),
        "uniform_half_bpb": round(unif_bpb, 6),
        "cv_oos_bpb": round(cv_oos_bpb, 6) if cv_oos_bpb is not None else None,
        "cv_shrunk": bool(cv_shrunk),
        "phase1_bpb": round(p1_bpb, 6),
        "final_ens_bpb": round(final_bpb, 6),
        "gain_vs_best_single": round(final_bpb - min(single_bpbs), 6),
        "gain_vs_uniform": round(final_bpb - unif_bpb, 6),
        "synth_bpb": round(float(bits_s_p2[best_t_idx] / bytes_s), 6) if bytes_s > 0 else None,
        "copy_bpb": round(float(bits_c_p2[best_t_idx] / bytes_c), 6) if bytes_c > 0 else None,
        "calibration": cal_dict,
        "val_bytes": int(round(bytes_tot)),
        "cal_s": round(time.perf_counter() - t0, 3),
    }
    return cal_dict, ens_info


def resolve_member_specs(args) -> list[dict]:
    """Resolves `K=1` CLI architecture or `K>=2` cross-family member presets (`Inkling2Mini` + `MHGAU`)."""
    K = max(1, int(args.num_members))
    smoke = os.environ.get("NANOTB_SMOKE_SMALL") == "1"
    if K == 1:
        is_ink_single = str(args.arch).lower() in ("inkling_2_mini", "inkling", "inkling2")
        if smoke and is_ink_single:
            return [
                {
                    "name": f"single_{args.arch}",
                    "arch": "inkling_2_mini",
                    "layers": 4,
                    "hidden": 64,
                    "mlp_dim": 128,
                    "heads": 4,
                    "kv_heads": 2,
                    "head_dim": 16,
                    "rope_dim": 8,
                    "window_schedule": "",
                    "loop_num_passes": int(args.loop_num_passes),
                    "loop_start": 2,
                    "loop_end": 4,
                    "sliding_window_size": 64,
                    "sliding_window_every_n": 2,
                    "full_attn_offset": int(args.full_attn_offset),
                    "full_attn_layers": [2],
                    "n_layers_per_attn_res_block": 2,
                    "rel_extent": 64,
                    "sconv_kernel_size": int(args.sconv_kernel_size),
                    "lr_mult": float(args.lr_mult),
                    "stage3_double": False,
                    "seed": int(args.seed),
                    "budget_frac": 1.0,
                }
            ]
        return [
            {
                "name": f"single_{args.arch}",
                "arch": str(args.arch).lower(),
                "layers": int(args.layers),
                "hidden": int(args.hidden),
                "mlp_dim": int(args.mlp_dim),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "head_dim": int(args.head_dim),
                "rope_dim": int(args.rope_dim),
                "window_schedule": str(args.window_schedule),
                "loop_num_passes": int(args.loop_num_passes),
                "loop_start": int(args.loop_start),
                "loop_end": int(args.loop_end),
                "sliding_window_size": int(args.sliding_window_size),
                "sliding_window_every_n": int(args.sliding_window_every_n),
                "full_attn_offset": int(args.full_attn_offset),
                "full_attn_layers": [],
                "n_layers_per_attn_res_block": int(args.n_layers_per_attn_res_block),
                "rel_extent": int(args.rel_extent),
                "sconv_kernel_size": int(args.sconv_kernel_size),
                "lr_mult": float(args.lr_mult),
                "stage3_double": (False if is_ink_single else bool(args.stage3_double)),
                "seed": int(args.seed),
                "budget_frac": 1.0,
            }
        ]

    presets = {
        "inkling16_1024": {
            "arch": "inkling_2_mini",
            "layers": 4 if smoke else 16,
            "hidden": 64 if smoke else 1024,
            "mlp_dim": 128 if smoke else 3072,
            "heads": 4 if smoke else 16,
            "kv_heads": 2 if smoke else 4,
            "head_dim": 16 if smoke else 64,
            "rope_dim": 8 if smoke else 32,
            "window_schedule": "",
            "loop_num_passes": 1,
            "loop_start": 2 if smoke else 4,
            "loop_end": 4 if smoke else 12,
            "sliding_window_size": 64 if smoke else 1024,
            "sliding_window_every_n": 2 if smoke else 4,
            "full_attn_offset": -1,
            "full_attn_layers": [2] if smoke else [4, 8, 12],
            "n_layers_per_attn_res_block": 2 if smoke else 4,
            "rel_extent": 64 if smoke else 1024,
            "sconv_kernel_size": 4,
            "lr_mult": 0.88,
            "stage3_double": False,
            "seed_offset": 10007,
        },
        "inkling18_1024": {
            "arch": "inkling_2_mini",
            "layers": 6 if smoke else 18,
            "hidden": 64 if smoke else 1024,
            "mlp_dim": 128 if smoke else 3072,
            "heads": 4 if smoke else 16,
            "kv_heads": 2 if smoke else 4,
            "head_dim": 16 if smoke else 64,
            "rope_dim": 8 if smoke else 32,
            "window_schedule": "",
            "loop_num_passes": 1,
            "loop_start": 2 if smoke else 3,
            "loop_end": 4 if smoke else 15,
            "sliding_window_size": 64 if smoke else 1024,
            "sliding_window_every_n": 3 if smoke else 6,
            "full_attn_offset": 2 if smoke else 3,
            "full_attn_layers": [2, 4] if smoke else [],
            "n_layers_per_attn_res_block": 2 if smoke else 3,
            "rel_extent": 64 if smoke else 1024,
            "sconv_kernel_size": 4,
            "lr_mult": 0.85,
            "stage3_double": False,
            "seed_offset": 0,
        },
        "inkling24_1024": {
            "arch": "inkling_2_mini",
            "layers": 6 if smoke else 24,
            "hidden": 64 if smoke else 1024,
            "mlp_dim": 128 if smoke else 3072,
            "heads": 4 if smoke else 16,
            "kv_heads": 2 if smoke else 4,
            "head_dim": 16 if smoke else 64,
            "rope_dim": 8 if smoke else 32,
            "window_schedule": "",
            "loop_num_passes": 1,
            "loop_start": 2 if smoke else 3,
            "loop_end": 4 if smoke else 21,
            "sliding_window_size": 64 if smoke else 1024,
            "sliding_window_every_n": 3 if smoke else 6,
            "full_attn_offset": 2 if smoke else 3,
            "full_attn_layers": [2, 4] if smoke else [],
            "n_layers_per_attn_res_block": 2 if smoke else 3,
            "rel_extent": 64 if smoke else 1024,
            "sconv_kernel_size": 4,
            "lr_mult": 0.82,
            "stage3_double": False,
            "seed_offset": 0,
        },
        "deep24_mhgau": {
            "arch": "mhgau",
            "layers": 4 if smoke else 24,
            "hidden": 64 if smoke else 1024,
            "mlp_dim": 128 if smoke else 2560,
            "heads": 4 if smoke else 16,
            "kv_heads": 4 if smoke else 16,
            "head_dim": 16 if smoke else 64,
            "rope_dim": 8 if smoke else 32,
            "window_schedule": "64,-1" if smoke else "1024,2048,4096,2048,8192,-1",
            "loop_num_passes": 1,
            "loop_start": 3,
            "loop_end": 21,
            "sliding_window_size": 1024,
            "sliding_window_every_n": 6,
            "full_attn_offset": -1,
            "full_attn_layers": [],
            "n_layers_per_attn_res_block": 3,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "lr_mult": 0.85,
            "stage3_double": False,
            "seed_offset": 20011,
        },
        "mid20_mhgau": {
            "arch": "mhgau",
            "layers": 4 if smoke else 20,
            "hidden": 64 if smoke else 1024,
            "mlp_dim": 160 if smoke else 3072,
            "heads": 4 if smoke else 16,
            "kv_heads": 4 if smoke else 16,
            "head_dim": 16 if smoke else 64,
            "rope_dim": 8 if smoke else 32,
            "window_schedule": "64,-1" if smoke else "1024,2048,4096,2048,-1",
            "loop_num_passes": 1,
            "loop_start": 4,
            "loop_end": 16,
            "sliding_window_size": 1024,
            "sliding_window_every_n": 5,
            "n_layers_per_attn_res_block": 4,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "lr_mult": 0.88,
            "stage3_double": False,
            "seed_offset": 20011,
        },
        "wide16_mhgau": {
            "arch": "mhgau",
            "layers": 2 if smoke else 16,
            "hidden": 96 if smoke else 1280,
            "mlp_dim": 192 if smoke else 3072,
            "heads": 6 if smoke else 20,
            "kv_heads": 6 if smoke else 20,
            "head_dim": 16 if smoke else 64,
            "rope_dim": 8 if smoke else 32,
            "window_schedule": "64,-1" if smoke else "1024,2048,4096,-1",
            "loop_num_passes": 1,
            "loop_start": 4,
            "loop_end": 12,
            "sliding_window_size": 1024,
            "sliding_window_every_n": 4,
            "n_layers_per_attn_res_block": 4,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "lr_mult": 0.90,
            "stage3_double": False,
            "seed_offset": 20011,
        },
    }

    raw_names = [s.strip() for s in str(args.member_specs).split(",") if s.strip()]
    default_cycle = ["inkling18_1024", "inkling16_1024", "deep24_mhgau"]
    while len(raw_names) < K:
        raw_names.append(default_cycle[len(raw_names) % len(default_cycle)])
    raw_names = raw_names[:K]

    if args.member_budget_fracs:
        fracs = [max(0.05, float(x.strip())) for x in str(args.member_budget_fracs).split(",") if x.strip()]
        while len(fracs) < K:
            fracs.append(1.0 / K)
        fracs = fracs[:K]
    elif K == 3:
        fracs = [0.36, 0.34, 0.30]
    elif K == 2:
        fracs = [0.52, 0.48]
    else:
        fracs = [1.0 / K] * K
    f_sum = sum(fracs)
    fracs = [x / f_sum for x in fracs]

    out_specs = []
    for m_i, nm in enumerate(raw_names):
        if nm not in presets:
            raise ValueError(f"Unknown member preset '{nm}'; valid={sorted(presets)}")
        p = dict(presets[nm])
        p["name"] = f"m{m_i}_{nm}"
        p["seed"] = int(args.seed) + int(p.pop("seed_offset", 10007 * m_i))
        p["budget_frac"] = float(fracs[m_i])
        out_specs.append(p)
    return out_specs


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    extra_proc = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        try:
            (
                tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
                toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes, end_us,
                repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
            ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        except BaseException:
            if rank == 0:
                tb_setup = traceback.format_exc()
                print(f"[setup rank0 error]\n{tb_setup}", flush=True)
                try:
                    os.makedirs(args.out, exist_ok=True)
                    rf_err = os.path.join(args.out, "_setup_ready.json")
                    rf_tmp = rf_err + f".err.{os.getpid()}"
                    with open(rf_tmp, "w", encoding="utf-8") as f_re:
                        json.dump({"ts": time.time(), "error": tb_setup}, f_re)
                    os.replace(rf_tmp, rf_err)
                except Exception:
                    pass
            raise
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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`aux_hold_docs` + `val_eval_docs`) + Selection Plan
        need_val_holdout = bool(args.ema_enable or args.temp_cal or int(args.num_members) > 1)
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        if smoke_small:
            k_aux_hold = 0
            k_val_eval = min(4, max(2, len(offs) // 32)) if need_val_holdout else 0
            k_seen_eval = min(4, max(2, len(offs) // 32)) if int(args.seen_eval_docs) > 0 else 0
        else:
            k_aux_hold = 0
            k_val_eval = int(args.val_eval_docs) if need_val_holdout else 0
            k_seen_eval = int(args.seen_eval_docs)

        n_src_docs = len(src_offs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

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

                aux_hold_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_aux_hold, k_val_eval, args.seed, args.seq_len
                )
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    fix_sampler_inversion=bool(args.fix_sampler_inversion),
                )
                seen_eval_docs = pick_seen_eval_docs(
                    offs, p_inc, train_excl_set, val_eval_docs, k_seen_eval, args.seed + 555
                )
                excl_repos = sorted({
                    str(active_meta[1][int(d_i)])
                    for d_i in train_excl_set
                    if 0 <= int(d_i) < len(active_meta[1]) and active_meta[1][int(d_i)]
                })
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_aux_hold"] = len(aux_hold_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                sel_stats["n_seen_eval"] = len(seen_eval_docs)
                plan_pkg = (
                    "ok",
                    shard_of, n_prompts, eff_shards, aux_hold_docs, val_eval_docs, seen_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending), excl_repos,
                )
            except BaseException:
                tb_plan = traceback.format_exc()
                print(f"[plan_pkg rank0 error]\n{tb_plan}", flush=True)
                plan_pkg = ("error", tb_plan)
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg[0] == "error":
            raise RuntimeError(f"Rank-0 selection plan failed:\n{plan_pkg[1]}")
        (
            _,
            shard_of, n_prompts, eff_shards, aux_hold_docs, val_eval_docs, seen_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending, excl_repos,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        holdout_docs = val_eval_docs

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        # 4b. Async Background `DSIR-Extra` Discovery + Reservoir Sampling + Tokenization (`0.00s` GPU wait!)
        extra_root = (
            os.path.join(args.data, "train", "extra")
            if os.path.isdir(os.path.join(args.data, "train"))
            else os.path.join(args.data, "extra")
        )
        extra_out_dir = os.path.join(retok_tmp_dir, "dsir_extra")
        extra_ready_path = os.path.join(extra_out_dir, "extra_ready.json")
        extra_pending = False
        extra_bundle = None
        extra_info = {"mode": str(args.extra_mode), "enabled": (str(args.extra_mode) != "none"), "attached": False}
        if str(args.extra_mode) != "none":
            if rank == 0:
                try:
                    if os.path.isdir(extra_root):
                        os.makedirs(extra_out_dir, exist_ok=True)
                        elig_doc_pos = [i for i in range(len(offs)) if i not in train_excl_set]
                        if not elig_doc_pos:
                            elig_doc_pos = list(range(len(offs)))
                        rng_prof = np.random.default_rng((args.seed, 4242))
                        prof_pick = (
                            rng_prof.choice(elig_doc_pos, size=min(128, len(elig_doc_pos)), replace=False)
                            if len(elig_doc_pos) > 0
                            else []
                        )
                        BOS_STR = "<|begin_of_text|>"
                        prof_texts = []
                        for p_i in prof_pick:
                            s_d = int(doc_indices[int(p_i)])
                            body_txt = src_dec.decode_body(src_toks, int(src_offs[s_d, 0]), int(src_offs[s_d, 1]))[0]
                            prof_texts.append(body_txt if body_txt.startswith(BOS_STR) else (BOS_STR + body_txt))
                        tgt_profile = DE.build_target_profile(prof_texts)
                        eff_ex_toks = (
                            min(int(args.extra_target_tokens), max(500_000, args.max_steps * args.batch * args.seq_len * 2))
                            if 0 < args.max_steps <= 16
                            else int(args.extra_target_tokens)
                        )
                        n_cpu_r0 = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
                        ex_workers = max(2, min(int(args.extra_workers), max(2, n_cpu_r0 // 2)))
                        excl_crcs_path = ""
                        pcrcs_file = os.path.join(retok_tmp_dir, "prompt_crcs.npy")
                        if os.path.isfile(pcrcs_file):
                            pcrcs_all = np.load(pcrcs_file)
                            res_meta_r0 = active_meta[0] if isinstance(active_meta, tuple) and len(active_meta) >= 1 else None
                            excl_crc_vals = set()
                            for d_i in range(len(pcrcs_all)):
                                c_v = int(pcrcs_all[d_i])
                                if c_v == 0:
                                    continue
                                # Exclude all holdout prompts (0% eval leak) + prompts already solved (resolved=1)
                                # in primary /data/train, while preserving resolved=0-only prompts for rescue!
                                is_res1_tr = (
                                    (int(res_meta_r0[d_i]) == 1)
                                    if (res_meta_r0 is not None and d_i < len(res_meta_r0) and int(res_meta_r0[d_i]) >= 0)
                                    else (float(p_inc[d_i]) >= 0.50 if d_i < len(p_inc) else True)
                                )
                                if (d_i in train_excl_set) or is_res1_tr:
                                    excl_crc_vals.add(c_v)
                            excl_crcs_path = os.path.join(extra_out_dir, "excl_prompt_crcs.npy")
                            np.save(excl_crcs_path, np.asarray(sorted(excl_crc_vals), dtype=np.uint32))
                        ex_cfg = {
                            "extra_root": extra_root,
                            "ctok_json_path": os.path.join(args.out, "custom_tok.json"),
                            "tgt_profile": tgt_profile,
                            "exclude_repos_list": excl_repos,
                            "exclude_prompt_crcs_path": excl_crcs_path,
                            "out_dir": extra_out_dir,
                            "extra_mode": str(args.extra_mode),
                            "target_tokens": int(eff_ex_toks),
                            "seed": int(args.seed) + 1337,
                            "num_workers": int(ex_workers),
                            "max_js_score": float(args.extra_max_js),
                            "temp": float(args.extra_temp),
                            "max_scan_s": float(args.extra_max_scan_s),
                        }
                        ex_cfg_path = os.path.join(extra_out_dir, "extra_worker_cfg.json")
                        with open(ex_cfg_path, "w", encoding="utf-8") as f_ec:
                            json.dump(ex_cfg, f_ec)
                        ex_env = dict(os.environ)
                        ex_env["CUDA_VISIBLE_DEVICES"] = ""
                        ex_env["OMP_NUM_THREADS"] = "1"
                        extra_proc = subprocess.Popen(
                            [sys.executable, os.path.join(HERE, "dsir_extra.py"), ex_cfg_path],
                            env=ex_env,
                        )
                        ex_launch_pkg = ("launched", int(eff_ex_toks), int(ex_workers), None)
                    else:
                        ex_launch_pkg = ("no_dir", 0, 0, None)
                except BaseException:
                    tb_ex = traceback.format_exc()
                    print(f"[dsir_extra launch error]\n{tb_ex}", flush=True)
                    ex_launch_pkg = ("failed", 0, 0, tb_ex)
            else:
                ex_launch_pkg = None
            if use_ddp:
                ex_l_list = [ex_launch_pkg]
                dist.broadcast_object_list(ex_l_list, src=0)
                ex_launch_pkg = ex_l_list[0]
            if ex_launch_pkg[0] == "launched":
                extra_pending = True
                extra_info["target_tokens"] = ex_launch_pkg[1]
                extra_info["workers"] = ex_launch_pkg[2]
            else:
                extra_info["launch_status"] = ex_launch_pkg[0]
                if ex_launch_pkg[3]:
                    extra_info["launch_err"] = ex_launch_pkg[3]

        # Free raw setup arrays across all ranks before Step 1 (`RECENT_FAILURES.md N6` & `N7(b)` safe)
        src_toks = None
        src_offs = None
        src_dec = None
        repo_fb_list = None
        gc.collect()

        # 5. Shared Cross-Family / Single-Model Constants, LUTs & Spec 8.2 Clock Initialization
        member_specs = resolve_member_specs(args)
        K_ens = len(member_specs)
        is_ensemble = K_ens > 1
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())

        if args.use_surface_emb and (args.use_in_surface or args.use_surf_head):
            spec_set = {
                int(ctok.token_to_id(s))
                for s in CANONICAL_SPECIALS
                if ctok.token_to_id(s) is not None
            }
            for mid in getattr(ctok, "system_macros", {}).values():
                spec_set.add(int(mid))
            spec_ids = sorted(spec_set)
            s_rows_shared = LEX.surface_rows(ctok.pb, tagger.canon_lut, spec_ids).to(device=device)
        else:
            s_rows_shared = None

        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        # 16-Category LUTs (`0..9` primary + `10:ex_tc_reply`, `11:ex_synth_near`, `12:ex_synth_far`, `13:alien_sys`)
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        ex_tc_w = float(args.pdlw_tc_scale) * w_tc_shell
        ex_sn_w = float(args.pdlw_synth_near)
        ex_sf_w = float(args.pdlw_synth_far)
        w_dead_lut = torch.tensor(
            [
                args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                ex_tc_w, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, ex_sn_w, ex_sf_w, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w,
                0.0, 0.60, 0.25, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            (
                [
                    True, False, True, True, False, False, False, False, True, False,
                    False, False, False, False, False, False,
                ]
                if args.ctx_only_conj
                else (
                    [
                        True, False, True, True, True, True, True, True, True, True,
                        False, True, True, False, False, False,
                    ]
                    if args.ctx_homo_conj
                    else [
                        True, False, True, True, False, False, True, True, True, True,
                        False, True, True, False, False, False,
                    ]
                )
            ),
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else float(anneal_min)
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        mem_milestones = set()
        if args.mem_curve_milestones:
            for tok_m in str(args.mem_curve_milestones).split(","):
                tok_m = tok_m.strip()
                if tok_m:
                    val_m = int(tok_m)
                    if val_m > 0:
                        mem_milestones.add(val_m)
        if int(args.equal_step_eval) > 0:
            mem_milestones.add(int(args.equal_step_eval))

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        est_mem_curve_s = (1.3 * len(mem_milestones)) if (args.max_steps == 0 and len(val_eval_docs) > 0) else 0.0

        saved_member_entries = []
        member_summaries = []
        ens_lp_cache = []
        ens_tgt_local = None
        ens_bl_local = None
        ens_synth_local = None
        ens_doc_local = None
        ens_cal_docs = None
        ens_cal_dict = {"weights": [1.0], "beta_geo": 0.5, "inv_tau": 1.0}
        ens_cal_info = {"enabled": is_ensemble, "applied": False}
        shared_args_prior_buf = None
        shared_ex_arrays = None
        win_prop_eff = float(args.window_prop_alpha)
        prim_arg_cs = build_arg_block_prefix(cats_mmap) if win_prop_eff >= 0.0 else None
        global_clock_go = True
        total_steps_grand = 0
        total_tokens_grand = 0
        prim_tokens_grand = 0
        extra_tokens_grand = 0

        for m_idx, mspec in enumerate(member_specs):
            if not global_clock_go:
                break
            m_name = str(mspec["name"])
            m_arch = str(mspec["arch"]).lower()
            is_inkling = m_arch in ("inkling_2_mini", "inkling", "inkling2")
            m_layers = int(mspec["layers"])
            m_hidden = int(mspec["hidden"])
            m_mlp = int(mspec["mlp_dim"])
            m_heads = int(mspec["heads"])
            m_kv_heads = int(mspec["kv_heads"])
            m_head_dim = int(mspec["head_dim"])
            m_rope_dim = int(mspec["rope_dim"])
            m_lr_mult = float(mspec["lr_mult"])
            m_stage3_double = bool(mspec["stage3_double"])
            m_seed = int(mspec["seed"])

            torch.manual_seed(m_seed)
            np.random.seed(m_seed & 0xFFFFFFFF)
            if m_idx >= 1:
                meta_pending = False
                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=m_seed + 777)

            est_act_64k_gib = (
                float(m_layers)
                * float(4 * m_hidden + 2 * m_mlp)
                * 65536.0
                * 3.5
                / float(1 << 30)
            )
            if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
                if T_final <= 32768:
                    T1 = max(128, T_final // 2)
                    B1 = B_final * 2
                    T2 = T_final
                    B2 = B_final
                    if is_inkling or (not m_stage3_double) or m_layers >= 20 or est_act_64k_gib >= 38.0:
                        stages = [
                            (T1, B1, float(args.stage1_end)),
                            (T2, B2, 2.0),
                        ]
                    else:
                        T3 = T_final
                        B3 = B_final * 2
                        stages = [
                            (T1, B1, float(args.stage1_end)),
                            (T2, B2, float(args.stage2_end)),
                            (T3, B3, 2.0),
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

            win_sched_str = str(mspec.get("window_schedule", ""))
            win_sched = [int(x.strip()) for x in win_sched_str.split(",") if x.strip()] if win_sched_str else None
            layer_windows = []
            if is_inkling:
                from inkling_trunk import is_inkling_layer_sliding
                sw_ev = max(1, int(mspec["sliding_window_every_n"]))
                sw_sz = int(mspec["sliding_window_size"])
                f_off = int(mspec.get("full_attn_offset", args.full_attn_offset))
                f_lyrs = list(mspec.get("full_attn_layers", ()))
                for l_i in range(m_layers):
                    is_sl = is_inkling_layer_sliding(l_i, m_layers, sw_ev, f_off, f_lyrs)
                    layer_windows.append(sw_sz if is_sl else -1)
            else:
                for l_i in range(m_layers):
                    if win_sched:
                        w_raw = int(win_sched[l_i % len(win_sched)])
                        layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                    else:
                        pat = args.window_pattern.upper()
                        is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                        layer_windows.append(-1 if is_long else int(args.short_window))

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    eval_sink_bos=bool(args.eval_sink_bos),
                    layer_windows=layer_windows,
                    arg_block_cs=prim_arg_cs,
                    window_prop_alpha=win_prop_eff,
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            # 6. Build Member Architecture (`Inkling2Mini` 1-Pass or `MHGAU` Hybrid)
            if is_inkling:
                want_fourier = bool(args.attn_fourier)
                f_near = int(args.fourier_near)
                f_nfreq = int(args.fourier_nfreq)
                if want_fourier and device.type == "cuda":
                    from inkling_attn_fourier import configure_verified_fourier_attn
                    ok_f, f_info = configure_verified_fourier_attn(
                        device, H=m_heads, KV=m_kv_heads, HD=m_head_dim, DR=int(args.d_rel),
                        near=f_near, nfreq=f_nfreq, rel_ext=int(mspec.get("rel_extent", args.rel_extent)),
                        window=int(mspec["sliding_window_size"]),
                    )
                    if use_ddp and world > 1:
                        ok_t = torch.tensor([1 if ok_f else 0], device=device, dtype=torch.int32)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                        ok_f = bool(ok_t.item() == 1)
                    want_fourier = ok_f
                    if rank == 0:
                        print(f"[inkling_fourier_gate {m_name}] enabled={want_fourier} info={f_info}", flush=True)
                mcfg = dict(
                    M.INKLING_CONFIG,
                    arch="inkling_2_mini",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eval_sink_bos=bool(args.eval_sink_bos),
                    seq_len=T_final,
                    layers=m_layers,
                    hidden=m_hidden,
                    inter=m_mlp,
                    mlp_dim=m_mlp,
                    heads=m_heads,
                    kv_heads=m_kv_heads,
                    head_dim=m_head_dim,
                    d_rel=int(args.d_rel),
                    rel_extent=int(mspec.get("rel_extent", args.rel_extent)),
                    sliding_window_size=int(mspec["sliding_window_size"]),
                    sliding_window_every_n=int(mspec["sliding_window_every_n"]),
                    full_attn_offset=int(mspec.get("full_attn_offset", args.full_attn_offset)),
                    full_attn_layers=list(mspec.get("full_attn_layers", ())),
                    n_layers_per_attn_res_block=int(mspec["n_layers_per_attn_res_block"]),
                    loop_start=int(mspec["loop_start"]),
                    loop_end=int(mspec["loop_end"]),
                    loop_num_passes=int(mspec["loop_num_passes"]),
                    sconv_kernel_size=int(mspec["sconv_kernel_size"]),
                    checkpoint_loop=bool(args.checkpoint_loop),
                    attn_sublayer_scale=float(args.attn_sublayer_scale),
                    mlp_sublayer_scale=float(args.mlp_sublayer_scale),
                    use_boundary_msar=bool(args.use_boundary_msar),
                    attn_fourier=bool(want_fourier),
                    fourier_near=f_near,
                    fourier_nfreq=f_nfreq,
                )
                model = M.Inkling2Mini(mcfg).to(device)
                model.reset_parameters(m_seed)
                if device.type == "cuda":
                    tot_gib = torch.cuda.get_device_properties(device).total_memory / float(1 << 30)
                    if tot_gib <= 66.0 and m_layers >= 22:
                        model._force_ckpt_loop = True
                    if not want_fourier:
                        try:
                            from inkling_attn_fused import configure_verified_inkling_attn
                            ink_attn_info = configure_verified_inkling_attn(
                                device, H=m_heads, KV=m_kv_heads, HD=m_head_dim, DR=int(args.d_rel)
                            )
                            if rank == 0:
                                print(f"[inkling_attn_gate {m_name}] {ink_attn_info}", flush=True)
                        except Exception as ex_ink_gate:
                            if rank == 0:
                                print(f"[inkling_attn_gate {m_name}] fallback={ex_ink_gate}", flush=True)
                if args.compile and device.type == "cuda":
                    model.compile_blocks()
                fa3_glob = fa3_win = bool(M.TK._HAS_TRITON)
            else:
                mcfg = dict(
                    M.CONFIG,
                    arch="mhgau",
                    vocab=ctok.vocab_size,
                    bos_id=ctok.bos_id,
                    eos_id=ctok.eos_id,
                    eot_id=eot_id,
                    eval_sink_bos=bool(args.eval_sink_bos),
                    layers=m_layers,
                    hidden=m_hidden,
                    mlp_dim=m_mlp,
                    heads=m_heads,
                    kv_heads=m_kv_heads,
                    gate_groups=args.gate_groups,
                    head_dim=m_head_dim,
                    rope_dim=m_rope_dim,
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
                    s_iso_init=float(args.s_iso_init),
                    ctw0_diag_init=float(args.ctw0_diag_init),
                    ctw0_bias_init=float(args.ctw0_bias_init),
                    holo_gammas=holo_gammas,
                    atom_init=float(args.atom_init),
                    use_mlp_x0=bool(args.use_mlp_x0),
                    mlp_x0_init=float(args.mlp_x0_init),
                    use_k_ro_bias=bool(args.use_k_ro_bias),
                )
                model = M.MHGAU(mcfg).to(device)
                model.reset_parameters(m_seed)
                _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

            if s_rows_shared is not None:
                model.set_surface_rows(
                    s_rows_shared,
                    use_in_surface=bool(args.use_in_surface),
                    use_surf_head=bool(args.use_surf_head),
                )
                if args.use_in_surface and model.surface_rows is not None:
                    LEX.zero_non_owner_(model.embed.weight, model.surface_rows)
                if args.use_surf_head and model.head_surface_rows is not None:
                    LEX.zero_non_owner_(model.lm_head.weight, model.head_surface_rows)

            smem_ok = CK.select_verified_dense_ce(bool(args.smem_ce), ctok.vocab_size, m_hidden, device)
            warm_zero_bias = (
                torch.zeros(ctok.vocab_size, dtype=torch.float32, device=device)
                if float(args.args_prior_alpha) > 0.0
                else None
            )

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                head_row_eq=float(args.head_row_eq),
                wd_emb=float(args.wd_emb),
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, max(2, m_rope_dim), args.rope_theta, device)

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
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, is_warmup: bool = False,
            ):
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, g_tgt = batch_tuple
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
                w_tot = w_lut_cur.index_select(0, cat_idx) * g_tgt.to(torch.float32) * vf
                a_mask = (
                    (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9) | (cat_tgt == 11) | (cat_tgt == 12)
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

                opt.zero_grads()
                if mtp_flat_buf is not None:
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                head_works.clear()

                if is_inkling:
                    h = model.hidden(ids, cu, max_seqlen=max(1, int(mx)))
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
                if do_prof:
                    ev1.record()

                h_ce = (
                    F.dropout(h, p=float(args.head_dropout), training=True)
                    if (float(args.head_dropout) > 0.0 and lr_cur > 0.0 and t_frac_cur < 0.90)
                    else h
                )
                eff_hb = warm_zero_bias if (is_warmup and warm_zero_bias is not None) else model.effective_bias()
                loss_main = CK.FusedDenseBF16CE.apply(
                    h_ce, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, float(args.z_loss), eff_hb,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        with torch.no_grad():
                            e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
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
                        with torch.no_grad():
                            e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                            e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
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

                if (not is_inkling) and (not use_direct_leaf):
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

                if is_warmup or lr_cur <= 0.0:
                    fb_trunk_cur = 1.0
                    fb_head_cur = 1.0
                else:
                    prog_fb = wsd_lr_integral_progress(t_frac_cur, args.wsd_decay, args.min_lr_frac)
                    fb_trunk_cur = float(args.fball_trunk) ** prog_fb if float(args.fball_trunk) != 1.0 else 1.0
                    fb_head_cur = float(args.fball_head) ** prog_fb if float(args.fball_head) != 1.0 else 1.0

                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                    fball_trunk=fb_trunk_cur, fball_head=fb_head_cur,
                )
                if args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(args.ema_start):
                    opt.update_ema(float(args.ema_decay))
                if (
                    args.pema_enable
                    and lr_cur > 0.0
                    and (not is_warmup)
                    and t_frac_cur >= float(args.pema_start)
                    and (opt.t % max(1, int(args.pema_every)) == 0)
                ):
                    opt.update_pema(t_frac_cur, gamma=float(args.pema_gamma))

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                            grp["weight_decay"] = mtp_opt.defaults["weight_decay"] * (mtp_lr / max(1e-12, peak_mtp_lr))
                        mtp_opt.step()

                if do_prof:
                    ev4.record()
                    ev4.synchronize()
                    print(
                        f"[prof_cuda_events {m_name} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if (not is_inkling) and (not use_direct_leaf):
                    opt.sync_fp32_to_model()
                return loss_main, st

            # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (CPU clones per N1)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, offs, end_us, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    eval_sink_bos=bool(args.eval_sink_bos),
                    causal_ground_ramp=bool(args.causal_ground_ramp),
                    ground_ramp_toks=int(args.ground_ramp_toks),
                    ground_min_scale=float(args.ground_min_scale),
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, is_warmup=True)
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

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            # Compute synchronized per-member clock budget (`m_budget_s` / `step_budget_s`)
            if rank == 0:
                tw_vec = torch.tensor(
                    [time.perf_counter() - t_wall0, float(clock.total())],
                    dtype=torch.float32, device=device,
                )
            else:
                tw_vec = torch.zeros(2, dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_vec, src=0)
            wall_so_far = float(tw_vec[0].item())
            clk_m_start = float(tw_vec[1].item())

            rem_frac_sum = sum(float(s["budget_frac"]) for s in member_specs[m_idx:])
            rel_frac = float(mspec["budget_frac"]) / max(1e-6, rem_frac_sum)
            rem_raw_clk = max(0.0, raw_budget_s - clk_m_start)
            if args.target_train_wall > 0.0:
                rem_wall_tot = max(
                    30.0,
                    float(args.target_train_wall)
                    - wall_so_far
                    - 8.5 * (K_ens - m_idx)
                    - (est_mem_curve_s if m_idx == 0 else 0.0),
                )
                m_avail_s = min(rem_raw_clk, rem_wall_tot)
            else:
                m_avail_s = rem_raw_clk
            budget_s = (m_avail_s * rel_frac) if math.isfinite(m_avail_s) else m_avail_s
            ens_lp_reserve_s = (3.5 if is_ensemble else 0.0) + (3.0 if (is_ensemble and m_idx == K_ens - 1) else 0.0)
            post_cal_reserve_s = (4.0 if args.ema_enable else 0.0) + (2.5 if args.temp_cal else 0.0) + ens_lp_reserve_s
            step_budget_s = max(8.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s

            extra_epoch_cache = {}

            def _make_extra_pack_fn(ex_offs_arr: np.ndarray, seed_base: int = m_seed, ex_arg_cs: np.ndarray = None):
                ex_sh = np.arange(len(ex_offs_arr), dtype=np.uint64) * np.uint64(2654435761)

                def _ex_pack(T_stage: int, ex_ep: int):
                    cw = min(int(args.ctx_warmup), T_stage // 4)
                    rng_ex = np.random.default_rng((int(seed_base) + 5151, int(T_stage), int(ex_ep)))
                    s_idx = rng_ex.permutation(len(ex_offs_arr))
                    all_b = build_eval_aligned_bins(
                        ex_offs_arr, T_stage, s_idx,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        sess_hashes=ex_sh, ctx_warmup=cw, epoch=ex_ep,
                        eval_sink_bos=bool(args.eval_sink_bos),
                        arg_block_cs=ex_arg_cs,
                        window_prop_alpha=win_prop_eff,
                    )
                    if not all_b:
                        all_b = [[(-1, 0, min(T_stage, int(ex_offs_arr[-1, 1]) if len(ex_offs_arr) else T_stage), 0)]]
                    sh_b = [0, len(all_b)]
                    return all_b, sh_b, compute_bin_costs(
                        all_b, T_stage, offs=ex_offs_arr,
                        eval_sink_bos=bool(args.eval_sink_bos), layer_windows=layer_windows,
                    )

                return _ex_pack

            def _cur_prim_ep_toks() -> float:
                if (T_final, 0) in epoch_cache:
                    return float(len(epoch_cache[(T_final, 0)][0])) * float(T_final)
                return float(max(1, len(offs) - len(train_excl_set))) * 32000.0

            def _eff_extra_p_max(t_f_cur: float, dt_cur_s: float, prim_done_cur: float, bt_cur: float) -> float:
                if 0 < int(args.max_steps) <= 32 or not math.isfinite(step_budget_s):
                    return float(args.extra_p_max)
                rem_s_cur = max(0.0, float(step_budget_s) - float(t_f_cur) * float(step_budget_s))
                rem_toks_cur = rem_s_cur * (float(bt_cur) / max(1e-4, float(dt_cur_s)))
                return compute_epoch_capped_p_max(
                    t_f_cur,
                    rem_toks_cur,
                    prim_done_cur,
                    _cur_prim_ep_toks(),
                    float(args.extra_p_max),
                    float(args.extra_min_prim_epochs),
                    float(args.extra_cool_start),
                    float(args.extra_cool_end),
                )

            cur_extra_p_max = float(args.extra_p_max)
            extra_bundle = None
            if shared_ex_arrays is not None:
                ex_toks_mm, ex_cats_mm, ex_offs_arr, _, ex_arg_cs = shared_ex_arrays
                est_dt0 = 0.52 if is_inkling else 0.24
                bt0 = float(stages[0][0] * stages[0][1])
                cur_extra_p_max = _eff_extra_p_max(0.0, est_dt0, 0.0, bt0)
                dt_ex0 = (
                    (1.0 / float(max(1, args.max_steps)))
                    if args.max_steps > 0
                    else (est_dt0 / max(1.0, step_budget_s))
                )
                extra_bundle = {
                    "ready": True,
                    "toks": ex_toks_mm,
                    "cats": ex_cats_mm,
                    "offs": ex_offs_arr,
                    "cache": extra_epoch_cache,
                    "pack_fn": _make_extra_pack_fn(ex_offs_arr, m_seed, ex_arg_cs),
                    "start_ep": 0,
                    "start_frac": 0.0,
                    "mix_step_init": 0,
                    "sched_t_anchor": 0.0,
                    "sched": (
                        0.0, float(dt_ex0), float(cur_extra_p_max),
                        float(args.extra_cool_start), float(args.extra_cool_end),
                    ),
                }

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = StageLoader(
                toks, cats_mmap, offs, end_us, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                eval_sink_bos=bool(args.eval_sink_bos),
                causal_ground_ramp=bool(args.causal_ground_ramp),
                ground_ramp_toks=int(args.ground_ramp_toks),
                ground_min_scale=float(args.ground_min_scale),
                extra_bundle=extra_bundle,
            )
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[member {m_idx+1}/{K_ens} {m_name} ({m_arch})] wall={wall_so_far:.1f}s clk_start={clk_m_start:.1f}s "
                    f"m_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s "
                    f"L={m_layers} D={m_hidden} M={m_mlp} H={m_heads}/{m_kv_heads} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) smem_ce={smem_ok}(chunk={ce_chunk_eff}) "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} ex_preattached={extra_bundle is not None}",
                    flush=True,
                )

            # 8. Clocked Speedrun Training Loop + In-Clock EMA, TempCal & OOS Cross-Family Ensemble Calibration
            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            prim_tokens_total = 0
            extra_tokens_total = 0
            stage_log = []
            mem_curve_log = []
            ctrl_t = torch.zeros(2, dtype=torch.float32, device=device)
            elapsed_s = 0.0
            avg_dt = 0.25 if is_inkling else 0.12
            last_sync_step = 0
            last_sync_tot = 0.0
            finalized_in_clock = False
            ema_info = {"enabled": bool(args.ema_enable), "used_ema": False, "best_arm": "raw"}
            temp_info = {"enabled": bool(args.temp_cal), "applied": False, "tau": 1.0}
            eq_step_info = {}
            raw_step_cap_s = max(8.0, rem_raw_clk - post_cal_reserve_s) if math.isfinite(raw_budget_s) else raw_budget_s

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if step == 1 and float(args.args_prior_alpha) > 0.0:
                    if shared_args_prior_buf is None:
                        t_pr0 = time.perf_counter()
                        V_pr = int(ctok.vocab_size)
                        eos_pr = int(ctok.eos_id)
                        cnt_loc = np.zeros(V_pr, dtype=np.float64)
                        n_docs_tot = len(offs)
                        tr_docs_pr = [d_p for d_p in range(n_docs_tot) if d_p not in train_excl_set]
                        max_pr_docs = len(tr_docs_pr) if device.type == "cuda" else min(len(tr_docs_pr), 256)
                        use_repo_sqrt = bool(args.args_prior_repo_sqrt)
                        doc_pr_w = None
                        if use_repo_sqrt and len(tr_docs_pr) > 0:
                            cur_rids = getattr(resampler_box[0], "repo_ids", repo_ids)
                            max_rid = int(np.max(cur_rids)) if (cur_rids is not None and len(cur_rids) > 0) else -1
                            repo_tok_sum = np.zeros(max(0, max_rid + 1), dtype=np.float64)
                            if max_rid >= 0:
                                for d_p in tr_docs_pr:
                                    r_i = int(cur_rids[d_p])
                                    if r_i >= 0:
                                        repo_tok_sum[r_i] += max(0, int(offs[d_p, 1]) - int(offs[d_p, 0]))
                            doc_pr_w = np.ones(n_docs_tot, dtype=np.float64)
                            for d_p in tr_docs_pr:
                                r_i = int(cur_rids[d_p]) if (cur_rids is not None and d_p < len(cur_rids)) else -1
                                denom_r = repo_tok_sum[r_i] if (r_i >= 0 and r_i < len(repo_tok_sum)) else float(max(1, int(offs[d_p, 1]) - int(offs[d_p, 0])))
                                doc_pr_w[d_p] = 1.0 / math.sqrt(max(1.0, float(denom_r)))
                        if max_pr_docs > 0:
                            stride_pr = max(1, len(tr_docs_pr) // max_pr_docs)
                            sub_pr = tr_docs_pr if stride_pr == 1 else tr_docs_pr[::stride_pr][:max_pr_docs]
                            for d_p in sub_pr[rank::world]:
                                sp_lo, sp_hi = int(offs[d_p, 0]), int(offs[d_p, 1])
                                if sp_hi <= sp_lo:
                                    continue
                                c_sp = cats_mmap[sp_lo:sp_hi]
                                m_sp = (
                                    (c_sp == 6) | (c_sp == 7) | (c_sp == 9) | (c_sp == 11) | (c_sp == 12)
                                )
                                if np.any(m_sp):
                                    t_sp = np.asarray(toks[sp_lo:sp_hi][m_sp], dtype=np.int64)
                                    if eos_pr >= 0:
                                        t_sp = t_sp[t_sp != eos_pr]
                                    if len(t_sp) > 0:
                                        w_dp = float(doc_pr_w[d_p]) if doc_pr_w is not None else 1.0
                                        cnt_loc += w_dp * np.bincount(t_sp, minlength=V_pr)[:V_pr]
                        cnt_t = torch.from_numpy(cnt_loc).to(device=device, dtype=torch.float64)
                        if use_ddp and world > 1:
                            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
                        tot_pr = float(cnt_t.sum().item())
                        if tot_pr > 0.0:
                            mpt_pr = max(0.5, float(args.args_prior_mpt))
                            al_pr = float(args.args_prior_alpha)
                            sc_pr = cnt_t * (mpt_pr * float(V_pr) / tot_pr)
                            log_p = al_pr * torch.log(sc_pr + 1.0)
                            log_p = (log_p - torch.logsumexp(log_p, dim=0)).to(dtype=torch.float32)
                            shared_args_prior_buf = log_p
                            if rank == 0:
                                print(
                                    f"[args_lse0_prior] alpha={al_pr:.2f} mpt={mpt_pr:.1f} repo_sqrt={int(use_repo_sqrt)} "
                                    f"docs={max_pr_docs:,} eff_mass={tot_pr:.2f} min={float(log_p.min()):.2f} "
                                    f"max={float(log_p.max()):.2f} dt={time.perf_counter()-t_pr0:.3f}s",
                                    flush=True,
                                )
                    if shared_args_prior_buf is not None:
                        model.set_head_bias_buf(shared_args_prior_buf)

                if args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                    est_tot = elapsed_s + avg_dt
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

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

                near_raw_end = (args.max_steps == 0) and math.isfinite(raw_step_cap_s) and ((est_tot + avg_dt) >= raw_step_cap_s)
                should_finalize_now = (not finalized_in_clock) and (
                    (args.max_steps > 0 and step >= args.max_steps)
                    or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
                    or near_raw_end
                )
                if should_finalize_now:
                    model.eval()
                    use_sph = bool(args.sphere_swa)
                    use_ebos = bool(args.eval_sink_bos)
                    cal_docs_use = ens_cal_docs if (is_ensemble and ens_cal_docs is not None) else val_eval_docs
                    opt.sync_fp32_to_model(mode="raw", sphere_swa=False)
                    has_ema_cands = getattr(opt, "_ema_steps", 0) > 0
                    has_pema_cand = bool(args.pema_enable and getattr(opt, "_pema_steps", 0) > 0)
                    if (args.ema_enable or args.pema_enable) and (has_ema_cands or has_pema_cand) and len(cal_docs_use) > 0:
                        t_ema0 = time.perf_counter()
                        bpb_raw, val_b = eval_trunk_bpb(
                            model, ctok, toks, cats_mmap, offs, cal_docs_use, rank, world,
                            rope_cos, rope_sin, eval_sink_bos=use_ebos,
                        )
                        arm_bpbs = {"raw": round(bpb_raw, 6)}
                        best_arm = "raw"
                        best_bpb = bpb_raw
                        cand_arms = []
                        if has_pema_cand:
                            cand_arms.append("pema")
                        if args.ema_enable and has_ema_cands:
                            cand_arms.extend(["ema_fast", "swa_50", "swa_70", "swa_wide", "blend_50"])
                        for arm_m in cand_arms:
                            opt.sync_fp32_to_model(mode=arm_m, sphere_swa=use_sph)
                            bpb_m, _ = eval_trunk_bpb(
                                model, ctok, toks, cats_mmap, offs, cal_docs_use, rank, world,
                                rope_cos, rope_sin, eval_sink_bos=use_ebos,
                            )
                            arm_bpbs[arm_m] = round(bpb_m, 6)
                            if val_b > 0 and bpb_m < best_bpb - 1e-5:
                                best_bpb = bpb_m
                                best_arm = arm_m
                        opt.sync_fp32_to_model(mode=best_arm, sphere_swa=use_sph)
                        best_bpb, val_b, best_synth_bpb, best_copy_bpb = eval_trunk_bpb(
                            model, ctok, toks, cats_mmap, offs, cal_docs_use, rank, world,
                            rope_cos, rope_sin, eval_sink_bos=use_ebos, return_split=True,
                        )
                        seen_bpb, seen_b = (
                            eval_trunk_bpb(
                                model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world,
                                rope_cos, rope_sin, eval_sink_bos=use_ebos,
                            )
                            if len(seen_eval_docs) > 0
                            else (0.0, 0)
                        )
                        ema_info = {
                            "enabled": True,
                            "sphere_swa": use_sph,
                            "used_ema": (best_arm != "raw"),
                            "best_arm": best_arm,
                            "ema_steps": int(getattr(opt, "_ema_steps", 0)),
                            "swa_steps": int(getattr(opt, "_swa_steps", 0)),
                            "pema_steps": int(getattr(opt, "_pema_steps", 0)),
                            "arms_bpb": arm_bpbs,
                            "raw_bpb": round(bpb_raw, 6),
                            "unseen_bpb": round(best_bpb, 6),
                            "synth_bpb": round(best_synth_bpb, 6),
                            "copy_bpb": round(best_copy_bpb, 6),
                            "seen_bpb": round(seen_bpb, 6) if seen_b > 0 else None,
                            "mem_gap_bpb": round(best_bpb - seen_bpb, 6) if seen_b > 0 else None,
                            "delta_bpb": round(best_bpb - bpb_raw, 6),
                            "val_bytes": int(val_b),
                            "seen_bytes": int(seen_b),
                            "eval_s": round(time.perf_counter() - t_ema0, 2),
                        }
                        if rank == 0:
                            print(f"[ema_select {m_name}] {ema_info}", flush=True)

                    model.fold_surface_rows()
                    if args.temp_cal and len(cal_docs_use) > 0:
                        temp_info = calibrate_head_temperature(
                            model, ctok, toks, cats_mmap, offs, cal_docs_use, rank, world,
                            rope_cos, rope_sin, eval_sink_bos=use_ebos,
                        )
                        if rank == 0:
                            print(f"[temp_cal {m_name}] {temp_info}", flush=True)

                    if is_ensemble and len(cal_docs_use) > 0:
                        if ens_cal_docs is None:
                            ens_cal_docs = list(cal_docs_use)
                        lp_m, tgt_m, bl_m, synth_m, doc_m = extract_member_val_logprobs(
                            model, ctok, toks, cats_mmap, offs, ens_cal_docs, rank, world,
                            rope_cos, rope_sin, eval_sink_bos=use_ebos,
                        )
                        ens_lp_cache.append(lp_m)
                        if ens_tgt_local is None:
                            ens_tgt_local = tgt_m
                            ens_bl_local = bl_m
                            ens_synth_local = synth_m
                            ens_doc_local = doc_m
                        is_last_ens_member = (m_idx == K_ens - 1) or near_raw_end
                        if len(ens_lp_cache) >= 2 and is_last_ens_member:
                            ens_cal_dict, ens_cal_info = calibrate_ensemble_oos(
                                ens_lp_cache, ens_tgt_local, ens_bl_local, ens_synth_local,
                                device, world, doc_id_cpu=ens_doc_local,
                            )
                            if rank == 0:
                                print(f"[ens_cal] {ens_cal_info}", flush=True)

                    finalized_in_clock = True

                go = clock.stop()
                if not go:
                    global_clock_go = False

                if (
                    m_idx == 0
                    and step in mem_milestones
                    and not finalized_in_clock
                    and len(val_eval_docs) > 0
                ):
                    t_eq0 = time.perf_counter()
                    model.eval()
                    use_sph_eq = bool(args.sphere_swa)
                    use_ebos_eq = bool(args.eval_sink_bos)
                    opt.sync_fp32_to_model(mode="raw", sphere_swa=False)
                    eq_raw_u, eq_vb, eq_synth, eq_copy = eval_trunk_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                        rope_cos, rope_sin, eval_sink_bos=use_ebos_eq, return_split=True,
                    )
                    eq_best_u = eq_raw_u
                    eq_arm = "raw"
                    if args.ema_enable and getattr(opt, "_ema_steps", 0) > 0:
                        opt.sync_fp32_to_model(mode="swa_wide", sphere_swa=use_sph_eq)
                        eq_bl_u, _, eq_bl_s, eq_bl_c = eval_trunk_bpb(
                            model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                            rope_cos, rope_sin, eval_sink_bos=use_ebos_eq, return_split=True,
                        )
                        if eq_vb > 0 and eq_bl_u < eq_raw_u:
                            eq_best_u = eq_bl_u
                            eq_synth = eq_bl_s
                            eq_copy = eq_bl_c
                            eq_arm = "swa_wide"
                        else:
                            opt.sync_fp32_to_model(mode="raw", sphere_swa=False)
                    eq_seen, eq_sb = (
                        eval_trunk_bpb(
                            model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world,
                            rope_cos, rope_sin, eval_sink_bos=use_ebos_eq,
                        )
                        if len(seen_eval_docs) > 0
                        else (0.0, 0)
                    )
                    opt.sync_fp32_to_model(mode="raw", sphere_swa=False)
                    model.train()
                    prim_now = prim_tokens_total + loader.prim_steps_consumed * cur_B * cur_T
                    ex_now = extra_tokens_total + loader.extra_steps_consumed * cur_B * cur_T
                    rec_mc = {
                        "step": int(step),
                        "tokens": int(total_tokens),
                        "prim_tokens": int(prim_now),
                        "extra_tokens": int(ex_now),
                        "prim_passes_est": round(float(prim_now) / max(1.0, float(len(toks))), 3),
                        "arm": eq_arm,
                        "raw_unseen_bpb": round(eq_raw_u, 6),
                        "unseen_bpb": round(eq_best_u, 6),
                        "synth_bpb": round(eq_synth, 6),
                        "copy_bpb": round(eq_copy, 6),
                        "seen_bpb": round(eq_seen, 6) if eq_sb > 0 else None,
                        "mem_gap_bpb": round(eq_best_u - eq_seen, 6) if eq_sb > 0 else None,
                        "eval_s": round(time.perf_counter() - t_eq0, 2),
                    }
                    mem_curve_log.append(rec_mc)
                    if int(args.equal_step_eval) > 0 and step == int(args.equal_step_eval):
                        eq_step_info = rec_mc
                    if rank == 0:
                        print(f"[mem_curve] {rec_mc}", flush=True)

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or should_finalize_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
                )
                ex_ready_sig = False
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = max(0.0, float(clock.total()) - clk_m_start)
                        ctrl_t[1] = 1.0 if (extra_pending and os.path.isfile(extra_ready_path)) else 0.0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t[0].item())
                    ex_ready_sig = bool(float(ctrl_t[1].item()) > 0.5)
                    if step > last_sync_step and not should_finalize_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                # Synchronized 1-time `DSIR-Extra` hot-attach (`00:45`/`01:20 UTC` rank-0 try/except + fallback broadcast)
                if extra_pending and ex_ready_sig and not finalized_in_clock and go:
                    if rank == 0:
                        try:
                            with open(extra_ready_path, "r", encoding="utf-8") as f_er:
                                ex_meta = json.load(f_er)
                            if extra_proc is not None:
                                try:
                                    extra_proc.wait(timeout=1.0)
                                except Exception:
                                    pass
                            if bool(ex_meta.get("ok", False)) and int(ex_meta.get("total_tokens", 0)) > 0:
                                ex_hs_pkg = ("ready", ex_meta)
                            else:
                                ex_hs_pkg = ("failed", ex_meta)
                        except BaseException:
                            tb_ex_hs = traceback.format_exc()
                            print(f"[dsir_extra attach rank0 error]\n{tb_ex_hs}", flush=True)
                            ex_hs_pkg = ("failed", {"ok": False, "error": tb_ex_hs})
                    else:
                        ex_hs_pkg = None
                    if use_ddp:
                        ex_hs_list = [ex_hs_pkg]
                        dist.broadcast_object_list(ex_hs_list, src=0)
                        ex_hs_pkg = ex_hs_list[0]
                    extra_pending = False
                    if ex_hs_pkg[0] == "ready":
                        try:
                            ex_meta = ex_hs_pkg[1]
                            ex_n_toks = int(ex_meta["total_tokens"])
                            ex_toks_mm = np.memmap(
                                os.path.join(extra_out_dir, "extra_toks.u16"), dtype=np.uint16, mode="r", shape=(ex_n_toks,)
                            )
                            ex_cats_mm = np.memmap(
                                os.path.join(extra_out_dir, "extra_cats.u8"), dtype=np.uint8, mode="r", shape=(ex_n_toks,)
                            )
                            ex_offs_arr = np.load(os.path.join(extra_out_dir, "extra_offs.npy"))
                            ex_arg_cs = build_arg_block_prefix(ex_cats_mm) if win_prop_eff >= 0.0 else None
                            shared_ex_arrays = (ex_toks_mm, ex_cats_mm, ex_offs_arr, ex_meta, ex_arg_cs)
                            ex_pack_fn = _make_extra_pack_fn(ex_offs_arr, m_seed, ex_arg_cs)
                            t0_ex = (
                                (step / float(max(1, args.max_steps)))
                                if args.max_steps > 0
                                else (elapsed_s / max(1.0, step_budget_s))
                            )
                            dt_ex = (
                                (1.0 / float(max(1, args.max_steps)))
                                if args.max_steps > 0
                                else (avg_dt / max(1.0, step_budget_s))
                            )
                            prim_tokens_total += loader.prim_steps_consumed * cur_B * cur_T
                            extra_tokens_total += loader.extra_steps_consumed * cur_B * cur_T
                            cur_extra_p_max = _eff_extra_p_max(
                                t0_ex, avg_dt, float(prim_tokens_total), float(cur_B * cur_T)
                            )
                            extra_bundle = {
                                "ready": True,
                                "toks": ex_toks_mm,
                                "cats": ex_cats_mm,
                                "offs": ex_offs_arr,
                                "cache": extra_epoch_cache,
                                "pack_fn": ex_pack_fn,
                                "start_ep": 0,
                                "start_frac": 0.0,
                                "mix_step_init": 0,
                                "sched_t_anchor": float(t0_ex),
                                "sched": (
                                    float(t0_ex), float(dt_ex), float(cur_extra_p_max),
                                    float(args.extra_cool_start), float(args.extra_cool_end),
                                ),
                            }
                            loader.attach_extra(extra_bundle)
                            extra_info.update(ex_meta)
                            extra_info["attached"] = True
                            extra_info["attach_step"] = int(step)
                            extra_info["attach_clock_s"] = round(float(elapsed_s), 2)
                            extra_info["p_max_eff_init"] = round(float(cur_extra_p_max), 4)
                            if rank == 0:
                                print(
                                    f"[dsir_extra attached {m_name}] step={step} t={elapsed_s:.2f}s "
                                    f"docs={ex_meta.get('n_docs')} toks={ex_n_toks/1e6:.1f}M "
                                    f"p_max_eff={cur_extra_p_max:.3f} bg_wall={ex_meta.get('wall_s')}s sel={ex_meta.get('selected')}",
                                    flush=True,
                                )
                        except BaseException:
                            tb_ex_mm = traceback.format_exc()
                            print(f"[dsir_extra memmap error r={rank}]\n{tb_ex_mm}", flush=True)
                            extra_bundle = None
                            extra_info["attached"] = False
                            extra_info["memmap_err"] = tb_ex_mm
                    else:
                        extra_info["attached"] = False
                        extra_info["fail_meta"] = ex_hs_pkg[1]
                        if rank == 0:
                            print(f"[dsir_extra skipped] meta={ex_hs_pkg[1]}", flush=True)

                # Synchronized live `StageLoader` wall-clock + runtime primary-epoch cap waypoint update
                if (
                    near_boundary
                    and loader._ex_ready
                    and not finalized_in_clock
                    and not should_finalize_now
                    and go
                    and (stage_steps == 8 or step % 16 == 0)
                ):
                    t_sync = (
                        (step / float(max(1, args.max_steps)))
                        if args.max_steps > 0
                        else (elapsed_s / max(1.0, step_budget_s))
                    )
                    dt_sync = (
                        (1.0 / float(max(1, args.max_steps)))
                        if args.max_steps > 0
                        else (avg_dt / max(1.0, step_budget_s))
                    )
                    if stage_steps >= 8:
                        prim_done_sync = float(prim_tokens_total + loader.prim_steps_consumed * cur_B * cur_T)
                        cur_extra_p_max = _eff_extra_p_max(
                            t_sync, avg_dt, prim_done_sync, float(cur_B * cur_T)
                        )
                    wp_horizon = loader.RING_DEPTH + 1
                    loader.schedule_extra_waypoint(
                        loader.mix_steps_consumed + wp_horizon,
                        t_sync + (wp_horizon + 1) * dt_sync,
                        dt_sync,
                        cur_extra_p_max,
                        float(args.extra_cool_start),
                        float(args.extra_cool_end),
                    )

                if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = float(clock.total())
                    m_tot_r0 = max(0.0, tot_r0 - clk_m_start)
                    stg_dt = max(1e-6, m_tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    m_tag = f"[{m_idx+1}/{K_ens} {m_name}] " if is_ensemble else ""
                    print(
                        f"{m_tag}step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={m_tot_r0:6.1f}s(tot={tot_r0:6.1f}s) step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"pex={loader.last_p_extra:.2f} gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
                if finalized_in_clock or not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                    prim_tokens_total += loader.prim_steps_consumed * cur_B * cur_T
                    extra_tokens_total += loader.extra_steps_consumed * cur_B * cur_T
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
                            ctrl_t[0] = max(0.0, float(clock.total()) - clk_m_start)
                            ctrl_t[1] = 0.0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t[0].item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, step_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state()
                        ex_ep_next, ex_frac_next = loader.extra_cursor_state()
                        ex_mix_next = int(loader.mix_steps_consumed)
                        prim_tokens_total += loader.prim_steps_consumed * cur_B * cur_T
                        extra_tokens_total += loader.extra_steps_consumed * cur_B * cur_T
                        prev_bt = float(cur_T * cur_B)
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

                        if m_idx == 0 and (meta_pending or (int(args.test_force_r0_hotswap_err) and cur_stage_idx == 0)):
                            if rank == 0:
                                try:
                                    if int(args.test_force_r0_hotswap_err):
                                        raise RuntimeError("synthetic_r0_hotswap_err_test")
                                    raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                    still_running = (meta_err2 == "running")
                                    if raw_m2 is not None:
                                        act_m2 = _slice_raw_meta(raw_m2)
                                        fit2, val2, excl2 = split_and_guard_holdout_docs(
                                            offs, act_m2, prompt_hashes, k_aux_hold, k_val_eval,
                                            args.seed, args.seq_len, prev_fit=aux_hold_docs, prev_val=val_eval_docs,
                                        )
                                        p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                            offs, act_m2, prompt_hashes, excl2,
                                            T=args.seq_len,
                                            one_win_per_sess=bool(args.one_win_per_sess),
                                            tier_a_frac=args.tier_a_frac,
                                            repo_alpha=args.repo_alpha,
                                            res0_rel=args.res0_rel,
                                            dup_rel=args.dup_rel,
                                            fix_sampler_inversion=bool(args.fix_sampler_inversion),
                                        )
                                        seen2 = pick_seen_eval_docs(
                                            offs, p_inc2, excl2, val2, k_seen_eval, args.seed + 555
                                        )
                                        sel_stats2["meta_hotswapped"] = True
                                        sel_stats2["n_aux_hold"] = len(fit2)
                                        sel_stats2["n_val_eval"] = len(val2)
                                        sel_stats2["n_seen_eval"] = len(seen2)
                                        hs_pkg = ("swapped", fit2, val2, seen2, sorted(excl2), p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2)
                                    elif still_running:
                                        hs_pkg = ("running", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                    else:
                                        hs_pkg = ("failed", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                except BaseException:
                                    tb_hs = traceback.format_exc()
                                    print(f"[meta_hotswap rank0 error]\n{tb_hs}", flush=True)
                                    hs_pkg = ("failed", None, None, None, None, None, None, None, 0.0, tb_hs)
                            else:
                                hs_pkg = None
                            if use_ddp:
                                hs_list = [hs_pkg]
                                dist.broadcast_object_list(hs_list, src=0)
                                hs_pkg = hs_list[0]
                            if hs_pkg[0] == "swapped":
                                meta_pending = False
                                _, aux_hold_docs, val_eval_docs, seen_eval_docs, excl2_l, p_inc, repo_ids, sel_stats, meta_s, meta_err = hs_pkg
                                train_excl_set = set(excl2_l)
                                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=m_seed + 777)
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
                        if extra_bundle is not None and extra_bundle.get("ready", False):
                            dt_stg_s = avg_dt * (float(cur_T * cur_B) / max(1.0, prev_bt))
                            dt_stg = (
                                (1.0 / float(max(1, args.max_steps)))
                                if args.max_steps > 0
                                else (dt_stg_s / max(1.0, step_budget_s))
                            )
                            cur_extra_p_max = _eff_extra_p_max(
                                t_frac_next, dt_stg_s, float(prim_tokens_total), float(cur_T * cur_B)
                            )
                            extra_bundle = dict(extra_bundle)
                            extra_bundle["start_ep"] = int(ex_ep_next)
                            extra_bundle["start_frac"] = float(ex_frac_next)
                            extra_bundle["mix_step_init"] = int(ex_mix_next)
                            extra_bundle["sched_t_anchor"] = float(t_frac_next)
                            extra_bundle["sched"] = (
                                float(t_frac_next - ex_mix_next * dt_stg), float(dt_stg),
                                float(cur_extra_p_max), float(args.extra_cool_start), float(args.extra_cool_end),
                            )
                        loader = StageLoader(
                            toks, cats_mmap, offs, end_us, cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                            eval_sink_bos=bool(args.eval_sink_bos),
                            causal_ground_ramp=bool(args.causal_ground_ramp),
                            ground_ramp_toks=int(args.ground_ramp_toks),
                            ground_min_scale=float(args.ground_min_scale),
                            extra_bundle=extra_bundle,
                        )
                        if rank == 0:
                            print(
                                f"[{m_name} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f}, ex_ep={ex_ep_next}, ex_frac={ex_frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_clock_tot_now = float(clock.total()) if rank == 0 else (clk_m_start + elapsed_s)
            m_clock_done = max(0.0, t_clock_tot_now - clk_m_start)

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if not finalized_in_clock:
                model.eval()
                opt.sync_fp32_to_model(mode="raw", sphere_swa=False)
                model.fold_surface_rows()

            total_steps_grand += int(step)
            total_tokens_grand += int(total_tokens)
            prim_tokens_grand += int(prim_tokens_total)
            extra_tokens_grand += int(extra_tokens_total)

            if rank == 0:
                os.makedirs(args.out, exist_ok=True)
                pt_fname = f"member_{m_idx}.pt" if is_ensemble else "model.pt"
                torch.save(model.state_dict(), os.path.join(args.out, pt_fname))
                mean_step_s = m_clock_done / max(1, step)
                overall_tok_s = total_tokens / max(1e-6, m_clock_done)
                m_summary = {
                    "member_idx": int(m_idx),
                    "name": m_name,
                    "arch": m_arch,
                    "file": pt_fname,
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "prim_tokens": int(prim_tokens_total),
                    "extra_tokens": int(extra_tokens_total),
                    "clock_s": round(m_clock_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "stages": stage_log,
                    "ema": ema_info,
                    "temp_cal": temp_info,
                    "mem_curve": mem_curve_log,
                    "equal_step_eval": eq_step_info,
                }
                member_summaries.append(m_summary)
                saved_member_entries.append({"name": m_name, "model": mcfg, "file": pt_fname})

                extra_info["prim_tokens_consumed"] = int(prim_tokens_grand)
                extra_info["extra_tokens_consumed"] = int(extra_tokens_grand)
                tot_mean_step_s = t_clock_tot_now / max(1, total_steps_grand)
                tot_tok_s = total_tokens_grand / max(1e-6, t_clock_tot_now)
                train_summary_out = {
                    "num_members_trained": len(saved_member_entries),
                    "num_members_target": K_ens,
                    "steps": int(total_steps_grand),
                    "total_tokens": int(total_tokens_grand),
                    "prim_tokens": int(prim_tokens_grand),
                    "extra_tokens": int(extra_tokens_grand),
                    "passes_est": round(float(total_tokens_grand) / max(1.0, float(len(toks))), 3),
                    "prim_passes_est": round(float(prim_tokens_grand) / max(1.0, float(len(toks))), 3),
                    "clock_s": round(t_clock_tot_now, 3),
                    "mean_step_s": round(tot_mean_step_s, 5),
                    "tokens_per_s": int(round(tot_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "sub10": bool(args.sub10),
                    "n_sys_macros": len(ctok.system_macros),
                    "fball": {"trunk": float(args.fball_trunk), "head": float(args.fball_head)},
                    "dual_surface": {
                        "use_surface_emb": bool(args.use_surface_emb),
                        "use_in_surface": bool(args.use_in_surface),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": float(args.head_row_eq),
                    },
                    "extra": extra_info,
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "members": member_summaries,
                    "ensemble_cal": ens_cal_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                }
                if is_ensemble:
                    n_cur_m = len(saved_member_entries)
                    if bool(ens_cal_info.get("applied", False)) and len(ens_cal_dict.get("weights", [])) == n_cur_m:
                        cal_write = ens_cal_dict
                    else:
                        uw = [round(1.0 / n_cur_m, 6) for _ in range(n_cur_m)]
                        uw[-1] = round(1.0 - sum(uw[:-1]), 6)
                        cal_write = {"weights": uw, "beta_geo": 0.5, "inv_tau": 1.0}
                    cfg_out = {
                        "ensemble": True,
                        "seq_len": T_final,
                        "tokenizer_path": tok_src_path,
                        "members": saved_member_entries,
                        "calibration": cal_write,
                        "train_summary": train_summary_out,
                    }
                else:
                    train_summary_out.update({
                        "stages": stage_log,
                        "smem_ce": bool(smem_ok),
                        "ce_chunk": int(ce_chunk_eff),
                        "triton_trunk": bool(M.TK._HAS_TRITON),
                        "ema": ema_info,
                        "temp_cal": temp_info,
                        "mem_curve": mem_curve_log,
                        "equal_step_eval": eq_step_info,
                    })
                    cfg_out = {
                        "model": mcfg,
                        "tokenizer_path": tok_src_path,
                        "train_summary": train_summary_out,
                    }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[member_done {m_idx+1}/{K_ens} {m_name}] steps={step} toks={total_tokens/1e9:.3f}B "
                    f"(prim={prim_tokens_total/1e9:.3f}B, ex={extra_tokens_total/1e9:.3f}B) "
                    f"m_clock={m_clock_done:.2f}s tot_clock={t_clock_tot_now:.2f}s mean_step_s={mean_step_s:.4f}s "
                    f"tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                    f"ema={ema_info.get('best_arm')} temp={temp_info.get('tau')}",
                    flush=True,
                )

            del model, opt, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, rope_cos, rope_sin
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

        if rank == 0:
            print(
                f"[done K={len(saved_member_entries)}/{K_ens}] steps={total_steps_grand} "
                f"toks={total_tokens_grand/1e9:.3f}B (prim={prim_tokens_grand/1e9:.3f}B, ex={extra_tokens_grand/1e9:.3f}B) "
                f"wall={time.perf_counter()-t_wall0:.1f}s ens_cal={ens_cal_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            try:
                loader.stop()
            except Exception:
                pass
        if meta_scanner is not None:
            try:
                meta_scanner.close()
            except Exception:
                pass
        if extra_proc is not None:
            try:
                if extra_proc.poll() is None:
                    extra_proc.terminate()
                    extra_proc.wait(timeout=2.0)
            except Exception:
                try:
                    extra_proc.kill()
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
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
