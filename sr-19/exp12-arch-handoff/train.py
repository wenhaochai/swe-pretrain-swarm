"""Group [B] Pure-Static Data-Efficiency Trainer (`sr-19/exp11-b60m-inkling18l-fourier-datav25-argslse0`):
Unlooped `18L x 1-pass` `D=1024` `Inkling 2 Mini` (`BoundFull[3,9,15]`, `n_layers_per_attn_res_block=3`, `ar_reset_boundary=1`)
+ SM90 DCT-II Split-Band FA3 (`inkling_attn_fourier.py`, `near=64, nfreq=32`, step-cached `_split_band_pack`) + `sr54::static_sconv_fwd`
+ `SublayerScale(2.0, 0.5)` + `<eos>`-SmearGate + `DenseVE-b3` + zero-spill `BoundaryMSAR-12` on `[3, 9, 15]` (`W <= 32`)
+ Data-v3 (`prop_exact` `p(w) prop n_args(w) + 0.15*mean(n_args)` on primary + `extra/`, `tight85` ~84% `res==1`, two-phase cooldown `0.76`, `--sys_macro_strip_bpe 0`)
+ Pass-Gated 13-Subset UST v4.5 (`p_floor=0.30 -> p_max=0.50` over true sampled `primary_pass in [0.50, 1.30]`, cosine -> `0.0` by `0.76`)
+ Proven `wsd_decay=0.78` (`stable_end=0.22`) + `z_loss=0.0` + Re-origined `Power-EMA` (`0.78`) & `Sphere-SWA` (`0.84`)
+ Frozen `RepoSqrt ArgsOnly-LSE0` `head_bias` + 2-Fold Repo-Disjoint Guarded `(inv_tau*, delta_pmi*)` Calibration.
"""
import os
import tempfile
import time

_T0_IMPORT = time.perf_counter()

# Crash Guards N1-N6: Forced per-rank isolated /tmp JIT + tempfile caches BEFORE `import torch` / `triton`
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_tmp_root = f"{_jit_root}/tmp"
for _d in (_tmp_root, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _tmp_root
tempfile.tempdir = _tmp_root
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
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
import threading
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
import extra_engine as EE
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


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.86)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--mlp_dim", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=6)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=6)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=5)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--use_fourier_rel", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_sublayer_scale", type=int, default=1)
    ap.add_argument("--post_attn_scale_init", type=float, default=2.0)
    ap.add_argument("--post_mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--use_q_canon", type=int, default=0)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--canon_d_lr_scale", type=float, default=3.0)
    ap.add_argument("--use_dense_ve", type=int, default=1)
    ap.add_argument("--use_boundary_msar", type=int, default=1)
    ap.add_argument("--msar_mode", type=str, default="all", choices=("full", "all"))
    ap.add_argument("--x0_mlp_mode", type=str, default="none", choices=("none", "post", "pre"))
    ap.add_argument("--x0_mlp_init", type=float, default=0.08)
    ap.add_argument("--use_lexmix", type=int, default=1)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    # Progressive Native-32K Constant-Tokens-Per-GPU + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.14)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--decay_shape", type=str, default="linear", choices=("linear", "1-sqrt", "air"))
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Data-v3: Proportional Arg-Dense 1-Window (`prop_exact`) + `tight85` + Two-Phase Pure-Target Cooldown
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=0)
    ap.add_argument("--argdense_prop_alpha", type=float, default=0.15)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--ctx_warmup", type=int, default=1024)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--prefix_ramp", type=int, default=1)
    ap.add_argument("--prefix_ramp_lo", type=int, default=128)
    ap.add_argument("--prefix_ramp_hi", type=int, default=4096)
    ap.add_argument("--prefix_ramp_min", type=float, default=0.25)
    ap.add_argument("--retag_rot_win", type=int, default=1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.50)
    ap.add_argument("--repo_alpha", type=float, default=0.25)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--dup_rel", type=float, default=0.35)
    ap.add_argument("--two_phase_curr", type=int, default=1)
    ap.add_argument("--cool_phase_start", type=float, default=0.76)
    ap.add_argument("--cool_tier_a_frac", type=float, default=0.48)
    ap.add_argument("--cool_repo_alpha", type=float, default=0.35)
    ap.add_argument("--cool_res0_rel", type=float, default=0.10)
    ap.add_argument("--cool_dup_rel", type=float, default=0.15)
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE + Encode-Only SystemBodyMacro (`--sys_macro_strip_bpe 0`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--sys_body_macro", type=int, default=1)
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
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.06)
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
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument(
        "--head_marginal",
        type=str,
        default="args_only",
        choices=("none", "loss_weighted", "args_only", "flat"),
    )
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    ap.add_argument("--head_marginal_center", type=str, default="lse0", choices=("lse0", "mean0"))
    ap.add_argument("--head_marginal_repo_balance", type=int, default=1)
    ap.add_argument("--learn_head_bias", type=int, default=0)
    ap.add_argument("--head_bias_lr_scale", type=float, default=0.15)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=3.50)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--temp_cal", type=int, default=1)
    ap.add_argument("--pmi_cal", type=int, default=1)
    ap.add_argument("--id_tau_cal", type=int, default=1)
    ap.add_argument("--id_tau_repo_cap", type=float, default=8.0)
    ap.add_argument("--val_docs", type=int, default=64)
    ap.add_argument("--seen_eval_docs", type=int, default=0)
    ap.add_argument("--eval_milestones", type=str, default="")
    ap.add_argument("--target_train_wall", type=float, default=3480.0)
    # Zero-Hardcoding Async Extra Engine v2 (DocDSIR-Density + Pass-Gated UST v4.5 + Prop-Exact 1-Win)
    ap.add_argument("--sub10", type=int, default=0)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_mix_prob", type=float, default=0.50)
    ap.add_argument("--extra_mix_floor", type=float, default=0.30)
    ap.add_argument("--extra_pass_start", type=float, default=0.50)
    ap.add_argument("--extra_pass_full", type=float, default=1.30)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.76)
    ap.add_argument("--extra_res1_only", type=int, default=1)
    ap.add_argument("--extra_dsir_margin", type=float, default=0.35)
    ap.add_argument("--extra_dsir_tau", type=float, default=0.14)
    ap.add_argument("--extra_doc_tau", type=float, default=0.12)
    ap.add_argument("--extra_stride", type=int, default=4)
    ap.add_argument("--extra_use_pdlw", type=int, default=1)
    ap.add_argument("--extra_doc_density_filter", type=int, default=1)
    ap.add_argument("--extra_aligned_synth_scale", type=float, default=1.0)
    ap.add_argument("--extra_task_dedup_cap", type=int, default=2)
    ap.add_argument("--extra_sub10_match", type=int, default=0)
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

    def decode_slice(self, toks, slo: int, shi: int) -> str:
        if shi <= slo:
            return ""
        return self.packed.text(toks[slo:shi])


_SYS_MOUNT_IGNORE = frozenset((
    "tmp", "var", "usr", "bin", "sbin", "etc", "opt", "lib", "lib64",
    "dev", "proc", "sys", "run", "boot", "root", "venv", "conda",
))
_RE_REPO_MOUNT_PAIR = re.compile(
    r"/(?:home/[^/\s\"']+|([A-Za-z0-9_.\-]{2,24}))/([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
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
    for m in _RE_REPO_MOUNT_PAIR.finditer(scan):
        mnt = (m.group(1) or "").lower()
        name = m.group(2).lower()
        if mnt not in _SYS_MOUNT_IGNORE and name not in _SYS_MOUNT_IGNORE:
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
    for m in _RE_REPO_MOUNT_PAIR.finditer(scan):
        mnt = (m.group(1) or "").lower()
        name = m.group(2).lower()
        if mnt not in _SYS_MOUNT_IGNORE and name not in _SYS_MOUNT_IGNORE:
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


def _extract_sys_body_candidate(s: str) -> str:
    """Extract interior `<system>` body matching `CopyTikTok._split_system` exact boundaries."""
    if not s:
        return ""
    start = s.find(M.SYSTEM_HEADER)
    if start < 0 or start > 64:
        return ""
    body_start = start + len(M.SYSTEM_HEADER)
    i_end = s.find(M.EOT_TOKEN, body_start)
    if i_end <= body_start:
        return ""
    body = s[body_start:i_end]
    if len(body) < 256:
        return ""
    if ("<|begin_of_text|>" in body) or ("<|end_of_text|>" in body):
        return ""
    return body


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
    strip_sys_bpe: bool = False,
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

    # Runtime lossless `<system>` body single-token macro discovery (`SystemBodyMacro`)
    sys_body_list = []
    sys_verify_samples = []
    if use_sys_macro:
        sys_counts = collections.Counter()
        n_hdr = min(len(avail), 96)
        hdr_step = max(1, len(avail) // max(1, n_hdr))
        for hi_i in range(0, len(avail), hdr_step):
            if len(sys_verify_samples) >= n_hdr:
                break
            d_idx = avail[hi_i]
            slo_h, shi_h = int(src_offs[d_idx, 0]), int(src_offs[d_idx, 1])
            s_h, _, _ = src_dec.decode_body(src_toks, slo_h, min(shi_h, slo_h + 4096))
            b_cand = _extract_sys_body_candidate(s_h)
            if b_cand:
                sys_counts[b_cand] += 1
                if len(sys_verify_samples) < 6:
                    sys_verify_samples.append(s_h)
        if extra_root and os.path.isdir(extra_root):
            for s_ex in EE.peek_extra_system_bodies(extra_root, lines_per_sub=16):
                b_cand = _extract_sys_body_candidate(s_ex)
                if b_cand:
                    sys_counts[b_cand] += 1
                    if len(sys_verify_samples) < 8:
                        sys_verify_samples.append(s_ex[:4096])
        for b_str, cnt in sorted(sys_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if cnt >= 2 and (b_str not in special_set):
                sys_body_list.append(b_str)
                if len(sys_body_list) >= 24:
                    break

    sys_body_set = set(sys_body_list)
    chunks = []
    for s in texts:
        sc = s
        if strip_sys_bpe and sys_body_set:
            start_sh = sc.find(M.SYSTEM_HEADER)
            if 0 <= start_sh <= 64:
                b_cand = _extract_sys_body_candidate(sc)
                if b_cand and (b_cand in sys_body_set):
                    bs_end = start_sh + len(M.SYSTEM_HEADER) + len(b_cand)
                    sc = sc[: start_sh + len(M.SYSTEM_HEADER)] + "\n" + sc[bs_end:]
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_body_list))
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

    sys_body_map = {}
    for b_str in sys_body_list:
        if b_str not in special_map:
            sys_body_map[b_str] = nxt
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
        system_bodies=sys_body_map,
    )

    for s in list(texts[:min(8, len(texts))]) + sys_verify_samples[:4]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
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

    def __init__(self, tok: M.CopyTikTok, mask_empty_args: bool = False):
        self.mask_empty_args = bool(mask_empty_args)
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
                        if self.mask_empty_args:
                            ne_spans = []
                            em_spans = []
                            for s_b, e_b in arg_spans:
                                if b_raw[s_b:e_b].strip() == b"{}":
                                    em_spans.append((s_b, e_b))
                                else:
                                    ne_spans.append((s_b, e_b))
                            if ne_spans:
                                s_arr = np.array([x[0] for x in ne_spans], dtype=np.int64)
                                e_arr = np.array([x[1] for x in ne_spans], dtype=np.int64)
                                j = np.searchsorted(s_arr, last_b, side="right") - 1
                                is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                                body_cat[is_arg] = 6
                            if em_spans:
                                se_arr = np.array([x[0] for x in em_spans], dtype=np.int64)
                                ee_arr = np.array([x[1] for x in em_spans], dtype=np.int64)
                                je = np.searchsorted(se_arr, last_b, side="right") - 1
                                is_em = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                                body_cat[is_em] = 10
                        else:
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
    """Category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(11, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=11)[:11]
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
    golden_part_tile: bool = False,
):
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = (
        np.minimum(lens, T).astype(np.float64)
        if (one_win_per_sess and not golden_part_tile)
        else lens.astype(np.float64)
    )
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
        # R1Safe-Quality (Group B, zero `/mean_q` inflation): preserve coverage of Tier-R1 unsolved-only repos
        # (`0.65`) while downweighting redundant failed trajectories inside Tier-R2 solved repos (`res0_rel`).
        repo_has_res1 = np.zeros(n_repos, dtype=bool)
        if np.any(~is_hold):
            np.logical_or.at(repo_has_res1, repo_ids[~is_hold], res_arr[~is_hold] == 1)
        is_res0 = (res_arr == 0)
        is_r1_res0 = is_res0 & (~repo_has_res1[repo_ids])
        is_r2_res0 = is_res0 & repo_has_res1[repo_ids]
        r1_rel = max(float(res0_rel), 0.65)
        q_raw[is_r1_res0] *= r1_rel
        q_raw[is_r2_res0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Fix `/ mean_q` quality-inversion bug: weight each session directly by `repo_w * q_raw`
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


def _splitmix64_u01(x: int) -> float:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return float(z >> 11) * (1.0 / float(1 << 53))


def build_arg_cumsum(cats_mmap: np.ndarray, blk: int = 256) -> tuple[np.ndarray, int]:
    """Block-quantized `<tool_args>` (`cat in {6, 7}`) prefix sum (~35ms on 0.65B u8 mmap) for O(1) `prop_exact` draws."""
    blk = max(1, int(blk))
    n = int(len(cats_mmap))
    n_blk = (n + blk - 1) // blk
    csum = np.zeros(n_blk + 1, dtype=np.int32)
    chunk_blks = max(1, (16 << 20) // blk)
    acc = 0
    b_idx = 0
    while b_idx < n_blk:
        b_end = min(n_blk, b_idx + chunk_blks)
        p0 = b_idx * blk
        p1 = min(n, b_end * blk)
        sl = np.asarray(cats_mmap[p0:p1], dtype=np.uint8)
        is_arg = (sl == 6) | (sl == 7)
        rem = (b_end - b_idx) * blk - len(is_arg)
        if rem > 0:
            is_arg = np.pad(is_arg, (0, rem), constant_values=False)
        blk_cnts = is_arg.reshape(b_end - b_idx, blk).sum(axis=1, dtype=np.int32)
        np.cumsum(blk_cnts, out=csum[b_idx + 1 : b_end + 1])
        csum[b_idx + 1 : b_end + 1] += acc
        acc = int(csum[b_end])
        b_idx = b_end
    return csum, blk


def _calc_effective_prim_toks(
    offs: np.ndarray, p_inc: np.ndarray, train_excl_set: set, T_final: int, one_win_eff: bool
) -> float:
    """True expected primary tokens per epoch (accounting for `p_inc` downweighting + `1-win` `min(L, T)` cap)."""
    if len(offs) == 0:
        return 1.0
    lens = (offs[:, 1] - offs[:, 0]).astype(np.float64)
    if one_win_eff:
        lens = np.minimum(lens, float(T_final))
    p_arr = np.asarray(p_inc, dtype=np.float64)
    if train_excl_set:
        mask = np.ones(len(offs), dtype=bool)
        for d in train_excl_set:
            if 0 <= int(d) < len(offs):
                mask[int(d)] = False
        return max(1.0, float(np.sum(lens[mask] * p_arr[mask])))
    return max(1.0, float(np.sum(lens * p_arr)))


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 1024,
    epoch: int = 0,
    golden_part_tile: bool = False,
    arg_csum: np.ndarray = None,
    arg_blk: int = 256,
    prop_alpha: float = 0.15,
    argdense_k: int = 1,
):
    """Packs `<=T` sessions intact and `>T` sessions via `prop_exact` (`p(w) prop n_args(w) + alpha*mean(n_args)`),
    Disjoint Golden-Phase Partition Tiling (`golden_part_tile`), or 1-Window Rotating Eval-Aligned FFD."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm_tile = min(max(0, int(ctx_warmup)), T // 8)
    stride_tile = max(1, T - warm_tile)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    use_prop = (arg_csum is not None) and (len(arg_csum) > 1) and (float(prop_alpha) >= 0.0 or int(argdense_k) > 1)
    csum_max_idx = (len(arg_csum) - 1) if use_prop else 0
    blk_q = max(1, int(arg_blk))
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
        elif golden_part_tile:
            # Disjoint Golden-Phase Partition Tiling: 100% target coverage (`[0, n)`), 0 duplicate targets,
            # `warm_tile` causal context on every interior window, golden-ratio boundary rotation across epochs!
            m_win = (n - T + stride_tile - 1) // stride_tile
            slack = max(0, T + m_win * stride_tile - n)
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            u_rot = ((hv * GoldenEpochResampler.PHI) + float(epoch) * GoldenEpochResampler.PHI) % 1.0
            phase = int(u_rot * (slack + 1)) if slack > 0 else 0
            hi0 = T - phase
            if hi0 == T:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            else:
                short_segs.append((-hi0, s_idx, slo, slo + hi0, 0))
            prev = hi0
            while prev < n:
                hi_k = min(n, prev + stride_tile)
                lo_k = max(0, prev - warm_tile)
                sf_k = prev - lo_k
                seg_len = hi_k - lo_k
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo_k, slo + hi_k, sf_k)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo_k, slo + hi_k, sf_k))
                prev = hi_k
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if use_prop and n_win > 1:
                # Candidate start offsets matching eval-aligned stride S
                w_los = [0] + [wi * S for wi in range(1, n_win - 1)] + [n - T]
                counts = []
                tot_c = 0.0
                for wi, lo_w in enumerate(w_los):
                    sf_w = 0 if wi == 0 else warm
                    b0 = min(csum_max_idx, (slo + lo_w + sf_w) // blk_q)
                    b1 = min(csum_max_idx, (slo + lo_w + T + blk_q - 1) // blk_q)
                    c_w = float(max(0, int(arg_csum[b1]) - int(arg_csum[b0])))
                    counts.append(c_w)
                    tot_c += c_w
                if float(prop_alpha) >= 0.0 and tot_c > 0.0:
                    floor_w = float(prop_alpha) * max(1.0, tot_c / float(n_win))
                    wts = [c_w + floor_w for c_w in counts]
                    w_sum = sum(wts)
                    u_draw = _splitmix64_u01((hv * 0x9E3779B97F4A7C15) ^ (int(epoch) * 0xBF58476D1CE4E5B9) ^ s_idx) * w_sum
                    acc_w = 0.0
                    w = n_win - 1
                    for wi, wt in enumerate(wts):
                        acc_w += wt
                        if u_draw <= acc_w:
                            w = wi
                            break
                elif int(argdense_k) > 1 and tot_c > 0.0:
                    k_cand = min(n_win, max(1, int(argdense_k)))
                    base_w = (int(epoch) + hv) % n_win
                    step_coprime = max(1, n_win // k_cand)
                    best_w = base_w
                    best_c = counts[base_w]
                    for j_c in range(1, k_cand):
                        cw_i = (base_w + j_c * step_coprime) % n_win
                        if counts[cw_i] > best_c:
                            best_c = counts[cw_i]
                            best_w = cw_i
                    w = best_w
                else:
                    w = (int(epoch) + hv) % n_win
            else:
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
    arg_csum: np.ndarray = None,
    arg_blk: int = 256,
    prop_alpha: float = 0.15,
    argdense_k: int = 1,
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
                golden_part_tile=golden_part_tile,
                arg_csum=arg_csum, arg_blk=arg_blk, prop_alpha=prop_alpha, argdense_k=argdense_k,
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
                        golden_part_tile=golden_part_tile,
                        arg_csum=arg_csum, arg_blk=arg_blk, prop_alpha=prop_alpha, argdense_k=argdense_k,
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


def retag_window_antecedents_(
    seg_ids: np.ndarray, seg_cats: np.ndarray, canon_lut: np.ndarray, start_pos: int = 0
) -> int:
    """Demote `cat == 7` (`args_copy`) -> `6` (`args_synth`) when its canonical 2-gram has no antecedent in `seg_ids[:p]`."""
    return EE._retag_window_antecedents_local_(seg_ids, seg_cats, canon_lut, start_pos=start_pos)


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp: bool = True,
    orphan_prefix: int = 4096,
    canon_lut: np.ndarray = None,
    prefix_ramp: bool = True,
    prefix_ramp_lo: int = 128,
    prefix_ramp_hi: int = 4096,
    prefix_ramp_min: float = 0.25,
    retag_rot_win: bool = True,
):
    """Zero-regex O(memcpy) bin assembly with uint8 smooth prefix ramp (`[128, 4096)`) and window-local `7->6` retagging."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=np.uint8)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf == 0 and s_idx >= 0:
            elig_tgt[pos:pos + L] = 255
            cats[pos:pos + L] = cats_mmap[a_lo:a_hi]
        elif prefix_ramp and s_idx >= 0 and sf > 0:
            r_lo = (
                min(sf, max(2, (int(prefix_ramp_lo) * T) // 32768))
                if sf <= (T // 4)
                else sf
            )
            if r_lo < L:
                r_hi = min(L, max(r_lo + 1, (int(prefix_ramp_hi) * T) // 32768))
                elig_tgt[pos + r_lo:pos + L] = 255
                span = r_hi - r_lo
                if span > 0 and sf <= (T // 4):
                    elig_tgt[pos + r_lo:pos + r_hi] = np.rint(
                        np.linspace(float(prefix_ramp_min) * 255.0, 255.0, span)
                    ).astype(np.uint8)
                c_full = np.array(cats_mmap[a_lo:a_hi], dtype=np.uint8, copy=True)
                if retag_rot_win and canon_lut is not None:
                    retag_window_antecedents_(ids[pos:pos + L], c_full, canon_lut, start_pos=r_lo)
                elif orphan_damp and orphan_prefix > r_lo:
                    damp_end = min(L, int(orphan_prefix))
                    if damp_end > r_lo:
                        pre = c_full[r_lo:damp_end]
                        pre[pre == 7] = 9
                cats[pos + r_lo:pos + L] = c_full[r_lo:L]
        elif sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = 255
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
            elig_tgt[pos + sf:pos + L] = 255
            cats[pos + sf:pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_u8 = (
        elig_tgt_2d.astype(np.uint8, copy=False)
        if elig_tgt_2d.dtype == np.uint8
        else np.where(elig_tgt_2d, np.uint8(255), np.uint8(0))
    )
    elig_pred = np.roll(elig_u8, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (elig_pred == 0)
    boundary[:, -1] = True
    val_u8 = np.where(boundary, np.uint8(0), elig_pred)
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), val_u8.reshape(-1)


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
        extra_engine=None,
        extra_prob_holder=None,
        canon_lut: np.ndarray = None,
        prefix_ramp: bool = True,
        prefix_ramp_lo: int = 128,
        prefix_ramp_hi: int = 4096,
        prefix_ramp_min: float = 0.25,
        retag_rot_win: bool = True,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.canon_lut = canon_lut
        self.prefix_ramp = bool(prefix_ramp)
        self.prefix_ramp_lo = int(prefix_ramp_lo)
        self.prefix_ramp_hi = int(prefix_ramp_hi)
        self.prefix_ramp_min = float(prefix_ramp_min)
        self.retag_rot_win = bool(retag_rot_win)
        self.extra_engine = extra_engine
        self.extra_prob_holder = extra_prob_holder
        self._extra_rng = np.random.default_rng(int(data_seed) + 7919 * (int(rank) + 1) + int(T))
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
        self._prim_bins_delivered = 0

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
                "val": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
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
        """Computes exact primary `(cur_ep, ep_frac)` from actual non-skipped primary bins consumed."""
        ep = self._init_ep
        r_pos = self._init_ep_step * self.bl
        rem_bins = int(self._prim_bins_delivered) if self.extra_engine is not None else (int(steps_consumed) * self.bl)
        while rem_bins > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
            n_rb = max(1, (n_pad // self.B) * self.bl)
            avail = max(0, n_rb - r_pos)
            if rem_bins < avail:
                r_pos += rem_bins
                return ep, r_pos / float(n_rb)
            rem_bins -= avail
            ep += 1
            r_pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_rb = max(1, (n_pad // self.B) * self.bl)
        return ep, r_pos / float(n_rb)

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
        r_pos = self.ep_step * self.bl
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=np.uint8)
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
                p_ex = float(self.extra_prob_holder[0]) if (self.extra_prob_holder is not None) else 0.0
                use_ex = (p_ex > 0.0) and (self.extra_engine is not None)
                prim_used = 0
                for j in range(self.bl):
                    sampled_ex = None
                    if use_ex and (self._extra_rng.random() < p_ex):
                        sampled_ex = self.extra_engine.pop_bin(T, timeout=0.002)
                    if sampled_ex is not None:
                        ids_1d, cats_1d, elig_1d = sampled_ex
                    else:
                        n_rb = max(1, self.n_ep_steps * self.bl)
                        if r_pos >= n_rb:
                            ep += 1
                            r_pos = 0
                            self._load_epoch(ep)
                        step_k, slot_j = divmod(r_pos, self.bl)
                        b_idx = int(self._perm[step_k * self.B + self.lo + slot_j])
                        r_pos += 1
                        prim_used += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                            canon_lut=self.canon_lut, prefix_ramp=self.prefix_ramp,
                            prefix_ramp_lo=self.prefix_ramp_lo, prefix_ramp_hi=self.prefix_ramp_hi,
                            prefix_ramp_min=self.prefix_ramp_min, retag_rot_win=self.retag_rot_win,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = (
                        elig_1d
                        if elig_1d.dtype == np.uint8
                        else np.where(elig_1d, np.uint8(255), np.uint8(0))
                    )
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

                item = (slot_idx, cu_len, mx, prim_used)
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
        slot_idx, cu_len, mx, prim_used = item
        self._prim_bins_delivered += int(prim_used)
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
    decay_shape: str = "linear",
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`, `linear` default per #3389062/#166899d)
    + smooth SDE critical-batch compensation + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if decay_shape == "1-sqrt":
            dec = math.sqrt(cd_prog)
        elif decay_shape == "air":
            dec = 1.0 - ((1.0 - cd_prog) ** 1.5)
        else:
            dec = cd_prog
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * dec)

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
def _eval_hidden_fixed_len(
    model: M.Inkling2Mini, ids_np: np.ndarray, eos_id: int, T_pad: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs `model.hidden` padded to fixed `T_pad` as an isolated trailing document so `dynamic=False` never recompiles."""
    n_valid = int(len(ids_np))
    ids_valid = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
    cu_valid, mx_valid = M.doc_boundaries(ids_valid[None], eos_id=eos_id)
    if n_valid < T_pad:
        ids_in = F.pad(ids_valid, (0, T_pad - n_valid), value=0)
        cu_in = torch.cat([cu_valid, torch.tensor([T_pad], dtype=torch.int32, device=device)])
        mx_in = max(int(mx_valid), int(T_pad - n_valid))
    else:
        ids_in = ids_valid
        cu_in = cu_valid
        mx_in = int(mx_valid)
    h = model.hidden(ids_in, cu_in, mx_in)[:n_valid]
    return ids_valid, h


@torch.no_grad()
def eval_docs_tool_args_bpb(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    head_weight: torch.Tensor = None,
    pad_len: int = 0,
) -> tuple[float, int]:
    """Exact distributed `<tool_args>` BPB (`cats in {6, 7}`) at native `T=32,768, stride=16,384`."""
    docs_list = list(eval_docs)
    if not docs_list:
        return 99.0, 0
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
        T_pad = max(T, int(pad_len))
        S = max(1, T // 2)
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
        b_buf = getattr(model, "head_bias", None)
        b_fp32 = (
            b_buf.detach().float().view(1, -1)
            if (b_buf is not None and b_buf.numel() > 0 and bool(b_buf.any().item()))
            else None
        )
        id_tau_buf = getattr(model, "id_inv_tau", None)
        id_tau_fp32 = (
            id_tau_buf.detach().float()
            if (
                id_tau_buf is not None
                and id_tau_buf.numel() == W.shape[0]
                and float((id_tau_buf.detach().float() - 1.0).abs().max().item()) > 1e-6
            )
            else None
        )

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
                    ids, h = _eval_hidden_fixed_len(model, ids_np, eos_id, T_pad, device)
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
                        if b_fp32 is not None:
                            logits = logits + b_fp32
                        if id_tau_fp32 is not None:
                            xc = ids.index_select(0, qc)
                            logits = logits * id_tau_fp32.index_select(0, xc).unsqueeze(1)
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


@torch.no_grad()
def calibrate_head_inv_tau_unseen(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    pad_len: int = 0,
    pmi_vec: torch.Tensor = None,
) -> tuple[float, float, float, float, int]:
    """Single-pass 2-fold repo-disjoint unseen-repo `<tool_args>` `(1/tau*, delta_pmi*)` calibration (~0.35s on 8xH100).

    Folds `1/tau*` into `(lm_head.weight, head_bias)` and `delta_pmi* * pmi_vec` into `head_bias` (`0.000s` eval overhead).
    `delta_pmi* != 0` is accepted ONLY when BOTH repo-disjoint folds improve over `(1/tau*, 0.0)` by `>= 1.5e-4` BPB.
    """
    docs_list = list(eval_docs)
    if not docs_list:
        return 1.0, 0.0, 99.0, 99.0, 0
    inv_taus = (0.90, 0.93, 0.95, 0.97, 0.985, 1.00, 1.015, 1.03, 1.045, 1.06, 1.075, 1.09, 1.105, 1.12, 1.14)
    idx_unit = 5
    use_pmi = (pmi_vec is not None) and (pmi_vec.numel() > 0) and bool(pmi_vec.any().item())
    deltas = (-0.08, -0.05, -0.03, 0.0, 0.03, 0.05, 0.08, 0.12, 0.16, 0.20) if use_pmi else (0.0,)
    idx_d0 = deltas.index(0.0)
    G_tau = len(inv_taus)
    G_del = len(deltas)
    G_tot = G_tau * G_del
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
        T_pad = max(T, int(pad_len))
        S = max(1, T // 2)
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens

        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t()
        b_buf = getattr(model, "head_bias", None)
        b_fp32 = (
            b_buf.detach().float().view(1, -1)
            if (b_buf is not None and b_buf.numel() > 0 and bool(b_buf.any().item()))
            else None
        )
        pmi_row = pmi_vec.detach().to(device=device, dtype=torch.float32).view(1, -1) if use_pmi else None

        # Deterministic 2-fold split across singleton-repo eval_docs (`di_pos & 1`)
        fold_nlls = [[0.0] * G_tot, [0.0] * G_tot]
        fold_bytes = [0, 0]
        for di_pos in range(rank, len(docs_list), world):
            doc = int(docs_list[di_pos])
            fold_id = di_pos & 1
            f_nll = fold_nlls[fold_id]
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
                    ids, h = _eval_hidden_fixed_len(model, ids_np, eos_id, T_pad, device)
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
                        if b_fp32 is not None:
                            logits = logits + b_fp32
                        logit_t = logits.gather(1, tc[:, None])[:, 0]
                        pmi_t = pmi_row[0].index_select(0, tc) if pmi_row is not None else None
                        for g_i, itau in enumerate(inv_taus):
                            scaled_l = logits if g_i == idx_unit else (logits * itau)
                            scaled_t = logit_t if g_i == idx_unit else (logit_t * itau)
                            base_off = g_i * G_del
                            for d_i, d_pmi in enumerate(deltas):
                                if d_i == idx_d0 or pmi_row is None:
                                    nll_gd = torch.logsumexp(scaled_l, dim=-1) - scaled_t
                                else:
                                    nll_gd = torch.logsumexp(scaled_l + (d_pmi * pmi_row), dim=-1) - (scaled_t + d_pmi * pmi_t)
                                f_nll[base_off + d_i] += float(nll_gd.sum().item())
                    fold_bytes[fold_id] += int(pb_lens[ids_np[q_pos_np + 1]].sum())
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

        stats = torch.tensor(
            fold_nlls[0] + fold_nlls[1] + [float(fold_bytes[0]), float(fold_bytes[1])],
            dtype=torch.float64,
            device=device,
        )
        if world > 1 and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        b0_bytes = int(round(float(stats[-2].item())))
        b1_bytes = int(round(float(stats[-1].item())))
        all_bytes = b0_bytes + b1_bytes
        if all_bytes <= 0:
            return 1.0, 0.0, 99.0, 99.0, 0
        f0_arr = stats[:G_tot].cpu().numpy()
        f1_arr = stats[G_tot : 2 * G_tot].cpu().numpy()
        tot_arr = f0_arr + f1_arr
        ln2 = math.log(2.0)
        tot_bpbs = tot_arr / (ln2 * float(all_bytes))
        idx_base = idx_unit * G_del + idx_d0
        base_bpb = float(tot_bpbs[idx_base])

        # Step 1: 1D `inv_tau*` selection along `delta_pmi == 0.0`
        tau_only_indices = [g_i * G_del + idx_d0 for g_i in range(G_tau)]
        best_g_tau = min(range(G_tau), key=lambda g_i: float(tot_bpbs[tau_only_indices[g_i]]))
        tau_bpb = float(tot_bpbs[tau_only_indices[best_g_tau]])
        if all_bytes < 2048 or not (tau_bpb < base_bpb - 2e-5):
            best_g_tau = idx_unit
            tau_bpb = base_bpb

        best_inv_tau = float(inv_taus[best_g_tau])
        best_delta = 0.0
        best_bpb = tau_bpb

        # Step 2: 2-Fold Repo-Disjoint Guarded 2D `(inv_tau*, delta_pmi*)` upgrade
        if use_pmi and b0_bytes >= 1024 and b1_bytes >= 1024:
            f0_bpbs = f0_arr / (ln2 * float(b0_bytes))
            f1_bpbs = f1_arr / (ln2 * float(b1_bytes))
            best_2d_idx = int(np.argmin(tot_bpbs))
            cand_g = best_2d_idx // G_del
            cand_d = best_2d_idx % G_del
            if cand_d != idx_d0:
                ref_d0_idx = cand_g * G_del + idx_d0
                guard_thr = 1.5e-4
                both_folds_win = (
                    float(f0_bpbs[best_2d_idx]) <= float(f0_bpbs[ref_d0_idx]) - guard_thr
                    and float(f1_bpbs[best_2d_idx]) <= float(f1_bpbs[ref_d0_idx]) - guard_thr
                    and float(f0_bpbs[best_2d_idx]) <= float(f0_bpbs[tau_only_indices[best_g_tau]]) - guard_thr
                    and float(f1_bpbs[best_2d_idx]) <= float(f1_bpbs[tau_only_indices[best_g_tau]]) - guard_thr
                )
                if both_folds_win and float(tot_bpbs[best_2d_idx]) < best_bpb - 1.5e-4:
                    best_inv_tau = float(inv_taus[cand_g])
                    best_delta = float(deltas[cand_d])
                    best_bpb = float(tot_bpbs[best_2d_idx])

        return best_inv_tau, best_delta, base_bpb, best_bpb, all_bytes
    finally:
        if was_training:
            model.train()


ID_TAU_PSEUDO_MS = (6.0, 12.0, 24.0, 48.0, 96.0)


@torch.no_grad()
def calibrate_id_inv_tau_unseen(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    repo_ids: np.ndarray,
    rank: int,
    world: int,
    pad_len: int = 0,
    repo_cap: float = 8.0,
    min_sel_bytes: int = 2048,
    n_newton: int = 6,
    max_rows_per_rank: int = 49152,
) -> tuple[bool, torch.Tensor, dict]:
    """Distributed 2-fold repo-disjoint Per-Input-Token Temperature (`id_inv_tau[x_t]`) calibration (~0.8s on 8xH100).

    1. Splits `eval_docs` into repo-disjoint `fit` (`di_pos & 1 == 0`) and `sel` (`di_pos & 1 == 1`), caching
       max-shifted FP16 `<tool_args>` logits `z0` (`<= 0`) once per rank after `(inv_tau*, delta_pmi*)` fold.
    2. Fits `s_c = 1/tau_c` (`c in 0..V-1`) on `fit` via 6 exact decoupled FP64 Newton steps with per-repo token
       occurrence cap `repo_cap=8.0` and empirical-Bayes shrinkage `m in {6, 12, 24, 48, 96}` toward `1.0`.
    3. Gates strictly on unseen `sel` (`gain_full >= 2e-4`, `gain_even >= 1e-4`, `gain_odd >= 1e-4`); if accepted,
       refits `m*` on `fit + sel` (`64` unseen repos on 8xH100). Zero causal/stateless error (`0.0`).
    """
    t0_cal = time.perf_counter()
    docs_list = list(eval_docs)
    if len(docs_list) < 4:
        return False, None, {"accepted": False, "reason": "too_few_docs", "elapsed_s": 0.0}

    slot_of_doc = []
    uniq_repo_map = {}
    next_singleton = -1
    for doc_raw in docs_list:
        d = int(doc_raw)
        rid = int(repo_ids[d]) if (repo_ids is not None and 0 <= d < len(repo_ids)) else -1
        if rid < 0:
            rid = next_singleton
            next_singleton -= 1
        if rid not in uniq_repo_map:
            uniq_repo_map[rid] = len(uniq_repo_map)
        slot_of_doc.append(uniq_repo_map[rid])
    n_eval_repos = max(1, len(uniq_repo_map))

    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
        T_pad = max(T, int(pad_len))
        S = max(1, T // 2)
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens

        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        V = int(W.shape[0])
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t()
        b_buf = getattr(model, "head_bias", None)
        b_fp32 = (
            b_buf.detach().float().view(1, -1)
            if (b_buf is not None and b_buf.numel() > 0 and bool(b_buf.any().item()))
            else None
        )

        local_chunks = []
        cached_rows = 0
        for di_pos in range(rank, len(docs_list), world):
            if cached_rows >= max_rows_per_rank:
                break
            doc = int(docs_list[di_pos])
            fold_id = di_pos & 1
            is_even = ((di_pos >> 1) & 1) == 0
            r_slot = int(slot_of_doc[di_pos])
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while cached_rows < max_rows_per_rank:
                hi = min(n, lo + T)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    rem_cap = max_rows_per_rank - cached_rows
                    if len(q_pos_np) > rem_cap:
                        q_pos_np = q_pos_np[:rem_cap]
                    ids, h = _eval_hidden_fixed_len(model, ids_np, eos_id, T_pad, device)
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt_all = ids.index_select(0, q_ix + 1)
                    xc_all = ids.index_select(0, q_ix)
                    for c0 in range(0, len(q_ix), 512):
                        c1 = min(len(q_ix), c0 + 512)
                        qc = q_ix[c0:c1]
                        tc = tgt_all[c0:c1]
                        xc = xc_all[c0:c1]
                        hq = h.index_select(0, qc)
                        if use_fp32_mm:
                            z = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                        else:
                            z = hq.float() @ W_fp32_t
                        if b_fp32 is not None:
                            z = z + b_fp32
                        z_max = z.max(dim=-1, keepdim=True).values
                        z0 = (z - z_max).to(torch.float16)
                        zt = z0.float().gather(1, tc[:, None])[:, 0]
                        b_sum = int(pb_lens[ids_np[q_pos_np[c0:c1] + 1]].sum())
                        local_chunks.append((z0, zt, xc, r_slot, b_sum, fold_id, is_even))
                        cached_rows += (c1 - c0)
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

        use_cap = (repo_cap is not None) and (float(repo_cap) > 0.0)
        cap_f = float(repo_cap) if use_cap else 0.0

        def _solve_dist_newton(want_folds: tuple, pseudo_ms: tuple) -> torch.Tensor:
            K_c = len(pseudo_ms)
            s_mat = torch.ones((K_c, V), dtype=torch.float64, device=device)
            lams = torch.tensor(pseudo_ms, dtype=torch.float64, device=device).unsqueeze(1)
            if use_cap:
                cnt_flat = torch.zeros(n_eval_repos * V, dtype=torch.float64, device=device)
                for _, _, x_c, r_s, _, f_id, _ in local_chunks:
                    if (f_id in want_folds) and x_c.numel() > 0:
                        cnt_flat.scatter_add_(0, x_c + (r_s * V), torch.ones_like(x_c, dtype=torch.float64))
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(cnt_flat, op=dist.ReduceOp.SUM)
            else:
                cnt_flat = None
            for _ in range(int(n_newton)):
                gh = torch.zeros((2, K_c, V), dtype=torch.float64, device=device)
                for z0_c, zt_c, x_c, r_s, _, f_id, _ in local_chunks:
                    if (f_id not in want_folds) or x_c.numel() == 0:
                        continue
                    zf = z0_c.float()
                    if cnt_flat is not None:
                        rc = cnt_flat.index_select(0, x_c + (r_s * V)).clamp_min(1.0)
                        wc = torch.clamp(cap_f / rc, max=1.0)
                    else:
                        wc = None
                    for ki in range(K_c):
                        sc = s_mat[ki].index_select(0, x_c).float()
                        w = torch.exp((zf * sc.unsqueeze(-1)).clamp_max(0.0))
                        Zs = w.sum(dim=-1).clamp_min(1e-30)
                        wz = w * zf
                        mu = wz.sum(dim=-1) / Zs
                        var = ((wz * zf).sum(dim=-1) / Zs - mu.square()).clamp_min(0.0)
                        gv = (mu - zt_c).to(torch.float64)
                        hv = var.to(torch.float64)
                        if wc is not None:
                            gv = gv * wc
                            hv = hv * wc
                        gh[0, ki].scatter_add_(0, x_c, gv)
                        gh[1, ki].scatter_add_(0, x_c, hv)
                if world > 1 and dist.is_initialized():
                    dist.all_reduce(gh, op=dist.ReduceOp.SUM)
                step_n = (gh[0] + lams * (s_mat - 1.0)) / (gh[1] + lams).clamp_min(1e-6)
                s_mat = (s_mat - step_n.clamp(-0.20, 0.20)).clamp(0.72, 1.38)
            return s_mat

        s_mat_fit = _solve_dist_newton((0,), ID_TAU_PSEUDO_MS)
        K_grid = len(ID_TAU_PSEUDO_MS)
        cands_f32 = [torch.ones(V, dtype=torch.float32, device=device)] + [
            s_mat_fit[ki].to(torch.float32) for ki in range(K_grid)
        ]

        sel_nlls = [[0.0, 0.0] for _ in range(K_grid + 1)]
        sel_b_eo = [0, 0]
        for z0_c, zt_c, x_c, _, b_sum, f_id, is_ev in local_chunks:
            if f_id != 1 or x_c.numel() == 0:
                continue
            eo_idx = 0 if is_ev else 1
            sel_b_eo[eo_idx] += int(b_sum)
            zf = z0_c.float()
            for ci, cvec in enumerate(cands_f32):
                if ci == 0:
                    nll_c = float((torch.logsumexp(zf, dim=-1) - zt_c).sum().item())
                else:
                    sc = cvec.index_select(0, x_c)
                    nll_c = float((torch.logsumexp(zf * sc.unsqueeze(-1), dim=-1) - zt_c * sc).sum().item())
                sel_nlls[ci][eo_idx] += nll_c

        flat_sel = []
        for pair in sel_nlls:
            flat_sel.extend(pair)
        flat_sel.extend([float(sel_b_eo[0]), float(sel_b_eo[1])])
        sel_buf = torch.tensor(flat_sel, dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(sel_buf, op=dist.ReduceOp.SUM)
        sel_np = sel_buf.cpu().numpy()
        even_b = int(round(float(sel_np[-2])))
        odd_b = int(round(float(sel_np[-1])))
        tot_sel_b = even_b + odd_b
        if tot_sel_b < int(min_sel_bytes):
            return False, None, {
                "accepted": False,
                "reason": "insufficient_sel_bytes",
                "sel_bytes": int(tot_sel_b),
                "elapsed_s": round(time.perf_counter() - t0_cal, 3),
            }

        ln2 = math.log(2.0)

        def _eo_bpb(ci: int):
            en, on = float(sel_np[2 * ci]), float(sel_np[2 * ci + 1])
            bf = (en + on) / (ln2 * float(max(1, tot_sel_b)))
            be = (en / (ln2 * float(even_b))) if even_b > 0 else bf
            bo = (on / (ln2 * float(odd_b))) if odd_b > 0 else bf
            return bf, be, bo

        base_f, base_e, base_o = _eo_bpb(0)
        best_ki = -1
        best_f = base_f
        cand_gains = {}
        for ki in range(K_grid):
            bf, be, bo = _eo_bpb(ki + 1)
            gf, ge, go = base_f - bf, base_e - be, base_o - bo
            cand_gains[str(ID_TAU_PSEUDO_MS[ki])] = round(gf, 6)
            if gf >= 2e-4 and ge >= 1e-4 and go >= 1e-4 and bf < best_f:
                best_f = bf
                best_ki = ki

        if best_ki < 0:
            return False, None, {
                "accepted": False,
                "sel_base_bpb": round(base_f, 6),
                "cand_gains": cand_gains,
                "sel_bytes": int(tot_sel_b),
                "elapsed_s": round(time.perf_counter() - t0_cal, 3),
            }

        m_star = float(ID_TAU_PSEUDO_MS[best_ki])
        s_ref = _solve_dist_newton((0, 1), (m_star,))
        vec_out = s_ref[0].to(torch.float32)
        dev_mask = (vec_out - 1.0).abs() > 1e-4
        info = {
            "accepted": True,
            "m": m_star,
            "repo_cap": float(repo_cap),
            "sel_base_bpb": round(base_f, 6),
            "sel_post_bpb": round(best_f, 6),
            "sel_gain_bpb": round(base_f - best_f, 6),
            "cand_gains": cand_gains,
            "sel_bytes": int(tot_sel_b),
            "eval_repos": int(n_eval_repos),
            "active_toks": int(dev_mask.sum().item()),
            "min": round(float(vec_out.min().item()), 4),
            "max": round(float(vec_out.max().item()), 4),
            "elapsed_s": round(time.perf_counter() - t0_cal, 3),
        }
        return True, vec_out, info
    finally:
        if was_training:
            model.train()


def compute_head_marginal_bias(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    train_excl_set: set,
    vocab_size: int,
    eos_id: int,
    mode: str,
    mass_per_tok: float,
    center_mode: str,
    orphan_scale: float = 0.42,
    repo_ids: np.ndarray = None,
    repo_balance: bool = True,
) -> tuple[np.ndarray, dict]:
    """Scale-invariant non-holdout `/data/train` log-marginal bias (`args_only + lse0`, `sr-53/static-dualsurf-head-marginal`,
    with optional `1 / sqrt(repo_mass)` balancing across repositories per `sr-51/args8-repo-balance`).
    Strict zero holdout / zero eval-set leakage; `logsumexp(b) == 0.0` so zero `z_loss` conflict.
    """
    t0 = time.perf_counter()
    V = int(vocab_size)
    if mode == "none" or len(offs) == 0 or V <= 0:
        z_v = np.zeros(V, dtype=np.float32)
        return z_v, z_v.copy(), {"mode": "none", "elapsed_s": 0.0}

    cw = np.zeros(256, dtype=np.float32)
    if mode == "args_only":
        cw[6] = 1.0
        cw[7] = 1.0
        cw[9] = float(orphan_scale)
    elif mode == "flat":
        cw[:] = 1.0
    else:
        cw[0] = 0.11
        cw[1] = 0.04
        cw[2] = 0.28
        cw[3] = 0.20
        cw[4] = 0.28
        cw[5] = 0.36
        cw[6] = 1.12
        cw[7] = 0.98
        cw[8] = 0.42
        cw[9] = float(orphan_scale)

    cnt = np.zeros(V, dtype=np.float64)
    cnt_all = np.zeros(V, dtype=np.float64)
    n_docs = len(offs)
    excl_sorted = sorted(int(d) for d in train_excl_set if 0 <= int(d) < n_docs)
    intervals = []
    cur = 0
    for d_ex in excl_sorted:
        if d_ex > cur:
            intervals.append((cur, d_ex))
        cur = d_ex + 1
    if cur < n_docs:
        intervals.append((cur, n_docs))

    use_rb = bool(repo_balance) and (repo_ids is not None) and (len(repo_ids) >= n_docs)
    doc_scale = None
    n_rb_repos = 0
    if use_rb:
        rids = np.asarray(repo_ids[:n_docs], dtype=np.int64)
        max_rid = int(rids.max()) if n_docs > 0 else -1
        # Assign unique singleton repo IDs for any unlabeled (< 0) docs
        eff_rid = np.where(rids >= 0, rids, np.arange(max(0, max_rid + 1), max(0, max_rid + 1) + n_docs, dtype=np.int64))
        repo_mass = {}
        chunk_toks = 8_000_000
        for da, db in intervals:
            d_lo = da
            while d_lo < db:
                p0 = int(offs[d_lo, 0])
                d_hi = d_lo + 1
                while d_hi < db and (int(offs[d_hi - 1, 1]) - p0) < chunk_toks:
                    d_hi += 1
                p1 = int(offs[d_hi - 1, 1])
                if p1 > p0:
                    t_sl = np.asarray(toks[p0:p1], dtype=np.int64)
                    c_sl = np.asarray(cats[p0:p1], dtype=np.uint8)
                    w_sl = cw[c_sl].copy()
                    starts = np.asarray(offs[d_lo:d_hi, 0], dtype=np.int64) - p0
                    w_sl[starts] = 0.0
                    w_sl[t_sl == int(eos_id)] = 0.0
                    ends = np.asarray(offs[d_lo:d_hi, 1], dtype=np.int64) - p0
                    csum = np.empty(len(w_sl) + 1, dtype=np.float64)
                    csum[0] = 0.0
                    np.cumsum(w_sl, out=csum[1:])
                    dmasses = csum[ends] - csum[starts]
                    for di_loc, dm in enumerate(dmasses):
                        if dm > 0.0:
                            r = int(eff_rid[d_lo + di_loc])
                            repo_mass[r] = repo_mass.get(r, 0.0) + float(dm)
                d_lo = d_hi
        n_rb_repos = len(repo_mass)
        doc_scale = np.zeros(n_docs, dtype=np.float64)
        for da, db in intervals:
            for d in range(da, db):
                rm = repo_mass.get(int(eff_rid[d]), 0.0)
                if rm > 0.0:
                    doc_scale[d] = 1.0 / math.sqrt(rm)

    n_used_docs = 0
    chunk_toks = 8_000_000
    for da, db in intervals:
        d_lo = da
        while d_lo < db:
            p0 = int(offs[d_lo, 0])
            d_hi = d_lo + 1
            while d_hi < db and (int(offs[d_hi - 1, 1]) - p0) < chunk_toks:
                d_hi += 1
            p1 = int(offs[d_hi - 1, 1])
            if p1 > p0:
                t_sl = np.asarray(toks[p0:p1], dtype=np.int64)
                c_sl = np.asarray(cats[p0:p1], dtype=np.uint8)
                w_sl = cw[c_sl].astype(np.float64, copy=True)
                starts = np.asarray(offs[d_lo:d_hi, 0], dtype=np.int64) - p0
                w_sl[starts] = 0.0
                w_sl[t_sl == int(eos_id)] = 0.0
                w_all = np.ones(len(t_sl), dtype=np.float64)
                w_all[starts] = 0.0
                w_all[t_sl == int(eos_id)] = 0.0
                if doc_scale is not None:
                    ends = np.asarray(offs[d_lo:d_hi, 1], dtype=np.int64) - p0
                    lens = ends - starts
                    # Only apply repeat when spans tile [p0, p1) contiguously (always true for packed memmap)
                    if int(lens.sum()) == len(w_sl) and int(starts[0]) == 0:
                        rep_sc = np.repeat(doc_scale[d_lo:d_hi], lens)
                        w_sl *= rep_sc
                        w_all *= rep_sc
                    else:
                        for di_loc in range(d_hi - d_lo):
                            sc_d = doc_scale[d_lo + di_loc]
                            w_sl[int(starts[di_loc]):int(ends[di_loc])] *= sc_d
                            w_all[int(starts[di_loc]):int(ends[di_loc])] *= sc_d
                cnt += np.bincount(t_sl, weights=w_sl, minlength=V)
                cnt_all += np.bincount(t_sl, weights=w_all, minlength=V)
            n_used_docs += (d_hi - d_lo)
            d_lo = d_hi

    tot_mass = float(cnt.sum())
    if tot_mass <= 0.0:
        z_v = np.zeros(V, dtype=np.float32)
        return z_v, z_v.copy(), {"mode": mode, "reason": "zero_mass", "elapsed_s": round(time.perf_counter() - t0, 4)}

    mpt = max(1e-3, float(mass_per_tok))
    ref_mass = mpt * float(V)
    scaled = cnt * (ref_mass / tot_mass)
    b_raw = np.log(scaled + 1.0)
    if center_mode == "lse0":
        shift = math.log((mpt + 1.0) * float(V))
    else:
        shift = float(b_raw.mean(dtype=np.float64))
    b_out = (b_raw - shift).astype(np.float32)

    # Smoothed clipped `<tool_args>` vs all-token PMI vector (`[-4, 4]`, centered under `p_args_sm`)
    tot_all = max(1e-9, float(cnt_all.sum()))
    pa_sm = (cnt * (ref_mass / tot_mass) + 1.0) / ((mpt + 1.0) * float(V))
    pall_sm = (cnt_all * (ref_mass / tot_all) + 1.0) / ((mpt + 1.0) * float(V))
    pmi_raw = np.clip(np.log(pa_sm / np.maximum(1e-15, pall_sm)), -4.0, 4.0)
    pmi_raw = pmi_raw - float(np.sum(pa_sm * pmi_raw))
    pmi_out = pmi_raw.astype(np.float32)

    m_max = float(b_out.max())
    lse_val = m_max + math.log(float(np.exp(b_out.astype(np.float64) - m_max).sum()))
    info = {
        "mode": mode,
        "center": center_mode,
        "repo_balance": bool(use_rb),
        "rb_repos": int(n_rb_repos),
        "mass_per_tok": mpt,
        "docs": int(n_used_docs),
        "tot_mass": round(tot_mass, 1),
        "nonzero_v": int(np.count_nonzero(cnt > 0)),
        "min": round(float(b_out.min()), 4),
        "max": round(float(b_out.max()), 4),
        "mean": round(float(b_out.mean()), 4),
        "std": round(float(b_out.std()), 4),
        "pmi_std": round(float(pmi_out.std()), 4),
        "lse": round(float(lse_val), 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return b_out, pmi_out, info


def _fast_extract_sub10_indices(src_toks, src_offs, src_dec) -> np.ndarray:
    """Fast deterministic `sha1(canon_repo_key).endswith('0')` 10%-repo slice for rapid ablations."""
    keep = []
    for i in range(len(src_offs)):
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        txt = src_dec.decode_slice(src_toks, slo, min(shi, slo + 2048))
        m = REPO_RE.search(txt)
        rk = EE.canon_repo_key(m.group(1)) if m else ""
        if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
            keep.append(i)
    return np.array(keep, dtype=np.int64)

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


def _rank0_pre_cuda_fused_setup(args, train_dir, tok_src_path, src_toks, src_offs, src_dec, ready_flag):
    global _FUSED_SETUP_CTX
    if True:
        # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

        # 1b. Optional Group B `[B][15m-sub10]` slice (`sha1(repo_key).endswith("0")`, exact 215-repo / 3,709-sess slice)
        sub10_idx = None
        if bool(args.sub10):
            t_s10 = time.perf_counter()
            sub10_idx = _fast_extract_sub10_indices(src_toks, src_offs, src_dec)
            if len(sub10_idx) == 0:
                raise RuntimeError("--sub10 enabled but fast_extract_sub10_indices found 0 docs")
            print(
                f"[sub10] sha1(repo_key).endswith('0'): {len(sub10_idx)}/{len(src_offs)} docs "
                f"({100.0 * len(sub10_idx) / max(1, len(src_offs)):.2f}%) in {time.perf_counter() - t_s10:.2f}s",
                flush=True,
            )

        # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores (strictly on active primary slice!)
        t_tok0 = time.perf_counter()
        src_offs_fit = src_offs[sub10_idx] if sub10_idx is not None else src_offs
        pre_hold_src = set()
        if (args.val_docs > 0 or args.swa_enable) and len(src_offs_fit) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs_fit), size=min(128, len(src_offs_fit) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)
        pre_extra_root = os.path.join(train_dir, "extra")
        if not os.path.isdir(pre_extra_root):
            pre_extra_root = os.path.join(args.data, "extra")
        ctok = fit_copy_tokenizer(
            src_toks, src_offs_fit, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            use_sys_macro=bool(args.sys_body_macro),
            strip_sys_bpe=bool(args.sys_macro_strip_bpe),
            extra_root=pre_extra_root if (bool(args.use_extra) and bool(args.sys_body_macro) and float(args.extra_mix_prob) > 0.0) else "",
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if sub10_idx is not None:
            cal_mb_s = 0.0
            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                doc_indices = sub10_idx[:min(len(sub10_idx), max(96, args.max_steps * args.batch * 10))]
            else:
                doc_indices = sub10_idx
            n_use = len(doc_indices)
        elif 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
            doc_indices = np.linspace(0, n_total - 1, n_use, dtype=np.int64) if n_use < n_total else np.arange(n_total, dtype=np.int64)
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
            "n_sys_macros": int(len(ctok.system_bodies)),
        }
        tmp_flag = ready_flag + f".tmp.{os.getpid()}"
        with open(tmp_flag, "w", encoding="utf-8") as f_rf:
            json.dump(ready_info, f_rf)
        os.replace(tmp_flag, ready_flag)
        toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
        cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
        return (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, tmp_dir, ready_info,
        )


def resolve_train_and_extra_dirs(data_arg: str):
    cand_train = os.path.join(data_arg, "train")
    if os.path.isdir(cand_train):
        train_dir = cand_train
    elif os.path.isfile(os.path.join(data_arg, "tokens.bin")) or os.path.isfile(os.path.join(data_arg, "offsets.bin")):
        train_dir = data_arg
    else:
        train_dir = cand_train
    if os.path.isdir(os.path.join(train_dir, "extra")):
        extra_parent = train_dir
    elif os.path.isdir(os.path.join(data_arg, "extra")):
        extra_parent = data_arg
    else:
        extra_parent = train_dir
    return train_dir, extra_parent


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    train_dir, _ = resolve_train_and_extra_dirs(args.data)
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
        try:
            return _rank0_pre_cuda_fused_setup(
                args, train_dir, tok_src_path, src_toks, src_offs, src_dec, ready_flag
            )
        except Exception as _pre_exc:
            try:
                err_flag = ready_flag + f".err.{os.getpid()}"
                with open(err_flag, "w", encoding="utf-8") as f_ef:
                    json.dump({"ts": time.time(), "error": repr(_pre_exc)}, f_ef)
                os.replace(err_flag, ready_flag)
            except Exception:
                pass
            raise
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
        if "error" in ready_info:
            raise RuntimeError(f"Rank-0 pre-CUDA setup failed: {ready_info['error']}")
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
    t_wall0 = _T0_IMPORT
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    extra_engine = None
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
            k_val_eval = min(4, max(2, len(offs) // 32)) if (args.val_docs > 0 or args.swa_enable or args.pema_enable or args.temp_cal or args.id_tau_cal) else 0
            k_seen_eval = min(4, max(2, len(offs) // 32)) if args.seen_eval_docs > 0 else 0
        else:
            k_val_eval = int(args.val_docs) if (args.val_docs > 0 or args.swa_enable or args.pema_enable or args.temp_cal or args.id_tau_cal) else 0
            k_seen_eval = int(args.seen_eval_docs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        active_meta = None
        if rank == 0:
            try:
                if os.environ.get("NANOTB_TEST_RANK0_FAIL", "0") == "1":
                    raise RuntimeError("Simulated rank-0 failure for collective 8-rank teardown test")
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
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    golden_part_tile=bool(args.golden_part_tile),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                if bool(args.two_phase_curr):
                    p_inc_cool, _, cool_sel_stats = compute_selection_plan(
                        offs, active_meta, prompt_hashes, train_excl_set,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        golden_part_tile=bool(args.golden_part_tile),
                        tier_a_frac=args.cool_tier_a_frac,
                        repo_alpha=args.cool_repo_alpha,
                        res0_rel=args.cool_res0_rel,
                        dup_rel=args.cool_dup_rel,
                    )
                    sel_stats["cool_res1_share"] = cool_sel_stats.get("res1_share", None)
                else:
                    p_inc_cool = p_inc
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                plan_pkg = (
                    "ok",
                    shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, p_inc_cool, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                )
            except Exception as _exc:
                traceback.print_exc()
                plan_pkg = ("__ERR__", repr(_exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg[0] == "__ERR__":
            raise RuntimeError(f"rank0 plan_pkg failed: {plan_pkg[1]}")
        (
            _plan_tag,
            shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc, p_inc_cool, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        seen_eval_docs = pick_seen_eval_docs(offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len)
        cool_phase_active = False
        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        # 4b. Compute Scale-Invariant `<tool_args>`-only `lse=0` Head Marginal Bias + Clipped PMI Vector (`0%` holdout/dev leak)
        head_marg_vec_cpu = np.zeros(ctok.vocab_size, dtype=np.float32)
        pmi_vec_cpu = np.zeros(ctok.vocab_size, dtype=np.float32)
        head_marg_info = {"mode": str(args.head_marginal)}
        if args.head_marginal != "none":
            if rank == 0:
                try:
                    head_marg_vec_cpu, pmi_vec_cpu, head_marg_info = compute_head_marginal_bias(
                        toks=toks,
                        cats=cats_mmap,
                        offs=offs,
                        train_excl_set=train_excl_set,
                        vocab_size=ctok.vocab_size,
                        eos_id=ctok.eos_id,
                        mode=str(args.head_marginal),
                        mass_per_tok=float(args.head_marginal_mass),
                        center_mode=str(args.head_marginal_center),
                        orphan_scale=float(args.orphan_scale if args.orphan_damp else 1.0),
                        repo_ids=repo_ids,
                        repo_balance=bool(args.head_marginal_repo_balance),
                    )
                    print(f"[head_marginal] {head_marg_info}", flush=True)
                except Exception as exc:
                    traceback.print_exc()
                    head_marg_vec_cpu = np.zeros(ctok.vocab_size, dtype=np.float32)
                    pmi_vec_cpu = np.zeros(ctok.vocab_size, dtype=np.float32)
                    head_marg_info = {"mode": str(args.head_marginal), "failed": str(exc)}
            hm_pair_gpu = torch.from_numpy(np.stack([head_marg_vec_cpu, pmi_vec_cpu], axis=0)).to(
                device=device, dtype=torch.float32
            )
            if use_ddp:
                dist.broadcast(hm_pair_gpu, src=0)
            head_marg_gpu = hm_pair_gpu[0].contiguous()
            pmi_vec_gpu = hm_pair_gpu[1].contiguous() if bool(args.pmi_cal) else None
        else:
            head_marg_gpu = None
            pmi_vec_gpu = None

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            T2 = T_final
            B2 = B_final
            if int(args.stage3_double_batch) > 0:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T_final, B_final * 2, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 2.0)]

        # 5b. Zero-Hardcoding Async Extra Engine v2 (DocDSIR-Density + Native-Uniform/Aligned-Damped PDLW + Schema Alignment)
        extra_prob_holder = [0.0]
        extra_plan = None
        extra_paused = False
        _, extra_data_dir = resolve_train_and_extra_dirs(args.data)
        if bool(args.use_extra) and float(args.extra_mix_prob) > 0.0 and os.path.isdir(os.path.join(extra_data_dir, "extra")):
            extra_plan = EE.calibrate_extra_corpus(
                data_dir=extra_data_dir,
                src_toks=src_toks,
                src_offs=src_offs,
                src_dec=src_dec,
                meta=active_meta,
                holdout_set=train_excl_set,
                doc_indices=doc_indices,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                seed=args.seed,
                dsir_sub_margin=float(args.extra_dsir_margin),
                dsir_sub_tau=float(args.extra_dsir_tau),
                dsir_doc_tau=float(args.extra_doc_tau),
                extra_res1_only=bool(args.extra_res1_only),
            )
            if extra_plan is not None:
                if rank == 0:
                    try:
                        holdout_repo_set = set()
                        train_all_repo_set = set()
                        train_res1_repo_set = set()
                        if active_meta is not None and len(active_meta) >= 2:
                            am_res, am_repos, _ = active_meta
                            for i_r, rk_s in enumerate(am_repos):
                                if rk_s:
                                    ck = EE.canon_repo_key(rk_s)
                                    if ck:
                                        train_all_repo_set.add(ck)
                                        if int(am_res[i_r]) != 0:
                                            train_res1_repo_set.add(ck)
                            for di in val_eval_docs:
                                if 0 <= int(di) < len(am_repos) and am_repos[int(di)]:
                                    holdout_repo_set.add(EE.canon_repo_key(am_repos[int(di)]))
                            for di in train_excl_set:
                                if 0 <= int(di) < len(am_repos) and am_repos[int(di)]:
                                    holdout_repo_set.add(EE.canon_repo_key(am_repos[int(di)]))
                        if repo_fb_list:
                            for di in val_eval_docs:
                                if 0 <= int(di) < len(repo_fb_list) and repo_fb_list[int(di)]:
                                    holdout_repo_set.add(EE.canon_repo_key(repo_fb_list[int(di)]))
                            for di in train_excl_set:
                                if 0 <= int(di) < len(repo_fb_list) and repo_fb_list[int(di)]:
                                    holdout_repo_set.add(EE.canon_repo_key(repo_fb_list[int(di)]))
                            if not train_all_repo_set:
                                for rk_fb in repo_fb_list:
                                    if rk_fb:
                                        ck = EE.canon_repo_key(rk_fb)
                                        if ck:
                                            train_all_repo_set.add(ck)
                        holdout_repo_set.discard("")
                        train_all_repo_set.discard("")
                        train_res1_repo_set.discard("")
                        train_res0_only_set = train_all_repo_set - train_res1_repo_set - holdout_repo_set
                        repo_sets_pkg = (sorted(holdout_repo_set), sorted(train_all_repo_set), sorted(train_res0_only_set))
                    except Exception:
                        traceback.print_exc()
                        repo_sets_pkg = ([], [], [])
                else:
                    repo_sets_pkg = None
                if use_ddp:
                    rs_box = [repo_sets_pkg]
                    dist.broadcast_object_list(rs_box, src=0)
                    repo_sets_pkg = rs_box[0]
                hold_repos, train_all_repos, train_res0_only_repos = (
                    (set(repo_sets_pkg[0]), set(repo_sets_pkg[1]), set(repo_sets_pkg[2]))
                    if isinstance(repo_sets_pkg, tuple)
                    else (set(), set(), set())
                )
                extra_engine = EE.ExtraCorpusEngine(
                    plan=extra_plan,
                    ctok=ctok,
                    tagger=tagger,
                    encode_fn=lambda _ct, _tx: _ct.encode(_tx),
                    excl_repos=hold_repos,
                    init_T=stages[0][0],
                    rank=rank,
                    world=world,
                    seed=args.seed + 31337,
                    stride=int(args.extra_stride),
                    ctx_warmup=min(int(args.ctx_warmup), stages[0][0] // 4),
                    train_all_repos=train_all_repos,
                    train_res0_only_repos=train_res0_only_repos,
                    sub10_match=bool(args.extra_sub10_match),
                    use_pdlw=bool(args.extra_use_pdlw),
                    use_doc_density_filter=bool(args.extra_doc_density_filter),
                    task_dedup_cap=int(args.extra_task_dedup_cap),
                    prefix_ramp=bool(args.prefix_ramp),
                    prefix_ramp_lo=int(args.prefix_ramp_lo),
                    prefix_ramp_hi=int(args.prefix_ramp_hi),
                    prefix_ramp_min=float(args.prefix_ramp_min),
                    retag_rot_win=bool(args.retag_rot_win),
                )
                extra_engine.start()
                if rank == 0:
                    print(
                        f"[extra_engine] started on {world} ranks: active={len(extra_plan['active_subsets'])} "
                        f"holdout_repos={len(hold_repos)} res0_only_repos={len(train_res0_only_repos)} "
                        f"p_floor={args.extra_mix_floor} p_max={args.extra_mix_prob} "
                        f"anneal=[{args.extra_anneal_start},{args.extra_anneal_end}] "
                        f"pdlw={bool(args.extra_use_pdlw)} doc_density={bool(args.extra_doc_density_filter)} "
                        f"task_dedup_cap={int(args.extra_task_dedup_cap)}",
                        flush=True,
                    )

        one_win_eff = bool(args.one_win_per_sess) and not bool(args.golden_part_tile)
        prim_train_toks = _calc_effective_prim_toks(offs, p_inc, train_excl_set, T_final, one_win_eff)
        prim_tokens_seen = 0.0

        arg_csum_arr, arg_blk_sz = (
            build_arg_cumsum(cats_mmap, blk=min(256, max(1, T_final // 64)))
            if one_win_eff and (float(args.argdense_prop_alpha) >= 0.0 or int(args.argdense_k) > 1)
            else (None, 256)
        )

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        # 5. Build Unlooped `12L x 1-pass` `BoundFull[5,11]` (`D=1536, blk=6`) attention-area cost model + trunk config
        hd_cfg = int(args.head_dim)
        d_rel_cfg = int(args.d_rel)
        mcfg = dict(
            M.CONFIG,
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            hidden=int(args.hidden),
            inter=int(args.mlp_dim),
            layers=int(args.layers),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=hd_cfg,
            seq_len=int(T_final),
            sliding_window_size=int(args.sliding_window_size),
            d_rel=d_rel_cfg,
            rel_extent=int(args.rel_extent),
            qk_l2_clip_threshold=round(2.0 * math.sqrt(hd_cfg), 6),
            rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel_cfg), 6),
            sconv_kernel_size=int(args.sconv_kernel_size),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            full_attn_every=int(args.full_attn_every),
            full_attn_offset=int(args.full_attn_offset),
            ar_reset_boundary=bool(args.ar_reset_boundary),
            use_fourier_rel=bool(args.use_fourier_rel),
            fourier_rel_near=int(args.fourier_rel_near),
            fourier_rel_freqs=int(args.fourier_rel_freqs),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_num_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            checkpoint_loop=int(args.checkpoint_loop),
            use_smear=bool(args.use_smear),
            use_sublayer_scale=bool(args.use_sublayer_scale),
            post_attn_scale_init=float(args.post_attn_scale_init),
            post_mlp_scale_init=float(args.post_mlp_scale_init),
            use_q_canon=bool(args.use_q_canon),
            use_canon_d=bool(args.use_canon_d),
            use_dense_ve=bool(args.use_dense_ve),
            use_boundary_msar=bool(args.use_boundary_msar),
            msar_mode=str(args.msar_mode),
            x0_mlp_mode=str(args.x0_mlp_mode),
            x0_mlp_init=float(args.x0_mlp_init),
            use_lexmix=bool(args.use_lexmix),
            use_xsa_full=bool(args.use_xsa_full),
            learn_head_bias=bool(args.learn_head_bias),
            indep_head=bool(args.indep_head),
            emb_drop=float(args.emb_drop),
        )
        layer_windows = []
        sw_cfg = int(mcfg["sliding_window_size"])
        n_lay_cfg = int(mcfg["layers"])
        n_lp = int(mcfg["loop_num_passes"])
        fa_every = max(1, int(mcfg["full_attn_every"]))
        fa_off = int(mcfg["full_attn_offset"]) % fa_every
        if n_lp <= 1:
            if max_local_toks > 32768 and n_lay_cfg >= 16 and int(mcfg["checkpoint_loop"]) == 0:
                mcfg["checkpoint_loop"] = 1
                mcfg["loop_start"] = min(6, n_lay_cfg // 4)
                mcfg["loop_end"] = max(mcfg["loop_start"], n_lay_cfg - mcfg["loop_start"])
            for l_i in range(n_lay_cfg):
                layer_windows.append(-1 if ((l_i % fa_every) == fa_off) else sw_cfg)
        else:
            ls_i, le_i = int(mcfg["loop_start"]), int(mcfg["loop_end"])
            for l_i in range(ls_i):
                layer_windows.append(-1 if ((l_i % fa_every) == fa_off) else sw_cfg)
            for _ in range(n_lp):
                for l_i in range(ls_i, le_i):
                    layer_windows.append(-1 if ((l_i % fa_every) == fa_off) else sw_cfg)
            for l_i in range(le_i, n_lay_cfg):
                layer_windows.append(-1 if ((l_i % fa_every) == fa_off) else sw_cfg)

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                golden_part_tile=bool(args.golden_part_tile),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
                arg_csum=arg_csum_arr,
                arg_blk=arg_blk_sz,
                prop_alpha=float(args.argdense_prop_alpha),
                argdense_k=int(args.argdense_k),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Build Scaled D=1024 Inkling 2 Mini + All 5 Group D SM90 Kernels + DualSurface + ShardedInklingMuonH
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        if head_marg_gpu is not None:
            with torch.no_grad():
                model.head_bias.copy_(head_marg_gpu)
            head_bias_arg = model.head_bias if (bool(args.learn_head_bias) or bool(model.head_bias.any().item())) else None
        else:
            head_bias_arg = model.head_bias if bool(args.learn_head_bias) else None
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
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False
        canond_ok = (
            M._INK_CANOND.self_check(device)
            if (bool(args.use_canon_d) and device.type == "cuda" and getattr(M, "_INK_CANOND", None) is not None)
            else False
        )

        if args.compile and device.type == "cuda":
            M.compile_blocks(dynamic=False)
            OZ.compile_optim_helpers()

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            head_row_eq=float(args.head_row_eq),
            emb_wd=float(args.emb_wd),
            head_bias_lr_scale=float(args.head_bias_lr_scale),
            canon_d_lr_scale=float(args.canon_d_lr_scale),
        )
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

        # 12-Category LUTs (`0..8` + `9:args_copy_orphan/damped` + `10:empty_args_masked` + `11:aligned_args_synth`)
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        aln_synth_w = float(args.extra_aligned_synth_scale)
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
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, aln_synth_w],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w, 0.0, aln_synth_w],
            dtype=torch.float32, device=device,
        )
        if args.ctx_only_conj:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, False, False, True, False, False, False],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, True, True, True, True, False, True],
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

        base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        head_works = []
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else min(0.25, float(anneal_min) * (0.25 / 0.15))
        anneal_min_src = 1.0 if anneal_min >= 0.999 else min(0.50, float(anneal_min) * (0.50 / 0.15))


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
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
            do_swa_snap: bool = False, do_pema_snap: bool = False,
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

            if valid.dtype == torch.bool:
                valid_mask = valid
                vf = valid.to(torch.float32)
            else:
                valid_mask = valid > 0
                vf = valid.to(torch.float32) * (1.0 / 255.0)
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
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9) | (cat_tgt == 11)).to(torch.float32) * vf

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid_mask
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
                    vf2 = vf[1:] * valid_mask[:-1].to(torch.float32)
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2
                    k2 = min(mtp_cap, N_loc - 1)
                    if args.unbiased_mtp:
                        idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                        w2_sel = w2_cand.index_select(0, idx2)
                    else:
                        w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    vf3 = vf[2:] * (valid_mask[:-2] & valid_mask[1:-1]).to(torch.float32)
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

            h = model.hidden(ids, cu, mx)
            if do_prof:
                ev1.record()

            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
                0.0, False, 0.0, float(args.z_loss), None, head_bias_arg,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                hb_det = head_bias_arg.detach() if head_bias_arg is not None else None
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
                        0.0, False, 0.0, 0.0, None, hb_det,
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
                        0.0, False, 0.0, 0.0, None, hb_det,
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

            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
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
                    mtp_ratio = lr_cur / max(1e-12, peak_lr)
                    mtp_lr = peak_mtp_lr * mtp_ratio
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = 0.01 * mtp_ratio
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
            return loss_main, st

        # 7. Collective-Safe 3-Level Warmup HBM Preflight Guard (`0:none -> 1:middle -> 2:all`, zero NCCL inside try/except)
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        if device.type == "cuda" and int(model.c.get("loop_num_passes", 1)) <= 1 and int(model.c.get("checkpoint_loop", 0)) < 2:
            T_max_s, B_max_s, _ = max(stages, key=lambda sb: (sb[1] // max(1, world)) * sb[0])
            guard_loader = StageLoader(
                toks, cats_mmap, T_max_s, B_max_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                canon_lut=tagger.canon_lut, prefix_ramp=bool(args.prefix_ramp),
                prefix_ramp_lo=int(args.prefix_ramp_lo), prefix_ramp_hi=int(args.prefix_ramp_hi),
                prefix_ramp_min=float(args.prefix_ramp_min), retag_rot_win=bool(args.retag_rot_win),
            )
            b_guard = guard_loader.next(device)
            guard_loader.stop()
            g_ids, g_cu, g_mx, g_tgt = b_guard[0], b_guard[1], b_guard[2], b_guard[5]
            while True:
                cur_cm = int(model.c.get("checkpoint_loop", 0))
                opt.zero_grads()
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                need_stepdown = 0
                peak_gib = 0.0
                oom_hit = False
                try:
                    h_g = model.hidden(g_ids, g_cu, g_mx)
                    h_det = h_g.detach().requires_grad_(True)
                    n_tok_g = int(h_det.shape[0])
                    W_det_g = opt.head_act.detach()
                    for c0 in range(0, n_tok_g, ce_chunk_eff):
                        c1 = min(n_tok_g, c0 + ce_chunk_eff)
                        lc = F.linear(h_det[c0:c1].to(W_det_g.dtype), W_det_g)
                        loss_c = F.cross_entropy(lc.float(), g_tgt[c0:c1].long(), reduction="sum") / float(max(1, n_tok_g))
                        loss_c.backward()
                        del lc, loss_c
                    h_g.backward(h_det.grad)
                    del h_g, h_det
                    torch.cuda.synchronize(device)
                    peak_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
                    if peak_gib > 68.0 and cur_cm < 2:
                        need_stepdown = 1
                except (torch.cuda.OutOfMemoryError, RuntimeError) as _oom_e:
                    if "out of memory" in str(_oom_e).lower() and cur_cm < 2:
                        oom_hit = True
                        need_stepdown = 1
                    else:
                        raise
                opt.zero_grads()
                torch.cuda.empty_cache()
                guard_t = torch.tensor([float(need_stepdown), float(peak_gib)], dtype=torch.float32, device=device)
                if use_ddp:
                    dist.all_reduce(guard_t, op=dist.ReduceOp.MAX)
                need_any = int(guard_t[0].item() > 0.5)
                max_peak_gib = float(guard_t[1].item())
                if need_any and cur_cm < 2:
                    nxt_cm = cur_cm + 1
                    model.c["checkpoint_loop"] = nxt_cm
                    mcfg["checkpoint_loop"] = nxt_cm
                    if rank == 0:
                        print(
                            f"[hbm_guard] stepdown ckpt_mode {cur_cm}->{nxt_cm} "
                            f"(max_peak={max_peak_gib:.2f}GiB oom={oom_hit} N_loc={max_local_toks})",
                            flush=True,
                        )
                else:
                    if rank == 0:
                        print(
                            f"[hbm_guard] ok ckpt_mode={cur_cm} max_peak={max_peak_gib:.2f}GiB (N_loc={max_local_toks})",
                            flush=True,
                        )
                    break
            del b_guard, g_ids, g_cu, g_mx, g_tgt
            torch.cuda.empty_cache()

        # 7b. Fast unclocked kernel/allocator warmup across distinct `N_loc` shapes + `no_grad` eval graph warmup
        seen_n_loc = set()
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            n_loc_s = (B_s // max(1, world)) * T_s
            if n_loc_s in seen_n_loc:
                continue
            seen_n_loc.add(n_loc_s)
            n_warm = 2 if (len(seen_n_loc) == 1 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                canon_lut=tagger.canon_lut, prefix_ramp=bool(args.prefix_ramp),
                prefix_ramp_lo=int(args.prefix_ramp_lo), prefix_ramp_hi=int(args.prefix_ramp_hi),
                prefix_ramp_min=float(args.prefix_ramp_min), retag_rot_win=bool(args.retag_rot_win),
            )
            for w_k in range(n_warm):
                b_warm = warm_loader.next(device)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                if w_k == 0 and args.compile and device.type == "cuda" and n_loc_s == max_local_toks:
                    with torch.no_grad():
                        model.eval()
                        _ = model.hidden(b_warm[0], b_warm[1], b_warm[2])
                        model.train()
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
            extra_engine=extra_engine, extra_prob_holder=extra_prob_holder,
            canon_lut=tagger.canon_lut, prefix_ramp=bool(args.prefix_ramp),
            prefix_ramp_lo=int(args.prefix_ramp_lo), prefix_ramp_hi=int(args.prefix_ramp_hi),
            prefix_ramp_min=float(args.prefix_ramp_min), retag_rot_win=bool(args.retag_rot_win),
        )
        first_batch = loader.next(device)

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size}(sys_macros={len(ctok.system_bodies)}) conj={conj_stats} "
                f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                f"inkling_triton={M._HAS_TRITON} canond={canond_ok} ckpt_mode={int(model.c.get('checkpoint_loop', 0))} pcounts={model.param_counts()} "
                f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                f"probe11={[int(x) for x in probe_counts.tolist()]} "
                f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            budget_s = min(raw_budget_s, max(30.0, float(args.target_train_wall) - wall_so_far - 7.5))
        else:
            budget_s = raw_budget_s
        milestone_steps = {int(x.strip()) for x in args.eval_milestones.split(",") if x.strip()}
        if smoke_small and args.max_steps > 0:
            milestone_steps = {max(1, int(args.max_steps) // 2)}
        post_cal_reserve_s = 7.0 if (args.swa_enable or args.pema_enable or args.temp_cal or args.id_tau_cal) else 0.5
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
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
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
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

            # Pass-gated adaptive mixing + pure-target cooldown annealing for Async Extra Engine v2
            if extra_engine is not None:
                p_cur = EE.compute_extra_mix_prob(
                    t_frac_sched,
                    float(args.extra_mix_prob),
                    anneal_start=float(args.extra_anneal_start),
                    anneal_end=float(args.extra_anneal_end),
                    primary_pass=(prim_tokens_seen / prim_train_toks),
                    p_floor=float(args.extra_mix_floor),
                    pass_start=float(args.extra_pass_start),
                    pass_full=float(args.extra_pass_full),
                )
                extra_prob_holder[0] = p_cur
                prim_tokens_seen += float(cur_B * cur_T) * (1.0 - p_cur)
                if (not extra_paused) and (t_frac_sched >= float(args.extra_anneal_end)):
                    extra_paused = True
                    extra_engine.set_paused(True)
                    if rank == 0:
                        print(
                            f"[extra_engine] cooldown reached (t_frac={t_frac_sched:.3f}): paused, "
                            f"p_extra=0.000, r0_stats={extra_engine.stats()}",
                            flush=True,
                        )
            else:
                prim_tokens_seen += float(cur_B * cur_T)

            # Live Two-Phase Pure-Target Cooldown Resampler Swap (`0` collective calls — `p_inc_cool` already broadcast)
            if bool(args.two_phase_curr) and (not cool_phase_active) and (t_frac_sched >= float(args.cool_phase_start)):
                cool_phase_active = True
                resampler_box[0] = GoldenEpochResampler(p_inc_cool, repo_ids, train_excl_set, seed=args.seed + 777)
                epoch_cache.clear()
                if rank == 0:
                    print(
                        f"[two_phase_curr] switched to pure-target cooldown mix at t_frac={t_frac_sched:.3f} "
                        f"(tier_a={args.cool_tier_a_frac}, repo_a={args.cool_repo_alpha}, "
                        f"res0={args.cool_res0_rel}, dup={args.cool_dup_rel})",
                        flush=True,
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
                decay_shape=args.decay_shape,
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            do_swa_snap = bool(args.swa_enable) and (
                (step % max(1, int(args.swa_every)) == 0)
                or (args.max_steps > 0 and step >= args.max_steps - 1)
            )
            do_pema_snap = bool(args.pema_enable) and (
                (step % max(1, int(args.pema_every)) == 0)
                or (args.max_steps > 0 and step >= args.max_steps - 1)
            )
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap,
            )

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if (step in milestone_steps) and (not should_finalize_now) and (len(val_eval_docs) > 0 or len(seen_eval_docs) > 0):
                t_ms0 = time.perf_counter()
                seen_bpb, seen_b = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world,
                    head_weight=opt.head_act, pad_len=max_local_toks,
                )
                unseen_bpb, unseen_b = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                    head_weight=opt.head_act, pad_len=max_local_toks,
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
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, pad_len=max_local_toks
                )
                cand_scores = {"live": round(bpb_live, 6)}
                best_mode = "live"
                best_alpha = 0.0
                best_bpb = bpb_live
                has_swa = bool(args.swa_enable) and opt.swa_count >= 1
                has_pema = bool(args.pema_enable) and opt.pema_count >= 1
                if (has_swa or has_pema) and len(val_eval_docs) > 0 and val_b > 0:
                    live_bak = None
                    if has_swa:
                        alphas_swa = (1.0,) if smoke_small else (0.75, 1.0)
                        for a_try in alphas_swa:
                            live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
                            bpb_a, _ = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, pad_len=max_local_toks
                            )
                            cand_scores[f"swa:{a_try}"] = round(bpb_a, 6)
                            if bpb_a < best_bpb - 1e-5:
                                best_bpb = bpb_a
                                best_mode = "swa"
                                best_alpha = float(a_try)
                    if has_pema:
                        alphas_pema = (1.0,) if smoke_small else (0.75, 1.0)
                        for a_try in alphas_pema:
                            live_bak = opt.sync_pema_to_model(alpha=a_try, live_adam_backup=live_bak)
                            bpb_a, _ = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, pad_len=max_local_toks
                            )
                            cand_scores[f"pema:{a_try}"] = round(bpb_a, 6)
                            if bpb_a < best_bpb - 1e-5:
                                best_bpb = bpb_a
                                best_mode = "pema"
                                best_alpha = float(a_try)
                    if best_mode == "swa" and best_alpha > 0.0:
                        opt.sync_swa_to_model(alpha=best_alpha, live_adam_backup=live_bak)
                    elif best_mode == "pema" and best_alpha > 0.0:
                        opt.sync_pema_to_model(alpha=best_alpha, live_adam_backup=live_bak)
                    else:
                        opt.restore_live_model(live_bak)
                    del live_bak

                # Save snapshot counts & free SWA/PEMA buffers BEFORE post-hoc calibration to maximize GPU HBM headroom
                n_swa_snaps = int(opt.swa_count)
                n_pema_snaps = int(opt.pema_count)
                opt.swa_free()

                # Bit-exact compile-away fold of DualSurface BEFORE `inv_tau` calibration so `inv_tau` scales the exact final head!
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                    model.surface_rows = None
                if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                    model.head_surface_rows = None

                best_inv_tau = 1.0
                best_delta_pmi = 0.0
                if args.temp_cal and len(val_eval_docs) > 0 and val_b > 0:
                    inv_tau_star, delta_pmi_star, _, bpb_tau, _ = calibrate_head_inv_tau_unseen(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                        pad_len=max_local_toks,
                        pmi_vec=(pmi_vec_gpu if bool(args.pmi_cal) else None),
                    )
                    cand_scores[f"cal:{inv_tau_star}:{delta_pmi_star}"] = round(bpb_tau, 6)
                    if (inv_tau_star != 1.0 or delta_pmi_star != 0.0) and bpb_tau < best_bpb - 2e-5:
                        best_inv_tau = float(inv_tau_star)
                        best_delta_pmi = float(delta_pmi_star)
                        if best_inv_tau != 1.0:
                            model.lm_head.weight.data.mul_(best_inv_tau)
                            if model.head_bias is not None and model.head_bias.numel() > 0:
                                model.head_bias.data.mul_(best_inv_tau)
                        if best_delta_pmi != 0.0 and pmi_vec_gpu is not None and model.head_bias is not None:
                            model.head_bias.data.add_(pmi_vec_gpu.to(model.head_bias.dtype), alpha=best_delta_pmi)
                        model.mark_weights_dirty()
                        best_bpb = bpb_tau

                id_tau_info = {"enabled": bool(args.id_tau_cal), "accepted": False}
                if bool(args.id_tau_cal) and len(val_eval_docs) >= 4 and val_b > 0:
                    acc_idtau, id_tau_vec, id_tau_info = calibrate_id_inv_tau_unseen(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, repo_ids, rank, world,
                        pad_len=max_local_toks,
                        repo_cap=float(args.id_tau_repo_cap),
                        min_sel_bytes=(64 if smoke_small else 2048),
                    )
                    if acc_idtau and id_tau_vec is not None:
                        model.id_inv_tau.data.copy_(id_tau_vec.to(device=model.id_inv_tau.device, dtype=model.id_inv_tau.dtype))
                        model.mark_weights_dirty()
                        sel_gain_idtau = max(0.0, float(id_tau_info.get("sel_gain_bpb", 0.0)))
                        best_bpb = best_bpb - sel_gain_idtau
                        cand_scores[f"id_tau:m={id_tau_info.get('m')}"] = round(best_bpb, 6)

                seen_fin, seen_b_fin = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world, pad_len=max_local_toks
                )
                fin_rec = {
                    "tag": "final_post_cal",
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "seen_train_bpb": round(seen_fin, 6),
                    "unseen_val_bpb": round(best_bpb, 6),
                    "mem_gap_bpb": round(best_bpb - seen_fin, 6),
                    "seen_bytes": int(seen_b_fin),
                    "unseen_bytes": int(val_b),
                    "selected_mode": best_mode,
                    "selected_alpha": best_alpha,
                    "inv_tau": best_inv_tau,
                    "delta_pmi": best_delta_pmi,
                    "id_tau_accepted": bool(id_tau_info.get("accepted", False)),
                    "id_tau_sel_gain": float(id_tau_info.get("sel_gain_bpb", 0.0)),
                }
                milestone_log.append(fin_rec)
                swa_info = {
                    "enabled": bool(args.swa_enable),
                    "pema_enabled": bool(args.pema_enable),
                    "temp_cal": bool(args.temp_cal),
                    "pmi_cal": bool(args.pmi_cal),
                    "id_tau_cal": bool(args.id_tau_cal),
                    "swa_snapshots": n_swa_snaps,
                    "pema_snapshots": n_pema_snaps,
                    "selected_mode": best_mode,
                    "selected_alpha": best_alpha,
                    "inv_tau": best_inv_tau,
                    "delta_pmi": best_delta_pmi,
                    "id_tau": id_tau_info,
                    "live_bpb": round(bpb_live, 6),
                    "selected_bpb": round(best_bpb, 6),
                    "delta_bpb": round(best_bpb - bpb_live, 6),
                    "candidates": cand_scores,
                    "val_bytes": int(val_b),
                    "eval_s": round(time.perf_counter() - t_swa0, 2),
                }
                if rank == 0:
                    print(f"[swa_select] {swa_info}", flush=True)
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
                    ctrl_t[0] = float(clock.total())
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not should_finalize_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = clock.total()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
            if finalized_in_clock or not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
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
                        ctrl_t[0] = float(clock.total())
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    if use_ddp:
                        cur_sync_t = torch.tensor([float(ep_next), float(frac_next)], dtype=torch.float64, device=device)
                        dist.broadcast(cur_sync_t, src=0)
                        ep_next = int(round(float(cur_sync_t[0].item())))
                        frac_next = float(cur_sync_t[1].item())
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
                                        golden_part_tile=bool(args.golden_part_tile),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                    )
                                    if bool(args.two_phase_curr):
                                        p_inc2_cool, _, cool_sel_stats2 = compute_selection_plan(
                                            offs, act_m2, prompt_hashes, excl2,
                                            T=args.seq_len,
                                            one_win_per_sess=bool(args.one_win_per_sess),
                                            golden_part_tile=bool(args.golden_part_tile),
                                            tier_a_frac=args.cool_tier_a_frac,
                                            repo_alpha=args.cool_repo_alpha,
                                            res0_rel=args.cool_res0_rel,
                                            dup_rel=args.cool_dup_rel,
                                        )
                                        sel_stats2["cool_res1_share"] = cool_sel_stats2.get("res1_share", None)
                                    else:
                                        p_inc2_cool = p_inc2
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_ptr_fit"] = len(fit2)
                                    sel_stats2["n_val_eval"] = len(val2)
                                    hs_pkg = (
                                        "swapped", fit2, val2, sorted(excl2),
                                        p_inc2, p_inc2_cool, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2,
                                    )
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                            except Exception as _hs_exc:
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, None, None, 0.0, repr(_hs_exc))
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            (
                                _, ptr_fit_docs, val_eval_docs, excl2_l,
                                p_inc, p_inc_cool, repo_ids, sel_stats, meta_s, meta_err,
                            ) = hs_pkg
                            train_excl_set = set(excl2_l)
                            prim_train_toks = _calc_effective_prim_toks(offs, p_inc, train_excl_set, T_final, one_win_eff)
                            seen_eval_docs = pick_seen_eval_docs(
                                offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len
                            )
                            active_p = p_inc_cool if cool_phase_active else p_inc
                            resampler_box[0] = GoldenEpochResampler(active_p, repo_ids, train_excl_set, seed=args.seed + 777)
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
                    if extra_engine is not None:
                        extra_engine.set_target_T(cur_T)
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        extra_engine=extra_engine, extra_prob_holder=extra_prob_holder,
                        canon_lut=tagger.canon_lut, prefix_ramp=bool(args.prefix_ramp),
                        prefix_ramp_lo=int(args.prefix_ramp_lo), prefix_ramp_hi=int(args.prefix_ramp_hi),
                        prefix_ramp_min=float(args.prefix_ramp_min), retag_rot_win=bool(args.retag_rot_win),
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

        save_err = None
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
                mean_step_s = t_train_done / max(1, step)
                overall_tok_s = total_tokens / max(1e-6, t_train_done)
                cfg_out = {
                    "model": mcfg,
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfg,
                    "group_b_controls": {
                        "use_smear": bool(args.use_smear),
                        "use_sublayer_scale": bool(args.use_sublayer_scale),
                        "post_attn_scale_init": float(args.post_attn_scale_init),
                        "post_mlp_scale_init": float(args.post_mlp_scale_init),
                        "use_q_canon": bool(args.use_q_canon),
                        "use_canon_d": bool(args.use_canon_d),
                        "canon_d_lr_scale": float(args.canon_d_lr_scale),
                        "msar_mode": str(args.msar_mode),
                        "prefix_ramp": bool(args.prefix_ramp),
                        "retag_rot_win": bool(args.retag_rot_win),
                        "anneal_min": float(args.anneal_min),
                        "id_tau_cal": bool(args.id_tau_cal),
                        "id_tau_repo_cap": float(args.id_tau_repo_cap),
                        "use_dense_ve": bool(args.use_dense_ve),
                        "use_boundary_msar": bool(args.use_boundary_msar),
                        "learn_head_bias": bool(args.learn_head_bias),
                        "head_bias_lr_scale": float(args.head_bias_lr_scale),
                        "use_xsa_full": bool(args.use_xsa_full),
                        "indep_head": bool(args.indep_head),
                        "use_in_surface": bool(args.use_in_surface),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": float(args.head_row_eq),
                        "z_loss": float(args.z_loss),
                        "head_marginal": head_marg_info,
                        "ctx_only_conj": bool(args.ctx_only_conj),
                        "conj_end": float(args.conj_end),
                        "unbiased_mtp": bool(args.unbiased_mtp),
                        "golden_part_tile": bool(args.golden_part_tile),
                        "ctx_warmup": int(args.ctx_warmup),
                        "sys_body_macro": bool(args.sys_body_macro),
                        "n_sys_macros": int(len(ctok.system_bodies)),
                        "decay_shape": str(args.decay_shape),
                        "swa_start": float(args.swa_start),
                        "swa_every": int(args.swa_every),
                        "pema_enable": bool(args.pema_enable),
                        "pema_start": float(args.pema_start),
                        "pema_gamma": float(args.pema_gamma),
                        "pema_every": int(args.pema_every),
                        "temp_cal": bool(args.temp_cal),
                        "use_extra": bool(args.use_extra),
                        "extra_mix_prob": float(args.extra_mix_prob),
                        "extra_mix_floor": float(args.extra_mix_floor),
                        "extra_anneal": [float(args.extra_anneal_start), float(args.extra_anneal_end)],
                        "extra_use_pdlw": bool(args.extra_use_pdlw),
                        "extra_doc_density_filter": bool(args.extra_doc_density_filter),
                        "extra_aligned_synth_scale": float(args.extra_aligned_synth_scale),
                        "extra_task_dedup_cap": int(args.extra_task_dedup_cap),
                        "extra_r0_stats": extra_engine.stats() if extra_engine is not None else None,
                    },
                    "train_summary": {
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
                        "inkling_triton": bool(M._HAS_TRITON),
                        "ckpt_mode": int(model.c.get("checkpoint_loop", 0)),
                        "param_counts": model.param_counts(),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "swa": swa_info,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                    f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                    f"stages={stage_log} swa={swa_info} milestones={milestone_log}",
                    flush=True,
                )
            except Exception as _save_exc:
                traceback.print_exc()
                save_err = repr(_save_exc)
        if use_ddp:
            _se_box = [save_err]
            dist.broadcast_object_list(_se_box, src=0)
            save_err = _se_box[0]
        if save_err is not None:
            raise RuntimeError(f"rank0 save failed: {save_err}")
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_engine is not None:
            try:
                extra_engine.stop()
            except Exception:
                pass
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
